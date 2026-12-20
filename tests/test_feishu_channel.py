"""端到端测试：飞书 pbbp2 编解码、RFC 6455 回环粘包、白名单引导、附件双向收发与隐私防线。"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import gzip
import hashlib
import io
import json
import struct
from pathlib import Path
from typing import Any

import httpx
import pytest

from personal_assistant.ai import ToolCall
from personal_assistant.assistant.app import build_app
from personal_assistant.assistant.channels.feishu import FeishuChannel, parse_feishu_event
from personal_assistant.assistant.channels.feishu_client import FeishuClient
from personal_assistant.assistant.channels.feishu_config import (
    FeishuStoredConfig, load_feishu_config, redact_feishu_secrets,
    save_feishu_config, validate_feishu_domain,
)
from personal_assistant.assistant.channels.feishu_pbbp2 import (
    FRAME_TYPE_CONTROL, FRAME_TYPE_DATA, MSG_TYPE_EVENT, MSG_TYPE_PING, MSG_TYPE_PONG,
    FeishuFrame, FeishuFrameCombiner, FeishuWSAuthError, FeishuWSError,
    build_ack_frame, decode_frame_payload, decode_pbbp2_frame, encode_pbbp2_frame,
)
from personal_assistant.assistant.channels.feishu_ws import (
    AsyncFeishuWebSocket, _raise_handshake_error,
)
from personal_assistant.assistant.events import OutboundFile, OutboundMessage, TurnAbortRequested
from personal_assistant.assistant.runtime import AssistantRuntime
from personal_assistant.shared.files_policy import FilesPolicy
from scripts import feishu_bot
from tests._fakes import ScriptedModelClient
from tests._harness import wait_until

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+X2ZkAAAAASUVORK5CYII="
)


def _ws_server_frame(opcode: int, payload: bytes) -> bytes:
    head = bytearray([0x80 | opcode])
    n = len(payload)
    if n < 126:
        head.append(n)
    else:
        head.extend((126, *struct.pack("!H", n)) if n <= 0xFFFF else (127, *struct.pack("!Q", n)))
    return bytes(head) + payload


async def _ws_read_masked(reader: asyncio.StreamReader) -> tuple[int, bytes]:
    b0, b1 = await reader.readexactly(2)
    opcode, length = b0 & 0x0F, b1 & 0x7F
    if length == 126:
        (length,) = struct.unpack("!H", await reader.readexactly(2))
    elif length == 127:
        (length,) = struct.unpack("!Q", await reader.readexactly(8))
    assert bool(b1 & 0x80), "client frames must be masked"
    mask = await reader.readexactly(4)
    body = await reader.readexactly(length)
    return opcode, bytes(b ^ mask[i & 3] for i, b in enumerate(body))


def _make_event_frame(payload: dict[str, Any], *, seq_id: int = 1, msg_id: str = "m1") -> bytes:
    hdrs = (("type", MSG_TYPE_EVENT), ("message_id", msg_id), ("sum", "1"), ("seq", "0"))
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    return encode_pbbp2_frame(FeishuFrame(seq_id, seq_id, 42, FRAME_TYPE_DATA, hdrs, payload=raw))


def _make_im_event(
    event_id: str, message_id: str, open_id: str, msg_type: str, content: dict[str, Any],
    *, chat_type: str = "p2p",
) -> dict[str, Any]:
    return {
        "header": {"event_id": event_id, "event_type": "im.message.receive_v1"},
        "event": {
            "sender": {"sender_type": "user", "sender_id": {"open_id": open_id}},
            "message": {
                "message_id": message_id, "chat_type": chat_type,
                "message_type": msg_type, "content": json.dumps(content, ensure_ascii=False),
            },
        },
    }


def _make_mock_feishu_transport(
    ws_url: str, sent: list[dict[str, Any]], uploaded: list[tuple[str, str]],
) -> httpx.MockTransport:
    token_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal token_calls
        path = request.url.path
        if path == "/callback/ws/endpoint":
            data = {"URL": ws_url, "ClientConfig": {"PingInterval": 120}}
            return httpx.Response(200, json={"code": 0, "data": data})
        if path == "/open-apis/auth/v3/tenant_access_token/internal":
            token_calls += 1
            tok = f"t-secret_tok_{token_calls:04d}"
            return httpx.Response(200, json={"code": 0, "tenant_access_token": tok, "expire": 7200})
        if path == "/open-apis/im/v1/messages":
            sent.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"code": 0, "data": {"message_id": f"om_{len(sent)}"}})
        if path == "/open-apis/im/v1/images":
            uploaded.append(("image", request.headers.get("content-type", "")))
            return httpx.Response(200, json={"code": 0, "data": {"image_key": "img_out_1"}})
        if path == "/open-apis/im/v1/files":
            uploaded.append(("file", request.headers.get("content-type", "")))
            return httpx.Response(200, json={"code": 0, "data": {"file_key": "file_out_1"}})
        if "/resources/" in path:
            body = _PNG_1X1 if request.url.params.get("type") == "image" else b"%PDF-1.4\nhello"
            return httpx.Response(200, content=body)
        return httpx.Response(404, json={"code": 404, "msg": "not found"})

    return httpx.MockTransport(handler)


@contextlib.asynccontextmanager
async def _loopback_ws_server(
    *, sticky_frame: bytes | None = None, reject_status: tuple[int, dict[str, str]] | None = None,
):
    received_acks: list[FeishuFrame] = []
    received_pongs: list[bytes] = []
    writer_ref: dict[str, asyncio.StreamWriter] = {}
    connected = asyncio.Event()

    async def handle_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        writer_ref["w"] = writer
        raw_head = await reader.readuntil(b"\r\n\r\n")
        raw_lines = raw_head.decode("ascii").split("\r\n")[1:]
        hdrs = {k.strip().lower(): v.strip() for ln in raw_lines if ":" in ln for k, v in (ln.split(":", 1),)}
        if reject_status is not None:
            code, extra = reject_status
            lines = [f"HTTP/1.1 {code} Rejected"] + [f"{k}: {v}" for k, v in extra.items()]
            writer.write(("\r\n".join(lines) + "\r\n\r\n").encode("ascii"))
            await writer.drain()
            writer.close()
            return
        digest = hashlib.sha1((hdrs["sec-websocket-key"] + _WS_GUID).encode("ascii")).digest()
        accept = base64.b64encode(digest).decode("ascii")
        resp = (
            "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
            f"Connection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n"
        ).encode("ascii")
        if sticky_frame is not None:
            resp += _ws_server_frame(0x2, sticky_frame)
        writer.write(resp)
        await writer.drain()
        connected.set()
        try:
            while True:
                op, data = await _ws_read_masked(reader)
                if op == 0x8:
                    break
                if op == 0xA:
                    received_pongs.append(data)
                elif op == 0x2:
                    received_acks.append(decode_pbbp2_frame(data))
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()

    server = await asyncio.start_server(handle_client, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        yield f"ws://127.0.0.1:{port}/ws?service_id=42", connected, writer_ref, received_acks, received_pongs
    finally:
        if "w" in writer_ref:
            writer_ref["w"].close()
        server.close()
        await server.wait_closed()


@contextlib.asynccontextmanager
async def _running_channel(
    tmp_path: Path, ws_url: str, llm: ScriptedModelClient, cfg: FeishuStoredConfig,
    sent: list[dict[str, Any]], uploaded: list[tuple[str, str]],
):
    app = await build_app(data_root=tmp_path / "data", config_root=tmp_path / "cfg", llm=llm)
    transport = _make_mock_feishu_transport(ws_url, sent, uploaded)
    channel = FeishuChannel(
        app=app, config=cfg,
        client_factory=lambda c: FeishuClient(c.app_id, c.app_secret, domain=c.domain, transport=transport),
    )
    rt = AssistantRuntime(app, start_scheduler=False, start_watchman=False, start_idle_consolidator=False)
    rt.register_channel(channel)
    await rt.start(install_signals=False)
    try:
        yield app, rt, channel
    finally:
        await rt.aclose()


def test_pbbp2_codec_fragments_gzip_and_unknown_tag() -> None:
    orig = FeishuFrame(
        seq_id=7, log_id=9, service=42, method=FRAME_TYPE_DATA,
        headers=(("type", MSG_TYPE_EVENT), ("k", "v")),
        payload_encoding="gzip", payload_type="json", payload=b'{"ok":true}', log_id_new="lg-9",
    )
    encoded = encode_pbbp2_frame(orig)
    # 尾部附加未知 varint (tag 12, wire 0) 与 32 位 (tag 13, wire 5) 字段验证前向兼容跳过
    with_unknown = encoded + bytes([(12 << 3) | 0, 127, (13 << 3) | 5, 1, 2, 3, 4])
    assert decode_pbbp2_frame(with_unknown) == orig
    ack = build_ack_frame(orig, code=200, biz_rt_ms=3)
    assert json.loads(ack.payload.decode("utf-8")) == {"code": 200}
    assert ack.header("biz_rt") == "3"

    combiner = FeishuFrameCombiner()
    h1 = (("message_id", "frag"), ("sum", "2"), ("seq", "1"))
    h0 = (("message_id", "frag"), ("sum", "2"), ("seq", "0"))
    assert combiner.push(FeishuFrame(method=FRAME_TYPE_DATA, headers=h1, payload=b"world")) is None
    joined = combiner.push(FeishuFrame(method=FRAME_TYPE_DATA, headers=h0, payload=b"hello "))
    assert joined == b"hello world"

    gz = gzip.compress(b"A" * 1024)
    gz_frame = FeishuFrame(payload_encoding="gzip")
    assert decode_frame_payload(gz_frame, gz, max_bytes=2048) == b"A" * 1024
    with pytest.raises(FeishuWSError, match="安全上限"):
        decode_frame_payload(gz_frame, gz, max_bytes=128)


@pytest.mark.asyncio
async def test_ws_sticky_packet_ping_pong_and_auth_error() -> None:
    sticky = encode_pbbp2_frame(FeishuFrame(99, 0, 42, FRAME_TYPE_CONTROL, (("type", MSG_TYPE_PONG),)))
    async with _loopback_ws_server(sticky_frame=sticky) as (ws_url, connected, writer_ref, _, pongs):
        ws = await AsyncFeishuWebSocket.connect(ws_url)
        try:
            assert await wait_until(connected.is_set)
            # 验证紧跟 \r\n\r\n 同一 TCP 包到达的粘连帧未丢失
            got = decode_pbbp2_frame(await ws.recv_binary())
            assert got.seq_id == 99 and got.header("type") == MSG_TYPE_PONG
            ping = encode_pbbp2_frame(
                FeishuFrame(seq_id=100, method=FRAME_TYPE_CONTROL, headers=(("type", MSG_TYPE_PING),))
            )
            writer_ref["w"].write(_ws_server_frame(0x9, b"hb") + _ws_server_frame(0x2, ping))
            await writer_ref["w"].drain()
            assert decode_pbbp2_frame(await ws.recv_binary()).seq_id == 100
            assert await wait_until(lambda: pongs == [b"hb"])
        finally:
            await ws.aclose()

    reject = (403, {"handshake-status": "514", "handshake-msg": "auth failed"})
    async with _loopback_ws_server(reject_status=reject) as (ws_url, *_):
        with pytest.raises(FeishuWSAuthError, match="514"):
            await AsyncFeishuWebSocket.connect(ws_url)


@pytest.mark.asyncio
async def test_unbound_guidance_and_unauthorized_drop(tmp_path: Path) -> None:
    sent: list[dict[str, Any]] = []
    uploaded: list[tuple[str, str]] = []
    llm = ScriptedModelClient(["SHOULD_NOT_CALL"])
    cfg = FeishuStoredConfig(app_id="cli_demo", app_secret="sec_super_123456", allowed_open_id="")
    async with _loopback_ws_server() as (ws_url, connected, writer_ref, acks, _):
        async with _running_channel(tmp_path, ws_url, llm, cfg, sent, uploaded) as (_, _, ch):
            assert await ch.wait_until_ready(timeout=5.0) and await wait_until(connected.is_set)
            assert not ch.is_ready()
            ev = _make_im_event("e_bind", "m_bind", "ou_first_user", "text", {"text": "hi"})
            writer_ref["w"].write(_ws_server_frame(0x2, _make_event_frame(ev, msg_id="m_bind")))
            await writer_ref["w"].drain()
            assert await wait_until(lambda: len(acks) == 1 and len(sent) == 1)
            assert "ou_first_user" in sent[0]["content"] and llm.calls == 0


@pytest.mark.asyncio
async def test_authorized_roundtrip_dedup_attachments_and_proactive_routing(tmp_path: Path) -> None:
    sent: list[dict[str, Any]] = []
    uploaded: list[tuple[str, str]] = []
    ws_dir = tmp_path / "data" / "workspace"
    ws_dir.mkdir(parents=True)
    (ws_dir / "preview.png").write_bytes(_PNG_1X1)
    (ws_dir / "report.pdf").write_bytes(b"%PDF-1.4\nok")
    llm = ScriptedModelClient([
        ("正在回传结果", [
            ToolCall(id="c1", name="send_file", arguments='{"path":"preview.png","caption":"预览"}'),
            ToolCall(id="c2", name="send_file", arguments='{"path":"report.pdf","caption":"报告"}'),
        ]),
        "已全部回传完成",
    ])
    cfg = FeishuStoredConfig(app_id="cli_demo", app_secret="sec_secret_987654", allowed_open_id="ou_owner_01")
    async with _loopback_ws_server() as (ws_url, connected, writer_ref, acks, _):
        async with _running_channel(tmp_path, ws_url, llm, cfg, sent, uploaded) as (app, rt, ch):
            assert await ch.wait_until_ready(timeout=5.0) and await wait_until(connected.is_set)
            assert ch.is_ready()
            bad = _make_im_event("e_bad", "m_bad", "ou_stranger", "text", {"text": "hack"})
            img = _make_im_event("e_ok1", "m_ok1", "ou_owner_01", "image", {"image_key": "img_in_1"})
            writer_ref["w"].write(
                _ws_server_frame(0x2, _make_event_frame(bad, seq_id=1, msg_id="m_bad"))
                + _ws_server_frame(0x2, _make_event_frame(img, seq_id=2, msg_id="m_ok1"))
                + _ws_server_frame(0x2, _make_event_frame(img, seq_id=3, msg_id="m_ok1"))
            )
            await writer_ref["w"].drain()
            assert await wait_until(
                lambda: len(acks) == 3 and len(uploaded) == 2
                and any("已全部回传完成" in m["content"] for m in sent)
            )
            assert all(json.loads(a.payload.decode("utf-8")) == {"code": 200} for a in acks)
            assert llm.calls == 2 and {kind for kind, _ in uploaded} == {"image", "file"}

            # 主动提醒不附带 token 脚注；chat 回复带 cache 时附带 tok 脚注
            assert rt.channels.primary_proactive_chat_id() == "feishu:ou_owner_01"
            cache = {"prompt_tokens": 100, "completion_tokens": 20, "cached_tokens": 50}
            pro_msg = OutboundMessage("feishu:ou_owner_01", "主动提醒：开会", source="proactive", cache=cache)
            await rt.channels.deliver_outbound(pro_msg)
            assert any("主动提醒" in m["content"] and "tok" not in m["content"] for m in sent)
            chat_msg = OutboundMessage("feishu:ou_owner_01", "聊天回复带用量", source="chat", cache=cache)
            await rt.channels.deliver_outbound(chat_msg)
            assert any("聊天回复带用量" in m["content"] and "tok" in m["content"] for m in sent)

            # /stop 走总线发出 TurnAbortRequested
            aborted: list[str] = []
            app.bus.subscribe(TurnAbortRequested, lambda ev: aborted.append(ev.chat_id))
            stop_ev = _make_im_event("e_stop", "m_stop", "ou_owner_01", "text", {"text": "/stop"})
            stop_frame = _ws_server_frame(0x2, _make_event_frame(stop_ev, seq_id=4, msg_id="m_stop"))
            writer_ref["w"].write(stop_frame)
            await writer_ref["w"].drain()
            assert await wait_until(lambda: aborted == ["feishu:ou_owner_01"])

            redacted = app.bus.redactor.redact_text("leak sec_secret_987654 and t-secret_tok_0001")
            assert "sec_secret_987654" not in redacted and "t-secret_tok_0001" not in redacted


def test_feishu_config_security_and_redaction(tmp_path: Path) -> None:
    cfg_path = tmp_path / "data" / "config" / "feishu.json"
    cfg = FeishuStoredConfig(app_id="cli_a", app_secret="sec_priv_abc123", allowed_open_id="ou_1234")
    save_feishu_config(cfg_path, cfg)
    assert (cfg_path.stat().st_mode & 0o777) == 0o600 and load_feishu_config(cfg_path) == cfg
    sample = "err sec_priv_abc123 t-abcdef123456 u-xyz987654321"
    assert "sec_priv_abc123" not in redact_feishu_secrets(sample, app_secret="sec_priv_abc123")
    assert "t-***" in redact_feishu_secrets("tok=t-abcdef123456")
    assert "t-abcdef123456" not in redact_feishu_secrets("Bearer t-abcdef123456")

    ws_dir = tmp_path / "data" / "workspace"
    ws_dir.mkdir(parents=True)
    (ws_dir / "leak.json").symlink_to(cfg_path)
    policy = FilesPolicy(project_root=tmp_path, read_roots=(ws_dir,), write_root=ws_dir)
    with pytest.raises(ValueError):
        policy.resolve_path("leak.json", data_root=tmp_path / "data")

    row = [{"tag": "text", "text": "@_user_1 你好"}, {"tag": "img", "image_key": "img_k1"}]
    _, _, post_msg = parse_feishu_event(
        _make_im_event("e1", "m1", "ou_1", "post", {"zh_cn": {"title": "标题", "content": [row]}})
    )
    assert post_msg is not None and "你好" in post_msg.text
    assert post_msg.attachments[0].file_key == "img_k1"
    grp = _make_im_event("e2", "m2", "ou_1", "text", {"text": "group"}, chat_type="group")
    assert parse_feishu_event(grp)[2] is None


@pytest.mark.asyncio
async def test_feishu_env_merge_and_review_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_path = tmp_path / "data" / "config" / "feishu.json"
    saved = FeishuStoredConfig(
        app_id="cli_json", app_secret="sec_json_1234", allowed_open_id="ou_owner_locked",
        domain="https://open.larksuite.com", watch_interval=180.0,
    )
    save_feishu_config(cfg_path, saved)
    monkeypatch.setenv("FEISHU_APP_ID", "cli_env")
    monkeypatch.setenv("FEISHU_APP_SECRET", "sec_env_5678")
    monkeypatch.delenv("FEISHU_ALLOWED_OPEN_ID", raising=False)
    monkeypatch.delenv("FEISHU_DOMAIN", raising=False)
    res = feishu_bot._resolve_config(feishu_bot._build_parser().parse_args([]), cfg_path)
    assert res.app_id == "cli_env" and res.app_secret == "sec_env_5678"
    assert res.allowed_open_id == "ou_owner_locked"
    assert res.domain == "https://open.larksuite.com" and res.watch_interval == 180.0

    with pytest.raises(ValueError):
        validate_feishu_domain("https://open.feishu.cn\r\nX-Injected: 1")
    url_err = "wss://msg.example/ws?ticket=TKT_SECRET_123&access_key=AK_SECRET_456 tok=raw_tok_99999"
    masked = redact_feishu_secrets(url_err, access_token="raw_tok_99999")
    assert all(s not in masked for s in ("TKT_SECRET_123", "AK_SECRET_456", "raw_tok_99999"))
    with pytest.raises(FeishuWSAuthError):
        _raise_handshake_error(400, {"handshake-status": "400", "handshake-autherrcode": "1000040344"})

    sent_msgs: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        p = req.url.path
        if p.endswith("/tenant_access_token/internal"):
            tok = {"code": 0, "tenant_access_token": "t-token_12345678", "expire": 7200}
            return httpx.Response(200, json=tok)
        if p.endswith("/im/v1/files"):
            return httpx.Response(200, json={"code": 0, "data": {"file_key": "file_k1"}})
        if p.endswith("/im/v1/messages"):
            body = json.loads(req.content.decode("utf-8"))
            sent_msgs.append(body["msg_type"])
            if body["msg_type"] == "interactive":
                return httpx.Response(500, json={"code": 500, "msg": "caption boom"})
            return httpx.Response(200, json={"code": 0, "data": {"message_id": "m1"}})
        if p.endswith("/callback/ws/endpoint"):
            ep = {"URL": "wss://msg.example/ws?service_id=\u00b2"}
            return httpx.Response(200, json={"code": 0, "data": ep})
        if p.endswith("/resources/bad_redir"):
            return httpx.Response(302, headers={"Location": "https://evil.example/x"})
        return httpx.Response(404)

    client = FeishuClient("cli_env", "sec_env_5678", transport=httpx.MockTransport(handler))
    try:
        assert (await client.fetch_ws_endpoint()).service_id == 0
        with pytest.raises(Exception, match="重定向"):
            await client.download_message_resource("m1", "bad_redir", resource_type="file")
        ws_dir = tmp_path / "data" / "workspace"
        ws_dir.mkdir(parents=True, exist_ok=True)
        (ws_dir / "note.txt").write_bytes(b"hello")
        llm = ScriptedModelClient([])
        app = await build_app(data_root=tmp_path / "data", config_root=tmp_path / "cfg", llm=llm)
        log_buf = io.StringIO()
        ch = FeishuChannel(app=app, config=res, log_stream=log_buf)
        try:
            item = OutboundFile("note.txt", "note.txt", "file", "text/plain", 5, caption="附言")
            await ch._deliver_single_file(res, client, item)
            assert sent_msgs[0] == "file" and "文件已发送但附言失败" in log_buf.getvalue()
            async with _loopback_ws_server() as (ws_url, _, _, _, _):
                async with contextlib.aclosing(await AsyncFeishuWebSocket.connect(ws_url)) as ws:
                    hdrs = (("type", MSG_TYPE_EVENT), ("sum", "2"), ("seq", "0"))
                    bad_frag = encode_pbbp2_frame(FeishuFrame(1, 1, 1, FRAME_TYPE_DATA, hdrs, payload=b"{}"))
                    await ch._handle_ws_frame(ws, bad_frag, FeishuFrameCombiner())
                    assert "忽略异常分片帧" in log_buf.getvalue()
        finally:
            await app.aclose()
    finally:
        await client.aclose()
