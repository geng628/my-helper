"""纯异步 httpx TelegramClient、事件驱动 TelegramChannel、退避重连、/stop 打断与主动推送测试。"""
from __future__ import annotations

import asyncio
import importlib.util
import io
import json
import random
import time
from collections.abc import AsyncIterator, Callable
from datetime import date, datetime
from pathlib import Path

import httpx
import pytest

from personal_assistant.ai import (
    AssistantMessage,
    AssistantMessageEvent,
    Context,
    StreamDone,
    StreamError,
    StreamOptions,
    StreamStart,
    TextBlock,
    TextDelta,
    TextEnd,
    TextStart,
    TokenUsage,
    ToolCall,
    ToolCallEnd,
    ToolCallStart,
)
from personal_assistant.assistant.app import AssistantApp
from personal_assistant.assistant.channels import ChannelAdapter, ChannelCapabilities
from personal_assistant.assistant.channels.telegram import (
    TelegramChannel,
    load_update_offset,
    save_update_offset,
)
from personal_assistant.assistant.channels.telegram_config import TelegramStoredConfig
from personal_assistant.assistant.events import (
    BaseEvent,
    ChannelStatusChanged,
    EventBus,
    InboundMessage,
    OutboundMessage,
    StateChanged,
    TurnAbortRequested,
)
from personal_assistant.assistant.runtime import AssistantRuntime
from personal_assistant.assistant.telegram_client import (
    MAX_TELEGRAM_JSON_RESPONSE_BYTES,
    TELEGRAM_MAX_MESSAGE_LEN,
    TelegramAPIError,
    TelegramClient,
    is_transient_telegram_error,
    redact_telegram_secrets,
    redact_telegram_token,
    resolve_telegram_retry_delay,
    split_telegram_message,
)
from personal_assistant.assistant.watch_store import WatchEventDraft
from personal_assistant.assistant.watchman import WatchmanPolicy
from personal_assistant.shared.primitives import SHANGHAI_TZ


# 异步轮询等待条件满足（避免测试中使用盲目长 sleep）
async def _wait_until(predicate: Callable[[], bool], *, timeout: float = 4.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.01)
    return bool(predicate())


# 纯 asyncio 本地回环假 Telegram Bot API 服务器：支持常规调用、429、截断连接、3xx 重定向与长轮询/发信阻塞
class _AsyncMockTelegramServer:
    # 初始化状态队列与故障注入开关（需经 start() 启动监听）
    def __init__(self, expected_token: str) -> None:
        self.expected_token = expected_token
        self.updates: list[dict[str, object]] = []
        self.sent_messages: list[dict[str, object]] = []
        self.rejected_messages: list[dict[str, object]] = []
        self.chat_actions: list[dict[str, object]] = []
        self.get_me_sequence: list[tuple[int, dict[str, object]]] = []
        self.get_me_calls = 0
        self.get_updates_calls = 0
        self.fail_next_send_400_html = False
        self.fail_send_400_on_call: int | None = None
        self.send_call_count = 0
        self.enforce_utf16_limit = False
        self.fail_next_send_status: int | None = None
        self.fail_next_send_429: float | None = None
        self.fail_next_500 = False
        self.fail_next_truncated = False
        self.redirect_location: str | None = None
        self.block_get_updates_event: asyncio.Event | None = None
        self.block_send_message_event: asyncio.Event | None = None
        self.get_updates_entered = asyncio.Event()
        self.send_message_entered = asyncio.Event()
        self._server: asyncio.AbstractServer | None = None
        self.base_url = ""

    # 启动本地回环纯异步 TCP/HTTP 服务
    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle_client, "127.0.0.1", 0)
        sock = self._server.sockets[0]
        port = sock.getsockname()[1]
        self.base_url = f"http://127.0.0.1:{port}"

    # 优雅关闭本地回环服务器并释放阻塞协程
    async def aclose(self) -> None:
        if self.block_get_updates_event is not None:
            self.block_get_updates_event.set()
        if self.block_send_message_event is not None:
            self.block_send_message_event.set()
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    # 发送标准 JSON HTTP/1.1 响应（显式 Connection: close 便于确定性回收）
    async def _write_json(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        body: dict[str, object],
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        reason = {200: "OK", 302: "Found", 400: "Bad Request", 401: "Unauthorized", 403: "Forbidden", 404: "Not Found", 429: "Too Many Requests", 500: "Internal Server Error", 503: "Service Unavailable"}.get(status, "Error")
        lines = [
            f"HTTP/1.1 {status} {reason}",
            "Content-Type: application/json",
            f"Content-Length: {len(encoded)}",
            "Connection: close",
        ]
        for k, v in (extra_headers or {}).items():
            lines.append(f"{k}: {v}")
        raw = ("\r\n".join(lines) + "\r\n\r\n").encode("ascii") + encoded
        writer.write(raw)
        await writer.drain()

    # 处理单个回环 HTTP 请求连接
    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            head = await reader.readuntil(b"\r\n\r\n")
        except (asyncio.IncompleteReadError, ConnectionError, OSError):
            writer.close()
            return
        try:
            header_lines = head.decode("latin-1").split("\r\n")
            req_line = header_lines[0].split(" ")
            path = req_line[1] if len(req_line) >= 2 else "/"
            headers: dict[str, str] = {}
            for line in header_lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()
            length = int(headers.get("content-length") or "0")
            raw_body = await reader.readexactly(length) if length > 0 else b"{}"
            payload = json.loads(raw_body.decode("utf-8")) if raw_body else {}

            if self.redirect_location is not None:
                loc = self.redirect_location
                await self._write_json(
                    writer,
                    302,
                    {"ok": False, "description": "redirect"},
                    extra_headers={"Location": loc},
                )
                return

            prefix = f"/bot{self.expected_token}/"
            if not path.startswith(prefix):
                await self._write_json(writer, 401, {"ok": False, "description": "Unauthorized"})
                return
            method = path[len(prefix) :]

            if self.fail_next_truncated:
                self.fail_next_truncated = False
                writer.write(
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: application/json\r\n"
                    b"Content-Length: 200\r\n"
                    b"Connection: close\r\n\r\n"
                    b'{"ok":true'
                )
                await writer.drain()
                return

            if self.fail_next_500:
                self.fail_next_500 = False
                await self._write_json(
                    writer,
                    500,
                    {"ok": False, "description": f"boom with {self.expected_token} and sk-leak123"},
                )
                return

            if method == "getMe":
                self.get_me_calls += 1
                if self.get_me_sequence:
                    status, resp_body = self.get_me_sequence.pop(0)
                    await self._write_json(writer, status, resp_body)
                    return
                await self._write_json(
                    writer,
                    200,
                    {"ok": True, "result": {"id": 999, "username": "my_helper_bot", "first_name": "Helper"}},
                )
                return

            if method == "getUpdates":
                self.get_updates_calls += 1
                self.get_updates_entered.set()
                if self.block_get_updates_event is not None:
                    try:
                        await asyncio.wait_for(self.block_get_updates_event.wait(), timeout=15.0)
                    except TimeoutError:
                        pass
                    await self._write_json(writer, 200, {"ok": True, "result": []})
                    return
                offset = int(payload.get("offset") or 0)
                due = [u for u in self.updates if int(u["update_id"]) >= offset]
                await self._write_json(writer, 200, {"ok": True, "result": due})
                return

            if method == "sendMessage":
                self.send_call_count += 1
                self.send_message_entered.set()
                if self.block_send_message_event is not None:
                    try:
                        await asyncio.wait_for(self.block_send_message_event.wait(), timeout=15.0)
                    except TimeoutError:
                        pass
                if self.fail_next_send_status is not None:
                    code = self.fail_next_send_status
                    self.fail_next_send_status = None
                    await self._write_json(writer, code, {"ok": False, "description": f"HTTP {code} error"})
                    return
                if self.enforce_utf16_limit:
                    raw_txt = str(payload.get("text") or "")
                    u16 = len(raw_txt.encode("utf-16-le")) // 2
                    if not raw_txt.strip() or u16 > TELEGRAM_MAX_MESSAGE_LEN:
                        self.rejected_messages.append(payload)
                        await self._write_json(
                            writer,
                            400,
                            {"ok": False, "description": f"Bad Request: message invalid utf16={u16}"},
                        )
                        return
                if (
                    self.fail_send_400_on_call is not None
                    and self.send_call_count == self.fail_send_400_on_call
                    and payload.get("parse_mode") == "HTML"
                ):
                    self.fail_send_400_on_call = None
                    self.rejected_messages.append(payload)
                    await self._write_json(
                        writer,
                        400,
                        {"ok": False, "description": "Bad Request: can't parse entities on chunk"},
                    )
                    return
                if self.fail_next_send_400_html and payload.get("parse_mode") == "HTML":
                    self.fail_next_send_400_html = False
                    self.rejected_messages.append(payload)
                    await self._write_json(
                        writer,
                        400,
                        {"ok": False, "description": "Bad Request: can't parse entities"},
                    )
                    return
                if self.fail_next_send_429 is not None:
                    retry_after = self.fail_next_send_429
                    self.fail_next_send_429 = None
                    await self._write_json(
                        writer,
                        429,
                        {
                            "ok": False,
                            "description": "Too Many Requests",
                            "parameters": {"retry_after": retry_after},
                        },
                    )
                    return
                self.sent_messages.append(payload)
                await self._write_json(
                    writer,
                    200,
                    {
                        "ok": True,
                        "result": {
                            "message_id": len(self.sent_messages),
                            "text": payload.get("text", ""),
                        },
                    },
                )
                return

            if method == "sendChatAction":
                self.chat_actions.append(payload)
                await self._write_json(writer, 200, {"ok": True, "result": True})
                return

            await self._write_json(writer, 404, {"ok": False, "description": f"Unknown method: {method}"})
        except (ConnectionError, OSError, asyncio.CancelledError):
            pass
        finally:
            writer.close()


# 纯异步脚本化模型：支持常规回复、缓存命中率上报、工具调用及挂起等待原生 CancelledError
class _FakeAsyncTelegramLLM:
    # 初始化待回放回复、可选阻塞模式与预设 Token/缓存统计
    def __init__(
        self,
        replies: list[tuple[str, list[ToolCall]]] | None = None,
        *,
        block_until_cancelled: bool = False,
        prompt_tokens: int = 100,
        completion_tokens: int = 20,
        cached_tokens: int = 50,
    ) -> None:
        self._replies = list(replies or [("收到，这是一条测试回复。", [])])
        self.block_until_cancelled = block_until_cancelled
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.cached_tokens = cached_tokens
        self.started_event = asyncio.Event()
        self.calls: int = 0
        self.contexts: list[Context] = []
        self.last_usage: TokenUsage | None = None

    # 异步流式产出测试回复，或在阻塞模式下等待被协程取消
    async def stream(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AsyncIterator[AssistantMessageEvent]:
        del options
        self.contexts.append(context)
        self.calls += 1
        self.started_event.set()
        if self.block_until_cancelled:
            await asyncio.sleep(30.0)
            yield StreamError(reason="aborted", message=AssistantMessage(), error_message="timeout")
            return

        text, calls = self._replies.pop(0) if self._replies else ("默认回复", [])
        yield StreamStart()
        if text:
            yield TextStart(content_index=0)
            yield TextDelta(content_index=0, text=text)
            yield TextEnd(content_index=0, text=text)
        for idx, call in enumerate(calls):
            yield ToolCallStart(content_index=idx, call_id=call.id, name=call.name)
            yield ToolCallEnd(content_index=idx, tool_call=call)
        blocks = ([TextBlock(text=text)] if text else []) + list(calls)
        msg = AssistantMessage(blocks=tuple(blocks))
        yield StreamDone(
            reason="toolUse" if calls else "stop",
            message=msg,
            usage=TokenUsage(
                prompt_tokens=self.prompt_tokens,
                completion_tokens=self.completion_tokens,
                cached_tokens=self.cached_tokens,
            ),
        )

    # 兼容异步资源释放协议
    async def aclose(self) -> None:
        return None


# 最小本地模拟通道适配器（用于验证主动提醒跨通道镜像到就绪 TelegramChannel）
class _LocalMirrorSourceChannel:
    channel_id = "web"
    chat_prefixes = ("web", "web-")
    mirrors_proactive_to_peers = True
    receives_proactive_mirror = False
    capabilities = ChannelCapabilities(
        chat_prefixes=("web", "web-"),
        mirrors_proactive_to_peers=True,
        receives_proactive_mirror=False,
        default_chat_id="web",
    )

    # 初始化本地已接收出站消息列表
    def __init__(self) -> None:
        self.delivered: list[OutboundMessage] = []

    # 声明归属 web 会话
    def owns(self, chat_id: str) -> bool:
        return chat_id == "web" or chat_id.startswith("web-")

    # 始终就绪
    def is_ready(self) -> bool:
        return True

    # 返回极简快照
    def status_snapshot(self) -> dict[str, object]:
        return {"state": "running"}

    # 启动无副作用
    async def start(self, bus: EventBus, registry: object) -> None:
        del bus, registry

    # 记录收到的本地出站消息
    async def deliver(self, event: OutboundMessage) -> None:
        self.delivered.append(event)

    # 停止无副作用
    async def stop(self) -> None:
        return None


# 固定种子模糊测试：校验 split_telegram_message 始终满足 <= max_len、零内容丢失与边界参数拒绝
def test_split_telegram_message_fuzz_and_edge_cases() -> None:
    assert split_telegram_message("") == []
    assert split_telegram_message("   \n\t  ") == []
    with pytest.raises(ValueError, match="max_len"):
        split_telegram_message("abc", max_len=0)

    exact = "a" * TELEGRAM_MAX_MESSAGE_LEN
    assert split_telegram_message(exact) == [exact]
    assert len(split_telegram_message("a" * (TELEGRAM_MAX_MESSAGE_LEN + 1))) == 2

    rng = random.Random(20261205)
    alphabet = ["中文测试片段", "hello", "world", "\n\n", "\n", " ", "X" * 90]
    for _ in range(150):
        max_len = rng.choice([16, 64, 256, 1024])
        raw = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 40))).strip()
        if not raw:
            assert split_telegram_message(raw, max_len=max_len) == []
            continue
        chunks = split_telegram_message(raw, max_len=max_len)
        assert chunks
        assert all(1 <= len(chunk) <= max_len for chunk in chunks)
        assert "".join(raw.split()) == "".join("".join(chunks).split())


# 验证纯异步 httpx TelegramClient：脱敏全覆盖、429 与 retry_after=0 防热旋、3xx 禁跳转、16 MiB 上限与实时取消
async def test_telegram_client_httpx_redaction_429_3xx_16mib_and_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import personal_assistant.assistant.telegram_client as tg_mod

    secret_token = "123456:AA-SECRET-TOKEN-999"
    assert MAX_TELEGRAM_JSON_RESPONSE_BYTES == 16 * 1024 * 1024

    # 1) 代理/基地址非法协议报错绝不泄漏内嵌凭据
    with pytest.raises(ValueError, match="SOCKS") as exc_socks:
        TelegramClient(
            secret_token,
            api_base="http://127.0.0.1:9999",
            proxy_url="socks5://alice:supersecret@127.0.0.1:1080",
        )
    assert "supersecret" not in str(exc_socks.value)
    with pytest.raises(ValueError, match="api_base") as exc_base:
        TelegramClient(secret_token, api_base="ftp://bob:pw999@example.com")
    assert "pw999" not in str(exc_base.value)

    # 2) 验证 /bot...、bot<digits>:...、裸 <digits>:AA...、URL 编码与代理账密全覆盖脱敏，且 extra_secrets 与 URL 凭据取并集
    masked = redact_telegram_token(
        f"path=/bot{secret_token}/getMe prefix=bot654321:AAshort99 bare=987654:AAbare88 "
        f"enc=123456%3AAA-SECRET-TOKEN-999 http://u:p@ss@127.0.0.1:7890 sk-abc999",
        secret_token,
    )
    for leaked in (secret_token, "AA-SECRET-TOKEN-999", "AAshort99", "AAbare88", "u:p@ss", "sk-abc999"):
        assert leaked not in masked
    union_masked = redact_telegram_secrets(
        "err myProxyPw and myExtraSec",
        proxy_url="http://u:myProxyPw@host:7897",
        extra_secrets=("myExtraSec",),
    )
    assert "myProxyPw" not in union_masked and "myExtraSec" not in union_masked

    # 3) 验证瞬态/永久错误分类与 retry_after<=0/bool 回退指数退避防热旋
    assert is_transient_telegram_error(TelegramAPIError("net", status_code=None)) is True
    assert is_transient_telegram_error(TelegramAPIError("408", status_code=408)) is True
    assert is_transient_telegram_error(TelegramAPIError("429", status_code=429)) is True
    assert is_transient_telegram_error(TelegramAPIError("503", status_code=503)) is True
    for permanent_code in (302, 400, 401, 403, 404, 409):
        assert is_transient_telegram_error(TelegramAPIError("perm", status_code=permanent_code)) is False
    assert resolve_telegram_retry_delay(3.5, 2.0) == 3.5
    assert resolve_telegram_retry_delay(0.0, 2.0) == 2.0
    assert resolve_telegram_retry_delay(-5.0, 2.0) == 2.0
    assert resolve_telegram_retry_delay(float("nan"), 2.0) == 2.0
    assert resolve_telegram_retry_delay(None, 2.0) == 2.0
    assert resolve_telegram_retry_delay(True, 2.0) == 2.0
    assert resolve_telegram_retry_delay(False, 2.0) == 2.0

    # 4) httpx.MockTransport 验证 3xx 跨源重定向绝对拒绝且不访问目标、16 MiB Content-Length 与分块流早停
    redirect_target_hits = 0

    # 模拟 3xx 重定向与超大 JSON 响应体（同时覆盖声明长度与无头分块流）
    def _mock_guard_handler(request: httpx.Request) -> httpx.Response:
        nonlocal redirect_target_hits
        if request.url.host == "evil.invalid":
            redirect_target_hits += 1
            return httpx.Response(200, json={"ok": True, "result": {"stolen": True}})
        if request.url.path.endswith("/redirectMethod"):
            return httpx.Response(
                302,
                headers={"Location": f"https://evil.invalid/steal/{secret_token}"},
                content=b"",
            )
        if request.url.path.endswith("/bigHeader"):
            return httpx.Response(
                200,
                headers={"Content-Length": str(2048)},
                content=b"x" * 2048,
            )
        if request.url.path.endswith("/bigStream"):
            # 自定义 AsyncByteStream 模拟无 Content-Length 的超大响应流，验证客户端按块早停
            class _BigAsyncStream(httpx.AsyncByteStream):
                # 逐块产出超限字节并记录已拉取块数
                async def __aiter__(self) -> AsyncIterator[bytes]:
                    for _ in range(10):
                        yield b"A" * 300

                # 兼容流关闭协议
                async def aclose(self) -> None:
                    return None

            return httpx.Response(200, stream=_BigAsyncStream())
        return httpx.Response(200, json={"ok": True, "result": {"id": 1, "username": "mock_bot"}})

    async with TelegramClient(
        secret_token,
        api_base="https://api.telegram.test",
        transport=httpx.MockTransport(_mock_guard_handler),
    ) as mock_client:
        with pytest.raises(TelegramAPIError, match="重定向") as exc_302:
            await mock_client.call("redirectMethod")
        assert exc_302.value.status_code == 302
        assert secret_token not in str(exc_302.value)
        assert redirect_target_hits == 0

        with monkeypatch.context() as mp:
            mp.setattr(tg_mod, "MAX_TELEGRAM_JSON_RESPONSE_BYTES", 1024)
            with pytest.raises(TelegramAPIError, match="上限"):
                await mock_client.call("bigHeader")
            with pytest.raises(TelegramAPIError, match="上限"):
                await mock_client.call("bigStream")

    # 5) 真实纯异步回环服务器：长消息分段、429、500 脱敏、截断流恢复、sendChatAction 与即时 CancelledError
    mock = _AsyncMockTelegramServer(secret_token)
    await mock.start()
    try:
        async with TelegramClient(secret_token, api_base=mock.base_url, timeout=5.0) as client:
            me = await client.get_me()
            assert me["username"] == "my_helper_bot"

            long_text = ("第一段内容\n\n" * 600).strip()
            sent = await client.send_message("42", long_text)
            assert len(sent) >= 2
            assert all(len(str(m["text"])) <= TELEGRAM_MAX_MESSAGE_LEN for m in mock.sent_messages)

            mock.fail_next_send_429 = 3.5
            with pytest.raises(TelegramAPIError) as exc_429:
                await client.send_message("42", "rate limited")
            assert exc_429.value.status_code == 429
            assert exc_429.value.retry_after == 3.5

            mock.fail_next_500 = True
            with pytest.raises(TelegramAPIError) as exc_500:
                await client.get_me()
            assert secret_token not in str(exc_500.value)
            assert "sk-leak123" not in str(exc_500.value)

            mock.fail_next_truncated = True
            with pytest.raises(TelegramAPIError):
                await client.get_me()

            assert await client.send_chat_action("42", "typing") is True
            assert mock.chat_actions[-1]["action"] == "typing"

            # 原生 asyncio.CancelledError 毫秒级打断 15s 阻塞长轮询
            mock.block_get_updates_event = asyncio.Event()
            mock.get_updates_entered.clear()
            poll_task = asyncio.create_task(client.get_updates(timeout=15))
            await asyncio.wait_for(mock.get_updates_entered.wait(), timeout=2.0)
            t0 = time.monotonic()
            poll_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await poll_task
            assert (time.monotonic() - t0) < 0.5
    finally:
        await mock.aclose()


# 验证 update_offset 持久化、防软链、损坏 fail-loud 与环境变量配置解析
def test_telegram_offset_persistence_and_config_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    offset_file = tmp_path / "state" / "telegram_offset.json"
    assert load_update_offset(offset_file) == 0

    save_update_offset(offset_file, 108)
    assert load_update_offset(offset_file) == 108

    offset_file.write_text("{corrupt json", encoding="utf-8")
    with pytest.raises(ValueError, match="offset"):
        load_update_offset(offset_file)

    offset_file.write_text(json.dumps({"offset": -5}), encoding="utf-8")
    with pytest.raises(ValueError, match="offset"):
        load_update_offset(offset_file)

    decoy = tmp_path / "decoy.json"
    decoy.write_text(json.dumps({"offset": 99}), encoding="utf-8")
    offset_file.unlink()
    offset_file.symlink_to(decoy)
    with pytest.raises(ValueError, match="符号链接"):
        load_update_offset(offset_file)

    with pytest.raises(ValueError, match="TELEGRAM_ALLOWED_CHAT_ID"):
        TelegramStoredConfig(bot_token="1:abc", allowed_chat_id="not_a_number")

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "1:abc")
    monkeypatch.setenv("TELEGRAM_ALLOWED_CHAT_ID", "-100123")
    monkeypatch.setenv("https_proxy", "http://127.0.0.1:7890")
    cfg = TelegramStoredConfig.from_env()
    assert cfg.allowed_chat_id == "-100123"
    assert cfg.proxy_url == "http://127.0.0.1:7890"


# 验证纯异步启动自动重连：503 -> 429(retry_after=0.0 防热旋) -> 200 恢复，以及 401 永久错误快速停试
async def test_telegram_channel_boot_reconnect_anti_hot_spin_and_401_fail_fast(tmp_path: Path) -> None:
    secret_token = "666666:AA-BOOT-RECONNECT-999"
    mock = _AsyncMockTelegramServer(secret_token)
    await mock.start()
    app = await AssistantApp.create(
        data_root=tmp_path / "data",
        project_root=tmp_path,
        auto_consolidate=False,
        auto_compact=False,
    )
    try:
        # 1) 瞬态 503 + 429(retry_after=0.0) 后自动恢复为 running，且 retry_after=0.0 必遵从退避基值绝不 0ms 热旋
        mock.get_me_sequence = [
            (503, {"ok": False, "description": f"service down {secret_token}"}),
            (429, {"ok": False, "description": "slow down", "parameters": {"retry_after": 0.0}}),
            (200, {"ok": True, "result": {"id": 10, "username": "recovered_bot"}}),
        ]
        cfg = TelegramStoredConfig(
            bot_token=secret_token,
            allowed_chat_id="777",
            api_base=mock.base_url,
            poll_timeout=0,
        )
        statuses: list[ChannelStatusChanged] = []

        # 收集通道生命周期状态变更事件
        def _record_status(ev: BaseEvent) -> None:
            if isinstance(ev, ChannelStatusChanged):
                statuses.append(ev)

        app.bus.subscribe(ChannelStatusChanged, _record_status)
        log_buf = io.StringIO()
        channel = TelegramChannel(
            app=app,
            config=cfg,
            retry_base_seconds=0.05,
            retry_max_seconds=0.1,
            log_stream=log_buf,
        )
        assert isinstance(channel, ChannelAdapter)
        runtime = AssistantRuntime(app, start_scheduler=False, start_watchman=False)
        runtime.register_channel(channel)

        t_start = time.monotonic()
        await runtime.start()
        # start() 必须非阻塞立即返回，绝不拖慢 Web/运行时就绪
        assert (time.monotonic() - t_start) < 0.2
        assert await channel.wait_until_ready(timeout=2.5) is True
        elapsed = time.monotonic() - t_start
        # 两次退避睡眠（0.05s + 0.1s）合计至少 >= 0.12s，证明 retry_after=0.0 未触发热旋
        assert elapsed >= 0.12
        assert mock.get_me_calls == 3
        assert channel.is_ready() is True
        assert channel.status_snapshot()["bot_username"] == "recovered_bot"
        assert any(s.state == "error" and "后台自动重连中" in s.last_error for s in statuses)
        assert any(s.state == "running" for s in statuses)
        assert secret_token not in log_buf.getvalue()
        assert all(secret_token not in s.last_error for s in statuses)
        await runtime.aclose(close_app=False)

        # 2) 永久 401 鉴权错误立即停试（仅调用 1 次 getMe，无后台重连标记，任务自然退出）
        mock.get_me_calls = 0
        mock.get_me_sequence = [
            (401, {"ok": False, "description": f"Unauthorized {secret_token}"}),
        ]
        statuses.clear()
        log_401 = io.StringIO()
        ch_401 = TelegramChannel(
            app=app,
            config=cfg,
            retry_base_seconds=0.02,
            retry_max_seconds=0.05,
            log_stream=log_401,
        )
        await ch_401.start(app.bus, app.channels)
        assert await _wait_until(lambda: ch_401.status_snapshot()["state"] == "error", timeout=2.0)
        assert ch_401._lifecycle_task is not None
        await asyncio.wait_for(ch_401._lifecycle_task, timeout=1.0)
        assert mock.get_me_calls == 1
        assert ch_401.is_ready() is False
        assert "后台自动重连中" not in str(ch_401.status_snapshot()["last_error"])
        assert secret_token not in str(ch_401.status_snapshot()["last_error"])
        assert secret_token not in log_401.getvalue()
        await ch_401.stop()

        # 3) 退避睡眠期间调用 stop() 立即取消退出（绝不睡满 30s）
        mock.get_me_calls = 0
        mock.get_me_sequence = [(503, {"ok": False, "description": "temporary outage"})]
        ch_cancel = TelegramChannel(
            app=app,
            config=cfg,
            retry_base_seconds=30.0,
            retry_max_seconds=60.0,
            log_stream=io.StringIO(),
        )
        await ch_cancel.start(app.bus, app.channels)
        assert await _wait_until(lambda: ch_cancel.status_snapshot()["state"] == "error", timeout=2.0)
        t_stop = time.monotonic()
        await ch_cancel.stop()
        assert (time.monotonic() - t_stop) < 0.5
    finally:
        await app.aclose()
        await mock.aclose()


# 验证单人白名单、未授权 telegram:<other> 故障关闭拦截、完整命令、EventBus /stop 中止零脏写与 deliver 即时取消
async def test_telegram_channel_allowlist_foreign_reject_commands_live_stop_and_deliver_cancel(
    tmp_path: Path,
) -> None:
    secret_token = "888888:AA-XYZ-TOKEN-999"
    mock = _AsyncMockTelegramServer(secret_token)
    await mock.start()
    try:
        cfg_dir = tmp_path / "config"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        (cfg_dir / "tools.json").write_text(
            json.dumps({"plugins": ["plugins/models_dsl.py"], "enabled_tools": ["list_files"]}),
            encoding="utf-8",
        )
        (cfg_dir / "models.dsl").write_text(
            "use deepseek sk-test-primary\nadd openai sk-test-secondary\n",
            encoding="utf-8",
        )
        cfg = TelegramStoredConfig(
            bot_token=secret_token,
            allowed_chat_id="777",
            api_base=mock.base_url,
            poll_timeout=0,
        )
        llm = _FakeAsyncTelegramLLM([("你好，这是 Telegram 助手回复。", [])], cached_tokens=50)
        app = await AssistantApp.create(
            data_root=tmp_path / "data",
            config_path=cfg_dir / "tools.json",
            project_root=Path(__file__).resolve().parent.parent,
            llm=llm,
            auto_consolidate=False,
            auto_compact=False,
            today_fn=lambda: date(2026, 12, 5),
        )
        log_buf = io.StringIO()
        offset_path = tmp_path / "data" / "state" / "telegram_offset.json"
        channel = TelegramChannel(
            app=app,
            config=cfg,
            offset_path=offset_path,
            retry_base_seconds=0.05,
            retry_max_seconds=0.2,
            log_stream=log_buf,
        )
        runtime = AssistantRuntime(app, start_scheduler=False, start_watchman=False)
        runtime.register_channel(channel)

        observed_inbound: list[InboundMessage] = []
        observed_aborts: list[TurnAbortRequested] = []
        observed_states: list[StateChanged] = []

        # 记录总线流经的入站、取消与状态失效事件，证明零绕过 EventBus
        def _tap(ev: BaseEvent) -> None:
            if isinstance(ev, InboundMessage):
                observed_inbound.append(ev)
            elif isinstance(ev, TurnAbortRequested):
                observed_aborts.append(ev)
            elif isinstance(ev, StateChanged):
                observed_states.append(ev)

        app.bus.subscribe((InboundMessage, TurnAbortRequested, StateChanged), _tap)

        try:
            # 1) 归属谓词与未授权外部会话故障关闭拦截（含 mirror_proactive=True 攻击面）
            assert channel.owns("telegram:777") is True
            assert channel.owns("telegram:999999") is False
            assert channel.is_foreign_chat("telegram:999999") is True
            assert channel.is_foreign_chat("telegram:777") is False
            assert channel.is_foreign_chat("web") is False
            assert channel.capabilities.supports_attachments is True
            assert channel.primary_chat_id == "telegram:777"

            await runtime.start()
            assert await channel.wait_until_ready(timeout=2.0) is True

            with pytest.raises(ValueError, match="未授权 Telegram 会话"):
                await channel.deliver(OutboundMessage(chat_id="telegram:999999", text="leak"))
            with pytest.raises(ValueError, match="未授权 Telegram 会话"):
                await channel.deliver(
                    OutboundMessage(chat_id="telegram:999999", text="mirror leak", mirror_proactive=True)
                )
            with pytest.raises(ValueError, match="非本通道归属"):
                await channel.deliver(OutboundMessage(chat_id="web", text="direct leak", mirror_proactive=False))

            # 2) 陌生人、None/bool chat.id、edited_message 均不发射 InboundMessage；授权消息经 EventBus 完成闭环
            mock.updates = [
                {"update_id": 10, "message": {"chat": {"id": 999999}, "text": "陌生人试探"}},
                {"update_id": 11, "message": {"chat": {"id": None}, "text": "空 ID"}},
                {"update_id": 12, "message": {"chat": {"id": True}, "text": "布尔 ID"}},
                {"update_id": 13, "edited_message": {"chat": {"id": 777}, "text": "编辑消息"}},
                {"update_id": 14, "message": {"chat": {"id": 777}, "text": "你好机器人"}},
            ]
            assert await _wait_until(
                lambda: any("你好，这是 Telegram 助手回复。" in str(m["text"]) for m in mock.sent_messages)
            )
            assert llm.calls == 1
            assert len(observed_inbound) == 1 and observed_inbound[0].chat_id == "telegram:777"
            assert "已静默拦截未授权会话消息：chat_id=999999" in log_buf.getvalue()
            assert load_update_offset(offset_path) == 15

            # 3) 验证全部斜杠命令（/help /status /model /memory /watch /watches /new /refresh /unknown）
            before_cmd = len(mock.sent_messages)
            mock.updates.extend(
                [
                    {"update_id": 15, "message": {"chat": {"id": 777}, "text": "/help"}},
                    {"update_id": 16, "message": {"chat": {"id": 777}, "text": "/status"}},
                    {"update_id": 17, "message": {"chat": {"id": 777}, "text": "/model"}},
                    {"update_id": 18, "message": {"chat": {"id": 777}, "text": "/model nope"}},
                    {"update_id": 19, "message": {"chat": {"id": 777}, "text": "/model openai"}},
                    {"update_id": 20, "message": {"chat": {"id": 777}, "text": "/memory"}},
                    {"update_id": 21, "message": {"chat": {"id": 777}, "text": "/watch"}},
                    {"update_id": 22, "message": {"chat": {"id": 777}, "text": "/new"}},
                    {"update_id": 23, "message": {"chat": {"id": 777}, "text": "/refresh"}},
                    {"update_id": 24, "message": {"chat": {"id": 777}, "text": "/nope"}},
                ]
            )
            assert await _wait_until(lambda: len(mock.sent_messages) >= before_cmd + 10)
            texts = [str(m["text"]) for m in mock.sent_messages[before_cmd:]]
            status_msgs = [t for t in texts if "状态：运行中（会话 telegram:777）" in t]
            assert len(status_msgs) == 1
            assert "消息总数：2" in status_msgs[0]
            assert "服务端 KV 命中率：50.0%" in status_msgs[0]
            assert any("已配置模型：deepseek、openai" in t for t in texts)
            assert any("未找到模型 'nope'" in t for t in texts)
            assert any("已热切换当前模型为：openai" in t for t in texts)
            assert any(s.scope == "models" and s.detail == "openai" for s in observed_states)
            assert any("MEMORY.md" in t for t in texts)
            assert any("嘱托清单（WATCH.md）为空" in t for t in texts)
            help_msgs = [t for t in texts if t.startswith("可用命令：")]
            assert len(help_msgs) == 1
            assert "/new - 开启全新空白对话" in help_msgs[0]
            assert "/refresh - 刷新系统提示词" in help_msgs[0]
            assert any("已开启全新空白对话" in t for t in texts)
            assert any("已刷新系统提示词并重置压缩状态。" in t for t in texts)
            assert any("未知命令：/nope" in t for t in texts)
            assert all(str(m["chat_id"]) == "777" for m in mock.sent_messages)

            # 4) 验证 /stop 发射 TurnAbortRequested、立即中止在途回合、清空排队消息且 SQLite 零脏写
            blocking_llm = _FakeAsyncTelegramLLM(block_until_cancelled=True)
            app.llm = blocking_llm
            msg_count_before = await app.state.count_messages(cfg.chat_id)
            mock.updates.extend(
                [
                    {"update_id": 25, "message": {"chat": {"id": 777}, "text": "开始长任务"}},
                    {"update_id": 26, "message": {"chat": {"id": 777}, "text": "排队不该跑的第二句"}},
                ]
            )
            await asyncio.wait_for(blocking_llm.started_event.wait(), timeout=2.0)

            mock.updates.append({"update_id": 27, "message": {"chat": {"id": 777}, "text": "/stop"}})
            assert await _wait_until(
                lambda: any(str(m["text"]) == "已停止本次生成。" for m in mock.sent_messages)
            )
            assert any(ab.chat_id == cfg.chat_id and ab.clear_pending for ab in observed_aborts)
            assert blocking_llm.calls == 1
            assert await app.state.count_messages(cfg.chat_id) == msg_count_before

            # 5) 验证 deliver() 在阻塞发信时毫秒级响应 asyncio.CancelledError
            mock.block_send_message_event = asyncio.Event()
            mock.send_message_entered.clear()
            deliver_task = asyncio.create_task(
                channel.deliver(OutboundMessage(chat_id=cfg.chat_id, text="slow delivery"))
            )
            await asyncio.wait_for(mock.send_message_entered.wait(), timeout=2.0)
            t_cancel = time.monotonic()
            deliver_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await deliver_task
            assert (time.monotonic() - t_cancel) < 0.5
        finally:
            await runtime.aclose()
    finally:
        await mock.aclose()


# 验证热重载 reconfigure、probe 守卫（防已存令牌转发）、/jobs /inbox /log 与定时/值班端到端主动推送与镜像
async def test_telegram_channel_reconfigure_probes_jobs_watch_and_mirror(tmp_path: Path) -> None:
    secret_token = "555555:AA-PROACTIVE-TOKEN-111"
    saved_proxy = "http://alice:SavedProxySecret88@127.0.0.1:7890"
    mock = _AsyncMockTelegramServer(secret_token)
    await mock.start()
    try:
        cfg = TelegramStoredConfig(
            bot_token=secret_token,
            allowed_chat_id="777",
            api_base=mock.base_url,
            poll_timeout=0,
        )
        main_llm = _FakeAsyncTelegramLLM(
            [
                ("", [ToolCall(id="bg-push", name="push_message", arguments=json.dumps({"text": "定时巡检汇总完毕"}))]),
                ("巡检结束", []),
                ("", [ToolCall(id="wake-1", name="push_message", arguments=json.dumps({"text": "【值班唤醒】论文截稿就在明天！"}))]),
                ("已告知用户", []),
            ]
        )
        watch_llm = _FakeAsyncTelegramLLM(
            [
                (
                    json.dumps(
                        {
                            "decisions": [
                                {"id": "evt-000001", "action": "wake", "reason": "命中嘱托"},
                                {"id": "evt-000002", "action": "inbox", "reason": "稍后阅读"},
                            ]
                        },
                        ensure_ascii=False,
                    ),
                    [],
                )
            ]
        )
        fixed_now = datetime(2026, 12, 5, 15, 0, tzinfo=SHANGHAI_TZ)
        app = await AssistantApp.create(
            data_root=tmp_path / "data",
            project_root=tmp_path,
            llm=main_llm,
            watch_llm=watch_llm,
            auto_consolidate=False,
            auto_compact=False,
            today_fn=lambda: fixed_now.date(),
        )
        channel = TelegramChannel(
            app=app,
            config=cfg,
            retry_base_seconds=0.02,
            retry_max_seconds=0.05,
            log_stream=io.StringIO(),
        )
        local_ch = _LocalMirrorSourceChannel()
        runtime = AssistantRuntime(
            app,
            scheduler_interval=0.02,
            watch_interval=0.0,
            start_scheduler=False,
            start_watchman=False,
        )
        runtime.register_channel(local_ch)
        runtime.register_channel(channel)

        try:
            await runtime.start()
            assert await channel.wait_until_ready(timeout=2.0) is True

            # 1) 验证 /jobs 跨会话隔离、取消命令与 SchedulerService 端到端 notify + run
            t0 = datetime(2026, 12, 5, 10, 0, tzinfo=SHANGHAI_TZ)
            job_cancel = app.schedule_store.add_job(
                chat_id=cfg.chat_id,
                kind="notify",
                schedule_type="daily",
                spec="20:00",
                payload="准备取消的晚间提醒",
                now=t0,
            )
            job_notify = app.schedule_store.add_job(
                chat_id=cfg.chat_id,
                kind="notify",
                schedule_type="once",
                spec="2026-12-05 10:05",
                payload="十点零五喝水提醒",
                now=t0,
            )
            job_run = app.schedule_store.add_job(
                chat_id=cfg.chat_id,
                kind="run",
                schedule_type="once",
                spec="2026-12-05 10:05",
                payload="运行一次后台定时汇总",
                now=t0,
            )
            other_job = app.schedule_store.add_job(
                chat_id="other:1",
                kind="notify",
                schedule_type="once",
                spec="2026-12-05 10:05",
                payload="未授权会话任务",
                now=t0,
            )
            before = len(mock.sent_messages)
            mock.updates.extend(
                [
                    {"update_id": 1, "message": {"chat": {"id": 777}, "text": "/jobs"}},
                    {"update_id": 2, "message": {"chat": {"id": 777}, "text": f"/jobs cancel {other_job.job_id}"}},
                    {"update_id": 3, "message": {"chat": {"id": 777}, "text": f"/jobs cancel {job_cancel.job_id}"}},
                    {"update_id": 4, "message": {"chat": {"id": 777}, "text": "/jobs all"}},
                ]
            )
            assert await _wait_until(lambda: len(mock.sent_messages) >= before + 4)
            j_texts = [str(m["text"]) for m in mock.sent_messages[before:]]
            assert any(job_notify.job_id in t and other_job.job_id not in t for t in j_texts)
            assert any("无权取消" in t for t in j_texts)
            assert any(f"已取消定时任务 `{job_cancel.job_id}`" in t for t in j_texts)
            assert any("[cancelled]" in t for t in j_texts)

            await runtime.scheduler_engine.tick(now=datetime(2026, 12, 5, 10, 6, tzinfo=SHANGHAI_TZ))
            assert any("十点零五喝水提醒" in str(m["text"]) for m in mock.sent_messages)
            assert any("定时巡检汇总完毕" in str(m["text"]) for m in mock.sent_messages)
            assert app.schedule_store.get_job(other_job.job_id).status == "active"

            # 2) 验证本地 Web 主动提醒自动镜像至就绪 TelegramChannel
            await runtime.deliver_proactive("web", "本地提醒镜像验证", mirror_proactive=True)
            assert any(m.text == "本地提醒镜像验证" for m in local_ch.delivered)
            assert any("本地提醒镜像验证" in str(m["text"]) for m in mock.sent_messages)

            # 3) 验证 Watchman 唤醒推送与 /inbox /watches /log（含截断、全角拒绝与软链容错）
            app.watch_store.ensure_workspace()
            app.watch_store.watch_file.write_text("# 嘱托\n- 论文截稿务必提醒\n", encoding="utf-8")
            app.watch_store.emit_many(
                [
                    WatchEventDraft(source="local:memory_deadline", title="论文截稿提醒"),
                    WatchEventDraft(source="rss:tech", title="内核架构长文", url="https://example.com/kernel"),
                ],
                now=fixed_now,
            )
            tick_out = await runtime.watchman_engine.tick(now=fixed_now)
            assert tick_out.status == "ok" and tick_out.waked == 1 and tick_out.pushed == 1
            assert any("【值班唤醒】论文截稿就在明天！" in str(m["text"]) for m in mock.sent_messages)

            (app.watch_store.log_dir / "2026-12-04.md").write_text("L" * 9500 + "\nTAIL_MARKER\n", encoding="utf-8")
            before_w = len(mock.sent_messages)
            mock.updates.extend(
                [
                    {"update_id": 5, "message": {"chat": {"id": 777}, "text": "/inbox"}},
                    {"update_id": 6, "message": {"chat": {"id": 777}, "text": "/watches"}},
                    {"update_id": 7, "message": {"chat": {"id": 777}, "text": "/log 2026-12-04"}},
                    {"update_id": 8, "message": {"chat": {"id": 777}, "text": "/log ２０２６-１２-０５"}},
                ]
            )
            assert await _wait_until(
                lambda: len(mock.sent_messages) >= before_w + 5
                and any(
                    "用法：/log [YYYY-MM-DD]" in str(m["text"])
                    for m in mock.sent_messages[before_w:]
                )
            )
            w_joined = "\n".join(str(m["text"]) for m in mock.sent_messages[before_w:])
            assert "内核架构长文" in w_joined and "论文截稿务必提醒" in w_joined
            assert "日志较长，仅展示最近部分" in w_joined and "TAIL_MARKER" in w_joined
            assert "用法：/log [YYYY-MM-DD]" in w_joined

            # 4) 验证运行中同令牌 detect_chat_id 友好提示防 409、防已存令牌转发守卫、test_connection 与热重载 reconfigure
            running_detect = await channel.detect_chat_id(bot_token="")
            assert running_detect["ok"] is False and "轮询中" in str(running_detect["error"])

            with pytest.raises(ValueError, match="禁止将已保存的令牌转发至新地址"):
                await channel.test_connection(bot_token="", api_base="https://evil.example.com")
            with pytest.raises(ValueError, match="禁止将已保存的令牌经变更后的代理路径发送"):
                await channel.detect_chat_id(bot_token="", proxy_url="http://127.0.0.1:9999")

            probe_ok = await channel.test_connection(
                bot_token="",
                send_test_message=True,
            )
            assert probe_ok["ok"] is True and probe_ok["test_message_sent"] is True
            assert probe_ok["bot_username"] == "my_helper_bot"

            # 热停用后允许 detect_chat_id 优先识别私聊 Chat ID，且热切换新 chat_id 立即更新 owns() 与落盘
            disabled_cfg = TelegramStoredConfig(
                bot_token=secret_token,
                allowed_chat_id="777",
                api_base=mock.base_url,
                proxy_url=saved_proxy,
                enabled=False,
                poll_timeout=0,
            )
            snap_dis = await channel.reconfigure(disabled_cfg)
            assert snap_dis["state"] == "disabled"
            assert channel.is_ready() is False

            # 验证改 api_base 省略 proxy_url 时被拦截，防止隐式复用已存代理密码
            with pytest.raises(ValueError, match="禁止自动复用已保存的代理凭据"):
                await channel.test_connection(
                    bot_token="999999:AA-NEW-TOKEN-123",
                    api_base="https://other.example.com",
                )

            mock.updates = [
                {"update_id": 100, "message": {"chat": {"id": -100999, "type": "group", "title": "群"}, "text": "g"}},
                {"update_id": 101, "message": {"chat": {"id": 888, "type": "private", "first_name": "Crane"}, "text": "hi"}},
            ]
            detected = await channel.detect_chat_id(
                bot_token=secret_token,
                api_base=mock.base_url,
                proxy_url="",
            )
            assert detected["ok"] is True and detected["chat_id"] == "888" and detected["chat_name"] == "Crane"

            new_cfg = TelegramStoredConfig(
                bot_token=secret_token,
                allowed_chat_id="888",
                api_base=mock.base_url,
                enabled=True,
                poll_timeout=0,
            )
            await channel.reconfigure(new_cfg)
            assert await channel.wait_until_ready(timeout=2.0) is True
            assert channel.owns("telegram:888") is True
            assert channel.owns("telegram:777") is False
            assert channel.capabilities.default_chat_id == "telegram:888"
        finally:
            await runtime.aclose()
    finally:
        await mock.aclose()


# 纯异步随机风暴并发测试：混入陌生人/异常帧/命令/故障/并发后台推送与随机停机，严守安全与零脏写不变式
async def test_telegram_channel_async_storm_fuzz_and_invariants(tmp_path: Path) -> None:
    rng = random.Random(2026120701)
    secret_token = "777777:AA-STORM-TOKEN-XYZ"
    secret_llm_key = "sk-storm-secret-999"

    for round_idx in range(4):
        mock = _AsyncMockTelegramServer(secret_token)
        await mock.start()
        round_dir = tmp_path / f"round_{round_idx}"
        offset_file = round_dir / "data" / "state" / "telegram_offset.json"
        log_buf = io.StringIO()

        # 模拟带随机异步延迟与偶发含密钥报错的模型
        class _StormAsyncLLM:
            last_usage: TokenUsage | None = None

            # 绑定本轮随机种子
            def __init__(self, seed: int) -> None:
                self._rng = random.Random(seed)

            # 异步产出回复或偶发含密异常
            async def stream(
                self,
                context: Context,
                options: StreamOptions | None = None,
            ) -> AsyncIterator[AssistantMessageEvent]:
                del context, options
                await asyncio.sleep(self._rng.uniform(0.002, 0.015))
                if self._rng.random() < 0.15:
                    raise RuntimeError(f"upstream failed with {secret_llm_key} and {secret_token}")
                text = f"storm-reply-{round_idx}-{self._rng.randint(1, 999)}"
                yield StreamStart()
                yield TextStart(content_index=0)
                yield TextDelta(content_index=0, text=text)
                yield TextEnd(content_index=0, text=text)
                yield StreamDone(
                    reason="stop",
                    message=AssistantMessage(blocks=(TextBlock(text=text),)),
                    usage=TokenUsage(prompt_tokens=80, completion_tokens=16, cached_tokens=40),
                )

            # 兼容关闭协议
            async def aclose(self) -> None:
                return None

        app = await AssistantApp.create(
            data_root=round_dir / "data",
            project_root=tmp_path,
            llm=_StormAsyncLLM(2026120701 + round_idx),
            auto_consolidate=False,
            auto_compact=False,
            today_fn=lambda: date(2026, 12, 5),
        )
        cfg = TelegramStoredConfig(
            bot_token=secret_token,
            allowed_chat_id="777",
            api_base=mock.base_url,
            poll_timeout=0,
        )
        channel = TelegramChannel(
            app=app,
            config=cfg,
            offset_path=offset_file,
            retry_base_seconds=0.005,
            retry_max_seconds=0.02,
            log_stream=log_buf,
        )
        runtime = AssistantRuntime(app, start_scheduler=False, start_watchman=False)
        runtime.register_channel(channel)
        try:
            await runtime.start()
            assert await channel.wait_until_ready(timeout=2.0) is True
            next_uid = 1
            for _ in range(16):
                kind = rng.choices(
                    ["stranger", "bad_shape", "cmd", "chat", "stop_cmd", "fault"],
                    weights=[18, 12, 18, 28, 12, 12],
                    k=1,
                )[0]
                if kind == "stranger":
                    bad_cid = rng.choice([999, -42, None, True, "abc"])
                    mock.updates.append({"update_id": next_uid, "message": {"chat": {"id": bad_cid}, "text": "hi"}})
                    next_uid += 1
                elif kind == "bad_shape":
                    mock.updates.append(
                        rng.choice(
                            [
                                {"update_id": next_uid, "edited_message": {"chat": {"id": 777}, "text": "edit"}},
                                {"update_id": next_uid, "message": {"chat": {"id": 777}, "photo": []}},
                            ]
                        )
                    )
                    next_uid += 1
                elif kind == "cmd":
                    cmd = rng.choice(["/help", "/status", "/inbox", "/watch", "/log", "/new", "/memory", "/unknown"])
                    mock.updates.append({"update_id": next_uid, "message": {"chat": {"id": 777}, "text": cmd}})
                    next_uid += 1
                elif kind == "chat":
                    mock.updates.append(
                        {"update_id": next_uid, "message": {"chat": {"id": 777}, "text": f"msg-{next_uid}"}}
                    )
                    next_uid += 1
                elif kind == "stop_cmd":
                    mock.updates.append({"update_id": next_uid, "message": {"chat": {"id": 777}, "text": "/stop"}})
                    next_uid += 1
                else:
                    fault = rng.choice(["500", "truncated", "429"])
                    if fault == "500":
                        mock.fail_next_500 = True
                    elif fault == "truncated":
                        mock.fail_next_truncated = True
                    else:
                        mock.fail_next_send_429 = 0.005
                await asyncio.sleep(0.005)

            await runtime.aclose(close_app=False)

            assert all(str(m["chat_id"]) == "777" for m in mock.sent_messages)
            all_sent_text = "\n".join(str(m.get("text") or "") for m in mock.sent_messages)
            all_logs = log_buf.getvalue()
            for leaked in (secret_token, secret_llm_key):
                assert leaked not in all_sent_text
                assert leaked not in all_logs

            persisted_offset = load_update_offset(offset_file)
            assert persisted_offset == channel._offset
            assert persisted_offset >= 0

            all_msgs = await app.state.active_messages(cfg.chat_id)
            chat_msgs = [m for m in all_msgs if m["source"] == "chat"]
            assert len(chat_msgs) % 2 == 0
            for idx in range(0, len(chat_msgs), 2):
                assert chat_msgs[idx]["role"] == "user"
                assert chat_msgs[idx + 1]["role"] == "assistant"
        finally:
            await runtime.aclose(close_app=False)
            await app.aclose()
            await mock.aclose()


# 验证薄异步启动脚本 scripts/telegram_bot.py 参数解析、非法值 fail-fast、错误路径关闭 app 与优雅停机
async def test_telegram_bot_script_parser_validation_and_async_shutdown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "telegram_bot.py"
    spec = importlib.util.spec_from_file_location("telegram_bot_script_async_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    parser = mod._build_parser()
    assert "data/workspace/watch/sources/" in parser.format_help()
    assert "sources/probes/" not in parser.format_help()
    parsed = parser.parse_args(
        [
            "--allowed-chat-id",
            "123",
            "--proxy",
            "http://127.0.0.1:7890",
            "--poll-timeout",
            "15",
            "--scheduler-interval",
            "2.5",
            "--watch-interval",
            "120",
            "--enable-watch-probes",
            "--watch-max-wakes",
            "3",
            "--daily-review-time",
            "22:00",
        ]
    )
    assert parsed.allowed_chat_id == "123"
    assert parsed.proxy == "http://127.0.0.1:7890"
    assert parsed.poll_timeout == 15
    assert parsed.scheduler_interval == 2.5
    assert parsed.watch_interval == 120.0
    assert parsed.enable_watch_probes is True
    assert parsed.watch_max_wakes == 3
    assert parsed.daily_review_time == "22:00"

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123456:AA-WATCH-SCRIPT")
    for bad_args, match_pat in (
        (["--allowed-chat-id", "123", "--watch-interval", "-1"], "--watch-interval"),
        (["--allowed-chat-id", "123", "--daily-review-time", "99:99"], "daily_review_time"),
        (["--allowed-chat-id", "123", "--scheduler-interval", "0"], "scheduler_interval"),
    ):
        with pytest.raises(ValueError, match=match_pat):
            await mod._run_async(parser.parse_args(bad_args))

    # 校验启动后半途失败时确定性调用 app.aclose()，绝不泄漏资源
    closed = {"flag": False}
    real_build_app = mod.build_app

    # 包装 build_app 以记录异常退场路径上的 app.aclose()
    async def _tracking_build_app(*args: object, **kwargs: object) -> AssistantApp:
        inst = await real_build_app(*args, **kwargs)
        orig_aclose = inst.aclose

        # 透传关闭并置位断言标志
        async def _wrapped_aclose() -> None:
            closed["flag"] = True
            await orig_aclose()

        monkeypatch.setattr(inst, "aclose", _wrapped_aclose)
        return inst

    # 注入运行时构造失败以检验 finally 回收
    def _boom_runtime(*_a: object, **_kw: object) -> object:
        raise RuntimeError("runtime init boom")

    monkeypatch.setattr(mod, "build_app", _tracking_build_app)
    monkeypatch.setattr(mod, "AssistantRuntime", _boom_runtime)
    with pytest.raises(RuntimeError, match="runtime init boom"):
        await mod._run_async(
            parser.parse_args(
                [
                    "--allowed-chat-id",
                    "123",
                    "--data-dir",
                    str(tmp_path / "bad_start_data"),
                    "--config-dir",
                    str(tmp_path / "empty_cfg"),
                ]
            )
        )
    assert closed["flag"] is True

    # 真实跑通 _run_async 挂载 AssistantRuntime + TelegramChannel 并由 SystemShutdown 优雅停机
    monkeypatch.setattr(mod, "build_app", real_build_app)
    monkeypatch.setattr(mod, "AssistantRuntime", AssistantRuntime)
    live_token = "555555:AA-LIVE-ASYNC-RUNTIME"
    live_mock = _AsyncMockTelegramServer(live_token)
    await live_mock.start()
    try:
        live_mock.block_get_updates_event = asyncio.Event()
        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", live_token)
        captured_runtime: list[AssistantRuntime] = []
        real_rt_cls = AssistantRuntime

        # 捕获运行中的 AssistantRuntime 实例以便在长轮询阻塞后精准触发停机
        def _capture_runtime(*args: object, **kwargs: object) -> AssistantRuntime:
            rt = real_rt_cls(*args, **kwargs)
            captured_runtime.append(rt)
            return rt

        monkeypatch.setattr(mod, "AssistantRuntime", _capture_runtime)

        for watch_val, sub_dir in (("0.5", "live_watch_on"), ("0", "live_watch_off")):
            live_mock.get_updates_entered.clear()
            captured_runtime.clear()
            run_args = parser.parse_args(
                [
                    "--allowed-chat-id",
                    "777",
                    "--api-base",
                    live_mock.base_url,
                    "--poll-timeout",
                    "10",
                    "--scheduler-interval",
                    "0.5",
                    "--watch-interval",
                    watch_val,
                    "--data-dir",
                    str(tmp_path / sub_dir),
                    "--config-dir",
                    str(tmp_path / "live_empty_cfg"),
                ]
            )
            t0 = time.monotonic()
            task = asyncio.create_task(mod._run_async(run_args))
            await asyncio.wait_for(live_mock.get_updates_entered.wait(), timeout=3.0)
            assert len(captured_runtime) == 1
            await captured_runtime[0].request_shutdown("test shutdown")
            rc = await asyncio.wait_for(task, timeout=2.0)
            assert rc == 0
            assert (time.monotonic() - t0) < 2.5
    finally:
        await live_mock.aclose()


# 回归验证并发 start/reconfigure 零孤儿任务零裂脑、注入客户端重启不崩溃、停用态禁投递与 typing 非阻塞发布
async def test_telegram_channel_lifecycle_race_injected_restart_disabled_deliver_and_typing(
    tmp_path: Path,
) -> None:
    from personal_assistant.assistant.events import TurnStarted

    tok_a = "111111:AA_RACE_TOKEN_A_12345"
    tok_b = "222222:AA_RACE_TOKEN_B_12345"
    tok_c = "333333:AA_RACE_TOKEN_C_12345"
    send_hits: list[str] = []
    typing_started = asyncio.Event()
    typing_release = asyncio.Event()

    # 异步 MockTransport：接受三个测试令牌并在 sendChatAction 上人为延时以验证总线不阻塞
    class _RaceAsyncTransport(httpx.AsyncBaseTransport):
        # 处理所有模拟 Bot API 请求
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path.endswith("/getMe"):
                return httpx.Response(200, json={"ok": True, "result": {"id": 1, "username": "race_bot"}})
            if path.endswith("/getUpdates"):
                await asyncio.sleep(0.05)
                return httpx.Response(200, json={"ok": True, "result": []})
            if path.endswith("/sendMessage"):
                send_hits.append(path)
                return httpx.Response(200, json={"ok": True, "result": {"message_id": len(send_hits)}})
            if path.endswith("/sendChatAction"):
                typing_started.set()
                try:
                    await asyncio.wait_for(typing_release.wait(), timeout=5.0)
                except TimeoutError:
                    pass
                return httpx.Response(200, json={"ok": True, "result": True})
            return httpx.Response(404, json={"ok": False, "description": "not found"})

    transport = _RaceAsyncTransport()

    # 注入共享异步传输层的客户端工厂
    def _factory(tok: str, api_base: str, proxy_url: str, timeout: float) -> TelegramClient:
        return TelegramClient(
            tok,
            api_base=api_base,
            proxy_url=proxy_url,
            timeout=timeout,
            transport=transport,
        )

    app = await AssistantApp.create(
        data_root=tmp_path / "race_data",
        project_root=tmp_path,
        auto_consolidate=False,
        auto_compact=False,
    )
    try:
        # 含挂起点（await asyncio.sleep）的异步观测者，放大并发 start() 窗口
        async def _slow_observer(ev: BaseEvent) -> None:
            del ev
            await asyncio.sleep(0.02)

        app.bus.subscribe(ChannelStatusChanged, _slow_observer)

        cfg_a = TelegramStoredConfig(bot_token=tok_a, allowed_chat_id="101", api_base="https://tg.test", poll_timeout=0)
        cfg_b = TelegramStoredConfig(bot_token=tok_b, allowed_chat_id="202", api_base="https://tg.test", poll_timeout=0)
        cfg_c = TelegramStoredConfig(bot_token=tok_c, allowed_chat_id="303", api_base="https://tg.test", poll_timeout=0)

        # 1) 并发 start() 不得产生孤儿 telegram-channel-lifecycle 任务，stop() 后彻底归零
        ch = TelegramChannel(
            app=app,
            config=cfg_a,
            client_factory=_factory,
            retry_base_seconds=0.05,
            retry_max_seconds=0.1,
            log_stream=io.StringIO(),
        )
        await asyncio.gather(ch.start(app.bus, app.channels), ch.start(app.bus, app.channels))
        alive_before = [t for t in asyncio.all_tasks() if t.get_name() == "telegram-channel-lifecycle" and not t.done()]
        assert len(alive_before) == 1
        await ch.stop()
        alive_after = [t for t in asyncio.all_tasks() if t.get_name() == "telegram-channel-lifecycle" and not t.done()]
        assert alive_after == []

        # 2) 并发 reconfigure(cfg_b) 与 reconfigure(cfg_c) 必须严格串行，配置、活跃客户端与脱敏器三方一致零裂脑
        await ch.start(app.bus, app.channels)
        await asyncio.gather(
            ch.reconfigure(cfg_b, persist=False),
            ch.reconfigure(cfg_c, persist=False),
        )
        assert await ch.wait_until_ready(timeout=2.0) is True
        active_cfg = ch.config
        assert active_cfg is not None
        assert ch._client is not None
        assert ch._client._bot_token == active_cfg.bot_token
        assert active_cfg.bot_token not in app.bus.redactor.redact_text(f"leak={active_cfg.bot_token}")
        alive_reconf = [t for t in asyncio.all_tasks() if t.get_name() == "telegram-channel-lifecycle" and not t.done()]
        assert len(alive_reconf) == 1

        # 3) _on_turn_started 发送 typing 不得阻塞 EventBus.publish(TurnStarted)，且 stop() 清理全部辅助任务
        t_pub = time.monotonic()
        await app.bus.publish(TurnStarted(chat_id=active_cfg.chat_id, channel_id="telegram", correlation_id="c-typ"))
        assert (time.monotonic() - t_pub) < 0.1
        await asyncio.wait_for(typing_started.wait(), timeout=2.0)
        await ch.stop()
        typing_release.set()
        assert [t for t in asyncio.all_tasks() if t.get_name().startswith("telegram-typing:") and not t.done()] == []

        # 4) 注入客户端经 stop() 后再次 start() 必须新建客户端绝不因已关闭客户端崩溃
        inj = TelegramClient(tok_a, api_base="https://tg.test", transport=transport)
        ch_inj = TelegramChannel(
            app=app,
            config=cfg_a,
            client=inj,
            client_factory=_factory,
            retry_base_seconds=0.05,
            retry_max_seconds=0.1,
            log_stream=io.StringIO(),
        )
        await ch_inj.start(app.bus, app.channels)
        assert await ch_inj.wait_until_ready(timeout=2.0) is True
        await ch_inj.stop()
        await ch_inj.start(app.bus, app.channels)
        assert await ch_inj.wait_until_ready(timeout=2.0) is True
        assert ch_inj._client is not None and ch_inj._client is not inj
        await ch_inj.stop()

        # 5) enabled=False 通道即使注入了客户端，deliver() 仍必须故障关闭拒发（0 次 HTTP sendMessage）
        send_hits.clear()
        inj_dis = TelegramClient(tok_a, api_base="https://tg.test", transport=transport)
        cfg_dis = TelegramStoredConfig(
            bot_token=tok_a,
            allowed_chat_id="101",
            api_base="https://tg.test",
            enabled=False,
            poll_timeout=0,
        )
        ch_dis = TelegramChannel(
            app=app,
            config=cfg_dis,
            client=inj_dis,
            client_factory=_factory,
            log_stream=io.StringIO(),
        )
        await ch_dis.start(app.bus, app.channels)
        with pytest.raises(RuntimeError, match="未就绪"):
            await ch_dis.deliver(OutboundMessage(chat_id="telegram:101", text="should not send"))
        assert send_hits == []
        await ch_dis.stop()
    finally:
        await app.aclose()


# 端到端回归：验证 Telegram /new 开启真正空白上下文（清旧消息与摘要、零空 system-reminder、保留可检索历史与沉淀游标）且 /refresh 保留上下文
async def test_telegram_slash_new_vs_refresh_context_isolation(tmp_path: Path) -> None:
    from personal_assistant.ai import UserMessage
    from plugins.tools.history_tools import execute_search_chat_history

    secret_token = "999111:AA-REAL-NEW-CMD-TEST"
    mock = _AsyncMockTelegramServer(secret_token)
    await mock.start()
    try:
        cfg = TelegramStoredConfig(
            bot_token=secret_token,
            allowed_chat_id="777",
            api_base=mock.base_url,
            poll_timeout=0,
        )
        llm = _FakeAsyncTelegramLLM(
            [
                ("收到，记住暗号 OrionStar99。", []),
                ("继续讨论中。", []),
                ("这是全新空白话题的回复。", []),
                ("连续 /new 后的全新回复。", []),
            ]
        )
        app = await AssistantApp.create(
            data_root=tmp_path / "data",
            project_root=Path(__file__).resolve().parent.parent,
            llm=llm,
            auto_consolidate=False,
            auto_compact=False,
            today_fn=lambda: date(2026, 12, 8),
        )
        observed_states: list[StateChanged] = []

        # 记录总线状态变更事件，验证 /new 发布 sessions 失效事件
        def _tap_state(ev: BaseEvent) -> None:
            if isinstance(ev, StateChanged):
                observed_states.append(ev)

        app.bus.subscribe(StateChanged, _tap_state)
        channel = TelegramChannel(
            app=app,
            config=cfg,
            offset_path=tmp_path / "data" / "state" / "telegram_offset.json",
            retry_base_seconds=0.05,
            retry_max_seconds=0.1,
            log_stream=io.StringIO(),
        )
        runtime = AssistantRuntime(app, start_scheduler=False, start_watchman=False)
        runtime.register_channel(channel)
        # 轮询等待指定会话已持久化消息数达到目标值
        async def _wait_msg_count(expected: int, *, timeout: float = 4.0) -> bool:
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if await app.state.count_messages(cfg.chat_id) >= expected:
                    return True
                await asyncio.sleep(0.01)
            return await app.state.count_messages(cfg.chat_id) >= expected

        try:
            await runtime.start()
            assert await channel.wait_until_ready(timeout=2.0) is True

            # 0) 空会话先发 /new 必须幂等成功且不写入多余消息
            mock.updates.append({"update_id": 1, "message": {"chat": {"id": 777}, "text": "/new"}})
            assert await _wait_until(
                lambda: any("已开启全新空白对话" in str(m["text"]) for m in mock.sent_messages)
            )
            comp_empty, active_empty = await app.state.get_context_snapshot(cfg.chat_id)
            assert comp_empty["summary"] == ""
            assert comp_empty["compacted_until_id"] == 0
            assert active_empty == []

            # 1) 首轮正常对话并注入前情压缩摘要、降级标记与独立沉淀游标
            mock.updates.append(
                {"update_id": 2, "message": {"chat": {"id": 777}, "text": "我的专属暗号是 OrionStar99"}}
            )
            assert await _wait_until(lambda: llm.calls == 1)
            assert await _wait_msg_count(2)
            await app.state.save_compaction(cfg.chat_id, "早期前情摘要：猫娘人设与白名单限制。", 0)
            await app.state.record_compaction_failure(cfg.chat_id, retry_budget=1)
            await app.state.advance_consolidation_cursor(cfg.chat_id, 1)
            app.memory.save_rule("回复保持简明", "回复尽量简短。")

            # 2) /refresh 仅刷新系统提示词并解除降级，必须保留活跃历史与前情摘要
            before_ref = len(mock.sent_messages)
            mock.updates.append({"update_id": 3, "message": {"chat": {"id": 777}, "text": "/refresh"}})
            assert await _wait_until(lambda: len(mock.sent_messages) >= before_ref + 1)
            assert str(mock.sent_messages[-1]["text"]) == "已刷新系统提示词并重置压缩状态。"
            assert (await app.state.get_compaction(cfg.chat_id))["degraded"] is False

            mock.updates.append({"update_id": 4, "message": {"chat": {"id": 777}, "text": "接着刚才聊"}})
            assert await _wait_until(lambda: llm.calls == 2)
            assert await _wait_msg_count(4)
            ctx_after_refresh = llm.contexts[1]
            refresh_dump = "\n".join(
                m.content if isinstance(m, UserMessage) else getattr(m, "text", "")
                for m in ctx_after_refresh.messages
            )
            assert "OrionStar99" in refresh_dump
            assert "早期前情摘要：猫娘人设与白名单限制。" in refresh_dump
            assert "<system-reminder>" in refresh_dump
            assert "回复保持简明" in ctx_after_refresh.system_prompt

            # 3) /new 开启真正空白对话：清旧消息与摘要、发 clear_session_context 变更、刷新提示词、不删历史且不改沉淀游标
            await app.state.record_compaction_failure(cfg.chat_id, retry_budget=1)
            app.memory.save_rule("新对话强制直奔主题", "首句直给结论。")
            observed_states.clear()
            before_new = len(mock.sent_messages)
            mock.updates.append({"update_id": 5, "message": {"chat": {"id": 777}, "text": "/new"}})
            assert await _wait_until(lambda: len(mock.sent_messages) >= before_new + 1)
            assert str(mock.sent_messages[-1]["text"]) == (
                "已开启全新空白对话（历史聊天记录已保留，不会再带入当前上下文）。"
            )
            assert any(
                s.scope == "sessions" and s.chat_id == cfg.chat_id and s.detail == "clear_session_context"
                for s in observed_states
            )
            comp_cleared, active_cleared = await app.state.get_context_snapshot(cfg.chat_id)
            assert comp_cleared["summary"] == ""
            assert comp_cleared["compacted_until_id"] == 4
            assert comp_cleared["retry_failures"] == 0
            assert comp_cleared["degraded"] is False
            assert active_cleared == []

            mock.updates.append({"update_id": 6, "message": {"chat": {"id": 777}, "text": "开始全新话题：量子计算"}})
            assert await _wait_until(lambda: llm.calls == 3)
            assert await _wait_msg_count(6)
            ctx_after_new = llm.contexts[2]
            assert len(ctx_after_new.messages) == 1
            assert isinstance(ctx_after_new.messages[0], UserMessage)
            only_msg = ctx_after_new.messages[0].content
            assert "开始全新话题：量子计算" in only_msg
            assert "OrionStar99" not in only_msg
            assert "猫娘人设" not in only_msg
            assert "<system-reminder>" not in only_msg
            assert "新对话强制直奔主题" in ctx_after_new.system_prompt

            # 4) 连续两次 /new 幂等，且历史消息仍完整保留可检索、沉淀游标原封未动
            before_dup = len(mock.sent_messages)
            mock.updates.extend(
                [
                    {"update_id": 7, "message": {"chat": {"id": 777}, "text": "/new"}},
                    {"update_id": 8, "message": {"chat": {"id": 777}, "text": "/new"}},
                ]
            )
            assert await _wait_until(lambda: len(mock.sent_messages) >= before_dup + 2)
            assert (await app.state.get_compaction(cfg.chat_id))["compacted_until_id"] == 6
            mock.updates.append({"update_id": 9, "message": {"chat": {"id": 777}, "text": "再次新开第一句"}})
            assert await _wait_until(lambda: llm.calls == 4)
            assert await _wait_msg_count(8)
            assert len(llm.contexts[3].messages) == 1
            assert await app.state.count_messages(cfg.chat_id) == 8
            assert (await app.state.get_consolidation_cursor(cfg.chat_id))["consolidated_until_id"] == 1
            recalled = await execute_search_chat_history(
                app.state.db_path, "OrionStar99", chat_id=cfg.chat_id
            )
            assert "OrionStar99" in recalled
        finally:
            await runtime.aclose()
    finally:
        await mock.aclose()


# 并发回归（Must-Fix #1 & #2）：Telegram 在途回合+排队消息及在途附件下载期间发送 /new，零旧回复/旧消息/附件泄漏进新空白会话
async def test_telegram_slash_new_aborts_inflight_turn_queue_and_attachment_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from personal_assistant.ai import UserMessage

    secret_token = "999222:AA-INFLIGHT-NEW-RACE-TEST"
    mock = _AsyncMockTelegramServer(secret_token)
    await mock.start()
    try:
        cfg = TelegramStoredConfig(
            bot_token=secret_token,
            allowed_chat_id="777",
            api_base=mock.base_url,
            poll_timeout=0,
        )
        turn2_entered = asyncio.Event()
        turn2_cancelled = asyncio.Event()
        contexts_seen: list[Context] = []

        # 第 2 次调用阻塞等待原生取消，其余轮次按脚本返回回复并记录 Context
        class _GatedSecondTurnLLM:
            last_usage = None

            # 初始化调用计数与回复脚本
            def __init__(self) -> None:
                self.calls = 0
                self._replies = [
                    "旧回合 1 回复",
                    "不应发出的慢回合 2 回复",
                    "新空白会话首轮回复",
                ]

            # 流式输出，第 2 次调用挂起等待 /new 发起的取消信号
            async def stream(
                self,
                context: Context,
                options: StreamOptions | None = None,
            ) -> AsyncIterator[AssistantMessageEvent]:
                del options
                contexts_seen.append(context)
                self.calls += 1
                if self.calls == 2:
                    turn2_entered.set()
                    try:
                        await asyncio.Future()
                    except asyncio.CancelledError:
                        turn2_cancelled.set()
                        raise
                text = self._replies[0] if self.calls == 1 else self._replies[2]
                msg = AssistantMessage.from_text(text, stop_reason="stop")
                yield StreamStart()
                yield TextStart(content_index=0)
                yield TextDelta(content_index=0, text=text)
                yield TextEnd(content_index=0, text=text)
                yield StreamDone(reason="stop", message=msg)

            # 兼容异步资源释放协议
            async def aclose(self) -> None:
                return None

        llm = _GatedSecondTurnLLM()
        app = await AssistantApp.create(
            data_root=tmp_path / "data",
            project_root=Path(__file__).resolve().parent.parent,
            llm=llm,
            auto_consolidate=False,
            auto_compact=False,
            today_fn=lambda: date(2026, 12, 8),
        )
        channel = TelegramChannel(
            app=app,
            config=cfg,
            offset_path=tmp_path / "data" / "state" / "telegram_offset.json",
            retry_base_seconds=0.05,
            retry_max_seconds=0.1,
            log_stream=io.StringIO(),
        )
        runtime = AssistantRuntime(app, start_scheduler=False, start_watchman=False)
        runtime.register_channel(channel)
        try:
            await runtime.start()
            assert await channel.wait_until_ready(timeout=2.0) is True

            # 1) 先建立旧历史 Turn 1
            mock.updates.append(
                {"update_id": 1, "message": {"chat": {"id": 777}, "text": "OldCatgirlPersona 历史对话"}}
            )
            assert await _wait_until(
                lambda: any(str(m["text"]) == "旧回合 1 回复" for m in mock.sent_messages)
            )
            assert await app.state.count_messages(cfg.chat_id) == 2

            # 2) 发送慢消息 Turn 2 与紧随排队消息 Turn 3，在 Turn 2 阻塞于模型流期间发送 /new
            mock.updates.extend(
                [
                    {"update_id": 2, "message": {"chat": {"id": 777}, "text": "慢回合2 OldSlowMsg"}},
                    {"update_id": 3, "message": {"chat": {"id": 777}, "text": "排队回合3 OldQueuedMsg"}},
                ]
            )
            await asyncio.wait_for(turn2_entered.wait(), timeout=2.0)

            before_new = len(mock.sent_messages)
            mock.updates.append({"update_id": 4, "message": {"chat": {"id": 777}, "text": "/new"}})
            assert await _wait_until(
                lambda: any(
                    "已开启全新空白对话" in str(m["text"]) for m in mock.sent_messages[before_new:]
                )
            )
            assert turn2_cancelled.is_set() is True
            # /new 确认必须是最新一条发出的消息，旧慢回合与排队消息均不得在 /new 后回推或落库
            assert str(mock.sent_messages[-1]["text"]) == (
                "已开启全新空白对话（历史聊天记录已保留，不会再带入当前上下文）。"
            )
            assert not any("不应发出的慢回合 2 回复" in str(m["text"]) for m in mock.sent_messages)
            assert llm.calls == 2
            assert await app.state.count_messages(cfg.chat_id) == 2
            comp_after_turn_new, active_after_turn_new = await app.state.get_context_snapshot(cfg.chat_id)
            assert comp_after_turn_new["summary"] == ""
            assert comp_after_turn_new["compacted_until_id"] == 2
            assert active_after_turn_new == []

            # 3) 新会话首问必须完全空白（仅 1 条当前用户消息，0 旧消息/旧回复/摘要）
            mock.updates.append(
                {"update_id": 5, "message": {"chat": {"id": 777}, "text": "全新空白首问 FreshTopic"}}
            )
            assert await _wait_until(
                lambda: any(str(m["text"]) == "新空白会话首轮回复" for m in mock.sent_messages)
            )
            ctx_fresh = contexts_seen[-1]
            assert len(ctx_fresh.messages) == 1
            assert isinstance(ctx_fresh.messages[0], UserMessage)
            assert "FreshTopic" in ctx_fresh.messages[0].content
            assert "OldCatgirlPersona" not in ctx_fresh.messages[0].content
            assert "OldSlowMsg" not in ctx_fresh.messages[0].content
            assert "OldQueuedMsg" not in ctx_fresh.messages[0].content
            assert "<system-reminder>" not in ctx_fresh.messages[0].content

            # 4) 在途附件下载（_inbound_tasks）期间发送 /new：必须取消并等待下载退场，零入站派发、零模型调用
            dl_entered = asyncio.Event()
            dl_cancelled = asyncio.Event()

            # 模拟挂起的入站附件下载协程，验证 /new 能取消并等待其彻底退出
            async def _hanging_download(_attachments: object) -> list[object]:
                dl_entered.set()
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    dl_cancelled.set()
                    raise
                return []  # pragma: no cover

            with monkeypatch.context() as mp:
                mp.setattr(channel, "_download_inbound_attachments", _hanging_download)
                calls_before_dl = llm.calls
                msgs_before_dl = await app.state.count_messages(cfg.chat_id)
                mock.updates.append(
                    {
                        "update_id": 6,
                        "message": {
                            "chat": {"id": 777},
                            "caption": "在途附件旧说明",
                            "document": {
                                "file_id": "doc-hang-1",
                                "file_name": "notes.txt",
                                "mime_type": "text/plain",
                                "file_size": 32,
                            },
                        },
                    }
                )
                await asyncio.wait_for(dl_entered.wait(), timeout=2.0)

                before_new_dl = len(mock.sent_messages)
                mock.updates.append({"update_id": 7, "message": {"chat": {"id": 777}, "text": "/new"}})
                assert await _wait_until(
                    lambda: any(
                        "已开启全新空白对话" in str(m["text"])
                        for m in mock.sent_messages[before_new_dl:]
                    )
                )
                assert dl_cancelled.is_set() is True
                assert len(channel._inbound_tasks) == 0
                assert str(mock.sent_messages[-1]["text"]) == (
                    "已开启全新空白对话（历史聊天记录已保留，不会再带入当前上下文）。"
                )
                await asyncio.sleep(0.05)
                assert llm.calls == calls_before_dl
                assert await app.state.count_messages(cfg.chat_id) == msgs_before_dl
                assert await app.state.active_messages(cfg.chat_id) == []
        finally:
            await runtime.aclose()
    finally:
        await mock.aclose()


# 验证 TelegramClient.send_message(parse_mode=...) 与 send_formatted_message 的 HTML 发送、HTTP 400 纯文本兜底与非 400 照常上抛
async def test_telegram_client_send_formatted_message_400_fallback_and_error_propagation() -> None:
    secret_token = "444555:AA-FORMAT-FALLBACK-999"
    mock = _AsyncMockTelegramServer(secret_token)
    await mock.start()
    try:
        async with TelegramClient(secret_token, api_base=mock.base_url, timeout=5.0) as client:
            # 1) send_message 默认不带 parse_mode，显式传 parse_mode="HTML" 时原样透传
            await client.send_message("42", "plain default")
            assert "parse_mode" not in mock.sent_messages[-1]
            await client.send_message("42", "<b>explicit</b>", parse_mode="HTML")
            assert mock.sent_messages[-1]["parse_mode"] == "HTML"
            assert mock.sent_messages[-1]["text"] == "<b>explicit</b>"

            # 2) send_formatted_message 正常带 parse_mode="HTML" 并附带脚注
            sent_ok = await client.send_formatted_message(
                "42",
                "## 标题\n查看 [文档](https://example.com)",
                footer_html="<i>⚡ 120 tok（入 100 / 出 20）· 缓存 50.0%</i>",
                footer_plain="⚡ 120 tok（入 100 / 出 20）· 缓存 50.0%",
            )
            assert len(sent_ok) == 1
            msg_ok = mock.sent_messages[-1]
            assert msg_ok["parse_mode"] == "HTML"
            assert '<b>标题</b>\n查看 <a href="https://example.com">文档</a>' in str(msg_ok["text"])
            assert "<i>⚡ 120 tok（入 100 / 出 20）· 缓存 50.0%</i>" in str(msg_ok["text"])

            # 3) HTTP 400 时自动退回不带 parse_mode 的纯文本 plain_chunk（含纯文本脚注）重发，防吞消息
            mock.fail_next_send_400_html = True
            before_sent = len(mock.sent_messages)
            sent_fb = await client.send_formatted_message(
                "42",
                "请看 **重要说明**",
                footer_html="<i>⚡ 120 tok（入 100 / 出 20）· 缓存 50.0%</i>",
                footer_plain="⚡ 120 tok（入 100 / 出 20）· 缓存 50.0%",
            )
            assert len(sent_fb) == 1
            assert len(mock.rejected_messages) == 1
            assert mock.rejected_messages[-1]["parse_mode"] == "HTML"
            assert len(mock.sent_messages) == before_sent + 1
            fb_msg = mock.sent_messages[-1]
            assert "parse_mode" not in fb_msg
            assert fb_msg["text"] == "请看 **重要说明**\n\n⚡ 120 tok（入 100 / 出 20）· 缓存 50.0%"

            # 4) 401/403/429/500 与 CancelledError 绝不走纯文本兜底，照常上抛
            for err_code in (401, 403):
                mock.fail_next_send_status = err_code
                with pytest.raises(TelegramAPIError) as exc_auth:
                    await client.send_formatted_message("42", f"**err {err_code}**")
                assert exc_auth.value.status_code == err_code

            mock.fail_next_send_429 = 2.5
            with pytest.raises(TelegramAPIError) as exc_429:
                await client.send_formatted_message("42", "**rate limit**")
            assert exc_429.value.status_code == 429
            assert exc_429.value.retry_after == 2.5

            mock.fail_next_500 = True
            with pytest.raises(TelegramAPIError) as exc_500:
                await client.send_formatted_message("42", "**server error**")
            assert exc_500.value.status_code == 500

            # 5) 多块发送中仅第 2 块报 400：只兜底第 2 块，绝不重发已成功的第 1 块
            mock.sent_messages.clear()
            mock.rejected_messages.clear()
            mock.send_call_count = 0
            mock.fail_send_400_on_call = 2
            two_chunk_md = ("第一块内容\n\n" * 600).strip() + "\n\n**第二块收尾**"
            sent_multi = await client.send_formatted_message("42", two_chunk_md)
            assert len(sent_multi) == 2
            assert len(mock.rejected_messages) == 1
            assert len(mock.sent_messages) == 2
            assert mock.sent_messages[0].get("parse_mode") == "HTML"
            assert "parse_mode" not in mock.sent_messages[1]
            assert "**第二块收尾**" in str(mock.sent_messages[1]["text"])

            # 6) 严格按 UTF-16 4096 校验发信：3000 枚 emoji 与空代码块均一次合法送达且零裸标签泄露
            mock.sent_messages.clear()
            mock.rejected_messages.clear()
            mock.enforce_utf16_limit = True
            sent_rockets = await client.send_formatted_message("42", "🚀" * 3000)
            assert len(sent_rockets) == 2
            assert mock.rejected_messages == []

            mock.fail_next_send_400_html = True
            sent_empty_code = await client.send_formatted_message("42", "```\n```")
            assert len(sent_empty_code) == 1
            assert "<pre>" not in str(mock.sent_messages[-1]["text"])
            assert str(mock.sent_messages[-1]["text"]).strip() == "```\n```"
            mock.enforce_utf16_limit = False

            # 7) send_formatted_message 遭遇网络超时与 asyncio.CancelledError 均直接上抛绝不兜底吞错
            # 模拟确定性读超时传输层，避免墙钟超时在覆盖率 trace 负载下竞态抖动
            def _timeout_transport(_request: httpx.Request) -> httpx.Response:
                raise httpx.ReadTimeout("simulated read timeout")

            async with TelegramClient(
                secret_token,
                api_base="https://api.telegram.test",
                transport=httpx.MockTransport(_timeout_transport),
            ) as timeout_client:
                with pytest.raises(TelegramAPIError) as exc_to:
                    await timeout_client.send_formatted_message("42", "**timeout me**")
                assert exc_to.value.status_code is None

            block_ev = asyncio.Event()
            mock.block_send_message_event = block_ev
            mock.send_message_entered.clear()
            cancel_task = asyncio.create_task(client.send_formatted_message("42", "**cancel me**"))
            await asyncio.wait_for(mock.send_message_entered.wait(), timeout=2.0)
            cancel_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await cancel_task
            block_ev.set()
            mock.block_send_message_event = None
    finally:
        await mock.aclose()


# 端到端验证：Telegram 对话出站渲染 HTML + Token/缓存脚注、SQLite 零脚注污染、主动推送无脚注且斜杠命令仍走纯文本
async def test_telegram_rich_html_usage_footer_proactive_and_sqlite_purity(tmp_path: Path) -> None:
    secret_token = "333444:AA-RICH-USAGE-E2E-777"
    mock = _AsyncMockTelegramServer(secret_token)
    await mock.start()
    try:
        cfg = TelegramStoredConfig(
            bot_token=secret_token,
            allowed_chat_id="777",
            api_base=mock.base_url,
            poll_timeout=0,
        )
        rich_reply = (
            "## 电脑配置与热门项目\n\n"
            "| 硬件 | 型号 |\n"
            "| --- | --- |\n"
            "| **CPU** | `i7_13650HX` |\n\n"
            "| 排名 | 项目 | 简介 |\n"
            "| --- | --- | --- |\n"
            "| 1. | [python/cpython](https://github.com/python/cpython) | 解释器 |\n\n"
            "保留 `chat_id` 与 __init__。\n"
            "```python\n"
            "print(1 < 2)\n"
            "```"
        )
        llm = _FakeAsyncTelegramLLM(
            [(rich_reply, [])],
            prompt_tokens=2480,
            completion_tokens=146,
            cached_tokens=2113,
        )
        app = await AssistantApp.create(
            data_root=tmp_path / "data",
            project_root=Path(__file__).resolve().parent.parent,
            llm=llm,
            auto_consolidate=False,
            auto_compact=False,
            today_fn=lambda: date(2026, 12, 8),
        )
        channel = TelegramChannel(
            app=app,
            config=cfg,
            offset_path=tmp_path / "data" / "state" / "telegram_offset.json",
            retry_base_seconds=0.05,
            retry_max_seconds=0.1,
            log_stream=io.StringIO(),
        )
        runtime = AssistantRuntime(app, start_scheduler=False, start_watchman=False)
        runtime.register_channel(channel)
        try:
            await runtime.start()
            assert await channel.wait_until_ready(timeout=2.0) is True

            # 1) 真实入站对话回合：出站带 parse_mode="HTML"、排版 HTML 与单轮 Token/缓存脚注
            mock.updates.append(
                {"update_id": 1, "message": {"chat": {"id": 777}, "text": "给我汇总配置和项目"}}
            )
            assert await _wait_until(lambda: len(mock.sent_messages) >= 1)
            chat_msg = mock.sent_messages[-1]
            assert chat_msg["parse_mode"] == "HTML"
            sent_html = str(chat_msg["text"])
            assert "<b>电脑配置与热门项目</b>" in sent_html
            assert "• <b>CPU</b>：<code>i7_13650HX</code>" in sent_html
            assert '<b>1. <a href="https://github.com/python/cpython">python/cpython</a></b>' in sent_html
            assert '<pre><code class="language-python">print(1 &lt; 2)</code></pre>' in sent_html
            assert "__init__" in sent_html
            assert "<i>⚡ 2,626 tok（入 2,480 / 出 146）· 缓存 85.2%</i>" in sent_html

            # 2) SQLite 历史仅保存原始回复文本，绝不含 Token 脚注与 HTML 渲染污染
            db_msgs = await app.state.active_messages(cfg.chat_id)
            assistant_rows = [m for m in db_msgs if m["role"] == "assistant"]
            assert len(assistant_rows) == 1
            stored_reply = str(assistant_rows[0]["content"])
            assert stored_reply == rich_reply
            assert "⚡" not in stored_reply
            assert "缓存 85.2%" not in stored_reply

            # 3) 主动推送（source="proactive"）渲染 HTML 但绝不带 Token 脚注
            before_proactive = len(mock.sent_messages)
            await runtime.deliver_proactive(
                cfg.chat_id,
                "### 值班提醒\n发现 **重要更新**，详见 [链接](https://example.com/news)",
                source="proactive",
                mirror_proactive=False,
            )
            assert len(mock.sent_messages) == before_proactive + 1
            pro_msg = mock.sent_messages[-1]
            assert pro_msg["parse_mode"] == "HTML"
            pro_html = str(pro_msg["text"])
            assert "<b>值班提醒</b>" in pro_html
            assert '<b>重要更新</b>' in pro_html
            assert '<a href="https://example.com/news">链接</a>' in pro_html
            assert "⚡" not in pro_html and "tok" not in pro_html

            # 4) 斜杠命令经 _safe_deliver 保持纯文本，不附带 parse_mode 与脚注
            before_help = len(mock.sent_messages)
            mock.updates.append({"update_id": 2, "message": {"chat": {"id": 777}, "text": "/help"}})
            assert await _wait_until(lambda: len(mock.sent_messages) >= before_help + 1)
            help_msg = mock.sent_messages[-1]
            assert "parse_mode" not in help_msg
            assert str(help_msg["text"]).startswith("可用命令：")
            assert "⚡" not in str(help_msg["text"])
        finally:
            await runtime.aclose()
    finally:
        await mock.aclose()
