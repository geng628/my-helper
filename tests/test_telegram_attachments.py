"""纯异步 Telegram 文档/图片收发闭环、原生 httpx multipart 上传、有界下载与全链路脱敏离线测试。"""
from __future__ import annotations

import asyncio
import io
import json
import os
import time
from collections.abc import AsyncIterator, Callable
from email.parser import BytesParser
from email.policy import default as email_default_policy
from pathlib import Path

import httpx
import pytest

from personal_assistant.ai import (
    AssistantMessage,
    AssistantMessageEvent,
    Context,
    StreamDone,
    StreamOptions,
    TextDelta,
    ToolCall,
    UserMessage,
)
from personal_assistant.assistant.app import AssistantApp
from personal_assistant.assistant.attachments import MAX_ATTACHMENT_BYTES
from personal_assistant.assistant.channels.telegram import (
    TelegramChannel,
    parse_telegram_incoming_message,
)
from personal_assistant.assistant.channels.telegram_config import TelegramStoredConfig
from personal_assistant.assistant.runtime import AssistantRuntime
from personal_assistant.assistant.telegram_client import (
    TELEGRAM_MAX_PHOTO_BYTES,
    TelegramAPIError,
    TelegramClient,
)
from personal_assistant.shared.primitives import REPO_ROOT

_PNG_BYTES = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR-telegram-test-png"
_JPEG_BYTES = b"\xff\xd8\xff\xe0\x00\x10JFIF-telegram-test-jpg"


# 异步轮询等待条件成立（避免盲目 sleep）
async def _wait_until(predicate: Callable[[], bool], *, timeout: float = 4.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.01)
    return bool(predicate())


# 解析标准 HTTP multipart/form-data 请求体为字段字典与文件信息字典
def _parse_multipart_body(
    content_type: str,
    body: bytes,
) -> tuple[dict[str, str], dict[str, dict[str, object]]]:
    raw_msg = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + body
    msg = BytesParser(policy=email_default_policy).parsebytes(raw_msg)
    fields: dict[str, str] = {}
    files: dict[str, dict[str, object]] = {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if not isinstance(name, str):
            continue
        if filename is not None:
            files[name] = {
                "filename": filename,
                "content_type": part.get_content_type(),
                "content": payload,
                "disposition": str(part.get("Content-Disposition") or ""),
            }
        else:
            fields[name] = payload.decode("utf-8")
    return fields, files


# 纯 asyncio 本地回环假 Telegram 媒体服务器：支持 getMe、getFile、流式下载、3xx 重定向、sendDocument 与 sendPhoto
class _AsyncMockTelegramMediaServer:
    # 初始化文件仓库、发送记录与故障注入标志
    def __init__(self, expected_token: str) -> None:
        self.expected_token = expected_token
        self.files_by_id: dict[str, dict[str, object]] = {}
        self.file_bytes_by_path: dict[str, bytes] = {}
        self.stream_oversized_path: str | None = None
        self.redirect_download_path: str | None = None
        self.redirect_target_url: str = ""
        self.fail_download_500 = False
        self.fail_send_photo_status: int | None = None
        self.fail_send_document_500 = False
        self.get_file_calls = 0
        self.download_calls = 0
        self.sent_messages: list[dict[str, object]] = []
        self.sent_documents: list[dict[str, object]] = []
        self.sent_photos: list[dict[str, object]] = []
        self._server: asyncio.AbstractServer | None = None
        self.base_url = ""

    # 启动回环异步媒体服务器
    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle_client, "127.0.0.1", 0)
        port = self._server.sockets[0].getsockname()[1]
        self.base_url = f"http://127.0.0.1:{port}"

    # 关闭回环异步媒体服务器
    async def aclose(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    # 写入 JSON HTTP/1.1 响应
    async def _write_json(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        body: dict[str, object],
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        lines = [
            f"HTTP/1.1 {status} Status",
            "Content-Type: application/json",
            f"Content-Length: {len(encoded)}",
            "Connection: close",
        ]
        for k, v in (extra_headers or {}).items():
            lines.append(f"{k}: {v}")
        writer.write(("\r\n".join(lines) + "\r\n\r\n").encode("ascii") + encoded)
        await writer.drain()

    # 处理 HTTP GET 文件下载与 POST JSON/Multipart 请求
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
            req_parts = header_lines[0].split(" ")
            http_method = req_parts[0] if req_parts else "GET"
            path = req_parts[1] if len(req_parts) >= 2 else "/"
            headers: dict[str, str] = {}
            for line in header_lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()

            if http_method == "GET":
                prefix = f"/file/bot{self.expected_token}/"
                if not path.startswith(prefix):
                    await self._write_json(writer, 401, {"ok": False, "description": "Unauthorized"})
                    return
                rel = path[len(prefix) :]
                self.download_calls += 1
                if self.redirect_download_path is not None and rel == self.redirect_download_path:
                    await self._write_json(
                        writer,
                        302,
                        {"ok": False, "description": "redirect"},
                        extra_headers={"Location": self.redirect_target_url},
                    )
                    return
                if self.fail_download_500:
                    await self._write_json(
                        writer,
                        500,
                        {"ok": False, "description": f"download boom {self.expected_token}"},
                    )
                    return
                if self.stream_oversized_path is not None and rel == self.stream_oversized_path:
                    writer.write(
                        b"HTTP/1.1 200 OK\r\n"
                        b"Content-Type: application/octet-stream\r\n"
                        b"Connection: close\r\n\r\n"
                    )
                    await writer.drain()
                    chunk = b"Z" * 16384
                    for _ in range(32):
                        writer.write(chunk)
                        await writer.drain()
                    return
                data = self.file_bytes_by_path.get(rel)
                if data is None:
                    await self._write_json(
                        writer,
                        404,
                        {"ok": False, "description": f"missing {rel} {self.expected_token}"},
                    )
                    return
                writer.write(
                    (
                        "HTTP/1.1 200 OK\r\n"
                        "Content-Type: application/octet-stream\r\n"
                        f"Content-Length: {len(data)}\r\n"
                        "Connection: close\r\n\r\n"
                    ).encode("ascii")
                    + data
                )
                await writer.drain()
                return

            # POST 请求读取完整 body（兼容 Content-Length 与 chunked 传输）
            if headers.get("transfer-encoding", "").lower() == "chunked":
                buf = bytearray()
                while True:
                    size_line = await reader.readuntil(b"\r\n")
                    chunk_len = int(size_line.strip().split(b";", 1)[0], 16)
                    if chunk_len == 0:
                        await reader.readuntil(b"\r\n")
                        break
                    buf.extend(await reader.readexactly(chunk_len))
                    await reader.readexactly(2)
                raw = bytes(buf)
            else:
                length = int(headers.get("content-length") or "0")
                raw = await reader.readexactly(length) if length > 0 else b""

            prefix = f"/bot{self.expected_token}/"
            if not path.startswith(prefix):
                await self._write_json(writer, 401, {"ok": False, "description": "Unauthorized"})
                return
            method = path[len(prefix) :]
            ct = headers.get("content-type", "")

            if ct.lower().startswith("multipart/form-data"):
                fields, files = _parse_multipart_body(ct, raw)
                if method == "sendPhoto":
                    if self.fail_send_photo_status is not None:
                        st_code = self.fail_send_photo_status
                        desc = (
                            f"Bad Request: PHOTO_INVALID_DIMENSIONS ({self.expected_token})"
                            if st_code == 400
                            else f"Rate limited or server error ({self.expected_token})"
                        )
                        await self._write_json(writer, st_code, {"ok": False, "description": desc})
                        return
                    self.sent_photos.append({"fields": fields, "files": files})
                    await self._write_json(writer, 200, {"ok": True, "result": {"message_id": len(self.sent_photos)}})
                    return
                if method == "sendDocument":
                    if self.fail_send_document_500:
                        await self._write_json(
                            writer,
                            500,
                            {"ok": False, "description": f"upload boom {self.expected_token}"},
                        )
                        return
                    self.sent_documents.append({"fields": fields, "files": files, "raw_body": raw})
                    await self._write_json(
                        writer,
                        200,
                        {"ok": True, "result": {"message_id": len(self.sent_documents)}},
                    )
                    return
                await self._write_json(writer, 404, {"ok": False, "description": f"Unknown multipart {method}"})
                return

            payload = json.loads(raw.decode("utf-8") or "{}")
            if method == "getMe":
                await self._write_json(writer, 200, {"ok": True, "result": {"id": 42, "username": "media_bot"}})
                return
            if method == "getUpdates":
                await self._write_json(writer, 200, {"ok": True, "result": []})
                return
            if method == "getFile":
                self.get_file_calls += 1
                fid = str(payload.get("file_id") or "")
                info = self.files_by_id.get(fid)
                if info is None:
                    await self._write_json(
                        writer,
                        400,
                        {"ok": False, "description": f"Bad file_id {fid} {self.expected_token}"},
                    )
                    return
                await self._write_json(writer, 200, {"ok": True, "result": info})
                return
            if method == "sendMessage":
                self.sent_messages.append(payload)
                await self._write_json(writer, 200, {"ok": True, "result": {"message_id": len(self.sent_messages)}})
                return
            if method == "sendChatAction":
                await self._write_json(writer, 200, {"ok": True, "result": True})
                return
            await self._write_json(writer, 404, {"ok": False, "description": f"Unknown method {method}"})
        except (ConnectionError, OSError, asyncio.CancelledError):
            pass
        finally:
            writer.close()


# 记录每轮模型输入并按剧本调用 send_file 或返回文本的纯异步假模型
class _ScriptedAsyncAttachmentLLM:
    # 保存预设每轮响应剧本与捕获的用户消息列表
    def __init__(self, script: list[list[tuple[str, list[ToolCall]]]]) -> None:
        self._script = [list(turn) for turn in script]
        self._current_turn: list[tuple[str, list[ToolCall]]] = []
        self.seen_user_texts: list[str] = []
        self.last_usage = None

    # 弹出下一条预设流式回复并记录首步用户消息
    async def stream(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AsyncIterator[AssistantMessageEvent]:
        del options
        if not self._current_turn:
            self._current_turn = self._script.pop(0)
            for msg in reversed(context.messages):
                if isinstance(msg, UserMessage):
                    self.seen_user_texts.append(msg.content)
                    break
        text, calls = self._current_turn.pop(0)
        if calls:
            msg = AssistantMessage(blocks=tuple(calls), stop_reason="toolUse")
            yield StreamDone(reason="toolUse", message=msg)
            return
        msg = AssistantMessage.from_text(text, stop_reason="stop")
        yield TextDelta(content_index=0, text=text, partial=msg)
        yield StreamDone(reason="stop", message=msg)

    # 兼容异步资源释放协议
    async def aclose(self) -> None:
        return None


# 测试纯异步 TelegramClient 的 get_file、有界流式 download_file、3xx 重定向拒绝、原生 httpx multipart 上传与全链路脱敏
async def test_telegram_client_async_file_download_upload_and_redaction(tmp_path: Path) -> None:
    secret_token = "987654:AA-TOP-SECRET-TOKEN-12345"
    mock = _AsyncMockTelegramMediaServer(secret_token)
    await mock.start()

    # 独立内网诱饵服务，用于证明 download_file 收到 302 跨源重定向时绝不发起二次请求
    decoy_hits = 0

    # 记录任何误跟随跳转的非法请求
    async def _decoy_handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal decoy_hits
        decoy_hits += 1
        del reader
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\nConnection: close\r\n\r\nLEAK")
        await writer.drain()
        writer.close()

    decoy_server = await asyncio.start_server(_decoy_handler, "127.0.0.1", 0)
    decoy_port = decoy_server.sockets[0].getsockname()[1]

    try:
        mock.files_by_id["doc-1"] = {
            "file_id": "doc-1",
            "file_path": "documents/report.txt",
            "file_size": 12,
        }
        mock.file_bytes_by_path["documents/report.txt"] = b"hello report"
        mock.stream_oversized_path = "documents/huge.bin"
        mock.redirect_download_path = "documents/redir.bin"
        mock.redirect_target_url = f"http://127.0.0.1:{decoy_port}/secret"

        async with TelegramClient(secret_token, api_base=mock.base_url, timeout=5.0) as client:
            info = await client.get_file("doc-1")
            assert info["file_path"] == "documents/report.txt"
            assert await client.download_file("documents/report.txt") == b"hello report"

            # 3xx 跨源重定向必须故障关闭拒绝且零访问诱饵端口
            with pytest.raises(TelegramAPIError, match="重定向") as exc_redir:
                await client.download_file("documents/redir.bin")
            assert exc_redir.value.status_code == 302
            assert decoy_hits == 0

            # 路径穿越、空路径与查询注入拒绝
            for bad_remote in ("", "   ", "../secret", "documents/../../etc/passwd", "a?b=1", "http://evil/x"):
                with pytest.raises(ValueError):
                    await client.download_file(bad_remote)

            # 超限流式下载立即截停报错且不 OOM
            with pytest.raises(ValueError, match="上限"):
                await client.download_file("documents/huge.bin", max_bytes=1024)

            # 下载 500 错误必须彻底脱敏 bot_token
            mock.fail_download_500 = True
            with pytest.raises(TelegramAPIError) as exc_dl:
                await client.download_file("documents/report.txt")
            assert secret_token not in str(exc_dl.value)
            mock.fail_download_500 = False

            # 原生 httpx multipart 上传（含中文与含特殊字符文件名净化）
            doc_path = tmp_path / "中文报告.txt"
            doc_path.write_text("测试文档正文", encoding="utf-8")
            pic_path = tmp_path / "chart.png"
            pic_path.write_bytes(_PNG_BYTES)

            res_doc = await client.send_document(
                "12345",
                doc_path,
                caption="请查收报告",
                filename='年度 报告"2026\r\n.txt',
            )
            assert res_doc["message_id"] == 1
            assert mock.sent_documents[0]["fields"] == {"chat_id": "12345", "caption": "请查收报告"}
            doc_part = mock.sent_documents[0]["files"]["document"]
            assert doc_part["content"] == "测试文档正文".encode("utf-8")
            assert doc_part["filename"] == "年度_报告_2026.txt"

            res_pic = await client.send_photo("12345", pic_path, caption="统计图表")
            assert res_pic["message_id"] == 1
            pic_part = mock.sent_photos[0]["files"]["photo"]
            assert pic_part["content"] == _PNG_BYTES
            assert pic_part["content_type"] == "image/png"

            # 拒绝空文件、符号链接、FIFO 与目录
            empty_file = tmp_path / "empty.txt"
            empty_file.write_bytes(b"")
            sym_file = tmp_path / "sym.txt"
            os.symlink(doc_path, sym_file)
            fifo_file = tmp_path / "pipe.fifo"
            os.mkfifo(fifo_file)
            for bad_local in (empty_file, sym_file, fifo_file, tmp_path):
                with pytest.raises(ValueError):
                    await client.send_document("12345", bad_local)

            # 上传 500 错误必须彻底脱敏 bot_token
            mock.fail_send_document_500 = True
            with pytest.raises(TelegramAPIError) as exc_up:
                await client.send_document("12345", doc_path)
            assert secret_token not in str(exc_up.value)
            mock.fail_send_document_500 = False

            with pytest.raises(ValueError, match="file_id"):
                await client.get_file("   ")
            assert TELEGRAM_MAX_PHOTO_BYTES == 10 * 1024 * 1024

        # 代理账密（含编码与解码双形态）网络报错全链路脱敏（用 MockTransport 模拟零等待连接故障）
        # 模拟代理连接失败异常携带原始与编码双形态代理密码
        def _proxy_fail_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError(
                f"proxy http://alice:p%40ssSecret99@127.0.0.1:1 failed for {request.url} (p@ssSecret99)"
            )

        async with TelegramClient(
            secret_token,
            api_base="http://api.telegram.invalid",
            proxy_url="http://alice:p%40ssSecret99@127.0.0.1:1",
            timeout=1.0,
            transport=httpx.MockTransport(_proxy_fail_handler),
        ) as proxy_client:
            assert "p@ssSecret99" not in proxy_client._redact("boom p@ssSecret99 and p%40ssSecret99")
            assert "p%40ssSecret99" not in proxy_client._redact("boom p@ssSecret99 and p%40ssSecret99")
            with pytest.raises(TelegramAPIError) as exc_proxy:
                await proxy_client.download_file("documents/report.txt")
            assert secret_token not in str(exc_proxy.value)
            assert "p%40ssSecret99" not in str(exc_proxy.value)
            assert "p@ssSecret99" not in str(exc_proxy.value)
            with pytest.raises(TelegramAPIError) as exc_proxy_up:
                await proxy_client.send_document("12345", doc_path)
            assert secret_token not in str(exc_proxy_up.value)
            assert "p%40ssSecret99" not in str(exc_proxy_up.value)
            assert "p@ssSecret99" not in str(exc_proxy_up.value)
    finally:
        decoy_server.close()
        await decoy_server.wait_closed()
        await mock.aclose()


# 测试事件驱动 TelegramChannel 入站文档/无说明图片落盘、超限前置拦截、下载异常容错及 send_file 出站回传与 400 降级
async def test_telegram_channel_inbound_attachments_and_outbound_send_file_loop(tmp_path: Path) -> None:
    secret_token = "112233:AA-SECRET-BOT-KEY-ABCDEFGH"
    mock = _AsyncMockTelegramMediaServer(secret_token)
    await mock.start()
    data_root = tmp_path / "data"
    ws = data_root / "workspace"
    ws.mkdir(parents=True)
    (ws / "summary.txt").write_text("这是生成好的摘要文件", encoding="utf-8")
    (ws / "plot.png").write_bytes(_PNG_BYTES)

    mock.files_by_id["f-doc"] = {"file_id": "f-doc", "file_path": "docs/spec.txt", "file_size": 15}
    mock.file_bytes_by_path["docs/spec.txt"] = "需求文档内容".encode("utf-8")
    mock.files_by_id["f-photo-lg"] = {
        "file_id": "f-photo-lg",
        "file_path": "photos/big.jpg",
        "file_size": len(_JPEG_BYTES),
    }
    mock.file_bytes_by_path["photos/big.jpg"] = _JPEG_BYTES

    llm = _ScriptedAsyncAttachmentLLM(
        [
            # 第 1 轮：接收带说明文档后，调用 send_file 回传 summary.txt 与 plot.png
            [
                (
                    "",
                    [
                        ToolCall(
                            id="c1",
                            name="send_file",
                            arguments=json.dumps({"path": "summary.txt", "caption": "摘要文档"}),
                        ),
                        ToolCall(
                            id="c2",
                            name="send_file",
                            arguments=json.dumps({"path": "plot.png", "caption": "图表"}),
                        ),
                    ],
                ),
                ("已为你处理完文档并发回摘要和图表。", []),
            ],
            # 第 2 轮：接收无说明纯图片，触发 sendPhoto HTTP 400 维度错自动降级 sendDocument
            [
                (
                    "",
                    [
                        ToolCall(
                            id="c3",
                            name="send_file",
                            arguments=json.dumps({"path": "plot.png", "caption": "降级图"}),
                        ),
                    ],
                ),
                ("已收到图片并回传处理结果。", []),
            ],
            # 第 3 轮：sendPhoto 返回 HTTP 429 限流时严禁重复上传回退 sendDocument，仅脱敏报错
            [
                (
                    "",
                    [
                        ToolCall(
                            id="c4",
                            name="send_file",
                            arguments=json.dumps({"path": "plot.png", "caption": "限流图"}),
                        ),
                    ],
                ),
                ("准备发送图表。", []),
            ],
            # 第 4 轮：前置超限拒绝与下载报错后，后续普通文本消息仍能正常对话
            [("服务依然健康运行。", [])],
        ]
    )
    app = await AssistantApp.create(
        data_root=data_root,
        config_path=REPO_ROOT / "config" / "tools.json",
        project_root=REPO_ROOT,
        llm=llm,
        auto_consolidate=False,
        auto_compact=False,
    )
    cfg = TelegramStoredConfig(
        bot_token=secret_token,
        allowed_chat_id="4242",
        api_base=mock.base_url,
        poll_timeout=0,
    )
    channel = TelegramChannel(
        app=app,
        config=cfg,
        retry_base_seconds=0.05,
        retry_max_seconds=0.1,
        log_stream=io.StringIO(),
    )
    runtime = AssistantRuntime(app, start_scheduler=False, start_watchman=False)
    runtime.register_channel(channel)

    try:
        await runtime.start()
        assert await channel.wait_until_ready(timeout=2.0) is True

        # 解析器检查：按像素面积优先选择最大尺寸 photo 并支持无说明纯附件
        parsed_photo = parse_telegram_incoming_message(
            {
                "photo": [
                    {"file_id": "f-photo-sm", "width": 100, "height": 100, "file_size": 500},
                    {"file_id": "f-photo-lg", "width": 1280, "height": 720, "file_size": len(_JPEG_BYTES)},
                ]
            }
        )
        assert parsed_photo is not None
        assert parsed_photo.text == ""
        assert len(parsed_photo.attachments) == 1
        assert parsed_photo.attachments[0].file_id == "f-photo-lg"

        # 1) 入站文档 + caption -> EventBus -> send_file 出站 sendDocument + sendPhoto
        await channel.handle_update(
            {
                "update_id": 1,
                "message": {
                    "chat": {"id": 4242},
                    "caption": "请总结这个文件",
                    "document": {
                        "file_id": "f-doc",
                        "file_name": "需求.txt",
                        "mime_type": "text/plain",
                        "file_size": 18,
                    },
                },
            }
        )
        assert await _wait_until(lambda: len(mock.sent_documents) == 1 and len(mock.sent_photos) == 1)
        assert "请总结这个文件" in llm.seen_user_texts[0]
        assert "data/workspace/uploads/" in llm.seen_user_texts[0]
        assert mock.sent_documents[0]["fields"]["caption"] == "摘要文档"
        assert mock.sent_photos[0]["fields"]["caption"] == "图表"
        uploaded_files = list((ws / "uploads").rglob("*_需求.txt"))
        assert len(uploaded_files) == 1 and uploaded_files[0].read_text(encoding="utf-8") == "需求文档内容"

        # 2) 无说明图片入站 + sendPhoto 报 400 维度错自动降级为 sendDocument
        mock.fail_send_photo_status = 400
        await channel.handle_update(
            {
                "update_id": 2,
                "message": {
                    "chat": {"id": 4242},
                    "photo": [
                        {"file_id": "f-photo-sm", "width": 100, "height": 100, "file_size": 500},
                        {"file_id": "f-photo-lg", "width": 1280, "height": 720, "file_size": len(_JPEG_BYTES)},
                    ],
                },
            }
        )
        assert await _wait_until(lambda: len(mock.sent_documents) == 2)
        assert "data/workspace/uploads/" in llm.seen_user_texts[1]
        assert mock.sent_documents[1]["fields"]["caption"] == "降级图"
        assert mock.sent_documents[1]["files"]["document"]["content"] == _PNG_BYTES

        # 2b) sendPhoto 返回 429 限流时绝不二次上传降级 sendDocument，仅向用户发送脱敏错误提示
        mock.fail_send_photo_status = 429
        msg_count_before = len(mock.sent_messages)
        await channel.handle_update(
            {
                "update_id": 20,
                "message": {"chat": {"id": 4242}, "text": "发图表"},
            }
        )
        assert await _wait_until(lambda: len(mock.sent_messages) >= msg_count_before + 2)
        assert len(mock.sent_documents) == 2
        assert "发送文件 plot.png 失败" in str(mock.sent_messages[-1]["text"])
        assert secret_token not in str(mock.sent_messages[-1]["text"])
        mock.fail_send_photo_status = None

        # 3) 超大入站文档在调用 getFile/download 前即被拒绝（零带宽消耗）
        gf_before, dl_before = mock.get_file_calls, mock.download_calls
        msg_count_before = len(mock.sent_messages)
        await channel.handle_update(
            {
                "update_id": 3,
                "message": {
                    "chat": {"id": 4242},
                    "document": {
                        "file_id": "f-huge",
                        "file_name": "huge.zip",
                        "file_size": MAX_ATTACHMENT_BYTES + 1,
                    },
                },
            }
        )
        assert await _wait_until(lambda: len(mock.sent_messages) > msg_count_before)
        assert mock.get_file_calls == gf_before
        assert mock.download_calls == dl_before
        assert "上限" in str(mock.sent_messages[-1]["text"])

        # 4) 下载 500 故障：向用户发送脱敏报错，绝不泄漏 bot_token 且不崩溃
        mock.fail_download_500 = True
        msg_count_before = len(mock.sent_messages)
        await channel.handle_update(
            {
                "update_id": 4,
                "message": {
                    "chat": {"id": 4242},
                    "document": {
                        "file_id": "f-doc",
                        "file_name": "fail.txt",
                        "file_size": 10,
                    },
                },
            }
        )
        assert await _wait_until(lambda: len(mock.sent_messages) > msg_count_before)
        err_reply = str(mock.sent_messages[-1]["text"])
        assert "接收附件失败" in err_reply and secret_token not in err_reply
        mock.fail_download_500 = False

        # 5) 故障之后普通消息依然能正常回复
        msg_count_before = len(mock.sent_messages)
        await channel.handle_update(
            {
                "update_id": 5,
                "message": {"chat": {"id": 4242}, "text": "还在吗？"},
            }
        )
        assert await _wait_until(lambda: len(mock.sent_messages) > msg_count_before)
        assert "健康运行" in str(mock.sent_messages[-1]["text"])
    finally:
        await runtime.aclose()
        await mock.aclose()
