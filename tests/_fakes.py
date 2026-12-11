"""Shared test doubles: ScriptedModelClient (FakeModelInvoker) and unified AsyncMockTelegramServer."""
from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import AsyncIterator, Callable, Sequence

from personal_assistant.ai import (
    AssistantMessage, AssistantMessageEvent, Context, StreamDone, StreamError, StreamOptions, StreamStart,
    TextBlock, TextDelta, TextEnd, TextStart, TokenUsage, ToolCall, ToolCallEnd, ToolCallStart,
)
from personal_assistant.assistant.telegram_client import TELEGRAM_MAX_MESSAGE_LEN
from tests._harness import parse_multipart_body

ScriptedItem = (
    AssistantMessage
    | str
    | tuple[AssistantMessage, TokenUsage | None]
    | tuple[str, Sequence[ToolCall]]
    | Callable[[Context, StreamOptions | None], AssistantMessage | tuple[AssistantMessage, TokenUsage | None]]
)

_HTTP_REASONS: dict[int, str] = {
    200: "OK", 302: "Found", 400: "Bad Request", 401: "Unauthorized", 403: "Forbidden",
    404: "Not Found", 429: "Too Many Requests", 500: "Internal Server Error", 503: "Service Unavailable",
}


class ScriptedModelClient:
    """Configurable async ModelInvoker test double for streaming and completion calls."""

    def __init__(
        self,
        responses: Sequence[ScriptedItem] = (),
        *,
        default_reply: str | None = None,
        default_usage: TokenUsage | None = None,
        block_until_cancelled: bool = False,
        emit_lifecycle_events: bool = True,
    ) -> None:
        self._responses: list[ScriptedItem] = list(responses)
        self._default_reply = default_reply
        self._default_usage = default_usage
        self.block_until_cancelled = block_until_cancelled
        self._emit_lifecycle_events = emit_lifecycle_events
        self.started_event = asyncio.Event()
        self.calls: int = 0
        self.contexts: list[Context] = []
        self.last_usage: TokenUsage | None = None

    def _next_reply(self, context: Context, options: StreamOptions | None) -> tuple[AssistantMessage, TokenUsage | None]:
        if self._responses:
            item = self._responses.pop(0)
        elif self._default_reply is not None:
            return AssistantMessage.from_text(self._default_reply, stop_reason="stop"), self._default_usage
        else:
            raise IndexError("ScriptedModelClient has no remaining scripted responses")

        if callable(item):
            resolved = item(context, options)
            if isinstance(resolved, tuple):
                msg, usage = resolved
                return msg, usage if usage is not None else self._default_usage
            return resolved, self._default_usage
        if isinstance(item, AssistantMessage):
            return item, self._default_usage
        if isinstance(item, str):
            return AssistantMessage.from_text(item, stop_reason="stop"), self._default_usage
        first, second = item
        if isinstance(first, AssistantMessage):
            return first, (second if isinstance(second, TokenUsage) else self._default_usage)
        text, calls = str(first), list(second) if second else []
        blocks = ([TextBlock(text=text)] if text else []) + calls
        return AssistantMessage(blocks=tuple(blocks), stop_reason="toolUse" if calls else "stop"), self._default_usage

    async def stream(self, context: Context, options: StreamOptions | None = None) -> AsyncIterator[AssistantMessageEvent]:
        self.contexts.append(context)
        self.calls += 1
        self.started_event.set()
        if self.block_until_cancelled:
            await asyncio.sleep(30.0)
            yield StreamError(reason="aborted", message=AssistantMessage(), error_message="timeout")
            return

        reply, usage = self._next_reply(context, options)
        self.last_usage = usage
        if self._emit_lifecycle_events:
            yield StreamStart()
        if reply.text:
            if self._emit_lifecycle_events:
                yield TextStart(content_index=0)
            yield TextDelta(content_index=0, text=reply.text, partial=reply)
            if self._emit_lifecycle_events:
                yield TextEnd(content_index=0, text=reply.text, partial=reply)
        if self._emit_lifecycle_events:
            for idx, call in enumerate(reply.tool_calls):
                yield ToolCallStart(content_index=idx, call_id=call.id, name=call.name)
                yield ToolCallEnd(content_index=idx, tool_call=call)
        yield StreamDone(reason="toolUse" if reply.tool_calls else "stop", message=reply, usage=usage)

    async def complete(self, context: Context, options: StreamOptions | None = None) -> AssistantMessage:
        self.contexts.append(context)
        self.calls += 1
        self.started_event.set()
        reply, usage = self._next_reply(context, options)
        self.last_usage = usage
        return reply

    async def aclose(self) -> None:
        return None


FakeModelInvoker = ScriptedModelClient


class AsyncMockTelegramServer:
    """Unified loopback Telegram Bot API + Media server supporting fault injection and long-polling."""

    def __init__(
        self,
        expected_token: str,
        *,
        username: str = "my_helper_bot",
        first_name: str = "Helper",
        bot_id: int = 999,
        get_me_sequence: Sequence[tuple[int, dict[str, object]]] = (),
        long_poll_max_wait: float = 0.0,
    ) -> None:
        self.expected_token = expected_token
        self.username, self.first_name, self.bot_id = username, first_name, bot_id
        self.long_poll_max_wait = long_poll_max_wait

        self.updates: list[dict[str, object]] = []
        self.sent_messages: list[dict[str, object]] = []
        self.rejected_messages: list[dict[str, object]] = []
        self.chat_actions: list[dict[str, object]] = []
        self.get_me_sequence: list[tuple[int, dict[str, object]]] = list(get_me_sequence)
        self.get_me_timestamps: list[float] = []
        self.get_me_calls = self.get_updates_calls = self.send_call_count = 0

        self.fail_next_send_400_html = self.enforce_utf16_limit = False
        self.fail_next_500 = self.fail_next_truncated = False
        self.fail_send_400_on_call: int | None = None
        self.fail_next_send_status: int | None = None
        self.fail_next_send_429: float | None = None
        self.redirect_location: str | None = None
        self.block_get_updates_event: asyncio.Event | None = None
        self.block_send_message_event: asyncio.Event | None = None
        self.get_updates_entered = asyncio.Event()
        self.send_message_entered = asyncio.Event()

        self.files_by_id: dict[str, dict[str, object]] = {}
        self.file_bytes_by_path: dict[str, bytes] = {}
        self.stream_oversized_path: str | None = None
        self.redirect_download_path: str | None = None
        self.redirect_target_url = ""
        self.fail_download_500 = self.fail_send_document_500 = False
        self.fail_send_photo_status: int | None = None
        self.get_file_calls = self.download_calls = 0
        self.sent_documents: list[dict[str, object]] = []
        self.sent_photos: list[dict[str, object]] = []

        self._notify_event = asyncio.Event()
        self._closed = False
        self._server: asyncio.AbstractServer | None = None
        self.base_url = ""

    async def start(self) -> str:
        self._server = await asyncio.start_server(self._handle_client, "127.0.0.1", 0)
        port = self._server.sockets[0].getsockname()[1]
        self.base_url = f"http://127.0.0.1:{port}"
        return self.base_url

    def push_update(self, update: dict[str, object]) -> None:
        self.updates.append(update)
        self._notify_event.set()

    def add_file(self, file_id: str, remote_path: str, content: bytes) -> None:
        self.files_by_id[file_id] = {"file_id": file_id, "file_path": remote_path, "file_size": len(content)}
        self.file_bytes_by_path[remote_path] = content

    async def aclose(self) -> None:
        self._closed = True
        self._notify_event.set()
        for ev in (self.block_get_updates_event, self.block_send_message_event):
            if ev is not None:
                ev.set()
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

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
            f"HTTP/1.1 {status} {_HTTP_REASONS.get(status, 'Error')}",
            "Content-Type: application/json",
            f"Content-Length: {len(encoded)}",
            "Connection: close",
            *(f"{k}: {v}" for k, v in (extra_headers or {}).items()),
        ]
        writer.write(("\r\n".join(lines) + "\r\n\r\n").encode("ascii") + encoded)
        await writer.drain()

    async def _read_body(self, reader: asyncio.StreamReader, headers: dict[str, str]) -> bytes:
        if headers.get("transfer-encoding", "").lower() == "chunked":
            buf = bytearray()
            while True:
                chunk_len = int((await reader.readuntil(b"\r\n")).strip().split(b";", 1)[0], 16)
                if chunk_len == 0:
                    await reader.readuntil(b"\r\n")
                    return bytes(buf)
                buf.extend(await reader.readexactly(chunk_len))
                await reader.readexactly(2)
        length = int(headers.get("content-length") or "0")
        return await reader.readexactly(length) if length > 0 else b""

    async def _handle_file_get(self, path: str, writer: asyncio.StreamWriter) -> None:
        prefix = f"/file/bot{self.expected_token}/"
        if not path.startswith(prefix):
            return await self._write_json(writer, 401, {"ok": False, "description": "Unauthorized"})
        rel = path[len(prefix) :]
        self.download_calls += 1
        if self.redirect_download_path is not None and rel == self.redirect_download_path:
            return await self._write_json(
                writer, 302, {"ok": False, "description": "redirect"}, extra_headers={"Location": self.redirect_target_url}
            )
        if self.fail_download_500:
            return await self._write_json(writer, 500, {"ok": False, "description": f"download boom {self.expected_token}"})
        if self.stream_oversized_path is not None and rel == self.stream_oversized_path:
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nConnection: close\r\n\r\n")
            await writer.drain()
            for _ in range(32):
                writer.write(b"Z" * 16384)
                await writer.drain()
            return
        data = self.file_bytes_by_path.get(rel)
        if data is None:
            return await self._write_json(writer, 404, {"ok": False, "description": f"missing {rel} {self.expected_token}"})
        head = f"HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {len(data)}\r\nConnection: close\r\n\r\n"
        writer.write(head.encode("ascii") + data)
        await writer.drain()

    async def _handle_multipart(self, method: str, ct: str, raw: bytes, writer: asyncio.StreamWriter) -> None:
        fields, files = parse_multipart_body(ct, raw)
        if method == "sendPhoto":
            if self.fail_send_photo_status is not None:
                code = self.fail_send_photo_status
                desc = (
                    f"Bad Request: PHOTO_INVALID_DIMENSIONS ({self.expected_token})"
                    if code == 400
                    else f"Rate limited or server error ({self.expected_token})"
                )
                return await self._write_json(writer, code, {"ok": False, "description": desc})
            self.sent_photos.append({"fields": fields, "files": files})
            return await self._write_json(writer, 200, {"ok": True, "result": {"message_id": len(self.sent_photos)}})
        if method == "sendDocument":
            if self.fail_send_document_500:
                return await self._write_json(writer, 500, {"ok": False, "description": f"upload boom {self.expected_token}"})
            self.sent_documents.append({"fields": fields, "files": files, "raw_body": raw})
            return await self._write_json(writer, 200, {"ok": True, "result": {"message_id": len(self.sent_documents)}})
        await self._write_json(writer, 404, {"ok": False, "description": f"Unknown multipart {method}"})

    async def _handle_send_message(self, payload: dict[str, object], writer: asyncio.StreamWriter) -> None:
        self.send_call_count += 1
        self.send_message_entered.set()
        if self.block_send_message_event is not None:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self.block_send_message_event.wait(), timeout=15.0)
        if self.fail_next_send_status is not None:
            code, self.fail_next_send_status = self.fail_next_send_status, None
            return await self._write_json(writer, code, {"ok": False, "description": f"HTTP {code} error"})
        if self.enforce_utf16_limit:
            raw_txt = str(payload.get("text") or "")
            u16 = len(raw_txt.encode("utf-16-le")) // 2
            if not raw_txt.strip() or u16 > TELEGRAM_MAX_MESSAGE_LEN:
                self.rejected_messages.append(payload)
                return await self._write_json(writer, 400, {"ok": False, "description": f"Bad Request: message invalid utf16={u16}"})
        if self.fail_send_400_on_call == self.send_call_count and payload.get("parse_mode") == "HTML":
            self.fail_send_400_on_call = None
            self.rejected_messages.append(payload)
            return await self._write_json(writer, 400, {"ok": False, "description": "Bad Request: can't parse entities on chunk"})
        if self.fail_next_send_400_html and payload.get("parse_mode") == "HTML":
            self.fail_next_send_400_html = False
            self.rejected_messages.append(payload)
            return await self._write_json(writer, 400, {"ok": False, "description": "Bad Request: can't parse entities"})
        if self.fail_next_send_429 is not None:
            retry_after, self.fail_next_send_429 = self.fail_next_send_429, None
            return await self._write_json(
                writer, 429, {"ok": False, "description": "Too Many Requests", "parameters": {"retry_after": retry_after}}
            )
        self.sent_messages.append(payload)
        await self._write_json(
            writer, 200, {"ok": True, "result": {"message_id": len(self.sent_messages), "text": payload.get("text", "")}}
        )

    async def _wait_event_or_eof(self, reader: asyncio.StreamReader, event: asyncio.Event, timeout: float) -> bool:
        if reader.at_eof():
            return True
        ev_task, eof_task = asyncio.create_task(event.wait()), asyncio.create_task(reader.read(1))
        try:
            done, pending = await asyncio.wait({ev_task, eof_task}, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
            for t in pending:
                t.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            if eof_task in done:
                try:
                    return eof_task.result() == b""
                except BaseException:
                    return True
            return False
        finally:
            for t in (ev_task, eof_task):
                if not t.done():
                    t.cancel()
                    with contextlib.suppress(BaseException):
                        await t

    async def _handle_get_updates(self, payload: dict[str, object], reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.get_updates_calls += 1
        self.get_updates_entered.set()
        if self.block_get_updates_event is not None:
            if await self._wait_event_or_eof(reader, self.block_get_updates_event, 15.0):
                return
            return await self._write_json(writer, 200, {"ok": True, "result": []})
        offset = int(str(payload.get("offset") or 0))
        raw_timeout = payload.get("timeout")
        wait_sec = (
            min(float(raw_timeout), self.long_poll_max_wait)
            if self.long_poll_max_wait > 0.0 and isinstance(raw_timeout, (int, float)) and raw_timeout > 0
            else 0.0
        )
        deadline = time.monotonic() + wait_sec
        while True:
            due = [u for u in self.updates if int(str(u["update_id"])) >= offset]
            if due or self._closed or wait_sec <= 0.0:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                break
            self._notify_event.clear()
            if await self._wait_event_or_eof(reader, self._notify_event, remaining):
                return
        if reader.at_eof():
            return
        await self._write_json(writer, 200, {"ok": True, "result": due})

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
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
            headers = {
                k.strip().lower(): v.strip() for line in header_lines[1:] if ":" in line for k, v in [line.split(":", 1)]
            }
            if http_method == "GET":
                return await self._handle_file_get(path, writer)

            raw = await self._read_body(reader, headers)
            if self.redirect_location is not None:
                return await self._write_json(
                    writer, 302, {"ok": False, "description": "redirect"}, extra_headers={"Location": self.redirect_location}
                )
            prefix = f"/bot{self.expected_token}/"
            if not path.startswith(prefix):
                return await self._write_json(writer, 401, {"ok": False, "description": "Unauthorized"})
            method = path[len(prefix) :]
            ct = headers.get("content-type", "")
            if ct.lower().startswith("multipart/form-data"):
                return await self._handle_multipart(method, ct, raw, writer)
            if self.fail_next_truncated:
                self.fail_next_truncated = False
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    b"Content-Length: 200\r\nConnection: close\r\n\r\n{\"ok\":true"
                )
                return await writer.drain()
            if self.fail_next_500:
                self.fail_next_500 = False
                return await self._write_json(
                    writer, 500, {"ok": False, "description": f"boom with {self.expected_token} and sk-leak123"}
                )

            payload = json.loads(raw.decode("utf-8") or "{}")
            if method == "getMe":
                self.get_me_calls += 1
                self.get_me_timestamps.append(time.monotonic())
                if self.get_me_sequence:
                    status, resp_body = self.get_me_sequence.pop(0)
                    return await self._write_json(writer, status, resp_body)
                return await self._write_json(
                    writer,
                    200,
                    {"ok": True, "result": {"id": self.bot_id, "is_bot": True, "username": self.username, "first_name": self.first_name}},
                )
            if method == "getUpdates":
                return await self._handle_get_updates(payload, reader, writer)
            if method == "getFile":
                self.get_file_calls += 1
                fid = str(payload.get("file_id") or "")
                info = self.files_by_id.get(fid)
                if info is None:
                    return await self._write_json(writer, 400, {"ok": False, "description": f"Bad file_id {fid} {self.expected_token}"})
                return await self._write_json(writer, 200, {"ok": True, "result": info})
            if method == "sendMessage":
                return await self._handle_send_message(payload, writer)
            if method == "sendChatAction":
                self.chat_actions.append(payload)
                return await self._write_json(writer, 200, {"ok": True, "result": True})
            await self._write_json(writer, 404, {"ok": False, "description": f"Unknown method: {method}"})
        except (ConnectionError, OSError, asyncio.CancelledError):
            pass
        finally:
            writer.close()
