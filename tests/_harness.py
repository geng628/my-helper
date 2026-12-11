"""Shared async test harness utilities: loopback ASGI server, multipart parser, and OpenAI SSE mock."""
from __future__ import annotations

import asyncio
import contextlib
import json
import socket
import time
from collections.abc import AsyncIterator, Callable, Sequence
from email.parser import BytesParser
from email.policy import default as email_default_policy

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from personal_assistant.assistant.channels.web import _EmbeddedUvicornServer


async def wait_until(
    predicate: Callable[[], bool],
    *,
    timeout: float = 8.0,
    interval: float = 0.01,
) -> bool:
    """Poll predicate asynchronously until True or timeout elapses."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        await asyncio.sleep(interval)
    return bool(predicate())


def parse_multipart_body(
    content_type: str,
    body: bytes,
) -> tuple[dict[str, str], dict[str, dict[str, object]]]:
    """Parse HTTP multipart/form-data payload into (fields, files)."""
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


class LoopbackASGIHost:
    """Run a Starlette ASGI app on 127.0.0.1:0 in the current asyncio event loop."""

    def __init__(self, asgi_app: Starlette, *, name: str = "mock") -> None:
        self._app = asgi_app
        self._name = name
        self._sock: socket.socket | None = None
        self._server: _EmbeddedUvicornServer | None = None
        self._task: asyncio.Task[None] | None = None
        self.port: int = 0
        self.base_url: str = ""

    async def start(self) -> str:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        sock.listen(128)
        sock.setblocking(False)
        self._sock = sock
        self.port = int(sock.getsockname()[1])
        config = uvicorn.Config(
            app=self._app,
            host="127.0.0.1",
            port=self.port,
            lifespan="off",
            log_config=None,
            access_log=False,
            timeout_graceful_shutdown=1.0,
        )
        server = _EmbeddedUvicornServer(config)
        self._server = server
        self._task = asyncio.create_task(server.serve(sockets=[sock]), name=f"test-asgi-{self._name}:{self.port}")
        try:
            await asyncio.wait_for(server.started_event.wait(), timeout=5.0)
        except BaseException:
            await self.aclose()
            raise
        self.base_url = f"http://127.0.0.1:{self.port}"
        return self.base_url

    async def aclose(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._task is not None:
            try:
                await asyncio.wait_for(self._task, timeout=3.0)
            except TimeoutError:
                if self._server is not None:
                    self._server.force_exit = True
                self._task.cancel()
                with contextlib.suppress(BaseException):
                    await self._task
        self._server = None
        self._task = None
        if self._sock is not None:
            with contextlib.suppress(OSError):
                self._sock.close()
            self._sock = None

    async def __aenter__(self) -> str:
        return await self.start()

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        del exc_type, exc, tb
        await self.aclose()


@contextlib.asynccontextmanager
async def run_loopback_asgi(asgi_app: Starlette, *, name: str = "mock") -> AsyncIterator[str]:
    """Context manager launching a Starlette app on an ephemeral loopback port."""
    host = LoopbackASGIHost(asgi_app, name=name)
    base_url = await host.start()
    try:
        yield base_url
    finally:
        await host.aclose()


def openai_text_sse(text: str, *, prompt_tokens: int = 32, completion_tokens: int = 12) -> bytes:
    """Encode a deterministic OpenAI chat.completions SSE text response."""
    frames = [
        {"choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens}},
    ]
    return ("".join(f"data: {json.dumps(f, ensure_ascii=False)}\n\n" for f in frames) + "data: [DONE]\n\n").encode(
        "utf-8"
    )


def openai_tool_calls_sse(
    calls: Sequence[tuple[str, str, dict[str, object]]],
    *,
    prompt_tokens: int = 48,
    completion_tokens: int = 24,
) -> bytes:
    """Encode a deterministic OpenAI chat.completions SSE tool_calls response."""
    deltas = [
        {
            "index": idx,
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
        }
        for idx, (call_id, name, arguments) in enumerate(calls)
    ]
    frames = [
        {"choices": [{"index": 0, "delta": {"role": "assistant", "tool_calls": deltas}, "finish_reason": None}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
        {"choices": [], "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens}},
    ]
    return ("".join(f"data: {json.dumps(f, ensure_ascii=False)}\n\n" for f in frames) + "data: [DONE]\n\n").encode(
        "utf-8"
    )


class MockOpenAISSEServer:
    """Configurable loopback OpenAI-compatible SSE server on LoopbackASGIHost."""

    def __init__(
        self,
        expected_api_key: str,
        responder: Callable[[dict[str, object]], Response],
    ) -> None:
        self.expected_api_key = expected_api_key
        self._responder = responder
        self.requests: list[dict[str, object]] = []
        self.base_url: str = ""
        asgi = Starlette(routes=[Route("/v1/chat/completions", self._handle, methods=["POST"])])
        self._host = LoopbackASGIHost(asgi, name="mock-openai")

    async def start(self) -> str:
        origin = await self._host.start()
        self.base_url = f"{origin}/v1"
        return self.base_url

    async def _handle(self, request: Request) -> Response:
        if request.headers.get("authorization", "") != f"Bearer {self.expected_api_key}":
            return JSONResponse({"error": {"message": "Unauthorized"}}, status_code=401)
        payload = json.loads((await request.body()).decode("utf-8") or "{}")
        self.requests.append(payload)
        return self._responder(payload)

    async def aclose(self) -> None:
        await self._host.aclose()
