"""真实无头 Chrome / Chromium 浏览器端到端验证（纯标准库 asyncio WebSocket/CDP，零新增第三方依赖）。"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import socket
import struct
import sys
import time
from collections import deque
from collections.abc import AsyncIterator, Callable, Mapping
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import httpx
import pytest
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from personal_assistant.assistant.app import build_app
from personal_assistant.assistant.channels import ChannelCapabilities, ChannelRegistry
from personal_assistant.assistant.channels.web import WebChannel, _EmbeddedUvicornServer
from personal_assistant.assistant.events import (
    BackgroundTaskCompleted,
    ChannelState,
    EventBus,
    OutboundMessage,
    StateChanged,
)
from personal_assistant.assistant.runtime import AssistantRuntime
from personal_assistant.assistant.watch_store import WatchEventDraft
from personal_assistant.assistant.web_auth import WebAuthStore
from personal_assistant.shared.primitives import REPO_ROOT, SHANGHAI_TZ

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_DEVTOOLS_WS_RE = re.compile(r"DevTools listening on (ws://[^\s]+)")


# 自动探测宿主机可用的 Chrome / Chromium 二进制路径（支持 MY_HELPER_CHROME_BIN 显式覆盖）
def _discover_chrome_binary() -> str | None:
    override = os.getenv("MY_HELPER_CHROME_BIN", "").strip()
    if override and Path(override).is_file():
        return override
    fixed_candidates = (
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        "/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary",
        "/usr/bin/google-chrome",
        "/usr/bin/google-chrome-stable",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
    )
    for cand in fixed_candidates:
        if Path(cand).is_file() and os.access(cand, os.X_OK):
            return cand
    for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser"):
        found = shutil.which(name)
        if found:
            return found
    return None


# 在缺失 Chrome 时按环境门禁策略决定：CI 或 MY_HELPER_REQUIRE_BROWSER_E2E=1 强制报错，否则优雅跳过
def _require_or_skip_chrome() -> str:
    binary = _discover_chrome_binary()
    if binary is not None:
        return binary
    require_env = os.getenv("MY_HELPER_REQUIRE_BROWSER_E2E", "").strip().lower() in {"1", "true", "yes"}
    in_ci = os.getenv("CI", "").strip().lower() in {"1", "true", "yes"}
    if require_env or in_ci:
        pytest.fail("CI 或 MY_HELPER_REQUIRE_BROWSER_E2E=1 下未找到 Chrome/Chromium，禁止静默跳过真实浏览器 E2E。")
    pytest.skip("本机未安装 Chrome/Chromium，跳过真实浏览器 CDP 端到端测试。")
    raise AssertionError("unreachable")


# 纯 Python 标准库 asyncio RFC 6455 极简 WebSocket + CDP 协议客户端（零第三方依赖）
class _AsyncCDPClient:
    # 初始化连接句柄、消息序号、响应表与页面错误/控制台错误记录表
    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._reader = reader
        self._writer = writer
        self._next_id = 1
        self._pending: dict[int, asyncio.Future[dict[str, object]]] = {}
        self._reader_task: asyncio.Task[None] | None = None
        self.runtime_exceptions: list[dict[str, object]] = []
        self.console_errors: list[dict[str, object]] = []
        self.network_requests: list[str] = []
        self._load_event = asyncio.Event()
        self._closed = False

    # 完成标准 RFC 6455 客户端握手并拉起异步帧读取协程
    @classmethod
    async def connect(cls, ws_url: str, *, timeout: float = 5.0) -> _AsyncCDPClient:
        parsed = urlparse(ws_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 80
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=timeout)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        expected_accept = base64.b64encode(hashlib.sha1((key + _WS_GUID).encode("ascii")).digest()).decode("ascii")
        handshake = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        )
        writer.write(handshake.encode("ascii"))
        await asyncio.wait_for(writer.drain(), timeout=timeout)

        raw_hdr = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=timeout)
        header_text = raw_hdr.decode("latin-1")
        lines = header_text.split("\r\n")
        if not lines or "101" not in lines[0]:
            writer.close()
            raise RuntimeError(f"CDP WebSocket 握手失败：{lines[0] if lines else ''}")
        hdr_map: dict[str, str] = {}
        for line in lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                hdr_map[k.strip().lower()] = v.strip()
        if hdr_map.get("sec-websocket-accept") != expected_accept:
            writer.close()
            raise RuntimeError("CDP WebSocket Sec-WebSocket-Accept 校验不匹配。")

        client = cls(reader, writer)
        client._reader_task = asyncio.create_task(client._read_loop(), name="cdp-ws-reader")
        return client

    # 发送带 4 字节随机掩码的 RFC 6455 客户端帧（支持 7-bit / 16-bit / 64-bit 载荷长度）
    async def _send_frame(self, opcode: int, payload: bytes) -> None:
        mask_key = os.urandom(4)
        length = len(payload)
        header = bytearray()
        header.append(0x80 | (opcode & 0x0F))
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        header.extend(mask_key)
        masked = bytes(b ^ mask_key[idx & 3] for idx, b in enumerate(payload))
        self._writer.write(bytes(header) + masked)
        await self._writer.drain()

    # 读取单帧 WebSocket 消息（完整支持分片续帧与服务端 Ping/Close 控制帧）
    async def _read_message(self) -> tuple[int, bytes] | None:
        fragments: list[bytes] = []
        msg_opcode: int | None = None
        while True:
            head = await self._reader.readexactly(2)
            b0, b1 = head[0], head[1]
            fin = bool(b0 & 0x80)
            opcode = b0 & 0x0F
            masked = bool(b1 & 0x80)
            length = b1 & 0x7F
            if length == 126:
                length = struct.unpack("!H", await self._reader.readexactly(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", await self._reader.readexactly(8))[0]
            mask_key = await self._reader.readexactly(4) if masked else b""
            data = await self._reader.readexactly(length) if length > 0 else b""
            if masked:
                data = bytes(b ^ mask_key[idx & 3] for idx, b in enumerate(data))

            if opcode == 0x8:
                return None
            if opcode == 0x9:
                with contextlib.suppress(Exception):
                    await self._send_frame(0xA, data)
                continue
            if opcode == 0xA:
                continue

            if msg_opcode is None:
                msg_opcode = opcode
            fragments.append(data)
            if fin:
                return msg_opcode, b"".join(fragments)

    # 后台持续解析 CDP 响应与 Runtime/Console/Log 错误事件
    async def _read_loop(self) -> None:
        try:
            while not self._closed:
                frame = await self._read_message()
                if frame is None:
                    break
                opcode, raw = frame
                if opcode != 0x1:
                    continue
                msg = json.loads(raw.decode("utf-8"))
                msg_id = msg.get("id")
                if isinstance(msg_id, int):
                    fut = self._pending.pop(msg_id, None)
                    if fut is not None and not fut.done():
                        fut.set_result(msg)
                    continue
                method = str(msg.get("method") or "")
                params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
                if method == "Runtime.exceptionThrown":
                    self.runtime_exceptions.append(params)
                elif method == "Runtime.consoleAPICalled" and params.get("type") == "error":
                    self.console_errors.append(params)
                elif method == "Log.entryAdded":
                    entry = params.get("entry")
                    if isinstance(entry, dict) and entry.get("level") == "error":
                        self.console_errors.append(entry)
                elif method == "Page.loadEventFired":
                    self._load_event.set()
                elif method == "Network.requestWillBeSent":
                    req = params.get("request")
                    if isinstance(req, dict) and isinstance(req.get("url"), str):
                        self.network_requests.append(req["url"])
        except (asyncio.IncompleteReadError, ConnectionError, OSError, asyncio.CancelledError):
            pass
        finally:
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(ConnectionError("CDP WebSocket 连接已关闭。"))
            self._pending.clear()

    # 发送一条 CDP 命令并有界等待返回结果
    async def send(
        self,
        method: str,
        params: dict[str, object] | None = None,
        *,
        timeout: float = 10.0,
    ) -> dict[str, object]:
        req_id = self._next_id
        self._next_id += 1
        fut: asyncio.Future[dict[str, object]] = asyncio.get_running_loop().create_future()
        self._pending[req_id] = fut
        body = json.dumps({"id": req_id, "method": method, "params": params or {}}, ensure_ascii=False).encode("utf-8")
        await self._send_frame(0x1, body)
        resp = await asyncio.wait_for(fut, timeout=timeout)
        if "error" in resp:
            raise RuntimeError(f"CDP {method} 失败：{resp['error']}")
        result = resp.get("result")
        return result if isinstance(result, dict) else {}

    # 在真实浏览器页面上下文中求值 JS 表达式并回传 JSON 值
    async def eval_js(
        self,
        expression: str,
        *,
        await_promise: bool = True,
        timeout: float = 10.0,
    ) -> object:
        res = await self.send(
            "Runtime.evaluate",
            {
                "expression": expression,
                "returnByValue": True,
                "awaitPromise": await_promise,
            },
            timeout=timeout,
        )
        if "exceptionDetails" in res:
            raise RuntimeError(f"页面 JS 求值异常：{res['exceptionDetails']}")
        val_obj = res.get("result")
        if isinstance(val_obj, dict):
            return val_obj.get("value")
        return None

    # 触发整页重载并等待新文档 Page.loadEventFired 落定，避免重载中途 DOM 未就绪导致竞态异常或误判旧文档
    async def reload_and_wait(
        self,
        *,
        ignore_cache: bool = True,
        timeout: float = 10.0,
    ) -> None:
        self._load_event.clear()
        await self.send("Page.reload", {"ignoreCache": ignore_cache}, timeout=timeout)
        await asyncio.wait_for(self._load_event.wait(), timeout=timeout)

    # 有界轮询页面 JS 断言直至返回真值，返回最终求值结果
    async def wait_for_js(
        self,
        expression: str,
        *,
        timeout: float = 10.0,
        desc: str = "",
    ) -> object:
        deadline = time.monotonic() + timeout
        last_val: object = None
        while time.monotonic() < deadline:
            last_val = await self.eval_js(expression, await_promise=False, timeout=5.0)
            if last_val:
                return last_val
            await asyncio.sleep(0.03)
        raise TimeoutError(f"等待浏览器条件超时（{desc or expression}），最后求值：{last_val!r}")

    # 关闭 WebSocket 连接与后台读取协程
    async def aclose(self) -> None:
        self._closed = True
        with contextlib.suppress(Exception):
            await self._send_frame(0x8, b"")
        if self._reader_task is not None and not self._reader_task.done():
            self._reader_task.cancel()
            with contextlib.suppress(BaseException):
                await self._reader_task
        self._writer.close()
        with contextlib.suppress(Exception):
            await self._writer.wait_closed()


# 启动并确定性回收完全隔离的无头 Chrome/Chromium 进程（返回 CDP 客户端与进程对象，退出零僵尸）
@contextlib.asynccontextmanager
async def _launch_headless_chrome(
    chrome_bin: str,
    user_data_dir: Path,
) -> AsyncIterator[tuple[_AsyncCDPClient, asyncio.subprocess.Process]]:
    user_data_dir.mkdir(parents=True, exist_ok=True)
    proc = await asyncio.create_subprocess_exec(
        chrome_bin,
        "--headless=new",
        "--remote-debugging-port=0",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-gpu",
        "--disable-dev-shm-usage",
        "--no-sandbox",
        "--disable-extensions",
        "--disable-background-networking",
        "--disable-sync",
        "--window-size=1280,840",
        f"--user-data-dir={user_data_dir}",
        "about:blank",
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    cdp_client: _AsyncCDPClient | None = None
    stderr_tail: deque[str] = deque(maxlen=40)
    stderr_drain_task: asyncio.Task[None] | None = None

    # 持续排空无头 Chrome 的 stderr 管道并仅保留最近有界尾部行，防止 64KB 管道写满阻塞浏览器进程
    async def _drain_chrome_stderr(stream: asyncio.StreamReader) -> None:
        try:
            while True:
                raw = await stream.readline()
                if not raw:
                    break
                stderr_tail.append(raw.decode("utf-8", errors="replace").strip())
        except (asyncio.CancelledError, OSError, ValueError):
            return

    try:
        assert proc.stderr is not None
        browser_ws_url = ""
        deadline = time.monotonic() + 25.0
        while time.monotonic() < deadline:
            remaining = max(0.05, deadline - time.monotonic())
            try:
                raw_line = await asyncio.wait_for(proc.stderr.readline(), timeout=remaining)
            except TimeoutError:
                break
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            stderr_tail.append(line)
            match = _DEVTOOLS_WS_RE.search(line)
            if match is not None:
                browser_ws_url = match.group(1)
                break
        if not browser_ws_url:
            raise RuntimeError(
                f"无头 Chrome 启动未输出 DevTools WebSocket 地址：returncode={proc.returncode}，stderr={list(stderr_tail)}"
            )

        stderr_drain_task = asyncio.create_task(
            _drain_chrome_stderr(proc.stderr),
            name="chrome-stderr-drain",
        )

        parsed = urlparse(browser_ws_url)
        cdp_http_base = f"http://127.0.0.1:{parsed.port}"
        page_ws_url = ""
        last_poll_err: BaseException | None = None
        poll_deadline = time.monotonic() + 25.0
        async with httpx.AsyncClient(base_url=cdp_http_base, trust_env=False) as cdp_http:
            while time.monotonic() < poll_deadline:
                if proc.returncode is not None:
                    break
                remaining = poll_deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                req_timeout = min(5.0, max(0.5, remaining))
                try:
                    resp = await cdp_http.get("/json/list", timeout=req_timeout)
                    targets = resp.json()
                except (httpx.TransportError, ValueError) as exc:
                    last_poll_err = exc
                    await asyncio.sleep(min(0.1, max(0.02, poll_deadline - time.monotonic())))
                    continue
                if isinstance(targets, list):
                    for item in targets:
                        if isinstance(item, dict) and item.get("type") == "page" and item.get("webSocketDebuggerUrl"):
                            page_ws_url = str(item["webSocketDebuggerUrl"])
                            break
                if page_ws_url:
                    break
                await asyncio.sleep(min(0.05, max(0.01, poll_deadline - time.monotonic())))
        if not page_ws_url:
            err_desc = f"{type(last_poll_err).__name__}: {last_poll_err}" if last_poll_err is not None else "无"
            raise RuntimeError(
                f"未能从 {cdp_http_base}/json/list 获取 page target WebSocket"
                f"（returncode={proc.returncode}，last_error={err_desc}，stderr={list(stderr_tail)}）。"
            )

        cdp_client = await _AsyncCDPClient.connect(page_ws_url)
        await cdp_client.send("Page.enable")
        await cdp_client.send("Runtime.enable")
        await cdp_client.send("Log.enable")
        yield cdp_client, proc
    finally:
        if cdp_client is not None:
            await cdp_client.aclose()
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError, OSError):
                os.killpg(proc.pid, signal.SIGTERM)
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError, OSError):
                    os.killpg(proc.pid, signal.SIGKILL)
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
        else:
            with contextlib.suppress(ProcessLookupError, OSError):
                os.killpg(proc.pid, signal.SIGKILL)
        if stderr_drain_task is not None:
            if not stderr_drain_task.done():
                stderr_drain_task.cancel()
            with contextlib.suppress(BaseException):
                await asyncio.wait_for(stderr_drain_task, timeout=2.0)


# 启动单线程回环 ASGI 模拟服务（用于托管本地回环 OpenAI SSE 服务）
@contextlib.asynccontextmanager
async def _run_loopback_asgi(asgi_app: Starlette, *, name: str) -> AsyncIterator[str]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(128)
    sock.setblocking(False)
    port = int(sock.getsockname()[1])
    config = uvicorn.Config(
        app=asgi_app,
        host="127.0.0.1",
        port=port,
        lifespan="off",
        log_config=None,
        access_log=False,
        timeout_graceful_shutdown=1.0,
    )
    server = _EmbeddedUvicornServer(config)
    task = asyncio.create_task(server.serve(sockets=[sock]), name=f"browser-e2e-{name}")
    try:
        await asyncio.wait_for(server.started_event.wait(), timeout=5.0)
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        try:
            await asyncio.wait_for(task, timeout=3.0)
        except TimeoutError:
            server.force_exit = True
            task.cancel()
            with contextlib.suppress(BaseException):
                await task
        with contextlib.suppress(OSError):
            sock.close()


# 构造 OpenAI 兼容 SSE 文本帧载荷
def _sse_text(text: str) -> bytes:
    frames = [
        {"choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 32, "completion_tokens": 16}},
    ]
    return ("".join(f"data: {json.dumps(f, ensure_ascii=False)}\n\n" for f in frames) + "data: [DONE]\n\n").encode(
        "utf-8"
    )


# 构造 OpenAI 兼容 SSE 工具调用帧载荷
def _sse_tool_call(call_id: str, name: str, arguments: dict[str, object]) -> bytes:
    frames = [
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": call_id,
                                "type": "function",
                                "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
                            }
                        ],
                    },
                    "finish_reason": None,
                }
            ]
        },
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
        {"choices": [], "usage": {"prompt_tokens": 48, "completion_tokens": 20}},
    ]
    return ("".join(f"data: {json.dumps(f, ensure_ascii=False)}\n\n" for f in frames) + "data: [DONE]\n\n").encode(
        "utf-8"
    )


# 真实无头 Chromium 端到端验收：#t= 票据登录与去 hash + HttpOnly Cookie、实时 Markdown/XSS/工具滚动流、上滚不劫持、免刷新 /api/events 与 j.last_error、0 报错与 0 僵尸进程
async def test_real_headless_chromium_web_e2e(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chrome_bin = _require_or_skip_chrome()
    for env_key in (
        "LLM_MODE",
        "LLM_API_KEY",
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_ALLOWED_CHAT_ID",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        monkeypatch.delenv(env_key, raising=False)

    clock = [datetime(2026, 12, 7, 11, 0, tzinfo=SHANGHAI_TZ)]
    monkeypatch.setattr("personal_assistant.assistant.app.now_shanghai", lambda: clock[0])
    monkeypatch.setattr("personal_assistant.assistant.schedule_store.now_shanghai", lambda: clock[0])
    monkeypatch.setattr("personal_assistant.assistant.scheduler.now_shanghai", lambda: clock[0])
    monkeypatch.setattr("personal_assistant.assistant.watch_store.now_shanghai", lambda: clock[0])

    api_key = "sk-browser-e2e-secret"
    tool_gate = tmp_path / "tool_release.gate"
    tool_observations: list[str] = []
    scroll_chunk1_sent = asyncio.Event()
    scroll_release = asyncio.Event()

    # 编排回环 OpenAI SSE 响应：支持带门控的多段 .tool-live-out、富 Markdown+XSS 渲染、以及用于滚动验证的分段超长流
    async def _mock_openai_completions(request: Request) -> Response:
        if request.headers.get("authorization", "") != f"Bearer {api_key}":
            return JSONResponse({"error": {"message": "Unauthorized"}}, status_code=401)
        body = json.loads((await request.body()).decode("utf-8") or "{}")
        msgs = body.get("messages") or []
        last_user_idx = max(i for i, m in enumerate(msgs) if m.get("role") == "user")
        last_user = str(msgs[last_user_idx].get("content") or "")
        turn_tools = [m for m in msgs[last_user_idx + 1 :] if m.get("role") == "tool"]

        if "工具与Markdown" in last_user:
            if not turn_tools:
                py = "\n".join(
                    [
                        "import pathlib, sys, time",
                        "sys.stdout.write('实时进度_阶段1\\n')",
                        "sys.stdout.flush()",
                        f"gate = pathlib.Path({str(tool_gate)!r})",
                        "deadline = time.monotonic() + 8.0",
                        "while not gate.exists() and time.monotonic() < deadline:",
                        "    time.sleep(0.02)",
                        "sys.stdout.write('实时进度_阶段2\\n')",
                        "sys.stdout.flush()",
                    ]
                )
                cmd = f"{shlex.quote(sys.executable)} -c {shlex.quote(py)}"
                return Response(
                    content=_sse_tool_call("call_live_tool", "run_command", {"command": cmd}),
                    media_type="text/event-stream",
                )
            tool_observations.append(str(turn_tools[0].get("content") or ""))
            md_reply = (
                "核心结论：**单线程事件循环 `async_kernel` 已就绪**\n\n"
                "| 模块 | 状态 |\n"
                "| --- | --- |\n"
                "| EventBus | 正常 |\n"
                "| WebChannel | 正常 |\n\n"
                "```python\n"
                "print('browser_code_ok')\n"
                "```\n\n"
                "<img src=x onerror=\"window.__xss_fired=1\">"
                "<script>window.__xss_fired=2</script>"
                "[危险链接](javascript:window.__xss_fired=3)"
            )
            return Response(content=_sse_text(md_reply), media_type="text/event-stream")

        if "长流滚动测试" in last_user:
            # 先吐出超过整屏高度的前 45 行等待浏览器手动上滚，再吐出后续 25 行验证不劫持 scrollTop
            async def _long_stream() -> AsyncIterator[bytes]:
                head_lines = "\n\n".join(f"第 {idx} 段长文本内容：用于撑开真实浏览器滚动区域。" for idx in range(1, 46))
                f1 = {"choices": [{"index": 0, "delta": {"role": "assistant", "content": head_lines + "\n\n"}, "finish_reason": None}]}
                yield f"data: {json.dumps(f1, ensure_ascii=False)}\n\n".encode("utf-8")
                scroll_chunk1_sent.set()
                with contextlib.suppress(TimeoutError, asyncio.CancelledError):
                    await asyncio.wait_for(scroll_release.wait(), timeout=8.0)
                for idx in range(46, 71):
                    delta = {"choices": [{"index": 0, "delta": {"content": f"追加行 {idx}：不应把读者拉回底部。\n\n"}, "finish_reason": None}]}
                    yield f"data: {json.dumps(delta, ensure_ascii=False)}\n\n".encode("utf-8")
                    await asyncio.sleep(0.005)
                yield b'data: {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}\n\n'
                yield b"data: [DONE]\n\n"

            return StreamingResponse(_long_stream(), media_type="text/event-stream")

        return Response(content=_sse_text("收到。"), media_type="text/event-stream")

    openai_asgi = Starlette(routes=[Route("/v1/chat/completions", _mock_openai_completions, methods=["POST"])])

    chrome_pid: int | None = None
    async with _run_loopback_asgi(openai_asgi, name="openai") as openai_origin:
        data_root = tmp_path / "data"
        user_cfg_dir = data_root / "config"
        user_cfg_dir.mkdir(parents=True, exist_ok=True)
        (user_cfg_dir / "models.dsl").write_text(
            f'model browser_llm {{\n'
            f'  api       openai-completions\n'
            f'  base_url  "{openai_origin}/v1"\n'
            f'  model     "browser-e2e-model"\n'
            f'  api_key   "{api_key}"\n'
            f'}}\n'
            f'default browser_llm\n',
            encoding="utf-8",
        )

        app = await build_app(
            data_root=data_root,
            config_root=REPO_ROOT / "config",
            user_config_dir=user_cfg_dir,
            project_root=REPO_ROOT,
            auto_consolidate=False,
            auto_compact=False,
        )
        auth_store = WebAuthStore(app.data_root)
        runtime = AssistantRuntime(
            app,
            scheduler_interval=60.0,
            watch_interval=0.0,
            start_scheduler=True,
            start_watchman=False,
        )
        web = WebChannel(runtime, host="127.0.0.1", port=0, auth_store=auth_store, proactive_enabled=True)
        runtime.register_channel(web)

        try:
            await runtime.start()
            login_url = auth_store.build_login_url(web.base_url)
            ticket = login_url.split("#t=", 1)[1]

            async with _launch_headless_chrome(chrome_bin, tmp_path / "chrome-profile") as (cdp, proc):
                chrome_pid = proc.pid

                # 1) 打开 /#t=<ticket> -> 校验地址栏已清除 #t=、登录遮罩隐藏、真实 HttpOnly Cookie 生效且 JS 读不到 Cookie
                await cdp.send("Page.navigate", {"url": login_url})
                await cdp.wait_for_js(
                    "Boolean(document.getElementById('loginOverlay') && "
                    "!document.getElementById('loginOverlay').classList.contains('open') && "
                    "document.getElementById('statusDot') && "
                    "document.getElementById('statusDot').classList.contains('ok'))",
                    timeout=10.0,
                    desc="ticket 登录完成且主界面就绪",
                )
                # 等待实时 SSE /api/events 真正连上服务端
                await cdp.wait_for_js(
                    "typeof liveEventsHasConnectedOnce !== 'undefined' && liveEventsHasConnectedOnce === true",
                    timeout=8.0,
                    desc="/api/events 建链就绪",
                )

                href_after = str(await cdp.eval_js("window.location.href", await_promise=False))
                assert "#t=" not in href_after and ticket not in href_after, f"地址栏未清除票据：{href_after}"
                visible_cookie = str(await cdp.eval_js("document.cookie", await_promise=False))
                assert "my_helper_session" not in visible_cookie, f"HttpOnly Cookie 不应暴露给 JS：{visible_cookie}"
                api_status_code = await cdp.eval_js(
                    "(async () => (await fetch('/api/status', {credentials:'same-origin'})).status)()",
                    await_promise=True,
                )
                assert api_status_code == 200

                # 2) 输入并发送消息 -> 实测工具运行中出现实时 .tool-live-out 进度，完成后渲染加粗+行内代码、.table-wrap、代码块且 0 XSS
                await cdp.eval_js(
                    "(() => {"
                    "  const el = document.getElementById('input');"
                    "  el.value = '请执行测试工具与Markdown渲染';"
                    "  el.dispatchEvent(new Event('input', {bubbles: true}));"
                    "  document.getElementById('btnSend').click();"
                    "  return true;"
                    "})()",
                    await_promise=False,
                )
                live_out_text = str(
                    await cdp.wait_for_js(
                        "(() => {"
                        "  const el = document.querySelector('.tool-live-out');"
                        "  return el && el.textContent && el.textContent.includes('实时进度_阶段1') ? el.textContent : '';"
                        "})()",
                        timeout=10.0,
                        desc="实时 .tool-live-out 进度渲染",
                    )
                )
                assert "实时进度_阶段1" in live_out_text
                assert "SyntaxError" not in live_out_text

                # 放行工具退出并等待本轮流式回复彻底结束
                tool_gate.write_text("go", encoding="utf-8")
                await cdp.wait_for_js(
                    "(() => {"
                    "  const sendBtn = document.getElementById('btnSend');"
                    "  const stopBtn = document.getElementById('btnStop');"
                    "  return sendBtn && !sendBtn.disabled && stopBtn && stopBtn.classList.contains('hidden') && "
                    "    document.querySelectorAll('.table-wrap table').length >= 1;"
                    "})()",
                    timeout=12.0,
                    desc="流式 Markdown 渲染完成",
                )
                assert len(tool_observations) == 1
                assert "退出码：0" in tool_observations[0]
                assert "实时进度_阶段2" in tool_observations[0]
                md_check = await cdp.eval_js(
                    "(() => {"
                    "  const chat = document.getElementById('chat');"
                    "  const strongCode = chat.querySelector('strong code');"
                    "  const table = chat.querySelector('.table-wrap table');"
                    "  const codeBlock = chat.querySelector('.code-block pre code');"
                    "  const scripts = chat.querySelectorAll('script').length;"
                    "  const onerrors = chat.querySelectorAll('[onerror]').length;"
                    "  const badHref = Array.from(chat.querySelectorAll('a')).some(a => /^javascript:/i.test(a.getAttribute('href') || ''));"
                    "  return {"
                    "    strongCodeText: strongCode ? strongCode.textContent : '',"
                    "    tableText: table ? table.textContent : '',"
                    "    codeText: codeBlock ? codeBlock.textContent : '',"
                    "    scripts,"
                    "    onerrors,"
                    "    badHref,"
                    "    xssFired: typeof window.__xss_fired !== 'undefined',"
                    "  };"
                    "})()",
                    await_promise=False,
                )
                assert isinstance(md_check, dict)
                assert md_check["strongCodeText"] == "async_kernel"
                assert "EventBus" in str(md_check["tableText"]) and "WebChannel" in str(md_check["tableText"])
                assert "browser_code_ok" in str(md_check["codeText"])
                assert md_check["scripts"] == 0 and md_check["onerrors"] == 0
                assert md_check["badHref"] is False and md_check["xssFired"] is False

                # 3) 超长多块流式输出期间手动向上滚动 #chat -> 验证真实浏览器 scrollTop 绝不被劫持拉回底部
                await cdp.eval_js(
                    "(() => {"
                    "  const el = document.getElementById('input');"
                    "  el.value = '长流滚动测试';"
                    "  el.dispatchEvent(new Event('input', {bubbles: true}));"
                    "  document.getElementById('btnSend').click();"
                    "  return true;"
                    "})()",
                    await_promise=False,
                )
                await asyncio.wait_for(scroll_chunk1_sent.wait(), timeout=5.0)
                await cdp.wait_for_js(
                    "(() => {"
                    "  const c = document.getElementById('chat');"
                    "  return c && (c.scrollHeight - c.clientHeight) > 300;"
                    "})()",
                    timeout=8.0,
                    desc="长流首段撑开可滚动高度",
                )
                pinned_after_up = await cdp.eval_js(
                    "(() => {"
                    "  const c = document.getElementById('chat');"
                    "  c.scrollTop = 24;"
                    "  c.dispatchEvent(new Event('scroll'));"
                    "  return {scrollTop: c.scrollTop, maxScroll: c.scrollHeight - c.clientHeight};"
                    "})()",
                    await_promise=False,
                )
                assert isinstance(pinned_after_up, dict)
                assert float(pinned_after_up["scrollTop"]) <= 40.0
                assert float(pinned_after_up["maxScroll"]) > 300.0

                scroll_release.set()
                await cdp.wait_for_js(
                    "(() => {"
                    "  const c = document.getElementById('chat');"
                    "  const stopBtn = document.getElementById('btnStop');"
                    "  return stopBtn && stopBtn.classList.contains('hidden') && c.textContent.includes('追加行 70');"
                    "})()",
                    timeout=10.0,
                    desc="长流后段全部到达",
                )
                final_scroll = await cdp.eval_js(
                    "(() => {"
                    "  const c = document.getElementById('chat');"
                    "  const btn = document.getElementById('btnScrollBottom');"
                    "  return {"
                    "    scrollTop: c.scrollTop,"
                    "    maxScroll: c.scrollHeight - c.clientHeight,"
                    "    scrollBtnVisible: Boolean(btn && !btn.classList.contains('hidden')),"
                    "  };"
                    "})()",
                    await_promise=False,
                )
                assert isinstance(final_scroll, dict)
                assert float(final_scroll["scrollTop"]) < 100.0, (
                    f"流式追加时劫持了用户 scrollTop：{final_scroll}"
                )
                assert float(final_scroll["maxScroll"]) > 500.0
                assert final_scroll["scrollBtnVisible"] is True

                # 4) 后端触发真实定时提醒 + 带 last_error 的任务 + BackgroundTaskCompleted -> 免刷新点亮 #watchDot、弹 Toast、聊天同步并展示 j.last_error
                err_job = app.schedule_store.add_job(
                    chat_id="web",
                    kind="notify",
                    schedule_type="daily",
                    spec="23:55",
                    payload="带错误记录的周期任务",
                )
                app.schedule_store.record_error(err_job.job_id, "模拟通道投递失败 E_NET_503")

                app.schedule_store.add_job(
                    chat_id="web",
                    kind="notify",
                    schedule_type="once",
                    spec="2026-12-07 11:01",
                    payload="浏览器免刷新实时提醒",
                )
                clock[0] = datetime(2026, 12, 7, 11, 2, tzinfo=SHANGHAI_TZ)
                runtime.wake_scheduler()

                await runtime.bus.publish(
                    BackgroundTaskCompleted(
                        execution_id=88,
                        chat_id="web",
                        command="echo secret_ignored",
                        status="completed",
                        exit_code=0,
                        duration_ms=42.0,
                        output_tail="bg_browser_tail_ok",
                    )
                )

                live_dom = await cdp.wait_for_js(
                    "(() => {"
                    "  const dot = document.getElementById('watchDot');"
                    "  const toast = document.getElementById('toastStack');"
                    "  const chat = document.getElementById('chat');"
                    "  const okDot = Boolean(dot && dot.classList.contains('visible'));"
                    "  const toastText = toast ? toast.textContent : '';"
                    "  const chatText = chat ? chat.textContent : '';"
                    "  if (okDot && toastText.includes('后台任务已完成') && chatText.includes('浏览器免刷新实时提醒')) {"
                    "    return {okDot, toastText, hasReminder: true};"
                    "  }"
                    "  return null;"
                    "})()",
                    timeout=10.0,
                    desc="免刷新 /api/events 驱动 watchDot、Toast 与提醒历史同步",
                )
                assert isinstance(live_dom, dict) and live_dom["okDot"] is True
                assert "退出码 0" in str(live_dom["toastText"])

                # 展开右侧值班工作台，校验 j.last_error 真实渲染在 .job-error 中
                await cdp.eval_js("document.getElementById('btnWorkbenchWatch').click(); true;", await_promise=False)
                job_err_text = str(
                    await cdp.wait_for_js(
                        "(() => {"
                        "  const el = document.querySelector('#jobsList .job-error');"
                        "  return el ? el.textContent : '';"
                        "})()",
                        timeout=8.0,
                        desc="工作台定时任务列表渲染 j.last_error",
                    )
                )
                assert "模拟通道投递失败 E_NET_503" in job_err_text

                # 5) 零未捕获页面异常与零 console.error
                assert cdp.runtime_exceptions == [], f"浏览器出现未捕获异常：{cdp.runtime_exceptions}"
                assert cdp.console_errors == [], f"浏览器出现 console.error：{cdp.console_errors}"
        finally:
            scroll_release.set()
            await runtime.aclose(timeout=5.0)

    # 验证 Chrome 进程已彻底退出，零僵尸进程残留
    assert chrome_pid is not None
    deadline = time.monotonic() + 3.0
    alive = True
    while time.monotonic() < deadline:
        try:
            os.kill(chrome_pid, 0)
        except (ProcessLookupError, PermissionError):
            alive = False
            break
        await asyncio.sleep(0.05)
    assert not alive, f"无头 Chrome 进程 PID={chrome_pid} 泄漏存活"


# 浏览器 E2E 专用轻量外部不透明通道桩（验证前端用量面板零硬编码遮蔽与隐私隔离）
class _E2EOpaqueChannel:
    mirrors_proactive_to_peers: bool = False
    receives_proactive_mirror: bool = False

    # 初始化外部通道标识、前缀元组与授权会话
    def __init__(self, *, channel_id: str, prefix: str, allowed_chat_id: str) -> None:
        self.channel_id = channel_id
        self.chat_prefixes = (prefix,)
        self._allowed = allowed_chat_id
        self.capabilities = ChannelCapabilities(
            chat_prefixes=self.chat_prefixes,
            mirrors_proactive_to_peers=False,
            receives_proactive_mirror=False,
            default_chat_id=allowed_chat_id,
        )
        self._state: ChannelState = "stopped"

    # 仅归属授权外部会话
    def owns(self, chat_id: str) -> bool:
        return chat_id == self._allowed

    # 返回通道就绪状态
    def is_ready(self) -> bool:
        return self._state == "running"

    # 返回通道状态快照
    def status_snapshot(self) -> Mapping[str, object]:
        return {"state": self._state}

    # 启动外部通道桩
    async def start(self, bus: EventBus, registry: ChannelRegistry) -> None:
        del bus, registry
        self._state = "running"

    # 空出站投递钩子
    async def deliver(self, event: OutboundMessage) -> None:
        del event

    # 停止外部通道桩
    async def stop(self) -> None:
        self._state = "stopped"


# 构造携带 prompt_tokens_details.cached_tokens 的 OpenAI SSE 文本回复帧
def _sse_text_with_cache(
    text: str,
    *,
    prompt_tokens: int = 1200,
    cached_tokens: int = 960,
    completion_tokens: int = 60,
) -> bytes:
    frames = [
        {"choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {
            "choices": [],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "prompt_tokens_details": {"cached_tokens": cached_tokens},
            },
        },
    ]
    return ("".join(f"data: {json.dumps(f, ensure_ascii=False)}\n\n" for f in frames) + "data: [DONE]\n\n").encode(
        "utf-8"
    )


# 真实无头 Chromium 端到端验证：刷新页面与切会话保留历史工具卡片/缓存耗时行 + 右侧「用量与轨迹」Tab（KPI/模型表/隐私脱敏/窗口切换/SSE 自动静默刷新/0 XSS/0 报错）
async def test_real_headless_chromium_history_trace_replay_and_usage_workbench(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chrome_bin = _require_or_skip_chrome()
    for env_key in (
        "LLM_MODE",
        "LLM_API_KEY",
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_ALLOWED_CHAT_ID",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        monkeypatch.delenv(env_key, raising=False)

    fixed_now = datetime(2026, 12, 8, 15, 0, tzinfo=SHANGHAI_TZ)
    monkeypatch.setattr("personal_assistant.assistant.app.now_shanghai", lambda: fixed_now)

    api_key = "sk-usage-e2e-secret"

    # 回环 OpenAI SSE 服务：收到“执行工具并落盘”时先调 run_command，再吐出带服务端缓存命中的答复
    async def _mock_openai_completions(request: Request) -> Response:
        if request.headers.get("authorization", "") != f"Bearer {api_key}":
            return JSONResponse({"error": {"message": "Unauthorized"}}, status_code=401)
        body = json.loads((await request.body()).decode("utf-8") or "{}")
        msgs = body.get("messages") or []
        last_user_idx = max(i for i, m in enumerate(msgs) if m.get("role") == "user")
        last_user = str(msgs[last_user_idx].get("content") or "")
        turn_tools = [m for m in msgs[last_user_idx + 1 :] if m.get("role") == "tool"]

        if "执行工具并落盘" in last_user:
            if not turn_tools:
                cmd = f"{shlex.quote(sys.executable)} -c {shlex.quote('print(\"trace_replay_stdout_ok\")')}"
                return Response(
                    content=_sse_tool_call("call_replay_1", "run_command", {"command": cmd}),
                    media_type="text/event-stream",
                )
            return Response(
                content=_sse_text_with_cache(
                    "沙箱命令已执行完成，轨迹已持久化。",
                    prompt_tokens=1200,
                    cached_tokens=960,
                    completion_tokens=60,
                ),
                media_type="text/event-stream",
            )
        return Response(content=_sse_text_with_cache("收到。"), media_type="text/event-stream")

    openai_asgi = Starlette(routes=[Route("/v1/chat/completions", _mock_openai_completions, methods=["POST"])])

    chrome_pid: int | None = None
    async with _run_loopback_asgi(openai_asgi, name="usage-openai") as openai_origin:
        data_root = tmp_path / "data"
        user_cfg_dir = data_root / "config"
        user_cfg_dir.mkdir(parents=True, exist_ok=True)
        (user_cfg_dir / "models.dsl").write_text(
            f'model browser_llm {{\n'
            f'  api       openai-completions\n'
            f'  base_url  "{openai_origin}/v1"\n'
            f'  model     "browser-e2e-model"\n'
            f'  api_key   "{api_key}"\n'
            f'}}\n'
            f'default browser_llm\n',
            encoding="utf-8",
        )

        app = await build_app(
            data_root=data_root,
            config_root=REPO_ROOT / "config",
            user_config_dir=user_cfg_dir,
            project_root=REPO_ROOT,
            auto_consolidate=False,
            auto_compact=False,
        )
        auth_store = WebAuthStore(app.data_root)
        runtime = AssistantRuntime(app, start_scheduler=False, start_watchman=False)
        web = WebChannel(runtime, host="127.0.0.1", port=0, auth_store=auth_store)
        runtime.register_channel(web)
        runtime.register_channel(
            _E2EOpaqueChannel(channel_id="telegram", prefix="telegram:", allowed_chat_id="telegram:55667788")
        )
        runtime.register_channel(
            _E2EOpaqueChannel(channel_id="feishu", prefix="feishu:", allowed_chat_id="feishu:202699")
        )

        # 预置跨时间窗历史消息与外部会话轨迹（含旧无轨迹消息、多模型与 XSS 探针载荷）
        await app.state.append_turn(
            "web",
            "旧无轨迹问题",
            "旧无轨迹回复",
            created_at="2026-11-18T08:00:00+08:00",
        )
        await app.state.append_turn(
            "web",
            "三天前查笔记",
            "三天前笔记已整理。",
            created_at="2026-12-05T10:00:00+08:00",
            trace={
                "model": "deepseek-reasoner",
                "llm_calls": 1,
                "prompt_tokens": 1000,
                "cached_tokens": 700,
                "completion_tokens": 120,
                "prefix_reuse_rate": 0.88,
                "total_ms": 420.0,
                "ttft_ms": 60.0,
                "llm_ms": 380.0,
                "tool_ms": 30.0,
                "tool_calls_count": 1,
                "tool_errors_count": 0,
                "tool_calls": [
                    {
                        "tool": "read_file",
                        "label": "读学习笔记",
                        "call_id": "c_hist_3d",
                        "arguments": '{"path":"study.md"}',
                        "observation": "学习进度 80%",
                        "duration_ms": 30.0,
                        "is_error": False,
                    }
                ],
            },
        )
        await app.state.append_turn(
            "web-notes",
            "另一个会话的问题",
            "另一个会话的回复。",
            created_at="2026-11-18T09:00:00+08:00",
            trace={
                "model": "gpt-4o-mini",
                "llm_calls": 1,
                "prompt_tokens": 400,
                "cached_tokens": 200,
                "completion_tokens": 80,
                "total_ms": 190.0,
                "ttft_ms": 25.0,
                "llm_ms": 170.0,
                "tool_ms": 15.0,
                "tool_calls_count": 1,
                "tool_errors_count": 0,
                "tool_calls": [
                    {
                        "tool": "search_memory",
                        "label": "检索历史记忆",
                        "call_id": "c_other_sess",
                        "arguments": '{"query":"review"}',
                        "observation": "命中复习卡片",
                        "duration_ms": 15.0,
                        "is_error": False,
                    }
                ],
            },
        )
        await app.state.append_turn(
            "telegram:55667788",
            "Telegram 私聊",
            "Telegram 回复",
            created_at="2026-12-05T11:30:00+08:00",
            trace={
                "model": "deepseek-chat",
                "llm_calls": 1,
                "prompt_tokens": 600,
                "cached_tokens": 300,
                "completion_tokens": 90,
                "total_ms": 310.0,
                "ttft_ms": 45.0,
                "llm_ms": 250.0,
                "tool_ms": 50.0,
                "tool_calls_count": 1,
                "tool_errors_count": 1,
                "tool_calls": [
                    {
                        "tool": "run_command",
                        "label": "TG_SECRET_LABEL_999",
                        "call_id": "tg_c1",
                        "arguments": '{"cmd":"TG_SECRET_CANARY_999"}',
                        "observation": "TG_SECRET_OBS_999",
                        "duration_ms": 50.0,
                        "is_error": True,
                    }
                ],
            },
        )
        await app.state.append_turn(
            "feishu:202699",
            "飞书私聊",
            "飞书回复",
            created_at="2026-12-08T12:00:00+08:00",
            trace={
                "model": "deepseek-chat",
                "llm_calls": 1,
                "prompt_tokens": 500,
                "cached_tokens": 250,
                "completion_tokens": 50,
                "total_ms": 200.0,
                "ttft_ms": 30.0,
                "llm_ms": 180.0,
                "tool_ms": 10.0,
                "tool_calls_count": 1,
                "tool_errors_count": 0,
                "tool_calls": [
                    {
                        "tool": '<img src=x onerror="window.__usage_xss=1">',
                        "label": "FEISHU_SECRET_LABEL_888",
                        "call_id": "fs_c1",
                        "arguments": '{"path":"FEISHU_SECRET_CANARY_888"}',
                        "observation": "FEISHU_SECRET_OBS_888",
                        "duration_ms": 10.0,
                        "is_error": False,
                    }
                ],
            },
        )

        try:
            await runtime.start()
            login_url = auth_store.build_login_url(web.base_url)

            async with _launch_headless_chrome(chrome_bin, tmp_path / "chrome-usage-profile") as (cdp, proc):
                chrome_pid = proc.pid
                await cdp.send("Page.navigate", {"url": login_url})
                await cdp.wait_for_js(
                    "Boolean(document.getElementById('loginOverlay') && "
                    "!document.getElementById('loginOverlay').classList.contains('open') && "
                    "typeof liveEventsHasConnectedOnce !== 'undefined' && liveEventsHasConnectedOnce === true)",
                    timeout=10.0,
                    desc="登录并连上 /api/events",
                )

                # 1) 发一轮触发真实工具的对话，等回复结束落盘
                await cdp.eval_js(
                    "(() => {"
                    "  const el = document.getElementById('input');"
                    "  el.value = '请执行工具并落盘测试';"
                    "  el.dispatchEvent(new Event('input', {bubbles: true}));"
                    "  document.getElementById('btnSend').click();"
                    "  return true;"
                    "})()",
                    await_promise=False,
                )
                await cdp.wait_for_js(
                    "(() => {"
                    "  const stopBtn = document.getElementById('btnStop');"
                    "  const chat = document.getElementById('chat');"
                    "  return stopBtn && stopBtn.classList.contains('hidden') && "
                    "    chat && chat.textContent.includes('轨迹已持久化');"
                    "})()",
                    timeout=12.0,
                    desc="真实工具回合执行完成",
                )

                # 2) 整页刷新 -> 验证历史助手消息仍完整恢复可折叠工具卡片与缓存/耗时/模型 meta 行
                await cdp.reload_and_wait(ignore_cache=True)
                await cdp.wait_for_js(
                    "(() => {"
                    "  const chat = document.getElementById('chat');"
                    "  return chat && chat.textContent.includes('轨迹已持久化') && "
                    "    chat.querySelectorAll('details.tools').length >= 2;"
                    "})()",
                    timeout=10.0,
                    desc="刷新页面后恢复历史工具卡片",
                )
                replay_state = await cdp.eval_js(
                    "(() => {"
                    "  const msgs = Array.from(document.querySelectorAll('#chat .msg.assistant'));"
                    "  const toolDetails = Array.from(document.querySelectorAll('#chat details.tools'));"
                    "  const submetas = Array.from(document.querySelectorAll('#chat .submeta')).map(e => e.textContent || '');"
                    "  const legacyMsg = msgs.find(m => (m.textContent || '').includes('旧无轨迹回复'));"
                    "  const latestTool = toolDetails[toolDetails.length - 1];"
                    "  const wasCollapsed = latestTool ? !latestTool.open : false;"
                    "  if (latestTool) latestTool.open = true;"
                    "  return {"
                    "    toolCount: toolDetails.length,"
                    "    wasCollapsed,"
                    "    latestToolText: latestTool ? (latestTool.textContent || '') : '',"
                    "    submetas,"
                    "    legacyHasTool: Boolean(legacyMsg && legacyMsg.querySelector('details.tools')),"
                    "  };"
                    "})()",
                    await_promise=False,
                )
                assert isinstance(replay_state, dict)
                assert replay_state["toolCount"] == 2
                assert replay_state["wasCollapsed"] is True
                assert "run_command" in str(replay_state["latestToolText"])
                assert "trace_replay_stdout_ok" in str(replay_state["latestToolText"])
                assert replay_state["legacyHasTool"] is False
                joined_meta = " | ".join(str(x) for x in replay_state["submetas"])
                assert "服务端缓存" in joined_meta
                assert "总计" in joined_meta
                assert "browser-e2e-model" in joined_meta
                assert "deepseek-reasoner" in joined_meta

                # 切换到另一会话 web-notes 再切回 web，验证跨会话切换同样保留轨迹卡片
                await cdp.eval_js(
                    "(() => {"
                    "  const btn = document.querySelector('#sessionList .session-row[data-chat-id=\"web-notes\"]');"
                    "  if (btn) btn.click();"
                    "  return Boolean(btn);"
                    "})()",
                    await_promise=False,
                )
                other_sess_ok = await cdp.wait_for_js(
                    "(() => {"
                    "  const chat = document.getElementById('chat');"
                    "  const tool = chat && chat.querySelector('details.tools');"
                    "  const meta = chat && chat.querySelector('.submeta');"
                    "  return tool && meta && (tool.textContent || '').includes('search_memory') && (meta.textContent || '').includes('gpt-4o-mini');"
                    "})()",
                    timeout=8.0,
                    desc="切换会话后恢复另一会话工具卡片与模型标签",
                )
                assert other_sess_ok is True

                await cdp.eval_js(
                    "document.querySelector('#sessionList .session-row[data-chat-id=\"web\"]').click(); true;",
                    await_promise=False,
                )
                await cdp.wait_for_js(
                    "document.getElementById('chat').textContent.includes('轨迹已持久化')",
                    timeout=8.0,
                    desc="切回默认会话",
                )

                # 3) 打开右侧工作台第 3 个 Tab「用量与轨迹」，验证 KPI、按模型表、近期轨迹、外部脱敏与 XSS 防护
                await cdp.eval_js(
                    "(() => {"
                    "  document.getElementById('btnWorkbenchWatch').click();"
                    "  const tab = document.querySelector('[data-wb-tab=\"usage\"]');"
                    "  if (tab) tab.click();"
                    "  return Boolean(tab);"
                    "})()",
                    await_promise=False,
                )
                await cdp.wait_for_js(
                    "(() => {"
                    "  const pane = document.getElementById('wb-usage');"
                    "  const kpi = document.getElementById('wbUsageKpis');"
                    "  const recent = document.getElementById('wbUsageRecent');"
                    "  return pane && !pane.classList.contains('hidden') && "
                    "    kpi && kpi.children.length >= 4 && "
                    "    recent && recent.querySelectorAll('.usage-row').length === 5;"
                    "})()",
                    timeout=8.0,
                    desc="用量与轨迹面板加载全部 5 轮数据",
                )

                # 展开面板里所有工具折叠，强测外部敏感词零泄漏与 0 XSS
                usage_check = await cdp.eval_js(
                    "(() => {"
                    "  const pane = document.getElementById('wb-usage');"
                    "  for (const d of pane.querySelectorAll('details')) d.open = true;"
                    "  const turnsVal = document.querySelector('#wbUsageKpis [data-kpi=\"turns\"]');"
                    "  const modelRows = Array.from(document.querySelectorAll('#wbUsageModels tbody tr')).map(r => r.textContent || '');"
                    "  const fullText = document.body.innerText || '';"
                    "  const paneHtml = pane.innerHTML || '';"
                    "  return {"
                    "    turns: turnsVal ? turnsVal.textContent.trim() : '',"
                    "    kpiText: document.getElementById('wbUsageKpis').textContent || '',"
                    "    modelCount: modelRows.length,"
                    "    modelsJoined: modelRows.join(' | '),"
                    "    recentText: document.getElementById('wbUsageRecent').textContent || '',"
                    "    fullText,"
                    "    paneHtml,"
                    "    xssFired: typeof window.__usage_xss !== 'undefined',"
                    "    injectedOnerror: pane.querySelectorAll('[onerror]').length,"
                    "  };"
                    "})()",
                    await_promise=False,
                )
                assert isinstance(usage_check, dict)
                assert usage_check["turns"] == "5"
                assert "缓存命中" in str(usage_check["kpiText"])
                assert "TTFT" in str(usage_check["kpiText"])
                assert "报错" in str(usage_check["kpiText"])
                assert usage_check["modelCount"] == 4
                for model_name in ("browser-e2e-model", "deepseek-chat", "deepseek-reasoner", "gpt-4o-mini"):
                    assert model_name in str(usage_check["modelsJoined"])
                recent_text = str(usage_check["recentText"])
                assert "telegram:***" in recent_text
                assert "feishu:***" in recent_text
                assert "外部会话参数已脱敏" in recent_text
                assert usage_check["xssFired"] is False
                assert usage_check["injectedOnerror"] == 0
                for leaked in (
                    "55667788",
                    "202699",
                    "TG_SECRET_CANARY_999",
                    "TG_SECRET_OBS_999",
                    "TG_SECRET_LABEL_999",
                    "FEISHU_SECRET_CANARY_888",
                    "FEISHU_SECRET_OBS_888",
                    "FEISHU_SECRET_LABEL_888",
                ):
                    assert leaked not in str(usage_check["fullText"]), f"页面文本泄漏外部敏感信息：{leaked}"
                    assert leaked not in str(usage_check["paneHtml"]), f"面板 HTML 泄漏外部敏感信息：{leaked}"

                # 4) 验证时间范围切换：今日 (days=1 -> 2 轮) -> 近 7 天 (days=7 -> 4 轮) -> 全部 (days=0 -> 5 轮)
                await cdp.eval_js("document.querySelector('[data-usage-days=\"1\"]').click(); true;", await_promise=False)
                await cdp.wait_for_js(
                    "(document.querySelector('#wbUsageKpis [data-kpi=\"turns\"]') || {}).textContent === '2' && "
                    "document.querySelectorAll('#wbUsageRecent .usage-row').length === 2",
                    timeout=6.0,
                    desc="切换今日 (days=1) 显示 2 轮",
                )
                await cdp.eval_js("document.querySelector('[data-usage-days=\"7\"]').click(); true;", await_promise=False)
                await cdp.wait_for_js(
                    "(document.querySelector('#wbUsageKpis [data-kpi=\"turns\"]') || {}).textContent === '4' && "
                    "document.querySelectorAll('#wbUsageRecent .usage-row').length === 4",
                    timeout=6.0,
                    desc="切换近 7 天 (days=7) 显示 4 轮",
                )
                await cdp.eval_js("document.querySelector('[data-usage-days=\"0\"]').click(); true;", await_promise=False)
                await cdp.wait_for_js(
                    "(document.querySelector('#wbUsageKpis [data-kpi=\"turns\"]') || {}).textContent === '5' && "
                    "document.querySelectorAll('#wbUsageRecent .usage-row').length === 5",
                    timeout=6.0,
                    desc="切回全部 (days=0) 显示 5 轮",
                )

                # 5) 验证 SSE chat_updated 静默自动刷新激活中的用量面板（无需手动点击刷新）
                await app.state.append_turn(
                    "web",
                    "静默刷新测试",
                    "静默刷新完成。",
                    created_at="2026-12-08T15:05:00+08:00",
                    trace={
                        "model": "browser-e2e-model",
                        "llm_calls": 1,
                        "prompt_tokens": 300,
                        "cached_tokens": 240,
                        "completion_tokens": 30,
                        "total_ms": 110.0,
                        "ttft_ms": 20.0,
                        "llm_ms": 110.0,
                        "tool_ms": 0.0,
                        "tool_calls": [],
                    },
                )
                await cdp.wait_for_js(
                    "(document.querySelector('#wbUsageKpis [data-kpi=\"turns\"]') || {}).textContent === '6' && "
                    "document.querySelectorAll('#wbUsageRecent .usage-row').length === 6",
                    timeout=8.0,
                    desc="SSE chat_updated 静默自动刷新用量面板至 6 轮",
                )

                # 6) 零页面未捕获异常、零 console.error
                assert cdp.runtime_exceptions == [], f"浏览器出现未捕获异常：{cdp.runtime_exceptions}"
                assert cdp.console_errors == [], f"浏览器出现 console.error：{cdp.console_errors}"
        finally:
            await runtime.aclose(timeout=5.0)

    assert chrome_pid is not None
    deadline = time.monotonic() + 3.0
    alive = True
    while time.monotonic() < deadline:
        try:
            os.kill(chrome_pid, 0)
        except (ProcessLookupError, PermissionError):
            alive = False
            break
        await asyncio.sleep(0.05)
    assert not alive, f"无头 Chrome 进程 PID={chrome_pid} 泄漏存活"


# 真实无头 Chromium 端到端验证：透明值班工作台（添加/删除 RSS 订阅源、编辑保存 notes.md 与 SSE 脏稿防覆写、一键消解 inbox、日期切换查留痕与事件流、全链路 XSS 惰性渲染与 0 报错）
async def test_real_headless_chromium_watch_panel_transparency_and_xss(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chrome_bin = _require_or_skip_chrome()
    for env_key in (
        "LLM_MODE",
        "LLM_API_KEY",
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_ALLOWED_CHAT_ID",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        monkeypatch.delenv(env_key, raising=False)

    now_today = datetime(2026, 12, 9, 21, 35, tzinfo=SHANGHAI_TZ)
    now_yesterday = datetime(2026, 12, 8, 10, 15, tzinfo=SHANGHAI_TZ)
    clock = [now_today]
    monkeypatch.setattr("personal_assistant.assistant.app.now_shanghai", lambda: clock[0])
    monkeypatch.setattr("personal_assistant.assistant.watch_store.now_shanghai", lambda: clock[0])

    data_root = tmp_path / "data"
    user_cfg_dir = data_root / "config"
    user_cfg_dir.mkdir(parents=True, exist_ok=True)
    app = await build_app(
        data_root=data_root,
        config_root=REPO_ROOT / "config",
        user_config_dir=user_cfg_dir,
        project_root=REPO_ROOT,
        auto_consolidate=False,
        auto_compact=False,
    )
    store = app.watch_store
    store.ensure_workspace()
    store.write_watch_instructions("# 嘱托清单\n- 关注 AI 编译器进展 (until: 2026-12-31)\n")
    store.write_notes('# 值班便签\n- [2026-12-09] 初始便签 <img src=x onerror="window.__watch_xss=1">\n')

    # 手工写入一条含 XSS 名称与 javascript: 危险链接的既有订阅源，强测前端绝不拼出 javascript: <a href>
    store.feeds_file.write_text(
        json.dumps(
            {
                "feeds": [
                    {
                        "name": '恶意源<img src=x onerror="window.__watch_xss=2">',
                        "url": "javascript:alert(1)",
                    }
                ]
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    store.append_inbox(
        '待看论文 <img src=x onerror="window.__watch_xss=3">',
        detail="今日优先阅读",
        source="rss:arXiv",
        url="https://arxiv.org/abs/2612.00001",
        now=now_today,
    )
    store.append_inbox(
        "保留第二条待看",
        detail="稍后处理",
        source="manual",
        now=now_today,
    )

    # 今日与昨日值班日志（含后台变更留痕 + 记忆改动、唤醒、晚间复盘、采集异常与 XSS 载荷）
    store.append_log(
        '- [10:15] 后台变更留痕（watch_wake）：notes.md +1/-0；memory 无改动｜摘录：昨日专属留痕 CANARY_YESTERDAY_AUDIT',
        now=now_yesterday,
    )
    store.append_log(
        "\n".join(
            [
                '- [21:30] 后台变更留痕（daily_review）：memory/projects.md +1/-0；inbox.md +0/-1｜摘录：今日记忆留痕 <img src=x onerror="window.__watch_xss=4">',
                "- 唤醒结果：已唤醒主助手（涉及 1 条事件，实际推送 1 条）",
                "- 完成每日晚间复盘（实际推送 1 条）",
                "- 观察源采集失败（1 项）：\n  - `rss:Flaky`：TimeoutError",
            ]
        ),
        now=now_today,
    )

    # 今日与昨日观察事件（含 XSS 标题/正文与合法 https 链接）
    store.emit(
        WatchEventDraft(
            source="watch:due",
            title="昨日事件 CANARY_YESTERDAY_EVENT",
            text="昨日定时回看已触发",
            url="https://example.com/yesterday",
            key="yest-e2e-1",
        ),
        now=now_yesterday,
    )
    store.emit(
        WatchEventDraft(
            source="rss:arXiv",
            title='今日论文 <img src=x onerror="window.__watch_xss=5">',
            text="正文含 javascript:alert(1) 与关键摘要",
            url="https://arxiv.org/abs/2612.00001",
            key="today-e2e-1",
        ),
        now=now_today,
    )

    auth_store = WebAuthStore(app.data_root)
    runtime = AssistantRuntime(app, start_scheduler=False, start_watchman=False)
    web = WebChannel(runtime, host="127.0.0.1", port=0, auth_store=auth_store)
    runtime.register_channel(web)

    chrome_pid: int | None = None
    try:
        await runtime.start()
        login_url = auth_store.build_login_url(web.base_url)

        async with _launch_headless_chrome(chrome_bin, tmp_path / "chrome-watch-profile") as (cdp, proc):
            chrome_pid = proc.pid
            await cdp.send("Page.navigate", {"url": login_url})
            await cdp.wait_for_js(
                "Boolean(document.getElementById('loginOverlay') && "
                "!document.getElementById('loginOverlay').classList.contains('open') && "
                "typeof liveEventsHasConnectedOnce !== 'undefined' && liveEventsHasConnectedOnce === true)",
                timeout=10.0,
                desc="登录并连上 /api/events",
            )

            # 1) 打开右侧「值班与提醒」面板，确认留痕、事件流、订阅源、便签、待看全部就绪
            await cdp.eval_js(
                "(() => {"
                "  const modal = document.getElementById('modal');"
                "  if (modal) modal.classList.remove('open');"
                "  document.getElementById('btnWorkbenchWatch').click();"
                "  return true;"
                "})()",
                await_promise=False,
            )
            await cdp.wait_for_js(
                "(() => {"
                "  const pane = document.getElementById('wb-watch');"
                "  const logs = document.getElementById('watchLogEntries');"
                "  const feeds = document.getElementById('watchFeedsList');"
                "  return pane && !pane.classList.contains('hidden') && "
                "    logs && logs.querySelectorAll('.watch-log-item').length >= 4 && "
                "    feeds && feeds.querySelectorAll('.watch-feed-row').length === 1;"
                "})()",
                timeout=8.0,
                desc="值班与提醒面板首次加载完成",
            )

            # 展开事件流，校验留痕标签、安全外链与 javascript: 危险源未被渲染为 <a>
            init_check = await cdp.eval_js(
                "(() => {"
                "  document.getElementById('watchEventsDetails').open = true;"
                "  const pane = document.getElementById('wb-watch');"
                "  const auditEl = pane.querySelector('.watch-log-item.kind-audit');"
                "  const memPill = pane.querySelector('.watch-kind-pill.mem-diff');"
                "  const evLink = pane.querySelector('#watchEventsList a.watch-ext-link');"
                "  const badHref = Array.from(pane.querySelectorAll('a')).some("
                "    a => !/^https?:\\/\\//i.test(a.getAttribute('href') || '')"
                "  );"
                "  return {"
                "    auditText: auditEl ? auditEl.textContent : '',"
                "    hasMemPill: Boolean(memPill),"
                "    evHref: evLink ? evLink.getAttribute('href') : '',"
                "    evText: document.getElementById('watchEventsList').textContent || '',"
                "    feedsText: document.getElementById('watchFeedsList').textContent || '',"
                "    badHref,"
                "    onerrors: pane.querySelectorAll('[onerror]').length,"
                "    scripts: pane.querySelectorAll('script').length,"
                "    xssFired: typeof window.__watch_xss !== 'undefined',"
                "  };"
                "})()",
                await_promise=False,
            )
            assert isinstance(init_check, dict)
            assert "今日记忆留痕" in str(init_check["auditText"])
            assert init_check["hasMemPill"] is True
            assert init_check["evHref"] == "https://arxiv.org/abs/2612.00001"
            assert "今日论文" in str(init_check["evText"])
            assert "javascript:alert(1)" in str(init_check["feedsText"])
            assert init_check["badHref"] is False
            assert init_check["onerrors"] == 0 and init_check["scripts"] == 0 and init_check["xssFired"] is False

            # 2) 通过 UI 添加合法 RSS 订阅源并验证落盘 feeds.json；再一键删除新源
            await cdp.eval_js(
                "(() => {"
                "  document.getElementById('watchFeedNameInput').value = 'HackerNews';"
                "  document.getElementById('watchFeedUrlInput').value = 'https://news.ycombinator.com/rss';"
                "  document.getElementById('btnAddFeed').click();"
                "  return true;"
                "})()",
                await_promise=False,
            )
            await cdp.wait_for_js(
                "document.getElementById('watchFeedsList').textContent.includes('HackerNews') && "
                "document.querySelectorAll('#watchFeedsList .watch-feed-row').length === 2",
                timeout=8.0,
                desc="添加 RSS 订阅源显示在列表中",
            )
            persisted_feeds = json.loads(store.feeds_file.read_text(encoding="utf-8"))["feeds"]
            assert any(f["name"] == "HackerNews" and f["url"] == "https://news.ycombinator.com/rss" for f in persisted_feeds)

            # 点击删除按钮移除 HackerNews 并确认 feeds.json 落盘同步删除
            await cdp.eval_js(
                "(() => {"
                "  const btn = document.querySelector('.watch-feed-del-btn[data-feed-name=\"HackerNews\"]');"
                "  if (btn) btn.click();"
                "  return Boolean(btn);"
                "})()",
                await_promise=False,
            )
            await cdp.wait_for_js(
                "!document.getElementById('watchFeedsList').textContent.includes('HackerNews') && "
                "document.querySelectorAll('#watchFeedsList .watch-feed-row').length === 1",
                timeout=8.0,
                desc="一键删除 RSS 订阅源",
            )
            persisted_after_del = json.loads(store.feeds_file.read_text(encoding="utf-8"))["feeds"]
            assert not any(f["name"] == "HackerNews" for f in persisted_after_del)

            # 3) 编辑 notes.md -> 验证 SSE watch_updated 不覆写未保存脏稿 -> 保存并校验落盘
            await cdp.eval_js(
                "(() => {"
                "  const ta = document.getElementById('watchNotesInput');"
                "  ta.value = '# 值班便签\\n- 浏览器端已保存便签 <img src=x onerror=\"window.__watch_xss=6\">';"
                "  ta.dispatchEvent(new Event('input', {bubbles: true}));"
                "  ta.blur();"
                "  return true;"
                "})()",
                await_promise=False,
            )
            # 后端写入哨兵日志并触发 SSE watch_updated，确定性等到哨兵落入 DOM 后再断言脏稿未被覆盖（零盲目 sleep）
            store.write_notes("# 值班便签\n- 服务端后台并发更新不应覆盖脏稿\n")
            store.append_log("- CANARY_SSE_DIRTY_GUARD_APPLIED", now=now_today)
            await runtime.bus.publish(StateChanged(scope="watch", detail="bg_dirty_guard_test"))
            await cdp.wait_for_js(
                "document.getElementById('watchLogEntries').textContent.includes('CANARY_SSE_DIRTY_GUARD_APPLIED')",
                timeout=8.0,
                desc="SSE watch_updated 哨兵日志真实落入 DOM",
            )
            still_dirty_val = str(
                await cdp.eval_js("document.getElementById('watchNotesInput').value", await_promise=False)
            )
            assert "浏览器端已保存便签" in still_dirty_val

            await cdp.eval_js("document.getElementById('btnSaveNotes').click(); true;", await_promise=False)
            await cdp.wait_for_js(
                "document.getElementById('watchNotesMsg').textContent.includes('notes.md 已保存')",
                timeout=6.0,
                desc="保存 notes.md 成功",
            )
            assert "浏览器端已保存便签" in store.read_notes()

            # 4) 点击待看条目的「已处理」按钮 -> 从 UI 与 inbox.md 磁盘移除
            await cdp.eval_js(
                "(() => {"
                "  const btn = document.querySelector('#watchInboxItems .watch-resolve-btn[data-inbox-index=\"1\"]');"
                "  if (btn) btn.click();"
                "  return Boolean(btn);"
                "})()",
                await_promise=False,
            )
            await cdp.wait_for_js(
                "document.querySelectorAll('#watchInboxItems .watch-inbox-row').length === 1 && "
                "!document.getElementById('watchInboxItems').textContent.includes('待看论文')",
                timeout=8.0,
                desc="一键消解首条待看事项",
            )
            assert "待看论文" not in store.read_inbox()
            assert "保留第二条待看" in store.read_inbox()

            # 5) 点击「← 前一天」切换至 2026-12-08 查昨日留痕与事件，再点「今天」切回 2026-12-09
            await cdp.eval_js("document.getElementById('btnWatchPrevDay').click(); true;", await_promise=False)
            await cdp.wait_for_js(
                "document.getElementById('watchDateInput').value === '2026-12-08' && "
                "document.getElementById('watchLogEntries').textContent.includes('CANARY_YESTERDAY_AUDIT') && "
                "document.getElementById('watchEventsList').textContent.includes('CANARY_YESTERDAY_EVENT')",
                timeout=8.0,
                desc="切换前一天加载昨日留痕与事件",
            )
            # 并发触发后台 watch_updated SSE 同时立即点击「今天」，验证 SSE 防抖刷新绝不把页面拉回昨日
            await runtime.bus.publish(StateChanged(scope="watch", detail="race_before_today_click"))
            await cdp.eval_js("document.getElementById('btnWatchToday').click(); true;", await_promise=False)
            await cdp.wait_for_js(
                "document.getElementById('watchDateInput').value === '2026-12-09' && "
                "watchPendingDate === null && watchSelectedDate === '' && "
                "document.getElementById('watchLogEntries').textContent.includes('今日记忆留痕')",
                timeout=8.0,
                desc="点击今天切回当日留痕且不被并发 SSE 拉回昨日",
            )

            # 5b) 选中今日日期后跨午夜推进到 2026-12-10，连续两次刷新必须始终保持新当日绝不回跳昨日
            await cdp.eval_js(
                "(() => {"
                "  const inp = document.getElementById('watchDateInput');"
                "  inp.value = '2026-12-09';"
                "  inp.dispatchEvent(new Event('change', {bubbles: true}));"
                "  return true;"
                "})()",
                await_promise=False,
            )
            await cdp.wait_for_js(
                "watchSelectedDate === '' && document.getElementById('btnWatchToday').disabled === true",
                timeout=6.0,
                desc="选中当日归一化 watchSelectedDate 为空串",
            )
            now_next_day = datetime(2026, 12, 10, 0, 5, tzinfo=SHANGHAI_TZ)
            clock[0] = now_next_day
            store.append_log("- CANARY_MIDNIGHT_ROLLOVER_OK", now=now_next_day)
            await cdp.eval_js("loadWorkbenchWatch(); true;", await_promise=False)
            await cdp.wait_for_js(
                "document.getElementById('watchDateInput').value === '2026-12-10' && "
                "document.getElementById('watchLogEntries').textContent.includes('CANARY_MIDNIGHT_ROLLOVER_OK')",
                timeout=8.0,
                desc="跨午夜首次刷新进入 2026-12-10",
            )
            await cdp.eval_js("loadWorkbenchWatch(); true;", await_promise=False)
            await cdp.wait_for_js(
                "document.getElementById('watchDateInput').value === '2026-12-10' && "
                "watchSelectedDate === '' && "
                "document.getElementById('watchLogEntries').textContent.includes('CANARY_MIDNIGHT_ROLLOVER_OK')",
                timeout=8.0,
                desc="跨午夜二次刷新仍停留 2026-12-10 不回跳昨日",
            )

            # 6) 终态 XSS 与严格零错误守卫（全套正常操作与 XSS 载荷下严格 0 console.error / 0 pageerror）
            final_xss = await cdp.eval_js(
                "(() => {"
                "  const pane = document.getElementById('wb-watch');"
                "  const badHref = Array.from(pane.querySelectorAll('a')).some("
                "    a => !/^https?:\\/\\//i.test(a.getAttribute('href') || '')"
                "  );"
                "  return {"
                "    xssFired: typeof window.__watch_xss !== 'undefined',"
                "    onerrors: pane.querySelectorAll('[onerror]').length,"
                "    scripts: pane.querySelectorAll('script').length,"
                "    badHref,"
                "  };"
                "})()",
                await_promise=False,
            )
            assert final_xss == {"xssFired": False, "onerrors": 0, "scripts": 0, "badHref": False}
            assert cdp.runtime_exceptions == [], f"浏览器出现未捕获异常：{cdp.runtime_exceptions}"
            assert cdp.console_errors == [], f"浏览器出现 console.error：{cdp.console_errors}"

            # 7) 额外验证异常路径：日期切换 400 不锁死状态，SSRF 订阅源显示内联报错，全程零 JS 异常
            await cdp.eval_js("loadWorkbenchWatch({ date: 'bad-date' }); true;", await_promise=False)
            date_err_state = await cdp.wait_for_js(
                "(() => {"
                "  const msg = document.getElementById('watchActivityMsg');"
                "  if (!msg || !msg.classList.contains('err') || !msg.textContent) return null;"
                "  return {"
                "    selected: watchSelectedDate,"
                "    inputVal: document.getElementById('watchDateInput').value,"
                "    todayDisabled: document.getElementById('btnWatchToday').disabled,"
                "  };"
                "})()",
                timeout=6.0,
                desc="非法日期 400 显示内联报错且保持原状态不锁死",
            )
            assert date_err_state == {"selected": "", "inputVal": "2026-12-10", "todayDisabled": True}
            # 失败后再次刷新必须立刻恢复 200 OK 且仍停在当前正常日期
            await cdp.eval_js("loadWorkbenchWatch(); true;", await_promise=False)
            await cdp.wait_for_js(
                "document.getElementById('watchActivityMsg').classList.contains('hidden') && "
                "document.getElementById('watchDateInput').value === '2026-12-10'",
                timeout=6.0,
                desc="失败后刷新恢复正常",
            )

            await cdp.eval_js(
                "(() => {"
                "  document.getElementById('watchFeedNameInput').value = 'LocalSSRF';"
                "  document.getElementById('watchFeedUrlInput').value = 'http://127.0.0.1/feed.xml';"
                "  document.getElementById('btnAddFeed').click();"
                "  return true;"
                "})()",
                await_promise=False,
            )
            ssrf_msg = str(
                await cdp.wait_for_js(
                    "(() => {"
                    "  const el = document.getElementById('watchFeedsMsg');"
                    "  return el && el.classList.contains('err') && el.textContent ? el.textContent : '';"
                    "})()",
                    timeout=6.0,
                    desc="SSRF 订阅源显示内联报错",
                )
            )
            assert ssrf_msg != ""
            assert cdp.runtime_exceptions == [], f"异常路径出现未捕获异常：{cdp.runtime_exceptions}"
            unexpected_errors = [
                err
                for err in cdp.console_errors
                if not (
                    err.get("source") == "network"
                    and "400" in str(err.get("text") or "")
                    and (
                        "/api/watch/feeds" in str(err.get("url") or "")
                        or "/api/watch?date=bad-date" in str(err.get("url") or "")
                    )
                )
            ]
            assert unexpected_errors == [], f"异常路径出现非预期控制台错误：{unexpected_errors}"
    finally:
        await runtime.aclose(timeout=5.0)

    assert chrome_pid is not None
    deadline = time.monotonic() + 3.0
    alive = True
    while time.monotonic() < deadline:
        try:
            os.kill(chrome_pid, 0)
        except (ProcessLookupError, PermissionError):
            alive = False
            break
        await asyncio.sleep(0.05)
    assert not alive, f"无头 Chrome 进程 PID={chrome_pid} 泄漏存活"


# 构造携带 reasoning_content 思考流与文本的 OpenAI SSE 响应帧
def _sse_thinking_and_text(
    thinking: str,
    text: str,
    *,
    prompt_tokens: int = 800,
    cached_tokens: int = 400,
    completion_tokens: int = 50,
) -> bytes:
    frames = [
        {"choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": thinking}, "finish_reason": None}]},
        {"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {
            "choices": [],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "prompt_tokens_details": {"cached_tokens": cached_tokens},
            },
        },
    ]
    return ("".join(f"data: {json.dumps(f, ensure_ascii=False)}\n\n" for f in frames) + "data: [DONE]\n\n").encode(
        "utf-8"
    )


# 真实无头 Chromium 端到端验证（Issue #202）：侧栏零非网页泄漏、跨 compacted_until_id 分页与滚动保持、折叠摘要分割条、SSE 竞态不冲刷思考/文件卡片、刷新与切会话保留 send_file 卡片且 0 报错
async def test_real_headless_chromium_session_pagination_send_file_and_sse_race(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chrome_bin = _require_or_skip_chrome()
    for env_key in (
        "LLM_MODE",
        "LLM_API_KEY",
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_ALLOWED_CHAT_ID",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        monkeypatch.delenv(env_key, raising=False)

    api_key = "sk-issue202-e2e-secret"
    stream_started = asyncio.Event()
    release_stream = asyncio.Event()

    # 回环 OpenAI SSE 服务：收到“回传复习笔记”时先调 send_file，再吐出带 reasoning_content 思考流与正文回复（受门控以便验证流中并发主动消息）
    async def _mock_openai_issue202(request: Request) -> Response:
        if request.headers.get("authorization", "") != f"Bearer {api_key}":
            return JSONResponse({"error": {"message": "Unauthorized"}}, status_code=401)
        body = json.loads((await request.body()).decode("utf-8") or "{}")
        msgs = body.get("messages") or []
        last_user_idx = max(i for i, m in enumerate(msgs) if m.get("role") == "user")
        last_user = str(msgs[last_user_idx].get("content") or "")
        turn_tools = [m for m in msgs[last_user_idx + 1 :] if m.get("role") == "tool"]

        if "回传复习笔记" in last_user:
            if not turn_tools:
                stream_started.set()
                await asyncio.wait_for(release_stream.wait(), timeout=8.0)
                return Response(
                    content=_sse_tool_call(
                        "call_send_file_202",
                        "send_file",
                        {"path": "reports/review_notes.md", "caption": "本轮导出的复习笔记"},
                    ),
                    media_type="text/event-stream",
                )
            return Response(
                content=_sse_thinking_and_text(
                    "先确认文件已通过 send_file 回传，再给用户简短说明。",
                    "已把复习笔记文件卡片发给你了，刷新页面也会保留。",
                ),
                media_type="text/event-stream",
            )
        return Response(content=_sse_text_with_cache("收到。"), media_type="text/event-stream")

    openai_asgi = Starlette(routes=[Route("/v1/chat/completions", _mock_openai_issue202, methods=["POST"])])

    chrome_pid: int | None = None
    async with _run_loopback_asgi(openai_asgi, name="issue202-openai") as openai_origin:
        data_root = tmp_path / "data"
        ws_reports = data_root / "workspace" / "reports"
        ws_reports.mkdir(parents=True, exist_ok=True)
        (ws_reports / "review_notes.md").write_text("# 期中复习笔记\n- SQLite WAL\n", encoding="utf-8")
        (ws_reports / "archive_brief.txt").write_text("归档简报正文\n", encoding="utf-8")

        user_cfg_dir = data_root / "config"
        user_cfg_dir.mkdir(parents=True, exist_ok=True)
        (user_cfg_dir / "models.dsl").write_text(
            f'model issue202_llm {{\n'
            f'  api       openai-reasoning\n'
            f'  base_url  "{openai_origin}/v1"\n'
            f'  model     "issue202-e2e-model"\n'
            f'  api_key   "{api_key}"\n'
            f'  reasoning medium\n'
            f'}}\n'
            f'default issue202_llm\n',
            encoding="utf-8",
        )

        app = await build_app(
            data_root=data_root,
            config_root=REPO_ROOT / "config",
            user_config_dir=user_cfg_dir,
            project_root=REPO_ROOT,
            auto_consolidate=False,
            auto_compact=False,
        )
        auth_store = WebAuthStore(app.data_root)
        runtime = AssistantRuntime(
            app,
            start_scheduler=False,
            start_watchman=False,
            start_idle_consolidator=False,
        )
        web = WebChannel(runtime, host="127.0.0.1", port=0, auth_store=auth_store)
        runtime.register_channel(web)

        # 纯网页模式（不注册 CLI / Telegram）：预置 55 个非网页会话 + 2 个网页会话
        await app.state.append_turn("cli", "终端泄露探针", "终端回复", created_at="2026-12-10T09:00:00+08:00")
        for idx in range(55):
            await app.state.append_turn(
                f"telegram:{91000 + idx}",
                f"未注册电报会话 {idx}",
                "电报回复",
                created_at=f"2026-12-10T10:{idx:02d}:00+08:00",
            )
        await app.state.append_turn("web-second", "第二个网页会话", "第二会话回复", created_at="2026-12-09T09:00:00+08:00")

        # 在 web 会话预置 25 轮（50 条消息）：第 1 轮带归档文件卡片，前 8 轮（16 条）设置压缩游标与带 XSS 探针的摘要
        web_msg_ids: list[int] = []
        for idx in range(1, 26):
            trace_payload: dict[str, object] = {
                "model": "issue202-e2e-model",
                "llm_calls": 1,
                "prompt_tokens": 200 + idx,
                "cached_tokens": 100,
                "completion_tokens": 20,
                "total_ms": 60.0,
                "llm_ms": 60.0,
                "tool_ms": 0.0,
                "tool_calls": [],
                "files": (
                    [
                        {
                            "rel_path": "reports/archive_brief.txt",
                            "filename": "archive_brief.txt",
                            "kind": "file",
                            "media_type": "text/plain",
                            "size_bytes": 19,
                            "caption": "第 1 轮归档附件",
                        }
                    ]
                    if idx == 1
                    else []
                ),
            }
            u_id, a_id = await app.state.append_turn(
                "web",
                f"第 {idx} 轮历史提问",
                f"第 {idx} 轮历史答复",
                created_at=f"2026-12-09T11:{idx:02d}:00+08:00",
                trace=trace_payload,
            )
            web_msg_ids.extend((u_id, a_id))
        compacted_cursor = web_msg_ids[15]  # 第 16 条消息（第 8 轮 assistant）
        await app.state.save_compaction(
            "web",
            '前 8 轮讨论了事件循环与存储边界。<img src=x onerror="window.__summary_xss=1">',
            compacted_cursor,
        )

        try:
            await runtime.start()
            login_url = auth_store.build_login_url(web.base_url)

            async with _launch_headless_chrome(chrome_bin, tmp_path / "chrome-issue202-profile") as (cdp, proc):
                chrome_pid = proc.pid
                await cdp.send("Page.navigate", {"url": login_url})
                await cdp.wait_for_js(
                    "Boolean(document.getElementById('loginOverlay') && "
                    "!document.getElementById('loginOverlay').classList.contains('open') && "
                    "typeof liveEventsHasConnectedOnce !== 'undefined' && liveEventsHasConnectedOnce === true && "
                    "document.querySelectorAll('#chat .msg').length === 40 && "
                    "document.getElementById('btnLoadMoreHistory'))",
                    timeout=10.0,
                    desc="登录并加载首屏 40 条历史、摘要分割条与加载更早按钮",
                )

                # 1) 验证侧栏仅含合法网页会话，摘要为独立折叠分割条（非助手气泡）且 0 XSS
                init_state = await cdp.eval_js(
                    """(() => {
                      const sessIds = Array.from(document.querySelectorAll('#sessionList .session-row'))
                        .map(el => el.getAttribute('data-chat-id'));
                      const divider = document.querySelector('#chat details.history-summary-divider');
                      const chatChildren = Array.from(document.getElementById('chat').children);
                      const divIdx = divider ? chatChildren.indexOf(divider) : -1;
                      const prevId = divIdx > 0 ? Number(chatChildren[divIdx - 1].getAttribute('data-msg-id') || 0) : 0;
                      const nextId = divIdx >= 0 && divIdx + 1 < chatChildren.length
                        ? Number(chatChildren[divIdx + 1].getAttribute('data-msg-id') || 0) : 0;
                      const fakeBubbleSummary = Array.from(document.querySelectorAll('#chat .msg.assistant'))
                        .some(el => (el.textContent || '').includes('【前情摘要】'));
                      return {
                        sessIds,
                        hasDivider: Boolean(divider),
                        dividerIsMsg: Boolean(divider && divider.classList.contains('msg')),
                        dividerBody: divider ? (divider.textContent || '') : '',
                        prevId,
                        nextId,
                        fakeBubbleSummary,
                        summaryXss: typeof window.__summary_xss !== 'undefined',
                        loadMoreVisible: Boolean(document.getElementById('btnLoadMoreHistory')),
                      };
                    })()""",
                    await_promise=False,
                )
                assert isinstance(init_state, dict)
                assert set(init_state["sessIds"]) == {"web", "web-second"}
                assert init_state["hasDivider"] is True
                assert init_state["dividerIsMsg"] is False
                assert init_state["fakeBubbleSummary"] is False
                assert init_state["summaryXss"] is False
                assert "前 8 轮讨论了事件循环与存储边界" in str(init_state["dividerBody"])
                assert init_state["prevId"] == compacted_cursor
                assert init_state["nextId"] == web_msg_ids[16]
                assert init_state["loadMoreVisible"] is True

                # 2) 点击「加载更早消息」：穿越 compacted_until_id 预置全部 50 条、恢复第 1 轮文件卡片并保持滚动位置
                before_load = await cdp.eval_js(
                    """(() => {
                      const chat = document.getElementById('chat');
                      chat.scrollTop = 120;
                      return { prevScrollHeight: chat.scrollHeight, prevScrollTop: chat.scrollTop };
                    })()""",
                    await_promise=False,
                )
                assert isinstance(before_load, dict)
                await cdp.eval_js("document.getElementById('btnLoadMoreHistory').click(); true;", await_promise=False)
                await cdp.wait_for_js(
                    "document.querySelectorAll('#chat .msg').length === 50 && "
                    "!document.getElementById('btnLoadMoreHistory') && "
                    "document.getElementById('chat').textContent.includes('第 1 轮历史提问')",
                    timeout=8.0,
                    desc="点击加载更早消息后补齐全部 50 条并隐藏按钮",
                )
                after_load = await cdp.eval_js(
                    """(() => {
                      const chat = document.getElementById('chat');
                      const ids = Array.from(chat.querySelectorAll('.msg')).map(el => Number(el.getAttribute('data-msg-id') || 0));
                      const divider = chat.querySelector('details.history-summary-divider');
                      const kids = Array.from(chat.children);
                      const divIdx = divider ? kids.indexOf(divider) : -1;
                      return {
                        ids,
                        scrollHeight: chat.scrollHeight,
                        scrollTop: chat.scrollTop,
                        archiveCardText: chat.querySelector('.file-card') ? chat.querySelector('.file-card').textContent : '',
                        prevId: divIdx > 0 ? Number(kids[divIdx - 1].getAttribute('data-msg-id') || 0) : 0,
                        nextId: divIdx >= 0 && divIdx + 1 < kids.length ? Number(kids[divIdx + 1].getAttribute('data-msg-id') || 0) : 0,
                      };
                    })()""",
                    await_promise=False,
                )
                assert isinstance(after_load, dict)
                assert after_load["ids"] == web_msg_ids
                assert "archive_brief.txt" in str(after_load["archiveCardText"])
                assert after_load["prevId"] == compacted_cursor
                assert after_load["nextId"] == web_msg_ids[16]
                expected_delta = int(after_load["scrollHeight"]) - int(before_load["prevScrollHeight"])
                assert expected_delta > 0
                assert abs(int(after_load["scrollTop"]) - (int(before_load["prevScrollTop"]) + expected_delta)) <= 4

                # 3) 发起一轮带 thinking + send_file 的流式对话；在 busy===true 期间注入并发主动提醒，随后放行并再触发晚到的 SSE chat_updated / save_compaction 竞态
                await cdp.eval_js(
                    """(() => {
                      const el = document.getElementById('input');
                      el.value = '请帮我回传复习笔记';
                      el.dispatchEvent(new Event('input', {bubbles: true}));
                      document.getElementById('btnSend').click();
                      return true;
                    })()""",
                    await_promise=False,
                )
                await asyncio.wait_for(stream_started.wait(), timeout=8.0)
                during_busy_pro_id = await app.state.append_proactive_message(
                    "web",
                    "流中并发主动提醒：会议将于 10 分钟后开始。",
                )
                await runtime.bus.publish(
                    StateChanged(scope="messages", chat_id="web", detail="proactive:during-busy")
                )
                await asyncio.sleep(0.2)
                release_stream.set()
                await cdp.wait_for_js(
                    "document.getElementById('btnStop').classList.contains('hidden') && "
                    "document.getElementById('chat').textContent.includes('已把复习笔记文件卡片发给你了') && "
                    "document.getElementById('chat').textContent.includes('流中并发主动提醒：会议将于 10 分钟后开始。')",
                    timeout=12.0,
                    desc="带 thinking 与 send_file 的流式回合完成并自动补拉流中并发主动提醒",
                )
                # 立即模拟晚到的 chat_updated (append_turn) 与后台 save_compaction 事件
                await runtime.bus.publish(StateChanged(scope="messages", chat_id="web", detail="append_turn"))
                await runtime.bus.publish(StateChanged(scope="sessions", chat_id="web", detail="save_compaction"))
                await asyncio.sleep(0.4)

                post_race = await cdp.eval_js(
                    f"""(() => {{
                      const chat = document.getElementById('chat');
                      const thinking = chat.querySelector('details.thinking');
                      const cards = Array.from(chat.querySelectorAll('.file-card')).map(el => el.textContent || '');
                      const userTurnMatches = Array.from(chat.querySelectorAll('.msg.user'))
                        .filter(el => (el.textContent || '').includes('请帮我回传复习笔记')).length;
                      const ids = Array.from(chat.querySelectorAll('.msg'))
                        .map(el => Number(el.getAttribute('data-msg-id') || 0));
                      const proIdx = ids.indexOf({during_busy_pro_id});
                      const isSortedAsc = ids.every((val, idx) => idx === 0 || val > ids[idx - 1]);
                      return {{
                        hasThinking: Boolean(thinking),
                        thinkingText: thinking ? (thinking.textContent || '') : '',
                        cards,
                        userTurnMatches,
                        proVisibleAndOrdered: proIdx >= 0 && isSortedAsc,
                        stillHasFirstHistorical: (chat.textContent || '').includes('第 1 轮历史提问'),
                      }};
                    }})()""",
                    await_promise=False,
                )
                assert isinstance(post_race, dict)
                assert post_race["hasThinking"] is True
                assert "先确认文件已通过 send_file 回传" in str(post_race["thinkingText"])
                assert any("review_notes.md" in str(c) for c in post_race["cards"])
                assert post_race["userTurnMatches"] == 1
                assert post_race["proVisibleAndOrdered"] is True
                assert post_race["stillHasFirstHistorical"] is True

                # 4) 验证真正新到达的主动消息依然实时增量呈现，且不冲刷已有 thinking DOM
                await app.state.append_proactive_message("web", "主动推送：请核对复习笔记。")
                await runtime.bus.publish(
                    StateChanged(scope="messages", chat_id="web", detail="proactive:issue202")
                )
                await cdp.wait_for_js(
                    "document.getElementById('chat').textContent.includes('主动推送：请核对复习笔记。')",
                    timeout=8.0,
                    desc="新主动消息实时到达并渲染",
                )
                assert await cdp.eval_js("Boolean(document.querySelector('#chat details.thinking'))", await_promise=False) is True

                # 5) 整页刷新 + 切换会话再切回：send_file 下载卡片、工具轨迹与摘要分割条完整保留
                await cdp.reload_and_wait(ignore_cache=True)
                await cdp.wait_for_js(
                    "Boolean(document.getElementById('chat') && "
                    "document.getElementById('chat').textContent.includes('已把复习笔记文件卡片发给你了') && "
                    "document.querySelectorAll('#chat .file-card').length >= 1 && "
                    "document.querySelectorAll('#chat details.tools').length >= 1)",
                    timeout=10.0,
                    desc="刷新页面后完整还原 send_file 卡片与工具轨迹",
                )
                reloaded_card = await cdp.eval_js(
                    """(() => {
                      const card = Array.from(document.querySelectorAll('#chat .file-card'))
                        .find(el => (el.textContent || '').includes('review_notes.md'));
                      const link = card ? card.querySelector('a.file-card-dl') : null;
                      return {
                        found: Boolean(card),
                        href: link ? link.getAttribute('href') : '',
                        text: card ? (card.textContent || '') : '',
                      };
                    })()""",
                    await_promise=False,
                )
                assert isinstance(reloaded_card, dict)
                assert reloaded_card["found"] is True
                assert reloaded_card["href"] == "/api/workspace/file?path=reports%2Freview_notes.md"
                assert "本轮导出的复习笔记" in str(reloaded_card["text"])

                # 切换至 web-second 再切回 web，卡片依旧还原
                await cdp.eval_js(
                    "document.querySelector('#sessionList .session-row[data-chat-id=\"web-second\"]').click(); true;",
                    await_promise=False,
                )
                await cdp.wait_for_js(
                    "document.getElementById('chat').textContent.includes('第二会话回复')",
                    timeout=8.0,
                    desc="切换至 web-second",
                )
                await cdp.eval_js(
                    "document.querySelector('#sessionList .session-row[data-chat-id=\"web\"]').click(); true;",
                    await_promise=False,
                )
                await cdp.wait_for_js(
                    "Array.from(document.querySelectorAll('#chat .file-card')).some(el => (el.textContent || '').includes('review_notes.md'))",
                    timeout=8.0,
                    desc="切回 web 会话后仍保留 send_file 卡片",
                )

                assert cdp.runtime_exceptions == [], f"浏览器出现未捕获异常：{cdp.runtime_exceptions}"
                assert cdp.console_errors == [], f"浏览器出现 console.error：{cdp.console_errors}"
        finally:
            await runtime.aclose(timeout=5.0)

    assert chrome_pid is not None
    deadline = time.monotonic() + 3.0
    alive = True
    while time.monotonic() < deadline:
        try:
            os.kill(chrome_pid, 0)
        except (ProcessLookupError, PermissionError):
            alive = False
            break
        await asyncio.sleep(0.05)
    assert not alive, f"无头 Chrome 进程 PID={chrome_pid} 泄漏存活"


# 真实无头 Chromium E2E：模型胶囊快捷热切、失败不破坏已提交态、留空 Key 无损更新与值班参数实时热重载（含亮/暗主题可视化校验）
async def test_real_headless_chromium_model_quick_switch_and_watchman_hot_reload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from personal_assistant.ai import ModelClient
    from personal_assistant.assistant.channels.telegram_config import (
        TelegramStoredConfig,
        save_telegram_config,
    )
    from personal_assistant.assistant.watchman import WatchmanPolicy

    chrome_bin = _require_or_skip_chrome()
    for env_key in (
        "LLM_MODE",
        "LLM_API_KEY",
        "MISSING_E2E_MODEL_KEY",
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_ALLOWED_CHAT_ID",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        monkeypatch.delenv(env_key, raising=False)

    # 模拟回环 Telegram Bot API（供网页端保存值班配置时完成快速 getMe 探测）
    async def _mock_tg_api(request: Request) -> Response:
        if request.url.path.endswith("/getMe"):
            return JSONResponse({"ok": True, "result": {"id": 203, "username": "e2e_watch_bot"}})
        return JSONResponse({"ok": True, "result": []})

    tg_asgi = Starlette(routes=[Route("/{path:path}", _mock_tg_api, methods=["POST"])])

    chrome_pid: int | None = None
    async with _run_loopback_asgi(tg_asgi, name="issue203-tg") as tg_api_base:
        data_root = tmp_path / "data"
        user_cfg_dir = data_root / "config"
        user_cfg_dir.mkdir(parents=True, exist_ok=True)
        (user_cfg_dir / "models.dsl").write_text(
            "default deepseek\n"
            "consolidator deepseek\n"
            "watch qwen\n\n"
            "model deepseek {\n"
            "  base_url https://api.deepseek.com/v1\n"
            "  model deepseek-chat\n"
            "  api_key sk-e2e-ds-secret\n"
            "}\n\n"
            "model qwen {\n"
            "  base_url https://dashscope.aliyuncs.com/compatible-mode/v1\n"
            "  model qwen-plus\n"
            "  api_key sk-e2e-qwen-secret\n"
            "}\n\n"
            "model broken_env {\n"
            "  base_url https://api.openai.com/v1\n"
            "  model gpt-4o-mini\n"
            "  key_env MISSING_E2E_MODEL_KEY\n"
            "}\n",
            encoding="utf-8",
        )
        save_telegram_config(
            user_cfg_dir / "telegram.json",
            TelegramStoredConfig(
                bot_token="123456:E2E-WATCH-BOT-SECRET",
                allowed_chat_id="667788",
                api_base=tg_api_base,
                enabled=True,
                watch_interval=0.0,
                watch_max_wakes=5,
                daily_review_time="21:30",
                enable_watch_probes=False,
            ),
        )

        app = await build_app(
            data_root=data_root,
            config_root=REPO_ROOT / "config",
            user_config_dir=user_cfg_dir,
            project_root=REPO_ROOT,
            auto_consolidate=False,
            auto_compact=False,
        )
        auth_store = WebAuthStore(app.data_root)
        runtime = AssistantRuntime(
            app,
            watch_interval=0.0,
            watch_policy=WatchmanPolicy(max_wakes_per_day=5, daily_review_time="21:30"),
            enable_watch_probes=False,
            start_scheduler=False,
            start_watchman=False,
            start_idle_consolidator=False,
        )
        web = WebChannel(
            runtime,
            host="127.0.0.1",
            port=0,
            auth_store=auth_store,
            proactive_enabled=True,
        )
        runtime.register_channel(web)

        try:
            await runtime.start()
            login_url = auth_store.build_login_url(web.base_url)

            async with _launch_headless_chrome(chrome_bin, tmp_path / "chrome-issue203-profile") as (cdp, proc):
                chrome_pid = proc.pid
                await cdp.send("Page.navigate", {"url": login_url})
                await cdp.wait_for_js(
                    "Boolean(document.getElementById('loginOverlay') && "
                    "!document.getElementById('loginOverlay').classList.contains('open') && "
                    "typeof liveEventsHasConnectedOnce !== 'undefined' && liveEventsHasConnectedOnce === true && "
                    "document.getElementById('modelPillLabel') && "
                    "document.getElementById('modelPillLabel').textContent.trim() === 'deepseek-chat')",
                    timeout=10.0,
                    desc="登录完成且模型胶囊显示默认模型 deepseek-chat",
                )

                # 1) 点击模型胶囊展开快捷切换菜单 -> 校验全部已配置模型、激活态、角色徽标与底部配置入口
                await cdp.eval_js("document.getElementById('btnModelQuick').click(); true;", await_promise=False)
                await cdp.wait_for_js(
                    "Boolean(document.getElementById('modelQuickPopover') && "
                    "!document.getElementById('modelQuickPopover').classList.contains('hidden') && "
                    "document.querySelectorAll('#modelQuickList .model-quick-item').length === 3)",
                    timeout=8.0,
                    desc="模型胶囊快捷切换菜单展开并列出 3 个已配置模型",
                )
                menu_state = await cdp.eval_js(
                    """(() => {
                      const items = Array.from(document.querySelectorAll('#modelQuickList .model-quick-item'));
                      return {
                        aliases: items.map(el => el.getAttribute('data-model-alias')),
                        activeAliases: items.filter(el => el.classList.contains('active')).map(el => el.getAttribute('data-model-alias')),
                        texts: items.map(el => el.textContent || ''),
                        hasConfigBtn: Boolean(document.getElementById('btnModelQuickConfig')),
                        bodyText: document.body.innerText || '',
                      };
                    })()""",
                    await_promise=False,
                )
                assert isinstance(menu_state, dict)
                assert menu_state["aliases"] == ["deepseek", "qwen", "broken_env"]
                assert menu_state["activeAliases"] == ["deepseek"]
                assert any("沉淀" in str(t) for t in menu_state["texts"])
                assert any("值班" in str(t) for t in menu_state["texts"])
                assert menu_state["hasConfigBtn"] is True
                for secret in ("sk-e2e-ds-secret", "sk-e2e-qwen-secret", "E2E-WATCH-BOT-SECRET"):
                    assert secret not in str(menu_state["bodyText"])

                # 2) 按 ESC 关闭菜单，再次展开后点击外部区域也能关闭菜单
                await cdp.eval_js(
                    "document.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true})); true;",
                    await_promise=False,
                )
                await cdp.wait_for_js(
                    "document.getElementById('modelQuickPopover').classList.contains('hidden')",
                    timeout=5.0,
                    desc="按 Escape 关闭模型快捷切换菜单",
                )
                await cdp.eval_js("document.getElementById('btnModelQuick').click(); true;", await_promise=False)
                await cdp.wait_for_js(
                    "!document.getElementById('modelQuickPopover').classList.contains('hidden')",
                    timeout=5.0,
                    desc="重新打开模型快捷切换菜单",
                )
                await cdp.eval_js("document.getElementById('convHeading').click(); true;", await_promise=False)
                await cdp.wait_for_js(
                    "document.getElementById('modelQuickPopover').classList.contains('hidden')",
                    timeout=5.0,
                    desc="点击外部区域关闭模型快捷切换菜单",
                )

                # 3) 切换至缺密钥模型 broken_env（400）-> 展示报错、菜单保持打开且前端已提交态 deepseek-chat 绝不被破坏
                await cdp.eval_js("document.getElementById('btnModelQuick').click(); true;", await_promise=False)
                await cdp.wait_for_js(
                    "document.querySelectorAll('#modelQuickList .model-quick-item').length === 3",
                    timeout=5.0,
                    desc="菜单加载完成",
                )
                await cdp.eval_js(
                    "document.querySelector('#modelQuickList .model-quick-item[data-model-alias=\"broken_env\"]').click(); true;",
                    await_promise=False,
                )
                await cdp.wait_for_js(
                    "document.getElementById('modelQuickMsg').classList.contains('err') && "
                    "document.getElementById('modelQuickMsg').textContent.includes('API Key')",
                    timeout=8.0,
                    desc="切换到缺密钥模型时在菜单内显示错误提示",
                )
                assert await cdp.eval_js(
                    "document.getElementById('modelPillLabel').textContent.trim()",
                    await_promise=False,
                ) == "deepseek-chat"
                assert isinstance(app.llm, ModelClient) and app.llm.profile.name == "deepseek"

                # 4) 一键点击 qwen 热切换 -> HTTP 200 后更新胶囊文案、关闭菜单、后端模型与磁盘默认同步生效且保留全部槽位
                await cdp.eval_js(
                    "document.querySelector('#modelQuickList .model-quick-item[data-model-alias=\"qwen\"]').click(); true;",
                    await_promise=False,
                )
                await cdp.wait_for_js(
                    "document.getElementById('modelQuickPopover').classList.contains('hidden') && "
                    "document.getElementById('modelPillLabel').textContent.trim() === 'qwen-plus'",
                    timeout=8.0,
                    desc="点击 qwen 后完成无刷新热切换并更新胶囊文案",
                )
                assert isinstance(app.llm, ModelClient) and app.llm.profile.name == "qwen"

                # 5) 通过菜单底部入口进入「配置模型」弹窗：选 deepseek、留空 Key 仅改模型名为 deepseek-chat-v3 -> 无损保留其余模型与角色
                await cdp.eval_js("document.getElementById('btnModelQuick').click(); true;", await_promise=False)
                await cdp.wait_for_js(
                    "!document.getElementById('modelQuickPopover').classList.contains('hidden')",
                    timeout=5.0,
                    desc="展开模型胶囊菜单点击底部配置入口",
                )
                await cdp.eval_js("document.getElementById('btnModelQuickConfig').click(); true;", await_promise=False)
                await cdp.wait_for_js(
                    "document.getElementById('modal').classList.contains('open') && Boolean(document.getElementById('modelSetupForm'))",
                    timeout=8.0,
                    desc="打开模型配置弹窗",
                )
                await cdp.eval_js(
                    """(() => {
                      const sel = document.getElementById('presetSelect');
                      sel.value = 'deepseek';
                      sel.dispatchEvent(new Event('change', {bubbles: true}));
                      document.getElementById('apiKeyInput').value = '';
                      document.getElementById('modelNameInput').value = 'deepseek-chat-v3';
                      document.getElementById('btnModelSave').click();
                      return true;
                    })()""",
                    await_promise=False,
                )
                await cdp.wait_for_js(
                    "document.getElementById('setupMsg').classList.contains('ok') && "
                    "document.getElementById('modelPillLabel').textContent.trim() === 'deepseek-chat-v3'",
                    timeout=8.0,
                    desc="留空 Key 保存 deepseek-chat-v3 并立即热生效",
                )
                cfg_after_setup = app.tools_config.load_models_config(user_cfg_dir)
                assert cfg_after_setup is not None
                assert cfg_after_setup.default == "deepseek"
                assert cfg_after_setup.roles == {"consolidator": "deepseek", "watch": "qwen"}
                assert set(cfg_after_setup.models.keys()) == {"deepseek", "qwen", "broken_env"}

                # 6) 打开右侧值班工作台确认初始为已关闭，再在设置弹窗中修改值班参数保存 -> 免刷新实时热启动并更新面板
                await cdp.eval_js("document.getElementById('btnCloseModal').click(); true;", await_promise=False)
                await cdp.eval_js("document.getElementById('btnWorkbenchWatch').click(); true;", await_promise=False)
                await cdp.wait_for_js(
                    "Boolean(document.getElementById('watchRuntimeStatusPill')) && "
                    "document.getElementById('watchRuntimeStatusPill').textContent.includes('巡检已关闭')",
                    timeout=8.0,
                    desc="右侧值班工作台呈现初始巡检已关闭状态",
                )

                await cdp.eval_js("document.getElementById('btnTgStatus').click(); true;", await_promise=False)
                await cdp.wait_for_js(
                    "Boolean(document.getElementById('telegramSetupForm')) && Boolean(document.getElementById('tgWatchMaxWakesInput'))",
                    timeout=8.0,
                    desc="打开 Telegram 主动值班设置表单",
                )
                await cdp.eval_js(
                    """(() => {
                      document.getElementById('tgWatchIntervalInput').value = '45';
                      document.getElementById('tgDailyReviewInput').value = '22:20';
                      document.getElementById('tgWatchMaxWakesInput').value = '8';
                      document.getElementById('tgEnableProbesInput').checked = true;
                      document.getElementById('btnTgSave').click();
                      return true;
                    })()""",
                    await_promise=False,
                )
                await cdp.wait_for_js(
                    "document.getElementById('tgMsg').classList.contains('ok') && "
                    "document.getElementById('watchRuntimeStatusPill') && "
                    "document.getElementById('watchRuntimeStatusPill').textContent.includes('巡检运行中 · 每 45s')",
                    timeout=10.0,
                    desc="非 10 倍数巡检间隔（45s）不受 step 拦阻并即时热生效",
                )
                await cdp.eval_js(
                    """(() => {
                      document.getElementById('tgWatchIntervalInput').value = '120';
                      document.getElementById('btnTgSave').click();
                      return true;
                    })()""",
                    await_promise=False,
                )
                await cdp.wait_for_js(
                    "document.getElementById('tgMsg').classList.contains('ok') && "
                    "document.getElementById('watchRuntimeStatusPill') && "
                    "document.getElementById('watchRuntimeStatusPill').textContent.includes('巡检运行中 · 每 120s') && "
                    "document.getElementById('watchReviewPolicyPill') && "
                    "document.getElementById('watchReviewPolicyPill').textContent.includes('复盘 22:20 · 上限 8/日') && "
                    "document.getElementById('watchProbesPolicyPill') && "
                    "document.getElementById('watchProbesPolicyPill').textContent.includes('脚本探针 已开启')",
                    timeout=10.0,
                    desc="保存值班配置后免刷新热生效并同步更新右侧工作台状态条",
                )
                assert runtime.watchman_service is not None and runtime.watchman_service.is_running is True
                assert runtime.watchman_service.poll_interval == 120.0
                assert runtime.watchman_service.enable_probes is True
                assert runtime.watchman_engine.policy.daily_review_time == "22:20"
                assert runtime.watchman_engine.policy.max_wakes_per_day == 8
                active_wm_tasks = [
                    t for t in asyncio.all_tasks() if t.get_name() == "my-helper-watchman-service" and not t.done()
                ]
                assert len(active_wm_tasks) == 1

                # 关闭弹窗并展开模型胶囊菜单：先在 390px 窄屏视口核验不越界，再切回桌面端拍摄亮/暗主题截图
                await cdp.eval_js("document.getElementById('btnCloseModal').click(); true;", await_promise=False)
                await cdp.eval_js("document.getElementById('btnModelQuick').click(); true;", await_promise=False)
                await cdp.wait_for_js(
                    "!document.getElementById('modelQuickPopover').classList.contains('hidden') && "
                    "document.querySelectorAll('#modelQuickList .model-quick-item').length === 3",
                    timeout=8.0,
                    desc="展开模型胶囊菜单以供视觉检查",
                )
                await cdp.send(
                    "Emulation.setDeviceMetricsOverride",
                    {"width": 390, "height": 844, "deviceScaleFactor": 1, "mobile": True},
                )
                mobile_rect = await cdp.eval_js(
                    "(() => { const r = document.getElementById('modelQuickPopover').getBoundingClientRect(); "
                    "return { left: r.left, right: r.right, vw: window.innerWidth }; })()",
                    await_promise=False,
                )
                assert isinstance(mobile_rect, dict)
                assert float(mobile_rect["left"]) >= 0.0 and float(mobile_rect["right"]) <= float(mobile_rect["vw"])
                await cdp.send("Emulation.clearDeviceMetricsOverride")
                shot_dir_raw = os.getenv("MY_HELPER_SCREENSHOT_DIR", "").strip()
                if shot_dir_raw:
                    shot_dir = Path(shot_dir_raw)
                    shot_dir.mkdir(parents=True, exist_ok=True)
                    await cdp.eval_js(
                        "const ts = document.getElementById('toastStack'); if (ts) ts.textContent = ''; true;",
                        await_promise=False,
                    )
                    for theme_id, fname, expected_bg in (
                        ("paper-light", "issue203-model-quick-watchman-light.png", "rgb(250, 247, 242)"),
                        ("paper-dark", "issue203-model-quick-watchman-dark.png", "rgb(22, 20, 18)"),
                    ):
                        await cdp.eval_js(
                            f"applyTheme({theme_id!r}, {{persist: false}}); true;",
                            await_promise=False,
                        )
                        await cdp.wait_for_js(
                            f"document.documentElement.getAttribute('data-theme') === {theme_id!r} && "
                            f"getComputedStyle(document.body).backgroundColor === {expected_bg!r} && "
                            "document.getAnimations().every(a => a.playState !== 'running')",
                            timeout=5.0,
                            desc=f"切换主题至 {theme_id} 且背景过渡动画收敛",
                        )
                        shot = await cdp.send("Page.captureScreenshot", {"format": "png"})
                        png_b64 = str(shot.get("data") or "")
                        assert png_b64
                        (shot_dir / fname).write_bytes(base64.b64decode(png_b64))

                # 7) 整页刷新后验证切换后的模型与值班策略运行态持续保持一致，0 控制台报错与 0 页面异常
                await cdp.reload_and_wait(ignore_cache=True)
                await cdp.wait_for_js(
                    "Boolean(document.getElementById('modelPillLabel') && "
                    "document.getElementById('modelPillLabel').textContent.trim() === 'deepseek-chat-v3' && "
                    "document.getElementById('watchRuntimeStatusPill') && "
                    "document.getElementById('watchRuntimeStatusPill').textContent.includes('巡检运行中 · 每 120s'))",
                    timeout=10.0,
                    desc="整页刷新后模型与热重载值班运行态保持一致",
                )
                assert cdp.runtime_exceptions == [], f"浏览器出现未捕获异常：{cdp.runtime_exceptions}"
                unexpected_console_errors = [
                    entry
                    for entry in cdp.console_errors
                    if not (
                        entry.get("source") == "network"
                        and "/api/models/switch" in str(entry.get("url") or "")
                        and "400" in str(entry.get("text") or "")
                    )
                ]
                assert unexpected_console_errors == [], f"浏览器出现非预期 console.error：{unexpected_console_errors}"
        finally:
            await runtime.aclose(timeout=5.0)

    assert [t for t in asyncio.all_tasks() if t.get_name() == "my-helper-watchman-service" and not t.done()] == []
    assert chrome_pid is not None
    deadline = time.monotonic() + 3.0
    alive = True
    while time.monotonic() < deadline:
        try:
            os.kill(chrome_pid, 0)
        except (ProcessLookupError, PermissionError):
            alive = False
            break
        await asyncio.sleep(0.05)
    assert not alive, f"无头 Chrome 进程 PID={chrome_pid} 泄漏存活"


# 真实无头 Chromium 验证现代复古档案风、rAF 流式合批、长会话虚拟化翻页、零遮挡布局、纯网页值班保存与个人藏书票全链路
@pytest.mark.asyncio
async def test_real_headless_chromium_archive_ui_smoothness_and_zero_overlap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from personal_assistant.assistant.watchman import WatchmanPolicy

    chrome_bin = _require_or_skip_chrome()
    for env_key in (
        "LLM_MODE",
        "LLM_API_KEY",
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_ALLOWED_CHAT_ID",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        monkeypatch.delenv(env_key, raising=False)

    api_key = "sk-archive-ui-e2e-secret"
    scroll_hold_gate = asyncio.Event()
    scroll_stream_entered = asyncio.Event()

    # 构造高频 65 段流式 SSE + send_file 工具 + 受控长流式（验证 rAF 合批与上滚不劫持）
    async def _mock_openai_archive(request: Request) -> Response:
        if request.headers.get("authorization", "") != f"Bearer {api_key}":
            return JSONResponse({"error": {"message": "Unauthorized"}}, status_code=401)
        body = json.loads((await request.body()).decode("utf-8") or "{}")
        msgs = body.get("messages") or []
        last_user_idx = max(i for i, m in enumerate(msgs) if m.get("role") == "user")
        last_user = str(msgs[last_user_idx].get("content") or "")
        turn_tools = [m for m in msgs[last_user_idx + 1 :] if m.get("role") == "tool"]

        if "高频流式与文件验证" in last_user:
            if not turn_tools:
                return Response(
                    content=_sse_tool_call(
                        "call_archive_send_file",
                        "send_file",
                        {"path": "reports/atelier_summary.md", "caption": "档案实验汇总报告"},
                    ),
                    media_type="text/event-stream",
                )

            # 连续高密度推送思考流 + 65 段正文分片，验证前端 rAF 单帧合批与内容零丢失
            async def _rapid_stream() -> AsyncIterator[bytes]:
                t_chunk = {
                    "id": "chatcmpl-archive-t",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"reasoning_content": "先核验附件已成功发送，再按条汇总。"}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(t_chunk, ensure_ascii=False)}\n\n".encode("utf-8")
                for idx in range(1, 66):
                    chunk = {
                        "id": f"chatcmpl-archive-{idx}",
                        "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": {"content": f"[片段{idx:02d}]"}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8")
                    if idx % 10 == 0:
                        await asyncio.sleep(0.002)
                done_chunk = {
                    "id": "chatcmpl-archive-done",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(done_chunk, ensure_ascii=False)}\n\n".encode("utf-8")
                yield b"data: [DONE]\n\n"

            return StreamingResponse(_rapid_stream(), media_type="text/event-stream")

        if "纯正文无思考流验证" in last_user:
            # 模拟常规非推理模型（零 reasoning_content）高频推送 70 段 text_delta，验证 rAF 合批不被穿透
            async def _rapid_plain_stream() -> AsyncIterator[bytes]:
                for idx in range(1, 71):
                    chunk = {
                        "id": f"chatcmpl-plain-{idx}",
                        "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": {"content": f"[纯正文{idx:02d}]"}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8")
                    if idx % 14 == 0:
                        await asyncio.sleep(0.002)
                done_chunk = {
                    "id": "chatcmpl-plain-done",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(done_chunk, ensure_ascii=False)}\n\n".encode("utf-8")
                yield b"data: [DONE]\n\n"

            return StreamingResponse(_rapid_plain_stream(), media_type="text/event-stream")

        if "上滚不劫持验证" in last_user:
            # 持续推送多段长文，等待浏览器主动上滚后再继续输出尾部，确认绝不强拉滚动条
            async def _long_hold_stream() -> AsyncIterator[bytes]:
                first = {
                    "id": "chatcmpl-scroll-0",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"content": "开始长文流式输出：\n\n"}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(first, ensure_ascii=False)}\n\n".encode("utf-8")
                scroll_stream_entered.set()
                await asyncio.wait_for(scroll_hold_gate.wait(), timeout=8.0)
                for idx in range(1, 16):
                    chunk = {
                        "id": f"chatcmpl-scroll-{idx}",
                        "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": {"content": f"- 追写段落 {idx}：保持当前阅读位置不被劫持。\n"}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8")
                    await asyncio.sleep(0.005)
                done_chunk = {
                    "id": "chatcmpl-scroll-done",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(done_chunk, ensure_ascii=False)}\n\n".encode("utf-8")
                yield b"data: [DONE]\n\n"

            return StreamingResponse(_long_hold_stream(), media_type="text/event-stream")

        return Response(content=_sse_text("收到。"), media_type="text/event-stream")

    openai_asgi = Starlette(routes=[Route("/v1/chat/completions", _mock_openai_archive, methods=["POST"])])

    chrome_pid: int | None = None
    async with _run_loopback_asgi(openai_asgi, name="archive-ui-openai") as openai_origin:
        data_root = tmp_path / "data"
        ws_reports = data_root / "workspace" / "reports"
        ws_reports.mkdir(parents=True, exist_ok=True)
        (ws_reports / "atelier_summary.md").write_text("# 档案实验汇总\n- 全部指标已归档\n", encoding="utf-8")

        user_cfg_dir = data_root / "config"
        user_cfg_dir.mkdir(parents=True, exist_ok=True)
        (user_cfg_dir / "models.dsl").write_text(
            f'model archive_main {{\n'
            f'  api       openai-reasoning\n'
            f'  base_url  "{openai_origin}/v1"\n'
            f'  model     "archive-e2e-v1"\n'
            f'  api_key   "{api_key}"\n'
            f'  reasoning medium\n'
            f'}}\n\n'
            f'model archive_alt {{\n'
            f'  api       openai\n'
            f'  base_url  "{openai_origin}/v1"\n'
            f'  model     "archive-e2e-v2"\n'
            f'  api_key   "{api_key}"\n'
            f'}}\n'
            f'default archive_main\n',
            encoding="utf-8",
        )

        app = await build_app(
            data_root=data_root,
            config_root=REPO_ROOT / "config",
            user_config_dir=user_cfg_dir,
            project_root=REPO_ROOT,
            auto_consolidate=False,
            auto_compact=False,
        )
        # 预置结构化记忆与值班数据（故意不配任何 Telegram Token，测试纯网页值班保存与正常/错误日志分类）
        app.memory.memory_file.parent.mkdir(parents=True, exist_ok=True)
        app.memory.memory_file.write_text(
            "# 记忆索引 (MEMORY.md)\n\n## 硬性规则\n- 保持中文回复\n- 严禁覆盖用户草稿\n\n## 偏好\n- 偏爱现代复古档案风\n",
            encoding="utf-8",
        )
        store = app.watch_store
        store.ensure_workspace()
        store.add_feed(
            "超长订阅源名称测试",
            "https://example.com/very/long/path/to/archive/atelier/feed/items/index.xml?token=demo&format=atom",
        )
        now_today = store.now()
        store.append_log(
            "\n".join(
                [
                    "- [09:10] 延迟 380 ms · 0 项异常，无报错",
                    "- [09:20] 0 异常但超时错误：rss 源响应超时",
                ]
            ),
            now=now_today,
        )

        auth_store = WebAuthStore(app.data_root)
        runtime = AssistantRuntime(
            app,
            watch_interval=0.0,
            watch_policy=WatchmanPolicy(max_wakes_per_day=5, daily_review_time="21:30"),
            enable_watch_probes=False,
            start_scheduler=False,
            start_watchman=False,
            start_idle_consolidator=False,
        )
        web = WebChannel(
            runtime,
            host="127.0.0.1",
            port=0,
            auth_store=auth_store,
            proactive_enabled=True,
        )
        runtime.register_channel(web)

        # 预置 34 轮（68 条）历史消息与压缩线，同时覆盖长会话 >50 条虚拟化翻页保滚动与上滚不劫持
        compacted_msg_id = 0
        for idx in range(1, 35):
            _u_id, a_id = await app.state.append_turn(
                "web",
                f"卷宗历史问题 #{idx}",
                f"卷宗历史回复 #{idx}：\n" + ("这是一段用于撑开垂直滚动高度的典藏正文内容。" * 6),
                created_at=f"2026-12-10T08:{idx:02d}:00+08:00",
            )
            if idx == 10:
                compacted_msg_id = a_id
        await app.state.save_compaction("web", "前 10 轮卷宗摘要：用于验证穿越压缩线加载更早消息不跳动。", compacted_msg_id)

        await runtime.start(install_signals=False)
        try:
            origin = f"http://127.0.0.1:{web.bound_port}"
            login_url = auth_store.build_login_url(origin, ttl_seconds=120)
            async with _launch_headless_chrome(chrome_bin, tmp_path / "chrome_profile") as (cdp, proc):
                chrome_pid = proc.pid
                await cdp.send("Network.enable")
                await cdp.send(
                    "Emulation.setDeviceMetricsOverride",
                    {"width": 1440, "height": 900, "deviceScaleFactor": 1, "mobile": False},
                )
                await cdp.send("Page.navigate", {"url": login_url})
                await cdp.wait_for_js(
                    "Boolean(document.getElementById('loginOverlay')) && "
                    "!document.getElementById('loginOverlay').classList.contains('open') && "
                    "document.querySelectorAll('#chat .msg').length >= 40 && "
                    "Boolean(document.getElementById('btnLoadMoreHistory'))",
                    timeout=12.0,
                    desc="登录并渲染预置长历史会话与分页按钮",
                )

                # 0) 长会话 >50 条穿越压缩线翻页保滚动与虚拟化零塌缩验证
                before_page = await cdp.eval_js(
                    "(() => {"
                    "  const c = document.getElementById('chat');"
                    "  c.scrollTop = 0;"
                    "  const anchor = c.querySelector('.msg[data-msg-id]');"
                    "  return { id: anchor ? anchor.getAttribute('data-msg-id') : '', top: anchor ? anchor.getBoundingClientRect().top : -1 };"
                    "})()",
                    await_promise=False,
                )
                assert isinstance(before_page, dict) and before_page["id"]
                await cdp.eval_js("document.getElementById('btnLoadMoreHistory').click(); true;", await_promise=False)
                after_page = await cdp.wait_for_js(
                    f"(() => {{"
                    f"  const msgs = Array.from(document.querySelectorAll('#chat .msg'));"
                    f"  const virts = Array.from(document.querySelectorAll('#chat .msg.msg-virtualized'));"
                    f"  const anchor = document.querySelector('#chat .msg[data-msg-id=\"{before_page['id']}\"]');"
                    f"  const divider = document.querySelector('#chat details.history-summary-divider');"
                    f"  if (msgs.length < 68 || virts.length === 0 || !anchor || !divider) return null;"
                    f"  const minVirtH = Math.min(...virts.map(el => el.getBoundingClientRect().height));"
                    f"  return {{ total: msgs.length, virtCount: virts.length, minVirtH, afterTop: anchor.getBoundingClientRect().top }};"
                    f"}})()",
                    timeout=10.0,
                    desc="加载更早历史突破 50 条触发虚拟化并穿越压缩线",
                )
                assert isinstance(after_page, dict)
                assert int(after_page["virtCount"]) > 0
                assert float(after_page["minVirtH"]) >= 40.0, f"虚拟化旧消息被 Flex 压扁：{after_page}"
                assert abs(float(after_page["afterTop"]) - float(before_page["top"])) <= 4.0, (
                    f"长会话翻页锚点跳动超限：before={before_page} after={after_page}"
                )
                await cdp.eval_js(
                    "(() => { const c = document.getElementById('chat'); c.scrollTop = c.scrollHeight; "
                    "c.dispatchEvent(new Event('scroll')); return true; })()",
                    await_promise=False,
                )

                # 1) 默认阅读字体必须为清晰无衬线 sans，且 6 套现代复古档案主题可无报错切换
                default_reading = await cdp.eval_js(
                    "document.documentElement.getAttribute('data-reading')",
                    await_promise=False,
                )
                assert default_reading == "sans"
                for theme_id in ("paper-light", "paper-dark", "ochre-light", "ochre-dark", "moss-light", "moss-dark"):
                    await cdp.eval_js(f"applyTheme({theme_id!r}, {{persist: false}}); true;", await_promise=False)
                    cur_theme = await cdp.eval_js("document.documentElement.getAttribute('data-theme')", await_promise=False)
                    assert cur_theme == theme_id
                await cdp.eval_js("applyTheme('paper-light', {persist: false}); true;", await_promise=False)

                # 2) 高频 65 段 SSE 流式 + send_file：验证 rAF 单帧合批、完整内容、线性 SVG 附件卡、无杂牌 Emoji
                await cdp.eval_js(
                    "(() => { const inp = document.getElementById('input'); inp.value = '高频流式与文件验证'; "
                    "document.getElementById('btnSend').click(); return true; })()",
                    await_promise=False,
                )
                stream_res = await cdp.wait_for_js(
                    "(() => {"
                    "  const rows = document.querySelectorAll('#chat .msg.assistant');"
                    "  const last = rows[rows.length - 1];"
                    "  if (!last) return null;"
                    "  const txt = last.textContent || '';"
                    "  const doneBtn = !document.getElementById('btnSend').disabled;"
                    "  if (!doneBtn || !txt.includes('[片段65]') || !last.querySelector('.file-card')) return null;"
                    "  const card = last.querySelector('.file-card');"
                    "  const iconEl = card.querySelector('.file-card-icon');"
                    "  return {"
                    "    stats: window.__streamRenderStats || null,"
                    "    hasFirst: txt.includes('[片段01]'),"
                    "    hasLast: txt.includes('[片段65]'),"
                    "    hasSvgIcon: Boolean(iconEl && iconEl.querySelector('svg')),"
                    "    iconText: iconEl ? iconEl.textContent.trim() : '',"
                    "    hasTrashEmoji: txt.includes('💭') || txt.includes('🔧')"
                    "  };"
                    "})()",
                    timeout=15.0,
                    desc="高频 65 段流式回复与线性 SVG 文件卡片落定",
                )
                assert isinstance(stream_res, dict)
                assert stream_res["hasFirst"] is True and stream_res["hasLast"] is True
                assert stream_res["hasSvgIcon"] is True
                assert stream_res["iconText"] == ""
                assert stream_res["hasTrashEmoji"] is False
                stats = stream_res["stats"]
                assert isinstance(stats, dict)
                assert int(stats["chunks"]) >= 65
                assert int(stats["renders"]) < int(stats["chunks"]), f"rAF 合批未生效：{stats}"

                # 2b) 常规非推理模型（无 thinking_delta）高频 70 段纯正文流：验证 rAF 合批同样严格生效（renders < chunks * 0.5）
                await cdp.eval_js(
                    "(() => {"
                    "  window.__streamRenderStats = { chunks: 0, renders: 0 };"
                    "  const inp = document.getElementById('input');"
                    "  inp.value = '纯正文无思考流验证';"
                    "  document.getElementById('btnSend').click();"
                    "  return true;"
                    "})()",
                    await_promise=False,
                )
                plain_res = await cdp.wait_for_js(
                    "(() => {"
                    "  const rows = document.querySelectorAll('#chat .msg.assistant');"
                    "  const last = rows[rows.length - 1];"
                    "  if (!last) return null;"
                    "  const txt = last.textContent || '';"
                    "  const doneBtn = !document.getElementById('btnSend').disabled;"
                    "  if (!doneBtn || !txt.includes('[纯正文70]')) return null;"
                    "  return { stats: window.__streamRenderStats || null, hasFirst: txt.includes('[纯正文01]'), hasLast: txt.includes('[纯正文70]') };"
                    "})()",
                    timeout=15.0,
                    desc="无思考流 70 段纯正文流式输出完成",
                )
                assert isinstance(plain_res, dict)
                assert plain_res["hasFirst"] is True and plain_res["hasLast"] is True
                plain_stats = plain_res["stats"]
                assert isinstance(plain_stats, dict)
                assert int(plain_stats["chunks"]) >= 70
                assert int(plain_stats["renders"]) < int(plain_stats["chunks"]) * 0.5, (
                    f"非思考模型下 rAF 合批被穿透：{plain_stats}"
                )

                # 3) 流式期间手动上滚绝不劫持滚动位置，且平滑浮现「回到底部」胶囊
                await cdp.eval_js(
                    "(() => { const inp = document.getElementById('input'); inp.value = '上滚不劫持验证'; "
                    "document.getElementById('btnSend').click(); return true; })()",
                    await_promise=False,
                )
                await asyncio.wait_for(scroll_stream_entered.wait(), timeout=8.0)
                await cdp.eval_js(
                    "(() => { const c = document.getElementById('chat'); c.scrollTop = 12; "
                    "c.dispatchEvent(new Event('scroll')); return c.scrollTop; })()",
                    await_promise=False,
                )
                scroll_hold_gate.set()
                scroll_check = await cdp.wait_for_js(
                    "(() => {"
                    "  const c = document.getElementById('chat');"
                    "  const btn = document.getElementById('btnScrollBottom');"
                    "  const doneBtn = !document.getElementById('btnSend').disabled;"
                    "  if (!doneBtn || !c.textContent.includes('追写段落 15')) return null;"
                    "  return { scrollTop: c.scrollTop, scrollHeight: c.scrollHeight, btnHidden: btn.classList.contains('hidden') };"
                    "})()",
                    timeout=15.0,
                    desc="流式追写完毕且保持上滚阅读位",
                )
                assert isinstance(scroll_check, dict)
                assert float(scroll_check["scrollTop"]) < 120.0, f"流式输出劫持了上滚位置：{scroll_check}"
                assert scroll_check["btnHidden"] is False
                await cdp.eval_js("document.getElementById('btnScrollBottom').click(); true;", await_promise=False)

                # 4) 1440×900 桌面几何零遮挡：主题浮层不越出左栏、模型浮层不压输入舱、Toast 不压顶栏与正文、底部渐隐存在
                await cdp.eval_js("document.getElementById('btnOpenThemePopover').click(); true;", await_promise=False)
                theme_geom = await cdp.eval_js(
                    "(() => {"
                    "  const pop = document.getElementById('themePopover').getBoundingClientRect();"
                    "  const rail = document.getElementById('leftRail').getBoundingClientRect();"
                    "  return { popRight: pop.right, railRight: rail.right, popLeft: pop.left };"
                    "})()",
                    await_promise=False,
                )
                assert isinstance(theme_geom, dict)
                assert float(theme_geom["popLeft"]) >= 0.0
                assert float(theme_geom["popRight"]) <= float(theme_geom["railRight"]) + 1.0, f"主题浮层越界遮挡中栏：{theme_geom}"

                await cdp.eval_js("document.getElementById('btnModelQuick').click(); true;", await_promise=False)
                await cdp.wait_for_js(
                    "!document.getElementById('modelQuickPopover').classList.contains('hidden')",
                    timeout=5.0,
                    desc="展开模型热切浮层",
                )
                model_geom = await cdp.eval_js(
                    "(() => {"
                    "  const pop = document.getElementById('modelQuickPopover').getBoundingClientRect();"
                    "  const box = document.getElementById('composerBox').getBoundingClientRect();"
                    "  const fadeH = parseFloat(getComputedStyle(document.querySelector('.composer-dock'), '::before').height || '0');"
                    "  return { popBottom: pop.bottom, boxTop: box.top, fadeH };"
                    "})()",
                    await_promise=False,
                )
                assert isinstance(model_geom, dict)
                assert float(model_geom["popBottom"]) <= float(model_geom["boxTop"]) - 4.0, f"模型菜单压住输入舱：{model_geom}"
                assert float(model_geom["fadeH"]) >= 16.0, f"底部渐隐层缺失：{model_geom}"
                await cdp.eval_js("document.getElementById('btnModelQuick').click(); true;", await_promise=False)

                # Toast 安全槽零遮挡顶栏与聊天正文
                toast_geom = await cdp.eval_js(
                    "(() => {"
                    "  showLiveToast('安全槽测试通知', '验证零遮挡顶栏与正文', { ttlMs: 0 });"
                    "  const t = document.getElementById('toastStack').getBoundingClientRect();"
                    "  const bar = document.querySelector('.top-bar').getBoundingClientRect();"
                    "  const chat = document.getElementById('chat').getBoundingClientRect();"
                    "  return { toastTop: t.top, toastBottom: t.bottom, barBottom: bar.bottom, chatTop: chat.top };"
                    "})()",
                    await_promise=False,
                )
                assert isinstance(toast_geom, dict)
                assert float(toast_geom["toastTop"]) >= float(toast_geom["barBottom"]) - 1.0, f"Toast 遮挡顶栏：{toast_geom}"
                assert float(toast_geom["toastBottom"]) <= float(toast_geom["chatTop"]) + 1.0, f"Toast 遮挡正文：{toast_geom}"
                await cdp.eval_js("document.getElementById('toastStack').textContent = ''; true;", await_promise=False)

                # 5) 右侧工作台三 Tab 零裁字 + 滑动指示底托平移 + 值班日志颜色 + RSS 省略 + 记忆结构化卡片
                await cdp.eval_js("document.getElementById('btnWorkbenchWatch').click(); true;", await_promise=False)
                wb_watch = await cdp.wait_for_js(
                    "(() => {"
                    "  const tabs = Array.from(document.querySelectorAll('.wb-tabs .wb-tab-btn'));"
                    "  const logs = Array.from(document.querySelectorAll('#watchLogEntries .watch-log-item'));"
                    "  const rssUrl = document.querySelector('#watchFeedsList .watch-feed-url');"
                    "  if (tabs.length !== 3 || logs.length < 2 || !rssUrl) return null;"
                    "  const ind0 = document.getElementById('wbTabIndicator').getBoundingClientRect().left;"
                    "  return {"
                    "    tabsOverflow: tabs.map(t => ({ text: t.textContent.trim(), sw: t.scrollWidth, cw: t.clientWidth })),"
                    "    logKinds: logs.map(l => ({ cls: l.className, text: l.textContent.trim() })),"
                    "    rssStyle: { ws: getComputedStyle(rssUrl).whiteSpace, to: getComputedStyle(rssUrl).textOverflow, title: rssUrl.getAttribute('title') || '' },"
                    "    ind0"
                    "  };"
                    "})()",
                    timeout=10.0,
                    desc="右侧值班工作台渲染三 Tab、日志分类与 RSS URL 省略",
                )
                assert isinstance(wb_watch, dict)
                for tab_info in wb_watch["tabsOverflow"]:
                    assert float(tab_info["sw"]) <= float(tab_info["cw"]) + 1.0, f"工作台 Tab 裁字：{tab_info}"
                log_kinds = wb_watch["logKinds"]
                normal_entry = next(item for item in log_kinds if "0 项异常" in item["text"])
                error_entry = next(item for item in log_kinds if "超时错误" in item["text"])
                assert "kind-error" not in normal_entry["cls"], f"正常巡检被误红：{normal_entry}"
                assert "kind-error" in error_entry["cls"], f"真实混合异常未标红：{error_entry}"
                assert wb_watch["rssStyle"]["ws"] == "nowrap"
                assert wb_watch["rssStyle"]["to"] == "ellipsis"
                assert "index.xml" in wb_watch["rssStyle"]["title"]

                await cdp.eval_js("document.querySelector('.wb-tabs .wb-tab-btn[data-wb-tab=\"memory\"]').click(); true;", await_promise=False)
                wb_mem = await cdp.wait_for_js(
                    "(() => {"
                    "  const cards = document.querySelectorAll('#wb-memory .mem-card-head').length;"
                    "  const kvs = document.querySelectorAll('#wb-memory .runtime-kv').length;"
                    "  const animsDone = document.getAnimations().every(a => a.playState !== 'running');"
                    "  if (cards < 1 || kvs < 1 || !animsDone) return null;"
                    "  return { cards, kvs, ind1: document.getElementById('wbTabIndicator').getBoundingClientRect().left };"
                    "})()",
                    timeout=8.0,
                    desc="切换记忆 Tab 渲染结构化卡片且滑动底托移动",
                )
                assert isinstance(wb_mem, dict)
                await cdp.eval_js("document.querySelector('.wb-tabs .wb-tab-btn[data-wb-tab=\"usage\"]').click(); true;", await_promise=False)
                wb_usage = await cdp.wait_for_js(
                    "(() => {"
                    "  const t = document.getElementById('wbTabIndicator').style.transform || '';"
                    "  const animsDone = document.getAnimations().every(a => a.playState !== 'running');"
                    "  const table = document.querySelector('#wb-usage .usage-table');"
                    "  const card = document.querySelector('#wb-usage .usage-table-card');"
                    "  if (!t.includes('200%') || !animsDone || !table || !card) return null;"
                    "  const ths = Array.from(table.querySelectorAll('th')).map(th => ({ text: th.textContent.trim(), sw: th.scrollWidth, cw: th.clientWidth }));"
                    "  return {"
                    "    ind2: document.getElementById('wbTabIndicator').getBoundingClientRect().left,"
                    "    tableSw: table.scrollWidth,"
                    "    cardCw: card.clientWidth,"
                    "    ths"
                    "  };"
                    "})()",
                    timeout=8.0,
                    desc="切换用量 Tab 滑动底托移动且模型分布表 4 列零腰斩",
                )
                assert isinstance(wb_usage, dict)
                assert float(wb_watch["ind0"]) < float(wb_mem["ind1"]) < float(wb_usage["ind2"])
                assert float(wb_usage["tableSw"]) <= float(wb_usage["cardCw"]) + 1.0, f"用量表格横向溢出：{wb_usage}"
                assert len(wb_usage["ths"]) == 4
                for th_info in wb_usage["ths"]:
                    assert float(th_info["sw"]) <= float(th_info["cw"]) + 1.0, f"用量表头裁字：{th_info}"

                # 6) 纯网页用户（无 Telegram Token）通过设置弹窗修改值班参数并热重载生效
                await cdp.eval_js("document.getElementById('btnTgStatus').click(); true;", await_promise=False)
                await cdp.wait_for_js("Boolean(document.getElementById('telegramSetupForm'))", timeout=8.0, desc="打开设置表单")
                await cdp.eval_js(
                    "(() => {"
                    "  document.getElementById('tgEnabledInput').checked = false;"
                    "  document.getElementById('tgWatchIntervalInput').value = '45';"
                    "  document.getElementById('tgDailyReviewInput').value = '22:15';"
                    "  document.getElementById('tgWatchMaxWakesInput').value = '7';"
                    "  document.getElementById('tgEnableProbesInput').checked = true;"
                    "  document.getElementById('btnTgSave').click();"
                    "  return true;"
                    "})()",
                    await_promise=False,
                )
                await cdp.wait_for_js(
                    "document.getElementById('tgMsg') && document.getElementById('tgMsg').classList.contains('ok')",
                    timeout=10.0,
                    desc="纯网页无 Token 保存值班参数成功",
                )
                assert runtime.watchman_service is not None and runtime.watchman_service.is_running is True
                assert runtime.watchman_service.poll_interval == 45.0
                assert runtime.watchman_service.enable_probes is True
                assert runtime.watchman_engine.policy.daily_review_time == "22:15"
                assert runtime.watchman_engine.policy.max_wakes_per_day == 7
                saved_tg_json = json.loads((user_cfg_dir / "telegram.json").read_text(encoding="utf-8"))
                assert saved_tg_json["bot_token"] == "" and saved_tg_json["allowed_chat_id"] == ""
                await cdp.eval_js("document.getElementById('btnCloseModal').click(); true;", await_promise=False)

                # 7) 个人藏书票：切预设、本地合法 PNG 上传持久化、非法 SVG/超大文件拦截、一键恢复默认
                await cdp.eval_js("document.getElementById('btnOpenExLibris').click(); true;", await_promise=False)
                await cdp.wait_for_js(
                    "document.getElementById('exLibrisModal').classList.contains('open')",
                    timeout=5.0,
                    desc="打开个人藏书票弹窗",
                )
                await cdp.eval_js(
                    "document.querySelector('#sealGrid .seal-option[data-seal-preset=\"hourglass\"]').click(); true;",
                    await_promise=False,
                )
                saved_preset = await cdp.eval_js("localStorage.getItem('my_helper_exlibris_preset')", await_promise=False)
                assert saved_preset == "hourglass"
                await cdp.eval_js("document.getElementById('btnOpenExLibris').click(); true;", await_promise=False)
                await cdp.wait_for_js(
                    "document.getElementById('exLibrisModal').classList.contains('open')",
                    timeout=5.0,
                    desc="重新打开藏书票弹窗以验证文件上传校验",
                )

                # 测试非法 SVG 拦截与超大文件拦截
                svg_rejected = await cdp.eval_js(
                    "(() => {"
                    "  const inp = document.getElementById('exLibrisFileInput');"
                    "  const dt = new DataTransfer();"
                    "  dt.items.add(new File(['<svg><script>alert(1)</script></svg>'], 'xss.svg', { type: 'image/svg+xml' }));"
                    "  inp.files = dt.files;"
                    "  inp.dispatchEvent(new Event('change'));"
                    "  const msg = document.getElementById('exLibrisMsg');"
                    "  return { isErr: msg.classList.contains('err'), text: msg.textContent.trim() };"
                    "})()",
                    await_promise=False,
                )
                assert isinstance(svg_rejected, dict) and svg_rejected["isErr"] is True

                big_rejected = await cdp.eval_js(
                    "(() => {"
                    "  const inp = document.getElementById('exLibrisFileInput');"
                    "  const dt = new DataTransfer();"
                    "  dt.items.add(new File([new Uint8Array(600 * 1024)], 'huge.png', { type: 'image/png' }));"
                    "  inp.files = dt.files;"
                    "  inp.dispatchEvent(new Event('change'));"
                    "  const msg = document.getElementById('exLibrisMsg');"
                    "  return { isErr: msg.classList.contains('err'), text: msg.textContent.trim() };"
                    "})()",
                    await_promise=False,
                )
                assert isinstance(big_rejected, dict) and big_rejected["isErr"] is True

                # 伪装 .png 损坏文件必须被离屏解码校验拦截，绝不落盘破图或关闭弹窗
                await cdp.eval_js(
                    "(() => {"
                    "  const inp = document.getElementById('exLibrisFileInput');"
                    "  const dt = new DataTransfer();"
                    "  dt.items.add(new File(['NOT_A_REAL_PNG_BINARY_GARBAGE'], 'fake_corrupt.png', { type: 'image/png' }));"
                    "  inp.files = dt.files;"
                    "  inp.dispatchEvent(new Event('change'));"
                    "  return true;"
                    "})()",
                    await_promise=False,
                )
                corrupt_rejected = await cdp.wait_for_js(
                    "(() => {"
                    "  const msg = document.getElementById('exLibrisMsg');"
                    "  if (!msg || !msg.classList.contains('err') || !msg.textContent.includes('损坏')) return null;"
                    "  return {"
                    "    modalOpen: document.getElementById('exLibrisModal').classList.contains('open'),"
                    "    stored: localStorage.getItem('my_helper_exlibris_image') || ''"
                    "  };"
                    "})()",
                    timeout=5.0,
                    desc="伪装损坏 PNG 被离屏 Image 解码校验拦截",
                )
                assert isinstance(corrupt_rejected, dict)
                assert corrupt_rejected["modalOpen"] is True
                assert corrupt_rejected["stored"] == ""

                # 合法 1x1 PNG 上传并持久化（校验 naturalWidth > 0），随后一键恢复默认
                png_1x1_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
                await cdp.eval_js(
                    f"(() => {{"
                    f"  const raw = atob({png_1x1_b64!r});"
                    f"  const bytes = new Uint8Array(raw.length);"
                    f"  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);"
                    f"  const inp = document.getElementById('exLibrisFileInput');"
                    f"  const dt = new DataTransfer();"
                    f"  dt.items.add(new File([bytes], 'avatar.png', {{ type: 'image/png' }}));"
                    f"  inp.files = dt.files;"
                    f"  inp.dispatchEvent(new Event('change'));"
                    f"  return true;"
                    f"}})()",
                    await_promise=False,
                )
                await cdp.wait_for_js(
                    "(() => {"
                    "  const img = document.querySelector('#sidebarExLibrisPreview img');"
                    "  return Boolean(img && img.complete && img.naturalWidth === 1 && img.naturalHeight === 1 && "
                    "    (localStorage.getItem('my_helper_exlibris_image') || '').includes('data:image/png'));"
                    "})()",
                    timeout=5.0,
                    desc="合法 PNG 自定义藏书票真解码生效并写入 localStorage",
                )
                await cdp.eval_js("document.getElementById('btnOpenExLibris').click(); true;", await_promise=False)
                await cdp.eval_js("document.getElementById('btnResetExLibris').click(); true;", await_promise=False)
                await cdp.wait_for_js(
                    "Boolean(document.querySelector('#sidebarExLibrisPreview svg')) && "
                    "!document.querySelector('#sidebarExLibrisPreview img')",
                    timeout=5.0,
                    desc="一键恢复默认星盘藏书票",
                )
                await cdp.eval_js("document.getElementById('btnCloseExLibrisModal').click(); true;", await_promise=False)

                # 8) 390×844 移动端窄屏零横向溢出 + 展开左抽屉时遮罩层级必须高于 Toast 且低于抽屉
                await cdp.eval_js("document.getElementById('btnCloseWorkbench').click(); true;", await_promise=False)
                await cdp.send(
                    "Emulation.setDeviceMetricsOverride",
                    {"width": 390, "height": 844, "deviceScaleFactor": 1, "mobile": True},
                )
                mobile_state = await cdp.eval_js(
                    "(() => {"
                    "  showLiveToast('移动端层级检查', '遮罩应盖住本通知', { ttlMs: 0 });"
                    "  document.getElementById('btnExpandLeft').click();"
                    "  const zMask = parseInt(getComputedStyle(document.getElementById('mobileMask')).zIndex || '0', 10);"
                    "  const zToast = parseInt(getComputedStyle(document.getElementById('toastStack')).zIndex || '0', 10);"
                    "  const zRail = parseInt(getComputedStyle(document.getElementById('leftRail')).zIndex || '0', 10);"
                    "  const res = { sw: document.documentElement.scrollWidth, iw: window.innerWidth, zMask, zToast, zRail };"
                    "  document.getElementById('mobileMask').click();"
                    "  document.getElementById('toastStack').textContent = '';"
                    "  return res;"
                    "})()",
                    await_promise=False,
                )
                assert isinstance(mobile_state, dict)
                assert int(mobile_state["sw"]) <= int(mobile_state["iw"]), f"移动端存在横向溢出：{mobile_state}"
                assert int(mobile_state["zToast"]) < int(mobile_state["zMask"]) < int(mobile_state["zRail"]), (
                    f"移动端抽屉遮罩 z-index 层级错误：{mobile_state}"
                )
                await cdp.send("Emulation.clearDeviceMetricsOverride")

                # 9) 零外链请求、零未捕获异常、零非预期 console.error
                bad_urls = [
                    u for u in cdp.network_requests
                    if not (
                        u.startswith(origin)
                        or u.startswith("data:")
                        or u.startswith("blob:")
                        or u.startswith("about:")
                    )
                ]
                assert bad_urls == [], f"检测到非预期外部网络请求：{bad_urls}"
                assert cdp.runtime_exceptions == [], f"浏览器出现未捕获异常：{cdp.runtime_exceptions}"
                assert cdp.console_errors == [], f"浏览器出现 console.error：{cdp.console_errors}"
        finally:
            await runtime.aclose(timeout=5.0)

    assert chrome_pid is not None
    deadline = time.monotonic() + 3.0
    alive = True
    while time.monotonic() < deadline:
        try:
            os.kill(chrome_pid, 0)
        except (ProcessLookupError, PermissionError):
            alive = False
            break
        await asyncio.sleep(0.05)
    assert not alive, f"无头 Chrome 进程 PID={chrome_pid} 泄漏存活"
