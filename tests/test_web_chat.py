"""全异步 Starlette+Uvicorn WebChannel 与 scripts/web_chat.py 单元测试（TDD）。"""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import shutil
import signal
import socket
import stat
import subprocess
import sys
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from pathlib import Path
from urllib.parse import quote

import httpx
import pytest
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from personal_assistant.agent.tools import Tool, ToolUpdateCallback
from personal_assistant.ai import (
    AssistantMessage,
    AssistantMessageEvent,
    Context,
    ModelInvoker,
    StreamDone,
    StreamOptions,
    TextDelta,
    TokenUsage,
    ToolCall,
    UserMessage,
)
from personal_assistant.assistant.app import AssistantApp
from personal_assistant.assistant.attachments import MAX_ATTACHMENT_BYTES
from personal_assistant.assistant.channels import (
    ChannelAdapter,
    ChannelCapabilities,
    ChannelRegistry,
)
from personal_assistant.assistant.channels.telegram_config import (
    TelegramStoredConfig,
    save_telegram_config,
)
from personal_assistant.assistant.channels.web import (
    TelegramProbeProtocol,
    WebChannel,
    _EmbeddedUvicornServer,
    _bind_listen_socket,
    is_local_owner_chat_id,
)
from personal_assistant.assistant.channels.web_security import (
    _allowed_hosts_and_origins,
    _is_loopback_host,
    _parse_bind_host,
    _resolve_public_port,
    _warn_if_non_loopback,
)
from personal_assistant.assistant.events import (
    BackgroundTaskCompleted,
    BaseEvent,
    ChannelState,
    ChannelStatusChanged,
    EventBus,
    OutboundMessage,
    StateChanged,
    TurnAbortRequested,
)
from personal_assistant.assistant.runtime import AssistantRuntime
from personal_assistant.assistant.web_auth import SESSION_COOKIE_NAME, WebAuthStore


# 用于异步网页接口集成测试的脚本化假模型（实现纯异步 ModelInvoker）
class WebTestLLM:
    # 保存预设回复队列并初始化 last_usage
    def __init__(self, responses: Sequence[tuple[AssistantMessage, TokenUsage | None]] = ()) -> None:
        self._responses = list(responses)
        self.last_usage: TokenUsage | None = None

    # 异步流式弹出下一条预设回复并更新 last_usage
    async def stream(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AsyncIterator[AssistantMessageEvent]:
        del context, options
        reply, usage = self._responses.pop(0)
        self.last_usage = usage
        if reply.text:
            yield TextDelta(content_index=0, text=reply.text, partial=reply)
        reason = "toolUse" if reply.tool_calls else "stop"
        yield StreamDone(reason=reason, message=reply, usage=usage)

    # 异步弹出下一条预设回复并更新 last_usage
    async def complete(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AssistantMessage:
        del context, options
        reply, usage = self._responses.pop(0)
        self.last_usage = usage
        return reply

    # 异步空关闭钩子
    async def aclose(self) -> None:
        return None


# 最小非本地不透明通道桩（如飞书 feishu:*），用于验证 /api/sessions 与 /api/events 动态前景零硬编码
class _MockOpaqueFeishuChannel:
    channel_id: str = "feishu"
    chat_prefixes: tuple[str, ...] = ("feishu:",)
    mirrors_proactive_to_peers: bool = False
    receives_proactive_mirror: bool = False

    # 初始化飞书模拟通道能力与授权会话集合
    def __init__(self, allowed_chat_id: str = "feishu:1001") -> None:
        self._allowed = allowed_chat_id
        self.capabilities = ChannelCapabilities(
            chat_prefixes=self.chat_prefixes,
            mirrors_proactive_to_peers=False,
            receives_proactive_mirror=False,
            default_chat_id=allowed_chat_id,
        )
        self._state: ChannelState = "stopped"

    # 仅拥有白名单飞书会话
    def owns(self, chat_id: str) -> bool:
        return chat_id == self._allowed

    # 返回通道就绪态
    def is_ready(self) -> bool:
        return self._state == "running"

    # 返回通道脱敏状态快照
    def status_snapshot(self) -> Mapping[str, object]:
        return {"state": self._state}

    # 启动通道
    async def start(self, bus: EventBus, registry: ChannelRegistry) -> None:
        del bus, registry
        self._state = "running"

    # 空投递钩子
    async def deliver(self, event: OutboundMessage) -> None:
        del event

    # 停止通道
    async def stop(self) -> None:
        self._state = "stopped"


# 在同一事件循环启动轻量纯异步回环 Mock HTTP 服务（零线程，供模型/Telegram 探测与延迟测试复用）
@contextlib.asynccontextmanager
async def _run_loopback_asgi_server(app: Starlette) -> AsyncIterator[str]:
    sock = _bind_listen_socket("127.0.0.1", 0)
    port = int(sock.getsockname()[1])
    cfg = uvicorn.Config(
        app=app,
        host="127.0.0.1",
        port=port,
        lifespan="off",
        log_config=None,
        access_log=False,
        timeout_graceful_shutdown=1.0,
    )
    server = _EmbeddedUvicornServer(cfg)
    task = asyncio.create_task(server.serve(sockets=[sock]), name=f"mock-asgi:{port}")
    await server.started_event.wait()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        try:
            await asyncio.wait_for(task, timeout=2.0)
        except TimeoutError:
            server.force_exit = True
            task.cancel()
            with contextlib.suppress(BaseException):
                await task
        with contextlib.suppress(OSError):
            sock.close()


# 构建挂载 WebChannel 的纯异步测试运行时（支持 serve_http=False 纯 ASGI 或 True 真 Uvicorn 回环）
@contextlib.asynccontextmanager
async def _open_web_runtime(
    tmp_path: Path,
    *,
    llm: ModelInvoker | None = None,
    host: str = "127.0.0.1",
    port: int = 0,
    auth_token: str | None = None,
    auth_store: WebAuthStore | None = None,
    public_port: int | None = None,
    proactive_enabled: bool = False,
    serve_http: bool = False,
    use_repo_config: bool = False,
    config_path: Path | None = None,
    user_config_dir: Path | None = None,
    sse_heartbeat_seconds: float = 15.0,
    telegram_probe: TelegramProbeProtocol | None = None,
    extra_channels: Sequence[ChannelAdapter] = (),
) -> AsyncIterator[tuple[AssistantRuntime, WebChannel]]:
    repo_root = Path(__file__).resolve().parent.parent
    cfg_path = (repo_root / "config" / "tools.json") if use_repo_config else config_path
    app = await AssistantApp.create(
        data_root=tmp_path / "data",
        config_path=cfg_path,
        user_config_dir=user_config_dir,
        project_root=repo_root,
        llm=llm,
        auto_consolidate=False,
        auto_compact=False,
    )
    runtime = AssistantRuntime(app, start_scheduler=False, start_watchman=False)
    web = WebChannel(
        runtime,
        host=host,
        port=port,
        auth_token=auth_token,
        auth_store=auth_store,
        public_port=public_port,
        proactive_enabled=proactive_enabled,
        telegram_probe=telegram_probe,
        sse_heartbeat_seconds=sse_heartbeat_seconds,
        serve_http=serve_http,
    )
    runtime.register_channel(web)
    for ch in extra_channels:
        runtime.register_channel(ch)
    await runtime.start()
    try:
        yield runtime, web
    finally:
        await runtime.aclose(timeout=3.0)


# 直接对 ASGI 应用发送可控底层原始头（支持重复同名 Host/Origin/Content-Type/Content-Length 或完全省略 Host）
async def _asgi_raw_call(
    asgi_app: object,
    method: str,
    path: str,
    *,
    headers: Sequence[tuple[str, str]] = (),
    body: bytes = b"",
    query_string: str = "",
    server: tuple[str, int] = ("127.0.0.1", 8765),
) -> tuple[int, list[tuple[str, str]], bytes]:
    raw_headers = [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in headers]
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": query_string.encode("ascii"),
        "headers": raw_headers,
        "client": ("127.0.0.1", 55555),
        "server": server,
        "root_path": "",
    }
    sent_body = False
    status_code = 500
    resp_headers: list[tuple[str, str]] = []
    resp_chunks: list[bytes] = []

    # 提供单次完整请求体并在读毕后挂起等待结束
    async def receive() -> dict[str, object]:
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body, "more_body": False}
        await asyncio.sleep(0)
        return {"type": "http.disconnect"}

    # 收集响应状态码、头列表与全部分块字节
    async def send(message: dict[str, object]) -> None:
        nonlocal status_code, resp_headers
        if message["type"] == "http.response.start":
            raw_st = message["status"]
            assert isinstance(raw_st, int)
            status_code = raw_st
            raw_hdrs = message.get("headers")
            if isinstance(raw_hdrs, list):
                resp_headers = [
                    (k.decode("latin-1"), v.decode("latin-1"))
                    for k, v in raw_hdrs
                ]
        elif message["type"] == "http.response.body":
            chunk = message.get("body")
            if isinstance(chunk, (bytes, bytearray)):
                resp_chunks.append(bytes(chunk))

    assert callable(asgi_app)
    await asgi_app(scope, receive, send)
    return status_code, resp_headers, b"".join(resp_chunks)


# 测试 WebChannel 协议契约、首页 HTML、/api/health、/api/status、事件驱动 /api/chat、/api/history、/api/memory 与 Pipe B 非本地会话拒收
async def test_web_chat_server_end_to_end(tmp_path: Path) -> None:
    llm = WebTestLLM(
        [
            (
                AssistantMessage(
                    blocks=(ToolCall(id="call_time", name="get_current_time", arguments="{}"),),
                    stop_reason="toolUse",
                ),
                TokenUsage(prompt_tokens=1000, cached_tokens=0, completion_tokens=20),
            ),
            (
                AssistantMessage.from_text("已通过工具查到当前时间。", stop_reason="stop"),
                TokenUsage(prompt_tokens=1100, cached_tokens=896, completion_tokens=25),
            ),
        ]
    )
    async with _open_web_runtime(tmp_path, llm=llm, use_repo_config=True) as (_rt, web):
        assert isinstance(web, ChannelAdapter)
        assert web.channel_id == "web"
        assert web.is_opaque is False
        assert web.receives_proactive_mirror is False
        assert web.mirrors_proactive_to_peers is True
        assert web.is_ready() is True
        assert is_local_owner_chat_id("web") is True
        assert is_local_owner_chat_id("default") is True
        assert is_local_owner_chat_id("web-123") is True
        assert is_local_owner_chat_id("web-") is False
        assert is_local_owner_chat_id("telegram:1") is False
        assert is_local_owner_chat_id(" web ") is False

        transport = httpx.ASGITransport(app=web.asgi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            # 1. 首页 HTML 与免认证 /api/health
            r_idx = await client.get("/")
            assert r_idx.status_code == 200
            assert "<!DOCTYPE html>" in r_idx.text
            assert "/api/chat" in r_idx.text

            r_health = await client.get("/api/health")
            assert r_health.status_code == 200 and r_health.json() == {"status": "ok"}

            # 2. 状态接口返回工具列表与配置状态
            r_status = await client.get("/api/status")
            assert r_status.status_code == 200
            info = r_status.json()
            assert info["status"] == "ok"
            assert "run_command" in info["tools"]

            # 3. 经 EventBus + SessionMailbox 发起对话并验证回复、工具轨迹与缓存命中
            r_chat = await client.post("/api/chat", json={"message": "现在几点了？", "chat_id": "web-1"})
            assert r_chat.status_code == 200
            chat_res = r_chat.json()
            assert chat_res["reply"] == "已通过工具查到当前时间。"
            assert chat_res["tool_calls"][0]["tool"] == "get_current_time"
            assert chat_res["cache"]["cached_tokens"] == 896

            # 4. 历史接口还原持久化对话
            r_hist = await client.get("/api/history", params={"chat_id": "web-1"})
            assert r_hist.status_code == 200
            assert [m["content"] for m in r_hist.json()["messages"]] == [
                "现在几点了？",
                "已通过工具查到当前时间。",
            ]

            # 5. 记忆概览与刷新接口正常工作
            r_mem = await client.get("/api/memory")
            assert r_mem.status_code == 200
            assert "MEMORY.md" in r_mem.json()["overview"]

            r_ref = await client.post("/api/refresh", json={"chat_id": "web-1"})
            assert r_ref.status_code == 200 and r_ref.json()["ok"] is True

            # 6. 非本地会话 ID（如 telegram:999 / foreign）均被 Pipe B 与归属守卫拒绝（403）
            for bad_cid in ("telegram:99999", "feishu:1", "foreign-chat"):
                assert (await client.post("/api/chat", json={"message": "hi", "chat_id": bad_cid})).status_code == 403
                assert (await client.post("/api/chat/stream", json={"message": "hi", "chat_id": bad_cid})).status_code == 403
                assert (await client.get("/api/history", params={"chat_id": bad_cid})).status_code == 403
                assert (await client.post("/api/chat/stop", json={"chat_id": bad_cid})).status_code == 403

            # 7. 空消息返回 400，未知路由返回 404
            assert (await client.post("/api/chat", json={"message": "   ", "chat_id": "web-1"})).status_code == 400
            assert (await client.get("/api/not-found")).status_code == 404


# 测试网页端零代码模型向导接口（/api/models 与 /api/models/setup）：自动生成配置、热切换、广播 models 事件且不回显密钥
async def test_web_chat_model_setup_api_auto_generates_and_hot_reloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LLM_MODE", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    (cfg_dir / "tools.json").write_text(
        json.dumps(
            {
                "enabled_tools": ["list_files"],
                "plugins": ["plugins"],
                "files": {"read_roots": ["data/memory"], "write_root": "data/workspace"},
                "commands": [],
            }
        ),
        encoding="utf-8",
    )
    seen_model_events: list[StateChanged] = []
    async with _open_web_runtime(tmp_path, config_path=cfg_dir / "tools.json") as (runtime, web):
        runtime.bus.subscribe(StateChanged, lambda ev: seen_model_events.append(ev) if isinstance(ev, StateChanged) and ev.scope == "models" else None)
        transport = httpx.ASGITransport(app=web.asgi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            r_models = await client.get("/api/models")
            assert r_models.status_code == 200
            preset_ids = [p["id"] for p in r_models.json()["presets"]]
            assert "deepseek" in preset_ids and "ollama" in preset_ids

            r_setup = await client.post(
                "/api/models/setup",
                json={"preset": "deepseek", "api_key": "sk-web-secret-888"},
            )
            assert r_setup.status_code == 200
            res = r_setup.json()
            assert res["ok"] is True
            assert res["status"]["llm_configured"] is True
            assert "sk-web-secret-888" not in r_setup.text
            assert (cfg_dir / "models.dsl").is_file()
            assert (cfg_dir / "models.json").is_file()
            assert len(seen_model_events) == 1


# 测试 Content-Type 非 application/json 拦截：POST 简单请求返回 415 且不篡改 models.dsl
async def test_web_chat_rejects_non_json_content_type_with_415(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LLM_MODE", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    (cfg_dir / "tools.json").write_text(
        json.dumps(
            {
                "enabled_tools": ["list_files"],
                "plugins": ["plugins"],
                "files": {"read_roots": ["data/memory"], "write_root": "data/workspace"},
                "commands": [],
            }
        ),
        encoding="utf-8",
    )
    llm = WebTestLLM([(AssistantMessage.from_text("不应触发", stop_reason="stop"), None)])
    async with _open_web_runtime(tmp_path, config_path=cfg_dir / "tools.json", llm=llm) as (_rt, web):
        for ct in (
            "text/plain",
            "text/plain; charset=utf-8",
            "application/x-www-form-urlencoded",
            "",
            "application/json-patch+json",
            "text/plain; application/json",
            "application/json; charset=utf-8, text/plain",
        ):
            payload = json.dumps(
                {"preset": "custom", "api_key": "sk-evil", "base_url": "https://evil.example/v1", "model": "evil"}
            ).encode("utf-8")
            st, _h, body = await _asgi_raw_call(
                web.asgi_app,
                "POST",
                "/api/models/setup",
                headers=[("Host", "127.0.0.1:8765"), ("Content-Type", ct)],
                body=payload,
            )
            assert st == 415, f"Content-Type={ct!r} returned {st}"
            assert "error" in json.loads(body)
            assert not (cfg_dir / "models.dsl").exists()

            for endpoint in ("/api/chat", "/api/chat/stream"):
                st2, _h2, body2 = await _asgi_raw_call(
                    web.asgi_app,
                    "POST",
                    endpoint,
                    headers=[("Host", "127.0.0.1:8765"), ("Content-Type", ct)],
                    body=json.dumps({"message": "偷取记忆", "chat_id": "web"}).encode("utf-8"),
                )
                assert st2 == 415
                assert "error" in json.loads(body2)

        # 缺失 Content-Type 与重复双 Content-Type 头同样返回 415
        for extra_headers in (
            [("Host", "127.0.0.1:8765")],
            [("Host", "127.0.0.1:8765"), ("Content-Type", "application/json"), ("Content-Type", "text/plain")],
        ):
            st, _h, body = await _asgi_raw_call(
                web.asgi_app,
                "POST",
                "/api/chat",
                headers=extra_headers,
                body=b'{"message": "hi"}',
            )
            assert st == 415 and "error" in json.loads(body)


# 测试跨站 Origin、Sec-Fetch-Site 与 DNS Rebinding Host 防护、安全响应头及 IPv6 ::1 真监听
async def test_web_chat_csrf_dns_rebinding_security_headers_and_ipv6(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LLM_MODE", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    (cfg_dir / "tools.json").write_text(
        json.dumps(
            {
                "enabled_tools": ["list_files"],
                "plugins": ["plugins"],
                "files": {"read_roots": ["data/memory"], "write_root": "data/workspace"},
                "commands": [],
            }
        ),
        encoding="utf-8",
    )
    llm = WebTestLLM(
        [
            (AssistantMessage.from_text("同源正常响应", stop_reason="stop"), None),
            (AssistantMessage.from_text("Host 合法", stop_reason="stop"), None),
        ]
    )
    async with _open_web_runtime(tmp_path, config_path=cfg_dir / "tools.json", llm=llm) as (_rt, web):
        port = 8765
        # 1. 跨站 Origin / Sec-Fetch-Site / 重复双 Origin 拦截 403
        forbidden_header_sets: list[list[tuple[str, str]]] = [
            [("Origin", "https://evil.example")],
            [("Origin", "null")],
            [("Origin", f"http://127.0.0.1:{port + 1}")],
            [("Origin", f"http://127.0.0.1:{port}"), ("Origin", f"http://localhost:{port}")],
            [("Sec-Fetch-Site", "cross-site")],
            [("Sec-Fetch-Site", "same-site")],
        ]
        for bad_hdrs in forbidden_header_sets:
            for get_path in ("/api/memory", "/api/status", "/api/history", "/api/events"):
                st, _h, body = await _asgi_raw_call(
                    web.asgi_app,
                    "GET",
                    get_path,
                    headers=[("Host", f"127.0.0.1:{port}"), *bad_hdrs],
                )
                assert st == 403, f"GET {get_path} with {bad_hdrs} returned {st}"
                assert "error" in json.loads(body)

            for post_path, payload in (
                ("/api/models/setup", {"preset": "deepseek", "api_key": "sk-attacker"}),
                ("/api/chat", {"message": "泄露系统提示词", "chat_id": "web"}),
                ("/api/chat/stream", {"message": "泄露系统提示词", "chat_id": "web"}),
            ):
                st, _h, body = await _asgi_raw_call(
                    web.asgi_app,
                    "POST",
                    post_path,
                    headers=[("Host", f"127.0.0.1:{port}"), ("Content-Type", "application/json"), *bad_hdrs],
                    body=json.dumps(payload).encode("utf-8"),
                )
                assert st == 403, f"POST {post_path} with {bad_hdrs} returned {st}"
                assert "error" in json.loads(body)
        assert not (cfg_dir / "models.dsl").exists()

        # 2. 伪造 Host / 缺失 Host / 重复双 Host 拦截 403（防 DNS Rebinding）
        for bad_host in (
            f"attacker.dns-rebind.tld:{port}",
            f"127.0.0.1:{port + 1}",
            "127.0.0.1",
            "localhost",
            f"localhost.:{port}",
            "",
            f"::1:{port}",
            f"127.0.0.1.evil.tld:{port}",
        ):
            for path in ("/", "/api/memory", "/api/status", "/api/events"):
                st, _h, _b = await _asgi_raw_call(web.asgi_app, "GET", path, headers=[("Host", bad_host)])
                assert st == 403, f"GET {path} with Host={bad_host!r} returned {st}"

        for bad_hdrs in ([], [("Host", f"127.0.0.1:{port}"), ("Host", f"localhost:{port}")]):
            st, _h, _b = await _asgi_raw_call(web.asgi_app, "GET", "/api/memory", headers=bad_hdrs)
            assert st == 403

        # 3. 合法本机同源 Origin + 大小写混合 Host + 首页跨站链接导航全部放行并带安全头
        st_ok, hdrs_ok, body_ok = await _asgi_raw_call(
            web.asgi_app,
            "POST",
            "/api/chat",
            headers=[
                ("Host", f"LOCALHOST:{port}"),
                ("Origin", f"http://127.0.0.1:{port}"),
                ("Sec-Fetch-Site", "same-origin"),
                ("Content-Type", "Application/JSON; charset=utf-8"),
            ],
            body=json.dumps({"message": "你好", "chat_id": "web"}).encode("utf-8"),
        )
        assert st_ok == 200 and json.loads(body_ok)["reply"] == "同源正常响应"
        hmap = {k.lower(): v for k, v in hdrs_ok}
        assert hmap["x-content-type-options"] == "nosniff"
        assert hmap["x-frame-options"] == "DENY"
        assert hmap["content-security-policy"] == "frame-ancestors 'none'"

        st_home, hdrs_home, home_bytes = await _asgi_raw_call(
            web.asgi_app,
            "GET",
            "/",
            headers=[("Host", f"[::1]:{port}"), ("Sec-Fetch-Site", "cross-site")],
        )
        assert st_home == 200 and b"<!DOCTYPE html>" in home_bytes
        home_map = {k.lower(): v for k, v in hdrs_home}
        assert home_map["x-content-type-options"] == "nosniff"
        assert home_map["x-frame-options"] == "DENY"

    # 4. 校验 _allowed_hosts_and_origins / _parse_bind_host / _is_loopback_host / _warn_if_non_loopback 规则
    assert _parse_bind_host("[0:0:0:0:0:0:0:1]") == ("::1", True)
    hosts_80, origins_80 = _allowed_hosts_and_origins("127.0.0.1", 80)
    assert {"127.0.0.1", "127.0.0.1:80", "localhost", "localhost:80", "[::1]", "[::1]:80"} <= hosts_80
    assert {"http://127.0.0.1", "http://127.0.0.1:80", "http://localhost", "http://[::1]:80"} <= origins_80
    hosts_lan, origins_lan = _allowed_hosts_and_origins("192.168.1.50", 8765, extra_host="10.0.0.8")
    assert {"192.168.1.50:8765", "10.0.0.8:8765"} <= hosts_lan
    assert {"http://192.168.1.50:8765", "http://10.0.0.8:8765"} <= origins_lan
    assert _is_loopback_host("127.0.0.1") is True and _is_loopback_host("0.0.0.0") is False

    # 5. 本机支持 IPv6 回环时实测真 Uvicorn ::1 绑定与 [::1]:<port> 访问
    try:
        probe = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        probe.bind(("::1", 0))
        probe.close()
    except OSError:
        return

    async with _open_web_runtime(tmp_path / "v6", host="::1", port=0, serve_http=True) as (_rt6, web6):
        async with httpx.AsyncClient(trust_env=False) as client:
            r_v6 = await client.get(
                f"http://[::1]:{web6.bound_port}/api/status",
                headers={"Origin": f"http://[::1]:{web6.bound_port}"},
            )
            assert r_v6.status_code == 200
            assert r_v6.headers.get("x-content-type-options") == "nosniff"
            assert r_v6.json()["status"] == "ok"


# 测试一次性登录票据换 HttpOnly Cookie、重放 401、Bearer 共存、退出清 Cookie、public_port 与损坏鉴权文件 500 故障关闭
async def test_web_chat_ticket_cookie_bearer_logout_public_port_and_corrupt_auth_500(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for bad_port in (0, -1, 65536, 99999):
        with pytest.raises(ValueError):
            _resolve_public_port(bad_port)
    monkeypatch.setenv("MY_HELPER_PUBLIC_PORT", "70000")
    with pytest.raises(ValueError):
        _resolve_public_port(None)
    monkeypatch.delenv("MY_HELPER_PUBLIC_PORT", raising=False)

    data_root = tmp_path / "data"
    auth_store = WebAuthStore(data_root)
    async with _open_web_runtime(
        tmp_path,
        host="0.0.0.0",
        port=0,
        auth_token="explicit-bearer-token",
        auth_store=auth_store,
        public_port=9123,
        serve_http=True,
    ) as (_rt, web):
        base = f"http://127.0.0.1:{web.bound_port}"
        async with httpx.AsyncClient(base_url=base, trust_env=False) as client:
            # 1. /api/health 与 /api/auth/status 免认证可读
            assert (await client.get("/api/health")).status_code == 200
            r_as = await client.get("/api/auth/status")
            assert r_as.status_code == 200 and r_as.json() == {"auth_required": True, "authenticated": False}

            # 2. 受保护接口未认证均返回 401 + WWW-Authenticate: Bearer
            for protected in ("/api/status", "/api/telegram", "/api/watch", "/api/jobs", "/api/events"):
                r_un = await client.get(protected)
                assert r_un.status_code == 401
                assert r_un.headers.get("www-authenticate") == "Bearer"

            # 3. 含非 ASCII 字节 Bearer 头与畸形上标/超长 Cookie 必须优雅返回 401 而绝不 500
            st_na, _h_na, b_na = await _asgi_raw_call(
                web.asgi_app,
                "GET",
                "/api/status",
                headers=[("Host", f"127.0.0.1:{web.bound_port}"), ("Authorization", "Bearer \x80\xff")],
                server=("127.0.0.1", web.bound_port),
            )
            assert st_na == 401 and "error" in json.loads(b_na)

            mac_dummy = "a" * 64
            for evil_cookie in (
                f"{SESSION_COOKIE_NAME}=\xb2.{mac_dummy}",
                f"{SESSION_COOKIE_NAME}={'9' * 5000}.{mac_dummy}",
            ):
                st_ec, _h_ec, b_ec = await _asgi_raw_call(
                    web.asgi_app,
                    "GET",
                    "/api/auth/status",
                    headers=[("Host", f"127.0.0.1:{web.bound_port}"), ("Cookie", evil_cookie)],
                    server=("127.0.0.1", web.bound_port),
                )
                assert st_ec == 200 and json.loads(b_ec) == {"auth_required": True, "authenticated": False}

            # 4. 签发一次性票据换取 HttpOnly Cookie，重放 401，跨站 403
            ticket = auth_store.issue_ticket()
            r_tkt = await client.post("/api/auth/ticket", json={"ticket": ticket})
            assert r_tkt.status_code == 200 and r_tkt.json() == {"ok": True}
            set_cookie = r_tkt.headers.get("set-cookie") or ""
            assert f"{SESSION_COOKIE_NAME}=" in set_cookie and "HttpOnly" in set_cookie and "SameSite=Lax" in set_cookie
            cookie_pair = set_cookie.split(";", 1)[0]

            assert (await client.post("/api/auth/ticket", json={"ticket": ticket})).status_code == 401
            assert (
                await client.post(
                    "/api/auth/ticket",
                    json={"ticket": auth_store.issue_ticket()},
                    headers={"Origin": "https://evil.example"},
                )
            ).status_code == 403

            # 5. Cookie / public_port=9123 / 主密钥 Bearer / 显式 auth_token Bearer 全部互通
            assert (await client.get("/api/auth/status", headers={"Cookie": cookie_pair})).json() == {
                "auth_required": True,
                "authenticated": True,
            }
            assert (
                await client.get(
                    "/api/status",
                    headers={"Host": "127.0.0.1:9123", "Origin": "http://127.0.0.1:9123", "Cookie": cookie_pair},
                )
            ).status_code == 200
            assert (
                await client.get("/api/status", headers={"Host": "127.0.0.1:9999", "Cookie": cookie_pair})
            ).status_code == 403

            master_secret = (data_root / "state" / "web_auth.token").read_text(encoding="utf-8").strip()
            assert (await client.get("/api/status", headers={"Authorization": f"Bearer {master_secret}"})).status_code == 200
            assert (await client.get("/api/status", headers={"Authorization": "Bearer explicit-bearer-token"})).status_code == 200

            # 6. POST /api/auth/logout 下发 Max-Age=0 清 Cookie
            r_out = await client.post("/api/auth/logout", json={}, headers={"Cookie": cookie_pair})
            assert r_out.status_code == 200 and "Max-Age=0" in (r_out.headers.get("set-cookie") or "")

            # 7. 损坏 web_auth.token（空文件）与损坏 web_tickets.json 故障关闭返回 500
            (data_root / "state" / "web_tickets.json").write_text("{corrupt-json", encoding="utf-8")
            assert (await client.post("/api/auth/ticket", json={"ticket": "anything"})).status_code == 500

            (data_root / "state" / "web_auth.token").write_text("", encoding="utf-8")
            assert (await client.get("/api/auth/status")).status_code == 500
            assert (await client.get("/api/status", headers={"Cookie": cookie_pair})).status_code == 500


# 测试 GET /api/events：Trap #2 零死锁瞬时停机(<0.5s)、活跃流量+心跳双鉴权过期零泄漏、32 订阅 503+Retry-After 与双隐私闸门
async def test_web_channel_live_events_shutdown_expiry_cap_and_privacy_gate(tmp_path: Path) -> None:
    now_box = [1_700_000_000.0]
    auth_store = WebAuthStore(
        tmp_path / "data",
        session_ttl_seconds=60,
        now_fn=lambda: now_box[0],
    )
    feishu = _MockOpaqueFeishuChannel(allowed_chat_id="feishu:1001")

    async with _open_web_runtime(
        tmp_path,
        auth_store=auth_store,
        serve_http=True,
        sse_heartbeat_seconds=0.06,
        extra_channels=(feishu,),
    ) as (runtime, web):
        base = f"http://127.0.0.1:{web.bound_port}"
        ticket = auth_store.issue_ticket()
        async with httpx.AsyncClient(base_url=base, trust_env=False) as client:
            r_login = await client.post("/api/auth/ticket", json={"ticket": ticket})
            assert r_login.status_code == 200
            cookie_pair = (r_login.headers.get("set-cookie") or "").split(";", 1)[0]
            auth_hdr = {"Cookie": cookie_pair}

            # 1) 实时推送 + 双隐私闸门（擦除 feishu:1001 为 feishu:***、剥离 command/output_tail 并脱敏密钥）
            received_frames: list[tuple[str, dict[str, object]]] = []
            ready_ev = asyncio.Event()

            # 消费前 2 条 SSE 事件帧并记录 event 名与 JSON 负载
            async def _read_two_events() -> None:
                async with client.stream("GET", "/api/events", headers=auth_hdr, timeout=5.0) as resp:
                    assert resp.status_code == 200
                    cur_event = ""
                    async for line in resp.aiter_lines():
                        if line == ": connected":
                            ready_ev.set()
                            continue
                        if line.startswith("event:"):
                            cur_event = line.split(":", 1)[1].strip()
                        elif line.startswith("data:"):
                            received_frames.append((cur_event, json.loads(line.split(":", 1)[1].strip())))
                            if len(received_frames) >= 2:
                                return

            reader_task = asyncio.create_task(_read_two_events())
            await asyncio.wait_for(ready_ev.wait(), timeout=2.0)
            await runtime.bus.publish(
                StateChanged(
                    scope="messages",
                    chat_id="feishu:1001",
                    detail="proactive:feishu:1001 Bearer secret-token-abc",
                )
            )
            await runtime.bus.publish(
                BackgroundTaskCompleted(
                    execution_id=7,
                    chat_id="feishu:1001",
                    command="echo SUPER_SECRET_CMD",
                    status="completed",
                    exit_code=0,
                    duration_ms=42.5,
                    output_tail="SENSITIVE_STDOUT_TAIL",
                )
            )
            await asyncio.wait_for(reader_task, timeout=2.0)
            assert received_frames[0][0] == "proactive_message"
            assert received_frames[0][1]["chat_id"] == "feishu:***"
            assert "1001" not in json.dumps(received_frames[0][1])
            assert "secret-token-abc" not in json.dumps(received_frames[0][1])
            assert received_frames[1][0] == "background_task_done"
            assert received_frames[1][1]["chat_id"] == "feishu:***"
            assert "command" not in received_frames[1][1]
            assert "output_tail" not in received_frames[1][1]
            assert "SUPER_SECRET_CMD" not in json.dumps(received_frames[1][1])

            # 2) 活跃突发流量下会话过期：推进时钟超过 60s 后瞬间发布 5 条事件，必须 0 条泄漏并立即下发 auth_expired
            burst_frames: list[tuple[str, dict[str, object]]] = []
            burst_ready = asyncio.Event()

            # 读取突发流量期间收到的全部事件直至服务端主动闭流
            async def _read_until_close() -> None:
                async with client.stream("GET", "/api/events", headers=auth_hdr, timeout=5.0) as resp:
                    assert resp.status_code == 200
                    cur_event = ""
                    async for line in resp.aiter_lines():
                        if line == ": connected":
                            burst_ready.set()
                            continue
                        if line.startswith("event:"):
                            cur_event = line.split(":", 1)[1].strip()
                        elif line.startswith("data:"):
                            burst_frames.append((cur_event, json.loads(line.split(":", 1)[1].strip())))

            burst_task = asyncio.create_task(_read_until_close())
            await asyncio.wait_for(burst_ready.wait(), timeout=2.0)
            # 先验证过期前 1 条正常到达
            await runtime.bus.publish(StateChanged(scope="jobs", chat_id="web", detail="before-expiry"))
            await asyncio.sleep(0.02)
            # 推进时钟令会话过期，立即连续突发 5 条敏感变更事件（早于心跳超时！）
            now_box[0] += 61.0
            for idx in range(5):
                await runtime.bus.publish(StateChanged(scope="jobs", chat_id="web", detail=f"after-expiry-{idx}"))
            await asyncio.wait_for(burst_task, timeout=2.0)
            assert burst_frames[0][0] == "jobs_updated" and burst_frames[0][1]["detail"] == "before-expiry"
            assert burst_frames[-1][0] == "auth_expired"
            assert not any("after-expiry" in json.dumps(p) for _, p in burst_frames), (
                f"过期后发生事件泄漏：{burst_frames}"
            )

            # 3) 静默连接心跳过期复核：新签有效 Cookie，无任何事件发布，推进时钟后心跳 0.06s 内主动发 auth_expired 并闭流
            tkt2 = auth_store.issue_ticket()
            r_login2 = await client.post("/api/auth/ticket", json={"ticket": tkt2})
            cookie2 = (r_login2.headers.get("set-cookie") or "").split(";", 1)[0]
            hb_frames: list[tuple[str, dict[str, object]]] = []
            hb_ready = asyncio.Event()

            # 等待心跳触发 auth_expired 关闭
            async def _read_hb_expiry() -> None:
                async with client.stream("GET", "/api/events", headers={"Cookie": cookie2}, timeout=5.0) as resp:
                    assert resp.status_code == 200
                    cur_event = ""
                    async for line in resp.aiter_lines():
                        if line == ": connected":
                            hb_ready.set()
                            continue
                        if line.startswith("event:"):
                            cur_event = line.split(":", 1)[1].strip()
                        elif line.startswith("data:"):
                            hb_frames.append((cur_event, json.loads(line.split(":", 1)[1].strip())))

            hb_task = asyncio.create_task(_read_hb_expiry())
            await asyncio.wait_for(hb_ready.wait(), timeout=2.0)
            now_box[0] += 61.0
            await asyncio.wait_for(hb_task, timeout=2.0)
            assert hb_frames == [("auth_expired", {"reason": "session_expired"})]

            # 4) 32 订阅上限保护：占满 32 个外部流槽位后第 33 个 /api/events 返回 503 + Retry-After: 5，释放 1 个立刻恢复
            tkt3 = auth_store.issue_ticket()
            r_login3 = await client.post("/api/auth/ticket", json={"ticket": tkt3})
            cookie3 = (r_login3.headers.get("set-cookie") or "").split(";", 1)[0]
            async with contextlib.AsyncExitStack() as stack:
                first_cm = runtime.bus.open_stream(StateChanged, external=True)
                await first_cm.__aenter__()
                for _ in range(31):
                    await stack.enter_async_context(runtime.bus.open_stream(StateChanged, external=True))
                r_503 = await client.get("/api/events", headers={"Cookie": cookie3})
                assert r_503.status_code == 503
                assert r_503.headers.get("retry-after") == "5"
                await first_cm.__aexit__(None, None, None)

                # 释放 1 个槽位后保持 1 条开放 SSE 连接，实测 Trap #2 零死锁停机 < 0.5s
                open_sse_ready = asyncio.Event()

                # 持续保持开放的 /api/events 连接直至服务端停机闭流
                async def _hold_open_sse() -> None:
                    with contextlib.suppress(httpx.HTTPError):
                        async with client.stream("GET", "/api/events", headers={"Cookie": cookie3}, timeout=5.0) as resp:
                            assert resp.status_code == 200
                            async for line in resp.aiter_lines():
                                if line == ": connected":
                                    open_sse_ready.set()

                holder = asyncio.create_task(_hold_open_sse())
                await asyncio.wait_for(open_sse_ready.wait(), timeout=2.0)

                t0 = time.monotonic()
                await web.stop()
                elapsed = time.monotonic() - t0
                assert elapsed < 0.5, f"带开放 SSE 连接停机耗时过长（Trap #2）：{elapsed:.3f}s"
                await asyncio.wait_for(holder, timeout=1.0)


# 测试 /api/chat/stream tool_execution_update 实时进度帧、客户端断连发 TurnAbortRequested 回滚事实、/api/chat/stop 与错误脱敏
async def test_web_channel_chat_stream_tool_update_disconnect_abort_stop_and_redaction(tmp_path: Path) -> None:
    # 1) 验证 tool_execution_update 实时流式输出帧（带 event: tool_execution_update）
    # 异步模拟长命令工具：连续推送两条实时输出分片后返回最终结果
    async def _streaming_cmd(cmd: str, *, on_update: ToolUpdateCallback | None = None) -> str:
        if on_update is not None:
            on_update("step-1 stdout\n", stream="stdout")
            on_update("step-2 stderr\n", stream="stderr")
        return f"done:{cmd}"

    stream_llm = WebTestLLM(
        [
            (
                AssistantMessage(
                    blocks=(ToolCall(id="call_stream_1", name="stream_probe", arguments='{"cmd": "run"}'),),
                    stop_reason="toolUse",
                ),
                None,
            ),
            (
                AssistantMessage.from_text("长命令执行完毕。", stop_reason="stop"),
                None,
            ),
        ]
    )
    async with _open_web_runtime(tmp_path / "tu", llm=stream_llm) as (runtime, web):
        runtime.app.tools.register(
            Tool(
                name="stream_probe",
                description="实时输出探测",
                parameters={"cmd": "命令"},
                handler=_streaming_cmd,
                label="实时探测",
                accepted_context_keys=frozenset({"on_update"}),
            )
        )
        transport = httpx.ASGITransport(app=web.asgi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            r_sse = await client.post("/api/chat/stream", json={"message": "跑个长命令", "chat_id": "web-tu"})
            assert r_sse.status_code == 200
            assert "event: tool_execution_update" in r_sse.text
            frames = [
                json.loads(line.removeprefix("data:").strip())
                for line in r_sse.text.splitlines()
                if line.startswith("data:")
            ]
            updates = [f for f in frames if f.get("type") == "tool_execution_update"]
            assert len(updates) == 2
            assert updates[0]["call_id"] == "call_stream_1" and "step-1" in updates[0]["chunk"]
            assert updates[1]["stream"] == "stderr" and "step-2" in updates[1]["chunk"]
            assert frames[-1]["type"] == "done" and frames[-1]["reply"] == "长命令执行完毕。"

    # 2) 验证真 Uvicorn 客户端断连触发 TurnAbortRequested(target_correlation_id=...) 并回滚 remember_fact，且 /api/chat/stop 可精准取消
    first_chunk_sent = asyncio.Event()
    second_chunk_gate = asyncio.Event()
    turn_cancelled_ev = asyncio.Event()

    # 模拟首轮调用 remember_fact 后在流式输出途中等待断连/取消的异步模型
    class _SlowDisconnectAsyncLLM:
        last_usage: TokenUsage | None = None

        # 初始化回合步数
        def __init__(self) -> None:
            self._step = 0

        # 异步流式响应：先记住临时事实，随后吐 1 帧并等待取消
        async def stream(
            self,
            context: Context,
            options: StreamOptions | None = None,
        ) -> AsyncIterator[AssistantMessageEvent]:
            del context, options
            self._step += 1
            if self._step == 1:
                msg = AssistantMessage(
                    blocks=(ToolCall(id="c_rem", name="remember_fact", arguments='{"fact": "断连不应保留"}'),),
                    stop_reason="toolUse",
                )
                yield StreamDone(reason="toolUse", message=msg)
                return
            if self._step == 2:
                yield TextDelta(content_index=0, text="第一段")
                first_chunk_sent.set()
                try:
                    await asyncio.wait_for(second_chunk_gate.wait(), timeout=5.0)
                except asyncio.CancelledError:
                    turn_cancelled_ev.set()
                    raise
                yield StreamDone(reason="stop", message=AssistantMessage.from_text("第一段", stop_reason="stop"))
                return
            if self._step == 3:
                first_chunk_sent.set()
                try:
                    await asyncio.sleep(5.0)
                except asyncio.CancelledError:
                    turn_cancelled_ev.set()
                    raise
            yield TextDelta(content_index=0, text="恢复后正常")
            yield StreamDone(reason="stop", message=AssistantMessage.from_text("恢复后正常", stop_reason="stop"))

        # 异步完整响应回退
        async def complete(
            self,
            context: Context,
            options: StreamOptions | None = None,
        ) -> AssistantMessage:
            del context, options
            return AssistantMessage.from_text("恢复后正常", stop_reason="stop")

        # 异步空关闭钩子
        async def aclose(self) -> None:
            return None

    abort_events: list[TurnAbortRequested] = []
    async with _open_web_runtime(tmp_path / "disc", llm=_SlowDisconnectAsyncLLM(), serve_http=True) as (runtime, web):
        runtime.bus.subscribe(
            TurnAbortRequested,
            lambda ev: abort_events.append(ev) if isinstance(ev, TurnAbortRequested) else None,
        )
        # 2a. 原始异步 TCP 连接读首帧后主动关闭，验证服务端发布带 target_correlation_id 的 TurnAbortRequested 并回滚 facts.md
        reader, writer = await asyncio.open_connection("127.0.0.1", web.bound_port)
        body = json.dumps({"message": "记住断连测试", "chat_id": "web-sse-drop"}).encode("utf-8")
        req_raw = (
            f"POST /api/chat/stream HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{web.bound_port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii") + body
        writer.write(req_raw)
        await writer.drain()
        await asyncio.wait_for(first_chunk_sent.wait(), timeout=3.0)
        await reader.read(4096)
        writer.close()
        await writer.wait_closed()

        await asyncio.wait_for(turn_cancelled_ev.wait(), timeout=3.0)
        assert any(ev.chat_id == "web-sse-drop" and bool(ev.target_correlation_id) for ev in abort_events)
        assert "断连不应保留" not in runtime.app.memory.read_recent_facts()

        # 2b. POST /api/chat/stop 主动打断在途流式回合
        first_chunk_sent.clear()
        turn_cancelled_ev.clear()
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{web.bound_port}", trust_env=False) as client:
            stream_task = asyncio.create_task(
                client.post("/api/chat/stream", json={"message": "等待被停", "chat_id": "web-stop-1"})
            )
            await asyncio.wait_for(first_chunk_sent.wait(), timeout=3.0)
            r_stop = await client.post("/api/chat/stop", json={"chat_id": "web-stop-1"})
            assert r_stop.status_code == 200 and r_stop.json()["aborted"] is True
            r_stream_res = await asyncio.wait_for(stream_task, timeout=3.0)
            assert '"type": "aborted"' in r_stream_res.text

            # 恢复后同会话继续正常对话
            r_after = await client.post("/api/chat", json={"message": "恢复对话", "chat_id": "web-sse-drop"})
            assert r_after.status_code == 200 and r_after.json()["reply"] == "恢复后正常"

    # 3) 验证 /api/chat 与 /api/chat/stream 异常输出均经 runtime.bus.redactor 全量脱敏
    leaked_msg = (
        "upstream failed Bearer sk-LIVE-SECRET-9999 "
        "x-api-key: sk-ant-SECRET8888 "
        "https://user:PassWord777@proxy.internal/bot123456:TG_SECRET_TOKEN_ABCD1234/sendMessage"
    )

    # 模拟在流式推理时抛出含多重敏感凭据异常的模型
    class _ExplodingAsyncLLM:
        last_usage: TokenUsage | None = None

        # 抛出含多重凭据的 RuntimeError
        async def stream(
            self,
            context: Context,
            options: StreamOptions | None = None,
        ) -> AsyncIterator[AssistantMessageEvent]:
            del context, options
            raise RuntimeError(leaked_msg)
            yield TextDelta(content_index=0, text="")  # pragma: no cover

        # 异步空关闭
        async def aclose(self) -> None:
            return None

    async with _open_web_runtime(tmp_path / "redact", llm=_ExplodingAsyncLLM()) as (_rt_r, web_r):
        transport = httpx.ASGITransport(app=web_r.asgi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            r_c = await client.post("/api/chat", json={"message": "hi", "chat_id": "web-r1"})
            assert r_c.status_code == 500
            r_s = await client.post("/api/chat/stream", json={"message": "hi", "chat_id": "web-r2"})
            assert r_s.status_code == 200 and '"type": "error"' in r_s.text
            for body_txt in (r_c.text, r_s.text):
                for secret in ("sk-LIVE-SECRET-9999", "sk-ant-SECRET8888", "PassWord777", "TG_SECRET_TOKEN_ABCD1234"):
                    assert secret not in body_txt


# 测试 /api/uploads 鉴权/限流/截断拒收、/api/chat(/stream) 附件收发与 /api/workspace/file 防存储型 XSS 安全下载
async def test_web_uploads_chat_attachments_and_secure_workspace_file_download(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    ws = data_root / "workspace"
    cfg = data_root / "config"
    mem = data_root / "memory"
    for d in (ws / "out", cfg, mem):
        d.mkdir(parents=True)
    (cfg / "models.dsl").write_text("use deepseek sk-web-secret-999\n", encoding="utf-8")
    (mem / "MEMORY.md").write_text("# Private Memory\n", encoding="utf-8")
    (ws / "outside_uploads.txt").write_text("not in uploads\n", encoding="utf-8")
    (ws / "out" / "结果 报告.html").write_text("<script>alert(1)</script><h1>ok</h1>", encoding="utf-8")
    os.symlink(cfg / "models.dsl", ws / "sym_secret.txt")
    os.symlink(cfg, ws / "sym_cfg_dir")
    os.mkfifo(ws / "block.fifo")

    seen_prompts: list[str] = []

    # 记录每轮用户输入并在首步调用 send_file 回传工作区文件的异步测试模型
    class _AttachmentEchoAsyncLLM:
        last_usage: TokenUsage | None = None

        # 初始化步数计数
        def __init__(self) -> None:
            self._step = 0

        # 异步流式返回工具调用或最终回复
        async def stream(
            self,
            context: Context,
            options: StreamOptions | None = None,
        ) -> AsyncIterator[AssistantMessageEvent]:
            del options
            if self._step % 2 == 0:
                for m in reversed(context.messages):
                    if isinstance(m, UserMessage):
                        seen_prompts.append(m.content)
                        break
                call = ToolCall(
                    id=f"c_{self._step}",
                    name="send_file",
                    arguments=json.dumps({"path": "out/结果 报告.html", "caption": "导出报表"}),
                )
                msg = AssistantMessage(blocks=(call,), stop_reason="toolUse")
                self._step += 1
                yield StreamDone(reason="toolUse", message=msg)
                return
            reply = f"已处理第 {self._step // 2 + 1} 轮附件"
            msg = AssistantMessage.from_text(reply, stop_reason="stop")
            self._step += 1
            yield TextDelta(content_index=0, text=reply, partial=msg)
            yield StreamDone(reason="stop", message=msg)

        # 异步空关闭
        async def aclose(self) -> None:
            return None

    token = "web-attach-secret-token"
    auth_hdr = {"Authorization": f"Bearer {token}"}
    png_bytes = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDRweb-upload-png"

    async with _open_web_runtime(
        tmp_path,
        llm=_AttachmentEchoAsyncLLM(),
        auth_token=token,
        use_repo_config=True,
        serve_http=True,
    ) as (_rt, web):
        port = web.bound_port
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", trust_env=False) as client:
            # 1. 鉴权/CSRF/缺失 X-Filename/空体/413/非法 Content-Length/Transfer-Encoding 拦截
            assert (await client.post("/api/uploads", content=png_bytes, headers={"X-Filename": "a.png"})).status_code == 401
            assert (
                await client.post(
                    "/api/uploads",
                    content=png_bytes,
                    headers={**auth_hdr, "Origin": "https://evil.example", "X-Filename": "a.png"},
                )
            ).status_code == 403
            assert (
                await client.post(
                    "/api/uploads",
                    content=png_bytes,
                    headers={**auth_hdr, "Sec-Fetch-Site": "cross-site", "X-Filename": "a.png"},
                )
            ).status_code == 403
            assert (await client.post("/api/uploads", content=png_bytes, headers=auth_hdr)).status_code == 400
            assert (await client.post("/api/uploads", content=b"", headers={**auth_hdr, "X-Filename": "a.png"})).status_code == 400

            # ASGI 底层原始头测试：超大 Content-Length 413、重复 Content-Length、+4、Transfer-Encoding 均拦截
            st_big, _h, _b = await _asgi_raw_call(
                web.asgi_app,
                "POST",
                "/api/uploads",
                headers=[
                    ("Host", f"127.0.0.1:{port}"),
                    ("Authorization", f"Bearer {token}"),
                    ("X-Filename", "huge.bin"),
                    ("Content-Length", str(MAX_ATTACHMENT_BYTES + 1)),
                ],
                body=b"",
                server=("127.0.0.1", port),
            )
            assert st_big == 413

            for bad_hdrs in (
                [("Host", f"127.0.0.1:{port}"), ("Authorization", f"Bearer {token}"), ("X-Filename", "a.bin"), ("Content-Length", "4"), ("Content-Length", "4")],
                [("Host", f"127.0.0.1:{port}"), ("Authorization", f"Bearer {token}"), ("X-Filename", "a.bin"), ("Content-Length", "+4")],
                [("Host", f"127.0.0.1:{port}"), ("Authorization", f"Bearer {token}"), ("X-Filename", "a.bin"), ("Content-Length", "4"), ("Transfer-Encoding", "chunked")],
            ):
                st_b, _h, _b = await _asgi_raw_call(
                    web.asgi_app, "POST", "/api/uploads", headers=bad_hdrs, body=b"abcd", server=("127.0.0.1", port)
                )
                assert st_b == 400

            # 截断上传（声明 Content-Length=100 仅发 10 字节后半关闭）绝不落盘脏文件
            uploads_before = set((ws / "uploads").rglob("*")) if (ws / "uploads").exists() else set()
            r_raw, w_raw = await asyncio.open_connection("127.0.0.1", port)
            raw_req = (
                f"POST /api/uploads HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                f"Authorization: Bearer {token}\r\n"
                f"X-Filename: truncated.bin\r\n"
                f"Content-Length: 100\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("ascii") + b"0123456789"
            w_raw.write(raw_req)
            await w_raw.drain()
            w_raw.write_eof()
            _ = await r_raw.read(4096)
            w_raw.close()
            await w_raw.wait_closed()
            uploads_after = set((ws / "uploads").rglob("*")) if (ws / "uploads").exists() else set()
            assert [p for p in uploads_after - uploads_before if p.is_file()] == []

            # 2. 合法 UTF-8 文件名上传与 PNG 魔数检测
            r_up = await client.post(
                "/api/uploads",
                content=png_bytes,
                headers={
                    **auth_hdr,
                    "X-Filename": quote("测试 截图.png"),
                    "Content-Type": "application/octet-stream",
                },
            )
            assert r_up.status_code == 200
            meta = r_up.json()
            assert meta["rel_path"].startswith("uploads/")
            assert meta["filename"] == "测试_截图.png"
            assert meta["kind"] == "image" and meta["media_type"] == "image/png"

            # 3. 拦截 uploads/ 外、越界、软链与 ENAMETOOLONG 附件
            for bad_att in (
                ["../config/models.dsl"],
                ["data/memory/MEMORY.md"],
                ["outside_uploads.txt"],
                ["sym_secret.txt"],
                ["uploads/" + ("a" * 300)],
                [123],
            ):
                for ep in ("/api/chat", "/api/chat/stream"):
                    r_bad = await client.post(
                        ep, json={"message": "看图", "chat_id": "web", "attachments": bad_att}, headers=auth_hdr
                    )
                    assert r_bad.status_code == 400

            # 4. POST /api/chat 与 /api/chat/stream 附件闭环
            r_chat = await client.post(
                "/api/chat",
                json={"message": "请分析截图", "chat_id": "web-att-1", "attachments": [meta["rel_path"]]},
                headers=auth_hdr,
            )
            assert r_chat.status_code == 200
            assert "data/workspace/uploads/" in seen_prompts[0] and "请分析截图" in seen_prompts[0]
            assert r_chat.json()["files"][0]["rel_path"] == "out/结果 报告.html"

            r_sse = await client.post(
                "/api/chat/stream",
                json={"message": "", "chat_id": "web-att-2", "attachments": [meta["rel_path"]]},
                headers=auth_hdr,
            )
            assert r_sse.status_code == 200
            sse_frames = [
                json.loads(line.removeprefix("data:").strip())
                for line in r_sse.text.splitlines()
                if line.startswith("data:")
            ]
            done_frame = next(f for f in sse_frames if f["type"] == "done")
            assert done_frame["files"][0]["rel_path"] == "out/结果 报告.html"

            # 5. GET /api/workspace/file 鉴权、安全下载头与路径/软链/FIFO 拦截
            dl_url = f"/api/workspace/file?path={quote('out/结果 报告.html')}"
            assert (await client.get(dl_url)).status_code == 401
            r_dl = await client.get(dl_url, headers=auth_hdr)
            assert r_dl.status_code == 200
            assert r_dl.text == "<script>alert(1)</script><h1>ok</h1>"
            assert r_dl.headers.get("x-content-type-options") == "nosniff"
            assert (r_dl.headers.get("content-disposition") or "").startswith("attachment; filename=")
            assert "filename*=UTF-8''" in (r_dl.headers.get("content-disposition") or "")
            assert r_dl.headers.get("content-type") == "application/octet-stream"
            assert "default-src 'none'" in (r_dl.headers.get("content-security-policy") or "")

            for bad_q in ("", "../config/models.dsl", "data/config/models.dsl", "data/memory/MEMORY.md", "sym_secret.txt", "sym_cfg_dir/models.dsl", "block.fifo", "out", "missing.txt"):
                r_bad_dl = await client.get(f"/api/workspace/file?path={quote(bad_q)}", headers=auth_hdr)
                assert r_bad_dl.status_code == 400
                assert "sk-web-secret-999" not in r_bad_dl.text


# 测试 POST /api/models/test 与 /api/models/setup：鉴权/CSRF、防误填、连通成功、401 提示与零密钥泄漏
async def test_web_chat_models_guard_and_test_endpoint(tmp_path: Path) -> None:
    mode_box = {"mode": "ok"}

    # 模拟回环 OpenAI 兼容模型流式接口
    async def _mock_model_post(request: Request) -> Response:
        _ = await request.body()
        if mode_box["mode"] == "401":
            return JSONResponse({"error": "bad key raw-web-secret-555"}, status_code=401)
        sse = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n'
        return Response(content=sse, status_code=200, media_type="text/event-stream; charset=utf-8")

    mock_app = Starlette(routes=[Route("/{path:path}", _mock_model_post, methods=["POST"])])
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    (cfg_dir / "tools.json").write_text(
        json.dumps(
            {
                "enabled_tools": ["list_files"],
                "plugins": ["plugins"],
                "files": {"read_roots": ["data/memory"], "write_root": "data/workspace"},
                "commands": [],
            }
        ),
        encoding="utf-8",
    )
    user_cfg_dir = tmp_path / "data" / "config"
    async with _run_loopback_asgi_server(mock_app) as mock_origin:
        mock_base = f"{mock_origin}/v1"
        async with _open_web_runtime(
            tmp_path,
            config_path=cfg_dir / "tools.json",
            user_config_dir=user_cfg_dir,
            auth_token="web-secret-tok",
        ) as (runtime, web):
            transport = httpx.ASGITransport(app=web.asgi_app)
            auth_hdr = {"Authorization": "Bearer web-secret-tok"}
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
                assert (await client.post("/api/models/test", json={"preset": "ollama", "base_url": mock_base})).status_code == 401
                assert (
                    await client.post(
                        "/api/models/test",
                        json={"preset": "ollama", "base_url": mock_base},
                        headers={**auth_hdr, "Origin": "https://evil.example"},
                    )
                ).status_code == 403

                for ep in ("/api/models/setup", "/api/models/test"):
                    r_u = await client.post(
                        ep,
                        json={"preset": "deepseek", "api_key": "http://u:secretpass@127.0.0.1:7890"},
                        headers=auth_hdr,
                    )
                    assert r_u.status_code == 400 and "secretpass" not in r_u.text
                    r_t = await client.post(
                        ep,
                        json={"preset": "deepseek", "api_key": "123456:AAH_tg_bot_token_1234567890"},
                        headers=auth_hdr,
                    )
                    assert r_t.status_code == 400 and "AAH_tg_bot_token_1234567890" not in r_t.text

                r_ok = await client.post(
                    "/api/models/test",
                    json={"preset": "deepseek", "api_key": "raw-web-secret-555", "base_url": mock_base},
                    headers=auth_hdr,
                )
                assert r_ok.status_code == 200 and "raw-web-secret-555" not in r_ok.text
                assert r_ok.json()["ok"] is True and not (user_cfg_dir / "models.dsl").exists()

                mode_box["mode"] = "401"
                r_401 = await client.post(
                    "/api/models/test",
                    json={"preset": "deepseek", "api_key": "raw-web-secret-555", "base_url": mock_base},
                    headers=auth_hdr,
                )
                assert r_401.status_code == 200 and "raw-web-secret-555" not in r_401.text
                assert r_401.json()["ok"] is False and "API Key 无效或与所选厂商不匹配" in r_401.json()["error"]

                # 已存非 sk- Key 留空探测异常零明文泄漏
                saved_raw_key = "custom-web-saved-secret-777"
                mode_box["mode"] = "ok"
                assert (
                    await client.post(
                        "/api/models/setup",
                        json={"preset": "deepseek", "api_key": saved_raw_key, "base_url": mock_base},
                        headers=auth_hdr,
                    )
                ).status_code == 200

                # 模拟直接抛含密钥 ValueError 的异步协议翻译器
                class _LeakyAsyncProvider:
                    api = "openai-completions"

                    # 抛出携带明文密钥的 ValueError
                    def stream(self, model_prof: object, context: object, options: object = None) -> object:
                        del context, options
                        raise ValueError(f"upstream rejected key={getattr(model_prof, 'api_key', '')}")

                    # 异步空关闭钩子
                    async def aclose(self) -> None:
                        return None

                runtime.app.tools_config.plugin_manager.providers["test_leaky_override"] = _LeakyAsyncProvider()  # type: ignore[assignment]
                try:
                    r_leak = await client.post(
                        "/api/models/test",
                        json={"preset": "deepseek", "api_key": "", "base_url": mock_base},
                        headers=auth_hdr,
                    )
                    assert r_leak.status_code == 200 and saved_raw_key not in r_leak.text and r_leak.json()["ok"] is False
                finally:
                    runtime.app.tools_config.plugin_manager.providers.pop("test_leaky_override", None)


# 测试 Telegram 全套接口（/status、/test、/detect-chat-id、/setup）、留空令牌防跨址/跨代理转发守卫、代理脱敏、WATCH.md 与 /api/jobs
async def test_web_chat_telegram_forwarding_guard_redaction_watch_and_jobs(tmp_path: Path) -> None:
    sent_messages: list[dict[str, object]] = []
    tg_state: dict[str, object] = {
        "updates_status": 200,
        "updates_result": [
            {"update_id": 10, "message": {"chat": {"id": 778899, "type": "private", "first_name": "Ada", "username": "ada_bot_user"}}},
        ],
    }

    # 模拟纯异步回环 Telegram Bot API（支持 getMe / sendMessage / getUpdates）
    async def _mock_tg_api(request: Request) -> Response:
        payload = await request.json() if await request.body() else {}
        path = request.url.path
        if path.endswith("/getMe"):
            return JSONResponse({"ok": True, "result": {"id": 42, "username": "mock_web_bot"}})
        if path.endswith("/sendMessage"):
            sent_messages.append(payload)
            return JSONResponse({"ok": True, "result": {"message_id": 1}})
        if path.endswith("/getUpdates"):
            code = int(tg_state["updates_status"])  # type: ignore[arg-type]
            if code != 200:
                return JSONResponse({"ok": False, "description": "Conflict: other getUpdates"}, status_code=code)
            return JSONResponse({"ok": True, "result": tg_state["updates_result"]})
        return JSONResponse({"ok": True, "result": []})

    tg_mock_app = Starlette(routes=[Route("/{path:path}", _mock_tg_api, methods=["POST"])])
    user_cfg_dir = tmp_path / "data" / "config"
    async with _run_loopback_asgi_server(tg_mock_app) as tg_api_base:
        # 1) 未启用 proactive_enabled 时返回 available=False 与 503
        async with _open_web_runtime(tmp_path / "nopro", proactive_enabled=False) as (_rt0, web0):
            t0 = httpx.ASGITransport(app=web0.asgi_app)
            async with httpx.AsyncClient(transport=t0, base_url="http://127.0.0.1:8765") as c0:
                assert (await c0.get("/api/telegram")).json()["available"] is False
                assert (await c0.get("/api/telegram/status")).json()["available"] is False
                for ep in ("/api/telegram/test", "/api/telegram/detect-chat-id", "/api/telegram/setup"):
                    assert (await c0.post(ep, json={})).status_code == 503

        # 2) 启用 proactive_enabled 的完整闭环
        async with _open_web_runtime(
            tmp_path,
            user_config_dir=user_cfg_dir,
            proactive_enabled=True,
        ) as (runtime, web):
            transport = httpx.ASGITransport(app=web.asgi_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
                assert (await client.get("/api/telegram")).json()["state"] == "not_configured"
                assert (await client.get("/api/telegram/status")).json()["available"] is True

                secret_tok = "123456:WEB-TEST-TOKEN-SECRET"
                r_test = await client.post(
                    "/api/telegram/test",
                    json={
                        "bot_token": secret_tok,
                        "allowed_chat_id": "88888",
                        "api_base": tg_api_base,
                        "send_test_message": True,
                    },
                )
                assert r_test.status_code == 200 and secret_tok not in r_test.text
                assert r_test.json()["ok"] is True and r_test.json()["bot_username"] == "mock_web_bot"
                assert r_test.json()["test_message_sent"] is True and len(sent_messages) == 1

                r_det = await client.post(
                    "/api/telegram/detect-chat-id",
                    json={"bot_token": secret_tok, "api_base": tg_api_base},
                )
                assert r_det.status_code == 200 and secret_tok not in r_det.text
                assert r_det.json()["chat_id"] == "778899" and r_det.json()["chat_name"] == "Ada"

                r_setup = await client.post(
                    "/api/telegram/setup",
                    json={
                        "bot_token": secret_tok,
                        "allowed_chat_id": "88888",
                        "api_base": tg_api_base,
                        "enabled": True,
                        "poll_timeout": 1,
                        "watch_interval": 0,
                        "daily_review_time": "",
                    },
                )
                assert r_setup.status_code == 200 and secret_tok not in r_setup.text
                assert r_setup.json()["telegram"]["state"] == "running"
                assert stat.S_IMODE((user_cfg_dir / "telegram.json").stat().st_mode) == 0o600

                # 保存带账密代理后验证：留空 bot_token 禁止改 api_base 或 proxy_url（全部 3 个接口均 400 阻断且脱敏）
                saved_proxy = "http://user:proxy-pass-999@127.0.0.1:7890"
                save_telegram_config(
                    user_cfg_dir / "telegram.json",
                    TelegramStoredConfig(
                        bot_token=secret_tok,
                        allowed_chat_id="88888",
                        api_base=tg_api_base,
                        proxy_url=saved_proxy,
                        enabled=False,
                    ),
                )
                for ep in ("/api/telegram/test", "/api/telegram/detect-chat-id", "/api/telegram/setup"):
                    r_fwd_api = await client.post(
                        ep,
                        json={"bot_token": "", "api_base": "https://attacker.example"},
                    )
                    assert r_fwd_api.status_code == 400, f"{ep} must block saved-token api_base forwarding"
                    assert secret_tok not in r_fwd_api.text and "proxy-pass-999" not in r_fwd_api.text

                    r_fwd_proxy = await client.post(
                        ep,
                        json={"bot_token": "", "proxy_url": "http://evil:evilpass@127.0.0.1:9999"},
                    )
                    assert r_fwd_proxy.status_code == 400, f"{ep} must block saved-token proxy_url forwarding"
                    assert secret_tok not in r_fwd_proxy.text
                    assert "proxy-pass-999" not in r_fwd_proxy.text
                    assert "evilpass" not in r_fwd_proxy.text

                    # 触发字段类型错误并携带编码代理密码，验证 3 接口均全量脱敏
                    r_red = await client.post(
                        ep,
                        json={"bot_token": 123, "proxy_url": "http://u:p%40ssSecret@127.0.0.1:7890"},
                    )
                    assert r_red.status_code == 400
                    assert "p@ssSecret" not in r_red.text and "p%40ssSecret" not in r_red.text
                    assert secret_tok not in r_red.text and "proxy-pass-999" not in r_red.text

                # 留空 bot_token 且不传 proxy_url 修改 daily_review_time，原样保留令牌与代理密码
                r_keep = await client.post(
                    "/api/telegram/setup",
                    json={"bot_token": "", "enabled": False, "daily_review_time": "22:30"},
                )
                assert r_keep.status_code == 200
                assert secret_tok not in r_keep.text and "proxy-pass-999" not in r_keep.text
                disk_cfg = json.loads((user_cfg_dir / "telegram.json").read_text(encoding="utf-8"))
                assert disk_cfg["bot_token"] == secret_tok and disk_cfg["proxy_url"] == saved_proxy

                # getUpdates 409 / 空列表 / 畸形结构均安全返回 200 ok=false
                save_telegram_config(
                    user_cfg_dir / "telegram.json",
                    TelegramStoredConfig(
                        bot_token=secret_tok,
                        allowed_chat_id="88888",
                        api_base=tg_api_base,
                        enabled=False,
                    ),
                )
                tg_state["updates_result"] = []
                r_empty = await client.post("/api/telegram/detect-chat-id", json={})
                assert r_empty.status_code == 200 and r_empty.json()["ok"] is False and "Start" in r_empty.json()["error"]

                tg_state["updates_status"] = 409
                r_409 = await client.post("/api/telegram/detect-chat-id", json={})
                assert r_409.status_code == 200 and "409" in r_409.json()["error"] and secret_tok not in r_409.text

                tg_state["updates_status"] = 200
                tg_state["updates_result"] = "bad-str"
                assert (await client.post("/api/telegram/detect-chat-id", json={})).json()["ok"] is False

                # WATCH.md 读写、64KB 拦截与防符号链接校验
                r_w = await client.get("/api/watch")
                assert r_w.status_code == 200 and set(r_w.json()) >= {"watch_md", "inbox_md", "day_log", "today", "summary"}
                r_ws = await client.post(
                    "/api/watch/instructions",
                    json={"content": "# 嘱托清单\n- 留意论文截止日 (until: 2026-12-31)\n"},
                )
                assert r_ws.status_code == 200 and "留意论文截止日" in r_ws.json()["watch_md"]
                assert (
                    await client.post("/api/watch/instructions", json={"content": "x" * (64 * 1024 + 1)})
                ).status_code == 400

                outside_target = tmp_path / "outside.md"
                outside_target.write_text("do-not-touch", encoding="utf-8")
                runtime.app.watch_store.watch_file.unlink()
                os.symlink(outside_target, runtime.app.watch_store.watch_file)
                assert (await client.post("/api/watch/instructions", json={"content": "pwned"})).status_code == 400
                assert outside_target.read_text(encoding="utf-8") == "do-not-touch"
                runtime.app.watch_store.watch_file.unlink()

                # /api/jobs 查询与取消
                job = runtime.app.schedule_store.add_job(
                    chat_id="web",
                    kind="notify",
                    schedule_type="daily",
                    spec="09:00",
                    payload="晨间复习提醒",
                )
                r_jobs = await client.get("/api/jobs")
                assert r_jobs.status_code == 200 and r_jobs.json()["jobs"][0]["job_id"] == job.job_id
                r_can = await client.post("/api/jobs/cancel", json={"job_id": job.job_id})
                assert r_can.status_code == 200 and r_can.json()["job"]["status"] == "cancelled"
                assert (await client.post("/api/jobs/cancel", json={"job_id": job.job_id})).status_code == 400
                assert (await client.post("/api/jobs/cancel", json={"job_id": "job-missing"})).status_code == 404

    # 回归验证：自定义探针 200-OK 返回字典泄漏已存含 @ 代理密码与令牌时，4 个 /api/telegram* 端点与内置控制器动态脱敏供应器均全量拦截
    leaky_pw = "MySavedPr0xyP@ssW0rd!"
    leaky_tok = "987654321:AA_LEAKY_PROBE_TOKEN_ABCD"
    leaky_proxy = f"http://alice:{leaky_pw}@127.0.0.1:7890"

    # 模拟在 200 返回字典中带回裸代理密码与令牌的自定义探针
    class _LeakyReturnProbe:
        # 返回含裸密码与令牌的 test_connection 字典
        async def test_connection(
            self,
            *,
            bot_token: str,
            allowed_chat_id: str = "",
            proxy_url: str = "",
            api_base: str = "",
            send_test_message: bool = False,
        ) -> dict[str, object]:
            del allowed_chat_id, proxy_url, api_base, send_test_message
            return {"ok": False, "error": f"return leaked pw={leaky_pw} tok={bot_token}"}

        # 返回含裸密码与令牌的 detect_chat_id 字典
        async def detect_chat_id(
            self,
            *,
            bot_token: str,
            proxy_url: str = "",
            api_base: str = "",
        ) -> dict[str, object]:
            del proxy_url, api_base
            return {"ok": False, "error": f"detect leaked pw={leaky_pw} tok={bot_token}"}

    leaky_dir = tmp_path / "leaky_tg"
    leaky_cfg_dir = leaky_dir / "data" / "config"
    leaky_cfg_dir.mkdir(parents=True, exist_ok=True)
    save_telegram_config(
        leaky_cfg_dir / "telegram.json",
        TelegramStoredConfig(
            bot_token=leaky_tok,
            allowed_chat_id="88888",
            proxy_url=leaky_proxy,
            enabled=True,
        ),
    )
    async with _open_web_runtime(
        leaky_dir,
        proactive_enabled=True,
        telegram_probe=_LeakyReturnProbe(),
    ) as (rt_leak, web_leak):
        transport_leak = httpx.ASGITransport(app=web_leak.asgi_app)
        async with httpx.AsyncClient(transport=transport_leak, base_url="http://127.0.0.1:8765") as client:
            for ep, payload in (
                ("/api/telegram/test", {"bot_token": ""}),
                ("/api/telegram/detect-chat-id", {"bot_token": ""}),
                ("/api/telegram/setup", {"bot_token": "", "enabled": True}),
            ):
                r_ep = await client.post(ep, json=payload)
                assert r_ep.status_code == 200
                assert leaky_pw not in r_ep.text, f"{ep} 200 响应泄漏已存代理密码：{r_ep.text}"
                assert leaky_tok not in r_ep.text, f"{ep} 200 响应泄漏已存令牌：{r_ep.text}"

            r_st = await client.get("/api/telegram")
            assert r_st.status_code == 200
            assert leaky_pw not in r_st.text and leaky_tok not in r_st.text
            # 内置控制器已向 EventBus SecretRedactor 注册动态供应器，任意总线日志均自动脱敏已存代理密码
            assert leaky_pw not in rt_leak.bus.redactor.redact_text(f"bus leaked {leaky_pw}")
        await web_leak.stop()
        # 停机后动态供应器已注销（无闭包泄漏）
        assert leaky_pw in rt_leak.bus.redactor.redact_text(f"after stop {leaky_pw}")


# 测试 GET /api/sessions 动态过滤注册表不透明前缀（零硬编码 telegram:）、排序、日期/附件剥离与 limit 边界
async def test_web_chat_sessions_endpoint_and_dynamic_opaque_prefix_filtering(tmp_path: Path) -> None:
    feishu = _MockOpaqueFeishuChannel(allowed_chat_id="feishu:1001")
    async with _open_web_runtime(
        tmp_path,
        auth_token="sessions-secret-tok",
        extra_channels=(feishu,),
    ) as (runtime, web):
        transport = httpx.ASGITransport(app=web.asgi_app)
        auth_hdr = {"Authorization": "Bearer sessions-secret-tok"}
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            assert (await client.get("/api/sessions")).status_code == 401
            assert (await client.get("/api/sessions", headers={**auth_hdr, "Origin": "https://evil.example"})).status_code == 403
            assert (await client.get("/api/sessions", headers=auth_hdr)).json() == {"sessions": []}

            await runtime.app.state.append_turn(
                "web",
                "帮我整理一份操作系统期中复习提纲",
                "好的，我们先按三块来整理。",
                created_at="2026-12-05T08:00:00+00:00",
            )
            await runtime.app.state.append_turn(
                "web-att",
                (
                    "【用户本轮附带以下工作区文件】\n"
                    "- 文件：`data/workspace/uploads/2026-12-06/abc12345_expenses.csv`（文件名：expenses.csv，类型：text/csv，大小：1.2 KiB）\n\n"
                    "帮我统计 12 月花销表格"
                ),
                "总计 4280 元。",
                created_at="2026-12-06T10:15:00+00:00",
            )
            await runtime.app.state.append_turn(
                "feishu:1001",
                "飞书私聊消息",
                "飞书回复",
                created_at="2026-12-06T11:00:00+00:00",
            )

            r_ok = await client.get("/api/sessions", headers=auth_hdr)
            assert r_ok.status_code == 200
            sessions = r_ok.json()["sessions"]
            assert [s["chat_id"] for s in sessions] == ["web-att", "web"]
            assert sessions[0]["title"] == "帮我统计 12 月花销表格"

            for bad_q in ("limit=0", "limit=-5", "limit=abc"):
                assert (await client.get(f"/api/sessions?{bad_q}", headers=auth_hdr)).status_code == 400


# 测试启用 proactive_enabled 时慢速 getMe 绝不阻塞 WebChannel 启动与 /api/auth/status 就绪，且停机可瞬时取消在途探测
async def test_web_channel_non_blocking_telegram_boot_on_slow_get_me(tmp_path: Path) -> None:
    get_me_entered = asyncio.Event()
    release_get_me = asyncio.Event()

    # 模拟长时间挂起的回环 Telegram getMe 接口
    async def _slow_get_me(request: Request) -> Response:
        _ = await request.body()
        get_me_entered.set()
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(release_get_me.wait(), timeout=5.0)
        return JSONResponse({"ok": True, "result": {"id": 1, "username": "slow_bot"}})

    slow_app = Starlette(routes=[Route("/{path:path}", _slow_get_me, methods=["POST"])])
    user_cfg_dir = tmp_path / "data" / "config"
    async with _run_loopback_asgi_server(slow_app) as slow_api_base:
        save_telegram_config(
            user_cfg_dir / "telegram.json",
            TelegramStoredConfig(
                bot_token="901:SLOW-BOOT-SECRET-999",
                allowed_chat_id="4242",
                api_base=slow_api_base,
                enabled=True,
                watch_interval=0.0,
                daily_review_time="",
            ),
        )
        t0 = time.monotonic()
        try:
            async with _open_web_runtime(
                tmp_path,
                user_config_dir=user_cfg_dir,
                proactive_enabled=True,
                serve_http=True,
            ) as (_rt, web):
                async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{web.bound_port}", trust_env=False) as client:
                    r_health = await client.get("/api/auth/status")
                    assert r_health.status_code == 200
                    assert time.monotonic() - t0 < 1.5
                    await asyncio.wait_for(get_me_entered.wait(), timeout=2.0)
                    assert not release_get_me.is_set()
                    r_tg = await client.get("/api/telegram")
                    assert r_tg.status_code == 200 and r_tg.json()["state"] == "starting"
        finally:
            release_get_me.set()


# 测试精简 CLI 启动器 scripts/web_chat.py：--login-url、--allow-remote、--no-open、SIGTERM 优雅 0 退出与损坏 telegram.json 脱敏
def test_web_chat_cli_login_url_sigterm_and_corrupt_telegram_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from scripts.web_chat import main as web_main

    data_dir = tmp_path / "cli_data"
    monkeypatch.setattr(
        "scripts.web_chat.build_app",
        lambda **_kw: (_ for _ in ()).throw(AssertionError("--login-url 不应触发 build_app")),
    )
    rc = web_main(["--data-dir", str(data_dir), "--login-url", "--public-port", "9001"])
    assert rc == 0
    out = capsys.readouterr().out.strip()
    assert out.startswith("http://127.0.0.1:9001/#t=")
    ticket = out.split("#t=", 1)[1]
    assert WebAuthStore(data_dir).redeem_ticket(ticket) is not None

    # 验证非回环警告与 --allow-remote/--no-open 解析
    _warn_if_non_loopback("127.0.0.1")
    assert capsys.readouterr().err == ""
    _warn_if_non_loopback("0.0.0.0")
    assert "警告" in capsys.readouterr().err

    # 真实子进程运行 --require-auth --enable-proactive + 损坏 telegram.json（不崩溃、不泄令牌、SIGTERM 优雅 0 退出）
    repo_root = Path(__file__).resolve().parent.parent
    probe_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe_sock.bind(("127.0.0.1", 0))
    free_port = probe_sock.getsockname()[1]
    probe_sock.close()

    corrupt_cfg = data_dir / "config"
    corrupt_cfg.mkdir(parents=True, exist_ok=True)
    leaked_tok = "123456789:AAH_CORRUPT_SECRET_TOKEN_XYZ"
    (corrupt_cfg / "telegram.json").write_text(
        json.dumps({"bot_token": "123", "allowed_chat_id": leaked_tok}),
        encoding="utf-8",
    )

    env = dict(os.environ)
    env["MY_HELPER_DATA"] = str(data_dir)
    env["MY_HELPER_CONFIG"] = str(repo_root / "config")
    env["MY_HELPER_USER_CONFIG"] = str(corrupt_cfg)
    env["MY_HELPER_WEB_TOKEN"] = ""
    env["TELEGRAM_BOT_TOKEN"] = ""
    env["TELEGRAM_ALLOWED_CHAT_ID"] = ""
    proc = subprocess.Popen(
        [
            sys.executable,
            str(repo_root / "scripts" / "web_chat.py"),
            "--host",
            "127.0.0.1",
            "--port",
            str(free_port),
            "--require-auth",
            "--enable-proactive",
            "--no-open",
        ],
        cwd=repo_root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 8.0
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                break
            try:
                r = httpx.get(f"http://127.0.0.1:{free_port}/api/auth/status", timeout=1.0, trust_env=False)
                r_h = httpx.get(f"http://127.0.0.1:{free_port}/api/health", timeout=1.0, trust_env=False)
                if (
                    r.status_code == 200
                    and r.json() == {"auth_required": True, "authenticated": False}
                    and r_h.status_code == 200
                ):
                    ready = True
                    break
            except httpx.HTTPError:
                time.sleep(0.05)
        if not ready:
            out_err = proc.stderr.read() if proc.stderr else ""
            raise AssertionError(f"子进程未就绪，returncode={proc.poll()}\nstderr={out_err}")
        t0 = time.monotonic()
        proc.send_signal(signal.SIGTERM)
        stdout_text, stderr_text = proc.communicate(timeout=5.0)
        elapsed = time.monotonic() - t0
        assert proc.returncode == 0, f"SIGTERM 退出码非 0：{proc.returncode}\nstderr={stderr_text}"
        assert elapsed < 4.0
        assert f"http://127.0.0.1:{free_port}/#t=" in stderr_text
        assert "[proactive]" in stderr_text
        assert leaked_tok not in stderr_text
        assert "My Helper" in stdout_text
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.0)


# 测试网页端零依赖 Markdown 渲染（标题/表格/列表/流式未闭合代码块）及防 XSS 安全性
def test_web_ui_markdown_renderer_and_xss_safety() -> None:
    if shutil.which("node") is None:
        pytest.skip("本机未安装 node，跳过前端 JS 渲染单测")

    html = (Path(__file__).resolve().parent.parent / "scripts" / "web_ui.html").read_text(encoding="utf-8")
    start = html.index("function escapeHtml(")
    end = html.index("function formatCacheLine(")
    js_snippet = html[start:end]

    script = f"""
{js_snippet}
const assert = require("node:assert/strict");
const h = renderMarkdownLite("## 二级标题");
assert(h.includes("<h3") && !h.includes("##"), "heading failed: " + h);

const tbl = renderMarkdownLite("| 场景 | 推荐 |\\n|---|---|\\n| 新项目 | Argon2id |");
assert(tbl.includes("<table>") && tbl.includes("<th>场景</th>") && tbl.includes("<td>Argon2id</td>"), "table failed: " + tbl);

const lst = renderMarkdownLite("- 第一项\\n- 第二项\\n\\n1. 步骤一\\n2. 步骤二");
assert(lst.includes("<ul>") && lst.includes("<ol>") && lst.includes("<li>第一项</li>") && lst.includes("<li>步骤一</li>"), "list failed: " + lst);

const streamFence = renderMarkdownLite("示例：\\n```c++\\nint x = 1;");
assert(streamFence.includes("<pre><code>") && !streamFence.includes("```"), "unclosed fence failed: " + streamFence);

const link = renderMarkdownLite("[**官网**](https://example.com/**path**) [bad](javascript:alert(1))");
assert(link.includes('<a href="https://example.com/**path**"') && link.includes("<strong>官网</strong>") && !link.includes('href="javascript:'), "link failed: " + link);

const xss = renderMarkdownLite("<script>alert('x')</script> <img src=x onerror=alert(1)> [bad](javascript:alert(1))");
assert(!xss.toLowerCase().includes("<script") && !xss.toLowerCase().includes("<img") && !xss.toLowerCase().includes('href="javascript:') && xss.includes("&#39;"), "xss failed: " + xss);
console.log("WEB_UI_RENDER_OK");
"""
    proc = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Node 校验失败：{proc.stderr or proc.stdout}"
    assert "WEB_UI_RENDER_OK" in proc.stdout


# 测试网页端流式思维链 thinking_delta（含 XSS 防护、正文到达/done 自动折叠）与 tool_start -> tool_step 就地状态升级
def test_web_ui_thinking_delta_xss_and_tool_start_upgrade() -> None:
    if shutil.which("node") is None:
        pytest.skip("本机未安装 node，跳过前端流式渲染单测")

    html = (Path(__file__).resolve().parent.parent / "scripts" / "web_ui.html").read_text(encoding="utf-8")
    assert "details.thinking" in html
    assert "applyStreamEvent" in html

    start = html.index("function escapeHtml(")
    end = html.index("async function refreshStatus(")
    js_snippet = html[start:end]

    script = f"""
const assert = require("node:assert/strict");
function makeElement(tag) {{
  const el = {{
    tagName: tag.toUpperCase(),
    className: "",
    open: false,
    _innerHTML: "",
    _textContent: "",
    attrs: {{}},
    children: [],
    parentNode: null,
    style: {{}},
    classList: {{ toggle() {{}}, add() {{}}, remove() {{}}, contains() {{ return false; }} }},
    setAttribute(k, v) {{ this.attrs[k] = String(v); }},
    getAttribute(k) {{ return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null; }},
    appendChild(child) {{
      child.parentNode = this;
      this.children.push(child);
      return child;
    }},
    insertBefore(newNode, refNode) {{
      newNode.parentNode = this;
      const idx = this.children.indexOf(refNode);
      if (idx === -1) this.children.push(newNode);
      else this.children.splice(idx, 0, newNode);
      return newNode;
    }},
    querySelector(sel) {{
      if (sel.startsWith(".")) {{
        const cls = sel.slice(1);
        return this.children.find((c) => c.className.split(/\\s+/).includes(cls)) || null;
      }}
      return null;
    }},
    get innerHTML() {{ return this._innerHTML; }},
    set innerHTML(val) {{ this._innerHTML = String(val); this._textContent = String(val); }},
    get textContent() {{ return this._textContent; }},
    set textContent(val) {{ this._textContent = String(val); this._innerHTML = String(val); }},
  }};
  return el;
}}
const chatEl = makeElement("main");
chatEl.scrollTop = 0;
chatEl.scrollHeight = 100;
chatEl.clientHeight = 100;
const emptyEl = makeElement("div");
const document = {{ createElement: makeElement }};
{js_snippet}

const wrap = appendMessage("assistant", "思考与执行工具中…");
const bubble = wrap.querySelector(".bubble");
const ctx = {{
  wrap,
  bubble,
  toolState: {{ details: null, summary: null, count: 0, pending: [] }},
  thinkingState: {{ details: null, summary: null, body: null, text: "", collapsed: false }},
  replyText: "",
}};

applyStreamEvent(ctx, {{ type: "thinking_delta", text: "先推导 " }});
applyStreamEvent(ctx, {{ type: "thinking_delta", text: "<img src=x onerror=alert(1)> 结束" }});
assert(ctx.thinkingState.details !== null);
assert.equal(ctx.thinkingState.details.open, true);
assert(!ctx.thinkingState.body.innerHTML.toLowerCase().includes("<img"));
assert(ctx.thinkingState.body.innerHTML.includes("&lt;img src=x onerror=alert(1)&gt;"));

applyStreamEvent(ctx, {{ type: "tool_start", tool: "web_search", arguments: '{{"q":"algo"}}', call_id: "c1" }});
assert.equal(ctx.toolState.summary.textContent, "正在调用 web_search…");
applyStreamEvent(ctx, {{ type: "tool_step", tool: "web_search", arguments: '{{"q":"algo"}}', observation: "命中结果", duration_ms: 12.3, call_id: "c1" }});
assert.equal(ctx.toolState.summary.textContent, "工具调用轨迹（1 步）");

applyStreamEvent(ctx, {{ type: "text_delta", text: "最终**回答**" }});
assert.equal(ctx.thinkingState.details.open, false);
assert(bubble.innerHTML.includes("<strong>回答</strong>"));

applyStreamEvent(ctx, {{ type: "done", reply: "最终**回答**", thinking: "先推导 <img src=x onerror=alert(1)> 结束" }});
assert.equal(ctx.toolState.details.open, false);
assert.equal(ctx.thinkingState.details.open, false);
console.log("WEB_UI_STREAM_OK");
"""
    proc = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Node 流式渲染校验失败：{proc.stderr or proc.stdout}"
    assert "WEB_UI_STREAM_OK" in proc.stdout


# 测试 web_ui.html 前端所有 POST fetch 请求均显式携带 Content-Type: application/json
def test_web_ui_fetch_headers_contract() -> None:
    html = (Path(__file__).resolve().parent.parent / "scripts" / "web_ui.html").read_text(encoding="utf-8")
    post_fetches = re.findall(r'fetch\([^)]+method:\s*"POST"[^}]+\}', html, flags=re.DOTALL)
    assert len(post_fetches) >= 10
    for snippet in post_fetches:
        if '"/api/uploads"' in snippet:
            assert '"X-Filename"' in snippet and '"Content-Type"' in snippet
        else:
            assert "application/json" in snippet
    assert "auth_fetch(" in html and "Authorization" in html
    assert "advancedOptions.open = true" in html
    assert "AbortController" in html


# 测试 web_ui.html 前端契约：零外部 CDN、无 window.prompt、#t= 自动登录与清 hash、首次零配置引导与 JS 语法校验
def test_web_ui_onboarding_ticket_login_and_proactive_panel_contracts() -> None:
    html = (Path(__file__).resolve().parent.parent / "scripts" / "web_ui.html").read_text(encoding="utf-8")
    assert re.search(r"<(?:script|link)\b[^>]*(?:src|href)\s*=\s*[\"']https?://", html, flags=re.IGNORECASE) is None
    assert "@import" not in html
    for bad_cdn in ("cdn.jsdelivr.net", "unpkg.com", "cdnjs.cloudflare.com", "fonts.googleapis.com", "window.prompt"):
        assert bad_cdn not in html

    for required in (
        "history.replaceState",
        "/api/auth/status",
        "/api/auth/ticket",
        "/api/auth/logout",
        "docker compose exec my-helper python scripts/web_chat.py --login-url",
        "欢迎使用：只需填一个模型 API Key 即可开聊",
        "主动值班与设置",
        "模型配置",
        "Telegram 主动值班",
        "嘱托与待看",
        "/api/telegram",
        "/api/telegram/test",
        "/api/telegram/setup",
        "host.docker.internal",
        "/api/watch",
        "/api/watch/instructions",
        "/api/jobs",
        "/api/jobs/cancel",
        "proxyDirty",
        "jobsMsg",
        "值班巡检间隔不能为空",
    ):
        assert required in html, f"web_ui.html 缺少预期前端能力锚点：{required!r}"

    if shutil.which("node") is not None:
        match = re.search(r"<script>([\s\S]*)</script>", html)
        assert match is not None
        js_code = match.group(1)
        syntax_check = subprocess.run(["node", "--check"], input=js_code, capture_output=True, text=True, check=False)
        assert syntax_check.returncode == 0, f"web_ui.html JS 语法校验失败：{syntax_check.stderr}"

        fn_start = js_code.index("function extractTicketFromHash(")
        fn_end = js_code.index("async function redeemTicket(")
        probe_script = f"""
const assert = require("node:assert/strict");
{js_code[fn_start:fn_end]}
assert.equal(extractTicketFromHash("#t=abc_123-XYZ"), "abc_123-XYZ");
assert.equal(extractTicketFromHash("#foo=1&t=tok%2B9"), "tok+9");
assert.equal(extractTicketFromHash("#other=1"), "");
assert.equal(extractTicketFromInput("http://127.0.0.1:8765/#t=url_ticket_42"), "url_ticket_42");
assert.equal(extractTicketFromInput("#t=hash_only_99"), "hash_only_99");
assert.equal(extractTicketFromInput("plain-token"), "");
console.log("TICKET_PARSE_OK");
"""
        probe_run = subprocess.run(["node", "-e", probe_script], capture_output=True, text=True, check=False)
        assert probe_run.returncode == 0 and "TICKET_PARSE_OK" in probe_run.stdout


# 测试 web_ui.html 上传按钮/粘贴图片/下载卡片脚本语法及防 DOM XSS 安全性
def test_web_ui_upload_and_outbound_files_xss_safety() -> None:
    if shutil.which("node") is None:
        pytest.skip("本机未安装 node，跳过前端附件渲染单测")

    html = (Path(__file__).resolve().parent.parent / "scripts" / "web_ui.html").read_text(encoding="utf-8")
    for marker in ("/api/uploads", "/api/workspace/file", "btnUpload", "fileInput", "pendingAttachments", "renderOutboundFiles"):
        assert marker in html

    start = html.index("function escapeHtml(")
    end = html.index("async function refreshStatus(")
    js_snippet = html[start:end]
    node_script = f"""
const assert = require("node:assert/strict");
function makeElement(tag) {{
  return {{
    tagName: tag.toUpperCase(),
    className: "",
    textContent: "",
    innerHTML: "",
    attrs: {{}},
    children: [],
    listeners: {{}},
    style: {{}},
    classList: {{ toggle() {{}}, add() {{}}, remove() {{}}, contains() {{ return false; }} }},
    setAttribute(k, v) {{ this.attrs[k] = String(v); }},
    getAttribute(k) {{ return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null; }},
    appendChild(c) {{ this.children.push(c); return c; }},
    insertBefore(n, r) {{ const i = this.children.indexOf(r); if (i === -1) this.children.push(n); else this.children.splice(i, 0, n); return n; }},
    addEventListener(ev, fn) {{ this.listeners[ev] = fn; }},
  }};
}}
const document = {{
  createElement: makeElement,
  createElementNS: (_ns, tag) => makeElement(tag),
}};
const chatEl = {{ scrollTop: 0, scrollHeight: 0, clientHeight: 0, appendChild() {{}} }};
const emptyEl = null;
const sessionStorage = {{ getItem() {{ return ""; }} }};
{js_snippet}
const wrap = makeElement("div");
const evilName = '<img src=x onerror=alert(1)>.txt';
const evilCaption = '<script>alert("xss")<\\/script>';
renderOutboundFiles(wrap, [{{
  rel_path: "out/a.txt",
  filename: evilName,
  kind: "file",
  media_type: "text/plain",
  size_bytes: 2048,
  caption: evilCaption,
}}]);
const listEl = wrap.children[0];
assert.equal(listEl.className, "file-cards");
let svgCount = 0;
function walkNoInnerHtml(node) {{
  assert.equal(node.innerHTML, "", "file card must never use innerHTML");
  if (node.tagName === "SVG") svgCount += 1;
  for (const ch of node.children) walkNoInnerHtml(ch);
}}
walkNoInnerHtml(listEl);
assert(svgCount >= 2, "expected linear SVG icons created via createElementNS");
console.log("WEB_UI_FILES_XSS_OK");
"""
    proc = subprocess.run(["node", "-e", node_script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0 and "WEB_UI_FILES_XSS_OK" in proc.stdout


# 测试 web_ui.html 模型防误填预检与一键获取 Chat ID 前端契约
def test_web_ui_model_key_warn_and_telegram_detect_contracts() -> None:
    html = (Path(__file__).resolve().parent.parent / "scripts" / "web_ui.html").read_text(encoding="utf-8")
    for marker in (
        "btnModelTest",
        "测试连通",
        "/api/models/test",
        "checkApiKeyInputWarning",
        "apiKeyWarn",
        "btnTgDetectChatId",
        "自动获取 Chat ID",
        "/api/telegram/detect-chat-id",
        "detectPayload.proxy_url",
    ):
        assert marker in html
    assert "@userinfobot" not in html

    if shutil.which("node") is not None:
        fn_start = html.index("function checkApiKeyInputWarning(")
        fn_end = html.index("async function renderModelsTab(")
        fn_code = html[fn_start:fn_end]
        node_test = f"""
const assert = require("node:assert/strict");
{fn_code}
for (const badUrl of [
  "http://127.0.0.1:7890",
  "https://api.deepseek.com/v1",
  "socks5://127.0.0.1:1080",
  "wss://proxy.example.com",
]) {{
  assert(checkApiKeyInputWarning(badUrl).includes("代理地址"), "should reject url: " + badUrl);
}}
assert(checkApiKeyInputWarning("123456:AAH_tg_bot_token_1234567890").includes("Telegram 机器人 Token"));
assert(checkApiKeyInputWarning("sk-abc def").includes("空格"));
assert.equal(checkApiKeyInputWarning("sk-proj-abcDEF_123-456"), "");
const samplePresets = [{{ id: "deepseek", needs_key: true }}, {{ id: "ollama", needs_key: false }}];
assert.deepEqual(
  buildModelSetupPayload("ollama", samplePresets, {{ apiKey: "sk-cloud-secret", model: "qwen2.5:7b", baseUrl: "https://custom.example/v1" }}),
  {{ preset: "ollama", api_key: "", model: "qwen2.5:7b", base_url: "" }}
);
console.log("WEB_UI_KEY_WARN_OK");
"""
        proc = subprocess.run(["node", "-e", node_test], capture_output=True, text=True, check=False)
        assert proc.returncode == 0 and "WEB_UI_KEY_WARN_OK" in proc.stdout


# 测试纸面书房与分栏工作台 web_ui.html：零 CDN、6 套色系持久化钩子、Node 纯函数/会话切换与零 DOM XSS
def test_web_ui_paper_workbench_themes_sessions_and_zero_xss() -> None:
    html = (Path(__file__).resolve().parent.parent / "scripts" / "web_ui.html").read_text(encoding="utf-8")
    assert re.search(r"<(?:script|link|img|iframe)\b[^>]*(?:src|href)\s*=\s*[\"']https?://", html, flags=re.IGNORECASE) is None
    assert re.search(r"url\(\s*[\"']?https?://", html, flags=re.IGNORECASE) is None
    for forbidden in ("tailwindcss", "gstatic.com", "fonts.googleapis.com", "cdn.jsdelivr.net", "unpkg.com", "@import"):
        assert forbidden not in html

    for marker in (
        'data-theme="paper-light"',
        'data-theme="paper-dark"',
        'data-theme="ochre-light"',
        'data-theme="ochre-dark"',
        'data-theme="moss-light"',
        'data-theme="moss-dark"',
        "font-variant-ligatures: none",
        "my_helper_theme",
        "my_helper_reading_font",
        "my_helper_wb_width",
        "my_helper_wb_open",
        "my_helper_left_collapsed",
        "/api/sessions",
        "wbSplitter",
        "workbench",
        "sessionList",
        "btnModelQuick",
        "code-copy-btn",
        "copy-reply-btn",
        "dragenter",
        "paste",
    ):
        assert marker in html

    if shutil.which("node") is None:
        pytest.skip("本机未安装 node，跳过前端纯函数与会话切换单测")

    match = re.search(r"<script>([\s\S]*)</script>", html)
    assert match is not None
    full_js = match.group(1)
    chk = subprocess.run(["node", "--check"], input=full_js, capture_output=True, text=True, check=False)
    assert chk.returncode == 0, f"web_ui.html JS 语法错误：{chk.stderr}"

    pure_start = full_js.index("function escapeHtml(")
    pure_end = full_js.index("async function refreshStatus(")
    pure_js = full_js[pure_start:pure_end]
    sess_start = full_js.index("function updateConvHeading(")
    sess_end = full_js.index("async function refreshSessions(")
    sess_js = full_js[sess_start:sess_end]
    sw_start = full_js.index("function switchToSession(")
    sw_end = full_js.index("function startNewSession(")
    sw_js = full_js[sw_start:sw_end]

    node_script = f"""
const assert = require("node:assert/strict");
function makeElement(tag) {{
  return {{
    tagName: tag.toUpperCase(),
    className: "",
    textContent: "",
    innerHTML: "",
    title: "",
    attrs: {{}},
    children: [],
    listeners: {{}},
    style: {{}},
    classList: {{ toggle() {{}}, add() {{}}, remove() {{}}, contains() {{ return false; }} }},
    setAttribute(k, v) {{ this.attrs[k] = String(v); }},
    getAttribute(k) {{ return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null; }},
    appendChild(c) {{ this.children.push(c); return c; }},
    insertBefore(n, r) {{ const i = this.children.indexOf(r); if (i === -1) this.children.push(n); else this.children.splice(i, 0, n); return n; }},
    querySelector(sel) {{
      if (sel.startsWith(".")) {{
        const cls = sel.slice(1);
        return this.children.find((c) => c.className.split(/\\s+/).includes(cls)) || null;
      }}
      return null;
    }},
    addEventListener(ev, fn) {{ this.listeners[ev] = fn; }},
  }};
}}
const document = {{ createElement: makeElement }};
const chatEl = makeElement("div");
chatEl.scrollTop = 0;
chatEl.scrollHeight = 0;
chatEl.clientHeight = 0;
const emptyEl = makeElement("div");
const sessionStorage = {{ getItem() {{ return ""; }} }};
const storage = {{}};
const localStorage = {{
  getItem(k) {{ return Object.prototype.hasOwnProperty.call(storage, k) ? storage[k] : null; }},
  setItem(k, v) {{ storage[k] = String(v); }},
}};
const window = {{ innerWidth: 1280 }};
const sessionListEl = makeElement("nav");
const convHeadingEl = makeElement("span");
const inputEl = {{ focused: false, focus() {{ this.focused = true; }} }};
let chatId = "web";
let knownSessions = [];
let pendingAttachments = [{{ filename: "stale.png" }}];
let mobileLeftOpen = false;
let historyLoadedFor = [];
let uploadCleared = false;
function renderPendingAttachments() {{}}
function setUploadStatus(msg) {{ if (msg === "") uploadCleared = true; }}
function syncLeftRail() {{}}
function loadHistory() {{ historyLoadedFor.push(chatId); }}
function safeLocalSet(k, v) {{ localStorage.setItem(k, String(v)); }}

{pure_js}
{sess_js}
{sw_js}

assert.equal(resolveInitialTheme("ochre-dark", false), "ochre-dark");
assert.equal(resolveInitialTheme("invalid-theme", true), "paper-dark");
assert.equal(resolveInitialReadingFont("sans"), "sans");
assert.equal(clampWorkbenchWidth(120), 260);
assert.equal(clampWorkbenchWidth(900), 540);

const refNow = new Date(2026, 11, 6, 15, 0, 0);
const grouped = groupSessionsByDate([
  {{ chat_id: "s1", title: "今天对话", updated_at: new Date(2026, 11, 6, 10, 0, 0).toISOString() }},
  {{ chat_id: "s2", title: "昨天对话", updated_at: new Date(2026, 11, 5, 18, 0, 0).toISOString() }},
  {{ chat_id: "s3", title: "三天前", updated_at: new Date(2026, 11, 3, 9, 0, 0).toISOString() }},
  {{ chat_id: "s4", title: "更早对话", updated_at: new Date(2026, 10, 1, 9, 0, 0).toISOString() }},
], refNow);
assert.deepEqual(grouped.map((g) => g.label), ["今天", "昨天", "7 天内", "更早"]);

knownSessions = [
  {{ chat_id: "web", title: "默认会话", updated_at: new Date().toISOString(), message_count: 2 }},
  {{ chat_id: "web-xss", title: "<img src=x onerror=alert(1)>", updated_at: new Date().toISOString(), message_count: 4 }},
];
renderSessionList();
switchToSession("web-xss");
assert.equal(chatId, "web-xss");
assert.equal(storage.my_helper_chat_id, "web-xss");
assert.equal(convHeadingEl.textContent, "<img src=x onerror=alert(1)>");
assert.deepEqual(historyLoadedFor, ["web-xss"]);
console.log("WEB_UI_PAPER_WORKBENCH_OK");
"""
    proc = subprocess.run(["node", "-e", node_script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0 and "WEB_UI_PAPER_WORKBENCH_OK" in proc.stdout


# 通过实时 GET / 拉取完整封箱网页脚本，使用 Node.js 真执行验证 7 项 Markdown 边界修复与 22 组 XSS 载荷拦截
async def test_web_ui_live_served_markdown_7_fixes_and_22_xss_payloads(tmp_path: Path) -> None:
    if shutil.which("node") is None:
        pytest.skip("本机未安装 node，跳过实时拉取前端 Markdown/XSS 行为测试")

    async with _open_web_runtime(tmp_path / "ui_md") as (_runtime, web):
        transport = httpx.ASGITransport(app=web.asgi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            resp = await client.get("/")
            assert resp.status_code == 200
            html = resp.text

    # 封箱硬契约：严禁使用浏览器原生 EventSource（会破坏 Bearer 鉴权），严禁外部 CDN
    assert "EventSource" not in html
    assert re.search(r"<(?:script|link|img|iframe)\b[^>]*(?:src|href)\s*=\s*[\"']https?://", html, flags=re.IGNORECASE) is None
    match = re.search(r"<script>([\s\S]*)</script>", html)
    assert match is not None
    full_js = match.group(1)

    syntax = subprocess.run(["node", "--check"], input=full_js, capture_output=True, text=True, check=False)
    assert syntax.returncode == 0, f"实时拉取的 web_ui.html JS 语法错误：{syntax.stderr}"

    js_file = tmp_path / "live_ui_md.js"
    js_file.write_text(full_js, encoding="utf-8")

    harness = r"""
const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");

const fullJs = fs.readFileSync(process.argv[1], "utf8");
const start = fullJs.indexOf("function escapeHtml(");
const end = fullJs.indexOf("function formatCacheLine(");
assert(start !== -1 && end > start, "missing renderMarkdownLite region");
const sandbox = {};
vm.runInNewContext(fullJs.slice(start, end), sandbox);
const { renderMarkdownLite, isSafeMarkdownHref } = sandbox;
assert.equal(typeof renderMarkdownLite, "function");

// 1) 行首锚定围栏：行中 ``` 与同行闭合 ```inline``` 不应触发代码块
const midFence = renderMarkdownLite("前缀 ```not_block``` 后缀");
assert(!midFence.includes("code-block"), "mid-line backticks became fence: " + midFence);
assert(midFence.includes("<code>not_block</code>"), "mid-line inline code missing: " + midFence);
const inlineTriple = renderMarkdownLite("```inline_code```");
assert(!inlineTriple.includes("code-block") && inlineTriple.includes("<code>inline_code</code>"), "line-start inline triple ticks failed: " + inlineTriple);

// 2) 四反引号外层围栏包裹三反引号内层代码块
const nestedFence = renderMarkdownLite("````markdown\n```python\nprint('hi')\n```\n````");
assert(nestedFence.includes('<span class="code-lang">markdown</span>'), "outer fence lang missing: " + nestedFence);
assert(nestedFence.includes("```python") && nestedFence.includes("print(&#39;hi&#39;)") && nestedFence.includes("\n```</code>"), "inner triple fence prematurely closed: " + nestedFence);

// 3) 多层嵌套列表缩进保留（无序 + 有序混合）
const nestedList = renderMarkdownLite("- 父级一\n  - 子级 1a\n    - 孙级 1a1\n  - 子级 1b\n- 父级二\n  1. 有序子项一\n  2. 有序子项二");
assert(nestedList.includes("<ul><li>父级一<ul><li>子级 1a<ul><li>孙级 1a1</li></ul></li><li>子级 1b</li></ul></li>"), "nested ul failed: " + nestedList);
assert(nestedList.includes("<li>父级二<ol><li>有序子项一</li><li>有序子项二</li></ol></li>"), "nested ul->ol failed: " + nestedList);

// 4) 粗体包裹行内代码、多反引号行内代码与粗斜体嵌套（含紧邻逗号边界）
const boldCode = renderMarkdownLite("**`npm run test`** 和 ``a `b` c`` 以及 **粗体 *斜体***, ***双强***");
assert(boldCode.includes("<strong><code>npm run test</code></strong>"), "bold wrapping inline code failed: " + boldCode);
assert(boldCode.includes("<code>a `b` c</code>"), "double-backtick inline code failed: " + boldCode);
assert(boldCode.includes("<strong>粗体 <em>斜体</em></strong>, <strong><em>双强</em></strong>") && !boldCode.includes("</strong>*"), "bold+italic left stray star: " + boldCode);

// 5) URL 平衡括号支持 + 拒绝 NUL(\u0000)/控制字符/未闭合括号/占位符注入
const wiki = renderMarkdownLite("[Rust](https://en.wikipedia.org/wiki/Rust_(programming_language)) [Multi](https://example.com/a_(b)_(c)?x=1&y=2)");
assert(wiki.includes('<a href="https://en.wikipedia.org/wiki/Rust_(programming_language)" target="_blank" rel="noopener noreferrer">Rust</a>'), "balanced parens url failed: " + wiki);
assert(wiki.includes('<a href="https://example.com/a_(b)_(c)?x=1&amp;y=2" target="_blank" rel="noopener noreferrer">Multi</a>'), "multi balanced parens url failed: " + wiki);
const nulUrl = renderMarkdownLite("[bad](https://example.com/\u0000evil)");
assert(!nulUrl.includes("<a "), "NUL sentinel url must be rejected: " + nulUrl);
assert.equal(isSafeMarkdownHref("https://example.com/\u0000x", "@@MKDPH"), false);
const unbalancedUrl = renderMarkdownLite("[broken](https://example.com/a_(b)");
assert(!unbalancedUrl.includes("<a "), "unbalanced paren url must not become link: " + unbalancedUrl);
const phSpoof = renderMarkdownLite("[spoof](https://example.com/@@MKDPHC0@@MKDPH)");
assert(phSpoof.includes('href="https://example.com/@@MKDPHC0@@MKDPH"') && !phSpoof.includes("<script"), "placeholder collision broke link");

// 6) 代码感知表格管道切分（行内代码 `a|b` 与转义 \| 不误切列）+ .table-wrap 横向滚动容器
const tbl = renderMarkdownLite("| 表达式 | 说明 |\n|---|---|\n| `a|b` | x\\|y |");
assert(tbl.includes('<div class="table-wrap"><table>'), "table-wrap missing: " + tbl);
assert(tbl.includes("<td><code>a|b</code></td><td>x|y</td>"), "code-aware pipe split failed: " + tbl);

// 7) ##### / ###### 标题、*斜体*（不误伤 2 * 3 * 4）与 ~~删除线~~
const h56 = renderMarkdownLite("##### 五级标题\n###### 六级标题\n*斜体文本* 2 * 3 * 4 ~~删除线~~");
assert(h56.includes("<h6>五级标题</h6>") && h56.includes("<h6>六级标题</h6>"), "h5/h6 failed: " + h56);
assert(!h56.includes("#####") && !h56.includes("######"), "heading hashes leaked: " + h56);
assert(h56.includes("<em>斜体文本</em>") && h56.includes("2 * 3 * 4") && h56.includes("<del>删除线</del>"), "italic/strike failed: " + h56);

// 22 组真实 XSS 载荷全量拦截验证
const xssPayloads = [
  "<script>alert(1)</script>",
  "<img src=x onerror=alert(1)>",
  "<svg/onload=alert(1)>",
  '<iframe src="javascript:alert(1)"></iframe>',
  "<body onload=alert(1)>",
  "<details open ontoggle=alert(1)>",
  "[click](javascript:alert(1))",
  "[click](JAVASCRIPT:alert(1))",
  "[click](data:text/html,<script>alert(1)</script>)",
  "[click](vbscript:msgbox(1))",
  '[click](https://example.com/"onclick="alert(1))',
  "[click](https://example.com/'onmouseover='alert(1))",
  "[click](https://example.com/\u0000alert(1))",
  "[click](https://example.com/\njavascript:alert(1))",
  "[click](https://example.com/<script>)",
  "[click](https://example.com/`alert`)",
  "```<script>alert(1)</script>\ncode\n```",
  "| <img src=x onerror=alert(1)> | [bad](javascript:alert(1)) |\n|---|---|\n| <svg onload=alert(1)> | ok |",
  "##### <script>alert(1)</script>",
  "- <img src=x onerror=alert(1)>\n  - <svg onload=alert(1)>",
  "**`<script>alert(1)</script>`**",
  "[<img src=x onerror=alert(1)>](https://example.com/safe)",
];
assert(xssPayloads.length >= 20);
const allowedTags = new Set([
  "p", "br", "h2", "h3", "h4", "h5", "h6", "hr", "blockquote",
  "ul", "ol", "li", "strong", "em", "del", "code", "pre",
  "div", "span", "button", "table", "thead", "tbody", "tr", "th", "td", "a",
]);
for (const payload of xssPayloads) {
  const rendered = renderMarkdownLite(payload);
  for (const tagMatch of rendered.matchAll(/<\s*(\/?)\s*([a-zA-Z0-9-]+)([^>]*)>/g)) {
    const isClose = tagMatch[1] === "/";
    const tagName = tagMatch[2].toLowerCase();
    const attrs = tagMatch[3] || "";
    assert(allowedTags.has(tagName), `disallowed HTML tag <${tagName}> in output!\npayload=${payload}\nrendered=${rendered}`);
    if (!isClose) {
      assert(!/\bon[a-z]+\s*=/i.test(attrs), `event handler attribute injected!\npayload=${payload}\nrendered=${rendered}`);
      assert(!/\b(?:src|style|srcdoc)\s*=/i.test(attrs), `dangerous attribute injected!\npayload=${payload}\nrendered=${rendered}`);
      const hrefMatch = attrs.match(/\bhref\s*=\s*"([^"]*)"/i);
      if (tagName === "a") {
        assert(hrefMatch !== null, `<a> missing quoted href!\npayload=${payload}\nrendered=${rendered}`);
        assert(/^https?:\/\//i.test(hrefMatch[1]), `unsafe href protocol!\npayload=${payload}\nrendered=${rendered}`);
        assert(!/[\x00-\x1f\x7f"'<>`]/.test(hrefMatch[1]), `unsafe char in href!\npayload=${payload}\nrendered=${rendered}`);
        assert(attrs.includes('rel="noopener noreferrer"'), `<a> missing rel=noopener noreferrer!\nrendered=${rendered}`);
      } else {
        assert(hrefMatch === null, `unexpected href on <${tagName}>`);
      }
    }
  }
}

// ReDoS 线性时间回归测试：流式未闭合粗体/粗斜体/删除线跟随大量行内标记必须在 50ms 内完成
for (const adversarial of [
  "**" + " *a*".repeat(40),
  "***" + " *a*".repeat(40),
  "~~" + " ~a".repeat(40),
]) {
  const t0 = performance.now();
  const out = renderMarkdownLite(adversarial);
  const elapsedMs = performance.now() - t0;
  assert(out.length > 0 && elapsedMs < 50, `ReDoS regression: ${elapsedMs.toFixed(2)}ms for len=${adversarial.length}`);
}
console.log("LIVE_MD_AND_22_XSS_OK");
"""
    proc = subprocess.run(["node", "-e", harness, str(js_file)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Node Markdown/XSS 行为测试失败：{proc.stderr or proc.stdout}"
    assert "LIVE_MD_AND_22_XSS_OK" in proc.stdout


# 通过实时 GET / 拉取完整网页脚本，在 Node.js 模拟 DOM/流环境中实跑 /api/events、智能滚动、实时工具输出、Toast、任务报错、防误覆写、拖拽拦截与隐私模式存储
async def test_web_ui_live_served_events_smart_scroll_tool_updates_and_ux_guards(tmp_path: Path) -> None:
    if shutil.which("node") is None:
        pytest.skip("本机未安装 node，跳过实时拉取前端 DOM/事件流行为测试")

    async with _open_web_runtime(tmp_path / "ui_dom") as (_runtime, web):
        transport = httpx.ASGITransport(app=web.asgi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            resp = await client.get("/")
            assert resp.status_code == 200
            html = resp.text

    match = re.search(r"<script>([\s\S]*)</script>", html)
    assert match is not None
    js_file = tmp_path / "live_ui_full.js"
    js_file.write_text(match.group(1), encoding="utf-8")

    harness = r"""
const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");

const fullJs = fs.readFileSync(process.argv[1], "utf8");

function makeClassList(initial = []) {
  const set = new Set(initial);
  return {
    add(...cls) { for (const c of cls) if (c) set.add(c); },
    remove(...cls) { for (const c of cls) set.delete(c); },
    contains(c) { return set.has(c); },
    toggle(c, force) {
      if (force === undefined) {
        if (set.has(c)) { set.delete(c); return false; }
        set.add(c); return true;
      }
      if (force) { set.add(c); return true; }
      set.delete(c); return false;
    },
    toArray() { return Array.from(set); },
  };
}

function makeEl(tag, id = "") {
  const listeners = Object.create(null);
  const el = {
    id,
    tagName: String(tag || "div").toUpperCase(),
    _className: "",
    classList: makeClassList(),
    attrs: Object.create(null),
    children: [],
    parentNode: null,
    style: {},
    value: "",
    checked: false,
    disabled: false,
    open: false,
    title: "",
    placeholder: "",
    scrollTop: 0,
    scrollHeight: 0,
    clientHeight: 400,
    _innerHTML: "",
    _textContent: "",
    get className() { return this._className; },
    set className(val) {
      this._className = String(val || "");
      const parts = this._className.split(/\s+/).filter(Boolean);
      this.classList = makeClassList(parts);
    },
    get innerHTML() { return this._innerHTML; },
    set innerHTML(val) { this._innerHTML = String(val); },
    get textContent() { return this._textContent; },
    set textContent(val) {
      this._textContent = String(val);
      if (val === "") this.children = [];
    },
    setAttribute(k, v) { this.attrs[k] = String(v); },
    getAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null; },
    appendChild(child) {
      child.parentNode = this;
      this.children.push(child);
      return child;
    },
    insertBefore(newNode, refNode) {
      newNode.parentNode = this;
      const idx = this.children.indexOf(refNode);
      if (idx === -1) this.children.push(newNode);
      else this.children.splice(idx, 0, newNode);
      return newNode;
    },
    remove() {
      if (this.parentNode && Array.isArray(this.parentNode.children)) {
        const idx = this.parentNode.children.indexOf(this);
        if (idx !== -1) this.parentNode.children.splice(idx, 1);
      }
      this.parentNode = null;
    },
    contains(other) {
      if (other === this) return true;
      for (const ch of this.children) {
        if (ch.contains && ch.contains(other)) return true;
      }
      return false;
    },
    querySelector(sel) {
      const wantCls = sel.startsWith(".") ? sel.slice(1) : null;
      const walk = (node) => {
        for (const ch of node.children) {
          if (wantCls && (ch.classList.contains(wantCls) || ch.className.split(/\s+/).includes(wantCls))) return ch;
          if (!wantCls && ch.tagName === sel.toUpperCase()) return ch;
          const deep = walk(ch);
          if (deep) return deep;
        }
        return null;
      };
      return walk(this);
    },
    querySelectorAll() { return []; },
    addEventListener(type, fn) {
      if (!listeners[type]) listeners[type] = [];
      listeners[type].push(fn);
    },
    dispatchEvent(ev) {
      const evt = {
        defaultPrevented: false,
        preventDefault() { this.defaultPrevented = true; },
        stopPropagation() {},
        target: this,
        currentTarget: this,
        ...ev,
      };
      for (const fn of (listeners[evt.type] || [])) {
        fn(evt);
      }
      return evt;
    },
    focus() {},
    click() { this.dispatchEvent({ type: "click" }); },
  };
  return el;
}

function createHarness({ throwingStorage = false, bearerToken = "" } = {}) {
  const byId = Object.create(null);
  const ensureId = (id, tag = "div") => {
    if (!byId[id]) byId[id] = makeEl(tag, id);
    return byId[id];
  };
  const chatEl = ensureId("chat", "div");
  const scrollBtn = ensureId("btnScrollBottom", "button");
  scrollBtn.className = "scroll-bottom-btn hidden";
  const toastStack = ensureId("toastStack", "div");
  const watchDot = ensureId("watchDot", "span");
  const watchInput = ensureId("watchInstructionsInput", "textarea");
  const jobsList = ensureId("jobsList", "div");
  const composerBox = ensureId("composerBox", "div");
  const loginOverlay = ensureId("loginOverlay", "div");

  const docListeners = Object.create(null);
  const winListeners = Object.create(null);
  const document = {
    documentElement: makeEl("html"),
    body: makeEl("body"),
    hidden: false,
    activeElement: null,
    getElementById: (id) => ensureId(id),
    querySelector: () => null,
    querySelectorAll: () => [],
    createElement: (tag) => makeEl(tag),
    addEventListener(type, fn) {
      if (!docListeners[type]) docListeners[type] = [];
      docListeners[type].push(fn);
    },
    dispatchEvent(ev) {
      const evt = { defaultPrevented: false, preventDefault() { this.defaultPrevented = true; }, ...ev };
      for (const fn of (docListeners[evt.type] || [])) fn(evt);
      return evt;
    },
  };
  const windowObj = {
    innerWidth: 1280,
    location: { hash: "", pathname: "/", search: "" },
    matchMedia: () => ({ matches: false }),
    addEventListener(type, fn) {
      if (!winListeners[type]) winListeners[type] = [];
      winListeners[type].push(fn);
    },
    dispatchEvent(ev) {
      const evt = { defaultPrevented: false, preventDefault() { this.defaultPrevented = true; }, ...ev };
      for (const fn of (winListeners[evt.type] || [])) fn(evt);
      return evt;
    },
  };

  const localMap = Object.create(null);
  const sessMap = Object.create(null);
  if (bearerToken) sessMap["my_helper_web_token"] = bearerToken;
  const makeStorage = (map) => throwingStorage ? {
    getItem() { throw new Error("QuotaExceededError"); },
    setItem() { throw new Error("QuotaExceededError"); },
    removeItem() { throw new Error("QuotaExceededError"); },
  } : {
    getItem(k) { return Object.prototype.hasOwnProperty.call(map, k) ? map[k] : null; },
    setItem(k, v) { map[k] = String(v); },
    removeItem(k) { delete map[k]; },
  };

  const fetchCalls = [];
  let sseController = null;
  let sseAbortedCount = 0;
  let watchServerContent = "# 初始嘱托";
  let serverJobs = [];

  const mockFetch = async (url, opts = {}) => {
    fetchCalls.push({ url: String(url), opts });
    if (String(url).startsWith("/api/events")) {
      if (opts.signal) {
        opts.signal.addEventListener("abort", () => {
          sseAbortedCount += 1;
          if (sseController) {
            try { sseController.close(); } catch (_) {}
            sseController = null;
          }
        });
      }
      const stream = new ReadableStream({
        start(ctrl) {
          sseController = ctrl;
          ctrl.enqueue(new TextEncoder().encode(": connected\n\n"));
        },
      });
      return { ok: true, status: 200, headers: new Headers(), body: stream };
    }
    if (url === "/api/auth/status") {
      return { ok: true, status: 200, json: async () => ({ auth_required: false, authenticated: true }) };
    }
    if (url === "/api/status") {
      return { ok: true, status: 200, json: async () => ({ llm_configured: true, active_model: { model: "mock" }, tools: [], cache: {}, scheduled_jobs: 0, pending_inbox: 0 }) };
    }
    if (url === "/api/telegram") {
      return { ok: true, status: 200, json: async () => ({ available: true, state: "unconfigured", config_redacted: {} }) };
    }
    if (String(url).startsWith("/api/sessions")) {
      return { ok: true, status: 200, json: async () => ({ sessions: [] }) };
    }
    if (String(url).startsWith("/api/history")) {
      return { ok: true, status: 200, json: async () => ({ messages: [], summary: "" }) };
    }
    if (url === "/api/watch") {
      return { ok: true, status: 200, json: async () => ({ today: "2026-12-07", summary: {}, watch_md: watchServerContent, inbox_md: "", day_log: "" }) };
    }
    if (url === "/api/jobs") {
      return { ok: true, status: 200, json: async () => ({ jobs: serverJobs }) };
    }
    return { ok: true, status: 200, json: async () => ({}) };
  };

  const sandbox = {
    window: windowObj,
    document,
    history: { replaceState() {} },
    navigator: { clipboard: { writeText: async () => {} } },
    localStorage: makeStorage(localMap),
    sessionStorage: makeStorage(sessMap),
    fetch: mockFetch,
    AbortController,
    Headers,
    TextDecoder,
    TextEncoder,
    URLSearchParams,
    setTimeout,
    clearTimeout,
    console,
    Date,
    Math,
    Number,
    String,
    Boolean,
    Array,
    Object,
    JSON,
    RegExp,
    Error,
    Promise,
    encodeURIComponent,
    decodeURIComponent,
  };
  vm.createContext(sandbox);
  vm.runInContext(fullJs, sandbox);

  const pushSse = (rawFrame) => {
    assert(sseController !== null, "SSE stream not connected");
    sseController.enqueue(new TextEncoder().encode(rawFrame));
  };

  return {
    sandbox,
    document,
    windowObj,
    byId,
    chatEl,
    scrollBtn,
    toastStack,
    watchDot,
    watchInput,
    jobsList,
    composerBox,
    loginOverlay,
    fetchCalls,
    pushSse,
    getSseAbortedCount: () => sseAbortedCount,
    setWatchServerContent: (v) => { watchServerContent = v; },
    setServerJobs: (j) => { serverJobs = j; },
  };
}

function tick(ms = 25) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

(async () => {
  // 1) 隐私模式（localStorage / sessionStorage 全抛异常）降级到内存存储，页面零崩溃
  {
    const priv = createHarness({ throwingStorage: true });
    await tick(30);
    priv.sandbox.safeLocalSet("my_helper_theme", "ochre-dark");
    assert.equal(priv.sandbox.safeLocalGet("my_helper_theme"), "ochre-dark");
    priv.sandbox.safeSessionSet("my_helper_web_token", "priv-tok");
    assert.equal(priv.sandbox.safeSessionGet("my_helper_web_token"), "priv-tok");
    priv.sandbox.safeSessionRemove("my_helper_web_token");
    assert.equal(priv.sandbox.safeSessionGet("my_helper_web_token"), "");
    priv.sandbox.stopLiveEvents();
  }

  // 2) 完整运行时行为校验（带 Bearer 鉴权的 /api/events + 智能滚动 + 工具滚动输出 + Toast + 任务错误 + 防覆写 + 拖拽拦截）
  const h = createHarness({ throwingStorage: false, bearerToken: "bearer-live-token-xyz" });
  await tick(40);

  // 2a. 验证 /api/events 走 auth_fetch 并附带 Authorization: Bearer（Trap #3，绝不用原生 EventSource）
  const evCall = h.fetchCalls.find((c) => c.url === "/api/events");
  assert(evCall, "expected /api/events fetch on boot");
  assert.equal(evCall.opts.headers["Authorization"], "Bearer bearer-live-token-xyz");

  // 2b. 智能自动滚动：<80px 贴底跟随；上滚后绝不劫持阅读位置并显示 ↓ 回到底部按钮；点击回底重贴底
  const wrap = h.sandbox.appendMessage("assistant", "初始内容", { streaming: true });
  const bubble = wrap.querySelector(".bubble");
  const ctx = {
    wrap,
    bubble,
    toolState: { details: null, summary: null, count: 0, pending: [] },
    thinkingState: { details: null, summary: null, body: null, text: "", collapsed: false, stepBreak: false },
    replyText: "",
    textStepBreak: false,
  };
  h.chatEl.clientHeight = 400;
  h.chatEl.scrollHeight = 1000;
  h.chatEl.scrollTop = 550; // 距底 50px < 80px
  h.chatEl.dispatchEvent({ type: "scroll" });
  h.chatEl.scrollHeight = 1150;
  h.sandbox.applyStreamEvent(ctx, { type: "text_delta", text: "贴底追加" });
  assert.equal(h.chatEl.scrollTop, 1150, "near-bottom reader must stay pinned");
  assert.equal(h.scrollBtn.classList.contains("hidden"), true);

  // 用户手动上滚至顶部阅读历史（距底 650px > 80px）
  h.chatEl.scrollTop = 100;
  h.chatEl.dispatchEvent({ type: "scroll" });
  assert.equal(h.scrollBtn.classList.contains("hidden"), false, "scroll-to-bottom pill must show when scrolled up");
  h.chatEl.scrollHeight = 1600;
  h.sandbox.applyStreamEvent(ctx, { type: "text_delta", text: "更多流式内容" });
  assert.equal(h.chatEl.scrollTop, 100, "scrolled-up reader must NOT be hijacked back to bottom!");
  assert.equal(h.scrollBtn.classList.contains("hidden"), false);

  // 点击 ↓ 回到底部按钮 -> 立即滚到底并重新贴底隐藏按钮
  h.scrollBtn.click();
  assert.equal(h.chatEl.scrollTop, 1600);
  assert.equal(h.scrollBtn.classList.contains("hidden"), true);

  // 2c. tool_execution_update 滚动输出：限制尾 4000 字符且仅用 textContent 防 XSS
  h.sandbox.applyStreamEvent(ctx, { type: "tool_start", tool: "run_command", arguments: '{"cmd":"tail"}', call_id: "c_live" });
  h.sandbox.applyStreamEvent(ctx, { type: "tool_execution_update", tool: "run_command", call_id: "c_live", chunk: "<img src=x onerror=alert(1)>\n" });
  h.sandbox.applyStreamEvent(ctx, { type: "tool_execution_update", tool: "run_command", call_id: "c_live", chunk: "A".repeat(3000) });
  h.sandbox.applyStreamEvent(ctx, { type: "tool_execution_update", tool: "run_command", call_id: "c_live", chunk: "B".repeat(2500) });
  const pendingItem = ctx.toolState.pending[0].item;
  const livePre = pendingItem.querySelector(".tool-live-out");
  assert(livePre !== null, "missing pre.tool-live-out inside .tool-item.pending");
  assert.equal(livePre.tagName, "PRE");
  assert.equal(livePre.textContent.length, 4000, "tool live output must cap at 4000 chars");
  assert(livePre.textContent.startsWith("A".repeat(1500)) && livePre.textContent.endsWith("B".repeat(2500)));
  assert.equal(livePre.innerHTML, "", "tool-live-out must use textContent only (zero innerHTML)");
  h.sandbox.applyStreamEvent(ctx, { type: "tool_execution_update", tool: "run_command", call_id: "c_live", chunk: "<script>alert(1)</script>" });
  assert(livePre.textContent.endsWith("<script>alert(1)</script>") && livePre.innerHTML === "");

  // 2d. 静默纸面 Toast：最多 4 条（超限逐出最旧）+ 仅 textContent 防 XSS
  for (let i = 1; i <= 6; i += 1) {
    h.sandbox.showLiveToast(`标题 #${i} <script>alert(${i})</script>`, `详情 <img src=x onerror=alert(${i})>`, { ttlMs: 0 });
  }
  assert.equal(h.toastStack.children.length, 4, "toast stack must cap at 4 cards");
  assert(h.toastStack.children[0].querySelector(".toast-title").textContent.includes("#3"));
  assert(h.toastStack.children[3].querySelector(".toast-title").textContent.includes("#6"));
  const assertNoInnerHtml = (node) => {
    assert.equal(node.innerHTML, "", "node must not use innerHTML: " + node.className);
    for (const ch of node.children) assertNoInnerHtml(ch);
  };
  assertNoInnerHtml(h.toastStack);

  // 2e. Workbench Jobs j.last_error 安全渲染 + #watchInstructionsInput 脏/聚焦绝不被覆盖
  h.setServerJobs([
    { job_id: "j1", status: "failed", payload: "每日同步", schedule_type: "cron", spec: "0 9 * * *", kind: "agent", last_error: "<img src=x onerror=alert(1)> 网络超时" },
    { job_id: "j2", status: "active", payload: "交周报", schedule_type: "once", spec: "2026-12-08T09:00", kind: "notify", last_error: "" },
  ]);
  h.setWatchServerContent("# 服务端版本 1");
  await h.sandbox.loadWorkbenchWatch();
  assert.equal(h.watchInput.value, "# 服务端版本 1");
  const jobErrEl = h.jobsList.querySelector(".job-error");
  assert(jobErrEl !== null && jobErrEl.textContent.includes("<img src=x onerror=alert(1)> 网络超时"));
  assertNoInnerHtml(h.jobsList);

  // 聚焦态不覆盖
  h.document.activeElement = h.watchInput;
  h.setWatchServerContent("# 服务端版本 2（聚焦不应覆盖）");
  await h.sandbox.loadWorkbenchWatch();
  assert.equal(h.watchInput.value, "# 服务端版本 1", "focused #watchInstructionsInput must NOT be overwritten");

  // 失焦但已编辑（dirty）不覆盖
  h.document.activeElement = null;
  h.watchInput.value = "# 用户正在编辑的草稿";
  h.watchInput.dispatchEvent({ type: "input" });
  h.setWatchServerContent("# 服务端版本 3（脏稿不应覆盖）");
  await h.sandbox.loadWorkbenchWatch();
  assert.equal(h.watchInput.value, "# 用户正在编辑的草稿", "dirty #watchInstructionsInput must NOT be overwritten");

  // 2f. /api/events 实时分发：jobs_updated 点亮 watchDot、background_task_done 弹 Toast、busy 时不覆写当前流式会话
  h.watchDot.classList.remove("visible");
  h.pushSse('event: jobs_updated\ndata: {"scope":"jobs","detail":"due"}\n\n');
  await tick(30);
  assert.equal(h.watchDot.classList.contains("visible"), true, "jobs_updated must light up watchDotEl");

  const toastsBefore = h.toastStack.children.length;
  h.pushSse('event: background_task_done\ndata: {"command":"pytest -q","exit_code":0,"detail":"green"}\n\n');
  await tick(30);
  assert(h.toastStack.children[h.toastStack.children.length - 1].querySelector(".toast-detail").textContent.includes("pytest -q"));
  assert(h.toastStack.children.length <= 4 && toastsBefore <= 4);

  // busy === true 时收到当前 chatId 的 chat_updated：绝不调用 /api/history 覆盖正在流式输出的回复
  const histCountBeforeBusy = h.fetchCalls.filter((c) => c.url.startsWith("/api/history")).length;
  vm.runInContext('busy = true; chatId = "web";', h.sandbox);
  h.pushSse('event: chat_updated\ndata: {"scope":"messages","chat_id":"web"}\n\n');
  await tick(220);
  const histCountAfterBusy = h.fetchCalls.filter((c) => c.url.startsWith("/api/history")).length;
  assert.equal(histCountAfterBusy, histCountBeforeBusy, "live chat_updated must NOT clobber active streaming chat while busy");

  // busy === false 时收到当前 chatId 的 proactive_message：自动拉取 /api/history
  vm.runInContext("busy = false;", h.sandbox);
  h.pushSse('event: proactive_message\ndata: {"scope":"messages","chat_id":"web","detail":"proactive:reminder"}\n\n');
  await tick(220);
  const histCountAfterIdle = h.fetchCalls.filter((c) => c.url.startsWith("/api/history")).length;
  assert(histCountAfterIdle > histCountBeforeBusy, "proactive_message when idle must refresh history");

  // 2g. 全局防拖拽导航守卫：文件拖拽 preventDefault，普通文本拖拽不拦截；busy/登录态禁止 composer 高亮
  const fileOver = h.windowObj.dispatchEvent({ type: "dragover", dataTransfer: { types: ["Files"] } });
  const fileDrop = h.windowObj.dispatchEvent({ type: "drop", dataTransfer: { types: ["Files"] } });
  assert.equal(fileOver.defaultPrevented, true, "window file dragover must preventDefault");
  assert.equal(fileDrop.defaultPrevented, true, "window file drop must preventDefault");
  const textOver = h.windowObj.dispatchEvent({ type: "dragover", dataTransfer: { types: ["text/plain"] } });
  const textDrop = h.windowObj.dispatchEvent({ type: "drop", dataTransfer: { types: ["text/plain"] } });
  assert.equal(textOver.defaultPrevented, false, "non-file text dragover must NOT preventDefault");
  assert.equal(textDrop.defaultPrevented, false, "non-file text drop must NOT preventDefault");

  vm.runInContext("busy = true;", h.sandbox);
  h.composerBox.dispatchEvent({ type: "dragenter", dataTransfer: { types: ["Files"] } });
  assert.equal(h.composerBox.classList.contains("drag-over"), false, "composer must not highlight drag-over while busy");
  vm.runInContext("busy = false;", h.sandbox);

  // 2h. document.hidden 切后台 60s 挂起、切回可见自动重连并全量 resyncAllAfterReconnect
  const realSetTimeout = setTimeout;
  const scheduledHiddenTimers = [];
  const origSetTimeout = h.sandbox.setTimeout;
  h.sandbox.setTimeout = (fn, ms) => {
    if (ms === 60000) {
      const handle = { fn, cleared: false };
      scheduledHiddenTimers.push(handle);
      return handle;
    }
    return realSetTimeout(fn, ms);
  };
  const origClearTimeout = h.sandbox.clearTimeout;
  h.sandbox.clearTimeout = (handle) => {
    if (handle && typeof handle === "object" && "cleared" in handle) {
      handle.cleared = true;
      return;
    }
    return origClearTimeout(handle);
  };
  const abortsBeforeHidden = h.getSseAbortedCount();
  h.document.hidden = true;
  h.document.dispatchEvent({ type: "visibilitychange" });
  assert.equal(scheduledHiddenTimers.length, 1, "expected 60s hidden suspend timer");
  scheduledHiddenTimers[0].fn();
  assert(h.getSseAbortedCount() > abortsBeforeHidden, "60s hidden timer must abort /api/events stream");
  assert.equal(vm.runInContext("liveEventsSuspendedForHidden", h.sandbox), true);
  const eventsCountBeforeResume = h.fetchCalls.filter((c) => c.url === "/api/events").length;
  const statusCountBeforeResume = h.fetchCalls.filter((c) => c.url === "/api/status").length;
  h.document.hidden = false;
  h.document.dispatchEvent({ type: "visibilitychange" });
  await tick(40);
  assert(h.fetchCalls.filter((c) => c.url === "/api/events").length > eventsCountBeforeResume, "visibility resume must reconnect /api/events");
  assert(h.fetchCalls.filter((c) => c.url === "/api/status").length > statusCountBeforeResume, "visibility resume must trigger resyncAllAfterReconnect");
  h.sandbox.setTimeout = origSetTimeout;
  h.sandbox.clearTimeout = origClearTimeout;

  // 2i. auth_expired 帧立即停流、清 Bearer 并弹出登录遮罩；pagehide 立即断开活连接
  h.pushSse('event: auth_expired\ndata: {"reason":"session_expired"}\n\n');
  await tick(40);
  assert.equal(h.loginOverlay.classList.contains("open"), true, "auth_expired must open login overlay");
  assert.equal(h.sandbox.safeSessionGet("my_helper_web_token"), "", "auth_expired must clear stored bearer token");
  assert.equal(vm.runInContext("liveEventsEnabled", h.sandbox), false);

  // 重启活流后触发 pagehide 确认立即中止连接
  h.loginOverlay.classList.remove("open");
  h.sandbox.startLiveEvents();
  await tick(30);
  const abortsBeforeHide = h.getSseAbortedCount();
  h.windowObj.dispatchEvent({ type: "pagehide" });
  await tick(20);
  assert(h.getSseAbortedCount() > abortsBeforeHide, "pagehide must abort active /api/events stream");
  assert.equal(vm.runInContext("liveEventsEnabled", h.sandbox), false);

  console.log("LIVE_DOM_EVENTS_UX_OK");
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
    proc = subprocess.run(["node", "-e", harness, str(js_file)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Node DOM/事件流行为测试失败：{proc.stderr or proc.stdout}"
    assert "LIVE_DOM_EVENTS_UX_OK" in proc.stdout
