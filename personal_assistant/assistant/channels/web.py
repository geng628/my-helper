"""Layer 3 单线程全异步 Starlette + 裸 Uvicorn WebChannel：生命周期托管、路由装配与公共门面导出。"""
from __future__ import annotations

import asyncio
import contextlib
import os
import socket
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import TextIO

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route
from starlette.types import ASGIApp

from personal_assistant.assistant.app import AssistantApp
from personal_assistant.assistant.channels import ChannelCapabilities, ChannelRegistry
from personal_assistant.assistant.channels.web_admin_routes import WebAdminRoutes
from personal_assistant.assistant.channels.web_chat_routes import WebChatRoutes
from personal_assistant.assistant.channels.web_files_routes import WebFilesRoutes
from personal_assistant.assistant.channels.web_privacy import WebPrivacySanitizer
from personal_assistant.assistant.channels.web_security import (
    ALLOWED_SEC_FETCH_SITES,
    LOOPBACK_HOSTS,
    MAX_REQUEST_BYTES,
    WEB_CHAT_PREFIXES,
    WebSecurityBoundary,
    _parse_bind_host,
    _SecurityBoundaryASGI,
    _validate_listen_port,
    _validate_port,
    is_local_owner_chat_id,
)
from personal_assistant.assistant.channels.web_sse import (
    DEFAULT_SSE_HEARTBEAT_SECONDS,
    handle_events,
)
from personal_assistant.assistant.channels.web_telegram import (
    TelegramControllerProtocol,
    TelegramProbeProtocol,
)
from personal_assistant.assistant.channels.web_telegram_routes import WebTelegramRoutes
from personal_assistant.assistant.channels.web_watch_routes import WebWatchRoutes
from personal_assistant.assistant.events import (
    ChannelState,
    ChannelStatusChanged,
    EventBus,
    EventStream,
    OutboundMessage,
    TurnAbortRequested,
)
from personal_assistant.assistant.runtime import AssistantRuntime
from personal_assistant.assistant.web_auth import WebAuthStore
from personal_assistant.shared.primitives import require_non_negative_float

DEFAULT_UI_DIR = Path(__file__).resolve().parents[3] / "scripts" / "web_ui"
DEFAULT_UI_HTML_PATH = DEFAULT_UI_DIR / "index.html"

__all__ = [
    "ALLOWED_SEC_FETCH_SITES",
    "DEFAULT_SSE_HEARTBEAT_SECONDS",
    "DEFAULT_UI_DIR",
    "DEFAULT_UI_HTML_PATH",
    "LOOPBACK_HOSTS",
    "MAX_REQUEST_BYTES",
    "TelegramControllerProtocol",
    "TelegramProbeProtocol",
    "WebChannel",
    "is_local_owner_chat_id",
]


# 禁用 Uvicorn 内部信号接管与退出重放，统一由 AssistantRuntime 持有单循环 SIGINT/SIGTERM 生命周期
class _EmbeddedUvicornServer(uvicorn.Server):
    # 初始化启动就绪事件供 WebChannel.start 确定性等待端口监听就绪（零轮询 sleep）
    def __init__(self, config: uvicorn.Config) -> None:
        super().__init__(config)
        self.started_event = asyncio.Event()

    # 空信号捕获上下文：绝不覆盖事件循环原生 add_signal_handler
    @contextlib.contextmanager
    def capture_signals(self) -> Iterator[None]:
        yield

    # 完成底层套接字监听启动后立刻置位 started_event
    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        await super().startup(sockets=sockets)
        self.started_event.set()


# 绑定非阻塞 IPv4/IPv6 TCP 监听套接字（支持 port=0 临时端口分配与 SO_REUSEADDR）
def _bind_listen_socket(host: str, port: int) -> socket.socket:
    clean_host, is_ipv6 = _parse_bind_host(host)
    bind_host = clean_host or host.strip() or "127.0.0.1"
    family = socket.AF_INET6 if is_ipv6 else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((bind_host, port))
        sock.listen(128)
        sock.setblocking(False)
    except BaseException:
        sock.close()
        raise
    return sock


# 单线程全异步 Starlette + Uvicorn 网页通道适配器（实现 ChannelAdapter，零线程与零死锁优雅停机）
class WebChannel:
    channel_id: str = "web"
    chat_prefixes: tuple[str, ...] = WEB_CHAT_PREFIXES
    mirrors_proactive_to_peers: bool = True
    receives_proactive_mirror: bool = False
    is_opaque: bool = False

    # 绑定 AssistantRuntime、网络监听地址、鉴权存储、可选 Telegram 控制器/探针与 SSE 心跳周期
    def __init__(
        self,
        runtime: AssistantRuntime,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        auth_token: str | None = None,
        auth_store: WebAuthStore | None = None,
        public_port: int | None = None,
        proactive_enabled: bool = False,
        telegram_controller: TelegramControllerProtocol | None = None,
        telegram_probe: TelegramProbeProtocol | None = None,
        telegram_config_path: Path | None = None,
        ui_html_path: Path | None = None,
        ui_static_dir: Path | None = None,
        sse_heartbeat_seconds: float = DEFAULT_SSE_HEARTBEAT_SECONDS,
        serve_http: bool = True,
        log_stream: TextIO | None = None,
    ) -> None:
        self._runtime = runtime
        self._app: AssistantApp = runtime.app
        self._host = str(host or "127.0.0.1").strip() or "127.0.0.1"
        self._port = _validate_listen_port(port, "port")
        effective_token = (
            auth_token if auth_token is not None else os.getenv("MY_HELPER_WEB_TOKEN", "")
        ).strip()
        extra_ports: tuple[int, ...] = (
            (_validate_port(public_port, "public_port"),) if public_port is not None else ()
        )
        self._security = WebSecurityBoundary(
            host=self._host,
            port=self._port,
            extra_ports=extra_ports,
            effective_token=effective_token,
            auth_store=auth_store,
            chat_prefixes=self.chat_prefixes,
            redact_text=self._runtime.bus.redactor.redact_text,
        )
        self._privacy = WebPrivacySanitizer(runtime, self._security)

        self._ui_html_path = Path(ui_html_path) if ui_html_path is not None else DEFAULT_UI_HTML_PATH
        self._ui_static_dir = (
            Path(ui_static_dir)
            if ui_static_dir is not None
            else (self._ui_html_path.parent if ui_html_path is not None else DEFAULT_UI_DIR)
        )
        self._ui_html: str = self._ui_html_path.read_text(encoding="utf-8")
        heartbeat = require_non_negative_float(sse_heartbeat_seconds, "sse_heartbeat_seconds")
        if heartbeat <= 0.0:
            raise ValueError("sse_heartbeat_seconds 必须大于 0。")
        self._sse_heartbeat_seconds = heartbeat
        self._serve_http = bool(serve_http)
        self._log_stream = log_stream if log_stream is not None else sys.stderr

        self.capabilities = ChannelCapabilities(
            chat_prefixes=self.chat_prefixes,
            mirrors_proactive_to_peers=True,
            receives_proactive_mirror=False,
            default_chat_id="web",
            supports_attachments=True,
            supports_streaming=True,
        )

        self._bus: EventBus | None = None
        self._registry: ChannelRegistry | None = None
        self._state: ChannelState = "stopped"
        self._socket: socket.socket | None = None
        self._server: _EmbeddedUvicornServer | None = None
        self._serve_task: asyncio.Task[None] | None = None
        self._lifecycle_lock = asyncio.Lock()
        self._shutdown_event = asyncio.Event()
        self._active_streams: set[EventStream] = set()
        self._abort_tasks: set[asyncio.Task[None]] = set()
        self._delivered_count: int = 0

        self._admin_routes = WebAdminRoutes(
            runtime=runtime,
            boundary=self._security,
            privacy=self._privacy,
            ui_html=self._ui_html,
            ui_static_dir=self._ui_static_dir,
        )
        self._files_routes = WebFilesRoutes(self._app)
        self._chat_routes = WebChatRoutes(
            runtime=runtime,
            boundary=self._security,
            privacy=self._privacy,
            channel_id=self.channel_id,
            shutdown_event=self._shutdown_event,
            active_streams=self._active_streams,
            schedule_abort_event=self._schedule_abort_event,
        )
        self._telegram_routes = WebTelegramRoutes(
            runtime=runtime,
            proactive_enabled=proactive_enabled,
            telegram_controller=telegram_controller,
            telegram_probe=telegram_probe,
            telegram_config_path=telegram_config_path,
            log_stream=self._log_stream,
        )
        self._watch_routes = WebWatchRoutes(runtime=runtime, privacy=self._privacy)
        self._asgi_app: ASGIApp = self._build_asgi_app()

    # 暴露可直接挂接 httpx.ASGITransport 或 Uvicorn 的完整 ASGI 应用
    @property
    def asgi_app(self) -> ASGIApp:
        return self._asgi_app

    # 返回实际监听端口号（支持 port=0 动态绑定后的真实端口查询）
    @property
    def bound_port(self) -> int:
        if self._security.bound_port is not None:
            return self._security.bound_port
        return self._port

    # 返回外部客户端可访问的回环或绑定基地址
    @property
    def base_url(self) -> str:
        url_host = (
            f"[{self._security.clean_bind_host}]"
            if self._security.is_ipv6
            else (self._security.clean_bind_host or self._host)
        )
        return f"http://{url_host}:{self.bound_port}"

    # 返回当前是否启用鉴权门禁
    @property
    def auth_required(self) -> bool:
        return self._security.auth_required

    # 判断指定会话是否属于网页本地主控命名空间（与 /api/sessions 共享 self.chat_prefixes 单源定义）
    def owns(self, chat_id: str) -> bool:
        return self._security.owns(chat_id)

    # 判断网页通道当前是否处于运行就绪状态
    def is_ready(self) -> bool:
        return self._state == "running" and not self._shutdown_event.is_set()

    # 导出脱敏后的网页通道运行态快照
    def status_snapshot(self) -> Mapping[str, object]:
        return {
            "state": self._state,
            "host": self._host,
            "port": self.bound_port,
            "auth_required": self._security.auth_required,
            "active_sse_streams": len(self._active_streams),
            "delivered_count": self._delivered_count,
        }

    # 接收发往本地网页会话的出站消息（实时内容已由 EventBus 推送，此处严格核验归属并更新计数）
    async def deliver(self, event: OutboundMessage) -> None:
        if not self.owns(event.chat_id):
            raise ValueError(f"WebChannel 拒绝投递非本地会话：{event.chat_id!r}")
        self._delivered_count += 1

    # 在共享单线程 asyncio 循环上启动 Uvicorn HTTP/SSE 服务并广播通道就绪事件（加生命周期锁防并发双启僵尸任务）
    async def start(self, bus: EventBus, registry: ChannelRegistry) -> None:
        async with self._lifecycle_lock:
            if self._state == "running":
                return
            self._bus = bus
            self._registry = registry
            self._shutdown_event.clear()

            if self._serve_http:
                sock = _bind_listen_socket(self._host, self._port)
                self._socket = sock
                bound_port = int(sock.getsockname()[1])
                self._security.bound_port = bound_port
                config = uvicorn.Config(
                    app=self._asgi_app,
                    host=self._security.clean_bind_host or self._host,
                    port=bound_port,
                    lifespan="off",
                    log_config=None,
                    access_log=False,
                    timeout_graceful_shutdown=2.0,
                )
                server = _EmbeddedUvicornServer(config)
                self._server = server
                serve_task = asyncio.create_task(
                    server.serve(sockets=[sock]),
                    name=f"web-channel-uvicorn:{bound_port}",
                )
                self._serve_task = serve_task
                started_waiter = asyncio.create_task(server.started_event.wait(), name="web-uvicorn-ready")
                try:
                    done, pending = await asyncio.wait(
                        (started_waiter, serve_task),
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for task in pending:
                        if task is started_waiter:
                            task.cancel()
                            with contextlib.suppress(asyncio.CancelledError):
                                await task
                    if serve_task in done:
                        exc = serve_task.exception()
                        if exc is not None:
                            raise exc
                        raise RuntimeError("Uvicorn 服务在完成监听启动前意外退出。")
                except BaseException:
                    self._shutdown_event.set()
                    server.should_exit = True
                    if not serve_task.done():
                        serve_task.cancel()
                    with contextlib.suppress(BaseException):
                        await serve_task
                    with contextlib.suppress(OSError):
                        sock.close()
                    self._socket = None
                    self._server = None
                    self._serve_task = None
                    self._security.bound_port = None
                    raise

            self._telegram_routes.start_nonblocking_boot_if_needed()

            self._state = "running"
            if not bus.closed:
                await bus.publish(
                    ChannelStatusChanged(
                        channel_id=self.channel_id,
                        state="running",
                        summary=self.status_snapshot(),
                    )
                )

    # 零死锁幂等优雅停机：先置位 _shutdown_event 并关闭全部 SSE 流，再在生命周期锁内退出 Uvicorn 并排空任务
    async def stop(self) -> None:
        self._shutdown_event.set()
        for stream in list(self._active_streams):
            stream.close()
        self._active_streams.clear()

        async with self._lifecycle_lock:
            await self._telegram_routes.aclose()

            server = self._server
            serve_task = self._serve_task
            if server is not None:
                server.should_exit = True
            if serve_task is not None:
                try:
                    await asyncio.wait_for(serve_task, timeout=3.0)
                except TimeoutError:
                    if server is not None:
                        server.force_exit = True
                    serve_task.cancel()
                    with contextlib.suppress(BaseException):
                        await serve_task
                except BaseException:
                    pass
            self._server = None
            self._serve_task = None
            if self._socket is not None:
                with contextlib.suppress(OSError):
                    self._socket.close()
                self._socket = None

            if self._abort_tasks:
                done, pending = await asyncio.wait(list(self._abort_tasks), timeout=1.0)
                for task in pending:
                    task.cancel()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)
                for task in done:
                    with contextlib.suppress(BaseException):
                        task.result()
                self._abort_tasks.clear()

            was_running = self._state == "running"
            self._state = "stopped"
            if was_running and self._bus is not None and not self._bus.closed:
                await self._bus.publish(
                    ChannelStatusChanged(
                        channel_id=self.channel_id,
                        state="stopped",
                        summary=self.status_snapshot(),
                    )
                )

    # 在取消上下文外安全投递 TurnAbortRequested，确保客户端断连时仍能精准唤醒邮箱取消对应回合
    def _schedule_abort_event(self, event: TurnAbortRequested) -> None:
        if self._runtime.bus.closed:
            self._runtime.mailboxes.abort(
                event.chat_id,
                reason=event.reason,
                clear_pending=event.clear_pending,
                target_correlation_id=event.target_correlation_id,
            )
            return
        task = asyncio.create_task(
            self._runtime.bus.publish(event),
            name=f"web-abort:{event.chat_id}",
        )
        self._abort_tasks.add(task)
        task.add_done_callback(self._abort_tasks.discard)

    # GET /api/events 实时事件流入口，委托 web_sse.handle_events 执行鉴权复核、脱敏与优雅停机
    async def _handle_events(self, request: Request) -> Response:
        return await handle_events(
            request,
            runtime=self._runtime,
            boundary=self._security,
            shutdown_event=self._shutdown_event,
            active_streams=self._active_streams,
            sse_heartbeat_seconds=self._sse_heartbeat_seconds,
        )

    # 组装 Starlette 路由表并包裹纯 ASGI 安全边界中间件
    def _build_asgi_app(self) -> ASGIApp:
        routes = [
            Route("/", self._admin_routes.handle_index, methods=["GET"]),
            Route("/index.html", self._admin_routes.handle_index, methods=["GET"]),
            Route("/static/{asset_path:path}", self._admin_routes.handle_static, methods=["GET"]),
            Route("/api/health", self._admin_routes.handle_health, methods=["GET"]),
            Route("/api/auth/status", self._admin_routes.handle_auth_status, methods=["GET"]),
            Route("/api/auth/ticket", self._admin_routes.handle_auth_ticket, methods=["POST"]),
            Route("/api/auth/logout", self._admin_routes.handle_auth_logout, methods=["POST"]),
            Route("/api/status", self._admin_routes.handle_status, methods=["GET"]),
            Route("/api/memory", self._admin_routes.handle_memory, methods=["GET"]),
            Route("/api/models", self._admin_routes.handle_models, methods=["GET"]),
            Route("/api/models/setup", self._admin_routes.handle_models_setup, methods=["POST"]),
            Route("/api/models/switch", self._admin_routes.handle_models_switch, methods=["POST"]),
            Route("/api/models/test", self._admin_routes.handle_models_test, methods=["POST"]),
            Route("/api/sessions", self._chat_routes.handle_sessions, methods=["GET"]),
            Route("/api/history", self._chat_routes.handle_history, methods=["GET"]),
            Route("/api/usage", self._chat_routes.handle_usage, methods=["GET"]),
            Route("/api/events", self._handle_events, methods=["GET"]),
            Route("/api/chat", self._chat_routes.handle_chat, methods=["POST"]),
            Route("/api/chat/stream", self._chat_routes.handle_chat_stream, methods=["POST"]),
            Route("/api/chat/abort", self._chat_routes.handle_chat_abort, methods=["POST"]),
            Route("/api/chat/stop", self._chat_routes.handle_chat_abort, methods=["POST"]),
            Route("/api/refresh", self._admin_routes.handle_refresh, methods=["POST"]),
            Route("/api/uploads", self._files_routes.handle_uploads, methods=["POST"]),
            Route("/api/workspace/file", self._files_routes.handle_workspace_file, methods=["GET"]),
            Route("/api/telegram", self._telegram_routes.handle_telegram_status, methods=["GET"]),
            Route("/api/telegram/status", self._telegram_routes.handle_telegram_status, methods=["GET"]),
            Route("/api/telegram/test", self._telegram_routes.handle_telegram_test, methods=["POST"]),
            Route("/api/telegram/detect-chat-id", self._telegram_routes.handle_telegram_detect_chat_id, methods=["POST"]),
            Route("/api/telegram/setup", self._telegram_routes.handle_telegram_setup, methods=["POST"]),
            Route("/api/watch", self._watch_routes.handle_watch, methods=["GET"]),
            Route("/api/watch/instructions", self._watch_routes.handle_watch_instructions, methods=["POST"]),
            Route("/api/watch/notes", self._watch_routes.handle_watch_notes, methods=["POST"]),
            Route("/api/watch/feeds", self._watch_routes.handle_watch_feeds, methods=["POST"]),
            Route("/api/watch/inbox/resolve", self._watch_routes.handle_watch_inbox_resolve, methods=["POST"]),
            Route("/api/jobs", self._watch_routes.handle_jobs, methods=["GET"]),
            Route("/api/jobs/cancel", self._watch_routes.handle_jobs_cancel, methods=["POST"]),
            Route("/{path:path}", self._admin_routes.handle_not_found, methods=["GET", "POST", "PUT", "DELETE", "PATCH"]),
        ]
        starlette_app = Starlette(routes=routes)
        return _SecurityBoundaryASGI(starlette_app, self._security)
