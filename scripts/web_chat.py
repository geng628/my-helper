"""零第三方依赖的本地网页对话与主动值班控制台脚本：用标准库 ThreadingHTTPServer 接入 AssistantApp。"""
from __future__ import annotations

import argparse
import contextlib
import ipaddress
import json
import os
import socket
import sys
import threading
import webbrowser
from collections.abc import Sequence
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import BinaryIO, TextIO
from urllib.parse import parse_qs, unquote, urlparse

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from personal_assistant.ai import LLMNotConfigured, StreamAbortedError
from personal_assistant.assistant.app import AssistantApp, build_app
from personal_assistant.assistant.attachments import (
    MAX_ATTACHMENT_BYTES,
    MAX_OUTBOUND_FILES_PER_TURN,
    build_inbound_attachments_prompt,
    format_content_disposition_attachment,
    open_workspace_file,
    resolve_workspace_outbound_file,
    save_uploaded_stream,
)
from personal_assistant.assistant.event_bus import (
    EventBusLimitError,
    EventSubscription,
    RuntimeEventBus,
    sanitize_event_for_broadcast,
)
from personal_assistant.assistant.proactive_runtime import (
    ProactiveRuntime,
    TelegramStoredConfig,
    install_graceful_shutdown,
    load_telegram_config,
)
from personal_assistant.assistant.telegram_client import (
    DEFAULT_TELEGRAM_API_BASE,
    redact_telegram_secrets,
    redact_telegram_token,
)
from personal_assistant.assistant.watch_store import WatchStoreError
from personal_assistant.assistant.watchman import (
    DEFAULT_DAILY_REVIEW_TIME,
    DEFAULT_MAX_WAKES_PER_DAY,
    DEFAULT_WATCH_INTERVAL_SECONDS,
)
from personal_assistant.assistant.web_auth import (
    DEFAULT_TICKET_TTL_SECONDS,
    WebAuthStore,
    format_clear_cookie_header,
    format_set_cookie_header,
    verify_bearer_header,
)
from personal_assistant.shared.primitives import load_dotenv, require_positive_int

UI_HTML_PATH = Path(__file__).resolve().parent / "web_ui.html"
MAX_REQUEST_BYTES = 256 * 1024
_DOWNLOAD_CHUNK_BYTES = 64 * 1024
_SSE_DEFAULT_HEARTBEAT_SECONDS = 15.0
_SSE_WRITE_TIMEOUT_SECONDS = 5.0
_ACTIVE_WEB_MIME_TYPES = frozenset(
    {"text/html", "application/xhtml+xml", "image/svg+xml", "text/xml", "application/xml"}
)
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "[::1]")
ALLOWED_SEC_FETCH_SITES = frozenset({"same-origin", "none"})


# 追踪活跃 SSE 长连接并在 shutdown / server_close 前强制唤醒与半关闭套接字的多线程 HTTP 服务子类，彻底消除 ThreadingHTTPServer.server_close 死锁
class _WebChatHTTPServer(ThreadingHTTPServer):
    # 初始化底层服务与线程安全的活跃 SSE 连接登记表
    def __init__(
        self,
        server_address: tuple[str, int],
        request_handler_class: type[BaseHTTPRequestHandler],
        *,
        event_bus: RuntimeEventBus,
    ) -> None:
        self._event_bus = event_bus
        self._sse_lock = threading.Lock()
        self._sse_stop = threading.Event()
        self._sse_next_id = 0
        self._sse_conns: dict[int, tuple[EventSubscription, socket.socket]] = {}
        super().__init__(server_address, request_handler_class)

    # 登记一条活跃 SSE 订阅及其套接字；若服务正在停机则返回 None 供调用方立即退场
    def register_sse(
        self,
        subscription: EventSubscription,
        conn: socket.socket,
    ) -> int | None:
        with self._sse_lock:
            if self._sse_stop.is_set():
                return None
            self._sse_next_id += 1
            conn_id = self._sse_next_id
            self._sse_conns[conn_id] = (subscription, conn)
            return conn_id

    # 从活跃表注销已结束的 SSE 连接
    def unregister_sse(self, conn_id: int) -> None:
        with self._sse_lock:
            self._sse_conns.pop(conn_id, None)

    # 幂等关闭所有活跃 SSE 订阅并对其套接字执行 SHUT_RDWR，确保队列阻塞与慢写阻塞在毫秒内解除
    def _close_sse_connections(self) -> None:
        with self._sse_lock:
            self._sse_stop.set()
            active = list(self._sse_conns.values())
            self._sse_conns.clear()
        for sub, conn in active:
            sub.close()
            with contextlib.suppress(OSError):
                conn.shutdown(socket.SHUT_RDWR)

    # 先解除全部 SSE 阻塞连接再停止主循环
    def shutdown(self) -> None:
        self._close_sse_connections()
        super().shutdown()

    # 在 super().server_close() 阻塞等待工作线程前强制回收所有 SSE 订阅与套接字，杜绝 block_on_close 死锁
    def server_close(self) -> None:
        self._close_sse_connections()
        super().server_close()


# 绑定 IPv6 地址且支持零死锁 SSE 回收的多线程 HTTP 服务子类
class _IPv6WebChatHTTPServer(_WebChatHTTPServer):
    address_family = socket.AF_INET6


# 标记 POST 请求 Content-Type 非 application/json 时的 415 协议错误
class _UnsupportedMediaTypeError(ValueError):
    pass


# 按 Content-Length 严格限定读取字节数的请求体流包装器（拦截提前断流截断，防脏文件落盘）
class _BoundedRequestStream:
    # 绑定底层读流与剩余可读字节上限
    def __init__(self, stream: BinaryIO, remaining: int) -> None:
        self._stream = stream
        self._remaining = max(0, remaining)

    # 按剩余配额有界读取下一块字节；若未读满 Content-Length 即遇 EOF 则抛出 ValueError 阻断提交
    def read(self, size: int = -1) -> bytes:
        if self._remaining <= 0:
            return b""
        take = self._remaining if size < 0 else min(size, self._remaining)
        if take <= 0:
            return b""
        chunk = self._stream.read(take)
        if not chunk:
            raise ValueError("上传请求体未完整传输（实际字节数少于 Content-Length）。")
        self._remaining -= len(chunk)
        return chunk


# 校验聊天请求中的可选 uploads 附件相对路径列表并拼装为附带工作区说明的回合输入文本
def _compose_chat_input_with_attachments(
    app: AssistantApp,
    raw_message: str,
    raw_attachments: object,
) -> str:
    if raw_attachments is None:
        return raw_message
    if not isinstance(raw_attachments, list):
        raise ValueError("attachments 必须是字符串数组。")
    if len(raw_attachments) > MAX_OUTBOUND_FILES_PER_TURN:
        raise ValueError(f"单条消息最多附带 {MAX_OUTBOUND_FILES_PER_TURN} 个附件。")
    if not raw_attachments:
        return raw_message

    validated = []
    for entry in raw_attachments:
        if not isinstance(entry, str) or not entry.strip():
            raise ValueError("attachments 中的每一项必须是非空相对路径字符串。")
        validated.append(
            resolve_workspace_outbound_file(
                app.memory.workspace_dir,
                entry,
                max_bytes=MAX_ATTACHMENT_BYTES,
                data_root=app.data_root,
                require_uploads_prefix=True,
            )
        )
    return build_inbound_attachments_prompt(validated, raw_message)


# 解析绑定主机名（去括号、IP 字面量 RFC 5952 规范化与小写处理）并判断是否为 IPv6 字面量
def _parse_bind_host(host: str) -> tuple[str, bool]:
    clean = host.strip().strip("[]").lower()
    if not clean:
        return "", False
    try:
        ip = ipaddress.ip_address(clean)
        return str(ip), ip.version == 6
    except ValueError:
        return clean, False


# 判断绑定主机名是否仅限本机回环地址（127.0.0.0/8、localhost、::1）
def _is_loopback_host(host: str) -> bool:
    clean, _ = _parse_bind_host(host)
    if clean in {"127.0.0.1", "localhost", "::1"}:
        return True
    if not clean:
        return False
    try:
        return ipaddress.ip_address(clean).is_loopback
    except ValueError:
        return False


# 当绑定非回环地址时向 stderr 打印醒目安全警告，提示开启令牌或一次性登录鉴权
def _warn_if_non_loopback(host: str, stream: TextIO | None = None) -> bool:
    if _is_loopback_host(host):
        return False
    target = stream if stream is not None else sys.stderr
    print(
        f"[安全警告] 本地网页服务正在监听非回环地址 {host!r}，可能暴露到局域网或外部网络；"
        "请设置环境变量 MY_HELPER_WEB_TOKEN、传入 --auth-token 或启用 --require-auth 开启鉴权。",
        file=target,
    )
    return True


# 基于绑定地址、监听端口与可选对外映射端口构造允许的 Host 与同源 Origin 白名单
def _allowed_hosts_and_origins(
    host: str,
    port: int,
    *,
    extra_host: str | None = None,
    extra_ports: Sequence[int] = (),
) -> tuple[frozenset[str], frozenset[str]]:
    clean, is_ipv6 = _parse_bind_host(host)
    is_loopback = _is_loopback_host(host)

    formatted = f"[{clean}]" if is_ipv6 else clean
    if is_loopback:
        base_hosts = set(LOOPBACK_HOSTS)
        if clean not in {"127.0.0.1", "localhost", "::1"}:
            base_hosts.add(formatted)
    elif clean in {"", "0.0.0.0", "::"}:
        base_hosts = set(LOOPBACK_HOSTS)
        if formatted:
            base_hosts.add(formatted)
    else:
        base_hosts = {formatted}

    if extra_host:
        base_hosts.add(extra_host)

    ports = {port}
    for extra in extra_ports:
        if extra > 0:
            ports.add(extra)

    allowed_hosts: set[str] = set()
    allowed_origins: set[str] = set()
    for item in base_hosts:
        for item_port in ports:
            host_port = f"{item}:{item_port}"
            allowed_hosts.add(host_port)
            allowed_origins.add(f"http://{host_port}")
            if item_port == 80:
                allowed_hosts.add(item)
                allowed_origins.add(f"http://{item}")
    return frozenset(allowed_hosts), frozenset(allowed_origins)


# 从 JSON 请求体读取可选字符串字段（拒绝非字符串类型）
def _opt_str(body: dict[str, object], key: str) -> str | None:
    if key not in body or body[key] is None:
        return None
    val = body[key]
    if not isinstance(val, str):
        raise ValueError(f"字段 {key} 必须是字符串。")
    return val


# 从 JSON 请求体读取可选布尔字段（拒绝非布尔类型）
def _opt_bool(body: dict[str, object], key: str) -> bool | None:
    if key not in body or body[key] is None:
        return None
    val = body[key]
    if not isinstance(val, bool):
        raise ValueError(f"字段 {key} 必须是布尔值。")
    return val


# 从 JSON 请求体读取可选整数字段（显式拒绝 bool）
def _opt_int(body: dict[str, object], key: str) -> int | None:
    if key not in body or body[key] is None:
        return None
    val = body[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"字段 {key} 必须是整数。")
    return val


# 从 JSON 请求体读取可选数字字段（显式拒绝 bool）
def _opt_float(body: dict[str, object], key: str) -> float | None:
    if key not in body or body[key] is None:
        return None
    val = body[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"字段 {key} 必须是数字。")
    return float(val)


# 将 /api/telegram/setup 请求体与既有持久化配置合并为单源校验的 TelegramStoredConfig（留空 bot_token 时保留原令牌）
def _build_telegram_config_from_body(
    body: dict[str, object],
    saved: TelegramStoredConfig | None,
) -> TelegramStoredConfig:
    raw_token = _opt_str(body, "bot_token")
    token = (raw_token or "").strip() or (saved.bot_token if saved is not None else "")

    raw_chat = _opt_str(body, "allowed_chat_id")
    chat_id = (raw_chat or "").strip() or (saved.allowed_chat_id if saved is not None else "")

    if "proxy_url" in body and body["proxy_url"] is not None:
        proxy_val = _opt_str(body, "proxy_url")
        proxy_url = proxy_val if proxy_val is not None else ""
    else:
        proxy_url = saved.proxy_url if saved is not None else ""

    raw_api_base = _opt_str(body, "api_base")
    api_base = (
        raw_api_base.strip()
        if raw_api_base is not None and raw_api_base.strip()
        else (saved.api_base if saved is not None else DEFAULT_TELEGRAM_API_BASE)
    )

    enabled_opt = _opt_bool(body, "enabled")
    poll_opt = _opt_int(body, "poll_timeout")
    sched_opt = _opt_float(body, "scheduler_interval")
    watch_opt = _opt_float(body, "watch_interval")
    wakes_opt = _opt_int(body, "watch_max_wakes")
    probes_opt = _opt_bool(body, "enable_watch_probes")

    if "daily_review_time" in body and body["daily_review_time"] is not None:
        review_opt = _opt_str(body, "daily_review_time")
        daily_review_time = review_opt if review_opt is not None else ""
    else:
        daily_review_time = saved.daily_review_time if saved is not None else DEFAULT_DAILY_REVIEW_TIME

    return TelegramStoredConfig(
        bot_token=token,
        allowed_chat_id=chat_id,
        proxy_url=proxy_url,
        api_base=api_base,
        enabled=enabled_opt if enabled_opt is not None else (saved.enabled if saved is not None else True),
        poll_timeout=poll_opt if poll_opt is not None else (saved.poll_timeout if saved is not None else 30),
        scheduler_interval=(
            sched_opt if sched_opt is not None else (saved.scheduler_interval if saved is not None else 5.0)
        ),
        watch_interval=(
            watch_opt
            if watch_opt is not None
            else (saved.watch_interval if saved is not None else DEFAULT_WATCH_INTERVAL_SECONDS)
        ),
        watch_max_wakes=(
            wakes_opt
            if wakes_opt is not None
            else (saved.watch_max_wakes if saved is not None else DEFAULT_MAX_WAKES_PER_DAY)
        ),
        daily_review_time=daily_review_time,
        enable_watch_probes=(
            probes_opt if probes_opt is not None else (saved.enable_watch_probes if saved is not None else False)
        ),
    )


# 构造未启用主动运行时时的只读 Telegram 默认状态字典
def _unavailable_telegram_status() -> dict[str, object]:
    return {
        "available": False,
        "state": "not_configured",
        "bot_username": "",
        "allowed_chat_id": "",
        "proxy_configured": False,
        "watch_interval": DEFAULT_WATCH_INTERVAL_SECONDS,
        "daily_review_time": DEFAULT_DAILY_REVIEW_TIME,
        "last_error": "",
        "config_redacted": None,
    }


# 校验 TCP 端口号范围（1..65535，拒绝布尔值与越界端口）
def _validate_port(value: object, name: str) -> int:
    port = require_positive_int(value, name)
    if port > 65535:
        raise ValueError(f"{name} 必须在 1~65535 之间：{port}")
    return port


# 解析对外公开端口（优先显式参数，其次 MY_HELPER_PUBLIC_PORT；均未设置时按 fallback_port 返回）
def _resolve_public_port(explicit_port: int | None, *, fallback_port: int | None = None) -> int | None:
    if explicit_port is not None:
        return _validate_port(explicit_port, "--public-port")
    raw_env = os.getenv("MY_HELPER_PUBLIC_PORT", "").strip()
    if raw_env:
        try:
            parsed = int(raw_env)
        except ValueError as exc:
            raise ValueError(f"MY_HELPER_PUBLIC_PORT 必须是 1~65535 的整数：{raw_env!r}") from exc
        return _validate_port(parsed, "MY_HELPER_PUBLIC_PORT")
    if fallback_port is None:
        return None
    return _validate_port(fallback_port, "--port")


# 从请求体中安全提取待脱敏字符串（忽略非字符串、过短串与 ollama 占位符，防误替常规提示文案）
def _extract_secret_for_redact(body: dict[str, object], key: str) -> str:
    raw_val = body.get(key)
    if not isinstance(raw_val, str):
        return ""
    clean = raw_val.strip()
    if len(clean) < 4 or clean.lower() == "ollama":
        return ""
    return clean


# 过滤并脱敏错误文本中的多个候选 Telegram 令牌与代理凭据
def _redact_error_with_tokens(message: str, *tokens: str, proxy_url: str = "") -> str:
    safe = redact_telegram_secrets(message, proxy_url=proxy_url)
    for tok in tokens:
        clean = tok.strip()
        if clean:
            safe = redact_telegram_token(safe, clean)
    return safe


# 创建绑定了 AssistantApp、可选一次性登录鉴权与主动值班运行时的本地多线程 HTTP 服务
def create_web_server(
    app: AssistantApp,
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    auth_token: str | None = None,
    auth_store: WebAuthStore | None = None,
    proactive_runtime: ProactiveRuntime | None = None,
    public_port: int | None = None,
    sse_heartbeat_seconds: float = _SSE_DEFAULT_HEARTBEAT_SECONDS,
) -> ThreadingHTTPServer:
    ui_html = UI_HTML_PATH.read_text(encoding="utf-8")
    clean_bind_host, is_ipv6 = _parse_bind_host(host)
    is_wildcard_bind = clean_bind_host in {"", "0.0.0.0", "::"}
    effective_token = (
        auth_token if auth_token is not None else os.getenv("MY_HELPER_WEB_TOKEN", "")
    ).strip()
    auth_required = bool(effective_token) or auth_store is not None
    extra_ports: tuple[int, ...] = (
        (_validate_port(public_port, "public_port"),) if public_port is not None else ()
    )
    heartbeat_seconds = max(0.05, float(sse_heartbeat_seconds))

    # 本地网页与 JSON API 请求处理器
    class WebChatHandler(BaseHTTPRequestHandler):
        timeout = 30

        # 屏蔽默认每条请求的嘈杂 stderr 访问日志
        def log_message(self, format: str, *args: object) -> None:
            del format, args

        # 统一写入防点击劫持与防 MIME 嗅探安全响应头
        def _send_security_headers(self) -> None:
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy", "frame-ancestors 'none'")

        # 发送统一 UTF-8 JSON 响应
        def _send_json(
            self,
            status: int,
            payload: dict[str, object],
            *,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self._send_security_headers()
            if extra_headers:
                for hdr_name, hdr_val in extra_headers.items():
                    self.send_header(hdr_name, hdr_val)
            self.end_headers()
            self.wfile.write(raw)

        # 发送单帧 UTF-8 SSE 数据事件（可选命名 event 头）并立即刷新底层缓冲
        def _send_sse_frame(
            self,
            payload: dict[str, object],
            *,
            event_name: str | None = None,
        ) -> None:
            prefix = f"event: {event_name}\n" if event_name else ""
            raw = f"{prefix}data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
            self.wfile.write(raw)
            self.wfile.flush()

        # 处理 GET /api/events 实时广播 SSE 订阅：强制鉴权边界、503 上限背压、15s 心跳复验与零死锁停机回收
        def _handle_events_sse(self) -> None:
            web_srv = self.server
            if not isinstance(web_srv, _WebChatHTTPServer):
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "服务实例不支持实时事件流。"})
                return
            if web_srv._sse_stop.is_set() or app.event_bus.closed:
                self._send_json(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    {"error": "实时事件通道正在关闭，请稍后重连。"},
                    extra_headers={"Retry-After": "5"},
                )
                return
            try:
                sub = app.event_bus.subscribe()
            except EventBusLimitError as error:
                self._send_json(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    {"error": str(error)},
                    extra_headers={"Retry-After": "5"},
                )
                return
            if sub.closed:
                sub.close()
                self._send_json(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    {"error": "实时事件通道已关闭，请稍后重连。"},
                    extra_headers={"Retry-After": "5"},
                )
                return

            conn_id = web_srv.register_sse(sub, self.connection)
            if conn_id is None:
                sub.close()
                self._send_json(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    {"error": "实时事件通道正在关闭，请稍后重连。"},
                    extra_headers={"Retry-After": "5"},
                )
                return

            self.close_connection = True
            try:
                self.connection.settimeout(_SSE_WRITE_TIMEOUT_SECONDS)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache, no-store")
                self.send_header("Connection", "close")
                self.send_header("X-Accel-Buffering", "no")
                self._send_security_headers()
                self.end_headers()

                hello = json.dumps({"seq": app.event_bus.latest_seq}, ensure_ascii=False)
                self.wfile.write(f"retry: 3000\nevent: connected\ndata: {hello}\n\n".encode("utf-8"))
                self.wfile.flush()

                # 在每次心跳与每条实时事件下发前 O(1) 复验鉴权态，彻底杜绝高频活跃流绕过 Cookie 过期断开
                def _still_authenticated() -> bool:
                    if not auth_required:
                        return True
                    try:
                        return self._is_authenticated()
                    except ValueError:
                        return False

                while not web_srv._sse_stop.is_set() and not sub.closed:
                    ev = sub.get(timeout=heartbeat_seconds)
                    if web_srv._sse_stop.is_set() or sub.closed:
                        break
                    if not _still_authenticated():
                        break
                    if ev is None:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                        continue

                    safe_chat, safe_payload = sanitize_event_for_broadcast(
                        ev.kind, ev.payload, chat_id=ev.chat_id
                    )
                    frame_data = json.dumps(
                        {
                            "seq": ev.seq,
                            "kind": ev.kind,
                            "ts": ev.ts,
                            "chat_id": safe_chat,
                            "payload": safe_payload,
                        },
                        ensure_ascii=False,
                    )
                    raw_frame = (
                        f"id: {ev.seq}\n"
                        f"event: {ev.kind}\n"
                        f"data: {frame_data}\n\n"
                    ).encode("utf-8")
                    self.wfile.write(raw_frame)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
                return
            finally:
                web_srv.unregister_sse(conn_id)
                sub.close()

        # 安全读取同名多值请求头列表（兼容 HTTP/0.9 等 dict headers 无 get_all 的情况）
        def _get_header_values(self, name: str) -> list[str]:
            get_all = getattr(self.headers, "get_all", None)
            if callable(get_all):
                return list(get_all(name) or ())
            value = self.headers.get(name) if isinstance(self.headers, dict) else None
            return [value] if isinstance(value, str) else []

        # 在通配地址绑定模式下获取当前连接落地的本机 IP（用于局域网 Host/Origin 放行）
        def _socket_local_host(self) -> str | None:
            try:
                sock_ip = str(self.connection.getsockname()[0]).split("%", 1)[0]
                ip = ipaddress.ip_address(sock_ip)
                if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
                    ip = ip.ipv4_mapped
                return f"[{ip}]" if ip.version == 6 else str(ip)
            except (AttributeError, OSError, IndexError, ValueError):
                return None

        # 判断当前请求是否已通过 HttpOnly 会话 Cookie 或 Bearer Token 鉴权
        def _is_authenticated(self) -> bool:
            if not auth_required:
                return True
            auth_headers = self._get_header_values("Authorization")
            if len(auth_headers) == 1:
                if auth_store is not None:
                    if auth_store.verify_bearer(auth_headers[0], extra_token=effective_token):
                        return True
                elif verify_bearer_header(auth_headers[0], (effective_token,)):
                    return True
            if auth_store is not None:
                cookie_values = self._get_header_values("Cookie")
                if cookie_values and auth_store.verify_session_cookie("; ".join(cookie_values)):
                    return True
            return False

        # 校验受保护接口的 Cookie/Bearer 鉴权状态，未授权返回 401
        def _check_auth(self) -> bool:
            if not auth_required:
                return True
            try:
                ok = self._is_authenticated()
            except ValueError as error:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"鉴权存储异常：{error}"})
                return False
            if not ok:
                self._send_json(
                    HTTPStatus.UNAUTHORIZED,
                    {"error": "未授权访问，请通过登录链接登录或提供有效的 Bearer Token。"},
                    extra_headers={"WWW-Authenticate": "Bearer"},
                )
                return False
            return True

        # 校验 Host、可选鉴权及同源 Origin / Sec-Fetch-Site，拦截 DNS Rebinding、未授权访问与 CSRF
        def _check_request_boundary(self, *, check_origin: bool, check_auth: bool = True) -> bool:
            sock_host = self._socket_local_host() if is_wildcard_bind else None
            allowed_hosts, allowed_origins = _allowed_hosts_and_origins(
                host,
                self.server.server_port,
                extra_host=sock_host,
                extra_ports=extra_ports,
            )

            host_headers = self._get_header_values("Host")
            if len(host_headers) != 1 or host_headers[0].strip().lower() not in allowed_hosts:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "非法的 Host 请求头。"})
                return False

            if check_origin:
                sec_fetch_sites = [v.strip().lower() for v in self._get_header_values("Sec-Fetch-Site")]
                if len(sec_fetch_sites) > 1 or (
                    sec_fetch_sites and sec_fetch_sites[0] not in ALLOWED_SEC_FETCH_SITES
                ):
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "禁止跨站访问本地接口。"})
                    return False

                origin_headers = self._get_header_values("Origin")
                if len(origin_headers) > 1:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "非法的 Origin 请求头。"})
                    return False
                if origin_headers and origin_headers[0].strip().lower() not in allowed_origins:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "禁止跨源访问本地接口。"})
                    return False

            if check_auth and not self._check_auth():
                return False

            return True

        # 校验 POST 请求是否显式携带唯一且无逗号折叠的 application/json 主媒体类型
        def _is_json_content_type(self) -> bool:
            ct_headers = self._get_header_values("Content-Type")
            if len(ct_headers) != 1 or "," in ct_headers[0]:
                return False
            media_type = ct_headers[0].split(";", 1)[0].strip().lower()
            return media_type == "application/json"

        # 读取并校验 JSON 请求体（先校验 Content-Type 再限制最大字节数防止异常大包）
        def _read_json_body(self) -> dict[str, object]:
            if not self._is_json_content_type():
                raise _UnsupportedMediaTypeError("Content-Type 必须为 application/json。")
            length_raw = self.headers.get("Content-Length", "0").strip()
            try:
                length = int(length_raw)
            except ValueError as error:
                raise ValueError("无效的 Content-Length。") from error
            if length < 0 or length > MAX_REQUEST_BYTES:
                raise ValueError("请求体大小超出限制。")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("请求体必须是 JSON 对象。")
            return parsed

        # 处理页面加载与只读查询接口（/、/api/auth/status、/api/status、/api/sessions、/api/history、/api/memory、/api/telegram、/api/watch、/api/jobs）
        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            is_static_shell = parsed.path in {"/", "/index.html"}
            is_auth_status = parsed.path == "/api/auth/status"
            is_api = parsed.path == "/api" or parsed.path.startswith("/api/")
            if not self._check_request_boundary(
                check_origin=is_api,
                check_auth=not (is_static_shell or is_auth_status),
            ):
                return
            if is_static_shell:
                data = ui_html.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self._send_security_headers()
                self.end_headers()
                self.wfile.write(data)
                return
            if is_auth_status:
                try:
                    authenticated = self._is_authenticated()
                except ValueError as error:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"鉴权存储异常：{error}"})
                    return
                self._send_json(
                    HTTPStatus.OK,
                    {"auth_required": auth_required, "authenticated": authenticated},
                )
                return
            if parsed.path == "/api/events":
                self._handle_events_sse()
                return
            if parsed.path == "/api/status":
                self._send_json(HTTPStatus.OK, app.status())
                return
            if parsed.path == "/api/memory":
                self._send_json(HTTPStatus.OK, {"overview": app.memory_overview()})
                return
            if parsed.path == "/api/models":
                self._send_json(HTTPStatus.OK, app.models_overview())
                return
            if parsed.path == "/api/sessions":
                qs = parse_qs(parsed.query)
                raw_limit = (qs.get("limit") or ["50"])[0].strip()
                try:
                    limit = int(raw_limit)
                except ValueError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "limit 必须是正整数。"})
                    return
                if limit <= 0:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "limit 必须是正整数。"})
                    return
                sessions = app.state.list_sessions(
                    limit=min(limit, 100),
                    exclude_prefixes=("telegram:",),
                )
                self._send_json(HTTPStatus.OK, {"sessions": sessions})
                return
            if parsed.path == "/api/history":
                qs = parse_qs(parsed.query)
                chat_id = (qs.get("chat_id") or ["web"])[0].strip() or "web"
                compaction, msgs = app.state.get_context_snapshot(chat_id, limit=40)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "chat_id": chat_id,
                        "summary": compaction.get("summary") or "",
                        "messages": msgs,
                    },
                )
                return
            if parsed.path == "/api/telegram":
                if proactive_runtime is None:
                    self._send_json(HTTPStatus.OK, _unavailable_telegram_status())
                else:
                    self._send_json(HTTPStatus.OK, {"available": True, **proactive_runtime.status()})
                return
            if parsed.path == "/api/watch":
                try:
                    payload: dict[str, object] = {
                        "watch_md": app.watch_store.read_watch_instructions(),
                        "inbox_md": app.watch_store.read_inbox(),
                        "day_log": app.watch_store.read_day_log(),
                        "today": app.watch_store.now().date().isoformat(),
                        "summary": app.watch_store.status_summary(),
                    }
                except (ValueError, WatchStoreError) as error:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
                    return
                self._send_json(HTTPStatus.OK, payload)
                return
            if parsed.path == "/api/jobs":
                qs = parse_qs(parsed.query)
                active_only = (qs.get("active_only") or ["0"])[0].strip().lower() in {"1", "true", "yes"}
                jobs = sorted(
                    app.schedule_store.list_jobs(active_only=active_only),
                    key=lambda j: (j.status != "active", j.next_run_at, j.job_id),
                )
                self._send_json(HTTPStatus.OK, {"jobs": [j.to_dict() for j in jobs]})
                return
            if parsed.path == "/api/workspace/file":
                qs = parse_qs(parsed.query)
                raw_rel = (qs.get("path") or [""])[0]
                if not raw_rel.strip():
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "缺少文件路径参数 path。"})
                    return
                try:
                    stream, outbound = open_workspace_file(
                        app.memory.workspace_dir,
                        raw_rel,
                        max_bytes=MAX_ATTACHMENT_BYTES,
                        data_root=app.data_root,
                    )
                except ValueError as error:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
                    return
                try:
                    with stream:
                        dl_mime = (
                            "application/octet-stream"
                            if outbound.media_type in _ACTIVE_WEB_MIME_TYPES
                            else outbound.media_type
                        )
                        self.send_response(HTTPStatus.OK)
                        self.send_header("Content-Type", dl_mime)
                        self.send_header("Content-Length", str(outbound.size_bytes))
                        self.send_header(
                            "Content-Disposition",
                            format_content_disposition_attachment(outbound.filename),
                        )
                        self.send_header("Cache-Control", "private, no-store")
                        self.send_header("X-Content-Type-Options", "nosniff")
                        self.send_header("X-Frame-Options", "DENY")
                        self.send_header("Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'")
                        self.end_headers()
                        remaining = outbound.size_bytes
                        while remaining > 0:
                            chunk = stream.read(min(_DOWNLOAD_CHUNK_BYTES, remaining))
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            remaining -= len(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"未知接口：{parsed.path}"})

        # 处理对话、一次性登录换 Cookie、附件上传、模型/Telegram 配置、嘱托写盘与任务取消等写接口
        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            is_unauth_post = parsed.path in {"/api/auth/ticket", "/api/auth/logout"}
            if not self._check_request_boundary(check_origin=True, check_auth=not is_unauth_post):
                return

            if parsed.path == "/api/uploads":
                if self._get_header_values("Transfer-Encoding"):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "上传接口不支持 Transfer-Encoding，请提供明确 Content-Length。"})
                    return
                cl_values = self._get_header_values("Content-Length")
                if len(cl_values) != 1:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "必须提供唯一的 Content-Length 请求头。"})
                    return
                raw_cl = cl_values[0].strip()
                if not raw_cl or not raw_cl.isascii() or not raw_cl.isdigit():
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "无效的 Content-Length 请求头。"})
                    return
                length = int(raw_cl)
                if length <= 0:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "上传内容不能为空。"})
                    return
                if length > MAX_ATTACHMENT_BYTES:
                    self._send_json(
                        HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                        {"error": f"上传文件大小超过上限（最大 {MAX_ATTACHMENT_BYTES // (1024 * 1024)} MiB）。"},
                    )
                    return
                raw_x_filename = str(self.headers.get("X-Filename") or "").strip()
                if not raw_x_filename:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "缺少 X-Filename 请求头。"})
                    return
                raw_filename = unquote(raw_x_filename)
                raw_ct = str(self.headers.get("Content-Type") or "").strip()
                bounded = _BoundedRequestStream(self.rfile, length)
                try:
                    meta = save_uploaded_stream(
                        app.memory.workspace_dir,
                        bounded,
                        filename=raw_filename,
                        media_type=raw_ct,
                        max_bytes=MAX_ATTACHMENT_BYTES,
                    )
                except ValueError as error:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
                    return
                self._send_json(HTTPStatus.OK, meta.to_dict())
                return

            try:
                body = self._read_json_body()
            except _UnsupportedMediaTypeError as error:
                self._send_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": str(error)})
                return
            except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as error:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
                return

            if parsed.path == "/api/auth/ticket":
                if auth_store is None:
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "当前服务未启用一次性登录票据。"})
                    return
                raw_ticket = body.get("ticket")
                if not isinstance(raw_ticket, str) or not raw_ticket.strip():
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "登录票据无效或为空。"})
                    return
                try:
                    session_token = auth_store.redeem_ticket(raw_ticket)
                except ValueError as error:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"鉴权存储异常：{error}"})
                    return
                if session_token is None:
                    self._send_json(
                        HTTPStatus.UNAUTHORIZED,
                        {"error": "登录链接无效、已过期或已被使用，请重新生成。"},
                    )
                    return
                self._send_json(
                    HTTPStatus.OK,
                    {"ok": True},
                    extra_headers={
                        "Set-Cookie": format_set_cookie_header(
                            session_token, max_age=auth_store.session_ttl_seconds
                        )
                    },
                )
                return

            if parsed.path == "/api/auth/logout":
                self._send_json(
                    HTTPStatus.OK,
                    {"ok": True},
                    extra_headers={"Set-Cookie": format_clear_cookie_header()},
                )
                return

            if parsed.path == "/api/chat":
                chat_id = str(body.get("chat_id") or "web").strip() or "web"
                try:
                    message = _compose_chat_input_with_attachments(
                        app, str(body.get("message") or ""), body.get("attachments")
                    )
                    result = app.chat(message, chat_id=chat_id)
                except ValueError as error:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
                    return
                except LLMNotConfigured as error:
                    self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(error)})
                    return
                except StreamAbortedError as error:
                    self._send_json(HTTPStatus.CONFLICT, {"error": str(error), "aborted": True})
                    return
                except Exception as error:  # noqa: BLE001
                    self._send_json(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        {"error": f"对话执行失败：{type(error).__name__}: {error}"},
                    )
                    return
                self._send_json(HTTPStatus.OK, result)
                return

            if parsed.path == "/api/chat/stream":
                chat_id = str(body.get("chat_id") or "web").strip() or "web"
                try:
                    message = _compose_chat_input_with_attachments(
                        app, str(body.get("message") or ""), body.get("attachments")
                    )
                    frames = app.stream_chat(message, chat_id=chat_id)
                except ValueError as error:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
                    return
                except LLMNotConfigured as error:
                    self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(error)})
                    return
                self.close_connection = True
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self._send_security_headers()
                self.end_headers()
                try:
                    with contextlib.closing(frames):
                        for frame in frames:
                            ev_name = (
                                "tool_execution_update"
                                if frame.get("type") == "tool_execution_update"
                                else None
                            )
                            self._send_sse_frame(frame, event_name=ev_name)
                except (BrokenPipeError, ConnectionResetError):
                    return
                except Exception as error:  # noqa: BLE001
                    try:
                        self._send_sse_frame(
                            {"type": "error", "error": f"对话执行失败：{type(error).__name__}: {error}"}
                        )
                    except OSError:
                        return
                return

            if parsed.path == "/api/chat/abort":
                chat_id = str(body.get("chat_id") or "web").strip() or "web"
                aborted = app.abort_turn(chat_id, reason="用户已停止生成")
                self._send_json(HTTPStatus.OK, {"ok": True, "chat_id": chat_id, "aborted": aborted})
                return

            if parsed.path == "/api/refresh":
                chat_id = str(body.get("chat_id") or "web").strip() or "web"
                app.reset_session_prompt(chat_id)
                self._send_json(HTTPStatus.OK, {"ok": True, "chat_id": chat_id})
                return

            if parsed.path == "/api/models/setup":
                raw_key_for_redact = _extract_secret_for_redact(body, "api_key")
                try:
                    configured = app.configure_model(
                        preset=_opt_str(body, "preset") or "",
                        api_key=_opt_str(body, "api_key") or "",
                        model=_opt_str(body, "model") or "",
                        base_url=_opt_str(body, "base_url") or "",
                        name=_opt_str(body, "name") or "",
                    )
                except ValueError as error:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": _redact_error_with_tokens(str(error), raw_key_for_redact)},
                    )
                    return
                self._send_json(
                    HTTPStatus.OK,
                    {"ok": True, "configured": configured, "status": app.status()},
                )
                return

            if parsed.path == "/api/models/test":
                raw_key_for_redact = _extract_secret_for_redact(body, "api_key")
                try:
                    timeout_opt = _opt_float(body, "timeout")
                    result = app.test_model_connection(
                        preset=_opt_str(body, "preset") or "",
                        api_key=_opt_str(body, "api_key") or "",
                        model=_opt_str(body, "model") or "",
                        base_url=_opt_str(body, "base_url") or "",
                        name=_opt_str(body, "name") or "",
                        timeout=timeout_opt if timeout_opt is not None else 15.0,
                    )
                except ValueError as error:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": _redact_error_with_tokens(str(error), raw_key_for_redact)},
                    )
                    return
                self._send_json(HTTPStatus.OK, result)
                return

            if parsed.path == "/api/telegram/test":
                if proactive_runtime is None:
                    self._send_json(
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        {"error": "当前未启用主动值班运行时（请使用 --enable-proactive 启动）。"},
                    )
                    return
                raw_token_for_redact = _extract_secret_for_redact(body, "bot_token")
                raw_proxy_for_redact = body.get("proxy_url") if isinstance(body.get("proxy_url"), str) else ""
                saved_token_for_redact = ""
                try:
                    raw_token = (_opt_str(body, "bot_token") or "").strip()
                    saved: TelegramStoredConfig | None = None
                    if not raw_token or "proxy_url" not in body or "api_base" not in body:
                        with contextlib.suppress(ValueError):
                            saved = load_telegram_config(proactive_runtime.config_path)
                    if saved is not None:
                        saved_token_for_redact = saved.bot_token
                    effective_bot_token = raw_token or (saved.bot_token if saved is not None else "")
                    chat_id = (_opt_str(body, "allowed_chat_id") or "").strip() or (
                        saved.allowed_chat_id if saved is not None else ""
                    )
                    if "proxy_url" in body and body["proxy_url"] is not None:
                        proxy_url = _opt_str(body, "proxy_url") or ""
                    else:
                        proxy_url = saved.proxy_url if saved is not None else ""
                    raw_api = (_opt_str(body, "api_base") or "").strip()
                    api_base = raw_api or (saved.api_base if saved is not None else DEFAULT_TELEGRAM_API_BASE)
                    send_msg = _opt_bool(body, "send_test_message")
                    result = proactive_runtime.test_connection(
                        bot_token=effective_bot_token,
                        allowed_chat_id=chat_id,
                        proxy_url=proxy_url,
                        api_base=api_base,
                        send_test_message=bool(send_msg) if send_msg is not None else False,
                    )
                except ValueError as error:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {
                            "error": _redact_error_with_tokens(
                                str(error),
                                raw_token_for_redact,
                                saved_token_for_redact,
                                proxy_url=raw_proxy_for_redact,
                            )
                        },
                    )
                    return
                self._send_json(HTTPStatus.OK, result)
                return

            if parsed.path == "/api/telegram/detect-chat-id":
                if proactive_runtime is None:
                    self._send_json(
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        {"error": "当前未启用主动值班运行时（请使用 --enable-proactive 启动）。"},
                    )
                    return
                raw_token_for_redact = _extract_secret_for_redact(body, "bot_token")
                raw_proxy_for_redact = body.get("proxy_url") if isinstance(body.get("proxy_url"), str) else ""
                try:
                    raw_token = (_opt_str(body, "bot_token") or "").strip()
                    proxy_opt = (
                        _opt_str(body, "proxy_url")
                        if "proxy_url" in body and body["proxy_url"] is not None
                        else None
                    )
                    raw_api = (_opt_str(body, "api_base") or "").strip()
                    result = proactive_runtime.detect_chat_id(
                        bot_token=raw_token,
                        proxy_url=proxy_opt,
                        api_base=raw_api,
                    )
                except ValueError as error:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {
                            "error": _redact_error_with_tokens(
                                str(error),
                                raw_token_for_redact,
                                proxy_url=raw_proxy_for_redact,
                            )
                        },
                    )
                    return
                self._send_json(HTTPStatus.OK, result)
                return

            if parsed.path == "/api/telegram/setup":
                if proactive_runtime is None:
                    self._send_json(
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        {"error": "当前未启用主动值班运行时（请使用 --enable-proactive 启动）。"},
                    )
                    return
                raw_token_for_redact = _extract_secret_for_redact(body, "bot_token")
                raw_proxy_for_redact = body.get("proxy_url") if isinstance(body.get("proxy_url"), str) else ""
                has_explicit_token = isinstance(body.get("bot_token"), str) and bool(body["bot_token"].strip())
                saved_token_for_redact = ""
                try:
                    saved = None
                    try:
                        saved = load_telegram_config(proactive_runtime.config_path)
                    except ValueError:
                        if not has_explicit_token:
                            raise
                    if saved is not None:
                        saved_token_for_redact = saved.bot_token
                    cfg = _build_telegram_config_from_body(body, saved)
                    tg_status = proactive_runtime.configure_and_apply(cfg)
                except ValueError as error:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {
                            "error": _redact_error_with_tokens(
                                str(error),
                                raw_token_for_redact,
                                saved_token_for_redact,
                                proxy_url=raw_proxy_for_redact,
                            )
                        },
                    )
                    return
                except RuntimeError as error:
                    self._send_json(
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        {
                            "error": _redact_error_with_tokens(
                                str(error),
                                raw_token_for_redact,
                                saved_token_for_redact,
                                proxy_url=raw_proxy_for_redact,
                            )
                        },
                    )
                    return
                self._send_json(
                    HTTPStatus.OK,
                    {"ok": True, "telegram": {"available": True, **tg_status}},
                )
                return

            if parsed.path == "/api/watch/instructions":
                content = body.get("content")
                if not isinstance(content, str):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "content 必须是字符串。"})
                    return
                try:
                    saved_md = app.watch_store.write_watch_instructions(content)
                except (ValueError, WatchStoreError) as error:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
                    return
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "watch_md": saved_md,
                        "summary": app.watch_store.status_summary(),
                    },
                )
                return

            if parsed.path == "/api/jobs/cancel":
                raw_job_id = body.get("job_id")
                job_id = raw_job_id.strip() if isinstance(raw_job_id, str) else ""
                if not job_id:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "job_id 不能为空。"})
                    return
                try:
                    existing_job = app.schedule_store.get_job(job_id)
                except KeyError as error:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(error)})
                    return
                raw_chat = body.get("chat_id")
                target_chat_id = (
                    raw_chat.strip() if isinstance(raw_chat, str) and raw_chat.strip() else existing_job.chat_id
                )
                try:
                    cancelled = app.schedule_store.cancel_job(job_id, chat_id=target_chat_id)
                except ValueError as error:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
                    return
                self._send_json(HTTPStatus.OK, {"ok": True, "job": cancelled.to_dict()})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"未知接口：{parsed.path}"})

    if is_ipv6:
        return _IPv6WebChatHTTPServer(
            (clean_bind_host, port),
            WebChatHandler,
            event_bus=app.event_bus,
        )

    return _WebChatHTTPServer(
        (clean_bind_host or host.strip(), port),
        WebChatHandler,
        event_bus=app.event_bus,
    )


# 命令行启动入口：支持 --login-url 即时出链、一次性登录鉴权、主动值班运行时与异步信号安全优雅停机
def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="启动 My Helper 本地网页对话与主动值班控制台（纯标准库）")
    parser.add_argument("--data-dir", type=Path, default=None, help="数据目录路径（默认读取 MY_HELPER_DATA 或 data/）")
    parser.add_argument("--config-dir", type=Path, default=None, help="配置目录路径（默认读取 MY_HELPER_CONFIG 或 config/）")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址（默认仅本机 127.0.0.1）")
    parser.add_argument("--port", type=int, default=8765, help="监听端口（默认 8765）")
    parser.add_argument(
        "--public-port",
        type=int,
        default=None,
        help="对外映射端口（默认读取 MY_HELPER_PUBLIC_PORT，否则沿用 --port）",
    )
    parser.add_argument("--model", default=None, help="指定 models.dsl 或 models.json 中的模型名称")
    parser.add_argument("--consolidator-model", default=None, help="指定后台记忆沉淀专用模型名称")
    parser.add_argument("--auth-token", default=None, help="设置 Bearer 访问令牌（默认读取 MY_HELPER_WEB_TOKEN）")
    parser.add_argument(
        "--require-auth",
        action="store_true",
        help="启用一次性登录链接（默认 10 分钟）与 HttpOnly Cookie 鉴权（同时兼容 --auth-token / MY_HELPER_WEB_TOKEN 的 Bearer 鉴权）",
    )
    parser.add_argument(
        "--enable-proactive",
        action="store_true",
        help="同时托管 Telegram 轮询、定时调度与值班守护运行时（未配置时安全空闲待命）",
    )
    parser.add_argument(
        "--login-url",
        action="store_true",
        help="仅签发一条一次性登录链接（默认 10 分钟）并立即退出（无需启动完整应用）",
    )
    parser.add_argument(
        "--ticket-ttl",
        type=int,
        default=None,
        help=f"一次性登录链接有效期（秒，正整数，默认 {DEFAULT_TICKET_TTL_SECONDS} 秒即 10 分钟）",
    )
    parser.add_argument("--open", action="store_true", help="启动后自动打开系统默认浏览器")
    args = parser.parse_args(argv)

    ticket_ttl = (
        require_positive_int(args.ticket_ttl, "--ticket-ttl")
        if args.ticket_ttl is not None
        else DEFAULT_TICKET_TTL_SECONDS
    )

    if args.login_url:
        data_dir = args.data_dir if args.data_dir is not None else Path(os.getenv("MY_HELPER_DATA", "data"))
        pub_port = _resolve_public_port(args.public_port, fallback_port=args.port)
        assert pub_port is not None
        store = WebAuthStore(data_dir, ticket_ttl_seconds=ticket_ttl)
        print(store.build_login_url(f"http://127.0.0.1:{pub_port}", ttl_seconds=ticket_ttl), flush=True)
        return 0

    _warn_if_non_loopback(args.host)
    explicit_public_port = _resolve_public_port(args.public_port)
    app = build_app(
        data_root=args.data_dir,
        config_root=args.config_dir,
        model_name=args.model,
        consolidator_model=args.consolidator_model,
    )
    auth_store = WebAuthStore(app.data_root, ticket_ttl_seconds=ticket_ttl) if args.require_auth else None
    proactive_runtime = ProactiveRuntime(app) if args.enable_proactive else None

    shutdown_lock = threading.Lock()
    shutdown_requested = False
    active_server: ThreadingHTTPServer | None = None
    server: ThreadingHTTPServer | None = None

    # 收到 SIGINT/SIGTERM 时先关闭事件总线唤醒 SSE、取消在途对话、关闭主动守护并唤醒 HTTP 主循环，彻底避免 server_close 死锁
    def _on_shutdown() -> None:
        nonlocal shutdown_requested
        with shutdown_lock:
            shutdown_requested = True
            srv = active_server
        app.event_bus.close()
        app.session_runtime.abort_all(reason="服务正在关闭")
        if proactive_runtime is not None:
            proactive_runtime.close(timeout=5.0)
        if srv is not None:
            srv.shutdown()

    try:
        with install_graceful_shutdown(_on_shutdown, label="web"):
            if proactive_runtime is not None:
                try:
                    proactive_runtime.start_from_saved_or_env()
                except ValueError as error:
                    safe_err = redact_telegram_token(str(error))
                    print(
                        f"[proactive] 已存 Telegram 配置异常，将在网页设置页展示错误：{safe_err}",
                        file=sys.stderr,
                        flush=True,
                    )
                except RuntimeError:
                    with shutdown_lock:
                        if shutdown_requested:
                            return 0
                    raise

            with shutdown_lock:
                if shutdown_requested:
                    return 0

            server = create_web_server(
                app,
                host=args.host,
                port=args.port,
                auth_token=args.auth_token,
                auth_store=auth_store,
                proactive_runtime=proactive_runtime,
                public_port=explicit_public_port,
            )
            clean_host, is_ipv6 = _parse_bind_host(args.host)
            url_host = f"[{clean_host}]" if is_ipv6 else (clean_host or args.host)
            display_port = explicit_public_port if explicit_public_port is not None else server.server_port
            url = f"http://{url_host}:{server.server_port}"
            print(f"My Helper 本地网页对话已启动：{url}", flush=True)
            open_url = url
            if auth_store is not None:
                login_url = auth_store.build_login_url(f"http://127.0.0.1:{display_port}", ttl_seconds=ticket_ttl)
                open_url = login_url
                ttl_label = f"{ticket_ttl // 60} 分钟" if ticket_ttl % 60 == 0 else f"{ticket_ttl} 秒"
                print(f"[auth] {ttl_label}一次性登录链接（用后即失效）：{login_url}", file=sys.stderr, flush=True)
            print("按 Ctrl+C 停止服务（退出前会自动等待后台记忆沉淀完成）。", flush=True)
            if args.open:
                webbrowser.open(open_url)

            with shutdown_lock:
                if shutdown_requested:
                    return 0
                active_server = server

            try:
                server.serve_forever()
            except KeyboardInterrupt:
                print("\n正在收尾并关闭服务…", flush=True)
    finally:
        app.event_bus.close()
        app.session_runtime.abort_all(reason="服务正在关闭")
        if proactive_runtime is not None:
            proactive_runtime.close(timeout=5.0)
        if server is not None:
            server.server_close()
        app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
