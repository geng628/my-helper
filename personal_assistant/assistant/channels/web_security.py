"""WebChannel 安全边界、主机/端口/同源校验、鉴权判定与有界 JSON 请求解析单源模块。"""
from __future__ import annotations

import ipaddress
import json
import os
import posixpath
import sys
from collections.abc import Callable, Mapping, Sequence
from typing import TextIO

from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from personal_assistant.assistant.channels import matches_chat_namespace
from personal_assistant.assistant.web_auth import WebAuthStore, verify_bearer_header
from personal_assistant.shared.primitives import require_positive_int

MAX_REQUEST_BYTES = 256 * 1024
WEB_CHAT_PREFIXES: tuple[str, ...] = ("web", "web-", "default")
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "[::1]")
ALLOWED_SEC_FETCH_SITES = frozenset({"same-origin", "none"})
_STATIC_ALLOWED_EXTS: Mapping[str, str] = {"css": ".css", "js": ".js"}
_STATIC_FORBIDDEN_TOKENS: tuple[str, ...] = ("..", "%2e", "\\", "%5c", "%00", "\x00", "%2f")

__all__ = [
    "ALLOWED_SEC_FETCH_SITES",
    "LOOPBACK_HOSTS",
    "MAX_REQUEST_BYTES",
    "WEB_CHAT_PREFIXES",
    "WebSecurityBoundary",
    "_SecurityBoundaryASGI",
    "_UnsupportedMediaTypeError",
    "_allowed_hosts_and_origins",
    "_is_loopback_host",
    "_opt_bool",
    "_opt_float",
    "_opt_int",
    "_opt_str",
    "_parse_bind_host",
    "_resolve_public_port",
    "_socket_local_host_from_scope",
    "_validate_listen_port",
    "_validate_port",
    "_warn_if_non_loopback",
    "is_local_owner_chat_id",
    "json_response",
    "read_json_body",
    "read_json_or_error",
]


# 标记 POST 请求 Content-Type 非 application/json 时的 415 协议错误
class _UnsupportedMediaTypeError(ValueError):
    pass


# 判断会话标识是否属于本机单人拥有者的网页本地会话（单源复用 channels.matches_chat_namespace，严禁放行未授权外部通道）
def is_local_owner_chat_id(chat_id: str) -> bool:
    return matches_chat_namespace(chat_id, WEB_CHAT_PREFIXES)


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


# 校验 TCP 端口号范围（1..65535，拒绝布尔值与越界端口）
def _validate_port(value: object, name: str) -> int:
    port = require_positive_int(value, name)
    if port > 65535:
        raise ValueError(f"{name} 必须在 1~65535 之间：{port}")
    return port


# 校验监听端口号（允许 0 表示由内核分配临时回环端口，拒绝布尔与越界）
def _validate_listen_port(value: object, name: str = "port") -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > 65535:
        raise ValueError(f"{name} 必须是 0~65535 之间的整数：{value!r}")
    return value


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


# 从 ASGI scope["server"] 提取当前连接落地的本机 IP（供通配绑定放行本机局域网 Host/Origin）
def _socket_local_host_from_scope(scope: Scope) -> str | None:
    server = scope.get("server")
    if not isinstance(server, (tuple, list)) or not server:
        return None
    raw_host = str(server[0] or "").split("%", 1)[0].strip().strip("[]")
    if not raw_host:
        return None
    try:
        ip = ipaddress.ip_address(raw_host)
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        return f"[{ip}]" if ip.version == 6 else str(ip)
    except ValueError:
        return None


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


# 构造带统一 Cache-Control 与可选额外响应头的 UTF-8 JSON 响应
def json_response(
    status_code: int,
    payload: Mapping[str, object],
    *,
    extra_headers: dict[str, str] | None = None,
) -> JSONResponse:
    headers: dict[str, str] = {"Cache-Control": "no-store"}
    if extra_headers:
        headers.update(extra_headers)
    return JSONResponse(content=dict(payload), status_code=status_code, headers=headers)


# 校验唯一且无逗号折叠的 application/json Content-Type，并有界读取解析 JSON 对象请求体
async def read_json_body(request: Request) -> dict[str, object]:
    ct_headers = request.headers.getlist("content-type")
    if len(ct_headers) != 1 or "," in ct_headers[0]:
        raise _UnsupportedMediaTypeError("Content-Type 必须为 application/json。")
    media_type = ct_headers[0].split(";", 1)[0].strip().lower()
    if media_type != "application/json":
        raise _UnsupportedMediaTypeError("Content-Type 必须为 application/json。")

    cl_headers = request.headers.getlist("content-length")
    if len(cl_headers) > 1:
        raise ValueError("存在重复的 Content-Length 请求头。")
    if len(cl_headers) == 1:
        raw_cl = cl_headers[0].strip()
        try:
            declared_len = int(raw_cl)
        except ValueError as exc:
            raise ValueError("无效的 Content-Length。") from exc
        if declared_len < 0 or declared_len > MAX_REQUEST_BYTES:
            raise ValueError("请求体大小超出限制。")

    buf = bytearray()
    try:
        async for chunk in request.stream():
            if not chunk:
                continue
            if len(buf) + len(chunk) > MAX_REQUEST_BYTES:
                raise ValueError("请求体大小超出限制。")
            buf.extend(chunk)
    except ClientDisconnect as exc:
        raise ValueError("请求体传输中断。") from exc

    raw = bytes(buf) if buf else b"{}"
    parsed = json.loads(raw.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("请求体必须是 JSON 对象。")
    return parsed


# 统一读取并解析 JSON 请求体，失败时直接返回对应的 415 或 400 JSON 错误响应
async def read_json_or_error(request: Request) -> tuple[dict[str, object] | None, Response | None]:
    try:
        return await read_json_body(request), None
    except _UnsupportedMediaTypeError as exc:
        return None, json_response(415, {"error": str(exc)})
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, json_response(400, {"error": str(exc)})


# Web 安全边界单源状态：集中持有监听地址、实际绑定端口、鉴权配置与本地命名空间归属谓词
class WebSecurityBoundary:
    # 初始化绑定地址、监听端口、外部映射端口、鉴权凭据与脱敏回调
    def __init__(
        self,
        *,
        host: str,
        port: int,
        extra_ports: tuple[int, ...],
        effective_token: str,
        auth_store: WebAuthStore | None,
        chat_prefixes: tuple[str, ...],
        redact_text: Callable[[str], str],
    ) -> None:
        self.host = host
        self.port = port
        clean_bind_host, is_ipv6 = _parse_bind_host(host)
        self.clean_bind_host = clean_bind_host
        self.is_ipv6 = is_ipv6
        self.is_wildcard_bind = clean_bind_host in {"", "0.0.0.0", "::"}
        self.bound_port: int | None = None
        self.extra_ports = extra_ports
        self.effective_token = effective_token
        self.auth_store = auth_store
        self.auth_required = bool(effective_token) or auth_store is not None
        self.chat_prefixes = chat_prefixes
        self._redact_text = redact_text

    # 判断指定会话是否属于网页本地主控命名空间
    def owns(self, chat_id: str) -> bool:
        return matches_chat_namespace(chat_id, self.chat_prefixes)

    # 确定当前请求用于 Host/Origin 白名单计算的逻辑监听端口（兼容 Uvicorn 与 ASGITransport）
    def effective_listen_port(self, request: Request) -> int:
        if self.bound_port is not None and self.bound_port > 0:
            return self.bound_port
        server = request.scope.get("server")
        if isinstance(server, (tuple, list)) and len(server) >= 2:
            raw_port = server[1]
            if isinstance(raw_port, int) and not isinstance(raw_port, bool) and raw_port > 0:
                return raw_port
        return self.port if self.port > 0 else 80

    # 判断当前请求是否已通过 HttpOnly 会话 Cookie 或 Bearer Token 鉴权
    def is_authenticated(self, request: Request) -> bool:
        if not self.auth_required:
            return True
        auth_headers = request.headers.getlist("authorization")
        if len(auth_headers) == 1:
            if self.auth_store is not None:
                if self.auth_store.verify_bearer(auth_headers[0], extra_token=self.effective_token):
                    return True
            elif verify_bearer_header(auth_headers[0], (self.effective_token,)):
                return True
        if self.auth_store is not None:
            cookie_values = request.headers.getlist("cookie")
            if self.auth_store.verify_session_cookie("; ".join(cookie_values)):
                return True
        return False

    # 故障关闭校验 Host、Sec-Fetch-Site、Origin 与可选鉴权状态；放行返回 None，拦截返回对应错误 Response
    def check_request_boundary(
        self,
        request: Request,
        *,
        check_origin: bool,
        check_auth: bool,
    ) -> Response | None:
        sock_host = _socket_local_host_from_scope(request.scope) if self.is_wildcard_bind else None
        allowed_hosts, allowed_origins = _allowed_hosts_and_origins(
            self.host,
            self.effective_listen_port(request),
            extra_host=sock_host,
            extra_ports=self.extra_ports,
        )

        host_headers = request.headers.getlist("host")
        if len(host_headers) != 1 or host_headers[0].strip().lower() not in allowed_hosts:
            return json_response(403, {"error": "非法的 Host 请求头。"})

        if check_origin:
            sec_fetch_sites = [v.strip().lower() for v in request.headers.getlist("sec-fetch-site")]
            if len(sec_fetch_sites) > 1 or (
                sec_fetch_sites and sec_fetch_sites[0] not in ALLOWED_SEC_FETCH_SITES
            ):
                return json_response(403, {"error": "禁止跨站访问本地接口。"})

            origin_headers = request.headers.getlist("origin")
            if len(origin_headers) > 1:
                return json_response(403, {"error": "非法的 Origin 请求头。"})
            if origin_headers and origin_headers[0].strip().lower() not in allowed_origins:
                return json_response(403, {"error": "禁止跨源访问本地接口。"})

        if check_auth and self.auth_required:
            try:
                ok = self.is_authenticated(request)
            except ValueError as exc:
                safe_err = self._redact_text(str(exc))
                return json_response(500, {"error": f"鉴权存储异常：{safe_err}"})
            if not ok:
                return json_response(
                    401,
                    {"error": "未授权访问，请通过登录链接登录或提供有效的 Bearer Token。"},
                    extra_headers={"WWW-Authenticate": "Bearer"},
                )
        return None


# 严格校验 GET /static/* 是否为允许免鉴权的 css/*.css 或 js/*.js 静态路径（同步拒绝 raw_path 与解码路径中的穿越、%2e、反斜杠与 NUL）
def _is_safe_static_asset_path(scope: Scope, path: str) -> bool:
    if not path.startswith("/static/"):
        return False
    if any(tok in path.lower() for tok in _STATIC_FORBIDDEN_TOKENS):
        return False
    raw_path = scope.get("raw_path")
    if isinstance(raw_path, (bytes, bytearray)) and raw_path:
        raw_lower = raw_path.decode("latin-1").lower()
        if not raw_lower.startswith("/static/") or any(tok in raw_lower for tok in _STATIC_FORBIDDEN_TOKENS):
            return False
    if posixpath.normpath(path) != path:
        return False
    parts = path[len("/static/") :].split("/")
    if len(parts) != 2:
        return False
    subdir, filename = parts
    ext = _STATIC_ALLOWED_EXTS.get(subdir)
    return bool(ext and filename and not filename.startswith(".") and len(filename) > len(ext) and filename.endswith(ext))


# 纯 ASGI 安全边界与响应头中间件：全路径零缓冲执行 Host/Origin/Sec-Fetch-Site/Auth 故障关闭门禁并附加防劫持响应头
class _SecurityBoundaryASGI:
    # 绑定底层 Starlette ASGI 应用与统一安全边界策略对象
    def __init__(self, inner: ASGIApp, boundary: WebSecurityBoundary) -> None:
        self._inner = inner
        self._boundary = boundary

    # 拦截每个 HTTP 请求执行统一安全门禁，并为下游响应补齐防嗅探/防点击劫持安全头
    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._inner(scope, receive, send)
            return

        request = Request(scope, receive=receive)
        path = request.url.path
        method = request.method.upper()
        is_static_shell = method == "GET" and (
            path in {"/", "/index.html"} or _is_safe_static_asset_path(scope, path)
        )
        is_unauth_get = method == "GET" and path in {"/api/auth/status", "/api/health"}
        is_unauth_post = method == "POST" and path in {"/api/auth/ticket", "/api/auth/logout"}
        is_api = path == "/api" or path.startswith("/api/")

        denied = self._boundary.check_request_boundary(
            request,
            check_origin=is_api,
            check_auth=not (is_static_shell or is_unauth_get or is_unauth_post),
        )
        if denied is not None:
            await denied(scope, receive, send)
            return

        # 包装 ASGI send，确保所有正常或异常响应均携带防嗅探与防点击劫持响应头
        async def _send_with_security_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                raw_headers = list(message.get("headers", ()))
                present = {k.lower() for k, _ in raw_headers}
                if b"x-content-type-options" not in present:
                    raw_headers.append((b"x-content-type-options", b"nosniff"))
                if b"x-frame-options" not in present:
                    raw_headers.append((b"x-frame-options", b"DENY"))
                if b"content-security-policy" not in present:
                    raw_headers.append((b"content-security-policy", b"frame-ancestors 'none'"))
                message = {**message, "headers": raw_headers}
            await send(message)

        await self._inner(scope, receive, _send_with_security_headers)
