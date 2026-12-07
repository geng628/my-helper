"""共享零内部依赖安全网络底座：防 SSRF 公网 URL/IP 校验、DNS Pinning 直连与可中断有界 HTTP 读取。"""
from __future__ import annotations

import http.client
import ipaddress
import math
import socket
import ssl
import time
import unicodedata
from collections.abc import Callable, Mapping
from typing import Any, Protocol
from urllib.error import HTTPError
from urllib.parse import quote, urljoin, urlparse, urlsplit

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)
LOCAL_HOST_SUFFIXES = (".local", ".localhost", ".internal")
FAKE_IP_NETWORK = ipaddress.ip_network("198.18.0.0/15")
MAX_REDIRECTS = 5
REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
SENSITIVE_REDIRECT_HEADERS = frozenset(
    {"authorization", "proxy-authorization", "x-subscription-token", "cookie", "x-api-key"}
)

DnsResolver = Callable[..., list[tuple[object, ...]]]
UrlResolver = Callable[[str], tuple[str, str, int, str]]
AbortExcFactory = Callable[[str], BaseException]

__all__ = [
    "AbortSignalLike",
    "DEFAULT_USER_AGENT",
    "DnsResolver",
    "FAKE_IP_NETWORK",
    "FetchAbortedError",
    "LOCAL_HOST_SUFFIXES",
    "MAX_REDIRECTS",
    "REDIRECT_STATUSES",
    "SENSITIVE_REDIRECT_HEADERS",
    "abort_http_connection",
    "ascii_hostname",
    "connect_pinned",
    "encode_request_target",
    "is_public_ip",
    "pinned_http_get",
    "read_body_with_deadline",
    "refresh_socket_timeout",
    "resolve_and_validate_public_url",
    "validate_public_url",
]


# 协同取消信号结构协议：允许 shared 零依赖接入 Layer 1 AbortSignal 而绝不向上导入 ai
class AbortSignalLike(Protocol):
    # 返回当前是否已触发取消
    @property
    def aborted(self) -> bool: ...

    # 返回可选取消原因文本
    @property
    def reason(self) -> str: ...

    # 注册取消回调并返回幂等解绑函数
    def subscribe(self, callback: Callable[[], None]) -> Callable[[], None]: ...


# 默认网络请求被协同取消时抛出的异常（调用方可经 abort_exc_factory 映射为 StreamAbortedError）
class FetchAbortedError(RuntimeError):
    pass


# 校验网络超时参数为正有限数（显式拒绝 bool、NaN、inf 与 <= 0）
def _require_positive_timeout(value: float, name: str = "timeout") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} 必须是正数，收到：{value!r}")
    out = float(value)
    if not math.isfinite(out) or out <= 0:
        raise ValueError(f"{name} 必须是大于 0 的有限数，收到：{value!r}")
    return out


# 若协同取消信号已触发，立即按给定异常工厂抛出取消异常
def _raise_if_aborted(
    abort_signal: AbortSignalLike | None,
    abort_exc_factory: AbortExcFactory,
) -> None:
    if abort_signal is not None and abort_signal.aborted:
        raise abort_exc_factory(abort_signal.reason or "请求已取消")


# 判断单个 IPv4/IPv6 地址是否属于允许访问的公网地址（阻断私网、回环、多播、NAT64 与隧道地址）
def is_public_ip(
    ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address,
    *,
    is_literal_ip: bool = False,
    allow_fake_ip: bool = False,
) -> bool:
    if isinstance(ip_obj, ipaddress.IPv4Address):
        if allow_fake_ip and not is_literal_ip and ip_obj in FAKE_IP_NETWORK:
            return True
        return ip_obj.is_global and not ip_obj.is_multicast
    if ip_obj.ipv4_mapped is not None:
        return is_public_ip(ip_obj.ipv4_mapped, is_literal_ip=is_literal_ip, allow_fake_ip=allow_fake_ip)
    return (
        ip_obj.is_global
        and not ip_obj.is_multicast
        and not ip_obj.is_reserved
        and ip_obj.sixtofour is None
        and ip_obj.teredo is None
        and not ip_obj.compressed.lower().startswith("64:ff9b:")
    )


# 解析标准与非规范 IP 字面量（覆盖短格式/八进制/十六进制/整数 IPv4、尾点与纯数字标签），防绕过 allow_fake_ip 守卫
def _parse_literal_ip(host: str) -> tuple[bool, str | None]:
    clean = host.split("%", 1)[0].rstrip(".")
    if not clean:
        return False, None
    try:
        return True, str(ipaddress.ip_address(clean))
    except ValueError:
        pass
    try:
        packed = socket.inet_aton(clean)
        return True, socket.inet_ntoa(packed)
    except OSError:
        pass
    labels = clean.split(".")
    if 1 <= len(labels) <= 4 and all(
        lbl
        and (
            lbl.isdigit()
            or (lbl.startswith("0x") and len(lbl) > 2 and all(ch in "0123456789abcdef" for ch in lbl[2:]))
        )
        for lbl in labels
    ):
        return True, None
    return False, None


# 严格校验并解析公开 http/https URL，返回 (clean_url, hostname, port, pinned_ip)
def resolve_and_validate_public_url(
    url: str,
    *,
    resolve_dns: DnsResolver = socket.getaddrinfo,
    allow_fake_ip: bool = False,
) -> tuple[str, str, int, str]:
    clean = (url or "").strip()
    if not clean or any(ch in clean for ch in ("\x00", "\r", "\n")):
        raise ValueError("URL 不能为空且不能包含换行符。")
    parsed = urlparse(clean)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise ValueError(f"只允许 http 或 https 协议，已拒绝：{parsed.scheme or '空协议'}")
    raw_host = unicodedata.normalize("NFKC", (parsed.hostname or "").strip()).lower()
    if not raw_host:
        raise ValueError("URL 缺少有效主机名。")
    try:
        # 先按 IDNA 转为规范 ASCII 主机名，统一把全角/表意句号（。/｡）归一为 '.' 再做内网后缀与字面量 IP 校验
        host = ascii_hostname(raw_host).lower()
    except UnicodeError as error:
        raise ValueError(f"URL 主机名编码无效（{raw_host}）：{error}") from error
    clean_host = host.rstrip(".")
    if not clean_host or clean_host == "localhost" or clean_host.endswith(LOCAL_HOST_SUFFIXES):
        raise ValueError(f"禁止访问本机或内网域名：{host}")
    try:
        raw_port = parsed.port
    except ValueError as error:
        raise ValueError(f"URL 端口无效：{error}") from error
    if raw_port is not None and raw_port <= 0:
        raise ValueError(f"URL 端口必须为正整数：{raw_port}")
    port = raw_port if raw_port is not None else (443 if scheme == "https" else 80)

    ips: list[str] = []
    is_literal_ip, literal_ip = _parse_literal_ip(host)
    if literal_ip is not None:
        ips.append(literal_ip)
    else:
        try:
            infos = resolve_dns(host, port)
        except OSError as error:
            raise ValueError(f"域名解析失败（{host}）：{error}") from error
        for info in infos:
            sockaddr = info[4]
            if isinstance(sockaddr, tuple) and sockaddr:
                raw_addr = str(sockaddr[0]).split("%", 1)[0]
                if raw_addr not in ips:
                    ips.append(raw_addr)

    if not ips:
        raise ValueError(f"未能解析出有效 IP 地址：{host}")
    normalized_ips: list[str] = []
    for raw_ip in ips:
        ip_obj = ipaddress.ip_address(raw_ip)
        if not is_public_ip(ip_obj, is_literal_ip=is_literal_ip, allow_fake_ip=allow_fake_ip):
            raise ValueError(f"禁止访问非公网地址（SSRF 防护）：{host} -> {ip_obj}")
        normalized_ips.append(str(ip_obj))
    return clean, host, port, normalized_ips[0]


# 严格校验目标 URL 仅限公开 http/https 地址，防止私网或云元数据 SSRF
def validate_public_url(
    url: str,
    *,
    resolve_dns: DnsResolver = socket.getaddrinfo,
    allow_fake_ip: bool = False,
) -> str:
    return resolve_and_validate_public_url(url, resolve_dns=resolve_dns, allow_fake_ip=allow_fake_ip)[0]


# 将 URL 路径与查询串编码为 ASCII 安全请求行（支持含中文等非 ASCII 字符的公开地址）
def encode_request_target(path: str, query: str) -> str:
    safe_path = quote(path or "/", safe="/:@!$&'()*+,;=-._~%")
    if not query:
        return safe_path
    safe_query = quote(query, safe="=&/:@!$'()*+,;?-._~%")
    return f"{safe_path}?{safe_query}"


# 将可能包含非 ASCII 字符的主机名转换为 IDNA ASCII 形式（ASCII 主机名原样返回）
def ascii_hostname(host: str) -> str:
    return host if host.isascii() else host.encode("idna").decode("ascii")


# 按剩余总截止时间刷新底层套接字超时，防止慢速滴水响应拖延超过上限（已关闭套接字安全跳过）
def refresh_socket_timeout(sock: Any, deadline: float, message: str) -> None:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError(message)
    if sock is not None and hasattr(sock, "settimeout"):
        fileno = getattr(sock, "fileno", None)
        if not callable(fileno) or fileno() != -1:
            sock.settimeout(remaining)


# 取消回调：仅关停阻塞中的底层套接字以唤醒读线程（fd 关闭留给持有线程 finally，无 socket 时回退关连接）
def abort_http_connection(sock: Any, conn: Any) -> None:
    if sock is not None:
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        return
    try:
        conn.close()
    except OSError:
        pass


# 在总截止时间与最大字节数约束内分块读取响应体（使用 read1 防慢速滴水绕过截止时间），并实时响应协同取消
def read_body_with_deadline(
    resp: object,
    max_bytes: int,
    deadline: float,
    *,
    sock: Any = None,
    abort_signal: AbortSignalLike | None = None,
    abort_exc_factory: AbortExcFactory = FetchAbortedError,
) -> bytes:
    chunks: list[bytes] = []
    total, target = 0, max_bytes + 1
    read1 = getattr(resp, "read1", None)
    reader = read1 if callable(read1) else getattr(resp, "read")
    while total < target:
        _raise_if_aborted(abort_signal, abort_exc_factory)
        refresh_socket_timeout(sock, deadline, "响应读取超过总时长限制。")
        chunk = reader(min(16384, target - total))
        _raise_if_aborted(abort_signal, abort_exc_factory)
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
    _raise_if_aborted(abort_signal, abort_exc_factory)
    if time.monotonic() > deadline:
        raise TimeoutError("响应读取超过总时长限制。")
    return b"".join(chunks)


# 直连已校验的 pinned_ip 套接字并构造 HTTP/HTTPS 连接（在 TLS wrap_socket 前订阅 abort_signal 支持毫秒级打断慢握手）
def connect_pinned(
    scheme: str,
    host: str,
    port: int,
    pinned_ip: str,
    timeout: float,
    ssl_context: Any = None,
    *,
    abort_signal: AbortSignalLike | None = None,
    abort_exc_factory: AbortExcFactory = FetchAbortedError,
) -> http.client.HTTPConnection:
    _raise_if_aborted(abort_signal, abort_exc_factory)
    ascii_host = ascii_hostname(host)
    sock = socket.create_connection((pinned_ip, port), timeout=timeout)
    unsub = (
        abort_signal.subscribe(lambda s=sock: abort_http_connection(s, None))
        if abort_signal is not None
        else None
    )
    try:
        _raise_if_aborted(abort_signal, abort_exc_factory)
        if scheme == "https":
            ctx = ssl_context if ssl_context is not None else ssl.create_default_context()
            if isinstance(ctx, ssl.SSLContext):
                # wrap_socket 会接管底层 fd 并关闭原始 sock，延后握手以将取消回调挂在活跃 SSLSocket 上
                tls_sock = ctx.wrap_socket(
                    sock,
                    server_hostname=ascii_host,
                    do_handshake_on_connect=False,
                )
                sock = tls_sock
                if unsub is not None:
                    unsub()
                    unsub = None
                unsub = (
                    abort_signal.subscribe(lambda s=tls_sock: abort_http_connection(s, None))
                    if abort_signal is not None
                    else None
                )
                _raise_if_aborted(abort_signal, abort_exc_factory)
                tls_sock.do_handshake()
            else:
                sock = ctx.wrap_socket(sock, server_hostname=ascii_host)
            _raise_if_aborted(abort_signal, abort_exc_factory)
            conn: http.client.HTTPConnection = http.client.HTTPSConnection(
                ascii_host,
                port,
                timeout=timeout,
                context=ctx if isinstance(ctx, ssl.SSLContext) else None,
            )
        else:
            conn = http.client.HTTPConnection(ascii_host, port, timeout=timeout)
        conn.sock = sock
        return conn
    except Exception:
        sock.close()
        if abort_signal is not None and abort_signal.aborted:
            raise abort_exc_factory(abort_signal.reason or "请求已取消") from None
        raise
    except BaseException:
        sock.close()
        raise
    finally:
        if unsub is not None:
            unsub()


# 基于 http.client 直连钉住 IP 发起安全 GET 请求（逐跳重验重定向、跨源剥离敏感头、有界读与协同取消）
def pinned_http_get(
    url: str,
    headers: Mapping[str, str] | None,
    timeout: float,
    max_bytes: int,
    *,
    user_agent: str = DEFAULT_USER_AGENT,
    resolve_dns: DnsResolver = socket.getaddrinfo,
    resolve_url: UrlResolver | None = None,
    allow_fake_ip: bool = False,
    ssl_context: Any = None,
    abort_signal: AbortSignalLike | None = None,
    abort_exc_factory: AbortExcFactory = FetchAbortedError,
) -> tuple[str, str, bytes]:
    resolved_timeout = _require_positive_timeout(timeout, "timeout")
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        raise ValueError(f"max_bytes 必须是正整数：{max_bytes!r}")
    deadline = time.monotonic() + resolved_timeout
    req_headers: dict[str, str] = {"User-Agent": user_agent, **(dict(headers) if headers else {})}
    current_url = url
    prev_origin: tuple[str, str, int] | None = None
    resolver: UrlResolver = (
        resolve_url
        if resolve_url is not None
        else (lambda u: resolve_and_validate_public_url(u, resolve_dns=resolve_dns, allow_fake_ip=allow_fake_ip))
    )

    for hop in range(MAX_REDIRECTS + 1):
        _raise_if_aborted(abort_signal, abort_exc_factory)
        step_timeout = deadline - time.monotonic()
        if step_timeout <= 0:
            raise TimeoutError("网页请求超过总时长限制。")
        clean_url, host, port, pinned_ip = resolver(current_url)
        _raise_if_aborted(abort_signal, abort_exc_factory)
        parts = urlsplit(clean_url)
        scheme = parts.scheme.lower()
        origin = (scheme, host, port)
        if prev_origin is not None and origin != prev_origin:
            req_headers = {k: v for k, v in req_headers.items() if k.lower() not in SENSITIVE_REDIRECT_HEADERS}
        prev_origin = origin

        target_path = encode_request_target(parts.path, parts.query)
        conn = connect_pinned(
            scheme,
            host,
            port,
            pinned_ip,
            step_timeout,
            ssl_context=ssl_context,
            abort_signal=abort_signal,
            abort_exc_factory=abort_exc_factory,
        )
        raw_sock = conn.sock
        unsub = (
            abort_signal.subscribe(lambda s=raw_sock, c=conn: abort_http_connection(s, c))
            if abort_signal is not None
            else None
        )
        resp: http.client.HTTPResponse | None = None
        try:
            _raise_if_aborted(abort_signal, abort_exc_factory)
            refresh_socket_timeout(raw_sock, deadline, "网页请求超过总时长限制。")
            conn.request("GET", target_path, headers=req_headers)
            _raise_if_aborted(abort_signal, abort_exc_factory)
            refresh_socket_timeout(raw_sock, deadline, "网页请求超过总时长限制。")
            resp = conn.getresponse()
            _raise_if_aborted(abort_signal, abort_exc_factory)
            if resp.status in REDIRECT_STATUSES:
                loc = (resp.getheader("Location") or "").strip()
                if not loc:
                    raise ValueError("重定向响应缺少 Location 头。")
                if hop >= MAX_REDIRECTS:
                    raise ValueError(f"重定向次数超过上限（{MAX_REDIRECTS}）。")
                current_url = urljoin(clean_url, loc)
                continue
            if resp.status >= 400:
                raise HTTPError(clean_url, resp.status, resp.reason, resp.headers, None)
            return (
                clean_url,
                resp.getheader("Content-Type") or "text/plain",
                read_body_with_deadline(
                    resp,
                    max_bytes,
                    deadline,
                    sock=conn.sock or raw_sock,
                    abort_signal=abort_signal,
                    abort_exc_factory=abort_exc_factory,
                ),
            )
        except Exception:
            if abort_signal is not None and abort_signal.aborted:
                raise abort_exc_factory(abort_signal.reason or "请求已取消") from None
            raise
        finally:
            if unsub is not None:
                unsub()
            if resp is not None:
                resp.close()
            conn.close()
    raise ValueError(f"重定向次数超过上限（{MAX_REDIRECTS}）。")
