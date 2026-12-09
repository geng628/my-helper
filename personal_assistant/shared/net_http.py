"""共享零内部依赖异步安全网络底座：防 SSRF 公网 URL/IP 校验、DNS Pinning 直连传输、有界读取与原生 asyncio 取消。"""
from __future__ import annotations

import asyncio
import contextlib
import inspect
import ipaddress
import json
import math
import re
import select
import socket
import ssl
import unicodedata
from collections.abc import AsyncIterable, AsyncIterator, Awaitable, Callable, Iterable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any
from urllib.parse import SplitResult, quote, urljoin, urlparse, urlsplit

import httpcore
import httpx

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)
LOCAL_HOST_SUFFIXES = (".local", ".localhost", ".internal", ".localdomain")
_LOCAL_HOSTNAMES = frozenset({"localhost", "ip6-localhost", "ip6-loopback"})
_DNS_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$", re.ASCII)
FAKE_IP_NETWORK = ipaddress.ip_network("198.18.0.0/15")
MAX_REDIRECTS = 5
REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
SENSITIVE_REDIRECT_HEADERS = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "x-subscription-token",
        "cookie",
        "x-api-key",
        "x-goog-api-key",
    }
)
_CROSS_ORIGIN_STRIP_HEADERS = SENSITIVE_REDIRECT_HEADERS | frozenset({"host"})
MAX_HTTP_RESPONSE_BODY_BYTES = 16 * 1024 * 1024
MAX_SSE_LINE_BYTES = 2 * 1024 * 1024
_QUERY_KEY_RE = re.compile(r"(?i)[?&]key=")

DnsResolver = Callable[..., list[tuple[object, ...]]]
AsyncDnsResolver = Callable[[str, int], Awaitable[Sequence[tuple[object, ...]]]]
FlexibleDnsResolver = AsyncDnsResolver | DnsResolver
SocketOption = tuple[int, int, int] | tuple[int, int, bytes | bytearray] | tuple[int, int, None, int]

# 单跳 DNS 钉死上下文：(ascii_host, port, pinned_ip)，保证单次解析零 TOCTOU 重绑定
_HOP_DNS_PIN: ContextVar[tuple[str, int, str] | None] = ContextVar("safe_http_hop_pin", default=None)

_HTTPCORE_EXC_MAP: tuple[tuple[type[Exception], type[httpx.HTTPError]], ...] = (
    (httpcore.ConnectTimeout, httpx.ConnectTimeout),
    (httpcore.ReadTimeout, httpx.ReadTimeout),
    (httpcore.WriteTimeout, httpx.WriteTimeout),
    (httpcore.PoolTimeout, httpx.PoolTimeout),
    (httpcore.TimeoutException, httpx.TimeoutException),
    (httpcore.ConnectError, httpx.ConnectError),
    (httpcore.ReadError, httpx.ReadError),
    (httpcore.WriteError, httpx.WriteError),
    (httpcore.ProxyError, httpx.ProxyError),
    (httpcore.NetworkError, httpx.NetworkError),
    (httpcore.UnsupportedProtocol, httpx.UnsupportedProtocol),
    (httpcore.LocalProtocolError, httpx.LocalProtocolError),
    (httpcore.RemoteProtocolError, httpx.RemoteProtocolError),
    (httpcore.ProtocolError, httpx.ProtocolError),
)

__all__ = [
    "AsyncDnsResolver",
    "AsyncSafeHttpClient",
    "DEFAULT_USER_AGENT",
    "DnsResolver",
    "FAKE_IP_NETWORK",
    "LOCAL_HOST_SUFFIXES",
    "MAX_HTTP_RESPONSE_BODY_BYTES",
    "MAX_REDIRECTS",
    "MAX_SSE_LINE_BYTES",
    "PinnedSSRFBackend",
    "PinnedSSRFTransport",
    "REDIRECT_STATUSES",
    "SENSITIVE_REDIRECT_HEADERS",
    "SafeHttpResponse",
    "SafeHttpStatusError",
    "ascii_hostname",
    "async_resolve_and_validate_public_url",
    "async_validate_public_url",
    "encode_request_target",
    "is_public_ip",
    "iter_bounded_utf8_lines",
    "read_bounded_response_bytes",
    "resolve_and_validate_public_url",
    "validate_public_url",
    "validate_public_url_syntax",
]


# 校验网络超时参数为正有限数（显式拒绝 bool、NaN、inf 与 <= 0）
def _require_positive_timeout(value: float, name: str = "timeout") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} 必须是正数，收到：{value!r}")
    out = float(value)
    if not math.isfinite(out) or out <= 0:
        raise ValueError(f"{name} 必须是大于 0 的有限数，收到：{value!r}")
    return out


# 校验字节上限为正整数且不超过全局硬上限（排除 bool）
def _require_positive_int(value: int, name: str, *, upper_bound: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} 必须是正整数，收到：{value!r}")
    if upper_bound is not None and value > upper_bound:
        raise ValueError(f"{name} 不能超过硬上限 {upper_bound} 字节，收到：{value!r}")
    return value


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


# 将可能包含非 ASCII 字符的主机名转换为 IDNA ASCII 形式（ASCII 主机名原样返回）
def ascii_hostname(host: str) -> str:
    return host if host.isascii() else host.encode("idna").decode("ascii")


# 将 URL 路径与查询串编码为 ASCII 安全请求行（支持含中文等非 ASCII 字符的公开地址）
def encode_request_target(path: str, query: str) -> str:
    safe_path = quote(path or "/", safe="/:@!$&'()*+,;=-._~%")
    if not query:
        return safe_path
    safe_query = quote(query, safe="=&/:@!$'()*+,;?-._~%")
    return f"{safe_path}?{safe_query}"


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


# 按严格顺序做纯 CPU 校验：NFKC -> IDNA ASCII 归一 -> 本机/内网后缀拦截 -> 端口校验 -> 字面量 IP 识别
def _parse_and_validate_url_parts(url: str) -> tuple[str, str, str, int, bool, str | None]:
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
    if not clean_host or clean_host in _LOCAL_HOSTNAMES or clean_host.endswith(LOCAL_HOST_SUFFIXES):
        raise ValueError(f"禁止访问本机或内网域名：{host}")
    try:
        raw_port = parsed.port
    except ValueError as error:
        raise ValueError(f"URL 端口无效：{error}") from error
    if raw_port is not None and raw_port <= 0:
        raise ValueError(f"URL 端口必须为正整数：{raw_port}")
    port = raw_port if raw_port is not None else (443 if scheme == "https" else 80)
    is_literal_ip, literal_ip = _parse_literal_ip(host)
    return clean, scheme, host, port, is_literal_ip, literal_ip


# 从 getaddrinfo 结果中去重提取全部候选 IP 字符串
def _extract_ips_from_addrinfo(infos: Sequence[tuple[object, ...]]) -> list[str]:
    ips: list[str] = []
    for info in infos:
        if len(info) <= 4:
            continue
        sockaddr = info[4]
        if isinstance(sockaddr, tuple) and sockaddr:
            raw_addr = str(sockaddr[0]).split("%", 1)[0]
            if raw_addr and raw_addr not in ips:
                ips.append(raw_addr)
    return ips


# 校验解析出的全部 IP 均为允许的公网地址，返回规范化后的 IP 列表（全量通过才放行，任一命中私网立即拒绝）
def _validate_resolved_ips(
    host: str,
    ips: Sequence[str],
    *,
    is_literal_ip: bool,
    allow_fake_ip: bool,
) -> list[str]:
    if not ips:
        raise ValueError(f"未能解析出有效 IP 地址：{host}")
    normalized_ips: list[str] = []
    for raw_ip in ips:
        ip_obj = ipaddress.ip_address(raw_ip)
        if not is_public_ip(ip_obj, is_literal_ip=is_literal_ip, allow_fake_ip=allow_fake_ip):
            raise ValueError(f"禁止访问非公网地址（SSRF 防护）：{host} -> {ip_obj}")
        normalized_ips.append(str(ip_obj))
    return normalized_ips


# 同步校验并解析公开 http/https URL，返回 (clean_url, hostname, port, pinned_ip)
def resolve_and_validate_public_url(
    url: str,
    *,
    resolve_dns: DnsResolver = socket.getaddrinfo,
    allow_fake_ip: bool = False,
) -> tuple[str, str, int, str]:
    clean, _, host, port, is_literal_ip, literal_ip = _parse_and_validate_url_parts(url)
    if literal_ip is not None:
        ips = [literal_ip]
    else:
        try:
            infos = resolve_dns(host, port)
        except OSError as error:
            raise ValueError(f"域名解析失败（{host}）：{error}") from error
        ips = _extract_ips_from_addrinfo(infos)
    normalized_ips = _validate_resolved_ips(host, ips, is_literal_ip=is_literal_ip, allow_fake_ip=allow_fake_ip)
    return clean, host, port, normalized_ips[0]


# 纯 CPU 校验公网 http/https URL 语法、禁用反斜杠/内嵌凭据、要求多标签 FQDN 或合法公网 IP（不触发 DNS 解析，适合配置期离线校验）
def validate_public_url_syntax(
    url: str,
    *,
    allow_credentials: bool = False,
) -> str:
    clean = (url or "").strip()
    if not clean or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in clean):
        raise ValueError("URL 不能为空且不能包含空白或控制字符。")
    parts = urlsplit(clean)
    if "\\" in parts.netloc:
        raise ValueError("URL 主机段不能包含反斜杠。")
    if not allow_credentials and (
        parts.username is not None or parts.password is not None or "@" in parts.netloc
    ):
        raise ValueError("URL 禁止内嵌用户名或密码凭据。")
    clean, _, host, _, is_literal_ip, literal_ip = _parse_and_validate_url_parts(clean)
    if is_literal_ip:
        if literal_ip is None:
            raise ValueError(f"禁止配置非规范或无效 IP 字面量：{host}")
        ip_obj = ipaddress.ip_address(literal_ip)
        if not is_public_ip(ip_obj, is_literal_ip=True, allow_fake_ip=False):
            raise ValueError(f"禁止配置非公网地址（SSRF 防护）：{host} -> {ip_obj}")
        return clean
    clean_host = host[:-1] if host.endswith(".") else host
    labels = clean_host.split(".")
    if (
        len(clean_host) > 253
        or len(labels) < 2
        or any(not _DNS_LABEL_RE.fullmatch(label) for label in labels)
        or labels[-1].isdigit()
    ):
        raise ValueError(f"URL 主机名必须是合法公网多标签域名（FQDN）：{host}")
    return clean


# 同步校验目标 URL 仅限公开 http/https 地址，防止私网或云元数据 SSRF
def validate_public_url(
    url: str,
    *,
    resolve_dns: DnsResolver = socket.getaddrinfo,
    allow_fake_ip: bool = False,
) -> str:
    return resolve_and_validate_public_url(url, resolve_dns=resolve_dns, allow_fake_ip=allow_fake_ip)[0]


# 异步校验并解析公开 http/https URL（与同步版共享同一校验顺序，默认走事件循环 getaddrinfo，支持注入异步/同步解析桩）
async def async_resolve_and_validate_public_url(
    url: str,
    *,
    resolve_dns: FlexibleDnsResolver | None = None,
    allow_fake_ip: bool = False,
) -> tuple[str, str, int, str]:
    clean, _, host, port, is_literal_ip, literal_ip = _parse_and_validate_url_parts(url)
    if literal_ip is not None:
        ips = [literal_ip]
    else:
        try:
            if resolve_dns is None:
                loop = asyncio.get_running_loop()
                raw_infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
            else:
                result = resolve_dns(host, port)
                raw_infos = await result if inspect.isawaitable(result) else result
        except OSError as error:
            raise ValueError(f"域名解析失败（{host}）：{error}") from error
        ips = _extract_ips_from_addrinfo(raw_infos)
    normalized_ips = _validate_resolved_ips(host, ips, is_literal_ip=is_literal_ip, allow_fake_ip=allow_fake_ip)
    return clean, host, port, normalized_ips[0]


# 异步校验目标 URL 仅限公开 http/https 地址，返回归一化清洗后的 URL
async def async_validate_public_url(
    url: str,
    *,
    resolve_dns: FlexibleDnsResolver | None = None,
    allow_fake_ip: bool = False,
) -> str:
    return (await async_resolve_and_validate_public_url(url, resolve_dns=resolve_dns, allow_fake_ip=allow_fake_ip))[0]


# 将 httpcore 底层传输异常精确映射为公开 httpx 异常族，严禁吞掉 CancelledError
@contextlib.contextmanager
def _map_httpcore_exceptions() -> Any:
    try:
        yield
    except Exception as exc:
        for src_cls, dst_cls in _HTTPCORE_EXC_MAP:
            if isinstance(exc, src_cls):
                raise dst_cls(str(exc)) from exc
        raise


# 判断底层套接字当前是否处于可读状态（用于 httpcore 连接健康探测，不依赖私有模块）
def _is_socket_readable(sock: object) -> bool:
    if sock is None or not hasattr(sock, "fileno"):
        return False
    try:
        fd = sock.fileno()
        if not isinstance(fd, int) or fd < 0:
            return False
        readable, _, _ = select.select([sock], [], [], 0.0)
        return bool(readable)
    except (OSError, ValueError):
        return False


# 基于原生 asyncio StreamReader/StreamWriter 的薄 httpcore 异步流封装（支持 TLS 升级与即时 CancelledError 释放 fd）
class _AsyncioPinnedStream(httpcore.AsyncNetworkStream):
    # 绑定已建连的 asyncio 读写流对象
    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._reader = reader
        self._writer = writer

    # 在可选超时约束下异步读取最多 max_bytes 字节（绝不吞掉 CancelledError）
    async def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        try:
            async with asyncio.timeout(timeout):
                return await self._reader.read(max_bytes)
        except TimeoutError as exc:
            raise httpcore.ReadTimeout(str(exc)) from exc
        except OSError as exc:
            raise httpcore.ReadError(str(exc)) from exc

    # 在可选超时约束下异步写出缓冲并冲刷底层套接字（绝不吞掉 CancelledError）
    async def write(self, buffer: bytes, timeout: float | None = None) -> None:
        if not buffer:
            return
        try:
            async with asyncio.timeout(timeout):
                self._writer.write(buffer)
                await self._writer.drain()
        except TimeoutError as exc:
            raise httpcore.WriteTimeout(str(exc)) from exc
        except OSError as exc:
            raise httpcore.WriteError(str(exc)) from exc

    # 在既有 TCP 连接上执行 TLS 升级（携带逻辑主机名 SNI；握手超时/失败/取消时同步关闭底层传输防泄漏）
    async def start_tls(
        self,
        ssl_context: ssl.SSLContext,
        server_hostname: str | None = None,
        timeout: float | None = None,
    ) -> httpcore.AsyncNetworkStream:
        hostname = server_hostname.decode("ascii") if isinstance(server_hostname, bytes) else server_hostname
        try:
            async with asyncio.timeout(timeout):
                await self._writer.start_tls(
                    ssl_context,
                    server_hostname=hostname,
                    ssl_handshake_timeout=timeout,
                )
        except TimeoutError as exc:
            self._writer.close()
            raise httpcore.ConnectTimeout(str(exc)) from exc
        except (ssl.SSLError, OSError) as exc:
            self._writer.close()
            raise httpcore.ConnectError(str(exc)) from exc
        except BaseException:
            self._writer.close()
            raise
        return self

    # 异步关闭底层流并有界等待传输释放
    async def aclose(self) -> None:
        self._writer.close()
        try:
            async with asyncio.timeout(1.0):
                await self._writer.wait_closed()
        except (OSError, TimeoutError):
            pass

    # 透出 SSLObject、对端地址、本地地址、原始套接字及可读状态供 httpcore 协议层使用
    def get_extra_info(self, info: str) -> Any:
        if info == "ssl_object":
            return self._writer.get_extra_info("ssl_object")
        if info == "client_addr":
            return self._writer.get_extra_info("sockname")
        if info == "server_addr":
            return self._writer.get_extra_info("peername")
        if info == "socket":
            return self._writer.get_extra_info("socket")
        if info == "is_readable":
            return _is_socket_readable(self._writer.get_extra_info("socket"))
        return None


# DNS 钉死防 SSRF 异步网络后端：优先消费单跳 ContextVar 钉住的 IP，缺省 fail-closed 重新校验后再直连 IP
class PinnedSSRFBackend(httpcore.AsyncNetworkBackend):
    # 配置兜底 DNS 解析器与是否允许域名的 Fake-IP 段
    def __init__(
        self,
        *,
        resolve_dns: FlexibleDnsResolver | None = None,
        allow_fake_ip: bool = False,
    ) -> None:
        self._resolve_dns = resolve_dns
        self._allow_fake_ip = allow_fake_ip

    # 直连已校验公网 IP 建立 TCP 连接（零二次 DNS 重绑定 TOCTOU，绝不吞掉 CancelledError）
    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[SocketOption] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        req_host = host.strip().strip("[]").lower()
        pin = _HOP_DNS_PIN.get()
        if pin is not None and pin[0] == req_host and pin[1] == port:
            pinned_ip = pin[2]
        else:
            url_host = f"[{req_host}]" if ":" in req_host else req_host
            try:
                _, _, _, pinned_ip = await async_resolve_and_validate_public_url(
                    f"http://{url_host}:{port}",
                    resolve_dns=self._resolve_dns,
                    allow_fake_ip=self._allow_fake_ip,
                )
            except ValueError as exc:
                raise httpcore.ConnectError(str(exc)) from exc

        try:
            async with asyncio.timeout(timeout):
                reader, writer = await asyncio.open_connection(
                    pinned_ip,
                    port,
                    local_addr=(local_address, 0) if local_address else None,
                )
        except TimeoutError as exc:
            raise httpcore.ConnectTimeout(str(exc)) from exc
        except OSError as exc:
            raise httpcore.ConnectError(str(exc)) from exc

        if socket_options is not None:
            raw_sock = writer.get_extra_info("socket")
            if raw_sock is not None:
                for option in socket_options:
                    raw_sock.setsockopt(*option)
        return _AsyncioPinnedStream(reader, writer)

    # 显式禁止 Unix 域套接字直连（防止借本地 socket 绕过 SSRF 边界）
    async def connect_unix_socket(
        self,
        path: str,
        timeout: float | None = None,
        socket_options: Iterable[SocketOption] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        del path, timeout, socket_options
        raise httpcore.ConnectError("PinnedSSRFBackend 禁止连接 Unix 域套接字。")

    # 异步休眠原语，直接委托 asyncio.sleep 以原生响应 CancelledError
    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)


# 包装 httpcore 异步字节流并将迭代异常统一映射为公开 httpx 异常
class _AsyncPinnedResponseStream(httpx.AsyncByteStream):
    # 绑定底层 httpcore 异步字节迭代器
    def __init__(self, httpcore_stream: AsyncIterable[bytes]) -> None:
        self._httpcore_stream = httpcore_stream

    # 逐块产出响应字节并转换底层传输异常
    async def __aiter__(self) -> AsyncIterator[bytes]:
        with _map_httpcore_exceptions():
            async for chunk in self._httpcore_stream:
                yield chunk

    # 异步关闭底层响应流
    async def aclose(self) -> None:
        aclose_fn = getattr(self._httpcore_stream, "aclose", None)
        if callable(aclose_fn):
            await aclose_fn()


# 防 SSRF DNS Pinning 异步传输层：保留逻辑主机名供 Host/TLS SNI 校验，并禁用 keepalive 杜绝跨站/陈旧 IP 复用
class PinnedSSRFTransport(httpx.AsyncBaseTransport):
    # 初始化零 keepalive 的 httpcore.AsyncConnectionPool 与自定义 DNS 钉死后端
    def __init__(
        self,
        *,
        resolve_dns: FlexibleDnsResolver | None = None,
        allow_fake_ip: bool = False,
        ssl_context: ssl.SSLContext | None = None,
        max_connections: int = 16,
    ) -> None:
        self._backend = PinnedSSRFBackend(resolve_dns=resolve_dns, allow_fake_ip=allow_fake_ip)
        ctx = ssl_context if ssl_context is not None else ssl.create_default_context()
        self._pool = httpcore.AsyncConnectionPool(
            ssl_context=ctx,
            max_connections=max_connections,
            max_keepalive_connections=0,
            http1=True,
            http2=False,
            retries=0,
            network_backend=self._backend,
        )

    # 通过底层 DNS 钉死连接池发送单次 HTTP 请求并保留逻辑 Host 与 TLS SNI
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if not isinstance(request.stream, httpx.AsyncByteStream):
            raise TypeError("PinnedSSRFTransport 仅支持异步请求字节流。")
        core_req = httpcore.Request(
            method=request.method,
            url=httpcore.URL(
                scheme=request.url.raw_scheme,
                host=request.url.raw_host,
                port=request.url.port,
                target=request.url.raw_path,
            ),
            headers=request.headers.raw,
            content=request.stream,
            extensions=request.extensions,
        )
        with _map_httpcore_exceptions():
            core_resp = await self._pool.handle_async_request(core_req)
        assert isinstance(core_resp.stream, AsyncIterable)
        return httpx.Response(
            status_code=core_resp.status,
            headers=core_resp.headers,
            stream=_AsyncPinnedResponseStream(core_resp.stream),
            extensions=core_resp.extensions,
        )

    # 关闭底层连接池
    async def aclose(self) -> None:
        await self._pool.aclose()


# 安全 HTTP 客户端返回的结构化响应载体
@dataclass(frozen=True)
class SafeHttpResponse:
    url: str
    status_code: int
    content_type: str
    headers: Mapping[str, str]
    body: bytes
    truncated: bool = False


# 安全 HTTP 请求收到 4xx/5xx 状态码时抛出的结构化异常
class SafeHttpStatusError(RuntimeError):
    # 记录响应状态码、原因短语、最终 URL 与只读响应头快照
    def __init__(
        self,
        *,
        status_code: int,
        reason: str,
        url: str,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self.reason = str(reason or "").strip()
        self.url = url
        self.headers: dict[str, str] = dict(headers) if headers is not None else {}
        detail = f"HTTP {status_code}: {self.reason}" if self.reason else f"HTTP {status_code}"
        super().__init__(detail)


# 逐块有界读取响应字节流（strict_max_bytes=True 预检 Content-Length 并超限即抛 ValueError；False 截断并标记 truncated）
async def read_bounded_response_bytes(
    response: httpx.Response,
    *,
    max_bytes: int = MAX_HTTP_RESPONSE_BODY_BYTES,
    strict_max_bytes: bool = True,
) -> tuple[bytes, bool]:
    limit = _require_positive_int(max_bytes, "max_bytes", upper_bound=MAX_HTTP_RESPONSE_BODY_BYTES)
    if strict_max_bytes:
        raw_cl = response.headers.get("content-length")
        if raw_cl is not None:
            try:
                declared = int(raw_cl.strip())
            except ValueError:
                declared = -1
            if declared > limit:
                raise ValueError(f"HTTP 响应体大小（{declared} 字节）超过上限（最大 {limit} 字节）。")

    buf = bytearray()
    # 使用 chunk_size=None（直通底层已限长的网络分块），避免 httpx ByteChunker 攒包拖慢流式到达或绕过小上限早停
    async for chunk in response.aiter_bytes():
        if not chunk:
            continue
        if strict_max_bytes:
            if len(buf) + len(chunk) > limit:
                raise ValueError(f"HTTP 响应体大小超过上限（最大 {limit} 字节）。")
            buf.extend(chunk)
        else:
            remaining = (limit + 1) - len(buf)
            if remaining > 0:
                buf.extend(chunk[:remaining])
            if len(buf) > limit:
                return bytes(buf[:limit]), True
    return bytes(buf), False


# 基于 resp.aiter_bytes() 的有界 UTF-8 按行迭代器（绝不使用无界 resp.aiter_lines()，也不攒包，单行超限立即拒收防 OOM）
async def iter_bounded_utf8_lines(
    response: httpx.Response,
    *,
    max_line_bytes: int = MAX_SSE_LINE_BYTES,
) -> AsyncIterator[str]:
    limit = _require_positive_int(max_line_bytes, "max_line_bytes")
    buf = bytearray()
    async for chunk in response.aiter_bytes():
        if not chunk:
            continue
        pos = 0
        chunk_len = len(chunk)
        while pos < chunk_len:
            nl = chunk.find(b"\n", pos)
            if nl == -1:
                remaining = chunk_len - pos
                if len(buf) + remaining > limit:
                    raise ValueError(f"SSE 单行长度超过上限（最大 {limit} 字节）。")
                buf.extend(chunk[pos:])
                break
            segment_len = (nl - pos) + 1
            if len(buf) + segment_len > limit:
                raise ValueError(f"SSE 单行长度超过上限（最大 {limit} 字节）。")
            if buf:
                buf.extend(chunk[pos : nl + 1])
                raw_line = bytes(buf)
                buf.clear()
            else:
                raw_line = chunk[pos : nl + 1]
            yield raw_line.decode("utf-8")
            pos = nl + 1
    if buf:
        if len(buf) > limit:
            raise ValueError(f"SSE 单行长度超过上限（最大 {limit} 字节）。")
        yield bytes(buf).decode("utf-8")


# 判断当前请求是否携带敏感鉴权头、URL 内嵌账密或查询串密钥，用于拦截 HTTPS->HTTP 降级重定向
def _is_authenticated_request(url: str, headers: Mapping[str, str]) -> bool:
    for key in headers:
        if key.lower() in SENSITIVE_REDIRECT_HEADERS:
            return True
    parsed = urlsplit(url)
    if parsed.username is not None or parsed.password is not None:
        return True
    return _QUERY_KEY_RE.search(url) is not None


# 按已校验的 ASCII 主机名与端口重建规范化 httpx 请求 URL，确保与单跳 DNS Pin 严格一致且无 IDNA 歧义
def _build_canonical_request_url(scheme: str, host: str, port: int, parts: SplitResult) -> str:
    host_literal = f"[{host}]" if ":" in host else host
    default_port = 443 if scheme == "https" else 80
    netloc = host_literal if port == default_port else f"{host_literal}:{port}"
    if parts.username is not None or parts.password is not None:
        user_part = quote(parts.username or "", safe="")
        if parts.password is not None:
            auth_part = f"{user_part}:{quote(parts.password, safe='')}"
        else:
            auth_part = user_part
        netloc = f"{auth_part}@{netloc}"
    target = encode_request_target(parts.path, parts.query)
    return f"{scheme}://{netloc}{target}"


# 共享异步安全 HTTP 客户端：内置 DNS 钉死 SSRF 防护、显式 5 跳重定向守卫、全链路总截止时间与有界流读
class AsyncSafeHttpClient:
    # 初始化底层零代理信任、关闭自动重定向的 httpx.AsyncClient
    def __init__(
        self,
        *,
        user_agent: str = DEFAULT_USER_AGENT,
        allow_fake_ip: bool = False,
        resolve_dns: FlexibleDnsResolver | None = None,
        ssl_context: ssl.SSLContext | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        max_connections: int = 16,
    ) -> None:
        self._user_agent = user_agent
        self._allow_fake_ip = allow_fake_ip
        self._resolve_dns = resolve_dns
        active_transport = (
            transport
            if transport is not None
            else PinnedSSRFTransport(
                resolve_dns=resolve_dns,
                allow_fake_ip=allow_fake_ip,
                ssl_context=ssl_context,
                max_connections=max_connections,
            )
        )
        self._client = httpx.AsyncClient(
            transport=active_transport,
            follow_redirects=False,
            trust_env=False,
            timeout=None,
        )

    # 发起防 SSRF 安全 GET 请求：逐跳重验 URL/IP、拦截已鉴权降级与非法跨源、剥离 6 类敏感头并有界流读响应体
    async def get(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        timeout: float = 15.0,
        max_bytes: int = 2 * 1024 * 1024,
        strict_max_bytes: bool = False,
        allow_cross_origin_redirects: bool = True,
    ) -> SafeHttpResponse:
        resolved_timeout = _require_positive_timeout(timeout, "timeout")
        resolved_max_bytes = _require_positive_int(
            max_bytes,
            "max_bytes",
            upper_bound=MAX_HTTP_RESPONSE_BODY_BYTES,
        )
        req_headers: dict[str, str] = dict(headers) if headers else {}
        if not any(k.lower() == "user-agent" for k in req_headers):
            req_headers["User-Agent"] = self._user_agent
        current_url = url
        prev_origin: tuple[str, str, int] | None = None
        prev_authenticated = False

        async with asyncio.timeout(resolved_timeout):
            for hop in range(MAX_REDIRECTS + 1):
                clean_url, scheme, host, port, _, _ = _parse_and_validate_url_parts(current_url)
                origin = (scheme, host, port)
                if prev_origin is not None:
                    if prev_origin[0] == "https" and scheme == "http" and prev_authenticated:
                        raise ValueError("拒绝已鉴权请求从 HTTPS 降级重定向至 HTTP。")
                    if origin != prev_origin:
                        if not allow_cross_origin_redirects:
                            raise ValueError(f"拒绝跨源重定向：{prev_origin[1]} -> {host}")
                        req_headers = {
                            k: v for k, v in req_headers.items() if k.lower() not in _CROSS_ORIGIN_STRIP_HEADERS
                        }
                clean_url, host, port, pinned_ip = await async_resolve_and_validate_public_url(
                    clean_url,
                    resolve_dns=self._resolve_dns,
                    allow_fake_ip=self._allow_fake_ip,
                )
                parts = urlsplit(clean_url)
                prev_origin = origin
                prev_authenticated = _is_authenticated_request(clean_url, req_headers)

                canonical_url = _build_canonical_request_url(scheme, host, port, parts)
                pin_token = _HOP_DNS_PIN.set((host, port, pinned_ip))
                resp: httpx.Response | None = None
                try:
                    req = self._client.build_request("GET", canonical_url, headers=req_headers)
                    resp = await self._client.send(req, stream=True)
                finally:
                    _HOP_DNS_PIN.reset(pin_token)

                try:
                    if resp.status_code in REDIRECT_STATUSES:
                        loc = (resp.headers.get("location") or "").strip()
                        if not loc:
                            raise ValueError("重定向响应缺少 Location 头。")
                        if hop >= MAX_REDIRECTS:
                            raise ValueError(f"重定向次数超过上限（{MAX_REDIRECTS}）。")
                        current_url = urljoin(clean_url, loc)
                        continue
                    if resp.status_code >= 400:
                        raise SafeHttpStatusError(
                            status_code=resp.status_code,
                            reason=resp.reason_phrase,
                            url=clean_url,
                            headers=dict(resp.headers),
                        )
                    body, truncated = await read_bounded_response_bytes(
                        resp,
                        max_bytes=resolved_max_bytes,
                        strict_max_bytes=strict_max_bytes,
                    )
                    return SafeHttpResponse(
                        url=clean_url,
                        status_code=resp.status_code,
                        content_type=resp.headers.get("content-type") or "text/plain",
                        headers=dict(resp.headers),
                        body=body,
                        truncated=truncated,
                    )
                finally:
                    await resp.aclose()

        raise ValueError(f"重定向次数超过上限（{MAX_REDIRECTS}）。")

    # 发起防 SSRF 安全 JSON POST 请求（禁用重定向、全链路总超时与严格有界流读）
    async def post_json(
        self,
        url: str,
        payload: Mapping[str, object],
        *,
        headers: Mapping[str, str] | None = None,
        timeout: float = 15.0,
        max_bytes: int = 2 * 1024 * 1024,
    ) -> dict[str, object]:
        resolved_timeout = _require_positive_timeout(timeout, "timeout")
        resolved_max_bytes = _require_positive_int(
            max_bytes,
            "max_bytes",
            upper_bound=MAX_HTTP_RESPONSE_BODY_BYTES,
        )
        body_bytes = json.dumps(dict(payload), ensure_ascii=False).encode("utf-8")
        req_headers: dict[str, str] = dict(headers) if headers else {}
        lower_keys = {k.lower() for k in req_headers}
        if "user-agent" not in lower_keys:
            req_headers["User-Agent"] = self._user_agent
        if "content-type" not in lower_keys:
            req_headers["Content-Type"] = "application/json"
        if "accept" not in lower_keys:
            req_headers["Accept"] = "application/json"

        async with asyncio.timeout(resolved_timeout):
            clean_url, host, port, pinned_ip = await async_resolve_and_validate_public_url(
                url,
                resolve_dns=self._resolve_dns,
                allow_fake_ip=self._allow_fake_ip,
            )
            parts = urlsplit(clean_url)
            scheme = parts.scheme.lower()
            canonical_url = _build_canonical_request_url(scheme, host, port, parts)
            pin_token = _HOP_DNS_PIN.set((host, port, pinned_ip))
            try:
                req = self._client.build_request("POST", canonical_url, headers=req_headers, content=body_bytes)
                resp = await self._client.send(req, stream=True)
            finally:
                _HOP_DNS_PIN.reset(pin_token)

            try:
                if resp.status_code in REDIRECT_STATUSES:
                    raise ValueError(f"POST JSON 请求不允许自动重定向（收到 HTTP {resp.status_code}）。")
                if resp.status_code >= 400:
                    raise SafeHttpStatusError(
                        status_code=resp.status_code,
                        reason=resp.reason_phrase,
                        url=clean_url,
                        headers=dict(resp.headers),
                    )
                raw_body, _ = await read_bounded_response_bytes(
                    resp,
                    max_bytes=resolved_max_bytes,
                    strict_max_bytes=True,
                )
            finally:
                await resp.aclose()

        parsed = json.loads(raw_body.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON 响应顶层必须是对象。")
        return parsed

    # 关闭底层 httpx.AsyncClient 及其传输连接池
    async def aclose(self) -> None:
        await self._client.aclose()

    # 进入 async with 上下文返回当前客户端
    async def __aenter__(self) -> "AsyncSafeHttpClient":
        return self

    # 退出 async with 上下文时确定性关闭底层客户端
    async def __aexit__(self, *exc: object) -> None:
        del exc
        await self.aclose()
