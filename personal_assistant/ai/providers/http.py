"""Layer 1 共享标准库 HTTP + SSE 传输底座：可中断连接、重试/429 Retry-After、脱敏、统一错误收口与通用 SSE 解析。"""
from __future__ import annotations

import http.client
import json
import math
import re
import socket
import ssl
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Any, Protocol, TypeVar
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import (
    HTTPHandler,
    HTTPRedirectHandler,
    HTTPSHandler,
    ProxyHandler,
    Request,
    build_opener,
)

from personal_assistant.ai.protocol import (
    AbortSignal,
    AssistantBlock,
    AssistantMessage,
    ErrorReason,
    StreamAbortedError,
    StreamError,
    StreamErrorKind,
    TokenUsage,
)

_T = TypeVar("_T")
_TRANSIENT_HTTP_ERRORS = (
    URLError,
    TimeoutError,
    ConnectionError,
    http.client.IncompleteRead,
    ssl.SSLError,
)
_BEARER_SECRET_RE = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]+")
_SK_SECRET_RE = re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9._-]+")
_ANTHROPIC_KEY_RE = re.compile(r"""(?i)(x-api-key["']?\s*[:=]\s*["']?)[A-Za-z0-9._~+/=-]+""")
_GOOG_HEADER_KEY_RE = re.compile(r"""(?i)(x-goog-api-key["']?\s*[:=]\s*["']?)[A-Za-z0-9._~+/=-]+""")
_GOOG_AIZA_RE = re.compile(r"(?<![A-Za-z0-9])AIza[A-Za-z0-9_-]{8,}")
_QUERY_KEY_RE = re.compile(r"(?i)([?&]key=)[A-Za-z0-9._~%-]+")
_URL_USERINFO_RE = re.compile(r"([A-Za-z][A-Za-z0-9+.-]*://)([^\s/?#]+)@")
_MAX_HTTP_ERROR_BODY_BYTES = 1024
MAX_HTTP_RESPONSE_BODY_BYTES = 16 * 1024 * 1024
MAX_SSE_LINE_BYTES = 2 * 1024 * 1024
_HTTP_READ_CHUNK_BYTES = 64 * 1024
_SENSITIVE_REDIRECT_HEADERS = frozenset(
    {
        "authorization",
        "x-api-key",
        "x-goog-api-key",
        "cookie",
        "proxy-authorization",
    }
)


# JSON POST 传输契约（统一单轨接受可选只读取消信号 abort_signal）
class PostJson(Protocol):
    # 发送 JSON POST 请求并返回解析后的 JSON 字典
    def __call__(
        self,
        url: str,
        payload: dict[str, object],
        headers: dict[str, str],
        *,
        abort_signal: AbortSignal | None = None,
    ) -> dict[str, object]: ...


# SSE 流式 POST 传输契约（统一单轨接受可选只读取消信号 abort_signal）
class PostStream(Protocol):
    # 发送流式 POST 请求并逐行吐出 UTF-8 文本行
    def __call__(
        self,
        url: str,
        payload: dict[str, object],
        headers: dict[str, str],
        *,
        abort_signal: AbortSignal | None = None,
    ) -> Iterator[str]: ...


# 若协同取消信号已触发，立即抛出携带原因的 StreamAbortedError
def raise_if_aborted(abort_signal: AbortSignal | None) -> None:
    if abort_signal is not None and abort_signal.aborted:
        raise StreamAbortedError(abort_signal.reason or "请求已取消")


# 将任意值安全解析为非负整数（拒绝布尔值与非数字类型）
def non_negative_int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    if not math.isfinite(value):
        return 0
    return max(0, int(value))


# 脱敏错误文本中的 Bearer / sk- / x-api-key / x-goog-api-key / AIza / key= / URL 内嵌账密等敏感凭据
def redact_error_tokens(text: str) -> str:
    masked = _BEARER_SECRET_RE.sub("Bearer ***", text)
    masked = _SK_SECRET_RE.sub("sk-***", masked)
    masked = _ANTHROPIC_KEY_RE.sub(r"\1***", masked)
    masked = _GOOG_HEADER_KEY_RE.sub(r"\1***", masked)
    masked = _GOOG_AIZA_RE.sub("AIza***", masked)
    masked = _URL_USERINFO_RE.sub(r"\1***@", masked)
    return _QUERY_KEY_RE.sub(r"\1***", masked)


# 纯函数读取最多 1024 字节 HTTPError 响应体、确定性关闭底层流并脱敏，构造零猴子补丁的新 HTTPError
def format_http_error(error: HTTPError) -> tuple[HTTPError, str]:
    raw_reason = str(error.reason or "").strip()
    orig_reason = redact_error_tokens(raw_reason)
    body = ""
    try:
        raw = error.read(_MAX_HTTP_ERROR_BODY_BYTES)
    except (OSError, ValueError, AttributeError):
        raw = b""
    finally:
        try:
            error.close()
        except (OSError, ValueError, AttributeError):
            pass
    if isinstance(raw, (bytes, bytearray)):
        body = raw.decode("utf-8", errors="replace").strip()
    elif isinstance(raw, str):
        body = raw.strip()
    clean_body = redact_error_tokens(body)
    if clean_body and clean_body not in orig_reason:
        msg = f"{orig_reason} | {clean_body}" if orig_reason else clean_body
    else:
        msg = orig_reason
    raw_url = str(error.url or "")
    safe_url = redact_error_tokens(raw_url)
    if not clean_body and msg == raw_reason and safe_url == raw_url:
        return error, orig_reason
    return HTTPError(safe_url, error.code, msg, error.headers, None), f"{orig_reason} {clean_body}".strip()


# 统一将流式翻译器捕获的异常收敛为 StreamError（协同取消统一映射为 reason="aborted" 与 stop_reason="aborted"）
def build_stream_error(
    exc: Exception,
    *,
    blocks: Sequence[AssistantBlock],
    usage: TokenUsage | None,
    started_at: float,
    abort_signal: AbortSignal | None = None,
) -> StreamError:
    is_aborted = isinstance(exc, StreamAbortedError) or (
        abort_signal is not None and abort_signal.aborted
    )
    if is_aborted:
        if isinstance(exc, HTTPError):
            _close_quietly(exc)
        reason: ErrorReason = "aborted"
        status_code: int | None = None
        error_kind: StreamErrorKind = "aborted"
        raw_msg = (
            (abort_signal.reason if abort_signal is not None and abort_signal.reason else "")
            or str(exc)
            or "请求已取消"
        )
        err_msg = redact_error_tokens(raw_msg)
    else:
        reason = "error"
        status_code = None
        if isinstance(exc, HTTPError):
            status_code = exc.code
            error_kind = "http"
            _, diag = format_http_error(exc)
            err_msg = f"HTTP {exc.code}: {diag}" if diag else f"HTTP {exc.code}"
        else:
            if isinstance(exc, TimeoutError) or (
                isinstance(exc, URLError) and isinstance(exc.reason, TimeoutError)
            ):
                error_kind = "timeout"
            elif isinstance(
                exc,
                (URLError, ConnectionError, ssl.SSLError, http.client.HTTPException, OSError),
            ):
                error_kind = "network"
            else:
                error_kind = "other"
            err_msg = redact_error_tokens(f"{type(exc).__name__}: {exc}")
    err_msg_obj = AssistantMessage(
        blocks=tuple(blocks),
        stop_reason=reason,
        usage=usage,
        error_message=err_msg,
    )
    return StreamError(
        reason=reason,
        message=err_msg_obj,
        error_message=err_msg,
        latency_ms=round((time.perf_counter() - started_at) * 1000, 3),
        status_code=status_code,
        error_kind=error_kind,
    )


# 从 HTTP 429 响应头解析合法数字 Retry-After，并夹紧在 [0.1, 10.0] 秒内
def parse_retry_after_seconds(headers: Any) -> float | None:
    if headers is None:
        return None
    raw_val = headers.get("Retry-After") if hasattr(headers, "get") else None
    if raw_val is None and isinstance(headers, Mapping):
        for key, value in headers.items():
            if isinstance(key, str) and key.lower() == "retry-after":
                raw_val = value
                break
    if isinstance(raw_val, bool) or raw_val is None:
        return None
    try:
        parsed = float(str(raw_val).strip())
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed) or parsed < 0.0:
        return None
    return max(0.1, min(10.0, parsed))


# 安全关停底层阻塞套接字读写通道（仅执行 shutdown 唤醒阻塞线程，由持有线程负责 close fd 防复用竞态）
def _shutdown_socket(sock: object) -> None:
    if sock is None:
        return
    shutdown_fn = getattr(sock, "shutdown", None)
    if callable(shutdown_fn):
        try:
            shutdown_fn(socket.SHUT_RDWR)
        except OSError:
            pass


# 静默关闭响应或流对象，忽略重复关闭或重入异常
def _close_quietly(obj: object) -> None:
    close_fn = getattr(obj, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except (OSError, ValueError, AttributeError, RuntimeError):
            pass


# 取消回调：优先仅关停响应底层 socket 以零锁唤醒阻塞读线程；仅无 socket 替身对象回退直接关流
def _abort_response(response: object) -> None:
    sock = _extract_response_socket(response)
    if sock is not None:
        _shutdown_socket(sock)
        return
    _close_quietly(response)


# 从 urllib/http.client 响应对象提取底层 socket 引用（不存在时返回 None）
def _extract_response_socket(response: object) -> object | None:
    direct = getattr(response, "sock", None)
    if direct is not None:
        return direct
    fp = getattr(response, "fp", None)
    raw = getattr(fp, "raw", None)
    return getattr(raw, "_sock", None)


# 受控 HTTP 响应包装器：在退出上下文或关闭流时线程安全且幂等地退订全部取消监听器并关闭底层响应，零猴子补丁
class _ManagedHTTPResponse:
    # 绑定原始响应对象与取消监听清理回调
    def __init__(self, inner: Any, on_close: Callable[[], None]) -> None:
        self._inner = inner
        self._on_close = on_close
        self._close_lock = threading.Lock()
        self._closed = False

    # 进入 with 上下文返回自身
    def __enter__(self) -> "_ManagedHTTPResponse":
        enter_fn = getattr(self._inner, "__enter__", None)
        if callable(enter_fn):
            enter_fn()
        return self

    # 退出 with 上下文时确定性清理监听器并关闭响应
    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    # 透传逐行字节迭代能力
    def __iter__(self) -> Iterator[bytes]:
        return iter(self._inner)

    # 透传 read 读取能力
    def read(self, amt: int | None = None) -> bytes:
        return self._inner.read() if amt is None else self._inner.read(amt)

    # 线程安全幂等释放所有取消回调并关闭底层响应
    def close(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        try:
            self._on_close()
        finally:
            _close_quietly(self._inner)

    # 透传其余响应属性（如 status / headers / fp）
    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


# 提取 URL 的规范化源三元组 (scheme, host, port)，用于判定跨源重定向
def _origin_tuple(url: str) -> tuple[str, str, int]:
    parsed = urlsplit(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"非法重定向端口：{redact_error_tokens(url)}") from exc
    if port is None:
        port = 443 if scheme == "https" else (80 if scheme == "http" else 0)
    return scheme, host, port


# 判断请求是否携带敏感鉴权头、URL 内嵌账密或查询串密钥，用于拦截 HTTPS->HTTP 降级重定向
def _request_is_authenticated(req: Request) -> bool:
    for hdr_map in (req.headers, req.unredirected_hdrs):
        for key in hdr_map:
            if key.lower() in _SENSITIVE_REDIRECT_HEADERS:
                return True
    parsed = urlsplit(req.full_url)
    if parsed.username is not None or parsed.password is not None:
        return True
    return _QUERY_KEY_RE.search(req.full_url) is not None


# 安全重定向处理器：仅放行 http/https、拒绝已鉴权 HTTPS->HTTP 降级、跨源剥离全部敏感鉴权头（可选直接阻断跨源）
class _SafeHTTPRedirectHandler(HTTPRedirectHandler):
    # 配置是否允许跨源重定向（默认允许但剥离敏感头；Telegram 等敏感端点可设为 False 直接拒跳）
    def __init__(self, *, allow_cross_origin: bool = True) -> None:
        super().__init__()
        self._allow_cross_origin = bool(allow_cross_origin)

    # 在默认 30x 处理前拦截非 http/https 协议，阻断 ftp/file 等协议并防止报错回显未脱敏 URL
    def http_error_302(self, req: Request, fp: Any, code: int, msg: str, headers: Any) -> Any:
        location = headers.get("location") or headers.get("uri")
        if isinstance(location, str) and location.strip():
            scheme = urlsplit(location.strip()).scheme.lower()
            if scheme not in {"", "http", "https"}:
                raise HTTPError(
                    redact_error_tokens(req.full_url),
                    code,
                    f"{msg} - 禁止重定向至非 http/https 协议（{scheme}）",
                    headers,
                    fp,
                )
        return super().http_error_302(req, fp, code, msg, headers)

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302

    # 校验重定向目标并构造新 Request：拒绝非 http/https、已鉴权 HTTPS->HTTP 降级，跨源时剥离全部敏感头
    def redirect_request(
        self,
        req: Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> Request | None:
        new_parsed = urlsplit(newurl)
        new_scheme = new_parsed.scheme.lower()
        if new_scheme not in {"http", "https"} or not new_parsed.hostname:
            raise HTTPError(
                redact_error_tokens(req.full_url),
                code,
                f"{msg} - 禁止重定向至非法目标协议或空主机",
                headers,
                fp,
            )
        try:
            old_origin = _origin_tuple(req.full_url)
            new_origin = _origin_tuple(newurl)
        except ValueError as exc:
            raise HTTPError(redact_error_tokens(req.full_url), code, str(exc), headers, fp) from None

        origin_changed = new_origin != old_origin
        if old_origin[0] == "https" and new_origin[0] == "http" and _request_is_authenticated(req):
            raise HTTPError(
                redact_error_tokens(req.full_url),
                code,
                f"{msg} - 拒绝已鉴权请求从 HTTPS 降级重定向至 HTTP",
                headers,
                fp,
            )
        if origin_changed and not self._allow_cross_origin:
            raise HTTPError(
                redact_error_tokens(req.full_url),
                code,
                f"{msg} - 拒绝跨源重定向",
                headers,
                fp,
            )
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        if origin_changed:
            new_req.headers = {
                k: v
                for k, v in new_req.headers.items()
                if k.lower() not in _SENSITIVE_REDIRECT_HEADERS
            }
        return new_req


# 单轨可中断 HTTP 请求发起器：保留 urllib 代理与安全重定向能力，并在建连后即刻挂接 socket 取消回调
def open_http_request(
    request: Request,
    *,
    timeout: float = 60,
    abort_signal: AbortSignal | None = None,
    proxies: Mapping[str, str] | None = None,
    allow_cross_origin_redirects: bool = True,
) -> Any:
    raise_if_aborted(abort_signal)
    req_scheme = urlsplit(request.full_url).scheme.lower()
    if req_scheme not in {"http", "https"}:
        raise URLError(f"仅支持 http/https 请求协议：{req_scheme!r}")
    unsub_lock = threading.Lock()
    unsubs: list[Callable[[], None]] = []
    released = False

    # 将新建套接字登记到当前请求的取消清理表
    def _track_socket(sock: object) -> None:
        if abort_signal is None or sock is None:
            return
        unsub = abort_signal.subscribe(lambda s=sock: _shutdown_socket(s))
        with unsub_lock:
            if released:
                unsub()
            else:
                unsubs.append(unsub)

    # 幂等退订本次请求登记的全部取消回调
    def _release_unsubs() -> None:
        nonlocal released
        with unsub_lock:
            if released:
                return
            released = True
            pending = list(unsubs)
            unsubs.clear()
        for unsub in pending:
            unsub()

    # 支持协同取消的 HTTP 连接子类：建连后即刻绑定 socket 中断回调
    class _AbortableHTTPConnection(http.client.HTTPConnection):
        # 建连前后检查取消信号并跟踪底层套接字
        def connect(self) -> None:
            raise_if_aborted(abort_signal)
            super().connect()
            _track_socket(self.sock)
            if abort_signal is not None and abort_signal.aborted:
                _shutdown_socket(self.sock)
                raise StreamAbortedError(abort_signal.reason or "请求已取消")

    # 支持协同取消的 HTTPS 连接子类：建连与 TLS 握手完成后即刻绑定 socket 中断回调
    class _AbortableHTTPSConnection(http.client.HTTPSConnection):
        # 建连前后检查取消信号并跟踪底层 TLS 套接字
        def connect(self) -> None:
            raise_if_aborted(abort_signal)
            super().connect()
            _track_socket(self.sock)
            if abort_signal is not None and abort_signal.aborted:
                _shutdown_socket(self.sock)
                raise StreamAbortedError(abort_signal.reason or "请求已取消")

    # 使用可中断 HTTP 连接的 urllib 处理器
    class _AbortableHTTPHandler(HTTPHandler):
        # 替换默认 HTTPConnection 为可中断子类
        def http_open(self, req: Request) -> Any:
            return self.do_open(_AbortableHTTPConnection, req)

    # 使用可中断 HTTPS 连接的 urllib 处理器（保留默认 SSL 上下文）
    class _AbortableHTTPSHandler(HTTPSHandler):
        # 替换默认 HTTPSConnection 为可中断子类
        def https_open(self, req: Request) -> Any:
            return self.do_open(_AbortableHTTPSConnection, req, context=self._context)

    handlers: list[Any] = [
        _AbortableHTTPHandler(),
        _AbortableHTTPSHandler(),
        _SafeHTTPRedirectHandler(allow_cross_origin=allow_cross_origin_redirects),
    ]
    if proxies is not None:
        handlers.insert(0, ProxyHandler(dict(proxies)))
    opener = build_opener(*handlers)
    try:
        response = opener.open(request, timeout=timeout)
    except Exception:
        _release_unsubs()
        if abort_signal is not None and abort_signal.aborted:
            raise StreamAbortedError(abort_signal.reason or "请求已取消") from None
        raise
    except BaseException:
        _release_unsubs()
        raise
    if abort_signal is not None and abort_signal.aborted:
        _release_unsubs()
        _close_quietly(response)
        raise StreamAbortedError(abort_signal.reason or "请求已取消")
    return _ManagedHTTPResponse(response, _release_unsubs)


# 构造 JSON POST 请求，并在连接或指定读取阶段遇瞬时网络/TLS/5xx/429 时执行可中断指数退避重试
def _post_with_retry(
    url: str,
    payload: dict[str, object],
    headers: dict[str, str],
    *,
    max_retries: int = 2,
    timeout: int = 60,
    abort_signal: AbortSignal | None = None,
    operation: Callable[[Any], _T],
) -> _T:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req_headers = {
        "Content-Type": "application/json",
        "User-Agent": "my-helper-v2/0.2",
        **headers,
    }
    for attempt in range(max_retries + 1):
        raise_if_aborted(abort_signal)
        request = Request(url, data=body, headers=req_headers, method="POST")
        delay = 0.5 * (2**attempt)
        try:
            response = open_http_request(request, timeout=timeout, abort_signal=abort_signal)
            return operation(response)
        except StreamAbortedError:
            raise
        except HTTPError as error:
            if abort_signal is not None and abort_signal.aborted:
                _close_quietly(error)
                raise StreamAbortedError(abort_signal.reason or "请求已取消") from None
            if (error.code < 500 and error.code != 429) or attempt >= max_retries:
                formatted_error, _ = format_http_error(error)
                if formatted_error is error:
                    raise
                raise formatted_error from error
            if error.code == 429:
                retry_after = parse_retry_after_seconds(error.headers)
                if retry_after is not None:
                    delay = retry_after
            _close_quietly(error)
        except _TRANSIENT_HTTP_ERRORS:
            if abort_signal is not None and abort_signal.aborted:
                raise StreamAbortedError(abort_signal.reason or "请求已取消") from None
            if attempt >= max_retries:
                raise
        except Exception:
            if abort_signal is not None and abort_signal.aborted:
                raise StreamAbortedError(abort_signal.reason or "请求已取消") from None
            raise

        if abort_signal is not None:
            if abort_signal.wait(delay):
                raise StreamAbortedError(abort_signal.reason or "请求已取消")
        else:
            time.sleep(delay)
    raise RuntimeError("请求重试耗尽。")


# 分块有界读取 HTTP 响应体字节流（预检 Content-Length 并封顶 max_bytes 防容器 OOM，兼容零参测试替身 read()）
def _read_bounded_response_bytes(
    response: Any,
    *,
    max_bytes: int,
    abort_signal: AbortSignal | None = None,
) -> bytes:
    headers = getattr(response, "headers", None)
    raw_cl = headers.get("Content-Length") if headers is not None and hasattr(headers, "get") else None
    if raw_cl is not None:
        try:
            declared_len = int(str(raw_cl).strip())
        except ValueError:
            declared_len = -1
        if declared_len > max_bytes:
            raise ValueError(f"HTTP 响应体大小（{declared_len} 字节）超过上限（最大 {max_bytes} 字节）。")
    buf = bytearray()
    while True:
        raise_if_aborted(abort_signal)
        take = min(_HTTP_READ_CHUNK_BYTES, max_bytes - len(buf) + 1)
        try:
            chunk = response.read(take)
        except TypeError:
            if buf:
                raise
            raw = response.read()
            raise_if_aborted(abort_signal)
            if len(raw) > max_bytes:
                raise ValueError(f"HTTP 响应体大小超过上限（最大 {max_bytes} 字节）。")
            return raw
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise ValueError(f"HTTP 响应体大小超过上限（最大 {max_bytes} 字节）。")
    raise_if_aborted(abort_signal)
    return bytes(buf)


# 有界读取 HTTP 响应字节流并按 UTF-8 解码，支持读取阶段即时协同取消与防 OOM 上限
def _read_utf8_body(
    response: Any,
    abort_signal: AbortSignal | None = None,
    *,
    max_bytes: int | None = None,
) -> str:
    limit = MAX_HTTP_RESPONSE_BODY_BYTES if max_bytes is None else max_bytes
    unsub = (
        abort_signal.subscribe(lambda: _abort_response(response))
        if abort_signal is not None
        else None
    )
    try:
        with response:
            raise_if_aborted(abort_signal)
            raw = _read_bounded_response_bytes(response, max_bytes=limit, abort_signal=abort_signal)
            return raw.decode("utf-8")
    except StreamAbortedError:
        raise
    except Exception:
        if abort_signal is not None and abort_signal.aborted:
            raise StreamAbortedError(abort_signal.reason or "请求已取消") from None
        raise
    finally:
        if unsub is not None:
            unsub()


# 使用标准库发送可中断 JSON POST 请求（连接与响应体读取均纳入最多 2 次可中断退避重试）
def default_post_json(
    url: str,
    payload: dict[str, object],
    headers: dict[str, str],
    *,
    max_retries: int = 2,
    abort_signal: AbortSignal | None = None,
) -> dict[str, object]:
    raw_text = _post_with_retry(
        url,
        payload,
        headers,
        max_retries=max_retries,
        abort_signal=abort_signal,
        operation=lambda resp: _read_utf8_body(resp, abort_signal),
    )
    return json.loads(raw_text)


# 使用标准库发起可中断 SSE 流式 POST 请求并逐行吐出 UTF-8 文本（退出或取消时确定性关闭底层连接）
def default_post_stream(
    url: str,
    payload: dict[str, object],
    headers: dict[str, str],
    *,
    max_retries: int = 2,
    abort_signal: AbortSignal | None = None,
) -> Iterator[str]:
    response = _post_with_retry(
        url,
        payload,
        headers,
        max_retries=max_retries,
        abort_signal=abort_signal,
        operation=lambda resp: resp,
    )
    unsub = (
        abort_signal.subscribe(lambda: _abort_response(response))
        if abort_signal is not None
        else None
    )
    try:
        line_limit = MAX_SSE_LINE_BYTES
        readline_fn = getattr(response, "readline", None)
        with response:
            if callable(readline_fn):
                while True:
                    raise_if_aborted(abort_signal)
                    raw_line = readline_fn(line_limit + 1)
                    raise_if_aborted(abort_signal)
                    if not raw_line:
                        break
                    if len(raw_line) > line_limit:
                        raise ValueError(f"SSE 单行长度超过上限（最大 {line_limit} 字节）。")
                    yield raw_line.decode("utf-8")
            else:
                for raw_line in response:
                    raise_if_aborted(abort_signal)
                    if len(raw_line) > line_limit:
                        raise ValueError(f"SSE 单行长度超过上限（最大 {line_limit} 字节）。")
                    yield raw_line.decode("utf-8")
            raise_if_aborted(abort_signal)
    except StreamAbortedError:
        raise
    except Exception:
        if abort_signal is not None and abort_signal.aborted:
            raise StreamAbortedError(abort_signal.reason or "请求已取消") from None
        raise
    finally:
        if unsub is not None:
            unsub()


# 判断已累积的 SSE data 缓冲是否已形成完整 JSON 对象或 [DONE] 哨兵（兼容省略空行分隔的紧凑流）
def _is_complete_sse_payload(text: str) -> bool:
    stripped = text.strip()
    if stripped == "[DONE]":
        return True
    if not (stripped.startswith("{") and stripped.endswith("}")):
        return False
    try:
        return isinstance(json.loads(stripped), dict)
    except json.JSONDecodeError:
        return False


# 通用 SSE 行流解析器：兼容标准空行分隔、多行 data 拼接及紧凑 JSON 帧，退出/异常时确定性关闭内层流
def iter_sse_events(lines: Iterable[str]) -> Iterator[tuple[str, str]]:
    event_name = ""
    data_lines: list[str] = []

    try:
        for raw_line in lines:
            line = raw_line.rstrip("\r\n")
            if line == "":
                if data_lines:
                    payload = "\n".join(data_lines).strip()
                    if payload:
                        yield event_name, payload
                event_name = ""
                data_lines = []
                continue
            if line.startswith(":"):
                continue
            if line.startswith("event:"):
                if data_lines:
                    payload = "\n".join(data_lines).strip()
                    if payload:
                        yield event_name, payload
                    data_lines = []
                event_name = line[6:].strip()
                continue
            if line.startswith("data:"):
                val = line[5:]
                if val.startswith(" "):
                    val = val[1:]
                if not val.strip() and not data_lines:
                    continue
                if data_lines:
                    prev = "\n".join(data_lines)
                    if _is_complete_sse_payload(prev) or val.strip() == "[DONE]":
                        payload = prev.strip()
                        if payload:
                            yield event_name, payload
                        event_name = ""
                        data_lines = []
                data_lines.append(val)

        if data_lines:
            payload = "\n".join(data_lines).strip()
            if payload:
                yield event_name, payload
    finally:
        close_fn = getattr(lines, "close", None)
        if callable(close_fn):
            close_fn()
