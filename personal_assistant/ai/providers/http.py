"""Layer 1 共享纯异步 httpx + SSE 传输底座：显式 5 跳安全重定向、429 Retry-After 退避、凭据全脱敏、有界流读与统一错误收口。"""
from __future__ import annotations

import asyncio
import contextlib
import json
import math
import re
import ssl
import time
from collections.abc import AsyncIterable, AsyncIterator, Mapping, Sequence
from typing import Any, Protocol
from urllib.parse import urljoin, urlsplit

import httpx

from personal_assistant.ai.protocol import (
    AssistantBlock,
    AssistantMessage,
    StreamError,
    StreamErrorKind,
    TokenUsage,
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
MAX_REDIRECTS = 5
REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_SENSITIVE_REDIRECT_HEADERS = frozenset(
    {
        "authorization",
        "x-api-key",
        "x-goog-api-key",
        "x-subscription-token",
        "cookie",
        "proxy-authorization",
    }
)
_CROSS_ORIGIN_STRIP_HEADERS = _SENSITIVE_REDIRECT_HEADERS | frozenset({"host"})
_TRANSIENT_TRANSPORT_ERRORS = (
    httpx.TransportError,
    TimeoutError,
    OSError,
    ssl.SSLError,
)
_DEFAULT_HTTP_TIMEOUT = httpx.Timeout(connect=15.0, read=60.0, write=30.0, pool=15.0)
_DEFAULT_HTTP_LIMITS = httpx.Limits(max_connections=32, max_keepalive_connections=16)


# 异步 JSON POST 传输契约
class AsyncPostJson(Protocol):
    # 异步发送 JSON POST 请求并返回解析后的 JSON 字典
    async def __call__(
        self,
        url: str,
        payload: dict[str, object],
        headers: dict[str, str],
    ) -> dict[str, object]: ...


# 异步 SSE 流式 POST 传输契约
class AsyncPostStream(Protocol):
    # 异步发送流式 POST 请求并逐行吐出 UTF-8 文本行
    def __call__(
        self,
        url: str,
        payload: dict[str, object],
        headers: dict[str, str],
    ) -> AsyncIterator[str]: ...


# 将任意值安全解析为非负整数（拒绝布尔值、非有限浮点与非数字类型）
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


# 大模型上游 HTTP 非 2xx 状态码结构化异常（URL、原因短语与最多 1024 字节错误体在构造阶段即完成全量脱敏）
class ProviderHttpStatusError(RuntimeError):
    # 脱敏并保存状态码、原因短语、请求地址、响应头与截断后的错误体摘要
    def __init__(
        self,
        *,
        status_code: int,
        reason: str,
        url: str,
        headers: Mapping[str, str] | None = None,
        body_preview: str = "",
    ) -> None:
        self.status_code = status_code
        self.reason = redact_error_tokens(str(reason or "").strip())
        self.url = redact_error_tokens(str(url or ""))
        self.headers: dict[str, str] = dict(headers) if headers is not None else {}
        self.body_preview = redact_error_tokens(str(body_preview or "").strip())
        if self.body_preview and self.body_preview not in self.reason:
            diag = f"{self.reason} | {self.body_preview}" if self.reason else self.body_preview
        else:
            diag = self.reason
        message = f"HTTP {status_code}: {diag}" if diag else f"HTTP {status_code}"
        super().__init__(message)


# 返回当前正在运行的 asyncio 事件循环；无运行中循环时返回 None
def running_loop_or_none() -> asyncio.AbstractEventLoop | None:
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None


# 确定性异步关闭任意异步迭代器（供翻译器与 SSE 解析器 finally 复用）
async def _aclose_async_iter(obj: object) -> None:
    aclose_fn = getattr(obj, "aclose", None)
    if callable(aclose_fn):
        await aclose_fn()


# 将 httpx 底层异常文本经 redact_error_tokens 脱敏并保留原异常子类，防止原始 URL 查询密钥或账密泄漏至日志/调用方
def _redact_httpx_error(exc: httpx.HTTPError) -> httpx.HTTPError:
    raw = str(exc)
    clean = redact_error_tokens(raw)
    if clean == raw:
        return exc
    try:
        return type(exc)(clean)
    except TypeError:
        return httpx.TransportError(clean)


# 统一将流式翻译器捕获的普通异常收敛为脱敏后的 StreamError（严禁吞掉 asyncio.CancelledError 等 BaseException）
def build_stream_error(
    exc: Exception,
    *,
    blocks: Sequence[AssistantBlock],
    usage: TokenUsage | None,
    started_at: float,
) -> StreamError:
    status_code: int | None = None
    if isinstance(exc, ProviderHttpStatusError):
        status_code = exc.status_code
        error_kind: StreamErrorKind = "http"
        err_msg = redact_error_tokens(str(exc))
    else:
        if isinstance(exc, (httpx.TimeoutException, TimeoutError)):
            error_kind = "timeout"
        elif isinstance(exc, (httpx.TransportError, ConnectionError, ssl.SSLError, OSError)):
            error_kind = "network"
        else:
            error_kind = "other"
        err_msg = redact_error_tokens(f"{type(exc).__name__}: {exc}")

    err_msg_obj = AssistantMessage(
        blocks=tuple(blocks),
        stop_reason="error",
        usage=usage,
        error_message=err_msg,
    )
    return StreamError(
        reason="error",
        message=err_msg_obj,
        error_message=err_msg,
        latency_ms=round((time.perf_counter() - started_at) * 1000, 3),
        status_code=status_code,
        error_kind=error_kind,
    )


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


# 判断请求是否携带 6 类敏感鉴权头、URL 内嵌账密或查询串密钥，用于拦截已鉴权 HTTPS->HTTP 降级重定向
def _request_is_authenticated(url: str, headers: Mapping[str, str]) -> bool:
    for key in headers:
        if key.lower() in _SENSITIVE_REDIRECT_HEADERS:
            return True
    parsed = urlsplit(url)
    if parsed.username is not None or parsed.password is not None:
        return True
    return _QUERY_KEY_RE.search(url) is not None


# 有界读取错误响应最多 1024 字节预览文本并确定性关闭底层流，避免大错误体 OOM 或连接泄漏
async def _read_error_preview(response: httpx.Response) -> str:
    buf = bytearray()
    try:
        async for chunk in response.aiter_bytes():
            if not chunk:
                continue
            remaining = _MAX_HTTP_ERROR_BODY_BYTES - len(buf)
            if remaining > 0:
                buf.extend(chunk[:remaining])
            if len(buf) >= _MAX_HTTP_ERROR_BODY_BYTES:
                break
    except (httpx.HTTPError, OSError, ValueError):
        pass
    finally:
        await response.aclose()
    return bytes(buf).decode("utf-8", errors="replace").strip()


# 将非 2xx httpx.Response 转换为脱敏且已关闭底层流的 ProviderHttpStatusError
async def _build_status_error(response: httpx.Response) -> ProviderHttpStatusError:
    status_code = response.status_code
    reason = response.reason_phrase
    url = str(response.url) if response.request is not None else ""
    headers = dict(response.headers)
    preview = await _read_error_preview(response)
    return ProviderHttpStatusError(
        status_code=status_code,
        reason=reason,
        url=url,
        headers=headers,
        body_preview=preview,
    )


# 预检 Content-Length 并逐块有界读取响应字节流（硬封顶 16 MiB 防容器 OOM）
async def _read_bounded_body_bytes(
    response: httpx.Response,
    *,
    max_bytes: int = MAX_HTTP_RESPONSE_BODY_BYTES,
) -> bytes:
    raw_cl = response.headers.get("content-length")
    if raw_cl is not None:
        try:
            declared = int(raw_cl.strip())
        except ValueError:
            declared = -1
        if declared > max_bytes:
            raise ValueError(f"HTTP 响应体大小（{declared} 字节）超过上限（最大 {max_bytes} 字节）。")
    buf = bytearray()
    async for chunk in response.aiter_bytes():
        if not chunk:
            continue
        if len(buf) + len(chunk) > max_bytes:
            raise ValueError(f"HTTP 响应体大小超过上限（最大 {max_bytes} 字节）。")
        buf.extend(chunk)
    return bytes(buf)


# 基于 resp.aiter_bytes()（零攒包）的严格有界 UTF-8 按行读取器（绝不用无界 aiter_lines()，单行超 2 MiB 即刻拒收防 OOM）
async def _iter_bounded_utf8_lines(
    response: httpx.Response,
    *,
    max_line_bytes: int = MAX_SSE_LINE_BYTES,
) -> AsyncIterator[str]:
    buf = bytearray()
    async for chunk in response.aiter_bytes():
        if not chunk:
            continue
        pos = 0
        chunk_len = len(chunk)
        while pos < chunk_len:
            nl = chunk.find(b"\n", pos)
            if nl == -1:
                if len(buf) + (chunk_len - pos) > max_line_bytes:
                    raise ValueError(f"SSE 单行长度超过上限（最大 {max_line_bytes} 字节）。")
                buf.extend(chunk[pos:])
                break
            segment_len = (nl - pos) + 1
            if len(buf) + segment_len > max_line_bytes:
                raise ValueError(f"SSE 单行长度超过上限（最大 {max_line_bytes} 字节）。")
            if buf:
                buf.extend(chunk[pos : nl + 1])
                raw_line = bytes(buf)
                buf.clear()
            else:
                raw_line = chunk[pos : nl + 1]
            yield raw_line.decode("utf-8")
            pos = nl + 1
    if buf:
        if len(buf) > max_line_bytes:
            raise ValueError(f"SSE 单行长度超过上限（最大 {max_line_bytes} 字节）。")
        yield bytes(buf).decode("utf-8")


# 大模型翻译器专用纯异步 httpx 客户端：封装连接池、显式安全重定向、429/5xx 异步重试与有界 SSE 流读
class AsyncProviderHttpClient:
    # 初始化禁用自动重定向、保留系统代理信任（支持本机 Ollama/vLLM 与用户代理）的 httpx.AsyncClient
    def __init__(
        self,
        *,
        timeout: httpx.Timeout | float | None = None,
        limits: httpx.Limits | None = None,
        trust_env: bool = True,
        allow_cross_origin_redirects: bool = True,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._allow_cross_origin_redirects = bool(allow_cross_origin_redirects)
        resolved_timeout = _DEFAULT_HTTP_TIMEOUT if timeout is None else timeout
        if transport is not None:
            self._client = httpx.AsyncClient(
                follow_redirects=False,
                trust_env=trust_env,
                timeout=resolved_timeout,
                transport=transport,
            )
        else:
            self._client = httpx.AsyncClient(
                follow_redirects=False,
                trust_env=trust_env,
                timeout=resolved_timeout,
                limits=_DEFAULT_HTTP_LIMITS if limits is None else limits,
            )

    # 显式 5 跳安全重定向循环：仅放行 http/https、拦死已鉴权 HTTPS->HTTP 降级、跨源剥离 6 类敏感头并按状态码保留/降级方法
    async def _send_with_safe_redirects(
        self,
        method: str,
        url: str,
        *,
        content: bytes | None,
        headers: Mapping[str, str],
        allow_cross_origin_redirects: bool | None = None,
    ) -> httpx.Response:
        allow_cross = (
            self._allow_cross_origin_redirects
            if allow_cross_origin_redirects is None
            else bool(allow_cross_origin_redirects)
        )
        cur_method = method
        cur_url = url
        cur_content = content
        cur_headers = dict(headers)

        parsed_init = urlsplit(cur_url)
        if parsed_init.scheme.lower() not in {"http", "https"} or not parsed_init.hostname:
            raise ValueError(f"仅支持 http/https 请求协议：{redact_error_tokens(cur_url)}")
        prev_origin = _origin_tuple(cur_url)
        prev_authenticated = _request_is_authenticated(cur_url, cur_headers)

        for hop in range(MAX_REDIRECTS + 1):
            req = self._client.build_request(
                cur_method,
                cur_url,
                content=cur_content,
                headers=cur_headers,
            )
            resp = await self._client.send(req, stream=True)
            if resp.status_code not in REDIRECT_STATUSES:
                return resp

            status_code = resp.status_code
            reason = resp.reason_phrase
            resp_headers = dict(resp.headers)
            location = (resp.headers.get("location") or "").strip()
            await resp.aclose()

            if not location:
                raise ProviderHttpStatusError(
                    status_code=status_code,
                    reason=f"{reason} - 重定向响应缺少 Location 头",
                    url=cur_url,
                    headers=resp_headers,
                )
            if hop >= MAX_REDIRECTS:
                raise ProviderHttpStatusError(
                    status_code=status_code,
                    reason=f"{reason} - 重定向次数超过上限（{MAX_REDIRECTS}）",
                    url=cur_url,
                    headers=resp_headers,
                )

            loc_scheme = urlsplit(location).scheme.lower()
            if loc_scheme not in {"", "http", "https"}:
                raise ProviderHttpStatusError(
                    status_code=status_code,
                    reason=f"{reason} - 禁止重定向至非 http/https 协议（{loc_scheme}）",
                    url=cur_url,
                    headers=resp_headers,
                )
            next_url = urljoin(cur_url, location)
            next_parsed = urlsplit(next_url)
            if next_parsed.scheme.lower() not in {"http", "https"} or not next_parsed.hostname:
                raise ProviderHttpStatusError(
                    status_code=status_code,
                    reason=f"{reason} - 禁止重定向至非法目标协议或空主机",
                    url=cur_url,
                    headers=resp_headers,
                )
            try:
                next_origin = _origin_tuple(next_url)
            except ValueError as exc:
                raise ProviderHttpStatusError(
                    status_code=status_code,
                    reason=str(exc),
                    url=cur_url,
                    headers=resp_headers,
                ) from None

            origin_changed = next_origin != prev_origin
            if prev_origin[0] == "https" and next_origin[0] == "http" and prev_authenticated:
                raise ProviderHttpStatusError(
                    status_code=status_code,
                    reason=f"{reason} - 拒绝已鉴权请求从 HTTPS 降级重定向至 HTTP",
                    url=cur_url,
                    headers=resp_headers,
                )
            if origin_changed and not allow_cross:
                raise ProviderHttpStatusError(
                    status_code=status_code,
                    reason=f"{reason} - 拒绝跨源重定向",
                    url=cur_url,
                    headers=resp_headers,
                )
            if origin_changed:
                cur_headers = {
                    k: v for k, v in cur_headers.items() if k.lower() not in _CROSS_ORIGIN_STRIP_HEADERS
                }
            if status_code in {301, 302, 303} and cur_method != "GET":
                cur_method = "GET"
                cur_content = None
                cur_headers = {
                    k: v
                    for k, v in cur_headers.items()
                    if k.lower() not in {"content-type", "content-length"}
                }

            cur_url = next_url
            prev_origin = next_origin
            prev_authenticated = _request_is_authenticated(cur_url, cur_headers)

        raise RuntimeError("重定向循环异常结束。")

    # 构造带默认 JSON/UA 头的请求头字典（调用方显式头大小写无关覆盖默认值）
    @staticmethod
    def _merge_post_headers(headers: Mapping[str, str]) -> dict[str, str]:
        merged = dict(headers)
        lower_keys = {k.lower() for k in merged}
        if "content-type" not in lower_keys:
            merged["Content-Type"] = "application/json"
        if "user-agent" not in lower_keys:
            merged["User-Agent"] = "my-helper-v2/0.2"
        return merged

    # 异步发送 JSON POST 请求：连接/状态码/有界体读均纳入 429/5xx/瞬时传输故障的指数退避重试（原生响应 CancelledError）
    async def post_json(
        self,
        url: str,
        payload: dict[str, object],
        headers: dict[str, str],
        *,
        max_retries: int = 2,
        max_bytes: int = MAX_HTTP_RESPONSE_BODY_BYTES,
    ) -> dict[str, object]:
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req_headers = self._merge_post_headers(headers)

        for attempt in range(max_retries + 1):
            delay = 0.5 * (2**attempt)
            try:
                resp = await self._send_with_safe_redirects(
                    "POST",
                    url,
                    content=body_bytes,
                    headers=req_headers,
                )
                if resp.status_code >= 400:
                    raise await _build_status_error(resp)
                try:
                    raw = await _read_bounded_body_bytes(resp, max_bytes=max_bytes)
                finally:
                    await resp.aclose()
                return json.loads(raw.decode("utf-8"))
            except ProviderHttpStatusError as error:
                if (error.status_code < 500 and error.status_code != 429) or attempt >= max_retries:
                    raise
                if error.status_code == 429:
                    retry_after = parse_retry_after_seconds(error.headers)
                    if retry_after is not None:
                        delay = retry_after
            except _TRANSIENT_TRANSPORT_ERRORS as error:
                if attempt >= max_retries:
                    if isinstance(error, httpx.HTTPError):
                        redacted = _redact_httpx_error(error)
                        if redacted is not error:
                            raise redacted from None
                    raise
            except httpx.HTTPError as error:
                redacted = _redact_httpx_error(error)
                if redacted is not error:
                    raise redacted from None
                raise
            await asyncio.sleep(delay)
        raise RuntimeError("请求重试耗尽。")

    # 异步发起 SSE 流式 POST 请求：仅在首包前重试连接/429/5xx，随后以有界 2 MiB 行读器流式吐出 UTF-8 行并确保关闭连接
    async def post_stream(
        self,
        url: str,
        payload: dict[str, object],
        headers: dict[str, str],
        *,
        max_retries: int = 2,
        max_line_bytes: int = MAX_SSE_LINE_BYTES,
    ) -> AsyncIterator[str]:
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req_headers = self._merge_post_headers(headers)
        resp: httpx.Response | None = None

        for attempt in range(max_retries + 1):
            delay = 0.5 * (2**attempt)
            try:
                candidate = await self._send_with_safe_redirects(
                    "POST",
                    url,
                    content=body_bytes,
                    headers=req_headers,
                )
                if candidate.status_code >= 400:
                    raise await _build_status_error(candidate)
                resp = candidate
                break
            except ProviderHttpStatusError as error:
                if (error.status_code < 500 and error.status_code != 429) or attempt >= max_retries:
                    raise
                if error.status_code == 429:
                    retry_after = parse_retry_after_seconds(error.headers)
                    if retry_after is not None:
                        delay = retry_after
            except _TRANSIENT_TRANSPORT_ERRORS as error:
                if attempt >= max_retries:
                    if isinstance(error, httpx.HTTPError):
                        redacted = _redact_httpx_error(error)
                        if redacted is not error:
                            raise redacted from None
                    raise
            except httpx.HTTPError as error:
                redacted = _redact_httpx_error(error)
                if redacted is not error:
                    raise redacted from None
                raise
            await asyncio.sleep(delay)

        if resp is None:
            raise RuntimeError("请求重试耗尽。")

        try:
            async for line in _iter_bounded_utf8_lines(resp, max_line_bytes=max_line_bytes):
                yield line
        except httpx.HTTPError as error:
            redacted = _redact_httpx_error(error)
            if redacted is not error:
                raise redacted from None
            raise
        finally:
            await resp.aclose()

    # 判断底层 httpx.AsyncClient 是否已关闭
    @property
    def is_closed(self) -> bool:
        return bool(self._client.is_closed)

    # 关闭底层 httpx.AsyncClient 连接池
    async def aclose(self) -> None:
        await self._client.aclose()

    # 进入 async with 上下文返回当前客户端
    async def __aenter__(self) -> "AsyncProviderHttpClient":
        return self

    # 退出 async with 上下文时确定性关闭连接池
    async def __aexit__(self, *exc: object) -> None:
        del exc
        await self.aclose()


# 便捷无状态异步 JSON POST 入口（每次创建临时客户端并确定性关闭）
async def default_post_json(
    url: str,
    payload: dict[str, object],
    headers: dict[str, str],
    *,
    max_retries: int = 2,
) -> dict[str, object]:
    async with AsyncProviderHttpClient() as client:
        return await client.post_json(url, payload, headers, max_retries=max_retries)


# 便捷无状态异步 SSE 流式 POST 入口（每次创建临时客户端并在流结束/取消/早退时确定性先关响应再关连接池）
async def default_post_stream(
    url: str,
    payload: dict[str, object],
    headers: dict[str, str],
    *,
    max_retries: int = 2,
) -> AsyncIterator[str]:
    async with AsyncProviderHttpClient() as client:
        async with contextlib.aclosing(client.post_stream(url, payload, headers, max_retries=max_retries)) as lines:
            async for line in lines:
                yield line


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


# 通用异步 SSE 行流解析器：兼容标准空行分隔、多行 data 拼接及紧凑 JSON 帧，退出/异常/取消时确定性关闭内层流
async def aiter_sse_events(lines: AsyncIterable[str]) -> AsyncIterator[tuple[str, str]]:
    event_name = ""
    data_lines: list[str] = []

    try:
        async for raw_line in lines:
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
        await _aclose_async_iter(lines)
