"""纯异步 httpx Telegram Bot API 客户端：显式禁重定向防 SSRF、有界流读、原生 multipart 上传、全链路脱敏与 4096 字符智能分段。"""
from __future__ import annotations

import json
import math
import re
import ssl
from pathlib import Path
from typing import BinaryIO
from urllib.parse import quote

import httpx

from personal_assistant.assistant.attachments import (
    MAX_ATTACHMENT_BYTES,
    detect_media_type,
    open_safe_regular_file,
    sanitize_attachment_filename,
)
from personal_assistant.assistant.channels.telegram_config import (
    DEFAULT_TELEGRAM_API_BASE,
    _extract_url_secrets,
    _validate_api_base,
    _validate_proxy_url,
    redact_telegram_token as _config_redact_telegram_token,
)
from personal_assistant.assistant.channels.telegram_format import (
    TELEGRAM_MAX_MESSAGE_LEN,
    render_telegram_html_chunks,
    split_plain_utf16,
    strip_telegram_html_to_plain,
)
from personal_assistant.shared.primitives import (
    require_non_negative_float,
    require_positive_int,
)

TELEGRAM_MAX_CAPTION_LEN = 1024
TELEGRAM_MAX_PHOTO_BYTES = 10 * 1024 * 1024
MAX_TELEGRAM_JSON_RESPONSE_BYTES = 16 * 1024 * 1024
MAX_TELEGRAM_ERROR_BODY_BYTES = 65536
MAX_TELEGRAM_RETRY_AFTER_SECONDS = 300.0

_BOT_PREFIX_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])bot\d+(?::|%3[aA])[A-Za-z0-9_-]+")
_BARE_AA_TOKEN_RE = re.compile(r"\b\d{5,}(?::|%3[aA])AA[A-Za-z0-9_-]{4,}\b")

__all__ = [
    "DEFAULT_TELEGRAM_API_BASE",
    "MAX_TELEGRAM_ERROR_BODY_BYTES",
    "MAX_TELEGRAM_JSON_RESPONSE_BYTES",
    "MAX_TELEGRAM_RETRY_AFTER_SECONDS",
    "TELEGRAM_MAX_CAPTION_LEN",
    "TELEGRAM_MAX_MESSAGE_LEN",
    "TELEGRAM_MAX_PHOTO_BYTES",
    "TelegramAPIError",
    "TelegramClient",
    "is_transient_telegram_error",
    "redact_telegram_secrets",
    "redact_telegram_token",
    "resolve_telegram_retry_delay",
    "split_telegram_message",
]


# 脱敏错误与日志中的 /bot<token>、bot<digits>:<token>、裸 <digits>:<token>、URL 编码令牌及代理账密
def redact_telegram_token(text: str, bot_token: str = "") -> str:
    masked = _config_redact_telegram_token(text, bot_token)
    masked = _BOT_PREFIX_TOKEN_RE.sub("bot***", masked)
    masked = _BARE_AA_TOKEN_RE.sub("***", masked)
    return masked


# 单源全链路脱敏 bot_token、附加敏感词与代理/反代 URL 内嵌原始及解码双形态凭据（取并集绝不静默丢弃）
def redact_telegram_secrets(
    text: str,
    *,
    bot_token: str = "",
    proxy_url: str = "",
    api_base: str = "",
    extra_secrets: tuple[str, ...] = (),
) -> str:
    masked = redact_telegram_token(text, bot_token)
    url_secrets = _extract_url_secrets(proxy_url, api_base)
    all_secrets = tuple(dict.fromkeys((*extra_secrets, *url_secrets)))
    for secret in all_secrets:
        if not secret:
            continue
        masked = masked.replace(secret, "***")
        enc = quote(secret, safe="")
        if enc and enc != secret:
            masked = masked.replace(enc, "***")
    return masked


# 校验正数有限超时值（拒绝布尔值、NaN、Inf 与 <= 0）
def _require_positive_timeout(value: object, name: str = "timeout") -> float:
    parsed = require_non_negative_float(value, name)
    if parsed <= 0.0:
        raise ValueError(f"{name} 必须大于 0。")
    return parsed


# 将长消息按 <= max_len 字符智能分段（优先段落空行 → 换行 → 空格 → 硬切，零内容丢失）
def split_telegram_message(text: str, max_len: int = TELEGRAM_MAX_MESSAGE_LEN) -> list[str]:
    limit = require_positive_int(max_len, "max_len")
    remaining = text.strip()
    if not remaining:
        return []
    if len(remaining) <= limit:
        return [remaining]

    chunks: list[str] = []
    min_soft_cut = max(1, limit // 2)
    while remaining:
        if len(remaining) <= limit:
            chunks.append(remaining)
            break
        window = remaining[:limit]
        cut = -1
        for sep in ("\n\n", "\n", " "):
            pos = window.rfind(sep)
            if pos >= min_soft_cut:
                cut = pos
                break
        if cut <= 0:
            cut = limit
        piece = remaining[:cut].rstrip()
        if not piece:
            piece = remaining[:limit]
            cut = limit
        chunks.append(piece)
        remaining = remaining[cut:].lstrip()
    return chunks


# 校验 Telegram 远端文件相对路径（拒绝空值、控制符、查询串与 .. 穿越），返回 URL 编码路径
def _validate_remote_file_path(file_path: str) -> str:
    raw = str(file_path or "").strip()
    if not raw or any(bad in raw for bad in ("\x00", "\r", "\n", "\\", "?", "#", "://")):
        raise ValueError("Telegram 远端 file_path 非法。")
    clean = raw.lstrip("/")
    if not clean:
        raise ValueError("Telegram 远端 file_path 不能为空。")
    parts = clean.split("/")
    if any(not seg or seg in {".", ".."} for seg in parts):
        raise ValueError("Telegram 远端 file_path 不能包含空段或 .. 路径穿越。")
    return "/".join(quote(seg, safe="._-") for seg in parts)


# 区分 Telegram 远端下载明确触发的大小上限异常，便于与底层任意 ValueError 隔离并全链路脱敏
class _DownloadLimitError(ValueError):
    pass


# 复用单源 open_safe_regular_file 或已验证二进制流读取有界非空待上传字节
def _read_upload_source(file_source: Path | str | BinaryIO, *, max_bytes: int) -> tuple[str, bytes]:
    limit = require_positive_int(max_bytes, "max_bytes")
    if isinstance(file_source, (str, Path)):
        stream, _ = open_safe_regular_file(file_source, max_bytes=limit, allow_empty=False)
        with stream:
            raw = stream.read(limit + 1)
        default_name = Path(file_source).name
    else:
        raw = file_source.read(limit + 1)
        raw_name = getattr(file_source, "name", "")
        default_name = Path(raw_name).name if isinstance(raw_name, str) and raw_name else "file.bin"
    if not raw:
        raise ValueError(f"上传文件为空，拒绝发送：{default_name}")
    if len(raw) > limit:
        raise ValueError(f"上传文件大小超过上限（最大 {limit} 字节）。")
    return default_name, raw


# Telegram Bot API 异常：携带可选 HTTP 状态码、限流 retry_after 与已脱敏错误描述
class TelegramAPIError(RuntimeError):
    # 初始化已脱敏的 API 异常信息、方法名、HTTP 状态码与限流等待秒数
    def __init__(
        self,
        message: str,
        *,
        method: str = "",
        status_code: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.method = method
        self.status_code = status_code
        self.retry_after = retry_after


# 区分瞬态网络/限流/服务端异常（可自动重连）与永久鉴权/配置/重定向错误（401/403/404/3xx 等，须立即停试）
def is_transient_telegram_error(exc: TelegramAPIError) -> bool:
    code = exc.status_code
    return code is None or code in {408, 429} or code >= 500


# 计算 Telegram 瞬态错误重试等待秒数：仅当服务端提供有限正数（且非 bool）retry_after 时遵从，否则回退指数退避防热旋
def resolve_telegram_retry_delay(retry_after: float | None, fallback: float) -> float:
    if (
        retry_after is not None
        and not isinstance(retry_after, bool)
        and isinstance(retry_after, (int, float))
        and math.isfinite(retry_after)
        and retry_after > 0.0
    ):
        return float(retry_after)
    return float(fallback)


# 纯异步 httpx Telegram Bot 客户端：显式关闭重定向防令牌外泄、有界流式读防 OOM、原生 asyncio 取消与连接池回收
class TelegramClient:
    # 初始化 Bot 令牌、API 基地址、可选 HTTP/HTTPS 代理、默认超时及可选注入异步传输层
    def __init__(
        self,
        bot_token: str,
        *,
        api_base: str = DEFAULT_TELEGRAM_API_BASE,
        proxy_url: str = "",
        timeout: float = 15.0,
        transport: httpx.AsyncBaseTransport | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        clean_token = str(bot_token or "").strip()
        if not clean_token:
            raise ValueError("bot_token 不能为空。")
        self._bot_token = clean_token
        self.api_base = _validate_api_base(api_base)
        self.proxy_url = _validate_proxy_url(proxy_url)
        self.timeout = _require_positive_timeout(timeout, "timeout")
        self._extra_secrets = _extract_url_secrets(self.proxy_url, self.api_base)
        self._owns_client = http_client is None
        if http_client is not None:
            self._client = http_client
        else:
            # 显式 follow_redirects=False 杜绝 /bot<token>/ 随 3xx 跨源外泄；trust_env=False 防止隐式代理绕过直连声明
            self._client = httpx.AsyncClient(
                proxy=self.proxy_url or None,
                follow_redirects=False,
                trust_env=False,
                timeout=self._build_timeout(self.timeout),
                transport=transport,
            )
        self._closed = False

    # 按请求总时长构造 httpx 超时配置（连接与写入上限收紧，读取匹配长轮询/下载需求）
    @staticmethod
    def _build_timeout(read_timeout: float) -> httpx.Timeout:
        connect_sec = min(15.0, max(1.0, read_timeout))
        write_sec = max(15.0, read_timeout)
        return httpx.Timeout(
            connect=connect_sec,
            read=read_timeout,
            write=write_sec,
            pool=connect_sec,
        )

    # 统一脱敏 bot_token、URL 编码令牌及代理/反代内嵌密码
    def _redact(self, text: str) -> str:
        return redact_telegram_secrets(
            text,
            bot_token=self._bot_token,
            extra_secrets=self._extra_secrets,
        )

    # 幂等关闭底层 httpx.AsyncClient 并释放连接池
    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._owns_client:
            await self._client.aclose()

    # 支持 async with 自动管理底层 httpx 连接池生命周期
    async def __aenter__(self) -> TelegramClient:
        return self

    # 退出 async with 上下文时确定性释放连接池
    async def __aexit__(self, *exc: object) -> None:
        del exc
        await self.aclose()

    # 解析 Telegram 错误响应体中的 description 与合法有界 429 retry_after 参数
    @staticmethod
    def _parse_error_body(raw_body: bytes) -> tuple[str, float | None]:
        try:
            parsed = json.loads(raw_body.decode("utf-8", errors="replace"))
        except json.JSONDecodeError:
            return raw_body.decode("utf-8", errors="replace").strip()[:300], None
        if not isinstance(parsed, dict):
            return str(parsed)[:300], None
        desc = str(parsed.get("description") or "").strip()
        retry_after: float | None = None
        params = parsed.get("parameters")
        if isinstance(params, dict):
            raw_retry = params.get("retry_after")
            if (
                isinstance(raw_retry, (int, float))
                and not isinstance(raw_retry, bool)
                and math.isfinite(raw_retry)
                and raw_retry >= 0
            ):
                retry_after = min(float(raw_retry), MAX_TELEGRAM_RETRY_AFTER_SECONDS)
        return desc, retry_after

    # 有界流式读取错误响应体（最多 64 KiB）并转换为脱敏的 TelegramAPIError
    async def _response_error_to_api_error(
        self,
        response: httpx.Response,
        method: str,
    ) -> TelegramAPIError:
        buf = bytearray()
        try:
            async for chunk in response.aiter_bytes():
                if not chunk:
                    continue
                remaining = MAX_TELEGRAM_ERROR_BODY_BYTES - len(buf)
                if remaining > 0:
                    buf.extend(chunk[:remaining])
                if len(buf) >= MAX_TELEGRAM_ERROR_BODY_BYTES:
                    break
        except (httpx.HTTPError, OSError, ValueError):
            pass
        desc, retry_after = self._parse_error_body(bytes(buf))
        detail = self._redact(desc or response.reason_phrase or f"HTTP {response.status_code}")
        return TelegramAPIError(
            f"Telegram API {method} 返回 HTTP {response.status_code}：{detail}",
            method=method,
            status_code=response.status_code,
            retry_after=retry_after,
        )

    # 预检 Content-Length 数值（合法整数返回字节数，缺失或非法返回 -1）
    @staticmethod
    def _parse_content_length(response: httpx.Response) -> int:
        raw_cl = response.headers.get("Content-Length")
        if raw_cl is None:
            return -1
        try:
            return int(str(raw_cl).strip())
        except ValueError:
            return -1

    # 故障关闭拦截任意 3xx 重定向响应，防止 /bot<token>/ 与文件下载被诱导至跨源或内网地址
    def _redirect_error(self, response: httpx.Response, method: str) -> TelegramAPIError:
        loc = self._redact(str(response.headers.get("Location") or "").strip())
        suffix = f"（目标：{loc}）" if loc else ""
        return TelegramAPIError(
            f"Telegram API {method} 拒绝跟随重定向（HTTP {response.status_code}）{suffix}",
            method=method,
            status_code=response.status_code,
        )

    # 统一执行返回 Telegram Bot API JSON 的纯异步流式请求（共享 3xx 拦截、16 MiB 有界读与全链路脱敏）
    async def _execute_json_request(
        self,
        method: str,
        url: str,
        *,
        timeout: float,
        json_payload: dict[str, object] | None = None,
        form_data: dict[str, str] | None = None,
        files: dict[str, tuple[str, bytes, str]] | None = None,
    ) -> object:
        headers = {"Accept": "application/json"}
        content_bytes: bytes | None = None
        if json_payload is not None:
            content_bytes = json.dumps(json_payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json; charset=utf-8"
        stream_timeout = self._build_timeout(timeout)

        try:
            async with self._client.stream(
                "POST",
                url,
                content=content_bytes,
                data=None if content_bytes is not None else form_data,
                files=None if content_bytes is not None else files,
                headers=headers,
                timeout=stream_timeout,
                follow_redirects=False,
            ) as response:
                if 300 <= response.status_code < 400:
                    raise self._redirect_error(response, method)
                if response.status_code >= 400:
                    raise await self._response_error_to_api_error(response, method)
                declared_len = self._parse_content_length(response)
                if declared_len > MAX_TELEGRAM_JSON_RESPONSE_BYTES:
                    raise TelegramAPIError(
                        f"Telegram API {method} 响应体大小（{declared_len} 字节）超过上限"
                        f"（最大 {MAX_TELEGRAM_JSON_RESPONSE_BYTES} 字节）。",
                        method=method,
                    )
                buf = bytearray()
                async for chunk in response.aiter_bytes():
                    if not chunk:
                        continue
                    buf.extend(chunk)
                    if len(buf) > MAX_TELEGRAM_JSON_RESPONSE_BYTES:
                        raise TelegramAPIError(
                            f"Telegram API {method} 响应体大小超过上限"
                            f"（最大 {MAX_TELEGRAM_JSON_RESPONSE_BYTES} 字节）。",
                            method=method,
                        )
                raw = bytes(buf)
        except TelegramAPIError:
            raise
        except (httpx.HTTPError, TimeoutError, ssl.SSLError, OSError) as exc:
            detail = self._redact(str(exc))
            raise TelegramAPIError(
                f"Telegram API {method} 网络请求失败：{detail}",
                method=method,
            ) from None

        try:
            decoded = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            detail = self._redact(str(exc))
            raise TelegramAPIError(
                f"Telegram API {method} 响应不是合法 JSON：{detail}",
                method=method,
            ) from None
        if not isinstance(decoded, dict) or decoded.get("ok") is not True:
            desc = str(decoded.get("description") if isinstance(decoded, dict) else decoded)
            detail = self._redact(desc)
            raise TelegramAPIError(
                f"Telegram API {method} 调用失败：{detail}",
                method=method,
            )
        return decoded.get("result")

    # 异步向指定 Telegram Bot API 方法发起 JSON POST 请求并返回 result 字段（原生响应 CancelledError）
    async def call(
        self,
        method: str,
        payload: dict[str, object] | None = None,
        *,
        timeout: float | None = None,
    ) -> object:
        clean_method = str(method or "").strip().lstrip("/")
        if not clean_method:
            raise ValueError("Telegram API 方法名不能为空。")
        req_timeout = self.timeout if timeout is None else _require_positive_timeout(timeout, "timeout")
        url = f"{self.api_base}/bot{self._bot_token}/{clean_method}"
        return await self._execute_json_request(
            clean_method,
            url,
            timeout=req_timeout,
            json_payload=payload or {},
        )

    # 异步校验 Bot 凭据并返回机器人身份信息字典
    async def get_me(self) -> dict[str, object]:
        result = await self.call("getMe")
        if not isinstance(result, dict):
            raise TelegramAPIError("Telegram getMe 返回格式异常。", method="getMe")
        return result

    # 异步拉取新消息更新列表（支持长轮询 timeout、增量 offset 与原生协程取消）
    async def get_updates(
        self,
        *,
        offset: int | None = None,
        timeout: int = 30,
        limit: int = 50,
        allowed_updates: tuple[str, ...] = ("message",),
    ) -> list[dict[str, object]]:
        payload: dict[str, object] = {
            "timeout": max(0, int(timeout)),
            "limit": require_positive_int(limit, "limit"),
            "allowed_updates": list(allowed_updates),
        }
        if offset is not None and offset > 0:
            payload["offset"] = int(offset)
        read_timeout = max(self.timeout, float(max(0, int(timeout))) + 10.0)
        result = await self.call("getUpdates", payload, timeout=read_timeout)
        if not isinstance(result, list):
            raise TelegramAPIError("Telegram getUpdates 返回格式异常。", method="getUpdates")
        return [item for item in result if isinstance(item, dict)]

    # 异步发送文本消息，支持可选 parse_mode；超长内容自动按 <= 4096 字符顺序分段发送，返回已发送消息列表
    async def send_message(
        self,
        chat_id: str | int,
        text: str,
        *,
        parse_mode: str | None = None,
    ) -> list[dict[str, object]]:
        chunks = split_telegram_message(text)
        if not chunks:
            return []
        sent: list[dict[str, object]] = []
        clean_mode = str(parse_mode).strip() if parse_mode is not None else ""
        for chunk in chunks:
            payload: dict[str, object] = {"chat_id": str(chat_id), "text": chunk}
            if clean_mode:
                payload["parse_mode"] = clean_mode
            res = await self.call("sendMessage", payload)
            if isinstance(res, dict):
                sent.append(res)
        return sent

    # 异步发送 Markdown 富文本消息：按块安全渲染为 Telegram HTML 分段发送，仅 HTTP 400 时降级纯文本重发
    async def send_formatted_message(
        self,
        chat_id: str | int,
        text: str,
        *,
        footer_html: str = "",
        footer_plain: str = "",
    ) -> list[dict[str, object]]:
        chunks = render_telegram_html_chunks(
            text,
            max_len=TELEGRAM_MAX_MESSAGE_LEN,
            footer_html=footer_html,
            footer_plain=footer_plain,
        )
        if not chunks:
            return []
        sent: list[dict[str, object]] = []
        target_chat = str(chat_id)
        for html_chunk, plain_chunk in chunks:
            try:
                res = await self.call(
                    "sendMessage",
                    {
                        "chat_id": target_chat,
                        "text": html_chunk,
                        "parse_mode": "HTML",
                    },
                )
            except TelegramAPIError as exc:
                if exc.status_code != 400:
                    raise
                # 仅 HTTP 400（典型为 Telegram 拒绝 HTML 解析）退回 UTF-16 有界纯文本防吞消息，绝不回吐裸 HTML 标签
                fallback_raw = plain_chunk.strip() or strip_telegram_html_to_plain(html_chunk).strip()
                for fb_part in split_plain_utf16(fallback_raw, TELEGRAM_MAX_MESSAGE_LEN):
                    res = await self.call(
                        "sendMessage",
                        {
                            "chat_id": target_chat,
                            "text": fb_part,
                        },
                    )
                    if isinstance(res, dict):
                        sent.append(res)
                continue
            if isinstance(res, dict):
                sent.append(res)
        return sent

    # 异步发送聊天状态提示（如 typing），向用户反馈机器人正在思考或执行工具
    async def send_chat_action(
        self,
        chat_id: str | int,
        action: str = "typing",
        *,
        timeout: float | None = None,
    ) -> bool:
        res = await self.call(
            "sendChatAction",
            {"chat_id": str(chat_id), "action": action},
            timeout=timeout,
        )
        return bool(res)

    # 异步调用 getFile 获取 Telegram 远端文件下载路径与元信息
    async def get_file(self, file_id: str) -> dict[str, object]:
        clean_id = str(file_id or "").strip()
        if not clean_id:
            raise ValueError("file_id 不能为空。")
        result = await self.call("getFile", {"file_id": clean_id})
        if not isinstance(result, dict) or not str(result.get("file_path") or "").strip():
            raise TelegramAPIError("Telegram getFile 返回缺少有效 file_path。", method="getFile")
        return result

    # 异步流式有界下载 Telegram 远端文件（显式拒绝 3xx 重定向、Content-Length 预检与分块早停防 OOM，全错误脱敏）
    async def download_file(
        self,
        file_path: str,
        *,
        max_bytes: int = MAX_ATTACHMENT_BYTES,
        timeout: float | None = None,
    ) -> bytes:
        limit = require_positive_int(max_bytes, "max_bytes")
        encoded_path = _validate_remote_file_path(file_path)
        req_timeout = self.timeout if timeout is None else _require_positive_timeout(timeout, "timeout")
        url = f"{self.api_base}/file/bot{self._bot_token}/{encoded_path}"
        try:
            async with self._client.stream(
                "GET",
                url,
                timeout=self._build_timeout(req_timeout),
                follow_redirects=False,
            ) as response:
                if 300 <= response.status_code < 400:
                    raise self._redirect_error(response, "downloadFile")
                if response.status_code >= 400:
                    raise await self._response_error_to_api_error(response, "downloadFile")
                declared_len = self._parse_content_length(response)
                if declared_len > limit:
                    raise _DownloadLimitError(
                        f"Telegram 文件大小（{declared_len} 字节）超过上限（最大 {limit} 字节）。"
                    )
                buf = bytearray()
                async for chunk in response.aiter_bytes():
                    if not chunk:
                        continue
                    buf.extend(chunk)
                    if len(buf) > limit:
                        raise _DownloadLimitError(
                            f"Telegram 文件下载大小超过上限（最大 {limit} 字节）。"
                        )
                return bytes(buf)
        except (_DownloadLimitError, TelegramAPIError):
            raise
        except ValueError as exc:
            raise ValueError(self._redact(str(exc))) from None
        except (httpx.HTTPError, TimeoutError, ssl.SSLError, OSError) as exc:
            detail = self._redact(str(exc))
            raise TelegramAPIError(
                f"Telegram 文件下载网络请求失败：{detail}",
                method="downloadFile",
            ) from None

    # 共享原生 httpx multipart 媒体上传底层实现（供 send_document 与 send_photo 复用，支持路径或已打开流零 TOCTOU 发送）
    async def _send_media(
        self,
        method: str,
        file_field: str,
        chat_id: str | int,
        file_path: Path | str | BinaryIO,
        *,
        caption: str = "",
        filename: str | None = None,
        max_bytes: int = MAX_ATTACHMENT_BYTES,
        timeout: float | None = None,
    ) -> dict[str, object]:
        req_timeout = max(self.timeout, 30.0) if timeout is None else _require_positive_timeout(timeout, "timeout")
        disk_name, raw_bytes = _read_upload_source(file_path, max_bytes=max_bytes)
        display_name = sanitize_attachment_filename(filename or disk_name)
        media_type = detect_media_type(display_name, raw_bytes[:16])
        fields: dict[str, str] = {"chat_id": str(chat_id)}
        clean_caption = str(caption or "").strip()[:TELEGRAM_MAX_CAPTION_LEN]
        if clean_caption:
            fields["caption"] = clean_caption

        url = f"{self.api_base}/bot{self._bot_token}/{method}"
        result = await self._execute_json_request(
            method,
            url,
            timeout=req_timeout,
            form_data=fields,
            files={file_field: (display_name, raw_bytes, media_type)},
        )
        if not isinstance(result, dict):
            raise TelegramAPIError(f"Telegram {method} 返回格式异常。", method=method)
        return result

    # 通过原生 httpx multipart/form-data 向指定 chat_id 发送本地文档或已打开流（最大 20 MiB，异常全链路脱敏）
    async def send_document(
        self,
        chat_id: str | int,
        file_path: Path | str | BinaryIO,
        *,
        caption: str = "",
        filename: str | None = None,
        timeout: float | None = None,
    ) -> dict[str, object]:
        return await self._send_media(
            "sendDocument",
            "document",
            chat_id,
            file_path,
            caption=caption,
            filename=filename,
            max_bytes=MAX_ATTACHMENT_BYTES,
            timeout=timeout,
        )

    # 通过原生 httpx multipart/form-data 向指定 chat_id 发送本地图片或已打开流（最大 10 MiB，异常全链路脱敏）
    async def send_photo(
        self,
        chat_id: str | int,
        file_path: Path | str | BinaryIO,
        *,
        caption: str = "",
        filename: str | None = None,
        timeout: float | None = None,
    ) -> dict[str, object]:
        return await self._send_media(
            "sendPhoto",
            "photo",
            chat_id,
            file_path,
            caption=caption,
            filename=filename,
            max_bytes=TELEGRAM_MAX_PHOTO_BYTES,
            timeout=timeout,
        )
