"""零第三方依赖纯标准库 Telegram Bot API 客户端：支持直连、HTTP/HTTPS 代理、反代、可中断长轮询、全链路脱敏与 4096 字符智能分段。"""
from __future__ import annotations

import http.client
import json
import math
import re
import secrets
import urllib.error
import urllib.request
from pathlib import Path
from typing import BinaryIO
from urllib.parse import quote, unquote, urlparse

from personal_assistant.ai import AbortSignal, StreamAbortedError
from personal_assistant.ai.providers.http import open_http_request, raise_if_aborted, redact_error_tokens
from personal_assistant.assistant.attachments import (
    MAX_ATTACHMENT_BYTES,
    detect_media_type,
    open_safe_regular_file,
    sanitize_attachment_filename,
)
from personal_assistant.shared.primitives import (
    require_non_negative_float,
    require_positive_int,
)

DEFAULT_TELEGRAM_API_BASE = "https://api.telegram.org"
TELEGRAM_MAX_MESSAGE_LEN = 4096
TELEGRAM_MAX_CAPTION_LEN = 1024
TELEGRAM_MAX_PHOTO_BYTES = 10 * 1024 * 1024
MAX_TELEGRAM_JSON_RESPONSE_BYTES = 16 * 1024 * 1024
MAX_TELEGRAM_ERROR_BODY_BYTES = 65536
MAX_TELEGRAM_RETRY_AFTER_SECONDS = 300.0
_DOWNLOAD_CHUNK_BYTES = 64 * 1024
_BOT_PATH_TOKEN_RE = re.compile(r"(/bot)[^\s/?#]+")
_TELEGRAM_TOKEN_RE = re.compile(r"\b\d{5,}(?::|%3[aA])[A-Za-z0-9_-]{12,}\b")

__all__ = [
    "DEFAULT_TELEGRAM_API_BASE",
    "TELEGRAM_MAX_CAPTION_LEN",
    "TELEGRAM_MAX_MESSAGE_LEN",
    "TELEGRAM_MAX_PHOTO_BYTES",
    "TelegramAPIError",
    "TelegramClient",
    "encode_multipart_form",
    "is_transient_telegram_error",
    "redact_telegram_secrets",
    "redact_telegram_token",
    "resolve_telegram_retry_delay",
    "split_telegram_message",
]


# 从代理/反代 URL 中提取原始与 URL 解码双形态密码列表（容错畸形 URL，绝不抛错）
def _extract_url_secrets(*urls: str) -> tuple[str, ...]:
    secrets_list: list[str] = []
    for url_val in urls:
        clean = str(url_val or "").strip()
        if not clean:
            continue
        try:
            parsed_url = urlparse(clean)
            raw_pw = parsed_url.password
        except ValueError:
            continue
        if raw_pw:
            for candidate in (raw_pw, unquote(raw_pw)):
                if candidate and candidate not in secrets_list:
                    secrets_list.append(candidate)
    return tuple(secrets_list)


# 脱敏错误与日志中的 bot_token（含 URL 编码、/bot<token> 与通用令牌形态）、代理/URL 账密及模型 API 密钥
def redact_telegram_token(text: str, bot_token: str = "") -> str:
    masked = redact_error_tokens(text)
    masked = _BOT_PATH_TOKEN_RE.sub(r"\1***", masked)
    masked = _TELEGRAM_TOKEN_RE.sub("***", masked)
    if bot_token:
        masked = masked.replace(bot_token, "***")
        encoded = quote(bot_token, safe="")
        if encoded and encoded != bot_token:
            masked = masked.replace(encoded, "***")
    return masked


# 单源全链路脱敏 bot_token 与代理/反代 URL 内嵌原始及解码双形态凭据
def redact_telegram_secrets(
    text: str,
    *,
    bot_token: str = "",
    proxy_url: str = "",
    api_base: str = "",
    extra_secrets: tuple[str, ...] = (),
) -> str:
    masked = redact_telegram_token(text, bot_token)
    all_secrets = extra_secrets or _extract_url_secrets(proxy_url, api_base)
    for secret in all_secrets:
        masked = masked.replace(secret, "***")
        enc = quote(secret, safe="")
        if enc and enc != secret:
            masked = masked.replace(enc, "***")
    return masked


# 校验 Telegram Bot API 基地址协议并规范化去除尾部斜杠（报错前脱敏内嵌凭据）
def _validate_api_base(api_base: str) -> str:
    clean = str(api_base or "").strip().rstrip("/")
    parsed = urlparse(clean)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        safe_val = redact_telegram_token(str(api_base or ""))
        raise ValueError(f"非法的 api_base 地址（必须为 http/https URL）：{safe_val!r}")
    return clean


# 校验可选代理地址：空串表示直连，非空仅允许 http/https 代理（明确拦截标准库不支持的 SOCKS 并脱敏账密）
def _validate_proxy_url(proxy_url: str) -> str:
    clean = str(proxy_url or "").strip()
    if not clean:
        return ""
    parsed = urlparse(clean)
    scheme = parsed.scheme.lower()
    safe_val = redact_telegram_token(clean)
    if scheme.startswith("socks"):
        raise ValueError(
            f"Python 标准库不原生支持 SOCKS 代理（{safe_val!r}）；"
            "请在代理软件中开启 HTTP 混合端口（如 http://127.0.0.1:7890）并配置 TELEGRAM_PROXY。"
        )
    if scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"非法的代理地址（仅支持 http:// 或 https://）：{safe_val!r}")
    return clean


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


# 用纯标准库拼装防碰撞边界与 UTF-8 文件名安全的 multipart/form-data 请求体
def encode_multipart_form(
    fields: dict[str, str],
    *,
    file_field: str,
    filename: str,
    file_bytes: bytes,
    media_type: str = "application/octet-stream",
) -> tuple[bytes, str]:
    clean_file_field = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(file_field or "").strip()) or "file"
    safe_name = sanitize_attachment_filename(filename)
    encoded_name = quote(safe_name, safe="")
    clean_mime = str(media_type or "application/octet-stream").split(";", 1)[0].strip() or "application/octet-stream"
    clean_mime = re.sub(r"[\r\n]", "", clean_mime)

    encoded_fields = [
        (re.sub(r"[\r\n\"\\]", "", str(key)), str(val).encode("utf-8"))
        for key, val in fields.items()
    ]
    collision_haystacks = [file_bytes, *(val_bytes for _, val_bytes in encoded_fields)]
    boundary = f"----MyHelperBoundary{secrets.token_hex(16)}"
    while any(boundary.encode("ascii") in hay for hay in collision_haystacks):
        boundary = f"----MyHelperBoundary{secrets.token_hex(16)}"

    chunks: list[bytes] = []
    for clean_key, val_bytes in encoded_fields:
        chunks.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{clean_key}"\r\n\r\n'.encode("utf-8")
        )
        chunks.append(val_bytes)
        chunks.append(b"\r\n")
    chunks.append(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{clean_file_field}"; '
            f'filename="{safe_name}"; filename*=UTF-8\'\'{encoded_name}\r\n'
            f"Content-Type: {clean_mime}\r\n\r\n"
        ).encode("utf-8")
    )
    chunks.append(file_bytes)
    chunks.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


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


# 区分瞬态网络/限流/服务端异常（可自动重连）与永久鉴权/配置错误（401/403/404 等，须立即停试）
def is_transient_telegram_error(exc: TelegramAPIError) -> bool:
    code = exc.status_code
    return code is None or code in {408, 429} or code >= 500


# 计算 Telegram 瞬态错误重试等待秒数：仅当服务端提供正数 retry_after 时遵从，0 或缺失回退指数退避防止 0ms 热旋
def resolve_telegram_retry_delay(retry_after: float | None, fallback: float) -> float:
    if retry_after is not None and retry_after > 0.0:
        return float(retry_after)
    return float(fallback)


# 纯标准库可中断 Telegram Bot HTTP 客户端（直连或显式 HTTP/HTTPS 代理，支持 AbortSignal 毫秒级关停阻塞轮询）
class TelegramClient:
    # 初始化 Bot 令牌、API 基地址、可选 HTTP 代理与默认请求超时
    def __init__(
        self,
        bot_token: str,
        *,
        api_base: str = DEFAULT_TELEGRAM_API_BASE,
        proxy_url: str = "",
        timeout: float = 15.0,
    ) -> None:
        clean_token = str(bot_token or "").strip()
        if not clean_token:
            raise ValueError("bot_token 不能为空。")
        self._bot_token = clean_token
        self.api_base = _validate_api_base(api_base)
        self.proxy_url = _validate_proxy_url(proxy_url)
        self.timeout = _require_positive_timeout(timeout, "timeout")
        self._proxies: dict[str, str] = (
            {"http": self.proxy_url, "https": self.proxy_url} if self.proxy_url else {}
        )
        self._extra_secrets = _extract_url_secrets(self.proxy_url, self.api_base)

    # 统一脱敏 bot_token、URL 编码令牌及代理/反代内嵌密码
    def _redact(self, text: str) -> str:
        return redact_telegram_secrets(
            text,
            bot_token=self._bot_token,
            extra_secrets=self._extra_secrets,
        )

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

    # 读取并关闭 HTTPError 响应体，转换为已脱敏的 TelegramAPIError
    def _http_error_to_api_error(self, exc: urllib.error.HTTPError, method: str) -> TelegramAPIError:
        raw_err = b""
        try:
            if hasattr(exc, "read"):
                raw_err = exc.read(MAX_TELEGRAM_ERROR_BODY_BYTES)
        except (OSError, http.client.HTTPException):
            raw_err = b""
        finally:
            try:
                exc.close()
            except (OSError, ValueError, AttributeError):
                pass
        desc, retry_after = self._parse_error_body(raw_err)
        detail = self._redact(desc or str(exc.reason))
        return TelegramAPIError(
            f"Telegram API {method} 返回 HTTP {exc.code}：{detail}",
            method=method,
            status_code=exc.code,
            retry_after=retry_after,
        )

    # 统一执行返回 Telegram Bot API JSON 响应的可中断 HTTP 请求（JSON 与 Multipart 共享单源错误处理与脱敏）
    def _execute_json_request(
        self,
        method: str,
        request: urllib.request.Request,
        *,
        timeout: float,
        abort_signal: AbortSignal | None = None,
    ) -> object:
        try:
            with open_http_request(
                request,
                timeout=timeout,
                abort_signal=abort_signal,
                proxies=self._proxies,
                allow_cross_origin_redirects=False,
            ) as response:
                raw_cl = response.headers.get("Content-Length") if hasattr(response, "headers") else None
                if raw_cl is not None:
                    try:
                        declared_len = int(str(raw_cl).strip())
                    except ValueError:
                        declared_len = -1
                    if declared_len > MAX_TELEGRAM_JSON_RESPONSE_BYTES:
                        raise TelegramAPIError(
                            f"Telegram API {method} 响应体大小（{declared_len} 字节）超过上限（最大 {MAX_TELEGRAM_JSON_RESPONSE_BYTES} 字节）。",
                            method=method,
                        )
                buf = bytearray()
                while True:
                    raise_if_aborted(abort_signal)
                    take = min(_DOWNLOAD_CHUNK_BYTES, MAX_TELEGRAM_JSON_RESPONSE_BYTES - len(buf) + 1)
                    chunk = response.read(take)
                    if not chunk:
                        break
                    buf.extend(chunk)
                    if len(buf) > MAX_TELEGRAM_JSON_RESPONSE_BYTES:
                        raise TelegramAPIError(
                            f"Telegram API {method} 响应体大小超过上限（最大 {MAX_TELEGRAM_JSON_RESPONSE_BYTES} 字节）。",
                            method=method,
                        )
                raise_if_aborted(abort_signal)
                raw = bytes(buf)
        except StreamAbortedError:
            raise
        except urllib.error.HTTPError as exc:
            raise self._http_error_to_api_error(exc, method) from None
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
            if abort_signal is not None and abort_signal.aborted:
                raise StreamAbortedError(abort_signal.reason or "请求已取消") from None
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

    # 向指定 Telegram Bot API 方法发起可中断 JSON POST 请求并返回 result 字段（异常统一脱敏）
    def call(
        self,
        method: str,
        payload: dict[str, object] | None = None,
        *,
        timeout: float | None = None,
        abort_signal: AbortSignal | None = None,
    ) -> object:
        clean_method = str(method or "").strip().lstrip("/")
        if not clean_method:
            raise ValueError("Telegram API 方法名不能为空。")
        req_timeout = self.timeout if timeout is None else _require_positive_timeout(timeout, "timeout")
        url = f"{self.api_base}/bot{self._bot_token}/{clean_method}"
        body = json.dumps(payload or {}, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json; charset=utf-8",
                "Accept": "application/json",
            },
            method="POST",
        )
        return self._execute_json_request(
            clean_method,
            request,
            timeout=req_timeout,
            abort_signal=abort_signal,
        )

    # 校验 Bot 凭据并返回机器人身份信息字典
    def get_me(self, *, abort_signal: AbortSignal | None = None) -> dict[str, object]:
        result = self.call("getMe", abort_signal=abort_signal)
        if not isinstance(result, dict):
            raise TelegramAPIError("Telegram getMe 返回格式异常。", method="getMe")
        return result

    # 拉取新消息更新列表（支持长轮询 timeout、增量 offset 与 AbortSignal 毫秒级打断）
    def get_updates(
        self,
        *,
        offset: int | None = None,
        timeout: int = 30,
        limit: int = 50,
        allowed_updates: tuple[str, ...] = ("message",),
        abort_signal: AbortSignal | None = None,
    ) -> list[dict[str, object]]:
        payload: dict[str, object] = {
            "timeout": max(0, int(timeout)),
            "limit": require_positive_int(limit, "limit"),
            "allowed_updates": list(allowed_updates),
        }
        if offset is not None and offset > 0:
            payload["offset"] = int(offset)
        read_timeout = max(self.timeout, float(max(0, int(timeout))) + 10.0)
        result = self.call(
            "getUpdates",
            payload,
            timeout=read_timeout,
            abort_signal=abort_signal,
        )
        if not isinstance(result, list):
            raise TelegramAPIError("Telegram getUpdates 返回格式异常。", method="getUpdates")
        return [item for item in result if isinstance(item, dict)]

    # 发送文本消息，超长内容自动按 <= 4096 字符顺序分段发送，返回已发送消息列表
    def send_message(
        self,
        chat_id: str | int,
        text: str,
        *,
        abort_signal: AbortSignal | None = None,
    ) -> list[dict[str, object]]:
        chunks = split_telegram_message(text)
        if not chunks:
            return []
        sent: list[dict[str, object]] = []
        for chunk in chunks:
            res = self.call(
                "sendMessage",
                {"chat_id": str(chat_id), "text": chunk},
                abort_signal=abort_signal,
            )
            if isinstance(res, dict):
                sent.append(res)
        return sent

    # 发送聊天状态提示（如 typing），向用户反馈机器人正在思考或执行工具
    def send_chat_action(
        self,
        chat_id: str | int,
        action: str = "typing",
        *,
        abort_signal: AbortSignal | None = None,
    ) -> bool:
        res = self.call(
            "sendChatAction",
            {"chat_id": str(chat_id), "action": action},
            abort_signal=abort_signal,
        )
        return bool(res)

    # 调用 getFile 获取 Telegram 远端文件下载路径与元信息
    def get_file(
        self,
        file_id: str,
        *,
        abort_signal: AbortSignal | None = None,
    ) -> dict[str, object]:
        clean_id = str(file_id or "").strip()
        if not clean_id:
            raise ValueError("file_id 不能为空。")
        result = self.call("getFile", {"file_id": clean_id}, abort_signal=abort_signal)
        if not isinstance(result, dict) or not str(result.get("file_path") or "").strip():
            raise TelegramAPIError("Telegram getFile 返回缺少有效 file_path。", method="getFile")
        return result

    # 流式有界下载 Telegram 远端文件（支持代理、Content-Length 预检与 max_bytes+1 截停防 OOM，全错误脱敏）
    def download_file(
        self,
        file_path: str,
        *,
        max_bytes: int = MAX_ATTACHMENT_BYTES,
        timeout: float | None = None,
        abort_signal: AbortSignal | None = None,
    ) -> bytes:
        limit = require_positive_int(max_bytes, "max_bytes")
        encoded_path = _validate_remote_file_path(file_path)
        req_timeout = self.timeout if timeout is None else _require_positive_timeout(timeout, "timeout")
        url = f"{self.api_base}/file/bot{self._bot_token}/{encoded_path}"
        request = urllib.request.Request(url, method="GET")
        try:
            with open_http_request(
                request,
                timeout=req_timeout,
                abort_signal=abort_signal,
                proxies=self._proxies,
                allow_cross_origin_redirects=False,
            ) as response:
                raw_cl = response.headers.get("Content-Length") if hasattr(response, "headers") else None
                if raw_cl is not None:
                    try:
                        declared_len = int(str(raw_cl).strip())
                    except ValueError:
                        declared_len = -1
                    if declared_len > limit:
                        raise _DownloadLimitError(
                            f"Telegram 文件大小（{declared_len} 字节）超过上限（最大 {limit} 字节）。"
                        )
                buf = bytearray()
                while True:
                    raise_if_aborted(abort_signal)
                    read_size = min(_DOWNLOAD_CHUNK_BYTES, limit - len(buf) + 1)
                    chunk = response.read(read_size)
                    if not chunk:
                        break
                    buf.extend(chunk)
                    if len(buf) > limit:
                        raise _DownloadLimitError(f"Telegram 文件下载大小超过上限（最大 {limit} 字节）。")
                raise_if_aborted(abort_signal)
                return bytes(buf)
        except (StreamAbortedError, _DownloadLimitError):
            raise
        except ValueError as exc:
            raise ValueError(self._redact(str(exc))) from None
        except urllib.error.HTTPError as exc:
            raise self._http_error_to_api_error(exc, "downloadFile") from None
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
            if abort_signal is not None and abort_signal.aborted:
                raise StreamAbortedError(abort_signal.reason or "请求已取消") from None
            detail = self._redact(str(exc))
            raise TelegramAPIError(
                f"Telegram 文件下载网络请求失败：{detail}",
                method="downloadFile",
            ) from None

    # 共享 multipart 媒体上传底层实现（供 send_document 与 send_photo 复用，支持路径或已打开流零 TOCTOU 发送）
    def _send_media(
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
        abort_signal: AbortSignal | None = None,
    ) -> dict[str, object]:
        req_timeout = max(self.timeout, 30.0) if timeout is None else _require_positive_timeout(timeout, "timeout")
        disk_name, raw_bytes = _read_upload_source(file_path, max_bytes=max_bytes)
        display_name = sanitize_attachment_filename(filename or disk_name)
        media_type = detect_media_type(display_name, raw_bytes[:16])
        fields: dict[str, str] = {"chat_id": str(chat_id)}
        clean_caption = str(caption or "").strip()[:TELEGRAM_MAX_CAPTION_LEN]
        if clean_caption:
            fields["caption"] = clean_caption

        body, content_type = encode_multipart_form(
            fields,
            file_field=file_field,
            filename=display_name,
            file_bytes=raw_bytes,
            media_type=media_type,
        )
        url = f"{self.api_base}/bot{self._bot_token}/{method}"
        request = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": content_type,
                "Accept": "application/json",
            },
            method="POST",
        )
        result = self._execute_json_request(
            method,
            request,
            timeout=req_timeout,
            abort_signal=abort_signal,
        )
        if not isinstance(result, dict):
            raise TelegramAPIError(f"Telegram {method} 返回格式异常。", method=method)
        return result

    # 通过 multipart/form-data 向指定 chat_id 发送本地文档或已打开流（最大 20 MiB，异常全链路脱敏）
    def send_document(
        self,
        chat_id: str | int,
        file_path: Path | str | BinaryIO,
        *,
        caption: str = "",
        filename: str | None = None,
        timeout: float | None = None,
        abort_signal: AbortSignal | None = None,
    ) -> dict[str, object]:
        return self._send_media(
            "sendDocument",
            "document",
            chat_id,
            file_path,
            caption=caption,
            filename=filename,
            max_bytes=MAX_ATTACHMENT_BYTES,
            timeout=timeout,
            abort_signal=abort_signal,
        )

    # 通过 multipart/form-data 向指定 chat_id 发送本地图片或已打开流（最大 10 MiB，异常全链路脱敏）
    def send_photo(
        self,
        chat_id: str | int,
        file_path: Path | str | BinaryIO,
        *,
        caption: str = "",
        filename: str | None = None,
        timeout: float | None = None,
        abort_signal: AbortSignal | None = None,
    ) -> dict[str, object]:
        return self._send_media(
            "sendPhoto",
            "photo",
            chat_id,
            file_path,
            caption=caption,
            filename=filename,
            max_bytes=TELEGRAM_MAX_PHOTO_BYTES,
            timeout=timeout,
            abort_signal=abort_signal,
        )
