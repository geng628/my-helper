"""零第三方依赖纯标准库 Telegram Bot API 客户端：支持直连、HTTP/HTTPS 代理、反代、可中断长轮询、全链路脱敏与 4096 字符智能分段。"""
from __future__ import annotations

import http.client
import json
import math
import re
import urllib.error
import urllib.request
from urllib.parse import quote, urlparse

from personal_assistant.ai import AbortSignal, StreamAbortedError
from personal_assistant.ai.providers.http import open_http_request, raise_if_aborted, redact_error_tokens
from personal_assistant.shared.primitives import require_non_negative_float, require_positive_int

DEFAULT_TELEGRAM_API_BASE = "https://api.telegram.org"
TELEGRAM_MAX_MESSAGE_LEN = 4096
MAX_TELEGRAM_ERROR_BODY_BYTES = 65536
MAX_TELEGRAM_RETRY_AFTER_SECONDS = 300.0
_BOT_PATH_TOKEN_RE = re.compile(r"(/bot)[^\s/?#]+")
_TELEGRAM_TOKEN_RE = re.compile(r"\b\d{5,}(?::|%3[aA])[A-Za-z0-9_-]{12,}\b")

__all__ = [
    "DEFAULT_TELEGRAM_API_BASE",
    "TELEGRAM_MAX_MESSAGE_LEN",
    "TelegramAPIError",
    "TelegramClient",
    "redact_telegram_token",
    "split_telegram_message",
]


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
        try:
            with open_http_request(
                request,
                timeout=req_timeout,
                abort_signal=abort_signal,
                proxies=self._proxies,
            ) as response:
                raw = response.read()
                raise_if_aborted(abort_signal)
        except StreamAbortedError:
            raise
        except urllib.error.HTTPError as exc:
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
            detail = redact_telegram_token(desc or str(exc.reason), self._bot_token)
            raise TelegramAPIError(
                f"Telegram API {clean_method} 返回 HTTP {exc.code}：{detail}",
                method=clean_method,
                status_code=exc.code,
                retry_after=retry_after,
            ) from None
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
            if abort_signal is not None and abort_signal.aborted:
                raise StreamAbortedError(abort_signal.reason or "请求已取消") from None
            detail = redact_telegram_token(str(exc), self._bot_token)
            raise TelegramAPIError(
                f"Telegram API {clean_method} 网络请求失败：{detail}",
                method=clean_method,
            ) from None

        try:
            decoded = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            detail = redact_telegram_token(str(exc), self._bot_token)
            raise TelegramAPIError(
                f"Telegram API {clean_method} 响应不是合法 JSON：{detail}",
                method=clean_method,
            ) from None
        if not isinstance(decoded, dict) or decoded.get("ok") is not True:
            desc = str(decoded.get("description") if isinstance(decoded, dict) else decoded)
            detail = redact_telegram_token(desc, self._bot_token)
            raise TelegramAPIError(
                f"Telegram API {clean_method} 调用失败：{detail}",
                method=clean_method,
            )
        return decoded.get("result")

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
