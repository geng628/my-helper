"""Web 跨通道隐私闸门与多源凭据脱敏：统一掩码非本地会话 ID、净化状态/任务/用量轨迹并递归脱敏密钥。"""
from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping

from personal_assistant.assistant.channels.telegram_config import (
    redact_telegram_secrets,
    redact_telegram_token,
)
from personal_assistant.assistant.channels.web_security import WebSecurityBoundary
from personal_assistant.assistant.events import mask_opaque_chat_id
from personal_assistant.assistant.runtime import AssistantRuntime

_EXTERNAL_JOB_PAYLOAD_MASK = "[外部通道定时任务，内容已隐藏]"
_EXTERNAL_JOB_ERROR_MASK = "[外部通道执行错误，详情已隐藏]"
_STATUS_SINGLE_CHAT_KEYS: frozenset[str] = frozenset({"chat_id", "session_key", "session_id"})
_STATUS_SINGLE_CHAT_SUFFIXES: tuple[str, ...] = ("_chat_id", "_session_key", "_session_id")
_STATUS_LIST_CHAT_KEYS: frozenset[str] = frozenset(
    {"running_sessions", "chat_ids", "session_keys", "session_ids"}
)
_STATUS_LIST_CHAT_SUFFIXES: tuple[str, ...] = ("_chat_ids", "_session_keys", "_session_ids")

__all__ = [
    "WebPrivacySanitizer",
    "_build_web_opaque_prefix_re",
    "_extract_secret_for_redact",
    "_is_status_chat_key",
    "_is_status_chat_list_key",
    "_redact_error_with_tokens",
    "_redact_value_with_tokens",
]


# 按动态收集的不透明通道前缀构造最长优先正则，用于在任意文本中擦除嵌入的外部会话 ID
def _build_web_opaque_prefix_re(prefixes: tuple[str, ...]) -> re.Pattern[str] | None:
    clean = sorted({p for p in prefixes if p}, key=len, reverse=True)
    if not clean:
        return None
    joined = "|".join(re.escape(p) for p in clean)
    return re.compile(r"(?<![A-Za-z0-9])(" + joined + r""")[^\s"'`,;)\]}<>]+""")


# 判断规范化后的状态键名是否承载单个会话标识
def _is_status_chat_key(key: str) -> bool:
    norm = key.strip().lower().replace("-", "_")
    return norm in _STATUS_SINGLE_CHAT_KEYS or norm.endswith(_STATUS_SINGLE_CHAT_SUFFIXES)


# 判断规范化后的状态键名是否承载会话标识集合
def _is_status_chat_list_key(key: str) -> bool:
    norm = key.strip().lower().replace("-", "_")
    return norm in _STATUS_LIST_CHAT_KEYS or norm.endswith(_STATUS_LIST_CHAT_SUFFIXES)


# 从请求体中安全提取待脱敏字符串（忽略非字符串、过短串与 ollama 占位符，防误替常规提示文案）
def _extract_secret_for_redact(body: dict[str, object], key: str) -> str:
    raw_val = body.get(key)
    if not isinstance(raw_val, str):
        return ""
    clean = raw_val.strip()
    if len(clean) < 4 or clean.lower() == "ollama":
        return ""
    return clean


# 过滤并脱敏错误文本中的多个候选 Telegram 令牌、代理/接口凭据与总线活跃密钥
def _redact_error_with_tokens(
    message: str,
    *tokens: str,
    proxy_url: str = "",
    saved_proxy_url: str = "",
    api_base: str = "",
    saved_api_base: str = "",
    extra_redactor: Callable[[str], str] | None = None,
) -> str:
    safe = redact_telegram_secrets(message, proxy_url=proxy_url, api_base=api_base)
    if saved_proxy_url or saved_api_base:
        safe = redact_telegram_secrets(safe, proxy_url=saved_proxy_url, api_base=saved_api_base)
    for tok in tokens:
        clean = tok.strip()
        if clean:
            safe = redact_telegram_token(safe, clean)
    if extra_redactor is not None:
        safe = extra_redactor(safe)
    return safe


# 递归脱敏任意 JSON 返回值中的字符串（叠加候选 Telegram 令牌、代理/接口凭据与总线 SecretRedactor）
def _redact_value_with_tokens(
    value: object,
    *tokens: str,
    proxy_url: str = "",
    saved_proxy_url: str = "",
    api_base: str = "",
    saved_api_base: str = "",
    extra_redactor: Callable[[str], str] | None = None,
) -> object:
    if isinstance(value, str):
        return _redact_error_with_tokens(
            value,
            *tokens,
            proxy_url=proxy_url,
            saved_proxy_url=saved_proxy_url,
            api_base=api_base,
            saved_api_base=saved_api_base,
            extra_redactor=extra_redactor,
        )
    if isinstance(value, Mapping):
        return {
            str(k): _redact_value_with_tokens(
                v,
                *tokens,
                proxy_url=proxy_url,
                saved_proxy_url=saved_proxy_url,
                api_base=api_base,
                saved_api_base=saved_api_base,
                extra_redactor=extra_redactor,
            )
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [
            _redact_value_with_tokens(
                item,
                *tokens,
                proxy_url=proxy_url,
                saved_proxy_url=saved_proxy_url,
                api_base=api_base,
                saved_api_base=saved_api_base,
                extra_redactor=extra_redactor,
            )
            for item in value
        ]
    return value


# 网页端跨通道隐私净化器：统一按本通道归属与动态不透明通道前缀净化状态、任务与用量轨迹
class WebPrivacySanitizer:
    # 绑定运行时总线脱敏器、通道注册表与安全边界归属判定器
    def __init__(self, runtime: AssistantRuntime, boundary: WebSecurityBoundary) -> None:
        self._runtime = runtime
        self._boundary = boundary

    # 判断会话标识是否归属本地网页命名空间且不命中任何已注册不透明外部通道前缀（故障关闭）
    def is_local_chat_id(self, chat_id: str, opaque_prefixes: tuple[str, ...]) -> bool:
        return self._boundary.owns(chat_id) and not any(
            prefix and chat_id.startswith(prefix) for prefix in opaque_prefixes
        )

    # 按网页跨通道隐私边界净化单个会话标识：本地会话做凭据脱敏后保留，外部与未注册非本地会话一律前缀掩码
    def mask_chat_id(self, chat_id: str, opaque_prefixes: tuple[str, ...]) -> str:
        raw = str(chat_id or "")
        if not raw:
            return ""
        if self.is_local_chat_id(raw, opaque_prefixes):
            return self._runtime.bus.redactor.redact_text(raw)
        return mask_opaque_chat_id(raw, opaque_prefixes)

    # 对任意展示文本同步执行嵌入式不透明会话前缀擦除与中心凭据脱敏
    def scrub_text(
        self,
        text: str,
        *,
        prefix_re: re.Pattern[str] | None,
    ) -> str:
        if not text:
            return text
        scrubbed = prefix_re.sub(r"\1***", text) if prefix_re is not None else text
        return self._runtime.bus.redactor.redact_text(scrubbed)

    # 递归净化 /api/status 状态快照：掩码全量外部会话/运行中会话标识并擦除内嵌不透明前缀与密钥
    def sanitize_status_payload(self, raw_status: Mapping[str, object]) -> dict[str, object]:
        opaque_prefixes = self._runtime.channels.opaque_chat_prefixes()
        prefix_re = _build_web_opaque_prefix_re(opaque_prefixes)

        # 递归遍历状态树并对会话键、会话列表键、键名与普通文本执行隐私净化
        def _walk(value: object, ancestors: set[int]) -> object:
            if value is None or isinstance(value, (bool, int, float)):
                return value
            if isinstance(value, str):
                return self.scrub_text(value, prefix_re=prefix_re)
            obj_id = id(value)
            if obj_id in ancestors:
                return "<cycle>"
            ancestors.add(obj_id)
            try:
                if isinstance(value, Mapping):
                    out: dict[str, object] = {}
                    for raw_k, raw_v in value.items():
                        raw_key = str(raw_k)
                        safe_key = self.scrub_text(raw_key, prefix_re=prefix_re)
                        if _is_status_chat_key(raw_key):
                            if isinstance(raw_v, str):
                                out[safe_key] = self.mask_chat_id(raw_v, opaque_prefixes)
                            elif isinstance(raw_v, int) and not isinstance(raw_v, bool):
                                out[safe_key] = "***"
                            else:
                                out[safe_key] = _walk(raw_v, ancestors)
                        elif _is_status_chat_list_key(raw_key) and isinstance(
                            raw_v, (list, tuple, set, frozenset)
                        ):
                            out[safe_key] = [
                                self.mask_chat_id(item, opaque_prefixes)
                                if isinstance(item, str)
                                else (
                                    "***"
                                    if isinstance(item, int) and not isinstance(item, bool)
                                    else _walk(item, ancestors)
                                )
                                for item in raw_v
                            ]
                        else:
                            out[safe_key] = _walk(raw_v, ancestors)
                    return out
                if isinstance(value, (list, tuple, set, frozenset)):
                    return [_walk(item, ancestors) for item in value]
                return self.scrub_text(str(value), prefix_re=prefix_re)
            finally:
                ancestors.discard(obj_id)

        scrubbed = _walk(raw_status, set())
        redacted = self._runtime.bus.redactor.redact_value(scrubbed)
        return redacted if isinstance(redacted, dict) else {}

    # 按跨通道隐私边界净化单条定时任务字典：本地任务脱敏凭据与外嵌前缀，外部任务掩码 chat_id 并隐藏私密正文与错误
    def sanitize_job(
        self,
        raw_job: Mapping[str, object],
        *,
        opaque_prefixes: tuple[str, ...],
        prefix_re: re.Pattern[str] | None,
    ) -> dict[str, object]:
        item = dict(raw_job)
        raw_chat_id = str(item.get("chat_id") or "")
        is_local = self.is_local_chat_id(raw_chat_id, opaque_prefixes)
        item["chat_id"] = self.mask_chat_id(raw_chat_id, opaque_prefixes)
        item["channel_scope"] = "local" if is_local else "external"
        raw_payload = str(item.get("payload") or "")
        raw_err = str(item.get("last_error") or "")
        if is_local:
            item["payload"] = self.scrub_text(raw_payload, prefix_re=prefix_re)
            item["last_error"] = self.scrub_text(raw_err, prefix_re=prefix_re)
        else:
            item["payload"] = _EXTERNAL_JOB_PAYLOAD_MASK
            item["last_error"] = _EXTERNAL_JOB_ERROR_MASK if raw_err.strip() else ""
        return item

    # 按会话归属与不透明通道前缀净化单条持久化轨迹：本地保留脱敏工具步与出站文件，外部擦除 chat_id、清空文件并仅留工具元数据白名单
    def sanitize_usage_trace(
        self,
        trace: Mapping[str, object],
        *,
        opaque_prefixes: tuple[str, ...],
    ) -> dict[str, object]:
        item = dict(trace)
        raw_chat_id = str(item.get("chat_id") or "")
        raw_tools = item.get("tool_calls")
        steps = raw_tools if isinstance(raw_tools, list) else []
        raw_files = item.get("files")
        files_list = raw_files if isinstance(raw_files, list) else []
        if self.is_local_chat_id(raw_chat_id, opaque_prefixes):
            item["channel_scope"] = "local"
            item["tool_calls"] = [dict(step) for step in steps if isinstance(step, Mapping)]
            item["files"] = [dict(entry) for entry in files_list if isinstance(entry, Mapping)]
            return item

        redactor = self._runtime.bus.redactor.redact_text
        item["chat_id"] = mask_opaque_chat_id(raw_chat_id, opaque_prefixes)
        item["channel_scope"] = "external"
        safe_steps: list[dict[str, object]] = []
        for step in steps:
            if not isinstance(step, Mapping):
                continue
            raw_dur = step.get("duration_ms")
            dur: float | None = None
            if isinstance(raw_dur, (int, float)) and not isinstance(raw_dur, bool):
                dur_val = float(raw_dur)
                if math.isfinite(dur_val) and dur_val >= 0.0:
                    dur = dur_val
            safe_steps.append(
                {
                    "tool": redactor(str(step.get("tool") or "")),
                    "duration_ms": dur,
                    "is_error": bool(step.get("is_error")),
                }
            )
        item["tool_calls"] = safe_steps
        item["files"] = []
        return item
