"""回合轨迹与模型标签辅助：提取模型配置标识、执行结构化脱敏裁剪并构造可安全落盘的回合轨迹。"""
from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence

from personal_assistant.ai import (
    ModelClient,
    ModelInvoker,
    ModelProfile,
    unwrap_invoker,
)
from personal_assistant.assistant.attachments import OutboundFile
from personal_assistant.assistant.db import (
    _MAX_PERSISTED_OUTBOUND_FILES,
    _validate_safe_rel_path,
)
from personal_assistant.assistant.events import SecretRedactor

_MAX_PERSISTED_TRACE_STEPS = 24
_MAX_PERSISTED_TOOL_ARG_CHARS = 512
_MAX_PERSISTED_TOOL_OBS_CHARS = 1024


# 从前端 ModelInvoker 剥离 TrackingModelClient 监控包装并提取底层 ModelProfile（非标准客户端返回 None）
def resolve_model_profile(invoker: ModelInvoker) -> ModelProfile | None:
    current = unwrap_invoker(invoker)
    return current.profile if isinstance(current, ModelClient) else None


# 提取当前调用器实际使用的模型标识（优先 ModelProfile.model，其次别名或自定义 model 属性）
def resolve_model_label(invoker: ModelInvoker) -> str:
    profile = resolve_model_profile(invoker)
    if profile is not None:
        return (profile.model or profile.name).strip()
    current = unwrap_invoker(invoker)
    return str(getattr(current, "model", "") or "").strip()


# 先全量脱敏再按上限截断文本，杜绝敏感凭据跨越截断边界导致前缀残留
def _redact_and_clip(text: str, *, redactor: Callable[[str], str], limit: int) -> str:
    cleaned = redactor(text)
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit] + "…"


# 拒绝非标准 JSON 常量（NaN / Infinity），避免结构化解析误接非标准数值
def _reject_json_constant(token: str) -> object:
    raise ValueError(f"非标准 JSON 常量：{token}")


# 先执行结构化脱敏（识别敏感键名与反转义后的动态凭据）再全文正则脱敏与有界截断
def _redact_structured_text(raw: object, *, redactor: SecretRedactor, limit: int) -> str:
    structured: object | None = raw if isinstance(raw, (Mapping, list, tuple)) else None
    text = "" if structured is not None else str(raw or "")
    if structured is None:
        stripped = text.strip()
        if stripped.startswith(("{", "[")):
            try:
                parsed = json.loads(stripped, parse_constant=_reject_json_constant)
            except (ValueError, TypeError):
                parsed = None
            if isinstance(parsed, (dict, list)):
                structured = parsed
    if structured is not None:
        text = json.dumps(
            redactor.redact_value(structured),
            ensure_ascii=False,
            separators=(",", ":"),
            default=str,
        )
    return _redact_and_clip(text, redactor=redactor.redact_text, limit=limit)


# 将观测耗时规整为非负有限毫秒数（拒绝布尔值、非数值、非有限数与负数，非法值返回 None）
def finite_non_neg_ms(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        return None
    return round(val, 3)


# 安全提取非负整数统计值（过滤布尔值、非整数与负数，避免遥测脏值打断落盘）
def _safe_non_neg_int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return 0
    return value


# 将本轮 ReAct 工具轨迹、出站文件元数据、Token/缓存统计与分阶段耗时整理为可安全落盘的有界字典
def _build_persisted_turn_trace(
    *,
    model: str,
    cache_summary: Mapping[str, object],
    traces: list[dict[str, object]],
    outbound_files: Sequence[OutboundFile] = (),
    total_ms: float,
    ttft_ms: float | None,
    llm_ms: float,
    tool_ms: float,
    redactor: SecretRedactor,
) -> dict[str, object]:
    sanitized_steps: list[dict[str, object]] = []
    tool_errors_count = 0
    for idx, step in enumerate(traces):
        is_err = bool(step.get("is_error"))
        if is_err:
            tool_errors_count += 1
        if idx >= _MAX_PERSISTED_TRACE_STEPS:
            continue
        sanitized_steps.append(
            {
                "tool": _redact_and_clip(
                    str(step.get("tool") or ""), redactor=redactor.redact_text, limit=64
                ),
                "label": _redact_and_clip(
                    str(step.get("label") or ""), redactor=redactor.redact_text, limit=128
                ),
                "call_id": _redact_and_clip(
                    str(step.get("call_id") or ""), redactor=redactor.redact_text, limit=64
                ),
                "arguments": _redact_structured_text(
                    step.get("arguments"),
                    redactor=redactor,
                    limit=_MAX_PERSISTED_TOOL_ARG_CHARS,
                ),
                "observation": _redact_structured_text(
                    step.get("observation"),
                    redactor=redactor,
                    limit=_MAX_PERSISTED_TOOL_OBS_CHARS,
                ),
                "duration_ms": finite_non_neg_ms(step.get("duration_ms")) or 0.0,
                "is_error": is_err,
            }
        )
    sanitized_files: list[dict[str, object]] = []
    for item in outbound_files[:_MAX_PERSISTED_OUTBOUND_FILES]:
        redacted_rel = redactor.redact_text(str(item.rel_path or "")).strip()
        try:
            safe_rel = _validate_safe_rel_path(redacted_rel)
        except ValueError:
            continue
        safe_name = _redact_and_clip(
            str(item.filename or ""), redactor=redactor.redact_text, limit=256
        ).strip()
        safe_mime = _redact_and_clip(
            str(item.media_type or ""), redactor=redactor.redact_text, limit=128
        ).strip()
        safe_caption = _redact_and_clip(
            str(item.caption or ""), redactor=redactor.redact_text, limit=512
        ).strip()
        sanitized_files.append(
            {
                "rel_path": safe_rel,
                "filename": safe_name or safe_rel.rsplit("/", 1)[-1],
                "kind": "image" if item.kind == "image" else "file",
                "media_type": safe_mime or "application/octet-stream",
                "size_bytes": _safe_non_neg_int(item.size_bytes),
                "caption": safe_caption,
            }
        )
    raw_prefix = cache_summary.get("mean_prefix_reuse_rate")
    prefix_rate: float | None = None
    if isinstance(raw_prefix, (int, float)) and not isinstance(raw_prefix, bool):
        parsed_prefix = float(raw_prefix)
        if math.isfinite(parsed_prefix) and 0.0 <= parsed_prefix <= 1.0:
            prefix_rate = parsed_prefix
    return {
        "model": model,
        "llm_calls": _safe_non_neg_int(cache_summary.get("llm_calls")),
        "prompt_tokens": _safe_non_neg_int(cache_summary.get("prompt_tokens")),
        "cached_tokens": _safe_non_neg_int(cache_summary.get("cached_tokens")),
        "completion_tokens": _safe_non_neg_int(cache_summary.get("completion_tokens")),
        "prefix_reuse_rate": prefix_rate,
        "total_ms": finite_non_neg_ms(total_ms) or 0.0,
        "ttft_ms": finite_non_neg_ms(ttft_ms),
        "llm_ms": finite_non_neg_ms(llm_ms) or 0.0,
        "tool_ms": finite_non_neg_ms(tool_ms) or 0.0,
        "tool_calls_count": len(traces),
        "tool_errors_count": tool_errors_count,
        "tool_calls": sanitized_steps,
        "files": sanitized_files,
    }
