"""中立的单轮 Token 消耗与缓存命中率纯文本脚注格式化模块。"""
from __future__ import annotations

from collections.abc import Mapping
import math

__all__ = ["format_plain_usage_footer"]


# 严格解析可选非负整数计数（缺省/None 返回 0；bool/负数/非整数返回 None）
def _parse_non_negative_int(raw: object) -> int | None:
    if raw is None:
        return 0
    if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
        return raw
    return None


# 将单轮对话缓存摘要格式化为精简单行纯文本 Token 消耗与缓存命中率脚注
def format_plain_usage_footer(cache: Mapping[str, object] | None) -> str:
    if not isinstance(cache, Mapping):
        return ""
    prompt_tokens = _parse_non_negative_int(cache.get("prompt_tokens"))
    completion_tokens = _parse_non_negative_int(cache.get("completion_tokens"))
    if (
        prompt_tokens is None
        or completion_tokens is None
        or (prompt_tokens <= 0 and completion_tokens <= 0)
    ):
        return ""

    raw_calls = cache.get("llm_calls")
    if isinstance(raw_calls, int) and not isinstance(raw_calls, bool) and raw_calls > 1:
        calls_part = f" · {raw_calls}次"
    else:
        calls_part = ""

    if prompt_tokens <= 0:
        return f"⚡ {completion_tokens:,} tok（出 {completion_tokens:,}{calls_part}）"

    total = prompt_tokens + completion_tokens
    raw_rate = cache.get("server_cache_hit_rate")
    hit_rate: float | None = None
    if isinstance(raw_rate, (int, float)) and not isinstance(raw_rate, bool):
        val = float(raw_rate)
        if math.isfinite(val) and val >= 0.0:
            hit_rate = min(1.0, val) + 0.0
    if hit_rate is None and cache.get("cached_tokens") is not None:
        cached = _parse_non_negative_int(cache.get("cached_tokens"))
        if cached is not None:
            hit_rate = (min(cached, prompt_tokens) / prompt_tokens) + 0.0
    hit_str = f"{hit_rate * 100:.1f}%" if hit_rate is not None else "N/A"
    return (
        f"⚡ {total:,} tok（入 {prompt_tokens:,} / 出 {completion_tokens:,}"
        f"{calls_part}）· 缓存 {hit_str}"
    )
