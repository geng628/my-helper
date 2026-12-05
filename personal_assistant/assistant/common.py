"""Layer 3 对话与批次处理无内部依赖原语：JSON 对象提取、消息文本格式化与轮次对齐批次切分。"""
from __future__ import annotations

import json
import re


# 从模型输出文本中稳健提取首个完整 JSON 对象（兼容 Markdown 代码块、前置说明与尾部多余内容）
def parse_json_object(raw: str) -> dict[str, object]:
    text = raw.strip()
    candidates: list[str] = []
    fence = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL)
    if fence:
        candidates.append(fence.group(1).strip())
    candidates.append(text)

    decoder = json.JSONDecoder()
    last_error: json.JSONDecodeError | None = None
    for candidate in candidates:
        pos = 0
        while True:
            start = candidate.find("{", pos)
            if start == -1:
                break
            try:
                parsed, _ = decoder.raw_decode(candidate, start)
            except json.JSONDecodeError as error:
                last_error = error
                pos = start + 1
                continue
            if isinstance(parsed, dict):
                return parsed
            pos = start + 1

    if last_error is not None:
        raise last_error
    raise ValueError("结果必须是 JSON 对象。")


# 将待处理的历史消息格式化为紧凑文本，供记忆整理或上下文压缩模型阅读
def format_message_transcript(batch: list[dict[str, object]], max_item_chars: int = 1000) -> str:
    lines: list[str] = []
    for msg in batch:
        if msg.get("role") == "user":
            role = "用户"
        elif msg.get("source") == "proactive":
            role = "助手·主动"
        else:
            role = "助手"
        content = str(msg.get("content") or "").strip()
        if len(content) > max_item_chars:
            content = content[:max_item_chars] + "…"
        lines.append(f"[{role} #{msg.get('id')}] {content}")
    return "\n".join(lines)


# 按轮次边界对齐并截断消息批次，避免在上限处劈开同一组 user 与 assistant 对话
def select_turn_aligned_batch(
    messages: list[dict[str, object]],
    cutoff: int,
    max_batch: int,
) -> list[dict[str, object]]:
    clamped = min(cutoff, len(messages))
    if clamped <= 0:
        return []
    if max_batch > 0 and clamped > max_batch:
        clamped = max_batch - (max_batch % 2) if max_batch >= 2 else max_batch
    if (
        1 < clamped < len(messages)
        and messages[clamped - 1].get("role") == "user"
        and messages[clamped].get("role") == "assistant"
    ):
        clamped -= 1
    clamped = max(1, clamped)
    return messages[:clamped]


# 按消息条数、总字符数或强制动态红线挑选保留最近消息后的待处理前缀批次，未达门槛或不足最小批大小时返回 None
def select_threshold_batch(
    messages: list[dict[str, object]],
    *,
    max_messages: int | None,
    max_chars: int | None,
    keep_recent: int,
    min_batch: int,
    max_batch: int,
    force_trigger: bool = False,
) -> list[dict[str, object]] | None:
    if not messages:
        return None
    if not force_trigger:
        total_chars = sum(len(str(msg.get("content") or "")) for msg in messages)
        hit_messages = max_messages is not None and len(messages) >= max_messages
        hit_chars = max_chars is not None and total_chars >= max_chars
        if not hit_messages and not hit_chars:
            return None
    cutoff = len(messages) - max(0, keep_recent)
    if cutoff < min_batch or cutoff <= 0:
        return None
    return select_turn_aligned_batch(messages, cutoff, max_batch)
