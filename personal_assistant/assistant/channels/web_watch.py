"""Web 值班面板的待看条目解析、当日日志分类（含否定语境判别）与外链/文本脱敏裁剪辅助模块。"""
from __future__ import annotations

import re
from collections.abc import Callable
from urllib.parse import urlparse

_MAX_WATCH_DAY_EVENTS = 50
_MAX_WATCH_EVENT_TEXT_CHARS = 300
_MAX_WATCH_LOG_ENTRIES = 200
_WATCH_LOG_HEADING_RE = re.compile(r"^##\s+(\d{2}:\d{2}(?::\d{2})?)\b", re.ASCII)
_WATCH_INLINE_TIME_RE = re.compile(r"^\[(\d{2}:\d{2}(?::\d{2})?)\]\s*", re.ASCII)
_WATCH_LEDGER_DECISION_RE = re.compile(r"^`evt-\d+`\s+\[[^\]]+\]\s+\*\*(wake|inbox|log)\*\*", re.ASCII)
_INBOX_STAMP_RE = re.compile(r"^\[(\d{4}-\d{2}-\d{2}(?:\s+\d{2}:\d{2})?)\]\s*", re.ASCII)
_INBOX_SOURCE_RE = re.compile(r"^\[([^\[\]]+)\]\s*")
_INBOX_TRAILING_URL_RE = re.compile(r"\s+\((https?://[^\s()]+)\)\s*$", re.IGNORECASE)
_WATCH_NEGATED_ERROR_RE = re.compile(
    r"(?:(?:(?<!\d)0(?![\d.])|零)\s*(?:项|条|个|次|处)?\s*(?:异常|失败|错误|报错))"
    r"|(?:(?:异常|失败|错误|报错)(?:数|数量|次数|项|记录)?\s*[:：=为]?\s*(?:0(?![\d.])|零|无|没有|未见|未发现))"
    r"|(?:(?:无|未见|未发现|未发生|未出现|没有|并无|未)\s*(?:任何|明显|新的|采集|运行)?\s*(?:异常|失败|错误|报错))"
    r"|(?:(?i:\b(?:no|zero|0(?![\d.]))\s+(?:errors?|failures?|exceptions?|failed)\b))"
)
_WATCH_NEGATION_INVERTER_RE = re.compile(
    r"(?:非|不为|不等于|大于|超过|>|≥|\b(?:non-?|not|gt)\b)\s*$",
    re.IGNORECASE,
)
_WATCH_ERROR_SIGNAL_RE = re.compile(
    r"(?:失败|异常|错误|报错|\b[A-Z][A-Za-z0-9]*(?:Error|Exception)\b"
    r"|(?i:\b(?:errors?|failures?|failed|exceptions?|traceback)\b))"
)

__all__ = [
    "_MAX_WATCH_DAY_EVENTS",
    "_MAX_WATCH_EVENT_TEXT_CHARS",
    "_classify_watch_log_line",
    "_clip_redacted_text",
    "_parse_inbox_item_line",
    "_parse_watch_day_log_entries",
    "_safe_http_url_or_empty",
    "_strip_watch_negated_errors",
]


# 校验外链 URL 仅放行安全单行 http/https 链接，非安全协议或含控制符一律降级为空串
def _safe_http_url_or_empty(raw: str) -> str:
    clean = str(raw or "").strip()
    if not clean or len(clean) > 2048:
        return ""
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in clean):
        return ""
    parsed = urlparse(clean)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        return ""
    return clean


# 先执行脱敏再按字符上限裁剪文本，避免敏感令牌在截断边界逃逸
def _clip_redacted_text(raw: str, *, redactor: Callable[[str], str], max_chars: int) -> str:
    safe = redactor(str(raw or ""))
    if len(safe) <= max_chars:
        return safe
    if max_chars <= 1:
        return safe[:max_chars]
    return safe[: max_chars - 1].rstrip() + "…"


# 将单条 inbox.md 列表行解析为带编号、来源、安全外链与消歧查询键的结构化待看项
def _parse_inbox_item_line(
    raw_line: str,
    *,
    index: int,
    redactor: Callable[[str], str],
    unique_raw: bool,
) -> dict[str, object]:
    stripped = raw_line.strip()
    body = stripped[2:].strip() if stripped.startswith(("- ", "* ")) else stripped
    stamp = ""
    source = ""
    stamp_m = _INBOX_STAMP_RE.match(body)
    if stamp_m is not None:
        stamp = stamp_m.group(1)
        body = body[stamp_m.end() :].strip()
    src_m = _INBOX_SOURCE_RE.match(body)
    if src_m is not None:
        source = src_m.group(1).strip()
        body = body[src_m.end() :].strip()
    url = ""
    url_m = _INBOX_TRAILING_URL_RE.search(body)
    if url_m is not None:
        candidate_url = _safe_http_url_or_empty(url_m.group(1))
        if candidate_url:
            url = _safe_http_url_or_empty(redactor(candidate_url))
            prefix_text = body[: url_m.start()].strip()
            if prefix_text:
                body = prefix_text
    raw_redacted = redactor(stripped)
    text_redacted = redactor(body or stripped)
    source_redacted = redactor(source) if source else ""
    resolve_query = raw_redacted if (unique_raw and raw_redacted == stripped) else f"#{index}"
    return {
        "index": index,
        "raw": raw_redacted,
        "at": stamp,
        "source": source_redacted,
        "text": text_redacted,
        "url": url,
        "resolve_query": resolve_query,
    }


# 剥离日志中肯定表示“零异常/无错误”的短语，但保留“非 0 异常 / non-zero errors”等反相告警前缀
def _strip_watch_negated_errors(text: str) -> str:
    # 若命中短语前紧贴反相前缀（如“非 ”、“不为 ”、“non-”），保留原文防止漏判真实告警
    def _replace(match: re.Match[str]) -> str:
        prefix = text[: match.start()]
        if _WATCH_NEGATION_INVERTER_RE.search(prefix) is not None:
            return match.group(0)
        return " "

    return _WATCH_NEGATED_ERROR_RE.sub(_replace, text)


# 按既有值班流水语义对单条日志正文分类为 audit / wake / review / error / info（先剥离否定与零计数修饰防正常巡检误红）
def _classify_watch_log_line(clean_text: str) -> str:
    if "后台变更留痕" in clean_text:
        return "audit"
    decision_m = _WATCH_LEDGER_DECISION_RE.match(clean_text)
    if decision_m is not None:
        return "wake" if decision_m.group(1) == "wake" else "info"
    stripped_negations = _strip_watch_negated_errors(clean_text)
    if (
        _WATCH_ERROR_SIGNAL_RE.search(stripped_negations) is not None
        or stripped_negations.strip().lower().startswith("error")
    ):
        return "error"
    if any(tok in clean_text for tok in ("每日晚间复盘", "每日复盘", "晚间复盘")):
        return "review"
    if clean_text.startswith("唤醒结果：") or "唤醒" in clean_text:
        return "wake"
    return "info"


# 将当日值班日志 watch/log/YYYY-MM-DD.md 解析为结构化脱敏条目列表（保留时间块与缩进错误明细归属）
def _parse_watch_day_log_entries(
    day_log: str,
    *,
    redactor: Callable[[str], str],
) -> list[dict[str, object]]:
    entries: list[dict[str, object]] = []
    current_time = ""
    for raw_line in str(day_log or "").splitlines():
        if not raw_line.strip():
            continue
        stripped = raw_line.strip()
        if stripped.startswith("# ") and not stripped.startswith("## "):
            continue
        head_m = _WATCH_LOG_HEADING_RE.match(stripped)
        if head_m is not None:
            current_time = head_m.group(1)
            continue
        if (raw_line.startswith("  ") or raw_line.startswith("\t")) and entries:
            cont = redactor(stripped)
            prev = entries[-1]
            prev["text"] = f"{prev['text']}\n{cont}"
            if prev["kind"] == "audit" and "memory/" in cont:
                prev["memory_changed"] = True
            continue
        body = stripped[2:].strip() if stripped.startswith(("- ", "* ")) else stripped
        entry_time = current_time
        inline_m = _WATCH_INLINE_TIME_RE.match(body)
        if inline_m is not None:
            if not entry_time:
                entry_time = inline_m.group(1)
            body = body[inline_m.end() :].strip()
        if not body:
            continue
        kind = _classify_watch_log_line(body)
        redacted_body = redactor(body)
        entries.append(
            {
                "time": entry_time,
                "kind": kind,
                "text": redacted_body,
                "memory_changed": kind == "audit" and "memory/" in redacted_body,
            }
        )
    return entries[-_MAX_WATCH_LOG_ENTRIES:]
