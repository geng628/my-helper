"""Layer 3 值班工作区透明文档（WATCH.md / notes.md / inbox.md / feeds.json）无 I/O 纯文本解析、消毒与格式化辅助。"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from urllib.parse import urlsplit

from personal_assistant.assistant.memory_lifecycle import extract_until_date
from personal_assistant.shared.net_http import validate_public_url_syntax
from personal_assistant.shared.primitives import (
    SHANGHAI_TZ,
    parse_iso_date,
    require_positive_int,
)

MAX_EVENT_SOURCE_CHARS = 120
MAX_EVENT_TITLE_CHARS = 300
MAX_EVENT_URL_CHARS = 2048
MAX_WATCH_INSTRUCTIONS_BYTES = 64 * 1024
MAX_NOTES_BYTES = 32 * 1024
MAX_FEEDS_BYTES = 64 * 1024
MAX_FEEDS_COUNT = 100
MAX_FEED_NAME_CHARS = 80
MAX_WATCH_ITEM_CHARS = 1000
MAX_NOTE_ITEM_CHARS = 1000
MAX_CHECKBACK_HORIZON_DAYS = 30
MAX_CHECKBACK_ITEM_CHARS = 300
MAX_CHECKBACK_REASON_CHARS = 200
CHECKBACK_TAG = "[回看]"
TENTATIVE_TAG = "[试探]"

WATCH_STARTER = "# 嘱托清单（WATCH.md）\n\n<!-- 每条建议附带到期日，如：- 留意某论文更新 (until: 2026-12-31) -->\n"
INBOX_STARTER = "# 待看列表（inbox.md）\n"
NOTES_STARTER = "# 值班便签（notes.md）\n"

_INBOX_DATE_RE = re.compile(r"^-\s*\[(\d{4}-\d{2}-\d{2})(?:\s+\d{2}:\d{2})?\]", re.ASCII)
_CANONICAL_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$", re.ASCII)
_WATCH_UNTIL_RE = re.compile(r"\(until:\s*(\d{4}-\d{2}-\d{2})\)", re.IGNORECASE)
_WATCH_AT_TOKEN_RE = re.compile(r"\(at:\s*([^)]*)\)", re.IGNORECASE)
_WATCH_AT_VALUE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})(?:(?:[\s]+|T)(\d{1,2}):(\d{2}))?$", re.ASCII)
_CHECKBACK_AT_VALUE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})\s+(\d{1,2}):(\d{2})$", re.ASCII)
_WATCH_ONCE_RE = re.compile(r"\(once\)", re.IGNORECASE)
_CHECKBACK_META_FRAGMENT_RE = re.compile(r"(?i)\(\s*(?:at|until)\s*:|\(\s*once\b")
_NOTE_DATE_PREFIX_RE = re.compile(r"^\[\d{4}-\d{2}-\d{2}(?:\s+\d{2}:\d{2})?\]\s*", re.ASCII)
_EXPLICIT_INDEX_RE = re.compile(r"^#(\d+)$", re.ASCII)
_CHECKBACK_FENCE_TAG_RE = re.compile(
    r"(?i)[<\uff1c]([\s/\uff0f]*)(system[-\u2010-\u2015\u2212\uff0d]reminder"
    r"|watch[-\u2010-\u2015\u2212\uff0d]notes"
    r"|watch[-\u2010-\u2015\u2212\uff0d]instructions"
    r"|untrusted[-\u2010-\u2015\u2212\uff0d]events)\b"
    r"(?:((?:\s+[A-Za-z_:][A-Za-z0-9_.:-]*(?:\s*=\s*(?:\"[^\"<\uff1c]*\"|'[^'<\uff1c]*'|[^\s<>\uff1c\uff1e\"']+))?)*[\s/\uff0f]*)[>\uff1e]|([/\uff0f]*)[>\uff1e]?)"
)

__all__ = [
    "CHECKBACK_TAG",
    "DueWatchItem",
    "FeedConfig",
    "INBOX_STARTER",
    "InboxItemDraft",
    "MAX_CHECKBACK_HORIZON_DAYS",
    "MAX_CHECKBACK_ITEM_CHARS",
    "MAX_CHECKBACK_REASON_CHARS",
    "MAX_EVENT_SOURCE_CHARS",
    "MAX_EVENT_TITLE_CHARS",
    "MAX_EVENT_URL_CHARS",
    "MAX_FEEDS_BYTES",
    "MAX_FEEDS_COUNT",
    "MAX_FEED_NAME_CHARS",
    "MAX_NOTES_BYTES",
    "MAX_NOTE_ITEM_CHARS",
    "MAX_WATCH_INSTRUCTIONS_BYTES",
    "MAX_WATCH_ITEM_CHARS",
    "NOTES_STARTER",
    "TENTATIVE_TAG",
    "WATCH_STARTER",
    "append_feed_entry",
    "append_inbox_lines_text",
    "append_note_text",
    "append_watch_item_text",
    "build_checkback_watch_args",
    "build_pending_inbox_flush_text",
    "bullet_exact_match_keys",
    "clean_note_bullet_text",
    "clean_watch_bullet_text",
    "count_inbox_items",
    "entries_to_feed_configs",
    "entry_to_feed_config",
    "extract_markdown_bullet_lines",
    "extract_watch_at_datetime",
    "extract_watch_until_date",
    "find_due_watch_items",
    "format_archive_document",
    "format_day_log_append",
    "format_inbox_line",
    "format_notes_pointer_summary",
    "format_watch_item_line",
    "has_forbidden_line_control",
    "inbox_exact_match_keys",
    "is_retirable_watch_bullet",
    "iter_markdown_bullets",
    "normalize_event_url",
    "normalize_feed_url_key",
    "normalize_markdown_doc",
    "normalize_single_line_text",
    "parse_canonical_iso_date",
    "parse_feeds_json_bytes",
    "parse_strict_checkback_at",
    "parse_watch_at_value",
    "partition_expired_watches",
    "partition_once_watches_to_archive",
    "prune_expired_inbox_text",
    "remove_feed_entry",
    "remove_inbox_bullet_text",
    "remove_markdown_bullet_text",
    "remove_note_bullet_text",
    "remove_watch_bullet_text",
    "retire_tentative_watch_text",
    "sanitize_checkback_text",
    "select_bullet_to_remove",
    "serialize_feeds_entries",
    "split_lf_lines",
    "validate_new_feed",
    "watch_due_stable_key",
]


# 待写入 inbox.md 的单条待看条目草稿（供单次批处理与原子回滚共用）
@dataclass(frozen=True)
class InboxItemDraft:
    title: str
    detail: str = ""
    source: str = ""
    url: str = ""


# WATCH.md 中已解析出的单条到期定时嘱托记录（跨小节通用，stable_key 与行号无关以防插行漂移）
@dataclass(frozen=True)
class DueWatchItem:
    line_no: int
    raw_line: str
    text: str
    due_at: datetime
    is_once: bool
    stable_key: str


# sources/feeds.json 中的单条 RSS/Atom 订阅源配置（保留可选 enabled 与 max_items 字段）
@dataclass(frozen=True)
class FeedConfig:
    name: str
    url: str
    enabled: bool = True
    max_items: int = 10

    # 转换为适合 feeds.json 落盘与接口展示的精简字典表示
    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {"name": self.name, "url": self.url}
        if not self.enabled:
            payload["enabled"] = False
        if self.max_items != 10:
            payload["max_items"] = self.max_items
        return payload


# 严格校验标准 YYYY-MM-DD 自然日字符串（拒绝 20261205、周历或含时间后缀，确保字典序比较与键名精确一致）
def parse_canonical_iso_date(raw: object) -> date | None:
    if not isinstance(raw, str) or _CANONICAL_ISO_DATE_RE.fullmatch(raw) is None:
        return None
    try:
        parsed = date.fromisoformat(raw)
    except ValueError:
        return None
    return parsed if parsed.isoformat() == raw else None


# 按纯 LF（\n）切分文本，避免 str.splitlines() 将合法 JSON/Markdown 字符串内的 \u2028/\u2029/\x85 撕断
def split_lf_lines(text: str) -> list[str]:
    return [line.rstrip("\r") for line in text.split("\n")]


# 校验并规范化可选事件 URL（仅允许空串或合法 http/https 单行链接）
def normalize_event_url(raw: str) -> str:
    clean = raw.strip()
    if not clean:
        return ""
    if len(clean) > MAX_EVENT_URL_CHARS or any(ch.isspace() or ord(ch) < 32 for ch in clean):
        raise ValueError(f"事件 url 格式非法：{raw!r}")
    lower = clean.lower()
    if not (lower.startswith("http://") or lower.startswith("https://")):
        raise ValueError(f"事件 url 仅允许 http/https 协议：{raw!r}")
    return clean


# 检查字符串是否包含禁止的控制符（C0/DEL/C1）或 Unicode 换行分隔符（\u2028/\u2029）
def has_forbidden_line_control(raw: str) -> bool:
    return any(
        ord(ch) < 32
        or ord(ch) == 127
        or unicodedata.category(ch) == "Cc"
        or ch in ("\u2028", "\u2029")
        for ch in raw
    )


# 校验并规范化单行非空 Markdown 条目正文（禁止换行与控制字符，剥离意外前导列表符号）
def normalize_single_line_text(raw: object, *, field_name: str, max_chars: int) -> str:
    if not isinstance(raw, str):
        raise ValueError(f"{field_name}必须是字符串。")
    if has_forbidden_line_control(raw):
        raise ValueError(f"{field_name}必须为单行文本，不能包含换行或控制字符。")
    cleaned = " ".join(raw.split())
    if cleaned.startswith(("- ", "* ")):
        cleaned = cleaned[2:].strip()
    if not cleaned:
        raise ValueError(f"{field_name}不能为空。")
    if len(cleaned) > max_chars:
        raise ValueError(f"{field_name}长度超过上限（最多 {max_chars} 字符）。")
    return cleaned


# 校验并规范化完整 Markdown 文档正文（拒绝 NUL、统一 LF 换行并检查 UTF-8 字节上限）
def normalize_markdown_doc(content: str, *, doc_name: str, max_bytes: int) -> str:
    if not isinstance(content, str):
        raise ValueError(f"{doc_name} 内容必须是字符串。")
    if "\x00" in content:
        raise ValueError(f"{doc_name} 内容不能包含 NUL 字符。")
    normalized = content.replace("\r\n", "\n").replace("\r", "\n")
    if normalized and not normalized.endswith("\n"):
        normalized += "\n"
    if len(normalized.encode("utf-8")) > max_bytes:
        raise ValueError(f"{doc_name} 内容大小超过上限（{max_bytes} 字节）。")
    return normalized


# 遍历 Markdown 文本中所有围栏代码块之外的 - / * 列表项，返回 (0-based 行索引, 原文行) 列表
def iter_markdown_bullets(lines: Sequence[str]) -> list[tuple[int, str]]:
    bullets: list[tuple[int, str]] = []
    in_fence = False
    for idx, line in enumerate(lines):
        stripped = line.lstrip()
        if stripped.startswith(("```", "~~~")):
            in_fence = not in_fence
            continue
        if not in_fence and stripped.startswith(("- ", "* ")) and stripped[2:].strip():
            bullets.append((idx, line))
    return bullets


# 提取 Markdown 文档中全部非代码块列表项的去首尾空白行文本
def extract_markdown_bullet_lines(text: str) -> list[str]:
    if not text:
        return []
    return [line.strip() for _, line in iter_markdown_bullets(split_lf_lines(text))]


# 从 WATCH.md 列表行中提取任意位置的 (until: YYYY-MM-DD) 截止自然日（支持与 (at: ...) / (once) 任意顺序混排）
def extract_watch_until_date(line: str) -> date | None:
    match = _WATCH_UNTIL_RE.search(line)
    raw = match.group(1) if match is not None else extract_until_date(line)
    return parse_canonical_iso_date(raw) if raw else None


# 严格解析 (at: ...) 内部时间串（支持 YYYY-MM-DD HH:MM 或默认当日 09:00 北京时间的 YYYY-MM-DD），非法返回 None
def parse_watch_at_value(raw: str) -> tuple[datetime, str] | None:
    clean = str(raw or "").strip()
    if not clean:
        return None
    match = _WATCH_AT_VALUE_RE.fullmatch(clean)
    if match is None:
        return None
    day_obj = parse_canonical_iso_date(match.group(1))
    if day_obj is None:
        return None
    if match.group(2) is None:
        return (
            datetime(day_obj.year, day_obj.month, day_obj.day, 9, 0, 0, tzinfo=SHANGHAI_TZ),
            day_obj.isoformat(),
        )
    hour = int(match.group(2))
    minute = int(match.group(3))
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return None
    return (
        datetime(day_obj.year, day_obj.month, day_obj.day, hour, minute, 0, tzinfo=SHANGHAI_TZ),
        f"{day_obj.isoformat()} {hour:02d}:{minute:02d}",
    )


# 从 WATCH.md 列表行安全提取 (at: ...) 定时触发时刻（畸形时间静默忽略绝不崩溃）
def extract_watch_at_datetime(line: str) -> datetime | None:
    match = _WATCH_AT_TOKEN_RE.search(line)
    if match is None:
        return None
    parsed = parse_watch_at_value(match.group(1))
    return parsed[0] if parsed is not None else None


# 剥离列表前缀与 (at: ...)/(until: ...)/(once) 元数据标签，提取干净嘱托正文
def clean_watch_bullet_text(line: str) -> str:
    stripped = line.lstrip()
    body = stripped[2:].strip() if stripped.startswith(("- ", "* ")) else stripped
    without_meta = _WATCH_AT_TOKEN_RE.sub("", body)
    without_meta = _WATCH_UNTIL_RE.sub("", without_meta)
    without_meta = _WATCH_ONCE_RE.sub("", without_meta)
    cleaned = " ".join(without_meta.split())
    return cleaned or " ".join(body.split())


# 计算与行号无关的到期嘱托稳定去重与归档键（避免上方插行导致重复提醒或归档错行）
def watch_due_stable_key(due_at: datetime, text: str, *, is_once: bool) -> str:
    kind = "once" if is_once else "repeat"
    digest = hashlib.sha256(f"{due_at.isoformat()}|{text}|{kind}".encode("utf-8")).hexdigest()[:12]
    return f"watch-due:{due_at.strftime('%Y-%m-%dT%H:%M')}:{digest}"


# 扫描 WATCH.md 纯文本中已到点的 (at: YYYY-MM-DD[ HH:MM]) 嘱托（排除已过 until 日期、畸形时间与代码块）
def find_due_watch_items(text: str, *, ref_now: datetime) -> list[DueWatchItem]:
    ref_day = ref_now.date()
    lines = split_lf_lines(text)
    due_items: list[DueWatchItem] = []
    for idx, line in iter_markdown_bullets(lines):
        until_day = extract_watch_until_date(line)
        if until_day is not None and until_day < ref_day:
            continue
        due_at = extract_watch_at_datetime(line)
        if due_at is None or due_at > ref_now:
            continue
        is_once = _WATCH_ONCE_RE.search(line) is not None
        clean_text = clean_watch_bullet_text(line)
        stable_key = watch_due_stable_key(due_at, clean_text, is_once=is_once)
        due_items.append(
            DueWatchItem(
                line_no=idx + 1,
                raw_line=line,
                text=clean_text,
                due_at=due_at,
                is_once=is_once,
                stable_key=stable_key,
            )
        )
    return due_items


# 将 WATCH.md 文本中匹配目标键/原行且带 (once) 的列表行拆分为 (保留行列表, 待归档行列表)
def partition_once_watches_to_archive(text: str, keys_or_lines: Sequence[str]) -> tuple[list[str], list[str]]:
    targets = {str(item).strip() for item in keys_or_lines if isinstance(item, str) and item.strip()}
    lines = split_lf_lines(text)
    if not targets:
        return lines, []
    kept: list[str] = []
    archived: list[str] = []
    in_fence = False
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith(("```", "~~~")):
            in_fence = not in_fence
            kept.append(line)
            continue
        matched = False
        if not in_fence and stripped.startswith(("- ", "* ")) and _WATCH_ONCE_RE.search(line) is not None:
            if line.strip() in targets:
                matched = True
            else:
                due_at = extract_watch_at_datetime(line)
                if due_at is not None:
                    key = watch_due_stable_key(due_at, clean_watch_bullet_text(line), is_once=True)
                    matched = key in targets
        if matched:
            archived.append(line)
        else:
            kept.append(line)
    return kept, archived


# 将 WATCH.md 文本中已过期的非代码块列表项拆分为 (保留行列表, 已过期行列表)
def partition_expired_watches(text: str, *, ref_day: date) -> tuple[list[str], list[str]]:
    lines = split_lf_lines(text)
    kept: list[str] = []
    expired: list[str] = []
    in_fence = False
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith(("```", "~~~")):
            in_fence = not in_fence
            kept.append(line)
            continue
        if not in_fence and stripped.startswith(("- ", "* ")):
            until_day = extract_watch_until_date(line)
            if until_day is not None and until_day < ref_day:
                expired.append(line)
                continue
        kept.append(line)
    return kept, expired


# 将本次归档的嘱托行以按日分节追加到月度归档 Markdown 文本末尾
def format_archive_document(
    existing_archive: str | None,
    *,
    header_title: str,
    ref_day: date,
    archived_lines: Sequence[str],
) -> str:
    base = existing_archive if existing_archive is not None else f"# {header_title}（{ref_day.strftime('%Y-%m')}）\n"
    archived_block = f"\n## 归档于 {ref_day.isoformat()}\n" + "\n".join(archived_lines) + "\n"
    return base.rstrip("\n") + "\n" + archived_block


# 校验参数并格式化单条 WATCH.md 嘱托列表行（支持 until/at/once 标签且拒绝重复标签）
def format_watch_item_line(
    item: str,
    *,
    until: str = "",
    at: str = "",
    once: bool = False,
) -> str:
    clean_item = normalize_single_line_text(item, field_name="嘱托内容", max_chars=MAX_WATCH_ITEM_CHARS)
    if not isinstance(once, bool):
        raise ValueError("once 必须是布尔值。")
    clean_until = str(until or "").strip()
    if clean_until:
        parsed_until = parse_canonical_iso_date(clean_until)
        if parsed_until is None:
            raise ValueError(f"until 日期格式无效（需为 YYYY-MM-DD）：{until!r}")
        clean_until = parsed_until.isoformat()
        if _WATCH_UNTIL_RE.search(clean_item) is not None:
            raise ValueError("嘱托正文已包含 (until: ...) 标签，请勿重复传入 until 参数。")
    clean_at = str(at or "").strip()
    if clean_at:
        parsed_at = parse_watch_at_value(clean_at)
        if parsed_at is None:
            raise ValueError(f"at 时间格式无效（需为 YYYY-MM-DD HH:MM 或 YYYY-MM-DD）：{at!r}")
        clean_at = parsed_at[1]
        if _WATCH_AT_TOKEN_RE.search(clean_item) is not None:
            raise ValueError("嘱托正文已包含 (at: ...) 标签，请勿重复传入 at 参数。")

    parts = [f"- {clean_item}"]
    if clean_at:
        parts.append(f"(at: {clean_at})")
    if clean_until:
        parts.append(f"(until: {clean_until})")
    if once and _WATCH_ONCE_RE.search(clean_item) is None:
        parts.append("(once)")
    return " ".join(parts)


# 将单条嘱托列表行幂等追加到 WATCH.md 文本末尾，返回 (更新后文本, 是否发生变更)
def append_watch_item_text(existing: str, bullet_line: str) -> tuple[str, bool]:
    base_text = existing if existing.strip() else WATCH_STARTER
    existing_bullets = [line.strip() for _, line in iter_markdown_bullets(split_lf_lines(base_text))]
    if bullet_line in existing_bullets:
        return base_text, False
    return base_text.rstrip("\n") + "\n" + bullet_line + "\n", True


# 严格校验后台回看时间（仅接受完整 YYYY-MM-DD HH:MM 北京时间，拒绝 C0/C1/Cf 控制符、Unicode 换行、缺省时刻与非法日历）
def parse_strict_checkback_at(raw: object) -> tuple[datetime, str]:
    if not isinstance(raw, str):
        raise ValueError("回看时间 at 必须是 YYYY-MM-DD HH:MM 字符串。")
    if has_forbidden_line_control(raw) or any(unicodedata.category(ch) == "Cf" for ch in raw):
        raise ValueError("回看时间 at 不能包含换行、控制字符或不可见格式符。")
    clean = raw.strip()
    match = _CHECKBACK_AT_VALUE_RE.fullmatch(clean)
    if match is None:
        raise ValueError(f"回看时间 at 格式无效（必须为 YYYY-MM-DD HH:MM）：{raw!r}")
    day_obj = parse_canonical_iso_date(match.group(1))
    if day_obj is None:
        raise ValueError(f"回看时间 at 日期无效：{raw!r}")
    hour = int(match.group(2))
    minute = int(match.group(3))
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"回看时间 at 时刻超出 00:00~23:59：{raw!r}")
    return (
        datetime(day_obj.year, day_obj.month, day_obj.day, hour, minute, 0, tzinfo=SHANGHAI_TZ),
        f"{day_obj.isoformat()} {hour:02d}:{minute:02d}",
    )


# 消毒后台回看条目正文与原因：拒绝控制字符与 Unicode 换行、剥离零宽格式符、中和四类围栏标签并禁止已闭合或未闭合元数据片段
def sanitize_checkback_text(raw: object, *, field_name: str, max_chars: int, allow_empty: bool = False) -> str:
    if not isinstance(raw, str):
        raise ValueError(f"{field_name}必须是字符串。")
    if has_forbidden_line_control(raw):
        raise ValueError(f"{field_name}必须为单行文本，不能包含换行或控制字符。")
    no_cf = "".join(ch for ch in raw if unicodedata.category(ch) != "Cf")

    # 将四类潜在逃逸围栏标签统一改写为方括号惰性文本
    def _neutralize_tag(match: re.Match[str]) -> str:
        slashes = "".join("/" for ch in match.group(1) if ch in "/\uff0f")
        tag_name = re.sub(r"[-\u2010-\u2015\u2212\uff0d]", "-", match.group(2).lower())
        attrs = match.group(3) if match.group(3) is not None else (match.group(4) or "")
        attrs = attrs.replace("\uff0f", "/")
        return f"[{slashes}{tag_name}{attrs}]"

    safe = _CHECKBACK_FENCE_TAG_RE.sub(_neutralize_tag, no_cf)
    cleaned = " ".join(safe.split())
    if cleaned.startswith(("- ", "* ")):
        cleaned = cleaned[2:].strip()
    if not cleaned:
        if allow_empty:
            return ""
        raise ValueError(f"{field_name}不能为空。")
    if (
        _CHECKBACK_META_FRAGMENT_RE.search(cleaned) is not None
        or _WATCH_AT_TOKEN_RE.search(cleaned) is not None
        or _WATCH_UNTIL_RE.search(cleaned) is not None
        or _WATCH_ONCE_RE.search(cleaned) is not None
    ):
        raise ValueError(f"{field_name}不能内嵌 (at: ...)/(until: ...)/(once) 元数据片段。")
    if len(cleaned) > max_chars:
        raise ValueError(f"{field_name}长度超过上限（最多 {max_chars} 字符）。")
    return cleaned


# 校验后台回看时间窗口、消毒正文/原因并验证往返解析，返回待写入的 (带标签正文, 规范化 at 串)
def build_checkback_watch_args(
    item: str,
    *,
    at: str,
    reason: str = "",
    ref_now: datetime,
    max_horizon_days: int = MAX_CHECKBACK_HORIZON_DAYS,
) -> tuple[str, str]:
    horizon = require_positive_int(max_horizon_days, "max_horizon_days")
    due_at, canonical_at = parse_strict_checkback_at(at)
    if due_at <= ref_now:
        raise ValueError(
            f"回看时间 at（{canonical_at}）必须晚于当前时间（{ref_now.strftime('%Y-%m-%d %H:%M')}）。"
        )
    max_due = ref_now + timedelta(days=horizon)
    if due_at > max_due:
        raise ValueError(f"回看时间 at（{canonical_at}）超出允许的未来 {horizon} 天上限。")
    clean_item = sanitize_checkback_text(item, field_name="回看事项", max_chars=MAX_CHECKBACK_ITEM_CHARS)
    while clean_item.startswith(CHECKBACK_TAG):
        clean_item = clean_item[len(CHECKBACK_TAG) :].strip()
    if not clean_item:
        raise ValueError("回看事项不能为空。")
    clean_reason = sanitize_checkback_text(
        reason,
        field_name="回看原因",
        max_chars=MAX_CHECKBACK_REASON_CHARS,
        allow_empty=True,
    )
    tagged_body = (
        f"{CHECKBACK_TAG} {clean_item}（原因：{clean_reason}）"
        if clean_reason
        else f"{CHECKBACK_TAG} {clean_item}"
    )
    candidate_line = f"- {tagged_body} (at: {canonical_at}) (once)"
    if (
        extract_watch_at_datetime(candidate_line) != due_at
        or _WATCH_ONCE_RE.search(candidate_line) is None
    ):
        raise ValueError("回看条目格式校验未通过：无法唯一解析预定触发时间或 (once) 标记。")
    return tagged_body, canonical_at


# 判断 WATCH.md 单条列表行是否允许被后台回合拆掉（仅放行 [试探] 项或已到期/过期的 [回看] 项，严禁删用户常驻嘱托）
def is_retirable_watch_bullet(line: str, *, ref_now: datetime) -> bool:
    stripped = line.lstrip()
    if not stripped.startswith(("- ", "* ")):
        return False
    body = stripped[2:].strip()
    if body.startswith(TENTATIVE_TAG):
        return True
    if body.startswith(CHECKBACK_TAG):
        due_at = extract_watch_at_datetime(line)
        until_day = extract_watch_until_date(line)
        if due_at is not None and due_at <= ref_now:
            return True
        if until_day is not None and until_day < ref_now.date():
            return True
    return False


# 剥离列表符号与 [YYYY-MM-DD] 日期前缀，提取 notes.md 便签纯净正文
def clean_note_bullet_text(line: str) -> str:
    stripped = line.lstrip()
    body = stripped[2:].strip() if stripped.startswith(("- ", "* ")) else stripped
    return _NOTE_DATE_PREFIX_RE.sub("", body).strip()


# 计算单条列表行在精确删除匹配中对应的全部规范化小写键集合（供删改与前端消歧单源复用）
def bullet_exact_match_keys(line: str, body_extractor: Callable[[str], str]) -> frozenset[str]:
    keys: set[str] = set()
    stripped = line.strip()
    if stripped:
        keys.add(stripped.casefold())
    l_stripped = line.lstrip()
    if l_stripped.startswith(("- ", "* ")):
        after_bullet = l_stripped[2:].strip()
        if after_bullet:
            keys.add(after_bullet.casefold())
    body = body_extractor(line)
    if body:
        keys.add(body.casefold())
    return frozenset(keys)


# 计算 inbox.md 单条列表行参与精确匹配的小写键集合（供 Web 接口构造零碰撞 resolve_query）
def inbox_exact_match_keys(line: str) -> frozenset[str]:
    return bullet_exact_match_keys(line, clean_note_bullet_text)


# 按 1-based 编号、精确匹配或正文唯一子串定位待删除列表项（未命中、越界编号或命中多条歧义均显式报错拒绝误删）
def select_bullet_to_remove(
    bullets: Sequence[tuple[int, str]],
    query: str,
    *,
    label: str,
    body_extractor: Callable[[str], str],
) -> tuple[int, str]:
    if not isinstance(query, str) or not query.strip():
        raise ValueError(f"删除{label}时必须提供 1-based 编号或非空关键词。")
    clean_query = query.strip()
    if not bullets:
        raise ValueError(f"当前没有可删除的{label}。")

    explicit_match = _EXPLICIT_INDEX_RE.fullmatch(clean_query)
    if explicit_match is not None:
        num = int(explicit_match.group(1))
        if 1 <= num <= len(bullets):
            return bullets[num - 1]
        raise ValueError(f"{label}编号 #{num} 超出范围（当前共 {len(bullets)} 条）。")

    if clean_query.isascii() and clean_query.isdigit():
        num = int(clean_query)
        if num == 0:
            raise ValueError(f"{label}编号必须从 1 开始（当前共 {len(bullets)} 条）。")
        if 1 <= num <= len(bullets):
            return bullets[num - 1]
        if len(clean_query) <= 2:
            raise ValueError(f"{label}编号 {num} 超出范围（当前共 {len(bullets)} 条）。")

    q_lower = clean_query.casefold()
    entries_with_body = [(idx, line, body_extractor(line)) for idx, line in bullets]
    exact_matches = [
        (idx, line)
        for idx, line, _ in entries_with_body
        if q_lower in bullet_exact_match_keys(line, body_extractor)
    ]
    if len(exact_matches) == 1:
        return exact_matches[0]

    sub_matches = [
        (idx, line)
        for idx, line, body in entries_with_body
        if body and q_lower in body.casefold()
    ]
    if not sub_matches:
        raise ValueError(f"未找到匹配的{label}：{clean_query!r}（当前共 {len(bullets)} 条）。")
    if len(sub_matches) > 1:
        raise ValueError(
            f"关键词 {clean_query!r} 匹配到 {len(sub_matches)} 条{label}，存在歧义，"
            f"请提供更精确的关键词或 1-based 编号（1..{len(bullets)}）。"
        )
    return sub_matches[0]


# 按查询条件从 Markdown 文档纯文本中移除单条列表项，返回 (更新后文档文本, 被移除列表行)
def remove_markdown_bullet_text(
    existing: str,
    query: str,
    *,
    label: str,
    starter: str,
    body_extractor: Callable[[str], str],
) -> tuple[str, str]:
    lines = split_lf_lines(existing) if existing else []
    bullets = iter_markdown_bullets(lines)
    target_idx, target_line = select_bullet_to_remove(
        bullets,
        query,
        label=label,
        body_extractor=body_extractor,
    )
    kept = [line for idx, line in enumerate(lines) if idx != target_idx]
    updated = "\n".join(kept).rstrip("\n") + "\n" if kept else starter
    return updated, target_line.strip()


# 按查询条件从 WATCH.md 纯文本移除单条嘱托，返回 (更新后文本, 被移除列表行)
def remove_watch_bullet_text(existing: str, query: str) -> tuple[str, str]:
    return remove_markdown_bullet_text(
        existing,
        query,
        label="嘱托条目",
        starter=WATCH_STARTER,
        body_extractor=clean_watch_bullet_text,
    )


# 按查询条件从 notes.md 纯文本移除单条便签，返回 (更新后文本, 被移除列表行)
def remove_note_bullet_text(existing: str, query: str) -> tuple[str, str]:
    return remove_markdown_bullet_text(
        existing,
        query,
        label="值班便签",
        starter=NOTES_STARTER,
        body_extractor=clean_note_bullet_text,
    )


# 按查询条件从 inbox.md 纯文本移除单条待看，返回 (更新后文本, 被移除列表行)
def remove_inbox_bullet_text(existing: str, query: str) -> tuple[str, str]:
    return remove_markdown_bullet_text(
        existing,
        query,
        label="待看条目",
        starter=INBOX_STARTER,
        body_extractor=clean_note_bullet_text,
    )


# 按全表索引定位待拆条目并校验 [试探]/已到期[回看] 权限，返回 (更新后 WATCH 文本, 被拆条目行)
def retire_tentative_watch_text(existing: str, query: str, *, ref_now: datetime) -> tuple[str, str]:
    lines = split_lf_lines(existing) if existing else []
    bullets = iter_markdown_bullets(lines)
    target_idx, target_line = select_bullet_to_remove(
        bullets,
        query,
        label="嘱托条目",
        body_extractor=clean_watch_bullet_text,
    )
    if not is_retirable_watch_bullet(target_line, ref_now=ref_now):
        stripped_body = target_line.lstrip()[2:].strip()
        if stripped_body.startswith(CHECKBACK_TAG):
            raise ValueError(
                "安全拦截：该 `[回看]` 条目尚未到期，不能提前拆掉；仅允许拆掉 `[试探]` 条目或已到期/过期的 `[回看]` 条目。"
            )
        raise ValueError(
            "安全拦截：后台回合只能拆掉 `[试探]` 条目或已到期/过期的 `[回看]` 条目，禁止删除用户常驻嘱托。"
        )
    kept = [line for idx, line in enumerate(lines) if idx != target_idx]
    updated = "\n".join(kept).rstrip("\n") + "\n" if kept else WATCH_STARTER
    return updated, target_line.strip()


# 将规范化单行便签按正文去重后追加到 notes.md 文本，返回 (更新后文本, 目标便签行, 是否发生变更)
def append_note_text(existing: str, clean_text: str, *, ref_day: date) -> tuple[str, str, bool]:
    bullet_line = f"- [{ref_day.isoformat()}] {clean_text}"
    base_text = existing if existing.strip() else NOTES_STARTER
    for _, raw_line in iter_markdown_bullets(split_lf_lines(base_text)):
        if clean_note_bullet_text(raw_line) == clean_text:
            return base_text, raw_line.strip(), False
    updated = base_text.rstrip("\n") + "\n" + bullet_line + "\n"
    return updated, bullet_line, True


# 生成供主对话轻量指针注入的近期便签紧凑摘要（无真实列表项时返回空串，严格截断在字符上限内）
def format_notes_pointer_summary(bullets: Sequence[str], *, max_items: int = 5, max_chars: int = 400) -> str:
    item_limit = require_positive_int(max_items, "max_items")
    char_limit = require_positive_int(max_chars, "max_chars")
    if not bullets:
        return ""
    selected = bullets[-item_limit:]
    omitted = len(bullets) - len(selected)
    lines: list[str] = []
    if omitted > 0:
        lines.append(f"（仅显示最近 {len(selected)}/{len(bullets)} 条，完整见 notes.md）")
    for raw_bullet in selected:
        clean_line = " ".join(raw_bullet.strip().split())
        if clean_line:
            lines.append(clean_line)
    summary = "\n".join(lines).strip()
    if len(summary) <= char_limit:
        return summary
    if char_limit <= 1:
        return summary[:char_limit]
    return summary[: char_limit - 1].rstrip() + "…"


# 将单条待看草稿规范化并格式化为标准 inbox.md 列表行
def format_inbox_line(item: InboxItemDraft, *, ref_now: datetime) -> str:
    clean_title = " ".join(str(item.title or "").split())[:MAX_EVENT_TITLE_CHARS]
    if not clean_title:
        raise ValueError("待看条目标题不能为空。")
    clean_detail = " ".join(str(item.detail or "").split())[:600]
    clean_source = " ".join(str(item.source or "").split())[:MAX_EVENT_SOURCE_CHARS]
    clean_url = normalize_event_url(str(item.url or ""))
    stamp = ref_now.strftime("%Y-%m-%d %H:%M")
    prefix = f"- [{stamp}]" + (f" [{clean_source}]" if clean_source else "")
    line = f"{prefix} {clean_title}"
    if clean_detail:
        line += f" — {clean_detail}"
    if clean_url:
        line += f" ({clean_url})"
    return line


# 统计 inbox.md 文本中当前待看条目的数量（仅计以 '- ' 开头的有效列表项）
def count_inbox_items(text: str) -> int:
    if not text:
        return 0
    return sum(1 for ln in split_lf_lines(text) if ln.lstrip().startswith("- "))


# 将一批已格式化的待看行追加到 inbox.md 原文末尾
def append_inbox_lines_text(base_text: str, lines: Sequence[str]) -> str:
    return base_text.rstrip("\n") + "\n" + "\n".join(lines) + "\n"


# 为延迟落盘的 pending_inbox 构造带游标幂等标记的新 inbox.md 文本；若标记已存在则返回 None 避免重复追加
def build_pending_inbox_flush_text(previous: str, *, cursor: int, pending: Sequence[str]) -> str | None:
    marker = f"<!-- watch-inbox:{cursor} -->"
    if marker in previous.splitlines():
        return None
    suffix = "\n".join((marker, *pending)) + "\n"
    return previous.rstrip("\n") + "\n" + suffix


# 清理 inbox.md 文本中日期严格早于 cutoff 的待看列表行，返回 (更新后文本, 移除条数)
def prune_expired_inbox_text(text: str, *, cutoff: date) -> tuple[str, int]:
    lines = split_lf_lines(text)
    kept: list[str] = []
    removed = 0
    for line in lines:
        match = _INBOX_DATE_RE.match(line.strip())
        if match is not None:
            item_day = parse_iso_date(match.group(1))
            if item_day is not None and item_day < cutoff:
                removed += 1
                continue
        kept.append(line)
    return "\n".join(kept).rstrip("\n") + "\n", removed


# 向当日值班日志纯文本末尾追加一条带时分秒小节标题的记录
def format_day_log_append(existing: str | None, clean_entry: str, *, day_str: str, hm_str: str) -> str:
    base = existing if existing is not None else f"# 值班日志（{day_str}）\n"
    block = f"\n## {hm_str}\n{clean_entry}\n"
    return base.rstrip("\n") + "\n" + block


# 规范化订阅 URL 用于大小写无关的协议/主机去重比对
def normalize_feed_url_key(url: str) -> str:
    parts = urlsplit(url.strip())
    scheme = parts.scheme.lower()
    netloc = parts.netloc.lower()
    path = parts.path
    query = f"?{parts.query}" if parts.query else ""
    frag = f"#{parts.fragment}" if parts.fragment else ""
    return f"{scheme}://{netloc}{path}{query}{frag}"


# 严格校验 sources/feeds.json 原始字节与字段模式，返回浅拷贝后的订阅项字典列表（损坏统一抛 ValueError）
def parse_feeds_json_bytes(raw_bytes: bytes, *, ctx: str) -> list[dict[str, object]]:
    if len(raw_bytes) > MAX_FEEDS_BYTES:
        raise ValueError(f"feeds.json 大小超过上限（{MAX_FEEDS_BYTES} 字节）。")
    try:
        decoded = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"feeds.json 格式损坏（{ctx}）：{exc}") from exc
    if not isinstance(decoded, dict) or not isinstance(decoded.get("feeds"), list):
        raise ValueError("feeds.json 格式损坏：顶层必须包含 feeds 数组。")
    raw_entries: list[dict[str, object]] = []
    for idx, entry in enumerate(decoded["feeds"]):
        if not isinstance(entry, dict):
            raise ValueError(f"feeds.json 损坏：feeds[{idx}] 必须为对象。")
        name = entry.get("name")
        url = entry.get("url")
        if (
            not isinstance(name, str)
            or not name.strip()
            or any(ord(ch) < 32 or ord(ch) == 127 for ch in name)
            or not isinstance(url, str)
            or not url.strip()
            or any(ord(ch) < 32 or ord(ch) == 127 for ch in url)
        ):
            raise ValueError(f"feeds.json 损坏：feeds[{idx}] 缺少有效 name 或 url。")
        enabled = entry.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ValueError(f"feeds.json 损坏：feeds[{idx}].enabled 必须为布尔值。")
        max_items = entry.get("max_items", 10)
        if isinstance(max_items, bool) or not isinstance(max_items, int) or not (1 <= max_items <= 50):
            raise ValueError(f"feeds.json 损坏：feeds[{idx}].max_items 必须为 1..50 整数。")
        raw_entries.append(dict(entry))
    return raw_entries


# 序列化订阅源列表为 feeds.json 文本并强制校验字节体积上限
def serialize_feeds_entries(entries: Sequence[dict[str, object]]) -> str:
    serialized = json.dumps({"feeds": list(entries)}, ensure_ascii=False, indent=2) + "\n"
    if len(serialized.encode("utf-8")) > MAX_FEEDS_BYTES:
        raise ValueError(f"feeds.json 内容大小超过上限（{MAX_FEEDS_BYTES} 字节）。")
    return serialized


# 将单条已校验订阅源字典转换为不可变 FeedConfig 实例
def entry_to_feed_config(entry: dict[str, object]) -> FeedConfig:
    raw_enabled = entry.get("enabled", True)
    raw_max = entry.get("max_items", 10)
    return FeedConfig(
        name=str(entry["name"]).strip(),
        url=str(entry["url"]).strip(),
        enabled=raw_enabled if isinstance(raw_enabled, bool) else True,
        max_items=raw_max if isinstance(raw_max, int) and not isinstance(raw_max, bool) else 10,
    )


# 将已校验订阅源字典列表批量转换为 FeedConfig 列表
def entries_to_feed_configs(entries: Sequence[dict[str, object]]) -> list[FeedConfig]:
    return [entry_to_feed_config(entry) for entry in entries]


# 校验新增订阅源的名称与离线公网 URL 语法（拒绝凭据与非公网地址），返回规范化 (name, url)
def validate_new_feed(name: str, url: str) -> tuple[str, str]:
    clean_name = normalize_single_line_text(name, field_name="订阅源名称", max_chars=MAX_FEED_NAME_CHARS)
    if not isinstance(url, str) or not url.strip():
        raise ValueError("订阅源 URL 不能为空。")
    clean_url = normalize_event_url(url)
    clean_url = validate_public_url_syntax(clean_url, allow_credentials=False)
    return clean_name, clean_url


# 校验条数上限与名称/URL 去重后追加新订阅源条目，返回 (更新后条目列表, FeedConfig)
def append_feed_entry(
    entries: Sequence[dict[str, object]],
    *,
    clean_name: str,
    clean_url: str,
) -> tuple[list[dict[str, object]], FeedConfig]:
    if len(entries) >= MAX_FEEDS_COUNT:
        raise ValueError(f"RSS 订阅源数量已达上限（最多 {MAX_FEEDS_COUNT} 条）。")
    name_key = clean_name.casefold()
    url_key = normalize_feed_url_key(clean_url)
    updated = list(entries)
    for entry in updated:
        if str(entry["name"]).strip().casefold() == name_key:
            raise ValueError(f"订阅源名称已存在：{clean_name!r}")
        if normalize_feed_url_key(str(entry["url"])) == url_key:
            raise ValueError(f"订阅源 URL 已存在：{clean_url!r}")
    updated.append({"name": clean_name, "url": clean_url})
    return updated, FeedConfig(name=clean_name, url=clean_url)


# 按名称（忽略大小写）或 URL 从订阅源条目列表中移除首条匹配项，返回 (剩余条目列表, 被移除 FeedConfig)
def remove_feed_entry(
    entries: Sequence[dict[str, object]],
    query: str,
) -> tuple[list[dict[str, object]], FeedConfig]:
    query_name_key = query.casefold()
    query_url_key = normalize_feed_url_key(query) if "://" in query else ""
    kept: list[dict[str, object]] = []
    removed: dict[str, object] | None = None
    for entry in entries:
        e_name = str(entry["name"]).strip()
        e_url = str(entry["url"]).strip()
        if removed is None and (
            e_name.casefold() == query_name_key
            or e_url == query
            or (query_url_key and normalize_feed_url_key(e_url) == query_url_key)
        ):
            removed = entry
            continue
        kept.append(entry)
    if removed is None:
        raise ValueError(f"未找到匹配的 RSS 订阅源：{query!r}")
    return kept, entry_to_feed_config(removed)
