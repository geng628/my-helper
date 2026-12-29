"""Layer 3 统一观察事件存储与透明 Markdown 状态工作区（PRO-002 / PRO-004 / PRO-005 / PRO-006）。"""
from __future__ import annotations

import hashlib
import json
import os
import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from pathlib import Path
from urllib.parse import urlsplit

from personal_assistant.assistant.memory_lifecycle import extract_until_date
from personal_assistant.assistant.schedule_store import (
    parse_shanghai_datetime,
    to_shanghai_datetime,
)
from personal_assistant.shared.net_http import validate_public_url_syntax
from personal_assistant.shared.primitives import (
    SHANGHAI_TZ,
    atomic_write_text,
    now_shanghai,
    parse_iso_date,
    require_positive_int,
)

DEFAULT_EVENT_RETENTION_DAYS = 14
DEFAULT_INBOX_RETENTION_DAYS = 14
MAX_EVENT_SOURCE_CHARS = 120
MAX_EVENT_TITLE_CHARS = 300
MAX_EVENT_TEXT_CHARS = 4000
MAX_EVENT_KEY_CHARS = 256
MAX_EVENT_STATE_CHARS = 256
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

_INBOX_DATE_RE = re.compile(r"^-\s*\[(\d{4}-\d{2}-\d{2})(?:\s+\d{2}:\d{2})?\]", re.ASCII)
_EVENT_FILE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})\.jsonl$", re.ASCII)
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
_WATCH_STARTER = "# 嘱托清单（WATCH.md）\n\n<!-- 每条建议附带到期日，如：- 留意某论文更新 (until: 2026-12-31) -->\n"
_INBOX_STARTER = "# 待看列表（inbox.md）\n"
_NOTES_STARTER = "# 值班便签（notes.md）\n"

__all__ = [
    "CHECKBACK_TAG",
    "DEFAULT_EVENT_RETENTION_DAYS",
    "DEFAULT_INBOX_RETENTION_DAYS",
    "DueWatchItem",
    "FeedConfig",
    "MAX_CHECKBACK_HORIZON_DAYS",
    "MAX_FEEDS_BYTES",
    "MAX_FEEDS_COUNT",
    "MAX_NOTES_BYTES",
    "MAX_WATCH_INSTRUCTIONS_BYTES",
    "InboxItemDraft",
    "TENTATIVE_TAG",
    "WatchEvent",
    "WatchEventDraft",
    "WatchStore",
    "WatchStoreError",
    "inbox_exact_match_keys",
    "normalize_event_url",
    "parse_canonical_iso_date",
]


# 严格校验标准 YYYY-MM-DD 自然日字符串（拒绝 20261205、周历或含时间后缀，确保字典序比较与键名精确一致）
def parse_canonical_iso_date(raw: object) -> date | None:
    if not isinstance(raw, str) or _CANONICAL_ISO_DATE_RE.fullmatch(raw) is None:
        return None
    try:
        parsed = date.fromisoformat(raw)
    except ValueError:
        return None
    return parsed if parsed.isoformat() == raw else None


# 将可选 date/datetime 统一归一化为北京时间 date，防止误传 datetime 产出带时间后缀的键
def _coerce_day(day: date | None, default_now_fn: Callable[[], datetime]) -> date:
    if day is None:
        return to_shanghai_datetime(default_now_fn()).date()
    if isinstance(day, datetime):
        return to_shanghai_datetime(day).date()
    return day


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


# 从 WATCH.md 列表行中提取任意位置的 (until: YYYY-MM-DD) 截止自然日（支持与 (at: ...) / (once) 任意顺序混排）
def _extract_watch_until_date(line: str) -> date | None:
    match = _WATCH_UNTIL_RE.search(line)
    raw = match.group(1) if match is not None else extract_until_date(line)
    return parse_canonical_iso_date(raw) if raw else None


# 严格解析 (at: ...) 内部时间串（支持 YYYY-MM-DD HH:MM 或默认当日 09:00 北京时间的 YYYY-MM-DD），非法返回 None
def _parse_watch_at_value(raw: str) -> tuple[datetime, str] | None:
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
def _extract_watch_at_datetime(line: str) -> datetime | None:
    match = _WATCH_AT_TOKEN_RE.search(line)
    if match is None:
        return None
    parsed = _parse_watch_at_value(match.group(1))
    return parsed[0] if parsed is not None else None


# 剥离列表前缀与 (at: ...)/(until: ...)/(once) 元数据标签，提取干净嘱托正文
def _clean_watch_bullet_text(line: str) -> str:
    stripped = line.lstrip()
    body = stripped[2:].strip() if stripped.startswith(("- ", "* ")) else stripped
    without_meta = _WATCH_AT_TOKEN_RE.sub("", body)
    without_meta = _WATCH_UNTIL_RE.sub("", without_meta)
    without_meta = _WATCH_ONCE_RE.sub("", without_meta)
    cleaned = " ".join(without_meta.split())
    return cleaned or " ".join(body.split())


# 计算与行号无关的到期嘱托稳定去重与归档键（避免上方插行导致重复提醒或归档错行）
def _watch_due_stable_key(due_at: datetime, text: str, *, is_once: bool) -> str:
    kind = "once" if is_once else "repeat"
    digest = hashlib.sha256(f"{due_at.isoformat()}|{text}|{kind}".encode("utf-8")).hexdigest()[:12]
    return f"watch-due:{due_at.strftime('%Y-%m-%dT%H:%M')}:{digest}"


# 检查字符串是否包含禁止的控制符（C0/DEL/C1）或 Unicode 换行分隔符（\u2028/\u2029）
def _has_forbidden_line_control(raw: str) -> bool:
    return any(
        ord(ch) < 32
        or ord(ch) == 127
        or unicodedata.category(ch) == "Cc"
        or ch in ("\u2028", "\u2029")
        for ch in raw
    )


# 校验并规范化单行非空 Markdown 条目正文（禁止换行与控制字符，剥离意外前导列表符号）
def _normalize_single_line_text(raw: object, *, field_name: str, max_chars: int) -> str:
    if not isinstance(raw, str):
        raise ValueError(f"{field_name}必须是字符串。")
    if _has_forbidden_line_control(raw):
        raise ValueError(f"{field_name}必须为单行文本，不能包含换行或控制字符。")
    cleaned = " ".join(raw.split())
    if cleaned.startswith(("- ", "* ")):
        cleaned = cleaned[2:].strip()
    if not cleaned:
        raise ValueError(f"{field_name}不能为空。")
    if len(cleaned) > max_chars:
        raise ValueError(f"{field_name}长度超过上限（最多 {max_chars} 字符）。")
    return cleaned


# 规范化订阅 URL 用于大小写无关的协议/主机去重比对
def _normalize_feed_url_key(url: str) -> str:
    parts = urlsplit(url.strip())
    scheme = parts.scheme.lower()
    netloc = parts.netloc.lower()
    path = parts.path
    query = f"?{parts.query}" if parts.query else ""
    frag = f"#{parts.fragment}" if parts.fragment else ""
    return f"{scheme}://{netloc}{path}{query}{frag}"


# 遍历 Markdown 文本中所有围栏代码块之外的 - / * 列表项，返回 (0-based 行索引, 原文行) 列表
def _iter_markdown_bullets(lines: Sequence[str]) -> list[tuple[int, str]]:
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


# 剥离列表符号与 [YYYY-MM-DD] 日期前缀，提取 notes.md 便签纯净正文
def _clean_note_bullet_text(line: str) -> str:
    stripped = line.lstrip()
    body = stripped[2:].strip() if stripped.startswith(("- ", "* ")) else stripped
    return _NOTE_DATE_PREFIX_RE.sub("", body).strip()


# 严格校验后台回看时间（仅接受完整 YYYY-MM-DD HH:MM 北京时间，拒绝 C0/C1/Cf 控制符、Unicode 换行、缺省时刻与非法日历）
def _parse_strict_checkback_at(raw: object) -> tuple[datetime, str]:
    if not isinstance(raw, str):
        raise ValueError("回看时间 at 必须是 YYYY-MM-DD HH:MM 字符串。")
    if _has_forbidden_line_control(raw) or any(unicodedata.category(ch) == "Cf" for ch in raw):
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
def _sanitize_checkback_text(raw: object, *, field_name: str, max_chars: int, allow_empty: bool = False) -> str:
    if not isinstance(raw, str):
        raise ValueError(f"{field_name}必须是字符串。")
    if _has_forbidden_line_control(raw):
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


# 判断 WATCH.md 单条列表行是否允许被后台回合拆掉（仅放行 [试探] 项或已到期/过期的 [回看] 项，严禁删用户常驻嘱托）
def _is_retirable_watch_bullet(line: str, *, ref_now: datetime) -> bool:
    stripped = line.lstrip()
    if not stripped.startswith(("- ", "* ")):
        return False
    body = stripped[2:].strip()
    if body.startswith(TENTATIVE_TAG):
        return True
    if body.startswith(CHECKBACK_TAG):
        due_at = _extract_watch_at_datetime(line)
        until_day = _extract_watch_until_date(line)
        if due_at is not None and due_at <= ref_now:
            return True
        if until_day is not None and until_day < ref_now.date():
            return True
    return False


# 计算单条列表行在精确删除匹配中对应的全部规范化小写键集合（供删改与前端消歧单源复用）
def _bullet_exact_match_keys(line: str, body_extractor: Callable[[str], str]) -> frozenset[str]:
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
    return _bullet_exact_match_keys(line, _clean_note_bullet_text)


# 按 1-based 编号、精确匹配或正文唯一子串定位待删除列表项（未命中、越界编号或命中多条歧义均显式报错拒绝误删）
def _select_bullet_to_remove(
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
        if q_lower in _bullet_exact_match_keys(line, body_extractor)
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


# 将单条待看草稿规范化并格式化为标准 inbox.md 列表行
def _format_inbox_line(item: InboxItemDraft, *, ref_now: datetime) -> str:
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


# 观察状态文件或事件日志损坏异常（严格遵循 fail-loud，绝不将损坏伪装成空集）
class WatchStoreError(ValueError):
    pass


# 待提交的统一观察事件草稿（来源只输出这一种形状，不携带优先级或通道类型）
@dataclass(frozen=True)
class WatchEventDraft:
    source: str
    title: str
    text: str = ""
    url: str = ""
    state: str = ""
    key: str = ""
    at: str = ""


# 已持久化落盘的统一观察事件记录（单调递增 seq 与稳定 evt-NNNNNN 编号）
@dataclass(frozen=True)
class WatchEvent:
    seq: int
    id: str
    source: str
    at: str
    title: str
    text: str = ""
    url: str = ""
    state: str = ""
    key: str = ""

    # 转换为适合 JSONL 落盘的纯字典表示
    def to_dict(self) -> dict[str, object]:
        return {
            "seq": self.seq,
            "id": self.id,
            "source": self.source,
            "at": self.at,
            "title": self.title,
            "text": self.text,
            "url": self.url,
            "state": self.state,
            "key": self.key,
        }


# 持久化运行连续性快照（独立于诊断日志，承载游标、去重表、状态快照、JSONL 偏移与值班唤醒/复盘配额）
@dataclass(frozen=True)
class _WatchState:
    next_event_seq: int = 1
    event_cursor: int = 0
    last_state_by_source: dict[str, str] = field(default_factory=dict)
    seen_keys: dict[str, str] = field(default_factory=dict)
    jsonl_offsets: dict[str, tuple[int, int]] = field(default_factory=dict)
    daily_wakes: dict[str, int] = field(default_factory=dict)
    last_daily_review_date: str = ""
    pending_inbox: tuple[str, ...] = ()


# 按纯 LF（\n）切分 JSONL 文本，避免 str.splitlines() 将合法 JSON 字符串内的 \u2028/\u2029/\x85 撕断
def _split_jsonl_lines(text: str) -> list[str]:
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


# 校验单条磁盘 JSON 对象中的字符串字段，显式拒绝 bool/int/list/dict/None 等非字符串值
def _require_str(raw: dict[str, object], key: str, ctx: str, *, allow_empty: bool = False) -> str:
    if key not in raw:
        if allow_empty:
            return ""
        raise WatchStoreError(f"观察数据损坏（{ctx}）：缺少必填字段 {key!r}。")
    val = raw[key]
    if not isinstance(val, str):
        raise WatchStoreError(f"观察数据损坏（{ctx}）：字段 {key!r} 必须为字符串，收到 {type(val).__name__}。")
    stripped = val.strip()
    if not allow_empty and not stripped:
        raise WatchStoreError(f"观察数据损坏（{ctx}）：字段 {key!r} 不能为空。")
    return stripped


# 校验非负/正整数 JSON 字段，显式拒绝 bool 与浮点
def _require_int(raw: dict[str, object], key: str, ctx: str, *, min_value: int = 0) -> int:
    if key not in raw:
        raise WatchStoreError(f"观察数据损坏（{ctx}）：缺少必填整数字段 {key!r}。")
    val = raw[key]
    if isinstance(val, bool) or not isinstance(val, int) or val < min_value:
        raise WatchStoreError(f"观察数据损坏（{ctx}）：字段 {key!r} 必须为 >= {min_value} 的整数，收到 {val!r}。")
    return val


# 构造 (source, key) 复合去重键
def _dedupe_key(source: str, key: str) -> str:
    return f"{source}\x00{key}"


# 校验并规范化单条事件草稿，返回合法字典用于入队
def _validate_draft(draft: WatchEventDraft, *, default_now: datetime) -> dict[str, str]:
    if not isinstance(draft, WatchEventDraft):
        raise ValueError("事件草稿必须为 WatchEventDraft 实例。")
    source = " ".join(str(draft.source or "").split())[:MAX_EVENT_SOURCE_CHARS]
    title = " ".join(str(draft.title or "").split())[:MAX_EVENT_TITLE_CHARS]
    if not source:
        raise ValueError("事件 source 不能为空。")
    if not title:
        raise ValueError("事件 title 不能为空。")
    text = str(draft.text or "").strip()[:MAX_EVENT_TEXT_CHARS]
    url = normalize_event_url(str(draft.url or ""))
    state = " ".join(str(draft.state or "").split())[:MAX_EVENT_STATE_CHARS]
    key = str(draft.key or "").strip()[:MAX_EVENT_KEY_CHARS]
    if "\x00" in source or "\x00" in key:
        raise ValueError("事件 source 与 key 不能包含 NUL 字符。")
    at_dt = (
        parse_shanghai_datetime(draft.at, field_name="事件时间 at")
        if str(draft.at or "").strip()
        else to_shanghai_datetime(default_now)
    )
    return {
        "source": source,
        "title": title,
        "text": text,
        "url": url,
        "state": state,
        "key": key,
        "at": at_dt.isoformat(),
    }


# 解析单行 events/YYYY-MM-DD.jsonl 记录并严格校验全部字段
def _parse_event_line(raw_line: str, *, ctx: str) -> WatchEvent:
    try:
        decoded = json.loads(raw_line)
    except json.JSONDecodeError as exc:
        raise WatchStoreError(f"事件日志 JSON 损坏（{ctx}）：{exc}") from exc
    if not isinstance(decoded, dict):
        raise WatchStoreError(f"事件日志损坏（{ctx}）：每行必须为 JSON 对象。")
    seq = _require_int(decoded, "seq", ctx, min_value=1)
    ev_id = _require_str(decoded, "id", ctx)
    source = _require_str(decoded, "source", ctx)
    at_raw = _require_str(decoded, "at", ctx)
    title = _require_str(decoded, "title", ctx)
    text = _require_str(decoded, "text", ctx, allow_empty=True)
    url = _require_str(decoded, "url", ctx, allow_empty=True)
    state = _require_str(decoded, "state", ctx, allow_empty=True)
    key = _require_str(decoded, "key", ctx, allow_empty=True)
    try:
        canonical_at = parse_shanghai_datetime(at_raw, field_name="at").isoformat()
        canonical_url = normalize_event_url(url)
    except ValueError as exc:
        raise WatchStoreError(f"事件日志损坏（{ctx}）：{exc}") from exc
    return WatchEvent(
        seq=seq,
        id=ev_id,
        source=source,
        at=canonical_at,
        title=title,
        text=text,
        url=canonical_url,
        state=state,
        key=key,
    )


# 透明 Markdown 观察工作区与候选提交统一事件存储（单线程无锁、崩溃对账恢复、损坏 fail-loud、绝不静默丢事件）
class WatchStore:
    # 绑定数据根目录与逻辑时钟，启动时严格校验 watch_state.json 并自动对账恢复已落盘的崩溃尾部事件
    def __init__(
        self,
        data_root: Path | str,
        *,
        now_fn: Callable[[], datetime] | None = None,
        event_retention_days: int = DEFAULT_EVENT_RETENTION_DAYS,
        inbox_retention_days: int = DEFAULT_INBOX_RETENTION_DAYS,
    ) -> None:
        raw_root = Path(data_root)
        if raw_root.is_symlink():
            raise WatchStoreError(f"安全校验失败：数据目录不能为符号链接（{raw_root}）。")
        self.data_root = raw_root.resolve()
        self.watch_dir = self.data_root / "workspace" / "watch"
        self.sources_dir = self.watch_dir / "sources"
        self.events_dir = self.watch_dir / "events"
        self.log_dir = self.watch_dir / "log"
        self.archive_dir = self.watch_dir / "archive"
        self.watch_file = self.watch_dir / "WATCH.md"
        self.inbox_file = self.watch_dir / "inbox.md"
        self.notes_file = self.watch_dir / "notes.md"
        self.feeds_file = self.sources_dir / "feeds.json"
        self.state_path = self.data_root / "state" / "watch_state.json"
        self._now_fn = now_fn if now_fn is not None else now_shanghai
        self.event_retention_days = require_positive_int(event_retention_days, "event_retention_days")
        self.inbox_retention_days = require_positive_int(inbox_retention_days, "inbox_retention_days")
        self._state: _WatchState = self._load_state_from_disk()
        self._reconcile_events_tail_locked()

    # 校验状态目录与 watch_state.json 均不含符号链接（必须在 exists() 之前调用，阻断悬空符号链接绕过）
    def _assert_safe_state_path(self) -> None:
        for node in (self.data_root, self.state_path.parent, self.state_path):
            if node.is_symlink():
                raise WatchStoreError(f"安全校验失败：观察状态路径不能为符号链接（{node}）。")

    # 校验工作区内部目标路径及其所有祖先目录均不含符号链接且严格位于 watch_dir 边界内
    def _assert_safe_watch_path(self, target: Path) -> None:
        checked: list[Path] = [self.data_root, self.data_root / "workspace", self.watch_dir]
        cursor = target
        while True:
            checked.append(cursor)
            if cursor == self.data_root or cursor.parent == cursor:
                break
            cursor = cursor.parent
        for node in checked:
            if node.is_symlink():
                raise WatchStoreError(f"安全校验失败：观察路径不能为符号链接（{node}）。")
        if not target.resolve(strict=False).is_relative_to(self.watch_dir.resolve(strict=False)):
            raise WatchStoreError(f"安全校验失败：路径越出观察目录边界（{target}）。")

    # 按需初始化透明 Markdown 工作区目录与初始模板文件（绝不覆盖用户既有内容）
    def ensure_workspace(self) -> None:
        for directory in (self.watch_dir, self.sources_dir, self.events_dir, self.log_dir):
            self._assert_safe_watch_path(directory)
            directory.mkdir(parents=True, exist_ok=True)
        for path, starter in (
            (self.watch_file, _WATCH_STARTER),
            (self.inbox_file, _INBOX_STARTER),
            (self.notes_file, _NOTES_STARTER),
        ):
            self._assert_safe_watch_path(path)
            if not path.exists():
                atomic_write_text(path, starter)

    # 从磁盘读取并严格校验 watch_state.json；仅文件不存在返回初态，其余任何损坏或符号链接均抛 WatchStoreError
    def _load_state_from_disk(self) -> _WatchState:
        self._assert_safe_state_path()
        if not self.state_path.exists():
            return _WatchState()
        try:
            raw_text = self.state_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise WatchStoreError(f"无法读取观察状态文件（{self.state_path}）：{exc}") from exc
        try:
            decoded = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise WatchStoreError(f"观察状态文件 JSON 损坏（{self.state_path}）：{exc}") from exc
        ctx = str(self.state_path)
        if not isinstance(decoded, dict):
            raise WatchStoreError(f"观察状态文件损坏（{ctx}）：根节点必须为对象。")
        ver = decoded.get("version")
        if isinstance(ver, bool) or not isinstance(ver, int) or ver != 1:
            raise WatchStoreError(f"观察状态文件版本不支持（{ctx}）：version={ver!r}，仅支持 1。")
        next_seq = _require_int(decoded, "next_event_seq", ctx, min_value=1)
        cursor = _require_int(decoded, "event_cursor", ctx, min_value=0)
        if cursor >= next_seq:
            raise WatchStoreError(f"观察状态文件损坏（{ctx}）：event_cursor({cursor}) 必须小于 next_event_seq({next_seq})。")

        raw_states = decoded.get("last_state_by_source", {})
        if not isinstance(raw_states, dict):
            raise WatchStoreError(f"观察状态文件损坏（{ctx}）：last_state_by_source 必须为对象。")
        states: dict[str, str] = {}
        for k, v in raw_states.items():
            if not isinstance(k, str) or not isinstance(v, str) or not k.strip():
                raise WatchStoreError(f"观察状态文件损坏（{ctx}）：last_state_by_source 键值必须为字符串。")
            states[k] = v

        raw_seen = decoded.get("seen_keys", {})
        if not isinstance(raw_seen, dict):
            raise WatchStoreError(f"观察状态文件损坏（{ctx}）：seen_keys 必须为对象。")
        seen: dict[str, str] = {}
        for k, v in raw_seen.items():
            if not isinstance(k, str) or parse_canonical_iso_date(v) is None:
                raise WatchStoreError(f"观察状态文件损坏（{ctx}）：seen_keys[{k!r}] 日期非法：{v!r}。")
            seen[k] = v

        raw_offsets = decoded.get("jsonl_offsets", {})
        if not isinstance(raw_offsets, dict):
            raise WatchStoreError(f"观察状态文件损坏（{ctx}）：jsonl_offsets 必须为对象。")
        offsets: dict[str, tuple[int, int]] = {}
        for fname, entry in raw_offsets.items():
            if not isinstance(fname, str) or not fname.strip() or not isinstance(entry, dict):
                raise WatchStoreError(f"观察状态文件损坏（{ctx}）：jsonl_offsets[{fname!r}] 格式非法。")
            off = _require_int(entry, "offset", f"{ctx}.jsonl_offsets[{fname}]", min_value=0)
            ino = _require_int(entry, "inode", f"{ctx}.jsonl_offsets[{fname}]", min_value=0)
            offsets[fname] = (off, ino)

        raw_wakes = decoded.get("daily_wakes", {})
        if not isinstance(raw_wakes, dict):
            raise WatchStoreError(f"观察状态文件损坏（{ctx}）：daily_wakes 必须为对象。")
        wakes: dict[str, int] = {}
        for day_k, cnt in raw_wakes.items():
            if parse_canonical_iso_date(day_k) is None:
                raise WatchStoreError(f"观察状态文件损坏（{ctx}）：daily_wakes 日期键非法：{day_k!r}。")
            if isinstance(cnt, bool) or not isinstance(cnt, int) or cnt < 0:
                raise WatchStoreError(f"观察状态文件损坏（{ctx}）：daily_wakes[{day_k!r}] 必须为非负整数：{cnt!r}。")
            wakes[day_k] = cnt

        pending = decoded.get("pending_inbox", [])
        if not isinstance(pending, list) or any(
            not isinstance(line, str) or not line.startswith("- [") or line.splitlines() != [line]
            for line in pending
        ):
            raise WatchStoreError(f"观察状态文件损坏（{ctx}）：pending_inbox 必须为单行待看列表。")

        raw_review_day = decoded.get("last_daily_review_date", "")
        if not isinstance(raw_review_day, str):
            raise WatchStoreError(f"观察状态文件损坏（{ctx}）：last_daily_review_date 必须为字符串。")
        clean_review_day = raw_review_day.strip()
        if clean_review_day and parse_canonical_iso_date(clean_review_day) is None:
            raise WatchStoreError(f"观察状态文件损坏（{ctx}）：last_daily_review_date 日期非法：{clean_review_day!r}。")

        return _WatchState(
            next_event_seq=next_seq,
            event_cursor=cursor,
            last_state_by_source=states,
            seen_keys=seen,
            jsonl_offsets=offsets,
            daily_wakes=wakes,
            last_daily_review_date=clean_review_day,
            pending_inbox=tuple(pending),
        )

    # 读取并严格校验单个 events/YYYY-MM-DD.jsonl 文件内的全部事件记录（防软链与损坏 JSON）
    def _read_single_event_file(self, path: Path) -> list[WatchEvent]:
        self._assert_safe_watch_path(path)
        if not path.is_file():
            raise WatchStoreError(f"事件日志异常（非普通文件）：{path}")
        try:
            raw_text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise WatchStoreError(f"无法读取事件日志（{path}）：{exc}") from exc
        events: list[WatchEvent] = []
        for idx, raw_line in enumerate(_split_jsonl_lines(raw_text), 1):
            clean = raw_line.strip()
            if not clean:
                continue
            events.append(_parse_event_line(clean, ctx=f"{path}:{idx}"))
        return events

    # 读取并严格校验 events/*.jsonl 全部事件（重复 seq 或非目录/符号链接均 fail-loud），返回 (day_str, WatchEvent) 升序列表
    def _scan_all_events_locked(self) -> list[tuple[str, WatchEvent]]:
        self._assert_safe_watch_path(self.events_dir)
        if not self.events_dir.exists():
            return []
        if not self.events_dir.is_dir():
            raise WatchStoreError(f"事件目录异常（非目录）：{self.events_dir}")
        entries: list[tuple[str, WatchEvent]] = []
        seen_seqs: set[int] = set()
        for path in sorted(self.events_dir.iterdir()):
            match = _EVENT_FILE_RE.match(path.name)
            if match is None:
                continue
            day_str = match.group(1)
            for ev in self._read_single_event_file(path):
                if ev.seq in seen_seqs:
                    raise WatchStoreError(f"事件日志损坏（{path}）：发现重复事件序列号 seq={ev.seq}。")
                seen_seqs.add(ev.seq)
                entries.append((day_str, ev))
        entries.sort(key=lambda item: item[1].seq)
        return entries

    # 读取指定自然日（默认当日）的观察事件列表（最新优先，最多返回 limit 条；软链、非文件或坏 JSON 严格抛 WatchStoreError）
    def read_day_events(self, day: date | None = None, *, limit: int = 50) -> list[WatchEvent]:
        max_items = require_positive_int(limit, "limit")
        target_day = _coerce_day(day, self._now_fn)
        self._assert_safe_watch_path(self.events_dir)
        if not self.events_dir.exists():
            return []
        if not self.events_dir.is_dir():
            raise WatchStoreError(f"事件目录异常（非目录）：{self.events_dir}")
        day_path = self.events_dir / f"{target_day.isoformat()}.jsonl"
        self._assert_safe_watch_path(day_path)
        if not day_path.exists():
            return []
        raw_events = self._read_single_event_file(day_path)
        seen_seqs: set[int] = set()
        for ev in raw_events:
            if ev.seq in seen_seqs:
                raise WatchStoreError(f"事件日志损坏（{day_path}）：发现重复事件序列号 seq={ev.seq}。")
            seen_seqs.add(ev.seq)
        raw_events.sort(key=lambda item: item.seq, reverse=True)
        return raw_events[:max_items]

    # 启动崩溃对账：若进程在写入 events/*.jsonl 后、提交 watch_state.json 前被强杀，自动补齐尾部状态防游标死锁与丢事件
    def _reconcile_events_tail_locked(self) -> None:
        try:
            all_events = self._scan_all_events_locked()
        except WatchStoreError:
            # 保持惰性对账：事件文件自身损坏时由 read_unconsumed_events 暴露，不阻断无关模块构造
            return
        tail = [(day_str, ev) for day_str, ev in all_events if ev.seq >= self._state.next_event_seq]
        if not tail:
            return
        cand_seen = dict(self._state.seen_keys)
        cand_states = dict(self._state.last_state_by_source)
        max_seq = self._state.next_event_seq - 1
        for day_str, ev in tail:
            if ev.seq > max_seq:
                max_seq = ev.seq
            if ev.key:
                cand_seen[_dedupe_key(ev.source, ev.key)] = day_str
            if ev.state:
                cand_states[ev.source] = ev.state
        candidate = replace(
            self._state,
            next_event_seq=max_seq + 1,
            last_state_by_source=cand_states,
            seen_keys=cand_seen,
        )
        self._commit_state_locked(candidate)

    # 候选提交观察状态：先原子写入 watch_state.json，成功后再替换内存中的 _state
    def _commit_state_locked(self, candidate: _WatchState) -> None:
        self._assert_safe_state_path()
        payload = {
            "version": 1,
            "next_event_seq": candidate.next_event_seq,
            "event_cursor": candidate.event_cursor,
            "last_state_by_source": candidate.last_state_by_source,
            "seen_keys": candidate.seen_keys,
            "jsonl_offsets": {
                fname: {"offset": off, "inode": ino}
                for fname, (off, ino) in sorted(candidate.jsonl_offsets.items())
            },
            "daily_wakes": dict(sorted(candidate.daily_wakes.items())),
            "last_daily_review_date": candidate.last_daily_review_date,
            "pending_inbox": candidate.pending_inbox,
        }
        atomic_write_text(self.state_path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        self._state = candidate

    # 剔除早于保留期截止日的 seen_keys 副本，避免长期常驻后状态文件无限膨胀
    def _prune_seen_keys_map(self, seen_keys: dict[str, str], *, ref_day: date) -> dict[str, str]:
        cutoff = ref_day - timedelta(days=self.event_retention_days)
        kept: dict[str, str] = {}
        for comp_key, day_str in seen_keys.items():
            parsed = parse_iso_date(day_str)
            if parsed is not None and parsed >= cutoff:
                kept[comp_key] = day_str
        return kept

    # 剔除早于保留期截止日的 daily_wakes 历史计数，保持连续性状态文件体量有界
    def _prune_daily_wakes_map(self, daily_wakes: dict[str, int], *, ref_day: date) -> dict[str, int]:
        cutoff = ref_day - timedelta(days=self.event_retention_days)
        kept: dict[str, int] = {}
        for day_str, cnt in daily_wakes.items():
            parsed = parse_iso_date(day_str)
            if parsed is not None and parsed >= cutoff:
                kept[day_str] = cnt
        return kept

    # 返回指定自然日（默认今日北京时间）已经消耗的值班唤醒次数
    def get_daily_wake_count(self, day: date | None = None) -> int:
        ref_day = _coerce_day(day, self._now_fn)
        return self._state.daily_wakes.get(ref_day.isoformat(), 0)

    # 返回最近一次成功完成每日晚间复盘的自然日（YYYY-MM-DD 或空串）
    @property
    def last_daily_review_date(self) -> str:
        return self._state.last_daily_review_date

    # 预检 inbox.md 与祖先路径安全性（不含符号链接），供值班唤醒前预判防止先推送后写待看失败
    def validate_inbox_writable(self) -> None:
        self._assert_safe_watch_path(self.inbox_file)

    # 外发不可回滚；若上次补写后清标记失败，重试时不重复追加同一批。
    def flush_pending_inbox(self) -> None:
        pending = self._state.pending_inbox
        if not pending:
            return
        self._assert_safe_watch_path(self.inbox_file)
        previous = self.inbox_file.read_text(encoding="utf-8") if self.inbox_file.exists() else _INBOX_STARTER
        marker = f"<!-- watch-inbox:{self.event_cursor} -->"
        suffix = "\n".join((marker, *pending)) + "\n"
        if marker not in previous.splitlines():
            atomic_write_text(self.inbox_file, previous.rstrip("\n") + "\n" + suffix)
        self._commit_state_locked(replace(self._state, pending_inbox=()))

    # 原子提交单批值班结算：同步批量追加 inbox.md、推进 event_cursor 与当日唤醒计数，状态提交失败自动回滚 inbox.md
    def commit_watch_batch(
        self,
        *,
        cursor_seq: int,
        wake_day: date | None = None,
        wake_increment: int = 0,
        inbox_items: Sequence[InboxItemDraft] = (),
        defer_inbox: bool = False,
        now: datetime | None = None,
    ) -> tuple[int, int]:
        if isinstance(cursor_seq, bool) or not isinstance(cursor_seq, int) or cursor_seq < 0:
            raise ValueError(f"cursor_seq 必须为非负整数：{cursor_seq!r}")
        if isinstance(wake_increment, bool) or not isinstance(wake_increment, int) or wake_increment < 0:
            raise ValueError(f"wake_increment 必须为非负整数：{wake_increment!r}")
        ref_now = to_shanghai_datetime(now if now is not None else self._now_fn())
        ref_day = _coerce_day(wake_day, lambda: ref_now)
        day_str = ref_day.isoformat()
        self.flush_pending_inbox()
        formatted_lines = [_format_inbox_line(item, ref_now=ref_now) for item in inbox_items]
        if cursor_seq < self._state.event_cursor:
            raise ValueError(f"event_cursor 不允许回退：{cursor_seq} < {self._state.event_cursor}")
        if cursor_seq >= self._state.next_event_seq:
            raise ValueError(f"event_cursor 超出已产生事件上界：{cursor_seq} >= {self._state.next_event_seq}")
        pruned_wakes = self._prune_daily_wakes_map(self._state.daily_wakes, ref_day=ref_day)
        new_count = pruned_wakes.get(day_str, 0) + wake_increment
        if wake_increment > 0:
            pruned_wakes[day_str] = new_count
        state_changed = cursor_seq != self._state.event_cursor or pruned_wakes != self._state.daily_wakes
        if not formatted_lines and not state_changed:
            return cursor_seq, new_count

        if defer_inbox:
            self._commit_state_locked(replace(
                self._state, event_cursor=cursor_seq, daily_wakes=pruned_wakes,
                pending_inbox=tuple(formatted_lines),
            ))
            return cursor_seq, new_count

        had_inbox = False
        prev_inbox = ""
        wrote_inbox = False
        if formatted_lines:
            self._assert_safe_watch_path(self.inbox_file)
            had_inbox = self.inbox_file.exists()
            prev_inbox = self.inbox_file.read_text(encoding="utf-8") if had_inbox else ""
            base_text = prev_inbox if had_inbox else _INBOX_STARTER
            body = base_text.rstrip("\n") + "\n" + "\n".join(formatted_lines) + "\n"
            atomic_write_text(self.inbox_file, body)
            wrote_inbox = True
        try:
            if state_changed:
                candidate = replace(
                    self._state,
                    event_cursor=cursor_seq,
                    daily_wakes=pruned_wakes,
                )
                self._commit_state_locked(candidate)
        except BaseException:
            if wrote_inbox:
                try:
                    self._assert_safe_watch_path(self.inbox_file)
                    if had_inbox:
                        atomic_write_text(self.inbox_file, prev_inbox)
                    elif self.inbox_file.exists():
                        self.inbox_file.unlink()
                except (OSError, WatchStoreError):
                    pass
            raise
        return cursor_seq, new_count

    # 单调记录每日晚间复盘已完成日期（防止同日重复触发与跨日倒退）
    def mark_daily_review_done(self, day: date) -> str:
        day_str = _coerce_day(day, self._now_fn).isoformat()
        if self._state.last_daily_review_date and day_str < self._state.last_daily_review_date:
            raise ValueError(
                f"last_daily_review_date 不允许回退：{day_str} < {self._state.last_daily_review_date}"
            )
        if self._state.last_daily_review_date == day_str:
            return day_str
        self._commit_state_locked(replace(self._state, last_daily_review_date=day_str))
        return day_str

    # 返回当前观察存储使用的规范化北京时间
    def now(self) -> datetime:
        return to_shanghai_datetime(self._now_fn())

    # 返回当前已被值班消费的事件序列游标（只读快照）
    @property
    def event_cursor(self) -> int:
        return self._state.event_cursor

    # 返回下一个将分配的事件序列号（只读快照）
    @property
    def next_event_seq(self) -> int:
        return self._state.next_event_seq

    # 返回一致的只读状态摘要（供 /status 使用；若事件日志损坏则汇报 error 字段而不拖垮服务）
    def status_summary(self) -> dict[str, object]:
        today_str = to_shanghai_datetime(self._now_fn()).date().isoformat()
        cursor = self._state.event_cursor
        next_seq = self._state.next_event_seq
        today_wakes = self._state.daily_wakes.get(today_str, 0)
        last_review = self._state.last_daily_review_date
        try:
            all_events = self._scan_all_events_locked()
        except WatchStoreError as exc:
            return {
                "event_cursor": cursor,
                "next_event_seq": next_seq,
                "today_wakes": today_wakes,
                "last_daily_review_date": last_review,
                "error": str(exc),
            }
        unconsumed = sum(1 for _, ev in all_events if ev.seq > cursor)
        return {
            "event_cursor": cursor,
            "next_event_seq": next_seq,
            "unconsumed_events": unconsumed,
            "today_wakes": today_wakes,
            "last_daily_review_date": last_review,
        }

    # 提交单条事件草稿，若被 (source, key) 去重或 state 未变抑制则返回 None
    def emit(self, draft: WatchEventDraft, *, now: datetime | None = None) -> WatchEvent | None:
        emitted = self.emit_many([draft], now=now)
        return emitted[0] if emitted else None

    # 批量提交事件草稿：完成去重/状态抑制、追加当日 JSONL 并候选提交 watch_state.json（失败自动截断回滚）
    def emit_many(
        self,
        drafts: Sequence[WatchEventDraft],
        *,
        now: datetime | None = None,
        jsonl_offset: tuple[str, int, int] | None = None,
    ) -> list[WatchEvent]:
        if jsonl_offset is not None:
            fname, off, ino = jsonl_offset
            self._validate_jsonl_offset_args(fname, off, ino)
        if not drafts and jsonl_offset is None:
            return []
        ref_now = to_shanghai_datetime(now if now is not None else self._now_fn())
        ref_day = ref_now.date()
        validated = [_validate_draft(d, default_now=ref_now) for d in drafts]

        cand_seen = self._prune_seen_keys_map(self._state.seen_keys, ref_day=ref_day)
        cand_states = dict(self._state.last_state_by_source)
        cand_offsets = dict(self._state.jsonl_offsets)
        if jsonl_offset is not None:
            cand_offsets[jsonl_offset[0].strip()] = (jsonl_offset[1], jsonl_offset[2])
        next_seq = self._state.next_event_seq
        accepted: list[WatchEvent] = []

        for item in validated:
            src = item["source"]
            key = item["key"]
            state_val = item["state"]
            if key:
                comp = _dedupe_key(src, key)
                if comp in cand_seen:
                    continue
            if state_val and cand_states.get(src) == state_val:
                continue
            ev = WatchEvent(
                seq=next_seq,
                id=f"evt-{next_seq:06d}",
                source=src,
                at=item["at"],
                title=item["title"],
                text=item["text"],
                url=item["url"],
                state=state_val,
                key=key,
            )
            next_seq += 1
            if key:
                cand_seen[_dedupe_key(src, key)] = ref_day.isoformat()
            if state_val:
                cand_states[src] = state_val
            accepted.append(ev)

        if not accepted:
            if cand_offsets != self._state.jsonl_offsets:
                self._commit_state_locked(replace(self._state, jsonl_offsets=cand_offsets))
            return []

        self._assert_safe_watch_path(self.events_dir)
        self.events_dir.mkdir(parents=True, exist_ok=True)
        day_path = self.events_dir / f"{ref_day.isoformat()}.jsonl"
        self._assert_safe_watch_path(day_path)
        existed = day_path.exists()
        prev_size = day_path.stat().st_size if existed else 0
        blob = "".join(json.dumps(ev.to_dict(), ensure_ascii=False) + "\n" for ev in accepted)
        candidate = replace(
            self._state,
            next_event_seq=next_seq,
            last_state_by_source=cand_states,
            seen_keys=cand_seen,
            jsonl_offsets=cand_offsets,
        )
        try:
            with day_path.open("a", encoding="utf-8") as fh:
                fh.write(blob)
                fh.flush()
                os.fsync(fh.fileno())
            self._commit_state_locked(candidate)
        except BaseException:
            # 写事件或提交状态失败时回滚当日 JSONL 尾部，避免残留孤儿事件引发游标死锁或重复 seq 丢事件
            try:
                if existed and day_path.exists():
                    with day_path.open("r+b") as rb:
                        rb.truncate(prev_size)
                        rb.flush()
                        os.fsync(rb.fileno())
                elif not existed and day_path.exists():
                    day_path.unlink()
            except OSError:
                pass
            raise
        return accepted

    # 按序读取所有尚未被游标消费的事件（仅返回 seq > event_cursor，遇到损坏日志或重复 seq 立即 fail-loud）
    def read_unconsumed_events(self, *, limit: int = 100) -> list[WatchEvent]:
        max_items = require_positive_int(limit, "limit")
        cursor = self._state.event_cursor
        all_events = self._scan_all_events_locked()
        return [ev for _, ev in all_events if ev.seq > cursor][:max_items]

    # 校验 JSONL 文件名与 (offset, inode) 参数合法性
    @staticmethod
    def _validate_jsonl_offset_args(filename: str, offset: int, inode: int) -> str:
        clean_name = str(filename or "").strip()
        if not clean_name or "/" in clean_name or "\\" in clean_name or clean_name in {".", ".."}:
            raise ValueError(f"非法 jsonl 文件名：{filename!r}")
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ValueError(f"offset 必须为非负整数：{offset!r}")
        if isinstance(inode, bool) or not isinstance(inode, int) or inode < 0:
            raise ValueError(f"inode 必须为非负整数：{inode!r}")
        return clean_name

    # 读取指定 sources/*.jsonl 文件的上次消费 (offset, inode) 游标
    def get_jsonl_offset(self, filename: str) -> tuple[int, int]:
        return self._state.jsonl_offsets.get(filename, (0, 0))

    # 候选提交指定 sources/*.jsonl 文件的最新 (offset, inode) 消费游标
    def set_jsonl_offset(self, filename: str, *, offset: int, inode: int) -> None:
        clean_name = self._validate_jsonl_offset_args(filename, offset, inode)
        if self._state.jsonl_offsets.get(clean_name) == (offset, inode):
            return
        next_offsets = dict(self._state.jsonl_offsets)
        next_offsets[clean_name] = (offset, inode)
        self._commit_state_locked(replace(self._state, jsonl_offsets=next_offsets))

    # 读取透明 Markdown 状态文件（WATCH.md / inbox.md / notes.md / day_log），先查软链再校验普通文件并统一封装读取异常
    def _read_markdown_file(self, path: Path) -> str:
        self._assert_safe_watch_path(path)
        try:
            exists = path.exists()
        except OSError as exc:
            raise WatchStoreError(f"无法访问观察文件（{path}）：{exc}") from exc
        if not exists:
            return ""
        if not path.is_file():
            raise WatchStoreError(f"观察文件异常（非普通文件）：{path}")
        try:
            return path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise WatchStoreError(f"无法读取观察文件（{path}）：{exc}") from exc

    # 读取 WATCH.md 嘱托正文
    def read_watch_instructions(self) -> str:
        return self._read_markdown_file(self.watch_file)

    # 校验防软链与 64KB 大小上限后原子覆盖写入 WATCH.md 嘱托正文
    def write_watch_instructions(self, content: str) -> str:
        if not isinstance(content, str):
            raise ValueError("WATCH.md 内容必须是字符串。")
        if "\x00" in content:
            raise ValueError("WATCH.md 内容不能包含 NUL 字符。")
        normalized = content.replace("\r\n", "\n").replace("\r", "\n")
        if normalized and not normalized.endswith("\n"):
            normalized += "\n"
        if len(normalized.encode("utf-8")) > MAX_WATCH_INSTRUCTIONS_BYTES:
            raise ValueError(f"WATCH.md 内容大小超过上限（{MAX_WATCH_INSTRUCTIONS_BYTES} 字节）。")
        self._assert_safe_watch_path(self.watch_dir)
        self.watch_dir.mkdir(parents=True, exist_ok=True)
        self._assert_safe_watch_path(self.watch_file)
        if self.watch_file.exists() and not self.watch_file.is_file():
            raise WatchStoreError(f"WATCH.md 不是普通文件：{self.watch_file}")
        atomic_write_text(self.watch_file, normalized)
        return normalized

    # 读取 inbox.md 待看正文
    def read_inbox(self) -> str:
        return self._read_markdown_file(self.inbox_file)

    # 统计 inbox.md 中当前待看条目的数量（仅计以 '- ' 开头的有效列表项，防软链）
    def pending_inbox_count(self) -> int:
        text = self._read_markdown_file(self.inbox_file)
        if not text:
            return 0
        return sum(1 for ln in _split_jsonl_lines(text) if ln.lstrip().startswith("- "))

    # 读取 notes.md 便签正文
    def read_notes(self) -> str:
        return self._read_markdown_file(self.notes_file)

    # 校验防软链与 32KB 上限后原子覆盖写入 notes.md 值班便签正文
    def write_notes(self, content: str) -> str:
        if not isinstance(content, str):
            raise ValueError("notes.md 内容必须是字符串。")
        if "\x00" in content:
            raise ValueError("notes.md 内容不能包含 NUL 字符。")
        normalized = content.replace("\r\n", "\n").replace("\r", "\n")
        if normalized and not normalized.endswith("\n"):
            normalized += "\n"
        if len(normalized.encode("utf-8")) > MAX_NOTES_BYTES:
            raise ValueError(f"notes.md 内容大小超过上限（{MAX_NOTES_BYTES} 字节）。")
        self._assert_safe_watch_path(self.watch_dir)
        self.watch_dir.mkdir(parents=True, exist_ok=True)
        self._assert_safe_watch_path(self.notes_file)
        if self.notes_file.exists() and not self.notes_file.is_file():
            raise WatchStoreError(f"notes.md 不是普通文件：{self.notes_file}")
        atomic_write_text(self.notes_file, normalized)
        return normalized

    # 返回 WATCH.md 中全部有效（非代码块）嘱托列表行
    def list_watch_items(self) -> list[str]:
        text = self.read_watch_instructions()
        if not text:
            return []
        return [line.strip() for _, line in _iter_markdown_bullets(_split_jsonl_lines(text))]

    # 扫描 WATCH.md 任意小节下已到点的 (at: YYYY-MM-DD[ HH:MM]) 嘱托（排除已过 until 日期、畸形时间与代码块）
    def find_due_watches(self, now: datetime | None = None) -> list[DueWatchItem]:
        ref_now = to_shanghai_datetime(now if now is not None else self._now_fn())
        ref_day = ref_now.date()
        self._assert_safe_watch_path(self.watch_file)
        if not self.watch_file.exists():
            return []
        if not self.watch_file.is_file():
            raise WatchStoreError(f"WATCH.md 不是普通文件：{self.watch_file}")
        lines = _split_jsonl_lines(self.watch_file.read_text(encoding="utf-8"))
        due_items: list[DueWatchItem] = []
        for idx, line in _iter_markdown_bullets(lines):
            until_day = _extract_watch_until_date(line)
            if until_day is not None and until_day < ref_day:
                continue
            due_at = _extract_watch_at_datetime(line)
            if due_at is None or due_at > ref_now:
                continue
            is_once = _WATCH_ONCE_RE.search(line) is not None
            clean_text = _clean_watch_bullet_text(line)
            stable_key = _watch_due_stable_key(due_at, clean_text, is_once=is_once)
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

    # 将已成功消费触发的 (once) 嘱托行原子移入 archive/watch-YYYY-MM.md（仅归档明确带 (once) 的匹配行，其余原文不动）
    def archive_once_watches(
        self,
        keys_or_lines: Sequence[str],
        *,
        today: date | None = None,
    ) -> int:
        targets = {str(item).strip() for item in keys_or_lines if isinstance(item, str) and item.strip()}
        if not targets:
            return 0
        ref_day = _coerce_day(today, self._now_fn)
        self._assert_safe_watch_path(self.watch_file)
        if not self.watch_file.exists():
            return 0
        if not self.watch_file.is_file():
            raise WatchStoreError(f"WATCH.md 不是普通文件：{self.watch_file}")
        lines = _split_jsonl_lines(self.watch_file.read_text(encoding="utf-8"))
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
                    due_at = _extract_watch_at_datetime(line)
                    if due_at is not None:
                        key = _watch_due_stable_key(due_at, _clean_watch_bullet_text(line), is_once=True)
                        matched = key in targets
            if matched:
                archived.append(line)
            else:
                kept.append(line)
        if not archived:
            return 0
        archive_path = self.archive_dir / f"watch-{ref_day.strftime('%Y-%m')}.md"
        self._assert_safe_watch_path(self.archive_dir)
        self._assert_safe_watch_path(archive_path)
        if archive_path.exists() and not archive_path.is_file():
            raise WatchStoreError(f"归档路径不是普通文件：{archive_path}")
        existing_archive = (
            archive_path.read_text(encoding="utf-8")
            if archive_path.exists()
            else f"# 一次性嘱托归档（{ref_day.strftime('%Y-%m')}）\n"
        )
        archived_block = f"\n## 归档于 {ref_day.isoformat()}\n" + "\n".join(archived) + "\n"
        atomic_write_text(archive_path, existing_archive.rstrip("\n") + "\n" + archived_block)
        atomic_write_text(self.watch_file, "\n".join(kept).rstrip("\n") + "\n")
        return len(archived)

    # 校验格式与大小上限后向 WATCH.md 追加一条嘱托（支持 until/at/once 参数，精确重复保持幂等不复写）
    def add_watch_item(
        self,
        item: str,
        *,
        until: str = "",
        at: str = "",
        once: bool = False,
    ) -> str:
        clean_item = _normalize_single_line_text(item, field_name="嘱托内容", max_chars=MAX_WATCH_ITEM_CHARS)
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
            parsed_at = _parse_watch_at_value(clean_at)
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
        bullet_line = " ".join(parts)

        existing = self.read_watch_instructions()
        base_text = existing if existing.strip() else _WATCH_STARTER
        existing_bullets = [line.strip() for _, line in _iter_markdown_bullets(_split_jsonl_lines(base_text))]
        if bullet_line in existing_bullets:
            return bullet_line
        updated = base_text.rstrip("\n") + "\n" + bullet_line + "\n"
        self.write_watch_instructions(updated)
        return bullet_line

    # 按 1-based 编号或唯一子串从 WATCH.md 删除单条嘱托并原子落盘（歧义或未找到则报错）
    def remove_watch_item(self, query: str) -> str:
        existing = self.read_watch_instructions()
        lines = _split_jsonl_lines(existing) if existing else []
        bullets = _iter_markdown_bullets(lines)
        target_idx, target_line = _select_bullet_to_remove(
            bullets,
            query,
            label="嘱托条目",
            body_extractor=_clean_watch_bullet_text,
        )
        kept = [line for idx, line in enumerate(lines) if idx != target_idx]
        updated = "\n".join(kept).rstrip("\n") + "\n" if kept else _WATCH_STARTER
        self.write_watch_instructions(updated)
        return target_line.strip()

    # 供后台唤醒/每日复盘使用的受限未来回看写入：严格未来时间窗口（<=max_horizon_days）、单行围栏消毒、强制 [回看] + (once) 且绝不覆盖用户既有嘱托
    def add_checkback_watch(
        self,
        item: str,
        *,
        at: str,
        reason: str = "",
        now: datetime | None = None,
        max_horizon_days: int = MAX_CHECKBACK_HORIZON_DAYS,
    ) -> str:
        horizon = require_positive_int(max_horizon_days, "max_horizon_days")
        ref_now = to_shanghai_datetime(now if now is not None else self._now_fn())
        due_at, canonical_at = _parse_strict_checkback_at(at)
        if due_at <= ref_now:
            raise ValueError(
                f"回看时间 at（{canonical_at}）必须晚于当前时间（{ref_now.strftime('%Y-%m-%d %H:%M')}）。"
            )
        max_due = ref_now + timedelta(days=horizon)
        if due_at > max_due:
            raise ValueError(f"回看时间 at（{canonical_at}）超出允许的未来 {horizon} 天上限。")
        clean_item = _sanitize_checkback_text(item, field_name="回看事项", max_chars=MAX_CHECKBACK_ITEM_CHARS)
        while clean_item.startswith(CHECKBACK_TAG):
            clean_item = clean_item[len(CHECKBACK_TAG) :].strip()
        if not clean_item:
            raise ValueError("回看事项不能为空。")
        clean_reason = _sanitize_checkback_text(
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
            _extract_watch_at_datetime(candidate_line) != due_at
            or _WATCH_ONCE_RE.search(candidate_line) is None
        ):
            raise ValueError("回看条目格式校验未通过：无法唯一解析预定触发时间或 (once) 标记。")
        return self.add_watch_item(tagged_body, at=canonical_at, once=True)

    # 供后台回合受限拆掉 [试探] 项或已到期/过期的 [回看] 项：按全表索引定位后再校验标签，严禁误删用户常驻嘱托
    def retire_tentative_watch(self, query: str, *, now: datetime | None = None) -> str:
        ref_now = to_shanghai_datetime(now if now is not None else self._now_fn())
        existing = self.read_watch_instructions()
        lines = _split_jsonl_lines(existing) if existing else []
        bullets = _iter_markdown_bullets(lines)
        target_idx, target_line = _select_bullet_to_remove(
            bullets,
            query,
            label="嘱托条目",
            body_extractor=_clean_watch_bullet_text,
        )
        if not _is_retirable_watch_bullet(target_line, ref_now=ref_now):
            stripped_body = target_line.lstrip()[2:].strip()
            if stripped_body.startswith(CHECKBACK_TAG):
                raise ValueError(
                    "安全拦截：该 `[回看]` 条目尚未到期，不能提前拆掉；仅允许拆掉 `[试探]` 条目或已到期/过期的 `[回看]` 条目。"
                )
            raise ValueError(
                "安全拦截：后台回合只能拆掉 `[试探]` 条目或已到期/过期的 `[回看]` 条目，禁止删除用户常驻嘱托。"
            )
        kept = [line for idx, line in enumerate(lines) if idx != target_idx]
        updated = "\n".join(kept).rstrip("\n") + "\n" if kept else _WATCH_STARTER
        self.write_watch_instructions(updated)
        return target_line.strip()

    # 返回 notes.md 中全部有效（非代码块）便签列表行
    def list_notes(self) -> list[str]:
        text = self.read_notes()
        if not text:
            return []
        return [line.strip() for _, line in _iter_markdown_bullets(_split_jsonl_lines(text))]

    # 向 notes.md 追加一条规范化单行便签（自动附北京时间日期前缀、正文去重并受 32KB 上限保护）
    def add_note(self, text: str, *, now: datetime | None = None) -> str:
        clean_text = _normalize_single_line_text(text, field_name="便签内容", max_chars=MAX_NOTE_ITEM_CHARS)
        ref_day = to_shanghai_datetime(now if now is not None else self._now_fn()).date()
        bullet_line = f"- [{ref_day.isoformat()}] {clean_text}"

        existing = self.read_notes()
        base_text = existing if existing.strip() else _NOTES_STARTER
        for _, raw_line in _iter_markdown_bullets(_split_jsonl_lines(base_text)):
            if _clean_note_bullet_text(raw_line) == clean_text:
                return raw_line.strip()
        updated = base_text.rstrip("\n") + "\n" + bullet_line + "\n"
        self.write_notes(updated)
        return bullet_line

    # 按 1-based 编号或唯一子串从 notes.md 删除单条便签并原子落盘（歧义或未找到则报错）
    def remove_note(self, query: str) -> str:
        existing = self.read_notes()
        lines = _split_jsonl_lines(existing) if existing else []
        bullets = _iter_markdown_bullets(lines)
        target_idx, target_line = _select_bullet_to_remove(
            bullets,
            query,
            label="值班便签",
            body_extractor=_clean_note_bullet_text,
        )
        kept = [line for idx, line in enumerate(lines) if idx != target_idx]
        updated = "\n".join(kept).rstrip("\n") + "\n" if kept else _NOTES_STARTER
        self.write_notes(updated)
        return target_line.strip()

    # 清空 notes.md 中全部便签条目并重置为标准标题头，返回清理条数
    def clear_notes(self) -> int:
        count = len(self.list_notes())
        self.write_notes(_NOTES_STARTER)
        return count

    # 生成供主对话轻量指针注入的近期便签紧凑摘要（无真实列表项时返回空串，绝不放大上下文）
    def notes_pointer_summary(self, max_items: int = 5, max_chars: int = 400) -> str:
        item_limit = require_positive_int(max_items, "max_items")
        char_limit = require_positive_int(max_chars, "max_chars")
        bullets = self.list_notes()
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

    # 读取并严格校验 sources/feeds.json 中的原始订阅项列表（不存在返回空，软链或损坏 JSON 严格 fail-loud）
    def _load_feeds_raw(self) -> list[dict[str, object]]:
        self._assert_safe_watch_path(self.sources_dir)
        self._assert_safe_watch_path(self.feeds_file)
        if not self.feeds_file.exists():
            return []
        if not self.feeds_file.is_file():
            raise WatchStoreError(f"feeds.json 不是普通文件：{self.feeds_file}")
        try:
            raw_bytes = self.feeds_file.read_bytes()
        except OSError as exc:
            raise WatchStoreError(f"无法读取 feeds.json（{self.feeds_file}）：{exc}") from exc
        if len(raw_bytes) > MAX_FEEDS_BYTES:
            raise WatchStoreError(f"feeds.json 大小超过上限（{MAX_FEEDS_BYTES} 字节）。")
        try:
            decoded = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise WatchStoreError(f"feeds.json 格式损坏（{self.feeds_file}）：{exc}") from exc
        if not isinstance(decoded, dict) or not isinstance(decoded.get("feeds"), list):
            raise WatchStoreError("feeds.json 格式损坏：顶层必须包含 feeds 数组。")
        raw_entries: list[dict[str, object]] = []
        for idx, entry in enumerate(decoded["feeds"]):
            if not isinstance(entry, dict):
                raise WatchStoreError(f"feeds.json 损坏：feeds[{idx}] 必须为对象。")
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
                raise WatchStoreError(f"feeds.json 损坏：feeds[{idx}] 缺少有效 name 或 url。")
            enabled = entry.get("enabled", True)
            if not isinstance(enabled, bool):
                raise WatchStoreError(f"feeds.json 损坏：feeds[{idx}].enabled 必须为布尔值。")
            max_items = entry.get("max_items", 10)
            if isinstance(max_items, bool) or not isinstance(max_items, int) or not (1 <= max_items <= 50):
                raise WatchStoreError(f"feeds.json 损坏：feeds[{idx}].max_items 必须为 1..50 整数。")
            raw_entries.append(dict(entry))
        return raw_entries

    # 校验路径安全与大小上限后以 0644 权限原子落盘 sources/feeds.json
    def _write_feeds_raw(self, entries: Sequence[dict[str, object]]) -> None:
        serialized = json.dumps({"feeds": list(entries)}, ensure_ascii=False, indent=2) + "\n"
        if len(serialized.encode("utf-8")) > MAX_FEEDS_BYTES:
            raise ValueError(f"feeds.json 内容大小超过上限（{MAX_FEEDS_BYTES} 字节）。")
        self._assert_safe_watch_path(self.sources_dir)
        self.sources_dir.mkdir(parents=True, exist_ok=True)
        self._assert_safe_watch_path(self.feeds_file)
        if self.feeds_file.exists() and not self.feeds_file.is_file():
            raise WatchStoreError(f"feeds.json 不是普通文件：{self.feeds_file}")
        atomic_write_text(self.feeds_file, serialized, mode=0o644)

    # 解析并返回 sources/feeds.json 中的全部 RSS/Atom 订阅源配置列表
    def list_feeds(self) -> list[FeedConfig]:
        entries = self._load_feeds_raw()
        result: list[FeedConfig] = []
        for entry in entries:
            raw_enabled = entry.get("enabled", True)
            raw_max = entry.get("max_items", 10)
            result.append(
                FeedConfig(
                    name=str(entry["name"]).strip(),
                    url=str(entry["url"]).strip(),
                    enabled=raw_enabled if isinstance(raw_enabled, bool) else True,
                    max_items=raw_max if isinstance(raw_max, int) and not isinstance(raw_max, bool) else 10,
                )
            )
        return result

    # 校验名称、离线 SSRF/凭据 URL 合法性与去重后原子新增一条 RSS 订阅源至 sources/feeds.json
    def add_feed(self, name: str, url: str) -> FeedConfig:
        clean_name = _normalize_single_line_text(name, field_name="订阅源名称", max_chars=MAX_FEED_NAME_CHARS)
        if not isinstance(url, str) or not url.strip():
            raise ValueError("订阅源 URL 不能为空。")
        clean_url = normalize_event_url(url)
        clean_url = validate_public_url_syntax(clean_url, allow_credentials=False)
        entries = self._load_feeds_raw()
        if len(entries) >= MAX_FEEDS_COUNT:
            raise ValueError(f"RSS 订阅源数量已达上限（最多 {MAX_FEEDS_COUNT} 条）。")
        name_key = clean_name.casefold()
        url_key = _normalize_feed_url_key(clean_url)
        for entry in entries:
            if str(entry["name"]).strip().casefold() == name_key:
                raise ValueError(f"订阅源名称已存在：{clean_name!r}")
            if _normalize_feed_url_key(str(entry["url"])) == url_key:
                raise ValueError(f"订阅源 URL 已存在：{clean_url!r}")
        entries.append({"name": clean_name, "url": clean_url})
        self._write_feeds_raw(entries)
        return FeedConfig(name=clean_name, url=clean_url)

    # 按名称（忽略大小写）或 URL 从 sources/feeds.json 移除匹配订阅源并原子落盘
    def remove_feed(self, name_or_url: str) -> FeedConfig:
        if not isinstance(name_or_url, str) or not name_or_url.strip():
            raise ValueError("删除订阅源时必须提供名称或 URL。")
        query = name_or_url.strip()
        query_name_key = query.casefold()
        query_url_key = _normalize_feed_url_key(query) if "://" in query else ""
        entries = self._load_feeds_raw()
        kept: list[dict[str, object]] = []
        removed: dict[str, object] | None = None
        for entry in entries:
            e_name = str(entry["name"]).strip()
            e_url = str(entry["url"]).strip()
            if removed is None and (
                e_name.casefold() == query_name_key
                or e_url == query
                or (query_url_key and _normalize_feed_url_key(e_url) == query_url_key)
            ):
                removed = entry
                continue
            kept.append(entry)
        if removed is None:
            raise ValueError(f"未找到匹配的 RSS 订阅源：{query!r}")
        self._write_feeds_raw(kept)
        raw_enabled = removed.get("enabled", True)
        raw_max = removed.get("max_items", 10)
        return FeedConfig(
            name=str(removed["name"]).strip(),
            url=str(removed["url"]).strip(),
            enabled=raw_enabled if isinstance(raw_enabled, bool) else True,
            max_items=raw_max if isinstance(raw_max, int) and not isinstance(raw_max, bool) else 10,
        )

    # 读取指定日期（默认当日）的值班流水日志 log/YYYY-MM-DD.md（先校验日志目录非软链且为目录）
    def read_day_log(self, day: date | None = None) -> str:
        target_day = _coerce_day(day, self._now_fn)
        self._assert_safe_watch_path(self.log_dir)
        if self.log_dir.exists() and not self.log_dir.is_dir():
            raise WatchStoreError(f"值班日志目录异常（非目录）：{self.log_dir}")
        return self._read_markdown_file(self.log_dir / f"{target_day.isoformat()}.md")

    # 返回 inbox.md 中全部有效（非代码块）待看列表行
    def list_inbox_items(self) -> list[str]:
        text = self.read_inbox()
        if not text:
            return []
        return [line.strip() for _, line in _iter_markdown_bullets(_split_jsonl_lines(text))]

    # 按 1-based 编号或唯一子串从 inbox.md 移除已处理/放下的单条待看并原子落盘（歧义、越界或软链均拒绝）
    def remove_inbox_item(self, query: str) -> str:
        self._assert_safe_watch_path(self.inbox_file)
        if self.inbox_file.exists() and not self.inbox_file.is_file():
            raise WatchStoreError(f"inbox.md 不是普通文件：{self.inbox_file}")
        existing = self.read_inbox()
        lines = _split_jsonl_lines(existing) if existing else []
        bullets = _iter_markdown_bullets(lines)
        target_idx, target_line = _select_bullet_to_remove(
            bullets,
            query,
            label="待看条目",
            body_extractor=_clean_note_bullet_text,
        )
        kept = [line for idx, line in enumerate(lines) if idx != target_idx]
        updated = "\n".join(kept).rstrip("\n") + "\n" if kept else _INBOX_STARTER
        self._assert_safe_watch_path(self.watch_dir)
        self.watch_dir.mkdir(parents=True, exist_ok=True)
        self._assert_safe_watch_path(self.inbox_file)
        atomic_write_text(self.inbox_file, updated)
        return target_line.strip()

    # 向 inbox.md 追加一条带时间戳的待看条目（超上限唤醒或暂缓事项落盘于此，供 /inbox 查阅）
    def append_inbox(
        self,
        title: str,
        *,
        detail: str = "",
        source: str = "",
        url: str = "",
        now: datetime | None = None,
    ) -> str:
        ref_now = to_shanghai_datetime(now if now is not None else self._now_fn())
        line = _format_inbox_line(
            InboxItemDraft(title=title, detail=detail, source=source, url=url),
            ref_now=ref_now,
        )
        self._assert_safe_watch_path(self.inbox_file)
        existing = self.inbox_file.read_text(encoding="utf-8") if self.inbox_file.exists() else _INBOX_STARTER
        body = existing.rstrip("\n") + "\n" + line + "\n"
        atomic_write_text(self.inbox_file, body)
        return line

    # 自动清理 inbox.md 中超过保留期（默认 14 天）的历史待看条目，返回移除条数（PRO-006）
    def prune_expired_inbox(self, *, today: date | None = None) -> int:
        ref_day = today if today is not None else to_shanghai_datetime(self._now_fn()).date()
        cutoff = ref_day - timedelta(days=self.inbox_retention_days)
        self._assert_safe_watch_path(self.inbox_file)
        if not self.inbox_file.exists():
            return 0
        lines = _split_jsonl_lines(self.inbox_file.read_text(encoding="utf-8"))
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
        if removed > 0:
            atomic_write_text(self.inbox_file, "\n".join(kept).rstrip("\n") + "\n")
        return removed

    # 将 WATCH.md 中已过期的列表项嘱托（跳过标题与代码块，仅处理 - / * 列表项）归档至 archive/YYYY-MM.md（PRO-006）
    def archive_expired_watches(self, *, today: date | None = None) -> int:
        ref_day = today if today is not None else to_shanghai_datetime(self._now_fn()).date()
        self._assert_safe_watch_path(self.watch_file)
        if not self.watch_file.exists():
            return 0
        lines = _split_jsonl_lines(self.watch_file.read_text(encoding="utf-8"))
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
                until_day = _extract_watch_until_date(line)
                if until_day is not None and until_day < ref_day:
                    expired.append(line)
                    continue
            kept.append(line)
        if not expired:
            return 0
        archive_path = self.archive_dir / f"{ref_day.strftime('%Y-%m')}.md"
        self._assert_safe_watch_path(archive_path)
        existing_archive = (
            archive_path.read_text(encoding="utf-8")
            if archive_path.exists()
            else f"# 过期嘱托归档（{ref_day.strftime('%Y-%m')}）\n"
        )
        archived_block = f"\n## 归档于 {ref_day.isoformat()}\n" + "\n".join(expired) + "\n"
        atomic_write_text(archive_path, existing_archive.rstrip("\n") + "\n" + archived_block)
        atomic_write_text(self.watch_file, "\n".join(kept).rstrip("\n") + "\n")
        return len(expired)

    # 向当日 watch/log/YYYY-MM-DD.md 追加一条可读值班判断记录（PRO-005）
    def append_log(self, entry: str, *, now: datetime | None = None) -> Path:
        clean = str(entry or "").strip()
        if not clean:
            raise ValueError("值班日志记录不能为空。")
        ref_now = to_shanghai_datetime(now if now is not None else self._now_fn())
        day_str = ref_now.date().isoformat()
        hm_str = ref_now.strftime("%H:%M:%S")
        log_path = self.log_dir / f"{day_str}.md"
        self._assert_safe_watch_path(log_path)
        existing = log_path.read_text(encoding="utf-8") if log_path.exists() else f"# 值班日志（{day_str}）\n"
        block = f"\n## {hm_str}\n{clean}\n"
        atomic_write_text(log_path, existing.rstrip("\n") + "\n" + block)
        return log_path

    # 滚动清理早于保留期的按日事件日志文件与过期 seen_keys，返回删除的文件数量
    def prune_old_events(self, *, today: date | None = None) -> int:
        ref_day = today if today is not None else to_shanghai_datetime(self._now_fn()).date()
        cutoff = ref_day - timedelta(days=self.event_retention_days)
        removed_files = 0
        self._assert_safe_watch_path(self.events_dir)
        if self.events_dir.exists():
            if not self.events_dir.is_dir():
                raise WatchStoreError(f"事件目录异常（非目录）：{self.events_dir}")
            for path in sorted(self.events_dir.iterdir()):
                match = _EVENT_FILE_RE.match(path.name)
                if match is None:
                    continue
                self._assert_safe_watch_path(path)
                if not path.is_file():
                    continue
                file_day = parse_iso_date(match.group(1))
                if file_day is not None and file_day < cutoff:
                    path.unlink()
                    removed_files += 1
        pruned_seen = self._prune_seen_keys_map(self._state.seen_keys, ref_day=ref_day)
        if pruned_seen != self._state.seen_keys:
            self._commit_state_locked(replace(self._state, seen_keys=pruned_seen))
        return removed_files
