"""Layer 3 统一观察事件存储与透明 Markdown 状态工作区（PRO-002 / PRO-004 / PRO-005 / PRO-006）。"""
from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from pathlib import Path

from personal_assistant.assistant import watch_docs as _docs
from personal_assistant.assistant.schedule_store import parse_shanghai_datetime, to_shanghai_datetime
from personal_assistant.assistant.watch_docs import (
    CHECKBACK_TAG,
    MAX_CHECKBACK_HORIZON_DAYS,
    MAX_CHECKBACK_ITEM_CHARS,
    MAX_CHECKBACK_REASON_CHARS,
    MAX_EVENT_SOURCE_CHARS,
    MAX_EVENT_TITLE_CHARS,
    MAX_EVENT_URL_CHARS,
    MAX_FEED_NAME_CHARS,
    MAX_FEEDS_BYTES,
    MAX_FEEDS_COUNT,
    MAX_NOTE_ITEM_CHARS,
    MAX_NOTES_BYTES,
    MAX_WATCH_INSTRUCTIONS_BYTES,
    MAX_WATCH_ITEM_CHARS,
    TENTATIVE_TAG,
    DueWatchItem,
    FeedConfig,
    InboxItemDraft,
    inbox_exact_match_keys,
    normalize_event_url,
    parse_canonical_iso_date,
)
from personal_assistant.shared.primitives import (
    atomic_write_text,
    now_shanghai,
    parse_iso_date,
    require_positive_int,
)

DEFAULT_EVENT_RETENTION_DAYS = 14
DEFAULT_INBOX_RETENTION_DAYS = 14
MAX_EVENT_TEXT_CHARS = 4000
MAX_EVENT_KEY_CHARS = 256
MAX_EVENT_STATE_CHARS = 256

_EVENT_FILE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})\.jsonl$", re.ASCII)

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


# 将可选 date/datetime 统一归一化为北京时间 date，防止误传 datetime 产出带时间后缀的键
def _coerce_day(day: date | None, default_now_fn: Callable[[], datetime]) -> date:
    if day is None:
        return to_shanghai_datetime(default_now_fn()).date()
    if isinstance(day, datetime):
        return to_shanghai_datetime(day).date()
    return day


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
            "seq": self.seq, "id": self.id, "source": self.source, "at": self.at,
            "title": self.title, "text": self.text, "url": self.url, "state": self.state, "key": self.key,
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


# 校验可选 JSON 对象映射字段（缺省为空字典，非 dict 立即 fail-loud）
def _require_dict(raw: dict[str, object], key: str, ctx: str) -> dict[object, object]:
    val = raw.get(key, {})
    if not isinstance(val, dict):
        raise WatchStoreError(f"观察状态文件损坏（{ctx}）：{key} 必须为对象。")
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
        "source": source, "title": title, "text": text, "url": url,
        "state": state, "key": key, "at": at_dt.isoformat(),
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
        seq=seq, id=ev_id, source=source, at=canonical_at, title=title,
        text=text, url=canonical_url, state=state, key=key,
    )


# 透明 Markdown 观察工作区与候选提交统一事件存储（单线程无锁、崩溃对账恢复、损坏 fail-loud、绝不静默丢事件）
class WatchStore:
    # 绑定数据根目录与逻辑时钟，启动时严格校验 watch_state.json 并自动对账恢复已落盘的崩溃尾部事件
    def __init__(
        self, data_root: Path | str, *, now_fn: Callable[[], datetime] | None = None,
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
            (self.watch_file, _docs.WATCH_STARTER),
            (self.inbox_file, _docs.INBOX_STARTER),
            (self.notes_file, _docs.NOTES_STARTER),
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

        states: dict[str, str] = {}
        for k, v in _require_dict(decoded, "last_state_by_source", ctx).items():
            if not isinstance(k, str) or not isinstance(v, str) or not k.strip():
                raise WatchStoreError(f"观察状态文件损坏（{ctx}）：last_state_by_source 键值必须为字符串。")
            states[k] = v

        seen: dict[str, str] = {}
        for k, v in _require_dict(decoded, "seen_keys", ctx).items():
            if not isinstance(k, str) or parse_canonical_iso_date(v) is None:
                raise WatchStoreError(f"观察状态文件损坏（{ctx}）：seen_keys[{k!r}] 日期非法：{v!r}。")
            seen[k] = str(v)

        offsets: dict[str, tuple[int, int]] = {}
        for fname, entry in _require_dict(decoded, "jsonl_offsets", ctx).items():
            if not isinstance(fname, str) or not fname.strip() or not isinstance(entry, dict):
                raise WatchStoreError(f"观察状态文件损坏（{ctx}）：jsonl_offsets[{fname!r}] 格式非法。")
            off = _require_int(entry, "offset", f"{ctx}.jsonl_offsets[{fname}]", min_value=0)
            ino = _require_int(entry, "inode", f"{ctx}.jsonl_offsets[{fname}]", min_value=0)
            offsets[fname] = (off, ino)

        wakes: dict[str, int] = {}
        for day_k, cnt in _require_dict(decoded, "daily_wakes", ctx).items():
            if not isinstance(day_k, str) or parse_canonical_iso_date(day_k) is None:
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
            next_event_seq=next_seq, event_cursor=cursor, last_state_by_source=states, seen_keys=seen,
            jsonl_offsets=offsets, daily_wakes=wakes, last_daily_review_date=clean_review_day,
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
        for idx, raw_line in enumerate(_docs.split_lf_lines(raw_text), 1):
            clean = raw_line.strip()
            if clean:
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
        self._commit_state_locked(
            replace(self._state, next_event_seq=max_seq + 1, last_state_by_source=cand_states, seen_keys=cand_seen)
        )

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
        return {
            comp_key: day_str
            for comp_key, day_str in seen_keys.items()
            if (parsed := parse_iso_date(day_str)) is not None and parsed >= cutoff
        }

    # 剔除早于保留期截止日的 daily_wakes 历史计数，保持连续性状态文件体量有界
    def _prune_daily_wakes_map(self, daily_wakes: dict[str, int], *, ref_day: date) -> dict[str, int]:
        cutoff = ref_day - timedelta(days=self.event_retention_days)
        return {
            day_str: cnt
            for day_str, cnt in daily_wakes.items()
            if (parsed := parse_iso_date(day_str)) is not None and parsed >= cutoff
        }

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
        previous = self.inbox_file.read_text(encoding="utf-8") if self.inbox_file.exists() else _docs.INBOX_STARTER
        updated = _docs.build_pending_inbox_flush_text(previous, cursor=self.event_cursor, pending=pending)
        if updated is not None:
            atomic_write_text(self.inbox_file, updated)
        self._commit_state_locked(replace(self._state, pending_inbox=()))

    # 原子提交单批值班结算：同步批量追加 inbox.md、推进 event_cursor 与当日唤醒计数，状态提交失败自动回滚 inbox.md
    def commit_watch_batch(
        self, *, cursor_seq: int, wake_day: date | None = None, wake_increment: int = 0,
        inbox_items: Sequence[InboxItemDraft] = (), defer_inbox: bool = False, now: datetime | None = None,
    ) -> tuple[int, int]:
        if isinstance(cursor_seq, bool) or not isinstance(cursor_seq, int) or cursor_seq < 0:
            raise ValueError(f"cursor_seq 必须为非负整数：{cursor_seq!r}")
        if isinstance(wake_increment, bool) or not isinstance(wake_increment, int) or wake_increment < 0:
            raise ValueError(f"wake_increment 必须为非负整数：{wake_increment!r}")
        ref_now = to_shanghai_datetime(now if now is not None else self._now_fn())
        ref_day = _coerce_day(wake_day, lambda: ref_now)
        day_str = ref_day.isoformat()
        self.flush_pending_inbox()
        formatted_lines = [_docs.format_inbox_line(item, ref_now=ref_now) for item in inbox_items]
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
                self._state, event_cursor=cursor_seq, daily_wakes=pruned_wakes, pending_inbox=tuple(formatted_lines),
            ))
            return cursor_seq, new_count

        had_inbox, prev_inbox, wrote_inbox = False, "", False
        if formatted_lines:
            self._assert_safe_watch_path(self.inbox_file)
            had_inbox = self.inbox_file.exists()
            prev_inbox = self.inbox_file.read_text(encoding="utf-8") if had_inbox else ""
            base_text = prev_inbox if had_inbox else _docs.INBOX_STARTER
            atomic_write_text(self.inbox_file, _docs.append_inbox_lines_text(base_text, formatted_lines))
            wrote_inbox = True
        try:
            if state_changed:
                self._commit_state_locked(replace(self._state, event_cursor=cursor_seq, daily_wakes=pruned_wakes))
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
        base: dict[str, object] = {
            "event_cursor": self._state.event_cursor,
            "next_event_seq": self._state.next_event_seq,
            "today_wakes": self._state.daily_wakes.get(today_str, 0),
            "last_daily_review_date": self._state.last_daily_review_date,
        }
        try:
            all_events = self._scan_all_events_locked()
        except WatchStoreError as exc:
            return {**base, "error": str(exc)}
        cursor = self._state.event_cursor
        return {**base, "unconsumed_events": sum(1 for _, ev in all_events if ev.seq > cursor)}

    # 提交单条事件草稿，若被 (source, key) 去重或 state 未变抑制则返回 None
    def emit(self, draft: WatchEventDraft, *, now: datetime | None = None) -> WatchEvent | None:
        emitted = self.emit_many([draft], now=now)
        return emitted[0] if emitted else None

    # 批量提交事件草稿：完成去重/状态抑制、追加当日 JSONL 并候选提交 watch_state.json（失败自动截断回滚）
    def emit_many(
        self, drafts: Sequence[WatchEventDraft], *, now: datetime | None = None,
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
            src, key, state_val = item["source"], item["key"], item["state"]
            if key and _dedupe_key(src, key) in cand_seen:
                continue
            if state_val and cand_states.get(src) == state_val:
                continue
            ev = WatchEvent(
                seq=next_seq, id=f"evt-{next_seq:06d}", source=src, at=item["at"],
                title=item["title"], text=item["text"], url=item["url"], state=state_val, key=key,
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
            self._state, next_event_seq=next_seq, last_state_by_source=cand_states,
            seen_keys=cand_seen, jsonl_offsets=cand_offsets,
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
        return [ev for _, ev in self._scan_all_events_locked() if ev.seq > cursor][:max_items]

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

    # 校验文本、防软链与字节上限后经 atomic_write_text 原子覆盖写入 Markdown 工作区文档
    def _write_markdown_file(self, path: Path, content: str, *, doc_name: str, max_bytes: int) -> str:
        normalized = _docs.normalize_markdown_doc(content, doc_name=doc_name, max_bytes=max_bytes)
        self._assert_safe_watch_path(self.watch_dir)
        self.watch_dir.mkdir(parents=True, exist_ok=True)
        self._assert_safe_watch_path(path)
        if path.exists() and not path.is_file():
            raise WatchStoreError(f"{doc_name} 不是普通文件：{path}")
        atomic_write_text(path, normalized)
        return normalized

    # 将本次归档行先原子追加到月度归档文件、再原子覆写保留行至 WATCH.md（均经 watch_store.atomic_write_text 落盘）
    def _write_archive_and_watch(
        self, *, archive_path: Path, header_title: str, ref_day: date, archived: Sequence[str], kept: Sequence[str],
    ) -> int:
        self._assert_safe_watch_path(self.archive_dir)
        self._assert_safe_watch_path(archive_path)
        if archive_path.exists() and not archive_path.is_file():
            raise WatchStoreError(f"归档路径不是普通文件：{archive_path}")
        existing_archive = archive_path.read_text(encoding="utf-8") if archive_path.exists() else None
        archive_text = _docs.format_archive_document(
            existing_archive, header_title=header_title, ref_day=ref_day, archived_lines=archived
        )
        atomic_write_text(archive_path, archive_text)
        atomic_write_text(self.watch_file, "\n".join(kept).rstrip("\n") + "\n")
        return len(archived)

    # 读取 WATCH.md 嘱托正文
    def read_watch_instructions(self) -> str:
        return self._read_markdown_file(self.watch_file)

    # 校验防软链与 64KB 大小上限后原子覆盖写入 WATCH.md 嘱托正文
    def write_watch_instructions(self, content: str) -> str:
        return self._write_markdown_file(
            self.watch_file, content, doc_name="WATCH.md", max_bytes=MAX_WATCH_INSTRUCTIONS_BYTES
        )

    # 读取 inbox.md 待看正文
    def read_inbox(self) -> str:
        return self._read_markdown_file(self.inbox_file)

    # 统计 inbox.md 中当前待看条目的数量（仅计以 '- ' 开头的有效列表项，防软链）
    def pending_inbox_count(self) -> int:
        return _docs.count_inbox_items(self._read_markdown_file(self.inbox_file))

    # 读取 notes.md 便签正文
    def read_notes(self) -> str:
        return self._read_markdown_file(self.notes_file)

    # 校验防软链与 32KB 上限后原子覆盖写入 notes.md 值班便签正文
    def write_notes(self, content: str) -> str:
        return self._write_markdown_file(
            self.notes_file, content, doc_name="notes.md", max_bytes=MAX_NOTES_BYTES
        )

    # 返回 WATCH.md 中全部有效（非代码块）嘱托列表行
    def list_watch_items(self) -> list[str]:
        return _docs.extract_markdown_bullet_lines(self.read_watch_instructions())

    # 扫描 WATCH.md 任意小节下已到点的 (at: YYYY-MM-DD[ HH:MM]) 嘱托（排除已过 until 日期、畸形时间与代码块）
    def find_due_watches(self, now: datetime | None = None) -> list[DueWatchItem]:
        ref_now = to_shanghai_datetime(now if now is not None else self._now_fn())
        text = self._read_markdown_file(self.watch_file)
        return _docs.find_due_watch_items(text, ref_now=ref_now) if text else []

    # 将已成功消费触发的 (once) 嘱托行原子移入 archive/watch-YYYY-MM.md（仅归档明确带 (once) 的匹配行，其余原文不动）
    def archive_once_watches(self, keys_or_lines: Sequence[str], *, today: date | None = None) -> int:
        targets = [str(item).strip() for item in keys_or_lines if isinstance(item, str) and item.strip()]
        if not targets:
            return 0
        ref_day = _coerce_day(today, self._now_fn)
        text = self._read_markdown_file(self.watch_file)
        if not text:
            return 0
        kept, archived = _docs.partition_once_watches_to_archive(text, targets)
        if not archived:
            return 0
        return self._write_archive_and_watch(
            archive_path=self.archive_dir / f"watch-{ref_day.strftime('%Y-%m')}.md",
            header_title="一次性嘱托归档", ref_day=ref_day, archived=archived, kept=kept,
        )

    # 校验格式与大小上限后向 WATCH.md 追加一条嘱托（支持 until/at/once 参数，精确重复保持幂等不复写）
    def add_watch_item(self, item: str, *, until: str = "", at: str = "", once: bool = False) -> str:
        bullet_line = _docs.format_watch_item_line(item, until=until, at=at, once=once)
        updated, changed = _docs.append_watch_item_text(self.read_watch_instructions(), bullet_line)
        if changed:
            self.write_watch_instructions(updated)
        return bullet_line

    # 按 1-based 编号或唯一子串从 WATCH.md 删除单条嘱托并原子落盘（歧义或未找到则报错）
    def remove_watch_item(self, query: str) -> str:
        updated, removed_line = _docs.remove_watch_bullet_text(self.read_watch_instructions(), query)
        self.write_watch_instructions(updated)
        return removed_line

    # 供后台唤醒/每日复盘使用的受限未来回看写入：严格未来时间窗口（<=max_horizon_days）、单行围栏消毒、强制 [回看] + (once) 且绝不覆盖用户既有嘱托
    def add_checkback_watch(
        self, item: str, *, at: str, reason: str = "", now: datetime | None = None,
        max_horizon_days: int = MAX_CHECKBACK_HORIZON_DAYS,
    ) -> str:
        ref_now = to_shanghai_datetime(now if now is not None else self._now_fn())
        tagged_body, canonical_at = _docs.build_checkback_watch_args(
            item, at=at, reason=reason, ref_now=ref_now, max_horizon_days=max_horizon_days
        )
        return self.add_watch_item(tagged_body, at=canonical_at, once=True)

    # 供后台回合受限拆掉 [试探] 项或已到期/过期的 [回看] 项：按全表索引定位后再校验标签，严禁误删用户常驻嘱托
    def retire_tentative_watch(self, query: str, *, now: datetime | None = None) -> str:
        ref_now = to_shanghai_datetime(now if now is not None else self._now_fn())
        updated, removed_line = _docs.retire_tentative_watch_text(
            self.read_watch_instructions(), query, ref_now=ref_now
        )
        self.write_watch_instructions(updated)
        return removed_line

    # 返回 notes.md 中全部有效（非代码块）便签列表行
    def list_notes(self) -> list[str]:
        return _docs.extract_markdown_bullet_lines(self.read_notes())

    # 向 notes.md 追加一条规范化单行便签（自动附北京时间日期前缀、正文去重并受 32KB 上限保护）
    def add_note(self, text: str, *, now: datetime | None = None) -> str:
        clean_text = _docs.normalize_single_line_text(text, field_name="便签内容", max_chars=MAX_NOTE_ITEM_CHARS)
        ref_day = to_shanghai_datetime(now if now is not None else self._now_fn()).date()
        updated, result_line, changed = _docs.append_note_text(self.read_notes(), clean_text, ref_day=ref_day)
        if changed:
            self.write_notes(updated)
        return result_line

    # 按 1-based 编号或唯一子串从 notes.md 删除单条便签并原子落盘（歧义或未找到则报错）
    def remove_note(self, query: str) -> str:
        updated, removed_line = _docs.remove_note_bullet_text(self.read_notes(), query)
        self.write_notes(updated)
        return removed_line

    # 清空 notes.md 中全部便签条目并重置为标准标题头，返回清理条数
    def clear_notes(self) -> int:
        count = len(self.list_notes())
        self.write_notes(_docs.NOTES_STARTER)
        return count

    # 生成供主对话轻量指针注入的近期便签紧凑摘要（无真实列表项时返回空串，绝不放大上下文）
    def notes_pointer_summary(self, max_items: int = 5, max_chars: int = 400) -> str:
        item_limit = require_positive_int(max_items, "max_items")
        char_limit = require_positive_int(max_chars, "max_chars")
        return _docs.format_notes_pointer_summary(self.list_notes(), max_items=item_limit, max_chars=char_limit)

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
        try:
            return _docs.parse_feeds_json_bytes(raw_bytes, ctx=str(self.feeds_file))
        except ValueError as exc:
            raise WatchStoreError(str(exc)) from exc

    # 校验路径安全与大小上限后以 0644 权限原子落盘 sources/feeds.json
    def _write_feeds_raw(self, entries: Sequence[dict[str, object]]) -> None:
        serialized = _docs.serialize_feeds_entries(entries)
        self._assert_safe_watch_path(self.sources_dir)
        self.sources_dir.mkdir(parents=True, exist_ok=True)
        self._assert_safe_watch_path(self.feeds_file)
        if self.feeds_file.exists() and not self.feeds_file.is_file():
            raise WatchStoreError(f"feeds.json 不是普通文件：{self.feeds_file}")
        atomic_write_text(self.feeds_file, serialized, mode=0o644)

    # 解析并返回 sources/feeds.json 中的全部 RSS/Atom 订阅源配置列表
    def list_feeds(self) -> list[FeedConfig]:
        return _docs.entries_to_feed_configs(self._load_feeds_raw())

    # 校验名称、离线 SSRF/凭据 URL 合法性与去重后原子新增一条 RSS 订阅源至 sources/feeds.json
    def add_feed(self, name: str, url: str) -> FeedConfig:
        clean_name, clean_url = _docs.validate_new_feed(name, url)
        updated, config = _docs.append_feed_entry(self._load_feeds_raw(), clean_name=clean_name, clean_url=clean_url)
        self._write_feeds_raw(updated)
        return config

    # 按名称（忽略大小写）或 URL 从 sources/feeds.json 移除匹配订阅源并原子落盘
    def remove_feed(self, name_or_url: str) -> FeedConfig:
        if not isinstance(name_or_url, str) or not name_or_url.strip():
            raise ValueError("删除订阅源时必须提供名称或 URL。")
        kept, removed_cfg = _docs.remove_feed_entry(self._load_feeds_raw(), name_or_url.strip())
        self._write_feeds_raw(kept)
        return removed_cfg

    # 读取指定日期（默认当日）的值班流水日志 log/YYYY-MM-DD.md（先校验日志目录非软链且为目录）
    def read_day_log(self, day: date | None = None) -> str:
        target_day = _coerce_day(day, self._now_fn)
        self._assert_safe_watch_path(self.log_dir)
        if self.log_dir.exists() and not self.log_dir.is_dir():
            raise WatchStoreError(f"值班日志目录异常（非目录）：{self.log_dir}")
        return self._read_markdown_file(self.log_dir / f"{target_day.isoformat()}.md")

    # 返回 inbox.md 中全部有效（非代码块）待看列表行
    def list_inbox_items(self) -> list[str]:
        return _docs.extract_markdown_bullet_lines(self.read_inbox())

    # 按 1-based 编号或唯一子串从 inbox.md 移除已处理/放下的单条待看并原子落盘（歧义、越界或软链均拒绝）
    def remove_inbox_item(self, query: str) -> str:
        updated, removed_line = _docs.remove_inbox_bullet_text(self._read_markdown_file(self.inbox_file), query)
        self._assert_safe_watch_path(self.watch_dir)
        self.watch_dir.mkdir(parents=True, exist_ok=True)
        self._assert_safe_watch_path(self.inbox_file)
        atomic_write_text(self.inbox_file, updated)
        return removed_line

    # 向 inbox.md 追加一条带时间戳的待看条目（超上限唤醒或暂缓事项落盘于此，供 /inbox 查阅）
    def append_inbox(
        self, title: str, *, detail: str = "", source: str = "", url: str = "", now: datetime | None = None
    ) -> str:
        ref_now = to_shanghai_datetime(now if now is not None else self._now_fn())
        line = _docs.format_inbox_line(InboxItemDraft(title=title, detail=detail, source=source, url=url), ref_now=ref_now)
        self._assert_safe_watch_path(self.inbox_file)
        existing = self.inbox_file.read_text(encoding="utf-8") if self.inbox_file.exists() else _docs.INBOX_STARTER
        atomic_write_text(self.inbox_file, _docs.append_inbox_lines_text(existing, (line,)))
        return line

    # 自动清理 inbox.md 中超过保留期（默认 14 天）的历史待看条目，返回移除条数（PRO-006）
    def prune_expired_inbox(self, *, today: date | None = None) -> int:
        ref_day = today if today is not None else to_shanghai_datetime(self._now_fn()).date()
        cutoff = ref_day - timedelta(days=self.inbox_retention_days)
        text = self._read_markdown_file(self.inbox_file)
        if not text:
            return 0
        updated, removed = _docs.prune_expired_inbox_text(text, cutoff=cutoff)
        if removed > 0:
            atomic_write_text(self.inbox_file, updated)
        return removed

    # 将 WATCH.md 中已过期的列表项嘱托（跳过标题与代码块，仅处理 - / * 列表项）归档至 archive/YYYY-MM.md（PRO-006）
    def archive_expired_watches(self, *, today: date | None = None) -> int:
        ref_day = today if today is not None else to_shanghai_datetime(self._now_fn()).date()
        text = self._read_markdown_file(self.watch_file)
        if not text:
            return 0
        kept, expired = _docs.partition_expired_watches(text, ref_day=ref_day)
        if not expired:
            return 0
        return self._write_archive_and_watch(
            archive_path=self.archive_dir / f"{ref_day.strftime('%Y-%m')}.md",
            header_title="过期嘱托归档", ref_day=ref_day, archived=expired, kept=kept,
        )

    # 向当日 watch/log/YYYY-MM-DD.md 追加一条可读值班判断记录（PRO-005）
    def append_log(self, entry: str, *, now: datetime | None = None) -> Path:
        clean = str(entry or "").strip()
        if not clean:
            raise ValueError("值班日志记录不能为空。")
        ref_now = to_shanghai_datetime(now if now is not None else self._now_fn())
        day_str, hm_str = ref_now.date().isoformat(), ref_now.strftime("%H:%M:%S")
        log_path = self.log_dir / f"{day_str}.md"
        self._assert_safe_watch_path(log_path)
        existing = log_path.read_text(encoding="utf-8") if log_path.exists() else None
        atomic_write_text(log_path, _docs.format_day_log_append(existing, clean, day_str=day_str, hm_str=hm_str))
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
