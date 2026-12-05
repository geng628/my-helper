"""Layer 3 统一观察事件存储与透明 Markdown 状态工作区（PRO-002 / PRO-004 / PRO-005 / PRO-006）。"""
from __future__ import annotations

import json
import os
import re
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from pathlib import Path

from personal_assistant.assistant.memory_lifecycle import extract_until_date
from personal_assistant.assistant.schedule_store import (
    parse_shanghai_datetime,
    to_shanghai_datetime,
)
from personal_assistant.shared.primitives import (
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

_INBOX_DATE_RE = re.compile(r"^-\s*\[(\d{4}-\d{2}-\d{2})(?:\s+\d{2}:\d{2})?\]")
_EVENT_FILE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})\.jsonl$")
_WATCH_STARTER = "# 嘱托清单（WATCH.md）\n\n<!-- 每条建议附带到期日，如：- 留意某论文更新 (until: 2026-12-31) -->\n"
_INBOX_STARTER = "# 待看列表（inbox.md）\n"
_NOTES_STARTER = "# 值班便签（notes.md）\n"

__all__ = [
    "DEFAULT_EVENT_RETENTION_DAYS",
    "DEFAULT_INBOX_RETENTION_DAYS",
    "WatchEvent",
    "WatchEventDraft",
    "WatchStore",
    "WatchStoreError",
    "normalize_event_url",
]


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


# 持久化运行连续性快照（独立于诊断日志，承载游标、去重表、状态快照与 JSONL 文件偏移）
@dataclass(frozen=True)
class _WatchState:
    next_event_seq: int = 1
    event_cursor: int = 0
    last_state_by_source: dict[str, str] = field(default_factory=dict)
    seen_keys: dict[str, str] = field(default_factory=dict)
    jsonl_offsets: dict[str, tuple[int, int]] = field(default_factory=dict)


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


# 透明 Markdown 观察工作区与候选提交统一事件存储（线程安全、损坏 fail-loud、绝不静默丢事件）
class WatchStore:
    # 绑定数据根目录与逻辑时钟，启动时仅校验既有 watch_state.json 而不主动改写工作区文件
    def __init__(
        self,
        data_root: Path | str,
        *,
        now_fn: Callable[[], datetime] | None = None,
        event_retention_days: int = DEFAULT_EVENT_RETENTION_DAYS,
        inbox_retention_days: int = DEFAULT_INBOX_RETENTION_DAYS,
    ) -> None:
        self.data_root = Path(data_root).resolve()
        self.watch_dir = self.data_root / "workspace" / "watch"
        self.sources_dir = self.watch_dir / "sources"
        self.events_dir = self.watch_dir / "events"
        self.log_dir = self.watch_dir / "log"
        self.archive_dir = self.watch_dir / "archive"
        self.watch_file = self.watch_dir / "WATCH.md"
        self.inbox_file = self.watch_dir / "inbox.md"
        self.notes_file = self.watch_dir / "notes.md"
        self.state_path = self.data_root / "state" / "watch_state.json"
        self._now_fn = now_fn if now_fn is not None else now_shanghai
        self.event_retention_days = require_positive_int(event_retention_days, "event_retention_days")
        self.inbox_retention_days = require_positive_int(inbox_retention_days, "inbox_retention_days")
        self._lock = threading.RLock()
        self._state: _WatchState = self._load_state_from_disk()

    # 校验工作区内部目标路径不含符号链接且严格位于 watch_dir 边界内
    def _assert_safe_watch_path(self, target: Path) -> None:
        for node in (self.data_root, self.data_root / "workspace", self.watch_dir, target.parent, target):
            if node.is_symlink():
                raise WatchStoreError(f"安全校验失败：观察路径不能为符号链接（{node}）。")
        if not target.resolve(strict=False).is_relative_to(self.watch_dir.resolve(strict=False)):
            raise WatchStoreError(f"安全校验失败：路径越出观察目录边界（{target}）。")

    # 按需初始化透明 Markdown 工作区目录与初始模板文件（绝不覆盖用户既有内容）
    def ensure_workspace(self) -> None:
        with self._lock:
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

    # 从磁盘读取并严格校验 watch_state.json；文件不存在返回初态，其余任何损坏均抛 WatchStoreError
    def _load_state_from_disk(self) -> _WatchState:
        if not self.state_path.exists():
            return _WatchState()
        if self.state_path.is_symlink():
            raise WatchStoreError(f"观察状态文件不能为符号链接：{self.state_path}")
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
            if not isinstance(k, str) or not isinstance(v, str) or parse_iso_date(v) is None:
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

        return _WatchState(
            next_event_seq=next_seq,
            event_cursor=cursor,
            last_state_by_source=states,
            seen_keys=seen,
            jsonl_offsets=offsets,
        )

    # 候选提交观察状态：先原子写入 watch_state.json，成功后再替换内存中的 _state
    def _commit_state_locked(self, candidate: _WatchState) -> None:
        if self.state_path.is_symlink():
            raise WatchStoreError(f"观察状态文件不能为符号链接：{self.state_path}")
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

    # 返回当前观察存储使用的规范化北京时间
    def now(self) -> datetime:
        return to_shanghai_datetime(self._now_fn())

    # 返回当前已被值班消费的事件序列游标（只读快照）
    @property
    def event_cursor(self) -> int:
        with self._lock:
            return self._state.event_cursor

    # 返回下一个将分配的事件序列号（只读快照）
    @property
    def next_event_seq(self) -> int:
        with self._lock:
            return self._state.next_event_seq

    # 提交单条事件草稿，若被 (source, key) 去重或 state 未变抑制则返回 None
    def emit(self, draft: WatchEventDraft, *, now: datetime | None = None) -> WatchEvent | None:
        emitted = self.emit_many([draft], now=now)
        return emitted[0] if emitted else None

    # 批量提交事件草稿：单锁内完成去重/状态抑制、追加当日 JSONL 并候选提交 watch_state.json
    def emit_many(
        self,
        drafts: Sequence[WatchEventDraft],
        *,
        now: datetime | None = None,
    ) -> list[WatchEvent]:
        if not drafts:
            return []
        ref_now = to_shanghai_datetime(now if now is not None else self._now_fn())
        ref_day = ref_now.date()
        validated = [_validate_draft(d, default_now=ref_now) for d in drafts]

        with self._lock:
            cand_seen = self._prune_seen_keys_map(self._state.seen_keys, ref_day=ref_day)
            cand_states = dict(self._state.last_state_by_source)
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
                return []

            self._assert_safe_watch_path(self.events_dir)
            self.events_dir.mkdir(parents=True, exist_ok=True)
            day_path = self.events_dir / f"{ref_day.isoformat()}.jsonl"
            self._assert_safe_watch_path(day_path)
            blob = "".join(json.dumps(ev.to_dict(), ensure_ascii=False) + "\n" for ev in accepted)
            with day_path.open("a", encoding="utf-8") as fh:
                fh.write(blob)
                fh.flush()
                os.fsync(fh.fileno())

            candidate = replace(
                self._state,
                next_event_seq=next_seq,
                last_state_by_source=cand_states,
                seen_keys=cand_seen,
            )
            self._commit_state_locked(candidate)
            return accepted

    # 按序读取所有尚未被游标消费的事件（仅返回 seq > event_cursor，遇到损坏日志立即 fail-loud）
    def read_unconsumed_events(self, *, limit: int = 100) -> list[WatchEvent]:
        max_items = require_positive_int(limit, "limit")
        with self._lock:
            cursor = self._state.event_cursor
            if not self.events_dir.exists():
                return []
            self._assert_safe_watch_path(self.events_dir)
            files = sorted(p for p in self.events_dir.iterdir() if p.is_file() and _EVENT_FILE_RE.match(p.name))
            by_seq: dict[int, WatchEvent] = {}
            for path in files:
                self._assert_safe_watch_path(path)
                try:
                    lines = path.read_text(encoding="utf-8").splitlines()
                except (OSError, UnicodeDecodeError) as exc:
                    raise WatchStoreError(f"无法读取事件日志（{path}）：{exc}") from exc
                for idx, raw_line in enumerate(lines, 1):
                    clean = raw_line.strip()
                    if not clean:
                        continue
                    ev = _parse_event_line(clean, ctx=f"{path}:{idx}")
                    if ev.seq > cursor and ev.seq not in by_seq:
                        by_seq[ev.seq] = ev
            return [by_seq[s] for s in sorted(by_seq)][:max_items]

    # 单调推进已消费事件游标并候选落盘（仅供值班判断成功后调用，失败绝不前进）
    def advance_event_cursor(self, seq: int) -> int:
        if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
            raise ValueError(f"event_cursor 必须为非负整数：{seq!r}")
        with self._lock:
            if seq < self._state.event_cursor:
                raise ValueError(f"event_cursor 不允许回退：{seq} < {self._state.event_cursor}")
            if seq >= self._state.next_event_seq:
                raise ValueError(f"event_cursor 超出已产生事件上界：{seq} >= {self._state.next_event_seq}")
            if seq == self._state.event_cursor:
                return seq
            candidate = replace(self._state, event_cursor=seq)
            self._commit_state_locked(candidate)
            return seq

    # 读取指定 sources/*.jsonl 文件的上次消费 (offset, inode) 游标
    def get_jsonl_offset(self, filename: str) -> tuple[int, int]:
        with self._lock:
            return self._state.jsonl_offsets.get(filename, (0, 0))

    # 候选提交指定 sources/*.jsonl 文件的最新 (offset, inode) 消费游标
    def set_jsonl_offset(self, filename: str, *, offset: int, inode: int) -> None:
        clean_name = str(filename or "").strip()
        if not clean_name or "/" in clean_name or "\\" in clean_name:
            raise ValueError(f"非法 jsonl 文件名：{filename!r}")
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ValueError(f"offset 必须为非负整数：{offset!r}")
        if isinstance(inode, bool) or not isinstance(inode, int) or inode < 0:
            raise ValueError(f"inode 必须为非负整数：{inode!r}")
        with self._lock:
            if self._state.jsonl_offsets.get(clean_name) == (offset, inode):
                return
            next_offsets = dict(self._state.jsonl_offsets)
            next_offsets[clean_name] = (offset, inode)
            self._commit_state_locked(replace(self._state, jsonl_offsets=next_offsets))

    # 读取透明 Markdown 状态文件（WATCH.md / inbox.md / notes.md），不存在时返回空串
    def _read_markdown_file(self, path: Path) -> str:
        with self._lock:
            if not path.exists():
                return ""
            self._assert_safe_watch_path(path)
            return path.read_text(encoding="utf-8")

    # 读取 WATCH.md 嘱托正文
    def read_watch_instructions(self) -> str:
        return self._read_markdown_file(self.watch_file)

    # 读取 inbox.md 待看正文
    def read_inbox(self) -> str:
        return self._read_markdown_file(self.inbox_file)

    # 读取 notes.md 便签正文
    def read_notes(self) -> str:
        return self._read_markdown_file(self.notes_file)

    # 读取指定日期（默认当日）的值班流水日志 log/YYYY-MM-DD.md
    def read_day_log(self, day: date | None = None) -> str:
        target_day = day if day is not None else to_shanghai_datetime(self._now_fn()).date()
        return self._read_markdown_file(self.log_dir / f"{target_day.isoformat()}.md")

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
        clean_title = " ".join(str(title or "").split())[:MAX_EVENT_TITLE_CHARS]
        if not clean_title:
            raise ValueError("待看条目标题不能为空。")
        clean_detail = " ".join(str(detail or "").split())[:600]
        clean_source = " ".join(str(source or "").split())[:MAX_EVENT_SOURCE_CHARS]
        clean_url = normalize_event_url(str(url or ""))
        ref_now = to_shanghai_datetime(now if now is not None else self._now_fn())
        stamp = ref_now.strftime("%Y-%m-%d %H:%M")
        prefix = f"- [{stamp}]" + (f" [{clean_source}]" if clean_source else "")
        line = f"{prefix} {clean_title}"
        if clean_detail:
            line += f" — {clean_detail}"
        if clean_url:
            line += f" ({clean_url})"

        with self._lock:
            self._assert_safe_watch_path(self.inbox_file)
            existing = self.inbox_file.read_text(encoding="utf-8") if self.inbox_file.exists() else _INBOX_STARTER
            body = existing.rstrip("\n") + "\n" + line + "\n"
            atomic_write_text(self.inbox_file, body)
        return line

    # 自动清理 inbox.md 中超过保留期（默认 14 天）的历史待看条目，返回移除条数（PRO-006）
    def prune_expired_inbox(self, *, today: date | None = None) -> int:
        ref_day = today if today is not None else to_shanghai_datetime(self._now_fn()).date()
        cutoff = ref_day - timedelta(days=self.inbox_retention_days)
        with self._lock:
            if not self.inbox_file.exists():
                return 0
            self._assert_safe_watch_path(self.inbox_file)
            lines = self.inbox_file.read_text(encoding="utf-8").splitlines()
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

    # 将 WATCH.md 中 (until: YYYY-MM-DD) 已严格早于 today 的过期嘱托归档至 archive/YYYY-MM.md（PRO-006）
    def archive_expired_watches(self, *, today: date | None = None) -> int:
        ref_day = today if today is not None else to_shanghai_datetime(self._now_fn()).date()
        with self._lock:
            if not self.watch_file.exists():
                return 0
            self._assert_safe_watch_path(self.watch_file)
            lines = self.watch_file.read_text(encoding="utf-8").splitlines()
            kept: list[str] = []
            expired: list[str] = []
            for line in lines:
                until_str = extract_until_date(line)
                until_day = parse_iso_date(until_str) if until_str else None
                if until_day is not None and until_day < ref_day:
                    expired.append(line)
                else:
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
        with self._lock:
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
        with self._lock:
            if self.events_dir.exists():
                self._assert_safe_watch_path(self.events_dir)
                for path in sorted(self.events_dir.iterdir()):
                    match = _EVENT_FILE_RE.match(path.name)
                    if match is None or not path.is_file():
                        continue
                    self._assert_safe_watch_path(path)
                    file_day = parse_iso_date(match.group(1))
                    if file_day is not None and file_day < cutoff:
                        path.unlink()
                        removed_files += 1
            pruned_seen = self._prune_seen_keys_map(self._state.seen_keys, ref_day=ref_day)
            if pruned_seen != self._state.seen_keys:
                self._commit_state_locked(replace(self._state, seen_keys=pruned_seen))
        return removed_files
