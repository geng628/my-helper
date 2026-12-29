"""Layer 3 持久化定时任务存储与时间规则引擎：实现 SCH-001 损坏 fail-loud、SCH-002 候选提交与非雪崩下次触发计算。"""
from __future__ import annotations

import json
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

from personal_assistant.ai.providers.http import redact_error_tokens
from personal_assistant.shared.primitives import (
    SHANGHAI_TZ,
    atomic_write_text,
    now_shanghai,
    require_positive_int,
)

JobKind = Literal["notify", "run", "brief"]
ScheduleType = Literal["once", "daily", "weekly", "interval"]
JobStatus = Literal["active", "completed", "cancelled"]

VALID_JOB_KINDS = frozenset({"notify", "run", "brief"})
VALID_SCHEDULE_TYPES = frozenset({"once", "daily", "weekly", "interval"})
VALID_JOB_STATUSES = frozenset({"active", "completed", "cancelled"})
MIN_INTERVAL_MINUTES = 5
MAX_INTERVAL_MINUTES = 43200
DEFAULT_MAX_ACTIVE_JOBS = 100

_HHMM_RE = re.compile(r"^(\d{1,2}):(\d{2})$")
_INTERVAL_RE = re.compile(r"^(\d+)\s*([mhMH]?)$")
_WEEKDAY_CANONICAL = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
_WEEKDAY_MAP: dict[str, int] = {
    "mon": 0, "monday": 0, "1": 0, "周一": 0, "星期一": 0,
    "tue": 1, "tuesday": 1, "2": 1, "周二": 1, "星期二": 1,
    "wed": 2, "wednesday": 2, "3": 2, "周三": 2, "星期三": 2,
    "thu": 3, "thursday": 3, "4": 3, "周四": 3, "星期四": 3,
    "fri": 4, "friday": 4, "5": 4, "周五": 4, "星期五": 4,
    "sat": 5, "saturday": 5, "6": 5, "周六": 5, "星期六": 5,
    "sun": 6, "sunday": 6, "7": 6, "周日": 6, "周天": 6, "星期日": 6, "星期天": 6,
}

__all__ = [
    "DEFAULT_MAX_ACTIVE_JOBS",
    "JobKind",
    "JobStatus",
    "MAX_INTERVAL_MINUTES",
    "MIN_INTERVAL_MINUTES",
    "ScheduleStore",
    "ScheduleStoreError",
    "ScheduleType",
    "ScheduledJob",
    "VALID_JOB_KINDS",
    "VALID_JOB_STATUSES",
    "VALID_SCHEDULE_TYPES",
    "compute_next_run_at",
    "format_jobs_list",
    "normalize_schedule_spec",
    "parse_shanghai_datetime",
    "to_shanghai_datetime",
]


# 调度持久化状态文件损坏或结构非法异常（严格遵循 SCH-001 fail-loud，绝不静默当空集）
class ScheduleStoreError(ValueError):
    pass


# 单条持久化定时任务不可变快照
@dataclass(frozen=True)
class ScheduledJob:
    job_id: str
    chat_id: str
    kind: JobKind
    schedule_type: ScheduleType
    spec: str
    payload: str
    next_run_at: str
    status: JobStatus
    created_at: str
    last_fired_key: str = ""
    last_fired_at: str = ""
    last_error: str = ""

    # 转换为适合 JSON 落盘的纯字典表示
    def to_dict(self) -> dict[str, object]:
        return {
            "job_id": self.job_id,
            "chat_id": self.chat_id,
            "kind": self.kind,
            "schedule_type": self.schedule_type,
            "spec": self.spec,
            "payload": self.payload,
            "next_run_at": self.next_run_at,
            "status": self.status,
            "created_at": self.created_at,
            "last_fired_key": self.last_fired_key,
            "last_fired_at": self.last_fired_at,
            "last_error": self.last_error,
        }


# 将任意 datetime 统一归并到北京时间并抹平微秒（无时区对象按北京时间解释）
def to_shanghai_datetime(dt: datetime) -> datetime:
    resolved = dt.replace(tzinfo=SHANGHAI_TZ) if dt.tzinfo is None else dt.astimezone(SHANGHAI_TZ)
    return resolved.replace(microsecond=0)


# 解析 ISO-8601 或 YYYY-MM-DD HH:MM 时间字符串并统一归一化至北京时间（去微秒）
def parse_shanghai_datetime(raw: str, *, field_name: str = "时间") -> datetime:
    clean = str(raw or "").strip()
    if not clean:
        raise ValueError(f"{field_name}不能为空。")
    normalized = clean.replace("Z", "+00:00").replace("z", "+00:00")
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError(
            f"{field_name}格式无效（需为 YYYY-MM-DD HH:MM 或 ISO-8601）：{raw!r}"
        ) from exc
    return to_shanghai_datetime(dt)


# 解析 HH:MM 时刻并返回 (小时, 分钟, 补零规范串)
def _parse_hhmm(raw: str) -> tuple[int, int, str]:
    match = _HHMM_RE.match(str(raw or "").strip())
    if not match:
        raise ValueError(f"时刻格式无效（需为 HH:MM，如 09:00）：{raw!r}")
    hour, minute = int(match.group(1)), int(match.group(2))
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"时刻超出合法范围 00:00~23:59：{raw!r}")
    return hour, minute, f"{hour:02d}:{minute:02d}"


# 解析 weekly 规则字符串（如 "fri 17:00" / "周五 17:00" / "5 17:00"）并返回 (周几索引, 时, 分, 规范串)
def _parse_weekly_spec(raw: str) -> tuple[int, int, int, str]:
    parts = str(raw or "").strip().split()
    if len(parts) != 2:
        raise ValueError(f"weekly 规则格式无效（需为 '<周几> HH:MM'，如 'fri 17:00' 或 '周五 17:00'）：{raw!r}")
    wd_token = parts[0].strip().lower()
    if wd_token not in _WEEKDAY_MAP:
        raise ValueError(f"无法识别周几标识：{parts[0]!r}（支持 mon~sun / 1~7 / 周一~周日）。")
    wd_idx = _WEEKDAY_MAP[wd_token]
    hour, minute, hhmm = _parse_hhmm(parts[1])
    return wd_idx, hour, minute, f"{_WEEKDAY_CANONICAL[wd_idx]} {hhmm}"


# 解析 interval 间隔规格（如 "30m" / "2h" / "60"），强制收敛在 [5m, 43200m] 防高频轰炸
def _parse_interval_minutes(raw: str) -> tuple[int, str]:
    match = _INTERVAL_RE.match(str(raw or "").strip())
    if not match:
        raise ValueError(f"interval 间隔格式无效（需如 '30m' 或 '2h'）：{raw!r}")
    num = int(match.group(1))
    minutes = num * 60 if match.group(2).lower() == "h" else num
    if minutes < MIN_INTERVAL_MINUTES or minutes > MAX_INTERVAL_MINUTES:
        raise ValueError(
            f"interval 间隔必须在 {MIN_INTERVAL_MINUTES}~{MAX_INTERVAL_MINUTES} 分钟之间：{raw!r}"
        )
    return minutes, f"{minutes}m"


# 收窄并校验 JobKind 字面量类型
def _narrow_job_kind(val: str) -> JobKind:
    if val == "notify":
        return "notify"
    if val == "run":
        return "run"
    if val == "brief":
        return "brief"
    raise ValueError(f"非法 kind={val!r}，仅允许 {sorted(VALID_JOB_KINDS)}。")


# 收窄并校验 ScheduleType 字面量类型
def _narrow_schedule_type(val: str) -> ScheduleType:
    if val == "once":
        return "once"
    if val == "daily":
        return "daily"
    if val == "weekly":
        return "weekly"
    if val == "interval":
        return "interval"
    raise ValueError(f"非法 schedule_type={val!r}，仅允许 {sorted(VALID_SCHEDULE_TYPES)}。")


# 收窄并校验 JobStatus 字面量类型
def _narrow_job_status(val: str) -> JobStatus:
    if val == "active":
        return "active"
    if val == "completed":
        return "completed"
    if val == "cancelled":
        return "cancelled"
    raise ValueError(f"非法 status={val!r}，仅允许 {sorted(VALID_JOB_STATUSES)}。")


# 严格提取磁盘 JSON 对象中的字符串字段，显式拒绝 bool/int/list/dict/None 等非字符串类型
def _require_disk_str(
    raw: dict[str, object],
    key: str,
    ctx: str,
    *,
    allow_empty: bool = False,
) -> str:
    if key not in raw:
        if allow_empty:
            return ""
        raise ScheduleStoreError(f"调度文件损坏（{ctx}）：缺少必填字段 {key!r}。")
    val = raw[key]
    if not isinstance(val, str):
        raise ScheduleStoreError(
            f"调度文件损坏（{ctx}）：字段 {key!r} 必须为字符串，收到 {type(val).__name__}。"
        )
    stripped = val.strip()
    if not allow_empty and not stripped:
        raise ScheduleStoreError(f"调度文件损坏（{ctx}）：字段 {key!r} 不能为空。")
    return stripped


# 计算给定周期调度规格严格晚于 after 的下一次触发时刻（停机恢复时直接跳至未来槽位，绝不雪崩补发）
def compute_next_run_at(schedule_type: str, spec: str, *, after: datetime) -> datetime:
    ref = to_shanghai_datetime(after)
    if schedule_type == "daily":
        hour, minute, _ = _parse_hhmm(spec)
        candidate = ref.replace(hour=hour, minute=minute, second=0)
        return candidate + timedelta(days=1) if candidate <= ref else candidate
    if schedule_type == "weekly":
        wd_idx, hour, minute, _ = _parse_weekly_spec(spec)
        days_ahead = (wd_idx - ref.weekday()) % 7
        candidate = (ref + timedelta(days=days_ahead)).replace(hour=hour, minute=minute, second=0)
        return candidate + timedelta(days=7) if candidate <= ref else candidate
    if schedule_type == "interval":
        minutes, _ = _parse_interval_minutes(spec)
        return ref + timedelta(minutes=minutes)
    raise ValueError(f"compute_next_run_at 仅支持周期类型 daily/weekly/interval，收到：{schedule_type!r}。")


# 校验并规范化新建定时任务的规则字符串，返回 (规范化 spec, 首次触发北京时间)
def normalize_schedule_spec(schedule_type: str, spec: str, *, now: datetime) -> tuple[str, datetime]:
    if schedule_type not in VALID_SCHEDULE_TYPES:
        raise ValueError(
            f"不支持的 schedule_type：{schedule_type!r}，仅允许 {sorted(VALID_SCHEDULE_TYPES)}。"
        )
    ref = to_shanghai_datetime(now)
    if schedule_type == "once":
        target = parse_shanghai_datetime(spec, field_name="once 触发时间")
        if target <= ref:
            raise ValueError(
                f"once 触发时间必须晚于当前时间（当前 {ref.strftime('%Y-%m-%d %H:%M')}，收到 {target.strftime('%Y-%m-%d %H:%M')}），请提供未来时刻。"
            )
        return target.isoformat(), target
    if schedule_type == "daily":
        _, _, canonical = _parse_hhmm(spec)
        return canonical, compute_next_run_at("daily", canonical, after=ref)
    if schedule_type == "weekly":
        _, _, _, canonical = _parse_weekly_spec(spec)
        return canonical, compute_next_run_at("weekly", canonical, after=ref)
    _, canonical = _parse_interval_minutes(spec)
    return canonical, compute_next_run_at("interval", canonical, after=ref)


# 约束新建及重启加载两条路径，防止异常周期造成频繁联网
def _validate_brief(schedule_type: str, spec: str, payload: str) -> None:
    hour, _, _ = _parse_hhmm(spec)
    if schedule_type != "daily" or not 8 <= hour < 12:
        raise ValueError("早报时间须为北京时间每天 08:00 至 11:59。")
    topics = payload.split(",")
    if len(topics) > 3 or any(not 1 <= len(t.strip()) <= 60 or not t.isprintable() for t in topics):
        raise ValueError("请用逗号分隔 1 至 3 个公开主题，每个最多 60 字。")


# 将一组定时任务格式化为清晰可读的中文列表（供 list_jobs 工具与 Telegram /jobs 命令共用）
def format_jobs_list(jobs: list[ScheduledJob], *, include_inactive: bool = False) -> str:
    filtered = list(jobs) if include_inactive else [j for j in jobs if j.status == "active"]
    if not filtered:
        return "当前没有生效中的定时任务。" if not include_inactive else "暂无任何定时任务记录。"
    lines: list[str] = []
    for job in sorted(filtered, key=lambda j: (j.status != "active", j.next_run_at, j.job_id)):
        kind_label = {"notify": "提醒(notify)", "run": "后台任务(run)", "brief": "个性化早报"}[job.kind]
        status_tag = "" if job.status == "active" else f" [{job.status}]"
        preview = " ".join(job.payload.split())
        if len(preview) > 80:
            preview = preview[:80] + "…"
        next_short = job.next_run_at[:16].replace("T", " ")
        line = f"- `{job.job_id}`{status_tag}｜{kind_label}｜{job.schedule_type} `{job.spec}`｜下次：{next_short}｜{preview}"
        if job.last_error and job.status == "active":
            line += f"（最近失败：{job.last_error[:60]}）"
        lines.append(line)
    return "\n".join(lines)


# 单线程无锁候选提交持久化调度存储（严格遵循 SCH-001 损坏 fail-loud 与 SCH-002 先落盘后替换内存）
class ScheduleStore:
    # 初始化存储路径、逻辑时钟与活跃任务上限，并在启动期严格校验既有磁盘状态
    def __init__(
        self,
        path: Path | str,
        *,
        now_fn: Callable[[], datetime] | None = None,
        max_active_jobs: int = DEFAULT_MAX_ACTIVE_JOBS,
    ) -> None:
        self.path = Path(path)
        self._now_fn = now_fn if now_fn is not None else now_shanghai
        self._max_active_jobs = require_positive_int(max_active_jobs, "max_active_jobs")
        self._jobs: list[ScheduledJob] = self._load_from_disk()

    # 返回当前调度存储使用的规范化北京时间（供调度引擎默认复用同一逻辑时钟）
    def now(self) -> datetime:
        return to_shanghai_datetime(self._now_fn())

    # 解析并严格校验单条磁盘任务记录：严禁静默强转类型，并将全部时间戳与规则归一化为标准北京时间串
    def _parse_disk_job(self, raw: object, index: int) -> ScheduledJob:
        ctx = f"{self.path} jobs[{index}]"
        if not isinstance(raw, dict):
            raise ScheduleStoreError(f"调度文件损坏（{ctx}）：条目必须为对象。")
        job_id = _require_disk_str(raw, "job_id", ctx)
        chat_id = _require_disk_str(raw, "chat_id", ctx)
        kind_raw = _require_disk_str(raw, "kind", ctx)
        stype_raw = _require_disk_str(raw, "schedule_type", ctx)
        spec_raw = _require_disk_str(raw, "spec", ctx)
        payload = _require_disk_str(raw, "payload", ctx)
        next_run_raw = _require_disk_str(raw, "next_run_at", ctx)
        status_raw = _require_disk_str(raw, "status", ctx)
        created_raw = _require_disk_str(raw, "created_at", ctx)
        fired_key_raw = _require_disk_str(raw, "last_fired_key", ctx, allow_empty=True)
        fired_at_raw = _require_disk_str(raw, "last_fired_at", ctx, allow_empty=True)
        last_error = _require_disk_str(raw, "last_error", ctx, allow_empty=True)

        try:
            typed_kind = _narrow_job_kind(kind_raw)
            typed_stype = _narrow_schedule_type(stype_raw)
            typed_status = _narrow_job_status(status_raw)
            canonical_next = parse_shanghai_datetime(next_run_raw, field_name="next_run_at").isoformat()
            canonical_created = parse_shanghai_datetime(created_raw, field_name="created_at").isoformat()
            canonical_fired_key = (
                parse_shanghai_datetime(fired_key_raw, field_name="last_fired_key").isoformat()
                if fired_key_raw
                else ""
            )
            canonical_fired_at = (
                parse_shanghai_datetime(fired_at_raw, field_name="last_fired_at").isoformat()
                if fired_at_raw
                else ""
            )
            if typed_kind == "brief":
                _validate_brief(typed_stype, spec_raw, payload)
            if typed_stype == "once":
                canonical_spec = parse_shanghai_datetime(spec_raw, field_name="spec").isoformat()
            elif typed_stype == "daily":
                _, _, canonical_spec = _parse_hhmm(spec_raw)
            elif typed_stype == "weekly":
                _, _, _, canonical_spec = _parse_weekly_spec(spec_raw)
            else:
                _, canonical_spec = _parse_interval_minutes(spec_raw)
        except ValueError as exc:
            raise ScheduleStoreError(f"调度文件损坏（{ctx}）：{exc}") from exc

        return ScheduledJob(
            job_id=job_id,
            chat_id=chat_id,
            kind=typed_kind,
            schedule_type=typed_stype,
            spec=canonical_spec,
            payload=payload,
            next_run_at=canonical_next,
            status=typed_status,
            created_at=canonical_created,
            last_fired_key=canonical_fired_key,
            last_fired_at=canonical_fired_at,
            last_error=last_error,
        )

    # 从磁盘读取调度任务表：仅文件不存在时返回空表，其余一切 I/O、编码、版本与数据损坏均 fail-loud
    def _load_from_disk(self) -> list[ScheduledJob]:
        if not self.path.exists():
            return []
        try:
            raw_text = self.path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise ScheduleStoreError(f"无法读取调度文件（{self.path}）：{exc}") from exc
        try:
            decoded = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise ScheduleStoreError(f"调度文件 JSON 损坏（{self.path}）：{exc}") from exc
        if not isinstance(decoded, dict) or not isinstance(decoded.get("jobs"), list):
            raise ScheduleStoreError(f"调度文件格式非法（{self.path}）：根节点必须为包含 jobs 数组的对象。")
        if "version" in decoded:
            ver = decoded["version"]
            if isinstance(ver, bool) or not isinstance(ver, int) or ver != 1:
                raise ScheduleStoreError(f"调度文件版本不支持（{self.path}）：version={ver!r}，仅支持 1。")

        seen_ids: set[str] = set()
        loaded: list[ScheduledJob] = []
        for idx, item in enumerate(decoded["jobs"]):
            job = self._parse_disk_job(item, idx)
            if job.job_id in seen_ids:
                raise ScheduleStoreError(
                    f"调度文件损坏（{self.path} jobs[{idx}]）：重复的 job_id={job.job_id!r}。"
                )
            seen_ids.add(job.job_id)
            loaded.append(job)
        return loaded

    # 候选提交：先校验候选快照唯一性并原子落盘，成功后才替换内存中的 _jobs（SCH-002）
    def _commit_candidate(self, candidate: list[ScheduledJob]) -> None:
        if len({j.job_id for j in candidate}) != len(candidate):
            raise ScheduleStoreError("候选调度快照存在重复 job_id，拒绝提交。")
        serialized = json.dumps({"version": 1, "jobs": [j.to_dict() for j in candidate]}, ensure_ascii=False, indent=2) + "\n"
        atomic_write_text(self.path, serialized)
        self._jobs = candidate

    # 通用单条目候选更新辅助：定位 job_id、通过 updater 生成新快照并先写盘后换内存
    def _update_job(
        self,
        job_id: str,
        updater: Callable[[ScheduledJob], ScheduledJob],
        *,
        missing_exc: type[Exception] = KeyError,
    ) -> ScheduledJob:
        candidate: list[ScheduledJob] = []
        updated: ScheduledJob | None = None
        for job in self._jobs:
            if job.job_id == job_id:
                updated = updater(job)
                candidate.append(updated)
            else:
                candidate.append(job)
        if updated is None:
            raise missing_exc(f"未找到定时任务：{job_id!r}")
        self._commit_candidate(candidate)
        return updated

    # 返回全部或指定会话的任务列表快照
    def list_jobs(self, *, chat_id: str | None = None, active_only: bool = False) -> list[ScheduledJob]:
        result = list(self._jobs)
        if chat_id is not None:
            result = [j for j in result if j.chat_id == chat_id]
        if active_only:
            result = [j for j in result if j.status == "active"]
        return result

    # 按 job_id 精确查询单条任务，不存在时抛 KeyError
    def get_job(self, job_id: str) -> ScheduledJob:
        for job in self._jobs:
            if job.job_id == job_id:
                return job
        raise KeyError(f"未找到定时任务：{job_id!r}")

    # 新建定时任务并按候选提交落盘，返回新创建的 ScheduledJob
    def add_job(
        self,
        *,
        chat_id: str,
        kind: str,
        schedule_type: str,
        spec: str,
        payload: str,
        now: datetime | None = None,
    ) -> ScheduledJob:
        clean_chat = str(chat_id or "").strip()
        clean_kind = str(kind or "").strip()
        clean_type = str(schedule_type or "").strip()
        clean_payload = str(payload or "").strip()
        if not clean_chat:
            raise ValueError("chat_id 不能为空。")
        if clean_kind not in VALID_JOB_KINDS:
            raise ValueError(f"非法 kind：{kind!r}，仅允许 {sorted(VALID_JOB_KINDS)}。")
        if not clean_payload:
            raise ValueError("任务内容 payload 不能为空。")
        ref_now = to_shanghai_datetime(now if now is not None else self._now_fn())
        canonical_spec, next_dt = normalize_schedule_spec(clean_type, spec, now=ref_now)

        if clean_kind == "brief":
            _validate_brief(clean_type, canonical_spec, clean_payload)
            for old in self.list_jobs(chat_id=clean_chat, active_only=True):
                if old.kind == "brief":
                    if (old.spec, old.payload) == (canonical_spec, clean_payload):
                        return old
                    # 一次提交更新偏好，避免先取消再创建时写失败丢失订阅
                    return self._update_job(old.job_id, lambda j: replace(
                        j, spec=canonical_spec, payload=clean_payload, next_run_at=next_dt.isoformat(), last_error="",
                    ))
        if sum(1 for j in self._jobs if j.status == "active") >= self._max_active_jobs:
            raise ValueError(f"活跃定时任务数量已达上限（{self._max_active_jobs}），请先取消过期或无用任务。")
        existing_ids = {j.job_id for j in self._jobs}
        job_id = f"job-{uuid.uuid4().hex[:8]}"
        while job_id in existing_ids:
            job_id = f"job-{uuid.uuid4().hex[:8]}"
        typed_kind = _narrow_job_kind(clean_kind)
        typed_stype = _narrow_schedule_type(clean_type)
        new_job = ScheduledJob(
            job_id=job_id,
            chat_id=clean_chat,
            kind=typed_kind,
            schedule_type=typed_stype,
            spec=canonical_spec,
            payload=clean_payload,
            next_run_at=next_dt.isoformat(),
            status="active",
            created_at=ref_now.isoformat(),
        )
        self._commit_candidate([*self._jobs, new_job])
        return new_job

    # 取消指定会话拥有的活跃定时任务（严格校验 chat_id 归属权并按候选提交落盘）
    def cancel_job(self, job_id: str, *, chat_id: str) -> ScheduledJob:
        clean_id = str(job_id or "").strip()
        clean_chat = str(chat_id or "").strip()

        # 校验归属权与活跃态后返回已取消快照
        def _cancel(job: ScheduledJob) -> ScheduledJob:
            if job.chat_id != clean_chat:
                raise ValueError(f"无权取消不属于当前会话的任务：{clean_id!r}")
            if job.status != "active":
                raise ValueError(f"任务 {clean_id!r} 当前状态为 {job.status}，无需重复取消。")
            return replace(job, status="cancelled")

        return self._update_job(clean_id, _cancel, missing_exc=ValueError)

    # 在真实触发成功后推进任务的幂等触发键、下次运行时间或完成态并清空历史报错
    def mark_fired(
        self,
        job_id: str,
        *,
        fired_key: str,
        fired_at: str,
        next_run_at: str | None = None,
        completed: bool = False,
    ) -> ScheduledJob:
        # 构造触发完成后的新任务快照
        def _mark(job: ScheduledJob) -> ScheduledJob:
            return replace(
                job,
                next_run_at=next_run_at if next_run_at is not None else job.next_run_at,
                status="completed" if (completed and job.status == "active") else job.status,
                last_fired_key=fired_key,
                last_fired_at=fired_at,
                last_error="",
            )

        return self._update_job(job_id, _mark)

    # 可选地跳过耗尽重试预算的批次，保留最近一次失败供用户查询，不冒充成功投递
    def record_error(self, job_id: str, error_text: str, *, retry_at: str | None = None) -> ScheduledJob:
        clean_err = redact_error_tokens(str(error_text or "").strip())[:300]
        return self._update_job(job_id, lambda job: replace(job, last_error=clean_err, next_run_at=retry_at or job.next_run_at))
