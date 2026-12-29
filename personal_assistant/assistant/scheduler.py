"""Layer 3 纯异步定时调度执行引擎、周期巡检服务（SchedulerService）与工具集重导出。"""
from __future__ import annotations

import asyncio
import inspect
import sys
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal, TextIO

from personal_assistant.ai.providers.http import redact_error_tokens
from personal_assistant.assistant.async_bg_runner import AsyncPeriodicLoop
from personal_assistant.assistant.background_turn import BackgroundTurnResult
from personal_assistant.assistant.builtin_tools import SchedulerToolsetProvider
from personal_assistant.assistant.events import EventBus, ScheduleFired, StateChanged
from personal_assistant.assistant.schedule_store import (
    JobKind,
    ScheduleStore,
    ScheduleStoreError,
    ScheduledJob,
    compute_next_run_at,
    format_jobs_list,
    parse_shanghai_datetime,
    to_shanghai_datetime,
)
from personal_assistant.shared.primitives import require_non_negative_float

TickAction = Literal["fired", "deferred_busy", "aborted", "failed"]
DEFAULT_RETRY_BASE_SECONDS = 10.0
DEFAULT_RETRY_MAX_SECONDS = 300.0
DELAYED_NOTIFY_THRESHOLD = timedelta(minutes=15)
_MAX_BACKOFF_EXP = 30
_MAX_BRIEF_ATTEMPTS = 3

DeliverJobFn = Callable[[str, str], None | Awaitable[None]]
AppendProactiveFn = Callable[[ScheduledJob, str, str], int | Awaitable[int]]
RunBackgroundTurnFn = Callable[..., BackgroundTurnResult | Awaitable[BackgroundTurnResult]]

__all__ = [
    "AppendProactiveFn",
    "DELAYED_NOTIFY_THRESHOLD",
    "DeliverJobFn",
    "RunBackgroundTurnFn",
    "ScheduleStore",
    "ScheduledJob",
    "SchedulerEngine",
    "SchedulerService",
    "SchedulerTickOutcome",
    "SchedulerToolsetProvider",
    "format_jobs_list",
    "format_notify_payload",
]


# 当 notify 提醒因停机/重启延迟超过 15 分钟时，自动前置原定北京时间标注，避免用户误判语义
def format_notify_payload(payload: str, *, due_dt: datetime, ref_now: datetime) -> str:
    due_local = to_shanghai_datetime(due_dt)
    now_local = to_shanghai_datetime(ref_now)
    if now_local - due_local > DELAYED_NOTIFY_THRESHOLD:
        return f"[延迟触发，原定 {due_local.strftime('%m-%d %H:%M')}] {payload}"
    return payload


# 兼容调用同步或异步外部回调并返回最终结果
async def _call_maybe_async(func: Callable[..., object], *args: object, **kwargs: object) -> object:
    result = func(*args, **kwargs)
    if inspect.isawaitable(result):
        return await result
    return result


# 单次调度 tick 对某条到期任务的执行结果记录
@dataclass(frozen=True)
class SchedulerTickOutcome:
    job_id: str
    chat_id: str
    kind: JobKind
    action: TickAction
    detail: str = ""


# 真实送达时刻决定下一周期，延迟补写历史不能移动它。
@dataclass(frozen=True)
class _DeliveredSlot:
    due_key: str
    delivered_at: datetime
    pending_text: str | None = None


# 纯异步单线程定时调度执行引擎：按时刻推进到期任务、主对话忙时让位、投递后幂等防刷屏、失败指数退避与事件广播
class SchedulerEngine:
    # 绑定存储、忙态检查、通道送达、主动投影、隔离后台回合、可选事件总线与逻辑时钟（零线程锁、零硬编码通道名）
    def __init__(
        self,
        *,
        store: ScheduleStore,
        is_busy: Callable[[str], bool],
        deliver: DeliverJobFn,
        append_proactive: AppendProactiveFn,
        projection_time: Callable[[str, str], Awaitable[datetime | None]],
        run_background_turn: RunBackgroundTurnFn,
        build_brief: Callable[[ScheduledJob, datetime], Awaitable[str]] | None = None,
        chat_id: str | None = None,
        chat_filter: Callable[[str], bool] | None = None,
        now_fn: Callable[[], datetime] | None = None,
        retry_base_seconds: float = DEFAULT_RETRY_BASE_SECONDS,
        retry_max_seconds: float = DEFAULT_RETRY_MAX_SECONDS,
        bus: EventBus | None = None,
        log_stream: TextIO | None = None,
    ) -> None:
        self.store = store
        self._is_busy = is_busy
        self._deliver = deliver
        self._append_proactive = append_proactive
        self._projection_time = projection_time
        self._run_background_turn = run_background_turn
        self._build_brief = build_brief
        self._chat_id = (chat_id.strip() or None) if chat_id is not None else None
        self._chat_filter = chat_filter
        self._now_fn = now_fn if now_fn is not None else store.now
        self._retry_base = require_non_negative_float(retry_base_seconds, "retry_base_seconds")
        self._retry_max = require_non_negative_float(retry_max_seconds, "retry_max_seconds")
        if self._retry_base <= 0 or self._retry_max < self._retry_base:
            raise ValueError("retry_base_seconds 必须 > 0 且 <= retry_max_seconds。")
        self._bus = bus
        self._log_stream = log_stream if log_stream is not None else sys.stderr
        self._tick_lock = asyncio.Lock()
        self._retry_state: dict[str, tuple[int, datetime]] = {}
        self._delivered_slots: dict[str, _DeliveredSlot] = {}

    # 失败时记录退避截止时刻与连续失败次数（指数位封顶防溢出，防止瞬态故障紧循环猛撞接口）
    def _record_backoff(self, job_id: str, ref_now: datetime) -> None:
        prev_failures = self._retry_state.get(job_id, (0, ref_now))[0]
        failures = prev_failures + 1
        exp = min(failures - 1, _MAX_BACKOFF_EXP)
        delay = min(self._retry_max, self._retry_base * (1 << exp))
        self._retry_state[job_id] = (failures, ref_now + timedelta(seconds=delay))

    # 基于全量活跃任务清理退避与已投递幂等状态（必须在 chat_filter 前执行，防切主通道误清他通道防重推状态）
    def _prune_retry_state(self, active_ids: set[str]) -> None:
        stale = [jid for jid in self._retry_state if jid not in active_ids]
        for jid in stale:
            del self._retry_state[jid]
        stale_slots = [jid for jid in self._delivered_slots if jid not in active_ids]
        for jid in stale_slots:
            del self._delivered_slots[jid]

    # 联网、筛选和外发都可能跨过改订时刻，旧任务不得覆盖新时间或复用旧失败预算
    def _superseded_brief(self, job: ScheduledJob) -> SchedulerTickOutcome | None:
        if job.kind != "brief" or self.store.get_job(job.job_id) == job:
            return None
        self._clear_backoff(job.job_id)
        return SchedulerTickOutcome(job.job_id, job.chat_id, job.kind, "aborted", "订阅已变更")

    # 统一失败收口：先写内存退避（绝不被满盘阻断），再尽力落盘脱敏错误信息并可选记脱敏日志
    def _handle_job_failure(
        self,
        job: ScheduledJob,
        exc: Exception,
        *,
        ref_now: datetime,
        log_context: str = "",
    ) -> SchedulerTickOutcome:
        if stale := self._superseded_brief(job):
            return stale
        self._record_backoff(job.job_id, ref_now)
        err_msg = redact_error_tokens(f"{type(exc).__name__}: {exc}")
        if log_context:
            print(
                f"[scheduler] 任务 `{job.job_id}` {log_context}：{err_msg}",
                file=self._log_stream,
                flush=True,
            )
        try:
            # 付费筛选避免整上午反复执行。已投递的补写仍保留原槽位
            if (job.kind == "brief" and job.job_id not in self._delivered_slots
                    and self._retry_state[job.job_id][0] >= _MAX_BRIEF_ATTEMPTS):
                retry_at = compute_next_run_at("daily", job.spec, after=ref_now)
                self.store.record_error(job.job_id, err_msg, retry_at=retry_at.isoformat())
                self._clear_backoff(job.job_id)
            else:
                self.store.record_error(job.job_id, err_msg)
        except (OSError, ScheduleStoreError):
            pass
        return SchedulerTickOutcome(
            job_id=job.job_id,
            chat_id=job.chat_id,
            kind=job.kind,
            action="failed",
            detail=err_msg,
        )

    # 成功触发后清理该任务的瞬态退避与已投递幂等记录
    def _clear_backoff(self, job_id: str) -> None:
        self._retry_state.pop(job_id, None)
        self._delivered_slots.pop(job_id, None)

    # 投影已提交但通知被取消时，优先采用数据库回执，避免补写两次。
    async def _recover_notification(self, job: ScheduledJob) -> datetime | None:
        recorded = await self._projection_time(job.job_id, job.next_run_at)
        slot = self._delivered_slots.get(job.job_id)
        if recorded is not None or slot is None or slot.due_key != job.next_run_at:
            return recorded
        if slot.pending_text is not None:
            await self._project_notification(job, slot.pending_text, slot.delivered_at)
        return slot.delivered_at

    # 先保留待补正文，只有投影成功才能丢弃它。
    async def _project_notification(self, job: ScheduledJob, text: str, stamp: datetime) -> None:
        self._delivered_slots[job.job_id] = _DeliveredSlot(job.next_run_at, stamp, text)
        await _call_maybe_async(self._append_proactive, job, text, stamp.isoformat())
        self._delivered_slots[job.job_id] = _DeliveredSlot(job.next_run_at, stamp)

    # 判断任务当前是否处于失败退避冷却期内
    def _in_backoff(self, job_id: str, ref_now: datetime) -> bool:
        entry = self._retry_state.get(job_id)
        return entry is not None and ref_now < entry[1]

    # 若已绑定未关闭 EventBus，广播 ScheduleFired 与极简 jobs 状态变更通知
    async def _publish_fired_events(
        self,
        job: ScheduledJob,
        *,
        due_key: str,
        fired_at: str,
    ) -> None:
        if self._bus is None or self._bus.closed:
            return
        await self._bus.publish(
            ScheduleFired(
                job_id=job.job_id,
                chat_id=job.chat_id,
                kind=job.kind,
                due_key=due_key,
                payload=job.payload,
                due_at=due_key,
                fired_at=fired_at,
            )
        )
        await self._bus.publish(
            StateChanged(
                scope="jobs",
                chat_id=job.chat_id,
                detail=f"fired:{job.job_id}",
            )
        )

    # 执行单次纯异步到期巡检与分发（协程锁串行防重入，逐条复核实时存储状态避免误发中途已取消任务）
    async def tick(self, *, now: datetime | None = None) -> list[SchedulerTickOutcome]:
        wall_clock = now is None
        async with self._tick_lock:
            ref_now = to_shanghai_datetime(now if now is not None else self._now_fn())
            all_active = self.store.list_jobs(chat_id=self._chat_id, active_only=True)
            self._prune_retry_state({j.job_id for j in all_active})
            filtered_active = (
                [j for j in all_active if self._chat_filter(j.chat_id)]
                if self._chat_filter is not None
                else all_active
            )
            active_jobs = sorted(filtered_active, key=lambda j: (j.next_run_at, j.job_id))
            outcomes: list[SchedulerTickOutcome] = []

            for job in active_jobs:
                try:
                    current = self.store.get_job(job.job_id)
                except KeyError:
                    continue
                if current.status != "active":
                    continue
                if self._chat_filter is not None and not self._chat_filter(current.chat_id):
                    continue
                due_dt = parse_shanghai_datetime(current.next_run_at, field_name="next_run_at")
                if due_dt > ref_now or current.last_fired_key == current.next_run_at:
                    continue
                if self._in_backoff(current.job_id, ref_now):
                    continue
                if current.kind in {"notify", "brief"}:
                    try:
                        recorded = await self._recover_notification(current)
                    except Exception as exc:
                        outcomes.append(self._handle_job_failure(current, exc, ref_now=ref_now))
                        continue
                    # 查库期间订阅和通道状态可能改变，取消的任务不能继续外发。
                    if self.store.get_job(current.job_id) != current:
                        continue
                    if self._chat_filter is not None and not self._chat_filter(current.chat_id):
                        continue
                    if recorded is not None:
                        # 按原投影时间补记，避免跨日恢复把今天也当作已经发送。
                        try:
                            recovered = self._mark_fired(current, recorded)
                        except Exception as exc:
                            outcomes.append(self._handle_job_failure(current, exc, ref_now=ref_now))
                            continue
                        self._clear_backoff(current.job_id)
                        if recovered.status != "active" or parse_shanghai_datetime(
                            recovered.next_run_at, field_name="next_run_at"
                        ) > ref_now:
                            await self._publish_fired_events(current, due_key=current.next_run_at, fired_at=recorded.isoformat())
                            outcomes.append(SchedulerTickOutcome(current.job_id, current.chat_id, current.kind, "fired"))
                            continue
                        current = recovered
                if self._is_busy(current.chat_id):
                    outcomes.append(
                        SchedulerTickOutcome(
                            job_id=current.job_id,
                            chat_id=current.chat_id,
                            kind=current.kind,
                            action="deferred_busy",
                            detail="主会话忙碌，自动让位等待下次巡检",
                        )
                    )
                    continue
                outcomes.append(
                    await self._execute_due_job(
                        current,
                        ref_now=ref_now,
                        wall_clock=wall_clock,
                    )
                )
            return outcomes

    # 正常发送与重启补记采用同一周期计算，停机多天仍只补发一次。
    def _mark_fired(self, job: ScheduledJob, stamp: datetime) -> ScheduledJob:
        once = job.schedule_type == "once"
        next_dt = None if once else compute_next_run_at(job.schedule_type, job.spec, after=stamp)
        return self.store.mark_fired(
            job.job_id, fired_key=job.next_run_at, fired_at=stamp.isoformat(),
            next_run_at=next_dt.isoformat() if next_dt else None, completed=once,
        )

    # 执行单条已到期任务：提醒与早报共用送达回执，run 走隔离后台回合；投递后若异常/取消则记住槽位防重推刷屏
    async def _execute_due_job(
        self,
        job: ScheduledJob,
        *,
        ref_now: datetime,
        wall_clock: bool,
    ) -> SchedulerTickOutcome:
        due_key = job.next_run_at
        delivered_slot = self._delivered_slots.get(job.job_id)

        # 投影和下次触发共用一个时间戳，避免慢投递跨过下个到期点时重启重发。
        def completion_time() -> datetime:
            return max(ref_now, to_shanghai_datetime(self._now_fn())) if wall_clock else ref_now

        projected_at = None
        if job.kind in {"notify", "brief"}:
            due_dt = parse_shanghai_datetime(job.next_run_at, field_name="next_run_at")
            if job.kind == "brief":
                notify_text = ""
                # 跨日重启需等到今天的订阅时刻，中午后不补发。
                if job.spec <= ref_now.strftime("%H:%M") < "12:00":
                    try:
                        if self._build_brief is None:
                            raise RuntimeError("当前调度器未配置早报服务")
                        async with asyncio.timeout(60):
                            notify_text = await self._build_brief(job, ref_now)
                    except Exception as exc:
                        return self._handle_job_failure(job, exc, ref_now=ref_now)
                    if stale := self._superseded_brief(job):
                        return stale
                    if wall_clock and to_shanghai_datetime(self._now_fn()) >= ref_now.replace(hour=12, minute=0, second=0):
                        notify_text = ""
                    if notify_text and self._is_busy(job.chat_id):
                        return SchedulerTickOutcome(job.job_id, job.chat_id, job.kind, "deferred_busy")
            else:
                notify_text = format_notify_payload(job.payload, due_dt=due_dt, ref_now=ref_now)
            if notify_text:
                try:
                    await _call_maybe_async(self._deliver, job.chat_id, notify_text)
                except Exception as exc:  # noqa: BLE001
                    return self._handle_job_failure(job, exc, ref_now=ref_now)
                projected_at = completion_time()
                try:
                    await self._project_notification(job, notify_text, projected_at)
                except Exception as exc:  # noqa: BLE001
                    return self._handle_job_failure(
                        job,
                        exc,
                        ref_now=ref_now,
                        log_context="外部投递成功后写入主动消息失败（后续仅重试落库，绝不重复推送）",
                    )
        elif delivered_slot is None or delivered_slot.due_key != due_key:
            delivered_in_run = 0

            # 追踪后台 run 回合真实外发次数，首条送达后立刻登记槽位，防止收尾异常或取消触发重跑重推
            async def _tracked_run_deliver(text: str, cid: str = job.chat_id) -> None:
                nonlocal delivered_in_run
                await _call_maybe_async(self._deliver, cid, text)
                delivered_in_run += 1
                self._delivered_slots[job.job_id] = _DeliveredSlot(due_key, ref_now)

            try:
                raw_res = await _call_maybe_async(
                    self._run_background_turn,
                    job.payload,
                    target_chat_id=job.chat_id,
                    deliver=_tracked_run_deliver,
                    purpose="scheduled_run",
                    skip_if_busy=True,
                )
                assert isinstance(raw_res, BackgroundTurnResult)
                res = raw_res
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                if delivered_in_run > 0:
                    safe_err = redact_error_tokens(f"{type(exc).__name__}: {exc}")
                    print(
                        f"[scheduler] 后台任务 `{job.job_id}` 已推送 {delivered_in_run} 条后收尾异常（直接提交防重推）：{safe_err}",
                        file=self._log_stream,
                        flush=True,
                    )
                    self._delivered_slots[job.job_id] = _DeliveredSlot(due_key, ref_now)
                else:
                    return self._handle_job_failure(job, exc, ref_now=ref_now)
            else:
                if (
                    (res.busy_skipped or res.busy_deferred_push)
                    and not res.pushed_messages
                    and delivered_in_run == 0
                ):
                    return SchedulerTickOutcome(
                        job_id=job.job_id,
                        chat_id=job.chat_id,
                        kind=job.kind,
                        action="deferred_busy",
                        detail="后台回合检测到主会话忙碌，已让位",
                    )
                if res.aborted and not res.pushed_messages and delivered_in_run == 0:
                    return SchedulerTickOutcome(
                        job_id=job.job_id,
                        chat_id=job.chat_id,
                        kind=job.kind,
                        action="aborted",
                        detail=res.abort_reason or "调度任务已中止",
                    )
                self._delivered_slots[job.job_id] = _DeliveredSlot(due_key, ref_now)

        if stale := self._superseded_brief(job):
            return stale
        completion_now = projected_at or completion_time()
        now_iso = completion_now.isoformat()
        try:
            self._mark_fired(job, completion_now)
        except Exception as exc:  # noqa: BLE001
            return self._handle_job_failure(
                job,
                exc,
                ref_now=completion_now,
                log_context="投递成功后 mark_fired 落盘失败（后续仅重试标记，绝不重复推送）",
            )
        self._clear_backoff(job.job_id)
        await self._publish_fired_events(job, due_key=due_key, fired_at=now_iso)
        return SchedulerTickOutcome(job_id=job.job_id, chat_id=job.chat_id, kind=job.kind, action="fired")


# 纯异步周期定时调度服务：基于 AsyncPeriodicLoop 驱动，支持 wake() 立即唤醒与有界 aclose() 停机
class SchedulerService(AsyncPeriodicLoop):
    # 绑定 SchedulerEngine、轮询间隔秒数与可选日志输出流
    def __init__(
        self,
        engine: SchedulerEngine,
        *,
        poll_interval: float = 5.0,
        log_stream: TextIO | None = None,
    ) -> None:
        self.engine = engine
        super().__init__(
            poll_interval=poll_interval,
            task_name="my-helper-scheduler-service",
            log_prefix="scheduler",
            log_stream=log_stream,
        )

    # 单轮异步定时调度巡检入口
    async def _run_iteration(self) -> None:
        await self.engine.tick()
