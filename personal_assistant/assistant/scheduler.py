"""Layer 3 定时调度执行引擎、非阻塞守护线程与聊天工具集（schedule_job / list_jobs / cancel_job）。"""
from __future__ import annotations

import sys
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal, TextIO

from personal_assistant.agent.tools import Tool, ToolExecutionResult, ToolsetProvider
from personal_assistant.ai import AbortSignal
from personal_assistant.ai.providers.http import redact_error_tokens
from personal_assistant.assistant.background_turn import BackgroundTurnResult
from personal_assistant.assistant.bg_runner import PeriodicDaemon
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
from personal_assistant.assistant.tool_definitions import ToolDefinition, wrap_tool_definition
from personal_assistant.shared.primitives import (
    now_shanghai,
    require_non_negative_float,
)

TickAction = Literal["fired", "deferred_busy", "aborted", "failed"]
DEFAULT_RETRY_BASE_SECONDS = 10.0
DEFAULT_RETRY_MAX_SECONDS = 300.0
DELAYED_NOTIFY_THRESHOLD = timedelta(minutes=15)
_MAX_BACKOFF_EXP = 30

__all__ = [
    "DELAYED_NOTIFY_THRESHOLD",
    "ScheduleStore",
    "ScheduledJob",
    "SchedulerDaemon",
    "SchedulerEngine",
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


# 单次调度 tick 对某条到期任务的执行结果记录
@dataclass(frozen=True)
class SchedulerTickOutcome:
    job_id: str
    chat_id: str
    kind: JobKind
    action: TickAction
    detail: str = ""


# 定时调度执行引擎：按时刻推进到期任务、主对话忙时让位、先送达后提交、失败指数退避与停机非雪崩
class SchedulerEngine:
    # 绑定存储、忙态检查、通道送达、主动投影、隔离后台回合与逻辑时钟回调
    def __init__(
        self,
        *,
        store: ScheduleStore,
        is_busy: Callable[[str], bool],
        deliver: Callable[[str, str], None],
        append_proactive: Callable[[str, str, str], int],
        run_background_turn: Callable[..., BackgroundTurnResult],
        chat_id: str | None = None,
        chat_filter: Callable[[str], bool] | None = None,
        now_fn: Callable[[], datetime] | None = None,
        retry_base_seconds: float = DEFAULT_RETRY_BASE_SECONDS,
        retry_max_seconds: float = DEFAULT_RETRY_MAX_SECONDS,
        log_stream: TextIO | None = None,
    ) -> None:
        self.store = store
        self._is_busy = is_busy
        self._deliver = deliver
        self._append_proactive = append_proactive
        self._run_background_turn = run_background_turn
        self._chat_id = (chat_id.strip() or None) if chat_id is not None else None
        self._chat_filter = chat_filter
        self._now_fn = now_fn if now_fn is not None else now_shanghai
        self._retry_base = require_non_negative_float(retry_base_seconds, "retry_base_seconds")
        self._retry_max = require_non_negative_float(retry_max_seconds, "retry_max_seconds")
        if self._retry_base <= 0 or self._retry_max < self._retry_base:
            raise ValueError("retry_base_seconds 必须 > 0 且 <= retry_max_seconds。")
        self._log_stream = log_stream if log_stream is not None else sys.stderr
        self._tick_lock = threading.Lock()
        self._retry_lock = threading.Lock()
        self._retry_state: dict[str, tuple[int, datetime]] = {}
        # 记录已成功外发但尚未完成落库/标记的槽位：job_id -> (due_key, pending_proactive_text, needs_proactive)
        self._delivered_slots: dict[str, tuple[str, str, bool]] = {}

    # 失败时记录退避截止时刻与连续失败次数（指数位封顶防溢出，防止瞬态故障紧循环猛撞接口）
    def _record_backoff(self, job_id: str, ref_now: datetime) -> None:
        with self._retry_lock:
            prev_failures = self._retry_state.get(job_id, (0, ref_now))[0]
            failures = prev_failures + 1
            exp = min(failures - 1, _MAX_BACKOFF_EXP)
            delay = min(self._retry_max, self._retry_base * (1 << exp))
            self._retry_state[job_id] = (failures, ref_now + timedelta(seconds=delay))

    # 清理已不再活跃任务的退避与已投递幂等状态，避免长期运行后内存表缓慢增长
    def _prune_retry_state(self, active_ids: set[str]) -> None:
        with self._retry_lock:
            stale = [jid for jid in self._retry_state if jid not in active_ids]
            for jid in stale:
                del self._retry_state[jid]
            stale_slots = [jid for jid in self._delivered_slots if jid not in active_ids]
            for jid in stale_slots:
                del self._delivered_slots[jid]

    # 统一失败收口：先写内存退避（绝不被满盘阻断），再尽力落盘脱敏错误信息并可选记脱敏日志
    def _handle_job_failure(
        self,
        job: ScheduledJob,
        exc: Exception,
        *,
        ref_now: datetime,
        log_context: str = "",
    ) -> SchedulerTickOutcome:
        self._record_backoff(job.job_id, ref_now)
        err_msg = redact_error_tokens(f"{type(exc).__name__}: {exc}")
        if log_context:
            print(
                f"[scheduler] 任务 `{job.job_id}` {log_context}：{err_msg}",
                file=self._log_stream,
                flush=True,
            )
        try:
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
        with self._retry_lock:
            self._retry_state.pop(job_id, None)
            self._delivered_slots.pop(job_id, None)

    # 记录已成功外发的槽位状态，防止投递后 SQLite/磁盘故障重试时重复推送刷屏
    def _record_delivered_slot(
        self,
        job_id: str,
        due_key: str,
        *,
        pending_text: str,
        needs_proactive: bool,
    ) -> None:
        with self._retry_lock:
            self._delivered_slots[job_id] = (due_key, pending_text, needs_proactive)

    # 读取指定任务在当前 due_key 槽位是否已完成外部投递，返回 (pending_text, needs_proactive) 或 None
    def _get_delivered_slot(self, job_id: str, due_key: str) -> tuple[str, bool] | None:
        with self._retry_lock:
            entry = self._delivered_slots.get(job_id)
            if entry is not None and entry[0] == due_key:
                return entry[1], entry[2]
            return None

    # 判断任务当前是否处于失败退避冷却期内
    def _in_backoff(self, job_id: str, ref_now: datetime) -> bool:
        with self._retry_lock:
            entry = self._retry_state.get(job_id)
            return entry is not None and ref_now < entry[1]

    # 执行单次到期巡检与分发（串行加锁防重入，逐条复核实时存储状态避免误发中途已取消任务）
    def tick(
        self,
        *,
        now: datetime | None = None,
        abort_signal: AbortSignal | None = None,
    ) -> list[SchedulerTickOutcome]:
        wall_clock = now is None
        with self._tick_lock:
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
                if abort_signal is not None and abort_signal.aborted:
                    break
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
                    self._execute_due_job(
                        current,
                        ref_now=ref_now,
                        wall_clock=wall_clock,
                        abort_signal=abort_signal,
                    )
                )
            return outcomes

    # 执行单条已到期任务：notify 先送达后投影再提交，run 走隔离后台回合；投递后若落盘失败则记住槽位防二次推送刷屏
    def _execute_due_job(
        self,
        job: ScheduledJob,
        *,
        ref_now: datetime,
        wall_clock: bool,
        abort_signal: AbortSignal | None,
    ) -> SchedulerTickOutcome:
        due_key = job.next_run_at
        delivered_slot = self._get_delivered_slot(job.job_id, due_key)

        if delivered_slot is not None:
            pending_text, needs_proactive = delivered_slot
            if needs_proactive:
                try:
                    self._append_proactive(job.chat_id, pending_text, ref_now.isoformat())
                except Exception as exc:  # noqa: BLE001
                    return self._handle_job_failure(
                        job,
                        exc,
                        ref_now=ref_now,
                        log_context="投递后补写主动消息落库仍失败（已跳过重复外发）",
                    )
                self._record_delivered_slot(
                    job.job_id, due_key, pending_text="", needs_proactive=False
                )
        elif job.kind == "notify":
            due_dt = parse_shanghai_datetime(job.next_run_at, field_name="next_run_at")
            notify_text = format_notify_payload(job.payload, due_dt=due_dt, ref_now=ref_now)
            try:
                self._deliver(job.chat_id, notify_text)
            except Exception as exc:  # noqa: BLE001
                return self._handle_job_failure(job, exc, ref_now=ref_now)
            self._record_delivered_slot(
                job.job_id, due_key, pending_text=notify_text, needs_proactive=True
            )
            try:
                self._append_proactive(job.chat_id, notify_text, ref_now.isoformat())
            except Exception as exc:  # noqa: BLE001
                return self._handle_job_failure(
                    job,
                    exc,
                    ref_now=ref_now,
                    log_context="外部投递成功后写入主动消息失败（后续仅重试落库，绝不重复推送）",
                )
            self._record_delivered_slot(
                job.job_id, due_key, pending_text="", needs_proactive=False
            )
        else:
            delivered_in_run = 0

            # 追踪后台 run 回合真实外发次数，确保已送达后若收尾抛错不再重跑重推
            def _tracked_run_deliver(text: str, cid: str = job.chat_id) -> None:
                nonlocal delivered_in_run
                self._deliver(cid, text)
                delivered_in_run += 1

            try:
                res = self._run_background_turn(
                    job.payload,
                    target_chat_id=job.chat_id,
                    deliver=_tracked_run_deliver,
                    purpose="scheduled_run",
                    skip_if_busy=True,
                    abort_signal=abort_signal,
                )
            except Exception as exc:  # noqa: BLE001
                if delivered_in_run > 0:
                    safe_err = redact_error_tokens(f"{type(exc).__name__}: {exc}")
                    print(
                        f"[scheduler] 后台任务 `{job.job_id}` 已推送 {delivered_in_run} 条后收尾异常（直接提交防重推）：{safe_err}",
                        file=self._log_stream,
                        flush=True,
                    )
                    self._record_delivered_slot(
                        job.job_id, due_key, pending_text="", needs_proactive=False
                    )
                else:
                    return self._handle_job_failure(job, exc, ref_now=ref_now)
            else:
                if (res.busy_skipped or res.busy_deferred_push) and not res.pushed_messages and delivered_in_run == 0:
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
                        detail=res.abort_reason or "守护进程停机中止",
                    )
                self._record_delivered_slot(
                    job.job_id, due_key, pending_text="", needs_proactive=False
                )

        completion_now = max(ref_now, to_shanghai_datetime(self._now_fn())) if wall_clock else ref_now
        now_iso = completion_now.isoformat()
        try:
            if job.schedule_type == "once":
                self.store.mark_fired(job.job_id, fired_key=due_key, fired_at=now_iso, completed=True)
            else:
                next_dt = compute_next_run_at(job.schedule_type, job.spec, after=completion_now)
                self.store.mark_fired(
                    job.job_id,
                    fired_key=due_key,
                    fired_at=now_iso,
                    next_run_at=next_dt.isoformat(),
                    completed=False,
                )
        except Exception as exc:  # noqa: BLE001
            return self._handle_job_failure(
                job,
                exc,
                ref_now=completion_now,
                log_context="投递成功后 mark_fired 落盘失败（后续仅重试标记，绝不重复推送）",
            )
        self._clear_backoff(job.job_id)
        return SchedulerTickOutcome(job_id=job.job_id, chat_id=job.chat_id, kind=job.kind, action="fired")


# 独立非阻塞定时调度守护线程：与 Telegram 长轮询彻底解耦，stop() 后绝不产生新 tick（SCH-002）
class SchedulerDaemon(PeriodicDaemon):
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
            thread_name="my-helper-scheduler-daemon",
            log_prefix="scheduler",
            stop_reason="定时调度守护进程正在关闭",
            log_stream=log_stream,
        )

    # 单轮定时调度巡检：将共享取消信号透传给 SchedulerEngine.tick
    def _run_iteration(self) -> None:
        self.engine.tick(abort_signal=self._abort.signal)


# Layer 3 定时调度工具集提供方（与 MemoryToolsetProvider 同级，chat_id 由执行期 turn_ctx 注入防越权）
class SchedulerToolsetProvider(ToolsetProvider):
    # 绑定当前应用实例的 ScheduleStore
    def __init__(self, store: ScheduleStore) -> None:
        self.store = store

    # 产出 schedule_job / list_jobs / cancel_job 三个完整 Layer 3 ToolDefinition
    def definitions(self) -> list[ToolDefinition]:
        store = self.store

        # 创建一次性或周期性提醒（notify）或后台任务（run），自动绑定当前会话 chat_id
        def schedule_job(
            kind: str,
            schedule_type: str,
            spec: str,
            payload: str,
            *,
            chat_id: str = "default",
        ) -> str | ToolExecutionResult:
            try:
                job = store.add_job(
                    chat_id=chat_id,
                    kind=kind,
                    schedule_type=schedule_type,
                    spec=spec,
                    payload=payload,
                )
            except ValueError as exc:
                return ToolExecutionResult(content=f"错误：{exc}", is_error=True)
            next_short = job.next_run_at[:16].replace("T", " ")
            return (
                f"已创建定时任务 `{job.job_id}`（类型：{job.kind}，规则：{job.schedule_type} `{job.spec}`，"
                f"下次触发：{next_short}，内容：{job.payload}）。"
            )

        # 查看当前会话生效中（或全部）的定时任务列表
        def list_jobs(include_inactive: str = "false", *, chat_id: str = "default") -> str:
            show_all = str(include_inactive or "").strip().lower() in {"true", "1", "yes"}
            return format_jobs_list(
                store.list_jobs(chat_id=chat_id, active_only=not show_all),
                include_inactive=show_all,
            )

        # 取消属于当前会话的指定定时任务
        def cancel_job(job_id: str, *, chat_id: str = "default") -> str | ToolExecutionResult:
            try:
                cancelled = store.cancel_job(job_id, chat_id=chat_id)
            except ValueError as exc:
                return ToolExecutionResult(content=f"错误：{exc}", is_error=True)
            return f"已取消定时任务 `{cancelled.job_id}`（原内容：{cancelled.payload}）。"

        return [
            ToolDefinition(
                name="schedule_job",
                label="创建定时任务",
                description="为用户安排一次性或周期性提醒（notify，到点直接推送原文）或后台任务（run，到点在后台查核并按需推送）。",
                parameters={
                    "kind": "任务类型：notify（原文提醒）或 run（后台执行一轮任务）",
                    "schedule_type": "周期类型：once / daily / weekly / interval",
                    "spec": "时间规则：once 填 'YYYY-MM-DD HH:MM'；daily 填 'HH:MM'；weekly 填 'fri 17:00' 或 '周五 17:00'；interval 填 '30m' 或 '2h'（>=5m）",
                    "payload": "notify 填要推送的提醒正文；run 填到点要执行的后台任务说明",
                },
                param_enums={
                    "kind": ("notify", "run"),
                    "schedule_type": ("once", "daily", "weekly", "interval"),
                },
                required=("kind", "schedule_type", "spec", "payload"),
                execute=schedule_job,
                risk="write",
                parallel=False,
                prompt_snippet="用户要求在未来某时刻提醒或定期执行某任务时，调用 schedule_job（简单提醒选 notify，需查资料/整理再决定是否通知选 run）。",
            ),
            ToolDefinition(
                name="list_jobs",
                label="查看定时任务",
                description="列出当前会话已安排的定时提醒与周期任务。",
                parameters={"include_inactive": "是否包含已完成或已取消的历史任务：true 或 false（默认 false）"},
                param_enums={"include_inactive": ("true", "false")},
                required=(),
                execute=list_jobs,
                risk="read",
                parallel=True,
            ),
            ToolDefinition(
                name="cancel_job",
                label="取消定时任务",
                description="按 job_id 取消当前会话的一条生效中定时任务。",
                parameters={"job_id": "要取消的任务编号，如 job-a1b2c3d4（可先调用 list_jobs 查询）"},
                required=("job_id",),
                execute=cancel_job,
                risk="write",
                parallel=False,
            ),
        ]

    # 适配全部定时任务定义为纯净 Layer 2 Tool 列表
    def build_tools(self, *, context: Mapping[str, object] | None = None) -> list[Tool]:
        del context
        return [wrap_tool_definition(defn) for defn in self.definitions()]
