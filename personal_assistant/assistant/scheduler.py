"""Layer 3 定时调度执行引擎、非阻塞守护线程与聊天工具集（schedule_job / list_jobs / cancel_job）。"""
from __future__ import annotations

import sys
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal, TextIO

from personal_assistant.agent.tools import Tool, ToolExecutionResult, ToolsetProvider
from personal_assistant.ai import AbortController, AbortSignal
from personal_assistant.ai.providers.http import redact_error_tokens
from personal_assistant.assistant.background_turn import BackgroundTurnResult
from personal_assistant.assistant.schedule_store import (
    DEFAULT_MAX_ACTIVE_JOBS,
    JobKind,
    ScheduleStore,
    ScheduleStoreError,
    ScheduledJob,
    compute_next_run_at,
    format_jobs_list,
    normalize_schedule_spec,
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

__all__ = [
    "DEFAULT_MAX_ACTIVE_JOBS",
    "ScheduleStore",
    "ScheduleStoreError",
    "ScheduledJob",
    "SchedulerDaemon",
    "SchedulerEngine",
    "SchedulerTickOutcome",
    "SchedulerToolsetProvider",
    "compute_next_run_at",
    "format_jobs_list",
    "normalize_schedule_spec",
]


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
        now_fn: Callable[[], datetime] | None = None,
        retry_base_seconds: float = DEFAULT_RETRY_BASE_SECONDS,
        retry_max_seconds: float = DEFAULT_RETRY_MAX_SECONDS,
    ) -> None:
        self.store = store
        self._is_busy = is_busy
        self._deliver = deliver
        self._append_proactive = append_proactive
        self._run_background_turn = run_background_turn
        self._chat_id = (chat_id.strip() or None) if chat_id is not None else None
        self._now_fn = now_fn if now_fn is not None else now_shanghai
        self._retry_base = require_non_negative_float(retry_base_seconds, "retry_base_seconds")
        self._retry_max = require_non_negative_float(retry_max_seconds, "retry_max_seconds")
        if self._retry_base <= 0 or self._retry_max < self._retry_base:
            raise ValueError("retry_base_seconds 必须 > 0 且 <= retry_max_seconds。")
        self._retry_lock = threading.Lock()
        self._retry_state: dict[str, tuple[int, datetime]] = {}

    # 失败时记录退避截止时刻与连续失败次数，防止瞬态网络故障紧循环猛撞接口
    def _record_backoff(self, job_id: str, ref_now: datetime) -> None:
        with self._retry_lock:
            prev_failures = self._retry_state.get(job_id, (0, ref_now))[0]
            failures = prev_failures + 1
            delay = min(self._retry_max, self._retry_base * (2 ** (failures - 1)))
            self._retry_state[job_id] = (failures, ref_now + timedelta(seconds=delay))

    # 成功触发后清理该任务的瞬态退避记录
    def _clear_backoff(self, job_id: str) -> None:
        with self._retry_lock:
            self._retry_state.pop(job_id, None)

    # 判断任务当前是否处于失败退避冷却期内
    def _in_backoff(self, job_id: str, ref_now: datetime) -> bool:
        with self._retry_lock:
            entry = self._retry_state.get(job_id)
            return entry is not None and ref_now < entry[1]

    # 执行单次到期巡检与分发，返回本次处理过的所有到期任务结果列表
    def tick(
        self,
        *,
        now: datetime | None = None,
        abort_signal: AbortSignal | None = None,
    ) -> list[SchedulerTickOutcome]:
        ref_now = to_shanghai_datetime(now if now is not None else self._now_fn())
        active_jobs = sorted(
            self.store.list_jobs(chat_id=self._chat_id, active_only=True),
            key=lambda j: (j.next_run_at, j.job_id),
        )
        outcomes: list[SchedulerTickOutcome] = []

        for job in active_jobs:
            if abort_signal is not None and abort_signal.aborted:
                break
            due_dt = parse_shanghai_datetime(job.next_run_at, field_name="next_run_at")
            if due_dt > ref_now or job.last_fired_key == job.next_run_at:
                continue
            if self._in_backoff(job.job_id, ref_now):
                continue
            if self._is_busy(job.chat_id):
                outcomes.append(
                    SchedulerTickOutcome(
                        job_id=job.job_id,
                        chat_id=job.chat_id,
                        kind=job.kind,
                        action="deferred_busy",
                        detail="主会话忙碌，自动让位等待下次巡检",
                    )
                )
                continue
            outcomes.append(self._execute_due_job(job, ref_now=ref_now, abort_signal=abort_signal))
        return outcomes

    # 执行单条已到期任务：notify 先送达后投影再提交，run 走隔离后台回合，失败回退退避零伪造送达
    def _execute_due_job(
        self,
        job: ScheduledJob,
        *,
        ref_now: datetime,
        abort_signal: AbortSignal | None,
    ) -> SchedulerTickOutcome:
        due_key = job.next_run_at
        now_iso = ref_now.isoformat()

        if job.kind == "notify":
            try:
                self._deliver(job.chat_id, job.payload)
            except Exception as exc:  # noqa: BLE001
                err_msg = redact_error_tokens(f"{type(exc).__name__}: {exc}")
                self.store.record_error(job.job_id, err_msg)
                self._record_backoff(job.job_id, ref_now)
                return SchedulerTickOutcome(
                    job_id=job.job_id,
                    chat_id=job.chat_id,
                    kind=job.kind,
                    action="failed",
                    detail=err_msg,
                )
            self._append_proactive(job.chat_id, job.payload, now_iso)
        else:
            try:
                res = self._run_background_turn(
                    job.payload,
                    target_chat_id=job.chat_id,
                    deliver=lambda text, cid=job.chat_id: self._deliver(cid, text),
                    purpose="scheduled_run",
                    skip_if_busy=True,
                    abort_signal=abort_signal,
                )
            except Exception as exc:  # noqa: BLE001
                err_msg = redact_error_tokens(f"{type(exc).__name__}: {exc}")
                self.store.record_error(job.job_id, err_msg)
                self._record_backoff(job.job_id, ref_now)
                return SchedulerTickOutcome(
                    job_id=job.job_id,
                    chat_id=job.chat_id,
                    kind=job.kind,
                    action="failed",
                    detail=err_msg,
                )
            if res.busy_skipped:
                return SchedulerTickOutcome(
                    job_id=job.job_id,
                    chat_id=job.chat_id,
                    kind=job.kind,
                    action="deferred_busy",
                    detail="后台回合检测到主会话忙碌，已让位",
                )
            if res.aborted and not res.pushed_messages:
                return SchedulerTickOutcome(
                    job_id=job.job_id,
                    chat_id=job.chat_id,
                    kind=job.kind,
                    action="aborted",
                    detail=res.abort_reason or "守护进程停机中止",
                )

        if job.schedule_type == "once":
            self.store.mark_fired(job.job_id, fired_key=due_key, fired_at=now_iso, completed=True)
        else:
            next_dt = compute_next_run_at(job.schedule_type, job.spec, after=ref_now)
            self.store.mark_fired(
                job.job_id,
                fired_key=due_key,
                fired_at=now_iso,
                next_run_at=next_dt.isoformat(),
                completed=False,
            )
        self._clear_backoff(job.job_id)
        return SchedulerTickOutcome(job_id=job.job_id, chat_id=job.chat_id, kind=job.kind, action="fired")


# 独立非阻塞定时调度守护线程：与 Telegram 长轮询彻底解耦，stop() 后绝不产生新 tick（SCH-002）
class SchedulerDaemon:
    # 绑定 SchedulerEngine、轮询间隔秒数与可选日志输出流
    def __init__(
        self,
        engine: SchedulerEngine,
        *,
        poll_interval: float = 5.0,
        log_stream: TextIO | None = None,
    ) -> None:
        self.engine = engine
        interval = require_non_negative_float(poll_interval, "poll_interval")
        if interval <= 0:
            raise ValueError("poll_interval 必须大于 0。")
        self._poll_interval = interval
        self._log_stream = log_stream if log_stream is not None else sys.stderr
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._abort = AbortController()
        self._thread: threading.Thread | None = None
        self._stopped = False

    # 幂等启动后台定时调度线程；已停机后拒绝再次启动
    def start(self) -> None:
        with self._lock:
            if self._stopped or (self._thread is not None and self._thread.is_alive()):
                return
            thread = threading.Thread(target=self._loop, name="my-helper-scheduler-daemon", daemon=True)
            self._thread = thread
            thread.start()

    # 后台巡检主循环：每间隔唤醒一次执行 tick，捕获异常写脱敏日志而不崩溃
    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.engine.tick(abort_signal=self._abort.signal)
            except Exception as exc:  # noqa: BLE001
                safe = redact_error_tokens(f"{type(exc).__name__}: {exc}")
                print(f"[scheduler] 巡检异常：{safe}", file=self._log_stream, flush=True)
            self._stop_event.wait(timeout=self._poll_interval)

    # 优雅停机：通知循环退出、中止在途 run 回合并回收后台线程
    def stop(self, *, timeout: float = 5.0) -> None:
        with self._lock:
            self._stopped = True
            self._stop_event.set()
            thread = self._thread
        self._abort.abort("定时调度守护进程正在关闭")
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=timeout)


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
