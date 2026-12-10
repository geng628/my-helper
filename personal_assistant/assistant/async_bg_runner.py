"""Layer 3 纯异步后台会话任务调度器与周期巡检循环：基于原生 asyncio.Task / asyncio.Event，零线程锁与零后台线程。"""
from __future__ import annotations

import asyncio
import contextlib
import inspect
import sys
import time
from collections.abc import Awaitable, Callable
from time import perf_counter
from typing import Generic, TextIO, TypeVar

from personal_assistant.agent.plugins import TaskEvent
from personal_assistant.ai import (
    AssistantMessage,
    Context,
    ModelInvoker,
    StreamDone,
    StreamError,
    StreamOptions,
    TokenUsage,
)
from personal_assistant.ai.providers.http import redact_error_tokens
from personal_assistant.shared.primitives import require_non_negative_float

TResult = TypeVar("TResult")


# 统一消费 Layer 1 异步 ModelInvoker.stream() 事件流并在早退/取消时确定性关闭底层流，返回 (最终消息, 用量)
async def complete_via_stream(
    llm: ModelInvoker,
    context: Context,
    options: StreamOptions | None = None,
) -> tuple[AssistantMessage, TokenUsage | None]:
    event_iter = llm.stream(context, options)
    try:
        async for event in event_iter:
            if isinstance(event, StreamError):
                raise RuntimeError(event.error_message)
            if isinstance(event, StreamDone):
                usage = (
                    event.usage
                    if isinstance(event.usage, TokenUsage)
                    else (
                        event.message.usage
                        if isinstance(event.message.usage, TokenUsage)
                        else llm.last_usage
                    )
                )
                resolved_usage = usage if isinstance(usage, TokenUsage) else None
                return event.message, resolved_usage
    finally:
        aclose_fn = getattr(event_iter, "aclose", None)
        if callable(aclose_fn):
            with contextlib.suppress(Exception):
                await asyncio.shield(aclose_fn())
    raise RuntimeError("模型流式响应异常终止，未收到 StreamDone 事件。")


# 安全调用支持同步或异步返回的可选回调
async def _invoke_maybe_async(callback: Callable[..., object], *args: object) -> None:
    result = callback(*args)
    if inspect.isawaitable(result):
        await result


# 单线程全异步后台会话调度器：按 chat_id 互斥拉起 asyncio.Task、记录指数退避、淘汰过期退避项并支持有界 aclose()
class AsyncBackgroundRunner(Generic[TResult]):
    # 初始化任务类型标识、异步业务回调、单调时钟与按会话失败退避表（零线程锁）
    def __init__(
        self,
        *,
        kind: str,
        task_prefix: str,
        has_work_fn: Callable[[str], Awaitable[bool]],
        run_fn: Callable[[str], Awaitable[TResult | None]],
        result_to_dict: Callable[[TResult], dict[str, object]],
        result_details: Callable[[TResult], dict[str, object]],
        usage_fn: Callable[[], TokenUsage | None],
        on_event: Callable[[str, TaskEvent], Awaitable[None] | None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        base_backoff_seconds: float = 2.0,
        max_failures_tracked: int = 256,
    ) -> None:
        self.kind = kind
        self.task_prefix = task_prefix
        self._has_work_fn = has_work_fn
        self._run_fn = run_fn
        self._result_to_dict = result_to_dict
        self._result_details = result_details
        self._usage_fn = usage_fn
        self.on_event = on_event
        self._clock = clock
        self._base_backoff_seconds = require_non_negative_float(
            base_backoff_seconds, "base_backoff_seconds"
        )
        self._max_failures_tracked = max(1, int(max_failures_tracked))
        self._in_flight: set[str] = set()
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._failures: dict[str, tuple[int, float]] = {}
        self._closed = False
        self.last_result: dict[str, object] | None = None
        self.last_error: str | None = None

    # 惰性淘汰已过冷却期的空闲退避记录，避免长期常驻会话积累内存占用
    def _evict_expired_failures(self, now: float) -> None:
        expired = [cid for cid, (_, until) in self._failures.items() if until <= now]
        for cid in expired:
            self._failures.pop(cid, None)

    # 判断指定会话当前是否处于失败退避冷却期
    def _is_in_cooldown(self, chat_id: str) -> bool:
        entry = self._failures.get(chat_id)
        if entry is None:
            return False
        return self._clock() < entry[1]

    # 检查停机状态、互斥、冷却期与待处理任务后按需拉起 asyncio.Task；已触发返回 True，否则返回 False
    async def maybe_schedule(
        self,
        chat_id: str,
        *,
        on_complete: Callable[[TResult], Awaitable[None] | None] | None = None,
        skip_has_work: bool = False,
    ) -> bool:
        if self._closed or chat_id in self._in_flight or self._is_in_cooldown(chat_id):
            return False
        if not skip_has_work:
            if not await self._has_work_fn(chat_id):
                return False
            # 跨越 await 后再次复核单线程状态，彻底杜绝并发调用对同一会话重复派发或在停机后偷跑
            if self._closed or chat_id in self._in_flight or self._is_in_cooldown(chat_id):
                return False

        self._in_flight.add(chat_id)
        task = asyncio.create_task(
            self._run_worker(chat_id, on_complete),
            name=f"{self.task_prefix}-{chat_id}",
        )
        self._tasks[chat_id] = task
        return True

    # 后台协程主体：执行业务任务，普通异常记指数退避并脱敏，CancelledError 干净退出不污染退避表，finally 必清在途状态
    async def _run_worker(
        self,
        chat_id: str,
        on_complete: Callable[[TResult], Awaitable[None] | None] | None,
    ) -> None:
        t0 = perf_counter()
        result: TResult | None = None
        err_text: str | None = None
        cancelled = False
        try:
            result = await self._run_fn(chat_id)
            self._failures.pop(chat_id, None)
            if result is not None:
                self.last_result = self._result_to_dict(result)
                self.last_error = None
            if result is not None and on_complete is not None:
                await _invoke_maybe_async(on_complete, result)
        except asyncio.CancelledError:
            cancelled = True
            raise
        except Exception as error:  # noqa: BLE001
            err_text = redact_error_tokens(f"{type(error).__name__}: {error}")
            now = self._clock()
            self.last_error = err_text
            prev = self._failures.pop(chat_id, None)
            count = (prev[0] if prev is not None else 0) + 1
            backoff = min(300.0, self._base_backoff_seconds * (2 ** min(count - 1, 7)))
            self._evict_expired_failures(now)
            while len(self._failures) >= self._max_failures_tracked:
                self._failures.pop(next(iter(self._failures)))
            self._failures[chat_id] = (count, now + backoff)
        finally:
            try:
                if (
                    not cancelled
                    and self.on_event is not None
                    and (result is not None or err_text is not None)
                ):
                    raw_usage = self._usage_fn()
                    details = self._result_details(result) if result is not None else {}
                    event = TaskEvent(
                        kind=self.kind,
                        duration_ms=round((perf_counter() - t0) * 1000, 3),
                        usage=raw_usage if isinstance(raw_usage, TokenUsage) else None,
                        details=details,
                        error=err_text,
                    )
                    try:
                        await _invoke_maybe_async(self.on_event, chat_id, event)
                    except Exception:  # noqa: BLE001
                        pass
            finally:
                self._in_flight.discard(chat_id)
                self._tasks.pop(chat_id, None)

    # 取消指定会话的在途后台协程并清除失败冷却记录（防止陈旧后台结果或失败计数倒灌新会话）
    async def cancel_session(self, chat_id: str, *, timeout: float = 5.0) -> None:
        valid_timeout = require_non_negative_float(timeout, "timeout")
        task = self._tasks.get(chat_id)
        if task is not None:
            if not task.done():
                task.cancel()
            done, _ = await asyncio.wait({task}, timeout=valid_timeout)
            for finished in done:
                with contextlib.suppress(BaseException):
                    finished.result()
        self._failures.pop(chat_id, None)

    # 等待当前所有在途后台协程在有界超时内完成（超时不强杀，供测试与显式刷新使用）
    async def wait(self, timeout: float = 15.0) -> None:
        valid_timeout = require_non_negative_float(timeout, "timeout")
        tasks = [t for t in self._tasks.values() if not t.done()]
        if not tasks:
            return
        await asyncio.wait(tasks, timeout=valid_timeout)

    # 有界优雅停机：拒绝新派发；按需先限时等待已派发任务自然完成，超时或停机自身被取消时立即强制取消并限时回收，绝不悬挂事件循环
    async def aclose(
        self,
        *,
        timeout: float = 5.0,
        grace_timeout: float = 0.0,
    ) -> None:
        valid_timeout = require_non_negative_float(timeout, "timeout")
        valid_grace = require_non_negative_float(grace_timeout, "grace_timeout")
        self._closed = True
        tasks = list(self._tasks.values())
        try:
            if tasks:
                # 超时预算始终采用真实单调时钟，避免单元测试注入冻结逻辑时钟导致预算失效
                deadline = time.monotonic() + valid_timeout
                done: set[asyncio.Task[None]] = {t for t in tasks if t.done()}
                pending: set[asyncio.Task[None]] = {t for t in tasks if not t.done()}

                if pending and valid_grace > 0.0 and valid_timeout > 0.0:
                    # 当宽限期紧贴总超时上限时预留一小段取消清理窗口，确保超时强杀后协程能完整跑完 finally 释放底层流
                    cancel_reserve = min(0.5, valid_timeout * 0.2)
                    grace_budget = min(valid_grace, max(0.0, valid_timeout - cancel_reserve))
                    if grace_budget > 0.0:
                        grace_done, pending = await asyncio.wait(pending, timeout=grace_budget)
                        done.update(grace_done)

                if pending:
                    for task in pending:
                        if not task.done():
                            task.cancel()
                    remaining = max(0.0, deadline - time.monotonic())
                    cancel_done, _ = await asyncio.wait(pending, timeout=remaining)
                    done.update(cancel_done)

                for task in done:
                    with contextlib.suppress(BaseException):
                        task.result()
        except BaseException:
            for task in tasks:
                if not task.done():
                    task.cancel()
            raise
        finally:
            self._in_flight.clear()
            self._tasks.clear()

    # 返回当前在途会话列表、有效冷却中会话数与最近一次执行结果/错误信息
    def status(self) -> dict[str, object]:
        now = self._clock()
        active_backoffs = sum(1 for _, until in self._failures.values() if until > now)
        return {
            "running_sessions": sorted(self._in_flight),
            "backoff_sessions": active_backoffs,
            "last_result": self.last_result,
            "last_error": self.last_error,
        }


# 纯异步周期巡检循环：以 asyncio.Event 驱动立即唤醒与零延迟停机，以原生 Task 取消替代线程与旧取消令牌
class AsyncPeriodicLoop:
    # 初始化轮询间隔、任务名、脱敏日志前缀、可选巡检回调与事件原语
    def __init__(
        self,
        *,
        poll_interval: float,
        task_name: str,
        log_prefix: str,
        tick_fn: Callable[[], Awaitable[None]] | None = None,
        log_stream: TextIO | None = None,
    ) -> None:
        interval = require_non_negative_float(poll_interval, "poll_interval")
        if interval <= 0:
            raise ValueError("poll_interval 必须大于 0。")
        self._poll_interval = interval
        self._task_name = task_name
        self._log_prefix = log_prefix
        self._tick_fn = tick_fn
        self._log_stream = log_stream if log_stream is not None else sys.stderr
        self._stop_event = asyncio.Event()
        self._wake_event = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._stopped = False

    # 返回周期循环协程当前是否处于运行态
    @property
    def is_running(self) -> bool:
        return self._task is not None and not self._task.done()

    # 返回当前巡检周期秒数（只读属性，供运行时热重载比对与观测）
    @property
    def poll_interval(self) -> float:
        return self._poll_interval

    # 执行单轮巡检逻辑（支持传入 tick_fn 或由子类覆写本方法）
    async def _run_iteration(self) -> None:
        if self._tick_fn is not None:
            await self._tick_fn()
            return
        raise NotImplementedError

    # 幂等启动周期巡检协程；已停机后拒绝重启
    def start(self) -> None:
        if self._stopped or self.is_running:
            return
        self._task = asyncio.create_task(self._loop(), name=self._task_name)

    # 立即唤醒处于轮询等待中的巡检循环（不丢失运行期间触发的唤醒信号）
    def wake(self) -> None:
        if not self._stopped:
            self._wake_event.set()

    # 非阻塞广播停机信号并立刻唤醒等待中的巡检循环
    def request_stop(self) -> None:
        self._stopped = True
        self._stop_event.set()
        self._wake_event.set()

    # 主巡检循环：普通异常脱敏记日志不拖垮循环，CancelledError 立即透传干净退场
    async def _loop(self) -> None:
        while not self._stop_event.is_set():
            self._wake_event.clear()
            try:
                await self._run_iteration()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                safe = redact_error_tokens(f"{type(exc).__name__}: {exc}")
                print(
                    f"[{self._log_prefix}] 巡检异常：{safe}",
                    file=self._log_stream,
                    flush=True,
                )
            if self._stop_event.is_set():
                break
            try:
                await asyncio.wait_for(self._wake_event.wait(), timeout=self._poll_interval)
            except TimeoutError:
                continue

    # 有界优雅停机：广播停机信号、取消在途巡检协程并限时等待回收（绝不挂死事件循环）
    async def aclose(self, *, timeout: float = 5.0) -> None:
        valid_timeout = require_non_negative_float(timeout, "timeout")
        self.request_stop()
        task = self._task
        self._task = None
        if task is None or task.done():
            return
        task.cancel()
        done, _ = await asyncio.wait({task}, timeout=valid_timeout)
        for finished in done:
            with contextlib.suppress(BaseException):
                finished.result()
