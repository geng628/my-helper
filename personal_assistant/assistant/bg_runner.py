"""Layer 3 通用后台会话任务调度器：提供同会话互斥、按会话指数退避、状态查询与 TaskEvent 广播。"""
from __future__ import annotations

import threading
import time
from collections.abc import Callable
from time import perf_counter
from typing import Generic, TypeVar

from personal_assistant.agent.plugins import TaskEvent
from personal_assistant.ai import TokenUsage

TResult = TypeVar("TResult")


# 进程内通用后台会话调度器：用标准库线程异步执行单会话任务，保证同会话互斥、失败指数退避与事件上报
class BackgroundSessionRunner(Generic[TResult]):
    # 初始化任务类型标识、业务回调、线程互斥锁、在途集合与按会话失败退避表
    def __init__(
        self,
        *,
        kind: str,
        thread_prefix: str,
        has_work_fn: Callable[[str], bool],
        run_fn: Callable[[str], TResult | None],
        result_to_dict: Callable[[TResult], dict[str, object]],
        result_details: Callable[[TResult], dict[str, object]],
        usage_fn: Callable[[], TokenUsage | None],
        on_event: Callable[[str, TaskEvent], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        base_backoff_seconds: float = 2.0,
        max_failures_tracked: int = 256,
    ) -> None:
        self.kind = kind
        self.thread_prefix = thread_prefix
        self._has_work_fn = has_work_fn
        self._run_fn = run_fn
        self._result_to_dict = result_to_dict
        self._result_details = result_details
        self._usage_fn = usage_fn
        self.on_event = on_event
        self._clock = clock
        self._base_backoff_seconds = max(0.0, float(base_backoff_seconds))
        self._max_failures_tracked = max(1, int(max_failures_tracked))
        self._lock = threading.Lock()
        self._in_flight: set[str] = set()
        self._threads: dict[str, threading.Thread] = {}
        self._failures: dict[str, tuple[int, float]] = {}
        self.last_result: dict[str, object] | None = None
        self.last_error: str | None = None

    # 判断指定会话当前是否处于失败退避冷却期（需在持有 self._lock 时调用）
    def _is_in_cooldown(self, chat_id: str) -> bool:
        entry = self._failures.get(chat_id)
        if entry is None:
            return False
        return self._clock() < entry[1]

    # 检查互斥、冷却期与待处理任务后按需拉起后台线程；已触发返回 True，否则返回 False
    def maybe_schedule(
        self,
        chat_id: str,
        *,
        on_complete: Callable[[TResult], None] | None = None,
        skip_has_work: bool = False,
    ) -> bool:
        with self._lock:
            if chat_id in self._in_flight or self._is_in_cooldown(chat_id):
                return False
        if not skip_has_work and not self._has_work_fn(chat_id):
            return False

        with self._lock:
            if chat_id in self._in_flight or self._is_in_cooldown(chat_id):
                return False
            self._in_flight.add(chat_id)
            worker = threading.Thread(
                target=self._run_worker,
                args=(chat_id, on_complete),
                name=f"{self.thread_prefix}-{chat_id}",
                daemon=True,
            )
            self._threads[chat_id] = worker
            worker.start()
        return True

    # 后台工作线程主体：捕获异常并按 chat_id 记录指数退避，完成后更新状态、触发回调并广播 TaskEvent
    def _run_worker(
        self,
        chat_id: str,
        on_complete: Callable[[TResult], None] | None,
    ) -> None:
        t0 = perf_counter()
        result: TResult | None = None
        err_text: str | None = None
        try:
            result = self._run_fn(chat_id)
            with self._lock:
                self._failures.pop(chat_id, None)
                if result is not None:
                    self.last_result = self._result_to_dict(result)
                    self.last_error = None
            if result is not None and on_complete is not None:
                on_complete(result)
        except Exception as error:  # noqa: BLE001
            err_text = f"{type(error).__name__}: {error}"
            now = self._clock()
            with self._lock:
                self.last_error = err_text
                prev = self._failures.pop(chat_id, None)
                count = (prev[0] if prev is not None else 0) + 1
                backoff = min(300.0, self._base_backoff_seconds * (2 ** min(count - 1, 7)))
                if len(self._failures) >= self._max_failures_tracked:
                    self._failures.pop(next(iter(self._failures)))
                self._failures[chat_id] = (count, now + backoff)
        finally:
            try:
                if self.on_event is not None and (result is not None or err_text is not None):
                    raw_usage = self._usage_fn()
                    details = self._result_details(result) if result is not None else {}
                    self.on_event(
                        chat_id,
                        TaskEvent(
                            kind=self.kind,
                            duration_ms=round((perf_counter() - t0) * 1000, 3),
                            usage=raw_usage if isinstance(raw_usage, TokenUsage) else None,
                            details=details,
                            error=err_text,
                        ),
                    )
            finally:
                with self._lock:
                    self._in_flight.discard(chat_id)
                    self._threads.pop(chat_id, None)

    # 等待当前所有在途后台任务线程结束（供程序退出、显式刷新或单元测试收尾使用）
    def wait(self, timeout: float = 15.0) -> None:
        with self._lock:
            threads = list(self._threads.values())
        for thread in threads:
            thread.join(timeout=timeout)

    # 返回当前在途会话列表、冷却中会话数与最近一次执行结果/错误信息
    def status(self) -> dict[str, object]:
        now = self._clock()
        with self._lock:
            active_backoffs = sum(1 for _, until in self._failures.values() if until > now)
            return {
                "running_sessions": sorted(self._in_flight),
                "backoff_sessions": active_backoffs,
                "last_result": self.last_result,
                "last_error": self.last_error,
            }
