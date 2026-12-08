"""Layer 3 无锁按会话有序执行的 asyncio SessionMailbox：同会话严格 FIFO、跨会话并发、精准取消与空闲自动回收。"""
from __future__ import annotations

import asyncio
import contextlib
import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from personal_assistant.assistant.events import EventBus, InboundMessage, TurnError
from personal_assistant.shared.primitives import require_non_negative_float, require_positive_int

DEFAULT_MAX_MAILBOXES = 256
DEFAULT_MAX_QUEUE_SIZE = 64
DEFAULT_IDLE_TTL_SECONDS = 300.0
DEFAULT_CLOSE_TIMEOUT_SECONDS = 5.0

TurnExecutor = Callable[[InboundMessage], Awaitable[None]]
AbortObserver = Callable[[InboundMessage, str], None]

__all__ = [
    "AbortObserver",
    "DEFAULT_CLOSE_TIMEOUT_SECONDS",
    "DEFAULT_IDLE_TTL_SECONDS",
    "DEFAULT_MAX_MAILBOXES",
    "DEFAULT_MAX_QUEUE_SIZE",
    "MailboxClosedError",
    "MailboxFullError",
    "SessionMailbox",
    "SessionMailboxManager",
    "TurnAbortedError",
    "TurnExecutor",
]


# 单回合被用户主动中止、客户端断连或停机取消时写入等待 Future 的结构化异常
class TurnAbortedError(RuntimeError):
    # 初始化取消原因、所属会话标识与可选关联请求编号
    def __init__(self, reason: str, *, chat_id: str = "", correlation_id: str = "") -> None:
        super().__init__(reason)
        self.reason = reason
        self.chat_id = chat_id
        self.correlation_id = correlation_id


# 单会话待执行队列已满时抛出的过载异常（拒绝静默丢弃用户消息或阻塞事件循环）
class MailboxFullError(RuntimeError):
    pass


# 会话邮箱或管理器已关闭后拒绝继续入队的生命周期异常
class MailboxClosedError(RuntimeError):
    pass


# 严格校验严格大于 0 的有限浮点数（用于 idle_ttl_seconds，拒绝布尔、零、负值、NaN 与 Inf）
def _require_positive_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} 必须是大于 0 的有限数字。")
    return float(value)


# 安全向 Future 写入异常并标记已检视，避免“发后不理”调用方在 GC 时触发未取回异常告警，同时保留 await 抛错语义
def _resolve_future_exception(fut: asyncio.Future[None], exc: BaseException) -> None:
    if fut.done():
        return
    fut.set_exception(exc)
    if not fut.cancelled():
        fut.exception()


# 邮箱内部排队工作项：绑定单条入站消息与其完成 Future
@dataclass(slots=True)
class _TurnWorkItem:
    message: InboundMessage
    future: asyncio.Future[None]


# 单会话无锁有序邮箱：由唯一消费者协程按 FIFO 驱动子任务执行，精准取消在途回合而不杀死消费者
class SessionMailbox:
    # 初始化单会话邮箱队列上限、空闲回收 TTL 与可选回收/取消回调（纯单线程零线程锁）
    def __init__(
        self,
        chat_id: str,
        executor: TurnExecutor,
        *,
        max_queue_size: int = DEFAULT_MAX_QUEUE_SIZE,
        idle_ttl_seconds: float = DEFAULT_IDLE_TTL_SECONDS,
        on_evict: Callable[[SessionMailbox], None] | None = None,
        on_aborted: AbortObserver | None = None,
    ) -> None:
        if not isinstance(chat_id, str) or not chat_id.strip() or chat_id != chat_id.strip():
            raise ValueError(f"非法的 chat_id（必须为不含首尾空白的非空字符串）：{chat_id!r}")
        if not callable(executor):
            raise TypeError("executor 必须是可调用的异步执行器。")
        self.chat_id = chat_id
        self._executor = executor
        self._max_queue_size = require_positive_int(max_queue_size, "max_queue_size")
        self._idle_ttl_seconds = _require_positive_float(idle_ttl_seconds, "idle_ttl_seconds")
        self._on_evict = on_evict
        self._on_aborted = on_aborted
        self._queue: asyncio.Queue[_TurnWorkItem] = asyncio.Queue(maxsize=self._max_queue_size)
        self._consumer_task: asyncio.Task[None] | None = None
        self._active_item: _TurnWorkItem | None = None
        self._active_turn_task: asyncio.Task[None] | None = None
        self._active_abort_flag: bool = False
        self._active_abort_reason: str = ""
        self._closing: bool = False
        self._shutdown_reason: str = "服务正在关闭"

    # 返回当前邮箱是否已进入关闭状态
    @property
    def closed(self) -> bool:
        return self._closing

    # 非阻塞判断当前会话是否存在在途执行回合或排队待处理消息（供后台定时与值班任务让位）
    def is_busy(self) -> bool:
        return (
            self._active_item is not None
            or self._active_turn_task is not None
            or not self._queue.empty()
        )

    # 返回当前队列中尚未开始执行的排队消息条数
    def pending_count(self) -> int:
        return self._queue.qsize()

    # 判断底层单消费者协程任务当前是否仍在运行
    def has_consumer(self) -> bool:
        return self._consumer_task is not None and not self._consumer_task.done()

    # 返回当前在途回合的 correlation_id（空闲时返回空串）
    def active_correlation_id(self) -> str:
        return self._active_item.message.correlation_id if self._active_item is not None else ""

    # 将单条被中止工作项解析为 TurnAbortedError，并在存在回调时发出中止通知
    def _mark_item_aborted(self, item: _TurnWorkItem, reason: str) -> None:
        err = TurnAbortedError(
            reason,
            chat_id=item.message.chat_id,
            correlation_id=item.message.correlation_id,
        )
        _resolve_future_exception(item.future, err)
        if self._on_aborted is not None:
            self._on_aborted(item.message, reason)

    # 同步清空待执行队列中匹配项（target_correlation_id 非空时仅移出匹配项并保持其余排队项原 FIFO 顺序）
    def _drain_pending(self, reason: str, *, target_correlation_id: str = "") -> int:
        drained = 0
        kept: list[_TurnWorkItem] = []
        while True:
            try:
                queued = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            self._queue.task_done()
            if target_correlation_id and queued.message.correlation_id != target_correlation_id:
                kept.append(queued)
                continue
            self._mark_item_aborted(queued, reason)
            drained += 1
        for item in kept:
            self._queue.put_nowait(item)
        return drained

    # 将入站消息压入本会话 FIFO 队列并按需拉起唯一消费者协程，返回代表该回合完成的 Future
    def enqueue(self, message: InboundMessage) -> asyncio.Future[None]:
        if self._closing:
            raise MailboxClosedError(f"会话 {self.chat_id!r} 邮箱已关闭，拒绝入队。")
        if not isinstance(message, InboundMessage):
            raise TypeError(f"enqueue 仅接受 InboundMessage，实际收到 {type(message).__name__}")
        if message.chat_id != self.chat_id:
            raise ValueError(
                f"消息会话 {message.chat_id!r} 与邮箱归属会话 {self.chat_id!r} 不一致。"
            )
        if self._queue.full():
            raise MailboxFullError(
                f"会话 {self.chat_id!r} 待执行队列已满（上限 {self._max_queue_size}）。"
            )
        loop = asyncio.get_running_loop()
        future: asyncio.Future[None] = loop.create_future()
        self._queue.put_nowait(_TurnWorkItem(message=message, future=future))
        if self._consumer_task is None or self._consumer_task.done():
            self._consumer_task = asyncio.create_task(
                self._consumer_loop(),
                name=f"session-mailbox:{self.chat_id}",
            )
        return future

    # 精准取消当前在途子任务（传入 correlation_id 时绝不误杀更新回合），保留消费者协程继续跑后续排队消息
    def cancel_active(
        self,
        correlation_id: str | None = None,
        *,
        reason: str = "用户已取消当前请求",
    ) -> bool:
        return self.abort(
            reason=reason,
            clear_pending=False,
            target_correlation_id=correlation_id or "",
        )

    # 中止当前在途回合（可选按 target_correlation_id 精准过滤在途与排队项），消费者协程保持存活
    def abort(
        self,
        *,
        reason: str = "用户已取消当前请求",
        clear_pending: bool = True,
        target_correlation_id: str = "",
    ) -> bool:
        drained = (
            self._drain_pending(reason, target_correlation_id=target_correlation_id)
            if clear_pending
            else 0
        )
        cancelled_active = False
        active_item = self._active_item
        turn_task = self._active_turn_task
        if active_item is not None and turn_task is not None and not turn_task.done():
            matches_target = (
                not target_correlation_id
                or active_item.message.correlation_id == target_correlation_id
            )
            if matches_target and not self._active_abort_flag:
                self._active_abort_flag = True
                self._active_abort_reason = reason
                turn_task.cancel(msg=reason)
                cancelled_active = True
        return cancelled_active or drained > 0

    # 中止当前在途回合（默认清空排队消息）并在有界超时内等待目标在途回合彻底退场（含 shielded commit 边界）
    async def abort_and_wait(
        self,
        *,
        reason: str = "用户已取消当前请求",
        clear_pending: bool = True,
        target_correlation_id: str = "",
        timeout: float = DEFAULT_CLOSE_TIMEOUT_SECONDS,
    ) -> bool:
        wait_timeout = require_non_negative_float(timeout, "timeout")
        aborted = self.abort(
            reason=reason,
            clear_pending=clear_pending,
            target_correlation_id=target_correlation_id,
        )
        loop = asyncio.get_running_loop()
        deadline = loop.time() + wait_timeout
        active_item = self._active_item
        turn_task = self._active_turn_task
        if active_item is None or turn_task is None:
            return aborted
        if target_correlation_id and active_item.message.correlation_id != target_correlation_id:
            return aborted

        remaining = max(0.0, deadline - loop.time())
        wait_targets: set[asyncio.Future[None]] = {turn_task, active_item.future}
        _, pending = await asyncio.wait(wait_targets, timeout=remaining)
        if not pending and self._active_item is active_item:
            await asyncio.sleep(0)
        if clear_pending and not self._queue.empty():
            if self._drain_pending(reason, target_correlation_id=target_correlation_id) > 0:
                aborted = True
        return aborted

    # 发起关闭并取消在途子任务与消费者任务，返回尚需等待退场的任务列表（供单邮箱与管理器共用）
    def _begin_close(self, *, reason: str = "服务正在关闭") -> list[asyncio.Task[None]]:
        self._closing = True
        self._shutdown_reason = reason
        self._drain_pending(reason)
        tasks: list[asyncio.Task[None]] = []
        turn_task = self._active_turn_task
        if turn_task is not None and not turn_task.done():
            turn_task.cancel(msg=reason)
            tasks.append(turn_task)
        consumer_task = self._consumer_task
        if consumer_task is not None and not consumer_task.done():
            consumer_task.cancel(msg=reason)
            tasks.append(consumer_task)
        return tasks

    # 幂等关闭当前会话邮箱并在有界超时内等待在途回合与消费者协程退场
    async def aclose(
        self,
        *,
        reason: str = "服务正在关闭",
        timeout: float = DEFAULT_CLOSE_TIMEOUT_SECONDS,
    ) -> None:
        wait_timeout = require_non_negative_float(timeout, "timeout")
        tasks = self._begin_close(reason=reason)
        if not tasks:
            return
        _, pending = await asyncio.wait(tasks, timeout=wait_timeout)
        if pending:
            for task in pending:
                task.cancel(msg=reason)
            await asyncio.sleep(0)

    # 唯一单会话消费者循环：空闲超时自动退场回收，仅在定向中止标记命中时吞掉子任务取消并保持循环存活
    async def _consumer_loop(self) -> None:
        try:
            while not self._closing:
                try:
                    item = await asyncio.wait_for(
                        self._queue.get(),
                        timeout=self._idle_ttl_seconds,
                    )
                except TimeoutError:
                    if self._closing or not self._queue.empty() or self._active_item is not None:
                        continue
                    self._consumer_task = None
                    if self._on_evict is not None:
                        self._on_evict(self)
                    return
                except asyncio.CancelledError:
                    raise

                self._active_item = item
                self._active_abort_flag = False
                self._active_abort_reason = ""
                turn_task = asyncio.create_task(
                    self._executor(item.message),
                    name=f"session-turn:{self.chat_id}",
                )
                self._active_turn_task = turn_task
                try:
                    await turn_task
                except asyncio.CancelledError:
                    current = asyncio.current_task()
                    consumer_cancelled = current is not None and current.cancelling() > 0
                    if self._closing or consumer_cancelled:
                        if not turn_task.done():
                            turn_task.cancel(msg=self._shutdown_reason)
                            with contextlib.suppress(BaseException):
                                await turn_task
                        self._mark_item_aborted(item, self._shutdown_reason)
                        raise
                    abort_reason = (
                        self._active_abort_reason
                        if self._active_abort_flag and self._active_abort_reason
                        else "当前回合已被取消"
                    )
                    self._mark_item_aborted(item, abort_reason)
                except Exception as exc:
                    _resolve_future_exception(item.future, exc)
                else:
                    if not item.future.done():
                        item.future.set_result(None)
                finally:
                    self._active_turn_task = None
                    self._active_item = None
                    self._active_abort_flag = False
                    self._active_abort_reason = ""
                    self._queue.task_done()
        finally:
            if self._consumer_task is asyncio.current_task():
                self._consumer_task = None
            if not self._queue.empty():
                self._drain_pending(self._shutdown_reason)


# 多会话无锁邮箱管理器：按 chat_id 懒创建并维护有界 LRU 邮箱表，支持精准取消、空闲淘汰与有界停机
class SessionMailboxManager:
    # 初始化多会话邮箱管理器参数与可选 EventBus（用于在排队/停机取消时自动广播 TurnError）
    def __init__(
        self,
        executor: TurnExecutor,
        *,
        max_mailboxes: int = DEFAULT_MAX_MAILBOXES,
        max_queue_size: int = DEFAULT_MAX_QUEUE_SIZE,
        idle_ttl_seconds: float = DEFAULT_IDLE_TTL_SECONDS,
        bus: EventBus | None = None,
    ) -> None:
        if not callable(executor):
            raise TypeError("executor 必须是可调用的异步执行器。")
        self._executor = executor
        self._max_mailboxes = require_positive_int(max_mailboxes, "max_mailboxes")
        self._max_queue_size = require_positive_int(max_queue_size, "max_queue_size")
        self._idle_ttl_seconds = _require_positive_float(idle_ttl_seconds, "idle_ttl_seconds")
        self._bus = bus
        self._mailboxes: dict[str, SessionMailbox] = {}
        self._draining_tasks: set[asyncio.Task[None]] = set()
        self._closed: bool = False

    # 返回管理器是否已关闭
    @property
    def closed(self) -> bool:
        return self._closed

    # 返回当前在管会话邮箱数量
    def mailbox_count(self) -> int:
        return len(self._mailboxes)

    # 返回当前正忙（有在途回合或排队消息）的会话标识列表
    def active_chat_ids(self) -> tuple[str, ...]:
        return tuple(cid for cid, mb in self._mailboxes.items() if mb.is_busy())

    # 追踪后台清退或中止事件广播任务，确保 aclose() 可完整回收且无悬挂任务警告
    def _track_task(self, task: asyncio.Task[None]) -> None:
        self._draining_tasks.add(task)
        task.add_done_callback(self._draining_tasks.discard)

    # 当单会话邮箱空闲超时自行退场时，按对象身份精确从映射表移除，防误删新建邮箱
    def _handle_mailbox_evicted(self, mailbox: SessionMailbox) -> None:
        if self._mailboxes.get(mailbox.chat_id) is mailbox:
            self._mailboxes.pop(mailbox.chat_id, None)

    # 当工作项在邮箱内被取消且配置了 EventBus 时，异步补发 TurnError(aborted=True) 唤醒等待流
    def _handle_item_aborted(self, message: InboundMessage, reason: str) -> None:
        if self._bus is None or self._bus.closed:
            return
        task = asyncio.create_task(
            self._bus.publish(
                TurnError(
                    chat_id=message.chat_id,
                    error=reason,
                    aborted=True,
                    error_kind="aborted",
                    correlation_id=message.correlation_id,
                )
            ),
            name=f"mailbox-abort-notify:{message.chat_id}",
        )
        self._track_task(task)

    # 超出 max_mailboxes 上限时按最久未用顺序淘汰空闲邮箱并追踪其消费者协程取消退场
    def _evict_overflow_idle(self) -> None:
        if len(self._mailboxes) <= self._max_mailboxes:
            return
        for cid, mailbox in list(self._mailboxes.items()):
            if len(self._mailboxes) <= self._max_mailboxes:
                break
            if mailbox.is_busy():
                continue
            self._mailboxes.pop(cid, None)
            for task in mailbox._begin_close(reason="会话邮箱容量淘汰"):
                self._track_task(task)

    # 将入站消息派发至对应 chat_id 邮箱的 FIFO 队列（不同 chat_id 并发执行），返回回合完成 Future
    def dispatch(self, message: InboundMessage) -> asyncio.Future[None]:
        if self._closed:
            raise MailboxClosedError("会话邮箱管理器已关闭，拒绝派发新消息。")
        if not isinstance(message, InboundMessage):
            raise TypeError(f"dispatch 仅接受 InboundMessage，实际收到 {type(message).__name__}")
        chat_id = message.chat_id
        if not isinstance(chat_id, str) or not chat_id.strip() or chat_id != chat_id.strip():
            raise ValueError(f"非法的消息 chat_id（必须为不含首尾空白的非空字符串）：{chat_id!r}")

        mailbox = self._mailboxes.pop(chat_id, None)
        if mailbox is None or mailbox.closed:
            mailbox = SessionMailbox(
                chat_id,
                self._executor,
                max_queue_size=self._max_queue_size,
                idle_ttl_seconds=self._idle_ttl_seconds,
                on_evict=self._handle_mailbox_evicted,
                on_aborted=self._handle_item_aborted if self._bus is not None else None,
            )
        self._mailboxes[chat_id] = mailbox
        fut = mailbox.enqueue(message)
        self._evict_overflow_idle()
        return fut

    # 精准取消指定会话当前在途回合（提供 correlation_id 时绝不误杀更新回合），保持队列与消费者存活
    def cancel_active(
        self,
        chat_id: str,
        correlation_id: str | None = None,
        *,
        reason: str = "用户已取消当前请求",
    ) -> bool:
        return self.abort(
            chat_id,
            reason=reason,
            clear_pending=False,
            target_correlation_id=correlation_id or "",
        )

    # 中止指定会话的在途回合及可选清空排队消息，会话不存在时返回 False
    def abort(
        self,
        chat_id: str,
        *,
        reason: str = "用户已取消当前请求",
        clear_pending: bool = True,
        target_correlation_id: str = "",
    ) -> bool:
        mailbox = self._mailboxes.get(chat_id)
        if mailbox is None:
            return False
        return mailbox.abort(
            reason=reason,
            clear_pending=clear_pending,
            target_correlation_id=target_correlation_id,
        )

    # 中止指定会话的在途回合（默认清空排队消息）并在有界超时内等待在途回合与中止通知协程全部退场
    async def abort_and_wait(
        self,
        chat_id: str,
        *,
        reason: str = "用户已取消当前请求",
        clear_pending: bool = True,
        target_correlation_id: str = "",
        timeout: float = DEFAULT_CLOSE_TIMEOUT_SECONDS,
    ) -> bool:
        wait_timeout = require_non_negative_float(timeout, "timeout")
        mailbox = self._mailboxes.get(chat_id)
        if mailbox is None:
            return False
        loop = asyncio.get_running_loop()
        deadline = loop.time() + wait_timeout
        aborted = await mailbox.abort_and_wait(
            reason=reason,
            clear_pending=clear_pending,
            target_correlation_id=target_correlation_id,
            timeout=wait_timeout,
        )
        notify_name = f"mailbox-abort-notify:{chat_id}"
        notify_tasks = [
            t for t in list(self._draining_tasks) if not t.done() and t.get_name() == notify_name
        ]
        if notify_tasks:
            remaining = max(0.0, deadline - loop.time())
            await asyncio.wait(notify_tasks, timeout=remaining)
        return aborted

    # 中止全部在管会话的在途回合（默认同步清空排队项），返回实际命中取消的会话数
    def abort_all(
        self,
        *,
        reason: str = "服务正在关闭",
        clear_pending: bool = True,
    ) -> int:
        count = 0
        for mailbox in list(self._mailboxes.values()):
            if mailbox.abort(reason=reason, clear_pending=clear_pending):
                count += 1
        return count

    # 无锁查询指定会话当前是否忙碌（供后台定时提醒与值班任务非阻塞让位）
    def is_busy(self, chat_id: str) -> bool:
        mailbox = self._mailboxes.get(chat_id)
        return mailbox.is_busy() if mailbox is not None else False

    # 幂等关闭管理器：取消全部活跃回合与消费者协程并在有界超时内完成清退，不遗留悬挂任务
    async def aclose(
        self,
        *,
        reason: str = "服务正在关闭",
        timeout: float = DEFAULT_CLOSE_TIMEOUT_SECONDS,
    ) -> None:
        wait_timeout = require_non_negative_float(timeout, "timeout")
        if self._closed and not self._mailboxes and not self._draining_tasks:
            return
        self._closed = True
        mailboxes = list(self._mailboxes.values())
        self._mailboxes.clear()
        tasks: list[asyncio.Task[None]] = []
        for mailbox in mailboxes:
            tasks.extend(mailbox._begin_close(reason=reason))
        for draining in list(self._draining_tasks):
            if not draining.done():
                tasks.append(draining)
        if tasks:
            loop = asyncio.get_running_loop()
            deadline = loop.time() + wait_timeout
            _, pending = await asyncio.wait(tasks, timeout=wait_timeout)
            if pending:
                for task in pending:
                    task.cancel(msg=reason)
                await asyncio.sleep(0)
            # 回收在消费者退场瞬间新派生的中止通知后台任务，确保 aclose() 返回时零残留活跃任务
            extra_tasks = [t for t in list(self._draining_tasks) if not t.done()]
            if extra_tasks:
                remaining = max(0.0, deadline - loop.time())
                _, extra_pending = await asyncio.wait(extra_tasks, timeout=remaining)
                if extra_pending:
                    for task in extra_pending:
                        task.cancel(msg=reason)
                    await asyncio.sleep(0)
