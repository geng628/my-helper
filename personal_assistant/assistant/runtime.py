"""Layer 3 单线程 100% 事件驱动微内核编排器（AssistantRuntime）：零线程、零硬编码通道名、统一事件总线与优雅退场。"""
from __future__ import annotations

import asyncio
import contextlib
import signal
import sys
import time
from collections.abc import Callable, Mapping
from typing import TextIO

from personal_assistant.assistant.app import AssistantApp
from personal_assistant.assistant.async_bg_runner import AsyncPeriodicLoop
from personal_assistant.assistant.channels import (
    ChannelAdapter,
    ChannelRegistry,
    DeliveryReport,
)
from personal_assistant.assistant.events import (
    BackgroundTaskCompleted,
    BaseEvent,
    ChannelStatusChanged,
    ConfigReloadRequested,
    EventBus,
    GuardDeniedError,
    InboundMessage,
    OutboundMessage,
    OutboundSource,
    StateChanged,
    SystemShutdown,
    TurnAbortRequested,
    TurnError,
    TurnFinished,
)
from personal_assistant.assistant.mailbox import SessionMailboxManager
from personal_assistant.assistant.scheduler import SchedulerEngine, SchedulerService
from personal_assistant.assistant.watch_collectors import FeedFetchFn
from personal_assistant.assistant.watchman import (
    DEFAULT_WATCH_INTERVAL_SECONDS,
    WatchmanEngine,
    WatchmanPolicy,
    WatchmanService,
)
from personal_assistant.shared.net_http import AsyncSafeHttpClient
from personal_assistant.shared.primitives import require_non_negative_float

DEFAULT_SCHEDULER_INTERVAL_SECONDS = 5.0
DEFAULT_IDLE_CONSOLIDATE_INTERVAL_SECONDS = 60.0
DEFAULT_STARTUP_DEFER_GRACE_SECONDS = 5.0
_MAX_BG_TASK_CMD_PREVIEW = 120
_MAX_BG_TASK_TAIL_PREVIEW = 1200

__all__ = [
    "AssistantRuntime",
    "DEFAULT_IDLE_CONSOLIDATE_INTERVAL_SECONDS",
    "DEFAULT_SCHEDULER_INTERVAL_SECONDS",
    "DEFAULT_STARTUP_DEFER_GRACE_SECONDS",
]


# 单线程 100% 事件驱动微内核运行时：托管通道注册表、Pipe B 入站鉴权、邮箱排程、定时与值班服务及原生信号优雅停机
class AssistantRuntime:
    # 绑定纯异步 AssistantApp 与可选周期调度/值班/空闲沉淀参数，完成总线事件订阅、Pipe B 守卫与通道无感知主动路由装配
    def __init__(
        self,
        app: AssistantApp,
        *,
        scheduler_interval: float = DEFAULT_SCHEDULER_INTERVAL_SECONDS,
        watch_interval: float = DEFAULT_WATCH_INTERVAL_SECONDS,
        idle_consolidate_interval: float = DEFAULT_IDLE_CONSOLIDATE_INTERVAL_SECONDS,
        watch_policy: WatchmanPolicy | None = None,
        enable_watch_probes: bool = False,
        watch_fetch_fn: FeedFetchFn | None = None,
        watch_http_client: AsyncSafeHttpClient | None = None,
        start_scheduler: bool = True,
        start_watchman: bool = True,
        start_idle_consolidator: bool = True,
        startup_defer_grace_seconds: float = DEFAULT_STARTUP_DEFER_GRACE_SECONDS,
        clock: Callable[[], float] | None = None,
        log_stream: TextIO | None = None,
    ) -> None:
        sched_iv = require_non_negative_float(scheduler_interval, "scheduler_interval")
        if sched_iv <= 0.0:
            raise ValueError("scheduler_interval 必须大于 0。")
        watch_iv = require_non_negative_float(watch_interval, "watch_interval")
        idle_iv = require_non_negative_float(
            idle_consolidate_interval,
            "idle_consolidate_interval",
        )
        grace_sec = require_non_negative_float(
            startup_defer_grace_seconds,
            "startup_defer_grace_seconds",
        )

        self.app = app
        self.bus: EventBus = app.bus
        self.channels: ChannelRegistry = app.channels
        self.mailboxes: SessionMailboxManager = app.mailbox_manager
        self._log_stream = log_stream if log_stream is not None else sys.stderr
        self._start_scheduler = bool(start_scheduler)
        self._start_watchman = bool(start_watchman)
        self._start_idle_consolidator = bool(start_idle_consolidator)
        self._scheduler_interval = sched_iv
        self._watch_interval = watch_iv
        self._idle_consolidate_interval = idle_iv
        self._startup_defer_grace_seconds = grace_sec
        self._clock: Callable[[], float] = clock or time.monotonic
        self._enable_watch_probes = enable_watch_probes
        self._watch_fetch_fn = watch_fetch_fn
        self._watch_http_client = watch_http_client
        self._started = False
        self._closed = False
        self._shutdown_event = asyncio.Event()
        self._installed_signals: list[signal.Signals] = []
        self._unsubscribers: list[Callable[[], None]] = []
        self._pending_inbound_futures: dict[str, asyncio.Future[None]] = {}
        self._shutdown_tasks: set[asyncio.Task[None]] = set()
        self._channel_starting_since: dict[str, float] = {}
        self._grace_wake_handles: dict[str, asyncio.TimerHandle] = {}

        # 构造纯基于 ChannelRegistry 能力谓词的定时调度与值班引擎（零通道名硬编码）
        self.scheduler_engine: SchedulerEngine = app.create_scheduler_engine(
            deliver=self._deliver_scheduled,
            chat_filter=self.channels.is_authorized_chat,
            is_busy=self._is_scheduler_chat_busy,
        )
        self.scheduler_service = SchedulerService(
            self.scheduler_engine,
            poll_interval=sched_iv,
            log_stream=self._log_stream,
        )
        self.watchman_engine: WatchmanEngine = app.create_watchman_engine(
            target_chat_id=self.channels.primary_proactive_chat_id,
            deliver=self._deliver_watch,
            policy=watch_policy,
        )
        self.watchman_service: WatchmanService | None = (
            WatchmanService(
                self.watchman_engine,
                poll_interval=watch_iv,
                enable_probes=enable_watch_probes,
                fetch_fn=watch_fetch_fn,
                http_client=watch_http_client,
                log_stream=self._log_stream,
            )
            if watch_iv > 0.0
            else None
        )
        self.idle_consolidator_loop: AsyncPeriodicLoop | None = (
            self._build_idle_consolidator_loop() if idle_iv > 0.0 else None
        )

        # 接入 Pipe B 故障关闭入站鉴权守卫、全部核心总线事件处理器与定时任务变更唤醒钩子
        self._wire_bus_handlers()
        self.app.set_schedule_change_hook(self._on_schedule_changed)

    # 构造后台空闲记忆沉淀周期巡检循环（复用 AsyncPeriodicLoop 统一异常脱敏隔离与零延迟停机）
    def _build_idle_consolidator_loop(self) -> AsyncPeriodicLoop:
        return AsyncPeriodicLoop(
            poll_interval=self._idle_consolidate_interval,
            task_name="runtime-idle-consolidator",
            log_prefix="consolidator",
            tick_fn=self._run_idle_consolidation_tick,
            log_stream=self._log_stream,
        )

    # 执行单轮空闲记忆沉淀扫描（停机或关闭自动沉淀时直接跳过，异常交由 AsyncPeriodicLoop 脱敏隔离）
    async def _run_idle_consolidation_tick(self) -> None:
        if self._closed or not self.app.auto_consolidate:
            return
        await self.app.schedule_idle_consolidations()

    # 返回运行时是否已完成启动且尚未关闭
    @property
    def is_running(self) -> bool:
        return self._started and not self._closed

    # 注册一个通道适配器至共享 ChannelRegistry（启动前或运行中按需接入）
    def register_channel(self, adapter: ChannelAdapter) -> None:
        self.channels.register(adapter)

    # 定时任务新增或变更时立刻唤醒 SchedulerService，消除轮询间隔等待
    def _on_schedule_changed(self, _chat_id: str, _detail: str) -> None:
        if not self._closed:
            self.scheduler_service.wake()

    # 返回供 Web/UI 跨通道广播的安全脱敏事件字典（自动接入 ChannelRegistry 不透明会话前缀擦除）
    def sanitize_event_for_broadcast(self, event: BaseEvent | Mapping[str, object]) -> dict[str, object]:
        return self.bus.sanitize_for_broadcast(
            event,
            opaque_chat_prefixes=self.channels.opaque_chat_prefixes(),
        )

    # 注册中心 Pipe B 入站通道归属守卫与全部事件驱动订阅器
    def _wire_bus_handlers(self) -> None:
        self._unsubscribers.append(
            self.bus.add_inbound_guard("channel_authorization", self._guard_inbound_channel)
        )
        self._unsubscribers.append(self.bus.subscribe(InboundMessage, self._on_inbound_message))
        self._unsubscribers.append(self.bus.subscribe(TurnAbortRequested, self._on_turn_abort))
        self._unsubscribers.append(self.bus.subscribe(TurnFinished, self._on_turn_finished))
        self._unsubscribers.append(
            self.bus.subscribe(BackgroundTaskCompleted, self._on_background_task_completed)
        )
        self._unsubscribers.append(self.bus.subscribe(ConfigReloadRequested, self._on_config_reload))
        self._unsubscribers.append(self.bus.subscribe(ChannelStatusChanged, self._on_channel_status_changed))
        self._unsubscribers.append(self.bus.subscribe(SystemShutdown, self._on_system_shutdown))

    # 启动宽限到期回调：清理定时器句柄并立刻唤醒调度器，防止长期卡在 starting 的通道饿死定时提醒
    def _on_startup_grace_expired(self, channel_id: str) -> None:
        self._grace_wake_handles.pop(channel_id, None)
        if not self._closed:
            self.scheduler_service.wake()

    # 取消并移除指定通道的启动宽限唤醒定时器句柄
    def _cancel_grace_timer(self, channel_id: str) -> None:
        handle = self._grace_wake_handles.pop(channel_id, None)
        if handle is not None:
            handle.cancel()

    # 判断指定通道是否仍处于有界启动握手宽限期内（超时即放行并按需挂接单次到期唤醒，杜绝无限饿死）
    def _is_channel_within_startup_grace(self, adapter: ChannelAdapter) -> bool:
        try:
            state = adapter.status_snapshot().get("state")
        except Exception:  # noqa: BLE001
            return False
        cid = adapter.channel_id
        if state != "starting":
            self._channel_starting_since.pop(cid, None)
            self._cancel_grace_timer(cid)
            return False
        if self._startup_defer_grace_seconds <= 0.0:
            self._cancel_grace_timer(cid)
            return False
        now = self._clock()
        started_at = self._channel_starting_since.setdefault(cid, now)
        elapsed = now - started_at
        if elapsed >= self._startup_defer_grace_seconds:
            self._cancel_grace_timer(cid)
            return False
        if not self._closed and cid not in self._grace_wake_handles:
            remaining = max(0.0, self._startup_defer_grace_seconds - elapsed)
            with contextlib.suppress(RuntimeError):
                loop = asyncio.get_running_loop()
                self._grace_wake_handles[cid] = loop.call_later(
                    remaining,
                    self._on_startup_grace_expired,
                    cid,
                )
        return True

    # 判断定时调度目标会话是否正忙：含主对话忙态与通道有界首轮握手期（宽限超时即放行投递并降级落待看）
    def _is_scheduler_chat_busy(self, chat_id: str) -> bool:
        if self.app.is_session_busy(chat_id):
            return True
        try:
            owner = self.channels.owner_for(chat_id)
        except Exception:  # noqa: BLE001
            return False
        if owner is None:
            return False
        if self._is_channel_within_startup_grace(owner):
            return True
        if owner.mirrors_proactive_to_peers:
            for peer in self.channels.list_channels():
                if peer is owner or not peer.receives_proactive_mirror:
                    continue
                if self._is_channel_within_startup_grace(peer):
                    return True
        return False

    # 跟踪通道进入或离开 starting 态：进入时起算宽限起点，离开为任意终态（running/error/disabled/stopped 等）立刻唤醒调度器
    def _on_channel_status_changed(self, event: BaseEvent) -> None:
        if not isinstance(event, ChannelStatusChanged):
            return
        if event.state == "starting":
            self._channel_starting_since.setdefault(event.channel_id, self._clock())
            return
        self._channel_starting_since.pop(event.channel_id, None)
        self._cancel_grace_timer(event.channel_id)
        if not self._closed:
            self.scheduler_service.wake()

    # Pipe B 故障关闭入站守卫：运行已关闭直接拒收；校验 chat_id 存在唯一授权归属通道且 channel_id 精确匹配防伪造
    def _guard_inbound_channel(self, event: InboundMessage) -> bool:
        if self._closed:
            return False
        owner = self.channels.owner_for(event.chat_id)
        if owner is None:
            return False
        if event.channel_id and owner.channel_id != event.channel_id:
            return False
        return True

    # 当本地主控通道无就绪镜像端或全部镜像端投递失败时，将主动提醒摘要兜底落入 watch/inbox.md
    def _append_mirror_fallback(self, chat_id: str, text: str) -> None:
        try:
            title = " ".join(text.splitlines()[:1]).strip()[:120] or "主动提醒"
            self.app.watch_store.append_inbox(
                title,
                detail=text[:600],
                source=f"proactive:{chat_id}",
            )
        except Exception as exc:  # noqa: BLE001
            safe = self.bus.redactor.redact_text(str(exc))
            self._log_stream.write(f"[AssistantRuntime] 写入待看兜底失败：{safe}\n")

    # 统一主动消息出站投递：经 ChannelRegistry 能力路由直达属主并按需镜像（失败向上抛错保先投递后投影），同时广播观测事件
    async def deliver_proactive(
        self,
        chat_id: str,
        text: str,
        *,
        source: OutboundSource = "proactive",
        mirror_proactive: bool = True,
        correlation_id: str = "",
        emit_state_changed: bool = True,
    ) -> DeliveryReport:
        owner = self.channels.owner_for(chat_id)
        origin_channel = owner.channel_id if owner is not None else ""
        outbound = OutboundMessage(
            chat_id=chat_id,
            text=text,
            source=source,
            origin_channel_id=origin_channel,
            mirror_proactive=mirror_proactive,
            correlation_id=correlation_id,
        )
        report = await self.channels.deliver_outbound(
            outbound,
            on_mirror_fallback=self._append_mirror_fallback,
        )
        if not self.bus.closed:
            await self.bus.publish(outbound)
            if emit_state_changed:
                await self.bus.publish(
                    StateChanged(
                        scope="messages",
                        chat_id=chat_id,
                        detail=f"proactive:{source}",
                    )
                )
        return report

    # 定时调度出站投递适配器：停机后以取消态干净退出防误写失败日志，否则交由 ChannelRegistry 能力路由（落库后再发 messages 失效）
    async def _deliver_scheduled(self, chat_id: str, text: str) -> None:
        if self._closed:
            raise asyncio.CancelledError("AssistantRuntime 已关闭，中止定时投递。")
        await self.deliver_proactive(
            chat_id,
            text,
            source="proactive",
            mirror_proactive=True,
            emit_state_changed=False,
        )

    # 值班与每日复盘出站投递适配器：严格钉定起始解析的 chat_id 并复核其属主就绪态，杜绝半途切换造成跨会话投递或账本裂脑
    async def _deliver_watch(self, chat_id: str, text: str) -> None:
        if self._closed:
            raise asyncio.CancelledError("AssistantRuntime 已关闭，中止值班投递。")
        owner = self.channels.owner_for(chat_id)
        ready = False
        if owner is not None:
            try:
                ready = bool(owner.is_ready())
            except Exception:  # noqa: BLE001
                ready = False
        if owner is None or not ready:
            raise RuntimeError(f"已钉定的主动投递目标会话 {chat_id!r} 当前不可用，拒绝改道投递。")
        await self.deliver_proactive(chat_id, text, source="proactive", mirror_proactive=True)

    # 公共入站提交入口：停机态故障关闭，运行态先过 Pipe B 守卫再派发至目标会话邮箱
    async def dispatch_inbound(self, message: InboundMessage) -> asyncio.Future[None]:
        if self._closed:
            raise GuardDeniedError("AssistantRuntime 已关闭，拒绝处理入站请求。", guard_name="runtime_closed")
        await self.bus.check_inbound(message)
        fut = self.mailboxes.dispatch(message)
        return fut

    # 事件驱动入站处理器：通过 EventBus 发布 InboundMessage 时先过 Pipe B 守卫，通过后派发入会话邮箱（拒绝时发 TurnError）
    async def _on_inbound_message(self, event: BaseEvent) -> None:
        if not isinstance(event, InboundMessage) or self._closed:
            return
        try:
            await self.bus.check_inbound(event)
        except GuardDeniedError as exc:
            if not self.bus.closed:
                await self.bus.publish(
                    TurnError(
                        chat_id=event.chat_id,
                        error=exc.reason,
                        aborted=False,
                        error_kind="unauthorized",
                        correlation_id=event.correlation_id,
                    )
                )
            return
        fut = self.mailboxes.dispatch(event)
        key = event.correlation_id or event.event_id
        self._pending_inbound_futures[key] = fut
        fut.add_done_callback(lambda f, k=key: self._consume_inbound_future(k, f))

    # 消费异步派发 Future 尾部异常（防未检索异常告警，真实业务错误已由 execute_inbound_message 广播 TurnError）
    def _consume_inbound_future(self, key: str, fut: asyncio.Future[None]) -> None:
        self._pending_inbound_futures.pop(key, None)
        if not fut.cancelled():
            with contextlib.suppress(BaseException):
                _ = fut.exception()

    # 事件驱动精准取消处理器：透传 target_correlation_id 与 clear_pending 至 SessionMailboxManager（遵循 Trap #4）
    def _on_turn_abort(self, event: BaseEvent) -> None:
        if not isinstance(event, TurnAbortRequested):
            return
        self.mailboxes.abort(
            event.chat_id,
            reason=event.reason,
            clear_pending=event.clear_pending,
            target_correlation_id=event.target_correlation_id,
        )

    # 回合完成出站投递处理器：构造 OutboundMessage 广播并经 ChannelRegistry 投递至该会话唯一属主通道
    async def _on_turn_finished(self, event: BaseEvent) -> None:
        if not isinstance(event, TurnFinished) or self._closed:
            return
        owner = self.channels.owner_for(event.chat_id)
        origin_channel = owner.channel_id if owner is not None else ""
        outbound = OutboundMessage(
            chat_id=event.chat_id,
            text=event.reply,
            source="chat",
            files=event.files,
            origin_channel_id=origin_channel,
            mirror_proactive=False,
            cache=event.cache,
            correlation_id=event.correlation_id,
        )
        if not self.bus.closed:
            await self.bus.publish(outbound)
            await self.bus.publish(
                StateChanged(
                    scope="messages",
                    chat_id=event.chat_id,
                    detail=f"turn_finished:{event.message_id}",
                )
            )
        if owner is not None:
            await self.channels.deliver_outbound(outbound)

    # 沙箱后台长命令完成处理器：脱敏组装摘要，优先经能力路由送达所属/主通道并落库主动消息，无通道时落盘 inbox.md
    async def _on_background_task_completed(self, event: BaseEvent) -> None:
        if not isinstance(event, BackgroundTaskCompleted) or self._closed:
            return
        cmd_preview = self.bus.redactor.redact_text(event.command).strip()[:_MAX_BG_TASK_CMD_PREVIEW]
        tail_clean = self.bus.redactor.redact_text(event.output_tail).strip()[:_MAX_BG_TASK_TAIL_PREVIEW]
        exit_desc = "未知" if event.exit_code is None else str(event.exit_code)
        dur_desc = f"，耗时 {event.duration_ms:.0f}ms" if event.duration_ms is not None else ""
        header = f"[后台命令完成] #{event.execution_id}（{event.status}，退出码 {exit_desc}{dur_desc}）：`{cmd_preview}`"
        summary = f"{header}\n{tail_clean}" if tail_clean else header

        target_chat = ""
        if event.chat_id and self.channels.is_authorized_chat(event.chat_id):
            target_chat = event.chat_id
        else:
            target_chat = self.channels.primary_proactive_chat_id()

        if target_chat:
            try:
                await self.deliver_proactive(
                    target_chat,
                    summary,
                    source="proactive",
                    mirror_proactive=True,
                    correlation_id=event.correlation_id,
                    emit_state_changed=False,
                )
            except Exception as exc:  # noqa: BLE001
                safe = self.bus.redactor.redact_text(str(exc))
                self._log_stream.write(f"[AssistantRuntime] 推送后台命令完成摘要失败，已降级待看箱：{safe}\n")
                self._append_mirror_fallback(target_chat, summary)
            msg_id = await self.app.state.append_proactive_message(target_chat, summary)
            if not self.bus.closed:
                await self.bus.publish(
                    StateChanged(
                        scope="messages",
                        chat_id=target_chat,
                        detail=f"proactive:bg_task:{msg_id}",
                    )
                )
        else:
            self._append_mirror_fallback(event.chat_id or "background", summary)

        if not self.bus.closed:
            await self.bus.publish(
                StateChanged(
                    scope="tasks",
                    chat_id=target_chat or event.chat_id,
                    detail=f"bg_task:{event.execution_id}:{event.status}",
                )
            )

    # 配置热重载事件处理器：按作用域刷新模型、唤醒值班或广播通道状态失效
    async def _on_config_reload(self, event: BaseEvent) -> None:
        if not isinstance(event, ConfigReloadRequested) or self._closed:
            return
        if event.scope == "models":
            self.app.reload_llm(model_name=event.target or None)
            if not self.bus.closed:
                await self.bus.publish(StateChanged(scope="models", detail=event.target or "reload"))
        elif event.scope == "watch":
            if self.watchman_service is not None:
                self.watchman_service.wake()
            if not self.bus.closed:
                await self.bus.publish(StateChanged(scope="watch", detail="reload"))
        elif event.scope == "channels":
            if not self.bus.closed:
                await self.bus.publish(StateChanged(scope="channels", detail=event.target or "reload"))

    # 系统关服事件处理器：置位内部停机事件供 serve/wait_until_shutdown 立即退出
    def _on_system_shutdown(self, event: BaseEvent) -> None:
        if isinstance(event, SystemShutdown):
            self._shutdown_event.set()

    # 在当前运行的 asyncio 事件循环上安装原生 SIGINT / SIGTERM 信号处理器（零后台线程与零 os.pipe 黑魔法）
    def install_signal_handlers(self) -> None:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            if sig in self._installed_signals:
                continue

            # 收到操作系统停机信号后置位停机事件并异步广播 SystemShutdown
            def _handle(s: signal.Signals = sig) -> None:
                if self._shutdown_event.is_set():
                    return
                self._shutdown_event.set()
                if not self.bus.closed:
                    task = asyncio.create_task(
                        self.bus.publish(SystemShutdown(reason=f"收到信号 {s.name}，正在优雅停机")),
                        name=f"runtime-shutdown-signal-{s.name}",
                    )
                    self._shutdown_tasks.add(task)
                    task.add_done_callback(self._shutdown_tasks.discard)

            try:
                loop.add_signal_handler(sig, _handle)
            except (NotImplementedError, RuntimeError, ValueError):
                continue
            self._installed_signals.append(sig)

    # 卸载已安装的原生事件循环信号处理器
    def remove_signal_handlers(self) -> None:
        if not self._installed_signals:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self._installed_signals.clear()
            return
        for sig in list(self._installed_signals):
            with contextlib.suppress(NotImplementedError, RuntimeError, ValueError):
                loop.remove_signal_handler(sig)
        self._installed_signals.clear()

    # 立即唤醒定时调度循环（用于新增定时任务后加速响应）
    def wake_scheduler(self) -> None:
        self.scheduler_service.wake()

    # 立即唤醒值班巡检循环
    def wake_watchman(self) -> None:
        if self.watchman_service is not None:
            self.watchman_service.wake()

    # 立即唤醒空闲记忆沉淀巡检循环
    def wake_idle_consolidator(self) -> None:
        if self.idle_consolidator_loop is not None:
            self.idle_consolidator_loop.wake()

    # 返回运行时脱敏聚合状态快照（复用 app.runtime_status_snapshot 并补充周期服务运行态）
    async def status_snapshot(self) -> dict[str, object]:
        base = await self.app.runtime_status_snapshot()
        base["runtime"] = {
            "running": self.is_running,
            "scheduler_running": self.scheduler_service.is_running,
            "watchman_running": bool(self.watchman_service and self.watchman_service.is_running),
            "idle_consolidator_running": bool(
                self.idle_consolidator_loop and self.idle_consolidator_loop.is_running
            ),
            "channels_count": len(self.channels.list_channels()),
        }
        return base

    # 启动全部已注册通道与周期主动服务，并按需安装原生 SIGINT/SIGTERM 停机信号（中途异常自动逆序回滚）
    async def start(self, *, install_signals: bool = False) -> None:
        if self._closed:
            raise RuntimeError("AssistantRuntime 已关闭，禁止重复启动。")
        if self._started:
            return
        started_scheduler = False
        started_watchman = False
        started_idle_consolidator = False
        await self.channels.start_all(self.bus)
        try:
            if self._start_scheduler:
                self.scheduler_service.start()
                started_scheduler = True
            if self._start_watchman and self.watchman_service is not None:
                self.watchman_service.start()
                started_watchman = True
            if self._start_idle_consolidator and self.idle_consolidator_loop is not None:
                self.idle_consolidator_loop.start()
                started_idle_consolidator = True
            if install_signals:
                self.install_signal_handlers()
        except BaseException:
            self.remove_signal_handlers()
            if started_idle_consolidator and self.idle_consolidator_loop is not None:
                await self.idle_consolidator_loop.aclose(timeout=2.0)
                self.idle_consolidator_loop = self._build_idle_consolidator_loop()
            if started_watchman and self.watchman_service is not None:
                await self.watchman_service.aclose(timeout=2.0)
                self.watchman_service = WatchmanService(
                    self.watchman_engine,
                    poll_interval=self._watch_interval,
                    enable_probes=self._enable_watch_probes,
                    fetch_fn=self._watch_fetch_fn,
                    http_client=self._watch_http_client,
                    log_stream=self._log_stream,
                )
            if started_scheduler:
                await self.scheduler_service.aclose(timeout=2.0)
                self.scheduler_service = SchedulerService(
                    self.scheduler_engine,
                    poll_interval=self._scheduler_interval,
                    log_stream=self._log_stream,
                )
            await self.channels.stop_all()
            raise
        self._started = True

    # 等待直至收到 SystemShutdown 事件或操作系统停机信号
    async def wait_until_shutdown(self) -> None:
        await self._shutdown_event.wait()

    # 触发优雅停机事件（可由外部调用方或测试直接驱动完整关闭链路）
    async def request_shutdown(self, reason: str = "服务正在关闭") -> None:
        self._shutdown_event.set()
        if not self.bus.closed:
            await self.bus.publish(SystemShutdown(reason=reason))

    # 幂等严格 LIFO 有界优雅停机：摘除信号 -> 排空停机任务 -> 停值班与调度 -> 停全部通道 -> 解绑总线 -> 关闭底层 AssistantApp
    async def aclose(self, *, timeout: float = 5.0, close_app: bool = True) -> None:
        valid_timeout = require_non_negative_float(timeout, "timeout")
        if self._closed:
            return
        self._closed = True
        self._shutdown_event.set()
        for handle in list(self._grace_wake_handles.values()):
            handle.cancel()
        self._grace_wake_handles.clear()
        self._channel_starting_since.clear()
        self.remove_signal_handlers()
        if self.idle_consolidator_loop is not None:
            self.idle_consolidator_loop.request_stop()
        if self.watchman_service is not None:
            self.watchman_service.request_stop()
        self.scheduler_service.request_stop()

        if self._shutdown_tasks:
            done, pending = await asyncio.wait(list(self._shutdown_tasks), timeout=min(1.0, valid_timeout))
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            for task in done:
                with contextlib.suppress(BaseException):
                    task.result()
            self._shutdown_tasks.clear()

        if self.idle_consolidator_loop is not None:
            await self.idle_consolidator_loop.aclose(timeout=valid_timeout)
        if self.watchman_service is not None:
            await self.watchman_service.aclose(timeout=valid_timeout)
        await self.scheduler_service.aclose(timeout=valid_timeout)

        await self.channels.stop_all()

        self.app.set_schedule_change_hook(None)
        for unsub in reversed(self._unsubscribers):
            with contextlib.suppress(Exception):
                unsub()
        self._unsubscribers.clear()

        if close_app:
            await self.app.aclose(consolidation_timeout=valid_timeout)

    # 兼容 close() 别名，直接委托至幂等 aclose()
    async def close(self, *, timeout: float = 5.0, close_app: bool = True) -> None:
        await self.aclose(timeout=timeout, close_app=close_app)

    # 进入 async with 上下文时自动启动运行时
    async def __aenter__(self) -> AssistantRuntime:
        await self.start()
        return self

    # 退出 async with 上下文时确定性执行优雅停机
    async def __aexit__(self, *exc: object) -> None:
        del exc
        await self.aclose()
