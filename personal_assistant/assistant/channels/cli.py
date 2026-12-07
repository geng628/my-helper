"""Layer 3 纯异步事件驱动 CLIChannel：基于 EventBus 流式渲染与原生 loop.add_signal_handler(SIGINT) 精准取消（零线程）。"""
from __future__ import annotations

import asyncio
import contextlib
import signal
import uuid
from collections.abc import Callable, Mapping
from typing import Literal, TextIO

from personal_assistant.agent.react import (
    AgentEvent,
    ToolStart as AgentToolStart,
    ToolStep as AgentToolStep,
    ToolUpdate as AgentToolUpdate,
)
from personal_assistant.ai import (
    NoopModelClient,
    TextDelta,
    ThinkingDelta as AIThinkingDelta,
    format_cache_summary,
)
from personal_assistant.assistant.app import AssistantApp
from personal_assistant.assistant.channels import (
    ChannelCapabilities,
    ChannelRegistry,
)
from personal_assistant.assistant.events import (
    BaseEvent,
    ChannelState,
    ChannelStatusChanged,
    EventBus,
    InboundMessage,
    OutboundMessage,
    StreamDelta,
    ThinkingDelta as BusThinkingDelta,
    ToolStart as BusToolStart,
    ToolStep as BusToolStep,
    ToolUpdate as BusToolUpdate,
    TurnAbortRequested,
    TurnError,
    TurnFinished,
)
from personal_assistant.assistant.tool_definitions import ToolPresentationCatalog

_RenderMode = Literal["idle", "thinking", "tool_update", "text"]

__all__ = [
    "CLIChannel",
    "CLITurnRenderer",
]


# 终端流式事件渲染器：统一消费 EventBus 与 Agent 事件，管理 idle/thinking/tool_update/text 四态与无流式兜底
class CLITurnRenderer:
    # 初始化工具展示目录与可选输出流（缺省为 None 时透传内置 print 以兼容测试捕获）
    def __init__(
        self,
        *,
        tool_catalog: ToolPresentationCatalog | None = None,
        output_stream: TextIO | None = None,
    ) -> None:
        self._catalog = tool_catalog if tool_catalog is not None else ToolPresentationCatalog()
        self._stream = output_stream
        self._mode: _RenderMode = "idle"
        self._streamed_text: bool = False
        self._ended_with_newline: bool = True

    # 统一输出封装：指定流时写入该流，否则调用 print 保持 stdout/capsys 兼容
    def _emit(self, text: str = "", *, end: str = "\n", flush: bool = True) -> None:
        if self._stream is not None:
            print(text, end=end, file=self._stream, flush=flush)
        else:
            print(text, end=end, flush=flush)
        combined = f"{text}{end}"
        if combined:
            self._ended_with_newline = combined.endswith("\n")

    # 离开当前行内输出模式时补齐换行，防止后续前缀粘连
    def _ensure_newline(self) -> None:
        if self._mode != "idle" and not self._ended_with_newline:
            self._emit()
        self._mode = "idle"

    # 重置当前回合渲染态（用于取消或出错前确保错误提示从新行开始）
    def interrupt(self) -> None:
        self._ensure_newline()
        self._streamed_text = False

    # 消费单条 EventBus 或 Agent 流式事件并实时输出到终端
    def on_event(self, ev: BaseEvent | AgentEvent) -> None:
        if isinstance(ev, (BusThinkingDelta, AIThinkingDelta)):
            if not ev.text:
                return
            if self._mode != "thinking":
                if self._mode != "idle":
                    self._ensure_newline()
                self._emit("  [推导] ", end="")
                self._mode = "thinking"
            self._emit(ev.text, end="")
            return

        if isinstance(ev, (BusToolStart, AgentToolStart)):
            self._ensure_newline()
            self._streamed_text = False
            agent_start = (
                ev
                if isinstance(ev, AgentToolStart)
                else AgentToolStart(
                    tool=ev.tool,
                    arguments=ev.arguments,
                    call_id=ev.call_id,
                    label=ev.label,
                )
            )
            rendered = self._catalog.render_call(agent_start)
            self._emit(rendered if rendered.startswith("  ") else f"  {rendered}")
            return

        if isinstance(ev, (BusToolUpdate, AgentToolUpdate)):
            if not ev.chunk:
                return
            if self._mode != "tool_update":
                if self._mode != "idle":
                    self._ensure_newline()
                self._emit("  [输出] ", end="")
                self._mode = "tool_update"
            self._emit(ev.chunk, end="")
            return

        if isinstance(ev, (BusToolStep, AgentToolStep)):
            self._ensure_newline()
            self._streamed_text = False
            agent_step = (
                ev
                if isinstance(ev, AgentToolStep)
                else AgentToolStep(
                    tool=ev.tool,
                    arguments=ev.arguments,
                    observation=ev.observation,
                    duration_ms=ev.duration_ms,
                    is_error=ev.is_error,
                    call_id=ev.call_id,
                    label=ev.label,
                    details=dict(ev.details) if ev.details is not None else None,
                )
            )
            rendered = self._catalog.render_result(agent_step)
            for line in rendered.splitlines():
                self._emit(line if line.startswith("  ") else f"  {line}")
            return

        if isinstance(ev, (StreamDelta, TextDelta)):
            if not ev.text:
                return
            if self._mode != "text":
                if self._mode != "idle":
                    self._ensure_newline()
                self._emit("助手> ", end="")
                self._mode = "text"
                self._streamed_text = True
            self._emit(ev.text, end="")

    # 回合收尾：若已流式输出正文仅在未换行时补齐换行，否则整段打印最终回复
    def finish(self, reply: str) -> None:
        if self._streamed_text:
            self._ensure_newline()
        else:
            self._ensure_newline()
            self._emit(f"助手> {reply}")
        self._mode = "idle"
        self._streamed_text = False


# 纯异步事件驱动 CLIChannel（实现 ChannelAdapter 协议，零线程、原生 SIGINT -> TurnAbortRequested）
class CLIChannel:
    channel_id: str = "cli"
    chat_prefixes: tuple[str, ...] = ("cli", "default")
    mirrors_proactive_to_peers: bool = True
    receives_proactive_mirror: bool = False

    # 绑定 AssistantApp、会话标识与可选输出流，初始化零线程事件订阅与活跃回合追踪态
    def __init__(
        self,
        *,
        app: AssistantApp,
        chat_id: str = "cli",
        output_stream: TextIO | None = None,
    ) -> None:
        clean_cid = str(chat_id or "").strip()
        if not clean_cid:
            raise ValueError("CLIChannel chat_id 不能为空。")
        self.app = app
        self.chat_id = clean_cid
        self._output_stream = output_stream
        self._bus: EventBus | None = None
        self._registry: ChannelRegistry | None = None
        self._state: ChannelState = "stopped"
        self._bus_unsubs: list[Callable[[], None]] = []
        self._signal_tasks: set[asyncio.Task[None]] = set()
        self._active_correlation_id: str = ""
        self._active_renderer: CLITurnRenderer | None = None
        self._active_waiter: asyncio.Future[TurnFinished | TurnError] | None = None

    # 静态通道能力声明：支持本地流式渲染并向远端就绪推送端镜像主动消息
    @property
    def capabilities(self) -> ChannelCapabilities:
        return ChannelCapabilities(
            chat_prefixes=self.chat_prefixes,
            mirrors_proactive_to_peers=self.mirrors_proactive_to_peers,
            receives_proactive_mirror=self.receives_proactive_mirror,
            default_chat_id=self.chat_id,
            supports_attachments=False,
            supports_streaming=True,
        )

    # 判定指定 chat_id 是否归属本终端通道
    def owns(self, chat_id: str) -> bool:
        return chat_id == self.chat_id or chat_id in {"cli", "default"}

    # 返回通道是否处于已启动就绪态
    def is_ready(self) -> bool:
        return self._state == "running"

    # 返回脱敏只读状态快照
    def status_snapshot(self) -> dict[str, object]:
        return {
            "state": self._state,
            "chat_id": self.chat_id,
        }

    # 统一打印通道消息（支持测试注入 output_stream 或默认 stdout）
    def _print(self, text: str) -> None:
        if self._output_stream is not None:
            print(text, file=self._output_stream, flush=True)
        else:
            print(text, flush=True)

    # 发布通道生命周期状态变更事件
    async def _emit_status(self) -> None:
        bus = self._bus
        if bus is None or bus.closed:
            return
        await bus.publish(
            ChannelStatusChanged(
                channel_id=self.channel_id,
                state=self._state,
                summary=self.status_snapshot(),
            )
        )

    # 接入 EventBus 并订阅全套流式输出与回合收口事件
    async def start(self, bus: EventBus, registry: ChannelRegistry) -> None:
        if self._state == "running" and self._bus is bus:
            return
        self._bus = bus
        self._registry = registry
        for unsub in self._bus_unsubs:
            with contextlib.suppress(Exception):
                unsub()
        self._bus_unsubs.clear()

        self._bus_unsubs.append(
            bus.subscribe(
                (BusThinkingDelta, BusToolStart, BusToolUpdate, BusToolStep, StreamDelta),
                self._on_stream_event,
            )
        )
        self._bus_unsubs.append(bus.subscribe(TurnFinished, self._on_turn_finished))
        self._bus_unsubs.append(bus.subscribe(TurnError, self._on_turn_error))

        self._state = "running"
        await self._emit_status()

    # 幂等停止通道：清理事件订阅、信号广播任务与未决回合等待器
    async def stop(self) -> None:
        for unsub in reversed(self._bus_unsubs):
            with contextlib.suppress(Exception):
                unsub()
        self._bus_unsubs.clear()

        if self._active_waiter is not None and not self._active_waiter.done():
            self._active_waiter.cancel()
        self._active_waiter = None
        self._active_renderer = None
        self._active_correlation_id = ""

        if self._signal_tasks:
            tasks = list(self._signal_tasks)
            self._signal_tasks.clear()
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

        self._state = "stopped"
        await self._emit_status()

    # 出站消息投递：普通 chat 已在流式阶段渲染不重复打印，主动/系统提醒按行输出（未授权会话故障关闭拒收）
    async def deliver(self, event: OutboundMessage) -> None:
        if not self.owns(event.chat_id):
            raise ValueError(f"CLIChannel 拒绝投递未授权会话：{event.chat_id!r}")
        if event.source == "chat":
            return
        clean = event.text.strip()
        if clean:
            self._print(f"\n[主动提醒] {clean}")

    # 校验单条事件是否属于当前活跃终端回合
    def _matches_active_turn(self, event: BaseEvent) -> bool:
        if getattr(event, "chat_id", None) != self.chat_id:
            return False
        if not self._active_correlation_id:
            return False
        return not event.correlation_id or event.correlation_id == self._active_correlation_id

    # 处理流式推导、工具开始/实时输出/完成及正文增量事件
    def _on_stream_event(self, event: BaseEvent) -> None:
        if self._active_renderer is None or not self._matches_active_turn(event):
            return
        self._active_renderer.on_event(event)

    # 处理回合完成事件：收尾终端输出、展示缓存与后台记忆/压缩提示并唤醒等待者
    def _on_turn_finished(self, event: BaseEvent) -> None:
        if not isinstance(event, TurnFinished) or not self._matches_active_turn(event):
            return
        if self._active_renderer is not None:
            self._active_renderer.finish(event.reply)
        cache_info = event.cache
        if isinstance(cache_info, Mapping) and cache_info.get("llm_calls"):
            self._print(f"  [Cache] {format_cache_summary(dict(cache_info))}")
        if event.consolidation_scheduled:
            self._print("  [Memory] 后台正在自动沉淀长期记忆…")
        if event.compaction_scheduled:
            self._print("  [Compaction] 上下文已达阈值，后台正在自动压缩前情摘要…")
        waiter = self._active_waiter
        if waiter is not None and not waiter.done():
            waiter.set_result(event)

    # 处理回合错误或取消事件：确保断行后打印友好提示并唤醒等待者
    def _on_turn_error(self, event: BaseEvent) -> None:
        if not isinstance(event, TurnError) or not self._matches_active_turn(event):
            return
        if self._active_renderer is not None:
            self._active_renderer.interrupt()
        if event.aborted:
            self._print("助手> 已中断本轮回复。")
        else:
            self._print(f"助手> 本轮请求出错：{event.error}")
        waiter = self._active_waiter
        if waiter is not None and not waiter.done():
            waiter.set_result(event)

    # 在活跃回合期间向事件循环安装原生 SIGINT 处理器（首次发 TurnAbortRequested，二次直接触发 KeyboardInterrupt）
    def _install_turn_sigint_handler(
        self,
        *,
        bus: EventBus,
        correlation_id: str,
        waiter: asyncio.Future[TurnFinished | TurnError],
    ) -> Callable[[], None]:
        loop = asyncio.get_running_loop()
        prev_handler = signal.getsignal(signal.SIGINT)
        triggered = False
        installed = False

        # 恢复先前的 SIGINT 信号处理器并确保幂等执行
        def _restore() -> None:
            nonlocal installed
            if not installed:
                return
            installed = False
            with contextlib.suppress(NotImplementedError, RuntimeError, ValueError):
                loop.remove_signal_handler(signal.SIGINT)
            with contextlib.suppress(ValueError, OSError):
                signal.signal(signal.SIGINT, prev_handler)

        # 事件循环原生信号回调：首次按 Ctrl+C 发布 TurnAbortRequested，二次按下强制中止等待
        def _on_sigint() -> None:
            nonlocal triggered
            if not triggered:
                triggered = True
                if not bus.closed:
                    task = asyncio.create_task(
                        bus.publish(
                            TurnAbortRequested(
                                chat_id=self.chat_id,
                                reason="用户按下 Ctrl+C 中断",
                                clear_pending=True,
                                target_correlation_id=correlation_id,
                            )
                        ),
                        name=f"cli-sigint-abort:{self.chat_id}",
                    )
                    self._signal_tasks.add(task)
                    task.add_done_callback(self._signal_tasks.discard)
                return
            _restore()
            if not waiter.done():
                waiter.set_exception(KeyboardInterrupt())

        try:
            loop.add_signal_handler(signal.SIGINT, _on_sigint)
            installed = True
        except (NotImplementedError, RuntimeError, ValueError):
            installed = False
        return _restore

    # 经 EventBus 发起单轮终端用户对话：挂接原生 SIGINT 取消、实时流式渲染并等待回合收口
    async def send_user_message(
        self,
        text: str,
        *,
        correlation_id: str = "",
    ) -> TurnFinished | TurnError:
        clean_text = text.strip()
        if not clean_text:
            raise ValueError("消息内容不能为空。")
        if isinstance(self.app.llm, NoopModelClient):
            err_msg = "未配置真实大模型（LLM_MODE!=on）。请运行 `uv run python -m personal_assistant setup` 或配置 API Key。"
            self._print(f"助手> {err_msg}")
            return TurnError(
                chat_id=self.chat_id,
                error=err_msg,
                aborted=False,
                error_kind="not_configured",
            )
        bus = self._bus
        if bus is None or bus.closed:
            raise RuntimeError("CLIChannel 尚未启动或 EventBus 已关闭。")

        loop = asyncio.get_running_loop()
        corr_id = correlation_id or uuid.uuid4().hex
        waiter: asyncio.Future[TurnFinished | TurnError] = loop.create_future()
        self._active_correlation_id = corr_id
        self._active_renderer = CLITurnRenderer(
            tool_catalog=getattr(self.app, "tool_catalog", None),
            output_stream=self._output_stream,
        )
        self._active_waiter = waiter
        restore_sigint = self._install_turn_sigint_handler(
            bus=bus,
            correlation_id=corr_id,
            waiter=waiter,
        )
        completed = False
        try:
            await bus.publish(
                InboundMessage(
                    chat_id=self.chat_id,
                    channel_id=self.channel_id,
                    text=clean_text,
                    correlation_id=corr_id,
                )
            )
            result = await waiter
            completed = True
            return result
        finally:
            restore_sigint()
            if not completed:
                self.app.abort_turn(
                    self.chat_id,
                    reason="终端回合提前中断",
                    clear_pending=True,
                    target_correlation_id=corr_id,
                )
            self._active_correlation_id = ""
            self._active_renderer = None
            self._active_waiter = None
            if self._signal_tasks:
                pending = list(self._signal_tasks)
                self._signal_tasks.clear()
                await asyncio.gather(*pending, return_exceptions=True)
