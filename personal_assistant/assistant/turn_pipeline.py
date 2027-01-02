"""入站回合执行管线：拆解上下文准备、前置工具安全钩子、流式帧/总线映射、ReAct 消费与 shielded 落库收尾。"""
from __future__ import annotations

import asyncio
import contextlib
import inspect
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import date

from personal_assistant.agent.plugins import RuntimeEvent, TaskEvent
from personal_assistant.agent.react import (
    AgentEvent,
    ToolStart as AgentToolStart,
    ToolStep as AgentToolStep,
    ToolUpdate as AgentToolUpdate,
    TurnEnd,
    iter_react,
)
from personal_assistant.agent.tools import (
    BeforeToolCallDecision,
    ToolCallContext,
    ToolRegistry,
)
from personal_assistant.ai import (
    CacheMonitor,
    Context,
    LLMNotConfigured,
    ModelInvoker,
    NoopModelClient,
    StreamDone,
    StreamError,
    StreamOptions,
    TextDelta,
    ThinkingDelta as AIThinkingDelta,
)
from personal_assistant.assistant.attachments import OutboundFile, OutboundFileCollector
from personal_assistant.assistant.background_turn import check_protected_watch_write_call
from personal_assistant.assistant.channels import ChannelRegistry
from personal_assistant.assistant.compactor import BackgroundCompactor, SessionCompactor
from personal_assistant.assistant.consolidator import BackgroundConsolidator, ConsolidationResult
from personal_assistant.assistant.context import ContextAssembler
from personal_assistant.assistant.db import StateStore
from personal_assistant.assistant.events import (
    EventBus,
    InboundMessage,
    StreamDelta,
    ThinkingDelta as BusThinkingDelta,
    ToolStart as BusToolStart,
    ToolStep as BusToolStep,
    ToolUpdate as BusToolUpdate,
    TurnError,
    TurnFinished,
    TurnStarted,
)
from personal_assistant.assistant.mailbox import SessionMailboxManager, TurnAbortedError
from personal_assistant.assistant.memory import MemoryStore
from personal_assistant.assistant.turn_guard import GuardedTurnLLM
from personal_assistant.assistant.turn_trace import (
    _build_persisted_turn_trace,
    finite_non_neg_ms,
    resolve_model_label,
)
from personal_assistant.assistant.watch_store import WatchStore, WatchStoreError

TurnEventCallback = Callable[[AgentEvent], None | Awaitable[None]]


# 流式回合结束哨兵：用于通知 stream_chat 队列消费循环安全收尾
class _TurnSentinel:
    pass


_TURN_FINISHED_SENTINEL = _TurnSentinel()
TurnSink = tuple[TurnEventCallback | None, asyncio.Queue[dict[str, object] | _TurnSentinel]]


# 单次入站回合的结构化执行结果（携带对外 done/aborted 负载与强类型出站附件列表）
@dataclass(frozen=True, slots=True)
class TurnExecutionOutcome:
    payload: dict[str, object]
    outbound_files: tuple[OutboundFile, ...] = ()
    aborted: bool = False


# 单轮上下文准备阶段的只读快照产物，供 ReAct 循环与原子提交阶段共用
@dataclass(frozen=True, slots=True)
class PreparedTurnContext:
    context: Context
    tool_context: dict[str, object]
    outbound_collector: OutboundFileCollector
    created_at: str
    snapshot_compacted_until: int
    watch_notes_state: tuple[str, str]


# ReAct 事件消费阶段的可变累加器（中途异常或取消时仍保留 turn_ended 供 finally 判定）
@dataclass(slots=True)
class TurnLoopResult:
    reply: str = ""
    traces: list[dict[str, object]] = field(default_factory=list)
    thinking_parts: list[str] = field(default_factory=list)
    aborted_reason: str | None = None
    turn_ended: bool = False
    ttft_ms: float | None = None
    llm_ms: float = 0.0
    tool_ms: float = 0.0
    total_ms: float = 0.0


# 回合管线运行期依赖包：通过显式注入解耦 AssistantApp，确保单向依赖零环路
@dataclass(frozen=True, slots=True)
class TurnRuntimeDeps:
    state: StateStore
    memory: MemoryStore
    bus: EventBus
    channels: ChannelRegistry
    watch_store: WatchStore
    context_assembler: ContextAssembler
    cache_monitor: CacheMonitor
    tool_registry: ToolRegistry
    compactor: SessionCompactor
    background_consolidator: BackgroundConsolidator
    background_compactor: BackgroundCompactor
    auto_consolidate: bool
    auto_compact: bool
    max_turn_steps: int
    max_turn_tokens: int
    max_turn_seconds: float
    max_repeated_tool_calls: int
    clock: Callable[[], float]
    turn_clock_stamp: Callable[[], tuple[date, str]]
    get_session_system_prompt: Callable[[str, ToolRegistry], str]
    make_bg_task_complete_callback: Callable[[str], Callable[[Mapping[str, object]], Awaitable[None]]]
    emit_event: Callable[[str, RuntimeEvent], None]
    collect_telemetry: Callable[..., dict[str, object]]
    on_consolidation_complete: Callable[[ConsolidationResult], Awaitable[None]]
    commit_fact: Callable[[str, int], Awaitable[None]]


# 构造 Pipe B 故障关闭单轮前置工具调用安全钩子：追踪网络工具污染与受隔离外部会话标记，阻断同轮规则/嘱托修改及本地命令操控
def build_before_tool_call(
    memory: MemoryStore,
) -> Callable[[ToolCallContext], BeforeToolCallDecision | None]:
    untrusted_seen = False
    exec_blocked_seen = False

    # 先按已累计的单轮污染状态拦截本地命令操控、save_rule、非只读 manage_watch/manage_feeds 与受保护值班路径写入，放行后再更新标记
    def _before_tool_call(call_ctx: ToolCallContext) -> BeforeToolCallDecision | None:
        nonlocal untrusted_seen, exec_blocked_seen
        if exec_blocked_seen and (
            call_ctx.metadata.risk == "exec"
            or call_ctx.tool_name in {"run_command", "read_task_output", "stop_task"}
        ):
            return BeforeToolCallDecision(
                block=True,
                reason="安全拦截：本轮已访问受隔离外部会话，禁止在同轮执行或操控本地命令。",
            )
        if untrusted_seen:
            if call_ctx.tool_name == "save_rule":
                return BeforeToolCallDecision(
                    block=True,
                    reason="安全拦截：本轮已读取外部网页或搜索结果，禁止自动写入全局行为规则。",
                )
            if call_ctx.tool_name in {"manage_watch", "manage_feeds"}:
                raw_action = str(call_ctx.arguments.get("action") or "").strip().lower()
                if raw_action != "list":
                    return BeforeToolCallDecision(
                        block=True,
                        reason=(
                            f"安全拦截：本轮已读取外部网页或搜索结果，禁止自动通过 `{call_ctx.tool_name}` "
                            "修改嘱托清单或 RSS 订阅源（仅允许只读 list）。"
                        ),
                    )
            watch_write_block = check_protected_watch_write_call(
                call_ctx,
                memory=memory,
                scene_label="已读取外部网页或搜索结果的本轮对话",
            )
            if watch_write_block is not None:
                return watch_write_block
        if call_ctx.metadata.risk == "network":
            untrusted_seen = True
        if call_ctx.metadata.blocks_exec_in_turn:
            exec_blocked_seen = True
        return None

    return _before_tool_call


# 将单条 Agent 流式事件转换为对外事件帧并同步追加 thinking / tool_calls 轨迹
def stream_event_to_frame(
    event: AgentEvent,
    *,
    thinking_parts: list[str],
    traces: list[dict[str, object]],
) -> dict[str, object] | None:
    if isinstance(event, AIThinkingDelta) and event.text:
        thinking_parts.append(event.text)
        return {"type": "thinking_delta", "text": event.text}
    if isinstance(event, AgentToolStart):
        return {
            "type": "tool_start",
            "tool": event.tool,
            "label": event.label,
            "arguments": event.arguments,
            "call_id": event.call_id,
        }
    if isinstance(event, AgentToolUpdate):
        frame: dict[str, object] = {
            "type": "tool_execution_update",
            "tool": event.tool,
            "label": event.label,
            "call_id": event.call_id,
            "chunk": event.chunk,
            "stream": event.stream,
        }
        if event.details is not None:
            frame["details"] = dict(event.details)
        return frame
    if isinstance(event, TextDelta) and event.text:
        return {"type": "text_delta", "text": event.text}
    if isinstance(event, AgentToolStep):
        step_dict: dict[str, object] = {
            "tool": event.tool,
            "label": event.label,
            "arguments": event.arguments,
            "observation": event.observation,
            "call_id": event.call_id,
            "duration_ms": event.duration_ms,
            "is_error": event.is_error,
        }
        if event.details is not None:
            step_dict["details"] = dict(event.details)
        traces.append(step_dict)
        return {"type": "tool_step", **step_dict}
    return None


# 将底层 AgentEvent 映射为类型化 EventBus Pipe A 观测事件并经中心脱敏广播
async def publish_agent_bus_event(
    bus: EventBus,
    event: AgentEvent,
    *,
    chat_id: str,
    correlation_id: str,
) -> None:
    if bus.closed:
        return
    if isinstance(event, AIThinkingDelta) and event.text:
        await bus.publish(
            BusThinkingDelta(chat_id=chat_id, text=event.text, correlation_id=correlation_id)
        )
    elif isinstance(event, AgentToolStart):
        await bus.publish(
            BusToolStart(
                chat_id=chat_id,
                call_id=event.call_id,
                tool=event.tool,
                label=event.label,
                arguments=event.arguments,
                correlation_id=correlation_id,
            )
        )
    elif isinstance(event, AgentToolUpdate):
        await bus.publish(
            BusToolUpdate(
                chat_id=chat_id,
                call_id=event.call_id,
                tool=event.tool,
                chunk=event.chunk,
                label=event.label,
                stream=event.stream,
                correlation_id=correlation_id,
            )
        )
    elif isinstance(event, TextDelta) and event.text:
        await bus.publish(
            StreamDelta(chat_id=chat_id, text=event.text, correlation_id=correlation_id)
        )
    elif isinstance(event, AgentToolStep):
        await bus.publish(
            BusToolStep(
                chat_id=chat_id,
                call_id=event.call_id,
                tool=event.tool,
                label=event.label,
                arguments=event.arguments,
                observation=event.observation,
                duration_ms=event.duration_ms,
                is_error=event.is_error,
                details=dict(event.details) if event.details is not None else None,
                correlation_id=correlation_id,
            )
        )


# 采样本轮逻辑时钟与异步上下文快照，组装模型输入 Context、出站文件收集器、工具上下文与增量便签快照
async def prepare_turn_context(
    deps: TurnRuntimeDeps,
    *,
    chat_id: str,
    clean_text: str,
    turn_tag: str,
) -> PreparedTurnContext:
    turn_day, turn_created_at = deps.turn_clock_stamp()
    deps.context_assembler.maybe_archive_expired(turn_day)
    compaction, active_all = await deps.state.get_context_snapshot(chat_id)
    raw_until = compaction.get("compacted_until_id")
    snapshot_compacted_until = int(raw_until) if isinstance(raw_until, int) else 0
    history, elision_notice = deps.context_assembler.select_history(chat_id, active_all)
    before_msg_id = await deps.state.max_message_id() + 1

    registry = deps.tool_registry
    outbound_collector = OutboundFileCollector()
    turn_ctx: dict[str, object] = {
        "chat_id": chat_id,
        "user_text": clean_text,
        "before_msg_id": before_msg_id,
        "turn_tag": turn_tag,
        "today": turn_day,
        "history_db_path": deps.state.db_path,
        "opaque_chat_prefixes": deps.channels.opaque_chat_prefixes(),
        "outbound_collector": outbound_collector,
        "on_task_complete": deps.make_bg_task_complete_callback(chat_id),
    }
    system_prompt = deps.get_session_system_prompt(chat_id, registry)
    summary_text = str(compaction.get("summary") or "").strip()
    try:
        raw_watch_notes = deps.watch_store.notes_pointer_summary()
    except (OSError, ValueError, WatchStoreError):
        raw_watch_notes = ""
    watch_notes_state = deps.context_assembler.plan_watch_notes_pointer(
        chat_id,
        history,
        raw_watch_notes,
    )
    context = deps.context_assembler.assemble(
        system_prompt=system_prompt,
        summary_text=summary_text,
        history=history,
        user_text=clean_text,
        registry=registry,
        today=turn_day,
        elision_notice=elision_notice,
        watch_notes_pointer=watch_notes_state[1],
        chat_id=chat_id,
    )
    return PreparedTurnContext(
        context=context,
        tool_context=turn_ctx,
        outbound_collector=outbound_collector,
        created_at=turn_created_at,
        snapshot_compacted_until=snapshot_compacted_until,
        watch_notes_state=watch_notes_state,
    )


# 调用可选的调用方事件回调，并对工具流式更新异常做故障隔离
async def _dispatch_turn_callback(
    on_event: TurnEventCallback | None,
    event: AgentEvent,
) -> None:
    if on_event is None:
        return
    if isinstance(event, AgentToolUpdate):
        try:
            cb_res = on_event(event)
            if inspect.isawaitable(cb_res):
                await cb_res
        except Exception:  # noqa: BLE001
            return
        return
    cb_res = on_event(event)
    if inspect.isawaitable(cb_res):
        await cb_res


# 驱动单轮 ReAct 异步流：分发观测/总线/帧事件，累积耗时指标并原地更新 loop_result
async def run_react_turn_loop(
    deps: TurnRuntimeDeps,
    *,
    guarded_llm: GuardedTurnLLM,
    prepared: PreparedTurnContext,
    chat_id: str,
    corr_id: str,
    on_event: TurnEventCallback | None,
    frame_queue: asyncio.Queue[dict[str, object] | _TurnSentinel] | None,
    loop_result: TurnLoopResult,
) -> None:
    react_events = iter_react(
        guarded_llm,
        prepared.context,
        deps.tool_registry,
        convert_to_llm=deps.context_assembler.create_turn_projector(),
        tool_context=prepared.tool_context,
        before_tool_call=build_before_tool_call(deps.memory),
        options=StreamOptions(session_id=chat_id),
    )
    async with contextlib.aclosing(react_events):
        async for event in react_events:
            if isinstance(event, AgentToolStart):
                guarded_llm.observe_tool_call(event.tool, event.arguments)
            deps.emit_event(chat_id, event)
            await _dispatch_turn_callback(on_event, event)
            await publish_agent_bus_event(
                deps.bus,
                event,
                chat_id=chat_id,
                correlation_id=corr_id,
            )
            if isinstance(event, StreamDone):
                if loop_result.ttft_ms is None and event.ttft_ms is not None:
                    parsed_ttft = finite_non_neg_ms(event.ttft_ms)
                    if parsed_ttft is not None:
                        loop_result.ttft_ms = parsed_ttft
                loop_result.llm_ms += finite_non_neg_ms(event.latency_ms) or 0.0
            elif isinstance(event, AgentToolStep):
                loop_result.tool_ms += finite_non_neg_ms(event.duration_ms) or 0.0
            if isinstance(event, StreamError):
                if event.reason == "aborted":
                    loop_result.aborted_reason = event.error_message or "请求已取消"
                    break
                raise RuntimeError(event.error_message)
            if isinstance(event, TurnEnd):
                loop_result.turn_ended = True
                loop_result.reply = event.reply
                loop_result.total_ms = finite_non_neg_ms(event.total_ms) or 0.0
                continue
            frame = stream_event_to_frame(
                event,
                thinking_parts=loop_result.thinking_parts,
                traces=loop_result.traces,
            )
            if frame is not None and frame_queue is not None:
                frame_queue.put_nowait(frame)


# 处理主动中止回合：发布 aborted 类型 TurnError、投递中止帧并返回结构化中止结果
async def handle_aborted_turn(
    bus: EventBus,
    *,
    chat_id: str,
    corr_id: str,
    reason: str,
    frame_queue: asyncio.Queue[dict[str, object] | _TurnSentinel] | None,
) -> TurnExecutionOutcome:
    aborted_payload: dict[str, object] = {
        "type": "aborted",
        "reason": reason,
        "chat_id": chat_id,
    }
    if not bus.closed:
        await bus.publish(
            TurnError(
                chat_id=chat_id,
                error=reason,
                aborted=True,
                error_kind="aborted",
                correlation_id=corr_id,
            )
        )
    if frame_queue is not None:
        frame_queue.put_nowait(aborted_payload)
    return TurnExecutionOutcome(payload=aborted_payload, aborted=True)


# 完成已落库回合的事实标签绑定、异步双后台调度、观测汇总与 done 事件帧拼装
async def finalize_persisted_turn(
    deps: TurnRuntimeDeps,
    *,
    chat_id: str,
    user_msg_id: int,
    assistant_msg_id: int,
    reply: str,
    turn_tag: str,
    fact_used: bool,
    snapshot_compacted_until: int,
    guarded_llm: GuardedTurnLLM,
    thinking_parts: list[str],
    traces: list[dict[str, object]],
    outbound_files: tuple[OutboundFile, ...],
    turn_cache: Mapping[str, object],
) -> dict[str, object]:
    if fact_used:
        await deps.commit_fact(turn_tag, user_msg_id)
    deps.background_consolidator.touch_session(chat_id)
    scheduled = (
        await deps.background_consolidator.maybe_schedule(
            chat_id,
            on_complete=deps.on_consolidation_complete,
        )
        if deps.auto_consolidate
        else False
    )
    if guarded_llm.peak_prompt_tokens is not None:
        deps.compactor.observe_prompt_tokens(
            chat_id,
            guarded_llm.peak_prompt_tokens,
            compacted_until_id=snapshot_compacted_until,
        )
    compact_scheduled = (
        await deps.background_compactor.maybe_schedule(
            chat_id,
            on_complete=lambda res: deps.context_assembler.clear_history_floor(res.chat_id),
        )
        if deps.auto_compact
        else False
    )
    done_payload: dict[str, object] = {
        "type": "done",
        "reply": reply,
        "thinking": "".join(thinking_parts),
        "chat_id": chat_id,
        "message_id": assistant_msg_id,
        "tool_calls": traces,
        "files": [item.to_dict() for item in outbound_files],
        "cache": dict(turn_cache),
        "consolidation_scheduled": scheduled,
        "compaction_scheduled": compact_scheduled,
    }
    if guarded_llm.breach is not None:
        done_payload["budget_exceeded"] = guarded_llm.breach.reason
    telemetry = deps.collect_telemetry(session_key=chat_id)
    if telemetry:
        done_payload["telemetry"] = telemetry
    return done_payload


# 不可半途取消的落库与收尾临界区：消息、轨迹与待定稿标记先同事务写入，再处理可重试的文件写入
async def commit_and_finalize_turn(
    deps: TurnRuntimeDeps,
    *,
    chat_id: str,
    corr_id: str,
    clean_text: str,
    reply: str,
    turn_created_at: str,
    turn_tag: str,
    fact_used: bool,
    snapshot_compacted_until: int,
    guarded_llm: GuardedTurnLLM,
    thinking_parts: list[str],
    traces: list[dict[str, object]],
    outbound_files: tuple[OutboundFile, ...],
    turn_cache: Mapping[str, object],
    turn_trace: Mapping[str, object],
    frame_queue: asyncio.Queue[dict[str, object] | _TurnSentinel] | None,
    persisted_flag: list[bool],
    watch_notes_state: tuple[str, str] = ("", ""),
) -> TurnExecutionOutcome:
    user_msg_id, assistant_msg_id = await deps.state.append_turn(
        chat_id,
        clean_text,
        reply,
        created_at=turn_created_at,
        trace=turn_trace,
        fact_tag=turn_tag if fact_used else None,
    )
    persisted_flag[0] = True
    if watch_notes_state[1]:
        deps.context_assembler.record_turn_watch_notes(
            chat_id,
            user_msg_id,
            raw_summary=watch_notes_state[0],
            injected_pointer=watch_notes_state[1],
        )
    done_payload = await finalize_persisted_turn(
        deps,
        chat_id=chat_id,
        user_msg_id=user_msg_id,
        assistant_msg_id=assistant_msg_id,
        reply=reply,
        turn_tag=turn_tag,
        fact_used=fact_used,
        snapshot_compacted_until=snapshot_compacted_until,
        guarded_llm=guarded_llm,
        thinking_parts=thinking_parts,
        traces=traces,
        outbound_files=outbound_files,
        turn_cache=turn_cache,
    )
    if not deps.bus.closed:
        raw_cache = done_payload.get("cache")
        raw_telemetry = done_payload.get("telemetry")
        await deps.bus.publish(
            TurnFinished(
                chat_id=chat_id,
                reply=reply,
                thinking=str(done_payload.get("thinking") or ""),
                message_id=assistant_msg_id,
                tool_calls=tuple(traces),
                files=outbound_files,
                cache=raw_cache if isinstance(raw_cache, Mapping) else {},
                consolidation_scheduled=bool(done_payload.get("consolidation_scheduled")),
                compaction_scheduled=bool(done_payload.get("compaction_scheduled")),
                budget_exceeded=str(done_payload.get("budget_exceeded") or ""),
                telemetry=raw_telemetry if isinstance(raw_telemetry, Mapping) else {},
                correlation_id=corr_id,
            )
        )
    if frame_queue is not None:
        frame_queue.put_nowait(done_payload)
    return TurnExecutionOutcome(
        payload=done_payload,
        outbound_files=outbound_files,
        aborted=False,
    )


# 清理未落库回合的暂存事实：若已进入提交临界区先核对数据库待定稿表，避免误删已提交事实
async def cleanup_unpersisted_turn_fact(
    deps: TurnRuntimeDeps,
    *,
    turn_tag: str,
    turn_persisted: bool,
    commit_started: bool,
) -> None:
    if turn_persisted or not deps.memory.has_staged_fact(turn_tag):
        return
    # append_turn 的提交后通知也可能被取消，不能仅凭协程未返回就删掉正文。
    # 尚未进入提交时须同步清理，避免流消费者收到 aborted 后取消本任务。
    pending = await deps.state.pending_facts() if commit_started else ()
    for message_id, pending_tag in pending:
        if pending_tag == turn_tag:
            await deps.commit_fact(turn_tag, message_id)
            return
    deps.memory.finalize_turn_fact(turn_tag, message_id=None)


# 单一真相源回合执行管线：串联输入校验、上下文准备、ReAct 消费、中止判断、轨迹构建与 shielded 原子落库
async def execute_turn_pipeline(
    deps: TurnRuntimeDeps,
    *,
    message: InboundMessage,
    active_llm: ModelInvoker,
    sink: TurnSink | None,
) -> TurnExecutionOutcome:
    clean_text = message.text.strip()
    chat_id = message.chat_id
    corr_id = message.correlation_id or uuid.uuid4().hex
    if not clean_text:
        raise ValueError("消息内容不能为空。")
    if isinstance(active_llm, NoopModelClient):
        raise LLMNotConfigured(
            "未配置真实大模型（LLM_MODE!=on）。请运行 `uv run python -m personal_assistant setup` 或配置 API Key。"
        )

    on_event = sink[0] if sink is not None else None
    frame_queue = sink[1] if sink is not None else None
    turn_persisted = [False]
    commit_task: asyncio.Task[TurnExecutionOutcome] | None = None
    loop_result = TurnLoopResult()
    turn_tag = uuid.uuid4().hex[:12]

    try:
        if not deps.bus.closed:
            await deps.bus.publish(
                TurnStarted(
                    chat_id=chat_id,
                    channel_id=message.channel_id,
                    correlation_id=corr_id,
                )
            )
        prepared = await prepare_turn_context(
            deps,
            chat_id=chat_id,
            clean_text=clean_text,
            turn_tag=turn_tag,
        )
        turn_model = resolve_model_label(active_llm)
        start_idx = deps.cache_monitor.snapshot_index()
        guarded_llm = GuardedTurnLLM(
            deps.cache_monitor.wrap(active_llm, session_key=chat_id),
            max_steps=deps.max_turn_steps,
            max_tokens=deps.max_turn_tokens,
            max_seconds=deps.max_turn_seconds,
            max_repeated_tool_calls=deps.max_repeated_tool_calls,
            clock=deps.clock,
        )
        await run_react_turn_loop(
            deps,
            guarded_llm=guarded_llm,
            prepared=prepared,
            chat_id=chat_id,
            corr_id=corr_id,
            on_event=on_event,
            frame_queue=frame_queue,
            loop_result=loop_result,
        )
        if loop_result.aborted_reason is not None:
            return await handle_aborted_turn(
                deps.bus,
                chat_id=chat_id,
                corr_id=corr_id,
                reason=loop_result.aborted_reason,
                frame_queue=frame_queue,
            )
        current_task = asyncio.current_task()
        if current_task is not None and current_task.cancelling() > 0:
            raise asyncio.CancelledError

        outbound_files = prepared.outbound_collector.snapshot()
        turn_cache = deps.cache_monitor.summary(since=start_idx, session_key=chat_id)
        turn_trace = _build_persisted_turn_trace(
            model=turn_model,
            cache_summary=turn_cache,
            traces=loop_result.traces,
            outbound_files=outbound_files,
            total_ms=loop_result.total_ms,
            ttft_ms=loop_result.ttft_ms,
            llm_ms=loop_result.llm_ms,
            tool_ms=loop_result.tool_ms,
            redactor=deps.bus.redactor,
        )
        commit_task = asyncio.create_task(
            commit_and_finalize_turn(
                deps,
                chat_id=chat_id,
                corr_id=corr_id,
                clean_text=clean_text,
                reply=loop_result.reply,
                turn_created_at=prepared.created_at,
                turn_tag=turn_tag,
                fact_used=deps.memory.has_staged_fact(turn_tag),
                snapshot_compacted_until=prepared.snapshot_compacted_until,
                guarded_llm=guarded_llm,
                thinking_parts=loop_result.thinking_parts,
                traces=loop_result.traces,
                outbound_files=outbound_files,
                turn_cache=turn_cache,
                turn_trace=turn_trace,
                frame_queue=frame_queue,
                persisted_flag=turn_persisted,
                watch_notes_state=prepared.watch_notes_state,
            ),
            name=f"commit-turn:{chat_id}",
        )
        while True:
            try:
                return await asyncio.shield(commit_task)
            except asyncio.CancelledError:
                if commit_task.done():
                    return commit_task.result()
    except Exception as exc:
        if not deps.bus.closed:
            safe_err = deps.bus.redactor.redact_text(str(exc))
            await deps.bus.publish(
                TurnError(
                    chat_id=chat_id,
                    error=safe_err,
                    aborted=False,
                    error_kind="runtime",
                    correlation_id=corr_id,
                )
            )
        raise
    finally:
        if not loop_result.turn_ended:
            deps.emit_event(
                chat_id,
                TaskEvent(kind="turn_aborted", duration_ms=0.0, error="turn_interrupted"),
            )
        await cleanup_unpersisted_turn_fact(
            deps,
            turn_tag=turn_tag,
            turn_persisted=turn_persisted[0],
            commit_started=commit_task is not None,
        )


# 内部异步流式驱动器：把单回合派发进 SessionMailbox，按序吐出实时事件帧，早退/取消时精准中止当前 correlation_id
async def run_stream_turn(
    *,
    mailbox_manager: SessionMailboxManager,
    turn_sinks: dict[str, TurnSink],
    clean_text: str,
    chat_id: str,
    on_event: TurnEventCallback | None,
    channel_id: str,
    correlation_id: str,
) -> AsyncGenerator[dict[str, object], None]:
    corr_id = correlation_id or uuid.uuid4().hex
    frame_queue: asyncio.Queue[dict[str, object] | _TurnSentinel] = asyncio.Queue()
    turn_sinks[corr_id] = (on_event, frame_queue)
    msg = InboundMessage(
        chat_id=chat_id,
        channel_id=channel_id,
        text=clean_text,
        correlation_id=corr_id,
    )
    try:
        dispatch_fut = mailbox_manager.dispatch(msg)
    except BaseException:
        turn_sinks.pop(corr_id, None)
        raise

    # 邮箱工作项落定后投递哨兵唤醒消费循环
    def _on_done(_fut: asyncio.Future[None]) -> None:
        frame_queue.put_nowait(_TURN_FINISHED_SENTINEL)

    dispatch_fut.add_done_callback(_on_done)
    completed_normally = False
    try:
        while True:
            item = await frame_queue.get()
            if isinstance(item, _TurnSentinel):
                break
            yield item
        if dispatch_fut.cancelled():
            yield {"type": "aborted", "reason": "请求已取消", "chat_id": chat_id}
            completed_normally = True
            return
        exc = dispatch_fut.exception()
        if isinstance(exc, TurnAbortedError):
            yield {
                "type": "aborted",
                "reason": exc.reason or "请求已取消",
                "chat_id": chat_id,
            }
            completed_normally = True
            return
        if exc is not None:
            raise exc
        completed_normally = True
    finally:
        turn_sinks.pop(corr_id, None)
        if not completed_normally and not dispatch_fut.done():
            mailbox_manager.abort(
                chat_id,
                reason="连接已断开",
                clear_pending=True,
                target_correlation_id=corr_id,
            )
            with contextlib.suppress(BaseException):
                await asyncio.wait_for(asyncio.shield(dispatch_fut), timeout=2.0)
