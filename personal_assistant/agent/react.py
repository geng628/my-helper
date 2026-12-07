"""Layer 2 通用纯异步 ReAct 核心循环（对标 pi-agent-core）：单线程事件循环、asyncio.gather 只读并发、ToolUpdate 实时流与原生取消。"""
from __future__ import annotations

import asyncio
import contextlib
import inspect
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from time import perf_counter
from types import MappingProxyType

from personal_assistant.agent.tools import (
    AfterToolCallHook,
    BeforeToolCallHook,
    PreparedToolCall,
    ToolExecutionResult,
    ToolRegistry,
    ToolUpdateStream,
)
from personal_assistant.ai.protocol import (
    AssistantMessage,
    AssistantMessageEvent,
    Context,
    Message,
    ModelInvoker,
    StreamDone,
    StreamError,
    StreamOptions,
    ToolCall,
    ToolResultMessage,
)

ContextTransformer = Callable[[Context], Context]
DEFAULT_MAX_PARALLEL_TOOLS = 4
MAX_TOOL_UPDATE_CHUNK_CHARS = 4096
MAX_TOOL_UPDATE_QUEUE_SIZE = 256
_VALID_UPDATE_STREAMS = frozenset({"stdout", "stderr", "status"})


# 单步工具开始执行事件：在工具运行前向外部观察者与界面通知工具名、参数、调用标识与展示标签
@dataclass(frozen=True)
class ToolStart:
    tool: str
    arguments: str
    call_id: str = ""
    label: str = ""


# 单步工具实时进度事件（Pipe A fail-open 有界流）：承载命令执行等长耗时工具的增量输出片段
@dataclass(frozen=True)
class ToolUpdate:
    tool: str
    call_id: str
    chunk: str
    label: str = ""
    stream: ToolUpdateStream = "stdout"
    details: Mapping[str, object] | None = None


# 单步工具执行完成事件：携带工具名、参数、观察结果、执行耗时、调用标识、错误状态、展示标签与附加细节
@dataclass(frozen=True)
class ToolStep:
    tool: str
    arguments: str
    observation: str
    duration_ms: float = 0.0
    call_id: str = ""
    is_error: bool = False
    label: str = ""
    details: Mapping[str, object] | None = None


# 回合结束事件：标识一次 ReAct 推理全部完成并返回最终回复、总耗时与完整中立消息轨迹
@dataclass(frozen=True)
class TurnEnd:
    reply: str
    total_ms: float = 0.0
    messages: tuple[Message, ...] = ()


AgentEvent = AssistantMessageEvent | ToolStart | ToolUpdate | ToolStep | TurnEnd


# 工具批次执行结束哨兵，用于唤醒正在排空 ToolUpdate 队列的外层异步生成器
class _BatchDoneSentinel:
    pass


_BATCH_DONE = _BatchDoneSentinel()


# 校验单批最大并发工具数为正整数（拒绝布尔值与非正整数）
def _validate_max_parallel_tools(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("max_parallel_tools 必须是正整数。")
    return value


# 确定性异步关闭流式事件迭代器（同时兼容标准 AsyncGenerator 与未定义 aclose 的自定义 AsyncIterator）
@contextlib.asynccontextmanager
async def _maybe_aclosing(stream: object) -> AsyncIterator[None]:
    try:
        yield
    finally:
        aclose_fn = getattr(stream, "aclose", None)
        if callable(aclose_fn):
            res = aclose_fn()
            if inspect.isawaitable(res):
                await res


# 将同轮工具调用按并发安全性切分为有序批次：连续 parallel=True 合并为并发批，其余作为单条串行路障
def _split_tool_batches(
    tool_calls: tuple[ToolCall, ...],
    tools: ToolRegistry,
) -> list[tuple[bool, tuple[ToolCall, ...]]]:
    batches: list[tuple[bool, tuple[ToolCall, ...]]] = []
    parallel_buf: list[ToolCall] = []
    for call in tool_calls:
        if tools.is_parallel(call.name):
            parallel_buf.append(call)
        else:
            if parallel_buf:
                batches.append((True, tuple(parallel_buf)))
                parallel_buf.clear()
            batches.append((False, (call,)))
    if parallel_buf:
        batches.append((True, tuple(parallel_buf)))
    return batches


# 为单次工具调用构建只读执行上下文与可自动解绑的 Pipe A fail-open 进度回调（不篡改调用方字典）
def _build_call_context(
    prepared: PreparedToolCall,
    tool_context: Mapping[str, object] | None,
    update_queue: asyncio.Queue[ToolUpdate | _BatchDoneSentinel],
    *,
    is_parallel: bool,
) -> tuple[Mapping[str, object] | None, Callable[[], None]]:
    accepted = prepared.tool.accepted_context_keys
    accepts_update = accepted is None or "on_update" in accepted
    if not accepts_update:
        if is_parallel:
            readonly_ctx = MappingProxyType(dict(tool_context)) if tool_context is not None else None
            return readonly_ctx, _noop_detach
        return tool_context, _noop_detach

    active = [True]
    upstream_cb = tool_context.get("on_update") if tool_context is not None else None

    # 接收工具推送的实时进度片段：按上限裁剪、丢旧保新入队，任何普通异常均按 Pipe A fail-open 隔离吞掉
    def _emit(
        chunk: object,
        *,
        stream: str = "stdout",
        details: Mapping[str, object] | None = None,
    ) -> None:
        if not active[0]:
            return
        try:
            text = chunk if isinstance(chunk, str) else str(chunk)
            if not text:
                return
            if len(text) > MAX_TOOL_UPDATE_CHUNK_CHARS:
                text = text[:MAX_TOOL_UPDATE_CHUNK_CHARS]
            norm_stream: ToolUpdateStream = (
                "stderr"
                if stream == "stderr"
                else ("status" if stream == "status" else "stdout")
            )
            safe_details: Mapping[str, object] | None = (
                MappingProxyType(dict(details)) if isinstance(details, Mapping) else None
            )
            if callable(upstream_cb):
                try:
                    upstream_cb(text, stream=norm_stream, details=safe_details)
                except Exception:
                    pass
            event = ToolUpdate(
                tool=prepared.tool.name,
                call_id=prepared.call_id,
                chunk=text,
                label=prepared.tool.display_label,
                stream=norm_stream,
                details=safe_details,
            )
            # 队列留出最后 1 个保留槽位给 _BATCH_DONE，超限丢弃最旧 ToolUpdate，绝不阻塞主推理
            while update_queue.qsize() >= MAX_TOOL_UPDATE_QUEUE_SIZE:
                try:
                    update_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
            update_queue.put_nowait(event)
        except Exception:
            return

    # 在工具完成或转入后台时自动解绑回调，阻止滞后片段泄漏到已结束批次
    def _detach() -> None:
        active[0] = False

    merged: dict[str, object] = dict(tool_context) if tool_context is not None else {}
    merged["on_update"] = _emit
    return MappingProxyType(merged), _detach


# 空解绑占位函数（用于不声明 on_update 的普通工具，避免每轮构造多余闭包）
def _noop_detach() -> None:
    return None


# 异步执行单条已通过预检的工具调用并测量其独立执行耗时（毫秒）
async def _execute_single_tool(
    tools: ToolRegistry,
    prepared: PreparedToolCall,
    context: Mapping[str, object] | None,
) -> tuple[ToolExecutionResult, float]:
    t_tool = perf_counter()
    result = await tools.execute_prepared(prepared, context=context)
    duration_ms = round((perf_counter() - t_tool) * 1000, 3)
    return result, duration_ms


# 异步执行单个工具批次内的全部可运行调用：并发批由 Semaphore + asyncio.gather 保序推进，结束时自动解绑全部 on_update
async def _execute_tool_batch(
    tools: ToolRegistry,
    runnable_items: Sequence[PreparedToolCall],
    *,
    is_parallel: bool,
    tool_context: Mapping[str, object] | None,
    max_parallel_tools: int,
    update_queue: asyncio.Queue[ToolUpdate | _BatchDoneSentinel],
) -> list[tuple[ToolExecutionResult, float]]:
    if not runnable_items:
        return []

    # 包装单条工具运行并在 finally 中确定性解绑其 on_update 回调
    async def _run_one(prepared: PreparedToolCall) -> tuple[ToolExecutionResult, float]:
        call_ctx, detach = _build_call_context(
            prepared,
            tool_context,
            update_queue,
            is_parallel=is_parallel,
        )
        try:
            return await _execute_single_tool(tools, prepared, call_ctx)
        finally:
            detach()

    if not is_parallel or len(runnable_items) <= 1 or max_parallel_tools <= 1:
        serial_results: list[tuple[ToolExecutionResult, float]] = []
        for prepared in runnable_items:
            serial_results.append(await _run_one(prepared))
        return serial_results

    sem = asyncio.Semaphore(max_parallel_tools)

    # 在并发度信号量约束下执行单条并发只读工具（取消时排队任务不会启动）
    async def _run_bounded(prepared: PreparedToolCall) -> tuple[ToolExecutionResult, float]:
        async with sem:
            return await _run_one(prepared)

    tasks: list[asyncio.Task[tuple[ToolExecutionResult, float]]] = [
        asyncio.create_task(_run_bounded(item)) for item in runnable_items
    ]
    pending: set[asyncio.Task[tuple[ToolExecutionResult, float]]] = set(tasks)
    try:
        while pending:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for finished in done:
                if finished.cancelled():
                    raise asyncio.CancelledError
                exc = finished.exception()
                if exc is not None:
                    raise exc
        return [task.result() for task in tasks]
    except BaseException:
        # 结构化取消：asyncio.wait 自身不取消子任务，此处对全部未完成任务精确发出唯一一次 cancel 并等完异步 finally 清理
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


# 内部纯异步流式 ReAct 循环生成器：在完成入参校验后执行多轮 Reason -> 三阶段 Act & Observe，支持实时 ToolUpdate 与原生取消
async def _iter_react_loop(
    llm: ModelInvoker,
    context: Context,
    tools: ToolRegistry,
    *,
    convert_to_llm: ContextTransformer | None,
    tool_context: Mapping[str, object] | None,
    options: StreamOptions | None,
    max_parallel_tools: int,
    before_tool_call: BeforeToolCallHook | None = None,
    after_tool_call: AfterToolCallHook | None = None,
) -> AsyncGenerator[AgentEvent, None]:
    t_turn = perf_counter()
    history: list[Message] = list(context.messages)
    active_tools = tuple(context.tools) if context.tools else tools.schemas()

    while True:
        # 1. Reason：组装当轮不可变中立 Context，按需经 convert_to_llm 变换后异步流式调用模型
        round_ctx = Context(
            system_prompt=context.system_prompt,
            messages=tuple(history),
            tools=active_tools,
        )
        llm_ctx = convert_to_llm(round_ctx) if convert_to_llm is not None else round_ctx

        done: StreamDone | None = None
        err: StreamError | None = None
        event_iter = llm.stream(llm_ctx, options) if options is not None else llm.stream(llm_ctx)
        async with _maybe_aclosing(event_iter):
            async for event in event_iter:
                if isinstance(event, StreamError):
                    yield event
                    err = event
                    break
                yield event
                if isinstance(event, StreamDone):
                    done = event
                    break
        if err is not None:
            return
        if done is None:
            empty_msg = AssistantMessage()
            history.append(empty_msg)
            yield TurnEnd(
                reply="",
                total_ms=round((perf_counter() - t_turn) * 1000, 3),
                messages=tuple(history),
            )
            return

        assistant_msg = done.message
        tool_calls = assistant_msg.tool_calls
        if done.reason != "toolUse" or not tool_calls:
            history.append(assistant_msg)
            yield TurnEnd(
                reply=assistant_msg.text.strip(),
                total_ms=round((perf_counter() - t_turn) * 1000, 3),
                messages=tuple(history),
            )
            return

        # 2. Act & Observe：三阶段分批执行（顺序预检发 ToolStart -> 并发/串行执行并流式吐 ToolUpdate -> 按原序收尾发 ToolStep）
        history.append(assistant_msg)
        for is_parallel, batch in _split_tool_batches(tool_calls, tools):
            # 阶段 1（Pipe B fail-closed 顺序预检）：解析标签、发送 ToolStart、执行 prepare_call（含预处理/校验/前置钩子）
            prepared_entries: list[tuple[ToolCall, str, PreparedToolCall | ToolExecutionResult]] = []
            runnable_items: list[PreparedToolCall] = []
            for call in batch:
                label = tools.display_label(call.name)
                yield ToolStart(tool=call.name, arguments=call.arguments, call_id=call.id, label=label)
                prepared = await tools.prepare_call(
                    call.name,
                    call.arguments,
                    call_id=call.id,
                    context=tool_context,
                    before_tool_call=before_tool_call,
                )
                prepared_entries.append((call, label, prepared))
                if isinstance(prepared, PreparedToolCall):
                    runnable_items.append(prepared)

            # 阶段 2（纯异步执行 + 实时 ToolUpdate 推送）：遇 CancelledError / aclose 时先取消 batch_task 再有界等待清理并原样重抛
            exec_results: list[tuple[ToolExecutionResult, float]]
            if not runnable_items:
                exec_results = []
            else:
                update_queue: asyncio.Queue[ToolUpdate | _BatchDoneSentinel] = asyncio.Queue(
                    maxsize=MAX_TOOL_UPDATE_QUEUE_SIZE + 1
                )
                batch_task = asyncio.create_task(
                    _execute_tool_batch(
                        tools,
                        runnable_items,
                        is_parallel=is_parallel,
                        tool_context=tool_context,
                        max_parallel_tools=max_parallel_tools,
                        update_queue=update_queue,
                    )
                )

                # 批次任务结束后投递哨兵唤醒消费循环（预留 1 槽位保证永不抛 QueueFull）
                def _signal_done(_task: asyncio.Task[list[tuple[ToolExecutionResult, float]]]) -> None:
                    while update_queue.full():
                        try:
                            update_queue.get_nowait()
                        except asyncio.QueueEmpty:
                            break
                    update_queue.put_nowait(_BATCH_DONE)

                batch_task.add_done_callback(_signal_done)
                try:
                    while True:
                        queued = await update_queue.get()
                        if isinstance(queued, _BatchDoneSentinel):
                            break
                        yield queued
                    exec_results = await batch_task
                except BaseException:
                    if not batch_task.done():
                        batch_task.cancel()
                    try:
                        await asyncio.wait_for(asyncio.shield(batch_task), timeout=1.0)
                    except BaseException:
                        if not batch_task.done():
                            batch_task.cancel()
                    if batch_task.done() and not batch_task.cancelled():
                        batch_task.exception()
                    raise

            # 阶段 3（Pipe B fail-closed 按模型原序收尾）：合并阶段 1 失败项与阶段 2 执行输出，依次触发 after_tool_call、发 ToolStep 与入轨迹
            exec_iter = iter(exec_results)
            want_terminate = False
            for call, label, prepared in prepared_entries:
                if isinstance(prepared, PreparedToolCall):
                    raw_result, duration_ms = next(exec_iter)
                    final_result, item_terminate = await tools.finalize_call(
                        prepared.context,
                        raw_result,
                        after_tool_call=after_tool_call,
                    )
                    want_terminate = want_terminate or item_terminate
                else:
                    final_result = prepared
                    duration_ms = 0.0
                yield ToolStep(
                    tool=call.name,
                    arguments=call.arguments,
                    observation=final_result.content,
                    duration_ms=duration_ms,
                    call_id=call.id,
                    is_error=final_result.is_error,
                    label=label,
                    details=final_result.details,
                )
                history.append(
                    ToolResultMessage(
                        tool_call_id=call.id,
                        tool_name=call.name,
                        content=final_result.content,
                        is_error=final_result.is_error,
                    )
                )
            if want_terminate:
                yield TurnEnd(
                    reply=assistant_msg.text.strip(),
                    total_ms=round((perf_counter() - t_turn) * 1000, 3),
                    messages=tuple(history),
                )
                return


# 执行纯异步流式通用 ReAct 主循环：入参即时校验，纯中立 Context 驱动，支持并发只读批、实时 ToolUpdate 与原生任务取消
def iter_react(
    llm: ModelInvoker,
    context: Context,
    tools: ToolRegistry,
    *,
    convert_to_llm: ContextTransformer | None = None,
    tool_context: Mapping[str, object] | None = None,
    options: StreamOptions | None = None,
    max_parallel_tools: int = DEFAULT_MAX_PARALLEL_TOOLS,
    before_tool_call: BeforeToolCallHook | None = None,
    after_tool_call: AfterToolCallHook | None = None,
) -> AsyncGenerator[AgentEvent, None]:
    parallel_limit = _validate_max_parallel_tools(max_parallel_tools)
    return _iter_react_loop(
        llm,
        context,
        tools,
        convert_to_llm=convert_to_llm,
        tool_context=tool_context,
        options=options,
        max_parallel_tools=parallel_limit,
        before_tool_call=before_tool_call,
        after_tool_call=after_tool_call,
    )


# 异步执行通用 ReAct 主循环：支持同步或异步 on_event 订阅，ToolUpdate 投递按 Pipe A fail-open 隔离，遇 StreamError 抛 RuntimeError
async def run_react(
    llm: ModelInvoker,
    context: Context,
    tools: ToolRegistry,
    *,
    on_event: Callable[[AgentEvent], None | Awaitable[None]] | None = None,
    convert_to_llm: ContextTransformer | None = None,
    tool_context: Mapping[str, object] | None = None,
    options: StreamOptions | None = None,
    max_parallel_tools: int = DEFAULT_MAX_PARALLEL_TOOLS,
    before_tool_call: BeforeToolCallHook | None = None,
    after_tool_call: AfterToolCallHook | None = None,
) -> str:
    reply = ""
    event_iter = iter_react(
        llm,
        context,
        tools,
        convert_to_llm=convert_to_llm,
        tool_context=tool_context,
        options=options,
        max_parallel_tools=max_parallel_tools,
        before_tool_call=before_tool_call,
        after_tool_call=after_tool_call,
    )
    async with contextlib.aclosing(event_iter):
        async for event in event_iter:
            if on_event is not None:
                if isinstance(event, ToolUpdate):
                    try:
                        cb_res = on_event(event)
                        if inspect.isawaitable(cb_res):
                            await cb_res
                    except Exception:
                        pass
                else:
                    cb_res = on_event(event)
                    if inspect.isawaitable(cb_res):
                        await cb_res
            if isinstance(event, StreamError):
                raise RuntimeError(event.error_message)
            if isinstance(event, TurnEnd):
                reply = event.reply
    return reply
