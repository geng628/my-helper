"""Layer 2 通用 ReAct 核心循环（对标 pi-agent-core）：中立 Context 驱动、只读并发、写路障与协同取消。"""
from __future__ import annotations

import contextlib
import queue
import threading
from collections import ChainMap
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter
from types import MappingProxyType

from personal_assistant.agent.tools import (
    AfterToolCallHook,
    BeforeToolCallHook,
    PreparedToolCall,
    ToolExecutionResult,
    ToolRegistry,
)
from personal_assistant.ai.protocol import (
    AbortSignal,
    AssistantMessage,
    AssistantMessageEvent,
    Context,
    Message,
    ModelInvoker,
    StreamAbortedError,
    StreamDone,
    StreamError,
    StreamOptions,
    ToolCall,
    ToolResultMessage,
)

ContextTransformer = Callable[[Context], Context]
ToolUpdateCallback = Callable[..., None]
DEFAULT_MAX_PARALLEL_TOOLS = 4
TOOL_UPDATE_CONTEXT_KEY = "on_tool_update"
_DEFAULT_TOOL_UPDATE_QUEUE_SIZE = 64
_MAX_TOOL_UPDATE_CHUNK_CHARS = 2048


# 单步工具开始执行事件：在工具运行前向外部观察者与界面通知工具名、参数、调用标识与展示标签
@dataclass(frozen=True)
class ToolStart:
    tool: str
    arguments: str
    call_id: str = ""
    label: str = ""


# 单步长耗时工具增量进度事件：用于 fail-open 透传运行中工具的有界输出片段与已耗时，绝不干扰工具终态裁决
@dataclass(frozen=True)
class ToolUpdate:
    tool: str
    call_id: str = ""
    label: str = ""
    chunk: str = ""
    stream: str = "stdout"
    elapsed_ms: float = 0.0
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


# 校验单批最大并发工具数为正整数（拒绝布尔值与非正整数）
def _validate_max_parallel_tools(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("max_parallel_tools 必须是正整数。")
    return value


# 构造规范的协同取消终结事件 StreamError(reason="aborted")
def _make_aborted_event(abort_signal: AbortSignal | None, started_at: float) -> StreamError:
    reason = (abort_signal.reason if abort_signal is not None and abort_signal.reason else "") or "请求已取消"
    return StreamError(
        reason="aborted",
        message=AssistantMessage(stop_reason="aborted", error_message=reason),
        error_message=reason,
        latency_ms=round((perf_counter() - started_at) * 1000, 3),
    )


# 将单一真相源 abort_signal 以零拷贝 ChainMap 视图注入工具执行上下文，绝不原地修改调用方字典
def _with_abort_context(
    tool_context: Mapping[str, object] | None,
    abort_signal: AbortSignal | None,
) -> Mapping[str, object] | None:
    if abort_signal is None:
        return tool_context
    if tool_context is None:
        return MappingProxyType({"abort_signal": abort_signal})
    return ChainMap({"abort_signal": abort_signal}, tool_context)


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


# 执行单条已通过预检的工具调用并测量其独立执行耗时（毫秒）
def _execute_single_tool(
    tools: ToolRegistry,
    prepared: PreparedToolCall,
    context: Mapping[str, object] | None,
) -> tuple[ToolExecutionResult, float]:
    t_tool = perf_counter()
    result = tools.execute_prepared(prepared, context=context)
    duration_ms = round((perf_counter() - t_tool) * 1000, 3)
    return result, duration_ms


# 执行单个工具批次内的全部可运行调用：支持协同取消与排队任务跳过，并发批经有界线程池执行并按原序返回结果（取消时返回 None）
def _execute_tool_batch(
    tools: ToolRegistry,
    runnable_items: Sequence[PreparedToolCall],
    *,
    is_parallel: bool,
    tool_context: Mapping[str, object] | None,
    max_parallel_tools: int,
    abort_signal: AbortSignal | None = None,
) -> list[tuple[ToolExecutionResult, float]] | None:
    if abort_signal is not None and abort_signal.aborted:
        return None
    if not runnable_items:
        return []
    if not is_parallel or len(runnable_items) <= 1 or max_parallel_tools <= 1:
        serial_results: list[tuple[ToolExecutionResult, float]] = []
        for prepared in runnable_items:
            if abort_signal is not None and abort_signal.aborted:
                return None
            serial_results.append(_execute_single_tool(tools, prepared, tool_context))
        if abort_signal is not None and abort_signal.aborted:
            return None
        return serial_results

    # 并发工作线程仅接收只读快照，隔离主线程可变上下文防止竞态与误改写
    readonly_ctx: Mapping[str, object] | None = (
        MappingProxyType(dict(tool_context)) if tool_context is not None else None
    )
    workers = min(len(runnable_items), max_parallel_tools)
    pool = ThreadPoolExecutor(max_workers=workers)
    futures: list[Future[tuple[ToolExecutionResult, float]]] = []
    unsub: Callable[[], None] | None = None

    # 工作线程入口：在真正调用工具前再次核查取消信号，避免排队任务在取消瞬间抢跑
    def _run_item(prepared: PreparedToolCall) -> tuple[ToolExecutionResult, float]:
        if abort_signal is not None and abort_signal.aborted:
            return ToolExecutionResult(content="错误：工具调用已取消。", is_error=True), 0.0
        return _execute_single_tool(tools, prepared, readonly_ctx)

    # 取消所有尚未启动的排队 Future
    def _cancel_queued() -> None:
        for fut in futures:
            fut.cancel()

    aborted = False
    try:
        futures = [pool.submit(_run_item, prepared) for prepared in runnable_items]
        if abort_signal is not None:
            unsub = abort_signal.subscribe(_cancel_queued)
        results: list[tuple[ToolExecutionResult, float]] = []
        for fut in futures:
            try:
                results.append(fut.result())
            except CancelledError:
                aborted = True
                break
        if abort_signal is not None and abort_signal.aborted:
            aborted = True
    except BaseException:
        if unsub is not None:
            unsub()
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    finally:
        if unsub is not None:
            unsub()
    pool.shutdown(wait=True, cancel_futures=aborted)
    return None if aborted else results


# 判断已预检的工具是否显式声明接受 on_tool_update 增量进度回调（普通工具走零线程开销快速路径）
def _supports_tool_update(prepared: PreparedToolCall) -> bool:
    accepted = prepared.tool.accepted_context_keys
    return accepted is not None and TOOL_UPDATE_CONTEXT_KEY in accepted


# 非阻塞写入有界增量更新队列：满队时丢最旧进度保最新，关闭哨兵 None 强制唤醒主生成器
def _push_tool_update_nonblocking(
    target: queue.Queue[ToolUpdate | None],
    item: ToolUpdate | None,
) -> None:
    if item is None:
        for _ in range(4):
            try:
                target.put_nowait(None)
                return
            except queue.Full:
                with contextlib.suppress(queue.Empty):
                    target.get_nowait()
        return
    try:
        target.put_nowait(item)
    except queue.Full:
        try:
            dropped = target.get_nowait()
        except queue.Empty:
            dropped = None
        else:
            if dropped is None:
                with contextlib.suppress(queue.Full):
                    target.put_nowait(None)
                return
        with contextlib.suppress(queue.Full):
            target.put_nowait(item)


# 为单条支持进度流的工具构造 fail-open、有界且可立即解绑的 on_tool_update 回调
def _make_tool_update_callback(
    prepared: PreparedToolCall,
    *,
    started_at: float,
    detached: threading.Event,
    abort_signal: AbortSignal | None,
    update_queue: queue.Queue[ToolUpdate | None],
) -> ToolUpdateCallback:
    # 接收工具增量片段并封装为有界 ToolUpdate 入队，吞掉一切观测异常防止破坏工具执行
    def _emit_update(
        chunk: str,
        *,
        stream: str = "stdout",
        details: Mapping[str, object] | None = None,
    ) -> None:
        try:
            if detached.is_set() or (abort_signal is not None and abort_signal.aborted):
                return
            text = str(chunk) if chunk is not None else ""
            if not text:
                return
            if len(text) > _MAX_TOOL_UPDATE_CHUNK_CHARS:
                text = text[-_MAX_TOOL_UPDATE_CHUNK_CHARS:]
            elapsed_ms = round(max(0.0, (perf_counter() - started_at) * 1000.0), 1)
            event = ToolUpdate(
                tool=prepared.tool.name,
                call_id=prepared.call_id,
                label=prepared.tool.display_label,
                chunk=text,
                stream=str(stream or "stdout"),
                elapsed_ms=elapsed_ms,
                details=dict(details) if isinstance(details, Mapping) else None,
            )
            _push_tool_update_nonblocking(update_queue, event)
        except Exception:  # noqa: BLE001
            return

    return _emit_update


# 执行单个工具批次并流式透出 ToolUpdate：非流式批次零开销直通 _execute_tool_batch，流式批次边跑边吐增量进度并按原序返回终态
def _iter_execute_tool_batch(
    tools: ToolRegistry,
    runnable_items: Sequence[PreparedToolCall],
    *,
    is_parallel: bool,
    tool_context: Mapping[str, object] | None,
    max_parallel_tools: int,
    abort_signal: AbortSignal | None = None,
) -> Generator[ToolUpdate, None, list[tuple[ToolExecutionResult, float]] | None]:
    if abort_signal is not None and abort_signal.aborted:
        return None
    if not runnable_items:
        return []
    if not any(_supports_tool_update(item) for item in runnable_items):
        return _execute_tool_batch(
            tools,
            runnable_items,
            is_parallel=is_parallel,
            tool_context=tool_context,
            max_parallel_tools=max_parallel_tools,
            abort_signal=abort_signal,
        )

    readonly_ctx: Mapping[str, object] | None = (
        MappingProxyType(dict(tool_context)) if tool_context is not None else None
    )
    update_queue: queue.Queue[ToolUpdate | None] = queue.Queue(maxsize=_DEFAULT_TOOL_UPDATE_QUEUE_SIZE)
    done_event = threading.Event()
    detach_flags = [threading.Event() for _ in runnable_items]
    results_slots: list[tuple[ToolExecutionResult, float] | None] = [None] * len(runnable_items)
    use_parallel = is_parallel and len(runnable_items) > 1 and max_parallel_tools > 1
    workers = min(len(runnable_items), max_parallel_tools) if use_parallel else 1
    pool = ThreadPoolExecutor(max_workers=workers)
    futures: list[Future[None]] = []
    unsub: Callable[[], None] | None = None

    # 执行单条工具并按需注入可解绑的 fail-open on_tool_update 回调，结束后立刻解绑防止残留推送
    def _run_indexed(idx: int, prepared: PreparedToolCall) -> None:
        if abort_signal is not None and abort_signal.aborted:
            return
        started_at = perf_counter()
        if _supports_tool_update(prepared):
            cb = _make_tool_update_callback(
                prepared,
                started_at=started_at,
                detached=detach_flags[idx],
                abort_signal=abort_signal,
                update_queue=update_queue,
            )
            item_ctx: Mapping[str, object] = (
                ChainMap({TOOL_UPDATE_CONTEXT_KEY: cb}, readonly_ctx)
                if readonly_ctx is not None
                else MappingProxyType({TOOL_UPDATE_CONTEXT_KEY: cb})
            )
        else:
            item_ctx = readonly_ctx if readonly_ctx is not None else MappingProxyType({})
        try:
            results_slots[idx] = _execute_single_tool(tools, prepared, item_ctx)
        finally:
            detach_flags[idx].set()

    # 串行批次在单个工作线程按模型发射原序依次执行并最终唤醒主生成器
    def _run_serial_all() -> None:
        try:
            for idx, prepared in enumerate(runnable_items):
                if abort_signal is not None and abort_signal.aborted:
                    return
                _run_indexed(idx, prepared)
        finally:
            done_event.set()
            _push_tool_update_nonblocking(update_queue, None)

    # 并发批次所有 Future 结束时立即置位完成事件并唤醒主生成器
    remaining_lock = threading.Lock()
    remaining_count = len(runnable_items)

    # 并发子任务收尾回调：计数归零即唤醒主生成器
    def _on_parallel_done(_fut: Future[None]) -> None:
        nonlocal remaining_count
        with remaining_lock:
            remaining_count -= 1
            all_done = remaining_count <= 0
        if all_done:
            done_event.set()
            _push_tool_update_nonblocking(update_queue, None)

    # 收到协同取消信号时立即解绑全部回调、取消排队任务并唤醒队列等待
    def _on_abort() -> None:
        for flag in detach_flags:
            flag.set()
        for fut in futures:
            fut.cancel()
        _push_tool_update_nonblocking(update_queue, None)

    aborted = False
    try:
        if use_parallel:
            for idx, prepared in enumerate(runnable_items):
                fut = pool.submit(_run_indexed, idx, prepared)
                fut.add_done_callback(_on_parallel_done)
                futures.append(fut)
        else:
            futures.append(pool.submit(_run_serial_all))

        if abort_signal is not None:
            unsub = abort_signal.subscribe(_on_abort)

        while not done_event.is_set():
            if abort_signal is not None and abort_signal.aborted:
                aborted = True
                break
            try:
                item = update_queue.get(timeout=0.05)
            except queue.Empty:
                continue
            if item is not None:
                yield item

        if abort_signal is not None and abort_signal.aborted:
            aborted = True
        for fut in futures:
            try:
                fut.result()
            except CancelledError:
                aborted = True
    finally:
        for flag in detach_flags:
            flag.set()
        if unsub is not None:
            unsub()
        pool.shutdown(wait=True, cancel_futures=True)

    if aborted or (abort_signal is not None and abort_signal.aborted):
        return None

    # 排空工具结束前已入队的最后几段增量更新，确保所有 ToolUpdate 严格先于 ToolStep 到达
    while True:
        try:
            tail_item = update_queue.get_nowait()
        except queue.Empty:
            break
        if tail_item is not None:
            yield tail_item

    final_results: list[tuple[ToolExecutionResult, float]] = []
    for slot in results_slots:
        if slot is None:
            return None
        final_results.append(slot)
    return final_results


# 透传单轮模型流式事件，确定性关闭底层流并响应协同取消，返回 (StreamDone, StreamError) 终止态
def _stream_llm_round(
    llm: ModelInvoker,
    context: Context,
    options: StreamOptions | None = None,
) -> Generator[AgentEvent, None, tuple[StreamDone | None, StreamError | None]]:
    t_round = perf_counter()
    abort_signal = options.abort_signal if options is not None else None
    if abort_signal is not None and abort_signal.aborted:
        aborted_err = _make_aborted_event(abort_signal, t_round)
        yield aborted_err
        return None, aborted_err

    done: StreamDone | None = None
    err: StreamError | None = None
    event_iter = llm.stream(context, options) if options is not None else llm.stream(context)
    try:
        for event in event_iter:
            if isinstance(event, StreamError):
                yield event
                err = event
                break
            if abort_signal is not None and abort_signal.aborted:
                err = _make_aborted_event(abort_signal, t_round)
                yield err
                break
            yield event
            if isinstance(event, StreamDone):
                done = event
                break
    finally:
        close_fn = getattr(event_iter, "close", None)
        if callable(close_fn):
            close_fn()
    if err is None and abort_signal is not None and abort_signal.aborted:
        err = _make_aborted_event(abort_signal, t_round)
        yield err
        return None, err
    return done, err


# 内部流式 ReAct 循环生成器：在完成入参校验后执行多轮 Reason -> 三阶段 Act & Observe，支持并发批与全节点协同取消
def _iter_react_loop(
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
) -> Iterator[AgentEvent]:
    t_turn = perf_counter()
    abort_signal = options.abort_signal if options is not None else None
    effective_tool_ctx = _with_abort_context(tool_context, abort_signal)
    history: list[Message] = list(context.messages)
    active_tools = tuple(context.tools) if context.tools else tools.schemas()

    while True:
        if abort_signal is not None and abort_signal.aborted:
            yield _make_aborted_event(abort_signal, t_turn)
            return

        # 1. Reason：组装当轮不可变中立 Context，按需经 convert_to_llm 变换后流式调用模型
        round_ctx = Context(
            system_prompt=context.system_prompt,
            messages=tuple(history),
            tools=active_tools,
        )
        llm_ctx = convert_to_llm(round_ctx) if convert_to_llm is not None else round_ctx
        done, err = yield from _stream_llm_round(llm, llm_ctx, options)
        if err is not None:
            return
        if abort_signal is not None and abort_signal.aborted:
            yield _make_aborted_event(abort_signal, t_turn)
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

        # 2. Act & Observe：三阶段分批执行（主线程预检发 ToolStart -> 仅可运行项纯执行 -> 主线程按原序收尾发 ToolStep）
        history.append(assistant_msg)
        for is_parallel, batch in _split_tool_batches(tool_calls, tools):
            if abort_signal is not None and abort_signal.aborted:
                yield _make_aborted_event(abort_signal, t_turn)
                return

            # 阶段 1（主线程顺序）：解析标签、发送 ToolStart、执行 prepare_call（含预处理/校验/前置钩子）
            prepared_entries: list[tuple[ToolCall, str, PreparedToolCall | ToolExecutionResult]] = []
            runnable_items: list[PreparedToolCall] = []
            for call in batch:
                if abort_signal is not None and abort_signal.aborted:
                    yield _make_aborted_event(abort_signal, t_turn)
                    return
                label = tools.display_label(call.name)
                yield ToolStart(tool=call.name, arguments=call.arguments, call_id=call.id, label=label)
                prepared = tools.prepare_call(
                    call.name,
                    call.arguments,
                    call_id=call.id,
                    context=effective_tool_ctx,
                    before_tool_call=before_tool_call,
                )
                prepared_entries.append((call, label, prepared))
                if isinstance(prepared, PreparedToolCall):
                    runnable_items.append(prepared)

            # 阶段 2（纯执行）：仅将阶段 1 通过的 PreparedToolCall 派发给串行或并发工作线程，流式透出 ToolUpdate
            exec_results = yield from _iter_execute_tool_batch(
                tools,
                runnable_items,
                is_parallel=is_parallel,
                tool_context=effective_tool_ctx,
                max_parallel_tools=max_parallel_tools,
                abort_signal=abort_signal,
            )
            if exec_results is None or (abort_signal is not None and abort_signal.aborted):
                yield _make_aborted_event(abort_signal, t_turn)
                return

            # 阶段 3（主线程按原序收尾）：合并阶段 1 失败项与阶段 2 执行输出，依次触发 after_tool_call、发 ToolStep 与入轨迹
            exec_iter = iter(exec_results)
            want_terminate = False
            for call, label, prepared in prepared_entries:
                if isinstance(prepared, PreparedToolCall):
                    raw_result, duration_ms = next(exec_iter)
                    final_result, item_terminate = tools.finalize_call(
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


# 执行流式通用 ReAct 主循环：入参即时校验，纯中立 Context 驱动，支持并发只读批、前后置钩子与协同取消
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
) -> Iterator[AgentEvent]:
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


# 执行通用 ReAct 主循环：支持订阅强类型 AgentEvent、上下文转换、前后置钩子、StreamOptions 与并发上限；遇取消抛 StreamAbortedError
def run_react(
    llm: ModelInvoker,
    context: Context,
    tools: ToolRegistry,
    *,
    on_event: Callable[[AgentEvent], None] | None = None,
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
    try:
        for event in event_iter:
            if on_event is not None:
                on_event(event)
            if isinstance(event, StreamError):
                if event.reason == "aborted":
                    raise StreamAbortedError(event.error_message or "请求已取消")
                raise RuntimeError(event.error_message)
            if isinstance(event, TurnEnd):
                reply = event.reply
    finally:
        close_fn = getattr(event_iter, "close", None)
        if callable(close_fn):
            close_fn()
    return reply
