"""WebChannel SSE 帧编码、可自动关闭流式响应、回合事件转译与 /api/events 实时推送模块。"""
from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from contextlib import AbstractAsyncContextManager

from starlette.requests import Request
from starlette.responses import Response, StreamingResponse
from starlette.types import Send

from personal_assistant.assistant.channels.web_security import (
    WebSecurityBoundary,
    json_response,
)
from personal_assistant.assistant.events import (
    BackgroundTaskCompleted,
    BaseEvent,
    ChannelStatusChanged,
    EventBusClosedError,
    EventStream,
    StateChanged,
    StreamDelta,
    SubscriberLimitError,
    ThinkingDelta,
    ToolStart,
    ToolStep,
    ToolUpdate,
    TurnAbortRequested,
    TurnError,
    TurnFinished,
)
from personal_assistant.assistant.mailbox import TurnAbortedError
from personal_assistant.assistant.runtime import AssistantRuntime

DEFAULT_SSE_HEARTBEAT_SECONDS = 15.0

_TURN_STREAM_EVENT_TYPES: tuple[type[BaseEvent], ...] = (
    ThinkingDelta,
    ToolStart,
    ToolUpdate,
    StreamDelta,
    ToolStep,
    TurnFinished,
    TurnError,
)
_LIVE_SSE_EVENT_TYPES: tuple[type[BaseEvent], ...] = (
    StateChanged,
    ChannelStatusChanged,
    BackgroundTaskCompleted,
)

__all__ = [
    "DEFAULT_SSE_HEARTBEAT_SECONDS",
    "_ClosingStreamingResponse",
    "_LIVE_SSE_EVENT_TYPES",
    "_TURN_STREAM_EVENT_TYPES",
    "_build_live_sse_payload",
    "_format_sse_frame",
    "_turn_event_to_sse",
    "build_chat_sse_response",
    "handle_events",
]


# 保证断连或取消时确定性调用 body_iterator.aclose() 的 Starlette 流式响应子类（防止 SSE 槽位或文件句柄泄漏）
class _ClosingStreamingResponse(StreamingResponse):
    # 在 stream_response 退出或被取消时强制关闭异步生成器
    async def stream_response(self, send: Send) -> None:
        aclose_fn = getattr(self.body_iterator, "aclose", None)
        try:
            await super().stream_response(send)
        finally:
            if callable(aclose_fn):
                with contextlib.suppress(BaseException):
                    await aclose_fn()


# 将单帧 SSE 事件格式化为 UTF-8 字节块（支持具名 event: 字段与紧凑无转义 JSON）
def _format_sse_frame(payload: Mapping[str, object], *, event_name: str = "") -> bytes:
    data_str = json.dumps(payload, ensure_ascii=False)
    if event_name:
        return f"event: {event_name}\ndata: {data_str}\n\n".encode("utf-8")
    return f"data: {data_str}\n\n".encode("utf-8")


# 将 EventBus 广播事件映射为 /api/events 语义事件名与双闸门脱敏后的 JSON 字典
def _build_live_sse_payload(
    runtime: AssistantRuntime,
    event: BaseEvent,
) -> tuple[str, dict[str, object]]:
    sanitized = runtime.sanitize_event_for_broadcast(event)
    if isinstance(event, StateChanged):
        if event.scope == "messages":
            ev_name = "proactive_message" if str(event.detail).startswith("proactive:") else "chat_updated"
        elif event.scope == "sessions":
            ev_name = "chat_updated"
        elif event.scope == "jobs":
            ev_name = "jobs_updated"
        elif event.scope == "watch":
            ev_name = "watch_updated"
        elif event.scope == "models":
            ev_name = "model_changed"
        elif event.scope == "memory":
            ev_name = "memory_updated"
        elif event.scope == "channels":
            ev_name = "channel_status_changed"
        elif event.scope == "tasks":
            ev_name = "background_task_done"
        else:
            ev_name = "state_changed"
    elif isinstance(event, ChannelStatusChanged):
        ev_name = "channel_status_changed"
    elif isinstance(event, BackgroundTaskCompleted):
        ev_name = "background_task_done"
    else:
        ev_name = "state_changed"
    sanitized["event"] = ev_name
    return ev_name, sanitized


# 将单个回合总线事件转换为 /api/chat/stream SSE 帧（返回 (可选 event 名, 载荷字典, 是否终态)）
def _turn_event_to_sse(
    event: BaseEvent,
    *,
    redactor: Callable[[str], str],
) -> tuple[str, dict[str, object], bool] | None:
    if isinstance(event, ThinkingDelta):
        if not event.text:
            return None
        return "", {"type": "thinking_delta", "text": event.text}, False
    if isinstance(event, ToolStart):
        return (
            "",
            {
                "type": "tool_start",
                "tool": event.tool,
                "label": event.label,
                "arguments": event.arguments,
                "call_id": event.call_id,
            },
            False,
        )
    if isinstance(event, ToolUpdate):
        return (
            "tool_execution_update",
            {
                "type": "tool_execution_update",
                "tool": event.tool,
                "label": event.label,
                "call_id": event.call_id,
                "chunk": event.chunk,
                "stream": event.stream,
            },
            False,
        )
    if isinstance(event, StreamDelta):
        if not event.text:
            return None
        return "", {"type": "text_delta", "text": event.text}, False
    if isinstance(event, ToolStep):
        frame: dict[str, object] = {
            "type": "tool_step",
            "tool": event.tool,
            "label": event.label,
            "arguments": event.arguments,
            "observation": event.observation,
            "call_id": event.call_id,
            "duration_ms": event.duration_ms,
            "is_error": event.is_error,
        }
        if event.details is not None:
            frame["details"] = dict(event.details)
        return "", frame, False
    if isinstance(event, TurnFinished):
        done_frame: dict[str, object] = {
            "type": "done",
            "reply": event.reply,
            "thinking": event.thinking,
            "chat_id": event.chat_id,
            "message_id": event.message_id,
            "tool_calls": [dict(tc) for tc in event.tool_calls],
            "files": [item.to_dict() for item in event.files],
            "cache": dict(event.cache),
            "consolidation_scheduled": event.consolidation_scheduled,
            "compaction_scheduled": event.compaction_scheduled,
        }
        if event.budget_exceeded:
            done_frame["budget_exceeded"] = event.budget_exceeded
        if event.telemetry:
            done_frame["telemetry"] = dict(event.telemetry)
        return "", done_frame, True
    if isinstance(event, TurnError):
        safe_err = redactor(event.error)
        if event.aborted:
            return (
                "",
                {
                    "type": "aborted",
                    "reason": safe_err or "请求已取消",
                    "chat_id": event.chat_id,
                },
                True,
            )
        err_msg = safe_err if safe_err.startswith("对话执行失败：") else f"对话执行失败：{safe_err}"
        return "", {"type": "error", "error": err_msg}, True
    return None


# 非阻塞排空回合流队列内残余事件并逐条转译为 (SSE 帧字节, 是否终态)
def _iter_queued_turn_frames(
    stream: EventStream,
    *,
    redactor: Callable[[str], str],
) -> Iterator[tuple[bytes, bool]]:
    while True:
        try:
            queued_ev = stream.get_nowait()
        except asyncio.QueueEmpty:
            break
        if queued_ev is None:
            break
        mapped = _turn_event_to_sse(queued_ev, redactor=redactor)
        if mapped is not None:
            ev_name, payload, is_terminal = mapped
            yield _format_sse_frame(payload, event_name=ev_name), is_terminal


# 当 dispatch_fut 先于终态事件结束时，根据取消或异常状态构造兜底终态 SSE 帧
def _format_dispatch_terminal_frame(
    dispatch_fut: asyncio.Future[object],
    *,
    chat_id: str,
    redactor: Callable[[str], str],
) -> bytes | None:
    if dispatch_fut.cancelled():
        return _format_sse_frame({"type": "aborted", "reason": "请求已取消", "chat_id": chat_id})
    exc = dispatch_fut.exception()
    if isinstance(exc, TurnAbortedError):
        return _format_sse_frame(
            {
                "type": "aborted",
                "reason": redactor(exc.reason or "请求已取消"),
                "chat_id": chat_id,
            }
        )
    if exc is not None:
        return _format_sse_frame(
            {
                "type": "error",
                "error": redactor(f"对话执行失败：{type(exc).__name__}: {exc}"),
            }
        )
    return None


# 安全复核当前 SSE 请求鉴权是否仍有效（存储异常按失效处理防泄漏）
def _still_authenticated(boundary: WebSecurityBoundary, request: Request) -> bool:
    try:
        return boundary.is_authenticated(request)
    except ValueError:
        return False


# GET /api/events 实时 SSE 订阅端：32 连接上限 503+Retry-After、逐帧与心跳双鉴权复核、双隐私闸门与瞬时停机
async def handle_events(
    request: Request,
    *,
    runtime: AssistantRuntime,
    boundary: WebSecurityBoundary,
    shutdown_event: asyncio.Event,
    active_streams: set[EventStream],
    sse_heartbeat_seconds: float,
) -> Response:
    if shutdown_event.is_set() or runtime.bus.closed:
        return json_response(
            503,
            {"error": "服务正在关闭，暂时无法建立实时事件订阅。"},
            extra_headers={"Retry-After": "5"},
        )

    stream_cm = runtime.bus.open_stream(_LIVE_SSE_EVENT_TYPES, external=True)
    try:
        stream = await stream_cm.__aenter__()
    except SubscriberLimitError:
        return json_response(
            503,
            {"error": "实时事件订阅连接数已达上限，请稍后重试。"},
            extra_headers={"Retry-After": "5"},
        )
    except EventBusClosedError:
        return json_response(
            503,
            {"error": "事件总线已关闭，请稍后重试。"},
            extra_headers={"Retry-After": "5"},
        )

    active_streams.add(stream)

    # 实时推送协程：发首帧建链注释 -> 竞态等待总线事件/停机信号/心跳超时 -> 每帧发前强制复核鉴权防过期泄漏
    async def _event_generator() -> AsyncIterator[bytes]:
        try:
            yield b": connected\n\n"
            while not shutdown_event.is_set():
                get_task = asyncio.create_task(stream.get(), name="web-sse-event-get")
                shutdown_task = asyncio.create_task(shutdown_event.wait(), name="web-sse-shutdown-wait")
                try:
                    done, pending = await asyncio.wait(
                        (get_task, shutdown_task),
                        timeout=sse_heartbeat_seconds,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                except BaseException:
                    for task in (get_task, shutdown_task):
                        if not task.done():
                            task.cancel()
                    with contextlib.suppress(BaseException):
                        await asyncio.gather(get_task, shutdown_task, return_exceptions=True)
                    raise

                for task in pending:
                    task.cancel()
                if pending:
                    with contextlib.suppress(BaseException):
                        await asyncio.gather(*pending, return_exceptions=True)

                if shutdown_task in done or shutdown_event.is_set():
                    break

                if get_task not in done:
                    if not _still_authenticated(boundary, request):
                        yield _format_sse_frame({"reason": "session_expired"}, event_name="auth_expired")
                        break
                    yield b": keepalive\n\n"
                    continue

                event = get_task.result()
                if event is None:
                    break

                if not _still_authenticated(boundary, request):
                    yield _format_sse_frame({"reason": "session_expired"}, event_name="auth_expired")
                    break

                if (
                    isinstance(event, StateChanged)
                    and event.scope == "tasks"
                    and str(event.detail).startswith("bg_task:")
                ):
                    continue

                ev_name, payload = _build_live_sse_payload(runtime, event)
                yield _format_sse_frame(payload, event_name=ev_name)
        finally:
            active_streams.discard(stream)
            with contextlib.suppress(BaseException):
                await stream_cm.__aexit__(None, None, None)

    return _ClosingStreamingResponse(
        _event_generator(),
        status_code=200,
        media_type="text/event-stream; charset=utf-8",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# 构造 /api/chat/stream 的流式 SSE 响应，按序消费回合事件并在异常/断连/停机时精准中止并回收流资源
def build_chat_sse_response(
    *,
    chat_id: str,
    corr_id: str,
    stream_cm: AbstractAsyncContextManager[EventStream],
    stream: EventStream,
    dispatch_fut: asyncio.Future[object],
    shutdown_event: asyncio.Event,
    active_streams: set[EventStream],
    schedule_abort_event: Callable[[TurnAbortRequested], None],
    redactor: Callable[[str], str],
) -> Response:
    # 按序消费当前 correlation_id 回合事件并编码 SSE 帧，异常/断连/停机时精准中止并回收流资源
    async def _chat_sse_generator() -> AsyncIterator[bytes]:
        completed_terminal = False
        try:
            while not shutdown_event.is_set():
                get_task = asyncio.create_task(stream.get(), name="web-chat-sse-get")
                shutdown_task = asyncio.create_task(shutdown_event.wait(), name="web-chat-sse-shutdown")
                wait_set: list[asyncio.Future[object]] = [get_task, shutdown_task]
                if not dispatch_fut.done():
                    wait_set.append(dispatch_fut)
                try:
                    done, pending = await asyncio.wait(wait_set, return_when=asyncio.FIRST_COMPLETED)
                except BaseException:
                    for task in (get_task, shutdown_task):
                        if not task.done():
                            task.cancel()
                    with contextlib.suppress(BaseException):
                        await asyncio.gather(get_task, shutdown_task, return_exceptions=True)
                    raise

                cancel_wait = [t for t in pending if t is not dispatch_fut]
                for task in cancel_wait:
                    task.cancel()
                if cancel_wait:
                    with contextlib.suppress(BaseException):
                        await asyncio.gather(*cancel_wait, return_exceptions=True)

                if shutdown_task in done or shutdown_event.is_set():
                    break

                if get_task in done:
                    event = get_task.result()
                    if event is None:
                        break
                    mapped = _turn_event_to_sse(event, redactor=redactor)
                    if mapped is not None:
                        ev_name, payload, is_terminal = mapped
                        yield _format_sse_frame(payload, event_name=ev_name)
                        if is_terminal:
                            completed_terminal = True
                            break
                    continue

                # dispatch_fut 先完成：先让出一次事件循环把末尾事件冲进流队列，再完整排空
                await asyncio.sleep(0)
                for frame, is_terminal in _iter_queued_turn_frames(stream, redactor=redactor):
                    yield frame
                    if is_terminal:
                        completed_terminal = True
                if completed_terminal:
                    break
                terminal_frame = _format_dispatch_terminal_frame(
                    dispatch_fut,
                    chat_id=chat_id,
                    redactor=redactor,
                )
                if terminal_frame is not None:
                    yield terminal_frame
                    completed_terminal = True
                break
        finally:
            active_streams.discard(stream)
            with contextlib.suppress(BaseException):
                await stream_cm.__aexit__(None, None, None)
            if not completed_terminal and not dispatch_fut.done():
                schedule_abort_event(
                    TurnAbortRequested(
                        chat_id=chat_id,
                        reason="服务正在关闭" if shutdown_event.is_set() else "连接已断开",
                        clear_pending=True,
                        target_correlation_id=corr_id,
                    )
                )

    return _ClosingStreamingResponse(
        _chat_sse_generator(),
        status_code=200,
        media_type="text/event-stream; charset=utf-8",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
