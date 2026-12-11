"""WebChannel 会话列表、历史分页、用量账本、同步/流式对话与回合中止 HTTP 路由模块。"""
from __future__ import annotations

import asyncio
import contextlib
import uuid
from collections.abc import Callable

from starlette.requests import Request
from starlette.responses import Response

from personal_assistant.ai import LLMNotConfigured, NoopModelClient
from personal_assistant.assistant.channels import split_chat_namespace
from personal_assistant.assistant.channels.web_files_routes import (
    compose_chat_input_with_attachments,
)
from personal_assistant.assistant.channels.web_privacy import WebPrivacySanitizer
from personal_assistant.assistant.channels.web_security import (
    WebSecurityBoundary,
    json_response,
    read_json_or_error,
)
from personal_assistant.assistant.channels.web_sse import (
    _TURN_STREAM_EVENT_TYPES,
    _turn_event_to_sse,
    build_chat_sse_response,
)
from personal_assistant.assistant.events import (
    EventBusClosedError,
    EventStream,
    GuardDeniedError,
    InboundMessage,
    TurnAbortRequested,
    TurnError,
    TurnFinished,
)
from personal_assistant.assistant.mailbox import (
    MailboxClosedError,
    MailboxFullError,
    TurnAbortedError,
)
from personal_assistant.assistant.runtime import AssistantRuntime

_MAX_USAGE_DAYS = 36500
_MAX_USAGE_LIMIT = 100
_DEFAULT_HISTORY_LIMIT = 40
_MAX_HISTORY_LIMIT = 100
_SQLITE_MAX_INT64 = (1 << 63) - 1

__all__ = ["WebChatRoutes"]


# 从同步对话回合事件流中非阻塞提取终态回复字典或回合错误事件
def _drain_chat_turn_result(
    stream: EventStream,
    *,
    redactor: Callable[[str], str],
) -> tuple[dict[str, object] | None, TurnError | None]:
    done_result: dict[str, object] | None = None
    turn_error: TurnError | None = None
    while True:
        try:
            ev = stream.get_nowait()
        except asyncio.QueueEmpty:
            break
        if isinstance(ev, TurnFinished):
            mapped = _turn_event_to_sse(ev, redactor=redactor)
            if mapped is not None:
                done_result = {k: v for k, v in mapped[1].items() if k != "type"}
        elif isinstance(ev, TurnError):
            turn_error = ev
    return done_result, turn_error


# 会话、历史分页、用量统计、同步/流式对话与回合中止 HTTP 路由处理器集合
class WebChatRoutes:
    # 绑定运行时、安全边界、隐私净化器、停机事件、活跃流集合与中止事件调度器
    def __init__(
        self,
        *,
        runtime: AssistantRuntime,
        boundary: WebSecurityBoundary,
        privacy: WebPrivacySanitizer,
        channel_id: str,
        shutdown_event: asyncio.Event,
        active_streams: set[EventStream],
        schedule_abort_event: Callable[[TurnAbortRequested], None],
    ) -> None:
        self._runtime = runtime
        self._app = runtime.app
        self._boundary = boundary
        self._privacy = privacy
        self._channel_id = channel_id
        self._shutdown_event = shutdown_event
        self._active_streams = active_streams
        self._schedule_abort_event = schedule_abort_event

    # 按本通道命名空间单源白名单在 SQL 层过滤并返回本地网页历史会话列表（零非网页会话泄漏、零硬编码通道名）
    async def handle_sessions(self, request: Request) -> Response:
        raw_limit = (request.query_params.get("limit") or "50").strip()
        try:
            limit = int(raw_limit)
        except ValueError:
            return json_response(400, {"error": "limit 必须是正整数。"})
        if limit <= 0:
            return json_response(400, {"error": "limit 必须是正整数。"})
        include_exact, include_prefixes = split_chat_namespace(self._boundary.chat_prefixes)
        opaque_prefixes = self._runtime.channels.opaque_chat_prefixes()
        sessions = await self._app.state.list_sessions(
            limit=min(limit, 100),
            exclude_prefixes=opaque_prefixes,
            include_exact=include_exact,
            include_prefixes=include_prefixes,
        )
        owned_sessions = [item for item in sessions if self._boundary.owns(str(item.get("chat_id") or ""))]
        return json_response(200, {"sessions": owned_sessions})

    # 返回指定本地网页会话的上下文摘要、穿越压缩游标的分页历史消息及单次批量关联的持久化回合轨迹（拦截非本通道归属会话）
    async def handle_history(self, request: Request) -> Response:
        chat_id = (request.query_params.get("chat_id") or "web").strip() or "web"
        if not self._boundary.owns(chat_id):
            return json_response(403, {"error": f"拒绝访问非本地网页会话：{chat_id!r}"})

        raw_limit = (request.query_params.get("limit") or "").strip()
        if not raw_limit:
            limit = _DEFAULT_HISTORY_LIMIT
        else:
            try:
                limit = int(raw_limit)
            except ValueError:
                return json_response(400, {"error": "limit 必须是正整数。"})
            if limit <= 0:
                return json_response(400, {"error": "limit 必须是正整数。"})
        limit = min(limit, _MAX_HISTORY_LIMIT)

        raw_before = (request.query_params.get("before_id") or "").strip()
        before_id: int | None = None
        if raw_before:
            try:
                before_id = int(raw_before)
            except ValueError:
                return json_response(400, {"error": "before_id 必须是正整数。"})
            if before_id <= 0 or before_id > _SQLITE_MAX_INT64:
                return json_response(400, {"error": "before_id 必须是有效的正整数。"})

        compaction, msgs, has_more = await self._app.state.get_history_page(
            chat_id,
            before_id=before_id,
            limit=limit,
        )
        assistant_ids = [
            mid
            for msg in msgs
            if msg.get("role") == "assistant"
            and isinstance((mid := msg.get("id")), int)
            and not isinstance(mid, bool)
        ]
        traces = await self._app.state.get_turn_traces(assistant_ids) if assistant_ids else {}
        if traces:
            enriched: list[dict[str, object]] = []
            for msg in msgs:
                item = dict(msg)
                mid = item.get("id")
                if (
                    item.get("role") == "assistant"
                    and isinstance(mid, int)
                    and not isinstance(mid, bool)
                    and mid in traces
                    and traces[mid].get("chat_id") == chat_id
                ):
                    item["trace"] = traces[mid]
                enriched.append(item)
            msgs = enriched
        next_before_id: int | None = None
        if has_more and msgs:
            first_id = msgs[0].get("id")
            if isinstance(first_id, int) and not isinstance(first_id, bool) and first_id > 0:
                next_before_id = first_id
        return json_response(
            200,
            {
                "chat_id": chat_id,
                "summary": compaction.get("summary") or "",
                "compacted_until_id": int(str(compaction.get("compacted_until_id") or 0)),
                "messages": msgs,
                "has_more": has_more,
                "next_before_id": next_before_id,
            },
        )

    # GET /api/usage：返回指定时间窗口内的持久化用量汇总、按模型分组与经隐私闸门净化后的近期回合轨迹
    async def handle_usage(self, request: Request) -> Response:
        raw_days = (request.query_params.get("days") or "").strip()
        if not raw_days:
            days = 0
        else:
            try:
                days = int(raw_days)
            except ValueError:
                return json_response(400, {"error": "days 必须是非负整数。"})
            if days < 0:
                return json_response(400, {"error": "days 必须是非负整数。"})

        raw_limit = (request.query_params.get("limit") or "").strip()
        if not raw_limit:
            limit = 30
        else:
            try:
                limit = int(raw_limit)
            except ValueError:
                return json_response(400, {"error": "limit 必须是正整数。"})
            if limit <= 0:
                return json_response(400, {"error": "limit 必须是正整数。"})
        limit = min(limit, _MAX_USAGE_LIMIT)

        # 超大 days 经上界夹紧后再交由 usage_since_iso 计算起始时间，规避公元 0001 年跨 UTC 溢出
        effective_days = min(days, _MAX_USAGE_DAYS)
        since_iso = self._app.usage_since_iso(effective_days) if effective_days > 0 else None
        summary = await self._app.state.usage_summary(since_iso=since_iso)
        recent_raw = await self._app.state.recent_turn_traces(limit=limit, since_iso=since_iso)
        opaque_prefixes = self._runtime.channels.opaque_chat_prefixes()
        recent = [
            self._privacy.sanitize_usage_trace(item, opaque_prefixes=opaque_prefixes)
            for item in recent_raw
        ]
        return json_response(
            200,
            {
                "days": effective_days,
                "summary": summary,
                "recent": recent,
            },
        )

    # 校验并构造经 EventBus 派发的入站消息（统一校验附件、非空正文与模型就绪态）
    def _prepare_inbound_chat(
        self,
        body: dict[str, object],
    ) -> tuple[str, str, InboundMessage]:
        chat_id = str(body.get("chat_id") or "web").strip() or "web"
        message = compose_chat_input_with_attachments(
            self._app,
            str(body.get("message") or ""),
            body.get("attachments"),
        )
        clean_text = message.strip()
        if not clean_text:
            raise ValueError("消息内容不能为空。")
        if isinstance(self._app.llm, NoopModelClient):
            raise LLMNotConfigured(
                "未配置真实大模型（LLM_MODE!=on）。请运行 `uv run python -m personal_assistant setup` 或配置 API Key。"
            )
        corr_id = uuid.uuid4().hex
        inbound = InboundMessage(
            chat_id=chat_id,
            channel_id=self._channel_id,
            text=clean_text,
            correlation_id=corr_id,
        )
        return chat_id, corr_id, inbound

    # POST /api/chat 同步风格 JSON 对话入口：100% 经 AssistantRuntime.dispatch_inbound + EventBus 消费结果
    async def handle_chat(self, request: Request) -> Response:
        body, err_resp = await read_json_or_error(request)
        if err_resp is not None or body is None:
            return err_resp if err_resp is not None else json_response(400, {"error": "无效请求体。"})

        redactor = self._runtime.bus.redactor.redact_text
        try:
            chat_id, corr_id, inbound = self._prepare_inbound_chat(body)
        except ValueError as exc:
            return json_response(400, {"error": redactor(str(exc))})
        except LLMNotConfigured as exc:
            return json_response(503, {"error": redactor(str(exc))})

        done_result: dict[str, object] | None = None
        turn_error: TurnError | None = None

        try:
            async with self._runtime.bus.open_stream(
                (TurnFinished, TurnError),
                chat_id=chat_id,
                correlation_id=corr_id,
                maxsize=64,
                drop_oldest=True,
                external=False,
            ) as stream:
                self._active_streams.add(stream)
                try:
                    dispatch_fut = await self._runtime.dispatch_inbound(inbound)
                    shutdown_task = asyncio.create_task(
                        self._shutdown_event.wait(),
                        name="web-chat-shutdown-wait",
                    )
                    try:
                        done, pending = await asyncio.wait(
                            (dispatch_fut, shutdown_task),
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                    except BaseException:
                        if not shutdown_task.done():
                            shutdown_task.cancel()
                            with contextlib.suppress(BaseException):
                                await shutdown_task
                        raise
                    for task in pending:
                        if task is shutdown_task:
                            task.cancel()
                            with contextlib.suppress(BaseException):
                                await task
                    if shutdown_task in done and not dispatch_fut.done():
                        self._schedule_abort_event(
                            TurnAbortRequested(
                                chat_id=chat_id,
                                reason="服务正在关闭",
                                clear_pending=True,
                                target_correlation_id=corr_id,
                            )
                        )
                        return json_response(409, {"error": "服务正在关闭", "aborted": True})
                    await dispatch_fut
                except asyncio.CancelledError:
                    self._schedule_abort_event(
                        TurnAbortRequested(
                            chat_id=chat_id,
                            reason="连接已断开",
                            clear_pending=True,
                            target_correlation_id=corr_id,
                        )
                    )
                    raise
                except GuardDeniedError as exc:
                    return json_response(403, {"error": redactor(exc.reason)})
                except (MailboxFullError, MailboxClosedError) as exc:
                    return json_response(503, {"error": redactor(str(exc))})
                except TurnAbortedError as exc:
                    return json_response(
                        409,
                        {"error": redactor(exc.reason or str(exc)), "aborted": True},
                    )
                except ValueError as exc:
                    return json_response(400, {"error": redactor(str(exc))})
                except LLMNotConfigured as exc:
                    return json_response(503, {"error": redactor(str(exc))})
                except Exception as exc:  # noqa: BLE001
                    return json_response(
                        500,
                        {"error": redactor(f"对话执行失败：{type(exc).__name__}: {exc}")},
                    )
                finally:
                    done_result, turn_error = _drain_chat_turn_result(stream, redactor=redactor)
                    self._active_streams.discard(stream)
        except EventBusClosedError:
            return json_response(503, {"error": "服务正在关闭。"})

        if turn_error is not None:
            safe_err = redactor(turn_error.error)
            if turn_error.aborted:
                return json_response(409, {"error": safe_err or "请求已取消", "aborted": True})
            return json_response(500, {"error": f"对话执行失败：{safe_err}"})
        if done_result is not None:
            return json_response(200, done_result)
        return json_response(500, {"error": "对话已完成但未收到有效结果帧。"})

    # POST /api/chat/stream 全异步流式 SSE 对话入口：经 EventBus 逐帧吐流，断连精准发 TurnAbortRequested
    async def handle_chat_stream(self, request: Request) -> Response:
        body, err_resp = await read_json_or_error(request)
        if err_resp is not None or body is None:
            return err_resp if err_resp is not None else json_response(400, {"error": "无效请求体。"})

        redactor = self._runtime.bus.redactor.redact_text
        try:
            chat_id, corr_id, inbound = self._prepare_inbound_chat(body)
        except ValueError as exc:
            return json_response(400, {"error": redactor(str(exc))})
        except LLMNotConfigured as exc:
            return json_response(503, {"error": redactor(str(exc))})

        if self._shutdown_event.is_set() or self._runtime.bus.closed:
            return json_response(503, {"error": "服务正在关闭。"})

        stream_cm = self._runtime.bus.open_stream(
            _TURN_STREAM_EVENT_TYPES,
            chat_id=chat_id,
            correlation_id=corr_id,
            maxsize=4096,
            drop_oldest=True,
            external=False,
        )
        try:
            stream = await stream_cm.__aenter__()
        except EventBusClosedError:
            return json_response(503, {"error": "服务正在关闭。"})

        try:
            dispatch_fut = await self._runtime.dispatch_inbound(inbound)
        except GuardDeniedError as exc:
            await stream_cm.__aexit__(None, None, None)
            return json_response(403, {"error": redactor(exc.reason)})
        except (MailboxFullError, MailboxClosedError) as exc:
            await stream_cm.__aexit__(None, None, None)
            return json_response(503, {"error": redactor(str(exc))})
        except ValueError as exc:
            await stream_cm.__aexit__(None, None, None)
            return json_response(400, {"error": redactor(str(exc))})
        except BaseException:
            await stream_cm.__aexit__(None, None, None)
            raise

        self._active_streams.add(stream)
        return build_chat_sse_response(
            chat_id=chat_id,
            corr_id=corr_id,
            stream_cm=stream_cm,
            stream=stream,
            dispatch_fut=dispatch_fut,
            shutdown_event=self._shutdown_event,
            active_streams=self._active_streams,
            schedule_abort_event=self._schedule_abort_event,
            redactor=redactor,
        )

    # POST /api/chat/abort 与 /api/chat/stop：经 EventBus 广播 TurnAbortRequested 精准中止当前会话回合
    async def handle_chat_abort(self, request: Request) -> Response:
        body, err_resp = await read_json_or_error(request)
        if err_resp is not None or body is None:
            return err_resp if err_resp is not None else json_response(400, {"error": "无效请求体。"})

        chat_id = str(body.get("chat_id") or "web").strip() or "web"
        if not self._boundary.owns(chat_id):
            return json_response(403, {"error": f"拒绝中止非本地网页会话：{chat_id!r}"})
        raw_corr = body.get("correlation_id")
        target_corr = raw_corr.strip() if isinstance(raw_corr, str) else ""
        was_busy = self._runtime.mailboxes.is_busy(chat_id)
        if not self._runtime.bus.closed:
            await self._runtime.bus.publish(
                TurnAbortRequested(
                    chat_id=chat_id,
                    reason="用户已停止生成",
                    clear_pending=True,
                    target_correlation_id=target_corr,
                )
            )
        aborted = was_busy and not self._runtime.bus.closed
        return json_response(200, {"ok": True, "chat_id": chat_id, "aborted": aborted})
