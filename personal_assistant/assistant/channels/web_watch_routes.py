"""WebChannel 值班面板（/api/watch*）与定时任务（/api/jobs*）HTTP 路由处理器模块。"""
from __future__ import annotations

from starlette.requests import Request
from starlette.responses import Response

from personal_assistant.assistant.channels.web_privacy import (
    WebPrivacySanitizer,
    _build_web_opaque_prefix_re,
)
from personal_assistant.assistant.channels.web_security import (
    _opt_str,
    json_response,
    read_json_or_error,
)
from personal_assistant.assistant.channels.web_watch import (
    _MAX_WATCH_DAY_EVENTS,
    _MAX_WATCH_EVENT_TEXT_CHARS,
    _clip_redacted_text,
    _parse_inbox_item_line,
    _parse_watch_day_log_entries,
    _safe_http_url_or_empty,
)
from personal_assistant.assistant.events import StateChanged
from personal_assistant.assistant.runtime import AssistantRuntime
from personal_assistant.assistant.watch_store import (
    WatchStoreError,
    inbox_exact_match_keys,
    parse_canonical_iso_date,
)

__all__ = ["WebWatchRoutes"]


# 值班工作台与持久化定时提醒 HTTP 路由处理器集合
class WebWatchRoutes:
    # 绑定运行时与跨通道隐私净化器
    def __init__(self, *, runtime: AssistantRuntime, privacy: WebPrivacySanitizer) -> None:
        self._runtime = runtime
        self._app = runtime.app
        self._privacy = privacy

    # 读取并脱敏状态摘要（防止事件损坏错误信息暴露敏感路径令牌）
    def _serialize_watch_summary(self) -> dict[str, object]:
        summary = dict(self._app.watch_store.status_summary())
        if isinstance(summary.get("error"), str):
            summary["error"] = self._runtime.bus.redactor.redact_text(summary["error"])
        return summary

    # 读取并序列化 feeds.json 订阅源列表（故障宽容返回空列表与脱敏错误，不拖垮整个值班面板）
    def _serialize_watch_feeds(self) -> tuple[list[dict[str, object]], str]:
        redactor = self._runtime.bus.redactor.redact_text
        try:
            raw_feeds = self._app.watch_store.list_feeds()
        except (ValueError, WatchStoreError) as exc:
            return [], redactor(str(exc))
        items: list[dict[str, object]] = []
        for feed in raw_feeds:
            items.append(
                {
                    "name": redactor(feed.name),
                    "url": redactor(feed.url),
                    "enabled": feed.enabled,
                    "max_items": feed.max_items,
                }
            )
        return items, ""

    # 读取并序列化 inbox.md 待看条目结构化列表（复用 inbox_exact_match_keys 精确防碰撞，供前端逐条一键「已处理」消费）
    def _serialize_watch_inbox_items(self) -> list[dict[str, object]]:
        redactor = self._runtime.bus.redactor.redact_text
        raw_lines = self._app.watch_store.list_inbox_items()
        key_counts: dict[str, int] = {}
        for line in raw_lines:
            for match_key in inbox_exact_match_keys(line):
                key_counts[match_key] = key_counts.get(match_key, 0) + 1
        return [
            _parse_inbox_item_line(
                line,
                index=idx,
                redactor=redactor,
                unique_raw=key_counts.get(line.strip().casefold(), 0) == 1,
            )
            for idx, line in enumerate(raw_lines, start=1)
        ]

    # GET /api/watch：读取嘱托、便签、订阅源、待看条目、指定日期日志/留痕与脱敏事件流（100% 兼容既有字段）
    async def handle_watch(self, request: Request) -> Response:
        redactor = self._runtime.bus.redactor.redact_text
        raw_date = request.query_params.get("date")
        today_day = self._app.watch_store.now().date()
        if raw_date is None or raw_date == "":
            selected_day = today_day
        else:
            parsed_day = parse_canonical_iso_date(raw_date)
            if parsed_day is None:
                return json_response(
                    400,
                    {"error": f"date 参数格式无效（需为 YYYY-MM-DD）：{raw_date!r}"},
                )
            selected_day = parsed_day

        try:
            watch_md = self._app.watch_store.read_watch_instructions()
            inbox_md = redactor(self._app.watch_store.read_inbox())
            notes_md = self._app.watch_store.read_notes()
            inbox_items = self._serialize_watch_inbox_items()
        except (ValueError, WatchStoreError) as exc:
            return json_response(400, {"error": redactor(str(exc))})

        day_log = ""
        log_entries: list[dict[str, object]] = []
        log_error = ""
        try:
            raw_day_log = self._app.watch_store.read_day_log(selected_day)
            day_log = redactor(raw_day_log)
            log_entries = _parse_watch_day_log_entries(raw_day_log, redactor=redactor)
        except (ValueError, WatchStoreError) as exc:
            log_error = redactor(str(exc))

        feeds, feeds_error = self._serialize_watch_feeds()

        day_events: list[dict[str, object]] = []
        events_error = ""
        try:
            raw_events = self._app.watch_store.read_day_events(
                selected_day,
                limit=_MAX_WATCH_DAY_EVENTS,
            )
            for ev in raw_events:
                safe_url = _safe_http_url_or_empty(ev.url)
                if safe_url:
                    safe_url = _safe_http_url_or_empty(redactor(safe_url))
                day_events.append(
                    {
                        "id": ev.id,
                        "source": redactor(ev.source),
                        "at": ev.at,
                        "title": redactor(ev.title),
                        "text": _clip_redacted_text(
                            ev.text,
                            redactor=redactor,
                            max_chars=_MAX_WATCH_EVENT_TEXT_CHARS,
                        ),
                        "url": safe_url,
                    }
                )
        except (ValueError, WatchStoreError) as exc:
            events_error = redactor(str(exc))

        payload: dict[str, object] = {
            "watch_md": watch_md,
            "inbox_md": inbox_md,
            "day_log": day_log,
            "today": today_day.isoformat(),
            "selected_date": selected_day.isoformat(),
            "notes_md": notes_md,
            "feeds": feeds,
            "inbox_items": inbox_items,
            "day_events": day_events,
            "log_entries": log_entries,
            "summary": self._serialize_watch_summary(),
            "watchman": self._runtime.watchman_status_snapshot(),
        }
        if log_error:
            payload["log_error"] = log_error
        if feeds_error:
            payload["feeds_error"] = feeds_error
        if events_error:
            payload["events_error"] = events_error
        return json_response(200, payload)

    # POST /api/watch/instructions：原子保存 WATCH.md（64 KiB 上限与防软链）并广播 watch 失效事件
    async def handle_watch_instructions(self, request: Request) -> Response:
        body, err_resp = await read_json_or_error(request)
        if err_resp is not None or body is None:
            return err_resp if err_resp is not None else json_response(400, {"error": "无效请求体。"})

        redactor = self._runtime.bus.redactor.redact_text
        content = body.get("content")
        if not isinstance(content, str):
            return json_response(400, {"error": "content 必须是字符串。"})
        try:
            saved_md = self._app.watch_store.write_watch_instructions(content)
        except (ValueError, WatchStoreError) as exc:
            return json_response(400, {"error": redactor(str(exc))})
        if not self._runtime.bus.closed:
            await self._runtime.bus.publish(StateChanged(scope="watch", detail="instructions_updated"))
        return json_response(
            200,
            {
                "ok": True,
                "watch_md": saved_md,
                "summary": self._serialize_watch_summary(),
            },
        )

    # POST /api/watch/notes：原子保存 notes.md（32 KiB 上限与防软链）并广播 watch 失效事件
    async def handle_watch_notes(self, request: Request) -> Response:
        body, err_resp = await read_json_or_error(request)
        if err_resp is not None or body is None:
            return err_resp if err_resp is not None else json_response(400, {"error": "无效请求体。"})

        redactor = self._runtime.bus.redactor.redact_text
        content = body.get("content")
        if not isinstance(content, str):
            return json_response(400, {"error": "content 必须是字符串。"})
        try:
            saved_notes = self._app.watch_store.write_notes(content)
        except (ValueError, WatchStoreError) as exc:
            return json_response(400, {"error": redactor(str(exc))})
        if not self._runtime.bus.closed:
            await self._runtime.bus.publish(StateChanged(scope="watch", detail="notes_updated"))
        return json_response(
            200,
            {
                "ok": True,
                "notes_md": saved_notes,
                "summary": self._serialize_watch_summary(),
            },
        )

    # POST /api/watch/feeds：新增或移除 RSS/Atom 订阅源（复用离线 SSRF/FQDN/凭据/去重/防软链校验）并广播 watch 失效事件
    async def handle_watch_feeds(self, request: Request) -> Response:
        body, err_resp = await read_json_or_error(request)
        if err_resp is not None or body is None:
            return err_resp if err_resp is not None else json_response(400, {"error": "无效请求体。"})

        redactor = self._runtime.bus.redactor.redact_text
        try:
            action = (_opt_str(body, "action") or "").strip().lower()
            name = (_opt_str(body, "name") or "").strip()
            url = (_opt_str(body, "url") or "").strip()
            if action == "add":
                added = self._app.watch_store.add_feed(name, url)
                detail = f"feed_added:{added.name}"
            elif action == "remove":
                target = name or url
                if not target:
                    raise ValueError("删除订阅源时必须提供 name 或 url。")
                removed = self._app.watch_store.remove_feed(target)
                detail = f"feed_removed:{removed.name}"
            else:
                raise ValueError("action 仅支持 add 或 remove。")
            feeds, feeds_error = self._serialize_watch_feeds()
            if feeds_error:
                raise WatchStoreError(feeds_error)
        except (ValueError, WatchStoreError) as exc:
            return json_response(400, {"error": redactor(str(exc))})

        if not self._runtime.bus.closed:
            await self._runtime.bus.publish(StateChanged(scope="watch", detail=detail))
        return json_response(
            200,
            {
                "ok": True,
                "feeds": feeds,
                "summary": self._serialize_watch_summary(),
            },
        )

    # POST /api/watch/inbox/resolve：按 1-based 编号或唯一关键词消解 inbox.md 待看条目并广播 watch 失效事件
    async def handle_watch_inbox_resolve(self, request: Request) -> Response:
        body, err_resp = await read_json_or_error(request)
        if err_resp is not None or body is None:
            return err_resp if err_resp is not None else json_response(400, {"error": "无效请求体。"})

        redactor = self._runtime.bus.redactor.redact_text
        try:
            query = _opt_str(body, "query")
            if query is None or not query.strip():
                raise ValueError("query 必须是非空字符串。")
            removed_line = self._app.watch_store.remove_inbox_item(query)
            inbox_md = redactor(self._app.watch_store.read_inbox())
            inbox_items = self._serialize_watch_inbox_items()
        except (ValueError, WatchStoreError) as exc:
            return json_response(400, {"error": redactor(str(exc))})

        if not self._runtime.bus.closed:
            await self._runtime.bus.publish(StateChanged(scope="watch", detail="inbox_resolved"))
        return json_response(
            200,
            {
                "ok": True,
                "removed": redactor(removed_line),
                "inbox_md": inbox_md,
                "inbox_items": inbox_items,
                "summary": self._serialize_watch_summary(),
            },
        )

    # GET /api/jobs：查询全部或仅生效中的持久化定时提醒任务（按跨通道隐私边界掩码外部会话与脱敏凭据）
    async def handle_jobs(self, request: Request) -> Response:
        active_only = (request.query_params.get("active_only") or "0").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        opaque_prefixes = self._runtime.channels.opaque_chat_prefixes()
        prefix_re = _build_web_opaque_prefix_re(opaque_prefixes)
        jobs = sorted(
            self._app.schedule_store.list_jobs(active_only=active_only),
            key=lambda j: (j.status != "active", j.next_run_at, j.job_id),
        )
        return json_response(
            200,
            {
                "jobs": [
                    self._privacy.sanitize_job(
                        j.to_dict(),
                        opaque_prefixes=opaque_prefixes,
                        prefix_re=prefix_re,
                    )
                    for j in jobs
                ]
            },
        )

    # POST /api/jobs/cancel：取消指定定时任务并广播 jobs 失效事件（禁止显式指定外部 chat_id 探测并脱敏返回体）
    async def handle_jobs_cancel(self, request: Request) -> Response:
        body, err_resp = await read_json_or_error(request)
        if err_resp is not None or body is None:
            return err_resp if err_resp is not None else json_response(400, {"error": "无效请求体。"})

        opaque_prefixes = self._runtime.channels.opaque_chat_prefixes()
        prefix_re = _build_web_opaque_prefix_re(opaque_prefixes)
        raw_job_id = body.get("job_id")
        job_id = raw_job_id.strip() if isinstance(raw_job_id, str) else ""
        if not job_id:
            return json_response(400, {"error": "job_id 不能为空。"})

        raw_chat = body.get("chat_id")
        if raw_chat is not None and not isinstance(raw_chat, str):
            return json_response(400, {"error": "chat_id 必须是字符串。"})
        explicit_chat = raw_chat.strip() if isinstance(raw_chat, str) else ""
        if explicit_chat and not self._privacy.is_local_chat_id(explicit_chat, opaque_prefixes):
            return json_response(403, {"error": "拒绝直接指定非本地网页会话取消任务。"})

        try:
            existing_job = self._app.schedule_store.get_job(job_id)
        except KeyError as exc:
            return json_response(
                404,
                {"error": self._privacy.scrub_text(str(exc), prefix_re=prefix_re)},
            )
        target_chat_id = explicit_chat if explicit_chat else existing_job.chat_id
        try:
            cancelled = self._app.schedule_store.cancel_job(job_id, chat_id=target_chat_id)
        except ValueError as exc:
            return json_response(
                400,
                {"error": self._privacy.scrub_text(str(exc), prefix_re=prefix_re)},
            )
        if not self._runtime.bus.closed:
            await self._runtime.bus.publish(
                StateChanged(scope="jobs", chat_id=cancelled.chat_id, detail=f"cancelled:{cancelled.job_id}")
            )
        return json_response(
            200,
            {
                "ok": True,
                "job": self._privacy.sanitize_job(
                    cancelled.to_dict(),
                    opaque_prefixes=opaque_prefixes,
                    prefix_re=prefix_re,
                ),
            },
        )
