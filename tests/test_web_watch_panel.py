"""Web 透明值班面板（PR 3 / Issue #195）后端接口测试：验证安全门禁、日期查询、结构化留痕与脱敏、故障宽容与三项受保护写接口。"""
from __future__ import annotations

import asyncio
import json
import os
from datetime import date, datetime
from pathlib import Path

import httpx
import pytest

from personal_assistant.assistant.app import AssistantApp
from personal_assistant.assistant.channels.web import WebChannel
from personal_assistant.assistant.events import StateChanged
from personal_assistant.assistant.runtime import AssistantRuntime
from personal_assistant.assistant.watch_store import WatchEventDraft
from personal_assistant.shared.primitives import SHANGHAI_TZ


# 构造挂载 WebChannel 的轻量纯异步 ASGI 测试运行时（支持固定逻辑时钟与可选 Bearer 鉴权）
async def _create_watch_web_runtime(
    tmp_path: Path,
    *,
    auth_token: str | None = None,
    now_dt: datetime | None = None,
    sse_heartbeat_seconds: float = 15.0,
) -> tuple[AssistantRuntime, WebChannel]:
    fixed_now = now_dt if now_dt is not None else datetime(2026, 12, 9, 14, 30, tzinfo=SHANGHAI_TZ)
    app = await AssistantApp.create(
        data_root=tmp_path / "data",
        auto_consolidate=False,
        auto_compact=False,
    )
    app.watch_store._now_fn = lambda: fixed_now  # noqa: SLF001
    runtime = AssistantRuntime(app, start_scheduler=False, start_watchman=False)
    web = WebChannel(
        runtime,
        host="127.0.0.1",
        port=8765,
        auth_token=auth_token,
        sse_heartbeat_seconds=sse_heartbeat_seconds,
        serve_http=False,
    )
    runtime.register_channel(web)
    await runtime.start()
    return runtime, web


# 测试 3 个新增值班写接口与 GET /api/watch 的完整安全门禁：401 鉴权、403 Host/Origin/Sec-Fetch-Site 与 415 MediaType
async def test_watch_panel_endpoints_security_boundaries_and_415(tmp_path: Path) -> None:
    runtime, web = await _create_watch_web_runtime(tmp_path, auth_token="watch-panel-secret-tok")
    try:
        auth_hdr = {"Authorization": "Bearer watch-panel-secret-tok"}
        post_cases = (
            ("/api/watch/notes", {"content": "# 值班便签\n- 测试条目\n"}),
            ("/api/watch/feeds", {"action": "add", "name": "arXiv", "url": "https://export.arxiv.org/rss/cs.AI"}),
            ("/api/watch/inbox/resolve", {"query": "#1"}),
        )
        transport = httpx.ASGITransport(app=web.asgi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            # GET /api/watch 未鉴权 401 + 跨源/跨站 403
            r_get_401 = await client.get("/api/watch")
            assert r_get_401.status_code == 401
            assert r_get_401.headers.get("www-authenticate") == "Bearer"
            assert (
                await client.get("/api/watch", headers={**auth_hdr, "Origin": "https://evil.example"})
            ).status_code == 403
            assert (
                await client.get("/api/watch", headers={**auth_hdr, "Sec-Fetch-Site": "cross-site"})
            ).status_code == 403

            for endpoint, payload in post_cases:
                # 1) 未鉴权 401
                r_401 = await client.post(endpoint, json=payload)
                assert r_401.status_code == 401, f"{endpoint} 未鉴权必须返回 401"
                assert r_401.headers.get("www-authenticate") == "Bearer"

                # 2) 非法 Host / Origin / Sec-Fetch-Site 403
                assert (
                    await client.post(endpoint, json=payload, headers={**auth_hdr, "Host": "evil.example:8765"})
                ).status_code == 403
                assert (
                    await client.post(endpoint, json=payload, headers={**auth_hdr, "Origin": "https://evil.example"})
                ).status_code == 403
                assert (
                    await client.post(endpoint, json=payload, headers={**auth_hdr, "Sec-Fetch-Site": "cross-site"})
                ).status_code == 403

                # 3) 非 application/json 或逗号折叠 Content-Type 返回 415
                r_415_plain = await client.post(
                    endpoint,
                    content=json.dumps(payload),
                    headers={**auth_hdr, "Content-Type": "text/plain"},
                )
                assert r_415_plain.status_code == 415, f"{endpoint} text/plain 必须返回 415"

                r_415_fold = await client.post(
                    endpoint,
                    content=json.dumps(payload),
                    headers={**auth_hdr, "Content-Type": "application/json, text/plain"},
                )
                assert r_415_fold.status_code == 415, f"{endpoint} 折叠 Content-Type 必须返回 415"

                # 4) 非法 JSON 与非对象 JSON 返回 400
                r_bad_json = await client.post(
                    endpoint,
                    content=b"{not-json",
                    headers={**auth_hdr, "Content-Type": "application/json"},
                )
                assert r_bad_json.status_code == 400
                r_bad_arr = await client.post(
                    endpoint,
                    content=b"[]",
                    headers={**auth_hdr, "Content-Type": "application/json"},
                )
                assert r_bad_arr.status_code == 400
    finally:
        await runtime.aclose(timeout=3.0)


# 测试 GET /api/watch 日期参数校验、兼容旧键、结构化日志分类、脱敏后截断事件流（最新 50 条）与历史日期切换
async def test_get_watch_date_filtering_log_classification_events_cap_and_redaction(tmp_path: Path) -> None:
    now_today = datetime(2026, 12, 9, 21, 45, tzinfo=SHANGHAI_TZ)
    now_yesterday = datetime(2026, 12, 8, 10, 20, tzinfo=SHANGHAI_TZ)
    runtime, web = await _create_watch_web_runtime(tmp_path, now_dt=now_today)
    try:
        secret_tok = "WATCH_PANEL_CANARY_SECRET_9911"
        runtime.bus.redactor.register_supplier(lambda: (secret_tok,))
        store = runtime.app.watch_store
        store.ensure_workspace()
        store.write_watch_instructions("# 嘱托清单\n- 留意论文更新 (until: 2026-12-31)\n")
        store.write_notes("# 值班便签\n- [2026-12-09] 明天上午跟进评审\n")
        store.add_feed("arXiv AI", "https://export.arxiv.org/rss/cs.AI")
        store.append_inbox(
            "FlashAttention 论文",
            detail="与当前研究高度相关",
            source="rss:arXiv AI",
            url="https://arxiv.org/abs/2612.00001",
            now=now_today,
        )

        # 写入昨日与今日多类日志（覆盖 audit 含/不含 memory 改动、wake 含“失败”标题不误判 error、review、缩进 error、info）
        store.append_log(
            f"- [10:20] 后台变更留痕（watch_wake）：notes.md +1/-0；memory 无改动｜摘录：notes.md + 昨日记录 {secret_tok}",
            now=now_yesterday,
        )
        store.append_log(
            "\n".join(
                [
                    "- 值班模型：`openai-completions:deepseek-chat`｜处理事件：2 条",
                    "- 唤醒结果：已唤醒主助手（涉及 1 条事件，实际推送 1 条）",
                    "- `evt-000001` [rss:arXiv] **wake** — 构建失败排查指南（理由：命中嘱托）",
                    "- `evt-000002` [rss:HN] **log** — 常规资讯（理由：低优）",
                ]
            ),
            now=datetime(2026, 12, 9, 10, 15, 2, tzinfo=SHANGHAI_TZ),
        )
        store.append_log(
            f"- [21:30] 后台变更留痕（daily_review）：memory/projects.md +1/-0；inbox.md +0/-1｜摘录：memory/projects.md + 令牌 {secret_tok}",
            now=datetime(2026, 12, 9, 21, 30, 5, tzinfo=SHANGHAI_TZ),
        )
        store.append_log("- 完成每日晚间复盘（实际推送 1 条）", now=datetime(2026, 12, 9, 21, 30, 6, tzinfo=SHANGHAI_TZ))
        store.append_log(
            f"- 观察源采集失败（1 项）：\n  - `rss:Broken`：TimeoutError token={secret_tok}",
            now=datetime(2026, 12, 9, 21, 40, 0, tzinfo=SHANGHAI_TZ),
        )

        # 写入昨日 1 条事件 + 今日 55 条事件（验证最新 50 条倒序、先脱敏后截断 <= 300 字符与安全字段白名单）
        store.emit(
            WatchEventDraft(
                source="watch:due",
                title="昨日定时嘱托",
                text="昨日事件详情",
                key="due-yest-1",
            ),
            now=now_yesterday,
        )
        long_prefix = "A" * 290
        for idx in range(1, 56):
            ev_text = f"{long_prefix}{secret_tok}" + ("尾部补充文本" * 5) if idx == 55 else f"事件正文 #{idx}"
            ev_url = f"https://example.com/item/{idx}?token={secret_tok}" if idx == 55 else f"https://example.com/item/{idx}"
            store.emit(
                WatchEventDraft(
                    source="rss:arXiv AI",
                    title=f"标题 #{idx} {secret_tok}" if idx == 55 else f"标题 #{idx}",
                    text=ev_text,
                    url=ev_url,
                    key=f"today-ev-{idx}",
                ),
                now=now_today,
            )

        transport = httpx.ASGITransport(app=web.asgi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            # 非法日期格式一律返回 400
            for bad_date in ("20261209", "2026-02-30", "2026-12-9", "2026-12-09T10:00", "../etc/passwd", "   "):
                r_bad = await client.get("/api/watch", params={"date": bad_date})
                assert r_bad.status_code == 400, f"非法日期 {bad_date!r} 必须返回 400"

            # 默认今日查询（含 ?date= 空串兼容）
            r_today = await client.get("/api/watch")
            assert r_today.status_code == 200
            assert secret_tok not in r_today.text, "GET /api/watch 响应体不得泄漏已注册密钥"
            data = r_today.json()
            assert {
                "watch_md",
                "inbox_md",
                "day_log",
                "today",
                "summary",
                "selected_date",
                "notes_md",
                "feeds",
                "inbox_items",
                "day_events",
                "log_entries",
            } <= set(data.keys())
            assert data["today"] == "2026-12-09"
            assert data["selected_date"] == "2026-12-09"
            assert "明天上午跟进评审" in data["notes_md"]
            assert len(data["feeds"]) == 1
            assert data["feeds"][0]["name"] == "arXiv AI"
            assert len(data["inbox_items"]) == 1
            assert data["inbox_items"][0]["index"] == 1
            assert data["inbox_items"][0]["source"] == "rss:arXiv AI"
            assert data["inbox_items"][0]["url"] == "https://arxiv.org/abs/2612.00001"
            assert "feeds_error" not in data
            assert "events_error" not in data

            # 验证 5 类日志分类与缩进子行合并
            entries = data["log_entries"]
            kinds = [e["kind"] for e in entries]
            assert kinds == ["info", "wake", "wake", "info", "audit", "review", "error"]
            assert entries[2]["kind"] == "wake" and "构建失败排查指南" in entries[2]["text"]
            assert entries[4]["kind"] == "audit" and entries[4]["memory_changed"] is True
            assert entries[6]["kind"] == "error" and "rss:Broken" in entries[6]["text"]

            # 验证当日事件流：最新 50 条倒序、白名单字段、先脱敏后截断 <= 300 字符
            events = data["day_events"]
            assert len(events) == 50
            assert set(events[0].keys()) == {"id", "source", "at", "title", "text", "url"}
            assert events[0]["title"].startswith("标题 #55")
            assert secret_tok not in events[0]["title"]
            assert secret_tok not in events[0]["text"]
            assert "WATCH_PAN" not in events[0]["text"]
            assert "***" in events[0]["text"]
            assert secret_tok not in events[0]["url"]
            assert len(events[0]["text"]) <= 300
            assert events[0]["text"].endswith("…")
            assert events[-1]["title"] == "标题 #6"

            # 空 date 查询等同今日
            r_empty_date = await client.get("/api/watch?date=")
            assert r_empty_date.status_code == 200
            assert r_empty_date.json()["selected_date"] == "2026-12-09"

            # 切换历史日期 2026-12-08
            r_yest = await client.get("/api/watch?date=2026-12-08")
            assert r_yest.status_code == 200
            assert secret_tok not in r_yest.text
            ydata = r_yest.json()
            assert ydata["today"] == "2026-12-09"
            assert ydata["selected_date"] == "2026-12-08"
            assert len(ydata["log_entries"]) == 1
            assert ydata["log_entries"][0]["kind"] == "audit"
            assert ydata["log_entries"][0]["memory_changed"] is False
            assert len(ydata["day_events"]) == 1
            assert ydata["day_events"][0]["title"] == "昨日定时嘱托"

            # 无数据的日期干净返回空列表
            r_none = await client.get("/api/watch?date=2026-12-01")
            assert r_none.status_code == 200
            ndata = r_none.json()
            assert ndata["day_log"] == ""
            assert ndata["log_entries"] == []
            assert ndata["day_events"] == []
    finally:
        await runtime.aclose(timeout=3.0)


# 测试 GET /api/watch 对损坏或符号链接 feeds.json 与 events/*.jsonl 的子字段故障宽容（绝不拖垮整个值班面板）
async def test_get_watch_fail_open_on_corrupt_or_symlink_feeds_and_events(tmp_path: Path) -> None:
    now_today = datetime(2026, 12, 9, 15, 0, tzinfo=SHANGHAI_TZ)
    runtime, web = await _create_watch_web_runtime(tmp_path, now_dt=now_today)
    try:
        store = runtime.app.watch_store
        store.ensure_workspace()
        store.write_watch_instructions("# 嘱托清单\n- 保留可见\n")
        store.write_notes("# 值班便签\n- 便签仍可读\n")

        # 1) 损坏的 feeds.json + 损坏的当日 events JSONL
        store.feeds_file.write_text("{corrupt json", encoding="utf-8")
        day_ev_path = store.events_dir / "2026-12-09.jsonl"
        day_ev_path.write_text("{bad-jsonl\n", encoding="utf-8")

        transport = httpx.ASGITransport(app=web.asgi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            r1 = await client.get("/api/watch")
            assert r1.status_code == 200
            d1 = r1.json()
            assert "保留可见" in d1["watch_md"]
            assert "便签仍可读" in d1["notes_md"]
            assert d1["feeds"] == []
            assert "feeds_error" in d1 and d1["feeds_error"]
            assert d1["day_events"] == []
            assert "events_error" in d1 and d1["events_error"]

            # 写入 feeds 在文件损坏时必须 fail-loud 拒绝覆盖
            r_write_corrupt = await client.post(
                "/api/watch/feeds",
                json={"action": "add", "name": "NewFeed", "url": "https://example.com/rss.xml"},
            )
            assert r_write_corrupt.status_code == 400
            assert store.feeds_file.read_text(encoding="utf-8") == "{corrupt json"

            # 2) 符号链接 feeds.json 与事件文件同样只对子字段 fail-open，绝不跟随外部目标
            outside_secret = tmp_path / "outside_secret.txt"
            outside_secret.write_text("TOP_SECRET_OUTSIDE_CONTENT", encoding="utf-8")
            store.feeds_file.unlink()
            os.symlink(outside_secret, store.feeds_file)
            day_ev_path.unlink()
            os.symlink(outside_secret, day_ev_path)

            r2 = await client.get("/api/watch")
            assert r2.status_code == 200
            assert "TOP_SECRET_OUTSIDE_CONTENT" not in r2.text
            d2 = r2.json()
            assert d2["feeds"] == []
            assert "符号链接" in d2["feeds_error"]
            assert d2["day_events"] == []
            assert "符号链接" in d2["events_error"]
            assert "便签仍可读" in d2["notes_md"]

            # 3) 磁盘被手工篡改为非 http/https 协议事件也必须被拦截并 fail-open
            day_ev_path.unlink()
            day_ev_path.write_text(
                json.dumps(
                    {
                        "seq": 1,
                        "id": "evt-000001",
                        "source": "rss:bad",
                        "at": "2026-12-09T15:00:00+08:00",
                        "title": "恶意链接",
                        "text": "test",
                        "url": "javascript:alert(1)",
                        "state": "",
                        "key": "",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            r3 = await client.get("/api/watch")
            assert r3.status_code == 200
            d3 = r3.json()
            assert d3["day_events"] == []
            assert "events_error" in d3 and "http/https" in d3["events_error"]

            # 4) watch/log/YYYY-MM-DD.md 为目录、符号链接或坏 UTF-8 时仅子字段 fail-open，绝不抛 500 或拖垮面板
            day_log_path = store.log_dir / "2026-12-09.md"
            day_log_path.mkdir(parents=True, exist_ok=True)
            with pytest.raises(ValueError, match="非普通文件"):
                store.read_day_log(date(2026, 12, 9))
            r_log_dir = await client.get("/api/watch")
            assert r_log_dir.status_code == 200
            d_log_dir = r_log_dir.json()
            assert d_log_dir["day_log"] == ""
            assert d_log_dir["log_entries"] == []
            assert "log_error" in d_log_dir and "非普通文件" in d_log_dir["log_error"]
            assert "保留可见" in d_log_dir["watch_md"]
            assert "便签仍可读" in d_log_dir["notes_md"]
            day_log_path.rmdir()

            os.symlink(outside_secret, day_log_path)
            r_log_sym = await client.get("/api/watch")
            assert r_log_sym.status_code == 200
            assert "TOP_SECRET_OUTSIDE_CONTENT" not in r_log_sym.text
            d_log_sym = r_log_sym.json()
            assert d_log_sym["day_log"] == ""
            assert d_log_sym["log_entries"] == []
            assert "log_error" in d_log_sym and "符号链接" in d_log_sym["log_error"]
            day_log_path.unlink()

            day_log_path.write_bytes(b"\xff\xfe\x00bad-utf8")
            with pytest.raises(ValueError, match="无法读取观察文件"):
                store.read_day_log(date(2026, 12, 9))
            r_log_utf8 = await client.get("/api/watch")
            assert r_log_utf8.status_code == 200
            d_log_utf8 = r_log_utf8.json()
            assert d_log_utf8["day_log"] == ""
            assert d_log_utf8["log_entries"] == []
            assert "log_error" in d_log_utf8 and d_log_utf8["log_error"]
    finally:
        await runtime.aclose(timeout=3.0)


# 测试 POST /api/watch/notes、/api/watch/feeds、/api/watch/inbox/resolve 完整 CRUD、安全防线与 SSE watch_updated 广播
async def test_watch_panel_write_endpoints_validation_symlinks_and_sse_broadcast(tmp_path: Path) -> None:
    now_today = datetime(2026, 12, 9, 16, 0, tzinfo=SHANGHAI_TZ)
    runtime, web = await _create_watch_web_runtime(tmp_path, now_dt=now_today)
    try:
        store = runtime.app.watch_store
        store.ensure_workspace()
        store.append_inbox("整理架构文档", detail="本周内", source="manual", now=now_today)
        store.append_inbox("审阅 PR 变更 A", detail="优先", source="rss:GitHub", now=now_today)
        store.append_inbox("审阅 PR 变更 B", detail="次优", source="rss:GitHub", now=now_today)

        transport = httpx.ASGITransport(app=web.asgi_app)
        async with runtime.bus.open_stream((StateChanged,), external=False) as bus_stream:
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
                # 1) POST /api/watch/notes：正常保存 + 非字符串/NUL/超 32KB/符号链接拦截
                r_note = await client.post("/api/watch/notes", json={"content": "# 值班便签\n- 已确认进度"})
                assert r_note.status_code == 200
                nd = r_note.json()
                assert nd["ok"] is True
                assert nd["notes_md"] == "# 值班便签\n- 已确认进度\n"
                assert "summary" in nd
                assert store.read_notes() == "# 值班便签\n- 已确认进度\n"

                ev_note = await asyncio.wait_for(bus_stream.get(), timeout=2.0)
                assert isinstance(ev_note, StateChanged) and ev_note.scope == "watch" and ev_note.detail == "notes_updated"

                assert (await client.post("/api/watch/notes", json={"content": 123})).status_code == 400
                assert (await client.post("/api/watch/notes", json={"content": "a\x00b"})).status_code == 400
                assert (await client.post("/api/watch/notes", json={"content": "x" * (32 * 1024 + 1)})).status_code == 400

                outside_note = tmp_path / "outside_note.md"
                outside_note.write_text("KEEP_INTACT", encoding="utf-8")
                store.notes_file.unlink()
                os.symlink(outside_note, store.notes_file)
                assert (await client.post("/api/watch/notes", json={"content": "pwn"})).status_code == 400
                assert outside_note.read_text(encoding="utf-8") == "KEEP_INTACT"
                store.notes_file.unlink()

                # 2) POST /api/watch/feeds：新增、去重、SSRF/凭据/非法 action 拦截、按名称与 URL 移除
                r_f1 = await client.post(
                    "/api/watch/feeds",
                    json={"action": "add", "name": "arXiv AI", "url": "https://export.arxiv.org/rss/cs.AI"},
                )
                assert r_f1.status_code == 200
                f1 = r_f1.json()
                assert f1["ok"] is True
                assert len(f1["feeds"]) == 1 and f1["feeds"][0]["name"] == "arXiv AI"
                ev_f1 = await asyncio.wait_for(bus_stream.get(), timeout=2.0)
                assert isinstance(ev_f1, StateChanged) and ev_f1.scope == "watch" and ev_f1.detail == "feed_added:arXiv AI"

                # 重复名称 / 重复 URL 400
                assert (
                    await client.post(
                        "/api/watch/feeds",
                        json={"action": "add", "name": "arxiv ai", "url": "https://example.org/other.xml"},
                    )
                ).status_code == 400
                assert (
                    await client.post(
                        "/api/watch/feeds",
                        json={"action": "add", "name": "DuplicateURL", "url": "HTTPS://EXPORT.ARXIV.ORG/rss/cs.AI"},
                    )
                ).status_code == 400

                # 离线 SSRF / 凭据 / 非 FQDN / 非法协议 / 非法 action 全部返回 400 且不泄密码
                for bad_feed in (
                    {"action": "add", "name": "Loopback", "url": "http://127.0.0.1/feed.xml"},
                    {"action": "add", "name": "Localhost", "url": "http://localhost/feed.xml"},
                    {"action": "add", "name": "Metadata", "url": "http://169.254.169.254/latest/meta-data/"},
                    {"action": "add", "name": "Intranet", "url": "http://internal-host/feed.xml"},
                    {"action": "add", "name": "Creds", "url": "https://alice:SuperSecretFeedPw@example.com/feed.xml"},
                    {"action": "add", "name": "JsUrl", "url": "javascript:alert(1)"},
                    {"action": "update", "name": "arXiv AI", "url": "https://example.com/feed.xml"},
                    {"action": "remove", "name": "", "url": ""},
                    {"action": "remove", "name": "NoSuchFeed", "url": ""},
                ):
                    r_bad_f = await client.post("/api/watch/feeds", json=bad_feed)
                    assert r_bad_f.status_code == 400, f"非法订阅请求 {bad_feed!r} 必须返回 400"
                    assert "SuperSecretFeedPw" not in r_bad_f.text

                # 再增一条并分别按 URL 与名称移除
                r_f2 = await client.post(
                    "/api/watch/feeds",
                    json={"action": "add", "name": "HN", "url": "https://news.ycombinator.com/rss"},
                )
                assert r_f2.status_code == 200 and len(r_f2.json()["feeds"]) == 2
                await asyncio.wait_for(bus_stream.get(), timeout=2.0)

                r_del_url = await client.post(
                    "/api/watch/feeds",
                    json={"action": "remove", "name": "", "url": "https://news.ycombinator.com/rss"},
                )
                assert r_del_url.status_code == 200
                assert [f["name"] for f in r_del_url.json()["feeds"]] == ["arXiv AI"]
                ev_del = await asyncio.wait_for(bus_stream.get(), timeout=2.0)
                assert isinstance(ev_del, StateChanged) and ev_del.scope == "watch" and ev_del.detail == "feed_removed:HN"

                r_del_name = await client.post(
                    "/api/watch/feeds",
                    json={"action": "remove", "name": "arXiv AI", "url": ""},
                )
                assert r_del_name.status_code == 200
                assert r_del_name.json()["feeds"] == []
                await asyncio.wait_for(bus_stream.get(), timeout=2.0)

                # 3) POST /api/watch/inbox/resolve：越界/歧义/空串/软链返回 400，合法编号与唯一词移除并广播
                for bad_q in ("", "   ", "#0", "#99", "审阅 PR", "不存在的条目"):
                    r_bad_i = await client.post("/api/watch/inbox/resolve", json={"query": bad_q})
                    assert r_bad_i.status_code == 400, f"非法待看查询 {bad_q!r} 必须返回 400"

                r_res1 = await client.post("/api/watch/inbox/resolve", json={"query": "#1"})
                assert r_res1.status_code == 200
                i1 = r_res1.json()
                assert i1["ok"] is True
                assert "整理架构文档" in i1["removed"]
                assert len(i1["inbox_items"]) == 2
                assert "整理架构文档" not in i1["inbox_md"]
                ev_inb = await asyncio.wait_for(bus_stream.get(), timeout=2.0)
                assert isinstance(ev_inb, StateChanged) and ev_inb.scope == "watch" and ev_inb.detail == "inbox_resolved"

                # 使用返回结构中的 resolve_query 精确消解下一条
                r_res2 = await client.post(
                    "/api/watch/inbox/resolve",
                    json={"query": i1["inbox_items"][0]["resolve_query"]},
                )
                assert r_res2.status_code == 200
                assert len(r_res2.json()["inbox_items"]) == 1
                await asyncio.wait_for(bus_stream.get(), timeout=2.0)

                # inbox.md 符号链接拦截
                outside_inbox = tmp_path / "outside_inbox.md"
                outside_inbox.write_text("- 外部不可改\n", encoding="utf-8")
                store.inbox_file.unlink()
                os.symlink(outside_inbox, store.inbox_file)
                assert (await client.post("/api/watch/inbox/resolve", json={"query": "#1"})).status_code == 400
                assert outside_inbox.read_text(encoding="utf-8") == "- 外部不可改\n"
                store.inbox_file.unlink()
    finally:
        await runtime.aclose(timeout=3.0)


# 测试 /api/events 实时 SSE 流在调用新增 3 个值班写接口时均推送 watch_updated 语义事件
async def test_watch_panel_mutations_emit_watch_updated_over_live_sse(tmp_path: Path) -> None:
    app = await AssistantApp.create(
        data_root=tmp_path / "data",
        auto_consolidate=False,
        auto_compact=False,
    )
    store = app.watch_store
    store.ensure_workspace()
    store.append_inbox("SSE 联调待看项", source="manual")

    runtime = AssistantRuntime(app, start_scheduler=False, start_watchman=False)
    web = WebChannel(
        runtime,
        host="127.0.0.1",
        port=0,
        sse_heartbeat_seconds=5.0,
        serve_http=True,
    )
    runtime.register_channel(web)
    await runtime.start()
    try:
        received_events: list[tuple[str, dict[str, object]]] = []
        connected = asyncio.Event()
        enough = asyncio.Event()

        # 订阅真实回环 /api/events 并收集前 3 条 watch_updated 帧
        async def _consume_sse() -> None:
            async with httpx.AsyncClient(base_url=web.base_url, trust_env=False, timeout=5.0) as sse_client:
                async with sse_client.stream("GET", "/api/events") as resp:
                    assert resp.status_code == 200
                    cur_event = ""
                    async for line in resp.aiter_lines():
                        if line == ": connected":
                            connected.set()
                            continue
                        if line.startswith("event: "):
                            cur_event = line[7:].strip()
                        elif line.startswith("data: "):
                            payload = json.loads(line[6:])
                            received_events.append((cur_event, payload))
                            if len(received_events) >= 3:
                                enough.set()
                                break

        sse_task = asyncio.create_task(_consume_sse(), name="test-watch-sse")
        try:
            await asyncio.wait_for(connected.wait(), timeout=3.0)
            async with httpx.AsyncClient(base_url=web.base_url, trust_env=False, timeout=5.0) as client:
                assert (await client.post("/api/watch/notes", json={"content": "- SSE 便签"})).status_code == 200
                assert (
                    await client.post(
                        "/api/watch/feeds",
                        json={"action": "add", "name": "SSEFeed", "url": "https://example.com/sse.xml"},
                    )
                ).status_code == 200
                assert (await client.post("/api/watch/inbox/resolve", json={"query": "#1"})).status_code == 200
            await asyncio.wait_for(enough.wait(), timeout=3.0)
        finally:
            if not sse_task.done():
                sse_task.cancel()
            await asyncio.gather(sse_task, return_exceptions=True)

        assert [ev for ev, _ in received_events] == ["watch_updated", "watch_updated", "watch_updated"]
        assert [str(p.get("detail")) for _, p in received_events] == [
            "notes_updated",
            "feed_added:SSEFeed",
            "inbox_resolved",
        ]
    finally:
        await runtime.aclose(timeout=3.0)


# 测试 WatchStore.read_day_events 直接读取指定日期事件的顺序、上限与重复 seq 故障报错
async def test_watch_store_read_day_events_order_cap_and_duplicate_seq_guard(tmp_path: Path) -> None:
    runtime, _ = await _create_watch_web_runtime(tmp_path)
    try:
        store = runtime.app.watch_store
        day1 = date(2026, 12, 8)
        assert store.read_day_events(day1) == []

        t1 = datetime(2026, 12, 8, 9, 0, tzinfo=SHANGHAI_TZ)
        for i in range(1, 5):
            store.emit(WatchEventDraft(source="rss:demo", title=f"ev-{i}", key=f"k-{i}"), now=t1)
        got = store.read_day_events(day1, limit=2)
        assert [e.title for e in got] == ["ev-4", "ev-3"]

        # 构造重复 seq 必须 fail-loud 抛出 WatchStoreError
        day_file = store.events_dir / "2026-12-08.jsonl"
        first_line = day_file.read_text(encoding="utf-8").splitlines()[0]
        day_file.write_text(first_line + "\n" + first_line + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="重复事件序列号"):
            store.read_day_events(day1)
    finally:
        await runtime.aclose(timeout=3.0)


# 回归测试：inbox_md 密钥在 GET /api/watch 与 POST /api/watch/inbox/resolve 中全量脱敏，且精确键碰撞行不误删第 1 条
async def test_inbox_md_redaction_and_resolve_query_collision_safety(tmp_path: Path) -> None:
    now_today = datetime(2026, 12, 9, 17, 0, tzinfo=SHANGHAI_TZ)
    runtime, web = await _create_watch_web_runtime(tmp_path, now_dt=now_today)
    try:
        secret_tok = "ADV_CANARY_SECRET_TOKEN_778899"
        runtime.bus.redactor.register_supplier(lambda: (secret_tok,))
        store = runtime.app.watch_store
        store.ensure_workspace()

        # 1) inbox.md 写入含已注册密钥的条目与普通条目，验证 GET 与 resolve 均绝不在 inbox_md 泄密
        store.append_inbox("保留普通条目", detail="正常文本", source="manual", now=now_today)
        store.append_inbox(
            "带密钥的待看条目",
            detail=f"附带参数 {secret_tok}",
            source="rss:Private",
            url=f"https://example.com/p?k={secret_tok}",
            now=now_today,
        )

        transport = httpx.ASGITransport(app=web.asgi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            r_get = await client.get("/api/watch")
            assert r_get.status_code == 200
            assert secret_tok not in r_get.text
            assert secret_tok not in r_get.json()["inbox_md"]
            assert "***" in r_get.json()["inbox_md"]

            # 消解第 1 条普通条目后，响应中的 inbox_md 仍包含第 2 条但必须已脱敏
            r_res1 = await client.post("/api/watch/inbox/resolve", json={"query": "#1"})
            assert r_res1.status_code == 200
            assert secret_tok not in r_res1.text
            assert secret_tok not in r_res1.json()["inbox_md"]
            assert "***" in r_res1.json()["inbox_md"]

            # 消解含密钥条目本身时，removed 与 inbox_md 均不得泄密
            r_res2 = await client.post("/api/watch/inbox/resolve", json={"query": "#1"})
            assert r_res2.status_code == 200
            assert secret_tok not in r_res2.text
            assert "***" in r_res2.json()["removed"]

            # 2) 构造 _select_bullet_to_remove 精确键碰撞：#1 的正文是 "- test"，#2 整行是 "- test"
            store.inbox_file.write_text(
                "# 待看列表（inbox.md）\n"
                "- [2026-12-09 10:00] - test\n"
                "- test\n",
                encoding="utf-8",
            )
            r_col = await client.get("/api/watch")
            assert r_col.status_code == 200
            col_items = r_col.json()["inbox_items"]
            assert len(col_items) == 2
            assert col_items[1]["index"] == 2
            # 碰撞行 #2 必须退回 #2 编号，绝不分配会产生歧义并误删 #1 的 "- test"
            assert col_items[1]["resolve_query"] == "#2"

            r_del2 = await client.post(
                "/api/watch/inbox/resolve",
                json={"query": col_items[1]["resolve_query"]},
            )
            assert r_del2.status_code == 200
            remaining = store.list_inbox_items()
            assert remaining == ["- [2026-12-09 10:00] - test"]
    finally:
        await runtime.aclose(timeout=3.0)


# 测试值班日志分类器：否定与零计数正常巡检不得误判 error，真实报错与混合异常句必须精准判为 error
async def test_classify_watch_log_line_negation_context_and_mixed_errors(tmp_path: Path) -> None:
    from personal_assistant.assistant.channels.web_watch import _classify_watch_log_line

    normal_lines = [
        "全链路心跳正常，无异常",
        "连续稳定 14 天 · 0 异常",
        "延迟 380 ms · 0 项异常",
        "本次巡检零异常，无报错",
        "订阅源巡检完成：未见异常",
        "本轮巡检未见失败，零错误",
        "本轮巡检没有异常，没有报错",
        "规则自检完成：0 错误，未失败",
        "巡检汇总：异常: 0，失败数 0",
        "巡检汇总：异常：无，错误：无",
        "状态报告：异常：未见，报错：零",
        "全天巡检未发生错误，状态稳定",
        "巡检汇总：0 errors, no failures, 0 failed",
    ]
    for line in normal_lines:
        assert _classify_watch_log_line(line) == "info", f"正常巡检日志被误判：{line!r}"

    error_lines = [
        "观察源采集失败（1 项）",
        "ValueError: invalid feed xml",
        "ValueError: 禁止访问",
        "请求异常：upstream reset",
        "0 错误但发生异常",
        "0 异常但超时错误",
        "前两步无异常，第三步抓取失败",
        "本地无异常，但观察源采集失败",
        "异常：无，但观察源采集失败",
        "汇总：10 异常待排查",
        "汇总：异常: 01 待确认",
        "异常: 0.5%",
        "非 0 异常：需人工介入",
        "非0异常",
        "不为 0 错误",
        "0 errors, 1 failure",
        "0 failed, 2 errors",
        "巡检: Error: upstream timeout",
        "[rss] ERROR: connection refused",
        "0 异常，但 error: upstream reset",
        "feed fetch failed (500)",
        "Traceback (most recent call last):",
        "无网络导致失败",
        "Error: upstream timeout",
    ]
    for line in error_lines:
        assert _classify_watch_log_line(line) == "error", f"真实异常日志漏判：{line!r}"

    # 端到端通过 GET /api/watch 验证结构化 log_entries 分类准确
    now_today = datetime(2026, 12, 9, 14, 20, tzinfo=SHANGHAI_TZ)
    runtime, web = await _create_watch_web_runtime(tmp_path / "watch_cls", now_dt=now_today)
    try:
        store = runtime.app.watch_store
        store.ensure_workspace()
        store.append_log(
            "\n".join(
                [
                    "- [14:20] 延迟 380 ms · 0 项异常，无报错",
                    "- [14:25] 0 错误但发生异常：rss 超时",
                ]
            ),
            now=now_today,
        )
        transport = httpx.ASGITransport(app=web.asgi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            resp = await client.get("/api/watch")
            assert resp.status_code == 200
            entries = resp.json()["log_entries"]
            assert [e["kind"] for e in entries] == ["info", "error"]
    finally:
        await runtime.aclose(timeout=3.0)
