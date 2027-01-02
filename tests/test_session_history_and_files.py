"""Issue #202 单元测试与 API 集成测试：验证 /api/sessions SQL 白名单与 /new 标题更新、/api/history 跨压缩游标分页、以及 turn_traces 出站文件持久化与迁移。"""
from __future__ import annotations

import json
import sqlite3
from collections.abc import AsyncIterator, Sequence
from pathlib import Path

import httpx
import pytest

from personal_assistant.ai import (
    AssistantMessage,
    AssistantMessageEvent,
    Context,
    StreamDone,
    StreamOptions,
    TextDelta,
    TokenUsage,
    ToolCall,
    ToolCallEnd,
    ToolCallStart,
)
from personal_assistant.assistant.app import AssistantApp, build_app
from personal_assistant.assistant.attachments import OutboundFile
from personal_assistant.assistant.channels.web import WebChannel, is_local_owner_chat_id
from personal_assistant.assistant.db import StateStore
from personal_assistant.assistant.events import SecretRedactor
from personal_assistant.assistant.runtime import AssistantRuntime
from personal_assistant.assistant.turn_trace import _build_persisted_turn_trace


# 触发真实 send_file 工具调用两次（文本文件 + 图片）后输出正文的双步流式桩模型
class _SendFileStubLLM:
    # 初始化模型名、待回传相对路径列表与含敏感词说明
    def __init__(self, file_calls: Sequence[tuple[str, str]], *, model: str = "stub-file-model") -> None:
        self.model = model
        self._file_calls = list(file_calls)
        self.calls = 0

    # 首步并发发起 send_file 工具调用，次步返回正文回复
    async def stream(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AsyncIterator[AssistantMessageEvent]:
        del context, options
        self.calls += 1
        if self.calls == 1:
            tcs = tuple(
                ToolCall(
                    id=f"sf_{idx}",
                    name="send_file",
                    arguments=json.dumps({"path": path, "caption": caption}, ensure_ascii=False),
                )
                for idx, (path, caption) in enumerate(self._file_calls)
            )
            for idx, tc in enumerate(tcs):
                yield ToolCallStart(content_index=idx, call_id=tc.id, name=tc.name)
                yield ToolCallEnd(content_index=idx, tool_call=tc)
            usage = TokenUsage(prompt_tokens=600, cached_tokens=300, completion_tokens=40)
            yield StreamDone(
                reason="toolUse",
                message=AssistantMessage(blocks=tcs, stop_reason="toolUse", usage=usage),
                usage=usage,
                latency_ms=45.0,
                ttft_ms=12.0,
            )
            return
        reply = "已生成并回传工作区文件，请直接下载查看。"
        yield TextDelta(content_index=0, text=reply)
        usage2 = TokenUsage(prompt_tokens=720, cached_tokens=500, completion_tokens=30)
        yield StreamDone(
            reason="stop",
            message=AssistantMessage.from_text(reply, stop_reason="stop", usage=usage2),
            usage=usage2,
            latency_ms=35.0,
            ttft_ms=10.0,
        )

    # 非流式 complete 兼容实现（复用 stream）
    async def complete(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AssistantMessage:
        final = AssistantMessage()
        async for ev in self.stream(context, options=options):
            if isinstance(ev, StreamDone):
                final = ev.message
        return final


# 验证通道命名空间单源拆分与 WebChannel.owns / /api/sessions SQL 白名单（含 >50 非网页会话不挤出网页会话）及 /new 标题刷新
async def test_sessions_sql_whitelist_single_source_and_post_compaction_title(tmp_path: Path) -> None:
    from personal_assistant.assistant.channels import (
        matches_chat_namespace,
        split_chat_namespace,
    )

    # 1) 单源命名空间辅助函数与 is_local_owner_chat_id 完全一致
    exact, prefixes = split_chat_namespace(WebChannel.chat_prefixes)
    assert exact == ("web", "default")
    assert prefixes == ("web-",)
    for sample in ("web", "default", "web-1", "web-", "web- ", " web", "web1", "cli", "telegram:123", ""):
        assert is_local_owner_chat_id(sample) is matches_chat_namespace(sample, WebChannel.chat_prefixes)

    # 2) DB 层 SQL 级白名单：即使存在 65 个更新时间的非网页会话，LIMIT=50 仍能完整返回所有合法网页会话，并排除裸前缀 web-
    async with await StateStore.open(tmp_path / "state" / "sessions.sqlite3") as store:
        await store.append_turn(
            "web",
            "旧话题：第一次对话标题",
            "旧回复",
            created_at="2026-12-01T08:00:00+00:00",
        )
        await store.append_turn(
            "default",
            "默认命名空间对话",
            "好的",
            created_at="2026-12-01T09:00:00+00:00",
        )
        await store.append_turn(
            "web-study",
            "数据结构期中复习",
            "开始复习",
            created_at="2026-12-01T10:00:00+00:00",
        )
        # 裸前缀 web- 与非网页会话（时间戳全部晚于网页会话，若在 Python 后过滤则网页会话会被 LIMIT 50 挤没）
        await store.append_turn(
            "web-",
            "不应出现的裸前缀",
            "忽略",
            created_at="2026-12-09T12:00:00+00:00",
        )
        await store.append_turn(
            "cli",
            "终端本地会话",
            "终端回复",
            created_at="2026-12-09T12:01:00+00:00",
        )
        for idx in range(60):
            cid = f"telegram:{10000 + idx}" if idx < 35 else f"slack:team-{idx}"
            await store.append_turn(
                cid,
                f"外部会话 {idx}",
                "外部回复",
                created_at=f"2026-12-10T01:{idx // 60:02d}:{idx % 60:02d}+00:00",
            )

        # 未传白名单时仍向后兼容（支持 exclude_prefixes）
        all_rows = await store.list_sessions(limit=100)
        assert len(all_rows) == 65
        no_slack = await store.list_sessions(limit=100, exclude_prefixes=("slack:",))
        assert all(not str(r["chat_id"]).startswith("slack:") for r in no_slack)

        # SQL 级白名单过滤在 LIMIT 50 之前生效：精准命中 3 条合法网页会话
        web_rows = await store.list_sessions(
            limit=50,
            include_exact=exact,
            include_prefixes=prefixes,
        )
        assert [r["chat_id"] for r in web_rows] == ["web-study", "default", "web"]
        assert web_rows[2]["title"] == "旧话题：第一次对话标题"

        # 3) /new（clear_session_context）标题更新逻辑：未发新消息前优雅回退旧标题，发新消息后切换为新话题首条用户消息
        await store.clear_session_context("web")
        after_clear = await store.list_sessions(
            limit=50,
            include_exact=exact,
            include_prefixes=prefixes,
        )
        web_entry_before = next(r for r in after_clear if r["chat_id"] == "web")
        assert web_entry_before["title"] == "旧话题：第一次对话标题"

        await store.append_turn(
            "web",
            "[当前日期：2026-12-10] 新话题：深入剖析 SQLite WAL 机制",
            "WAL 模式将写入追加到独立日志文件。",
            created_at="2026-12-10T08:00:00+00:00",
        )
        await store.append_turn(
            "web",
            "第二个追问不应顶替新话题首条标题",
            "好的。",
            created_at="2026-12-10T08:05:00+00:00",
        )
        after_new_turn = await store.list_sessions(
            limit=50,
            include_exact=exact,
            include_prefixes=prefixes,
        )
        web_entry_after = next(r for r in after_new_turn if r["chat_id"] == "web")
        assert web_entry_after["title"] == "新话题：深入剖析 SQLite WAL 机制"

        # save_compaction 推进游标后，同样优先使用 compacted_until_id 之后首条用户消息作标题
        _, u_mid_a = await store.append_turn(
            "web-study",
            "压缩前最后一问",
            "压缩前答复",
            created_at="2026-12-10T08:10:00+00:00",
        )
        await store.save_compaction("web-study", "已压缩数据结构基础内容", u_mid_a)
        await store.append_turn(
            "web-study",
            "压缩后新标题：红黑树旋转推导",
            "好的。",
            created_at="2026-12-10T08:20:00+00:00",
        )
        after_compact = await store.list_sessions(
            limit=50,
            include_exact=exact,
            include_prefixes=prefixes,
        )
        study_entry = next(r for r in after_compact if r["chat_id"] == "web-study")
        assert study_entry["title"] == "压缩后新标题：红黑树旋转推导"


# 验证纯网页模式（未注册 Telegram/CLI 通道）下 GET /api/sessions 零泄漏且每条会话点击 /api/history 均返回 200
async def test_web_api_sessions_excludes_unregistered_channels_under_load(tmp_path: Path) -> None:
    app = await build_app(data_root=tmp_path / "data")
    runtime = AssistantRuntime(
        app,
        scheduler_interval=60.0,
        watch_interval=0.0,
        start_scheduler=False,
        start_watchman=False,
        start_idle_consolidator=False,
    )
    web = WebChannel(runtime, host="127.0.0.1", port=8765, serve_http=False)
    runtime.register_channel(web)
    try:
        # 故意不注册 TelegramChannel 或 CLIChannel，向 SQLite 写入 55 个外部/终端会话和 2 个网页会话
        await app.state.append_turn("web", "网页主会话", "主会话答复", created_at="2026-12-01T08:00:00+00:00")
        await app.state.append_turn("web-plan", "网页计划会话", "计划答复", created_at="2026-12-01T09:00:00+00:00")
        await app.state.append_turn("web- ", "空白尾缀脏会话", "脏答复", created_at="2026-12-10T09:00:00+00:00")
        for tricky_cid in (
            "web-",
            "web_evil",
            "default-evil",
            "web2",
            "WEB",
            "web-\t",
            "web-\n",
            "web-\r",
            "web-\x0b",
            "web-\x0c",
            "web-\u00a0",
            "web-\u3000",
            "web-a\t",
            "web-a\n",
        ):
            await app.state.append_turn(tricky_cid, f"边界探针 {tricky_cid!r}", "忽略", created_at="2026-12-10T09:30:00+00:00")
        # 55 条制表符尾缀脏会话（时间更新）绝不能在 SQL LIMIT 50 之前占满名额挤出合法网页会话
        for idx in range(55):
            await app.state.append_turn(
                f"web-tab-{idx}\t",
                f"制表符尾缀脏会话 {idx}",
                "忽略",
                created_at=f"2026-12-10T10:{idx:02d}:00+00:00",
            )
        await app.state.append_turn("cli", "终端私聊", "终端回复", created_at="2026-12-10T10:59:00+00:00")
        for idx in range(55):
            await app.state.append_turn(
                f"telegram:{88000 + idx}",
                f"未注册 TG 会话 {idx}",
                "TG 回复",
                created_at=f"2026-12-10T11:{idx:02d}:00+00:00",
            )

        transport = httpx.ASGITransport(app=web.asgi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            resp = await client.get("/api/sessions?limit=50")
            assert resp.status_code == 200
            sessions = resp.json()["sessions"]
            assert [s["chat_id"] for s in sessions] == ["web-plan", "web"]
            # 每条返回会话点击 /api/history 都必须 200（彻底杜绝 403 白屏）
            for item in sessions:
                r_hist = await client.get("/api/history", params={"chat_id": item["chat_id"]})
                assert r_hist.status_code == 200
    finally:
        await runtime.aclose(timeout=3.0)


# 验证 StateStore.list_messages_page 与 GET /api/history 跨 compacted_until_id 分页、精确边界、limit 夹紧与 400 参数校验
async def test_history_pagination_traverses_compacted_until_id_and_validates_params(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = await build_app(data_root=tmp_path / "data")
    runtime = AssistantRuntime(
        app,
        scheduler_interval=60.0,
        watch_interval=0.0,
        start_scheduler=False,
        start_watchman=False,
        start_idle_consolidator=False,
    )
    web = WebChannel(runtime, host="127.0.0.1", port=8765, serve_http=False)
    runtime.register_channel(web)
    try:
        # 写入 55 轮（共 110 条消息），并在第 40 条设置压缩游标与摘要，同时在压缩前后都附带持久化轨迹
        all_ids: list[int] = []
        for turn_idx in range(1, 56):
            u_id, a_id = await app.state.append_turn(
                "web",
                f"第 {turn_idx} 轮问题",
                f"第 {turn_idx} 轮答复",
                created_at=f"2026-12-08T08:{turn_idx // 60:02d}:{turn_idx % 60:02d}+00:00",
                trace={
                    "model": "page-model",
                    "llm_calls": 1,
                    "prompt_tokens": 100 + turn_idx,
                    "cached_tokens": 50,
                    "completion_tokens": 20,
                    "total_ms": 80.0,
                    "llm_ms": 80.0,
                    "tool_ms": 0.0,
                    "tool_calls": [],
                },
            )
            all_ids.extend((u_id, a_id))
        assert len(all_ids) == 110
        compacted_cursor = all_ids[39]  # 第 40 条消息（第 20 轮 assistant）
        await app.state.save_compaction("web", "早期前 20 轮讨论了系统设计与存储引擎。", compacted_cursor)

        # 1) 直接验证 StateStore.list_messages_page 精确分页、整除边界与非法 before_id 拒绝
        p_latest, has_more_latest = await app.state.list_messages_page("web", limit=110)
        assert len(p_latest) == 110 and has_more_latest is False
        assert [int(str(m["id"])) for m in p_latest] == all_ids

        p_empty, has_more_empty = await app.state.list_messages_page("web", before_id=all_ids[0], limit=10)
        assert p_empty == [] and has_more_empty is False
        assert await app.state.list_messages_page("web", limit=0) == ([], False)
        assert await app.state.list_messages_page("web", limit=True) == ([], False)
        for bad_before in (0, -1, True, False, (1 << 63)):
            with pytest.raises(ValueError, match="before_id"):
                await app.state.list_messages_page("web", before_id=bad_before, limit=10)

        # 2) 验证 GET /api/history 翻页穿越 compacted_until_id、零重复零漏项且每页单次批量查 trace
        trace_calls: list[list[int]] = []
        orig_get_traces = app.state.get_turn_traces

        # 监听 get_turn_traces 调用次数，验证分页请求仍保持每页单次批量查询
        async def _spy_get_traces(message_ids: Sequence[int]) -> dict[int, dict[str, object]]:
            trace_calls.append([int(x) for x in message_ids])
            return await orig_get_traces(message_ids)

        monkeypatch.setattr(app.state, "get_turn_traces", _spy_get_traces)

        transport = httpx.ASGITransport(app=web.asgi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            # 非法查询参数必须严格返回 400
            for bad_query in (
                "chat_id=web&before_id=0",
                "chat_id=web&before_id=-5",
                "chat_id=web&before_id=abc",
                "chat_id=web&before_id=true",
                "chat_id=web&before_id=1.5",
                "chat_id=web&before_id=9223372036854775808",
                "chat_id=web&before_id=99999999999999999999999999999",
                "chat_id=web&limit=0",
                "chat_id=web&limit=-3",
                "chat_id=web&limit=xyz",
                "chat_id=web&limit=true",
            ):
                r_bad = await client.get(f"/api/history?{bad_query}")
                assert r_bad.status_code == 400, f"非法参数应返回 400：{bad_query}"

            # 跨通道会话依旧 403
            assert (await client.get("/api/history?chat_id=cli")).status_code == 403
            assert (await client.get("/api/history?chat_id=telegram:123")).status_code == 403

            # 第 1 页（默认 limit=40）：最新 40 条（71..110）
            r1 = await client.get("/api/history?chat_id=web")
            assert r1.status_code == 200
            d1 = r1.json()
            assert d1["chat_id"] == "web"
            assert d1["summary"] == "早期前 20 轮讨论了系统设计与存储引擎。"
            assert d1["compacted_until_id"] == compacted_cursor
            assert d1["has_more"] is True
            assert d1["next_before_id"] == all_ids[70]
            assert [int(m["id"]) for m in d1["messages"]] == all_ids[70:]
            assert d1["messages"][-1]["trace"]["model"] == "page-model"

            # 第 2 页（before_id=71, limit=40）：31..70，完整穿越 compacted_until_id=40！
            r2 = await client.get(f"/api/history?chat_id=web&before_id={d1['next_before_id']}&limit=40")
            assert r2.status_code == 200
            d2 = r2.json()
            assert d2["has_more"] is True
            assert d2["next_before_id"] == all_ids[30]
            assert d2["compacted_until_id"] == compacted_cursor
            assert [int(m["id"]) for m in d2["messages"]] == all_ids[30:70]
            # 压缩游标之前的历史助手消息同样恢复 trace
            compacted_assistant = next(m for m in d2["messages"] if int(m["id"]) == compacted_cursor)
            assert compacted_assistant["trace"]["model"] == "page-model"

            # 第 3 页（before_id=31, limit=40）：1..30，到达起点 has_more=False, next_before_id=None
            r3 = await client.get(f"/api/history?chat_id=web&before_id={d2['next_before_id']}&limit=40")
            assert r3.status_code == 200
            d3 = r3.json()
            assert d3["has_more"] is False
            assert d3["next_before_id"] is None
            assert [int(m["id"]) for m in d3["messages"]] == all_ids[:30]

            # 合并 3 页精确等于全部 110 条消息（零缺口、零重复）
            combined_ids = [int(m["id"]) for m in (d3["messages"] + d2["messages"] + d1["messages"])]
            assert combined_ids == all_ids
            assert len(trace_calls) == 3

            # limit 超 100 自动夹紧为 100
            r_clamped = await client.get("/api/history?chat_id=web&limit=500")
            assert r_clamped.status_code == 200
            d_clamped = r_clamped.json()
            assert len(d_clamped["messages"]) == 100
            assert d_clamped["has_more"] is True
            assert d_clamped["next_before_id"] == all_ids[10]
    finally:
        await runtime.aclose(timeout=3.0)


# 验证 turn_traces.outbound_files_json 旧库自动迁移、路径安全校验、上限截断与损坏 JSON fail-open 容错
async def test_turn_traces_outbound_files_legacy_migration_validation_and_corrupt_tolerance(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "legacy_turn_traces.sqlite3"
    raw = sqlite3.connect(db_path)
    try:
        # 构造缺少 outbound_files_json 列的旧版 turn_traces 表并插入一条历史轨迹
        raw.executescript(
            """
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT 'chat'
            );
            CREATE TABLE turn_traces (
                message_id INTEGER PRIMARY KEY,
                chat_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                model TEXT NOT NULL DEFAULT '',
                llm_calls INTEGER NOT NULL DEFAULT 0,
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                cached_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                prefix_reuse_rate REAL,
                total_ms REAL NOT NULL DEFAULT 0.0,
                ttft_ms REAL,
                llm_ms REAL NOT NULL DEFAULT 0.0,
                tool_ms REAL NOT NULL DEFAULT 0.0,
                tool_calls_count INTEGER NOT NULL DEFAULT 0,
                tool_errors_count INTEGER NOT NULL DEFAULT 0,
                tool_calls_json TEXT NOT NULL DEFAULT '[]'
            );
            INSERT INTO messages(id, chat_id, role, content, created_at, source)
            VALUES (1, 'web', 'user', '旧问题', '2026-12-01T00:00:00+00:00', 'chat');
            INSERT INTO messages(id, chat_id, role, content, created_at, source)
            VALUES (2, 'web', 'assistant', '旧答复', '2026-12-01T00:00:01+00:00', 'chat');
            INSERT INTO turn_traces(
                message_id, chat_id, created_at, model, llm_calls,
                prompt_tokens, cached_tokens, completion_tokens,
                total_ms, llm_ms, tool_ms, tool_calls_count, tool_errors_count, tool_calls_json
            ) VALUES (
                2, 'web', '2026-12-01T00:00:01+00:00', 'legacy-model', 1,
                100, 0, 20, 50.0, 50.0, 0.0, 0, 0, '[]'
            );
            """
        )
        raw.commit()
    finally:
        raw.close()

    async with await StateStore.open(db_path) as store:
        # 1) 旧库自动补齐 outbound_files_json 列，历史行默认读出 files=[]
        async with store.conn.execute("PRAGMA table_info(turn_traces)") as cur:
            cols = {str(row["name"]) for row in await cur.fetchall()}
        assert "outbound_files_json" in cols
        legacy_trace = (await store.get_turn_traces([2]))[2]
        assert legacy_trace["files"] == []

        # 2) 非法相对路径、类型错误、负/布尔字节数一律拒绝且零脏写
        for bad_file in (
            {"rel_path": "../secret.env", "filename": "secret.env", "kind": "file", "size_bytes": 10},
            {"rel_path": "/etc/passwd", "filename": "passwd", "kind": "file", "size_bytes": 10},
            {"rel_path": "sub\\win.txt", "filename": "win.txt", "kind": "file", "size_bytes": 10},
            {"rel_path": "C:drive.txt", "filename": "drive.txt", "kind": "file", "size_bytes": 10},
            {"rel_path": "javascript:alert(1)", "filename": "xss.html", "kind": "file", "size_bytes": 10},
            {"rel_path": "bad\nline.txt", "filename": "line.txt", "kind": "file", "size_bytes": 10},
            {"rel_path": "ok.txt", "filename": "ok.txt", "kind": "file", "size_bytes": -1},
            {"rel_path": "ok.txt", "filename": "ok.txt", "kind": "file", "size_bytes": True},
        ):
            with pytest.raises(ValueError):
                await store.append_turn(
                    "web",
                    "非法文件测试",
                    "不应写入",
                    trace={"model": "m", "files": [bad_file]},
                )
        assert await store.count_messages("web") == 2

        # 3) 超 16 个文件自动截断至 16，并兼容 mime_type 输入归一化为 media_type
        many_files = [
            {
                "rel_path": f"reports/item_{idx}.txt",
                "filename": f"item_{idx}.txt",
                "kind": "image" if idx == 0 else "file",
                "size_bytes": 128 + idx,
                "mime_type": "image/png" if idx == 0 else "text/plain",
                "caption": f"说明 {idx}",
            }
            for idx in range(20)
        ]
        _, aid_many = await store.append_turn(
            "web",
            "发一堆文件",
            "已发送",
            trace={"model": "m-files", "llm_calls": 1, "files": many_files},
        )
        saved_trace = (await store.get_turn_traces([aid_many]))[aid_many]
        saved_files = saved_trace["files"]
        assert isinstance(saved_files, list) and len(saved_files) == 16
        assert saved_files[0] == {
            "rel_path": "reports/item_0.txt",
            "filename": "item_0.txt",
            "kind": "image",
            "media_type": "image/png",
            "size_bytes": 128,
            "caption": "说明 0",
        }

        # 4) 损坏 JSON 与人工篡改的非法路径在读路径 fail-open 容错不崩溃
        async with store.conn.execute(
            "UPDATE turn_traces SET outbound_files_json = ? WHERE message_id = ?",
            ("{corrupt_json", aid_many),
        ):
            pass
        assert (await store.get_turn_traces([aid_many]))[aid_many]["files"] == []

        tampered = json.dumps(
            [
                {"rel_path": "../escape.txt", "filename": "escape.txt", "kind": "file", "size_bytes": 1},
                {"rel_path": "safe/ok.pdf", "filename": "ok.pdf", "kind": "file", "size_bytes": 42, "media_type": "application/pdf"},
            ]
        )
        async with store.conn.execute(
            "UPDATE turn_traces SET outbound_files_json = ? WHERE message_id = ?",
            (tampered, aid_many),
        ):
            pass
        recovered = (await store.get_turn_traces([aid_many]))[aid_many]["files"]
        assert isinstance(recovered, list) and len(recovered) == 1
        assert recovered[0]["rel_path"] == "safe/ok.pdf"


# 验证真实 send_file 工具回合落盘、凭据脱敏、重启后 /api/history 卡片回放以及 /api/usage 外部通道文件隐私剥离
async def test_send_file_persistence_end_to_end_history_replay_and_usage_privacy(tmp_path: Path) -> None:
    # 1) 验证 _build_persisted_turn_trace 脱敏与 16 文件上限
    secret_val = "sk-live-filecaptionsecret998877"
    redactor = SecretRedactor(extra_secrets=(secret_val,))
    built = _build_persisted_turn_trace(
        model="m-test",
        cache_summary={"llm_calls": 1, "prompt_tokens": 100, "cached_tokens": 0, "completion_tokens": 10},
        traces=[],
        outbound_files=tuple(
            OutboundFile(
                rel_path=f"out/f_{i}.txt",
                filename=f"f_{i}.txt",
                kind="file",
                media_type="text/plain",
                size_bytes=50 + i,
                caption=f"包含密钥 {secret_val}" if i == 0 else "",
            )
            for i in range(18)
        ),
        total_ms=25.0,
        ttft_ms=5.0,
        llm_ms=20.0,
        tool_ms=5.0,
        redactor=redactor,
    )
    built_files = built["files"]
    assert isinstance(built_files, list) and len(built_files) == 16
    assert secret_val not in str(built_files[0]["caption"])

    # 2) 真实 AssistantApp + send_file 工具回合 -> 重启 AssistantApp -> GET /api/history 完整还原文件卡片
    data_root = tmp_path / "data"
    ws_dir = data_root / "workspace"
    (ws_dir / "reports").mkdir(parents=True, exist_ok=True)
    (ws_dir / "reports" / "q4_summary.txt").write_text("Q4 营收总结数据\n", encoding="utf-8")
    # 写入合法 1x1 PNG 文件头，验证 kind="image" 识别
    png_bytes = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\x0f\x00"
        b"\x00\x01\x01\x00\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    (ws_dir / "reports" / "chart.png").write_bytes(png_bytes)

    llm = _SendFileStubLLM(
        [
            ("reports/q4_summary.txt", f"财务报告（绝不能泄漏 {secret_val}）"),
            ("reports/chart.png", "趋势图"),
        ]
    )
    app1 = await build_app(data_root=data_root, llm=llm)
    app1.bus.redactor.register_supplier(lambda: (secret_val,))
    rt1 = AssistantRuntime(
        app1,
        scheduler_interval=60.0,
        watch_interval=0.0,
        start_scheduler=False,
        start_watchman=False,
        start_idle_consolidator=False,
    )
    web1 = WebChannel(rt1, host="127.0.0.1", port=8765, serve_http=False)
    rt1.register_channel(web1)
    try:
        transport1 = httpx.ASGITransport(app=web1.asgi_app)
        async with httpx.AsyncClient(transport=transport1, base_url="http://127.0.0.1:8765") as client1:
            r_chat = await client1.post(
                "/api/chat",
                json={"chat_id": "web", "message": "把 Q4 报告和图表发给我"},
            )
            assert r_chat.status_code == 200
            chat_data = r_chat.json()
            assert len(chat_data["files"]) == 2
        # 同时写入一条外部 telegram 会话含文件轨迹，用于校验 /api/usage 跨通道隐私剥离
        await app1.state.append_turn(
            "telegram:556677",
            "外部提问",
            "外部答复",
            trace={
                "model": "stub-file-model",
                "llm_calls": 1,
                "prompt_tokens": 100,
                "cached_tokens": 0,
                "completion_tokens": 20,
                "total_ms": 10.0,
                "llm_ms": 10.0,
                "tool_ms": 0.0,
                "tool_calls": [],
                "files": [
                    {
                        "rel_path": "private/tg_secret_doc.pdf",
                        "filename": "tg_secret_doc.pdf",
                        "kind": "file",
                        "media_type": "application/pdf",
                        "size_bytes": 999,
                        "caption": "TG_SECRET_FILE_CAPTION",
                    }
                ],
            },
        )
    finally:
        await rt1.aclose(timeout=3.0)

    # 重启全新实例：验证 /api/history 还原两张文件卡片且密钥已脱敏、/api/usage 剥离外部通道文件元数据
    app2 = await build_app(data_root=data_root)
    rt2 = AssistantRuntime(
        app2,
        scheduler_interval=60.0,
        watch_interval=0.0,
        start_scheduler=False,
        start_watchman=False,
        start_idle_consolidator=False,
    )
    web2 = WebChannel(rt2, host="127.0.0.1", port=8765, serve_http=False)
    rt2.register_channel(web2)
    try:
        transport2 = httpx.ASGITransport(app=web2.asgi_app)
        async with httpx.AsyncClient(transport=transport2, base_url="http://127.0.0.1:8765") as client2:
            r_hist = await client2.get("/api/history?chat_id=web")
            assert r_hist.status_code == 200
            hist_msgs = r_hist.json()["messages"]
            assistant_msg = next(m for m in hist_msgs if m["role"] == "assistant")
            replayed_files = assistant_msg["trace"]["files"]
            assert len(replayed_files) == 2
            assert replayed_files[0]["rel_path"] == "reports/q4_summary.txt"
            assert replayed_files[0]["filename"] == "q4_summary.txt"
            assert replayed_files[0]["kind"] == "file"
            assert replayed_files[0]["size_bytes"] > 0
            assert secret_val not in str(replayed_files[0]["caption"])
            assert replayed_files[1]["rel_path"] == "reports/chart.png"
            assert replayed_files[1]["kind"] == "image"
            assert replayed_files[1]["media_type"] == "image/png"

            r_usage = await client2.get("/api/usage")
            assert r_usage.status_code == 200
            usage_text = r_usage.text
            assert "tg_secret_doc.pdf" not in usage_text
            assert "TG_SECRET_FILE_CAPTION" not in usage_text
            ext_trace = next(item for item in r_usage.json()["recent"] if item["channel_scope"] == "external")
            assert ext_trace["files"] == []
            local_trace = next(item for item in r_usage.json()["recent"] if item["channel_scope"] == "local")
            assert len(local_trace["files"]) == 2
    finally:
        await rt2.aclose(timeout=3.0)
