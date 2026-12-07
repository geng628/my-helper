"""Day-1 读写彻底解耦核心不变量单元测试（Issue #119）：双独立游标、热聊 KV Cache 零击穿、高水位压缩降级、统一记忆信封与分离观测指标。"""
from __future__ import annotations

import json
import sqlite3
from collections.abc import AsyncIterator
from datetime import date
from pathlib import Path

import pytest

from personal_assistant.agent import TaskEvent
from personal_assistant.ai import (
    AssistantMessage,
    AssistantMessageEvent,
    CacheMonitor,
    Context,
    StreamDone,
    StreamOptions,
    TextDelta,
    TokenUsage,
    UserMessage,
)
from personal_assistant.assistant.compactor import (
    BackgroundCompactor,
    CompactionPolicy,
    SessionCompactor,
)
from personal_assistant.assistant.consolidator import (
    ConsolidationPolicy,
    MemoryConsolidator,
)
from personal_assistant.assistant.context import (
    ContextAssembler,
    build_deterministic_elision_notice,
)
from personal_assistant.assistant.db import StateStore
from personal_assistant.assistant.memory import MemoryStore
from personal_assistant.assistant.memory_lifecycle import (
    MemoryEnvelope,
    format_memory_bullet,
    format_raw_id_span,
    parse_memory_bullet,
    parse_raw_id_span,
)
from personal_assistant.assistant.prompts import format_compaction_summary
from plugins.telemetry import TelemetryConfig, TelemetryObserver


# 可录制请求并按队列或动态回调返回中立消息的异步测试模型（实现 ModelInvoker）
class _ScriptedLLM:
    # 初始化预设回复序列或动态回调函数
    def __init__(self, responder: list[str] | object) -> None:
        self._responder = responder
        self.requests: list[Context] = []
        self.last_usage: TokenUsage | None = None

    # 异步生成下一条响应并记录请求上下文
    async def complete(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AssistantMessage:
        del options
        self.requests.append(
            Context(
                system_prompt=context.system_prompt,
                messages=tuple(context.messages),
                tools=tuple(context.tools),
            )
        )
        if callable(self._responder):
            return self._responder(self, context)
        assert isinstance(self._responder, list)
        item = self._responder.pop(0)
        return AssistantMessage.from_text(str(item), stop_reason="stop", usage=self.last_usage)

    # 异步流式入口委派 complete 并产出标准 StreamDone 事件
    async def stream(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AsyncIterator[AssistantMessageEvent]:
        msg = await self.complete(context, options)
        if msg.text:
            yield TextDelta(content_index=0, text=msg.text, partial=msg)
        yield StreamDone(reason="stop", message=msg, usage=msg.usage or self.last_usage)

    # 异步关闭空操作
    async def aclose(self) -> None:
        return None


# 不变量 1：双独立游标（consolidated_until_id 与 compacted_until_id）、旧库自动迁移以及 [compact->consolidate] 与 [consolidate->compact] 顺序无关性
async def test_dual_independent_cursors_migration_and_order_independence(tmp_path: Path) -> None:
    # 1. 验证旧版 session_compactions（缺少 retry_failures / degraded 列）初始化时幂等自动迁移
    legacy_db = tmp_path / "legacy.sqlite3"
    conn = sqlite3.connect(legacy_db)
    try:
        conn.executescript(
            """
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE session_compactions (
                chat_id TEXT PRIMARY KEY,
                summary TEXT NOT NULL,
                compacted_until_id INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL
            );
            INSERT INTO session_compactions(chat_id, summary, compacted_until_id, updated_at)
            VALUES ('legacy-1', '历史旧摘要', 2, '2026-11-01T00:00:00Z');
            """
        )
        conn.commit()
    finally:
        conn.close()

    migrated = await StateStore.open(legacy_db)
    try:
        comp_legacy = await migrated.get_compaction("legacy-1")
        assert comp_legacy["summary"] == "历史旧摘要"
        assert comp_legacy["compacted_until_id"] == 2
        assert comp_legacy["retry_failures"] == 0
        assert comp_legacy["degraded"] is False
    finally:
        await migrated.close()

    # 2. 验证 advance_consolidation_cursor 与 save_compaction 互不覆盖、互不阻塞且单调递增
    store = await StateStore.open(tmp_path / "dual.sqlite3")
    try:
        for idx in range(3):
            await store.append_turn("s-dual", f"用户消息 {idx}", f"助手消息 {idx}")
        await store.save_compaction("s-dual", "压缩前情摘要", 2)
        assert (await store.get_compaction("s-dual"))["compacted_until_id"] == 2
        assert (await store.get_consolidation_cursor("s-dual"))["consolidated_until_id"] == 0

        # unconsolidated_messages 必须完全无视 compacted_until_id=2，仍返回全部 6 条原始消息
        uncons_all = await store.unconsolidated_messages("s-dual")
        assert [int(str(m["id"])) for m in uncons_all] == [1, 2, 3, 4, 5, 6]

        await store.advance_consolidation_cursor("s-dual", 4)
        assert (await store.get_consolidation_cursor("s-dual"))["consolidated_until_id"] == 4
        assert [int(str(m["id"])) for m in await store.unconsolidated_messages("s-dual")] == [5, 6]
        # 读路径游标与摘要纹丝不动
        assert (await store.get_compaction("s-dual"))["compacted_until_id"] == 2
        assert (await store.get_compaction("s-dual"))["summary"] == "压缩前情摘要"

        # 单调回退保护：较小游标不会覆盖较大游标
        await store.advance_consolidation_cursor("s-dual", 1)
        await store.save_compaction("s-dual", "更旧摘要", 1)
        assert (await store.get_consolidation_cursor("s-dual"))["consolidated_until_id"] == 4
        assert (await store.get_compaction("s-dual"))["compacted_until_id"] == 2
    finally:
        await store.close()

    # 3. 顺序无关性与“派生不作源”验证：[compact -> consolidate] 与 [consolidate -> compact] 在同一 raw_log 上产出一致记忆与摘要
    cons_json = json.dumps(
        {
            "memories": [
                {
                    "topic": "projects",
                    "title": "项目配置",
                    "index_summary": "网关与存储配置",
                    "operations": [{"op": "add", "text": "星河网关端口定为 8443。"}],
                }
            ]
        },
        ensure_ascii=False,
    )
    comp_json = json.dumps({"session_summary": "用户确定星河网关使用 8443 端口。"}, ensure_ascii=False)
    ref_day = date(2026, 12, 1)

    # 准备两份完全同源的 raw_log 环境
    async def _run_order(subdir: str, first: str) -> dict[str, object]:
        root = tmp_path / subdir
        st = await StateStore.open(root / "data" / "state" / "chat.sqlite3")
        mem = MemoryStore(root / "data")
        try:
            await st.append_turn("idem-1", "星河网关端口改成 8443", "已记录 8443 端口。")
            await st.append_turn("idem-1", "存储引擎继续用 SQLite", "收到。")
            await st.append_turn("idem-1", "今天先到这里", "好的。")
            cons_llm = _ScriptedLLM([cons_json])
            comp_llm = _ScriptedLLM([comp_json])
            consolidator = MemoryConsolidator(
                st,
                mem,
                cons_llm,
                policy=ConsolidationPolicy(
                    max_unconsolidated_messages=6,
                    keep_recent_messages=2,
                    min_batch_messages=4,
                ),
            )
            compactor = SessionCompactor(
                st,
                comp_llm,
                policy=CompactionPolicy(
                    max_active_messages=6,
                    keep_recent_messages=2,
                    min_batch_messages=4,
                ),
            )
            if first == "compact":
                await compactor.compact_once("idem-1")
                await consolidator.consolidate_once("idem-1", today=ref_day)
            else:
                await consolidator.consolidate_once("idem-1", today=ref_day)
                await compactor.compact_once("idem-1")

            cons_msg = cons_llm.requests[0].messages[0]
            assert isinstance(cons_msg, UserMessage)
            diag = await st.cursor_diagnostics("idem-1")
            return {
                "cons_prompt": cons_msg.content,
                "projects_md": (mem.memory_dir / "projects.md").read_text(encoding="utf-8"),
                "memory_md": mem.read_memory_index(),
                "compaction": await st.get_compaction("idem-1"),
                "consolidation": await st.get_consolidation_cursor("idem-1"),
                "diag": diag,
            }
        finally:
            await st.close()

    res_compact_first = await _run_order("order_a", "compact")
    res_consolidate_first = await _run_order("order_b", "consolidate")

    # 两种执行顺序喂给 MemoryConsolidator 的原始对话转录必须逐字节一致，且绝不含压缩摘要文本
    assert res_compact_first["cons_prompt"] == res_consolidate_first["cons_prompt"]
    assert "用户确定星河网关使用 8443 端口" not in str(res_compact_first["cons_prompt"])
    assert "[用户 #1]" in str(res_compact_first["cons_prompt"])
    assert res_compact_first["projects_md"] == res_consolidate_first["projects_md"]
    assert res_compact_first["memory_md"] == res_consolidate_first["memory_md"]
    comp_a = res_compact_first["compaction"]
    comp_b = res_consolidate_first["compaction"]
    cons_a = res_compact_first["consolidation"]
    assert isinstance(comp_a, dict) and isinstance(comp_b, dict) and isinstance(cons_a, dict)
    assert comp_a["summary"] == comp_b["summary"]
    assert cons_a["consolidated_until_id"] == 4
    assert comp_a["compacted_until_id"] == 4

    diag = res_compact_first["diag"]
    assert isinstance(diag, dict)
    assert diag["max_message_id"] == 6
    assert diag["overlap_messages"] == 4
    assert float(str(diag["overlap_ratio"])) == 1.0


# 不变量 2：热聊期后台沉淀写盘并推进写游标的同时零 prefix_breaks；短对话经空闲时钟触发或显式冲刷完成沉淀
async def test_hot_chat_kv_cache_isolation_and_mixed_write_triggers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    del monkeypatch
    from personal_assistant.assistant.app import AssistantApp

    # 1. 热聊期后台沉淀（写盘 + 推进 consolidated_until_id）期间保持 system_prompt 与 messages[] 前缀 100% 稳定（prefix_breaks == 0）
    fake_now = [1000.0]
    chat_llm = _ScriptedLLM(["答1", "答2", "答3"])
    cons_llm = _ScriptedLLM(
        [
            json.dumps(
                {
                    "memories": [
                        {
                            "topic": "preferences",
                            "title": "个人偏好",
                            "index_summary": "编辑器与语言偏好",
                            "operations": [{"op": "add", "text": "偏爱使用 Neovim 与纯标准库 Python。"}],
                        }
                    ]
                },
                ensure_ascii=False,
            )
        ]
    )
    app = await AssistantApp.create(
        data_root=tmp_path / "hot_data",
        llm=chat_llm,
        consolidator_llm=cons_llm,
        consolidation_policy=ConsolidationPolicy(
            max_unconsolidated_messages=4,
            keep_recent_messages=0,
            min_batch_messages=2,
        ),
        auto_compact=False,
        clock=lambda: fake_now[0],
        prompt_cache_ttl_seconds=300.0,
    )
    try:
        await app.chat("第一轮：我平时用 Neovim", chat_id="hot-kv")
        fake_now[0] += 10.0
        r2 = await app.chat("第二轮：我也喜欢纯标准库 Python", chat_id="hot-kv")
        assert r2["consolidation_scheduled"] is True
        await app.wait_for_consolidation(timeout=5.0)

        # 确认后台沉淀已完成写盘与游标推进
        assert "Neovim" in (app.memory.memory_dir / "preferences.md").read_text(encoding="utf-8")
        assert (await app.state.get_consolidation_cursor("hot-kv"))["consolidated_until_id"] == 4

        # 热聊期第 3 轮：system_prompt 与前两轮 messages[] 前缀必须逐字节完全一致，prefix_breaks == 0
        fake_now[0] += 15.0
        await app.chat("第三轮：继续聊聊", chat_id="hot-kv")
        req2, req3 = chat_llm.requests[1], chat_llm.requests[2]
        assert req3.system_prompt == req2.system_prompt
        assert req3.messages[: len(req2.messages)] == req2.messages
        summary = app.cache_monitor.summary(session_key="hot-kv")
        assert summary["prefix_breaks"] == 0
    finally:
        await app.aclose()

    # 2. 低于阈值短对话经可注入时钟的 flush_idle_consolidations() 触发空闲沉淀
    idle_clock = [500.0]
    idle_chat_llm = _ScriptedLLM(["已记住"])
    idle_cons_llm = _ScriptedLLM(
        [
            json.dumps(
                {
                    "memories": [
                        {
                            "topic": "facts",
                            "title": "事实备忘",
                            "index_summary": "宠物信息",
                            "operations": [{"op": "add", "text": "养了一只名叫布丁的柯基。"}],
                        }
                    ]
                },
                ensure_ascii=False,
            )
        ]
    )
    idle_app = await AssistantApp.create(
        data_root=tmp_path / "idle_data",
        llm=idle_chat_llm,
        consolidator_llm=idle_cons_llm,
        consolidation_policy=ConsolidationPolicy(
            max_unconsolidated_messages=20,
            idle_seconds=300.0,
            min_idle_messages=2,
            min_batch_messages=4,
        ),
        auto_compact=False,
        clock=lambda: idle_clock[0],
    )
    try:
        r_short = await idle_app.chat("我养了一只叫布丁的柯基", chat_id="idle-1")
        assert r_short["consolidation_scheduled"] is False
        assert await idle_app.flush_idle_consolidations() == []

        idle_clock[0] += 300.0
        flushed = await idle_app.flush_idle_consolidations()
        assert flushed == ["idle-1"]
        assert "布丁" in (idle_app.memory.memory_dir / "facts.md").read_text(encoding="utf-8")
        assert (await idle_app.state.get_consolidation_cursor("idle-1"))["consolidated_until_id"] == 2
    finally:
        await idle_app.aclose()

    # 3. 验证短对话在退出前通过 flush_consolidation 显式冲刷沉淀（无需达到消息条数阈值）
    flush_app = await AssistantApp.create(
        data_root=tmp_path / "flush_data",
        llm=_ScriptedLLM(["明白"]),
        consolidator_llm=_ScriptedLLM(
            [
                json.dumps(
                    {
                        "memories": [
                            {
                                "topic": "preferences",
                                "title": "个人偏好",
                                "index_summary": "饮品偏好",
                                "operations": [{"op": "add", "text": "每天早上喝美式咖啡。"}],
                            }
                        ]
                    },
                    ensure_ascii=False,
                )
            ]
        ),
        consolidation_policy=ConsolidationPolicy(
            max_unconsolidated_messages=20,
            min_idle_messages=2,
            min_batch_messages=4,
        ),
        auto_compact=False,
    )
    try:
        await flush_app.chat("我每天早上喝美式咖啡", chat_id="repl-short")
        assert await flush_app.flush_consolidation("repl-short") == ["repl-short"]
        assert "美式咖啡" in (tmp_path / "flush_data" / "memory" / "preferences.md").read_text(encoding="utf-8")
    finally:
        await flush_app.aclose()


# 不变量 3：高水位压缩失败预算退化（retry_budget=2 -> degraded=True）与零 LLM 确定性省略窗口兜底及 /refresh 恢复
async def test_compaction_retry_budget_degradation_and_deterministic_elision_fallback(tmp_path: Path) -> None:
    # 1. 验证 LLM 连续失败达到 retry_budget=2 时：冻结游标、degraded=True、阻止后续 select_batch，且 reset_compaction_degraded 清除降级状态
    comp_calls = [0]

    # 总是抛异常的故障模型（实现异步 ModelInvoker）
    def _failing_comp(_self: _ScriptedLLM, _ctx: Context) -> AssistantMessage:
        comp_calls[0] += 1
        raise RuntimeError("compactor upstream timeout")

    fail_comp_llm = _ScriptedLLM(_failing_comp)
    state = await StateStore.open(tmp_path / "degrade_data" / "state" / "chat.sqlite3")
    try:
        compactor = SessionCompactor(
            state,
            fail_comp_llm,
            policy=CompactionPolicy(
                max_active_messages=4,
                max_active_chars=10_000,
                keep_recent_messages=2,
                min_batch_messages=2,
                retry_budget=2,
            ),
        )
        bg_compactor = BackgroundCompactor(compactor)
        await state.append_turn("deg-1", "第一句", "回复1")
        await state.append_turn("deg-1", "第二句", "回复2")

        assert await bg_compactor.maybe_schedule("deg-1") is True
        await bg_compactor.wait(timeout=5.0)
        assert comp_calls[0] == 1
        comp_after_1 = await state.get_compaction("deg-1")
        assert comp_after_1["compacted_until_id"] == 0
        assert comp_after_1["retry_failures"] == 1
        assert comp_after_1["degraded"] is False

        # 手动重置后台退避计时后触发第 2 次失败，跨过 retry_budget=2 进入降级态
        bg_compactor._runner._failures.clear()  # noqa: SLF001
        assert await bg_compactor.maybe_schedule("deg-1") is True
        await bg_compactor.wait(timeout=5.0)
        assert comp_calls[0] == 2
        comp_after_2 = await state.get_compaction("deg-1")
        assert comp_after_2["compacted_until_id"] == 0
        assert comp_after_2["retry_failures"] == 2
        assert comp_after_2["degraded"] is True

        # 处于降级态后，select_batch 必须立即返回 None 且不再调用 compactor LLM
        assert await compactor.select_batch("deg-1") is None
        assert await bg_compactor.maybe_schedule("deg-1") is False
        assert comp_calls[0] == 2

        stats = await state.degraded_session_stats()
        assert float(str(stats["degraded_sessions_ratio"])) == 1.0

        # reset_compaction_degraded(chat_id) 清除 degraded=False 与 retry_failures=0，允许重新选批
        await state.reset_compaction_degraded("deg-1")
        comp_reset = await state.get_compaction("deg-1")
        assert comp_reset["degraded"] is False
        assert comp_reset["retry_failures"] == 0
        assert await compactor.select_batch("deg-1") is not None
        await bg_compactor.aclose()
    finally:
        await state.close()

    # 2. 验证确定性窗口省略仅引用持久化整数 id 消息，切块区间内逐字节稳定，并渲染进 <system-reminder>
    mixed_elided = [
        {"id": True, "role": "user", "content": "布尔脏 id"},
        {"id": "temp-1", "role": "user", "content": "未持久化字符串 id"},
        {"id": None, "role": "assistant", "content": "未持久化空 id"},
        {"id": 1, "role": "user", "content": "最早持久化问题"},
        {"id": 2, "role": "assistant", "content": "早期回答"},
        {"id": 5, "role": "user", "content": "最后被省略持久化问题"},
    ]
    notice_only_persisted = build_deterministic_elision_notice(mixed_elided)
    assert "raw#1-5" in notice_only_persisted
    assert "3 条已持久化消息" in notice_only_persisted
    assert "最早持久化问题" in notice_only_persisted
    assert "最后被省略持久化问题" in notice_only_persisted
    assert "未持久化" not in notice_only_persisted
    assert build_deterministic_elision_notice([{"id": None, "role": "user", "content": "x"}]) == ""

    rendered = format_compaction_summary("", elision_notice=notice_only_persisted)
    assert rendered.startswith("<system-reminder>\n")
    assert rendered.endswith("\n</system-reminder>")
    assert "【确定性降级窗口省略】" in rendered
    assert "raw#1-5" in rendered

    memory = MemoryStore(tmp_path / "ctx_data")
    assembler = ContextAssembler(memory)
    # 构造 64 条持久化消息触发 MAX_ADAPTIVE_HISTORY_MESSAGES=60 粘性切块，再追加 2 条仍处于同一切块窗口内
    active_64 = [
        {
            "id": idx + 1,
            "role": "user" if idx % 2 == 0 else "assistant",
            "content": f"msg-{idx + 1}",
            "created_at": "2026-12-01T10:00:00+08:00",
        }
        for idx in range(64)
    ]
    sel1, elision1 = assembler.select_history("ctx-deg", active_64)
    assert len(sel1) == 20
    assert sel1[0]["id"] == 45
    assert "raw#1-44" in elision1

    active_66 = active_64 + [
        {"id": 65, "role": "user", "content": "msg-65", "created_at": "2026-12-01T10:01:00+08:00"},
        {"id": 66, "role": "assistant", "content": "msg-66", "created_at": "2026-12-01T10:01:05+08:00"},
    ]
    sel2, elision2 = assembler.select_history("ctx-deg", active_66)
    assert len(sel2) == 22
    assert elision2 == elision1


# 不变量 4：统一记忆信封（raw_id 压缩/解析往返、版本演进 [v1]->[v2]、无旧值泄漏、归档替代链及新旧兼容解析）
def test_unified_memory_envelope_and_raw_span_roundtrip(tmp_path: Path) -> None:
    # 1. raw_id 区间压缩与往返解析
    assert format_raw_id_span([5, 1, 3, 2, 6, 3, 0, -4]) == "raw#1-3,5-6"
    assert format_raw_id_span([]) == ""
    assert parse_raw_id_span("raw#1-3,5-6") == (1, 2, 3, 5, 6)
    assert parse_raw_id_span("1-3, 5-6") == (1, 2, 3, 5, 6)
    assert parse_raw_id_span("") == ()

    # 2. add -> merge -> replace 全生命周期版本与 raw_id 溯源验证
    memory = MemoryStore(tmp_path / "env_data")
    day1 = date(2026, 11, 20)
    day2 = date(2026, 11, 21)
    day3 = date(2026, 11, 22)

    memory.apply_memory_operations(
        "projects",
        "项目配置",
        "核心服务端口",
        [{"op": "add", "text": "核心网关端口定为 8080。"}],
        today=day1,
        source_raw_ids=[1, 2, 3],
    )
    line_v1 = [
        ln for ln in (memory.memory_dir / "projects.md").read_text(encoding="utf-8").splitlines() if ln.startswith("- ")
    ][0]
    assert "- [2026-11-20] [v1] (src: raw#1-3) 核心网关端口定为 8080。" == line_v1

    memory.apply_memory_operations(
        "projects",
        "项目配置",
        "核心服务端口",
        [{"op": "merge", "old": "8080", "text": "启用 HTTP/2。"}],
        today=day2,
        source_raw_ids=[5, 6],
    )
    line_v2 = [
        ln for ln in (memory.memory_dir / "projects.md").read_text(encoding="utf-8").splitlines() if ln.startswith("- ")
    ][0]
    assert "[v2]" in line_v2
    assert "(src: raw#1-3,5-6)" in line_v2
    assert "8080" in line_v2 and "启用 HTTP/2" in line_v2

    memory.apply_memory_operations(
        "projects",
        "项目配置",
        "核心服务端口",
        [{"op": "replace", "old": "8080", "new": "核心网关端口升级为 9443。"}],
        today=day3,
        source_raw_ids=[7, 8],
    )
    active_text = (memory.memory_dir / "projects.md").read_text(encoding="utf-8")
    assert "8080" not in active_text
    assert "启用 HTTP/2" not in active_text
    assert "[v3]" in active_text
    assert "(supersedes: projects.md@v2)" in active_text
    assert "(src: raw#7-8)" in active_text

    archive_text = (memory.memory_dir / "archive" / "2026-11.md").read_text(encoding="utf-8")
    assert "from: projects.md@v2" in archive_text
    assert "-> superseded_by: projects.md@v3" in archive_text
    assert "8080" in archive_text

    # 2b. 直接 add -> replace 校验 [v1] -> [v2] 与 from: work.md@v1 -> superseded_by: work.md@v2
    memory.apply_memory_operations(
        "work",
        "工作记录",
        "团队人数",
        [{"op": "add", "text": "带领 12 名工程师。"}],
        today=day1,
        source_raw_ids=[9],
    )
    memory.apply_memory_operations(
        "work",
        "工作记录",
        "团队人数",
        [{"op": "replace", "old": "12 名工程师", "new": "带领 20 名工程师。"}],
        today=day2,
        source_raw_ids=[10],
    )
    work_active = (memory.memory_dir / "work.md").read_text(encoding="utf-8")
    assert "12 名工程师" not in work_active
    assert "[v2]" in work_active
    assert "(supersedes: work.md@v1)" in work_active
    archive_work = (memory.memory_dir / "archive" / "2026-11.md").read_text(encoding="utf-8")
    assert "from: work.md@v1" in archive_work
    assert "-> superseded_by: work.md@v2" in archive_work

    # 3. parse_memory_bullet 兼容新版信封行与无 [vN] 历史遗留行
    parsed_new = parse_memory_bullet(
        format_memory_bullet(
            "启用只读路由",
            day3,
            until_day=date(2026, 12, 31),
            version=2,
            supersedes="projects.md@v1",
            source_raw_ids=[1, 2, 3, 5, 6],
        )
    )
    assert parsed_new == MemoryEnvelope(
        effective_at="2026-11-22",
        version=2,
        body="启用只读路由",
        until="2026-12-31",
        supersedes="projects.md@v1",
        source_raw_ids=(1, 2, 3, 5, 6),
    )

    parsed_legacy = parse_memory_bullet("- [2026-11-19] 历史遗留纯文本记忆。")
    assert parsed_legacy == MemoryEnvelope(
        effective_at="2026-11-19",
        version=1,
        body="历史遗留纯文本记忆。",
        until=None,
        supersedes=None,
        source_raw_ids=(),
    )
    assert parse_memory_bullet("# 标题行") is None


# 不变量 5：读写分离指标——CacheMonitor.uncached_tokens_per_call 与 TelemetryObserver.background.by_kind
async def test_separated_read_write_metrics_cache_and_telemetry(tmp_path: Path) -> None:
    # 1. CacheMonitor.summary() 计算 uncached_tokens_per_call（含 cache_write_tokens）
    monitor = CacheMonitor()
    assert monitor.summary()["uncached_tokens_per_call"] is None
    monitor.record(
        "m1",
        "sys\nu1\n",
        TokenUsage(prompt_tokens=1000, cached_tokens=600, completion_tokens=20, cache_write_tokens=150),
    )
    monitor.record(
        "m1",
        "sys\nu1\na1\nu2\n",
        TokenUsage(prompt_tokens=1200, cached_tokens=900, completion_tokens=30, cache_write_tokens=50),
    )
    # uncached_input = (250 + 250) = 500; cache_write = (150 + 50) = 200 -> total 700 / 2 calls = 350.0
    assert monitor.summary()["uncached_tokens_per_call"] == 350.0

    # 2. TelemetryObserver.snapshot()["background"]["by_kind"] 严格区分 consolidation 与 compaction
    obs = TelemetryObserver(TelemetryConfig(max_sessions=8))
    obs.on_event(
        "s1",
        TaskEvent(
            kind="consolidation",
            duration_ms=42.0,
            usage=TokenUsage(prompt_tokens=100, cached_tokens=40, completion_tokens=15),
        ),
    )
    obs.on_event(
        "s1",
        TaskEvent(
            kind="compaction",
            duration_ms=18.5,
            usage=TokenUsage(prompt_tokens=200, cached_tokens=120, completion_tokens=25),
        ),
    )
    obs.on_event(
        "s1",
        TaskEvent(
            kind="compaction",
            duration_ms=5.0,
            error="RuntimeError: bad json",
        ),
    )
    snap = obs.snapshot()
    bg = snap["background"]
    assert isinstance(bg, dict)
    assert bg["runs"] == 3
    assert bg["failures"] == 1
    by_kind = bg["by_kind"]
    assert isinstance(by_kind, dict)
    cons_stats = by_kind["consolidation"]
    comp_stats = by_kind["compaction"]
    assert cons_stats["runs"] == 1
    assert cons_stats["failures"] == 0
    assert cons_stats["prompt_tokens"] == 100
    assert cons_stats["total_duration_ms"] == 42.0
    assert comp_stats["runs"] == 2
    assert comp_stats["failures"] == 1
    assert comp_stats["prompt_tokens"] == 200
    assert comp_stats["cached_tokens"] == 120
    assert comp_stats["completion_tokens"] == 25
    assert comp_stats["last_error"] == "RuntimeError: bad json"

    # 3. 通过纯异步 BackgroundConsolidator 与 BackgroundCompactor 同时调度，验证 TelemetryObserver 分账准确
    from personal_assistant.assistant.consolidator import BackgroundConsolidator

    cons_llm = _ScriptedLLM([json.dumps({"memories": []}, ensure_ascii=False)])
    comp_llm = _ScriptedLLM([json.dumps({"session_summary": "已完成两轮问答。"}, ensure_ascii=False)])
    cons_llm.last_usage = TokenUsage(prompt_tokens=80, cached_tokens=20, completion_tokens=10)
    comp_llm.last_usage = TokenUsage(prompt_tokens=150, cached_tokens=50, completion_tokens=20)
    e2e_obs = TelemetryObserver(TelemetryConfig(max_sessions=8))
    state = await StateStore.open(tmp_path / "e2e_metrics" / "state" / "chat.sqlite3")
    memory = MemoryStore(tmp_path / "e2e_metrics")
    try:
        await state.append_turn("e2e-m", "第一句", "答1")
        await state.append_turn("e2e-m", "第二句", "答2")
        bg_cons = BackgroundConsolidator(
            MemoryConsolidator(
                state,
                memory,
                cons_llm,
                policy=ConsolidationPolicy(
                    max_unconsolidated_messages=4,
                    keep_recent_messages=0,
                    min_batch_messages=2,
                ),
            ),
            on_event=e2e_obs.on_event,
        )
        bg_comp = BackgroundCompactor(
            SessionCompactor(
                state,
                comp_llm,
                policy=CompactionPolicy(
                    max_active_messages=4,
                    keep_recent_messages=2,
                    min_batch_messages=2,
                ),
            ),
            on_event=e2e_obs.on_event,
        )
        assert await bg_cons.maybe_schedule("e2e-m") is True
        assert await bg_comp.maybe_schedule("e2e-m") is True
        await bg_cons.wait(timeout=5.0)
        await bg_comp.wait(timeout=5.0)
        e2e_bg = e2e_obs.snapshot()["background"]
        assert isinstance(e2e_bg, dict)
        e2e_by_kind = e2e_bg["by_kind"]
        assert isinstance(e2e_by_kind, dict)
        assert e2e_by_kind["consolidation"]["runs"] == 1
        assert e2e_by_kind["consolidation"]["prompt_tokens"] == 80
        assert e2e_by_kind["compaction"]["runs"] == 1
        assert e2e_by_kind["compaction"]["prompt_tokens"] == 150
        await bg_cons.aclose()
        await bg_comp.aclose()
    finally:
        await state.close()


# 回归测试：SQLite 写竞争超时后全部写入口必须立即 rollback，绝不泄漏 in_transaction 或触发永久 SQLITE_BUSY_SNAPSHOT
async def test_state_store_write_contention_rolls_back_all_mutators_without_snapshot_poisoning(tmp_path: Path) -> None:
    db_path = tmp_path / "state" / "contention.db"
    store = await StateStore.open(db_path)
    ext = sqlite3.connect(db_path, isolation_level=None)
    try:
        # 先写入基线行，确保 reset_compaction_degraded 等 UPDATE 路径命中真实存在记录
        await store.append_message("s1", "user", "seed")
        await store.save_compaction("s1", "基线摘要", 1)
        async with store.conn.execute("PRAGMA busy_timeout=10"):
            pass

        mutators = [
            ("append_message", lambda: store.append_message("s1", "user", "blocked")),
            ("append_proactive_message", lambda: store.append_proactive_message("s1", "blocked-pro")),
            ("append_turn", lambda: store.append_turn("s1", "u-blocked", "a-blocked")),
            ("save_compaction", lambda: store.save_compaction("s1", "new-summary", 2)),
            ("record_compaction_failure", lambda: store.record_compaction_failure("s1", retry_budget=2)),
            ("reset_compaction_degraded", lambda: store.reset_compaction_degraded("s1")),
            ("advance_consolidation_cursor", lambda: store.advance_consolidation_cursor("s1", 2)),
        ]

        # 外部连接持有 BEGIN IMMEDIATE 写锁并提交新行，验证每个写入口失败后均不残留悬挂事务与 WAL 阻塞
        for idx, (label, fn) in enumerate(mutators, start=1):
            ext.execute("BEGIN IMMEDIATE")
            try:
                with pytest.raises(sqlite3.OperationalError):
                    await fn()
                assert store.conn.in_transaction is False, f"{label} 写失败后泄漏 in_transaction=True"
                ext.execute(
                    "INSERT INTO messages (chat_id, role, content, created_at, source) VALUES (?, ?, ?, ?, ?)",
                    ("s1", "user", f"ext-{idx}", "2026-12-06T10:00:00+00:00", "chat"),
                )
                ext.execute("COMMIT")
            except BaseException:
                if ext.in_transaction:
                    ext.execute("ROLLBACK")
                raise

            # 若前一次失败泄漏悬挂事务，此处会卡在陈旧快照、WAL busy=1 且后续写永久报 SQLITE_BUSY_SNAPSHOT
            assert store.conn.in_transaction is False, f"{label} 后连接仍滞留事务"
            assert await store.count_messages("s1") == 1 + idx * 2 - 1, f"{label} 后读取被陈旧快照阻塞"
            async with store.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)") as cur:
                ckpt = await cur.fetchone()
            assert ckpt is not None and int(ckpt[0]) == 0, f"{label} 后 WAL checkpoint busy={ckpt!r}"
            new_id = await store.append_message("s1", "assistant", f"after-{label}")
            assert new_id > 0
            assert store.conn.in_transaction is False
    finally:
        ext.close()
        await store.close()
