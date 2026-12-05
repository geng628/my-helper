"""消息溯源（source=chat/proactive）、主动消息记忆隔离与首条主动消息交替协议测试。"""
from __future__ import annotations

import sqlite3
from datetime import date
from pathlib import Path

import pytest

from personal_assistant.agent.tools import ToolRegistry
from personal_assistant.ai import AssistantMessage, UserMessage
from personal_assistant.ai.providers.anthropic_messages import _serialize_messages as anthropic_serialize
from personal_assistant.ai.providers.google_genai import _serialize_contents as google_serialize
from personal_assistant.assistant.common import format_message_transcript
from personal_assistant.assistant.consolidator import ConsolidationPolicy, MemoryConsolidator
from personal_assistant.assistant.context import ContextAssembler, select_chunked_history
from personal_assistant.assistant.db import StateStore
from personal_assistant.assistant.memory import MemoryStore


# 验证旧版无 source 列的 SQLite 数据库可幂等迁移，且历史消息默认回填为 source=chat
def test_legacy_db_migrates_message_source_idempotently(tmp_path: Path) -> None:
    db_path = tmp_path / "sessions.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            chat_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "INSERT INTO messages (chat_id, role, content, created_at) VALUES (?, ?, ?, ?)",
        ("c1", "user", "你好", "2026-12-01T08:00:00+00:00"),
    )
    conn.execute(
        "INSERT INTO messages (chat_id, role, content, created_at) VALUES (?, ?, ?, ?)",
        ("c1", "assistant", "你好呀", "2026-12-01T08:00:01+00:00"),
    )
    conn.commit()
    conn.close()

    store = StateStore(db_path)
    try:
        msgs = store.active_messages("c1")
        assert len(msgs) == 2
        assert [m["source"] for m in msgs] == ["chat", "chat"]
    finally:
        store.close()

    # 第二次打开同一库必须幂等无异常
    store2 = StateStore(db_path)
    try:
        assert [m["source"] for m in store2.active_messages("c1")] == ["chat", "chat"]
    finally:
        store2.close()


# 验证主动消息写入、非法 source/空文本校验、被动对话过滤与 user_replied 精确计算
def test_proactive_message_queries_and_user_replied_tracking(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "sessions.db")
    try:
        with pytest.raises(ValueError, match="source"):
            store.append_message("c1", "assistant", "bad", source="invalid")
        with pytest.raises(ValueError, match="主动消息"):
            store.append_proactive_message("c1", "   ")

        p1 = store.append_proactive_message(
            "c1", "提醒 1：版本发布了", created_at="2026-12-01T09:00:00+00:00"
        )
        p2 = store.append_proactive_message(
            "c1", "提醒 2：卡片到期了", created_at="2026-12-02T09:00:00+00:00"
        )
        store.append_turn(
            "c1", "收到，先看卡片", "好的，第一题来了", created_at="2026-12-02T10:00:00+00:00"
        )
        p3 = store.append_proactive_message(
            "c1", "提醒 3：晚间复盘", created_at="2026-12-04T13:30:00+00:00"
        )
        p4 = store.append_proactive_message(
            "c2", "另一会话提醒", created_at="2026-12-04T14:00:00+00:00"
        )

        pro_c1 = store.recent_proactive_messages("c1")
        assert [m["id"] for m in pro_c1] == [p1, p2, p3]
        assert [m["user_replied"] for m in pro_c1] == [True, True, False]
        assert all(m["source"] == "proactive" for m in pro_c1)

        # since_iso 过滤生效且支持跨时区（+00:00 vs +08:00）按真实时刻比较而非字典序
        since = store.recent_proactive_messages("c1", since_iso="2026-12-02T00:00:00+00:00")
        assert [m["id"] for m in since] == [p2, p3]

        # 混合时区边界：2026-11-27T20:00:00+00:00 == 2026-11-28T04:00:00+08:00（晚于 +08:00 零点，应命中）
        # 且 2026-12-02T04:00:00+08:00 == 2026-12-01T20:00:00+00:00（早于 UTC 零点，应排除）
        tz_store = StateStore(tmp_path / "tz_sessions.db")
        try:
            p_utc = tz_store.append_proactive_message(
                "tz", "UTC 跨零点命中", created_at="2026-11-27T20:00:00+00:00"
            )
            p_sh = tz_store.append_proactive_message(
                "tz", "上海时间早于 UTC 零点", created_at="2026-12-02T04:00:00+08:00"
            )
            hit_sh = tz_store.recent_proactive_messages("tz", since_iso="2026-11-28T00:00:00+08:00")
            assert [m["id"] for m in hit_sh] == [p_utc, p_sh]
            hit_utc = tz_store.recent_proactive_messages("tz", since_iso="2026-12-02T00:00:00+00:00")
            assert hit_utc == []
            with pytest.raises(ValueError, match="since_iso"):
                tz_store.recent_proactive_messages("tz", since_iso="not-a-timestamp")
        finally:
            tz_store.close()

        # 跨会话查询包含 c1 与 c2 全部主动消息
        pro_all = store.recent_proactive_messages(None, limit=10)
        assert [m["id"] for m in pro_all] == [p1, p2, p3, p4]
        assert pro_all[-1]["user_replied"] is False

        # 被动对话现查绝不混入 proactive 消息
        passive = store.recent_passive_messages("c1", limit=20)
        assert [(m["role"], m["content"], m["source"]) for m in passive] == [
            ("user", "收到，先看卡片", "chat"),
            ("assistant", "好的，第一题来了", "chat"),
        ]

        # 转录格式化明确标注主动消息来源
        transcript = format_message_transcript(pro_c1[:1] + passive[:1])
        assert f"[助手·主动 #{p1}] 提醒 1：版本发布了" in transcript
        assert "[用户 #" in transcript
    finally:
        store.close()


# 验证未接话主动消息绝不触发记忆沉淀，尾部未接话主动消息保留至用户接话后再随上下文一并沉淀
def test_consolidator_ignores_unanswered_proactive_until_user_replies(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "sessions.db")
    memory = MemoryStore(tmp_path / "data")
    try:
        from personal_assistant.ai import NoopModelClient

        consolidator = MemoryConsolidator(
            store,
            memory,
            NoopModelClient(),
            policy=ConsolidationPolicy(
                max_unconsolidated_messages=4,
                min_idle_messages=2,
                keep_recent_messages=0,
                min_batch_messages=2,
            ),
        )

        # 纯未接话主动消息：即便堆积 6 条也不触发沉淀
        for i in range(6):
            store.append_proactive_message("c1", f"主动推送 {i}")
        assert consolidator.select_batch("c1") is None
        assert consolidator.select_batch("c1", is_idle=True) is None
        assert consolidator.select_batch("c1", force=True) is None

        # 正常聊天后追加一条未接话主动消息：沉淀批次截断至最后一条 chat 消息，不吞掉尾部未接话主动消息
        store2 = StateStore(tmp_path / "sessions2.db")
        try:
            c2 = MemoryConsolidator(
                store2,
                memory,
                NoopModelClient(),
                policy=ConsolidationPolicy(
                    max_unconsolidated_messages=4,
                    min_idle_messages=2,
                    keep_recent_messages=0,
                    min_batch_messages=2,
                ),
            )
            u1, a1 = store2.append_turn("c2", "我喜欢 Rust", "记住了")
            p1 = store2.append_proactive_message("c2", "Rust 1.90 发布了")

            batch1 = c2.select_batch("c2", force=True)
            assert batch1 is not None
            assert [m["id"] for m in batch1] == [u1, a1]

            # 推进沉淀游标到 a1，再由用户接话回复 p1：下一批携带 p1 + 用户回复完整语境
            store2.advance_consolidation_cursor("c2", a1)
            assert c2.select_batch("c2", force=True) is None

            u2, a2 = store2.append_turn("c2", "好，帮我关注这个版本", "已记下")
            batch2 = c2.select_batch("c2", force=True)
            assert batch2 is not None
            assert [m["id"] for m in batch2] == [p1, u2, a2]
        finally:
            store2.close()

        # 场景 3：默认 keep_recent_messages=2 下，14 条主动推送 + 1 轮用户对话绝不产出纯主动批次
        store3 = StateStore(tmp_path / "sessions3.db")
        try:
            c3 = MemoryConsolidator(
                store3,
                memory,
                NoopModelClient(),
                policy=ConsolidationPolicy(
                    max_unconsolidated_messages=16,
                    keep_recent_messages=2,
                    min_batch_messages=4,
                    max_batch_messages=24,
                ),
            )
            for i in range(14):
                store3.append_proactive_message("c3", f"前置主动 {i}")
            store3.append_turn("c3", "最新提问", "最新回复")
            assert c3.select_batch("c3") is None
        finally:
            store3.close()

        # 场景 4：keep_recent_messages=2 时，绝不把 p15 从紧随其后的用户回复 u16 劈开提前吞掉
        store4 = StateStore(tmp_path / "sessions4.db")
        try:
            c4 = MemoryConsolidator(
                store4,
                memory,
                NoopModelClient(),
                policy=ConsolidationPolicy(
                    max_unconsolidated_messages=16,
                    keep_recent_messages=2,
                    min_batch_messages=4,
                    max_batch_messages=24,
                ),
            )
            normal_ids: list[int] = []
            for i in range(7):
                uid, aid = store4.append_turn("c4", f"普通问 {i}", f"普通答 {i}")
                normal_ids.extend([uid, aid])
            p15 = store4.append_proactive_message("c4", "主动推送 15")
            store4.append_turn("c4", "回复主动推送 15", "收到")
            batch4 = c4.select_batch("c4")
            assert batch4 is not None
            assert [m["id"] for m in batch4] == normal_ids
            assert p15 not in [m["id"] for m in batch4]
        finally:
            store4.close()

        # 场景 5：超过 max_batch_messages 的旧前置主动消息后跟真实用户对话时不发生游标活锁
        store5 = StateStore(tmp_path / "sessions5.db")
        try:
            c5 = MemoryConsolidator(
                store5,
                memory,
                NoopModelClient(),
                policy=ConsolidationPolicy(
                    min_idle_messages=2,
                    max_batch_messages=8,
                ),
            )
            pro_ids = [store5.append_proactive_message("c5", f"堆积主动 {i}") for i in range(12)]
            u_end, a_end = store5.append_turn("c5", "终于回了一句", "太好了")
            batch5 = c5.select_batch("c5", force=True)
            assert batch5 is not None
            assert [m["id"] for m in batch5] == [pro_ids[-2], pro_ids[-1], u_end, a_end]
        finally:
            store5.close()
    finally:
        store.close()


# 验证会话首条消息为主动推送时，历史裁剪不误删且组装结果满足 Anthropic/Google 严格 user 开头交替协议
def test_context_assembler_preserves_leading_proactive_with_strict_alternation(tmp_path: Path) -> None:
    memory = MemoryStore(tmp_path / "data")
    assembler = ContextAssembler(memory)
    history = [
        {
            "id": 1,
            "chat_id": "tg:1",
            "role": "assistant",
            "content": "你有 2 张复习卡片到期了",
            "created_at": "2026-12-05T01:00:00+00:00",
            "source": "proactive",
        },
        {
            "id": 2,
            "chat_id": "tg:1",
            "role": "assistant",
            "content": "另外 GitHub 有个新 Release",
            "created_at": "2026-12-05T02:00:00+00:00",
            "source": "proactive",
        },
    ]

    selected, floor_id = select_chunked_history(history, floor_id=0)
    assert [m["id"] for m in selected] == [1, 2]
    assert floor_id == 0

    ctx = assembler.assemble(
        system_prompt="你是助手",
        summary_text="",
        history=selected,
        user_text="先考我第一张卡片",
        registry=ToolRegistry(),
        today=date(2026, 12, 5),
    )
    assert isinstance(ctx.messages[0], UserMessage)
    assert isinstance(ctx.messages[1], AssistantMessage)
    assert "复习卡片到期了" in ctx.messages[1].text
    assert "新 Release" in ctx.messages[1].text
    assert isinstance(ctx.messages[2], UserMessage)
    assert "先考我第一张卡片" in ctx.messages[2].content

    # 验证 Anthropic 与 Google 翻译器序列化后首条均为 user 且交替合法
    anth_wire = anthropic_serialize(ctx, None)
    assert [m["role"] for m in anth_wire] == ["user", "assistant", "user"]

    google_wire = google_serialize(ctx)
    assert [m["role"] for m in google_wire] == ["user", "model", "user"]
