"""消息溯源（source=chat/proactive）、主动消息记忆隔离与首条主动消息交替协议测试。"""
from __future__ import annotations

import random
import sqlite3
from datetime import UTC, date, datetime, timedelta, timezone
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
async def test_legacy_db_migrates_message_source_idempotently(tmp_path: Path) -> None:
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

    store = await StateStore.open(db_path)
    try:
        msgs = await store.active_messages("c1")
        assert len(msgs) == 2
        assert [m["source"] for m in msgs] == ["chat", "chat"]
    finally:
        await store.close()

    # 第二次打开同一库必须幂等无异常
    store2 = await StateStore.open(db_path)
    try:
        assert [m["source"] for m in await store2.active_messages("c1")] == ["chat", "chat"]
    finally:
        await store2.close()


# 验证主动消息写入、非法 source/空文本校验、被动对话过滤与 user_replied 精确计算
async def test_proactive_message_queries_and_user_replied_tracking(tmp_path: Path) -> None:
    store = await StateStore.open(tmp_path / "sessions.db")
    try:
        with pytest.raises(ValueError, match="source"):
            await store.append_message("c1", "assistant", "bad", source="invalid")
        with pytest.raises(ValueError, match="主动消息"):
            await store.append_proactive_message("c1", "   ")

        p1 = await store.append_proactive_message(
            "c1", "提醒 1：版本发布了", created_at="2026-12-01T09:00:00+00:00"
        )
        p2 = await store.append_proactive_message(
            "c1", "提醒 2：卡片到期了", created_at="2026-12-02T09:00:00+00:00"
        )
        await store.append_turn(
            "c1", "收到，先看卡片", "好的，第一题来了", created_at="2026-12-02T10:00:00+00:00"
        )
        p3 = await store.append_proactive_message(
            "c1", "提醒 3：晚间复盘", created_at="2026-12-04T13:30:00+00:00"
        )
        p4 = await store.append_proactive_message(
            "c2", "另一会话提醒", created_at="2026-12-04T14:00:00+00:00"
        )

        pro_c1 = await store.recent_proactive_messages("c1")
        assert [m["id"] for m in pro_c1] == [p1, p2, p3]
        assert [m["user_replied"] for m in pro_c1] == [True, True, False]
        assert all(m["source"] == "proactive" for m in pro_c1)

        # since_iso 过滤生效且支持跨时区（+00:00 vs +08:00）按真实时刻比较而非字典序
        since = await store.recent_proactive_messages("c1", since_iso="2026-12-02T00:00:00+00:00")
        assert [m["id"] for m in since] == [p2, p3]

        tz_store = await StateStore.open(tmp_path / "tz_sessions.db")
        try:
            p_utc = await tz_store.append_proactive_message(
                "tz", "UTC 跨零点命中", created_at="2026-11-27T20:00:00+00:00"
            )
            p_sh = await tz_store.append_proactive_message(
                "tz", "上海时间早于 UTC 零点", created_at="2026-12-02T04:00:00+08:00"
            )
            hit_sh = await tz_store.recent_proactive_messages("tz", since_iso="2026-11-28T00:00:00+08:00")
            assert [m["id"] for m in hit_sh] == [p_utc, p_sh]
            hit_utc = await tz_store.recent_proactive_messages("tz", since_iso="2026-12-02T00:00:00+00:00")
            assert hit_utc == []
            with pytest.raises(ValueError, match="since_iso"):
                await tz_store.recent_proactive_messages("tz", since_iso="not-a-timestamp")
        finally:
            await tz_store.close()

        # 跨会话查询包含 c1 与 c2 全部主动消息
        pro_all = await store.recent_proactive_messages(None, limit=10)
        assert [m["id"] for m in pro_all] == [p1, p2, p3, p4]
        assert pro_all[-1]["user_replied"] is False

        # 被动对话现查绝不混入 proactive 消息
        passive = await store.recent_passive_messages("c1", limit=20)
        assert [(m["role"], m["content"], m["source"]) for m in passive] == [
            ("user", "收到，先看卡片", "chat"),
            ("assistant", "好的，第一题来了", "chat"),
        ]

        # 转录格式化明确标注主动消息来源
        transcript = format_message_transcript(pro_c1[:1] + passive[:1])
        assert f"[助手·主动 #{p1}] 提醒 1：版本发布了" in transcript
        assert "[用户 #" in transcript
    finally:
        await store.close()


# 验证未接话主动消息绝不触发记忆沉淀，尾部未接话主动消息保留至用户接话后再随上下文一并沉淀
async def test_consolidator_ignores_unanswered_proactive_until_user_replies(tmp_path: Path) -> None:
    store = await StateStore.open(tmp_path / "sessions.db")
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
            await store.append_proactive_message("c1", f"主动推送 {i}")
        assert await consolidator.select_batch("c1") is None
        assert await consolidator.select_batch("c1", is_idle=True) is None
        assert await consolidator.select_batch("c1", force=True) is None

        # 正常聊天后追加一条未接话主动消息：沉淀批次截断至最后一条 chat 消息，不吞掉尾部未接话主动消息
        store2 = await StateStore.open(tmp_path / "sessions2.db")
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
            u1, a1 = await store2.append_turn("c2", "我喜欢 Rust", "记住了")
            p1 = await store2.append_proactive_message("c2", "Rust 1.90 发布了")

            batch1 = await c2.select_batch("c2", force=True)
            assert batch1 is not None
            assert [m["id"] for m in batch1] == [u1, a1]

            # 推进沉淀游标到 a1，再由用户接话回复 p1：下一批携带 p1 + 用户回复完整语境
            await store2.advance_consolidation_cursor("c2", a1)
            assert await c2.select_batch("c2", force=True) is None

            u2, a2 = await store2.append_turn("c2", "好，帮我关注这个版本", "已记下")
            batch2 = await c2.select_batch("c2", force=True)
            assert batch2 is not None
            assert [m["id"] for m in batch2] == [p1, u2, a2]
        finally:
            await store2.close()

        # 场景 3：默认 keep_recent_messages=2 下，14 条主动推送 + 1 轮用户对话绝不产出纯主动批次
        store3 = await StateStore.open(tmp_path / "sessions3.db")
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
                await store3.append_proactive_message("c3", f"前置主动 {i}")
            await store3.append_turn("c3", "最新提问", "最新回复")
            assert await c3.select_batch("c3") is None
        finally:
            await store3.close()

        # 场景 4：keep_recent_messages=2 时，绝不把 p15 从紧随其后的用户回复 u16 劈开提前吞掉
        store4 = await StateStore.open(tmp_path / "sessions4.db")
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
                uid, aid = await store4.append_turn("c4", f"普通问 {i}", f"普通答 {i}")
                normal_ids.extend([uid, aid])
            p15 = await store4.append_proactive_message("c4", "主动推送 15")
            await store4.append_turn("c4", "回复主动推送 15", "收到")
            batch4 = await c4.select_batch("c4")
            assert batch4 is not None
            assert [m["id"] for m in batch4] == normal_ids
            assert p15 not in [m["id"] for m in batch4]
        finally:
            await store4.close()

        # 场景 5：超过 max_batch_messages 的旧前置主动消息后跟真实用户对话时不发生游标活锁
        store5 = await StateStore.open(tmp_path / "sessions5.db")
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
            pro_ids = [await store5.append_proactive_message("c5", f"堆积主动 {i}") for i in range(12)]
            u_end, a_end = await store5.append_turn("c5", "终于回了一句", "太好了")
            batch5 = await c5.select_batch("c5", force=True)
            assert batch5 is not None
            assert [m["id"] for m in batch5] == [pro_ids[-2], pro_ids[-1], u_end, a_end]
        finally:
            await store5.close()
    finally:
        await store.close()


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


# 200 步固定种子影子模型差分测试：随机交错跨时区主动/被动消息、查询与沉淀选批，校验零纯主动批、零劈开与零活锁
async def test_proactive_provenance_and_consolidation_200_step_shadow_oracle_difftest(
    tmp_path: Path,
) -> None:
    from personal_assistant.ai import NoopModelClient

    rng = random.Random(2026120501)
    store = await StateStore.open(tmp_path / "fuzz_sessions.db")
    memory = MemoryStore(tmp_path / "data")
    consolidator = MemoryConsolidator(
        store,
        memory,
        NoopModelClient(),
        policy=ConsolidationPolicy(
            max_unconsolidated_messages=10,
            max_unconsolidated_chars=4000,
            min_idle_messages=2,
            keep_recent_messages=2,
            min_batch_messages=2,
            max_batch_messages=8,
        ),
    )

    sessions = ("tg:1", "tg:2", "tg:3")
    tz_choices = (
        UTC,
        timezone(timedelta(hours=8)),
        timezone(timedelta(hours=-5)),
        timezone(timedelta(hours=9)),
    )
    base_dt = datetime(2026, 12, 1, 0, 0, 0, tzinfo=UTC)

    # 影子模型：记录每个会话的 (id, role, content, dt_utc, raw_iso, source) 与沉淀游标
    oracle_msgs: dict[str, list[dict[str, object]]] = {cid: [] for cid in sessions}
    oracle_cursor: dict[str, int] = {cid: 0 for cid in sessions}

    # 生成带随机混合时区格式的 ISO 时间戳与其精确 UTC 时刻
    def _rand_stamp(step_idx: int) -> tuple[datetime, str]:
        dt_utc = base_dt + timedelta(hours=step_idx * 2 + rng.randint(-6, 6), minutes=rng.randint(0, 59))
        tz = rng.choice(tz_choices)
        local_dt = dt_utc.astimezone(tz)
        if tz is UTC and rng.random() < 0.35:
            raw = local_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        else:
            raw = local_dt.isoformat()
        return dt_utc, raw

    try:
        for step in range(200):
            cid = rng.choice(sessions)
            action = rng.choices(
                ["append_turn", "append_proactive", "query_proactive", "query_passive", "select_batch"],
                weights=[24, 30, 18, 10, 18],
                k=1,
            )[0]

            if action == "append_turn":
                dt_utc, stamp = _rand_stamp(step)
                u_text = f"u-{step}"
                a_text = f"a-{step}"
                uid, aid = await store.append_turn(cid, u_text, a_text, created_at=stamp)
                oracle_msgs[cid].append(
                    {"id": uid, "chat_id": cid, "role": "user", "content": u_text, "dt": dt_utc, "source": "chat"}
                )
                oracle_msgs[cid].append(
                    {"id": aid, "chat_id": cid, "role": "assistant", "content": a_text, "dt": dt_utc, "source": "chat"}
                )

            elif action == "append_proactive":
                burst = rng.choices([1, 2, 4], weights=[60, 25, 15], k=1)[0]
                for b in range(burst):
                    dt_utc, stamp = _rand_stamp(step + b)
                    p_text = f"p-{step}-{b}"
                    pid = await store.append_proactive_message(cid, p_text, created_at=stamp)
                    oracle_msgs[cid].append(
                        {
                            "id": pid,
                            "chat_id": cid,
                            "role": "assistant",
                            "content": p_text,
                            "dt": dt_utc,
                            "source": "proactive",
                        }
                    )

            elif action == "query_proactive":
                target = cid if rng.random() < 0.7 else None
                limit = rng.choice([3, 10, 30])
                since_dt, since_raw = _rand_stamp(max(0, step - rng.randint(0, 15)))
                use_since = rng.random() < 0.75
                actual = await store.recent_proactive_messages(
                    target,
                    limit=limit,
                    since_iso=since_raw if use_since else None,
                )
                pool = oracle_msgs[target] if target is not None else [m for s in sessions for m in oracle_msgs[s]]
                expected: list[tuple[int, bool]] = []
                for m in sorted(pool, key=lambda x: int(x["id"])):
                    if m["source"] != "proactive":
                        continue
                    if use_since and m["dt"] < since_dt:
                        continue
                    replied = any(
                        u["role"] == "user" and int(u["id"]) > int(m["id"])
                        for u in oracle_msgs[str(m["chat_id"])]
                    )
                    expected.append((int(m["id"]), replied))
                expected = expected[-limit:]
                assert [(int(m["id"]), bool(m["user_replied"])) for m in actual] == expected

            elif action == "query_passive":
                limit = rng.choice([2, 8, 20])
                actual = await store.recent_passive_messages(cid, limit=limit)
                expected_ids = [int(m["id"]) for m in oracle_msgs[cid] if m["source"] == "chat"][-limit:]
                assert [int(m["id"]) for m in actual] == expected_ids

            else:
                force = rng.random() < 0.35
                is_idle = (not force) and (rng.random() < 0.35)
                batch = await consolidator.select_batch(cid, force=force, is_idle=is_idle)
                if batch is not None:
                    ids = [int(m["id"]) for m in batch]
                    assert ids == sorted(ids)
                    assert len(batch) <= consolidator.policy.max_batch_messages
                    assert all(mid > oracle_cursor[cid] for mid in ids)
                    assert any(m["role"] == "user" for m in batch)
                    assert batch[-1]["source"] == "chat"
                    covered_chat_ids = [
                        int(m["id"])
                        for m in oracle_msgs[cid]
                        if m["source"] == "chat" and oracle_cursor[cid] < int(m["id"]) <= ids[-1]
                    ]
                    assert all(mid in ids for mid in covered_chat_ids)
                    if rng.random() < 0.7:
                        await store.advance_consolidation_cursor(cid, ids[-1])
                        oracle_cursor[cid] = ids[-1]

        # 终态零活锁证明：对每个会话循环 force=True 沉淀直至结束，不得残留任何未沉淀的真实用户发言
        for cid in sessions:
            max_rounds = len(oracle_msgs[cid]) + 2
            for _ in range(max_rounds):
                batch = await consolidator.select_batch(cid, force=True)
                if batch is None:
                    break
                assert any(m["role"] == "user" for m in batch)
                assert batch[-1]["source"] == "chat"
                last_id = int(batch[-1]["id"])
                assert last_id > oracle_cursor[cid]
                await store.advance_consolidation_cursor(cid, last_id)
                oracle_cursor[cid] = last_id
            else:
                raise AssertionError(f"会话 {cid} 沉淀发生游标活锁")

            remaining = await store.unconsolidated_messages(cid)
            remaining_users = [m for m in remaining if m["role"] == "user"]
            assert remaining_users == [] or len(remaining) < consolidator.policy.min_idle_messages
    finally:
        await store.close()
