"""全异步 aiosqlite StateStore 单元测试：验证建表迁移、BEGIN IMMEDIATE 写竞争、CancelledError 屏蔽回滚、并发串行与锁外 on_change。"""
from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from personal_assistant.assistant.db import StateStore


# 验证 StateStore.open 建表、WAL 模式、旧库迁移、全部读写接口、上下文管理与关闭保护
async def test_state_store_open_schema_migration_and_basic_crud(tmp_path: Path) -> None:
    # 1. 非法 timeout 参数拒绝（bool / 0 / 负数 / NaN）
    for bad_timeout in (True, 0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="timeout"):
            await StateStore.open(tmp_path / "bad.sqlite3", timeout=bad_timeout)

    # 2. 旧版 schema（缺 messages.source 及 session_compactions.retry_failures/degraded）幂等自动迁移
    legacy_db = tmp_path / "legacy.sqlite3"
    raw_conn = sqlite3.connect(legacy_db)
    try:
        raw_conn.executescript(
            """
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            INSERT INTO messages(chat_id, role, content, created_at)
            VALUES ('legacy-1', 'user', '旧消息', '2026-11-01T00:00:00+00:00');
            CREATE TABLE session_compactions (
                chat_id TEXT PRIMARY KEY,
                summary TEXT NOT NULL,
                compacted_until_id INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL
            );
            INSERT INTO session_compactions(chat_id, summary, compacted_until_id, updated_at)
            VALUES ('legacy-1', '旧前情摘要', 1, '2026-11-01T00:00:00+00:00');
            """
        )
        raw_conn.commit()
    finally:
        raw_conn.close()

    async with await StateStore.open(legacy_db) as migrated:
        assert migrated.conn.isolation_level is None
        async with migrated.conn.execute("PRAGMA journal_mode") as cur:
            mode_row = await cur.fetchone()
        assert mode_row is not None and str(mode_row[0]).lower() == "wal"

        comp = await migrated.get_compaction("legacy-1")
        assert comp["summary"] == "旧前情摘要"
        assert comp["compacted_until_id"] == 1
        assert comp["retry_failures"] == 0
        assert comp["degraded"] is False

        passive = await migrated.recent_passive_messages("legacy-1")
        assert len(passive) == 1 and passive[0]["source"] == "chat"

    # 3. 完整 CRUD、双独立游标、主动消息 user_replied、会话列表与关闭后防护
    store = await StateStore.open(tmp_path / "state" / "chat.sqlite3")
    try:
        assert await store.max_message_id() == 0
        assert await store.count_messages() == 0

        with pytest.raises(ValueError, match="source"):
            await store.append_message("s1", "user", "hi", source="invalid")
        with pytest.raises(ValueError, match="主动消息"):
            await store.append_proactive_message("s1", "   ")

        u1, a1 = await store.append_turn(
            "web",
            "[当前日期：2026-12-07] 你好，帮我记录任务",
            "好的，已记录。",
            created_at="2026-12-07T01:00:00+00:00",
        )
        assert (u1, a1) == (1, 2)
        p1 = await store.append_proactive_message(
            "web",
            "下午三点开会提醒",
            created_at="2026-12-07T02:00:00+00:00",
        )
        assert p1 == 3

        proactive_before_reply = await store.recent_proactive_messages("web")
        assert len(proactive_before_reply) == 1
        assert proactive_before_reply[0]["user_replied"] is False

        await store.append_message(
            "web", "user", "收到提醒", created_at="2026-12-07T02:05:00+00:00"
        )
        proactive_after_reply = await store.recent_proactive_messages(
            "web", since_iso="2026-12-07T01:30:00Z"
        )
        assert len(proactive_after_reply) == 1
        assert proactive_after_reply[0]["user_replied"] is True
        with pytest.raises(ValueError, match="since_iso"):
            await store.recent_proactive_messages("web", since_iso="not-an-iso")

        # 附件首条标题剥离与 exclude_prefixes 过滤
        await store.append_message(
            "tg:100",
            "user",
            "【用户本轮附带以下工作区文件】\n- 文件：`data/workspace/uploads/a.pdf`（文件名：report.pdf，类型：application/pdf，大小：1 B）",
            created_at="2026-12-07T03:00:00+00:00",
        )
        sessions_all = await store.list_sessions()
        assert [s["chat_id"] for s in sessions_all] == ["tg:100", "web"]
        assert sessions_all[0]["title"] == "附件：report.pdf"
        assert sessions_all[1]["title"] == "你好，帮我记录任务"
        sessions_local = await store.list_sessions(exclude_prefixes=("tg:",))
        assert [s["chat_id"] for s in sessions_local] == ["web"]

        # 双游标独立单调推进与降级计数
        await store.save_compaction("web", "压缩摘要 v1", 2)
        assert (await store.get_compaction("web"))["compacted_until_id"] == 2
        assert (await store.get_consolidation_cursor("web"))["consolidated_until_id"] == 0
        await store.save_compaction("web", "旧摘要不覆盖", 1)
        assert (await store.get_compaction("web"))["compacted_until_id"] == 2

        await store.advance_consolidation_cursor("web", 3)
        await store.advance_consolidation_cursor("web", 1)
        assert (await store.get_consolidation_cursor("web"))["consolidated_until_id"] == 3
        assert [int(str(m["id"])) for m in await store.unconsolidated_messages("web")] == [4]
        assert [int(str(m["id"])) for m in await store.active_messages("web")] == [3, 4]

        f1 = await store.record_compaction_failure("web", retry_budget=2)
        assert f1["retry_failures"] == 1 and f1["degraded"] is False
        f2 = await store.record_compaction_failure("web", retry_budget=2)
        assert f2["retry_failures"] == 2 and f2["degraded"] is True
        stats = await store.degraded_session_stats()
        assert stats["total_sessions"] == 2 and stats["degraded_sessions"] == 1

        diag = await store.cursor_diagnostics("web")
        assert diag["compacted_until_id"] == 2
        assert diag["consolidated_until_id"] == 3
        assert diag["overlap_messages"] == 2
        assert diag["degraded"] is True

        await store.reset_compaction_degraded("web")
        assert (await store.get_compaction("web"))["degraded"] is False
    finally:
        await store.close()

    # 幂等二次 close 不报错；关闭后任何操作显式失败
    await store.close()
    with pytest.raises(RuntimeError, match="已关闭"):
        await store.count_messages()


# 回归测试（PR #170 异步演进）：外部连接持 BEGIN IMMEDIATE 写锁造成全部 8 个写入口忙超时，均必须干净回滚且零快照污染与 WAL 阻塞
async def test_state_store_write_contention_rolls_back_all_mutators_without_snapshot_poisoning(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "state" / "contention.db"
    change_events: list[tuple[str, str, str]] = []
    store = await StateStore.open(
        db_path,
        on_change=lambda scope, cid, detail: change_events.append((scope, cid, detail)),
    )
    ext = sqlite3.connect(db_path, isolation_level=None)
    try:
        await store.append_message("s1", "user", "seed")
        await store.save_compaction("s1", "基线摘要", 1)
        async with store.conn.execute("PRAGMA busy_timeout=10"):
            pass
        change_events.clear()

        mutators = [
            ("append_message", lambda: store.append_message("s1", "user", "blocked")),
            ("append_proactive_message", lambda: store.append_proactive_message("s1", "blocked-pro")),
            ("append_turn", lambda: store.append_turn("s1", "u-blocked", "a-blocked")),
            ("save_compaction", lambda: store.save_compaction("s1", "new-summary", 2)),
            ("record_compaction_failure", lambda: store.record_compaction_failure("s1", retry_budget=2)),
            ("reset_compaction_degraded", lambda: store.reset_compaction_degraded("s1")),
            ("clear_session_context", lambda: store.clear_session_context("s1")),
            ("advance_consolidation_cursor", lambda: store.advance_consolidation_cursor("s1", 2)),
        ]

        for idx, (label, call_fn) in enumerate(mutators, start=1):
            ext.execute("BEGIN IMMEDIATE")
            try:
                with pytest.raises(sqlite3.OperationalError):
                    await call_fn()
                assert store.conn.in_transaction is False, f"{label} 写失败后泄漏 in_transaction=True"
                assert change_events == [], f"{label} 失败时不应触发 on_change"
                ext.execute(
                    "INSERT INTO messages (chat_id, role, content, created_at, source) VALUES (?, ?, ?, ?, ?)",
                    ("s1", "user", f"ext-{idx}", "2026-12-07T01:00:00+00:00", "chat"),
                )
                ext.execute("COMMIT")
            except BaseException:
                if ext.in_transaction:
                    ext.execute("ROLLBACK")
                raise

            assert store.conn.in_transaction is False, f"{label} 后连接仍滞留事务"
            assert await store.count_messages("s1") == 1 + idx * 2 - 1, f"{label} 后读取被陈旧快照阻塞"
            async with store.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)") as cur:
                ckpt = await cur.fetchone()
            assert ckpt is not None and int(ckpt[0]) == 0, f"{label} 后 WAL checkpoint busy={ckpt!r}"
            new_id = await store.append_message("s1", "assistant", f"after-{label}")
            assert new_id > 0
            assert store.conn.in_transaction is False
            assert change_events == [("messages", "s1", "append_message")]
            change_events.clear()
    finally:
        ext.close()
        await store.close()


# Trap #1 核心回归：事务中途遭遇 CancelledError 与回滚期间二次 CancelledError 均必须完成 shielded ROLLBACK，零半轮落库、零悬挂事务
async def test_state_store_cancelled_error_mid_write_and_double_cancel_shielded_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "state" / "cancel.db"
    notified: list[tuple[str, str, str]] = []
    store = await StateStore.open(
        db_path,
        on_change=lambda scope, cid, detail: notified.append((scope, cid, detail)),
    )
    try:
        # 1. append_turn 写入 user 行后、写入 assistant 行前被取消 -> 必须完整回滚 user 行且 in_transaction==False
        entered_second = asyncio.Event()
        release_second = asyncio.Event()
        orig_insert = store._insert_message_locked  # noqa: SLF001
        insert_calls = [0]

        # 在同一事务内第二次插入前暂停让出控制权，制造确定性中途取消点
        async def _paused_insert(
            chat_id: str,
            role: str,
            content: str,
            created_at: str,
            *,
            source: str = "chat",
        ) -> int:
            insert_calls[0] += 1
            if insert_calls[0] == 2:
                assert store.conn.in_transaction is True
                entered_second.set()
                await release_second.wait()
            return await orig_insert(chat_id, role, content, created_at, source=source)

        with monkeypatch.context() as mp:
            mp.setattr(store, "_insert_message_locked", _paused_insert)
            task = asyncio.create_task(store.append_turn("s-cancel", "半轮用户消息", "半轮助手消息"))
            await asyncio.wait_for(entered_second.wait(), timeout=2.0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        assert store.conn.in_transaction is False
        assert await store.count_messages("s-cancel") == 0
        assert notified == []
        async with store.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)") as cur:
            ckpt = await cur.fetchone()
        assert ckpt is not None and int(ckpt[0]) == 0

        # 取消回滚后，后续正常写入必须立刻成功
        u_id, a_id = await store.append_turn("s-cancel", "恢复后提问", "恢复后回答")
        assert (u_id, a_id) == (1, 2)
        assert await store.count_messages("s-cancel") == 2
        assert notified == [("messages", "s-cancel", "append_turn")]

        # 2. 二次取消压力测试：事务内取消进入 ROLLBACK 过程中再次取消，仍必须屏蔽二次取消直至 ROLLBACK 完成再释放 _tx_lock
        notified.clear()
        orig_execute = store.conn.execute
        rollback_started = asyncio.Event()
        allow_rollback_finish = asyncio.Event()
        rollback_finished = asyncio.Event()
        mid_tx_ready = asyncio.Event()

        # 拦截 ROLLBACK 语句的异步上下文包装器，确定性观察回滚是否被二次取消打断
        class _GatedRollbackCM:
            # 绑定真实 execute 协程与事件门控
            def __init__(self, inner: Any) -> None:
                self._inner = inner

            # 进入上下文前先发出开始信号并等待测试发起二次取消，再真正执行 ROLLBACK
            async def __aenter__(self) -> Any:
                rollback_started.set()
                await allow_rollback_finish.wait()
                res = await self._inner.__aenter__()
                rollback_finished.set()
                return res

            # 透传退出清理
            async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
                return await self._inner.__aexit__(exc_type, exc, tb)

        # 仅对 ROLLBACK 注入门控，其余 SQL 原样透传
        def _gated_execute(sql: str, *args: Any, **kwargs: Any) -> Any:
            inner = orig_execute(sql, *args, **kwargs)
            if sql.strip().upper() == "ROLLBACK":
                return _GatedRollbackCM(inner)
            return inner

        # 写事务中途挂起等待首次取消
        async def _hang_in_tx() -> None:
            async with store._write_transaction():  # noqa: SLF001
                await orig_insert("s-dbl", "user", "将被二次取消回滚", "2026-12-07T01:00:00+00:00")
                mid_tx_ready.set()
                await asyncio.Future()

        with monkeypatch.context() as mp:
            mp.setattr(store.conn, "execute", _gated_execute)
            dbl_task = asyncio.create_task(_hang_in_tx())
            await asyncio.wait_for(mid_tx_ready.wait(), timeout=2.0)
            # 第一次取消：触发 except BaseException -> _shielded_rollback
            dbl_task.cancel()
            await asyncio.wait_for(rollback_started.wait(), timeout=2.0)
            # 第二次取消：在 ROLLBACK 尚未完成时再次 cancel，验证不会提前释放 _tx_lock 或中断 ROLLBACK
            dbl_task.cancel()
            await asyncio.sleep(0.02)
            assert not dbl_task.done(), "二次取消绝不能在 ROLLBACK 完成前提前结束任务并释放 _tx_lock"
            assert store._tx_lock.locked() is True  # noqa: SLF001
            allow_rollback_finish.set()
            with pytest.raises(asyncio.CancelledError):
                await dbl_task

        assert rollback_finished.is_set() is True
        assert store.conn.in_transaction is False
        assert store._tx_lock.locked() is False  # noqa: SLF001
        assert await store.count_messages("s-dbl") == 0
        # 紧随其后的写入完全正常
        assert await store.append_message("s-dbl", "user", "二次取消后新消息") > 0
    finally:
        await store.close()


# 并发协程串行化与快照一致性测试：多协程同时写回合/推进双游标/读取快照，零脏读与零半轮分裂
async def test_state_store_concurrent_tasks_serialization_and_no_dirty_reads(tmp_path: Path) -> None:
    store = await StateStore.open(tmp_path / "state" / "concurrent.db")
    try:
        saw_odd_turn_count = [False]
        stop_readers = asyncio.Event()

        # 单会话写入 5 轮对话，验证每轮两消息原子提交
        async def _writer(worker_idx: int) -> None:
            cid = f"chat-{worker_idx % 4}"
            for turn in range(5):
                u_id, a_id = await store.append_turn(cid, f"w{worker_idx}-u{turn}", f"w{worker_idx}-a{turn}")
                assert a_id == u_id + 1
                if turn % 2 == 1:
                    await store.save_compaction(cid, f"sum-{worker_idx}-{turn}", u_id)
                    await store.advance_consolidation_cursor(cid, a_id)

        # 并发轮询只读快照，校验任何时刻均看不到未提交半轮（奇数条消息）或游标倒挂
        async def _reader() -> None:
            while not stop_readers.is_set():
                for idx in range(4):
                    cid = f"chat-{idx}"
                    cnt = await store.count_messages(cid)
                    if cnt % 2 != 0:
                        saw_odd_turn_count[0] = True
                    comp, active = await store.get_context_snapshot(cid)
                    until_id = int(str(comp["compacted_until_id"]))
                    assert all(int(str(m["id"])) > until_id for m in active)
                await asyncio.sleep(0)

        reader_tasks = [asyncio.create_task(_reader()) for _ in range(3)]
        await asyncio.gather(*(_writer(i) for i in range(12)))
        stop_readers.set()
        await asyncio.gather(*reader_tasks)

        assert saw_odd_turn_count[0] is False
        assert await store.count_messages() == 12 * 5 * 2
        assert store.conn.in_transaction is False
    finally:
        await store.close()


# 验证提交后 on_change 回调：支持同步/异步回调、严格在释放 _tx_lock 后执行（允许重入读/写）、fail-open 不阻断提交且空操作不误发
async def test_state_store_post_commit_on_change_lock_free_sync_async_and_fail_open(
    tmp_path: Path,
) -> None:
    store = await StateStore.open(tmp_path / "state" / "on_change.db")
    try:
        # 1. 异步回调内部验证 _tx_lock 已释放，并可安全重入调用 StateStore 读方法（零死锁）
        observed: list[tuple[str, str, str, bool, int]] = []

        # 记录事件并验证锁已释放且能立即读取刚提交的新消息
        async def _async_cb(scope: str, chat_id: str, detail: str) -> None:
            lock_state = store._tx_lock.locked()  # noqa: SLF001
            total = await store.count_messages(chat_id)
            observed.append((scope, chat_id, detail, lock_state, total))

        store.set_on_change(_async_cb)
        msg_id = await store.append_message("s-cb", "user", "第一条")
        assert msg_id == 1
        assert observed == [("messages", "s-cb", "append_message", False, 1)]

        # 2. 无变更空操作（陈旧游标回退、对不存在会话重置降级）不得误触 on_change
        observed.clear()
        await store.save_compaction("s-cb", "摘要", 1)
        assert len(observed) == 1 and observed[0][:3] == ("sessions", "s-cb", "save_compaction")
        observed.clear()
        await store.save_compaction("s-cb", "陈旧摘要", 0)
        await store.advance_consolidation_cursor("s-cb", 0)
        await store.reset_compaction_degraded("nonexistent-chat")
        assert observed == []

        # 3. 同步回调抛异常与异步回调抛异常均严格 fail-open：绝不回滚或阻断已提交写入
        # 必然抛错的同步回调
        def _sync_boom(scope: str, chat_id: str, detail: str) -> None:
            del scope, chat_id, detail
            raise RuntimeError("sync subscriber crashed")

        store.set_on_change(_sync_boom)
        m2 = await store.append_message("s-cb", "assistant", "同步回调炸了也应落库")
        assert m2 == 2
        assert await store.count_messages("s-cb") == 2

        # 必然抛错的异步回调
        async def _async_boom(scope: str, chat_id: str, detail: str) -> None:
            del scope, chat_id, detail
            await asyncio.sleep(0)
            raise RuntimeError("async subscriber crashed")

        store.set_on_change(_async_boom)
        u3, a3 = await store.append_turn("s-cb", "异步回调炸了", "照样落库")
        assert (u3, a3) == (3, 4)
        assert await store.count_messages("s-cb") == 4
    finally:
        await store.close()


# 验证 clear_session_context 非破坏性翻页、空会话/连续幂等、不触碰原始消息与沉淀游标、跨会话隔离与取消回滚
async def test_state_store_clear_session_context_non_destructive_and_idempotent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: list[tuple[str, str, str]] = []
    store = await StateStore.open(
        tmp_path / "state" / "clear_ctx.sqlite3",
        on_change=lambda scope, cid, detail: observed.append((scope, cid, detail)),
    )
    try:
        # 1. 空会话（max_id=0）幂等翻页，返回 0 且快照为空
        assert await store.clear_session_context("empty-chat") == 0
        assert await store.clear_session_context("empty-chat") == 0
        comp_empty, active_empty = await store.get_context_snapshot("empty-chat")
        assert comp_empty["summary"] == ""
        assert comp_empty["compacted_until_id"] == 0
        assert comp_empty["retry_failures"] == 0
        assert comp_empty["degraded"] is False
        assert active_empty == []

        # 2. 有历史消息、前情摘要、降级标记与独立沉淀游标的会话翻页，且绝不误伤其他会话
        await store.append_turn("s-main", "第一轮问题", "第一轮答复")
        await store.append_turn("s-main", "第二轮问题", "第二轮答复")
        await store.append_turn("s-other", "其他会话提问", "其他会话答复")
        u3, a3 = await store.append_turn("s-main", "第三轮问题", "第三轮答复")
        assert a3 == 8

        await store.save_compaction("s-main", "旧前情摘要：猫娘与白名单。", 2)
        await store.record_compaction_failure("s-main", retry_budget=1)
        await store.advance_consolidation_cursor("s-main", 2)
        await store.save_compaction("s-other", "其他会话摘要", 5)

        observed.clear()
        cleared_until = await store.clear_session_context("s-main")
        assert cleared_until == a3
        assert observed == [("sessions", "s-main", "clear_session_context")]

        comp_main, active_main = await store.get_context_snapshot("s-main")
        assert comp_main["summary"] == ""
        assert comp_main["compacted_until_id"] == a3
        assert comp_main["retry_failures"] == 0
        assert comp_main["degraded"] is False
        assert active_main == []

        # 原始消息与沉淀游标 100% 原封未动；其他会话不受任何影响
        assert await store.count_messages("s-main") == 6
        assert (await store.get_consolidation_cursor("s-main"))["consolidated_until_id"] == 2
        assert [int(str(m["id"])) for m in await store.unconsolidated_messages("s-main")] == [3, 4, u3, a3]
        comp_other, active_other = await store.get_context_snapshot("s-other")
        assert comp_other["summary"] == "其他会话摘要"
        assert [int(str(m["id"])) for m in active_other] == [6]

        # 紧接着调用 reset_compaction_degraded 因 retry_failures=0 且 degraded=0 不应误发重复通知
        observed.clear()
        await store.reset_compaction_degraded("s-main")
        assert observed == []

        # 3. 连续再次调用 clear_session_context 幂等，之后新写入仅出现在新活跃窗口
        assert await store.clear_session_context("s-main") == a3
        u_new, a_new = await store.append_turn("s-main", "全新话题第一问", "全新话题第一答")
        comp_after, active_after = await store.get_context_snapshot("s-main")
        assert comp_after["summary"] == ""
        assert comp_after["compacted_until_id"] == a3
        assert [int(str(m["id"])) for m in active_after] == [u_new, a_new]

        # 4. 事务中途遭遇 CancelledError 时必须完整回滚，保留既有摘要与游标且不残留悬挂事务
        await store.save_compaction("s-main", "新阶段摘要", u_new)
        orig_get_comp = store._get_compaction_locked  # noqa: SLF001
        mid_clear = asyncio.Event()

        # 事务中途读取旧压缩状态时挂起，制造确定性取消点
        async def _hang_on_clear(chat_id: str) -> dict[str, object]:
            res = await orig_get_comp(chat_id)
            mid_clear.set()
            await asyncio.Future()
            return res

        with monkeypatch.context() as mp:
            mp.setattr(store, "_get_compaction_locked", _hang_on_clear)
            cancel_task = asyncio.create_task(store.clear_session_context("s-main"))
            await asyncio.wait_for(mid_clear.wait(), timeout=2.0)
            cancel_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await cancel_task

        assert store.conn.in_transaction is False
        comp_intact = await store.get_compaction("s-main")
        assert comp_intact["summary"] == "新阶段摘要"
        assert comp_intact["compacted_until_id"] == u_new
    finally:
        await store.close()
