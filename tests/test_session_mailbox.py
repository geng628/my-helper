"""无锁按会话有序执行的 asyncio SessionMailbox 与 SessionMailboxManager 并发及取消语义单测。"""
from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest

from personal_assistant.assistant.events import BaseEvent, EventBus, InboundMessage, TurnError
from personal_assistant.assistant.mailbox import (
    MailboxClosedError,
    MailboxFullError,
    SessionMailbox,
    SessionMailboxManager,
    TurnAbortedError,
)


# 构造测试用入站消息辅助函数
def _msg(chat_id: str, text: str, *, correlation_id: str = "") -> InboundMessage:
    return InboundMessage(
        chat_id=chat_id,
        channel_id="test_ch",
        text=text,
        correlation_id=correlation_id,
    )


# 验证同会话严格 FIFO 顺序执行且无并发重叠，is_busy() 在入队瞬间即刻置位并在排空后清零
async def test_session_mailbox_strict_fifo_and_non_overlapping_is_busy() -> None:
    trace: list[str] = []
    in_flight = 0
    max_in_flight = 0
    release_first = asyncio.Event()
    first_entered = asyncio.Event()

    # 记录每轮进入/退出轨迹并断言同会话并发度恒为 1
    async def executor(msg: InboundMessage) -> None:
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        trace.append(f"start:{msg.text}")
        try:
            if msg.text == "m1":
                first_entered.set()
                await release_first.wait()
            else:
                await asyncio.sleep(0)
            trace.append(f"end:{msg.text}")
        finally:
            in_flight -= 1

    mgr = SessionMailboxManager(executor)
    assert mgr.is_busy("s1") is False

    f1 = mgr.dispatch(_msg("s1", "m1", correlation_id="c1"))
    # 入队后尚未让出事件循环，is_busy 必须立即为 True（防后台定时任务竞态抢跑）
    assert mgr.is_busy("s1") is True
    assert mgr.active_chat_ids() == ("s1",)

    f2 = mgr.dispatch(_msg("s1", "m2", correlation_id="c2"))
    f3 = mgr.dispatch(_msg("s1", "m3", correlation_id="c3"))
    await asyncio.wait_for(first_entered.wait(), timeout=1.0)
    assert trace == ["start:m1"]
    assert mgr.is_busy("s1") is True

    release_first.set()
    await asyncio.wait_for(asyncio.gather(f1, f2, f3), timeout=1.0)
    assert max_in_flight == 1
    assert trace == ["start:m1", "end:m1", "start:m2", "end:m2", "start:m3", "end:m3"]
    assert mgr.is_busy("s1") is False
    assert mgr.active_chat_ids() == ()
    await mgr.aclose()


# 验证不同 chat_id 在同一单线程事件循环上真正并发推进（通过双向会合门证明无全局串行瓶颈）
async def test_session_mailbox_concurrent_across_distinct_sessions() -> None:
    s1_ready = asyncio.Event()
    s2_ready = asyncio.Event()
    completed: list[str] = []

    # s1 与 s2 互相等待对方就位，仅当真正并发执行时才能在超时内双双通过
    async def executor(msg: InboundMessage) -> None:
        if msg.chat_id == "s1":
            s1_ready.set()
            await s2_ready.wait()
        elif msg.chat_id == "s2":
            s2_ready.set()
            await s1_ready.wait()
        completed.append(msg.chat_id)

    mgr = SessionMailboxManager(executor)
    f1 = mgr.dispatch(_msg("s1", "a"))
    f2 = mgr.dispatch(_msg("s2", "b"))
    await asyncio.wait_for(asyncio.gather(f1, f2), timeout=1.0)
    assert sorted(completed) == ["s1", "s2"]
    await mgr.aclose()


# 验证 correlation_id 过期取消安全：旧连接迟到的取消绝不误杀新回合；命中取消仅杀在途子任务且先等清理完再跑排队下条
async def test_cancel_active_correlation_id_safety_and_consumer_survival() -> None:
    turn2_entered = asyncio.Event()
    turn2_cleanup_done = asyncio.Event()
    turn3_ran = asyncio.Event()
    events_log: list[str] = []

    # 模拟多回合执行：c2 阻塞等待取消并在 finally 做异步清理，c3 随后无缝衔接执行
    async def executor(msg: InboundMessage) -> None:
        events_log.append(f"start:{msg.correlation_id}")
        if msg.correlation_id == "c1":
            await asyncio.sleep(0)
            events_log.append("done:c1")
            return
        if msg.correlation_id == "c2":
            turn2_entered.set()
            try:
                await asyncio.sleep(30.0)
            except asyncio.CancelledError:
                events_log.append("cleanup_start:c2")
                await asyncio.sleep(0)
                events_log.append("cleanup_end:c2")
                turn2_cleanup_done.set()
                raise
        if msg.correlation_id == "c3":
            events_log.append("done:c3")
            turn3_ran.set()

    mgr = SessionMailboxManager(executor)

    # 先跑完 c1，再让 c2 成为在途回合、c3 排队等待
    await asyncio.wait_for(mgr.dispatch(_msg("s1", "t1", correlation_id="c1")), timeout=1.0)
    f2 = mgr.dispatch(_msg("s1", "t2", correlation_id="c2"))
    f3 = mgr.dispatch(_msg("s1", "t3", correlation_id="c3"))
    await asyncio.wait_for(turn2_entered.wait(), timeout=1.0)

    # 过期取消信号（针对已结束的 c1）必须返回 False 且绝不取消正在跑的 c2
    assert mgr.cancel_active("s1", correlation_id="c1", reason="stale disconnect") is False
    await asyncio.sleep(0)
    assert not f2.done()

    # 精准命中 c2 的取消应返回 True（重复取消幂等返回 False），并保持消费者存活继续执行 c3
    assert mgr.cancel_active("s1", correlation_id="c2", reason="client disconnected") is True
    assert mgr.cancel_active("s1", correlation_id="c2", reason="duplicate") is False

    with pytest.raises(TurnAbortedError) as abort_info:
        await asyncio.wait_for(f2, timeout=1.0)
    assert abort_info.value.reason == "client disconnected"
    assert abort_info.value.correlation_id == "c2"

    await asyncio.wait_for(f3, timeout=1.0)
    assert turn2_cleanup_done.is_set()
    assert turn3_ran.is_set()
    # 严格保证 c2 的 finally 异步清理完全结束后才开始执行 c3
    assert events_log == [
        "start:c1",
        "done:c1",
        "start:c2",
        "cleanup_start:c2",
        "cleanup_end:c2",
        "start:c3",
        "done:c3",
    ]
    await mgr.aclose()


# 验证无 correlation_id 的 cancel_active 与 /stop 式 abort(clear_pending=True) 均保持消费者存活，并向 EventBus 补发 TurnError
async def test_abort_clear_pending_and_bus_notification_keeps_consumer_alive() -> None:
    bus = EventBus()
    turn_errors: list[TurnError] = []

    # 收集邮箱补发的取消错误事件
    def on_turn_error(ev: BaseEvent) -> None:
        if isinstance(ev, TurnError):
            turn_errors.append(ev)

    bus.subscribe(TurnError, on_turn_error)

    entered = asyncio.Event()
    ran_after_abort: list[str] = []

    # 首轮挂起待中止，后续回合正常落账
    async def executor(msg: InboundMessage) -> None:
        if msg.text in {"hang1", "hang2"}:
            entered.set()
            await asyncio.sleep(30.0)
        else:
            ran_after_abort.append(msg.text)

    mgr = SessionMailboxManager(executor, bus=bus)

    # 1) 不带 correlation_id 的 cancel_active 仅取消在途 hang1，排队 queued_ok 仍按 FIFO 执行
    f_hang1 = mgr.dispatch(_msg("s1", "hang1", correlation_id="h1"))
    f_queued = mgr.dispatch(_msg("s1", "queued_ok", correlation_id="q1"))
    await asyncio.wait_for(entered.wait(), timeout=1.0)
    assert mgr.cancel_active("s1", reason="cancel active only") is True
    with pytest.raises(TurnAbortedError):
        await asyncio.wait_for(f_hang1, timeout=1.0)
    await asyncio.wait_for(f_queued, timeout=1.0)
    assert ran_after_abort == ["queued_ok"]

    # 2) clear_pending=True 同时取消在途 hang2 并清空排队 drop_me，随后新消息 after_stop 仍可正常执行
    entered.clear()
    f_hang2 = mgr.dispatch(_msg("s1", "hang2", correlation_id="h2"))
    f_drop = mgr.dispatch(_msg("s1", "drop_me", correlation_id="d1"))
    await asyncio.wait_for(entered.wait(), timeout=1.0)
    assert mgr.abort("s1", reason="用户执行 /stop", clear_pending=True) is True
    with pytest.raises(TurnAbortedError):
        await asyncio.wait_for(f_drop, timeout=1.0)
    with pytest.raises(TurnAbortedError):
        await asyncio.wait_for(f_hang2, timeout=1.0)

    await asyncio.wait_for(mgr.dispatch(_msg("s1", "after_stop", correlation_id="a1")), timeout=1.0)
    assert ran_after_abort == ["queued_ok", "after_stop"]

    # 给事件循环一个 tick 让总线异步通知落地，验证被中止的回合均产出 aborted=True 的 TurnError
    await asyncio.sleep(0.02)
    aborted_corrs = {ev.correlation_id for ev in turn_errors if ev.aborted}
    assert {"h1", "h2", "d1"} <= aborted_corrs

    assert mgr.abort("nonexistent") is False
    await mgr.aclose()
    await bus.aclose()


# 验证空闲超时自动淘汰与容量上限 LRU 淘汰均能干净释放邮箱并支持后续无缝重建
async def test_idle_ttl_eviction_and_max_mailboxes_capacity_eviction() -> None:
    ran: list[tuple[str, str]] = []

    # 极速回显执行器
    async def executor(msg: InboundMessage) -> None:
        ran.append((msg.chat_id, msg.text))

    # 1) 空闲 TTL 自动淘汰并在新消息到达时透明重建
    ttl_mgr = SessionMailboxManager(executor, idle_ttl_seconds=0.04)
    await asyncio.wait_for(ttl_mgr.dispatch(_msg("s1", "first")), timeout=1.0)
    assert ttl_mgr.mailbox_count() == 1
    await asyncio.sleep(0.09)
    assert ttl_mgr.mailbox_count() == 0
    assert ttl_mgr.is_busy("s1") is False

    await asyncio.wait_for(ttl_mgr.dispatch(_msg("s1", "reborn")), timeout=1.0)
    assert ttl_mgr.mailbox_count() == 1
    assert ran == [("s1", "first"), ("s1", "reborn")]
    await ttl_mgr.aclose()

    # 2) 容量上限 LRU 淘汰空闲会话邮箱（保留活跃会话，不泄漏消费者任务）
    cap_mgr = SessionMailboxManager(executor, max_mailboxes=2, idle_ttl_seconds=60.0)
    await asyncio.wait_for(cap_mgr.dispatch(_msg("c1", "1")), timeout=1.0)
    await asyncio.wait_for(cap_mgr.dispatch(_msg("c2", "2")), timeout=1.0)
    assert cap_mgr.mailbox_count() == 2
    await asyncio.wait_for(cap_mgr.dispatch(_msg("c3", "3")), timeout=1.0)
    assert cap_mgr.mailbox_count() == 2
    assert cap_mgr.is_busy("c1") is False
    await cap_mgr.aclose()


# 验证 aclose() 在有界超时内取消全部在途回合与消费者（含顽固吞取消任务），幂等且零任务泄漏
async def test_aclose_teardown_zero_task_leak_and_bounded_timeout() -> None:
    entered_a = asyncio.Event()
    entered_b = asyncio.Event()

    # 模拟多个会话同时处于阻塞等待状态
    async def blocking_executor(msg: InboundMessage) -> None:
        if msg.chat_id == "sa":
            entered_a.set()
        elif msg.chat_id == "sb":
            entered_b.set()
        await asyncio.sleep(60.0)

    bus = EventBus()
    mgr = SessionMailboxManager(blocking_executor, bus=bus)
    fa = mgr.dispatch(_msg("sa", "1", correlation_id="ca"))
    fa_queued = mgr.dispatch(_msg("sa", "2", correlation_id="ca2"))
    fb = mgr.dispatch(_msg("sb", "1", correlation_id="cb"))
    await asyncio.wait_for(asyncio.gather(entered_a.wait(), entered_b.wait()), timeout=1.0)

    assert mgr.abort_all(reason="pre-stop", clear_pending=False) == 2
    with pytest.raises(TurnAbortedError):
        await asyncio.wait_for(fa, timeout=1.0)
    with pytest.raises(TurnAbortedError):
        await asyncio.wait_for(fb, timeout=1.0)
    # 排队的 ca2 开始执行后立即触发 aclose()
    await asyncio.sleep(0)
    await mgr.aclose(reason="shutdown", timeout=1.0)
    assert mgr.closed is True
    assert mgr.mailbox_count() == 0
    with pytest.raises(TurnAbortedError):
        await asyncio.wait_for(fa_queued, timeout=1.0)

    # 再次 aclose() 幂等，关闭后 dispatch 明确抛 MailboxClosedError
    await mgr.aclose()
    with pytest.raises(MailboxClosedError):
        mgr.dispatch(_msg("sa", "after"))

    # 断言当前事件循环中零残留 session-mailbox:* 或 session-turn:* 协程任务
    leaked = [
        t.get_name()
        for t in asyncio.all_tasks()
        if not t.done() and t.get_name().startswith(("session-mailbox:", "session-turn:", "mailbox-abort-notify:"))
    ]
    assert leaked == []
    await bus.aclose()

    # 顽固吞掉一次 CancelledError 的执行器仍受 timeout 有界兜底，绝不把停机卡死
    stubborn_started = asyncio.Event()
    release_stubborn = asyncio.Event()

    # 故意拦截首次取消并拖延一小段时间的顽固执行器
    async def stubborn_executor(_msg_item: InboundMessage) -> None:
        stubborn_started.set()
        try:
            await release_stubborn.wait()
        except asyncio.CancelledError:
            await asyncio.sleep(0.25)
            raise

    slow_mgr = SessionMailboxManager(stubborn_executor)
    slow_fut = slow_mgr.dispatch(_msg("sx", "stuck"))
    await asyncio.wait_for(stubborn_started.wait(), timeout=1.0)
    t0 = time.monotonic()
    await slow_mgr.aclose(timeout=0.05)
    elapsed = time.monotonic() - t0
    assert elapsed < 0.2
    release_stubborn.set()
    with pytest.raises(TurnAbortedError):
        await asyncio.wait_for(slow_fut, timeout=1.0)


# 验证单会话 SessionMailbox 直用、队列满保护、执行器异常隔离（不杀消费者）与参数校验
async def test_standalone_mailbox_queue_full_error_isolation_and_validation() -> None:
    gate = asyncio.Event()
    started = asyncio.Event()
    results: list[str] = []

    # 首条挂起、次条抛错、第三条正常成功，验证异常不杀死消费者协程
    async def flaky_executor(msg: InboundMessage) -> None:
        if msg.text == "hold":
            started.set()
            await gate.wait()
            results.append("hold")
        elif msg.text == "boom":
            raise RuntimeError("turn failure")
        else:
            results.append(msg.text)

    mb = SessionMailbox("s1", flaky_executor, max_queue_size=2, idle_ttl_seconds=60.0)
    f_hold = mb.enqueue(_msg("s1", "hold", correlation_id="c-hold"))
    await asyncio.wait_for(started.wait(), timeout=1.0)
    assert mb.has_consumer() is True
    assert mb.active_correlation_id() == "c-hold"

    f_boom = mb.enqueue(_msg("s1", "boom", correlation_id="c-boom"))
    f_ok = mb.enqueue(_msg("s1", "ok", correlation_id="c-ok"))
    assert mb.pending_count() == 2

    # 队列已满（maxsize=2），第 4 条必须立即抛 MailboxFullError
    with pytest.raises(MailboxFullError):
        mb.enqueue(_msg("s1", "overflow"))

    gate.set()
    await asyncio.wait_for(f_hold, timeout=1.0)
    with pytest.raises(RuntimeError, match="turn failure"):
        await asyncio.wait_for(f_boom, timeout=1.0)
    await asyncio.wait_for(f_ok, timeout=1.0)
    assert results == ["hold", "ok"]
    assert mb.active_correlation_id() == ""

    # 校验各类非法入参与关闭后行为
    bad_obj: Any = "not-msg"
    with pytest.raises(TypeError):
        mb.enqueue(bad_obj)
    with pytest.raises(ValueError):
        mb.enqueue(_msg("other", "mismatch"))
    await mb.aclose()
    assert mb.closed is True
    with pytest.raises(MailboxClosedError):
        mb.enqueue(_msg("s1", "after-close"))

    with pytest.raises(ValueError):
        SessionMailbox("  ", flaky_executor)
    with pytest.raises(TypeError):
        SessionMailbox("s1", bad_obj)
    with pytest.raises(ValueError):
        SessionMailbox("s1", flaky_executor, idle_ttl_seconds=0.0)
    with pytest.raises(TypeError):
        SessionMailboxManager(bad_obj)
    mgr = SessionMailboxManager(flaky_executor)
    with pytest.raises(TypeError):
        mgr.dispatch(bad_obj)
    with pytest.raises(ValueError):
        mgr.dispatch(_msg("  ", "bad"))
    await mgr.aclose()


# 回归测试（Must-Fix #2）：abort(clear_pending=True, target_correlation_id="old") 绝不误清队列中无关的新回合
async def test_abort_clear_pending_with_target_correlation_id_preserves_unrelated_queue() -> None:
    active_entered = asyncio.Event()
    release_active = asyncio.Event()
    executed: list[str] = []

    # 首个回合阻塞，后续队列回合顺序落账
    async def executor(msg: InboundMessage) -> None:
        if msg.correlation_id == "new":
            active_entered.set()
            await release_active.wait()
        executed.append(msg.correlation_id)

    mgr = SessionMailboxManager(executor)
    f_new = mgr.dispatch(_msg("s1", "new-msg", correlation_id="new"))
    f_q1 = mgr.dispatch(_msg("s1", "q1-msg", correlation_id="q1"))
    f_q2 = mgr.dispatch(_msg("s1", "q2-msg", correlation_id="q2"))
    await asyncio.wait_for(active_entered.wait(), timeout=1.0)

    # 针对过期 correlation_id="old" 发起 clear_pending=True：既不能杀 "new"，也不能清空 "q1"/"q2"
    assert mgr.abort("s1", clear_pending=True, target_correlation_id="old") is False
    assert not f_new.done()
    assert not f_q1.done()
    assert not f_q2.done()

    # 针对队列中指定 "q1" 发起 clear_pending=True：只取消 "q1"，保留 "new" 与 "q2"
    assert mgr.abort("s1", clear_pending=True, target_correlation_id="q1", reason="drop q1") is True
    with pytest.raises(TurnAbortedError) as q1_err:
        await asyncio.wait_for(f_q1, timeout=1.0)
    assert q1_err.value.correlation_id == "q1"

    release_active.set()
    await asyncio.wait_for(asyncio.gather(f_new, f_q2), timeout=1.0)
    assert executed == ["new", "q2"]
    await mgr.aclose()


# 回归测试（Must-Fix #3）：在途回合内部自发抛出 CancelledError 时消费者必须存活并继续跑完后续排队回合
async def test_internal_turn_cancelled_error_keeps_consumer_alive_and_runs_queued() -> None:
    executed: list[str] = []

    # 首回合内部抛出 CancelledError（非 cancel_active/aclose 触发），次回合正常完成
    async def executor(msg: InboundMessage) -> None:
        if msg.correlation_id == "ic1":
            await asyncio.sleep(0)
            raise asyncio.CancelledError("internal sub-coro cancel")
        executed.append(msg.correlation_id)

    mgr = SessionMailboxManager(executor)
    f1 = mgr.dispatch(_msg("s1", "t1", correlation_id="ic1"))
    f2 = mgr.dispatch(_msg("s1", "t2", correlation_id="ic2"))

    with pytest.raises(TurnAbortedError) as err_info:
        await asyncio.wait_for(f1, timeout=1.0)
    assert err_info.value.reason != "服务正在关闭"

    # ic2 必须被同一存活消费者正常执行，绝不能永久挂死
    await asyncio.wait_for(f2, timeout=1.0)
    assert executed == ["ic2"]
    assert mgr.is_busy("s1") is False
    await mgr.aclose()

    # 若消费者协程本身被外部强制取消，队列中剩余项也必须立即以 TurnAbortedError 结算而非永久挂死
    started = asyncio.Event()

    # 首个回合阻塞等待消费者被外部取消
    async def hang_executor(_msg_item: InboundMessage) -> None:
        started.set()
        await asyncio.sleep(30.0)

    mb = SessionMailbox("s_abort", hang_executor)
    fa = mb.enqueue(_msg("s_abort", "a", correlation_id="ca"))
    fb = mb.enqueue(_msg("s_abort", "b", correlation_id="cb"))
    await asyncio.wait_for(started.wait(), timeout=1.0)
    consumer = mb._consumer_task
    assert consumer is not None
    consumer.cancel()
    with pytest.raises(TurnAbortedError):
        await asyncio.wait_for(fa, timeout=1.0)
    with pytest.raises(TurnAbortedError):
        await asyncio.wait_for(fb, timeout=1.0)
    assert mb.is_busy() is False
    await mb.aclose()


# 验证 SessionMailbox / SessionMailboxManager.abort_and_wait：空闲快返、流中取消、shielded 边界等待、中止通知回收与选择性取消
async def test_session_mailbox_abort_and_wait_midstream_shielded_and_notify_drain() -> None:
    bus = EventBus()
    turn_errors: list[TurnError] = []

    # 收集总线收到的 TurnError，验证 abort_and_wait 返回前已完成中止通知广播
    async def _on_err(ev: BaseEvent) -> None:
        if isinstance(ev, TurnError):
            await asyncio.sleep(0.01)
            turn_errors.append(ev)

    bus.subscribe(TurnError, _on_err)

    active_started = asyncio.Event()
    shield_entered = asyncio.Event()
    release_shield = asyncio.Event()
    completed: list[str] = []

    # 模拟普通流中阻塞、shielded 不可打断收尾及常规回合三类执行体
    async def executor(msg: InboundMessage) -> None:
        if msg.correlation_id == "stream-block":
            active_started.set()
            await asyncio.Future()
        elif msg.correlation_id == "shielded-turn":
            shield_entered.set()

            # 不可半途取消的屏蔽落库子任务
            async def _shielded_commit() -> None:
                await release_shield.wait()
                completed.append(msg.correlation_id)

            commit_task = asyncio.create_task(_shielded_commit())
            while True:
                try:
                    await asyncio.shield(commit_task)
                    return
                except asyncio.CancelledError:
                    if commit_task.done():
                        return
        else:
            completed.append(msg.correlation_id)

    mgr = SessionMailboxManager(executor, bus=bus)
    try:
        # 1. 不存在/空闲会话立即返回 False
        assert await mgr.abort_and_wait("nonexistent") is False

        # 2. 流中在途 + 排队消息：abort_and_wait 清空队列、取消在途并等待 mailbox-abort-notify 全部落地
        f_stream = mgr.dispatch(_msg("s1", "m1", correlation_id="stream-block"))
        f_q = mgr.dispatch(_msg("s1", "m2", correlation_id="queued-1"))
        await asyncio.wait_for(active_started.wait(), timeout=1.0)
        assert await mgr.abort_and_wait("s1", reason="开启新对话", clear_pending=True) is True
        assert f_stream.done() and f_q.done()
        assert mgr.is_busy("s1") is False
        assert {ev.correlation_id for ev in turn_errors} == {"stream-block", "queued-1"}

        # 3. 已进入 shielded commit 阶段 + 排队消息：abort_and_wait 必须等待屏蔽落库完结，同时立即清退排队消息
        turn_errors.clear()
        f_shield = mgr.dispatch(_msg("s1", "m3", correlation_id="shielded-turn"))
        f_q2 = mgr.dispatch(_msg("s1", "m4", correlation_id="queued-2"))
        await asyncio.wait_for(shield_entered.wait(), timeout=1.0)

        wait_task = asyncio.create_task(
            mgr.abort_and_wait("s1", reason="开启新对话", clear_pending=True)
        )
        await asyncio.sleep(0.02)
        assert not wait_task.done()
        with pytest.raises(TurnAbortedError):
            await asyncio.wait_for(f_q2, timeout=1.0)

        release_shield.set()
        assert await asyncio.wait_for(wait_task, timeout=1.0) is True
        await asyncio.wait_for(f_shield, timeout=1.0)
        assert completed == ["shielded-turn"]
        assert mgr.is_busy("s1") is False

        # 4. target_correlation_id 不匹配时不误杀且不阻塞；clear_pending=False 时只等当前回合不阻塞后续排队回合
        active_started.clear()
        f_a = mgr.dispatch(_msg("s1", "m5", correlation_id="stream-block"))
        f_b = mgr.dispatch(_msg("s1", "m6", correlation_id="normal-after"))
        await asyncio.wait_for(active_started.wait(), timeout=1.0)
        assert await mgr.abort_and_wait("s1", target_correlation_id="other-id", clear_pending=False) is False
        assert not f_a.done()
        assert await mgr.abort_and_wait("s1", clear_pending=False) is True
        with pytest.raises(TurnAbortedError):
            await asyncio.wait_for(f_a, timeout=1.0)
        await asyncio.wait_for(f_b, timeout=1.0)
        assert "normal-after" in completed
    finally:
        await mgr.aclose()
        await bus.aclose()
