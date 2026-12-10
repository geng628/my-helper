"""Issue #200 专项测试：空闲记忆沉淀周期接入与 LRU 封顶、停机有界等待沉淀、CLI 退出冲刷与非阻塞输入。"""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import threading
import time
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from personal_assistant.ai import (
    AssistantMessage,
    AssistantMessageEvent,
    Context,
    StreamDone,
    StreamOptions,
    TextDelta,
    TokenUsage,
)
from personal_assistant.assistant import cli as cli_mod
from personal_assistant.assistant import consolidator as consolidator_mod
from personal_assistant.assistant.app import AssistantApp
from personal_assistant.assistant.async_bg_runner import AsyncBackgroundRunner
from personal_assistant.assistant.consolidator import (
    BackgroundConsolidator,
    ConsolidationPolicy,
    MemoryConsolidator,
)
from personal_assistant.assistant.db import StateStore
from personal_assistant.assistant.events import StateChanged
from personal_assistant.assistant.memory import MemoryStore
from personal_assistant.assistant.runtime import AssistantRuntime


# 按预设回复序列吐出流式事件的轻量异步假模型（可选延迟或挂起门控以验证优雅等待与有界取消）
class _ControlledStreamLLM:
    last_usage: TokenUsage | None = None

    # 初始化回复队列、可选响应延迟、挂起事件与取消/关闭观测标志
    def __init__(
        self,
        replies: list[str],
        *,
        delay_seconds: float = 0.0,
        hang_forever: bool = False,
    ) -> None:
        self._replies = list(replies)
        self._delay_seconds = delay_seconds
        self._hang_forever = hang_forever
        self.started = asyncio.Event()
        self.cancelled = asyncio.Event()
        self.stream_closed = asyncio.Event()
        self.calls = 0

    # 流式产生单个回复或受控挂起，并在 finally 标记底层流已关闭
    async def stream(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AsyncIterator[AssistantMessageEvent]:
        del context, options
        self.calls += 1
        self.started.set()
        try:
            if self._hang_forever:
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    self.cancelled.set()
                    raise
            if self._delay_seconds > 0.0:
                await asyncio.sleep(self._delay_seconds)
            text = self._replies.pop(0) if self._replies else json.dumps({"memories": []})
            msg = AssistantMessage.from_text(text, stop_reason="stop")
            if text:
                yield TextDelta(content_index=0, text=text, partial=msg)
            yield StreamDone(reason="stop", message=msg)
        finally:
            self.stream_closed.set()

    # 满足 ModelInvoker 协议的非流式入口
    async def complete(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AssistantMessage:
        async for ev in self.stream(context, options):
            if isinstance(ev, StreamDone):
                return ev.message
        raise AssertionError("未收到 StreamDone 事件")

    # 异步关闭空实现
    async def aclose(self) -> None:
        return None


# 有界轮询辅助函数：等待条件成立而不依赖固定长 sleep
async def _wait_until(predicate: object, *, timeout: float = 3.0) -> bool:
    assert callable(predicate)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.01)
    return bool(predicate())


# 1) 验证 BackgroundConsolidator._last_activity 受 LRU 上限约束、参数校验严格且支持常量上限覆盖
async def test_background_consolidator_last_activity_lru_bounded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert hasattr(consolidator_mod, "MAX_TRACKED_SESSIONS")
    assert consolidator_mod.MAX_TRACKED_SESSIONS == 256

    state = await StateStore.open(tmp_path / "data" / "state" / "chat.sqlite3")
    memory = MemoryStore(tmp_path / "data")
    try:
        llm = _ControlledStreamLLM([])
        cons = MemoryConsolidator(state, memory, llm)

        with pytest.raises(ValueError, match="max_tracked_sessions"):
            BackgroundConsolidator(cons, max_tracked_sessions=0)
        with pytest.raises(ValueError, match="max_tracked_sessions"):
            BackgroundConsolidator(cons, max_tracked_sessions=True)

        now = [100.0]
        bg = BackgroundConsolidator(cons, clock=lambda: now[0], max_tracked_sessions=3)
        bg.touch_session("s0")
        now[0] = 101.0
        bg.touch_session("s1")
        now[0] = 102.0
        bg.touch_session("s2")
        # 满容时再次触达中间键 s1：绝不可误淘汰 s0，且须将 s1 移至 MRU 尾部
        now[0] = 103.0
        bg.touch_session("s1")
        assert list(bg._last_activity.keys()) == ["s0", "s2", "s1"]  # noqa: SLF001
        # 再触达 s0 刷新其 LRU 位置，随后插入新键 s3 应淘汰真正最久未访问的 s2
        now[0] = 104.0
        bg.touch_session("s0")
        assert list(bg._last_activity.keys()) == ["s2", "s1", "s0"]  # noqa: SLF001
        now[0] = 105.0
        bg.touch_session("s3")

        assert list(bg._last_activity.keys()) == ["s1", "s0", "s3"]  # noqa: SLF001
        assert len(bg._last_activity) == 3  # noqa: SLF001
        await bg.aclose()

        # 未显式传 max_tracked_sessions 时遵循模块常量 MAX_TRACKED_SESSIONS
        monkeypatch.setattr(consolidator_mod, "MAX_TRACKED_SESSIONS", 4)
        bg_default = BackgroundConsolidator(cons, clock=lambda: now[0])
        for idx in range(10):
            now[0] += 1.0
            bg_default.touch_session(f"chat-{idx}")
        assert len(bg_default._last_activity) == 4  # noqa: SLF001
        assert list(bg_default._last_activity.keys()) == ["chat-6", "chat-7", "chat-8", "chat-9"]  # noqa: SLF001
        await bg_default.aclose()
    finally:
        await state.close()


# 2) 验证 AssistantRuntime 接入周期性空闲沉淀循环、自动触发落盘、隔离异常不崩退及支持 interval=0 关闭
async def test_runtime_idle_consolidator_loop_triggers_and_isolates_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_now = [1000.0]
    log_buf = io.StringIO()
    chat_llm = _ControlledStreamLLM(["收到，记下你的猫咪名字。"])
    cons_llm = _ControlledStreamLLM(
        [
            json.dumps(
                {
                    "memories": [
                        {
                            "topic": "facts",
                            "title": "事实备忘",
                            "index_summary": "宠物记录",
                            "operations": [{"op": "add", "text": "养了一只名叫麻薯的布偶猫。"}],
                        }
                    ]
                },
                ensure_ascii=False,
            )
        ]
    )
    app = await AssistantApp.create(
        data_root=tmp_path / "data",
        llm=chat_llm,
        consolidator_llm=cons_llm,
        consolidation_policy=ConsolidationPolicy(
            max_unconsolidated_messages=20,
            idle_seconds=300.0,
            min_idle_messages=2,
            min_batch_messages=4,
        ),
        auto_consolidate=True,
        auto_compact=False,
        clock=lambda: fake_now[0],
    )
    runtime = AssistantRuntime(
        app,
        scheduler_interval=60.0,
        watch_interval=0.0,
        idle_consolidate_interval=0.03,
        start_scheduler=False,
        start_watchman=False,
        log_stream=log_buf,
    )

    memory_events: list[StateChanged] = []
    unsub = runtime.bus.subscribe(
        StateChanged,
        lambda ev: memory_events.append(ev)
        if isinstance(ev, StateChanged) and ev.scope == "memory"
        else None,
    )
    try:
        # 注入一次携带敏感令牌的巡检异常，验证周期循环脱敏记日志后继续存活并处理后续空闲沉淀
        orig_schedule = app.schedule_idle_consolidations
        injected = {"boom": False}

        # 首次模拟瞬时异常，后续透传真实空闲沉淀调度
        async def _flaky_schedule_idle() -> list[str]:
            if not injected["boom"]:
                injected["boom"] = True
                raise RuntimeError("idle scan transient error Bearer tok-secret-idle-999")
            return await orig_schedule()

        monkeypatch.setattr(app, "schedule_idle_consolidations", _flaky_schedule_idle)

        async with runtime:
            assert runtime.idle_consolidator_loop is not None
            assert runtime.idle_consolidator_loop.is_running is True
            snap = await runtime.status_snapshot()
            rt_snap = snap["runtime"]
            assert isinstance(rt_snap, dict)
            assert rt_snap["idle_consolidator_running"] is True

            # 等待首次故障 tick 被捕获并脱敏记录，且循环继续运行
            assert await _wait_until(lambda: injected["boom"] and "巡检异常" in log_buf.getvalue(), timeout=2.0)
            assert "tok-secret-idle-999" not in log_buf.getvalue()
            assert "Bearer ***" in log_buf.getvalue()
            assert runtime.idle_consolidator_loop.is_running is True

            # 发送 1 轮短对话（低于 20 条上限阈值，不会立即触发阈值沉淀）
            turn = await app.chat("我养了一只叫麻薯的布偶猫", chat_id="idle-rt")
            assert turn["consolidation_scheduled"] is False
            await asyncio.sleep(0.08)
            assert (await app.state.get_consolidation_cursor("idle-rt"))["consolidated_until_id"] == 0

            # 推进时钟达到 idle_seconds=300s，无需手调 flush，运行时周期循环应自动完成沉淀落盘
            fake_now[0] += 300.0
            assert await _wait_until(
                lambda: (app.memory.memory_dir / "facts.md").is_file()
                and "麻薯" in (app.memory.memory_dir / "facts.md").read_text(encoding="utf-8"),
                timeout=3.0,
            )
            await app.wait_for_consolidation(timeout=2.0)
            assert (await app.state.get_consolidation_cursor("idle-rt"))["consolidated_until_id"] == 2
            assert any(ev.chat_id == "idle-rt" for ev in memory_events)

        assert runtime.idle_consolidator_loop.is_running is False
    finally:
        unsub()

    # 验证 idle_consolidate_interval=0 可在单测中显式关闭空闲沉淀循环
    app2 = await AssistantApp.create(data_root=tmp_path / "data2", auto_consolidate=True, auto_compact=False)
    rt2 = AssistantRuntime(
        app2,
        scheduler_interval=60.0,
        watch_interval=0.0,
        idle_consolidate_interval=0.0,
        start_scheduler=False,
        start_watchman=False,
    )
    async with rt2:
        assert rt2.idle_consolidator_loop is None
        snap2 = await rt2.status_snapshot()
        assert isinstance(snap2["runtime"], dict)
        assert snap2["runtime"]["idle_consolidator_running"] is False

    # 验证 auto_consolidate=False 时即使达到 idle_seconds 也绝不调用沉淀模型，且 start() 失败回滚会干净重建空闲循环
    clock3 = [100.0]
    unused_cons_llm = _ControlledStreamLLM([])
    app3 = await AssistantApp.create(
        data_root=tmp_path / "data3",
        llm=_ControlledStreamLLM(["答"]),
        consolidator_llm=unused_cons_llm,
        consolidation_policy=ConsolidationPolicy(idle_seconds=10.0, min_idle_messages=2),
        auto_consolidate=False,
        auto_compact=False,
        clock=lambda: clock3[0],
    )
    rt3 = AssistantRuntime(
        app3,
        scheduler_interval=60.0,
        watch_interval=0.0,
        idle_consolidate_interval=0.02,
        start_scheduler=False,
        start_watchman=False,
    )
    with monkeypatch.context() as mp:
        # 模拟安装信号阶段失败，验证已启动的 idle_consolidator_loop 被逆序关闭并重建以便后续重试启动
        def _boom_signals() -> None:
            raise RuntimeError("signal hook boom")

        mp.setattr(rt3, "install_signal_handlers", _boom_signals)
        with pytest.raises(RuntimeError, match="signal hook boom"):
            await rt3.start(install_signals=True)
    assert rt3.idle_consolidator_loop is not None
    assert rt3.idle_consolidator_loop.is_running is False

    async with rt3:
        assert rt3.idle_consolidator_loop.is_running is True
        await app3.chat("关闭自动沉淀时的短对话", chat_id="no-auto")
        clock3[0] += 60.0
        rt3.wake_idle_consolidator()
        await asyncio.sleep(0.06)
        assert unused_cons_llm.calls == 0


# 3) 验证 AsyncBackgroundRunner 与 AssistantApp/Runtime 停机有界优雅等待（快任务自然完成，卡死任务有界强杀）
async def test_aclose_graceful_drain_finishes_fast_task_and_cancels_stalled_task_within_bound(
    tmp_path: Path,
) -> None:
    # 3A: AsyncBackgroundRunner 直接测试 grace_timeout 语义与新任务拒收
    completed: list[str] = []
    fast_started = asyncio.Event()
    stalled_started = asyncio.Event()
    stalled_cancelled = asyncio.Event()

    # 判定任意会话均存在待执行任务
    async def _always_work(_cid: str) -> bool:
        return True

    # fast 在 0.06s 后自然完成；stalled 永久挂起直至被取消
    async def _run_task(cid: str) -> str:
        if cid == "fast":
            fast_started.set()
            await asyncio.sleep(0.06)
            return "fast-ok"
        stalled_started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            stalled_cancelled.set()
            raise
        return "unreachable"

    runner_fast: AsyncBackgroundRunner[str] = AsyncBackgroundRunner(
        kind="consolidation",
        task_prefix="test-grace",
        has_work_fn=_always_work,
        run_fn=_run_task,
        result_to_dict=lambda v: {"v": v},
        result_details=lambda v: {"v": v},
        usage_fn=lambda: None,
    )
    assert await runner_fast.maybe_schedule("fast", on_complete=lambda r: completed.append(r)) is True
    await asyncio.wait_for(fast_started.wait(), timeout=1.0)
    close_task = asyncio.create_task(runner_fast.aclose(timeout=1.5, grace_timeout=1.0))
    await asyncio.sleep(0)
    # 停机宽限等待期间必须立即拒绝新派发
    assert await runner_fast.maybe_schedule("new-during-grace") is False
    await asyncio.wait_for(close_task, timeout=1.5)
    assert completed == ["fast-ok"]
    assert runner_fast.status()["last_result"] == {"v": "fast-ok"}

    with pytest.raises(ValueError, match="grace_timeout"):
        await runner_fast.aclose(timeout=1.0, grace_timeout=-0.1)
    with pytest.raises(ValueError, match="grace_timeout"):
        await runner_fast.aclose(timeout=1.0, grace_timeout=float("nan"))

    # grace_timeout=0 时保持立刻取消（零等待）
    runner_imm: AsyncBackgroundRunner[str] = AsyncBackgroundRunner(
        kind="consolidation",
        task_prefix="test-imm",
        has_work_fn=_always_work,
        run_fn=_run_task,
        result_to_dict=lambda v: {"v": v},
        result_details=lambda v: {"v": v},
        usage_fn=lambda: None,
    )
    assert await runner_imm.maybe_schedule("stalled") is True
    await asyncio.wait_for(stalled_started.wait(), timeout=1.0)
    t_imm = time.monotonic()
    await runner_imm.aclose(timeout=1.0, grace_timeout=0.0)
    assert time.monotonic() - t_imm < 0.3
    assert stalled_cancelled.is_set() is True

    # 停机宽限等待中途外部取消 aclose() 本身时，也必须顺带取消在途任务并清空状态表
    stalled_started.clear()
    stalled_cancelled.clear()
    runner_cancel_mid: AsyncBackgroundRunner[str] = AsyncBackgroundRunner(
        kind="consolidation",
        task_prefix="test-cancel-mid",
        has_work_fn=_always_work,
        run_fn=_run_task,
        result_to_dict=lambda v: {"v": v},
        result_details=lambda v: {"v": v},
        usage_fn=lambda: None,
    )
    assert await runner_cancel_mid.maybe_schedule("stalled") is True
    await asyncio.wait_for(stalled_started.wait(), timeout=1.0)
    mid_close_task = asyncio.create_task(runner_cancel_mid.aclose(timeout=5.0, grace_timeout=4.0))
    await asyncio.sleep(0.02)
    mid_close_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await mid_close_task
    await asyncio.wait_for(stalled_cancelled.wait(), timeout=1.0)
    assert runner_cancel_mid.status()["running_sessions"] == []

    # 3B: AssistantRuntime.aclose 端到端优雅等待在途快速沉淀落盘
    fast_cons_llm = _ControlledStreamLLM(
        [
            json.dumps(
                {
                    "memories": [
                        {
                            "topic": "projects",
                            "title": "项目决策",
                            "index_summary": "优雅停机验证",
                            "operations": [{"op": "add", "text": "停机前成功保住了在途记忆沉淀。"}],
                        }
                    ]
                },
                ensure_ascii=False,
            )
        ],
        delay_seconds=0.08,
    )
    app_fast = await AssistantApp.create(
        data_root=tmp_path / "grace_fast",
        llm=_ControlledStreamLLM(["答1", "答2"]),
        consolidator_llm=fast_cons_llm,
        consolidation_policy=ConsolidationPolicy(
            max_unconsolidated_messages=4,
            keep_recent_messages=0,
            min_batch_messages=2,
        ),
        auto_consolidate=True,
        auto_compact=False,
    )
    rt_fast = AssistantRuntime(
        app_fast,
        scheduler_interval=60.0,
        watch_interval=0.0,
        idle_consolidate_interval=0.0,
        start_scheduler=False,
        start_watchman=False,
    )
    await rt_fast.start()
    await app_fast.chat("第一句", chat_id="g-fast")
    turn2 = await app_fast.chat("第二句", chat_id="g-fast")
    assert turn2["consolidation_scheduled"] is True
    await asyncio.wait_for(fast_cons_llm.started.wait(), timeout=1.0)

    # 在途沉淀仍在 0.08s 延迟中立即调用 runtime.aclose()，必须等待其自然写盘完成
    await rt_fast.aclose(timeout=2.0)
    projects_md = tmp_path / "grace_fast" / "memory" / "projects.md"
    assert projects_md.is_file()
    assert "停机前成功保住了在途记忆沉淀" in projects_md.read_text(encoding="utf-8")
    reopened = await StateStore.open(tmp_path / "grace_fast" / "state" / "chat_history.sqlite3")
    try:
        assert (await reopened.get_consolidation_cursor("g-fast"))["consolidated_until_id"] == 4
    finally:
        await reopened.close()

    # 3C: 卡死的在途沉淀在 runtime.aclose(timeout=0.35) 内必须有界强杀、关闭底层流且不推进游标
    hung_cons_llm = _ControlledStreamLLM([], hang_forever=True)
    app_hung = await AssistantApp.create(
        data_root=tmp_path / "grace_hung",
        llm=_ControlledStreamLLM(["答1", "答2"]),
        consolidator_llm=hung_cons_llm,
        consolidation_policy=ConsolidationPolicy(
            max_unconsolidated_messages=4,
            keep_recent_messages=0,
            min_batch_messages=2,
        ),
        auto_consolidate=True,
        auto_compact=False,
    )
    rt_hung = AssistantRuntime(
        app_hung,
        scheduler_interval=60.0,
        watch_interval=0.0,
        idle_consolidate_interval=0.0,
        start_scheduler=False,
        start_watchman=False,
    )
    await rt_hung.start()
    await app_hung.chat("卡死测试1", chat_id="g-hung")
    turn_h2 = await app_hung.chat("卡死测试2", chat_id="g-hung")
    assert turn_h2["consolidation_scheduled"] is True
    await asyncio.wait_for(hung_cons_llm.started.wait(), timeout=1.0)

    t0 = time.monotonic()
    await rt_hung.aclose(timeout=0.35)
    elapsed = time.monotonic() - t0
    assert elapsed < 0.9, f"卡死沉淀未在有界超时内取消：耗时 {elapsed:.2f}s"
    assert hung_cons_llm.cancelled.is_set() is True
    assert hung_cons_llm.stream_closed.is_set() is True
    reopened_hung = await StateStore.open(tmp_path / "grace_hung" / "state" / "chat_history.sqlite3")
    try:
        assert (await reopened_hung.get_consolidation_cursor("g-hung"))["consolidated_until_id"] == 0
    finally:
        await reopened_hung.close()


# 4) 验证 CLI 生产入口 _run_chat_command -> run_repl(app) 退出时真正执行短对话记忆冲刷并关闭 app
async def test_cli_run_chat_command_flushes_consolidation_on_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chat_llm = _ControlledStreamLLM(["记下了你喜欢手冲咖啡。"])
    cons_llm = _ControlledStreamLLM(
        [
            json.dumps(
                {
                    "memories": [
                        {
                            "topic": "preferences",
                            "title": "个人偏好",
                            "index_summary": "咖啡偏好",
                            "operations": [{"op": "add", "text": "偏爱浅烘耶加雪菲手冲咖啡。"}],
                        }
                    ]
                },
                ensure_ascii=False,
            )
        ]
    )
    data_root = tmp_path / "cli_flush_data"
    closed_flag = [False]

    # 构造启用 auto_consolidate 的真实 AssistantApp 并追踪 aclose 调用
    async def _fake_build_app(**_kw: object) -> AssistantApp:
        app = await AssistantApp.create(
            data_root=data_root,
            project_root=tmp_path,
            llm=chat_llm,
            consolidator_llm=cons_llm,
            consolidation_policy=ConsolidationPolicy(
                max_unconsolidated_messages=20,
                min_idle_messages=2,
                min_batch_messages=4,
            ),
            auto_consolidate=True,
            auto_compact=False,
        )
        orig_aclose = app.aclose

        # 记录关闭动作后委托原始释放
        async def _tracked_aclose() -> None:
            closed_flag[0] = True
            await orig_aclose()

        monkeypatch.setattr(app, "aclose", _tracked_aclose)
        return app

    inputs = iter(["我平时偏爱浅烘耶加雪菲手冲咖啡", "exit"])
    monkeypatch.setattr(cli_mod, "build_app", _fake_build_app)
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))

    args = argparse.Namespace(data=str(data_root), model=None, consolidator_model=None)
    await cli_mod._run_chat_command(args, tmp_path / "cfg")  # noqa: SLF001

    assert closed_flag[0] is True
    assert cons_llm.calls == 1
    pref_md = data_root / "memory" / "preferences.md"
    assert pref_md.is_file()
    assert "耶加雪菲" in pref_md.read_text(encoding="utf-8")
    reopened = await StateStore.open(data_root / "state" / "chat_history.sqlite3")
    try:
        assert (await reopened.get_consolidation_cursor("cli"))["consolidated_until_id"] == 2
    finally:
        await reopened.close()

    # 验证 flush_on_exit=False 可显式跳过退出冲刷，且自定义同步 input_fn 保持兼容
    cons_skip = _ControlledStreamLLM([])
    app_skip = await AssistantApp.create(
        data_root=tmp_path / "cli_no_flush",
        llm=_ControlledStreamLLM(["收到"]),
        consolidator_llm=cons_skip,
        consolidation_policy=ConsolidationPolicy(max_unconsolidated_messages=20, min_idle_messages=2),
        auto_consolidate=True,
        auto_compact=False,
    )
    sync_inputs = iter(["一条不冲刷的消息", "exit"])
    out_skip = io.StringIO()
    try:
        await cli_mod.run_repl(
            app_skip,
            input_fn=lambda _p: next(sync_inputs),
            output_stream=out_skip,
            flush_on_exit=False,
        )
        assert "助手> 收到" in out_skip.getvalue()
        assert cons_skip.calls == 0
    finally:
        await app_skip.aclose()


# 5) 验证 CLI 默认 input 不阻塞事件循环、支持同步/异步 input_fn，并干净处理 EOF/KeyboardInterrupt/CancelledError
async def test_cli_default_input_non_blocking_and_interrupt_handling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 5A: 默认 stdin input_fn=None 经 asyncio.to_thread 卸载，等待输入期间同循环并发协程可正常推进
    input_active = threading.Event()
    allow_input_return = threading.Event()
    unblocked_by_loop = [False]
    ticks_during_input = [0]

    # 模拟阻塞在终端输入上的 builtins.input（若跑在事件循环线程则会冻住并发协程直至超时）
    def _blocking_builtin_input(_prompt: str = "") -> str:
        input_active.set()
        try:
            unblocked_by_loop[0] = allow_input_return.wait(timeout=0.4)
        finally:
            input_active.clear()
        return "exit"

    monkeypatch.setattr("builtins.input", _blocking_builtin_input)
    app = await AssistantApp.create(
        data_root=tmp_path / "cli_nonblock",
        llm=_ControlledStreamLLM([]),
        auto_consolidate=False,
        auto_compact=False,
    )
    out_buf = io.StringIO()

    # 在事件循环上持续递增计数：仅在 input 仍处于阻塞期时计数，达 5 次后放行输入退出
    async def _concurrent_ticker() -> None:
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline:
            if input_active.is_set():
                ticks_during_input[0] += 1
                if ticks_during_input[0] >= 5:
                    allow_input_return.set()
                    return
            await asyncio.sleep(0.005)

    try:
        ticker = asyncio.create_task(_concurrent_ticker())
        try:
            await asyncio.wait_for(
                cli_mod.run_repl(app, output_stream=out_buf),
                timeout=2.0,
            )
        finally:
            allow_input_return.set()
            ticker.cancel()
            try:
                await ticker
            except asyncio.CancelledError:
                pass
        assert unblocked_by_loop[0] is True
        assert ticks_during_input[0] >= 5
        assert app.channels.get("cli") is None
    finally:
        await app.aclose()

    # 5B: 验证异步自定义 input_fn 正常对话、以及 EOFError / KeyboardInterrupt / CancelledError 干净退场
    for mode in ("eof", "kbd", "cancel"):
        app_case = await AssistantApp.create(
            data_root=tmp_path / f"cli_{mode}",
            llm=_ControlledStreamLLM(["收到"]),
            auto_consolidate=False,
            auto_compact=False,
        )
        case_out = io.StringIO()
        step = [0]
        prompt_reached = asyncio.Event()

        # 异步输入桩：首轮发送一句话，次轮按测试模式触发 EOF / KeyboardInterrupt / 等待外部取消
        async def _async_input(_prompt: str) -> str:
            step[0] += 1
            if step[0] == 1:
                return "你好"
            prompt_reached.set()
            if mode == "eof":
                raise EOFError
            if mode == "kbd":
                raise KeyboardInterrupt
            await asyncio.Future()
            return "unreachable"

        try:
            if mode == "cancel":
                repl_task = asyncio.create_task(
                    cli_mod.run_repl(app_case, input_fn=_async_input, output_stream=case_out)
                )
                await asyncio.wait_for(prompt_reached.wait(), timeout=2.0)
                repl_task.cancel()
                await asyncio.wait_for(repl_task, timeout=2.0)
            else:
                await asyncio.wait_for(
                    cli_mod.run_repl(app_case, input_fn=_async_input, output_stream=case_out),
                    timeout=2.0,
                )
            assert "助手> 收到" in case_out.getvalue()
            assert app_case.channels.get("cli") is None
        finally:
            await app_case.aclose()
