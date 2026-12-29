"""Layer 3 单线程 100% 事件驱动 AssistantRuntime 端到端单元测试。"""
from __future__ import annotations

import asyncio
import io
import json
import signal
import threading
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from personal_assistant.agent.tools import Tool, ToolUpdateCallback
from personal_assistant.ai import (
    AssistantMessage,
    AssistantMessageEvent,
    Context,
    StreamDone,
    StreamOptions,
    TextDelta,
    ThinkingBlock,
    ThinkingDelta as AiThinkingDelta,
    TokenUsage,
    ToolCall,
    ToolCallEnd,
    UserMessage,
)
from personal_assistant.assistant.app import AssistantApp
from personal_assistant.assistant.channels import ChannelAdapter
from personal_assistant.assistant.events import (
    BackgroundTaskCompleted,
    BaseEvent,
    ConfigReloadRequested,
    GuardDeniedError,
    InboundMessage,
    OutboundMessage,
    ScheduleFired,
    StateChanged,
    StreamDelta,
    ThinkingDelta,
    ToolStart,
    ToolStep,
    ToolUpdate,
    TurnAbortRequested,
    TurnError,
    TurnFinished,
    TurnStarted,
    WatchSignal,
)
from personal_assistant.assistant.mailbox import DEFAULT_MAX_QUEUE_SIZE, MailboxFullError
from personal_assistant.assistant.runtime import AssistantRuntime
from personal_assistant.assistant.watch_store import WatchEventDraft
from personal_assistant.assistant.watchman import WatchmanPolicy
from tests._fakes import MockChannel, ScriptedModelClient
from tests._harness import shanghai_dt, wait_until


def _feishu_channel(
    allowed_chat_id: str = "feishu:1001",
    *,
    lifecycle_log: list[str] | None = None,
    secret_token: str = "",
) -> MockChannel:
    return MockChannel.opaque(
        "feishu",
        allowed_chat_id=allowed_chat_id,
        receives_proactive_mirror=True,
        lifecycle_log=lifecycle_log,
        secret_token=secret_token,
    )


def _tool_and_stream_llm() -> ScriptedModelClient:
    tc_write = ToolCall(
        id="call_w1",
        name="write_file",
        arguments=json.dumps({"path": "reports/summary.txt", "content": "事件驱动微内核报告", "mode": "overwrite"}, ensure_ascii=False),
    )
    tc_prog = ToolCall(id="call_p1", name="demo_stream_tool", arguments=json.dumps({"note": "step-2"}, ensure_ascii=False))
    tc_send = ToolCall(id="call_s1", name="send_file", arguments=json.dumps({"path": "reports/summary.txt", "caption": "汇总报告"}, ensure_ascii=False))
    return ScriptedModelClient(
        [
            [
                AiThinkingDelta(content_index=0, text="先写入报告再回传给用户"),
                ToolCallEnd(content_index=1, tool_call=tc_write),
                StreamDone(reason="toolUse", message=AssistantMessage(blocks=(ThinkingBlock(text="先写入报告再回传给用户"), tc_write), stop_reason="toolUse")),
            ],
            [
                ToolCallEnd(content_index=0, tool_call=tc_prog),
                ToolCallEnd(content_index=1, tool_call=tc_send),
                StreamDone(reason="toolUse", message=AssistantMessage(blocks=(tc_prog, tc_send), stop_reason="toolUse")),
            ],
            [
                TextDelta(content_index=0, text="报告已"),
                TextDelta(content_index=0, text="生成并发送。"),
                StreamDone(reason="stop", message=AssistantMessage.from_text("报告已生成并发送。", stop_reason="stop")),
            ],
        ]
    )


class _BlockingThenFastLLM:
    last_usage: TokenUsage | None = None

    def __init__(self) -> None:
        self.calls = 0
        self.first_started = asyncio.Event()
        self.first_cancelled = asyncio.Event()
        self.prompts_seen: list[str] = []

    async def stream(self, context: Context, options: StreamOptions | None = None) -> AsyncIterator[AssistantMessageEvent]:
        del options
        self.calls += 1
        last_msg = context.messages[-1] if context.messages else None
        self.prompts_seen.append(last_msg.content if isinstance(last_msg, UserMessage) else "")
        if self.calls == 1:
            yield TextDelta(content_index=0, text="半截输出")
            self.first_started.set()
            try:
                await asyncio.sleep(30.0)
            except asyncio.CancelledError:
                self.first_cancelled.set()
                raise
            yield StreamDone(reason="stop", message=AssistantMessage.from_text("不应到达", stop_reason="stop"))
            return
        yield TextDelta(content_index=0, text="第二轮正常完成")
        yield StreamDone(reason="stop", message=AssistantMessage.from_text("第二轮正常完成", stop_reason="stop"))

    async def complete(self, context: Context, options: StreamOptions | None = None) -> AssistantMessage:
        del context, options
        return AssistantMessage.from_text("ok", stop_reason="stop")

    async def aclose(self) -> None:
        return None


# 1) 100% 事件驱动全链路：InboundMessage -> Mailbox -> App -> 工具/附件/流事件 -> ChannelRegistry 投递与广播脱敏
async def test_runtime_event_driven_inbound_tool_streaming_and_outbound_delivery(tmp_path: Path) -> None:
    threads_before = threading.active_count()
    local_ch, feishu_ch = MockChannel.local(), _feishu_channel()
    assert isinstance(local_ch, ChannelAdapter) and isinstance(feishu_ch, ChannelAdapter)

    app = await AssistantApp.create(data_root=tmp_path / "data", llm=_tool_and_stream_llm(), auto_consolidate=False, auto_compact=False)

    async def _demo_stream_tool(note: str, *, on_update: ToolUpdateCallback | None = None) -> str:
        if on_update is not None:
            on_update(f"progress:{note}", stream="status")
        return f"done:{note}"

    app._tool_registry.register(
        Tool(name="demo_stream_tool", description="演示进度流工具", parameters={"note": "备注"}, handler=_demo_stream_tool, accepted_context_keys=frozenset({"on_update"}))
    )
    runtime = AssistantRuntime(app, scheduler_interval=60.0, watch_interval=0.0, start_scheduler=False, start_watchman=False)
    runtime.register_channel(local_ch)
    runtime.register_channel(feishu_ch)

    seen_events: list[BaseEvent] = []
    unsub = runtime.bus.subscribe(BaseEvent, seen_events.append)
    try:
        async with runtime:
            assert runtime.is_running is True
            assert runtime.channels.foreign_chat_prefixes(exclude_channel_id="local") == ("feishu:",)
            await runtime.bus.publish(InboundMessage(chat_id="feishu:1001", channel_id="feishu", text="帮我生成并发送汇总报告", correlation_id="corr-e2e-1"))
            await asyncio.wait_for(feishu_ch.delivered_event.wait(), timeout=3.0)

            seen_types = [type(ev) for ev in seen_events]
            for expected_type in (TurnStarted, ThinkingDelta, ToolStart, ToolUpdate, ToolStep, StreamDelta, TurnFinished, OutboundMessage, StateChanged):
                assert expected_type in seen_types, f"缺少事件类型：{expected_type.__name__}"

            assert len(feishu_ch.delivered) == 1
            delivered = feishu_ch.delivered[0]
            assert (delivered.chat_id, delivered.text, delivered.source, delivered.origin_channel_id, delivered.correlation_id) == (
                "feishu:1001", "报告已生成并发送。", "chat", "feishu", "corr-e2e-1",
            )
            assert len(delivered.files) == 1 and delivered.files[0].rel_path == "reports/summary.txt" and delivered.files[0].caption == "汇总报告"
            assert local_ch.delivered == []

            sanitized = runtime.sanitize_event_for_broadcast(delivered)
            assert sanitized["chat_id"] == "feishu:***" and "text" not in sanitized
            dumped = json.dumps(sanitized, ensure_ascii=False)
            assert "报告已生成并发送。" not in dumped and "feishu:1001" not in dumped
            assert threading.active_count() <= threads_before + 1
    finally:
        unsub()


# 2) Pipe B 故障关闭入站鉴权守卫：未授权会话与伪造 channel_id 均硬拒绝、零 LLM 调用、零落库
async def test_runtime_pipe_b_channel_authorization_fail_closed(tmp_path: Path) -> None:
    llm = _tool_and_stream_llm()
    app = await AssistantApp.create(data_root=tmp_path / "data", llm=llm, auto_consolidate=False, auto_compact=False)
    runtime = AssistantRuntime(app, scheduler_interval=60.0, watch_interval=0.0, start_scheduler=False, start_watchman=False)
    runtime.register_channel(MockChannel.local())
    runtime.register_channel(_feishu_channel())

    turn_errors: list[TurnError] = []
    unsub = runtime.bus.subscribe(TurnError, lambda ev: turn_errors.append(ev) if isinstance(ev, TurnError) else None)
    try:
        async with runtime:
            await runtime.bus.publish(InboundMessage(chat_id="feishu:999", channel_id="feishu", text="越权访问", correlation_id="corr-unauth-1"))
            await runtime.bus.publish(InboundMessage(chat_id="feishu:1001", channel_id="local", text="通道伪造攻击", correlation_id="corr-spoof-1"))
            assert len(turn_errors) == 2
            assert (turn_errors[0].chat_id, turn_errors[0].error_kind, turn_errors[0].aborted, turn_errors[0].correlation_id) == (
                "feishu:999", "unauthorized", False, "corr-unauth-1",
            )
            assert turn_errors[1].error_kind == "unauthorized" and turn_errors[1].correlation_id == "corr-spoof-1"

            for bad_msg in (
                InboundMessage(chat_id="feishu:999", channel_id="feishu", text="直调越权"),
                InboundMessage(chat_id="feishu:1001", channel_id="local", text="直调伪造"),
            ):
                with pytest.raises(GuardDeniedError):
                    await runtime.dispatch_inbound(bad_msg)

            assert llm.calls == 0
            assert await app.state.count_messages("feishu:999") == 0
            assert await app.state.count_messages("feishu:1001") == 0
    finally:
        unsub()


# 3) Trap #4：TurnAbortRequested 携带 target_correlation_id 时陈旧取消不误杀、精准取消不毁排队回合
async def test_runtime_turn_abort_correlation_id_targeting_keeps_queue_alive(tmp_path: Path) -> None:
    llm = _BlockingThenFastLLM()
    app = await AssistantApp.create(data_root=tmp_path / "data", llm=llm, auto_consolidate=False, auto_compact=False)
    runtime = AssistantRuntime(app, scheduler_interval=60.0, watch_interval=0.0, start_scheduler=False, start_watchman=False)
    feishu_ch = _feishu_channel()
    runtime.register_channel(feishu_ch)

    errors: list[TurnError] = []
    unsub = runtime.bus.subscribe(TurnError, lambda ev: errors.append(ev) if isinstance(ev, TurnError) else None)
    try:
        async with runtime:
            fut1 = await runtime.dispatch_inbound(InboundMessage(chat_id="feishu:1001", channel_id="feishu", text="第一轮耗时任务", correlation_id="corr-active"))
            fut2 = await runtime.dispatch_inbound(InboundMessage(chat_id="feishu:1001", channel_id="feishu", text="第二轮后续问题", correlation_id="corr-next"))
            await asyncio.wait_for(llm.first_started.wait(), timeout=2.0)

            await runtime.bus.publish(TurnAbortRequested(chat_id="feishu:1001", reason="陈旧取消", clear_pending=False, target_correlation_id="corr-stale"))
            await asyncio.sleep(0.05)
            assert not fut1.done() and not llm.first_cancelled.is_set()

            await runtime.bus.publish(TurnAbortRequested(chat_id="feishu:1001", reason="精准中止第一轮", clear_pending=False, target_correlation_id="corr-active"))
            await asyncio.wait_for(llm.first_cancelled.wait(), timeout=2.0)
            await asyncio.wait_for(fut2, timeout=2.0)
            await asyncio.wait_for(feishu_ch.delivered_event.wait(), timeout=2.0)

            assert any(e.aborted and e.correlation_id == "corr-active" for e in errors)
            assert len(feishu_ch.delivered) == 1
            assert (feishu_ch.delivered[0].text, feishu_ch.delivered[0].correlation_id) == ("第二轮正常完成", "corr-next")
            assert await app.state.count_messages("feishu:1001") == 2
            assert [m["content"] for m in await app.state.active_messages("feishu:1001")] == ["第二轮后续问题", "第二轮正常完成"]
    finally:
        unsub()


# 4) 纯能力驱动主动路由：定时提醒（属主直达/跨端镜像/未授权屏蔽/离线降级 inbox）与值班唤醒零通道名硬编码
async def test_runtime_scheduler_and_watchman_channel_agnostic_routing_and_fallback(tmp_path: Path) -> None:
    clock = {"now": shanghai_dt(2026, 12, 7, 9, 0)}
    target_event_id = {"id": "evt_ci_1"}

    def _watch_responder(client: ScriptedModelClient, context: Context, _opts: StreamOptions | None) -> object:
        if not context.tools:
            return json.dumps({"decisions": [{"id": target_event_id["id"], "action": "wake", "reason": "检测到高优先级构建告警"}]}, ensure_ascii=False)
        if client.calls == 2:
            tc = ToolCall(id="call_push_1", name="push_message", arguments=json.dumps({"text": "CI 流水线告警已发现，请查阅。"}, ensure_ascii=False))
            return [ToolCallEnd(content_index=0, tool_call=tc), StreamDone(reason="toolUse", message=AssistantMessage(blocks=(tc,), stop_reason="toolUse"))]
        return "已推送值班告警。"

    watch_llm = ScriptedModelClient(_watch_responder)
    app = await AssistantApp.create(
        data_root=tmp_path / "data", llm=watch_llm, watch_llm=watch_llm, auto_consolidate=False, auto_compact=False, now_fn=lambda: clock["now"],
    )
    local_ch, feishu_ch = MockChannel.local(), _feishu_channel()
    runtime = AssistantRuntime(
        app, scheduler_interval=0.03, watch_interval=60.0, watch_policy=WatchmanPolicy(max_wakes_per_day=5, daily_review_time=""),
        start_scheduler=True, start_watchman=False,
    )
    runtime.register_channel(local_ch)
    runtime.register_channel(feishu_ch)

    sched_events: list[ScheduleFired] = []
    watch_events: list[WatchSignal] = []
    unsub_s = runtime.bus.subscribe(ScheduleFired, lambda ev: sched_events.append(ev) if isinstance(ev, ScheduleFired) else None)
    unsub_w = runtime.bus.subscribe(WatchSignal, lambda ev: watch_events.append(ev) if isinstance(ev, WatchSignal) else None)
    try:
        async with runtime:
            j_feishu = app.schedule_store.add_job(chat_id="feishu:1001", kind="notify", schedule_type="once", spec="2026-12-07 09:05", payload="飞书专属会议提醒")
            j_local = app.schedule_store.add_job(chat_id="local:main", kind="notify", schedule_type="once", spec="2026-12-07 09:05", payload="本地日程同步镜像")
            j_unauth = app.schedule_store.add_job(chat_id="feishu:999", kind="notify", schedule_type="once", spec="2026-12-07 09:05", payload="未授权外部会话绝不触发")

            clock["now"] = shanghai_dt(2026, 12, 7, 9, 6)
            runtime.wake_scheduler()
            assert await wait_until(
                lambda: app.schedule_store.get_job(j_feishu.job_id).status == "completed" and app.schedule_store.get_job(j_local.job_id).status == "completed",
                timeout=3.0,
            )
            assert any(m.text == "飞书专属会议提醒" for m in feishu_ch.delivered)
            assert any(m.text == "本地日程同步镜像" for m in feishu_ch.delivered)
            assert any(m.text == "本地日程同步镜像" for m in local_ch.delivered)
            assert app.schedule_store.get_job(j_unauth.job_id).status == "active"
            assert not any("未授权外部会话" in m.text for m in feishu_ch.delivered)
            assert {ev.job_id for ev in sched_events} == {j_feishu.job_id, j_local.job_id}

            # 远程通道不可用时：本地直达 + 摘要降级落 watch/inbox.md
            feishu_ch.ready = False
            j_fallback = app.schedule_store.add_job(chat_id="local:main", kind="notify", schedule_type="once", spec="2026-12-07 09:10", payload="远程离线降级待看提醒")
            clock["now"] = shanghai_dt(2026, 12, 7, 9, 11)
            await app._on_jobs_changed("local:main", "added")
            assert await wait_until(lambda: app.schedule_store.get_job(j_fallback.job_id).status == "completed", timeout=3.0)
            assert "远程离线降级待看提醒" in app.watch_store.read_inbox()

            # 恢复远程通道就绪：Watchman 动态路由至 feishu:1001 并发出 WatchSignal
            feishu_ch.ready = True
            emitted = app.watch_store.emit_many([WatchEventDraft(source="probe:ci", key="build-42", title="主干 CI 构建失败", text="unit test failed")])
            target_event_id["id"] = emitted[0].id
            report = await runtime.watchman_engine.tick()
            assert report.waked == 1 and report.pushed == 1
            assert any(m.text == "CI 流水线告警已发现，请查阅。" for m in feishu_ch.delivered)
            assert any(ev.action == "wake" for ev in watch_events)
    finally:
        unsub_s()
        unsub_w()


# 5) BackgroundTaskCompleted 事件脱敏投递、主从镜像、SQLite 投影与通道失败降级兜底
async def test_runtime_background_task_completed_redaction_delivery_and_fallback(tmp_path: Path) -> None:
    secret_val = "BG-SECRET-KEY-98765"
    log_buf = io.StringIO()
    app = await AssistantApp.create(data_root=tmp_path / "data", auto_consolidate=False, auto_compact=False)
    app.bus.redactor.register_supplier(lambda: (secret_val,))
    runtime = AssistantRuntime(app, scheduler_interval=60.0, watch_interval=0.0, start_scheduler=False, start_watchman=False, log_stream=log_buf)
    local_ch, feishu_ch = MockChannel.local(), _feishu_channel()
    runtime.register_channel(local_ch)
    runtime.register_channel(feishu_ch)

    task_states: list[StateChanged] = []
    unsub = runtime.bus.subscribe(StateChanged, lambda ev: task_states.append(ev) if isinstance(ev, StateChanged) and ev.scope == "tasks" else None)
    try:
        async with runtime:
            await runtime.bus.publish(
                BackgroundTaskCompleted(
                    execution_id=42, chat_id="local:main", command=f"python run.py --token {secret_val}",
                    status="completed", exit_code=0, duration_ms=125.0, output_tail=f"finished with {secret_val}", correlation_id="corr-bg-42",
                )
            )
            assert len(local_ch.delivered) == 1 and len(feishu_ch.delivered) == 1
            text = local_ch.delivered[0].text
            assert "[后台命令完成] #42" in text and secret_val not in text and secret_val not in feishu_ch.delivered[0].text
            assert any(ev.detail == "bg_task:42:completed" for ev in task_states)
            assert any(m["source"] == "proactive" and "[后台命令完成] #42" in str(m["content"]) for m in await app.state.active_messages("local:main"))

            local_ch.fail_deliver = True
            await runtime.bus.publish(
                BackgroundTaskCompleted(
                    execution_id=43, chat_id="local:main", command=f"build --key {secret_val}", status="failed", exit_code=1, duration_ms=50.0, output_tail="err",
                )
            )
            inbox = app.watch_store.read_inbox()
            assert "[后台命令完成] #43" in inbox and secret_val not in inbox and secret_val not in log_buf.getvalue()
            assert any("[后台命令完成] #43" in str(m["content"]) for m in await app.state.active_messages("local:main"))
    finally:
        unsub()


# 6) ConfigReloadRequested、启动中途异常回滚、原生信号挂载卸载、SystemShutdown 与幂等 LIFO 停机
async def test_runtime_config_reload_signals_rollback_and_lifo_teardown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lifecycle_log: list[str] = []
    secret_ch_tok = "FEISHU-SECRET-TOKEN-777"
    app = await AssistantApp.create(data_root=tmp_path / "data", auto_consolidate=False, auto_compact=False)
    app.bus.redactor.register_supplier(lambda: (secret_ch_tok,))
    runtime = AssistantRuntime(app, scheduler_interval=5.0, watch_interval=5.0, start_scheduler=True, start_watchman=True)
    runtime.register_channel(MockChannel.local(lifecycle_log=lifecycle_log))
    runtime.register_channel(_feishu_channel(lifecycle_log=lifecycle_log, secret_token=secret_ch_tok))

    assert runtime.watchman_service is not None
    with monkeypatch.context() as mp:
        mp.setattr(runtime.watchman_service, "start", lambda: (_ for _ in ()).throw(RuntimeError("watchman start boom")))
        with pytest.raises(RuntimeError, match="watchman start boom"):
            await runtime.start()

    assert runtime.is_running is False and runtime.scheduler_service.is_running is False
    assert lifecycle_log == ["start:local", "start:feishu", "stop:feishu", "stop:local"]
    lifecycle_log.clear()

    state_events: list[StateChanged] = []
    unsub = runtime.bus.subscribe(StateChanged, lambda ev: state_events.append(ev) if isinstance(ev, StateChanged) else None)
    try:
        await runtime.start(install_signals=True)
        assert runtime.is_running and runtime.scheduler_service.is_running and runtime.watchman_service.is_running
        assert signal.SIGINT in runtime._installed_signals and signal.SIGTERM in runtime._installed_signals

        snap = await runtime.status_snapshot()
        assert secret_ch_tok not in json.dumps(snap, ensure_ascii=False)
        runtime_info = snap["runtime"]
        assert isinstance(runtime_info, dict) and runtime_info == {
            "running": True, "scheduler_running": True, "watchman_running": True, "idle_consolidator_running": True, "channels_count": 2,
        }

        await runtime.bus.publish(ConfigReloadRequested(scope="watch", reason="user_edit"))
        await runtime.bus.publish(ConfigReloadRequested(scope="channels", target="feishu"))
        assert any(e.scope == "watch" and e.detail == "reload" for e in state_events)
        assert any(e.scope == "channels" and e.detail == "feishu" for e in state_events)

        waiter = asyncio.create_task(runtime.wait_until_shutdown())
        await asyncio.sleep(0)
        assert not waiter.done()
        await runtime.request_shutdown("测试主动停机")
        await asyncio.wait_for(waiter, timeout=1.0)

        await runtime.aclose()
        await runtime.aclose()
        assert not runtime.is_running and runtime._installed_signals == []
        assert not runtime.scheduler_service.is_running and not runtime.watchman_service.is_running
        assert app._schedule_change_hook is None
        assert lifecycle_log == ["start:local", "start:feishu", "stop:feishu", "stop:local"]
        with pytest.raises(RuntimeError, match="已关闭"):
            await runtime.start()
    finally:
        unsub()
        await runtime.aclose()


# 7) 回归测试：aclose() 严格 LIFO 先停值班/调度再停通道，且停机后直调 dispatch_inbound 故障关闭
async def test_runtime_aclose_lifo_stops_proactive_loops_before_channels_and_rejects_inbound(tmp_path: Path) -> None:
    clock = {"now": shanghai_dt(2026, 12, 7, 10, 0)}
    app = await AssistantApp.create(data_root=tmp_path / "data", auto_consolidate=False, auto_compact=False, now_fn=lambda: clock["now"])
    runtime = AssistantRuntime(
        app, scheduler_interval=0.01, watch_interval=0.05, watch_policy=WatchmanPolicy(max_wakes_per_day=5, daily_review_time=""),
        start_scheduler=True, start_watchman=True,
    )
    deliver_after_stop = [0]
    loops_inactive_before_channel_stop = [False]

    class _SlowStoppingChannel(MockChannel):
        def __init__(self) -> None:
            super().__init__("feishu", chat_prefixes=("feishu:",), allowed_chat_id="feishu:1001", receives_proactive_mirror=True)
            self.stopped = False

        async def deliver(self, event: OutboundMessage) -> None:
            if self.stopped:
                deliver_after_stop[0] += 1
                raise RuntimeError("deliver called on stopped channel")
            await super().deliver(event)

        async def stop(self) -> None:
            self.stopped = True
            loops_inactive_before_channel_stop[0] = (
                not runtime.scheduler_service.is_running and (runtime.watchman_service is None or not runtime.watchman_service.is_running)
            )
            await asyncio.sleep(0.08)
            await super().stop()

    runtime.register_channel(_SlowStoppingChannel())
    try:
        await runtime.start()
        job = app.schedule_store.add_job(chat_id="feishu:1001", kind="notify", schedule_type="once", spec="2026-12-07 10:05", payload="停机竞态定时提醒")
        clock["now"] = shanghai_dt(2026, 12, 7, 10, 6)
        await runtime.aclose(timeout=2.0, close_app=False)

        assert loops_inactive_before_channel_stop[0] is True and deliver_after_stop[0] == 0
        assert app.schedule_store.get_job(job.job_id).last_error == ""
        with pytest.raises(GuardDeniedError):
            await runtime.dispatch_inbound(InboundMessage(chat_id="feishu:1001", channel_id="feishu", text="停机后延迟到达消息"))
    finally:
        await runtime.aclose(close_app=True)
        await app.aclose()


# 8) 回归测试：值班唤醒中途通道就绪态翻转绝不改道侵入忙碌兄弟会话，亦不造成物理投递与 SQLite 投影裂脑
async def test_runtime_watchman_mid_turn_readiness_flip_zero_split_brain_and_zero_busy_intrusion(tmp_path: Path) -> None:
    clock = {"now": shanghai_dt(2026, 12, 7, 11, 0)}
    local_entered, release_local = asyncio.Event(), asyncio.Event()
    local_ch, feishu_ch = MockChannel.local(), _feishu_channel("feishu:42")

    class _SplitBrainProbeLLM:
        last_usage: TokenUsage | None = None

        def __init__(self) -> None:
            self.event_id = ""
            self.push_text = "紧急警报XYZ"
            self.on_before_push: object = None
            self.watch_bg_steps = 0

        async def stream(self, context: Context, options: StreamOptions | None = None) -> AsyncIterator[AssistantMessageEvent]:
            if options is not None and options.session_id == "local:main":
                local_entered.set()
                await release_local.wait()
                yield TextDelta(content_index=0, text="前台完成")
                yield StreamDone(reason="stop", message=AssistantMessage.from_text("前台完成", stop_reason="stop"))
                return
            if not context.tools:
                dec = json.dumps({"decisions": [{"id": self.event_id, "action": "wake", "reason": "高危告警"}]}, ensure_ascii=False)
                yield StreamDone(reason="stop", message=AssistantMessage.from_text(dec, stop_reason="stop"))
                return
            self.watch_bg_steps += 1
            if self.watch_bg_steps % 2 == 1:
                if callable(self.on_before_push):
                    self.on_before_push()
                tc = ToolCall(id=f"call_push_{self.watch_bg_steps}", name="push_message", arguments=json.dumps({"text": self.push_text}, ensure_ascii=False))
                yield ToolCallEnd(content_index=0, tool_call=tc)
                yield StreamDone(reason="toolUse", message=AssistantMessage(blocks=(tc,), stop_reason="toolUse"))
                return
            yield StreamDone(reason="stop", message=AssistantMessage.from_text("后台回合收尾。", stop_reason="stop"))

        async def complete(self, context: Context, options: StreamOptions | None = None) -> AssistantMessage:
            del context, options
            return AssistantMessage.from_text("ok", stop_reason="stop")

        async def aclose(self) -> None:
            return None

    probe_llm = _SplitBrainProbeLLM()
    app = await AssistantApp.create(
        data_root=tmp_path / "data", llm=probe_llm, watch_llm=probe_llm, auto_consolidate=False, auto_compact=False, now_fn=lambda: clock["now"],
    )
    runtime = AssistantRuntime(
        app, scheduler_interval=60.0, watch_interval=0.0, watch_policy=WatchmanPolicy(max_wakes_per_day=5, daily_review_time=""),
        start_scheduler=False, start_watchman=False,
    )
    runtime.register_channel(local_ch)
    runtime.register_channel(feishu_ch)

    try:
        async with runtime:
            # 场景 A：feishu 离线 -> 拒绝改道侵入忙碌 local:main，零跨会话投递、零 SQLite 投影
            fg_fut = await runtime.dispatch_inbound(InboundMessage(chat_id="local:main", channel_id="local", text="前台忙任务", correlation_id="corr-fg-busy"))
            await asyncio.wait_for(local_entered.wait(), timeout=2.0)

            ev1 = app.watch_store.emit_many([WatchEventDraft(source="probe:alert", key="flip-down-1", title="线上错误率飙升", text="5xx spike")])[0]
            probe_llm.event_id, probe_llm.push_text = ev1.id, "紧急警报XYZ"
            probe_llm.on_before_push = lambda: setattr(feishu_ch, "ready", False)
            assert (await runtime.watchman_engine.tick()).pushed == 0

            release_local.set()
            await asyncio.wait_for(fg_fut, timeout=2.0)
            await asyncio.wait_for(local_ch.delivered_event.wait(), timeout=2.0)
            assert feishu_ch.delivered == [] and [m.text for m in local_ch.delivered] == ["前台完成"]
            assert [m["content"] for m in await app.state.active_messages("local:main") if m["source"] == "proactive"] == []
            assert [m["content"] for m in await app.state.active_messages("feishu:42") if m["source"] == "proactive"] == []

            # 场景 B：反向翻转（feishu 起始离线 -> 中途上线）-> 钉定 local:main 并镜像 feishu，投影仅落 local:main
            local_ch.delivered.clear()
            feishu_ch.delivered.clear()
            ev2 = app.watch_store.emit_many([WatchEventDraft(source="probe:alert", key="flip-up-2", title="磁盘水位提醒", text="disk 90%")])[0]
            probe_llm.event_id, probe_llm.push_text = ev2.id, "反向翻转告警ABC"
            probe_llm.on_before_push = lambda: setattr(feishu_ch, "ready", True)
            assert (await runtime.watchman_engine.tick()).pushed == 1
            assert [m.text for m in local_ch.delivered] == ["反向翻转告警ABC"]
            assert [m.text for m in feishu_ch.delivered] == ["反向翻转告警ABC"]
            assert [m["content"] for m in await app.state.active_messages("local:main") if m["source"] == "proactive"] == ["反向翻转告警ABC"]
            assert [m["content"] for m in await app.state.active_messages("feishu:42") if m["source"] == "proactive"] == []
    finally:
        release_local.set()


async def test_bus_reports_queue_overflow_without_displacing_accepted_turns(tmp_path: Path) -> None:
    llm = _BlockingThenFastLLM()
    app = await AssistantApp.create(data_root=tmp_path, llm=llm, auto_compact=False, auto_consolidate=False)
    runtime = AssistantRuntime(app, start_scheduler=False, start_watchman=False, start_idle_consolidator=False)
    runtime.register_channel(MockChannel.local())
    errors: list[TurnError] = []
    runtime.bus.subscribe(TurnError, errors.append)

    def msg(key: str) -> InboundMessage:
        return InboundMessage(chat_id="local:main", channel_id="local", text="排队", correlation_id=key)

    async with runtime:
        await runtime.dispatch_inbound(msg("active"))
        await asyncio.wait_for(llm.first_started.wait(), timeout=2)
        queued = [await runtime.dispatch_inbound(msg(str(i))) for i in range(DEFAULT_MAX_QUEUE_SIZE)]
        with pytest.raises(MailboxFullError):
            await runtime.dispatch_inbound(msg("direct"))
        await runtime.bus.publish(msg("overflow"))
        assert [(e.correlation_id, e.error_kind) for e in errors] == [("overflow", "overloaded")]
        assert all(not fut.done() for fut in queued)
        runtime.mailboxes.cancel_active("local:main", "active")
        await asyncio.gather(*queued)
        assert await app.state.count_messages("local:main") == 2 * DEFAULT_MAX_QUEUE_SIZE
