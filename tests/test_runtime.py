"""Layer 3 单线程 100% 事件驱动 AssistantRuntime 端到端单元测试。"""
from __future__ import annotations

import asyncio
import io
import json
import signal
import threading
from collections.abc import AsyncIterator, Mapping
from datetime import datetime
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
from personal_assistant.assistant.channels import (
    ChannelAdapter,
    ChannelCapabilities,
    ChannelRegistry,
)
from personal_assistant.assistant.events import (
    BackgroundTaskCompleted,
    BaseEvent,
    ConfigReloadRequested,
    EventBus,
    GuardDeniedError,
    InboundMessage,
    OutboundMessage,
    ScheduleFired,
    StateChanged,
    SystemShutdown,
    ThinkingDelta,
    ToolStart,
    ToolStep,
    ToolUpdate,
    TurnAbortRequested,
    TurnError,
    TurnFinished,
    TurnStarted,
    WatchSignal,
    StreamDelta,
)
from personal_assistant.assistant.runtime import AssistantRuntime
from personal_assistant.assistant.watch_store import WatchEventDraft
from personal_assistant.assistant.watchman import WatchmanPolicy
from personal_assistant.shared.primitives import SHANGHAI_TZ


# 模拟本地主控通道适配器（拥有 local:* 会话并开启主动消息跨端镜像，零硬编码旧通道名）
class _MockLocalChannel:
    # 初始化本地通道能力声明、状态与生命周期记录钩子
    def __init__(self, lifecycle_log: list[str] | None = None) -> None:
        self.channel_id = "local"
        self.chat_prefixes = ("local:",)
        self.mirrors_proactive_to_peers = True
        self.receives_proactive_mirror = False
        self.capabilities = ChannelCapabilities(
            chat_prefixes=("local:",),
            mirrors_proactive_to_peers=True,
            receives_proactive_mirror=False,
            default_chat_id="local:main",
            supports_attachments=True,
            supports_streaming=True,
        )
        self.ready = True
        self.fail_deliver = False
        self.delivered: list[OutboundMessage] = []
        self.delivered_event = asyncio.Event()
        self._lifecycle_log = lifecycle_log if lifecycle_log is not None else []
        self._running = False

    # 判定是否拥有 local:* 命名空间会话
    def owns(self, chat_id: str) -> bool:
        return chat_id.startswith("local:") and len(chat_id) > len("local:")

    # 返回通道当前是否就绪
    def is_ready(self) -> bool:
        return self.ready

    # 返回本地通道状态快照
    def status_snapshot(self) -> Mapping[str, object]:
        return {"state": "running" if self._running else "stopped", "ready": self.ready}

    # 启动通道并记录启动顺序
    async def start(self, bus: EventBus, registry: ChannelRegistry) -> None:
        del bus, registry
        self._running = True
        self._lifecycle_log.append("start:local")

    # 记录出站投递并支持故障注入
    async def deliver(self, event: OutboundMessage) -> None:
        if self.fail_deliver:
            raise RuntimeError("local channel deliver boom")
        self.delivered.append(event)
        self.delivered_event.set()

    # 幂等停止通道并记录退场顺序
    async def stop(self) -> None:
        self._running = False
        self._lifecycle_log.append("stop:local")


# 模拟第三方远程通道适配器（如飞书 FeishuChannel，仅授权单聊 feishu:1001 且接收主动镜像）
class _MockFeishuChannel:
    # 初始化飞书模拟通道能力声明与可选脱敏验证密钥
    def __init__(
        self,
        *,
        allowed_chat_id: str = "feishu:1001",
        lifecycle_log: list[str] | None = None,
        secret_token: str = "",
    ) -> None:
        self.channel_id = "feishu"
        self.chat_prefixes = ("feishu:",)
        self.mirrors_proactive_to_peers = False
        self.receives_proactive_mirror = True
        self.capabilities = ChannelCapabilities(
            chat_prefixes=("feishu:",),
            mirrors_proactive_to_peers=False,
            receives_proactive_mirror=True,
            default_chat_id=allowed_chat_id,
            supports_attachments=True,
            supports_streaming=False,
        )
        self._allowed_chat_id = allowed_chat_id
        self.ready = True
        self.fail_deliver = False
        self.delivered: list[OutboundMessage] = []
        self.delivered_event = asyncio.Event()
        self._lifecycle_log = lifecycle_log if lifecycle_log is not None else []
        self._secret_token = secret_token
        self._running = False

    # 仅授权匹配的白名单 feishu 会话
    def owns(self, chat_id: str) -> bool:
        return chat_id == self._allowed_chat_id

    # 返回通道当前是否就绪
    def is_ready(self) -> bool:
        return self.ready

    # 返回状态快照（可携带敏感令牌供中心脱敏器验真）
    def status_snapshot(self) -> Mapping[str, object]:
        snap: dict[str, object] = {
            "state": "running" if self._running else "stopped",
            "ready": self.ready,
            "allowed_chat_id": self._allowed_chat_id,
        }
        if self._secret_token:
            snap["debug_hint"] = f"token={self._secret_token}"
        return snap

    # 启动通道并记录启动顺序
    async def start(self, bus: EventBus, registry: ChannelRegistry) -> None:
        del bus, registry
        self._running = True
        self._lifecycle_log.append("start:feishu")

    # 记录出站投递并支持故障注入
    async def deliver(self, event: OutboundMessage) -> None:
        if self.fail_deliver:
            raise RuntimeError("feishu channel deliver boom")
        self.delivered.append(event)
        self.delivered_event.set()

    # 幂等停止通道并记录退场顺序
    async def stop(self) -> None:
        self._running = False
        self._lifecycle_log.append("stop:feishu")


# 脚本化异步假模型：首轮触发 write_file + send_file 工具并输出思考分片，次轮输出最终流式正文
class _ToolAndStreamLLM:
    last_usage: TokenUsage | None = None

    # 初始化调用计数器
    def __init__(self) -> None:
        self.calls = 0

    # 流式产生思考增量、工具调用与最终正文分片
    async def stream(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AsyncIterator[AssistantMessageEvent]:
        del context, options
        self.calls += 1
        if self.calls == 1:
            yield AiThinkingDelta(content_index=0, text="先写入报告再回传给用户")
            tc1 = ToolCall(
                id="call_w1",
                name="write_file",
                arguments=json.dumps(
                    {
                        "path": "reports/summary.txt",
                        "content": "事件驱动微内核报告",
                        "mode": "overwrite",
                    },
                    ensure_ascii=False,
                ),
            )
            yield ToolCallEnd(content_index=1, tool_call=tc1)
            yield StreamDone(
                reason="toolUse",
                message=AssistantMessage(
                    blocks=(ThinkingBlock(text="先写入报告再回传给用户"), tc1),
                    stop_reason="toolUse",
                ),
            )
            return
        if self.calls == 2:
            tc_prog = ToolCall(
                id="call_p1",
                name="demo_stream_tool",
                arguments=json.dumps({"note": "step-2"}, ensure_ascii=False),
            )
            tc2 = ToolCall(
                id="call_s1",
                name="send_file",
                arguments=json.dumps(
                    {"path": "reports/summary.txt", "caption": "汇总报告"},
                    ensure_ascii=False,
                ),
            )
            yield ToolCallEnd(content_index=0, tool_call=tc_prog)
            yield ToolCallEnd(content_index=1, tool_call=tc2)
            yield StreamDone(
                reason="toolUse",
                message=AssistantMessage(
                    blocks=(tc_prog, tc2),
                    stop_reason="toolUse",
                ),
            )
            return
        yield TextDelta(content_index=0, text="报告已")
        yield TextDelta(content_index=0, text="生成并发送。")
        yield StreamDone(
            reason="stop",
            message=AssistantMessage.from_text("报告已生成并发送。", stop_reason="stop"),
        )

    # 兼容 complete 接口
    async def complete(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AssistantMessage:
        del context, options
        return AssistantMessage.from_text("ok", stop_reason="stop")

    # 兼容异步资源释放契约
    async def aclose(self) -> None:
        return None


# 可控挂起异步假模型：用于验证 Trap #4 按 correlation_id 精准中止在途回合而不毁队列
class _BlockingThenFastLLM:
    last_usage: TokenUsage | None = None

    # 初始化同步事件与调用计数
    def __init__(self) -> None:
        self.calls = 0
        self.first_started = asyncio.Event()
        self.first_cancelled = asyncio.Event()
        self.prompts_seen: list[str] = []

    # 首轮挂起等待取消，次轮立即完成
    async def stream(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AsyncIterator[AssistantMessageEvent]:
        del options
        self.calls += 1
        last_msg = context.messages[-1] if context.messages else None
        last_user = last_msg.content if isinstance(last_msg, UserMessage) else ""
        self.prompts_seen.append(last_user)
        if self.calls == 1:
            yield TextDelta(content_index=0, text="半截输出")
            self.first_started.set()
            try:
                await asyncio.sleep(30.0)
            except asyncio.CancelledError:
                self.first_cancelled.set()
                raise
            yield StreamDone(
                reason="stop",
                message=AssistantMessage.from_text("不应到达", stop_reason="stop"),
            )
            return
        yield TextDelta(content_index=0, text="第二轮正常完成")
        yield StreamDone(
            reason="stop",
            message=AssistantMessage.from_text("第二轮正常完成", stop_reason="stop"),
        )

    # 兼容 complete 接口
    async def complete(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AssistantMessage:
        del context, options
        return AssistantMessage.from_text("ok", stop_reason="stop")

    # 兼容异步资源释放契约
    async def aclose(self) -> None:
        return None


# 可控值班/后台假模型：用于验证 Watchman 路由至通用通道（零硬编码通道名）
class _WatchWakeLLM:
    last_usage: TokenUsage | None = None

    # 初始化待输出的决定与后台推送文案
    def __init__(self, *, event_id: str = "", push_text: str) -> None:
        self.event_id = event_id
        self._push_text = push_text
        self.calls = 0

    # 首轮作为值班员输出 wake JSON，次轮作为后台回合调用 push_message
    async def stream(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AsyncIterator[AssistantMessageEvent]:
        del options
        self.calls += 1
        if not context.tools:
            decision = json.dumps(
                {
                    "decisions": [
                        {
                            "id": self.event_id,
                            "action": "wake",
                            "reason": "检测到高优先级构建告警",
                        }
                    ]
                },
                ensure_ascii=False,
            )
            yield StreamDone(
                reason="stop",
                message=AssistantMessage.from_text(decision, stop_reason="stop"),
            )
            return
        if self.calls == 2:
            tc = ToolCall(
                id="call_push_1",
                name="push_message",
                arguments=json.dumps({"text": self._push_text}, ensure_ascii=False),
            )
            yield ToolCallEnd(content_index=0, tool_call=tc)
            yield StreamDone(
                reason="toolUse",
                message=AssistantMessage(blocks=(tc,), stop_reason="toolUse"),
            )
            return
        yield StreamDone(
            reason="stop",
            message=AssistantMessage.from_text("已推送值班告警。", stop_reason="stop"),
        )

    # 兼容 complete 接口
    async def complete(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AssistantMessage:
        del context, options
        return AssistantMessage.from_text("ok", stop_reason="stop")

    # 兼容异步资源释放契约
    async def aclose(self) -> None:
        return None


# 有界协程轮询助手：绝不使用盲目长 sleep
async def _wait_for_condition(predicate: object, *, timeout: float = 3.0) -> bool:
    assert callable(predicate)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.01)
    return bool(predicate())


# 1) 验证 100% 事件驱动全链路：InboundMessage -> Mailbox -> App -> 工具/附件/流事件 -> ChannelRegistry 投递与广播脱敏
async def test_runtime_event_driven_inbound_tool_streaming_and_outbound_delivery(
    tmp_path: Path,
) -> None:
    threads_before = threading.active_count()
    local_ch = _MockLocalChannel()
    feishu_ch = _MockFeishuChannel(allowed_chat_id="feishu:1001")
    assert isinstance(local_ch, ChannelAdapter)
    assert isinstance(feishu_ch, ChannelAdapter)

    app = await AssistantApp.create(
        data_root=tmp_path / "data",
        llm=_ToolAndStreamLLM(),
        auto_consolidate=False,
        auto_compact=False,
    )

    # 注册一个产生实时流式进度的演示工具，验证 ToolUpdate 经 EventBus 端到端广播
    async def _demo_stream_tool(note: str, *, on_update: ToolUpdateCallback | None = None) -> str:
        if on_update is not None:
            on_update(f"progress:{note}", stream="status")
        return f"done:{note}"

    app._tool_registry.register(
        Tool(
            name="demo_stream_tool",
            description="演示进度流工具",
            parameters={"note": "备注"},
            handler=_demo_stream_tool,
            accepted_context_keys=frozenset({"on_update"}),
        )
    )
    runtime = AssistantRuntime(
        app,
        scheduler_interval=60.0,
        watch_interval=0.0,
        start_scheduler=False,
        start_watchman=False,
    )
    runtime.register_channel(local_ch)
    runtime.register_channel(feishu_ch)

    seen_events: list[BaseEvent] = []
    unsub = runtime.bus.subscribe(BaseEvent, lambda ev: seen_events.append(ev))
    try:
        async with runtime:
            assert runtime.is_running is True
            assert runtime.channels.foreign_chat_prefixes(exclude_channel_id="local") == ("feishu:",)

            # 通过 EventBus 发布入站事件，走 100% 事件驱动管线
            await runtime.bus.publish(
                InboundMessage(
                    chat_id="feishu:1001",
                    channel_id="feishu",
                    text="帮我生成并发送汇总报告",
                    correlation_id="corr-e2e-1",
                )
            )
            await asyncio.wait_for(feishu_ch.delivered_event.wait(), timeout=3.0)

            # 校验全套强类型事件均经 EventBus 顺序流转
            seen_types = [type(ev) for ev in seen_events]
            for expected_type in (
                TurnStarted,
                ThinkingDelta,
                ToolStart,
                ToolUpdate,
                ToolStep,
                StreamDelta,
                TurnFinished,
                OutboundMessage,
                StateChanged,
            ):
                assert expected_type in seen_types, f"缺少事件类型：{expected_type.__name__}"

            assert len(feishu_ch.delivered) == 1
            delivered = feishu_ch.delivered[0]
            assert delivered.chat_id == "feishu:1001"
            assert delivered.text == "报告已生成并发送。"
            assert delivered.source == "chat"
            assert delivered.origin_channel_id == "feishu"
            assert delivered.correlation_id == "corr-e2e-1"
            assert len(delivered.files) == 1
            assert delivered.files[0].rel_path == "reports/summary.txt"
            assert delivered.files[0].caption == "汇总报告"
            assert local_ch.delivered == []

            # 验证中心广播隐私闸门自动擦除不透明外部通道标识（feishu:1001 -> feishu:***）与正文
            sanitized = runtime.sanitize_event_for_broadcast(delivered)
            assert sanitized["chat_id"] == "feishu:***"
            assert "text" not in sanitized
            assert "报告已生成并发送。" not in json.dumps(sanitized, ensure_ascii=False)
            assert "feishu:1001" not in json.dumps(sanitized, ensure_ascii=False)

            # 验证运行过程中零新增后台 OS 线程（纯单线程事件循环）
            assert threading.active_count() <= threads_before + 1
    finally:
        unsub()


# 2) 验证 Pipe B 故障关闭入站鉴权守卫：未授权会话与伪造 channel_id 均硬拒绝、零 LLM 调用、零落库
async def test_runtime_pipe_b_channel_authorization_fail_closed(tmp_path: Path) -> None:
    llm = _ToolAndStreamLLM()
    app = await AssistantApp.create(
        data_root=tmp_path / "data",
        llm=llm,
        auto_consolidate=False,
        auto_compact=False,
    )
    runtime = AssistantRuntime(
        app,
        scheduler_interval=60.0,
        watch_interval=0.0,
        start_scheduler=False,
        start_watchman=False,
    )
    local_ch = _MockLocalChannel()
    feishu_ch = _MockFeishuChannel(allowed_chat_id="feishu:1001")
    runtime.register_channel(local_ch)
    runtime.register_channel(feishu_ch)

    turn_errors: list[TurnError] = []
    unsub = runtime.bus.subscribe(
        TurnError,
        lambda ev: turn_errors.append(ev) if isinstance(ev, TurnError) else None,
    )
    try:
        async with runtime:
            # 1) 未授权的 feishu:999 经 bus.publish 发布 -> 广播 unauthorized TurnError，零 LLM 调用
            await runtime.bus.publish(
                InboundMessage(
                    chat_id="feishu:999",
                    channel_id="feishu",
                    text="越权访问",
                    correlation_id="corr-unauth-1",
                )
            )
            assert len(turn_errors) == 1
            assert turn_errors[0].chat_id == "feishu:999"
            assert turn_errors[0].error_kind == "unauthorized"
            assert turn_errors[0].aborted is False
            assert turn_errors[0].correlation_id == "corr-unauth-1"

            # 2) 伪造 channel_id="local" 冒充 feishu:1001 -> 同样被 Pipe B 硬拦截
            await runtime.bus.publish(
                InboundMessage(
                    chat_id="feishu:1001",
                    channel_id="local",
                    text="通道伪造攻击",
                    correlation_id="corr-spoof-1",
                )
            )
            assert len(turn_errors) == 2
            assert turn_errors[1].error_kind == "unauthorized"
            assert turn_errors[1].correlation_id == "corr-spoof-1"

            # 3) 直接调用 dispatch_inbound 必须同步/故障关闭抛出 GuardDeniedError
            with pytest.raises(GuardDeniedError):
                await runtime.dispatch_inbound(
                    InboundMessage(
                        chat_id="feishu:999",
                        channel_id="feishu",
                        text="直调越权",
                    )
                )
            with pytest.raises(GuardDeniedError):
                await runtime.dispatch_inbound(
                    InboundMessage(
                        chat_id="feishu:1001",
                        channel_id="local",
                        text="直调伪造",
                    )
                )

            assert llm.calls == 0
            assert await app.state.count_messages("feishu:999") == 0
            assert await app.state.count_messages("feishu:1001") == 0
    finally:
        unsub()


# 3) 验证 Trap #4：TurnAbortRequested 携带 target_correlation_id 时陈旧取消不误杀、精准取消不毁排队回合
async def test_runtime_turn_abort_correlation_id_targeting_keeps_queue_alive(
    tmp_path: Path,
) -> None:
    llm = _BlockingThenFastLLM()
    app = await AssistantApp.create(
        data_root=tmp_path / "data",
        llm=llm,
        auto_consolidate=False,
        auto_compact=False,
    )
    runtime = AssistantRuntime(
        app,
        scheduler_interval=60.0,
        watch_interval=0.0,
        start_scheduler=False,
        start_watchman=False,
    )
    feishu_ch = _MockFeishuChannel(allowed_chat_id="feishu:1001")
    runtime.register_channel(feishu_ch)

    errors: list[TurnError] = []
    unsub = runtime.bus.subscribe(
        TurnError,
        lambda ev: errors.append(ev) if isinstance(ev, TurnError) else None,
    )
    try:
        async with runtime:
            # 同一会话连续投递两轮消息：turn-1 挂起，turn-2 排队等待
            fut1 = await runtime.dispatch_inbound(
                InboundMessage(
                    chat_id="feishu:1001",
                    channel_id="feishu",
                    text="第一轮耗时任务",
                    correlation_id="corr-active",
                )
            )
            fut2 = await runtime.dispatch_inbound(
                InboundMessage(
                    chat_id="feishu:1001",
                    channel_id="feishu",
                    text="第二轮后续问题",
                    correlation_id="corr-next",
                )
            )
            await asyncio.wait_for(llm.first_started.wait(), timeout=2.0)

            # 发送陈旧/不匹配的 target_correlation_id：绝不误杀在途 corr-active
            await runtime.bus.publish(
                TurnAbortRequested(
                    chat_id="feishu:1001",
                    reason="陈旧取消",
                    clear_pending=False,
                    target_correlation_id="corr-stale",
                )
            )
            await asyncio.sleep(0.05)
            assert not fut1.done()
            assert not llm.first_cancelled.is_set()

            # 发送精确匹配 corr-active 且 clear_pending=False 的取消事件：仅中止第一轮，队列继续跑完第二轮
            await runtime.bus.publish(
                TurnAbortRequested(
                    chat_id="feishu:1001",
                    reason="精准中止第一轮",
                    clear_pending=False,
                    target_correlation_id="corr-active",
                )
            )
            await asyncio.wait_for(llm.first_cancelled.wait(), timeout=2.0)
            await asyncio.wait_for(fut2, timeout=2.0)
            await asyncio.wait_for(feishu_ch.delivered_event.wait(), timeout=2.0)

            assert any(e.aborted and e.correlation_id == "corr-active" for e in errors)
            assert len(feishu_ch.delivered) == 1
            assert feishu_ch.delivered[0].text == "第二轮正常完成"
            assert feishu_ch.delivered[0].correlation_id == "corr-next"

            # SQLite 零脏写：仅持久化第二轮（1 user + 1 assistant = 2 条）
            assert await app.state.count_messages("feishu:1001") == 2
            msgs = await app.state.active_messages("feishu:1001")
            assert [m["content"] for m in msgs] == ["第二轮后续问题", "第二轮正常完成"]
    finally:
        unsub()


# 4) 验证纯能力驱动主动路由：定时提醒（属主直达/跨端镜像/未授权屏蔽/离线降级 inbox）与值班唤醒零通道名硬编码
async def test_runtime_scheduler_and_watchman_channel_agnostic_routing_and_fallback(
    tmp_path: Path,
) -> None:
    clock = {"now": datetime(2026, 12, 7, 9, 0, tzinfo=SHANGHAI_TZ)}
    watch_llm = _WatchWakeLLM(event_id="evt_ci_1", push_text="CI 流水线告警已发现，请查阅。")

    app = await AssistantApp.create(
        data_root=tmp_path / "data",
        llm=watch_llm,
        watch_llm=watch_llm,
        auto_consolidate=False,
        auto_compact=False,
        today_fn=lambda: clock["now"].date(),
    )
    app._scheduler_now = lambda: clock["now"]

    local_ch = _MockLocalChannel()
    feishu_ch = _MockFeishuChannel(allowed_chat_id="feishu:1001")

    runtime = AssistantRuntime(
        app,
        scheduler_interval=0.03,
        watch_interval=60.0,
        watch_policy=WatchmanPolicy(max_wakes_per_day=5, daily_review_time=""),
        start_scheduler=True,
        start_watchman=False,
    )
    runtime.register_channel(local_ch)
    runtime.register_channel(feishu_ch)

    sched_events: list[ScheduleFired] = []
    watch_events: list[WatchSignal] = []
    unsub_s = runtime.bus.subscribe(
        ScheduleFired,
        lambda ev: sched_events.append(ev) if isinstance(ev, ScheduleFired) else None,
    )
    unsub_w = runtime.bus.subscribe(
        WatchSignal,
        lambda ev: watch_events.append(ev) if isinstance(ev, WatchSignal) else None,
    )
    try:
        async with runtime:
            # 添加三条任务：授权 feishu:1001、本地 local:main（应镜像到飞书）、未授权 feishu:999（必须保持 active）
            j_feishu = app.schedule_store.add_job(
                chat_id="feishu:1001",
                kind="notify",
                schedule_type="once",
                spec="2026-12-07 09:05",
                payload="飞书专属会议提醒",
                now=clock["now"],
            )
            j_local = app.schedule_store.add_job(
                chat_id="local:main",
                kind="notify",
                schedule_type="once",
                spec="2026-12-07 09:05",
                payload="本地日程同步镜像",
                now=clock["now"],
            )
            j_unauth = app.schedule_store.add_job(
                chat_id="feishu:999",
                kind="notify",
                schedule_type="once",
                spec="2026-12-07 09:05",
                payload="未授权外部会话绝不触发",
                now=clock["now"],
            )

            clock["now"] = datetime(2026, 12, 7, 9, 6, tzinfo=SHANGHAI_TZ)
            runtime.wake_scheduler()
            assert await _wait_for_condition(
                lambda: (
                    app.schedule_store.get_job(j_feishu.job_id).status == "completed"
                    and app.schedule_store.get_job(j_local.job_id).status == "completed"
                ),
                timeout=3.0,
            )

            # feishu:1001 收到直达提醒 + local:main 的镜像提醒；local:main 收到本地直达；未授权 feishu:999 零消费
            assert any(m.text == "飞书专属会议提醒" for m in feishu_ch.delivered)
            assert any(m.text == "本地日程同步镜像" for m in feishu_ch.delivered)
            assert any(m.text == "本地日程同步镜像" for m in local_ch.delivered)
            assert app.schedule_store.get_job(j_unauth.job_id).status == "active"
            assert not any("未授权外部会话" in m.text for m in feishu_ch.delivered)
            assert {ev.job_id for ev in sched_events} == {j_feishu.job_id, j_local.job_id}

            # 远程通道不可用时：本地提醒仍直达本地通道，并将摘要兜底写入 watch/inbox.md
            feishu_ch.ready = False
            j_fallback = app.schedule_store.add_job(
                chat_id="local:main",
                kind="notify",
                schedule_type="once",
                spec="2026-12-07 09:10",
                payload="远程离线降级待看提醒",
                now=clock["now"],
            )
            clock["now"] = datetime(2026, 12, 7, 9, 11, tzinfo=SHANGHAI_TZ)
            # 通过 schedule_change_hook 验证立刻唤醒调度循环
            await app._on_jobs_changed("local:main", "added")
            assert await _wait_for_condition(
                lambda: app.schedule_store.get_job(j_fallback.job_id).status == "completed",
                timeout=3.0,
            )
            assert "远程离线降级待看提醒" in app.watch_store.read_inbox()

            # 恢复远程通道就绪：Watchman 经 primary_proactive_chat_id 动态路由至 feishu:1001 并发出 WatchSignal
            feishu_ch.ready = True
            emitted = app.watch_store.emit_many(
                [
                    WatchEventDraft(
                        source="probe:ci",
                        key="build-42",
                        title="主干 CI 构建失败",
                        text="unit test failed",
                    )
                ],
                now=clock["now"],
            )
            watch_llm.event_id = emitted[0].id
            report = await runtime.watchman_engine.tick(now=clock["now"])
            assert report.waked == 1
            assert report.pushed == 1
            assert any(m.text == "CI 流水线告警已发现，请查阅。" for m in feishu_ch.delivered)
            assert any(ev.action == "wake" for ev in watch_events)
    finally:
        unsub_s()
        unsub_w()


# 5) 验证 BackgroundTaskCompleted 事件脱敏投递、主从镜像、SQLite 投影与通道失败降级兜底
async def test_runtime_background_task_completed_redaction_delivery_and_fallback(
    tmp_path: Path,
) -> None:
    secret_val = "BG-SECRET-KEY-98765"
    log_buf = io.StringIO()
    app = await AssistantApp.create(
        data_root=tmp_path / "data",
        auto_consolidate=False,
        auto_compact=False,
    )
    app.bus.redactor.register_supplier(lambda: (secret_val,))
    runtime = AssistantRuntime(
        app,
        scheduler_interval=60.0,
        watch_interval=0.0,
        start_scheduler=False,
        start_watchman=False,
        log_stream=log_buf,
    )
    local_ch = _MockLocalChannel()
    feishu_ch = _MockFeishuChannel(allowed_chat_id="feishu:1001")
    runtime.register_channel(local_ch)
    runtime.register_channel(feishu_ch)

    task_states: list[StateChanged] = []
    unsub = runtime.bus.subscribe(
        StateChanged,
        lambda ev: task_states.append(ev)
        if isinstance(ev, StateChanged) and ev.scope == "tasks"
        else None,
    )
    try:
        async with runtime:
            # 正常路径：发布含密钥的 BackgroundTaskCompleted -> 脱敏送达本地与飞书镜像 + 落库 proactive + 广播 tasks 失效
            await runtime.bus.publish(
                BackgroundTaskCompleted(
                    execution_id=42,
                    chat_id="local:main",
                    command=f"python run.py --token {secret_val}",
                    status="completed",
                    exit_code=0,
                    duration_ms=125.0,
                    output_tail=f"finished with {secret_val}",
                    correlation_id="corr-bg-42",
                )
            )
            assert len(local_ch.delivered) == 1
            assert len(feishu_ch.delivered) == 1
            text = local_ch.delivered[0].text
            assert "[后台命令完成] #42" in text
            assert secret_val not in text
            assert secret_val not in feishu_ch.delivered[0].text
            assert any(ev.detail == "bg_task:42:completed" for ev in task_states)

            saved_msgs = await app.state.active_messages("local:main")
            assert any(
                m["source"] == "proactive" and "[后台命令完成] #42" in str(m["content"])
                for m in saved_msgs
            )

            # 故障路径：主通道投递异常时，绝不丢弃后台完成结果——记录脱敏日志、降级写 inbox.md 且仍落库 proactive
            local_ch.fail_deliver = True
            await runtime.bus.publish(
                BackgroundTaskCompleted(
                    execution_id=43,
                    chat_id="local:main",
                    command=f"build --key {secret_val}",
                    status="failed",
                    exit_code=1,
                    duration_ms=50.0,
                    output_tail="err",
                )
            )
            assert "[后台命令完成] #43" in app.watch_store.read_inbox()
            assert secret_val not in app.watch_store.read_inbox()
            assert secret_val not in log_buf.getvalue()
            saved_after = await app.state.active_messages("local:main")
            assert any("[后台命令完成] #43" in str(m["content"]) for m in saved_after)
    finally:
        unsub()


# 6) 验证 ConfigReloadRequested、启动中途异常回滚、原生信号挂载卸载、SystemShutdown 与幂等 LIFO 停机
async def test_runtime_config_reload_signals_rollback_and_lifo_teardown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lifecycle_log: list[str] = []
    secret_ch_tok = "FEISHU-SECRET-TOKEN-777"
    app = await AssistantApp.create(
        data_root=tmp_path / "data",
        auto_consolidate=False,
        auto_compact=False,
    )
    app.bus.redactor.register_supplier(lambda: (secret_ch_tok,))
    runtime = AssistantRuntime(
        app,
        scheduler_interval=5.0,
        watch_interval=5.0,
        start_scheduler=True,
        start_watchman=True,
    )
    local_ch = _MockLocalChannel(lifecycle_log=lifecycle_log)
    feishu_ch = _MockFeishuChannel(
        allowed_chat_id="feishu:1001",
        lifecycle_log=lifecycle_log,
        secret_token=secret_ch_tok,
    )
    runtime.register_channel(local_ch)
    runtime.register_channel(feishu_ch)

    # 1) 启动中途若 watchman_service.start 失败：必须逆序回滚已启动的 scheduler 与通道（零泄漏）
    assert runtime.watchman_service is not None
    with monkeypatch.context() as mp:
        # 模拟值班服务启动抛错
        def _boom_watch_start() -> None:
            raise RuntimeError("watchman start boom")

        mp.setattr(runtime.watchman_service, "start", _boom_watch_start)
        with pytest.raises(RuntimeError, match="watchman start boom"):
            await runtime.start()

    assert runtime.is_running is False
    assert runtime.scheduler_service.is_running is False
    assert lifecycle_log == ["start:local", "start:feishu", "stop:feishu", "stop:local"]
    lifecycle_log.clear()

    # 2) 正常启动（含原生 SIGINT/SIGTERM 信号安装）+ status_snapshot 通道脱敏 + ConfigReloadRequested
    state_events: list[StateChanged] = []
    unsub = runtime.bus.subscribe(
        StateChanged,
        lambda ev: state_events.append(ev) if isinstance(ev, StateChanged) else None,
    )
    try:
        await runtime.start(install_signals=True)
        assert runtime.is_running is True
        assert runtime.scheduler_service.is_running is True
        assert runtime.watchman_service.is_running is True
        assert signal.SIGINT in runtime._installed_signals
        assert signal.SIGTERM in runtime._installed_signals

        snap = await runtime.status_snapshot()
        snap_dump = json.dumps(snap, ensure_ascii=False)
        assert secret_ch_tok not in snap_dump
        runtime_info = snap["runtime"]
        assert isinstance(runtime_info, dict)
        assert runtime_info["running"] is True
        assert runtime_info["scheduler_running"] is True
        assert runtime_info["watchman_running"] is True
        assert runtime_info["channels_count"] == 2

        await runtime.bus.publish(ConfigReloadRequested(scope="watch", reason="user_edit"))
        await runtime.bus.publish(ConfigReloadRequested(scope="channels", target="feishu"))
        assert any(e.scope == "watch" and e.detail == "reload" for e in state_events)
        assert any(e.scope == "channels" and e.detail == "feishu" for e in state_events)

        # 3) SystemShutdown 立即唤醒 wait_until_shutdown
        waiter = asyncio.create_task(runtime.wait_until_shutdown())
        await asyncio.sleep(0)
        assert not waiter.done()
        await runtime.request_shutdown("测试主动停机")
        await asyncio.wait_for(waiter, timeout=1.0)

        # 4) 幂等 LIFO 停机：信号摘除、通道逆序停止、定时/值班停止、钩子解绑、禁止关后重启
        await runtime.aclose()
        await runtime.aclose()
        assert runtime.is_running is False
        assert runtime._installed_signals == []
        assert runtime.scheduler_service.is_running is False
        assert runtime.watchman_service.is_running is False
        assert app._schedule_change_hook is None
        assert lifecycle_log == ["start:local", "start:feishu", "stop:feishu", "stop:local"]

        with pytest.raises(RuntimeError, match="已关闭"):
            await runtime.start()
    finally:
        unsub()
        await runtime.aclose()


# 7) 回归测试（Must-Fix #1）：aclose() 必须严格 LIFO 先停值班/调度再停通道，且停机后直调 dispatch_inbound 故障关闭
async def test_runtime_aclose_lifo_stops_proactive_loops_before_channels_and_rejects_inbound(
    tmp_path: Path,
) -> None:
    clock = {"now": datetime(2026, 12, 7, 10, 0, tzinfo=SHANGHAI_TZ)}
    app = await AssistantApp.create(
        data_root=tmp_path / "data",
        auto_consolidate=False,
        auto_compact=False,
        today_fn=lambda: clock["now"].date(),
    )
    app._scheduler_now = lambda: clock["now"]

    runtime = AssistantRuntime(
        app,
        scheduler_interval=0.01,
        watch_interval=0.05,
        watch_policy=WatchmanPolicy(max_wakes_per_day=5, daily_review_time=""),
        start_scheduler=True,
        start_watchman=True,
    )

    deliver_after_stop = [0]
    loops_inactive_before_channel_stop = [False]

    # 模拟异步关闭耗时通道：在 stop() 期间验证主动循环均已完全退出，并拦截停机后误投递
    class _SlowStoppingChannel(_MockFeishuChannel):
        # 初始化停机标记
        def __init__(self) -> None:
            super().__init__(allowed_chat_id="feishu:1001")
            self.stopped = False

        # 若在通道已进入停机态后仍收到投递则计数并抛错
        async def deliver(self, event: OutboundMessage) -> None:
            if self.stopped:
                deliver_after_stop[0] += 1
                raise RuntimeError("deliver called on stopped channel")
            await super().deliver(event)

        # 模拟异步传输层清理让出事件循环，检验停通道前主动循环是否已彻底退出
        async def stop(self) -> None:
            self.stopped = True
            loops_inactive_before_channel_stop[0] = (
                not runtime.scheduler_service.is_running
                and (runtime.watchman_service is None or not runtime.watchman_service.is_running)
            )
            await asyncio.sleep(0.08)
            await super().stop()

    slow_ch = _SlowStoppingChannel()
    runtime.register_channel(slow_ch)
    try:
        await runtime.start()
        job = app.schedule_store.add_job(
            chat_id="feishu:1001",
            kind="notify",
            schedule_type="once",
            spec="2026-12-07 10:05",
            payload="停机竞态定时提醒",
            now=clock["now"],
        )
        # 在调用 aclose() 瞬间推进时钟令任务到期，验证不会在 slow_ch.stop() 期间被调度误投递
        clock["now"] = datetime(2026, 12, 7, 10, 6, tzinfo=SHANGHAI_TZ)
        await runtime.aclose(timeout=2.0, close_app=False)

        assert loops_inactive_before_channel_stop[0] is True
        assert deliver_after_stop[0] == 0
        assert app.schedule_store.get_job(job.job_id).last_error == ""

        # 即使 bus 尚未关闭（close_app=False），直调 dispatch_inbound 也必须因 _closed 被 Pipe B 故障关闭拦截
        with pytest.raises(GuardDeniedError):
            await runtime.dispatch_inbound(
                InboundMessage(
                    chat_id="feishu:1001",
                    channel_id="feishu",
                    text="停机后延迟到达消息",
                )
            )
    finally:
        await runtime.aclose(close_app=True)
        await app.aclose()


# 8) 回归测试（Must-Fix #2）：值班唤醒中途通道就绪态翻转绝不改道侵入忙碌兄弟会话，亦不造成物理投递与 SQLite 投影裂脑
async def test_runtime_watchman_mid_turn_readiness_flip_zero_split_brain_and_zero_busy_intrusion(
    tmp_path: Path,
) -> None:
    clock = {"now": datetime(2026, 12, 7, 11, 0, tzinfo=SHANGHAI_TZ)}
    local_entered = asyncio.Event()
    release_local = asyncio.Event()

    local_ch = _MockLocalChannel()
    feishu_ch = _MockFeishuChannel(allowed_chat_id="feishu:42")

    # 协调前台忙会话与值班半途就绪态翻转的异步假模型
    class _SplitBrainProbeLLM:
        last_usage: TokenUsage | None = None

        # 初始化事件 ID、翻转回调与调用阶段
        def __init__(self) -> None:
            self.event_id = ""
            self.push_text = "紧急警报XYZ"
            self.on_before_push: object = None
            self.watch_bg_steps = 0

        # 区分前台会话、只读值班评判与带 push_message 的后台唤醒回合
        async def stream(
            self,
            context: Context,
            options: StreamOptions | None = None,
        ) -> AsyncIterator[AssistantMessageEvent]:
            if options is not None and options.session_id == "local:main":
                local_entered.set()
                await release_local.wait()
                yield TextDelta(content_index=0, text="前台完成")
                yield StreamDone(
                    reason="stop",
                    message=AssistantMessage.from_text("前台完成", stop_reason="stop"),
                )
                return
            if not context.tools:
                decision = json.dumps(
                    {"decisions": [{"id": self.event_id, "action": "wake", "reason": "高危告警"}]},
                    ensure_ascii=False,
                )
                yield StreamDone(
                    reason="stop",
                    message=AssistantMessage.from_text(decision, stop_reason="stop"),
                )
                return
            self.watch_bg_steps += 1
            if self.watch_bg_steps % 2 == 1:
                if callable(self.on_before_push):
                    self.on_before_push()
                tc = ToolCall(
                    id=f"call_push_{self.watch_bg_steps}",
                    name="push_message",
                    arguments=json.dumps({"text": self.push_text}, ensure_ascii=False),
                )
                yield ToolCallEnd(content_index=0, tool_call=tc)
                yield StreamDone(
                    reason="toolUse",
                    message=AssistantMessage(blocks=(tc,), stop_reason="toolUse"),
                )
                return
            yield StreamDone(
                reason="stop",
                message=AssistantMessage.from_text("后台回合收尾。", stop_reason="stop"),
            )

        # 兼容 complete 接口
        async def complete(
            self,
            context: Context,
            options: StreamOptions | None = None,
        ) -> AssistantMessage:
            del context, options
            return AssistantMessage.from_text("ok", stop_reason="stop")

        # 兼容异步资源释放契约
        async def aclose(self) -> None:
            return None

    probe_llm = _SplitBrainProbeLLM()
    app = await AssistantApp.create(
        data_root=tmp_path / "data",
        llm=probe_llm,
        watch_llm=probe_llm,
        auto_consolidate=False,
        auto_compact=False,
        today_fn=lambda: clock["now"].date(),
    )
    runtime = AssistantRuntime(
        app,
        scheduler_interval=60.0,
        watch_interval=0.0,
        watch_policy=WatchmanPolicy(max_wakes_per_day=5, daily_review_time=""),
        start_scheduler=False,
        start_watchman=False,
    )
    runtime.register_channel(local_ch)
    runtime.register_channel(feishu_ch)

    try:
        async with runtime:
            # 场景 A：feishu:42 就绪空闲、local:main 前台忙碌；值班中途 feishu 离线 -> 必须拒绝改道，零跨会话投递、零 SQLite 投影
            fg_fut = await runtime.dispatch_inbound(
                InboundMessage(
                    chat_id="local:main",
                    channel_id="local",
                    text="前台忙任务",
                    correlation_id="corr-fg-busy",
                )
            )
            await asyncio.wait_for(local_entered.wait(), timeout=2.0)

            ev1 = app.watch_store.emit_many(
                [
                    WatchEventDraft(
                        source="probe:alert",
                        key="flip-down-1",
                        title="线上错误率飙升",
                        text="5xx spike",
                    )
                ],
                now=clock["now"],
            )[0]
            probe_llm.event_id = ev1.id
            probe_llm.push_text = "紧急警报XYZ"
            probe_llm.on_before_push = lambda: setattr(feishu_ch, "ready", False)

            out_flip_down = await runtime.watchman_engine.tick(now=clock["now"])
            assert out_flip_down.pushed == 0

            release_local.set()
            await asyncio.wait_for(fg_fut, timeout=2.0)
            await asyncio.wait_for(local_ch.delivered_event.wait(), timeout=2.0)

            assert feishu_ch.delivered == []
            assert [m.text for m in local_ch.delivered] == ["前台完成"]
            local_proactive = [
                m["content"] for m in await app.state.active_messages("local:main") if m["source"] == "proactive"
            ]
            feishu_proactive = [
                m["content"] for m in await app.state.active_messages("feishu:42") if m["source"] == "proactive"
            ]
            assert local_proactive == []
            assert feishu_proactive == []

            # 场景 B（反向翻转）：起始 feishu 离线 -> 钉定 local:main -> 中途 feishu 上线 -> 投递仍直达 local:main（并镜像 feishu）且投影落 local:main，零裂脑
            local_ch.delivered.clear()
            feishu_ch.delivered.clear()
            ev2 = app.watch_store.emit_many(
                [
                    WatchEventDraft(
                        source="probe:alert",
                        key="flip-up-2",
                        title="磁盘水位提醒",
                        text="disk 90%",
                    )
                ],
                now=clock["now"],
            )[0]
            probe_llm.event_id = ev2.id
            probe_llm.push_text = "反向翻转告警ABC"
            probe_llm.on_before_push = lambda: setattr(feishu_ch, "ready", True)

            out_flip_up = await runtime.watchman_engine.tick(now=clock["now"])
            assert out_flip_up.pushed == 1
            assert [m.text for m in local_ch.delivered] == ["反向翻转告警ABC"]
            assert [m.text for m in feishu_ch.delivered] == ["反向翻转告警ABC"]
            local_proactive_b = [
                m["content"] for m in await app.state.active_messages("local:main") if m["source"] == "proactive"
            ]
            feishu_proactive_b = [
                m["content"] for m in await app.state.active_messages("feishu:42") if m["source"] == "proactive"
            ]
            assert local_proactive_b == ["反向翻转告警ABC"]
            assert feishu_proactive_b == []
    finally:
        release_local.set()
