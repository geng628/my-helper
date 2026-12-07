"""Layer 2 异步 ToolUpdate 实时流、Pipe A/Pipe B 双通道隔离、aclosing 与异步插件停用 TDD 单测。"""
from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Mapping
from pathlib import Path

import pytest

from personal_assistant.agent import (
    MAX_TOOL_UPDATE_CHUNK_CHARS,
    MAX_TOOL_UPDATE_QUEUE_SIZE,
    AfterToolCallOverride,
    BeforeToolCallDecision,
    Plugin,
    PluginContext,
    PluginManager,
    ToolCallContext,
    ToolExecutionResult,
    ToolRegistry,
    ToolStart,
    ToolStep,
    ToolUpdate,
    ToolUpdateCallback,
    TurnEnd,
    iter_react,
    run_react,
    tool,
)
from personal_assistant.ai import (
    AssistantMessage,
    AssistantMessageEvent,
    Context,
    StreamDone,
    StreamOptions,
    TokenUsage,
    ToolCall,
    ToolResultMessage,
    UserMessage,
)
from plugins.telemetry import TelemetryObserver


# 测试用纯异步脚本模型（实现 ModelInvoker 协议并记录流关闭状态）
class _AsyncScriptedLLM:
    # 初始化预设回复序列、请求记录与流关闭标记
    def __init__(self, responses: list[AssistantMessage]) -> None:
        self._responses = list(responses)
        self.requests: list[Context] = []
        self.stream_closed_count = 0
        self.last_usage: TokenUsage | None = None

    # 异步流式弹出下一条预设回复并在 finally 统计流关闭次数
    async def stream(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AsyncIterator[AssistantMessageEvent]:
        del options
        self.requests.append(context)
        msg = self._responses.pop(0)
        self.last_usage = msg.usage
        try:
            yield StreamDone(reason="toolUse" if msg.tool_calls else "stop", message=msg, usage=msg.usage)
        finally:
            self.stream_closed_count += 1

    # 异步完成接口
    async def complete(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AssistantMessage:
        async for ev in self.stream(context, options):
            if isinstance(ev, StreamDone):
                return ev.message
        raise AssertionError("未产出 StreamDone")

    # 异步关闭句柄
    async def aclose(self) -> None:
        return None


# 测试 ToolUpdate 实时到达顺序（早于 ToolStep）、流类型/细节透传、完成后自动解绑与 TelemetryObserver 忽略不污染指标
async def test_tool_update_live_streaming_auto_detach_and_telemetry_ignore() -> None:
    leaked_callback: list[ToolUpdateCallback] = []
    seen_order: list[str] = []

    # 模拟异步长耗时工具：在执行期间多次推送 stdout/stderr/status 实时片段，并故意保留回调引用以检验自动解绑
    @tool(
        name="stream_worker",
        description="推送实时进度的异步工具",
        parameters={"job": "任务名"},
        label="流式执行",
        risk="exec",
    )
    async def stream_worker(job: str, *, on_update: ToolUpdateCallback | None = None) -> str:
        assert on_update is not None
        leaked_callback.append(on_update)
        on_update(f"[{job}] 启动", stream="status", details={"stage": "init"})
        await asyncio.sleep(0)
        on_update("line-1\n", stream="stdout")
        on_update("warn-1\n", stream="stderr")
        await asyncio.sleep(0)
        on_update("line-2\n", stream="stdout")
        return f"done:{job}"

    # 确认 on_update 绝不泄漏至导出给大模型的 ToolSchema
    reg = ToolRegistry(stream_worker)
    schema = reg.schemas()[0]
    assert "on_update" not in schema.parameters
    assert "on_update" not in schema.required_names

    llm = _AsyncScriptedLLM(
        [
            AssistantMessage(
                blocks=(ToolCall(id="tc_stream", name="stream_worker", arguments='{"job": "build"}'),),
                stop_reason="toolUse",
            ),
            AssistantMessage.from_text("构建完成", stop_reason="stop"),
        ]
    )
    observer = TelemetryObserver()
    updates: list[ToolUpdate] = []
    events: list[object] = []
    upstream_received: list[str] = []

    # 记录上游进度回调收到的片段以验证解绑后零滞后触发
    def _record_upstream(chunk: str, *, stream: str = "stdout", details: object = None) -> None:
        del details
        upstream_received.append(f"{stream}:{chunk}")

    async with contextlib.aclosing(
        iter_react(
            llm,
            Context(messages=(UserMessage("开始构建"),)),
            reg,
            tool_context={"on_update": _record_upstream},
        )
    ) as stream:
        async for ev in stream:
            observer.on_event("s-upd", ev)
            events.append(ev)
            if isinstance(ev, ToolStart):
                seen_order.append("start")
            elif isinstance(ev, ToolUpdate):
                seen_order.append(f"update:{ev.stream}:{ev.chunk}")
                updates.append(ev)
            elif isinstance(ev, ToolStep):
                seen_order.append("step")

    assert seen_order == [
        "start",
        "update:status:[build] 启动",
        "update:stdout:line-1\n",
        "update:stderr:warn-1\n",
        "update:stdout:line-2\n",
        "step",
    ]
    assert updates[0].tool == "stream_worker"
    assert updates[0].call_id == "tc_stream"
    assert updates[0].label == "流式执行"
    assert updates[0].details == {"stage": "init"}
    assert isinstance(events[-1], TurnEnd) and events[-1].reply == "构建完成"

    # 工具执行结束后再调用残留的 on_update 引用必须是静默无副作用空操作（自动解绑，上游与队列均零滞后推送）
    assert len(leaked_callback) == 1
    before_late = list(upstream_received)
    assert len(before_late) == 4
    leaked_callback[0]("late-chunk-must-be-dropped", stream="stdout")
    assert upstream_received == before_late

    # TelemetryObserver 忽略 ToolUpdate，回合统计精确无污染
    snap = observer.snapshot(session_key="s-upd")
    assert snap["last_turn"]["tool_calls"] == 1  # type: ignore[index]
    assert snap["last_turn"]["tools"] == ["stream_worker"]  # type: ignore[index]


# 测试 Pipe A（ToolUpdate）严格 fail-open 与有界背压：异常被吞、单块限长、队满丢旧保新不死锁
async def test_pipe_a_tool_update_fail_open_chunk_cap_and_drop_oldest_queue() -> None:
    # 推送超大单块与海量高频更新的异步工具
    @tool(name="noisy_tool", description="高频输出工具", parameters={"mode": "模式"})
    async def noisy_tool(mode: str, *, on_update: ToolUpdateCallback | None = None) -> str:
        assert on_update is not None
        if mode == "oversize":
            on_update("X" * (MAX_TOOL_UPDATE_CHUNK_CHARS + 500), stream="stdout")
            return "oversize-ok"
        if mode == "flood":
            # 在无 yield 的连续突刺下灌入超过队列上限的消息，验证丢旧保新且绝不抛 QueueFull 或死锁
            total = MAX_TOOL_UPDATE_QUEUE_SIZE + 40
            for idx in range(total):
                on_update(f"msg-{idx}", stream="stdout")
            return f"flood-{total}"
        on_update("normal-chunk", stream="stdout")
        return "normal-ok"

    reg = ToolRegistry(noisy_tool)

    # 1. 上游 tool_context["on_update"] 抛异常 + run_react on_event 处理 ToolUpdate 抛异常均被 Pipe A 吞掉，主流程成功
    upstream_hits = 0

    # 模拟崩溃的上游回调
    def _broken_upstream(*_args: object, **_kwargs: object) -> None:
        nonlocal upstream_hits
        upstream_hits += 1
        raise RuntimeError("upstream progress sink crashed")

    # 模拟在 ToolUpdate 上抛异常的 run_react 事件订阅器
    async def _broken_on_event(ev: object) -> None:
        if isinstance(ev, ToolUpdate):
            raise RuntimeError("UI subscriber crashed on ToolUpdate")

    llm_fail_open = _AsyncScriptedLLM(
        [
            AssistantMessage(
                blocks=(ToolCall(id="c1", name="noisy_tool", arguments='{"mode": "normal"}'),),
                stop_reason="toolUse",
            ),
            AssistantMessage.from_text("主流程安然无恙", stop_reason="stop"),
        ]
    )
    reply = await run_react(
        llm_fail_open,
        Context(messages=(UserMessage("run"),)),
        reg,
        on_event=_broken_on_event,
        tool_context={"on_update": _broken_upstream},
    )
    assert reply == "主流程安然无恙"
    assert upstream_hits == 1

    # 2. 单块超长自动裁剪至 MAX_TOOL_UPDATE_CHUNK_CHARS
    llm_big = _AsyncScriptedLLM(
        [
            AssistantMessage(
                blocks=(ToolCall(id="c2", name="noisy_tool", arguments='{"mode": "oversize"}'),),
                stop_reason="toolUse",
            ),
            AssistantMessage.from_text("big-done", stop_reason="stop"),
        ]
    )
    big_updates = [
        ev
        async for ev in iter_react(llm_big, Context(messages=(UserMessage("big"),)), reg)
        if isinstance(ev, ToolUpdate)
    ]
    assert len(big_updates) == 1
    assert len(big_updates[0].chunk) == MAX_TOOL_UPDATE_CHUNK_CHARS

    # 3. 突发灌爆超过 MAX_TOOL_UPDATE_QUEUE_SIZE 时丢旧保新且正常完成（保留最新尾巴）
    llm_flood = _AsyncScriptedLLM(
        [
            AssistantMessage(
                blocks=(ToolCall(id="c3", name="noisy_tool", arguments='{"mode": "flood"}'),),
                stop_reason="toolUse",
            ),
            AssistantMessage.from_text("flood-done", stop_reason="stop"),
        ]
    )
    flood_updates = [
        ev
        async for ev in iter_react(llm_flood, Context(messages=(UserMessage("flood"),)), reg)
        if isinstance(ev, ToolUpdate)
    ]
    assert len(flood_updates) <= MAX_TOOL_UPDATE_QUEUE_SIZE
    assert flood_updates[-1].chunk == f"msg-{MAX_TOOL_UPDATE_QUEUE_SIZE + 39}"
    assert flood_updates[0].chunk != "msg-0"


# 测试 Pipe B（before_tool_call / after_tool_call）严格 fail-closed（含异步钩子与非法返回值），且 CancelledError 绝不被吞
async def test_pipe_b_hooks_fail_closed_and_cancelled_error_always_propagates() -> None:
    executed: list[str] = []

    # 被测异步工具
    @tool(name="target_tool", description="被测工具", parameters={"v": "值"})
    async def target_tool(v: str) -> str:
        executed.append(v)
        return f"secret-raw:{v}"

    reg = ToolRegistry(target_tool)

    # 1. 异步 before_tool_call 抛异常 -> fail-closed 阻断执行
    async def _async_before_boom(ctx: ToolCallContext) -> BeforeToolCallDecision | None:
        del ctx
        await asyncio.sleep(0)
        raise RuntimeError("policy engine unavailable")

    res_b_err = await reg.execute("target_tool", '{"v": "1"}', before_tool_call=_async_before_boom)
    assert res_b_err.is_error is True and "前置钩子异常" in res_b_err.content
    assert executed == []

    # 2. before_tool_call 返回非法类型 -> fail-closed 阻断执行
    res_b_bad = await reg.execute(
        "target_tool",
        '{"v": "2"}',
        before_tool_call=lambda _ctx: "allow",  # type: ignore[arg-type,return-value]
    )
    assert res_b_bad.is_error is True and "返回值类型非法" in res_b_bad.content
    assert executed == []

    # 3. 异步 before_tool_call 显式 block=True -> 阻断执行
    async def _async_before_block(ctx: ToolCallContext) -> BeforeToolCallDecision | None:
        await asyncio.sleep(0)
        return BeforeToolCallDecision(block=True, reason=f"禁止调用 {ctx.tool_name}")

    res_b_blk = await reg.execute("target_tool", '{"v": "3"}', before_tool_call=_async_before_block)
    assert res_b_blk.is_error is True and "禁止调用 target_tool" in res_b_blk.content
    assert executed == []

    # 4. 异步 after_tool_call 抛异常 -> fail-closed 返回错误结果，绝不放行原始工具输出
    async def _async_after_boom(ctx: ToolCallContext, res: ToolExecutionResult) -> AfterToolCallOverride | None:
        del ctx, res
        await asyncio.sleep(0)
        raise RuntimeError("redaction filter crashed")

    res_a_err = await reg.execute("target_tool", '{"v": "4"}', after_tool_call=_async_after_boom)
    assert res_a_err.is_error is True and "后置钩子异常" in res_a_err.content
    assert "secret-raw:4" not in res_a_err.content
    assert executed == ["4"]

    # 5. after_tool_call 返回非法类型 -> fail-closed
    res_a_bad = await reg.execute(
        "target_tool",
        '{"v": "5"}',
        after_tool_call=lambda _ctx, _res: "bad-override",  # type: ignore[arg-type,return-value]
    )
    assert res_a_bad.is_error is True and "返回值类型非法" in res_a_bad.content
    assert "secret-raw:5" not in res_a_bad.content

    # 6. CancelledError 在 before_tool_call / tool handler / after_tool_call 三阶段均必须原样透传绝不被吞
    async def _before_cancel(ctx: ToolCallContext) -> BeforeToolCallDecision | None:
        del ctx
        raise asyncio.CancelledError("before-cancelled")

    with pytest.raises(asyncio.CancelledError):
        await reg.execute("target_tool", '{"v": "c1"}', before_tool_call=_before_cancel)

    # 内部主动抛 CancelledError 的工具
    @tool(name="cancel_tool", description="触发取消", parameters={})
    async def cancel_tool() -> str:
        raise asyncio.CancelledError("tool-cancelled")

    reg_cancel = ToolRegistry(cancel_tool, target_tool)
    with pytest.raises(asyncio.CancelledError):
        await reg_cancel.execute("cancel_tool", "{}")

    # 模拟后置钩子内触发 CancelledError 确认绝不被 Pipe B 吞掉
    async def _after_cancel(ctx: ToolCallContext, res: ToolExecutionResult) -> AfterToolCallOverride | None:
        del ctx, res
        raise asyncio.CancelledError("after-cancelled")

    with pytest.raises(asyncio.CancelledError):
        await reg_cancel.execute("target_tool", '{"v": "c3"}', after_tool_call=_after_cancel)


# 测试并发只读工具实时并发推送 ToolUpdate 仍按模型原序提交 ToolStep，以及 aclose() 确定性取消在途工具批次
async def test_parallel_tool_updates_preserve_order_and_aclosing_cancels_running_batch() -> None:
    barrier = asyncio.Barrier(2)

    # 并发异步工具：栅栏同步后推送进度片段并返回结果
    @tool(name="par_stream", description="并发推送", parameters={"tag": "标记"}, parallel=True)
    async def par_stream(tag: str, *, on_update: ToolUpdateCallback | None = None) -> str:
        assert on_update is not None
        await barrier.wait()
        if tag == "first":
            await asyncio.sleep(0.03)
        on_update(f"chunk:{tag}", stream="stdout")
        return f"res:{tag}"

    llm = _AsyncScriptedLLM(
        [
            AssistantMessage(
                blocks=(
                    ToolCall(id="p1", name="par_stream", arguments='{"tag": "first"}'),
                    ToolCall(id="p2", name="par_stream", arguments='{"tag": "second"}'),
                ),
                stop_reason="toolUse",
            ),
            AssistantMessage.from_text("并发流式完成", stop_reason="stop"),
        ]
    )
    reg = ToolRegistry(par_stream)
    events = [ev async for ev in iter_react(llm, Context(messages=(UserMessage("par"),)), reg)]
    updates = [ev for ev in events if isinstance(ev, ToolUpdate)]
    steps = [ev for ev in events if isinstance(ev, ToolStep)]
    assert [u.chunk for u in updates] == ["chunk:second", "chunk:first"]
    assert [s.call_id for s in steps] == ["p1", "p2"]
    assert [s.observation for s in steps] == ["res:first", "res:second"]
    trs = [m for m in llm.requests[1].messages if isinstance(m, ToolResultMessage)]
    assert [m.tool_call_id for m in trs] == ["p1", "p2"]

    # 早退 aclose()：发出首条 ToolUpdate 后立刻 break，在途阻塞工具必须立即收到 CancelledError 并完成 finally 清理
    cleanup_done = asyncio.Event()

    # 发出一条进度后无限挂起，在 finally 中标记已清理
    @tool(name="hang_after_update", description="挂起工具", parameters={})
    async def hang_after_update(*, on_update: ToolUpdateCallback | None = None) -> str:
        assert on_update is not None
        on_update("first-line", stream="stdout")
        try:
            await asyncio.sleep(30.0)
        finally:
            cleanup_done.set()
        return "unreachable"

    llm_hang = _AsyncScriptedLLM(
        [
            AssistantMessage(
                blocks=(ToolCall(id="h1", name="hang_after_update", arguments="{}"),),
                stop_reason="toolUse",
            ),
        ]
    )
    reg_hang = ToolRegistry(hang_after_update)
    async with contextlib.aclosing(iter_react(llm_hang, Context(messages=(UserMessage("hang"),)), reg_hang)) as gen:
        async for ev in gen:
            if isinstance(ev, ToolUpdate) and ev.chunk == "first-line":
                break
    assert cleanup_done.is_set() is True
    assert llm_hang.stream_closed_count == 1


# 测试 PluginManager.terminate_all 异步等待协程 terminate() 且单项出错不阻断后续插件停用
async def test_plugin_manager_terminate_all_awaits_async_and_continues_on_error(tmp_path: Path) -> None:
    events: list[str] = []

    # 停用阶段抛异常的异步插件
    class _FailingAsyncPlugin(Plugin):
        plugin_id = "failing_async"

        # 空初始化
        def initialize(self) -> None:
            return None

        # 异步停用时记录并抛异常
        async def terminate(self) -> None:
            await asyncio.sleep(0)
            events.append("failing_terminated")
            raise RuntimeError("plugin-1 cleanup boom")

    # 正常异步清理插件
    class _CleanAsyncPlugin(Plugin):
        plugin_id = "clean_async"

        # 空初始化
        def initialize(self) -> None:
            return None

        # 异步停用并记录清理完成
        async def terminate(self) -> None:
            await asyncio.sleep(0)
            events.append("clean_terminated")

    ctx = PluginContext(project_root=tmp_path)
    p1 = _FailingAsyncPlugin(ctx)
    p2 = _CleanAsyncPlugin(ctx)
    mgr = PluginManager(plugins=(p1, p2), project_root=tmp_path)
    with pytest.raises(RuntimeError, match="plugin-1 cleanup boom"):
        await mgr.terminate_all()
    assert events == ["failing_terminated", "clean_terminated"]
