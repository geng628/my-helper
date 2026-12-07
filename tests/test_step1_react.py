"""Unit tests for Step 1: pure-async minimal ReAct loop, ToolRegistry, and neutral ModelInvoker."""
from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx
import pytest

from personal_assistant.agent.react import ToolStart, ToolStep, TurnEnd, iter_react, run_react
from personal_assistant.agent.tools import Tool, ToolRegistry
from personal_assistant.ai import (
    ApiProviderRegistry,
    AssistantMessage,
    AssistantMessageEvent,
    AsyncProviderHttpClient,
    Context,
    LLMNotConfigured,
    ModelClient,
    ModelProfile,
    NoopModelClient,
    OpenAICompletionsProvider,
    ProviderHttpStatusError,
    StreamDone,
    StreamError,
    StreamOptions,
    StreamStart,
    TextBlock,
    TextDelta,
    TextEnd,
    TextStart,
    ThinkingBlock,
    TokenUsage,
    ToolCall,
    ToolCallEnd,
    ToolCallStart,
    ToolResultMessage,
    UserMessage,
    from_env,
)


# 构造纯内存演示工具注册表，确保 Layer 1/2 单元测试与 Layer 3 cli.py 零反向耦合
def _demo_tools() -> ToolRegistry:
    return ToolRegistry(
        Tool(
            name="get_current_time",
            description="获取当前时间",
            parameters={},
            handler=lambda: "2026-11-26 12:00:00 (Asia/Shanghai)",
        )
    )


# 测试用确定性异步脚本模拟模型（实现纯异步 ModelInvoker 协议）
class ScriptedLLM:
    """Deterministic fake async ModelInvoker that snapshots every Context and replays scripted replies."""

    # 初始化预设响应序列与请求记录列表
    def __init__(self, responses: list[AssistantMessage]) -> None:
        self._responses = list(responses)
        self.requests: list[Context] = []
        self.last_usage: TokenUsage | None = None

    # 异步记录请求 Context 快照并按统一事件流回放下一条预设 AssistantMessage
    async def stream(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AsyncIterator[AssistantMessageEvent]:
        del options
        self.requests.append(
            Context(
                system_prompt=context.system_prompt,
                messages=tuple(context.messages),
                tools=tuple(context.tools),
            )
        )
        if not self._responses:
            raise AssertionError("ScriptedLLM ran out of scripted responses")
        msg = self._responses.pop(0)
        self.last_usage = msg.usage
        yield StreamStart(partial=AssistantMessage())
        for idx, block in enumerate(msg.blocks):
            if isinstance(block, TextBlock):
                yield TextStart(content_index=idx, partial=AssistantMessage())
                yield TextDelta(content_index=idx, text=block.text, partial=msg)
                yield TextEnd(content_index=idx, text=block.text, partial=msg)
            elif isinstance(block, ToolCall):
                yield ToolCallStart(content_index=idx, call_id=block.id, name=block.name, partial=msg)
                yield ToolCallEnd(content_index=idx, tool_call=block, partial=msg)
        reason = "toolUse" if msg.tool_calls else "stop"
        yield StreamDone(reason=reason, message=msg, usage=msg.usage)

    # 异步返回下一条预设响应
    async def complete(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AssistantMessage:
        async for ev in self.stream(context, options):
            if isinstance(ev, StreamDone):
                return ev.message
        raise AssertionError("ScriptedLLM did not emit StreamDone")

    # 异步关闭资源占位
    async def aclose(self) -> None:
        return None


# 构造仅含单个或多个工具调用的中立 AssistantMessage
def _tool_msg(*calls: ToolCall, thinking: str = "") -> AssistantMessage:
    blocks: list[ThinkingBlock | ToolCall] = []
    if thinking:
        blocks.append(ThinkingBlock(text=thinking))
    blocks.extend(calls)
    return AssistantMessage(blocks=tuple(blocks), stop_reason="toolUse")


# 测试无工具调用时直接返回文本、TurnEnd 携带完整轨迹并拒绝已废弃旧参数 on_step
async def test_direct_answer_without_tool_calls() -> None:
    llm = ScriptedLLM([AssistantMessage.from_text("你好，有什么可以帮你？", stop_reason="stop")])
    ctx = Context(system_prompt="sys", messages=(UserMessage("你好"),))

    with pytest.raises(TypeError):
        await run_react(llm, ctx, _demo_tools(), on_step=lambda *_: None)  # type: ignore[call-arg]

    ends: list[TurnEnd] = []
    reply = await run_react(
        llm,
        ctx,
        _demo_tools(),
        on_event=lambda ev: ends.append(ev) if isinstance(ev, TurnEnd) else None,
    )

    assert reply == "你好，有什么可以帮你？"
    assert len(llm.requests) == 1
    assert len(llm.requests[0].tools) == 1
    assert ends and ends[0].messages[-1] == AssistantMessage.from_text("你好，有什么可以帮你？", stop_reason="stop")


# 测试单步工具调用 ReAct 循环与 ToolStep 耗时采集及中立 ToolResultMessage 回传
async def test_single_step_react_loop() -> None:
    steps: list[ToolStep] = []
    tools = ToolRegistry(
        Tool(
            name="lookup_weather",
            description="查询城市天气",
            parameters={"city": "城市名称"},
            handler=lambda city: f"{city}：晴，22°C",
        )
    )
    llm = ScriptedLLM(
        [
            _tool_msg(ToolCall(id="call_1", name="lookup_weather", arguments='{"city": "上海"}')),
            AssistantMessage.from_text("上海今天晴，气温 22°C。", stop_reason="stop"),
        ]
    )
    ctx = Context(messages=(UserMessage("上海今天天气怎么样？"),))

    reply = await run_react(
        llm,
        ctx,
        tools,
        on_event=lambda ev: steps.append(ev) if isinstance(ev, ToolStep) else None,
    )

    assert reply == "上海今天晴，气温 22°C。"
    assert [(s.tool, s.arguments, s.observation) for s in steps] == [
        ("lookup_weather", '{"city": "上海"}', "上海：晴，22°C")
    ]
    assert steps[0].duration_ms >= 0.0
    second_msgs = llm.requests[1].messages
    assert second_msgs[-1] == ToolResultMessage(
        tool_call_id="call_1",
        tool_name="lookup_weather",
        content="上海：晴，22°C",
        is_error=False,
    )


# 测试多步链式工具调用 ReAct 循环
async def test_multi_step_chained_react_loop() -> None:
    steps: list[ToolStep] = []
    tools = ToolRegistry(
        Tool(
            name="find_note",
            description="根据主题查找笔记路径",
            parameters={"topic": "主题"},
            handler=lambda topic: f"notes/{topic}.md",
        ),
        Tool(
            name="read_file",
            description="读取笔记内容",
            parameters={"path": "文件路径"},
            handler=lambda path: f"[{path}] 持有自旋锁时禁止 sleep。",
        ),
    )
    llm = ScriptedLLM(
        [
            _tool_msg(ToolCall(id="c1", name="find_note", arguments='{"topic": "spinlock"}')),
            _tool_msg(ToolCall(id="c2", name="read_file", arguments='{"path": "notes/spinlock.md"}')),
            AssistantMessage.from_text("根据 notes/spinlock.md，持有自旋锁时禁止 sleep。", stop_reason="stop"),
        ]
    )
    ctx = Context(messages=(UserMessage("自旋锁能 sleep 吗？"),))

    reply = await run_react(
        llm,
        ctx,
        tools,
        on_event=lambda ev: steps.append(ev) if isinstance(ev, ToolStep) else None,
    )

    assert "禁止 sleep" in reply
    assert [s.tool for s in steps] == ["find_note", "read_file"]
    assert len(llm.requests) == 3


# 测试工具错误作为观察结果回传（is_error=True）并自愈
async def test_tool_error_as_observation_self_healing() -> None:
    steps: list[ToolStep] = []
    tools = ToolRegistry(
        Tool(
            name="add_numbers",
            description="两数相加",
            parameters={"a": "第一个整数", "b": "第二个整数"},
            handler=lambda a, b: str(int(a) + int(b)),
        )
    )
    llm = ScriptedLLM(
        [
            _tool_msg(
                ToolCall(id="bad_tool", name="nonexistent", arguments="{}"),
                ToolCall(id="bad_json", name="add_numbers", arguments="{not-json"),
            ),
            _tool_msg(ToolCall(id="good", name="add_numbers", arguments='{"a": "19", "b": "23"}')),
            AssistantMessage.from_text("19 + 23 = 42。", stop_reason="stop"),
        ]
    )
    ctx = Context(messages=(UserMessage("算一下 19 加 23"),))

    reply = await run_react(
        llm,
        ctx,
        tools,
        on_event=lambda ev: steps.append(ev) if isinstance(ev, ToolStep) else None,
    )

    assert reply == "19 + 23 = 42。"
    assert "未知工具" in steps[0].observation
    assert "JSON 解析失败" in steps[1].observation
    assert steps[2].observation == "42"
    err_results = [m for m in llm.requests[1].messages if isinstance(m, ToolResultMessage)]
    assert [r.is_error for r in err_results] == [True, True]


# 测试纯 ReAct 循环移除轮次上限，仅在无 toolUse 时自然终止且全程保持 tools 前缀恒定
async def test_unbounded_react_loop_stops_only_when_no_tool_calls() -> None:
    import personal_assistant.agent as agent_pkg
    import personal_assistant.agent.react as react_mod

    assert not hasattr(react_mod, "MAX_TOOL_ROUNDS")
    assert not hasattr(agent_pkg, "MAX_TOOL_ROUNDS")

    steps: list[ToolStep] = []
    tools = ToolRegistry(
        Tool(
            name="ping",
            description="探测工具",
            parameters={},
            handler=lambda: "pong",
        )
    )
    expected_schemas = tools.schemas()
    llm = ScriptedLLM(
        [_tool_msg(ToolCall(id=f"c{i}", name="ping", arguments="{}")) for i in range(1, 7)]
        + [AssistantMessage.from_text("已完成 6 轮连续探测。", stop_reason="stop")]
    )
    ctx = Context(messages=(UserMessage("连续探测直到完成"),))

    with pytest.raises(TypeError):
        iter_react(llm, ctx, tools, max_rounds=4)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        await run_react(llm, ctx, tools, max_rounds=4)  # type: ignore[call-arg]

    ends: list[TurnEnd] = []
    reply = await run_react(
        llm,
        ctx,
        tools,
        on_event=lambda ev: (
            steps.append(ev)
            if isinstance(ev, ToolStep)
            else (ends.append(ev) if isinstance(ev, TurnEnd) else None)
        ),
    )

    assert reply == "已完成 6 轮连续探测。"
    assert len(steps) == 6
    assert len(llm.requests) == 7
    assert all(req.tools == expected_schemas for req in llm.requests)
    tool_msgs = [m for m in ends[0].messages if isinstance(m, ToolResultMessage)]
    assert len(tool_msgs) == 6
    assert all(m.content == "pong" for m in tool_msgs)


# 测试从环境变量构造句柄、OpenAI 翻译器载荷格式与 StreamError 在 iter_react/run_react 中的优雅收束
async def test_model_invoker_from_env_payload_and_stream_error_handling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODE", "off")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    client = from_env()
    assert isinstance(client, NoopModelClient)
    with pytest.raises(LLMNotConfigured):
        await client.complete(Context(messages=(UserMessage("hi"),)))

    captured: dict[str, object] = {}

    # 模拟捕获请求参数的异步流式发送桩
    async def fake_post_stream(url: str, payload: dict[str, object], headers: dict[str, str]) -> AsyncIterator[str]:
        captured["url"] = url
        captured["payload"] = payload
        captured["headers"] = headers
        yield 'data: {"choices":[{"delta":{"role":"assistant","content":"ok"}}]}\n'
        yield "data: [DONE]\n"

    reg = ApiProviderRegistry()
    reg.register(OpenAICompletionsProvider(post_stream=fake_post_stream))
    real_client = ModelClient(
        profile=ModelProfile(
            name="demo",
            api="openai-completions",
            base_url="https://example.com/v1/",
            model="demo-model",
            api_key="sk-test",
        ),
        registry=reg,
    )
    msg = await real_client.complete(Context(messages=(UserMessage("hi"),), tools=_demo_tools().schemas()))
    assert msg.text == "ok"
    assert captured["url"] == "https://example.com/v1/chat/completions"
    assert captured["headers"] == {"Authorization": "Bearer sk-test"}
    sent_payload = captured["payload"]
    assert isinstance(sent_payload, dict)
    assert sent_payload["model"] == "demo-model"
    assert sent_payload["tool_choice"] == "auto"
    assert json.loads(json.dumps(sent_payload["tools"]))[0]["function"]["name"] == "get_current_time"

    # 验证 iter_react 遇 StreamError 透传事件后立即终止且不发 TurnEnd；run_react 遇 StreamError 抛 RuntimeError
    class _ErrorLLM:
        last_usage: TokenUsage | None = None

        # 直接异步产出 StreamStart 与 StreamError
        async def stream(
            self, context: Context, options: StreamOptions | None = None
        ) -> AsyncIterator[AssistantMessageEvent]:
            del context, options
            err_msg = AssistantMessage(stop_reason="error", error_message="rate limit 429")
            yield StreamStart(partial=AssistantMessage())
            yield StreamError(reason="error", message=err_msg, error_message="rate limit 429")

        # 异步接口抛出对应错误
        async def complete(self, context: Context, options: StreamOptions | None = None) -> AssistantMessage:
            raise RuntimeError("rate limit 429")

        # 异步关闭句柄
        async def aclose(self) -> None:
            return None

    err_events = [ev async for ev in iter_react(_ErrorLLM(), Context(messages=(UserMessage("hi"),)), ToolRegistry())]
    assert [type(ev) for ev in err_events] == [StreamStart, StreamError]
    with pytest.raises(RuntimeError, match="rate limit 429"):
        await run_react(_ErrorLLM(), Context(messages=(UserMessage("hi"),)), ToolRegistry())


# 测试 AsyncProviderHttpClient.post_json 对瞬时网络抖动自动重试，但对 HTTP 400 客户端错误绝不重试
async def test_default_post_json_retries_transient_error_but_not_http_400(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from personal_assistant.ai.providers import http as http_mod

    # 跳过重试退避等待以加快确定性单测
    async def _no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(http_mod.asyncio, "sleep", _no_sleep)
    attempts = {"count": 0}

    # 模拟前 2 次遇到连接断开，第 3 次成功返回 JSON
    def flaky_handler(request: httpx.Request) -> httpx.Response:
        del request
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise httpx.ConnectError("EOF occurred in violation of protocol")
        return httpx.Response(200, json={"ok": True})

    async with AsyncProviderHttpClient(
        transport=httpx.MockTransport(flaky_handler),
    ) as client:
        assert await client.post_json("https://example.com/v1", {"a": 1}, {}) == {"ok": True}
    assert attempts["count"] == 3

    bad_attempts = {"count": 0}

    # 模拟 400 Bad Request：必须立刻抛出，不重试
    def bad_request_handler(request: httpx.Request) -> httpx.Response:
        del request
        bad_attempts["count"] += 1
        return httpx.Response(400, content=b"bad")

    async with AsyncProviderHttpClient(
        transport=httpx.MockTransport(bad_request_handler),
    ) as client:
        with pytest.raises(ProviderHttpStatusError) as exc_info:
            await client.post_json("https://example.com/v1", {"a": 1}, {})
    assert exc_info.value.status_code == 400
    assert bad_attempts["count"] == 1


# 测试 ToolStart -> 执行 -> ToolStep 顺序与纯中立 AssistantMessage 空回复/思维链保留
async def test_tool_execution_order_and_neutral_message_preservation() -> None:
    exec_order: list[str] = []
    tools = ToolRegistry(
        Tool(
            name="ping",
            description="探测",
            parameters={"host": "主机"},
            handler=lambda host: (exec_order.append(f"exec:{host}") or f"pong:{host}"),
        )
    )
    llm = ScriptedLLM(
        [
            _tool_msg(ToolCall(id="call_a", name="ping", arguments='{"host": "127.0.0.1"}'), thinking="先探测"),
            AssistantMessage(
                blocks=(ThinkingBlock(text="推演细节"), TextBlock(text="  完成探测  ")),
                stop_reason="stop",
            ),
        ]
    )
    events: list[object] = []
    async for ev in iter_react(llm, Context(messages=(UserMessage("ping"),)), tools):
        if isinstance(ev, ToolStart):
            exec_order.append(f"start:{ev.call_id}")
        elif isinstance(ev, ToolStep):
            exec_order.append(f"step:{ev.call_id}")
        events.append(ev)

    assert exec_order == ["start:call_a", "exec:127.0.0.1", "step:call_a"]
    assert ToolStart(tool="ping", arguments='{"host": "127.0.0.1"}', call_id="call_a", label="ping") in events
    end = next(ev for ev in events if isinstance(ev, TurnEnd))
    assert end.reply == "完成探测"
    assert isinstance(end.messages[-1], AssistantMessage)
    assert end.messages[-1].thinking == "推演细节"

    # 空文本退出不伪造中文兜底
    empty_llm = ScriptedLLM([AssistantMessage(blocks=(ThinkingBlock(text="空回复前内部推理"),), stop_reason="stop")])
    assert await run_react(empty_llm, Context(messages=(UserMessage("hi"),)), ToolRegistry()) == ""


# 测试单阶段 convert_to_llm 边界转换面向不可变 Context 工作，且已彻底移除冗余 transform_context 参数
async def test_convert_to_llm_context_transformer_immutability() -> None:
    seen_stages: list[str] = []
    tools = ToolRegistry(
        Tool(name="echo", description="回显", parameters={"v": "值"}, handler=lambda v: f"ok:{v}")
    )
    llm = ScriptedLLM(
        [
            _tool_msg(ToolCall(id="c1", name="echo", arguments='{"v": "1"}')),
            AssistantMessage.from_text("管道执行完毕", stop_reason="stop"),
        ]
    )
    initial_ctx = Context(
        system_prompt="sys",
        messages=(UserMessage("请调用 echo"),),
    )

    with pytest.raises(TypeError):
        await run_react(llm, initial_ctx, tools, transform_context=lambda x: x)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        iter_react(llm, initial_ctx, tools, transform_context=lambda x: x)  # type: ignore[call-arg]

    # 上下文边界转换：改写 system_prompt 副本但绝不污染原始 initial_ctx
    def convert_to_llm(ctx: Context) -> Context:
        seen_stages.append("convert")
        return Context(
            system_prompt=f"{ctx.system_prompt} [transformed]",
            messages=ctx.messages,
            tools=ctx.tools,
        )

    reply = await run_react(llm, initial_ctx, tools, convert_to_llm=convert_to_llm)

    assert reply == "管道执行完毕"
    assert seen_stages == ["convert", "convert"]
    assert initial_ctx.system_prompt == "sys"
    assert len(initial_ctx.messages) == 1
    assert all(req.system_prompt == "sys [transformed]" for req in llm.requests)
    assert len(llm.requests[0].messages) == 1
    assert len(llm.requests[1].messages) == 3


# 测试 AsyncProviderHttpClient.post_json 读取响应体中途发生瞬时异常时退避重试且对损坏 JSON 不重试
async def test_async_post_json_body_read_retry_and_broken_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from personal_assistant.ai.providers import http as http_mod

    # 跳过重试退避等待以加快确定性单测
    async def _no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(http_mod.asyncio, "sleep", _no_sleep)
    read_attempts = {"count": 0, "closed": 0}

    # 自定义异步响应字节流：前 2 次读取抛瞬时网络异常，第 3 次成功返回 JSON 并统计关闭次数
    class _FlakyStream(httpx.AsyncByteStream):
        # 绑定当前尝试序号
        def __init__(self, attempt: int) -> None:
            self._attempt = attempt

        # 迭代产出字节或抛出瞬时读错误
        async def __aiter__(self) -> AsyncIterator[bytes]:
            if self._attempt == 1:
                raise httpx.RemoteProtocolError("peer closed connection without sending complete message body")
            if self._attempt == 2:
                raise httpx.ReadTimeout("TLS read timed out")
            yield b'{"ok": true}'

        # 记录流确定性关闭
        async def aclose(self) -> None:
            read_attempts["closed"] += 1

    # 按尝试次数返回对应的流式响应
    def flaky_body_handler(request: httpx.Request) -> httpx.Response:
        del request
        read_attempts["count"] += 1
        return httpx.Response(200, stream=_FlakyStream(read_attempts["count"]))

    async with AsyncProviderHttpClient(
        transport=httpx.MockTransport(flaky_body_handler),
    ) as client:
        assert await client.post_json("https://example.com/v1", {"a": 1}, {}) == {"ok": True}
    assert read_attempts["count"] == 3
    assert read_attempts["closed"] == 3

    err_seq: list[Exception] = [
        httpx.ReadError("reset"),
        httpx.ReadTimeout("timed out"),
        httpx.RemoteProtocolError("eof"),
    ]
    seq_attempts = {"count": 0}

    # 始终抛瞬时读异常直至重试耗尽
    class _AlwaysFailStream(httpx.AsyncByteStream):
        # 绑定对应异常实例
        def __init__(self, exc: Exception) -> None:
            self._exc = exc

        # 迭代即抛异常
        async def __aiter__(self) -> AsyncIterator[bytes]:
            raise self._exc
            yield b""

        # 空关闭
        async def aclose(self) -> None:
            return None

    # 依次产出不同读取阶段瞬时异常
    def exhausted_handler(request: httpx.Request) -> httpx.Response:
        del request
        idx = seq_attempts["count"]
        seq_attempts["count"] += 1
        return httpx.Response(200, stream=_AlwaysFailStream(err_seq[idx]))

    async with AsyncProviderHttpClient(
        transport=httpx.MockTransport(exhausted_handler),
    ) as client:
        with pytest.raises(httpx.RemoteProtocolError):
            await client.post_json("https://example.com/v1", {"a": 1}, {})
    assert seq_attempts["count"] == 3

    bad_json_attempts = {"count": 0}

    # 返回语法错误 JSON 字节流：不得盲目重试
    def bad_json_handler(request: httpx.Request) -> httpx.Response:
        del request
        bad_json_attempts["count"] += 1
        return httpx.Response(200, content=b"{broken-json")

    async with AsyncProviderHttpClient(
        transport=httpx.MockTransport(bad_json_handler),
    ) as client:
        with pytest.raises(json.JSONDecodeError):
            await client.post_json("https://example.com/v1", {"a": 1}, {})
    assert bad_json_attempts["count"] == 1


# 测试复用同一 ToolRegistry 实例跨多轮调用 run_react/iter_react 透传当轮 tool_context 且隔离 accept_context=False 工具
async def test_react_forwards_runtime_tool_context_across_turns() -> None:
    from personal_assistant.agent.tools import build_tool

    # 记录模型参数与执行期注入上下文的函数工具
    def probe_ctx(
        query: str,
        limit: str = "5",
        *,
        turn_id: int | None = None,
        label: str = "base",
    ) -> str:
        return f"q={query}|limit={limit}|turn={turn_id}|label={label}"

    # 显式关闭 accept_context=False 的 **values 工具：绝不能被混入执行期 tool_context
    def isolated_fn(**values: str) -> str:
        assert set(values) == {"msg"}, f"unexpected keys: {values!r}"
        return f"pure:{values['msg']}"

    probe_tool = build_tool(
        probe_ctx,
        description="探针工具",
        parameters={"query": "关键词", "limit": "条数"},
        context={"label": "pinned"},
    )
    sub_tool = build_tool(
        isolated_fn,
        name="pure_sub",
        description="上下文隔离工具",
        parameters={"msg": "消息"},
        accept_context=False,
    )
    registry = ToolRegistry(probe_tool, sub_tool)

    # 第 1 轮：仅传必选参数 query 并注入 turn_id=1（同时包含未声明键与同名参数干扰键）
    llm1 = ScriptedLLM(
        [
            _tool_msg(
                ToolCall(id="c1", name="probe_ctx", arguments='{"query": "alpha"}'),
                ToolCall(id="c2", name="pure_sub", arguments='{"msg": "hi"}'),
            ),
            AssistantMessage.from_text("轮次1完成", stop_reason="stop"),
        ]
    )
    steps1: list[ToolStep] = []
    reply1 = await run_react(
        llm1,
        Context(messages=(UserMessage("r1"),)),
        registry,
        on_event=lambda ev: steps1.append(ev) if isinstance(ev, ToolStep) else None,
        tool_context={"turn_id": 1, "unused_ctx": "skip", "query": "HIJACK"},
    )
    assert reply1 == "轮次1完成"
    assert steps1[0].observation == "q=alpha|limit=5|turn=1|label=pinned"
    assert steps1[1].observation == "pure:hi"

    # 第 2 轮复用同一 registry：切换为 turn_id=2 与新 label，验证不残留上一轮状态
    llm2 = ScriptedLLM(
        [
            _tool_msg(ToolCall(id="c3", name="probe_ctx", arguments='{"query": "beta", "limit": 10}')),
            AssistantMessage.from_text("轮次2完成", stop_reason="stop"),
        ]
    )
    steps2: list[ToolStep] = []
    reply2 = await run_react(
        llm2,
        Context(messages=(UserMessage("r2"),)),
        registry,
        on_event=lambda ev: steps2.append(ev) if isinstance(ev, ToolStep) else None,
        tool_context={"turn_id": 2, "label": "override"},
    )
    assert reply2 == "轮次2完成"
    assert steps2[0].observation == "q=beta|limit=10|turn=2|label=override"

    # 第 3 轮直接消费 iter_react 并省略 tool_context，确认回到初始绑定值且不残留 turn_id=2
    llm3 = ScriptedLLM(
        [
            _tool_msg(ToolCall(id="c4", name="probe_ctx", arguments='{"query": "gamma"}')),
            AssistantMessage.from_text("轮次3完成", stop_reason="stop"),
        ]
    )
    events3 = [ev async for ev in iter_react(llm3, Context(messages=(UserMessage("r3"),)), registry)]
    step3 = next(ev for ev in events3 if isinstance(ev, ToolStep))
    assert step3.observation == "q=gamma|limit=5|turn=None|label=pinned"
