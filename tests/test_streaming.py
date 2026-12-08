"""TDD 单测：微内核 SSE 流式管道、12 种规范事件透传、ObserverProtocol 插槽隔离与 Web SSE 端点。"""
from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from pathlib import Path

import httpx
import pytest

from personal_assistant.ai import (
    ApiProviderRegistry,
    AssistantMessage,
    AssistantMessageEvent,
    AsyncProviderHttpClient,
    CacheMonitor,
    Context,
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
    ThinkingDelta,
    ThinkingEnd,
    ThinkingStart,
    TokenUsage,
    ToolCall,
    ToolCallEnd,
    ToolCallStart,
    ToolSchema,
    UserMessage,
)


# 将预设 SSE 行列表包装为异步行迭代器，供流式翻译器单测复用
async def _aiter_lines(lines: list[str]) -> AsyncIterator[str]:
    for line in lines:
        yield line


# 通用脚本化纯异步测试模型（实现 ModelInvoker）：支持逐轮事件列表、静态 AssistantMessage 与动态回调
class ScriptedStreamLLM:
    # 保存逐轮剧本或动态生成回调
    def __init__(
        self,
        turns: list[list[AssistantMessageEvent] | AssistantMessage]
        | Callable[["ScriptedStreamLLM", Context], AssistantMessage],
    ) -> None:
        self._turns = turns if callable(turns) else list(turns)
        self.last_usage: TokenUsage | None = None

    # 将静态 AssistantMessage 异步展开为规范流式事件序列
    async def _emit_message(self, msg: AssistantMessage) -> AsyncIterator[AssistantMessageEvent]:
        self.last_usage = msg.usage if msg.usage is not None else self.last_usage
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
        yield StreamDone(
            reason=reason,
            message=msg,
            usage=msg.usage if msg.usage is not None else self.last_usage,
        )

    # 异步回放逐轮流式事件序列；静态 AssistantMessage 或回调自动包装为事件流
    async def stream(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AsyncIterator[AssistantMessageEvent]:
        del options
        if callable(self._turns):
            msg = self._turns(self, context)
            async for ev in self._emit_message(msg):
                yield ev
            return
        item = self._turns.pop(0)
        if isinstance(item, list):
            for ev in item:
                if isinstance(ev, StreamDone):
                    self.last_usage = ev.usage
                yield ev
            return
        async for ev in self._emit_message(item):
            yield ev

    # 异步消费一轮调用并返回 AssistantMessage
    async def complete(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AssistantMessage:
        async for ev in self.stream(context, options):
            if isinstance(ev, StreamError):
                raise RuntimeError(ev.error_message)
            if isinstance(ev, StreamDone):
                return ev.message
        raise AssertionError("ScriptedStreamLLM did not emit StreamDone")

    # 异步关闭空实现
    async def aclose(self) -> None:
        return None


# 测试 OpenAICompletionsProvider.stream 异步解析多帧 SSE 文本、计算 ttft/latency 并由 TrackingModelClient 单次记账
async def test_openai_sse_text_streaming_and_tracking_client() -> None:
    sse_lines = [
        ": keep-alive\n",
        "data:\n",
        'data: {"choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}\n',
        'data: {"choices":[{"index":0,"delta":{"content":"你好"}}]}\n',
        'data: {"choices":[{"index":0,"delta":{"content":"，世界！"}}]}\n',
        'data: {"choices":[],"usage":{"prompt_tokens":120,"prompt_cache_hit_tokens":64,"completion_tokens":6}}\n',
        "data: [DONE]\n",
    ]
    captured_payloads: list[dict[str, object]] = []

    # 返回预设异步 SSE 行序列并记录请求载荷的测试桩
    async def fake_post_stream(url: str, payload: dict[str, object], headers: dict[str, str]) -> AsyncIterator[str]:
        assert url == "https://api.example.com/v1/chat/completions"
        assert headers["Authorization"] == "Bearer sk-stream"
        captured_payloads.append(dict(payload))
        for line in sse_lines:
            yield line

    reg = ApiProviderRegistry()
    reg.register(OpenAICompletionsProvider(post_stream=fake_post_stream))
    raw = ModelClient(
        profile=ModelProfile(
            name="ds",
            api="openai-completions",
            base_url="https://api.example.com/v1/",
            model="deepseek-chat",
            api_key="sk-stream",
        ),
        registry=reg,
    )
    monitor = CacheMonitor()
    tracked = monitor.wrap(raw, session_key="s-stream")
    events = [ev async for ev in tracked.stream(Context(system_prompt="sys", messages=(UserMessage("hi"),)))]

    assert [ev.text for ev in events if isinstance(ev, TextDelta)] == ["你好", "，世界！"]
    done = next(ev for ev in events if isinstance(ev, StreamDone))
    assert done.message.text == "你好，世界！"
    assert done.reason == "stop"
    assert done.usage == TokenUsage(prompt_tokens=120, cached_tokens=64, completion_tokens=6)
    assert done.ttft_ms is not None and 0.0 <= done.ttft_ms <= done.latency_ms
    assert tracked.last_usage == raw.last_usage == done.usage
    assert captured_payloads[0]["stream_options"] == {"include_usage": True}
    assert monitor.summary()["cached_tokens"] == 64


# 测试 SSE 分片增量 tool_calls 拼装、stream_options 400 自动降级，以及流内 error JSON 转为 StreamError
async def test_openai_sse_tool_calls_400_fallback_and_midstream_error() -> None:
    call_payloads: list[dict[str, object]] = []

    # 模拟首请求含 stream_options 返回 HTTP 400、去掉后流式返回多索引分片 tool_calls
    def _mock_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        call_payloads.append(body)
        if "stream_options" in body:
            return httpx.Response(400, content=b'{"error":"stream_options unsupported"}')
        raw_sse = (
            'data: {"choices":[{"index":0,"delta":{"role":"assistant","tool_calls":['
            '{"index":0,"id":"c_1","type":"function","function":{"name":"add_","arguments":"{\\"a\\":"}},'
            '{"index":1,"id":"c_2","type":"function","function":{"name":"ping","arguments":""}}]}}]}\n'
            'data: {"choices":[{"index":0,"delta":{"tool_calls":['
            '{"index":0,"function":{"name":"num","arguments":" \\"1\\"}"}},'
            '{"index":1,"function":{"arguments":"{}"}}]}}]}\n'
            "data: [DONE]\n"
        ).encode("utf-8")
        return httpx.Response(200, content=raw_sse)

    model = ModelProfile(name="m", api="openai-completions", base_url="https://api.example.com/v1", model="m", api_key="k")
    async with AsyncProviderHttpClient(transport=httpx.MockTransport(_mock_handler)) as http_client:
        provider = OpenAICompletionsProvider(http_client=http_client)
        events = [
            ev
            async for ev in provider.stream(
                model,
                Context(messages=(UserMessage("calc"),), tools=(ToolSchema("add_num", "相加", {}),)),
            )
        ]

    assert len(call_payloads) == 2 and "stream_options" in call_payloads[0] and "stream_options" not in call_payloads[1]
    done = next(ev for ev in events if isinstance(ev, StreamDone))
    assert done.reason == "toolUse"
    assert done.message.tool_calls == (
        ToolCall(id="c_1", name="add_num", arguments='{"a": "1"}'),
        ToolCall(id="c_2", name="ping", arguments="{}"),
    )

    # 流内 error JSON 转为 StreamError，且前文 TextDelta 已正常吐出
    err_provider = OpenAICompletionsProvider(
        post_stream=lambda *_a: _aiter_lines(
            [
                'data: {"choices":[{"index":0,"delta":{"content":"一半"}}]}\n',
                'data: {"error":{"message":"rate_limit"}}\n',
            ]
        )
    )
    err_events = [ev async for ev in err_provider.stream(model, Context(messages=(UserMessage("hi"),)))]
    assert any(isinstance(ev, TextDelta) and ev.text == "一半" for ev in err_events)
    assert isinstance(err_events[-1], StreamError)
    assert "rate_limit" in err_events[-1].error_message


# 测试 iter_react 异步透传 ThinkingDelta / TextDelta / StreamDone 并按序产出 ToolStart -> ToolStep -> TurnEnd
async def test_iter_react_emits_slim_typed_events() -> None:
    from personal_assistant.agent import Tool, ToolRegistry, ToolStart, ToolStep, TurnEnd, iter_react

    # 纯异步脚本化模型桩：逐轮异步弹出预设事件流
    class _AsyncEventLLM:
        last_usage: TokenUsage | None = None

        # 初始化逐轮事件序列
        def __init__(self, turns: list[list[AssistantMessageEvent]]) -> None:
            self._turns = list(turns)

        # 异步逐条吐出当前轮事件
        async def stream(
            self,
            context: Context,
            options: StreamOptions | None = None,
        ) -> AsyncIterator[AssistantMessageEvent]:
            del context, options
            for ev in self._turns.pop(0):
                if isinstance(ev, StreamDone):
                    self.last_usage = ev.usage
                yield ev

        # 异步完成占位
        async def complete(
            self,
            context: Context,
            options: StreamOptions | None = None,
        ) -> AssistantMessage:
            raise NotImplementedError

        # 异步关闭句柄
        async def aclose(self) -> None:
            return None

    observed_before_exec: list[object] = []
    streamed_events: list[object] = []

    # 在工具执行瞬间快照已产出事件，验证 ToolStart 必先于工具执行、ToolStep 必在之后
    def double_handler(n: str) -> str:
        observed_before_exec.extend(streamed_events)
        return str(int(n) * 2)

    step1_msg = AssistantMessage(
        blocks=(
            ThinkingBlock(text="先调用翻倍工具"),
            ToolCall(id="t1", name="double", arguments='{"n": "21"}'),
        ),
        stop_reason="toolUse",
        usage=TokenUsage(prompt_tokens=50, cached_tokens=20, completion_tokens=10),
    )
    step2_msg = AssistantMessage(
        blocks=(ThinkingBlock(text="整理答案"), TextBlock(text="结果是 42")),
        stop_reason="stop",
        usage=TokenUsage(prompt_tokens=80, cached_tokens=50, completion_tokens=6),
    )
    llm = _AsyncEventLLM(
        [
            [
                ThinkingDelta(content_index=0, text="先调用翻倍工具"),
                StreamDone(reason="toolUse", message=step1_msg, usage=step1_msg.usage, ttft_ms=12.0, latency_ms=30.0),
            ],
            [
                ThinkingDelta(content_index=0, text="整理答案"),
                TextDelta(content_index=1, text="结果"),
                TextDelta(content_index=1, text="是 42"),
                StreamDone(reason="stop", message=step2_msg, usage=step2_msg.usage, ttft_ms=8.5, latency_ms=25.0),
            ],
        ]
    )
    registry = ToolRegistry(Tool(name="double", description="翻倍", parameters={"n": "整数"}, handler=double_handler))
    async for ev in iter_react(llm, Context(messages=(UserMessage("21 翻倍"),)), registry):
        streamed_events.append(ev)

    assert isinstance(observed_before_exec[-1], ToolStart)
    assert not any(isinstance(ev, ToolStep) for ev in observed_before_exec)
    assert [type(ev) for ev in streamed_events] == [
        ThinkingDelta,
        StreamDone,
        ToolStart,
        ToolStep,
        ThinkingDelta,
        TextDelta,
        TextDelta,
        StreamDone,
        TurnEnd,
    ]
    assert streamed_events[0] == ThinkingDelta(content_index=0, text="先调用翻倍工具")
    assert streamed_events[2] == ToolStart(tool="double", arguments='{"n": "21"}', call_id="t1", label="double")
    step = streamed_events[3]
    assert isinstance(step, ToolStep)
    assert step.tool == "double" and step.observation == "42" and step.call_id == "t1" and step.duration_ms >= 0.0
    assert [ev.text for ev in streamed_events if isinstance(ev, TextDelta)] == ["结果", "是 42"]
    end = streamed_events[-1]
    assert isinstance(end, TurnEnd) and end.reply == "结果是 42" and end.total_ms >= 0.0


# 测试 TelemetryObserver 与 AssistantApp 处理 ThinkingDelta / ToolStart 统计精确
async def test_telemetry_and_app_handle_thinking_delta_and_tool_start(tmp_path: Path) -> None:
    from personal_assistant.agent import ToolStart
    from personal_assistant.assistant.app import AssistantApp
    from plugins.telemetry import TelemetryObserver

    obs = TelemetryObserver()
    m1 = AssistantMessage(
        blocks=(ThinkingBlock("先看当前时间"), ToolCall(id="tc_1", name="get_current_time", arguments="{}")),
        stop_reason="toolUse",
        usage=TokenUsage(prompt_tokens=60, cached_tokens=20, completion_tokens=10),
    )
    m2 = AssistantMessage(
        blocks=(ThinkingBlock("整理答复"), TextBlock("你好！")),
        stop_reason="stop",
        usage=TokenUsage(prompt_tokens=90, cached_tokens=60, completion_tokens=5),
    )
    llm = ScriptedStreamLLM(
        [
            [
                ThinkingDelta(content_index=0, text="先看当前时间"),
                StreamDone(reason="toolUse", message=m1, usage=m1.usage, ttft_ms=11.0, latency_ms=22.0),
            ],
            [
                ThinkingDelta(content_index=0, text="整理答复"),
                TextDelta(content_index=1, text="你好！"),
                StreamDone(reason="stop", message=m2, usage=m2.usage, ttft_ms=7.0, latency_ms=18.0),
            ],
        ]
    )
    seen_events: list[object] = []
    app = await AssistantApp.create(data_root=tmp_path / "data", llm=llm, observers=[obs])
    try:
        frames = [frame async for frame in app.stream_chat("现在几点", chat_id="s-think", on_event=seen_events.append)]
    finally:
        await app.aclose()

    assert any(isinstance(ev, ThinkingDelta) for ev in seen_events)
    assert any(isinstance(ev, ToolStart) and ev.tool == "get_current_time" and ev.call_id == "tc_1" for ev in seen_events)
    assert [f["type"] for f in frames] == [
        "thinking_delta",
        "tool_start",
        "tool_step",
        "thinking_delta",
        "text_delta",
        "done",
    ]
    assert frames[0] == {"type": "thinking_delta", "text": "先看当前时间"}
    assert frames[1] == {
        "type": "tool_start",
        "tool": "get_current_time",
        "label": "get_current_time",
        "arguments": "{}",
        "call_id": "tc_1",
    }
    assert frames[2]["tool"] == "get_current_time" and frames[2]["call_id"] == "tc_1"
    assert frames[3] == {"type": "thinking_delta", "text": "整理答复"}
    assert frames[4] == {"type": "text_delta", "text": "你好！"}
    done_frame = frames[-1]
    assert done_frame["reply"] == "你好！"
    assert done_frame["thinking"] == "先看当前时间整理答复"
    assert done_frame["tool_calls"][0]["call_id"] == "tc_1"  # type: ignore[index]
    last_turn = done_frame["telemetry"]["telemetry"]["last_turn"]  # type: ignore[index]
    assert last_turn["llm_calls"] == 2
    assert last_turn["tool_calls"] == 1
    assert last_turn["tools"] == ["get_current_time"]
    assert last_turn["ttft_ms"] == 11.0
    assert last_turn["llm_ms"] == 40.0
    assert last_turn["prompt_tokens"] == 150
    assert last_turn["cached_tokens"] == 80


# 测试 AssistantApp.stream_chat、后台沉淀 TaskEvent 广播及坏观测插件的故障隔离
async def test_assistant_app_stream_chat_and_observer_fault_isolation(tmp_path: Path) -> None:
    from personal_assistant.agent import ObserverProtocol, TaskEvent
    from personal_assistant.assistant.app import AssistantApp
    from personal_assistant.assistant.consolidator import ConsolidationPolicy

    # 记录按 session_key 分发的全部事件
    class RecordingObserver:
        name = "recorder"

        # 初始化事件缓冲列表
        def __init__(self) -> None:
            self.events: list[tuple[str, object]] = []

        # 记录会话标识与事件对象
        def on_event(self, session_key: str, event: object) -> None:
            self.events.append((session_key, event))

        # 返回只读观测快照
        def snapshot(self, *, session_key: str | None = None) -> dict[str, object]:
            return {"count": len(self.events), "session_key": session_key}

    # 始终抛异常的损坏观测器（验证故障隔离）
    class BrokenObserver:
        name = "broken"

        # 回调抛错
        def on_event(self, session_key: str, event: object) -> None:
            raise RuntimeError("observer crashed")

        # 读取快照抛错
        def snapshot(self, *, session_key: str | None = None) -> dict[str, object]:
            raise RuntimeError("snapshot crashed")

    # 区分主对话与后台沉淀调用返回预设中立回复
    def dynamic_reply(self: ScriptedStreamLLM, ctx: Context) -> AssistantMessage:
        if "后台记忆整理器" in ctx.system_prompt:
            usage = TokenUsage(prompt_tokens=90, cached_tokens=30, completion_tokens=20)
            self.last_usage = usage
            return AssistantMessage.from_text(
                json.dumps({"memories": []}, ensure_ascii=False),
                stop_reason="stop",
                usage=usage,
            )
        usage = TokenUsage(prompt_tokens=40, cached_tokens=0, completion_tokens=5)
        self.last_usage = usage
        return AssistantMessage.from_text("收到啦！", stop_reason="stop", usage=usage)

    rec, broken = RecordingObserver(), BrokenObserver()
    assert isinstance(rec, ObserverProtocol) and isinstance(broken, ObserverProtocol)
    policy = ConsolidationPolicy(max_unconsolidated_messages=2, max_unconsolidated_chars=10000, keep_recent_messages=0, min_batch_messages=2)
    app = await AssistantApp.create(
        data_root=tmp_path / "data",
        llm=ScriptedStreamLLM(dynamic_reply),
        consolidation_policy=policy,
        observers=[broken, rec],
    )
    try:
        frames = [frame async for frame in app.stream_chat("你好", chat_id="c1")]
        assert [(f["type"], f.get("text") or f.get("reply")) for f in frames] == [("text_delta", "收到啦！"), ("done", "收到啦！")]
        await app.wait_for_consolidation(timeout=5.0)
        bg = [(sk, ev) for sk, ev in rec.events if isinstance(ev, TaskEvent)]
        assert len(bg) == 1 and bg[0][0] == "c1" and bg[0][1].kind == "consolidation"
        assert bg[0][1].usage == TokenUsage(prompt_tokens=90, cached_tokens=30, completion_tokens=20)
        st = await app.status()
        assert st["observers"] == ["broken", "recorder"] and st["telemetry"]["recorder"]["count"] == len(rec.events)  # type: ignore[index]
    finally:
        await app.aclose()


# 测试 POST /api/chat/stream 的 400 空消息、503 未配置模型与 200 实时 SSE 端到端链路
async def test_web_chat_sse_stream_endpoint_end_to_end(tmp_path: Path) -> None:
    from personal_assistant.assistant.app import AssistantApp
    from personal_assistant.assistant.channels.web import WebChannel
    from personal_assistant.assistant.runtime import AssistantRuntime

    m_tool = AssistantMessage(
        blocks=(ToolCall(id="w1", name="list_files", arguments='{"root": "data/memory"}'),),
        stop_reason="toolUse",
    )
    m_done = AssistantMessage.from_text("目录正常", stop_reason="stop")
    llm = ScriptedStreamLLM(
        [
            [StreamDone(reason="toolUse", message=m_tool, latency_ms=5.0)],
            [
                TextDelta(content_index=0, text="目录"),
                TextDelta(content_index=0, text="正常"),
                StreamDone(reason="stop", message=m_done, ttft_ms=2.0, latency_ms=6.0),
            ],
        ]
    )
    for idx, (test_llm, body, expected_status) in enumerate(
        [(llm, b'{"message": "   "}', 400), (NoopModelClient(), b'{"message": "hi"}', 503)]
    ):
        err_app = await AssistantApp.create(data_root=tmp_path / f"err_{idx}", llm=test_llm)
        err_rt = AssistantRuntime(err_app, start_scheduler=False, start_watchman=False)
        err_web = WebChannel(err_rt, host="127.0.0.1", port=0)
        err_rt.register_channel(err_web)
        async with err_rt:
            async with httpx.AsyncClient(base_url=err_web.base_url, trust_env=False, timeout=5.0) as client:
                resp = await client.post(
                    "/api/chat/stream",
                    content=body,
                    headers={"Content-Type": "application/json"},
                )
                assert resp.status_code == expected_status

    app = await AssistantApp.create(data_root=tmp_path / "web_data", llm=llm)
    runtime = AssistantRuntime(app, start_scheduler=False, start_watchman=False)
    web = WebChannel(runtime, host="127.0.0.1", port=0)
    runtime.register_channel(web)
    async with runtime:
        async with httpx.AsyncClient(base_url=web.base_url, trust_env=False, timeout=10.0) as client:
            async with client.stream(
                "POST",
                "/api/chat/stream",
                json={"message": "检查目录", "chat_id": "web-1"},
                headers={"Content-Type": "application/json"},
            ) as resp:
                assert resp.status_code == 200
                assert "text/event-stream" in (resp.headers.get("content-type") or "")
                evs = [
                    json.loads(ln.strip()[5:].strip())
                    async for ln in resp.aiter_lines()
                    if ln.strip().startswith("data:")
                ]
            assert [ev["type"] for ev in evs] == ["tool_start", "tool_step", "text_delta", "text_delta", "done"]
            assert evs[0] == {
                "type": "tool_start",
                "tool": "list_files",
                "label": "列出文件",
                "arguments": '{"root": "data/memory"}',
                "call_id": "w1",
            }
            assert evs[1]["tool"] == "list_files" and evs[1]["call_id"] == "w1" and float(evs[1]["duration_ms"]) >= 0.0
            assert [ev["text"] for ev in evs[2:4]] == ["目录", "正常"]
            assert evs[4]["reply"] == "目录正常" and evs[4]["thinking"] == ""


# 测试 OpenAICompletionsProvider 子类声明式 _thinking_delta_fields 扩展、无参 tool_calls 补 "{}" 与单线程多协程 ContextVar last_usage 隔离
async def test_openai_completions_provider_subclass_extension_and_context_isolation() -> None:
    # 声明式扩展子类：收集自定义思考 delta 字段实时吐出 ThinkingStart/Delta/End
    @dataclass
    class _ThinkingDeltaProvider(OpenAICompletionsProvider):
        api: str = "custom-thinking"

        # 声明需翻译为思维链块的 delta 字段
        def _thinking_delta_fields(self) -> tuple[str, ...]:
            return ("extra",)

    sse_lines = [
        'data: {"choices":[{"delta":{"role":"assistant","extra":"首段"}}]}\n',
        'data: {"choices":[{"delta":{"extra":"续段","content":"正文"}}]}\n',
        "data: [DONE]\n",
    ]
    model = ModelProfile(name="ext", api="custom-thinking", base_url="https://api.example.com/v1", model="m-ext", api_key="sk-ext")
    ext_provider = _ThinkingDeltaProvider(post_stream=lambda _u, _p, _h: _aiter_lines(sse_lines))
    events = [ev async for ev in ext_provider.stream(model, Context(messages=(UserMessage("hi"),)))]
    assert [e.text for e in events if isinstance(e, ThinkingDelta)] == ["首段", "续段"]
    assert [e.text for e in events if isinstance(e, TextDelta)] == ["正文"]
    done = next(e for e in events if isinstance(e, StreamDone))
    assert done.ttft_ms is not None and done.ttft_ms >= 0.0
    assert done.message.thinking == "首段续段"
    assert done.message.text == "正文"

    # SSE 流式返回无参 tool_calls 且未推送 arguments 时，必须补齐合法 JSON "{}"
    empty_args_provider = OpenAICompletionsProvider(
        post_stream=lambda _u, _p, _h: _aiter_lines(
            [
                'data: {"choices":[{"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"c_empty","type":"function","function":{"name":"ping","arguments":""}}]}}]}\n',
                "data: [DONE]\n",
            ]
        )
    )
    empty_evs = [ev async for ev in empty_args_provider.stream(model, Context(messages=(UserMessage("ping"),)))]
    empty_done = next(e for e in empty_evs if isinstance(e, StreamDone))
    assert empty_done.message.tool_calls == (ToolCall(id="c_empty", name="ping", arguments="{}"),)

    # 非 400 错误或已吐出首包后的 400 绝不盲目重试，并收敛为 StreamError
    attempts_500 = 0

    # 模拟 500 错误验证不触发 stream_options 降级重试
    async def fail_500(url: str, _p: dict[str, object], _h: dict[str, str]) -> AsyncIterator[str]:
        nonlocal attempts_500
        attempts_500 += 1
        raise ProviderHttpStatusError(status_code=500, reason="server error", url=url)
        yield ""

    err500 = [ev async for ev in OpenAICompletionsProvider(post_stream=fail_500).stream(model, Context(messages=(UserMessage("x"),)))]
    assert attempts_500 == 1
    assert isinstance(err500[-1], StreamError)

    attempts_mid400 = 0

    # 模拟吐出首行后再抛 400，验证不重发整段请求
    async def mid_400(url: str, _p: dict[str, object], _h: dict[str, str]) -> AsyncIterator[str]:
        nonlocal attempts_mid400
        attempts_mid400 += 1
        yield 'data: {"choices":[{"delta":{"content":"ok"}}]}\n'
        raise ProviderHttpStatusError(status_code=400, reason="mid error", url=url)

    err_mid = [ev async for ev in OpenAICompletionsProvider(post_stream=mid_400).stream(model, Context(messages=(UserMessage("x"),)))]
    assert attempts_mid400 == 1
    assert isinstance(err_mid[-1], StreamError)

    # 单线程多协程共享同一 ModelClient 实例时 last_usage 按 ContextVar 严格隔离
    barrier = asyncio.Barrier(2)
    results: dict[str, int] = {}

    # 按请求内容返回不同 token 用量以检验 ContextVar 隔离
    async def concurrent_post_stream(_u: str, payload: dict[str, object], _h: dict[str, str]) -> AsyncIterator[str]:
        tag = str(payload["messages"][0]["content"])  # type: ignore[index]
        tok = 111 if tag == "t1" else 222
        yield f'data: {json.dumps({"choices": [{"delta": {"content": tag}}]})}\n'
        yield f'data: {json.dumps({"choices": [], "usage": {"prompt_tokens": tok, "prompt_cache_hit_tokens": 0, "completion_tokens": 1}})}\n'
        yield "data: [DONE]\n"

    reg = ApiProviderRegistry()
    reg.register(OpenAICompletionsProvider(post_stream=concurrent_post_stream))
    shared_client = ModelClient(
        profile=ModelProfile(name="m", api="openai-completions", base_url="https://x/v1", model="m", api_key="sk"),
        registry=reg,
    )

    # 在各自并发任务调用并栅栏同步后读取本任务 last_usage
    async def worker(tag: str) -> None:
        await shared_client.complete(Context(messages=(UserMessage(tag),)))
        await barrier.wait()
        assert shared_client.last_usage is not None
        results[tag] = shared_client.last_usage.prompt_tokens

    await asyncio.gather(worker("t1"), worker("t2"))
    assert results == {"t1": 111, "t2": 222}


# 测试终端 CLITurnRenderer 四态切换（idle / thinking / tool_update / text）、EventBus 事件与无流式文本兜底打印
def test_cli_stream_printer_three_state_thinking_tool_start_and_fallback(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from personal_assistant.agent import ToolStart, ToolStep
    from personal_assistant.assistant.channels.cli import CLITurnRenderer
    from personal_assistant.assistant.events import (
        StreamDelta as BusStreamDelta,
        ThinkingDelta as BusThinkingDelta,
        ToolStart as BusToolStart,
        ToolStep as BusToolStep,
        ToolUpdate as BusToolUpdate,
    )

    # 1. 完整推导 -> 工具开始 -> 实时输出 -> 工具完成 -> 再推导 -> 正文流式 -> finish（覆盖 EventBus 强类型事件）
    r1 = CLITurnRenderer()
    r1.on_event(BusThinkingDelta(chat_id="cli", text=""))
    r1.on_event(BusThinkingDelta(chat_id="cli", text="先分析"))
    r1.on_event(BusThinkingDelta(chat_id="cli", text="条件"))
    r1.on_event(BusToolStart(chat_id="cli", call_id="c1", tool="calc", label="calc", arguments='{"a":1}'))
    r1.on_event(BusToolUpdate(chat_id="cli", call_id="c1", tool="calc", chunk="step-1"))
    r1.on_event(
        BusToolStep(
            chat_id="cli",
            call_id="c1",
            tool="calc",
            label="calc",
            arguments='{"a":1}',
            observation="2",
            duration_ms=3.5,
            is_error=False,
        )
    )
    r1.on_event(BusThinkingDelta(chat_id="cli", text="核对结果"))
    r1.on_event(BusStreamDelta(chat_id="cli", text=""))
    r1.on_event(BusStreamDelta(chat_id="cli", text="答案"))
    r1.on_event(BusStreamDelta(chat_id="cli", text="是 2"))
    r1.finish("答案是 2")
    out1 = capsys.readouterr().out
    assert out1 == (
        "  [推导] 先分析条件\n"
        '  [调用] calc({"a":1}) ...\n'
        "  [输出] step-1\n"
        '  [Act] calc({"a":1}) (3.5ms)\n'
        "  [Observe] 2\n"
        "  [推导] 核对结果\n"
        "助手> 答案是 2\n"
    )

    # 2. 仅输出思维链后直接进入 finish（未流式产出 TextDelta）时需先换行再输出兜底答复
    r2 = CLITurnRenderer()
    r2.on_event(ThinkingDelta(content_index=0, text="仅推导"))
    r2.finish("兜底答复")
    assert capsys.readouterr().out == "  [推导] 仅推导\n助手> 兜底答复\n"

    # 3. 无任何流式正文事件时 finish 直接打印完整回复
    r3 = CLITurnRenderer()
    r3.finish("同步答复")
    assert capsys.readouterr().out == "助手> 同步答复\n"

    # 4. 正文与思维链交替时（text -> thinking -> text）自动补齐换行与前缀
    r4 = CLITurnRenderer()
    r4.on_event(TextDelta(content_index=0, text="前"))
    r4.on_event(ThinkingDelta(content_index=1, text="想"))
    r4.on_event(TextDelta(content_index=2, text="后"))
    r4.finish("前后")
    assert capsys.readouterr().out == "助手> 前\n  [推导] 想\n助手> 后\n"

    # 5. 过渡正文后调工具再直接走 finish(reply) 时（第二步无 TextDelta），绝不能吞掉最终答复
    r5 = CLITurnRenderer()
    r5.on_event(TextDelta(content_index=0, text="我先查一下"))
    r5.on_event(ToolStart(tool="calc", arguments="{}", call_id="c5"))
    r5.on_event(ToolStep(tool="calc", arguments="{}", observation="2", duration_ms=1.0, call_id="c5"))
    r5.finish("最终答复")
    assert capsys.readouterr().out == (
        "助手> 我先查一下\n"
        "  [调用] calc({}) ...\n"
        "  [Act] calc({}) (1.0ms)\n"
        "  [Observe] 2\n"
        "助手> 最终答复\n"
    )


# 测试 AssistantApp.tools 常驻注册表通过执行期 context 注入逻辑日期 today，按签名自动绑定插件且不影响未声明插件
async def test_assistant_app_tools_injects_logical_today_into_plugins(tmp_path: Path) -> None:
    from datetime import date
    from personal_assistant.assistant.app import AssistantApp

    plugins_dir = tmp_path / "plugins"
    plugins_dir.mkdir()
    (plugins_dir / "clock_probe.py").write_text(
        """
from datetime import date
from personal_assistant.agent.plugins import Plugin
from personal_assistant.agent.tools import tool


# 声明 today 逻辑时钟参数的测试工具
@tool(description="返回主题与注入逻辑日期", parameters={"topic": "主题"})
def peek_logical_today(topic: str, *, today: date | None = None) -> str:
    return f"{topic}@{today.isoformat() if today is not None else 'none'}"


# 未声明 today 参数的常规工具（绝不应因注入而报错）
@tool(description="原样回显文本", parameters={"text": "文本"})
def plain_echo(text: str) -> str:
    return text


# 显式注册两个时钟探测工具的测试插件
class ClockProbePlugin(Plugin):
    plugin_id = "clock_probe"

    # 向主板插槽注册探测工具
    def initialize(self) -> None:
        self.context.register_tool(peek_logical_today)
        self.context.register_tool(plain_echo)
""",
        encoding="utf-8",
    )
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    tools_json = cfg_dir / "tools.json"
    tools_json.write_text(
        json.dumps(
            {
                "enabled_tools": ["peek_logical_today", "plain_echo"],
                "plugins": ["plugins"],
                "files": {"read_roots": ["data/memory"], "write_root": "data/workspace"},
                "commands": [],
            }
        ),
        encoding="utf-8",
    )

    current_day = date(2026, 5, 1)
    app = await AssistantApp.create(
        data_root=tmp_path / "data",
        config_path=tools_json,
        project_root=tmp_path,
        llm=NoopModelClient(),
        today_fn=lambda: current_day,
    )
    try:
        reg = app.tools
        assert not hasattr(app, "build_tools")
        r1 = await reg.execute("peek_logical_today", '{"topic": "math"}', context={"today": app._today()})
        assert not r1.is_error and r1.content == "math@2026-05-01"
        r2 = await reg.execute("plain_echo", '{"text": "ok"}', context={"today": app._today()})
        assert not r2.is_error and r2.content == "ok"

        current_day = date(2026, 5, 2)
        r3 = await reg.execute("peek_logical_today", '{"topic": "math"}', context={"today": app._today()})
        assert not r3.is_error and r3.content == "math@2026-05-02"
    finally:
        await app.aclose()

    # 验证真实插件 get_current_time 在注入 today_fn 时自动对齐逻辑日期且保持对模型零参数
    repo_root = Path(__file__).resolve().parent.parent
    real_app = await AssistantApp.create(
        data_root=tmp_path / "real_data",
        config_path=repo_root / "config" / "tools.json",
        project_root=repo_root,
        llm=NoopModelClient(),
        today_fn=lambda: date(2026, 11, 16),
    )
    try:
        real_reg = real_app.tools
        time_res = await real_reg.execute("get_current_time", "{}", context={"today": real_app._today()})
        assert not time_res.is_error
        assert time_res.content.startswith("2026-11-16 ") and "(Asia/Shanghai)" in time_res.content
        time_schema = next(s for s in real_reg.schemas() if s.name == "get_current_time")
        assert time_schema.parameters == {}
    finally:
        await real_app.aclose()

    from plugins.tools.custom_tools import get_current_time

    assert get_current_time(today="2026-11-16").startswith("2026-11-16 ")
    assert "(Asia/Shanghai)" in get_current_time(today="not-a-date")


# 测试 SSE 单帧多元素无 index 位置兜底、缺省 id 补齐与 StreamDone.reason 规范归位
async def test_sse_tool_calls_without_index_and_done_reason_preservation() -> None:
    sse_multi_in_one_frame = [
        'data: {"choices":[{"delta":{"role":"assistant","tool_calls":['
        '{"function":{"name":"read_markdown","arguments":"{\\"path\\":\\"a.md\\"}"}},'
        '{"function":{"name":"list_files","arguments":"{}"}}'
        ']}}]}\n',
        'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n',
        "data: [DONE]\n",
    ]
    provider = OpenAICompletionsProvider(post_stream=lambda _u, _p, _h: _aiter_lines(sse_multi_in_one_frame))
    model = ModelProfile(name="m", api="openai-completions", base_url="https://api.example.com/v1", model="m-multi", api_key="sk")
    events = [ev async for ev in provider.stream(model, Context(messages=(UserMessage("go"),)))]
    done_multi = next(ev for ev in events if isinstance(ev, StreamDone))
    assert done_multi.reason == "toolUse"
    assert done_multi.message.stop_reason == "toolUse"
    assert done_multi.message.tool_calls == (
        ToolCall(id="call_0", name="read_markdown", arguments='{"path":"a.md"}'),
        ToolCall(id="call_1", name="list_files", arguments="{}"),
    )


# 测试 ProviderHttpStatusError 错误体截断透出与令牌脱敏、stream_options 400 精准降级以及 429 Retry-After 退避
async def test_http_error_body_redaction_stream_options_400_precision_and_429_retry_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from personal_assistant.ai.providers import http as http_mod
    from personal_assistant.ai.providers import openai_completions as oa_mod

    # 1. context_length_exceeded 返回 400 时绝不去掉 stream_options 重试，且收敛为脱敏后的 StreamError
    stream_calls: list[dict[str, object]] = []
    secret_body = (
        b'{"error":{"code":"context_length_exceeded","message":"maximum context length is 8192 tokens, '
        b'auth=Bearer tok_abc123 key=sk-secret987654"}}'
    )

    # 模拟上游返回 context_length_exceeded 400 错误
    def fail_ctx_handler(request: httpx.Request) -> httpx.Response:
        stream_calls.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(400, content=secret_body)

    model = ModelProfile(name="m", api="openai-completions", base_url="https://api.example.com/v1", model="m-err", api_key="sk-live")
    async with AsyncProviderHttpClient(transport=httpx.MockTransport(fail_ctx_handler)) as ctx_http:
        provider = OpenAICompletionsProvider(http_client=ctx_http)
        evs = [ev async for ev in provider.stream(model, Context(messages=(UserMessage("x"),)))]
    assert len(stream_calls) == 1
    assert isinstance(evs[-1], StreamError)
    err_text = evs[-1].error_message
    assert "context_length_exceeded" in err_text
    assert "tok_abc123" not in err_text
    assert "sk-secret987654" not in err_text
    assert "Bearer ***" in err_text
    assert "sk-***" in err_text

    # 2. 非超长且无参数不兼容特征的 400 同样不重发
    unrelated_calls = 0

    # 模拟无关参数的非空 400 错误
    def fail_unrelated(request: httpx.Request) -> httpx.Response:
        del request
        nonlocal unrelated_calls
        unrelated_calls += 1
        return httpx.Response(400, content=b'{"error":{"message":"invalid image_url payload"}}')

    async with AsyncProviderHttpClient(transport=httpx.MockTransport(fail_unrelated)) as unrel_http:
        evs2 = [ev async for ev in OpenAICompletionsProvider(http_client=unrel_http).stream(model, Context(messages=(UserMessage("x"),)))]
    assert unrelated_calls == 1
    assert isinstance(evs2[-1], StreamError) and "invalid image_url payload" in evs2[-1].error_message

    # 3. 含 unknown parameter: stream_options 的 400 精准降级重试一次
    incompat_payloads: list[dict[str, object]] = []

    # 模拟 stream_options 不兼容返回 400 后去掉参数重试成功
    async def compat_fallback_stream(_u: str, payload: dict[str, object], _h: dict[str, str]) -> AsyncIterator[str]:
        incompat_payloads.append(dict(payload))
        if "stream_options" in payload:
            raise ProviderHttpStatusError(
                status_code=400,
                reason="Bad Request",
                url=_u,
                body_preview='{"error":{"message":"Unknown parameter: stream_options"}}',
            )
        yield 'data: {"choices":[{"delta":{"content":"fallback ok"}}]}\n'
        yield "data: [DONE]\n"

    fb_provider = OpenAICompletionsProvider(post_stream=compat_fallback_stream)
    fb_events = [ev async for ev in fb_provider.stream(model, Context(messages=(UserMessage("x"),)))]
    assert len(incompat_payloads) == 2
    assert "stream_options" in incompat_payloads[0] and "stream_options" not in incompat_payloads[1]
    assert next(ev for ev in fb_events if isinstance(ev, StreamDone)).message.text == "fallback ok"

    # 4. 验证 1024 字节截断上限与 429 Retry-After 夹紧 [0.1, 10.0] 秒
    oversized_body = b"A" * 2048
    sync_calls = 0

    # 模拟收到超大错误体
    def fail_oversized(request: httpx.Request) -> httpx.Response:
        del request
        nonlocal sync_calls
        sync_calls += 1
        return httpx.Response(400, content=oversized_body)

    async with AsyncProviderHttpClient(transport=httpx.MockTransport(fail_oversized)) as ov_http:
        with pytest.raises(ProviderHttpStatusError) as oversized_exc:
            await ov_http.post_json("https://api.example.com/v1", {"a": 1}, {})
    assert sync_calls == 1
    assert len(str(oversized_exc.value).encode("utf-8")) < 1200

    sleeps: list[float] = []

    # 零等待记录异步退避时长
    async def _fake_sleep(sec: float) -> None:
        sleeps.append(sec)

    monkeypatch.setattr(http_mod.asyncio, "sleep", _fake_sleep)
    attempt_429 = 0

    # 模拟连续两次 429 分别带 3.5 与超大 60 Retry-After，第三次返回成功 JSON
    def retry_429_handler(request: httpx.Request) -> httpx.Response:
        del request
        nonlocal attempt_429
        attempt_429 += 1
        if attempt_429 == 1:
            return httpx.Response(429, headers={"Retry-After": "3.5"}, content=b"rate")
        if attempt_429 == 2:
            return httpx.Response(429, headers={"Retry-After": "60"}, content=b"rate")
        return httpx.Response(200, json={"ok": "recovered"})

    async with AsyncProviderHttpClient(transport=httpx.MockTransport(retry_429_handler)) as retry_http:
        assert await retry_http.post_json("https://api.example.com/v1", {"a": 1}, {}) == {"ok": "recovered"}
    assert sleeps == [3.5, 10.0]

    # 5. 验证 stream_options 报错含 "usage tokens" 仍触发降级而上下文超长绝不误判
    assert oa_mod._is_stream_options_incompat('{"error":"stream_options.include_usage is not supported for usage tokens"}') is True
    assert oa_mod._is_stream_options_incompat("maximum context length exceeded (too many tokens)") is False


# 验证全异步 cli.main(["chat"]) 经 EventBus CLIChannel 退出必调 aclose()，且遇模型报错与快捷命令均优雅处理不崩退
def test_cli_main_closes_app_and_handles_repl_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from personal_assistant.assistant import cli as cli_mod
    from personal_assistant.assistant.app import AssistantApp

    closed_cli: list[bool] = []

    flaky_contexts: list[Context] = []

    # 首次调用抛错、后续调用正常返回文本并记录输入 Context 的纯异步测试模型
    class _FlakyCliLLM:
        last_usage = None

        # 初始化调用计数
        def __init__(self) -> None:
            self.calls = 0

        # 首次模拟网络超时异常，后续流式产出正常回复
        async def stream(
            self,
            context: Context,
            options: StreamOptions | None = None,
        ) -> AsyncIterator[AssistantMessageEvent]:
            del options
            flaky_contexts.append(context)
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("network timeout simulated")
            msg = AssistantMessage.from_text("恢复正常答复", stop_reason="stop")
            yield TextDelta(content_index=0, text="恢复正常答复", partial=msg)
            yield StreamDone(reason="stop", message=msg)

        # 兼容异步资源释放协议
        async def aclose(self) -> None:
            return None

    # 构造注入故障模型并追踪 aclose() 调用的真实异步 AssistantApp
    async def _fake_build_app(**_kw: object) -> AssistantApp:
        app = await AssistantApp.create(
            data_root=tmp_path / "cli_main_data",
            project_root=tmp_path,
            llm=_FlakyCliLLM(),
            auto_consolidate=False,
            auto_compact=False,
        )
        orig_aclose = app.aclose

        # 追踪关闭动作并透传原始异步释放
        async def _tracked_aclose() -> None:
            closed_cli.append(True)
            await orig_aclose()

        monkeypatch.setattr(app, "aclose", _tracked_aclose)
        return app

    inputs = iter(["/status", "/refresh", "你好", "再来一次", "/new", "开启全新话题", "exit"])
    monkeypatch.setattr(cli_mod, "build_app", _fake_build_app)
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))
    cli_mod.main(["chat"])
    captured = capsys.readouterr().out
    assert closed_cli == [True]
    assert '"status": "ok"' in captured
    assert "已清空当前会话冻结的系统提示词" in captured
    assert "已开启全新空白对话（历史聊天记录已保留，不会再带入当前上下文）。" in captured
    assert "本轮请求出错：network timeout simulated" in captured
    assert "助手> 恢复正常答复" in captured
    assert len(flaky_contexts) == 3
    assert len(flaky_contexts[-1].messages) == 1
    assert "开启全新话题" in str(getattr(flaky_contexts[-1].messages[0], "content", ""))
    assert "再来一次" not in str(getattr(flaky_contexts[-1].messages[0], "content", ""))


# 验证 CLIChannel 协议归属、主动提醒投递与未授权会话故障关闭拒收、NoopModelClient 提示及停机回收
async def test_cli_channel_protocol_proactive_delivery_and_noop_handling(tmp_path: Path) -> None:
    import io

    from personal_assistant.assistant.app import AssistantApp
    from personal_assistant.assistant.channels import ChannelAdapter
    from personal_assistant.assistant.channels.cli import CLIChannel
    from personal_assistant.assistant.events import OutboundMessage, TurnError
    from personal_assistant.assistant.runtime import AssistantRuntime

    app = await AssistantApp.create(
        data_root=tmp_path / "cli_ch_data",
        project_root=tmp_path,
        auto_consolidate=False,
        auto_compact=False,
    )
    out = io.StringIO()
    ch = CLIChannel(app=app, chat_id="cli", output_stream=out)
    assert isinstance(ch, ChannelAdapter)
    assert ch.owns("cli") is True and ch.owns("default") is True
    assert ch.owns("telegram:777") is False
    assert ch.capabilities.supports_streaming is True
    assert ch.mirrors_proactive_to_peers is True
    assert ch.receives_proactive_mirror is False

    runtime = AssistantRuntime(app, start_scheduler=False, start_watchman=False)
    runtime.register_channel(ch)
    try:
        await runtime.start(install_signals=False)
        assert ch.is_ready() is True
        assert ch.status_snapshot() == {"state": "running", "chat_id": "cli"}

        # 未配置大模型时给出友好引导，不触发未捕获异常
        noop_res = await ch.send_user_message("你好")
        assert isinstance(noop_res, TurnError) and noop_res.error_kind == "not_configured"
        assert "未配置真实大模型" in out.getvalue()

        # 普通 chat 出站消息不重复打印，主动提醒按 [主动提醒] 格式输出，未授权会话抛 ValueError
        before_chat = out.getvalue()
        await ch.deliver(OutboundMessage(chat_id="cli", text="已在流中打印", source="chat"))
        assert out.getvalue() == before_chat

        await ch.deliver(OutboundMessage(chat_id="cli", text="记得喝水", source="proactive"))
        assert "[主动提醒] 记得喝水" in out.getvalue()

        with pytest.raises(ValueError, match="未授权会话"):
            await ch.deliver(OutboundMessage(chat_id="telegram:777", text="越权"))

        # 验证 MappingProxyType 类型的 cache 字段同样能正确渲染 [Cache] 摘要
        from types import MappingProxyType

        from personal_assistant.assistant.events import TurnFinished

        ch._active_correlation_id = "corr-mp"
        ch._on_turn_finished(
            TurnFinished(
                chat_id="cli",
                reply="缓存测试",
                correlation_id="corr-mp",
                cache=MappingProxyType(
                    {
                        "llm_calls": 1,
                        "prompt_tokens": 100,
                        "cached_tokens": 80,
                        "server_cache_hit_rate": 0.8,
                        "prefix_stability_rate": 1.0,
                    }
                ),
            )
        )
        ch._active_correlation_id = ""
        assert "[Cache]" in out.getvalue()
    finally:
        await runtime.aclose()
    assert ch.is_ready() is False
