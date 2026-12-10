"""Issue #199 回归测试：覆盖 Gemini thoughtSignature/id 透传、Anthropic redacted_thinking 多轮保真与跨协议安全降级。"""
from __future__ import annotations

import json
from collections.abc import AsyncIterator

from personal_assistant.agent import ToolRegistry, TurnEnd, iter_react, tool
from personal_assistant.ai import (
    AnthropicMessagesProvider,
    ApiProviderRegistry,
    AssistantMessage,
    Context,
    GoogleGenAIProvider,
    ModelClient,
    ModelProfile,
    OpenAICompletionsProvider,
    OpenAIReasoningProvider,
    StreamDone,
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
    ToolCall,
    ToolCallDelta,
    ToolCallEnd,
    ToolCallStart,
    ToolResultMessage,
    ToolSchema,
    UserMessage,
)
from personal_assistant.assistant.app import AssistantApp


# 将预设 SSE 文本行包装为异步行迭代器，供翻译器流式测试复用
async def _aiter_lines(lines: list[str]) -> AsyncIterator[str]:
    for line in lines:
        yield line


# 构造供测试使用的最小 Gemini 模型档案
def _gemini_profile() -> ModelProfile:
    return ModelProfile(
        name="gemini3",
        api="google-generative-ai",
        base_url="https://generativelanguage.googleapis.com",
        model="gemini-3-pro-preview",
        api_key="AIzaSyRoundtripTestKey123456",
        reasoning="medium",
    )


# 构造供测试使用的最小 Anthropic 模型档案
def _anthropic_profile() -> ModelProfile:
    return ModelProfile(
        name="claude4",
        api="anthropic-messages",
        base_url="https://api.anthropic.com",
        model="claude-sonnet-4-5",
        api_key="sk-ant-roundtrip-test",
        reasoning="low",
        cache_retention="short",
    )


# 验证 Gemini 流式解析保留 functionCall 上的 thoughtSignature 与 id，并在下一轮请求中完整回传
async def test_gemini_function_call_thought_signature_and_id_roundtrip() -> None:
    captured_payloads: list[dict[str, object]] = []
    streams: list[list[str]] = [
        [
            'data: {"candidates":[{"content":{"role":"model","parts":['
            '{"functionCall":{"id":"call_gem_1","name":"get_weather","args":{"city":"北京"}},"thoughtSignature":"sig_fc_primary"},'
            '{"functionCall":{"id":"call_gem_2","name":"get_weather","args":{"city":"上海"}}}'
            ']},"finishReason":"STOP"}]}\n\n',
        ],
        [
            'data: {"candidates":[{"content":{"role":"model","parts":[{"text":"北京晴、上海多云"}]},"finishReason":"STOP"}]}\n\n',
        ],
    ]

    # 记录每轮发往 Gemini 的 JSON 载荷并按序返回预设 SSE 分片
    def _fake_stream(url: str, payload: dict[str, object], headers: dict[str, str]) -> AsyncIterator[str]:
        del url, headers
        captured_payloads.append(payload)
        return _aiter_lines(streams.pop(0))

    provider = GoogleGenAIProvider(post_stream=_fake_stream)
    model = _gemini_profile()
    schema = ToolSchema(name="get_weather", description="查询天气", parameters={"city": "城市"})

    ctx1 = Context(messages=(UserMessage("查北京和上海天气"),), tools=(schema,))
    events1 = [ev async for ev in provider.stream(model, ctx1, StreamOptions(reasoning="medium"))]
    done1 = events1[-1]
    assert isinstance(done1, StreamDone)
    assert done1.reason == "toolUse"
    assert done1.message.tool_calls == (
        ToolCall(
            id="call_gem_1",
            name="get_weather",
            arguments='{"city": "北京"}',
            thought_signature="sig_fc_primary",
        ),
        ToolCall(
            id="call_gem_2",
            name="get_weather",
            arguments='{"city": "上海"}',
            thought_signature="",
        ),
    )

    # 下一轮携带首轮助手消息与两条工具结果，验证 thoughtSignature 与 id 精确回传且不串扰第二条并发调用
    ctx2 = Context(
        messages=(
            UserMessage("查北京和上海天气"),
            done1.message,
            ToolResultMessage(tool_call_id="call_gem_1", tool_name="get_weather", content="晴 25C"),
            ToolResultMessage(tool_call_id="call_gem_2", tool_name="get_weather", content="多云 22C"),
        ),
        tools=(schema,),
    )
    events2 = [ev async for ev in provider.stream(model, ctx2, StreamOptions(reasoning="medium"))]
    assert isinstance(events2[-1], StreamDone)

    sent_contents = captured_payloads[1]["contents"]
    assert isinstance(sent_contents, list)
    assert sent_contents[1] == {
        "role": "model",
        "parts": [
            {
                "functionCall": {"id": "call_gem_1", "name": "get_weather", "args": {"city": "北京"}},
                "thoughtSignature": "sig_fc_primary",
            },
            {
                "functionCall": {"id": "call_gem_2", "name": "get_weather", "args": {"city": "上海"}},
            },
        ],
    }
    assert sent_contents[2] == {
        "role": "user",
        "parts": [
            {"functionResponse": {"id": "call_gem_1", "name": "get_weather", "response": {"result": "晴 25C"}}},
            {"functionResponse": {"id": "call_gem_2", "name": "get_weather", "response": {"result": "多云 22C"}}},
        ],
    }


# 验证 Gemini 仅含签名的 ThinkingBlock（含 thought=true 与无 thought 末尾签名分片）不被序列化丢弃，且空 id 不输出空字段
async def test_gemini_signature_only_thinking_block_and_empty_id_omission() -> None:
    captured_payloads: list[dict[str, object]] = []
    streams: list[list[str]] = [
        [
            'data: {"candidates":[{"content":{"role":"model","parts":['
            '{"thought":true,"thoughtSignature":"sig_only_thought"},'
            '{"functionCall":{"name":"ping","args":{}},"thoughtSignature":"sig_fc_no_id"}'
            ']},"finishReason":"STOP"}]}\n\n',
        ],
        [
            'data: {"candidates":[{"content":{"role":"model","parts":['
            '{"text":"pong"},'
            '{"text":"","thoughtSignature":"sig_trailing_bare"}'
            ']},"finishReason":"STOP"}]}\n\n',
        ],
        [
            'data: {"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}]}\n\n',
        ],
    ]

    # 捕获各轮 Gemini 请求载荷并返回预设流
    def _fake_stream(url: str, payload: dict[str, object], headers: dict[str, str]) -> AsyncIterator[str]:
        del url, headers
        captured_payloads.append(payload)
        return _aiter_lines(streams.pop(0))

    provider = GoogleGenAIProvider(post_stream=_fake_stream)
    model = _gemini_profile()

    # 第 1 轮：仅含 thoughtSignature 的 thought 分片不应发出 ThinkingDelta，但必须保真为 ThinkingBlock
    evs1 = [ev async for ev in provider.stream(model, Context(messages=(UserMessage("ping"),)))]
    assert not any(isinstance(ev, ThinkingDelta) for ev in evs1)
    assert [type(ev) for ev in evs1] == [
        StreamStart,
        ThinkingStart,
        ThinkingEnd,
        ToolCallStart,
        ToolCallDelta,
        ToolCallEnd,
        StreamDone,
    ]
    done1 = evs1[-1]
    assert isinstance(done1, StreamDone)
    assert done1.message.blocks == (
        ThinkingBlock(text="", signature="sig_only_thought"),
        ToolCall(id="gemini_call_1", name="ping", arguments="{}", thought_signature="sig_fc_no_id"),
    )
    assert done1.message.thinking == ""

    # 第 2 轮：回传仅签名 ThinkingBlock + functionCall，同时验证流尾无 thought 标记的空文本签名分片保真
    ctx2 = Context(
        messages=(
            UserMessage("ping"),
            done1.message,
            ToolResultMessage(tool_call_id="gemini_call_1", tool_name="ping", content="ok"),
        )
    )
    evs2 = [ev async for ev in provider.stream(model, ctx2)]
    done2 = evs2[-1]
    assert isinstance(done2, StreamDone)
    assert done2.message.blocks == (
        TextBlock(text="pong"),
        ThinkingBlock(text="", signature="sig_trailing_bare"),
    )
    sent_contents2 = captured_payloads[1]["contents"]
    assert isinstance(sent_contents2, list)
    assert sent_contents2[1] == {
        "role": "model",
        "parts": [
            {"thought": True, "text": "", "thoughtSignature": "sig_only_thought"},
            {
                "functionCall": {"id": "gemini_call_1", "name": "ping", "args": {}},
                "thoughtSignature": "sig_fc_no_id",
            },
        ],
    }

    # 第 3 轮：验证空 id 的 ToolCall / ToolResultMessage 不输出 "id": ""，且末尾仅签名 ThinkingBlock 保真回传
    ctx3 = Context(
        messages=(
            UserMessage("test empty id"),
            AssistantMessage(
                blocks=(
                    ThinkingBlock(text="", signature="sig_trailing_bare"),
                    ToolCall(id="", name="ping", arguments="{}"),
                )
            ),
            ToolResultMessage(tool_call_id="", tool_name="ping", content="done"),
        )
    )
    _ = [ev async for ev in provider.stream(model, ctx3)]
    sent_contents3 = captured_payloads[2]["contents"]
    assert isinstance(sent_contents3, list)
    assert sent_contents3[1] == {
        "role": "model",
        "parts": [
            {"thought": True, "text": "", "thoughtSignature": "sig_trailing_bare"},
            {"functionCall": {"name": "ping", "args": {}}},
        ],
    }
    assert sent_contents3[2] == {
        "role": "user",
        "parts": [
            {"functionResponse": {"name": "ping", "response": {"result": "done"}}},
        ],
    }


# 验证 Gemini 非空 text 分片直接携带 thoughtSignature（含多片文本末片与紧接 functionCall 过渡文本）均完整保真回传
async def test_gemini_nonempty_text_part_with_thought_signature_roundtrip() -> None:
    captured_payloads: list[dict[str, object]] = []
    streams: list[list[str]] = [
        # 场景 A：多片文本仅最后一片非空 text 附带 thoughtSignature
        [
            'data: {"candidates":[{"content":{"role":"model","parts":[{"text":"答案"}]}}]}\n\n',
            'data: {"candidates":[{"content":{"role":"model","parts":['
            '{"text":"是 42。","thoughtSignature":"SIG_ON_NONEMPTY_TEXT"}'
            ']},"finishReason":"STOP"}]}\n\n',
        ],
        # 场景 B：过渡文本分片携带 thoughtSignature 且紧接无签名的 functionCall
        [
            'data: {"candidates":[{"content":{"role":"model","parts":['
            '{"text":"我来查一下","thoughtSignature":"SIG_BEFORE_FC"},'
            '{"functionCall":{"id":"c1","name":"search","args":{"q":"hi"}}}'
            ']},"finishReason":"STOP"}]}\n\n',
        ],
        # 场景 C：回传上述两轮历史后正常收尾
        [
            'data: {"candidates":[{"content":{"role":"model","parts":[{"text":"查完了"}]},"finishReason":"STOP"}]}\n\n',
        ],
    ]

    # 捕获各轮发往 Gemini 的 JSON 请求载荷
    def _fake_stream(url: str, payload: dict[str, object], headers: dict[str, str]) -> AsyncIterator[str]:
        del url, headers
        captured_payloads.append(payload)
        return _aiter_lines(streams.pop(0))

    provider = GoogleGenAIProvider(post_stream=_fake_stream)
    model = _gemini_profile()

    evs_a = [ev async for ev in provider.stream(model, Context(messages=(UserMessage("几？"),)))]
    assert [type(ev) for ev in evs_a] == [
        StreamStart,
        TextStart,
        TextDelta,
        TextDelta,
        TextEnd,
        ThinkingStart,
        ThinkingEnd,
        StreamDone,
    ]
    done_a = evs_a[-1]
    assert isinstance(done_a, StreamDone)
    assert done_a.message.text == "答案是 42。"
    assert done_a.message.thinking == ""
    assert done_a.message.blocks == (
        TextBlock(text="答案是 42。"),
        ThinkingBlock(text="", signature="SIG_ON_NONEMPTY_TEXT"),
    )

    evs_b = [
        ev
        async for ev in provider.stream(
            model,
            Context(messages=(UserMessage("几？"), done_a.message, UserMessage("再查一下"))),
        )
    ]
    assert [type(ev) for ev in evs_b] == [
        StreamStart,
        TextStart,
        TextDelta,
        TextEnd,
        ThinkingStart,
        ThinkingEnd,
        ToolCallStart,
        ToolCallDelta,
        ToolCallEnd,
        StreamDone,
    ]
    done_b = evs_b[-1]
    assert isinstance(done_b, StreamDone)
    assert done_b.message.blocks == (
        TextBlock(text="我来查一下"),
        ThinkingBlock(text="", signature="SIG_BEFORE_FC"),
        ToolCall(id="c1", name="search", arguments='{"q": "hi"}', thought_signature=""),
    )

    # 验证两轮携带非空 text 签名的助手消息在下一轮请求中均完整保真回传
    _ = [
        ev
        async for ev in provider.stream(
            model,
            Context(
                messages=(
                    UserMessage("几？"),
                    done_a.message,
                    UserMessage("再查一下"),
                    done_b.message,
                    ToolResultMessage(tool_call_id="c1", tool_name="search", content="命中"),
                )
            ),
        )
    ]
    sent_contents = captured_payloads[2]["contents"]
    assert isinstance(sent_contents, list)
    assert sent_contents[1] == {
        "role": "model",
        "parts": [
            {"text": "答案是 42。"},
            {"thought": True, "text": "", "thoughtSignature": "SIG_ON_NONEMPTY_TEXT"},
        ],
    }
    assert sent_contents[3] == {
        "role": "model",
        "parts": [
            {"text": "我来查一下"},
            {"thought": True, "text": "", "thoughtSignature": "SIG_BEFORE_FC"},
            {"functionCall": {"id": "c1", "name": "search", "args": {"q": "hi"}}},
        ],
    }


# 验证 Gemini 对畸形非字符串 thoughtSignature / functionCall.id / name 防御性解析且不转成 "123"
async def test_gemini_malformed_thought_signature_and_id_defensive_parsing() -> None:
    # 注入包含整型 thoughtSignature、整型 id 与整型 text 的畸形响应分片
    def _fake_stream(url: str, payload: dict[str, object], headers: dict[str, str]) -> AsyncIterator[str]:
        del url, payload, headers
        return _aiter_lines(
            [
                'data: {"candidates":[{"content":{"role":"model","parts":['
                '{"thought":true,"text":123,"thoughtSignature":456},'
                '{"functionCall":{"id":789,"name":"echo","args":{"x":1}},"thoughtSignature":999}'
                ']},"finishReason":"STOP"}]}\n\n',
            ]
        )

    provider = GoogleGenAIProvider(post_stream=_fake_stream)
    evs = [ev async for ev in provider.stream(_gemini_profile(), Context(messages=(UserMessage("hi"),)))]
    done = evs[-1]
    assert isinstance(done, StreamDone)
    assert done.message.thinking == ""
    assert done.message.tool_calls == (
        ToolCall(id="gemini_call_1", name="echo", arguments='{"x": 1}', thought_signature=""),
    )


# 验证 Anthropic redacted_thinking 流式解析、块顺序保真回传与密文零泄漏到可见 thinking
async def test_anthropic_redacted_thinking_stream_roundtrip_and_no_leak() -> None:
    captured_payloads: list[dict[str, object]] = []
    encrypted_blob = "EmwKAhgB_OPAQUE_REDACTED_CIPHERTEXT_9f8a7b=="
    streams: list[list[str]] = [
        [
            "event: message_start\n",
            'data: {"type":"message_start","message":{"id":"msg_r1","usage":{"input_tokens":80,"output_tokens":1}}}\n\n',
            "event: content_block_start\n",
            f'data: {{"type":"content_block_start","index":0,"content_block":{{"type":"redacted_thinking","data":"{encrypted_blob}"}}}}\n\n',
            "event: content_block_stop\n",
            'data: {"type":"content_block_stop","index":0}\n\n',
            "event: content_block_start\n",
            'data: {"type":"content_block_start","index":1,"content_block":{"type":"thinking","thinking":""}}\n\n',
            "event: content_block_delta\n",
            'data: {"type":"content_block_delta","index":1,"delta":{"type":"thinking_delta","thinking":"可见推理步骤"}}\n\n',
            "event: content_block_delta\n",
            'data: {"type":"content_block_delta","index":1,"delta":{"type":"signature_delta","signature":"sig_visible_1"}}\n\n',
            "event: content_block_stop\n",
            'data: {"type":"content_block_stop","index":1}\n\n',
            "event: content_block_start\n",
            'data: {"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_r1","name":"lookup","input":{}}}\n\n',
            "event: content_block_delta\n",
            'data: {"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\\"k\\": \\"v\\"}"}}\n\n',
            "event: content_block_stop\n",
            'data: {"type":"content_block_stop","index":2}\n\n',
            "event: message_delta\n",
            'data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":30}}\n\n',
            "event: message_stop\n",
            'data: {"type":"message_stop"}\n\n',
        ],
        [
            "event: message_start\n",
            'data: {"type":"message_start","message":{"id":"msg_r2","usage":{"input_tokens":120,"output_tokens":1}}}\n\n',
            "event: content_block_start\n",
            'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":"已完成核验"}}\n\n',
            "event: content_block_stop\n",
            'data: {"type":"content_block_stop","index":0}\n\n',
            "event: message_delta\n",
            'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":10}}\n\n',
            "event: message_stop\n",
            'data: {"type":"message_stop"}\n\n',
        ],
    ]

    # 捕获每轮发往 Anthropic 的 JSON 请求体并返回预设 SSE 流
    def _fake_stream(url: str, payload: dict[str, object], headers: dict[str, str]) -> AsyncIterator[str]:
        del url, headers
        captured_payloads.append(payload)
        return _aiter_lines(streams.pop(0))

    provider = AnthropicMessagesProvider(post_stream=_fake_stream)
    model = _anthropic_profile()
    schema = ToolSchema(name="lookup", description="查询条目", parameters={"k": "键"})

    evs1 = [ev async for ev in provider.stream(model, Context(messages=(UserMessage("帮我查一下"),), tools=(schema,)))]
    assert [type(ev) for ev in evs1] == [
        StreamStart,
        ThinkingStart,
        ThinkingEnd,
        ThinkingStart,
        ThinkingDelta,
        ThinkingEnd,
        ToolCallStart,
        ToolCallDelta,
        ToolCallEnd,
        StreamDone,
    ]
    # 密文严禁出现在任何 ThinkingDelta / ThinkingEnd.text / AssistantMessage.thinking 中
    thinking_deltas = [ev for ev in evs1 if isinstance(ev, ThinkingDelta)]
    assert [ev.text for ev in thinking_deltas] == ["可见推理步骤"]
    thinking_ends = [ev for ev in evs1 if isinstance(ev, ThinkingEnd)]
    assert [ev.text for ev in thinking_ends] == ["", "可见推理步骤"]

    done1 = evs1[-1]
    assert isinstance(done1, StreamDone)
    assert done1.reason == "toolUse"
    assert done1.message.thinking == "可见推理步骤"
    assert encrypted_blob not in done1.message.thinking
    assert done1.message.blocks == (
        ThinkingBlock(text="", signature=encrypted_blob, redacted=True),
        ThinkingBlock(text="可见推理步骤", signature="sig_visible_1", redacted=False),
        ToolCall(id="toolu_r1", name="lookup", arguments='{"k": "v"}'),
    )

    # 即使人工构造带 text 的 redacted ThinkingBlock，AssistantMessage.thinking 也必须过滤
    manual_msg = AssistantMessage(
        blocks=(
            ThinkingBlock(text="SHOULD_NOT_APPEAR", signature=encrypted_blob, redacted=True),
            TextBlock(text="正文"),
        )
    )
    assert manual_msg.thinking == ""

    # 第 2 轮回传工具结果，校验 Anthropic messages 按原始块顺序精确回传 redacted_thinking + thinking + tool_use
    ctx2 = Context(
        messages=(
            UserMessage("帮我查一下"),
            done1.message,
            ToolResultMessage(tool_call_id="toolu_r1", tool_name="lookup", content="命中结果"),
        ),
        tools=(schema,),
    )
    evs2 = [ev async for ev in provider.stream(model, ctx2)]
    assert isinstance(evs2[-1], StreamDone)
    wire_msgs = captured_payloads[1]["messages"]
    assert isinstance(wire_msgs, list)
    assert wire_msgs[1] == {
        "role": "assistant",
        "content": [
            {"type": "redacted_thinking", "data": encrypted_blob},
            {"type": "thinking", "thinking": "可见推理步骤", "signature": "sig_visible_1"},
            {"type": "tool_use", "id": "toolu_r1", "name": "lookup", "input": {"k": "v"}},
        ],
    }


# 验证 Anthropic redacted_thinking 异常边界：流截断自动闭合、错位 delta 忽略、空或非字符串 data 不发脏块
async def test_anthropic_redacted_thinking_edge_cases_and_direct_serialization() -> None:
    # 1. 截断流（无 content_block_stop）+ 错位 thinking_delta/signature_delta 指向 redacted_thinking 索引
    trunc_lines = [
        "event: content_block_start\n",
        'data: {"type":"content_block_start","index":0,"content_block":{"type":"redacted_thinking","data":"ENC_TRUNC_1"}}\n\n',
        "event: content_block_delta\n",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"BAD_INJECT"}}\n\n',
        "event: content_block_delta\n",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"BAD_SIG"}}\n\n',
        "event: content_block_start\n",
        'data: {"type":"content_block_start","index":1,"content_block":{"type":"redacted_thinking","data":12345}}\n\n',
        "event: message_delta\n",
        'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}\n\n',
    ]
    provider = AnthropicMessagesProvider(post_stream=lambda *_: _aiter_lines(trunc_lines))
    evs = [ev async for ev in provider.stream(_anthropic_profile(), Context(messages=(UserMessage("hi"),)))]
    assert not any(isinstance(ev, ThinkingDelta) for ev in evs)
    done = evs[-1]
    assert isinstance(done, StreamDone)
    assert done.message.thinking == ""
    assert done.message.blocks == (
        ThinkingBlock(text="", signature="ENC_TRUNC_1", redacted=True),
        ThinkingBlock(text="", signature="", redacted=True),
    )

    # 2. 直接序列化时：非空 redacted_thinking 按序回传，空 data 的 redacted_thinking 被安全过滤
    captured: dict[str, object] = {}

    # 捕获序列化请求体并返回最小结束帧
    def _cap(url: str, payload: dict[str, object], headers: dict[str, str]) -> AsyncIterator[str]:
        del url, headers
        captured["payload"] = payload
        return _aiter_lines(['event: message_stop\ndata: {"type":"message_stop"}\n\n'])

    direct_ctx = Context(
        messages=(
            UserMessage("q"),
            AssistantMessage(
                blocks=(
                    ThinkingBlock(text="", signature="", redacted=True),
                    ThinkingBlock(text="", signature="ENC_DIRECT_OK", redacted=True),
                    TextBlock(text="答复"),
                )
            ),
            UserMessage("follow up"),
        )
    )
    _ = [ev async for ev in AnthropicMessagesProvider(post_stream=_cap).stream(_anthropic_profile(), direct_ctx)]
    payload = captured["payload"]
    assert isinstance(payload, dict)
    msgs = payload["messages"]
    assert isinstance(msgs, list)
    assert msgs[1] == {
        "role": "assistant",
        "content": [
            {"type": "redacted_thinking", "data": "ENC_DIRECT_OK"},
            {"type": "text", "text": "答复"},
        ],
    }


# 验证跨协议安全降级：Anthropic redacted_thinking 与 Gemini thoughtSignature 互不污染其他翻译器
async def test_cross_provider_safety_for_redacted_thinking_and_tool_signatures() -> None:
    encrypted_blob = "ANTHROPIC_OPAQUE_SECRET_BLOB_XYZ=="
    gem_fc_sig = "GEMINI_FC_THOUGHT_SIG_999=="
    mixed_ctx = Context(
        messages=(
            UserMessage("先查再总结"),
            AssistantMessage(
                blocks=(
                    ThinkingBlock(text="", signature=encrypted_blob, redacted=True),
                    ToolCall(
                        id="tc_cross_1",
                        name="search",
                        arguments='{"q":"test"}',
                        thought_signature=gem_fc_sig,
                    ),
                )
            ),
            ToolResultMessage(tool_call_id="tc_cross_1", tool_name="search", content="结果"),
            # 仅含 redacted_thinking 的孤立助手消息也必须被 Gemini 安全跳过而不生成空 parts
            AssistantMessage(
                blocks=(ThinkingBlock(text="", signature="ONLY_REDACTED_NO_TEXT", redacted=True),)
            ),
            UserMessage("继续"),
        )
    )

    # 1. Google Gemini：必须跳过 Anthropic redacted_thinking，不得把密文发给 Gemini；同时保留自身 ToolCall thoughtSignature
    gem_captured: dict[str, object] = {}

    # 捕获 Gemini 载荷并返回最小停止流
    def _cap_gem(url: str, payload: dict[str, object], headers: dict[str, str]) -> AsyncIterator[str]:
        del url, headers
        gem_captured["payload"] = payload
        return _aiter_lines(['data: {"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}]}\n\n'])

    _ = [ev async for ev in GoogleGenAIProvider(post_stream=_cap_gem).stream(_gemini_profile(), mixed_ctx)]
    gem_payload = gem_captured["payload"]
    assert isinstance(gem_payload, dict)
    gem_json = json.dumps(gem_payload, ensure_ascii=False)
    assert encrypted_blob not in gem_json
    assert "ONLY_REDACTED_NO_TEXT" not in gem_json
    gem_contents = gem_payload["contents"]
    assert isinstance(gem_contents, list)
    assert all(entry["parts"] for entry in gem_contents)
    assert gem_contents[1] == {
        "role": "model",
        "parts": [
            {
                "functionCall": {"id": "tc_cross_1", "name": "search", "args": {"q": "test"}},
                "thoughtSignature": gem_fc_sig,
            }
        ],
    }

    # 2. Anthropic：保留 redacted_thinking，忽略 Gemini ToolCall.thought_signature
    anth_captured: dict[str, object] = {}

    # 捕获 Anthropic 载荷并返回最小停止流
    def _cap_anth(url: str, payload: dict[str, object], headers: dict[str, str]) -> AsyncIterator[str]:
        del url, headers
        anth_captured["payload"] = payload
        return _aiter_lines(['event: message_stop\ndata: {"type":"message_stop"}\n\n'])

    _ = [ev async for ev in AnthropicMessagesProvider(post_stream=_cap_anth).stream(_anthropic_profile(), mixed_ctx)]
    anth_json = json.dumps(anth_captured["payload"], ensure_ascii=False)
    assert encrypted_blob in anth_json
    assert gem_fc_sig not in anth_json

    # 3. OpenAI Completions：安全跳过 redacted_thinking 与 thought_signature
    oa_captured: dict[str, object] = {}

    # 捕获 OpenAI Completions 载荷并返回最小停止流
    def _cap_oa(url: str, payload: dict[str, object], headers: dict[str, str]) -> AsyncIterator[str]:
        del url, headers
        oa_captured["payload"] = payload
        return _aiter_lines(['data: {"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}\n', "data: [DONE]\n"])

    oa_profile = ModelProfile(
        name="oa",
        api="openai-completions",
        base_url="https://api.openai.com/v1",
        model="gpt-4o",
        api_key="sk-oa-cross",
    )
    _ = [ev async for ev in OpenAICompletionsProvider(post_stream=_cap_oa).stream(oa_profile, mixed_ctx)]
    oa_json = json.dumps(oa_captured["payload"], ensure_ascii=False)
    assert encrypted_blob not in oa_json
    assert gem_fc_sig not in oa_json

    # 4. OpenAI Reasoning：即使在当前轮工具调用中，也不得将 redacted_thinking 密文填入 reasoning_content
    r1_captured: dict[str, object] = {}

    # 捕获 OpenAI Reasoning 载荷并返回最小停止流
    def _cap_r1(url: str, payload: dict[str, object], headers: dict[str, str]) -> AsyncIterator[str]:
        del url, headers
        r1_captured["payload"] = payload
        return _aiter_lines(['data: {"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}\n', "data: [DONE]\n"])

    r1_profile = ModelProfile(
        name="r1",
        api="openai-reasoning",
        base_url="https://api.deepseek.com/v1",
        model="deepseek-reasoner",
        api_key="sk-r1-cross",
    )
    r1_current_turn_ctx = Context(
        messages=(
            UserMessage("算一下"),
            AssistantMessage(
                blocks=(
                    ThinkingBlock(text="", signature=encrypted_blob, redacted=True),
                    ToolCall(id="tc_r1_1", name="search", arguments='{"q":"x"}', thought_signature=gem_fc_sig),
                )
            ),
            ToolResultMessage(tool_call_id="tc_r1_1", tool_name="search", content="ok"),
        )
    )
    _ = [ev async for ev in OpenAIReasoningProvider(post_stream=_cap_r1).stream(r1_profile, r1_current_turn_ctx)]
    r1_payload = r1_captured["payload"]
    assert isinstance(r1_payload, dict)
    r1_json = json.dumps(r1_payload, ensure_ascii=False)
    assert encrypted_blob not in r1_json
    assert gem_fc_sig not in r1_json
    r1_msgs = r1_payload["messages"]
    assert isinstance(r1_msgs, list)
    assert r1_msgs[1]["reasoning_content"] == ""


# 验证多轮 ReAct 工具循环端到端保真：Gemini thoughtSignature/id 与 Anthropic redacted_thinking 零泄漏且 UI 帧安全
async def test_react_multiturn_roundtrip_gemini_and_anthropic_with_ui_frame_safety() -> None:
    registry = ToolRegistry(allowed_names=["double_num"])

    # 将输入整数翻倍的最小工具，用于驱动真实两步 ReAct 往返
    @tool(description="将整数乘以二", parameters={"n": "整数"})
    def double_num(n: str) -> str:
        return str(int(n) * 2)

    registry.register(double_num)

    # --- A. Gemini 多轮 ReAct 往返 ---
    gem_payloads: list[dict[str, object]] = []
    gem_streams = [
        [
            'data: {"candidates":[{"content":{"role":"model","parts":['
            '{"thought":true,"thoughtSignature":"sig_gem_step1_thought"},'
            '{"functionCall":{"id":"gem_fc_42","name":"double_num","args":{"n":"21"}},"thoughtSignature":"sig_gem_step1_fc"}'
            ']},"finishReason":"STOP"}]}\n\n',
        ],
        [
            'data: {"candidates":[{"content":{"role":"model","parts":[{"text":"结果是 42"}]},"finishReason":"STOP"}]}\n\n',
        ],
    ]

    # 捕获 Gemini ReAct 每步请求载荷
    def _gem_stream(url: str, payload: dict[str, object], headers: dict[str, str]) -> AsyncIterator[str]:
        del url, headers
        gem_payloads.append(payload)
        return _aiter_lines(gem_streams.pop(0))

    gem_reg = ApiProviderRegistry()
    gem_reg.register(GoogleGenAIProvider(post_stream=_gem_stream))
    gem_client = ModelClient(profile=_gemini_profile(), registry=gem_reg)
    gem_reply = ""
    async for ev in iter_react(gem_client, Context(messages=(UserMessage("21 乘以 2 是多少"),)), registry):
        if isinstance(ev, TurnEnd):
            gem_reply = ev.reply
    assert gem_reply == "结果是 42"
    gem_step2_contents = gem_payloads[1]["contents"]
    assert isinstance(gem_step2_contents, list)
    assert gem_step2_contents[1]["parts"] == [
        {"thought": True, "text": "", "thoughtSignature": "sig_gem_step1_thought"},
        {
            "functionCall": {"id": "gem_fc_42", "name": "double_num", "args": {"n": "21"}},
            "thoughtSignature": "sig_gem_step1_fc",
        },
    ]
    assert gem_step2_contents[2]["parts"] == [
        {"functionResponse": {"id": "gem_fc_42", "name": "double_num", "response": {"result": "42"}}},
    ]

    # --- B. Anthropic redacted_thinking 多轮 ReAct 往返 + UI 事件帧防密文泄漏 ---
    anth_payloads: list[dict[str, object]] = []
    secret_blob = "ENC_REACT_OPAQUE_DATA_XYZ=="
    anth_streams = [
        [
            "event: message_start\n",
            'data: {"type":"message_start","message":{"usage":{"input_tokens":50,"output_tokens":1}}}\n\n',
            "event: content_block_start\n",
            f'data: {{"type":"content_block_start","index":0,"content_block":{{"type":"redacted_thinking","data":"{secret_blob}"}}}}\n\n',
            "event: content_block_stop\n",
            'data: {"type":"content_block_stop","index":0}\n\n',
            "event: content_block_start\n",
            'data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_react_1","name":"double_num","input":{}}}\n\n',
            "event: content_block_delta\n",
            'data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\\"n\\": \\"21\\"}"}}\n\n',
            "event: content_block_stop\n",
            'data: {"type":"content_block_stop","index":1}\n\n',
            "event: message_delta\n",
            'data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":15}}\n\n',
            "event: message_stop\n",
            'data: {"type":"message_stop"}\n\n',
        ],
        [
            "event: message_start\n",
            'data: {"type":"message_start","message":{"usage":{"input_tokens":90,"output_tokens":1}}}\n\n',
            "event: content_block_start\n",
            'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":"答案是 42"}}\n\n',
            "event: content_block_stop\n",
            'data: {"type":"content_block_stop","index":0}\n\n',
            "event: message_delta\n",
            'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":8}}\n\n',
            "event: message_stop\n",
            'data: {"type":"message_stop"}\n\n',
        ],
    ]

    # 捕获 Anthropic ReAct 每步请求载荷
    def _anth_stream(url: str, payload: dict[str, object], headers: dict[str, str]) -> AsyncIterator[str]:
        del url, headers
        anth_payloads.append(payload)
        return _aiter_lines(anth_streams.pop(0))

    anth_reg = ApiProviderRegistry()
    anth_reg.register(AnthropicMessagesProvider(post_stream=_anth_stream))
    anth_client = ModelClient(profile=_anthropic_profile(), registry=anth_reg)

    ui_thinking_parts: list[str] = []
    ui_traces: list[dict[str, object]] = []
    ui_frames: list[dict[str, object]] = []
    anth_reply = ""
    async for ev in iter_react(anth_client, Context(messages=(UserMessage("21 乘以 2"),)), registry):
        frame = AssistantApp._stream_event_to_frame(
            ev,
            thinking_parts=ui_thinking_parts,
            traces=ui_traces,
        )
        if frame is not None:
            ui_frames.append(frame)
        if isinstance(ev, TurnEnd):
            anth_reply = ev.reply

    assert anth_reply == "答案是 42"
    assert ui_thinking_parts == []
    assert not any(f.get("type") == "thinking_delta" for f in ui_frames)
    assert secret_blob not in json.dumps(ui_frames, ensure_ascii=False)
    anth_step2_msgs = anth_payloads[1]["messages"]
    assert isinstance(anth_step2_msgs, list)
    assert anth_step2_msgs[1]["content"] == [
        {"type": "redacted_thinking", "data": secret_blob},
        {"type": "tool_use", "id": "toolu_react_1", "name": "double_num", "input": {"n": "21"}},
    ]
