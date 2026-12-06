"""Layer 1 多模态图片协议块、四厂商原生线格式翻译、缓存指纹脱敏与错误清洗单元测试（TDD）。"""
from __future__ import annotations

import base64
import hashlib
import io
import json
from collections.abc import Iterator
from urllib.error import HTTPError

import pytest

from personal_assistant.ai import (
    ALLOWED_IMAGE_MEDIA_TYPES,
    AnthropicMessagesProvider,
    ApiProviderRegistry,
    AssistantMessage,
    CacheMonitor,
    Context,
    GoogleGenAIProvider,
    ImageBlock,
    ModelClient,
    ModelProfile,
    OpenAICompletionsProvider,
    OpenAIReasoningProvider,
    StreamOptions,
    TextBlock,
    ThinkingBlock,
    ToolCall,
    ToolResultMessage,
    UserMessage,
    context_composition,
    from_env,
    serialize_context,
)
from personal_assistant.ai.providers.http import format_http_error, redact_error_tokens

_PNG_RAW = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR-multimodal-png-payload"
_JPEG_RAW = b"\xff\xd8\xff\xe0\x00\x10JFIF-multimodal-jpg-payload"
_WEBP_RAW = b"RIFF\x20\x00\x00\x00WEBP-multimodal-webp-payload"
_GIF_RAW = b"GIF89a\x01\x00\x01\x00-multimodal-gif-payload"


# 测试 ImageBlock 白名单 MIME 校验、Base64 严格校验、派生属性与 repr 绝不泄漏原始 Base64
def test_image_block_validation_properties_and_safe_repr() -> None:
    assert ALLOWED_IMAGE_MEDIA_TYPES == frozenset(
        {"image/png", "image/jpeg", "image/webp", "image/gif"}
    )

    samples = [
        ("image/png", _PNG_RAW, "chart.png"),
        ("IMAGE/JPEG", _JPEG_RAW, "photo.jpg"),
        (" image/webp ", _WEBP_RAW, "clip.webp"),
        ("image/gif", _GIF_RAW, "anim.gif"),
    ]
    for mime, raw, fname in samples:
        block = ImageBlock.from_bytes(raw, mime, filename=fname)
        expected_b64 = base64.b64encode(raw).decode("ascii")
        assert block.media_type == mime.strip().lower()
        assert block.data_b64 == expected_b64
        assert block.filename == fname
        assert block.decoded_size_bytes == len(raw)
        assert block.sha256 == hashlib.sha256(raw).hexdigest()
        assert block.data_uri == f"data:{block.media_type};base64,{expected_b64}"
        rendered = repr(block)
        assert expected_b64 not in rendered
        assert block.sha256[:12] in rendered
        assert f"size_bytes={len(raw)}" in rendered

    # 拒绝不支持的 MIME 类型（SVG / BMP / TIFF / text / 大写直传）
    valid_b64 = base64.b64encode(_PNG_RAW).decode("ascii")
    for bad_mime in ("image/svg+xml", "image/bmp", "image/tiff", "application/pdf", "text/plain", "", "IMAGE/PNG"):
        with pytest.raises(ValueError, match="不支持的图片类型"):
            ImageBlock(media_type=bad_mime, data_b64=valid_b64)

    # 拒绝空串、含空白/换行、非 ASCII、非法 Base64 或错误传入 data URI
    for bad_b64 in (
        "",
        "   ",
        f"data:image/png;base64,{valid_b64}",
        "not!valid@base64",
        valid_b64[:4] + "\n" + valid_b64[4:],
        "中文base64==",
    ):
        with pytest.raises(ValueError, match="Base64"):
            ImageBlock(media_type="image/png", data_b64=bad_b64)

    with pytest.raises(ValueError, match="不能为空"):
        ImageBlock.from_bytes(b"", "image/png")

    with pytest.raises(TypeError, match="filename"):
        ImageBlock(media_type="image/png", data_b64=valid_b64, filename=123)  # type: ignore[arg-type]


# 测试 UserMessage 向后兼容、text/blocks 契约、from_blocks 构造与类型守卫（text 绝不含 Base64）
def test_user_message_multimodal_blocks_and_backward_compat() -> None:
    plain = UserMessage("你好")
    assert plain.content == "你好"
    assert plain.text == "你好"
    assert plain.images == ()
    assert plain.blocks == (TextBlock("你好"),)

    img1 = ImageBlock.from_bytes(_PNG_RAW, "image/png", filename="a.png")
    img2 = ImageBlock.from_bytes(_JPEG_RAW, "image/jpeg", filename="b.jpg")
    mixed = UserMessage(content="请对比这两张图", images=(img1, img2))
    assert mixed.text == "请对比这两张图"
    assert img1.data_b64 not in mixed.text
    assert img1.data_b64 not in repr(mixed)
    assert mixed.blocks == (TextBlock("请对比这两张图"), img1, img2)

    img_only = UserMessage(images=(img1,))
    assert img_only.content == ""
    assert img_only.text == ""
    assert img_only.blocks == (img1,)

    rebuilt = UserMessage.from_blocks([TextBlock("前段"), img1, TextBlock("后段"), img2])
    assert rebuilt == UserMessage(content="前段后段", images=(img1, img2))

    with pytest.raises(TypeError, match="content"):
        UserMessage(content=123)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="ImageBlock 元组"):
        UserMessage(content="hi", images=[img1])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="TextBlock 或 ImageBlock"):
        UserMessage.from_blocks([ThinkingBlock("x")])  # type: ignore[list-item]


# 测试 ModelProfile.vision 与 LLM_VISION 环境变量解析校验（true/false/None 及非法值拦截）
def test_model_profile_vision_parsing_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    p_default = ModelProfile.from_dict("m0", {"base_url": "https://api.example.com/v1", "model": "m"})
    assert p_default.vision is None
    assert p_default.redacted_dict()["vision"] is None

    for truthy in (True, "true", "TRUE", "yes", "on", "1"):
        p_yes = ModelProfile.from_dict(
            "m1", {"base_url": "https://api.example.com/v1", "model": "m", "vision": truthy}
        )
        assert p_yes.vision is True
        assert p_yes.redacted_dict()["vision"] is True

    for falsy in (False, "false", "FALSE", "no", "off", "0"):
        p_no = ModelProfile.from_dict(
            "m2", {"base_url": "https://api.example.com/v1", "model": "m", "vision": falsy}
        )
        assert p_no.vision is False
        assert p_no.redacted_dict()["vision"] is False

    for bad in (1, 0, "maybe", ["true"]):
        with pytest.raises(ValueError, match="vision"):
            ModelProfile.from_dict(
                "bad", {"base_url": "https://api.example.com/v1", "model": "m", "vision": bad}
            )

    monkeypatch.setenv("LLM_MODE", "on")
    monkeypatch.setenv("LLM_API_KEY", "sk-vision-env")
    monkeypatch.setenv("LLM_VISION", "false")
    client = from_env()
    assert isinstance(client, ModelClient)
    assert client.profile.vision is False


# 测试 OpenAI Chat Completions 与 OpenAI Reasoning 翻译器多模态线格式（纯文本保持字符串，带图发 image_url 数组）
def test_openai_completions_and_reasoning_multimodal_wire_format() -> None:
    captured_completions: list[dict[str, object]] = []
    captured_reasoning: list[dict[str, object]] = []

    # 记录 OpenAI Chat Completions 请求载荷并返回最小 SSE 流
    def fake_openai_stream(
        url: str,
        payload: dict[str, object],
        headers: dict[str, str],
        *,
        abort_signal: object = None,
    ) -> Iterator[str]:
        del url, headers, abort_signal
        captured_completions.append(payload)
        yield 'data: {"choices": [{"delta": {"content": "看到PNG和JPEG"}, "finish_reason": "stop"}]}\n'
        yield "data: [DONE]\n"

    # 记录 OpenAI Reasoning 请求载荷并返回带思维链的最小 SSE 流
    def fake_reasoning_stream(
        url: str,
        payload: dict[str, object],
        headers: dict[str, str],
        *,
        abort_signal: object = None,
    ) -> Iterator[str]:
        del url, headers, abort_signal
        captured_reasoning.append(payload)
        yield 'data: {"choices": [{"delta": {"reasoning_content": "先看图"}, "finish_reason": null}]}\n'
        yield 'data: {"choices": [{"delta": {"content": "推理完成"}, "finish_reason": "stop"}]}\n'
        yield "data: [DONE]\n"

    img_png = ImageBlock.from_bytes(_PNG_RAW, "image/png", filename="chart.png")
    img_jpg = ImageBlock.from_bytes(_JPEG_RAW, "image/jpeg", filename="photo.jpg")

    ctx = Context(
        system_prompt="你是视觉助手",
        messages=(
            UserMessage("纯文本历史提问"),
            AssistantMessage.from_text("历史回复"),
            UserMessage("分析两张图", images=(img_png, img_jpg)),
            UserMessage(images=(img_png,)),
        ),
    )

    reg = ApiProviderRegistry()
    reg.register(OpenAICompletionsProvider(post_stream=fake_openai_stream))
    reg.register(OpenAIReasoningProvider(post_stream=fake_reasoning_stream))

    profile_oai = ModelProfile(
        name="gpt", api="openai-completions", base_url="https://api.openai.com/v1", model="gpt-4o-mini", api_key="k"
    )
    reply_oai = ModelClient(profile=profile_oai, registry=reg).complete(ctx)
    assert reply_oai.text == "看到PNG和JPEG"
    wire_msgs = captured_completions[0]["messages"]
    assert isinstance(wire_msgs, list)
    # 纯文本历史消息严格维持字符串 content（零破坏兼容）
    assert wire_msgs[0] == {"role": "system", "content": "你是视觉助手"}
    assert wire_msgs[1] == {"role": "user", "content": "纯文本历史提问"}
    # 图文混排严格编码为 text + image_url data URI 数组
    assert wire_msgs[3] == {
        "role": "user",
        "content": [
            {"type": "text", "text": "分析两张图"},
            {"type": "image_url", "image_url": {"url": img_png.data_uri}},
            {"type": "image_url", "image_url": {"url": img_jpg.data_uri}},
        ],
    }
    # 纯图无文本时省略空 text 块
    assert wire_msgs[4] == {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": img_png.data_uri}},
        ],
    }

    # OpenAIReasoningProvider 同步继承多模态编码并保留轮内 reasoning_content 续传规则
    reasoning_ctx = Context(
        messages=(
            UserMessage("看图做题", images=(img_png,)),
            AssistantMessage(
                blocks=(
                    ThinkingBlock("观察坐标轴"),
                    ToolCall(id="tc_1", name="calc", arguments="{}"),
                )
            ),
            ToolResultMessage(tool_call_id="tc_1", tool_name="calc", content="42"),
        )
    )
    profile_r = ModelProfile(
        name="r1", api="openai-reasoning", base_url="https://api.example.com/v1", model="r1-vl", api_key="k"
    )
    reply_r = ModelClient(profile=profile_r, registry=reg).complete(reasoning_ctx)
    assert reply_r.text == "推理完成"
    assert reply_r.thinking == "先看图"
    r_msgs = captured_reasoning[0]["messages"]
    assert isinstance(r_msgs, list)
    assert r_msgs[0] == {
        "role": "user",
        "content": [
            {"type": "text", "text": "看图做题"},
            {"type": "image_url", "image_url": {"url": img_png.data_uri}},
        ],
    }
    assert r_msgs[1]["reasoning_content"] == "观察坐标轴"


# 测试 Anthropic Messages 翻译器多模态线格式：base64 source、连续 user 合并、纯图消息与缓存断点
def test_anthropic_messages_multimodal_wire_format() -> None:
    captured: list[dict[str, object]] = []

    # 记录 Anthropic 请求载荷并返回最小合法 SSE 事件流
    def fake_anthropic_stream(
        url: str,
        payload: dict[str, object],
        headers: dict[str, str],
        *,
        abort_signal: object = None,
    ) -> Iterator[str]:
        del url, headers, abort_signal
        captured.append(payload)
        lines = [
            "event: message_start\n",
            'data: {"type": "message_start", "message": {"usage": {"input_tokens": 50, "output_tokens": 0}}}\n',
            "\n",
            "event: content_block_start\n",
            'data: {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}\n',
            "\n",
            "event: content_block_delta\n",
            'data: {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Claude看到WEBP"}}\n',
            "\n",
            "event: content_block_stop\n",
            'data: {"type": "content_block_stop", "index": 0}\n',
            "\n",
            "event: message_delta\n",
            'data: {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 8}}\n',
            "\n",
            "event: message_stop\n",
            'data: {"type": "message_stop"}\n',
            "\n",
        ]
        yield from lines

    img_webp = ImageBlock.from_bytes(_WEBP_RAW, "image/webp", filename="clip.webp")
    img_gif = ImageBlock.from_bytes(_GIF_RAW, "image/gif", filename="anim.gif")
    ctx = Context(
        system_prompt="系统提示",
        messages=(
            UserMessage("历史纯文本"),
            AssistantMessage.from_text("收到"),
            UserMessage("查看动图与静图", images=(img_webp,)),
            UserMessage(images=(img_gif,)),
        ),
    )

    reg = ApiProviderRegistry()
    reg.register(AnthropicMessagesProvider(post_stream=fake_anthropic_stream))
    profile = ModelProfile(
        name="claude",
        api="anthropic-messages",
        base_url="https://api.anthropic.com",
        model="claude-sonnet-4-5",
        api_key="sk-ant",
        cache_retention="short",
    )
    reply = ModelClient(profile=profile, registry=reg).complete(ctx)
    assert reply.text == "Claude看到WEBP"

    wire_msgs = captured[0]["messages"]
    assert isinstance(wire_msgs, list)
    assert len(wire_msgs) == 3
    assert wire_msgs[0] == {"role": "user", "content": [{"type": "text", "text": "历史纯文本"}]}
    # 连续两个 user 消息自动合并，且末块保留 Prompt Caching cache_control 断点
    assert wire_msgs[2] == {
        "role": "user",
        "content": [
            {"type": "text", "text": "查看动图与静图"},
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/webp",
                    "data": img_webp.data_b64,
                },
            },
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/gif",
                    "data": img_gif.data_b64,
                },
                "cache_control": {"type": "ephemeral"},
            },
        ],
    }

    # 无缓存断点时图片块不附加 cache_control
    ModelClient(profile=profile, registry=reg).complete(
        Context(messages=(UserMessage(images=(img_webp,)),)),
        options=StreamOptions(cache_retention="none"),
    )
    assert captured[1]["messages"] == [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/webp",
                        "data": img_webp.data_b64,
                    },
                }
            ],
        }
    ]


# 测试 Google Gemini 翻译器多模态线格式：inlineData 编码、纯文本兼容与连续 user 合并
def test_google_genai_multimodal_wire_format() -> None:
    captured: list[dict[str, object]] = []

    # 记录 Gemini 请求载荷并返回最小合法 SSE 流
    def fake_gemini_stream(
        url: str,
        payload: dict[str, object],
        headers: dict[str, str],
        *,
        abort_signal: object = None,
    ) -> Iterator[str]:
        del url, headers, abort_signal
        captured.append(payload)
        yield (
            "data: "
            + json.dumps(
                {
                    "candidates": [
                        {"content": {"parts": [{"text": "Gemini看到图片"}]}, "finishReason": "STOP"}
                    ],
                    "usageMetadata": {"promptTokenCount": 40, "candidatesTokenCount": 6},
                }
            )
            + "\n\n"
        )

    img_png = ImageBlock.from_bytes(_PNG_RAW, "image/png", filename="p.png")
    img_jpg = ImageBlock.from_bytes(_JPEG_RAW, "image/jpeg", filename="j.jpg")
    ctx = Context(
        messages=(
            UserMessage("第一句"),
            AssistantMessage.from_text("收到"),
            UserMessage("分析图表", images=(img_png,)),
            UserMessage(images=(img_jpg,)),
        )
    )

    reg = ApiProviderRegistry()
    reg.register(GoogleGenAIProvider(post_stream=fake_gemini_stream))
    profile = ModelProfile(
        name="gemini",
        api="google-generative-ai",
        base_url="https://generativelanguage.googleapis.com",
        model="gemini-2.5-flash",
        api_key="AIzaTestKey123456",
    )
    reply = ModelClient(profile=profile, registry=reg).complete(ctx)
    assert reply.text == "Gemini看到图片"

    contents = captured[0]["contents"]
    assert isinstance(contents, list)
    assert contents[0] == {"role": "user", "parts": [{"text": "第一句"}]}
    assert contents[2] == {
        "role": "user",
        "parts": [
            {"text": "分析图表"},
            {"inlineData": {"mimeType": "image/png", "data": img_png.data_b64}},
            {"inlineData": {"mimeType": "image/jpeg", "data": img_jpg.data_b64}},
        ],
    }


# 测试 CacheMonitor 与 redact_error_tokens：缓存序列化与字数统计绝不含原始 Base64，但能精准检测图片变更与脱敏报错
def test_cache_monitor_and_error_redaction_never_leak_raw_base64() -> None:
    large_png = b"\x89PNG\r\n\x1a\n" + (b"\x42\x99\xaa\x55" * 400)
    other_png = b"\x89PNG\r\n\x1a\n" + (b"\x11\x22\x33\x44" * 400)
    img1 = ImageBlock.from_bytes(large_png, "image/png", filename="big.png")
    img2 = ImageBlock.from_bytes(other_png, "image/png", filename="big.png")

    ctx1 = Context(messages=(UserMessage("看看这张图", images=(img1,)),))
    ctx2 = Context(
        messages=(
            UserMessage("看看这张图", images=(img1,)),
            AssistantMessage.from_text("这是测试图"),
            UserMessage("继续追问"),
        )
    )
    ctx_changed = Context(messages=(UserMessage("看看这张图", images=(img2,)),))

    # 序列化与组成统计绝不把大串 Base64 算作文本或写入内存前缀
    ser1 = serialize_context(ctx1)
    assert img1.data_b64 not in ser1
    assert img1.sha256 in ser1
    comp1 = context_composition(ctx1)
    assert comp1["user"] == len("看看这张图")

    # 同图续聊前缀复用为纯 append，换图则精准归因至 message[0]:user
    reg = ApiProviderRegistry()

    # 极简固定回复流
    def _ok_stream(
        url: str,
        payload: dict[str, object],
        headers: dict[str, str],
        *,
        abort_signal: object = None,
    ) -> Iterator[str]:
        del url, payload, headers, abort_signal
        yield 'data: {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}\n'
        yield "data: [DONE]\n"

    reg.register(OpenAICompletionsProvider(post_stream=_ok_stream))
    profile = ModelProfile(
        name="oai", api="openai-completions", base_url="https://api.openai.com/v1", model="gpt-4o-mini", api_key="k"
    )
    monitor = CacheMonitor()
    tracked = monitor.wrap(ModelClient(profile=profile, registry=reg), session_key="vision-s1")
    tracked.complete(ctx1)
    tracked.complete(ctx2)
    assert monitor.records[-1].break_section == "append"
    tracked.complete(ctx_changed)
    assert monitor.records[-1].break_section == "message[0]:user"

    # 错误清洗彻底剥离 data URI 与大段 JSON Base64 回显
    raw_err = (
        f'HTTP 400: bad image url={img1.data_uri} '
        f'and json {{"data": "{img1.data_b64}"}} key=sk-secret12345'
    )
    cleaned = redact_error_tokens(raw_err)
    assert img1.data_b64 not in cleaned
    assert "data:image/png;base64,<redacted>" in cleaned
    assert '"data": "<redacted-base64>"' in cleaned
    assert "sk-secret12345" not in cleaned

    # 回归测试 Must-Fix 1：format_http_error 在 1024 字节截断后（无闭合引号）与极短 1x1 PNG（<128 字符）均绝不泄漏 Base64
    big_png_2k = b"\x89PNG\r\n\x1a\n" + (b"ABCD" * 600)
    big_b64 = base64.b64encode(big_png_2k).decode("ascii")
    anth_400_body = json.dumps(
        {
            "type": "error",
            "error": {"type": "invalid_request_error", "message": "bad image"},
            "source": {"type": "base64", "media_type": "image/png", "data": big_b64},
        }
    ).encode("utf-8")
    assert len(anth_400_body) > 1024
    _, anth_diag = format_http_error(
        HTTPError("https://api.anthropic.com/v1/messages", 400, "Bad Request", {}, io.BytesIO(anth_400_body))  # type: ignore[arg-type]
    )
    assert big_b64[:32] not in anth_diag
    assert '"data": "<redacted-base64>' in anth_diag

    # 真实 67 字节 1x1 PNG（Base64 仅 92 字符 < 128）在 Gemini JSON 400 中同样必须彻底脱敏
    tiny_png_1x1 = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
        b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    tiny_b64 = base64.b64encode(tiny_png_1x1).decode("ascii")
    assert len(tiny_b64) < 128
    gem_400_body = json.dumps(
        {"error": {"message": "unsupported inlineData"}, "inlineData": {"mimeType": "image/png", "data": tiny_b64}}
    ).encode("utf-8")
    _, gem_diag = format_http_error(
        HTTPError("https://generativelanguage.googleapis.com/v1beta/models/m", 400, "Bad Request", {}, io.BytesIO(gem_400_body))  # type: ignore[arg-type]
    )
    assert tiny_b64 not in gem_diag
    assert '"data": "<redacted-base64>"' in gem_diag

    # 正常 HTTPS URL 与 64 位 SHA-256 摘要不被误杀
    safe_json = '{"url": "https://api.openai.com/v1/chat/completions", "data": "' + ("a" * 64) + '"}'
    assert redact_error_tokens(safe_json) == safe_json
