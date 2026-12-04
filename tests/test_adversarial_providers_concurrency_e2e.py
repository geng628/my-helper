"""对抗性协议模糊测试、HTTP 传输边界、多线程并发竞态与跨重启端到端回归测试套件（Issue #123）。"""
from __future__ import annotations

import json
import random
import socket
import threading
import time
from collections.abc import Iterator
from datetime import date
from email.message import Message as EmailMessage
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError, URLError

import pytest

from personal_assistant.ai import (
    AbortController,
    AnthropicMessagesProvider,
    AssistantMessage,
    AssistantMessageEvent,
    Context,
    GoogleGenAIProvider,
    ModelClient,
    ModelProfile,
    ModelsConfig,
    OpenAICompletionsProvider,
    OpenAIReasoningProvider,
    StreamAbortedError,
    StreamDone,
    StreamError,
    StreamOptions,
    StreamStart,
    TextBlock,
    TextDelta,
    TextEnd,
    TextStart,
    TokenUsage,
    ToolCall,
    UserMessage,
    default_registry,
)
from personal_assistant.ai.providers import http as http_mod
from personal_assistant.ai.providers.openai_completions import extract_openai_usage
from personal_assistant.assistant.app import AssistantApp
from personal_assistant.assistant.cli import _handle_repl_command
from personal_assistant.assistant.compactor import CompactionPolicy
from personal_assistant.assistant.consolidator import ConsolidationPolicy
from personal_assistant.shared.primitives import REPO_ROOT

SEED = 20261204


# 构造供多线程竞态与端到端测试使用的可脚本化 ModelInvoker
class _ScriptedModelInvoker:
    # 初始化预设回复函数与请求记录列表
    def __init__(self, responder: object) -> None:
        self._responder = responder
        self.requests: list[Context] = []
        self.last_usage: TokenUsage | None = None
        self._lock = threading.Lock()

    # 同步生成下一条响应并线程安全记录请求上下文
    def complete(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AssistantMessage:
        del options
        snapshot = Context(
            system_prompt=context.system_prompt,
            messages=tuple(context.messages),
            tools=tuple(context.tools),
        )
        with self._lock:
            self.requests.append(snapshot)
        if callable(self._responder):
            msg = self._responder(self, snapshot)
        else:
            assert isinstance(self._responder, list)
            with self._lock:
                item = self._responder.pop(0)
            msg = AssistantMessage.from_text(str(item), stop_reason="stop", usage=self.last_usage)
        self.last_usage = msg.usage
        return msg

    # 流式产出 TextDelta 与 StreamDone 事件（支持流中主动触发取消或异常）
    def stream(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> Iterator[AssistantMessageEvent]:
        if callable(self._responder):
            snapshot = Context(
                system_prompt=context.system_prompt,
                messages=tuple(context.messages),
                tools=tuple(context.tools),
            )
            with self._lock:
                self.requests.append(snapshot)
            result = self._responder(self, snapshot, options)
            if isinstance(result, list):
                for ev in result:
                    if isinstance(ev, StreamDone):
                        self.last_usage = ev.usage
                    yield ev
                return
            msg = result
        else:
            msg = self.complete(context, options)
        yield StreamStart(partial=AssistantMessage())
        if msg.text:
            yield TextStart(content_index=0, partial=AssistantMessage())
            yield TextDelta(content_index=0, text=msg.text, partial=msg)
            yield TextEnd(content_index=0, text=msg.text, partial=msg)
        self.last_usage = msg.usage or self.last_usage
        yield StreamDone(
            reason="toolUse" if msg.tool_calls else "stop",
            message=msg,
            usage=self.last_usage,
        )


# 从流式事件迭代器中消费全部事件，校验零未捕获异常、最终收口于 StreamDone/StreamError 且绝不泄漏 TypeError/KeyError
def _consume_stream_strictly(
    events: Iterator[AssistantMessageEvent],
) -> tuple[list[AssistantMessageEvent], StreamDone | StreamError]:
    collected = list(events)
    assert collected, "流式响应至少应产出 StreamStart 与终结事件"
    terminal = collected[-1]
    assert isinstance(terminal, (StreamDone, StreamError)), (
        f"流式终结事件必须是 StreamDone 或 StreamError，实际：{type(terminal).__name__}"
    )
    if isinstance(terminal, StreamError):
        assert "TypeError:" not in terminal.error_message, (
            f"StreamError 绝不能吞并底层 TypeError：{terminal.error_message}"
        )
        assert "KeyError:" not in terminal.error_message, (
            f"StreamError 绝不能吞并底层 KeyError：{terminal.error_message}"
        )
    return collected, terminal


# 将多行 SSE 帧文本拆分为逐行字符串列表，对齐真实 HTTP 流式逐行产出语义
def _sse_lines(frames: list[str]) -> list[str]:
    out: list[str] = []
    for frame in frames:
        out.extend(frame.splitlines(keepends=True))
    return out


# 1. 对抗性 SSE 协议模糊测试与 Bug #1/#2/#3 不变量验证
def test_adversarial_provider_sse_fuzz_and_invariants() -> None:
    rng = random.Random(SEED)
    ctx = Context(system_prompt="sys", messages=(UserMessage(content="ping"),))

    openai_profile = ModelProfile(
        name="oa",
        api="openai-completions",
        base_url="https://api.example.com/v1",
        model="gpt-test",
        api_key="sk-test",
    )
    reasoner_profile = ModelProfile(
        name="rs",
        api="openai-reasoning",
        base_url="https://api.deepseek.com/v1",
        model="deepseek-reasoner",
        api_key="sk-test",
    )
    anth_profile = ModelProfile(
        name="an",
        api="anthropic-messages",
        base_url="https://api.anthropic.com",
        model="claude-test",
        api_key="x-ant-test",
    )
    gem_profile = ModelProfile(
        name="gm",
        api="google-generative-ai",
        base_url="https://generativelanguage.googleapis.com",
        model="gemini-test",
        api_key="AIzaTestKey123456",
    )

    # A. 验证 Bug #1：extract_openai_usage 与 OpenAI 流面对负 prompt_tokens 与超大 cached_tokens 时严格夹紧与三元守恒
    usage_clamped = extract_openai_usage(
        {
            "usage": {
                "prompt_tokens": -5,
                "completion_tokens": -2,
                "prompt_tokens_details": {"cached_tokens": 999999},
            }
        }
    )
    assert usage_clamped == TokenUsage(prompt_tokens=0, cached_tokens=0, completion_tokens=0)
    assert (
        usage_clamped.cached_tokens
        + usage_clamped.cache_write_tokens
        + usage_clamped.uncached_input_tokens
        == usage_clamped.prompt_tokens
    )

    bug1_lines = [
        'data: {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}], '
        '"usage": {"prompt_tokens": -5, "completion_tokens": -3, "prompt_tokens_details": {"cached_tokens": 999999}}}\n',
        "data: [DONE]\n",
    ]
    oa_bug1 = OpenAICompletionsProvider(post_stream=lambda *a, _l=bug1_lines, **kw: iter(_l))
    _, term_bug1 = _consume_stream_strictly(oa_bug1.stream(openai_profile, ctx))
    assert isinstance(term_bug1, StreamDone)
    assert term_bug1.usage == TokenUsage(prompt_tokens=0, cached_tokens=0, completion_tokens=0)
    assert (
        term_bug1.usage.cached_tokens
        + term_bug1.usage.cache_write_tokens
        + term_bug1.usage.uncached_input_tokens
        == term_bug1.usage.prompt_tokens
    )

    # B. 验证 Bug #2：畸形空 tool_calls 绝不造出幽灵无名 ToolCall；乱序 index=5 / index=0 正确归槽拼接
    bug2_ghost_lines = [
        'data: {"choices": [{"delta": {"tool_calls": [null, {"index": "bad", "function": null}]}}]}\n',
        'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}\n',
        "data: [DONE]\n",
    ]
    oa_ghost = OpenAICompletionsProvider(post_stream=lambda *a, _l=bug2_ghost_lines, **kw: iter(_l))
    _, term_ghost = _consume_stream_strictly(oa_ghost.stream(openai_profile, ctx))
    assert isinstance(term_ghost, StreamDone)
    assert term_ghost.reason == "stop"
    assert term_ghost.message.tool_calls == ()

    bug2_ooo_lines = [
        'data: {"choices": [{"delta": {"tool_calls": [{"index": 5, "id": "call_5", "function": {"name": "read_markdown", "arguments": "{\\"path\\": "}}]}}]}\n',
        'data: {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_0", "function": {"name": "list_files", "arguments": "{\\"root\\": \\"data/memory\\"}"}}]}}]}\n',
        'data: {"choices": [{"delta": {"tool_calls": [{"index": 5, "function": {"arguments": "\\"projects.md\\"}"}}]}, "finish_reason": "tool_calls"}]}\n',
        "data: [DONE]\n",
    ]
    oa_ooo = OpenAICompletionsProvider(post_stream=lambda *a, _l=bug2_ooo_lines, **kw: iter(_l))
    _, term_ooo = _consume_stream_strictly(oa_ooo.stream(openai_profile, ctx))
    assert isinstance(term_ooo, StreamDone)
    assert term_ooo.reason == "toolUse"
    assert term_ooo.message.tool_calls == (
        ToolCall(id="call_5", name="read_markdown", arguments='{"path": "projects.md"}'),
        ToolCall(id="call_0", name="list_files", arguments='{"root": "data/memory"}'),
    )

    # C. 验证 Bug #3：Anthropic 类型错位 delta 与非字符串载荷零 KeyError 崩溃、绝不将 int 转为 "123"
    bug3_lines = _sse_lines(
        [
            'event: message_start\ndata: {"type": "message_start", "message": {"usage": {"input_tokens": 10, "output_tokens": 1}}}\n\n',
            'event: content_block_start\ndata: {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "tu_0", "name": "search_markdown"}}\n\n',
            'event: content_block_delta\ndata: {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "misplaced"}}\n\n',
            'event: content_block_delta\ndata: {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "bad"}}\n\n',
            'event: content_block_delta\ndata: {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig"}}\n\n',
            'event: content_block_start\ndata: {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": 123}}\n\n',
            'event: content_block_delta\ndata: {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": "{\\"x\\":1}"}}\n\n',
            'event: content_block_delta\ndata: {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": 123}}\n\n',
            'event: content_block_delta\ndata: {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "clean"}}\n\n',
            'event: content_block_stop\ndata: {"type": "content_block_stop", "index": 0}\n\n',
            'event: content_block_stop\ndata: {"type": "content_block_stop", "index": 1}\n\n',
            'event: message_delta\ndata: {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 5}}\n\n',
            'event: message_stop\ndata: {"type": "message_stop"}\n\n',
        ]
    )
    anth_bug3 = AnthropicMessagesProvider(post_stream=lambda *a, _l=bug3_lines, **kw: iter(_l))
    _, term_bug3 = _consume_stream_strictly(anth_bug3.stream(anth_profile, ctx))
    assert isinstance(term_bug3, StreamDone)
    assert term_bug3.reason == "toolUse"
    assert term_bug3.message.blocks == (
        ToolCall(id="tu_0", name="search_markdown", arguments="{}"),
        TextBlock(text="clean"),
    )
    assert "123" not in term_bug3.message.text

    # D. 验证 GoogleGenAIProvider 夹紧 cachedContentTokenCount > promptTokenCount 与负 candidatesTokenCount
    gem_clamp_lines = _sse_lines(
        [
            'data: {"candidates": [{"content": {"parts": [{"text": "gemini-ok"}]}, "finishReason": "STOP"}], '
            '"usageMetadata": {"promptTokenCount": 10, "cachedContentTokenCount": 999, "candidatesTokenCount": -7, "thoughtsTokenCount": -3}}\n\n',
        ]
    )
    gem_prov = GoogleGenAIProvider(post_stream=lambda *a, _l=gem_clamp_lines, **kw: iter(_l))
    _, term_gem = _consume_stream_strictly(gem_prov.stream(gem_profile, ctx))
    assert isinstance(term_gem, StreamDone)
    assert term_gem.usage == TokenUsage(prompt_tokens=10, cached_tokens=10, completion_tokens=0)
    assert term_gem.message.text == "gemini-ok"

    # E. 验证 OpenAIReasoningProvider 安全吞吐畸形/空分片与非字符串 reasoning_content
    rs_bad_lines = _sse_lines(
        [
            "data: []\n\n",
            'data: {"choices": []}\n\n',
            'data: {"choices": [null]}\n\n',
            'data: {"choices": [{"delta": null}]}\n\n',
            'data: {"choices": [{"delta": {"reasoning_content": 123, "content": null}}]}\n\n',
            'data: {"choices": [{"delta": {"reasoning_content": "想一想", "content": "答案"}}]}\n\n',
        ]
    )
    rs_prov = OpenAIReasoningProvider(post_stream=lambda *a, _l=rs_bad_lines, **kw: iter(_l))
    _, term_rs = _consume_stream_strictly(rs_prov.stream(reasoner_profile, ctx))
    assert isinstance(term_rs, StreamDone)
    assert term_rs.message.thinking == "想一想"
    assert term_rs.message.text == "答案"

    # F. 固定种子随机对抗 SSE Fuzz：跨四大翻译器各注入 25 组混合畸形/截断/类型错位帧，严守零崩溃与零 TypeError/KeyError
    openai_frags = [
        "data: null\n\n",
        "data: []\n\n",
        'data: "scalar"\n\n',
        "data: 42\n\n",
        'data: {"choices": "bad"}\n\n',
        'data: {"choices": [null, 123]}\n\n',
        'data: {"choices": [{"delta": "bad", "finish_reason": 99}]}\n\n',
        'data: {"choices": [{"delta": {"content": 123, "reasoning_content": ["a"]}}]}\n\n',
        'data: {"choices": [{"delta": {"tool_calls": [null, {"index": "x", "function": null}, {"index": -1, "id": 5, "function": {"name": 1, "arguments": 2}}]}}]}\n\n',
        'data: {"choices": [{"delta": {"content": "piece"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": -9, "completion_tokens": "bad", "prompt_tokens_details": {"cached_tokens": 500}}}\n\n',
        "data: {broken_json\n\n",
        "data: [DONE]\n\n",
    ]
    anth_frags = [
        "event: ping\ndata: {}\n\n",
        'data: {"type": "message_start", "message": "not_dict"}\n\n',
        'data: {"type": "message_start", "message": {"usage": {"input_tokens": -3, "cache_read_input_tokens": "x"}}}\n\n',
        'data: {"type": "content_block_start", "index": "bad", "content_block": null}\n\n',
        'data: {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": 999}}\n\n',
        'data: {"type": "content_block_start", "index": 1, "content_block": {"type": "thinking", "thinking": 11, "signature": 22}}\n\n',
        'data: {"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "id": 123, "name": 456, "input": "bad"}}\n\n',
        'data: {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": "{}"}}\n\n',
        'data: {"type": "content_block_delta", "index": 2, "delta": {"type": "text_delta", "text": "x"}}\n\n',
        'data: {"type": "content_block_delta", "index": 99, "delta": "bad"}\n\n',
        'data: {"type": "content_block_stop", "index": 99}\n\n',
        'data: {"type": "message_delta", "delta": null, "usage": {"output_tokens": -5}}\n\n',
        "data: [1, 2, 3]\n\n",
        "data: {broken\n\n",
    ]
    gem_frags = [
        "data: null\n\n",
        "data: [1, 2]\n\n",
        'data: {"candidates": "bad"}\n\n',
        'data: {"candidates": [null]}\n\n',
        'data: {"candidates": [{"content": null, "finishReason": 123}]}\n\n',
        'data: {"candidates": [{"content": {"parts": "bad"}}]}\n\n',
        'data: {"candidates": [{"content": {"parts": [null, {"thought": true, "text": 123}, {"functionCall": {"name": 1, "args": "bad"}}, {"text": 456}]}}]}\n\n',
        'data: {"usageMetadata": {"promptTokenCount": 5, "cachedContentTokenCount": 50, "candidatesTokenCount": -2}}\n\n',
        "data: {broken\n\n",
    ]

    for _ in range(25):
        oa_sample = _sse_lines(rng.choices(openai_frags, k=rng.randint(1, 6)))
        _consume_stream_strictly(
            OpenAICompletionsProvider(post_stream=lambda *a, _l=oa_sample, **kw: iter(_l)).stream(
                openai_profile, ctx
            )
        )
        _consume_stream_strictly(
            OpenAIReasoningProvider(post_stream=lambda *a, _l=oa_sample, **kw: iter(_l)).stream(
                reasoner_profile, ctx
            )
        )
        anth_sample = _sse_lines(rng.choices(anth_frags, k=rng.randint(1, 6)))
        _consume_stream_strictly(
            AnthropicMessagesProvider(post_stream=lambda *a, _l=anth_sample, **kw: iter(_l)).stream(
                anth_profile, ctx
            )
        )
        gem_sample = _sse_lines(rng.choices(gem_frags, k=rng.randint(1, 6)))
        _consume_stream_strictly(
            GoogleGenAIProvider(post_stream=lambda *a, _l=gem_sample, **kw: iter(_l)).stream(
                gem_profile, ctx
            )
        )


# 2. HTTP 传输层边界、Retry-After 解析、凭据脱敏、重试与取消边缘路径验证
def test_http_transport_error_retry_after_redaction_and_abort_edge_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A. non_negative_int 覆盖 NaN / Inf / bool / 负数 / 非数字 / 浮点截断
    assert http_mod.non_negative_int(float("nan")) == 0
    assert http_mod.non_negative_int(float("inf")) == 0
    assert http_mod.non_negative_int(float("-inf")) == 0
    assert http_mod.non_negative_int(True) == 0
    assert http_mod.non_negative_int(False) == 0
    assert http_mod.non_negative_int(-5) == 0
    assert http_mod.non_negative_int("bad") == 0
    assert http_mod.non_negative_int(None) == 0
    assert http_mod.non_negative_int(3.7) == 3

    # B. parse_retry_after_seconds 覆盖小写 Mapping 回退、布尔/非有限/负数/夹紧 [0.1, 10.0]
    assert http_mod.parse_retry_after_seconds(None) is None
    assert http_mod.parse_retry_after_seconds(object()) is None
    assert http_mod.parse_retry_after_seconds({"retry-after": "2.5"}) == 2.5
    assert http_mod.parse_retry_after_seconds({"Retry-After": True}) is None
    assert http_mod.parse_retry_after_seconds({"Retry-After": "nan"}) is None
    assert http_mod.parse_retry_after_seconds({"Retry-After": "inf"}) is None
    assert http_mod.parse_retry_after_seconds({"Retry-After": "-1"}) is None
    assert http_mod.parse_retry_after_seconds({"Retry-After": "0"}) == 0.1
    assert http_mod.parse_retry_after_seconds({"Retry-After": "999"}) == 10.0
    assert http_mod.parse_retry_after_seconds({"Retry-After": "garbage"}) is None

    # C. format_http_error 覆盖 read/close 抛 OSError、str 响应体返回、全凭据脱敏与干净透传
    # 模拟 read 与 close 均抛 OSError 的 HTTPError 替身
    class _BrokenErrStream:
        # 模拟 read 抛出 OSError
        def read(self, _n: int = -1) -> bytes:
            raise OSError("broken pipe")

        # 模拟 close 抛出 OSError
        def close(self) -> None:
            raise OSError("already closed")

    hdrs = EmailMessage()
    err_broken = HTTPError(
        "https://api.example.com/v1?key=AIzaRawQuerySecret99",
        502,
        "Bad Gateway Bearer raw-bearer-secret",
        hdrs,
        _BrokenErrStream(),
    )
    fmt_broken, diag_broken = http_mod.format_http_error(err_broken)
    assert "AIzaRawQuerySecret99" not in fmt_broken.url
    assert "raw-bearer-secret" not in str(fmt_broken.reason)
    assert "raw-bearer-secret" not in diag_broken

    # 模拟 read 返回 str 类型响应体的自定义 HTTPError
    class _StrBodyHTTPError(HTTPError):
        # 覆盖 read 直接返回含敏感凭据的 str 文本
        def read(self, amt: int | None = None) -> str:
            del amt
            return (
                '{"err": "Bearer b1 sk-secret123 x-api-key: ant999 '
                'x-goog-api-key=goog888 AIzaAbCdEf123456 ?key=q777"}'
            )

    err_str = _StrBodyHTTPError(
        "https://api.example.com/chat?key=secretQueryKey",
        401,
        "Unauthorized sk-reason999",
        hdrs,
        None,
    )
    fmt_str, diag_str = http_mod.format_http_error(err_str)
    for leaked in ("b1", "sk-secret123", "ant999", "goog888", "AIzaAbCdEf123456", "q777", "secretQueryKey", "sk-reason999"):
        assert leaked not in fmt_str.url
        assert leaked not in str(fmt_str.reason)
        assert leaked not in diag_str

    # 验证无敏感凭据且无响应体时直接透传原 HTTPError 实例
    clean_err = HTTPError("https://api.example.com/v1", 500, "Server Error", hdrs, BytesIO(b""))
    same_err, same_diag = http_mod.format_http_error(clean_err)
    assert same_err is clean_err
    assert same_diag == "Server Error"

    # D. build_stream_error 覆盖协同取消 HTTPError、普通 HTTPError 与通用异常脱敏
    closed_flags = [False]

    # 可观测 close() 是否被调用的 HTTPError 子类
    class _ClosableHTTPError(HTTPError):
        # 记录 close 调用
        def close(self) -> None:
            closed_flags[0] = True

    aborted_http_err = _ClosableHTTPError("https://api.example.com", 499, "Closed", hdrs, None)
    ctrl = AbortController()
    ctrl.abort("取消请求 Bearer secretAbortTok")
    se_aborted = http_mod.build_stream_error(
        aborted_http_err,
        blocks=(TextBlock(text="partial"),),
        usage=None,
        started_at=time.perf_counter(),
        abort_signal=ctrl.signal,
    )
    assert se_aborted.reason == "aborted"
    assert se_aborted.message.stop_reason == "aborted"
    assert closed_flags[0] is True
    assert "secretAbortTok" not in se_aborted.error_message

    se_http = http_mod.build_stream_error(
        HTTPError("https://x?key=AIza12345678", 429, "RateLimit sk-rate1", hdrs, BytesIO(b"")),
        blocks=(),
        usage=None,
        started_at=time.perf_counter(),
    )
    assert se_http.reason == "error"
    assert se_http.error_message.startswith("HTTP 429:")
    assert "sk-rate1" not in se_http.error_message

    # E. _abort_response 覆盖 direct response.sock、nested response.fp.raw._sock（含 shutdown 抛 OSError）与无 socket close() 回退
    shutdown_calls: list[int] = []

    # 模拟底层 socket 对象
    class _FakeSock:
        # 初始化是否抛出 OSError
        def __init__(self, fail: bool = False) -> None:
            self.fail = fail

        # 记录 shutdown 参数或模拟 OSError
        def shutdown(self, how: int) -> None:
            shutdown_calls.append(how)
            if self.fail:
                raise OSError("not connected")

    # 模拟带直连 sock 属性的响应对象
    class _DirectSockResp:
        sock = _FakeSock(fail=False)

    # 模拟带嵌套 fp.raw._sock 的 HTTPResponse 结构
    class _NestedSockResp:
        # 初始化嵌套 raw 对象
        def __init__(self) -> None:
            # 模拟 BufferedReader.raw
            class _Raw:
                _sock = _FakeSock(fail=True)

            # 模拟 fp 容器
            class _Fp:
                raw = _Raw()

            self.fp = _Fp()

    fallback_closed = [0]

    # 模拟无底层 socket 仅提供 close() 的响应替身（且 close 抛出 RuntimeError 验证静默容错）
    class _NoSockResp:
        # 记录 close 调用次数
        def close(self) -> None:
            fallback_closed[0] += 1
            raise RuntimeError("close fail")

    http_mod._abort_response(_DirectSockResp())
    http_mod._abort_response(_NestedSockResp())
    http_mod._abort_response(_NoSockResp())
    assert shutdown_calls == [socket.SHUT_RDWR, socket.SHUT_RDWR]
    assert fallback_closed[0] == 1

    # F. _read_utf8_body 与 _ManagedHTTPResponse 覆盖多字节 UTF-8 读取、幂等关闭与取消异常转化
    mb_text = "你好世界🚀测试"
    mb_bytes = mb_text.encode("utf-8")

    # 模拟支持上下文、逐行迭代与读取的原始响应体
    class _FakeRawResponse:
        # 初始化原始字节载荷
        def __init__(self, data: bytes) -> None:
            self._buf = BytesIO(data)
            self.entered = False
            self.exited = False
            self.closed_count = 0
            self.custom_status = 200

        # 进入上下文标记
        def __enter__(self) -> "_FakeRawResponse":
            self.entered = True
            return self

        # 退出上下文标记
        def __exit__(self, *args: object) -> None:
            self.exited = True

        # 读取全部或指定长度字节
        def read(self, amt: int | None = None) -> bytes:
            return self._buf.read() if amt is None else self._buf.read(amt)

        # 逐行迭代字节
        def __iter__(self) -> Iterator[bytes]:
            return iter(self._buf)

        # 记录关闭次数
        def close(self) -> None:
            self.closed_count += 1

    unsub_called = [0]
    managed = http_mod._ManagedHTTPResponse(
        _FakeRawResponse(mb_bytes),
        on_close=lambda: unsub_called.__setitem__(0, unsub_called[0] + 1),
    )
    assert managed.custom_status == 200
    decoded = http_mod._read_utf8_body(managed)
    assert decoded == mb_text
    assert unsub_called[0] == 1
    managed.close()
    assert unsub_called[0] == 1

    # 读取期间取消触发 OSError 时应收敛为 StreamAbortedError
    abort_read_ctrl = AbortController()

    # 模拟阻塞读在收到 abort 后抛 OSError 的响应体
    class _AbortingReadResp:
        # 触发取消并抛 OSError 模拟 socket shutdown 唤醒
        def __enter__(self) -> "_AbortingReadResp":
            return self

        # 退出上下文
        def __exit__(self, *args: object) -> None:
            return None

        # 模拟读阻塞被取消打断
        def read(self) -> bytes:
            abort_read_ctrl.abort("读体中途取消")
            raise OSError("socket shutdown")

        # 静默关闭
        def close(self) -> None:
            return None

    with pytest.raises(StreamAbortedError, match="读体中途取消"):
        http_mod._read_utf8_body(_AbortingReadResp(), abort_signal=abort_read_ctrl.signal)

    # G. _post_with_retry 覆盖 429 Retry-After（零真实 sleep）与 URLError 重试耗尽
    recorded_sleeps: list[float] = []
    monkeypatch.setattr(http_mod.time, "sleep", lambda sec: recorded_sleeps.append(sec))

    retry_headers = EmailMessage()
    retry_headers["Retry-After"] = "1.5"
    attempt_count = [0]

    # 模拟首次返回 429 Retry-After: 1.5、第二次成功的 open_http_request
    def _fake_open_429(request: object, *, timeout: float = 60, abort_signal: object = None) -> object:
        del request, timeout, abort_signal
        attempt_count[0] += 1
        if attempt_count[0] == 1:
            raise HTTPError("https://api.example.com/v1", 429, "Too Many Requests", retry_headers, BytesIO(b""))
        return _FakeRawResponse(b'{"ok": true}')

    monkeypatch.setattr(http_mod, "open_http_request", _fake_open_429)
    res_json = http_mod.default_post_json("https://api.example.com/v1", {"a": 1}, {"Authorization": "Bearer sk-1"})
    assert res_json == {"ok": True}
    assert recorded_sleeps == [1.5]
    assert attempt_count[0] == 2

    # URLError 重试耗尽应按 0.5 / 1.0 退避两次后抛出 URLError
    recorded_sleeps.clear()
    url_attempts = [0]

    # 模拟持续抛出 URLError 的网络故障
    def _fake_open_urlerr(request: object, *, timeout: float = 60, abort_signal: object = None) -> object:
        del request, timeout, abort_signal
        url_attempts[0] += 1
        raise URLError("dial tcp failed https://x?key=AIzaSecret999999")

    monkeypatch.setattr(http_mod, "open_http_request", _fake_open_urlerr)
    with pytest.raises(URLError):
        http_mod.default_post_json("https://x?key=AIzaSecret999999", {}, {}, max_retries=2)
    assert url_attempts[0] == 3
    assert recorded_sleeps == [0.5, 1.0]
    assert "AIzaSecret999999" not in http_mod.redact_error_tokens("dial tcp failed https://x?key=AIzaSecret999999")

    # default_post_stream 逐行解码多字节 UTF-8 分片与 AbortSignal 等待取消路径
    # 模拟多字节 UTF-8 分行响应
    def _fake_open_stream(request: object, *, timeout: float = 60, abort_signal: object = None) -> object:
        del request, timeout, abort_signal
        return _FakeRawResponse("data: {\"text\": \"中文\"}\n\n".encode("utf-8"))

    monkeypatch.setattr(http_mod, "open_http_request", _fake_open_stream)
    streamed = list(http_mod.default_post_stream("https://api.example.com/v1", {}, {}))
    assert streamed == ['data: {"text": "中文"}\n', "\n"]

    # 带 abort_signal 时 429 退避等待被取消应立即抛出 StreamAbortedError
    ctrl_wait = AbortController()

    # 模拟 429 后立即触发取消信号
    def _fake_open_429_abort(request: object, *, timeout: float = 60, abort_signal: object = None) -> object:
        del request, timeout, abort_signal
        ctrl_wait.abort("重试等待期取消")
        raise HTTPError("https://api.example.com/v1", 429, "Rate Limited", retry_headers, BytesIO(b""))

    monkeypatch.setattr(http_mod, "open_http_request", _fake_open_429_abort)
    with pytest.raises(StreamAbortedError, match="重试等待期取消"):
        http_mod.default_post_json("https://api.example.com/v1", {}, {}, abort_signal=ctrl_wait.signal)


# 3. 多线程并发 Fuzz 与 AssistantApp 生命周期竞态压测（无死锁、零撕裂消息、热重载与游标不变量）
def test_multithread_concurrent_race_fuzz_app_lifecycle(tmp_path: Path) -> None:
    s2_inflight_entered = threading.Event()
    s2_abort_done = threading.Event()
    lock = threading.Lock()
    call_seq = [0]

    # 线程安全模拟模型协议翻译器：区分主对话、后台沉淀、后台压缩与 s2 协同取消窗口
    class _ThreadSafeRaceProvider:
        api = "race-mock"

        # 按上下文与 session_id 产出规范事件流，无任何全局状态竞争
        def stream(
            self,
            model: ModelProfile,
            context: Context,
            options: StreamOptions | None = None,
        ) -> Iterator[AssistantMessageEvent]:
            with lock:
                call_seq[0] += 1
                seq = call_seq[0]
            abort_sig = options.abort_signal if options is not None else None
            session_id = options.session_id if options is not None else ""

            if "后台记忆整理器" in context.system_prompt:
                reply_text = json.dumps(
                    {
                        "memories": [
                            {
                                "topic": "facts",
                                "title": "事实备忘",
                                "index_summary": "并发压测记录",
                                "operations": [{"op": "add", "text": f"并发批次记录 #{seq}。"}],
                            }
                        ]
                    },
                    ensure_ascii=False,
                )
            elif "后台会话压缩器" in context.system_prompt:
                reply_text = json.dumps({"session_summary": f"并发压缩摘要 #{seq}。"}, ensure_ascii=False)
            else:
                if session_id == "s2" and not s2_inflight_entered.is_set() and abort_sig is not None:
                    s2_inflight_entered.set()
                    if abort_sig.wait(2.0):
                        err_msg = AssistantMessage(stop_reason="aborted", error_message="s2 aborted in flight")
                        yield StreamStart(partial=AssistantMessage())
                        yield StreamError(
                            reason="aborted",
                            message=err_msg,
                            error_message="s2 aborted in flight",
                        )
                        return
                reply_text = f"[{model.model}#{seq}] ok"

            msg = AssistantMessage.from_text(
                reply_text,
                stop_reason="stop",
                usage=TokenUsage(prompt_tokens=60, cached_tokens=20, completion_tokens=10),
            )
            yield StreamStart(partial=AssistantMessage())
            yield TextStart(content_index=0, partial=AssistantMessage())
            yield TextDelta(content_index=0, text=reply_text, partial=msg)
            yield TextEnd(content_index=0, text=reply_text, partial=msg)
            yield StreamDone(reason="stop", message=msg, usage=msg.usage)

    default_registry().register(_ThreadSafeRaceProvider())
    race_models_cfg = ModelsConfig.from_dict(
        {
            "default": "m1",
            "models": {
                "m1": {
                    "api": "race-mock",
                    "base_url": "https://race.local/v1",
                    "model": "race-v1",
                    "api_key": "race-key-1",
                },
                "m2": {
                    "api": "race-mock",
                    "base_url": "https://race.local/v1",
                    "model": "race-v2",
                    "api_key": "race-key-2",
                },
            },
        }
    )
    reg = default_registry()
    initial_llm = ModelClient(profile=race_models_cfg.get_profile("m1"), registry=reg)
    app = AssistantApp(
        data_root=tmp_path / "race_data",
        config_path=REPO_ROOT / "config" / "tools.json",
        project_root=REPO_ROOT,
        llm=initial_llm,
        consolidation_policy=ConsolidationPolicy(
            max_unconsolidated_messages=4,
            idle_seconds=0.0,
            min_idle_messages=2,
            keep_recent_messages=0,
            min_batch_messages=2,
        ),
        compaction_policy=CompactionPolicy(
            max_active_messages=6,
            keep_recent_messages=2,
            min_batch_messages=2,
        ),
    )

    completed_turns = {"s1": 0, "s2": 0}
    aborted_s2 = [0]
    unexpected_errors: list[str] = []
    counts_lock = threading.Lock()
    workers_done = threading.Event()

    # 工作线程目标：持续并发调用 app.chat 并精确统计成功回合数与预期取消次数
    def _chat_worker(worker_id: int, cid: str, rounds: int) -> None:
        try:
            for idx in range(rounds):
                try:
                    res = app.chat(f"并发消息 w{worker_id}-{idx}", chat_id=cid)
                    assert res.get("reply")
                    with counts_lock:
                        completed_turns[cid] += 1
                except StreamAbortedError:
                    if cid == "s2":
                        with counts_lock:
                            aborted_s2[0] += 1
                    else:
                        unexpected_errors.append(f"s1 意外收到 StreamAbortedError: w{worker_id}-{idx}")
        except Exception as exc:  # noqa: BLE001
            unexpected_errors.append(f"worker {worker_id}({cid}) 异常: {type(exc).__name__}: {exc}")

    # 控制线程目标：交错调用 status / reset_session_prompt / flush_idle / cursor_diagnostics / abort_turn / reload_llm
    def _control_worker() -> None:
        try:
            if s2_inflight_entered.wait(timeout=5.0):
                app.abort_turn("s2", reason="控制线程中止 s2")
                s2_abort_done.set()
            step = 0
            while not workers_done.is_set():
                step += 1
                st = app.status()
                assert st["status"] == "ok"
                if step % 3 == 0:
                    app.reset_session_prompt("s1")
                elif step % 3 == 1:
                    app.flush_idle_consolidations()
                else:
                    diag = app.cursor_diagnostics("s1")
                    assert diag["chat_id"] == "s1"
                app.reload_llm(
                    model_name="m2" if step % 2 == 0 else "m1",
                    models_cfg=race_models_cfg,
                )
                app.abort_turn("s2")
                workers_done.wait(timeout=0.005)
        except Exception as exc:  # noqa: BLE001
            unexpected_errors.append(f"control 异常: {type(exc).__name__}: {exc}")

    t_s1_a = threading.Thread(target=_chat_worker, args=(1, "s1", 6), name="race-s1-a")
    t_s1_b = threading.Thread(target=_chat_worker, args=(2, "s1", 6), name="race-s1-b")
    t_s2 = threading.Thread(target=_chat_worker, args=(3, "s2", 6), name="race-s2")
    t_ctrl = threading.Thread(target=_control_worker, name="race-ctrl")

    try:
        for t in (t_s1_a, t_s1_b, t_s2, t_ctrl):
            t.start()
        for t in (t_s1_a, t_s1_b, t_s2):
            t.join(timeout=15.0)
            assert not t.is_alive(), f"工作线程 {t.name} 疑似死锁未退出"
        workers_done.set()
        t_ctrl.join(timeout=15.0)
        assert not t_ctrl.is_alive(), "控制线程疑似死锁未退出"

        assert unexpected_errors == []
        assert s2_abort_done.is_set()
        assert aborted_s2[0] >= 1

        app.wait_for_consolidation(timeout=10.0)
        app.wait_for_compaction(timeout=10.0)
        app.flush_consolidation("s1", timeout=10.0)

        assert completed_turns["s1"] == 12
        for cid in ("s1", "s2"):
            assert app.state.count_messages(cid) == completed_turns[cid] * 2
            diag = app.cursor_diagnostics(cid)
            assert int(str(diag["compacted_until_id"])) <= int(str(diag["max_message_id"]))
            assert int(str(diag["consolidated_until_id"])) <= int(str(diag["max_message_id"]))
            rows = app.state.conn.execute(
                "SELECT role FROM messages WHERE chat_id = ? ORDER BY id ASC",
                (cid,),
            ).fetchall()
            roles = [str(r["role"]) for r in rows]
            assert roles == ["user", "assistant"] * completed_turns[cid]

        tmp_leftovers = list(app.data_root.rglob(".tmp-*"))
        assert tmp_leftovers == []
        assert app.memory.memory_file.is_file()
        assert app.memory.memory_file.read_text(encoding="utf-8").startswith("# ")
    finally:
        workers_done.set()
        app.close()


# 4. 真实用户跨冷重启端到端完整旅程验证（正常沉淀冲突替换 + 中途取消回滚 + 压缩降级兜底 + /refresh 恢复 + 退出冲刷 + 冷重启查证）
def test_real_user_cross_restart_e2e_journey(tmp_path: Path) -> None:
    data_root = tmp_path / "journey_data"
    fake_now = [1000.0]
    fixed_day = date(2026, 12, 4)

    # 阶段 1–6：app1 运行时主对话、沉淀、降级与重启前收尾
    abort_ctrl = AbortController()
    turn_counter = [0]

    # 主对话模型脚本：前 4 轮正常回答，第 5 轮先调 remember_fact 写暂存行后中途取消，后续长消息与恢复后正常回答
    def _chat1_responder(_self: _ScriptedModelInvoker, ctx: Context, _opts: StreamOptions | None = None) -> object:
        turn_counter[0] += 1
        last_msg = ctx.messages[-1]
        if isinstance(last_msg, UserMessage):
            text = last_msg.content
            if "9091" in text:
                return AssistantMessage.from_text("已记录，极光服务默认端口为 9091。", usage=TokenUsage(100, 0, 15))
            if "PostgreSQL" in text:
                return AssistantMessage.from_text("收到，极光使用 PostgreSQL 存储。", usage=TokenUsage(120, 80, 15))
            if "9092" in text:
                return AssistantMessage.from_text("已更新，极光端口改为 9092。", usage=TokenUsage(150, 110, 15))
            if "只读查询路由" in text:
                return AssistantMessage.from_text("好的，极光保留只读查询路由。", usage=TokenUsage(180, 140, 15))
            if "alpha-abort-999" in text:
                return AssistantMessage(
                    blocks=(ToolCall(id="tc_abort_fact", name="remember_fact", arguments="{}"),),
                    stop_reason="toolUse",
                    usage=TokenUsage(190, 150, 10),
                )
            return AssistantMessage.from_text(
                f"已确认长上下文消息 #{turn_counter[0]}：" + ("分析日志记录。" * 240),
                usage=TokenUsage(220, 120, 40),
            )
        # 工具结果回传：确认 facts.md 已写 (turn#...) 暂存标记，随后触发协同取消流事件
        facts_now = (data_root / "memory" / "facts.md").read_text(encoding="utf-8")
        assert "(turn#" in facts_now
        assert "alpha-abort-999" in facts_now
        abort_ctrl.abort("用户中止记忆写入")
        return [
            StreamStart(partial=AssistantMessage()),
            StreamError(
                reason="aborted",
                message=AssistantMessage(stop_reason="aborted", error_message="用户中止记忆写入"),
                error_message="用户中止记忆写入",
            ),
        ]

    # 沉淀模型脚本：按待沉淀原始对话内容精准生成对应记忆操作，长上下文阶段无新事实返回空数组
    def _cons_responder(_self: _ScriptedModelInvoker, ctx: Context) -> AssistantMessage:
        prompt_text = str(ctx.messages[0].content) if isinstance(ctx.messages[0], UserMessage) else ""
        batch_text = prompt_text.split("【待沉淀的原始对话")[-1]
        if "9092" in batch_text and "9091" in batch_text:
            payload = json.dumps(
                {
                    "memories": [
                        {
                            "topic": "projects",
                            "title": "项目配置",
                            "index_summary": "极光服务与存储配置",
                            "operations": [
                                {"op": "add", "text": "极光端口为 9091，使用 PostgreSQL 存储。"},
                                {
                                    "op": "replace",
                                    "old": "9091",
                                    "new": "极光端口为 9092，使用 PostgreSQL 存储，并保留只读查询路由。",
                                },
                            ],
                        }
                    ]
                },
                ensure_ascii=False,
            )
        elif "9092" in batch_text:
            payload = json.dumps(
                {
                    "memories": [
                        {
                            "topic": "projects",
                            "title": "项目配置",
                            "index_summary": "极光服务与存储配置",
                            "operations": [
                                {
                                    "op": "replace",
                                    "old": "9091",
                                    "new": "极光端口为 9092，使用 PostgreSQL 存储，并保留只读查询路由。",
                                }
                            ],
                        }
                    ]
                },
                ensure_ascii=False,
            )
        elif "9091" in batch_text:
            payload = json.dumps(
                {
                    "memories": [
                        {
                            "topic": "projects",
                            "title": "项目配置",
                            "index_summary": "极光服务与存储配置",
                            "operations": [{"op": "add", "text": "极光端口为 9091，使用 PostgreSQL 存储。"}],
                        }
                    ]
                },
                ensure_ascii=False,
            )
        elif "18080" in batch_text:
            payload = json.dumps(
                {
                    "memories": [
                        {
                            "topic": "preferences",
                            "title": "个人偏好",
                            "index_summary": "本地测试端口偏好",
                            "operations": [{"op": "add", "text": "本地测试端口固定使用 18080。"}],
                        }
                    ]
                },
                ensure_ascii=False,
            )
        else:
            payload = json.dumps({"memories": []})
        return AssistantMessage.from_text(payload, stop_reason="stop", usage=TokenUsage(90, 20, 30))

    comp_should_fail = [False]
    comp_fail_idx = [0]

    # 压缩模型脚本：前期正常，切换故障后连续两次返回非法 JSON / 模拟上游错误以触发降级
    def _comp_responder(_self: _ScriptedModelInvoker, _ctx: Context) -> AssistantMessage:
        if comp_should_fail[0]:
            comp_fail_idx[0] += 1
            if comp_fail_idx[0] == 1:
                return AssistantMessage.from_text("NOT_VALID_JSON", stop_reason="stop")
            raise RuntimeError("HTTP 503 compactor upstream unavailable")
        return AssistantMessage.from_text(
            json.dumps({"session_summary": "正常阶段前情摘要。"}, ensure_ascii=False),
            stop_reason="stop",
        )

    chat_llm_1 = _ScriptedModelInvoker(_chat1_responder)
    cons_llm_1 = _ScriptedModelInvoker(_cons_responder)
    comp_llm_1 = _ScriptedModelInvoker(_comp_responder)

    app1 = AssistantApp(
        data_root=data_root,
        config_path=REPO_ROOT / "config" / "tools.json",
        project_root=REPO_ROOT,
        llm=chat_llm_1,
        consolidator_llm=cons_llm_1,
        compactor_llm=comp_llm_1,
        consolidation_policy=ConsolidationPolicy(
            max_unconsolidated_messages=4,
            idle_seconds=300.0,
            min_idle_messages=2,
            keep_recent_messages=0,
            min_batch_messages=2,
            max_batch_messages=24,
        ),
        compaction_policy=CompactionPolicy(
            max_active_messages=10,
            max_active_chars=10_000,
            keep_recent_messages=2,
            min_batch_messages=2,
            max_batch_messages=40,
            retry_budget=2,
        ),
        today_fn=lambda: fixed_day,
        clock=lambda: fake_now[0],
        prompt_cache_ttl_seconds=300.0,
    )

    try:
        # 2. 跑 4 轮正常热聊（9091 -> 9092），触发两轮后台沉淀且保持 prefix_breaks == 0
        app1.chat("极光服务的默认端口是 9091。", chat_id="main")
        fake_now[0] += 5.0
        r2 = app1.chat("极光使用 PostgreSQL 存储。", chat_id="main")
        assert r2["consolidation_scheduled"] is True
        app1.wait_for_consolidation(timeout=5.0)

        fake_now[0] += 5.0
        app1.chat("最新决定：极光端口改为 9092。", chat_id="main")
        fake_now[0] += 5.0
        r4 = app1.chat("另外极光保留只读查询路由。", chat_id="main")
        assert r4["consolidation_scheduled"] is True
        app1.wait_for_consolidation(timeout=5.0)

        assert app1.cache_monitor.summary(session_key="main")["prefix_breaks"] == 0
        assert app1.state.count_messages("main") == 8

        # 3. 触发 1 轮工具写暂存后中途取消：确认 StreamAbortedError、零 (turn#...) 幽灵行且 SQLite 无脏增
        with pytest.raises(StreamAbortedError):
            app1.chat("请记住临时口令：alpha-abort-999", chat_id="main", abort_signal=abort_ctrl.signal)
        facts_after_abort = (data_root / "memory" / "facts.md").read_text(encoding="utf-8")
        assert "(turn#" not in facts_after_abort
        assert "alpha-abort-999" not in facts_after_abort
        assert app1.state.count_messages("main") == 8

        # 4. 切换压缩模型为故障态并注入足够长对话，触发两次失败 -> degraded=True + 确定性降级窗口省略
        comp_should_fail[0] = True
        long_prompt_pad = "背景细节说明，" * 220
        app1.chat(f"长背景补充 1：{long_prompt_pad}", chat_id="main")
        app1.wait_for_compaction(timeout=5.0)
        comp_after_1 = app1.state.get_compaction("main")
        assert comp_after_1["retry_failures"] == 1
        assert comp_after_1["degraded"] is False

        # 推进受控时钟跨过 2s 退避冷却，再追加若干长对话触发第 2 次压缩失败并超过 24,000 字符上限
        fake_now[0] += 10.0
        for idx in range(2, 11):
            app1.chat(f"长背景补充 {idx}：{long_prompt_pad}", chat_id="main")
            app1.wait_for_compaction(timeout=5.0)
            fake_now[0] += 10.0

        comp_after_2 = app1.state.get_compaction("main")
        assert comp_after_2["retry_failures"] == 2
        assert comp_after_2["degraded"] is True
        status_snap = app1.status()
        assert float(str(status_snap["compaction"]["degraded_sessions_ratio"])) > 0.0

        # 降级状态下继续对话必须零阻塞成功，且注入确定性【确定性降级窗口省略】(raw#...)
        app1.chat("继续总结当前系统状态", chat_id="main")
        last_req_msgs = chat_llm_1.requests[-1].messages
        assert isinstance(last_req_msgs[0], UserMessage)
        assert "【确定性降级窗口省略】" in last_req_msgs[0].content
        assert "raw#" in last_req_msgs[0].content

        # 5. 执行 /refresh：清除 degraded=False 并使更新后的 MEMORY.md 对下一轮 system_prompt 可见
        refresh_msg = _handle_repl_command(app1, "/refresh", chat_id="main")
        assert refresh_msg is not None and "清空" in refresh_msg
        comp_refreshed = app1.state.get_compaction("main")
        assert comp_refreshed["degraded"] is False
        assert comp_refreshed["retry_failures"] == 0

        app1.chat("请确认更新后的系统前缀已生效", chat_id="main")
        assert "projects.md" in chat_llm_1.requests[-1].system_prompt

        # 6. 清空此前残余未沉淀消息后，再追加 1 轮低于阈值的短会话事实，验证退出前 flush_consolidation 冲刷落盘并关闭 app1
        app1.wait_for_consolidation(timeout=5.0)
        app1.flush_consolidation("main", timeout=5.0)
        r_final = app1.chat("最后补充一个个人偏好：本地测试端口固定用 18080。", chat_id="main")
        assert r_final["consolidation_scheduled"] is False
        flushed = app1.flush_consolidation("main", timeout=5.0)
        assert "main" in flushed
        assert "18080" in (data_root / "memory" / "preferences.md").read_text(encoding="utf-8")
        expected_main_count = app1.state.count_messages("main")
        assert expected_main_count == 34
    finally:
        app1.close()

    # 7. 冷重启：在同一 data_root 上全新构建 app2，核查持久化状态、归档链与真实工具检索问答
    # 冷重启问答脚本：依次调用 search_markdown 与 read_markdown 后输出 9092
    def _cold_responder(
        _self: _ScriptedModelInvoker,
        ctx: Context,
        _opts: StreamOptions | None = None,
    ) -> AssistantMessage:
        last = ctx.messages[-1]
        if isinstance(last, UserMessage):
            return AssistantMessage(
                blocks=(
                    ToolCall(
                        id="cold_search_1",
                        name="search_markdown",
                        arguments='{"query": "极光端口"}',
                    ),
                ),
                stop_reason="toolUse",
            )
        if last.tool_name == "search_markdown":
            assert "9092" in last.content
            return AssistantMessage(
                blocks=(
                    ToolCall(
                        id="cold_read_1",
                        name="read_markdown",
                        arguments='{"path": "data/memory/projects.md", "start_line": "1", "end_line": "50"}',
                    ),
                ),
                stop_reason="toolUse",
            )
        assert last.tool_name == "read_markdown"
        assert "9092" in last.content
        assert "9091" not in last.content
        return AssistantMessage.from_text("根据记忆记录，极光现在的端口是 9092。", stop_reason="stop")

    cold_llm = _ScriptedModelInvoker(_cold_responder)
    app2 = AssistantApp(
        data_root=data_root,
        config_path=REPO_ROOT / "config" / "tools.json",
        project_root=REPO_ROOT,
        llm=cold_llm,
        auto_consolidate=False,
        auto_compact=False,
        today_fn=lambda: fixed_day,
    )
    try:
        assert app2.state.count_messages("main") == expected_main_count

        projects_active = (data_root / "memory" / "projects.md").read_text(encoding="utf-8")
        assert "[v2]" in projects_active
        assert "(supersedes: projects.md@v1)" in projects_active
        assert "9092" in projects_active
        assert "9091" not in projects_active

        archive_file = data_root / "memory" / "archive" / "2026-12.md"
        assert archive_file.is_file()
        archive_text = archive_file.read_text(encoding="utf-8")
        assert "superseded_by: projects.md@v2" in archive_text
        assert "9091" in archive_text

        cold_res = app2.chat("极光现在端口是多少？", chat_id="cold-followup")
        assert "9092" in str(cold_res["reply"])
        assert "9091" not in str(cold_res["reply"])
        raw_tool_calls = cold_res["tool_calls"]
        assert isinstance(raw_tool_calls, list)
        called_tools = [str(step["tool"]) for step in raw_tool_calls]
        assert called_tools == ["search_markdown", "read_markdown"]
    finally:
        app2.close()
