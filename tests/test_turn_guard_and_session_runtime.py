"""TurnGuard、SessionRuntime 与 linear_search 独立单测及固定种子并发/性质 Fuzz 套件。"""
from __future__ import annotations

import json
import math
import random
import threading
from collections.abc import Iterator, Sequence
from datetime import date

import pytest

from personal_assistant.ai import (
    AbortController,
    AssistantMessage,
    AssistantMessageEvent,
    Context,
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
)
from personal_assistant.assistant.linear_search import (
    extract_linear_terms,
    score_markdown_file,
)
from personal_assistant.assistant.session_runtime import (
    DEFAULT_MAX_SESSION_LOCKS,
    SessionRuntime,
)
from personal_assistant.assistant.turn_guard import (
    GuardedTurnLLM,
    TurnBudgetExceeded,
    canonical_tool_args,
)

SEED = 20261204


# 测试用可注入单调时钟：支持手动推进时间，避免依赖真实 sleep
class FakeMonotonicClock:
    # 初始化起始单调时间戳
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    # 返回当前模拟单调时间
    def __call__(self) -> float:
        return self.now

    # 将模拟单调时间向前推进指定秒数
    def advance(self, delta: float) -> float:
        self.now += delta
        return self.now


# 支持观测 close() 生命周期的可控流式事件迭代器
class ClosableEventIter:
    # 保存预设事件序列与每次产出前的可选回调钩子
    def __init__(
        self,
        events: Sequence[AssistantMessageEvent],
        *,
        on_step: dict[int, object] | None = None,
    ) -> None:
        self._events = list(events)
        self._index = 0
        self._on_step = on_step or {}
        self.closed = False

    # 返回迭代器自身
    def __iter__(self) -> "ClosableEventIter":
        return self

    # 逐条产出事件并在命中回调点时触发预设动作（如流中途触发取消）
    def __next__(self) -> AssistantMessageEvent:
        if self.closed or self._index >= len(self._events):
            raise StopIteration
        hook = self._on_step.get(self._index)
        if callable(hook):
            hook()
        item = self._events[self._index]
        self._index += 1
        return item

    # 标记迭代器已被外部关闭
    def close(self) -> None:
        self.closed = True


# 脱离 AssistantApp 的可控底层模型桩：按脚本队列返回流式事件并记录调用与关闭状态
class ScriptedModelInvoker:
    # 初始化响应工厂列表、调用记录与最近一次 TokenUsage
    def __init__(self, scripts: Sequence[object]) -> None:
        self._scripts = list(scripts)
        self.calls: list[tuple[Context, StreamOptions | None]] = []
        self.created_iters: list[ClosableEventIter] = []
        self.last_usage: TokenUsage | None = None

    # 返回下一段可控流式事件迭代器
    def stream(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> Iterator[AssistantMessageEvent]:
        idx = len(self.calls)
        self.calls.append((context, options))
        if idx >= len(self._scripts):
            raise AssertionError(f"底层模型桩收到预期外调用 #{idx + 1}")
        entry = self._scripts[idx]
        if callable(entry):
            result = entry(context, options, self)
            if isinstance(result, ClosableEventIter):
                self.created_iters.append(result)
                return result
            it = ClosableEventIter(result)
            self.created_iters.append(it)
            return it
        it = ClosableEventIter(entry)  # type: ignore[arg-type]
        self.created_iters.append(it)
        return it

    # 仅满足 ModelInvoker 协议占位，GuardedTurnLLM.complete() 应直接消费 stream()
    def complete(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AssistantMessage:
        raise AssertionError("GuardedTurnLLM.complete 不应跳过 stream() 直接调用 inner.complete()")


# 构造最小可用的测试 Context
def _sample_context(prompt: str = "ping") -> Context:
    return Context(messages=(UserMessage(prompt),))


# 构造带可选文本、工具调用与用量的标准流式事件序列
def _normal_events(
    text: str = "ok",
    *,
    usage: TokenUsage | None = None,
    done_usage: TokenUsage | None = None,
    reason: str = "stop",
    tool_calls: tuple[ToolCall, ...] = (),
    ttft_ms: float | None = 5.0,
    latency_ms: float = 12.0,
) -> list[AssistantMessageEvent]:
    blocks: list[object] = []
    if text:
        blocks.append(TextBlock(text=text))
    blocks.extend(tool_calls)
    msg = AssistantMessage(
        blocks=tuple(blocks),  # type: ignore[arg-type]
        stop_reason=reason,  # type: ignore[arg-type]
        usage=usage or done_usage,
    )
    events: list[AssistantMessageEvent] = [StreamStart(partial=AssistantMessage())]
    if text:
        events.extend(
            [
                TextStart(content_index=0, partial=AssistantMessage()),
                TextDelta(content_index=0, text=text, partial=msg),
                TextEnd(content_index=0, text=text, partial=msg),
            ]
        )
    events.append(
        StreamDone(
            reason=reason,  # type: ignore[arg-type]
            message=msg,
            usage=done_usage,
            ttft_ms=ttft_ms,
            latency_ms=latency_ms,
        )
    )
    return events


# ============================================================================
# Block 1: GuardedTurnLLM 独立单测与固定种子 Fuzz（seed=20261204）
# ============================================================================


# 验证 GuardedTurnLLM 构造器严格拒绝非法预算参数与非可调用时钟
def test_guarded_turn_llm_rejects_invalid_constructor_args() -> None:
    inner = ScriptedModelInvoker([])
    for bad_int in (0, -1, True, False, 1.5, "2", None):
        with pytest.raises(ValueError, match="max_steps"):
            GuardedTurnLLM(
                inner,
                max_steps=bad_int,  # type: ignore[arg-type]
                max_tokens=100,
                max_seconds=10.0,
                max_repeated_tool_calls=2,
            )
        with pytest.raises(ValueError, match="max_tokens"):
            GuardedTurnLLM(
                inner,
                max_steps=2,
                max_tokens=bad_int,  # type: ignore[arg-type]
                max_seconds=10.0,
                max_repeated_tool_calls=2,
            )
        with pytest.raises(ValueError, match="max_repeated_tool_calls"):
            GuardedTurnLLM(
                inner,
                max_steps=2,
                max_tokens=100,
                max_seconds=10.0,
                max_repeated_tool_calls=bad_int,  # type: ignore[arg-type]
            )

    for bad_sec in (-0.01, math.nan, math.inf, -math.inf, True, False, "1.0", None):
        with pytest.raises(ValueError, match="max_seconds"):
            GuardedTurnLLM(
                inner,
                max_steps=2,
                max_tokens=100,
                max_seconds=bad_sec,  # type: ignore[arg-type]
                max_repeated_tool_calls=2,
            )

    for bad_clock in (None, 123, "clock"):
        with pytest.raises(TypeError, match="clock"):
            GuardedTurnLLM(
                inner,
                max_steps=2,
                max_tokens=100,
                max_seconds=0.0,
                max_repeated_tool_calls=2,
                clock=bad_clock,  # type: ignore[arg-type]
            )

    # max_seconds=0.0 属于合法非负有限数字
    valid = GuardedTurnLLM(
        inner,
        max_steps=1,
        max_tokens=1,
        max_seconds=0.0,
        max_repeated_tool_calls=1,
        clock=FakeMonotonicClock(),
    )
    assert valid.steps == 0
    assert valid.peak_prompt_tokens is None


# 验证 canonical_tool_args 的 JSON 键序规范化、空参数兜底与非法 JSON 空白折叠
def test_canonical_tool_args_normalization() -> None:
    assert canonical_tool_args("") == "{}"
    assert canonical_tool_args("   \t\n ") == "{}"
    assert canonical_tool_args('{"b": 2, "a": {"d": 4, "c": "中文"}}') == (
        '{"a":{"c":"中文","d":4},"b":2}'
    )
    assert canonical_tool_args('{"a":1, "b":2}') == canonical_tool_args('{\n  "b": 2,\n  "a": 1\n}')
    assert canonical_tool_args('  {broken   json:\t"x" \n y}  ') == '{broken json: "x" y}'


# 验证 GuardedTurnLLM 的全部 5 种预算熔断分支（max_steps / max_seconds / max_tokens / repeated / truncated）
def test_guarded_turn_llm_all_five_breach_branches() -> None:
    # 1. max_steps 熔断
    clock1 = FakeMonotonicClock()
    inv1 = ScriptedModelInvoker([_normal_events("s1"), _normal_events("s2")])
    g1 = GuardedTurnLLM(
        inv1,
        max_steps=2,
        max_tokens=1000,
        max_seconds=60.0,
        max_repeated_tool_calls=5,
        clock=clock1,
    )
    assert g1.complete(_sample_context("1")).text == "s1"
    assert g1.complete(_sample_context("2")).text == "s2"
    ev1 = list(g1.stream(_sample_context("3")))
    assert len(inv1.calls) == 2
    assert isinstance(g1.breach, TurnBudgetExceeded)
    assert g1.breach.kind == "max_steps"
    assert [type(e) for e in ev1] == [StreamStart, TextStart, TextDelta, TextEnd, StreamDone]
    assert isinstance(ev1[-1], StreamDone) and ev1[-1].reason == "stop"
    assert not ev1[-1].message.tool_calls
    assert "max_steps" not in ev1[-1].message.text and "推理步数达到上限 2" in ev1[-1].message.text

    # 2. max_seconds 熔断（可注入单调时钟：恰好相等放行，超出即熔断）
    clock2 = FakeMonotonicClock(start=50.0)
    inv2 = ScriptedModelInvoker([_normal_events("within-limit")])
    g2 = GuardedTurnLLM(
        inv2,
        max_steps=5,
        max_tokens=1000,
        max_seconds=5.0,
        max_repeated_tool_calls=5,
        clock=clock2,
    )
    clock2.advance(5.0)
    assert g2.complete(_sample_context()).text == "within-limit"
    clock2.advance(0.001)
    fallback2 = g2.complete(_sample_context())
    assert len(inv2.calls) == 1
    assert g2.breach is not None and g2.breach.kind == "max_seconds"
    assert "5s" in fallback2.text

    # 3. max_tokens 熔断（累计 > 上限后在下一次调用前拦截）
    clock3 = FakeMonotonicClock()
    inv3 = ScriptedModelInvoker(
        [
            _normal_events("u1", done_usage=TokenUsage(prompt_tokens=60, completion_tokens=40)),
            _normal_events("u2", done_usage=TokenUsage(prompt_tokens=1, completion_tokens=0)),
        ]
    )
    g3 = GuardedTurnLLM(
        inv3,
        max_steps=5,
        max_tokens=100,
        max_seconds=60.0,
        max_repeated_tool_calls=5,
        clock=clock3,
    )
    assert g3.complete(_sample_context()).text == "u1"
    assert g3.total_tokens == 100
    assert g3.complete(_sample_context()).text == "u2"
    assert g3.total_tokens == 101
    fallback3 = g3.complete(_sample_context())
    assert len(inv3.calls) == 2
    assert g3.breach is not None and g3.breach.kind == "max_tokens"
    assert "100" in fallback3.text

    # 4. repeated_tool_calls 熔断（含 JSON 键序规范化与非法 JSON 空白折叠，以及中间切换工具重置计数）
    clock4 = FakeMonotonicClock()
    inv4 = ScriptedModelInvoker([_normal_events("before-reset"), _normal_events("after-reset")])
    g4 = GuardedTurnLLM(
        inv4,
        max_steps=10,
        max_tokens=1000,
        max_seconds=60.0,
        max_repeated_tool_calls=3,
        clock=clock4,
    )
    g4.observe_tool_call("read_file", '{"b": 2, "a": 1}')
    g4.observe_tool_call("read_file", '{"a":1,"b":2}')
    assert g4.repeat_streak == 2
    assert g4.complete(_sample_context()).text == "before-reset"
    g4.observe_tool_call("list_files", "{}")
    assert g4.repeat_streak == 1
    g4.observe_tool_call("bash", '  {bad   json\narg: 1} ')
    g4.observe_tool_call("bash", '{bad json arg: 1}')
    assert g4.repeat_streak == 2
    assert g4.complete(_sample_context()).text == "after-reset"
    g4.observe_tool_call("bash", '\t{bad  json\targ:   1}\n')
    assert g4.repeat_streak == 3
    fallback4 = g4.complete(_sample_context())
    assert len(inv4.calls) == 2
    assert g4.breach is not None and g4.breach.kind == "repeated_tool_calls"
    assert "bash" in fallback4.text

    # 5. truncated_tool_calls 熔断（包括流结束时就地截断转化，以及后续调用入口再次拦截，且无 tool_calls 的 length 不误判）
    clock5 = FakeMonotonicClock()
    trunc_usage = TokenUsage(prompt_tokens=45, completion_tokens=15)
    inv5 = ScriptedModelInvoker(
        [
            _normal_events("len-text-only", reason="length", tool_calls=()),
            _normal_events(
                "partial",
                reason="length",
                tool_calls=(ToolCall(id="tc-1", name="bash", arguments='{"cmd": "ls'),),
                done_usage=trunc_usage,
                ttft_ms=11.0,
                latency_ms=22.0,
            ),
        ]
    )
    g5 = GuardedTurnLLM(
        inv5,
        max_steps=5,
        max_tokens=1000,
        max_seconds=60.0,
        max_repeated_tool_calls=5,
        clock=clock5,
    )
    assert g5.complete(_sample_context()).text == "len-text-only"
    assert not g5.truncated_tool_call

    ev5 = list(g5.stream(_sample_context()))
    assert g5.truncated_tool_call is True
    assert g5.breach is not None and g5.breach.kind == "truncated_tool_calls"
    done5 = ev5[-1]
    assert isinstance(done5, StreamDone)
    assert done5.reason == "stop"
    assert done5.usage == trunc_usage
    assert done5.ttft_ms == 11.0
    assert done5.latency_ms == 22.0
    assert not done5.message.tool_calls
    assert "不完整" in done5.message.text

    # 后续入口再次调用 stream() 应直接在 _check_budget() 命中 truncated_tool_calls 且不再调 inner
    ev5_again = list(g5.stream(_sample_context()))
    assert len(inv5.calls) == 2
    assert isinstance(ev5_again[-1], StreamDone)
    assert ev5_again[-1].reason == "stop"


# 验证协同取消优先于全部预算熔断，且流中途取消立即终止并关闭底层迭代器
def test_guarded_turn_llm_abort_priority_and_midstream_close() -> None:
    clock = FakeMonotonicClock()
    controller_pre = AbortController()
    controller_pre.abort("用户提前取消")

    # 提前消费完步数/时间/重复/截断条件，验证入口仍优先响应 AbortSignal
    inv = ScriptedModelInvoker(
        [
            lambda ctx, opts, owner: ClosableEventIter(
                _normal_events("mid-1") + [_normal_events("mid-2")[-1]],
                on_step={1: lambda: mid_controller.abort("流中途取消")},
            )
        ]
    )
    guard = GuardedTurnLLM(
        inv,
        max_steps=1,
        max_tokens=1,
        max_seconds=1.0,
        max_repeated_tool_calls=1,
        clock=clock,
    )
    mid_controller = AbortController()
    # 先测试流中途取消：第 0 步正常消费，第 1 步回调触发 mid_controller.abort
    mid_events = list(guard.stream(_sample_context(), StreamOptions(abort_signal=mid_controller.signal)))
    assert isinstance(mid_events[0], StreamStart)
    assert isinstance(mid_events[-1], StreamError)
    assert mid_events[-1].reason == "aborted"
    assert mid_events[-1].error_message == "流中途取消"
    assert guard.last_usage is None
    assert inv.created_iters[0].closed is True

    # 此时 guard.steps == 1 == max_steps 且时钟超限、重复调用超限，但前置取消必须优先于预算熔断
    clock.advance(99.0)
    guard.observe_tool_call("x", "{}")
    guard.truncated_tool_call = True
    pre_events = list(
        guard.stream(_sample_context(), StreamOptions(abort_signal=controller_pre.signal))
    )
    assert len(pre_events) == 1
    assert isinstance(pre_events[0], StreamError)
    assert pre_events[0].reason == "aborted"
    assert pre_events[0].error_message == "用户提前取消"
    assert guard.breach is None
    assert len(inv.calls) == 1

    # 空 reason 取消时应使用默认错误消息
    empty_reason_ctrl = AbortController()
    empty_reason_ctrl.abort("")
    with pytest.raises(StreamAbortedError, match="请求已取消"):
        guard.complete(_sample_context(), StreamOptions(abort_signal=empty_reason_ctrl.signal))


# 验证 complete() 全部结束分支与 peak_prompt_tokens 单调非减追踪（含 inner.last_usage 回退）
def test_guarded_turn_llm_complete_branches_and_peak_prompt_tokens() -> None:
    clock = FakeMonotonicClock()
    fallback_usage = TokenUsage(prompt_tokens=120, completion_tokens=10)

    # 构造返回 inner.last_usage 的回调脚本
    def _with_inner_last_usage(
        context: Context,
        options: StreamOptions | None,
        owner: ScriptedModelInvoker,
    ) -> list[AssistantMessageEvent]:
        del context, options
        owner.last_usage = fallback_usage
        return _normal_events("step2", done_usage=None)

    inv = ScriptedModelInvoker(
        [
            _normal_events("step1", done_usage=TokenUsage(prompt_tokens=0, completion_tokens=5)),
            _with_inner_last_usage,
            _normal_events("step3", done_usage=TokenUsage(prompt_tokens=80, completion_tokens=20)),
            _normal_events("step4", done_usage=TokenUsage(prompt_tokens=300, completion_tokens=30)),
            _normal_events("step5", done_usage=None),
            [
                StreamStart(partial=AssistantMessage()),
                StreamError(
                    reason="aborted",
                    message=AssistantMessage(stop_reason="aborted", error_message="上游中止"),
                    error_message="上游中止",
                ),
            ],
            [
                StreamStart(partial=AssistantMessage()),
                StreamError(
                    reason="error",
                    message=AssistantMessage(stop_reason="error", error_message="502 Bad Gateway"),
                    error_message="502 Bad Gateway",
                ),
            ],
            [StreamStart(partial=AssistantMessage())],
        ]
    )
    guard = GuardedTurnLLM(
        inv,
        max_steps=10,
        max_tokens=10000,
        max_seconds=60.0,
        max_repeated_tool_calls=5,
        clock=clock,
    )

    assert guard.complete(_sample_context()).text == "step1"
    assert guard.peak_prompt_tokens is None
    assert guard.total_tokens == 5

    assert guard.complete(_sample_context()).text == "step2"
    assert guard.peak_prompt_tokens == 120
    assert guard.last_usage == fallback_usage
    assert guard.total_tokens == 135

    inv.last_usage = None
    assert guard.complete(_sample_context()).text == "step3"
    assert guard.peak_prompt_tokens == 120
    assert guard.total_tokens == 235

    assert guard.complete(_sample_context()).text == "step4"
    assert guard.peak_prompt_tokens == 300
    assert guard.total_tokens == 565

    assert guard.complete(_sample_context()).text == "step5"
    assert guard.peak_prompt_tokens == 300
    assert guard.last_usage is None
    assert guard.total_tokens == 565

    with pytest.raises(StreamAbortedError, match="上游中止"):
        guard.complete(_sample_context())
    assert guard.last_usage is None
    assert inv.created_iters[-1].closed is True

    with pytest.raises(RuntimeError, match="502 Bad Gateway"):
        guard.complete(_sample_context())
    assert guard.last_usage is None
    assert inv.created_iters[-1].closed is True

    with pytest.raises(RuntimeError, match="未收到 StreamDone 事件"):
        guard.complete(_sample_context())
    assert inv.created_iters[-1].closed is True


# 100 组固定种子随机事件序列性质 Fuzz（seed=20261204），校验步数、Token、连续重复与峰值不变量
def test_guarded_turn_llm_property_fuzz_100_sequences() -> None:
    rng = random.Random(SEED)
    tool_names = ("read_file", "bash", "search_markdown")
    arg_variants = (
        '{"a": 1, "b": 2}',
        '{"b": 2, "a": 1}',
        '{"path": "notes.md"}',
        "  {broken   json\n1} ",
        "{broken json 1}",
        "",
    )

    for _ in range(100):
        max_steps = rng.randint(1, 6)
        max_tokens = rng.randint(20, 400)
        max_seconds = round(rng.uniform(0.5, 8.0), 2)
        max_repeated = rng.randint(1, 4)
        clock = FakeMonotonicClock(start=rng.uniform(0.0, 100.0))
        started_at = clock.now

        # 影子状态变量：独立追踪期望步数、Token、峰值与重复签名
        expected_steps = 0
        expected_tokens = 0
        expected_peak: int | None = None
        expected_last_sig: tuple[str, str] | None = None
        expected_streak = 0
        expected_truncated = False

        # 动态响应队列由每次随机步骤提前注入
        pending_scripts: list[object] = []
        inv = ScriptedModelInvoker(pending_scripts)
        guard = GuardedTurnLLM(
            inv,
            max_steps=max_steps,
            max_tokens=max_tokens,
            max_seconds=max_seconds,
            max_repeated_tool_calls=max_repeated,
            clock=clock,
        )

        # 生成当前步的底层流式响应并同步计算影子期望
        def _run_random_step() -> None:
            nonlocal expected_steps, expected_tokens, expected_peak, expected_truncated
            inv.last_usage = None
            clock.advance(round(rng.uniform(0.0, 2.2), 3))
            if rng.random() < 0.45:
                t_name = rng.choice(tool_names)
                raw_args = rng.choice(arg_variants)
                guard.observe_tool_call(t_name, raw_args)
                sig = (t_name, canonical_tool_args(raw_args))
                nonlocal expected_last_sig, expected_streak
                if sig == expected_last_sig:
                    expected_streak += 1
                else:
                    expected_last_sig = sig
                    expected_streak = 1

            will_pre_abort = rng.random() < 0.15
            ctrl = AbortController()
            if will_pre_abort:
                ctrl.abort("fuzz-pre-abort")
            opts = StreamOptions(abort_signal=ctrl.signal) if rng.random() < 0.5 or will_pre_abort else None

            budget_would_breach = (
                expected_steps >= max_steps
                or (clock.now - started_at) > max_seconds
                or expected_tokens > max_tokens
                or expected_truncated
                or (expected_streak >= max_repeated and expected_last_sig is not None)
            )

            mode = rng.choice(("normal", "inner_usage", "trunc_tool", "stream_error", "mid_abort"))
            usage_obj = (
                TokenUsage(
                    prompt_tokens=rng.choice((0, 5, 25, 90, 150)),
                    completion_tokens=rng.randint(0, 40),
                )
                if rng.random() < 0.85
                else None
            )

            if not will_pre_abort and not budget_would_breach:
                if mode == "stream_error":
                    events: list[AssistantMessageEvent] = [
                        StreamStart(partial=AssistantMessage()),
                        StreamError(
                            reason="error",
                            message=AssistantMessage(stop_reason="error", error_message="fuzz-err"),
                            error_message="fuzz-err",
                        ),
                    ]
                    pending_scripts.append(events)
                elif mode == "trunc_tool":
                    events = _normal_events(
                        "partial",
                        reason="length",
                        tool_calls=(ToolCall(id="id1", name="bash", arguments='{"cmd":'),),
                        done_usage=usage_obj,
                    )
                    pending_scripts.append(events)
                elif mode == "inner_usage":
                    # 通过脚本闭包把用量挂到 inner.last_usage 上
                    def _make_inner_usage(
                        ctx: Context,
                        op: StreamOptions | None,
                        owner: ScriptedModelInvoker,
                        u: TokenUsage | None = usage_obj,
                    ) -> list[AssistantMessageEvent]:
                        del ctx, op
                        owner.last_usage = u
                        return _normal_events("ok", done_usage=None)

                    pending_scripts.append(_make_inner_usage)
                elif mode == "mid_abort" and opts is not None:
                    raw_ev = _normal_events("mid", done_usage=usage_obj)
                    pending_scripts.append(
                        lambda ctx, op, owner, evs=raw_ev, c=ctrl: ClosableEventIter(
                            evs, on_step={1: lambda: c.abort("fuzz-mid-abort")}
                        )
                    )
                else:
                    pending_scripts.append(_normal_events("ok", done_usage=usage_obj))

            inv._scripts = pending_scripts
            inner_calls_before = len(inv.calls)
            prev_peak = guard.peak_prompt_tokens
            collected = list(guard.stream(_sample_context(), opts))

            if will_pre_abort:
                assert len(inv.calls) == inner_calls_before
                assert [type(e) for e in collected] == [StreamError]
                assert isinstance(collected[0], StreamError) and collected[0].reason == "aborted"
            elif budget_would_breach:
                assert len(inv.calls) == inner_calls_before
                assert guard.breach is not None
                assert [type(e) for e in collected] == [
                    StreamStart,
                    TextStart,
                    TextDelta,
                    TextEnd,
                    StreamDone,
                ]
                assert isinstance(collected[-1], StreamDone) and collected[-1].reason == "stop"
            else:
                assert len(inv.calls) == inner_calls_before + 1
                expected_steps += 1
                if mode == "stream_error":
                    assert isinstance(collected[-1], StreamError)
                    assert guard.last_usage is None
                elif mode == "mid_abort" and opts is not None:
                    assert isinstance(collected[-1], StreamError) and collected[-1].reason == "aborted"
                    assert guard.last_usage is None
                else:
                    if isinstance(usage_obj, TokenUsage):
                        p = max(0, usage_obj.prompt_tokens)
                        c_tok = max(0, usage_obj.completion_tokens)
                        expected_tokens += p + c_tok
                        if p > 0 and (expected_peak is None or p > expected_peak):
                            expected_peak = p
                    if mode == "trunc_tool":
                        expected_truncated = True
                        assert guard.breach is not None and guard.breach.kind == "truncated_tool_calls"
                    assert isinstance(collected[-1], StreamDone) and collected[-1].reason == "stop"

            assert guard.steps == expected_steps
            assert guard.steps <= max_steps
            assert guard.total_tokens == expected_tokens
            assert guard.peak_prompt_tokens == expected_peak
            if prev_peak is not None:
                assert guard.peak_prompt_tokens is not None and guard.peak_prompt_tokens >= prev_peak
            assert guard.repeat_streak == expected_streak
            assert guard.last_tool_sig == expected_last_sig
            assert guard.truncated_tool_call == expected_truncated

        for _step in range(12):
            _run_random_step()


# ============================================================================
# Block 2: SessionRuntime 独立单测与固定种子并发交错/影子模型差分（seed=20261204）
# ============================================================================


# 验证 SessionRuntime 构造参数校验与初始空状态不变式
def test_session_runtime_init_validation_and_empty_invariants() -> None:
    assert DEFAULT_MAX_SESSION_LOCKS == 256
    for bad in (0, -1, True, False, 1.5, "3", None):
        with pytest.raises(ValueError, match="max_locks"):
            SessionRuntime(max_locks=bad)  # type: ignore[arg-type]

    runtime = SessionRuntime(max_locks=4)
    assert runtime.lock_count() == 0
    assert runtime.ref_count("missing") == 0
    assert runtime.active_abort_count() == 0
    runtime.verify_invariants()


# 用 threading.Event 确定性验证同会话互斥与跨会话并行（无任何 sleep）
def test_session_runtime_same_session_mutex_and_cross_session_parallel() -> None:
    runtime = SessionRuntime(max_locks=4)
    state_lock = threading.Lock()
    active_same = 0
    max_active_same = 0
    trace: list[str] = []

    s1_first_entered = threading.Event()
    release_s1_first = threading.Event()
    s1_second_queued = threading.Event()
    s1_second_entered = threading.Event()
    s2_entered = threading.Event()
    release_s2 = threading.Event()
    errors: list[BaseException] = []

    # 第 1 个 s1 会话线程：进锁后等待主线程放行
    def _worker_s1_first() -> None:
        nonlocal active_same, max_active_same
        try:
            with runtime.turn_lock("s1"):
                with state_lock:
                    active_same += 1
                    max_active_same = max(max_active_same, active_same)
                    trace.append("s1-first-enter")
                s1_first_entered.set()
                assert release_s1_first.wait(timeout=3.0)
                with state_lock:
                    trace.append("s1-first-exit")
                    active_same -= 1
        except BaseException as exc:
            errors.append(exc)

    # 第 2 个同会话 s1 线程：必须等到第 1 个释放锁后才能进入
    def _worker_s1_second() -> None:
        nonlocal active_same, max_active_same
        try:
            s1_second_queued.set()
            with runtime.turn_lock("s1"):
                with state_lock:
                    active_same += 1
                    max_active_same = max(max_active_same, active_same)
                    trace.append("s1-second-enter")
                s1_second_entered.set()
                with state_lock:
                    trace.append("s1-second-exit")
                    active_same -= 1
        except BaseException as exc:
            errors.append(exc)

    # 跨会话 s2 线程：在 s1 仍持锁期间必须能立即并行进入
    def _worker_s2() -> None:
        try:
            with runtime.turn_lock("s2"):
                s2_entered.set()
                assert release_s2.wait(timeout=3.0)
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_worker_s1_first)
    t2 = threading.Thread(target=_worker_s1_second)
    t3 = threading.Thread(target=_worker_s2)

    t1.start()
    assert s1_first_entered.wait(timeout=3.0)

    t2.start()
    t3.start()
    assert s1_second_queued.wait(timeout=3.0)
    # s2 能在 s1 被持有时直接进入，证明跨会话完全并行
    assert s2_entered.wait(timeout=3.0)
    assert not s1_second_entered.is_set()
    assert runtime.ref_count("s1") >= 1
    assert runtime.ref_count("s2") == 1
    runtime.verify_invariants()

    release_s2.set()
    t3.join(timeout=3.0)
    assert not t3.is_alive()

    # 再次确认在释放 s1 前，t2 仍未进入临界区
    assert not s1_second_entered.is_set()
    release_s1_first.set()
    assert s1_second_entered.wait(timeout=3.0)

    t1.join(timeout=3.0)
    t2.join(timeout=3.0)
    assert not t1.is_alive() and not t2.is_alive()
    assert not errors
    assert max_active_same == 1
    assert trace == ["s1-first-enter", "s1-first-exit", "s1-second-enter", "s1-second-exit"]
    assert runtime.ref_count("s1") == 0
    assert runtime.ref_count("s2") == 0
    runtime.verify_invariants()


# 验证 acquire() 阻塞期间抛异常/中断与锁内异常均不泄漏引用计数也不误释放锁
def test_session_runtime_acquire_interrupt_and_body_exception_safety() -> None:
    runtime = SessionRuntime(max_locks=2)

    # 模拟 acquire() 期间抛出 KeyboardInterrupt 的锁替身
    class InterruptOnAcquireLock:
        # 初始化释放标记
        def __init__(self, exc: BaseException) -> None:
            self._exc = exc
            self.released = False

        # 在 acquire 阶段直接抛出预设异常
        def acquire(self) -> bool:
            raise self._exc

        # 记录是否被误调用 release
        def release(self) -> None:
            self.released = True

    fake_kb = InterruptOnAcquireLock(KeyboardInterrupt("ctrl-c"))
    runtime._locks["k-int"] = (fake_kb, 0)  # type: ignore[assignment]
    with pytest.raises(KeyboardInterrupt, match="ctrl-c"):
        with runtime.turn_lock("k-int"):
            pass
    assert fake_kb.released is False
    assert runtime.ref_count("k-int") == 0
    runtime.verify_invariants()

    fake_rt = InterruptOnAcquireLock(RuntimeError("acquire-fail"))
    runtime._locks["k-err"] = (fake_rt, 0)  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="acquire-fail"):
        with runtime.turn_lock("k-err"):
            pass
    assert fake_rt.released is False
    assert runtime.ref_count("k-err") == 0

    # 换回真实 Lock 后，验证锁体内部抛异常时正常释放底层锁且引用计数归零
    runtime._locks["k-body"] = (threading.Lock(), 0)
    with pytest.raises(ValueError, match="body-boom"):
        with runtime.turn_lock("k-body"):
            assert runtime.ref_count("k-body") == 1
            raise ValueError("body-boom")
    assert runtime.ref_count("k-body") == 0
    # 再次获取不应死锁
    with runtime.turn_lock("k-body"):
        assert runtime.ref_count("k-body") == 1
    assert runtime.ref_count("k-body") == 0
    runtime.verify_invariants()


# 验证 register_abort / unregister_abort 按对象身份防误删新回合句柄及 abort_all() 精确计数
def test_session_runtime_abort_identity_and_abort_all() -> None:
    runtime = SessionRuntime(max_locks=4)
    old_ctrl = AbortController()
    new_ctrl = AbortController()

    assert runtime.abort("missing") is False
    assert runtime.abort_all("no-active") == 0

    runtime.register_abort("c1", old_ctrl)
    assert runtime.active_abort_count() == 1
    # 新回合覆盖登记后，旧回合清理绝不能误删 new_ctrl
    runtime.register_abort("c1", new_ctrl)
    assert runtime.active_abort_count() == 1
    runtime.unregister_abort("c1", old_ctrl)
    assert runtime.active_abort_count() == 1

    assert runtime.abort("c1", "停止新回合") is True
    assert old_ctrl.signal.aborted is False
    assert new_ctrl.signal.aborted is True
    assert new_ctrl.signal.reason == "停止新回合"
    # 重复触发同一在途控制器应幂等返回 False
    assert runtime.abort("c1", "重复") is False

    runtime.unregister_abort("c1", new_ctrl)
    assert runtime.active_abort_count() == 0

    # 测试 abort_all 仅统计本次新触发中止的数量（已中止的控制器不重复计入）
    c_a = AbortController()
    c_b = AbortController()
    c_already = AbortController()
    c_already.abort("already")
    runtime.register_abort("a", c_a)
    runtime.register_abort("b", c_b)
    runtime.register_abort("done", c_already)
    assert runtime.abort_all("系统关闭") == 2
    assert c_a.signal.aborted and c_a.signal.reason == "系统关闭"
    assert c_b.signal.aborted and c_b.signal.reason == "系统关闭"
    assert c_already.signal.reason == "already"
    assert runtime.abort_all("再次关闭") == 0
    runtime.verify_invariants()


# 验证锁表满载超越 max_locks 时的空闲淘汰边界与 verify_invariants() 异常检测能力
def test_session_runtime_eviction_and_invariant_checks() -> None:
    runtime = SessionRuntime(max_locks=2)
    entered_ab = threading.Barrier(3, timeout=3.0)
    release_ab = threading.Event()
    errors: list[BaseException] = []

    # 在子线程持有一个活跃锁直至主线程释放
    def _hold(cid: str) -> None:
        try:
            with runtime.turn_lock(cid):
                entered_ab.wait()
                assert release_ab.wait(timeout=3.0)
        except BaseException as exc:
            errors.append(exc)

    ta = threading.Thread(target=_hold, args=("a",))
    tb = threading.Thread(target=_hold, args=("b",))
    ta.start()
    tb.start()
    entered_ab.wait()

    # 2 个活跃锁已满时第 3 个会话进入，暂不淘汰活跃锁但退出时立即回收空闲条目
    with runtime.turn_lock("c"):
        assert runtime.lock_count() == 3
        runtime.verify_invariants()
    assert runtime.lock_count() == 2

    release_ab.set()
    ta.join(timeout=3.0)
    tb.join(timeout=3.0)
    assert not errors
    with runtime.turn_lock("d"):
        pass
    assert runtime.lock_count() == 2
    runtime.verify_invariants()

    # 在隔离实例上验证 verify_invariants() 能精确捕获各类状态破坏
    bad_key = SessionRuntime(max_locks=2)
    bad_key._locks[123] = (threading.Lock(), 0)  # type: ignore[index]
    with pytest.raises(AssertionError, match="会话键类型非法"):
        bad_key.verify_invariants()

    bad_lock = SessionRuntime(max_locks=2)
    bad_lock._locks["x"] = ("not-a-lock", 0)  # type: ignore[assignment]
    with pytest.raises(AssertionError, match="缺少 acquire/release"):
        bad_lock.verify_invariants()

    bad_refs = SessionRuntime(max_locks=2)
    bad_refs._locks["x"] = (threading.Lock(), -1)
    with pytest.raises(AssertionError, match="引用计数非法"):
        bad_refs.verify_invariants()

    bad_held = SessionRuntime(max_locks=2)
    held = threading.Lock()
    held.acquire()
    bad_held._locks["x"] = (held, 0)
    with pytest.raises(AssertionError, match="仍处于持有状态"):
        bad_held.verify_invariants()
    held.release()

    bad_unbounded = SessionRuntime(max_locks=1)
    bad_unbounded._locks["x"] = (threading.Lock(), 0)
    bad_unbounded._locks["y"] = (threading.Lock(), 0)
    with pytest.raises(AssertionError, match="未淘汰空闲条目"):
        bad_unbounded.verify_invariants()

    bad_abort = SessionRuntime(max_locks=2)
    bad_abort._active_aborts["x"] = "not-controller"  # type: ignore[assignment]
    with pytest.raises(AssertionError, match="取消注册表条目非法"):
        bad_abort.verify_invariants()


# 8 线程 × 40 步固定种子（seed=20261204）并发交错压测与影子模型实时差分校验
def test_session_runtime_8_threads_40_steps_fuzz_with_shadow_model() -> None:
    num_threads = 8
    steps_per_thread = 40
    mid_checkpoint = 20
    chat_ids = tuple(f"chat-{idx}" for idx in range(6))

    runtime = SessionRuntime(max_locks=3)
    shadow_lock = threading.Lock()
    active_counts: dict[str, int] = {cid: 0 for cid in chat_ids}
    max_active_counts: dict[str, int] = {cid: 0 for cid in chat_ids}
    errors: list[BaseException] = []

    start_barrier = threading.Barrier(num_threads, timeout=5.0)
    mid_enter_barrier = threading.Barrier(num_threads, timeout=5.0)
    mid_exit_barrier = threading.Barrier(num_threads, timeout=5.0)

    # 单个并发压测工作线程：按固定派生种子混合持锁、异常、取消、全量中止与不变量核验
    def _worker(tid: int) -> None:
        rng = random.Random(SEED + tid)
        try:
            start_barrier.wait()
            for step in range(steps_per_thread):
                if step == mid_checkpoint:
                    # 全部线程在锁外同步暂停，验证运行期任意空闲时刻不变量成立
                    mid_enter_barrier.wait()
                    if tid == 0:
                        runtime.verify_invariants()
                        assert runtime.lock_count() <= 3
                        assert runtime.active_abort_count() == 0
                        for cid in chat_ids:
                            assert runtime.ref_count(cid) == 0
                            assert active_counts[cid] == 0
                    mid_exit_barrier.wait()

                cid = rng.choice(chat_ids)
                op = rng.random()
                if op < 0.55:
                    should_raise = rng.random() < 0.25
                    self_abort = rng.random() < 0.30
                    try:
                        with runtime.turn_lock(cid):
                            with shadow_lock:
                                active_counts[cid] += 1
                                cur = active_counts[cid]
                                max_active_counts[cid] = max(max_active_counts[cid], cur)
                                assert cur <= 1, f"{cid} 并发度超限：{cur}"
                            assert runtime.ref_count(cid) >= 1
                            ctrl = AbortController()
                            runtime.register_abort(cid, ctrl)
                            try:
                                if self_abort:
                                    ctrl.abort(f"t{tid}-step{step}")
                                if should_raise:
                                    raise RuntimeError("simulated-turn-error")
                            finally:
                                runtime.unregister_abort(cid, ctrl)
                                with shadow_lock:
                                    active_counts[cid] -= 1
                    except RuntimeError as exc:
                        if str(exc) != "simulated-turn-error":
                            raise
                elif op < 0.80:
                    res = runtime.abort(cid, reason=f"ext-abort-{tid}-{step}")
                    assert isinstance(res, bool)
                elif op < 0.90:
                    cnt = runtime.abort_all(reason=f"ext-all-{tid}-{step}")
                    assert isinstance(cnt, int) and cnt >= 0
                else:
                    runtime.verify_invariants()
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(tid,)) for tid in range(num_threads)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=15.0)
        assert not thread.is_alive(), "压测工作线程疑似死锁未退出"

    assert not errors, f"并发压测捕获异常：{errors!r}"
    for cid in chat_ids:
        assert max_active_counts[cid] <= 1
        assert active_counts[cid] == 0
        assert runtime.ref_count(cid) == 0
    assert runtime.lock_count() <= 3
    assert runtime.active_abort_count() == 0
    runtime.verify_invariants()


# ============================================================================
# Block 3: linear_search 纯函数单测
# ============================================================================


# 验证 extract_linear_terms 对中英文、符号分词、二元组生成与空输入的行为
def test_extract_linear_terms_zh_en_symbols_bigrams_and_empty() -> None:
    assert extract_linear_terms("") == ([], [])
    assert extract_linear_terms("   \t\n  ") == ([], [])

    primary_en, secondary_en = extract_linear_terms("Fix:API_v2/C++  fix:api_v2/c++  a")
    assert primary_en == ["fix:api_v2/c++", "a", "fix", "api_v2", "c++"]
    assert secondary_en == []

    # 2~3 字中文词只进 primary，不拆 2-gram 到 secondary
    primary_short, secondary_short = extract_linear_terms("会议")
    assert primary_short == ["会议"]
    assert secondary_short == []

    # >=4 字中文词同时进 primary 与 secondary（2-gram 兜底且去重）
    primary_zh, secondary_zh = extract_linear_terms("向量数据库检索 项目Alpha的KV-Cache配置")
    assert "向量数据库检索" in primary_zh
    assert "项目" in primary_zh
    assert "配置" in primary_zh
    assert "alpha" in primary_zh
    assert "kv-cache" in primary_zh
    assert secondary_zh == ["向量", "量数", "数据", "据库", "库检", "检索"]


# 验证 score_markdown_file 的标题/路径加权、二元组兜底、片段去重距离与过期行过滤
def test_score_markdown_file_weights_dedup_and_expired_filter() -> None:
    # 空文本返回空列表
    assert score_markdown_file("data/memory/empty.md", "", ["alpha"], []) == []

    # 标题加权 (5.0) > 正文加权 (3.0) + 同章节延续加权 (0.6) + 路径加权 (4.0 * 0.5)
    doc_weights = "\n".join(
        [
            "# Alpha 架构",
            "普通背景说明",
            "详细 alpha beta 说明",
            "无关键词行",
        ]
    )
    hits_weights = score_markdown_file(
        "data/memory/alpha-notes.md",
        doc_weights,
        ["alpha", "beta"],
        [],
    )
    # 第 1 行：标题命中 alpha (5.0) + 路径加权 (4.0 * 0.5 = 2.0) = 7.0
    # 第 3 行：正文命中 alpha+beta (3.0+3.0) + 多词奖励 (2.0) + 路径加权 (2.0) = 10.0
    assert hits_weights[0][2] == 3
    assert hits_weights[0][0] == pytest.approx(10.0)
    assert hits_weights[0][3] == "Alpha 架构"

    # 正文与标题全未命中但路径命中时，返回单条路径兜底结果 (path_bonus, 1, "")
    path_only = score_markdown_file(
        "data/memory/roadmap.md",
        "# 标题\n正文内容",
        ["roadmap"],
        [],
    )
    assert len(path_only) == 1
    assert path_only[0][0] == pytest.approx(4.0)
    assert path_only[0][2] == 1
    assert path_only[0][3] == ""

    # secondary 二元组兜底：多二元组仅命中 1 个时不触发；命中 >=2 或仅 1 个二元组命中时触发
    assert score_markdown_file("a.md", "这里只有向量", ["向量数据库"], ["向量", "量数", "数据"]) == []
    multi_bg = score_markdown_file(
        "a.md", "向量与数据分开出现", ["向量数据库"], ["向量", "量数", "数据"]
    )
    assert len(multi_bg) == 1 and multi_bg[0][0] == pytest.approx(1.8)
    single_bg = score_markdown_file("a.md", "只有向量", ["向量检索"], ["向量"])
    assert len(single_bg) == 1 and single_bg[0][0] == pytest.approx(0.9)

    # 片段去重距离 <= 4 与最多 3 条片段上限验证
    lines_dedup = [f"line {idx}" for idx in range(1, 31)]
    lines_dedup[9] = "target alpha exact-10"  # 第 10 行
    lines_dedup[13] = "target alpha near-14"  # 距离 4（<= 4 应被去重跳过）
    lines_dedup[14] = "target alpha far-15"  # 距离 5（> 4 应保留）
    lines_dedup[20] = "target alpha far-21"  # 第 21 行
    lines_dedup[27] = "target alpha far-28"  # 第 28 行（第 4 条，超出 3 条上限应截断）
    picked = score_markdown_file("d.md", "\n".join(lines_dedup), ["target"], [])
    assert [item[2] for item in picked] == [10, 15, 21]
    assert "  8: line 8" in picked[0][4]
    assert "  12: line 12" in picked[0][4]

    # skip_expired_today 过期行过滤：严格 < today 过滤，且不泄漏到命中片段上下文中
    doc_expiry = "\n".join(
        [
            "# 日程提醒",
            "- [2026-12-01] [v1] (until: 2026-12-03) 已过期 sprint 会议",
            "- [2026-12-02] [v1] (until: 2026-12-04) 当日有效 sprint 评审",
            "- [2026-12-02] [v1] 长期 sprint 规范",
        ]
    )
    today = date(2026, 12, 4)
    filtered = score_markdown_file(
        "schedule.md",
        doc_expiry,
        ["sprint"],
        [],
        skip_expired_today=today,
    )
    assert len(filtered) == 1
    assert filtered[0][2] == 3
    assert "已过期 sprint 会议" not in filtered[0][4]
    assert "当日有效 sprint 评审" in filtered[0][4]

    # 不传 skip_expired_today 时保留全部历史过期行
    unfiltered = score_markdown_file(
        "schedule.md",
        doc_expiry,
        ["sprint"],
        [],
        skip_expired_today=None,
    )
    assert len(unfiltered) == 1
    assert unfiltered[0][2] == 2
    assert "已过期 sprint 会议" in unfiltered[0][4]
