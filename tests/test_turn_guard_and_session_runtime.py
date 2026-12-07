"""纯异步 GuardedTurnLLM 与 linear_search 独立单测及固定种子性质 Fuzz 套件。"""
from __future__ import annotations

import asyncio
import math
import random
from collections.abc import AsyncIterator, Callable, Sequence
from datetime import date

import pytest

from personal_assistant.ai import (
    AssistantMessage,
    AssistantMessageEvent,
    Context,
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


# 支持观测 aclose() 生命周期与异步挂起点的可控异步流式事件迭代器
class ClosableAsyncEventIter:
    # 保存预设事件序列与每次产出前的可选回调钩子
    def __init__(
        self,
        events: Sequence[AssistantMessageEvent],
        *,
        on_step: dict[int, Callable[[], object]] | None = None,
    ) -> None:
        self._events = list(events)
        self._index = 0
        self._on_step = on_step or {}
        self.closed = False

    # 返回异步迭代器自身
    def __aiter__(self) -> ClosableAsyncEventIter:
        return self

    # 逐条异步产出事件并在命中回调点时触发预设动作（如流中途挂起等待取消）
    async def __anext__(self) -> AssistantMessageEvent:
        if self.closed or self._index >= len(self._events):
            raise StopAsyncIteration
        hook = self._on_step.get(self._index)
        if callable(hook):
            maybe_coro = hook()
            if asyncio.iscoroutine(maybe_coro):
                await maybe_coro
        item = self._events[self._index]
        self._index += 1
        return item

    # 标记异步迭代器已被外部确定性关闭
    async def aclose(self) -> None:
        self.closed = True


# 脱离 AssistantApp 的可控纯异步底层模型桩：按脚本队列返回异步流式事件并记录调用与关闭状态
class ScriptedModelInvoker:
    # 初始化响应工厂列表、调用记录与最近一次 TokenUsage
    def __init__(self, scripts: Sequence[object]) -> None:
        self._scripts = list(scripts)
        self.calls: list[tuple[Context, StreamOptions | None]] = []
        self.created_iters: list[ClosableAsyncEventIter] = []
        self.last_usage: TokenUsage | None = None
        self.closed = False

    # 返回下一段可控异步流式事件迭代器
    def stream(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AsyncIterator[AssistantMessageEvent]:
        idx = len(self.calls)
        self.calls.append((context, options))
        if idx >= len(self._scripts):
            raise AssertionError(f"底层模型桩收到预期外调用 #{idx + 1}")
        entry = self._scripts[idx]
        if callable(entry):
            result = entry(context, options, self)
            if isinstance(result, ClosableAsyncEventIter):
                self.created_iters.append(result)
                return result
            it = ClosableAsyncEventIter(result)
            self.created_iters.append(it)
            return it
        it = ClosableAsyncEventIter(entry)  # type: ignore[arg-type]
        self.created_iters.append(it)
        return it

    # 仅满足 ModelInvoker 协议占位，GuardedTurnLLM.complete() 应直接消费 stream()
    async def complete(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AssistantMessage:
        raise AssertionError("GuardedTurnLLM.complete 不应跳过 stream() 直接调用 inner.complete()")

    # 记录底层句柄关闭
    async def aclose(self) -> None:
        self.closed = True


# 构造最小可用的测试 Context
def _sample_context(prompt: str = "ping") -> Context:
    return Context(messages=(UserMessage(prompt),))


# 异步收集全部流式事件为列表
async def _collect(events: AsyncIterator[AssistantMessageEvent]) -> list[AssistantMessageEvent]:
    return [ev async for ev in events]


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
# Block 1: 纯异步 GuardedTurnLLM 独立单测与固定种子 Fuzz（seed=20261204）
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
async def test_guarded_turn_llm_all_five_breach_branches() -> None:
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
    assert (await g1.complete(_sample_context("1"))).text == "s1"
    assert (await g1.complete(_sample_context("2"))).text == "s2"
    ev1 = await _collect(g1.stream(_sample_context("3")))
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
    assert (await g2.complete(_sample_context())).text == "within-limit"
    clock2.advance(0.001)
    fallback2 = await g2.complete(_sample_context())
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
    assert (await g3.complete(_sample_context())).text == "u1"
    assert g3.total_tokens == 100
    assert (await g3.complete(_sample_context())).text == "u2"
    assert g3.total_tokens == 101
    fallback3 = await g3.complete(_sample_context())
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
    assert (await g4.complete(_sample_context())).text == "before-reset"
    g4.observe_tool_call("list_files", "{}")
    assert g4.repeat_streak == 1
    g4.observe_tool_call("bash", '  {bad   json\narg: 1} ')
    g4.observe_tool_call("bash", '{bad json arg: 1}')
    assert g4.repeat_streak == 2
    assert (await g4.complete(_sample_context())).text == "after-reset"
    g4.observe_tool_call("bash", '\t{bad  json\targ:   1}\n')
    assert g4.repeat_streak == 3
    fallback4 = await g4.complete(_sample_context())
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
    assert (await g5.complete(_sample_context())).text == "len-text-only"
    assert not g5.truncated_tool_call

    ev5 = await _collect(g5.stream(_sample_context()))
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
    ev5_again = await _collect(g5.stream(_sample_context()))
    assert len(inv5.calls) == 2
    assert isinstance(ev5_again[-1], StreamDone)
    assert ev5_again[-1].reason == "stop"

    await g5.aclose()
    assert inv5.closed is True


# 验证原生 asyncio.Task.cancel() 在流中途立即中止并确定性调用底层迭代器的 aclose()
async def test_guarded_turn_llm_native_task_cancel_closes_inner_iter() -> None:
    clock = FakeMonotonicClock()
    paused = asyncio.Event()
    never_set = asyncio.Event()

    # 在第 1 步挂起等待外部原生取消
    async def _hang_midstream() -> None:
        paused.set()
        await never_set.wait()

    inv = ScriptedModelInvoker(
        [
            lambda ctx, opts, owner: ClosableAsyncEventIter(
                _normal_events("mid-1"),
                on_step={1: _hang_midstream},
            )
        ]
    )
    guard = GuardedTurnLLM(
        inv,
        max_steps=3,
        max_tokens=1000,
        max_seconds=60.0,
        max_repeated_tool_calls=3,
        clock=clock,
    )
    seen: list[AssistantMessageEvent] = []

    # 消费守卫流直至被外部取消
    async def _runner() -> None:
        async for ev in guard.stream(_sample_context()):
            seen.append(ev)

    task = asyncio.create_task(_runner())
    await paused.wait()
    task.cancel("流中途取消")
    with pytest.raises(asyncio.CancelledError):
        await task

    assert len(seen) == 1 and isinstance(seen[0], StreamStart)
    assert guard.last_usage is None
    assert guard.breach is None
    assert inv.created_iters[0].closed is True


# 验证 complete() 全部结束分支与 peak_prompt_tokens 单调非减追踪（含 inner.last_usage 回退）
async def test_guarded_turn_llm_complete_branches_and_peak_prompt_tokens() -> None:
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

    assert (await guard.complete(_sample_context())).text == "step1"
    assert guard.peak_prompt_tokens is None
    assert guard.total_tokens == 5

    assert (await guard.complete(_sample_context())).text == "step2"
    assert guard.peak_prompt_tokens == 120
    assert guard.last_usage == fallback_usage
    assert guard.total_tokens == 135

    inv.last_usage = None
    assert (await guard.complete(_sample_context())).text == "step3"
    assert guard.peak_prompt_tokens == 120
    assert guard.total_tokens == 235

    assert (await guard.complete(_sample_context())).text == "step4"
    assert guard.peak_prompt_tokens == 300
    assert guard.total_tokens == 565

    assert (await guard.complete(_sample_context())).text == "step5"
    assert guard.peak_prompt_tokens == 300
    assert guard.last_usage is None
    assert guard.total_tokens == 565

    with pytest.raises(RuntimeError, match="上游中止"):
        await guard.complete(_sample_context())
    assert guard.last_usage is None
    assert inv.created_iters[-1].closed is True

    with pytest.raises(RuntimeError, match="502 Bad Gateway"):
        await guard.complete(_sample_context())
    assert guard.last_usage is None
    assert inv.created_iters[-1].closed is True

    with pytest.raises(RuntimeError, match="未收到 StreamDone 事件"):
        await guard.complete(_sample_context())
    assert inv.created_iters[-1].closed is True


# 100 组固定种子随机事件序列性质 Fuzz（seed=20261204），校验步数、Token、连续重复与峰值不变量
async def test_guarded_turn_llm_property_fuzz_100_sequences() -> None:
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
        async def _run_random_step() -> None:
            nonlocal expected_steps, expected_tokens, expected_peak, expected_truncated
            nonlocal expected_last_sig, expected_streak
            inv.last_usage = None
            clock.advance(round(rng.uniform(0.0, 2.2), 3))
            if rng.random() < 0.45:
                t_name = rng.choice(tool_names)
                raw_args = rng.choice(arg_variants)
                guard.observe_tool_call(t_name, raw_args)
                sig = (t_name, canonical_tool_args(raw_args))
                if sig == expected_last_sig:
                    expected_streak += 1
                else:
                    expected_last_sig = sig
                    expected_streak = 1

            budget_would_breach = (
                expected_steps >= max_steps
                or (clock.now - started_at) > max_seconds
                or expected_tokens > max_tokens
                or expected_truncated
                or (expected_streak >= max_repeated and expected_last_sig is not None)
            )

            mode = rng.choice(("normal", "inner_usage", "trunc_tool", "stream_error", "stream_abort"))
            usage_obj = (
                TokenUsage(
                    prompt_tokens=rng.choice((0, 5, 25, 90, 150)),
                    completion_tokens=rng.randint(0, 40),
                )
                if rng.random() < 0.85
                else None
            )

            if not budget_would_breach:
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
                elif mode == "stream_abort":
                    events = [
                        StreamStart(partial=AssistantMessage()),
                        StreamError(
                            reason="aborted",
                            message=AssistantMessage(stop_reason="aborted", error_message="fuzz-abort"),
                            error_message="fuzz-abort",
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
                else:
                    pending_scripts.append(_normal_events("ok", done_usage=usage_obj))

            inv._scripts = pending_scripts
            inner_calls_before = len(inv.calls)
            prev_peak = guard.peak_prompt_tokens
            collected = await _collect(guard.stream(_sample_context(), None))

            if budget_would_breach:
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
                if mode in {"stream_error", "stream_abort"}:
                    assert isinstance(collected[-1], StreamError)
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
            await _run_random_step()


# ============================================================================
# Block 2: linear_search 纯函数单测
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
