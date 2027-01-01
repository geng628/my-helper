"""Layer 3 纯异步回合预算护栏：在零改动 Layer 2 微内核的前提下提供步数、Token、耗时、重复调用与截断熔断。"""
from __future__ import annotations

import inspect
import json
import math
import time
from collections.abc import AsyncIterator, Callable

from personal_assistant.ai import (
    AssistantMessage,
    AssistantMessageEvent,
    Context,
    ModelInvoker,
    StreamDone,
    StreamError,
    StreamOptions,
    StreamStart,
    TextDelta,
    TextEnd,
    TextStart,
    TokenUsage,
)
from personal_assistant.shared.primitives import (
    require_non_negative_float,
    require_positive_int,
)

DEFAULT_CACHED_TOKEN_WEIGHT = 0.1

__all__ = [
    "DEFAULT_CACHED_TOKEN_WEIGHT",
    "GuardedTurnLLM",
    "TurnBudgetExceeded",
    "canonical_tool_args",
    "effective_budget_tokens",
]


# 校验 KV 缓存命中输入 Token 的预算折算权重必须位于 (0.0, 1.0] 且为有限数字
def _validate_cached_token_weight(value: object) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0.0
        or value > 1.0
    ):
        raise ValueError("cached_token_weight 必须是 (0.0, 1.0] 区间内的有限数字。")
    return float(value)


# 计算单次调用的安全预算有效 Token：未命中与缓存写入按 1.0x，命中缓存按权重向上取整计入
def effective_budget_tokens(
    usage: TokenUsage,
    *,
    cached_token_weight: float = DEFAULT_CACHED_TOKEN_WEIGHT,
) -> int:
    weight = _validate_cached_token_weight(cached_token_weight)
    prompt = max(0, usage.prompt_tokens)
    completion = max(0, usage.completion_tokens)
    cached = min(max(0, usage.cached_tokens), prompt)
    # 未命中输入与 Anthropic cache_write_tokens 均保留在 prompt - cached 中按 1.0x 计入
    uncached_and_write = prompt - cached
    weighted_cached = math.ceil(cached * weight) if cached > 0 else 0
    return uncached_and_write + weighted_cached + completion


# 确定性异步关闭支持 aclose() 的流式事件迭代器，防止早退或原生任务取消泄漏底层流
async def _aclose_event_iter(iterator: AsyncIterator[AssistantMessageEvent]) -> None:
    aclose_fn = getattr(iterator, "aclose", None)
    if callable(aclose_fn):
        result = aclose_fn()
        if inspect.isawaitable(result):
            await result


# 单轮推理或工具调用超出运行期安全预算时构造的结构化异常
class TurnBudgetExceeded(RuntimeError):
    # 记录熔断类别与人类可读原因说明
    def __init__(self, kind: str, reason: str) -> None:
        self.kind = kind
        self.reason = reason
        super().__init__(reason)


# 将工具调用原始 JSON 参数规范化为紧凑有序串，便于检测等价参数的死循环重复调用
def canonical_tool_args(raw_arguments: str) -> str:
    text = (raw_arguments or "{}").strip() or "{}"
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return " ".join(text.split())
    return json.dumps(parsed, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


# 外层纯异步回合预算护栏包装器（实现 ModelInvoker）：在零改动 Layer 2 微内核的前提下执行步数/Token/墙钟/重复/截断熔断
class GuardedTurnLLM:
    # 绑定底层异步 ModelInvoker、校验预算上限并初始化运行时计数不变式与单调时钟
    def __init__(
        self,
        inner: ModelInvoker,
        *,
        max_steps: int,
        max_tokens: int,
        max_seconds: float,
        max_repeated_tool_calls: int,
        clock: Callable[[], float] = time.monotonic,
        cached_token_weight: float = DEFAULT_CACHED_TOKEN_WEIGHT,
    ) -> None:
        self._inner = inner
        self._max_steps = require_positive_int(max_steps, "max_steps")
        self._max_tokens = require_positive_int(max_tokens, "max_tokens")
        self._max_seconds = require_non_negative_float(max_seconds, "max_seconds")
        self._max_repeated = require_positive_int(
            max_repeated_tool_calls, "max_repeated_tool_calls"
        )
        self._cached_token_weight = _validate_cached_token_weight(cached_token_weight)
        if not callable(clock):
            raise TypeError("clock 必须是可调用对象。")
        self._clock = clock
        self._started_at = clock()
        self.steps = 0
        self.total_tokens = 0
        self.effective_tokens = 0
        self.truncated_tool_call = False
        self.last_tool_sig: tuple[str, str] | None = None
        self.repeat_streak = 0
        self.breach: TurnBudgetExceeded | None = None
        self.last_usage: TokenUsage | None = None
        self.peak_prompt_tokens: int | None = None

    # 记录每步已执行工具的规范化签名，累计连续相同调用次数
    def observe_tool_call(self, tool_name: str, raw_arguments: str) -> None:
        sig = (tool_name, canonical_tool_args(raw_arguments))
        if sig == self.last_tool_sig:
            self.repeat_streak += 1
        else:
            self.last_tool_sig = sig
            self.repeat_streak = 1

    # 进入新一轮模型推理前核查预算护栏，命中任一阈值即返回 TurnBudgetExceeded
    def _check_budget(self) -> TurnBudgetExceeded | None:
        if self.steps >= self._max_steps:
            return TurnBudgetExceeded("max_steps", f"推理步数达到上限 {self._max_steps}")
        elapsed = self._clock() - self._started_at
        if elapsed > self._max_seconds:
            return TurnBudgetExceeded("max_seconds", f"单轮耗时超过上限 {self._max_seconds:g}s")
        if self.effective_tokens > self._max_tokens:
            return TurnBudgetExceeded(
                "max_tokens", f"单轮累计有效 Token 超过上限 {self._max_tokens}"
            )
        if self.truncated_tool_call:
            return TurnBudgetExceeded(
                "truncated_tool_calls",
                "模型输出因长度上限截断导致工具参数 JSON 不完整",
            )
        if self.repeat_streak >= self._max_repeated and self.last_tool_sig is not None:
            return TurnBudgetExceeded(
                "repeated_tool_calls",
                f"工具 {self.last_tool_sig[0]} 连续重复相同参数调用 {self.repeat_streak} 次",
            )
        return None

    # 构造不带工具调用的优雅降级收束 AssistantMessage，使 iter_react 自然退出
    @staticmethod
    def _fallback_message(
        breach: TurnBudgetExceeded,
        *,
        usage: TokenUsage | None = None,
    ) -> AssistantMessage:
        return AssistantMessage.from_text(
            (
                f"抱歉，本轮工具调用达到安全预算上限（原因：{breach.reason}），"
                "已自动停止继续重试。请缩小问题范围或重试。"
            ),
            stop_reason="stop",
            usage=usage,
        )

    # 累加原始与折算后有效 Token、同步 last_usage 并保留未打折的峰值 prompt_tokens
    def _record_usage(self, usage: object) -> None:
        if isinstance(usage, TokenUsage):
            prompt = max(0, usage.prompt_tokens)
            completion = max(0, usage.completion_tokens)
            self.total_tokens += prompt + completion
            self.effective_tokens += effective_budget_tokens(
                usage, cached_token_weight=self._cached_token_weight
            )
            self.last_usage = usage
            if prompt > 0 and (
                self.peak_prompt_tokens is None or prompt > self.peak_prompt_tokens
            ):
                self.peak_prompt_tokens = prompt
        else:
            self.last_usage = None

    # 纯异步流式调用：核查预算护栏、实时响应原生 asyncio 取消并检测 length 截断破损工具 JSON 就地熔断收束
    async def stream(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AsyncIterator[AssistantMessageEvent]:
        breach = self._check_budget()
        if breach is not None:
            self.breach = breach
            self.last_usage = None
            fallback_msg = self._fallback_message(breach)
            fallback_text = fallback_msg.text
            yield StreamStart(partial=AssistantMessage())
            yield TextStart(content_index=0, partial=AssistantMessage())
            yield TextDelta(content_index=0, text=fallback_text, partial=fallback_msg)
            yield TextEnd(content_index=0, text=fallback_text, partial=fallback_msg)
            yield StreamDone(
                reason="stop",
                message=fallback_msg,
                usage=None,
                ttft_ms=None,
                latency_ms=0.0,
            )
            return

        self.steps += 1
        self.last_usage = None
        raw_iter = self._inner.stream(context, options)
        try:
            async for event in raw_iter:
                if isinstance(event, StreamError):
                    self.last_usage = None
                    yield event
                    return
                if isinstance(event, StreamDone):
                    usage = (
                        event.usage
                        if isinstance(event.usage, TokenUsage)
                        else self._inner.last_usage
                    )
                    self._record_usage(usage)
                    if event.reason == "length" and event.message.tool_calls:
                        self.truncated_tool_call = True
                        trunc_breach = TurnBudgetExceeded(
                            "truncated_tool_calls",
                            "模型输出因长度上限截断导致工具参数 JSON 不完整",
                        )
                        self.breach = trunc_breach
                        fallback_msg = self._fallback_message(trunc_breach, usage=usage)
                        fallback_text = fallback_msg.text
                        c_idx = len(event.message.blocks)
                        yield TextStart(content_index=c_idx, partial=event.message)
                        yield TextDelta(
                            content_index=c_idx,
                            text=fallback_text,
                            partial=fallback_msg,
                        )
                        yield TextEnd(
                            content_index=c_idx,
                            text=fallback_text,
                            partial=fallback_msg,
                        )
                        yield StreamDone(
                            reason="stop",
                            message=fallback_msg,
                            usage=usage,
                            ttft_ms=event.ttft_ms,
                            latency_ms=event.latency_ms,
                        )
                        return
                yield event
        finally:
            await _aclose_event_iter(raw_iter)

    # 纯异步完成入口：确定性消费 self.stream() 并返回最终 AssistantMessage
    async def complete(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AssistantMessage:
        event_iter = self.stream(context, options)
        try:
            async for event in event_iter:
                if isinstance(event, StreamError):
                    raise RuntimeError(event.error_message)
                if isinstance(event, StreamDone):
                    return event.message
        finally:
            await _aclose_event_iter(event_iter)
        raise RuntimeError("模型流式响应异常终止，未收到 StreamDone 事件。")

    # 透传释放底层被包装句柄资源
    async def aclose(self) -> None:
        await self._inner.aclose()
