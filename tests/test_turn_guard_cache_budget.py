"""KV 缓存命中下回合 Token 安全预算折算的回归测试。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from personal_assistant.ai import (
    AssistantMessage,
    Context,
    ModelProfile,
    TokenUsage,
    ToolCall,
    UserMessage,
)
from personal_assistant.assistant.app import AssistantApp
from personal_assistant.assistant.turn_guard import (
    DEFAULT_CACHED_TOKEN_WEIGHT,
    GuardedTurnLLM,
    effective_budget_tokens,
)
from tests._fakes import ScriptedModelClient


# 构造 19 步不同参数只读工具调用与第 20 步收尾文本的标准回合脚本
def _build_twenty_step_responses() -> list[AssistantMessage]:
    responses: list[AssistantMessage] = []
    for idx in range(1, 20):
        responses.append(
            AssistantMessage(
                blocks=(
                    ToolCall(
                        id=f"tc-{idx}",
                        name="search_markdown",
                        arguments=json.dumps({"query": f"topic-{idx}"}),
                    ),
                ),
                stop_reason="toolUse",
            )
        )
    responses.append(AssistantMessage.from_text("整理完成", stop_reason="stop"))
    return responses


# 高缓存命中 20 步回合应放行完成，同时保留原始 Token 统计与压缩器原始峰值观测
async def test_high_cache_multi_step_turn_completes_and_preserves_raw_accounting(
    tmp_path: Path,
) -> None:
    usage = TokenUsage(prompt_tokens=13_500, cached_tokens=13_000, completion_tokens=160)
    llm = ScriptedModelClient(_build_twenty_step_responses(), default_usage=usage)
    app = await AssistantApp.create(
        data_root=tmp_path / "high_cache",
        llm=llm,
        max_turn_steps=24,
        max_turn_tokens=250_000,
        auto_compact=False,
        auto_consolidate=False,
    )
    try:
        # 预置 1 轮短对话，确保回合结束共 4 条消息以便用动态红线公有接口校验原始峰值
        await app.state.append_turn("high-cache", "早先问题", "早先回答")
        # window=25_000 且 max_tokens=12_000 时 redline=13_000，介于折算值 1_800 与原始峰值 13_500 之间
        app.compactor.set_model_profile(
            ModelProfile(
                name="test-64k",
                api="openai-completions",
                model="test-64k",
                context_window=25_000,
                max_tokens=12_000,
            )
        )
        result = await app.chat("请分步检索并整理全部主题", chat_id="high-cache")

        assert llm.calls == 20
        assert result["reply"] == "整理完成"
        assert "budget_exceeded" not in result
        cache = result["cache"]
        assert isinstance(cache, dict)
        assert cache["prompt_tokens"] == 270_000
        assert cache["cached_tokens"] == 260_000
        assert cache["completion_tokens"] == 3_200

        # 红线 13_000 触发压缩且升至 14_000 后不触发，证明 compactor 观测到原始 13_500 而非折算 1_800
        selected_at_13k = await app.compactor.select_batch("high-cache")
        assert selected_at_13k is not None
        app.compactor.set_model_profile(
            ModelProfile(
                name="test-64k",
                api="openai-completions",
                model="test-64k",
                context_window=25_000,
                max_tokens=11_000,
            )
        )
        assert await app.compactor.select_batch("high-cache") is None
    finally:
        await app.aclose()


# 无缓存命中同规模回合仍必须在超过 250_000 上限时于第 20 步前熔断
async def test_uncached_multi_step_turn_still_fuses_at_max_turn_tokens(
    tmp_path: Path,
) -> None:
    usage = TokenUsage(prompt_tokens=13_500, cached_tokens=0, completion_tokens=160)
    llm = ScriptedModelClient(_build_twenty_step_responses(), default_usage=usage)
    app = await AssistantApp.create(
        data_root=tmp_path / "uncached",
        llm=llm,
        max_turn_steps=24,
        max_turn_tokens=250_000,
        auto_compact=False,
        auto_consolidate=False,
    )
    try:
        result = await app.chat("请分步检索并整理全部主题", chat_id="uncached")

        assert "安全预算上限" in str(result["reply"])
        assert "有效 Token 超过上限 250000" in str(result.get("budget_exceeded", ""))
        assert llm.calls == 19
        cache = result["cache"]
        assert isinstance(cache, dict)
        assert cache["prompt_tokens"] == 19 * 13_500
        assert cache["cached_tokens"] == 0
    finally:
        await app.aclose()


# 后台默认 12 万预算下，同样九次工具调用应仅在未命中缓存时挡住最后一次回答。
@pytest.mark.parametrize(("cached", "expected_calls"), [(13_000, 10), (0, 9)])
async def test_background_budget_uses_same_cache_weight(tmp_path: Path, cached: int, expected_calls: int) -> None:
    steps = _build_twenty_step_responses()
    llm = ScriptedModelClient(
        steps[:9] + steps[-1:],
        default_usage=TokenUsage(prompt_tokens=13_500, cached_tokens=cached, completion_tokens=160),
    )
    app = await AssistantApp.create(data_root=tmp_path, llm=llm, auto_compact=False, auto_consolidate=False)
    try:
        sent = []
        result = await app.run_background_turn("查阅主题", target_chat_id="bg", deliver=sent.append)
        assert llm.calls == expected_calls
        assert len(result.tool_calls) == 9 and not sent
        if cached:
            assert not result.budget_exceeded and result.internal_reply == "整理完成"
        else:
            assert "有效 Token 超过上限 120000" in result.budget_exceeded
    finally:
        await app.aclose()


# 验证有效 Token 折算不变式、cache_write_tokens 保留 1.0x、夹紧边界与 GuardedTurnLLM 原始峰值
async def test_effective_budget_tokens_invariants_and_cache_write_preservation() -> None:
    assert DEFAULT_CACHED_TOKEN_WEIGHT == 0.1

    uncached = TokenUsage(prompt_tokens=12_345, cached_tokens=0, completion_tokens=678)
    assert effective_budget_tokens(uncached) == uncached.prompt_tokens + uncached.completion_tokens

    anthropic_usage = TokenUsage(
        prompt_tokens=10_000,
        cached_tokens=6_000,
        cache_write_tokens=3_000,
        completion_tokens=500,
    )
    # 1_000 未命中 + 3_000 缓存写入 + ceil(6_000 * 0.1) + 500 输出 = 5_100
    assert effective_budget_tokens(anthropic_usage) == 5_100

    tiny_cached = TokenUsage(prompt_tokens=1, cached_tokens=1, completion_tokens=0)
    assert effective_budget_tokens(tiny_cached) == 1

    over_cached = TokenUsage(prompt_tokens=100, cached_tokens=250, completion_tokens=10)
    assert effective_budget_tokens(over_cached) == 20

    all_negative = TokenUsage(prompt_tokens=-5, cached_tokens=-3, completion_tokens=-2)
    assert effective_budget_tokens(all_negative) == 0

    negative_cached = TokenUsage(prompt_tokens=100, cached_tokens=-20, completion_tokens=5)
    assert effective_budget_tokens(negative_cached) == 105

    step_usages = [
        TokenUsage(prompt_tokens=13_500, cached_tokens=13_000, completion_tokens=160),
        TokenUsage(prompt_tokens=2_000, cached_tokens=0, completion_tokens=40),
        *(tiny_cached for _ in range(5)),
    ]
    inner = ScriptedModelClient(
        [AssistantMessage.from_text(f"step-{i}", stop_reason="stop", usage=u)
         for i, u in enumerate(step_usages)]
    )
    guard = GuardedTurnLLM(
        inner,
        max_steps=10,
        max_tokens=20_000,
        max_seconds=60.0,
        max_repeated_tool_calls=3,
    )
    ctx = Context(messages=(UserMessage("probe"),))
    for _ in step_usages:
        await guard.complete(ctx)

    assert guard.peak_prompt_tokens == 13_500
    assert guard.total_tokens == 13_660 + 2_040 + 5
    assert guard.effective_tokens == 1_960 + 2_040 + 5


# 非法缓存权重必须在纯函数与 GuardedTurnLLM 构造期统一拒绝并抛 ValueError
@pytest.mark.parametrize(
    "bad_weight",
    [0, 0.0, -0.1, 1.01, True, False, float("nan"), float("inf"), float("-inf"), "0.1"],
)
def test_invalid_cached_token_weight_rejected(bad_weight: Any) -> None:
    usage = TokenUsage(prompt_tokens=100, cached_tokens=50, completion_tokens=10)
    with pytest.raises(ValueError, match="cached_token_weight"):
        effective_budget_tokens(usage, cached_token_weight=bad_weight)

    with pytest.raises(ValueError, match="cached_token_weight"):
        GuardedTurnLLM(
            ScriptedModelClient(),
            max_steps=5,
            max_tokens=1000,
            max_seconds=30.0,
            max_repeated_tool_calls=3,
            cached_token_weight=bad_weight,
        )
