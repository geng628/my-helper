"""动态上下文窗口压缩红线（context_window - reserve_tokens）TDD 单元测试与随机性质验证。"""
from __future__ import annotations

import asyncio
import json
import random
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import pytest

from personal_assistant.agent.plugins import PluginManager
from personal_assistant.ai import (
    THINKING_BUDGETS,
    THINKING_LEVELS,
    ApiProviderRegistry,
    AssistantMessage,
    AssistantMessageEvent,
    Context,
    ModelClient,
    ModelProfile,
    ModelsConfig,
    StreamDone,
    StreamOptions,
    TextDelta,
    ThinkingLevel,
    TokenUsage,
    ToolCall,
    from_env,
)
from personal_assistant.agent import tool
from personal_assistant.assistant.commands import ToolsConfig
from personal_assistant.assistant.compactor import (
    MAX_OBSERVED_SESSIONS,
    CompactionPolicy,
    SessionCompactor,
    compute_compaction_budget,
    estimate_active_tokens,
)
from personal_assistant.assistant.db import StateStore

REPO_ROOT = Path(__file__).resolve().parent.parent


# 按模型档位独立计算期望的模型保留预算（与思考预算及 max_tokens 对齐）
def _expected_model_reserve(reasoning: ThinkingLevel, max_tokens: int | None) -> int:
    if reasoning != "off":
        thinking = THINKING_BUDGETS[reasoning]
        if max_tokens is None:
            return thinking + 4096
        return max(max_tokens, thinking + 1024)
    return max_tokens if max_tokens is not None else 0


# 测试 1：ModelProfile.context_window、from_env、ToolsConfig 回退透传与 models_dsl 编译/渲染校验
def test_model_profile_from_env_and_models_dsl_context_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. ModelProfile.from_dict 支持正整数/数字串/None/空串，拒绝 bool/float/0/负数/非法串
    prof_int = ModelProfile.from_dict(
        "m1",
        {"base_url": "https://api.example.com/v1", "model": "m", "context_window": 16384},
    )
    assert prof_int.context_window == 16384
    assert prof_int.redacted_dict()["context_window"] == 16384

    prof_str = ModelProfile.from_dict(
        "m2",
        {"base_url": "https://api.example.com/v1", "model": "m", "context_window": " 32768 "},
    )
    assert prof_str.context_window == 32768

    prof_empty = ModelProfile.from_dict(
        "m3",
        {"base_url": "https://api.example.com/v1", "model": "m", "context_window": ""},
    )
    assert prof_empty.context_window is None
    assert ModelProfile.from_dict(
        "m4",
        {"base_url": "https://api.example.com/v1", "model": "m", "context_window": None},
    ).context_window is None

    for bad_val in (True, False, 1.5, 0, -1, "abc", "12.5"):
        with pytest.raises(ValueError, match="context_window"):
            ModelProfile.from_dict(
                "bad",
                {"base_url": "https://api.example.com/v1", "model": "m", "context_window": bad_val},
            )

    # 2. from_env 读取 LLM_CONTEXT_WINDOW，ToolsConfig.build_llm 仅在未显式设置时透传预设默认窗口
    monkeypatch.setenv("LLM_MODE", "on")
    monkeypatch.setenv("LLM_API_KEY", "sk-env-cw")
    monkeypatch.setenv("LLM_CONTEXT_WINDOW", "24576")
    env_client = from_env()
    assert isinstance(env_client, ModelClient)
    assert env_client.profile.context_window == 24576

    monkeypatch.delenv("LLM_CONTEXT_WINDOW", raising=False)
    tcfg = ToolsConfig.load(REPO_ROOT / "config" / "tools.json", project_root=REPO_ROOT)
    kimi_fallback = tcfg.build_llm(model_name="kimi")
    assert isinstance(kimi_fallback, ModelClient)
    assert kimi_fallback.profile.context_window == 8192

    monkeypatch.setenv("LLM_CONTEXT_WINDOW", "32768")
    kimi_override = tcfg.build_llm(model_name="kimi")
    assert isinstance(kimi_override, ModelClient)
    assert kimi_override.profile.context_window == 32768
    monkeypatch.delenv("LLM_MODE", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_CONTEXT_WINDOW", raising=False)

    # 3. models_dsl 内置预设默认窗口生效，覆盖默认模型名时不误套预设默认窗口
    compiler = PluginManager.from_entries(["plugins"], REPO_ROOT).compilers["models_dsl"]
    compiled_kimi = compiler.compile("use kimi sk-kimi\nadd deepseek sk-ds\nadd claude sk-ant\nadd gemini sk-gem\nadd openai sk-oa\nadd ollama\n", "presets.dsl")
    cfg_presets = ModelsConfig.from_dict(compiled_kimi)
    assert cfg_presets.get_profile("kimi").context_window == 8192
    assert cfg_presets.get_profile("deepseek").context_window == 65536
    assert cfg_presets.get_profile("anthropic").context_window == 200000
    assert cfg_presets.get_profile("gemini").context_window == 1048576
    assert cfg_presets.get_profile("openai").context_window == 128000
    assert cfg_presets.get_profile("ollama").context_window == 32768

    compiled_override = compiler.compile("use kimi moonshot-v1-32k sk-kimi-32k\n", "override.dsl")
    assert ModelsConfig.from_dict(compiled_override).get_profile("kimi").context_window is None

    compiled_block = compiler.compile(
        "model custom_m {\n  base_url https://api.example.com/v1\n  model m1\n  api_key sk-1\n  context_window 16384\n}\n",
        "block.dsl",
    )
    assert ModelsConfig.from_dict(compiled_block).get_profile("custom_m").context_window == 16384

    from plugins.models_dsl import DSLCompileError, compile_models_dsl, render_models_dsl

    with pytest.raises(ValueError, match="第 4 行") as exc_zero:
        compiler.compile(
            "model bad_cw {\n  base_url https://api.example.com/v1\n  model m1\n  context_window 0\n}\n",
            "bad_cw.dsl",
        )
    assert type(exc_zero.value).__name__ == "DSLCompileError"
    with pytest.raises(DSLCompileError, match="第 4 行"):
        compile_models_dsl(
            "model bad_cw2 {\n  base_url https://api.example.com/v1\n  model m1\n  context_window nope\n}\n",
            "bad_cw2.dsl",
        )

    rendered = compiler.render(preset="kimi", api_key="sk-kimi", context_window=32768)
    assert "context_window 32768" in rendered
    assert ModelsConfig.from_dict(compiler.compile(rendered, "r.dsl")).get_profile("kimi").context_window == 32768

    for bad_cw in (True, 0, -100):
        with pytest.raises(ValueError, match="context_window"):
            render_models_dsl(preset="kimi", api_key="sk-kimi", context_window=bad_cw)  # type: ignore[arg-type]


# 测试 2：compute_compaction_budget 精确数值、CompactionPolicy 参数校验与固定种子性质 Fuzz
def test_compaction_budget_exact_cases_validation_and_property_fuzz() -> None:
    # 1. 精确数值用例
    default_policy = CompactionPolicy()
    assert compute_compaction_budget(None, default_policy) is None
    assert compute_compaction_budget(
        ModelProfile(name="no-cw", base_url="https://x/v1", model="m"),
        default_policy,
    ) is None

    kimi = ModelProfile(name="kimi", base_url="https://x/v1", model="moonshot-v1-8k", context_window=8192)
    assert compute_compaction_budget(kimi, default_policy) == (8192, 2048, 6144)

    kimi_4k = ModelProfile(
        name="kimi-4k",
        base_url="https://x/v1",
        model="moonshot-v1-8k",
        context_window=8192,
        max_tokens=4096,
    )
    assert compute_compaction_budget(kimi_4k, default_policy) == (8192, 4096, 4096)

    deepseek = ModelProfile(name="ds", base_url="https://x/v1", model="deepseek-chat", context_window=65536)
    assert compute_compaction_budget(deepseek, default_policy) == (65536, 16384, 49152)

    claude_high = ModelProfile(
        name="claude",
        api="anthropic-messages",
        base_url="https://api.anthropic.com",
        model="claude-sonnet-4-5",
        context_window=200000,
        reasoning="high",
    )
    assert compute_compaction_budget(claude_high, default_policy) == (200000, 20480, 179520)

    claude_32k = ModelProfile(
        name="claude-32k",
        api="anthropic-messages",
        base_url="https://api.anthropic.com",
        model="claude-sonnet-4-5",
        context_window=200000,
        reasoning="high",
        max_tokens=32000,
    )
    assert compute_compaction_budget(claude_32k, default_policy) == (200000, 32000, 168000)

    claude_4k = ModelProfile(
        name="claude-4k",
        api="anthropic-messages",
        base_url="https://api.anthropic.com",
        model="claude-sonnet-4-5",
        context_window=200000,
        reasoning="high",
        max_tokens=4096,
    )
    assert compute_compaction_budget(claude_4k, default_policy) == (200000, 17408, 182592)

    explicit_policy = CompactionPolicy(reserve_tokens=3000)
    assert compute_compaction_budget(kimi, explicit_policy) == (8192, 3000, 5192)

    extreme_small = ModelProfile(
        name="tiny-think",
        base_url="https://x/v1",
        model="m",
        context_window=8192,
        reasoning="high",
    )
    budget_extreme = compute_compaction_budget(extreme_small, default_policy)
    assert budget_extreme is not None and budget_extreme[2] == 1

    # 2. CompactionPolicy 严格校验（允许 max_active_* 为 None，拒绝 bool 与非法范围）
    pure_dynamic = CompactionPolicy(max_active_messages=None, max_active_chars=None, reserve_tokens=2048)
    assert pure_dynamic.max_active_messages is None and pure_dynamic.max_active_chars is None
    for bad_kwargs in (
        {"max_active_messages": 0},
        {"max_active_messages": True},
        {"max_active_chars": -1},
        {"max_active_chars": False},
        {"keep_recent_messages": -1},
        {"keep_recent_messages": True},
        {"min_batch_messages": 0},
        {"max_batch_messages": 0},
        {"retry_budget": 0},
        {"reserve_tokens": 0},
        {"reserve_tokens": True},
    ):
        with pytest.raises(ValueError):
            CompactionPolicy(**bad_kwargs)  # type: ignore[arg-type]

    # 3. 固定种子性质 Fuzz（seed=20261204）：200 组随机组合验证区间与单调性不变量
    rng = random.Random(20261204)
    for _ in range(200):
        window = rng.choice([2048, 4096, 8192, 16384, 32768, 65536, 128000, 200000, 1048576])
        reasoning = rng.choice(THINKING_LEVELS)
        max_tokens = rng.choice([None, 512, 2048, 4096, 8192, 16384, 32000, 65536])
        reserve_opt = rng.choice([None, 512, 2048, 8192, 16384, 24000])
        policy = CompactionPolicy(reserve_tokens=reserve_opt)
        profile = ModelProfile(
            name="fuzz",
            base_url="https://x/v1",
            model="m",
            context_window=window,
            max_tokens=max_tokens,
            reasoning=reasoning,
        )
        res = compute_compaction_budget(profile, policy)
        assert res is not None
        out_win, eff_res, redline = res
        assert out_win == window
        assert 1 <= redline <= window
        assert eff_res >= _expected_model_reserve(reasoning, max_tokens)

        bigger_prof = ModelProfile(
            name="fuzz-big",
            base_url="https://x/v1",
            model="m",
            context_window=window + 4096,
            max_tokens=max_tokens,
            reasoning=reasoning,
        )
        bigger_res = compute_compaction_budget(bigger_prof, policy)
        assert bigger_res is not None and bigger_res[2] >= redline

        higher_idx = min(len(THINKING_LEVELS) - 1, THINKING_LEVELS.index(reasoning) + 1)
        higher_prof = ModelProfile(
            name="fuzz-think",
            base_url="https://x/v1",
            model="m",
            context_window=window,
            max_tokens=max_tokens,
            reasoning=THINKING_LEVELS[higher_idx],
        )
        higher_res = compute_compaction_budget(higher_prof, policy)
        assert higher_res is not None and higher_res[2] <= redline


# 构造实现异步 ModelInvoker 的可控测试模型（记录上下文并在每次调用按序异步回复）
class _StaticCompactorLLM:
    # 初始化待返回的预设响应列表与调用记录
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls = 0
        self.last_usage: TokenUsage | None = None

    # 异步消费一条预设响应，并记录调用次数
    async def complete(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AssistantMessage:
        del context, options
        self.calls += 1
        text = self._responses.pop(0)
        return AssistantMessage.from_text(text, stop_reason="stop", usage=self.last_usage)

    # 异步流式包装 complete 的结果供通用客户端协议消费
    async def stream(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AsyncIterator[AssistantMessageEvent]:
        msg = await self.complete(context, options)
        yield TextDelta(content_index=0, text=msg.text, partial=msg)
        yield StreamDone(reason="stop", message=msg, usage=msg.usage)

    # 异步关闭空操作
    async def aclose(self) -> None:
        return None


# 测试 3：SessionCompactor 动态红线触发、小窗口短轮次应急选批、防陈旧循环、服务端优先、无 usage 兜底、纯动态模式与无锁 ContextVar 隔离
async def test_session_compactor_dynamic_redline_emergency_batch_and_staleness_guards(tmp_path: Path) -> None:
    kimi = ModelProfile(name="kimi", base_url="https://x/v1", model="moonshot-v1-8k", context_window=8192)
    state = await StateStore.open(tmp_path / "comp.sqlite3")
    try:
        comp_llm = _StaticCompactorLLM(
            [
                json.dumps({"session_summary": "第1轮已完成讨论。"}, ensure_ascii=False),
                json.dumps({"session_summary": "合并前两轮摘要。"}, ensure_ascii=False),
            ]
        )
        compactor = SessionCompactor(state, comp_llm, model_profile=kimi)
        assert not hasattr(compactor, "_state_lock")
        assert not hasattr(compactor, "_usage_local")

        # 1. 仅 2 条消息（1 轮）时即使超红线也绝不抽空全部消息
        await state.append_turn("s-small", "短问题1", "短回答1")
        compactor.observe_prompt_tokens("s-small", 7000, compacted_until_id=0)
        assert await compactor.select_batch("s-small") is None

        # 2. 追加到 4 条消息（2 轮），仍低于 max_active_messages=40 与 keep_recent(12)+min_batch(8)
        await state.append_turn("s-small", "短问题2", "短回答2")
        compactor.observe_prompt_tokens("s-small", 5000, compacted_until_id=0)
        assert await compactor.select_batch("s-small") is None
        compactor.observe_prompt_tokens("s-small", 6200, compacted_until_id=0)
        triggered = await compactor.select_batch("s-small")
        assert triggered is not None
        _, batch_4 = triggered
        assert len(batch_4) == 2
        assert batch_4[0]["role"] == "user" and batch_4[-1]["role"] == "assistant"

        # 3. 追加到 6 条消息（3 轮），触发应急选批时保持完整轮次对齐并至少保留最新 1 轮（2 条）
        await state.append_turn("s-small", "短问题3", "短回答3")
        compactor.observe_prompt_tokens("s-small", 6200, compacted_until_id=0)
        triggered_6 = await compactor.select_batch("s-small")
        assert triggered_6 is not None
        _, batch_6 = triggered_6
        assert len(batch_6) in {2, 4}
        assert batch_6[-1]["role"] == "assistant"
        assert 6 - len(batch_6) >= 2

        # 4. compact_once 成功后必须清理该会话已观测 token，立即再次 select_batch 不得重复触发
        res = await compactor.compact_once("s-small")
        assert res is not None and res.compacted_messages == len(batch_6)
        assert await compactor.select_batch("s-small") is None

        # 5. 防陈旧迟到写入：数据库游标已前进 (>0)，若迟到任务以 compacted_until_id=0 报告高 token 不得误触发
        compactor.observe_prompt_tokens("s-small", 7500, compacted_until_id=0)
        assert await compactor.select_batch("s-small") is None
        for bad_tok in (True, 0, -10):
            with pytest.raises(ValueError, match="prompt_tokens"):
                compactor.observe_prompt_tokens("s-bad", bad_tok, compacted_until_id=0)  # type: ignore[arg-type]
        for bad_until in (True, -1):
            with pytest.raises(ValueError, match="compacted_until_id"):
                compactor.observe_prompt_tokens("s-bad", 1000, compacted_until_id=bad_until)  # type: ignore[arg-type]

        # 6. 服务端真实值优先 & 无 usage 本地文本估算兜底
        for i in range(4):
            await state.append_turn("s-fallback", f"中文长问题{i}：" + ("测试内容" * 800), f"中文长回答{i}：" + ("结果说明" * 800))
        _, active_fb = await state.get_context_snapshot("s-fallback")
        assert estimate_active_tokens(active_fb) >= 6144
        # 服务端显式报 3000 < 6144 时压过本地估算不触发
        compactor.observe_prompt_tokens("s-fallback", 3000, compacted_until_id=0)
        assert await compactor.select_batch("s-fallback") is None
        # 无任何观测时回退本地估算触发压缩
        compactor.clear_observed_prompt_tokens("s-fallback")
        assert await compactor.select_batch("s-fallback") is not None

        # 服务端上报 6500 >= 6144 时即使本地文本极短（系统提示/工具定义占满）也立刻触发
        await state.append_turn("s-sysheavy", "hi", "ok")
        await state.append_turn("s-sysheavy", "next", "done")
        assert await compactor.select_batch("s-sysheavy") is None
        compactor.observe_prompt_tokens("s-sysheavy", 6500, compacted_until_id=0)
        assert await compactor.select_batch("s-sysheavy") is not None

        # 7. 纯动态模式（max_active_messages=None, max_active_chars=None）忽略条数和字数上限
        pure_comp = SessionCompactor(
            state,
            comp_llm,
            policy=CompactionPolicy(
                max_active_messages=None,
                max_active_chars=None,
                keep_recent_messages=2,
                min_batch_messages=2,
                reserve_tokens=2048,
            ),
            model_profile=kimi,
        )
        for i in range(50):
            await state.append_turn("s-pure", f"q{i}", f"a{i}")
        # 每条仅 2 字符，远低于 6144 token 红线，纵使有 100 条也不触发
        assert await pure_comp.select_batch("s-pure") is None
        pure_comp.observe_prompt_tokens("s-pure", 6200, compacted_until_id=0)
        assert await pure_comp.select_batch("s-pure") is not None

        # 8. observe_prompt_tokens 有界 LRU 淘汰（超过 MAX_OBSERVED_SESSIONS=256）
        for idx in range(MAX_OBSERVED_SESSIONS + 20):
            compactor.observe_prompt_tokens(f"lru-{idx}", 1000, compacted_until_id=0)
        assert len(compactor._observed_tokens) <= MAX_OBSERVED_SESSIONS  # noqa: SLF001
        assert "lru-0" not in compactor._observed_tokens  # noqa: SLF001
        assert f"lru-{MAX_OBSERVED_SESSIONS + 19}" in compactor._observed_tokens  # noqa: SLF001

        # 9. ContextVar 并发隔离验证：两会话并发压缩使用不同延迟与不同 usage，互不串台
        for cid in ("cv-a", "cv-b"):
            await state.append_turn(cid, f"{cid}-q1", f"{cid}-a1")
            await state.append_turn(cid, f"{cid}-q2", f"{cid}-a2")

        # 按会话内容返回不同延迟与不同 TokenUsage 的异步测试模型
        class _ConcurrentUsageLLM:
            last_usage: TokenUsage | None = None

            # 异步产出不同延迟的压缩摘要与各自 TokenUsage
            async def stream(
                self,
                context: Context,
                options: StreamOptions | None = None,
            ) -> AsyncIterator[AssistantMessageEvent]:
                del options
                body = str(context.messages[0])
                if "cv-a" in body:
                    await asyncio.sleep(0.03)
                    usage = TokenUsage(prompt_tokens=111, completion_tokens=11)
                    summary = "摘要A"
                else:
                    await asyncio.sleep(0.005)
                    usage = TokenUsage(prompt_tokens=222, completion_tokens=22)
                    summary = "摘要B"
                msg = AssistantMessage.from_text(
                    json.dumps({"session_summary": summary}, ensure_ascii=False),
                    stop_reason="stop",
                    usage=usage,
                )
                yield StreamDone(reason="stop", message=msg, usage=usage)

            # 满足 ModelInvoker 协议
            async def complete(
                self,
                context: Context,
                options: StreamOptions | None = None,
            ) -> AssistantMessage:
                async for ev in self.stream(context, options):
                    if isinstance(ev, StreamDone):
                        return ev.message
                raise AssertionError("unreachable")

            # 空关闭
            async def aclose(self) -> None:
                return None

        cv_comp = SessionCompactor(
            state,
            _ConcurrentUsageLLM(),
            policy=CompactionPolicy(max_active_messages=4, keep_recent_messages=2, min_batch_messages=2),
        )

        # 在各自独立协程上下文中压缩并立即读取 last_usage，验证零串台
        async def _run_and_read(cid: str) -> int:
            out = await cv_comp.compact_once(cid)
            assert out is not None
            assert cv_comp.last_usage is not None
            return cv_comp.last_usage.prompt_tokens

        tok_a, tok_b = await asyncio.gather(_run_and_read("cv-a"), _run_and_read("cv-b"))
        assert (tok_a, tok_b) == (111, 222)
    finally:
        await state.close()


# 测试 3b：evals._build_compaction_policy 支持 None 上限与 reserve_tokens 并拒绝布尔值
def test_evals_build_compaction_policy_supports_none_limits_and_rejects_bools() -> None:
    from evals.memory_eval import _build_compaction_policy

    eval_pol = _build_compaction_policy(
        {
            "max_active_messages": None,
            "max_active_chars": None,
            "reserve_tokens": 2048,
            "keep_recent_messages": 2,
            "min_batch_messages": 2,
        }
    )
    assert eval_pol.max_active_messages is None
    assert eval_pol.max_active_chars is None
    assert eval_pol.reserve_tokens == 2048
    with pytest.raises(ValueError, match="整数"):
        _build_compaction_policy({"reserve_tokens": True})


# 测试 4：AssistantApp 全链路联动、双模型隔离、reload_llm 热切换、取消防污染与多步峰值观测
async def test_app_dynamic_redline_dual_model_reload_and_multistep_peak(tmp_path: Path) -> None:
    from personal_assistant.assistant.app import AssistantApp, build_app
    from personal_assistant.assistant.mailbox import TurnAbortedError

    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    (cfg_dir / "tools.json").write_text(
        json.dumps(
            {
                "enabled_tools": ["list_files"],
                "plugins": ["plugins"],
                "files": {"read_roots": ["data/memory"], "write_root": "data/workspace"},
                "commands": [],
            }
        ),
        encoding="utf-8",
    )

    # 1. 离线内存纯异步 ApiProvider + ModelClient(8192)：第 2 轮返回 6500 prompt_tokens 自动触发后台压缩
    recorded_usages = [
        TokenUsage(prompt_tokens=1800, completion_tokens=20),
        TokenUsage(prompt_tokens=6500, completion_tokens=30),
    ]
    comp_replies = [json.dumps({"session_summary": "前两轮已完成 8K 窗口测试。"}, ensure_ascii=False)]

    # 离线模拟 OpenAI 协议纯异步翻译器（仅产出预设文本与 usage）
    class _StubProvider:
        api = "stub-dyn"

        # 异步流式产生固定文本回复并附带队列中的 TokenUsage
        async def stream(
            self,
            model: ModelProfile,
            context: Context,
            options: StreamOptions | None = None,
        ) -> AsyncIterator[AssistantMessageEvent]:
            del options
            if "后台会话压缩器" in context.system_prompt:
                txt = comp_replies.pop(0)
                usage = TokenUsage(prompt_tokens=200, completion_tokens=20)
            else:
                txt = f"来自 {model.name} 的答复"
                usage = recorded_usages.pop(0) if recorded_usages else TokenUsage(prompt_tokens=500, completion_tokens=10)
            msg = AssistantMessage.from_text(txt, stop_reason="stop", usage=usage)
            yield TextDelta(content_index=0, text=txt, partial=msg)
            yield StreamDone(reason="stop", message=msg, usage=usage)

        # 异步关闭空实现
        async def aclose(self) -> None:
            return None

    reg = ApiProviderRegistry()
    reg.register(_StubProvider())
    fg_profile = ModelProfile(
        name="fg-kimi",
        api="stub-dyn",
        base_url="http://127.0.0.1:9999/v1",
        model="moonshot-v1-8k",
        api_key="sk-fg",
        context_window=8192,
    )
    bg_profile = ModelProfile(
        name="bg-ds",
        api="stub-dyn",
        base_url="http://127.0.0.1:9999/v1",
        model="deepseek-chat",
        api_key="sk-bg",
        context_window=65536,
    )
    app = await AssistantApp.create(
        data_root=tmp_path / "data_fg",
        llm=ModelClient(profile=fg_profile, registry=reg),
        compactor_llm=ModelClient(profile=bg_profile, registry=reg),
        auto_consolidate=False,
        auto_compact=True,
    )
    try:
        comp_st = (await app.status())["compaction"]
        assert isinstance(comp_st, dict)
        assert comp_st["context_window"] == 8192
        assert comp_st["reserve_tokens"] == 2048
        assert comp_st["redline_tokens"] == 6144
        # 双模型隔离：compactor 必须按前台模型 8192 算红线，而非后台 65536
        assert app.compactor.model_profile is fg_profile

        r1 = await app.chat("第一轮问题", chat_id="dyn-1")
        assert r1["compaction_scheduled"] is False
        r2 = await app.chat("第二轮超红线问题", chat_id="dyn-1")
        assert r2["compaction_scheduled"] is True
        await app.wait_for_compaction(timeout=5.0)
        assert (await app.state.get_compaction("dyn-1"))["compacted_until_id"] == 2
        assert await app.compactor.select_batch("dyn-1") is None
    finally:
        await app.aclose()

    # 2. reload_llm 热切换同步刷新 compactor.model_profile 与 status()['compaction']，失败时零污染
    dsl_path = cfg_dir / "models.dsl"
    dsl_path.write_text(
        "default claude\n"
        "model claude {\n  api anthropic-messages\n  base_url https://api.anthropic.com\n  model claude-sonnet-4-5\n  api_key sk-ant\n  reasoning high\n  context_window 200000\n}\n"
        "add kimi sk-kimi\n",
        encoding="utf-8",
    )
    app_reload = await build_app(data_root=tmp_path / "data_reload", config_root=cfg_dir, project_root=REPO_ROOT)
    try:
        st_before = (await app_reload.status())["compaction"]
        assert isinstance(st_before, dict)
        assert st_before["context_window"] == 200000
        assert st_before["reserve_tokens"] == 20480
        assert st_before["redline_tokens"] == 179520

        app_reload.reload_llm(model_name="kimi")
        st_after = (await app_reload.status())["compaction"]
        assert isinstance(st_after, dict)
        assert st_after["context_window"] == 8192
        assert st_after["reserve_tokens"] == 2048
        assert st_after["redline_tokens"] == 6144

        with pytest.raises(ValueError, match="ghost"):
            app_reload.reload_llm(model_name="ghost")
        st_unchanged = (await app_reload.status())["compaction"]
        assert isinstance(st_unchanged, dict)
        assert st_unchanged["context_window"] == 8192
    finally:
        await app_reload.aclose()

    # 3. 多步 ReAct 峰值观测（含步 3 熔断 usage=None）、reset_session_prompt 清理与 abort 不污染
    @tool(description="返回固定文本", parameters={"x": "输入"})
    def ping_dyn(x: str) -> str:
        return f"pong:{x}"

    react_steps = [0]

    # 模拟 3 步 ReAct + 第 3 步超长截断降级（usage=None）以及可被中断的异步流式响应
    class _MultiStepProvider:
        api = "stub-react"

        # 根据轮次步数或消息内容异步返回带工具调用与不同 TokenUsage 的响应
        async def stream(
            self,
            model: ModelProfile,
            context: Context,
            options: StreamOptions | None = None,
        ) -> AsyncIterator[AssistantMessageEvent]:
            del model, options
            if "后台会话压缩器" in context.system_prompt:
                summary_msg = AssistantMessage.from_text(
                    json.dumps({"session_summary": "多步峰值触发的压缩摘要。"}, ensure_ascii=False),
                    stop_reason="stop",
                )
                yield TextDelta(content_index=0, text=summary_msg.text, partial=summary_msg)
                yield StreamDone(reason="stop", message=summary_msg)
                return

            react_steps[0] += 1
            step = react_steps[0]
            if step == 1:
                msg = AssistantMessage.from_text(
                    "第一轮正常结束",
                    stop_reason="stop",
                    usage=TokenUsage(prompt_tokens=2000, completion_tokens=10),
                )
                yield TextDelta(content_index=0, text=msg.text, partial=msg)
                yield StreamDone(reason="stop", message=msg, usage=msg.usage)
            elif step == 2:
                msg = AssistantMessage(
                    blocks=(ToolCall(id="c1", name="ping_dyn", arguments='{"x": "1"}'),),
                    stop_reason="toolUse",
                    usage=TokenUsage(prompt_tokens=3000, completion_tokens=10),
                )
                yield StreamDone(reason="toolUse", message=msg, usage=msg.usage)
            elif step == 3:
                msg = AssistantMessage(
                    blocks=(ToolCall(id="c2", name="ping_dyn", arguments='{"x": "2"}'),),
                    stop_reason="toolUse",
                    usage=TokenUsage(prompt_tokens=6400, completion_tokens=10),
                )
                yield StreamDone(reason="toolUse", message=msg, usage=msg.usage)
            else:
                msg = AssistantMessage(
                    blocks=(ToolCall(id="c3", name="ping_dyn", arguments='{"x": "trunc'),),
                    stop_reason="length",
                    usage=None,
                )
                yield StreamDone(reason="length", message=msg, usage=None)

        # 异步关闭空实现
        async def aclose(self) -> None:
            return None

    reg_react = ApiProviderRegistry()
    reg_react.register(_MultiStepProvider())
    app_peak = await AssistantApp.create(
        data_root=tmp_path / "data_peak",
        llm=ModelClient(
            profile=ModelProfile(
                name="peak-8k",
                api="stub-react",
                base_url="http://127.0.0.1:9999/v1",
                model="moonshot-v1-8k",
                api_key="sk-peak",
                context_window=8192,
            ),
            registry=reg_react,
        ),
        auto_consolidate=False,
        auto_compact=True,
    )
    app_peak._tool_registry.register(ping_dyn)  # noqa: SLF001
    try:
        await app_peak.chat("第 1 轮热身", chat_id="peak-1")
        # 第 2 轮中 step2=3000 -> step3=6400 -> step4 length截断(usage=None) 自动收束，峰值必须保留 6400
        turn_peak = await app_peak.chat("第 2 轮多步", chat_id="peak-1")
        assert turn_peak["compaction_scheduled"] is True
        await app_peak.wait_for_compaction(timeout=5.0)
        assert (await app_peak.state.get_compaction("peak-1"))["compacted_until_id"] == 2

        # 验证 reset_session_prompt 清空单会话/全局观测 token，且已产生高额 usage 后在途中止的回合绝不写入观测
        app_peak.compactor.observe_prompt_tokens("reset-1", 6500, compacted_until_id=0)
        app_peak.compactor.observe_prompt_tokens("reset-2", 6500, compacted_until_id=0)
        await app_peak.reset_session_prompt("reset-1")
        assert "reset-1" not in app_peak.compactor._observed_tokens  # noqa: SLF001
        assert "reset-2" in app_peak.compactor._observed_tokens  # noqa: SLF001
        await app_peak.reset_session_prompt(None)
        assert app_peak.compactor._observed_tokens == {}  # noqa: SLF001

        # 工具执行期间调用 app.abort_turn 并让出控制权，验证在途中止不落盘、不污染观测且绝不进入步 2
        @tool(description="触发中途中止", parameters={"x": "输入"})
        async def trigger_mid_abort(x: str) -> str:
            app_peak.abort_turn("abort-mid", reason="工具执行期触发取消")
            await asyncio.sleep(0)
            return f"aborted:{x}"

        app_peak._tool_registry.register(trigger_mid_abort)  # noqa: SLF001
        abort_provider_calls = [0]

        # 模拟步 1 返回高 usage + 工具调用、确认在途中止拦截后续请求的纯异步测试翻译器
        class _MidAbortProvider:
            api = "stub-mid-abort"

            # 步 1 产出工具调用与高 prompt_tokens，绝不进入步 2
            async def stream(
                self,
                model: ModelProfile,
                context: Context,
                options: StreamOptions | None = None,
            ) -> AsyncIterator[AssistantMessageEvent]:
                del model, context, options
                abort_provider_calls[0] += 1
                msg = AssistantMessage(
                    blocks=(ToolCall(id="c-abort", name="trigger_mid_abort", arguments='{"x": "mid"}'),),
                    stop_reason="toolUse",
                    usage=TokenUsage(prompt_tokens=6800, completion_tokens=10),
                )
                yield StreamDone(reason="toolUse", message=msg, usage=msg.usage)

            # 异步关闭空实现
            async def aclose(self) -> None:
                return None

        reg_abort = ApiProviderRegistry()
        reg_abort.register(_MidAbortProvider())
        app_peak.llm = ModelClient(
            profile=ModelProfile(
                name="abort-8k",
                api="stub-mid-abort",
                base_url="http://127.0.0.1:9999/v1",
                model="moonshot-v1-8k",
                api_key="sk-abort",
                context_window=8192,
            ),
            registry=reg_abort,
        )
        with pytest.raises(TurnAbortedError):
            await app_peak.chat("在途中止请求", chat_id="abort-mid")
        assert abort_provider_calls[0] == 1
        assert await app_peak.state.count_messages("abort-mid") == 0
        assert "abort-mid" not in app_peak.compactor._observed_tokens  # noqa: SLF001
    finally:
        await app_peak.aclose()
