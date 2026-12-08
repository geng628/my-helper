"""系统量化基准评测模块（evals/system_bench.py）与 CLI --mode bench 全面确定性单元测试。"""
from __future__ import annotations

import asyncio
import json
import resource
import subprocess
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace

import pytest

from evals import (
    benchmark_async_kernel,
    benchmark_kv_prefix_ablation,
    benchmark_retrieval_scaling,
    benchmark_telegram_formatter,
    main,
    run_system_benchmark,
)
from evals.system_bench import _collect_benchmark_failures, _current_rss_mib
from personal_assistant.ai import (
    AssistantMessage,
    AssistantMessageEvent,
    Context,
    LLMNotConfigured,
    NoopModelClient,
    StreamDone,
    StreamOptions,
    TextDelta,
    TokenUsage,
    serialize_context,
)


# 计算两个字符串的最长公共前缀长度，供离线模拟前缀缓存模型精确计算 cached_tokens
def _lcp_len(left: str, right: str) -> int:
    for idx, (c1, c2) in enumerate(zip(left, right)):
        if c1 != c2:
            return idx
    return min(len(left), len(right))


# 离线前缀 KV 缓存模拟模型（实现 ModelInvoker）：按全局历史请求 serialize_context 最长公共前缀与 64-token 块对齐计算 cached_tokens
class _PrefixCachingMockLLM:
    # 初始化全局前缀缓存记录表、可选分片延迟、关闭标记与最近一次用量
    def __init__(self, *, block_tokens: int = 64, tail_delay_s: float = 0.0) -> None:
        self._block_tokens = block_tokens
        self._tail_delay_s = tail_delay_s
        self._seen_prompts: list[str] = []
        self.requests: list[Context] = []
        self.last_usage: TokenUsage | None = None
        self.closed = False

    # 按 2 字符≈1 token 估算请求 prompt_tokens 与 64-token 块对齐的模拟服务端 cached_tokens
    def _simulate_usage(self, context: Context, reply_text: str) -> TokenUsage:
        serialized = serialize_context(context)
        best_lcp_chars = max((_lcp_len(prev, serialized) for prev in self._seen_prompts), default=0)
        self._seen_prompts.append(serialized)
        self.requests.append(context)

        prompt_tokens = max(1, len(serialized) // 2)
        raw_cached = best_lcp_chars // 2
        aligned_cached = (raw_cached // self._block_tokens) * self._block_tokens
        cached_tokens = min(prompt_tokens, aligned_cached)
        completion_tokens = max(8, len(reply_text) // 2)
        return TokenUsage(
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
        )

    # 异步流式输出固定双段回复并携带精确模拟的服务端 TokenUsage
    async def stream(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AsyncIterator[AssistantMessageEvent]:
        del options
        turn_no = len(self.requests) + 1
        part1 = f"第 {turn_no} 轮技术复盘要点：单线程事件循环配合前缀冻结可显著降低重复计算。"
        part2 = "异步状态存储与隔离记忆文件保持稳定顺序追加，确保跨轮上下文一致且易于验证。"
        reply_text = part1 + part2
        usage = self._simulate_usage(context, reply_text)
        self.last_usage = usage
        msg = AssistantMessage.from_text(reply_text, stop_reason="stop", usage=usage)
        yield TextDelta(content_index=0, text=part1, partial=AssistantMessage.from_text(part1))
        if self._tail_delay_s > 0.0:
            await asyncio.sleep(self._tail_delay_s)
        yield TextDelta(content_index=0, text=part2, partial=msg)
        yield StreamDone(reason="stop", message=msg, usage=usage)

    # 异步非流式封装
    async def complete(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AssistantMessage:
        async for ev in self.stream(context, options):
            if isinstance(ev, StreamDone):
                return ev.message
        raise AssertionError("模拟模型未产出 StreamDone")

    # 标记底层模型资源已由调用方关闭
    async def aclose(self) -> None:
        self.closed = True


# 测试基准 A：仓内 40 题对照、可选 LoCoMo 对照与多规模合成语料扩展性压测及增量刷新验真
def test_benchmark_retrieval_scaling_accuracy_and_corpus_growth(tmp_path: Path) -> None:
    # 构造迷你 LoCoMo 风格测试集，同步覆盖 locomo_search 启用分支
    mini_locomo_data = tmp_path / "mini_locomo_data"
    (mini_locomo_data / "memory").mkdir(parents=True)
    (mini_locomo_data / "memory" / "locomo_c1_s01.md").write_text(
        "# LoCoMo c1 Session 1\n- [D1:1] Alice: We switched the Atlas router port to 9092 yesterday.\n",
        encoding="utf-8",
    )
    mini_locomo_cases = tmp_path / "mini_locomo_cases.jsonl"
    mini_locomo_cases.write_text(
        json.dumps(
            {
                "id": "locomo-mini-1",
                "category": "single-hop",
                "query": "What port did Alice switch the Atlas router to?",
                "answerable": True,
                "expected_sources": [
                    {
                        "path": "data/memory/locomo_c1_s01.md",
                        "quote": "[D1:1] Alice: We switched the Atlas router port to 9092",
                    }
                ],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    report = benchmark_retrieval_scaling(
        scales=(20, 60),
        queries=8,
        limit=5,
        seed=42,
        locomo_data_dir=mini_locomo_data,
        locomo_cases_path=mini_locomo_cases,
    )

    sample = report["accuracy"]["sample_cases"]
    assert sample["available"] is True
    assert sample["total_cases"] == 40
    assert sample["fts5_bm25"]["pass_rate"] >= 0.90
    assert sample["linear"]["pass_rate"] > 0.0
    assert sample["fts5_bm25"]["negative_clean_rate"] is not None
    assert sample["fts5_bm25"]["mean_latency_ms"] >= 0.0

    locomo = report["accuracy"]["locomo_search"]
    assert locomo["available"] is True
    assert locomo["corpus_files"] == 1
    assert locomo["total_cases"] == 1
    assert locomo["fts5_bm25"]["pass_rate"] == 1.0

    scaling = report["scaling"]
    assert scaling["seed"] == 42
    assert scaling["queries"] == 8
    assert "iter_searchable_files" in str(scaling["methodology"])
    assert len(scaling["scales"]) == 2
    for expected_docs, row in zip((20, 60), scaling["scales"], strict=True):
        assert row["num_docs"] == expected_docs
        assert row["avg_doc_bytes"] >= 2500
        assert 0.05 <= float(row["avg_query_term_df_ratio"]) <= 0.45
        lin = row["linear"]
        fts = row["fts5_bm25"]
        assert lin["top5_hit_rate"] >= 0.75
        assert fts["top5_hit_rate"] >= 0.90
        assert fts["index_build_ms"] > 0.0
        assert fts["incremental_reindex_ms"] >= 0.0
        assert fts["incremental_hit"] is True
        assert fts["p50_ms"] >= 0.0
        assert fts["p95_ms"] >= fts["p50_ms"]
        assert fts["p99_ms"] >= fts["p95_ms"]
        assert row["speedup_p95"] > 0.0

    with pytest.raises(ValueError, match="scales"):
        benchmark_retrieval_scaling(scales=())


# 测试基准 B：流式取消（含 /new 场景）、沙箱双层进程组取消、并发心跳与资源水位及 Telegram 排版微基准
def test_benchmark_async_kernel_and_telegram_formatter() -> None:
    report = benchmark_async_kernel(
        cancel_runs=3,
        subprocess_cancel_runs=2,
        concurrencies=(1, 4),
        formatter_iterations=20,
    )

    stream_c = report["stream_cancellation"]
    assert stream_c["runs"] == 3
    assert stream_c["count"] == 3
    assert stream_c["p50_ms"] >= 0.0
    assert stream_c["p95_ms"] >= stream_c["p50_ms"]
    assert stream_c["max_ms"] >= stream_c["p95_ms"]
    assert stream_c["dirty_messages_persisted"] == 0
    assert stream_c["spurious_deliveries"] == 0
    assert stream_c["server_active_clients_after_cancel"] == 0
    new_sess = stream_c["start_new_session"]
    assert new_sess["runs"] >= 1
    assert new_sess["dirty_messages_persisted"] == 0
    assert new_sess["drained_pending_verified"] is True

    sub_c = report["subprocess_cancellation"]
    assert sub_c["runs"] == 2
    assert sub_c["stopped_ok_count"] == 2
    assert sub_c["pre_stop_liveness_verified"] is True
    assert sub_c["orphans_remaining"] == 0
    assert sub_c["p50_ms"] >= 0.0
    assert sub_c["max_ms"] >= sub_c["p95_ms"]

    conc = report["concurrency_scaling"]
    assert conc["max_threads_delta_under_load"] == 0
    assert len(conc["levels"]) == 2
    for expected_c, lv in zip((1, 4), conc["levels"], strict=True):
        assert lv["concurrency"] == expected_c
        assert lv["wall_ms"] > 0.0
        assert lv["turns_per_sec"] > 0.0
        assert lv["heartbeat_samples"] >= 1
        assert lv["event_loop_lag_p50_ms"] >= 0.0
        assert lv["event_loop_lag_p95_ms"] >= lv["event_loop_lag_p50_ms"]
        assert lv["event_loop_lag_max_ms"] >= lv["event_loop_lag_p95_ms"]
        assert lv["threads_before"] >= 1
        assert lv["threads_peak"] >= lv["threads_before"]
        assert lv["threads_delta_under_load"] == 0
        assert lv["tracemalloc_peak_mib"] >= 0.0
        assert lv["rss_mib"] > 0.0
        assert lv["all_replies_complete"] is True
        assert lv["crosstalk_count"] == 0

    fmt = report["telegram_formatter"]
    assert fmt["iterations"] == 20
    assert fmt["chunks_per_render"] >= 1
    assert fmt["p50_ms"] >= 0.0
    assert fmt["p95_ms"] >= fmt["p50_ms"]
    assert fmt["msgs_per_sec"] > 0.0
    assert fmt["all_valid_utf16_chunks"] is True
    assert fmt["validation_errors"] == []

    # 验证独立入口 benchmark_telegram_formatter 可直接调用
    standalone_fmt = benchmark_telegram_formatter(iterations=5)
    assert standalone_fmt["iterations"] == 5
    assert standalone_fmt["all_valid_utf16_chunks"] is True


# 测试基准 C：端到端 KV Cache 前缀冻结消融（基于 serialize_context 最长公共前缀模拟服务端缓存命中）
def test_benchmark_kv_prefix_ablation_frozen_beats_unfrozen() -> None:
    mock_llm = _PrefixCachingMockLLM(block_tokens=64, tail_delay_s=0.025)
    report = benchmark_kv_prefix_ablation(mock_llm, turns=5, nonce="bench-unit-42", live=False)

    assert report["executed"] is True
    assert report["live"] is False
    assert report["turns"] == 5
    assert report["nonce"] == "bench-unit-42"
    assert report["tools_count"] >= 10
    assert report["initial_system_chars"] >= 2000
    assert report["initial_context_chars"] >= 6000
    assert report["initial_prompt_tokens"] >= 1500
    assert mock_llm.closed is False

    unfrozen = report["unfrozen_prefix"]
    frozen = report["frozen_prefix"]
    cmp_data = report["comparison"]

    assert unfrozen["turns"] == 5
    assert frozen["turns"] == 5
    assert unfrozen["total_tool_calls"] == 0
    assert frozen["total_tool_calls"] == 0
    assert len(unfrozen["per_turn"]) == 5
    assert len(frozen["per_turn"]) == 5

    # 双组首轮均严格独立冷启动（0 缓存借用）；frozen_prefix 全程 0 次前缀断档，unfrozen_prefix 触发 4 次 system 断档
    assert frozen["per_turn"][0]["cached_tokens"] == 0
    assert unfrozen["per_turn"][0]["cached_tokens"] == 0
    assert frozen["prefix_breaks"] == 0
    assert unfrozen["prefix_breaks"] == 4
    assert all(turn["break_section"] == "append" for turn in frozen["per_turn"][1:])
    assert all(turn["break_section"] == "system" for turn in unfrozen["per_turn"][1:])

    # 服务端缓存命中率、未命中输入 Token 节省比例与估算输入费用节省比例均为显著正向收益
    assert float(frozen["server_cache_hit_rate"]) > float(unfrozen["server_cache_hit_rate"])
    assert float(frozen["mean_prefix_reuse_rate"]) > float(unfrozen["mean_prefix_reuse_rate"])
    assert float(cmp_data["uncached_input_tokens_saved_pct"]) > 0.0
    assert float(cmp_data["estimated_input_cost_saved_pct"]) > 0.0
    assert cmp_data["cache_hit_price_ratio"] == 0.1
    assert "0.1" in str(cmp_data["pricing_assumption"])
    assert cmp_data["prefix_breaks_eliminated"] == 4

    # 校验单轮 TTFT（严格早于尾分片延迟后的 total_ms）与全量时长均已采样
    for arm in (unfrozen, frozen):
        assert arm["mean_ttft_ms"] >= 0.0
        assert arm["p95_ttft_ms"] >= arm["p50_ttft_ms"]
        for row in arm["per_turn"]:
            assert row["prompt_tokens"] > 0
            assert row["completion_tokens"] > 0
            assert row["ttft_ms"] >= 0.0
            assert row["total_ms"] >= row["ttft_ms"] + 15.0

    # 校验非法输入拦截
    with pytest.raises(LLMNotConfigured):
        benchmark_kv_prefix_ablation(NoopModelClient(), turns=4)
    with pytest.raises(ValueError, match="turns"):
        benchmark_kv_prefix_ablation(mock_llm, turns=1)


# 测试 evals/cli.py --mode bench 离线全链路、--output 报告完整性、--live-kv-ablation 注入与参数守卫
def test_cli_bench_mode_and_report_schema(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out_file = tmp_path / "bench_report.json"
    code = main(
        [
            "--mode",
            "bench",
            "--bench-scales",
            "15,30",
            "--bench-queries",
            "4",
            "--bench-concurrencies",
            "1,3",
            "--cancel-runs",
            "2",
            "--subprocess-cancel-runs",
            "1",
            "--formatter-iters",
            "10",
            "--output",
            str(out_file),
        ]
    )
    assert code == 0
    assert out_file.is_file()

    report = json.loads(out_file.read_text(encoding="utf-8"))
    assert report["mode"] == "bench"
    assert isinstance(report["git_commit"], str) and report["git_commit"]
    assert isinstance(report["timestamp"], str) and report["timestamp"]
    env = report["environment"]
    assert env["python_version"]
    assert env["platform"]
    assert env["machine"]
    assert env["cpu_count"] >= 1
    assert report["failures"] == []
    assert report["kv_prefix_ablation"]["executed"] is False
    assert report["kv_prefix_ablation"]["live"] is False
    assert len(report["retrieval_scaling"]["scaling"]["scales"]) == 2
    assert len(report["async_kernel"]["concurrency_scaling"]["levels"]) == 2
    assert report["summary"]["stream_cancel_dirty_messages"] == 0
    assert report["summary"]["subprocess_orphans_remaining"] == 0
    assert report["summary"]["telegram_formatter_valid"] is True

    # 测试 --live-kv-ablation 接入：通过 monkeypatch 注入离线前缀模拟模型，验证 CLI 调度与自动 aclose
    live_mock = _PrefixCachingMockLLM(block_tokens=64)
    monkeypatch.setattr("evals.cli._build_eval_llm", lambda *_args, **_kwargs: live_mock)
    live_out = tmp_path / "bench_live_report.json"
    live_code = main(
        [
            "--mode",
            "bench",
            "--bench-scales",
            "10",
            "--bench-queries",
            "3",
            "--bench-concurrencies",
            "1",
            "--cancel-runs",
            "1",
            "--subprocess-cancel-runs",
            "1",
            "--formatter-iters",
            "5",
            "--live-kv-ablation",
            "--kv-turns",
            "3",
            "--output",
            str(live_out),
        ]
    )
    assert live_code == 0
    assert live_mock.closed is True
    live_report = json.loads(live_out.read_text(encoding="utf-8"))
    assert live_report["kv_prefix_ablation"]["executed"] is True
    assert live_report["kv_prefix_ablation"]["live"] is True
    assert live_report["kv_prefix_ablation"]["frozen_prefix"]["prefix_breaks"] == 0
    assert live_report["kv_prefix_ablation"]["comparison"]["uncached_input_tokens_saved_pct"] > 0.0

    # 校验参数边界与 safe_write_report 数据目录防污染守卫
    with pytest.raises(ValueError, match="必须同时指定"):
        main(["--mode", "bench", "--locomo-data", str(tmp_path)])
    with pytest.raises(ValueError, match="--bench-scales"):
        main(["--mode", "bench", "--bench-scales", "0,10"])

    repo_root = Path(__file__).resolve().parent.parent
    sample_data = repo_root / "evals" / "sample_data"
    with pytest.raises(ValueError, match="不能放在 --data-dir"):
        main(
            [
                "--mode",
                "bench",
                "--data-dir",
                str(sample_data),
                "--bench-scales",
                "10",
                "--bench-queries",
                "2",
                "--bench-concurrencies",
                "1",
                "--cancel-runs",
                "1",
                "--subprocess-cancel-runs",
                "1",
                "--formatter-iters",
                "5",
                "--output",
                str(sample_data / "bad_report.json"),
            ]
        )


# 测试总入口 run_system_benchmark 携带自定义 kv_llm 的完整组装结果
def test_run_system_benchmark_with_injected_kv_llm() -> None:
    mock_llm = _PrefixCachingMockLLM(block_tokens=64)
    report = run_system_benchmark(
        scales=(12,),
        queries=3,
        concurrencies=(1,),
        cancel_runs=1,
        subprocess_cancel_runs=1,
        formatter_iterations=5,
        kv_llm=mock_llm,
        kv_turns=3,
        kv_nonce="direct-run-nonce",
        git_commit="test-sha",
    )
    assert report["git_commit"] == "test-sha"
    assert report["failures"] == []
    assert report["summary"]["kv_prefix_ablation"]["executed"] is True
    assert report["summary"]["kv_prefix_ablation"]["prefix_breaks_frozen"] == 0
    assert report["summary"]["kv_prefix_ablation"]["uncached_input_tokens_saved_pct"] > 0.0


# 测试 _current_rss_mib 在回退 ru_maxrss 时严格区分 macOS(bytes) 与 Linux(KiB)，焊死 1024 倍跨平台回归风险
def test_current_rss_mib_ru_maxrss_fallback_darwin_vs_linux(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Path, "is_file", lambda _self: False)

    # 强制 ps 子进程失败以命中 ru_maxrss 回退路径
    def _fail_ps(*_args: object, **_kwargs: object) -> object:
        raise OSError("ps unavailable")

    monkeypatch.setattr(subprocess, "run", _fail_ps)

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(resource, "getrusage", lambda _who: SimpleNamespace(ru_maxrss=100 * 1024 * 1024))
    assert _current_rss_mib() == 100.0

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(resource, "getrusage", lambda _who: SimpleNamespace(ru_maxrss=100 * 1024))
    assert _current_rss_mib() == 100.0


# 测试 _collect_benchmark_failures 与 CLI --mode bench 面对脏消息/孤儿/串话/前缀断档/工具漂移必变红并返回退出码 1
def test_collect_benchmark_failures_and_cli_nonzero_exit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    bad_retrieval: dict[str, object] = {
        "scaling": {"scales": [{"num_docs": 50, "fts5_bm25": {"incremental_hit": False, "top5_hit_rate": 0.5}}]}
    }
    bad_async: dict[str, object] = {
        "stream_cancellation": {
            "dirty_messages_persisted": 2,
            "spurious_deliveries": 1,
            "server_active_clients_after_cancel": 1,
            "start_new_session": {"drained_pending_verified": False},
        },
        "subprocess_cancellation": {"pre_stop_liveness_verified": False, "orphans_remaining": 1},
        "concurrency_scaling": {"levels": [{"concurrency": 4, "all_replies_complete": False, "crosstalk_count": 2}]},
        "telegram_formatter": {"all_valid_utf16_chunks": False, "validation_errors": ["unclosed tag"]},
    }
    bad_kv: dict[str, object] = {
        "executed": True,
        "frozen_prefix": {"prefix_breaks": 3, "total_tool_calls": 1},
        "unfrozen_prefix": {"prefix_breaks": 3, "total_tool_calls": 2},
    }

    failures = _collect_benchmark_failures(bad_retrieval, bad_async, bad_kv)
    ids = {str(item["id"]) for item in failures}
    assert ids == {
        "retrieval-inc-50",
        "retrieval-hit-50",
        "async-stream-cancel-dirty",
        "async-stream-cancel-delivery",
        "async-stream-cancel-leak",
        "async-new-session-drain",
        "async-subprocess-precheck",
        "async-subprocess-orphans",
        "async-conc-incomplete-4",
        "async-conc-crosstalk-4",
        "telegram-formatter-invalid",
        "kv-frozen-prefix-break",
        "kv-frozen_prefix-tool-drift",
        "kv-unfrozen_prefix-tool-drift",
    }

    fake_report: dict[str, object] = {
        "mode": "bench",
        "git_commit": "bad-sha",
        "timestamp": "2026-11-20T00:00:00+00:00",
        "environment": {},
        "summary": {},
        "failures": failures,
    }
    monkeypatch.setattr("evals.cli.run_system_benchmark", lambda **_kwargs: fake_report)
    out = tmp_path / "failed_bench.json"
    rc = main(["--mode", "bench", "--output", str(out)])
    assert rc == 1
    assert out.is_file()
