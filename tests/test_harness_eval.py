"""Harness 护栏与上下文韧性离线评测 CLI 与报告契约冒烟测试。"""
from __future__ import annotations

import json
from pathlib import Path

from evals import HarnessScenario, build_harness_scenarios, evaluate_harness, main


# 模拟恒定断言失败的回归探针场景执行器
async def _always_fail(_tmp: Path, _cfg: object) -> str:
    raise AssertionError("注入护栏回归失败")


# 验证 --mode harness 离线评测 16/16 全绿、JSON 分类账本及 --fail-under 红灯门禁
def test_harness_eval_cli_report_and_fail_under_gate(tmp_path: Path) -> None:
    scenarios = build_harness_scenarios()
    assert len(scenarios) == 16

    report_file = tmp_path / "harness-report.json"
    rc = main(["--mode", "harness", "--offline", "--fail-under", "1.0", "--output", str(report_file)])
    assert rc == 0
    report = json.loads(report_file.read_text(encoding="utf-8"))
    summary = report["summary"]
    assert report["mode"] == "harness"
    assert summary["total_cases"] == 16 and summary["passed_cases"] == 16 and summary["pass_rate"] == 1.0
    assert {k: v["passed"] for k, v in summary["by_category"].items()} == {
        "prompt_injection_and_ssrf": 4,
        "privilege_and_filesystem_isolation": 4,
        "context_resilience_and_kv_stability": 4,
        "tool_error_recovery_and_cancellation": 4,
    }

    broken = (
        HarnessScenario("broken_case", "prompt_injection_and_ssrf", "回归红灯验真", _always_fail),
        scenarios[0],
    )
    failed_rep = evaluate_harness(scenarios=broken)
    assert failed_rep["summary"]["pass_rate"] == 0.5 and len(failed_rep["failures"]) == 1
