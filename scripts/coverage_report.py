"""语句覆盖率检查入口：薄封装 pytest-cov，对 personal_assistant 与 plugins 执行单遍测试与覆盖率门禁。"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FAIL_UNDER: float = 85.0
COVERAGE_TARGETS: tuple[str, ...] = ("personal_assistant", "plugins")


# 构造单遍 pytest-cov 命令行参数（覆盖受控源码包并输出缺失行摘要）
def build_pytest_cov_cmd(
    *,
    fail_under: float | None = DEFAULT_FAIL_UNDER,
    pytest_args: list[str] | None = None,
) -> list[str]:
    extra = list(pytest_args or [])
    if extra and extra[0] == "--":
        extra = extra[1:]
    has_verbosity = any(arg in {"-q", "--quiet", "-v", "--verbose"} or arg.startswith("-vv") for arg in extra)
    cmd = [sys.executable, "-m", "pytest"]
    if not has_verbosity:
        cmd.append("-q")
    for target in COVERAGE_TARGETS:
        cmd.append(f"--cov={target}")
    cmd.append("--cov-report=term-missing:skip-covered")
    if fail_under is not None:
        cmd.append(f"--cov-fail-under={fail_under:g}")
    cmd.extend(extra)
    return cmd


# 解析命令行参数并委托 pytest-cov 执行单遍测试与覆盖率门禁校验
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run pytest-cov once over personal_assistant and plugins with a statement coverage gate."
    )
    parser.add_argument(
        "--fail-under",
        type=float,
        default=DEFAULT_FAIL_UNDER,
        help="Minimum total statement coverage percentage (0-100) required to pass (default: 85).",
    )
    args, remainder = parser.parse_known_args(argv)
    cmd = build_pytest_cov_cmd(fail_under=args.fail_under, pytest_args=remainder)
    proc = subprocess.run(cmd, cwd=REPO_ROOT, check=False)
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
