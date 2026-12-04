"""零第三方依赖的语句覆盖率统计脚本：基于 sys.settrace + threading.settrace 与 AST 可执行语句行分析。"""
from __future__ import annotations

import argparse
import ast
import sys
import threading
from pathlib import Path
from types import FrameType
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
TARGET_DIRS = ("personal_assistant", "plugins")


# 收集目标源码目录下全部受控 .py 文件的规范化绝对路径（跳过 __pycache__）
def _collect_target_files(repo_root: Path) -> list[Path]:
    files: list[Path] = []
    for rel_dir in TARGET_DIRS:
        root_dir = repo_root / rel_dir
        if not root_dir.is_dir():
            continue
        for py_file in sorted(root_dir.rglob("*.py")):
            if "__pycache__" in py_file.parts:
                continue
            files.append(py_file.resolve())
    return files


# 判断 AST 语句列表首项是否为文档字符串，返回需要跳过的前导下标
def _body_start_index(body: list[ast.stmt]) -> int:
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        return 1
    return 0


# 判断 AST 条件分支是否为 `if TYPE_CHECKING:` 或 `if typing.TYPE_CHECKING:`
def _is_type_checking_if(node: ast.If) -> bool:
    test = node.test
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    return (
        isinstance(test, ast.Attribute)
        and isinstance(test.value, ast.Name)
        and test.value.id == "typing"
        and test.attr == "TYPE_CHECKING"
    )


# 判断 AST 条件分支是否为 `if __name__ == "__main__":` 入口守卫
def _is_main_guard_if(node: ast.If) -> bool:
    test = node.test
    if not isinstance(test, ast.Compare) or len(test.ops) != 1 or len(test.comparators) != 1:
        return False
    if not isinstance(test.ops[0], ast.Eq):
        return False
    left, right = test.left, test.comparators[0]
    return (
        isinstance(left, ast.Name)
        and left.id == "__name__"
        and isinstance(right, ast.Constant)
        and right.value == "__main__"
    ) or (
        isinstance(right, ast.Name)
        and right.id == "__name__"
        and isinstance(left, ast.Constant)
        and left.value == "__main__"
    )


# 递归遍历 AST 语句块，提取全部可执行语句行号（排除文档字符串、TYPE_CHECKING 与 __main__ 块）
def _walk_stmt_list(stmts: list[ast.stmt], lines: set[int]) -> None:
    for stmt in stmts:
        if isinstance(stmt, ast.If) and (_is_type_checking_if(stmt) or _is_main_guard_if(stmt)):
            _walk_stmt_list(stmt.orelse, lines)
            continue

        lines.add(stmt.lineno)

        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = _body_start_index(stmt.body)
            _walk_stmt_list(stmt.body[start:], lines)
            continue

        for attr in ("body", "orelse", "finalbody"):
            sub = getattr(stmt, attr, None)
            if isinstance(sub, list):
                _walk_stmt_list(sub, lines)

        handlers = getattr(stmt, "handlers", None)
        if isinstance(handlers, list):
            for handler in handlers:
                _walk_stmt_list(handler.body, lines)

        cases = getattr(stmt, "cases", None)
        if isinstance(cases, list):
            for case in cases:
                _walk_stmt_list(case.body, lines)


# 解析单个 Python 文件的 AST 并返回全部可执行语句行号集合
def _executable_lines_for_file(py_file: Path) -> set[int]:
    source = py_file.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(py_file))
    lines: set[int] = set()
    start = _body_start_index(tree.body)
    _walk_stmt_list(tree.body[start:], lines)
    return lines


# 在主线程与工作线程同时挂载 trace 钩子运行 pytest，返回 (pytest_exit_code, 按文件聚合的已执行行号)
def _run_pytest_with_trace(
    repo_root: Path,
    target_files: list[Path],
) -> tuple[int, dict[Path, set[int]]]:
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    target_set = set(target_files)
    executed: dict[Path, set[int]] = {path: set() for path in target_files}
    filename_cache: dict[str, Path | None] = {}
    ignored_prefixes = tuple(
        str(Path(p).resolve())
        for p in (sys.prefix, sys.exec_prefix, repo_root / "tests")
        if p
    )

    # 将代码对象文件名映射为受控目标文件路径（非目标或系统路径缓存为 None 以跳过逐行追踪）
    def resolve_target(filename: str) -> Path | None:
        if filename in filename_cache:
            return filename_cache[filename]
        if not filename or filename.startswith("<") or filename.startswith(ignored_prefixes):
            filename_cache[filename] = None
            return None
        try:
            resolved = Path(filename).resolve()
        except OSError:
            filename_cache[filename] = None
            return None
        result = resolved if resolved in target_set else None
        filename_cache[filename] = result
        return result

    # 局部行追踪钩子：记录目标文件内每条实际执行语句的行号
    def trace_lines(frame: FrameType, event: str, arg: Any) -> Any:
        del arg
        if event == "line":
            resolved = filename_cache.get(frame.f_code.co_filename)
            if resolved is not None:
                executed[resolved].add(frame.f_lineno)
        return trace_lines

    # 全局函数调用追踪钩子：仅对受控源码目录挂载局部行追踪，消除测试/标准库逐行开销
    def trace_dispatch(frame: FrameType, event: str, arg: Any) -> Any:
        del arg
        if event == "call" and resolve_target(frame.f_code.co_filename) is not None:
            return trace_lines
        return None

    import pytest

    prev_sys_trace = sys.gettrace()
    prev_thread_trace = threading.gettrace() if hasattr(threading, "gettrace") else None
    sys.settrace(trace_dispatch)
    threading.settrace(trace_dispatch)
    try:
        exit_code = int(pytest.main(["-q", "--no-header"]))
    finally:
        threading.settrace(prev_thread_trace)
        sys.settrace(prev_sys_trace)

    return exit_code, executed


# 按覆盖率从低到高打印逐文件覆盖率明细表与汇总行，并返回总体语句覆盖率百分比
def _print_coverage_report(
    repo_root: Path,
    target_files: list[Path],
    executed: dict[Path, set[int]],
) -> float:
    rows: list[tuple[float, str, int, int, int, list[int]]] = []
    total_exec = 0
    total_covered = 0

    for py_file in target_files:
        exec_lines = _executable_lines_for_file(py_file)
        hit_lines = executed.get(py_file, set()) & exec_lines
        missed_lines = sorted(exec_lines - hit_lines)
        exec_count = len(exec_lines)
        covered_count = len(hit_lines)
        miss_count = len(missed_lines)
        pct = (covered_count / exec_count * 100.0) if exec_count else 100.0
        rel_path = py_file.relative_to(repo_root).as_posix()
        rows.append((pct, rel_path, exec_count, miss_count, covered_count, missed_lines))
        total_exec += exec_count
        total_covered += covered_count

    rows.sort(key=lambda item: (item[0], -item[3], item[1]))

    print(f"{'File':<56} {'Miss/Exec':>11} {'Cov%':>7}  Sample Missed")
    print("-" * 104)
    for pct, rel_path, exec_count, miss_count, _, missed_lines in rows:
        sample = ", ".join(str(ln) for ln in missed_lines[:12])
        if len(missed_lines) > 12:
            sample += ", ..."
        miss_exec = f"{miss_count}/{exec_count}"
        print(f"{rel_path:<56} {miss_exec:>11} {pct:>6.2f}%  {sample}")
    print("-" * 104)

    total_miss = total_exec - total_covered
    total_cov = (total_covered / total_exec * 100.0) if total_exec else 100.0
    print(f"TOTAL_STMT_COV={total_cov:.2f}% (covered={total_covered}/{total_exec}, miss={total_miss})")
    return total_cov


# 解析命令行参数并执行全量测试覆盖率统计与阈值门禁校验
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run pytest with sys/threading settrace and report AST statement coverage."
    )
    parser.add_argument(
        "--fail-under",
        type=float,
        default=None,
        help="Minimum total statement coverage percentage (0-100) required to pass.",
    )
    args = parser.parse_args(argv)

    target_files = _collect_target_files(REPO_ROOT)
    pytest_rc, executed = _run_pytest_with_trace(REPO_ROOT, target_files)
    total_cov = _print_coverage_report(REPO_ROOT, target_files, executed)

    if pytest_rc != 0:
        print(f"ERROR: pytest exited with code {pytest_rc}", file=sys.stderr)
        return pytest_rc
    if args.fail_under is not None and total_cov < args.fail_under:
        print(
            f"ERROR: total statement coverage {total_cov:.2f}% is below --fail-under {args.fail_under:.2f}%",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
