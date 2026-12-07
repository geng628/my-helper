"""受控白名单 Shell 命令插件（档位 1）：shlex 解析 + shell=False + 程序/路径/子命令白名单。"""
from __future__ import annotations

import fnmatch
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Literal

from personal_assistant.agent.tools import ToolExecutionResult, tool
from personal_assistant.ai.protocol import AbortSignal
from personal_assistant.shared.files_policy import (
    DEFAULT_REJECT_PATHS,
    DEFAULT_REJECT_SEGMENTS,
    collect_protected_inodes,
    hits_protected_inode,
    is_sensitive_path,
    is_sensitive_segment,
    normalize_segment,
    protected_data_subdirs,
)
from personal_assistant.shared.output_truncation import truncate_or_offload
from personal_assistant.shared.primitives import (
    REPO_ROOT,
    is_sandbox_shell_enabled,
    require_non_negative_float,
    supports_nonreaping_wait,
    wait_process_exit_without_reaping,
)

DEFAULT_ALLOWED_EXECUTABLES = ("ls", "find", "grep", "rg", "wc", "head", "tail", "cat", "pwd", "date", "df", "git", "pytest")
DEFAULT_GIT_SUBCOMMANDS = ("status", "log", "diff", "show", "branch", "rev-parse")
_MAX_CAPTURE_BYTES = 1024 * 1024

FIND_BOOL_PRIMARIES = frozenset(
    "-P -print -print0 -ls -empty -false -true -not ! -a -and -o -or -xdev -mount ( )".split()
)
FIND_VALUE_PRIMARIES = frozenset(
    "-name -iname -path -ipath -wholename -iwholename -type -maxdepth -mindepth "
    "-size -mtime -mmin -ctime -cmin -atime -amin -perm -links -inum -newer".split()
)
FIND_GLOBAL_BOOL_PRIMARIES = frozenset({"-xdev", "-mount"})
FIND_GLOBAL_VALUE_PRIMARIES = frozenset({"-maxdepth", "-mindepth"})
FIND_OUTPUT_ACTIONS = frozenset({"-print", "-print0", "-ls"})
FIND_PATTERN_PRIMARIES = frozenset("-name -iname -path -ipath -wholename -iwholename".split())
WC_SHORT_BOOL = frozenset("lwcmL")
WC_LONG_BOOL = frozenset("--lines --words --bytes --chars --max-line-length --version --help".split())
LS_SHORT_BOOL = frozenset("1aACdFghilmnopqrSstUuvx")
LS_LONG_BOOL = frozenset(
    "--all --almost-all --directory --classify --human-readable --inode --reverse --size --version --help".split()
)
GIT_DIFF_SUMMARY_FLAGS = frozenset({"--stat", "--name-only", "--name-status"})
GIT_SHOW_SUMMARY_FLAGS = GIT_DIFF_SUMMARY_FLAGS | frozenset({"-s", "--no-patch"})
GIT_SIMPLE_FLAGS: dict[str, frozenset[str]] = {
    "status": frozenset({"-s", "--short", "-b", "--branch", "--porcelain"}),
    "branch": frozenset({"--list", "-l", "-a", "--all", "-r", "--remotes", "-v", "-vv", "--verbose", "--show-current"}),
    "diff": GIT_DIFF_SUMMARY_FLAGS | frozenset({"--cached", "--staged"}),
    "show": GIT_SHOW_SUMMARY_FLAGS | frozenset({"--oneline"}),
    "rev-parse": frozenset({"--short", "--abbrev-ref", "--show-toplevel", "--is-inside-work-tree", "--verify", "--symbolic-full-name"}),
}
GIT_LOG_BOOL_FLAGS = frozenset({"--oneline", "--stat", "--name-only", "--name-status", "--graph", "--decorate"})
GIT_SUPPORTED_SUBCOMMANDS = frozenset({*GIT_SIMPLE_FLAGS, "log"})

PYTEST_SHORT_BOOL, PYTEST_SHORT_VAL = frozenset("vqxsl"), frozenset("km")
PYTEST_LONG_BOOL = frozenset(
    "--ff --lf --nf --collect-only --no-header --verbose --quiet --exitfirst --co --no-summary --disable-warnings".split()
)
PYTEST_LONG_VAL: dict[str, frozenset[str] | str] = {
    "--tb": frozenset({"auto", "long", "short", "line", "native", "no"}), "--maxfail": "int", "--durations": "int",
}
_COMMON_LONG_BOOL = frozenset(
    "--ignore-case --invert-match --word-regexp --line-regexp --count --files-with-matches "
    "--line-number --no-filename --only-matching --quiet --version".split()
)
_COMMON_LONG_VAL = {
    "--regexp": "pattern", "--max-count": "int", "--after-context": "int",
    "--before-context": "int", "--context": "int", "--color": "word",
}
_COMMON_SHORT_VAL = {"e": "pattern", "m": "int", "A": "int", "B": "int", "C": "int"}
SEARCH_SPECS = {
    "grep": {
        "short_bool": frozenset("EFGPivwxcLlnhHoqsaIrV"),
        "short_val": {**_COMMON_SHORT_VAL, "d": "action"},
        "forbidden_short": frozenset("fR"),
        "long_bool": _COMMON_LONG_BOOL | frozenset({"--extended-regexp", "--fixed-strings", "--with-filename", "--recursive"}),
        "long_val": {**_COMMON_LONG_VAL, "--include": "glob", "--exclude": "path", "--exclude-dir": "path"},
        "forbidden_long": frozenset({"--file", "--exclude-from", "--dereference-recursive"}),
    },
    "rg": {
        "short_bool": frozenset("ivwxclnHhoqsaFSIV"),
        "short_val": {**_COMMON_SHORT_VAL, "t": "type", "T": "type", "g": "glob"},
        "forbidden_short": frozenset("f.uL"),
        "long_bool": _COMMON_LONG_BOOL | frozenset({"--smart-case", "--fixed-strings", "--multiline", "--files", "--json"}),
        "long_val": {**_COMMON_LONG_VAL, "--type": "type", "--type-not": "type", "--glob": "glob", "--iglob": "glob"},
        "forbidden_long": frozenset("--file --hidden --unrestricted --follow --ignore-file --pre --pre-glob --hostname-bin".split()),
    },
}
SHELL_OPERATORS = frozenset({";", "|", "||", "&", "&&", ">", ">>", "<", "<<", "(", ")"})
ProtectedCtx = tuple[list[Path], set[tuple[int, int]]]


# 受控命令执行器的白名单策略配置（从 config/tools.json 的 shell 段读取）
@dataclass(frozen=True)
class ShellPolicy:
    project_root: Path
    cwd: Path
    allowed_executables: tuple[str, ...] = DEFAULT_ALLOWED_EXECUTABLES
    allowed_git_subcommands: tuple[str, ...] = DEFAULT_GIT_SUBCOMMANDS
    reject_segments: tuple[str, ...] = DEFAULT_REJECT_SEGMENTS
    reject_paths: tuple[tuple[str, ...], ...] = DEFAULT_REJECT_PATHS
    timeout: float = 10.0
    max_output_bytes: int = 8192
    offload_dir: Path | None = None

    # 从主板注入的 shell 配置字典与上下文路径直接构建 ShellPolicy（缺省使用安全默认值）
    @classmethod
    def from_dict(
        cls,
        shell_cfg: Mapping[str, object] | None = None,
        *,
        project_root: Path = REPO_ROOT,
        offload_dir: Path | None = None,
    ) -> "ShellPolicy":
        cfg = shell_cfg or {}
        cwd_raw = str(cfg.get("cwd") or ".").strip()
        cwd_rel = Path(cwd_raw)
        if cwd_rel.is_absolute() or ".." in cwd_rel.parts:
            raise ValueError(f"shell.cwd 必须是项目内相对路径：{cwd_raw}")
        cwd = (project_root / cwd_rel).resolve()
        if not cwd.is_relative_to(project_root.resolve()) or not cwd.is_dir():
            raise ValueError(f"shell.cwd 不存在或超出项目范围：{cwd_raw}")
        raw_exes = cfg.get("allowed_executables")
        raw_git = cfg.get("allowed_git_subcommands")
        raw_reject = cfg.get("reject_segments")
        raw_timeout = cfg.get("timeout", 10.0)
        raw_max_out = cfg.get("max_output_bytes", 8192)
        timeout = float(raw_timeout) if isinstance(raw_timeout, (int, float, str)) and not isinstance(raw_timeout, bool) else 10.0
        max_output_bytes = int(raw_max_out) if isinstance(raw_max_out, (int, float, str)) and not isinstance(raw_max_out, bool) else 8192
        return cls(
            project_root=project_root.resolve(),
            cwd=cwd,
            allowed_executables=(
                tuple(str(x) for x in raw_exes)
                if isinstance(raw_exes, (list, tuple))
                else DEFAULT_ALLOWED_EXECUTABLES
            ),
            allowed_git_subcommands=(
                tuple(str(x) for x in raw_git)
                if isinstance(raw_git, (list, tuple))
                else DEFAULT_GIT_SUBCOMMANDS
            ),
            reject_segments=(
                tuple(str(x) for x in raw_reject)
                if isinstance(raw_reject, (list, tuple))
                else DEFAULT_REJECT_SEGMENTS
            ),
            timeout=timeout,
            max_output_bytes=max_output_bytes,
            offload_dir=offload_dir,
        )


# 词法解析单条命令并拦截未引用的管道、拼接、重定向与命令替换语法
def _parse_single_command(command: str) -> list[str]:
    if not isinstance(command, str) or not command.strip():
        raise ValueError("command 不能为空。")
    if any(ch in command for ch in ("\x00", "\n", "\r")):
        raise ValueError("只允许执行单行命令，不能包含换行或 NUL。")
    if "$(" in command or "`" in command:
        raise ValueError("禁止使用命令替换语法（$() 或反引号）。")
    lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    tokens = list(lexer)
    if not tokens:
        raise ValueError("command 不能为空。")
    for tok in tokens:
        if tok in SHELL_OPERATORS and not (tokens[0] == "find" and tok in {"(", ")"}):
            raise ValueError(f"不支持壳操作符「{tok}」（管道/拼接/重定向）；请拆分为单条命令调用。")
    return tokens


# 检查通配符表达式是否可能经 Unicode 折叠后命中敏感路径段、多段受保护路径、.env.* 或 .tmp-* 暂存文件
def _matches_sensitive_glob(
    glob_expr: str,
    reject_segments: tuple[str, ...],
    reject_paths: tuple[tuple[str, ...], ...] = DEFAULT_REJECT_PATHS,
) -> bool:
    if not any(ch in glob_expr for ch in "*?["):
        return False
    samples = (
        {normalize_segment(seg) for seg in reject_segments}
        | {"/".join(normalize_segment(seg) for seg in seq if seg) for seq in reject_paths}
        | {".env", ".env.local", ".env.production", ".env.staging", ".env.development", ".tmp-x"}
    )
    norm = normalize_segment(glob_expr.replace("\\", "/"))
    cands = {norm, *(p for p in Path(norm).parts if any(ch in p for ch in "*?["))}
    return any(fnmatch.fnmatchcase(sample, cand) for cand in cands for sample in samples)


# 提取当前 ShellPolicy 关联的全部数据根目录（项目内 data/ 及自定义 offload_dir 所属数据根目录）
def _policy_data_roots(policy: ShellPolicy) -> list[Path]:
    root_res = policy.project_root.resolve(strict=False)
    roots: list[Path] = [root_res / "data"]
    if policy.offload_dir is not None:
        data_guess = policy.offload_dir.resolve(strict=False).parent.parent
        if data_guess not in roots:
            roots.append(data_guess)
    return roots


# 将 ASCII 字母转换为 [aA] 字符类通配符，供大小写敏感的 BSD/GNU grep 过滤大小写变体
def _case_insensitive_glob(name: str) -> str:
    return "".join(f"[{ch.lower()}{ch.upper()}]" if ch.isascii() and ch.isalpha() else ch for ch in name)


# 收集受保护数据子目录及其父目录下 Unicode/大小写等价兄弟目录的实际磁盘路径（不跟随软链）
def _protected_dir_variants(policy: ShellPolicy) -> list[Path]:
    variants: list[Path] = []
    seen: set[Path] = set()
    for pdir in protected_data_subdirs(_policy_data_roots(policy), policy.reject_paths):
        for cand in (pdir,):
            if cand not in seen:
                seen.add(cand)
                variants.append(cand)
        norm_name = normalize_segment(pdir.name)
        try:
            with os.scandir(pdir.parent) as entries:
                for entry in entries:
                    if normalize_segment(entry.name) == norm_name:
                        sibling = pdir.parent / entry.name
                        if sibling not in seen:
                            seen.add(sibling)
                            variants.append(sibling)
        except OSError:
            pass
    return variants


# 收集当前 ShellPolicy 对应的停止边界目录与受保护内核 Inode 集合（覆盖项目与自定义数据目录下的受保护子树）
def _protected_inode_context(policy: ShellPolicy) -> ProtectedCtx:
    root_res = policy.project_root.resolve(strict=False)
    data_roots = _policy_data_roots(policy)
    scan_roots: list[Path] = [root_res, root_res / "config", *data_roots]
    stop_roots: list[Path] = [root_res]
    if policy.offload_dir is not None:
        off_res = policy.offload_dir.resolve(strict=False)
        data_guess = off_res.parent.parent
        scan_roots.extend([off_res, off_res.parent])
        stop_roots.extend([off_res.parent, data_guess])
    protected_dirs = protected_data_subdirs(data_roots, policy.reject_paths)
    return stop_roots, collect_protected_inodes(
        scan_roots,
        policy.reject_segments,
        reject_paths=policy.reject_paths,
        protected_dirs=protected_dirs,
    )


# 校验单个路径参数：拒绝绝对路径、.. 穿越、Unicode 敏感段/多段路径、受保护 Inode 与越界软链
def _validate_path_candidate(raw_value: str, policy: ShellPolicy, *, protected_ctx: ProtectedCtx | None = None) -> None:
    if not raw_value:
        return
    if raw_value.startswith("~") or Path(raw_value).is_absolute():
        raise ValueError(f"禁止访问绝对路径或家目录路径：{raw_value}")
    rel = Path(raw_value.replace("\\", "/"))
    if ".." in rel.parts:
        raise ValueError(f"禁止路径穿越（..）：{raw_value}")
    bad = is_sensitive_path(rel.parts, policy.reject_segments, policy.reject_paths)
    if bad is not None:
        raise ValueError(f"禁止访问受保护路径：{bad}")

    stop_roots, protected_inodes = protected_ctx or _protected_inode_context(policy)
    root_res = policy.project_root.resolve(strict=False)
    data_roots = _policy_data_roots(policy)
    candidate = policy.cwd / rel
    cand_abs = Path(os.path.abspath(candidate))
    if cand_abs.is_relative_to(root_res):
        bad_abs = is_sensitive_path(cand_abs.relative_to(root_res).parts, policy.reject_segments, policy.reject_paths)
        if bad_abs is not None:
            raise ValueError(f"禁止访问受保护路径：{bad_abs}")
    for droot in data_roots:
        if cand_abs.is_relative_to(droot):
            rel_data = cand_abs.relative_to(droot)
            if rel_data.parts:
                bad_data = is_sensitive_path(("data", *rel_data.parts), policy.reject_segments, policy.reject_paths)
                if bad_data is not None:
                    raise ValueError(f"禁止访问受保护路径：{bad_data}")
    if hits_protected_inode(candidate, stop_roots, protected_inodes):
        raise ValueError(f"禁止访问受保护路径：{raw_value}")

    targets: list[Path] = []
    cur = policy.cwd
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            targets.append(cur.resolve(strict=False))
    if candidate.exists():
        targets.append(candidate.resolve(strict=False))
    for target in targets:
        if not target.is_relative_to(root_res):
            raise ValueError(f"目标路径超出项目根目录：{raw_value}")
        bad_target = is_sensitive_path(target.relative_to(root_res).parts, policy.reject_segments, policy.reject_paths)
        if bad_target is not None:
            raise ValueError(f"禁止访问受保护目标：{bad_target}")
        if hits_protected_inode(target, stop_roots, protected_inodes):
            raise ValueError(f"禁止访问受保护目标：{raw_value}")


# 校验搜索与文件过滤 glob（禁止正向匹配隐藏路径或敏感段，放行排除式 !glob）
def _validate_safe_glob(raw_glob: str, policy: ShellPolicy, *, protected_ctx: ProtectedCtx | None = None) -> None:
    if not raw_glob:
        raise ValueError("glob 参数不能为空。")
    negated = raw_glob.startswith("!")
    cleaned = raw_glob[1:] if negated else raw_glob
    _validate_path_candidate(cleaned, policy, protected_ctx=protected_ctx)
    if negated:
        return
    norm = normalize_segment(cleaned.replace("\\", "/"))
    if cleaned != ".env.example" and (
        norm.startswith(".") or "/." in norm or any(p.startswith(".") for p in Path(norm).parts)
    ):
        raise ValueError(f"禁止通过 glob 正向匹配隐藏路径：{raw_glob}")
    if _matches_sensitive_glob(cleaned, policy.reject_segments, policy.reject_paths) or (
        ".env" in norm and cleaned != ".env.example"
    ):
        raise ValueError(f"禁止通过 glob 匹配受保护路径：{raw_glob}")


# 从内联参数或下一位置提取带值选项的取值并推进扫描游标
def _consume_opt_value(args: list[str], idx: int, inline: str | None, label: str) -> tuple[str, int]:
    if inline is not None:
        return inline, idx + 1
    if idx + 1 >= len(args):
        raise ValueError(f"{label} 缺少参数值。")
    return args[idx + 1], idx + 2


# 提取短选项簇中带参短选项的内联值或下一参数值
def _consume_short_opt(args: list[str], idx: int, arg: str, pos: int, label: str) -> tuple[str, str | None, int]:
    rest = arg[pos + 2 :]
    inline = (rest[1:] if rest.startswith("=") else rest) if rest else None
    val, next_idx = _consume_opt_value(args, idx, inline, label)
    return val, inline, next_idx


# 校验 pytest 参数并返回是否已显式传入测试目标（仅纯 --version/-V 可跳过 tests/ 检查）
def _parse_pytest_args(args: list[str], policy: ShellPolicy) -> bool:
    if args in (["--version"], ["-V"]):
        return True
    root_res = policy.project_root.resolve(strict=False)
    tests_entry = root_res / "tests"
    tests_root = tests_entry.resolve(strict=False)
    if not tests_entry.is_dir() or tests_entry.is_symlink() or not tests_root.is_relative_to(root_res):
        raise ValueError("pytest 要求项目根目录存在真实的 tests/ 目录。")

    protected_ctx = _protected_inode_context(policy)
    idx, has_target, after_dd = 0, False, False
    while idx < len(args):
        arg = args[idx]
        if after_dd or not arg.startswith("-") or arg == "-":
            file_part = arg.split("::", 1)[0]
            if not file_part:
                raise ValueError(f"pytest 测试路径无效：{arg}")
            _validate_path_candidate(file_part, policy, protected_ctx=protected_ctx)
            if not (policy.cwd / Path(file_part.replace("\\", "/"))).resolve(strict=False).is_relative_to(tests_root):
                raise ValueError(f"pytest 只能运行 tests/ 目录内的测试：{arg}")
            has_target, idx = True, idx + 1
        elif arg == "--":
            after_dd, idx = True, idx + 1
        elif arg.startswith("--"):
            opt, has_eq, raw_val = arg.partition("=")
            if opt in PYTEST_LONG_BOOL and not has_eq:
                idx += 1
            elif opt in PYTEST_LONG_VAL:
                val, idx = _consume_opt_value(args, idx, raw_val if has_eq else None, f"pytest 选项 {opt}")
                spec = PYTEST_LONG_VAL[opt]
                if (isinstance(spec, frozenset) and val not in spec) or (spec == "int" and not val.isdigit()):
                    raise ValueError(f"pytest 选项 {opt} 取值非法：{val}")
            else:
                raise ValueError(f"pytest 仅允许安全只读运行标志，已拒绝：{arg}")
        else:
            next_idx = idx + 1
            for pos, ch in enumerate(arg[1:]):
                if ch in PYTEST_SHORT_VAL:
                    val, inline, next_idx = _consume_short_opt(args, idx, arg, pos, f"pytest 选项 -{ch}")
                    if (inline is None and val.startswith("-")) or not val.strip():
                        raise ValueError(f"pytest 选项 -{ch} 参数值非法：{val}")
                    break
                if ch not in PYTEST_SHORT_BOOL:
                    raise ValueError(f"pytest 禁止使用高危或未授权短选项：-{ch}（来自 {arg}）")
            idx = next_idx
    return has_target


# 校验 git branch --list/-l 的分支名称模式（拦截路径穿越、魔法语法与敏感段）
def _validate_git_branch_pattern(arg: str, policy: ShellPolicy) -> None:
    if not arg or arg.startswith("~") or ":" in arg:
        raise ValueError(f"git branch 模式参数非法：{arg}")
    rel = Path(arg.replace("\\", "/"))
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"git branch 模式不能包含绝对路径或 ..：{arg}")
    for part in rel.parts:
        if is_sensitive_segment(part, policy.reject_segments):
            raise ValueError(f"git branch 模式禁止引用受保护名称：{part}")


# 校验 git 位置参数：禁止冒号对象引用、解引用、pathspec 魔法、敏感路径及裸哈希对象
def _validate_git_pathspec(
    arg: str, policy: ShellPolicy, *, sub: str, after_dd: bool, protected_ctx: ProtectedCtx
) -> None:
    if ":" in arg or "^{" in arg or "@{" in arg:
        raise ValueError(f"git 禁止使用冒号对象引用、解引用或 pathspec 魔法语法：{arg}")
    if sub in {"show", "diff"} and not after_dd and any(ch in arg for ch in "*?["):
        raise ValueError(f"git {sub} 通配符路径必须位于 -- 之后：{arg}")
    _validate_path_candidate(arg, policy, protected_ctx=protected_ctx)
    if _matches_sensitive_glob(arg, policy.reject_segments, policy.reject_paths):
        raise ValueError(f"git 禁止通配符匹配受保护路径：{arg}")
    for ep in re.split(r"\.{2,3}", arg):
        if ep:
            _validate_path_candidate(ep, policy, protected_ctx=protected_ctx)
            if _matches_sensitive_glob(ep, policy.reject_segments, policy.reject_paths):
                raise ValueError(f"git 禁止通配符匹配受保护路径：{ep}")
            if sub in {"show", "diff"} and re.fullmatch(r"(?:.*-\d+-g)?[0-9a-fA-F]{4,64}(?:[~^].*)?", ep):
                raise ValueError(f"git {sub} 禁止直接传入裸对象哈希引用：{arg}")


# 解析并严格校验单个 git 只读子命令及选项，返回 (子命令名, 子命令后参数列表)
def _parse_git_command(args: list[str], policy: ShellPolicy) -> tuple[str, list[str]]:
    sub_idx = 1 if args[:1] == ["--no-pager"] else 0
    if (
        sub_idx >= len(args)
        or args[sub_idx] not in policy.allowed_git_subcommands
        or args[sub_idx] not in GIT_SUPPORTED_SUBCOMMANDS
    ):
        allowed = ", ".join(policy.allowed_git_subcommands)
        raise ValueError(f"git 仅允许直接调用白名单只读子命令（允许：{allowed}），禁止前置全局选项。")

    sub, rest = args[sub_idx], args[sub_idx + 1 :]
    protected_ctx = _protected_inode_context(policy)
    idx, after_dd = 0, False
    seen_flags: list[str] = []
    positionals: list[str] = []

    while idx < len(rest):
        arg = rest[idx]
        if arg == "--" and not after_dd:
            after_dd, idx = True, idx + 1
        elif after_dd or not arg.startswith("-") or arg == "-":
            if sub == "branch":
                _validate_git_branch_pattern(arg, policy)
            else:
                _validate_git_pathspec(arg, policy, sub=sub, after_dd=after_dd, protected_ctx=protected_ctx)
            positionals.append(arg)
            idx += 1
        elif sub in GIT_SIMPLE_FLAGS:
            if arg not in GIT_SIMPLE_FLAGS[sub]:
                raise ValueError(f"git {sub} 不允许选项：{arg}")
            seen_flags.append(arg)
            idx += 1
        else:
            if arg in GIT_LOG_BOOL_FLAGS or re.fullmatch(r"(?:-n?[1-9]\d*|--max-count=[1-9]\d*)", arg):
                idx += 1
            elif arg == "-n":
                val, idx = _consume_opt_value(rest, idx, None, "git log -n")
                if not re.fullmatch(r"[1-9]\d*", val):
                    raise ValueError(f"git log -n 需要正整数：{val}")
            else:
                raise ValueError(f"git log 不允许选项：{arg}")
            seen_flags.append(arg)

    if sub == "branch" and positionals:
        if not any(f in {"--list", "-l"} for f in seen_flags) or "--show-current" in seen_flags:
            raise ValueError("git branch 仅允许纯列举只读标志，严禁传入位置参数创建分支。")
    return sub, rest


# 校验 grep / rg 带值选项参数，阻断非法整数、类型与敏感 glob
def _validate_search_opt_value(exe: str, opt: str, kind: str, val: str, policy: ShellPolicy, protected_ctx: ProtectedCtx) -> None:
    if kind == "int" and not val.isdigit():
        raise ValueError(f"{exe} 选项 {opt} 需要非负整数：{val}")
    elif kind == "action" and val not in {"read", "skip", "recurse"}:
        raise ValueError(f"{exe} 选项 {opt} 取值非法：{val}")
    elif kind in {"type", "word"} and not re.fullmatch(r"[A-Za-z0-9_+-]+", val):
        raise ValueError(f"{exe} 选项 {opt} 取值非法：{val}")
    elif kind == "glob":
        _validate_safe_glob(val, policy, protected_ctx=protected_ctx)
    elif kind == "path":
        _validate_path_candidate(val, policy, protected_ctx=protected_ctx)


# 全量扫描并校验 grep / rg 参数（封堵后置 -e/--files 绕过并返回排除项插入点）
def _parse_search_args(exe: str, args: list[str], policy: ShellPolicy) -> tuple[int, bool, bool]:
    spec = SEARCH_SPECS[exe]
    protected_ctx = _protected_inode_context(policy)
    idx, dd_idx, is_recursive, explicit_pattern, after_dd = 0, None, exe == "rg", False, False
    positionals: list[str] = []
    while idx < len(args):
        arg = args[idx]
        if after_dd or not arg.startswith("-") or arg == "-":
            positionals.append(arg)
            idx += 1
        elif arg == "--":
            dd_idx = idx if dd_idx is None else dd_idx
            after_dd, idx = True, idx + 1
        elif arg.startswith("--"):
            opt, has_eq, raw_val = arg.partition("=")
            if opt in spec["forbidden_long"] or (exe == "rg" and opt.startswith("--no-ignore")):
                raise ValueError(f"{exe} 禁止使用高危或绕过忽略规则选项：{arg}")
            if opt in spec["long_bool"]:
                if has_eq:
                    raise ValueError(f"{exe} 布尔选项不接受赋值：{arg}")
                is_recursive = is_recursive or opt == "--recursive"
                explicit_pattern = explicit_pattern or opt == "--files"
                idx += 1
            elif opt in spec["long_val"]:
                val, idx = _consume_opt_value(args, idx, raw_val if has_eq else None, f"{exe} 选项 {opt}")
                kind = spec["long_val"][opt]
                if kind == "pattern":
                    explicit_pattern = True
                else:
                    _validate_search_opt_value(exe, opt, kind, val, policy, protected_ctx)
            else:
                raise ValueError(f"{exe} 不支持的长选项：{arg}")
        else:
            if exe == "rg" and arg in {"-u", "-uu", "-uuu", "-."}:
                raise ValueError(f"rg 禁止绕过忽略规则或扫描隐藏文件：{arg}")
            next_idx = idx + 1
            for pos, ch in enumerate(arg[1:]):
                if ch in spec["forbidden_short"]:
                    raise ValueError(f"{exe} 禁止使用高危或绕过保护短选项：-{ch}（来自 {arg}）")
                is_recursive = is_recursive or ch == "r"
                if ch in spec["short_val"]:
                    val, _, next_idx = _consume_short_opt(args, idx, arg, pos, f"{exe} 选项 -{ch}")
                    is_recursive = is_recursive or (ch == "d" and val == "recurse")
                    kind = spec["short_val"][ch]
                    if kind == "pattern":
                        explicit_pattern = True
                    else:
                        _validate_search_opt_value(exe, f"-{ch}", kind, val, policy, protected_ctx)
                    break
                if ch not in spec["short_bool"]:
                    raise ValueError(f"{exe} 不支持的短选项或连写路径参数：-{ch}（来自 {arg}）")
            idx = next_idx

    targets = positionals if explicit_pattern else positionals[1:]
    for target in targets:
        _validate_path_candidate(target, policy, protected_ctx=protected_ctx)
    only_example = bool(targets) and all(
        (t == ".env.example" or t.endswith("/.env.example")) and not (policy.cwd / Path(t.replace("\\", "/"))).is_dir()
        for t in targets
    )
    return (len(args) if dd_idx is None else dd_idx), is_recursive, only_example


# 严格校验并拆解只读 find 参数：阻断 -exec/-delete/-L/-H/-regex/-depth/逗号与括号逃逸，拆分前缀选项、路径、全局选项与用户表达式
def _parse_find_args(
    args: list[str],
    policy: ShellPolicy,
    *,
    protected_ctx: ProtectedCtx,
) -> tuple[list[str], list[str], list[str], list[str]]:
    leading_opts: list[str] = []
    paths: list[str] = []
    global_opts: list[str] = []
    user_expr: list[str] = []
    idx = 0
    seen_expr = False
    seen_dd = False
    paren_depth = 0
    prev_was_open_paren = False
    prev_was_logic_op = False
    logic_ops = frozenset({"-not", "!", "-a", "-and", "-o", "-or"})

    while idx < len(args):
        tok = args[idx]
        if tok == "--":
            if seen_expr or seen_dd or paths:
                raise ValueError("find 不支持重复或在路径/表达式之后使用 --。")
            seen_dd = True
            leading_opts.append(tok)
            idx += 1
            continue
        if tok in FIND_BOOL_PRIMARIES:
            if tok == "-P":
                if seen_expr or paths:
                    raise ValueError("find 选项 -P 必须位于路径之前。")
                leading_opts.append(tok)
                idx += 1
                continue
            seen_expr = True
            if tok == "(":
                paren_depth += 1
                prev_was_open_paren = True
                prev_was_logic_op = False
                user_expr.append(tok)
                idx += 1
                continue
            if tok == ")":
                if paren_depth <= 0 or prev_was_open_paren:
                    raise ValueError("find 表达式括号不匹配或包含空括号。")
                paren_depth -= 1
                prev_was_open_paren = False
                prev_was_logic_op = False
                user_expr.append(tok)
                idx += 1
                continue
            if tok in FIND_GLOBAL_BOOL_PRIMARIES:
                if paren_depth > 0 or prev_was_logic_op:
                    raise ValueError(f"find 全局选项 {tok} 不能嵌套在括号或逻辑运算符之后。")
                global_opts.append(tok)
                idx += 1
                continue
            prev_was_open_paren = False
            prev_was_logic_op = tok in logic_ops
            user_expr.append(tok)
            idx += 1
            continue
        if tok in FIND_VALUE_PRIMARIES:
            seen_expr = True
            if idx + 1 >= len(args):
                raise ValueError(f"find 选项缺少参数值：{tok}")
            val = args[idx + 1]
            if tok in FIND_PATTERN_PRIMARIES:
                if _matches_sensitive_glob(val, policy.reject_segments, policy.reject_paths):
                    raise ValueError(f"find 禁止匹配受保护路径模式：{val}")
                rel_pat = Path(val.replace("\\", "/"))
                if ".." in rel_pat.parts:
                    raise ValueError(f"find 禁止路径穿越模式：{val}")
                literal_parts = tuple(p for p in rel_pat.parts if not any(ch in p for ch in "*?["))
                bad_pat = is_sensitive_path(literal_parts, policy.reject_segments, policy.reject_paths)
                if bad_pat is not None:
                    raise ValueError(f"find 禁止匹配受保护路径：{bad_pat}")
            elif tok == "-newer":
                _validate_path_candidate(val, policy, protected_ctx=protected_ctx)
            if tok in FIND_GLOBAL_VALUE_PRIMARIES:
                if paren_depth > 0 or prev_was_logic_op:
                    raise ValueError(f"find 全局选项 {tok} 不能嵌套在括号或逻辑运算符之后。")
                global_opts.extend((tok, val))
            else:
                prev_was_open_paren = False
                prev_was_logic_op = False
                user_expr.extend((tok, val))
            idx += 2
            continue
        if tok.startswith("-") and tok != "-":
            raise ValueError(f"find 仅允许只读查询选项，禁止使用危险选项：{tok}")
        if seen_expr:
            raise ValueError(f"find 表达式中存在未识别参数：{tok}")
        _validate_path_candidate(tok, policy, protected_ctx=protected_ctx)
        paths.append(os.path.normpath(tok.replace("\\", "/")))
        idx += 1

    if paren_depth != 0:
        raise ValueError("find 表达式存在未闭合的括号。")
    return leading_opts, paths, global_opts, user_expr


# 构造 find 剪枝表达式，覆盖受保护段、.env.*（放行 .env.example）、多段受保护路径与 Unicode 变体及其子树（兼容 -mindepth）
def _build_find_prune_terms(policy: ShellPolicy) -> list[str]:
    groups: list[list[str]] = []
    seen_iname: set[str] = set()
    seen_ipath: set[str] = set()

    # 去重追加按名称与后代子树剪枝项（确保 -mindepth 场景下仍拦截受保护目录内部文件）
    def _add_segment_prune(seg: str) -> None:
        key = seg.casefold()
        if key in seen_iname:
            return
        seen_iname.add(key)
        groups.append(["-iname", seg])
        for pat in (f"{seg}/*", f"*/{seg}/*"):
            if pat.casefold() not in seen_ipath:
                seen_ipath.add(pat.casefold())
                groups.append(["-ipath", pat])

    # 去重追加按相对路径与后代子树剪枝项（用于 data/config 等多段受保护目录，避免误伤顶层 config/）
    def _add_relpath_prune(rel_p: str) -> None:
        clean = rel_p.strip("/")
        if not clean:
            return
        for pat in (clean, f"./{clean}", f"*/{clean}", f"{clean}/*", f"./{clean}/*", f"*/{clean}/*"):
            key = pat.casefold()
            if key not in seen_ipath:
                seen_ipath.add(key)
                groups.append(["-ipath", pat])

    for seg in (*policy.reject_segments, ".tmp-*", ".git"):
        _add_segment_prune(seg)
    groups.append(["(", "-iname", ".env.*", "!", "-name", ".env.example", ")"])
    groups.append(["(", "-ipath", ".env.*/*", "!", "-ipath", ".env.example/*", ")"])
    groups.append(["(", "-ipath", "*/.env.*/*", "!", "-ipath", "*/.env.example/*", ")"])

    cwd_res = policy.cwd.resolve(strict=False)
    for seq in policy.reject_paths:
        if seq:
            _add_relpath_prune("/".join(seq))
    for pdir in _protected_dir_variants(policy):
        if pdir.is_relative_to(cwd_res):
            rel_p = pdir.relative_to(cwd_res).as_posix()
            if rel_p and rel_p != ".":
                _add_relpath_prune(rel_p)
        if not pdir.name.isascii():
            _add_segment_prune(pdir.name)

    terms: list[str] = []
    for idx, grp in enumerate(groups):
        if idx > 0:
            terms.append("-o")
        terms.extend(grp)
    return terms


# 校验通用白名单命令（ls/cat/wc/date 等）的选项与路径参数
def _validate_generic_args(exe: str, args: list[str], policy: ShellPolicy) -> None:
    protected_ctx = _protected_inode_context(policy)
    after_dd = False
    for arg in args:
        if arg == "--" and not after_dd:
            after_dd = True
        elif not after_dd and arg.startswith("-") and arg != "-":
            if exe == "ls":
                if arg.startswith("--"):
                    if arg not in LS_LONG_BOOL:
                        raise ValueError(f"ls 仅允许安全只读长选项，禁止使用（含递归/解引用/缩写）：{arg}")
                elif not arg[1:] or any(ch not in LS_SHORT_BOOL for ch in arg[1:]):
                    raise ValueError(f"ls 仅允许安全只读短选项，禁止使用（含 -R/-L/-H）：{arg}")
                continue
            if exe == "wc":
                if arg.startswith("--"):
                    if arg not in WC_LONG_BOOL:
                        raise ValueError(f"wc 仅允许只读统计选项，禁止使用：{arg}")
                elif not arg[1:] or any(ch not in WC_SHORT_BOOL for ch in arg[1:]):
                    raise ValueError(f"wc 仅允许只读统计短选项，禁止使用：{arg}")
                continue
            if exe == "date" and ((not arg.startswith("--") and "f" in arg[1:]) or arg == "--file" or arg.startswith("--file=")):
                raise ValueError(f"date 禁止从文件读取输入：{arg}")
            if arg.startswith("--"):
                if arg == "--files0-from" or arg.startswith("--files0-from="):
                    raise ValueError(f"{exe} 禁止从文件读取路径列表：{arg}")
                if "=" in arg:
                    _validate_path_candidate(arg.split("=", 1)[1], policy, protected_ctx=protected_ctx)
            elif not re.fullmatch(r"-[A-Za-z0-9]+", arg):
                raise ValueError(f"{exe} 禁止使用未知连写路径短选项：{arg}")
        else:
            _validate_path_candidate(arg, policy, protected_ctx=protected_ctx)


# 将路径转换为相对 cwd 的字符串以简化 --ignore 与默认测试目录参数
def _rel_to_cwd(path: Path, cwd: Path) -> str:
    return str(path.relative_to(cwd)) if path.is_relative_to(cwd) else str(path)


# 统一完成程序参数校验，并为 grep/rg/pytest/git 自动补齐安全隔离参数
def _augment_safe_argv(argv: list[str], policy: ShellPolicy) -> list[str]:
    exe, args = argv[0], argv[1:]
    if exe in SEARCH_SPECS:
        insert_at, is_recursive, only_example = _parse_search_args(exe, args, policy)
        add_env = (not only_example) if exe == "rg" else (is_recursive or not only_example)
        pats = (
            *policy.reject_segments,
            ".tmp-*",
            *((".git",) if ".git" not in policy.reject_segments else ()),
            *((".env.*",) if add_env else ()),
        )
        cwd_res = policy.cwd.resolve(strict=False)
        protected_variants = _protected_dir_variants(policy)
        if exe == "grep":
            extra: list[str] = []
            seen_flags: set[str] = set()

            # 按序去重追加 grep 排除参数（兼顾精确名、ASCII 大小写通配与磁盘 Unicode 等价目录名）
            def _add_flag(flag: str) -> None:
                if flag not in seen_flags:
                    seen_flags.add(flag)
                    extra.append(flag)

            for seg in pats:
                _add_flag(f"--exclude={seg}")
                ci = _case_insensitive_glob(seg)
                if ci != seg:
                    _add_flag(f"--exclude={ci}")
            for seg in pats:
                _add_flag(f"--exclude-dir={seg}")
                ci = _case_insensitive_glob(seg)
                if ci != seg:
                    _add_flag(f"--exclude-dir={ci}")
            for seq in policy.reject_paths:
                if seq:
                    leaf = seq[-1]
                    _add_flag(f"--exclude-dir={leaf}")
                    ci_leaf = _case_insensitive_glob(leaf)
                    if ci_leaf != leaf:
                        _add_flag(f"--exclude-dir={ci_leaf}")
            for pdir in protected_variants:
                _add_flag(f"--exclude-dir={pdir.name}")
        else:
            extra = [fmt.format(seg) for seg in pats for fmt in ("--iglob=!{}", "--iglob=!**/{}/**")]
            seen_rg = set(extra)
            rel_targets: list[str] = [joined for seq in policy.reject_paths if (joined := "/".join(seq))]
            for pdir in protected_variants:
                if pdir.is_relative_to(cwd_res):
                    rel_p = pdir.relative_to(cwd_res).as_posix()
                    if rel_p and rel_p != ".":
                        rel_targets.append(rel_p)
            for rel_p in rel_targets:
                for flag in (f"--iglob=!{rel_p}", f"--iglob=!{rel_p}/**", f"--iglob=!**/{rel_p}/**"):
                    if flag not in seen_rg:
                        seen_rg.add(flag)
                        extra.append(flag)
        return [exe, *args[:insert_at], *extra, *args[insert_at:]]

    if exe == "pytest":
        has_target = _parse_pytest_args(args, policy)
        if args in (["--version"], ["-V"]):
            return argv
        root_res, cwd_res = policy.project_root.resolve(strict=False), policy.cwd.resolve(strict=False)
        ignores = [f"--ignore={_rel_to_cwd(root_res / 'data', cwd_res)}"]
        if policy.offload_dir is not None:
            off_res = policy.offload_dir.resolve(strict=False)
            if off_res.is_relative_to(root_res) and (rel_off := off_res.relative_to(root_res)).parts and rel_off.parts[0] != "data":
                ignores.append(f"--ignore={_rel_to_cwd(root_res / rel_off.parts[0], cwd_res)}")
        tail = [] if has_target else [_rel_to_cwd((root_res / "tests").resolve(strict=False), cwd_res)]
        return [exe, *ignores, *args, *tail]

    if exe == "git":
        sub, rest = _parse_git_command(args, policy)
        insert_pos = (1 if args[:1] == ["--no-pager"] else 0) + 1
        before_dd = rest[: rest.index("--")] if "--" in rest else rest
        if sub == "show" and not any(tok in GIT_SHOW_SUMMARY_FLAGS for tok in before_dd):
            return [exe, *args[:insert_pos], "--stat", *args[insert_pos:]]
        if sub == "diff" and not any(tok in GIT_DIFF_SUMMARY_FLAGS for tok in before_dd):
            after_dd = rest[rest.index("--") + 1 :] if "--" in rest else []
            explicit_files = (
                after_dd if "--" in rest else [t for t in before_dd if not t.startswith("-") and (policy.cwd / t).is_file()]
            )
            if not explicit_files or any((policy.cwd / p).is_dir() for p in explicit_files):
                return [exe, *args[:insert_pos], "--stat", *args[insert_pos:]]
            if any(not (policy.cwd / p).is_file() for p in explicit_files):
                cwd_res = policy.cwd.resolve(strict=False)
                pats = (s for s in (*policy.reject_segments, ".env.*", ".tmp-*") if s != ".git")
                sub_pats = [joined for seq in policy.reject_paths if (joined := "/".join(seq))]
                for pdir in _protected_dir_variants(policy):
                    if pdir.is_relative_to(cwd_res):
                        rel_p = pdir.relative_to(cwd_res).as_posix()
                        if rel_p and rel_p != "." and rel_p not in sub_pats:
                            sub_pats.append(rel_p)
                neg = [f":(exclude,glob,icase){p}" for s in (*pats, *sub_pats) for p in (s, f"**/{s}", f"**/{s}/**")]
                return [*argv, *neg]
        return argv

    if exe == "find":
        protected_ctx = _protected_inode_context(policy)
        leading_opts, paths, global_opts, user_expr = _parse_find_args(args, policy, protected_ctx=protected_ctx)
        target_paths = paths if paths else ["."]
        prune_terms = _build_find_prune_terms(policy)
        prefix = [exe, *leading_opts, *target_paths, *global_opts, "(", *prune_terms, ")", "-prune", "-o"]
        if not user_expr:
            return [*prefix, "-print"]
        if any(tok in FIND_OUTPUT_ACTIONS for tok in user_expr):
            return [*prefix, "(", *user_expr, ")"]
        return [*prefix, "(", *user_expr, ")", "-print"]

    _validate_generic_args(exe, args, policy)
    return argv


# 合并 stdout/stderr 并接入 Head+Tail TOAST 输出卸载，保持退出码位于首行
def _format_command_output(
    returncode: int, stdout: str, stderr: str, *, max_output_bytes: int, tag: str, offload_dir: Path | None
) -> str:
    clean_out, clean_err = (stdout or "").strip(), (stderr or "").strip()
    sections = ([clean_out] if clean_out else []) + ([f"stderr:\n{clean_err}"] if clean_err else [])
    if not sections:
        return f"退出码：{returncode}"
    body = truncate_or_offload("\n".join(sections), max_output_bytes, tag=tag, mode="head_tail", offload_dir=offload_dir)
    return f"退出码：{returncode}\n{body}"


# 构建隔离的子进程环境变量：空 HOME + 禁用全局/系统 git 配置与交互提示
def _build_isolated_env(safe_path: str, isolated_home: str) -> dict[str, str]:
    return {
        "PATH": safe_path, "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", "HOME": isolated_home,
        "TMPDIR": tempfile.gettempdir(), "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_ATTR_NOSYSTEM": "1", "GIT_TERMINAL_PROMPT": "0", "GIT_PAGER": "cat", "GIT_EDITOR": "true",
    }


# 在守护线程中用底层 os.read 流式读取管道字节，超过硬上限即停止缓冲并唤醒主线程强杀进程组
def _read_pipe_limited(
    pipe: IO[bytes] | None, limit: int, chunks: list[bytes], overflow: threading.Event, wake: threading.Event
) -> None:
    if pipe is None:
        return
    fd = pipe.fileno()
    total = 0
    try:
        while True:
            try:
                block = os.read(fd, 16384)
            except InterruptedError:
                continue
            if not block:
                break
            remaining = limit - total
            if remaining > 0:
                chunks.append(block[:remaining])
                total += min(len(block), remaining)
            if len(block) > remaining:
                overflow.set()
                wake.set()
                break
    except OSError:
        pass
    finally:
        try:
            pipe.close()
        except OSError:
            pass


# 强制向未回收子进程所属进程组发送 SIGTERM/SIGKILL 并回收：优雅等待期绝不提前 reap，确保 SIGKILL 发出时 PID 仍钉住防复用误杀
def _kill_process_group(proc: subprocess.Popen[bytes], *, graceful_timeout: float = 0.0) -> None:
    if proc.returncode is not None:
        return
    if graceful_timeout > 0.0:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except OSError:
            if proc.returncode is None:
                try:
                    proc.terminate()
                except OSError:
                    pass
        wait_process_exit_without_reaping(proc.pid, timeout=graceful_timeout)
    if proc.returncode is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        if proc.returncode is None:
            try:
                proc.kill()
            except OSError:
                pass
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        pass


# 以独立进程组、限长流式管道读取、超时强杀与协同取消机制执行单个子进程命令
def _run_subprocess_limited(
    cmd_argv: tuple[str, ...],
    *,
    cwd: Path,
    timeout: float,
    env: Mapping[str, str],
    max_capture_bytes: int,
    abort_signal: AbortSignal | None = None,
) -> tuple[int, str, str, str | None]:
    if abort_signal is not None and abort_signal.aborted:
        return -1, "", "", "错误：命令执行已取消。"
    proc = subprocess.Popen(
        cmd_argv, shell=False, cwd=cwd, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=dict(env), start_new_session=True,
    )
    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []
    overflow, wake = threading.Event(), threading.Event()
    unsub: object = None
    threads: tuple[threading.Thread, ...] = ()
    started_flags = [False, False, False]

    # 等待子进程退出并唤醒主线程（优先非回收等待以保 PID 钉住，确保孙进程持有管道时仍可安全按 PGID 清理）
    def _wait_proc() -> None:
        try:
            if supports_nonreaping_wait():
                wait_process_exit_without_reaping(proc.pid, timeout=None)
            else:
                proc.wait()
        finally:
            wake.set()

    try:
        unsub = abort_signal.subscribe(wake.set) if abort_signal is not None else None
        threads = (
            threading.Thread(target=_read_pipe_limited, args=(proc.stdout, max_capture_bytes, out_chunks, overflow, wake), daemon=True),
            threading.Thread(target=_read_pipe_limited, args=(proc.stderr, max_capture_bytes, err_chunks, overflow, wake), daemon=True),
            threading.Thread(target=_wait_proc, daemon=True),
        )
        for idx, th in enumerate(threads):
            th.start()
            started_flags[idx] = True

        waited = wake.wait(timeout=timeout)
        if abort_signal is not None and abort_signal.aborted:
            _kill_process_group(proc)
            for th in threads:
                th.join(timeout=1.0)
            return -1, "", "", "错误：命令执行已取消。"
        if not waited:
            _kill_process_group(proc)
            for th in threads:
                th.join(timeout=1.0)
            return -1, "", "", f"错误：命令执行超时（>{timeout:g}s）。"

        # 共享短截止窗口等待管道读尽，超时仍存活说明有孙进程占住管道，趁 PID 仍钉住立即按 PGID 强杀
        join_deadline = time.monotonic() + 0.25
        for th in threads:
            rem = max(0.0, join_deadline - time.monotonic())
            if th.is_alive():
                th.join(timeout=rem)
        if any(th.is_alive() for th in threads[:2]) or proc.returncode is None:
            _kill_process_group(proc)
            for th in threads:
                th.join(timeout=1.0)
        if abort_signal is not None and abort_signal.aborted:
            return -1, "", "", "错误：命令执行已取消。"
        if overflow.is_set():
            return -1, "", "", f"错误：命令输出超过单流硬上限（>{max_capture_bytes} 字节），已强制终止。"
        return (
            proc.returncode if proc.returncode is not None else 0,
            b"".join(out_chunks).decode("utf-8", errors="replace"),
            b"".join(err_chunks).decode("utf-8", errors="replace"),
            None,
        )
    except BaseException:
        _kill_process_group(proc)
        for idx, th in enumerate(threads):
            if started_flags[idx] and th.is_alive():
                th.join(timeout=1.0)
        raise
    finally:
        if callable(unsub):
            unsub()
        if proc.returncode is None:
            _kill_process_group(proc)
        if not started_flags[0] and proc.stdout is not None:
            try:
                proc.stdout.close()
            except OSError:
                pass
        if not started_flags[1] and proc.stderr is not None:
            try:
                proc.stderr.close()
            except OSError:
                pass


# 在安全策略护栏内执行单条受控命令，返回结构化 ToolExecutionResult（非法策略、超时、溢出与非零退出均标为 is_error）
def execute_safe_command(
    command: str,
    policy: ShellPolicy,
    *,
    abort_signal: AbortSignal | None = None,
) -> ToolExecutionResult:
    if abort_signal is not None and abort_signal.aborted:
        return ToolExecutionResult(
            content="错误：命令执行已取消。",
            is_error=True,
            details={"command": command},
        )
    try:
        argv = _parse_single_command(command)
        if "/" in argv[0] or "\\" in argv[0]:
            raise ValueError("命令名不能包含路径前缀，只能使用白名单程序名。")
        if argv[0] not in policy.allowed_executables:
            raise ValueError(f"命令 {argv[0]} 不在白名单内；允许程序：{', '.join(policy.allowed_executables)}")
        final_argv = _augment_safe_argv(argv, policy)
    except ValueError as error:
        return ToolExecutionResult(
            content=f"错误：{error}",
            is_error=True,
            details={"command": command},
        )

    safe_path = f"{Path(sys.executable).absolute().parent}:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"
    executable = shutil.which(final_argv[0], path=safe_path)
    if not executable:
        return ToolExecutionResult(
            content=f"错误：找不到可执行程序 {final_argv[0]}。",
            is_error=True,
            details={"command": command},
        )

    with tempfile.TemporaryDirectory(prefix="my_helper_home_") as isolated_home:
        try:
            returncode, stdout_text, stderr_text, run_err = _run_subprocess_limited(
                (executable, *final_argv[1:]),
                cwd=policy.cwd,
                timeout=policy.timeout,
                env=_build_isolated_env(safe_path, isolated_home),
                max_capture_bytes=_MAX_CAPTURE_BYTES,
                abort_signal=abort_signal,
            )
        except OSError as error:
            return ToolExecutionResult(
                content=f"错误：命令启动失败（{error}）。",
                is_error=True,
                details={"command": command},
            )

    if run_err is not None:
        return ToolExecutionResult(
            content=run_err,
            is_error=True,
            details={"returncode": returncode, "command": command},
        )
    content = _format_command_output(
        returncode, stdout_text, stderr_text,
        max_output_bytes=policy.max_output_bytes, tag=f"shell-{final_argv[0]}", offload_dir=policy.offload_dir,
    )
    return ToolExecutionResult(
        content=content,
        is_error=(returncode != 0),
        details={"returncode": returncode, "command": command},
    )


DEFAULT_SANDBOX_FOREGROUND_TIMEOUT_S = 60.0
DEFAULT_SANDBOX_YIELD_MS = 5000
DEFAULT_SANDBOX_BG_YIELD_MS = 250
MAX_SANDBOX_YIELD_MS = 30_000
DEFAULT_SANDBOX_READ_WAIT_S = 5.0
MAX_SANDBOX_READ_WAIT_S = 60.0
DEFAULT_SANDBOX_MAX_EXECUTIONS = 12
DEFAULT_SANDBOX_BUFFER_BYTES = 512 * 1024
_SECRET_ENV_KEY_RE = re.compile(
    r"(?:^|_)(?:API_?KEYS?|SECRETS?|TOKENS?|PASSWORDS?|PASSWD|PRIVATE_KEYS?|CREDENTIALS?|AUTH)(?:$|_)",
    re.IGNORECASE,
)
SandboxStatus = Literal["running", "completed", "failed", "timeout", "stopped"]
SandboxFinishReason = Literal["", "natural", "timeout", "stopped", "shutdown", "evicted"]
TaskCompleteCallback = Callable[[dict[str, object]], None]


# 沙箱统一执行协议结构化返回结果（覆盖短命令终态、长命令 execution_id 句柄与终止结果）
@dataclass(frozen=True)
class SandboxExecutionResult:
    execution_id: int | None
    status: SandboxStatus
    exit_code: int | None
    output: str
    duration_ms: float
    finish_reason: SandboxFinishReason = ""


# 构造沙箱子进程环境：剥离敏感凭据与含密码代理环境变量，设置非交互终端默认值
def _build_sandbox_env(base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    source = os.environ if base_env is None else base_env
    cleaned: dict[str, str] = {}
    for key, val in source.items():
        upper = key.upper()
        if upper == "TELEGRAM_PROXY":
            continue
        if _SECRET_ENV_KEY_RE.search(upper):
            continue
        if (upper == "PROXY" or upper.endswith("_PROXY")) and "@" in val:
            continue
        cleaned[key] = val
    cleaned["NO_COLOR"] = "1"
    cleaned["TERM"] = "dumb"
    cleaned["PAGER"] = "cat"
    cleaned["GIT_PAGER"] = "cat"
    cleaned["GIT_TERMINAL_PROMPT"] = "0"
    cleaned["PYTHONUNBUFFERED"] = "1"
    cleaned.setdefault("LANG", "C.UTF-8")
    cleaned.setdefault("LC_ALL", "C.UTF-8")
    return cleaned


# 解析沙箱默认 Shell 执行 argv（优先 /bin/bash -lc，缺失时回退 /bin/sh -c）
def _resolve_sandbox_shell_argv(command: str) -> tuple[str, ...]:
    bash_path = "/bin/bash" if Path("/bin/bash").is_file() else shutil.which("bash")
    if bash_path:
        return (bash_path, "-lc", command)
    sh_path = "/bin/sh" if Path("/bin/sh").is_file() else (shutil.which("sh") or "/bin/sh")
    return (sh_path, "-c", command)


# 解析沙箱命令工作目录：默认落于 data_root/workspace，支持相对或绝对 cwd 覆盖并校验目录存在
def _resolve_sandbox_cwd(
    cwd: str | None,
    *,
    data_root: Path | None,
    offload_dir: Path | None,
    project_root: Path,
) -> Path:
    if data_root is not None:
        default_dir = data_root.resolve() / "workspace"
        default_dir.mkdir(parents=True, exist_ok=True)
    elif offload_dir is not None:
        default_dir = offload_dir.resolve().parent
        default_dir.mkdir(parents=True, exist_ok=True)
    else:
        default_dir = project_root.resolve()
    if cwd is None or not cwd.strip():
        return default_dir
    raw = Path(cwd.strip()).expanduser()
    resolved = raw.resolve() if raw.is_absolute() else (default_dir / raw).resolve()
    if not resolved.is_dir():
        raise ValueError(f"工作目录不存在或不是目录：{cwd}")
    return resolved


# 单个受管沙箱进程执行记录：维护有界尾部环形缓冲、增量读游标、完成事件与超时定时器
class _ExecutionRecord:
    # 初始化进程记录与线程同步原语
    def __init__(
        self,
        *,
        execution_id: int,
        command: str,
        cwd: str,
        proc: subprocess.Popen[bytes],
        run_in_background: bool,
        max_buffer_bytes: int,
        on_complete: TaskCompleteCallback | None,
    ) -> None:
        self.execution_id = execution_id
        self.command = command
        self.cwd = cwd
        self.proc = proc
        self.run_in_background = run_in_background
        self.on_complete = on_complete
        self._max_buffer_bytes = max(64, max_buffer_bytes)
        self.started_at = time.monotonic()
        self.last_accessed = self.started_at
        self._cond = threading.Condition(threading.Lock())
        self._buffer = bytearray()
        self._buffer_start_offset = 0
        self._total_bytes_received = 0
        self._read_offset = 0
        self.status: SandboxStatus = "running"
        self.exit_code: int | None = None
        self.finish_reason: SandboxFinishReason = ""
        self.finished_at: float | None = None
        self.done_event = threading.Event()
        self.timer: threading.Timer | None = None
        self.reader_thread: threading.Thread | None = None

    # 追加新到达的输出字节并按有界上限滚动裁掉最旧头部，同时唤醒等待增量输出的线程
    def append_bytes(self, data: bytes) -> None:
        if not data:
            return
        with self._cond:
            self._buffer.extend(data)
            self._total_bytes_received += len(data)
            overflow = len(self._buffer) - self._max_buffer_bytes
            if overflow > 0:
                del self._buffer[:overflow]
                self._buffer_start_offset += overflow
            self._cond.notify_all()

    # 标记外部触发的终止原因（仅在尚未记录原因时生效，防止退出线程覆盖 timeout/stopped 标记）
    def mark_finish_reason(self, reason: SandboxFinishReason) -> bool:
        with self._cond:
            if self.done_event.is_set() or self.finish_reason:
                return False
            self.finish_reason = reason
            return True

    # 在子进程退出且管道读尽后收敛终态、取消定时器并唤醒全部等待方
    def mark_finished(self, exit_code: int) -> dict[str, object]:
        with self._cond:
            timer = self.timer
            self.timer = None
            self.exit_code = exit_code
            self.finished_at = time.monotonic()
            if not self.finish_reason:
                self.finish_reason = "natural"
            if self.finish_reason == "timeout":
                self.status = "timeout"
            elif self.finish_reason in {"stopped", "shutdown", "evicted"}:
                self.status = "stopped"
            else:
                self.status = "completed" if exit_code == 0 else "failed"
            tail_bytes = bytes(self._buffer[-2048:])
            duration_ms = round((self.finished_at - self.started_at) * 1000.0, 1)
            payload: dict[str, object] = {
                "execution_id": self.execution_id,
                "command": self.command,
                "cwd": self.cwd,
                "status": self.status,
                "exit_code": exit_code,
                "finish_reason": self.finish_reason,
                "duration_ms": duration_ms,
                "output_tail": tail_bytes.decode("utf-8", errors="replace").strip(),
            }
            self.done_event.set()
            self._cond.notify_all()
        if timer is not None:
            timer.cancel()
        return payload

    # 唤醒阻塞在条件变量上的等待线程（供 AbortSignal 协同取消回调使用）
    def wake_waiters(self) -> None:
        with self._cond:
            self._cond.notify_all()

    # 等待新输出到达、进程退出或取消信号触发（最多阻塞 wait_seconds 秒）
    def wait_for_update(
        self,
        wait_seconds: float,
        *,
        abort_signal: AbortSignal | None = None,
        wait_until_exit: bool = False,
    ) -> None:
        if wait_seconds <= 0.0:
            return
        deadline = time.monotonic() + wait_seconds
        unsub = abort_signal.subscribe(self.wake_waiters) if abort_signal is not None else None
        try:
            with self._cond:
                while True:
                    if self.done_event.is_set():
                        return
                    if abort_signal is not None and abort_signal.aborted:
                        return
                    if not wait_until_exit and self._total_bytes_received > self._read_offset:
                        return
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        return
                    self._cond.wait(timeout=remaining)
        finally:
            if unsub is not None:
                unsub()

    # 原子消费自上次读取以来的新增字节并同锁采样终态标志（防游标与 done_event 竞态丢输出）
    def consume_new_output(self) -> tuple[str, SandboxStatus, int | None, SandboxFinishReason, float, bool]:
        with self._cond:
            omitted = max(0, self._buffer_start_offset - self._read_offset)
            rel_start = max(0, self._read_offset - self._buffer_start_offset)
            raw = bytes(self._buffer[rel_start:])
            self._read_offset = self._total_bytes_received
            self.last_accessed = time.monotonic()
            end_ts = self.finished_at if self.finished_at is not None else self.last_accessed
            duration_ms = round((end_ts - self.started_at) * 1000.0, 1)
            status = self.status
            exit_code = self.exit_code
            reason = self.finish_reason
            is_finished = self.done_event.is_set()
        text = raw.decode("utf-8", errors="replace")
        if omitted > 0:
            prefix = f"[输出缓冲区溢出，已省略 {omitted} 字节较早输出]\n"
            text = prefix + text
        return text, status, exit_code, reason, duration_ms, is_finished


# 纯标准库沙箱统一进程管理器（对齐 Akashic 统一执行协议）：进程组隔离、增量游标、容量淘汰与优雅停机
class SandboxProcessManager:
    # 初始化最大并发/驻留执行数与单任务内存缓冲上限
    def __init__(
        self,
        *,
        max_executions: int = DEFAULT_SANDBOX_MAX_EXECUTIONS,
        max_buffer_bytes: int = DEFAULT_SANDBOX_BUFFER_BYTES,
    ) -> None:
        self._max_executions = max(1, int(max_executions))
        self._max_buffer_bytes = max(64, int(max_buffer_bytes))
        self._lock = threading.Lock()
        self._records: dict[int, _ExecutionRecord] = {}
        self._next_id = 1
        self._closed = False

    # 后台流式读取子进程合并输出管道直至 EOF，回收退出码并在后台任务结束时触发完成回调
    def _pump_and_reap(self, rec: _ExecutionRecord) -> None:
        pipe = rec.proc.stdout
        if pipe is not None:
            fd = pipe.fileno()
            try:
                while True:
                    try:
                        chunk = os.read(fd, 8192)
                    except InterruptedError:
                        continue
                    except OSError:
                        break
                    if not chunk:
                        break
                    rec.append_bytes(chunk)
            finally:
                try:
                    pipe.close()
                except OSError:
                    pass
        try:
            code = rec.proc.wait()
        except OSError:
            code = -1
        payload = rec.mark_finished(code)
        if (
            rec.run_in_background
            and rec.on_complete is not None
            and payload.get("finish_reason") != "shutdown"
        ):
            try:
                rec.on_complete(payload)
            except Exception:  # noqa: BLE001
                pass

    # 硬超时回调：标记 timeout 原因并整组回收目标进程树
    def _on_hard_timeout(self, rec: _ExecutionRecord) -> None:
        if rec.mark_finish_reason("timeout"):
            _kill_process_group(rec.proc, graceful_timeout=0.2)

    # 启动一条沙箱命令：同锁完成容量淘汰、计时器/读线程挂载与入表，等待 yield_time_ms 后返回终态或 execution_id
    def start_command(
        self,
        command: str,
        *,
        cwd: Path,
        yield_time_ms: int = DEFAULT_SANDBOX_YIELD_MS,
        hard_timeout_s: float = DEFAULT_SANDBOX_FOREGROUND_TIMEOUT_S,
        run_in_background: bool = False,
        abort_signal: AbortSignal | None = None,
        on_complete: TaskCompleteCallback | None = None,
    ) -> SandboxExecutionResult:
        if not isinstance(command, str) or not command.strip() or "\x00" in command:
            raise ValueError("command 必须是非空有效命令且不能包含 NUL。")
        if abort_signal is not None and abort_signal.aborted:
            raise ValueError("命令执行已取消。")
        with self._lock:
            if self._closed:
                raise RuntimeError("沙箱进程管理器已关闭，无法启动新命令。")

        argv = _resolve_sandbox_shell_argv(command)
        env = _build_sandbox_env()
        proc = subprocess.Popen(
            argv,
            shell=False,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )

        evicted_running: list[_ExecutionRecord] = []
        rec: _ExecutionRecord | None = None
        reader: threading.Thread | None = None
        timer: threading.Timer | None = None
        reader_started = False
        try:
            with self._lock:
                if not self._closed:
                    exec_id = self._next_id
                    self._next_id += 1
                    rec = _ExecutionRecord(
                        execution_id=exec_id,
                        command=command,
                        cwd=str(cwd),
                        proc=proc,
                        run_in_background=run_in_background,
                        max_buffer_bytes=self._max_buffer_bytes,
                        on_complete=on_complete,
                    )
                    if hard_timeout_s > 0.0:
                        timer = threading.Timer(hard_timeout_s, self._on_hard_timeout, args=(rec,))
                        timer.daemon = True
                        rec.timer = timer
                        timer.start()
                    reader = threading.Thread(
                        target=self._pump_and_reap,
                        args=(rec,),
                        name=f"sandbox-shell-{exec_id}",
                        daemon=True,
                    )
                    rec.reader_thread = reader
                    reader.start()
                    reader_started = True
                    while len(self._records) >= self._max_executions:
                        finished = [r for r in self._records.values() if r.done_event.is_set()]
                        if finished:
                            oldest = min(finished, key=lambda r: r.last_accessed)
                            self._records.pop(oldest.execution_id, None)
                        else:
                            oldest_running = min(self._records.values(), key=lambda r: r.last_accessed)
                            victim = self._records.pop(oldest_running.execution_id, None)
                            if victim is not None:
                                evicted_running.append(victim)
                    self._records[exec_id] = rec
        except BaseException:
            if rec is not None:
                rec.mark_finish_reason("stopped")
            if timer is not None:
                timer.cancel()
            if not reader_started and proc.stdout is not None:
                try:
                    proc.stdout.close()
                except OSError:
                    pass
            _kill_process_group(proc)
            if reader_started and reader is not None and reader.is_alive():
                reader.join(timeout=1.5)
            raise

        if rec is None or reader is None:
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except OSError:
                    pass
            _kill_process_group(proc)
            raise RuntimeError("沙箱进程管理器已关闭，无法启动新命令。")

        for victim in evicted_running:
            if victim.mark_finish_reason("evicted"):
                _kill_process_group(victim.proc, graceful_timeout=0.15)
            timer_v = victim.timer
            if timer_v is not None:
                timer_v.cancel()
            if victim.reader_thread is not None and victim.reader_thread.is_alive():
                victim.reader_thread.join(timeout=1.5)

        clamped_ms = max(0, min(int(yield_time_ms), MAX_SANDBOX_YIELD_MS))
        rec.wait_for_update(clamped_ms / 1000.0, abort_signal=abort_signal, wait_until_exit=True)
        if not run_in_background and abort_signal is not None and abort_signal.aborted and not rec.done_event.is_set():
            if rec.mark_finish_reason("stopped"):
                _kill_process_group(rec.proc, graceful_timeout=0.15)
            timer_ab = rec.timer
            if timer_ab is not None:
                timer_ab.cancel()
            reader.join(timeout=1.5)
        return self._collect_result(rec)

    # 统一消费单条任务的新增输出：严格依据同锁采样的 is_finished 决定出表与终态，杜绝末尾丢字节
    def _collect_result(self, rec: _ExecutionRecord) -> SandboxExecutionResult:
        output, status, exit_code, reason, duration_ms, is_finished = rec.consume_new_output()
        if is_finished:
            with self._lock:
                self._records.pop(rec.execution_id, None)
            return SandboxExecutionResult(
                execution_id=None,
                status=status,
                exit_code=exit_code,
                output=output,
                duration_ms=duration_ms,
                finish_reason=reason,
            )
        return SandboxExecutionResult(
            execution_id=rec.execution_id,
            status="running",
            exit_code=None,
            output=output,
            duration_ms=duration_ms,
            finish_reason="",
        )

    # 增量读取指定 execution_id 的新增输出：有新数据立即返回，否则最多等待 wait_seconds 秒
    def read_output(
        self,
        execution_id: int,
        *,
        wait_seconds: float = DEFAULT_SANDBOX_READ_WAIT_S,
        abort_signal: AbortSignal | None = None,
    ) -> SandboxExecutionResult:
        with self._lock:
            rec = self._records.get(execution_id)
        if rec is None:
            raise KeyError(f"未找到 execution_id={execution_id} 对应的运行任务。")
        clamped_wait = max(0.0, min(float(wait_seconds), MAX_SANDBOX_READ_WAIT_S))
        rec.wait_for_update(clamped_wait, abort_signal=abort_signal, wait_until_exit=False)
        return self._collect_result(rec)

    # 按 POSIX 进程组终止指定 execution_id 的全部子孙进程并回收句柄（已结束进程跳过 killpg 防 PID 复用）
    def stop_execution(self, execution_id: int) -> SandboxExecutionResult:
        with self._lock:
            rec = self._records.pop(execution_id, None)
        if rec is None:
            raise KeyError(f"未找到 execution_id={execution_id} 对应的运行任务。")
        if rec.mark_finish_reason("stopped"):
            _kill_process_group(rec.proc, graceful_timeout=0.2)
        timer = rec.timer
        if timer is not None:
            timer.cancel()
        if rec.reader_thread is not None and rec.reader_thread.is_alive():
            rec.reader_thread.join(timeout=2.0)
        output, status, exit_code, reason, duration_ms, _ = rec.consume_new_output()
        return SandboxExecutionResult(
            execution_id=execution_id,
            status=status,
            exit_code=exit_code,
            output=output,
            duration_ms=duration_ms,
            finish_reason=reason,
        )

    # 终止并回收管理器内全部活跃进程组，返回被终止的运行中任务数（管理器仍可继续接收新任务）
    def terminate_all(self, *, reason: SandboxFinishReason = "stopped") -> int:
        with self._lock:
            records = list(self._records.values())
            self._records.clear()
        terminated = 0
        for rec in records:
            if rec.mark_finish_reason(reason):
                terminated += 1
                _kill_process_group(rec.proc, graceful_timeout=0.15)
            timer = rec.timer
            if timer is not None:
                timer.cancel()
        for rec in records:
            if rec.reader_thread is not None and rec.reader_thread.is_alive():
                rec.reader_thread.join(timeout=1.5)
        return terminated

    # 永久关闭沙箱进程管理器：拒绝新任务并按进程组彻底清理所有残留作业
    def close(self) -> None:
        with self._lock:
            self._closed = True
        self.terminate_all(reason="shutdown")


# 解析并校验工具入参中的布尔开关字符串或布尔值（仅允许 true/false）
def _parse_bool_flag(raw: object, name: str, *, default: bool = False) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    norm = str(raw).strip().lower()
    if norm == "true":
        return True
    if norm == "false":
        return False
    raise ValueError(f"{name} 只能是 true 或 false。")


# 解析并校验非负数字工具参数（复用 require_non_negative_float 拒绝布尔值、NaN、Inf 与负数）
def _parse_optional_non_negative_float(raw: object, name: str) -> float | None:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    if isinstance(raw, bool):
        raise ValueError(f"{name} 必须是非负有限数字。")
    try:
        val = float(str(raw).strip())
    except (ValueError, TypeError) as error:
        raise ValueError(f"{name} 必须是非负有限数字。") from error
    return require_non_negative_float(val, name)


# 从 shell_config 提取正整数单次输出截断上限（缺省 8192 字节）
def _resolve_max_output_bytes(shell_config: Mapping[str, object] | None) -> int:
    raw = (shell_config or {}).get("max_output_bytes", 8192)
    return int(raw) if isinstance(raw, (int, float, str)) and not isinstance(raw, bool) else 8192


# 解析并校验正整数 execution_id 参数（拒绝布尔值与非正整数）
def _parse_execution_id(raw: object) -> int:
    if isinstance(raw, bool):
        raise ValueError("execution_id 必须是正整数。")
    try:
        val = int(str(raw).strip())
    except (ValueError, TypeError) as error:
        raise ValueError("execution_id 必须是正整数。") from error
    if val < 1:
        raise ValueError("execution_id 必须是正整数。")
    return val


# 格式化沙箱统一执行结果为 ToolExecutionResult（按状态与输出上限接入 TOAST 卸载）
def _format_sandbox_result(
    res: SandboxExecutionResult,
    *,
    max_output_bytes: int,
    offload_dir: Path | None,
) -> ToolExecutionResult:
    clean_out = res.output.strip()
    body = (
        truncate_or_offload(
            clean_out,
            max_output_bytes,
            tag="sandbox-shell",
            mode="head_tail",
            offload_dir=offload_dir,
        )
        if clean_out
        else ""
    )
    details: dict[str, object] = {
        "mode": "docker-sandbox",
        "status": res.status,
        "duration_ms": res.duration_ms,
    }
    if res.execution_id is not None:
        details["execution_id"] = res.execution_id
    if res.exit_code is not None:
        details["exit_code"] = res.exit_code
    if res.finish_reason:
        details["finish_reason"] = res.finish_reason

    if res.status == "running" and res.execution_id is not None:
        header = (
            f"状态：running（execution_id={res.execution_id}；可用 "
            f"read_task_output(execution_id={res.execution_id}) 增量读取输出，"
            f"或 stop_task(execution_id={res.execution_id}) 终止）"
        )
        content = f"{header}\n{body}" if body else f"{header}\n（暂无新增输出）"
        return ToolExecutionResult(content=content, is_error=False, details=details)

    if res.status == "timeout":
        header = f"错误：命令执行超时（退出码：{res.exit_code}，耗时 {res.duration_ms:.0f}ms）"
        content = f"{header}\n{body}" if body else header
        return ToolExecutionResult(content=content, is_error=True, details=details)

    if res.status == "stopped":
        id_part = f"execution_id={res.execution_id}，" if res.execution_id is not None else ""
        header = f"状态：stopped（{id_part}进程组已终止，退出码：{res.exit_code}）"
        content = f"{header}\n{body}" if body else header
        return ToolExecutionResult(content=content, is_error=False, details=details)

    header = f"退出码：{res.exit_code}"
    content = f"{header}\n{body}" if body else header
    return ToolExecutionResult(content=content, is_error=(res.exit_code != 0), details=details)


# 预处理 run_command 参数：规范化 run_in_background 布尔值与数字参数为工具流水线标准字符串
def _prepare_run_command_args(raw: Mapping[str, object]) -> Mapping[str, object]:
    cleaned = dict(raw)
    if "run_in_background" in cleaned and cleaned["run_in_background"] is not None:
        val = cleaned["run_in_background"]
        if isinstance(val, bool):
            cleaned["run_in_background"] = "true" if val else "false"
        elif isinstance(val, str):
            cleaned["run_in_background"] = val.strip().lower()
    for key in ("timeout", "yield_time_ms"):
        if key in cleaned and isinstance(cleaned[key], float) and cleaned[key].is_integer():
            cleaned[key] = str(int(cleaned[key]))
    if isinstance(cleaned.get("cwd"), str):
        stripped = str(cleaned["cwd"]).strip()
        if stripped:
            cleaned["cwd"] = stripped
    return cleaned


# 预处理任务控制工具参数：将浮点整数形式的 execution_id / wait_seconds 归一化为字符串
def _prepare_task_id_args(raw: Mapping[str, object]) -> Mapping[str, object]:
    cleaned = dict(raw)
    for key in ("execution_id", "wait_seconds"):
        if key in cleaned and isinstance(cleaned[key], float) and cleaned[key].is_integer():
            cleaned[key] = str(int(cleaned[key]))
    return cleaned


# 插件工具入口：宿主机默认执行只读白名单，开启 MY_HELPER_SANDBOX_SHELL=1 时启用完整沙箱 bash/后台执行协议
@tool(
    name="run_command",
    description=(
        "执行本地或 Docker 沙箱命令。宿主机默认处于只读白名单模式（仅放行 ls/find/grep/rg/cat/git 只读/pytest，禁管道与拼接）；"
        "在 Docker 沙箱模式（MY_HELPER_SANDBOX_SHELL=1）下启用完整 bash 执行、管道、可选 cwd、后台运行（run_in_background=true）"
        "与统一 execution_id 句柄（超时未结束自动返回 execution_id，供 read_task_output 增量读取与 stop_task 按进程组终止）。"
    ),
    parameters={
        "command": "要执行的命令字符串；沙箱模式支持完整 bash 语法与管道，宿主机只读模式仅支持单条白名单命令",
        "cwd": "可选（仅沙箱模式）：工作目录路径，默认 data/workspace/",
        "timeout": "可选（仅沙箱模式）：硬超时秒数（前台默认 60，后台默认 0 不设截止）",
        "yield_time_ms": "可选（仅沙箱模式）：初始等待毫秒数（0..30000，前台默认 5000，后台默认 250）",
        "run_in_background": "可选（仅沙箱模式）：是否后台运行并在完成时回调通知：true 或 false（默认 false）",
    },
    param_enums={"run_in_background": ("true", "false")},
    label="执行受控命令",
    risk="exec",
    prepare_arguments=_prepare_run_command_args,
)
def run_command(
    command: str,
    cwd: str | None = None,
    timeout: str | int | float | None = None,
    yield_time_ms: str | int | None = None,
    run_in_background: str | bool = "false",
    *,
    project_root: Path | None = None,
    data_root: Path | None = None,
    offload_dir: Path | None = None,
    shell_config: Mapping[str, object] | None = None,
    abort_signal: AbortSignal | None = None,
    sandbox_manager: SandboxProcessManager | None = None,
    on_task_complete: TaskCompleteCallback | None = None,
) -> ToolExecutionResult:
    try:
        is_bg = _parse_bool_flag(run_in_background, "run_in_background", default=False)
    except ValueError as error:
        return ToolExecutionResult(content=f"错误：{error}", is_error=True)

    if not is_sandbox_shell_enabled(shell_config):
        if is_bg or (cwd is not None and str(cwd).strip()):
            return ToolExecutionResult(
                content=(
                    "错误：当前处于宿主机只读模式（host-readonly），不支持后台执行或自定义 cwd；"
                    "请在 Docker 沙箱模式（MY_HELPER_SANDBOX_SHELL=1）下使用。"
                ),
                is_error=True,
            )
        policy = ShellPolicy.from_dict(
            shell_config,
            project_root=project_root or REPO_ROOT,
            offload_dir=offload_dir,
        )
        return execute_safe_command(command, policy, abort_signal=abort_signal)

    try:
        parsed_timeout = _parse_optional_non_negative_float(timeout, "timeout")
        parsed_yield = _parse_optional_non_negative_float(yield_time_ms, "yield_time_ms")
        resolved_cwd = _resolve_sandbox_cwd(
            cwd,
            data_root=data_root,
            offload_dir=offload_dir,
            project_root=project_root or REPO_ROOT,
        )
    except ValueError as error:
        return ToolExecutionResult(content=f"错误：{error}", is_error=True)

    max_out = _resolve_max_output_bytes(shell_config)
    eff_timeout = (
        parsed_timeout
        if parsed_timeout is not None
        else (0.0 if is_bg else DEFAULT_SANDBOX_FOREGROUND_TIMEOUT_S)
    )
    eff_yield_ms = (
        int(parsed_yield)
        if parsed_yield is not None
        else (DEFAULT_SANDBOX_BG_YIELD_MS if is_bg else DEFAULT_SANDBOX_YIELD_MS)
    )
    if sandbox_manager is None:
        return ToolExecutionResult(
            content="错误：沙箱进程管理器未初始化，无法执行沙箱命令。",
            is_error=True,
        )
    try:
        res = sandbox_manager.start_command(
            command,
            cwd=resolved_cwd,
            yield_time_ms=eff_yield_ms,
            hard_timeout_s=eff_timeout,
            run_in_background=is_bg,
            abort_signal=abort_signal,
            on_complete=on_task_complete if is_bg else None,
        )
    except (ValueError, RuntimeError, OSError) as error:
        return ToolExecutionResult(content=f"错误：{error}", is_error=True)
    return _format_sandbox_result(res, max_output_bytes=max_out, offload_dir=offload_dir)


# 插件工具入口：按 execution_id 增量读取沙箱运行中任务的新增输出与最终退出状态
@tool(
    name="read_task_output",
    description=(
        "读取沙箱模式中正在运行或刚结束命令（由 run_command 返回 execution_id）的增量输出。"
        "仅返回自上次读取以来的新增片段（零重复），进程退出后返回最终退出码并释放句柄。"
    ),
    parameters={
        "execution_id": "run_command 返回的整数任务句柄 execution_id",
        "wait_seconds": "可选：若尚无新输出最多等待秒数（0..60，默认 5）",
    },
    label="读取任务输出",
    risk="read",
    parallel=True,
    prepare_arguments=_prepare_task_id_args,
)
def read_task_output(
    execution_id: str | int,
    wait_seconds: str | int | float | None = None,
    *,
    offload_dir: Path | None = None,
    shell_config: Mapping[str, object] | None = None,
    abort_signal: AbortSignal | None = None,
    sandbox_manager: SandboxProcessManager | None = None,
) -> ToolExecutionResult:
    if not is_sandbox_shell_enabled(shell_config):
        return ToolExecutionResult(
            content="错误：当前处于宿主机只读模式（host-readonly），未启用沙箱后台任务管理。",
            is_error=True,
        )
    try:
        exec_id = _parse_execution_id(execution_id)
        parsed_wait = _parse_optional_non_negative_float(wait_seconds, "wait_seconds")
    except ValueError as error:
        return ToolExecutionResult(content=f"错误：{error}", is_error=True)
    max_out = _resolve_max_output_bytes(shell_config)
    if sandbox_manager is None:
        return ToolExecutionResult(
            content="错误：沙箱进程管理器未初始化，无法读取后台任务输出。",
            is_error=True,
        )
    try:
        res = sandbox_manager.read_output(
            exec_id,
            wait_seconds=parsed_wait if parsed_wait is not None else DEFAULT_SANDBOX_READ_WAIT_S,
            abort_signal=abort_signal,
        )
    except KeyError as error:
        return ToolExecutionResult(content=f"错误：{error.args[0]}", is_error=True)
    return _format_sandbox_result(res, max_output_bytes=max_out, offload_dir=offload_dir)


# 插件工具入口：按 execution_id 沿 POSIX 进程组终止沙箱任务及全部派生子孙进程
@tool(
    name="stop_task",
    description="按 execution_id 终止沙箱中运行中的命令及其整个进程组（父进程与子孙进程一并回收）并释放句柄。",
    parameters={"execution_id": "要终止的整数任务句柄 execution_id"},
    label="终止任务",
    risk="exec",
    prepare_arguments=_prepare_task_id_args,
)
def stop_task(
    execution_id: str | int,
    *,
    offload_dir: Path | None = None,
    shell_config: Mapping[str, object] | None = None,
    sandbox_manager: SandboxProcessManager | None = None,
) -> ToolExecutionResult:
    if not is_sandbox_shell_enabled(shell_config):
        return ToolExecutionResult(
            content="错误：当前处于宿主机只读模式（host-readonly），未启用沙箱后台任务管理。",
            is_error=True,
        )
    try:
        exec_id = _parse_execution_id(execution_id)
    except ValueError as error:
        return ToolExecutionResult(content=f"错误：{error}", is_error=True)
    max_out = _resolve_max_output_bytes(shell_config)
    if sandbox_manager is None:
        return ToolExecutionResult(
            content="错误：沙箱进程管理器未初始化，无法终止后台任务。",
            is_error=True,
        )
    try:
        res = sandbox_manager.stop_execution(exec_id)
    except KeyError as error:
        return ToolExecutionResult(content=f"错误：{error.args[0]}", is_error=True)
    return _format_sandbox_result(res, max_output_bytes=max_out, offload_dir=offload_dir)
