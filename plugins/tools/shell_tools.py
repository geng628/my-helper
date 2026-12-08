"""受控白名单 Shell 命令与 Docker 沙箱进程插件（纯原生 asyncio.create_subprocess_exec + ToolUpdate 实时流）。"""
from __future__ import annotations

import asyncio
import codecs
import fnmatch
import inspect
import os
import re
import shlex
import shutil
import signal
import sys
import tempfile
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from personal_assistant.agent.tools import Tool, ToolExecutionResult, ToolUpdateCallback, ToolUpdateStream, tool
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


_LIVE_UPDATE_INTERVAL_S = 0.2
_LIVE_UPDATE_MAX_CHUNK_CHARS = 4096


# 增量 UTF-8 节流实时进度发射器（Pipe A fail-open）：无损拼接跨块中文多字节、~200ms 节流合并并在结束/转后台时确定性解绑
class _ThrottledUtf8Emitter:
    # 初始化增量解码器、节流窗口与可解绑回调句柄
    def __init__(
        self,
        callback: ToolUpdateCallback | None,
        *,
        stream: ToolUpdateStream = "stdout",
        interval_s: float = _LIVE_UPDATE_INTERVAL_S,
        max_chunk_chars: int = _LIVE_UPDATE_MAX_CHUNK_CHARS,
    ) -> None:
        self._callback: ToolUpdateCallback | None = callback
        self._stream: ToolUpdateStream = stream
        self._interval_s = max(0.0, float(interval_s))
        self._max_chunk_chars = max(64, int(max_chunk_chars))
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._pending: list[str] = []
        self._pending_chars = 0
        self._last_emit_at = 0.0
        self._flush_handle: asyncio.TimerHandle | None = None

    # 取消挂起的延迟冲刷定时器
    def _cancel_flush_timer(self) -> None:
        if self._flush_handle is not None:
            self._flush_handle.cancel()
            self._flush_handle = None

    # 按单块上限切片推送缓冲文本（Pipe A fail-open：吞掉回调普通异常，绝不中断子进程管道读取）
    def _emit_pending(self, now: float) -> None:
        self._cancel_flush_timer()
        cb = self._callback
        if cb is None or not self._pending:
            self._pending.clear()
            self._pending_chars = 0
            return
        combined = "".join(self._pending)
        self._pending.clear()
        self._pending_chars = 0
        self._last_emit_at = now
        for start in range(0, len(combined), self._max_chunk_chars):
            part = combined[start : start + self._max_chunk_chars]
            if not part:
                continue
            try:
                cb(part, stream=self._stream)
            except Exception:
                return

    # 喂入管道原始字节块：经增量 UTF-8 解码后按节流窗口立即推送或挂起短定时冲刷
    def feed(self, data: bytes) -> None:
        if self._callback is None or not data:
            return
        text = self._decoder.decode(data, final=False)
        if not text:
            return
        self._pending.append(text)
        self._pending_chars += len(text)
        now = time.monotonic()
        if (
            self._last_emit_at == 0.0
            or (now - self._last_emit_at) >= self._interval_s
            or self._pending_chars >= self._max_chunk_chars
        ):
            self._emit_pending(now)
        elif self._flush_handle is None:
            delay = max(0.01, self._interval_s - (now - self._last_emit_at))
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                self._emit_pending(now)
            else:
                self._flush_handle = loop.call_later(delay, self.flush)

    # 冲刷缓冲中的未发片段；final=True 时额外吐出不完整 UTF-8 尾字节替代符
    def flush(self, *, final: bool = False) -> None:
        self._cancel_flush_timer()
        if self._callback is None:
            self._pending.clear()
            self._pending_chars = 0
            return
        if final:
            tail = self._decoder.decode(b"", final=True)
            if tail:
                self._pending.append(tail)
                self._pending_chars += len(tail)
        if self._pending:
            self._emit_pending(time.monotonic())

    # 永久解绑实时回调并清理挂起定时器（用于任务完成、取消或移交后台 execution_id 后杜绝滞后事件）
    def detach(self) -> None:
        self._cancel_flush_timer()
        self._callback = None
        self._pending.clear()
        self._pending_chars = 0


# 同步向子进程组发信号：仅在主进程未回收或管道未 EOF（后代仍钉住 PGID）时调用 os.killpg，彻底杜绝 PID 复用误杀
def _signal_process_group_sync(
    proc: asyncio.subprocess.Process,
    sig: int,
    *,
    pipe_eof: bool,
) -> bool:
    if proc.returncode is not None and pipe_eof:
        return False
    try:
        os.killpg(proc.pid, sig)
        return True
    except ProcessLookupError:
        return False
    except OSError:
        if proc.returncode is None:
            try:
                if sig == signal.SIGTERM:
                    proc.terminate()
                else:
                    proc.kill()
                return True
            except OSError:
                return False
        return False


# 异步按进程组终止子进程树：支持可选优雅 SIGTERM 窗口，严格以 (returncode is None or not pipe_eof) 防 PID 复用误杀
async def _kill_process_group(
    proc: asyncio.subprocess.Process,
    *,
    pipe_eof_event: asyncio.Event | None = None,
    graceful_timeout: float = 0.0,
) -> None:
    is_eof = True if pipe_eof_event is None else pipe_eof_event.is_set()
    if proc.returncode is not None and is_eof:
        return
    try:
        if graceful_timeout > 0.0:
            _signal_process_group_sync(proc, signal.SIGTERM, pipe_eof=is_eof)
            try:
                async with asyncio.timeout(graceful_timeout):
                    if pipe_eof_event is not None:
                        await pipe_eof_event.wait()
                    if proc.returncode is None:
                        await proc.wait()
            except TimeoutError:
                pass
    except BaseException:
        is_eof = True if pipe_eof_event is None else pipe_eof_event.is_set()
        _signal_process_group_sync(proc, signal.SIGKILL, pipe_eof=is_eof)
        raise
    is_eof = True if pipe_eof_event is None else pipe_eof_event.is_set()
    if proc.returncode is not None and is_eof:
        return
    _signal_process_group_sync(proc, signal.SIGKILL, pipe_eof=is_eof)
    try:
        async with asyncio.timeout(2.0):
            if pipe_eof_event is not None and not pipe_eof_event.is_set():
                await pipe_eof_event.wait()
            await proc.wait()
    except TimeoutError:
        pass


# 等待子进程组长退出（绕开 CPython asyncio.Process.wait 需等待全部管道 EOF 才返回、导致孙进程持管道挂死的问题）
async def _wait_leader_exit(proc: asyncio.subprocess.Process) -> int:
    wait_coro = asyncio.create_task(proc.wait())
    try:
        while proc.returncode is None:
            done, _ = await asyncio.wait({wait_coro}, timeout=0.05)
            if done:
                return wait_coro.result()
        return proc.returncode
    finally:
        if not wait_coro.done():
            wait_coro.cancel()
            await asyncio.gather(wait_coro, return_exceptions=True)


# 以原生 asyncio.create_subprocess_exec、独立进程组、限长增量 UTF-8 实时流、总超时强杀与即时 CancelledError 清理执行受控子进程
async def _run_subprocess_limited(
    cmd_argv: tuple[str, ...],
    *,
    cwd: Path,
    timeout: float,
    env: Mapping[str, str],
    max_capture_bytes: int,
    on_update: ToolUpdateCallback | None = None,
) -> tuple[int, str, str, str | None]:
    proc = await asyncio.create_subprocess_exec(
        *cmd_argv,
        cwd=cwd,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=dict(env),
        start_new_session=True,
    )
    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []
    overflow_event = asyncio.Event()
    stdout_eof = asyncio.Event()
    stderr_eof = asyncio.Event()
    pipes_eof = asyncio.Event()
    out_emitter = _ThrottledUtf8Emitter(on_update, stream="stdout") if on_update is not None else None
    err_emitter = _ThrottledUtf8Emitter(on_update, stream="stderr") if on_update is not None else None

    # 标记单管道真实到达 EOF；仅当 stdout 与 stderr 均真实 EOF 时置位 pipes_eof
    def _mark_eof(ev: asyncio.Event) -> None:
        ev.set()
        if stdout_eof.is_set() and stderr_eof.is_set():
            pipes_eof.set()

    # 异步有界读取单个子进程管道并实时喂给增量 UTF-8 发射器；超限时置位 overflow 且不伪造 EOF
    async def _drain_stream(
        stream: asyncio.StreamReader | None,
        chunks: list[bytes],
        eof_ev: asyncio.Event,
        emitter: _ThrottledUtf8Emitter | None,
    ) -> None:
        total = 0
        eof_seen = False
        try:
            if stream is None:
                eof_seen = True
                return
            while True:
                block = await stream.read(16384)
                if not block:
                    eof_seen = True
                    break
                remaining = max_capture_bytes - total
                if remaining > 0:
                    keep = block[:remaining]
                    chunks.append(keep)
                    total += len(keep)
                    if emitter is not None:
                        emitter.feed(keep)
                if len(block) > remaining:
                    overflow_event.set()
                    break
        finally:
            if eof_seen:
                if emitter is not None:
                    emitter.flush(final=True)
                _mark_eof(eof_ev)

    stdout_task = asyncio.create_task(_drain_stream(proc.stdout, out_chunks, stdout_eof, out_emitter))
    stderr_task = asyncio.create_task(_drain_stream(proc.stderr, err_chunks, stderr_eof, err_emitter))
    wait_task = asyncio.create_task(_wait_leader_exit(proc))
    overflow_task = asyncio.create_task(overflow_event.wait())

    # 同步解绑全部实时流发射器，取消任何残留节流定时器
    def _detach_emitters() -> None:
        if out_emitter is not None:
            out_emitter.detach()
        if err_emitter is not None:
            err_emitter.detach()

    # 丢弃式排空单个管道直至 EOF，确保已 SIGKILL 子进程的 _UnixReadPipeTransport 确定性关闭不漏 FD
    async def _discard_until_eof(stream: asyncio.StreamReader | None) -> None:
        if stream is None:
            return
        while True:
            chunk = await stream.read(65536)
            if not chunk:
                return

    # 有界回收子进程（确保已强杀进程排空残余管道缓冲并完成 transport 释放）与全部读写辅助任务
    async def _teardown_all() -> None:
        await asyncio.gather(stdout_task, stderr_task, wait_task, overflow_task, return_exceptions=True)
        await asyncio.gather(
            _discard_until_eof(proc.stdout),
            _discard_until_eof(proc.stderr),
            return_exceptions=True,
        )
        await proc.wait()

    try:
        try:
            async with asyncio.timeout(timeout):
                await asyncio.wait({wait_task, overflow_task}, return_when=asyncio.FIRST_COMPLETED)
        except TimeoutError:
            _detach_emitters()
            _signal_process_group_sync(proc, signal.SIGKILL, pipe_eof=pipes_eof.is_set())
            for task in (overflow_task, stdout_task, stderr_task):
                if not task.done():
                    task.cancel()
            try:
                await asyncio.wait_for(_teardown_all(), timeout=1.0)
            except TimeoutError:
                pass
            return -1, "", "", f"错误：命令执行超时（>{timeout:g}s）。"

        if overflow_event.is_set():
            _detach_emitters()
            _signal_process_group_sync(proc, signal.SIGKILL, pipe_eof=pipes_eof.is_set())
            for task in (stdout_task, stderr_task, wait_task):
                if not task.done():
                    task.cancel()
            try:
                await asyncio.wait_for(_teardown_all(), timeout=1.0)
            except TimeoutError:
                pass
            return -1, "", "", f"错误：命令输出超过单流硬上限（>{max_capture_bytes} 字节），已强制终止。"

        # 组长退出后共享短窗口等待管道排空；超时未 EOF 说明存在孙进程占住管道，PGID 仍被内核钉住可安全按组强杀
        if not pipes_eof.is_set():
            try:
                async with asyncio.timeout(0.25):
                    await pipes_eof.wait()
            except TimeoutError:
                pass
        if not pipes_eof.is_set() or proc.returncode is None:
            _signal_process_group_sync(proc, signal.SIGKILL, pipe_eof=pipes_eof.is_set())
            try:
                async with asyncio.timeout(1.0):
                    await asyncio.gather(stdout_task, stderr_task, wait_task, return_exceptions=True)
                    await proc.wait()
            except TimeoutError:
                for task in (stdout_task, stderr_task):
                    if not task.done():
                        task.cancel()
                await asyncio.gather(stdout_task, stderr_task, return_exceptions=True)
        else:
            await asyncio.gather(stdout_task, stderr_task, return_exceptions=True)
            await proc.wait()

        if not overflow_task.done():
            overflow_task.cancel()
            await asyncio.gather(overflow_task, return_exceptions=True)

        if overflow_event.is_set():
            return -1, "", "", f"错误：命令输出超过单流硬上限（>{max_capture_bytes} 字节），已强制终止。"
        return (
            proc.returncode if proc.returncode is not None else 0,
            b"".join(out_chunks).decode("utf-8", errors="replace"),
            b"".join(err_chunks).decode("utf-8", errors="replace"),
            None,
        )
    except BaseException:
        # 遇 CancelledError 时必须先同步强杀进程组、取消子任务，再有界 shield 回收并原样重抛
        _detach_emitters()
        _signal_process_group_sync(proc, signal.SIGKILL, pipe_eof=pipes_eof.is_set())
        for task in (overflow_task, stdout_task, stderr_task):
            if not task.done():
                task.cancel()
        teardown = asyncio.create_task(_teardown_all())
        try:
            await asyncio.wait_for(asyncio.shield(teardown), timeout=1.0)
        except BaseException:
            if not teardown.done():
                teardown.cancel()
        raise
    finally:
        _detach_emitters()
        if not overflow_task.done():
            overflow_task.cancel()


# 在安全策略护栏内异步执行单条受控命令，支持实时 ToolUpdate 推送并返回结构化 ToolExecutionResult
async def execute_safe_command(
    command: str,
    policy: ShellPolicy,
    *,
    on_update: ToolUpdateCallback | None = None,
) -> ToolExecutionResult:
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
            returncode, stdout_text, stderr_text, run_err = await _run_subprocess_limited(
                (executable, *final_argv[1:]),
                cwd=policy.cwd,
                timeout=policy.timeout,
                env=_build_isolated_env(safe_path, isolated_home),
                max_capture_bytes=_MAX_CAPTURE_BYTES,
                on_update=on_update,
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
TaskCompleteCallback = Callable[[dict[str, object]], None | Awaitable[None]]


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


# 单个受管异步沙箱进程执行记录：零线程无锁维护有界环形缓冲、增量读游标、实时流发射器与事件循环超时句柄
class _ExecutionRecord:
    # 初始化异步进程记录、asyncio 同步原语与可选前台实时输出发射器
    def __init__(
        self,
        *,
        execution_id: int,
        command: str,
        cwd: str,
        proc: asyncio.subprocess.Process,
        run_in_background: bool,
        max_buffer_bytes: int,
        on_complete: TaskCompleteCallback | None,
        on_update: ToolUpdateCallback | None = None,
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
        self._update_cond = asyncio.Condition()
        self._buffer = bytearray()
        self._buffer_start_offset = 0
        self._total_bytes_received = 0
        self._read_offset = 0
        self.status: SandboxStatus = "running"
        self.exit_code: int | None = None
        self.finish_reason: SandboxFinishReason = ""
        self.finished_at: float | None = None
        self.done_event = asyncio.Event()
        self.pipe_eof_event = asyncio.Event()
        self.timeout_handle: asyncio.TimerHandle | None = None
        self.timeout_kill_task: asyncio.Task[None] | None = None
        self.pump_task: asyncio.Task[None] | None = None
        self._live_emitter: _ThrottledUtf8Emitter | None = (
            _ThrottledUtf8Emitter(on_update, stream="stdout") if on_update is not None else None
        )

    # 取消挂起的事件循环超时回调句柄
    def cancel_timeout(self) -> None:
        if self.timeout_handle is not None:
            self.timeout_handle.cancel()
            self.timeout_handle = None

    # 解绑前台实时 ToolUpdate 发射器（支持移交后台前先冲刷前台窗口已收字节，解绑后零滞后回调）
    def detach_live_callback(self, *, flush: bool = False, final: bool = False) -> None:
        emitter = self._live_emitter
        if emitter is None:
            return
        if flush:
            emitter.flush(final=final)
        emitter.detach()
        self._live_emitter = None

    # 追加新到达的输出字节并按有界上限滚动裁掉最旧头部，同时喂给前台实时流并唤醒等待协程
    async def append_bytes(self, data: bytes) -> None:
        if not data:
            return
        async with self._update_cond:
            self._buffer.extend(data)
            self._total_bytes_received += len(data)
            overflow = len(self._buffer) - self._max_buffer_bytes
            if overflow > 0:
                del self._buffer[:overflow]
                self._buffer_start_offset += overflow
            if self._live_emitter is not None:
                self._live_emitter.feed(data)
            self._update_cond.notify_all()

    # 标记外部触发的终止原因（仅在尚未记录原因时生效，防止退出协程覆盖 timeout/stopped 标记）
    def mark_finish_reason(self, reason: SandboxFinishReason) -> bool:
        if self.done_event.is_set() or self.finish_reason:
            return False
        self.finish_reason = reason
        return True

    # 在子进程退出且管道读尽后收敛终态、取消定时器、冲刷并解绑实时流并唤醒全部等待协程
    async def mark_finished(self, exit_code: int) -> dict[str, object]:
        self.cancel_timeout()
        self.detach_live_callback(flush=True, final=True)
        async with self._update_cond:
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
            self._update_cond.notify_all()
        return payload

    # 异步等待新输出到达或进程退出（最多等待 wait_seconds 秒；绝不吞掉 CancelledError）
    async def wait_for_update(
        self,
        wait_seconds: float,
        *,
        wait_until_exit: bool = False,
    ) -> None:
        if wait_seconds <= 0.0:
            return
        if self.done_event.is_set():
            return
        if not wait_until_exit and self._total_bytes_received > self._read_offset:
            return
        try:
            async with asyncio.timeout(wait_seconds):
                async with self._update_cond:
                    await self._update_cond.wait_for(
                        lambda: self.done_event.is_set()
                        or (not wait_until_exit and self._total_bytes_received > self._read_offset)
                    )
        except TimeoutError:
            return

    # 同步原子消费自上次读取以来的新增字节并同帧采样终态标志（单线程事件循环天然无锁防竞态）
    def consume_new_output(self) -> tuple[str, SandboxStatus, int | None, SandboxFinishReason, float, bool]:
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


# 纯异步沙箱统一进程管理器（零线程零锁，大幅节省 Docker pids_limit）：进程组隔离、实时流、增量游标与优雅停机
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
        self._records: dict[int, _ExecutionRecord] = {}
        self._next_id = 1
        self._closed = False

    # 异步流式读取子进程合并输出管道直至真实 EOF，回收退出码并在后台任务结束时触发同步/异步完成回调
    async def _pump_and_reap(self, rec: _ExecutionRecord) -> None:
        stream = rec.proc.stdout
        try:
            if stream is not None:
                while True:
                    chunk = await stream.read(8192)
                    if not chunk:
                        break
                    await rec.append_bytes(chunk)
        finally:
            rec.pipe_eof_event.set()
        try:
            code = await rec.proc.wait()
        except OSError:
            code = -1
        if rec.timeout_kill_task is not None and not rec.timeout_kill_task.done():
            rec.timeout_kill_task.cancel()
            await asyncio.gather(rec.timeout_kill_task, return_exceptions=True)
        payload = await rec.mark_finished(code)
        if (
            rec.run_in_background
            and rec.on_complete is not None
            and payload.get("finish_reason") != "shutdown"
        ):
            try:
                cb_res = rec.on_complete(payload)
                if inspect.isawaitable(cb_res):
                    await cb_res
            except Exception:
                pass

    # 硬超时事件循环回调：标记 timeout 原因并异步整组回收目标进程树
    def _on_hard_timeout(self, rec: _ExecutionRecord) -> None:
        rec.timeout_handle = None
        if rec.mark_finish_reason("timeout"):
            rec.timeout_kill_task = asyncio.create_task(
                _kill_process_group(
                    rec.proc,
                    pipe_eof_event=rec.pipe_eof_event,
                    graceful_timeout=0.2,
                )
            )

    # 安全回收单条被淘汰或中途关闭的记录（取消定时器、按组强杀并有界等待 pump_task 退出）
    async def _reap_record(self, rec: _ExecutionRecord, *, graceful_timeout: float = 0.15) -> None:
        rec.cancel_timeout()
        rec.detach_live_callback(flush=False)
        await _kill_process_group(
            rec.proc,
            pipe_eof_event=rec.pipe_eof_event,
            graceful_timeout=graceful_timeout,
        )
        if rec.timeout_kill_task is not None and not rec.timeout_kill_task.done():
            rec.timeout_kill_task.cancel()
            await asyncio.gather(rec.timeout_kill_task, return_exceptions=True)
        if rec.pump_task is not None and not rec.pump_task.done():
            try:
                await asyncio.wait_for(asyncio.shield(rec.pump_task), timeout=1.5)
            except BaseException:
                pass

    # 启动一条异步沙箱命令：原子完成容量淘汰、超时句柄/读协程挂载与入表，前台窗口推送 ToolUpdate，转后台时自动解绑
    async def start_command(
        self,
        command: str,
        *,
        cwd: Path,
        yield_time_ms: int = DEFAULT_SANDBOX_YIELD_MS,
        hard_timeout_s: float = DEFAULT_SANDBOX_FOREGROUND_TIMEOUT_S,
        run_in_background: bool = False,
        on_complete: TaskCompleteCallback | None = None,
        on_update: ToolUpdateCallback | None = None,
    ) -> SandboxExecutionResult:
        if not isinstance(command, str) or not command.strip() or "\x00" in command:
            raise ValueError("command 必须是非空有效命令且不能包含 NUL。")
        if self._closed:
            raise RuntimeError("沙箱进程管理器已关闭，无法启动新命令。")

        argv = _resolve_sandbox_shell_argv(command)
        env = _build_sandbox_env()
        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=cwd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )

        # 若并发 aclose() 在 create_subprocess_exec 挂起期间已发生，立即按组强杀并排空管道防 FD 与孤儿泄漏
        if self._closed:
            _signal_process_group_sync(proc, signal.SIGKILL, pipe_eof=False)
            if proc.stdout is not None:
                try:
                    async with asyncio.timeout(1.0):
                        await proc.stdout.read()
                except (OSError, TimeoutError):
                    pass
            try:
                async with asyncio.timeout(1.0):
                    await proc.wait()
            except TimeoutError:
                pass
            raise RuntimeError("沙箱进程管理器已关闭，无法启动新命令。")

        # 同步无 await 段内完成入表与 LRU 容量淘汰，严格保证 len(self._records) <= self._max_executions 不变量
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
            on_update=on_update,
        )
        loop = asyncio.get_running_loop()
        if hard_timeout_s > 0.0:
            rec.timeout_handle = loop.call_later(hard_timeout_s, self._on_hard_timeout, rec)
        rec.pump_task = asyncio.create_task(self._pump_and_reap(rec))

        evicted_running: list[_ExecutionRecord] = []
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

        clamped_ms = max(0, min(int(yield_time_ms), MAX_SANDBOX_YIELD_MS))
        try:
            for victim in evicted_running:
                victim.mark_finish_reason("evicted")
                await self._reap_record(victim, graceful_timeout=0.15)
            await rec.wait_for_update(clamped_ms / 1000.0, wait_until_exit=True)
        except BaseException:
            # 遇 CancelledError：同步解绑实时流；前台任务与未回收被淘汰任务先同步强杀进程组，再统一有界 shield 回收并原样重抛
            rec.detach_live_callback(flush=False)
            pumps_to_wait: list[asyncio.Task[None]] = []
            for victim in evicted_running:
                victim.cancel_timeout()
                victim.detach_live_callback(flush=False)
                _signal_process_group_sync(
                    victim.proc,
                    signal.SIGKILL,
                    pipe_eof=victim.pipe_eof_event.is_set(),
                )
                if victim.pump_task is not None and not victim.pump_task.done():
                    pumps_to_wait.append(victim.pump_task)
            if not run_in_background and not rec.done_event.is_set():
                rec.mark_finish_reason("stopped")
                rec.cancel_timeout()
                _signal_process_group_sync(
                    rec.proc,
                    signal.SIGKILL,
                    pipe_eof=rec.pipe_eof_event.is_set(),
                )
                self._records.pop(rec.execution_id, None)
                if rec.pump_task is not None and not rec.pump_task.done():
                    pumps_to_wait.append(rec.pump_task)
            if pumps_to_wait:
                try:
                    await asyncio.wait_for(
                        asyncio.shield(asyncio.gather(*pumps_to_wait, return_exceptions=True)),
                        timeout=1.0,
                    )
                except BaseException:
                    pass
            raise
        finally:
            # 离开前台窗口（自然完成或转入后台 execution_id）时冲刷前台缓存并彻底解绑 ToolUpdate 回调
            rec.detach_live_callback(flush=True, final=rec.done_event.is_set())

        return self._collect_result(rec)

    # 统一消费单条任务的新增输出：严格依据同帧采样的 is_finished 决定出表与终态，杜绝末尾丢字节
    def _collect_result(self, rec: _ExecutionRecord) -> SandboxExecutionResult:
        output, status, exit_code, reason, duration_ms, is_finished = rec.consume_new_output()
        if is_finished:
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

    # 增量读取指定 execution_id 的新增输出：有新数据立即返回，否则最多等待 wait_seconds 秒（取消等待绝不杀后台进程）
    async def read_output(
        self,
        execution_id: int,
        *,
        wait_seconds: float = DEFAULT_SANDBOX_READ_WAIT_S,
    ) -> SandboxExecutionResult:
        rec = self._records.get(execution_id)
        if rec is None:
            raise KeyError(f"未找到 execution_id={execution_id} 对应的运行任务。")
        clamped_wait = max(0.0, min(float(wait_seconds), MAX_SANDBOX_READ_WAIT_S))
        await rec.wait_for_update(clamped_wait, wait_until_exit=False)
        return self._collect_result(rec)

    # 按 POSIX 进程组异步终止指定 execution_id 的全部子孙进程并回收句柄（已结束+EOF 进程跳过 killpg 防 PID 复用）
    async def stop_execution(self, execution_id: int) -> SandboxExecutionResult:
        rec = self._records.pop(execution_id, None)
        if rec is None:
            raise KeyError(f"未找到 execution_id={execution_id} 对应的运行任务。")
        rec.cancel_timeout()
        rec.detach_live_callback(flush=False)
        if rec.mark_finish_reason("stopped"):
            await _kill_process_group(
                rec.proc,
                pipe_eof_event=rec.pipe_eof_event,
                graceful_timeout=0.2,
            )
        if rec.timeout_kill_task is not None and not rec.timeout_kill_task.done():
            rec.timeout_kill_task.cancel()
            await asyncio.gather(rec.timeout_kill_task, return_exceptions=True)
        if rec.pump_task is not None and not rec.pump_task.done():
            try:
                await asyncio.wait_for(asyncio.shield(rec.pump_task), timeout=2.0)
            except BaseException:
                pass
        output, status, exit_code, reason, duration_ms, _ = rec.consume_new_output()
        return SandboxExecutionResult(
            execution_id=execution_id,
            status=status,
            exit_code=exit_code,
            output=output,
            duration_ms=duration_ms,
            finish_reason=reason,
        )

    # 异步终止并回收管理器内全部活跃进程组，返回被终止的运行中任务数（管理器仍可继续接收新任务）
    async def terminate_all(self, *, reason: SandboxFinishReason = "stopped") -> int:
        records = list(self._records.values())
        self._records.clear()
        to_kill: list[_ExecutionRecord] = []
        for rec in records:
            rec.cancel_timeout()
            rec.detach_live_callback(flush=False)
            if rec.mark_finish_reason(reason):
                to_kill.append(rec)
        if to_kill:
            await asyncio.gather(
                *(self._reap_record(rec, graceful_timeout=0.15) for rec in to_kill),
                return_exceptions=True,
            )
        remaining_pumps = [
            rec.pump_task
            for rec in records
            if rec.pump_task is not None and not rec.pump_task.done()
        ]
        if remaining_pumps:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*remaining_pumps, return_exceptions=True),
                    timeout=1.5,
                )
            except TimeoutError:
                pass
        return len(to_kill)

    # 永久异步关闭沙箱进程管理器：拒绝新任务并按进程组彻底清理所有残留作业
    async def aclose(self) -> None:
        self._closed = True
        await self.terminate_all(reason="shutdown")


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


_RUN_COMMAND_SANDBOX_DESCRIPTION = (
    "在当前 Docker 容器沙箱中直接执行完整 bash 命令（支持管道、重定向、任意容器内已安装系统命令与可选 cwd）；"
    "支持后台运行（run_in_background=true）与统一 execution_id 句柄"
    "（超时未结束自动返回 execution_id，供 read_task_output 增量读取与 stop_task 按进程组终止）。"
)
_RUN_COMMAND_HOST_READONLY_DESCRIPTION = (
    "执行宿主机受控只读命令（当前处于宿主机只读白名单模式，仅放行 ls/find/grep/rg/cat/git 只读/pytest 等只读命令，"
    "禁管道与拼接；如需完整 bash 与后台任务，请启用 Docker 沙箱模式 MY_HELPER_SANDBOX_SHELL=1）。"
)


# 按当前运行模式（docker-sandbox / host-readonly）动态裁剪 run_command 的工具描述，避免沙箱模式下误导模型自我审查
def adapt_tool_spec(spec: Tool, context: Mapping[str, object]) -> Tool:
    if spec.name != "run_command":
        return spec
    raw_shell_cfg = context.get("shell_config")
    if raw_shell_cfg is None:
        raw_shell_cfg = spec.bound_kwargs.get("shell_config")
    shell_cfg = raw_shell_cfg if isinstance(raw_shell_cfg, Mapping) else None
    params = dict(spec.parameters)
    if is_sandbox_shell_enabled(shell_cfg):
        params["command"] = "要执行的 bash 命令字符串（当前沙箱模式支持完整 bash 语法、管道与系统命令）"
        return replace(
            spec,
            description=_RUN_COMMAND_SANDBOX_DESCRIPTION,
            parameters=params,
            label="执行沙箱命令",
        )
    params["command"] = "要执行的单条宿主机只读白名单命令字符串"
    return replace(
        spec,
        description=_RUN_COMMAND_HOST_READONLY_DESCRIPTION,
        parameters=params,
        label="执行受控命令",
    )


# 插件异步工具入口：宿主机默认执行只读白名单，开启 MY_HELPER_SANDBOX_SHELL=1 时启用完整沙箱 bash/后台执行协议并实时推送 ToolUpdate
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
async def run_command(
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
    sandbox_manager: SandboxProcessManager | None = None,
    on_task_complete: TaskCompleteCallback | None = None,
    on_update: ToolUpdateCallback | None = None,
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
        return await execute_safe_command(command, policy, on_update=on_update)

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
        res = await sandbox_manager.start_command(
            command,
            cwd=resolved_cwd,
            yield_time_ms=eff_yield_ms,
            hard_timeout_s=eff_timeout,
            run_in_background=is_bg,
            on_complete=on_task_complete if is_bg else None,
            on_update=on_update,
        )
    except (ValueError, RuntimeError, OSError) as error:
        return ToolExecutionResult(content=f"错误：{error}", is_error=True)
    return _format_sandbox_result(res, max_output_bytes=max_out, offload_dir=offload_dir)


# 插件异步工具入口：按 execution_id 增量读取沙箱运行中任务的新增输出与最终退出状态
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
async def read_task_output(
    execution_id: str | int,
    wait_seconds: str | int | float | None = None,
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
        res = await sandbox_manager.read_output(
            exec_id,
            wait_seconds=parsed_wait if parsed_wait is not None else DEFAULT_SANDBOX_READ_WAIT_S,
        )
    except KeyError as error:
        return ToolExecutionResult(content=f"错误：{error.args[0]}", is_error=True)
    return _format_sandbox_result(res, max_output_bytes=max_out, offload_dir=offload_dir)


# 插件异步工具入口：按 execution_id 沿 POSIX 进程组终止沙箱任务及全部派生子孙进程
@tool(
    name="stop_task",
    description="按 execution_id 终止沙箱中运行中的命令及其整个进程组（父进程与子孙进程一并回收）并释放句柄。",
    parameters={"execution_id": "要终止的整数任务句柄 execution_id"},
    label="终止任务",
    risk="exec",
    prepare_arguments=_prepare_task_id_args,
)
async def stop_task(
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
        res = await sandbox_manager.stop_execution(exec_id)
    except KeyError as error:
        return ToolExecutionResult(content=f"错误：{error.args[0]}", is_error=True)
    return _format_sandbox_result(res, max_output_bytes=max_out, offload_dir=offload_dir)
