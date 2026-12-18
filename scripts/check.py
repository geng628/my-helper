"""确定性一键体检脚本（仅用 Python 标准库）：收敛单遍 pytest-cov 覆盖率、离线检索、依赖卫生白名单、4 树中文注释、4 树类型忽略、配置/Workflow 卫生、开源隐私防泄漏、隐形怪字符、测试卫生防假测试棘轮、Markdown 断链、核心文档体积上限与 git diff 守卫。"""
from __future__ import annotations

import argparse
import ast
import importlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote

REPO_ROOT = Path(__file__).resolve().parent.parent
COMMENT_TREES: tuple[str, ...] = ("personal_assistant", "plugins", "scripts", "evals")
TYPE_IGNORE_TREES: tuple[str, ...] = ("personal_assistant", "plugins", "scripts", "evals")
COVERAGE_FAIL_UNDER: int = 85
DOC_SIZE_BUDGETS: tuple[tuple[str, int], ...] = (
    ("AGENTS.md", 5120),
    ("docs/dev-log.md", 6144),
    ("docs/architecture.md", 12288),
)
# ADR 0003 批准的精简纯 Python 运行期异步依赖白名单（新增运行期依赖须先过 ADR 评审并同步更新此白名单）
ALLOWED_RUNTIME_DEPS: frozenset[str] = frozenset({"aiosqlite", "httpx", "starlette", "uvicorn"})
# 明确禁止引入的重型 Agent 框架、外部中间件集群客户端与重型 Web/深度学习栈
BANNED_HEAVY_DEPS: frozenset[str] = frozenset(
    {
        "aiokafka",
        "aioredis",
        "asyncpg",
        "autogen",
        "celery",
        "chromadb",
        "crewai",
        "django",
        "dramatiq",
        "dspy",
        "dspy-ai",
        "faiss-cpu",
        "faiss-gpu",
        "fastapi",
        "flask",
        "kafka-python",
        "kombu",
        "langchain",
        "langchain-anthropic",
        "langchain-community",
        "langchain-core",
        "langchain-openai",
        "langgraph",
        "llama-index",
        "llama-index-core",
        "motor",
        "pika",
        "pinecone",
        "pinecone-client",
        "psycopg",
        "psycopg2",
        "psycopg2-binary",
        "pyautogen",
        "pymilvus",
        "pymongo",
        "qdrant-client",
        "redis",
        "semantic-kernel",
        "sentence-transformers",
        "sqlalchemy",
        "tensorflow",
        "torch",
        "transformers",
        "weaviate-client",
    }
)
_BANNED_HEAVY_PREFIXES: tuple[str, ...] = ("langchain-", "langgraph-", "llama-index-", "psycopg-")
_PKG_NAME_NORM_RE = re.compile(r"[-_.]+")
_PEP508_HEAD_RE = re.compile(r"^\s*([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*(?:\[([^\]]*)\])?")
_DIRECT_SPEC_RE = re.compile(
    r"@|(?:https?|file|ssh|ftp)://|\b(?:git|hg|svn|bzr)\+|^\s*(?:\./|\.\./|/|~/)"
)
_LOCK_FORBIDDEN_SOURCE_KEYS: frozenset[str] = frozenset({"git", "url", "path", "directory"})
_ALLOWED_PYPI_REGISTRIES: frozenset[str] = frozenset(
    {"https://pypi.org/simple", "https://pypi.org/simple/"}
)
_ALLOWED_PYPI_FILE_PREFIX: str = "https://files.pythonhosted.org/"
_UV_FORBIDDEN_KEYS: frozenset[str] = frozenset(
    {
        "sources",
        "default-groups",
        "override-dependencies",
        "constraint-dependencies",
        "index",
        "index-url",
        "extra-index-url",
        "find-links",
        "workspace",
    }
)
_UV_PIP_FORBIDDEN_KEYS: frozenset[str] = frozenset({"index-url", "extra-index-url", "find-links"})
_CHINESE_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_TYPE_IGNORE_LABEL = "type" + ": " + "ignore"
_TYPE_IGNORE_RE = re.compile(r"#\s*type:\s*" + r"ignore\b")
_INLINE_CODE_RE = re.compile(r"(`+)(?:(?!\1).)*\1")
_MD_INLINE_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
_MD_REF_LINK_RE = re.compile(r"^\s*\[[^\]]+\]:\s*(<[^>]+>|\S+)")
_YAML_BLOCK_HEADER_RE = re.compile(r"(?:^|[:\-]\s+)[|>][+-]?[1-9]?\s*$")
_YAML_BLOCK_INDICATOR_RE = re.compile(r"^[|>][+-]?[1-9]?$")
_YAML_LIST_MAPPING_PREFIX_RE = re.compile(r"^((?:\s*-\s+)+)(?=[^:\s#][^:]*:)")
_WORKFLOW_RUN_RE = re.compile(r"^(\s*(?:-\s+)?)run:\s*(.*)$")
_WORKFLOW_SHELL_RE = re.compile(r"^(\s*)(?:-\s+)?shell:\s*([^\s#]+)")
_WORKFLOW_STEP_RE = re.compile(r"^(\s*)-\s+")
_GHA_EXPR_RE = re.compile(r"\$\{\{.*?\}\}")
_BASH_ERR_LINE_RE = re.compile(r"line\s+(\d+):")
_SKIPPED_URL_PREFIXES: tuple[str, ...] = ("http://", "https://", "mailto:", "tel:", "data:", "#")
_POSIX_SHELLS: frozenset[str] = frozenset({"", "bash", "sh"})
_WALK_IGNORED_DIRS: frozenset[str] = frozenset({".git", "__pycache__", ".pytest_cache", ".venv", ".mypy_cache", ".ruff_cache"})
_BINARY_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".ico",
        ".pdf",
        ".zip",
        ".gz",
        ".tar",
        ".bz2",
        ".xz",
        ".sqlite",
        ".db",
        ".pyc",
        ".pyo",
        ".whl",
        ".so",
        ".dylib",
        ".dll",
        ".woff",
        ".woff2",
        ".ttf",
        ".otf",
        ".mp3",
        ".mp4",
        ".wav",
    }
)
_SAFE_ENV_FILENAMES: frozenset[str] = frozenset({".env.example", ".env.sample", ".env.template"})
_FORBIDDEN_TRACKED_FILES: frozenset[str] = frozenset({"config/models.dsl", "config/models.json"})
SAFE_HOME_USERNAMES: frozenset[str] = frozenset(
    {
        "user",
        "username",
        "your-user",
        "your_user",
        "example",
        "alice",
        "bob",
        "test",
        "runner",
        "runneradmin",
        "ci",
        "ubuntu",
        "app",
        "myhelper",
        "akashic",
    }
)
INVISIBLE_CHAR_ALLOWLIST: frozenset[str] = frozenset()
_PROD_SOURCE_TREES: tuple[str, ...] = ("personal_assistant", "plugins", "scripts")
_TEST_TMP_PARAM_NAMES: frozenset[str] = frozenset({"tmp_path", "tmpdir", "tmp_dir", "temp_dir"})
_ALLOWED_NON_TEST_FILENAMES: frozenset[str] = frozenset({"__init__.py", "conftest.py"})
# 生产源码文本读取豁免棘轮（文件 -> 允许的最大读取点数）：仅收纳既有架构元守卫，禁止新增且只减不增
SOURCE_SCRAPING_TEST_RATCHET: dict[str, int] = {
    "tests/test_architecture.py": 7,
}
_URL_STRIP_RE = re.compile(r"""https?://[^\s)\]>'"`]+""")
_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("私钥 PEM 头", re.compile("-----BEGIN " + r"[A-Z0-9 ]*PRIVATE KEY-----")),
    ("Anthropic API Key", re.compile(r"(?<![A-Za-z0-9_-])" + "sk-ant-" + r"(?:api\d*-|admin-)[A-Za-z0-9_-]{20,}(?![A-Za-z0-9_-])")),
    ("OpenAI Project/Service Key", re.compile(r"(?<![A-Za-z0-9_-])" + "sk-" + r"(?:proj-|svcacct-)[A-Za-z0-9_-]{32,}(?![A-Za-z0-9_-])")),
    ("GitHub Classic Token", re.compile(r"(?<![A-Za-z0-9_])" + "gh" + r"[pousr]_[A-Za-z0-9]{20,}(?![A-Za-z0-9])")),
    ("GitHub Fine-Grained PAT", re.compile(r"(?<![A-Za-z0-9_])" + "github_" + r"pat_[A-Za-z0-9_]{22,}(?![A-Za-z0-9_])")),
    ("AWS Access Key ID", re.compile(r"(?<![A-Za-z0-9])" + "AK" + r"IA[0-9A-Z]{16}(?![A-Za-z0-9])")),
    ("Google API Key", re.compile(r"(?<![A-Za-z0-9_-])" + "AI" + r"za[0-9A-Za-z_-]{35}(?![A-Za-z0-9_-])")),
    ("Telegram Bot Token", re.compile(r"(?<![0-9])\d{8,10}:" + "AA" + r"[A-Za-z0-9_-]{33}(?![A-Za-z0-9_-])")),
    ("Slack Token", re.compile(r"(?<![A-Za-z0-9-])" + "xox" + r"[baprs]-[A-Za-z0-9-]{10,}(?![A-Za-z0-9-])")),
)
_HOST_HOME_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("macOS 个人目录", re.compile(r"(?<![A-Za-z0-9_.-])/" + "Users" + r"/([A-Za-z0-9._-]+)(?![A-Za-z0-9._-])")),
    ("Linux 个人目录", re.compile(r"(?<![A-Za-z0-9_.-])/" + "home" + r"/([A-Za-z0-9._-]+)(?![A-Za-z0-9._-])")),
    (
        "Windows 个人目录",
        re.compile(
            r"(?<![A-Za-z0-9_.-])[A-Za-z]:(?:\\{1,2}|/)(?i:" + "Users" + r")(?:\\{1,2}|/)([A-Za-z0-9._-]+)(?![A-Za-z0-9._-])"
        ),
    ),
)
_INVISIBLE_CHAR_RE = re.compile(
    r"[\x00-\x08\x0b-\x1f\x7f\u061c\u200b-\u200f\u202a-\u202e\u2060\u2066-\u2069\ufeff]"
)
_INVISIBLE_CHAR_LABELS: dict[int, str] = {
    0x0000: "NUL 空字节",
    0x000D: "CR 孤立回车符",
    0x061C: "ALM 双向标记",
    0x200B: "ZWSP 零宽空格",
    0x200C: "ZWNJ 零宽不连字",
    0x200D: "ZWJ 零宽连字",
    0x200E: "LRM 左向标记",
    0x200F: "RLM 右向标记",
    0x202A: "LRE 双向嵌入",
    0x202B: "RLE 双向嵌入",
    0x202C: "PDF 双向弹出",
    0x202D: "LRO 双向覆写",
    0x202E: "RLO 双向覆写",
    0x2060: "WJ 零宽词连接符",
    0x2066: "LRI 双向隔离",
    0x2067: "RLI 双向隔离",
    0x2068: "FSI 双向隔离",
    0x2069: "PDI 双向隔离弹出",
    0xFEFF: "BOM/ZWNBSP",
}


# 单条体检失败项：记录精确位置、失败原因与可执行的中文修复建议
@dataclass(frozen=True)
class CheckIssue:
    location: str
    detail: str
    fix_hint: str


# 单项体检结果汇总：包含名称、通过状态、摘要、问题列表与耗时
@dataclass(frozen=True)
class CheckResult:
    name: str
    ok: bool
    summary: str
    issues: tuple[CheckIssue, ...] = ()
    skipped: bool = False
    duration_sec: float = 0.0


# 收集指定目录树下的全部受管 Python 文件（排除 __pycache__ 与 evals/public）
def _iter_python_files(repo_root: Path, roots: tuple[str, ...]) -> list[Path]:
    files: list[Path] = []
    for root_name in roots:
        root_dir = repo_root / root_name
        if not root_dir.is_dir():
            continue
        for py_file in sorted(root_dir.rglob("*.py")):
            rel_parts = py_file.relative_to(repo_root).parts
            if "__pycache__" in rel_parts:
                continue
            if root_name == "evals" and "public" in rel_parts:
                continue
            files.append(py_file)
    return files


# 收集仓库内需要做相对链接审计的 Markdown 文档（README.md、AGENTS.md 与 docs/**/*.md）
def _iter_markdown_files(repo_root: Path) -> list[Path]:
    files: list[Path] = []
    for top_name in ("README.md", "AGENTS.md"):
        candidate = repo_root / top_name
        if candidate.is_file():
            files.append(candidate)
    docs_dir = repo_root / "docs"
    if docs_dir.is_dir():
        files.extend(sorted(docs_dir.rglob("*.md")))
    return files


# 守卫 1：校验 4 棵生产目录树中所有类/函数/异步函数（含嵌套与装饰器上方）均紧贴中文 # 注释
def check_chinese_comments(repo_root: Path, roots: tuple[str, ...] = COMMENT_TREES) -> CheckResult:
    started = time.monotonic()
    py_files = _iter_python_files(repo_root, roots)
    issues: list[CheckIssue] = []

    for py_file in py_files:
        rel = py_file.relative_to(repo_root).as_posix()
        try:
            text = py_file.read_text(encoding="utf-8")
            lines = text.splitlines()
            tree = ast.parse(text, filename=rel)
        except (OSError, SyntaxError) as exc:
            lineno = getattr(exc, "lineno", None) or 1
            issues.append(
                CheckIssue(
                    location=f"{rel}:{lineno}",
                    detail=f"Python 语法解析失败：{exc}",
                    fix_hint=f"请先修复 {rel} 第 {lineno} 行的 Python 语法错误后重新运行体检。",
                )
            )
            continue

        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            target_lineno = node.decorator_list[0].lineno if node.decorator_list else node.lineno
            idx = target_lineno - 2
            if idx < 0 or not lines[idx].strip().startswith("#"):
                extra = "（需写在最上方装饰器之上）" if node.decorator_list else ""
                issues.append(
                    CheckIssue(
                        location=f"{rel}:{target_lineno}",
                        detail=f"定义 `{node.name}` 紧上方缺少 # 注释{extra}",
                        fix_hint=f"请在 {rel} 第 {target_lineno} 行正上方紧贴添加一句含中文字符的简洁 `#` 注释{extra}。",
                    )
                )
                continue

            # 向上扫描紧邻的连续 # 注释块，允许双行注释中任意一行含中文字符
            block_lines: list[str] = []
            cur = idx
            while cur >= 0 and lines[cur].strip().startswith("#"):
                block_lines.append(lines[cur].strip())
                cur -= 1
            if not any(_CHINESE_CHAR_RE.search(comment) for comment in block_lines):
                issues.append(
                    CheckIssue(
                        location=f"{rel}:{target_lineno}",
                        detail=f"定义 `{node.name}` 上方的 # 注释不含中文字符：{lines[idx].strip()!r}",
                        fix_hint=f"请将 {rel} 第 {target_lineno - 1} 行的注释改写为含中文字符的简洁说明。",
                    )
                )

    issues.sort(key=lambda item: item.location)
    duration = time.monotonic() - started
    if issues:
        return CheckResult(
            name="4 树 AST 中文注释守卫",
            ok=False,
            summary=f"扫描 {len(py_files)} 个文件，发现 {len(issues)} 处缺失或非中文注释",
            issues=tuple(issues),
            duration_sec=duration,
        )
    return CheckResult(
        name="4 树 AST 中文注释守卫",
        ok=True,
        summary=f"扫描 {len(py_files)} 个文件，0 处缺失",
        duration_sec=duration,
    )


# 守卫 2：校验 4 棵非测试受管目录树中不存在任何静态类型忽略注释
def check_type_ignore(repo_root: Path, roots: tuple[str, ...] = TYPE_IGNORE_TREES) -> CheckResult:
    started = time.monotonic()
    py_files = _iter_python_files(repo_root, roots)
    issues: list[CheckIssue] = []

    for py_file in py_files:
        rel = py_file.relative_to(repo_root).as_posix()
        for lineno, line in enumerate(py_file.read_text(encoding="utf-8").splitlines(), start=1):
            if _TYPE_IGNORE_RE.search(line):
                issues.append(
                    CheckIssue(
                        location=f"{rel}:{lineno}",
                        detail=f"发现禁止出现的 `# {_TYPE_IGNORE_LABEL}`：{line.strip()!r}",
                        fix_hint=f"请移除 {rel} 第 {lineno} 行的 `# {_TYPE_IGNORE_LABEL}` 并补全准确的类型注解或重构类型收窄逻辑。",
                    )
                )

    duration = time.monotonic() - started
    if issues:
        return CheckResult(
            name=f"4 树 # {_TYPE_IGNORE_LABEL} 守卫",
            ok=False,
            summary=f"扫描 {len(py_files)} 个文件，发现 {len(issues)} 处违规",
            issues=tuple(issues),
            duration_sec=duration,
        )
    return CheckResult(
        name=f"4 树 # {_TYPE_IGNORE_LABEL} 守卫",
        ok=True,
        summary=f"扫描 {len(py_files)} 个文件，0 处违规",
        duration_sec=duration,
    )


# 单遍扫描非块标量 YAML 行：剥离注释、仅在标量起点校验引号闭合，并收集流式括号令牌供跨行配对检查
def _scan_yaml_line(line: str, *, initial_flow_depth: int = 0) -> tuple[str, list[str], str | None]:
    in_single = False
    in_double = False
    escaped = False
    expect_scalar = True
    flow_depth = initial_flow_depth
    just_closed_flow = False
    code_out: list[str] = []
    flow_tokens: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if in_single:
            if ch == "'":
                if i + 1 < n and line[i + 1] == "'":
                    code_out.append("''")
                    i += 2
                    continue
                in_single = False
            code_out.append(ch)
            i += 1
            continue
        if in_double:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
            code_out.append(ch)
            i += 1
            continue

        if ch == "#" and (i == 0 or line[i - 1].isspace()):
            break

        # 跳过 GitHub Actions 表达式 ${{ ... }}，避免将其中的双花括号误判为 YAML 流式映射
        if ch == "$" and line.startswith("${{", i):
            end_expr = line.find("}}", i + 3)
            if end_expr != -1:
                code_out.append(line[i : end_expr + 2])
                expect_scalar = False
                just_closed_flow = False
                i = end_expr + 2
                continue

        if ch in (" ", "\t"):
            code_out.append(ch)
            i += 1
            continue

        if ch == "'" and expect_scalar:
            in_single = True
            expect_scalar = False
            just_closed_flow = False
            code_out.append(ch)
            i += 1
            continue

        if ch == '"' and expect_scalar:
            in_double = True
            expect_scalar = False
            just_closed_flow = False
            code_out.append(ch)
            i += 1
            continue

        code_out.append(ch)
        if ch in ("[", "{") and (expect_scalar or flow_depth > 0):
            flow_depth += 1
            expect_scalar = True
            just_closed_flow = False
            flow_tokens.append(ch)
        elif ch in ("]", "}") and (flow_depth > 0 or expect_scalar or just_closed_flow):
            flow_depth = max(0, flow_depth - 1)
            expect_scalar = False
            just_closed_flow = True
            flow_tokens.append(ch)
        elif ch == ",":
            expect_scalar = flow_depth > 0
            just_closed_flow = False
        elif ch == ":":
            next_is_sep = (
                (i + 1 == n)
                or line[i + 1].isspace()
                or (flow_depth > 0 and line[i + 1] in ("'", '"', "[", "{", ",", "]", "}"))
            )
            expect_scalar = next_is_sep
            just_closed_flow = False
        elif ch == "-" and expect_scalar and ((i + 1 == n) or line[i + 1].isspace()):
            expect_scalar = True
            just_closed_flow = False
        else:
            expect_scalar = False
            just_closed_flow = False
        i += 1

    if in_single:
        return "".join(code_out), flow_tokens, "存在未闭合的单引号"
    if in_double:
        return "".join(code_out), flow_tokens, "存在未闭合的双引号"
    return "".join(code_out), flow_tokens, None


# 计算块标量头行的有效父级缩进列：列表项映射（如 `  - run: |`）取 `- ` 后键起始列，否则取行首缩进
def _yaml_block_parent_indent(code_part: str) -> int:
    list_map = _YAML_LIST_MAPPING_PREFIX_RE.match(code_part)
    if list_map:
        return len(list_map.group(1))
    return len(code_part) - len(code_part.lstrip(" "))


# 校验单个 YAML 文件文本：先拦截冲突标记，优先使用已安装的 PyYAML，否则执行纯标准库结构校验（零第三方依赖）
def validate_yaml_text(text: str, rel_path: str) -> list[CheckIssue]:
    issues: list[CheckIssue] = []

    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        if raw_line.startswith(("<<<<<<< ", ">>>>>>> ")):
            issues.append(
                CheckIssue(
                    location=f"{rel_path}:{lineno}",
                    detail="发现未解决的 Git 冲突标记",
                    fix_hint=f"请先解决 {rel_path} 第 {lineno} 行的合并冲突标记。",
                )
            )
    if issues:
        return issues

    yaml_mod = None
    try:
        yaml_mod = importlib.import_module("yaml")
    except ImportError:
        yaml_mod = None

    if yaml_mod is not None:
        try:
            yaml_mod.safe_load(text)
        except Exception as exc:
            mark = getattr(exc, "problem_mark", None)
            lineno = (mark.line + 1) if mark is not None else 1
            issues.append(
                CheckIssue(
                    location=f"{rel_path}:{lineno}",
                    detail=f"YAML 解析失败：{exc}",
                    fix_hint=f"请检查并修复 {rel_path} 第 {lineno} 行附近的 YAML 语法。",
                )
            )
        return issues

    in_block_scalar = False
    block_parent_indent = -1
    brackets: list[tuple[str, int]] = []
    matching = {"]": "[", "}": "{"}

    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue

        leading = raw_line[: len(raw_line) - len(raw_line.lstrip(" \t"))]
        indent = len(leading)
        if in_block_scalar:
            if indent > block_parent_indent:
                continue
            in_block_scalar = False
            block_parent_indent = -1

        if "\t" in leading:
            issues.append(
                CheckIssue(
                    location=f"{rel_path}:{lineno}",
                    detail="YAML 缩进禁止包含 Tab 制表符",
                    fix_hint=f"请将 {rel_path} 第 {lineno} 行行首的 Tab 替换为空格缩进。",
                )
            )
            continue

        if stripped.startswith("#") or stripped in ("---", "..."):
            continue

        code_part, flow_tokens, quote_err = _scan_yaml_line(raw_line, initial_flow_depth=len(brackets))
        if quote_err is not None:
            issues.append(
                CheckIssue(
                    location=f"{rel_path}:{lineno}",
                    detail=f"YAML 引号语法错误：{quote_err}",
                    fix_hint=f"请补全或转义 {rel_path} 第 {lineno} 行中未闭合的引号。",
                )
            )
            continue

        if _YAML_BLOCK_HEADER_RE.search(code_part):
            in_block_scalar = True
            block_parent_indent = _yaml_block_parent_indent(code_part)
            continue

        for ch in flow_tokens:
            if ch in ("[", "{"):
                brackets.append((ch, lineno))
            elif ch in ("]", "}"):
                if not brackets or brackets[-1][0] != matching[ch]:
                    issues.append(
                        CheckIssue(
                            location=f"{rel_path}:{lineno}",
                            detail=f"YAML 内联括号 `{ch}` 缺少匹配的左括号",
                            fix_hint=f"请检查 {rel_path} 第 {lineno} 行的花括号或方括号配对。",
                        )
                    )
                else:
                    brackets.pop()

    for opener, open_line in brackets:
        issues.append(
            CheckIssue(
                location=f"{rel_path}:{open_line}",
                detail=f"YAML 内联括号 `{opener}` 未闭合",
                fix_hint=f"请补全 {rel_path} 第 {open_line} 行开始的 `{opener}` 配对右括号。",
            )
        )
    return issues


# 从 GitHub Actions Workflow 文本中提取所有默认/POSIX shell 的 run 脚本片段及起始行号
def extract_workflow_bash_blocks(text: str) -> list[tuple[int, str]]:
    lines = text.splitlines()
    blocks: list[tuple[int, str]] = []
    pending_runs: list[tuple[int, str]] = []
    step_indent: int | None = None
    step_shell = ""
    skip_block_parent_indent: int | None = None

    # 结算当前 step 中收集到的 run 脚本（仅保留 POSIX bash/sh 步骤）
    def flush_step() -> None:
        nonlocal pending_runs, step_shell
        if step_shell.lower() in _POSIX_SHELLS:
            blocks.extend(pending_runs)
        pending_runs = []
        step_shell = ""

    idx = 0
    while idx < len(lines):
        raw_line = lines[idx]
        lineno = idx + 1
        stripped = raw_line.strip()
        if not stripped:
            idx += 1
            continue

        indent = len(raw_line) - len(raw_line.lstrip(" "))
        if skip_block_parent_indent is not None:
            if indent > skip_block_parent_indent:
                idx += 1
                continue
            skip_block_parent_indent = None

        if stripped.startswith("#"):
            idx += 1
            continue

        code_part, _, _ = _scan_yaml_line(raw_line)
        step_match = _WORKFLOW_STEP_RE.match(raw_line)
        if step_match and (step_indent is None or indent <= step_indent):
            flush_step()
            step_indent = len(step_match.group(1))
        elif step_indent is not None and indent <= step_indent:
            flush_step()
            step_indent = None

        shell_match = _WORKFLOW_SHELL_RE.match(code_part)
        if shell_match:
            step_shell = shell_match.group(2).strip().strip("\"'")

        run_match = _WORKFLOW_RUN_RE.match(code_part)
        if run_match:
            run_key_col = len(run_match.group(1))
            rhs = run_match.group(2).strip()
            if _YAML_BLOCK_INDICATOR_RE.fullmatch(rhs):
                idx += 1
                start_lineno = idx + 1
                raw_block: list[str] = []
                while idx < len(lines):
                    cand = lines[idx]
                    if not cand.strip():
                        raw_block.append("")
                        idx += 1
                        continue
                    cand_indent = len(cand) - len(cand.lstrip(" "))
                    if cand_indent <= run_key_col:
                        break
                    raw_block.append(cand)
                    idx += 1
                non_empty_indents = [len(item) - len(item.lstrip(" ")) for item in raw_block if item.strip()]
                base_indent = min(non_empty_indents) if non_empty_indents else 0
                dedented = "\n".join(item[base_indent:] if len(item) >= base_indent else "" for item in raw_block)
                pending_runs.append((start_lineno, dedented))
                continue
            if rhs:
                cleaned_rhs = rhs
                if len(cleaned_rhs) >= 2 and cleaned_rhs[0] == cleaned_rhs[-1] and cleaned_rhs[0] in ("'", '"'):
                    cleaned_rhs = cleaned_rhs[1:-1]
                pending_runs.append((lineno, cleaned_rhs))
        elif _YAML_BLOCK_HEADER_RE.search(code_part):
            skip_block_parent_indent = _yaml_block_parent_indent(code_part)

        idx += 1

    flush_step()
    return blocks


# 守卫 3：校验 TOML/JSON/YAML 配置文件、CI 内嵌 bash -n 与孤立/叠加 Docker Compose 配置解析
def check_config_and_workflows(repo_root: Path, *, check_docker_compose: bool = True) -> CheckResult:
    started = time.monotonic()
    issues: list[CheckIssue] = []
    checked_parts: list[str] = []

    # 1) pyproject.toml 语法校验
    pyproject = repo_root / "pyproject.toml"
    if pyproject.is_file():
        try:
            tomllib.loads(pyproject.read_text(encoding="utf-8"))
            checked_parts.append("TOML")
        except (OSError, tomllib.TOMLDecodeError) as exc:
            issues.append(
                CheckIssue(
                    location="pyproject.toml",
                    detail=f"TOML 解析失败：{exc}",
                    fix_hint="请修复 pyproject.toml 中的 TOML 语法错误。",
                )
            )

    # 2) config/*.json 语法校验（跳过 gitignore 的本地运行态 models.json）
    config_dir = repo_root / "config"
    if config_dir.is_dir():
        json_files = sorted(jf for jf in config_dir.glob("*.json") if jf.name != "models.json")
        for jf in json_files:
            rel = jf.relative_to(repo_root).as_posix()
            try:
                json.loads(jf.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                lineno = getattr(exc, "lineno", 1)
                issues.append(
                    CheckIssue(
                        location=f"{rel}:{lineno}",
                        detail=f"JSON 解析失败：{exc}",
                        fix_hint=f"请检查并修复 {rel} 第 {lineno} 行的 JSON 语法。",
                    )
                )
        if json_files:
            checked_parts.append(f"{len(json_files)} JSON")

    # 3) YAML 文件校验与 Workflow 内嵌 bash -n 校验
    yaml_files: list[Path] = []
    for compose_name in ("compose.yaml", "compose.dev.yaml"):
        cand = repo_root / compose_name
        if cand.is_file():
            yaml_files.append(cand)
    wf_dir = repo_root / ".github" / "workflows"
    workflow_files: list[Path] = []
    if wf_dir.is_dir():
        workflow_files = sorted(list(wf_dir.glob("*.yml")) + list(wf_dir.glob("*.yaml")))
        yaml_files.extend(workflow_files)

    for yf in yaml_files:
        rel = yf.relative_to(repo_root).as_posix()
        try:
            content = yf.read_text(encoding="utf-8")
        except OSError as exc:
            issues.append(
                CheckIssue(
                    location=rel,
                    detail=f"无法读取文件：{exc}",
                    fix_hint=f"请确认 {rel} 文件编码为 UTF-8 且可读。",
                )
            )
            continue
        issues.extend(validate_yaml_text(content, rel))
    if yaml_files:
        checked_parts.append(f"{len(yaml_files)} YAML")

    bash_bin = shutil.which("bash")
    bash_block_count = 0
    if bash_bin and workflow_files:
        for wf in workflow_files:
            rel = wf.relative_to(repo_root).as_posix()
            content = wf.read_text(encoding="utf-8")
            for start_line, script in extract_workflow_bash_blocks(content):
                bash_block_count += 1
                sanitized = _GHA_EXPR_RE.sub("__GHA_EXPR__", script)
                proc = subprocess.run(
                    [bash_bin, "-n"],
                    input=sanitized,
                    text=True,
                    capture_output=True,
                    check=False,
                    timeout=15,
                )
                if proc.returncode != 0:
                    err_text = (proc.stderr or proc.stdout).strip()
                    m = _BASH_ERR_LINE_RE.search(err_text)
                    exact_line = start_line + int(m.group(1)) - 1 if m else start_line
                    issues.append(
                        CheckIssue(
                            location=f"{rel}:{exact_line}",
                            detail=f"Workflow 内嵌 bash -n 语法校验失败：{err_text}",
                            fix_hint=f"请检查 {rel} 第 {exact_line} 行附近的 shell 脚本语法（引号、fi/done/esac 或 heredoc 闭合）。",
                        )
                    )
        checked_parts.append(f"{bash_block_count} bash")

    # 4) Docker Compose 独立孤立目录配置校验 + dev 叠加配置校验（仅当本机具备 docker compose 时执行）
    compose_file = repo_root / "compose.yaml"
    compose_dev = repo_root / "compose.dev.yaml"
    docker_bin = shutil.which("docker")
    if check_docker_compose and compose_file.is_file() and docker_bin:
        ver_proc = subprocess.run(
            [docker_bin, "compose", "version"],
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
        if ver_proc.returncode == 0:
            with tempfile.TemporaryDirectory(prefix="my-helper-compose-") as tmp_dir:
                shutil.copy2(compose_file, Path(tmp_dir) / "compose.yaml")
                standalone = subprocess.run(
                    [docker_bin, "compose", "-f", "compose.yaml", "config"],
                    cwd=tmp_dir,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=30,
                )
                if standalone.returncode != 0:
                    detail = (standalone.stderr or standalone.stdout).strip()
                    issues.append(
                        CheckIssue(
                            location="compose.yaml",
                            detail=f"孤立空目录 docker compose config 校验失败：{detail}",
                            fix_hint="请确保 compose.yaml 在无 Dockerfile 与无 .env 的空目录中可独立解析。",
                        )
                    )
            if compose_dev.is_file():
                dev_proc = subprocess.run(
                    [docker_bin, "compose", "-f", "compose.yaml", "-f", "compose.dev.yaml", "config"],
                    cwd=repo_root,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=30,
                )
                if dev_proc.returncode != 0:
                    detail = (dev_proc.stderr or dev_proc.stdout).strip()
                    issues.append(
                        CheckIssue(
                            location="compose.dev.yaml",
                            detail=f"compose.yaml + compose.dev.yaml 叠加解析失败：{detail}",
                            fix_hint="请修复 compose.dev.yaml 与 compose.yaml 的服务/字段叠加定义。",
                        )
                    )
            checked_parts.append("docker-compose")
        else:
            checked_parts.append("docker-compose(skipped)")

    duration = time.monotonic() - started
    label = "、".join(checked_parts) if checked_parts else "无配置文件"
    if issues:
        return CheckResult(
            name="配置与 Workflow 卫生守卫",
            ok=False,
            summary=f"已检查 {label}，发现 {len(issues)} 处问题",
            issues=tuple(issues),
            duration_sec=duration,
        )
    return CheckResult(
        name="配置与 Workflow 卫生守卫",
        ok=True,
        summary=f"已检查 {label}，全部合法",
        duration_sec=duration,
    )


# 清理 Markdown 链接目标中的尖括号、标题后缀、锚点与查询串，返回归一化相对路径（外链/锚点返回 None）
def _normalize_md_link_target(raw_target: str) -> str | None:
    target = raw_target.strip()
    if not target:
        return None
    if target.startswith("<") and ">" in target:
        target = target[1 : target.index(">")].strip()
    else:
        # 去除 Markdown 可选标题，如 `docs/a.md "说明"`
        target = target.split()[0].strip()
    if not target or target.startswith(_SKIPPED_URL_PREFIXES):
        return None
    target = target.split("#", 1)[0].split("?", 1)[0].strip()
    if not target:
        return None
    return unquote(target)


# 守卫 4：审计 README.md、AGENTS.md 与 docs/**/*.md 中所有相对链接与图片路径（0 断链）
def check_markdown_links(repo_root: Path) -> CheckResult:
    started = time.monotonic()
    md_files = _iter_markdown_files(repo_root)
    issues: list[CheckIssue] = []
    checked_links = 0

    repo_root_resolved = repo_root.resolve()
    for md_file in md_files:
        rel = md_file.relative_to(repo_root).as_posix()
        fence_marker: str | None = None
        for lineno, line in enumerate(md_file.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = line.lstrip()
            if fence_marker is not None:
                if stripped.startswith(fence_marker):
                    fence_marker = None
                continue
            if stripped.startswith("```"):
                fence_marker = "```"
                continue
            if stripped.startswith("~~~"):
                fence_marker = "~~~"
                continue

            raw_targets: list[str] = []
            ref_match = _MD_REF_LINK_RE.match(line)
            if ref_match:
                raw_targets.append(ref_match.group(1))
            else:
                cleaned_line = _INLINE_CODE_RE.sub("", line)
                raw_targets.extend(match.group(1) for match in _MD_INLINE_LINK_RE.finditer(cleaned_line))

            for raw_target in raw_targets:
                normalized = _normalize_md_link_target(raw_target)
                if normalized is None:
                    continue
                checked_links += 1
                resolved = (md_file.parent / normalized).resolve()
                if not resolved.is_relative_to(repo_root_resolved) or not resolved.exists():
                    issues.append(
                        CheckIssue(
                            location=f"{rel}:{lineno}",
                            detail=f"Markdown 相对链接目标不存在或越界：{normalized}",
                            fix_hint=f"请修正 {rel} 第 {lineno} 行的相对链接路径，或补齐目标文件 `{normalized}`。",
                        )
                    )

    duration = time.monotonic() - started
    if issues:
        return CheckResult(
            name="Markdown 相对链接审计",
            ok=False,
            summary=f"扫描 {len(md_files)} 篇文档（{checked_links} 条相对链接），发现 {len(issues)} 处断链",
            issues=tuple(issues),
            duration_sec=duration,
        )
    return CheckResult(
        name="Markdown 相对链接审计",
        ok=True,
        summary=f"扫描 {len(md_files)} 篇文档（{checked_links} 条相对链接），0 处断链",
        duration_sec=duration,
    )


# 守卫 5：按 UTF-8 字节校验核心协作文档体积上限，防止跨会话必读入口无限膨胀
def check_doc_size_budgets(
    repo_root: Path,
    budgets: tuple[tuple[str, int], ...] = DOC_SIZE_BUDGETS,
) -> CheckResult:
    started = time.monotonic()
    issues: list[CheckIssue] = []
    measured: list[str] = []

    for rel_path, max_bytes in budgets:
        target = repo_root / rel_path
        if not target.is_file():
            issues.append(
                CheckIssue(
                    location=rel_path,
                    detail=f"核心协作文档缺失或非普通文件（体积上限 <= {max_bytes} 字节）",
                    fix_hint=f"请补齐或恢复 {rel_path}，并保持体积不超过 {max_bytes} 字节。",
                )
            )
            continue
        try:
            # 按磁盘原始字节计数而非 Unicode 字符数，避免多字节中文绕过体积门禁
            size_bytes = len(target.read_bytes())
        except OSError as exc:
            issues.append(
                CheckIssue(
                    location=rel_path,
                    detail=f"无法读取核心文档体积：{exc}",
                    fix_hint=f"请确认 {rel_path} 可读后重新执行体检。",
                )
            )
            continue
        measured.append(f"{rel_path} {size_bytes}/{max_bytes}B")
        if size_bytes > max_bytes:
            issues.append(
                CheckIssue(
                    location=rel_path,
                    detail=f"文档体积超限：{size_bytes} 字节 > 上限 {max_bytes} 字节（超出 {size_bytes - max_bytes} 字节）",
                    fix_hint=f"请精简 {rel_path} 内容或将历史流水归档至 docs/archive/，保持原地覆盖更新并控制在 {max_bytes} 字节以内。",
                )
            )

    duration = time.monotonic() - started
    detail_label = "，".join(measured) if measured else "无可读文档"
    if issues:
        return CheckResult(
            name="核心文档体积上限守卫",
            ok=False,
            summary=f"发现 {len(issues)} 项文档缺失或超限（{detail_label}）",
            issues=tuple(issues),
            duration_sec=duration,
        )
    return CheckResult(
        name="核心文档体积上限守卫",
        ok=True,
        summary=f"已检查 {len(budgets)} 篇核心文档（{detail_label}），均在上限内",
        duration_sec=duration,
    )


# 枚举待审计文件：Git 仓库优先用 git ls-files -z 仅扫已跟踪文件，非 Git 目录回退递归扫描（便于隔离单测）
def _iter_tracked_files(repo_root: Path) -> list[Path]:
    git_bin = shutil.which("git")
    if git_bin and (repo_root / ".git").exists():
        proc = subprocess.run(
            [git_bin, "ls-files", "-z"],
            cwd=repo_root,
            capture_output=True,
            check=False,
            timeout=15,
        )
        if proc.returncode == 0:
            files: list[Path] = []
            for raw_rel in proc.stdout.split(b"\x00"):
                if not raw_rel:
                    continue
                rel = raw_rel.decode("utf-8", errors="surrogateescape")
                candidate = repo_root / rel
                if candidate.is_file() and not candidate.is_symlink():
                    files.append(candidate)
            return sorted(files)

    files = []
    for candidate in sorted(repo_root.rglob("*")):
        if not candidate.is_file() or candidate.is_symlink():
            continue
        rel_parts = candidate.relative_to(repo_root).parts
        if any(part in _WALK_IGNORED_DIRS for part in rel_parts):
            continue
        files.append(candidate)
    return files


# 对命中的疑似密钥做脱敏展示，避免体检日志回显完整凭据
def _redact_secret_sample(secret: str) -> str:
    if len(secret) <= 12:
        return secret[:4] + "***"
    return f"{secret[:8]}...{secret[-4:]}"


# 守卫 6：开源隐私与密钥防泄漏扫描（拦截已跟踪 .env/data/私密配置、私钥、疑似真实令牌与宿主机个人路径）
def check_oss_privacy(
    repo_root: Path,
    *,
    safe_home_usernames: frozenset[str] = SAFE_HOME_USERNAMES,
) -> CheckResult:
    started = time.monotonic()
    tracked_files = _iter_tracked_files(repo_root)
    issues: list[CheckIssue] = []

    for file_path in tracked_files:
        rel = file_path.relative_to(repo_root).as_posix()
        rel_parts = file_path.relative_to(repo_root).parts
        name_lower = file_path.name.lower()

        # 1) 禁止跟踪的本地敏感路径与文件
        if (name_lower == ".env" or name_lower.startswith(".env.")) and name_lower not in _SAFE_ENV_FILENAMES:
            issues.append(
                CheckIssue(
                    location=rel,
                    detail="检测到已跟踪的 .env 环境变量文件，存在密钥泄漏风险",
                    fix_hint=f"请执行 `git rm --cached {rel}` 将其移出版本控制，仅保留 .env.example 模板。",
                )
            )
            continue
        if rel_parts and rel_parts[0] == "data":
            issues.append(
                CheckIssue(
                    location=rel,
                    detail="检测到已跟踪的 data/ 运行期数据文件，可能包含个人记忆或凭据",
                    fix_hint=f"请执行 `git rm --cached {rel}` 移出版本控制并确认 data/ 已在 .gitignore 中生效。",
                )
            )
            continue
        if len(rel_parts) >= 2 and rel_parts[0] == "evals" and rel_parts[1] == "public":
            issues.append(
                CheckIssue(
                    location=rel,
                    detail="检测到已跟踪的 evals/public/ 外部公开评测集文件",
                    fix_hint=f"请执行 `git rm --cached {rel}` 移出版本控制，公开集由 `python -m evals --mode download` 按需下载。",
                )
            )
            continue
        if rel_parts and rel_parts[0] == "plugins_local":
            issues.append(
                CheckIssue(
                    location=rel,
                    detail="检测到已跟踪的 plugins_local/ 本地私有热插拔插件文件，可能泄漏私有业务配置或域名",
                    fix_hint=f"请执行 `git rm --cached {rel}` 移出版本控制并确认 /plugins_local/ 已在 .gitignore 中生效。",
                )
            )
            continue
        if name_lower == "tools.local.json":
            issues.append(
                CheckIssue(
                    location=rel,
                    detail="检测到已跟踪的 tools.local.json 本地工具叠加配置文件，可能泄漏私有插件或配置",
                    fix_hint=f"请执行 `git rm --cached {rel}` 移出版本控制，本地叠加配置仅允许存放在未跟踪路径。",
                )
            )
            continue
        if rel in _FORBIDDEN_TRACKED_FILES:
            issues.append(
                CheckIssue(
                    location=rel,
                    detail="检测到已跟踪的本地模型密钥配置文件",
                    fix_hint=f"请执行 `git rm --cached {rel}` 移出版本控制，仅保留 config/models.example.dsl 示例。",
                )
            )
            continue

        # 2) 二进制或非 UTF-8 文件跳过文本正则扫描
        if file_path.suffix.lower() in _BINARY_EXTENSIONS:
            continue
        try:
            raw = file_path.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw:
            continue
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue

        for lineno, line in enumerate(text.splitlines(), start=1):
            for secret_kind, pattern in _SECRET_PATTERNS:
                match = pattern.search(line)
                if match:
                    issues.append(
                        CheckIssue(
                            location=f"{rel}:{lineno}",
                            detail=f"检测到疑似真实凭据（{secret_kind}）：{_redact_secret_sample(match.group(0))}",
                            fix_hint=f"请立即移除 {rel} 第 {lineno} 行的凭据并吊销轮换；测试样本请改用短占位符或运行时拼接。",
                        )
                    )

            # 剥离 http(s) URL 后检查宿主机个人目录路径，避免把远程网址路径误报为本机路径
            line_no_urls = _URL_STRIP_RE.sub("", line)
            for host_kind, pattern in _HOST_HOME_PATTERNS:
                for match in pattern.finditer(line_no_urls):
                    username = match.group(1)
                    if username.lower() in safe_home_usernames:
                        continue
                    issues.append(
                        CheckIssue(
                            location=f"{rel}:{lineno}",
                            detail=f"检测到疑似宿主机个人路径（{host_kind}）：{match.group(0)}",
                            fix_hint=f"请将 {rel} 第 {lineno} 行的个人路径替换为相对路径或通用占位名（如 user / alice / bob）。",
                        )
                    )

    duration = time.monotonic() - started
    if issues:
        return CheckResult(
            name="开源隐私与密钥防泄漏守卫",
            ok=False,
            summary=f"扫描 {len(tracked_files)} 个已跟踪文件，发现 {len(issues)} 处隐私或密钥风险",
            issues=tuple(issues),
            duration_sec=duration,
        )
    return CheckResult(
        name="开源隐私与密钥防泄漏守卫",
        ok=True,
        summary=f"扫描 {len(tracked_files)} 个已跟踪文件，0 处敏感文件/凭据/个人路径泄漏",
        duration_sec=duration,
    )


# 守卫 7：隐形怪字符与危险控制字符扫描（拦截 BiDi 双向覆写、零宽字符、BOM 与 NUL/C0 控制字节）
def check_invisible_chars(
    repo_root: Path,
    *,
    allowed_files: frozenset[str] = INVISIBLE_CHAR_ALLOWLIST,
) -> CheckResult:
    started = time.monotonic()
    tracked_files = _iter_tracked_files(repo_root)
    issues: list[CheckIssue] = []
    scanned_text = 0

    for file_path in tracked_files:
        rel = file_path.relative_to(repo_root).as_posix()
        if rel in allowed_files or file_path.suffix.lower() in _BINARY_EXTENSIONS:
            continue
        try:
            raw = file_path.read_bytes()
        except OSError:
            continue

        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            if b"\x00" in raw:
                nul_idx = raw.index(b"\x00")
                lineno = raw[:nul_idx].count(b"\n") + 1
                issues.append(
                    CheckIssue(
                        location=f"{rel}:{lineno}",
                        detail="检测到 NUL 空字节（U+0000）且文件非合法 UTF-8 文本",
                        fix_hint=f"请清理 {rel} 第 {lineno} 行附近的空字节或确认是否误提交二进制文件。",
                    )
                )
            continue

        scanned_text += 1
        # 用 split("\n") 而非 splitlines()，防止 \x0b/\x0c/\x1c-\x1e 被吞掉；仅剥离成对 CRLF 行尾 \r，保留行内/孤立 \r 供拦截
        raw_lines = text.split("\n")
        for lineno, raw_line in enumerate(raw_lines, start=1):
            is_crlf_line = lineno < len(raw_lines) and raw_line.endswith("\r")
            line = raw_line[:-1] if is_crlf_line else raw_line
            for match in _INVISIBLE_CHAR_RE.finditer(line):
                ch = match.group(0)
                code = ord(ch)
                label = _INVISIBLE_CHAR_LABELS.get(code, "ASCII 控制字符")
                col = match.start() + 1
                issues.append(
                    CheckIssue(
                        location=f"{rel}:{lineno}:{col}",
                        detail=f"检测到危险隐形或控制字符 U+{code:04X}（{label}）",
                        fix_hint=(
                            f"请删除 {rel} 第 {lineno} 行第 {col} 列的隐藏字符 U+{code:04X}；"
                            "若为安全净化测试用例，请改用 Python 转义字面量（如 \\u200b / \\u202e / \\x00）。"
                        ),
                    )
                )

    duration = time.monotonic() - started
    if issues:
        return CheckResult(
            name="隐形怪字符与控制符守卫",
            ok=False,
            summary=f"扫描 {scanned_text} 个文本文件，发现 {len(issues)} 处隐形或危险控制字符",
            issues=tuple(issues),
            duration_sec=duration,
        )
    return CheckResult(
        name="隐形怪字符与控制符守卫",
        ok=True,
        summary=f"扫描 {scanned_text} 个文本文件，0 处 BiDi/零宽/NUL/控制字符",
        duration_sec=duration,
    )


# 判断字符串字面量是否指向受保护的生产源码目录（personal_assistant / plugins / scripts）
def _str_targets_prod_source(value: str) -> bool:
    norm = value.replace("\\", "/").lstrip("./")
    if norm in _PROD_SOURCE_TREES:
        return True
    return any(norm.startswith(f"{tree}/") for tree in _PROD_SOURCE_TREES)


_TEMPFILE_FACTORIES: frozenset[str] = frozenset(
    {"TemporaryDirectory", "mkdtemp", "NamedTemporaryFile", "SpooledTemporaryFile"}
)


# 判断 AST 表达式是否源自临时测试目录夹具（避免把 tmp_path 或 TemporaryDirectory 下构造的假源码误判为生产源码读取）
def _expr_references_tmp(node: ast.AST, tmp_vars: set[str]) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and sub.id in tmp_vars:
            return True
        if isinstance(sub, ast.Call):
            fn = sub.func
            if isinstance(fn, ast.Attribute) and fn.attr in _TEMPFILE_FACTORIES:
                return True
            if isinstance(fn, ast.Name) and fn.id in _TEMPFILE_FACTORIES:
                return True
    return False


# 判断 AST 表达式是否指向生产源码树路径或生产模块 __file__
def _expr_targets_prod_source(
    node: ast.AST,
    prod_vars: set[str],
    tmp_vars: set[str],
    prod_returning_helpers: set[str],
) -> bool:
    if _expr_references_tmp(node, tmp_vars):
        return False
    if isinstance(node, ast.Name):
        return node.id in prod_vars
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return _str_targets_prod_source(node.value)
    if isinstance(node, ast.JoinedStr):
        for part in node.values:
            if isinstance(part, ast.Constant) and isinstance(part.value, str):
                if any(f"{tree}/" in part.value.replace("\\", "/") for tree in _PROD_SOURCE_TREES):
                    return True
        return False
    if isinstance(node, ast.Attribute):
        if node.attr == "__file__":
            return True
        return _expr_targets_prod_source(node.value, prod_vars, tmp_vars, prod_returning_helpers)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        if _expr_targets_prod_source(node.left, prod_vars, tmp_vars, prod_returning_helpers):
            return True
        if isinstance(node.right, ast.Constant) and isinstance(node.right.value, str):
            return _str_targets_prod_source(node.right.value)
        return False
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _expr_targets_prod_source(
            node.left, prod_vars, tmp_vars, prod_returning_helpers
        ) or _expr_targets_prod_source(node.right, prod_vars, tmp_vars, prod_returning_helpers)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return any(_expr_targets_prod_source(elt, prod_vars, tmp_vars, prod_returning_helpers) for elt in node.elts)
    if isinstance(node, ast.Dict):
        return any(
            val is not None and _expr_targets_prod_source(val, prod_vars, tmp_vars, prod_returning_helpers)
            for val in node.values
        )
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
        return any(
            _expr_targets_prod_source(gen.iter, prod_vars, tmp_vars, prod_returning_helpers)
            for gen in node.generators
        )
    if isinstance(node, ast.Call):
        fn = node.func
        if isinstance(fn, ast.Name):
            if fn.id in prod_returning_helpers:
                return True
            if fn.id in ("Path", "str", "sorted", "list", "tuple", "set", "iter"):
                return any(
                    _expr_targets_prod_source(arg, prod_vars, tmp_vars, prod_returning_helpers) for arg in node.args
                )
        if isinstance(fn, ast.Attribute):
            if fn.attr in (
                "joinpath",
                "rglob",
                "glob",
                "iterdir",
                "resolve",
                "with_name",
                "with_suffix",
                "items",
                "values",
            ):
                if _expr_targets_prod_source(fn.value, prod_vars, tmp_vars, prod_returning_helpers):
                    return True
                if fn.attr == "joinpath":
                    return any(
                        isinstance(arg, ast.Constant) and isinstance(arg.value, str) and _str_targets_prod_source(arg.value)
                        for arg in node.args
                    )
            if fn.attr == "join":
                return any(
                    _expr_targets_prod_source(arg, prod_vars, tmp_vars, prod_returning_helpers) for arg in node.args
                )
            if fn.attr == "Path":
                return any(
                    _expr_targets_prod_source(arg, prod_vars, tmp_vars, prod_returning_helpers) for arg in node.args
                )
    return False


# 判断 open(...) 调用是否属于读模式（省略 mode 或 mode 含 'r' 视为读取，显式写/追加模式跳过）
def _is_read_open_mode(args: list[ast.expr], keywords: list[ast.keyword], *, mode_pos: int) -> bool:
    mode_val: str | None = None
    if len(args) > mode_pos and isinstance(args[mode_pos], ast.Constant) and isinstance(args[mode_pos].value, str):
        mode_val = args[mode_pos].value
    for kw in keywords:
        if kw.arg == "mode" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
            mode_val = kw.value.value
    return mode_val is None or "r" in mode_val


# 提取调用节点的首个位置参数或指定关键字参数（防 open(file=...) 等具名参数绕过）
def _first_arg_or_kw(node: ast.Call, *kw_names: str) -> ast.AST | None:
    if node.args:
        return node.args[0]
    for kw in node.keywords:
        if kw.arg in kw_names:
            return kw.value
    return None


# 识别 AST 调用是否属于文件文本/字节读取或 inspect 源码反射，返回 (类型, 目标表达式)
def _classify_source_read_call(node: ast.Call) -> tuple[str | None, ast.AST | None]:
    fn = node.func
    if isinstance(fn, ast.Attribute) and fn.attr in ("getsource", "getsourcelines", "getsourcefile"):
        return "inspect", _first_arg_or_kw(node, "object")
    if isinstance(fn, ast.Name) and fn.id in ("getsource", "getsourcelines", "getsourcefile"):
        return "inspect", _first_arg_or_kw(node, "object")
    if isinstance(fn, ast.Attribute) and fn.attr in ("read_text", "read_bytes"):
        return "path_read", fn.value
    if isinstance(fn, ast.Attribute) and fn.attr == "open":
        if isinstance(fn.value, ast.Name) and fn.value.id in ("io", "codecs", "tokenize"):
            kw_target = "file" if fn.value.id == "io" else "filename"
            target = _first_arg_or_kw(node, kw_target)
            if target is not None and (
                fn.value.id == "tokenize" or _is_read_open_mode(node.args, node.keywords, mode_pos=1)
            ):
                return "path_read", target
            return None, None
        if _is_read_open_mode(node.args, node.keywords, mode_pos=0):
            return "path_read", fn.value
        return None, None
    if isinstance(fn, ast.Attribute) and fn.attr == "getlines":
        target = _first_arg_or_kw(node, "filename")
        if target is not None:
            return "path_read", target
    if isinstance(fn, ast.Name) and fn.id == "open":
        target = _first_arg_or_kw(node, "file")
        if target is not None and _is_read_open_mode(node.args, node.keywords, mode_pos=1):
            return "path_read", target
    return None, None


# 扫描单个测试文件 AST，返回所有针对生产源码树的读取位置 (lineno, 摘要)
def _find_source_scraping_reads(tree: ast.Module) -> list[tuple[int, str]]:
    mod_prod_vars: set[str] = set()
    prod_returning_helpers: set[str] = set()
    reader_helpers: dict[str, tuple[set[int], set[str]]] = {}

    # 第一遍：收集模块级生产路径变量、返回生产路径列表的辅助函数以及读取参数文件的辅助函数
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name) and _expr_targets_prod_source(
                    stmt.value, mod_prod_vars, set(), prod_returning_helpers
                ):
                    mod_prod_vars.add(tgt.id)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            if _expr_targets_prod_source(stmt.value, mod_prod_vars, set(), prod_returning_helpers):
                mod_prod_vars.add(stmt.target.id)

    for stmt in tree.body:
        if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) or stmt.name.startswith("test_"):
            continue
        pos_param_names = [arg.arg for arg in stmt.args.posonlyargs] + [arg.arg for arg in stmt.args.args]
        kw_param_names = [arg.arg for arg in stmt.args.args] + [arg.arg for arg in stmt.args.kwonlyargs]
        all_param_names = set(pos_param_names) | set(kw_param_names)
        local_prod = set(mod_prod_vars)
        for sub in ast.walk(stmt):
            if isinstance(sub, ast.Assign):
                for tgt in sub.targets:
                    if isinstance(tgt, ast.Name) and _expr_targets_prod_source(
                        sub.value, local_prod, set(), prod_returning_helpers
                    ):
                        local_prod.add(tgt.id)
            elif isinstance(sub, ast.For):
                if _expr_targets_prod_source(sub.iter, local_prod, set(), prod_returning_helpers):
                    for name_node in ast.walk(sub.target):
                        if isinstance(name_node, ast.Name):
                            local_prod.add(name_node.id)
            elif isinstance(sub, ast.Return) and sub.value is not None:
                if _expr_targets_prod_source(sub.value, local_prod, set(), prod_returning_helpers):
                    prod_returning_helpers.add(stmt.name)
            elif isinstance(sub, ast.Call):
                kind, target = _classify_source_read_call(sub)
                if kind == "path_read" and isinstance(target, ast.Name) and target.id in all_param_names:
                    idxs, names = reader_helpers.setdefault(stmt.name, (set(), set()))
                    if target.id in pos_param_names:
                        idxs.add(pos_param_names.index(target.id))
                    if target.id in kw_param_names:
                        names.add(target.id)

    hits: dict[int, str] = {}

    # 递归扫描语句块中的路径绑定、循环变量与源码读取调用（遵循 Python 函数级作用域，if/with/try/for 共享同一变量集）
    def _scan_block(stmts: list[ast.stmt], prod_vars: set[str], tmp_vars: set[str]) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(stmt, ast.Assign):
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        if _expr_references_tmp(stmt.value, tmp_vars):
                            tmp_vars.add(tgt.id)
                            prod_vars.discard(tgt.id)
                        elif _expr_targets_prod_source(stmt.value, prod_vars, tmp_vars, prod_returning_helpers):
                            prod_vars.add(tgt.id)
                            tmp_vars.discard(tgt.id)
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
                if _expr_references_tmp(stmt.value, tmp_vars):
                    tmp_vars.add(stmt.target.id)
                    prod_vars.discard(stmt.target.id)
                elif _expr_targets_prod_source(stmt.value, prod_vars, tmp_vars, prod_returning_helpers):
                    prod_vars.add(stmt.target.id)
                    tmp_vars.discard(stmt.target.id)
            elif isinstance(stmt, ast.For):
                if _expr_targets_prod_source(stmt.iter, prod_vars, tmp_vars, prod_returning_helpers):
                    for name_node in ast.walk(stmt.target):
                        if isinstance(name_node, ast.Name):
                            prod_vars.add(name_node.id)
                            tmp_vars.discard(name_node.id)
                elif _expr_references_tmp(stmt.iter, tmp_vars):
                    for name_node in ast.walk(stmt.target):
                        if isinstance(name_node, ast.Name):
                            tmp_vars.add(name_node.id)
                            prod_vars.discard(name_node.id)
            elif isinstance(stmt, ast.With):
                for item in stmt.items:
                    if item.optional_vars and isinstance(item.optional_vars, ast.Name):
                        if _expr_references_tmp(item.context_expr, tmp_vars):
                            tmp_vars.add(item.optional_vars.id)
                            prod_vars.discard(item.optional_vars.id)

            # 仅遍历当前语句的表达式节点，避免越界侵入子语句块重复触发或丢失作用域变量
            _inspect_stmt_expressions(stmt, prod_vars, tmp_vars)

            # Python 中 if/with/try/for 不引入新词法作用域，直接传递当前作用域变量集防跨分支漏报或误报
            for child_attr in ("body", "orelse", "finalbody"):
                child = getattr(stmt, child_attr, None)
                if isinstance(child, list):
                    _scan_block(child, prod_vars, tmp_vars)
            if isinstance(stmt, ast.Try):
                for handler in stmt.handlers:
                    _scan_block(handler.body, prod_vars, tmp_vars)

    # 在单条语句的表达式子树内检查直接读取、推导式读取与辅助读取函数调用
    def _inspect_stmt_expressions(stmt: ast.stmt, prod_vars: set[str], tmp_vars: set[str]) -> None:
        # 遍历表达式节点，不进入子语句列表（body/orelse/finalbody/handlers）与嵌套定义
        def _walk_expr(node: ast.AST, cur_prod: set[str], cur_tmp: set[str]) -> None:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                return
            if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
                comp_prod = set(cur_prod)
                comp_tmp = set(cur_tmp)
                for gen in node.generators:
                    _walk_expr(gen.iter, comp_prod, comp_tmp)
                    if _expr_targets_prod_source(gen.iter, comp_prod, comp_tmp, prod_returning_helpers):
                        for name_node in ast.walk(gen.target):
                            if isinstance(name_node, ast.Name):
                                comp_prod.add(name_node.id)
                    elif _expr_references_tmp(gen.iter, comp_tmp):
                        for name_node in ast.walk(gen.target):
                            if isinstance(name_node, ast.Name):
                                comp_tmp.add(name_node.id)
                    for cond in gen.ifs:
                        _walk_expr(cond, comp_prod, comp_tmp)
                if isinstance(node, ast.DictComp):
                    _walk_expr(node.key, comp_prod, comp_tmp)
                    _walk_expr(node.value, comp_prod, comp_tmp)
                else:
                    _walk_expr(node.elt, comp_prod, comp_tmp)
                return

            if isinstance(node, ast.Call):
                kind, target = _classify_source_read_call(node)
                if kind == "inspect":
                    hits.setdefault(node.lineno, ast.unparse(node)[:80])
                elif kind == "path_read" and target is not None:
                    if _expr_targets_prod_source(target, cur_prod, cur_tmp, prod_returning_helpers):
                        hits.setdefault(node.lineno, ast.unparse(node)[:80])
                elif isinstance(node.func, ast.Name) and node.func.id in reader_helpers:
                    param_idxs, param_names = reader_helpers[node.func.id]
                    matched = any(
                        param_idx < len(node.args)
                        and _expr_targets_prod_source(
                            node.args[param_idx], cur_prod, cur_tmp, prod_returning_helpers
                        )
                        for param_idx in param_idxs
                    ) or any(
                        kw.arg in param_names
                        and _expr_targets_prod_source(kw.value, cur_prod, cur_tmp, prod_returning_helpers)
                        for kw in node.keywords
                    )
                    if matched:
                        hits.setdefault(node.lineno, ast.unparse(node)[:80])

            for field_name, field_val in ast.iter_fields(node):
                if isinstance(node, ast.stmt) and field_name in ("body", "orelse", "finalbody", "handlers"):
                    continue
                if isinstance(field_val, ast.AST):
                    _walk_expr(field_val, cur_prod, cur_tmp)
                elif isinstance(field_val, list):
                    for item in field_val:
                        if isinstance(item, ast.AST):
                            _walk_expr(item, cur_prod, cur_tmp)

        _walk_expr(stmt, prod_vars, tmp_vars)

    # 先扫模块顶层可执行语句，再逐个扫所有函数体（含测试函数与测试类方法）
    _scan_block(tree.body, set(mod_prod_vars), set(_TEST_TMP_PARAM_NAMES))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn_tmp = set(_TEST_TMP_PARAM_NAMES) | {
                arg.arg for arg in node.args.args if "tmp" in arg.arg.lower() or "temp" in arg.arg.lower()
            }
            _scan_block(node.body, set(mod_prod_vars), fn_tmp)

    return sorted(hits.items())


# 按 pytest 收集规则校验测试模块顶层是否至少存在 1 个可收集的 test_* 函数或有效 Test* 类
def _has_collectible_pytest(tree: ast.Module) -> bool:
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name.startswith("test_"):
            return True
        if isinstance(stmt, ast.ClassDef) and stmt.name.startswith("Test"):
            has_init = any(
                isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)) and member.name == "__init__"
                for member in stmt.body
            )
            has_test_method = any(
                isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)) and member.name.startswith("test_")
                for member in stmt.body
            )
            if not has_init and has_test_method:
                return True
    return False


# 守卫 8：测试卫生与防假测试增量棘轮（拦截 tests/ 孤儿文件、空测试壳与新增生产源码文本抓取测试）
def check_test_hygiene(
    repo_root: Path,
    *,
    source_read_ratchet: dict[str, int] | None = None,
    strict_missing_ratchet: bool | None = None,
) -> CheckResult:
    started = time.monotonic()
    tests_dir = repo_root / "tests"
    if not tests_dir.is_dir():
        return CheckResult(
            name="测试卫生与防假测试棘轮守卫",
            ok=True,
            summary="无 tests/ 目录，已跳过",
            skipped=True,
            duration_sec=time.monotonic() - started,
        )

    ratchet = SOURCE_SCRAPING_TEST_RATCHET if source_read_ratchet is None else source_read_ratchet
    enforce_missing = (
        (repo_root.resolve() == REPO_ROOT.resolve())
        if strict_missing_ratchet is None
        else strict_missing_ratchet
    )
    py_files = sorted(
        py_file
        for py_file in tests_dir.rglob("*.py")
        if "__pycache__" not in py_file.relative_to(repo_root).parts
    )
    issues: list[CheckIssue] = []
    observed_counts: dict[str, int] = {}
    checked_test_files = 0

    for py_file in py_files:
        rel = py_file.relative_to(repo_root).as_posix()
        name = py_file.name
        if name in _ALLOWED_NON_TEST_FILENAMES or name.startswith("_"):
            continue

        if not name.startswith("test_"):
            issues.append(
                CheckIssue(
                    location=rel,
                    detail="发现孤儿测试文件（未以 test_*.py 命名，pytest 默认不会收集执行）",
                    fix_hint=f"请将 {rel} 重命名为 test_*.py 纳入 pytest，或改为 _*.py 明确标示为测试辅助模块。",
                )
            )
            continue

        checked_test_files += 1
        try:
            text = py_file.read_text(encoding="utf-8")
            tree = ast.parse(text, filename=rel)
        except (OSError, SyntaxError) as exc:
            lineno = getattr(exc, "lineno", None) or 1
            issues.append(
                CheckIssue(
                    location=f"{rel}:{lineno}",
                    detail=f"测试文件解析失败：{exc}",
                    fix_hint=f"请先修复 {rel} 第 {lineno} 行的语法或读取错误。",
                )
            )
            continue

        if not _has_collectible_pytest(tree):
            issues.append(
                CheckIssue(
                    location=rel,
                    detail="测试文件顶层未定义任何可收集的 test_* 函数或含 test_* 方法的 Test* 类",
                    fix_hint=f"请在 {rel} 顶层补充真实行为测试函数 `def test_...()`，或移出无效空壳文件。",
                )
            )

        reads = _find_source_scraping_reads(tree)
        observed_counts[rel] = len(reads)
        cap = ratchet.get(rel, 0)
        if len(reads) > cap:
            if cap == 0:
                for lineno, snippet in reads:
                    issues.append(
                        CheckIssue(
                            location=f"{rel}:{lineno}",
                            detail=f"禁止新增“只读生产源码文本”测试：{snippet}",
                            fix_hint=(
                                f"请改写 {rel} 第 {lineno} 行为导入目标模块并断言真实运行行为；"
                                "若确属架构/AST 元契约检查，请统一收口至 tests/test_architecture.py。"
                            ),
                        )
                    )
            else:
                extra_lines = ", ".join(f"L{ln}" for ln, _ in reads)
                issues.append(
                    CheckIssue(
                        location=rel,
                        detail=f"豁免测试文件的生产源码读取点数已膨胀至 {len(reads)} 处（棘轮上限 {cap}，命中行：{extra_lines}）",
                        fix_hint=(
                            f"禁止在 {rel} 中继续新增生产源码文本抓取，请将新增用例改为真实行为测试，"
                            "并保持存量源码读取只减不增。"
                        ),
                    )
                )
        elif rel in ratchet and len(reads) < cap:
            issues.append(
                CheckIssue(
                    location=rel,
                    detail=f"棘轮白名单已过期：{rel} 实际仅剩 {len(reads)} 处生产源码读取（棘轮登记为 {cap}）",
                    fix_hint=(
                        f"请同步将 scripts/check.py 中 SOURCE_SCRAPING_TEST_RATCHET[{rel!r}] "
                        f"收紧至 {len(reads)}（若为 0 则直接删除该条目），确保棘轮只减不增。"
                    ),
                )
            )

    if enforce_missing:
        for rel_path in sorted(ratchet):
            if rel_path not in observed_counts:
                issues.append(
                    CheckIssue(
                        location=rel_path,
                        detail="棘轮白名单中登记的测试文件已不存在",
                        fix_hint=f"请从 scripts/check.py 的 SOURCE_SCRAPING_TEST_RATCHET 中删除过期条目 {rel_path!r}。",
                    )
                )

    duration = time.monotonic() - started
    ratchet_active = sum(observed_counts.get(k, 0) for k in ratchet if k in observed_counts)
    if issues:
        return CheckResult(
            name="测试卫生与防假测试棘轮守卫",
            ok=False,
            summary=f"扫描 {len(py_files)} 个 tests/ 文件，发现 {len(issues)} 处孤儿测试或源码抓取棘轮违规",
            issues=tuple(issues),
            duration_sec=duration,
        )
    return CheckResult(
        name="测试卫生与防假测试棘轮守卫",
        ok=True,
        summary=f"扫描 {checked_test_files} 个测试文件，0 个孤儿文件，0 处新增源码抓取（存量棘轮 {ratchet_active} 处）",
        duration_sec=duration,
    )


# 按 PEP 503 归一化 Python 包名（统一小写并将连续 -/_/. 折叠为单个 -）
def _normalize_pkg_name(name: str) -> str:
    return _PKG_NAME_NORM_RE.sub("-", name.strip()).lower()


# 判断归一化包名是否命中 ADR 0003 明确禁止的重型框架或外部中间件黑名单
def _is_banned_heavy_dep(norm_name: str, banned: frozenset[str]) -> bool:
    if norm_name in banned:
        return True
    return any(norm_name.startswith(prefix) for prefix in _BANNED_HEAVY_PREFIXES)


# 解析单条 PEP 508 依赖声明，返回 (归一化包名, 归一化 extras 元组, 直接 VCS/URL/本地路径违规说明)
def _parse_requirement_spec(raw_spec: str) -> tuple[str | None, tuple[str, ...], str | None]:
    # 先剥离分号后的环境标记，避免标记表达式干扰包名与直链检测
    base = raw_spec.split(";", 1)[0].strip()
    if not base:
        return None, (), "依赖声明为空字符串"
    smuggling_match = _DIRECT_SPEC_RE.search(base)
    direct_reason = (
        f"禁止直接 VCS / URL / 本地路径依赖声明：{raw_spec!r}" if smuggling_match else None
    )
    head = _PEP508_HEAD_RE.match(base)
    if not head:
        return None, (), direct_reason or f"无法解析依赖包名：{raw_spec!r}"
    pkg_name = _normalize_pkg_name(head.group(1))
    raw_extras = head.group(2)
    extras = (
        tuple(_normalize_pkg_name(item) for item in raw_extras.split(",") if item.strip())
        if raw_extras
        else ()
    )
    return pkg_name, extras, direct_reason


# 校验单个依赖条目列表（覆盖禁止直链、禁止重型框架、以及可选的运行期白名单与零 extras 限制）
def _validate_dep_list(
    specs: object,
    *,
    section_label: str,
    allowed_runtime: frozenset[str] | None,
    banned: frozenset[str],
    forbid_extras: bool,
    issues: list[CheckIssue],
) -> list[str]:
    if not isinstance(specs, list):
        issues.append(
            CheckIssue(
                location="pyproject.toml",
                detail=f"{section_label} 必须为字符串列表，实际类型：{type(specs).__name__}",
                fix_hint=f"请修正 pyproject.toml 中 {section_label} 的 TOML 列表语法。",
            )
        )
        return []

    parsed_names: list[str] = []
    for item in specs:
        # PEP 735 dependency-groups 允许 {include-group = "..."} 引用字典，此处放行合法引用
        if isinstance(item, dict) and set(item) == {"include-group"} and isinstance(item["include-group"], str):
            continue
        if not isinstance(item, str):
            issues.append(
                CheckIssue(
                    location="pyproject.toml",
                    detail=f"{section_label} 包含非字符串依赖项：{item!r}",
                    fix_hint=f"请确保 pyproject.toml 中 {section_label} 仅包含合法 PEP 508 字符串。",
                )
            )
            continue

        pkg_name, extras, direct_err = _parse_requirement_spec(item)
        if direct_err is not None:
            issues.append(
                CheckIssue(
                    location="pyproject.toml",
                    detail=f"{section_label} 违规：{direct_err}",
                    fix_hint="所有依赖必须通过 PyPI 标准包名与版本区间声明，并由 uv.lock 锁定，严禁 git+/URL/本地路径直链。",
                )
            )
        if pkg_name is None:
            continue
        parsed_names.append(pkg_name)

        if _is_banned_heavy_dep(pkg_name, banned):
            issues.append(
                CheckIssue(
                    location="pyproject.toml",
                    detail=f"{section_label} 命中禁用重型框架/外部中间件黑名单：{pkg_name}（声明：{item!r}）",
                    fix_hint="请遵循 ADR 0003 与 docs/non-goals.md 移除重型 Agent 框架与外部中间件客户端依赖。",
                )
            )
            continue

        if allowed_runtime is not None and pkg_name not in allowed_runtime:
            issues.append(
                CheckIssue(
                    location="pyproject.toml",
                    detail=(
                        f"{section_label} 出现未获 ADR 0003 批准的运行期依赖：{pkg_name!r} "
                        f"（当前白名单：{', '.join(sorted(allowed_runtime))}）"
                    ),
                    fix_hint="新增运行期第三方包前须先经 ADR 评审，通过后再同步更新 scripts/check.py 的 ALLOWED_RUNTIME_DEPS。",
                )
            )

        if forbid_extras and extras:
            issues.append(
                CheckIssue(
                    location="pyproject.toml",
                    detail=(
                        f"{section_label} 禁止为运行期白名单包启用未审 extras：{pkg_name}[{','.join(extras)}] "
                        f"（声明：{item!r}）"
                    ),
                    fix_hint="请使用裸包名（如 uvicorn 而非 uvicorn[standard]），避免隐式拖入 C 扩展或未审重型依赖。",
                )
            )

    return parsed_names


# 守卫 9（依赖卫生）：按 ADR 0003 守卫运行期白名单、禁用重型框架、禁直链与 [tool.uv.sources] 偷渡及 uv.lock 一致性
def check_dependency_hygiene(
    repo_root: Path,
    *,
    allowed_runtime_deps: frozenset[str] = ALLOWED_RUNTIME_DEPS,
    banned_heavy_deps: frozenset[str] = BANNED_HEAVY_DEPS,
    require_files: bool | None = None,
) -> CheckResult:
    started = time.monotonic()
    pyproject_path = repo_root / "pyproject.toml"
    lock_path = repo_root / "uv.lock"
    strict_missing = (repo_root.resolve() == REPO_ROOT.resolve()) if require_files is None else require_files

    if not pyproject_path.is_file():
        if not strict_missing:
            return CheckResult(
                name="依赖卫生与 ADR 0003 白名单守卫",
                ok=True,
                summary="无 pyproject.toml，已跳过",
                skipped=True,
                duration_sec=time.monotonic() - started,
            )
        return CheckResult(
            name="依赖卫生与 ADR 0003 白名单守卫",
            ok=False,
            summary="缺少 pyproject.toml",
            issues=(
                CheckIssue(
                    location="pyproject.toml",
                    detail="仓库根目录缺少 pyproject.toml",
                    fix_hint="请恢复 pyproject.toml 并通过 `uv lock` 同步锁定依赖。",
                ),
            ),
            duration_sec=time.monotonic() - started,
        )

    issues: list[CheckIssue] = []
    try:
        pyproject_data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        return CheckResult(
            name="依赖卫生与 ADR 0003 白名单守卫",
            ok=False,
            summary=f"pyproject.toml 解析失败：{exc}",
            issues=(
                CheckIssue(
                    location="pyproject.toml",
                    detail=f"TOML 解析失败：{exc}",
                    fix_hint="请先修复 pyproject.toml 语法错误后重新运行体检。",
                ),
            ),
            duration_sec=time.monotonic() - started,
        )

    project_tbl = pyproject_data.get("project")
    if not isinstance(project_tbl, dict):
        project_tbl = {}
    project_name = _normalize_pkg_name(str(project_tbl.get("name", ""))) if project_tbl.get("name") else ""

    # 1) 运行期 [project].dependencies：严守 ADR 0003 白名单、零 extras、零黑名单、零直链
    raw_runtime = project_tbl.get("dependencies", [])
    runtime_names = _validate_dep_list(
        raw_runtime,
        section_label="[project].dependencies",
        allowed_runtime=allowed_runtime_deps,
        banned=banned_heavy_deps,
        forbid_extras=True,
        issues=issues,
    )

    # 2) [project].optional-dependencies：防止借 extras 绕过运行期白名单或塞入禁用重型框架
    opt_deps = project_tbl.get("optional-dependencies")
    if isinstance(opt_deps, dict):
        for group_name, group_specs in sorted(opt_deps.items()):
            _validate_dep_list(
                group_specs,
                section_label=f"[project.optional-dependencies].{group_name}",
                allowed_runtime=allowed_runtime_deps,
                banned=banned_heavy_deps,
                forbid_extras=True,
                issues=issues,
            )
    elif opt_deps is not None:
        issues.append(
            CheckIssue(
                location="pyproject.toml",
                detail="[project.optional-dependencies] 必须为映射表",
                fix_hint="请修复 pyproject.toml 中的 [project.optional-dependencies] 定义。",
            )
        )

    # 3) [dependency-groups]（含 dev）与旧式 [tool.uv].dev-dependencies：禁重型框架、禁直链
    dep_groups = pyproject_data.get("dependency-groups")
    dev_count = 0
    if isinstance(dep_groups, dict):
        for group_name, group_specs in sorted(dep_groups.items()):
            parsed_group = _validate_dep_list(
                group_specs,
                section_label=f"[dependency-groups].{group_name}",
                allowed_runtime=None,
                banned=banned_heavy_deps,
                forbid_extras=False,
                issues=issues,
            )
            dev_count += len(parsed_group)
    elif dep_groups is not None:
        issues.append(
            CheckIssue(
                location="pyproject.toml",
                detail="[dependency-groups] 必须为映射表",
                fix_hint="请修复 pyproject.toml 中的 [dependency-groups] 定义。",
            )
        )

    tool_tbl = pyproject_data.get("tool")
    uv_tbl = tool_tbl.get("uv") if isinstance(tool_tbl, dict) else None
    if isinstance(uv_tbl, dict):
        for bad_uv_key in sorted(_UV_FORBIDDEN_KEYS & set(uv_tbl)):
            raw_val = uv_tbl[bad_uv_key]
            preview = ", ".join(sorted(raw_val)) if isinstance(raw_val, dict) else repr(raw_val)
            issues.append(
                CheckIssue(
                    location="pyproject.toml",
                    detail=f"禁止通过 [tool.uv].{bad_uv_key} 绕过运行期白名单、切换镜像源或偷渡非 PyPI 依赖：{preview}",
                    fix_hint=(
                        f"请删除 pyproject.toml 中的 [tool.uv].{bad_uv_key} 配置；"
                        "仅使用默认 dev 分组与官方 PyPI，并由 uv.lock 锁定。"
                    ),
                )
            )
        uv_pip_tbl = uv_tbl.get("pip")
        if isinstance(uv_pip_tbl, dict):
            for bad_pip_key in sorted(_UV_PIP_FORBIDDEN_KEYS & set(uv_pip_tbl)):
                issues.append(
                    CheckIssue(
                        location="pyproject.toml",
                        detail=f"禁止通过 [tool.uv.pip].{bad_pip_key} 覆写源地址或加载本地目录：{uv_pip_tbl[bad_pip_key]!r}",
                        fix_hint=f"请删除 pyproject.toml 中的 [tool.uv.pip].{bad_pip_key} 配置。",
                    )
                )
        if "dev-dependencies" in uv_tbl:
            parsed_legacy_dev = _validate_dep_list(
                uv_tbl["dev-dependencies"],
                section_label="[tool.uv].dev-dependencies",
                allowed_runtime=None,
                banned=banned_heavy_deps,
                forbid_extras=False,
                issues=issues,
            )
            dev_count += len(parsed_legacy_dev)

    # 4) 校验 uv.lock 存在性、官方 PyPI 源、传递黑名单与根项目运行期依赖精确一致性（防 --frozen 锁文件偷渡）
    locked_pkg_count = 0
    if not lock_path.is_file():
        if strict_missing or runtime_names:
            issues.append(
                CheckIssue(
                    location="uv.lock",
                    detail="缺少 uv.lock 锁文件，无法确保构建与容器镜像的可复现依赖约束",
                    fix_hint="请运行 `uv lock` 生成并提交 uv.lock。",
                )
            )
    else:
        try:
            lock_data = tomllib.loads(lock_path.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError) as exc:
            issues.append(
                CheckIssue(
                    location="uv.lock",
                    detail=f"uv.lock TOML 解析失败：{exc}",
                    fix_hint="请重新运行 `uv lock` 生成合法的 uv.lock。",
                )
            )
        else:
            packages = lock_data.get("package", [])
            if not isinstance(packages, list):
                issues.append(
                    CheckIssue(
                        location="uv.lock",
                        detail="uv.lock 缺少合法的 [[package]] 列表",
                        fix_hint="请重新运行 `uv lock` 修复锁文件。",
                    )
                )
            else:
                locked_names: set[str] = set()
                root_locked_deps: set[str] | None = None
                root_blocks_found = 0
                for pkg in packages:
                    if not isinstance(pkg, dict):
                        continue
                    raw_name = pkg.get("name")
                    if not isinstance(raw_name, str) or not raw_name.strip():
                        continue
                    norm_name = _normalize_pkg_name(raw_name)
                    source = pkg.get("source")
                    is_virtual_root = (
                        isinstance(source, dict)
                        and (source.get("virtual") == "." or source.get("editable") == ".")
                        and (not project_name or norm_name == project_name)
                    )
                    if is_virtual_root:
                        root_blocks_found += 1
                        raw_root_deps = pkg.get("dependencies", [])
                        if not isinstance(raw_root_deps, list):
                            issues.append(
                                CheckIssue(
                                    location="uv.lock",
                                    detail="uv.lock 根项目 dependencies 字段非列表，疑似锁文件损坏或被篡改",
                                    fix_hint="请重新运行 `uv lock` 生成干净的锁文件。",
                                )
                            )
                            root_locked_deps = set()
                            continue
                        cur_root_deps: set[str] = set()
                        for dep in raw_root_deps:
                            if not isinstance(dep, dict) or not isinstance(dep.get("name"), str):
                                issues.append(
                                    CheckIssue(
                                        location="uv.lock",
                                        detail=f"uv.lock 根项目存在非法依赖条目：{dep!r}",
                                        fix_hint="请重新运行 `uv lock` 生成干净的锁文件。",
                                    )
                                )
                                continue
                            dep_name = _normalize_pkg_name(dep["name"])
                            cur_root_deps.add(dep_name)
                            raw_extra = dep.get("extra") if "extra" in dep else dep.get("extras")
                            if raw_extra:
                                issues.append(
                                    CheckIssue(
                                        location="uv.lock",
                                        detail=f"uv.lock 根项目运行期依赖 {dep_name!r} 禁止携带未审 extra：{raw_extra!r}",
                                        fix_hint="请移除运行期包 extra（如 uvicorn[standard]）并重新运行 `uv lock`。",
                                    )
                                )
                        root_locked_deps = cur_root_deps
                        if pkg.get("optional-dependencies") and not opt_deps:
                            issues.append(
                                CheckIssue(
                                    location="uv.lock",
                                    detail="uv.lock 根项目存在 pyproject.toml 未声明的 optional-dependencies",
                                    fix_hint="请重新运行 `uv lock` 使锁文件与 pyproject.toml 严格一致。",
                                )
                            )
                        continue

                    locked_pkg_count += 1
                    locked_names.add(norm_name)

                    if _is_banned_heavy_dep(norm_name, banned_heavy_deps):
                        issues.append(
                            CheckIssue(
                                location="uv.lock",
                                detail=f"锁文件包含禁用重型框架/外部中间件传递依赖：{norm_name}",
                                fix_hint="请排查引入该传递依赖的包并移除后重跑 `uv lock`。",
                            )
                        )

                    registry_url = source.get("registry") if isinstance(source, dict) else None
                    if not isinstance(registry_url, str) or registry_url not in _ALLOWED_PYPI_REGISTRIES:
                        issues.append(
                            CheckIssue(
                                location="uv.lock",
                                detail=f"锁文件包 {norm_name!r} 指向非官方 PyPI simple registry 来源：{source!r}",
                                fix_hint="所有锁定包必须来自官方 PyPI（https://pypi.org/simple），请移除第三方源并重跑 `uv lock`。",
                            )
                        )
                    else:
                        bad_keys = sorted(_LOCK_FORBIDDEN_SOURCE_KEYS & set(source))
                        if bad_keys:
                            issues.append(
                                CheckIssue(
                                    location="uv.lock",
                                    detail=f"锁文件包 {norm_name!r} 含有禁止的来源键 {bad_keys}：{source!r}",
                                    fix_hint="请移除 git/url/path/directory 来源覆盖并重跑 `uv lock`。",
                                )
                            )
                    # 同时核验锁文件内显式声明的 sdist / wheels 下载地址，拦截伪造官方 PyPI registry 字段后的包体投毒
                    artifact_urls: list[str] = []
                    sdist_entry = pkg.get("sdist")
                    if isinstance(sdist_entry, dict) and isinstance(sdist_entry.get("url"), str):
                        artifact_urls.append(sdist_entry["url"])
                    wheels_entries = pkg.get("wheels")
                    if isinstance(wheels_entries, list):
                        for wheel_entry in wheels_entries:
                            if isinstance(wheel_entry, dict) and isinstance(wheel_entry.get("url"), str):
                                artifact_urls.append(wheel_entry["url"])
                    for artifact_url in artifact_urls:
                        if not artifact_url.startswith(_ALLOWED_PYPI_FILE_PREFIX):
                            issues.append(
                                CheckIssue(
                                    location="uv.lock",
                                    detail=f"锁文件包 {norm_name!r} 含非官方 PyPI 包体下载地址：{artifact_url!r}",
                                    fix_hint="所有 sdist/wheel 均须来自 https://files.pythonhosted.org/，请重新运行 `uv lock`。",
                                )
                            )

                expected_runtime_set = set(runtime_names)
                if root_blocks_found == 0 and (expected_runtime_set or project_name):
                    issues.append(
                        CheckIssue(
                            location="uv.lock",
                            detail=f"uv.lock 缺少当前虚拟根项目条目（期望 {project_name or '<root>'}），无法核验 --frozen 安装边界",
                            fix_hint="请重新运行 `uv lock` 恢复根项目锁文件声明。",
                        )
                    )
                elif root_blocks_found > 1:
                    issues.append(
                        CheckIssue(
                            location="uv.lock",
                            detail=f"uv.lock 出现 {root_blocks_found} 个重复虚拟根项目条目，疑似锁文件异常",
                            fix_hint="请重新运行 `uv lock` 生成干净的锁文件。",
                        )
                    )

                for req_name in sorted(expected_runtime_set):
                    if req_name not in locked_names:
                        issues.append(
                            CheckIssue(
                                location="uv.lock",
                                detail=f"运行期依赖 {req_name!r} 未锁定在 uv.lock 中",
                                fix_hint="请运行 `uv lock` 同步更新 uv.lock。",
                            )
                        )
                    elif root_locked_deps is not None and req_name not in root_locked_deps:
                        issues.append(
                            CheckIssue(
                                location="uv.lock",
                                detail=f"uv.lock 根项目未记录运行期依赖 {req_name!r}（可能修改 pyproject.toml 后未刷新锁文件）",
                                fix_hint="请运行 `uv lock` 同步刷新 uv.lock。",
                            )
                        )

                if root_locked_deps is not None:
                    extra_locked_runtime = sorted(root_locked_deps - expected_runtime_set)
                    for extra_name in extra_locked_runtime:
                        issues.append(
                            CheckIssue(
                                location="uv.lock",
                                detail=(
                                    f"uv.lock 根项目包含 pyproject.toml 未声明的多余运行期依赖 {extra_name!r} "
                                    "（可能经 uv sync --frozen 偷渡至生产容器）"
                                ),
                                fix_hint="请运行 `uv lock` 使 uv.lock 与 pyproject.toml 严格一致，严禁手改锁文件注入运行期依赖。",
                            )
                        )

    duration = time.monotonic() - started
    if issues:
        return CheckResult(
            name="依赖卫生与 ADR 0003 白名单守卫",
            ok=False,
            summary=f"发现 {len(issues)} 处依赖卫生或锁文件违规",
            issues=tuple(issues),
            duration_sec=duration,
        )
    runtime_label = ", ".join(sorted(set(runtime_names))) if runtime_names else "无"
    return CheckResult(
        name="依赖卫生与 ADR 0003 白名单守卫",
        ok=True,
        summary=f"运行期白名单 {len(set(runtime_names))} 项（{runtime_label}），开发组 {dev_count} 项，锁定 {locked_pkg_count} 个 PyPI 包，0 处违规",
        duration_sec=duration,
    )


# 守卫 10：执行 git diff --check 与 git diff --cached --check，拦截尾随空白与冲突标记
def check_git_diff(repo_root: Path) -> CheckResult:
    started = time.monotonic()
    git_bin = shutil.which("git")
    if not git_bin or not (repo_root / ".git").exists():
        return CheckResult(
            name="Git 空白与冲突标记检查",
            ok=True,
            summary="非 Git 工作区或缺少 git，已跳过",
            skipped=True,
            duration_sec=time.monotonic() - started,
        )

    issues: list[CheckIssue] = []
    for label, cmd in (
        ("工作区", [git_bin, "diff", "--check"]),
        ("暂存区", [git_bin, "diff", "--cached", "--check"]),
    ):
        proc = subprocess.run(
            cmd,
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
        if proc.returncode != 0:
            raw_lines = [ln.strip() for ln in (proc.stdout + "\n" + proc.stderr).splitlines() if ln.strip()]
            for item in raw_lines[:20]:
                parts = item.split(":", 2)
                loc = f"{parts[0]}:{parts[1]}" if len(parts) >= 2 and parts[1].isdigit() else label
                issues.append(
                    CheckIssue(
                        location=loc,
                        detail=f"git diff --check ({label}) 报错：{item}",
                        fix_hint="请清理行尾多余空白、文末换行问题或未解决的冲突标记后重跑体检。",
                    )
                )

    duration = time.monotonic() - started
    if issues:
        return CheckResult(
            name="Git 空白与冲突标记检查",
            ok=False,
            summary=f"发现 {len(issues)} 处空白或冲突标记问题",
            issues=tuple(issues),
            duration_sec=duration,
        )
    return CheckResult(
        name="Git 空白与冲突标记检查",
        ok=True,
        summary="工作区与暂存区均无尾随空白或冲突标记",
        duration_sec=duration,
    )


# 从 evals --mode search 标准输出中解析结构化 JSON 指标生成精准通过率摘要
def _summarize_evals_output(output: str) -> str | None:
    start = output.find("{")
    end = output.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(output[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    passed = data.get("passed_cases")
    total = data.get("total_cases")
    pass_rate = data.get("pass_rate")
    if (
        isinstance(passed, int)
        and not isinstance(passed, bool)
        and isinstance(total, int)
        and not isinstance(total, bool)
        and isinstance(pass_rate, (int, float))
        and not isinstance(pass_rate, bool)
    ):
        parts = [f"{passed}/{total} ({pass_rate * 100:.1f}%)"]
        recall = data.get("mean_source_recall")
        mrr = data.get("mean_mrr")
        if isinstance(recall, (int, float)) and not isinstance(recall, bool):
            parts.append(f"recall={recall:.4f}")
        if isinstance(mrr, (int, float)) and not isinstance(mrr, bool):
            parts.append(f"MRR={mrr:.4f}")
        return ", ".join(parts)
    return None


# 执行子进程类门禁（pytest / 覆盖率 / 离线检索），失败时提炼尾段输出与可执行中文复现命令
def _run_subprocess_gate(
    *,
    name: str,
    cmd: list[str],
    repo_root: Path,
    fix_hint: str,
    timeout: int = 300,
    summary_parser: Callable[[str], str | None] | None = None,
) -> CheckResult:
    started = time.monotonic()
    proc = subprocess.run(
        cmd,
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )
    duration = time.monotonic() - started
    combined = "\n".join(part for part in (proc.stdout.strip(), proc.stderr.strip()) if part)
    tail_lines = [ln for ln in combined.splitlines() if ln.strip()]
    parsed_summary = summary_parser(proc.stdout) if summary_parser is not None else None
    summary_line = parsed_summary or (tail_lines[-1] if tail_lines else f"退出码 {proc.returncode}")

    if proc.returncode == 0:
        return CheckResult(name=name, ok=True, summary=summary_line, duration_sec=duration)

    snippet = "\n".join(tail_lines[-15:]) if tail_lines else f"命令退出码：{proc.returncode}"
    return CheckResult(
        name=name,
        ok=False,
        summary=f"失败（退出码 {proc.returncode}）：{summary_line}",
        issues=(
            CheckIssue(
                location=name,
                detail=snippet,
                fix_hint=fix_hint,
            ),
        ),
        duration_sec=duration,
    )


# 从单遍 pytest-cov 标准输出中提取测试汇总行与总体语句覆盖率百分比
def _summarize_pytest_cov_output(output: str) -> str | None:
    lines = [ln.strip() for ln in output.splitlines() if ln.strip()]
    if not lines:
        return None
    cov_label: str | None = None
    for ln in reversed(lines):
        m_total = re.search(r"Total coverage:\s*([0-9]+(?:\.[0-9]+)?%)", ln)
        if m_total:
            cov_label = f"覆盖率 {m_total.group(1)}"
            break
        if ln.startswith("TOTAL"):
            parts = ln.split()
            if parts and parts[-1].endswith("%"):
                cov_label = f"覆盖率 {parts[-1]}"
                break
    test_line = lines[-1]
    if cov_label and cov_label not in test_line:
        return f"{test_line} | {cov_label}"
    return test_line


# 按确定性顺序执行全量（单遍 pytest-cov）、快速（--quick）或纯静态（--static-only）体检并返回结果列表
def run_checks(
    repo_root: Path,
    *,
    quick: bool = False,
    static_only: bool = False,
) -> list[CheckResult]:
    results: list[CheckResult] = []
    if not static_only:
        if quick:
            results.append(
                _run_subprocess_gate(
                    name="确定性单测与架构守卫 (pytest)",
                    cmd=[sys.executable, "-m", "pytest", "-q"],
                    repo_root=repo_root,
                    fix_hint="请运行 `uv run pytest -v` 定位并修复失败用例后重新执行 `uv run python scripts/check.py --quick`。",
                )
            )
            results.append(
                CheckResult(
                    name=f"语句覆盖率 (>= {COVERAGE_FAIL_UNDER}%)",
                    ok=True,
                    summary="--quick 已跳过",
                    skipped=True,
                )
            )
            results.append(CheckResult(name="离线检索基准 fts5_bm25 (>= 90%)", ok=True, summary="--quick 已跳过", skipped=True))
            results.append(
                CheckResult(
                    name="离线 Harness 护栏与上下文韧性评测 (100%)",
                    ok=True,
                    summary="--quick 已跳过",
                    skipped=True,
                )
            )
        else:
            results.append(
                _run_subprocess_gate(
                    name=f"单遍单测与语句覆盖率 (pytest-cov >= {COVERAGE_FAIL_UNDER}%)",
                    cmd=[
                        sys.executable,
                        "-m",
                        "pytest",
                        "-q",
                        "--cov=personal_assistant",
                        "--cov=plugins",
                        "--cov-report=term-missing:skip-covered",
                        f"--cov-fail-under={COVERAGE_FAIL_UNDER}",
                    ],
                    repo_root=repo_root,
                    fix_hint=(
                        f"请运行 `uv run pytest -v --cov=personal_assistant --cov=plugins "
                        f"--cov-report=term-missing:skip-covered --cov-fail-under={COVERAGE_FAIL_UNDER}` "
                        "定位失败用例或补充关键分支覆盖。"
                    ),
                    summary_parser=_summarize_pytest_cov_output,
                )
            )
            results.append(
                _run_subprocess_gate(
                    name="离线检索基准 fts5_bm25 (>= 90%)",
                    cmd=[
                        sys.executable,
                        "-m",
                        "evals",
                        "--mode",
                        "search",
                        "--retriever",
                        "fts5_bm25",
                        "--fail-under",
                        "0.90",
                    ],
                    repo_root=repo_root,
                    fix_hint="请运行 `uv run python -m evals --mode search --retriever fts5_bm25` 排查检索退步原因。",
                    summary_parser=_summarize_evals_output,
                )
            )
            results.append(
                _run_subprocess_gate(
                    name="离线 Harness 护栏与上下文韧性评测 (100%)",
                    cmd=[
                        sys.executable,
                        "-m",
                        "evals",
                        "--mode",
                        "harness",
                        "--offline",
                        "--fail-under",
                        "1.0",
                    ],
                    repo_root=repo_root,
                    fix_hint="请运行 `uv run python -m evals --mode harness --offline --fail-under 1.0` 排查失败的护栏或上下文韧性场景。",
                    summary_parser=_summarize_evals_output,
                )
            )

    results.append(check_chinese_comments(repo_root))
    results.append(check_type_ignore(repo_root))
    results.append(check_config_and_workflows(repo_root))
    results.append(check_dependency_hygiene(repo_root))
    results.append(check_oss_privacy(repo_root))
    results.append(check_invisible_chars(repo_root))
    results.append(check_test_hygiene(repo_root))
    results.append(check_markdown_links(repo_root))
    results.append(check_doc_size_budgets(repo_root))
    results.append(check_git_diff(repo_root))
    return results


# 将体检结果格式化为人类与 AI 均易读的确定性中文报告（含逐项修复建议）
def format_report(results: list[CheckResult]) -> str:
    lines: list[str] = ["=== My Helper v2 一键体检报告 ==="]
    failed_count = 0
    for item in results:
        tag = "SKIP" if item.skipped else ("PASS" if item.ok else "FAIL")
        timing = f" ({item.duration_sec:.2f}s)" if not item.skipped else ""
        lines.append(f"[{tag}] {item.name}{timing} — {item.summary}")
        if not item.ok:
            failed_count += 1
            for issue in item.issues:
                lines.append(f"  - 位置：{issue.location}")
                for detail_line in issue.detail.splitlines():
                    lines.append(f"    原因：{detail_line}")
                lines.append(f"    修复建议：{issue.fix_hint}")

    lines.append("=" * 34)
    if failed_count == 0:
        lines.append(f"体检全部通过（共 {len(results)} 项检查，0 项失败）。")
    else:
        lines.append(f"体检未通过（共 {len(results)} 项检查，{failed_count} 项失败，请按上方修复建议逐项处理）。")
    return "\n".join(lines)


# 解析命令行参数并执行一键体检，全部通过返回 0，任一项失败返回 1
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="My Helper v2 确定性一键体检脚本。")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--quick", action="store_true", help="快速模式：跳过覆盖率与离线检索，只跑 pytest 与全部静态检查。")
    mode_group.add_argument("--static-only", action="store_true", help="纯静态模式：仅执行依赖卫生/注释/类型忽略/配置/Workflow/隐私/隐形字符/测试卫生/断链/文档体积/git 守卫（供 CI 复用）。")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT, help="待检查的仓库根目录（默认为当前仓库）。")
    args = parser.parse_args(argv)

    results = run_checks(args.repo_root.resolve(), quick=args.quick, static_only=args.static_only)
    print(format_report(results))
    return 0 if all(item.ok for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
