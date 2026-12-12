"""共享底座与三层漏斗架构守卫测试（TDD）：AST 依赖方向、plugins 隔离、子进程独立运行与配置单源不变式。"""
from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_ROOT = REPO_ROOT / "personal_assistant"
EVALS_ROOT = REPO_ROOT / "evals"
PLUGINS_ROOT = REPO_ROOT / "plugins"


# 判断模块名是否属于本仓库受控包（personal_assistant 或顶层 evals）
def _is_repo_internal(name: str) -> bool:
    return (
        name == "personal_assistant"
        or name.startswith("personal_assistant.")
        or name == "evals"
        or name.startswith("evals.")
    )


# 提取指定 Python 文件内部对 personal_assistant.*、evals.*（以及可选 plugins.*）的全部模块依赖
def _internal_imports(
    py_file: Path,
    *,
    include_plugins: bool = False,
    repo_root: Path = REPO_ROOT,
) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    deps: set[str] = set()

    def _matches(name: str) -> bool:
        if _is_repo_internal(name):
            return True
        return include_plugins and (name == "plugins" or name.startswith("plugins."))

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level == 0:
                base = node.module or ""
            else:
                pkg_dir = py_file.parent
                for _ in range(node.level - 1):
                    pkg_dir = pkg_dir.parent
                try:
                    rel_parts = pkg_dir.relative_to(repo_root).parts
                except ValueError:
                    continue
                base = ".".join(rel_parts + ((node.module,) if node.module else ()))
            if _matches(base):
                deps.add(base)
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    candidate = f"{base}.{alias.name}"
                    candidate_path = repo_root.joinpath(*candidate.split("."))
                    if candidate_path.with_suffix(".py").is_file() or candidate_path.is_dir():
                        deps.add(candidate)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if _matches(alias.name):
                    deps.add(alias.name)
    return deps


# 遍历顶层 evals/ 包内的受管 Python 源码（排除 gitignore 的 evals/public/ 与 __pycache__）
def _iter_evals_python_files() -> list[Path]:
    files: list[Path] = []
    for py_file in sorted(EVALS_ROOT.rglob("*.py")):
        rel_parts = py_file.relative_to(EVALS_ROOT).parts
        if "public" in rel_parts or "__pycache__" in rel_parts:
            continue
        files.append(py_file)
    return files


# 遍历外部 plugins/ 目录内的全部受管 Python 源码（排除 __pycache__）
def _iter_plugin_python_files() -> list[Path]:
    return [
        py_file
        for py_file in sorted(PLUGINS_ROOT.rglob("*.py"))
        if "__pycache__" not in py_file.parts
    ]


# 校验单个插件文件的仓库内部依赖是否遵守插件隔离与跨插件正交边界，返回违规说明列表
def _plugin_import_violations(rel_posix: str, deps: set[str]) -> list[str]:
    violations: list[str] = []
    for dep in sorted(deps):
        if dep == "plugins" or dep.startswith("plugins."):
            violations.append(f"{rel_posix} 禁止跨插件互相导入：{dep}")
            continue
        if dep == "evals" or dep.startswith("evals."):
            violations.append(f"{rel_posix} 禁止导入评测包 evals：{dep}")
            continue
        if dep == "personal_assistant.eval" or dep.startswith("personal_assistant.eval."):
            violations.append(f"{rel_posix} 禁止引用旧版 personal_assistant.eval：{dep}")
            continue
        if dep == "personal_assistant.assistant.cli" or dep.startswith("personal_assistant.assistant.cli."):
            violations.append(f"{rel_posix} 禁止导入入口 assistant.cli：{dep}")
            continue
        if rel_posix == "plugins/fts5_retriever.py":
            allowed = (
                dep == "personal_assistant.shared"
                or dep.startswith("personal_assistant.shared.")
                or dep == "personal_assistant.agent"
                or dep.startswith("personal_assistant.agent.")
                or dep in {
                    "personal_assistant.assistant.memory",
                    "personal_assistant.assistant.memory_lifecycle",
                }
            )
            if not allowed:
                violations.append(f"{rel_posix} 超出记忆域检索插件白名单依赖：{dep}")
        elif dep == "personal_assistant.assistant" or dep.startswith("personal_assistant.assistant."):
            violations.append(f"{rel_posix} 通用插件严禁依赖 assistant 层：{dep}")
    return violations


# 将包内文件路径转换为标准点分模块名（如 personal_assistant.ai.registry 或 evals.cli）
def _module_name(py_file: Path) -> str:
    rel = py_file.relative_to(REPO_ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


# 方法 1：AST 依赖漏斗守卫——严禁 shared 向上依赖、跨层反向依赖、ai 内部越界、产品包依赖 evals/ 与循环依赖
def test_dependency_funnel_has_no_upward_or_cyclic_imports() -> None:
    assert (PKG_ROOT / "shared").is_dir(), "缺少共享底座包 personal_assistant/shared/"
    assert (PKG_ROOT / "ai").is_dir(), "缺少 Layer 1 包 personal_assistant/ai/"
    assert (PKG_ROOT / "agent").is_dir(), "缺少 Layer 2 包 personal_assistant/agent/"
    assert (PKG_ROOT / "assistant").is_dir(), "缺少 Layer 3 包 personal_assistant/assistant/"
    subpackages = {p.name for p in PKG_ROOT.iterdir() if p.is_dir() and p.name != "__pycache__"}
    assert subpackages == {"shared", "ai", "agent", "assistant"}, (
        f"personal_assistant/ 仅允许保留共享底座与纯净三层产品包，发现多余目录：{sorted(subpackages - {'shared', 'ai', 'agent', 'assistant'})}"
    )
    assert (EVALS_ROOT / "__init__.py").is_file(), "缺少顶层评测包入口 evals/__init__.py"
    assert (EVALS_ROOT / "__main__.py").is_file(), "缺少顶层评测包命令行入口 evals/__main__.py"

    graph: dict[str, set[str]] = {}
    for py_file in sorted(PKG_ROOT.rglob("*.py")):
        if "__pycache__" in py_file.parts:
            continue
        mod = _module_name(py_file)
        deps = _internal_imports(py_file, include_plugins=True)
        graph[mod] = deps

        # 产品包任何层级都绝对不能反向依赖顶层 evals/、外部 plugins/ 或残留 personal_assistant.eval
        for dep in deps:
            assert dep != "evals" and not dep.startswith("evals."), (
                f"产品包反向依赖顶层 evals/：{mod} -> {dep}"
            )
            assert dep != "plugins" and not dep.startswith("plugins."), (
                f"产品包反向依赖外部 plugins/：{mod} -> {dep}"
            )
            assert dep != "personal_assistant.eval" and not dep.startswith("personal_assistant.eval."), (
                f"产品包残留旧版 personal_assistant.eval 引用：{mod} -> {dep}"
            )

        # 共享底座 shared/ 绝不允许依赖 ai / agent / assistant / evals，且内部严守最小单向依赖
        if mod == "personal_assistant.shared" or mod.startswith("personal_assistant.shared."):
            for dep in deps:
                assert dep == "personal_assistant.shared" or dep.startswith("personal_assistant.shared."), (
                    f"共享底座 shared/ 越权依赖其他层级或包：{mod} -> {dep}"
                )
            if mod in {
                "personal_assistant.shared.primitives",
                "personal_assistant.shared.files_policy",
                "personal_assistant.shared.text_search",
                "personal_assistant.shared.net_http",
            }:
                assert not deps, f"零依赖共享底座 {mod} 不应有任何仓库内部依赖，实际：{deps}"
            elif mod == "personal_assistant.shared.output_truncation":
                assert deps <= {"personal_assistant.shared.primitives"}, (
                    f"shared/output_truncation.py 仅允许依赖 personal_assistant.shared.primitives，实际：{deps}"
                )

        # Layer 1 (ai) 绝对不能依赖 shared / agent / assistant / evals，且内部严守 Pi ch04 三层解耦边界
        elif mod == "personal_assistant.ai" or mod.startswith("personal_assistant.ai."):
            for dep in deps:
                assert dep == "personal_assistant.ai" or dep.startswith("personal_assistant.ai."), (
                    f"Layer 1 (ai) 越权依赖 shared/agent/assistant/evals：{mod} -> {dep}"
                )
            if mod == "personal_assistant.ai.protocol":
                assert not deps, f"ai/protocol.py 必须零内部依赖，实际：{deps}"
            elif mod == "personal_assistant.ai.registry":
                assert deps <= {"personal_assistant.ai.protocol"}, (
                    f"ai/registry.py 仅允许依赖 ai.protocol，严禁导入具体翻译器实现，实际：{deps}"
                )
            elif mod == "personal_assistant.ai.cache":
                assert deps <= {"personal_assistant.ai.protocol"}, (
                    f"ai/cache.py 仅允许依赖 ai.protocol，实际：{deps}"
                )
            elif mod == "personal_assistant.ai.providers.http":
                assert deps <= {"personal_assistant.ai.protocol"}, (
                    f"ai/providers/http.py 仅允许依赖 ai.protocol，实际：{deps}"
                )
            elif mod == "personal_assistant.ai.providers.openai_reasoning":
                assert deps <= {
                    "personal_assistant.ai.protocol",
                    "personal_assistant.ai.providers.http",
                    "personal_assistant.ai.providers.openai_completions",
                }, (
                    f"推理方言翻译器 {mod} 仅允许依赖 protocol / providers.http / "
                    f"providers.openai_completions，实际：{deps}"
                )
            elif mod.startswith("personal_assistant.ai.providers."):
                assert deps <= {
                    "personal_assistant.ai.protocol",
                    "personal_assistant.ai.providers.http",
                }, f"具体翻译器 {mod} 仅允许依赖 protocol 与 providers.http，实际：{deps}"

        # Layer 2 (agent) 只能依赖 ai 或 agent，绝不能依赖 shared / assistant / evals
        elif mod == "personal_assistant.agent" or mod.startswith("personal_assistant.agent."):
            for dep in deps:
                allowed = (
                    dep == "personal_assistant.ai"
                    or dep.startswith("personal_assistant.ai.")
                    or dep == "personal_assistant.agent"
                    or dep.startswith("personal_assistant.agent.")
                )
                assert allowed, f"Layer 2 (agent) 越权依赖 shared/assistant/evals：{mod} -> {dep}"

        # Layer 3 约束：common/db 零内部依赖；memory 不横向依赖 commands；非入口模块绝不反向依赖 cli
        elif mod in {
            "personal_assistant.assistant.common",
            "personal_assistant.assistant.db",
        }:
            assert not deps, f"Layer 3 底座模块 {mod} 不应有任何仓库内部依赖，实际：{deps}"
        elif mod == "personal_assistant.assistant.memory":
            for dep in deps:
                assert "commands" not in dep and "cli" not in dep and ".app" not in dep, (
                    f"memory.py 横向/反向依赖违规：{mod} -> {dep}"
                )
        elif mod == "personal_assistant.assistant.context":
            for dep in deps:
                assert not any(
                    bad in dep for bad in (".app", ".db", ".consolidator", ".compactor", ".commands", ".cli")
                ), f"context.py 横向/反向依赖违规：{mod} -> {dep}"
        elif mod.startswith("personal_assistant.assistant.") and mod != "personal_assistant.assistant.cli":
            for dep in deps:
                assert dep != "personal_assistant.assistant.cli", (
                    f"业务层反向依赖入口 cli.py：{mod} -> {dep}"
                )
    for required_mod in (
        "personal_assistant.shared",
        "personal_assistant.shared.primitives",
        "personal_assistant.shared.files_policy",
        "personal_assistant.shared.text_search",
        "personal_assistant.shared.net_http",
        "personal_assistant.shared.output_truncation",
        "personal_assistant.assistant.common",
        "personal_assistant.assistant.db",
    ):
        assert required_mod in graph, f"缺少预期底座模块：{required_mod}"
    assert "personal_assistant.assistant.tool_definitions" in graph
    assert "personal_assistant.assistant.cli" not in graph["personal_assistant.assistant.tool_definitions"]
    assert "personal_assistant.assistant.builtin_tools" in graph
    builtin_deps = graph["personal_assistant.assistant.builtin_tools"]
    assert "personal_assistant.assistant" not in builtin_deps, (
        f"builtin_tools.py 禁止经包门面 personal_assistant.assistant 间接导入 memory：{builtin_deps}"
    )
    assert all("memory" not in dep for dep in builtin_deps), (
        f"builtin_tools.py 不得反向依赖 memory：{builtin_deps}"
    )
    assert "personal_assistant.assistant.consolidator" in graph
    assert "personal_assistant.assistant.compactor" in graph
    assert "personal_assistant.assistant.compactor" not in graph["personal_assistant.assistant.consolidator"]
    assert "personal_assistant.assistant.consolidator" not in graph["personal_assistant.assistant.compactor"]
    assert "personal_assistant.assistant.memory" not in graph["personal_assistant.assistant.compactor"]
    assert "personal_assistant.assistant.memory_lifecycle" not in graph["personal_assistant.assistant.compactor"]

    # 顶层 evals/ 绝不允许反向依赖 assistant/cli.py 或残留旧版 personal_assistant.eval
    eval_py_files = _iter_evals_python_files()
    assert eval_py_files, "顶层 evals/ 缺少评测引擎 Python 模块"
    for py_file in eval_py_files:
        mod = _module_name(py_file)
        deps = _internal_imports(py_file)
        graph[mod] = deps
        for dep in deps:
            assert dep != "personal_assistant.assistant.cli" and not dep.startswith("personal_assistant.assistant.cli."), (
                f"evals/ 反向依赖入口 assistant/cli.py：{mod} -> {dep}"
            )
            assert dep != "personal_assistant.eval" and not dep.startswith("personal_assistant.eval."), (
                f"evals/ 残留旧版 personal_assistant.eval 引用：{mod} -> {dep}"
            )

    # 全包零循环依赖检查（三色 DFS，覆盖 personal_assistant 与 evals）
    state: dict[str, int] = {}

    # 深度优先检测模块依赖图是否存在有向环
    def dfs(node: str, stack: list[str]) -> None:
        state[node] = 1
        for nxt in graph.get(node, ()):
            if nxt not in graph:
                continue
            if state.get(nxt) == 1:
                raise AssertionError(f"检测到循环依赖：{' -> '.join(stack + [nxt])}")
            if state.get(nxt, 0) == 0:
                dfs(nxt, stack + [nxt])
        state[node] = 2

    for node in sorted(graph):
        if state.get(node, 0) == 0:
            dfs(node, [node])


# 方法 2：三层工具递进扩展（ToolSchema -> Tool -> ToolDefinition）与零 OpenAI 方言渗透守卫
def test_progressive_type_extension_tool_schema_to_tool() -> None:
    from personal_assistant.agent.tools import Tool, ToolRegistry
    from personal_assistant.ai.protocol import ToolCall, ToolSchema
    from personal_assistant.assistant.commands import CommandSpec
    from personal_assistant.assistant.tool_definitions import (
        ToolDefinition,
        ToolExtensionContext,
        wrap_tool_definition,
    )

    schema = ToolSchema(
        name="ping",
        description="测试工具签名",
        parameters={"host": "目标主机"},
        param_enums={"host": ("localhost",)},
    )
    for forbidden in ("handler", "to_openai_schema", "label", "prepare_arguments", "render_call", "render_result", "prompt_snippet"):
        assert not hasattr(schema, forbidden)
    assert schema.required_names == ("host",)

    tc = ToolCall(id="c1", name="ping", arguments='{"host": "localhost"}')
    assert not hasattr(tc, "to_openai_dict")

    assert issubclass(Tool, ToolSchema)
    exec_tool = Tool(
        name="ping",
        description="测试工具签名",
        parameters={"host": "目标主机"},
        handler=lambda host: f"pong:{host}",
        label="探测",
    )
    assert isinstance(exec_tool, ToolSchema)
    assert exec_tool.display_label == "探测"
    for layer3_attr in ("render_call", "render_result", "prompt_snippet"):
        assert not hasattr(exec_tool, layer3_attr)

    # Layer 3 ToolDefinition 经 wrap_tool_definition 适配为纯净 Layer 2 Tool，零泄漏 ToolExtensionContext 与 UI 渲染器
    defn = ToolDefinition(
        name="ping_ext",
        label="扩展探测",
        description="测试扩展工具定义",
        parameters={"host": "目标主机"},
        execute=lambda host, *, ctx: f"{host}:{ctx.memory}",
        prompt_snippet="探测主机可用性。",
        render_call=lambda name, label, args: f"{label}:{args}",
    )
    wrapped_tool = wrap_tool_definition(defn, ctx_factory=lambda: ToolExtensionContext(memory="mem"))
    assert isinstance(wrapped_tool, Tool)
    assert isinstance(wrapped_tool, ToolSchema)
    assert "ctx" not in wrapped_tool.parameters
    for layer3_attr in ("render_call", "render_result", "prompt_snippet"):
        assert not hasattr(wrapped_tool, layer3_attr)
    reg_schemas = ToolRegistry(wrapped_tool).schemas()
    assert len(reg_schemas) == 1 and type(reg_schemas[0]) is ToolSchema

    spec = CommandSpec(
        name="hello",
        description="输出问候",
        argv=("echo", "hi"),
        params={},
        cwd=REPO_ROOT,
    )
    cmd_tool = spec.to_tool()
    assert isinstance(cmd_tool, Tool)
    assert isinstance(cmd_tool, ToolSchema)

    # 硬守卫：agent/ 与 assistant/ 彻底零残留 OpenAI 方言方法名及 react.py 错误前缀启发式
    forbidden_openai_syms = (
        "to_openai_schema",
        "to_openai_dict",
        "extract_tool_calls",
    )
    for sub in ("agent", "assistant"):
        for py_file in sorted((PKG_ROOT / sub).rglob("*.py")):
            if "__pycache__" in py_file.parts:
                continue
            src = py_file.read_text(encoding="utf-8")
            for sym in forbidden_openai_syms:
                assert sym not in src, f"{py_file.relative_to(REPO_ROOT)} 严禁残留旧 OpenAI/双轨符号 {sym!r}"
    assert 'startswith("错误：")' not in (PKG_ROOT / "agent" / "react.py").read_text(encoding="utf-8")


# 方法 3：子进程“可独立使用”测试——逐层剥离上层后，Layer 1 (ai) 与 Layer 1+2 (ai+agent) 均可独立运行，且顶层 evals 可独立调用
def test_layers_run_independently_in_clean_subprocesses() -> None:
    # 1. 单独使用 Layer 1 (ai)：只导 ai，纯异步运行，零加载 shared/agent/assistant/evals
    code_ai = """
import asyncio, json, sys
from personal_assistant.ai import (
    ApiProviderRegistry,
    CacheMonitor,
    Context,
    ModelClient,
    ModelProfile,
    OpenAICompletionsProvider,
    ToolSchema,
    UserMessage,
    available_api_providers,
)

assert set(available_api_providers()) >= {
    "anthropic-messages",
    "google-generative-ai",
    "openai-completions",
    "openai-reasoning",
}
schema = ToolSchema(name="echo", description="回显", parameters={"text": "内容"})
async def fake_stream(url, payload, headers):
    last_msg = payload["messages"][-1]["content"]
    yield 'data: ' + json.dumps({"choices": [{"delta": {"role": "assistant", "content": "ok:" + last_msg}}]}) + '\\n'
    yield 'data: ' + json.dumps({"choices": [], "usage": {"prompt_tokens": 100, "prompt_cache_hit_tokens": 60, "completion_tokens": 5}}) + '\\n'
    yield 'data: [DONE]\\n'

async def main():
    reg = ApiProviderRegistry()
    reg.register(OpenAICompletionsProvider(post_stream=fake_stream))
    profile = ModelProfile(name="m", api="openai-completions", base_url="http://x/v1", model="m", api_key="k")
    monitor = CacheMonitor()
    llm = monitor.wrap(ModelClient(profile=profile, registry=reg), session_key="s1")
    r1 = await llm.complete(Context(messages=(UserMessage("hi"),), tools=(schema,)))
    r2 = await llm.complete(Context(messages=(UserMessage("hi"), r1, UserMessage("next")), tools=(schema,)))
    await reg.aclose_all()
    return r2.text, monitor.summary()["cached_tokens"]

reply_text, cached = asyncio.run(main())
leaked = [m for m in sys.modules if m in {"evals", "plugins"} or m.startswith(("personal_assistant.shared", "personal_assistant.agent", "personal_assistant.assistant", "personal_assistant.eval", "evals.", "plugins."))]
print(json.dumps({"reply": reply_text, "cached": cached, "leaked": leaked}))
"""
    res_ai = subprocess.run(
        [sys.executable, "-c", code_ai],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    out_ai = json.loads(res_ai.stdout.strip())
    assert out_ai["reply"] == "ok:next"
    assert out_ai["cached"] == 120
    assert out_ai["leaked"] == []

    # 2. 单独使用 Layer 1 + 2 (ai + agent)：纯异步跑完全无关业务的计算器 Agent，零加载 shared/assistant/evals
    code_agent = """
import asyncio, json, sys
from personal_assistant.ai import AssistantMessage, Context, StreamDone, ToolCall, UserMessage
from personal_assistant.agent import ToolRegistry, run_react, tool

@tool(description="两数相乘", parameters={"a": "左操作数", "b": "右操作数"})
async def multiply(a: str, b: str) -> str:
    return str(int(a) * int(b))

class FakeLLM:
    last_usage = None
    def __init__(self):
        self.turns = [
            AssistantMessage(blocks=(ToolCall(id="c1", name="multiply", arguments='{"a": "6", "b": "7"}'),), stop_reason="toolUse"),
            AssistantMessage.from_text("6 * 7 = 42", stop_reason="stop"),
        ]
    async def stream(self, context, options=None):
        msg = self.turns.pop(0)
        yield StreamDone(reason="toolUse" if msg.tool_calls else "stop", message=msg)
    async def complete(self, context, options=None):
        return self.turns.pop(0)
    async def aclose(self):
        return None

async def main():
    registry = ToolRegistry(multiply.__agent_tool__)
    ctx = Context(system_prompt="You are a calculator.", messages=(UserMessage("6*7?"),))
    return await run_react(FakeLLM(), ctx, registry)

reply = asyncio.run(main())
leaked = [m for m in sys.modules if m == "evals" or m.startswith(("personal_assistant.shared", "personal_assistant.assistant", "personal_assistant.eval", "evals."))]
print(json.dumps({"reply": reply, "leaked": leaked}))
"""
    res_agent = subprocess.run(
        [sys.executable, "-c", code_agent],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    out_agent = json.loads(res_agent.stdout.strip())
    assert out_agent["reply"] == "6 * 7 = 42"
    assert out_agent["leaked"] == []

    # 3. 顶层 evals 包可独立以 `python -m evals` 运行，且绝不加载 personal_assistant.assistant.cli
    code_evals = """
import json, sys
import evals

leaked = [m for m in sys.modules if m == "personal_assistant.assistant.cli" or m.startswith("personal_assistant.eval")]
print(json.dumps({"has_main": callable(evals.main), "leaked": leaked}))
"""
    res_evals = subprocess.run(
        [sys.executable, "-c", code_evals],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    out_evals = json.loads(res_evals.stdout.strip())
    assert out_evals["has_main"] is True
    assert out_evals["leaked"] == []

    res_cli = subprocess.run(
        [sys.executable, "-m", "evals", "--mode", "search", "--retriever", "fts5_bm25", "--max-cases", "1"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    assert "Eval mode=search  retriever=fts5_bm25" in res_cli.stdout


# 测试 Slot-4 ApiProvider 翻译器插件加载、局部隔离注册表与全局注册表分发
async def test_api_provider_registry_and_plugin_loading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from personal_assistant.agent.plugins import PluginManager
    from personal_assistant.ai import (
        ApiProviderRegistry,
        Context,
        ModelInvoker,
        UserMessage,
        from_env,
        register_api_provider,
    )

    plugin_file = tmp_path / "custom_provider.py"
    plugin_file.write_text(
        "from personal_assistant.agent.plugins import Plugin\n"
        "from personal_assistant.ai import AssistantMessage, StreamDone, StreamStart, TextDelta, TextEnd, TextStart\n"
        "# 测试用假异步协议翻译器实现（ApiProvider）\n"
        "class DummyApiProvider:\n"
        "    api = 'dummy-test-api'\n"
        "    # 异步流式产出带模型名的固定回复\n"
        "    async def stream(self, model, context, options=None):\n"
        "        text = f'dummy:{model.model}'\n"
        "        msg = AssistantMessage.from_text(text, stop_reason='stop')\n"
        "        yield StreamStart(partial=AssistantMessage())\n"
        "        yield TextStart(content_index=0, partial=AssistantMessage())\n"
        "        yield TextDelta(content_index=0, text=text, partial=msg)\n"
        "        yield TextEnd(content_index=0, text=text, partial=msg)\n"
        "        yield StreamDone(reason='stop', message=msg)\n"
        "    # 异步关闭句柄\n"
        "    async def aclose(self):\n"
        "        return None\n"
        "# 测试用主板插件子类\n"
        "class DummyProviderPlugin(Plugin):\n"
        "    plugin_id = 'dummy-test-api'\n"
        "    # 注册测试翻译器\n"
        "    def initialize(self):\n"
        "        self.context.register_provider(DummyApiProvider())\n",
        encoding="utf-8",
    )

    providers = PluginManager.from_entries([plugin_file.name], tmp_path).providers
    assert "dummy-test-api" in providers

    monkeypatch.setenv("LLM_MODE", "on")
    monkeypatch.setenv("LLM_API", "dummy-test-api")
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "claude-test")

    # 1. 不污染全局默认注册表时可直接传入局部隔离 registry 构建
    local_reg = ApiProviderRegistry(providers)
    local_client = from_env(registry=local_reg)
    assert isinstance(local_client, ModelInvoker)
    assert (await local_client.complete(Context(messages=(UserMessage("hi"),)))).text == "dummy:claude-test"

    # 2. 显式调用 register_api_provider 后全局亦可分发
    register_api_provider(providers["dummy-test-api"])
    client = from_env()
    assert isinstance(client, ModelInvoker)
    assert (await client.complete(Context(messages=(UserMessage("hi"),)))).text == "dummy:claude-test"


# 验证 AST 依赖提取器能准确捕获产品包反向导入 evals/ 以及 evals/ 反向导入 assistant/cli.py 的各类写法
def test_architecture_import_extractor_catches_evals_and_cli_backedges(tmp_path: Path) -> None:
    bad_prod = tmp_path / "bad_prod.py"
    bad_prod.write_text(
        "import evals\n"
        "from evals import cli\n"
        "from evals.common import load_cases\n",
        encoding="utf-8",
    )
    prod_deps = _internal_imports(bad_prod)
    assert "evals" in prod_deps
    assert "evals.cli" in prod_deps
    assert "evals.common" in prod_deps

    bad_eval = tmp_path / "bad_eval.py"
    bad_eval.write_text(
        "from personal_assistant.assistant import cli\n"
        "import personal_assistant.assistant.cli as app_cli\n",
        encoding="utf-8",
    )
    eval_deps = _internal_imports(bad_eval)
    assert "personal_assistant.assistant.cli" in eval_deps

    # 分别独立验证绝对导入与相对导入，避免同文件互相掩盖
    fake_assistant = tmp_path / "personal_assistant" / "assistant"
    fake_assistant.mkdir(parents=True)
    (fake_assistant / "memory.py").write_text("", encoding="utf-8")
    probe_abs = fake_assistant / "probe_abs.py"
    probe_abs.write_text("from personal_assistant.assistant import memory\n", encoding="utf-8")
    assert "personal_assistant.assistant.memory" in _internal_imports(probe_abs, repo_root=tmp_path)

    probe_rel = fake_assistant / "probe_rel.py"
    probe_rel.write_text("from . import memory as rel_mem\n", encoding="utf-8")
    assert "personal_assistant.assistant.memory" in _internal_imports(probe_rel, repo_root=tmp_path)

    probe_facade = fake_assistant / "probe_facade.py"
    probe_facade.write_text("from personal_assistant.assistant import MemoryStore\n", encoding="utf-8")
    assert "personal_assistant.assistant" in _internal_imports(probe_facade, repo_root=tmp_path)

    probe_star = fake_assistant / "probe_star.py"
    probe_star.write_text("from . import *\n", encoding="utf-8")
    assert "personal_assistant.assistant" in _internal_imports(probe_star, repo_root=tmp_path)

    probe_plugin_backedge = fake_assistant / "probe_plugin.py"
    probe_plugin_backedge.write_text("import plugins.fts5_retriever\n", encoding="utf-8")
    assert "plugins.fts5_retriever" in _internal_imports(
        probe_plugin_backedge, include_plugins=True, repo_root=tmp_path
    )


# 方法 4：微内核纯净守卫——Layer 1/2 不含业务层路径/配置字面量，且彻底消除 object.__setattr__ 与动态 type() 造类
def test_lower_layers_contain_zero_business_literals_or_monkeypatching() -> None:
    forbidden_literals = {
        "data/memory",
        "data/workspace",
        "MEMORY.md",
        "facts.md",
        "shell_config",
        "web_config",
        "retrieval_config",
        "tool_outputs",
        "data_root",
        "consolidator",
    }
    lower_files = sorted(
        p
        for p in list((PKG_ROOT / "ai").rglob("*.py")) + list((PKG_ROOT / "agent").rglob("*.py"))
        if "__pycache__" not in p.parts
    )
    assert lower_files
    for py_file in lower_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                for bad in forbidden_literals:
                    assert bad not in node.value, (
                        f"底层 {py_file.relative_to(REPO_ROOT)}:{node.lineno} 泄漏业务字面量 {bad!r}：{node.value!r}"
                    )
            if isinstance(node, ast.Attribute) and node.attr == "__setattr__":
                raise AssertionError(
                    f"底层 {py_file.relative_to(REPO_ROOT)}:{node.lineno} 禁止访问 __setattr__"
                )
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "type"
                and (len(node.args) != 1 or bool(node.keywords))
            ):
                raise AssertionError(
                    f"底层 {py_file.relative_to(REPO_ROOT)}:{node.lineno} 禁止动态 type() 造类"
                )


# 方法 5：PluginContext 零业务字段泄漏与按需延迟导入隔离守卫（type: ignore 守卫由 scripts/check.py 统一负责）
def test_purified_plugin_context_and_lazy_imports() -> None:
    from dataclasses import fields
    from personal_assistant.agent.plugins import PluginContext

    plugins_py = PKG_ROOT / "agent" / "plugins.py"
    plugins_src = plugins_py.read_text(encoding="utf-8")
    for forbidden_field in (
        "data_root",
        "offload_dir",
        "config_path",
        "raw_config",
        "extra_bindings",
        "active_plugin_id",
        "tool_registry",
        "consolidator",
    ):
        assert forbidden_field not in plugins_src, (
            f"agent/plugins.py 严禁泄漏业务字段或角色名 {forbidden_field!r}"
        )

    ctx_fields = {f.name for f in fields(PluginContext)}
    assert ctx_fields == {
        "project_root",
        "config",
        "bindings",
        "tool_specs",
        "retrievers",
        "compilers",
        "providers",
        "observers",
    }

    # 验证按需延迟导出：导入 shared.text_search 不拖入任意其他层，导入 assistant.common 不急切拖入 app / context / db / consolidator / compactor
    lazy_code = (
        "import json, sys\n"
        "import personal_assistant.shared.text_search\n"
        "shared_eager = [m for m in sys.modules if m.startswith(("
        "'personal_assistant.ai', 'personal_assistant.agent', 'personal_assistant.assistant'))]\n"
        "import personal_assistant.assistant.common\n"
        "common_eager = [m for m in sys.modules if m in {"
        "'personal_assistant.assistant.app', "
        "'personal_assistant.assistant.context', "
        "'personal_assistant.assistant.db', "
        "'personal_assistant.assistant.consolidator', "
        "'personal_assistant.assistant.compactor'}]\n"
        "print(json.dumps({'shared_eager': shared_eager, 'common_eager': common_eager}))\n"
    )
    res_lazy = subprocess.run(
        [sys.executable, "-c", lazy_code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    lazy_out = json.loads(res_lazy.stdout.strip())
    assert lazy_out["shared_eager"] == []
    assert lazy_out["common_eager"] == []


# 方法 6：plugins/ 全量 AST 依赖守卫——通用插件零依赖 assistant、零豁免禁跨插件互导，记忆域白名单收敛，且严禁依赖 evals/cli
def test_plugins_ast_dependency_boundaries(tmp_path: Path) -> None:
    plugin_files = _iter_plugin_python_files()
    rel_paths = {p.relative_to(REPO_ROOT).as_posix() for p in plugin_files}
    expected_plugins = {
        "plugins/fts5_retriever.py",
        "plugins/models_dsl.py",
        "plugins/telemetry.py",
        "plugins/tools/plugin.py",
        "plugins/tools/custom_tools.py",
        "plugins/tools/history_tools.py",
        "plugins/tools/shell_tools.py",
        "plugins/tools/study_tools.py",
        "plugins/tools/web_tools.py",
    }
    assert expected_plugins <= rel_paths, f"缺少预期插件文件：{sorted(expected_plugins - rel_paths)}"

    for py_file in plugin_files:
        rel_posix = py_file.relative_to(REPO_ROOT).as_posix()
        violations = _plugin_import_violations(rel_posix, _internal_imports(py_file, include_plugins=True))
        assert not violations, f"插件 AST 依赖守卫失败：{violations}"

    # 反向自测：确保守卫能稳定拦截通用插件越权依赖、绝对/相对跨插件互导、白名单插件越界及任意插件导入 evals / cli
    bad_generic = tmp_path / "bad_generic.py"
    bad_generic.write_text(
        "from personal_assistant import assistant\n"
        "from personal_assistant.assistant import common\n"
        "import personal_assistant.assistant.db\n"
        "import evals\n"
        "import plugins.fts5_retriever\n"
        "from plugins.tools import web_tools\n",
        encoding="utf-8",
    )
    generic_violations = _plugin_import_violations(
        "plugins/tools/bad_generic.py",
        _internal_imports(bad_generic, include_plugins=True),
    )
    assert any("personal_assistant.assistant" in item for item in generic_violations)
    assert any("personal_assistant.assistant.common" in item for item in generic_violations)
    assert any("personal_assistant.assistant.db" in item for item in generic_violations)
    assert any("evals" in item for item in generic_violations)
    assert any("plugins.fts5_retriever" in item for item in generic_violations)
    assert any("plugins.tools.web_tools" in item for item in generic_violations)

    fake_plugins_tools = tmp_path / "plugins" / "tools"
    fake_plugins_tools.mkdir(parents=True)
    (tmp_path / "plugins" / "fts5_retriever.py").write_text("", encoding="utf-8")
    (fake_plugins_tools / "web_tools.py").write_text("", encoding="utf-8")
    bad_rel_plugin = fake_plugins_tools / "bad_rel.py"
    bad_rel_plugin.write_text(
        "from . import web_tools\n"
        "from .. import fts5_retriever\n"
        "from . import *\n"
        "from plugins import tools\n",
        encoding="utf-8",
    )
    rel_violations = _plugin_import_violations(
        "plugins/tools/bad_rel.py",
        _internal_imports(bad_rel_plugin, include_plugins=True, repo_root=tmp_path),
    )
    assert any("plugins.tools.web_tools" in item for item in rel_violations)
    assert any("plugins.fts5_retriever" in item for item in rel_violations)
    assert any(item.endswith("：plugins.tools") for item in rel_violations)

    bad_fts = tmp_path / "bad_fts.py"
    bad_fts.write_text(
        "from personal_assistant.assistant.app import AssistantApp\n"
        "from personal_assistant.assistant.cli import main\n"
        "from personal_assistant.assistant.db import StateStore\n"
        "from personal_assistant.assistant.commands import ToolsConfig\n"
        "from evals.common import load_cases\n"
        "import plugins.tools.history_tools\n",
        encoding="utf-8",
    )
    fts_violations = _plugin_import_violations(
        "plugins/fts5_retriever.py",
        _internal_imports(bad_fts, include_plugins=True),
    )
    for bad_mod in (
        "personal_assistant.assistant.app",
        "personal_assistant.assistant.cli",
        "personal_assistant.assistant.db",
        "personal_assistant.assistant.commands",
        "evals.common",
        "plugins.tools.history_tools",
    ):
        assert any(bad_mod in item for item in fts_violations), f"白名单守卫漏检：{bad_mod}"

    good_fts = tmp_path / "good_fts.py"
    good_fts.write_text(
        "from personal_assistant.shared.text_search import tokenize_text\n"
        "from personal_assistant.agent.plugins import Plugin\n"
        "from personal_assistant.assistant.memory import SearchHit\n"
        "from personal_assistant.assistant.memory_lifecycle import extract_until_date\n",
        encoding="utf-8",
    )
    assert (
        _plugin_import_violations(
            "plugins/fts5_retriever.py",
            _internal_imports(good_fts, include_plugins=True),
        )
        == []
    )


# 方法 7：子进程插件独立运行隔离测试——加载工具/编译/观测插件并纯异步实跑工具后，sys.modules 零加载 assistant 层
def test_generic_plugins_run_without_importing_assistant_in_subprocess() -> None:
    code = """
import asyncio, json, sys
from pathlib import Path
from personal_assistant.agent import PluginManager, ToolRegistry

async def main():
    repo_root = Path(sys.argv[1]).resolve()
    pm = PluginManager.from_entries(
        ["plugins/tools", "plugins/models_dsl.py", "plugins/telemetry.py"],
        repo_root,
    )
    registry = ToolRegistry()
    registry.register_provider(pm)

    r_time = await registry.execute("get_current_time", "{}")
    r_add = await registry.execute("add_numbers", '{"a": "17", "b": "25"}')
    r_pwd = await registry.execute("run_command", '{"command": "pwd"}')
    presets = pm.compilers["models_dsl"].presets()
    obs_snapshot = pm.observers["telemetry"]({}).snapshot()
    await pm.terminate_all()
    return pm, registry, r_time, r_add, r_pwd, presets, obs_snapshot

pm, registry, r_time, r_add, r_pwd, presets, obs_snapshot = asyncio.run(main())

assistant_leaked = [
    m
    for m in sys.modules
    if m == "personal_assistant.assistant"
    or m.startswith("personal_assistant.assistant.")
]
evals_leaked = [
    m
    for m in sys.modules
    if m == "evals" or m.startswith("evals.")
]
print(json.dumps({
    "plugin_ids": sorted(p.plugin_id for p in pm.plugins),
    "tools": sorted(registry.names),
    "compilers": sorted(pm.compilers),
    "observers": sorted(pm.observers),
    "preset_count": len(presets),
    "observer_ok": isinstance(obs_snapshot, dict),
    "time_is_error": r_time.is_error,
    "time_content": r_time.content,
    "add_is_error": r_add.is_error,
    "add_content": r_add.content,
    "pwd_is_error": r_pwd.is_error,
    "pwd_content": r_pwd.content,
    "assistant_leaked": assistant_leaked,
    "evals_leaked": evals_leaked,
}))
"""
    res = subprocess.run(
        [sys.executable, "-c", code, str(REPO_ROOT)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    out = json.loads(res.stdout.strip())
    assert out["plugin_ids"] == ["models_dsl", "telemetry", "tools"]
    assert {"get_current_time", "add_numbers", "run_command"} <= set(out["tools"])
    assert "models_dsl" in out["compilers"] and out["preset_count"] > 0
    assert "telemetry" in out["observers"] and out["observer_ok"] is True
    assert out["time_is_error"] is False and "(Asia/Shanghai)" in out["time_content"]
    assert out["add_is_error"] is False and out["add_content"] == "42"
    assert out["pwd_is_error"] is False
    assert "退出码：0" in out["pwd_content"]
    assert str(REPO_ROOT.resolve()) in out["pwd_content"]
    assert out["assistant_leaked"] == []
    assert out["evals_leaked"] == []


# 方法 8：config/tools.json 单源默认不变式守卫——禁止重复硬编码白名单与废弃双模字段并验证 FilesPolicy 继承单源默认值
def test_tools_json_single_source_policy_defaults() -> None:
    from personal_assistant.shared.files_policy import (
        DEFAULT_REJECT_PATHS,
        DEFAULT_REJECT_SEGMENTS,
        FilesPolicy,
    )

    raw = json.loads((REPO_ROOT / "config" / "tools.json").read_text(encoding="utf-8"))
    shell_cfg = raw["shell"]
    files_cfg = raw["files"]
    assert isinstance(shell_cfg, dict)
    assert isinstance(files_cfg, dict)

    for forbidden_shell_key in (
        "allowed_executables",
        "allowed_git_subcommands",
        "reject_segments",
        "sandbox_shell",
        "cwd",
        "timeout",
    ):
        assert forbidden_shell_key not in shell_cfg, (
            f"config/tools.json 的 shell 段不应包含已淘汰或重复字段：{forbidden_shell_key}"
        )
    assert isinstance(shell_cfg.get("max_output_bytes"), int) and shell_cfg["max_output_bytes"] > 0
    assert "reject_segments" not in files_cfg, (
        "config/tools.json 的 files 段不应重复硬编码默认字段：reject_segments"
    )

    files_policy = FilesPolicy.from_dict(files_cfg, project_root=REPO_ROOT)

    assert files_policy.reject_segments == DEFAULT_REJECT_SEGMENTS
    assert files_policy.reject_paths == DEFAULT_REJECT_PATHS

    required_sensitive = {
        ".git",
        ".env",
        "models.dsl",
        "models.json",
        "telegram.json",
        "web_auth.token",
        "web_tickets.json",
    }
    assert required_sensitive <= set(DEFAULT_REJECT_SEGMENTS)
    assert required_sensitive <= set(files_policy.reject_segments)
    assert ("data", "config") in DEFAULT_REJECT_PATHS
