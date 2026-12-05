"""内核内置工具提供方（记忆读写、工作区落盘与行为规则工具集，零反向依赖 memory.py）。"""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from datetime import date
from typing import Any

from personal_assistant.agent.tools import Tool, ToolExecutionResult, ToolsetProvider
from personal_assistant.shared.primitives import parse_iso_date
from personal_assistant.assistant.tool_definitions import (
    ToolDefinition,
    ToolExtensionContext,
    wrap_tool_definition,
)


# 预处理 read_markdown 参数：剥离空白并将整数形式浮点行号规范化为字符串
def _prepare_read_markdown_args(raw: Mapping[str, object]) -> Mapping[str, object]:
    cleaned = dict(raw)
    for key in ("path", "start_line", "end_line"):
        if key not in cleaned or cleaned[key] is None:
            continue
        val = cleaned[key]
        if isinstance(val, float) and val.is_integer():
            cleaned[key] = str(int(val))
        elif isinstance(val, str):
            stripped = val.strip()
            if stripped:
                cleaned[key] = stripped
    return cleaned


# 记忆、文件与运行时自省内核工具集提供方（ToolsetProvider 子类）：以 ToolDefinition 为单一真相源构建内置工具
class MemoryToolsetProvider(ToolsetProvider):
    # 绑定当前实例的 MemoryStore 与可选脱敏运行时状态快照回调
    def __init__(
        self,
        memory: Any,
        *,
        runtime_status: Callable[[], Mapping[str, object]] | None = None,
    ) -> None:
        self.memory = memory
        self._runtime_status = runtime_status

    # 产出内置工具的完整 Layer 3 ToolDefinition 声明（含展示标签、参数预处理与静态指引）
    def definitions(self) -> list[ToolDefinition]:

        # 适配 list_files 工具：按目录与 glob 列出允许读取的文件路径
        def list_files(
            root: str = "data/memory",
            pattern: str = "*.md",
            *,
            ctx: ToolExtensionContext,
        ) -> str:
            return ctx.memory.list_files(root=root, pattern=pattern)

        # 适配 search_markdown 工具：将执行期可选注入的 today 参数归一化为标准 date 对象
        def search_markdown(
            query: str,
            root: str = "data/memory",
            *,
            today: date | str | None = None,
            ctx: ToolExtensionContext,
        ) -> str:
            return ctx.memory.search_markdown(query, root=root, today=parse_iso_date(today))

        # 适配 read_markdown 工具：校验整数行号并在越界或参数异常时返回结构化错误结果
        def read_markdown(
            path: str,
            start_line: str = "1",
            end_line: str = "120",
            *,
            ctx: ToolExtensionContext,
        ) -> str | ToolExecutionResult:
            if isinstance(start_line, bool) or isinstance(end_line, bool):
                raise ValueError("start_line 和 end_line 必须是整数。")
            try:
                start, end = int(start_line), int(end_line)
            except (ValueError, TypeError) as error:
                raise ValueError("start_line 和 end_line 必须是整数。") from error
            try:
                return ctx.memory.read_markdown(path, start, end)
            except ValueError as error:
                return ToolExecutionResult(content=f"错误：{error}", is_error=True)

        # 适配 write_file 工具：写入工作区并返回相对路径提示
        def write_file(
            path: str,
            content: str,
            mode: str,
            *,
            ctx: ToolExtensionContext,
        ) -> str:
            saved = ctx.memory.write_workspace_file(path, content, mode=mode)
            return f"已写入：{saved}"

        # 适配 remember_fact 工具：严格通过执行期 tool_context 读取当前用户原话与回合暂存标识
        def remember_fact(
            *,
            user_text: str = "",
            turn_tag: str | None = None,
            ctx: ToolExtensionContext,
        ) -> str:
            if not isinstance(user_text, str) or not user_text.strip():
                raise RuntimeError("缺少当前用户消息上下文，无法记录用户原话。")
            target = ctx.memory.remember_user_statement(user_text, turn_tag=turn_tag)
            return f"已记录用户原话到 {target}"

        # 适配 save_rule 工具：将用户要求遵守的行为规则落盘到 data/memory/rules/（防污染由 before_tool_call 统一拦截）
        def save_rule(
            statement: str,
            *,
            ctx: ToolExtensionContext,
        ) -> str:
            path = ctx.memory.save_rule(statement, source="agent")
            return f"已保存行为规则：data/memory/rules/{path.name}"

        # 适配 get_runtime_status 工具：只读返回脱敏运行时状态快照 JSON（绝不包含任何密钥或令牌）
        def get_runtime_status(
            *,
            ctx: ToolExtensionContext,
        ) -> str | ToolExecutionResult:
            if ctx.runtime_status is None:
                return ToolExecutionResult(
                    content="错误：当前运行上下文未绑定运行时状态快照提供方。",
                    is_error=True,
                )
            snapshot = ctx.runtime_status()
            return json.dumps(dict(snapshot), ensure_ascii=False, indent=2)

        return [
            ToolDefinition(
                name="list_files",
                label="列出文件",
                description="在允许读取的目录内按 glob 列出文件路径，先看结构再决定读哪篇。",
                parameters={
                    "root": "目录起点，如 data/memory、data/memory/archive、data/workspace、docs",
                    "pattern": "glob 模式，如 *.md",
                },
                execute=list_files,
                risk="read",
                parallel=True,
            ),
            ToolDefinition(
                name="search_markdown",
                label="搜索笔记",
                description="按关键词搜索允许目录内 Markdown 文件名、标题与正文上下文。",
                parameters={
                    "query": "搜索关键词",
                    "root": "搜索目录，如 data/memory（当前活跃记忆）、data/memory/archive（历史归档与变更账本）、data/workspace、docs",
                },
                execute=search_markdown,
                risk="read",
                parallel=True,
                prompt_snippet="需要查证过往记忆或项目细节时，先用 search_markdown 检索 data/memory/，再按需用 read_markdown 分页精读。",
            ),
            ToolDefinition(
                name="read_markdown",
                label="读取文件",
                description="按路径和行号读取允许目录内的 Markdown/文本文件。",
                parameters={
                    "path": "相对路径，如 data/memory/MEMORY.md 或 data/workspace/note.md",
                    "start_line": "起始行号（从1开始，默认 1）",
                    "end_line": "结束行号（默认 120）",
                },
                execute=read_markdown,
                risk="read",
                parallel=True,
                prepare_arguments=_prepare_read_markdown_args,
            ),
            ToolDefinition(
                name="write_file",
                label="写入工作区",
                description="在 data/workspace 目录内创建或覆盖文本文件（覆盖前自动备份）。",
                parameters={
                    "path": "data/workspace 内的相对路径",
                    "content": "UTF-8 完整文件内容",
                    "mode": "create 或 overwrite",
                },
                execute=write_file,
                param_enums={"mode": ("create", "overwrite")},
                risk="write",
                parallel=False,
            ),
            ToolDefinition(
                name="remember_fact",
                label="记住事实",
                description="仅在用户明确要求记住信息时调用，将当前用户原话追加到 data/memory/facts.md（按需检索，不膨胀索引）。",
                parameters={},
                execute=remember_fact,
                risk="write",
                parallel=False,
                prompt_snippet="仅在用户明确要求记住信息时调用 remember_fact，不要用来记录推测或闲聊。",
            ),
            ToolDefinition(
                name="save_rule",
                label="保存规则",
                description="将用户要求遵守的行为规则保存到 data/memory/rules/。",
                parameters={"statement": "规则内容"},
                execute=save_rule,
                risk="write",
                parallel=False,
            ),
            ToolDefinition(
                name="get_runtime_status",
                label="运行状态",
                description=(
                    "只读查询当前脱敏运行时状态快照（激活模型、角色配置、执行模式、工作区路径、"
                    "主动值班与定时任务数、待看条数、记忆索引统计；绝不包含任何密钥或令牌）。"
                ),
                parameters={},
                execute=get_runtime_status,
                risk="read",
                parallel=True,
            ),
        ]

    # 按统一契约将全部 ToolDefinition 包装为纯净 Layer 2 Tool 值对象列表
    def build_tools(self, context: Mapping[str, object] | None = None) -> list[Tool]:
        del context
        ext_ctx = ToolExtensionContext(memory=self.memory, runtime_status=self._runtime_status)
        return [
            wrap_tool_definition(defn, ctx_factory=lambda: ext_ctx)
            for defn in self.definitions()
        ]
