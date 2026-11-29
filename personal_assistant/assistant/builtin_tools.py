"""内核内置工具提供方（记忆读写、工作区落盘与行为规则工具集，零反向依赖 memory.py）。"""
from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from typing import Any

from personal_assistant.agent.tools import Tool, ToolExecutionResult, ToolsetProvider
from personal_assistant.assistant.common import parse_iso_date
from personal_assistant.assistant.tool_definitions import (
    ToolDefinition,
    ToolExtensionContext,
    wrap_tool_definition,
)


# 预处理 read_markdown 参数：剥离空白并将数字（含整数形式浮点）行号规范化为字符串
def _prepare_read_markdown_args(raw: Mapping[str, object]) -> Mapping[str, object]:
    cleaned = dict(raw)
    for key in ("path", "start_line", "end_line"):
        if key not in cleaned or cleaned[key] is None:
            continue
        val = cleaned[key]
        if isinstance(val, bool):
            continue
        if isinstance(val, int):
            cleaned[key] = str(val)
        elif isinstance(val, float) and val.is_integer():
            cleaned[key] = str(int(val))
        elif isinstance(val, str):
            stripped = val.strip()
            if stripped:
                cleaned[key] = stripped
    return cleaned


# 记忆与文件内核工具集提供方（ToolsetProvider 子类）：以 ToolDefinition 为单一真相源构建 6 个内置工具
class MemoryToolsetProvider(ToolsetProvider):
    # 绑定当前实例的 MemoryStore
    def __init__(self, memory: Any) -> None:
        self.memory = memory

    # 产出 6 个内核工具的完整 Layer 3 ToolDefinition 声明（含展示标签、参数预处理与静态指引）
    def definitions(self, context: Mapping[str, object] | None = None) -> list[ToolDefinition]:
        del context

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

        # 适配 read_markdown 工具：校验整数行号并在越界时返回包含总行数提示的结构化错误结果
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
                output = ctx.memory.read_markdown(path, start, end)
            except ValueError as error:
                return ToolExecutionResult(content=f"错误：{error}", is_error=True)
            if isinstance(output, str) and "没有第 " in output and "共 " in output:
                return ToolExecutionResult(
                    content=f"错误：{output} 请使用 1 到文件总行数之间的有效行号范围重试。",
                    is_error=True,
                )
            return output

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

        # 适配 save_rule 工具：阻断已接触外部不可信网络工具的污染轮，其余直接落盘到 data/memory/rules/
        def save_rule(
            statement: str,
            *,
            untrusted_tool_seen: bool = False,
            ctx: ToolExtensionContext,
        ) -> str:
            if untrusted_tool_seen:
                raise PermissionError("安全拦截：本轮已读取外部网页或搜索结果，禁止自动写入全局行为规则。")
            path = ctx.memory.save_rule(statement, source="agent")
            return f"已保存行为规则：data/memory/rules/{path.name}"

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
        ]

    # 按统一契约将全部 ToolDefinition 包装为纯净 Layer 2 Tool 值对象列表
    def build_tools(self, context: Mapping[str, object] | None = None) -> list[Tool]:
        ext_ctx = ToolExtensionContext(
            memory=self.memory,
            data_root=getattr(self.memory, "data_root", None),
            extra=dict(context) if context else {},
        )
        return [
            wrap_tool_definition(defn, ctx_factory=lambda: ext_ctx)
            for defn in self.definitions(context)
        ]
