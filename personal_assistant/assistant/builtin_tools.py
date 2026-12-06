"""内核内置工具提供方（记忆读写、工作区落盘与行为规则工具集，零反向依赖 memory.py）。"""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from datetime import date
from typing import Any

from personal_assistant.agent.tools import Tool, ToolExecutionResult, ToolsetProvider
from personal_assistant.assistant.attachments import (
    MAX_VISION_IMAGE_BYTES,
    OutboundFileCollector,
    TurnImageCollector,
    load_workspace_image,
    resolve_workspace_outbound_file,
)
from personal_assistant.shared.primitives import parse_iso_date
from personal_assistant.assistant.tool_definitions import (
    ToolDefinition,
    ToolExtensionContext,
    wrap_tool_definition,
)


# 预处理 read_markdown 参数：剥离空白并将整数形式浮点行号/偏移/条数规范化为字符串
def _prepare_read_markdown_args(raw: Mapping[str, object]) -> Mapping[str, object]:
    cleaned = dict(raw)
    for key in ("path", "start_line", "end_line", "offset", "limit"):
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


# 预处理 edit_file 参数：规范化路径空白与 replace_all 布尔取值为枚举字符串
def _prepare_edit_file_args(raw: Mapping[str, object]) -> Mapping[str, object]:
    cleaned = dict(raw)
    if isinstance(cleaned.get("path"), str):
        cleaned["path"] = str(cleaned["path"]).strip()
    if "replace_all" in cleaned and cleaned["replace_all"] is not None:
        val = cleaned["replace_all"]
        if isinstance(val, bool):
            cleaned["replace_all"] = "true" if val else "false"
        elif isinstance(val, str):
            cleaned["replace_all"] = val.strip().lower()
    return cleaned


# 解析工具入参中的可选整数字符串（显式拒绝布尔值与非整数文本）
def _parse_optional_int(raw: object, label: str) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ValueError(f"{label} 必须是整数。")
    try:
        return int(str(raw))
    except (ValueError, TypeError) as error:
        raise ValueError(f"{label} 必须是整数。") from error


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

        # 适配 read_markdown 工具：支持 start_line/end_line（1-based）与 offset/limit（0-based + N→ 行号）两种分页模式
        def read_markdown(
            path: str,
            start_line: str | None = None,
            end_line: str | None = None,
            offset: str | None = None,
            limit: str | None = None,
            *,
            ctx: ToolExtensionContext,
        ) -> str | ToolExecutionResult:
            start = _parse_optional_int(start_line, "start_line 和 end_line")
            end = _parse_optional_int(end_line, "start_line 和 end_line")
            off = _parse_optional_int(offset, "offset")
            lim = _parse_optional_int(limit, "limit")
            try:
                return ctx.memory.read_markdown(path, start, end, offset=off, limit=lim)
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

        # 适配 edit_file 工具：在 data/workspace 内精确替换已有文件片段（支持 replace_all 与空串删除）
        def edit_file(
            path: str,
            old_text: str,
            new_text: str,
            replace_all: str | bool = "false",
            *,
            ctx: ToolExtensionContext,
        ) -> str | ToolExecutionResult:
            if isinstance(replace_all, bool):
                do_all = replace_all
            else:
                norm = str(replace_all or "false").strip().lower()
                if norm not in {"true", "false"}:
                    return ToolExecutionResult(
                        content="错误：replace_all 只能是 true 或 false。",
                        is_error=True,
                    )
                do_all = norm == "true"
            try:
                rel_path, count = ctx.memory.edit_workspace_file(
                    path, old_text, new_text, replace_all=do_all
                )
            except ValueError as error:
                return ToolExecutionResult(content=f"错误：{error}", is_error=True)
            return f"已编辑：{rel_path}（替换 {count} 处）"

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

        # 适配 send_file 工具：严格校验工作区普通文件并加入当前回合独立出站队列（无回传渠道时仍校验并返回提示）
        def send_file(
            path: str,
            caption: str = "",
            *,
            outbound_collector: OutboundFileCollector | None = None,
            ctx: ToolExtensionContext,
        ) -> str | ToolExecutionResult:
            try:
                outbound = resolve_workspace_outbound_file(
                    ctx.memory.workspace_dir,
                    path,
                    caption=caption,
                    data_root=ctx.memory.data_root,
                )
            except ValueError as error:
                return ToolExecutionResult(content=f"错误：{error}", is_error=True)

            if outbound_collector is None:
                return ToolExecutionResult(
                    content=(
                        f"已校验工作区文件：data/workspace/{outbound.rel_path}"
                        f"（{outbound.filename}，{outbound.size_bytes} 字节）；"
                        "当前运行上下文未挂载附件回传渠道，文件已保留在工作区。"
                    ),
                    is_error=False,
                    details={"file": outbound.to_dict(), "queued": False},
                )
            try:
                idx = outbound_collector.add(outbound)
            except ValueError as error:
                return ToolExecutionResult(content=f"错误：{error}", is_error=True)
            return ToolExecutionResult(
                content=(
                    f"已加入本轮待发文件队列（第 {idx} 个）：data/workspace/{outbound.rel_path}"
                    f"（{outbound.filename}，{outbound.size_bytes} 字节），回合结束后将自动发回用户。"
                ),
                is_error=False,
                details={"file": outbound.to_dict(), "queued": True},
            )

        # 适配 inspect_image 工具：按工作区安全边界与魔数校验加载单张图片并注入本轮视觉上下文
        def inspect_image(
            path: str,
            *,
            image_collector: TurnImageCollector | None = None,
            vision_enabled: bool = True,
            ctx: ToolExtensionContext,
        ) -> str | ToolExecutionResult:
            if not vision_enabled:
                return ToolExecutionResult(
                    content=(
                        "错误：当前模型不支持多模态图片直传，无法直接查看图片像素；"
                        "可使用脚本或 run_command 读取图片信息，或切换支持视觉的模型。"
                    ),
                    is_error=True,
                )
            try:
                image = load_workspace_image(
                    ctx.memory.workspace_dir,
                    path,
                    max_bytes=MAX_VISION_IMAGE_BYTES,
                    data_root=ctx.memory.data_root,
                    require_uploads_prefix=False,
                )
            except ValueError as error:
                return ToolExecutionResult(content=f"错误：{error}", is_error=True)

            norm_rel = "/".join(
                seg
                for seg in path.strip().replace("\\", "/").split("/")
                if seg and seg != "."
            )
            if norm_rel.lower().startswith("data/workspace/"):
                norm_rel = norm_rel[len("data/workspace/") :]

            if image_collector is None:
                return ToolExecutionResult(
                    content=(
                        f"已校验工作区图片：data/workspace/{norm_rel}"
                        f"（{image.media_type}，{image.decoded_size_bytes} 字节）；"
                        "当前运行上下文未挂载多模态图片注入通道。"
                    ),
                    is_error=False,
                    details={
                        "rel_path": norm_rel,
                        "media_type": image.media_type,
                        "size_bytes": image.decoded_size_bytes,
                        "injected": False,
                    },
                )
            try:
                idx = image_collector.add(norm_rel, image)
            except ValueError as error:
                return ToolExecutionResult(content=f"错误：{error}", is_error=True)
            return ToolExecutionResult(
                content=(
                    f"已安全加载工作区图片（第 {idx} 张）：data/workspace/{norm_rel}"
                    f"（{image.media_type}，{image.decoded_size_bytes} 字节），"
                    "图片已附带在下一步上下文中供直接查看。"
                ),
                is_error=False,
                details={
                    "rel_path": norm_rel,
                    "media_type": image.media_type,
                    "size_bytes": image.decoded_size_bytes,
                    "injected": True,
                },
            )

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
                description=(
                    "按路径和行号分页读取允许目录内的 Markdown/文本文件（流式读取大文件，支持 start_line/end_line "
                    "或 Akashic 风格 0-based offset/limit 并输出 '     N→内容' 行号，便于配合 edit_file 精确编辑）。"
                ),
                parameters={
                    "path": "相对路径，如 data/memory/MEMORY.md 或 data/workspace/note.md",
                    "start_line": "起始行号（从1开始，默认 1；不可与 offset/limit 混用）",
                    "end_line": "结束行号（默认 120；不可与 offset/limit 混用）",
                    "offset": "可选：0-based 起始行偏移（如 0 表示第 1 行），使用后输出 '     N→内容' 行号格式",
                    "limit": "可选：配合 offset 读取的行数上限（1..400，默认 120）",
                },
                execute=read_markdown,
                risk="read",
                parallel=True,
                prepare_arguments=_prepare_read_markdown_args,
            ),
            ToolDefinition(
                name="write_file",
                label="写入工作区",
                description="在 data/workspace 目录内创建或覆盖文本文件（覆盖前自动备份；修改已有文件优先用 edit_file）。",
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
                name="edit_file",
                label="精确编辑文件",
                description=(
                    "在 data/workspace 目录内将已有文本文件中的 old_text 精确替换为 new_text（修改前自动备份）。"
                    "old_text 必须与原文完全一致且不含 read_markdown 的行号前缀；"
                    "默认要求唯一匹配（出现多处会报错并告知次数，批量替换请设 replace_all=true）。"
                ),
                parameters={
                    "path": "data/workspace 内的相对路径",
                    "old_text": "要查找并替换的原始文本（必须非空且与原文完全一致，不含行号前缀）",
                    "new_text": "替换后的新文本（可为空字符串以删除目标片段）",
                    "replace_all": "是否替换全部匹配项：true 或 false（默认 false）",
                },
                execute=edit_file,
                param_enums={"replace_all": ("true", "false")},
                required=("path", "old_text", "new_text"),
                risk="write",
                parallel=False,
                prepare_arguments=_prepare_edit_file_args,
                allow_empty_params=frozenset({"new_text"}),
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
            ToolDefinition(
                name="send_file",
                label="发送文件",
                description=(
                    "将 data/workspace 目录内已存在的普通文件（如生成的报告、图表、代码或导出结果）"
                    "发回给当前对话用户（Telegram 自动发送图片/文档，网页端展示安全下载卡片）。"
                ),
                parameters={
                    "path": "data/workspace 内的相对文件路径（如 reports/summary.md 或 data/workspace/chart.png）",
                    "caption": "可选：附带给用户的简短说明文字",
                },
                execute=send_file,
                required=("path",),
                risk="write",
                parallel=False,
                allow_empty_params=frozenset({"caption"}),
            ),
            ToolDefinition(
                name="inspect_image",
                label="查看图片",
                description=(
                    "只读校验并加载 data/workspace 目录内的真实图片文件（PNG/JPEG/WEBP/GIF，<= 5 MiB）"
                    "到当前回合多模态视觉上下文，便于直接查看沙箱生成的图表或早期工作区截图。"
                ),
                parameters={
                    "path": "data/workspace 内的相对图片路径（如 charts/plot.png 或 data/workspace/uploads/...）",
                },
                execute=inspect_image,
                required=("path",),
                risk="read",
                parallel=False,
                prompt_snippet=(
                    "需要查看工作区中已存在或刚生成的图片（PNG/JPEG/WEBP/GIF）时，"
                    "可调用 inspect_image 将图片直接加载到当前视觉上下文。"
                ),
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
