"""内核内置工具提供方（记忆读写、工作区落盘与行为规则工具集，零反向依赖 memory.py）。"""
from __future__ import annotations

import inspect
import json
from collections.abc import Awaitable, Callable, Mapping
from datetime import date
from typing import Any

from personal_assistant.agent.tools import Tool, ToolExecutionResult, ToolsetProvider
from personal_assistant.assistant.attachments import (
    OutboundFileCollector,
    resolve_workspace_outbound_file,
)
from personal_assistant.assistant.schedule_store import ScheduleStore, format_jobs_list
from personal_assistant.assistant.watch_store import WatchStore, WatchStoreError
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


# 故障开放派发可选变更回调（支持同步/异步，普通异常不影响已落盘数据，绝不吞 CancelledError）
async def _dispatch_change_callback(
    callback: Callable[[str, str], None | Awaitable[None]] | None,
    chat_id: str,
    detail: str,
) -> None:
    if callback is None:
        return
    try:
        res = callback(chat_id, detail)
        if inspect.isawaitable(res):
            await res
    except Exception:  # noqa: BLE001
        return


# 预处理 manage_watch 参数：规范化 action/once 布尔枚举与可选字符串参数，空 once 自动忽略以走默认值
def _prepare_manage_watch_args(raw: Mapping[str, object]) -> Mapping[str, object]:
    cleaned = dict(raw)
    if isinstance(cleaned.get("action"), str):
        cleaned["action"] = str(cleaned["action"]).strip().lower()
    for key in ("item", "until", "at"):
        if key in cleaned and cleaned[key] is None:
            cleaned.pop(key, None)
        elif key in ("until", "at") and isinstance(cleaned.get(key), str):
            cleaned[key] = str(cleaned[key]).strip()
    if "once" in cleaned:
        val = cleaned["once"]
        if val is None:
            cleaned.pop("once", None)
        elif isinstance(val, bool):
            cleaned["once"] = "true" if val else "false"
        elif isinstance(val, str):
            norm = val.strip().lower()
            if not norm:
                cleaned.pop("once", None)
            else:
                cleaned["once"] = norm
    return cleaned


# 预处理 manage_notes / manage_feeds 参数：规范化 action 大小写并剔除可选 None 字段
def _prepare_watch_action_args(raw: Mapping[str, object]) -> Mapping[str, object]:
    cleaned = dict(raw)
    if isinstance(cleaned.get("action"), str):
        cleaned["action"] = str(cleaned["action"]).strip().lower()
    for key in ("note", "name", "url"):
        if key in cleaned and cleaned[key] is None:
            cleaned.pop(key, None)
        elif key in ("name", "url") and isinstance(cleaned.get(key), str):
            cleaned[key] = str(cleaned[key]).strip()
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
    # 绑定当前实例的 MemoryStore、可选脱敏运行时状态快照回调及规则变更刷新回调
    def __init__(
        self,
        memory: Any,
        *,
        runtime_status: Callable[[], Mapping[str, object] | Awaitable[Mapping[str, object]]] | None = None,
        on_rules_changed: Callable[[], None] | None = None,
    ) -> None:
        self.memory = memory
        self._runtime_status = runtime_status
        self._on_rules_changed = on_rules_changed

    # 故障开放派发规则变更同步回调（普通异常绝不影响已落盘的行为规则文件）
    def _notify_rules_changed(self) -> None:
        callback = self._on_rules_changed
        if callback is None:
            return
        try:
            callback()
        except Exception:  # noqa: BLE001
            return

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
            turn_tag: str | None = None,
            ctx: ToolExtensionContext,
        ) -> str:
            return ctx.memory.search_markdown(query, root=root, today=parse_iso_date(today), turn_tag=turn_tag)

        # 适配 read_markdown 工具：支持 start_line/end_line（1-based）与 offset/limit（0-based + N→ 行号）两种分页模式
        def read_markdown(
            path: str,
            start_line: str | None = None,
            end_line: str | None = None,
            offset: str | None = None,
            limit: str | None = None,
            *,
            turn_tag: str | None = None,
            ctx: ToolExtensionContext,
        ) -> str | ToolExecutionResult:
            start = _parse_optional_int(start_line, "start_line 和 end_line")
            end = _parse_optional_int(end_line, "start_line 和 end_line")
            off = _parse_optional_int(offset, "offset")
            lim = _parse_optional_int(limit, "limit")
            try:
                return ctx.memory.read_markdown(path, start, end, offset=off, limit=lim, turn_tag=turn_tag)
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

        # 适配 save_rule 工具：新增、替换或删除 data/memory/rules/ 中的用户偏好与人设规则（防污染由 before_tool_call 统一拦截）
        def save_rule(
            statement: str = "",
            replace_file: str = "",
            *,
            ctx: ToolExtensionContext,
        ) -> str | ToolExecutionResult:
            clean_stmt = " ".join(str(statement or "").split())
            clean_replace = str(replace_file or "").strip()
            try:
                if not clean_stmt:
                    if not clean_replace:
                        raise ValueError("规则内容不能为空（如需删除已有规则，请填写 replace_file）。")
                    deleted = ctx.memory.delete_rule(clean_replace, source="agent")
                    self._notify_rules_changed()
                    return f"已删除行为规则：data/memory/rules/{deleted.name}"
                path = ctx.memory.save_rule(
                    clean_stmt,
                    source="agent",
                    replace_file=clean_replace or None,
                )
            except ValueError as error:
                return ToolExecutionResult(content=f"错误：{error}", is_error=True)
            self._notify_rules_changed()
            if clean_replace:
                return f"已更新行为规则：data/memory/rules/{path.name}"
            return f"已保存行为规则：data/memory/rules/{path.name}"

        # 适配 get_runtime_status 工具：只读返回脱敏运行时状态快照 JSON（兼容同步/异步快照提供方，绝不泄漏任何密钥或令牌）
        async def get_runtime_status(
            *,
            ctx: ToolExtensionContext,
        ) -> str | ToolExecutionResult:
            if ctx.runtime_status is None:
                return ToolExecutionResult(
                    content="错误：当前运行上下文未绑定运行时状态快照提供方。",
                    is_error=True,
                )
            raw_snapshot = ctx.runtime_status()
            snapshot = await raw_snapshot if inspect.isawaitable(raw_snapshot) else raw_snapshot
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
                description=(
                    "新增、替换或删除 data/memory/rules/ 中的用户称呼/人设/沟通偏好规则。"
                    "修改已有规则时同时传 statement 与 replace_file；删除已有规则时留空 statement 并传 replace_file。"
                ),
                parameters={
                    "statement": "规则内容；删除已有规则时传空字符串并配合 replace_file",
                    "replace_file": "可选：要替换或删除的旧规则路径或文件名（见系统提示中的 data/memory/rules/*.md）",
                },
                execute=save_rule,
                required=(),
                risk="write",
                parallel=False,
                allow_empty_params=frozenset({"statement", "replace_file"}),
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
        ]

    # 按统一契约将全部 ToolDefinition 包装为纯净 Layer 2 Tool 值对象列表
    def build_tools(self, context: Mapping[str, object] | None = None) -> list[Tool]:
        del context
        ext_ctx = ToolExtensionContext(memory=self.memory, runtime_status=self._runtime_status)
        return [
            wrap_tool_definition(defn, ctx_factory=lambda: ext_ctx)
            for defn in self.definitions()
        ]


# Layer 3 定时调度工具集提供方（与 MemoryToolsetProvider 同级，chat_id 由执行期 turn_ctx 注入防越权）
class SchedulerToolsetProvider(ToolsetProvider):
    # 绑定当前应用实例的 ScheduleStore 及可选任务变更回调（用于唤醒调度循环并广播 StateChanged）
    def __init__(
        self,
        store: ScheduleStore,
        *,
        on_jobs_changed: Callable[[str, str], None | Awaitable[None]] | None = None,
    ) -> None:
        self.store = store
        self._on_jobs_changed = on_jobs_changed

    # 绑定或替换任务列表变更通知回调（支持同步或异步）
    def set_on_jobs_changed(
        self,
        callback: Callable[[str, str], None | Awaitable[None]] | None,
    ) -> None:
        self._on_jobs_changed = callback

    # 故障开放派发任务变更通知（普通异常绝不影响已落盘任务，绝不吞 CancelledError）
    async def _notify_jobs_changed(self, chat_id: str, detail: str) -> None:
        await _dispatch_change_callback(self._on_jobs_changed, chat_id, detail)

    # 产出 schedule_job / list_jobs / cancel_job 三个完整 Layer 3 ToolDefinition
    def definitions(self) -> list[ToolDefinition]:
        store = self.store

        # 创建一次性或周期性提醒（notify）或后台任务（run），自动绑定当前会话 chat_id
        async def schedule_job(
            kind: str,
            schedule_type: str,
            spec: str,
            payload: str,
            *,
            chat_id: str = "default",
        ) -> str | ToolExecutionResult:
            try:
                job = store.add_job(
                    chat_id=chat_id,
                    kind=kind,
                    schedule_type=schedule_type,
                    spec=spec,
                    payload=payload,
                )
            except ValueError as exc:
                return ToolExecutionResult(content=f"错误：{exc}", is_error=True)
            await self._notify_jobs_changed(chat_id, f"schedule_job:{job.job_id}")
            next_short = job.next_run_at[:16].replace("T", " ")
            return (
                f"已创建定时任务 `{job.job_id}`（类型：{job.kind}，规则：{job.schedule_type} `{job.spec}`，"
                f"下次触发：{next_short}，内容：{job.payload}）。"
            )

        # 查看当前会话生效中（或全部）的定时任务列表
        def list_jobs(include_inactive: str = "false", *, chat_id: str = "default") -> str:
            show_all = str(include_inactive or "").strip().lower() in {"true", "1", "yes"}
            return format_jobs_list(
                store.list_jobs(chat_id=chat_id, active_only=not show_all),
                include_inactive=show_all,
            )

        # 取消属于当前会话的指定定时任务
        async def cancel_job(job_id: str, *, chat_id: str = "default") -> str | ToolExecutionResult:
            try:
                cancelled = store.cancel_job(job_id, chat_id=chat_id)
            except ValueError as exc:
                return ToolExecutionResult(content=f"错误：{exc}", is_error=True)
            await self._notify_jobs_changed(chat_id, f"cancel_job:{cancelled.job_id}")
            return f"已取消定时任务 `{cancelled.job_id}`（原内容：{cancelled.payload}）。"

        return [
            ToolDefinition(
                name="schedule_job",
                label="创建定时任务",
                description="为用户安排一次性或周期性提醒（notify，到点直接推送原文）或后台任务（run，到点在后台查核并按需推送）。",
                parameters={
                    "kind": "任务类型：notify（原文提醒）或 run（后台执行一轮任务）",
                    "schedule_type": "周期类型：once / daily / weekly / interval",
                    "spec": "时间规则：once 填 'YYYY-MM-DD HH:MM'；daily 填 'HH:MM'；weekly 填 'fri 17:00' 或 '周五 17:00'；interval 填 '30m' 或 '2h'（>=5m）",
                    "payload": "notify 填要推送的提醒正文；run 填到点要执行的后台任务说明",
                },
                param_enums={
                    "kind": ("notify", "run"),
                    "schedule_type": ("once", "daily", "weekly", "interval"),
                },
                required=("kind", "schedule_type", "spec", "payload"),
                execute=schedule_job,
                risk="write",
                parallel=False,
                prompt_snippet="用户要求在未来某时刻提醒或定期执行某任务时，调用 schedule_job（简单提醒选 notify，需查资料/整理再决定是否通知选 run）。",
            ),
            ToolDefinition(
                name="list_jobs",
                label="查看定时任务",
                description="列出当前会话已安排的定时提醒与周期任务。",
                parameters={"include_inactive": "是否包含已完成或已取消的历史任务：true 或 false（默认 false）"},
                param_enums={"include_inactive": ("true", "false")},
                required=(),
                execute=list_jobs,
                risk="read",
                parallel=True,
            ),
            ToolDefinition(
                name="cancel_job",
                label="取消定时任务",
                description="按 job_id 取消当前会话的一条生效中定时任务。",
                parameters={"job_id": "要取消的任务编号，如 job-a1b2c3d4（可先调用 list_jobs 查询）"},
                required=("job_id",),
                execute=cancel_job,
                risk="write",
                parallel=False,
            ),
        ]

    # 适配全部定时任务定义为纯净 Layer 2 Tool 列表
    def build_tools(self, *, context: Mapping[str, object] | None = None) -> list[Tool]:
        del context
        return [wrap_tool_definition(defn) for defn in self.definitions()]


# Layer 3 主动值班与订阅管理工具集提供方（manage_watch / manage_notes / manage_feeds，写入变更自动广播 watch 失效事件）
class WatchToolsetProvider(ToolsetProvider):
    # 绑定当前应用实例的 WatchStore 及可选值班状态变更回调（用于广播 StateChanged(scope="watch")）
    def __init__(
        self,
        store: WatchStore,
        *,
        on_watch_changed: Callable[[str, str], None | Awaitable[None]] | None = None,
    ) -> None:
        self.store = store
        self._on_watch_changed = on_watch_changed

    # 绑定或替换值班工作区变更通知回调（支持同步或异步）
    def set_on_watch_changed(
        self,
        callback: Callable[[str, str], None | Awaitable[None]] | None,
    ) -> None:
        self._on_watch_changed = callback

    # 故障开放派发值班状态变更通知（普通异常绝不影响已落盘文件，绝不吞 CancelledError）
    async def _notify_watch_changed(self, chat_id: str, detail: str) -> None:
        await _dispatch_change_callback(self._on_watch_changed, chat_id, detail)

    # 产出 manage_watch / manage_notes / manage_feeds 三个完整 Layer 3 ToolDefinition
    def definitions(self) -> list[ToolDefinition]:
        store = self.store

        # 管理 WATCH.md 嘱托清单：支持 list 查看、add 新增（含 until/at/once）、remove 按编号或唯一关键词删除
        async def manage_watch(
            action: str,
            item: str = "",
            until: str = "",
            at: str = "",
            once: str | bool = "false",
            *,
            chat_id: str = "default",
        ) -> str | ToolExecutionResult:
            act = str(action or "").strip().lower()
            try:
                if act == "list":
                    items = store.list_watch_items()
                    if not items:
                        return "当前嘱托清单（WATCH.md）为空。"
                    lines = [f"{idx}. {entry}" for idx, entry in enumerate(items, 1)]
                    return "当前嘱托清单（WATCH.md）：\n" + "\n".join(lines)
                if act == "add":
                    if isinstance(once, bool):
                        is_once = once
                    else:
                        norm_once = str(once or "false").strip().lower()
                        if norm_once not in {"true", "false"}:
                            raise ValueError("once 只能是 true 或 false。")
                        is_once = norm_once == "true"
                    before = store.read_watch_instructions()
                    line = store.add_watch_item(item, until=until, at=at, once=is_once)
                    after = store.read_watch_instructions()
                    if after != before:
                        await self._notify_watch_changed(chat_id, "manage_watch:add")
                        return f"已添加嘱托：{line}"
                    return f"嘱托已存在（未重复添加）：{line}"
                if act == "remove":
                    removed = store.remove_watch_item(item)
                    await self._notify_watch_changed(chat_id, "manage_watch:remove")
                    return f"已删除嘱托：{removed}"
                raise ValueError(f"不支持的 action：{action!r}（仅允许 list / add / remove）。")
            except (ValueError, WatchStoreError) as exc:
                return ToolExecutionResult(content=f"错误：{exc}", is_error=True)

        # 管理 notes.md 值班便签：支持 list 查看、add 记录、remove 按编号或唯一关键词删除、clear 清空
        async def manage_notes(
            action: str,
            note: str = "",
            *,
            chat_id: str = "default",
        ) -> str | ToolExecutionResult:
            act = str(action or "").strip().lower()
            try:
                if act == "list":
                    notes = store.list_notes()
                    if not notes:
                        return "当前值班便签（notes.md）为空。"
                    lines = [f"{idx}. {entry}" for idx, entry in enumerate(notes, 1)]
                    return "当前值班便签（notes.md）：\n" + "\n".join(lines)
                if act == "add":
                    before = store.read_notes()
                    line = store.add_note(note)
                    after = store.read_notes()
                    if after != before:
                        await self._notify_watch_changed(chat_id, "manage_notes:add")
                        return f"已记录值班便签：{line}"
                    return f"值班便签已存在（未重复添加）：{line}"
                if act == "remove":
                    removed = store.remove_note(note)
                    await self._notify_watch_changed(chat_id, "manage_notes:remove")
                    return f"已删除值班便签：{removed}"
                if act == "clear":
                    cleared = store.clear_notes()
                    if cleared > 0:
                        await self._notify_watch_changed(chat_id, "manage_notes:clear")
                    return f"已清空值班便签（共移除 {cleared} 条）。"
                raise ValueError(f"不支持的 action：{action!r}（仅允许 list / add / remove / clear）。")
            except (ValueError, WatchStoreError) as exc:
                return ToolExecutionResult(content=f"错误：{exc}", is_error=True)

        # 管理 sources/feeds.json RSS/Atom 订阅源：支持 list 查看、add 新增公开源（防 SSRF/凭据）、remove 按名称或 URL 移除
        async def manage_feeds(
            action: str,
            name: str = "",
            url: str = "",
            *,
            chat_id: str = "default",
        ) -> str | ToolExecutionResult:
            act = str(action or "").strip().lower()
            try:
                if act == "list":
                    feeds = store.list_feeds()
                    if not feeds:
                        return "当前未配置 RSS/Atom 订阅源（sources/feeds.json）。"
                    lines = [
                        f"{idx}. {feed.name} — {feed.url}" + ("（已禁用）" if not feed.enabled else "")
                        for idx, feed in enumerate(feeds, 1)
                    ]
                    return "当前 RSS/Atom 订阅源：\n" + "\n".join(lines)
                if act == "add":
                    added = store.add_feed(name, url)
                    await self._notify_watch_changed(chat_id, f"manage_feeds:add:{added.name}")
                    return f"已添加 RSS 订阅源：`{added.name}` ({added.url})"
                if act == "remove":
                    target = str(name or "").strip() or str(url or "").strip()
                    if not target:
                        raise ValueError("remove 操作必须提供订阅源名称 name 或地址 url。")
                    removed = store.remove_feed(target)
                    await self._notify_watch_changed(chat_id, f"manage_feeds:remove:{removed.name}")
                    return f"已删除 RSS 订阅源：`{removed.name}` ({removed.url})"
                raise ValueError(f"不支持的 action：{action!r}（仅允许 list / add / remove）。")
            except (ValueError, WatchStoreError) as exc:
                return ToolExecutionResult(content=f"错误：{exc}", is_error=True)

        return [
            ToolDefinition(
                name="manage_watch",
                label="管理嘱托清单",
                description=(
                    "查看、新增或删除 data/workspace/watch/WATCH.md 中的主动值班嘱托"
                    "（支持 until 有效期、at 定时触发与 once 一次性触发后自动归档）。"
                ),
                parameters={
                    "action": "操作类型：list（查看）/ add（新增）/ remove（删除）",
                    "item": "add 时填单行嘱托正文；remove 时填 1-based 编号或唯一关键词；list 时留空",
                    "until": "可选（仅 add）：有效期截止自然日 YYYY-MM-DD",
                    "at": "可选（仅 add）：定时触发时刻 YYYY-MM-DD HH:MM 或 YYYY-MM-DD（默认当日 09:00 北京时间）",
                    "once": "可选（仅 add）：是否为一次性触发后自动归档的嘱托，true 或 false（默认 false）",
                },
                param_enums={
                    "action": ("list", "add", "remove"),
                    "once": ("true", "false"),
                },
                required=("action",),
                execute=manage_watch,
                risk="write",
                parallel=False,
                prepare_arguments=_prepare_manage_watch_args,
                allow_empty_params=frozenset({"item", "until", "at", "once"}),
                prompt_snippet="用户要设定、查看或删除长期关注事项或定时嘱托（WATCH.md）时，调用 manage_watch。",
            ),
            ToolDefinition(
                name="manage_notes",
                label="管理值班便签",
                description="查看、新增、删除或清空 data/workspace/watch/notes.md 中的轻量值班便签（主对话每轮自动看到紧凑摘要）。",
                parameters={
                    "action": "操作类型：list（查看）/ add（新增）/ remove（删除）/ clear（清空）",
                    "note": "add 时填单行便签正文；remove 时填 1-based 编号或唯一关键词；list/clear 时留空",
                },
                param_enums={"action": ("list", "add", "remove", "clear")},
                required=("action",),
                execute=manage_notes,
                risk="write",
                parallel=False,
                prepare_arguments=_prepare_watch_action_args,
                allow_empty_params=frozenset({"note"}),
                prompt_snippet="需要记下、查看或清理跨值班与主对话共享的临时进展/便签（notes.md）时，调用 manage_notes。",
            ),
            ToolDefinition(
                name="manage_feeds",
                label="管理订阅源",
                description="查看、新增或删除 data/workspace/watch/sources/feeds.json 中的公开 http/https RSS/Atom 订阅源。",
                parameters={
                    "action": "操作类型：list（查看）/ add（新增）/ remove（删除）",
                    "name": "add 时必填的订阅源名称；remove 时可填名称或 URL；list 时留空",
                    "url": "add 时必填的公开 http/https 订阅地址；remove 时若未填 name 可填此项；list 时留空",
                },
                param_enums={"action": ("list", "add", "remove")},
                required=("action",),
                execute=manage_feeds,
                risk="write",
                parallel=False,
                prepare_arguments=_prepare_watch_action_args,
                allow_empty_params=frozenset({"name", "url"}),
                prompt_snippet="用户要订阅、查看或取消 RSS/Atom 外部信息源时，调用 manage_feeds。",
            ),
        ]

    # 适配全部值班与订阅管理定义为纯净 Layer 2 Tool 列表
    def build_tools(self, *, context: Mapping[str, object] | None = None) -> list[Tool]:
        del context
        return [wrap_tool_definition(defn) for defn in self.definitions()]
