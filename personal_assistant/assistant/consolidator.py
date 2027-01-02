"""后台长期记忆沉淀写路径模块：全异步独立游标追踪原始对话，提炼主题记忆并原子落盘（不生成会话摘要）。"""
from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import date

from personal_assistant.agent.plugins import TaskEvent
from personal_assistant.ai import Context, ModelInvoker, NoopModelClient, TokenUsage, UserMessage
from personal_assistant.assistant.async_bg_runner import (
    AsyncBackgroundRunner,
    complete_via_stream,
)
from personal_assistant.assistant.common import (
    format_message_transcript,
    parse_json_object,
    select_threshold_batch,
    select_turn_aligned_batch,
)
from personal_assistant.assistant.db import StateStore
from personal_assistant.assistant.memory import MemoryStore
from personal_assistant.shared.primitives import (
    format_date_with_weekday,
    require_positive_int,
    today_shanghai,
)

MAX_TRACKED_SESSIONS = 256

CONSOLIDATION_SYSTEM_PROMPT = (
    "你是个人助手的后台记忆整理器。\n"
    "仅输出 JSON 对象：\n"
    "{\n"
    '  "memories": [\n'
    "    {\n"
    '      "topic": "小写英文、数字、连字符",\n'
    '      "title": "中文标题",\n'
    '      "index_summary": "一句简短索引说明（20字以内）",\n'
    '      "operations": [\n'
    '        {"op": "add", "text": "新增的明确事实/偏好/决定（可选填 until: YYYY-MM-DD）"},\n'
    '        {"op": "merge", "old": "已有记忆中需补充维度的旧句关键词", "text": "追加合并的互补细节（程序保留旧正文，不覆盖）"},\n'
    '        {"op": "replace", "old": "已有记忆中被更新的旧句关键词", "new": "更新后的完整陈述"},\n'
    '        {"op": "remove", "old": "普通取消的旧句关键词"},\n'
    '        {"op": "forget", "old": "只在用户明确要求忘记时逐字复制快照完整正文，不带标记", "evidence": "完整用户原话"}\n'
    "      ]\n"
    "    }\n"
    "  ]\n"
    "}\n"
    "明确忘记用 forget，不用 remove。禁止恢复已遗忘内容。\n"
    "1. 严禁编造对话中未明确出现的信息；纯寒暄不要写入 memories（返回空数组 []）；优先完整记录用户自身的事实、决策、偏好及具体专有名词（人名、书名、作品、地点、数值）；助手给出的具体推荐或结论仅用一句话提炼关键实体与结论，不抄录长段通用科普或教程。\n"
    "2. 仅当同一属性/决策的旧值被新值推翻时（如修改端口、更换方案），用 op=replace 替换旧条目，且 new 只写当前最新有效状态，严禁括号附带或复述“从旧值改为/原方案已放弃”等废弃信息；同一活动/主题补充互补细节（如目标值与实际值、进球与助攻）优先用 op=merge 追加保留旧维度；新增的独立事件或累加记录一律用 op=add 保留；op=remove 直接删除作废条目，不另写“已取消”冗余句。\n"
    "3. 若 data/memory/facts.md 中已有带 (msg#...) 标记的原始记录对应本次整理内容，必须用 op=replace 原地规范化（或迁至其他主题后对 facts.md 执行 op=remove），绝不同时保留原始裸句与规范化副本。\n"
    "4. 条目开头的 [YYYY-MM-DD] 仅为记录日期；凡对话提及相对时间（如昨天、上周六、明天、下周三），均须结合【当前日期】换算为精确绝对日期（YYYY-MM-DD）写入正文，不要模糊成“某月初/某月”；仅对有明确未来截止日的临时日程/待办填写 until（YYYY-MM-DD），过往事件与永久偏好不要填 until。\n"
    "5. 严禁把助手自身当前的权限限制、命令白名单、工具缺失或拒绝对抗经历（如“坚持只叫某称呼/拒绝用户要求”）写入记忆；此类动态状态或旧自限/拒绝条目用 op=remove 清理。"
)


# 后台记忆沉淀写路径的触发阈值与批次策略配置
@dataclass(frozen=True)
class ConsolidationPolicy:
    max_unconsolidated_messages: int = 16
    max_unconsolidated_chars: int = 8000
    idle_seconds: float = 300.0
    min_idle_messages: int = 2
    keep_recent_messages: int = 2
    min_batch_messages: int = 4
    max_batch_messages: int = 24


# 单次记忆沉淀写路径完成后的结构化结果
@dataclass(frozen=True)
class ConsolidationResult:
    chat_id: str
    consolidated_messages: int
    consolidated_until_id: int
    saved_files: tuple[str, ...]
    source_raw_ids: tuple[int, ...] = ()
    trigger: str = "cap"

    # 转换为便于 /status 展示与日志记录的字典
    def to_dict(self) -> dict[str, object]:
        return {
            "chat_id": self.chat_id,
            "consolidated_messages": self.consolidated_messages,
            "consolidated_until_id": self.consolidated_until_id,
            "saved_files": list(self.saved_files),
            "source_raw_ids": list(self.source_raw_ids),
            "trigger": self.trigger,
        }


# 纯异步无锁记忆沉淀写路径核心（完全独立于上下文压缩读路径，仅追踪 consolidated_until_id，ContextVar 隔离并发用量）
class MemoryConsolidator:
    # 绑定异步状态存储、Markdown 记忆库、异步模型调用句柄、触发策略与可选逻辑时钟
    def __init__(
        self,
        state: StateStore,
        memory: MemoryStore,
        llm: ModelInvoker,
        *,
        policy: ConsolidationPolicy | None = None,
        today_fn: Callable[[], date] | None = None,
    ) -> None:
        self.state = state
        self.memory = memory
        self.state.project_text = memory.forgotten.mask
        self.llm = llm
        self.policy = policy or ConsolidationPolicy()
        self._today_fn = today_fn
        self._usage_var: ContextVar[TokenUsage | None] = ContextVar(
            f"memory_consolidator_usage_{id(self)}",
            default=None,
        )

    # 读取当前协程上下文最近一次沉淀调用记录的 TokenUsage（隔离热重载与并发会话沉淀）
    @property
    def last_usage(self) -> TokenUsage | None:
        value = self._usage_var.get()
        return value if isinstance(value, TokenUsage) else None

    # 裁剪批次末尾尚未被用户接话的主动推送，避免将主动消息与紧随其后的用户回复劈开
    @staticmethod
    def _trim_trailing_proactive(messages: list[dict[str, object]]) -> list[dict[str, object]]:
        last_chat_idx = -1
        for idx, msg in enumerate(messages):
            if msg.get("source", "chat") == "chat":
                last_chat_idx = idx
        if last_chat_idx < 0:
            return []
        return messages[: last_chat_idx + 1]

    # 异步读取未沉淀原始消息，剥离尾部未接话的主动推送后按强刷/空闲或阈值选出含真实用户对话的待沉淀批次
    async def select_batch(
        self,
        chat_id: str,
        *,
        force: bool = False,
        is_idle: bool = False,
    ) -> list[dict[str, object]] | None:
        raw_messages = await self.state.unconsolidated_messages(chat_id)
        if not raw_messages:
            return None
        messages = self._trim_trailing_proactive(raw_messages)
        if not messages or not any(msg.get("role") == "user" for msg in messages):
            return None

        if force or is_idle:
            if len(messages) < self.policy.min_idle_messages:
                return None
            eligible_end = len(messages)
            batch: list[dict[str, object]] | None = select_turn_aligned_batch(
                messages, eligible_end, self.policy.max_batch_messages
            )
        else:
            eligible_end = len(messages) - max(0, self.policy.keep_recent_messages)
            batch = select_threshold_batch(
                messages,
                max_messages=self.policy.max_unconsolidated_messages,
                max_chars=self.policy.max_unconsolidated_chars,
                keep_recent=self.policy.keep_recent_messages,
                min_batch=self.policy.min_batch_messages,
                max_batch=self.policy.max_batch_messages,
            )
        if not batch:
            return None

        trimmed = self._trim_trailing_proactive(batch)
        if any(msg.get("role") == "user" for msg in trimmed):
            return trimmed

        # 若可沉淀前缀内确实存在真实用户对话，仅因前置未接话主动消息超过 max_batch_messages 导致首窗未覆盖到用户，
        # 则丢弃过旧前置主动消息（仅保留紧邻首条用户消息的至多 2 条上下文）防止游标活锁
        eligible = messages[: max(0, eligible_end)]
        first_user_idx = next(
            (idx for idx, msg in enumerate(eligible) if msg.get("role") == "user"),
            None,
        )
        if first_user_idx is None:
            return None
        start_idx = max(0, first_user_idx - 2)
        shifted = select_turn_aligned_batch(
            eligible[start_idx:],
            len(eligible) - start_idx,
            self.policy.max_batch_messages,
        )
        final_batch = self._trim_trailing_proactive(shifted)
        if not final_batch or not any(msg.get("role") == "user" for msg in final_batch):
            return None
        return final_batch

    # 先校验全部目标再写文件。末条用户消息已有变化时，旧授权不能自动沿用。
    def _forget_targets(
        self, entries: list[object], batch: list[dict[str, object]], visible: set[tuple[str, str]],
    ) -> list[tuple[str, str, str]]:
        users = [str(msg["content"]).strip() for msg in batch if msg.get("role") == "user"]
        last = users[-1] if users else ""
        targets = []
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get("operations"), list):
                continue
            for op in entry["operations"]:
                if not isinstance(op, dict):
                    continue
                op_name = str(op.get("op") or "").strip().lower()
                if op_name == "remove" and self.memory.is_forget_request(last):
                    op_name = "forget"
                    op["evidence"] = last
                if op_name != "forget":
                    continue
                op["op"] = "forget"
                old = op.get("old")
                if not last or op.get("evidence") != last or not isinstance(old, str):
                    raise ValueError("遗忘需要最新用户明确要求的完整原话")
                target = self.memory.prepare_forget(str(entry.get("topic") or ""), old, visible, last)
                if target not in targets:
                    targets.append(target)
        return targets

    # 异步对指定会话执行一次完整沉淀：归档过期记忆、通过异步 stream() 读旧改旧消冲突并落盘，最后单调推进沉淀游标
    async def consolidate_once(
        self,
        chat_id: str,
        *,
        today: date | None = None,
        force: bool = False,
        is_idle: bool = False,
    ) -> ConsolidationResult | None:
        llm = self.llm
        self._usage_var.set(None)
        if isinstance(llm, NoopModelClient):
            return None
        batch = await self.select_batch(chat_id, force=force, is_idle=is_idle)
        if batch is None:
            return None
        ref_day = (
            today
            if today is not None
            else (self._today_fn() if self._today_fn is not None else today_shanghai())
        )

        # 沉淀前先零成本归档已过期的临时记忆，避免把过期条目再喂给模型
        self.memory.archive_expired_memories(today=ref_day)

        index_text = self.memory.read_memory_index() or "（暂无记忆索引）"
        visible: set[tuple[str, str]] = set()
        topic_snapshots = self.memory.read_topic_snapshots(visible=visible) or "（暂无已有主题记忆）"
        transcript = format_message_transcript(batch)
        user_payload = (
            f"【当前日期】{format_date_with_weekday(ref_day)}\n\n"
            f"【当前 MEMORY.md 索引】\n{index_text}\n\n"
            f"【已有主题记忆（用于识别冲突与 merge/replace/remove）】\n{topic_snapshots}\n\n"
            f"【待沉淀的原始对话（共 {len(batch)} 条）】\n{transcript}"
        )
        context = Context(
            system_prompt=CONSOLIDATION_SYSTEM_PROMPT,
            messages=(UserMessage(content=user_payload),),
        )

        reply_msg, usage = await complete_via_stream(llm, context)
        self._usage_var.set(usage)
        parsed = parse_json_object(reply_msg.text)

        raw_memories = parsed.get("memories")
        if not isinstance(raw_memories, list):
            raise ValueError("模型未返回有效的 memories 列表，取消推进沉淀游标。")

        batch_ids = sorted(
            msg["id"]
            for msg in batch
            if isinstance(msg.get("id"), int) and not isinstance(msg.get("id"), bool)
        )
        source_raw_ids = tuple(batch_ids)
        saved_files: list[str] = []
        applied_texts: list[str] = []
        targets = self._forget_targets(raw_memories, batch, visible)
        for target in targets:
            path = self.memory.forget(*target)
            if path not in saved_files:
                saved_files.append(path)
        for entry in raw_memories:
            if not isinstance(entry, dict):
                continue
            topic = str(entry.get("topic") or "").strip()
            title = str(entry.get("title") or topic).strip()
            index_summary = str(entry.get("index_summary") or "").strip()
            if not topic:
                continue

            raw_ops = entry.get("operations")
            if not isinstance(raw_ops, list):
                continue
            ops = [
                op for op in raw_ops
                if isinstance(op, dict) and str(op.get("op") or "").strip().lower() != "forget"
            ]
            if not ops:
                continue
            try:
                saved = self.memory.apply_memory_operations(
                    topic,
                    title,
                    index_summary,
                    ops,
                    today=ref_day,
                    applied_texts=applied_texts,
                    source_raw_ids=source_raw_ids,
                )
            except ValueError:
                continue
            if saved and saved not in saved_files:
                saved_files.append(saved)

        # 兜底清理 facts.md 中已被本次沉淀实际落盘吸收的原始 (msg#...) 幽灵行，避免临时事实漏过期
        if applied_texts:
            self.memory.prune_consolidated_raw_facts(set(batch_ids), applied_texts)

        # 只有长期记忆解析与写盘均成功后，才单调推进独立的沉淀游标
        last_id = batch[-1].get("id")
        assert isinstance(last_id, int)
        await self.state.advance_consolidation_cursor(chat_id, last_id)
        trigger = "force" if force else ("idle" if is_idle else "cap")
        return ConsolidationResult(
            chat_id=chat_id,
            consolidated_messages=len(batch),
            consolidated_until_id=last_id,
            saved_files=tuple(saved_files),
            source_raw_ids=source_raw_ids,
            trigger=trigger,
        )


# 进程内纯异步后台记忆沉淀调度器：基于 AsyncBackgroundRunner 执行阈值/空闲/强刷沉淀
class BackgroundConsolidator:
    # 初始化共享纯异步后台调度器、有界会话活跃时间追踪表与单次调度触发模式映射（零线程锁）
    def __init__(
        self,
        consolidator: MemoryConsolidator,
        *,
        on_event: Callable[[str, TaskEvent], Awaitable[None] | None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        base_backoff_seconds: float = 2.0,
        max_failures_tracked: int = 256,
        max_tracked_sessions: int | None = None,
    ) -> None:
        self.consolidator = consolidator
        self._clock = clock
        self._max_tracked_sessions = (
            require_positive_int(max_tracked_sessions, "max_tracked_sessions")
            if max_tracked_sessions is not None
            else None
        )
        self._last_activity: dict[str, float] = {}
        self._pending_modes: dict[str, tuple[bool, bool]] = {}

        # 异步检测目标会话是否存在待沉淀批次
        async def _has_work(cid: str) -> bool:
            return await self.consolidator.select_batch(cid) is not None

        self._runner: AsyncBackgroundRunner[ConsolidationResult] = AsyncBackgroundRunner(
            kind="consolidation",
            task_prefix="consolidate",
            has_work_fn=_has_work,
            run_fn=self._run_for_session,
            result_to_dict=lambda res: res.to_dict(),
            result_details=lambda res: {
                "consolidated_messages": res.consolidated_messages,
                "consolidated_until_id": res.consolidated_until_id,
                "saved_files": list(res.saved_files),
                "trigger": res.trigger,
            },
            usage_fn=lambda: self.consolidator.last_usage,
            on_event=on_event,
            clock=clock,
            base_backoff_seconds=base_backoff_seconds,
            max_failures_tracked=max_failures_tracked,
        )

    # 读取并消费本次调度携带的 (force, is_idle) 触发模式后异步执行单次沉淀
    async def _run_for_session(self, chat_id: str) -> ConsolidationResult | None:
        force, is_idle = self._pending_modes.pop(chat_id, (False, False))
        return await self.consolidator.consolidate_once(chat_id, force=force, is_idle=is_idle)

    # 记录指定会话最近一次对话活跃时间并按 LRU 维持有界容量，供空闲沉淀扫表使用
    def touch_session(self, chat_id: str) -> None:
        limit = (
            self._max_tracked_sessions
            if self._max_tracked_sessions is not None
            else max(1, MAX_TRACKED_SESSIONS)
        )
        self._last_activity.pop(chat_id, None)
        while len(self._last_activity) >= limit:
            self._last_activity.pop(next(iter(self._last_activity)))
        self._last_activity[chat_id] = self._clock()

    # 异步检查模型就绪状态、待沉淀批次与冷却期后按需拉起后台沉淀协程
    async def maybe_schedule(
        self,
        chat_id: str,
        *,
        on_complete: Callable[[ConsolidationResult], Awaitable[None] | None] | None = None,
        force: bool = False,
        is_idle: bool = False,
    ) -> bool:
        if isinstance(self.consolidator.llm, NoopModelClient):
            return False
        if await self.consolidator.select_batch(chat_id, force=force, is_idle=is_idle) is None:
            return False
        had_prev = chat_id in self._pending_modes
        prev_mode = self._pending_modes.get(chat_id)
        self._pending_modes[chat_id] = (force, is_idle)
        scheduled = await self._runner.maybe_schedule(
            chat_id,
            on_complete=on_complete,
            skip_has_work=True,
        )
        if not scheduled:
            if had_prev and prev_mode is not None:
                self._pending_modes[chat_id] = prev_mode
            else:
                self._pending_modes.pop(chat_id, None)
        return scheduled

    # 扫描所有空闲时长达到 idle_seconds 且满足空闲批大小阈值的已知会话并触发后台沉淀
    async def schedule_idle(
        self,
        *,
        on_complete: Callable[[ConsolidationResult], Awaitable[None] | None] | None = None,
    ) -> list[str]:
        now = self._clock()
        idle_seconds = self.consolidator.policy.idle_seconds
        candidates = [
            cid
            for cid, last_ts in list(self._last_activity.items())
            if (now - last_ts) >= idle_seconds
        ]
        triggered: list[str] = []
        for cid in candidates:
            # 跨越 await 前复核该会话仍处于空闲态，防止扫描中途恢复对话的会话被误当成空闲沉淀
            last_ts = self._last_activity.get(cid)
            if last_ts is None or (self._clock() - last_ts) < idle_seconds:
                continue
            if await self.maybe_schedule(cid, on_complete=on_complete, is_idle=True):
                triggered.append(cid)
        return triggered

    # 强制调度目标会话（或所有已知会话）的未沉淀消息并等待后台任务结束
    async def flush(
        self,
        chat_id: str | None = None,
        *,
        on_complete: Callable[[ConsolidationResult], Awaitable[None] | None] | None = None,
        timeout: float = 15.0,
    ) -> list[str]:
        await self.wait(timeout=timeout)
        targets = [chat_id] if chat_id is not None else list(self._last_activity.keys())
        triggered: list[str] = []
        for cid in targets:
            if await self.maybe_schedule(cid, on_complete=on_complete, force=True):
                triggered.append(cid)
        if triggered:
            await self.wait(timeout=timeout)
        return triggered

    # 等待当前所有在途后台沉淀协程结束
    async def wait(self, timeout: float = 15.0) -> None:
        await self._runner.wait(timeout=timeout)

    # 有界关闭全部在途后台沉淀协程（支持在强制取消前限时等待已派发任务自然完成）
    async def aclose(self, *, timeout: float = 5.0, grace_timeout: float = 0.0) -> None:
        await self._runner.aclose(timeout=timeout, grace_timeout=grace_timeout)
        self._pending_modes.clear()

    # 返回当前后台沉淀运行状态、冷却中会话数与最近一次结果/错误信息
    def status(self) -> dict[str, object]:
        return self._runner.status()
