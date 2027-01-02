"""Layer 3 上下文装配与 KV Cache 生命周期引擎：动静分层组装、空闲 TTL 冻结、粘性按块裁剪、信源隔离与轮内非破坏性投影。"""
from __future__ import annotations

import time
from dataclasses import replace
from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from personal_assistant.agent.tools import ToolRegistry
from personal_assistant.ai import (
    AssistantMessage,
    Context,
    Message,
    TextBlock,
    ThinkingBlock,
    ToolCall,
    ToolResultMessage,
    UserMessage,
)
from personal_assistant.shared.primitives import (
    SHANGHAI_TZ,
    parse_iso_date,
    require_non_negative_float,
    require_positive_int,
    today_shanghai,
)
from personal_assistant.assistant.memory import MemoryStore
from personal_assistant.assistant.prompts import (
    WATCH_NOTES_CLEARED_NOTICE,
    format_compaction_summary,
    format_system_prompt,
    format_user_envelope,
)
from personal_assistant.assistant.tool_definitions import ToolPresentationCatalog

MAX_HISTORY_MESSAGES = 20
MAX_ADAPTIVE_HISTORY_MESSAGES = 60
MAX_ADAPTIVE_HISTORY_CHARS = 24_000
MAX_HISTORY_ITEM_CHARS = 2000
MAX_SESSION_PROMPTS = 256
DEFAULT_PROMPT_CACHE_TTL_SECONDS = 300.0
DEFAULT_FOLD_TRIGGER_CHARS = 48_000
DEFAULT_FOLD_KEEP_TAIL_MESSAGES = 4
DEFAULT_FOLD_MIN_RESULT_CHARS = 800
DEFAULT_FOLD_PREVIEW_CHARS = 240


# 判断消息字典的 id 字段是否为有效整数（排除布尔值）
def _valid_msg_id(raw_id: object) -> int | None:
    if isinstance(raw_id, int) and not isinstance(raw_id, bool):
        return raw_id
    return None


# 将被窗口省略的已落库原始消息确定性摘要为纯静态索引提示（零 LLM 调用，仅引用持久化 raw_log 整数编号）
def build_deterministic_elision_notice(elided: list[dict[str, object]]) -> str:
    persisted: list[tuple[int, dict[str, object]]] = []
    for msg in elided:
        mid = _valid_msg_id(msg.get("id"))
        if mid is not None:
            persisted.append((mid, msg))
    if not persisted:
        return ""
    first_id = min(mid for mid, _ in persisted)
    last_id = max(mid for mid, _ in persisted)
    user_msgs = [
        cleaned
        for _, msg in persisted
        if msg.get("role") == "user" and (cleaned := " ".join(str(msg.get("content") or "").split()))
    ]
    assistant_count = sum(1 for _, msg in persisted if msg.get("role") == "assistant")
    lines = [
        (
            f"因上下文窗口限制，已确定性省略 {len(persisted)} 条已持久化消息"
            f"（raw#{first_id}-{last_id}；用户 {len(user_msgs)} 条、助手 {assistant_count} 条）。"
        )
    ]
    if user_msgs:
        first_snip = user_msgs[0][:60] + ("…" if len(user_msgs[0]) > 60 else "")
        lines.append(f"- 早期首条用户提问：{first_snip}")
        if len(user_msgs) > 1:
            last_snip = user_msgs[-1][:60] + ("…" if len(user_msgs[-1]) > 60 else "")
            lines.append(f"- 省略段末条用户提问：{last_snip}")
    lines.append("如需查阅被省略原话，请调用 search_chat_history 按关键词回溯原始对话记录。")
    return "\n".join(lines)


# 粘性边界按块裁剪活跃历史：未超上限保持队头纹丝不动，仅在超限时整块切至目标水位并推进 floor_id 以守护 KV Cache
def select_chunked_history(
    active_all: list[dict[str, object]],
    *,
    floor_id: int = 0,
    base_messages: int = MAX_HISTORY_MESSAGES,
    max_messages: int = MAX_ADAPTIVE_HISTORY_MESSAGES,
    max_chars: int = MAX_ADAPTIVE_HISTORY_CHARS,
) -> tuple[list[dict[str, object]], int]:
    if floor_id > 0:
        eligible = [
            msg
            for msg in active_all
            if (mid := _valid_msg_id(msg.get("id"))) is None or mid > floor_id
        ]
    else:
        eligible = list(active_all)

    total_chars = sum(min(len(str(msg.get("content") or "")), MAX_HISTORY_ITEM_CHARS) for msg in eligible)
    if len(eligible) <= max_messages and total_chars <= max_chars:
        while (
            len(eligible) > 1
            and eligible[0].get("role") == "assistant"
            and eligible[0].get("source", "chat") != "proactive"
        ):
            eligible.pop(0)
        return eligible, floor_id

    target_msgs = min(max(2, base_messages), max_messages)
    target_chars = min(max_chars, max(MAX_HISTORY_ITEM_CHARS * 2, max_chars // 2))
    selected_rev: list[dict[str, object]] = []
    used_chars = 0
    for msg in reversed(eligible):
        item_len = min(len(str(msg.get("content") or "")), MAX_HISTORY_ITEM_CHARS)
        if selected_rev and (len(selected_rev) >= target_msgs or used_chars + item_len > target_chars):
            break
        selected_rev.append(msg)
        used_chars += item_len
    while (
        len(selected_rev) > 1
        and selected_rev[-1].get("role") == "assistant"
        and selected_rev[-1].get("source", "chat") != "proactive"
    ):
        selected_rev.pop()
    selected_rev.reverse()

    new_floor = floor_id
    if selected_rev:
        first_id = _valid_msg_id(selected_rev[0].get("id"))
        if first_id is not None:
            new_floor = max(floor_id, first_id - 1)
    return selected_rev, new_floor


# 从 SQLite 消息的 created_at 字段解析北京时间自然日（兼容带时区 datetime / ISO 与纯日期字符串）
def message_shanghai_date(raw_created_at: object) -> date | None:
    if isinstance(raw_created_at, datetime):
        return raw_created_at.astimezone(SHANGHAI_TZ).date() if raw_created_at.tzinfo is not None else raw_created_at.date()
    if isinstance(raw_created_at, str):
        text = raw_created_at.strip()
        if not text:
            return None
        try:
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
            return dt.astimezone(SHANGHAI_TZ).date() if dt.tzinfo is not None else dt.date()
        except ValueError:
            return parse_iso_date(text)
    return parse_iso_date(raw_created_at)


# 向中立消息列表追加对话消息，遇到连续同角色纯文本消息时安全合并以防严格交替协议报错
def append_alternating_message(
    messages: list[Message],
    message: Message,
) -> None:
    if not messages:
        messages.append(message)
        return
    prev = messages[-1]
    if isinstance(prev, UserMessage) and isinstance(message, UserMessage):
        merged = (
            f"{prev.content}\n\n{message.content}"
            if (prev.content and message.content)
            else (prev.content or message.content)
        )
        messages[-1] = UserMessage(content=merged)
        return
    if (
        isinstance(prev, AssistantMessage)
        and isinstance(message, AssistantMessage)
        and not prev.tool_calls
        and not message.tool_calls
        and not prev.thinking
        and not message.thinking
    ):
        prev_text = prev.text
        curr_text = message.text
        merged = f"{prev_text}\n\n{curr_text}" if (prev_text and curr_text) else (prev_text or curr_text)
        messages[-1] = AssistantMessage.from_text(merged)
        return
    messages.append(message)


# 将持久化历史记录转换为中立消息列表：按记录日期与可选内存便签快照还原用户信封并合并异常连续同角色，保持前缀字节级稳定
def build_history_messages(
    history: list[dict[str, object]],
    *,
    watch_notes_by_msg_id: Mapping[int, str] | None = None,
) -> list[Message]:
    result: list[Message] = []
    for msg in history:
        role = str(msg.get("role") or "")
        if role not in {"user", "assistant"}:
            continue
        content = str(msg.get("content") or "")
        if len(content) > MAX_HISTORY_ITEM_CHARS:
            content = content[:MAX_HISTORY_ITEM_CHARS] + "…"
        if role == "user":
            msg_day = message_shanghai_date(msg.get("created_at"))
            mid = _valid_msg_id(msg.get("id"))
            replay_notes = (
                watch_notes_by_msg_id.get(mid, "")
                if (watch_notes_by_msg_id and mid is not None)
                else ""
            )
            rendered = (
                format_user_envelope(content, today=msg_day, watch_notes_pointer=replay_notes)
                if msg_day is not None
                else content
            )
            item: Message = UserMessage(content=rendered)
        else:
            item = AssistantMessage.from_text(content)
        append_alternating_message(result, item)
    return result


# 计算单条中立消息的大致字符长度，供轮内高水位投影阈值判断
def _message_char_len(msg: Message) -> int:
    if isinstance(msg, UserMessage):
        return len(msg.content)
    if isinstance(msg, ToolResultMessage):
        return len(msg.content)
    total = 0
    for block in msg.blocks:
        if isinstance(block, TextBlock):
            total += len(block.text)
        elif isinstance(block, ThinkingBlock):
            total += len(block.text) + len(block.signature)
        elif isinstance(block, ToolCall):
            total += len(block.name) + len(block.arguments)
    return total


# 严格校验参数为非负整数（>= 0 且拒绝布尔值）
def _require_non_negative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} 必须是非负整数。")
    return value


# 轮内粘性高水位非破坏性上下文投影器（接入 react.iter_react 的 convert_to_llm 钩子）：带动态滞回水位防抖，绝不放大原输出
class TurnContextProjector:
    # 初始化触发高水位字符阈值、动态下次触发水位、尾部原文保护条数与单条大输出折叠阈值
    def __init__(
        self,
        *,
        trigger_chars: int = DEFAULT_FOLD_TRIGGER_CHARS,
        keep_tail_messages: int = DEFAULT_FOLD_KEEP_TAIL_MESSAGES,
        min_result_chars: int = DEFAULT_FOLD_MIN_RESULT_CHARS,
        preview_chars: int = DEFAULT_FOLD_PREVIEW_CHARS,
        project_text: Callable[[str], str] = str,
    ) -> None:
        self._project_text = project_text
        self._trigger_chars = require_positive_int(trigger_chars, "trigger_chars")
        self._next_trigger_chars = self._trigger_chars
        self._keep_tail_messages = _require_non_negative_int(keep_tail_messages, "keep_tail_messages")
        self._min_result_chars = _require_non_negative_int(min_result_chars, "min_result_chars")
        self._preview_chars = _require_non_negative_int(preview_chars, "preview_chars")
        self._folded_until = 0

    # 将单条超长 ToolResultMessage 确定性地投影为紧凑卡片（仅提取有界 TOAST 回读指针，并严格保证折叠后更短）
    def _fold_tool_result(self, msg: ToolResultMessage) -> ToolResultMessage:
        if len(msg.content) <= self._min_result_chars:
            return msg
        pointer_line = ""
        for line in msg.content.splitlines():
            if 'read_markdown(path="' in line:
                candidate = line.strip()
                if len(candidate) <= 320:
                    pointer_line = candidate
                break
        preview = " ".join(msg.content[: self._preview_chars].split())
        parts = [f"[已折叠工具输出：{msg.tool_name}，原长 {len(msg.content)} 字符，原文完整保留]"]
        if preview:
            parts.append(f"{preview}…")
        if pointer_line:
            parts.append(pointer_line)
        folded_content = "\n".join(parts)
        if len(folded_content) >= len(msg.content):
            return msg
        return ToolResultMessage(
            tool_call_id=msg.tool_call_id,
            tool_name=msg.tool_name,
            content=folded_content,
            is_error=msg.is_error,
        )

    # 按粘性边界与动态滞回水位投影当前轮 Context：不改写原始 history，无实际折叠不推边界，折叠后抬高下次触发水位防每步抖动
    def __call__(self, context: Context) -> Context:
        # 工具执行期间可能刚完成遗忘，必须在投影和长输出折叠之前重新核对。
        system = self._project_text(context.system_prompt)
        msgs = list(context.messages)
        mutated = system != context.system_prompt
        for i, msg in enumerate(msgs):
            if isinstance(msg, (ToolResultMessage, UserMessage)):
                content = self._project_text(msg.content)
                if content != msg.content:
                    msgs[i] = replace(msg, content=content)
                    mutated = True
            elif isinstance(msg, AssistantMessage):
                blocks = tuple(replace(b, text=self._project_text(b.text)) if isinstance(b, TextBlock)
                               else b for b in msg.blocks)
                if blocks != msg.blocks:
                    msgs[i] = replace(msg, blocks=blocks)
                    mutated = True
        locked = min(self._folded_until, len(msgs))
        for idx in range(locked):
            item = msgs[idx]
            if isinstance(item, ToolResultMessage):
                folded = self._fold_tool_result(item)
                if folded is not item:
                    msgs[idx] = folded
                    mutated = True

        total_chars = sum(_message_char_len(m) for m in msgs)
        if total_chars > self._next_trigger_chars:
            cutoff = min(len(msgs), max(0, len(msgs) - self._keep_tail_messages))
            if cutoff > self._folded_until:
                newly_folded = False
                for idx in range(self._folded_until, cutoff):
                    item = msgs[idx]
                    if isinstance(item, ToolResultMessage):
                        folded = self._fold_tool_result(item)
                        if folded is not item:
                            msgs[idx] = folded
                            mutated = True
                            newly_folded = True
                if newly_folded:
                    self._folded_until = cutoff
                    post_fold_chars = sum(_message_char_len(m) for m in msgs)
                    hysteresis = max(1, self._trigger_chars // 2)
                    self._next_trigger_chars = max(self._trigger_chars, post_fold_chars + hysteresis)

        if not mutated:
            return context
        return Context(
            system_prompt=system,
            messages=tuple(msgs),
            tools=context.tools,
        )


# Layer 3 统一上下文装配器：单一持有会话前缀 TTL 冻结、每日过期归档失效、粘性历史切块与三层动静分离组装
class ContextAssembler:
    # 初始化记忆库引用、前缀空闲 TTL、轮内折叠高水位阈值、会话缓存上限、单调时钟、工具展示目录与静态运行身份回调
    def __init__(
        self,
        memory: MemoryStore,
        *,
        prompt_cache_ttl_seconds: float = DEFAULT_PROMPT_CACHE_TTL_SECONDS,
        max_turn_context_chars: int = DEFAULT_FOLD_TRIGGER_CHARS,
        max_sessions: int | None = None,
        clock: Callable[[], float] | None = None,
        today_fn: Callable[[], date] | None = None,
        tool_catalog: ToolPresentationCatalog | None = None,
        runtime_identity_provider: Callable[[], str] | None = None,
    ) -> None:
        self._memory = memory
        self.prompt_cache_ttl_seconds = require_non_negative_float(
            prompt_cache_ttl_seconds, "prompt_cache_ttl_seconds"
        )
        self.max_turn_context_chars = require_positive_int(
            max_turn_context_chars, "max_turn_context_chars"
        )
        self._max_sessions = (
            require_positive_int(max_sessions, "max_sessions") if max_sessions is not None else None
        )
        self._clock: Callable[[], float] = clock or time.monotonic
        self._today_fn: Callable[[], date] = today_fn or today_shanghai
        self.tool_catalog = tool_catalog
        self._runtime_identity_provider = runtime_identity_provider
        self._session_prompts: dict[str, tuple[str, float]] = {}
        self._history_trim_floors: dict[str, int] = {}
        # 有界内存映射：记录各会话已提交用户消息在发送时携带的 (原始便签摘要, 实际注入文本)，用于多轮 0 断档精确回放
        self._turn_watch_notes: dict[str, dict[int, tuple[str, str]]] = {}
        self._last_archive_day = ""

    # 解析当前生效的会话 LRU 容量上限（未显式指定时读取模块默认常量）
    def _session_cap(self) -> int:
        return self._max_sessions if self._max_sessions is not None else max(1, MAX_SESSION_PROMPTS)

    # 拼装纯静态/低频系统提示词（不含逐日日期与动态摘要），最大化前缀 KV Cache 复用
    def build_system_prompt(self, registry: ToolRegistry) -> str:
        snippets = (
            self.tool_catalog.prompt_snippets(registry.names)
            if self.tool_catalog is not None
            else None
        )
        identity = (
            self._runtime_identity_provider().strip()
            if self._runtime_identity_provider is not None
            else ""
        )
        return format_system_prompt(
            self._memory,
            tool_names=registry.names,
            tool_snippets=snippets or None,
            runtime_identity=identity or None,
            today=self._today_fn(),
        )

    # 获取指定会话冻结的系统提示词：热聊期（空闲 < TTL）死锁复用，空闲超时后零代价刷新最新记忆索引
    def get_session_system_prompt(self, chat_id: str, registry: ToolRegistry) -> str:
        cap = self._session_cap()
        now = self._clock()
        cached = self._session_prompts.pop(chat_id, None)
        if (
            cached is not None
            and self.prompt_cache_ttl_seconds > 0
            and (now - cached[1]) < self.prompt_cache_ttl_seconds
        ):
            prompt = cached[0]
        else:
            prompt = self.build_system_prompt(registry)
        while len(self._session_prompts) >= cap:
            self._session_prompts.pop(next(iter(self._session_prompts)))
        self._session_prompts[chat_id] = (prompt, now)
        return self._memory.forgotten.mask(prompt)

    # 仅清除指定会话（或全部会话）冻结的系统提示词缓存，严格保留历史切块游标与值班便签回放映射
    def invalidate_session_prompt(self, chat_id: str | None = None) -> None:
        if chat_id is None:
            self._session_prompts.clear()
        else:
            self._session_prompts.pop(chat_id, None)

    # 主动重置指定会话（或全部会话）冻结的系统提示词、历史切块边界与便签回放快照，用于手动刷新或新会话
    def reset_session(self, chat_id: str | None = None) -> None:
        self.invalidate_session_prompt(chat_id)
        if chat_id is None:
            self._history_trim_floors.clear()
            self._turn_watch_notes.clear()
        else:
            self._history_trim_floors.pop(chat_id, None)
            self._turn_watch_notes.pop(chat_id, None)

    # 仅重置指定会话的历史切块游标（例如后台沉淀推进了压缩边界但未改写 MEMORY.md 时保留热 system_prompt）
    def clear_history_floor(self, chat_id: str) -> None:
        self._history_trim_floors.pop(chat_id, None)

    # 每个自然日首次对话时原子执行过期归档：单线程事件循环内无锁归档并单调推进日期
    def maybe_archive_expired(self, today: date) -> dict[str, int]:
        today_str = today.isoformat()
        if self._last_archive_day >= today_str:
            return {}
        archived = self._memory.archive_expired_memories(today=today)
        if archived:
            self.invalidate_session_prompt()
        self._last_archive_day = max(self._last_archive_day, today_str)
        return archived

    # 按会话粘性边界裁剪活跃历史并返回确定性省略提示，按真 LRU 刷新命中会话热度（保持两次切块之间字节级稳定）
    def select_history(
        self,
        chat_id: str,
        active_all: list[dict[str, object]],
    ) -> tuple[list[dict[str, object]], str]:
        cap = self._session_cap()
        existing = self._history_trim_floors.pop(chat_id, None)
        if existing is not None:
            self._history_trim_floors[chat_id] = existing
            floor_id = existing
        else:
            floor_id = 0
        selected, new_floor = select_chunked_history(active_all, floor_id=floor_id)
        if new_floor != floor_id:
            self._history_trim_floors.pop(chat_id, None)
            while len(self._history_trim_floors) >= cap:
                self._history_trim_floors.pop(next(iter(self._history_trim_floors)))
            self._history_trim_floors[chat_id] = new_floor
        active_floor = new_floor
        elision_notice = (
            build_deterministic_elision_notice(
                [
                    msg
                    for msg in active_all
                    if (mid := _valid_msg_id(msg.get("id"))) is not None and mid <= active_floor
                ]
            )
            if active_floor > 0
            else ""
        )
        # 同步修剪已滑出当前活跃历史窗口的值班便签回放映射，保持内存有界且与历史窗口严格对齐
        existing_notes = self._turn_watch_notes.get(chat_id)
        if existing_notes is not None:
            visible_ids = {
                mid for msg in selected if (mid := _valid_msg_id(msg.get("id"))) is not None
            }
            pruned_notes = {mid: val for mid, val in existing_notes.items() if mid in visible_ids}
            if pruned_notes:
                self._turn_watch_notes[chat_id] = pruned_notes
            else:
                self._turn_watch_notes.pop(chat_id, None)
        return selected, elision_notice

    # 对比当前历史窗口内最近一次可见便签状态，决策本轮增量注入内容（未变跳过、变更更新、非空变清空注入一次性清空提示）
    def plan_watch_notes_pointer(
        self,
        chat_id: str,
        history: Sequence[Mapping[str, object]],
        current_summary: str,
    ) -> tuple[str, str]:
        clean_current = current_summary.strip()
        session_notes = self._turn_watch_notes.get(chat_id)
        last_visible_raw = ""
        if session_notes:
            for msg in history:
                mid = _valid_msg_id(msg.get("id"))
                if mid is not None and mid in session_notes:
                    last_visible_raw = session_notes[mid][0]
        if clean_current == last_visible_raw:
            return clean_current, ""
        if clean_current:
            return clean_current, clean_current
        return "", WATCH_NOTES_CLEARED_NOTICE

    # 在回合成功落库后绑定 (chat_id, user_msg_id) 对应的便签注入快照（受会话 LRU 与单会话容量双上限约束，中止轮绝不写入）
    def record_turn_watch_notes(
        self,
        chat_id: str,
        user_msg_id: int,
        *,
        raw_summary: str,
        injected_pointer: str,
    ) -> None:
        clean_injected = injected_pointer.strip()
        if not clean_injected:
            return
        cap = self._session_cap()
        existing = self._turn_watch_notes.pop(chat_id, None)
        session_map = dict(existing) if existing is not None else {}
        session_map[user_msg_id] = (raw_summary.strip(), clean_injected)
        while len(session_map) > MAX_ADAPTIVE_HISTORY_MESSAGES:
            session_map.pop(next(iter(session_map)))
        while len(self._turn_watch_notes) >= cap:
            self._turn_watch_notes.pop(next(iter(self._turn_watch_notes)))
        self._turn_watch_notes[chat_id] = session_map

    # 按变化频率分层组装中立 Context：静态 system 前缀 -> <system-reminder> 隔离前情摘要/省略提示 + 字节一致历史回放 -> 带日期与增量便签信封的当前提问
    def assemble(
        self,
        *,
        system_prompt: str,
        summary_text: str,
        history: list[dict[str, object]],
        user_text: str,
        registry: ToolRegistry,
        today: date | None = None,
        elision_notice: str = "",
        watch_notes_pointer: str = "",
        chat_id: str | None = None,
    ) -> Context:
        messages: list[Message] = []
        rendered_summary = format_compaction_summary(summary_text, elision_notice=elision_notice)
        if rendered_summary:
            messages.append(UserMessage(content=rendered_summary))
        session_notes = self._turn_watch_notes.get(chat_id) if chat_id is not None else None
        replay_map = (
            {mid: injected for mid, (_, injected) in session_notes.items()}
            if session_notes
            else None
        )
        for msg in build_history_messages(history, watch_notes_by_msg_id=replay_map):
            append_alternating_message(messages, msg)
        if messages and isinstance(messages[0], AssistantMessage):
            messages.insert(
                0,
                UserMessage(
                    content=(
                        "<system-reminder>\n"
                        "以下为助手此前主动发送的消息记录，供续聊参考。\n"
                        "</system-reminder>"
                    )
                ),
            )
        envelope = format_user_envelope(
            user_text,
            today=today or today_shanghai(),
            watch_notes_pointer=watch_notes_pointer,
        )
        append_alternating_message(messages, UserMessage(content=envelope))
        return Context(
            system_prompt=system_prompt,
            messages=tuple(messages),
            tools=registry.schemas(),
        )

    # 为单轮 ReAct 循环构造独立非破坏性轮内上下文投影器
    def create_turn_projector(self) -> TurnContextProjector:
        return TurnContextProjector(trigger_chars=self.max_turn_context_chars, project_text=self._memory.forgotten.mask)
