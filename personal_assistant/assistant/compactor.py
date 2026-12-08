"""后台会话上下文压缩读路径模块：全异步生成滚动前情摘要并推进 compacted_until_id，绝不触碰长期记忆写路径。"""
from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass

from personal_assistant.agent.plugins import TaskEvent
from personal_assistant.ai import (
    THINKING_BUDGETS,
    Context,
    ModelInvoker,
    ModelProfile,
    NoopModelClient,
    TokenUsage,
    UserMessage,
)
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
from personal_assistant.shared.primitives import require_positive_int

DEFAULT_RESERVE_TOKENS = 16_384
MAX_OBSERVED_SESSIONS = 256

COMPACTION_SYSTEM_PROMPT = (
    "你是个人助手的后台会话压缩器。你会收到已有前情摘要（如有）与一段即将移出活跃上下文窗口的历史对话。\n"
    "请严格输出一个合法 JSON 对象（不要输出任何额外解释），结构如下：\n"
    "{\n"
    '  "session_summary": "合并旧摘要与本批对话后的精简前情摘要（3-6 条要点，保留未完事项、关键决策、实体名称与上下文）"\n'
    "}\n"
    "严格要求：\n"
    "1. 仅提炼 3-6 条简洁要点，保留未完成任务、核心决定、重要实体与数值及后续轮次所需上下文。\n"
    "2. 严禁编造对话中未出现的信息；保持客观中立，便于后续轮次无缝承接上下文。"
)


# 会话上下文窗口压缩读路径的触发阈值、预留预算、重试预算与批次策略配置
@dataclass(frozen=True)
class CompactionPolicy:
    max_active_messages: int | None = 40
    max_active_chars: int | None = 20_000
    keep_recent_messages: int = 12
    min_batch_messages: int = 8
    max_batch_messages: int = 40
    retry_budget: int = 2
    reserve_tokens: int | None = None

    # 校验全部策略参数合法性（拒绝布尔值与越界数值）
    def __post_init__(self) -> None:
        if self.max_active_messages is not None:
            require_positive_int(self.max_active_messages, "max_active_messages")
        if self.max_active_chars is not None:
            require_positive_int(self.max_active_chars, "max_active_chars")
        if (
            isinstance(self.keep_recent_messages, bool)
            or not isinstance(self.keep_recent_messages, int)
            or self.keep_recent_messages < 0
        ):
            raise ValueError("keep_recent_messages 必须是非负整数。")
        require_positive_int(self.min_batch_messages, "min_batch_messages")
        require_positive_int(self.max_batch_messages, "max_batch_messages")
        require_positive_int(self.retry_budget, "retry_budget")
        if self.reserve_tokens is not None:
            require_positive_int(self.reserve_tokens, "reserve_tokens")


# 估算单段中英文混排文本的近似 Token 数（非 ASCII 按 1 token、ASCII 按 4 字符 1 token 向上取整）
def estimate_text_tokens(text: str) -> int:
    if not text:
        return 0
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    non_ascii_chars = len(text) - ascii_chars
    return non_ascii_chars + (ascii_chars + 3) // 4


# 估算活跃对话消息与已有前情摘要的近似总 Token 数（每条消息计入 4 token 角色开销，仅在无服务端 usage 时回退）
def estimate_active_tokens(
    active: list[dict[str, object]],
    summary: str = "",
) -> int:
    total = estimate_text_tokens(summary)
    for msg in active:
        total += 4 + estimate_text_tokens(str(msg.get("content") or ""))
    return total


# 根据模型上下文窗口与输出/思考配置及压缩策略计算动态触发预算 (context_window, effective_reserve, redline)
def compute_compaction_budget(
    profile: ModelProfile | None,
    policy: CompactionPolicy,
) -> tuple[int, int, int] | None:
    if profile is None or profile.context_window is None:
        return None
    window = profile.context_window
    base_reserve = (
        policy.reserve_tokens
        if policy.reserve_tokens is not None
        else min(DEFAULT_RESERVE_TOKENS, max(1, window // 4))
    )
    if profile.reasoning != "off":
        thinking = THINKING_BUDGETS[profile.reasoning]
        if profile.max_tokens is None:
            model_reserve = thinking + 4096
        else:
            model_reserve = max(profile.max_tokens, thinking + 1024)
    elif profile.max_tokens is not None:
        model_reserve = profile.max_tokens
    else:
        model_reserve = 0
    effective_reserve = max(base_reserve, model_reserve)
    redline = max(1, window - effective_reserve)
    return window, effective_reserve, redline


# 单次上下文压缩完成后的结构化结果
@dataclass(frozen=True)
class CompactionResult:
    chat_id: str
    compacted_messages: int
    compacted_until_id: int
    summary: str

    # 转换为便于 /status 展示与日志记录的字典
    def to_dict(self) -> dict[str, object]:
        return {
            "chat_id": self.chat_id,
            "compacted_messages": self.compacted_messages,
            "compacted_until_id": self.compacted_until_id,
            "summary_chars": len(self.summary),
        }


# 纯异步无锁会话压缩读路径核心（严禁导入 consolidator 或 memory，仅更新 session_compactions，ContextVar 隔离并发用量）
class SessionCompactor:
    # 绑定异步状态存储、异步模型调用句柄、压缩策略与可选前台模型档案（用于计算动态 token 红线）
    def __init__(
        self,
        state: StateStore,
        llm: ModelInvoker,
        *,
        policy: CompactionPolicy | None = None,
        model_profile: ModelProfile | None = None,
    ) -> None:
        self.state = state
        self.llm = llm
        self.policy = policy or CompactionPolicy()
        self._model_profile = model_profile
        self._observed_tokens: dict[str, tuple[int, int]] = {}
        self._usage_var: ContextVar[TokenUsage | None] = ContextVar(
            f"session_compactor_usage_{id(self)}",
            default=None,
        )

    # 读取当前关联的前台模型档案
    @property
    def model_profile(self) -> ModelProfile | None:
        return self._model_profile

    # 更新当前关联的前台模型档案（供 reload_llm 热切换调用）
    def set_model_profile(self, profile: ModelProfile | None) -> None:
        self._model_profile = profile

    # 记录指定会话最近一次回合观测到的服务端真实 prompt_tokens 与快照游标（防止迟到陈旧覆盖，超上限执行 LRU 淘汰）
    def observe_prompt_tokens(
        self,
        chat_id: str,
        prompt_tokens: int,
        *,
        compacted_until_id: int = 0,
    ) -> None:
        valid_tokens = require_positive_int(prompt_tokens, "prompt_tokens")
        if (
            isinstance(compacted_until_id, bool)
            or not isinstance(compacted_until_id, int)
            or compacted_until_id < 0
        ):
            raise ValueError("compacted_until_id 必须是非负整数。")
        existing = self._observed_tokens.get(chat_id)
        if existing is not None and compacted_until_id < existing[1]:
            return
        self._observed_tokens.pop(chat_id, None)
        while len(self._observed_tokens) >= MAX_OBSERVED_SESSIONS:
            self._observed_tokens.pop(next(iter(self._observed_tokens)))
        self._observed_tokens[chat_id] = (valid_tokens, compacted_until_id)

    # 清理指定会话（或全部会话）已记录的服务端 prompt_tokens 观测值，避免压缩后陈旧触发
    def clear_observed_prompt_tokens(self, chat_id: str | None = None) -> None:
        if chat_id is None:
            self._observed_tokens.clear()
        else:
            self._observed_tokens.pop(chat_id, None)

    # 返回当前生效的动态上下文窗口预算快照，供 /status 观测展示
    def budget_snapshot(self) -> dict[str, int | None]:
        budget = compute_compaction_budget(self.model_profile, self.policy)
        if budget is None:
            return {
                "context_window": None,
                "reserve_tokens": None,
                "redline_tokens": None,
            }
        return {
            "context_window": budget[0],
            "reserve_tokens": budget[1],
            "redline_tokens": budget[2],
        }

    # 读取当前协程上下文最近一次压缩调用记录的 TokenUsage（隔离热重载与并发会话压缩）
    @property
    def last_usage(self) -> TokenUsage | None:
        value = self._usage_var.get()
        return value if isinstance(value, TokenUsage) else None

    # 异步检查指定会话是否达到条数/字符或动态 token 红线；小窗口超限时按轮次边界应急选批并至少保留最新一轮
    async def select_batch(
        self,
        chat_id: str,
    ) -> tuple[str, list[dict[str, object]]] | None:
        compaction, active = await self.state.get_context_snapshot(chat_id)
        if bool(compaction.get("degraded")) or not active:
            return None
        summary = str(compaction.get("summary") or "")
        current_until = int(str(compaction.get("compacted_until_id") or 0))

        profile = self._model_profile
        observed = self._observed_tokens.get(chat_id)

        token_triggered = False
        budget = compute_compaction_budget(profile, self.policy)
        if budget is not None:
            _, _, redline = budget
            if observed is not None and observed[1] == current_until:
                effective_tokens = observed[0]
            else:
                effective_tokens = estimate_active_tokens(active, summary)
            token_triggered = effective_tokens >= redline

        batch = select_threshold_batch(
            active,
            max_messages=self.policy.max_active_messages,
            max_chars=self.policy.max_active_chars,
            keep_recent=self.policy.keep_recent_messages,
            min_batch=self.policy.min_batch_messages,
            max_batch=self.policy.max_batch_messages,
            force_trigger=token_triggered,
        )
        if batch is None and token_triggered and len(active) >= 4:
            keep = min(max(2, self.policy.keep_recent_messages), max(2, len(active) // 2))
            emergency_cutoff = len(active) - keep
            candidate = select_turn_aligned_batch(
                active,
                emergency_cutoff,
                self.policy.max_batch_messages,
            )
            if len(candidate) >= 2 and len(candidate) <= len(active) - 2:
                batch = candidate
        if batch is None:
            return None
        return summary, batch

    # 异步对指定会话执行一次滚动前情压缩；成功后清理已观测 token 并推进游标，普通异常计入 retry_budget（取消不扣预算）
    async def compact_once(
        self,
        chat_id: str,
    ) -> CompactionResult | None:
        llm = self.llm
        self._usage_var.set(None)
        if isinstance(llm, NoopModelClient):
            return None
        selected = await self.select_batch(chat_id)
        if selected is None:
            return None
        existing_summary, batch = selected
        user_payload = (
            f"【已有前情摘要】\n{existing_summary or '（无）'}\n\n"
            f"【待压缩的早期对话（共 {len(batch)} 条）】\n{format_message_transcript(batch)}"
        )
        context = Context(
            system_prompt=COMPACTION_SYSTEM_PROMPT,
            messages=(UserMessage(content=user_payload),),
        )

        try:
            reply_msg, usage = await complete_via_stream(llm, context)
            self._usage_var.set(usage)
            parsed = parse_json_object(reply_msg.text)
            summary = str(parsed.get("session_summary") or "").strip()
            if not summary:
                raise ValueError("模型未返回有效的 session_summary，取消推进压缩游标。")
        except Exception:
            await self.state.record_compaction_failure(
                chat_id, retry_budget=self.policy.retry_budget
            )
            raise

        last_id = batch[-1].get("id")
        assert isinstance(last_id, int)
        await self.state.save_compaction(chat_id, summary, last_id)
        self.clear_observed_prompt_tokens(chat_id)
        return CompactionResult(
            chat_id=chat_id,
            compacted_messages=len(batch),
            compacted_until_id=last_id,
            summary=summary,
        )


# 进程内纯异步后台上下文压缩调度器：基于 AsyncBackgroundRunner 以原生 asyncio.Task 压缩活跃窗口
class BackgroundCompactor:
    # 初始化共享纯异步后台调度器并绑定 SessionCompactor
    def __init__(
        self,
        compactor: SessionCompactor,
        *,
        on_event: Callable[[str, TaskEvent], Awaitable[None] | None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        base_backoff_seconds: float = 2.0,
        max_failures_tracked: int = 256,
    ) -> None:
        self.compactor = compactor

        # 异步检测目标会话是否存在待压缩批次
        async def _has_work(cid: str) -> bool:
            return await self.compactor.select_batch(cid) is not None

        self._runner: AsyncBackgroundRunner[CompactionResult] = AsyncBackgroundRunner(
            kind="compaction",
            task_prefix="compact",
            has_work_fn=_has_work,
            run_fn=self.compactor.compact_once,
            result_to_dict=lambda res: res.to_dict(),
            result_details=lambda res: {
                "compacted_messages": res.compacted_messages,
                "compacted_until_id": res.compacted_until_id,
                "summary_chars": len(res.summary),
            },
            usage_fn=lambda: self.compactor.last_usage,
            on_event=on_event,
            clock=clock,
            base_backoff_seconds=base_backoff_seconds,
            max_failures_tracked=max_failures_tracked,
        )

    # 异步检查模型就绪状态、压缩阈值与冷却期后按需拉起后台压缩协程
    async def maybe_schedule(
        self,
        chat_id: str,
        *,
        on_complete: Callable[[CompactionResult], Awaitable[None] | None] | None = None,
    ) -> bool:
        if isinstance(self.compactor.llm, NoopModelClient):
            return False
        return await self._runner.maybe_schedule(chat_id, on_complete=on_complete)

    # 取消指定会话的在途后台压缩协程并清空失败冷却记录（供开启新会话防旧摘要倒灌）
    async def cancel_session(self, chat_id: str, *, timeout: float = 5.0) -> None:
        await self._runner.cancel_session(chat_id, timeout=timeout)

    # 等待当前所有在途后台压缩协程结束
    async def wait(self, timeout: float = 15.0) -> None:
        await self._runner.wait(timeout=timeout)

    # 有界取消并关闭全部在途后台压缩协程
    async def aclose(self, *, timeout: float = 5.0) -> None:
        await self._runner.aclose(timeout=timeout)

    # 返回当前后台压缩运行状态、冷却中会话数、最近结果与生效的动态预算红线
    def status(self) -> dict[str, object]:
        return {
            **self._runner.status(),
            **self.compactor.budget_snapshot(),
        }
