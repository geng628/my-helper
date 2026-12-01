"""后台会话上下文压缩读路径模块：独立生成滚动前情摘要并推进 compacted_until_id，绝不触碰长期记忆写路径。"""
from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from personal_assistant.agent.plugins import TaskEvent
from personal_assistant.ai import Context, ModelInvoker, NoopModelClient, TokenUsage, UserMessage
from personal_assistant.assistant.bg_runner import BackgroundSessionRunner
from personal_assistant.assistant.common import (
    format_message_transcript,
    parse_json_object,
    select_threshold_batch,
)
from personal_assistant.assistant.db import StateStore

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


# 会话上下文窗口压缩读路径的触发阈值、重试预算与批次策略配置
@dataclass(frozen=True)
class CompactionPolicy:
    max_active_messages: int = 40
    max_active_chars: int = 20_000
    keep_recent_messages: int = 12
    min_batch_messages: int = 8
    max_batch_messages: int = 40
    retry_budget: int = 2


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


# 纯同步会话压缩读路径核心（严禁导入 consolidator 或 memory，仅更新 session_compactions）
class SessionCompactor:
    # 绑定状态存储、模型调用句柄与压缩策略
    def __init__(
        self,
        state: StateStore,
        llm: ModelInvoker,
        *,
        policy: CompactionPolicy | None = None,
    ) -> None:
        self.state = state
        self.llm = llm
        self.policy = policy or CompactionPolicy()
        self._usage_local = threading.local()

    # 读取当前线程最近一次压缩调用记录的 TokenUsage（隔离热重载与并发调用）
    @property
    def last_usage(self) -> TokenUsage | None:
        value = getattr(self._usage_local, "value", None)
        return value if isinstance(value, TokenUsage) else None

    # 检查指定会话是否处于正常可压缩状态并达到高水位阈值；降级会话立即返回 None
    def select_batch(self, chat_id: str) -> tuple[str, list[dict[str, object]]] | None:
        compaction, active = self.state.get_context_snapshot(chat_id)
        if bool(compaction.get("degraded")) or not active:
            return None
        batch = select_threshold_batch(
            active,
            max_messages=self.policy.max_active_messages,
            max_chars=self.policy.max_active_chars,
            keep_recent=self.policy.keep_recent_messages,
            min_batch=self.policy.min_batch_messages,
            max_batch=self.policy.max_batch_messages,
        )
        if batch is None:
            return None
        return str(compaction.get("summary") or ""), batch

    # 对指定会话执行一次滚动前情压缩；任何调用或解析异常均计入 retry_budget 并绝不推进游标
    def compact_once(self, chat_id: str) -> CompactionResult | None:
        llm = self.llm
        self._usage_local.value = None
        if isinstance(llm, NoopModelClient):
            return None
        selected = self.select_batch(chat_id)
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
            reply_msg = llm.complete(context)
            raw_usage = reply_msg.usage if isinstance(reply_msg.usage, TokenUsage) else llm.last_usage
            self._usage_local.value = raw_usage if isinstance(raw_usage, TokenUsage) else None
            parsed = parse_json_object(reply_msg.text)
            summary = str(parsed.get("session_summary") or "").strip()
            if not summary:
                raise ValueError("模型未返回有效的 session_summary，取消推进压缩游标。")
        except Exception:
            self.state.record_compaction_failure(
                chat_id, retry_budget=self.policy.retry_budget
            )
            raise

        last_id = batch[-1].get("id")
        assert isinstance(last_id, int)
        self.state.save_compaction(chat_id, summary, last_id)
        return CompactionResult(
            chat_id=chat_id,
            compacted_messages=len(batch),
            compacted_until_id=last_id,
            summary=summary,
        )


# 进程内后台上下文压缩调度器：基于 BackgroundSessionRunner 异步压缩活跃窗口
class BackgroundCompactor:
    # 初始化共享后台调度器并绑定 SessionCompactor
    def __init__(
        self,
        compactor: SessionCompactor,
        *,
        on_event: Callable[[str, TaskEvent], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        base_backoff_seconds: float = 2.0,
        max_failures_tracked: int = 256,
    ) -> None:
        self.compactor = compactor
        self._runner: BackgroundSessionRunner[CompactionResult] = BackgroundSessionRunner(
            kind="compaction",
            thread_prefix="compact",
            has_work_fn=lambda cid: self.compactor.select_batch(cid) is not None,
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

    # 检查模型就绪状态、压缩阈值与冷却期后按需拉起后台压缩线程
    def maybe_schedule(
        self,
        chat_id: str,
        *,
        on_complete: Callable[[CompactionResult], None] | None = None,
    ) -> bool:
        if isinstance(self.compactor.llm, NoopModelClient):
            return False
        return self._runner.maybe_schedule(chat_id, on_complete=on_complete)

    # 等待当前所有在途后台压缩线程结束
    def wait(self, timeout: float = 15.0) -> None:
        self._runner.wait(timeout=timeout)

    # 返回当前后台压缩运行状态、冷却中会话数与最近一次结果/错误信息
    def status(self) -> dict[str, object]:
        return self._runner.status()
