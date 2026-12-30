"""核心纯异步应用编排（AssistantApp）：串联记忆、白名单工具、aiosqlite 历史、事件总线、无锁邮箱与 ReAct 循环。"""
from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import math
import os
import sqlite3
import time
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

from personal_assistant.agent.plugins import ObserverProtocol, RuntimeEvent, TaskEvent
from personal_assistant.agent.react import (
    AgentEvent,
    ToolStart as AgentToolStart,
    ToolStep as AgentToolStep,
    ToolUpdate as AgentToolUpdate,
    TurnEnd,
    iter_react,
)
from personal_assistant.agent.tools import (
    BeforeToolCallDecision,
    ToolCallContext,
    ToolRegistry,
)
from personal_assistant.ai import (
    CacheMonitor,
    Context,
    LLMNotConfigured,
    ModelClient,
    ModelInvoker,
    ModelProfile,
    ModelsConfig,
    NoopModelClient,
    StreamDone,
    StreamError,
    StreamOptions,
    TextDelta,
    ThinkingDelta as AIThinkingDelta,
    UserMessage,
    from_model_profile,
    unwrap_invoker,
)
from personal_assistant.ai.providers import AsyncProviderHttpClient
from personal_assistant.assistant.attachments import OutboundFile, OutboundFileCollector
from personal_assistant.assistant.background_turn import (
    DEFAULT_BACKGROUND_MAX_CHECKBACKS,
    DEFAULT_BACKGROUND_MAX_PUSHES,
    DEFAULT_BACKGROUND_MAX_SECONDS,
    DEFAULT_BACKGROUND_MAX_STEPS,
    DEFAULT_BACKGROUND_MAX_TOKENS,
    BackgroundTurnResult,
    DeliverFn,
    check_protected_watch_write_call,
    run_isolated_background_turn,
)
from personal_assistant.assistant.builtin_tools import (
    MemoryToolsetProvider,
    SchedulerToolsetProvider,
    WatchToolsetProvider,
)
from personal_assistant.assistant.channels import ChannelRegistry
from personal_assistant.assistant.commands import ToolsConfig, validate_model_api_key
from personal_assistant.assistant.compactor import (
    BackgroundCompactor,
    CompactionPolicy,
    SessionCompactor,
)
from personal_assistant.assistant.consolidator import (
    BackgroundConsolidator,
    ConsolidationPolicy,
    ConsolidationResult,
    MemoryConsolidator,
)
from personal_assistant.assistant.context import (
    DEFAULT_FOLD_TRIGGER_CHARS,
    DEFAULT_PROMPT_CACHE_TTL_SECONDS,
    ContextAssembler,
)
from personal_assistant.assistant.db import (
    _MAX_PERSISTED_OUTBOUND_FILES,
    StateStore,
    _validate_safe_rel_path,
)
from personal_assistant.assistant.events import (
    BackgroundTaskCompleted,
    EventBus,
    InboundMessage,
    SecretRedactor,
    StateChangeScope,
    StateChanged,
    StreamDelta,
    ThinkingDelta as BusThinkingDelta,
    ToolStart as BusToolStart,
    ToolStep as BusToolStep,
    ToolUpdate as BusToolUpdate,
    TurnError,
    TurnFinished,
    TurnStarted,
)
from personal_assistant.assistant.gmail import GmailAlerts
from personal_assistant.assistant.mailbox import (
    DEFAULT_MAX_MAILBOXES,
    SessionMailboxManager,
    TurnAbortedError,
)
from personal_assistant.assistant.memory import MemoryStore
from personal_assistant.assistant.morning_brief import build_brief, configure_brief
from personal_assistant.assistant.schedule_store import ScheduleStore, ScheduledJob, to_shanghai_datetime
from personal_assistant.assistant.tool_definitions import ToolPresentationCatalog
from personal_assistant.assistant.turn_guard import GuardedTurnLLM
from personal_assistant.assistant.watch_store import WatchStore, WatchStoreError
from personal_assistant.shared.files_policy import FilesPolicy
from personal_assistant.shared.primitives import (
    SHANGHAI_TZ,
    normalize_unfollowed_path,
    now_shanghai,
    reject_symlink,
    require_non_negative_float,
    require_positive_int,
    today_shanghai,
)

if TYPE_CHECKING:
    from personal_assistant.assistant.scheduler import SchedulerEngine
    from personal_assistant.assistant.watch_collectors import FeedFetchFn, SourceCollectReport
    from personal_assistant.assistant.watchman import WatchmanEngine, WatchmanPolicy

_VALID_STATE_SCOPES: frozenset[str] = frozenset(
    {"messages", "sessions", "jobs", "watch", "memory", "models", "channels", "tasks"}
)
TurnEventCallback = Callable[[AgentEvent], None | Awaitable[None]]


# 流式回合结束哨兵：用于通知 stream_chat 队列消费循环安全收尾
class _TurnSentinel:
    pass


_TURN_FINISHED_SENTINEL = _TurnSentinel()


# 单次入站回合的结构化执行结果（携带对外 done/aborted 负载与强类型出站附件列表）
@dataclass(frozen=True, slots=True)
class TurnExecutionOutcome:
    payload: dict[str, object]
    outbound_files: tuple[OutboundFile, ...] = ()
    aborted: bool = False


_MAX_PERSISTED_TRACE_STEPS = 24
_MAX_PERSISTED_TOOL_ARG_CHARS = 512
_MAX_PERSISTED_TOOL_OBS_CHARS = 1024


# 从前端 ModelInvoker 剥离 TrackingModelClient 监控包装并提取底层 ModelProfile（非标准客户端返回 None）
def _resolve_model_profile(invoker: ModelInvoker) -> ModelProfile | None:
    current = unwrap_invoker(invoker)
    return current.profile if isinstance(current, ModelClient) else None


# 提取当前调用器实际使用的模型标识（优先 ModelProfile.model，其次别名或自定义 model 属性）
def _resolve_model_label(invoker: ModelInvoker) -> str:
    profile = _resolve_model_profile(invoker)
    if profile is not None:
        return (profile.model or profile.name).strip()
    current = unwrap_invoker(invoker)
    return str(getattr(current, "model", "") or "").strip()


# 先全量脱敏再按上限截断文本，杜绝敏感凭据跨越截断边界导致前缀残留
def _redact_and_clip(text: str, *, redactor: Callable[[str], str], limit: int) -> str:
    cleaned = redactor(text)
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit] + "…"


# 拒绝非标准 JSON 常量（NaN / Infinity），避免结构化解析误接非标准数值
def _reject_json_constant(token: str) -> object:
    raise ValueError(f"非标准 JSON 常量：{token}")


# 先执行结构化脱敏（识别敏感键名与反转义后的动态凭据）再全文正则脱敏与有界截断
def _redact_structured_text(raw: object, *, redactor: SecretRedactor, limit: int) -> str:
    structured: object | None = raw if isinstance(raw, (Mapping, list, tuple)) else None
    text = "" if structured is not None else str(raw or "")
    if structured is None:
        stripped = text.strip()
        if stripped.startswith(("{", "[")):
            try:
                parsed = json.loads(stripped, parse_constant=_reject_json_constant)
            except (ValueError, TypeError):
                parsed = None
            if isinstance(parsed, (dict, list)):
                structured = parsed
    if structured is not None:
        text = json.dumps(
            redactor.redact_value(structured),
            ensure_ascii=False,
            separators=(",", ":"),
            default=str,
        )
    return _redact_and_clip(text, redactor=redactor.redact_text, limit=limit)


# 将观测耗时规整为非负有限毫秒数（拒绝布尔值、非数值、非有限数与负数，非法值返回 None）
def _finite_non_neg_ms(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        return None
    return round(val, 3)


# 安全提取非负整数统计值（过滤布尔值、非整数与负数，避免遥测脏值打断落盘）
def _safe_non_neg_int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return 0
    return value


# 将本轮 ReAct 工具轨迹、出站文件元数据、Token/缓存统计与分阶段耗时整理为可安全落盘的有界字典
def _build_persisted_turn_trace(
    *,
    model: str,
    cache_summary: Mapping[str, object],
    traces: list[dict[str, object]],
    outbound_files: Sequence[OutboundFile] = (),
    total_ms: float,
    ttft_ms: float | None,
    llm_ms: float,
    tool_ms: float,
    redactor: SecretRedactor,
) -> dict[str, object]:
    sanitized_steps: list[dict[str, object]] = []
    tool_errors_count = 0
    for idx, step in enumerate(traces):
        is_err = bool(step.get("is_error"))
        if is_err:
            tool_errors_count += 1
        if idx >= _MAX_PERSISTED_TRACE_STEPS:
            continue
        sanitized_steps.append(
            {
                "tool": _redact_and_clip(
                    str(step.get("tool") or ""), redactor=redactor.redact_text, limit=64
                ),
                "label": _redact_and_clip(
                    str(step.get("label") or ""), redactor=redactor.redact_text, limit=128
                ),
                "call_id": _redact_and_clip(
                    str(step.get("call_id") or ""), redactor=redactor.redact_text, limit=64
                ),
                "arguments": _redact_structured_text(
                    step.get("arguments"),
                    redactor=redactor,
                    limit=_MAX_PERSISTED_TOOL_ARG_CHARS,
                ),
                "observation": _redact_structured_text(
                    step.get("observation"),
                    redactor=redactor,
                    limit=_MAX_PERSISTED_TOOL_OBS_CHARS,
                ),
                "duration_ms": _finite_non_neg_ms(step.get("duration_ms")) or 0.0,
                "is_error": is_err,
            }
        )
    sanitized_files: list[dict[str, object]] = []
    for item in outbound_files[:_MAX_PERSISTED_OUTBOUND_FILES]:
        redacted_rel = redactor.redact_text(str(item.rel_path or "")).strip()
        try:
            safe_rel = _validate_safe_rel_path(redacted_rel)
        except ValueError:
            continue
        safe_name = _redact_and_clip(
            str(item.filename or ""), redactor=redactor.redact_text, limit=256
        ).strip()
        safe_mime = _redact_and_clip(
            str(item.media_type or ""), redactor=redactor.redact_text, limit=128
        ).strip()
        safe_caption = _redact_and_clip(
            str(item.caption or ""), redactor=redactor.redact_text, limit=512
        ).strip()
        sanitized_files.append(
            {
                "rel_path": safe_rel,
                "filename": safe_name or safe_rel.rsplit("/", 1)[-1],
                "kind": "image" if item.kind == "image" else "file",
                "media_type": safe_mime or "application/octet-stream",
                "size_bytes": _safe_non_neg_int(item.size_bytes),
                "caption": safe_caption,
            }
        )
    raw_prefix = cache_summary.get("mean_prefix_reuse_rate")
    prefix_rate: float | None = None
    if isinstance(raw_prefix, (int, float)) and not isinstance(raw_prefix, bool):
        parsed_prefix = float(raw_prefix)
        if math.isfinite(parsed_prefix) and 0.0 <= parsed_prefix <= 1.0:
            prefix_rate = parsed_prefix
    return {
        "model": model,
        "llm_calls": _safe_non_neg_int(cache_summary.get("llm_calls")),
        "prompt_tokens": _safe_non_neg_int(cache_summary.get("prompt_tokens")),
        "cached_tokens": _safe_non_neg_int(cache_summary.get("cached_tokens")),
        "completion_tokens": _safe_non_neg_int(cache_summary.get("completion_tokens")),
        "prefix_reuse_rate": prefix_rate,
        "total_ms": _finite_non_neg_ms(total_ms) or 0.0,
        "ttft_ms": _finite_non_neg_ms(ttft_ms),
        "llm_ms": _finite_non_neg_ms(llm_ms) or 0.0,
        "tool_ms": _finite_non_neg_ms(tool_ms) or 0.0,
        "tool_calls_count": len(traces),
        "tool_errors_count": tool_errors_count,
        "tool_calls": sanitized_steps,
        "files": sanitized_files,
    }


# 将 ModelProfile 转换为纯脱敏摘要字典（绝不包含 api_key 或带凭据的 base_url）
def _redacted_profile_summary(profile: ModelProfile | None) -> dict[str, object] | None:
    if profile is None:
        return None
    return {
        "alias": profile.name,
        "model": profile.model,
        "api": profile.api,
        "reasoning": profile.reasoning,
        "context_window": profile.context_window,
        "max_tokens": profile.max_tokens,
    }


# 通过中心 SecretRedactor 脱敏模型配置与探测报错中的通用凭据与候选 api_key（零通道耦合）
def _redact_model_secret(text: str, secret_key: str = "") -> str:
    clean = secret_key.strip()
    extras = (clean,) if (len(clean) >= 4 and clean.lower() != "ollama") else ()
    return SecretRedactor(extra_secrets=extras).redact_text(text)


# 将合法字符串作用域收窄为强类型 StateChangeScope（未知作用域返回 None 避免脏广播）
def _narrow_state_scope(raw: str) -> StateChangeScope | None:
    if raw == "messages":
        return "messages"
    if raw == "sessions":
        return "sessions"
    if raw == "jobs":
        return "jobs"
    if raw == "watch":
        return "watch"
    if raw == "memory":
        return "memory"
    if raw == "models":
        return "models"
    if raw == "channels":
        return "channels"
    if raw == "tasks":
        return "tasks"
    return None


# 按结构化 StreamError 状态码/分类映射为脱敏友好中文提示（零字符串猜错）
def _format_model_probe_error(
    event: StreamError,
    *,
    timed_out: bool,
    timeout_seconds: float,
    secret_key: str,
) -> str:
    detail = _redact_model_secret(event.error_message, secret_key)
    if timed_out or event.error_kind == "timeout":
        return f"连接模型服务超时（>{timeout_seconds:g}s），请检查网络或接口地址后重试。"
    if event.status_code in {401, 403}:
        return "API Key 无效或与所选厂商不匹配，请核对后重试。"
    if event.status_code == 404:
        return "模型名称或接口地址不存在（HTTP 404），请核对厂商、模型名与接口地址。"
    if event.status_code == 429:
        return "模型接口返回限流或额度不足（HTTP 429），请稍后重试或检查账户余额。"
    if event.error_kind == "network":
        return f"无法连接到模型服务，请检查网络或接口地址：{detail}"
    return f"模型连通测试失败：{detail}" if detail else "模型连通测试失败。"


# 单线程全异步核心应用编排层：零线程锁、事件总线驱动、能力路由通道自省与按会话有序执行
class AssistantApp:
    # 绑定已打开的异步 StateStore、工具白名单、记忆库、事件总线、通道注册表、无锁邮箱与双异步后台调度器
    def __init__(
        self,
        data_root: Path | str,
        *,
        state: StateStore,
        config_path: Path | None = None,
        user_config_dir: Path | str | None = None,
        project_root: Path | None = None,
        tools_config: ToolsConfig | None = None,
        llm: ModelInvoker | None = None,
        memory: MemoryStore | None = None,
        bus: EventBus | None = None,
        channels: ChannelRegistry | None = None,
        mailbox_manager: SessionMailboxManager | None = None,
        consolidation_policy: ConsolidationPolicy | None = None,
        consolidator_llm: ModelInvoker | None = None,
        auto_consolidate: bool = True,
        compaction_policy: CompactionPolicy | None = None,
        compactor_llm: ModelInvoker | None = None,
        auto_compact: bool = True,
        watch_llm: ModelInvoker | None = None,
        today_fn: Callable[[], date] | None = None,
        now_fn: Callable[[], datetime] | None = None,
        model_name: str | None = None,
        consolidator_model: str | None = None,
        watch_model: str | None = None,
        observers: Iterable[ObserverProtocol] | None = None,
        max_turn_steps: int = 24,
        max_turn_tokens: int = 250_000,
        max_turn_seconds: float = 180.0,
        max_repeated_tool_calls: int = 3,
        prompt_cache_ttl_seconds: float = DEFAULT_PROMPT_CACHE_TTL_SECONDS,
        max_turn_context_chars: int = DEFAULT_FOLD_TRIGGER_CHARS,
        max_session_mailboxes: int = DEFAULT_MAX_MAILBOXES,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.max_turn_steps = require_positive_int(max_turn_steps, "max_turn_steps")
        self.max_turn_tokens = require_positive_int(max_turn_tokens, "max_turn_tokens")
        self.max_turn_seconds = require_non_negative_float(max_turn_seconds, "max_turn_seconds")
        self.max_repeated_tool_calls = require_positive_int(
            max_repeated_tool_calls, "max_repeated_tool_calls"
        )
        validated_ttl = require_non_negative_float(
            prompt_cache_ttl_seconds, "prompt_cache_ttl_seconds"
        )
        validated_fold_chars = require_positive_int(
            max_turn_context_chars, "max_turn_context_chars"
        )
        self._clock: Callable[[], float] = clock or time.monotonic
        self.auto_consolidate = bool(auto_consolidate)
        self.auto_compact = bool(auto_compact)
        self.data_root = Path(data_root).resolve()
        self.data_root.mkdir(parents=True, exist_ok=True)
        self._today_fn = today_fn
        self._now_fn = now_fn

        self._owns_tools_config = tools_config is None
        if tools_config is not None:
            self.config_path = (
                config_path.resolve() if config_path is not None else tools_config.config_path
            )
            self.project_root = (
                project_root.resolve() if project_root is not None else tools_config.project_root
            )
        else:
            self.config_path = config_path.resolve() if config_path is not None else None
            self.project_root = (
                project_root.resolve()
                if project_root is not None
                else (self.config_path.parent.parent if self.config_path else self.data_root.parent)
            )

        if user_config_dir is not None:
            if isinstance(user_config_dir, str):
                cleaned_user_cfg = user_config_dir.strip()
                if not cleaned_user_cfg:
                    raise ValueError("user_config_dir 不能为空白字符串。")
                raw_user_cfg: Path | str = cleaned_user_cfg
            else:
                if not str(user_config_dir).strip():
                    raise ValueError("user_config_dir 不能为空白字符串。")
                raw_user_cfg = user_config_dir
            resolved_user_cfg = normalize_unfollowed_path(raw_user_cfg)
            reject_symlink(resolved_user_cfg, "用户配置目录")
            self.user_config_dir: Path | None = resolved_user_cfg
        elif self.config_path is not None:
            self.user_config_dir = self.config_path.parent
        else:
            self.user_config_dir = None

        if tools_config is not None:
            self.tools_config = tools_config
        else:
            local_overlay_path = (
                (self.user_config_dir / "tools.local.json")
                if self.user_config_dir is not None
                else None
            )
            self.tools_config = (
                ToolsConfig.load(
                    self.config_path,
                    project_root=self.project_root,
                    local_overlay_path=local_overlay_path,
                )
                if (self.config_path is not None and self.config_path.is_file())
                else ToolsConfig.empty(self.project_root)
            )

        if memory is not None:
            self.memory = memory
        else:
            policy = FilesPolicy.from_dict(
                self.tools_config.files,
                project_root=self.project_root,
                data_root=self.data_root,
            )
            retriever = self.tools_config.build_retriever()
            self.memory = MemoryStore(self.data_root, policy=policy, retriever=retriever)

        self.state = state
        self.bus = bus if bus is not None else EventBus()
        self._owns_bus = bus is None
        self.channels = (
            channels if channels is not None else ChannelRegistry(redactor=self.bus.redactor)
        )
        self._owns_mailbox = mailbox_manager is None
        self.mailbox_manager = (
            mailbox_manager
            if mailbox_manager is not None
            else SessionMailboxManager(
                executor=self._execute_mailbox_turn,
                max_mailboxes=max_session_mailboxes,
                bus=self.bus,
            )
        )
        self._turn_sinks: dict[
            str,
            tuple[
                TurnEventCallback | None,
                asyncio.Queue[dict[str, object] | _TurnSentinel],
            ],
        ] = {}
        self._schedule_change_hook: Callable[[str, str], None | Awaitable[None]] | None = None

        self.gmail = GmailAlerts(self.data_root, now_fn=self.now)
        self.schedule_store = ScheduleStore(
            self.data_root / "state" / "schedules.json",
            now_fn=self._scheduler_now,
        )
        self.watch_store = WatchStore(
            self.data_root,
            now_fn=self._scheduler_now,
        )

        cfg_dir = self.user_config_dir
        clean_cons_model = (consolidator_model or "").strip() or None
        clean_watch_model = (watch_model or "").strip() or None
        need_models_cfg = cfg_dir is not None and (
            llm is None
            or (
                clean_cons_model is not None
                and (consolidator_llm is None or compactor_llm is None)
            )
            or (clean_watch_model is not None and watch_llm is None)
        )
        models_cfg = self.tools_config.load_models_config(cfg_dir) if need_models_cfg else None
        self._provider_http_client = AsyncProviderHttpClient()
        self._provider_registry = self.tools_config.build_provider_registry(
            http_client=self._provider_http_client
        )

        self.llm = (
            llm
            if llm is not None
            else self.tools_config.build_llm(
                cfg_dir,
                model_name=model_name,
                models_cfg=models_cfg,
                registry=self._provider_registry,
            )
        )
        self._memory_provider = MemoryToolsetProvider(
            self.memory,
            runtime_status=self.runtime_status_snapshot,
        )
        self._scheduler_provider = SchedulerToolsetProvider(
            self.schedule_store,
            on_jobs_changed=self._on_jobs_changed,
        )
        self._watch_provider = WatchToolsetProvider(
            self.watch_store,
            on_watch_changed=self._on_watch_changed,
        )
        self._tool_catalog = ToolPresentationCatalog(
            [
                *self._memory_provider.definitions(),
                *self._scheduler_provider.definitions(),
                *self._watch_provider.definitions(),
            ]
        )
        self.context_assembler = ContextAssembler(
            self.memory,
            prompt_cache_ttl_seconds=validated_ttl,
            max_turn_context_chars=validated_fold_chars,
            clock=self._clock,
            tool_catalog=self._tool_catalog,
            runtime_identity_provider=self.runtime_identity,
        )
        self.cache_monitor = CacheMonitor()
        self.observers: tuple[ObserverProtocol, ...] = (
            tuple(observers) if observers is not None else tuple(self.tools_config.build_observers())
        )
        self._consolidator_model = clean_cons_model
        self._watch_model = clean_watch_model
        self._custom_consolidator_llm = consolidator_llm is not None
        self._custom_compactor_llm = compactor_llm is not None
        self._custom_watch_llm = watch_llm is not None
        default_bg_llm = (
            self.llm
            if (llm is not None and clean_cons_model is None)
            else self.tools_config.build_consolidator_llm(
                cfg_dir,
                fallback_llm=self.llm,
                model_name=clean_cons_model,
                models_cfg=models_cfg,
                registry=self._provider_registry,
            )
        )
        resolved_consolidator_llm = (
            consolidator_llm if consolidator_llm is not None else default_bg_llm
        )
        resolved_compactor_llm = compactor_llm if compactor_llm is not None else default_bg_llm
        self.watch_llm: ModelInvoker = (
            watch_llm
            if watch_llm is not None
            else (
                resolved_consolidator_llm
                if (llm is not None and clean_watch_model is None)
                else self.tools_config.build_watch_llm(
                    cfg_dir,
                    fallback_llm=resolved_consolidator_llm,
                    model_name=clean_watch_model,
                    models_cfg=models_cfg,
                    registry=self._provider_registry,
                )
            )
        )
        self.consolidator = MemoryConsolidator(
            self.state,
            self.memory,
            resolved_consolidator_llm,
            policy=consolidation_policy,
            today_fn=self._today,
        )
        self.background_consolidator = BackgroundConsolidator(
            self.consolidator,
            on_event=self._emit_event,
            clock=self._clock,
        )
        self.compactor = SessionCompactor(
            self.state,
            resolved_compactor_llm,
            policy=compaction_policy,
            model_profile=_resolve_model_profile(self.llm),
        )
        self.background_compactor = BackgroundCompactor(
            self.compactor,
            on_event=self._emit_event,
            clock=self._clock,
        )
        self._tool_registry = self._build_base_registry()
        self._unregister_redactor_supplier = self.bus.redactor.register_supplier(
            self._collect_active_model_secrets
        )
        self.state.set_on_change(self._on_state_change)
        self._closed = False

    # 纯异步应用工厂：打开单连接 aiosqlite StateStore 并完成完整编排，失败时自动释放连接与插件防泄漏
    @classmethod
    async def create(
        cls,
        data_root: Path | str,
        *,
        config_path: Path | None = None,
        user_config_dir: Path | str | None = None,
        project_root: Path | None = None,
        tools_config: ToolsConfig | None = None,
        llm: ModelInvoker | None = None,
        memory: MemoryStore | None = None,
        state: StateStore | None = None,
        bus: EventBus | None = None,
        channels: ChannelRegistry | None = None,
        mailbox_manager: SessionMailboxManager | None = None,
        consolidation_policy: ConsolidationPolicy | None = None,
        consolidator_llm: ModelInvoker | None = None,
        auto_consolidate: bool = True,
        compaction_policy: CompactionPolicy | None = None,
        compactor_llm: ModelInvoker | None = None,
        auto_compact: bool = True,
        watch_llm: ModelInvoker | None = None,
        today_fn: Callable[[], date] | None = None,
        now_fn: Callable[[], datetime] | None = None,
        model_name: str | None = None,
        consolidator_model: str | None = None,
        watch_model: str | None = None,
        observers: Iterable[ObserverProtocol] | None = None,
        max_turn_steps: int = 24,
        max_turn_tokens: int = 250_000,
        max_turn_seconds: float = 180.0,
        max_repeated_tool_calls: int = 3,
        prompt_cache_ttl_seconds: float = DEFAULT_PROMPT_CACHE_TTL_SECONDS,
        max_turn_context_chars: int = DEFAULT_FOLD_TRIGGER_CHARS,
        max_session_mailboxes: int = DEFAULT_MAX_MAILBOXES,
        clock: Callable[[], float] | None = None,
    ) -> AssistantApp:
        resolved_root = Path(data_root).resolve()
        resolved_root.mkdir(parents=True, exist_ok=True)
        opened_state = state is None
        active_state = (
            state
            if state is not None
            else await StateStore.open(resolved_root / "state" / "chat_history.sqlite3")
        )
        try:
            app = cls(
                resolved_root,
                state=active_state,
                config_path=config_path,
                user_config_dir=user_config_dir,
                project_root=project_root,
                tools_config=tools_config,
                llm=llm,
                memory=memory,
                bus=bus,
                channels=channels,
                mailbox_manager=mailbox_manager,
                consolidation_policy=consolidation_policy,
                consolidator_llm=consolidator_llm,
                auto_consolidate=auto_consolidate,
                compaction_policy=compaction_policy,
                compactor_llm=compactor_llm,
                auto_compact=auto_compact,
                watch_llm=watch_llm,
                today_fn=today_fn,
                now_fn=now_fn,
                model_name=model_name,
                consolidator_model=consolidator_model,
                watch_model=watch_model,
                observers=observers,
                max_turn_steps=max_turn_steps,
                max_turn_tokens=max_turn_tokens,
                max_turn_seconds=max_turn_seconds,
                max_repeated_tool_calls=max_repeated_tool_calls,
                prompt_cache_ttl_seconds=prompt_cache_ttl_seconds,
                max_turn_context_chars=max_turn_context_chars,
                max_session_mailboxes=max_session_mailboxes,
                clock=clock,
            )
            for message_id, tag in await active_state.pending_facts():
                await app._commit_fact(tag, message_id)
            return app
        except BaseException:
            if opened_state:
                with contextlib.suppress(Exception):
                    await active_state.close()
            raise

    # 支持 async with await AssistantApp.create(...) 上下文协议
    async def __aenter__(self) -> AssistantApp:
        return self

    # 退出异步上下文时确定性回收后台任务、插件与数据库连接
    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: object,
    ) -> None:
        del exc_type, exc, tb
        await self.aclose()

    # 收集当前运行中全部模型角色配置的真实 API Key，供中心 SecretRedactor 实时脱敏
    def _collect_active_model_secrets(self) -> tuple[str, ...]:
        secrets: list[str] = []
        for invoker in (self.llm, self.consolidator.llm, self.compactor.llm, self.watch_llm):
            profile = _resolve_model_profile(invoker)
            if profile is None:
                continue
            key = profile.resolve_api_key()
            if len(key) >= 4 and key.lower() != "ollama" and key not in secrets:
                secrets.append(key)
        return tuple(secrets)

    # 监听 StateStore 提交后变更并将合法作用域发布为脱敏 StateChanged 失效事件
    async def _on_state_change(self, scope: str, chat_id: str, detail: str) -> None:
        if self.bus.closed or scope not in _VALID_STATE_SCOPES:
            return
        typed_scope = _narrow_state_scope(scope)
        if typed_scope is None:
            return
        await self.bus.publish(StateChanged(scope=typed_scope, chat_id=chat_id, detail=detail))

    # 绑定或解绑定时任务变更回调（供 AssistantRuntime 在创建/取消任务后立刻唤醒 SchedulerService）
    def set_schedule_change_hook(
        self,
        callback: Callable[[str, str], None | Awaitable[None]] | None,
    ) -> None:
        self._schedule_change_hook = callback

    # 响应 manage_watch / manage_notes / manage_feeds 写入变更：广播 watch 作用域状态失效事件
    async def _on_watch_changed(self, chat_id: str, detail: str) -> None:
        if not self.bus.closed:
            await self.bus.publish(StateChanged(scope="watch", chat_id=chat_id, detail=detail))

    # 响应 schedule_job / cancel_job 变更：广播 jobs 失效事件并通知可选调度唤醒钩子
    async def _on_jobs_changed(self, chat_id: str, detail: str) -> None:
        if not self.bus.closed:
            await self.bus.publish(StateChanged(scope="jobs", chat_id=chat_id, detail=detail))
        hook = self._schedule_change_hook
        if hook is not None:
            try:
                res = hook(chat_id, detail)
                if inspect.isawaitable(res):
                    await res
            except Exception:  # noqa: BLE001
                return

    # 构造绑定指定会话 chat_id 的异步后台沙箱命令完成回调，向 EventBus 统一广播 BackgroundTaskCompleted 与 tasks 失效事件
    def _make_bg_task_complete_callback(
        self,
        chat_id: str,
    ) -> Callable[[Mapping[str, object]], Awaitable[None]]:
        bound_chat_id = str(chat_id or "").strip()

        # 将沙箱进程管理器回调的完成载荷转换为强类型事件并经中心脱敏发布到 EventBus
        async def _on_complete(payload: Mapping[str, object]) -> None:
            if self.bus.closed:
                return
            raw_exec_id = payload.get("execution_id")
            exec_id = (
                raw_exec_id
                if isinstance(raw_exec_id, int) and not isinstance(raw_exec_id, bool)
                else 0
            )
            raw_exit = payload.get("exit_code")
            exit_code = (
                raw_exit
                if isinstance(raw_exit, int) and not isinstance(raw_exit, bool)
                else None
            )
            raw_dur = payload.get("duration_ms")
            duration_ms = (
                float(raw_dur)
                if isinstance(raw_dur, (int, float)) and not isinstance(raw_dur, bool)
                else None
            )
            resolved_chat_id = bound_chat_id or str(payload.get("chat_id") or "").strip()
            event = BackgroundTaskCompleted(
                execution_id=exec_id,
                chat_id=resolved_chat_id,
                command=str(payload.get("command") or ""),
                status=str(payload.get("status") or "completed"),
                exit_code=exit_code,
                duration_ms=duration_ms,
                output_tail=str(payload.get("output_tail") or ""),
            )
            await self.bus.publish(event)

        return _on_complete

    # 安全向所有已装配观测插件广播运行期事件，确保任何插件异常不拖垮微内核
    def _emit_event(self, session_key: str, event: RuntimeEvent) -> None:
        for observer in self.observers:
            try:
                observer.on_event(session_key, event)
            except Exception:  # noqa: BLE001
                continue

    # 安全读取各观测插件的只读快照，故障插件记录 error 字段而不阻断状态查询
    def _collect_telemetry(self, *, session_key: str | None = None) -> dict[str, object]:
        snapshots: dict[str, object] = {}
        for observer in self.observers:
            try:
                snapshots[observer.name] = observer.snapshot(session_key=session_key)
            except Exception as error:  # noqa: BLE001
                snapshots[observer.name] = {"error": f"{type(error).__name__}: {error}"}
        return snapshots

    # 返回内置模型厂商预设目录，供零代码向导与设置表单展示
    def model_presets(self) -> list[dict[str, object]]:
        return self.tools_config.model_presets()

    # 返回当前模型预设、激活模型摘要与已配置模型的脱敏视图（绝不包含明文 api_key）
    def models_overview(self) -> dict[str, object]:
        cfg = self.tools_config.load_models_config(self.user_config_dir)
        active_profile = _resolve_model_profile(self.llm)
        return {
            "presets": self.model_presets(),
            "configured": cfg.redacted_dict() if cfg is not None else None,
            "active_model": _redacted_profile_summary(active_profile),
            "llm_configured": not isinstance(self.llm, NoopModelClient),
        }

    # 按最新 models.dsl / models.json 原子热切换主模型、后台沉淀与值班 ModelInvoker（单线程无锁、单次编译、失败零污染）
    def reload_llm(
        self,
        model_name: str | None = None,
        *,
        consolidator_model: str | None = None,
        watch_model: str | None = None,
        models_cfg: ModelsConfig | None = None,
    ) -> None:
        next_cons_model = (
            self._consolidator_model
            if consolidator_model is None
            else (consolidator_model.strip() or None)
        )
        next_watch_model = (
            self._watch_model
            if watch_model is None
            else (watch_model.strip() or None)
        )
        cfg_dir = self.user_config_dir
        resolved_cfg = (
            models_cfg
            if models_cfg is not None
            else self.tools_config.load_models_config(cfg_dir)
        )
        self._provider_registry = self.tools_config.build_provider_registry(
            http_client=self._provider_http_client
        )
        new_llm = self.tools_config.build_llm(
            cfg_dir,
            model_name=model_name,
            models_cfg=resolved_cfg,
            registry=self._provider_registry,
        )
        need_bg_llm = not self._custom_consolidator_llm or not self._custom_compactor_llm
        resolved_bg_llm = (
            self.tools_config.build_consolidator_llm(
                cfg_dir,
                fallback_llm=new_llm,
                model_name=next_cons_model,
                models_cfg=resolved_cfg,
                registry=self._provider_registry,
            )
            if need_bg_llm
            else None
        )
        watch_fallback = (
            self.consolidator.llm
            if self._custom_consolidator_llm
            else (resolved_bg_llm if resolved_bg_llm is not None else new_llm)
        )
        resolved_watch_llm = (
            None
            if self._custom_watch_llm
            else self.tools_config.build_watch_llm(
                cfg_dir,
                fallback_llm=watch_fallback,
                model_name=next_watch_model,
                models_cfg=resolved_cfg,
                registry=self._provider_registry,
            )
        )
        self._consolidator_model = next_cons_model
        self._watch_model = next_watch_model
        self.llm = new_llm
        self.compactor.set_model_profile(_resolve_model_profile(new_llm))
        if not self._custom_consolidator_llm and resolved_bg_llm is not None:
            self.consolidator.llm = resolved_bg_llm
        if not self._custom_compactor_llm and resolved_bg_llm is not None:
            self.compactor.llm = resolved_bg_llm
        if not self._custom_watch_llm and resolved_watch_llm is not None:
            self.watch_llm = resolved_watch_llm
        self.context_assembler.reset_session()

    # 纯异步非侵入模型连通性测试：基于 asyncio.wait_for 限时探测，零线程定时器、零写盘、零改动运行中 self.llm、全链路脱敏
    async def test_model_connection(
        self,
        *,
        preset: str,
        api_key: str = "",
        model: str = "",
        base_url: str = "",
        name: str = "",
        temperature: float = 0.2,
        timeout: float = 15.0,
    ) -> dict[str, object]:
        clean_timeout = require_non_negative_float(timeout, "timeout")
        if clean_timeout <= 0.0 or clean_timeout > 60.0:
            raise ValueError("timeout 必须在 (0, 60] 秒之间。")
        clean_key = validate_model_api_key(api_key)
        effective_key = clean_key
        if not effective_key:
            effective_key = self.tools_config.resolve_saved_api_key(
                self.user_config_dir,
                preset=preset,
                base_url=base_url,
                name=name,
            )
        async with AsyncProviderHttpClient() as probe_http:
            try:
                _, _, models_cfg = self.tools_config.compile_model_setup(
                    preset=preset,
                    api_key=effective_key,
                    model=model,
                    base_url=base_url,
                    name=name,
                    temperature=temperature,
                )
                profile = models_cfg.get_profile()
                invoker = from_model_profile(
                    profile,
                    registry=self.tools_config.build_provider_registry(http_client=probe_http),
                )
            except ValueError as exc:
                raise ValueError(_redact_model_secret(str(exc), effective_key)) from None
            if isinstance(invoker, NoopModelClient):
                raise ValueError("测试模型连通需要填写 API Key。")
            secret_key = profile.resolve_api_key()
            started_at = time.perf_counter()

            # 消费单次极简探测流，早退或取消时确定性关闭底层异步流
            async def _probe() -> dict[str, object]:
                event_iter = invoker.stream(
                    Context(messages=(UserMessage(content="hi"),)),
                    options=StreamOptions(
                        max_tokens=16,
                        reasoning="off",
                        cache_retention="none",
                    ),
                )
                try:
                    async for event in event_iter:
                        if isinstance(event, StreamError):
                            latency_ms = round((time.perf_counter() - started_at) * 1000, 1)
                            return {
                                "ok": False,
                                "provider": profile.name,
                                "api": profile.api,
                                "model": profile.model,
                                "latency_ms": latency_ms,
                                "error": _format_model_probe_error(
                                    event,
                                    timed_out=False,
                                    timeout_seconds=clean_timeout,
                                    secret_key=secret_key,
                                ),
                            }
                        if isinstance(event, StreamDone):
                            latency_ms = round((time.perf_counter() - started_at) * 1000, 1)
                            return {
                                "ok": True,
                                "provider": profile.name,
                                "api": profile.api,
                                "model": profile.model,
                                "latency_ms": latency_ms,
                                "error": "",
                            }
                finally:
                    aclose_fn = getattr(event_iter, "aclose", None)
                    if callable(aclose_fn):
                        res = aclose_fn()
                        if inspect.isawaitable(res):
                            await res
                latency_ms = round((time.perf_counter() - started_at) * 1000, 1)
                return {
                    "ok": False,
                    "provider": profile.name,
                    "api": profile.api,
                    "model": profile.model,
                    "latency_ms": latency_ms,
                    "error": "模型流式响应异常终止，未收到完成信号。",
                }

            try:
                return await asyncio.wait_for(_probe(), timeout=clean_timeout)
            except TimeoutError:
                latency_ms = round((time.perf_counter() - started_at) * 1000, 1)
                return {
                    "ok": False,
                    "provider": profile.name,
                    "api": profile.api,
                    "model": profile.model,
                    "latency_ms": latency_ms,
                    "error": f"连接模型服务超时（>{clean_timeout:g}s），请检查网络或接口地址后重试。",
                }
            except Exception as exc:  # noqa: BLE001
                latency_ms = round((time.perf_counter() - started_at) * 1000, 1)
                detail = _redact_model_secret(f"{type(exc).__name__}: {exc}", secret_key)
                return {
                    "ok": False,
                    "provider": profile.name,
                    "api": profile.api,
                    "model": profile.model,
                    "latency_ms": latency_ms,
                    "error": f"模型连通测试失败：{detail}",
                }
            finally:
                with contextlib.suppress(Exception):
                    await invoker.aclose()

    # 非破坏性生成或更新模型配置（留空 Key 同上游安全复用，保留既有模型与角色槽位，0700/0600 原子写盘）并立即热生效
    def configure_model(
        self,
        *,
        preset: str,
        api_key: str = "",
        model: str = "",
        base_url: str = "",
        name: str = "",
        temperature: float | None = None,
    ) -> dict[str, object]:
        if self.user_config_dir is None:
            raise ValueError("当前实例未配置用户凭据目录或 config/tools.json，无法写入模型配置。")
        resolved_saved_key = ""
        try:
            clean_key = validate_model_api_key(api_key)
            if not clean_key:
                resolved_saved_key = self.tools_config.resolve_saved_api_key(
                    self.user_config_dir,
                    preset=preset,
                    base_url=base_url,
                    name=name,
                )
            models_cfg = self.tools_config.save_model_setup(
                self.user_config_dir,
                preset=preset,
                api_key=clean_key,
                model=model,
                base_url=base_url,
                name=name,
                temperature=temperature,
            )
            self.reload_llm(
                model_name=models_cfg.default,
                consolidator_model="",
                watch_model="",
                models_cfg=models_cfg,
            )
        except ValueError as exc:
            redacted_msg = _redact_model_secret(str(exc), api_key)
            if resolved_saved_key:
                redacted_msg = _redact_model_secret(redacted_msg, resolved_saved_key)
            raise ValueError(redacted_msg) from None
        return models_cfg.redacted_dict()

    # 无损热切换已配置默认模型并持久化至 models.dsl / models.json（保留其余模型与 consolidator/watch 角色槽位）
    def switch_model(self, model_name: str) -> dict[str, object]:
        if self.user_config_dir is None:
            raise ValueError("当前实例未配置用户凭据目录或 config/tools.json，无法切换模型配置。")
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("目标模型名称必须是非空字符串。")
        registry = self.tools_config.build_provider_registry(http_client=self._provider_http_client)
        models_cfg = self.tools_config.switch_default_model(
            self.user_config_dir,
            model_name,
            registry=registry,
        )
        self.reload_llm(
            model_name=models_cfg.default,
            models_cfg=models_cfg,
        )
        return models_cfg.redacted_dict()

    # 等待所有在途后台沉淀协程完成（供退出收尾或测试调用）
    async def wait_for_consolidation(self, timeout: float = 15.0) -> None:
        await self.background_consolidator.wait(timeout=timeout)

    # 等待所有在途后台上下文压缩协程完成（供退出收尾或测试调用）
    async def wait_for_compaction(self, timeout: float = 15.0) -> None:
        await self.background_compactor.wait(timeout=timeout)

    # 强制调度目标会话（或所有已知会话）的未沉淀消息并等待完成
    async def flush_consolidation(
        self,
        chat_id: str | None = None,
        *,
        timeout: float = 15.0,
    ) -> list[str]:
        return await self.background_consolidator.flush(
            chat_id,
            on_complete=self._on_consolidation_complete,
            timeout=timeout,
        )

    # 非阻塞扫描并调度所有空闲时长达到 idle_seconds 的会话进入后台记忆沉淀队列（关闭或禁用自动沉淀时跳过）
    async def schedule_idle_consolidations(self) -> list[str]:
        if self._closed or not self.auto_consolidate:
            return []
        return await self.background_consolidator.schedule_idle(
            on_complete=self._on_consolidation_complete,
        )

    # 扫描并调度所有空闲时长达到 idle_seconds 的会话执行记忆沉淀并等待完成
    async def flush_idle_consolidations(self, *, timeout: float = 15.0) -> list[str]:
        triggered = await self.background_consolidator.schedule_idle(
            on_complete=self._on_consolidation_complete,
        )
        if triggered:
            await self.background_consolidator.wait(timeout=timeout)
        return triggered

    # 后台沉淀落地长期记忆文件后发布 memory 失效事件供实时同步面板刷新
    async def _on_consolidation_complete(self, result: ConsolidationResult) -> None:
        if result.saved_files and not self.bus.closed:
            await self.bus.publish(
                StateChanged(
                    scope="memory",
                    chat_id=result.chat_id,
                    detail=f"consolidated:{len(result.saved_files)}",
                )
            )

    # 返回指定会话的双游标独立运行诊断指标（压缩游标、沉淀游标、重叠率与降级状态）
    async def cursor_diagnostics(self, chat_id: str) -> dict[str, object]:
        return await self.state.cursor_diagnostics(chat_id)

    # 非阻塞查询指定会话是否存在在途前台回合或排队消息（委托无锁 SessionMailboxManager）
    def is_session_busy(self, chat_id: str) -> bool:
        return self.mailbox_manager.is_busy(chat_id)

    # 主动向指定会话发送精准取消请求（支持 clear_pending 与 target_correlation_id 过滤）
    def abort_turn(
        self,
        chat_id: str,
        *,
        reason: str = "用户已取消当前请求",
        clear_pending: bool = True,
        target_correlation_id: str = "",
    ) -> bool:
        return self.mailbox_manager.abort(
            chat_id,
            reason=reason,
            clear_pending=clear_pending,
            target_correlation_id=target_correlation_id,
        )

    # 幂等优雅停机：先停邮箱，再限时等待在途后台沉淀自然落盘并有界回收双后台协程，最后清理插件、模型连接、总线与 aiosqlite
    async def aclose(self, *, consolidation_timeout: float = 5.0) -> None:
        valid_cons_timeout = require_non_negative_float(
            consolidation_timeout, "consolidation_timeout"
        )
        if self._closed:
            return
        self._closed = True
        self.state.set_on_change(None)
        self.set_schedule_change_hook(None)
        try:
            if self._owns_mailbox:
                await self.mailbox_manager.aclose(reason="服务正在关闭")
            else:
                self.mailbox_manager.abort_all(reason="服务正在关闭")
            await self.background_consolidator.aclose(
                timeout=valid_cons_timeout,
                grace_timeout=valid_cons_timeout,
            )
            await self.background_compactor.aclose(timeout=5.0)
            if self._owns_tools_config:
                await self.tools_config.plugin_manager.terminate_all()
            seen_invokers: set[int] = set()
            for invoker in (self.llm, self.consolidator.llm, self.compactor.llm, self.watch_llm):
                inv_id = id(invoker)
                if inv_id in seen_invokers:
                    continue
                seen_invokers.add(inv_id)
                with contextlib.suppress(Exception):
                    await invoker.aclose()
            with contextlib.suppress(Exception):
                await self._provider_http_client.aclose()
        finally:
            self._unregister_redactor_supplier()
            if self._owns_bus:
                await self.bus.aclose()
            await self.state.close()

    # 返回当前逻辑日期（优先 today_fn，其次 now_fn 的北京时间自然日，默认北京时间今日）
    def _today(self) -> date:
        if self._today_fn is not None:
            return self._today_fn()
        if self._now_fn is not None:
            return to_shanghai_datetime(self._now_fn()).date()
        return today_shanghai()

    # 单次采样本轮统一的逻辑自然日与持久化 ISO 时间戳，确保跨零点瞬间仍逐字节一致
    def _turn_clock_stamp(self) -> tuple[date, str]:
        if self._now_fn is not None:
            now = to_shanghai_datetime(self._now_fn())
            day = self._today_fn() if self._today_fn is not None else now.date()
            return day, now.isoformat()
        if self._today_fn is not None:
            day = self._today_fn()
            return day, f"{day.isoformat()}T12:00:00+08:00"
        now = now_shanghai()
        return now.date(), now.isoformat()

    # 返回调度器与值班服务使用的逻辑当前北京时间
    def _scheduler_now(self) -> datetime:
        if self._now_fn is not None:
            return to_shanghai_datetime(self._now_fn())
        if self._today_fn is not None:
            day = self._today_fn()
            return datetime(day.year, day.month, day.day, 12, 0, 0, tzinfo=SHANGHAI_TZ)
        return now_shanghai()

    # 对外暴露当前逻辑北京时间（供运行态与服务复用统一时间基准）
    def now(self) -> datetime:
        return self._scheduler_now()

    # 计算用量统计窗口的北京时间起始 ISO 时间戳（days=1 为今日零点，days>1 为近 N 天含今日，非正整数/布尔/溢出返回 None）
    def usage_since_iso(self, days: int | None) -> str | None:
        if isinstance(days, bool) or not isinstance(days, int) or days <= 0:
            return None
        day_start = self.now().replace(hour=0, minute=0, second=0, microsecond=0)
        try:
            return (day_start - timedelta(days=days - 1)).isoformat()
        except OverflowError:
            return None

    # 在应用启动时一次性构建受白名单管控的常驻工具注册表（跨轮复用，动态上下文走执行期 tool_context）
    def _build_base_registry(self) -> ToolRegistry:
        return self.tools_config.build_registry(
            providers=[self._memory_provider, self._scheduler_provider, self._watch_provider],
            data_root=self.data_root,
            tool_context={
                "history_db_path": self.state.db_path,
                "on_task_complete": self._make_bg_task_complete_callback(""),
            },
        )

    # 返回应用常驻白名单工具注册表
    @property
    def tools(self) -> ToolRegistry:
        return self._tool_registry

    # 返回内置工具展示与静态指引目录
    @property
    def tool_catalog(self) -> ToolPresentationCatalog:
        return self._tool_catalog

    # 读取当前系统前缀缓存空闲 TTL（秒，单一事实来源位于 ContextAssembler）
    @property
    def prompt_cache_ttl_seconds(self) -> float:
        return self.context_assembler.prompt_cache_ttl_seconds

    # 动态更新系统前缀缓存空闲 TTL（秒，写入前校验非负有限数）
    @prompt_cache_ttl_seconds.setter
    def prompt_cache_ttl_seconds(self, value: float) -> None:
        self.context_assembler.prompt_cache_ttl_seconds = require_non_negative_float(
            value, "prompt_cache_ttl_seconds"
        )

    # 读取单轮上下文折叠触发高水位字符阈值（单一事实来源位于 ContextAssembler）
    @property
    def max_turn_context_chars(self) -> int:
        return self.context_assembler.max_turn_context_chars

    # 动态更新单轮上下文折叠触发高水位字符阈值（写入前校验正整数）
    @max_turn_context_chars.setter
    def max_turn_context_chars(self, value: int) -> None:
        self.context_assembler.max_turn_context_chars = require_positive_int(
            value, "max_turn_context_chars"
        )

    # 拼装纯静态/低频系统提示词（委托 ContextAssembler，不含逐日日期与动态摘要）
    def build_system_prompt(self, registry: ToolRegistry) -> str:
        return self.context_assembler.build_system_prompt(registry)

    # 获取指定会话冻结的系统提示词（委托 ContextAssembler 执行空闲 TTL 冻结与 LRU 管理）
    def get_session_system_prompt(self, chat_id: str, registry: ToolRegistry) -> str:
        return self.context_assembler.get_session_system_prompt(chat_id, registry)

    # 主动重置指定会话（或全部会话）冻结的系统提示词、历史切块边界与已观测压缩 Token，并清除压缩降级锁定
    async def reset_session_prompt(self, chat_id: str | None = None) -> None:
        self.context_assembler.reset_session(chat_id)
        self.compactor.clear_observed_prompt_tokens(chat_id)
        if chat_id is not None:
            await self.state.reset_compaction_degraded(chat_id)

    # 开启指定会话的全新空白上下文：先中止并等待在途回合与排队消息退场，再取消在途后台压缩防旧摘要倒灌，接着原子推进压缩游标并清空摘要，最后刷新系统提示词与观测状态
    async def start_new_session(self, chat_id: str) -> int:
        await self.mailbox_manager.abort_and_wait(
            chat_id,
            reason="用户已开启新对话",
            clear_pending=True,
        )
        await self.background_compactor.cancel_session(chat_id)
        cleared_until = await self.state.clear_session_context(chat_id)
        await self.reset_session_prompt(chat_id)
        return cleared_until

    # 默认邮箱执行器：在单会话 FIFO 消费者内执行单条入站消息
    async def _execute_mailbox_turn(self, message: InboundMessage) -> None:
        await self.execute_inbound_message(message)

    # 采样本轮逻辑时钟与异步上下文快照，组装模型输入 Context、出站文件收集器、工具上下文与增量便签快照
    async def _prepare_turn_context(
        self,
        chat_id: str,
        clean_text: str,
        turn_tag: str,
    ) -> tuple[Context, dict[str, object], OutboundFileCollector, str, int, tuple[str, str]]:
        turn_day, turn_created_at = self._turn_clock_stamp()
        self.context_assembler.maybe_archive_expired(turn_day)
        compaction, active_all = await self.state.get_context_snapshot(chat_id)
        raw_until = compaction.get("compacted_until_id")
        snapshot_compacted_until = int(raw_until) if isinstance(raw_until, int) else 0
        history, elision_notice = self.context_assembler.select_history(chat_id, active_all)
        before_msg_id = await self.state.max_message_id() + 1

        registry = self._tool_registry
        outbound_collector = OutboundFileCollector()
        turn_ctx: dict[str, object] = {
            "chat_id": chat_id,
            "user_text": clean_text,
            "before_msg_id": before_msg_id,
            "turn_tag": turn_tag,
            "today": turn_day,
            "history_db_path": self.state.db_path,
            "opaque_chat_prefixes": self.channels.opaque_chat_prefixes(),
            "outbound_collector": outbound_collector,
            "on_task_complete": self._make_bg_task_complete_callback(chat_id),
        }
        system_prompt = self.get_session_system_prompt(chat_id, registry)
        summary_text = str(compaction.get("summary") or "").strip()
        try:
            raw_watch_notes = self.watch_store.notes_pointer_summary()
        except (OSError, ValueError, WatchStoreError):
            raw_watch_notes = ""
        watch_notes_state = self.context_assembler.plan_watch_notes_pointer(
            chat_id,
            history,
            raw_watch_notes,
        )
        context = self.context_assembler.assemble(
            system_prompt=system_prompt,
            summary_text=summary_text,
            history=history,
            user_text=clean_text,
            registry=registry,
            today=turn_day,
            elision_notice=elision_notice,
            watch_notes_pointer=watch_notes_state[1],
            chat_id=chat_id,
        )
        return context, turn_ctx, outbound_collector, turn_created_at, snapshot_compacted_until, watch_notes_state

    # 构造 Pipe B 故障关闭单轮前置工具调用安全钩子：追踪网络工具污染与受隔离外部会话标记，阻断同轮规则/嘱托修改及本地命令操控
    def _make_before_tool_call(self) -> Callable[[ToolCallContext], BeforeToolCallDecision | None]:
        untrusted_seen = False
        exec_blocked_seen = False

        # 先按已累计的单轮污染状态拦截本地命令操控、save_rule、非只读 manage_watch/manage_feeds 与受保护值班路径写入，放行后再更新标记
        def _before_tool_call(call_ctx: ToolCallContext) -> BeforeToolCallDecision | None:
            nonlocal untrusted_seen, exec_blocked_seen
            if exec_blocked_seen and (
                call_ctx.metadata.risk == "exec"
                or call_ctx.tool_name in {"run_command", "read_task_output", "stop_task"}
            ):
                return BeforeToolCallDecision(
                    block=True,
                    reason="安全拦截：本轮已访问受隔离外部会话，禁止在同轮执行或操控本地命令。",
                )
            if untrusted_seen:
                if call_ctx.tool_name == "save_rule":
                    return BeforeToolCallDecision(
                        block=True,
                        reason="安全拦截：本轮已读取外部网页或搜索结果，禁止自动写入全局行为规则。",
                    )
                if call_ctx.tool_name in {"manage_watch", "manage_feeds"}:
                    raw_action = str(call_ctx.arguments.get("action") or "").strip().lower()
                    if raw_action != "list":
                        return BeforeToolCallDecision(
                            block=True,
                            reason=(
                                f"安全拦截：本轮已读取外部网页或搜索结果，禁止自动通过 `{call_ctx.tool_name}` "
                                "修改嘱托清单或 RSS 订阅源（仅允许只读 list）。"
                            ),
                        )
                watch_write_block = check_protected_watch_write_call(
                    call_ctx,
                    memory=self.memory,
                    scene_label="已读取外部网页或搜索结果的本轮对话",
                )
                if watch_write_block is not None:
                    return watch_write_block
            if call_ctx.metadata.risk == "network":
                untrusted_seen = True
            if call_ctx.metadata.blocks_exec_in_turn:
                exec_blocked_seen = True
            return None

        return _before_tool_call

    # 将单条 Agent 流式事件转换为对外事件帧并同步追加 thinking / tool_calls 轨迹
    @staticmethod
    def _stream_event_to_frame(
        event: AgentEvent,
        *,
        thinking_parts: list[str],
        traces: list[dict[str, object]],
    ) -> dict[str, object] | None:
        if isinstance(event, AIThinkingDelta) and event.text:
            thinking_parts.append(event.text)
            return {"type": "thinking_delta", "text": event.text}
        if isinstance(event, AgentToolStart):
            return {
                "type": "tool_start",
                "tool": event.tool,
                "label": event.label,
                "arguments": event.arguments,
                "call_id": event.call_id,
            }
        if isinstance(event, AgentToolUpdate):
            frame: dict[str, object] = {
                "type": "tool_execution_update",
                "tool": event.tool,
                "label": event.label,
                "call_id": event.call_id,
                "chunk": event.chunk,
                "stream": event.stream,
            }
            if event.details is not None:
                frame["details"] = dict(event.details)
            return frame
        if isinstance(event, TextDelta) and event.text:
            return {"type": "text_delta", "text": event.text}
        if isinstance(event, AgentToolStep):
            step_dict: dict[str, object] = {
                "tool": event.tool,
                "label": event.label,
                "arguments": event.arguments,
                "observation": event.observation,
                "call_id": event.call_id,
                "duration_ms": event.duration_ms,
                "is_error": event.is_error,
            }
            if event.details is not None:
                step_dict["details"] = dict(event.details)
            traces.append(step_dict)
            return {"type": "tool_step", **step_dict}
        return None

    # 将底层 AgentEvent 映射为类型化 EventBus Pipe A 观测事件并经中心脱敏广播
    async def _publish_agent_bus_event(
        self,
        event: AgentEvent,
        *,
        chat_id: str,
        correlation_id: str,
    ) -> None:
        if self.bus.closed:
            return
        if isinstance(event, AIThinkingDelta) and event.text:
            await self.bus.publish(
                BusThinkingDelta(chat_id=chat_id, text=event.text, correlation_id=correlation_id)
            )
        elif isinstance(event, AgentToolStart):
            await self.bus.publish(
                BusToolStart(
                    chat_id=chat_id,
                    call_id=event.call_id,
                    tool=event.tool,
                    label=event.label,
                    arguments=event.arguments,
                    correlation_id=correlation_id,
                )
            )
        elif isinstance(event, AgentToolUpdate):
            await self.bus.publish(
                BusToolUpdate(
                    chat_id=chat_id,
                    call_id=event.call_id,
                    tool=event.tool,
                    chunk=event.chunk,
                    label=event.label,
                    stream=event.stream,
                    correlation_id=correlation_id,
                )
            )
        elif isinstance(event, TextDelta) and event.text:
            await self.bus.publish(
                StreamDelta(chat_id=chat_id, text=event.text, correlation_id=correlation_id)
            )
        elif isinstance(event, AgentToolStep):
            await self.bus.publish(
                BusToolStep(
                    chat_id=chat_id,
                    call_id=event.call_id,
                    tool=event.tool,
                    label=event.label,
                    arguments=event.arguments,
                    observation=event.observation,
                    duration_ms=event.duration_ms,
                    is_error=event.is_error,
                    details=dict(event.details) if event.details is not None else None,
                    correlation_id=correlation_id,
                )
            )

    # 问答已经提交，文件故障不能把成功回合报成失败并诱导用户重发。
    async def _commit_fact(self, tag: str, message_id: int) -> None:
        try:
            if self.memory.finalize_turn_fact(tag, message_id=message_id):
                await self.state.acknowledge_fact(message_id)
            else:
                logging.getLogger(__name__).warning("事实 msg#%d 尚未找到，保留定稿记录", message_id)
        except (OSError, UnicodeError, sqlite3.Error):
            logging.getLogger(__name__).warning("事实 msg#%d 定稿待重试，将在重启后恢复", message_id)

    # 完成已落库回合的事实标签绑定、异步双后台调度、观测汇总与 done 事件帧拼装
    async def _finalize_persisted_turn(
        self,
        *,
        chat_id: str,
        user_msg_id: int,
        assistant_msg_id: int,
        reply: str,
        turn_tag: str,
        fact_used: bool,
        snapshot_compacted_until: int,
        guarded_llm: GuardedTurnLLM,
        thinking_parts: list[str],
        traces: list[dict[str, object]],
        outbound_files: tuple[OutboundFile, ...],
        turn_cache: Mapping[str, object],
    ) -> dict[str, object]:
        if fact_used:
            await self._commit_fact(turn_tag, user_msg_id)
        self.background_consolidator.touch_session(chat_id)
        scheduled = (
            await self.background_consolidator.maybe_schedule(
                chat_id,
                on_complete=self._on_consolidation_complete,
            )
            if self.auto_consolidate
            else False
        )
        if guarded_llm.peak_prompt_tokens is not None:
            self.compactor.observe_prompt_tokens(
                chat_id,
                guarded_llm.peak_prompt_tokens,
                compacted_until_id=snapshot_compacted_until,
            )
        compact_scheduled = (
            await self.background_compactor.maybe_schedule(
                chat_id,
                on_complete=lambda res: self.context_assembler.clear_history_floor(res.chat_id),
            )
            if self.auto_compact
            else False
        )
        done_payload: dict[str, object] = {
            "type": "done",
            "reply": reply,
            "thinking": "".join(thinking_parts),
            "chat_id": chat_id,
            "message_id": assistant_msg_id,
            "tool_calls": traces,
            "files": [item.to_dict() for item in outbound_files],
            "cache": dict(turn_cache),
            "consolidation_scheduled": scheduled,
            "compaction_scheduled": compact_scheduled,
        }
        if guarded_llm.breach is not None:
            done_payload["budget_exceeded"] = guarded_llm.breach.reason
        telemetry = self._collect_telemetry(session_key=chat_id)
        if telemetry:
            done_payload["telemetry"] = telemetry
        return done_payload

    # 不可半途取消的落库与收尾临界区：消息、轨迹与待定稿标记先同事务写入，再处理可重试的文件写入
    async def _commit_and_finalize_turn(
        self,
        *,
        chat_id: str,
        corr_id: str,
        clean_text: str,
        reply: str,
        turn_created_at: str,
        turn_tag: str,
        fact_used: bool,
        snapshot_compacted_until: int,
        guarded_llm: GuardedTurnLLM,
        thinking_parts: list[str],
        traces: list[dict[str, object]],
        outbound_files: tuple[OutboundFile, ...],
        turn_cache: Mapping[str, object],
        turn_trace: Mapping[str, object],
        frame_queue: asyncio.Queue[dict[str, object] | _TurnSentinel] | None,
        persisted_flag: list[bool],
        watch_notes_state: tuple[str, str] = ("", ""),
    ) -> TurnExecutionOutcome:
        user_msg_id, assistant_msg_id = await self.state.append_turn(
            chat_id,
            clean_text,
            reply,
            created_at=turn_created_at,
            trace=turn_trace,
            fact_tag=turn_tag if fact_used else None,
        )
        persisted_flag[0] = True
        if watch_notes_state[1]:
            self.context_assembler.record_turn_watch_notes(
                chat_id,
                user_msg_id,
                raw_summary=watch_notes_state[0],
                injected_pointer=watch_notes_state[1],
            )
        done_payload = await self._finalize_persisted_turn(
            chat_id=chat_id,
            user_msg_id=user_msg_id,
            assistant_msg_id=assistant_msg_id,
            reply=reply,
            turn_tag=turn_tag,
            fact_used=fact_used,
            snapshot_compacted_until=snapshot_compacted_until,
            guarded_llm=guarded_llm,
            thinking_parts=thinking_parts,
            traces=traces,
            outbound_files=outbound_files,
            turn_cache=turn_cache,
        )
        if not self.bus.closed:
            raw_cache = done_payload.get("cache")
            raw_telemetry = done_payload.get("telemetry")
            await self.bus.publish(
                TurnFinished(
                    chat_id=chat_id,
                    reply=reply,
                    thinking=str(done_payload.get("thinking") or ""),
                    message_id=assistant_msg_id,
                    tool_calls=tuple(traces),
                    files=outbound_files,
                    cache=raw_cache if isinstance(raw_cache, Mapping) else {},
                    consolidation_scheduled=bool(done_payload.get("consolidation_scheduled")),
                    compaction_scheduled=bool(done_payload.get("compaction_scheduled")),
                    budget_exceeded=str(done_payload.get("budget_exceeded") or ""),
                    telemetry=raw_telemetry if isinstance(raw_telemetry, Mapping) else {},
                    correlation_id=corr_id,
                )
            )
        if frame_queue is not None:
            frame_queue.put_nowait(done_payload)
        return TurnExecutionOutcome(
            payload=done_payload,
            outbound_files=outbound_files,
            aborted=False,
        )

    # 单一真相源回合执行器：在 SessionMailbox 串行协程内跑完 ReAct、Pipe B 守卫、事件广播与原子落库（取消零脏写）
    async def execute_inbound_message(self, message: InboundMessage) -> TurnExecutionOutcome:
        clean_text = message.text.strip()
        chat_id = message.chat_id
        corr_id = message.correlation_id or uuid.uuid4().hex
        if not clean_text:
            raise ValueError("消息内容不能为空。")
        active_llm = self.llm
        if isinstance(active_llm, NoopModelClient):
            raise LLMNotConfigured(
                "未配置真实大模型（LLM_MODE!=on）。请运行 `uv run python -m personal_assistant setup` 或配置 API Key。"
            )

        sink = self._turn_sinks.get(corr_id)
        on_event = sink[0] if sink is not None else None
        frame_queue = sink[1] if sink is not None else None

        turn_persisted = [False]
        commit_task: asyncio.Task[TurnExecutionOutcome] | None = None
        turn_ended = False
        turn_tag = uuid.uuid4().hex[:12]

        try:
            if not self.bus.closed:
                await self.bus.publish(
                    TurnStarted(
                        chat_id=chat_id,
                        channel_id=message.channel_id,
                        correlation_id=corr_id,
                    )
                )

            (
                context,
                turn_ctx,
                outbound_collector,
                turn_created_at,
                snapshot_compacted_until,
                watch_notes_state,
            ) = await self._prepare_turn_context(chat_id, clean_text, turn_tag)
            traces: list[dict[str, object]] = []
            thinking_parts: list[str] = []
            reply = ""
            aborted_reason: str | None = None
            turn_model = _resolve_model_label(active_llm)
            ttft_ms: float | None = None
            llm_ms = 0.0
            tool_ms = 0.0
            total_ms = 0.0
            start_idx = self.cache_monitor.snapshot_index()
            guarded_llm = GuardedTurnLLM(
                self.cache_monitor.wrap(active_llm, session_key=chat_id),
                max_steps=self.max_turn_steps,
                max_tokens=self.max_turn_tokens,
                max_seconds=self.max_turn_seconds,
                max_repeated_tool_calls=self.max_repeated_tool_calls,
                clock=self._clock,
            )

            react_events = iter_react(
                guarded_llm,
                context,
                self._tool_registry,
                convert_to_llm=self.context_assembler.create_turn_projector(),
                tool_context=turn_ctx,
                before_tool_call=self._make_before_tool_call(),
                options=StreamOptions(session_id=chat_id),
            )
            async with contextlib.aclosing(react_events):
                async for event in react_events:
                    if isinstance(event, AgentToolStart):
                        guarded_llm.observe_tool_call(event.tool, event.arguments)
                    self._emit_event(chat_id, event)
                    if on_event is not None:
                        if isinstance(event, AgentToolUpdate):
                            try:
                                cb_res = on_event(event)
                                if inspect.isawaitable(cb_res):
                                    await cb_res
                            except Exception:  # noqa: BLE001
                                pass
                        else:
                            cb_res = on_event(event)
                            if inspect.isawaitable(cb_res):
                                await cb_res
                    await self._publish_agent_bus_event(
                        event,
                        chat_id=chat_id,
                        correlation_id=corr_id,
                    )
                    if isinstance(event, StreamDone):
                        if ttft_ms is None and event.ttft_ms is not None:
                            parsed_ttft = _finite_non_neg_ms(event.ttft_ms)
                            if parsed_ttft is not None:
                                ttft_ms = parsed_ttft
                        llm_ms += _finite_non_neg_ms(event.latency_ms) or 0.0
                    elif isinstance(event, AgentToolStep):
                        tool_ms += _finite_non_neg_ms(event.duration_ms) or 0.0
                    if isinstance(event, StreamError):
                        if event.reason == "aborted":
                            aborted_reason = event.error_message or "请求已取消"
                            break
                        raise RuntimeError(event.error_message)
                    if isinstance(event, TurnEnd):
                        turn_ended = True
                        reply = event.reply
                        total_ms = _finite_non_neg_ms(event.total_ms) or 0.0
                        continue
                    frame = self._stream_event_to_frame(
                        event,
                        thinking_parts=thinking_parts,
                        traces=traces,
                    )
                    if frame is not None and frame_queue is not None:
                        frame_queue.put_nowait(frame)

            if aborted_reason is not None:
                aborted_payload: dict[str, object] = {
                    "type": "aborted",
                    "reason": aborted_reason,
                    "chat_id": chat_id,
                }
                if not self.bus.closed:
                    await self.bus.publish(
                        TurnError(
                            chat_id=chat_id,
                            error=aborted_reason,
                            aborted=True,
                            error_kind="aborted",
                            correlation_id=corr_id,
                        )
                    )
                if frame_queue is not None:
                    frame_queue.put_nowait(aborted_payload)
                return TurnExecutionOutcome(payload=aborted_payload, aborted=True)

            current_task = asyncio.current_task()
            if current_task is not None and current_task.cancelling() > 0:
                raise asyncio.CancelledError

            outbound_files = outbound_collector.snapshot()
            turn_cache = self.cache_monitor.summary(since=start_idx, session_key=chat_id)
            turn_trace = _build_persisted_turn_trace(
                model=turn_model,
                cache_summary=turn_cache,
                traces=traces,
                outbound_files=outbound_files,
                total_ms=total_ms,
                ttft_ms=ttft_ms,
                llm_ms=llm_ms,
                tool_ms=tool_ms,
                redactor=self.bus.redactor,
            )
            commit_task = asyncio.create_task(
                self._commit_and_finalize_turn(
                    chat_id=chat_id,
                    corr_id=corr_id,
                    clean_text=clean_text,
                    reply=reply,
                    turn_created_at=turn_created_at,
                    turn_tag=turn_tag,
                    fact_used=self.memory.has_staged_fact(turn_tag),
                    snapshot_compacted_until=snapshot_compacted_until,
                    guarded_llm=guarded_llm,
                    thinking_parts=thinking_parts,
                    traces=traces,
                    outbound_files=outbound_files,
                    turn_cache=turn_cache,
                    turn_trace=turn_trace,
                    frame_queue=frame_queue,
                    persisted_flag=turn_persisted,
                    watch_notes_state=watch_notes_state,
                ),
                name=f"commit-turn:{chat_id}",
            )
            while True:
                try:
                    return await asyncio.shield(commit_task)
                except asyncio.CancelledError:
                    if commit_task.done():
                        return commit_task.result()
        except Exception as exc:
            if not self.bus.closed:
                safe_err = self.bus.redactor.redact_text(str(exc))
                await self.bus.publish(
                    TurnError(
                        chat_id=chat_id,
                        error=safe_err,
                        aborted=False,
                        error_kind="runtime",
                        correlation_id=corr_id,
                    )
                )
            raise
        finally:
            if not turn_ended:
                self._emit_event(
                    chat_id,
                    TaskEvent(kind="turn_aborted", duration_ms=0.0, error="turn_interrupted"),
                )
            if not turn_persisted[0] and self.memory.has_staged_fact(turn_tag):
                # append_turn 的提交后通知也可能被取消，不能仅凭协程未返回就删掉正文。
                # 尚未进入提交时须同步清理，避免流消费者收到 aborted 后取消本任务。
                pending = await self.state.pending_facts() if commit_task is not None else ()
                for message_id, pending_tag in pending:
                    if pending_tag == turn_tag:
                        await self._commit_fact(turn_tag, message_id)
                        break
                else:
                    self.memory.finalize_turn_fact(turn_tag, message_id=None)

    # 纯异步流式对话入口：先同步校验输入与模型就绪状态，再经 SessionMailboxManager 同会话有序排程并逐帧产出事件
    def stream_chat(
        self,
        text: str,
        chat_id: str = "default",
        *,
        on_event: TurnEventCallback | None = None,
        channel_id: str = "",
        correlation_id: str = "",
    ) -> AsyncGenerator[dict[str, object], None]:
        clean_text = text.strip()
        if not clean_text:
            raise ValueError("消息内容不能为空。")
        if isinstance(self.llm, NoopModelClient):
            raise LLMNotConfigured(
                "未配置真实大模型（LLM_MODE!=on）。请运行 `uv run python -m personal_assistant setup` 或配置 API Key。"
            )
        return self._run_stream_turn(
            clean_text,
            chat_id,
            on_event=on_event,
            channel_id=channel_id,
            correlation_id=correlation_id,
        )

    # 内部异步流式驱动器：把单回合派发进 SessionMailbox，按序吐出实时事件帧，早退/取消时精准中止当前 correlation_id
    async def _run_stream_turn(
        self,
        clean_text: str,
        chat_id: str,
        *,
        on_event: TurnEventCallback | None,
        channel_id: str,
        correlation_id: str,
    ) -> AsyncGenerator[dict[str, object], None]:
        corr_id = correlation_id or uuid.uuid4().hex
        frame_queue: asyncio.Queue[dict[str, object] | _TurnSentinel] = asyncio.Queue()
        self._turn_sinks[corr_id] = (on_event, frame_queue)
        msg = InboundMessage(
            chat_id=chat_id,
            channel_id=channel_id,
            text=clean_text,
            correlation_id=corr_id,
        )
        try:
            dispatch_fut = self.mailbox_manager.dispatch(msg)
        except BaseException:
            self._turn_sinks.pop(corr_id, None)
            raise

        # 邮箱工作项落定后投递哨兵唤醒消费循环
        def _on_done(_fut: asyncio.Future[None]) -> None:
            frame_queue.put_nowait(_TURN_FINISHED_SENTINEL)

        dispatch_fut.add_done_callback(_on_done)
        completed_normally = False
        try:
            while True:
                item = await frame_queue.get()
                if isinstance(item, _TurnSentinel):
                    break
                yield item
            if dispatch_fut.cancelled():
                yield {"type": "aborted", "reason": "请求已取消", "chat_id": chat_id}
                completed_normally = True
                return
            exc = dispatch_fut.exception()
            if isinstance(exc, TurnAbortedError):
                yield {
                    "type": "aborted",
                    "reason": exc.reason or "请求已取消",
                    "chat_id": chat_id,
                }
                completed_normally = True
                return
            if exc is not None:
                raise exc
            completed_normally = True
        finally:
            self._turn_sinks.pop(corr_id, None)
            if not completed_normally and not dispatch_fut.done():
                self.mailbox_manager.abort(
                    chat_id,
                    reason="连接已断开",
                    clear_pending=True,
                    target_correlation_id=corr_id,
                )
                with contextlib.suppress(BaseException):
                    await asyncio.wait_for(asyncio.shield(dispatch_fut), timeout=2.0)

    # 处理一轮完整纯异步对话：直接消费 stream_chat 单一实现，被中止时抛 TurnAbortedError
    async def chat(
        self,
        text: str,
        chat_id: str = "default",
        *,
        on_event: TurnEventCallback | None = None,
        channel_id: str = "",
        correlation_id: str = "",
    ) -> dict[str, object]:
        result: dict[str, object] = {}
        frames = self.stream_chat(
            text,
            chat_id=chat_id,
            on_event=on_event,
            channel_id=channel_id,
            correlation_id=correlation_id,
        )
        async with contextlib.aclosing(frames):
            async for frame in frames:
                if frame.get("type") == "aborted":
                    raise TurnAbortedError(
                        str(frame.get("reason") or "请求已取消"),
                        chat_id=chat_id,
                        correlation_id=correlation_id,
                    )
                if frame.get("type") == "done":
                    result = {k: v for k, v in frame.items() if k != "type"}
        return result

    # 在隔离后台会话中运行一轮受控异步 ReAct：显式 push_message 才送达与投影，禁止改写长期记忆并支持主对话忙时让位
    async def run_background_turn(
        self,
        prompt: str,
        *,
        target_chat_id: str,
        deliver: DeliverFn,
        purpose: str = "background",
        llm: ModelInvoker | None = None,
        skip_if_busy: bool = True,
        max_pushes: int = DEFAULT_BACKGROUND_MAX_PUSHES,
        max_checkbacks: int = DEFAULT_BACKGROUND_MAX_CHECKBACKS,
        max_steps: int = DEFAULT_BACKGROUND_MAX_STEPS,
        max_tokens: int = DEFAULT_BACKGROUND_MAX_TOKENS,
        max_seconds: float = DEFAULT_BACKGROUND_MAX_SECONDS,
        turn_now: datetime | None = None,
    ) -> BackgroundTurnResult:
        active_llm = llm if llm is not None else self.llm
        if turn_now is not None:
            ref_dt = to_shanghai_datetime(turn_now)
            turn_day = ref_dt.date()
            turn_created_at = ref_dt.isoformat()
        else:
            turn_day, turn_created_at = self._turn_clock_stamp()
        scoped_watch_store = self.watch_store if purpose in {"watch_wake", "daily_review"} else None
        return await run_isolated_background_turn(
            prompt=prompt,
            target_chat_id=target_chat_id,
            deliver=deliver,
            llm=active_llm,
            state=self.state,
            memory=self.memory,
            context_assembler=self.context_assembler,
            base_registry=self._tool_registry,
            is_busy=self.is_session_busy,
            cache_monitor=self.cache_monitor,
            turn_day=turn_day,
            turn_created_at=turn_created_at,
            purpose=purpose,
            skip_if_busy=skip_if_busy,
            max_pushes=max_pushes,
            max_checkbacks=max_checkbacks,
            max_steps=max_steps,
            max_tokens=max_tokens,
            max_seconds=max_seconds,
            max_repeated_tool_calls=self.max_repeated_tool_calls,
            clock=self._clock,
            watch_store=scoped_watch_store,
            on_watch_changed=self._on_watch_changed if scoped_watch_store is not None else None,
        )

    # 订阅变更沿用任务失效通知，纯查询不唤醒调度器
    async def brief_command(self, chat_id: str, arg: str) -> str:
        try:
            text, changed = configure_brief(self.schedule_store, chat_id, arg)
        except ValueError as exc:
            return f"错误：{exc}"
        if changed:
            await self._on_jobs_changed(chat_id, "brief")
        return text

    # 每次触发读取当前模型及偏好，避免切模型后继续使用旧实例
    async def _build_brief(self, job: ScheduledJob, now: datetime) -> str:
        if isinstance(unwrap_invoker(self.llm), NoopModelClient):
            raise LLMNotConfigured("早报需要先配置模型。")
        return await build_brief(
            job, now, state=self.state, tools=self._tool_registry,
            llm=self.cache_monitor.wrap(self.llm, session_key="bg:brief"),
            interests=self.memory.read_memory_index(),
        )

    # 构造绑定当前应用存储、无锁忙态检查、异步主动投影与后台回合能力的定时调度引擎
    def create_scheduler_engine(
        self,
        *,
        deliver: Callable[[str, str], None | Awaitable[None]],
        chat_id: str | None = None,
        chat_filter: Callable[[str], bool] | None = None,
        is_busy: Callable[[str], bool] | None = None,
        now_fn: Callable[[], datetime] | None = None,
    ) -> SchedulerEngine:
        from personal_assistant.assistant.scheduler import SchedulerEngine

        # 异步向 StateStore 投影主动送达消息并返回自增编号，落库后再发 messages 失效防浏览器读旧历史
        async def _append_proactive(job: ScheduledJob, text: str, ts: str) -> int:
            cid = job.chat_id
            msg_id = await self.state.append_proactive_message(
                cid, text, created_at=ts, schedule_slot=(job.job_id, job.next_run_at)
            )
            if not self.bus.closed:
                await self.bus.publish(
                    StateChanged(
                        scope="messages",
                        chat_id=cid,
                        detail=f"proactive:scheduled:{msg_id}",
                    )
                )
            return msg_id

        return SchedulerEngine(
            store=self.schedule_store,
            is_busy=is_busy if is_busy is not None else self.is_session_busy,
            deliver=deliver,
            append_proactive=_append_proactive,
            projection_time=self.state.scheduled_projection_time,
            run_background_turn=self.run_background_turn,
            build_brief=self._build_brief,
            chat_id=chat_id,
            chat_filter=chat_filter,
            now_fn=now_fn if now_fn is not None else self._scheduler_now,
            bus=self.bus,
        )

    # 构造绑定当前应用观察存储、值班模型、忙态检查与隔离后台回合能力的轻量值班引擎
    def create_watchman_engine(
        self,
        *,
        target_chat_id: str | Callable[[], str],
        deliver: Callable[[str, str], None | Awaitable[None]],
        policy: WatchmanPolicy | None = None,
        now_fn: Callable[[], datetime] | None = None,
    ) -> WatchmanEngine:
        from personal_assistant.assistant.watchman import WatchmanEngine

        return WatchmanEngine.for_app(
            self,
            target_chat_id=target_chat_id,
            deliver=deliver,
            policy=policy,
            now_fn=now_fn,
        )

    # 纯异步运行统一观察源巡检（JSONL / 可选异步探针 / 异步安全 RSS-Atom / 本地到期扫描）
    async def collect_watch_events(
        self,
        *,
        enable_probes: bool = False,
        fetch_fn: FeedFetchFn | None = None,
        deadline_lookahead_days: int = 3,
    ) -> list[SourceCollectReport]:
        from personal_assistant.assistant.watch_collectors import collect_all_sources

        return await collect_all_sources(
            self.watch_store,
            enable_probes=enable_probes,
            fetch_fn=fetch_fn,
            deadline_lookahead_days=deadline_lookahead_days,
        )

    # 不经过模型，直接按关键词搜索本地 Markdown 文件（离线可用）
    def search(self, query: str, root: str = "data/memory", limit: int = 10) -> str:
        return self.memory.search_markdown(query, root=root, limit=limit)

    # 汇总当前 MEMORY.md 索引、rules/ 规则与最近 facts.md 备忘，供记忆总览命令查看
    def memory_overview(self) -> str:
        index = self.memory.read_memory_index() or "（暂无记忆索引）"
        rules = self.memory.read_rules_summary() or "（暂无行为规则）"
        facts = self.memory.read_recent_facts(committed_only=True) or "（暂无事实备忘）"
        return (
            f"【记忆索引 (MEMORY.md)】\n{index}\n\n"
            f"【行为规则 (rules/)】\n{rules}\n\n"
            f"【事实备忘 (facts.md，按需检索不注入 Prompt)】\n{facts}"
        )

    # 返回当前 Shell 执行模式（单轨固定为 docker-sandbox 容器内核沙箱完整 bash 模式）
    def execution_mode(self) -> str:
        return "docker-sandbox"

    # 拼装低频静态运行身份文本（仅含激活模型、执行模式与工作区路径，热聊期随系统提示词冻结守护 KV Cache）
    def runtime_identity(self) -> str:
        active_llm = self.llm
        profile = _resolve_model_profile(active_llm)
        if isinstance(active_llm, NoopModelClient):
            model_line = "未配置"
        elif profile is not None:
            model_line = (
                f"{profile.name}（model={profile.model}，api={profile.api}，"
                f"reasoning={profile.reasoning}）"
            )
        else:
            model_line = type(unwrap_invoker(active_llm)).__name__
        mode_desc = "docker-sandbox（容器内核沙箱，支持完整 bash/管道/后台任务）"
        return (
            f"- 激活模型：{model_line}\n"
            f"- 执行模式：{mode_desc}\n"
            f"- 工作区路径：{self.memory.workspace_dir}"
        )

    # 返回单一真相源的只读脱敏运行时状态快照（泛型聚合 ChannelRegistry.status_snapshot，零通道名硬编码与零密钥泄漏）
    async def runtime_status_snapshot(self) -> dict[str, object]:
        active_llm = self.llm
        cons_llm = self.consolidator.llm
        watch_llm = self.watch_llm
        active_profile = _resolve_model_profile(active_llm)
        cons_profile = _resolve_model_profile(cons_llm)
        watch_profile = _resolve_model_profile(watch_llm)
        try:
            models_cfg = self.tools_config.load_models_config(self.user_config_dir)
        except ValueError:
            models_cfg = None
        configured_aliases = (
            sorted(models_cfg.models.keys())
            if models_cfg is not None
            else ([active_profile.name] if active_profile is not None else [])
        )
        default_role = (
            models_cfg.default
            if models_cfg is not None
            else (active_profile.name if active_profile is not None else None)
        )
        try:
            pending_inbox = self.watch_store.pending_inbox_count()
        except WatchStoreError:
            pending_inbox = 0
        mem_index = self.memory.index_stats()
        messages_count = await self.state.count_messages()
        return {
            "llm_configured": not isinstance(active_llm, NoopModelClient),
            "active_model": _redacted_profile_summary(active_profile),
            "configured_models": configured_aliases,
            "model_roles": {
                "default": default_role,
                "consolidator": _redacted_profile_summary(cons_profile),
                "watch": _redacted_profile_summary(watch_profile),
            },
            "execution_mode": self.execution_mode(),
            "workspace_path": str(self.memory.workspace_dir),
            "channels": self.channels.status_snapshot(),
            "watch": self.watch_store.status_summary(),
            "scheduled_jobs": len(self.schedule_store.list_jobs(active_only=True)),
            "pending_inbox": pending_inbox,
            "memory_files": mem_index["files"],
            "memory_index": mem_index,
            "messages": messages_count,
            "retriever": self.memory.retriever.name,
            "tools": self._tool_registry.names,
        }

    # 返回系统运行状态摘要（复用 runtime_status_snapshot 单一信源，并补充插件、观测、持久化用量与双异步后台状态）
    async def status(self) -> dict[str, object]:
        snapshot = await self.runtime_status_snapshot()
        degraded_stats = await self.state.degraded_session_stats()
        usage_today = await self.state.usage_summary(since_iso=self.usage_since_iso(1))
        usage_all = await self.state.usage_summary()
        return {
            "status": "ok",
            **snapshot,
            "plugins": list(self.tools_config.plugins),
            "observers": [obs.name for obs in self.observers],
            "telemetry": self._collect_telemetry(),
            "cache": self.cache_monitor.summary(),
            "usage": {
                "today": usage_today,
                "all_time": usage_all,
            },
            "consolidation": {
                **self.background_consolidator.status(),
                "retrying_sessions": len(await self.state.memory_retry_chats()),
                "pending_reviews": len(await self.state.memory_reviews()),
            },
            "compaction": {
                **self.background_compactor.status(),
                **degraded_stats,
            },
        }


# 按环境变量或显式路径异步构建默认 AssistantApp 实例（自动优先从 user_config_dir / MY_HELPER_USER_CONFIG 加载模型配置）
async def build_app(
    data_root: Path | None = None,
    config_root: Path | None = None,
    llm: ModelInvoker | None = None,
    *,
    user_config_dir: Path | None = None,
    project_root: Path | None = None,
    model_name: str | None = None,
    consolidator_model: str | None = None,
    watch_model: str | None = None,
    watch_llm: ModelInvoker | None = None,
    auto_consolidate: bool = True,
    compaction_policy: CompactionPolicy | None = None,
    compactor_llm: ModelInvoker | None = None,
    auto_compact: bool = True,
    bus: EventBus | None = None,
    channels: ChannelRegistry | None = None,
    mailbox_manager: SessionMailboxManager | None = None,
    now_fn: Callable[[], datetime] | None = None,
) -> AssistantApp:
    data_dir = (data_root or Path(os.getenv("MY_HELPER_DATA", "data"))).resolve()
    cfg_dir = (config_root or Path(os.getenv("MY_HELPER_CONFIG", "config"))).resolve()
    raw_user_cfg: Path | str | None = (
        user_config_dir
        if user_config_dir is not None
        else (os.getenv("MY_HELPER_USER_CONFIG", "").strip() or None)
    )
    tools_json = cfg_dir / "tools.json"
    proj = (
        project_root.resolve()
        if project_root is not None
        else (cfg_dir.parent if tools_json.is_file() else data_dir.parent)
    )
    return await AssistantApp.create(
        data_root=data_dir,
        config_path=tools_json if tools_json.is_file() else None,
        user_config_dir=raw_user_cfg,
        project_root=proj,
        llm=llm,
        model_name=model_name,
        consolidator_model=consolidator_model,
        watch_model=watch_model,
        watch_llm=watch_llm,
        auto_consolidate=auto_consolidate,
        compaction_policy=compaction_policy,
        compactor_llm=compactor_llm,
        auto_compact=auto_compact,
        bus=bus,
        channels=channels,
        mailbox_manager=mailbox_manager,
        now_fn=now_fn,
    )
