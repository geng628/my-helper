"""核心应用编排（AssistantApp）：串联记忆、白名单工具、SQLite 历史与 ReAct 循环。"""
from __future__ import annotations

import os
import threading
import time
import uuid
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping
from contextlib import closing
from datetime import date, datetime
from pathlib import Path

from personal_assistant.agent.plugins import ObserverProtocol, RuntimeEvent, TaskEvent
from personal_assistant.agent.react import (
    AgentEvent,
    ToolStart,
    ToolStep,
    TurnEnd,
    iter_react,
)
from personal_assistant.agent.tools import (
    BeforeToolCallDecision,
    ToolCallContext,
    ToolRegistry,
)
from personal_assistant.ai import (
    AbortController,
    AbortSignal,
    AssistantMessage,
    AssistantMessageEvent,
    CacheMonitor,
    Context,
    LLMNotConfigured,
    ModelClient,
    ModelInvoker,
    ModelProfile,
    ModelsConfig,
    NoopModelClient,
    StreamAbortedError,
    StreamDone,
    StreamError,
    StreamOptions,
    StreamStart,
    TextDelta,
    ThinkingDelta,
    TokenUsage,
    UserMessage,
    from_model_profile,
    unwrap_invoker,
)
from personal_assistant.assistant.attachments import (
    OutboundFile,
    OutboundFileCollector,
    TurnImageCollector,
)
from personal_assistant.assistant.telegram_client import redact_telegram_token
from personal_assistant.assistant.background_turn import (
    DEFAULT_BACKGROUND_MAX_PUSHES,
    DEFAULT_BACKGROUND_MAX_SECONDS,
    DEFAULT_BACKGROUND_MAX_STEPS,
    DEFAULT_BACKGROUND_MAX_TOKENS,
    BackgroundTurnResult,
    run_isolated_background_turn,
)
from personal_assistant.assistant.builtin_tools import MemoryToolsetProvider
from personal_assistant.assistant.commands import ToolsConfig, validate_model_api_key
from personal_assistant.shared.primitives import (
    SHANGHAI_TZ,
    is_sandbox_shell_enabled,
    normalize_unfollowed_path,
    now_shanghai,
    reject_symlink,
    require_non_negative_float,
    require_positive_int,
    today_shanghai,
)
from personal_assistant.assistant.compactor import (
    BackgroundCompactor,
    CompactionPolicy,
    SessionCompactor,
)
from personal_assistant.assistant.consolidator import (
    BackgroundConsolidator,
    ConsolidationPolicy,
    MemoryConsolidator,
)
from personal_assistant.assistant.context import (
    DEFAULT_FOLD_TRIGGER_CHARS,
    DEFAULT_PROMPT_CACHE_TTL_SECONDS,
    ContextAssembler,
    context_has_images,
    strip_context_images,
)
from personal_assistant.assistant.db import StateStore
from personal_assistant.shared.files_policy import FilesPolicy
from personal_assistant.assistant.memory import MemoryStore
from personal_assistant.assistant.scheduler import (
    ScheduleStore,
    SchedulerEngine,
    SchedulerToolsetProvider,
)
from personal_assistant.assistant.session_runtime import (
    DEFAULT_MAX_SESSION_LOCKS,
    SessionRuntime,
)
from personal_assistant.assistant.tool_definitions import ToolPresentationCatalog
from personal_assistant.assistant.turn_guard import GuardedTurnLLM
from personal_assistant.assistant.watch_collectors import (
    DEFAULT_DEADLINE_LOOKAHEAD_DAYS,
    FeedFetchFn,
    SourceCollectReport,
    collect_all_sources,
)
from personal_assistant.assistant.watch_store import WatchStore, WatchStoreError
from personal_assistant.assistant.watchman import WatchmanEngine, WatchmanPolicy


# 从前端 ModelInvoker 剥离 TrackingModelClient 监控包装并提取底层 ModelProfile（非标准客户端返回 None）
def _resolve_model_profile(invoker: ModelInvoker) -> ModelProfile | None:
    current = unwrap_invoker(invoker)
    return current.profile if isinstance(current, ModelClient) else None


_VISION_400_CONTEXT_LIMIT_MARKERS = (
    "context_length",
    "maximum context",
    "too many tokens",
    "token limit",
    "max_tokens",
    "maximum token",
)
_VISION_400_EXACT_MARKERS = (
    "unknown variant `image_url`",
    "unknown variant 'image_url'",
    'unknown variant "image_url"',
    "chatcompletionrequestcontent",
    "does not support image",
    "does not support vision",
    "does not support multimodal",
    "not support image",
    "not support vision",
    "not support multimodal",
    "image input not supported",
    "image inputs are not supported",
    "images are not supported",
    "multimodal is not supported",
    "vision is not supported",
    "invalid content type",
)
_VISION_400_FALLBACK_NOTICE = (
    "[提示：当前模型接口拒绝多模态图片输入（HTTP 400），已自动降级为纯文本路径模式继续回答。]"
)


# 判断 HTTP 400 错误文本是否明确表示上游接口拒绝多模态图片输入（严格排除上下文超长等其他 400 错误）
def _is_vision_unsupported_http400(error_text: str) -> bool:
    lowered = str(error_text or "").lower()
    if not lowered:
        return False
    if any(marker in lowered for marker in _VISION_400_CONTEXT_LIMIT_MARKERS):
        return False
    if any(marker in lowered for marker in _VISION_400_EXACT_MARKERS):
        return True
    has_img_kw = any(kw in lowered for kw in ("image_url", "input_image", "inlinedata", "image"))
    has_reject_kw = any(kw in lowered for kw in ("unsupported", "not support", "expected `text`", "expected 'text'"))
    return has_img_kw and has_reject_kw


# 单轮作用域的多模态 HTTP 400 自动降级包装器（实现 ModelInvoker）：拦截首轮及 ReAct 中途（如 inspect_image 后）被拒绝的图片载荷并无缝纯文本重试一次
class _VisionFallbackLLM:
    # 绑定底层 ModelInvoker 与降级状态通知回调（供关闭轮内 vision_enabled 与投影器图片注入）
    def __init__(
        self,
        inner: ModelInvoker,
        *,
        on_degrade: Callable[[], None],
    ) -> None:
        self._inner = inner
        self._on_degrade = on_degrade
        self._vision_degraded = False

    # 透传底层 ModelInvoker 最近一次成功调用的 Token 用量统计
    @property
    def last_usage(self) -> TokenUsage | None:
        return self._inner.last_usage

    # 流式调用底层模型：若本次投影上下文含图片且在产出正文/工具前明确遭 HTTP 400 拒绝多模态，则剥离图片后原位重试一次（不重跑前置工具）
    def stream(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> Iterator[AssistantMessageEvent]:
        if self._vision_degraded or not context_has_images(context):
            effective_ctx = (
                strip_context_images(context)
                if (self._vision_degraded and context_has_images(context))
                else context
            )
            direct_iter = self._inner.stream(effective_ctx, options)
            try:
                yield from direct_iter
            finally:
                close_direct = getattr(direct_iter, "close", None)
                if callable(close_direct):
                    close_direct()
            return

        pending_start: StreamStart | None = None
        emitted_content = False
        retry_text_only = False
        raw_iter = self._inner.stream(context, options)
        try:
            for event in raw_iter:
                if isinstance(event, StreamStart) and not emitted_content and pending_start is None:
                    pending_start = event
                    continue
                if (
                    isinstance(event, StreamError)
                    and not emitted_content
                    and event.reason == "error"
                    and event.error_kind == "http"
                    and event.status_code == 400
                    and _is_vision_unsupported_http400(event.error_message)
                ):
                    self._vision_degraded = True
                    self._on_degrade()
                    retry_text_only = True
                    break
                if pending_start is not None:
                    yield pending_start
                    pending_start = None
                emitted_content = True
                yield event
            if not retry_text_only and pending_start is not None:
                yield pending_start
        finally:
            close_fn = getattr(raw_iter, "close", None)
            if callable(close_fn):
                close_fn()

        if retry_text_only:
            fallback_ctx = strip_context_images(context, notice=_VISION_400_FALLBACK_NOTICE)
            retry_iter = self._inner.stream(fallback_ctx, options)
            try:
                yield from retry_iter
            finally:
                close_retry = getattr(retry_iter, "close", None)
                if callable(close_retry):
                    close_retry()

    # 同步调用入口：消费 self.stream() 并返回最终 AssistantMessage
    def complete(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AssistantMessage:
        event_iter = self.stream(context, options)
        try:
            for event in event_iter:
                if isinstance(event, StreamError):
                    if event.reason == "aborted":
                        raise StreamAbortedError(event.error_message or "请求已取消")
                    raise RuntimeError(event.error_message)
                if isinstance(event, StreamDone):
                    return event.message
        finally:
            close_fn = getattr(event_iter, "close", None)
            if callable(close_fn):
                close_fn()
        raise RuntimeError("模型流式响应异常终止，未收到 StreamDone 事件。")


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
        "vision": profile.vision,
    }


# 脱敏模型配置与探测报错中的通用凭据形态及原始/URL 编码形态的候选 api_key（单源复用 redact_telegram_token）
def _redact_model_secret(text: str, secret_key: str = "") -> str:
    clean = secret_key.strip()
    target = clean if (len(clean) >= 4 and clean.lower() != "ollama") else ""
    return redact_telegram_token(text, target)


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


# 统一编排层：供终端 CLI 与本地 HTTP 接口共同调用
class AssistantApp:
    # 装配数据目录、工具白名单配置、Markdown 记忆库、SQLite 历史、大模型与双后台（沉淀写路径 + 压缩读路径）调度器
    def __init__(
        self,
        data_root: Path | str,
        *,
        config_path: Path | None = None,
        user_config_dir: Path | str | None = None,
        project_root: Path | None = None,
        tools_config: ToolsConfig | None = None,
        llm: ModelInvoker | None = None,
        memory: MemoryStore | None = None,
        state: StateStore | None = None,
        consolidation_policy: ConsolidationPolicy | None = None,
        consolidator_llm: ModelInvoker | None = None,
        auto_consolidate: bool = True,
        compaction_policy: CompactionPolicy | None = None,
        compactor_llm: ModelInvoker | None = None,
        auto_compact: bool = True,
        watch_llm: ModelInvoker | None = None,
        today_fn: Callable[[], date] | None = None,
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
        max_session_locks: int = DEFAULT_MAX_SESSION_LOCKS,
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

        self._owns_tools_config = tools_config is None
        if tools_config is not None:
            self.tools_config = tools_config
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
            self.tools_config = (
                ToolsConfig.load(self.config_path, project_root=self.project_root)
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

        self.state = state or StateStore(self.data_root / "state" / "chat_history.sqlite3")
        self.schedule_store = ScheduleStore(
            self.data_root / "state" / "schedules.json",
            now_fn=self._scheduler_now,
        )
        self.watch_store = WatchStore(
            self.data_root,
            now_fn=self._scheduler_now,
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

        self.llm = (
            llm
            if llm is not None
            else self.tools_config.build_llm(cfg_dir, model_name=model_name, models_cfg=models_cfg)
        )
        self._llm_lock = threading.RLock()
        self._proactive_status_provider: Callable[[], Mapping[str, object]] | None = None
        self._bg_task_notifier: Callable[[Mapping[str, object]], None] | None = None
        self._memory_provider = MemoryToolsetProvider(
            self.memory,
            runtime_status=self.runtime_status_snapshot,
        )
        self._scheduler_provider = SchedulerToolsetProvider(self.schedule_store)
        self._tool_catalog = ToolPresentationCatalog(
            [*self._memory_provider.definitions(), *self._scheduler_provider.definitions()]
        )
        self.context_assembler = ContextAssembler(
            self.memory,
            prompt_cache_ttl_seconds=validated_ttl,
            max_turn_context_chars=validated_fold_chars,
            clock=self._clock,
            tool_catalog=self._tool_catalog,
            runtime_identity_provider=self.runtime_identity,
        )
        self.session_runtime = SessionRuntime(max_locks=max_session_locks)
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

    # 安全向所有已装配观测插件广播运行期事件，确保任何插件异常不拖垮微内核
    def _emit_event(self, session_key: str, event: RuntimeEvent) -> None:
        for observer in self.observers:
            try:
                observer.on_event(session_key, event)
            except Exception:  # noqa: BLE001
                continue

    # 安全读取各观测插件的只读快照，故障插件记录 error 字段而不阻断 /status
    def _collect_telemetry(self, *, session_key: str | None = None) -> dict[str, object]:
        snapshots: dict[str, object] = {}
        for observer in self.observers:
            try:
                snapshots[observer.name] = observer.snapshot(session_key=session_key)
            except Exception as error:  # noqa: BLE001
                snapshots[observer.name] = {"error": f"{type(error).__name__}: {error}"}
        return snapshots

    # 返回内置模型厂商预设目录，供零代码向导与网页设置表单展示
    def model_presets(self) -> list[dict[str, object]]:
        return self.tools_config.model_presets()

    # 返回当前模型预设与已配置模型的脱敏视图（绝不包含明文 api_key）
    def models_overview(self) -> dict[str, object]:
        cfg = self.tools_config.load_models_config(self.user_config_dir)
        return {
            "presets": self.model_presets(),
            "configured": cfg.redacted_dict() if cfg is not None else None,
            "llm_configured": not isinstance(self.llm, NoopModelClient),
        }

    # 按最新 models.dsl / models.json 原子热切换当前运行中的主模型、后台沉淀与值班 ModelInvoker（单次编译，失败零污染）
    def reload_llm(
        self,
        model_name: str | None = None,
        *,
        consolidator_model: str | None = None,
        watch_model: str | None = None,
        models_cfg: ModelsConfig | None = None,
    ) -> None:
        with self._llm_lock:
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
            new_llm = self.tools_config.build_llm(
                cfg_dir,
                model_name=model_name,
                models_cfg=resolved_cfg,
            )
            need_bg_llm = not self._custom_consolidator_llm or not self._custom_compactor_llm
            resolved_bg_llm = (
                self.tools_config.build_consolidator_llm(
                    cfg_dir,
                    fallback_llm=new_llm,
                    model_name=next_cons_model,
                    models_cfg=resolved_cfg,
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

    # 非侵入模型连通性测试：复同源校验与 Layer 1 隔离客户端发极简探测，零写盘、零改动运行中 self.llm、全链路脱敏
    def test_model_connection(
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
                registry=self.tools_config.build_provider_registry(),
            )
        except ValueError as exc:
            raise ValueError(_redact_model_secret(str(exc), effective_key)) from None
        if isinstance(invoker, NoopModelClient):
            raise ValueError("测试模型连通需要填写 API Key。")
        secret_key = profile.resolve_api_key()
        controller = AbortController()
        timed_out = threading.Event()

        # 探测超时时置位结构化超时标记并通过 AbortSignal 打断底层阻塞套接字
        def _on_timeout() -> None:
            timed_out.set()
            controller.abort(f"模型连接测试超时（>{clean_timeout:g}s）")

        timer = threading.Timer(clean_timeout, _on_timeout)
        timer.daemon = True
        started_at = time.perf_counter()
        timer.start()
        try:
            event_iter = invoker.stream(
                Context(messages=(UserMessage(content="hi"),)),
                options=StreamOptions(
                    max_tokens=16,
                    reasoning="off",
                    cache_retention="none",
                    abort_signal=controller.signal,
                ),
            )
            with closing(event_iter):
                for event in event_iter:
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
                                timed_out=timed_out.is_set(),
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
        except Exception as exc:  # noqa: BLE001
            latency_ms = round((time.perf_counter() - started_at) * 1000, 1)
            if timed_out.is_set():
                err_text = f"连接模型服务超时（>{clean_timeout:g}s），请检查网络或接口地址后重试。"
            else:
                detail = _redact_model_secret(f"{type(exc).__name__}: {exc}", secret_key)
                err_text = f"模型连通测试失败：{detail}"
            return {
                "ok": False,
                "provider": profile.name,
                "api": profile.api,
                "model": profile.model,
                "latency_ms": latency_ms,
                "error": err_text,
            }
        finally:
            timer.cancel()
        latency_ms = round((time.perf_counter() - started_at) * 1000, 1)
        return {
            "ok": False,
            "provider": profile.name,
            "api": profile.api,
            "model": profile.model,
            "latency_ms": latency_ms,
            "error": "模型流式响应异常终止，未收到完成信号。",
        }

    # 零代码自动生成 models.dsl 与 models.json（0700 目录 + 0600 文件）并立即热生效，返回脱敏摘要
    def configure_model(
        self,
        *,
        preset: str,
        api_key: str = "",
        model: str = "",
        base_url: str = "",
        name: str = "",
        temperature: float = 0.2,
    ) -> dict[str, object]:
        if self.user_config_dir is None:
            raise ValueError("当前实例未配置用户凭据目录或 config/tools.json，无法写入模型配置。")
        with self._llm_lock:
            try:
                models_cfg = self.tools_config.save_model_setup(
                    self.user_config_dir,
                    preset=preset,
                    api_key=api_key,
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
                raise ValueError(_redact_model_secret(str(exc), api_key)) from None
            return models_cfg.redacted_dict()

    # 等待所有在途后台沉淀任务完成（供退出收尾或测试调用）
    def wait_for_consolidation(self, timeout: float = 15.0) -> None:
        self.background_consolidator.wait(timeout=timeout)

    # 等待所有在途后台上下文压缩任务完成（供退出收尾或测试调用）
    def wait_for_compaction(self, timeout: float = 15.0) -> None:
        self.background_compactor.wait(timeout=timeout)

    # 强制调度目标会话（或所有已知会话）的未沉淀消息并阻塞等待完成
    def flush_consolidation(
        self,
        chat_id: str | None = None,
        *,
        timeout: float = 15.0,
    ) -> list[str]:
        return self.background_consolidator.flush(chat_id, timeout=timeout)

    # 扫描并调度所有空闲时长达到 idle_seconds 的会话执行记忆沉淀并等待完成
    def flush_idle_consolidations(self, *, timeout: float = 15.0) -> list[str]:
        triggered = self.background_consolidator.schedule_idle()
        if triggered:
            self.background_consolidator.wait(timeout=timeout)
        return triggered

    # 返回指定会话的双游标独立运行诊断指标（压缩游标、沉淀游标、重叠率与降级状态）
    def cursor_diagnostics(self, chat_id: str) -> dict[str, object]:
        return self.state.cursor_diagnostics(chat_id)

    # 主动向指定会话正在执行的前台回合发送协同取消信号；存在在途回合并首次触发取消时返回 True
    def abort_turn(self, chat_id: str, *, reason: str = "用户已取消当前请求") -> bool:
        return self.session_runtime.abort(chat_id, reason=reason)

    # 绑定或解绑后台沙箱命令完成通知回调（供 ProactiveRuntime / Telegram 主动推送简报）
    def set_background_task_notifier(
        self, callback: Callable[[Mapping[str, object]], None] | None
    ) -> None:
        with self._llm_lock:
            self._bg_task_notifier = callback

    # 安全分发后台沙箱命令完成事件（任何外部回调异常绝不影响进程回收线程）
    def _notify_background_task_complete(self, result: Mapping[str, object]) -> None:
        with self._llm_lock:
            notifier = self._bg_task_notifier
        if notifier is None:
            return
        try:
            notifier(result)
        except Exception:  # noqa: BLE001
            pass

    # 先中止所有在途前台回合、等待双后台线程收尾，再按所有权关闭已加载插件生命周期，最后关闭底层状态存储资源
    def close(self) -> None:
        self.set_background_task_notifier(None)
        self.session_runtime.abort_all(reason="服务正在关闭")
        try:
            self.background_consolidator.wait(timeout=15.0)
            self.background_compactor.wait(timeout=15.0)
            if self._owns_tools_config:
                self.tools_config.plugin_manager.terminate_all()
        finally:
            self.state.close()

    # 返回当前逻辑日期（默认北京时间，评测时可通过 today_fn 注入历史日期）
    def _today(self) -> date:
        if self._today_fn is not None:
            return self._today_fn()
        return today_shanghai()

    # 单次采样本轮统一的逻辑自然日与持久化 ISO 时间戳，确保跨零点瞬间仍逐字节一致
    def _turn_clock_stamp(self) -> tuple[date, str]:
        if self._today_fn is not None:
            day = self._today_fn()
            return day, f"{day.isoformat()}T12:00:00+08:00"
        now = now_shanghai()
        return now.date(), now.isoformat()

    # 返回调度器使用的逻辑当前时刻（评测注入 today_fn 时固定为该日 12:00 北京时间，否则取实时北京时间）
    def _scheduler_now(self) -> datetime:
        if self._today_fn is not None:
            day = self._today_fn()
            return datetime(day.year, day.month, day.day, 12, 0, 0, tzinfo=SHANGHAI_TZ)
        return now_shanghai()

    # 在应用启动时一次性构建受白名单管控的常驻工具注册表（跨轮复用，动态上下文走执行期 tool_context）
    def _build_base_registry(self) -> ToolRegistry:
        return self.tools_config.build_registry(
            providers=[self._memory_provider, self._scheduler_provider],
            data_root=self.data_root,
            tool_context={
                "history_db_path": self.state.db_path,
                "on_task_complete": self._notify_background_task_complete,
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
    def reset_session_prompt(self, chat_id: str | None = None) -> None:
        self.context_assembler.reset_session(chat_id)
        self.compactor.clear_observed_prompt_tokens(chat_id)
        if chat_id is not None:
            self.state.reset_compaction_degraded(chat_id)

    # 处理一轮流式对话（单一主流程）：先同步校验输入与模型就绪状态，再返回支持协同取消的事件帧生成器
    def stream_chat(
        self,
        text: str,
        chat_id: str = "default",
        *,
        on_event: Callable[[AgentEvent], None] | None = None,
        abort_signal: AbortSignal | None = None,
    ) -> Generator[dict[str, object], None, None]:
        clean_text = text.strip()
        if not clean_text:
            raise ValueError("消息内容不能为空。")
        with self._llm_lock:
            active_llm = self.llm
        if isinstance(active_llm, NoopModelClient):
            raise LLMNotConfigured(
                "未配置真实大模型（LLM_MODE!=on）。请运行 `uv run python -m personal_assistant setup` 或配置 API Key。"
            )
        return self._run_stream_turn(
            clean_text,
            chat_id,
            on_event=on_event,
            abort_signal=abort_signal,
        )

    # 采样本轮逻辑时钟与上下文快照，组装模型输入 Context、独立出站文件/图片收集器与工具执行期上下文
    def _prepare_turn_context(
        self,
        chat_id: str,
        clean_text: str,
        turn_tag: str,
        *,
        vision_enabled: bool = True,
    ) -> tuple[Context, dict[str, object], OutboundFileCollector, TurnImageCollector, str, int]:
        turn_day, turn_created_at = self._turn_clock_stamp()
        self.context_assembler.maybe_archive_expired(turn_day)
        compaction, active_all = self.state.get_context_snapshot(chat_id)
        snapshot_compacted_until = int(compaction.get("compacted_until_id") or 0)
        history, elision_notice = self.context_assembler.select_history(chat_id, active_all)
        before_msg_id = self.state.max_message_id() + 1

        registry = self._tool_registry
        outbound_collector = OutboundFileCollector()
        image_collector = TurnImageCollector()
        turn_ctx: dict[str, object] = {
            "chat_id": chat_id,
            "user_text": clean_text,
            "before_msg_id": before_msg_id,
            "turn_tag": turn_tag,
            "today": turn_day,
            "history_db_path": self.state.db_path,
            "outbound_collector": outbound_collector,
            "image_collector": image_collector,
            "vision_enabled": vision_enabled,
        }
        system_prompt = self.get_session_system_prompt(chat_id, registry)
        summary_text = str(compaction.get("summary") or "").strip()
        context = self.context_assembler.assemble(
            system_prompt=system_prompt,
            summary_text=summary_text,
            history=history,
            user_text=clean_text,
            registry=registry,
            today=turn_day,
            elision_notice=elision_notice,
            vision_enabled=vision_enabled,
        )
        return context, turn_ctx, outbound_collector, image_collector, turn_created_at, snapshot_compacted_until

    # 构造单轮前置工具调用安全钩子：追踪网络工具污染并阻断同轮后续全局行为规则保存
    @staticmethod
    def _make_before_tool_call() -> Callable[[ToolCallContext], BeforeToolCallDecision | None]:
        untrusted_seen = False

        # 检测 network 风险工具并拦截污染后同轮 save_rule 调用
        def _before_tool_call(call_ctx: ToolCallContext) -> BeforeToolCallDecision | None:
            nonlocal untrusted_seen
            if call_ctx.metadata.risk == "network":
                untrusted_seen = True
                return None
            if call_ctx.tool_name == "save_rule" and untrusted_seen:
                return BeforeToolCallDecision(
                    block=True,
                    reason="安全拦截：本轮已读取外部网页或搜索结果，禁止自动写入全局行为规则。",
                )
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
        if isinstance(event, ThinkingDelta) and event.text:
            thinking_parts.append(event.text)
            return {"type": "thinking_delta", "text": event.text}
        if isinstance(event, ToolStart):
            return {
                "type": "tool_start",
                "tool": event.tool,
                "label": event.label,
                "arguments": event.arguments,
                "call_id": event.call_id,
            }
        if isinstance(event, TextDelta) and event.text:
            return {"type": "text_delta", "text": event.text}
        if isinstance(event, ToolStep):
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

    # 完成已落库回合的事实标签绑定、双后台调度、观测汇总与 done 事件帧拼装
    def _finalize_persisted_turn(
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
        start_idx: int,
    ) -> dict[str, object]:
        if fact_used:
            self.memory.finalize_turn_fact(turn_tag, message_id=user_msg_id)
        self.background_consolidator.touch_session(chat_id)
        scheduled = (
            self.background_consolidator.maybe_schedule(chat_id)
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
            self.background_compactor.maybe_schedule(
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
            "cache": self.cache_monitor.summary(since=start_idx, session_key=chat_id),
            "consolidation_scheduled": scheduled,
            "compaction_scheduled": compact_scheduled,
        }
        if guarded_llm.breach is not None:
            done_payload["budget_exceeded"] = guarded_llm.breach.reason
        telemetry = self._collect_telemetry(session_key=chat_id)
        if telemetry:
            done_payload["telemetry"] = telemetry
        return done_payload

    # 内部生成器：同会话加锁串行执行，支持 abort_turn 与外部信号协同取消；成功后原子成对落库，取消/中断零脏写
    def _run_stream_turn(
        self,
        clean_text: str,
        chat_id: str,
        *,
        on_event: Callable[[AgentEvent], None] | None,
        abort_signal: AbortSignal | None = None,
    ) -> Generator[dict[str, object], None, None]:
        turn_controller = AbortController()
        unsub_external = (
            abort_signal.subscribe(
                lambda: turn_controller.abort(abort_signal.reason or "外部已取消当前请求")
            )
            if abort_signal is not None
            else None
        )
        try:
            if turn_controller.signal.aborted:
                yield {
                    "type": "aborted",
                    "reason": turn_controller.signal.reason or "请求已取消",
                    "chat_id": chat_id,
                }
                return

            done_payload: dict[str, object] | None = None
            aborted_payload: dict[str, object] | None = None
            with self.session_runtime.turn_lock(chat_id):
                self.session_runtime.register_abort(chat_id, turn_controller)
                turn_persisted = False
                turn_ended = False
                fact_used = False
                turn_tag = uuid.uuid4().hex[:12]
                try:
                    if turn_controller.signal.aborted:
                        aborted_payload = {
                            "type": "aborted",
                            "reason": turn_controller.signal.reason or "请求已取消",
                            "chat_id": chat_id,
                        }
                    else:
                        with self._llm_lock:
                            active_llm = self.llm
                        active_profile = _resolve_model_profile(active_llm)
                        vision_enabled = (
                            active_profile.vision is not False if active_profile is not None else True
                        )
                        (
                            context,
                            turn_ctx,
                            outbound_collector,
                            image_collector,
                            turn_created_at,
                            snapshot_compacted_until,
                        ) = self._prepare_turn_context(
                            chat_id, clean_text, turn_tag, vision_enabled=vision_enabled
                        )
                        traces: list[dict[str, object]] = []
                        thinking_parts: list[str] = []
                        reply = ""
                        aborted_reason: str | None = None
                        start_idx = self.cache_monitor.snapshot_index()
                        turn_projector = self.context_assembler.create_turn_projector(
                            image_collector=image_collector
                        )

                        # 触发视觉 HTTP 400 降级时同步关闭本轮后续图片工具与投影器注入
                        def _on_vision_degrade() -> None:
                            turn_ctx["vision_enabled"] = False
                            turn_projector.disable_vision()

                        fallback_llm = _VisionFallbackLLM(
                            self.cache_monitor.wrap(active_llm, session_key=chat_id),
                            on_degrade=_on_vision_degrade,
                        )
                        guarded_llm = GuardedTurnLLM(
                            fallback_llm,
                            max_steps=self.max_turn_steps,
                            max_tokens=self.max_turn_tokens,
                            max_seconds=self.max_turn_seconds,
                            max_repeated_tool_calls=self.max_repeated_tool_calls,
                            clock=self._clock,
                        )
                        with closing(
                            iter_react(
                                guarded_llm,
                                context,
                                self._tool_registry,
                                convert_to_llm=turn_projector,
                                tool_context=turn_ctx,
                                before_tool_call=self._make_before_tool_call(),
                                options=StreamOptions(
                                    session_id=chat_id,
                                    abort_signal=turn_controller.signal,
                                ),
                            )
                        ) as react_events:
                            for event in react_events:
                                if isinstance(event, ToolStart):
                                    if event.tool == "remember_fact":
                                        fact_used = True
                                    guarded_llm.observe_tool_call(event.tool, event.arguments)
                                self._emit_event(chat_id, event)
                                if on_event is not None:
                                    on_event(event)
                                if isinstance(event, StreamError):
                                    if event.reason == "aborted":
                                        aborted_reason = (
                                            event.error_message
                                            or turn_controller.signal.reason
                                            or "请求已取消"
                                        )
                                        break
                                    raise RuntimeError(event.error_message)
                                if isinstance(event, TurnEnd):
                                    turn_ended = True
                                    reply = event.reply
                                    continue
                                frame = self._stream_event_to_frame(
                                    event, thinking_parts=thinking_parts, traces=traces
                                )
                                if frame is not None:
                                    yield frame

                        if aborted_reason is not None or turn_controller.signal.aborted:
                            aborted_payload = {
                                "type": "aborted",
                                "reason": aborted_reason
                                or turn_controller.signal.reason
                                or "请求已取消",
                                "chat_id": chat_id,
                            }
                        else:
                            user_msg_id, assistant_msg_id = self.state.append_turn(
                                chat_id,
                                clean_text,
                                reply,
                                created_at=turn_created_at,
                            )
                            turn_persisted = True
                            done_payload = self._finalize_persisted_turn(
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
                                outbound_files=outbound_collector.snapshot(),
                                start_idx=start_idx,
                            )
                finally:
                    if not turn_ended:
                        turn_controller.abort("连接已断开")
                        self._emit_event(
                            chat_id,
                            TaskEvent(kind="turn_aborted", duration_ms=0.0, error="turn_interrupted"),
                        )
                    if not turn_persisted and fact_used:
                        self.memory.finalize_turn_fact(turn_tag, message_id=None)
                    self.session_runtime.unregister_abort(chat_id, turn_controller)

            if aborted_payload is not None:
                yield aborted_payload
            elif done_payload is not None:
                yield done_payload
        finally:
            if unsub_external is not None:
                unsub_external()

    # 处理一轮完整同步对话：直接消费 stream_chat 单一实现，被取消时抛 StreamAbortedError
    def chat(
        self,
        text: str,
        chat_id: str = "default",
        *,
        on_event: Callable[[AgentEvent], None] | None = None,
        abort_signal: AbortSignal | None = None,
    ) -> dict[str, object]:
        result: dict[str, object] = {}
        with closing(
            self.stream_chat(
                text,
                chat_id=chat_id,
                on_event=on_event,
                abort_signal=abort_signal,
            )
        ) as frames:
            for frame in frames:
                if frame.get("type") == "aborted":
                    raise StreamAbortedError(str(frame.get("reason") or "请求已取消"))
                if frame.get("type") == "done":
                    result = {k: v for k, v in frame.items() if k != "type"}
        return result

    # 在隔离后台会话中运行一轮受控 ReAct：显式 push_message 才送达与投影，禁止改写长期记忆并支持主对话忙时让位
    def run_background_turn(
        self,
        prompt: str,
        *,
        target_chat_id: str,
        deliver: Callable[[str], None],
        purpose: str = "background",
        llm: ModelInvoker | None = None,
        skip_if_busy: bool = True,
        max_pushes: int = DEFAULT_BACKGROUND_MAX_PUSHES,
        max_steps: int = DEFAULT_BACKGROUND_MAX_STEPS,
        max_tokens: int = DEFAULT_BACKGROUND_MAX_TOKENS,
        max_seconds: float = DEFAULT_BACKGROUND_MAX_SECONDS,
        abort_signal: AbortSignal | None = None,
    ) -> BackgroundTurnResult:
        with self._llm_lock:
            active_llm = llm if llm is not None else self.llm
        turn_day, turn_created_at = self._turn_clock_stamp()
        return run_isolated_background_turn(
            prompt=prompt,
            target_chat_id=target_chat_id,
            deliver=deliver,
            llm=active_llm,
            state=self.state,
            memory=self.memory,
            context_assembler=self.context_assembler,
            base_registry=self._tool_registry,
            session_runtime=self.session_runtime,
            cache_monitor=self.cache_monitor,
            turn_day=turn_day,
            turn_created_at=turn_created_at,
            purpose=purpose,
            skip_if_busy=skip_if_busy,
            max_pushes=max_pushes,
            max_steps=max_steps,
            max_tokens=max_tokens,
            max_seconds=max_seconds,
            max_repeated_tool_calls=self.max_repeated_tool_calls,
            clock=self._clock,
            abort_signal=abort_signal,
        )

    # 构造绑定当前应用存储、忙态锁、主动投影与后台回合能力的定时调度引擎
    def create_scheduler_engine(
        self,
        *,
        deliver: Callable[[str, str], None],
        chat_id: str | None = None,
        now_fn: Callable[[], datetime] | None = None,
    ) -> SchedulerEngine:
        return SchedulerEngine(
            store=self.schedule_store,
            is_busy=self.session_runtime.is_busy,
            deliver=deliver,
            append_proactive=lambda cid, text, ts: self.state.append_proactive_message(
                cid, text, created_at=ts
            ),
            run_background_turn=self.run_background_turn,
            chat_id=chat_id,
            now_fn=now_fn if now_fn is not None else self._scheduler_now,
        )

    # 线程安全读取当前生效的值班只读 ModelInvoker（支持 /model 热重载后实时生效）
    def _get_watch_llm(self) -> ModelInvoker:
        with self._llm_lock:
            return self.watch_llm

    # 构造绑定当前应用观察存储、值班模型、忙态锁与隔离后台回合能力的轻量值班引擎
    def create_watchman_engine(
        self,
        *,
        target_chat_id: str,
        deliver: Callable[[str], None],
        policy: WatchmanPolicy | None = None,
        now_fn: Callable[[], datetime] | None = None,
    ) -> WatchmanEngine:
        return WatchmanEngine(
            store=self.watch_store,
            watch_llm=self._get_watch_llm,
            memory=self.memory,
            state=self.state,
            cache_monitor=self.cache_monitor,
            target_chat_id=target_chat_id,
            is_busy=self.session_runtime.is_busy,
            deliver=deliver,
            run_background_turn=self.run_background_turn,
            policy=policy,
            now_fn=now_fn if now_fn is not None else self._scheduler_now,
        )

    # 运行统一观察源巡检（JSONL / 可选探针 / RSS-Atom / 本地到期扫描），并维护过期嘱托与待看保留期
    def collect_watch_events(
        self,
        *,
        enable_probes: bool = False,
        fetch_fn: FeedFetchFn | None = None,
        deadline_lookahead_days: int = DEFAULT_DEADLINE_LOOKAHEAD_DAYS,
        abort_signal: AbortSignal | None = None,
    ) -> list[SourceCollectReport]:
        return collect_all_sources(
            self.watch_store,
            enable_probes=enable_probes,
            fetch_fn=fetch_fn,
            deadline_lookahead_days=deadline_lookahead_days,
            abort_signal=abort_signal,
        )

    # 不经过模型，直接按关键词搜索本地 Markdown 文件（离线可用）
    def search(self, query: str, root: str = "data/memory", limit: int = 10) -> str:
        return self.memory.search_markdown(query, root=root, limit=limit)

    # 汇总当前 MEMORY.md 索引、rules/ 规则与最近 facts.md 备忘，供 /memory 命令查看
    def memory_overview(self) -> str:
        index = self.memory.read_memory_index() or "（暂无记忆索引）"
        rules = self.memory.read_rules_summary() or "（暂无行为规则）"
        facts = self.memory.read_recent_facts() or "（暂无事实备忘）"
        return (
            f"【记忆索引 (MEMORY.md)】\n{index}\n\n"
            f"【行为规则 (rules/)】\n{rules}\n\n"
            f"【事实备忘 (facts.md，按需检索不注入 Prompt)】\n{facts}"
        )

    # 绑定或解绑外部主动值班运行时的只读脱敏状态快照回调（供 /status 与 get_runtime_status 共享）
    def bind_proactive_status(
        self, provider: Callable[[], Mapping[str, object]] | None
    ) -> None:
        with self._llm_lock:
            self._proactive_status_provider = provider

    # 返回当前 Shell 执行模式（docker-sandbox 或 host-readonly，单源复用 shared.primitives）
    def execution_mode(self) -> str:
        raw_shell = self.tools_config.raw_config.get("shell")
        shell_cfg = raw_shell if isinstance(raw_shell, Mapping) else None
        return "docker-sandbox" if is_sandbox_shell_enabled(shell_cfg) else "host-readonly"

    # 拼装低频静态运行身份文本（仅含激活模型、执行模式与工作区路径，热聊期随系统提示词冻结守护 KV Cache）
    def runtime_identity(self) -> str:
        with self._llm_lock:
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
        mode = self.execution_mode()
        mode_desc = (
            "docker-sandbox（容器内核沙箱，支持完整 bash/管道/后台任务）"
            if mode == "docker-sandbox"
            else "host-readonly（宿主机只读命令白名单）"
        )
        return (
            f"- 激活模型：{model_line}\n"
            f"- 执行模式：{mode_desc}\n"
            f"- 工作区路径：{self.memory.workspace_dir}"
        )

    # 收集已绑定的主动值班运行时脱敏摘要（仅拷贝安全非机密字段，绝不暴露 Bot Token 或代理密码）
    def _collect_proactive_status(self) -> dict[str, object]:
        with self._llm_lock:
            provider = self._proactive_status_provider
        if provider is None:
            return {"wired": False, "state": "not_wired"}
        try:
            raw = provider()
        except Exception as exc:  # noqa: BLE001
            return {
                "wired": True,
                "state": "error",
                "last_error": redact_telegram_token(f"{type(exc).__name__}: {exc}"),
            }
        return {
            "wired": True,
            "state": str(raw.get("state") or "unknown"),
            "bot_username": str(raw.get("bot_username") or ""),
            "allowed_chat_id": str(raw.get("allowed_chat_id") or ""),
            "proxy_configured": bool(raw.get("proxy_configured", False)),
            "watch_interval": raw.get("watch_interval"),
            "daily_review_time": str(raw.get("daily_review_time") or ""),
            "last_error": redact_telegram_token(str(raw.get("last_error") or "")),
        }

    # 返回单一真相源的只读脱敏运行时状态快照（供 /status 与 get_runtime_status 共用，绝不泄漏任何密钥/令牌）
    def runtime_status_snapshot(self) -> dict[str, object]:
        with self._llm_lock:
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
            "proactive": self._collect_proactive_status(),
            "watch": self.watch_store.status_summary(),
            "scheduled_jobs": len(self.schedule_store.list_jobs(active_only=True)),
            "pending_inbox": pending_inbox,
            "memory_files": mem_index["files"],
            "memory_index": mem_index,
            "messages": self.state.count_messages(),
            "retriever": self.memory.retriever.name,
            "tools": self._tool_registry.names,
        }

    # 返回系统运行状态摘要（复用 runtime_status_snapshot 单一信源，并补充插件、观测与双后台状态）
    def status(self) -> dict[str, object]:
        snapshot = self.runtime_status_snapshot()
        return {
            "status": "ok",
            **snapshot,
            "plugins": list(self.tools_config.plugins),
            "observers": [obs.name for obs in self.observers],
            "telemetry": self._collect_telemetry(),
            "cache": self.cache_monitor.summary(),
            "consolidation": self.background_consolidator.status(),
            "compaction": {
                **self.background_compactor.status(),
                **self.state.degraded_session_stats(),
            },
        }


# 按环境变量或显式路径构建默认 AssistantApp 实例（自动优先从 user_config_dir / MY_HELPER_USER_CONFIG 加载模型配置）
def build_app(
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
    return AssistantApp(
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
    )
