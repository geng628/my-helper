"""Layer 3 单线程 asyncio 事件总线、类型化事件目录与中心化脱敏隐私闸门。"""
from __future__ import annotations

import asyncio
import inspect
import re
import sys
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, fields, is_dataclass, replace
from types import MappingProxyType
from typing import Literal, TextIO, TypeVar
from urllib.parse import quote, unquote, urlparse

from personal_assistant.ai.providers.http import redact_error_tokens
from personal_assistant.assistant.attachments import AttachmentMeta, OutboundFile
from personal_assistant.assistant.schedule_store import JobKind
from personal_assistant.shared.primitives import (
    now_shanghai,
    require_non_negative_float,
    require_positive_int,
)

WatchAction = Literal["wake", "inbox", "log"]
ChannelState = Literal["not_configured", "disabled", "starting", "running", "error", "stopped"]
ConfigReloadScope = Literal["models", "channels", "watch"]
ToolStreamKind = Literal["stdout", "stderr", "status"]
OutboundSource = Literal["chat", "proactive", "system"]
StateChangeScope = Literal[
    "messages",
    "sessions",
    "jobs",
    "watch",
    "memory",
    "models",
    "channels",
    "tasks",
]

DEFAULT_MAX_STREAM_SUBSCRIBERS = 32
DEFAULT_STREAM_QUEUE_SIZE = 256

_EMPTY_MAPPING: Mapping[str, object] = MappingProxyType({})
_E = TypeVar("_E", bound="BaseEvent")

# 通道无关的令牌与请求头脱敏正则（覆盖 Bearer/Basic 含冒号令牌、/bot<token>、bot<digits>:<token>、裸 <digits>:<token> 与查询凭据）
_BOT_PATH_TOKEN_RE = re.compile(r"(/bot)[^\s/?#]+")
_BOT_PREFIX_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])bot\d+(?::|%3[aA])[A-Za-z0-9_-]+")
_COLON_TOKEN_RE = re.compile(r"\b\d{5,}(?::|%3[aA])[A-Za-z0-9_-]{12,}\b")
_BASIC_AUTH_RE = re.compile(r"(?i)\bbasic\s+[A-Za-z0-9+/=]{8,}")
_BEARER_FULL_RE = re.compile(r"""(?i)\bbearer\s+[^\s"'`,;)\]}<>]+""")
_AUTH_HEADER_RE = re.compile(
    r"""(?i)((?:proxy-)?authorization["']?\s*[:=]\s*["']?(?:basic|bearer)\s+)[^\s"'`,;)\]}<>]+"""
)
_QUERY_SECRET_RE = re.compile(
    r"(?i)([?&](?:token|bot_token|api_key|apikey|access_token|refresh_token|secret|password|passwd)=)[^&\s#]+"
)
_TOKEN_SCAN_RE = re.compile(r"""[^\s"'`,;()\[\]{}<>=]+""")

# 广播前无条件剥离的原始正文与敏感字段键名（先归一为小写下划线再比对，严防原始体或密钥经 SSE 泄漏）
_BROADCAST_RAW_BODY_KEYS: frozenset[str] = frozenset(
    {
        "arguments",
        "body",
        "chunk",
        "command",
        "content",
        "cookies",
        "headers",
        "observation",
        "output_tail",
        "payload",
        "prompt",
        "raw_body",
        "raw_content",
        "reply",
        "request_body",
        "response_body",
        "text",
        "thinking",
    }
)
_SECRET_EXACT_KEYS: frozenset[str] = frozenset(
    {
        "access_token",
        "api_key",
        "apikey",
        "auth_token",
        "authorization",
        "bot_token",
        "client_secret",
        "cookie",
        "cookies",
        "credential",
        "credentials",
        "passwd",
        "password",
        "private_key",
        "proxy_authorization",
        "proxy_password",
        "refresh_token",
        "secret",
        "secret_key",
        "set_cookie",
        "token",
        "x_api_key",
        "x_goog_api_key",
        "x_subscription_token",
    }
)
_SECRET_SUFFIXES: tuple[str, ...] = (
    "_api_key",
    "_apikey",
    "_credential",
    "_credentials",
    "_passwd",
    "_password",
    "_private_key",
    "_secret",
    "_token",
)
_SAFE_TOKEN_META_KEYS: frozenset[str] = frozenset(
    {
        "has_token",
        "token_configured",
        "token_present",
    }
)

EventHandler = Callable[["BaseEvent"], None | Awaitable[None]]
InboundGuard = Callable[["InboundMessage"], bool | Awaitable[bool]]

__all__ = [
    "BackgroundTaskCompleted",
    "BaseEvent",
    "ChannelState",
    "ChannelStatusChanged",
    "ConfigReloadRequested",
    "ConfigReloadScope",
    "DEFAULT_MAX_STREAM_SUBSCRIBERS",
    "DEFAULT_STREAM_QUEUE_SIZE",
    "EventBus",
    "EventBusClosedError",
    "EventHandler",
    "EventStream",
    "GuardDeniedError",
    "InboundGuard",
    "InboundMessage",
    "JobKind",
    "OutboundMessage",
    "OutboundSource",
    "ScheduleFired",
    "SecretRedactor",
    "StateChangeScope",
    "StateChanged",
    "StreamDelta",
    "SubscriberLimitError",
    "SystemShutdown",
    "ThinkingDelta",
    "ToolStart",
    "ToolStep",
    "ToolStreamKind",
    "ToolUpdate",
    "TurnAbortRequested",
    "TurnError",
    "TurnFinished",
    "TurnStarted",
    "WatchAction",
    "WatchSignal",
    "mask_opaque_chat_id",
    "sanitize_event_for_broadcast",
]


# 生成全局唯一的十六进制事件标识
def _new_event_id() -> str:
    return uuid.uuid4().hex


# 生成北京时间 ISO-8601 秒级时间戳，保持全链路日志与事件时区一致
def _now_iso() -> str:
    return now_shanghai().isoformat(timespec="seconds")


# 返回共享的只读空映射，避免可变默认字典在不同事件实例间串改
def _empty_mapping() -> Mapping[str, object]:
    return _EMPTY_MAPPING


# 将字段键名规范化为小写下划线形式，统一识别连字符与大小写变体
def _normalize_key(key: str) -> str:
    return key.strip().lower().replace("-", "_")


# 判断映射键名是否属于敏感凭据字段（仅对布尔状态旗标如 has_token/token_configured 放行）
def _is_secret_key(key: str, value: object = None) -> bool:
    norm = _normalize_key(key)
    if isinstance(value, bool) and (
        norm in _SAFE_TOKEN_META_KEYS
        or norm.startswith("has_")
        or norm.endswith(("_configured", "_present", "_enabled"))
    ):
        return False
    if norm in _SECRET_EXACT_KEYS:
        return True
    return norm.endswith(_SECRET_SUFFIXES)


# 判断映射键名是否承载会话标识，便于递归对非本地不透明通道 ID 做脱敏
def _is_chat_id_key(key: str) -> bool:
    norm = _normalize_key(key)
    return norm == "chat_id" or norm.endswith("_chat_id")


# 判断映射键名是否承载会话标识集合
def _is_chat_id_list_key(key: str) -> bool:
    norm = _normalize_key(key)
    return norm == "chat_ids" or norm.endswith("_chat_ids")


# 从可能包含账密的 URL 中提取原始、URL 编码与 URL 解码三形态密码（容错非 URL 文本）
def _extract_url_passwords(raw: str) -> tuple[str, ...]:
    if "://" not in raw:
        return ()
    try:
        parsed = urlparse(raw)
        password = parsed.password
    except ValueError:
        return ()
    if not password:
        return ()
    candidates: list[str] = []
    for variant in (password, quote(password, safe=""), unquote(password)):
        if variant and variant not in candidates:
            candidates.append(variant)
    return tuple(candidates)


# 按调用方提供的不透明通道前缀动态构造最长优先正则，供全量文本与键名擦除不透明会话 ID
def _build_opaque_prefix_re(prefixes: tuple[str, ...]) -> re.Pattern[str] | None:
    clean = sorted({p for p in prefixes if p}, key=len, reverse=True)
    if not clean:
        return None
    joined = "|".join(re.escape(p) for p in clean)
    return re.compile(r"(?<![A-Za-z0-9])(" + joined + r""")[^\s"'`,;)\]}<>]+""")


# 将不透明外部会话标识脱敏为保留前缀的占位串，彻底隐去真实用户或群聊编号（最长前缀优先）
def mask_opaque_chat_id(chat_id: str, prefixes: Iterable[str] = ()) -> str:
    ordered = sorted({str(p) for p in prefixes if p}, key=len, reverse=True)
    for prefix in ordered:
        if chat_id.startswith(prefix):
            return f"{prefix}***"
    if ":" in chat_id:
        head, _ = chat_id.split(":", 1)
        return f"{head}:***" if head else "***"
    return "***"


# 判断指定会话标识是否命中调用方传入的不透明非本地通道规则（零硬编码通道名）
def _should_scrub_chat_id(
    chat_id: str,
    prefixes: tuple[str, ...],
    predicate: Callable[[str], bool] | None,
) -> bool:
    if not chat_id:
        return False
    if any(prefix and chat_id.startswith(prefix) for prefix in prefixes):
        return True
    if predicate is not None:
        return bool(predicate(chat_id))
    return False


# 事件总线已关闭后拒绝新建流订阅的异常
class EventBusClosedError(RuntimeError):
    pass


# 外部流订阅者达到上限（默认 32）时抛出的过载保护异常，供上层映射 429
class SubscriberLimitError(RuntimeError):
    pass


# Pipe B 故障关闭入站守卫拒绝请求时抛出的权限异常（携带守卫名与脱敏原因）
class GuardDeniedError(PermissionError):
    # 初始化被拒原因与触发拦截的守卫名称
    def __init__(self, reason: str, *, guard_name: str = "") -> None:
        super().__init__(reason)
        self.reason = reason
        self.guard_name = guard_name


# 所有事件共享的不可变基类：自动填充唯一 event_id 与北京时间 timestamp
@dataclass(frozen=True, slots=True)
class BaseEvent:
    event_id: str = field(default_factory=_new_event_id, kw_only=True)
    timestamp: str = field(default_factory=_now_iso, kw_only=True)
    correlation_id: str = field(default="", kw_only=True)


# 入站事件：任意通道归一化后的用户消息与附件元数据
@dataclass(frozen=True, slots=True)
class InboundMessage(BaseEvent):
    chat_id: str
    channel_id: str
    text: str
    attachments: tuple[AttachmentMeta, ...] = ()
    metadata: Mapping[str, object] = field(default_factory=_empty_mapping)


# 入站事件：用户主动中止或客户端断连触发的精准取消请求
@dataclass(frozen=True, slots=True)
class TurnAbortRequested(BaseEvent):
    chat_id: str
    reason: str = "用户已取消当前请求"
    clear_pending: bool = True
    target_correlation_id: str = ""


# 入站事件：持久化定时任务到期触发信号
@dataclass(frozen=True, slots=True)
class ScheduleFired(BaseEvent):
    job_id: str
    chat_id: str
    kind: JobKind
    due_key: str
    payload: str
    due_at: str
    fired_at: str


# 入站事件：值班巡检产出高信号动作后的统一事件
@dataclass(frozen=True, slots=True)
class WatchSignal(BaseEvent):
    event_ids: tuple[str, ...]
    source: str
    action: WatchAction
    summary: str


# 入站事件：沙箱后台长命令执行完毕后的回传事件
@dataclass(frozen=True, slots=True)
class BackgroundTaskCompleted(BaseEvent):
    execution_id: int
    chat_id: str
    command: str
    status: str
    exit_code: int | None
    duration_ms: float | None
    output_tail: str


# 入站事件：运行期配置热重载请求
@dataclass(frozen=True, slots=True)
class ConfigReloadRequested(BaseEvent):
    scope: ConfigReloadScope
    target: str = ""
    reason: str = ""


# 入站事件：进程收到关闭信号后广播的统一优雅退场事件
@dataclass(frozen=True, slots=True)
class SystemShutdown(BaseEvent):
    reason: str = "服务正在关闭"


# 出站/观测事件：单会话回合正式开始执行
@dataclass(frozen=True, slots=True)
class TurnStarted(BaseEvent):
    chat_id: str
    channel_id: str


# 出站/观测事件：模型流式增量正文分片
@dataclass(frozen=True, slots=True)
class StreamDelta(BaseEvent):
    chat_id: str
    text: str


# 出站/观测事件：模型流式增量思考分片
@dataclass(frozen=True, slots=True)
class ThinkingDelta(BaseEvent):
    chat_id: str
    text: str


# 出站/观测事件：工具调用开始通知
@dataclass(frozen=True, slots=True)
class ToolStart(BaseEvent):
    chat_id: str
    call_id: str
    tool: str
    label: str
    arguments: str


# 出站/观测事件：工具执行期间实时流式进度输出分片
@dataclass(frozen=True, slots=True)
class ToolUpdate(BaseEvent):
    chat_id: str
    call_id: str
    tool: str
    chunk: str
    label: str = ""
    stream: ToolStreamKind = "stdout"


# 出站/观测事件：单个工具调用完成后的脱敏摘要与耗时记录
@dataclass(frozen=True, slots=True)
class ToolStep(BaseEvent):
    chat_id: str
    call_id: str
    tool: str
    label: str
    arguments: str
    observation: str
    duration_ms: float
    is_error: bool
    details: Mapping[str, object] | None = None


# 出站/观测事件：发往目标通道的最终文本与附件投递请求
@dataclass(frozen=True, slots=True)
class OutboundMessage(BaseEvent):
    chat_id: str
    text: str
    source: OutboundSource = "chat"
    files: tuple[OutboundFile, ...] = ()
    origin_channel_id: str = ""
    mirror_proactive: bool = False
    cache: Mapping[str, object] = field(default_factory=_empty_mapping)


# 出站/观测事件：单回合结束后的完整脱敏汇总与缓存/遥测元数据
@dataclass(frozen=True, slots=True)
class TurnFinished(BaseEvent):
    chat_id: str
    reply: str
    thinking: str = ""
    message_id: int = 0
    tool_calls: tuple[Mapping[str, object], ...] = ()
    files: tuple[OutboundFile, ...] = ()
    cache: Mapping[str, object] = field(default_factory=_empty_mapping)
    consolidation_scheduled: bool = False
    compaction_scheduled: bool = False
    budget_exceeded: str = ""
    telemetry: Mapping[str, object] = field(default_factory=_empty_mapping)


# 出站/观测事件：单回合失败或被取消时的错误收口事件
@dataclass(frozen=True, slots=True)
class TurnError(BaseEvent):
    chat_id: str
    error: str
    aborted: bool = False
    error_kind: str = "runtime"


# 出站/观测事件：面向实时同步的极简状态失效元数据（严禁携带原始正文或密钥）
@dataclass(frozen=True, slots=True)
class StateChanged(BaseEvent):
    scope: StateChangeScope
    chat_id: str = ""
    detail: str = ""


# 出站/观测事件：通道生命周期状态变化快照（经中心脱敏后才可广播）
@dataclass(frozen=True, slots=True)
class ChannelStatusChanged(BaseEvent):
    channel_id: str
    state: ChannelState
    summary: Mapping[str, object] = field(default_factory=_empty_mapping)
    last_error: str = ""


# 中心化秘密脱敏器：统一串联通用凭据正则与动态活跃密钥供应器，递归净化事件与任意嵌套结构
class SecretRedactor:
    # 初始化静态初始密钥列表与动态供应器表（纯单线程无需线程锁）
    def __init__(self, *, extra_secrets: Iterable[str] = ()) -> None:
        self._static_secrets: tuple[str, ...] = tuple(
            item for item in (str(raw or "").strip() for raw in extra_secrets) if item
        )
        self._suppliers: dict[int, Callable[[], Iterable[str]]] = {}
        self._next_id: int = 1

    # 注册动态敏感词供应器（如活跃模型 API Key、通道令牌或代理密码），返回幂等注销回调
    def register_supplier(self, supplier: Callable[[], Iterable[str]]) -> Callable[[], None]:
        if not callable(supplier):
            raise TypeError("supplier 必须是可调用对象。")
        token = self._next_id
        self._next_id += 1
        self._suppliers[token] = supplier

        # 幂等移除当前注册的敏感词供应器
        def unregister() -> None:
            self._suppliers.pop(token, None)

        return unregister

    # 汇总静态与全部活跃供应器返回的凭据变体（含 URL 内嵌密码与编码/解码双形态），按长度降序防子串截断泄漏
    def _collect_secrets(self) -> tuple[str, ...]:
        raw_values: list[str] = list(self._static_secrets)
        for supplier in list(self._suppliers.values()):
            try:
                provided = supplier()
            except Exception:
                continue
            for item in provided:
                if isinstance(item, str):
                    clean = item.strip()
                    if clean:
                        raw_values.append(clean)

        expanded: set[str] = set()
        for val in raw_values:
            expanded.add(val)
            for url_pw in _extract_url_passwords(val):
                expanded.add(url_pw)
            encoded = quote(val, safe="")
            if encoded:
                expanded.add(encoded)
            decoded = unquote(val)
            if decoded:
                expanded.add(decoded)
        return tuple(sorted((s for s in expanded if s), key=len, reverse=True))

    # 对单段文本执行通用正则（先于 redact_error_tokens 完整覆盖含冒号 Bearer/bot 令牌，再跑代理账密与动态活跃密钥替换）
    def redact_text(self, text: str) -> str:
        if not text:
            return text
        masked = _AUTH_HEADER_RE.sub(r"\1***", text)
        masked = _BEARER_FULL_RE.sub("Bearer ***", masked)
        masked = _BOT_PATH_TOKEN_RE.sub(r"\1***", masked)
        masked = _BOT_PREFIX_TOKEN_RE.sub("bot***", masked)
        masked = _COLON_TOKEN_RE.sub("***", masked)
        masked = _BASIC_AUTH_RE.sub("Basic ***", masked)
        masked = _QUERY_SECRET_RE.sub(r"\1***", masked)
        masked = redact_error_tokens(masked)
        for secret in self._collect_secrets():
            masked = masked.replace(secret, "***")
        return masked

    # 递归脱敏任意值（含字典键、set/frozenset、bytes/bytearray、init=False dataclass、自定义对象与防循环引用）
    def redact_value(self, value: object) -> object:
        return self._redact_node(value, set())

    # 带活跃祖先集合防循环的内部递归脱敏实现
    def _redact_node(self, value: object, ancestors: set[int]) -> object:
        if value is None or isinstance(value, (bool, int, float)):
            return value
        if isinstance(value, str):
            return self.redact_text(value)
        if isinstance(value, bytearray):
            return bytearray(self.redact_text(value.decode("utf-8", errors="replace")).encode("utf-8"))
        if isinstance(value, (bytes, memoryview)):
            raw_bytes = bytes(value)
            return self.redact_text(raw_bytes.decode("utf-8", errors="replace")).encode("utf-8")

        obj_id = id(value)
        if obj_id in ancestors:
            return "<cycle>"
        ancestors.add(obj_id)
        try:
            if isinstance(value, Mapping):
                sanitized_map: dict[str, object] = {}
                for raw_k, raw_v in value.items():
                    raw_key = str(raw_k)
                    safe_key = self.redact_text(raw_key)
                    if _is_secret_key(raw_key, raw_v):
                        sanitized_map[safe_key] = "***"
                    else:
                        sanitized_map[safe_key] = self._redact_node(raw_v, ancestors)
                return sanitized_map
            if isinstance(value, tuple):
                return tuple(self._redact_node(item, ancestors) for item in value)
            if isinstance(value, list):
                return [self._redact_node(item, ancestors) for item in value]
            if isinstance(value, (set, frozenset)):
                redacted_items = [self._redact_node(item, ancestors) for item in value]
                try:
                    return frozenset(redacted_items) if isinstance(value, frozenset) else set(redacted_items)
                except TypeError:
                    return tuple(redacted_items) if isinstance(value, frozenset) else redacted_items
            if is_dataclass(value) and not isinstance(value, type):
                updates: dict[str, object] = {}
                for dc_field in fields(value):
                    if not dc_field.init:
                        continue
                    field_val = getattr(value, dc_field.name)
                    if _is_secret_key(dc_field.name, field_val):
                        updates[dc_field.name] = "***"
                    else:
                        updates[dc_field.name] = self._redact_node(field_val, ancestors)
                return replace(value, **updates)
            if not isinstance(value, type) and hasattr(value, "__dict__"):
                return self._redact_node(vars(value), ancestors)
            return self.redact_text(str(value))
        finally:
            ancestors.discard(obj_id)

    # 递归净化类型化事件并产出全新不可变副本，严禁原地篡改调用方数据
    def redact_event(self, event: _E) -> _E:
        if not isinstance(event, BaseEvent):
            raise TypeError(f"期望 BaseEvent 实例，实际收到 {type(event).__name__}")
        updates: dict[str, object] = {}
        for ev_field in fields(event):
            if not ev_field.init:
                continue
            raw_val = getattr(event, ev_field.name)
            if _is_secret_key(ev_field.name, raw_val):
                updates[ev_field.name] = "***"
            else:
                updates[ev_field.name] = self.redact_value(raw_val)
        return replace(event, **updates)


# 中心广播隐私闸门：递归剥离正文与密钥字段、脱敏凭据与键名，并在全量字符串/集合/对象中按通道元数据擦除不透明 chat_id
def sanitize_event_for_broadcast(
    event: BaseEvent | Mapping[str, object],
    *,
    redactor: SecretRedactor | None = None,
    opaque_chat_prefixes: Iterable[str] = (),
    is_opaque_chat_id: Callable[[str], bool] | None = None,
) -> dict[str, object]:
    active_redactor = redactor if redactor is not None else SecretRedactor()
    prefixes = tuple(p for p in (str(item or "") for item in opaque_chat_prefixes) if p)
    prefix_re = _build_opaque_prefix_re(prefixes)

    # 擦除任意文本中的不透明外部会话标识（覆盖整串命中、内嵌前缀片段与谓词命中令牌）并执行全量凭据脱敏
    def _sanitize_str(text: str) -> str:
        if not text:
            return text
        if _should_scrub_chat_id(text, prefixes, is_opaque_chat_id):
            return mask_opaque_chat_id(text, prefixes)
        scrubbed = prefix_re.sub(r"\1***", text) if prefix_re is not None else text
        if is_opaque_chat_id is not None:
            scrubbed = _TOKEN_SCAN_RE.sub(
                lambda m: mask_opaque_chat_id(m.group(0), prefixes)
                if is_opaque_chat_id(m.group(0))
                else m.group(0),
                scrubbed,
            )
        return active_redactor.redact_text(scrubbed)

    # 将任意值转换为可安全 JSON 序列化广播的净化副本（防循环引用，禁止原始对象/bytes/set 穿透）
    def _sanitize_node(value: object, ancestors: set[int]) -> object:
        if value is None or isinstance(value, (bool, int, float)):
            return value
        if isinstance(value, str):
            return _sanitize_str(value)
        if isinstance(value, (bytes, bytearray, memoryview)):
            return _sanitize_str(bytes(value).decode("utf-8", errors="replace"))

        obj_id = id(value)
        if obj_id in ancestors:
            return "<cycle>"
        ancestors.add(obj_id)
        try:
            if isinstance(value, Mapping):
                out: dict[str, object] = {}
                for raw_k, raw_v in value.items():
                    raw_key = str(raw_k)
                    norm = _normalize_key(raw_key)
                    if norm in _BROADCAST_RAW_BODY_KEYS or _is_secret_key(raw_key, raw_v):
                        continue
                    safe_key = _sanitize_str(raw_key)
                    if _is_chat_id_key(raw_key) and isinstance(raw_v, str):
                        if _should_scrub_chat_id(raw_v, prefixes, is_opaque_chat_id):
                            out[safe_key] = mask_opaque_chat_id(raw_v, prefixes)
                        else:
                            out[safe_key] = _sanitize_str(raw_v)
                        continue
                    if _is_chat_id_list_key(raw_key) and isinstance(raw_v, (list, tuple, set, frozenset)):
                        scrubbed_ids: list[object] = []
                        for item in raw_v:
                            if isinstance(item, str) and _should_scrub_chat_id(
                                item, prefixes, is_opaque_chat_id
                            ):
                                scrubbed_ids.append(mask_opaque_chat_id(item, prefixes))
                            else:
                                scrubbed_ids.append(_sanitize_node(item, ancestors))
                        out[safe_key] = scrubbed_ids
                        continue
                    out[safe_key] = _sanitize_node(raw_v, ancestors)
                return out
            if isinstance(value, (list, tuple, set, frozenset)):
                return [_sanitize_node(item, ancestors) for item in value]
            if is_dataclass(value) and not isinstance(value, type):
                raw_dict = {dc_field.name: getattr(value, dc_field.name) for dc_field in fields(value)}
                return _sanitize_node(raw_dict, ancestors)
            if not isinstance(value, type) and hasattr(value, "__dict__"):
                return _sanitize_node(vars(value), ancestors)
            return _sanitize_str(str(value))
        finally:
            ancestors.discard(obj_id)

    if isinstance(event, BaseEvent):
        raw_payload: dict[str, object] = {"type": type(event).__name__}
        for ev_field in fields(event):
            raw_payload[ev_field.name] = getattr(event, ev_field.name)
        sanitized = _sanitize_node(raw_payload, set())
        return sanitized if isinstance(sanitized, dict) else {}
    if isinstance(event, Mapping):
        sanitized = _sanitize_node(event, set())
        return sanitized if isinstance(sanitized, dict) else {}
    raise TypeError(f"期望 BaseEvent 或 Mapping，实际收到 {type(event).__name__}")


# 校验并归一化单个或元组事件类型声明，拒绝非 BaseEvent 子类以保持强类型路由
def _normalize_event_types(
    event_types: type[BaseEvent] | tuple[type[BaseEvent], ...],
) -> tuple[type[BaseEvent], ...]:
    items = (event_types,) if isinstance(event_types, type) else tuple(event_types)
    if not items:
        raise ValueError("event_types 不能为空。")
    for cls in items:
        if not isinstance(cls, type) or not issubclass(cls, BaseEvent):
            raise TypeError(f"事件类型必须是 BaseEvent 子类，实际收到 {cls!r}")
    return items


# 面向 SSE 或按会话流式消费者的有界异步事件流：支持背压丢旧与总线关闭瞬时唤醒
class EventStream:
    # 初始化流过滤条件、有界 asyncio 队列与背压丢弃统计
    def __init__(
        self,
        *,
        event_types: tuple[type[BaseEvent], ...],
        chat_id: str | None,
        correlation_id: str | None,
        maxsize: int,
        drop_oldest: bool,
        external: bool,
    ) -> None:
        self.event_types = event_types
        self.chat_id = chat_id
        self.correlation_id = correlation_id
        self.drop_oldest = drop_oldest
        self.external = external
        self._queue: asyncio.Queue[BaseEvent | None] = asyncio.Queue(
            maxsize=require_positive_int(maxsize, "maxsize")
        )
        self._closed: bool = False
        self._dropped_count: int = 0

    # 返回有界队列容量上限
    @property
    def maxsize(self) -> int:
        return self._queue.maxsize

    # 返回当前待消费事件数（不含已关闭哨兵之后的新事件）
    def qsize(self) -> int:
        return self._queue.qsize()

    # 判断队列当前是否为空
    def empty(self) -> bool:
        return self._queue.empty()

    # 返回因背压溢出被丢弃的事件累计数量
    @property
    def dropped_count(self) -> int:
        return self._dropped_count

    # 返回当前事件流是否已收到关闭哨兵
    @property
    def closed(self) -> bool:
        return self._closed

    # 判断给定事件是否命中本流的类型、chat_id 与 correlation_id 过滤条件
    def matches(self, event: BaseEvent) -> bool:
        if not isinstance(event, self.event_types):
            return False
        if self.chat_id is not None and getattr(event, "chat_id", None) != self.chat_id:
            return False
        if self.correlation_id is not None and event.correlation_id != self.correlation_id:
            return False
        return True

    # 非阻塞写入单条已脱敏事件；队列满时按 drop_oldest 策略丢最旧或丢最新，绝不拖慢生产者
    def push_nowait(self, event: BaseEvent) -> bool:
        if self._closed:
            return False
        if self._queue.full():
            if self.drop_oldest:
                try:
                    self._queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
                self._dropped_count += 1
            else:
                self._dropped_count += 1
                return False
        self._queue.put_nowait(event)
        return True

    # 幂等关闭流并立刻注入 None 哨兵唤醒所有阻塞在 get() 上的协程等待者
    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._queue.full():
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
            self._dropped_count += 1
        self._queue.put_nowait(None)

    # 异步获取下一条事件；当总线或流关闭且队列耗尽时返回 None
    async def get(self) -> BaseEvent | None:
        if self._closed and self._queue.empty():
            return None
        return await self._queue.get()

    # 非阻塞弹出下一条事件；队列空时抛出 asyncio.QueueEmpty
    def get_nowait(self) -> BaseEvent | None:
        return self._queue.get_nowait()

    # 支持 `async for event in stream:` 优雅迭代直至关闭
    def __aiter__(self) -> EventStream:
        return self

    # 产出下一条匹配事件，收到 None 关闭哨兵时终止异步迭代
    async def __anext__(self) -> BaseEvent:
        item = await self.get()
        if item is None:
            raise StopAsyncIteration
        return item


# 内部回调订阅记录：保存令牌、匹配事件类型与处理函数
@dataclass(frozen=True, slots=True)
class _CallbackSubscription:
    token: int
    event_types: tuple[type[BaseEvent], ...]
    handler: EventHandler


# 纯单线程 asyncio 双管道事件总线：Pipe A 故障开放脱敏广播 + Pipe B 故障关闭入站守卫
class EventBus:
    # 初始化事件总线：可选共享脱敏器、外部流订阅上限、回调观测超时与错误日志流
    def __init__(
        self,
        *,
        redactor: SecretRedactor | None = None,
        max_subscribers: int = DEFAULT_MAX_STREAM_SUBSCRIBERS,
        handler_timeout: float | None = None,
        log_stream: TextIO | None = None,
    ) -> None:
        self._redactor = redactor if redactor is not None else SecretRedactor()
        self._max_subscribers = require_positive_int(max_subscribers, "max_subscribers")
        self._handler_timeout = (
            require_non_negative_float(handler_timeout, "handler_timeout")
            if handler_timeout is not None
            else None
        )
        self._log_stream = log_stream if log_stream is not None else sys.stderr
        self._subscribers: dict[int, _CallbackSubscription] = {}
        self._unsubscribe_tokens: dict[Callable[[], None], int] = {}
        self._streams: set[EventStream] = set()
        self._inbound_guards: dict[str, InboundGuard] = {}
        self._next_sub_id: int = 1
        self._closed: bool = False

    # 暴露总线绑定的中心脱敏器，供通道或运行态注册动态凭据供应器
    @property
    def redactor(self) -> SecretRedactor:
        return self._redactor

    # 返回当前总线是否已关闭
    @property
    def closed(self) -> bool:
        return self._closed

    # 返回当前活跃的外部受限流订阅者数量（受 max_subscribers 上限约束）
    @property
    def external_subscriber_count(self) -> int:
        return sum(1 for stream in self._streams if stream.external)

    # 返回当前全部活跃流订阅者与回调订阅者总数
    @property
    def subscriber_count(self) -> int:
        return len(self._streams) + len(self._subscribers)

    # 输出经中心脱敏器净化后的异常日志，确保观测器报错不会反过来泄漏密钥或中断主流程
    def _log_error(self, message: str) -> None:
        safe = self._redactor.redact_text(message)
        try:
            self._log_stream.write(f"[EventBus] {safe}\n")
        except Exception:
            pass

    # --- Pipe A：故障开放的中心脱敏观测广播 ---

    # 注册类型化回调订阅者（支持同步或异步处理函数），返回幂等注销句柄
    def subscribe(
        self,
        event_types: type[BaseEvent] | tuple[type[BaseEvent], ...],
        handler: EventHandler,
    ) -> Callable[[], None]:
        types_tuple = _normalize_event_types(event_types)
        if not callable(handler):
            raise TypeError("handler 必须是可调用对象。")
        token = self._next_sub_id
        self._next_sub_id += 1
        self._subscribers[token] = _CallbackSubscription(
            token=token,
            event_types=types_tuple,
            handler=handler,
        )

        # 幂等注销当前回调订阅者
        def unsubscribe_handle() -> None:
            self._subscribers.pop(token, None)
            self._unsubscribe_tokens.pop(unsubscribe_handle, None)

        self._unsubscribe_tokens[unsubscribe_handle] = token
        return unsubscribe_handle

    # 支持凭注销句柄或原处理函数对象取消订阅（幂等，实际移除至少一项返回 True）
    def unsubscribe(self, handle_or_handler: Callable[..., object]) -> bool:
        token = self._unsubscribe_tokens.pop(handle_or_handler, None)
        if token is not None:
            return self._subscribers.pop(token, None) is not None
        removed = False
        for sub_token, sub in list(self._subscribers.items()):
            if sub.handler == handle_or_handler:
                self._subscribers.pop(sub_token, None)
                for fn, fn_token in list(self._unsubscribe_tokens.items()):
                    if fn_token == sub_token:
                        self._unsubscribe_tokens.pop(fn, None)
                removed = True
        return removed

    # 打开带过滤、有界背压与 32 订阅上限保护的异步事件流，退出上下文时自动回收槽位
    @asynccontextmanager
    async def open_stream(
        self,
        event_types: type[BaseEvent] | tuple[type[BaseEvent], ...] = (BaseEvent,),
        *,
        chat_id: str | None = None,
        correlation_id: str | None = None,
        maxsize: int = DEFAULT_STREAM_QUEUE_SIZE,
        drop_oldest: bool = True,
        external: bool = True,
    ) -> AsyncIterator[EventStream]:
        if self._closed:
            raise EventBusClosedError("事件总线已关闭，无法打开新事件流。")
        types_tuple = _normalize_event_types(event_types)
        if external and self.external_subscriber_count >= self._max_subscribers:
            raise SubscriberLimitError(
                f"外部事件流订阅者已达上限（{self._max_subscribers}），拒绝新建订阅。"
            )
        stream = EventStream(
            event_types=types_tuple,
            chat_id=chat_id,
            correlation_id=correlation_id,
            maxsize=maxsize,
            drop_oldest=drop_oldest,
            external=external,
        )
        self._streams.add(stream)
        try:
            yield stream
        finally:
            stream.close()
            self._streams.discard(stream)

    # 发布单条类型化事件：先中心脱敏一次，再非阻塞扇出至全部流队列，并隔离调用回调观测者
    async def publish(self, event: BaseEvent) -> None:
        if not isinstance(event, BaseEvent):
            raise TypeError(f"publish 仅接受 BaseEvent 子类实例，实际收到 {type(event).__name__}")
        if self._closed:
            return
        redacted = self._redactor.redact_event(event)

        for stream in list(self._streams):
            if stream.matches(redacted):
                stream.push_nowait(redacted)

        for sub in list(self._subscribers.values()):
            if self._closed:
                break
            if sub.token not in self._subscribers:
                continue
            if not isinstance(redacted, sub.event_types):
                continue
            try:
                result = sub.handler(redacted)
                if inspect.isawaitable(result):
                    if self._handler_timeout is not None:
                        await asyncio.wait_for(result, timeout=self._handler_timeout)
                    else:
                        await result
            except Exception as exc:
                self._log_error(
                    f"观测者 {sub.handler!r} 处理 {type(redacted).__name__} 失败：{exc}"
                )

    # 使用总线共享脱敏器生成可对外广播的安全字典负载（剥离正文与密钥并擦除不透明会话 ID）
    def sanitize_for_broadcast(
        self,
        event: BaseEvent | Mapping[str, object],
        *,
        opaque_chat_prefixes: Iterable[str] = (),
        is_opaque_chat_id: Callable[[str], bool] | None = None,
    ) -> dict[str, object]:
        return sanitize_event_for_broadcast(
            event,
            redactor=self._redactor,
            opaque_chat_prefixes=opaque_chat_prefixes,
            is_opaque_chat_id=is_opaque_chat_id,
        )

    # --- Pipe B：故障关闭的入站安全与权限控制钩子 ---

    # 注册具名入站安全守卫（禁止空名或重名），返回幂等注销回调
    def add_inbound_guard(self, name: str, guard: InboundGuard) -> Callable[[], None]:
        clean_name = str(name or "").strip()
        if not clean_name:
            raise ValueError("入站守卫名称不能为空。")
        if clean_name in self._inbound_guards:
            raise ValueError(f"入站守卫 {clean_name!r} 已存在，禁止重复注册。")
        if not callable(guard):
            raise TypeError("guard 必须是可调用对象。")
        self._inbound_guards[clean_name] = guard

        # 幂等注销当前具名入站守卫
        def remove_guard() -> None:
            if self._inbound_guards.get(clean_name) is guard:
                self._inbound_guards.pop(clean_name, None)

        return remove_guard

    # 顺序执行全部 Pipe B 入站守卫：总线已关闭、任何非 True 返回或异常（不含 CancelledError）均故障关闭抛出 GuardDeniedError
    async def check_inbound(self, event: InboundMessage) -> None:
        if not isinstance(event, InboundMessage):
            raise TypeError(f"check_inbound 仅接受 InboundMessage，实际收到 {type(event).__name__}")
        if self._closed:
            raise GuardDeniedError("事件总线已关闭，拒绝处理入站请求。", guard_name="event_bus_closed")
        for name, guard in list(self._inbound_guards.items()):
            if self._closed:
                raise GuardDeniedError("事件总线已关闭，拒绝处理入站请求。", guard_name="event_bus_closed")
            try:
                outcome = guard(event)
                if inspect.isawaitable(outcome):
                    outcome = await outcome
            except GuardDeniedError as exc:
                safe_reason = self._redactor.redact_text(exc.reason)
                raise GuardDeniedError(safe_reason, guard_name=exc.guard_name or name) from exc
            except Exception as exc:
                safe_err = self._redactor.redact_text(str(exc))
                raise GuardDeniedError(
                    f"入站守卫 {name!r} 执行异常，已按故障关闭策略拒绝：{safe_err}",
                    guard_name=name,
                ) from exc
            if outcome is not True:
                raise GuardDeniedError(
                    f"入站守卫 {name!r} 拒绝处理会话 {event.chat_id!r} 的请求。",
                    guard_name=name,
                )

    # 幂等关闭事件总线：立即唤醒全部流等待者并清空回调订阅，释放引用防泄漏
    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        for stream in list(self._streams):
            stream.close()
        self._streams.clear()
        self._subscribers.clear()
        self._unsubscribe_tokens.clear()
