"""Layer 1 事件与契约协议层（Pi ch04 第二层）：纯数据契约、12 种统一流式事件、模型档案与翻译器协议，零内部导入。"""
from __future__ import annotations

import base64
import binascii
import hashlib
import math
import os
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable

ALLOWED_IMAGE_MEDIA_TYPES: frozenset[str] = frozenset(
    {"image/png", "image/jpeg", "image/webp", "image/gif"}
)

ThinkingLevel = Literal["off", "minimal", "low", "medium", "high", "xhigh"]
THINKING_LEVELS: tuple[ThinkingLevel, ...] = ("off", "minimal", "low", "medium", "high", "xhigh")

CacheRetention = Literal["none", "short", "long"]
CACHE_RETENTIONS: tuple[CacheRetention, ...] = ("none", "short", "long")

StopReason = Literal["stop", "length", "toolUse", "error", "aborted"]
DoneReason = Literal["stop", "length", "toolUse"]
ErrorReason = Literal["error", "aborted"]
StreamErrorKind = Literal["", "aborted", "http", "timeout", "network", "other"]

THINKING_BUDGETS: dict[ThinkingLevel, int] = {
    "off": 0,
    "minimal": 1024,
    "low": 2048,
    "medium": 8192,
    "high": 16384,
    "xhigh": 32768,
}


# 按 Pi ch04 规则将目标思考级别夹紧到模型支持的级别集合（off 恒返回 off；其余先向上找、找不到再向下找）
def clamp_thinking_level(
    level: ThinkingLevel,
    supported: Sequence[ThinkingLevel],
) -> ThinkingLevel:
    if level not in THINKING_LEVELS:
        raise ValueError(f"非法的思考级别：{level!r}")
    if level == "off":
        return "off"
    supported_set = {item for item in supported if item in THINKING_LEVELS}
    if not supported_set:
        return "off"
    if level in supported_set:
        return level
    idx = THINKING_LEVELS.index(level)
    for candidate in THINKING_LEVELS[idx + 1 :]:
        if candidate in supported_set:
            return candidate
    for candidate in reversed(THINKING_LEVELS[:idx]):
        if candidate in supported_set:
            return candidate
    return "off"


# 单次大模型调用的 Token 消耗与服务端 KV 缓存命中记录
@dataclass(frozen=True)
class TokenUsage:
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    cache_write_tokens: int = 0

    # 返回本次请求命中的服务端缓存读取 token 数（cached_tokens 的语义别名）
    @property
    def cache_read_tokens(self) -> int:
        return self.cached_tokens

    # 返回本次请求未命中缓存且非缓存写入的常规输入 token 数（下界夹紧为 0）
    @property
    def uncached_input_tokens(self) -> int:
        return max(0, self.prompt_tokens - self.cached_tokens - self.cache_write_tokens)

    # 计算本次请求的服务端缓存命中率（无输入 token 时返回 None）
    @property
    def cache_hit_rate(self) -> float | None:
        if self.prompt_tokens <= 0:
            return None
        return round(self.cached_tokens / self.prompt_tokens, 4)


# 中立文本内容块
@dataclass(frozen=True)
class TextBlock:
    text: str


# 中立多模态图片内容块（仅允许 PNG/JPEG/WEBP/GIF 与合法 Base64，repr 绝不泄漏原始大串）
@dataclass(frozen=True)
class ImageBlock:
    media_type: str
    data_b64: str = field(repr=False)
    filename: str = ""

    # 校验图片 MIME 白名单、合法非空 Base64 与文件名类型（Layer 1 零 __setattr__ 约束）
    def __post_init__(self) -> None:
        if not isinstance(self.media_type, str) or self.media_type not in ALLOWED_IMAGE_MEDIA_TYPES:
            allowed = "、".join(sorted(ALLOWED_IMAGE_MEDIA_TYPES))
            raise ValueError(f"不支持的图片类型 {self.media_type!r}（仅允许：{allowed}）。")
        if (
            not isinstance(self.data_b64, str)
            or not self.data_b64
            or not self.data_b64.isascii()
            or any(ch.isspace() for ch in self.data_b64)
        ):
            raise ValueError("图片 Base64 数据必须为非空且无空白字符的 ASCII 字符串。")
        try:
            decoded = base64.b64decode(self.data_b64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("图片 Base64 数据格式非法。") from exc
        if not decoded:
            raise ValueError("图片 Base64 解码结果不能为空。")
        if not isinstance(self.filename, str):
            raise TypeError("ImageBlock.filename 必须是字符串。")

    # 从原始图片字节流便捷构造不可变 ImageBlock（自动规范化 MIME 大小写并做 Base64 编码）
    @classmethod
    def from_bytes(
        cls,
        data: bytes | bytearray,
        media_type: str,
        *,
        filename: str = "",
    ) -> "ImageBlock":
        if not isinstance(data, (bytes, bytearray)) or not data:
            raise ValueError("图片字节内容不能为空。")
        norm_mime = str(media_type or "").strip().lower()
        encoded = base64.b64encode(bytes(data)).decode("ascii")
        return cls(media_type=norm_mime, data_b64=encoded, filename=str(filename or ""))

    # 拼装标准 data URI 供 OpenAI 兼容协议线格式复用
    @property
    def data_uri(self) -> str:
        return f"data:{self.media_type};base64,{self.data_b64}"

    # 以 O(1) 精确计算解码后的图片原始字节大小
    @property
    def decoded_size_bytes(self) -> int:
        pad = 2 if self.data_b64.endswith("==") else (1 if self.data_b64.endswith("=") else 0)
        return (len(self.data_b64) * 3) // 4 - pad

    # 计算解码后图片字节的 SHA-256 十六进制指纹，供缓存前缀比对与日志脱敏展示
    @property
    def sha256(self) -> str:
        return hashlib.sha256(base64.b64decode(self.data_b64)).hexdigest()

    # 返回安全脱敏的调试表示，绝不将兆字节级原始 Base64 转储到日志或报错栈
    def __repr__(self) -> str:
        return (
            f"ImageBlock(media_type={self.media_type!r}, filename={self.filename!r}, "
            f"size_bytes={self.decoded_size_bytes}, sha256={self.sha256[:12]!r})"
        )


# 中立思维链内容块（可选携带 Anthropic / Gemini 思考签名）
@dataclass(frozen=True)
class ThinkingBlock:
    text: str
    signature: str = ""


# 中立工具调用请求块（纯数据结构，不含任何厂商线协议序列化逻辑）
@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str


UserBlock = TextBlock | ImageBlock
AssistantBlock = TextBlock | ThinkingBlock | ToolCall


# 中立用户消息（单轨保存纯文本 content 与可选不可变多模态图片元组 images）
@dataclass(frozen=True)
class UserMessage:
    content: str = ""
    images: tuple[ImageBlock, ...] = ()

    # 校验文本与图片元组类型，防止上层误传列表或非 ImageBlock 污染协议层
    def __post_init__(self) -> None:
        if not isinstance(self.content, str):
            raise TypeError("UserMessage.content 必须是字符串。")
        if not isinstance(self.images, tuple) or not all(
            isinstance(item, ImageBlock) for item in self.images
        ):
            raise TypeError("UserMessage.images 必须是 ImageBlock 元组。")

    # 返回纯文本内容（绝不包含原始图片 Base64，与 AssistantMessage.text 契约对称）
    @property
    def text(self) -> str:
        return self.content

    # 返回由可选 TextBlock 与全部 ImageBlock 组成的只读内容块视图
    @property
    def blocks(self) -> tuple[UserBlock, ...]:
        items: list[UserBlock] = []
        if self.content:
            items.append(TextBlock(text=self.content))
        items.extend(self.images)
        return tuple(items)

    # 从 TextBlock / ImageBlock 序列便捷构造中立 UserMessage
    @classmethod
    def from_blocks(cls, blocks: Sequence[UserBlock]) -> "UserMessage":
        texts: list[str] = []
        imgs: list[ImageBlock] = []
        for block in blocks:
            if isinstance(block, TextBlock):
                texts.append(block.text)
            elif isinstance(block, ImageBlock):
                imgs.append(block)
            else:
                raise TypeError(f"UserMessage 仅支持 TextBlock 或 ImageBlock：{block!r}")
        return cls(content="".join(texts), images=tuple(imgs))


# 中立助手消息（统一以内容块元组表达正文、思维链与工具调用）
@dataclass(frozen=True)
class AssistantMessage:
    blocks: tuple[AssistantBlock, ...] = ()
    stop_reason: StopReason | None = None
    usage: TokenUsage | None = None
    error_message: str = ""

    # 汇总消息内全部 TextBlock 拼接得到的纯文本回复
    @property
    def text(self) -> str:
        return "".join(block.text for block in self.blocks if isinstance(block, TextBlock))

    # 汇总消息内全部 ThinkingBlock 拼接得到的思维链文本
    @property
    def thinking(self) -> str:
        return "".join(block.text for block in self.blocks if isinstance(block, ThinkingBlock))

    # 提取消息内全部 ToolCall 工具调用元组
    @property
    def tool_calls(self) -> tuple[ToolCall, ...]:
        return tuple(block for block in self.blocks if isinstance(block, ToolCall))

    # 从纯文本便捷构造 AssistantMessage（空文本生成空 blocks 元组）
    @classmethod
    def from_text(
        cls,
        text: str,
        *,
        stop_reason: StopReason | None = None,
        usage: TokenUsage | None = None,
    ) -> "AssistantMessage":
        blocks: tuple[AssistantBlock, ...] = (TextBlock(text=text),) if text else ()
        return cls(blocks=blocks, stop_reason=stop_reason, usage=usage)


# 中立工具执行结果消息（保留 tool_call_id 与 tool_name，满足 OpenAI/Anthropic/Gemini 全协议翻译需求）
@dataclass(frozen=True)
class ToolResultMessage:
    tool_call_id: str
    tool_name: str
    content: str
    is_error: bool = False


Message = UserMessage | AssistantMessage | ToolResultMessage


# 底层中立工具签名契约（仅描述工具名、说明、参数与必填约束，不含厂商格式导出与本地执行逻辑）
@dataclass(frozen=True)
class ToolSchema:
    name: str
    description: str
    parameters: dict[str, str]
    param_enums: dict[str, tuple[str, ...]] | None = field(default=None, kw_only=True)
    required: tuple[str, ...] | None = field(default=None, kw_only=True)

    # 返回按参数声明顺序对齐的有效必填参数名元组（供各翻译器与参数校验单点复用）
    @property
    def required_names(self) -> tuple[str, ...]:
        if self.required is None:
            return tuple(self.parameters)
        allowed = set(self.required)
        return tuple(k for k in self.parameters if k in allowed)


# 统一中立推理上下文（独立承载系统提示词、消息轨迹与中立工具签名）
@dataclass(frozen=True)
class Context:
    system_prompt: str = ""
    messages: Sequence[Message] = ()
    tools: Sequence[ToolSchema] = ()


# 协同取消只读观察信号（对标 Web/Pi AbortSignal）：下游仅可观察状态、可中断等待与订阅回调，不可反向触发取消
class AbortSignal:
    # 初始化底层同步事件、互斥锁、原因文本与回调订阅表
    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._reason = ""
        self._listeners: list[tuple[int, Callable[[], None]]] = []
        self._next_id = 0

    # 返回当前信号是否已被触发取消
    @property
    def aborted(self) -> bool:
        return self._event.is_set()

    # 返回首次触发取消时记录的原因文本（未取消或未提供时返回空串）
    @property
    def reason(self) -> str:
        with self._lock:
            return self._reason

    # 可中断等待取消信号：信号触发返回 True，等待超时返回 False
    def wait(self, timeout: float | None = None) -> bool:
        return self._event.wait(timeout)

    # 注册取消回调并返回幂等退订函数；若注册时已处于取消态则在锁外立即同步调用一次
    def subscribe(self, callback: Callable[[], None]) -> Callable[[], None]:
        with self._lock:
            if self._event.is_set():
                run_now = True
                token = -1
            else:
                run_now = False
                token = self._next_id
                self._next_id += 1
                self._listeners.append((token, callback))
        if run_now:
            try:
                callback()
            except Exception:  # noqa: BLE001
                pass

            # 已触发信号的空退订句柄
            def _noop() -> None:
                return None

            return _noop

        # 从监听表移除当前回调，防止长生命周期信号残留对象引用
        def _unsubscribe() -> None:
            with self._lock:
                self._listeners = [(tid, cb) for tid, cb in self._listeners if tid != token]

        return _unsubscribe

    # 内部幂等触发入口（仅由 AbortController 调用）：首次触发记录原因并在锁外安全通知所有订阅者
    def _trigger(self, reason: str = "") -> bool:
        with self._lock:
            if self._event.is_set():
                return False
            self._reason = str(reason or "").strip()
            self._event.set()
            callbacks = [cb for _, cb in self._listeners]
            self._listeners.clear()
        for callback in callbacks:
            try:
                callback()
            except Exception:  # noqa: BLE001
                pass
        return True


# 协同取消控制器（对标 Web/Pi AbortController）：持有唯一触发权并向下游分发只读 AbortSignal
class AbortController:
    # 创建一对绑定的控制器与只读取消信号
    def __init__(self) -> None:
        self._signal = AbortSignal()

    # 返回可安全透传给下游模型、引擎与工具的只读取消信号
    @property
    def signal(self) -> AbortSignal:
        return self._signal

    # 幂等触发取消并广播给全部订阅者；首次触发返回 True，重复调用返回 False
    def abort(self, reason: str = "") -> bool:
        return self._signal._trigger(reason)


# 统一模型流式调用选项（各字段默认 None 表示沿用 ModelProfile 配置，显式传值即可单次覆写）
@dataclass(frozen=True)
class StreamOptions:
    temperature: float | None = None
    max_tokens: int | None = None
    reasoning: ThinkingLevel | None = None
    cache_retention: CacheRetention | None = None
    session_id: str | None = None
    abort_signal: AbortSignal | None = None


# 流式事件 1：流开始
@dataclass(frozen=True)
class StreamStart:
    partial: AssistantMessage = field(default_factory=AssistantMessage)


# 流式事件 2：文本内容块开始
@dataclass(frozen=True)
class TextStart:
    content_index: int
    partial: AssistantMessage = field(default_factory=AssistantMessage)


# 流式事件 3：文本增量片段
@dataclass(frozen=True)
class TextDelta:
    content_index: int
    text: str
    partial: AssistantMessage = field(default_factory=AssistantMessage)


# 流式事件 4：文本内容块结束
@dataclass(frozen=True)
class TextEnd:
    content_index: int
    text: str
    partial: AssistantMessage = field(default_factory=AssistantMessage)


# 流式事件 5：思维链内容块开始
@dataclass(frozen=True)
class ThinkingStart:
    content_index: int
    partial: AssistantMessage = field(default_factory=AssistantMessage)


# 流式事件 6：思维链增量片段
@dataclass(frozen=True)
class ThinkingDelta:
    content_index: int
    text: str
    partial: AssistantMessage = field(default_factory=AssistantMessage)


# 流式事件 7：思维链内容块结束
@dataclass(frozen=True)
class ThinkingEnd:
    content_index: int
    text: str
    partial: AssistantMessage = field(default_factory=AssistantMessage)


# 流式事件 8：工具调用内容块开始
@dataclass(frozen=True)
class ToolCallStart:
    content_index: int
    call_id: str
    name: str
    partial: AssistantMessage = field(default_factory=AssistantMessage)


# 流式事件 9：工具调用参数 JSON 增量片段
@dataclass(frozen=True)
class ToolCallDelta:
    content_index: int
    delta: str
    partial: AssistantMessage = field(default_factory=AssistantMessage)


# 流式事件 10：工具调用内容块结束
@dataclass(frozen=True)
class ToolCallEnd:
    content_index: int
    tool_call: ToolCall
    partial: AssistantMessage = field(default_factory=AssistantMessage)


# 流式事件 11：流正常完成（携带终止原因、完整 AssistantMessage、Token 用量与首字/总耗时）
@dataclass(frozen=True)
class StreamDone:
    reason: DoneReason
    message: AssistantMessage
    usage: TokenUsage | None = None
    ttft_ms: float | None = None
    latency_ms: float = 0.0


# 流式事件 12：流异常终止（将传输/HTTP/解析错误收敛为统一事件，并携带结构化状态码与错误分类）
@dataclass(frozen=True)
class StreamError:
    reason: ErrorReason
    message: AssistantMessage
    error_message: str
    latency_ms: float = 0.0
    status_code: int | None = None
    error_kind: StreamErrorKind = ""


AssistantMessageEvent = (
    StreamStart
    | TextStart
    | TextDelta
    | TextEnd
    | ThinkingStart
    | ThinkingDelta
    | ThinkingEnd
    | ToolCallStart
    | ToolCallDelta
    | ToolCallEnd
    | StreamDone
    | StreamError
)


# 当未配置有效模型或缺少 API Key 时抛出的异常
class LLMNotConfigured(RuntimeError):
    """未配置大模型参数时抛出。"""


# 当模型流式请求、ReAct 循环或底层传输被协同取消时抛出的结构化异常
class StreamAbortedError(RuntimeError):
    """流式调用或回合被协同取消时抛出。"""


# 解析并校验可选正整数字段（如 max_tokens / context_window，严格拒绝布尔值、浮点数与非正数）
def _parse_optional_positive_int(raw_value: object, name: str, field_name: str) -> int | None:
    if raw_value is None or raw_value == "":
        return None
    if isinstance(raw_value, bool):
        raise ValueError(f"模型 {name!r} 的 {field_name} 必须是正整数。")
    if isinstance(raw_value, int):
        parsed = raw_value
    elif isinstance(raw_value, str):
        stripped = raw_value.strip()
        if not stripped:
            return None
        try:
            parsed = int(stripped)
        except ValueError as error:
            raise ValueError(f"模型 {name!r} 的 {field_name} 必须是正整数。") from error
    else:
        raise ValueError(f"模型 {name!r} 的 {field_name} 必须是正整数。")
    if parsed < 1:
        raise ValueError(f"模型 {name!r} 的 {field_name} 必须大于等于 1。")
    return parsed


# 解析并校验思考级别枚举值
def _parse_thinking_level(raw_value: object, name: str) -> ThinkingLevel:
    if raw_value is None or raw_value == "":
        return "off"
    if not isinstance(raw_value, str):
        raise ValueError(f"模型 {name!r} 的 reasoning 必须是字符串。")
    normalized = raw_value.strip().lower()
    if not normalized:
        return "off"
    if normalized == "off":
        return "off"
    if normalized == "minimal":
        return "minimal"
    if normalized == "low":
        return "low"
    if normalized == "medium":
        return "medium"
    if normalized == "high":
        return "high"
    if normalized == "xhigh":
        return "xhigh"
    allowed = "、".join(THINKING_LEVELS)
    raise ValueError(f"模型 {name!r} 的 reasoning 取值非法：{raw_value!r}（允许：{allowed}）。")


# 解析并校验缓存保留策略枚举值
def _parse_cache_retention(raw_value: object, name: str) -> CacheRetention:
    if raw_value is None or raw_value == "":
        return "short"
    if not isinstance(raw_value, str):
        raise ValueError(f"模型 {name!r} 的 cache_retention 必须是字符串。")
    normalized = raw_value.strip().lower()
    if not normalized:
        return "short"
    if normalized == "none":
        return "none"
    if normalized == "short":
        return "short"
    if normalized == "long":
        return "long"
    allowed = "、".join(CACHE_RETENTIONS)
    raise ValueError(f"模型 {name!r} 的 cache_retention 取值非法：{raw_value!r}（允许：{allowed}）。")


# 解析并校验可选布尔能力字段（如 vision：兼容布尔值与 true/false/yes/no/on/off/1/0，拒绝非布尔整数与非法串）
def _parse_optional_bool(raw_value: object, name: str, field_name: str) -> bool | None:
    if raw_value is None or raw_value == "":
        return None
    if isinstance(raw_value, bool):
        return raw_value
    if isinstance(raw_value, str):
        normalized = raw_value.strip().lower()
        if not normalized:
            return None
        if normalized in {"true", "yes", "on", "1"}:
            return True
        if normalized in {"false", "no", "off", "0"}:
            return False
    raise ValueError(f"模型 {name!r} 的 {field_name} 必须是布尔值（true 或 false）。")


# 单个大模型的标准配置档案（单一路由键 api，零旧 provider 兼容壳）
@dataclass(frozen=True)
class ModelProfile:
    name: str
    api: str = "openai-completions"
    base_url: str = ""
    model: str = ""
    api_key: str = ""
    key_env: str = ""
    temperature: float = 0.2
    max_tokens: int | None = None
    reasoning: ThinkingLevel = "off"
    cache_retention: CacheRetention = "short"
    context_window: int | None = None
    vision: bool | None = None

    # 从标准 JSON 字典构造并严格校验 ModelProfile（拒绝旧 provider 字段、非法数值与越界参数）
    @classmethod
    def from_dict(cls, name: str, raw: dict[str, object]) -> "ModelProfile":
        if not isinstance(raw, dict):
            raise ValueError(f"模型 {name!r} 的配置必须是 JSON 对象。")
        if "provider" in raw:
            raise ValueError(f"模型 {name!r} 使用了已废弃字段 'provider'，请改用 'api'。")
        raw_api = raw.get("api")
        if raw_api is None:
            api = "openai-completions"
        elif isinstance(raw_api, str) and raw_api.strip():
            api = raw_api.strip().lower()
        else:
            raise ValueError(f"模型 {name!r} 的 api 必须是非空字符串。")

        base_url = str(raw.get("base_url") or "").strip()
        model = str(raw.get("model") or "").strip()
        api_key = str(raw.get("api_key") or "").strip()
        key_env = str(raw.get("key_env") or "").strip()
        raw_temp = raw.get("temperature", 0.2)
        if not base_url or not base_url.startswith(("http://", "https://")):
            raise ValueError(f"模型 {name!r} 的 base_url 必须以 http:// 或 https:// 开头。")
        if not model:
            raise ValueError(f"模型 {name!r} 缺少非空 model 名称。")
        if isinstance(raw_temp, bool) or not isinstance(raw_temp, (int, float, str)):
            raise ValueError(f"模型 {name!r} 的 temperature 必须是有限数字。")
        try:
            temp = float(raw_temp)
        except ValueError as error:
            raise ValueError(f"模型 {name!r} 的 temperature 必须是有限数字。") from error
        if not math.isfinite(temp) or not (0.0 <= temp <= 2.0):
            raise ValueError(f"模型 {name!r} 的 temperature 必须在 [0, 2] 之间且为有限数。")

        max_tokens = _parse_optional_positive_int(raw.get("max_tokens"), name, "max_tokens")
        context_window = _parse_optional_positive_int(
            raw.get("context_window"), name, "context_window"
        )
        reasoning = _parse_thinking_level(raw.get("reasoning"), name)
        cache_retention = _parse_cache_retention(raw.get("cache_retention"), name)
        vision = _parse_optional_bool(raw.get("vision"), name, "vision")
        return cls(
            name=name,
            api=api,
            base_url=base_url,
            model=model,
            api_key=api_key,
            key_env=key_env,
            temperature=temp,
            max_tokens=max_tokens,
            reasoning=reasoning,
            cache_retention=cache_retention,
            context_window=context_window,
            vision=vision,
        )

    # 解析实际可用的 API Key（优先使用直写的非空 api_key，其次读取 key_env 对应的环境变量）
    def resolve_api_key(self, env: Mapping[str, str] | None = None) -> str:
        inline_key = self.api_key.strip()
        if inline_key:
            return inline_key
        if self.key_env:
            source = os.environ if env is None else env
            return str(source.get(self.key_env, "")).strip()
        return ""

    # 输出完全脱敏的展示字典，严禁暴露任何明文 api_key
    def redacted_dict(self, env: Mapping[str, str] | None = None) -> dict[str, object]:
        resolved = self.resolve_api_key(env)
        if self.api_key.strip():
            key_source = "inline"
        elif self.key_env:
            key_source = f"env:{self.key_env}"
        else:
            key_source = "none"
        return {
            "api": self.api,
            "base_url": self.base_url,
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "context_window": self.context_window,
            "reasoning": self.reasoning,
            "cache_retention": self.cache_retention,
            "vision": self.vision,
            "api_key_configured": bool(resolved),
            "key_source": key_source,
        }


# 多模型注册表配置对象（对应标准 models.json 顶层结构，支持通用命名角色映射 roles）
@dataclass(frozen=True)
class ModelsConfig:
    default: str
    models: dict[str, ModelProfile]
    roles: dict[str, str] = field(default_factory=dict)

    # 从标准 JSON 字典构造 ModelsConfig 并校验默认模型与全部命名角色目标模型存在
    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> "ModelsConfig":
        if not isinstance(raw, dict):
            raise ValueError("模型配置顶层必须是 JSON 对象。")
        raw_models = raw.get("models")
        if not isinstance(raw_models, dict) or not raw_models:
            raise ValueError("模型配置必须包含非空的 models 映射。")
        parsed: dict[str, ModelProfile] = {}
        for raw_name, entry in raw_models.items():
            name = str(raw_name).strip()
            if not name:
                raise ValueError("模型名称不能为空。")
            if not isinstance(entry, dict):
                raise ValueError(f"模型 {name!r} 的配置必须是 JSON 对象。")
            parsed[name] = ModelProfile.from_dict(name, entry)
        default_name = str(raw.get("default") or "").strip()
        if not default_name:
            if len(parsed) == 1:
                default_name = next(iter(parsed))
            else:
                raise ValueError("配置多个模型时必须指定 default 默认模型。")
        if default_name not in parsed:
            raise ValueError(f"default 指向不存在的模型：{default_name!r}")
        raw_roles = raw.get("roles")
        roles: dict[str, str] = {}
        if raw_roles is not None:
            if not isinstance(raw_roles, dict):
                raise ValueError("roles 必须是角色名到模型名的映射对象。")
            for raw_role, raw_target in raw_roles.items():
                role_name = str(raw_role).strip()
                if not role_name:
                    raise ValueError("roles 中的角色名称不能为空。")
                if not isinstance(raw_target, str) or not raw_target.strip():
                    raise ValueError(f"角色 {role_name!r} 必须是模型名称字符串。")
                target_name = raw_target.strip()
                if target_name not in parsed:
                    raise ValueError(f"角色 {role_name!r} 指向不存在的模型：{target_name!r}")
                roles[role_name] = target_name
        return cls(default=default_name, models=parsed, roles=roles)

    # 按名称读取目标模型档案（缺省返回 default 模型）
    def get_profile(self, name: str | None = None) -> ModelProfile:
        target = (name or self.default).strip()
        if target not in self.models:
            available = "、".join(sorted(self.models))
            raise ValueError(f"未找到模型配置 {target!r}，可用模型：{available}")
        return self.models[target]

    # 导出全部模型配置的脱敏摘要，供终端打印与状态面板展示
    def redacted_dict(self, env: Mapping[str, str] | None = None) -> dict[str, object]:
        return {
            "default": self.default,
            "models": {name: profile.redacted_dict(env) for name, profile in self.models.items()},
            "roles": dict(self.roles),
        }


# 翻译器入职协议（Pi ch04 第三层宪法）：任意厂商协议只需实现 api 标识与 stream() 翻译方法
@runtime_checkable
class ApiProvider(Protocol):
    api: str

    # 将中立 Context 与 StreamOptions 翻译为厂商请求并吐出 12 种统一流式事件
    def stream(
        self,
        model: ModelProfile,
        context: Context,
        options: StreamOptions | None = None,
    ) -> Iterator[AssistantMessageEvent]: ...


# 绑定后的前台调用句柄协议（供 Agent Loop、缓存观测与业务编排统一消费）
@runtime_checkable
class ModelInvoker(Protocol):
    last_usage: TokenUsage | None

    # 流式发送中立上下文并产出统一 AssistantMessageEvent 事件流
    def stream(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> Iterator[AssistantMessageEvent]: ...

    # 同步消费流式调用并返回最终 AssistantMessage（遇到 StreamError 抛出 RuntimeError）
    def complete(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AssistantMessage: ...
