"""Layer 3 线程安全有界运行期事件总线（小广播站）：非阻塞扇出、慢消费者丢旧保新、集中隐私脱敏与毫秒级停机唤醒。"""
from __future__ import annotations

import contextlib
import queue
import re
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import TracebackType

from personal_assistant.assistant.telegram_client import redact_telegram_token
from personal_assistant.shared.primitives import require_positive_int

DEFAULT_MAX_SUBSCRIBERS = 32
DEFAULT_SUBSCRIBER_QUEUE_SIZE = 64

EVENT_CHAT_UPDATED = "chat_updated"
EVENT_PROACTIVE_MESSAGE = "proactive_message"
EVENT_JOBS_UPDATED = "jobs_updated"
EVENT_WATCH_UPDATED = "watch_updated"
EVENT_PROACTIVE_STATUS = "proactive_status"
EVENT_MODEL_CHANGED = "model_changed"
EVENT_MEMORY_UPDATED = "memory_updated"
EVENT_BACKGROUND_TASK_DONE = "background_task_done"

_FORBIDDEN_PAYLOAD_KEYS = frozenset(
    {
        "allowed_chat_id",
        "api_key",
        "assistant_content",
        "authorization",
        "body",
        "bot_token",
        "content",
        "cookie",
        "message",
        "messages",
        "output",
        "output_tail",
        "password",
        "prompt",
        "proxy_url",
        "reply",
        "secret",
        "text",
        "thinking",
        "token",
        "user_content",
    }
)
_MAX_SANITIZE_DEPTH = 6
_INLINE_TELEGRAM_CHAT_RE = re.compile(r"(?i)(?<![A-Za-z0-9_])telegram:-?\d+\b")

__all__ = [
    "BusEvent",
    "DEFAULT_MAX_SUBSCRIBERS",
    "DEFAULT_SUBSCRIBER_QUEUE_SIZE",
    "EVENT_BACKGROUND_TASK_DONE",
    "EVENT_CHAT_UPDATED",
    "EVENT_JOBS_UPDATED",
    "EVENT_MEMORY_UPDATED",
    "EVENT_MODEL_CHANGED",
    "EVENT_PROACTIVE_MESSAGE",
    "EVENT_PROACTIVE_STATUS",
    "EVENT_WATCH_UPDATED",
    "EventBusLimitError",
    "EventSubscription",
    "RuntimeEventBus",
    "sanitize_event_for_broadcast",
]


# 订阅者数量达到总线硬上限时抛出的背压异常（供 Web SSE 端点映射为 503 Service Unavailable）
class EventBusLimitError(RuntimeError):
    pass


# 广播事件不可变快照：携带单调序号、事件类型、已脱敏元数据字典、时间戳与可选非私密会话标识
@dataclass(frozen=True)
class BusEvent:
    seq: int
    kind: str
    payload: dict[str, object]
    ts: float
    chat_id: str = ""

    # 转换为适合 JSON / SSE 下发的纯字典（浅拷贝防调用方误改内部负载）
    def to_dict(self) -> dict[str, object]:
        return {
            "seq": self.seq,
            "kind": self.kind,
            "ts": self.ts,
            "chat_id": self.chat_id,
            "payload": dict(self.payload),
        }


# 判断会话标识是否属于 Telegram 私密通道（需强制脱敏，绝不向网页端暴露聊天正文或 Telegram 会话号）
def _is_telegram_chat_id(chat_id: str) -> bool:
    return chat_id.strip().lower().startswith("telegram:")


# 脱敏单个字符串中的凭据与内嵌 telegram:<id> 标识（防止嵌套字段或日志文本泄露 Telegram 会话号）
def _sanitize_string(text: str) -> str:
    masked = redact_telegram_token(text)
    if _is_telegram_chat_id(masked):
        return "telegram:***"
    return _INLINE_TELEGRAM_CHAT_RE.sub("telegram:***", masked)


# 递归脱敏事件负载值：剔除敏感/正文键名与嵌套 telegram:* chat_id，并对所有字符串执行统一凭据与会话号脱敏
def _sanitize_value(value: object, *, depth: int = 0) -> object:
    if depth >= _MAX_SANITIZE_DEPTH:
        return ""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return _sanitize_string(value)
    if isinstance(value, Mapping):
        cleaned: dict[str, object] = {}
        for raw_key, raw_val in value.items():
            key = str(raw_key)
            key_lower = key.lower()
            if key_lower in _FORBIDDEN_PAYLOAD_KEYS:
                continue
            if key_lower == "chat_id" and isinstance(raw_val, str) and _is_telegram_chat_id(raw_val):
                cleaned.setdefault("channel", "telegram")
                continue
            cleaned[key] = _sanitize_value(raw_val, depth=depth + 1)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [_sanitize_value(item, depth=depth + 1) for item in value]
    return _sanitize_string(str(value))


# 集中隐私门禁：确保全局广播只携带失效元数据与脱敏摘要，强制收敛 telegram:* 负载为粗粒度渠道标记
def sanitize_event_for_broadcast(
    kind: str,
    payload: Mapping[str, object] | None = None,
    *,
    chat_id: str = "",
) -> tuple[str, dict[str, object]]:
    raw_payload = payload if isinstance(payload, Mapping) else {}
    payload_chat = raw_payload.get("chat_id")
    effective_chat = str(chat_id or (payload_chat if isinstance(payload_chat, str) else "") or "").strip()

    if _is_telegram_chat_id(effective_chat):
        if kind in {EVENT_CHAT_UPDATED, EVENT_PROACTIVE_MESSAGE}:
            default_source = "proactive" if kind == EVENT_PROACTIVE_MESSAGE else "chat"
            raw_source = str(raw_payload.get("source") or default_source).strip()
            safe_source = raw_source if raw_source in {"chat", "proactive"} else default_source
            return "", {"channel": "telegram", "source": safe_source}
        sanitized = _sanitize_value(raw_payload)
        clean_map = sanitized if isinstance(sanitized, dict) else {}
        clean_map.pop("chat_id", None)
        clean_map["channel"] = "telegram"
        return "", clean_map

    sanitized = _sanitize_value(raw_payload)
    clean_map = sanitized if isinstance(sanitized, dict) else {}
    safe_chat = _sanitize_string(effective_chat) if effective_chat else ""
    if "chat_id" in clean_map and isinstance(clean_map["chat_id"], str):
        if _is_telegram_chat_id(clean_map["chat_id"]):
            clean_map.pop("chat_id", None)
            clean_map["channel"] = "telegram"
    return safe_chat, clean_map


# 向目标有界队列写入关闭哨兵 None（若队列已满则丢弃最旧条目，确保阻塞消费者毫秒级唤醒）
def _wake_queue_with_sentinel(target: queue.Queue[BusEvent | None]) -> None:
    for _ in range(4):
        try:
            target.put_nowait(None)
            return
        except queue.Full:
            with contextlib.suppress(queue.Empty):
                target.get_nowait()


# 单路有界事件订阅句柄：支持上下文管理器、超时阻塞读取与幂等关闭
class EventSubscription:
    # 绑定订阅编号、有界队列、总线/本地关闭信号与退订回调
    def __init__(
        self,
        *,
        sub_id: int,
        event_queue: queue.Queue[BusEvent | None],
        bus_closed: threading.Event,
        local_closed: threading.Event,
        unsubscribe: Callable[[int], None],
    ) -> None:
        self._sub_id = sub_id
        self._queue = event_queue
        self._bus_closed = bus_closed
        self._local_closed = local_closed
        self._unsubscribe = unsubscribe

    # 判断当前订阅或底层总线是否已关闭
    @property
    def closed(self) -> bool:
        return self._local_closed.is_set() or self._bus_closed.is_set()

    # 等待下一条事件：收到真实事件返回 BusEvent，超时或已关闭返回 None（调用方可凭 closed 区分心跳与停机）
    def get(self, timeout: float = 15.0) -> BusEvent | None:
        if self.closed:
            return None
        try:
            if timeout <= 0.0:
                item = self._queue.get_nowait()
            else:
                item = self._queue.get(timeout=timeout)
        except queue.Empty:
            return None
        if self.closed or item is None:
            return None
        return item

    # 幂等关闭订阅：立即置位关闭信号、从总线注销并写入哨兵唤醒所有阻塞等待者
    def close(self) -> None:
        was_closed = self._local_closed.is_set()
        self._local_closed.set()
        if not was_closed:
            with contextlib.suppress(Exception):
                self._unsubscribe(self._sub_id)
        _wake_queue_with_sentinel(self._queue)

    # 支持 with 语法自动管理订阅生命周期
    def __enter__(self) -> EventSubscription:
        return self

    # 退出上下文时保证退订并释放队列引用
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        del exc_type, exc_val, exc_tb
        self.close()


# 线程安全有界进程内广播总线：慢消费者自动丢最旧条目，fail-open 吞掉观察者异常，close 立即唤醒全部阻塞端
class RuntimeEventBus:
    # 初始化最大订阅者上限、每路有界队列容量与线程同步原语
    def __init__(
        self,
        *,
        max_subscribers: int = DEFAULT_MAX_SUBSCRIBERS,
        queue_size: int = DEFAULT_SUBSCRIBER_QUEUE_SIZE,
    ) -> None:
        self._max_subscribers = require_positive_int(max_subscribers, "max_subscribers")
        self._queue_size = require_positive_int(queue_size, "queue_size")
        self._lock = threading.Lock()
        self._closed_event = threading.Event()
        self._closed = False
        self._next_seq = 0
        self._next_sub_id = 0
        self._subscribers: dict[int, tuple[queue.Queue[BusEvent | None], threading.Event]] = {}
        self._observers: list[Callable[[BusEvent], None]] = []

    # 返回总线允许的最大活跃订阅者数量
    @property
    def max_subscribers(self) -> int:
        return self._max_subscribers

    # 返回总线是否已经关闭
    @property
    def closed(self) -> bool:
        return self._closed_event.is_set()

    # 返回当前已发布的最新单调递增事件序号（未发布时为 0）
    @property
    def latest_seq(self) -> int:
        with self._lock:
            return self._next_seq

    # 返回当前活跃订阅者数量
    @property
    def subscriber_count(self) -> int:
        with self._lock:
            return len(self._subscribers)

    # 注册一个同步 fail-open 观察回调（仅用于轻量进程内观测，异常绝不影响发布者）
    def add_observer(self, observer: Callable[[BusEvent], None]) -> None:
        with self._lock:
            if not self._closed and observer not in self._observers:
                self._observers.append(observer)

    # 注销先前注册的同步观察回调
    def remove_observer(self, observer: Callable[[BusEvent], None]) -> None:
        with self._lock:
            with contextlib.suppress(ValueError):
                self._observers.remove(observer)

    # 注销单个订阅者句柄（由 EventSubscription.close 调用）
    def _unsubscribe(self, sub_id: int) -> None:
        with self._lock:
            self._subscribers.pop(sub_id, None)

    # 创建一条新的有界订阅；已关闭总线立即返回已关闭句柄，达到上限时抛出 EventBusLimitError
    def subscribe(self) -> EventSubscription:
        with self._lock:
            if self._closed:
                closed_flag = threading.Event()
                closed_flag.set()
                return EventSubscription(
                    sub_id=0,
                    event_queue=queue.Queue(maxsize=1),
                    bus_closed=self._closed_event,
                    local_closed=closed_flag,
                    unsubscribe=lambda _sid: None,
                )
            if len(self._subscribers) >= self._max_subscribers:
                raise EventBusLimitError(
                    f"实时事件订阅数已达上限（{self._max_subscribers}），请稍后重试。"
                )
            self._next_sub_id += 1
            sub_id = self._next_sub_id
            sub_queue: queue.Queue[BusEvent | None] = queue.Queue(maxsize=self._queue_size)
            local_closed = threading.Event()
            self._subscribers[sub_id] = (sub_queue, local_closed)
        return EventSubscription(
            sub_id=sub_id,
            event_queue=sub_queue,
            bus_closed=self._closed_event,
            local_closed=local_closed,
            unsubscribe=self._unsubscribe,
        )

    # 非阻塞、fail-open 发布事件：锁内仅递增序号与拍快照，锁外执行脱敏、丢旧入队与同步观察者分发
    def publish(
        self,
        kind: str,
        payload: Mapping[str, object] | None = None,
        *,
        chat_id: str = "",
    ) -> int:
        try:
            clean_kind = kind.strip() if isinstance(kind, str) else ""
            if not clean_kind:
                return 0
            with self._lock:
                if self._closed:
                    return 0
                self._next_seq += 1
                seq = self._next_seq
                targets = list(self._subscribers.values())
                observers = list(self._observers)

            safe_chat, safe_payload = sanitize_event_for_broadcast(
                clean_kind, payload, chat_id=chat_id
            )
            event = BusEvent(
                seq=seq,
                kind=clean_kind,
                payload=safe_payload,
                ts=time.time(),
                chat_id=safe_chat,
            )

            for sub_queue, local_closed in targets:
                if local_closed.is_set() or self._closed_event.is_set():
                    continue
                try:
                    sub_queue.put_nowait(event)
                except queue.Full:
                    try:
                        dropped = sub_queue.get_nowait()
                    except queue.Empty:
                        dropped = None
                    else:
                        if dropped is None:
                            with contextlib.suppress(queue.Full):
                                sub_queue.put_nowait(None)
                            continue
                    with contextlib.suppress(queue.Full):
                        sub_queue.put_nowait(event)

            for observer in observers:
                try:
                    observer(event)
                except Exception:  # noqa: BLE001
                    continue
            return seq
        except Exception:  # noqa: BLE001
            return 0

    # 幂等关闭总线：立即置位关闭信号并向全部活跃订阅队列压入 None 哨兵，瞬间解除所有阻塞等待
    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._closed_event.set()
            targets = list(self._subscribers.values())
            self._subscribers.clear()
            self._observers.clear()
        for sub_queue, local_closed in targets:
            local_closed.set()
            _wake_queue_with_sentinel(sub_queue)
