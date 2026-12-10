"""Layer 3 通道适配器协议与零硬编码能力路由注册表：纯基于通道能力谓词完成入站鉴权、出站投递与主动镜像。"""
from __future__ import annotations

import inspect
import sys
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, TextIO, runtime_checkable

from personal_assistant.assistant.events import (
    ChannelState,
    EventBus,
    OutboundMessage,
    SecretRedactor,
)

FallbackSink = Callable[[str, str], None | Awaitable[None]]

__all__ = [
    "AmbiguousChannelOwnershipError",
    "ChannelAdapter",
    "ChannelCapabilities",
    "ChannelRegistry",
    "ChannelRegistryError",
    "ChannelState",
    "DeliveryReport",
    "DuplicateChannelError",
    "FallbackSink",
    "UnauthorizedChatError",
    "matches_chat_namespace",
    "split_chat_namespace",
]


# 通道注册表配置或路由违规的统一基类异常
class ChannelRegistryError(ValueError):
    pass


# 试图重复注册相同 channel_id 时抛出的冲突异常
class DuplicateChannelError(ChannelRegistryError):
    pass


# 多个通道适配器同时声明归属同一会话或命名空间前缀时抛出的归属冲突异常
class AmbiguousChannelOwnershipError(ChannelRegistryError):
    pass


# 向未归属任何已注册授权通道的会话投递消息时抛出的拒绝异常
class UnauthorizedChatError(ChannelRegistryError):
    pass


# 通道适配器静态能力声明：供注册表在零通道名硬编码前提下完成前缀隔离、默认主动路由与特性发现
@dataclass(frozen=True, slots=True)
class ChannelCapabilities:
    chat_prefixes: tuple[str, ...] = ()
    mirrors_proactive_to_peers: bool = False
    receives_proactive_mirror: bool = False
    default_chat_id: str = ""
    supports_attachments: bool = False
    supports_streaming: bool = False


# 单次出站投递的结构化结果回报：记录主投递通道、成功镜像通道、失败镜像通道及是否触发兜底槽
@dataclass(frozen=True, slots=True)
class DeliveryReport:
    owner_channel_id: str
    mirrored_channel_ids: tuple[str, ...] = ()
    failed_mirror_channel_ids: tuple[str, ...] = ()
    used_fallback: bool = False


# 统一交互通道适配器协议：任意外部或本地交互端实现该契约即可免改核心代码接入事件总线
@runtime_checkable
class ChannelAdapter(Protocol):
    channel_id: str
    chat_prefixes: tuple[str, ...]
    mirrors_proactive_to_peers: bool
    receives_proactive_mirror: bool
    capabilities: ChannelCapabilities

    # 判断该通道是否唯一授权并拥有指定 chat_id
    def owns(self, chat_id: str) -> bool: ...

    # 判断该通道当前是否处于就绪可投递状态
    def is_ready(self) -> bool: ...

    # 导出严格脱敏后的通道运行状态只读快照
    def status_snapshot(self) -> Mapping[str, object]: ...

    # 在共享单线程 asyncio 事件循环上启动通道并接入总线与注册表
    async def start(self, bus: EventBus, registry: ChannelRegistry) -> None: ...

    # 将单条出站消息投递至本通道对应的物理端（直连失败应向上抛错以维持先投递后投影语义）
    async def deliver(self, event: OutboundMessage) -> None: ...

    # 幂等停止通道并释放底层网络或协程资源
    async def stop(self) -> None: ...


_NAMESPACE_DELIMITERS: tuple[str, ...] = (":", "-", "/")


# 将通道声明的 chat_prefixes 按命名空间分隔符拆分为精确会话与前缀集合，供 owns() 与 SQL 白名单单源复用
def split_chat_namespace(chat_prefixes: Sequence[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    exact: list[str] = []
    prefixes: list[str] = []
    for raw in chat_prefixes:
        item = str(raw or "")
        if not item:
            continue
        if item.endswith(_NAMESPACE_DELIMITERS):
            if item not in prefixes:
                prefixes.append(item)
        elif item not in exact:
            exact.append(item)
    return tuple(exact), tuple(prefixes)


# 基于单源通道命名空间声明校验 chat_id 归属（精确匹配或带分隔符前缀且含非空后缀，拒绝首尾空白）
def matches_chat_namespace(chat_id: str, chat_prefixes: Sequence[str]) -> bool:
    if not isinstance(chat_id, str) or not chat_id or chat_id != chat_id.strip():
        return False
    exact, prefixes = split_chat_namespace(chat_prefixes)
    if chat_id in exact:
        return True
    return any(chat_id.startswith(prefix) and len(chat_id) > len(prefix) for prefix in prefixes)


# 判断两个非空会话前缀是否存在精确相等或带命名空间分隔符（:/-/斜杠）的包含关系，避免误伤无分隔词根
def _prefixes_overlap(left: str, right: str) -> bool:
    if left == right:
        return True
    if left.endswith(_NAMESPACE_DELIMITERS) and right.startswith(left):
        return True
    if right.endswith(_NAMESPACE_DELIMITERS) and left.startswith(right):
        return True
    return False


# 为两个待校验通道构造静态归属碰撞探测样本（覆盖默认会话 ID、前缀本身及前缀拼接样本）
def _ownership_probe_samples(adapter: ChannelAdapter) -> tuple[str, ...]:
    probes: list[str] = []
    default_cid = str(adapter.capabilities.default_chat_id or "").strip()
    if default_cid:
        probes.append(default_cid)
    for raw_prefix in adapter.chat_prefixes:
        prefix = str(raw_prefix or "")
        if not prefix:
            continue
        if prefix not in probes:
            probes.append(prefix)
        synthetic = f"{prefix}probe"
        if synthetic not in probes:
            probes.append(synthetic)
    return tuple(probes)


# 零硬编码通道注册表与能力路由中心：纯按 owns/能力位分发出站与主动镜像消息并统一托管通道启停
class ChannelRegistry:
    # 初始化注册表：可选共享脱敏器、镜像全失败时的默认兜底回调以及错误日志流
    def __init__(
        self,
        *,
        redactor: SecretRedactor | None = None,
        fallback_sink: FallbackSink | None = None,
        log_stream: TextIO | None = None,
    ) -> None:
        self._redactor = redactor if redactor is not None else SecretRedactor()
        self._fallback_sink = fallback_sink
        self._log_stream = log_stream if log_stream is not None else sys.stderr
        self._adapters: dict[str, ChannelAdapter] = {}
        self._started_ids: list[str] = []

    # 输出经脱敏器净化后的注册表日志，确保镜像失败或状态采集异常不泄漏凭据
    def _log_error(self, message: str) -> None:
        safe = self._redactor.redact_text(message)
        try:
            self._log_stream.write(f"[ChannelRegistry] {safe}\n")
        except Exception:
            pass

    # 注册通道适配器：校验协议契约、拒绝重复 channel_id 并拦截静态前缀或样本归属碰撞
    def register(self, adapter: ChannelAdapter) -> None:
        if not isinstance(adapter, ChannelAdapter):
            raise TypeError(f"通道对象未实现 ChannelAdapter 协议：{type(adapter).__name__}")
        raw_id = adapter.channel_id
        if not isinstance(raw_id, str) or not raw_id.strip() or raw_id != raw_id.strip():
            raise ValueError(f"非法的 channel_id（必须为不含首尾空白的非空字符串）：{raw_id!r}")
        if raw_id in self._adapters:
            raise DuplicateChannelError(f"通道 {raw_id!r} 已注册，禁止重复注册。")

        new_prefixes = {p for p in adapter.chat_prefixes if isinstance(p, str) and p}
        new_probes = _ownership_probe_samples(adapter)
        for existing in self._adapters.values():
            existing_prefixes = {p for p in existing.chat_prefixes if isinstance(p, str) and p}
            overlapping_prefixes = sorted(
                (new_p, old_p)
                for new_p in new_prefixes
                for old_p in existing_prefixes
                if _prefixes_overlap(new_p, old_p)
            )
            if overlapping_prefixes:
                raise AmbiguousChannelOwnershipError(
                    f"通道 {raw_id!r} 与已注册通道 {existing.channel_id!r} 存在重叠会话前缀：{overlapping_prefixes}"
                )
            combined_probes = dict.fromkeys((*new_probes, *_ownership_probe_samples(existing)))
            for probe in combined_probes:
                if existing.owns(probe) and adapter.owns(probe):
                    raise AmbiguousChannelOwnershipError(
                        f"通道 {raw_id!r} 与已注册通道 {existing.channel_id!r} 在会话 {probe!r} 上发生归属冲突。"
                    )

        self._adapters[raw_id] = adapter

    # 按 channel_id 注销通道适配器并返回被移除实例（不存在时返回 None）
    def unregister(self, channel_id: str) -> ChannelAdapter | None:
        if channel_id in self._started_ids:
            self._started_ids.remove(channel_id)
        return self._adapters.pop(channel_id, None)

    # 按 channel_id 查询已注册通道适配器
    def get(self, channel_id: str) -> ChannelAdapter | None:
        return self._adapters.get(channel_id)

    # 按注册顺序返回当前全部通道适配器的不可变快照
    def list_channels(self) -> tuple[ChannelAdapter, ...]:
        return tuple(self._adapters.values())

    # 动态评估全部适配器 owns() 谓词定位唯一归属通道；命中多个时 fail-loud 抛出归属冲突异常
    def owner_for(self, chat_id: str) -> ChannelAdapter | None:
        if not isinstance(chat_id, str) or not chat_id:
            return None
        matches = [adapter for adapter in self._adapters.values() if adapter.owns(chat_id)]
        if len(matches) > 1:
            ids = ", ".join(ch.channel_id for ch in matches)
            raise AmbiguousChannelOwnershipError(
                f"会话 {chat_id!r} 同时命中多个通道适配器（{ids}），拒绝模糊路由。"
            )
        return matches[0] if matches else None

    # 判断指定会话是否已获唯一通道授权（无归属或归属冲突一律故障关闭返回 False）
    def is_authorized_chat(self, chat_id: str) -> bool:
        try:
            return self.owner_for(chat_id) is not None
        except AmbiguousChannelOwnershipError:
            return False

    # 收集除 exclude_channel_id 外所有非本地通道（mirrors_proactive_to_peers=False）声明的前缀列表
    def foreign_chat_prefixes(self, *, exclude_channel_id: str = "") -> tuple[str, ...]:
        prefixes: list[str] = []
        for adapter in self._adapters.values():
            if adapter.channel_id == exclude_channel_id:
                continue
            if adapter.mirrors_proactive_to_peers:
                continue
            for prefix in adapter.chat_prefixes:
                if prefix and prefix not in prefixes:
                    prefixes.append(prefix)
        return tuple(prefixes)

    # 返回所有非本地不透明通道的会话前缀集合，可直接接入中心广播隐私闸门做 chat_id 擦除
    def opaque_chat_prefixes(self) -> tuple[str, ...]:
        return self.foreign_chat_prefixes(exclude_channel_id="")

    # 安全查询单个通道就绪状态，隔离 is_ready() 运行异常并记录脱敏日志
    def _safe_is_ready(self, adapter: ChannelAdapter) -> bool:
        try:
            return bool(adapter.is_ready())
        except Exception as exc:
            self._log_error(f"检查通道 {adapter.channel_id!r} 就绪状态失败：{exc}")
            return False

    # 基于通道能力动态选取首选主动投递会话 ID：优先就绪镜像推送端，其次显式 fallback，再次就绪本地主控端
    def primary_proactive_chat_id(self, *, fallback: str = "") -> str:
        for adapter in self._adapters.values():
            if adapter.receives_proactive_mirror and self._safe_is_ready(adapter):
                default_cid = str(adapter.capabilities.default_chat_id or "").strip()
                if default_cid:
                    return default_cid
        if fallback:
            return fallback
        for adapter in self._adapters.values():
            if adapter.mirrors_proactive_to_peers and self._safe_is_ready(adapter):
                default_cid = str(adapter.capabilities.default_chat_id or "").strip()
                if default_cid:
                    return default_cid
        return ""

    # 聚合全部已注册通道的脱敏状态快照，并隔离单个故障通道的采集异常
    def status_snapshot(self) -> dict[str, Mapping[str, object]]:
        aggregated: dict[str, Mapping[str, object]] = {}
        for channel_id, adapter in self._adapters.items():
            try:
                raw_snap = adapter.status_snapshot()
                sanitized = self._redactor.redact_value(raw_snap)
                if isinstance(sanitized, Mapping):
                    aggregated[channel_id] = sanitized
                else:
                    aggregated[channel_id] = {"state": "error", "last_error": "通道状态快照非映射类型"}
            except Exception as exc:
                safe_err = self._redactor.redact_text(str(exc))
                self._log_error(f"采集通道 {channel_id!r} 状态快照失败：{safe_err}")
                aggregated[channel_id] = {"state": "error", "last_error": safe_err}
        return aggregated

    # 调用可选同步或异步兜底槽回调，并在触发后返回 True
    async def _invoke_fallback(
        self,
        sink: FallbackSink | None,
        chat_id: str,
        text: str,
    ) -> bool:
        if sink is None:
            return False
        result = sink(chat_id, text)
        if inspect.isawaitable(result):
            await result
        return True

    # 基于能力谓词投递出站消息：先投递主归属通道（错误直抛），再按需镜像至就绪远程推送端并在全失败/无端时走兜底槽
    async def deliver_outbound(
        self,
        event: OutboundMessage,
        *,
        on_mirror_fallback: FallbackSink | None = None,
    ) -> DeliveryReport:
        if not isinstance(event, OutboundMessage):
            raise TypeError(f"deliver_outbound 仅接受 OutboundMessage，实际收到 {type(event).__name__}")
        owner = self.owner_for(event.chat_id)
        if owner is None:
            raise UnauthorizedChatError(f"拒绝向未授权会话投递：{event.chat_id!r}")

        await owner.deliver(event)

        mirrored: list[str] = []
        failed_mirrors: list[str] = []
        used_fallback = False

        if event.mirror_proactive and owner.mirrors_proactive_to_peers:
            for peer in list(self._adapters.values()):
                if peer is owner or not peer.receives_proactive_mirror:
                    continue
                try:
                    ready = bool(peer.is_ready())
                except Exception as exc:
                    failed_mirrors.append(peer.channel_id)
                    self._log_error(f"检查镜像通道 {peer.channel_id!r} 就绪状态失败：{exc}")
                    continue
                if not ready:
                    continue
                try:
                    await peer.deliver(event)
                except Exception as exc:
                    failed_mirrors.append(peer.channel_id)
                    self._log_error(
                        f"主动消息镜像至通道 {peer.channel_id!r} 失败：{exc}"
                    )
                else:
                    mirrored.append(peer.channel_id)

            if not mirrored:
                sink = on_mirror_fallback if on_mirror_fallback is not None else self._fallback_sink
                used_fallback = await self._invoke_fallback(sink, event.chat_id, event.text)

        return DeliveryReport(
            owner_channel_id=owner.channel_id,
            mirrored_channel_ids=tuple(mirrored),
            failed_mirror_channel_ids=tuple(failed_mirrors),
            used_fallback=used_fallback,
        )

    # 按注册顺序启动全部未启动通道；若中途某通道启动失败则逆序回滚已启动通道防资源泄漏
    async def start_all(self, bus: EventBus) -> None:
        started_now: list[str] = []
        try:
            for channel_id, adapter in list(self._adapters.items()):
                if channel_id in self._started_ids:
                    continue
                await adapter.start(bus, self)
                self._started_ids.append(channel_id)
                started_now.append(channel_id)
        except BaseException:
            for rollback_id in reversed(started_now):
                if rollback_id in self._started_ids:
                    self._started_ids.remove(rollback_id)
                adapter = self._adapters.get(rollback_id)
                if adapter is None:
                    continue
                try:
                    await adapter.stop()
                except Exception as stop_exc:
                    self._log_error(f"启动回滚停止通道 {rollback_id!r} 失败：{stop_exc}")
            raise

    # 按启动逆序幂等停止全部已启动通道，隔离单个通道停机异常确保其余通道完成资源释放
    async def stop_all(self) -> None:
        to_stop = list(reversed(self._started_ids))
        self._started_ids.clear()
        for channel_id in to_stop:
            adapter = self._adapters.get(channel_id)
            if adapter is None:
                continue
            try:
                await adapter.stop()
            except Exception as exc:
                self._log_error(f"停止通道 {channel_id!r} 失败：{exc}")
