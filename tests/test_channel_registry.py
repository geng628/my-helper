"""ChannelAdapter 协议、零硬编码 ChannelRegistry 能力路由与 Mock FeishuChannel 运行时热插拔证明单测。"""
from __future__ import annotations

import io
from collections.abc import Mapping
from typing import Any

import pytest

from personal_assistant.assistant.channels import (
    AmbiguousChannelOwnershipError,
    ChannelAdapter,
    ChannelCapabilities,
    ChannelRegistry,
    DuplicateChannelError,
    UnauthorizedChatError,
)
from personal_assistant.assistant.events import (
    BaseEvent,
    ChannelState,
    ChannelStatusChanged,
    EventBus,
    GuardDeniedError,
    InboundMessage,
    OutboundMessage,
    SecretRedactor,
    StateChanged,
)


# 测试用本地主控通道桩（仅代表本地多会话端，具备主动镜像发散能力）
class _LocalDeskChannel:
    # 初始化本地主控通道配置与生命周期记录
    def __init__(
        self,
        *,
        channel_id: str = "local_desk",
        ready: bool = True,
        fail_start: bool = False,
        fail_deliver: bool = False,
        fail_stop: bool = False,
        lifecycle_log: list[str] | None = None,
    ) -> None:
        self.channel_id = channel_id
        self.chat_prefixes: tuple[str, ...] = ("local", "local-")
        self.mirrors_proactive_to_peers = True
        self.receives_proactive_mirror = False
        self.capabilities = ChannelCapabilities(
            chat_prefixes=self.chat_prefixes,
            mirrors_proactive_to_peers=True,
            receives_proactive_mirror=False,
            default_chat_id="local",
            supports_attachments=True,
            supports_streaming=True,
        )
        self._ready = ready
        self._fail_start = fail_start
        self._fail_deliver = fail_deliver
        self._fail_stop = fail_stop
        self._lifecycle_log = lifecycle_log if lifecycle_log is not None else []
        self.delivered: list[OutboundMessage] = []
        self.state: ChannelState = "stopped"

    # 判断本地主控通道是否拥有指定会话标识
    def owns(self, chat_id: str) -> bool:
        return chat_id == "local" or (chat_id.startswith("local-") and len(chat_id) > 6)

    # 返回当前本地通道是否就绪
    def is_ready(self) -> bool:
        return self._ready

    # 导出当前本地通道状态快照
    def status_snapshot(self) -> Mapping[str, object]:
        return {"state": self.state, "ready": self._ready, "delivered": len(self.delivered)}

    # 启动本地通道并记录生命周期事件
    async def start(self, bus: EventBus, registry: ChannelRegistry) -> None:
        del bus, registry
        if self._fail_start:
            raise RuntimeError("local start failed")
        self.state = "running"
        self._lifecycle_log.append(f"start:{self.channel_id}")

    # 投递消息至本地通道收件箱
    async def deliver(self, event: OutboundMessage) -> None:
        if self._fail_deliver:
            raise RuntimeError("local deliver failed")
        self.delivered.append(event)

    # 停止本地通道并记录生命周期事件
    async def stop(self) -> None:
        self.state = "stopped"
        self._lifecycle_log.append(f"stop:{self.channel_id}")
        if self._fail_stop:
            raise RuntimeError("local stop failed")


# 运行时热插拔概念验证通道：模拟未来新增的飞书渠道（feishu:*），零改动核心总线与注册表即可端到端收发与镜像
class MockFeishuChannel:
    # 初始化飞书模拟通道的授权会话集、镜像接收开关与故障注入参数
    def __init__(
        self,
        *,
        allowed_chats: tuple[str, ...] = ("feishu:1",),
        channel_id: str = "feishu",
        receives_proactive_mirror: bool = True,
        ready: bool = True,
        fail_deliver: bool = False,
        fail_start: bool = False,
        fail_stop: bool = False,
        lifecycle_log: list[str] | None = None,
    ) -> None:
        self.channel_id = channel_id
        self.chat_prefixes: tuple[str, ...] = (f"{channel_id}:",)
        self.mirrors_proactive_to_peers = False
        self.receives_proactive_mirror = receives_proactive_mirror
        self.capabilities = ChannelCapabilities(
            chat_prefixes=self.chat_prefixes,
            mirrors_proactive_to_peers=False,
            receives_proactive_mirror=receives_proactive_mirror,
            default_chat_id=allowed_chats[0] if allowed_chats else "",
            supports_attachments=True,
            supports_streaming=False,
        )
        self._allowed_chats = frozenset(allowed_chats)
        self._ready = ready
        self._fail_deliver = fail_deliver
        self._fail_start = fail_start
        self._fail_stop = fail_stop
        self._lifecycle_log = lifecycle_log if lifecycle_log is not None else []
        self._bus: EventBus | None = None
        self._registry: ChannelRegistry | None = None
        self.state: ChannelState = "stopped"
        self.delivered: list[OutboundMessage] = []

    # 仅授权白名单中的飞书会话 ID（自动拦截陌生 feishu:999）
    def owns(self, chat_id: str) -> bool:
        return chat_id in self._allowed_chats

    # 返回当前飞书通道是否在线就绪
    def is_ready(self) -> bool:
        return self._ready and self.state == "running"

    # 导出飞书通道状态快照（故意携带原始凭据以验证注册表中心脱敏）
    def status_snapshot(self) -> Mapping[str, object]:
        return {
            "state": self.state,
            "ready": self.is_ready(),
            "allowed_chat_count": len(self._allowed_chats),
            "app_secret": "feishu-raw-secret-must-be-masked",
        }

    # 启动飞书通道并广播通道就绪事件
    async def start(self, bus: EventBus, registry: ChannelRegistry) -> None:
        if self._fail_start:
            raise RuntimeError("feishu connect failed")
        self._bus = bus
        self._registry = registry
        self.state = "running"
        self._lifecycle_log.append(f"start:{self.channel_id}")
        await bus.publish(
            ChannelStatusChanged(
                channel_id=self.channel_id,
                state=self.state,
                summary={"allowed_chat_id": next(iter(self._allowed_chats), "")},
            )
        )

    # 模拟从飞书平台收到用户消息并经 Pipe B 守卫校验后发布至 EventBus
    async def emit_inbound(self, chat_id: str, text: str, *, correlation_id: str = "") -> InboundMessage:
        assert self._bus is not None
        msg = InboundMessage(
            chat_id=chat_id,
            channel_id=self.channel_id,
            text=text,
            correlation_id=correlation_id,
        )
        await self._bus.check_inbound(msg)
        await self._bus.publish(msg)
        return msg

    # 将出站或主动镜像消息投递至飞书侧
    async def deliver(self, event: OutboundMessage) -> None:
        if self._fail_deliver:
            raise RuntimeError("feishu api timeout with Bearer feishu_secret_tok_99")
        self.delivered.append(event)

    # 停止飞书通道并释放状态
    async def stop(self) -> None:
        self.state = "stopped"
        self._lifecycle_log.append(f"stop:{self.channel_id}")
        if self._fail_stop:
            raise RuntimeError("feishu stop error")


# 核心架构证明：零改动 EventBus 与 ChannelRegistry，运行时插拔 MockFeishuChannel 完成入站/出站/主动镜像/隐私脱敏闭环
async def test_mock_feishu_runtime_plugin_zero_core_edit_proof() -> None:
    bus = EventBus()
    registry = ChannelRegistry(redactor=bus.redactor)
    local_ch = _LocalDeskChannel()
    feishu = MockFeishuChannel(allowed_chats=("feishu:1",), receives_proactive_mirror=True)

    assert isinstance(local_ch, ChannelAdapter)
    assert isinstance(feishu, ChannelAdapter)

    registry.register(local_ch)
    registry.register(feishu)

    # Pipe B 入站守卫纯粹通过 registry.is_authorized_chat 鉴权，零通道名硬编码
    bus.add_inbound_guard("channel_auth", lambda ev: registry.is_authorized_chat(ev.chat_id))

    inbound_seen: list[InboundMessage] = []
    status_seen: list[ChannelStatusChanged] = []

    # 收集经过鉴权的入站消息
    def on_inbound(ev: BaseEvent) -> None:
        if isinstance(ev, InboundMessage):
            inbound_seen.append(ev)

    # 收集通道状态变更事件
    def on_status(ev: BaseEvent) -> None:
        if isinstance(ev, ChannelStatusChanged):
            status_seen.append(ev)

    bus.subscribe(InboundMessage, on_inbound)
    bus.subscribe(ChannelStatusChanged, on_status)

    await registry.start_all(bus)
    assert len(status_seen) == 1
    assert status_seen[0].channel_id == "feishu"

    # 1) 入站发射：授权 feishu:1 放行，未授权 feishu:999 被 Pipe B 故障关闭拦截
    await feishu.emit_inbound("feishu:1", "提醒我下午三点开会", correlation_id="corr-f1")
    assert len(inbound_seen) == 1
    assert inbound_seen[0].chat_id == "feishu:1"
    with pytest.raises(GuardDeniedError):
        await feishu.emit_inbound("feishu:999", "未授权入侵消息")
    assert len(inbound_seen) == 1

    # 2) 直连出站路由：feishu:1 仅送达 FeishuChannel，不触碰本地主控通道
    direct_report = await registry.deliver_outbound(
        OutboundMessage(chat_id="feishu:1", text="已为你设置提醒", source="chat", origin_channel_id="feishu")
    )
    assert direct_report.owner_channel_id == "feishu"
    assert direct_report.mirrored_channel_ids == ()
    assert len(feishu.delivered) == 1
    assert len(local_ch.delivered) == 0

    # 3) 主动镜像投递：本地会话触发 mirror_proactive=True 时自动镜像给就绪的 FeishuChannel
    mirror_report = await registry.deliver_outbound(
        OutboundMessage(
            chat_id="local-remind",
            text="下午三点开会提醒",
            source="proactive",
            origin_channel_id="local_desk",
            mirror_proactive=True,
        )
    )
    assert mirror_report.owner_channel_id == "local_desk"
    assert mirror_report.mirrored_channel_ids == ("feishu",)
    assert mirror_report.used_fallback is False
    assert len(local_ch.delivered) == 1
    assert len(feishu.delivered) == 2

    # 4) 零硬编码前缀发现与中心广播脱敏联动：本地会话列表自动排除 feishu: 且广播自动擦除 feishu:1
    assert registry.foreign_chat_prefixes(exclude_channel_id="local_desk") == ("feishu:",)
    assert registry.primary_proactive_chat_id() == "feishu:1"
    broadcast = bus.sanitize_for_broadcast(
        StateChanged(scope="messages", chat_id="feishu:1", detail="proactive saved"),
        opaque_chat_prefixes=registry.opaque_chat_prefixes(),
    )
    assert broadcast["chat_id"] == "feishu:***"

    await registry.stop_all()
    await bus.aclose()


# 验证镜像失败回落兜底槽（支持同步与异步兜底）、脱敏错误日志，以及主通道直投失败绝不吞错（先投递后投影）
async def test_deliver_outbound_mirror_fallback_and_direct_error_propagation() -> None:
    log_buf = io.StringIO()
    default_fallbacks: list[tuple[str, str]] = []
    override_fallbacks: list[tuple[str, str]] = []

    # 同步默认兜底槽（例如写入 inbox.md）
    def default_sink(chat_id: str, text: str) -> None:
        default_fallbacks.append((chat_id, text))

    # 异步覆盖兜底槽
    async def async_override_sink(chat_id: str, text: str) -> None:
        override_fallbacks.append((chat_id, text))

    bus = EventBus()
    registry = ChannelRegistry(redactor=bus.redactor, fallback_sink=default_sink, log_stream=log_buf)
    local_ch = _LocalDeskChannel()
    broken_feishu = MockFeishuChannel(allowed_chats=("feishu:1",), fail_deliver=True)
    registry.register(local_ch)
    registry.register(broken_feishu)
    await registry.start_all(bus)

    # 全部就绪镜像端失败时应记脱敏日志并触发兜底槽
    report = await registry.deliver_outbound(
        OutboundMessage(chat_id="local", text="每日值班简报", source="proactive", mirror_proactive=True)
    )
    assert report.owner_channel_id == "local_desk"
    assert report.mirrored_channel_ids == ()
    assert report.failed_mirror_channel_ids == ("feishu",)
    assert report.used_fallback is True
    assert default_fallbacks == [("local", "每日值班简报")]
    assert "feishu_secret_tok_99" not in log_buf.getvalue()
    assert "Bearer ***" in log_buf.getvalue()

    # 无任何就绪镜像端时同样触发异步覆盖兜底槽
    registry.unregister("feishu")
    report2 = await registry.deliver_outbound(
        OutboundMessage(chat_id="local-2", text="本地独立提醒", source="proactive", mirror_proactive=True),
        on_mirror_fallback=async_override_sink,
    )
    assert report2.used_fallback is True
    assert override_fallbacks == [("local-2", "本地独立提醒")]

    # 直接投递至失败的主归属通道时异常必须原样上抛（严守 deliver-before-project）
    failing_remote = MockFeishuChannel(allowed_chats=("feishu:2",), fail_deliver=True)
    registry.register(failing_remote)
    with pytest.raises(RuntimeError, match="feishu api timeout"):
        await registry.deliver_outbound(OutboundMessage(chat_id="feishu:2", text="direct", source="proactive"))

    # 未授权会话 ID 必须抛出 UnauthorizedChatError
    with pytest.raises(UnauthorizedChatError):
        await registry.deliver_outbound(OutboundMessage(chat_id="unknown:404", text="nope", source="chat"))

    await registry.stop_all()
    await bus.aclose()


# 验证重复 channel_id、静态前缀重叠、嵌套前缀冲突及动态谓词运行期归属碰撞均被严格拒绝
async def test_channel_registry_rejects_duplicate_and_ambiguous_ownership() -> None:
    registry = ChannelRegistry()
    ch1 = MockFeishuChannel(channel_id="feishu", allowed_chats=("feishu:1",))
    registry.register(ch1)

    # 1) 重复 channel_id 抛出 DuplicateChannelError
    with pytest.raises(DuplicateChannelError):
        registry.register(MockFeishuChannel(channel_id="feishu", allowed_chats=("feishu:2",)))

    # 2) 非法空/带空白 channel_id 或非协议对象抛出 ValueError / TypeError
    with pytest.raises(ValueError):
        registry.register(MockFeishuChannel(channel_id="  ", allowed_chats=("x:1",)))
    bad_adapter: Any = object()
    with pytest.raises(TypeError):
        registry.register(bad_adapter)

    # 3) 不同 channel_id 声明相同 chat_prefixes 时在注册期拦截
    dup_prefix = MockFeishuChannel(channel_id="feishu_v2", allowed_chats=("feishu:2",))
    dup_prefix.chat_prefixes = ("feishu:",)
    with pytest.raises(AmbiguousChannelOwnershipError):
        registry.register(dup_prefix)

    # 4) 即使前缀不同，只要默认会话或样本探测同时被两个适配器 owns() 命中也在注册期拦截
    overlap_probe = MockFeishuChannel(channel_id="feishu_alt", allowed_chats=("feishu:1",))
    overlap_probe.chat_prefixes = ("alt:",)
    with pytest.raises(AmbiguousChannelOwnershipError):
        registry.register(overlap_probe)

    # 5) 动态无前缀适配器在运行期同时匹配同一 chat_id 时，owner_for/deliver_outbound 抛冲突，is_authorized_chat 故障关闭返回 False
    class _DynamicWildcardChannel(_LocalDeskChannel):
        # 构造无静态前缀但按动态集合归属的通道桩
        def __init__(self, cid: str, target: str) -> None:
            super().__init__(channel_id=cid)
            self.chat_prefixes = ()
            self.capabilities = ChannelCapabilities()
            self._target = target

        # 仅匹配目标会话标识
        def owns(self, chat_id: str) -> bool:
            return chat_id == self._target

    registry.register(_DynamicWildcardChannel("dyn_a", "shared:1"))
    registry.register(_DynamicWildcardChannel("dyn_b", "shared:1"))
    with pytest.raises(AmbiguousChannelOwnershipError):
        registry.owner_for("shared:1")
    with pytest.raises(AmbiguousChannelOwnershipError):
        await registry.deliver_outbound(OutboundMessage(chat_id="shared:1", text="conflict"))
    assert registry.is_authorized_chat("shared:1") is False
    assert registry.owner_for("") is None


# 验证 status_snapshot 聚合脱敏与单通道故障隔离，以及 start_all 失败回滚、stop_all 逆序幂等与 primary_proactive_chat_id 回退链
async def test_channel_registry_lifecycle_rollback_and_redacted_snapshots() -> None:
    lifecycle: list[str] = []
    log_buf = io.StringIO()
    redactor = SecretRedactor()
    bus = EventBus(redactor=redactor)
    registry = ChannelRegistry(redactor=redactor, log_stream=log_buf)

    # 构造状态快照抛异常的故障通道以验证聚合隔离
    class _BrokenSnapshotChannel(_LocalDeskChannel):
        # 归属独立前缀避免与本地主控通道冲突
        def owns(self, chat_id: str) -> bool:
            return chat_id.startswith("badsnap:")

        # 故意抛出携带敏感凭据的异常
        def status_snapshot(self) -> Mapping[str, object]:
            raise RuntimeError("snapshot error with sk-" + "snap_secret_12345")

    ch_a = _LocalDeskChannel(channel_id="desk_a", lifecycle_log=lifecycle, fail_stop=True)
    ch_b = MockFeishuChannel(channel_id="feishu", allowed_chats=("feishu:1",), lifecycle_log=lifecycle)
    ch_bad_start = MockFeishuChannel(
        channel_id="broken_ch",
        allowed_chats=("broken:1",),
        fail_start=True,
        lifecycle_log=lifecycle,
    )

    registry.register(ch_a)
    registry.register(ch_b)
    registry.register(ch_bad_start)

    # 第 3 个通道启动失败时，已启动的 ch_b 与 ch_a 必须按逆序回滚停止
    with pytest.raises(RuntimeError, match="feishu connect failed"):
        await registry.start_all(bus)
    assert lifecycle == ["start:desk_a", "start:feishu", "stop:feishu", "stop:desk_a"]
    assert ch_a.state == "stopped"
    assert ch_b.state == "stopped"

    # 移除故障通道后重新启动并验证状态聚合脱敏与逆序幂等停机
    assert registry.unregister("broken_ch") is ch_bad_start
    assert registry.unregister("nonexistent") is None
    assert registry.get("feishu") is ch_b
    assert len(registry.list_channels()) == 2

    lifecycle.clear()
    await registry.start_all(bus)
    assert lifecycle == ["start:desk_a", "start:feishu"]

    snaps = registry.status_snapshot()
    assert snaps["feishu"]["app_secret"] == "***"
    assert snaps["desk_a"]["state"] == "running"

    # 注册一个 status_snapshot 崩溃的通道，不应拖垮全局快照且错误需脱敏
    bad_snap = _BrokenSnapshotChannel(channel_id="bad_snap")
    bad_snap.chat_prefixes = ("badsnap:",)
    bad_snap.capabilities = ChannelCapabilities(chat_prefixes=("badsnap:",))
    registry.register(bad_snap)
    snaps2 = registry.status_snapshot()
    assert snaps2["bad_snap"]["state"] == "error"
    assert "snap_secret_12345" not in str(snaps2["bad_snap"]["last_error"])
    assert "sk-***" in str(snaps2["bad_snap"]["last_error"])
    registry.unregister("bad_snap")

    # 验证 primary_proactive_chat_id 回退链：就绪镜像端 -> 显式 fallback -> 就绪本地默认端 -> ""
    assert registry.primary_proactive_chat_id(fallback="explicit") == "feishu:1"
    registry.unregister("feishu")
    assert registry.primary_proactive_chat_id(fallback="explicit") == "explicit"
    assert registry.primary_proactive_chat_id() == "local"
    registry.unregister("desk_a")
    assert registry.primary_proactive_chat_id() == ""

    # 验证 stop_all 逆序停止且隔离单通道停机异常并幂等
    lifecycle.clear()
    registry.register(ch_a)
    registry.register(ch_b)
    await registry.start_all(bus)
    await registry.stop_all()
    assert lifecycle == ["start:desk_a", "start:feishu", "stop:feishu", "stop:desk_a"]
    await registry.stop_all()
    assert lifecycle == ["start:desk_a", "start:feishu", "stop:feishu", "stop:desk_a"]

    bad_event: Any = "not-outbound"
    with pytest.raises(TypeError):
        await registry.deliver_outbound(bad_event)
    await bus.aclose()


# 回归测试（Should-Fix #5 & #6）：验证分隔前缀嵌套 subsumption 在注册期即拦截，且镜像通道 is_ready() 抛错被脱敏隔离
async def test_channel_registry_nested_prefix_and_is_ready_isolation_regression() -> None:
    log_buf = io.StringIO()
    redactor = SecretRedactor()
    bus = EventBus(redactor=redactor)
    registry = ChannelRegistry(redactor=redactor, log_stream=log_buf)

    # 1) 注册期必须拦截 "feishu:" 与 "feishu:group:" 的分隔前缀包含冲突，同时不误伤 "local" 与 "local_other:"
    parent_ch = MockFeishuChannel(channel_id="feishu", allowed_chats=("feishu:1", "feishu:group:99"))
    child_ch = MockFeishuChannel(channel_id="feishu_grp", allowed_chats=("feishu:group:99",))
    child_ch.chat_prefixes = ("feishu:group:",)
    child_ch.capabilities = ChannelCapabilities(chat_prefixes=("feishu:group:",), default_chat_id="")
    registry.register(parent_ch)
    with pytest.raises(AmbiguousChannelOwnershipError):
        registry.register(child_ch)

    local_ch = _LocalDeskChannel(channel_id="local_desk")
    other_ch = MockFeishuChannel(channel_id="local_other", allowed_chats=("local_other:1",))
    other_ch.chat_prefixes = ("local_other:",)
    other_ch.capabilities = ChannelCapabilities(
        chat_prefixes=("local_other:",),
        receives_proactive_mirror=True,
        default_chat_id="local_other:1",
    )
    registry.register(local_ch)
    registry.register(other_ch)

    # 2) 镜像通道 is_ready() 抛带密钥异常时，不得拖垮 primary_proactive_chat_id 或已主投成功的 deliver_outbound
    secret_key = "sk-" + "is_ready_leak_secret_5544"

    # 构造 is_ready() 崩溃的故障镜像通道
    class _CrashReadyChannel(MockFeishuChannel):
        # 故意在 is_ready() 中抛出携带敏感密钥的异常
        def is_ready(self) -> bool:
            raise RuntimeError(f"ready probe exploded: {secret_key}")

    crash_peer = _CrashReadyChannel(channel_id="crash_peer", allowed_chats=("crash:1",))
    registry.register(crash_peer)
    await registry.start_all(bus)

    # primary_proactive_chat_id 应跳过故障通道并命中健康通道
    assert registry.primary_proactive_chat_id() == "feishu:1"

    # deliver_outbound 应继续向健康镜像通道投递，不抛错且日志脱敏
    fallback_calls: list[tuple[str, str]] = []
    report = await registry.deliver_outbound(
        OutboundMessage(chat_id="local", text="proactive ping", source="proactive", mirror_proactive=True),
        on_mirror_fallback=lambda cid, txt: fallback_calls.append((cid, txt)),
    )
    assert report.owner_channel_id == "local_desk"
    assert "feishu" in report.mirrored_channel_ids
    assert "crash_peer" in report.failed_mirror_channel_ids
    assert report.used_fallback is False
    assert fallback_calls == []
    assert secret_key not in log_buf.getvalue()
    assert "sk-***" in log_buf.getvalue()

    # 若移除健康镜像只剩崩溃镜像，则应记录失败并触发 fallback_sink
    registry.unregister("feishu")
    registry.unregister("local_other")
    report2 = await registry.deliver_outbound(
        OutboundMessage(chat_id="local", text="fallback ping", source="proactive", mirror_proactive=True),
        on_mirror_fallback=lambda cid, txt: fallback_calls.append((cid, txt)),
    )
    assert report2.failed_mirror_channel_ids == ("crash_peer",)
    assert report2.used_fallback is True
    assert fallback_calls == [("local", "fallback ping")]

    await registry.stop_all()
    await bus.aclose()
