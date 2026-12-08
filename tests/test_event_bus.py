"""单线程 asyncio EventBus、类型化事件目录、Pipe B 入站守卫与中心广播隐私闸门的异步单测。"""
from __future__ import annotations

import asyncio
import io
import json
from collections.abc import Mapping
from dataclasses import FrozenInstanceError, dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest

from personal_assistant.assistant.attachments import AttachmentMeta, OutboundFile
from personal_assistant.assistant.events import (
    BackgroundTaskCompleted,
    BaseEvent,
    ChannelStatusChanged,
    ConfigReloadRequested,
    DEFAULT_MAX_STREAM_SUBSCRIBERS,
    EventBus,
    EventBusClosedError,
    GuardDeniedError,
    InboundMessage,
    OutboundMessage,
    ScheduleFired,
    SecretRedactor,
    StateChanged,
    StreamDelta,
    SubscriberLimitError,
    SystemShutdown,
    ThinkingDelta,
    ToolStart,
    ToolStep,
    ToolUpdate,
    TurnAbortRequested,
    TurnError,
    TurnFinished,
    TurnStarted,
    WatchSignal,
    sanitize_event_for_broadcast,
)


# 校验全部 18 种强类型事件均可构造、带唯一 event_id/北京时间 timestamp 且不可变
def test_all_typed_events_are_frozen_and_populated() -> None:
    att = AttachmentMeta(
        rel_path="uploads/a.png",
        filename="a.png",
        kind="image",
        media_type="image/png",
        size_bytes=12,
        sha256="0" * 64,
    )
    out_file = OutboundFile(
        rel_path="notes.txt",
        filename="notes.txt",
        kind="file",
        media_type="text/plain",
        size_bytes=5,
        caption="note",
    )
    events: list[BaseEvent] = [
        InboundMessage(chat_id="c1", channel_id="ch1", text="hi", attachments=(att,), correlation_id="r1"),
        TurnAbortRequested(chat_id="c1", reason="cancel", clear_pending=False, target_correlation_id="r1"),
        ScheduleFired(
            job_id="j1",
            chat_id="c1",
            kind="notify",
            due_key="2026-12-07T10:00",
            payload="ping",
            due_at="2026-12-07T10:00:00+08:00",
            fired_at="2026-12-07T10:00:01+08:00",
        ),
        WatchSignal(event_ids=("evt-000001",), source="rss", action="wake", summary="alert"),
        BackgroundTaskCompleted(
            execution_id=7,
            chat_id="c1",
            command="echo ok",
            status="completed",
            exit_code=0,
            duration_ms=12.5,
            output_tail="ok",
        ),
        ConfigReloadRequested(scope="channels", target="ch1", reason="update"),
        SystemShutdown(reason="bye"),
        TurnStarted(chat_id="c1", channel_id="ch1", correlation_id="r1"),
        StreamDelta(chat_id="c1", text="hel", correlation_id="r1"),
        ThinkingDelta(chat_id="c1", text="hmm", correlation_id="r1"),
        ToolStart(chat_id="c1", call_id="t1", tool="echo", label="回显", arguments="{}"),
        ToolUpdate(chat_id="c1", call_id="t1", tool="echo", chunk="line1\n", label="回显", stream="stdout"),
        ToolStep(
            chat_id="c1",
            call_id="t1",
            tool="echo",
            label="回显",
            arguments="{}",
            observation="ok",
            duration_ms=3.0,
            is_error=False,
            details={"exit_code": 0},
        ),
        OutboundMessage(chat_id="c1", text="hello", source="chat", files=(out_file,), origin_channel_id="ch1"),
        TurnFinished(
            chat_id="c1",
            reply="hello",
            thinking="hmm",
            message_id=42,
            tool_calls=({"tool": "echo"},),
            files=(out_file,),
            cache={"cached_tokens": 100},
            consolidation_scheduled=True,
            compaction_scheduled=False,
            telemetry={"total_tokens": 150},
        ),
        TurnError(chat_id="c1", error="boom", aborted=False, error_kind="runtime"),
        StateChanged(scope="messages", chat_id="c1", detail="saved"),
        ChannelStatusChanged(channel_id="ch1", state="running", summary={"ok": True}, last_error=""),
    ]
    assert len(events) == 18
    ids = {ev.event_id for ev in events}
    assert len(ids) == 18
    for ev in events:
        assert "+08:00" in ev.timestamp
    with pytest.raises(FrozenInstanceError):
        setattr(events[0], "text", "mutated")


# 验证事件总线向多路同步/异步回调与按类型/会话/关联号过滤的事件流精确扇出，并支持句柄与原函数两种幂等退订
async def test_event_bus_fanout_filtering_and_unsubscribe() -> None:
    bus = EventBus()
    sync_seen: list[BaseEvent] = []
    async_seen: list[BaseEvent] = []

    # 同步回调收集 StreamDelta
    def on_delta_sync(ev: BaseEvent) -> None:
        sync_seen.append(ev)

    # 异步回调收集 StreamDelta 与 TurnFinished
    async def on_mixed_async(ev: BaseEvent) -> None:
        await asyncio.sleep(0)
        async_seen.append(ev)

    unsub_sync = bus.subscribe(StreamDelta, on_delta_sync)
    bus.subscribe((StreamDelta, TurnFinished), on_mixed_async)

    async with (
        bus.open_stream(StreamDelta, chat_id="s1", correlation_id="c1") as s_c1,
        bus.open_stream(StreamDelta, chat_id="s2") as s_s2,
    ):
        assert bus.external_subscriber_count == 2
        assert bus.subscriber_count == 4

        await bus.publish(StreamDelta(chat_id="s1", text="a", correlation_id="c1"))
        await bus.publish(StreamDelta(chat_id="s1", text="b", correlation_id="c2"))
        await bus.publish(StreamDelta(chat_id="s2", text="c", correlation_id="c1"))
        await bus.publish(TurnFinished(chat_id="s1", reply="done", correlation_id="c1"))

        ev_c1 = s_c1.get_nowait()
        assert isinstance(ev_c1, StreamDelta) and ev_c1.text == "a"
        assert s_c1.empty()

        ev_s2 = s_s2.get_nowait()
        assert isinstance(ev_s2, StreamDelta) and ev_s2.text == "c"
        assert s_s2.empty()

    assert bus.external_subscriber_count == 0
    assert len(sync_seen) == 3
    assert len(async_seen) == 4

    # 凭句柄退订与凭原函数退订均应幂等生效
    assert bus.unsubscribe(unsub_sync) is True
    assert bus.unsubscribe(unsub_sync) is False
    assert bus.unsubscribe(on_mixed_async) is True
    assert bus.unsubscribe(on_mixed_async) is False

    await bus.publish(StreamDelta(chat_id="s1", text="after"))
    assert len(sync_seen) == 3
    assert len(async_seen) == 4
    await bus.aclose()


# 验证有界流队列背压策略：drop_oldest=True 丢最旧保最新且绝不阻塞生产者，drop_oldest=False 丢最新同样不阻塞
async def test_event_bus_bounded_queue_drop_oldest_and_drop_newest() -> None:
    bus = EventBus()
    async with (
        bus.open_stream(StreamDelta, maxsize=3, drop_oldest=True) as stream_oldest,
        bus.open_stream(StreamDelta, maxsize=3, drop_oldest=False) as stream_newest,
    ):
        for idx in range(10):
            await bus.publish(StreamDelta(chat_id="s1", text=f"m{idx}"))

        assert stream_oldest.maxsize == 3
        assert stream_oldest.qsize() == 3
        assert stream_oldest.dropped_count == 7
        kept_oldest = [stream_oldest.get_nowait() for _ in range(3)]
        assert [ev.text for ev in kept_oldest if isinstance(ev, StreamDelta)] == ["m7", "m8", "m9"]

        assert stream_newest.qsize() == 3
        assert stream_newest.dropped_count == 7
        kept_newest = [stream_newest.get_nowait() for _ in range(3)]
        assert [ev.text for ev in kept_newest if isinstance(ev, StreamDelta)] == ["m0", "m1", "m2"]
    await bus.aclose()


# 验证默认 32 外部订阅上限硬拦截第 33 个连接，释放一个后可立即重连，且内部流豁免外部配额
async def test_event_bus_max_32_external_subscriber_cap() -> None:
    bus = EventBus()
    assert DEFAULT_MAX_STREAM_SUBSCRIBERS == 32
    contexts = [bus.open_stream(StateChanged) for _ in range(32)]
    streams = [await ctx.__aenter__() for ctx in contexts]
    try:
        assert bus.external_subscriber_count == 32
        with pytest.raises(SubscriberLimitError):
            async with bus.open_stream(StateChanged):
                pass

        # 内部流（external=False）不受外部 SSE 32 槽位耗尽影响
        async with bus.open_stream(StateChanged, external=False) as internal_stream:
            await bus.publish(StateChanged(scope="jobs", detail="tick"))
            got = internal_stream.get_nowait()
            assert isinstance(got, StateChanged) and got.scope == "jobs"

        # 释放第 1 个外部流后，新的外部订阅可立即成功接入
        await contexts[0].__aexit__(None, None, None)
        contexts.pop(0)
        streams.pop(0)
        assert bus.external_subscriber_count == 31
        async with bus.open_stream(StateChanged):
            assert bus.external_subscriber_count == 32
    finally:
        for ctx in contexts:
            await ctx.__aexit__(None, None, None)
    assert bus.external_subscriber_count == 0
    await bus.aclose()


# 验证 Pipe A 故障开放隔离：炸裂回调、超时慢回调均记脱敏日志且不阻断后续订阅者；CancelledError 绝不被吞掉
async def test_event_bus_fail_open_observer_isolation_and_cancellation_propagation() -> None:
    log_buf = io.StringIO()
    secret_val = "sk-" + "observer_crash_secret_9988"
    bus = EventBus(handler_timeout=0.05, log_stream=log_buf)
    healthy_seen: list[str] = []

    # 故意抛出包含敏感密钥异常的同步观测者
    def exploding_sync(_ev: BaseEvent) -> None:
        raise RuntimeError(f"boom with {secret_val}")

    # 故意超时卡死的异步观测者
    async def slow_observer(_ev: BaseEvent) -> None:
        await asyncio.sleep(5.0)

    # 正常接收事件的健康观测者
    async def healthy_observer(ev: BaseEvent) -> None:
        if isinstance(ev, StateChanged):
            healthy_seen.append(ev.detail)

    bus.subscribe(StateChanged, exploding_sync)
    bus.subscribe(StateChanged, slow_observer)
    bus.subscribe(StateChanged, healthy_observer)

    await bus.publish(StateChanged(scope="memory", detail="refreshed"))
    assert healthy_seen == ["refreshed"]
    logged = log_buf.getvalue()
    assert "boom with sk-***" in logged
    assert secret_val not in logged

    # 验证异步观测者内抛出的 CancelledError 绝不会被 Pipe A 静默吞掉
    cancel_bus = EventBus()

    # 触发主动任务取消的观测者
    async def cancelling_observer(_ev: BaseEvent) -> None:
        raise asyncio.CancelledError("outer cancel")

    cancel_bus.subscribe(StateChanged, cancelling_observer)
    with pytest.raises(asyncio.CancelledError):
        await cancel_bus.publish(StateChanged(scope="jobs"))
    await bus.aclose()
    await cancel_bus.aclose()


# 验证 EventBus.aclose() 幂等且立即唤醒所有阻塞等待中的流消费者（含满队列流）
async def test_event_bus_aclose_wakes_all_waiters_immediately_and_is_idempotent() -> None:
    bus = EventBus()
    woke: list[str] = []

    # 阻塞在 async for 迭代的流消费者协程
    async def iter_consumer(tag: str) -> None:
        async with bus.open_stream(StateChanged, maxsize=2) as stream:
            async for ev in stream:
                if isinstance(ev, StateChanged):
                    woke.append(f"{tag}:{ev.detail}")
            woke.append(f"{tag}:closed")

    # 阻塞在 stream.get() 的满队列消费者协程
    async def full_queue_consumer() -> None:
        async with bus.open_stream(StateChanged, maxsize=1) as stream:
            await bus.publish(StateChanged(scope="tasks", detail="before-close"))
            await bus.aclose()
            first = await stream.get()
            second = await stream.get()
            assert first is None
            assert second is None
            assert stream.closed is True
            woke.append("full:closed")

    t1 = asyncio.create_task(iter_consumer("w1"))
    t2 = asyncio.create_task(iter_consumer("w2"))
    await asyncio.sleep(0)
    await asyncio.wait_for(full_queue_consumer(), timeout=1.0)
    await asyncio.wait_for(asyncio.gather(t1, t2), timeout=1.0)
    assert "w1:closed" in woke
    assert "w2:closed" in woke
    assert "full:closed" in woke

    # 再次调用 aclose() 应幂等，关闭后 publish 静默返回，open_stream 明确报错
    await bus.aclose()
    assert bus.closed is True
    await bus.publish(StateChanged(scope="tasks", detail="ignored"))
    with pytest.raises(EventBusClosedError):
        async with bus.open_stream(StateChanged):
            pass


# 验证 Pipe B 入站守卫严格故障关闭：允许仅限显式 True，False/非布尔/异常一律拒绝并脱敏，CancelledError 照常上抛
async def test_event_bus_pipe_b_fail_closed_inbound_guards() -> None:
    bus = EventBus()
    msg = InboundMessage(chat_id="ext:1", channel_id="ext", text="hi")

    # 显式放行的同步守卫
    def allow_guard(_ev: InboundMessage) -> bool:
        return True

    # 显式拒绝的异步守卫
    async def deny_guard(_ev: InboundMessage) -> bool:
        await asyncio.sleep(0)
        return False

    # 异常崩坏且错误消息携带凭据的守卫
    def crash_guard(_ev: InboundMessage) -> bool:
        raise RuntimeError("auth backend failed: Bearer super_secret_token_99")

    # 触发主动取消的守卫
    async def cancel_guard(_ev: InboundMessage) -> bool:
        raise asyncio.CancelledError("shutdown")

    rm_allow = bus.add_inbound_guard("allow", allow_guard)
    await bus.check_inbound(msg)

    with pytest.raises(ValueError):
        bus.add_inbound_guard("allow", allow_guard)
    with pytest.raises(ValueError):
        bus.add_inbound_guard("   ", allow_guard)

    rm_deny = bus.add_inbound_guard("deny", deny_guard)
    with pytest.raises(GuardDeniedError) as deny_info:
        await bus.check_inbound(msg)
    assert deny_info.value.guard_name == "deny"
    rm_deny()

    rm_crash = bus.add_inbound_guard("crash", crash_guard)
    with pytest.raises(GuardDeniedError) as crash_info:
        await bus.check_inbound(msg)
    assert crash_info.value.guard_name == "crash"
    assert "super_secret_token_99" not in str(crash_info.value)
    assert "Bearer ***" in str(crash_info.value)
    rm_crash()

    rm_cancel = bus.add_inbound_guard("cancel", cancel_guard)
    with pytest.raises(asyncio.CancelledError):
        await bus.check_inbound(msg)
    rm_cancel()
    rm_allow()
    await bus.aclose()


# 验证中心脱敏器与广播隐私闸门：掩码 sk-/AIza/Bearer/bot123:AA.../代理账密/动态凭据，剥离正文与密钥，并按元数据擦除嵌套 chat_id
async def test_secret_redactor_and_broadcast_privacy_gate() -> None:
    openai_like = "sk-" + "live_secret_token_12345"
    google_like = "AI" + "za" + "FakeKeySample1234567890"
    bot_like = "bot123:" + "AA" + "SecretBotToken_9988"
    colon_like = "98765432:" + "AA" + "ColonTokenSecret_7766"
    proxy_url = "http://alice:p%40ssword99@proxy.internal:8080"
    dynamic_secret = "custom-runtime-secret-42"

    redactor = SecretRedactor()

    # 故意抛错的动态供应器，验证脱敏流程可隔离单个失效供应器
    def broken_supplier() -> list[str]:
        raise RuntimeError("broken supplier")

    # 返回实时动态凭据与代理 URL 的供应器
    def live_supplier() -> list[str]:
        return [dynamic_secret, proxy_url]

    redactor.register_supplier(broken_supplier)
    unreg_live = redactor.register_supplier(live_supplier)

    bus = EventBus(redactor=redactor)
    received: list[BaseEvent] = []

    # 收集总线发布后的已脱敏事件
    def collect(ev: BaseEvent) -> None:
        received.append(ev)

    bus.subscribe(ChannelStatusChanged, collect)

    raw_event = ChannelStatusChanged(
        channel_id="ext_im",
        state="error",
        summary={
            "has_token": True,
            "token_configured": True,
            "cached_tokens": 256,
            "chat_id": "ext_im:888999",
            "bot_token": bot_like,
            "api_key": openai_like,
            "body": "raw sensitive body must vanish",
            "nested": {
                "allowed_chat_id": "ext_im:777666",
                "local_chat_id": "local-room-1",
                "chat_ids": ["ext_im:111", "local-room-2"],
                "authorization": f"Bearer {dynamic_secret}",
                "detail": (
                    f"failed {openai_like} {google_like} {bot_like} {colon_like} "
                    f"https://api.example.com/{bot_like}/getMe {proxy_url} "
                    f"pw=p@ssword99 secret={dynamic_secret} ?token=query_secret_1"
                ),
                "raw_body": "nested raw body",
            },
        },
        last_error=f"Bearer {openai_like} via {proxy_url} calling {bot_like}",
    )

    await bus.publish(raw_event)
    assert len(received) == 1
    bus_ev = received[0]
    assert isinstance(bus_ev, ChannelStatusChanged)
    assert bus_ev.summary["bot_token"] == "***"
    assert bus_ev.summary["api_key"] == "***"
    assert bus_ev.summary["has_token"] is True
    assert openai_like not in bus_ev.last_error
    assert bot_like not in bus_ev.last_error
    assert "p%40ssword99" not in bus_ev.last_error

    # 调用广播隐私闸门（按通道元数据传入不透明前缀，零硬编码通道名）
    broadcast = bus.sanitize_for_broadcast(
        raw_event,
        opaque_chat_prefixes=("ext_im:",),
        is_opaque_chat_id=lambda cid: cid.startswith("opaque/"),
    )
    serialized = json.dumps(broadcast, ensure_ascii=False)
    for forbidden in (
        openai_like,
        google_like,
        bot_like,
        colon_like,
        "p%40ssword99",
        "p@ssword99",
        dynamic_secret,
        "query_secret_1",
        "888999",
        "777666",
        "ext_im:111",
        "raw sensitive body",
        "nested raw body",
    ):
        assert forbidden not in serialized

    summary = broadcast["summary"]
    assert isinstance(summary, dict)
    assert summary["has_token"] is True
    assert summary["token_configured"] is True
    assert summary["cached_tokens"] == 256
    assert summary["chat_id"] == "ext_im:***"
    assert "bot_token" not in summary
    assert "api_key" not in summary
    assert "body" not in summary
    nested = summary["nested"]
    assert isinstance(nested, dict)
    assert nested["allowed_chat_id"] == "ext_im:***"
    assert nested["local_chat_id"] == "local-room-1"
    assert nested["chat_ids"] == ["ext_im:***", "local-room-2"]
    assert "authorization" not in nested
    assert "raw_body" not in nested

    # 校验 OutboundMessage 经广播闸门也会剥离 text 正文并擦除不透明 chat_id
    out_broadcast = sanitize_event_for_broadcast(
        OutboundMessage(
            chat_id="opaque/user-999",
            text=f"private reply {bot_like}",
            source="proactive",
            files=(
                OutboundFile(
                    rel_path="report.txt",
                    filename="report.txt",
                    kind="file",
                    media_type="text/plain",
                    size_bytes=10,
                    caption=f"using {openai_like}",
                ),
            ),
        ),
        is_opaque_chat_id=lambda cid: cid.startswith("opaque/"),
    )
    assert "text" not in out_broadcast
    assert out_broadcast["chat_id"] == "***"
    assert openai_like not in json.dumps(out_broadcast)

    unreg_live()
    await bus.aclose()


# 验证非法类型参数、显式 GuardDeniedError、空文本脱敏与纯字典广播净化均行为准确
async def test_event_bus_validation_and_edge_cases() -> None:
    bus = EventBus()
    bad_cls: Any = int
    bad_callable: Any = "not-callable"
    bad_event: Any = "not-an-event"
    wrong_event: Any = StateChanged(scope="jobs")

    with pytest.raises(TypeError):
        bus.subscribe(bad_cls, lambda _e: None)
    with pytest.raises(ValueError):
        bus.subscribe((), lambda _e: None)
    with pytest.raises(TypeError):
        bus.subscribe(StateChanged, bad_callable)
    with pytest.raises(TypeError):
        bus.add_inbound_guard("bad", bad_callable)
    with pytest.raises(TypeError):
        await bus.publish(bad_event)
    with pytest.raises(TypeError):
        await bus.check_inbound(wrong_event)
    with pytest.raises(TypeError):
        SecretRedactor().register_supplier(bad_callable)
    with pytest.raises(TypeError):
        SecretRedactor().redact_event(bad_event)
    with pytest.raises(TypeError):
        sanitize_event_for_broadcast(bad_event)

    # 守卫主动抛出 GuardDeniedError 时应保留守卫名并对原因脱敏
    sk_secret = "sk-" + "guard_reason_secret_88"

    # 显式抛出带敏感信息的 GuardDeniedError
    def explicit_deny(_ev: InboundMessage) -> bool:
        raise GuardDeniedError(f"blocked key {sk_secret}")

    bus.add_inbound_guard("explicit", explicit_deny)
    with pytest.raises(GuardDeniedError) as exc_info:
        await bus.check_inbound(InboundMessage(chat_id="c1", channel_id="ch1", text="hi"))
    assert exc_info.value.guard_name == "explicit"
    assert sk_secret not in exc_info.value.reason
    assert "sk-***" in exc_info.value.reason

    # 校验空串、非 URL 文本与纯 Mapping 广播净化以及 dataclass 字段脱敏
    redactor = SecretRedactor(extra_secrets=("my-static-secret",))
    assert redactor.redact_text("") == ""
    assert redactor.redact_text("plain text without url") == "plain text without url"
    assert redactor.redact_value(["my-static-secret", 42]) == ["***", 42]
    plain_broadcast = sanitize_event_for_broadcast(
        {"scope": "jobs", "chat_id": "ext:55", "body": "drop", "secret_key": "drop"},
        redactor=redactor,
        opaque_chat_prefixes=("ext:",),
    )
    assert plain_broadcast == {"scope": "jobs", "chat_id": "ext:***"}
    await bus.aclose()


# 回归测试（Must-Fix #1）：验证 set/bytes/非 dataclass 对象/字典键/非 chat_id 字符串内嵌不透明 ID、Bearer 冒号令牌、URL 编码密码、init=False dataclass 与循环引用均不泄漏不崩
def test_privacy_gate_and_redactor_hardening_regression() -> None:
    sk_tok = "sk-" + "proj-HardenedSecretKey987654321"
    colon_bearer = "123456:" + "AA" + "H_ColonInsideBearer_999"
    raw_at_proxy = "http://user:raw@secret@proxy.internal:8080"

    redactor = SecretRedactor()
    redactor.register_supplier(lambda: [raw_at_proxy])

    # 1) Bearer 携带冒号令牌不能在冒号处截断泄漏后半段
    bearer_out = redactor.redact_text(f"Authorization: Bearer {colon_bearer}")
    assert "AAH_ColonInsideBearer_999" not in bearer_out
    assert "123456" not in bearer_out

    # 2) 含未编码 @ 密码的代理 URL 注册后，其 URL 编码形态（raw%40secret）也必须脱敏
    assert "raw%40secret" not in redactor.redact_text("leak=raw%40secret and raw@secret")

    # 3) 含 init=False 字段的 dataclass 经 redact_value 绝不因 replace() 崩溃
    @dataclass(frozen=True)
    class _WithInitFalse:
        note: str
        computed: str = field(init=False, default="derived")

    obj_dc = _WithInitFalse(note=f"key={sk_tok}")
    redacted_dc = redactor.redact_value(obj_dc)
    assert isinstance(redacted_dc, _WithInitFalse)
    assert sk_tok not in redacted_dc.note

    # 4) set / frozenset / bytes / bytearray / SimpleNamespace / 字典键 / 非 chat_id 字符串内嵌前缀 / 循环容器全量脱敏
    cyclic: dict[str, object] = {"ok": "yes"}
    cyclic["self"] = cyclic
    hostile_payload: dict[str, object] = {
        "tags": {sk_tok},
        "frozen_tags": frozenset({f"feishu:frozen_99"}),
        "chat_ids": {"feishu:set_chat_1", "local-1"},
        "raw_bytes": f"bytes {sk_tok} feishu:bytes_chat_2".encode("utf-8"),
        "raw_ba": bytearray(f"ba {sk_tok}".encode("utf-8")),
        "obj": SimpleNamespace(
            chat_id="feishu:999888",
            text="private obj body",
            api_key=sk_tok,
            note="peer feishu:777666",
        ),
        f"meta_{sk_tok}": "hello",
        "feishu:key_chat_123": {"status": "ok"},
        "chat_id": "feishu:111222",
        "detail": f"delivered to feishu:333444 with {sk_tok}",
        "cycle": cyclic,
    }

    # 先验证 redact_value 对 set/bytes/键名/对象/循环均安全脱敏
    redacted_map = redactor.redact_value(hostile_payload)
    assert isinstance(redacted_map, dict)
    assert sk_tok not in repr(redacted_map)

    # 再验证广播隐私闸门零泄漏且严格可 JSON 序列化（同时覆盖谓词内嵌字符串与键名擦除）
    hostile_payload["pred_note"] = "sent to opaque/u-42 ok"
    hostile_payload["opaque/key-99"] = "v"
    broadcast = sanitize_event_for_broadcast(
        hostile_payload,
        redactor=redactor,
        opaque_chat_prefixes=("feishu:",),
        is_opaque_chat_id=lambda cid: cid.startswith("opaque/"),
    )
    dumped = json.dumps(broadcast, ensure_ascii=False)
    for leaked in (
        sk_tok,
        "set_chat_1",
        "frozen_99",
        "bytes_chat_2",
        "999888",
        "777666",
        "key_chat_123",
        "111222",
        "333444",
        "u-42",
        "key-99",
        "private obj body",
    ):
        assert leaked not in dumped
    assert broadcast["chat_id"] == "feishu:***"
    assert "feishu:***" in str(broadcast["detail"])
    assert isinstance(broadcast["obj"], dict)
    assert broadcast["obj"]["chat_id"] == "feishu:***"
    assert "text" not in broadcast["obj"]
    assert "api_key" not in broadcast["obj"]


# 回归测试（Must-Fix #4）：发布中途退订或关闭总线立即阻断后续观测者，且总线关闭后 Pipe B 严格故障关闭
async def test_event_bus_mid_publish_unsub_close_and_closed_pipe_b_regression() -> None:
    # 1) 观测者 1 在 publish() 中途退订观测者 2 后，观测者 2 绝不可在本次发布中继续执行
    bus1 = EventBus()
    obs2_called = False
    unsub_obs2: Any = None

    # 观测者 1 触发退订观测者 2
    def obs1(_ev: BaseEvent) -> None:
        assert unsub_obs2 is not None
        unsub_obs2()

    # 若被退订则绝不应被触发的观测者 2
    def obs2(_ev: BaseEvent) -> None:
        nonlocal obs2_called
        obs2_called = True

    bus1.subscribe(StateChanged, obs1)
    unsub_obs2 = bus1.subscribe(StateChanged, obs2)
    await bus1.publish(StateChanged(scope="jobs"))
    assert obs2_called is False
    await bus1.aclose()

    # 2) 观测者 1 在 publish() 中途调用 aclose() 后，观测者 2 绝不可在关闭后继续执行
    bus2 = EventBus()
    obs_after_close = False

    # 异步观测者在发布中途关闭总线
    async def closing_obs(_ev: BaseEvent) -> None:
        await bus2.aclose()

    # 总线关闭后绝不应再触发的观测者
    def late_obs(_ev: BaseEvent) -> None:
        nonlocal obs_after_close
        obs_after_close = True

    bus2.subscribe(StateChanged, closing_obs)
    bus2.subscribe(StateChanged, late_obs)
    await bus2.publish(StateChanged(scope="jobs"))
    assert obs_after_close is False

    # 3) 总线关闭后（即使 0 个守卫）check_inbound 必须故障关闭拒绝请求
    with pytest.raises(GuardDeniedError) as closed_info:
        await bus2.check_inbound(InboundMessage(chat_id="c1", channel_id="ch1", text="hi"))
    assert closed_info.value.guard_name == "event_bus_closed"


# 验证 OutboundMessage.cache 经中心脱敏与广播闸门时保留 token 指标且彻底擦除敏感键、凭据与不透明 chat_id
def test_outbound_message_cache_redaction_and_broadcast_sanitization() -> None:
    secret_key = "sk-" + "outbound_cache_secret_999"
    redactor = SecretRedactor(extra_secrets=(secret_key,))
    event = OutboundMessage(
        chat_id="telegram:777888",
        text=f"私密回复 {secret_key}",
        source="chat",
        cache={
            "llm_calls": 2,
            "prompt_tokens": 2480,
            "cached_tokens": 2113,
            "completion_tokens": 146,
            "server_cache_hit_rate": 0.852,
            "api_key": secret_key,
            "prompt": "raw prompt body",
            "note": f"from telegram:777888 with {secret_key}",
        },
    )

    redacted = redactor.redact_event(event)
    assert isinstance(redacted.cache, Mapping)
    assert redacted.cache["llm_calls"] == 2
    assert redacted.cache["prompt_tokens"] == 2480
    assert redacted.cache["cached_tokens"] == 2113
    assert redacted.cache["completion_tokens"] == 146
    assert redacted.cache["server_cache_hit_rate"] == 0.852
    assert redacted.cache["api_key"] == "***"
    assert secret_key not in str(redacted.cache["note"])

    broadcast = sanitize_event_for_broadcast(
        event,
        redactor=redactor,
        opaque_chat_prefixes=("telegram:",),
    )
    assert "text" not in broadcast
    assert broadcast["chat_id"] == "telegram:***"
    bc_cache = broadcast["cache"]
    assert isinstance(bc_cache, dict)
    assert bc_cache["llm_calls"] == 2
    assert bc_cache["prompt_tokens"] == 2480
    assert bc_cache["cached_tokens"] == 2113
    assert bc_cache["completion_tokens"] == 146
    assert bc_cache["server_cache_hit_rate"] == 0.852
    assert "api_key" not in bc_cache
    assert "prompt" not in bc_cache
    assert "777888" not in json.dumps(broadcast)
    assert secret_key not in json.dumps(broadcast)
