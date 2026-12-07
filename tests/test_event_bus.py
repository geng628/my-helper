"""RuntimeEventBus 与全链路状态广播确定性单测：覆盖扇出、丢旧保新、上限背压、停机唤醒、锁外提交与零密钥/正文泄漏。"""
from __future__ import annotations

import threading
import time
from datetime import date, datetime
from pathlib import Path

import pytest

from personal_assistant.agent.plugins import TaskEvent
from personal_assistant.assistant.app import AssistantApp
from personal_assistant.assistant.db import StateStore
from personal_assistant.assistant.event_bus import (
    EVENT_BACKGROUND_TASK_DONE,
    EVENT_CHAT_UPDATED,
    EVENT_JOBS_UPDATED,
    EVENT_MEMORY_UPDATED,
    EVENT_MODEL_CHANGED,
    EVENT_PROACTIVE_MESSAGE,
    EVENT_PROACTIVE_STATUS,
    EVENT_WATCH_UPDATED,
    BusEvent,
    EventBusLimitError,
    RuntimeEventBus,
)
from personal_assistant.assistant.proactive_runtime import (
    ProactiveRuntime,
    TelegramStoredConfig,
)
from personal_assistant.assistant.schedule_store import ScheduleStore
from personal_assistant.assistant.telegram_client import TelegramAPIError, TelegramClient
from personal_assistant.assistant.watch_store import (
    InboxItemDraft,
    WatchEventDraft,
    WatchStore,
)
from personal_assistant.shared.primitives import REPO_ROOT, SHANGHAI_TZ


# 在跨线程辅助中校验目标锁在回调执行期间完全未被当前线程占用（即使对象是 RLock 也能跨线程验真）
def _assert_lock_free_cross_thread(lock: object) -> None:
    acquired = threading.Event()

    # 独立工作线程尝试非阻塞获取目标锁以验证主线程未持有锁
    def _probe() -> None:
        acquire_fn = getattr(lock, "acquire")
        release_fn = getattr(lock, "release")
        if acquire_fn(False):
            try:
                acquired.set()
            finally:
                release_fn()

    worker = threading.Thread(target=_probe, daemon=True)
    worker.start()
    worker.join(timeout=2.0)
    assert acquired.is_set(), "回调触发时内部锁尚未释放，存在锁序死锁风险"


# 验证多订阅者扇出、单调递增 seq、载荷隔离拷贝与慢消费者丢最旧条目不阻塞发布者
def test_event_bus_fanout_monotonic_seq_and_slow_consumer_drop_oldest() -> None:
    bus = RuntimeEventBus(max_subscribers=4, queue_size=2)
    with bus.subscribe() as fast_sub, bus.subscribe() as slow_sub:
        fast_received: list[BusEvent] = []
        for idx in range(1, 6):
            seq = bus.publish(EVENT_CHAT_UPDATED, {"step": idx, "chat_id": "web"}, chat_id="web")
            assert seq == idx
            ev = fast_sub.get(timeout=0.5)
            assert ev is not None
            fast_received.append(ev)

        assert [e.seq for e in fast_received] == [1, 2, 3, 4, 5]
        # 慢消费者队列上限为 2，应丢弃 1..3 并保留最新的 4、5
        s1 = slow_sub.get(timeout=0.5)
        s2 = slow_sub.get(timeout=0.5)
        s3 = slow_sub.get(timeout=0.01)
        assert s1 is not None and s1.seq == 4 and s1.payload["step"] == 4
        assert s2 is not None and s2.seq == 5 and s2.payload["step"] == 5
        assert s3 is None and not slow_sub.closed

        # 验证 to_dict 返回浅拷贝，修改不影响原始事件
        snap = s1.to_dict()
        payload_copy = snap["payload"]
        assert isinstance(payload_copy, dict)
        payload_copy["step"] = 999
        assert s1.payload["step"] == 4

    assert bus.subscriber_count == 0
    bus.close()


# 验证订阅者硬上限背压、退订释放名额、close 毫秒级唤醒阻塞等待者与 fail-open 观察者隔离
def test_event_bus_cap_close_unblocks_waiters_and_fail_open_observers() -> None:
    bus = RuntimeEventBus(max_subscribers=2, queue_size=4)
    seen_by_healthy: list[int] = []

    # 故意抛错的故障观察者
    def _bad_observer(_ev: BusEvent) -> None:
        raise RuntimeError("observer exploded")

    # 正常观察者应继续收到全部事件
    def _good_observer(ev: BusEvent) -> None:
        seen_by_healthy.append(ev.seq)

    bus.add_observer(_bad_observer)
    bus.add_observer(_good_observer)

    sub1 = bus.subscribe()
    sub2 = bus.subscribe()
    with pytest.raises(EventBusLimitError):
        bus.subscribe()

    seq = bus.publish(EVENT_WATCH_UPDATED, {"action": "inbox_appended"})
    assert seq == 1
    assert seen_by_healthy == [1]
    assert sub1.get(timeout=0.5) is not None
    assert sub2.get(timeout=0.5) is not None

    # 退订 sub2 后可重新订阅
    sub2.close()
    assert bus.subscriber_count == 1
    sub3 = bus.subscribe()
    assert bus.subscriber_count == 2

    # 阻塞等待中的 sub1 / sub3 在 bus.close() 后应立即唤醒返回 None 且 closed=True
    unblocked: list[float] = []
    ready = threading.Barrier(3)

    # 模拟长阻塞 SSE 消费线程
    def _waiter(sub: object) -> None:
        ready.wait(timeout=2.0)
        t0 = time.monotonic()
        res = getattr(sub, "get")(timeout=10.0)
        elapsed = time.monotonic() - t0
        assert res is None
        assert getattr(sub, "closed") is True
        unblocked.append(elapsed)

    t1 = threading.Thread(target=_waiter, args=(sub1,), daemon=True)
    t2 = threading.Thread(target=_waiter, args=(sub3,), daemon=True)
    t1.start()
    t2.start()
    ready.wait(timeout=2.0)
    time.sleep(0.02)
    bus.close()
    bus.close()  # 幂等关闭
    t1.join(timeout=2.0)
    t2.join(timeout=2.0)
    assert len(unblocked) == 2
    assert all(dt < 0.5 for dt in unblocked)

    # 关闭后 publish 返回 0，subscribe 返回已关闭句柄不阻塞
    assert bus.publish(EVENT_CHAT_UPDATED, {"chat_id": "web"}, chat_id="web") == 0
    post_sub = bus.subscribe()
    assert post_sub.closed is True
    assert post_sub.get(timeout=5.0) is None
    post_sub.close()


# 验证严格隐私不变式：telegram:* 收敛为粗粒度渠道标记、剔除聊天正文与凭据字段并脱敏内嵌密钥与代理账密
def test_event_bus_privacy_redaction_and_telegram_scrubbing() -> None:
    bus = RuntimeEventBus()
    with bus.subscribe() as sub:
        # 1. Telegram 私密对话绝不暴露 chat_id、消息正文或额外元数据
        bus.publish(
            EVENT_CHAT_UPDATED,
            {
                "chat_id": "telegram:987654321",
                "source": "chat",
                "content": "绝密私聊内容",
                "message_id": 42,
            },
            chat_id="telegram:987654321",
        )
        ev_tg = sub.get(timeout=0.5)
        assert ev_tg is not None
        assert ev_tg.chat_id == ""
        assert ev_tg.payload == {"channel": "telegram", "source": "chat"}

        # 2. Telegram 主动消息同样仅保留 {channel: "telegram", source: "proactive"}
        bus.publish(
            EVENT_PROACTIVE_MESSAGE,
            {
                "chat_id": "telegram:987654321",
                "source": "proactive",
                "content": "秘密主动推送",
            },
            chat_id="telegram:987654321",
        )
        ev_tg_pro = sub.get(timeout=0.5)
        assert ev_tg_pro is not None
        assert ev_tg_pro.chat_id == ""
        assert ev_tg_pro.payload == {"channel": "telegram", "source": "proactive"}

        # 3. 网页端事件剔除所有敏感键并脱敏错误字符串中的 API Key、Bot Token（含无斜杠 bot 前缀）与代理账密
        bus.publish(
            EVENT_PROACTIVE_STATUS,
            {
                "state": "error",
                "bot_token": "123456789:AAFakeSecretTokenValue",
                "api_key": "sk-secret999999",
                "proxy_url": "http://alice:topsecret@127.0.0.1:7890",
                "allowed_chat_id": "987654321",
                "content": "不应存在的正文",
                "output_tail": "不应存在的输出尾部",
                "detail": "err=bot123:AAHdqTcvCH1vGWJxfSeofSAs0K5PALDsaw",
                "nested": {
                    "arr": [
                        "bot12345:AAHdqTcvCH1vGWJxfSeofSAs0K5PALDsaw",
                        "bot999%3AAAHdqTcvCH1vGWJxfSeofSAs0K5PALDsaw",
                        "telegram:-10098765",
                    ],
                    "chat_id": "telegram:12345",
                },
                "note": "from telegram:12345",
                "last_error": (
                    "connect http://bob:hunter2@proxy.local:8080 failed with "
                    "sk-live12345 and Bearer tok_xyz987 and "
                    "https://api.telegram.org/bot123456789:AAFakeSecretTokenValue/getMe"
                ),
            },
        )
        ev_err = sub.get(timeout=0.5)
        assert ev_err is not None
        for forbidden in ("bot_token", "api_key", "proxy_url", "allowed_chat_id", "content", "output_tail"):
            assert forbidden not in ev_err.payload
        nested_dict = ev_err.payload["nested"]
        assert isinstance(nested_dict, dict)
        assert "chat_id" not in nested_dict
        assert nested_dict.get("channel") == "telegram"
        serialized_err = str(ev_err.to_dict())
        for leaked in (
            "hunter2",
            "sk-live12345",
            "tok_xyz987",
            "AAFakeSecretTokenValue",
            "AAHdqTcvCH1vGWJxfSeofSAs0K5PALDsaw",
            "12345",
            "-10098765",
        ):
            assert leaked not in serialized_err
        assert "***" in str(ev_err.payload["last_error"])

        # 4. 非 telegram 前缀的 chat_id 中若混入内嵌 telegram:<id>，同样须脱敏
        bus.publish(EVENT_CHAT_UPDATED, {"source": "chat"}, chat_id="web:ref-telegram:54321")
        ev_inline_chat = sub.get(timeout=0.5)
        assert ev_inline_chat is not None
        assert "54321" not in ev_inline_chat.chat_id
        assert "telegram:***" in ev_inline_chat.chat_id
    bus.close()


# 验证 StateStore 仅在事务提交且释放 _lock 后触发 on_change，回滚不发事件且不携带消息正文
def test_state_store_post_commit_lock_free_on_change(tmp_path: Path) -> None:
    events: list[tuple[str, dict[str, object]]] = []
    store_holder: list[StateStore] = []

    # 记录变更并跨线程验证 StateStore._lock 已完全释放
    def _on_change(kind: str, payload: dict[str, object]) -> None:
        _assert_lock_free_cross_thread(store_holder[0]._lock)
        events.append((kind, payload))

    store = StateStore(tmp_path / "chat.sqlite3", on_change=_on_change)
    store_holder.append(store)
    try:
        u_id, a_id = store.append_turn("web-1", "绝密用户问题", "绝密模型回答")
        assert len(events) == 1
        kind, payload = events[0]
        assert kind == EVENT_CHAT_UPDATED
        assert payload["chat_id"] == "web-1"
        assert payload["user_message_id"] == u_id
        assert payload["message_id"] == a_id
        assert "绝密" not in str(payload)

        p_id = store.append_proactive_message("telegram:555", "主动提醒正文")
        assert len(events) == 2
        assert events[1][0] == EVENT_PROACTIVE_MESSAGE
        assert events[1][1]["message_id"] == p_id
        assert "主动提醒正文" not in str(events[1][1])

        # 非法 source 抛错时不触发 on_change
        with pytest.raises(ValueError):
            store.append_message("web-1", "user", "hi", source="invalid")
        assert len(events) == 2
    finally:
        store.close()


# 验证 ScheduleStore 四个写入口均在提交且释放 _lock 后触发 on_change 且零任务正文泄漏
def test_schedule_store_post_commit_lock_free_on_change(tmp_path: Path) -> None:
    fixed_now = datetime(2026, 12, 6, 10, 0, tzinfo=SHANGHAI_TZ)
    events: list[tuple[str, dict[str, object]]] = []
    store_holder: list[ScheduleStore] = []

    # 跨线程校验 ScheduleStore._lock 已释放后记录事件
    def _on_change(kind: str, payload: dict[str, object]) -> None:
        _assert_lock_free_cross_thread(store_holder[0]._lock)
        events.append((kind, payload))

    store = ScheduleStore(
        tmp_path / "schedules.json",
        now_fn=lambda: fixed_now,
        on_change=_on_change,
    )
    store_holder.append(store)

    job = store.add_job(
        chat_id="telegram:777",
        kind="notify",
        schedule_type="daily",
        spec="11:00",
        payload="私密提醒正文不应广播",
    )
    store.record_error(job.job_id, "upstream timeout sk-secret123")
    store.mark_fired(
        job.job_id,
        fired_key=fixed_now.isoformat(),
        fired_at=fixed_now.isoformat(),
        next_run_at="2026-12-07T11:00:00+08:00",
    )
    store.cancel_job(job.job_id, chat_id="telegram:777")

    assert [k for k, _ in events] == [EVENT_JOBS_UPDATED] * 4
    assert [p["action"] for _, p in events] == ["added", "error", "fired", "cancelled"]
    for _, payload in events:
        assert payload["channel"] == "telegram"
        assert "chat_id" not in payload
        assert "私密提醒正文" not in str(payload)
        assert "sk-secret123" not in str(payload)


# 验证 WatchStore 全部 8 个落盘入口均在释放 _lock 后触发 on_change，且空操作不误发广播
def test_watch_store_all_mutations_post_commit_lock_free_on_change(tmp_path: Path) -> None:
    fixed_now = datetime(2026, 12, 6, 12, 0, tzinfo=SHANGHAI_TZ)
    events: list[tuple[str, dict[str, object]]] = []
    store_holder: list[WatchStore] = []

    # 跨线程校验 WatchStore._lock 已释放后记录事件
    def _on_change(kind: str, payload: dict[str, object]) -> None:
        _assert_lock_free_cross_thread(store_holder[0]._lock)
        events.append((kind, payload))

    store = WatchStore(tmp_path / "data", now_fn=lambda: fixed_now, on_change=_on_change)
    store_holder.append(store)

    # 1. emit_many
    emitted = store.emit_many([WatchEventDraft(source="rss", title="机密文章标题", key="k1")])
    assert len(emitted) == 1
    # 重复去重被抑制时不应触发广播
    assert store.emit_many([WatchEventDraft(source="rss", title="机密文章标题", key="k1")]) == []

    # 2. commit_watch_batch
    store.commit_watch_batch(
        cursor_seq=emitted[0].seq,
        wake_day=date(2026, 12, 6),
        wake_increment=1,
        inbox_items=[InboxItemDraft(title="机密待看项", source="rss")],
    )
    # 3. mark_daily_review_done（重复调用同一天不重复发）
    store.mark_daily_review_done(date(2026, 12, 6))
    store.mark_daily_review_done(date(2026, 12, 6))
    # 4. write_watch_instructions
    store.write_watch_instructions("- 旧嘱托 (until: 2026-11-01)\n- 新嘱托 (until: 2026-12-31)\n")
    # 5. append_inbox（额外写入一条过期条目供 prune）
    store.append_inbox("过期条目", now=datetime(2026, 10, 1, 9, 0, tzinfo=SHANGHAI_TZ))
    # 6. prune_expired_inbox（第二次无过期项时不发）
    assert store.prune_expired_inbox(today=date(2026, 12, 6)) == 1
    assert store.prune_expired_inbox(today=date(2026, 12, 6)) == 0
    # 7. archive_expired_watches（第二次无过期项时不发）
    assert store.archive_expired_watches(today=date(2026, 12, 6)) == 1
    assert store.archive_expired_watches(today=date(2026, 12, 6)) == 0
    # 8. append_log
    store.append_log("今日值班判断日志原文")

    actions = [payload["action"] for kind, payload in events if kind == EVENT_WATCH_UPDATED]
    assert actions == [
        "events_emitted",
        "batch_committed",
        "daily_review_done",
        "instructions_updated",
        "inbox_appended",
        "inbox_pruned",
        "watches_archived",
        "log_appended",
    ]
    serialized = str(events)
    for secret_body in ("机密文章标题", "机密待看项", "旧嘱托", "今日值班判断日志原文"):
        assert secret_body not in serialized


# 验证 AssistantApp 的 reload_llm、memory_updated 与纯网页模式 background_task_done 广播均锁外且脱敏
def test_assistant_app_event_bus_wiring_web_only_bg_task_and_reload_llm(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir(parents=True)
    app = AssistantApp(
        data_root=tmp_path / "data",
        config_path=REPO_ROOT / "config" / "tools.json",
        user_config_dir=cfg_dir,
        auto_consolidate=False,
        auto_compact=False,
    )
    lock_free_checks: list[str] = []

    # 校验 reload_llm / configure_model 发出 model_changed 时未持有 _llm_lock
    def _observer(ev: BusEvent) -> None:
        if ev.kind == EVENT_MODEL_CHANGED:
            _assert_lock_free_cross_thread(app._llm_lock)
            lock_free_checks.append(ev.kind)

    app.event_bus.add_observer(_observer)
    try:
        with app.event_bus.subscribe() as sub:
            # 1. configure_model + reload_llm 均在 _llm_lock 外发出 model_changed 且零 api_key 泄漏
            app.configure_model(preset="deepseek", api_key="sk-my-very-secret-key-999")
            ev_model = sub.get(timeout=0.5)
            assert ev_model is not None and ev_model.kind == EVENT_MODEL_CHANGED
            assert ev_model.payload["llm_configured"] is True
            assert "sk-my-very-secret-key-999" not in str(ev_model.to_dict())

            app.reload_llm()
            ev_reload = sub.get(timeout=0.5)
            assert ev_reload is not None and ev_reload.kind == EVENT_MODEL_CHANGED
            assert lock_free_checks == [EVENT_MODEL_CHANGED, EVENT_MODEL_CHANGED]

            # 2. _emit_event 仅在 consolidation/compaction 成功完成时发 memory_updated，失败不发
            app._emit_event("web-a", TaskEvent(kind="consolidation", duration_ms=12.3))
            ev_mem1 = sub.get(timeout=0.5)
            assert ev_mem1 is not None and ev_mem1.kind == EVENT_MEMORY_UPDATED
            assert ev_mem1.payload["task_kind"] == "consolidation"
            assert ev_mem1.chat_id == "web-a"

            app._emit_event("telegram:42", TaskEvent(kind="compaction", duration_ms=8.5))
            ev_mem2 = sub.get(timeout=0.5)
            assert ev_mem2 is not None and ev_mem2.kind == EVENT_MEMORY_UPDATED
            assert ev_mem2.chat_id == ""
            assert ev_mem2.payload["channel"] == "telegram"

            app._emit_event("web-a", TaskEvent(kind="consolidation", duration_ms=5.0, error="boom"))
            assert sub.get(timeout=0.05) is None

            # 3. 纯网页模式（_bg_task_notifier is None）后台命令完成仍必须向总线广播脱敏摘要
            app._notify_background_task_complete(
                {
                    "execution_id": 7,
                    "status": "completed",
                    "exit_code": 0,
                    "duration_ms": 1234.5,
                    "command": "curl -H 'Authorization: Bearer secret_tok_88' https://example.com",
                    "output_tail": "绝密标准输出内容不应出现在全局总线",
                    "chat_id": "web-a",
                }
            )
            ev_bg = sub.get(timeout=0.5)
            assert ev_bg is not None and ev_bg.kind == EVENT_BACKGROUND_TASK_DONE
            assert ev_bg.chat_id == "web-a"
            assert ev_bg.payload["execution_id"] == 7
            assert ev_bg.payload["exit_code"] == 0
            assert "output_tail" not in ev_bg.payload
            assert "绝密标准输出" not in str(ev_bg.to_dict())
            assert "secret_tok_88" not in str(ev_bg.to_dict())
    finally:
        app.close()
    assert app.event_bus.closed is True


# 验证 ProactiveRuntime 状态迁移在释放非重入 _state_lock 后发布脱敏 proactive_status
def test_proactive_runtime_status_transitions_publish_lock_free_and_redacted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = AssistantApp(
        data_root=tmp_path / "data",
        auto_consolidate=False,
        auto_compact=False,
    )
    runtime = ProactiveRuntime(app, config_path=tmp_path / "data" / "config" / "telegram.json")
    seen_states: list[str] = []

    # 同步观察者在同一线程直接调用 runtime.status() 与 runtime.stop() 并跨线程验证 _op_lock 已释放；若持锁将立即死锁
    reentered_stop = {"done": False}
    observer_errors: list[BaseException] = []

    # 在广播回调中校验 _state_lock 与 _op_lock 均已释放并实测同线程重入 stop() 零死锁
    def _observer(ev: BusEvent) -> None:
        if ev.kind == EVENT_PROACTIVE_STATUS:
            try:
                _assert_lock_free_cross_thread(runtime._op_lock)
                live = runtime.status()
                assert live["state"] == ev.payload["state"]
                seen_states.append(str(ev.payload["state"]))
                if ev.payload["state"] == "disabled" and not reentered_stop["done"]:
                    reentered_stop["done"] = True
                    runtime.stop(timeout=0.5)
            except BaseException as exc:  # noqa: BLE001
                observer_errors.append(exc)
                raise

    app.event_bus.add_observer(_observer)
    try:
        with app.event_bus.subscribe() as sub:
            # 1. 无配置启动 -> not_configured
            runtime.start_from_saved_or_env()
            ev1 = sub.get(timeout=0.5)
            assert ev1 is not None and ev1.kind == EVENT_PROACTIVE_STATUS
            assert ev1.payload["state"] == "not_configured"
            assert ev1.payload["available"] is True

            # 2. 保存禁用配置 -> disabled（同步观察者直接重入 runtime.stop(0.5) 绝不死锁）
            secret_token = "123456789:AAFakeProactiveSecretToken"
            disabled_cfg = TelegramStoredConfig(
                bot_token=secret_token,
                allowed_chat_id="99887766",
                proxy_url="http://user:proxy_pass_123@127.0.0.1:7890",
                enabled=False,
            )
            runtime.configure_and_apply(disabled_cfg)
            assert reentered_stop["done"] is True
            ev2 = sub.get(timeout=0.5)
            assert ev2 is not None and ev2.kind == EVENT_PROACTIVE_STATUS
            assert ev2.payload["state"] == "disabled"
            assert "99887766" not in str(ev2.to_dict())
            assert "proxy_pass_123" not in str(ev2.to_dict())
            assert secret_token not in str(ev2.to_dict())

            # 2b. 从已落盘禁用配置启动 -> disabled（同样不得持有 _op_lock）
            runtime.start_from_saved_or_env()
            ev2b = sub.get(timeout=0.5)
            assert ev2b is not None and ev2b.kind == EVENT_PROACTIVE_STATUS
            assert ev2b.payload["state"] == "disabled"

            # 3. 模拟 getMe 报错 -> error（脱敏错误与零凭据泄漏）
            # 模拟 Telegram getMe 抛出包含敏感令牌的异常
            def _fake_get_me(self: TelegramClient, *, abort_signal: object = None) -> dict[str, object]:
                del self, abort_signal
                raise TelegramAPIError(
                    f"network error for /bot{secret_token}/getMe via http://u:proxy_pass_123@127.0.0.1:7890"
                )

            monkeypatch.setattr(TelegramClient, "get_me", _fake_get_me)
            enabled_cfg = TelegramStoredConfig(
                bot_token=secret_token,
                allowed_chat_id="99887766",
                proxy_url="http://user:proxy_pass_123@127.0.0.1:7890",
                enabled=True,
            )
            runtime.configure_and_apply(enabled_cfg)
            ev3 = sub.get(timeout=0.5)
            assert ev3 is not None and ev3.kind == EVENT_PROACTIVE_STATUS
            assert ev3.payload["state"] == "error"
            assert secret_token not in str(ev3.to_dict())
            assert "proxy_pass_123" not in str(ev3.to_dict())
            assert "99887766" not in str(ev3.to_dict())

            # 4. 模拟正常启动进入 running 并调用 stop() 停机 -> 两次广播均必须在 _op_lock 之外发布
            # 模拟 Telegram getMe 返回合法 Bot 信息
            def _ok_get_me(self: TelegramClient, *, abort_signal: object = None) -> dict[str, object]:
                del self, abort_signal
                return {"id": 123, "username": "lockfree_bot"}

            # 模拟长轮询循环仅阻塞等待停机信号，零真实网络访问
            def _quiet_serve_forever(self: object) -> None:
                stop_ev = getattr(self, "_stop_event", None)
                if isinstance(stop_ev, threading.Event):
                    stop_ev.wait(timeout=5.0)

            from personal_assistant.assistant.telegram_bot import TelegramBotRunner

            monkeypatch.setattr(TelegramClient, "get_me", _ok_get_me)
            monkeypatch.setattr(TelegramBotRunner, "serve_forever", _quiet_serve_forever)
            running_cfg = TelegramStoredConfig(
                bot_token=secret_token,
                allowed_chat_id="99887766",
                enabled=True,
                scheduler_interval=5.0,
                watch_interval=0.0,
            )
            runtime.configure_and_apply(running_cfg)
            ev4 = sub.get(timeout=1.0)
            assert ev4 is not None and ev4.kind == EVENT_PROACTIVE_STATUS
            assert ev4.payload["state"] == "running"
            assert ev4.payload["bot_username"] == "lockfree_bot"

            runtime.stop(timeout=2.0)
            ev5 = sub.get(timeout=1.0)
            assert ev5 is not None and ev5.kind == EVENT_PROACTIVE_STATUS
            assert ev5.payload["state"] == "disabled"

        assert observer_errors == []
        assert seen_states == ["not_configured", "disabled", "disabled", "error", "running", "disabled"]
    finally:
        runtime.close()
        app.close()
