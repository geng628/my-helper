"""持久化定时调度器（SCH-001~003）、候选提交、非雪崩恢复、非阻塞守护线程与 200 步影子差分测试。"""
from __future__ import annotations

import asyncio
import json
import random
import time
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from personal_assistant.agent.tools import ToolRegistry
from personal_assistant.assistant.background_turn import BackgroundTurnResult, PushedMessage
from personal_assistant.assistant.events import EventBus, ScheduleFired, StateChanged
from personal_assistant.assistant.schedule_store import (
    ScheduleStore,
    ScheduleStoreError,
    compute_next_run_at,
    format_jobs_list,
    normalize_schedule_spec,
)
from personal_assistant.assistant.scheduler import (
    SchedulerEngine,
    SchedulerService,
    SchedulerToolsetProvider,
)
from personal_assistant.shared.primitives import SHANGHAI_TZ


# 构造北京时间固定测试时刻辅助函数
def _sh(year: int, month: int, day: int, hour: int, minute: int, second: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, second, tzinfo=SHANGHAI_TZ)


# 验证四种调度规格归一化、边界拒绝与下一次触发时间精确计算（含跨天、跨周、停机非雪崩跳跃）
def test_schedule_spec_normalization_and_next_run_calculation() -> None:
    now = _sh(2026, 12, 5, 10, 0)  # 2026-12-05 是周六

    # once：支持常见简写并归一化为 +08:00；拒绝过去时刻
    spec_once, next_once = normalize_schedule_spec("once", "2026-12-05 15:30", now=now)
    assert spec_once == "2026-12-05T15:30:00+08:00"
    assert next_once == _sh(2026, 12, 5, 15, 30)
    with pytest.raises(ValueError, match="未来"):
        normalize_schedule_spec("once", "2026-12-05 09:00", now=now)

    # daily：当日未到取当日，已过取次日
    spec_d1, next_d1 = normalize_schedule_spec("daily", "21:30", now=now)
    assert spec_d1 == "21:30"
    assert next_d1 == _sh(2026, 12, 5, 21, 30)
    _, next_d2 = normalize_schedule_spec("daily", "09:00", now=now)
    assert next_d2 == _sh(2026, 12, 6, 9, 0)
    # 停机 3 天后从 12-09 11:00 恢复：直接跳到 12-10 09:00，绝不雪崩补发
    assert compute_next_run_at("daily", "09:00", after=_sh(2026, 12, 9, 11, 0)) == _sh(2026, 12, 10, 9, 0)

    # weekly：支持英文、数字与中文周几并统一规范为 mon..sun
    spec_w1, next_w1 = normalize_schedule_spec("weekly", "周五 17:00", now=now)
    assert spec_w1 == "fri 17:00"
    assert next_w1 == _sh(2026, 12, 11, 17, 0)
    spec_w2, next_w2 = normalize_schedule_spec("weekly", "6 18:00", now=now)
    assert spec_w2 == "sat 18:00"
    assert next_w2 == _sh(2026, 12, 5, 18, 0)

    # interval：支持 m/h/纯数字，严格拦截 < 5 分钟防死循环轰炸
    spec_i1, next_i1 = normalize_schedule_spec("interval", "2h", now=now)
    assert spec_i1 == "120m"
    assert next_i1 == _sh(2026, 12, 5, 12, 0)
    with pytest.raises(ValueError, match="间隔"):
        normalize_schedule_spec("interval", "1m", now=now)
    with pytest.raises(ValueError, match="schedule_type"):
        normalize_schedule_spec("cron", "* * * * *", now=now)


# SCH-001 与 SCH-002：损坏调度文件严格 fail-loud（绝不当空集），磁盘写入失败零内存脏改
def test_schedule_store_corrupt_fail_loud_and_candidate_commit_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store_path = tmp_path / "state" / "schedules.json"
    now = _sh(2026, 12, 5, 10, 0)

    # 文件不存在返回空集
    store = ScheduleStore(store_path, now_fn=lambda: now)
    assert store.list_jobs() == []

    # 正常新增并重启持久化复读
    job = store.add_job(
        chat_id="telegram:777",
        kind="notify",
        schedule_type="once",
        spec="2026-12-05 15:00",
        payload="下午三点开会",
    )
    reloaded = ScheduleStore(store_path, now_fn=lambda: now)
    assert len(reloaded.list_jobs()) == 1
    assert reloaded.list_jobs()[0].job_id == job.job_id

    # SCH-002：磁盘写入异常时，内存态保持回滚前的精确快照
    import personal_assistant.assistant.schedule_store as store_mod

    # 模拟磁盘满导致的原子写盘失败
    def _boom_write(_path: Path, _content: str) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(store_mod, "atomic_write_text", _boom_write)
    with pytest.raises(OSError, match="disk full"):
        reloaded.add_job(
            chat_id="telegram:777",
            kind="notify",
            schedule_type="daily",
            spec="09:00",
            payload="不应留在内存",
        )
    assert len(reloaded.list_jobs()) == 1
    with pytest.raises(OSError, match="disk full"):
        reloaded.cancel_job(job.job_id, chat_id="telegram:777")
    assert reloaded.list_jobs()[0].status == "active"

    # SCH-001：非法 JSON、重复 ID、非法枚举、非法时间均携带路径与索引 fail-loud
    for bad_name, content in [
        ("bad_json.json", "{broken"),
        ("bad_root.json", "[]"),
        (
            "dup_id.json",
            json.dumps(
                {
                    "jobs": [
                        {
                            "job_id": "job-1",
                            "chat_id": "tg:1",
                            "kind": "notify",
                            "schedule_type": "daily",
                            "spec": "09:00",
                            "payload": "a",
                            "next_run_at": "2026-12-06T09:00:00+08:00",
                            "status": "active",
                            "created_at": "2026-12-05T10:00:00+08:00",
                        },
                        {
                            "job_id": "job-1",
                            "chat_id": "tg:1",
                            "kind": "notify",
                            "schedule_type": "daily",
                            "spec": "10:00",
                            "payload": "b",
                            "next_run_at": "2026-12-06T10:00:00+08:00",
                            "status": "active",
                            "created_at": "2026-12-05T10:00:00+08:00",
                        },
                    ]
                }
            ),
        ),
        (
            "bad_kind.json",
            json.dumps(
                {
                    "jobs": [
                        {
                            "job_id": "job-2",
                            "chat_id": "tg:1",
                            "kind": "delete_all",
                            "schedule_type": "daily",
                            "spec": "09:00",
                            "payload": "a",
                            "next_run_at": "2026-12-06T09:00:00+08:00",
                            "status": "active",
                            "created_at": "2026-12-05T10:00:00+08:00",
                        }
                    ]
                }
            ),
        ),
    ]:
        bad_path = tmp_path / bad_name
        bad_path.write_text(content, encoding="utf-8")
        with pytest.raises(ScheduleStoreError):
            ScheduleStore(bad_path, now_fn=lambda: now)


# SCH-003：验证 notify 先送达后投影、run 隔离后台回合、主对话忙时让位、送达失败退避重试与事件总线广播
async def test_scheduler_engine_notify_run_busy_defer_failure_backoff_and_toolset(tmp_path: Path) -> None:
    clock = {"now": _sh(2026, 12, 5, 10, 0)}
    store = ScheduleStore(tmp_path / "state" / "schedules.json", now_fn=lambda: clock["now"])

    # 验证 SchedulerToolsetProvider 注册与跨会话取消隔离
    reg = ToolRegistry()
    reg.register_provider(SchedulerToolsetProvider(store))
    res_add = await reg.execute(
        "schedule_job",
        json.dumps(
            {
                "kind": "notify",
                "schedule_type": "once",
                "spec": "2026-12-05 10:30",
                "payload": "记得交周报",
            }
        ),
        context={"chat_id": "telegram:777"},
    )
    assert not res_add.is_error
    assert "记得交周报" in res_add.content
    once_job = store.list_jobs(chat_id="telegram:777")[0]

    # 跨会话取消被拒
    bad_cancel = await reg.execute(
        "cancel_job",
        json.dumps({"job_id": once_job.job_id}),
        context={"chat_id": "telegram:999"},
    )
    assert bad_cancel.is_error

    run_job = store.add_job(
        chat_id="telegram:777",
        kind="run",
        schedule_type="daily",
        spec="11:00",
        payload="整理今日进展并按需推送",
    )

    delivered: list[tuple[str, str]] = []
    projected: list[tuple[str, str, str]] = []
    busy = {"value": True}
    fail_deliver = {"value": True}
    bg_calls: list[str] = []
    bus = EventBus()
    bus_fired: list[ScheduleFired] = []
    bus_states: list[StateChanged] = []
    bus.subscribe(ScheduleFired, lambda ev: bus_fired.append(ev))
    bus.subscribe(StateChanged, lambda ev: bus_states.append(ev))

    # 模拟偶发失败的异步通道投递
    async def _deliver(chat_id: str, text: str) -> None:
        if fail_deliver["value"]:
            raise OSError("network timeout sk-secret123")
        delivered.append((chat_id, text))

    # 模拟主会话异步主动消息投影
    async def _project(chat_id: str, text: str, created_at: str) -> int:
        projected.append((chat_id, text, created_at))
        return len(projected)

    # 模拟异步隔离后台回合执行
    async def _run_bg(
        prompt: str,
        *,
        target_chat_id: str,
        deliver: object,
        purpose: str,
        skip_if_busy: bool,
    ) -> BackgroundTurnResult:
        del purpose, skip_if_busy
        assert callable(deliver)
        bg_calls.append(prompt)
        res = deliver("后台整理结果：今天完成了 3 件事")
        if asyncio.iscoroutine(res):
            await res
        return BackgroundTurnResult(
            purpose="scheduled_run",
            target_chat_id=target_chat_id,
            internal_reply="完成",
            pushed_messages=(
                PushedMessage(text="后台整理结果：今天完成了 3 件事", message_id=99, created_at=""),
            ),
        )

    engine = SchedulerEngine(
        store=store,
        is_busy=lambda _cid: busy["value"],
        deliver=_deliver,
        append_proactive=_project,
        run_background_turn=_run_bg,
        now_fn=lambda: clock["now"],
        bus=bus,
    )

    # 1) 到点但主对话正忙 → 自动让位，不送达、不标完成
    clock["now"] = _sh(2026, 12, 5, 10, 30)
    out_busy = await engine.tick()
    assert len(out_busy) == 1 and out_busy[0].action == "deferred_busy"
    assert delivered == [] and projected == []
    assert store.get_job(once_job.job_id).status == "active"

    # 2) 主对话空闲但网络异常 → 记录脱敏错误并进入退避，绝不伪装送达或提前完成
    busy["value"] = False
    out_fail = await engine.tick()
    assert len(out_fail) == 1 and out_fail[0].action == "failed"
    assert delivered == [] and projected == []
    saved_failed = store.get_job(once_job.job_id)
    assert saved_failed.status == "active"
    assert "sk-secret123" not in saved_failed.last_error
    # 1 秒后仍在退避冷却期，不重复猛撞网络
    clock["now"] = _sh(2026, 12, 5, 10, 30, 1)
    assert await engine.tick() == []

    # 3) 15 秒后网络恢复 → 送达成功并投影，once 任务置为 completed 并广播事件，后续不再重发
    fail_deliver["value"] = False
    clock["now"] = _sh(2026, 12, 5, 10, 30, 15)
    out_ok = await engine.tick()
    assert len(out_ok) == 1 and out_ok[0].action == "fired"
    assert delivered == [("telegram:777", "记得交周报")]
    assert len(projected) == 1
    assert store.get_job(once_job.job_id).status == "completed"
    assert len(bus_fired) == 1 and bus_fired[0].job_id == once_job.job_id
    assert any(st.scope == "jobs" for st in bus_states)
    assert await engine.tick() == []

    # 4) 模拟停机 3 天后（12-08 12:00）唤醒 daily 11:00 run 任务 → 仅触发 1 次并直接跳到 12-09 11:00
    clock["now"] = _sh(2026, 12, 8, 12, 0)
    out_run = await engine.tick()
    assert len(out_run) == 1 and out_run[0].action == "fired"
    assert bg_calls == ["整理今日进展并按需推送"]
    updated_run = store.get_job(run_job.job_id)
    assert updated_run.status == "active"
    assert updated_run.next_run_at == "2026-12-09T11:00:00+08:00"
    assert await engine.tick() == []
    await bus.aclose()


# 验证 SchedulerService 纯异步周期巡检启动、wake() 立即唤醒与 aclose() 毫秒级优雅停机且不再产生新 tick
async def test_scheduler_daemon_non_blocking_lifecycle_and_stop(tmp_path: Path) -> None:
    clock = {"now": _sh(2026, 12, 5, 10, 0)}
    store = ScheduleStore(tmp_path / "state" / "schedules.json", now_fn=lambda: clock["now"])
    store.add_job(
        chat_id="telegram:777",
        kind="notify",
        schedule_type="once",
        spec="2026-12-05 10:01",
        payload="异步服务触发提醒",
    )
    fired = asyncio.Event()
    delivered: list[str] = []

    # 收到推送后置位协程事件供断言立即唤醒
    def _deliver(_cid: str, text: str) -> None:
        delivered.append(text)
        fired.set()

    engine = SchedulerEngine(
        store=store,
        is_busy=lambda _cid: False,
        deliver=_deliver,
        append_proactive=lambda _c, _t, _ts: 1,
        run_background_turn=lambda *a, **kw: BackgroundTurnResult(
            purpose="scheduled_run", target_chat_id="telegram:777", internal_reply=""
        ),
        now_fn=lambda: clock["now"],
    )
    service = SchedulerService(engine, poll_interval=0.02)
    service.start()
    try:
        clock["now"] = _sh(2026, 12, 5, 10, 1)
        service.wake()
        await asyncio.wait_for(fired.wait(), timeout=2.0)
        assert delivered == ["异步服务触发提醒"]
    finally:
        started_stop = time.monotonic()
        await service.aclose(timeout=2.0)
        assert (time.monotonic() - started_stop) < 1.0
        assert service.is_running is False

    # SCH-002：aclose 后即便再有到期任务也不会再自动 tick
    clock["now"] = _sh(2026, 12, 5, 10, 5)
    store.add_job(
        chat_id="telegram:777",
        kind="notify",
        schedule_type="once",
        spec="2026-12-05 10:06",
        payload="停机后不应自动触发",
    )
    clock["now"] = _sh(2026, 12, 5, 10, 10)
    await asyncio.sleep(0.06)
    assert delivered == ["异步服务触发提醒"]


# 200 步固定种子独立影子模型差分测试：独立预言到期必触发集合、送达载荷与状态转移，严防空转假通过
async def test_scheduler_200_step_shadow_oracle_difftest(tmp_path: Path) -> None:
    rng = random.Random(2026120503)
    store_path = tmp_path / "state" / "schedules.json"
    clock = {"now": _sh(2026, 12, 5, 8, 0)}
    store = ScheduleStore(store_path, now_fn=lambda: clock["now"])

    # 独立影子模型：完整镜像每条任务的状态、下次时刻、幂等键与内存退避截止时刻
    oracle_jobs: dict[str, dict[str, object]] = {}
    oracle_backoff: dict[str, tuple[int, datetime]] = {}
    fired_slots: set[tuple[str, str]] = set()
    delivered_log: list[tuple[str, str]] = []
    busy_chats: set[str] = set()
    flaky_fail = {"on": False}
    sessions = ("telegram:1", "telegram:2")

    # 模拟通道投递：故障开关开启时抛错，成功时记录真实外发载荷
    def _deliver(chat_id: str, text: str) -> None:
        if flaky_fail["on"]:
            raise OSError("transient error")
        delivered_log.append((chat_id, text))

    # 模拟异步后台回合：故障开关开启时抛错，否则 50% 推送、50% 静默
    async def _run_bg(
        prompt: str,
        *,
        target_chat_id: str,
        deliver: object,
        purpose: str,
        skip_if_busy: bool,
    ) -> BackgroundTurnResult:
        del purpose, skip_if_busy
        assert callable(deliver)
        if flaky_fail["on"]:
            raise OSError("transient bg error")
        if rng.random() < 0.5:
            res = deliver(f"run-out:{prompt}")
            if asyncio.iscoroutine(res):
                await res
        return BackgroundTurnResult(
            purpose="scheduled_run",
            target_chat_id=target_chat_id,
            internal_reply="ok",
        )

    engine = SchedulerEngine(
        store=store,
        is_busy=lambda cid: cid in busy_chats,
        deliver=_deliver,
        append_proactive=lambda _c, _t, _ts: 1,
        run_background_turn=_run_bg,
        now_fn=lambda: clock["now"],
    )

    for step in range(200):
        action = rng.choices(
            ["add", "cancel", "advance_time", "tick", "toggle_busy", "reload"],
            weights=[22, 10, 24, 28, 8, 8],
            k=1,
        )[0]

        if action == "add":
            cid = rng.choice(sessions)
            kind = rng.choice(["notify", "run"])
            stype = rng.choice(["once", "daily", "weekly", "interval"])
            if stype == "once":
                target_dt = clock["now"] + timedelta(minutes=rng.randint(5, 180))
                spec = target_dt.strftime("%Y-%m-%d %H:%M")
            elif stype == "daily":
                spec = f"{rng.randint(0, 23):02d}:{rng.choice([0, 15, 30, 45]):02d}"
            elif stype == "weekly":
                wd = rng.choice(["mon", "tue", "wed", "thu", "fri", "sat", "sun"])
                spec = f"{wd} {rng.randint(0, 23):02d}:00"
            else:
                spec = f"{rng.choice([5, 15, 30, 60])}m"
            job = store.add_job(
                chat_id=cid,
                kind=kind,
                schedule_type=stype,
                spec=spec,
                payload=f"payload-{step}",
            )
            oracle_jobs[job.job_id] = {
                "chat_id": cid,
                "kind": kind,
                "schedule_type": stype,
                "spec": job.spec,
                "payload": job.payload,
                "next_run_at": datetime.fromisoformat(job.next_run_at),
                "status": "active",
                "last_fired_key": "",
            }

        elif action == "cancel":
            active = [j for j in store.list_jobs() if j.status == "active"]
            if active:
                victim = rng.choice(active)
                store.cancel_job(victim.job_id, chat_id=victim.chat_id)
                oracle_jobs[victim.job_id]["status"] = "cancelled"

        elif action == "advance_time":
            delta_mins = rng.choice([1, 5, 15, 60, 180, 1440, 4320])
            clock["now"] = clock["now"] + timedelta(minutes=delta_mins)

        elif action == "toggle_busy":
            cid = rng.choice(sessions)
            if cid in busy_chats:
                busy_chats.remove(cid)
            else:
                busy_chats.add(cid)

        elif action == "reload":
            # 模拟进程重启从磁盘恢复状态（磁盘状态零漂移，纯内存退避表随之清空）
            reloaded = ScheduleStore(store_path, now_fn=lambda: clock["now"])
            assert reloaded.list_jobs() == store.list_jobs()
            store = reloaded
            oracle_backoff.clear()
            engine = SchedulerEngine(
                store=store,
                is_busy=lambda cid: cid in busy_chats,
                deliver=_deliver,
                append_proactive=lambda _c, _t, _ts: 1,
                run_background_turn=_run_bg,
                now_fn=lambda: clock["now"],
            )

        else:
            flaky_fail["on"] = rng.random() < 0.25
            ref_now = clock["now"]
            # 影子模型独立清理已非活跃任务的退避表，并独立预言本次必被处理的所有到期任务集合
            active_ids = {jid for jid, oj in oracle_jobs.items() if oj["status"] == "active"}
            for stale in [k for k in oracle_backoff if k not in active_ids]:
                del oracle_backoff[stale]
            expected_actions: dict[str, str] = {}
            expected_notify_deliveries: list[tuple[str, str]] = []
            for jid, oj in sorted(
                oracle_jobs.items(),
                key=lambda item: (item[1]["next_run_at"].isoformat(), item[0]),  # type: ignore[union-attr]
            ):
                if oj["status"] != "active":
                    continue
                due_dt = oj["next_run_at"]
                assert isinstance(due_dt, datetime)
                if due_dt > ref_now or oj["last_fired_key"] == due_dt.isoformat():
                    continue
                bo = oracle_backoff.get(jid)
                if bo is not None and ref_now < bo[1]:
                    continue
                if oj["chat_id"] in busy_chats:
                    expected_actions[jid] = "deferred_busy"
                elif flaky_fail["on"]:
                    expected_actions[jid] = "failed"
                else:
                    expected_actions[jid] = "fired"
                    if oj["kind"] == "notify":
                        expected_payload = str(oj["payload"])
                        if ref_now - due_dt > timedelta(minutes=15):
                            expected_payload = (
                                f"[延迟触发，原定 {due_dt.strftime('%m-%d %H:%M')}] {expected_payload}"
                            )
                        expected_notify_deliveries.append((str(oj["chat_id"]), expected_payload))

            delivered_before = len(delivered_log)
            outcomes = await engine.tick()
            actual_actions = {o.job_id: o.action for o in outcomes}
            # 活性不变式：真实 tick 处理集合与每个动作必须与独立影子模型 100% 精确相等
            assert actual_actions == expected_actions

            new_deliveries = delivered_log[delivered_before:]
            notify_deliveries = [d for d in new_deliveries if not d[1].startswith("run-out:")]
            assert notify_deliveries == expected_notify_deliveries
            if flaky_fail["on"]:
                assert new_deliveries == []

            # 按影子模型推进状态并核对真实存储的每个字段
            for outcome in outcomes:
                oj = oracle_jobs[outcome.job_id]
                due_iso = oj["next_run_at"].isoformat()  # type: ignore[union-attr]
                job_after = store.get_job(outcome.job_id)
                if outcome.action == "fired":
                    slot = (outcome.job_id, due_iso)
                    assert slot not in fired_slots
                    fired_slots.add(slot)
                    oj["last_fired_key"] = due_iso
                    oracle_backoff.pop(outcome.job_id, None)
                    if oj["schedule_type"] == "once":
                        oj["status"] = "completed"
                        assert job_after.status == "completed"
                    else:
                        next_dt = compute_next_run_at(str(oj["schedule_type"]), str(oj["spec"]), after=ref_now)
                        assert next_dt > ref_now
                        oj["next_run_at"] = next_dt
                        assert job_after.next_run_at == next_dt.isoformat()
                elif outcome.action == "failed":
                    prev_f = oracle_backoff.get(outcome.job_id, (0, ref_now))[0]
                    f_cnt = prev_f + 1
                    delay = min(300.0, 10.0 * (1 << min(f_cnt - 1, 30)))
                    oracle_backoff[outcome.job_id] = (f_cnt, ref_now + timedelta(seconds=delay))
                    assert job_after.status == "active"
                    assert job_after.next_run_at == due_iso
                elif outcome.action == "deferred_busy":
                    assert job_after.status == "active"
                    assert job_after.next_run_at == due_iso

        # 每步核对全量状态集合与影子模型 100% 吻合
        actual_status = {j.job_id: j.status for j in store.list_jobs()}
        assert actual_status == {jid: oj["status"] for jid, oj in oracle_jobs.items()}

    # 覆盖活性门禁：200 步必须产生大量真实触发与外发，杜绝空转假绿
    assert len(fired_slots) >= 20
    assert len(delivered_log) >= 10


# 回归测试：SCH-001 严禁静默类型强转/非法版本/坏 UTF-8/UTC 归一化，退避防溢出与满盘保护，中途取消防误发，轮中忙让位保一次任务
async def test_scheduler_strict_disk_validation_backoff_overflow_midtick_cancel_and_busy_push(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store_path = tmp_path / "state" / "schedules.json"
    store_path.parent.mkdir(parents=True, exist_ok=True)

    # 1) SCH-001 严禁非字符串静默强转、非法可选时间戳、非法 version 与非 UTF-8 原始异常泄漏
    bad_payloads: list[object] = [
        {"version": 99, "jobs": []},
        {"version": True, "jobs": []},
        {"version": "1", "jobs": []},
        {
            "version": 1,
            "jobs": [
                {
                    "job_id": True,
                    "chat_id": "tg:1",
                    "kind": "notify",
                    "schedule_type": "daily",
                    "spec": "09:00",
                    "payload": "hi",
                    "next_run_at": "2026-12-05T09:00:00+08:00",
                    "status": "active",
                    "created_at": "2026-12-05T08:00:00+08:00",
                }
            ],
        },
        {
            "version": 1,
            "jobs": [
                {
                    "job_id": "job-1",
                    "chat_id": 777,
                    "kind": "notify",
                    "schedule_type": "interval",
                    "spec": 30,
                    "payload": ["bad"],
                    "next_run_at": "2026-12-05T09:00:00+08:00",
                    "status": "active",
                    "created_at": "2026-12-05T08:00:00+08:00",
                }
            ],
        },
        {
            "version": 1,
            "jobs": [
                {
                    "job_id": "job-2",
                    "chat_id": "tg:1",
                    "kind": "notify",
                    "schedule_type": "daily",
                    "spec": "09:00",
                    "payload": "hi",
                    "next_run_at": "2026-12-05T09:00:00+08:00",
                    "status": "active",
                    "created_at": "2026-12-05T08:00:00+08:00",
                    "last_fired_at": "not-a-timestamp",
                }
            ],
        },
        {
            "version": 1,
            "jobs": [
                {
                    "job_id": "job-3",
                    "chat_id": "tg:1",
                    "kind": "notify",
                    "schedule_type": "daily",
                    "spec": "09:00",
                    "payload": "hi",
                    "next_run_at": "2026-12-05T09:00:00+08:00",
                    "status": "active",
                    "created_at": "2026-12-05T08:00:00+08:00",
                    "last_error": {"secret": True},
                }
            ],
        },
    ]
    for bad in bad_payloads:
        store_path.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(ScheduleStoreError):
            ScheduleStore(store_path)

    # 非法 UTF-8 字节也必须收敛为 ScheduleStoreError
    store_path.write_bytes(b"\xff\xfe\xfd")
    with pytest.raises(ScheduleStoreError, match="无法读取调度文件"):
        ScheduleStore(store_path)

    # 磁盘中合法的 UTC Z 时间戳加载后自动归一化为 +08:00，保证排序、展示与幂等键完全一致
    store_path.write_text(
        json.dumps(
            {
                "version": 1,
                "jobs": [
                    {
                        "job_id": "job-utc",
                        "chat_id": "tg:1",
                        "kind": "notify",
                        "schedule_type": "daily",
                        "spec": "9:00",
                        "payload": "UTC 转北京时间",
                        "next_run_at": "2026-12-05T02:00:00Z",
                        "status": "active",
                        "created_at": "2026-12-05T00:00:00Z",
                        "last_fired_key": "2026-12-04T02:00:00Z",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    norm_store = ScheduleStore(store_path)
    norm_job = norm_store.get_job("job-utc")
    assert norm_job.next_run_at == "2026-12-05T10:00:00+08:00"
    assert norm_job.spec == "09:00"
    assert norm_job.last_fired_key == "2026-12-04T10:00:00+08:00"
    assert "2026-12-05 10:00" in format_jobs_list([norm_job])
    # compute_next_run_at 拒绝 once
    with pytest.raises(ValueError, match="仅支持周期类型"):
        compute_next_run_at("once", "2026-12-05T10:00:00+08:00", after=_sh(2026, 12, 5, 9, 0))

    # 2) 连续 1050 次失败绝不 OverflowError；取消后 _retry_state 自动清理；满盘写错误仍记录退避防轰炸
    clock = {"now": _sh(2026, 12, 5, 10, 0)}
    s2_path = tmp_path / "state" / "s2.json"
    s2 = ScheduleStore(s2_path, now_fn=lambda: clock["now"])
    job_bo = s2.add_job(chat_id="tg:1", kind="notify", schedule_type="once", spec="2026-12-05 10:01", payload="退避测试")
    eng = SchedulerEngine(
        store=s2,
        is_busy=lambda _c: False,
        deliver=lambda _c, _t: (_ for _ in ()).throw(OSError("proxy http://alice:secret@127.0.0.1:7890 failed")),
        append_proactive=lambda _c, _t, _ts: 1,
        run_background_turn=lambda *a, **k: BackgroundTurnResult(purpose="scheduled_run", target_chat_id="tg:1", internal_reply=""),
        now_fn=lambda: clock["now"],
        retry_base_seconds=1.0,
        retry_max_seconds=5.0,
    )
    for _ in range(1050):
        eng._record_backoff(job_bo.job_id, clock["now"])
    assert eng._retry_state[job_bo.job_id][0] == 1050
    eng._clear_backoff(job_bo.job_id)

    # 模拟写盘满盘：deliver 失败且 record_error 抛 OSError 时，仍写退避且脱敏 URL 账密
    clock["now"] = _sh(2026, 12, 5, 10, 2)
    monkeypatch.setattr(
        "personal_assistant.assistant.schedule_store.atomic_write_text",
        lambda _p, _t: (_ for _ in ()).throw(OSError("No space left on device")),
    )
    out_fail = await eng.tick()
    assert len(out_fail) == 1 and out_fail[0].action == "failed"
    assert "alice:secret" not in out_fail[0].detail
    assert await eng.tick() == []  # 已进入退避冷却，绝不紧循环重撞
    monkeypatch.undo()

    # 取消失败任务后下次 tick 自动清理 _retry_state 零泄漏
    s2.cancel_job(job_bo.job_id, chat_id="tg:1")
    await eng.tick()
    assert job_bo.job_id not in eng._retry_state

    # 3) 中途取消防误发（Blocker 3）+ 轮中忙让位保 once run 任务（Nit 4）
    s3 = ScheduleStore(tmp_path / "state" / "s3.json", now_fn=lambda: _sh(2026, 12, 5, 10, 0))
    job_a = s3.add_job(chat_id="tg:1", kind="run", schedule_type="once", spec="2026-12-05 10:01", payload="先跑的任务A")
    job_b = s3.add_job(chat_id="tg:1", kind="notify", schedule_type="once", spec="2026-12-05 10:02", payload="中途会被取消的B")
    job_busy_once = s3.add_job(chat_id="tg:1", kind="run", schedule_type="once", spec="2026-12-05 10:03", payload="轮中让位任务C")
    delivered_s3: list[str] = []

    # 模拟任务 A 执行期间用户取消了排在后面的任务 B；任务 C 则模拟轮中推送遇到用户变忙而让位
    def _run_mid_cancel(prompt: str, **kwargs: object) -> BackgroundTurnResult:
        cid = str(kwargs["target_chat_id"])
        if prompt == "先跑的任务A":
            s3.cancel_job(job_b.job_id, chat_id="tg:1")
            return BackgroundTurnResult(purpose="scheduled_run", target_chat_id=cid, internal_reply="ok")
        return BackgroundTurnResult(
            purpose="scheduled_run",
            target_chat_id=cid,
            internal_reply="让位",
            busy_deferred_push=True,
        )

    eng3 = SchedulerEngine(
        store=s3,
        is_busy=lambda _c: False,
        deliver=lambda _c, t: delivered_s3.append(t),
        append_proactive=lambda _c, _t, _ts: 1,
        run_background_turn=_run_mid_cancel,
        now_fn=lambda: _sh(2026, 12, 5, 10, 5),
    )
    outs3 = {o.job_id: o.action for o in await eng3.tick()}
    assert outs3[job_a.job_id] == "fired"
    assert job_b.job_id not in outs3
    assert delivered_s3 == []
    assert s3.get_job(job_b.job_id).status == "cancelled"
    # 轮中推送让位的 once run 任务保持 active 并返回 deferred_busy，绝不静默丢弃
    assert outs3[job_busy_once.job_id] == "deferred_busy"
    assert s3.get_job(job_busy_once.job_id).status == "active"


# 端到端集成测试：AssistantApp 前台聊天调用定时工具 + create_scheduler_engine 触发 notify/run 并隔离会话
async def test_assistant_app_scheduler_chat_and_engine_e2e(tmp_path: Path) -> None:
    from collections.abc import AsyncIterator
    from datetime import date

    from personal_assistant.ai import (
        AssistantMessage,
        AssistantMessageEvent,
        Context,
        StreamDone,
        StreamOptions,
        StreamStart,
        TextBlock,
        TextDelta,
        TextEnd,
        TextStart,
        TokenUsage,
        ToolCall,
        ToolCallEnd,
        ToolCallStart,
    )
    from personal_assistant.assistant.app import AssistantApp

    # 脚本化异步假模型：依次驱动前台建任务/查任务与后台 run 回合推送消息
    class _AppScriptedLLM:
        last_usage: TokenUsage | None = None

        # 初始化预设回复序列
        def __init__(self, turns: list[tuple[str, list[ToolCall]]]) -> None:
            self._turns = list(turns)

        # 按序异步返回流式工具调用或文本回复
        async def stream(
            self,
            context: Context,
            options: StreamOptions | None = None,
        ) -> AsyncIterator[AssistantMessageEvent]:
            del context, options
            text, calls = self._turns.pop(0) if self._turns else ("好的", [])
            yield StreamStart()
            if text:
                yield TextStart(content_index=0)
                yield TextDelta(content_index=0, text=text)
                yield TextEnd(content_index=0, text=text)
            for idx, call in enumerate(calls):
                yield ToolCallStart(content_index=idx, call_id=call.id, name=call.name)
                yield ToolCallEnd(content_index=idx, tool_call=call)
            blocks = ([TextBlock(text=text)] if text else []) + list(calls)
            yield StreamDone(
                message=AssistantMessage(blocks=tuple(blocks)),
                reason="toolUse" if calls else "stop",
                usage=TokenUsage(prompt_tokens=80, completion_tokens=20),
            )

        # 异步完整回复占位
        async def complete(
            self,
            context: Context,
            options: StreamOptions | None = None,
        ) -> AssistantMessage:
            del context, options
            return AssistantMessage.from_text("好的", stop_reason="stop")

        # 异步关闭假模型（无资源可释放）
        async def aclose(self) -> None:
            return None

    repo_root = Path(__file__).resolve().parent.parent
    llm = _AppScriptedLLM(
        [
            # 第 1 轮前台对话：创建一个 notify 和一个 run，同时验证试图伪造 chat_id 被 schema 拒绝
            (
                "",
                [
                    ToolCall(
                        id="s1",
                        name="schedule_job",
                        arguments=json.dumps(
                            {
                                "kind": "notify",
                                "schedule_type": "once",
                                "spec": "2026-12-05 15:00",
                                "payload": "下午三点开会",
                            }
                        ),
                    ),
                    ToolCall(
                        id="s2",
                        name="schedule_job",
                        arguments=json.dumps(
                            {
                                "kind": "run",
                                "schedule_type": "daily",
                                "spec": "15:00",
                                "payload": "检查进度并汇报",
                            }
                        ),
                    ),
                    ToolCall(
                        id="s3",
                        name="schedule_job",
                        arguments=json.dumps(
                            {
                                "kind": "notify",
                                "schedule_type": "daily",
                                "spec": "09:00",
                                "payload": "跨会话越权尝试",
                                "chat_id": "tg:victim",
                            }
                        ),
                    ),
                ],
            ),
            ("", [ToolCall(id="s4", name="list_jobs", arguments="{}")]),
            ("已经帮你安排好两个定时任务。", []),
            # 后台 run 回合：尝试调 schedule_job 应被剥离拦截，正常调用 push_message 送达
            (
                "",
                [
                    ToolCall(
                        id="bg1",
                        name="schedule_job",
                        arguments=json.dumps(
                            {
                                "kind": "notify",
                                "schedule_type": "daily",
                                "spec": "07:00",
                                "payload": "后台非法建任务",
                            }
                        ),
                    ),
                    ToolCall(
                        id="bg2",
                        name="push_message",
                        arguments=json.dumps({"text": "今日后台巡检一切正常"}),
                    ),
                ],
            ),
            ("后台完成", []),
        ]
    )

    app = await AssistantApp.create(
        data_root=tmp_path / "data",
        config_path=repo_root / "config" / "tools.json",
        project_root=repo_root,
        llm=llm,
        auto_consolidate=False,
        auto_compact=False,
        today_fn=lambda: date(2026, 12, 5),
    )
    try:
        # 系统提示词自动包含 schedule_job 指引
        assert "schedule_job" in app.build_system_prompt(app.tools)
        res = await app.chat("帮我定两个下午三点的提醒和任务", chat_id="tg:777")
        assert res["reply"] == "已经帮你安排好两个定时任务。"
        # 伪造 chat_id 的工具调用被参数白名单拒绝
        forge_step = next(tc for tc in res["tool_calls"] if tc["call_id"] == "s3")
        assert forge_step["is_error"] is True
        assert (await app.status())["scheduled_jobs"] == 2
        jobs = app.schedule_store.list_jobs(chat_id="tg:777", active_only=True)
        assert len(jobs) == 2

        delivered: list[tuple[str, str]] = []
        engine = app.create_scheduler_engine(
            deliver=lambda cid, text: delivered.append((cid, text)),
            now_fn=lambda: _sh(2026, 12, 5, 15, 0),
        )
        outcomes = await engine.tick()
        assert len(outcomes) == 2
        assert all(o.action == "fired" for o in outcomes)
        assert ("tg:777", "下午三点开会") in delivered
        assert ("tg:777", "今日后台巡检一切正常") in delivered

        # 两条推送均作为 source='proactive' 投影到 tg:777 会话历史
        proactive_msgs = [m for m in await app.state.active_messages("tg:777") if m["source"] == "proactive"]
        assert {m["content"] for m in proactive_msgs} == {"下午三点开会", "今日后台巡检一切正常"}

        # once 完成、daily 留存并推到明天，且后台未能非法建新任务
        assert (await app.status())["scheduled_jobs"] == 1
        remaining = app.schedule_store.list_jobs(chat_id="tg:777", active_only=True)
        assert len(remaining) == 1
        assert remaining[0].kind == "run"
        assert remaining[0].next_run_at == "2026-12-06T15:00:00+08:00"

        # 并发取消保护：若 once 任务在执行中途被用户取消，mark_fired(completed=True) 不得覆盖为 completed
        mid_job = app.schedule_store.add_job(
            chat_id="tg:777",
            kind="notify",
            schedule_type="once",
            spec="2026-12-05 16:00",
            payload="中途被取消的任务",
            now=_sh(2026, 12, 5, 15, 0),
        )
        app.schedule_store.cancel_job(mid_job.job_id, chat_id="tg:777")
        after_mark = app.schedule_store.mark_fired(
            mid_job.job_id,
            fired_key=mid_job.next_run_at,
            fired_at=_sh(2026, 12, 5, 16, 0).isoformat(),
            completed=True,
        )
        assert after_mark.status == "cancelled"

        # 停机中止幂等性：run 任务若未推送前被中止则保持 active 留待重跑；若已推送后再中止则标记已触发防重启重复发送
        abort_zero_job = app.schedule_store.add_job(
            chat_id="tg:777",
            kind="run",
            schedule_type="once",
            spec="2026-12-05 16:30",
            payload="未推送前中止",
            now=_sh(2026, 12, 5, 15, 0),
        )
        abort_after_push_job = app.schedule_store.add_job(
            chat_id="tg:777",
            kind="run",
            schedule_type="once",
            spec="2026-12-05 16:30",
            payload="已推送后中止",
            now=_sh(2026, 12, 5, 15, 0),
        )

        # 按任务提示区分“推送前中止”与“已推送后中止”两种结果
        def _fake_abort_bg(prompt: str, **kwargs: object) -> BackgroundTurnResult:
            cid = str(kwargs["target_chat_id"])
            if "未推送前" in prompt:
                return BackgroundTurnResult(
                    purpose="scheduled_run",
                    target_chat_id=cid,
                    internal_reply="",
                    aborted=True,
                    abort_reason="停机中止",
                )
            return BackgroundTurnResult(
                purpose="scheduled_run",
                target_chat_id=cid,
                internal_reply="",
                pushed_messages=(PushedMessage(text="已送达", message_id=99, created_at="2026-12-05T16:30:00+08:00"),),
                aborted=True,
                abort_reason="停机中止",
            )

        abort_engine = SchedulerEngine(
            store=app.schedule_store,
            is_busy=lambda _cid: False,
            deliver=lambda _cid, _t: None,
            append_proactive=lambda _c, _t, _ts: 1,
            run_background_turn=_fake_abort_bg,
            chat_id="tg:777",
            now_fn=lambda: _sh(2026, 12, 5, 16, 30),
        )
        abort_outcomes = {o.job_id: o.action for o in await abort_engine.tick()}
        assert abort_outcomes[abort_zero_job.job_id] == "aborted"
        assert app.schedule_store.get_job(abort_zero_job.job_id).status == "active"
        assert abort_outcomes[abort_after_push_job.job_id] == "fired"
        assert app.schedule_store.get_job(abort_after_push_job.job_id).status == "completed"
    finally:
        await app.aclose()


# 验证停机/重启后 notify 提醒超过 15 分钟自动附带 [延迟触发，原定 MM-DD HH:MM] 标注（15 分钟内不加前缀）
async def test_scheduler_delayed_notify_annotation_boundary_and_chat_filter(tmp_path: Path) -> None:
    from personal_assistant.assistant.scheduler import format_notify_payload

    due_at = _sh(2026, 12, 5, 9, 0)
    assert format_notify_payload("喝水", due_dt=due_at, ref_now=_sh(2026, 12, 5, 9, 15, 0)) == "喝水"
    assert (
        format_notify_payload("喝水", due_dt=due_at, ref_now=_sh(2026, 12, 5, 9, 15, 1))
        == "[延迟触发，原定 12-05 09:00] 喝水"
    )

    clock = {"now": _sh(2026, 12, 5, 8, 0)}
    store = ScheduleStore(tmp_path / "state" / "schedules.json", now_fn=lambda: clock["now"])
    job_ontime = store.add_job(
        chat_id="web",
        kind="notify",
        schedule_type="once",
        spec="2026-12-05 09:00",
        payload="交周报",
    )
    job_delayed = store.add_job(
        chat_id="web-abc1",
        kind="notify",
        schedule_type="once",
        spec="2026-12-05 08:30",
        payload="晨会提醒",
    )
    job_foreign = store.add_job(
        chat_id="telegram:999",
        kind="notify",
        schedule_type="once",
        spec="2026-12-05 08:30",
        payload="陌生外部会话",
    )

    delivered: list[tuple[str, str]] = []
    projected: list[tuple[str, str]] = []
    engine = SchedulerEngine(
        store=store,
        is_busy=lambda _cid: False,
        deliver=lambda cid, text: delivered.append((cid, text)),
        append_proactive=lambda cid, text, _ts: projected.append((cid, text)) or len(projected),
        run_background_turn=lambda *a, **kw: BackgroundTurnResult(
            purpose="scheduled_run", target_chat_id="web", internal_reply=""
        ),
        chat_filter=lambda cid: cid in {"web", "default"} or cid.startswith("web-"),
        now_fn=lambda: clock["now"],
    )

    # 停机至 09:10 恢复：09:00 任务延迟 10 分钟不加前缀，08:30 任务延迟 40 分钟带原定时间标注，陌生 telegram:999 被过滤
    clock["now"] = _sh(2026, 12, 5, 9, 10)
    outcomes = await engine.tick()
    assert {o.job_id for o in outcomes} == {job_ontime.job_id, job_delayed.job_id}
    assert ("web", "交周报") in delivered
    assert ("web-abc1", "[延迟触发，原定 12-05 08:30] 晨会提醒") in delivered
    assert delivered == projected
    assert store.get_job(job_foreign.job_id).status == "active"


# 回归测试：外部投递成功后若 append_proactive（SQLite 锁）或 mark_fired（磁盘满）失败，绝不崩溃且恢复后零重复推送
async def test_scheduler_post_delivery_append_proactive_and_mark_fired_idempotency(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sqlite3

    clock = {"now": _sh(2026, 12, 6, 10, 0)}
    store = ScheduleStore(tmp_path / "state" / "schedules.json", now_fn=lambda: clock["now"])
    job_db_fail = store.add_job(
        chat_id="telegram:777",
        kind="notify",
        schedule_type="once",
        spec="2026-12-06 10:05",
        payload="SQLite 锁测试提醒",
    )
    job_disk_fail = store.add_job(
        chat_id="telegram:777",
        kind="notify",
        schedule_type="once",
        spec="2026-12-06 10:10",
        payload="磁盘满测试提醒",
    )

    deliveries: list[tuple[str, str]] = []
    projections: list[tuple[str, str]] = []
    fail_db = {"on": True}
    fail_mark = {"on": False}

    # 模拟偶发 SQLite 锁失败的主动消息落库
    def _append_proactive(cid: str, text: str, _ts: str) -> int:
        if fail_db["on"]:
            raise sqlite3.OperationalError("database is locked sk-secret-db")
        projections.append((cid, text))
        return len(projections)

    real_mark_fired = store.mark_fired

    # 模拟偶发磁盘满导致的 mark_fired 失败
    def _flaky_mark_fired(*args: object, **kwargs: object) -> object:
        if fail_mark["on"]:
            raise OSError("No space left on device sk-secret-disk")
        return real_mark_fired(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(store, "mark_fired", _flaky_mark_fired)
    engine = SchedulerEngine(
        store=store,
        is_busy=lambda _cid: False,
        deliver=lambda cid, text: deliveries.append((cid, text)),
        append_proactive=_append_proactive,
        run_background_turn=lambda *a, **kw: BackgroundTurnResult(
            purpose="scheduled_run", target_chat_id="telegram:777", internal_reply=""
        ),
        now_fn=lambda: clock["now"],
        retry_base_seconds=5.0,
        retry_max_seconds=30.0,
    )

    # 1) 场景 A：deliver 成功但 append_proactive 抛 OperationalError -> 退避 + 脱敏 last_error，恢复后零重复 deliver 且补齐投影
    clock["now"] = _sh(2026, 12, 6, 10, 5)
    out1 = await engine.tick()
    assert len(out1) == 1 and out1[0].action == "failed"
    assert deliveries == [("telegram:777", "SQLite 锁测试提醒")]
    assert projections == []
    assert "sk-secret-db" not in store.get_job(job_db_fail.job_id).last_error
    # 退避期内跳过
    clock["now"] = _sh(2026, 12, 6, 10, 5, 2)
    assert await engine.tick() == []
    # SQLite 恢复后重试：绝不二次 deliver，仅补齐 append_proactive + mark_fired
    fail_db["on"] = False
    clock["now"] = _sh(2026, 12, 6, 10, 5, 6)
    out2 = await engine.tick()
    assert len(out2) == 1 and out2[0].action == "fired"
    assert deliveries == [("telegram:777", "SQLite 锁测试提醒")]
    assert projections == [("telegram:777", "SQLite 锁测试提醒")]
    assert store.get_job(job_db_fail.job_id).status == "completed"

    # 2) 场景 B：deliver 与 append_proactive 均成功但 store.mark_fired 抛 OSError -> 退避，恢复后零重复 deliver 且零重复投影
    fail_mark["on"] = True
    clock["now"] = _sh(2026, 12, 6, 10, 10)
    out3 = await engine.tick()
    assert len(out3) == 1 and out3[0].action == "failed"
    assert len(deliveries) == 2 and len(projections) == 2
    assert "sk-secret-disk" not in out3[0].detail
    # 磁盘恢复后重试：既不二次 deliver 也不二次 append_proactive，仅补齐 mark_fired
    fail_mark["on"] = False
    clock["now"] = _sh(2026, 12, 6, 10, 10, 6)
    out4 = await engine.tick()
    assert len(out4) == 1 and out4[0].action == "fired"
    assert len(deliveries) == 2 and len(projections) == 2
    assert store.get_job(job_disk_fail.job_id).status == "completed"

    # 3) 场景 C：chat_filter 临时排除已投递待 mark_fired 的会话时，绝不得误剪枝 _delivered_slots 导致恢复后重复推送
    job_toggle = store.add_job(
        chat_id="telegram:777",
        kind="notify",
        schedule_type="once",
        spec="2026-12-06 10:20",
        payload="离线切换防重推提醒",
    )
    tg_online = {"on": True}
    deliveries_c: list[tuple[str, str]] = []
    fail_mark["on"] = True
    engine_c = SchedulerEngine(
        store=store,
        is_busy=lambda _cid: False,
        deliver=lambda cid, text: deliveries_c.append((cid, text)),
        append_proactive=lambda _c, _t, _ts: 1,
        run_background_turn=lambda *a, **kw: BackgroundTurnResult(
            purpose="scheduled_run", target_chat_id="telegram:777", internal_reply=""
        ),
        chat_filter=lambda cid: tg_online["on"] or cid == "web",
        now_fn=lambda: clock["now"],
        retry_base_seconds=5.0,
        retry_max_seconds=30.0,
    )
    clock["now"] = _sh(2026, 12, 6, 10, 20)
    assert (await engine_c.tick())[0].action == "failed"
    assert deliveries_c == [("telegram:777", "离线切换防重推提醒")]
    # Telegram 暂时离线 1 个 tick：_delivered_slots 必须保留（仅剪枝真正非 active 任务）
    tg_online["on"] = False
    clock["now"] = _sh(2026, 12, 6, 10, 20, 2)
    assert await engine_c.tick() == []
    assert job_toggle.job_id in engine_c._delivered_slots
    # Telegram 与磁盘同时恢复：跳过二次 deliver，直接 mark_fired 完成
    tg_online["on"] = True
    fail_mark["on"] = False
    clock["now"] = _sh(2026, 12, 6, 10, 20, 6)
    out_c = await engine_c.tick()
    assert len(out_c) == 1 and out_c[0].action == "fired"
    assert deliveries_c == [("telegram:777", "离线切换防重推提醒")]
    assert store.get_job(job_toggle.job_id).status == "completed"

    # 4) 场景 D：run 任务第 1 条 push 已外发但第 2 条遇到 busy_deferred_push（且 pushed_messages 为空），必须直接提交防重推
    job_busy_after_push = store.add_job(
        chat_id="telegram:777",
        kind="run",
        schedule_type="once",
        spec="2026-12-06 10:30",
        payload="已外发后忙让位防重推",
    )
    run_deliveries: list[str] = []

    # 模拟第 1 条 push 真实送达后落库失败且第 2 条撞忙返回 busy_deferred_push=True
    async def _bg_push_then_busy(prompt: str, **kwargs: object) -> BackgroundTurnResult:
        del prompt
        deliver_fn = kwargs["deliver"]
        assert callable(deliver_fn)
        res = deliver_fn("首次真实外发内容")
        if asyncio.iscoroutine(res):
            await res
        return BackgroundTurnResult(
            purpose="scheduled_run",
            target_chat_id=str(kwargs["target_chat_id"]),
            internal_reply="partial",
            pushed_messages=(),
            busy_deferred_push=True,
        )

    engine_d = SchedulerEngine(
        store=store,
        is_busy=lambda _cid: False,
        deliver=lambda _c, text: run_deliveries.append(text),
        append_proactive=lambda _c, _t, _ts: 1,
        run_background_turn=_bg_push_then_busy,
        now_fn=lambda: clock["now"],
    )
    clock["now"] = _sh(2026, 12, 6, 10, 30)
    out_d = await engine_d.tick()
    assert len(out_d) == 1 and out_d[0].action == "fired"
    assert store.get_job(job_busy_after_push.job_id).status == "completed"
    assert await engine_d.tick() == []
    assert run_deliveries == ["首次真实外发内容"]
