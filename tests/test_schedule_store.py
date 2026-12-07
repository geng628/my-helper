"""单线程无锁持久化定时任务存储（schedule_store.py）独立单元测试：SCH-001 损坏 fail-loud、SCH-002 候选提交回滚与规则计算。"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from personal_assistant.assistant.schedule_store import (
    ScheduleStore,
    ScheduleStoreError,
    compute_next_run_at,
    format_jobs_list,
    normalize_schedule_spec,
)
from personal_assistant.shared.primitives import SHANGHAI_TZ


# 构造北京时间固定测试时刻辅助函数
def _sh(year: int, month: int, day: int, hour: int, minute: int, second: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, second, tzinfo=SHANGHAI_TZ)


# 验证四种调度规格归一化、边界拒绝与下一次触发时间精确计算（含跨天、跨周、停机非雪崩跳跃）
def test_schedule_store_spec_normalization_and_next_run() -> None:
    now = _sh(2026, 12, 5, 10, 0)  # 周六

    spec_once, next_once = normalize_schedule_spec("once", "2026-12-05 15:30", now=now)
    assert spec_once == "2026-12-05T15:30:00+08:00"
    assert next_once == _sh(2026, 12, 5, 15, 30)
    with pytest.raises(ValueError, match="未来"):
        normalize_schedule_spec("once", "2026-12-05 09:00", now=now)

    spec_daily, next_daily = normalize_schedule_spec("daily", "21:30", now=now)
    assert spec_daily == "21:30" and next_daily == _sh(2026, 12, 5, 21, 30)
    assert compute_next_run_at("daily", "09:00", after=_sh(2026, 12, 9, 11, 0)) == _sh(2026, 12, 10, 9, 0)

    spec_weekly, next_weekly = normalize_schedule_spec("weekly", "周五 17:00", now=now)
    assert spec_weekly == "fri 17:00" and next_weekly == _sh(2026, 12, 11, 17, 0)

    spec_iv, next_iv = normalize_schedule_spec("interval", "2h", now=now)
    assert spec_iv == "120m" and next_iv == _sh(2026, 12, 5, 12, 0)
    with pytest.raises(ValueError, match="间隔"):
        normalize_schedule_spec("interval", "1m", now=now)


# 验证无锁 ScheduleStore CRUD、归属权校验、脱敏记错、活跃上限、SCH-001 损坏 fail-loud 与 SCH-002 候选提交回滚
def test_schedule_store_lockless_crud_fail_loud_and_candidate_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import personal_assistant.assistant.schedule_store as store_mod

    store_path = tmp_path / "state" / "schedules.json"
    now = _sh(2026, 12, 5, 10, 0)
    store = ScheduleStore(store_path, now_fn=lambda: now, max_active_jobs=2)
    assert not hasattr(store, "_lock")
    assert store.list_jobs() == []

    job1 = store.add_job(
        chat_id="web",
        kind="notify",
        schedule_type="once",
        spec="2026-12-05 15:00",
        payload="下午三点开会",
    )
    job2 = store.add_job(
        chat_id="web",
        kind="run",
        schedule_type="daily",
        spec="09:00",
        payload="汇总待办",
    )
    assert store.get_job(job1.job_id) == job1
    with pytest.raises(ValueError, match="上限"):
        store.add_job(
            chat_id="web",
            kind="notify",
            schedule_type="daily",
            spec="12:00",
            payload="超出上限",
        )

    # 脱敏记录失败原因，绝不泄漏 API Key 明文
    errored = store.record_error(job2.job_id, "HTTP 500 with sk-proj-SECRET1234567890")
    assert "sk-proj-SECRET" not in errored.last_error
    assert "sk-***" in errored.last_error

    # mark_fired 清空 last_error 并单调推进触发键与完成态
    fired = store.mark_fired(
        job1.job_id,
        fired_key="2026-12-05T15:00:00+08:00",
        fired_at="2026-12-05T15:00:02+08:00",
        completed=True,
    )
    assert fired.status == "completed" and fired.last_error == ""
    assert "汇总待办" in format_jobs_list(store.list_jobs())

    # 跨会话取消必须被拒；归属会话可正常取消
    with pytest.raises(ValueError, match="无权"):
        store.cancel_job(job2.job_id, chat_id="other-chat")
    cancelled = store.cancel_job(job2.job_id, chat_id="web")
    assert cancelled.status == "cancelled"

    # 重启加载与磁盘写失败回滚（SCH-002）
    reloaded = ScheduleStore(store_path, now_fn=lambda: now)
    assert len(reloaded.list_jobs()) == 2
    monkeypatch.setattr(
        store_mod,
        "atomic_write_text",
        lambda _p, _t: (_ for _ in ()).throw(OSError("disk full")),
    )
    with pytest.raises(OSError, match="disk full"):
        reloaded.add_job(
            chat_id="web",
            kind="notify",
            schedule_type="daily",
            spec="08:00",
            payload="满盘不应留在内存",
        )
    assert len(reloaded.list_jobs()) == 2
    monkeypatch.undo()

    # SCH-001 损坏文件 fail-loud
    for bad_name, content in (
        ("bad_json.json", "{broken"),
        ("bad_root.json", "[]"),
        ("bad_ver.json", json.dumps({"version": 2, "jobs": []})),
    ):
        bad_path = tmp_path / bad_name
        bad_path.write_text(content, encoding="utf-8")
        with pytest.raises(ScheduleStoreError):
            ScheduleStore(bad_path, now_fn=lambda: now)
