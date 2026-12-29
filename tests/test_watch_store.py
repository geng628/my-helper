"""统一观察事件存储、透明 Markdown 状态工作区与 200 步影子模型差分测试（PRO-002 / PRO-004 / PRO-005 / PRO-006）。"""
from __future__ import annotations

import json
import random
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest

from personal_assistant.assistant.watch_store import (
    InboxItemDraft,
    WatchEventDraft,
    WatchStore,
    WatchStoreError,
)
from personal_assistant.shared.primitives import SHANGHAI_TZ


# 构造北京时间固定测试时刻辅助函数
def _sh(year: int, month: int, day: int, hour: int, minute: int, second: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, second, tzinfo=SHANGHAI_TZ)


# 验证透明 Markdown 工作区初始化（不覆盖用户改动）、WATCH 过期归档、inbox 追加与超期清理及按日值班日志
def test_watch_workspace_markdown_lifecycle_archive_inbox_and_log(tmp_path: Path) -> None:
    now = _sh(2026, 12, 5, 10, 30)
    store = WatchStore(tmp_path / "data", now_fn=lambda: now)
    assert not hasattr(store, "_lock")
    store.ensure_workspace()

    assert store.watch_file.is_file()
    assert store.inbox_file.is_file()
    assert store.notes_file.is_file()
    assert store.sources_dir.is_dir()

    # 用户编辑 WATCH.md（含带过期日期的标题与代码块示例）后再次 ensure_workspace 绝不覆盖
    store.watch_file.write_text(
        "# 嘱托清单\n"
        "## Q4 重点跟踪 (until: 2026-12-01)\n"
        "```markdown\n"
        "- 代码块示例不该被归档 (until: 2026-12-01)\n"
        "```\n"
        "- 过期嘱托：提醒看 12 月 1 日会议 (until: 2026-12-01)\n"
        "- 当天有效：确认 12 月 5 日提交 (until: 2026-12-05)\n"
        "- 长期有效：关注 Rust 异步生态更新 (until: 2026-12-31)\n"
        "- 无截止日期常驻关注\n",
        encoding="utf-8",
    )
    store.ensure_workspace()
    assert "Rust 异步生态" in store.read_watch_instructions()

    # 过期归档：仅严格早于 today 的列表项被移入 archive/2026-12.md，标题、代码块示例与未过期项均保留
    archived = store.archive_expired_watches(today=date(2026, 12, 5))
    assert archived == 1
    watch_after = store.read_watch_instructions()
    assert "## Q4 重点跟踪 (until: 2026-12-01)" in watch_after
    assert "代码块示例不该被归档" in watch_after
    assert "12 月 1 日会议" not in watch_after
    assert "12 月 5 日提交" in watch_after
    assert "Rust 异步生态" in watch_after
    archive_text = (store.archive_dir / "2026-12.md").read_text(encoding="utf-8")
    assert "12 月 1 日会议" in archive_text
    assert store.archive_expired_watches(today=date(2026, 12, 5)) == 0

    # inbox 追加与 14 天保留期自动清理
    store.append_inbox("旧条目", detail="15 天前", source="rss:hn", now=_sh(2026, 11, 20, 9, 0))
    store.append_inbox("边界条目", detail="14 天前", source="rss:hn", now=_sh(2026, 11, 21, 9, 0))
    store.append_inbox(
        "今日条目",
        detail="值得晚点看",
        source="rss:hn",
        url="https://example.com/post",
        now=now,
    )
    removed = store.prune_expired_inbox(today=date(2026, 12, 5))
    assert removed == 1
    inbox_text = store.read_inbox()
    assert "旧条目" not in inbox_text
    assert "边界条目" in inbox_text
    assert "今日条目" in inbox_text
    assert "https://example.com/post" in inbox_text

    # 值班日志追加与读取
    log_path = store.append_log("evt-000001 -> inbox（命中待看规则）", now=now)
    assert log_path == store.log_dir / "2026-12-05.md"
    assert "evt-000001 -> inbox" in store.read_day_log(date(2026, 12, 5))
    assert store.read_notes().startswith("# 值班便签")


# 验证 PRO-004 去重/状态抑制、历史发布日期不反复重发、游标单调推进、fail-loud 损坏拒绝与候选提交回滚
def test_watch_store_dedupe_state_fail_loud_and_candidate_commit_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = {"now": _sh(2026, 12, 5, 9, 0)}
    store = WatchStore(tmp_path / "data", now_fn=lambda: clock["now"])

    # 1) 同 source 同 key 严格去重，跨 source 同 key 互相独立；旧 pubDate 按入库日保留 14 天不无限重发
    ev1 = store.emit(
        WatchEventDraft(
            source="rss:hn",
            title="经典旧文",
            key="guid-old",
            at="2026-10-01T00:00:00Z",
            url="https://news.ycombinator.com/item?id=1",
        )
    )
    assert ev1 is not None and ev1.seq == 1 and ev1.id == "evt-000001"
    assert ev1.at == "2026-10-01T08:00:00+08:00"
    assert (store.events_dir / "2026-12-05.jsonl").is_file()
    # 5 分钟后再投同一旧 pubDate key，严格去重（不因 pubDate 老于 14 天而被立即驱逐）
    clock["now"] = _sh(2026, 12, 5, 9, 5)
    assert store.emit(WatchEventDraft(source="rss:hn", title="经典旧文", key="guid-old", at="2026-10-01T00:00:00Z")) is None
    # 不同 source 允许同 key
    ev2 = store.emit(WatchEventDraft(source="rss:lobsters", title="跨源同键", key="guid-old"))
    assert ev2 is not None and ev2.seq == 2

    # 2) state 未变静默抑制，状态变化时产出新事件
    assert store.emit(WatchEventDraft(source="probe:disk", title="磁盘正常", state="ok")) is not None
    assert store.emit(WatchEventDraft(source="probe:disk", title="磁盘仍正常", state="ok")) is None
    ev4 = store.emit(WatchEventDraft(source="probe:disk", title="磁盘告警 92%", state="warn"))
    assert ev4 is not None and ev4.seq == 4
    assert store.emit(WatchEventDraft(source="probe:disk", title="磁盘仍 92%", state="warn")) is None

    # 3) 游标读取与单调推进（拒绝回退、越界与非法增量）
    unconsumed = store.read_unconsumed_events()
    assert [e.seq for e in unconsumed] == [1, 2, 3, 4]
    assert store.commit_watch_batch(cursor_seq=2) == (2, 0)
    assert [e.seq for e in store.read_unconsumed_events()] == [3, 4]
    with pytest.raises(ValueError, match="不允许回退"):
        store.commit_watch_batch(cursor_seq=1)
    with pytest.raises(ValueError, match="超出"):
        store.commit_watch_batch(cursor_seq=5)
    with pytest.raises(ValueError, match="cursor_seq"):
        store.commit_watch_batch(cursor_seq=True)
    with pytest.raises(ValueError, match="wake_increment"):
        store.commit_watch_batch(cursor_seq=2, wake_increment=-1)
    with pytest.raises(ValueError, match="wake_increment"):
        store.commit_watch_batch(cursor_seq=2, wake_increment=True)

    # 4) JSONL 偏移游标持久化与非法参数拦截
    store.set_jsonl_offset("alerts.jsonl", offset=128, inode=9001)
    assert store.get_jsonl_offset("alerts.jsonl") == (128, 9001)
    with pytest.raises(ValueError):
        store.set_jsonl_offset("../escape.jsonl", offset=0, inode=0)

    # 5) 候选提交回滚：commit_watch_batch 与 emit_many 写状态盘失败均零脏写、零孤儿事件、零游标死锁
    monkeypatch.setattr(
        "personal_assistant.assistant.watch_store.atomic_write_text",
        lambda _p, _t: (_ for _ in ()).throw(OSError("disk full")),
    )
    with pytest.raises(OSError, match="disk full"):
        store.commit_watch_batch(cursor_seq=4)
    assert store.event_cursor == 2
    with pytest.raises(OSError, match="disk full"):
        store.emit(WatchEventDraft(source="rss:hn", title="满盘应回滚的草稿A", key="rollback-a"))
    assert store.next_event_seq == 5
    monkeypatch.undo()
    # 恢复磁盘后再次 emit 草稿 B：绝不发生重复 seq 覆盖丢事件，也不发生游标越界死锁
    ev_b = store.emit(WatchEventDraft(source="rss:hn", title="恢复后的草稿B", key="rollback-b"))
    assert ev_b is not None and ev_b.seq == 5
    assert [e.title for e in store.read_unconsumed_events() if e.seq == 5] == ["恢复后的草稿B"]
    assert store.commit_watch_batch(cursor_seq=5) == (5, 0)

    # 5b) 含 \u2028/\u2029/\x85 Unicode 行分隔符的正文往返落盘零破坏
    ls_ev = store.emit(WatchEventDraft(source="rss:hn", title="特殊换行测试", text="行A\u2028行B\u2029行C\x85行D"))
    assert ls_ev is not None
    loaded_ls = store.read_unconsumed_events()
    assert len(loaded_ls) == 1 and loaded_ls[0].text == "行A\u2028行B\u2029行C\x85行D"

    # 5c) SIGKILL 崩溃对账：模拟 events/*.jsonl 已 fsync 写入 seq=7 但 watch_state.json 未提交，重启自动恢复
    orphan_line = json.dumps(
        {
            "seq": 7,
            "id": "evt-000007",
            "source": "probe:sigkill",
            "at": "2026-12-05T09:10:00+08:00",
            "title": "崩溃前已刷盘事件",
            "text": "ok",
            "url": "",
            "state": "degraded",
            "key": "sigkill-key",
        },
        ensure_ascii=False,
    )
    with (store.events_dir / "2026-12-05.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(orphan_line + "\n")
    reconciled = WatchStore(tmp_path / "data", now_fn=lambda: clock["now"])
    assert reconciled.next_event_seq == 8
    assert reconciled.commit_watch_batch(cursor_seq=7) == (7, 0)
    assert reconciled.emit(WatchEventDraft(source="probe:sigkill", title="去重验证", key="sigkill-key")) is None
    assert reconciled.emit(WatchEventDraft(source="probe:sigkill", title="状态未变验证", state="degraded")) is None
    store = reconciled

    # 5d) 重复 seq 与悬空符号链接严格 fail-loud（含 status_summary 返回 error 而非崩服）
    with (store.events_dir / "2026-12-05.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(orphan_line + "\n")
    with pytest.raises(WatchStoreError, match="重复事件序列号"):
        store.read_unconsumed_events()
    bad_summary = store.status_summary()
    assert "error" in bad_summary and "重复事件序列号" in str(bad_summary["error"])
    # 恢复干净事件文件以继续后续校验
    (store.events_dir / "2026-12-05.jsonl").write_text(orphan_line + "\n", encoding="utf-8")

    dangling_root = tmp_path / "dangling_data"
    (dangling_root / "state").mkdir(parents=True, exist_ok=True)
    (dangling_root / "state" / "watch_state.json").symlink_to(tmp_path / "nonexistent_target.json")
    with pytest.raises(WatchStoreError, match="符号链接"):
        WatchStore(dangling_root)

    # 5e) 原子 commit_watch_batch（含单锁批量 inbox 写入、失败回滚、当日唤醒计数、超 14 天剪枝）与 mark_daily_review_done 单调落盘
    c_seq, w_cnt = store.commit_watch_batch(
        cursor_seq=7,
        wake_day=date(2026, 12, 5),
        wake_increment=2,
        inbox_items=[InboxItemDraft(title="批量待看项", detail="理由", source="rss:hn")],
        now=clock["now"],
    )
    assert (c_seq, w_cnt) == (7, 2)
    assert "批量待看项" in store.read_inbox()
    assert store.get_daily_wake_count(date(2026, 12, 5)) == 2

    # 模拟提交状态失败：单锁回滚刚写入的 inbox_items，inbox.md 逐字节复原
    inbox_before_fail = store.read_inbox()
    with monkeypatch.context() as mp:
        mp.setattr(store, "_commit_state_locked", lambda _cand: (_ for _ in ()).throw(OSError("state write fail")))
        with pytest.raises(OSError, match="state write fail"):
            store.commit_watch_batch(
                cursor_seq=7,
                wake_day=date(2026, 12, 5),
                wake_increment=1,
                inbox_items=[InboxItemDraft(title="应回滚待看项", detail="失败")],
                now=clock["now"],
            )
    assert store.read_inbox() == inbox_before_fail
    assert store.get_daily_wake_count(date(2026, 12, 5)) == 2

    assert store.mark_daily_review_done(date(2026, 12, 5)) == "2026-12-05"
    with pytest.raises(ValueError, match="不允许回退"):
        store.mark_daily_review_done(date(2026, 12, 4))
    restarted = WatchStore(tmp_path / "data", now_fn=lambda: clock["now"])
    assert restarted.get_daily_wake_count(date(2026, 12, 5)) == 2
    assert restarted.last_daily_review_date == "2026-12-05"
    # 推进 20 天后提交新批次，旧的 2026-12-05 唤醒计数按 14 天窗口自动剪枝
    assert restarted.commit_watch_batch(cursor_seq=7, wake_day=date(2026, 12, 26), wake_increment=1) == (7, 1)
    assert restarted.get_daily_wake_count(date(2026, 12, 5)) == 0
    assert restarted.get_daily_wake_count(date(2026, 12, 26)) == 1
    store = restarted

    # 6) 过期事件文件清理（保留刚入库文件，删除超期文件）
    old_file = store.events_dir / "2026-11-10.jsonl"
    old_file.write_text("", encoding="utf-8")
    assert store.prune_old_events(today=date(2026, 12, 5)) == 1
    assert not old_file.exists()
    assert (store.events_dir / "2026-12-05.jsonl").exists()

    # 7) SCH-001 fail-loud：损坏的 watch_state.json（坏 JSON / 非法版本 / bool 整数 / 坏 UTF-8 / 越界 cursor）全抛 WatchStoreError
    bad_states: list[object] = [
        {"version": 2, "next_event_seq": 1, "event_cursor": 0},
        {"version": True, "next_event_seq": 1, "event_cursor": 0},
        {"version": 1.0, "next_event_seq": 1, "event_cursor": 0},
        {"version": 1, "next_event_seq": True, "event_cursor": 0},
        {"version": 1, "next_event_seq": 2, "event_cursor": 2},
        {"version": 1, "next_event_seq": 2, "event_cursor": 0, "seen_keys": {"a": "bad-date"}},
        {"version": 1, "next_event_seq": 2, "event_cursor": 0, "last_state_by_source": {"a": 123}},
        {"version": 1, "next_event_seq": 2, "event_cursor": 0, "jsonl_offsets": {"f.jsonl": {"offset": True, "inode": 1}}},
        {"version": 1, "next_event_seq": 2, "event_cursor": 0, "daily_wakes": {"bad-date": 1}},
        {"version": 1, "next_event_seq": 2, "event_cursor": 0, "daily_wakes": {"20261205": 1}},
        {"version": 1, "next_event_seq": 2, "event_cursor": 0, "daily_wakes": {"2026-W49-6": 1}},
        {"version": 1, "next_event_seq": 2, "event_cursor": 0, "daily_wakes": {"2026-12-05": True}},
        {"version": 1, "next_event_seq": 2, "event_cursor": 0, "last_daily_review_date": "not-a-date"},
        {"version": 1, "next_event_seq": 2, "event_cursor": 0, "last_daily_review_date": "20261205"},
        {"version": 1, "next_event_seq": 2, "event_cursor": 0, "seen_keys": {"a": "2026-12-05T12:00:00"}},
    ]
    for bad in bad_states:
        store.state_path.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(WatchStoreError):
            WatchStore(tmp_path / "data")
    store.state_path.write_bytes(b"\xff\xfe")
    with pytest.raises(WatchStoreError):
        WatchStore(tmp_path / "data")

    # 损坏的事件日志也必须 fail-loud 抛 WatchStoreError，绝不伪装成空事件
    store.state_path.unlink()
    clean_store = WatchStore(tmp_path / "data")
    (clean_store.events_dir / "2026-12-05.jsonl").write_text("{corrupt json\n", encoding="utf-8")
    with pytest.raises(WatchStoreError, match="事件日志 JSON 损坏"):
        clean_store.read_unconsumed_events()


# 200 步固定种子独立影子模型差分测试：随机交错 emit/emit_many/满盘回滚/游标推进/日期跳跃/清理/重启恢复
def test_watch_store_200_step_shadow_oracle_difftest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = random.Random(2026120504)
    clock = {"now": _sh(2026, 12, 1, 8, 0)}
    store = WatchStore(tmp_path / "data", now_fn=lambda: clock["now"], event_retention_days=7)

    # 独立影子模型：精确追踪每条已接收事件 (seq, source, title)、seen_keys、source 状态、游标与按日文件
    oracle_next_seq = 1
    oracle_cursor = 0
    oracle_seen: dict[tuple[str, str], date] = {}
    oracle_states: dict[str, str] = {}
    oracle_events_by_day: dict[date, list[tuple[int, str, str]]] = {}
    total_emitted = 0
    total_suppressed = 0
    total_rollbacks = 0
    total_prunes = 0
    total_advances = 0
    total_reloads = 0
    sources = ("rss:hn", "probe:cpu", "jsonl:alerts", "local:study_due")

    for step in range(200):
        action = rng.choices(
            ["emit", "emit_batch", "emit_fail", "advance_cursor", "advance_day", "prune", "reload"],
            weights=[24, 20, 6, 18, 12, 10, 10],
            k=1,
        )[0]
        ref_day = clock["now"].date()

        if action == "emit_fail":
            # 随机注入状态提交磁盘失败：验证 events/*.jsonl 自动截断回滚且状态零漂移
            monkeypatch.setattr(
                "personal_assistant.assistant.watch_store.atomic_write_text",
                lambda _p, _t: (_ for _ in ()).throw(OSError("simulated disk full")),
            )
            try:
                store.emit(WatchEventDraft(source=rng.choice(sources), title=f"必回滚-{step}"))
                raise AssertionError("预期应抛出 OSError")
            except OSError:
                total_rollbacks += 1
            finally:
                monkeypatch.undo()

        elif action in {"emit", "emit_batch"}:
            count = 1 if action == "emit" else rng.randint(2, 4)
            drafts: list[WatchEventDraft] = []
            for idx in range(count):
                src = rng.choice(sources)
                use_key = rng.random() < 0.65
                use_state = rng.random() < 0.45
                key_val = f"k-{rng.randint(1, 12)}" if use_key else ""
                state_val = rng.choice(["ok", "warn", "down"]) if use_state else ""
                drafts.append(
                    WatchEventDraft(
                        source=src,
                        title=f"事件-{step}-{idx}",
                        text=f"正文-{step}",
                        key=key_val,
                        state=state_val,
                    )
                )

            # 影子模型独立预言哪些草稿应当被接纳及分配的 (seq, source, title)
            cutoff = ref_day - timedelta(days=7)
            oracle_seen = {k: d for k, d in oracle_seen.items() if d >= cutoff}
            expected_tuples: list[tuple[int, str, str]] = []
            for d in drafts:
                if d.key and (d.source, d.key) in oracle_seen:
                    total_suppressed += 1
                    continue
                if d.state and oracle_states.get(d.source) == d.state:
                    total_suppressed += 1
                    continue
                seq = oracle_next_seq
                oracle_next_seq += 1
                expected_tuples.append((seq, d.source, d.title))
                if d.key:
                    oracle_seen[(d.source, d.key)] = ref_day
                if d.state:
                    oracle_states[d.source] = d.state
                oracle_events_by_day.setdefault(ref_day, []).append((seq, d.source, d.title))
                total_emitted += 1

            actual = (
                ([ev] if (ev := store.emit(drafts[0])) is not None else [])
                if action == "emit"
                else store.emit_many(drafts)
            )
            assert [(ev.seq, ev.source, ev.title) for ev in actual] == expected_tuples

        elif action == "advance_cursor":
            pending = [
                seq
                for day_list in oracle_events_by_day.values()
                for seq, _, _ in day_list
                if seq > oracle_cursor
            ]
            if pending:
                target = rng.choice(sorted(pending))
                assert store.commit_watch_batch(cursor_seq=target)[0] == target
                oracle_cursor = target
                total_advances += 1

        elif action == "advance_day":
            clock["now"] = clock["now"] + timedelta(days=rng.choice([1, 2, 3, 5]))

        elif action == "prune":
            cutoff = ref_day - timedelta(days=7)
            expected_removed = sum(1 for d in list(oracle_events_by_day) if d < cutoff)
            for d in [k for k in oracle_events_by_day if k < cutoff]:
                del oracle_events_by_day[d]
            oracle_seen = {k: d for k, d in oracle_seen.items() if d >= cutoff}
            assert store.prune_old_events(today=ref_day) == expected_removed
            if expected_removed > 0:
                total_prunes += 1

        else:
            # 进程重启恢复：状态与未消费事件必须 100% 连续
            store = WatchStore(tmp_path / "data", now_fn=lambda: clock["now"], event_retention_days=7)
            total_reloads += 1

        # 每步校验全量未消费事件三元组 (seq, source, title)、游标与 next_event_seq 同影子模型 100% 吻合
        assert store.event_cursor == oracle_cursor
        assert store.next_event_seq == oracle_next_seq
        expected_unconsumed = sorted(
            (seq, src, title)
            for day_list in oracle_events_by_day.values()
            for seq, src, title in day_list
            if seq > oracle_cursor
        )
        actual_unconsumed = [(ev.seq, ev.source, ev.title) for ev in store.read_unconsumed_events(limit=500)]
        assert actual_unconsumed == expected_unconsumed

    # 活性门禁：确认 200 步确实充分演练了入库、抑制、回滚、游标推进、清理与重启恢复
    assert total_emitted >= 30
    assert total_suppressed >= 30
    assert total_rollbacks >= 3
    assert total_advances >= 5
    assert total_prunes >= 1
    assert total_reloads >= 5


@pytest.mark.parametrize("prior_identical", [True, False])
def test_wake_recovery_identifies_batch_not_inbox_text(tmp_path: Path, monkeypatch, prior_identical: bool) -> None:
    now = _sh(2026, 12, 5, 10, 30)
    store = WatchStore(tmp_path)
    store.emit_many([WatchEventDraft(source="rss:test", title=t) for t in ("A", "B")], now=now)
    items = [InboxItemDraft(title="同文")]
    if prior_identical:
        store.commit_watch_batch(cursor_seq=1, inbox_items=items, now=now)
    store.commit_watch_batch(cursor_seq=2, inbox_items=items, now=now, defer_inbox=True)
    with monkeypatch.context() as mp:
        mp.setattr(store, "_commit_state_locked", lambda _: (_ for _ in ()).throw(OSError("full")))
        with pytest.raises(OSError):
            store.flush_pending_inbox()
    assert store.read_inbox().count("同文") == 1 + prior_identical
    store.append_inbox("另一来源")
    WatchStore(tmp_path).flush_pending_inbox()
    assert store.read_inbox().count("同文") == 1 + prior_identical
