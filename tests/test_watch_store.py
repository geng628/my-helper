"""统一观察事件存储、透明 Markdown 状态工作区与 200 步影子模型差分测试（PRO-002 / PRO-004 / PRO-005 / PRO-006）。"""
from __future__ import annotations

import json
import random
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest

from personal_assistant.assistant.watch_store import (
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
    store.ensure_workspace()

    assert store.watch_file.is_file()
    assert store.inbox_file.is_file()
    assert store.notes_file.is_file()
    assert store.sources_dir.is_dir()

    # 用户编辑 WATCH.md 后再次 ensure_workspace 绝不覆盖
    store.watch_file.write_text(
        "# 嘱托清单\n"
        "- 过期嘱托：提醒看 12 月 1 日会议 (until: 2026-12-01)\n"
        "- 当天有效：确认 12 月 5 日提交 (until: 2026-12-05)\n"
        "- 长期有效：关注 Rust 异步生态更新 (until: 2026-12-31)\n"
        "- 无截止日期常驻关注\n",
        encoding="utf-8",
    )
    store.ensure_workspace()
    assert "Rust 异步生态" in store.read_watch_instructions()

    # 过期归档：仅严格早于 today 的 12-01 行被移入 archive/2026-12.md，当天与长期保留
    archived = store.archive_expired_watches(today=date(2026, 12, 5))
    assert archived == 1
    watch_after = store.read_watch_instructions()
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

    # 3) 游标读取与单调推进（拒绝回退与越界）
    unconsumed = store.read_unconsumed_events()
    assert [e.seq for e in unconsumed] == [1, 2, 3, 4]
    assert store.advance_event_cursor(2) == 2
    assert [e.seq for e in store.read_unconsumed_events()] == [3, 4]
    with pytest.raises(ValueError, match="不允许回退"):
        store.advance_event_cursor(1)
    with pytest.raises(ValueError, match="超出"):
        store.advance_event_cursor(5)

    # 4) JSONL 偏移游标持久化与非法参数拦截
    store.set_jsonl_offset("alerts.jsonl", offset=128, inode=9001)
    assert store.get_jsonl_offset("alerts.jsonl") == (128, 9001)
    with pytest.raises(ValueError):
        store.set_jsonl_offset("../escape.jsonl", offset=0, inode=0)

    # 5) 候选提交回滚：磁盘写入失败时内存状态与 event_cursor 保持零漂移
    monkeypatch.setattr(
        "personal_assistant.assistant.watch_store.atomic_write_text",
        lambda _p, _t: (_ for _ in ()).throw(OSError("disk full")),
    )
    with pytest.raises(OSError, match="disk full"):
        store.advance_event_cursor(4)
    assert store.event_cursor == 2
    monkeypatch.undo()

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


# 200 步固定种子独立影子模型差分测试：随机交错 emit/emit_many/游标推进/日期跳跃/清理/重启恢复，严校 PRO-002/004/006 不变量
def test_watch_store_200_step_shadow_oracle_difftest(tmp_path: Path) -> None:
    rng = random.Random(2026120504)
    clock = {"now": _sh(2026, 12, 1, 8, 0)}
    store = WatchStore(tmp_path / "data", now_fn=lambda: clock["now"], event_retention_days=7)

    # 独立影子模型：精确追踪每条已接收事件、seen_keys、source 状态、游标与按日文件
    oracle_next_seq = 1
    oracle_cursor = 0
    oracle_seen: dict[tuple[str, str], date] = {}
    oracle_states: dict[str, str] = {}
    oracle_events_by_day: dict[date, list[tuple[int, str, str]]] = {}
    total_emitted = 0
    total_suppressed = 0
    sources = ("rss:hn", "probe:cpu", "jsonl:alerts", "local:study_due")

    for step in range(200):
        action = rng.choices(
            ["emit", "emit_batch", "advance_cursor", "advance_day", "prune", "reload"],
            weights=[26, 22, 20, 12, 10, 10],
            k=1,
        )[0]
        ref_day = clock["now"].date()

        if action in {"emit", "emit_batch"}:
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

            # 影子模型独立预言哪些草稿应当被接纳及分配的 seq
            cutoff = ref_day - timedelta(days=7)
            oracle_seen = {k: d for k, d in oracle_seen.items() if d >= cutoff}
            expected_seqs: list[int] = []
            for d in drafts:
                if d.key and (d.source, d.key) in oracle_seen:
                    total_suppressed += 1
                    continue
                if d.state and oracle_states.get(d.source) == d.state:
                    total_suppressed += 1
                    continue
                seq = oracle_next_seq
                oracle_next_seq += 1
                expected_seqs.append(seq)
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
            assert [ev.seq for ev in actual] == expected_seqs

        elif action == "advance_cursor":
            pending = [
                seq
                for day_list in oracle_events_by_day.values()
                for seq, _, _ in day_list
                if seq > oracle_cursor
            ]
            if pending:
                target = rng.choice(sorted(pending))
                assert store.advance_event_cursor(target) == target
                oracle_cursor = target

        elif action == "advance_day":
            clock["now"] = clock["now"] + timedelta(days=rng.choice([1, 2, 3, 5]))

        elif action == "prune":
            cutoff = ref_day - timedelta(days=7)
            expected_removed = sum(1 for d in list(oracle_events_by_day) if d < cutoff)
            for d in [k for k in oracle_events_by_day if k < cutoff]:
                del oracle_events_by_day[d]
            oracle_seen = {k: d for k, d in oracle_seen.items() if d >= cutoff}
            assert store.prune_old_events(today=ref_day) == expected_removed

        else:
            # 进程重启恢复：状态与未消费事件必须 100% 连续
            store = WatchStore(tmp_path / "data", now_fn=lambda: clock["now"], event_retention_days=7)

        # 每步校验全量未消费事件序列、游标与 next_event_seq 同影子模型 100% 吻合
        assert store.event_cursor == oracle_cursor
        assert store.next_event_seq == oracle_next_seq
        expected_unconsumed = sorted(
            seq
            for day_list in oracle_events_by_day.values()
            for seq, _, _ in day_list
            if seq > oracle_cursor
        )
        actual_unconsumed = [ev.seq for ev in store.read_unconsumed_events(limit=500)]
        assert actual_unconsumed == expected_unconsumed

    # 活性门禁：确认 200 步确实充分演练了入库与去重/状态抑制
    assert total_emitted >= 30
    assert total_suppressed >= 30
