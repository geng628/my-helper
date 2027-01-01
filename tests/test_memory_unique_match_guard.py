"""逐项拒绝不确定的写入，确保同批合法操作仍能完成。"""
from datetime import date

import pytest

from personal_assistant.assistant.memory import MemoryStore
from personal_assistant.assistant.memory_lifecycle import _find_matching_indices

DAY = date(2026, 6, 1)
FIRST = "- [2026-05-03] [v2] (until: 2026-07-01) (supersedes: routes.md@v1) (src: raw#7-9) 北线站点"
SECOND = "- [2026-05-03] [v1] 北线站点备用"


def apply(tmp_path, lines, *ops):
    memory = MemoryStore(tmp_path)
    path = memory.memory_dir / "routes.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    saved = memory.apply_memory_operations("routes", "线路", "站点", list(ops), today=DAY)
    return memory, path.read_text(encoding="utf-8").splitlines(), saved


@pytest.mark.parametrize("key", ["2026-05-03", "v2", "2026-07-01", "routes.md@v1", "raw#7-9", "(src: raw#7-9)"])
def test_metadata_never_selects_an_entry(tmp_path, key):
    mem, rows, saved = apply(tmp_path, [FIRST], {"op": "remove", "old": key})
    assert rows == [FIRST] and saved is None
    event, = mem.audit_entries()
    assert event["old_value"] == key and "未命中" in event["new_value"]


@pytest.mark.parametrize("op", ["replace", "remove", "merge"])
@pytest.mark.parametrize("other", [SECOND, FIRST])
def test_ambiguous_operation_is_audited_and_does_not_block_next(tmp_path, op, other):
    key = "北线" if other != FIRST else "北线站点"
    mem, rows, saved = apply(tmp_path, [FIRST, other],
        {"op": op, "old": key, "new": "冲突值", "text": "冲突值"},
        {"op": "add", "text": "南线站点"})
    assert rows == [FIRST, other, "- [2026-06-01] [v1] 南线站点"]
    assert saved == "data/memory/routes.md" and not mem.archive_dir.exists()
    skipped, = [e for e in mem.audit_entries() if e["action"] == f"skip_{op}"]
    assert skipped["old_value"] == key and "歧义" in skipped["new_value"]


@pytest.mark.parametrize("op", ["replace", "remove", "merge"])
def test_exact_body_wins_before_substring(tmp_path, op):
    mem, rows, saved = apply(tmp_path, [SECOND, FIRST],
        {"op": op, "old": "北线站点", "new": "改线", "text": "延长"})
    assert saved and rows[0] == SECOND
    if op == "merge":
        assert len(rows) == 2 and "延长" in rows[1] and not mem.archive_dir.exists()
    else:
        assert len(rows) == (2 if op == "replace" else 1)
        if op == "replace":
            assert "[v3] (supersedes: routes.md@v2) 改线" in rows[1]
        archived = (mem.archive_dir / "2026-06.md").read_text(encoding="utf-8")
        assert "北线站点" in archived and "备用" not in archived


def test_missing_replace_never_adds_and_next_unique_keyword_still_works(tmp_path):
    mem, rows, saved = apply(tmp_path, [FIRST, SECOND],
        {"op": "replace", "old": "未知线路", "new": "不应新增"},
        {"op": "remove", "text": "不存在"},
        {"op": "replace", "old": "备用", "new": "东线站点"})
    assert saved and len(rows) == 2 and rows[0] == FIRST and rows[1].endswith("东线站点")
    events = [e for e in mem.audit_entries() if e["action"].startswith("skip_")]
    assert {e["old_value"] for e in events} == {"未知线路", "不存在"}
    assert len(events) == 2 and all("未命中" in e["new_value"] for e in events)


def test_expired_and_staged_lines_do_not_compete_with_active_body(tmp_path):
    stale = "- [2026-05-01] [v1] (until: 2026-05-31) 站点"
    pending = "- [2026-06-01 09:00] (turn#pending) 站点"
    live = "- [2026-05-01] [v3] (until: 2026-06-01) 当前站点"
    _, rows, saved = apply(tmp_path, [pending, stale, live], {"op": "remove", "old": "站点"})
    assert saved and rows == [pending, stale]


def test_literal_marker_inside_body_is_searchable():
    assert _find_matching_indices([FIRST, "- [2026-05-03] 文档示例 raw#7-9"], "raw#7-9") == [1]

@pytest.mark.parametrize("key", ["北线", "未登记站点", "2026-07-01"])
def test_rejected_replace_never_falls_back_to_add(tmp_path, key):
    mem, rows, saved = apply(tmp_path, [FIRST, SECOND], {"op": "replace", "old": key, "new": "冲突值"})
    assert saved is None and rows == [FIRST, SECOND] and not mem.archive_dir.exists()
    event, = mem.audit_entries()
    assert event["action"] == "skip_replace" and event["old_value"] == key
    assert ("歧义" if key == "北线" else "未命中") in event["new_value"]


def test_next_operation_matches_the_new_body_in_the_same_batch(tmp_path):
    mem, rows, saved = apply(tmp_path, [FIRST, SECOND],
        {"op": "remove", "old": "北线"},
        {"op": "replace", "old": "备用", "new": "东线"},
        {"op": "merge", "old": "北线", "text": "每周运行"})
    assert saved and len(rows) == 2 and "每周运行" in rows[0] and rows[1].endswith("东线")
    assert sum(e["action"] == "skip_remove" for e in mem.audit_entries()) == 1


@pytest.mark.parametrize(("line", "key"), [
    ("- [2026-05-01 12:00] (msg#7310) 北线站点", "7310"),
    ("- [2026-05-01 12:00] (msg#7310) 北线站点", "(msg#7310)"),
    ("- [2026-05-01] 北线站点 (until: 2026-06-01)", "2026-06-01"),
])
def test_internal_message_id_and_legacy_expiry_are_not_body(tmp_path, line, key):
    mem, rows, saved = apply(tmp_path, [line], {"op": "remove", "old": key})
    assert saved is None and rows == [line]
    event, = mem.audit_entries()
    assert event["action"] == "skip_remove" and "未命中" in event["new_value"]


@pytest.mark.parametrize("copy", [
    "- [2026-05-01 12:00] (msg#7310) 北线站点",
    "- [2026-05-01] 北线站点 (until: 2026-06-01)",
])
def test_duplicate_bodies_in_different_storage_formats_remain_ambiguous(tmp_path, copy):
    mem, rows, saved = apply(tmp_path, [copy, FIRST], {"op": "replace", "old": "北线站点", "new": "改线"})
    assert saved is None and rows == [copy, FIRST]
    event, = mem.audit_entries()
    assert "歧义" in event["new_value"]


def test_committed_original_is_removable_by_body_only(tmp_path):
    line = "- [2026-05-01 12:00] (msg#7310) 北线站点"
    mem, rows, saved = apply(tmp_path, [line, SECOND], {"op": "remove", "old": "北线站点"})
    assert saved and rows == [SECOND] and not mem.archive_dir.exists()
