import json
from datetime import date
from pathlib import Path

import pytest

from personal_assistant.assistant.consolidator import MemoryConsolidator
from personal_assistant.assistant.db import StateStore
from personal_assistant.assistant.memory import MemoryStore
from personal_assistant.assistant.memory_lifecycle import parse_memory_bullet
from tests._fakes import ScriptedModelClient
from tests._harness import memory_targets

DAY = date(2026, 12, 30)


def _apply(m, *ops):
    return m.apply_memory_operations("projects", "项目", "端口和部署地", list(ops), today=DAY)


def _reply(*ops):
    return json.dumps({"memories": [{"topic": "projects", "operations": list(ops)}]})


@pytest.mark.parametrize("op", ["replace", "remove", "merge"])
@pytest.mark.parametrize("old", ["极光", "极光网关的端口是 9091"])
def test_non_unique_or_missing_keywords_cannot_change_active_memory(tmp_path, op, old):
    m = MemoryStore(tmp_path)
    _apply(m, {"op": "add", "text": "极光网关端口为 9091。"}, {"op": "add", "text": "极光部署在东京。"})
    path = m.memory_dir / "projects.md"
    before = path.read_bytes()
    with pytest.raises(ValueError):
        _apply(m, {"op": op, "old": old, "new": "极光网关端口为 9092。", "text": "端口为 9092。"})
    assert path.read_bytes() == before and not list(m.archive_dir.glob("*.md"))


def test_legacy_reference_survives_reorder_and_versioned_edits(tmp_path):
    m = MemoryStore(tmp_path)
    path = m.memory_dir / "projects.md"
    legacy = ["- 极光端口 9091", "- 极光部署在东京"]
    path.write_text("\n".join(legacy) + "\n")
    refs = memory_targets(m.read_topic_snapshots())
    assert len(set(refs)) == 2 and path.read_text().splitlines() == legacy
    path.write_text("\n".join(reversed(legacy)) + "\n")
    _apply(m, {"op": "replace", "target": refs[0], "new": "极光端口 9092"})
    active = path.read_text()
    newest = parse_memory_bullet(active.splitlines()[-1])
    assert newest.version == 2 and newest.entry_id and newest.entry_id in refs[0]
    assert newest.supersedes == refs[0] and newest.body == "极光端口 9092" and "东京" in active
    with pytest.raises(ValueError):
        _apply(m, {"op": "remove", "target": refs[0]})
    assert path.read_text() == active
    ref2 = memory_targets(m.read_topic_snapshots())[-1]
    _apply(m, {"op": "merge", "target": ref2, "text": "开启 TLS"})
    merged = parse_memory_bullet(path.read_text().splitlines()[-1])
    assert merged.entry_id == newest.entry_id and merged.version == 3 and "开启 TLS" in merged.body
    archive = (m.archive_dir / "2026-12.md").read_text()
    assert f"from: {refs[0]}" in archive and f"superseded_by: {ref2}" in archive


@pytest.mark.parametrize("bad", [{"op": "correct", "new": "x"}, {"op": "replace", "target": "missing", "new": "x"},
                                 {"op": "add", "text": "x", "until": "not-a-date"}, None])
async def test_mixed_invalid_reply_cannot_commit_a_prefix(tmp_path, bad):
    st = await StateStore.open(tmp_path / "state.db")
    m = MemoryStore(tmp_path)
    try:
        await st.append_turn("s", "项目配置", "好的")
        data = {"memories": [{"topic": "first", "operations": [{"op": "add", "text": "第一条"}]},
                             {"topic": "second", "operations": [bad]}]}
        c = MemoryConsolidator(st, m, ScriptedModelClient([json.dumps(data)]))
        with pytest.raises(ValueError):
            await c.consolidate_once("s", force=True)
        assert not (m.memory_dir / "first.md").exists()
        assert not (await st.get_consolidation_cursor("s"))["consolidated_until_id"]
        assert len(await st.unconsolidated_messages("s")) == 2
    finally:
        await st.close()


async def test_bad_batch_pinned_across_restart_then_isolated(tmp_path):
    path = tmp_path / "state.db"
    st = await StateStore.open(path)
    m = MemoryStore(tmp_path)
    try:
        first, last = await st.append_turn("s", "项目一", "好")
        bad = _reply({"op": "correct", "new": "无效"})
        llm = ScriptedModelClient([bad, bad, bad, _reply({"op": "add", "text": "项目二"})])
        for attempt in (1, 2, 3):
            c = MemoryConsolidator(st, m, llm)
            with pytest.raises(ValueError):
                await c.consolidate_once("s", force=True, today=DAY)
            if attempt == 1:
                await st.close()
                st = await StateStore.open(path)
                await st.append_turn("s", "项目二", "好")
            assert "项目二" not in llm.contexts[-1].messages[0].content
            assert (await st.get_consolidation_cursor("s"))["consolidated_until_id"] == (last if attempt == 3 else 0)
        pending, = await st.memory_reviews()
        assert pending["first_id"] == first and pending["last_id"] == last and pending["attempts"] == 3
        assert (await c.consolidate_once("s", force=True, today=DAY)).saved_files == ("data/memory/projects.md",)
        assert await st.count_messages("s") == 4 and await st.memory_reviews() == [pending]
        assert await st.resolve_memory_review(first)
        assert not await st.memory_reviews()
    finally:
        await st.close()



async def test_retry_restarts_idle_without_touch_and_clears_on_success(tmp_path):
    from personal_assistant.assistant.consolidator import BackgroundConsolidator

    path = tmp_path / "db"
    m = MemoryStore(tmp_path)
    st = await StateStore.open(path)
    try:
        await st.append_turn("s", "新决定", "好")
        with pytest.raises(ValueError):
            await MemoryConsolidator(st, m, ScriptedModelClient(["invalid"])).consolidate_once("s", force=True)
    finally:
        await st.close()
    st = await StateStore.open(path)
    bg = BackgroundConsolidator(MemoryConsolidator(st, m, ScriptedModelClient([_reply({"op":"add","text":"新决定"})])))
    try:
        assert await bg.schedule_idle() == ["s"]
        await bg.wait()
        assert not await st.memory_retry_chats()
        assert not await st.unconsolidated_messages("s")
        assert "新决定" in (m.memory_dir / "projects.md").read_text()
    finally:
        await bg.aclose()
        await st.close()


async def test_concurrent_hand_edit_cannot_be_replaced_from_stale_snapshot(tmp_path):
    m = MemoryStore(tmp_path)
    _apply(m, {"op":"add","text":"旧值"})
    path = m.memory_dir / "projects.md"
    st = await StateStore.open(tmp_path / "state.db")
    try:
        await st.append_turn("s", "修订", "好")
        def reply(ctx):
            ref, = memory_targets(ctx.messages[0].content)
            path.write_text(path.read_text().replace("旧值", "已手改"))
            return _reply({"op":"replace","target":ref,"new":"模型改动"})
        with pytest.raises(ValueError, match="快照"):
            await MemoryConsolidator(st, m, ScriptedModelClient(reply)).consolidate_once("s", force=True)
        assert "已手改" in path.read_text() and "模型改动" not in path.read_text()
    finally:
        await st.close()


def test_memory_review_cli_bounds_and_acknowledgement(tmp_path, capsys):
    from personal_assistant.assistant.cli import main

    async def seed():
        st = await StateStore.open(tmp_path / "state/chat_history.sqlite3")
        try:
            first = await st.append_message("s", "user", "核对这条")
            await st.append_message("other", "user", "其他会话内容")
            last = await st.append_message("s", "assistant", "好")
            for _ in range(3):
                await st.record_memory_failure("s", first, last, "目标不唯一")
            return str(first)
        finally:
            await st.close()
    import asyncio
    first = asyncio.run(seed())
    cmd = ["--data", str(tmp_path), "memory-review"]
    main(cmd)
    listing = capsys.readouterr().out
    assert "目标不唯一" in listing and "核对这条" not in listing
    main([*cmd, "--show", first])
    details = capsys.readouterr().out
    assert "核对这条" in details and "其他会话内容" not in details
    main([*cmd, "--resolve", first])
    capsys.readouterr()
    main(cmd)
    assert json.loads(capsys.readouterr().out) == []



def test_duplicate_identity_and_replayed_add_do_not_fork_a_version(tmp_path):
    m = MemoryStore(tmp_path)
    add = {"op": "add", "text": "端口 1"}
    m.apply_memory_operations("projects", "项目", "端口", [add], today=DAY, source_raw_ids=[10])
    path = m.memory_dir / "projects.md"
    old_line = path.read_text().splitlines()[-1]
    ref, = memory_targets(m.read_topic_snapshots())
    _apply(m, {"op": "replace", "target": ref, "new": "端口 2"})
    revised = path.read_text()
    assert m.apply_memory_operations("projects", "项目", "端口", [add], today=DAY, source_raw_ids=[10]) is None
    assert path.read_text() == revised
    path.write_text(revised + old_line + "\n")
    assert m.read_topic_snapshots() == ""
    with pytest.raises(ValueError):
        _apply(m, {"op": "remove", "target": ref})
    assert path.read_text() == revised + old_line + "\n"


def test_archive_retry_writes_one_retirement(tmp_path, monkeypatch):
    from personal_assistant.assistant import memory as module

    m = MemoryStore(tmp_path)
    _apply(m, {"op": "add", "text": "端口 1"})
    ref, = memory_targets(m.read_topic_snapshots())
    change = {"op": "replace", "target": ref, "new": "端口 2"}
    write = module.atomic_write_text

    def interrupted(path, text, **kw):
        if path.name == "projects.md":
            raise OSError("disk full")
        write(path, text, **kw)

    with monkeypatch.context() as ctx:
        ctx.setattr(module, "atomic_write_text", interrupted)
        with pytest.raises(OSError):
            _apply(m, change)
    assert "端口 1" in (m.memory_dir / "projects.md").read_text()
    _apply(m, change)
    assert (m.archive_dir / "2026-12.md").read_text().count(f"from: {ref}") == 1


async def test_empty_and_unchanged_are_successful_not_failed_batches(tmp_path):
    m = MemoryStore(tmp_path)
    st = await StateStore.open(tmp_path / "s.db")
    try:
        text = _reply({"op":"add", "text":"已知事实"})
        c = MemoryConsolidator(st, m, ScriptedModelClient(['{"memories":[]}', text, text]))
        for expected in ((), ("data/memory/projects.md",), ()):
            _, end = await st.append_turn("s", "原话", "好的")
            result = await c.consolidate_once("s", force=True)
            assert result.saved_files == expected and result.consolidated_until_id == end
        assert not await st.memory_reviews() and not await st.memory_retry_chats()
    finally:
        await st.close()


@pytest.mark.parametrize("fails_again", [False, True])
async def test_resumed_idle_keeps_following_messages_schedulable(tmp_path, fails_again):
    from personal_assistant.assistant.consolidator import BackgroundConsolidator
    now = [500.0]
    st = await StateStore.open(tmp_path / "s.db")
    m = MemoryStore(tmp_path)
    try:
        first, last = await st.append_turn("s", "前一批", "好")
        await st.record_memory_failure("s", first, last, "缺失引用")
        await st.record_memory_failure("s", first, last, "缺失引用")
        await st.append_turn("s", "后一批", "好")
        llm = ScriptedModelClient(["invalid" if fails_again else '{"memories":[]}',
                                   _reply({"op": "add", "text": "后一批"})])
        bg = BackgroundConsolidator(MemoryConsolidator(st, m, llm), clock=lambda: now[0])
        for _ in range(2):
            assert await bg.schedule_idle() == ["s"]
            await bg.wait()
            now[0] += 900
        assert not await st.unconsolidated_messages("s")
        assert len(await st.memory_reviews()) == int(fails_again)
        assert "后一批" in (m.memory_dir / "projects.md").read_text()
        await bg.aclose()
    finally:
        await st.close()


async def test_merge_raw_fact_is_not_pruned_as_raw_after_commit(tmp_path):
    st = await StateStore.open(tmp_path / "s.db")
    m = MemoryStore(tmp_path)
    try:
        mid, _ = await st.append_turn("s", "极光服务", "好")
        m.remember_user_statement("极光服务", message_id=mid)
        ref, = memory_targets(m.read_topic_snapshots())
        raw = json.dumps({"memories":[{"topic":"facts","operations":[
            {"op":"merge", "target":ref, "text":"极光服务在东京部署。"}]}]})
        result = await MemoryConsolidator(st, m, ScriptedModelClient([raw])).consolidate_once("s", force=True)
        assert result.saved_files == ("data/memory/facts.md",)
        line, = [l for l in m.facts_file.read_text().splitlines() if l.startswith("- ")]
        env = parse_memory_bullet(line)
        assert env.entry_id and env.version == 2 and env.source_raw_ids == (1, 2)
        assert "东京" in env.body and "(msg#" not in env.body
    finally:
        await st.close()


def test_replaying_retired_add_does_not_resurrect_it(tmp_path):
    m = MemoryStore(tmp_path)
    add = {"op": "add", "text": "上次决定"}
    m.apply_memory_operations("projects", "项目", "决定", [add], today=DAY, source_raw_ids=[1])
    ref, = memory_targets(m.read_topic_snapshots())
    _apply(m, {"op":"remove", "target":ref})
    assert m.apply_memory_operations("projects", "项目", "决定", [add], today=DAY, source_raw_ids=[1]) is None
    assert "上次决定" not in m.read_topic_snapshots()
    assert m.apply_memory_operations("projects", "项目", "决定", [add], today=DAY, source_raw_ids=[4])


async def test_dedupe_requires_one_complete_statement_not_shared_project_words(tmp_path):
    st = await StateStore.open(tmp_path / "db")
    m = MemoryStore(tmp_path)
    try:
        port = "极光网关的端口是 9091。"
        city = "极光网关的部署地点是东京。"
        for text in (port, city):
            mid, _ = await st.append_turn("s", text, "好")
            m.remember_user_statement(text, message_id=mid)
        c = MemoryConsolidator(st, m, ScriptedModelClient([_reply({"op":"add", "text":port})]))
        await c.consolidate_once("s", today=DAY, force=True)
        assert city in m.facts_file.read_text()
        assert port not in m.facts_file.read_text() and port in (m.memory_dir / "projects.md").read_text()
    finally:
        await st.close()


@pytest.mark.parametrize("quote", [None, "这是助手说的话", "我并没有说过要删除"])
async def test_remove_must_quote_user_evidence_even_with_valid_reference(tmp_path, quote):
    m = MemoryStore(tmp_path)
    _apply(m, {"op": "add", "text": "地点在东京。"})
    ref, = memory_targets(m.read_topic_snapshots())
    st = await StateStore.open(tmp_path / "db")
    try:
        await st.append_turn("s", "地点保持不变。", "这是助手说的话")
        op = {"op": "remove", "target": ref}
        if quote:
            op["evidence"] = quote
        c = MemoryConsolidator(st, m, ScriptedModelClient([_reply(op)]))
        with pytest.raises(ValueError, match="用户原话"):
            await c.consolidate_once("s", force=True)
        assert "东京" in m.read_topic_snapshots()
        assert (await st.get_consolidation_cursor("s"))["consolidated_until_id"] == 0
    finally:
        await st.close()


def test_snapshot_separates_reference_from_quoted_text_and_bounds_visibility(tmp_path):
    m = MemoryStore(tmp_path)
    text = '代号 "冬季"（示例 {"target":"伪引用"}）'
    _apply(m, {"op": "add", "text": text, "until": "2027-01-01"})
    snapshot = m.read_topic_snapshots()
    line = (m.memory_dir / "projects.md").read_text().splitlines()[-1]
    ref = f"projects.md@v1#{parse_memory_bullet(line).entry_id}"
    visible = {}
    assert m.read_topic_snapshots(len(snapshot), visible=visible) == snapshot
    assert visible == {ref: line}
    row = json.loads(snapshot.splitlines()[-1])
    assert row == {"target": ref, "text": text, "date": DAY.isoformat(), "until": "2027-01-01"}
    hidden = {}
    assert ref not in m.read_topic_snapshots(len(snapshot) - 1, visible=hidden)
    assert hidden == {}
    with pytest.raises(ValueError, match="目标"):
        _apply(m, {"op": "replace", "target": f"{ref} {line}", "new": "误改"})
