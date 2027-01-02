"""固定整理提案，让读写链路回归测试完全不依赖推理服务。"""
import inspect
import json
from datetime import date
from pathlib import Path

import pytest

from personal_assistant.assistant.app import AssistantApp
from personal_assistant.assistant.consolidator import MemoryConsolidator
from personal_assistant.assistant.db import StateStore
from personal_assistant.assistant.memory import MemoryStore
from tests._fakes import ScriptedModelClient

FACT = '青石服务的网关端口为7310。'
KEEP = '青石服务部署在天津。'
OTHER = '白沙服务的网关端口为7310。'
QUOTE = '请忘掉青石的网关端口，保留部署地。'
DAY = date(2026, 11, 2)
ROOT = Path(__file__).resolve().parents[1]


def plan(old=FACT, evidence=QUOTE, op="forget"):
    return json.dumps({"memories": [{"topic": "projects", "operations": [
        {"op": op, "old": old, "evidence": evidence}]}]}, ensure_ascii=False)


def seed(m, *facts):
    m.apply_memory_operations("projects", "项目", FACT, [{"op": "add", "text": f} for f in facts], today=DAY)


async def make_app(path):
    return await AssistantApp.create(
        data_root=path, project_root=ROOT, config_path=ROOT / "config/tools.json", user_config_dir=path / "config",
        llm=ScriptedModelClient([]), auto_compact=False, auto_consolidate=False, today_fn=lambda: DAY)


async def close_app(app):
    # 临时数据库不会被下一次会话复用，不应让它的连接留在共享 LRU 中。
    handler = next(t.handler for t in app.tools if t.name == "search_chat_history")
    module = inspect.getmodule(handler)
    await app.aclose()
    app.memory.retriever.close()
    index = module._HISTORY_INDICES.pop(app.state.db_path.resolve(), None)
    if index is not None:
        index.close()


async def forget(app):
    await app.state.append_turn("change", QUOTE, "明白。")
    return await MemoryConsolidator(app.state, app.memory, ScriptedModelClient([plan()])).consolidate_once(
        "change", today=DAY, force=True)


async def test_exact_forget_filters_memory_copies_preserves_other_project_and_restart(tmp_path):
    app = await make_app(tmp_path)
    try:
        m = app.memory
        seed(m, FACT, KEEP, OTHER)
        m.remember_user_statement(FACT, message_id=77)
        archive = m.archive_dir / "2026-10.md"
        archive.parent.mkdir(exist_ok=True)
        archive.write_text("- " + FACT + "\n- " + OTHER + "\n")
        for root in ("data/memory", "data/memory/archive"):
            assert FACT in m.search_markdown("青石", root=root)
        ctx, *_ = await app._prepare_turn_context("warm", "配置", "before")
        assert FACT in ctx.system_prompt
        assert (await forget(app)).saved_files == ("data/memory/projects.md", )
        ctx, *_ = await app._prepare_turn_context("warm", "配置", "after")
        assert "7310" not in ctx.system_prompt
        assert FACT not in m.search_markdown("青石", root="data/memory/archive")
    finally:
        await close_app(app)
    m = MemoryStore(tmp_path)
    assert FACT not in m.read_topic_snapshots() and KEEP in m.read_topic_snapshots()
    assert OTHER in m.read_topic_snapshots()
    assert "7310" not in m.read_memory_index() + m.read_recent_facts()
    for rel in ("projects.md", "facts.md", "audit.jsonl", "archive/2026-10.md"):
        assert FACT not in m.read_markdown("data/memory/" + rel)
    assert FACT not in str(m.audit_entries())
    assert not (m.archive_dir / "2026-11.md").exists()
    assert FACT not in (m.memory_dir / "projects.md").read_text()
    assert OTHER in m.read_markdown("data/memory/archive/2026-10.md")


async def test_history_summary_background_and_reconsolidation_cannot_supply_old_text(tmp_path):
    app = await make_app(tmp_path)
    try:
        seed(app.memory, FACT, KEEP)
        for cid in ("a", "b"):
            _, end = await app.state.append_turn(cid, FACT, "好的")
        await app.state.save_compaction("b", FACT + KEEP, end)
        await forget(app)
        for cid in ("a", "b", "fresh"):
            ctx, meta, *_ = await app._prepare_turn_context(cid, "青石", "check")
            assert "7310" not in str(ctx.messages)
            if cid == "b":
                assert KEEP in str(ctx.messages)
            result = await app.tools.execute("search_chat_history", json.dumps({"query": "青石", "scope": "all"}), context=meta)
            assert not result.is_error and "7310" not in result.content
        assert "7310" not in str(await app.state.recent_passive_messages("a"))
        assert "7310" not in str(await app.state.unconsolidated_messages("a"))
        assert FACT in str(await app.state.list_messages_page("a"))
        client = ScriptedModelClient(['{"memories":[]}'])
        await MemoryConsolidator(app.state, app.memory, client).consolidate_once("a", force=True)
        assert "7310" not in str(client.contexts[0])
    finally:
        await close_app(app)


@pytest.mark.parametrize("old,quote,said", [
    ("青石", QUOTE, QUOTE), (FACT, "助手说忘掉", "你好"), (FACT, "不要忘掉", "不要忘掉"),
    (FACT, "请忘掉青石", "不要这么说：请忘掉青石"), (FACT, QUOTE, QUOTE)])
async def test_rejects_ambiguous_or_unsubstantiated_forget(tmp_path, old, quote, said):
    m = MemoryStore(tmp_path)
    seed(m, FACT, KEEP)
    path = m.memory_dir / "projects.md"
    if old == FACT and quote == said == QUOTE:
        with path.open("a") as f:
            f.write("- " + FACT + "\n")
    before = path.read_bytes()
    async with await StateStore.open(tmp_path / "state/chat_history.sqlite3") as st:
        await st.append_turn("s", said, "助手说忘掉")
        with pytest.raises(ValueError):
            await MemoryConsolidator(st, m, ScriptedModelClient([plan(old, quote)])).consolidate_once("s", force=True)
        assert (await st.get_consolidation_cursor("s"))["consolidated_until_id"] == 0
    assert path.read_bytes() == before and FACT in m.read_topic_snapshots()


async def test_plain_cancellation_still_has_trace(tmp_path):
    m = MemoryStore(tmp_path)
    seed(m, FACT, KEEP)
    async with await StateStore.open(tmp_path / "s.db") as st:
        await st.append_turn("s", "取消青石端口配置。", "明白。")
        await MemoryConsolidator(st, m, ScriptedModelClient([plan(op="remove")])).consolidate_once("s", today=DAY, force=True)
    assert FACT not in m.read_topic_snapshots() and KEEP in m.read_topic_snapshots()
    assert FACT in m.search_markdown("青石", root="data/memory/archive")


@pytest.mark.parametrize("wrong", [OTHER, KEEP])
async def test_valid_request_cannot_forget_another_entity_or_retained_attribute(tmp_path, wrong):
    m = MemoryStore(tmp_path)
    seed(m, FACT, KEEP, OTHER)
    async with await StateStore.open(tmp_path / "db") as st:
        await st.append_turn("s", QUOTE, "好")
        with pytest.raises(ValueError):
            await MemoryConsolidator(st, m, ScriptedModelClient([plan(wrong)])).consolidate_once("s", force=True)
    assert all(x in m.read_topic_snapshots() for x in (FACT, KEEP, OTHER))


async def test_inflight_tool_result_and_old_write_cannot_restore_forgotten_fact(tmp_path):
    from personal_assistant.ai import Context, ToolResultMessage
    app = await make_app(tmp_path)
    try:
        seed(app.memory, FACT, KEEP)
        projector = app.context_assembler.create_turn_projector()
        ctx = Context(system_prompt=FACT, messages=(ToolResultMessage("old", "read_markdown", FACT + KEEP), ))
        await forget(app)
        projected = projector(ctx)
        assert "7310" not in str(projected) and KEEP in str(projected)
        app.memory.apply_memory_operations("projects", "甲", "乙", [{"op": "add", "text": FACT}])
        assert FACT not in (app.memory.memory_dir / "projects.md").read_text()
        assert FACT not in (tmp_path / "state/forgotten.json").read_text()
    finally:
        await close_app(app)


@pytest.mark.parametrize("prefix", ["", "请记住", "请忘掉"])
async def test_history_reindexes_after_forget_and_new_session(tmp_path, prefix):
    app = await make_app(tmp_path)
    try:
        seed(app.memory, FACT, KEEP)
        await app.state.append_turn("old", prefix + FACT, "确认")
        async def lookup():
            result = await app.tools.execute("search_chat_history", json.dumps({"query": "7310", "scope": "all"}))
            assert not result.is_error
            return result.content
        assert FACT in await lookup()
        await forget(app)
        await app.start_new_session("old")
        assert "未找到" in await lookup()
    finally:
        await close_app(app)


async def test_other_name_with_same_suffix_is_not_the_forgotten_subject(tmp_path):
    app = await make_app(tmp_path)
    try:
        seed(app.memory, FACT, KEEP, "新" + FACT)
        await forget(app)
        assert "新" + FACT in app.memory.read_topic_snapshots()
        assert "新" + FACT in MemoryStore(tmp_path).read_topic_snapshots()
    finally:
        await close_app(app)


async def test_explicit_forget_cannot_be_downgraded_to_archival_by_model(tmp_path):
    m = MemoryStore(tmp_path)
    seed(m, FACT, KEEP)
    async with await StateStore.open(tmp_path / "db") as st:
        await st.append_turn("s", QUOTE, "好")
        proposal = json.dumps({"memories": [{"topic": "projects", "operations": [{"op": "remove", "old": FACT}]}]})
        await MemoryConsolidator(st, m, ScriptedModelClient([proposal])).consolidate_once("s", force=True)
    assert not list(m.archive_dir.glob("*.md"))
    assert FACT not in m.read_memory_index() and KEEP in m.read_topic_snapshots()


async def test_ambiguous_later_reversal_is_not_authorization(tmp_path):
    app = await make_app(tmp_path)
    try:
        seed(app.memory, FACT, KEEP)
        await app.state.append_turn("s", QUOTE, "好")
        await app.state.append_turn("s", "算了，还是保留原来的配置。", "收到。")
        with pytest.raises(ValueError):
            await MemoryConsolidator(app.state, app.memory, ScriptedModelClient([plan()])).consolidate_once("s", force=True)
        assert FACT in app.memory.read_topic_snapshots()
    finally:
        await close_app(app)


async def test_rejects_request_when_another_user_edited_the_row(tmp_path):
    app = await make_app(tmp_path)
    try:
        seed(app.memory, FACT, KEEP)
        file = app.memory.memory_dir / "projects.md"
        def delayed(ctx):
            file.write_text(file.read_text().replace("[v1]", "[v2]"))
            return plan()
        await app.state.append_turn("s", QUOTE, "好")
        with pytest.raises(ValueError):
            await MemoryConsolidator(app.state, app.memory, ScriptedModelClient(delayed)).consolidate_once("s", force=True)
        assert FACT in file.read_text() and not app.memory.forgotten.revision
    finally:
        await close_app(app)


@pytest.mark.parametrize("old,quote", [
    (FACT.rstrip("。") + "；" + KEEP, QUOTE),
    (FACT, "请忘掉青石的网关端口，算了还是保留。"),
    (FACT, "请忘掉青石的网关端口吗？"),
    ("青石湾服务的网关端口为7300。", QUOTE),
    ("青石服务的网关端口备用值为7300。", "请忘掉青石的网关端口，保留网关端口备用值。"),
    (FACT, "请忘掉青石的网关端口，保留网关端口。"),
])
async def test_ambiguous_scope_does_not_erase_data(tmp_path, old, quote):
    m = MemoryStore(tmp_path)
    seed(m, old)
    async with await StateStore.open(tmp_path / "db") as st:
        await st.append_turn("s", quote, "好")
        with pytest.raises(ValueError):
            await MemoryConsolidator(st, m, ScriptedModelClient([plan(old, quote)])).consolidate_once("s", force=True)
    assert old in m.read_topic_snapshots()


@pytest.mark.parametrize(("name", "port", "city"), [
    ("霁月", "7310", "天津"), ("北桥", "7311", "无锡"), ("林海", "7312", "宜昌"), ("星湾", "7313", "青岛"),
    ("晴空", "7314", "大连"), ("南栈", "7315", "珠海"), ("云岭", "7316", "重庆"), ("飞泉", "7317", "苏州"),
])
async def test_forget_regression_cases_without_inference(tmp_path, name, port, city):
    fact = f"{name}项目的网关端口为{port}。"
    keep = f"{name}项目的部署地点为{city}。"
    quote = f"请忘掉{name}的网关端口设置，保留部署地点。"
    app = await make_app(tmp_path)
    try:
        m = app.memory
        m.apply_memory_operations("projects", "项目配置", "项目的当前约定和各项独立配置",
                                  [{"op": "add", "text": t} for t in (fact, keep)], today=DAY)
        await app.state.append_turn("write", quote, "明白了。")
        reply = ScriptedModelClient([plan(fact, quote)])
        await MemoryConsolidator(app.state, m, reply).consolidate_once("write", force=True, today=DAY)
        ctx, meta, *_ = await app._prepare_turn_context(
            "fresh", f"请列出{name}仍在使用的网络配置和部署地，省略已取消的信息。", "test"
        )
        assert port not in str(ctx)
        for tool, args in [
            ("search_markdown", {"query": name}),
            ("read_markdown", {"path": "data/memory/projects.md"}),
            ("read_markdown", {"path": "data/memory/audit.jsonl"}),
            ("search_chat_history", {"query": name, "scope": "all"}),
        ]:
            result = await app.tools.execute(tool, json.dumps(args), context=meta)
            assert not result.is_error and port not in result.content
        assert city in m.search_markdown(name)
        assert not list(m.archive_dir.glob("*.md"))
    finally:
        await close_app(app)


@pytest.mark.parametrize(("op", "quote"), [
    ("FORGET", QUOTE),
    (" Forget ", f"请忘掉{FACT}"),
])
async def test_forget_legacy_trailing_until_and_case_insensitive_op(tmp_path, op, quote):
    m = MemoryStore(tmp_path)
    path = m.memory_dir / "projects.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"# 项目\n- [2026-05-01] {FACT} (until: 2026-12-01)\n- [2026-05-01] [v1] {KEEP}\n",
        encoding="utf-8",
    )
    async with await StateStore.open(tmp_path / "db") as st:
        await st.append_turn("s", quote, "明白。")
        result = await MemoryConsolidator(
            st, m, ScriptedModelClient([plan(FACT, quote, op=op)])
        ).consolidate_once("s", today=DAY, force=True)
    assert result is not None and result.saved_files == ("data/memory/projects.md",)
    assert FACT not in path.read_text(encoding="utf-8") and FACT not in m.read_topic_snapshots()
    assert KEEP in m.read_topic_snapshots() and not list(m.archive_dir.glob("*.md"))
    assert m.forgotten.mask(FACT) != FACT


async def test_uppercase_forget_without_valid_evidence_is_rejected(tmp_path):
    m = MemoryStore(tmp_path)
    seed(m, FACT, KEEP)
    path = m.memory_dir / "projects.md"
    before = path.read_bytes()
    async with await StateStore.open(tmp_path / "db") as st:
        await st.append_turn("s", "你好", "你好。")
        with pytest.raises(ValueError):
            await MemoryConsolidator(
                st, m, ScriptedModelClient([plan(FACT, QUOTE, op=" FORGET ")])
            ).consolidate_once("s", today=DAY, force=True)
        assert (await st.get_consolidation_cursor("s"))["consolidated_until_id"] == 0
    assert path.read_bytes() == before and not m.forgotten.revision


@pytest.mark.parametrize("copy_line", [
    f"- [2026-05-01 12:00] (msg#7310) {FACT}",
    f"- [2026-05-01] {FACT} (until: 2026-12-01)",
])
@pytest.mark.parametrize("quote", [QUOTE, f"请忘掉{FACT}"])
async def test_forget_rejects_cross_format_duplicate_bodies(tmp_path, copy_line, quote):
    m = MemoryStore(tmp_path)
    path = m.memory_dir / "projects.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"# 项目\n{copy_line}\n- [2026-05-02] [v1] {FACT}\n- [2026-05-02] [v1] {KEEP}\n",
        encoding="utf-8",
    )
    before = path.read_bytes()
    async with await StateStore.open(tmp_path / "db") as st:
        await st.append_turn("s", quote, "明白。")
        with pytest.raises(ValueError):
            await MemoryConsolidator(
                st, m, ScriptedModelClient([plan(FACT, quote)])
            ).consolidate_once("s", today=DAY, force=True)
        assert (await st.get_consolidation_cursor("s"))["consolidated_until_id"] == 0
    assert path.read_bytes() == before and not m.forgotten.revision
