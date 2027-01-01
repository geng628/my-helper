"""用真实的历史库、脚本化的模型验证公开题库的输入和判分协议。"""
from pathlib import Path

import pytest

from evals.memory_eval import _run_eval_session, evaluate_memory
from evals.public_benchmarks import convert_locomo_for_memory, convert_longmemeval_item
from evals.rescore import score_records
from plugins.tools.history_tools import execute_search_chat_history
from tests._fakes import ScriptedModelClient
from tests.test_rescore import result


def sample(kind="temporal-reasoning", key="test"):
    return convert_longmemeval_item(dict(
        question_id=key, question_type=kind, question="How long?", answer="30 days",
        question_date="2023/06/01", haystack_dates=["2023/04/20", "2023/03/11"],
        haystack_sessions=[[{"role": "user", "content": topic}, {"role": "assistant", "content": "OK"}]
                           for topic in ("AlpineApril", "AlpineMarch")]))


@pytest.mark.asyncio
async def test_search_returns_each_original_session_date(tmp_path):
    sc = sample()
    model = ScriptedModelClient(['{"memories":[]}', '{"memories":[]}'])
    _, reasons, _, _, exc = await _run_eval_session(
        data_root=tmp_path, llm=model, consolidator_llm=model, cfg_path=None,
        project_root=Path.cwd(), tools_config=None, spec=sc, steps=sc["steps"][:-1])
    assert not exc and not reasons
    db = next(tmp_path.rglob("chat_history.sqlite3"))
    for word, day in [("AlpineMarch", "2023-03-11"), ("AlpineApril", "2023-04-20")]:
        assert day in await execute_search_chat_history(db, word)


def test_shared_public_history_uses_the_same_day_as_consolidation():
    sc, = convert_locomo_for_memory([dict(conversation=dict(
        session_1_date_time="9:00 am on 12 March, 2023", session_1=[dict(speaker="X", text="test")]),
        qa=[dict(question="q", answer="a", category=4, evidence=[])])])
    seed, cons = sc["shared_setup"]["steps"]
    assert seed["today"] == cons["today"] == "2023-03-12"
    assert "expect_tools_any" not in sc["steps"][-1]


@pytest.mark.parametrize(("kind", "key", "rule"), [
    ("temporal-reasoning", "time", "one unit"),
    ("knowledge-update", "update", "superseded"),
    ("single-session-preference", "pref", "personal information"),
    ("single-session-user", "user", "intermediate"),
    ("single-session-assistant", "bot", "intermediate"),
    ("multi-session", "multi", "intermediate"),
    ("temporal-reasoning", "time_abs", "unanswerable"),
])
def test_longmemeval_dispatch_and_no_tool_answer(tmp_path, kind, key, rule):
    sc = sample(kind, key)
    model = ScriptedModelClient(['{"memories":[]}', '{"memories":[]}', "about a month"])
    judge = ScriptedModelClient(["Yes."])
    report = evaluate_memory(model, [sc], judge_llm=judge, config_path=tmp_path / "none.json")
    ctx, = judge.contexts
    assert rule in ctx.messages[0].content and not ctx.tools
    assert report["judge"]["prompt_version"] == "lme-qa-v1"
    assert report["scenarios"][0]["passed"]
    score, = score_records([sc], report)["scenarios"]
    assert score["answer"] and score["delivery"] and not score["retrieval"]
    assert score["tools"] is None


@pytest.mark.parametrize(("calls", "retrieved"), [
    (["search_chat_history"], True), (["read_markdown"], True), (["web_search"], False), ([], False),
])
def test_retrieval_is_a_diagnostic(calls, retrieved):
    sc = sample()
    row = result(sc["id"], tools=calls, judge=True)
    row["category"] = sc["category"]
    row["steps"][0]["step"] = len(sc["steps"])
    outcome, = score_records([sc], {"scenarios": [row]})["scenarios"]
    assert outcome["retrieval"] is retrieved and outcome["delivery"]


def test_original_six_types_include_abstentions_without_double_counting():
    kinds = ["knowledge-update", "multi-session", "single-session-user", "single-session-assistant",
             "single-session-preference", "temporal-reasoning"]
    specs = [sample(k, k) for k in kinds] + [sample(kinds[-1], "other_abs")]
    records = []
    for sc in specs:
        row = result(sc["id"], judge=sc["category"] != "abstention")
        row["category"] = sc["category"]
        row["steps"][0]["step"] = len(sc["steps"])
        records.append(row)
    qa = score_records(specs, {"scenarios": records})["summary"]["longmemeval"]
    assert qa["overall"]["rate"] == 6 / 7 and qa["task_average"] == pytest.approx(11 / 12)
    assert qa["by_type"]["temporal-reasoning"]["rate"] == 0.5 and qa["abstention"]["rate"] == 0
    records.pop()
    partial = score_records(specs, {"scenarios": records})["summary"]["longmemeval"]
    assert partial["task_average"] is None and partial["overall"]["scored"] == 6


def test_invalid_judge_reply_is_unscored(tmp_path):
    sc = sample()
    report = evaluate_memory(ScriptedModelClient(['{"memories":[]}', '{"memories":[]}', "hello"]),
                             [sc], judge_llm=ScriptedModelClient(["not yes or no"]),
                             config_path=tmp_path / "none.json")
    row, = score_records([sc], report)["scenarios"]
    assert row["status"] == "insufficient_record" and row["answer"] is None


def test_old_undated_public_input_stops_before_model(tmp_path):
    sc = sample()
    sc["steps"][0].pop("today", None)
    with pytest.raises(ValueError, match="日期"):
        evaluate_memory(ScriptedModelClient([]), [sc], config_path=tmp_path / "none.json")
