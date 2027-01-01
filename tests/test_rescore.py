"""离线重评的验收用例，使用合成回答及固定历史记录。"""
from __future__ import annotations

import json
import pytest

from evals import cli
from evals.public_benchmarks import convert_locomo_for_memory, convert_longmemeval_item


def case(qid="a", **checks):
    return {"id": qid, "category": "test", "steps": [{"action": "ask", "message": "query", **checks}]}


def result(qid="a", text="yes", *, why=(), tools=(), judge=None):
    step = dict(step=1, action="ask", reply=text, tool_calls=list(tools), check_failures=list(why))
    if judge is not None:
        step["judge"] = {"mode": "llm_judge", "correct": judge}
    return dict(id=qid, category="test", passed=not why, steps=[step],
                reasons=[f"step#1 {r}" for r in why])


def files(tmp_path, samples, rows):
    cases, report = tmp_path / "cases.jsonl", tmp_path / "run.json"
    cases.write_text("".join(json.dumps(s) + "\n" for s in samples))
    report.write_text(json.dumps(dict(mode="memory", scenarios=rows, git_commit="abc123")))
    return cases, report


def replay(tmp_path, samples, rows, *extra):
    cases, report = files(tmp_path, samples, rows)
    out = tmp_path / "score.json"
    assert cli.main(["--mode", "rescore", "--cases", str(cases), "--report", str(report),
                     "--output", str(out), *extra]) == 0
    return json.loads(out.read_text())


@pytest.mark.parametrize("text,key", [("12,000", "12000"), ("下午 3 点", "3点"),
                                      ("2026 年 11 月 25 日", "11月25日"), ("1,234,567", "1234567")])
def test_format_can_change_answer_without_discarding_original(tmp_path, text, key):
    s = replay(tmp_path, [case(must_include=[key])], [result(text=text, why=["must_include 缺失"])])
    row, = s["scenarios"]
    assert row["original"] is False and row["normalized"] is True and row["answer"] is True


@pytest.mark.parametrize("text,key", [("12,00", "1200"), ("112,000", "12000"), ("1 200", "1200")])
def test_bad_numbers_do_not_pass(tmp_path, text, key):
    s = replay(tmp_path, [case(must_include=[key])], [result(text=text, why=["must_include 缺失"])])
    assert s["scenarios"][0]["answer"] is False


def test_no_inference_and_gates_stay_separate(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("离线重评不能读取环境配置或构造模型")
    for attr in ("load_dotenv", "_load_tools_config", "_build_eval_llm", "evaluate_memory"):
        monkeypatch.setattr(cli, attr, forbidden)
    s = replay(tmp_path, [case(expect_tools_any=["read"], must_include=["12000"],
                              file_checks=[{"path": "memory"}])],
               [result(text="12,000", why=["must_include 缺失", "expect_tools_any 缺失", "file_checks(x) 缺失"])])
    row, = s["scenarios"]
    assert row["answer"] and not row["tools"] and not row["files"] and not row["normalized"]
    assert "12,000" not in json.dumps(s)


def test_multi_ask_and_negative_constraints(tmp_path):
    spec = case(must_include_any=["3点", "15:00"])
    spec["steps"].append({"action": "ask", "message": "next", "must_not_include": ["7310"]})
    row = result(text="3 点", why=["must_include_any 缺失"])
    row["steps"].append(dict(result(text="7,310")["steps"][0], step=2))
    score = replay(tmp_path, [spec], [row])
    assert not score["scenarios"][0]["answer"] and not score["scenarios"][0]["normalized"]


def test_shared_and_api_failures_are_not_wrong_answers(tmp_path):
    specs = [case(c, must_include=["yes"]) for c in "abcde"]
    rows = [dict(id=c, passed=False, steps=[], category="test", reasons=[msg]) for c, msg in zip(
        "abc", ["scenario_exception: shared_setup(g) failed: input", "scenario_exception: shared_setup(g) failed: input",
                "scenario_exception: RuntimeError: HTTP 429: Too Many Requests"])]
    for obj in specs[:2]:
        obj.update(shared_group="g", shared_setup={"steps": [{"action": "seed_history"}]})
    for obj in rows[:2]:
        obj["shared_group"] = "g"
    score = replay(tmp_path, specs, rows + [result("d")])
    assert score["summary"]["statuses"] == {"setup_failed": 2, "service_error": 1, "answered": 1, "missing": 1}
    assert score["summary"]["failed_setups"] == 1
    assert score["summary"]["answer"] == {"passed": 1, "scored": 1, "rate": 1.0}


def test_reject_duplicate_unknown_and_wrong_hash(tmp_path):
    from evals.rescore import rescore
    for bad in ([result(), result()], [result("other")]):
        cases, report = files(tmp_path, [case()], bad)
        with pytest.raises(ValueError):
            rescore(cases, report)
    for field in ({"input_sha256": "wrong"}, {"scenarios": [dict(result(), category="wrong")]}):
        cases, report = files(tmp_path, [case()], [result()])
        report.write_text(json.dumps({**json.loads(report.read_text()), **field}))
        with pytest.raises(ValueError):
            rescore(cases, report)


def test_old_files_cannot_be_overwritten(tmp_path):
    cases, report = files(tmp_path, [case()], [result()])
    before = report.read_bytes()
    with pytest.raises((ValueError, FileExistsError)):
        cli.main(["--mode", "rescore", "--report", str(report), "--cases", str(cases), "--output", str(report)])
    assert report.read_bytes() == before


def test_offline_flag_cannot_accidentally_start_memory_run(monkeypatch):
    monkeypatch.setattr(cli, "_load_tools_config", lambda *a: pytest.fail("reached model loader"))
    with pytest.raises(ValueError, match="rescore"):
        cli.main(["--mode", "memory", "--offline"])


def test_longmemeval_hypothesis_and_bound_label(tmp_path):
    from evals.rescore import rescore
    q = dict(case("lme-qa_abs", expected_answer="no", is_abstention=True), source="longmemeval")
    cases, report = files(tmp_path, [q], [result(q["id"], "unknown", judge=True)])
    hyp, labels = tmp_path / "hyp.jsonl", tmp_path / "judge.jsonl"
    row, = rescore(cases, report, export_lme=hyp)["scenarios"]
    assert row["answer"] and row["lme_label"] is None
    item = json.loads(hyp.read_text())
    assert item == {"question_id": "qa_abs", "hypothesis": "unknown"}
    item["autoeval_label"] = {"model": "external", "label": False}
    labels.write_text(json.dumps(item))
    assert rescore(cases, report, lme_labels=labels)["scenarios"][0]["lme_label"] is False
    labels.write_text(json.dumps(dict(item, hypothesis="a different reply")))
    with pytest.raises(ValueError):
        rescore(cases, report, lme_labels=labels)


def test_long_public_sessions_cover_the_tail():
    msgs = [{"role": ("user" if i % 2 == 0 else "assistant"), "content": str(i)} for i in range(40)]
    turns = [dict(speaker=r["role"], text=r["content"], dia_id=f"D1:{i}") for i, r in enumerate(msgs)]
    sc, = convert_locomo_for_memory([{"conversation":{"speaker_a":"user","session_1":turns},
        "qa":[{"category":4,"question":"last","answer":"39","evidence":["D1:39"]}]}])
    assert sc["shared_setup"]["policy"]["max_batch_messages"] >= 40
    assert sc["evidence"] == ["D1:39"]
    lme = convert_longmemeval_item(dict(question_id="id", question_type="multi-session", question="q",
        answer="a", question_date="2023/02/03", haystack_sessions=[msgs], haystack_dates=["2023/02/02"]))
    assert lme["policy"]["max_batch_messages"] >= 40


def test_locomo_adversarial():
    from evals.rescore import locomo_score
    assert locomo_score("adversarial", "not mentioned in context", "x") == 1
    assert locomo_score("adversarial", "unknown", "x") == 0


def test_locomo_f1():
    pytest.importorskip("nltk", reason="可选的 LoCoMo 英文词干工具")
    from evals.rescore import locomo_score
    assert locomo_score("temporal", "the birds and running", "bird run") == 1
    assert locomo_score("multi-hop", "red", "red, blue") == 0.5
    assert locomo_score("open-domain", "red", "red; blue") == 1
    assert locomo_score("single-hop", "red red blue", "red") == 0.5


def test_recorded_judgment_cannot_override_other_gates(tmp_path):
    spec = case("lme-1", expected_answer="sample", expect_tools_any=["read_markdown"])
    bad = result("lme-1", why=["expect_tools_any 未命中"], judge=True)
    s = replay(tmp_path, [spec], [bad])
    assert s["summary"]["answer"]["passed"] == 1
    assert s["summary"]["tools"]["passed"] == 0
    assert s["summary"]["normalized"]["passed"] == 0


def test_unmet_setup_has_no_answer_but_counts_against_delivery(tmp_path):
    rows = [dict(id="a", passed=False, steps=[], reasons=["scenario_exception: MemoryPlanError: rejected"])]
    s = replay(tmp_path, [case()], rows)
    assert s["summary"]["delivery"] == dict(passed=0, scored=1, rate=0)
    assert s["summary"]["answer"]["rate"] is None


def test_incomplete_or_invalid_judgment_has_no_score(tmp_path):
    spec = case(expected_answer="sample")
    record = result(judge=False, why=["judge 判定未通过"])
    record["steps"][0]["judge"]["reason"] = "Judge 输出解析失败：example"
    r = replay(tmp_path, [spec], [record])
    assert r["summary"]["answer"]["scored"] == 0
    assert r["summary"]["statuses"] == {"insufficient_record": 1}


def test_full_public_seed_does_not_drop_evidence(tmp_path):
    from evals.memory_eval import evaluate_memory
    from tests._fakes import ScriptedModelClient

    turns = [{"speaker": "a" if i % 2 == 0 else "b", "text": f"token{i}"} for i in range(39)]
    sample, = convert_locomo_for_memory([{"conversation": {"speaker_a": "a", "session_1": turns},
        "qa": [{"category": 4, "question": "last", "answer": "token38", "evidence": []}]}])
    model = ScriptedModelClient(['{"memories":[]}', "token38"])
    good = evaluate_memory(model, [sample], config_path=tmp_path / "none.json")
    assert good["shared_setups"][sample["shared_group"]]["consolidated_messages"] == 39
    assert "token38" in str(model.contexts[0])
    sample["shared_setup"]["policy"]["max_batch_messages"] = 24
    short = ScriptedModelClient(['{"memories":[]}', "token38"])
    bad = evaluate_memory(short, [sample], config_path=tmp_path / "none.json")
    assert bad["shared_setups"][sample["shared_group"]].get("exception") and short.calls == 1


def test_full_answer_summary_cannot_hide_unanswered_rows(tmp_path):
    # 旧报告里的错误状态也应与有回答但出错的样本区分。
    raw = [dict(id="a", passed=False, reasons=["scenario_exception: TimeoutError: x"], steps=[]),
           result("b", text="")]
    score = replay(tmp_path, [case("a"), case("b", must_include=["yes"])], raw)
    assert score["summary"]["delivery"]["scored"] == 1
    assert score["summary"]["statuses"] == {"service_error": 1, "empty_reply": 1}
    assert score["summary"]["answer"]["rate"] is None


def test_invalid_boolean_never_scores_as_true():
    from evals.memory_eval import judge_answer
    from tests._fakes import ScriptedModelClient
    judge = ScriptedModelClient(['{"correct":"false"}'])
    result = judge_answer(judge, "q", "gold", "bad")
    assert result.get("parse_error") and not result["correct"]


def test_future_reports_and_offline_share_same_scorecard(tmp_path, monkeypatch):
    from tests._fakes import ScriptedModelClient
    cases, _ = files(tmp_path, [case(must_include=["12000"])], [])
    report = tmp_path / "future.json"
    fake = ScriptedModelClient(["12,000, as of today."])
    monkeypatch.setattr(cli, "_build_eval_llm", lambda *a: fake)
    monkeypatch.setattr(cli, "_load_tools_config", lambda p: (tmp_path / "none.json", None))
    cli.main(["--mode", "memory", "--cases", str(cases), "--config", str(tmp_path / "none.json"),
              "--no-judge", "--output", str(report)])
    fresh = json.loads(report.read_text())
    assert fresh["summary"]["passed_scenarios"] == 1
    assert fresh["summary"]["layers"]["answer"]["passed"] == 1
    from evals.rescore import rescore
    again = rescore(cases, report)
    assert again["input_verified"] and again["summary"] == fresh["summary"]["layers"]


def test_pair_by_id_and_keep_setup_blocked_out_of_qa(tmp_path):
    cases, run = files(tmp_path, [case(c, must_include=["yes"]) for c in "abc"],
                       [result("a"), result("b"), result("c")])
    second = tmp_path / "other.json"
    second.write_text(json.dumps(dict(mode="memory", scenarios=[
        dict(id="c", category="test", passed=False, steps=[], reasons=["scenario_exception: MemoryPlanError"]),
        result("a", "no", why=["must_include 缺失"]),
    ])))
    out = tmp_path / "paired.json"
    cli.main(["--mode", "rescore", "--report", str(run), "--compare-report", str(second),
              "--cases", str(cases), "--output", str(out)])
    summary = json.loads(out.read_text())["comparison"]["paired"]
    assert summary["answer"]["n"] == 1 and summary["answer"]["left_only"] == 1
    assert summary["delivery"]["n"] == 2 and summary["delivery"]["left_only"] == 2
    assert summary["total"] == 3


def test_no_unbound_label_or_invalid_judge(tmp_path):
    from evals.rescore import rescore
    q = dict(case("lme-1", expected_answer="a"), source="longmemeval")
    cases, report = files(tmp_path, [q], [result(q["id"], "a", judge=True)])
    labels = tmp_path / "wrong.jsonl"
    labels.write_text(json.dumps({"question_id":"2","hypothesis":"a","autoeval_label":{"label":True,"model":"fixed"}}))
    with pytest.raises(ValueError):
        rescore(cases, report, lme_labels=labels)


@pytest.mark.parametrize(("reply", "key"), [
    ("下午 13 点", "3点"), ("2026 年 11 月 25 日", "1月25日"),
    ("112,000元", "12000元"), ("编码 73101", "编码 7310"),
])
def test_mixed_numeric_keys_do_not_match_parts_of_longer_numbers(reply, key):
    from evals.memory_eval import answer_failures
    assert answer_failures({"must_include": [key]}, reply)
    assert not answer_failures({"must_not_include": [key]}, reply)


def test_invalid_judge_does_not_erase_observed_tool_or_file_checks(tmp_path):
    spec = case(expected_answer="sample", expect_tools_any=["read"], file_checks=[{"path": "memory"}])
    record = result(judge=False, why=["judge 判定未通过", "expect_tools_any 未命中"])
    record["steps"][0]["judge"]["parse_error"] = True
    s = replay(tmp_path, [spec], [record])["summary"]
    assert s["answer"]["scored"] == 0
    assert s["tools"]["scored"] == 1 and s["tools"]["passed"] == 0
    assert s["files"]["scored"] == s["files"]["passed"] == 1


def test_missing_shared_group_cannot_be_inferred_from_input(tmp_path):
    spec = dict(case(must_include=["yes"]), shared_group="A", shared_setup={"steps":[{"action":"seed_history"}]})
    with pytest.raises(ValueError, match="共享组"):
        replay(tmp_path, [spec], [result()])
