"""回归检查使用仓内公开样例和合成记录，不需要线上模型。"""
import hashlib
import json
from pathlib import Path

import pytest

from evals import cli
from evals.public_benchmarks import convert_longmemeval_item
from tests.test_rescore import case, result


def item(key, category="temporal-reasoning", *, question=None, sid=None, text=None):
    return dict(question_id=key, question_type=category, question=question or key, answer="yes",
                question_date="2023/02/03", haystack_dates=["2023/02/02"],
                haystack_sessions=[[{"role": "user", "content": text or key}]],
                haystack_session_ids=[sid or key], answer_session_ids=[sid or key])


def holdout(tmp_path, raw, dest):
    pool, used = tmp_path / "pool.json", tmp_path / "used.jsonl"
    pool.write_text(json.dumps(raw))
    used.write_text(json.dumps(convert_longmemeval_item(item("seen"))))
    return cli.main(["--mode", "holdout", "--offline", "--cases", str(pool), "--exclude-cases",
                     str(used), "--per-category", "1", "--output", str(dest)])


def test_holdout_disjoint_reproducible_and_locked(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "load_dotenv", lambda: pytest.fail("读取了模型配置"))
    pool = [item("seen"), item("gpt4_seen"), item("alt", question=" SEEN "),
            item("sid", sid="seen"), item("clone", text="SEEN"), item("free"),
            item("other", "multi-session"), item("more", "multi-session")]
    first, second = tmp_path / "first", tmp_path / "second"
    assert holdout(tmp_path, pool, first) == holdout(tmp_path, pool[::-1], second) == 0
    manifest = json.loads((first / "manifest.json").read_text())
    data = (first / "cases.jsonl").read_bytes()
    assert manifest["input_sha256"] == hashlib.sha256(data).hexdigest()
    assert data == (second / "cases.jsonl").read_bytes()
    assert manifest["by_category"] == {"temporal-reasoning": 1, "multi-session": 1}
    assert "free" in {json.loads(line)["question_id"] for line in data.splitlines()}
    with pytest.raises(FileExistsError):
        holdout(tmp_path, pool, first)


@pytest.mark.parametrize("pool", [
    [item("unseen")], [item("seen"), item("seen")], [item("seen"), item("seen_abs")],
    [item("seen"), item("one"), item("two", "multi-session", text="one")],
    [item("seen"), dict(item("one"), haystack_session_ids=["conflict"])],
])
def test_holdout_never_backfills_or_ignores_bad_history(tmp_path, pool):
    with pytest.raises(ValueError):
        holdout(tmp_path, pool, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def compare(tmp_path, rounds, *, shared=None, change=None, legacy=False):
    keys = [str(i) for i in range(len(rounds[0]))]
    specs = [case(key, must_include=["yes"]) for key in keys]
    if shared:
        for s in specs:
            messages = [{"role": "user", "content": "shared evidence" if shared == "history" else s["id"]}]
            s.update(shared_group=s["id"] if shared == "history" else "one",
                     shared_setup={"steps": [dict(action="seed_history", messages=messages)]})
    cases, out = tmp_path / "cases.jsonl", tmp_path / "comparison.json"
    cases.write_text("".join(json.dumps(s) + "\n" for s in specs))
    digest = hashlib.sha256(cases.read_bytes()).hexdigest()
    args = ["--mode", "regression", "--offline", "--cases", str(cases), "--output", str(out)]
    archive = {}
    for n, deltas in enumerate(rounds):
        args.append("--pair")
        for side, commit in enumerate(["a" * 40, "b" * 40]):
            rows = []
            for key, d in zip(keys, deltas, strict=True):
                row = result(key, "no" if d == (1 if not side else -1) else "yes")
                if shared:
                    row["shared_group"] = key if shared == "history" else "one"
                rows.append(row)
            report = dict(mode="memory", model="runner", git_commit=commit, input_sha256=digest,
                          timestamp=n, scenarios=rows[::-1] if side else rows, judge={"enabled": False})
            if legacy:
                report.pop("input_sha256")
                report["git_commit"] = "unknown"
            if change and side:
                change(report)
            path = tmp_path / f"run-{n}-{side}.json"
            path.write_text(json.dumps(report))
            archive[path.stem] = dict(sha=commit, cases_sha256=digest,
                                      report_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            args.append(str(path))
    if legacy:
        index = tmp_path / "index.json"
        index.write_text(json.dumps({"raw": archive}))
        args.extend(["--archive", str(index)])
    rc = cli.main(args)
    return rc, json.loads(out.read_text())


def test_paired_gate_counts_trials_once_and_uses_two_tails(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "load_dotenv", lambda: pytest.fail("不应读取环境"))
    rc, r = compare(tmp_path, [[-1] * 6 + [0]] * 2, legacy=True)
    assert rc == 1 and r["decision"] == "regression"
    assert (r["pairs"], r["units"], r["losses"]) == (14, 7, 12)
    assert r["delta"] == pytest.approx(-6 / 7)
    assert r["p_value"] == 2 / 64 and r["ci95"][1] < 0
    assert len(r["changes"]) == 12 and "reply" not in json.dumps(r)


@pytest.mark.parametrize(("deltas", "p_value"), [
    ([[1] * 6], 2 / 64), ([[0, 0]], 1), ([[1, -1, 0], [1, 0, -1]], 1),
    ([[-1, 1, -1], [-1, 0, -1]], 0.5),
])
def test_non_regression_and_exact_mixed_weights(tmp_path, deltas, p_value):
    rc, r = compare(tmp_path, deltas)
    assert rc == 0 and r["p_value"] == p_value
    assert r["decision"] == ("improvement" if p_value < .05 else "inconclusive")


@pytest.mark.parametrize("shared", ["name", "history"])
def test_shared_dialogue_not_independent_trials(tmp_path, shared):
    rc, r = compare(tmp_path, [[-1] * 20], shared=shared)
    assert rc == 2 and r["units"] == 1
    assert r["decision"] == "insufficient" and r["p_value"] is r["ci95"] is None


def test_partial_coverage_does_not_pass(tmp_path):
    rc, r = compare(tmp_path, [[-1] * 8], change=lambda x: x["scenarios"].pop())
    assert rc == 2 and r["pairs"] == 7 and r["expected_pairs"] == 8
    assert r["p_value"] is None and r["statuses"]["candidate"]["missing"] == 1


@pytest.mark.parametrize("update", [
    {"input_sha256": None}, {"model": "other"}, {"judge": {"enabled": True}},
    {"git_commit": "unknown"}, {"input_sha256": "changed"},
])
def test_regression_rejects_unverified_or_mixed_runs(tmp_path, update):
    with pytest.raises(ValueError):
        compare(tmp_path, [[1, 1]], change=lambda r: r.update(update))


def test_duplicate_run_does_not_manufacture_pairs(tmp_path):
    with pytest.raises(ValueError, match="重复"):
        compare(tmp_path, [[1, 0]] * 2, change=lambda r: r.update(timestamp=0))


def test_fts5_against_public_baseline(tmp_path):
    # 总分相同也可能有一题修复、一题退化。主干 defd09f 的逐题基线仅包含两个公开未命中项。
    cases = Path("evals/sample_cases.jsonl")
    assert hashlib.sha256(cases.read_bytes()).hexdigest() == "db89dd80449a14e14437b15ae5dd2b40bc06cd86a0be2aaba7dea47fbfb3ddd5"
    path = tmp_path / "search.json"
    assert cli.main(["--mode", "search", "--offline", "--retriever", "fts5_bm25",
                     "--cases", str(cases), "--output", str(path)]) == 0
    rows = json.loads(path.read_text())["cases"]
    assert {x["id"] for x in rows} == {json.loads(s)["id"] for s in cases.read_text().splitlines() if s}
    assert {x["id"] for x in rows if not x["passed"]} <= {"para-search-fallback", "multi-honest-eval-discipline"}


def test_batch_includes_incomplete_tests_in_holm_family(tmp_path):
    compare(tmp_path, [[-1] * 6])
    job = dict(name="one", cases="cases.jsonl", pairs=[["run-0-0.json", "run-0-1.json"]])
    second = json.loads((tmp_path / "run-0-1.json").read_text())
    second["scenarios"].pop()
    (tmp_path / "missing.json").write_text(json.dumps(second))
    plan, out = tmp_path / "plan.json", tmp_path / "batch.json"
    plan.write_text(json.dumps([job, dict(job, name="two", pairs=[["run-0-0.json", "missing.json"]])]))
    assert cli.main(["--mode", "regression", "--plan", str(plan), "--output", str(out)]) == 2
    r = json.loads(out.read_text())
    assert r["comparisons"]["one"]["p_adjusted"] == 0.0625
    assert r["comparisons"]["one"]["decision"] == "inconclusive"
    assert r["comparisons"]["two"]["p_adjusted"] is None


def test_overlap_is_transitive_even_across_distinct_question_ids():
    from evals.regression import _units
    a, b, c, d = (convert_longmemeval_item(item(k)) for k in "abcd")
    a["answer_session_ids"] = ["b"]
    c["steps"][0]["messages"] = b["steps"][0]["messages"]
    groups = _units([a, b, c, d])
    assert groups["lme-a"] == groups["lme-b"] == groups["lme-c"] != groups["lme-d"]


@pytest.mark.parametrize("flags", [
    ["--mode", "memory", "--pair", "a", "b"],
    ["--mode", "regression", "--plan", "file", "--cases", "cases", "--output", "out"],
    ["--mode", "holdout", "--cases", "file", "--output", "out", "--max-cases", "3"],
])
def test_mixed_flags_fail_before_config(flags, monkeypatch):
    monkeypatch.setattr(cli, "load_dotenv", lambda: pytest.fail("读取配置"))
    with pytest.raises(ValueError):
        cli.main(flags)
