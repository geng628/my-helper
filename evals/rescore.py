"""历史评测的无推理重评。答案、工程断言、样本缺失及官方格式指标各自保留分母。"""
from __future__ import annotations

import hashlib
import json
import re
import string
from collections import Counter
from functools import lru_cache
from pathlib import Path
from statistics import mean
from typing import Any

from evals.common import current_git_commit
from evals.longmemeval import TASKS
from evals.memory_eval import answer_failures, load_scenarios

_RETRIEVAL = {"search_chat_history", "search_markdown", "read_markdown", "list_files"}
_KEYWORDS = ("must_include", "must_include_any", "must_not_include")
# 旧版只有带步骤编号的断言文本。只替换可从回答重算的检查，未知失败一律保留。
_LEXICAL = re.compile(r"^step#(\d+) must_(?:include(?:_any)?|not_include) ")
_SERVICE = re.compile(r"^scenario_exception: (?:RuntimeError: (?:HTTP (?:4\d\d|5\d\d):|upstream: \d+)|"
                      r"(?:ConnectError|ReadTimeout|TimeoutError|TransportError|ConnectionResetError):)")


# 与 LoCoMo 作者的 evaluation.py 对齐。只有显式选择该指标才需要独立的词干工具。
@lru_cache(maxsize=1)
def _porter() -> Any:
    try:
        from nltk.stem import PorterStemmer
    except ImportError as exc:
        raise ValueError("--locomo-f1 需要本地 nltk，请在独立评测环境中预装") from exc
    return PorterStemmer()


# 公开脚本对英文分词、冠词和词干有明确约定，保留它的局限，不翻译答案。
def _tokens(text: str) -> Counter[str]:
    import regex

    plain = text.lower().translate(str.maketrans("", "", string.punctuation))
    terms = regex.sub(r"\b(?:a|an|the|and)\b", " ", plain).split()
    return Counter(_porter().stem(w) for w in terms)


# 多跳题对每个标准答案片段分别找最佳匹配，不能把多个答案合成一个长字符串算重合率。
def locomo_score(category: str, prediction: str, reference: str) -> float:
    if category == "adversarial":
        return float(any(s in prediction.lower() for s in ("no information available", "not mentioned")))
    if category not in {"multi-hop", "open-domain", "single-hop", "temporal"}:
        raise ValueError(f"未知 LoCoMo 题型 {category}")
    _porter()
    if category == "open-domain":
        reference = reference.partition(";")[0].strip()
    guesses = prediction.split(",") if category == "multi-hop" else [prediction]
    answers = reference.split(",") if category == "multi-hop" else [reference]
    candidates = [_tokens(part) for part in guesses]
    scores = []
    for item in answers:
        gold = _tokens(item)
        scores.append(max(2 * (gold & c).total() / max(1, gold.total() + c.total()) for c in candidates))
    return mean(scores)


# 统计比率必须附带样本量。没有可判项时显示空值，不给 0 分或满分。
def _rate(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    values = [row[field] for row in rows if row.get(field) is not None]
    return {"passed": sum(values), "scored": len(values), "rate": mean(values) if values else None}


# 按题聚合并单列共享初始化故障。成百条受影响的 QA 不能当作独立初始化实验。
def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    locomo = [r["locomo_qa"] for r in rows if r.get("locomo_qa") is not None]
    return {
        "total": len(rows),
        "statuses": dict(Counter(r["status"] for r in rows)),
        "failed_setups": len({r["shared_group"] for r in rows if r["status"] == "setup_failed"}),
        "shared_groups": len({r["shared_group"] for r in rows if r["shared_group"]}),
        "delivery": _rate(rows, "delivery"),
        **{key: _rate(rows, key) for key in ("original", "normalized", "answer", "tools", "retrieval", "files", "lme_label")},
        "locomo_qa": {"scored": len(locomo), "mean": mean(locomo) if locomo else None},
    }


# 原始报告可能来自旧版本，必须保留原来判错的原因类型，不能从空步骤猜测回答内容。
def _status(record: dict[str, Any], reasons: list[str]) -> str:
    for why in reasons:
        if why.startswith("scenario_exception: shared_setup("):
            return "setup_failed"
        if _SERVICE.match(why):
            return "service_error"
        if why.startswith("scenario_exception:"):
            return "execution_error"
    return "answered" if any(s["action"] == "ask" for s in record["steps"]) else "no_answer"


# 同题有多个提问时按步号对齐，拒绝错位重放。单独标注旧裁判来源，不能冒充新裁判。
def _score(
    spec: dict[str, Any], record: dict[str, Any], *, locomo_f1: bool,
    hypotheses: dict[str, str], labels: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    ident = spec["id"]
    category = str(spec.get("category") or "uncategorized").strip() or "uncategorized"
    group = spec.get("shared_group")
    row: dict[str, Any] = dict(id=ident, category=category, shared_group=group,
                               status="missing", original=None, normalized=None, answer=None,
                               files=None, tools=None, locomo_qa=None, lme_label=None, asks=[])
    if spec.get("source") == "longmemeval":
        row["question_type"] = spec.get("question_type")
        row["is_abstention"] = any(t.get("is_abstention") for t in spec["steps"])
    if not record:
        return row
    if record.get("category", category) != category or record.get("shared_group") != group:
        raise ValueError(f"{ident} 的题型或共享组不匹配")
    if not isinstance(record.get("passed"), bool) or not isinstance(record.get("steps"), list):
        raise ValueError(f"{ident} 缺少有效结果")
    reasons = record["reasons"]
    if not isinstance(reasons, list) or not all(isinstance(r, str) for r in reasons):
        raise ValueError(f"{ident} 缺少失败原因列表")
    row.update(status=_status(record, reasons), original=record["passed"])
    if row["status"] != "answered":
        return row
    expected = {n: s for n, s in enumerate(spec["steps"], 1) if s.get("action") == "ask"}
    observed = [s for s in record["steps"] if s["action"] == "ask"]
    if [s.get("step") for s in observed] != list(expected):
        raise ValueError(f"{ident} 提问步号不一致")
    # 回查聊天记录和检索文件都属于检索行为；只观察是否发起调用，不能推断命中。
    if observed and all(isinstance(step.get("tool_calls"), list) for step in observed):
        row["retrieval"] = any(_RETRIEVAL.intersection(step["tool_calls"]) for step in observed)
    lexical_steps = set()
    for logged in observed:
        idx = logged["step"]
        step = expected[idx]
        text = logged.get("reply")
        if not isinstance(text, str):
            raise ValueError(f"{ident} 缺少回答文本")
        checks: list[bool | None] = []
        if any(step.get(k) for k in _KEYWORDS):
            lexical_steps.add(idx)
            checks.append(not answer_failures(step, text))
        judge = logged.get("judge") or {}
        if step.get("expected_answer"):
            verdict = judge.get("correct")
            invalid = judge.get("parse_error") or str(judge.get("reason", "")).startswith("Judge 输出解析失败")
            checks.append(verdict if isinstance(verdict, bool) and not invalid else None)
        required = step.get("expect_tools_any")
        calls = logged.get("tool_calls")
        failures = logged.get("check_failures")
        tool_ok = bool(set(required).intersection(calls)) if required and isinstance(calls, list) else None
        file_ok = None
        if step.get("file_checks") and isinstance(failures, list):
            file_ok = not any(f.startswith("file_checks") for f in failures)
        answer = all(checks) if checks and None not in checks else None
        row["asks"].append(dict(step=idx, answer=answer, judge=judge.get("mode"),
                                tools=tool_ok, files=file_ok))
        if not text.strip():
            row["status"] = "empty_reply"
            continue
        if spec.get("source") == "locomo" and locomo_f1:
            row["locomo_qa"] = locomo_score(category, text, step["expected_answer"])
        if spec.get("source") == "longmemeval":
            key = spec.get("question_id") or ident.removeprefix("lme-")
            if key in hypotheses:
                raise ValueError(f"重复的 LongMemEval 题号 {key}")
            hypotheses[key] = text
            if key in labels:
                item = labels[key]
                if item["hypothesis"] != text:
                    raise ValueError(f"{key} 的判分记录不属于这条回答")
                row["lme_label"] = item["autoeval_label"]["label"]

    for field, applicable in (
        ("answer", lambda s: any(s.get(k) for k in (*_KEYWORDS, "expected_answer"))),
        ("tools", lambda s: bool(s.get("expect_tools_any"))),
        ("files", lambda s: bool(s.get("file_checks"))),
    ):
        values = [a[field] for a in row["asks"] if applicable(expected[a["step"]])]
        if field == "answer" and row["status"] == "empty_reply":
            continue
        if values:
            if None in values:
                if row["status"] == "answered":
                    row["status"] = "insufficient_record"
            else:
                row[field] = all(values)
    if row["status"] != "answered":
        return row

    # 除已重算的词面约束外，原文件、工具、运行与缓存失败都必须保留。
    other = any(not (m := _LEXICAL.match(r)) or int(m[1]) not in lexical_steps for r in reasons)
    row["normalized"] = (not other and (record["passed"] or bool(reasons))
                         and all(row[field] is not False for field in ("answer", "files", "tools")))
    return row


# 官方 LongMemEval 判分日志必须携带布尔标签和对应原回答，禁止把其他实验的分数套上来。
def _labels(path: Path | None) -> dict[str, dict[str, Any]]:
    result = {}
    if path:
        for line in path.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            key = item["question_id"]
            if key in result or not isinstance(item["autoeval_label"]["label"], bool):
                raise ValueError("重复题号或无效 LongMemEval 标签")
            result[key] = item
    return result


# 原始报告和案例必须能按 ID、内容指纹及提问步号对齐。缺题可单列，重复或混入其他题库则拒绝。
def rescore(
    cases: Path, report: Path, *, locomo_f1: bool = False,
    lme_labels: Path | None = None, export_lme: Path | None = None,
) -> dict[str, Any]:
    scenarios = load_scenarios(cases)
    raw = json.loads(report.read_text(encoding="utf-8"))
    fingerprint = hashlib.sha256(cases.read_bytes()).hexdigest()
    if raw.get("mode") != "memory" or not isinstance(raw.get("scenarios"), list):
        raise ValueError("只接受 memory 报告")
    if raw.get("input_sha256") and raw["input_sha256"] != fingerprint:
        raise ValueError("题库哈希不一致")
    scores = score_records(scenarios, raw, locomo_f1=locomo_f1, lme_labels=lme_labels, export_lme=export_lme)
    return {
        "mode": "rescore", "scorer": "offline-v1", "git_commit": current_git_commit(),
        "source_model": raw.get("model"), "source_commit": raw.get("git_commit"),
        "source_sha256": hashlib.sha256(report.read_bytes()).hexdigest(),
        "input_sha256": fingerprint, "input_verified": bool(raw.get("input_sha256")),
        **scores,
    }


# 拒答是原始六类的子集。按原题型求宏平均，不能把拒答再加为第七类或跳过未判项。
def _longmemeval(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    overall = _rate(rows, field)
    groups = {t: _rate([r for r in rows if r["question_type"] == t], field) for t in TASKS}
    complete = overall["scored"] == len(rows) and all(r["question_type"] in TASKS for r in rows)
    rates = [g["rate"] for g in groups.values()]
    return dict(metric=field, overall=overall, by_type=groups,
                task_average=mean(rates) if complete and None not in rates else None,
                abstention=_rate([r for r in rows if r["is_abstention"]], field))


# 对实时和历史报告使用同一个 ID 对齐、缺失处理和分层统计过程。
def score_records(
    scenarios: list[dict[str, Any]], raw: dict[str, Any], *, locomo_f1: bool = False,
    lme_labels: Path | None = None, export_lme: Path | None = None,
) -> dict[str, Any]:
    labels = _labels(lme_labels)
    ids = {s["id"] for s in scenarios}
    records = {}
    for item in raw["scenarios"]:
        key = item["id"]
        if key not in ids or key in records:
            raise ValueError(f"未知或重复的记录 ID {key}")
        records[key] = item
    hypotheses: dict[str, str] = {}
    rows = [_score(s, records.get(s["id"], {}), locomo_f1=locomo_f1,
                   hypotheses=hypotheses, labels=labels) for s in scenarios]
    for row in rows:
        # 未进入问答的产品故障不算答错，但不能从端到端报告中消失。
        if row["status"] not in {"service_error", "missing", "insufficient_record"}:
            row["delivery"] = row["normalized"] is True
    if labels.keys() - hypotheses.keys():
        raise ValueError("存在未匹配的 LongMemEval 标签")
    if (export_lme or lme_labels) and not hypotheses:
        raise ValueError("没有可用的 LongMemEval 回答")
    if export_lme:
        with export_lme.open("x", encoding="utf-8") as fh:
            for key, text in hypotheses.items():
                print(json.dumps({"question_id": key, "hypothesis": text}, ensure_ascii=False), file=fh)
    summary = _summary(rows)
    lme = [r for r in rows if "question_type" in r]
    if lme:
        summary["longmemeval"] = _longmemeval(lme, "lme_label" if lme_labels else "answer")
    return {
        "sources": sorted({str(s.get("source", "custom")) for s in scenarios}),
        "splits": sorted({str(s.get("split", "unknown")) for s in scenarios}),
        "source_judge": raw.get("judge"), "label_models": sorted({x["autoeval_label"]["model"] for x in labels.values()}),
        "summary": summary, "scenarios": rows,
        "by_category": {c: _summary([r for r in rows if r["category"] == c])
                        for c in sorted({r["category"] for r in rows})},
    }


# 同一输入下只在双方都有该项的题号交集上比较，预处理失败仅体现在交付指标。
def paired_scores(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    if left["input_sha256"] != right["input_sha256"]:
        raise ValueError("配对题库不一致")
    other = {r["id"]: r for r in right["scenarios"]}
    matches = [(a, other[a["id"]]) for a in left["scenarios"]]
    result: dict[str, Any] = {"total": len(matches), "same_judge": left["source_judge"] == right["source_judge"]}
    for field in ("answer", "tools", "files", "normalized", "delivery", "locomo_qa"):
        pairs = [(a[field], b[field]) for a, b in matches if a.get(field) is not None and b.get(field) is not None]
        result[field] = {
            "n": len(pairs),
            "left_mean": mean(a for a, _ in pairs) if pairs else None,
            "right_mean": mean(b for _, b in pairs) if pairs else None,
            "left_only": sum(a > b for a, b in pairs),
            "right_only": sum(b > a for a, b in pairs),
        }
    return result
