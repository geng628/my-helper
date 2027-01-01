"""固定一个二值主指标，在相同题目上比较两版的归档回答，全程无需模型。"""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from evals.common import current_git_commit
from evals.holdout import evidence_keys
from evals.memory_eval import load_scenarios
from evals.rescore import rescore

_ALPHA = 0.05
_DRAWS = 10_000


# 不同题号也可能共用一段历史。按证据连通分量分组，含 A-B、B-C 间接重叠。
def _units(specs: list[dict[str, Any]]) -> dict[str, str]:
    parents = {s["id"]: s["id"] for s in specs}
    seen = {}

    # 路径压缩避免大量同源问答组成深链。
    def root(key: str) -> str:
        while key != parents[key]:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    for s in specs:
        key = s["id"]
        for token in evidence_keys(s):
            parents[root(key)] = root(seen.setdefault(token, key))
    return {key: root(key) for key in parents}


# 零假设下每组可整体交换左右两版。整数差值卷积精确枚举双侧尾部，无须引入科学计算依赖。
def _inference(groups: list[tuple[int, int]], seed: int) -> tuple[float, list[float] | None]:
    observed = abs(sum(d for d, _ in groups))
    counts = Counter({0: 1})
    for delta, _ in groups:
        if not delta:
            continue
        nxt = Counter()
        for value, n in counts.items():
            nxt[value + delta] += n
            nxt[value - delta] += n
        counts = nxt
    p = sum(n for k, n in counts.items() if abs(k) >= observed) / counts.total()
    # 对分组整体有放回抽样，每次仍按题次加权。退化样本不能给出可信的区间宽度。
    if len({d / n for d, n in groups}) == 1:
        return p, None
    rng = random.Random(seed)
    draws = []
    for _ in range(_DRAWS):
        sample = rng.choices(groups, k=len(groups))
        draws.append(sum(d for d, _ in sample) / sum(n for _, n in sample))
    draws.sort()
    tail = int(_DRAWS * _ALPHA / 2)
    return p, [draws[tail], draws[-1 - tail]]


# 旧报告缺少题库哈希时只信显式指定的原始归档清单，按文件内容匹配，不能按相似文件名推断。
def _provenance(score: dict[str, Any], archived: dict[str, Any]) -> dict[str, Any]:
    sha = score["source_commit"]
    digest = score["source_sha256"]
    if not score["input_verified"] or sha in (None, "unknown"):
        entry = archived.get(digest)
        if (not entry or entry["cases_sha256"] != score["input_sha256"]
                or sha not in (None, "unknown", entry["sha"])):
            raise ValueError("报告缺少可核验的题库或提交，需匹配原始归档清单")
        sha = entry["sha"]
    judge = score["source_judge"]
    if not isinstance(judge, dict) or not isinstance(judge.get("enabled"), bool):
        raise ValueError("缺少判分配置")
    model = score["source_model"] or (judge.get("model") if judge.get("self_judged") else None)
    if not model or not re.fullmatch("[0-9a-f]{7,40}", sha):
        raise ValueError("需要明确的被测模型与干净的提交号")
    return dict(commit=sha, sha256=digest, input_verified="report" if score["input_verified"] else "archive",
                model=model, judge=judge)


# 一轮只接受一对同题报告。流程失败计入交付，缺失和不可比的结果必须阻止统计放行。
def regression(cases: Path, pairs: list[list[Path]], metric: str, seed: int,
               archive: Path | None = None) -> dict[str, Any]:
    if not pairs or metric not in {"answer", "delivery"}:
        raise ValueError("需要非空配对与二值主指标")
    specs = load_scenarios(cases)
    unit = _units(specs)
    archived = {}
    if archive:
        for entry in json.loads(archive.read_text(encoding="utf-8"))["raw"].values():
            if entry["report_sha256"] in archived:
                raise ValueError("归档有重复报告")
            archived[entry["report_sha256"]] = entry
    sides = ("baseline", "candidate")
    statuses = {s: Counter() for s in sides}
    commits: dict[str, str] = {}
    provenance = []
    seen = set()
    changes = []
    clusters = defaultdict(list)
    passed = Counter()
    modes = set()
    model = judge = digest = None
    expected = len(specs) * len(pairs)
    for index, pair in enumerate(pairs, start=1):
        reports = {}
        meta = {}
        for side, path in zip(sides, pair, strict=True):
            score = rescore(cases, path)
            info = _provenance(score, archived)
            if info["sha256"] in seen:
                raise ValueError("重复报告不能冒充独立轮次")
            seen.add(info["sha256"])
            if commits.setdefault(side, info["commit"]) != info["commit"]:
                raise ValueError("同一侧混入不同提交")
            if digest is None:
                model, judge, digest = info["model"], info["judge"], score["input_sha256"]
            if (info["model"], info["judge"], score["input_sha256"]) != (model, judge, digest):
                raise ValueError("模型、判分器或题库不一致")
            meta[side] = info
            reports[side] = {r["id"]: r for r in score["scenarios"]}
            statuses[side].update(score["summary"]["statuses"])
            modes.update(a["judge"] for r in score["scenarios"] for a in r["asks"] if a["judge"])
        provenance.append(meta)
        for key, cluster in unit.items():
            a, b = (reports[s][key].get(metric) for s in sides)
            if a is None or b is None:
                changes.append(dict(round=index, id=key, change="unpaired"))
                continue
            passed["baseline"] += a
            passed["candidate"] += b
            clusters[cluster].append(b - a)
            if a != b:
                changes.append(dict(round=index, id=key, change="win" if b else "loss"))

    if len(modes) > 1:
        raise ValueError("报告混用了不同判分方式")
    groups = [(sum(v), len(v)) for v in clusters.values()]
    n = sum(size for _, size in groups)
    delta = (passed["candidate"] - passed["baseline"]) / n if n else None
    p = ci = None
    decision = "insufficient"
    if n == expected and len(groups) > 1:
        p, ci = _inference(groups, seed)
        decision = "inconclusive"
        if p <= _ALPHA:
            decision = "regression" if delta < 0 else "improvement"
    counts = Counter(c["change"] for c in changes)
    return dict(mode="regression", git_commit=current_git_commit(), input_sha256=digest,
                metric=metric, seed=seed, alpha=_ALPHA, method="exact-cluster-swap", bootstrap_draws=_DRAWS,
                reports=provenance, rounds=len(pairs), expected_pairs=expected, pairs=n, units=len(groups),
                statuses=statuses, means={s: passed[s] / n if n else None for s in sides},
                wins=counts["win"], losses=counts["loss"], ties=n - counts["win"] - counts["loss"],
                delta=delta, ci95=ci, p_value=p, decision=decision, changes=changes)


# 同一计划的所有比较都占用检验次数，包括样本不足的组。只看最小的单项 p 值会放大误报。
def compare_plan(plan: Path, metric: str, seed: int) -> dict[str, Any]:
    raw = plan.read_bytes()
    jobs = json.loads(raw)
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("批量计划必须是非空数组")
    results = {}
    for job in jobs:
        name = job["name"]
        if not isinstance(name, str) or not name.strip() or name in results or not job["pairs"]:
            raise ValueError("任务名必须唯一且每项都需要配对报告")
        if set(job) - {"name", "cases", "pairs", "archive"}:
            raise ValueError("计划有未知字段")
        if not all(isinstance(pair, list) and len(pair) == 2 for pair in job["pairs"]):
            raise ValueError("每轮需要一份基线和一份候选报告")
        archive = plan.parent / job["archive"] if "archive" in job else None
        pairs = [[plan.parent / path for path in pair] for pair in job["pairs"]]
        results[name] = regression(plan.parent / job["cases"], pairs, metric, seed, archive)

    floor = 0.0
    ordered = sorted(results.values(), key=lambda r: r["p_value"] if r["p_value"] is not None else 2)
    for i, row in enumerate(ordered):
        if row["p_value"] is None:
            row["p_adjusted"] = None
            continue
        floor = min(1.0, max(floor, (len(jobs) - i) * row["p_value"]))
        row["p_adjusted"] = floor
        if floor > _ALPHA:
            row["decision"] = "inconclusive"
    decisions = {r["decision"] for r in ordered}
    decision = next((d for d in ("regression", "insufficient") if d in decisions), "no_regression_detected")
    return dict(mode="regression", correction="holm", family_size=len(jobs), decision=decision,
                plan_sha256=hashlib.sha256(raw).hexdigest(), comparisons=results)
