"""仅从本地 LongMemEval Oracle 原始池生成可核验的分层留出集。"""
from __future__ import annotations

import hashlib
import json
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

from evals.memory_eval import load_scenarios
from evals.public_benchmarks import convert_longmemeval_item


# ID 之外也检查规范化后的整段消息，避免换号、大小写或空白变动泄漏相同会话。
def _canonical(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


# 同一问题的拒答版和原版、共用证据的不同问题都要留在同一侧。
def evidence_keys(scenario: dict[str, Any]) -> set[tuple[str, str]]:
    keys = set()
    if scenario.get("shared_group"):
        keys.add(("group", scenario["shared_group"]))
    if scenario.get("source") == "longmemeval":
        qid = scenario.get("question_id") or scenario["id"].removeprefix("lme-")
        keys.add(("family", _canonical(qid).removeprefix("gpt4_").removesuffix("_abs")))
        for sid in scenario.get("answer_session_ids", []):
            keys.add(("session", _canonical(sid).removeprefix("gpt4_").removesuffix("_abs")))
    # 不同组名可能只是同一段准备历史的别名，按证据内容合并。
    setup = scenario.get("shared_setup") or {}
    for step in (*setup.get("steps", []), *scenario["steps"]):
        if step["action"] == "seed_history" and step.get("messages"):
            messages = [(m["role"], _canonical(m["content"])) for m in step["messages"]]
            keys.add(("history", json.dumps(messages, ensure_ascii=False)))
        if step["action"] == "ask" and scenario.get("source") == "longmemeval":
            keys.add(("question", _canonical(step["message"])))
    return keys


# 直接从原始池补回早期转换丢失的证据 ID。未知旧题、缺证据会话或错误版本均不允许跳过。
def freeze_holdout(pool: Path, excluded: list[Path], out: Path, quota: int, seed: int) -> dict[str, Any]:
    if not excluded or quota < 1:
        raise ValueError("留出集需提供旧题库，且每类至少一题")
    raw = pool.read_bytes()
    indexed: dict[str, dict[str, Any]] = {}
    buckets = defaultdict(list)
    for item in json.loads(raw):
        ids = item["haystack_session_ids"]
        sc = convert_longmemeval_item(item)
        if (not ids or not all(isinstance(s, str) and s.strip() for s in ids)
                or len(ids) != len(item["haystack_sessions"]) or set(ids) != set(item["answer_session_ids"])
                or sum(s["action"] == "seed_history" for s in sc["steps"]) != len(ids)):
            raise ValueError("需要带完整证据会话的 LongMemEval Oracle 原始池")
        key = sc["id"]
        if key in indexed:
            raise ValueError("原始池有重复题号")
        indexed[key] = dict(sc, split="oracle")
        buckets[sc["category"]].append(key)

    seen = set()
    blocked = set()
    for path in excluded:
        for old in load_scenarios(path):
            key = old["id"]
            if key not in indexed or old.get("source") != "longmemeval":
                raise ValueError("旧题无法与原始池对齐")
            seen.add(key)
            blocked.update(evidence_keys(old))
            blocked.update(evidence_keys(indexed[key]))

    # 按剩余候选数先安排稀缺类别，组内哈希排序使选择与输入行顺序无关。
    tokens = {k: evidence_keys(sc) for k, sc in indexed.items()}
    eligible = {c: [k for k in keys if tokens[k].isdisjoint(blocked)] for c, keys in buckets.items()}
    chosen = []
    for category in sorted(eligible, key=lambda c: (len(eligible[c]), c)):
        candidates = sorted(eligible[category], key=lambda k: hashlib.sha256(f"{seed}:{k}".encode()).digest())
        count = 0
        for key in candidates:
            if tokens[key].isdisjoint(blocked):
                chosen.append(indexed[key])
                blocked.update(tokens[key])
                count += 1
                if count == quota:
                    break
        if count < quota:
            raise ValueError(f"{category} 没有足够的独立样本，不能用旧题或重复题填充")

    data = "".join(json.dumps(s, ensure_ascii=False, sort_keys=True) + "\n" for s in chosen).encode()
    manifest = dict(version="lme-oracle-v1", seed=seed, pool_size=len(indexed), excluded_ids=len(seen),
                    pool_sha256=hashlib.sha256(raw).hexdigest(),
                    excluded_sha256=sorted(hashlib.sha256(p.read_bytes()).hexdigest() for p in excluded),
                    input_sha256=hashlib.sha256(data).hexdigest(), total=len(chosen),
                    by_category={c: quota for c in sorted(buckets)})
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    (out / "cases.jsonl").write_bytes(data)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
