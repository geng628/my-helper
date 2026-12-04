"""Layer 3 线性 Markdown 检索纯函数：负责查询词提取与单篇文档行级打分片段抽取。"""
from __future__ import annotations

import re
from datetime import date

from personal_assistant.assistant.memory_lifecycle import is_line_expired

__all__ = ["extract_linear_terms", "score_markdown_file"]


# 从中英文查询语句提取主检索词（primary）与中文二元组兜底词（secondary）
def extract_linear_terms(query: str) -> tuple[list[str], list[str]]:
    normalized = " ".join(query.strip().lower().split())
    if not normalized:
        return [], []
    primary = list(dict.fromkeys(normalized.split(" ")))
    for token in re.findall(r"[a-z0-9_+-]+", normalized):
        if len(token) >= 2 and token not in primary:
            primary.append(token)
    secondary: list[str] = []
    for run in re.findall(r"[\u4e00-\u9fff]+", normalized):
        if len(run) >= 2 and run not in primary:
            primary.append(run)
        if len(run) >= 4:
            for idx in range(len(run) - 1):
                bg = run[idx : idx + 2]
                if bg not in primary and bg not in secondary:
                    secondary.append(bg)
    return primary, secondary


# 对单篇笔记按文件名、章节标题与正文行打分，并提取不重叠的上下文片段（支持跳过已过期记忆行）
def score_markdown_file(
    display_path: str,
    text: str,
    primary: list[str],
    secondary: list[str],
    *,
    skip_expired_today: date | None = None,
) -> list[tuple[float, str, int, str, str]]:
    lines = text.splitlines()
    if not lines:
        return []
    expired_flags = [
        skip_expired_today is not None and is_line_expired(line, today=skip_expired_today)
        for line in lines
    ]
    path_bonus = sum(4.0 for t in primary if t in display_path.lower())
    section = ""
    hits: list[tuple[float, int, str]] = []
    for idx, line in enumerate(lines, start=1):
        if expired_flags[idx - 1]:
            continue
        stripped = line.strip()
        if stripped.startswith("#"):
            section = stripped.lstrip("# ").strip() or section
        line_lower, sec_lower = line.lower(), section.lower()
        score, matched = 0.0, 0
        for term in primary:
            if term in line_lower:
                score += 5.0 if stripped.startswith("#") else 3.0
                matched += 1
            elif term in sec_lower:
                score += 0.6
        if score == 0.0 and secondary:
            sec_hits = sum(1 for t in secondary if t in line_lower)
            if sec_hits >= 2 or (len(secondary) == 1 and sec_hits == 1):
                score += sec_hits * 0.9
        if score > 0.0:
            hits.append(
                (
                    score + max(0, matched - 1) * 2.0 + (path_bonus * 0.5 if matched else 0.0),
                    idx,
                    section,
                )
            )
    if not hits and path_bonus > 0.0:
        hits.append((path_bonus, 1, ""))
    hits.sort(key=lambda item: (-item[0], item[1]))

    picked: list[tuple[float, str, int, str, str]] = []
    used: list[int] = []
    for score, line_no, sec in hits:
        if any(abs(line_no - prev) <= 4 for prev in used):
            continue
        used.append(line_no)
        snippet = "\n".join(
            f"  {n}: {lines[n - 1]}"
            for n in range(max(1, line_no - 2), min(len(lines), line_no + 2) + 1)
            if not expired_flags[n - 1]
        )
        picked.append((score, display_path, line_no, sec, snippet))
        if len(picked) >= 3:
            break
    return picked
