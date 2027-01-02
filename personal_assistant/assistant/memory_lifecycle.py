"""记忆生命周期模块：负责有效期判断、主题冲突替换（add/merge/replace/remove）与过期归档。"""
from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

from personal_assistant.shared.forgetting import REDACTED, ForgottenFacts
from personal_assistant.shared.primitives import parse_iso_date, reject_symlink, today_shanghai
from personal_assistant.shared.text_search import tokenize_text

UNTIL_PATTERN = re.compile(r"\(until:\s*(\d{4}-\d{2}-\d{2})\)")
_TRAILING_UNTIL_PATTERN = re.compile(r"\(until:\s*(\d{4}-\d{2}-\d{2})\)\s*$")
VERSION_PATTERN = re.compile(r"\[v(\d+)\]")
SUPERSEDES_PATTERN = re.compile(r"\(supersedes:\s*([^)]+)\)")
SRC_PATTERN = re.compile(r"\(src:\s*([^)]+)\)")
MSG_TAG_PATTERN = re.compile(r"\(msg#(\d+)\)")
_DATE_PREFIX_PATTERN = re.compile(r"\[(\d{4}-\d{2}-\d{2})(?:\s+\d{2}:\d{2})?\]")
ECHOED_PREFIX_PATTERN = re.compile(
    r"^(?:-\s+)?(?:\[\d{4}-\d{2}-\d{2}(?:\s+\d{2}:\d{2})?\]\s*|\[v\d+\]\s*|\(until:\s*\d{4}-\d{2}-\d{2}\)\s*|\(supersedes:\s*[^)]+\)\s*|\(src:\s*[^)]+\)\s*|-\s+)*"
)
RESERVED_MEMORY_TOPICS = frozenset({"memory", "audit", "rules", "archive"})
CORE_MEMORY_PRIORITY_TOPICS: tuple[str, ...] = ("profile", "preferences", "persona", "user")
_CORE_MEMORY_TRUNCATION_HINT = (
    "（核心记忆视图已按长度或条数截断；完整细节请按需调用 search_markdown 或 read_markdown 查阅 data/memory/。）"
)
ARCHIVE_INDEX_PATH = "data/memory/archive"
ARCHIVE_INDEX_LINE = (
    "- [历史归档与变更账本](data/memory/archive) — "
    "存放已过期日程与被 replace/remove 软退休（superseded）的历史旧事实及替代链；"
    '仅当追问最初/以前/曾经或对比历史演进时，使用 search_markdown(root="data/memory/archive") 查阅'
)

WriteFn = Callable[[Path, str], None]
IndexFn = Callable[[str, str], None]
AuditFn = Callable[..., dict[str, object]]


# 结构化记忆条目信封：承载生效日期、版本号、正文与可选有效期/替代引用/原始消息溯源编号
@dataclass(frozen=True)
class MemoryEnvelope:
    effective_at: str
    version: int
    body: str
    until: str | None = None
    supersedes: str | None = None
    source_raw_ids: tuple[int, ...] = ()


# 将正整数原始消息编号集合去重排序并压缩为连续区间文本（如 [1,2,3,5,6] -> "raw#1-3,5-6"）
def format_raw_id_span(raw_ids: Iterable[int]) -> str:
    ids = sorted(
        {x for x in raw_ids if isinstance(x, int) and not isinstance(x, bool) and x > 0}
    )
    if not ids:
        return ""
    parts: list[str] = []
    start = end = ids[0]
    for num in ids[1:]:
        if num == end + 1:
            end = num
        else:
            parts.append(f"{start}-{end}" if end > start else f"{start}")
            start = end = num
    parts.append(f"{start}-{end}" if end > start else f"{start}")
    return "raw#" + ",".join(parts)


# 将溯源区间字符串（如 "raw#1-3,5-6" 或 "1-3,5-6"）还原为升序去重的正整数元组
def parse_raw_id_span(raw: str) -> tuple[int, ...]:
    text = raw.strip()
    if text.lower().startswith("raw#"):
        text = text[4:].strip()
    if not text:
        return ()
    ids: set[int] = set()
    for chunk in text.split(","):
        part = chunk.strip()
        if not part:
            continue
        if "-" in part:
            left, right = part.split("-", 1)
            try:
                start = int(left.strip())
                end = int(right.strip())
            except ValueError:
                continue
            if start > 0 and end >= start:
                ids.update(range(start, end + 1))
        else:
            try:
                num = int(part)
            except ValueError:
                continue
            if num > 0:
                ids.add(num)
    return tuple(sorted(ids))


# 提取记忆行元数据中的 (until: YYYY-MM-DD) 截止日期（结构化 [vN] 行仅认前缀元数据，历史行兼容末尾标签）
def extract_until_date(line: str) -> str:
    stripped = line.lstrip()
    prefix_match = ECHOED_PREFIX_PATTERN.match(stripped)
    prefix = prefix_match.group(0) if prefix_match else ""
    if VERSION_PATTERN.search(prefix):
        match = UNTIL_PATTERN.search(prefix)
        return match.group(1) if match else ""
    match = UNTIL_PATTERN.search(prefix) or _TRAILING_UNTIL_PATTERN.search(stripped)
    return match.group(1) if match else ""


# 判断单行记忆是否带 (until: YYYY-MM-DD) 且已严格过期（until < today 为过期，当天仍有效）
def is_line_expired(line: str, today: date | None = None) -> bool:
    until_str = extract_until_date(line)
    if not until_str:
        return False
    until_day = parse_iso_date(until_str)
    if until_day is None:
        return False
    ref_day = today or today_shanghai()
    return until_day < ref_day


# 清洗模型输出或旧行中的列表符、日期、版本号、[until/supersedes/src] 等元数据前缀，提取纯正文
def clean_memory_body(text: str) -> str:
    collapsed = " ".join(text.split())
    return ECHOED_PREFIX_PATTERN.sub("", collapsed).strip()


# 格式化单条主题记忆行（统一写入 [YYYY-MM-DD] [vN] 及可选 until / supersedes / src 元数据标签）
def format_memory_bullet(
    text: str,
    stamp_day: date,
    until_day: date | None = None,
    *,
    version: int = 1,
    supersedes: str | None = None,
    source_raw_ids: Iterable[int] = (),
) -> str:
    body = clean_memory_body(text)
    parts = [f"- [{stamp_day.isoformat()}]", f"[v{max(1, int(version))}]"]
    if until_day is not None:
        parts.append(f"(until: {until_day.isoformat()})")
    if supersedes is not None and supersedes.strip():
        parts.append(f"(supersedes: {supersedes.strip()})")
    raw_span = format_raw_id_span(source_raw_ids)
    if raw_span:
        parts.append(f"(src: {raw_span})")
    if body:
        parts.append(body)
    return " ".join(parts)


# 解析新版或历史主题记忆列表行为结构化 MemoryEnvelope；非 `- ` 开头的行返回 None
def parse_memory_bullet(line: str) -> MemoryEnvelope | None:
    stripped = line.lstrip()
    if not stripped.startswith("- "):
        return None
    prefix_match = ECHOED_PREFIX_PATTERN.match(stripped)
    prefix = prefix_match.group(0) if prefix_match else ""
    date_match = _DATE_PREFIX_PATTERN.search(prefix)
    effective_at = date_match.group(1) if date_match else ""
    ver_match = VERSION_PATTERN.search(prefix)
    version = max(1, int(ver_match.group(1))) if ver_match else 1
    until = extract_until_date(stripped) or None
    sup_match = SUPERSEDES_PATTERN.search(prefix)
    supersedes = sup_match.group(1).strip() if sup_match else None
    src_match = SRC_PATTERN.search(prefix)
    source_raw_ids = parse_raw_id_span(src_match.group(1)) if src_match else ()
    return MemoryEnvelope(
        effective_at=effective_at,
        version=version,
        body=clean_memory_body(stripped),
        until=until,
        supersedes=supersedes,
        source_raw_ids=source_raw_ids,
    )


# 判断文本或列表行是否包含尚未提交的 (turn#...) 流式暂存标记
def _is_inflight_turn_line(line: str) -> bool:
    return "(turn#" in line.lower()


# 提取记忆列表行的纯正文，统一剥离元数据前缀、行首 (msg#...) 及无版本号历史行尾部 until 标签
def extract_memory_body(line: str) -> str:
    body = clean_memory_body(line)
    if tag := MSG_TAG_PATTERN.match(body):
        body = body[tag.end():].lstrip()
    prefix_match = ECHOED_PREFIX_PATTERN.match(line.lstrip())
    prefix = prefix_match.group(0) if prefix_match else ""
    if not VERSION_PATTERN.search(prefix):
        body = _TRAILING_UNTIL_PATTERN.sub("", body).rstrip()
    return body


# 正文相等优先，重复的完整正文仍要交给调用方判为歧义。
def _find_matching_indices(lines: list[str], old_key: str, *, today: date | None = None) -> list[int]:
    if not old_key or _is_inflight_turn_line(old_key):
        return []
    lowered = old_key.lower()
    exact, partial = [], []
    for idx, line in enumerate(lines):
        if not line.lstrip().startswith("- ") or _is_inflight_turn_line(line) or is_line_expired(line, today):
            continue
        body = extract_memory_body(line).lower()
        if lowered in body:
            (exact if body == lowered else partial).append(idx)
    return exact or partial


# 判断操作关键词是否命中尚未提交的 (turn#...) 暂存行，避免后台沉淀误改或触发回退新增
def _targets_inflight_turn(lines: list[str], old_key: str) -> bool:
    lowered = old_key.lower()
    return bool(lowered) and (
        _is_inflight_turn_line(lowered)
        or any(
            line.lstrip().startswith("- ") and _is_inflight_turn_line(line) and lowered in line.lower()
            for line in lines
        )
    )


# 判断已有记忆行正文是否已包含目标补充子句（兼容多次 merge 剥离尾部标点，同时避免子串边界误判）
def _bullet_contains_clause(line: str, clause: str) -> bool:
    body = clean_memory_body(line).lower()
    core = clean_memory_body(clause).rstrip("。；;.").strip().lower()
    if not core:
        return True
    pattern = rf"(?:^|[。；;，,]\s*|\.\s+){re.escape(core)}[。；;.]*(?:$|\s*[；;，,。]|\.\s+)"
    return re.search(pattern, body) is not None


# 将补充维度无损拼接至已有记忆行尾部，保留原日期、既有 until/supersedes 并递增版本号与并集溯源编号
def _merge_memory_bullet(
    existing_line: str,
    addition: str,
    *,
    stamp_day: date,
    until_day: date | None = None,
    source_raw_ids: Iterable[int] = (),
) -> str:
    old_env = parse_memory_bullet(existing_line)
    old_day = parse_iso_date(old_env.effective_at) if old_env and old_env.effective_at else None
    effective_day = old_day or stamp_day
    old_until = parse_iso_date(old_env.until) if old_env and old_env.until else None
    merged_until = old_until or until_day
    new_version = (old_env.version + 1) if old_env else 2
    merged_supersedes = old_env.supersedes if old_env else None
    merged_raw_ids = sorted(
        set(old_env.source_raw_ids if old_env else ())
        | {x for x in source_raw_ids if isinstance(x, int) and not isinstance(x, bool) and x > 0}
    )
    old_body = old_env.body if old_env else clean_memory_body(existing_line)
    clean_addition = clean_memory_body(addition)
    sep = "；" if re.search(r"[\u4e00-\u9fff]", old_body + clean_addition) else "; "
    merged_body = f"{old_body.rstrip('。；;.')}{sep}{clean_addition}" if old_body else clean_addition
    return format_memory_bullet(
        merged_body,
        effective_day,
        merged_until,
        version=new_version,
        supersedes=merged_supersedes,
        source_raw_ids=merged_raw_ids,
    )


# 计算核心记忆主题文件的选材排序键：高价值画像/偏好主题优先，其余主题按字典序跟进
def _core_topic_sort_key(path: Path) -> tuple[int, int, str]:
    stem = path.stem.lower()
    if stem in CORE_MEMORY_PRIORITY_TOPICS:
        return (0, CORE_MEMORY_PRIORITY_TOPICS.index(stem), path.name)
    return (1, 0, path.name)


# 读取限长核心记忆只读视图：按稳定高价值主题优先选材，排除索引/归档/规则/隐藏/裸备忘/暂存与带 until 的临时日程条目，复用 extract_memory_body 剥离日期元数据并过滤已遗忘条目
def read_core_memory_view(
    memory_dir: Path,
    *,
    today: date | None = None,
    max_chars: int = 1800,
    max_items_per_topic: int = 8,
    forgotten: ForgottenFacts | None = None,
) -> str:
    if not memory_dir.is_dir() or max_chars <= 0 or max_items_per_topic <= 0:
        return ""
    ref_day = today or today_shanghai()
    topics: list[tuple[str, list[str]]] = []
    truncated = False
    candidates = sorted(memory_dir.glob("*.md"), key=_core_topic_sort_key)
    for path in candidates:
        if (
            path.name == "MEMORY.md"
            or path.name.lower() == "facts.md"
            or path.stem.lower() in RESERVED_MEMORY_TOPICS
            or path.name.startswith(".")
            or path.is_symlink()
            or not path.is_file()
        ):
            continue
        try:
            raw_text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        items: list[str] = []
        for raw_line in raw_text.splitlines():
            stripped = raw_line.lstrip()
            if not stripped.startswith("- "):
                continue
            if _is_inflight_turn_line(stripped) or extract_until_date(stripped) or is_line_expired(stripped, today=ref_day):
                continue
            body = extract_memory_body(stripped)
            if not body:
                continue
            masked = forgotten.mask(body) if forgotten is not None else body
            if not masked or not masked.replace(REDACTED, "").strip(" 。.；;，,：:！!？?"):
                continue
            items.append(f"- {masked}")
        if not items:
            continue
        if len(items) > max_items_per_topic:
            items = items[:max_items_per_topic]
            truncated = True
        topics.append((f"### data/memory/{path.name}", items))
    if not topics:
        return ""
    full_text = "\n\n".join(f"{header}\n" + "\n".join(items) for header, items in topics)
    if not truncated and len(full_text) <= max_chars:
        return full_text
    hint = _CORE_MEMORY_TRUNCATION_HINT
    budget = max_chars - len(hint) - 1
    if budget <= 0:
        return hint[:max_chars]
    sections: list[str] = []
    used = 0
    for header, items in topics:
        sep = 2 if sections else 0
        first_line = items[0]
        min_block = f"{header}\n{first_line}"
        if used + sep + len(min_block) > budget:
            if not sections:
                avail = budget - len(header) - 1
                if avail > 1:
                    sections.append(f"{header}\n{first_line[:avail - 1]}…")
            break
        chosen = [first_line]
        block_len = len(min_block)
        for item in items[1:]:
            if used + sep + block_len + 1 + len(item) > budget:
                break
            chosen.append(item)
            block_len += 1 + len(item)
        sections.append(f"{header}\n" + "\n".join(chosen))
        used += sep + block_len
        if len(chosen) < len(items):
            break
    if not sections:
        return hint[:max_chars]
    return "\n\n".join(sections) + f"\n{hint}"


# 读取全部活跃主题记忆文件快照（排除 MEMORY.md、archive/ 与未提交的 turn# 暂存行），供沉淀器读旧改旧消冲突
def read_topic_snapshots(
    memory_dir: Path, max_total_chars: int = 6000, *, forgotten: ForgottenFacts,
    visible: set[tuple[str, str]] | None = None,
) -> str:
    if not memory_dir.is_dir():
        return ""
    chunks: list[str] = []
    used = 0
    for path in sorted(memory_dir.glob("*.md")):
        if path.name == "MEMORY.md" or path.name.startswith(".") or path.is_symlink() or not path.is_file():
            continue
        try:
            raw_text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        visible_lines = [forgotten.mask(ln) for ln in raw_text.splitlines() if not _is_inflight_turn_line(ln)]
        if not any(ln.strip() and not ln.lstrip().startswith("#") for ln in visible_lines):
            continue
        content = "\n".join(visible_lines).strip()
        block = f"### data/memory/{path.name}\n{content}"
        remain = max_total_chars - used
        if visible is not None:
            complete = block
            if len(block) > remain:
                complete = block[:remain].rpartition("\n")[0] if remain > 120 else ""
            visible.update((path.stem, line) for line in complete.splitlines() if line.lstrip().startswith("- "))
        if used + len(block) > max_total_chars:
            if remain > 120:
                chunks.append(block[:remain] + "\n…（已截断）")
            break
        chunks.append(block)
        used += len(block) + 2
    return "\n\n".join(chunks)


# 将一批归档或软退休记录以统一表头单次追加写入 archive/YYYY-MM.md，返回规范相对路径
def _append_to_monthly_archive(
    archive_dir: Path,
    ref_day: date,
    entries: list[str],
    *,
    write_fn: WriteFn,
) -> str:
    if not entries:
        return ""
    archive_dir.mkdir(parents=True, exist_ok=True)
    month_key = ref_day.strftime("%Y-%m")
    archive_name = f"{month_key}.md"
    archive_path = archive_dir / archive_name
    existing = (
        archive_path.read_text(encoding="utf-8")
        if archive_path.is_file()
        else f"# 记忆归档与历史变更账本 ({month_key})\n\n"
    )
    sep = "" if not existing or existing.endswith("\n") else "\n"
    moved = "".join(f"{line}\n" for line in entries)
    write_fn(archive_path, f"{existing}{sep}{moved}")
    return f"data/memory/archive/{archive_name}"


# 将被 replace/remove 软退休的旧事实及显式版本替代链追加写入 archive/YYYY-MM.md（跳过正在规范化的 msg# 裸原话）
def _append_superseded_records(
    archive_dir: Path,
    retired: list[tuple[str, str, str]],
    *,
    write_fn: WriteFn,
    ref_day: date,
) -> str:
    entries = [
        f"- [superseded {ref_day.isoformat()} | from: {from_ver}] {old_line} -> superseded_by: {to_ver}"
        for from_ver, old_line, to_ver in retired
        if not MSG_TAG_PATTERN.search(old_line)
    ]
    return _append_to_monthly_archive(archive_dir, ref_day, entries, write_fn=write_fn)


# 对指定主题记忆文件执行 add / merge / replace / remove 操作，写入期消解冲突并将退场旧事实软退休进 archive 账本
def apply_topic_operations(
    memory_dir: Path,
    *,
    topic: str,
    title: str,
    index_summary: str,
    operations: list[dict[str, object]],
    write_fn: WriteFn,
    ensure_index_fn: IndexFn,
    audit_fn: AuditFn,
    archive_dir: Path | None = None,
    today: date | None = None,
    applied_texts: list[str] | None = None,
    source_raw_ids: Iterable[int] = (),
) -> str | None:
    slug = re.sub(r"[^a-z0-9_-]+", "-", topic.strip().lower()).strip("-_")[:40]
    if not slug or slug in RESERVED_MEMORY_TOPICS:
        raise ValueError(f"无效的记忆主题名：{topic}")
    if not operations:
        return None

    ref_day = today or today_shanghai()
    raw_ids = tuple(
        sorted(
            {x for x in source_raw_ids if isinstance(x, int) and not isinstance(x, bool) and x > 0}
        )
    )
    memory_dir.mkdir(parents=True, exist_ok=True)
    target = memory_dir / f"{slug}.md"
    rel_path = f"data/memory/{slug}.md"
    clean_title = " ".join(title.split()) or slug
    lines = (
        target.read_text(encoding="utf-8").splitlines()
        if target.is_file()
        else [f"# {clean_title} ({slug}.md)", ""]
    )

    changed = False
    removed_log: list[str] = []
    added_log: list[str] = []
    superseded_records: list[tuple[str, str, str]] = []

    for op_entry in operations:
        if not isinstance(op_entry, dict):
            continue
        op = str(op_entry.get("op") or "add").strip().lower()
        until_day = parse_iso_date(op_entry.get("until"))

        # 每项都用本批最新的行重算目标，歧义不能走零命中的新增分支，也不能中断整批。
        if op in {"merge", "replace", "remove"}:
            fallback = op_entry.get("text") if op == "remove" else ""
            raw_key = str(op_entry.get("old") or fallback or "")
            old_key = clean_memory_body(raw_key)
            matched_indices = _find_matching_indices(lines, old_key, today=ref_day)
            if len(matched_indices) > 1 or (not matched_indices and op != "merge"):
                reason = "歧义" if matched_indices else "未命中"
                audit_fn(action=f"skip_{op}", actor="consolidator", target=rel_path,
                         old_value=raw_key, new_value=f"{reason}，跳过本项（匹配 {len(matched_indices)} 条）")
                continue

        if op == "add":
            body = clean_memory_body(str(op_entry.get("text") or op_entry.get("new") or ""))
            if not body or _is_inflight_turn_line(body):
                continue
            if until_day is not None and until_day < ref_day:
                continue
            if any(not _is_inflight_turn_line(existing_line) and body in existing_line for existing_line in lines):
                continue
            lines.append(
                format_memory_bullet(body, ref_day, until_day, version=1, source_raw_ids=raw_ids)
            )
            added_log.append(body)
            changed = True

        elif op == "merge":
            addition = clean_memory_body(str(op_entry.get("text") or op_entry.get("new") or ""))
            if not addition or _is_inflight_turn_line(addition):
                continue
            if until_day is not None and until_day < ref_day:
                continue
            if matched_indices:
                idx = matched_indices[0]
                existing_line = lines[idx]
                if _bullet_contains_clause(existing_line, addition):
                    continue
                lines[idx] = _merge_memory_bullet(
                    existing_line,
                    addition,
                    stamp_day=ref_day,
                    until_day=until_day,
                    source_raw_ids=raw_ids,
                )
                added_log.append(addition)
                changed = True
            elif _targets_inflight_turn(lines, old_key):
                continue
            elif not any(
                existing_line.lstrip().startswith("- ")
                and not _is_inflight_turn_line(existing_line)
                and _bullet_contains_clause(existing_line, addition)
                for existing_line in lines
            ):
                lines.append(
                    format_memory_bullet(
                        addition, ref_day, until_day, version=1, source_raw_ids=raw_ids
                    )
                )
                added_log.append(addition)
                changed = True

        elif op == "replace":
            new_body = clean_memory_body(str(op_entry.get("new") or op_entry.get("text") or ""))
            if not new_body or _is_inflight_turn_line(new_body):
                continue
            if until_day is None or until_day >= ref_day:
                first_idx = matched_indices[0]
                old_env = parse_memory_bullet(lines[first_idx])
                old_ver = old_env.version if old_env else 1
                new_ver = old_ver + 1
                sup_ref = f"{slug}.md@v{old_ver}"
                formatted = format_memory_bullet(
                    new_body,
                    ref_day,
                    until_day,
                    version=new_ver,
                    supersedes=sup_ref,
                    source_raw_ids=raw_ids,
                )
                to_ver = f"{slug}.md@v{new_ver}"
                removed_log.append(lines[first_idx])
                superseded_records.append((sup_ref, lines[first_idx], to_ver))
                lines[first_idx] = formatted
                added_log.append(new_body)
                changed = True

        elif op == "remove":
            target_idx = matched_indices[0]
            kept: list[str] = []
            for idx, line in enumerate(lines):
                if idx == target_idx:
                    line_env = parse_memory_bullet(line)
                    from_ver = f"{slug}.md@v{line_env.version if line_env else 1}"
                    removed_log.append(line)
                    superseded_records.append((from_ver, line, "(removed)"))
                    changed = True
                else:
                    kept.append(line)
            lines = kept

    summary_line = " ".join(index_summary.split()) or f"自动沉淀的 {clean_title} 记录，请按需检索"
    if not changed:
        if target.is_file() and any(
            ln.lstrip().startswith("- ") and not _is_inflight_turn_line(ln) for ln in lines
        ):
            ensure_index_fn(rel_path, f"- [{clean_title}]({rel_path}) — {summary_line}")
        return None

    write_fn(target, "\n".join(lines).rstrip() + "\n")
    if applied_texts is not None:
        applied_texts.extend(added_log)
    ensure_index_fn(rel_path, f"- [{clean_title}]({rel_path}) — {summary_line}")
    if archive_dir is not None and superseded_records:
        archive_rel = _append_superseded_records(
            archive_dir,
            superseded_records,
            write_fn=write_fn,
            ref_day=ref_day,
        )
        if archive_rel:
            ensure_index_fn(ARCHIVE_INDEX_PATH, ARCHIVE_INDEX_LINE)
    audit_fn(
        action="consolidate_memory",
        actor="consolidator",
        target=rel_path,
        old_value="; ".join(removed_log) if removed_log else None,
        new_value="; ".join(added_log) if added_log else None,
    )
    return rel_path


# 扫描活跃主题记忆文件，将已过期的 (until: YYYY-MM-DD) 条目收集后单次归档至 archive/YYYY-MM.md
def archive_expired_topics(
    memory_dir: Path,
    archive_dir: Path,
    *,
    write_fn: WriteFn,
    audit_fn: AuditFn,
    ensure_index_fn: IndexFn | None = None,
    today: date | None = None,
) -> dict[str, int]:
    if not memory_dir.is_dir():
        return {}
    ref_day = today or today_shanghai()
    archived_counts: dict[str, int] = {}
    pending_entries: list[str] = []
    pending_rewrites: list[tuple[Path, str]] = []
    pending_audits: list[tuple[str, list[str]]] = []

    for path in sorted(memory_dir.glob("*.md")):
        if path.name == "MEMORY.md" or path.name.startswith(".") or not path.is_file():
            continue
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError):
            continue

        active_lines: list[str] = []
        expired_lines: list[str] = []
        for line in lines:
            if line.lstrip().startswith("- ") and not _is_inflight_turn_line(line) and is_line_expired(line, today=ref_day):
                expired_lines.append(line)
            else:
                active_lines.append(line)
        if not expired_lines:
            continue

        pending_rewrites.append((path, "\n".join(active_lines).rstrip() + "\n"))
        pending_entries.extend(f"{line} (from: {path.name})" for line in expired_lines)
        rel_path = f"data/memory/{path.name}"
        archived_counts[rel_path] = len(expired_lines)
        pending_audits.append((rel_path, expired_lines))

    if not pending_entries:
        return {}

    # Write-Ahead：先单次落盘月度归档文件，再回写各源主题文件，避免中途写盘失败导致过期条目丢失
    archive_rel = _append_to_monthly_archive(archive_dir, ref_day, pending_entries, write_fn=write_fn)
    for path, active_content in pending_rewrites:
        write_fn(path, active_content)
    for rel_path, expired_lines in pending_audits:
        audit_fn(
            action="archive_expired",
            actor="lifecycle",
            target=rel_path,
            old_value="; ".join(expired_lines),
            new_value=archive_rel,
        )
    if ensure_index_fn is not None:
        ensure_index_fn(ARCHIVE_INDEX_PATH, ARCHIVE_INDEX_LINE)
    return archived_counts


# 复用双语分词器提取文本核心词元集合，用于判断裸原话是否已被规范化沉淀吸收
def _overlap_tokens(text: str) -> set[str]:
    return set(tokenize_text(text, for_query=False))


# 清理 facts.md 中已被本次沉淀规范化的原始 (msg#...) 裸原话，防止临时事实留存永不过期的幽灵副本
def prune_raw_facts_for_batch(
    memory_dir: Path,
    batch_msg_ids: set[int],
    written_texts: list[str],
    *,
    write_fn: WriteFn,
    audit_fn: AuditFn,
) -> int:
    facts_path = memory_dir / "facts.md"
    if not batch_msg_ids or not written_texts or not facts_path.is_file():
        return 0
    written_tokens: set[str] = set()
    for text in written_texts:
        written_tokens.update(_overlap_tokens(text))
    if not written_tokens:
        return 0

    lines = facts_path.read_text(encoding="utf-8").splitlines()
    kept: list[str] = []
    removed: list[str] = []
    for line in lines:
        if _is_inflight_turn_line(line):
            kept.append(line)
            continue
        match = MSG_TAG_PATTERN.search(line)
        if not match or int(match.group(1)) not in batch_msg_ids:
            kept.append(line)
            continue
        raw_body = line[match.end() :].strip()
        raw_tokens = _overlap_tokens(raw_body)
        shared = raw_tokens & written_tokens
        # 只有原始句与本次写入的规范化记忆有明显语义重合时才移除，绝不误删无关原话
        overlap_ratio = (len(shared) / len(raw_tokens)) if raw_tokens else 0.0
        if len(shared) >= 2 and overlap_ratio >= 0.25:
            removed.append(line)
        else:
            kept.append(line)

    if not removed:
        return 0

    write_fn(facts_path, "\n".join(kept).rstrip() + "\n")
    audit_fn(
        action="dedupe_raw_fact",
        actor="consolidator",
        target="data/memory/facts.md",
        old_value="; ".join(removed),
        new_value=None,
    )
    return len(removed)


# 从单篇规则 Markdown 文件中提取 Statement 或首行标题
def extract_rule_statement(rule: Path) -> str:
    lines = rule.read_text(encoding="utf-8").splitlines()
    for line in lines:
        if line.startswith("- Statement:"):
            return line.removeprefix("- Statement:").strip()
    for line in lines:
        if line.strip():
            return line.strip().lstrip("# ").removeprefix("Rule:").strip() or "（无标题）"
    return "（空规则文件）"


# 安全解析 data/memory/rules/ 下的已有规则文件（严拒路径穿越、子目录、软链接与非 .md 文件）
def resolve_existing_rule(rules_dir: Path, rule_file: str) -> Path:
    raw = str(rule_file or "").strip()
    if not raw or "\x00" in raw or "\\" in raw:
        raise ValueError("旧规则文件名无效。")
    if raw.startswith("data/memory/rules/"):
        rel = raw[len("data/memory/rules/") :]
    elif raw.startswith("rules/"):
        rel = raw[len("rules/") :]
    else:
        rel = raw
    if not rel or "/" in rel or rel in {".", ".."} or ".." in rel or not rel.endswith(".md"):
        raise ValueError(f"旧规则文件名必须在 data/memory/rules/*.md 内：{rule_file!r}")
    if rules_dir.parent.exists():
        reject_symlink(rules_dir.parent, "记忆目录")
    if rules_dir.exists():
        reject_symlink(rules_dir, "规则目录")
    candidate = rules_dir / rel
    if candidate.is_symlink():
        raise ValueError(f"禁止操作软链接规则文件：{rel}")
    if not candidate.is_file():
        raise ValueError(f"未找到指定的旧规则文件：data/memory/rules/{rel}")
    if candidate.resolve(strict=False).parent != rules_dir.resolve(strict=False):
        raise ValueError(f"规则路径越界：{rule_file!r}")
    return candidate


# 将一条行为规则保存为 data/memory/rules/ 下独立 Markdown 文件（可选按 replace_file 原子替换已有旧规则）
def save_rule_file(
    rules_dir: Path,
    statement: str,
    *,
    source: str = "agent",
    replace_file: str | None = None,
    write_fn: Callable[[Path, str], None],
    audit_fn: Callable[..., object],
) -> Path:
    clean = " ".join(statement.split())
    if not clean:
        raise ValueError("规则内容不能为空。")
    old_path: Path | None = None
    old_statement: str | None = None
    if replace_file is not None and str(replace_file).strip():
        old_path = resolve_existing_rule(rules_dir, replace_file)
        old_statement = extract_rule_statement(old_path)
    if rules_dir.parent.exists():
        reject_symlink(rules_dir.parent, "记忆目录")
    rules_dir.mkdir(parents=True, exist_ok=True)
    reject_symlink(rules_dir, "规则目录")
    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    slug = re.sub(r"[^\w]+", "-", clean).strip("-").lower() or "rule"
    path = rules_dir / f"{timestamp}-{slug[:40]}.md"
    counter = 2
    while path.exists():
        path = rules_dir / f"{timestamp}-{slug[:36]}-{counter}.md"
        counter += 1
    body = f"# Rule: {clean}\n\n- Statement: {clean}\n- Source: {source}\n- Created: {datetime.now(UTC).isoformat()}\n"
    write_fn(path, body)
    if old_path is not None:
        if old_path != path:
            old_path.unlink(missing_ok=True)
        audit_fn(
            action="replace_rule",
            actor=source,
            target=f"data/memory/rules/{path.name}",
            old_value=f"{old_path.name}: {old_statement}",
            new_value=clean,
        )
    else:
        audit_fn(
            action="save_rule",
            actor=source,
            target=f"data/memory/rules/{path.name}",
            old_value=None,
            new_value=clean,
        )
    return path


# 按文件名安全删除 data/memory/rules/ 下的单条已有行为规则并写入审计日志
def delete_rule_file(
    rules_dir: Path,
    rule_file: str,
    *,
    source: str = "agent",
    audit_fn: Callable[..., object],
) -> Path:
    target = resolve_existing_rule(rules_dir, rule_file)
    old_statement = extract_rule_statement(target)
    target.unlink()
    audit_fn(
        action="delete_rule",
        actor=source,
        target=f"data/memory/rules/{target.name}",
        old_value=old_statement,
        new_value=None,
    )
    return target
