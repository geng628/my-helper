"""记忆生命周期模块：负责有效期判断、主题冲突替换（add/merge/replace/remove）与过期归档。"""
from __future__ import annotations

import re
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

from personal_assistant.shared.primitives import parse_iso_date, reject_symlink, today_shanghai
from personal_assistant.shared.text_search import tokenize_text

UNTIL_PATTERN = re.compile(r"\(until:\s*(\d{4}-\d{2}-\d{2})\)")
_TRAILING_UNTIL_PATTERN = re.compile(r"\(until:\s*(\d{4}-\d{2}-\d{2})\)\s*$")
_ID_SUFFIX = re.compile(r" \(id: ([a-p]{20})\)$")
VERSION_PATTERN = re.compile(r"\[v(\d+)\]")
SUPERSEDES_PATTERN = re.compile(r"\(supersedes:\s*([^)]+)\)")
SRC_PATTERN = re.compile(r"\(src:\s*([^)]+)\)")
_RAW_FACT = re.compile(r"^- \[[^\]]+\] \(msg#(\d+)\) ")
_DATE_PREFIX_PATTERN = re.compile(r"\[(\d{4}-\d{2}-\d{2})(?:\s+\d{2}:\d{2})?\]")
ECHOED_PREFIX_PATTERN = re.compile(
    r"^(?:-\s+)?(?:\[\d{4}-\d{2}-\d{2}(?:\s+\d{2}:\d{2})?\]\s*|\[v\d+\]\s*|\(until:\s*\d{4}-\d{2}-\d{2}\)\s*|\(supersedes:\s*[^)]+\)\s*|\(src:\s*[^)]+\)\s*|-\s+)*"
)
RESERVED_MEMORY_TOPICS = frozenset({"memory", "audit", "rules", "archive"})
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
    entry_id: str | None = None


# 模型提案错误与磁盘、网络等运行故障需要不同的恢复路径
class MemoryPlanError(ValueError):
    pass


# 有来源时按原始批次生成可重放的标识；全字母避免误中端口、日期等数字检索
def _entry_id(topic: str, seed: str | None) -> str:
    uid = uuid.uuid5(uuid.NAMESPACE_URL, f"{topic}\n{seed}") if seed is not None else uuid.uuid4()
    return uid.hex[:20].translate(str.maketrans("0123456789abcdef", "abcdefghijklmnop"))


# 旧文件只在编辑时写入 ID，按整行派生使换行排序不会改变身份，重复行拒绝猜测
def _reference(topic: str, line: str, env: MemoryEnvelope) -> str:
    identity = env.entry_id or _entry_id(topic, line)
    return f"{topic}.md@v{env.version}#{identity}"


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
    return _ID_SUFFIX.sub("", ECHOED_PREFIX_PATTERN.sub("", collapsed)).strip()


# 格式化单条主题记忆行（统一写入 [YYYY-MM-DD] [vN] 及可选 until / supersedes / src 元数据标签）
def format_memory_bullet(
    text: str,
    stamp_day: date,
    until_day: date | None = None,
    *,
    version: int = 1,
    entry_id: str | None = None,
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
    if entry_id:
        parts.append(f"(id: {entry_id})")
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
    identity = _ID_SUFFIX.search(stripped) if ver_match else None
    return MemoryEnvelope(
        entry_id=identity[1] if identity else None,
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


# 只把已提交的真实行作为写目标，不能通过模型拼出的引用改写未提供的上下文
def _targets(topic: str, lines: list[str]) -> dict[str, list[int]]:
    by_id: dict[str, list[int]] = {}
    found: dict[str, list[int]] = {}
    for i, line in enumerate(lines):
        if not _is_inflight_turn_line(line) and (env := parse_memory_bullet(line)):
            ref = _reference(topic, line, env)
            # 两个活跃版本共享同一个 ID 时也不能任选一个
            indices = by_id.setdefault(ref.split("#")[1], [])
            indices.append(i)
            found[ref] = indices
    return found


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
    entry_id: str,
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
    if raw := _RAW_FACT.match(existing_line):
        old_body = existing_line[raw.end():].strip()
        merged_raw_ids = sorted(set(merged_raw_ids) | {int(raw[1])})
    clean_addition = clean_memory_body(addition)
    sep = "；" if re.search(r"[\u4e00-\u9fff]", old_body + clean_addition) else "; "
    merged_body = f"{old_body.rstrip('。；;.')}{sep}{clean_addition}" if old_body else clean_addition
    return format_memory_bullet(
        merged_body,
        effective_day,
        merged_until,
        version=new_version,
        entry_id=entry_id,
        supersedes=merged_supersedes,
        source_raw_ids=merged_raw_ids,
    )


# 只让模型引用完整展示过的条目；保留原行供跨 await 后校验手工编辑和并发变动
def read_topic_snapshots(memory_dir: Path, max_total_chars: int = 6000, *, visible: dict[str, str] | None = None) -> str:
    chunks: list[str] = []
    used = 0
    for path in sorted(memory_dir.glob("*.md")):
        if path.name == "MEMORY.md" or path.name.startswith(".") or path.is_symlink() or not path.is_file():
            continue
        raw = path.read_text(encoding="utf-8").splitlines()
        targets = _targets(path.stem, raw)
        if not targets:
            continue
        header = f"### data/memory/{path.name}"
        used += len(header) + 2
        chunks.append(header)
        for ref, indices in targets.items():
            if len(indices) != 1:
                continue
            line = raw[indices[0]]
            rendered = f"target={ref} {_ID_SUFFIX.sub('', line)}"
            if used + len(rendered) + 1 > max_total_chars:
                return "\n".join(chunks + ["…（已截断）"])[:max_total_chars]
            if visible is not None:
                visible[ref] = line
            chunks.append(rendered)
            used += len(rendered) + 1
    return "\n".join(chunks)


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
    # 归档可能先于源文件写入成功，重放时不要重复同一条退休记录
    present = set(existing.splitlines())
    moved = "".join(f"{line}\n" for line in entries if line not in present)
    if not moved:
        return f"data/memory/archive/{archive_name}"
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
        if not _RAW_FACT.match(old_line)
    ]
    return _append_to_monthly_archive(archive_dir, ref_day, entries, write_fn=write_fn)


# 同源重放不能复活已移除的事实。只读账本的结构化退休引用，不用旧正文推断身份
def _retired_ids(archive_dir: Path, slug: str) -> set[str]:
    prefix = re.compile(rf"^- \[superseded [0-9-]+ \| from: {re.escape(slug)}\.md@v\d+#([a-p]{{20}})\] ")
    retired: set[str] = set()
    reject_symlink(archive_dir)
    for path in archive_dir.glob("????-??.md"):
        reject_symlink(path)
        with path.open(encoding="utf-8") as file:
            retired.update(hit[1] for line in file if (hit := prefix.match(line)))
    return retired


# 先在内存完成整批校验，所有主题计划都有效后才按顺序提交
def prepare_topic_operations(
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
    visible: dict[str, str] | None = None,
) -> Callable[[], str | None]:
    slug = topic
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,39}", slug) or slug in RESERVED_MEMORY_TOPICS:
        raise MemoryPlanError("无效的记忆主题名")
    if not operations:
        raise MemoryPlanError("缺少记忆操作")
    ref_day = today or today_shanghai()
    raw_ids = tuple(
        sorted(
            {x for x in source_raw_ids if isinstance(x, int) and not isinstance(x, bool) and x > 0}
        )
    )
    memory_dir.mkdir(parents=True, exist_ok=True)
    target = memory_dir / f"{slug}.md"
    reject_symlink(target)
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

    targets = _targets(slug, lines)
    identities = {ref.split("#")[1] for ref in targets}
    retired: set[str] | None = None
    touched: set[str] = set()
    for item in operations:
        if not isinstance(item, dict) or "old" in item:
            raise MemoryPlanError("无效操作，请使用快照中的 target")
        op = item.get("op")
        if op == "unresolved":
            raise MemoryPlanError("需要核对旧事实")
        if op not in ("add", "merge", "replace", "remove"):
            raise MemoryPlanError("未知记忆操作")
        until_day = parse_iso_date(item.get("until"))
        if item.get("until") not in (None, "") and until_day is None:
            raise MemoryPlanError("无效截止日期")
        value = item.get("new" if op == "replace" else "text", "")
        body = clean_memory_body(value) if isinstance(value, str) else ""
        if op != "remove" and (not body or _is_inflight_turn_line(body)):
            raise MemoryPlanError("缺少有效记忆正文")
        if until_day and until_day < ref_day:
            continue
        if op == "add":
            if "target" in item:
                raise MemoryPlanError("新增不能指定更新目标")
            if any(not _is_inflight_turn_line(ln) and (env := parse_memory_bullet(ln))
                   and env.body == body and env.until == (until_day.isoformat() if until_day else None)
                   for ln in lines):
                continue
            seed = f"{raw_ids}:{body}:{until_day}" if raw_ids else None
            identity = _entry_id(slug, seed)
            if identity in identities:
                continue
            if raw_ids and archive_dir is not None:
                if retired is None:
                    retired = _retired_ids(archive_dir, slug)
                if identity in retired:
                    continue
            identities.add(identity)
            lines.append(format_memory_bullet(
                body, ref_day, until_day, entry_id=identity, source_raw_ids=raw_ids,
            ))
        else:
            ref = item.get("target")
            if not isinstance(ref, str) or len(targets.get(ref, [])) != 1 or ref in touched:
                raise MemoryPlanError("目标不存在、重复或版本已变化")
            idx = targets[ref][0]
            original = lines[idx]
            if visible is not None and visible.get(ref) != original:
                raise MemoryPlanError("目标不在本次快照中或已被修改")
            touched.add(ref)
            old = parse_memory_bullet(original)
            assert old is not None
            identity = ref.split("#")[1]
            if op == "merge":
                if _bullet_contains_clause(original, body):
                    continue
                lines[idx] = _merge_memory_bullet(original, body, entry_id=identity, stamp_day=ref_day,
                                                  until_day=until_day, source_raw_ids=raw_ids)
            else:
                successor = "(removed)"
                if op == "replace":
                    if old.body == body and old.until == (until_day.isoformat() if until_day else None):
                        continue
                    lines[idx] = format_memory_bullet(body, ref_day, until_day, version=old.version + 1,
                                                      entry_id=identity, supersedes=ref, source_raw_ids=raw_ids)
                    successor = f"{slug}.md@v{old.version + 1}#{identity}"
                else:
                    lines[idx] = ""
                removed_log.append(original)
                superseded_records.append((ref, original, successor))
        if op != "remove":
            added_log.append(body)
        changed = True

    summary_line = " ".join(index_summary.split()) or f"自动沉淀的 {clean_title} 记录，请按需检索"
    # 校验与提交之间保持同步，归档先落盘以保全被替换的原文
    def commit() -> str | None:
        if not changed:
            if target.is_file() and any(
                ln.lstrip().startswith("- ") and not _is_inflight_turn_line(ln) for ln in lines
            ):
                ensure_index_fn(rel_path, f"- [{clean_title}]({rel_path}) — {summary_line}")
            return None

        if archive_dir is not None and superseded_records:
            archive_rel = _append_superseded_records(
                archive_dir,
                superseded_records,
                write_fn=write_fn,
                ref_day=ref_day,
            )
            if archive_rel:
                ensure_index_fn(ARCHIVE_INDEX_PATH, ARCHIVE_INDEX_LINE)
        write_fn(target, "\n".join(lines).rstrip() + "\n")
        if applied_texts is not None:
            applied_texts.extend(added_log)
        ensure_index_fn(rel_path, f"- [{clean_title}]({rel_path}) — {summary_line}")
        audit_fn(
            action="consolidate_memory",
            actor="consolidator",
            target=rel_path,
            old_value="; ".join(removed_log) if removed_log else None,
            new_value="; ".join(added_log) if added_log else None,
        )
        return rel_path
    return commit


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
        match = _RAW_FACT.match(line)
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
