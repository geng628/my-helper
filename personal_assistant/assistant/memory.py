"""纯 Markdown 记忆、规则存储以及受目录白名单保护的文件读写核心存储层。"""
from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import stat
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from personal_assistant.agent.plugins import RetrieverProtocol
from personal_assistant.shared.forgetting import ForgottenFacts, REDACTED
from personal_assistant.shared.output_truncation import read_bounded_utf8_file, read_text_file_page
from personal_assistant.shared.primitives import atomic_write_text, now_shanghai, reject_symlink, today_shanghai
from personal_assistant.shared.files_policy import FilesPolicy, is_sensitive_segment
from personal_assistant.assistant.linear_search import extract_linear_terms, score_markdown_file
from personal_assistant.assistant.memory_lifecycle import (
    RESERVED_MEMORY_TOPICS, apply_topic_operations, archive_expired_topics, extract_memory_body,
    delete_rule_file, extract_rule_statement,
    prune_raw_facts_for_batch, read_core_memory_view as _read_core_memory_view,
    read_topic_snapshots as _read_topic_snapshots, save_rule_file,
)

MAX_SEARCH_FILE_BYTES = 1024 * 1024
__all__ = ["LinearRetriever", "MAX_SEARCH_FILE_BYTES", "MemoryStore", "SearchHit"]


_FORGET = re.compile(r"^(?:请(?:你)?|麻烦你|帮我)?(?:忘掉|忘记|遗忘|从记忆中删除|forget\s+)", re.I)
# 多个指令或转折不能清楚界定遗忘范围，要求用户单独说明。
_TARGET = re.compile(r"([^，,；;。！？?!\n]+?)(?:[，,]\s*保留([^，,；;。！？?!\n]+))?[。.!！]?")
_FACT_TAG = re.compile(r"^- \[[^\]]+\] (\((?:turn|msg)#[^)]+\)) (?=\S)")


# 只认条目开头的暂存字段，正文中的普通引用仍可检索。
def _visible_line(line: str, turn_tag: str | None = None) -> str:
    match = _FACT_TAG.match(line)
    if match and match[1].startswith("(turn#") and (not turn_tag or match[1] != f"(turn#{turn_tag})"):
        return ""
    return line


# 保留空行以稳定检索引用的行号，共享索引绝不能缓存某个回合的暂存正文。
def searchable_text(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    if path.name != "facts.md" or "(turn#" not in text:
        return text
    return "\n".join(_visible_line(line) for line in text.split("\n"))


# 单条 Markdown 搜索命中结果（路径、行号、所属章节、上下文片段与得分）
@dataclass(frozen=True)
class SearchHit:
    path: str
    line: int
    section: str
    snippet: str
    score: float


# 内置零索引线性扫描检索器（实现 RetrieverProtocol，作为默认无外挂索引时的基准实现）
class LinearRetriever:
    name = "linear"

    # 扫描允许目录下的 Markdown/文本文件并按文件名、标题与正文命中权重排序返回 SearchHit
    def search_hits(
        self, memory: "MemoryStore", query: str, root: str = "data/memory", limit: int = 10, today: date | None = None
    ) -> list[SearchHit]:
        primary, secondary = extract_linear_terms(query)
        if not primary and not secondary:
            raise ValueError("搜索关键词不能为空。")
        ref_day = today or today_shanghai()
        searchable, _ = memory.iter_searchable_files(root)
        candidates: list[tuple[float, str, int, str, str]] = []
        for resolved, display_path, is_memory in searchable:
            try:
                text = memory.search_text(resolved)
            except (OSError, UnicodeDecodeError):
                continue
            candidates.extend(
                score_markdown_file(
                    display_path,
                    text,
                    primary,
                    secondary,
                    skip_expired_today=ref_day if is_memory else None,
                )
            )
        candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
        return [
            SearchHit(path=path, line=line_no, section=section, snippet=snippet, score=score)
            for score, path, line_no, section, snippet in candidates[:limit]
        ]


# 纯 Markdown 记忆与本地文件管理类：直接读写磁盘 .md/.txt 文件
class MemoryStore:
    # 初始化数据目录、安全策略与检索协议实例；create_dirs=False 时以只读方式打开（供 eval 使用）
    def __init__(
        self,
        data_root: Path | str,
        policy: FilesPolicy | None = None,
        *,
        create_dirs: bool = True,
        retriever: RetrieverProtocol | None = None,
    ) -> None:
        self.data_root = Path(data_root).resolve()
        self.retriever: RetrieverProtocol = retriever if retriever is not None else LinearRetriever()
        if policy is None:
            proj = self.data_root.parent
            self.policy = FilesPolicy(
                project_root=proj,
                read_roots=(self.data_root / "memory", self.data_root / "workspace", proj / "docs"),
                write_root=self.data_root / "workspace",
            )
        else:
            self.policy = policy
        self.project_root = self.policy.project_root.resolve()
        self.forgotten = ForgottenFacts(self.data_root)
        self.memory_dir = self.data_root / "memory"
        self.memory_file = self.memory_dir / "MEMORY.md"
        self.facts_file = self.memory_dir / "facts.md"
        self.rules_dir = self.memory_dir / "rules"
        self.archive_dir = self.memory_dir / "archive"
        self.audit_path = self.memory_dir / "audit.jsonl"
        self.workspace_dir = self.policy.write_root

        if create_dirs:
            for directory in (
                self.rules_dir,
                self.workspace_dir,
                self.workspace_dir / ".backups",
            ):
                directory.mkdir(parents=True, exist_ok=True)
        self._roots = self.policy.build_roots(self.data_root)
        self._inflight_facts: dict[str, str] = {}

    # 将磁盘绝对路径按允许根目录转换为统一的相对展示路径
    def display_path(self, resolved: Path) -> str:
        return self.policy.to_display_path(resolved, self.data_root, roots=self._roots)

    # 安全解析相对路径：委托 FilesPolicy 校验读写白名单、拒绝 .. 穿越、敏感目录与越权软链接
    def resolve_path(self, rel_path: str, *, write: bool = False) -> Path:
        return self.policy.resolve_path(rel_path, self.data_root, write=write, roots=self._roots)

    # 判断目录遍历路径段是否为隐藏文件/目录或受保护敏感段（含 Unicode 折叠检测）
    def _is_ignored_part(self, part: str) -> bool:
        return part.startswith(".") or is_sensitive_segment(part, self.policy.reject_segments)

    # 统计 data/memory 下非隐藏、非敏感段的 Markdown 与纯文本记忆文件数量
    def count_files(self) -> int:
        if not self.memory_dir.is_dir():
            return 0
        return sum(
            1
            for p in self.memory_dir.rglob("*")
            if p.is_file()
            and p.suffix.lower() in {".md", ".txt"}
            and not any(self._is_ignored_part(part) for part in p.relative_to(self.memory_dir).parts)
        )

    # 返回 MEMORY.md 目录索引与记忆文件统计信息（用于只读运行时自省）
    def index_stats(self) -> dict[str, object]:
        files = self.count_files()
        if not self.memory_file.is_file():
            return {"exists": False, "lines": 0, "chars": 0, "files": files}
        text = self.memory_file.read_text(encoding="utf-8")
        return {"exists": True, "lines": len(text.splitlines()), "chars": len(text), "files": files}

    # 读取 data/memory/MEMORY.md 记忆索引（严格限制前 max_lines 行与 max_chars 字符，防止提示词膨胀）
    def read_memory_index(self, max_lines: int = 100, max_chars: int = 4000) -> str:
        if not self.memory_file.is_file():
            return ""
        text = self.forgotten.mask(self.memory_file.read_text(encoding="utf-8")).strip()
        if not text:
            return ""
        lines = text.splitlines()
        truncated = len(lines) > max_lines
        body = "\n".join(lines[:max_lines])
        if len(body) > max_chars:
            body = body[:max_chars]
            if "\n" in body:
                body = body.rsplit("\n", 1)[0]
            truncated = True
        if truncated:
            return f'{body}\n（索引已截断，完整目录请调用 read_markdown("data/memory/MEMORY.md", ...)）'
        return body

    # 读取 data/memory/facts.md 中最近 limit 条事实记录（仅供 /memory 展示，不注入系统提示词）
    def read_recent_facts(self, limit: int = 20, *, committed_only: bool = False) -> str:
        if not self.facts_file.is_file() or limit <= 0:
            return ""
        text = searchable_text(self.facts_file) if committed_only else self.facts_file.read_text(encoding="utf-8")
        items = [ln for ln in text.splitlines() if ln.strip().startswith("- ")]
        if not items:
            return ""
        shown = items[-limit:]
        prefix = f"（仅展示最近 {len(shown)}/{len(items)} 条）\n" if len(items) > limit else ""
        return prefix + self.forgotten.mask("\n".join(shown))

    # 倒序读取 data/memory/rules/*.md，提取所有行为规则摘要列表
    def read_rules_summary(self, limit: int = 30) -> str:
        if not self.rules_dir.is_dir():
            return ""
        rules = sorted(self.rules_dir.glob("*.md"), reverse=True)
        if not rules:
            return ""
        lines = [f"- data/memory/rules/{r.name} — {self._rule_statement(r)}" for r in rules[:limit]]
        if len(rules) > limit:
            lines.append(f"- 另有 {len(rules) - limit} 条较早规则，可用 search_markdown 查看 data/memory/rules。")
        return self.forgotten.mask("\n".join(lines))

    # 从单篇规则 Markdown 文件中提取 Statement 或首行标题
    @staticmethod
    def _rule_statement(rule: Path) -> str:
        return extract_rule_statement(rule)

    # 读取限长核心记忆只读视图（按高价值主题优先选材、剥离日期元数据、按注入日期过滤过期项并联动遗忘遮蔽）
    def read_core_memory_view(
        self,
        *,
        today: date | None = None,
        max_chars: int = 1800,
        max_items_per_topic: int = 8,
    ) -> str:
        return _read_core_memory_view(
            self.memory_dir,
            today=today,
            max_chars=max_chars,
            max_items_per_topic=max_items_per_topic,
            forgotten=self.forgotten,
        )

    # 读取全部活跃主题记忆文件快照（排除 MEMORY.md 与 archive/），供沉淀器读旧改旧消冲突
    def read_topic_snapshots(
        self, max_total_chars: int = 6000, *, visible: set[tuple[str, str]] | None = None
    ) -> str:
        return _read_topic_snapshots(self.memory_dir, max_total_chars=max_total_chars,
                                     forgotten=self.forgotten, visible=visible)

    # 用户明确要求遗忘时，即使模型误选普通移除也不能把原文写进历史归档。
    @staticmethod
    def is_forget_request(text: str) -> bool:
        return _FORGET.match(text) is not None

    # 按完整行核对提案前后的目标。旧条目不走普通退休流程，避免重新复制到归档和审计。
    def prepare_forget(
        self, topic: str, old: str, visible: set[tuple[str, str]], quote: str,
    ) -> tuple[str, str, str]:
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,39}", topic) or topic in RESERVED_MEMORY_TOPICS or not old:
            raise ValueError("遗忘需要主题和完整原句")
        # 只接受肯定指令，不能把后半句要求保留的对象或助手推测当作授权。
        command = _FORGET.match(quote)
        request = _TARGET.fullmatch(quote[command.end():].strip()) if command else None
        if not request:
            raise ValueError("未找到明确的遗忘指令")
        phrase = request[1].strip().rstrip(".")
        subject, _, attribute = phrase.partition("的")
        if attribute.endswith(("设置", "配置")) and len(attribute) > 2:
            attribute = attribute[:-2]
        exact = phrase == old.rstrip("。.!！?？")
        if not exact and (not subject or not attribute or re.search(r"[，,；;。！？?!]", old.rstrip("。.!！?？"))):
            raise ValueError("请指定单一事实的主体和属性，或提供完整事实")
        if request[2] and request[2].strip() in old:
            raise ValueError("保留项和遗忘目标冲突")
        # 只有完整的主体和赋值属性才能对应简写，不能把“青石湾”当“青石”、把备用项当主项。
        assignment = re.compile(
            rf"{re.escape(subject)}(?:服务|项目)?的{re.escape(attribute)}(?=为|是|设为|[:：=]|[。.!！]?$)"
        )
        path = self.memory_dir / f"{topic}.md"
        reject_symlink(path)
        matches = []
        lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
        for line in lines:
            if line.lstrip().startswith("- ") and "(turn#" not in line.lower():
                body = extract_memory_body(line)
                authorized = body == old if exact else assignment.match(body) is not None
                if authorized:
                    matches.append((line, body))
        if (len(matches) != 1 or matches[0][1] != old or (topic, matches[0][0]) not in visible
                or self.forgotten.mask(old) != old):
            raise ValueError("遗忘目标不可见、不唯一或已变化")
        return topic, matches[0][0], old

    # 写入私有指纹后再去掉当前行，中断时即使旧文件尚在也不能再次提供给助手。
    def forget(self, topic: str, line: str, old: str) -> str:
        path = self.memory_dir / f"{topic}.md"
        reject_symlink(path)
        lines = path.read_text(encoding="utf-8").splitlines()
        if lines.count(line) != 1:
            raise ValueError("遗忘目标已变化")
        self.forgotten.remember_removal(old)
        lines.remove(line)
        atomic_write_text(path, "\n".join(lines).rstrip() + "\n")
        rel = f"data/memory/{topic}.md"
        self.record_audit(action="forget", actor="consolidator", target=rel, old_value=None, new_value=None)
        return rel

    # 两种检索器在分词或截取片段前共用同一个可见性规则。
    def search_text(self, path: Path) -> str:
        if path.is_relative_to(self.memory_dir):
            return self.forgotten.mask(searchable_text(path))
        return path.read_text(encoding="utf-8")

    # 判断指定路径（及其软链接自身与目标）是否命中受保护 Inode 集合
    @staticmethod
    def _hits_protected(path: Path, protected: set[tuple[int, int]], *, resolved: Path | None = None) -> bool:
        if not protected:
            return False
        for candidate, stat_fn in ((path, os.lstat), (resolved or path, os.stat)):
            try:
                st = stat_fn(candidate)
                if (st.st_dev, st.st_ino) in protected:
                    return True
            except OSError:
                continue
        return False

    # 过滤目录遍历结果：跳过非文件、隐藏目录、敏感路径段、受保护 Inode 硬链接及越界软链接
    def _safe_files(self, target: Path, iterator: Iterable[Path]) -> list[Path]:
        protected = self.policy.protected_inodes(self.data_root)
        files: list[Path] = []
        for item in sorted(iterator):
            if not item.is_file():
                continue
            try:
                resolved = item.resolve()
            except OSError:
                continue
            if not resolved.is_relative_to(target):
                continue
            if self._hits_protected(item, protected, resolved=resolved):
                continue
            parts = resolved.relative_to(target).parts
            if not any(self._is_ignored_part(p) for p in parts):
                files.append(resolved)
        return files

    # 按 glob 模式列出允许读取目录内的所有文件路径（默认排除 data/memory/archive/ 归档目录）
    def list_files(self, root: str = "data/memory", pattern: str = "*.md") -> str:
        if not isinstance(pattern, str) or not pattern.strip() or len(pattern) > 200:
            raise ValueError("pattern 必须是 200 字符以内的 glob，例如 *.md。")
        if ".." in pattern or "\x00" in pattern:
            raise ValueError("pattern 不能包含 .. 或 NUL。")
        target = self.resolve_path(root, write=False)
        if not target.is_dir():
            raise ValueError(f"目录不存在：{root}")
        pat = pattern.strip()
        iterator = target.glob(pat) if ("/" in pat or "**" in pat) else target.rglob(pat)
        archive_resolved = self.archive_dir.resolve()
        listing_archive = target.is_relative_to(archive_resolved)
        candidates = [
            p for p in self._safe_files(target, iterator)
            if listing_archive or not p.is_relative_to(archive_resolved)
        ]
        found = [self.display_path(p) for p in candidates[: self.policy.max_results]]
        if not found:
            return "没有匹配的文件。"
        suffix = f"\n（仅展示前 {self.policy.max_results} 个文件）" if len(found) >= self.policy.max_results else ""
        return "\n".join(found) + suffix

    # 安全枚举允许检索的 Markdown/文本文件列表（os.scandir 快速遍历，严格守住白名单、敏感段、软链接与归档隔离）
    def iter_searchable_files(self, root: str = "data/memory") -> tuple[list[tuple[Path, str, bool]], bool]:
        target = self.resolve_path(root, write=False)
        if not target.is_dir():
            raise ValueError(f"目录不存在：{root}")
        archive_resolved, memory_resolved = self.archive_dir.resolve(), self.memory_dir.resolve()
        searching_archive = target.is_relative_to(archive_resolved)
        protected = self.policy.protected_inodes(self.data_root)

        files: list[tuple[Path, str, bool]] = []
        stack: list[Path] = [target]
        while stack:
            current = stack.pop()
            try:
                with os.scandir(current) as it:
                    entries = sorted(it, key=lambda e: e.name)
            except OSError:
                continue
            for entry in entries:
                if self._is_ignored_part(entry.name):
                    continue
                is_link = entry.is_symlink()
                entry_path = Path(entry.path)
                if is_link:
                    try:
                        resolved = entry_path.resolve()
                    except OSError:
                        continue
                    if not resolved.is_relative_to(target) or any(
                        self._is_ignored_part(p) for p in resolved.relative_to(target).parts
                    ):
                        continue
                else:
                    resolved = entry_path

                if not searching_archive and resolved.is_relative_to(archive_resolved):
                    continue
                try:
                    st = resolved.stat() if is_link else entry.stat(follow_symlinks=False)
                except OSError:
                    continue
                if protected and (
                    (st.st_dev, st.st_ino) in protected
                    or (is_link and self._hits_protected(entry_path, protected, resolved=resolved))
                ):
                    continue
                if resolved.is_dir():
                    if not is_link:
                        stack.append(resolved)
                    continue
                if resolved.suffix.lower() not in {".md", ".txt"}:
                    continue
                if st.st_size > MAX_SEARCH_FILE_BYTES:
                    continue
                is_memory = not searching_archive and resolved.is_relative_to(memory_resolved)
                files.append((resolved, self.display_path(resolved), is_memory))

        files.sort(key=lambda item: item[1])
        return files, searching_archive

    # 在允许目录下检索 Markdown/文本文件并返回排序后的结构化 SearchHit 列表（统一委派 self.retriever）
    def search_hits(
        self, query: str, root: str = "data/memory", limit: int = 10, *, today: date | None = None
    ) -> list[SearchHit]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("搜索关键词不能为空。")
        ref_day = today or today_shanghai()
        return list(self.retriever.search_hits(self, query, root=root, limit=limit, today=ref_day))

    # 将命中列表格式化为带路径、行号与章节的文本片段
    @staticmethod
    def _format_search_hits(hits: list[SearchHit], query: str, root: str) -> str:
        if not hits:
            return f"未在 {root} 下找到匹配「{query}」的 Markdown 内容。"
        return "\n\n".join(
            f"{hit.path}:{hit.line} [章节: {hit.section or '正文'}]\n{hit.snippet}" for hit in hits
        )

    # 对外搜索接口：将 search_hits 命中结果格式化为带路径、行号与章节的文本片段
    def search_markdown(
        self, query: str, root: str = "data/memory", limit: int = 10, *, today: date | None = None,
        turn_tag: str | None = None,
    ) -> str:
        hits = self.search_hits(query, root=root, limit=limit, today=today)
        # 同轮可读回自己的暂存正文，不给其他回合共享索引或伪造磁盘行号。
        staged = self.forgotten.mask(self._inflight_facts.get(turn_tag or "", ""))
        if staged and limit > 0 and self.facts_file.is_relative_to(self.resolve_path(root)):
            matches = score_markdown_file("", staged, *extract_linear_terms(query), skip_expired_today=today)
            if matches:
                preview = "【本轮暂存】" + matches[0][-1]
                if not hits or limit == 1:
                    return preview
                return preview + "\n\n" + self._format_search_hits(hits[:limit-1], query, root)
        return self._format_search_hits(hits, query, root)

    # 异步检索接口（遵循 ADR 0003 红线 #3）：优先调用检索器的 async_search_hits 将重索引移出事件循环，否则回退至 to_thread
    async def async_search_hits(
        self, query: str, root: str = "data/memory", limit: int = 10, *, today: date | None = None
    ) -> list[SearchHit]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("搜索关键词不能为空。")
        ref_day = today or today_shanghai()
        async_fn = getattr(self.retriever, "async_search_hits", None)
        if callable(async_fn):
            return list(await async_fn(self, query, root=root, limit=limit, today=ref_day))
        return await asyncio.to_thread(self.search_hits, query, root=root, limit=limit, today=ref_day)

    # 异步 Markdown 搜索接口：复用 async_search_hits 并格式化输出片段
    async def async_search_markdown(
        self, query: str, root: str = "data/memory", limit: int = 10, *, today: date | None = None
    ) -> str:
        return self._format_search_hits(await self.async_search_hits(query, root=root, limit=limit, today=today), query, root)

    # 按 start_line/end_line（1-based）或 offset/limit（0-based + N→ 行号）流式分页读取允许目录下的文本文件
    def read_markdown(
        self,
        path: str,
        start_line: int | None = None,
        end_line: int | None = None,
        *,
        offset: int | None = None,
        limit: int | None = None,
        turn_tag: str | None = None,
    ) -> str:
        target = self.resolve_path(path, write=False)
        if not target.is_file():
            raise ValueError(f"文件不存在：{path}")
        # 审计值先解码再过滤，避免引号转义把完整事实拆散。
        def visible_line(line: str) -> str:
            if target == self.audit_path and self.forgotten.revision and line.strip():
                return json.dumps(self._audit_view(line), ensure_ascii=False)
            return self.forgotten.mask(_visible_line(line, turn_tag) if target == self.facts_file else line)

        return read_text_file_page(
            target, display_path=self.display_path(target), start_line=start_line, end_line=end_line,
            line_filter=visible_line if target.is_relative_to(self.memory_dir) else None,
            offset=offset, limit=limit, max_lines=self.policy.max_lines, max_bytes=self.policy.max_read_bytes,
        )

    # 在覆盖或编辑工作区已有文件前将当前内容备份至 .backups/，返回备份相对路径
    def _backup_workspace_file(self, target: Path) -> str:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        backup = self.workspace_dir / ".backups" / f"{stamp}-{target.name}"
        counter = 2
        while backup.exists():
            backup = self.workspace_dir / ".backups" / f"{stamp}-{counter}-{target.name}"
            counter += 1
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(target, backup)
        return self.display_path(backup)

    # 在 data/workspace 中创建或覆盖文本文件，覆盖已有文件前自动备份至 .backups/
    def write_workspace_file(self, path: str, content: str, mode: str = "create") -> str:
        if mode not in {"create", "overwrite"}:
            raise ValueError("mode 只能是 create 或 overwrite。")
        if not isinstance(content, str) or "\x00" in content:
            raise ValueError("内容必须是有效文本且不能包含 NUL。")
        if len(content.encode("utf-8")) > self.policy.max_write_bytes:
            raise ValueError(f"内容超过 {self.policy.max_write_bytes} 字节写入上限。")
        target = self.resolve_path(path, write=True)
        try:
            st = target.lstat()
        except FileNotFoundError:
            st = None
        if st is not None:
            if stat.S_ISDIR(st.st_mode):
                raise ValueError("目标路径是目录，不能写入文件。")
            if not stat.S_ISREG(st.st_mode):
                raise ValueError("目标路径不是普通文件，拒绝操作符号链接、管道或设备文件。")
            if mode == "create":
                raise ValueError("目标文件已存在；create 模式不会覆盖，请换路径或使用 overwrite。")
        backup_rel = self._backup_workspace_file(target) if (mode == "overwrite" and st is not None) else None
        atomic_write_text(target, content)
        rel_path = self.display_path(target)
        self.record_audit(
            action="write_file", actor="agent", target=rel_path,
            old_value=backup_rel, new_value=f"{len(content)} chars ({mode})",
        )
        return rel_path

    # 在 data/workspace 内对已有 UTF-8 文本文件执行精确片段替换（未命中或歧义不改文件，改前自动备份）
    def edit_workspace_file(
        self, path: str, old_text: str, new_text: str, *, replace_all: bool = False
    ) -> tuple[str, int]:
        if not isinstance(old_text, str) or not old_text or "\x00" in old_text:
            raise ValueError("old_text 必须是非空有效文本且不能包含 NUL。")
        if not isinstance(new_text, str) or "\x00" in new_text:
            raise ValueError("new_text 必须是有效文本且不能包含 NUL。")
        if not isinstance(replace_all, bool):
            raise ValueError("replace_all 必须是布尔值。")
        target = self.resolve_path(path, write=True)
        content = read_bounded_utf8_file(target, path=path, max_bytes=self.policy.max_write_bytes)
        count = content.count(old_text)
        if count == 0:
            raise ValueError("未在文件中找到完全匹配的 old_text（请核对缩进换行，且不要包含行号前缀）。")
        if count > 1 and not replace_all:
            raise ValueError(
                f"old_text 在文件中出现 {count} 次，存在歧义；请补充上下文唯一匹配或设置 replace_all=true。"
            )
        updated = content.replace(old_text, new_text) if replace_all else content.replace(old_text, new_text, 1)
        if len(updated.encode("utf-8")) > self.policy.max_write_bytes:
            raise ValueError(f"编辑后内容超过 {self.policy.max_write_bytes} 字节写入上限。")
        backup_rel = self._backup_workspace_file(target)
        atomic_write_text(target, updated)
        rel_path = self.display_path(target)
        replaced = count if replace_all else 1
        self.record_audit(
            action="edit_file", actor="agent", target=rel_path,
            old_value=backup_rel, new_value=f"{replaced} occurrence(s)",
        )
        return rel_path, replaced

    # 读取已有 UTF-8 文本，文件不存在时返回默认表头
    @staticmethod
    def _read_or_default(path: Path, default: str) -> str:
        return path.read_text(encoding="utf-8") if path.is_file() else default

    # 确保指定记忆文件已在 MEMORY.md 索引中登记一次，避免重复改写索引破坏 KV Cache
    def _ensure_index_entry(self, target_path: str, entry_line: str) -> None:
        existing = self._read_or_default(self.memory_file, "# 记忆索引 (MEMORY.md)\n\n")
        if target_path in existing or f"/{Path(target_path).name})" in existing:
            return
        sep = "" if not existing or existing.endswith("\n") else "\n"
        atomic_write_text(self.memory_file, f"{existing}{sep}{entry_line}\n")

    # 将用户原话按时间戳与消息/回合编号幂等追加到 data/memory/facts.md，不撑大 MEMORY.md 索引
    def remember_user_statement(
        self, user_text: str, message_id: int | None = None, *, turn_tag: str | None = None
    ) -> str:
        clean = " ".join(user_text.split())
        if not clean:
            raise ValueError("要记住的内容不能为空。")
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        existing = self._read_or_default(self.facts_file, "# 事实备忘 (facts.md)\n\n")
        marker = f"(msg#{message_id})" if message_id is not None else (f"(turn#{turn_tag})" if turn_tag else "")
        if marker and any((m := _FACT_TAG.match(line)) and m[1] == marker for line in existing.splitlines()):
            return "data/memory/facts.md"
        stamp = now_shanghai().strftime("%Y-%m-%d %H:%M")
        tag = f" {marker}" if marker else ""
        sep = "" if not existing or existing.endswith("\n") else "\n"
        atomic_write_text(self.facts_file, f"{existing}{sep}- [{stamp}]{tag} {clean}\n")
        if turn_tag and message_id is None:
            self._inflight_facts[turn_tag] = clean
        self._ensure_index_entry(
            "data/memory/facts.md",
            "- [事实备忘](data/memory/facts.md) — 通过 remember_fact 记录的长期事实，需要时请按需检索",
        )
        self.record_audit(action="remember_fact", actor="user", target="data/memory/facts.md", old_value=None, new_value=clean)
        return "data/memory/facts.md"

    # 工具启动不保证暂存写入成功，只有实际写过的事实才需要提交凭据。
    def has_staged_fact(self, turn_tag: str) -> bool:
        return turn_tag in self._inflight_facts

    # 文件可能暂时未恢复；只有本次写入成功或正式条目已存在，才能确认提交。
    def finalize_turn_fact(self, turn_tag: str, *, message_id: int | None) -> bool:
        self._inflight_facts.pop(turn_tag, None)
        if not turn_tag or not self.facts_file.is_file():
            return False
        staged = f"(turn#{turn_tag})"
        committed = f"(msg#{message_id})" if message_id is not None else None
        lines = self.facts_file.read_text(encoding="utf-8").splitlines(keepends=True)
        for index, line in enumerate(lines):
            match = _FACT_TAG.match(line)
            if not match:
                continue
            if match[1] == committed:
                return True
            if match[1] == staged:
                lines[index] = line.replace(staged, committed, 1) if committed else ""
                atomic_write_text(self.facts_file, "".join(lines))
                return True
        return False

    # 对指定主题记忆文件执行 add / merge / replace / remove 操作，写入期直接消解冲突、软退休旧事实并登记 MEMORY.md 索引
    def apply_memory_operations(
        self,
        topic: str,
        title: str,
        index_summary: str,
        operations: list[dict[str, object]],
        *,
        today: date | None = None,
        applied_texts: list[str] | None = None,
        source_raw_ids: Iterable[int] = (),
    ) -> str | None:
        if self.forgotten.revision:
            operations = [op for op in operations if not any(
                isinstance(value, str) and (REDACTED in value or self.forgotten.mask(value) != value)
                for value in op.values()
            )]
        return apply_topic_operations(
            self.memory_dir,
            topic=topic,
            title=title,
            index_summary=index_summary,
            operations=operations,
            write_fn=atomic_write_text,
            ensure_index_fn=self._ensure_index_entry,
            audit_fn=self.record_audit,
            archive_dir=self.archive_dir,
            today=today,
            applied_texts=applied_texts,
            source_raw_ids=source_raw_ids,
        )

    # 扫描活跃主题记忆文件，将 (until: YYYY-MM-DD) 已过期的条目原子归档至 data/memory/archive/YYYY-MM.md
    def archive_expired_memories(self, today: date | None = None) -> dict[str, int]:
        return archive_expired_topics(
            self.memory_dir, self.archive_dir, write_fn=atomic_write_text,
            audit_fn=self.record_audit, ensure_index_fn=self._ensure_index_entry, today=today,
        )

    # 清理 facts.md 中已被本次沉淀规范化吸收的原始 (msg#...) 裸行，防止残留无有效期副本
    def prune_consolidated_raw_facts(self, batch_msg_ids: set[int], written_texts: list[str]) -> int:
        return prune_raw_facts_for_batch(
            self.memory_dir, batch_msg_ids, written_texts,
            write_fn=atomic_write_text, audit_fn=self.record_audit,
        )

    # 将一条行为规则保存为 data/memory/rules/ 下独立可读的 Markdown 文件（可选传入 replace_file 原子替换已有旧规则）
    def save_rule(self, statement: str, source: str = "agent", *, replace_file: str | None = None) -> Path:
        return save_rule_file(
            self.rules_dir, statement, source=source, replace_file=replace_file,
            write_fn=atomic_write_text, audit_fn=self.record_audit,
        )

    # 按文件名安全删除 data/memory/rules/ 下的单条已有行为规则并写入审计日志
    def delete_rule(self, rule_file: str, source: str = "agent") -> Path:
        return delete_rule_file(self.rules_dir, rule_file, source=source, audit_fn=self.record_audit)

    # 向 data/memory/audit.jsonl 追加一条写入或记忆变更审计日志
    def record_audit(
        self, *, action: str, actor: str, target: str, old_value: str | None, new_value: str | None
    ) -> dict[str, object]:
        entry: dict[str, object] = {
            "timestamp": datetime.now(UTC).isoformat(), "trace_id": uuid.uuid4().hex[:16],
            "actor": actor, "action": action, "target": target,
            "old_value": old_value, "new_value": new_value,
        }
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        with self.audit_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    # 用户原始审计日志保留，面向助手展示时包含历史写入事件在内都按同一规则过滤。
    def _audit_view(self, line: str) -> dict[str, object]:
        event = json.loads(line)
        return {k: self.forgotten.mask(v) if isinstance(v, str) else v for k, v in event.items()}

    # 读取最近 limit 条记忆与文件操作审计记录
    def audit_entries(self, limit: int = 50) -> list[dict[str, object]]:
        if not self.audit_path.is_file():
            return []
        lines = [line for line in self.audit_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return [self._audit_view(line) for line in lines[-limit:]]
