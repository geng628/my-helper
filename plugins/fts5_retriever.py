"""SQLite FTS5 + BM25 检索插件（两层过期安全融合版）：中英双语分词、文档+行级融合、单文件多片段合并与异步线程池卸载重索引。"""
from __future__ import annotations

import asyncio
import contextlib
import math
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

from personal_assistant.agent.plugins import Plugin
from personal_assistant.shared.primitives import require_positive_int, today_shanghai
from personal_assistant.assistant.memory import SearchHit
from personal_assistant.assistant.memory_lifecycle import extract_until_date
from personal_assistant.shared.text_search import (
    parse_retrieval_thresholds,
    tokenize_text,
    validate_retrieval_thresholds,
)

if TYPE_CHECKING:
    from personal_assistant.assistant.memory import MemoryStore

RETRIEVER_NAME = "fts5_bm25"

_DOC_BM25_K1 = 1.2
_DOC_BM25_B = 0.5
_DOC_FUSION_WEIGHT = 0.55
_LINE_FUSION_WEIGHT = 0.45
_LOCAL_CONCENTRATION_BETA = 0.6
_CORPUS_STATS_CACHE_LIMIT = 32

# 行级候选条目：(行级得分, SQLite BM25, 局部核心 IDF 覆盖率, 行号, 所属章节, 全命中词集, 是否通过行级门控)
_LineCandidate = tuple[float, float, float, int, str, frozenset[str], bool]
# 文档级统计：(文档 BM25, 文档词覆盖率, 文档 IDF 覆盖率, 命中词数)
_DocScore = tuple[float, float, float, int]


# 单篇文档的过期安全文档级索引快照：永久 chunk 与带截止日 chunk 严格分舱，防止过期内容渗入文档级打分
@dataclass(frozen=True)
class _DocIndexEntry:
    is_archive: int
    path_terms: frozenset[str]
    perm_chunk_count: int
    perm_tf: dict[str, int]
    timed_chunks: tuple[tuple[str, frozenset[str], frozenset[str]], ...]
    timed_terms: frozenset[str]


# 单个搜索根目录对应的内存 SQLite FTS5 + 文档级过期安全倒排增量索引容器
class _RootFTSIndex:
    # 初始化内存 SQLite FTS5 表结构、文件指纹缓存与过期安全文档级倒排表
    def __init__(self) -> None:
        self.conn = sqlite3.connect(":memory:", check_same_thread=False)
        self.conn.execute(
            """
            CREATE TABLE chunks_meta (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                path TEXT NOT NULL,
                line_no INTEGER NOT NULL,
                section TEXT NOT NULL,
                until_date TEXT NOT NULL,
                is_archive INTEGER NOT NULL
            )
            """
        )
        self.conn.execute("CREATE INDEX idx_chunks_meta_path ON chunks_meta(path)")
        self.conn.execute(
            """
            CREATE VIRTUAL TABLE chunks_fts USING fts5(
                path_tokens,
                section_tokens,
                body_tokens,
                context_tokens,
                tokenize='unicode61 tokenchars ''_'''
            )
            """
        )
        self.fingerprints: dict[str, tuple[int, int, int]] = {}
        self.file_lines: dict[str, tuple[list[str], list[str]]] = {}
        self.doc_entries: dict[str, _DocIndexEntry] = {}
        self.term_to_perm_docs: dict[str, dict[str, int]] = {}
        self.term_to_timed_docs: dict[str, set[str]] = {}
        self.total_chunks = 0
        self.has_archive_docs = False
        self._corpus_stats_cache: dict[tuple[str, bool], tuple[int, float]] = {}

    # 关闭内存 SQLite FTS5 连接释放资源
    def close(self) -> None:
        self.conn.close()

    # 从文档级内存倒排表中移除单篇文件的永久与限时词项映射
    def _remove_from_inverted(self, path: str, entry: _DocIndexEntry) -> None:
        for term in entry.perm_tf:
            posting = self.term_to_perm_docs.get(term)
            if posting is not None:
                posting.pop(path, None)
                if not posting:
                    del self.term_to_perm_docs[term]
        for term in entry.timed_terms:
            timed_posting = self.term_to_timed_docs.get(term)
            if timed_posting is not None:
                timed_posting.discard(path)
                if not timed_posting:
                    del self.term_to_timed_docs[term]

    # 将单篇文件的永久与限时词项快照写入文档级内存倒排表
    def _add_to_inverted(self, path: str, entry: _DocIndexEntry) -> None:
        for term, tf in entry.perm_tf.items():
            posting = self.term_to_perm_docs.get(term)
            if posting is None:
                self.term_to_perm_docs[term] = {path: tf}
            else:
                posting[path] = tf
        for term in entry.timed_terms:
            timed_posting = self.term_to_timed_docs.get(term)
            if timed_posting is None:
                self.term_to_timed_docs[term] = {path}
            else:
                timed_posting.add(path)

    # 按指定参考日期与归档开关计算可见非过期文档总数与平均有效 chunk 长度（同日查询 O(1) 缓存复用）
    def corpus_stats(self, ref_day_iso: str, *, searching_archive: bool) -> tuple[int, float]:
        cache_key = (ref_day_iso, searching_archive)
        cached = self._corpus_stats_cache.get(cache_key)
        if cached is not None:
            return cached
        total_docs = 0
        total_len = 0
        for entry in self.doc_entries.values():
            if not searching_archive and entry.is_archive:
                continue
            timed_active = (
                sum(1 for ud, _, _ in entry.timed_chunks if ud >= ref_day_iso)
                if entry.timed_chunks
                else 0
            )
            doc_len = entry.perm_chunk_count + timed_active
            if doc_len > 0:
                total_docs += 1
                total_len += doc_len
        n_docs = max(total_docs, 1)
        stats = (n_docs, max(total_len / n_docs, 1.0))
        if len(self._corpus_stats_cache) >= _CORPUS_STATS_CACHE_LIMIT:
            self._corpus_stats_cache.clear()
        self._corpus_stats_cache[cache_key] = stats
        return stats

    # 增量同步目录中的 Markdown/文本文件，仅重建新增、变更或被删除的文件索引
    def sync(self, searchable: list[tuple[Path, str, bool]], *, is_archive_root: bool) -> None:
        current_paths: set[str] = set()
        to_reindex: list[tuple[Path, str, bool, tuple[int, int, int]]] = []

        for resolved, display_path, is_memory in searchable:
            try:
                st = resolved.stat()
            except OSError:
                continue
            fp = (st.st_mtime_ns, st.st_size, st.st_ino)
            current_paths.add(display_path)
            if self.fingerprints.get(display_path) != fp:
                to_reindex.append((resolved, display_path, is_memory, fp))

        removed_paths = [p for p in self.fingerprints if p not in current_paths]
        if not removed_paths and not to_reindex:
            return

        pending_fingerprints = dict(self.fingerprints)
        pending_file_lines = dict(self.file_lines)
        pending_doc_entries = dict(self.doc_entries)
        removed_or_replaced: list[str] = []
        added_entries: dict[str, _DocIndexEntry] = {}

        with self.conn:
            for old_path in removed_paths:
                self._delete_path(old_path)
                pending_fingerprints.pop(old_path, None)
                pending_file_lines.pop(old_path, None)
                pending_doc_entries.pop(old_path, None)
                removed_or_replaced.append(old_path)

            for resolved, display_path, is_memory, fp in to_reindex:
                try:
                    text = resolved.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError):
                    self._delete_path(display_path)
                    pending_fingerprints.pop(display_path, None)
                    pending_file_lines.pop(display_path, None)
                    pending_doc_entries.pop(display_path, None)
                    removed_or_replaced.append(display_path)
                    continue
                self._delete_path(display_path)
                lines, until_dates, entry = self._index_file(
                    display_path,
                    text,
                    track_expiry=is_memory,
                    is_archive=1 if is_archive_root else 0,
                )
                pending_file_lines[display_path] = (lines, until_dates)
                pending_doc_entries[display_path] = entry
                pending_fingerprints[display_path] = fp
                removed_or_replaced.append(display_path)
                added_entries[display_path] = entry

            total_chunks = int(self.conn.execute("SELECT COUNT(*) FROM chunks_meta").fetchone()[0])

        # 仅在 SQLite 事务提交成功后才同步切换内存元数据与文档级倒排表，确保事务回滚时零失配
        for path in removed_or_replaced:
            old_entry = self.doc_entries.get(path)
            if old_entry is not None:
                self._remove_from_inverted(path, old_entry)
        for path, new_entry in added_entries.items():
            self._add_to_inverted(path, new_entry)
        self.fingerprints = pending_fingerprints
        self.file_lines = pending_file_lines
        self.doc_entries = pending_doc_entries
        self.total_chunks = total_chunks
        self.has_archive_docs = any(entry.is_archive for entry in pending_doc_entries.values())
        self._corpus_stats_cache.clear()

    # 删除指定文件路径对应的全部元数据与 FTS5 倒排条目
    def _delete_path(self, display_path: str) -> None:
        rows = self.conn.execute(
            "SELECT id FROM chunks_meta WHERE path = ?",
            (display_path,),
        ).fetchall()
        if not rows:
            return
        ids = [(r[0],) for r in rows]
        self.conn.executemany("DELETE FROM chunks_fts WHERE rowid = ?", ids)
        self.conn.execute("DELETE FROM chunks_meta WHERE path = ?", (display_path,))

    # 按行索引单篇笔记并返回 (原文行列表, 过期日期列表, 文档级快照)：由 sync() 事务提交后统一落入缓存
    def _index_file(
        self,
        display_path: str,
        text: str,
        *,
        track_expiry: bool,
        is_archive: int,
    ) -> tuple[list[str], list[str], _DocIndexEntry]:
        lines = text.splitlines()
        until_dates = [extract_until_date(line) if track_expiry else "" for line in lines]
        path_tok_list = tokenize_text(display_path, for_query=False)
        path_tok = " ".join(path_tok_list)
        path_set = frozenset(path_tok_list)
        if not lines:
            return lines, until_dates, _DocIndexEntry(is_archive, path_set, 0, {}, (), frozenset())

        sections: list[str] = []
        current_sec = ""
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("#"):
                current_sec = stripped.lstrip("# ").strip() or current_sec
            sections.append(current_sec)

        sec_tok_cache: dict[str, tuple[str, frozenset[str]]] = {}
        body_toks_per_line: list[tuple[str, frozenset[str]]] = []
        for line in lines:
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                toks = tokenize_text(line, for_query=False)
                body_toks_per_line.append((" ".join(toks), frozenset(toks)))
            else:
                body_toks_per_line.append(("", frozenset()))
        has_content_line = any(item[0] for item in body_toks_per_line)

        perm_tf: dict[str, int] = {}
        perm_meta_terms: set[str] = set()
        perm_chunk_count = 0
        timed_chunks: list[tuple[str, frozenset[str], frozenset[str]]] = []
        timed_terms: set[str] = set()

        for idx, line in enumerate(lines, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            is_heading = stripped.startswith("#")
            if is_heading and has_content_line:
                continue

            sec_str = sections[idx - 1]
            cached_sec = sec_tok_cache.get(sec_str)
            if cached_sec is None:
                st_list = tokenize_text(sec_str, for_query=False) if sec_str else []
                cached_sec = (" ".join(st_list), frozenset(st_list))
                sec_tok_cache[sec_str] = cached_sec
            sec_tok, sec_set = cached_sec
            body_tok, body_set = body_toks_per_line[idx - 1] if not is_heading else (sec_tok, sec_set)

            # 仅把同文件内无过期标签的相邻行并入低权 context_tokens，避免已过期行借邻居行泄漏
            ctx_parts: list[str] = []
            for neighbor in (idx - 2, idx):
                if 0 <= neighbor < len(lines) and not until_dates[neighbor]:
                    ntok = body_toks_per_line[neighbor][0]
                    if ntok:
                        ctx_parts.append(ntok)
            ctx_tok = " ".join(ctx_parts)

            until_val = until_dates[idx - 1]
            cur = self.conn.execute(
                """
                INSERT INTO chunks_meta (path, line_no, section, until_date, is_archive)
                VALUES (?, ?, ?, ?, ?)
                """,
                (display_path, idx, sec_str, until_val, is_archive),
            )
            rowid = cur.lastrowid
            self.conn.execute(
                """
                INSERT INTO chunks_fts (rowid, path_tokens, section_tokens, body_tokens, context_tokens)
                VALUES (?, ?, ?, ?, ?)
                """,
                (rowid, path_tok, sec_tok, body_tok, ctx_tok),
            )

            # 严格以 chunks_meta 行级条目为唯一真相源派生文档级词袋，过期行绝不混入 perm_tf
            if not until_val:
                perm_chunk_count += 1
                for term in body_set:
                    perm_tf[term] = perm_tf.get(term, 0) + 1
                perm_meta_terms.update(path_set)
                perm_meta_terms.update(sec_set)
            else:
                meta_set = path_set | sec_set
                timed_chunks.append((until_val, body_set, meta_set))
                timed_terms.update(body_set)
                timed_terms.update(meta_set)

        # 路径与章节标题仅补充正文未出现的主题词，防止标题重复正文词造成文档级 tf 虚高翻倍
        if perm_chunk_count > 0:
            for term in perm_meta_terms:
                if term not in perm_tf:
                    perm_tf[term] = 1

        entry = _DocIndexEntry(
            is_archive=is_archive,
            path_terms=path_set,
            perm_chunk_count=perm_chunk_count,
            perm_tf=perm_tf,
            timed_chunks=tuple(timed_chunks),
            timed_terms=frozenset(timed_terms),
        )
        return lines, until_dates, entry


# SQLite FTS5 + BM25 检索插件配置项（每文件在 Top-K 中占 1 槽，max_hits_per_file 控制单文件最多合并的高分窗口数）
@dataclass(frozen=True)
class FTS5Config:
    min_term_coverage: float = 0.22
    min_bm25_score: float = 0.1
    max_hits_per_file: int = 2

    # 校验覆盖率、BM25 下限与单文件最大合并片段窗口数的数值范围
    def __post_init__(self) -> None:
        validate_retrieval_thresholds(self.min_term_coverage, self.min_bm25_score)
        require_positive_int(self.max_hits_per_file, "retrieval.max_hits_per_file")

    # 从字典构造 FTS5Config 并校验数值范围
    @classmethod
    def from_dict(cls, raw: Mapping[str, object] | None) -> "FTS5Config":
        cfg = raw or {}
        coverage, min_bm25 = parse_retrieval_thresholds(cfg)
        raw_per_file = cfg.get("max_hits_per_file", 2)
        if isinstance(raw_per_file, bool):
            raise ValueError("retrieval.max_hits_per_file 必须是正整数。")
        if raw_per_file is not None and not isinstance(raw_per_file, (int, float, str)):
            raise TypeError("retrieval.max_hits_per_file 必须是整数。")
        per_file = 2 if raw_per_file is None else int(raw_per_file)
        return cls(
            min_term_coverage=coverage,
            min_bm25_score=min_bm25,
            max_hits_per_file=per_file,
        )


# SQLite FTS5 + BM25 检索后端插件（无内部线程锁，支持文档+行级两层过期安全融合与按 ADR 0003 异步卸载重索引）
class FTS5Retriever:
    name = RETRIEVER_NAME

    # 初始化检索配置与按目录划分的 FTS5 索引缓存（无内部线程锁，异步调用由 asyncio.Lock + 单在途 Future 串行卸载至工作线程）
    def __init__(self, config: FTS5Config | None = None) -> None:
        self.config = config or FTS5Config()
        self._indices: dict[tuple[Path, Path], _RootFTSIndex] = {}
        self._async_lock: asyncio.Lock | None = None
        self._async_lock_loop: asyncio.AbstractEventLoop | None = None
        self._inflight: asyncio.Future[list[SearchHit]] | None = None
        self._inflight_loop: asyncio.AbstractEventLoop | None = None
        self._close_pending = False

    # 在当前运行事件循环中按需创建协程串行锁（跨新事件循环自动重建，保证至多一个工作线程访问共享内存索引）
    def _get_async_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._async_lock is None or self._async_lock_loop is not loop:
            self._async_lock = asyncio.Lock()
            self._async_lock_loop = loop
        return self._async_lock

    # 立即关闭全部已缓存的根目录内存 FTS5 连接并清除延迟关闭标记
    def _close_indices_now(self) -> None:
        self._close_pending = False
        for index in self._indices.values():
            index.close()
        self._indices.clear()

    # 在途工作线程 Future 结束回调：消费被取消调用方遗弃的异常，并在存在挂起关闭请求时安全关库
    def _on_inflight_done(self, fut: asyncio.Future[list[SearchHit]]) -> None:
        if not fut.cancelled():
            with contextlib.suppress(BaseException):
                fut.exception()
        if self._inflight is fut:
            self._inflight = None
            self._inflight_loop = None
        if self._close_pending:
            self._close_indices_now()

    # 关闭全部已缓存的根目录内存 FTS5 连接；若仍有被取消遗留的在途工作线程，延后至其结束后由回调安全关闭
    def close(self) -> None:
        if self._inflight is not None and not self._inflight.done():
            self._close_pending = True
            return
        self._close_indices_now()

    # 异步检索入口（ADR 0003 红线 #3）：通过 asyncio.Lock + 单在途 Future 严格串行卸载本地 FTS5 增量重建与查询，绝不冻住主事件循环或双线程撞库
    async def async_search_hits(
        self,
        memory: "MemoryStore",
        query: str,
        root: str = "data/memory",
        limit: int = 10,
        today: date | None = None,
    ) -> list[SearchHit]:
        loop = asyncio.get_running_loop()
        async with self._get_async_lock():
            # 若前序调用在工作线程中途被取消，先隔离等待其收尾后再派发新任务，彻底避免双线程并发写同一 SQLite 连接
            prev = self._inflight
            if prev is not None and not prev.done() and self._inflight_loop is loop:
                try:
                    await asyncio.shield(prev)
                except Exception:  # noqa: BLE001
                    pass
            if self._close_pending and (self._inflight is None or self._inflight.done()):
                self._close_indices_now()
            fut = loop.run_in_executor(
                None,
                self.search_hits,
                memory,
                query,
                root,
                limit,
                today,
            )
            self._inflight = fut
            self._inflight_loop = loop
            fut.add_done_callback(self._on_inflight_done)
            return await asyncio.shield(fut)

    # 将同一文件内多个高分锚点的 [line-2, line+2] 窗口合并为有序片段，自动合并重叠/相邻区间、用 ... 分隔非相邻块并严格隐藏过期行
    @staticmethod
    def _build_merged_snippet(
        lines: list[str],
        until_dates: list[str],
        anchor_lines: list[int],
        ref_day_iso: str,
    ) -> str:
        total = len(lines)
        intervals = [
            [max(1, line_no - 2), min(total, line_no + 2)]
            for line_no in sorted(anchor_lines)
        ]
        merged: list[list[int]] = []
        for start, end in intervals:
            if merged and start <= merged[-1][1] + 1:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])

        blocks: list[str] = []
        for start, end in merged:
            rendered = [
                f"  {n}: {lines[n - 1]}"
                for n in range(start, end + 1)
                if not (until_dates[n - 1] and until_dates[n - 1] < ref_day_iso)
            ]
            if rendered:
                blocks.append("\n".join(rendered))
        return "\n  ...\n".join(blocks)

    # 在过期安全的文档级倒排表上聚合可见文档词频、平滑 IDF、文档级 BM25 与 Top-M 文档候选
    @staticmethod
    def _collect_doc_matches(
        index: _RootFTSIndex,
        query_terms: list[str],
        query_set: set[str],
        *,
        ref_day_iso: str,
        searching_archive: bool,
        top_doc_limit: int,
    ) -> tuple[dict[str, _DocScore], dict[str, float], float, list[str]]:
        doc_entries = index.doc_entries
        filter_archive = (not searching_archive) and index.has_archive_docs
        doc_term_tfs: dict[str, dict[str, int]] = {}
        term_df: dict[str, int] = {}
        timed_eval_cache: dict[str, tuple[int, dict[str, int]]] = {}

        # 按 ref_day_iso 实时过滤单篇文件的限时 chunk，保证已过期行对文档级词频与 DF 的贡献严格为 0
        def _active_timed_stats(path: str, entry: _DocIndexEntry) -> tuple[int, dict[str, int]]:
            cached = timed_eval_cache.get(path)
            if cached is not None:
                return cached
            active_cnt = 0
            tf_map: dict[str, int] = {}
            meta_seen: set[str] = set()
            for until_val, body_set, meta_set in entry.timed_chunks:
                if until_val >= ref_day_iso:
                    active_cnt += 1
                    for term in body_set:
                        if term in query_set:
                            tf_map[term] = tf_map.get(term, 0) + 1
                    meta_seen.update(meta_set & query_set)
            if active_cnt > 0:
                for term in meta_seen:
                    if term not in entry.perm_tf and term not in tf_map:
                        tf_map[term] = 1
            result = (active_cnt, tf_map)
            timed_eval_cache[path] = result
            return result

        for term in query_terms:
            seen_count = 0
            perm_posting = index.term_to_perm_docs.get(term)
            if perm_posting:
                if filter_archive:
                    for path, tf in perm_posting.items():
                        if doc_entries[path].is_archive:
                            continue
                        seen_count += 1
                        doc_map = doc_term_tfs.get(path)
                        if doc_map is None:
                            doc_term_tfs[path] = {term: tf}
                        else:
                            doc_map[term] = tf
                else:
                    seen_count = len(perm_posting)
                    for path, tf in perm_posting.items():
                        doc_map = doc_term_tfs.get(path)
                        if doc_map is None:
                            doc_term_tfs[path] = {term: tf}
                        else:
                            doc_map[term] = tf

            timed_posting = index.term_to_timed_docs.get(term)
            if timed_posting:
                for path in timed_posting:
                    entry = doc_entries[path]
                    if filter_archive and entry.is_archive:
                        continue
                    _, timed_tf_map = _active_timed_stats(path, entry)
                    timed_tf = timed_tf_map.get(term, 0)
                    if timed_tf > 0:
                        doc_map = doc_term_tfs.get(path)
                        if doc_map is None:
                            doc_term_tfs[path] = {term: timed_tf}
                            seen_count += 1
                        elif term not in doc_map:
                            doc_map[term] = timed_tf
                            seen_count += 1
                        else:
                            doc_map[term] += timed_tf
            term_df[term] = seen_count

        if not doc_term_tfs:
            return {}, {}, 1.0, []

        n_docs, avgdl = index.corpus_stats(ref_day_iso, searching_archive=searching_archive)
        # 采用严格正定平滑 IDF，避免高频聚焦语料中出现 0 或负 IDF 导致排序坍缩
        term_idf = {
            term: math.log(1.0 + (n_docs - term_df[term] + 0.5) / (term_df[term] + 0.5))
            for term in query_terms
        }
        total_q_idf = sum(term_idf.values()) or 1.0

        doc_scores: dict[str, _DocScore] = {}
        query_len = len(query_set)
        for path, tfs in doc_term_tfs.items():
            entry = doc_entries[path]
            if entry.timed_chunks:
                if path in timed_eval_cache:
                    timed_active = timed_eval_cache[path][0]
                else:
                    timed_active = sum(1 for ud, _, _ in entry.timed_chunks if ud >= ref_day_iso)
                doc_len = entry.perm_chunk_count + timed_active
            else:
                doc_len = entry.perm_chunk_count
            if doc_len <= 0:
                continue

            norm_len = 1.0 - _DOC_BM25_B + _DOC_BM25_B * (doc_len / avgdl)
            bm25_sum = 0.0
            matched_idf = 0.0
            for term, tf in tfs.items():
                idf_val = term_idf[term]
                matched_idf += idf_val
                bm25_sum += idf_val * (tf * (_DOC_BM25_K1 + 1.0)) / (tf + _DOC_BM25_K1 * norm_len)
            doc_cov = len(tfs) / query_len
            doc_idf_cov = matched_idf / total_q_idf
            doc_scores[path] = (bm25_sum, doc_cov, doc_idf_cov, len(tfs))

        top_doc_paths = [
            path
            for path, _ in sorted(
                doc_scores.items(),
                key=lambda item: (-(item[1][0] * (1.0 + 0.8 * item[1][2] + 0.4 * item[1][1])), item[0]),
            )[:top_doc_limit]
        ]
        return doc_scores, term_idf, total_q_idf, top_doc_paths

    # 按路径索引批量拉取候选文档的全部非过期行，并在同一 IDF 尺度下计算行级匹配强度与行级门控状态
    def _score_candidate_lines(
        self,
        index: _RootFTSIndex,
        candidate_paths: list[str],
        query_set: set[str],
        term_idf: dict[str, float],
        total_q_idf: float,
        global_bm25_map: dict[tuple[str, int], float],
        *,
        min_matched: int,
        ref_day_iso: str,
        searching_archive: bool,
    ) -> dict[str, list[_LineCandidate]]:
        placeholders = ",".join("?" for _ in candidate_paths)
        chunk_rows = index.conn.execute(
            f"""
            SELECT
                m.path,
                m.line_no,
                m.section,
                f.section_tokens,
                f.body_tokens,
                f.context_tokens
            FROM chunks_meta AS m
            JOIN chunks_fts AS f ON f.rowid = m.id
            WHERE m.path IN ({placeholders})
              AND (? = 1 OR m.is_archive = 0)
              AND (m.until_date = '' OR m.until_date >= ?)
            """,
            (*candidate_paths, 1 if searching_archive else 0, ref_day_iso),
        ).fetchall()

        doc_entries = index.doc_entries
        path_matched_cache = {path: (doc_entries[path].path_terms & query_set) for path in candidate_paths}
        sec_matched_cache: dict[str, set[str]] = {}
        lines_by_path: dict[str, list[_LineCandidate]] = {}
        query_len = len(query_set)

        for path, line_no, section, sec_tok, body_tok, ctx_tok in chunk_rows:
            path_str = str(path)
            ln = int(line_no)
            p_set = path_matched_cache[path_str]
            s_set = sec_matched_cache.get(sec_tok)
            if s_set is None:
                s_set = set(sec_tok.split()) & query_set if sec_tok else set()
                sec_matched_cache[sec_tok] = s_set
            b_set = set(body_tok.split()) & query_set if body_tok else set()
            core_matched = p_set | s_set | b_set
            if not core_matched:
                continue

            c_set = set(ctx_tok.split()) & query_set if ctx_tok else set()
            all_matched = core_matched | c_set
            line_idf_score = 0.0
            core_idf_sum = 0.0
            for term in all_matched:
                idf_val = term_idf[term]
                weight = 0.0
                if term in b_set:
                    weight += 3.0
                    core_idf_sum += idf_val
                elif term in s_set:
                    core_idf_sum += idf_val * 0.85
                if term in s_set:
                    weight += 1.5
                if term in p_set:
                    weight += 0.4
                if term in c_set and term not in b_set:
                    weight += 0.4
                line_idf_score += idf_val * weight

            line_cov = len(all_matched) / query_len
            body_ratio = len(b_set) / query_len
            local_idf_cov = min(1.0, core_idf_sum / total_q_idf)
            sql_bm25 = global_bm25_map.get((path_str, ln), 0.0)
            high_coverage = line_cov >= 0.6
            # 长查询上若单行同时命中 >=3 个词且 BM25 显著高（>=10），即使中文 bigram 分母偏大也应放行
            high_conf_bm25 = len(all_matched) >= 3 and sql_bm25 >= 10.0
            line_passes = (
                len(all_matched) >= min_matched
                and (line_cov >= self.config.min_term_coverage or high_conf_bm25)
                and (
                    index.total_chunks < 10
                    or sql_bm25 >= self.config.min_bm25_score
                    or high_coverage
                    or line_idf_score >= self.config.min_bm25_score * 3.0
                )
            )
            line_strength = (line_idf_score / 3.0) * (1.0 + 0.6 * line_cov + 0.4 * body_ratio)
            lines_by_path.setdefault(path_str, []).append(
                (line_strength, sql_bm25, local_idf_cov, ln, str(section), frozenset(all_matched), line_passes)
            )
        return lines_by_path

    # 在单篇命中文件内基于最大边际词项覆盖（MMR）挑选至多 max_windows 个非重叠高分窗口锚点行
    @staticmethod
    def _select_snippet_anchors(
        line_items: list[_LineCandidate],
        term_idf: dict[str, float],
        total_q_idf: float,
        *,
        max_windows: int,
    ) -> list[int]:
        primary = line_items[0]
        selected_anchors = [primary[3]]
        covered_terms = set(primary[5])
        primary_strength = primary[0]
        remaining = [item for item in line_items[1:] if abs(item[3] - primary[3]) > 2]

        while len(selected_anchors) < max_windows and remaining:
            best_cand: _LineCandidate | None = None
            best_marginal = -1.0
            for cand in remaining:
                c_strength, _, _, _, _, c_matched, _ = cand
                novel_terms = c_matched - covered_terms
                novel_ratio = sum(term_idf[t] for t in novel_terms) / total_q_idf
                # 无新增未覆盖查询词且局部得分显著弱于主行时不再强行拼入冗余片段，防止上下文膨胀
                if not novel_terms and c_strength < primary_strength * 0.35:
                    continue
                marginal = c_strength * (1.0 + 1.5 * novel_ratio) + (2.0 * novel_ratio * primary_strength)
                if marginal > best_marginal:
                    best_marginal = marginal
                    best_cand = cand
            if best_cand is None:
                break
            chosen_line = best_cand[3]
            selected_anchors.append(chosen_line)
            covered_terms.update(best_cand[5])
            remaining = [item for item in remaining if abs(item[3] - chosen_line) > 2]
        return selected_anchors

    # 执行增量同步 + 文档级/行级两层过期安全融合检索 + 严格负例门控 + 每文件 1 槽多片段合并
    def search_hits(
        self,
        memory: "MemoryStore",
        query: str,
        root: str = "data/memory",
        limit: int = 10,
        today: date | None = None,
    ) -> list[SearchHit]:
        query_terms = list(dict.fromkeys(tokenize_text(query, for_query=True)))
        if not query_terms:
            raise ValueError("搜索关键词不能为空。")

        ref_day_iso = (today or today_shanghai()).isoformat()
        target_dir = memory.resolve_path(root, write=False)
        searchable, searching_archive = memory.iter_searchable_files(root)
        if not searchable:
            return []

        query_set = set(query_terms)
        # 较长查询（>=4 个有效词）要求至少命中 2 个词元，避免单个高频实体词触发假阳性
        min_matched = 2 if len(query_set) >= 4 else 1

        cache_key = (memory.data_root, target_dir)
        index = self._indices.get(cache_key)
        if index is None:
            index = _RootFTSIndex()
            self._indices[cache_key] = index
        index.sync(searchable, is_archive_root=searching_archive)

        # 1. 文档级过期安全召回：捕捉实体/主题/时间跨行分散的正主文档
        top_doc_limit = max(limit * 8, 40)
        doc_scores, term_idf, total_q_idf, top_doc_paths = self._collect_doc_matches(
            index,
            query_terms,
            query_set,
            ref_day_iso=ref_day_iso,
            searching_archive=searching_archive,
            top_doc_limit=top_doc_limit,
        )
        if not doc_scores:
            return []

        # 2. 全局行级 SQLite FTS5 BM25 召回：确保超长文档中的单行精准高分命中必进候选集
        fts_expr = " OR ".join(f'"{term}"' for term in query_terms)
        candidate_limit = max(limit * 16, 80)
        global_rows = index.conn.execute(
            """
            SELECT
                m.path,
                m.line_no,
                -bm25(chunks_fts, 0.4, 1.5, 3.0, 0.4) AS bm25_score
            FROM chunks_fts AS f
            JOIN chunks_meta AS m ON m.id = f.rowid
            WHERE chunks_fts MATCH ?
              AND (? = 1 OR m.is_archive = 0)
              AND (m.until_date = '' OR m.until_date >= ?)
            ORDER BY bm25(chunks_fts, 0.4, 1.5, 3.0, 0.4)
            LIMIT ?
            """,
            (fts_expr, 1 if searching_archive else 0, ref_day_iso, candidate_limit),
        ).fetchall()

        global_bm25_map: dict[tuple[str, int], float] = {}
        candidate_paths_set: set[str] = set(top_doc_paths)
        line_doc_budget = max(limit * 6, 30)
        added_from_lines = 0
        for path_raw, line_raw, bm25_raw in global_rows:
            path_str = str(path_raw)
            global_bm25_map[(path_str, int(line_raw))] = max(0.0, float(bm25_raw))
            if path_str in doc_scores and path_str not in candidate_paths_set and added_from_lines < line_doc_budget:
                candidate_paths_set.add(path_str)
                added_from_lines += 1

        if not candidate_paths_set:
            return []

        # 3. 批量拉取候选文档的全部非过期行并统一行级打分
        lines_by_path = self._score_candidate_lines(
            index,
            sorted(candidate_paths_set),
            query_set,
            term_idf,
            total_q_idf,
            global_bm25_map,
            min_matched=min_matched,
            ref_day_iso=ref_day_iso,
            searching_archive=searching_archive,
        )

        # 4. 严格双层门控 + 文档级/行级平滑聚集融合重排（单行全命中获二次聚集加成，跨行文档靠整篇覆盖胜出）
        ranked_docs: list[tuple[float, str, int, str, list[_LineCandidate]]] = []
        for path, line_items in lines_by_path.items():
            d_bm25, d_cov, d_idf_cov, d_matched = doc_scores[path]
            line_items.sort(key=lambda item: (-item[0], -item[1], item[3]))
            best_line_strength, best_sql_bm25, best_local_idf_cov, best_ln, best_sec, _, _ = line_items[0]
            any_line_passes = any(item[6] for item in line_items)

            if d_matched < min_matched:
                continue
            doc_high_cov = d_cov >= 0.6
            doc_passes = (
                d_cov >= self.config.min_term_coverage
                and d_idf_cov >= self.config.min_term_coverage
                and (
                    index.total_chunks < 10
                    or max(d_bm25, best_sql_bm25) >= self.config.min_bm25_score
                    or doc_high_cov
                )
            )
            if not any_line_passes and not doc_passes:
                continue

            doc_strength = max(d_bm25, self.config.min_bm25_score, 0.1) * (1.0 + 0.8 * d_idf_cov + 0.4 * d_cov)
            line_strength = max(best_line_strength, self.config.min_bm25_score, 0.1)
            concentration_boost = 1.0 + _LOCAL_CONCENTRATION_BETA * (best_local_idf_cov ** 2)
            fused_score = round(
                (_DOC_FUSION_WEIGHT * doc_strength + _LINE_FUSION_WEIGHT * line_strength) * concentration_boost,
                4,
            )
            ranked_docs.append((fused_score, path, best_ln, best_sec, line_items))

        ranked_docs.sort(key=lambda item: (-item[0], item[1], item[2]))

        # 5. 按文件去重仅占 1 槽，并在单文件内合并至多 max_hits_per_file 个非重叠高分互补窗口
        hits: list[SearchHit] = []
        for score, path, best_ln, best_sec, line_items in ranked_docs[:limit]:
            lines, until_dates = index.file_lines.get(path, ([], []))
            if not lines or best_ln > len(lines):
                continue
            anchor_lines = self._select_snippet_anchors(
                line_items,
                term_idf,
                total_q_idf,
                max_windows=self.config.max_hits_per_file,
            )
            snippet = self._build_merged_snippet(lines, until_dates, anchor_lines, ref_day_iso)
            if not snippet:
                continue
            hits.append(
                SearchHit(
                    path=path,
                    line=best_ln,
                    section=best_sec,
                    snippet=snippet,
                    score=score,
                )
            )
        return hits


# 检索插件工厂函数：按 config/tools.json 的 retrieval 段装配实现 RetrieverProtocol 的 FTS5Retriever
def create_retriever(config: dict[str, object]) -> FTS5Retriever:
    return FTS5Retriever(FTS5Config.from_dict(config))


# FTS5 全文检索主板插件（外层继承 Plugin ABC，内层向 retrievers 插槽注册 RetrieverProtocol 实现）
class FTS5RetrieverPlugin(Plugin):
    plugin_id = RETRIEVER_NAME

    # 统一初始化生命周期：向 self.context.register_retriever 插槽登记 fts5_bm25 检索器
    def initialize(self) -> None:
        self.context.register_retriever(self.plugin_id, create_retriever)
