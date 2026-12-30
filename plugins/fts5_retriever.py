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
_CANDIDATE_MATCH_CHUNK_THRESHOLD = 2000

# 行级候选条目：(行级得分, SQLite BM25, 局部核心 IDF 覆盖率, 行号, 所属章节, 全命中词集, 是否通过行级门控)
_LineCandidate = tuple[float, float, float, int, str, frozenset[str], bool]
# 文档级统计：(文档 BM25, 文档词覆盖率, 文档 IDF 覆盖率, 命中词数)
_DocScore = tuple[float, float, float, int]


# 单篇文档的过期安全文档级快照：perm_tf 中 >0 为永久正文词频、0 为永久元数据补位哨兵，timed_chunks 隔离限时行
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
        self.revision = frozenset()
        self.conn = sqlite3.connect(":memory:", check_same_thread=False)
        self.conn.execute(
            "CREATE TABLE chunks_meta ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, path TEXT NOT NULL, line_no INTEGER NOT NULL, "
            "section TEXT NOT NULL, until_date TEXT NOT NULL, is_archive INTEGER NOT NULL)"
        )
        self.conn.execute("CREATE INDEX idx_chunks_meta_path ON chunks_meta(path)")
        self.conn.execute(
            "CREATE VIRTUAL TABLE chunks_fts USING fts5("
            "path_tokens, section_tokens, body_tokens, context_tokens, tokenize='unicode61 tokenchars ''_''')"
        )
        self.fingerprints: dict[str, tuple[int, int, int]] = {}
        self.file_lines: dict[str, tuple[list[str], list[str]]] = {}
        self.doc_entries: dict[str, _DocIndexEntry] = {}
        self.term_to_perm_docs: dict[str, dict[str, int]] = {}
        self.term_to_timed_docs: dict[str, set[str]] = {}
        self.has_archive_docs = False
        self._corpus_stats_cache: dict[tuple[str, bool], tuple[int, float, int]] = {}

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
            timed = self.term_to_timed_docs.get(term)
            if timed is not None:
                timed.discard(path)
                if not timed:
                    del self.term_to_timed_docs[term]

    # 将单篇文件的永久与限时词项快照写入文档级内存倒排表
    def _add_to_inverted(self, path: str, entry: _DocIndexEntry) -> None:
        for term, tf in entry.perm_tf.items():
            self.term_to_perm_docs.setdefault(term, {})[path] = tf
        for term in entry.timed_terms:
            self.term_to_timed_docs.setdefault(term, set()).add(path)

    # 按参考日期与归档开关计算可见非过期 (文档数, 平均有效长度, 活跃 chunk 总数)，同日查询 O(1) 复用且排除过期行污染
    def corpus_stats(self, ref_day_iso: str, *, searching_archive: bool) -> tuple[int, float, int]:
        cache_key = (ref_day_iso, searching_archive)
        cached = self._corpus_stats_cache.get(cache_key)
        if cached is not None:
            return cached
        total_docs = 0
        active_chunks = 0
        for entry in self.doc_entries.values():
            if not searching_archive and entry.is_archive:
                continue
            timed_active = sum(1 for ud, _, _ in entry.timed_chunks if ud >= ref_day_iso) if entry.timed_chunks else 0
            doc_len = entry.perm_chunk_count + timed_active
            if doc_len > 0:
                total_docs += 1
                active_chunks += doc_len
        n_docs = max(total_docs, 1)
        stats = (n_docs, max(active_chunks / n_docs, 1.0), active_chunks)
        if len(self._corpus_stats_cache) >= _CORPUS_STATS_CACHE_LIMIT:
            self._corpus_stats_cache.clear()
        self._corpus_stats_cache[cache_key] = stats
        return stats

    # 增量同步目录中的 Markdown/文本文件，仅重建新增、变更或被删除的文件索引（含目录清空时彻底清理孤儿条目）
    def sync(self, searchable: list[tuple[Path, str, bool]], *, is_archive_root: bool, memory: "MemoryStore") -> None:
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

        pending_fp = dict(self.fingerprints)
        pending_fl = dict(self.file_lines)
        pending_de = dict(self.doc_entries)
        touched_paths: list[str] = []
        added_entries: dict[str, _DocIndexEntry] = {}

        # 在事务内移除指定路径的 SQLite 索引并清理待提交内存字典
        def _drop_pending(path: str) -> None:
            self._delete_path(path)
            pending_fp.pop(path, None)
            pending_fl.pop(path, None)
            pending_de.pop(path, None)
            touched_paths.append(path)

        with self.conn:
            for old_path in removed_paths:
                _drop_pending(old_path)
            for resolved, display_path, is_memory, fp in to_reindex:
                try:
                    text = memory.search_text(resolved)
                except (OSError, UnicodeDecodeError):
                    _drop_pending(display_path)
                    continue
                self._delete_path(display_path)
                lines, until_dates, entry = self._index_file(
                    display_path, text, track_expiry=is_memory, is_archive=1 if is_archive_root else 0
                )
                pending_fl[display_path] = (lines, until_dates)
                pending_de[display_path] = entry
                pending_fp[display_path] = fp
                touched_paths.append(display_path)
                added_entries[display_path] = entry

        # 仅在 SQLite 事务提交成功后才切换内存缓存与倒排表，确保异常回滚时零失配
        for path in touched_paths:
            old_entry = self.doc_entries.get(path)
            if old_entry is not None:
                self._remove_from_inverted(path, old_entry)
        for path, new_entry in added_entries.items():
            self._add_to_inverted(path, new_entry)
        self.fingerprints = pending_fp
        self.file_lines = pending_fl
        self.doc_entries = pending_de
        self.has_archive_docs = any(entry.is_archive for entry in pending_de.values())
        self._corpus_stats_cache.clear()

    # 删除指定文件路径对应的全部元数据与 FTS5 倒排条目
    def _delete_path(self, display_path: str) -> None:
        rows = self.conn.execute("SELECT id FROM chunks_meta WHERE path = ?", (display_path,)).fetchall()
        if not rows:
            return
        self.conn.executemany("DELETE FROM chunks_fts WHERE rowid = ?", [(r[0],) for r in rows])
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
        path_tok, path_set = " ".join(path_tok_list), frozenset(path_tok_list)
        if not lines:
            return lines, until_dates, _DocIndexEntry(is_archive, path_set, 0, {}, (), frozenset())

        sections: list[str] = []
        body_toks: list[tuple[str, frozenset[str]]] = []
        current_sec = ""
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("#"):
                current_sec = stripped.lstrip("# ").strip() or current_sec
                body_toks.append(("", frozenset()))
            elif stripped:
                toks = tokenize_text(line, for_query=False)
                body_toks.append((" ".join(toks), frozenset(toks)))
            else:
                body_toks.append(("", frozenset()))
            sections.append(current_sec)

        has_content_line = any(item[0] for item in body_toks)
        sec_tok_cache: dict[str, tuple[str, frozenset[str]]] = {}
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
            body_tok, body_set = body_toks[idx - 1] if not is_heading else (sec_tok, sec_set)

            # 仅把同文件内无过期标签的相邻行并入低权 context_tokens，避免已过期行借邻居行泄漏
            ctx_tok = " ".join(
                body_toks[n][0] for n in (idx - 2, idx) if 0 <= n < len(lines) and not until_dates[n] and body_toks[n][0]
            )
            until_val = until_dates[idx - 1]
            cur = self.conn.execute(
                "INSERT INTO chunks_meta (path, line_no, section, until_date, is_archive) VALUES (?, ?, ?, ?, ?)",
                (display_path, idx, sec_str, until_val, is_archive),
            )
            self.conn.execute(
                "INSERT INTO chunks_fts (rowid, path_tokens, section_tokens, body_tokens, context_tokens) "
                "VALUES (?, ?, ?, ?, ?)",
                (cur.lastrowid, path_tok, sec_tok, body_tok, ctx_tok),
            )

            # 严格以 chunks_meta 行级条目派生文档级词袋，过期行绝不混入 perm_tf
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

        # 元数据补位词记为 0 哨兵：仅当整篇无正文命中该词时按 tf=1 计，避免与未过期限时正文词相加致 tf 虚高翻倍
        if perm_chunk_count > 0:
            for term in perm_meta_terms:
                perm_tf.setdefault(term, 0)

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
        return cls(min_term_coverage=coverage, min_bm25_score=min_bm25, max_hits_per_file=per_file)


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
        self, memory: "MemoryStore", query: str, root: str = "data/memory", limit: int = 10, today: date | None = None
    ) -> list[SearchHit]:
        loop = asyncio.get_running_loop()
        async with self._get_async_lock():
            # 若前序调用在工作线程中途被取消，先隔离等待其收尾后再派发新任务，彻底避免双线程并发写同一 SQLite 连接
            prev = self._inflight
            if prev is not None and not prev.done() and self._inflight_loop is loop:
                with contextlib.suppress(Exception):
                    await asyncio.shield(prev)
            if self._close_pending and (self._inflight is None or self._inflight.done()):
                self._close_indices_now()
            fut = loop.run_in_executor(None, self.search_hits, memory, query, root, limit, today)
            self._inflight, self._inflight_loop = fut, loop
            fut.add_done_callback(self._on_inflight_done)
            return await asyncio.shield(fut)

    # 将同一文件内多个高分锚点的 [line-2, line+2] 窗口合并为有序片段，合并重叠/相邻区间、用 ... 分隔非相邻块并严格隐藏过期行
    @staticmethod
    def _build_merged_snippet(lines: list[str], until_dates: list[str], anchor_lines: list[int], ref_day_iso: str) -> str:
        total = len(lines)
        merged: list[list[int]] = []
        for line_no in sorted(anchor_lines):
            start, end = max(1, line_no - 2), min(total, line_no + 2)
            if merged and start <= merged[-1][1] + 1:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        blocks = [
            "\n".join(rendered)
            for start, end in merged
            if (
                rendered := [
                    f"  {n}: {lines[n - 1]}"
                    for n in range(start, end + 1)
                    if not (until_dates[n - 1] and until_dates[n - 1] < ref_day_iso)
                ]
            )
        ]
        return "\n  ...\n".join(blocks)

    # 在过期安全的文档级倒排表上聚合可见文档词频、平滑 IDF、活跃 chunk 总数、文档级 BM25 与 Top-M 候选
    @staticmethod
    def _collect_doc_matches(
        index: _RootFTSIndex,
        query_terms: list[str],
        query_set: set[str],
        *,
        ref_day_iso: str,
        searching_archive: bool,
        top_doc_limit: int,
    ) -> tuple[dict[str, _DocScore], dict[str, float], float, list[str], int]:
        doc_entries = index.doc_entries
        filter_archive = (not searching_archive) and index.has_archive_docs
        doc_term_tfs: dict[str, dict[str, int]] = {}
        term_df: dict[str, int] = {}
        timed_eval_cache: dict[str, tuple[int, dict[str, int], set[str]]] = {}

        # 按 ref_day_iso 实时过滤单篇文件的限时 chunk，保证已过期行对文档级词频与 DF 的贡献严格为 0
        def _active_timed_stats(path: str, entry: _DocIndexEntry) -> tuple[int, dict[str, int], set[str]]:
            cached = timed_eval_cache.get(path)
            if cached is not None:
                return cached
            active_cnt = 0
            body_tf: dict[str, int] = {}
            meta_seen: set[str] = set()
            for until_val, body_set, meta_set in entry.timed_chunks:
                if until_val >= ref_day_iso:
                    active_cnt += 1
                    for t in body_set & query_set:
                        body_tf[t] = body_tf.get(t, 0) + 1
                    meta_seen.update(meta_set & query_set)
            result = (active_cnt, body_tf, meta_seen)
            timed_eval_cache[path] = result
            return result

        # 将单篇文档的词频写入聚合表（0 代表元数据补位哨兵；正文词频 >0 覆盖 0 不叠加），返回是否为该词新增文档
        def _record_doc_term(path: str, term: str, tf_val: int) -> int:
            doc_map = doc_term_tfs.get(path)
            if doc_map is None:
                doc_term_tfs[path] = {term: tf_val}
                return 1
            prev = doc_map.get(term)
            if prev is None:
                doc_map[term] = tf_val
                return 1
            if tf_val > 0:
                doc_map[term] = prev + tf_val
            return 0

        for term in query_terms:
            seen_count = 0
            for path, tf in index.term_to_perm_docs.get(term, {}).items():
                if not (filter_archive and doc_entries[path].is_archive):
                    seen_count += _record_doc_term(path, term, tf)
            for path in index.term_to_timed_docs.get(term, ()):
                entry = doc_entries[path]
                if filter_archive and entry.is_archive:
                    continue
                active_cnt, timed_body_tf, timed_meta = _active_timed_stats(path, entry)
                if active_cnt <= 0:
                    continue
                if (body_val := timed_body_tf.get(term, 0)) > 0:
                    seen_count += _record_doc_term(path, term, body_val)
                elif term in timed_meta:
                    seen_count += _record_doc_term(path, term, 0)
            term_df[term] = seen_count

        if not doc_term_tfs:
            return {}, {}, 1.0, [], 0

        n_docs, avgdl, active_chunks = index.corpus_stats(ref_day_iso, searching_archive=searching_archive)
        # 采用严格正定平滑 IDF，避免高频聚焦语料中出现 0 或负 IDF 导致排序坍缩
        term_idf = {t: math.log(1.0 + (n_docs - term_df[t] + 0.5) / (term_df[t] + 0.5)) for t in query_terms}
        total_q_idf = sum(term_idf.values()) or 1.0

        doc_scores: dict[str, _DocScore] = {}
        query_len = len(query_set)
        for path, tfs in doc_term_tfs.items():
            entry = doc_entries[path]
            timed_active = (
                timed_eval_cache[path][0]
                if path in timed_eval_cache
                else sum(1 for ud, _, _ in entry.timed_chunks if ud >= ref_day_iso)
            ) if entry.timed_chunks else 0
            doc_len = entry.perm_chunk_count + timed_active
            if doc_len <= 0:
                continue
            norm_len = 1.0 - _DOC_BM25_B + _DOC_BM25_B * (doc_len / avgdl)
            bm25_sum = 0.0
            matched_idf = 0.0
            for term, raw_tf in tfs.items():
                eff_tf = raw_tf if raw_tf > 0 else 1
                idf_val = term_idf[term]
                matched_idf += idf_val
                bm25_sum += idf_val * (eff_tf * (_DOC_BM25_K1 + 1.0)) / (eff_tf + _DOC_BM25_K1 * norm_len)
            doc_scores[path] = (bm25_sum, len(tfs) / query_len, matched_idf / total_q_idf, len(tfs))

        top_doc_paths = [
            path
            for path, _ in sorted(
                doc_scores.items(),
                key=lambda item: (-(item[1][0] * (1.0 + 0.8 * item[1][2] + 0.4 * item[1][1])), item[0]),
            )[:top_doc_limit]
        ]
        return doc_scores, term_idf, total_q_idf, top_doc_paths, active_chunks

    # 按成本自适应策略拉取候选文档的非过期行并在同一 IDF 尺度下打分（常规笔记走 path 索引，超大文件走 FTS5 MATCH）
    def _score_candidate_lines(
        self,
        index: _RootFTSIndex,
        candidate_paths: list[str],
        fts_expr: str,
        query_set: set[str],
        term_idf: dict[str, float],
        total_q_idf: float,
        global_bm25_map: dict[tuple[str, int], float],
        *,
        min_matched: int,
        active_chunks: int,
        ref_day_iso: str,
        searching_archive: bool,
    ) -> dict[str, list[_LineCandidate]]:
        doc_entries = index.doc_entries
        placeholders = ",".join("?" for _ in candidate_paths)
        est_chunks = sum(doc_entries[p].perm_chunk_count + len(doc_entries[p].timed_chunks) for p in candidate_paths)
        arch_flag = 1 if searching_archive else 0
        base_select = "SELECT m.path, m.line_no, m.section, f.section_tokens, f.body_tokens, f.context_tokens "
        common_filter = f"m.path IN ({placeholders}) AND (? = 1 OR m.is_archive = 0) AND (m.until_date = '' OR m.until_date >= ?)"
        # 候选行规模超阈值（如单文件万行日志）改走 FTS5 MATCH + LIMIT，防止 Python 扫描上万行；常规笔记直走 path B-tree 更省
        if est_chunks > _CANDIDATE_MATCH_CHUNK_THRESHOLD:
            row_cap = max(len(candidate_paths) * 8, 160)
            chunk_rows = index.conn.execute(
                f"{base_select}FROM chunks_fts AS f JOIN chunks_meta AS m ON m.id = f.rowid "
                f"WHERE chunks_fts MATCH ? AND {common_filter} ORDER BY bm25(chunks_fts, 0.4, 1.5, 3.0, 0.4) LIMIT ?",
                (fts_expr, *candidate_paths, arch_flag, ref_day_iso, row_cap),
            ).fetchall()
        else:
            chunk_rows = index.conn.execute(
                f"{base_select}FROM chunks_meta AS m JOIN chunks_fts AS f ON f.rowid = m.id WHERE {common_filter}",
                (*candidate_paths, arch_flag, ref_day_iso),
            ).fetchall()

        path_matched_cache = {path: (doc_entries[path].path_terms & query_set) for path in candidate_paths}
        sec_matched_cache: dict[str, set[str]] = {}
        seen_meta_sec: set[tuple[str, str]] = set()
        lines_by_path: dict[str, list[_LineCandidate]] = {}
        query_len = len(query_set)

        for path, line_no, section, sec_tok, body_tok, ctx_tok in chunk_rows:
            path_str, ln, sec_str = str(path), int(line_no), str(section)
            p_set = path_matched_cache[path_str]
            s_set = sec_matched_cache.get(sec_tok)
            if s_set is None:
                s_set = set(sec_tok.split()) & query_set if sec_tok else set()
                sec_matched_cache[sec_tok] = s_set
            b_set = set(body_tok.split()) & query_set if body_tok else set()
            core_matched = p_set | s_set | b_set
            if not core_matched:
                continue

            sql_bm25 = global_bm25_map.get((path_str, ln), 0.0)
            # 正文零命中且未进全局 BM25 Top-K 的同节冗余填充行仅保留首条代表行，避免整节 filler 挤占 Python 耗时
            if not b_set and sql_bm25 == 0.0:
                meta_key = (path_str, sec_str)
                if meta_key in seen_meta_sec:
                    continue
                seen_meta_sec.add(meta_key)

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
                    weight += 1.5
                    core_idf_sum += idf_val * 0.85
                if term in p_set:
                    weight += 0.4
                if term in c_set and term not in b_set:
                    weight += 0.4
                line_idf_score += idf_val * weight

            line_cov = len(all_matched) / query_len
            body_ratio = len(b_set) / query_len
            local_idf_cov = min(1.0, core_idf_sum / total_q_idf)
            # 长查询上若单行同时命中 >=3 个词且 BM25 显著高（>=10），即使中文 bigram 分母偏大也应放行
            high_conf_bm25 = len(all_matched) >= 3 and sql_bm25 >= 10.0
            line_passes = (
                len(all_matched) >= min_matched
                and (line_cov >= self.config.min_term_coverage or high_conf_bm25)
                and (
                    active_chunks < 10
                    or sql_bm25 >= self.config.min_bm25_score
                    or line_cov >= 0.6
                    or line_idf_score >= self.config.min_bm25_score * 3.0
                )
            )
            line_strength = (line_idf_score / 3.0) * (1.0 + 0.6 * line_cov + 0.4 * body_ratio)
            lines_by_path.setdefault(path_str, []).append(
                (line_strength, sql_bm25, local_idf_cov, ln, sec_str, frozenset(all_matched), line_passes)
            )
        return lines_by_path

    # 在单篇命中文件内基于最大边际词项覆盖（MMR）挑选至多 max_windows 个非重叠高分窗口锚点行
    @staticmethod
    def _select_snippet_anchors(
        line_items: list[_LineCandidate], term_idf: dict[str, float], total_q_idf: float, *, max_windows: int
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
                # 无新增未覆盖查询词且局部得分显著弱于主行时不再拼入冗余片段，防止上下文膨胀
                if not novel_terms and c_strength < primary_strength * 0.35:
                    continue
                marginal = c_strength * (1.0 + 1.5 * novel_ratio) + (2.0 * novel_ratio * primary_strength)
                if marginal > best_marginal:
                    best_marginal, best_cand = marginal, cand
            if best_cand is None:
                break
            chosen_line = best_cand[3]
            selected_anchors.append(chosen_line)
            covered_terms.update(best_cand[5])
            remaining = [item for item in remaining if abs(item[3] - chosen_line) > 2]
        return selected_anchors

    # 执行增量同步 + 文档级/行级两层过期安全融合检索 + 严格负例门控 + 每文件 1 槽多片段合并
    def search_hits(
        self, memory: "MemoryStore", query: str, root: str = "data/memory", limit: int = 10, today: date | None = None
    ) -> list[SearchHit]:
        query_terms = list(dict.fromkeys(tokenize_text(query, for_query=True)))
        if not query_terms:
            raise ValueError("搜索关键词不能为空。")

        ref_day_iso = (today or today_shanghai()).isoformat()
        target_dir = memory.resolve_path(root, write=False)
        searchable, searching_archive = memory.iter_searchable_files(root)
        cache_key = (memory.data_root, target_dir)
        if not searchable:
            # 目录被删空时仍须触发空 sync，彻底回收已缓存的 SQLite 与内存倒排孤儿条目
            if (cached_index := self._indices.get(cache_key)) is not None:
                cached_index.sync([], is_archive_root=searching_archive, memory=memory)
            return []

        query_set = set(query_terms)
        # 较长查询（>=4 个有效词）要求至少命中 2 个词元，避免单个高频实体词触发假阳性
        min_matched = 2 if len(query_set) >= 4 else 1

        index = self._indices.get(cache_key)
        # 归档与原话保留原文件时，文件指纹不能反映助手可见性变化。
        if index is None or index.revision != memory.forgotten.revision:
            if index is not None:
                index.close()
            index = _RootFTSIndex()
            index.revision = memory.forgotten.revision
            self._indices[cache_key] = index
        index.sync(searchable, is_archive_root=searching_archive, memory=memory)

        # 1. 文档级过期安全召回：捕捉实体/主题/时间跨行分散的正主文档
        doc_scores, term_idf, total_q_idf, top_doc_paths, active_chunks = self._collect_doc_matches(
            index,
            query_terms,
            query_set,
            ref_day_iso=ref_day_iso,
            searching_archive=searching_archive,
            top_doc_limit=max(limit * 4, 20),
        )
        if not doc_scores:
            return []

        # 2. 全局行级 SQLite FTS5 BM25 召回：确保超长文档中的单行精准高分命中必进候选集
        fts_expr = " OR ".join(f'"{term}"' for term in query_terms)
        global_rows = index.conn.execute(
            "SELECT m.path, m.line_no, -bm25(chunks_fts, 0.4, 1.5, 3.0, 0.4) "
            "FROM chunks_fts AS f JOIN chunks_meta AS m ON m.id = f.rowid "
            "WHERE chunks_fts MATCH ? AND (? = 1 OR m.is_archive = 0) AND (m.until_date = '' OR m.until_date >= ?) "
            "ORDER BY bm25(chunks_fts, 0.4, 1.5, 3.0, 0.4) LIMIT ?",
            (fts_expr, 1 if searching_archive else 0, ref_day_iso, max(limit * 16, 80)),
        ).fetchall()

        global_bm25_map: dict[tuple[str, int], float] = {}
        candidate_paths_set: set[str] = set(top_doc_paths)
        line_doc_budget = max(limit * 2, 10)
        added_from_lines = 0
        for path_raw, line_raw, bm25_raw in global_rows:
            path_str = str(path_raw)
            global_bm25_map[(path_str, int(line_raw))] = max(0.0, float(bm25_raw))
            if path_str in doc_scores and path_str not in candidate_paths_set and added_from_lines < line_doc_budget:
                candidate_paths_set.add(path_str)
                added_from_lines += 1
        if not candidate_paths_set:
            return []

        # 3. 批量拉取候选文档的非过期行并统一行级打分
        lines_by_path = self._score_candidate_lines(
            index,
            sorted(candidate_paths_set),
            fts_expr,
            query_set,
            term_idf,
            total_q_idf,
            global_bm25_map,
            min_matched=min_matched,
            active_chunks=active_chunks,
            ref_day_iso=ref_day_iso,
            searching_archive=searching_archive,
        )

        # 4. 严格双层门控 + 文档级/行级平滑聚集融合重排（单行全命中获二次聚集加成，跨行文档靠整篇覆盖胜出）
        ranked_docs: list[tuple[float, str, int, str, list[_LineCandidate]]] = []
        for path, line_items in lines_by_path.items():
            d_bm25, d_cov, d_idf_cov, d_matched = doc_scores[path]
            line_items.sort(key=lambda item: (-item[0], -item[1], item[3]))
            best_line_strength, best_sql_bm25, best_local_idf_cov, best_ln, best_sec, _, _ = line_items[0]
            if d_matched < min_matched:
                continue
            any_line_passes = any(item[6] for item in line_items)
            doc_passes = (
                d_cov >= self.config.min_term_coverage
                and d_idf_cov >= self.config.min_term_coverage
                and (active_chunks < 10 or max(d_bm25, best_sql_bm25) >= self.config.min_bm25_score or d_cov >= 0.6)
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

        # 5. 按文件去重仅占 1 槽，并在单文件内合并至多 max_hits_per_file 个非重叠高分互补窗口（跳过偶发空摘要不提前截断）
        hits: list[SearchHit] = []
        for score, path, best_ln, best_sec, line_items in ranked_docs:
            if len(hits) >= limit:
                break
            lines, until_dates = index.file_lines.get(path, ([], []))
            if not lines or best_ln > len(lines):
                continue
            anchor_lines = self._select_snippet_anchors(
                line_items, term_idf, total_q_idf, max_windows=self.config.max_hits_per_file
            )
            snippet = self._build_merged_snippet(lines, until_dates, anchor_lines, ref_day_iso)
            if not snippet:
                continue
            hits.append(SearchHit(path=path, line=best_ln, section=best_sec, snippet=snippet, score=score))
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
