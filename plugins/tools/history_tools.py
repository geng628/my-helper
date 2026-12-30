"""只读增量 FTS5 历史对话检索插件：通过 asyncio.to_thread 卸载重分词与 FTS5 检索，免改写源库并脱敏外部不透明会话标识。"""
from __future__ import annotations

import asyncio
import sqlite3
import threading
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from personal_assistant.agent.tools import tool
from personal_assistant.shared.forgetting import ForgottenFacts
from personal_assistant.shared.output_truncation import truncate_utf8
from personal_assistant.shared.text_search import (
    parse_retrieval_thresholds,
    tokenize_text,
    validate_retrieval_thresholds,
)

DEFAULT_HISTORY_LIMIT = 5
DEFAULT_CONTEXT_WINDOW = 1
MAX_MATCHED_MSG_CHARS = 1800
MAX_NEIGHBOR_MSG_CHARS = 600
MAX_OUTPUT_BYTES = 10000
MAX_CACHED_DBS = 16
VALID_HISTORY_SCOPES: tuple[str, ...] = ("current", "all")


# 历史对话检索阈值配置（与 FTS5Config 共享 text_search 阈值解析原语，解除跨插件耦合）
@dataclass(frozen=True)
class HistorySearchConfig:
    min_term_coverage: float = 0.22
    min_bm25_score: float = 0.1

    # 校验覆盖率与 BM25 下限取值合法性（复用共享阈值校验原语）
    def __post_init__(self) -> None:
        validate_retrieval_thresholds(self.min_term_coverage, self.min_bm25_score)

    # 从字典或 Mapping 配置解析 HistorySearchConfig 并校验取值范围
    @classmethod
    def from_dict(cls, raw: Mapping[str, object] | None) -> "HistorySearchConfig":
        coverage, min_bm25 = parse_retrieval_thresholds(raw)
        return cls(min_term_coverage=coverage, min_bm25_score=min_bm25)


# 单条历史对话搜索命中结果（含同会话相邻上下文窗口）
@dataclass(frozen=True)
class HistoryHit:
    msg_id: int
    chat_id: str
    role: str
    created_at: str
    score: float
    context_messages: tuple[tuple[int, str, str, str], ...]
    prev_matched: bool = False


# 单个 chat_history.sqlite3 对应的内存增量 FTS5 索引容器（工作线程同步检索 + 连接级线程锁 + 非阻塞延迟关库）
class _HistoryFTSIndex:
    # 初始化跨线程安全内存 SQLite FTS5 表结构、协程串行锁、连接线程锁与增量同步游标
    def __init__(self) -> None:
        self.forgotten: ForgottenFacts | None = None
        self._lock: asyncio.Lock | None = None
        self._lock_loop: asyncio.AbstractEventLoop | None = None
        self._conn_lock = threading.Lock()
        self.conn = sqlite3.connect(":memory:", check_same_thread=False)
        self.conn.execute(
            """
            CREATE TABLE msg_meta (
                id INTEGER PRIMARY KEY,
                chat_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        self.conn.execute("CREATE INDEX idx_msg_meta_chat ON msg_meta(chat_id, id)")
        self.conn.execute(
            """
            CREATE VIRTUAL TABLE msg_fts USING fts5(
                body_tokens,
                prev_tokens,
                tokenize='unicode61 tokenchars ''_'''
            )
            """
        )
        self.db_ino = -1
        self.last_indexed_id = 0
        self.indexed_count = 0
        self.last_tokens_by_chat: dict[str, str] = {}
        self._active_users = 0
        self._retired = False
        self._close_pending = False
        self._closed = False

    # 按需在当前运行事件循环内获取协程串行锁（防止同库多协程并发耗尽线程池，跨新事件循环自动重建）
    def _get_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._lock is None or self._lock_loop is not loop:
            self._lock = asyncio.Lock()
            self._lock_loop = loop
        return self._lock

    # 在已持有连接线程锁前提下幂等关闭底层内存 FTS5 连接
    def _close_locked(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.conn.close()

    # 非阻塞尝试获取连接锁并完成挂起关库（供主事件循环与工作线程退出边界共用，绝不阻塞主循环）
    def _try_close_now(self) -> None:
        if self._conn_lock.acquire(blocking=False):
            try:
                if self._close_pending:
                    self._close_locked()
            finally:
                self._conn_lock.release()

    # 幂等关闭内存 FTS5 连接；若因协程取消仍有工作线程占用连接，则延迟至工作线程退出时自动收尾
    def close(self) -> None:
        self._close_pending = True
        self._try_close_now()

    # 在已持有连接线程锁前提下清空内存索引与游标状态，用于库文件重建或切换时的干净重置
    def _reset_locked(self) -> None:
        with self.conn:
            self.conn.execute("DELETE FROM msg_fts")
            self.conn.execute("DELETE FROM msg_meta")
        self.last_indexed_id = 0
        self.indexed_count = 0
        self.last_tokens_by_chat.clear()

    # 在已持有连接线程锁前提下以只读 URI 同步源库新消息并完成分词入库（检测到删库重建时自动重置）
    def _sync_locked(self, db_path: Path) -> bool:
        if self._closed or self._close_pending:
            return False
        resolved = db_path.resolve()
        try:
            st = resolved.stat()
        except OSError:
            self._reset_locked()
            self.db_ino = -1
            return False

        ro_uri = f"{resolved.as_uri()}?mode=ro"
        ro_conn: sqlite3.Connection | None = None
        try:
            ro_conn = sqlite3.connect(ro_uri, uri=True, timeout=5.0)
            try:
                stat_row = ro_conn.execute(
                    "SELECT COALESCE(MAX(id), 0), COUNT(*) FROM messages"
                ).fetchone()
            except sqlite3.OperationalError:
                self._reset_locked()
                self.db_ino = -1
                return False
            max_id = int(stat_row[0]) if stat_row else 0
            total_count = int(stat_row[1]) if stat_row else 0

            if (
                st.st_ino != self.db_ino
                or max_id < self.last_indexed_id
                or total_count < self.indexed_count
            ):
                self._reset_locked()
                self.db_ino = st.st_ino

            if max_id == self.last_indexed_id and total_count == self.indexed_count:
                return True

            rows = list(
                ro_conn.execute(
                    """
                    SELECT id, chat_id, role, content, created_at
                    FROM messages
                    WHERE id > ?
                    ORDER BY id ASC
                    """,
                    (self.last_indexed_id,),
                ).fetchall()
            )
        except sqlite3.Error:
            self._reset_locked()
            self.db_ino = -1
            return False
        finally:
            if ro_conn is not None:
                ro_conn.close()

        if not rows:
            return True

        pending_tokens = dict(self.last_tokens_by_chat)
        pending_last_id = self.last_indexed_id
        pending_count = self.indexed_count
        with self.conn:
            for msg_id, chat_id, role, content, created_at in rows:
                mid = int(msg_id)
                cid = str(chat_id)
                text = str(content)
                if self.forgotten is not None:
                    text = self.forgotten.mask(text)
                body_tok = " ".join(tokenize_text(text, for_query=False))
                # prev_tokens 仅引用同一会话前一条消息，严格保证单向追加与 before_msg_id 隔离
                prev_tok = pending_tokens.get(cid, "")
                self.conn.execute(
                    """
                    INSERT INTO msg_meta (id, chat_id, role, content, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (mid, cid, str(role), text, str(created_at)),
                )
                self.conn.execute(
                    """
                    INSERT INTO msg_fts (rowid, body_tokens, prev_tokens)
                    VALUES (?, ?, ?)
                    """,
                    (mid, body_tok, prev_tok),
                )
                pending_tokens[cid] = body_tok
                pending_last_id = mid
                pending_count += 1
        # 仅在 SQLite 事务成功提交后再推进内存游标，避免异常回滚后游标漂移
        self.last_tokens_by_chat = pending_tokens
        self.last_indexed_id = pending_last_id
        self.indexed_count = pending_count
        return True

    # 在已持有连接线程锁前提下执行 FTS5 BM25 召回、词覆盖率双门控打分与同会话上下文拼装
    def _query_locked(
        self,
        *,
        fts_expr: str,
        query_set: set[str],
        min_matched: int,
        candidate_limit: int,
        clean_chat: str | None,
        before_msg_id: int | None,
        limit_val: int,
        window_val: int,
        cfg: HistorySearchConfig,
    ) -> list[HistoryHit]:
        rows = self.conn.execute(
            """
            SELECT
                m.id,
                m.chat_id,
                m.role,
                m.created_at,
                -bm25(msg_fts, 3.0, 0.8) AS bm25_score,
                f.body_tokens,
                f.prev_tokens
            FROM msg_fts AS f
            JOIN msg_meta AS m ON m.id = f.rowid
            WHERE msg_fts MATCH ?
              AND (? IS NULL OR m.chat_id = ?)
              AND (? IS NULL OR m.id < ?)
            ORDER BY bm25(msg_fts, 3.0, 0.8)
            LIMIT ?
            """,
            (fts_expr, clean_chat, clean_chat, before_msg_id, before_msg_id, candidate_limit),
        ).fetchall()

        total_msgs = int(
            self.conn.execute(
                """
                SELECT COUNT(*)
                FROM msg_meta
                WHERE (? IS NULL OR chat_id = ?)
                  AND (? IS NULL OR id < ?)
                """,
                (clean_chat, clean_chat, before_msg_id, before_msg_id),
            ).fetchone()[0]
        )

        scored: list[tuple[float, int, str, str, str, bool]] = []
        for msg_id, m_chat_id, role, created_at, bm25_score, b_tok, p_tok in rows:
            body_terms = set(str(b_tok).split())
            prev_terms = set(str(p_tok).split())
            all_terms = body_terms | prev_terms
            matched_body = query_set & body_terms
            matched_all = query_set & all_terms
            prev_matched = bool(query_set & prev_terms)
            if not matched_body:
                continue
            if len(matched_all) < min_matched:
                continue
            bm25_val = max(0.0, float(bm25_score))
            coverage = len(matched_all) / len(query_set)
            # 单主题会话多数消息含共同主题词时，SQLite FTS5 的 IDF<=0 会钳位到 1e-6，放宽 >=0.6 覆盖（如 2/3 查询）避免误杀
            high_coverage = coverage >= 0.6
            if total_msgs >= 10 and bm25_val < cfg.min_bm25_score and not high_coverage:
                continue
            high_conf_bm25 = len(matched_all) >= 3 and bm25_val >= 10.0
            if coverage < cfg.min_term_coverage and not high_conf_bm25:
                continue
            body_ratio = len(matched_body) / len(query_set)
            # 对 IDF 钳位导致的极小正 bm25 值（~1e-6）同步托底，防止 round 后全坍缩成 0.0 而丢失覆盖率排序
            base_score = max(bm25_val, cfg.min_bm25_score, 0.1)
            final_score = round(base_score * (1.0 + 0.6 * coverage + 0.4 * body_ratio), 4)
            scored.append(
                (final_score, int(msg_id), str(m_chat_id), str(role), str(created_at), prev_matched)
            )

        scored.sort(key=lambda item: (-item[0], -item[1]))

        chosen: list[tuple[float, int, str, str, str, bool]] = []
        chosen_by_chat: dict[str, list[int]] = {}
        for item in scored:
            _, hit_id, m_chat_id, _, _, _ = item
            prev_ids = chosen_by_chat.setdefault(m_chat_id, [])
            if any(abs(hit_id - prev_id) <= window_val for prev_id in prev_ids):
                continue
            prev_ids.append(hit_id)
            chosen.append(item)
            if len(chosen) >= limit_val:
                break

        hits: list[HistoryHit] = []
        for score, hit_id, m_chat_id, role, created_at, prev_matched in chosen:
            prev_rows = self.conn.execute(
                """
                SELECT id, role, content, created_at
                FROM msg_meta
                WHERE chat_id = ? AND id < ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (m_chat_id, hit_id, window_val),
            ).fetchall()
            cur_row = self.conn.execute(
                "SELECT id, role, content, created_at FROM msg_meta WHERE id = ?",
                (hit_id,),
            ).fetchone()
            next_rows = self.conn.execute(
                """
                SELECT id, role, content, created_at
                FROM msg_meta
                WHERE chat_id = ? AND id > ? AND (? IS NULL OR id < ?)
                ORDER BY id ASC
                LIMIT ?
                """,
                (m_chat_id, hit_id, before_msg_id, before_msg_id, window_val),
            ).fetchall()
            ctx_rows = [
                *((int(r[0]), str(r[1]), str(r[2]), str(r[3])) for r in reversed(prev_rows)),
                *(
                    (int(cur_row[0]), str(cur_row[1]), str(cur_row[2]), str(cur_row[3]))
                    for _ in (0,)
                    if cur_row
                ),
                *((int(r[0]), str(r[1]), str(r[2]), str(r[3])) for r in next_rows),
            ]
            hits.append(
                HistoryHit(
                    msg_id=hit_id,
                    chat_id=m_chat_id,
                    role=role,
                    created_at=created_at,
                    score=score,
                    context_messages=tuple(ctx_rows),
                    prev_matched=prev_matched,
                )
            )
        return hits

    # 在连接线程锁保护下同步执行只读增量同步（供工作线程与同步调用方使用）
    def sync_sync(self, db_path: Path) -> bool:
        self._conn_lock.acquire()
        try:
            try:
                return self._sync_locked(db_path)
            finally:
                if self._close_pending:
                    self._close_locked()
        finally:
            self._conn_lock.release()
            if self._close_pending and not self._closed:
                self._try_close_now()

    # 异步卸载只读增量同步至工作线程（遵循 ADR 0003 红线 #3）
    async def sync(self, db_path: Path) -> bool:
        async with self._get_lock():
            return await asyncio.to_thread(self.sync_sync, db_path)

    # 在连接线程锁保护下于工作线程同步执行增量索引更新、BM25 检索与上下文窗口拼装
    def search_sync(
        self,
        db_path: Path,
        query: str,
        *,
        chat_id: str | None = None,
        before_msg_id: int | None = None,
        limit: int = DEFAULT_HISTORY_LIMIT,
        context_window: int = DEFAULT_CONTEXT_WINDOW,
        config: HistorySearchConfig | None = None,
    ) -> list[HistoryHit]:
        cfg = config if config is not None else HistorySearchConfig()
        query_terms = list(dict.fromkeys(tokenize_text(query, for_query=True)))
        if not query_terms:
            return []

        clean_chat = chat_id.strip() if isinstance(chat_id, str) and chat_id.strip() else None
        limit_val = max(1, int(limit))
        window_val = max(0, int(context_window))
        fts_expr = " OR ".join(f'"{term}"' for term in query_terms)
        query_set = set(query_terms)
        min_matched = 2 if len(query_set) >= 4 else 1
        candidate_limit = max(limit_val * 12, 60)

        self._conn_lock.acquire()
        try:
            try:
                if not self._sync_locked(db_path):
                    return []
                return self._query_locked(
                    fts_expr=fts_expr,
                    query_set=query_set,
                    min_matched=min_matched,
                    candidate_limit=candidate_limit,
                    clean_chat=clean_chat,
                    before_msg_id=before_msg_id,
                    limit_val=limit_val,
                    window_val=window_val,
                    cfg=cfg,
                )
            finally:
                if self._close_pending:
                    self._close_locked()
        finally:
            self._conn_lock.release()
            if self._close_pending and not self._closed:
                self._try_close_now()

    # 异步卸载增量同步与 FTS5 检索至工作线程（协程锁防线程池耗尽，绝不阻塞主 asyncio 事件循环）
    async def search(
        self,
        db_path: Path,
        query: str,
        *,
        chat_id: str | None = None,
        before_msg_id: int | None = None,
        limit: int = DEFAULT_HISTORY_LIMIT,
        context_window: int = DEFAULT_CONTEXT_WINDOW,
        config: HistorySearchConfig | None = None,
    ) -> list[HistoryHit]:
        async with self._get_lock():
            return await asyncio.to_thread(
                self.search_sync,
                db_path,
                query,
                chat_id=chat_id,
                before_msg_id=before_msg_id,
                limit=limit,
                context_window=context_window,
                config=config,
            )


_HISTORY_INDICES: OrderedDict[Path, _HistoryFTSIndex] = OrderedDict()


# 借出并钉住指定数据库路径对应的有界 LRU 增量索引（事件循环单线程原子操作，淘汰项延迟至租约归零再关闭）
def _checkout_history_index(db_path: Path, forgotten: ForgottenFacts | None = None) -> _HistoryFTSIndex:
    key = db_path.resolve()
    to_close: list[_HistoryFTSIndex] = []
    index = _HISTORY_INDICES.get(key)
    # 遗忘不改写数据库原件，重新建立索引才能同时清掉正文与相邻轮次的旧分词。
    revision = forgotten.revision if forgotten else frozenset()
    if index is not None and (index.forgotten.revision if index.forgotten else frozenset()) != revision:
        _HISTORY_INDICES.pop(key)
        index._retired = True
        if not index._active_users:
            to_close.append(index)
        index = None
    if index is not None:
        _HISTORY_INDICES.move_to_end(key)
    else:
        index = _HistoryFTSIndex()
        index.forgotten = forgotten
        _HISTORY_INDICES[key] = index
    index._active_users += 1
    while len(_HISTORY_INDICES) > MAX_CACHED_DBS:
        _, oldest = _HISTORY_INDICES.popitem(last=False)
        oldest._retired = True
        if oldest._active_users == 0:
            to_close.append(oldest)
    for old_idx in to_close:
        old_idx.close()
    return index


# 释放索引租约并在该索引已被 LRU 淘汰且无其他并发协程使用时非阻塞关闭底层内存连接
def _release_history_index(index: _HistoryFTSIndex) -> None:
    index._active_users = max(0, index._active_users - 1)
    if index._retired and index._active_users == 0:
        index.close()


# 按字符上限裁剪单条消息正文，保留换行结构便于阅读列表
def _clip_message(text: str, max_chars: int) -> str:
    clean = text.strip()
    if len(clean) <= max_chars:
        return clean
    return clean[:max_chars].rstrip() + "…(已截断)"


# 脱敏检索输出头部的外部不透明会话标识（最长前缀优先；对未注册的 <channel>:<id> 形式亦故障关闭掩码）
def _mask_history_chat_id(chat_id: str, opaque_chat_prefixes: Iterable[str] = ()) -> str:
    clean = str(chat_id or "")
    if not clean:
        return clean
    ordered = sorted({str(p) for p in opaque_chat_prefixes if p}, key=len, reverse=True)
    for prefix in ordered:
        if clean.startswith(prefix):
            return f"{prefix}***"
    if ":" in clean:
        head, _ = clean.split(":", 1)
        return f"{head}:***" if head else "***"
    return clean


# 将结构化历史命中列表格式化为紧凑可读的一问一答文本块（外部不透明 chat_id 脱敏，超长受 MAX_OUTPUT_BYTES 限制）
def format_history_hits(
    hits: list[HistoryHit],
    *,
    forgotten: ForgottenFacts | None = None,
    opaque_chat_prefixes: Iterable[str] = (),
) -> str:
    if not hits:
        return "未找到匹配的历史对话记录。"
    prefixes = tuple(str(p) for p in opaque_chat_prefixes if p)
    blocks: list[str] = []
    for idx, hit in enumerate(hits, start=1):
        display_chat = _mask_history_chat_id(hit.chat_id, prefixes)
        lines = [f"[命中 {idx} | chat={display_chat} | score={hit.score:.2f}]"]
        matched_pos = next(
            (pos for pos, item in enumerate(hit.context_messages) if item[0] == hit.msg_id),
            -1,
        )
        for pos, (cid, role, content, created_at) in enumerate(hit.context_messages):
            if forgotten is not None:
                content = forgotten.mask(content)
            is_matched = cid == hit.msg_id
            # 当命中用户提问时保留紧随其后的助手答复完整长度；当命中依赖 prev_tokens 跨轮证据时亦保留前一条消息完整长度
            is_paired_reply = (
                matched_pos != -1
                and pos == matched_pos + 1
                and hit.context_messages[matched_pos][1] == "user"
                and role == "assistant"
            )
            is_prev_evidence = matched_pos != -1 and pos == matched_pos - 1 and hit.prev_matched
            cap = (
                MAX_MATCHED_MSG_CHARS
                if (is_matched or is_paired_reply or is_prev_evidence)
                else MAX_NEIGHBOR_MSG_CHARS
            )
            marker = ">>> " if is_matched else "    "
            day_part = created_at[:10] if created_at else ""
            lines.append(f"{marker}[{role} #{cid} | {day_part}] {_clip_message(content, cap)}")
        blocks.append("\n".join(lines))
    return truncate_utf8("\n\n".join(blocks), MAX_OUTPUT_BYTES)


# 对指定 chat_history.sqlite3 异步执行工作线程只读增量 FTS5 历史检索并返回脱敏格式化结果
async def execute_search_chat_history(
    db_path: Path,
    query: str,
    *,
    chat_id: str | None = None,
    before_msg_id: int | None = None,
    limit: int = DEFAULT_HISTORY_LIMIT,
    context_window: int = DEFAULT_CONTEXT_WINDOW,
    config: HistorySearchConfig | None = None,
    data_root: Path | None = None,
    opaque_chat_prefixes: Iterable[str] = (),
) -> str:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("搜索关键词不能为空。")
    policy = ForgottenFacts(data_root) if data_root is not None else None
    index = _checkout_history_index(db_path, policy)
    try:
        hits = await index.search(
            db_path,
            query,
            chat_id=chat_id,
            before_msg_id=before_msg_id,
            limit=limit,
            context_window=context_window,
            config=config,
        )
    finally:
        _release_history_index(index)
    # 先过滤整条消息及邻居，再裁剪，不能只过滤被截断的片段。
    forgotten = ForgottenFacts(data_root) if data_root is not None else None
    return format_history_hits(hits, forgotten=forgotten, opaque_chat_prefixes=opaque_chat_prefixes)


# 插件工具入口：异步只读检索当前轮之前的历史对话原文（默认隔离当前会话，支持显式 scope='all' 与外部不透明 chat_id 脱敏）
@tool(
    name="search_chat_history",
    description=(
        "按关键词只读检索当前轮之前的历史对话原文（含同会话相邻一问一答）。"
        "默认仅检索当前会话（scope='current'），需要跨会话回溯时显式传入 scope='all'。"
        "当先查 data/memory/ 后仍缺少过往具体细节（如助手曾给出的推荐选项、研究数据、原话）时调用；"
        "当前有效状态、更新后决策与偏好仍以 data/memory/ 为准。"
    ),
    parameters={
        "query": "搜索关键词（请使用原对话语言的核心词，如英文对话用英文词、中文对话用中文词）",
        "scope": "检索范围：current（默认，仅当前会话）或 all（跨全部会话）",
    },
    param_enums={"scope": VALID_HISTORY_SCOPES},
    label="检索历史对话",
    risk="read",
    parallel=True,
)
async def search_chat_history(
    query: str,
    scope: str = "current",
    *,
    data_root: Path | None = None,
    history_db_path: Path | None = None,
    chat_id: str | None = None,
    before_msg_id: int | None = None,
    retrieval_config: Mapping[str, object] | None = None,
    opaque_chat_prefixes: Iterable[str] | None = None,
) -> str:
    clean_scope = scope.strip().lower() if isinstance(scope, str) else ""
    if clean_scope not in VALID_HISTORY_SCOPES:
        raise ValueError(f"非法 scope={scope!r}，仅允许 'current' 或 'all'。")
    db_path = (
        Path(history_db_path)
        if history_db_path is not None
        else ((data_root / "state" / "chat_history.sqlite3") if data_root is not None else None)
    )
    if db_path is None:
        return "未找到匹配的历史对话记录。"
    cfg = (
        HistorySearchConfig.from_dict(retrieval_config)
        if isinstance(retrieval_config, Mapping)
        else HistorySearchConfig()
    )
    target_chat = (
        chat_id.strip()
        if clean_scope == "current" and isinstance(chat_id, str) and chat_id.strip()
        else None
    )
    prefixes = tuple(opaque_chat_prefixes) if opaque_chat_prefixes is not None else ()
    return await execute_search_chat_history(
        db_path,
        query,
        chat_id=target_chat,
        before_msg_id=before_msg_id,
        config=cfg,
        data_root=data_root,
        opaque_chat_prefixes=prefixes,
    )
