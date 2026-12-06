"""极简 SQLite 状态存储：维护对话历史 messages、读路径压缩状态 session_compactions 与写路径沉淀游标 session_consolidations。"""
from __future__ import annotations

import re
import sqlite3
import threading
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path


# 打开 SQLite 连接并开启 WAL 日志模式与行字典映射，支持安全并发读写
def connect_sqlite(path: Path | str, timeout: float = 5.0) -> sqlite3.Connection:
    path_obj = Path(path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path_obj, timeout=timeout, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute(f"PRAGMA busy_timeout={int(timeout * 1000)}").close()
    conn.execute("PRAGMA journal_mode=WAL").close()
    return conn


VALID_MESSAGE_SOURCES = frozenset({"chat", "proactive"})
_DATE_ENVELOPE_PREFIX_RE = re.compile(r"^\[当前日期：[^\]]+\]\s*")
_ATTACHMENT_FILENAME_RE = re.compile(r"（文件名：([^，）]+)")
_ATTACHMENT_HEADER = "【用户本轮附带以下工作区文件】"


# 从首条用户消息（回退首条任意消息）提炼简洁会话标题：剥离日期信封与附件提示头并按上限截断
def _format_session_title(
    first_user_content: str | None,
    first_any_content: str | None,
    chat_id: str,
    *,
    max_chars: int = 40,
) -> str:
    for candidate in (first_user_content, first_any_content):
        if not candidate:
            continue
        text = _DATE_ENVELOPE_PREFIX_RE.sub("", candidate.strip())
        if text.startswith(_ATTACHMENT_HEADER):
            parts = text.split("\n\n", 1)
            body = parts[1].strip() if len(parts) == 2 else ""
            if body:
                text = body
            else:
                fname_match = _ATTACHMENT_FILENAME_RE.search(text)
                text = f"附件：{fname_match.group(1).strip()}" if fname_match else "附件对话"
        compact = " ".join(text.split())
        if compact:
            if len(compact) <= max_chars:
                return compact
            return compact[: max(1, max_chars - 1)].rstrip() + "…"
    return "默认对话" if chat_id == "web" else chat_id


# 校验消息来源标识合法性（仅允许 chat 或 proactive）
def _validate_message_source(source: str) -> str:
    if not isinstance(source, str) or source not in VALID_MESSAGE_SOURCES:
        raise ValueError(f"非法的消息来源 source：{source!r}，仅允许 {sorted(VALID_MESSAGE_SOURCES)}。")
    return source


# 幂等初始化 messages、session_compactions 与 session_consolidations 表结构及兼容迁移
def init_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            chat_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL,
            source TEXT NOT NULL DEFAULT 'chat'
        )
        """
    )
    msg_cols = {
        str(row["name"] if isinstance(row, sqlite3.Row) else row[1])
        for row in conn.execute("PRAGMA table_info(messages)").fetchall()
    }
    if "source" not in msg_cols:
        conn.execute(
            "ALTER TABLE messages ADD COLUMN source TEXT NOT NULL DEFAULT 'chat'"
        )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_messages_chat_id ON messages (chat_id, id)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_messages_source ON messages (source, chat_id, id)"
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS session_compactions (
            chat_id TEXT PRIMARY KEY,
            summary TEXT NOT NULL,
            compacted_until_id INTEGER NOT NULL DEFAULT 0,
            updated_at TEXT NOT NULL,
            retry_failures INTEGER NOT NULL DEFAULT 0,
            degraded INTEGER NOT NULL DEFAULT 0
        )
        """
    )
    existing_cols = {
        str(row["name"] if isinstance(row, sqlite3.Row) else row[1])
        for row in conn.execute("PRAGMA table_info(session_compactions)").fetchall()
    }
    if "retry_failures" not in existing_cols:
        conn.execute(
            "ALTER TABLE session_compactions ADD COLUMN retry_failures INTEGER NOT NULL DEFAULT 0"
        )
    if "degraded" not in existing_cols:
        conn.execute(
            "ALTER TABLE session_compactions ADD COLUMN degraded INTEGER NOT NULL DEFAULT 0"
        )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS session_consolidations (
            chat_id TEXT PRIMARY KEY,
            consolidated_until_id INTEGER NOT NULL DEFAULT 0,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.commit()


# 线程安全的对话历史与压缩游标存储类
class StateStore:
    # 初始化数据库连接、可重入锁并确保表结构存在
    def __init__(
        self,
        db_path: Path | str,
        *,
        on_change: Callable[[str, dict[str, object]], None] | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self._on_change = on_change
        self._lock = threading.RLock()
        self.conn = connect_sqlite(self.db_path)
        init_schema(self.conn)

    # 在事务提交且释放内部锁后 fail-open 触发变更回调，绝不阻断或拖垮数据库写入
    def _notify_change(self, kind: str, payload: dict[str, object]) -> None:
        cb = self._on_change
        if cb is None:
            return
        try:
            cb(kind, payload)
        except Exception:  # noqa: BLE001
            pass

    # 关闭底层 SQLite 连接
    def close(self) -> None:
        with self._lock:
            self.conn.close()

    # 将数据库查询行转换为标准消息字典
    @staticmethod
    def _row_to_message(row: sqlite3.Row) -> dict[str, object]:
        return {
            "id": int(row["id"]),
            "chat_id": str(row["chat_id"]),
            "role": str(row["role"]),
            "content": str(row["content"]),
            "created_at": str(row["created_at"]),
            "source": str(row["source"]),
        }

    # 在已持有锁的事务内插入单条消息并返回自增编号
    def _insert_message(
        self,
        chat_id: str,
        role: str,
        content: str,
        created_at: str,
        *,
        source: str = "chat",
    ) -> int:
        valid_source = _validate_message_source(source)
        cursor = self.conn.execute(
            "INSERT INTO messages (chat_id, role, content, created_at, source) VALUES (?, ?, ?, ?, ?)",
            (chat_id, role, content, created_at, valid_source),
        )
        assert cursor.lastrowid is not None
        return int(cursor.lastrowid)

    # 追加一条对话消息（user 或 assistant），可选指定逻辑时间戳与消息来源 source，返回自增消息编号
    def append_message(
        self,
        chat_id: str,
        role: str,
        content: str,
        *,
        created_at: str | None = None,
        source: str = "chat",
    ) -> int:
        valid_source = _validate_message_source(source)
        stamp = created_at or datetime.now(UTC).isoformat()
        with self._lock:
            msg_id = self._insert_message(chat_id, role, content, stamp, source=valid_source)
            self.conn.commit()
        kind = "proactive_message" if valid_source == "proactive" else "chat_updated"
        self._notify_change(
            kind,
            {"chat_id": chat_id, "source": valid_source, "message_id": msg_id},
        )
        return msg_id

    # 在真实通道送达后向目标会话投影一条主动助手消息（source='proactive'），返回自增编号
    def append_proactive_message(
        self,
        chat_id: str,
        content: str,
        *,
        created_at: str | None = None,
    ) -> int:
        clean = content.strip()
        if not clean:
            raise ValueError("主动消息内容不能为空。")
        return self.append_message(
            chat_id,
            "assistant",
            clean,
            created_at=created_at,
            source="proactive",
        )

    # 在同一事务内原子成对写入本轮 user 与 assistant 消息，可选传入本轮逻辑时间戳，返回 (user_msg_id, assistant_msg_id)
    def append_turn(
        self,
        chat_id: str,
        user_content: str,
        assistant_content: str,
        *,
        created_at: str | None = None,
    ) -> tuple[int, int]:
        stamp = created_at or datetime.now(UTC).isoformat()
        with self._lock:
            try:
                user_id = self._insert_message(chat_id, "user", user_content, stamp)
                assistant_id = self._insert_message(chat_id, "assistant", assistant_content, stamp)
                self.conn.commit()
            except BaseException:
                self.conn.rollback()
                raise
        self._notify_change(
            "chat_updated",
            {
                "chat_id": chat_id,
                "source": "chat",
                "user_message_id": user_id,
                "message_id": assistant_id,
            },
        )
        return user_id, assistant_id

    # 返回当前 messages 表的最大自增编号（空表返回 0），供流前锁定历史检索快照边界
    def max_message_id(self) -> int:
        with self._lock:
            row = self.conn.execute(
                "SELECT COALESCE(MAX(id), 0) AS max_id FROM messages"
            ).fetchone()
        return int(row["max_id"]) if row is not None else 0

    # 读取指定会话的上下文压缩状态（前情摘要、已压缩截止编号与降级失败计数）
    def get_compaction(self, chat_id: str) -> dict[str, object]:
        with self._lock:
            row = self.conn.execute(
                """
                SELECT summary, compacted_until_id, updated_at, retry_failures, degraded
                FROM session_compactions
                WHERE chat_id = ?
                """,
                (chat_id,),
            ).fetchone()
        if row is None:
            return {
                "summary": "",
                "compacted_until_id": 0,
                "updated_at": "",
                "retry_failures": 0,
                "degraded": False,
            }
        return {
            "summary": str(row["summary"]),
            "compacted_until_id": int(row["compacted_until_id"]),
            "updated_at": str(row["updated_at"]),
            "retry_failures": int(row["retry_failures"]),
            "degraded": bool(row["degraded"]),
        }

    # 原子保存会话前情摘要并单调推进已压缩游标，同时清除失败计数与降级标志
    def save_compaction(self, chat_id: str, summary: str, compacted_until_id: int) -> None:
        updated_at = datetime.now(UTC).isoformat()
        with self._lock:
            current = self.get_compaction(chat_id)
            if compacted_until_id < int(current["compacted_until_id"]):
                return
            self.conn.execute(
                """
                INSERT INTO session_compactions (
                    chat_id, summary, compacted_until_id, updated_at, retry_failures, degraded
                )
                VALUES (?, ?, ?, ?, 0, 0)
                ON CONFLICT(chat_id) DO UPDATE SET
                    summary = excluded.summary,
                    compacted_until_id = excluded.compacted_until_id,
                    updated_at = excluded.updated_at,
                    retry_failures = 0,
                    degraded = 0
                """,
                (chat_id, summary.strip(), int(compacted_until_id), updated_at),
            )
            self.conn.commit()

    # 记录一次压缩失败并累加 retry_failures，达到 retry_budget 时置为 degraded（绝不推进游标或覆盖旧摘要）
    def record_compaction_failure(self, chat_id: str, *, retry_budget: int = 2) -> dict[str, object]:
        updated_at = datetime.now(UTC).isoformat()
        budget = max(1, int(retry_budget))
        with self._lock:
            current = self.get_compaction(chat_id)
            new_failures = int(current["retry_failures"]) + 1
            degraded = 1 if (bool(current["degraded"]) or new_failures >= budget) else 0
            self.conn.execute(
                """
                INSERT INTO session_compactions (
                    chat_id, summary, compacted_until_id, updated_at, retry_failures, degraded
                )
                VALUES (?, '', 0, ?, ?, ?)
                ON CONFLICT(chat_id) DO UPDATE SET
                    updated_at = excluded.updated_at,
                    retry_failures = excluded.retry_failures,
                    degraded = excluded.degraded
                """,
                (chat_id, updated_at, new_failures, degraded),
            )
            self.conn.commit()
            return self.get_compaction(chat_id)

    # 重置指定会话的压缩降级状态与失败计数（仅在行存在时更新）
    def reset_compaction_degraded(self, chat_id: str) -> None:
        updated_at = datetime.now(UTC).isoformat()
        with self._lock:
            self.conn.execute(
                """
                UPDATE session_compactions
                SET retry_failures = 0, degraded = 0, updated_at = ?
                WHERE chat_id = ?
                """,
                (updated_at, chat_id),
            )
            self.conn.commit()

    # 读取指定会话的后台记忆沉淀写路径游标（与压缩游标完全独立）
    def get_consolidation_cursor(self, chat_id: str) -> dict[str, object]:
        with self._lock:
            row = self.conn.execute(
                """
                SELECT consolidated_until_id, updated_at
                FROM session_consolidations
                WHERE chat_id = ?
                """,
                (chat_id,),
            ).fetchone()
        if row is None:
            return {"consolidated_until_id": 0, "updated_at": ""}
        return {
            "consolidated_until_id": int(row["consolidated_until_id"]),
            "updated_at": str(row["updated_at"]),
        }

    # 单调推进指定会话的记忆沉淀游标（不回退，也不触碰 session_compactions 表）
    def advance_consolidation_cursor(self, chat_id: str, consolidated_until_id: int) -> None:
        target_id = int(consolidated_until_id)
        updated_at = datetime.now(UTC).isoformat()
        with self._lock:
            current = self.get_consolidation_cursor(chat_id)
            if target_id <= int(current["consolidated_until_id"]):
                return
            self.conn.execute(
                """
                INSERT INTO session_consolidations (chat_id, consolidated_until_id, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(chat_id) DO UPDATE SET
                    consolidated_until_id = excluded.consolidated_until_id,
                    updated_at = excluded.updated_at
                """,
                (chat_id, target_id, updated_at),
            )
            self.conn.commit()

    # 在已持有锁的临界区内按游标下界正序查询会话消息，可选截取尾部 limit 条
    def _messages_after(
        self,
        chat_id: str,
        after_id: int,
        *,
        limit: int | None = None,
    ) -> list[dict[str, object]]:
        if limit is None:
            rows = self.conn.execute(
                """
                SELECT id, chat_id, role, content, created_at, source
                FROM messages
                WHERE chat_id = ? AND id > ?
                ORDER BY id ASC
                """,
                (chat_id, after_id),
            ).fetchall()
            return [self._row_to_message(row) for row in rows]
        if limit <= 0:
            return []
        rows = self.conn.execute(
            """
            SELECT id, chat_id, role, content, created_at, source
            FROM messages
            WHERE chat_id = ? AND id > ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (chat_id, after_id, limit),
        ).fetchall()
        return [self._row_to_message(row) for row in reversed(rows)]

    # 按时间正序现查指定会话最近的普通被动对话（source='chat'，排除主动推送消息）
    def recent_passive_messages(
        self,
        chat_id: str,
        *,
        limit: int = 20,
    ) -> list[dict[str, object]]:
        if limit <= 0:
            return []
        with self._lock:
            rows = self.conn.execute(
                """
                SELECT id, chat_id, role, content, created_at, source
                FROM messages
                WHERE chat_id = ? AND source = 'chat'
                ORDER BY id DESC
                LIMIT ?
                """,
                (chat_id, int(limit)),
            ).fetchall()
        return [self._row_to_message(row) for row in reversed(rows)]

    # 按时间正序现查近期已送达的主动助手消息，并附带之后同一会话用户是否接话（user_replied）
    def recent_proactive_messages(
        self,
        chat_id: str | None = None,
        *,
        limit: int = 30,
        since_iso: str | None = None,
    ) -> list[dict[str, object]]:
        if limit <= 0:
            return []
        clauses = ["m.role = 'assistant'", "m.source = 'proactive'"]
        params: list[object] = []
        if chat_id is not None:
            clauses.append("m.chat_id = ?")
            params.append(chat_id)
        if since_iso is not None:
            clean_since = str(since_iso).strip()
            try:
                parsed_since = datetime.fromisoformat(clean_since.replace("Z", "+00:00"))
            except ValueError as exc:
                raise ValueError(f"非法的 ISO 时间戳 since_iso：{since_iso!r}") from exc
            since_utc = (
                parsed_since.replace(tzinfo=UTC)
                if parsed_since.tzinfo is None
                else parsed_since.astimezone(UTC)
            ).isoformat()
            clauses.append("julianday(m.created_at) >= julianday(?)")
            params.append(since_utc)
        params.append(int(limit))
        where_sql = " AND ".join(clauses)
        with self._lock:
            rows = self.conn.execute(
                f"""
                SELECT
                    m.id,
                    m.chat_id,
                    m.role,
                    m.content,
                    m.created_at,
                    m.source,
                    EXISTS (
                        SELECT 1
                        FROM messages u
                        WHERE u.chat_id = m.chat_id
                          AND u.role = 'user'
                          AND u.id > m.id
                    ) AS user_replied
                FROM messages m
                WHERE {where_sql}
                ORDER BY m.id DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
        result: list[dict[str, object]] = []
        for row in reversed(rows):
            item = self._row_to_message(row)
            item["user_replied"] = bool(row["user_replied"])
            result.append(item)
        return result

    # 在单个互斥锁临界区内原子读取会话压缩状态与活跃消息列表，避免后台推进游标导致空洞
    def get_context_snapshot(
        self,
        chat_id: str,
        *,
        limit: int | None = None,
    ) -> tuple[dict[str, object], list[dict[str, object]]]:
        with self._lock:
            compaction = self.get_compaction(chat_id)
            compacted_until = int(compaction["compacted_until_id"])
            return compaction, self._messages_after(chat_id, compacted_until, limit=limit)

    # 按时间正序返回指定会话尚未被压缩的活跃消息（id > compacted_until_id）
    def active_messages(
        self, chat_id: str, *, limit: int | None = None
    ) -> list[dict[str, object]]:
        _, messages = self.get_context_snapshot(chat_id, limit=limit)
        return messages

    # 按时间正序返回指定会话尚未被记忆沉淀的原始消息（id > consolidated_until_id，对压缩游标完全盲视）
    def unconsolidated_messages(
        self, chat_id: str, *, limit: int | None = None
    ) -> list[dict[str, object]]:
        with self._lock:
            cursor = self.get_consolidation_cursor(chat_id)
            return self._messages_after(
                chat_id, int(cursor["consolidated_until_id"]), limit=limit
            )

    # 统计全部会话的压缩降级数量与占比（用于监控降级会话率）
    def degraded_session_stats(self) -> dict[str, object]:
        with self._lock:
            total_row = self.conn.execute(
                """
                SELECT COUNT(*) AS total FROM (
                    SELECT chat_id FROM messages
                    UNION
                    SELECT chat_id FROM session_compactions
                )
                """
            ).fetchone()
            degraded_row = self.conn.execute(
                "SELECT COUNT(*) AS total FROM session_compactions WHERE degraded = 1"
            ).fetchone()
        total_sessions = int(total_row["total"]) if total_row is not None else 0
        degraded_sessions = int(degraded_row["total"]) if degraded_row is not None else 0
        ratio = round(degraded_sessions / total_sessions, 4) if total_sessions > 0 else 0.0
        return {
            "total_sessions": total_sessions,
            "degraded_sessions": degraded_sessions,
            "degraded_sessions_ratio": ratio,
        }

    # 返回指定会话的读写双游标诊断信息（含重叠消息数、重叠率与降级状态）
    def cursor_diagnostics(self, chat_id: str) -> dict[str, object]:
        with self._lock:
            comp = self.get_compaction(chat_id)
            cons = self.get_consolidation_cursor(chat_id)
            comp_id = int(comp["compacted_until_id"])
            cons_id = int(cons["consolidated_until_id"])
            low_id = min(comp_id, cons_id)
            high_id = max(comp_id, cons_id)
            row = self.conn.execute(
                """
                SELECT
                    COALESCE(MAX(id), 0) AS max_id,
                    SUM(CASE WHEN id <= ? THEN 1 ELSE 0 END) AS overlap_cnt,
                    SUM(CASE WHEN id <= ? THEN 1 ELSE 0 END) AS union_cnt
                FROM messages
                WHERE chat_id = ?
                """,
                (low_id, high_id, chat_id),
            ).fetchone()
        max_id = int(row["max_id"]) if row is not None else 0
        overlap_cnt = int(row["overlap_cnt"] or 0) if row is not None else 0
        union_cnt = int(row["union_cnt"] or 0) if row is not None else 0
        overlap_ratio = round(overlap_cnt / union_cnt, 4) if union_cnt > 0 else 0.0
        return {
            "chat_id": chat_id,
            "compacted_until_id": comp_id,
            "consolidated_until_id": cons_id,
            "max_message_id": max_id,
            "overlap_messages": overlap_cnt,
            "overlap_ratio": overlap_ratio,
            "degraded": bool(comp["degraded"]),
        }

    # 按最新活跃时间倒序返回只读会话摘要列表（支持按前缀排除通道会话并限制返回条数）
    def list_sessions(
        self,
        *,
        limit: int = 50,
        exclude_prefixes: Sequence[str] = (),
    ) -> list[dict[str, object]]:
        if limit <= 0:
            return []
        clauses: list[str] = []
        params: list[object] = []
        for prefix in exclude_prefixes:
            if prefix:
                clauses.append("SUBSTR(m.chat_id, 1, ?) != ?")
                params.extend((len(prefix), prefix))
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(int(limit))
        with self._lock:
            rows = self.conn.execute(
                f"""
                SELECT
                    m.chat_id,
                    COUNT(*) AS message_count,
                    (
                        SELECT lm.created_at
                        FROM messages lm
                        WHERE lm.chat_id = m.chat_id
                        ORDER BY COALESCE(julianday(lm.created_at), 0) DESC, lm.id DESC
                        LIMIT 1
                    ) AS updated_at,
                    (
                        SELECT u.content
                        FROM messages u
                        WHERE u.chat_id = m.chat_id AND u.role = 'user'
                        ORDER BY u.id ASC
                        LIMIT 1
                    ) AS first_user_content,
                    (
                        SELECT f.content
                        FROM messages f
                        WHERE f.chat_id = m.chat_id
                        ORDER BY f.id ASC
                        LIMIT 1
                    ) AS first_any_content
                FROM messages m
                {where_sql}
                GROUP BY m.chat_id
                ORDER BY COALESCE(MAX(julianday(m.created_at)), 0) DESC, MAX(m.id) DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
        sessions: list[dict[str, object]] = []
        for row in rows:
            cid = str(row["chat_id"])
            first_user = str(row["first_user_content"]) if row["first_user_content"] is not None else None
            first_any = str(row["first_any_content"]) if row["first_any_content"] is not None else None
            sessions.append(
                {
                    "chat_id": cid,
                    "title": _format_session_title(first_user, first_any, cid),
                    "updated_at": str(row["updated_at"] or ""),
                    "message_count": int(row["message_count"]),
                }
            )
        return sessions

    # 统计全部或单个会话已保存的消息总数
    def count_messages(self, chat_id: str | None = None) -> int:
        with self._lock:
            if chat_id is None:
                row = self.conn.execute("SELECT COUNT(*) AS total FROM messages").fetchone()
            else:
                row = self.conn.execute(
                    "SELECT COUNT(*) AS total FROM messages WHERE chat_id = ?",
                    (chat_id,),
                ).fetchone()
        return int(row["total"]) if row is not None else 0
