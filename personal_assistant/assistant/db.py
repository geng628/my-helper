"""全异步 aiosqlite 状态存储：单连接 WAL + asyncio.Lock 串行化、BEGIN IMMEDIATE 与取消安全回滚，零线程锁。"""
from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import math
import re
import sqlite3
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

import aiosqlite

_PLAN_ATTEMPTS = 3
VALID_MESSAGE_SOURCES = frozenset({"chat", "proactive"})
_MAX_PERSISTED_OUTBOUND_FILES = 16
_SQLITE_MAX_INT64 = (1 << 63) - 1
_URI_OR_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")
# 与 Python str.strip() 全部 29 个 Unicode 空白码位严格等价（纯 ASCII 转义，确保 SQLite TRIM 与 owns() 零语义漂移）
_PYTHON_WHITESPACE_CHARS = (
    "\t\n\x0b\x0c\r\x1c\x1d\x1e\x1f \x85\xa0\u1680"
    "\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
    "\u2028\u2029\u202f\u205f\u3000"
)
_TURN_TRACE_COLUMNS = (
    "message_id, chat_id, created_at, model, "
    "llm_calls, prompt_tokens, cached_tokens, completion_tokens, "
    "prefix_reuse_rate, total_ms, ttft_ms, llm_ms, tool_ms, "
    "tool_calls_count, tool_errors_count, tool_calls_json, outbound_files_json"
)
_DATE_ENVELOPE_PREFIX_RE = re.compile(r"^\[当前日期：[^\]]+\]\s*")
_ATTACHMENT_FILENAME_RE = re.compile(r"（文件名：([^，）]+)")
_ATTACHMENT_HEADER = "【用户本轮附带以下工作区文件】"

StateChangeCallback = Callable[[str, str, str], Awaitable[None] | None]


# 严格校验正数超时秒数（拒绝 bool、非有限浮点与非正值）
def _require_positive_timeout(timeout: float) -> float:
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise ValueError(f"timeout 必须是正数，收到：{timeout!r}")
    val = float(timeout)
    if not math.isfinite(val) or val <= 0:
        raise ValueError(f"timeout 必须是有限正数，收到：{timeout!r}")
    return val


# 在取消或异常路径下屏蔽二次取消，强制向 aiosqlite 工作队列排入并完成 ROLLBACK，杜绝悬挂事务泄漏
async def _shielded_rollback(conn: aiosqlite.Connection) -> None:
    # 无条件入队 ROLLBACK 而非先同步读取 in_transaction：即使 BEGIN IMMEDIATE 仍在后台线程执行，FIFO 队列仍能保证先完成再回滚
    async def _do_rollback() -> None:
        with contextlib.suppress(Exception):
            async with conn.execute("ROLLBACK"):
                pass

    rollback_task = asyncio.ensure_future(_do_rollback())
    # 遭遇嵌套二次 CancelledError 时继续等待同一回滚任务落定，避免提前释放写锁导致后续写者撞上未回滚事务
    while not rollback_task.done():
        try:
            await asyncio.shield(rollback_task)
        except asyncio.CancelledError:
            continue
        except BaseException:
            break


# 打开单连接 aiosqlite（显式事务 isolation_level=None + WAL + busy_timeout），初始化异常时立即关连接防泄漏
async def connect_aiosqlite(path: Path | str, timeout: float = 5.0) -> aiosqlite.Connection:
    valid_timeout = _require_positive_timeout(timeout)
    path_obj = Path(path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)
    conn = await aiosqlite.connect(
        path_obj,
        timeout=valid_timeout,
        isolation_level=None,
    )
    try:
        conn.row_factory = aiosqlite.Row
        busy_ms = max(1, int(valid_timeout * 1000))
        async with conn.execute(f"PRAGMA busy_timeout={busy_ms}"):
            pass
        async with conn.execute("PRAGMA journal_mode=WAL"):
            pass
    except BaseException:
        with contextlib.suppress(Exception):
            await asyncio.shield(conn.close())
        raise
    return conn


# 从压缩/新对话后的首条用户消息（回退最早用户消息与任意消息）提炼简洁会话标题：剥离日期信封与附件提示头并按上限截断
def _format_session_title(
    first_user_content: str | None,
    first_any_content: str | None,
    chat_id: str,
    *,
    post_compaction_user_content: str | None = None,
    max_chars: int = 40,
) -> str:
    for candidate in (post_compaction_user_content, first_user_content, first_any_content):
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


# 校验并解析 ISO-8601 时间下界，统一转换为 UTC ISO 文本供 SQLite julianday 跨时区比较
def _normalize_since_iso(since_iso: str) -> str:
    clean_since = str(since_iso).strip()
    try:
        parsed_since = datetime.fromisoformat(clean_since.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"非法的 ISO 时间戳 since_iso：{since_iso!r}") from exc
    return (
        parsed_since.replace(tzinfo=UTC)
        if parsed_since.tzinfo is None
        else parsed_since.astimezone(UTC)
    ).isoformat()


# 校验非负整数统计字段（拒绝布尔值、非整数与负数）
def _require_non_neg_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} 必须是非负整数，收到：{value!r}")
    return int(value)


# 校验非负有限浮点指标（拒绝布尔值、非有限数与负数，保持 db 模块零内部依赖）
def _require_non_neg_float(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} 必须是非负有限数值，收到：{value!r}")
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{field_name} 必须是非负有限数值，收到：{value!r}")
    return val


# 校验可选 [0, 1] 区间比率指标（None 原样返回，拒绝布尔值、非有限数与越界值）
def _optional_unit_rate(value: object, field_name: str) -> float | None:
    if value is None:
        return None
    val = _require_non_neg_float(value, field_name)
    if val > 1.0:
        raise ValueError(f"{field_name} 必须是 [0, 1] 有限数值或 None，收到：{value!r}")
    return round(val, 4)


# 安全计算缓存命中率等比率指标（分母不大于 0 时返回 None）
def _calc_rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator > 0 else None


# 严格校验持久化出站文件的相对路径（拒绝绝对路径、反斜杠、盘符、控制符与 ./.. 越界段）
def _validate_safe_rel_path(raw: object) -> str:
    if not isinstance(raw, str):
        raise ValueError("outbound file rel_path 必须是非空相对路径字符串。")
    path = raw.strip()
    if not path or len(path) > 512:
        raise ValueError(f"非法的出站文件相对路径：{raw!r}")
    if "\\" in path or any(ord(ch) < 32 or ord(ch) == 127 for ch in path):
        raise ValueError(f"出站文件相对路径包含非法字符：{raw!r}")
    if path.startswith("/") or path.endswith("/") or _URI_OR_DRIVE_PREFIX_RE.match(path):
        raise ValueError(f"出站文件相对路径不能为绝对路径或协议头：{raw!r}")
    parts = path.split("/")
    if any(seg in {"", ".", ".."} for seg in parts):
        raise ValueError(f"出站文件相对路径包含越界或空路径段：{raw!r}")
    return path


# 规整并校验单条出站文件元数据字典（写入 strict=True 严检抛错；读取 strict=False 容错跳过脏项）
def _normalize_outbound_file_entry(item: object, *, strict: bool) -> dict[str, object] | None:
    if not isinstance(item, Mapping):
        if strict:
            raise ValueError("files 中的每项都必须是映射对象。")
        return None
    try:
        rel_path = _validate_safe_rel_path(item.get("rel_path"))
        raw_size = item.get("size_bytes", 0)
        size_bytes = _require_non_neg_int(raw_size, "size_bytes")
    except ValueError:
        if strict:
            raise
        return None
    raw_name = str(item.get("filename") or "").strip()
    filename = (raw_name or rel_path.rsplit("/", 1)[-1])[:256]
    raw_kind = str(item.get("kind") or "").strip()
    kind = "image" if raw_kind == "image" else "file"
    raw_mime = str(item.get("media_type") or item.get("mime_type") or "").strip()
    media_type = raw_mime[:128] or "application/octet-stream"
    caption = str(item.get("caption") or "").strip()[:512]
    return {
        "rel_path": rel_path,
        "filename": filename,
        "kind": kind,
        "media_type": media_type,
        "size_bytes": size_bytes,
        "caption": caption,
    }


# 规整并校验待入库的回合轨迹字典，返回可直接写入 SQLite 的标准字段集合
def _normalize_turn_trace(trace: Mapping[str, object]) -> dict[str, object]:
    if not isinstance(trace, Mapping):
        raise ValueError("trace 必须是映射对象。")
    raw_tools = trace.get("tool_calls", ())
    if isinstance(raw_tools, (str, bytes)) or not isinstance(raw_tools, Sequence):
        raise ValueError("tool_calls 必须是字典列表或元组。")
    steps: list[dict[str, object]] = []
    for item in raw_tools:
        if not isinstance(item, Mapping):
            raise ValueError("tool_calls 中的每项都必须是映射对象。")
        steps.append(dict(item))
    raw_files = trace.get("files", ())
    if isinstance(raw_files, (str, bytes)) or not isinstance(raw_files, Sequence):
        raise ValueError("files 必须是字典列表或元组。")
    files: list[dict[str, object]] = []
    for item in raw_files[:_MAX_PERSISTED_OUTBOUND_FILES]:
        normalized_file = _normalize_outbound_file_entry(item, strict=True)
        if normalized_file is not None:
            files.append(normalized_file)
    model = str(trace.get("model") or "").strip()[:128]
    llm_calls = _require_non_neg_int(trace.get("llm_calls", 0), "llm_calls")
    prompt_tokens = _require_non_neg_int(trace.get("prompt_tokens", 0), "prompt_tokens")
    cached_tokens = _require_non_neg_int(trace.get("cached_tokens", 0), "cached_tokens")
    completion_tokens = _require_non_neg_int(trace.get("completion_tokens", 0), "completion_tokens")
    prefix_reuse_rate = _optional_unit_rate(trace.get("prefix_reuse_rate"), "prefix_reuse_rate")
    total_ms = round(_require_non_neg_float(trace.get("total_ms", 0.0), "total_ms"), 3)
    raw_ttft = trace.get("ttft_ms")
    ttft_ms = None if raw_ttft is None else round(_require_non_neg_float(raw_ttft, "ttft_ms"), 3)
    llm_ms = round(_require_non_neg_float(trace.get("llm_ms", 0.0), "llm_ms"), 3)
    tool_ms = round(_require_non_neg_float(trace.get("tool_ms", 0.0), "tool_ms"), 3)
    tool_calls_count = (
        _require_non_neg_int(trace["tool_calls_count"], "tool_calls_count")
        if "tool_calls_count" in trace
        else len(steps)
    )
    tool_errors_count = (
        _require_non_neg_int(trace["tool_errors_count"], "tool_errors_count")
        if "tool_errors_count" in trace
        else sum(1 for step in steps if bool(step.get("is_error")))
    )
    tool_calls_json = json.dumps(steps, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    outbound_files_json = json.dumps(
        files, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    return {
        "model": model,
        "llm_calls": llm_calls,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "prefix_reuse_rate": prefix_reuse_rate,
        "total_ms": total_ms,
        "ttft_ms": ttft_ms,
        "llm_ms": llm_ms,
        "tool_ms": tool_ms,
        "tool_calls_count": tool_calls_count,
        "tool_errors_count": tool_errors_count,
        "tool_calls_json": tool_calls_json,
        "outbound_files_json": outbound_files_json,
    }


# 将 turn_traces 表查询行转换为标准只读字典（损坏 JSON 与非法出站文件条目均 fail-open 回退安全空列表）
def _row_to_turn_trace(row: sqlite3.Row) -> dict[str, object]:
    raw_json = str(row["tool_calls_json"] or "[]")
    try:
        decoded = json.loads(raw_json)
    except (ValueError, TypeError):
        decoded = []
    tool_calls = (
        [dict(item) for item in decoded if isinstance(item, Mapping)]
        if isinstance(decoded, list)
        else []
    )
    raw_files_json = str(row["outbound_files_json"] or "[]")
    try:
        decoded_files = json.loads(raw_files_json)
    except (ValueError, TypeError):
        decoded_files = []
    files: list[dict[str, object]] = []
    if isinstance(decoded_files, list):
        for entry in decoded_files[:_MAX_PERSISTED_OUTBOUND_FILES]:
            normalized_file = _normalize_outbound_file_entry(entry, strict=False)
            if normalized_file is not None:
                files.append(normalized_file)
    prompt_tokens = int(row["prompt_tokens"])
    cached_tokens = int(row["cached_tokens"])
    completion_tokens = int(row["completion_tokens"])
    raw_prefix = row["prefix_reuse_rate"]
    raw_ttft = row["ttft_ms"]
    return {
        "message_id": int(row["message_id"]),
        "chat_id": str(row["chat_id"]),
        "created_at": str(row["created_at"]),
        "model": str(row["model"]),
        "llm_calls": int(row["llm_calls"]),
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "cache_hit_rate": _calc_rate(cached_tokens, prompt_tokens),
        "prefix_reuse_rate": float(raw_prefix) if raw_prefix is not None else None,
        "total_ms": float(row["total_ms"]),
        "ttft_ms": float(raw_ttft) if raw_ttft is not None else None,
        "llm_ms": float(row["llm_ms"]),
        "tool_ms": float(row["tool_ms"]),
        "tool_calls_count": int(row["tool_calls_count"]),
        "tool_errors_count": int(row["tool_errors_count"]),
        "tool_calls": tool_calls,
        "files": files,
    }


# 组装 turn_traces 查询的 WHERE 子句与参数（供聚合与流水查询单源共用）
def _build_trace_where(
    *,
    since_iso: str | None = None,
    chat_id: str | None = None,
) -> tuple[str, list[object]]:
    clauses: list[str] = []
    params: list[object] = []
    if chat_id is not None:
        clauses.append("chat_id = ?")
        params.append(chat_id)
    if since_iso is not None:
        clauses.append("julianday(created_at) >= julianday(?)")
        params.append(_normalize_since_iso(since_iso))
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    return where_sql, params


# 读取 SQLite 表结构列名集合（兼容 Row 与普通元组）
async def _table_columns(conn: aiosqlite.Connection, table_name: str) -> set[str]:
    async with conn.execute(f"PRAGMA table_info({table_name})") as cursor:
        rows = await cursor.fetchall()
    return {str(row["name"] if isinstance(row, sqlite3.Row) else row[1]) for row in rows}


# 幂等初始化 messages、session_compactions 与 session_consolidations 表结构及旧库兼容迁移（BEGIN IMMEDIATE + 取消安全回滚）
async def init_schema(conn: aiosqlite.Connection) -> None:
    try:
        async with conn.execute("BEGIN IMMEDIATE"):
            pass
        async with conn.execute(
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
        ):
            pass
        # 只保留各任务最近投影的到期键，避免周期任务的回执无限增长。
        async with conn.execute(
            "CREATE TABLE IF NOT EXISTS scheduled_receipts (job_id TEXT PRIMARY KEY, due_key TEXT NOT NULL, projected_at TEXT NOT NULL)"
        ):
            pass
        msg_cols = await _table_columns(conn, "messages")
        if "source" not in msg_cols:
            async with conn.execute(
                "ALTER TABLE messages ADD COLUMN source TEXT NOT NULL DEFAULT 'chat'"
            ):
                pass
        async with conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_messages_chat_id ON messages (chat_id, id)"
        ):
            pass
        async with conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_messages_source ON messages (source, chat_id, id)"
        ):
            pass
        async with conn.execute(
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
        ):
            pass
        existing_cols = await _table_columns(conn, "session_compactions")
        if "retry_failures" not in existing_cols:
            async with conn.execute(
                "ALTER TABLE session_compactions ADD COLUMN retry_failures INTEGER NOT NULL DEFAULT 0"
            ):
                pass
        if "degraded" not in existing_cols:
            async with conn.execute(
                "ALTER TABLE session_compactions ADD COLUMN degraded INTEGER NOT NULL DEFAULT 0"
            ):
                pass
        async with conn.execute(
            """
            CREATE TABLE IF NOT EXISTS session_consolidations (
                chat_id TEXT PRIMARY KEY,
                consolidated_until_id INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL
            )
            """
        ):
            pass
        # 仅保留原始对话的范围，不重复持久化消息或模型输出
        async with conn.execute("""
            CREATE TABLE IF NOT EXISTS memory_failures (
                first_id INTEGER PRIMARY KEY, last_id INTEGER NOT NULL, chat_id TEXT NOT NULL,
                attempts INTEGER NOT NULL, reason TEXT NOT NULL, review INTEGER NOT NULL
            )
        """):
            pass
        async with conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS retry_chat ON memory_failures(chat_id) WHERE review=0"
        ):
            pass
        async with conn.execute(
            """
            CREATE TABLE IF NOT EXISTS turn_traces (
                message_id INTEGER PRIMARY KEY,
                chat_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                model TEXT NOT NULL DEFAULT '',
                llm_calls INTEGER NOT NULL DEFAULT 0,
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                cached_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                prefix_reuse_rate REAL,
                total_ms REAL NOT NULL DEFAULT 0.0,
                ttft_ms REAL,
                llm_ms REAL NOT NULL DEFAULT 0.0,
                tool_ms REAL NOT NULL DEFAULT 0.0,
                tool_calls_count INTEGER NOT NULL DEFAULT 0,
                tool_errors_count INTEGER NOT NULL DEFAULT 0,
                tool_calls_json TEXT NOT NULL DEFAULT '[]',
                outbound_files_json TEXT NOT NULL DEFAULT '[]'
            )
            """
        ):
            pass
        # 标记只关联暂存行和已提交消息，不在两处保存用户正文。
        async with conn.execute(
            "CREATE TABLE IF NOT EXISTS pending_facts (message_id INTEGER PRIMARY KEY, turn_tag TEXT NOT NULL)"
        ):
            pass
        trace_cols = await _table_columns(conn, "turn_traces")
        if "outbound_files_json" not in trace_cols:
            async with conn.execute(
                "ALTER TABLE turn_traces ADD COLUMN outbound_files_json TEXT NOT NULL DEFAULT '[]'"
            ):
                pass
        async with conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_turn_traces_chat_msg ON turn_traces (chat_id, message_id)"
        ):
            pass
        async with conn.execute("COMMIT"):
            pass
    except BaseException:
        await _shielded_rollback(conn)
        raise


# 单线程全异步对话历史与双游标状态存储类（单连接 aiosqlite + asyncio.Lock + 取消安全事务 + 锁外 fail-open 变更通知）
class StateStore:
    # 绑定已打开的 aiosqlite 连接、协程写锁与可选提交后通知回调（外部请使用异步工厂 StateStore.open()）
    def __init__(
        self,
        db_path: Path | str,
        *,
        conn: aiosqlite.Connection,
        on_change: StateChangeCallback | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.conn = conn
        self._tx_lock = asyncio.Lock()
        self._on_change: StateChangeCallback | None = on_change
        self._closed = False

    # 异步打开 SQLite 连接并幂等建表，返回就绪的 StateStore 实例（失败自动关闭连接防资源泄漏）
    @classmethod
    async def open(
        cls,
        db_path: Path | str,
        *,
        timeout: float = 5.0,
        on_change: StateChangeCallback | None = None,
    ) -> "StateStore":
        conn = await connect_aiosqlite(db_path, timeout=timeout)
        try:
            await init_schema(conn)
        except BaseException:
            with contextlib.suppress(Exception):
                await asyncio.shield(conn.close())
            raise
        return cls(db_path, conn=conn, on_change=on_change)

    # 支持 async with await StateStore.open(...) 上下文管理协议
    async def __aenter__(self) -> "StateStore":
        return self

    # 退出异步上下文时自动释放数据库连接
    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: object,
    ) -> None:
        del exc_type, exc, tb
        await self.close()

    # 注册或替换提交后状态变更回调（严格在释放 asyncio.Lock 后 fail-open 触发）
    def set_on_change(self, callback: StateChangeCallback | None) -> None:
        self._on_change = callback

    # 幂等关闭底层 aiosqlite 连接（在锁内等待在途事务结束再关闭）
    async def close(self) -> None:
        async with self._tx_lock:
            if self._closed:
                return
            self._closed = True
            await self.conn.close()

    # 校验存储尚未关闭（需在已持有 self._tx_lock 时调用）
    def _ensure_open_locked(self) -> None:
        if self._closed:
            raise RuntimeError("StateStore 已关闭，无法继续执行数据库操作。")

    # 单源受保护异步写事务上下文：BEGIN IMMEDIATE + COMMIT，任何 BaseException（含 CancelledError）均屏蔽二次取消并强制 ROLLBACK
    @contextlib.asynccontextmanager
    async def _write_transaction(self) -> AsyncIterator[None]:
        async with self._tx_lock:
            self._ensure_open_locked()
            try:
                async with self.conn.execute("BEGIN IMMEDIATE"):
                    pass
                yield
                async with self.conn.execute("COMMIT"):
                    pass
            except BaseException:
                await _shielded_rollback(self.conn)
                raise

    # 锁外 fail-open 派发提交后变更通知（兼容同步/异步回调，吞掉普通 Exception 绝不影响已提交写结果，绝不吞 CancelledError）
    async def _notify_change(self, scope: str, chat_id: str, detail: str) -> None:
        callback = self._on_change
        if callback is None:
            return
        try:
            maybe_awaitable = callback(scope, chat_id, detail)
            if inspect.isawaitable(maybe_awaitable):
                await maybe_awaitable
        except Exception:  # noqa: BLE001
            return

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

    # 在已持有写事务的临界区内插入单条消息并返回自增编号
    async def _insert_message_locked(
        self,
        chat_id: str,
        role: str,
        content: str,
        created_at: str,
        *,
        source: str = "chat",
    ) -> int:
        valid_source = _validate_message_source(source)
        async with self.conn.execute(
            "INSERT INTO messages (chat_id, role, content, created_at, source) VALUES (?, ?, ?, ?, ?)",
            (chat_id, role, content, created_at, valid_source),
        ) as cursor:
            last_id = cursor.lastrowid
        assert last_id is not None
        return int(last_id)

    # 追加一条对话消息（user 或 assistant），可选指定逻辑时间戳与消息来源 source，返回自增消息编号
    async def append_message(
        self,
        chat_id: str,
        role: str,
        content: str,
        *,
        created_at: str | None = None,
        source: str = "chat",
    ) -> int:
        return await self._append_message_with_detail(
            chat_id,
            role,
            content,
            created_at=created_at,
            source=source,
            detail="append_message",
        )

    # 统一内部单条消息写入入口：在事务提交释放锁后触发一次带 detail 的变更通知
    async def _append_message_with_detail(
        self,
        chat_id: str,
        role: str,
        content: str,
        *,
        created_at: str | None,
        source: str,
        detail: str,
        schedule_slot: tuple[str, str] | None = None,
    ) -> int:
        valid_source = _validate_message_source(source)
        stamp = created_at or datetime.now(UTC).isoformat()
        async with self._write_transaction():
            msg_id = await self._insert_message_locked(
                chat_id, role, content, stamp, source=valid_source
            )
            if schedule_slot is not None:
                async with self.conn.execute(
                    "INSERT INTO scheduled_receipts(job_id, due_key, projected_at) VALUES (?, ?, ?) "
                    "ON CONFLICT(job_id) DO UPDATE SET due_key=excluded.due_key, projected_at=excluded.projected_at",
                    (*schedule_slot, stamp),
                ):
                    pass
        await self._notify_change("messages", chat_id, detail)
        return msg_id

    # 通知回调可能在提交后被取消，恢复时仅信任与消息同事务的回执。
    async def scheduled_projection_time(self, job_id: str, due_key: str) -> datetime | None:
        async with self._tx_lock:
            self._ensure_open_locked()
            async with self.conn.execute(
                "SELECT projected_at FROM scheduled_receipts WHERE job_id=? AND due_key=?", (job_id, due_key)
            ) as cursor:
                row = await cursor.fetchone()
                return datetime.fromisoformat(row[0]) if row else None

    # 在真实通道送达后向目标会话投影一条主动助手消息（source='proactive'），返回自增编号
    async def append_proactive_message(
        self,
        chat_id: str,
        content: str,
        *,
        created_at: str | None = None,
        schedule_slot: tuple[str, str] | None = None,
    ) -> int:
        clean = content.strip()
        if not clean:
            raise ValueError("主动消息内容不能为空。")
        return await self._append_message_with_detail(
            chat_id,
            "assistant",
            clean,
            created_at=created_at,
            source="proactive",
            detail="append_proactive_message",
            schedule_slot=schedule_slot,
        )

    # 在已持有写事务的临界区内插入单条回合轨迹记录（与 assistant 消息同事务同生共死）
    async def _insert_turn_trace_locked(
        self,
        message_id: int,
        chat_id: str,
        created_at: str,
        trace: Mapping[str, object],
    ) -> None:
        norm = _normalize_turn_trace(trace)
        async with self.conn.execute(
            f"""
            INSERT INTO turn_traces ({_TURN_TRACE_COLUMNS})
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                int(message_id),
                chat_id,
                created_at,
                norm["model"],
                norm["llm_calls"],
                norm["prompt_tokens"],
                norm["cached_tokens"],
                norm["completion_tokens"],
                norm["prefix_reuse_rate"],
                norm["total_ms"],
                norm["ttft_ms"],
                norm["llm_ms"],
                norm["tool_ms"],
                norm["tool_calls_count"],
                norm["tool_errors_count"],
                norm["tool_calls_json"],
                norm["outbound_files_json"],
            ),
        ):
            pass

    # 在同一事务内原子成对写入本轮 user 与 assistant 消息及可选回合轨迹，返回 (user_msg_id, assistant_msg_id)
    async def append_turn(
        self,
        chat_id: str,
        user_content: str,
        assistant_content: str,
        *,
        created_at: str | None = None,
        trace: Mapping[str, object] | None = None,
        fact_tag: str | None = None,
    ) -> tuple[int, int]:
        stamp = created_at or datetime.now(UTC).isoformat()
        async with self._write_transaction():
            user_id = await self._insert_message_locked(chat_id, "user", user_content, stamp)
            assistant_id = await self._insert_message_locked(
                chat_id, "assistant", assistant_content, stamp
            )
            if trace is not None:
                await self._insert_turn_trace_locked(assistant_id, chat_id, stamp, trace)
            if fact_tag:
                async with self.conn.execute(
                    "INSERT INTO pending_facts VALUES (?, ?)", (user_id, fact_tag)
                ):
                    pass
        await self._notify_change("messages", chat_id, "append_turn")
        return user_id, assistant_id

    # 重启时仅重放有提交凭据的事实，未提交的旧暂存行不能猜测归属。
    async def pending_facts(self) -> list[tuple[int, str]]:
        async with self._tx_lock:
            self._ensure_open_locked()
            async with self.conn.execute("SELECT message_id, turn_tag FROM pending_facts") as cursor:
                return [(int(row[0]), str(row[1])) for row in await cursor.fetchall()]

    # Markdown 幂等定稿成功后再删除待办，允许两次落盘间退出。
    async def acknowledge_fact(self, message_id: int) -> None:
        async with self._write_transaction():
            async with self.conn.execute("DELETE FROM pending_facts WHERE message_id=?", (message_id,)):
                pass

    # 返回当前 messages 表的最大自增编号（空表返回 0），供流前锁定历史检索快照边界
    async def max_message_id(self) -> int:
        async with self._tx_lock:
            self._ensure_open_locked()
            async with self.conn.execute(
                "SELECT COALESCE(MAX(id), 0) AS max_id FROM messages"
            ) as cursor:
                row = await cursor.fetchone()
        return int(row["max_id"]) if row is not None else 0

    # 在已持有锁的临界区内读取会话压缩状态（供 get_compaction 与写事务复用，避免 asyncio.Lock 自死锁）
    async def _get_compaction_locked(self, chat_id: str) -> dict[str, object]:
        async with self.conn.execute(
            """
            SELECT summary, compacted_until_id, updated_at, retry_failures, degraded
            FROM session_compactions
            WHERE chat_id = ?
            """,
            (chat_id,),
        ) as cursor:
            row = await cursor.fetchone()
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

    # 读取指定会话的上下文压缩状态（前情摘要、已压缩截止编号与降级失败计数）
    async def get_compaction(self, chat_id: str) -> dict[str, object]:
        async with self._tx_lock:
            self._ensure_open_locked()
            return await self._get_compaction_locked(chat_id)

    # 原子保存会话前情摘要并单调推进已压缩游标，同时清除失败计数与降级标志
    async def save_compaction(self, chat_id: str, summary: str, compacted_until_id: int) -> None:
        updated_at = datetime.now(UTC).isoformat()
        committed = False
        async with self._write_transaction():
            current = await self._get_compaction_locked(chat_id)
            if compacted_until_id < int(str(current["compacted_until_id"])):
                return
            async with self.conn.execute(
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
            ):
                pass
            committed = True
        if committed:
            await self._notify_change("sessions", chat_id, "save_compaction")

    # 记录一次压缩失败并累加 retry_failures，达到 retry_budget 时置为 degraded（绝不推进游标或覆盖旧摘要）
    async def record_compaction_failure(
        self, chat_id: str, *, retry_budget: int = 2
    ) -> dict[str, object]:
        updated_at = datetime.now(UTC).isoformat()
        budget = max(1, int(retry_budget))
        async with self._write_transaction():
            current = await self._get_compaction_locked(chat_id)
            new_failures = int(str(current["retry_failures"])) + 1
            degraded = 1 if (bool(current["degraded"]) or new_failures >= budget) else 0
            async with self.conn.execute(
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
            ):
                pass
            updated = await self._get_compaction_locked(chat_id)
        await self._notify_change("sessions", chat_id, "record_compaction_failure")
        return updated

    # 重置指定会话的压缩降级状态与失败计数（仅在存在非零失败或降级标志时更新，避免空操作误发变更通知）
    async def reset_compaction_degraded(self, chat_id: str) -> None:
        updated_at = datetime.now(UTC).isoformat()
        changed = False
        async with self._write_transaction():
            async with self.conn.execute(
                """
                UPDATE session_compactions
                SET retry_failures = 0, degraded = 0, updated_at = ?
                WHERE chat_id = ? AND (retry_failures != 0 OR degraded != 0)
                """,
                (updated_at, chat_id),
            ) as cursor:
                changed = cursor.rowcount > 0
        if changed:
            await self._notify_change("sessions", chat_id, "reset_compaction_degraded")

    # 原子开启会话空白上下文：单调推进 compacted_until_id 至当前最新消息并清空前情摘要与降级计数，不删原始消息也不触碰沉淀游标
    async def clear_session_context(self, chat_id: str) -> int:
        updated_at = datetime.now(UTC).isoformat()
        async with self._write_transaction():
            async with self.conn.execute(
                "SELECT COALESCE(MAX(id), 0) AS max_id FROM messages WHERE chat_id = ?",
                (chat_id,),
            ) as cursor:
                row = await cursor.fetchone()
            max_id = int(row["max_id"]) if row is not None else 0
            current = await self._get_compaction_locked(chat_id)
            target_until = max(max_id, int(str(current["compacted_until_id"])))
            async with self.conn.execute(
                """
                INSERT INTO session_compactions (
                    chat_id, summary, compacted_until_id, updated_at, retry_failures, degraded
                )
                VALUES (?, '', ?, ?, 0, 0)
                ON CONFLICT(chat_id) DO UPDATE SET
                    summary = '',
                    compacted_until_id = excluded.compacted_until_id,
                    updated_at = excluded.updated_at,
                    retry_failures = 0,
                    degraded = 0
                """,
                (chat_id, target_until, updated_at),
            ):
                pass
        await self._notify_change("sessions", chat_id, "clear_session_context")
        return target_until

    # 在已持有锁的临界区内读取会话沉淀写路径游标（与压缩游标完全独立）
    async def _get_consolidation_cursor_locked(self, chat_id: str) -> dict[str, object]:
        async with self.conn.execute(
            """
            SELECT consolidated_until_id, updated_at
            FROM session_consolidations
            WHERE chat_id = ?
            """,
            (chat_id,),
        ) as cursor:
            row = await cursor.fetchone()
        if row is None:
            return {"consolidated_until_id": 0, "updated_at": ""}
        return {
            "consolidated_until_id": int(row["consolidated_until_id"]),
            "updated_at": str(row["updated_at"]),
        }

    # 读取指定会话的后台记忆沉淀写路径游标（与压缩游标完全独立）
    async def get_consolidation_cursor(self, chat_id: str) -> dict[str, object]:
        async with self._tx_lock:
            self._ensure_open_locked()
            return await self._get_consolidation_cursor_locked(chat_id)

    # 成功和转待核对共用同一事务边界，不能出现游标已推进但错误记录丢失
    async def _advance_memory_locked(self, chat_id: str, end: int) -> None:
        await self.conn.execute(
            """INSERT INTO session_consolidations (chat_id, consolidated_until_id, updated_at)
               VALUES (?, ?, ?) ON CONFLICT(chat_id) DO UPDATE SET
               consolidated_until_id = excluded.consolidated_until_id, updated_at = excluded.updated_at
               WHERE excluded.consolidated_until_id > session_consolidations.consolidated_until_id""",
            (chat_id, end, datetime.now(UTC).isoformat()),
        )
        await self.conn.execute(
            "DELETE FROM memory_failures WHERE chat_id=? AND review=0 AND last_id<=?", (chat_id, end)
        )

    # 只有实际消费过的批次才清理相应的重试记录，不影响压缩游标
    async def advance_consolidation_cursor(self, chat_id: str, consolidated_until_id: int) -> None:
        async with self._write_transaction():
            current = await self._get_consolidation_cursor_locked(chat_id)
            if consolidated_until_id <= int(str(current["consolidated_until_id"])):
                return
            await self._advance_memory_locked(chat_id, consolidated_until_id)
        await self._notify_change("sessions", chat_id, "advance_consolidation_cursor")

    # 原始消息不可变，按会话和两端 ID 固定重试范围，避免新消息被上一批一起隔离
    async def record_memory_failure(self, chat_id: str, first: int, last: int, reason: str) -> bool:
        async with self._write_transaction():
            current = await self._get_consolidation_cursor_locked(chat_id)
            if first <= int(str(current["consolidated_until_id"])):
                return False
            async with self.conn.execute(
                "SELECT attempts FROM memory_failures WHERE first_id=?", (first,)
            ) as cur:
                row = await cur.fetchone()
            attempts = (row[0] if row else 0) + 1
            review = attempts >= _PLAN_ATTEMPTS
            await self.conn.execute(
                """INSERT INTO memory_failures(first_id,last_id,chat_id,attempts,reason,review)
                   VALUES (?,?,?,?,?,?) ON CONFLICT(first_id) DO UPDATE SET
                   attempts=excluded.attempts, reason=excluded.reason, review=excluded.review""",
                (first, last, chat_id, attempts, reason, int(review)),
            )
            if review:
                await self._advance_memory_locked(chat_id, last)
        await self._notify_change("sessions", chat_id, "memory_review" if review else "memory_retry")
        return review

    # 重启后不依赖内存中的活跃会话表找回尚有预算的失败批次
    async def memory_retry_chats(self) -> list[str]:
        async with self._tx_lock:
            self._ensure_open_locked()
            async with self.conn.execute("SELECT chat_id FROM memory_failures WHERE review=0") as cur:
                return [row[0] for row in await cur.fetchall()]

    # 后台重试与本机人工核对均限定原会话，不能串入同一 ID 区间的并行对话
    async def memory_failed_messages(self, *, chat_id: str | None = None, review_id: int | None = None) -> list[dict[str, object]]:
        if (chat_id is None) == (review_id is None):
            raise ValueError("需要指定重试会话或待核对编号")
        async with self._tx_lock:
            self._ensure_open_locked()
            async with self.conn.execute(
                """SELECT m.* FROM memory_failures f JOIN messages m
                   ON m.chat_id=f.chat_id AND m.id BETWEEN f.first_id AND f.last_id
                   WHERE (f.review=0 AND f.chat_id=?) OR (f.review=1 AND f.first_id=?) ORDER BY m.id""",
                (chat_id, review_id),
            ) as cur:
                return [self._row_to_message(row) for row in await cur.fetchall()]

    # 用户主动查看的清单不包含消息正文或外部会话标识
    async def memory_reviews(self) -> list[dict[str, object]]:
        async with self._tx_lock:
            self._ensure_open_locked()
            async with self.conn.execute(
                "SELECT first_id,last_id,attempts,reason FROM memory_failures WHERE review=1 ORDER BY first_id"
            ) as cur:
                return [dict(row) for row in await cur.fetchall()]

    # 人工确认只移除待办，既不重放可能失效的旧指令，也不删除历史
    async def resolve_memory_review(self, first_id: int) -> bool:
        async with self._write_transaction():
            async with self.conn.execute(
                "DELETE FROM memory_failures WHERE review=1 AND first_id=?", (first_id,)
            ) as cur:
                return cur.rowcount == 1

    # 在已持有锁的临界区内按游标下界正序查询会话消息，可选截取尾部 limit 条
    async def _messages_after_locked(
        self,
        chat_id: str,
        after_id: int,
        *,
        limit: int | None = None,
    ) -> list[dict[str, object]]:
        if limit is None:
            async with self.conn.execute(
                """
                SELECT id, chat_id, role, content, created_at, source
                FROM messages
                WHERE chat_id = ? AND id > ?
                ORDER BY id ASC
                """,
                (chat_id, after_id),
            ) as cursor:
                rows = await cursor.fetchall()
            return [self._row_to_message(row) for row in rows]
        if limit <= 0:
            return []
        async with self.conn.execute(
            """
            SELECT id, chat_id, role, content, created_at, source
            FROM messages
            WHERE chat_id = ? AND id > ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (chat_id, after_id, limit),
        ) as cursor:
            rows = await cursor.fetchall()
        return [self._row_to_message(row) for row in reversed(list(rows))]

    # 按时间正序现查指定会话最近的普通被动对话（source='chat'，排除主动推送消息）
    async def recent_passive_messages(
        self,
        chat_id: str,
        *,
        limit: int = 20,
    ) -> list[dict[str, object]]:
        if limit <= 0:
            return []
        async with self._tx_lock:
            self._ensure_open_locked()
            async with self.conn.execute(
                """
                SELECT id, chat_id, role, content, created_at, source
                FROM messages
                WHERE chat_id = ? AND source = 'chat'
                ORDER BY id DESC
                LIMIT ?
                """,
                (chat_id, int(limit)),
            ) as cursor:
                rows = await cursor.fetchall()
        return [self._row_to_message(row) for row in reversed(list(rows))]

    # 按时间正序现查近期已送达的主动助手消息，并附带之后同一会话用户是否接话（user_replied）
    async def recent_proactive_messages(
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
            clauses.append("julianday(m.created_at) >= julianday(?)")
            params.append(_normalize_since_iso(since_iso))
        params.append(int(limit))
        where_sql = " AND ".join(clauses)
        async with self._tx_lock:
            self._ensure_open_locked()
            async with self.conn.execute(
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
            ) as cursor:
                rows = await cursor.fetchall()
        result: list[dict[str, object]] = []
        for row in reversed(list(rows)):
            item = self._row_to_message(row)
            item["user_replied"] = bool(row["user_replied"])
            result.append(item)
        return result

    # 在已持有锁的临界区内按 before_id 倒序翻页读取完整会话消息（穿越压缩游标）并以 LIMIT+1 精确判定 has_more
    async def _list_messages_page_locked(
        self,
        chat_id: str,
        *,
        before_id: int | None = None,
        limit: int = 40,
    ) -> tuple[list[dict[str, object]], bool]:
        if before_id is not None and (
            isinstance(before_id, bool)
            or not isinstance(before_id, int)
            or before_id <= 0
            or before_id > _SQLITE_MAX_INT64
        ):
            raise ValueError(f"before_id 必须是有效的 64 位正整数，收到：{before_id!r}")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            return [], False
        fetch_limit = limit + 1
        if before_id is not None:
            async with self.conn.execute(
                """
                SELECT id, chat_id, role, content, created_at, source
                FROM messages
                WHERE chat_id = ? AND id < ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (chat_id, before_id, fetch_limit),
            ) as cursor:
                rows = list(await cursor.fetchall())
        else:
            async with self.conn.execute(
                """
                SELECT id, chat_id, role, content, created_at, source
                FROM messages
                WHERE chat_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (chat_id, fetch_limit),
            ) as cursor:
                rows = list(await cursor.fetchall())
        has_more = len(rows) > limit
        page_rows = rows[:limit]
        page_rows.reverse()
        return [self._row_to_message(row) for row in page_rows], has_more

    # 按时间正序分页读取指定会话的历史消息切片与 has_more 标志（不受 compacted_until_id 截断）
    async def list_messages_page(
        self,
        chat_id: str,
        *,
        before_id: int | None = None,
        limit: int = 40,
    ) -> tuple[list[dict[str, object]], bool]:
        async with self._tx_lock:
            self._ensure_open_locked()
            return await self._list_messages_page_locked(
                chat_id, before_id=before_id, limit=limit
            )

    # 在单个协程锁临界区内原子读取会话压缩状态与分页历史切片（供 Web /api/history 单次快照复用）
    async def get_history_page(
        self,
        chat_id: str,
        *,
        before_id: int | None = None,
        limit: int = 40,
    ) -> tuple[dict[str, object], list[dict[str, object]], bool]:
        async with self._tx_lock:
            self._ensure_open_locked()
            compaction = await self._get_compaction_locked(chat_id)
            messages, has_more = await self._list_messages_page_locked(
                chat_id, before_id=before_id, limit=limit
            )
            return compaction, messages, has_more

    # 在单个协程锁临界区内原子读取会话压缩状态与活跃消息列表，避免跨 await 与 save_compaction 竞态撕裂
    async def get_context_snapshot(
        self,
        chat_id: str,
        *,
        limit: int | None = None,
    ) -> tuple[dict[str, object], list[dict[str, object]]]:
        async with self._tx_lock:
            self._ensure_open_locked()
            compaction = await self._get_compaction_locked(chat_id)
            compacted_until = int(str(compaction["compacted_until_id"]))
            messages = await self._messages_after_locked(chat_id, compacted_until, limit=limit)
            return compaction, messages

    # 按时间正序返回指定会话尚未被压缩的活跃消息（id > compacted_until_id）
    async def active_messages(
        self, chat_id: str, *, limit: int | None = None
    ) -> list[dict[str, object]]:
        _, messages = await self.get_context_snapshot(chat_id, limit=limit)
        return messages

    # 按时间正序返回指定会话尚未被记忆沉淀的原始消息（id > consolidated_until_id，对压缩游标完全盲视）
    async def unconsolidated_messages(
        self, chat_id: str, *, limit: int | None = None
    ) -> list[dict[str, object]]:
        async with self._tx_lock:
            self._ensure_open_locked()
            cursor = await self._get_consolidation_cursor_locked(chat_id)
            return await self._messages_after_locked(
                chat_id, int(str(cursor["consolidated_until_id"])), limit=limit
            )

    # 统计全部会话的压缩降级数量与占比（用于监控降级会话率）
    async def degraded_session_stats(self) -> dict[str, object]:
        async with self._tx_lock:
            self._ensure_open_locked()
            async with self.conn.execute(
                """
                SELECT COUNT(*) AS total FROM (
                    SELECT chat_id FROM messages
                    UNION
                    SELECT chat_id FROM session_compactions
                )
                """
            ) as cursor:
                total_row = await cursor.fetchone()
            async with self.conn.execute(
                "SELECT COUNT(*) AS total FROM session_compactions WHERE degraded = 1"
            ) as cursor:
                degraded_row = await cursor.fetchone()
        total_sessions = int(total_row["total"]) if total_row is not None else 0
        degraded_sessions = int(degraded_row["total"]) if degraded_row is not None else 0
        ratio = round(degraded_sessions / total_sessions, 4) if total_sessions > 0 else 0.0
        return {
            "total_sessions": total_sessions,
            "degraded_sessions": degraded_sessions,
            "degraded_sessions_ratio": ratio,
        }

    # 返回指定会话的读写双游标诊断信息（含重叠消息数、重叠率与降级状态）
    async def cursor_diagnostics(self, chat_id: str) -> dict[str, object]:
        async with self._tx_lock:
            self._ensure_open_locked()
            comp = await self._get_compaction_locked(chat_id)
            cons = await self._get_consolidation_cursor_locked(chat_id)
            comp_id = int(str(comp["compacted_until_id"]))
            cons_id = int(str(cons["consolidated_until_id"]))
            low_id = min(comp_id, cons_id)
            high_id = max(comp_id, cons_id)
            async with self.conn.execute(
                """
                SELECT
                    COALESCE(MAX(id), 0) AS max_id,
                    SUM(CASE WHEN id <= ? THEN 1 ELSE 0 END) AS overlap_cnt,
                    SUM(CASE WHEN id <= ? THEN 1 ELSE 0 END) AS union_cnt
                FROM messages
                WHERE chat_id = ?
                """,
                (low_id, high_id, chat_id),
            ) as cursor:
                row = await cursor.fetchone()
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

    # 按最新活跃时间倒序返回只读会话摘要列表（支持 SQL 级精确/前缀白名单与前缀排除，且压缩/新对话后优先取新话题首条用户消息作标题）
    async def list_sessions(
        self,
        *,
        limit: int = 50,
        exclude_prefixes: Sequence[str] = (),
        include_exact: Sequence[str] = (),
        include_prefixes: Sequence[str] = (),
    ) -> list[dict[str, object]]:
        if limit <= 0:
            return []
        clauses: list[str] = []
        params: list[object] = []
        clean_exact = list(dict.fromkeys(item for item in include_exact if item))
        clean_prefixes = list(dict.fromkeys(prefix for prefix in include_prefixes if prefix))
        if clean_exact or clean_prefixes:
            inc_parts: list[str] = []
            if clean_exact:
                placeholders = ",".join("?" for _ in clean_exact)
                inc_parts.append(f"m.chat_id IN ({placeholders})")
                params.extend(clean_exact)
            for prefix in clean_prefixes:
                # 命名空间前缀白名单要求前缀之后至少包含一个非空白后缀字符，并用全量 Unicode 空白集与 str.strip() 严格对齐
                inc_parts.append(
                    "(SUBSTR(m.chat_id, 1, ?) = ? AND LENGTH(m.chat_id) > ? AND TRIM(m.chat_id, ?) = m.chat_id)"
                )
                params.extend((len(prefix), prefix, len(prefix), _PYTHON_WHITESPACE_CHARS))
            clauses.append(f"({' OR '.join(inc_parts)})")
        for prefix in exclude_prefixes:
            if prefix:
                clauses.append("SUBSTR(m.chat_id, 1, ?) != ?")
                params.extend((len(prefix), prefix))
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(int(limit))
        async with self._tx_lock:
            self._ensure_open_locked()
            async with self.conn.execute(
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
                        SELECT u_post.content
                        FROM messages u_post
                        JOIN session_compactions sc ON sc.chat_id = u_post.chat_id
                        WHERE u_post.chat_id = m.chat_id
                          AND u_post.role = 'user'
                          AND sc.compacted_until_id > 0
                          AND u_post.id > sc.compacted_until_id
                        ORDER BY u_post.id ASC
                        LIMIT 1
                    ) AS post_compaction_user_content,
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
            ) as cursor:
                rows = await cursor.fetchall()
        sessions: list[dict[str, object]] = []
        for row in rows:
            cid = str(row["chat_id"])
            post_user = (
                str(row["post_compaction_user_content"])
                if row["post_compaction_user_content"] is not None
                else None
            )
            first_user = (
                str(row["first_user_content"]) if row["first_user_content"] is not None else None
            )
            first_any = (
                str(row["first_any_content"]) if row["first_any_content"] is not None else None
            )
            sessions.append(
                {
                    "chat_id": cid,
                    "title": _format_session_title(
                        first_user,
                        first_any,
                        cid,
                        post_compaction_user_content=post_user,
                    ),
                    "updated_at": str(row["updated_at"] or ""),
                    "message_count": int(row["message_count"]),
                }
            )
        return sessions

    # 统计全部或单个会话已保存的消息总数
    async def count_messages(self, chat_id: str | None = None) -> int:
        async with self._tx_lock:
            self._ensure_open_locked()
            if chat_id is None:
                async with self.conn.execute("SELECT COUNT(*) AS total FROM messages") as cursor:
                    row = await cursor.fetchone()
            else:
                async with self.conn.execute(
                    "SELECT COUNT(*) AS total FROM messages WHERE chat_id = ?",
                    (chat_id,),
                ) as cursor:
                    row = await cursor.fetchone()
        return int(row["total"]) if row is not None else 0

    # 按 assistant 消息编号批量查询持久化回合轨迹（自动去重并按 500 键分片防 SQLite 参数上限）
    async def get_turn_traces(self, message_ids: Sequence[int]) -> dict[int, dict[str, object]]:
        unique_ids = sorted(
            {
                int(mid)
                for mid in message_ids
                if not isinstance(mid, bool) and isinstance(mid, int) and mid > 0
            }
        )
        if not unique_ids:
            return {}
        result: dict[int, dict[str, object]] = {}
        async with self._tx_lock:
            self._ensure_open_locked()
            for offset in range(0, len(unique_ids), 500):
                batch = unique_ids[offset : offset + 500]
                placeholders = ",".join("?" for _ in batch)
                async with self.conn.execute(
                    f"""
                    SELECT {_TURN_TRACE_COLUMNS}
                    FROM turn_traces
                    WHERE message_id IN ({placeholders})
                    """,
                    batch,
                ) as cursor:
                    rows = await cursor.fetchall()
                for row in rows:
                    item = _row_to_turn_trace(row)
                    result[int(str(item["message_id"]))] = item
        return result

    # 汇总持久化回合用量、缓存命中率、平均耗时与按模型分组明细（支持时间下界与会话过滤）
    async def usage_summary(
        self,
        *,
        since_iso: str | None = None,
        chat_id: str | None = None,
    ) -> dict[str, object]:
        where_sql, params = _build_trace_where(since_iso=since_iso, chat_id=chat_id)
        async with self._tx_lock:
            self._ensure_open_locked()
            async with self.conn.execute(
                f"""
                SELECT
                    model,
                    COUNT(*) AS turns,
                    COALESCE(SUM(llm_calls), 0) AS llm_calls,
                    COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                    COALESCE(SUM(cached_tokens), 0) AS cached_tokens,
                    COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                    COALESCE(SUM(tool_calls_count), 0) AS tool_calls,
                    COALESCE(SUM(tool_errors_count), 0) AS tool_errors,
                    COALESCE(SUM(total_ms), 0.0) AS sum_total_ms,
                    COALESCE(SUM(ttft_ms), 0.0) AS sum_ttft_ms,
                    COUNT(ttft_ms) AS ttft_count
                FROM turn_traces
                {where_sql}
                GROUP BY model
                ORDER BY (COALESCE(SUM(prompt_tokens), 0) + COALESCE(SUM(completion_tokens), 0)) DESC,
                         COUNT(*) DESC,
                         model ASC
                """,
                params,
            ) as cursor:
                model_rows = await cursor.fetchall()
        turns = 0
        llm_calls = 0
        prompt_tokens = 0
        cached_tokens = 0
        completion_tokens = 0
        tool_calls = 0
        tool_errors = 0
        sum_total_ms = 0.0
        sum_ttft_ms = 0.0
        ttft_count = 0
        by_model: list[dict[str, object]] = []
        for row in model_rows:
            m_turns = int(row["turns"])
            m_llm = int(row["llm_calls"])
            m_prompt = int(row["prompt_tokens"])
            m_cached = int(row["cached_tokens"])
            m_comp = int(row["completion_tokens"])
            m_tools = int(row["tool_calls"])
            m_errs = int(row["tool_errors"])
            turns += m_turns
            llm_calls += m_llm
            prompt_tokens += m_prompt
            cached_tokens += m_cached
            completion_tokens += m_comp
            tool_calls += m_tools
            tool_errors += m_errs
            sum_total_ms += float(row["sum_total_ms"])
            sum_ttft_ms += float(row["sum_ttft_ms"])
            ttft_count += int(row["ttft_count"])
            by_model.append(
                {
                    "model": str(row["model"]),
                    "turns": m_turns,
                    "llm_calls": m_llm,
                    "prompt_tokens": m_prompt,
                    "cached_tokens": m_cached,
                    "completion_tokens": m_comp,
                    "total_tokens": m_prompt + m_comp,
                    "cache_hit_rate": _calc_rate(m_cached, m_prompt),
                    "tool_calls": m_tools,
                    "tool_errors": m_errs,
                }
            )
        return {
            "turns": turns,
            "llm_calls": llm_calls,
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "cache_hit_rate": _calc_rate(cached_tokens, prompt_tokens),
            "tool_calls": tool_calls,
            "tool_errors": tool_errors,
            "avg_total_ms": round(sum_total_ms / turns, 3) if turns > 0 else None,
            "avg_ttft_ms": round(sum_ttft_ms / ttft_count, 3) if ttft_count > 0 else None,
            "by_model": by_model,
        }

    # 按最新消息编号倒序返回近期持久化回合轨迹流水（支持时间下界与会话过滤）
    async def recent_turn_traces(
        self,
        *,
        limit: int = 30,
        since_iso: str | None = None,
        chat_id: str | None = None,
    ) -> list[dict[str, object]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            return []
        where_sql, params = _build_trace_where(since_iso=since_iso, chat_id=chat_id)
        params.append(limit)
        async with self._tx_lock:
            self._ensure_open_locked()
            async with self.conn.execute(
                f"""
                SELECT {_TURN_TRACE_COLUMNS}
                FROM turn_traces
                {where_sql}
                ORDER BY message_id DESC
                LIMIT ?
                """,
                params,
            ) as cursor:
                rows = await cursor.fetchall()
        return [_row_to_turn_trace(row) for row in rows]
