"""Layer 3 单线程全异步 Starlette + 裸 Uvicorn WebChannel：完整 HTTP/SSE 路由、/api/events 实时推送与零死锁优雅停机。"""
from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import json
import math
import os
import re
import socket
import sys
import tempfile
import uuid
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Protocol, TextIO, runtime_checkable
from urllib.parse import unquote, urlparse

import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.requests import ClientDisconnect, Request
from starlette.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from personal_assistant.ai import LLMNotConfigured, NoopModelClient
from personal_assistant.assistant.app import AssistantApp
from personal_assistant.assistant.attachments import (
    MAX_ATTACHMENT_BYTES,
    MAX_OUTBOUND_FILES_PER_TURN,
    build_inbound_attachments_prompt,
    format_content_disposition_attachment,
    open_workspace_file,
    resolve_workspace_outbound_file,
    save_uploaded_stream,
)
from personal_assistant.assistant.channels import (
    ChannelCapabilities,
    ChannelRegistry,
    matches_chat_namespace,
    split_chat_namespace,
)
from personal_assistant.assistant.channels.telegram_config import (
    DEFAULT_TELEGRAM_API_BASE,
    TelegramStoredConfig,
    _validate_api_base,
    _validate_proxy_url,
    load_telegram_config,
    redact_telegram_secrets,
    redact_telegram_token,
    resolve_telegram_connection_params,
    save_telegram_config,
)
from personal_assistant.assistant.events import (
    BackgroundTaskCompleted,
    BaseEvent,
    ChannelState,
    ChannelStatusChanged,
    ConfigReloadRequested,
    EventBus,
    EventBusClosedError,
    EventStream,
    GuardDeniedError,
    InboundMessage,
    OutboundMessage,
    StateChanged,
    StreamDelta,
    SubscriberLimitError,
    ThinkingDelta,
    ToolStart,
    ToolStep,
    ToolUpdate,
    TurnAbortRequested,
    TurnError,
    TurnFinished,
    mask_opaque_chat_id,
)
from personal_assistant.assistant.mailbox import (
    MailboxClosedError,
    MailboxFullError,
    TurnAbortedError,
)
from personal_assistant.assistant.runtime import AssistantRuntime
from personal_assistant.assistant.watch_store import (
    WatchStoreError,
    inbox_exact_match_keys,
    parse_canonical_iso_date,
)
from personal_assistant.assistant.watchman import (
    DEFAULT_DAILY_REVIEW_TIME,
    DEFAULT_MAX_WAKES_PER_DAY,
    DEFAULT_WATCH_INTERVAL_SECONDS,
)
from personal_assistant.assistant.web_auth import (
    WebAuthStore,
    format_clear_cookie_header,
    format_set_cookie_header,
    verify_bearer_header,
)
from personal_assistant.shared.primitives import (
    require_non_negative_float,
    require_positive_int,
)

DEFAULT_UI_HTML_PATH = Path(__file__).resolve().parents[3] / "scripts" / "web_ui.html"
MAX_REQUEST_BYTES = 256 * 1024
DEFAULT_SSE_HEARTBEAT_SECONDS = 15.0
_DOWNLOAD_CHUNK_BYTES = 64 * 1024
_UPLOAD_SPOOL_MAX_BYTES = 2 * 1024 * 1024
_MAX_TG_PROBE_JSON_BYTES = 16 * 1024 * 1024
_MAX_TG_PROBE_ERR_BYTES = 64 * 1024
_MAX_USAGE_DAYS = 36500
_MAX_USAGE_LIMIT = 100
_DEFAULT_HISTORY_LIMIT = 40
_MAX_HISTORY_LIMIT = 100
_SQLITE_MAX_INT64 = (1 << 63) - 1
WEB_CHAT_PREFIXES: tuple[str, ...] = ("web", "web-", "default")
_MAX_WATCH_DAY_EVENTS = 50
_MAX_WATCH_EVENT_TEXT_CHARS = 300
_MAX_WATCH_LOG_ENTRIES = 200
_WATCH_LOG_HEADING_RE = re.compile(r"^##\s+(\d{2}:\d{2}(?::\d{2})?)\b", re.ASCII)
_WATCH_INLINE_TIME_RE = re.compile(r"^\[(\d{2}:\d{2}(?::\d{2})?)\]\s*", re.ASCII)
_WATCH_LEDGER_DECISION_RE = re.compile(r"^`evt-\d+`\s+\[[^\]]+\]\s+\*\*(wake|inbox|log)\*\*", re.ASCII)
_INBOX_STAMP_RE = re.compile(r"^\[(\d{4}-\d{2}-\d{2}(?:\s+\d{2}:\d{2})?)\]\s*", re.ASCII)
_INBOX_SOURCE_RE = re.compile(r"^\[([^\[\]]+)\]\s*")
_INBOX_TRAILING_URL_RE = re.compile(r"\s+\((https?://[^\s()]+)\)\s*$", re.IGNORECASE)
_ACTIVE_WEB_MIME_TYPES = frozenset(
    {"text/html", "application/xhtml+xml", "image/svg+xml", "text/xml", "application/xml"}
)
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "[::1]")
ALLOWED_SEC_FETCH_SITES = frozenset({"same-origin", "none"})
_NUMERIC_CHAT_ID_RE = re.compile(r"-?\d+", re.ASCII)
_EXTERNAL_JOB_PAYLOAD_MASK = "[外部通道定时任务，内容已隐藏]"
_EXTERNAL_JOB_ERROR_MASK = "[外部通道执行错误，详情已隐藏]"
_STATUS_SINGLE_CHAT_KEYS: frozenset[str] = frozenset({"chat_id", "session_key", "session_id"})
_STATUS_SINGLE_CHAT_SUFFIXES: tuple[str, ...] = ("_chat_id", "_session_key", "_session_id")
_STATUS_LIST_CHAT_KEYS: frozenset[str] = frozenset(
    {"running_sessions", "chat_ids", "session_keys", "session_ids"}
)
_STATUS_LIST_CHAT_SUFFIXES: tuple[str, ...] = ("_chat_ids", "_session_keys", "_session_ids")

_TURN_STREAM_EVENT_TYPES: tuple[type[BaseEvent], ...] = (
    ThinkingDelta,
    ToolStart,
    ToolUpdate,
    StreamDelta,
    ToolStep,
    TurnFinished,
    TurnError,
)
_LIVE_SSE_EVENT_TYPES: tuple[type[BaseEvent], ...] = (
    StateChanged,
    ChannelStatusChanged,
    BackgroundTaskCompleted,
)

__all__ = [
    "ALLOWED_SEC_FETCH_SITES",
    "DEFAULT_SSE_HEARTBEAT_SECONDS",
    "DEFAULT_UI_HTML_PATH",
    "LOOPBACK_HOSTS",
    "MAX_REQUEST_BYTES",
    "TelegramControllerProtocol",
    "TelegramProbeProtocol",
    "WebChannel",
    "is_local_owner_chat_id",
]


# 判断会话标识是否属于本机单人拥有者的网页本地会话（单源复用 channels.matches_chat_namespace，严禁放行未授权外部通道）
def is_local_owner_chat_id(chat_id: str) -> bool:
    return matches_chat_namespace(chat_id, WEB_CHAT_PREFIXES)


# 校验外链 URL 仅放行安全单行 http/https 链接，非安全协议或含控制符一律降级为空串
def _safe_http_url_or_empty(raw: str) -> str:
    clean = str(raw or "").strip()
    if not clean or len(clean) > 2048:
        return ""
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in clean):
        return ""
    parsed = urlparse(clean)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        return ""
    return clean


# 先执行脱敏再按字符上限裁剪文本，避免敏感令牌在截断边界逃逸
def _clip_redacted_text(raw: str, *, redactor: Callable[[str], str], max_chars: int) -> str:
    safe = redactor(str(raw or ""))
    if len(safe) <= max_chars:
        return safe
    if max_chars <= 1:
        return safe[:max_chars]
    return safe[: max_chars - 1].rstrip() + "…"


# 按动态收集的不透明通道前缀构造最长优先正则，用于在任意文本中擦除嵌入的外部会话 ID
def _build_web_opaque_prefix_re(prefixes: tuple[str, ...]) -> re.Pattern[str] | None:
    clean = sorted({p for p in prefixes if p}, key=len, reverse=True)
    if not clean:
        return None
    joined = "|".join(re.escape(p) for p in clean)
    return re.compile(r"(?<![A-Za-z0-9])(" + joined + r""")[^\s"'`,;)\]}<>]+""")


# 判断规范化后的状态键名是否承载单个会话标识
def _is_status_chat_key(key: str) -> bool:
    norm = key.strip().lower().replace("-", "_")
    return norm in _STATUS_SINGLE_CHAT_KEYS or norm.endswith(_STATUS_SINGLE_CHAT_SUFFIXES)


# 判断规范化后的状态键名是否承载会话标识集合
def _is_status_chat_list_key(key: str) -> bool:
    norm = key.strip().lower().replace("-", "_")
    return norm in _STATUS_LIST_CHAT_KEYS or norm.endswith(_STATUS_LIST_CHAT_SUFFIXES)


# 将单条 inbox.md 列表行解析为带编号、来源、安全外链与消歧查询键的结构化待看项
def _parse_inbox_item_line(
    raw_line: str,
    *,
    index: int,
    redactor: Callable[[str], str],
    unique_raw: bool,
) -> dict[str, object]:
    stripped = raw_line.strip()
    body = stripped[2:].strip() if stripped.startswith(("- ", "* ")) else stripped
    stamp = ""
    source = ""
    stamp_m = _INBOX_STAMP_RE.match(body)
    if stamp_m is not None:
        stamp = stamp_m.group(1)
        body = body[stamp_m.end() :].strip()
    src_m = _INBOX_SOURCE_RE.match(body)
    if src_m is not None:
        source = src_m.group(1).strip()
        body = body[src_m.end() :].strip()
    url = ""
    url_m = _INBOX_TRAILING_URL_RE.search(body)
    if url_m is not None:
        candidate_url = _safe_http_url_or_empty(url_m.group(1))
        if candidate_url:
            url = _safe_http_url_or_empty(redactor(candidate_url))
            prefix_text = body[: url_m.start()].strip()
            if prefix_text:
                body = prefix_text
    raw_redacted = redactor(stripped)
    text_redacted = redactor(body or stripped)
    source_redacted = redactor(source) if source else ""
    resolve_query = raw_redacted if (unique_raw and raw_redacted == stripped) else f"#{index}"
    return {
        "index": index,
        "raw": raw_redacted,
        "at": stamp,
        "source": source_redacted,
        "text": text_redacted,
        "url": url,
        "resolve_query": resolve_query,
    }


_WATCH_NEGATED_ERROR_RE = re.compile(
    r"(?:(?:(?<!\d)0(?![\d.])|零)\s*(?:项|条|个|次|处)?\s*(?:异常|失败|错误|报错))"
    r"|(?:(?:异常|失败|错误|报错)(?:数|数量|次数|项|记录)?\s*[:：=为]?\s*(?:0(?![\d.])|零|无|没有|未见|未发现))"
    r"|(?:(?:无|未见|未发现|未发生|未出现|没有|并无|未)\s*(?:任何|明显|新的|采集|运行)?\s*(?:异常|失败|错误|报错))"
    r"|(?:(?i:\b(?:no|zero|0(?![\d.]))\s+(?:errors?|failures?|exceptions?|failed)\b))"
)
_WATCH_NEGATION_INVERTER_RE = re.compile(
    r"(?:非|不为|不等于|大于|超过|>|≥|\b(?:non-?|not|gt)\b)\s*$",
    re.IGNORECASE,
)
_WATCH_ERROR_SIGNAL_RE = re.compile(
    r"(?:失败|异常|错误|报错|\b[A-Z][A-Za-z0-9]*(?:Error|Exception)\b"
    r"|(?i:\b(?:errors?|failures?|failed|exceptions?|traceback)\b))"
)


# 剥离日志中肯定表示“零异常/无错误”的短语，但保留“非 0 异常 / non-zero errors”等反相告警前缀
def _strip_watch_negated_errors(text: str) -> str:
    # 若命中短语前紧贴反相前缀（如“非 ”、“不为 ”、“non-”），保留原文防止漏判真实告警
    def _replace(match: re.Match[str]) -> str:
        prefix = text[: match.start()]
        if _WATCH_NEGATION_INVERTER_RE.search(prefix) is not None:
            return match.group(0)
        return " "

    return _WATCH_NEGATED_ERROR_RE.sub(_replace, text)


# 按既有值班流水语义对单条日志正文分类为 audit / wake / review / error / info（先剥离否定与零计数修饰防正常巡检误红）
def _classify_watch_log_line(clean_text: str) -> str:
    if "后台变更留痕" in clean_text:
        return "audit"
    decision_m = _WATCH_LEDGER_DECISION_RE.match(clean_text)
    if decision_m is not None:
        return "wake" if decision_m.group(1) == "wake" else "info"
    stripped_negations = _strip_watch_negated_errors(clean_text)
    if (
        _WATCH_ERROR_SIGNAL_RE.search(stripped_negations) is not None
        or stripped_negations.strip().lower().startswith("error")
    ):
        return "error"
    if any(tok in clean_text for tok in ("每日晚间复盘", "每日复盘", "晚间复盘")):
        return "review"
    if clean_text.startswith("唤醒结果：") or "唤醒" in clean_text:
        return "wake"
    return "info"


# 将当日值班日志 watch/log/YYYY-MM-DD.md 解析为结构化脱敏条目列表（保留时间块与缩进错误明细归属）
def _parse_watch_day_log_entries(
    day_log: str,
    *,
    redactor: Callable[[str], str],
) -> list[dict[str, object]]:
    entries: list[dict[str, object]] = []
    current_time = ""
    for raw_line in str(day_log or "").splitlines():
        if not raw_line.strip():
            continue
        stripped = raw_line.strip()
        if stripped.startswith("# ") and not stripped.startswith("## "):
            continue
        head_m = _WATCH_LOG_HEADING_RE.match(stripped)
        if head_m is not None:
            current_time = head_m.group(1)
            continue
        if (raw_line.startswith("  ") or raw_line.startswith("\t")) and entries:
            cont = redactor(stripped)
            prev = entries[-1]
            prev["text"] = f"{prev['text']}\n{cont}"
            if prev["kind"] == "audit" and "memory/" in cont:
                prev["memory_changed"] = True
            continue
        body = stripped[2:].strip() if stripped.startswith(("- ", "* ")) else stripped
        entry_time = current_time
        inline_m = _WATCH_INLINE_TIME_RE.match(body)
        if inline_m is not None:
            if not entry_time:
                entry_time = inline_m.group(1)
            body = body[inline_m.end() :].strip()
        if not body:
            continue
        kind = _classify_watch_log_line(body)
        redacted_body = redactor(body)
        entries.append(
            {
                "time": entry_time,
                "kind": kind,
                "text": redacted_body,
                "memory_changed": kind == "audit" and "memory/" in redacted_body,
            }
        )
    return entries[-_MAX_WATCH_LOG_ENTRIES:]


# 标记 POST 请求 Content-Type 非 application/json 时的 415 协议错误
class _UnsupportedMediaTypeError(ValueError):
    pass


# 可注入的纯异步 Telegram 探针协议（用于解耦连通测试与 Chat ID 自动识别，零旧同步客户端依赖）
@runtime_checkable
class TelegramProbeProtocol(Protocol):
    # 测试 Telegram Bot API 连通性并可选发送测试消息
    async def test_connection(
        self,
        *,
        bot_token: str,
        allowed_chat_id: str = "",
        proxy_url: str = "",
        api_base: str = DEFAULT_TELEGRAM_API_BASE,
        send_test_message: bool = False,
    ) -> dict[str, object]: ...

    # 调用官方 getUpdates 自动识别最近一条私聊会话 ID
    async def detect_chat_id(
        self,
        *,
        bot_token: str,
        proxy_url: str = "",
        api_base: str = DEFAULT_TELEGRAM_API_BASE,
    ) -> dict[str, object]: ...


# 可注入的纯异步 Telegram 通道控制协议（兼容 Phase 4A-2 TelegramChannel 与内置兜底控制器）
@runtime_checkable
class TelegramControllerProtocol(Protocol):
    # 返回脱敏后的 Telegram 通道运行状态快照
    def status_snapshot(self) -> Mapping[str, object]: ...

    # 持久化并热应用新的 TelegramStoredConfig，返回更新后的脱敏状态快照
    async def reconfigure(self, cfg: TelegramStoredConfig) -> Mapping[str, object]: ...


# 解析绑定主机名（去括号、IP 字面量 RFC 5952 规范化与小写处理）并判断是否为 IPv6 字面量
def _parse_bind_host(host: str) -> tuple[str, bool]:
    clean = host.strip().strip("[]").lower()
    if not clean:
        return "", False
    try:
        ip = ipaddress.ip_address(clean)
        return str(ip), ip.version == 6
    except ValueError:
        return clean, False


# 判断绑定主机名是否仅限本机回环地址（127.0.0.0/8、localhost、::1）
def _is_loopback_host(host: str) -> bool:
    clean, _ = _parse_bind_host(host)
    if clean in {"127.0.0.1", "localhost", "::1"}:
        return True
    if not clean:
        return False
    try:
        return ipaddress.ip_address(clean).is_loopback
    except ValueError:
        return False


# 当绑定非回环地址时向 stderr 打印醒目安全警告，提示开启令牌或一次性登录鉴权
def _warn_if_non_loopback(host: str, stream: TextIO | None = None) -> bool:
    if _is_loopback_host(host):
        return False
    target = stream if stream is not None else sys.stderr
    print(
        f"[安全警告] 本地网页服务正在监听非回环地址 {host!r}，可能暴露到局域网或外部网络；"
        "请设置环境变量 MY_HELPER_WEB_TOKEN、传入 --auth-token 或启用 --require-auth 开启鉴权。",
        file=target,
    )
    return True


# 校验 TCP 端口号范围（1..65535，拒绝布尔值与越界端口）
def _validate_port(value: object, name: str) -> int:
    port = require_positive_int(value, name)
    if port > 65535:
        raise ValueError(f"{name} 必须在 1~65535 之间：{port}")
    return port


# 校验监听端口号（允许 0 表示由内核分配临时回环端口，拒绝布尔与越界）
def _validate_listen_port(value: object, name: str = "port") -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > 65535:
        raise ValueError(f"{name} 必须是 0~65535 之间的整数：{value!r}")
    return value


# 解析对外公开端口（优先显式参数，其次 MY_HELPER_PUBLIC_PORT；均未设置时按 fallback_port 返回）
def _resolve_public_port(explicit_port: int | None, *, fallback_port: int | None = None) -> int | None:
    if explicit_port is not None:
        return _validate_port(explicit_port, "--public-port")
    raw_env = os.getenv("MY_HELPER_PUBLIC_PORT", "").strip()
    if raw_env:
        try:
            parsed = int(raw_env)
        except ValueError as exc:
            raise ValueError(f"MY_HELPER_PUBLIC_PORT 必须是 1~65535 的整数：{raw_env!r}") from exc
        return _validate_port(parsed, "MY_HELPER_PUBLIC_PORT")
    if fallback_port is None:
        return None
    return _validate_port(fallback_port, "--port")


# 基于绑定地址、监听端口与可选对外映射端口构造允许的 Host 与同源 Origin 白名单
def _allowed_hosts_and_origins(
    host: str,
    port: int,
    *,
    extra_host: str | None = None,
    extra_ports: Sequence[int] = (),
) -> tuple[frozenset[str], frozenset[str]]:
    clean, is_ipv6 = _parse_bind_host(host)
    is_loopback = _is_loopback_host(host)

    formatted = f"[{clean}]" if is_ipv6 else clean
    if is_loopback:
        base_hosts = set(LOOPBACK_HOSTS)
        if clean not in {"127.0.0.1", "localhost", "::1"}:
            base_hosts.add(formatted)
    elif clean in {"", "0.0.0.0", "::"}:
        base_hosts = set(LOOPBACK_HOSTS)
        if formatted:
            base_hosts.add(formatted)
    else:
        base_hosts = {formatted}

    if extra_host:
        base_hosts.add(extra_host)

    ports = {port}
    for extra in extra_ports:
        if extra > 0:
            ports.add(extra)

    allowed_hosts: set[str] = set()
    allowed_origins: set[str] = set()
    for item in base_hosts:
        for item_port in ports:
            host_port = f"{item}:{item_port}"
            allowed_hosts.add(host_port)
            allowed_origins.add(f"http://{host_port}")
            if item_port == 80:
                allowed_hosts.add(item)
                allowed_origins.add(f"http://{item}")
    return frozenset(allowed_hosts), frozenset(allowed_origins)


# 从 ASGI scope["server"] 提取当前连接落地的本机 IP（供通配绑定放行本机局域网 Host/Origin）
def _socket_local_host_from_scope(scope: Scope) -> str | None:
    server = scope.get("server")
    if not isinstance(server, (tuple, list)) or not server:
        return None
    raw_host = str(server[0] or "").split("%", 1)[0].strip().strip("[]")
    if not raw_host:
        return None
    try:
        ip = ipaddress.ip_address(raw_host)
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        return f"[{ip}]" if ip.version == 6 else str(ip)
    except ValueError:
        return None


# 从 JSON 请求体读取可选字符串字段（拒绝非字符串类型）
def _opt_str(body: dict[str, object], key: str) -> str | None:
    if key not in body or body[key] is None:
        return None
    val = body[key]
    if not isinstance(val, str):
        raise ValueError(f"字段 {key} 必须是字符串。")
    return val


# 从 JSON 请求体读取可选布尔字段（拒绝非布尔类型）
def _opt_bool(body: dict[str, object], key: str) -> bool | None:
    if key not in body or body[key] is None:
        return None
    val = body[key]
    if not isinstance(val, bool):
        raise ValueError(f"字段 {key} 必须是布尔值。")
    return val


# 从 JSON 请求体读取可选整数字段（显式拒绝 bool）
def _opt_int(body: dict[str, object], key: str) -> int | None:
    if key not in body or body[key] is None:
        return None
    val = body[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"字段 {key} 必须是整数。")
    return val


# 从 JSON 请求体读取可选数字字段（显式拒绝 bool）
def _opt_float(body: dict[str, object], key: str) -> float | None:
    if key not in body or body[key] is None:
        return None
    val = body[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"字段 {key} 必须是数字。")
    return float(val)


# 将 /api/telegram/setup 请求体与既有持久化配置合并为单源校验的 TelegramStoredConfig
def _build_telegram_config_from_body(
    body: dict[str, object],
    saved: TelegramStoredConfig | None,
) -> TelegramStoredConfig:
    raw_token = _opt_str(body, "bot_token")
    raw_chat = _opt_str(body, "allowed_chat_id")
    chat_id = (raw_chat or "").strip() or (saved.allowed_chat_id if saved is not None else "")

    proxy_opt = (
        _opt_str(body, "proxy_url")
        if "proxy_url" in body and body["proxy_url"] is not None
        else None
    )
    raw_api_base = _opt_str(body, "api_base")
    token, proxy_url, api_base = resolve_telegram_connection_params(
        saved,
        bot_token=raw_token or "",
        proxy_url=proxy_opt,
        api_base=raw_api_base or "",
    )

    enabled_opt = _opt_bool(body, "enabled")
    poll_opt = _opt_int(body, "poll_timeout")
    sched_opt = _opt_float(body, "scheduler_interval")
    watch_opt = _opt_float(body, "watch_interval")
    wakes_opt = _opt_int(body, "watch_max_wakes")
    probes_opt = _opt_bool(body, "enable_watch_probes")

    if "daily_review_time" in body and body["daily_review_time"] is not None:
        review_opt = _opt_str(body, "daily_review_time")
        daily_review_time = review_opt if review_opt is not None else ""
    else:
        daily_review_time = saved.daily_review_time if saved is not None else DEFAULT_DAILY_REVIEW_TIME

    return TelegramStoredConfig(
        bot_token=token,
        allowed_chat_id=chat_id,
        proxy_url=proxy_url,
        api_base=api_base,
        enabled=enabled_opt if enabled_opt is not None else (saved.enabled if saved is not None else True),
        poll_timeout=poll_opt if poll_opt is not None else (saved.poll_timeout if saved is not None else 30),
        scheduler_interval=(
            sched_opt if sched_opt is not None else (saved.scheduler_interval if saved is not None else 5.0)
        ),
        watch_interval=(
            watch_opt
            if watch_opt is not None
            else (saved.watch_interval if saved is not None else DEFAULT_WATCH_INTERVAL_SECONDS)
        ),
        watch_max_wakes=(
            wakes_opt
            if wakes_opt is not None
            else (saved.watch_max_wakes if saved is not None else DEFAULT_MAX_WAKES_PER_DAY)
        ),
        daily_review_time=daily_review_time,
        enable_watch_probes=(
            probes_opt if probes_opt is not None else (saved.enable_watch_probes if saved is not None else False)
        ),
    )


# 构造未启用主动运行时时的只读 Telegram 默认状态字典
def _unavailable_telegram_status() -> dict[str, object]:
    return {
        "available": False,
        "state": "not_configured",
        "bot_username": "",
        "allowed_chat_id": "",
        "proxy_configured": False,
        "watch_interval": DEFAULT_WATCH_INTERVAL_SECONDS,
        "daily_review_time": DEFAULT_DAILY_REVIEW_TIME,
        "last_error": "",
        "config_redacted": None,
    }


# 从请求体中安全提取待脱敏字符串（忽略非字符串、过短串与 ollama 占位符，防误替常规提示文案）
def _extract_secret_for_redact(body: dict[str, object], key: str) -> str:
    raw_val = body.get(key)
    if not isinstance(raw_val, str):
        return ""
    clean = raw_val.strip()
    if len(clean) < 4 or clean.lower() == "ollama":
        return ""
    return clean


# 过滤并脱敏错误文本中的多个候选 Telegram 令牌、代理/接口凭据与总线活跃密钥
def _redact_error_with_tokens(
    message: str,
    *tokens: str,
    proxy_url: str = "",
    saved_proxy_url: str = "",
    api_base: str = "",
    saved_api_base: str = "",
    extra_redactor: Callable[[str], str] | None = None,
) -> str:
    safe = redact_telegram_secrets(message, proxy_url=proxy_url, api_base=api_base)
    if saved_proxy_url or saved_api_base:
        safe = redact_telegram_secrets(safe, proxy_url=saved_proxy_url, api_base=saved_api_base)
    for tok in tokens:
        clean = tok.strip()
        if clean:
            safe = redact_telegram_token(safe, clean)
    if extra_redactor is not None:
        safe = extra_redactor(safe)
    return safe


# 递归脱敏任意 JSON 返回值中的字符串（叠加候选 Telegram 令牌、代理/接口凭据与总线 SecretRedactor）
def _redact_value_with_tokens(
    value: object,
    *tokens: str,
    proxy_url: str = "",
    saved_proxy_url: str = "",
    api_base: str = "",
    saved_api_base: str = "",
    extra_redactor: Callable[[str], str] | None = None,
) -> object:
    if isinstance(value, str):
        return _redact_error_with_tokens(
            value,
            *tokens,
            proxy_url=proxy_url,
            saved_proxy_url=saved_proxy_url,
            api_base=api_base,
            saved_api_base=saved_api_base,
            extra_redactor=extra_redactor,
        )
    if isinstance(value, Mapping):
        return {
            str(k): _redact_value_with_tokens(
                v,
                *tokens,
                proxy_url=proxy_url,
                saved_proxy_url=saved_proxy_url,
                api_base=api_base,
                saved_api_base=saved_api_base,
                extra_redactor=extra_redactor,
            )
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [
            _redact_value_with_tokens(
                item,
                *tokens,
                proxy_url=proxy_url,
                saved_proxy_url=saved_proxy_url,
                api_base=api_base,
                saved_api_base=saved_api_base,
                extra_redactor=extra_redactor,
            )
            for item in value
        ]
    return value


# 校验聊天请求中的可选 uploads 附件相对路径列表并拼装为附带工作区说明的回合输入文本
def _compose_chat_input_with_attachments(
    app: AssistantApp,
    raw_message: str,
    raw_attachments: object,
) -> str:
    if raw_attachments is None:
        return raw_message
    if not isinstance(raw_attachments, list):
        raise ValueError("attachments 必须是字符串数组。")
    if len(raw_attachments) > MAX_OUTBOUND_FILES_PER_TURN:
        raise ValueError(f"单条消息最多附带 {MAX_OUTBOUND_FILES_PER_TURN} 个附件。")
    if not raw_attachments:
        return raw_message

    validated = []
    for entry in raw_attachments:
        if not isinstance(entry, str) or not entry.strip():
            raise ValueError("attachments 中的每一项必须是非空相对路径字符串。")
        validated.append(
            resolve_workspace_outbound_file(
                app.memory.workspace_dir,
                entry,
                max_bytes=MAX_ATTACHMENT_BYTES,
                data_root=app.data_root,
                require_uploads_prefix=True,
            )
        )
    return build_inbound_attachments_prompt(validated, raw_message)


# 内置纯异步 httpx Telegram 探针：直连官方 Bot API（禁用重定向、有界读体、全链路脱敏，零旧同步客户端依赖）
class _BuiltinHttpxTelegramProbe:
    # 初始化单次探测超时时间
    def __init__(self, *, timeout_seconds: float = 15.0) -> None:
        self._timeout = require_non_negative_float(timeout_seconds, "timeout_seconds") or 15.0

    # 执行一次有界 POST Bot API JSON 调用，拦截 3xx 重定向与超限响应体并全链路脱敏
    async def _post_api(
        self,
        *,
        bot_token: str,
        method: str,
        payload: dict[str, object],
        api_base: str,
        proxy_url: str,
    ) -> tuple[int, dict[str, object] | None, str]:
        clean_token = str(bot_token or "").strip()
        if not clean_token:
            raise ValueError("缺少 Telegram Bot Token。")
        clean_api = _validate_api_base(api_base or DEFAULT_TELEGRAM_API_BASE)
        clean_proxy = _validate_proxy_url(proxy_url)
        url = f"{clean_api}/bot{clean_token}/{method}"

        try:
            async with httpx.AsyncClient(
                proxy=clean_proxy or None,
                follow_redirects=False,
                timeout=self._timeout,
                trust_env=False,
            ) as client:
                async with client.stream("POST", url, json=payload) as resp:
                    status = resp.status_code
                    if 300 <= status < 400:
                        return status, None, f"Telegram API 返回意外重定向（HTTP {status}），已按安全策略拒绝跟随。"
                    limit = _MAX_TG_PROBE_JSON_BYTES if status == 200 else _MAX_TG_PROBE_ERR_BYTES
                    buf = bytearray()
                    async for chunk in resp.aiter_bytes():
                        if len(buf) + len(chunk) > limit:
                            if status == 200:
                                return status, None, "Telegram API 响应体积超出上限。"
                            buf.extend(chunk[: max(0, limit - len(buf))])
                            break
                        buf.extend(chunk)
        except httpx.HTTPError as exc:
            safe_err = redact_telegram_secrets(
                f"{type(exc).__name__}: {exc}",
                bot_token=clean_token,
                proxy_url=clean_proxy,
                api_base=clean_api,
            )
            return 0, None, safe_err

        raw_text = bytes(buf).decode("utf-8", errors="replace")
        try:
            decoded = json.loads(raw_text)
        except json.JSONDecodeError:
            safe_text = redact_telegram_secrets(
                raw_text[:300],
                bot_token=clean_token,
                proxy_url=clean_proxy,
                api_base=clean_api,
            )
            return status, None, f"Telegram API 返回非 JSON 响应（HTTP {status}）：{safe_text}"

        if not isinstance(decoded, dict):
            return status, None, f"Telegram API 响应根节点非 JSON 对象（HTTP {status}）。"
        return status, decoded, ""

    # 测试 Bot Token 连通性（getMe）并在配置 allowed_chat_id 时可选发送验证消息
    async def test_connection(
        self,
        *,
        bot_token: str,
        allowed_chat_id: str = "",
        proxy_url: str = "",
        api_base: str = DEFAULT_TELEGRAM_API_BASE,
        send_test_message: bool = False,
    ) -> dict[str, object]:
        clean_token = str(bot_token or "").strip()
        if not clean_token:
            raise ValueError("请填写 Telegram Bot Token。")
        clean_chat = str(allowed_chat_id or "").strip()
        if send_test_message and (not clean_chat or not _NUMERIC_CHAT_ID_RE.fullmatch(clean_chat)):
            raise ValueError("发送测试消息时必须填写纯数字 allowed_chat_id。")

        status, data, err = await self._post_api(
            bot_token=clean_token,
            method="getMe",
            payload={},
            api_base=api_base,
            proxy_url=proxy_url,
        )
        if err or data is None or status != 200 or not data.get("ok"):
            desc = ""
            if isinstance(data, dict):
                desc = str(data.get("description") or "")
            raw_msg = err or desc or f"HTTP {status}"
            safe_err = redact_telegram_secrets(
                raw_msg,
                bot_token=clean_token,
                proxy_url=proxy_url,
                api_base=api_base,
            )
            return {"ok": False, "error": f"Telegram 连通测试失败：{safe_err}"}

        result_obj = data.get("result")
        if not isinstance(result_obj, dict):
            return {"ok": False, "error": "Telegram getMe 返回数据结构异常。"}
        bot_id = result_obj.get("id")
        bot_username = str(result_obj.get("username") or "")

        sent = False
        if send_test_message and clean_chat:
            s_status, s_data, s_err = await self._post_api(
                bot_token=clean_token,
                method="sendMessage",
                payload={"chat_id": int(clean_chat), "text": "My Helper 连接测试成功。"},
                api_base=api_base,
                proxy_url=proxy_url,
            )
            if s_err or s_data is None or s_status != 200 or not s_data.get("ok"):
                s_desc = str(s_data.get("description") or "") if isinstance(s_data, dict) else ""
                safe_send_err = redact_telegram_secrets(
                    s_err or s_desc or f"HTTP {s_status}",
                    bot_token=clean_token,
                    proxy_url=proxy_url,
                    api_base=api_base,
                )
                return {
                    "ok": False,
                    "bot_id": bot_id,
                    "bot_username": bot_username,
                    "test_message_sent": False,
                    "error": f"Bot 验证成功，但发送测试消息失败：{safe_send_err}",
                }
            sent = True

        return {
            "ok": True,
            "bot_id": bot_id,
            "bot_username": bot_username,
            "test_message_sent": sent,
        }

    # 通过官方 getUpdates 探测最近私聊消息并提取 chat_id（安全容错 409、空列表与畸形结构）
    async def detect_chat_id(
        self,
        *,
        bot_token: str,
        proxy_url: str = "",
        api_base: str = DEFAULT_TELEGRAM_API_BASE,
    ) -> dict[str, object]:
        clean_token = str(bot_token or "").strip()
        if not clean_token:
            raise ValueError("请先填写 Telegram Bot Token。")

        status, data, err = await self._post_api(
            bot_token=clean_token,
            method="getUpdates",
            payload={"limit": 20, "timeout": 0},
            api_base=api_base,
            proxy_url=proxy_url,
        )
        if status == 409:
            return {
                "ok": False,
                "error": "检测到 409 冲突：已有其他 Telegram 轮询实例或 Webhook 在运行，请先暂停后再自动获取。",
            }
        if err or data is None or status != 200 or not data.get("ok"):
            desc = str(data.get("description") or "") if isinstance(data, dict) else ""
            safe_err = redact_telegram_secrets(
                err or desc or f"HTTP {status}",
                bot_token=clean_token,
                proxy_url=proxy_url,
                api_base=api_base,
            )
            return {"ok": False, "error": f"获取 Telegram 更新失败：{safe_err}"}

        updates = data.get("result")
        if not isinstance(updates, list):
            return {"ok": False, "error": "Telegram getUpdates 返回数据格式异常。"}
        if not updates:
            return {
                "ok": False,
                "error": "未检测到最近消息：请先在 Telegram 打开你的机器人点 Start 并随便发一句 hi，然后再试。",
            }

        best_chat: dict[str, object] | None = None
        for upd in reversed(updates):
            if not isinstance(upd, dict):
                continue
            msg = upd.get("message") or upd.get("edited_message")
            if not isinstance(msg, dict):
                continue
            chat = msg.get("chat")
            if not isinstance(chat, dict):
                continue
            raw_id = chat.get("id")
            if isinstance(raw_id, bool) or not isinstance(raw_id, int):
                continue
            if chat.get("type") == "private":
                best_chat = chat
                break
            if best_chat is None:
                best_chat = chat

        if best_chat is None:
            return {
                "ok": False,
                "error": "最近的更新中未找到有效会话 ID，请先在 Telegram 私聊机器人点 Start 后重试。",
            }

        first = str(best_chat.get("first_name") or "").strip()
        last = str(best_chat.get("last_name") or "").strip()
        title = str(best_chat.get("title") or "").strip()
        username = str(best_chat.get("username") or "").strip()
        chat_name = " ".join(p for p in (first, last) if p) or title or (f"@{username}" if username else "")
        return {
            "ok": True,
            "chat_id": str(best_chat["id"]),
            "chat_name": chat_name,
            "username": username,
        }


# 内置纯异步 Telegram 配置状态控制器（在未单独注入 TelegramChannel 时承接 /api/telegram/* 配置落盘与非阻塞启动探测）
class _BuiltinTelegramConfigController:
    # 绑定配置文件路径、运行时事件总线、异步探针与日志流
    def __init__(
        self,
        *,
        config_path: Path,
        runtime: AssistantRuntime,
        probe: TelegramProbeProtocol,
        log_stream: TextIO | None = None,
    ) -> None:
        self.config_path = config_path
        self._runtime = runtime
        self._probe = probe
        self._log_stream = log_stream if log_stream is not None else sys.stderr
        self._state: ChannelState = "not_configured"
        self._bot_username: str = ""
        self._last_error: str = ""
        self._config: TelegramStoredConfig | None = None
        self._boot_task: asyncio.Task[None] | None = None
        self._lock = asyncio.Lock()
        self._closed: bool = False
        self._unregister_redactor: Callable[[], None] = self._runtime.bus.redactor.register_supplier(
            lambda: self._config.secret_values() if self._config is not None else ()
        )

    # 返回当前脱敏后的 Telegram 状态快照（与前端表单和状态灯契约 100% 对齐）
    def status_snapshot(self) -> dict[str, object]:
        cfg = self._config
        return {
            "state": self._state,
            "bot_username": self._bot_username,
            "allowed_chat_id": cfg.allowed_chat_id if cfg is not None else "",
            "proxy_configured": bool(cfg and cfg.proxy_url),
            "watch_interval": cfg.watch_interval if cfg is not None else DEFAULT_WATCH_INTERVAL_SECONDS,
            "daily_review_time": cfg.daily_review_time if cfg is not None else DEFAULT_DAILY_REVIEW_TIME,
            "last_error": self._last_error,
            "config_redacted": cfg.redacted_dict() if cfg is not None else None,
        }

    # 非阻塞加载已存 telegram.json 并在启用时后台验证连通性（绝不阻塞 Web 服务端口监听与健康检查）
    def start_nonblocking_boot(self) -> None:
        if self._boot_task is not None and not self._boot_task.done():
            return
        self._boot_task = asyncio.create_task(
            self._boot_from_saved(),
            name="web-telegram-nonblocking-boot",
        )

    # 异步执行配置读取与可选 getMe 连通性校验，损坏配置脱敏写入 stderr 并标为 error 绝不崩溃
    async def _boot_from_saved(self) -> None:
        try:
            saved = load_telegram_config(self.config_path)
        except ValueError as exc:
            safe_err = self._runtime.bus.redactor.redact_text(redact_telegram_token(str(exc)))
            self._state = "error"
            self._last_error = safe_err
            self._log_stream.write(
                f"[proactive] 已存 Telegram 配置异常，将在网页设置页展示错误：{safe_err}\n"
            )
            self._log_stream.flush()
            await self._publish_status()
            return

        if saved is None:
            self._state = "not_configured"
            self._last_error = ""
            return

        self._config = saved
        if not saved.enabled:
            self._state = "not_configured" if (not saved.bot_token and not saved.allowed_chat_id) else "disabled"
            self._last_error = ""
            await self._publish_status()
            return

        self._state = "starting"
        self._last_error = ""
        await self._publish_status()
        try:
            probe_res = await self._probe.test_connection(
                bot_token=saved.bot_token,
                allowed_chat_id=saved.allowed_chat_id,
                proxy_url=saved.proxy_url,
                api_base=saved.api_base,
                send_test_message=False,
            )
        except asyncio.CancelledError:
            return
        except Exception as exc:  # noqa: BLE001
            safe_err = redact_telegram_secrets(
                f"{type(exc).__name__}: {exc}",
                bot_token=saved.bot_token,
                proxy_url=saved.proxy_url,
                api_base=saved.api_base,
            )
            self._state = "error"
            self._last_error = safe_err
            await self._publish_status()
            return

        if self._closed:
            return
        if probe_res.get("ok"):
            self._state = "running"
            self._bot_username = str(probe_res.get("bot_username") or "")
            self._last_error = ""
        else:
            self._state = "error"
            self._last_error = str(probe_res.get("error") or "Telegram 连接失败")
        await self._publish_status()

    # 持久化新配置并立刻应用状态（加异步锁防并发 POST /api/telegram/setup 竞态裂脑，停机后抛 RuntimeError 触发 503）
    async def reconfigure(self, cfg: TelegramStoredConfig) -> Mapping[str, object]:
        async with self._lock:
            if self._closed or self._runtime.bus.closed:
                raise RuntimeError("主动运行时已关闭，无法应用新的 Telegram 配置。")
            if self._boot_task is not None and not self._boot_task.done():
                self._boot_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await self._boot_task
            save_telegram_config(self.config_path, cfg)
            self._config = cfg
            if not cfg.enabled:
                self._state = "not_configured" if (not cfg.bot_token and not cfg.allowed_chat_id) else "disabled"
                self._last_error = ""
                await self._publish_status()
                return self.status_snapshot()

            probe_res = await self._probe.test_connection(
                bot_token=cfg.bot_token,
                allowed_chat_id=cfg.allowed_chat_id,
                proxy_url=cfg.proxy_url,
                api_base=cfg.api_base,
                send_test_message=False,
            )
            if self._closed:
                return self.status_snapshot()
            if probe_res.get("ok"):
                self._state = "running"
                self._bot_username = str(probe_res.get("bot_username") or "")
                self._last_error = ""
            else:
                self._state = "error"
                self._last_error = str(probe_res.get("error") or "Telegram 启动失败")
            await self._publish_status()
            return self.status_snapshot()

    # 向总线广播脱敏后的通道状态变化事件
    async def _publish_status(self) -> None:
        if self._runtime.bus.closed:
            return
        await self._runtime.bus.publish(
            ChannelStatusChanged(
                channel_id="telegram",
                state=self._state,
                summary=self.status_snapshot(),
                last_error=self._last_error,
            )
        )

    # 取消在途启动探测任务、注销动态脱敏供应器并标记控制器关闭（绝不阻塞停机路径）
    async def aclose(self) -> None:
        self._closed = True
        self._unregister_redactor()
        if self._boot_task is not None and not self._boot_task.done():
            self._boot_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._boot_task


# 禁用 Uvicorn 内部信号接管与退出重放，统一由 AssistantRuntime 持有单循环 SIGINT/SIGTERM 生命周期
class _EmbeddedUvicornServer(uvicorn.Server):
    # 初始化启动就绪事件供 WebChannel.start 确定性等待端口监听就绪（零轮询 sleep）
    def __init__(self, config: uvicorn.Config) -> None:
        super().__init__(config)
        self.started_event = asyncio.Event()

    # 空信号捕获上下文：绝不覆盖事件循环原生 add_signal_handler
    @contextlib.contextmanager
    def capture_signals(self) -> Iterator[None]:
        yield

    # 完成底层套接字监听启动后立刻置位 started_event
    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        await super().startup(sockets=sockets)
        self.started_event.set()


# 保证断连或取消时确定性调用 body_iterator.aclose() 的 Starlette 流式响应子类（防止 SSE 槽位或文件句柄泄漏）
class _ClosingStreamingResponse(StreamingResponse):
    # 在 stream_response 退出或被取消时强制关闭异步生成器
    async def stream_response(self, send: Send) -> None:
        aclose_fn = getattr(self.body_iterator, "aclose", None)
        try:
            await super().stream_response(send)
        finally:
            if callable(aclose_fn):
                with contextlib.suppress(BaseException):
                    await aclose_fn()


# 将单帧 SSE 事件格式化为 UTF-8 字节块（支持具名 event: 字段与紧凑无转义 JSON）
def _format_sse_frame(payload: Mapping[str, object], *, event_name: str = "") -> bytes:
    data_str = json.dumps(payload, ensure_ascii=False)
    if event_name:
        return f"event: {event_name}\ndata: {data_str}\n\n".encode("utf-8")
    return f"data: {data_str}\n\n".encode("utf-8")


# 绑定非阻塞 IPv4/IPv6 TCP 监听套接字（支持 port=0 临时端口分配与 SO_REUSEADDR）
def _bind_listen_socket(host: str, port: int) -> socket.socket:
    clean_host, is_ipv6 = _parse_bind_host(host)
    bind_host = clean_host or host.strip() or "127.0.0.1"
    family = socket.AF_INET6 if is_ipv6 else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((bind_host, port))
        sock.listen(128)
        sock.setblocking(False)
    except BaseException:
        sock.close()
        raise
    return sock


# 将 EventBus 广播事件映射为 /api/events 语义事件名与双闸门脱敏后的 JSON 字典
def _build_live_sse_payload(
    runtime: AssistantRuntime,
    event: BaseEvent,
) -> tuple[str, dict[str, object]]:
    sanitized = runtime.sanitize_event_for_broadcast(event)
    if isinstance(event, StateChanged):
        if event.scope == "messages":
            ev_name = "proactive_message" if str(event.detail).startswith("proactive:") else "chat_updated"
        elif event.scope == "sessions":
            ev_name = "chat_updated"
        elif event.scope == "jobs":
            ev_name = "jobs_updated"
        elif event.scope == "watch":
            ev_name = "watch_updated"
        elif event.scope == "models":
            ev_name = "model_changed"
        elif event.scope == "memory":
            ev_name = "memory_updated"
        elif event.scope == "channels":
            ev_name = "channel_status_changed"
        elif event.scope == "tasks":
            ev_name = "background_task_done"
        else:
            ev_name = "state_changed"
    elif isinstance(event, ChannelStatusChanged):
        ev_name = "channel_status_changed"
    elif isinstance(event, BackgroundTaskCompleted):
        ev_name = "background_task_done"
    else:
        ev_name = "state_changed"
    sanitized["event"] = ev_name
    return ev_name, sanitized


# 将单个回合总线事件转换为 /api/chat/stream SSE 帧（返回 (可选 event 名, 载荷字典, 是否终态)）
def _turn_event_to_sse(
    event: BaseEvent,
    *,
    redactor: Callable[[str], str],
) -> tuple[str, dict[str, object], bool] | None:
    if isinstance(event, ThinkingDelta):
        if not event.text:
            return None
        return "", {"type": "thinking_delta", "text": event.text}, False
    if isinstance(event, ToolStart):
        return (
            "",
            {
                "type": "tool_start",
                "tool": event.tool,
                "label": event.label,
                "arguments": event.arguments,
                "call_id": event.call_id,
            },
            False,
        )
    if isinstance(event, ToolUpdate):
        return (
            "tool_execution_update",
            {
                "type": "tool_execution_update",
                "tool": event.tool,
                "label": event.label,
                "call_id": event.call_id,
                "chunk": event.chunk,
                "stream": event.stream,
            },
            False,
        )
    if isinstance(event, StreamDelta):
        if not event.text:
            return None
        return "", {"type": "text_delta", "text": event.text}, False
    if isinstance(event, ToolStep):
        frame: dict[str, object] = {
            "type": "tool_step",
            "tool": event.tool,
            "label": event.label,
            "arguments": event.arguments,
            "observation": event.observation,
            "call_id": event.call_id,
            "duration_ms": event.duration_ms,
            "is_error": event.is_error,
        }
        if event.details is not None:
            frame["details"] = dict(event.details)
        return "", frame, False
    if isinstance(event, TurnFinished):
        done_frame: dict[str, object] = {
            "type": "done",
            "reply": event.reply,
            "thinking": event.thinking,
            "chat_id": event.chat_id,
            "message_id": event.message_id,
            "tool_calls": [dict(tc) for tc in event.tool_calls],
            "files": [item.to_dict() for item in event.files],
            "cache": dict(event.cache),
            "consolidation_scheduled": event.consolidation_scheduled,
            "compaction_scheduled": event.compaction_scheduled,
        }
        if event.budget_exceeded:
            done_frame["budget_exceeded"] = event.budget_exceeded
        if event.telemetry:
            done_frame["telemetry"] = dict(event.telemetry)
        return "", done_frame, True
    if isinstance(event, TurnError):
        safe_err = redactor(event.error)
        if event.aborted:
            return (
                "",
                {
                    "type": "aborted",
                    "reason": safe_err or "请求已取消",
                    "chat_id": event.chat_id,
                },
                True,
            )
        err_msg = safe_err if safe_err.startswith("对话执行失败：") else f"对话执行失败：{safe_err}"
        return "", {"type": "error", "error": err_msg}, True
    return None


# 纯 ASGI 安全边界与响应头中间件：全路径零缓冲执行 Host/Origin/Sec-Fetch-Site/Auth 故障关闭门禁并附加防劫持响应头
class _SecurityBoundaryASGI:
    # 绑定底层 Starlette ASGI 应用与所属 WebChannel 实例
    def __init__(self, inner: ASGIApp, channel: WebChannel) -> None:
        self._inner = inner
        self._channel = channel

    # 拦截每个 HTTP 请求执行统一安全门禁，并为下游响应补齐防嗅探/防点击劫持安全头
    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._inner(scope, receive, send)
            return

        request = Request(scope, receive=receive)
        path = request.url.path
        method = request.method.upper()
        is_static_shell = method == "GET" and path in {"/", "/index.html"}
        is_unauth_get = method == "GET" and path in {"/api/auth/status", "/api/health"}
        is_unauth_post = method == "POST" and path in {"/api/auth/ticket", "/api/auth/logout"}
        is_api = path == "/api" or path.startswith("/api/")

        denied = self._channel._check_request_boundary(
            request,
            check_origin=is_api,
            check_auth=not (is_static_shell or is_unauth_get or is_unauth_post),
        )
        if denied is not None:
            await denied(scope, receive, send)
            return

        # 包装 ASGI send，确保所有正常或异常响应均携带防嗅探与防点击劫持响应头
        async def _send_with_security_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                raw_headers = list(message.get("headers", ()))
                present = {k.lower() for k, _ in raw_headers}
                if b"x-content-type-options" not in present:
                    raw_headers.append((b"x-content-type-options", b"nosniff"))
                if b"x-frame-options" not in present:
                    raw_headers.append((b"x-frame-options", b"DENY"))
                if b"content-security-policy" not in present:
                    raw_headers.append((b"content-security-policy", b"frame-ancestors 'none'"))
                message = {**message, "headers": raw_headers}
            await send(message)

        await self._inner(scope, receive, _send_with_security_headers)


# 单线程全异步 Starlette + Uvicorn 网页通道适配器（实现 ChannelAdapter，零线程与零死锁优雅停机）
class WebChannel:
    channel_id: str = "web"
    chat_prefixes: tuple[str, ...] = WEB_CHAT_PREFIXES
    mirrors_proactive_to_peers: bool = True
    receives_proactive_mirror: bool = False
    is_opaque: bool = False

    # 绑定 AssistantRuntime、网络监听地址、鉴权存储、可选 Telegram 控制器/探针与 SSE 心跳周期
    def __init__(
        self,
        runtime: AssistantRuntime,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        auth_token: str | None = None,
        auth_store: WebAuthStore | None = None,
        public_port: int | None = None,
        proactive_enabled: bool = False,
        telegram_controller: TelegramControllerProtocol | None = None,
        telegram_probe: TelegramProbeProtocol | None = None,
        telegram_config_path: Path | None = None,
        ui_html_path: Path | None = None,
        sse_heartbeat_seconds: float = DEFAULT_SSE_HEARTBEAT_SECONDS,
        serve_http: bool = True,
        log_stream: TextIO | None = None,
    ) -> None:
        self._runtime = runtime
        self._app: AssistantApp = runtime.app
        self._host = str(host or "127.0.0.1").strip() or "127.0.0.1"
        self._port = _validate_listen_port(port, "port")
        clean_bind_host, self._is_ipv6 = _parse_bind_host(self._host)
        self._clean_bind_host = clean_bind_host
        self._is_wildcard_bind = clean_bind_host in {"", "0.0.0.0", "::"}
        self._effective_token = (
            auth_token if auth_token is not None else os.getenv("MY_HELPER_WEB_TOKEN", "")
        ).strip()
        self._auth_store = auth_store
        self._auth_required = bool(self._effective_token) or auth_store is not None
        self._extra_ports: tuple[int, ...] = (
            (_validate_port(public_port, "public_port"),) if public_port is not None else ()
        )
        self._proactive_enabled = bool(proactive_enabled or telegram_controller is not None)
        self._telegram_controller = telegram_controller
        self._telegram_probe: TelegramProbeProtocol = (
            telegram_probe if telegram_probe is not None else _BuiltinHttpxTelegramProbe()
        )
        if telegram_config_path is not None:
            self._telegram_config_path = Path(telegram_config_path)
        else:
            cfg_base = (
                self._app.user_config_dir
                if self._app.user_config_dir is not None
                else (self._app.data_root / "config")
            )
            self._telegram_config_path = cfg_base / "telegram.json"
        self._builtin_tg_controller: _BuiltinTelegramConfigController | None = None
        self._ui_html_path = Path(ui_html_path) if ui_html_path is not None else DEFAULT_UI_HTML_PATH
        self._ui_html: str = self._ui_html_path.read_text(encoding="utf-8")
        heartbeat = require_non_negative_float(sse_heartbeat_seconds, "sse_heartbeat_seconds")
        if heartbeat <= 0.0:
            raise ValueError("sse_heartbeat_seconds 必须大于 0。")
        self._sse_heartbeat_seconds = heartbeat
        self._serve_http = bool(serve_http)
        self._log_stream = log_stream if log_stream is not None else sys.stderr

        self.capabilities = ChannelCapabilities(
            chat_prefixes=self.chat_prefixes,
            mirrors_proactive_to_peers=True,
            receives_proactive_mirror=False,
            default_chat_id="web",
            supports_attachments=True,
            supports_streaming=True,
        )

        self._bus: EventBus | None = None
        self._registry: ChannelRegistry | None = None
        self._state: ChannelState = "stopped"
        self._bound_port: int | None = None
        self._socket: socket.socket | None = None
        self._server: _EmbeddedUvicornServer | None = None
        self._serve_task: asyncio.Task[None] | None = None
        self._lifecycle_lock = asyncio.Lock()
        self._shutdown_event = asyncio.Event()
        self._active_streams: set[EventStream] = set()
        self._abort_tasks: set[asyncio.Task[None]] = set()
        self._delivered_count: int = 0
        self._asgi_app: ASGIApp = self._build_asgi_app()

    # 暴露可直接挂接 httpx.ASGITransport 或 Uvicorn 的完整 ASGI 应用
    @property
    def asgi_app(self) -> ASGIApp:
        return self._asgi_app

    # 返回实际监听端口号（支持 port=0 动态绑定后的真实端口查询）
    @property
    def bound_port(self) -> int:
        if self._bound_port is not None:
            return self._bound_port
        return self._port

    # 返回外部客户端可访问的回环或绑定基地址
    @property
    def base_url(self) -> str:
        url_host = (
            f"[{self._clean_bind_host}]"
            if self._is_ipv6
            else (self._clean_bind_host or self._host)
        )
        return f"http://{url_host}:{self.bound_port}"

    # 返回当前是否启用鉴权门禁
    @property
    def auth_required(self) -> bool:
        return self._auth_required

    # 判断指定会话是否属于网页本地主控命名空间（与 _handle_sessions 共享 self.chat_prefixes 单源定义）
    def owns(self, chat_id: str) -> bool:
        return matches_chat_namespace(chat_id, self.chat_prefixes)

    # 判断网页通道当前是否处于运行就绪状态
    def is_ready(self) -> bool:
        return self._state == "running" and not self._shutdown_event.is_set()

    # 导出脱敏后的网页通道运行态快照
    def status_snapshot(self) -> Mapping[str, object]:
        return {
            "state": self._state,
            "host": self._host,
            "port": self.bound_port,
            "auth_required": self._auth_required,
            "active_sse_streams": len(self._active_streams),
            "delivered_count": self._delivered_count,
        }

    # 接收发往本地网页会话的出站消息（实时内容已由 EventBus 推送，此处严格核验归属并更新计数）
    async def deliver(self, event: OutboundMessage) -> None:
        if not self.owns(event.chat_id):
            raise ValueError(f"WebChannel 拒绝投递非本地会话：{event.chat_id!r}")
        self._delivered_count += 1

    # 在共享单线程 asyncio 循环上启动 Uvicorn HTTP/SSE 服务并广播通道就绪事件（加生命周期锁防并发双启僵尸任务）
    async def start(self, bus: EventBus, registry: ChannelRegistry) -> None:
        async with self._lifecycle_lock:
            if self._state == "running":
                return
            self._bus = bus
            self._registry = registry
            self._shutdown_event.clear()

            if self._serve_http:
                sock = _bind_listen_socket(self._host, self._port)
                self._socket = sock
                self._bound_port = int(sock.getsockname()[1])
                config = uvicorn.Config(
                    app=self._asgi_app,
                    host=self._clean_bind_host or self._host,
                    port=self._bound_port,
                    lifespan="off",
                    log_config=None,
                    access_log=False,
                    timeout_graceful_shutdown=2.0,
                )
                server = _EmbeddedUvicornServer(config)
                self._server = server
                serve_task = asyncio.create_task(
                    server.serve(sockets=[sock]),
                    name=f"web-channel-uvicorn:{self._bound_port}",
                )
                self._serve_task = serve_task
                started_waiter = asyncio.create_task(server.started_event.wait(), name="web-uvicorn-ready")
                try:
                    done, pending = await asyncio.wait(
                        (started_waiter, serve_task),
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for task in pending:
                        if task is started_waiter:
                            task.cancel()
                            with contextlib.suppress(asyncio.CancelledError):
                                await task
                    if serve_task in done:
                        exc = serve_task.exception()
                        if exc is not None:
                            raise exc
                        raise RuntimeError("Uvicorn 服务在完成监听启动前意外退出。")
                except BaseException:
                    self._shutdown_event.set()
                    server.should_exit = True
                    if not serve_task.done():
                        serve_task.cancel()
                    with contextlib.suppress(BaseException):
                        await serve_task
                    with contextlib.suppress(OSError):
                        sock.close()
                    self._socket = None
                    self._server = None
                    self._serve_task = None
                    self._bound_port = None
                    raise

            if (
                self._proactive_enabled
                and self._telegram_controller is None
                and self._runtime.channels.get("telegram") is None
            ):
                if self._builtin_tg_controller is None:
                    self._builtin_tg_controller = _BuiltinTelegramConfigController(
                        config_path=self._telegram_config_path,
                        runtime=self._runtime,
                        probe=self._telegram_probe,
                        log_stream=self._log_stream,
                    )
                self._builtin_tg_controller.start_nonblocking_boot()

            self._state = "running"
            if not bus.closed:
                await bus.publish(
                    ChannelStatusChanged(
                        channel_id=self.channel_id,
                        state="running",
                        summary=self.status_snapshot(),
                    )
                )

    # 零死锁幂等优雅停机（Trap #2）：先置位 _shutdown_event 并关闭全部 SSE 流，再在生命周期锁内退出 Uvicorn 并排空任务
    async def stop(self) -> None:
        self._shutdown_event.set()
        for stream in list(self._active_streams):
            stream.close()
        self._active_streams.clear()

        async with self._lifecycle_lock:
            if self._builtin_tg_controller is not None:
                await self._builtin_tg_controller.aclose()

            server = self._server
            serve_task = self._serve_task
            if server is not None:
                server.should_exit = True
            if serve_task is not None:
                try:
                    await asyncio.wait_for(serve_task, timeout=3.0)
                except TimeoutError:
                    if server is not None:
                        server.force_exit = True
                    serve_task.cancel()
                    with contextlib.suppress(BaseException):
                        await serve_task
                except BaseException:
                    pass
            self._server = None
            self._serve_task = None
            if self._socket is not None:
                with contextlib.suppress(OSError):
                    self._socket.close()
                self._socket = None

            if self._abort_tasks:
                done, pending = await asyncio.wait(list(self._abort_tasks), timeout=1.0)
                for task in pending:
                    task.cancel()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)
                for task in done:
                    with contextlib.suppress(BaseException):
                        task.result()
                self._abort_tasks.clear()

            was_running = self._state == "running"
            self._state = "stopped"
            if was_running and self._bus is not None and not self._bus.closed:
                await self._bus.publish(
                    ChannelStatusChanged(
                        channel_id=self.channel_id,
                        state="stopped",
                        summary=self.status_snapshot(),
                    )
                )

    # 构造带统一 Cache-Control 与可选额外响应头的 UTF-8 JSON 响应
    @staticmethod
    def _json_response(
        status_code: int,
        payload: Mapping[str, object],
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> JSONResponse:
        headers: dict[str, str] = {"Cache-Control": "no-store"}
        if extra_headers:
            headers.update(extra_headers)
        return JSONResponse(content=dict(payload), status_code=status_code, headers=headers)

    # 确定当前请求用于 Host/Origin 白名单计算的逻辑监听端口（兼容 Uvicorn 与 ASGITransport）
    def _effective_listen_port(self, request: Request) -> int:
        if self._bound_port is not None and self._bound_port > 0:
            return self._bound_port
        server = request.scope.get("server")
        if isinstance(server, (tuple, list)) and len(server) >= 2:
            raw_port = server[1]
            if isinstance(raw_port, int) and not isinstance(raw_port, bool) and raw_port > 0:
                return raw_port
        return self._port if self._port > 0 else 80

    # 判断当前请求是否已通过 HttpOnly 会话 Cookie 或 Bearer Token 鉴权
    def _is_authenticated(self, request: Request) -> bool:
        if not self._auth_required:
            return True
        auth_headers = request.headers.getlist("authorization")
        if len(auth_headers) == 1:
            if self._auth_store is not None:
                if self._auth_store.verify_bearer(auth_headers[0], extra_token=self._effective_token):
                    return True
            elif verify_bearer_header(auth_headers[0], (self._effective_token,)):
                return True
        if self._auth_store is not None:
            cookie_values = request.headers.getlist("cookie")
            if self._auth_store.verify_session_cookie("; ".join(cookie_values)):
                return True
        return False

    # 故障关闭校验 Host、Sec-Fetch-Site、Origin 与可选鉴权状态；放行返回 None，拦截返回对应错误 Response
    def _check_request_boundary(
        self,
        request: Request,
        *,
        check_origin: bool,
        check_auth: bool,
    ) -> Response | None:
        sock_host = _socket_local_host_from_scope(request.scope) if self._is_wildcard_bind else None
        allowed_hosts, allowed_origins = _allowed_hosts_and_origins(
            self._host,
            self._effective_listen_port(request),
            extra_host=sock_host,
            extra_ports=self._extra_ports,
        )

        host_headers = request.headers.getlist("host")
        if len(host_headers) != 1 or host_headers[0].strip().lower() not in allowed_hosts:
            return self._json_response(403, {"error": "非法的 Host 请求头。"})

        if check_origin:
            sec_fetch_sites = [v.strip().lower() for v in request.headers.getlist("sec-fetch-site")]
            if len(sec_fetch_sites) > 1 or (
                sec_fetch_sites and sec_fetch_sites[0] not in ALLOWED_SEC_FETCH_SITES
            ):
                return self._json_response(403, {"error": "禁止跨站访问本地接口。"})

            origin_headers = request.headers.getlist("origin")
            if len(origin_headers) > 1:
                return self._json_response(403, {"error": "非法的 Origin 请求头。"})
            if origin_headers and origin_headers[0].strip().lower() not in allowed_origins:
                return self._json_response(403, {"error": "禁止跨源访问本地接口。"})

        if check_auth and self._auth_required:
            try:
                ok = self._is_authenticated(request)
            except ValueError as exc:
                safe_err = self._runtime.bus.redactor.redact_text(str(exc))
                return self._json_response(500, {"error": f"鉴权存储异常：{safe_err}"})
            if not ok:
                return self._json_response(
                    401,
                    {"error": "未授权访问，请通过登录链接登录或提供有效的 Bearer Token。"},
                    extra_headers={"WWW-Authenticate": "Bearer"},
                )
        return None

    # 校验唯一且无逗号折叠的 application/json Content-Type，并有界读取解析 JSON 对象请求体
    async def _read_json_body(self, request: Request) -> dict[str, object]:
        ct_headers = request.headers.getlist("content-type")
        if len(ct_headers) != 1 or "," in ct_headers[0]:
            raise _UnsupportedMediaTypeError("Content-Type 必须为 application/json。")
        media_type = ct_headers[0].split(";", 1)[0].strip().lower()
        if media_type != "application/json":
            raise _UnsupportedMediaTypeError("Content-Type 必须为 application/json。")

        cl_headers = request.headers.getlist("content-length")
        if len(cl_headers) > 1:
            raise ValueError("存在重复的 Content-Length 请求头。")
        if len(cl_headers) == 1:
            raw_cl = cl_headers[0].strip()
            try:
                declared_len = int(raw_cl)
            except ValueError as exc:
                raise ValueError("无效的 Content-Length。") from exc
            if declared_len < 0 or declared_len > MAX_REQUEST_BYTES:
                raise ValueError("请求体大小超出限制。")

        buf = bytearray()
        try:
            async for chunk in request.stream():
                if not chunk:
                    continue
                if len(buf) + len(chunk) > MAX_REQUEST_BYTES:
                    raise ValueError("请求体大小超出限制。")
                buf.extend(chunk)
        except ClientDisconnect as exc:
            raise ValueError("请求体传输中断。") from exc

        raw = bytes(buf) if buf else b"{}"
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("请求体必须是 JSON 对象。")
        return parsed

    # 在取消上下文外安全投递 TurnAbortRequested，确保客户端断连时仍能精准唤醒邮箱取消对应回合
    def _schedule_abort_event(self, event: TurnAbortRequested) -> None:
        if self._runtime.bus.closed:
            self._runtime.mailboxes.abort(
                event.chat_id,
                reason=event.reason,
                clear_pending=event.clear_pending,
                target_correlation_id=event.target_correlation_id,
            )
            return
        task = asyncio.create_task(
            self._runtime.bus.publish(event),
            name=f"web-abort:{event.chat_id}",
        )
        self._abort_tasks.add(task)
        task.add_done_callback(self._abort_tasks.discard)

    # 动态解析当前生效的 Telegram 通道控制器（优先注入控制器 -> 注册表 telegram 通道 -> 懒创建内置兜底控制器）
    def _resolve_telegram_controller(self) -> TelegramControllerProtocol | None:
        if self._telegram_controller is not None:
            return self._telegram_controller
        registered = self._runtime.channels.get("telegram")
        if registered is not None and isinstance(registered, TelegramControllerProtocol):
            return registered
        if self._proactive_enabled:
            if self._builtin_tg_controller is None:
                self._builtin_tg_controller = _BuiltinTelegramConfigController(
                    config_path=self._telegram_config_path,
                    runtime=self._runtime,
                    probe=self._telegram_probe,
                    log_stream=self._log_stream,
                )
            return self._builtin_tg_controller
        return None

    # 定位当前 Telegram 配置文件路径（支持外部控制器自带 config_path 属性）
    def _resolve_telegram_config_path(self, controller: object | None) -> Path:
        raw_path = getattr(controller, "config_path", None)
        if isinstance(raw_path, Path):
            return raw_path
        if isinstance(raw_path, str) and raw_path.strip():
            return Path(raw_path)
        return self._telegram_config_path

    # 读取用于错误兜底脱敏的已存 Telegram 配置、令牌与代理地址（优先磁盘最新配置，缺省回退控制器内存态并容错损坏文件）
    def _read_saved_tg_secrets(
        self,
        config_path: Path,
        *,
        controller: object | None = None,
    ) -> tuple[TelegramStoredConfig | None, str, str]:
        mem_raw = getattr(controller, "config", None)
        mem_cfg = mem_raw if isinstance(mem_raw, TelegramStoredConfig) else None
        saved: TelegramStoredConfig | None = None
        try:
            saved = load_telegram_config(config_path)
        except ValueError:
            saved = None
        effective = saved if saved is not None else mem_cfg
        if effective is None:
            return None, "", ""
        return effective, effective.bot_token, effective.proxy_url

    # 组装 Starlette 路由表并包裹纯 ASGI 安全边界中间件
    def _build_asgi_app(self) -> ASGIApp:
        routes = [
            Route("/", self._handle_index, methods=["GET"]),
            Route("/index.html", self._handle_index, methods=["GET"]),
            Route("/api/health", self._handle_health, methods=["GET"]),
            Route("/api/auth/status", self._handle_auth_status, methods=["GET"]),
            Route("/api/auth/ticket", self._handle_auth_ticket, methods=["POST"]),
            Route("/api/auth/logout", self._handle_auth_logout, methods=["POST"]),
            Route("/api/status", self._handle_status, methods=["GET"]),
            Route("/api/memory", self._handle_memory, methods=["GET"]),
            Route("/api/models", self._handle_models, methods=["GET"]),
            Route("/api/models/setup", self._handle_models_setup, methods=["POST"]),
            Route("/api/models/switch", self._handle_models_switch, methods=["POST"]),
            Route("/api/models/test", self._handle_models_test, methods=["POST"]),
            Route("/api/sessions", self._handle_sessions, methods=["GET"]),
            Route("/api/history", self._handle_history, methods=["GET"]),
            Route("/api/usage", self._handle_usage, methods=["GET"]),
            Route("/api/events", self._handle_events, methods=["GET"]),
            Route("/api/chat", self._handle_chat, methods=["POST"]),
            Route("/api/chat/stream", self._handle_chat_stream, methods=["POST"]),
            Route("/api/chat/abort", self._handle_chat_abort, methods=["POST"]),
            Route("/api/chat/stop", self._handle_chat_abort, methods=["POST"]),
            Route("/api/refresh", self._handle_refresh, methods=["POST"]),
            Route("/api/uploads", self._handle_uploads, methods=["POST"]),
            Route("/api/workspace/file", self._handle_workspace_file, methods=["GET"]),
            Route("/api/telegram", self._handle_telegram_status, methods=["GET"]),
            Route("/api/telegram/status", self._handle_telegram_status, methods=["GET"]),
            Route("/api/telegram/test", self._handle_telegram_test, methods=["POST"]),
            Route("/api/telegram/detect-chat-id", self._handle_telegram_detect_chat_id, methods=["POST"]),
            Route("/api/telegram/setup", self._handle_telegram_setup, methods=["POST"]),
            Route("/api/watch", self._handle_watch, methods=["GET"]),
            Route("/api/watch/instructions", self._handle_watch_instructions, methods=["POST"]),
            Route("/api/watch/notes", self._handle_watch_notes, methods=["POST"]),
            Route("/api/watch/feeds", self._handle_watch_feeds, methods=["POST"]),
            Route("/api/watch/inbox/resolve", self._handle_watch_inbox_resolve, methods=["POST"]),
            Route("/api/jobs", self._handle_jobs, methods=["GET"]),
            Route("/api/jobs/cancel", self._handle_jobs_cancel, methods=["POST"]),
            Route("/{path:path}", self._handle_not_found, methods=["GET", "POST", "PUT", "DELETE", "PATCH"]),
        ]
        starlette_app = Starlette(routes=routes)
        return _SecurityBoundaryASGI(starlette_app, self)

    # 返回单文件离线纸面书房前端 HTML 壳
    async def _handle_index(self, request: Request) -> Response:
        del request
        return HTMLResponse(content=self._ui_html, status_code=200)

    # 免认证健康检查接口（供容器 HEALTHCHECK 与本地探针使用，不暴露任何用户数据）
    async def _handle_health(self, request: Request) -> Response:
        del request
        return self._json_response(200, {"status": "ok"})

    # 免认证鉴权状态探针：失败关闭透传损坏鉴权存储 500，正常仅返回布尔状态
    async def _handle_auth_status(self, request: Request) -> Response:
        try:
            authenticated = self._is_authenticated(request)
        except ValueError as exc:
            safe_err = self._runtime.bus.redactor.redact_text(str(exc))
            return self._json_response(500, {"error": f"鉴权存储异常：{safe_err}"})
        return self._json_response(
            200,
            {"auth_required": self._auth_required, "authenticated": authenticated},
        )

    # 一次性登录票据兑换 HttpOnly HMAC 会话 Cookie（单次有效、防重放与损坏存储 500）
    async def _handle_auth_ticket(self, request: Request) -> Response:
        try:
            body = await self._read_json_body(request)
        except _UnsupportedMediaTypeError as exc:
            return self._json_response(415, {"error": str(exc)})
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            return self._json_response(400, {"error": str(exc)})

        if self._auth_store is None:
            return self._json_response(401, {"error": "当前服务未启用一次性登录票据。"})
        raw_ticket = body.get("ticket")
        if not isinstance(raw_ticket, str) or not raw_ticket.strip():
            return self._json_response(401, {"error": "登录票据无效或为空。"})
        try:
            session_token = self._auth_store.redeem_ticket(raw_ticket)
        except ValueError as exc:
            safe_err = self._runtime.bus.redactor.redact_text(str(exc))
            return self._json_response(500, {"error": f"鉴权存储异常：{safe_err}"})
        if session_token is None:
            return self._json_response(401, {"error": "登录链接无效、已过期或已被使用，请重新生成。"})
        return self._json_response(
            200,
            {"ok": True},
            extra_headers={
                "Set-Cookie": format_set_cookie_header(
                    session_token, max_age=self._auth_store.session_ttl_seconds
                )
            },
        )

    # 退出登录并下发 Max-Age=0 清除会话 Cookie
    async def _handle_auth_logout(self, request: Request) -> Response:
        try:
            await self._read_json_body(request)
        except _UnsupportedMediaTypeError as exc:
            return self._json_response(415, {"error": str(exc)})
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            return self._json_response(400, {"error": str(exc)})
        return self._json_response(
            200,
            {"ok": True},
            extra_headers={"Set-Cookie": format_clear_cookie_header()},
        )

    # 判断会话标识是否归属本地网页命名空间且不命中任何已注册不透明外部通道前缀（故障关闭）
    def _is_local_chat_id(self, chat_id: str, opaque_prefixes: tuple[str, ...]) -> bool:
        return self.owns(chat_id) and not any(
            prefix and chat_id.startswith(prefix) for prefix in opaque_prefixes
        )

    # 按网页跨通道隐私边界净化单个会话标识：本地会话做凭据脱敏后保留，外部与未注册非本地会话一律前缀掩码
    def _mask_chat_id_for_web(self, chat_id: str, opaque_prefixes: tuple[str, ...]) -> str:
        raw = str(chat_id or "")
        if not raw:
            return ""
        if self._is_local_chat_id(raw, opaque_prefixes):
            return self._runtime.bus.redactor.redact_text(raw)
        return mask_opaque_chat_id(raw, opaque_prefixes)

    # 对任意展示文本同步执行嵌入式不透明会话前缀擦除与中心凭据脱敏
    def _scrub_text_for_web(
        self,
        text: str,
        *,
        prefix_re: re.Pattern[str] | None,
    ) -> str:
        if not text:
            return text
        scrubbed = prefix_re.sub(r"\1***", text) if prefix_re is not None else text
        return self._runtime.bus.redactor.redact_text(scrubbed)

    # 递归净化 /api/status 状态快照：掩码全量外部会话/运行中会话标识并擦除内嵌不透明前缀与密钥
    def _sanitize_status_payload(self, raw_status: Mapping[str, object]) -> dict[str, object]:
        opaque_prefixes = self._runtime.channels.opaque_chat_prefixes()
        prefix_re = _build_web_opaque_prefix_re(opaque_prefixes)

        # 递归遍历状态树并对会话键、会话列表键、键名与普通文本执行隐私净化
        def _walk(value: object, ancestors: set[int]) -> object:
            if value is None or isinstance(value, (bool, int, float)):
                return value
            if isinstance(value, str):
                return self._scrub_text_for_web(value, prefix_re=prefix_re)
            obj_id = id(value)
            if obj_id in ancestors:
                return "<cycle>"
            ancestors.add(obj_id)
            try:
                if isinstance(value, Mapping):
                    out: dict[str, object] = {}
                    for raw_k, raw_v in value.items():
                        raw_key = str(raw_k)
                        safe_key = self._scrub_text_for_web(raw_key, prefix_re=prefix_re)
                        if _is_status_chat_key(raw_key):
                            if isinstance(raw_v, str):
                                out[safe_key] = self._mask_chat_id_for_web(raw_v, opaque_prefixes)
                            elif isinstance(raw_v, int) and not isinstance(raw_v, bool):
                                out[safe_key] = "***"
                            else:
                                out[safe_key] = _walk(raw_v, ancestors)
                        elif _is_status_chat_list_key(raw_key) and isinstance(
                            raw_v, (list, tuple, set, frozenset)
                        ):
                            out[safe_key] = [
                                self._mask_chat_id_for_web(item, opaque_prefixes)
                                if isinstance(item, str)
                                else (
                                    "***"
                                    if isinstance(item, int) and not isinstance(item, bool)
                                    else _walk(item, ancestors)
                                )
                                for item in raw_v
                            ]
                        else:
                            out[safe_key] = _walk(raw_v, ancestors)
                    return out
                if isinstance(value, (list, tuple, set, frozenset)):
                    return [_walk(item, ancestors) for item in value]
                return self._scrub_text_for_web(str(value), prefix_re=prefix_re)
            finally:
                ancestors.discard(obj_id)

        scrubbed = _walk(raw_status, set())
        redacted = self._runtime.bus.redactor.redact_value(scrubbed)
        return redacted if isinstance(redacted, dict) else {}

    # 按跨通道隐私边界净化单条定时任务字典：本地任务脱敏凭据与外嵌前缀，外部任务掩码 chat_id 并隐藏私密正文与错误
    def _sanitize_job(
        self,
        raw_job: Mapping[str, object],
        *,
        opaque_prefixes: tuple[str, ...],
        prefix_re: re.Pattern[str] | None,
    ) -> dict[str, object]:
        item = dict(raw_job)
        raw_chat_id = str(item.get("chat_id") or "")
        is_local = self._is_local_chat_id(raw_chat_id, opaque_prefixes)
        item["chat_id"] = self._mask_chat_id_for_web(raw_chat_id, opaque_prefixes)
        item["channel_scope"] = "local" if is_local else "external"
        raw_payload = str(item.get("payload") or "")
        raw_err = str(item.get("last_error") or "")
        if is_local:
            item["payload"] = self._scrub_text_for_web(raw_payload, prefix_re=prefix_re)
            item["last_error"] = self._scrub_text_for_web(raw_err, prefix_re=prefix_re)
        else:
            item["payload"] = _EXTERNAL_JOB_PAYLOAD_MASK
            item["last_error"] = _EXTERNAL_JOB_ERROR_MASK if raw_err.strip() else ""
        return item

    # 组装并净化统一的运行态状态快照（合并 AssistantApp 状态、运行时周期服务与值班策略实时态）
    async def _build_status_payload(self) -> dict[str, object]:
        raw_status = await self._app.status()
        watchman_snap = self._runtime.watchman_status_snapshot()
        raw_status["runtime"] = {
            "running": self._runtime.is_running,
            "scheduler_running": self._runtime.scheduler_service.is_running,
            "watchman_running": bool(watchman_snap["running"]),
            "idle_consolidator_running": bool(
                self._runtime.idle_consolidator_loop and self._runtime.idle_consolidator_loop.is_running
            ),
            "channels_count": len(self._runtime.channels.list_channels()),
        }
        raw_status["watchman"] = watchman_snap
        return self._sanitize_status_payload(raw_status)

    # 返回系统异步运行态脱敏状态摘要（严防外部会话 ID 与凭据泄漏）
    async def _handle_status(self, request: Request) -> Response:
        del request
        return self._json_response(200, await self._build_status_payload())

    # 返回长期记忆索引、规则与最近事实概览
    async def _handle_memory(self, request: Request) -> Response:
        del request
        return self._json_response(200, {"overview": self._app.memory_overview()})

    # 返回内置模型厂商预设与脱敏配置视图（叠加总线 SecretRedactor 纵深兜底防明文密钥外泄）
    async def _handle_models(self, request: Request) -> Response:
        del request
        redacted = self._runtime.bus.redactor.redact_value(self._app.models_overview())
        return self._json_response(200, redacted if isinstance(redacted, Mapping) else {})

    # 零代码生成或无损更新并热加载模型配置，同时广播 models 失效事件供其他标签页同步
    async def _handle_models_setup(self, request: Request) -> Response:
        try:
            body = await self._read_json_body(request)
        except _UnsupportedMediaTypeError as exc:
            return self._json_response(415, {"error": str(exc)})
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            return self._json_response(400, {"error": str(exc)})

        raw_key_for_redact = _extract_secret_for_redact(body, "api_key")
        try:
            configured = self._app.configure_model(
                preset=_opt_str(body, "preset") or "",
                api_key=_opt_str(body, "api_key") or "",
                model=_opt_str(body, "model") or "",
                base_url=_opt_str(body, "base_url") or "",
                name=_opt_str(body, "name") or "",
            )
        except ValueError as exc:
            return self._json_response(
                400,
                {
                    "error": _redact_error_with_tokens(
                        str(exc),
                        raw_key_for_redact,
                        extra_redactor=self._runtime.bus.redactor.redact_text,
                    )
                },
            )
        if not self._runtime.bus.closed:
            await self._runtime.bus.publish(
                StateChanged(scope="models", detail=str(configured.get("default") or "setup"))
            )
        safe_configured = self._runtime.bus.redactor.redact_value(configured)
        return self._json_response(
            200,
            {
                "ok": True,
                "configured": safe_configured if isinstance(safe_configured, Mapping) else configured,
                "status": await self._build_status_payload(),
            },
        )

    # POST /api/models/switch：受鉴权保护的一键热切换已配置默认模型，无损持久化全部模型与角色槽位并广播 models 刷新
    async def _handle_models_switch(self, request: Request) -> Response:
        try:
            body = await self._read_json_body(request)
        except _UnsupportedMediaTypeError as exc:
            return self._json_response(415, {"error": str(exc)})
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            return self._json_response(400, {"error": str(exc)})

        redactor = self._runtime.bus.redactor.redact_text
        raw_model = body.get("model")
        if not isinstance(raw_model, str) or not raw_model.strip():
            return self._json_response(400, {"error": "model 必须是非空字符串。"})
        target_model = raw_model.strip()

        try:
            configured = self._app.switch_model(target_model)
        except LookupError as exc:
            return self._json_response(404, {"error": redactor(str(exc))})
        except ValueError as exc:
            return self._json_response(400, {"error": redactor(str(exc))})

        active_default = str(configured.get("default") or target_model)
        if not self._runtime.bus.closed:
            await self._runtime.bus.publish(
                StateChanged(scope="models", detail=f"switch:{active_default}")
            )
        safe_configured = self._runtime.bus.redactor.redact_value(configured)
        return self._json_response(
            200,
            {
                "ok": True,
                "default": active_default,
                "configured": safe_configured if isinstance(safe_configured, Mapping) else configured,
                "status": await self._build_status_payload(),
            },
        )

    # 纯异步非侵入测试模型连通性（零写盘、全链路脱敏）
    async def _handle_models_test(self, request: Request) -> Response:
        try:
            body = await self._read_json_body(request)
        except _UnsupportedMediaTypeError as exc:
            return self._json_response(415, {"error": str(exc)})
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            return self._json_response(400, {"error": str(exc)})

        raw_key_for_redact = _extract_secret_for_redact(body, "api_key")
        try:
            timeout_opt = _opt_float(body, "timeout")
            result = await self._app.test_model_connection(
                preset=_opt_str(body, "preset") or "",
                api_key=_opt_str(body, "api_key") or "",
                model=_opt_str(body, "model") or "",
                base_url=_opt_str(body, "base_url") or "",
                name=_opt_str(body, "name") or "",
                timeout=timeout_opt if timeout_opt is not None else 15.0,
            )
        except ValueError as exc:
            return self._json_response(
                400,
                {
                    "error": _redact_error_with_tokens(
                        str(exc),
                        raw_key_for_redact,
                        extra_redactor=self._runtime.bus.redactor.redact_text,
                    )
                },
            )
        return self._json_response(200, result)

    # 按本通道命名空间单源白名单在 SQL 层过滤并返回本地网页历史会话列表（零非网页会话泄漏、零硬编码通道名）
    async def _handle_sessions(self, request: Request) -> Response:
        raw_limit = (request.query_params.get("limit") or "50").strip()
        try:
            limit = int(raw_limit)
        except ValueError:
            return self._json_response(400, {"error": "limit 必须是正整数。"})
        if limit <= 0:
            return self._json_response(400, {"error": "limit 必须是正整数。"})
        include_exact, include_prefixes = split_chat_namespace(self.chat_prefixes)
        opaque_prefixes = self._runtime.channels.opaque_chat_prefixes()
        sessions = await self._app.state.list_sessions(
            limit=min(limit, 100),
            exclude_prefixes=opaque_prefixes,
            include_exact=include_exact,
            include_prefixes=include_prefixes,
        )
        owned_sessions = [item for item in sessions if self.owns(str(item.get("chat_id") or ""))]
        return self._json_response(200, {"sessions": owned_sessions})

    # 返回指定本地网页会话的上下文摘要、穿越压缩游标的分页历史消息及单次批量关联的持久化回合轨迹（拦截非本通道归属会话）
    async def _handle_history(self, request: Request) -> Response:
        chat_id = (request.query_params.get("chat_id") or "web").strip() or "web"
        if not self.owns(chat_id):
            return self._json_response(403, {"error": f"拒绝访问非本地网页会话：{chat_id!r}"})

        raw_limit = (request.query_params.get("limit") or "").strip()
        if not raw_limit:
            limit = _DEFAULT_HISTORY_LIMIT
        else:
            try:
                limit = int(raw_limit)
            except ValueError:
                return self._json_response(400, {"error": "limit 必须是正整数。"})
            if limit <= 0:
                return self._json_response(400, {"error": "limit 必须是正整数。"})
        limit = min(limit, _MAX_HISTORY_LIMIT)

        raw_before = (request.query_params.get("before_id") or "").strip()
        before_id: int | None = None
        if raw_before:
            try:
                before_id = int(raw_before)
            except ValueError:
                return self._json_response(400, {"error": "before_id 必须是正整数。"})
            if before_id <= 0 or before_id > _SQLITE_MAX_INT64:
                return self._json_response(400, {"error": "before_id 必须是有效的正整数。"})

        compaction, msgs, has_more = await self._app.state.get_history_page(
            chat_id,
            before_id=before_id,
            limit=limit,
        )
        assistant_ids = [
            mid
            for msg in msgs
            if msg.get("role") == "assistant"
            and isinstance((mid := msg.get("id")), int)
            and not isinstance(mid, bool)
        ]
        traces = await self._app.state.get_turn_traces(assistant_ids) if assistant_ids else {}
        if traces:
            enriched: list[dict[str, object]] = []
            for msg in msgs:
                item = dict(msg)
                mid = item.get("id")
                if (
                    item.get("role") == "assistant"
                    and isinstance(mid, int)
                    and not isinstance(mid, bool)
                    and mid in traces
                    and traces[mid].get("chat_id") == chat_id
                ):
                    item["trace"] = traces[mid]
                enriched.append(item)
            msgs = enriched
        next_before_id: int | None = None
        if has_more and msgs:
            first_id = msgs[0].get("id")
            if isinstance(first_id, int) and not isinstance(first_id, bool) and first_id > 0:
                next_before_id = first_id
        return self._json_response(
            200,
            {
                "chat_id": chat_id,
                "summary": compaction.get("summary") or "",
                "compacted_until_id": int(str(compaction.get("compacted_until_id") or 0)),
                "messages": msgs,
                "has_more": has_more,
                "next_before_id": next_before_id,
            },
        )

    # 按会话归属与不透明通道前缀净化单条持久化轨迹：本地保留脱敏工具步与出站文件，外部擦除 chat_id、清空文件并仅留工具元数据白名单
    def _sanitize_usage_trace(
        self,
        trace: Mapping[str, object],
        *,
        opaque_prefixes: tuple[str, ...],
    ) -> dict[str, object]:
        item = dict(trace)
        raw_chat_id = str(item.get("chat_id") or "")
        raw_tools = item.get("tool_calls")
        steps = raw_tools if isinstance(raw_tools, list) else []
        raw_files = item.get("files")
        files_list = raw_files if isinstance(raw_files, list) else []
        is_local = self.owns(raw_chat_id) and not any(
            prefix and raw_chat_id.startswith(prefix) for prefix in opaque_prefixes
        )
        if is_local:
            item["channel_scope"] = "local"
            item["tool_calls"] = [dict(step) for step in steps if isinstance(step, Mapping)]
            item["files"] = [dict(entry) for entry in files_list if isinstance(entry, Mapping)]
            return item

        redactor = self._runtime.bus.redactor.redact_text
        item["chat_id"] = mask_opaque_chat_id(raw_chat_id, opaque_prefixes)
        item["channel_scope"] = "external"
        safe_steps: list[dict[str, object]] = []
        for step in steps:
            if not isinstance(step, Mapping):
                continue
            raw_dur = step.get("duration_ms")
            dur: float | None = None
            if isinstance(raw_dur, (int, float)) and not isinstance(raw_dur, bool):
                dur_val = float(raw_dur)
                if math.isfinite(dur_val) and dur_val >= 0.0:
                    dur = dur_val
            safe_steps.append(
                {
                    "tool": redactor(str(step.get("tool") or "")),
                    "duration_ms": dur,
                    "is_error": bool(step.get("is_error")),
                }
            )
        item["tool_calls"] = safe_steps
        item["files"] = []
        return item

    # GET /api/usage：返回指定时间窗口内的持久化用量汇总、按模型分组与经隐私闸门净化后的近期回合轨迹
    async def _handle_usage(self, request: Request) -> Response:
        raw_days = (request.query_params.get("days") or "").strip()
        if not raw_days:
            days = 0
        else:
            try:
                days = int(raw_days)
            except ValueError:
                return self._json_response(400, {"error": "days 必须是非负整数。"})
            if days < 0:
                return self._json_response(400, {"error": "days 必须是非负整数。"})

        raw_limit = (request.query_params.get("limit") or "").strip()
        if not raw_limit:
            limit = 30
        else:
            try:
                limit = int(raw_limit)
            except ValueError:
                return self._json_response(400, {"error": "limit 必须是正整数。"})
            if limit <= 0:
                return self._json_response(400, {"error": "limit 必须是正整数。"})
        limit = min(limit, _MAX_USAGE_LIMIT)

        # 超大 days 经上界夹紧后再交由 usage_since_iso 计算起始时间，规避公元 0001 年跨 UTC 溢出
        effective_days = min(days, _MAX_USAGE_DAYS)
        since_iso = self._app.usage_since_iso(effective_days) if effective_days > 0 else None
        summary = await self._app.state.usage_summary(since_iso=since_iso)
        recent_raw = await self._app.state.recent_turn_traces(limit=limit, since_iso=since_iso)
        opaque_prefixes = self._runtime.channels.opaque_chat_prefixes()
        recent = [
            self._sanitize_usage_trace(item, opaque_prefixes=opaque_prefixes)
            for item in recent_raw
        ]
        return self._json_response(
            200,
            {
                "days": effective_days,
                "summary": summary,
                "recent": recent,
            },
        )

    # GET /api/events 实时 SSE 订阅端：32 连接上限 503+Retry-After、逐帧与心跳双鉴权复核、双隐私闸门与瞬时停机
    async def _handle_events(self, request: Request) -> Response:
        if self._shutdown_event.is_set() or self._runtime.bus.closed:
            return self._json_response(
                503,
                {"error": "服务正在关闭，暂时无法建立实时事件订阅。"},
                extra_headers={"Retry-After": "5"},
            )

        stream_cm = self._runtime.bus.open_stream(_LIVE_SSE_EVENT_TYPES, external=True)
        try:
            stream = await stream_cm.__aenter__()
        except SubscriberLimitError:
            return self._json_response(
                503,
                {"error": "实时事件订阅连接数已达上限，请稍后重试。"},
                extra_headers={"Retry-After": "5"},
            )
        except EventBusClosedError:
            return self._json_response(
                503,
                {"error": "事件总线已关闭，请稍后重试。"},
                extra_headers={"Retry-After": "5"},
            )

        self._active_streams.add(stream)

        # 实时推送协程：发首帧建链注释 -> 竞态等待总线事件/停机信号/心跳超时 -> 每帧发前强制复核鉴权防过期泄漏
        async def _event_generator() -> AsyncIterator[bytes]:
            try:
                yield b": connected\n\n"
                while not self._shutdown_event.is_set():
                    get_task = asyncio.create_task(stream.get(), name="web-sse-event-get")
                    shutdown_task = asyncio.create_task(
                        self._shutdown_event.wait(),
                        name="web-sse-shutdown-wait",
                    )
                    try:
                        done, pending = await asyncio.wait(
                            (get_task, shutdown_task),
                            timeout=self._sse_heartbeat_seconds,
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                    except BaseException:
                        for task in (get_task, shutdown_task):
                            if not task.done():
                                task.cancel()
                        with contextlib.suppress(BaseException):
                            await asyncio.gather(get_task, shutdown_task, return_exceptions=True)
                        raise

                    for task in pending:
                        task.cancel()
                    if pending:
                        with contextlib.suppress(BaseException):
                            await asyncio.gather(*pending, return_exceptions=True)

                    if shutdown_task in done or self._shutdown_event.is_set():
                        break

                    if get_task not in done:
                        # 心跳超时复核当前 Cookie/Bearer 有效期，失效立刻下发 auth_expired 并闭流
                        try:
                            still_authed = self._is_authenticated(request)
                        except ValueError:
                            still_authed = False
                        if not still_authed:
                            yield _format_sse_frame(
                                {"reason": "session_expired"},
                                event_name="auth_expired",
                            )
                            break
                        yield b": keepalive\n\n"
                        continue

                    event = get_task.result()
                    if event is None:
                        break

                    # 活跃突发流量下仍在每条事件发送前强制复核鉴权（确保过期后 0 条事件泄漏）
                    try:
                        still_authed = self._is_authenticated(request)
                    except ValueError:
                        still_authed = False
                    if not still_authed:
                        yield _format_sse_frame(
                            {"reason": "session_expired"},
                            event_name="auth_expired",
                        )
                        break

                    if isinstance(event, StateChanged) and event.scope == "tasks" and str(event.detail).startswith("bg_task:"):
                        continue

                    ev_name, payload = _build_live_sse_payload(self._runtime, event)
                    yield _format_sse_frame(payload, event_name=ev_name)
            finally:
                self._active_streams.discard(stream)
                with contextlib.suppress(BaseException):
                    await stream_cm.__aexit__(None, None, None)

        return _ClosingStreamingResponse(
            _event_generator(),
            status_code=200,
            media_type="text/event-stream; charset=utf-8",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    # 校验并构造经 EventBus 派发的入站消息（统一校验附件、非空正文与模型就绪态）
    def _prepare_inbound_chat(
        self,
        body: dict[str, object],
    ) -> tuple[str, str, InboundMessage]:
        chat_id = str(body.get("chat_id") or "web").strip() or "web"
        message = _compose_chat_input_with_attachments(
            self._app,
            str(body.get("message") or ""),
            body.get("attachments"),
        )
        clean_text = message.strip()
        if not clean_text:
            raise ValueError("消息内容不能为空。")
        if isinstance(self._app.llm, NoopModelClient):
            raise LLMNotConfigured(
                "未配置真实大模型（LLM_MODE!=on）。请运行 `uv run python -m personal_assistant setup` 或配置 API Key。"
            )
        corr_id = uuid.uuid4().hex
        inbound = InboundMessage(
            chat_id=chat_id,
            channel_id=self.channel_id,
            text=clean_text,
            correlation_id=corr_id,
        )
        return chat_id, corr_id, inbound

    # POST /api/chat 同步风格 JSON 对话入口：100% 经 AssistantRuntime.dispatch_inbound + EventBus 消费结果
    async def _handle_chat(self, request: Request) -> Response:
        try:
            body = await self._read_json_body(request)
        except _UnsupportedMediaTypeError as exc:
            return self._json_response(415, {"error": str(exc)})
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            return self._json_response(400, {"error": str(exc)})

        redactor = self._runtime.bus.redactor.redact_text
        try:
            chat_id, corr_id, inbound = self._prepare_inbound_chat(body)
        except ValueError as exc:
            return self._json_response(400, {"error": redactor(str(exc))})
        except LLMNotConfigured as exc:
            return self._json_response(503, {"error": redactor(str(exc))})

        done_result: dict[str, object] | None = None
        turn_error: TurnError | None = None

        try:
            async with self._runtime.bus.open_stream(
                (TurnFinished, TurnError),
                chat_id=chat_id,
                correlation_id=corr_id,
                maxsize=64,
                drop_oldest=True,
                external=False,
            ) as stream:
                self._active_streams.add(stream)
                try:
                    dispatch_fut = await self._runtime.dispatch_inbound(inbound)
                    shutdown_task = asyncio.create_task(
                        self._shutdown_event.wait(),
                        name="web-chat-shutdown-wait",
                    )
                    try:
                        done, pending = await asyncio.wait(
                            (dispatch_fut, shutdown_task),
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                    except BaseException:
                        if not shutdown_task.done():
                            shutdown_task.cancel()
                            with contextlib.suppress(BaseException):
                                await shutdown_task
                        raise
                    for task in pending:
                        if task is shutdown_task:
                            task.cancel()
                            with contextlib.suppress(BaseException):
                                await task
                    if shutdown_task in done and not dispatch_fut.done():
                        self._schedule_abort_event(
                            TurnAbortRequested(
                                chat_id=chat_id,
                                reason="服务正在关闭",
                                clear_pending=True,
                                target_correlation_id=corr_id,
                            )
                        )
                        return self._json_response(409, {"error": "服务正在关闭", "aborted": True})
                    await dispatch_fut
                except asyncio.CancelledError:
                    self._schedule_abort_event(
                        TurnAbortRequested(
                            chat_id=chat_id,
                            reason="连接已断开",
                            clear_pending=True,
                            target_correlation_id=corr_id,
                        )
                    )
                    raise
                except GuardDeniedError as exc:
                    return self._json_response(403, {"error": redactor(exc.reason)})
                except (MailboxFullError, MailboxClosedError) as exc:
                    return self._json_response(503, {"error": redactor(str(exc))})
                except TurnAbortedError as exc:
                    return self._json_response(
                        409,
                        {"error": redactor(exc.reason or str(exc)), "aborted": True},
                    )
                except ValueError as exc:
                    return self._json_response(400, {"error": redactor(str(exc))})
                except LLMNotConfigured as exc:
                    return self._json_response(503, {"error": redactor(str(exc))})
                except Exception as exc:  # noqa: BLE001
                    return self._json_response(
                        500,
                        {"error": redactor(f"对话执行失败：{type(exc).__name__}: {exc}")},
                    )
                finally:
                    while True:
                        try:
                            ev = stream.get_nowait()
                        except asyncio.QueueEmpty:
                            break
                        if isinstance(ev, TurnFinished):
                            mapped = _turn_event_to_sse(ev, redactor=redactor)
                            if mapped is not None:
                                done_result = {k: v for k, v in mapped[1].items() if k != "type"}
                        elif isinstance(ev, TurnError):
                            turn_error = ev
                    self._active_streams.discard(stream)
        except EventBusClosedError:
            return self._json_response(503, {"error": "服务正在关闭。"})

        if turn_error is not None:
            safe_err = redactor(turn_error.error)
            if turn_error.aborted:
                return self._json_response(409, {"error": safe_err or "请求已取消", "aborted": True})
            return self._json_response(500, {"error": f"对话执行失败：{safe_err}"})
        if done_result is not None:
            return self._json_response(200, done_result)
        return self._json_response(500, {"error": "对话已完成但未收到有效结果帧。"})

    # POST /api/chat/stream 全异步流式 SSE 对话入口：经 EventBus 逐帧吐流，断连精准发 TurnAbortRequested
    async def _handle_chat_stream(self, request: Request) -> Response:
        try:
            body = await self._read_json_body(request)
        except _UnsupportedMediaTypeError as exc:
            return self._json_response(415, {"error": str(exc)})
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            return self._json_response(400, {"error": str(exc)})

        redactor = self._runtime.bus.redactor.redact_text
        try:
            chat_id, corr_id, inbound = self._prepare_inbound_chat(body)
        except ValueError as exc:
            return self._json_response(400, {"error": redactor(str(exc))})
        except LLMNotConfigured as exc:
            return self._json_response(503, {"error": redactor(str(exc))})

        if self._shutdown_event.is_set() or self._runtime.bus.closed:
            return self._json_response(503, {"error": "服务正在关闭。"})

        stream_cm = self._runtime.bus.open_stream(
            _TURN_STREAM_EVENT_TYPES,
            chat_id=chat_id,
            correlation_id=corr_id,
            maxsize=4096,
            drop_oldest=True,
            external=False,
        )
        try:
            stream = await stream_cm.__aenter__()
        except EventBusClosedError:
            return self._json_response(503, {"error": "服务正在关闭。"})

        try:
            dispatch_fut = await self._runtime.dispatch_inbound(inbound)
        except GuardDeniedError as exc:
            await stream_cm.__aexit__(None, None, None)
            return self._json_response(403, {"error": redactor(exc.reason)})
        except (MailboxFullError, MailboxClosedError) as exc:
            await stream_cm.__aexit__(None, None, None)
            return self._json_response(503, {"error": redactor(str(exc))})
        except ValueError as exc:
            await stream_cm.__aexit__(None, None, None)
            return self._json_response(400, {"error": redactor(str(exc))})
        except BaseException:
            await stream_cm.__aexit__(None, None, None)
            raise

        self._active_streams.add(stream)

        # 按序消费当前 correlation_id 回合事件并编码 SSE 帧，异常/断连/停机时精准中止并回收流资源
        async def _chat_sse_generator() -> AsyncIterator[bytes]:
            completed_terminal = False
            try:
                while not self._shutdown_event.is_set():
                    get_task = asyncio.create_task(stream.get(), name="web-chat-sse-get")
                    shutdown_task = asyncio.create_task(
                        self._shutdown_event.wait(),
                        name="web-chat-sse-shutdown",
                    )
                    wait_set: list[asyncio.Future[object]] = [get_task, shutdown_task]
                    if not dispatch_fut.done():
                        wait_set.append(dispatch_fut)
                    try:
                        done, pending = await asyncio.wait(
                            wait_set,
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                    except BaseException:
                        for task in (get_task, shutdown_task):
                            if not task.done():
                                task.cancel()
                        with contextlib.suppress(BaseException):
                            await asyncio.gather(get_task, shutdown_task, return_exceptions=True)
                        raise

                    for task in pending:
                        if task is not dispatch_fut:
                            task.cancel()
                    cancel_wait = [t for t in pending if t is not dispatch_fut]
                    if cancel_wait:
                        with contextlib.suppress(BaseException):
                            await asyncio.gather(*cancel_wait, return_exceptions=True)

                    if shutdown_task in done or self._shutdown_event.is_set():
                        break

                    if get_task in done:
                        event = get_task.result()
                        if event is None:
                            break
                        mapped = _turn_event_to_sse(event, redactor=redactor)
                        if mapped is not None:
                            ev_name, payload, is_terminal = mapped
                            yield _format_sse_frame(payload, event_name=ev_name)
                            if is_terminal:
                                completed_terminal = True
                                break
                        continue

                    # dispatch_fut 先完成：先让出一次事件循环把末尾事件冲进流队列，再完整排空
                    await asyncio.sleep(0)
                    while True:
                        try:
                            queued_ev = stream.get_nowait()
                        except asyncio.QueueEmpty:
                            break
                        if queued_ev is None:
                            break
                        mapped = _turn_event_to_sse(queued_ev, redactor=redactor)
                        if mapped is not None:
                            ev_name, payload, is_terminal = mapped
                            yield _format_sse_frame(payload, event_name=ev_name)
                            if is_terminal:
                                completed_terminal = True
                    if completed_terminal:
                        break
                    if dispatch_fut.cancelled():
                        yield _format_sse_frame(
                            {"type": "aborted", "reason": "请求已取消", "chat_id": chat_id}
                        )
                        completed_terminal = True
                        break
                    exc = dispatch_fut.exception()
                    if isinstance(exc, TurnAbortedError):
                        yield _format_sse_frame(
                            {
                                "type": "aborted",
                                "reason": redactor(exc.reason or "请求已取消"),
                                "chat_id": chat_id,
                            }
                        )
                        completed_terminal = True
                        break
                    if exc is not None:
                        yield _format_sse_frame(
                            {
                                "type": "error",
                                "error": redactor(f"对话执行失败：{type(exc).__name__}: {exc}"),
                            }
                        )
                        completed_terminal = True
                        break
                    break
            finally:
                self._active_streams.discard(stream)
                with contextlib.suppress(BaseException):
                    await stream_cm.__aexit__(None, None, None)
                if not completed_terminal and not dispatch_fut.done():
                    self._schedule_abort_event(
                        TurnAbortRequested(
                            chat_id=chat_id,
                            reason="服务正在关闭" if self._shutdown_event.is_set() else "连接已断开",
                            clear_pending=True,
                            target_correlation_id=corr_id,
                        )
                    )

        return _ClosingStreamingResponse(
            _chat_sse_generator(),
            status_code=200,
            media_type="text/event-stream; charset=utf-8",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    # POST /api/chat/abort 与 /api/chat/stop：经 EventBus 广播 TurnAbortRequested 精准中止当前会话回合
    async def _handle_chat_abort(self, request: Request) -> Response:
        try:
            body = await self._read_json_body(request)
        except _UnsupportedMediaTypeError as exc:
            return self._json_response(415, {"error": str(exc)})
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            return self._json_response(400, {"error": str(exc)})

        chat_id = str(body.get("chat_id") or "web").strip() or "web"
        if not self.owns(chat_id):
            return self._json_response(403, {"error": f"拒绝中止非本地网页会话：{chat_id!r}"})
        raw_corr = body.get("correlation_id")
        target_corr = raw_corr.strip() if isinstance(raw_corr, str) else ""
        was_busy = self._runtime.mailboxes.is_busy(chat_id)
        if not self._runtime.bus.closed:
            await self._runtime.bus.publish(
                TurnAbortRequested(
                    chat_id=chat_id,
                    reason="用户已停止生成",
                    clear_pending=True,
                    target_correlation_id=target_corr,
                )
            )
        aborted = was_busy and not self._runtime.bus.closed
        return self._json_response(200, {"ok": True, "chat_id": chat_id, "aborted": aborted})

    # POST /api/refresh：重置指定本地会话的系统提示词冻结缓存与压缩降级状态
    async def _handle_refresh(self, request: Request) -> Response:
        try:
            body = await self._read_json_body(request)
        except _UnsupportedMediaTypeError as exc:
            return self._json_response(415, {"error": str(exc)})
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            return self._json_response(400, {"error": str(exc)})

        chat_id = str(body.get("chat_id") or "web").strip() or "web"
        if not self.owns(chat_id):
            return self._json_response(403, {"error": f"拒绝刷新非本地网页会话：{chat_id!r}"})
        await self._app.reset_session_prompt(chat_id)
        return self._json_response(200, {"ok": True, "chat_id": chat_id})

    # POST /api/uploads：严格单值 Content-Length、拒 Transfer-Encoding、20 MiB 上限与整长完整性校验后原子落盘
    async def _handle_uploads(self, request: Request) -> Response:
        if request.headers.getlist("transfer-encoding"):
            return self._json_response(
                400,
                {"error": "上传接口不支持 Transfer-Encoding，请提供明确 Content-Length。"},
            )
        cl_values = request.headers.getlist("content-length")
        if len(cl_values) != 1:
            return self._json_response(400, {"error": "必须提供唯一的 Content-Length 请求头。"})
        raw_cl = cl_values[0].strip()
        if not raw_cl or not raw_cl.isascii() or not raw_cl.isdigit():
            return self._json_response(400, {"error": "无效的 Content-Length 请求头。"})
        length = int(raw_cl)
        if length <= 0:
            return self._json_response(400, {"error": "上传内容不能为空。"})
        if length > MAX_ATTACHMENT_BYTES:
            return self._json_response(
                413,
                {"error": f"上传文件大小超过上限（最大 {MAX_ATTACHMENT_BYTES // (1024 * 1024)} MiB）。"},
            )
        raw_x_filename = str(request.headers.get("x-filename") or "").strip()
        if not raw_x_filename:
            return self._json_response(400, {"error": "缺少 X-Filename 请求头。"})
        raw_filename = unquote(raw_x_filename)
        raw_ct = str(request.headers.get("content-type") or "").strip()

        received = 0
        with tempfile.SpooledTemporaryFile(max_size=_UPLOAD_SPOOL_MAX_BYTES, mode="w+b") as spool:
            try:
                async for chunk in request.stream():
                    if not chunk:
                        continue
                    received += len(chunk)
                    if received > MAX_ATTACHMENT_BYTES:
                        return self._json_response(
                            413,
                            {"error": f"上传文件大小超过上限（最大 {MAX_ATTACHMENT_BYTES // (1024 * 1024)} MiB）。"},
                        )
                    if received > length:
                        return self._json_response(400, {"error": "上传请求体超出声明的 Content-Length。"})
                    spool.write(chunk)
            except ClientDisconnect:
                return self._json_response(
                    400,
                    {"error": "上传请求体未完整传输（连接提前中断）。"},
                )

            if received != length:
                return self._json_response(
                    400,
                    {"error": "上传请求体未完整传输（实际字节数少于 Content-Length）。"},
                )
            spool.seek(0)
            try:
                meta = save_uploaded_stream(
                    self._app.memory.workspace_dir,
                    spool,
                    filename=raw_filename,
                    media_type=raw_ct,
                    max_bytes=MAX_ATTACHMENT_BYTES,
                )
            except ValueError as exc:
                return self._json_response(400, {"error": str(exc)})
        return self._json_response(200, meta.to_dict())

    # GET /api/workspace/file：TOCTOU 安全打开工作区文件并以强安全头 + 64 KiB 分块流式下载
    async def _handle_workspace_file(self, request: Request) -> Response:
        raw_rel = request.query_params.get("path") or ""
        if not raw_rel.strip():
            return self._json_response(400, {"error": "缺少文件路径参数 path。"})
        try:
            stream, outbound = open_workspace_file(
                self._app.memory.workspace_dir,
                raw_rel,
                max_bytes=MAX_ATTACHMENT_BYTES,
                data_root=self._app.data_root,
            )
        except ValueError as exc:
            return self._json_response(400, {"error": str(exc)})

        dl_mime = (
            "application/octet-stream"
            if outbound.media_type in _ACTIVE_WEB_MIME_TYPES
            else outbound.media_type
        )

        # 按 64 KiB 分块读取已安全打开的文件描述符并在结束/断连时立即关闭句柄
        async def _file_chunks() -> AsyncIterator[bytes]:
            remaining = outbound.size_bytes
            try:
                while remaining > 0:
                    chunk = stream.read(min(_DOWNLOAD_CHUNK_BYTES, remaining))
                    if not chunk:
                        break
                    remaining -= len(chunk)
                    yield chunk
            finally:
                with contextlib.suppress(OSError):
                    stream.close()

        return _ClosingStreamingResponse(
            _file_chunks(),
            status_code=200,
            media_type=dl_mime,
            headers={
                "Content-Length": str(outbound.size_bytes),
                "Content-Disposition": format_content_disposition_attachment(outbound.filename),
                "Cache-Control": "private, no-store",
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
                "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
            },
        )

    # GET /api/telegram 与 /api/telegram/status：返回脱敏后的 Telegram 主动值班运行态
    async def _handle_telegram_status(self, request: Request) -> Response:
        del request
        controller = self._resolve_telegram_controller()
        if controller is None:
            return self._json_response(200, _unavailable_telegram_status())
        config_path = self._resolve_telegram_config_path(controller)
        saved, saved_token_for_redact, saved_proxy_for_redact = self._read_saved_tg_secrets(
            config_path, controller=controller
        )
        saved_api_for_redact = saved.api_base if saved is not None else ""
        snap = controller.status_snapshot()
        redacted = self._runtime.bus.redactor.redact_value(dict(snap))
        redacted = _redact_value_with_tokens(
            redacted,
            saved_token_for_redact,
            saved_proxy_url=saved_proxy_for_redact,
            saved_api_base=saved_api_for_redact,
            extra_redactor=self._runtime.bus.redactor.redact_text,
        )
        payload = redacted if isinstance(redacted, dict) else {}
        return self._json_response(200, {"available": True, **payload})

    # POST /api/telegram/test：强制经 resolve_telegram_connection_params 防令牌跨址/跨代理转发并全链路脱敏
    async def _handle_telegram_test(self, request: Request) -> Response:
        try:
            body = await self._read_json_body(request)
        except _UnsupportedMediaTypeError as exc:
            return self._json_response(415, {"error": str(exc)})
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            return self._json_response(400, {"error": str(exc)})

        controller = self._resolve_telegram_controller()
        if controller is None:
            return self._json_response(
                503,
                {"error": "当前未启用主动值班运行时（请使用 --enable-proactive 启动）。"},
            )
        config_path = self._resolve_telegram_config_path(controller)
        raw_token_for_redact = _extract_secret_for_redact(body, "bot_token")
        raw_proxy_for_redact = body.get("proxy_url") if isinstance(body.get("proxy_url"), str) else ""
        raw_api_for_redact = body.get("api_base") if isinstance(body.get("api_base"), str) else ""
        saved, saved_token_for_redact, saved_proxy_for_redact = self._read_saved_tg_secrets(
            config_path, controller=controller
        )
        saved_api_for_redact = saved.api_base if saved is not None else ""

        try:
            raw_token = (_opt_str(body, "bot_token") or "").strip()
            proxy_opt = (
                _opt_str(body, "proxy_url")
                if "proxy_url" in body and body["proxy_url"] is not None
                else None
            )
            raw_api = (_opt_str(body, "api_base") or "").strip()
            effective_bot_token, proxy_url, api_base = resolve_telegram_connection_params(
                saved,
                bot_token=raw_token,
                proxy_url=proxy_opt,
                api_base=raw_api,
            )
            if not effective_bot_token:
                raise ValueError("缺少 TELEGRAM_BOT_TOKEN，请先填写 Bot Token。")
            chat_id = (_opt_str(body, "allowed_chat_id") or "").strip() or (
                saved.allowed_chat_id if saved is not None else ""
            )
            send_msg = _opt_bool(body, "send_test_message")
            if bool(send_msg) and (not chat_id or not _NUMERIC_CHAT_ID_RE.fullmatch(chat_id)):
                raise ValueError("发送测试消息时必须填写纯数字 allowed_chat_id。")
            probe_fn = getattr(controller, "test_connection", None)
            if callable(probe_fn):
                result = await probe_fn(
                    bot_token=effective_bot_token,
                    allowed_chat_id=chat_id,
                    proxy_url=proxy_url,
                    api_base=api_base,
                    send_test_message=bool(send_msg) if send_msg is not None else False,
                )
            else:
                result = await self._telegram_probe.test_connection(
                    bot_token=effective_bot_token,
                    allowed_chat_id=chat_id,
                    proxy_url=proxy_url,
                    api_base=api_base,
                    send_test_message=bool(send_msg) if send_msg is not None else False,
                )
        except ValueError as exc:
            return self._json_response(
                400,
                {
                    "error": _redact_error_with_tokens(
                        str(exc),
                        raw_token_for_redact,
                        saved_token_for_redact,
                        proxy_url=raw_proxy_for_redact,
                        saved_proxy_url=saved_proxy_for_redact,
                        api_base=raw_api_for_redact,
                        saved_api_base=saved_api_for_redact,
                        extra_redactor=self._runtime.bus.redactor.redact_text,
                    )
                },
            )
        safe_result = self._runtime.bus.redactor.redact_value(result)
        safe_result = _redact_value_with_tokens(
            safe_result,
            raw_token_for_redact,
            saved_token_for_redact,
            proxy_url=raw_proxy_for_redact,
            saved_proxy_url=saved_proxy_for_redact,
            api_base=raw_api_for_redact,
            saved_api_base=saved_api_for_redact,
            extra_redactor=self._runtime.bus.redactor.redact_text,
        )
        return self._json_response(200, safe_result if isinstance(safe_result, Mapping) else {"ok": False})

    # POST /api/telegram/detect-chat-id：强制经 resolve_telegram_connection_params 守卫并自动识别私聊 ID
    async def _handle_telegram_detect_chat_id(self, request: Request) -> Response:
        try:
            body = await self._read_json_body(request)
        except _UnsupportedMediaTypeError as exc:
            return self._json_response(415, {"error": str(exc)})
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            return self._json_response(400, {"error": str(exc)})

        controller = self._resolve_telegram_controller()
        if controller is None:
            return self._json_response(
                503,
                {"error": "当前未启用主动值班运行时（请使用 --enable-proactive 启动）。"},
            )
        config_path = self._resolve_telegram_config_path(controller)
        raw_token_for_redact = _extract_secret_for_redact(body, "bot_token")
        raw_proxy_for_redact = body.get("proxy_url") if isinstance(body.get("proxy_url"), str) else ""
        raw_api_for_redact = body.get("api_base") if isinstance(body.get("api_base"), str) else ""
        saved, saved_token_for_redact, saved_proxy_for_redact = self._read_saved_tg_secrets(
            config_path, controller=controller
        )
        saved_api_for_redact = saved.api_base if saved is not None else ""

        try:
            raw_token = (_opt_str(body, "bot_token") or "").strip()
            proxy_opt = (
                _opt_str(body, "proxy_url")
                if "proxy_url" in body and body["proxy_url"] is not None
                else None
            )
            raw_api = (_opt_str(body, "api_base") or "").strip()
            effective_bot_token, proxy_url, api_base = resolve_telegram_connection_params(
                saved,
                bot_token=raw_token,
                proxy_url=proxy_opt,
                api_base=raw_api,
            )
            if not effective_bot_token:
                raise ValueError("缺少 TELEGRAM_BOT_TOKEN，请先填写 Bot Token。")
            detect_fn = getattr(controller, "detect_chat_id", None)
            if callable(detect_fn):
                result = await detect_fn(
                    bot_token=effective_bot_token,
                    proxy_url=proxy_url,
                    api_base=api_base,
                )
            else:
                result = await self._telegram_probe.detect_chat_id(
                    bot_token=effective_bot_token,
                    proxy_url=proxy_url,
                    api_base=api_base,
                )
        except ValueError as exc:
            return self._json_response(
                400,
                {
                    "error": _redact_error_with_tokens(
                        str(exc),
                        raw_token_for_redact,
                        saved_token_for_redact,
                        proxy_url=raw_proxy_for_redact,
                        saved_proxy_url=saved_proxy_for_redact,
                        api_base=raw_api_for_redact,
                        saved_api_base=saved_api_for_redact,
                        extra_redactor=self._runtime.bus.redactor.redact_text,
                    )
                },
            )
        safe_result = self._runtime.bus.redactor.redact_value(result)
        safe_result = _redact_value_with_tokens(
            safe_result,
            raw_token_for_redact,
            saved_token_for_redact,
            proxy_url=raw_proxy_for_redact,
            saved_proxy_url=saved_proxy_for_redact,
            api_base=raw_api_for_redact,
            saved_api_base=saved_api_for_redact,
            extra_redactor=self._runtime.bus.redactor.redact_text,
        )
        return self._json_response(200, safe_result if isinstance(safe_result, Mapping) else {"ok": False})

    # POST /api/telegram/setup：合并校验配置（防令牌转发）、0600 热应用并全链路脱敏
    async def _handle_telegram_setup(self, request: Request) -> Response:
        try:
            body = await self._read_json_body(request)
        except _UnsupportedMediaTypeError as exc:
            return self._json_response(415, {"error": str(exc)})
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            return self._json_response(400, {"error": str(exc)})

        controller = self._resolve_telegram_controller()
        if controller is None:
            return self._json_response(
                503,
                {"error": "当前未启用主动值班运行时（请使用 --enable-proactive 启动）。"},
            )
        config_path = self._resolve_telegram_config_path(controller)
        raw_token_for_redact = _extract_secret_for_redact(body, "bot_token")
        raw_proxy_for_redact = body.get("proxy_url") if isinstance(body.get("proxy_url"), str) else ""
        raw_api_for_redact = body.get("api_base") if isinstance(body.get("api_base"), str) else ""
        has_explicit_token = isinstance(body.get("bot_token"), str) and bool(body["bot_token"].strip())
        saved_token_for_redact = ""
        saved_proxy_for_redact = ""
        saved_api_for_redact = ""
        try:
            saved: TelegramStoredConfig | None = None
            try:
                saved = load_telegram_config(config_path)
            except ValueError:
                if not has_explicit_token:
                    raise
            if saved is None:
                mem_raw = getattr(controller, "config", None)
                if isinstance(mem_raw, TelegramStoredConfig):
                    saved = mem_raw
            if saved is not None:
                saved_token_for_redact = saved.bot_token
                saved_proxy_for_redact = saved.proxy_url
                saved_api_for_redact = saved.api_base
            cfg = _build_telegram_config_from_body(body, saved)
            tg_status = await controller.reconfigure(cfg)
            if cfg.enabled:
                wait_probe = getattr(controller, "wait_initial_probe", None)
                if callable(wait_probe):
                    await wait_probe(timeout=5.0)
                    tg_status = controller.status_snapshot()
            watchman_status = await self._runtime.reconfigure_watchman(
                watch_interval=cfg.watch_interval,
                daily_review_time=cfg.daily_review_time,
                watch_max_wakes=cfg.watch_max_wakes,
                enable_watch_probes=cfg.enable_watch_probes,
            )
        except ValueError as exc:
            return self._json_response(
                400,
                {
                    "error": _redact_error_with_tokens(
                        str(exc),
                        raw_token_for_redact,
                        saved_token_for_redact,
                        proxy_url=raw_proxy_for_redact,
                        saved_proxy_url=saved_proxy_for_redact,
                        api_base=raw_api_for_redact,
                        saved_api_base=saved_api_for_redact,
                        extra_redactor=self._runtime.bus.redactor.redact_text,
                    )
                },
            )
        except RuntimeError as exc:
            return self._json_response(
                503,
                {
                    "error": _redact_error_with_tokens(
                        str(exc),
                        raw_token_for_redact,
                        saved_token_for_redact,
                        proxy_url=raw_proxy_for_redact,
                        saved_proxy_url=saved_proxy_for_redact,
                        api_base=raw_api_for_redact,
                        saved_api_base=saved_api_for_redact,
                        extra_redactor=self._runtime.bus.redactor.redact_text,
                    )
                },
            )
        if not self._runtime.bus.closed:
            await self._runtime.bus.publish(
                ConfigReloadRequested(scope="channels", target="telegram", reason="web_setup")
            )
        safe_status = self._runtime.bus.redactor.redact_value(dict(tg_status))
        safe_status = _redact_value_with_tokens(
            safe_status,
            raw_token_for_redact,
            saved_token_for_redact,
            proxy_url=raw_proxy_for_redact,
            saved_proxy_url=saved_proxy_for_redact,
            api_base=raw_api_for_redact,
            saved_api_base=saved_api_for_redact,
            extra_redactor=self._runtime.bus.redactor.redact_text,
        )
        status_dict = safe_status if isinstance(safe_status, dict) else {}
        return self._json_response(
            200,
            {
                "ok": True,
                "telegram": {"available": True, **status_dict},
                "watchman": watchman_status,
            },
        )

    # 读取并脱敏状态摘要（防止事件损坏错误信息暴露敏感路径令牌）
    def _serialize_watch_summary(self) -> dict[str, object]:
        summary = dict(self._app.watch_store.status_summary())
        if isinstance(summary.get("error"), str):
            summary["error"] = self._runtime.bus.redactor.redact_text(summary["error"])
        return summary

    # 读取并序列化 feeds.json 订阅源列表（故障宽容返回空列表与脱敏错误，不拖垮整个值班面板）
    def _serialize_watch_feeds(self) -> tuple[list[dict[str, object]], str]:
        redactor = self._runtime.bus.redactor.redact_text
        try:
            raw_feeds = self._app.watch_store.list_feeds()
        except (ValueError, WatchStoreError) as exc:
            return [], redactor(str(exc))
        items: list[dict[str, object]] = []
        for feed in raw_feeds:
            items.append(
                {
                    "name": redactor(feed.name),
                    "url": redactor(feed.url),
                    "enabled": feed.enabled,
                    "max_items": feed.max_items,
                }
            )
        return items, ""

    # 读取并序列化 inbox.md 待看条目结构化列表（复用 inbox_exact_match_keys 精确防碰撞，供前端逐条一键「已处理」消费）
    def _serialize_watch_inbox_items(self) -> list[dict[str, object]]:
        redactor = self._runtime.bus.redactor.redact_text
        raw_lines = self._app.watch_store.list_inbox_items()
        key_counts: dict[str, int] = {}
        for line in raw_lines:
            for match_key in inbox_exact_match_keys(line):
                key_counts[match_key] = key_counts.get(match_key, 0) + 1
        return [
            _parse_inbox_item_line(
                line,
                index=idx,
                redactor=redactor,
                unique_raw=key_counts.get(line.strip().casefold(), 0) == 1,
            )
            for idx, line in enumerate(raw_lines, start=1)
        ]

    # GET /api/watch：读取嘱托、便签、订阅源、待看条目、指定日期日志/留痕与脱敏事件流（100% 兼容既有字段）
    async def _handle_watch(self, request: Request) -> Response:
        redactor = self._runtime.bus.redactor.redact_text
        raw_date = request.query_params.get("date")
        today_day = self._app.watch_store.now().date()
        if raw_date is None or raw_date == "":
            selected_day = today_day
        else:
            parsed_day = parse_canonical_iso_date(raw_date)
            if parsed_day is None:
                return self._json_response(
                    400,
                    {"error": f"date 参数格式无效（需为 YYYY-MM-DD）：{raw_date!r}"},
                )
            selected_day = parsed_day

        try:
            watch_md = self._app.watch_store.read_watch_instructions()
            inbox_md = redactor(self._app.watch_store.read_inbox())
            notes_md = self._app.watch_store.read_notes()
            inbox_items = self._serialize_watch_inbox_items()
        except (ValueError, WatchStoreError) as exc:
            return self._json_response(400, {"error": redactor(str(exc))})

        day_log = ""
        log_entries: list[dict[str, object]] = []
        log_error = ""
        try:
            raw_day_log = self._app.watch_store.read_day_log(selected_day)
            day_log = redactor(raw_day_log)
            log_entries = _parse_watch_day_log_entries(raw_day_log, redactor=redactor)
        except (ValueError, WatchStoreError) as exc:
            log_error = redactor(str(exc))

        feeds, feeds_error = self._serialize_watch_feeds()

        day_events: list[dict[str, object]] = []
        events_error = ""
        try:
            raw_events = self._app.watch_store.read_day_events(
                selected_day,
                limit=_MAX_WATCH_DAY_EVENTS,
            )
            for ev in raw_events:
                safe_url = _safe_http_url_or_empty(ev.url)
                if safe_url:
                    safe_url = _safe_http_url_or_empty(redactor(safe_url))
                day_events.append(
                    {
                        "id": ev.id,
                        "source": redactor(ev.source),
                        "at": ev.at,
                        "title": redactor(ev.title),
                        "text": _clip_redacted_text(
                            ev.text,
                            redactor=redactor,
                            max_chars=_MAX_WATCH_EVENT_TEXT_CHARS,
                        ),
                        "url": safe_url,
                    }
                )
        except (ValueError, WatchStoreError) as exc:
            events_error = redactor(str(exc))

        payload: dict[str, object] = {
            "watch_md": watch_md,
            "inbox_md": inbox_md,
            "day_log": day_log,
            "today": today_day.isoformat(),
            "selected_date": selected_day.isoformat(),
            "notes_md": notes_md,
            "feeds": feeds,
            "inbox_items": inbox_items,
            "day_events": day_events,
            "log_entries": log_entries,
            "summary": self._serialize_watch_summary(),
            "watchman": self._runtime.watchman_status_snapshot(),
        }
        if log_error:
            payload["log_error"] = log_error
        if feeds_error:
            payload["feeds_error"] = feeds_error
        if events_error:
            payload["events_error"] = events_error
        return self._json_response(200, payload)

    # POST /api/watch/instructions：原子保存 WATCH.md（64 KiB 上限与防软链）并广播 watch 失效事件
    async def _handle_watch_instructions(self, request: Request) -> Response:
        try:
            body = await self._read_json_body(request)
        except _UnsupportedMediaTypeError as exc:
            return self._json_response(415, {"error": str(exc)})
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            return self._json_response(400, {"error": str(exc)})

        redactor = self._runtime.bus.redactor.redact_text
        content = body.get("content")
        if not isinstance(content, str):
            return self._json_response(400, {"error": "content 必须是字符串。"})
        try:
            saved_md = self._app.watch_store.write_watch_instructions(content)
        except (ValueError, WatchStoreError) as exc:
            return self._json_response(400, {"error": redactor(str(exc))})
        if not self._runtime.bus.closed:
            await self._runtime.bus.publish(StateChanged(scope="watch", detail="instructions_updated"))
        return self._json_response(
            200,
            {
                "ok": True,
                "watch_md": saved_md,
                "summary": self._serialize_watch_summary(),
            },
        )

    # POST /api/watch/notes：原子保存 notes.md（32 KiB 上限与防软链）并广播 watch 失效事件
    async def _handle_watch_notes(self, request: Request) -> Response:
        try:
            body = await self._read_json_body(request)
        except _UnsupportedMediaTypeError as exc:
            return self._json_response(415, {"error": str(exc)})
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            return self._json_response(400, {"error": str(exc)})

        redactor = self._runtime.bus.redactor.redact_text
        content = body.get("content")
        if not isinstance(content, str):
            return self._json_response(400, {"error": "content 必须是字符串。"})
        try:
            saved_notes = self._app.watch_store.write_notes(content)
        except (ValueError, WatchStoreError) as exc:
            return self._json_response(400, {"error": redactor(str(exc))})
        if not self._runtime.bus.closed:
            await self._runtime.bus.publish(StateChanged(scope="watch", detail="notes_updated"))
        return self._json_response(
            200,
            {
                "ok": True,
                "notes_md": saved_notes,
                "summary": self._serialize_watch_summary(),
            },
        )

    # POST /api/watch/feeds：新增或移除 RSS/Atom 订阅源（复用离线 SSRF/FQDN/凭据/去重/防软链校验）并广播 watch 失效事件
    async def _handle_watch_feeds(self, request: Request) -> Response:
        try:
            body = await self._read_json_body(request)
        except _UnsupportedMediaTypeError as exc:
            return self._json_response(415, {"error": str(exc)})
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            return self._json_response(400, {"error": str(exc)})

        redactor = self._runtime.bus.redactor.redact_text
        try:
            action = (_opt_str(body, "action") or "").strip().lower()
            name = (_opt_str(body, "name") or "").strip()
            url = (_opt_str(body, "url") or "").strip()
            if action == "add":
                added = self._app.watch_store.add_feed(name, url)
                detail = f"feed_added:{added.name}"
            elif action == "remove":
                target = name or url
                if not target:
                    raise ValueError("删除订阅源时必须提供 name 或 url。")
                removed = self._app.watch_store.remove_feed(target)
                detail = f"feed_removed:{removed.name}"
            else:
                raise ValueError("action 仅支持 add 或 remove。")
            feeds, feeds_error = self._serialize_watch_feeds()
            if feeds_error:
                raise WatchStoreError(feeds_error)
        except (ValueError, WatchStoreError) as exc:
            return self._json_response(400, {"error": redactor(str(exc))})

        if not self._runtime.bus.closed:
            await self._runtime.bus.publish(StateChanged(scope="watch", detail=detail))
        return self._json_response(
            200,
            {
                "ok": True,
                "feeds": feeds,
                "summary": self._serialize_watch_summary(),
            },
        )

    # POST /api/watch/inbox/resolve：按 1-based 编号或唯一关键词消解 inbox.md 待看条目并广播 watch 失效事件
    async def _handle_watch_inbox_resolve(self, request: Request) -> Response:
        try:
            body = await self._read_json_body(request)
        except _UnsupportedMediaTypeError as exc:
            return self._json_response(415, {"error": str(exc)})
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            return self._json_response(400, {"error": str(exc)})

        redactor = self._runtime.bus.redactor.redact_text
        try:
            query = _opt_str(body, "query")
            if query is None or not query.strip():
                raise ValueError("query 必须是非空字符串。")
            removed_line = self._app.watch_store.remove_inbox_item(query)
            inbox_md = redactor(self._app.watch_store.read_inbox())
            inbox_items = self._serialize_watch_inbox_items()
        except (ValueError, WatchStoreError) as exc:
            return self._json_response(400, {"error": redactor(str(exc))})

        if not self._runtime.bus.closed:
            await self._runtime.bus.publish(StateChanged(scope="watch", detail="inbox_resolved"))
        return self._json_response(
            200,
            {
                "ok": True,
                "removed": redactor(removed_line),
                "inbox_md": inbox_md,
                "inbox_items": inbox_items,
                "summary": self._serialize_watch_summary(),
            },
        )

    # GET /api/jobs：查询全部或仅生效中的持久化定时提醒任务（按跨通道隐私边界掩码外部会话与脱敏凭据）
    async def _handle_jobs(self, request: Request) -> Response:
        active_only = (request.query_params.get("active_only") or "0").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        opaque_prefixes = self._runtime.channels.opaque_chat_prefixes()
        prefix_re = _build_web_opaque_prefix_re(opaque_prefixes)
        jobs = sorted(
            self._app.schedule_store.list_jobs(active_only=active_only),
            key=lambda j: (j.status != "active", j.next_run_at, j.job_id),
        )
        return self._json_response(
            200,
            {
                "jobs": [
                    self._sanitize_job(
                        j.to_dict(),
                        opaque_prefixes=opaque_prefixes,
                        prefix_re=prefix_re,
                    )
                    for j in jobs
                ]
            },
        )

    # POST /api/jobs/cancel：取消指定定时任务并广播 jobs 失效事件（禁止显式指定外部 chat_id 探测并脱敏返回体）
    async def _handle_jobs_cancel(self, request: Request) -> Response:
        try:
            body = await self._read_json_body(request)
        except _UnsupportedMediaTypeError as exc:
            return self._json_response(415, {"error": str(exc)})
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            return self._json_response(400, {"error": str(exc)})

        opaque_prefixes = self._runtime.channels.opaque_chat_prefixes()
        prefix_re = _build_web_opaque_prefix_re(opaque_prefixes)
        raw_job_id = body.get("job_id")
        job_id = raw_job_id.strip() if isinstance(raw_job_id, str) else ""
        if not job_id:
            return self._json_response(400, {"error": "job_id 不能为空。"})

        raw_chat = body.get("chat_id")
        if raw_chat is not None and not isinstance(raw_chat, str):
            return self._json_response(400, {"error": "chat_id 必须是字符串。"})
        explicit_chat = raw_chat.strip() if isinstance(raw_chat, str) else ""
        if explicit_chat and not self._is_local_chat_id(explicit_chat, opaque_prefixes):
            return self._json_response(403, {"error": "拒绝直接指定非本地网页会话取消任务。"})

        try:
            existing_job = self._app.schedule_store.get_job(job_id)
        except KeyError as exc:
            return self._json_response(
                404,
                {"error": self._scrub_text_for_web(str(exc), prefix_re=prefix_re)},
            )
        target_chat_id = explicit_chat if explicit_chat else existing_job.chat_id
        try:
            cancelled = self._app.schedule_store.cancel_job(job_id, chat_id=target_chat_id)
        except ValueError as exc:
            return self._json_response(
                400,
                {"error": self._scrub_text_for_web(str(exc), prefix_re=prefix_re)},
            )
        if not self._runtime.bus.closed:
            await self._runtime.bus.publish(
                StateChanged(scope="jobs", chat_id=cancelled.chat_id, detail=f"cancelled:{cancelled.job_id}")
            )
        return self._json_response(
            200,
            {
                "ok": True,
                "job": self._sanitize_job(
                    cancelled.to_dict(),
                    opaque_prefixes=opaque_prefixes,
                    prefix_re=prefix_re,
                ),
            },
        )

    # 未知路由统一返回 404 JSON 错误
    async def _handle_not_found(self, request: Request) -> Response:
        return self._json_response(404, {"error": f"未知接口：{request.url.path}"})
