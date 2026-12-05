"""Layer 3 统一观察事件采集器：JSONL 增量流、受控脚本探针、纯标准库 RSS/Atom 与本地到期扫描（PRO-001 / PRO-004）。"""
from __future__ import annotations

import hashlib
import http.client
import ipaddress
import json
import os
import re
import signal
import socket
import ssl
import stat
import subprocess
import sys
import threading
import time
import unicodedata
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import BinaryIO, Literal
from urllib.parse import quote, urljoin, urlparse, urlsplit

from personal_assistant.ai import AbortSignal, StreamAbortedError
from personal_assistant.ai.providers.http import redact_error_tokens
from personal_assistant.assistant.memory_lifecycle import extract_until_date, parse_memory_bullet
from personal_assistant.assistant.schedule_store import parse_shanghai_datetime, to_shanghai_datetime
from personal_assistant.assistant.watch_store import WatchEventDraft, WatchStore, normalize_event_url
from personal_assistant.shared.primitives import (
    parse_iso_date,
    require_non_negative_float,
    require_positive_int,
)

CollectStatus = Literal["ok", "empty", "skipped", "failed"]
FeedFetchFn = Callable[[str, float, int, AbortSignal | None], bytes]

MAX_JSONL_READ_BYTES = 1024 * 1024
MAX_PROBE_OUTPUT_BYTES = 256 * 1024
MAX_FEED_BYTES = 2 * 1024 * 1024
MAX_FEED_REDIRECTS = 5
DEFAULT_PROBE_TIMEOUT_SECONDS = 30.0
DEFAULT_FEED_TIMEOUT_SECONDS = 15.0
DEFAULT_DEADLINE_LOOKAHEAD_DAYS = 3

_FEED_USER_AGENT = "MyHelperWatch/1.0 (+stdlib-rss)"
_LOCAL_HOST_SUFFIXES = (".local", ".localhost", ".internal")
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_SECRET_ENV_MARKERS = ("TOKEN", "SECRET", "API_KEY", "PASSWORD", "CREDENTIAL", "AUTH")
_XML_UNSAFE_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)
_STUDY_TOPIC_PREFIX = "# 学习卡片："
_STUDY_META_RE = re.compile(
    r"^- 掌握度:\s*(?:again|hard|good|easy)\s*\|\s*复习次数:\s*\d+\s*\|\s*间隔天数:\s*\d+\s*\|\s*下次复习:\s*(\d{4}-\d{2}-\d{2})\s*\|"
)

__all__ = [
    "CollectStatus",
    "FeedFetchFn",
    "SourceCollectReport",
    "collect_all_sources",
    "collect_jsonl_sources",
    "collect_local_signals",
    "collect_rss_feeds",
    "collect_script_probes",
    "parse_feed_xml",
]


# 单个观察源的采集执行报告（严守 PRO-001：明确区分 ok / empty / skipped / failed，绝不将故障伪装为空）
@dataclass(frozen=True)
class SourceCollectReport:
    source: str
    status: CollectStatus
    emitted: int = 0
    deduped: int = 0
    detail: str = ""


# 轻量 HTML 纯文本提取器：剥离 RSS/Atom 摘要中的标签噪声并折叠空白
class _PlainTextHTMLParser(HTMLParser):
    # 初始化文本片段缓冲列表
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []

    # 收集普通字符内容
    def handle_data(self, data: str) -> None:
        if data:
            self._parts.append(data)

    # 合并并规范化输出单段摘要文本
    def text(self) -> str:
        return " ".join(" ".join(self._parts).split())


# 将可能包含 HTML 标签的摘要正文清洗为干净纯文本
def _strip_html(raw: str, *, max_chars: int = 800) -> str:
    parser = _PlainTextHTMLParser()
    parser.feed(raw or "")
    parser.close()
    return parser.text()[:max_chars]


# 从 JSON 对象严格解析单条事件草稿（供 sources/*.jsonl 与脚本探针 stdout 共用）
def _parse_json_event_draft(raw_line: str, *, default_source: str) -> WatchEventDraft:
    decoded = json.loads(raw_line)
    if not isinstance(decoded, dict):
        raise ValueError("JSON 事件行必须为对象。")
    fields: dict[str, str] = {}
    for key in ("source", "title", "text", "url", "state", "key", "at"):
        if key not in decoded or decoded[key] is None:
            fields[key] = ""
            continue
        val = decoded[key]
        if not isinstance(val, str):
            raise ValueError(f"事件字段 {key!r} 必须为字符串，收到 {type(val).__name__}。")
        fields[key] = val.strip()
    title = fields["title"] or fields["text"][:160]
    if not title:
        raise ValueError("事件缺少非空 title 或 text 字段。")
    clean_url = normalize_event_url(fields["url"])
    clean_at = parse_shanghai_datetime(fields["at"], field_name="at").isoformat() if fields["at"] else ""
    return WatchEventDraft(
        source=default_source,
        title=title,
        text=fields["text"],
        url=clean_url,
        state=fields["state"],
        key=fields["key"],
        at=clean_at,
    )


# 增量采集 data/workspace/watch/sources/*.jsonl：按字节偏移与 inode 检测截断/轮转，仅消费完整换行记录
def collect_jsonl_sources(
    store: WatchStore,
    *,
    now: datetime | None = None,
    abort_signal: AbortSignal | None = None,
) -> list[SourceCollectReport]:
    if not store.sources_dir.exists() or store.sources_dir.is_symlink():
        return []
    ref_now = to_shanghai_datetime(now) if now is not None else store.now()
    reports: list[SourceCollectReport] = []

    for path in sorted(store.sources_dir.iterdir()):
        if not path.name.endswith(".jsonl"):
            continue
        src = f"jsonl:{path.stem}"
        if abort_signal is not None and abort_signal.aborted:
            reports.append(SourceCollectReport(source=src, status="skipped", detail="已收到取消信号"))
            break
        if path.is_symlink() or not path.is_file():
            reports.append(SourceCollectReport(source=src, status="failed", detail="拒绝符号链接或非普通文件"))
            continue
        try:
            st = path.stat()
            prev_offset, prev_inode = store.get_jsonl_offset(path.name)
            start_offset = 0 if (prev_inode != st.st_ino or st.st_size < prev_offset) else prev_offset
            if st.st_size == start_offset:
                reports.append(SourceCollectReport(source=src, status="empty", detail="无新增行"))
                continue
            with path.open("rb") as fh:
                fh.seek(start_offset)
                chunk = fh.read(MAX_JSONL_READ_BYTES)
        except OSError as exc:
            reports.append(SourceCollectReport(source=src, status="failed", detail=f"读取失败：{exc}"))
            continue

        last_nl = chunk.rfind(b"\n")
        if last_nl < 0:
            if len(chunk) >= MAX_JSONL_READ_BYTES:
                reports.append(SourceCollectReport(source=src, status="failed", detail="单行超过 1MB 上限"))
            else:
                reports.append(SourceCollectReport(source=src, status="empty", detail="等待完整换行结束"))
            continue

        complete_bytes = chunk[: last_nl + 1]
        new_offset = start_offset + len(complete_bytes)
        drafts: list[WatchEventDraft] = []
        bad_lines = 0
        for raw_line in complete_bytes.decode("utf-8", errors="replace").splitlines():
            clean = raw_line.strip()
            if not clean:
                continue
            try:
                drafts.append(_parse_json_event_draft(clean, default_source=src))
            except (json.JSONDecodeError, ValueError):
                bad_lines += 1

        emitted = store.emit_many(drafts, now=ref_now) if drafts else []
        store.set_jsonl_offset(path.name, offset=new_offset, inode=st.st_ino)
        deduped = len(drafts) - len(emitted)
        if bad_lines > 0:
            reports.append(
                SourceCollectReport(
                    source=src,
                    status="failed",
                    emitted=len(emitted),
                    deduped=deduped,
                    detail=f"{bad_lines} 条非法 JSONL 记录已跳过",
                )
            )
        elif emitted:
            reports.append(SourceCollectReport(source=src, status="ok", emitted=len(emitted), deduped=deduped))
        else:
            reports.append(SourceCollectReport(source=src, status="empty", deduped=deduped))
    return reports


# 构造供脚本探针使用的净化环境变量（剥离各类 API Key、Token 与密码，防止探针意外外泄凭据）
def _sanitized_probe_env() -> dict[str, str]:
    clean: dict[str, str] = {}
    for key, val in os.environ.items():
        upper = key.upper()
        if any(marker in upper for marker in _SECRET_ENV_MARKERS):
            continue
        clean[key] = val
    return clean


# 在独立进程组中执行单个受控探针脚本，支持超时与 AbortSignal 整组强杀，以及有界输出读取防管道死锁
def _run_probe_process(
    argv: list[str],
    *,
    cwd: Path,
    timeout_seconds: float,
    abort_signal: AbortSignal | None,
) -> tuple[int | None, bytes, bytes, str]:
    proc = subprocess.Popen(
        argv,
        cwd=str(cwd),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=_sanitized_probe_env(),
        start_new_session=True,
    )
    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []

    # 后台读取流并封顶字节数，读完上限后继续排空防止子进程写阻塞
    def _drain(stream: BinaryIO | None, bucket: list[bytes], limit: int) -> None:
        if stream is None:
            return
        total = 0
        while True:
            data = stream.read(4096)
            if not data:
                break
            if total < limit:
                take = data[: limit - total]
                bucket.append(take)
                total += len(take)

    # 强制终止整个探针进程组，杜绝孤儿孙进程残留
    def _kill_group() -> None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError:
            proc.kill()

    t_out = threading.Thread(target=_drain, args=(proc.stdout, out_chunks, MAX_PROBE_OUTPUT_BYTES), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, err_chunks, 16 * 1024), daemon=True)
    t_out.start()
    t_err.start()
    unsub = abort_signal.subscribe(_kill_group) if abort_signal is not None else None
    deadline = time.monotonic() + timeout_seconds
    reason = ""
    try:
        while proc.poll() is None:
            if abort_signal is not None and abort_signal.aborted:
                _kill_group()
                reason = "aborted"
                break
            if time.monotonic() >= deadline:
                _kill_group()
                reason = "timeout"
                break
            time.sleep(0.02)
        proc.wait(timeout=2.0)
        if not reason and abort_signal is not None and abort_signal.aborted:
            reason = "aborted"
    finally:
        if unsub is not None:
            unsub()
        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()
    return proc.returncode, b"".join(out_chunks), b"".join(err_chunks), reason


# 受控执行 data/workspace/watch/sources/*.py 与 *.sh 探针（显式开启 + 必须 chmod +x 且属主匹配，防 LLM write_file RCE）
def collect_script_probes(
    store: WatchStore,
    *,
    enable_probes: bool = False,
    timeout_seconds: float = DEFAULT_PROBE_TIMEOUT_SECONDS,
    now: datetime | None = None,
    abort_signal: AbortSignal | None = None,
) -> list[SourceCollectReport]:
    timeout_val = require_non_negative_float(timeout_seconds, "timeout_seconds")
    if timeout_val <= 0:
        raise ValueError("timeout_seconds 必须大于 0。")
    if not store.sources_dir.exists() or store.sources_dir.is_symlink():
        return []
    ref_now = to_shanghai_datetime(now) if now is not None else store.now()
    ref_day_str = ref_now.date().isoformat()
    reports: list[SourceCollectReport] = []

    for path in sorted(store.sources_dir.iterdir()):
        if path.suffix not in {".py", ".sh"}:
            continue
        src = f"probe:{path.stem}"
        if abort_signal is not None and abort_signal.aborted:
            reports.append(SourceCollectReport(source=src, status="skipped", detail="已收到取消信号"))
            break
        if not enable_probes:
            reports.append(SourceCollectReport(source=src, status="skipped", detail="未开启脚本探针执行"))
            continue
        if path.is_symlink() or not path.is_file():
            reports.append(SourceCollectReport(source=src, status="failed", detail="拒绝符号链接或非普通文件"))
            continue
        try:
            st = path.stat()
        except OSError as exc:
            reports.append(SourceCollectReport(source=src, status="failed", detail=f"无法检查权限：{exc}"))
            continue
        if not (st.st_mode & stat.S_IXUSR):
            reports.append(
                SourceCollectReport(source=src, status="skipped", detail="脚本未设置可执行权限（chmod +x），已跳过")
            )
            continue
        if hasattr(os, "getuid") and (st.st_uid != os.getuid() or bool(st.st_mode & stat.S_IWOTH)):
            reports.append(
                SourceCollectReport(source=src, status="failed", detail="脚本属主不匹配或全局可写，拒绝执行")
            )
            continue

        argv = [sys.executable, str(path)] if path.suffix == ".py" else ["/bin/sh", str(path)]
        rc, raw_out, raw_err, stop_reason = _run_probe_process(
            argv,
            cwd=store.watch_dir,
            timeout_seconds=timeout_val,
            abort_signal=abort_signal,
        )
        if stop_reason == "aborted":
            reports.append(SourceCollectReport(source=src, status="skipped", detail="执行期间收到取消信号"))
            break
        if stop_reason == "timeout" or rc != 0:
            err_snip = redact_error_tokens(raw_err.decode("utf-8", errors="replace").strip())[:400]
            detail = (
                f"执行超过 {timeout_val:.1f}s 已强制终止"
                if stop_reason == "timeout"
                else f"退出码 {rc}" + (f"：{err_snip}" if err_snip else "")
            )
            # ADR 0151：探针故障本身转为按日去重事件交回观察流，同一天最多记一次
            err_emitted = store.emit_many(
                [
                    WatchEventDraft(
                        source=src,
                        title=f"探针 {path.name} 执行失败",
                        text=detail,
                        key=f"probe-error:{path.stem}:{ref_day_str}",
                    )
                ],
                now=ref_now,
            )
            reports.append(SourceCollectReport(source=src, status="failed", emitted=len(err_emitted), detail=detail))
            continue

        drafts: list[WatchEventDraft] = []
        bad_lines = 0
        for raw_line in raw_out.decode("utf-8", errors="replace").splitlines():
            clean = raw_line.strip()
            if not clean:
                continue
            if clean.startswith("{"):
                try:
                    drafts.append(_parse_json_event_draft(clean, default_source=src))
                except (json.JSONDecodeError, ValueError):
                    bad_lines += 1
            else:
                drafts.append(WatchEventDraft(source=src, title=clean[:300], text=clean if len(clean) > 300 else ""))
        emitted = store.emit_many(drafts, now=ref_now) if drafts else []
        deduped = len(drafts) - len(emitted)
        if bad_lines > 0:
            reports.append(
                SourceCollectReport(
                    source=src,
                    status="failed",
                    emitted=len(emitted),
                    deduped=deduped,
                    detail=f"{bad_lines} 条非法 JSON 输出行已跳过",
                )
            )
        elif emitted:
            reports.append(SourceCollectReport(source=src, status="ok", emitted=len(emitted), deduped=deduped))
        else:
            reports.append(SourceCollectReport(source=src, status="empty", deduped=deduped))
    return reports


# 判断单个 IP 是否为合法公网地址（阻断私网、回环、链路本地、多播、NAT64 与隧道地址防 SSRF）
def _is_public_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip_obj, ipaddress.IPv4Address):
        return ip_obj.is_global and not ip_obj.is_multicast
    if ip_obj.ipv4_mapped is not None:
        return _is_public_ip(ip_obj.ipv4_mapped)
    return (
        ip_obj.is_global
        and not ip_obj.is_multicast
        and not ip_obj.is_reserved
        and ip_obj.sixtofour is None
        and ip_obj.teredo is None
        and not ip_obj.compressed.lower().startswith("64:ff9b:")
    )


# 校验并解析公开 http/https 订阅源地址，返回 (clean_url, host, port, pinned_ip)
def _resolve_public_feed_url(url: str) -> tuple[str, str, int, str]:
    clean = str(url or "").strip()
    if not clean or any(ch in clean for ch in ("\x00", "\r", "\n")):
        raise ValueError("订阅源 URL 非法。")
    parsed = urlparse(clean)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise ValueError(f"订阅源仅允许 http/https 协议：{parsed.scheme!r}")
    host = unicodedata.normalize("NFKC", (parsed.hostname or "").strip()).lower()
    clean_host = host.rstrip(".")
    if not clean_host or clean_host == "localhost" or clean_host.endswith(_LOCAL_HOST_SUFFIXES):
        raise ValueError(f"拒绝访问本机或内网订阅地址：{host}")
    port = parsed.port or (443 if scheme == "https" else 80)
    try:
        literal = ipaddress.ip_address(clean_host)
    except ValueError:
        literal = None
    if literal is not None:
        if not _is_public_ip(literal):
            raise ValueError(f"拒绝访问私网或回环地址：{clean_host}")
        return clean, clean_host, port, str(literal)
    ascii_host = clean_host.encode("idna").decode("ascii")
    infos = socket.getaddrinfo(ascii_host, port, type=socket.SOCK_STREAM)
    pinned = ""
    for info in infos:
        addr = str(info[4][0])
        ip_obj = ipaddress.ip_address(addr)
        if not _is_public_ip(ip_obj):
            raise ValueError(f"域名解析到非公网地址，已阻断 SSRF：{clean_host}")
        if not pinned:
            pinned = addr
    if not pinned:
        raise ValueError(f"无法解析订阅域名：{clean_host}")
    return clean, ascii_host, port, pinned


# 纯标准库直连抓取公开 RSS/Atom 源（DNS Pinning 防 SSRF、有界下载、重定向上限与协同取消）
def _default_fetch_feed(
    url: str,
    timeout_seconds: float,
    max_bytes: int,
    abort_signal: AbortSignal | None,
) -> bytes:
    current_url = url
    deadline = time.monotonic() + timeout_seconds
    for _ in range(MAX_FEED_REDIRECTS + 1):
        if abort_signal is not None and abort_signal.aborted:
            raise StreamAbortedError(abort_signal.reason or "订阅抓取已取消")
        clean_url, host, port, pinned_ip = _resolve_public_feed_url(current_url)
        parts = urlsplit(clean_url)
        scheme = parts.scheme.lower()
        target = quote(parts.path or "/", safe="/:@!$&'()*+,;=-._~%")
        if parts.query:
            target += "?" + quote(parts.query, safe="=&/:@!$'*+,;=-._~%")
        remaining = max(0.5, deadline - time.monotonic())
        raw_sock = socket.create_connection((pinned_ip, port), timeout=remaining)
        conn: http.client.HTTPConnection
        if scheme == "https":
            ctx = ssl.create_default_context()
            try:
                tls_sock = ctx.wrap_socket(raw_sock, server_hostname=host)
            except Exception:
                raw_sock.close()
                raise
            conn = http.client.HTTPSConnection(host, port=port, timeout=remaining, context=ctx)
            conn.sock = tls_sock
        else:
            conn = http.client.HTTPConnection(host, port=port, timeout=remaining)
            conn.sock = raw_sock

        # 取消信号触发时立即关闭底层套接字打断阻塞读
        def _abort_sock() -> None:
            try:
                if conn.sock is not None:
                    conn.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                conn.close()
            except OSError:
                pass

        unsub = abort_signal.subscribe(_abort_sock) if abort_signal is not None else None
        try:
            host_header = host if (scheme == "http" and port == 80) or (scheme == "https" and port == 443) else f"{host}:{port}"
            conn.request("GET", target, headers={"Host": host_header, "User-Agent": _FEED_USER_AGENT})
            resp = conn.getresponse()
            if resp.status in _REDIRECT_STATUSES:
                loc = (resp.getheader("Location") or "").strip()
                if not loc:
                    raise OSError(f"HTTP {resp.status} 缺少 Location 头")
                current_url = urljoin(clean_url, loc)
                continue
            if resp.status >= 400:
                raise OSError(f"HTTP {resp.status} {resp.reason}")
            buf = bytearray()
            while True:
                if abort_signal is not None and abort_signal.aborted:
                    raise StreamAbortedError(abort_signal.reason or "订阅抓取已取消")
                if time.monotonic() > deadline:
                    raise TimeoutError("读取订阅响应超时")
                if conn.sock is not None:
                    conn.sock.settimeout(max(0.2, deadline - time.monotonic()))
                chunk = resp.read(16384)
                if not chunk:
                    break
                buf.extend(chunk)
                if len(buf) > max_bytes:
                    raise ValueError(f"订阅响应超过 {max_bytes} 字节上限")
            return bytes(buf)
        finally:
            if unsub is not None:
                unsub()
            conn.close()
    raise OSError(f"订阅源重定向超过 {MAX_FEED_REDIRECTS} 次上限")


# 剥离 XML 命名空间前缀返回小写本地标签名
def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower() if "}" in tag else tag.lower()


# 查找节点下第一个匹配本地标签名的子元素文本
def _child_text(node: ET.Element, *names: str) -> str:
    wanted = set(names)
    for child in node:
        if _local_tag(child.tag) in wanted:
            text = "".join(child.itertext()).strip()
            if text:
                return text
    return ""


# 宽松解析 RSS RFC-2822 或 Atom ISO-8601 发布时间，失败时返回空串交由存储层使用当前时刻
def _parse_feed_timestamp(raw: str) -> str:
    clean = raw.strip()
    if not clean:
        return ""
    try:
        return parse_shanghai_datetime(clean).isoformat()
    except ValueError:
        pass
    try:
        return to_shanghai_datetime(parsedate_to_datetime(clean)).isoformat()
    except (TypeError, ValueError):
        return ""


# 纯标准库解析 RSS 2.0 与 Atom 1.0 XML 字节为统一 WatchEventDraft 列表（拒绝 DOCTYPE/ENTITY 防 XXE）
def parse_feed_xml(
    raw_bytes: bytes,
    *,
    source_name: str,
    max_items: int = 10,
) -> list[WatchEventDraft]:
    limit = require_positive_int(max_items, "max_items")
    text = raw_bytes.decode("utf-8", errors="replace").lstrip("\ufeff")
    if _XML_UNSAFE_RE.search(text):
        raise ValueError("拒绝包含 DOCTYPE 或 ENTITY 声明的不安全 XML 订阅源。")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise ValueError(f"XML 订阅解析失败：{exc}") from exc

    root_tag = _local_tag(root.tag)
    drafts: list[WatchEventDraft] = []

    if root_tag == "rss" or root_tag == "rdf":
        items = [el for el in root.iter() if _local_tag(el.tag) == "item"]
        for item in items[:limit]:
            title = _strip_html(_child_text(item, "title"), max_chars=240)
            link = _child_text(item, "link")
            summary = _strip_html(_child_text(item, "description", "encoded", "summary"), max_chars=800)
            guid = _child_text(item, "guid") or link
            pub_at = _parse_feed_timestamp(_child_text(item, "pubdate", "date", "updated"))
            if not title and not summary:
                continue
            resolved_title = title or summary[:160]
            stable_key = guid or hashlib.sha256(f"{resolved_title}|{link}".encode("utf-8")).hexdigest()[:24]
            drafts.append(
                WatchEventDraft(
                    source=source_name,
                    title=resolved_title,
                    text=summary,
                    url=link if link.lower().startswith(("http://", "https://")) else "",
                    key=stable_key,
                    at=pub_at,
                )
            )
        return drafts

    if root_tag == "feed":
        entries = [el for el in root if _local_tag(el.tag) == "entry"]
        for entry in entries[:limit]:
            title = _strip_html(_child_text(entry, "title"), max_chars=240)
            link = ""
            for child in entry:
                if _local_tag(child.tag) == "link":
                    href = (child.attrib.get("href") or "").strip()
                    rel = (child.attrib.get("rel") or "alternate").strip().lower()
                    if href and (rel == "alternate" or not link):
                        link = href
                        if rel == "alternate":
                            break
            summary = _strip_html(_child_text(entry, "summary", "content"), max_chars=800)
            entry_id = _child_text(entry, "id") or link
            pub_at = _parse_feed_timestamp(_child_text(entry, "updated", "published"))
            if not title and not summary:
                continue
            resolved_title = title or summary[:160]
            stable_key = entry_id or hashlib.sha256(f"{resolved_title}|{link}".encode("utf-8")).hexdigest()[:24]
            drafts.append(
                WatchEventDraft(
                    source=source_name,
                    title=resolved_title,
                    text=summary,
                    url=link if link.lower().startswith(("http://", "https://")) else "",
                    key=stable_key,
                    at=pub_at,
                )
            )
        return drafts

    raise ValueError(f"不支持的订阅根标签：{root.tag!r}（仅支持 RSS 2.0 / Atom 1.0）。")


# 读取 sources/feeds.json 并逐源拉取解析 RSS/Atom 订阅，单源故障隔离上报不影响其他源
def collect_rss_feeds(
    store: WatchStore,
    *,
    fetch_fn: FeedFetchFn | None = None,
    timeout_seconds: float = DEFAULT_FEED_TIMEOUT_SECONDS,
    now: datetime | None = None,
    abort_signal: AbortSignal | None = None,
) -> list[SourceCollectReport]:
    feeds_path = store.sources_dir / "feeds.json"
    if not feeds_path.exists():
        return []
    if feeds_path.is_symlink() or not feeds_path.is_file():
        return [SourceCollectReport(source="rss:feeds.json", status="failed", detail="feeds.json 不能为符号链接")]
    try:
        decoded = json.loads(feeds_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return [SourceCollectReport(source="rss:feeds.json", status="failed", detail=f"feeds.json 损坏：{exc}")]
    if not isinstance(decoded, dict) or not isinstance(decoded.get("feeds"), list):
        return [SourceCollectReport(source="rss:feeds.json", status="failed", detail="feeds.json 必须包含 feeds 数组")]

    fetcher = fetch_fn if fetch_fn is not None else _default_fetch_feed
    ref_now = to_shanghai_datetime(now) if now is not None else store.now()
    reports: list[SourceCollectReport] = []

    for idx, entry in enumerate(decoded["feeds"]):
        if not isinstance(entry, dict):
            reports.append(SourceCollectReport(source=f"rss:#{idx}", status="failed", detail="订阅项必须为对象"))
            continue
        raw_name = entry.get("name")
        raw_url = entry.get("url")
        if not isinstance(raw_name, str) or not raw_name.strip() or not isinstance(raw_url, str) or not raw_url.strip():
            reports.append(SourceCollectReport(source=f"rss:#{idx}", status="failed", detail="订阅项缺少有效 name 或 url"))
            continue
        src = f"rss:{raw_name.strip()}"
        if abort_signal is not None and abort_signal.aborted:
            reports.append(SourceCollectReport(source=src, status="skipped", detail="已收到取消信号"))
            break
        enabled = entry.get("enabled", True)
        if not isinstance(enabled, bool):
            reports.append(SourceCollectReport(source=src, status="failed", detail="enabled 必须为布尔值"))
            continue
        if not enabled:
            reports.append(SourceCollectReport(source=src, status="skipped", detail="订阅源已禁用"))
            continue
        raw_max = entry.get("max_items", 10)
        if isinstance(raw_max, bool) or not isinstance(raw_max, int) or not (1 <= raw_max <= 50):
            reports.append(SourceCollectReport(source=src, status="failed", detail="max_items 必须为 1..50 的整数"))
            continue

        try:
            raw_xml = fetcher(raw_url.strip(), timeout_seconds, MAX_FEED_BYTES, abort_signal)
            drafts = parse_feed_xml(raw_xml, source_name=src, max_items=raw_max)
        except StreamAbortedError:
            reports.append(SourceCollectReport(source=src, status="skipped", detail="抓取期间收到取消信号"))
            break
        except Exception as exc:  # noqa: BLE001
            detail = redact_error_tokens(f"{type(exc).__name__}: {exc}")
            reports.append(SourceCollectReport(source=src, status="failed", detail=detail))
            continue

        emitted = store.emit_many(drafts, now=ref_now) if drafts else []
        deduped = len(drafts) - len(emitted)
        status: CollectStatus = "ok" if emitted else "empty"
        reports.append(SourceCollectReport(source=src, status=status, emitted=len(emitted), deduped=deduped))
    return reports


# 扫描本地学习复习卡片到期情况与长期记忆临近 (until: YYYY-MM-DD) 截止事项（零插件反向依赖）
def collect_local_signals(
    store: WatchStore,
    *,
    lookahead_days: int = DEFAULT_DEADLINE_LOOKAHEAD_DAYS,
    now: datetime | None = None,
) -> list[SourceCollectReport]:
    if isinstance(lookahead_days, bool) or not isinstance(lookahead_days, int) or lookahead_days < 0:
        raise ValueError("lookahead_days 必须为非负整数。")
    ref_now = to_shanghai_datetime(now) if now is not None else store.now()
    ref_day = ref_now.date()
    reports: list[SourceCollectReport] = []

    # 1) 本地学习复习到期扫描（data/workspace/study/*.md）
    study_dir = store.data_root / "workspace" / "study"
    due_cards: list[tuple[str, str, str]] = []
    if study_dir.is_dir() and not study_dir.is_symlink():
        for path in sorted(study_dir.iterdir()):
            if path.suffix != ".md" or path.is_symlink() or not path.is_file():
                continue
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            topic = next((ln[len(_STUDY_TOPIC_PREFIX) :].strip() for ln in lines if ln.startswith(_STUDY_TOPIC_PREFIX)), path.stem)
            current_concept = ""
            for ln in lines:
                if ln.startswith("## "):
                    current_concept = " ".join(ln[3:].split())
                    continue
                if current_concept:
                    m = _STUDY_META_RE.match(ln)
                    if m is not None:
                        due_day = parse_iso_date(m.group(1))
                        if due_day is not None and due_day <= ref_day:
                            due_cards.append((m.group(1), topic, current_concept))
                        current_concept = ""
    if not due_cards:
        reports.append(SourceCollectReport(source="local:study_due", status="empty", detail="今日无到期复习卡片"))
    else:
        due_cards.sort()
        preview_lines = [f"- [{topic}] {concept}（到期 {due_s}）" for due_s, topic, concept in due_cards[:15]]
        if len(due_cards) > 15:
            preview_lines.append(f"- … 另有 {len(due_cards) - 15} 张到期卡片")
        draft = WatchEventDraft(
            source="local:study_due",
            title=f"今日有 {len(due_cards)} 张学习卡片到期复习",
            text="\n".join(preview_lines),
            key=f"study-due:{ref_day.isoformat()}",
        )
        emitted = store.emit_many([draft], now=ref_now)
        reports.append(
            SourceCollectReport(
                source="local:study_due",
                status="ok" if emitted else "empty",
                emitted=len(emitted),
                deduped=0 if emitted else 1,
            )
        )

    # 2) 本地长期记忆临近截止日期扫描（data/memory/*.md，排除 MEMORY.md 与 archive/rules 目录）
    memory_dir = store.data_root / "memory"
    horizon = ref_day + timedelta(days=lookahead_days)
    deadline_drafts: list[WatchEventDraft] = []
    if memory_dir.is_dir() and not memory_dir.is_symlink():
        for path in sorted(memory_dir.iterdir()):
            if path.suffix != ".md" or path.name == "MEMORY.md" or path.is_symlink() or not path.is_file():
                continue
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                if "(turn#" in line:
                    continue
                until_str = extract_until_date(line)
                if not until_str:
                    continue
                until_day = parse_iso_date(until_str)
                if until_day is None or not (ref_day <= until_day <= horizon):
                    continue
                parsed_bullet = parse_memory_bullet(line)
                body = (parsed_bullet.body if parsed_bullet is not None else line.lstrip("- ").strip()).strip()
                if not body:
                    continue
                days_left = (until_day - ref_day).days
                digest = hashlib.sha256(body.encode("utf-8")).hexdigest()[:12]
                deadline_drafts.append(
                    WatchEventDraft(
                        source="local:memory_deadline",
                        title=f"临近截止（{until_str}）：{body[:80]}",
                        text=f"来源记忆：{path.name}\n截止日期：{until_str}（剩余 {days_left} 天）\n内容：{body}",
                        key=f"deadline:{path.stem}:{until_str}:{digest}",
                    )
                )
    if not deadline_drafts:
        reports.append(SourceCollectReport(source="local:memory_deadline", status="empty", detail="近几日无临近截止记忆"))
    else:
        emitted = store.emit_many(deadline_drafts, now=ref_now)
        reports.append(
            SourceCollectReport(
                source="local:memory_deadline",
                status="ok" if emitted else "empty",
                emitted=len(emitted),
                deduped=len(deadline_drafts) - len(emitted),
            )
        )
    return reports


# 统一巡检入口：执行工作区初始化与过期维护后，按序运行四类观察源采集并返回完整可观测报告
def collect_all_sources(
    store: WatchStore,
    *,
    enable_probes: bool = False,
    fetch_fn: FeedFetchFn | None = None,
    probe_timeout_seconds: float = DEFAULT_PROBE_TIMEOUT_SECONDS,
    feed_timeout_seconds: float = DEFAULT_FEED_TIMEOUT_SECONDS,
    deadline_lookahead_days: int = DEFAULT_DEADLINE_LOOKAHEAD_DAYS,
    now: datetime | None = None,
    abort_signal: AbortSignal | None = None,
) -> list[SourceCollectReport]:
    ref_now = to_shanghai_datetime(now) if now is not None else store.now()
    ref_day = ref_now.date()
    store.ensure_workspace()
    store.archive_expired_watches(today=ref_day)
    store.prune_expired_inbox(today=ref_day)
    store.prune_old_events(today=ref_day)

    reports: list[SourceCollectReport] = []
    reports.extend(collect_jsonl_sources(store, now=ref_now, abort_signal=abort_signal))
    reports.extend(
        collect_script_probes(
            store,
            enable_probes=enable_probes,
            timeout_seconds=probe_timeout_seconds,
            now=ref_now,
            abort_signal=abort_signal,
        )
    )
    reports.extend(
        collect_rss_feeds(
            store,
            fetch_fn=fetch_fn,
            timeout_seconds=feed_timeout_seconds,
            now=ref_now,
            abort_signal=abort_signal,
        )
    )
    reports.extend(
        collect_local_signals(
            store,
            lookahead_days=deadline_lookahead_days,
            now=ref_now,
        )
    )
    return reports
