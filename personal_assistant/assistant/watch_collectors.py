"""Layer 3 纯异步统一观察事件采集器：JSONL 增量流（防 FIFO 阻塞）、原生 asyncio 脚本探针、异步安全 RSS/Atom 与本地到期扫描。"""
from __future__ import annotations

import asyncio
import contextlib
import hashlib
import inspect
import json
import os
import re
import signal
import stat
import sys
import xml.etree.ElementTree as ET
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Literal

from personal_assistant.ai.providers.http import redact_error_tokens
from personal_assistant.assistant.memory_lifecycle import extract_until_date, parse_memory_bullet
from personal_assistant.assistant.schedule_store import parse_shanghai_datetime, to_shanghai_datetime
from personal_assistant.assistant.watch_store import (
    WatchEventDraft,
    WatchStore,
    WatchStoreError,
    normalize_event_url,
)
from personal_assistant.shared.net_http import (
    AsyncSafeHttpClient,
    async_resolve_and_validate_public_url,
    resolve_and_validate_public_url as _resolve_public_feed_url,
)
from personal_assistant.shared.primitives import (
    parse_iso_date,
    require_non_negative_float,
    require_positive_int,
)

CollectStatus = Literal["ok", "empty", "skipped", "failed"]
FeedFetchFn = Callable[[str, float, int], bytes | Awaitable[bytes]]

MAX_JSONL_READ_BYTES = 1024 * 1024
MAX_PROBE_OUTPUT_BYTES = 256 * 1024
MAX_FEED_BYTES = 2 * 1024 * 1024
DEFAULT_PROBE_TIMEOUT_SECONDS = 30.0
DEFAULT_FEED_TIMEOUT_SECONDS = 15.0
DEFAULT_DEADLINE_LOOKAHEAD_DAYS = 3

_FEED_USER_AGENT = "MyHelperWatch/1.0 (+async-rss)"
_SECRET_ENV_MARKERS = ("TOKEN", "SECRET", "KEY", "PASSWORD", "PASSWD", "CREDENTIAL", "AUTH", "COOKIE", "PROXY")
_XML_UNSAFE_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)
_STUDY_TOPIC_PREFIX = "# 学习卡片："
_STUDY_META_RE = re.compile(
    r"^- 掌握度:\s*(?:again|hard|good|easy)\s*\|\s*复习次数:\s*\d+\s*\|\s*间隔天数:\s*\d+\s*\|\s*下次复习:\s*(\d{4}-\d{2}-\d{2})\s*\|"
)

__all__ = [
    "CollectStatus",
    "DEFAULT_DEADLINE_LOOKAHEAD_DAYS",
    "FeedFetchFn",
    "SourceCollectReport",
    "async_resolve_and_validate_public_url",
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


# 按纯 LF（\n）切分 JSONL/stdout 文本，避免将 JSON 字符串内部的 \u2028/\u2029/\x85 撕成残行
def _split_lf_lines(text: str) -> list[str]:
    return [line.rstrip("\r") for line in text.split("\n")]


# 校验观察目录安全性（先检查符号链接与祖先目录再查存在性），异常时返回 failed 报告而不伪装为空
def _check_directory_safety(path: Path, *, root: Path, source: str) -> tuple[bool, SourceCollectReport | None]:
    current = path
    while True:
        if current.is_symlink():
            return False, SourceCollectReport(source=source, status="failed", detail=f"拒绝符号链接目录：{current.name}")
        if current == root or current.parent == current:
            break
        current = current.parent
    if not path.exists():
        return False, None
    if not path.is_dir():
        return False, SourceCollectReport(source=source, status="failed", detail=f"路径非目录：{path.name}")
    return True, None


# 从 JSON 对象严格解析单条事件草稿（始终使用调用方 default_source 防来源伪造，拒绝 NUL 与非法 URL/时间）
def _parse_json_event_draft(raw_line: str, *, default_source: str) -> WatchEventDraft:
    decoded = json.loads(raw_line)
    if not isinstance(decoded, dict):
        raise ValueError("JSON 事件行必须为对象。")
    fields: dict[str, str] = {}
    for key in ("title", "text", "url", "state", "key", "at"):
        if key not in decoded or decoded[key] is None:
            fields[key] = ""
            continue
        val = decoded[key]
        if not isinstance(val, str):
            raise ValueError(f"事件字段 {key!r} 必须为字符串，收到 {type(val).__name__}。")
        if "\x00" in val:
            raise ValueError(f"事件字段 {key!r} 不能包含 NUL 字符。")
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


# 增量采集 data/workspace/watch/sources/*.jsonl：O_NONBLOCK + pre-lstat/fstat S_ISREG 防 FIFO 挂死与轮转竞态
def collect_jsonl_sources(
    store: WatchStore,
    *,
    now: datetime | None = None,
) -> list[SourceCollectReport]:
    ok, dir_err = _check_directory_safety(store.sources_dir, root=store.data_root, source="jsonl:sources")
    if not ok:
        return [dir_err] if dir_err is not None else []
    ref_now = to_shanghai_datetime(now) if now is not None else store.now()
    reports: list[SourceCollectReport] = []
    open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)

    for path in sorted(store.sources_dir.iterdir()):
        if not path.name.endswith(".jsonl"):
            continue
        src = f"jsonl:{path.stem}"
        try:
            lst = os.lstat(path)
        except OSError as exc:
            reports.append(SourceCollectReport(source=src, status="failed", detail=f"读取失败：{exc}"))
            continue
        if stat.S_ISLNK(lst.st_mode):
            reports.append(SourceCollectReport(source=src, status="failed", detail="拒绝符号链接文件"))
            continue
        if not stat.S_ISREG(lst.st_mode):
            reports.append(SourceCollectReport(source=src, status="failed", detail="拒绝非普通文件"))
            continue
        try:
            fd = os.open(path, open_flags)
            try:
                fh = os.fdopen(fd, "rb")
            except BaseException:
                os.close(fd)
                raise
            with fh:
                st = os.fstat(fh.fileno())
                if not stat.S_ISREG(st.st_mode):
                    reports.append(SourceCollectReport(source=src, status="failed", detail="拒绝非普通文件"))
                    continue
                prev_offset, prev_inode = store.get_jsonl_offset(path.name)
                reset = prev_inode != st.st_ino or st.st_size < prev_offset
                start_offset = 0 if reset else prev_offset
                if st.st_size == start_offset:
                    if reset:
                        store.set_jsonl_offset(path.name, offset=0, inode=st.st_ino)
                    reports.append(SourceCollectReport(source=src, status="empty", detail="无新增行"))
                    continue
                fh.seek(start_offset)
                chunk = fh.read(MAX_JSONL_READ_BYTES)
        except OSError as exc:
            reports.append(SourceCollectReport(source=src, status="failed", detail=f"读取失败：{exc}"))
            continue

        last_nl = chunk.rfind(b"\n")
        if last_nl < 0:
            if reset:
                store.set_jsonl_offset(path.name, offset=0, inode=st.st_ino)
            if len(chunk) >= MAX_JSONL_READ_BYTES:
                reports.append(SourceCollectReport(source=src, status="failed", detail="单行超过 1MB 上限"))
            else:
                reports.append(SourceCollectReport(source=src, status="empty", detail="等待完整换行结束"))
            continue

        complete_bytes = chunk[: last_nl + 1]
        new_offset = start_offset + len(complete_bytes)
        drafts: list[WatchEventDraft] = []
        bad_lines = 0
        for raw_line in _split_lf_lines(complete_bytes.decode("utf-8", errors="replace")):
            clean = raw_line.strip()
            if not clean:
                continue
            try:
                drafts.append(_parse_json_event_draft(clean, default_source=src))
            except (json.JSONDecodeError, ValueError):
                bad_lines += 1

        emitted = store.emit_many(drafts, now=ref_now, jsonl_offset=(path.name, new_offset, st.st_ino))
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


# 构造供脚本探针使用的净化环境变量（剥离凭据/代理/PYTHON* 并强制注入 PYTHONSAFEPATH=1 防模块劫持）
def _sanitized_probe_env() -> dict[str, str]:
    clean: dict[str, str] = {}
    for key, val in os.environ.items():
        upper = key.upper()
        if upper.startswith("PYTHON") or any(marker in upper for marker in _SECRET_ENV_MARKERS):
            continue
        clean[key] = val
    clean["PYTHONSAFEPATH"] = "1"
    return clean


# 原生 asyncio.SubprocessProtocol 探针协议：在主进程退出瞬间立即唤醒（不被孙进程管道阻塞），有界收流并追踪管道 EOF
class _ProbeSubprocessProtocol(asyncio.SubprocessProtocol):
    # 初始化事件循环、输出字节上限、收集缓冲与生命周期事件
    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        *,
        max_stdout_bytes: int,
        max_stderr_bytes: int,
    ) -> None:
        self._loop = loop
        self._max_stdout = max_stdout_bytes
        self._max_stderr = max_stderr_bytes
        self.stdout_chunks: list[bytes] = []
        self.stderr_chunks: list[bytes] = []
        self._stdout_len = 0
        self._stderr_len = 0
        self._closed_pipes: set[int] = set()
        self.exited_event = asyncio.Event()
        self.pipes_eof_event = asyncio.Event()
        self.done_event = asyncio.Event()
        self.transport: asyncio.SubprocessTransport | None = None

    # 绑定底层子进程传输对象
    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        if isinstance(transport, asyncio.SubprocessTransport):
            self.transport = transport

    # 有界接收标准输出/标准错误分片，超限部分静默丢弃仍持续消费防管道写满卡死
    def pipe_data_received(self, fd: int, data: bytes) -> None:
        if not data:
            return
        if fd == 1:
            if self._stdout_len < self._max_stdout:
                take = data[: self._max_stdout - self._stdout_len]
                self.stdout_chunks.append(take)
                self._stdout_len += len(take)
        elif fd == 2:
            if self._stderr_len < self._max_stderr:
                take = data[: self._max_stderr - self._stderr_len]
                self.stderr_chunks.append(take)
                self._stderr_len += len(take)

    # 追踪 stdout/stderr 管道关闭并在两者均达 EOF 时置位事件
    def pipe_connection_lost(self, fd: int, exc: Exception | None) -> None:
        del exc
        self._closed_pipes.add(fd)
        if 1 in self._closed_pipes and 2 in self._closed_pipes:
            self.pipes_eof_event.set()

    # 主进程退出瞬间立刻触发唤醒，不等待滞留孙进程关闭管道
    def process_exited(self) -> None:
        self.exited_event.set()

    # 传输层与全部管道彻底断开后置位完成事件，保证关闭零 ResourceWarning
    def connection_lost(self, exc: Exception | None) -> None:
        del exc
        self.exited_event.set()
        self.pipes_eof_event.set()
        self.done_event.set()


# 同步向探针进程组发送 SIGKILL：严格以 (returncode is None or not pipes_eof) 守卫，彻底杜绝回收后 PID 复用误杀
def _kill_probe_group_if_pinned(
    transport: asyncio.SubprocessTransport,
    *,
    pipes_eof: bool,
) -> bool:
    returncode = transport.get_returncode()
    if returncode is not None and pipes_eof:
        return False
    pid = transport.get_pid()
    try:
        os.killpg(pid, signal.SIGKILL)
        return True
    except ProcessLookupError:
        return False
    except OSError:
        if returncode is None:
            try:
                transport.kill()
                return True
            except OSError:
                return False
        return False


# 使用原生 loop.subprocess_exec 在独立进程组执行受控探针：超时/取消/孙进程占管道均毫秒级整组清理且零资源泄漏
async def _run_probe_process(
    argv: list[str],
    *,
    cwd: Path,
    timeout_seconds: float,
) -> tuple[int | None, bytes, bytes, str]:
    loop = asyncio.get_running_loop()
    protocol = _ProbeSubprocessProtocol(
        loop,
        max_stdout_bytes=MAX_PROBE_OUTPUT_BYTES,
        max_stderr_bytes=16 * 1024,
    )
    transport, _ = await loop.subprocess_exec(
        lambda: protocol,
        *argv,
        cwd=str(cwd),
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=_sanitized_probe_env(),
        start_new_session=True,
    )
    reason = ""
    try:
        try:
            await asyncio.wait_for(protocol.exited_event.wait(), timeout=timeout_seconds)
        except TimeoutError:
            reason = "timeout"
            _kill_probe_group_if_pinned(transport, pipes_eof=protocol.pipes_eof_event.is_set())
        else:
            # 主进程已退出：给管道短暂收尾窗口，若仍未 EOF 说明有滞留孙进程持有写端，立刻整组 SIGKILL 清除
            if not protocol.pipes_eof_event.is_set():
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(protocol.pipes_eof_event.wait(), timeout=0.15)
                if not protocol.pipes_eof_event.is_set():
                    _kill_probe_group_if_pinned(transport, pipes_eof=False)
    except asyncio.CancelledError:
        _kill_probe_group_if_pinned(transport, pipes_eof=protocol.pipes_eof_event.is_set())
        with contextlib.suppress(BaseException):
            await asyncio.wait_for(protocol.done_event.wait(), timeout=2.0)
        transport.close()
        raise
    finally:
        if transport.get_returncode() is None or not protocol.pipes_eof_event.is_set():
            _kill_probe_group_if_pinned(transport, pipes_eof=protocol.pipes_eof_event.is_set())
        with contextlib.suppress(BaseException):
            await asyncio.wait_for(protocol.done_event.wait(), timeout=2.0)
        transport.close()

    return (
        transport.get_returncode(),
        b"".join(protocol.stdout_chunks),
        b"".join(protocol.stderr_chunks),
        reason,
    )


# 受控异步执行 data/workspace/watch/sources/*.py（python -I 隔离模式）与 *.sh 探针（显式开启 + 必须 chmod +x 且属主匹配）
async def collect_script_probes(
    store: WatchStore,
    *,
    enable_probes: bool = False,
    timeout_seconds: float = DEFAULT_PROBE_TIMEOUT_SECONDS,
    now: datetime | None = None,
) -> list[SourceCollectReport]:
    timeout_val = require_non_negative_float(timeout_seconds, "timeout_seconds")
    if timeout_val <= 0:
        raise ValueError("timeout_seconds 必须大于 0。")
    ok, dir_err = _check_directory_safety(store.sources_dir, root=store.data_root, source="probe:sources")
    if not ok:
        return [dir_err] if dir_err is not None else []
    ref_now = to_shanghai_datetime(now) if now is not None else store.now()
    ref_day_str = ref_now.date().isoformat()
    reports: list[SourceCollectReport] = []

    for path in sorted(store.sources_dir.iterdir()):
        if path.suffix not in {".py", ".sh"}:
            continue
        src = f"probe:{path.stem}"
        if not enable_probes:
            reports.append(SourceCollectReport(source=src, status="skipped", detail="未开启脚本探针执行"))
            continue
        try:
            st = path.lstat()
        except OSError as exc:
            reports.append(SourceCollectReport(source=src, status="failed", detail=f"无法检查权限：{exc}"))
            continue
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            reports.append(SourceCollectReport(source=src, status="failed", detail="拒绝符号链接或非普通文件"))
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

        # Python 探针强制使用 -I（isolated mode），彻底封堵 sources/ 同目录同名模块 sys.path[0] 劫持 RCE
        argv = [sys.executable, "-I", str(path)] if path.suffix == ".py" else ["/bin/sh", str(path)]
        try:
            rc, raw_out, raw_err, stop_reason = await _run_probe_process(
                argv,
                cwd=store.watch_dir,
                timeout_seconds=timeout_val,
            )
        except OSError as exc:
            detail = redact_error_tokens(f"启动探针失败：{exc}")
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
        for raw_line in _split_lf_lines(raw_out.decode("utf-8", errors="replace")):
            clean = raw_line.strip()
            if not clean:
                continue
            if clean.startswith("{"):
                try:
                    drafts.append(_parse_json_event_draft(clean, default_source=src))
                except (json.JSONDecodeError, ValueError):
                    bad_lines += 1
            else:
                safe_line = clean.replace("\x00", "")
                if safe_line:
                    drafts.append(
                        WatchEventDraft(
                            source=src,
                            title=safe_line[:300],
                            text=safe_line if len(safe_line) > 300 else "",
                        )
                    )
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


# 委托 Phase 1 异步安全 HTTP 客户端抓取公开 RSS/Atom 源（DNS Pinning 防 SSRF、严格有界下载与原生取消）
async def _default_fetch_feed(
    url: str,
    timeout_seconds: float,
    max_bytes: int,
    *,
    http_client: AsyncSafeHttpClient | None = None,
) -> bytes:
    if http_client is not None:
        resp = await http_client.get(
            url,
            timeout=timeout_seconds,
            max_bytes=max_bytes,
            strict_max_bytes=True,
        )
        return resp.body
    async with AsyncSafeHttpClient(user_agent=_FEED_USER_AGENT) as client:
        resp = await client.get(
            url,
            timeout=timeout_seconds,
            max_bytes=max_bytes,
            strict_max_bytes=True,
        )
        return resp.body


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


# 将单条 RSS/Atom 条目清洗为安全 WatchEventDraft（严格过滤非法 URL 与 NUL，防单条脏数据毒化整源）
def _build_feed_draft(
    *,
    source_name: str,
    title: str,
    summary: str,
    link: str,
    guid: str,
    pub_at: str,
) -> WatchEventDraft | None:
    clean_title = title.replace("\x00", "").strip()
    clean_summary = summary.replace("\x00", "").strip()
    if not clean_title and not clean_summary:
        return None
    resolved_title = clean_title or clean_summary[:160]
    try:
        safe_url = normalize_event_url(link)
    except ValueError:
        safe_url = ""
    raw_key = guid.replace("\x00", "").strip() or safe_url
    stable_key = raw_key or hashlib.sha256(f"{resolved_title}|{safe_url}".encode("utf-8")).hexdigest()[:24]
    return WatchEventDraft(
        source=source_name.replace("\x00", ""),
        title=resolved_title,
        text=clean_summary,
        url=safe_url,
        key=stable_key,
        at=pub_at,
    )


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

    if root_tag in {"rss", "rdf"}:
        items = [el for el in root.iter() if _local_tag(el.tag) == "item"]
        for item in items[:limit]:
            draft = _build_feed_draft(
                source_name=source_name,
                title=_strip_html(_child_text(item, "title"), max_chars=240),
                summary=_strip_html(_child_text(item, "description", "encoded", "summary"), max_chars=800),
                link=_child_text(item, "link"),
                guid=_child_text(item, "guid"),
                pub_at=_parse_feed_timestamp(_child_text(item, "pubdate", "date", "updated")),
            )
            if draft is not None:
                drafts.append(draft)
        return drafts

    if root_tag == "feed":
        entries = [el for el in root if _local_tag(el.tag) == "entry"]
        for entry in entries[:limit]:
            link = ""
            for child in entry:
                if _local_tag(child.tag) == "link":
                    href = (child.attrib.get("href") or "").strip()
                    rel = (child.attrib.get("rel") or "alternate").strip().lower()
                    if href and (rel == "alternate" or not link):
                        link = href
                        if rel == "alternate":
                            break
            draft = _build_feed_draft(
                source_name=source_name,
                title=_strip_html(_child_text(entry, "title"), max_chars=240),
                summary=_strip_html(_child_text(entry, "summary", "content"), max_chars=800),
                link=link,
                guid=_child_text(entry, "id"),
                pub_at=_parse_feed_timestamp(_child_text(entry, "updated", "published")),
            )
            if draft is not None:
                drafts.append(draft)
        return drafts

    raise ValueError(f"不支持的订阅根标签：{root.tag!r}（仅支持 RSS 2.0 / Atom 1.0）。")


# 读取 sources/feeds.json 并逐源异步拉取解析 RSS/Atom 订阅，单源故障隔离上报不影响其他源（原生取消直接传播）
async def collect_rss_feeds(
    store: WatchStore,
    *,
    fetch_fn: FeedFetchFn | None = None,
    http_client: AsyncSafeHttpClient | None = None,
    timeout_seconds: float = DEFAULT_FEED_TIMEOUT_SECONDS,
    now: datetime | None = None,
) -> list[SourceCollectReport]:
    timeout_val = require_non_negative_float(timeout_seconds, "timeout_seconds")
    if timeout_val <= 0:
        raise ValueError("timeout_seconds 必须大于 0。")
    ok, dir_err = _check_directory_safety(store.sources_dir, root=store.data_root, source="rss:sources")
    if not ok:
        return [dir_err] if dir_err is not None else []
    feeds_path = store.sources_dir / "feeds.json"
    if feeds_path.is_symlink():
        return [SourceCollectReport(source="rss:feeds.json", status="failed", detail="feeds.json 不能为符号链接")]
    if not feeds_path.exists():
        return []
    if not feeds_path.is_file():
        return [SourceCollectReport(source="rss:feeds.json", status="failed", detail="feeds.json 必须为普通文件")]
    try:
        decoded = json.loads(feeds_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return [SourceCollectReport(source="rss:feeds.json", status="failed", detail=f"feeds.json 损坏：{exc}")]
    if not isinstance(decoded, dict) or not isinstance(decoded.get("feeds"), list):
        return [SourceCollectReport(source="rss:feeds.json", status="failed", detail="feeds.json 必须包含 feeds 数组")]

    ref_now = to_shanghai_datetime(now) if now is not None else store.now()
    reports: list[SourceCollectReport] = []
    owned_client = (
        AsyncSafeHttpClient(user_agent=_FEED_USER_AGENT)
        if fetch_fn is None and http_client is None
        else None
    )
    active_client = http_client if http_client is not None else owned_client

    try:
        for idx, entry in enumerate(decoded["feeds"]):
            if not isinstance(entry, dict):
                reports.append(SourceCollectReport(source=f"rss:#{idx}", status="failed", detail="订阅项必须为对象"))
                continue
            raw_name = entry.get("name")
            raw_url = entry.get("url")
            if (
                not isinstance(raw_name, str)
                or not raw_name.strip()
                or "\x00" in raw_name
                or not isinstance(raw_url, str)
                or not raw_url.strip()
            ):
                reports.append(SourceCollectReport(source=f"rss:#{idx}", status="failed", detail="订阅项缺少有效 name 或 url"))
                continue
            src = f"rss:{raw_name.strip()}"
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
                if fetch_fn is not None:
                    fetched = fetch_fn(raw_url.strip(), timeout_val, MAX_FEED_BYTES)
                    raw_xml = await fetched if inspect.isawaitable(fetched) else fetched
                else:
                    raw_xml = await _default_fetch_feed(
                        raw_url.strip(),
                        timeout_val,
                        MAX_FEED_BYTES,
                        http_client=active_client,
                    )
                if len(raw_xml) > MAX_FEED_BYTES:
                    raise ValueError(f"订阅响应超过 {MAX_FEED_BYTES} 字节上限")
                drafts = parse_feed_xml(raw_xml, source_name=src, max_items=raw_max)
                emitted = store.emit_many(drafts, now=ref_now) if drafts else []
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                detail = redact_error_tokens(f"{type(exc).__name__}: {exc}")
                reports.append(SourceCollectReport(source=src, status="failed", detail=detail))
                continue

            deduped = len(drafts) - len(emitted)
            status: CollectStatus = "ok" if emitted else "empty"
            reports.append(SourceCollectReport(source=src, status=status, emitted=len(emitted), deduped=deduped))
    finally:
        if owned_client is not None:
            await owned_client.aclose()
    return reports


# 扫描本地学习复习卡片到期情况与长期记忆临近 (until: YYYY-MM-DD) 截止事项（零插件依赖、目录异常严格 fail-loud）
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
    study_ok, study_err = _check_directory_safety(study_dir, root=store.data_root, source="local:study_due")
    if study_err is not None:
        reports.append(study_err)
    elif not study_ok:
        reports.append(SourceCollectReport(source="local:study_due", status="empty", detail="今日无到期复习卡片"))
    else:
        due_cards: list[tuple[str, str, str]] = []
        study_io_err = ""
        try:
            for path in sorted(study_dir.iterdir()):
                if path.name.startswith(".") or path.suffix != ".md" or path.is_symlink() or not path.is_file():
                    continue
                lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
                topic = next(
                    (
                        ln[len(_STUDY_TOPIC_PREFIX) :].strip() or path.stem
                        for ln in lines
                        if ln.startswith(_STUDY_TOPIC_PREFIX)
                    ),
                    path.stem,
                )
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
        except OSError as exc:
            study_io_err = f"读取学习卡片失败：{exc}"
        if study_io_err:
            reports.append(SourceCollectReport(source="local:study_due", status="failed", detail=study_io_err))
        elif not due_cards:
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

    # 2) 本地长期记忆临近截止日期扫描（data/memory/*.md，排除隐藏文件、MEMORY.md 与 archive/rules 目录）
    memory_dir = store.data_root / "memory"
    mem_ok, mem_err = _check_directory_safety(memory_dir, root=store.data_root, source="local:memory_deadline")
    if mem_err is not None:
        reports.append(mem_err)
    elif not mem_ok:
        reports.append(SourceCollectReport(source="local:memory_deadline", status="empty", detail="近几日无临近截止记忆"))
    else:
        horizon = ref_day + timedelta(days=lookahead_days)
        deadline_drafts: list[WatchEventDraft] = []
        mem_io_err = ""
        try:
            for path in sorted(memory_dir.iterdir()):
                if (
                    path.name.startswith(".")
                    or path.suffix != ".md"
                    or path.name == "MEMORY.md"
                    or path.is_symlink()
                    or not path.is_file()
                ):
                    continue
                for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                    stripped = line.lstrip()
                    if not stripped.startswith(("- ", "* ")) or "(turn#" in line.lower():
                        continue
                    until_str = extract_until_date(line)
                    if not until_str:
                        continue
                    until_day = parse_iso_date(until_str)
                    if until_day is None or not (ref_day <= until_day <= horizon):
                        continue
                    parsed_bullet = parse_memory_bullet(line)
                    body = (parsed_bullet.body if parsed_bullet is not None else stripped[2:].strip()).strip()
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
        except OSError as exc:
            mem_io_err = f"读取记忆目录失败：{exc}"
        if mem_io_err:
            reports.append(SourceCollectReport(source="local:memory_deadline", status="failed", detail=mem_io_err))
        elif not deadline_drafts:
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

    # 3) WATCH.md 定时到期嘱托扫描（任意小节下 (at: YYYY-MM-DD[ HH:MM])，经 seen_keys 幂等去重）
    try:
        due_watches = store.find_due_watches(now=ref_now)
    except (OSError, WatchStoreError) as exc:
        reports.append(
            SourceCollectReport(
                source="watch:due",
                status="failed",
                detail=f"读取 WATCH.md 到期嘱托失败：{exc}",
            )
        )
    else:
        if not due_watches:
            reports.append(SourceCollectReport(source="watch:due", status="empty", detail="当前无到期嘱托"))
        else:
            due_drafts: list[WatchEventDraft] = []
            for item in due_watches:
                due_stamp = item.due_at.strftime("%Y-%m-%d %H:%M")
                once_label = "一次性（触发后自动归档）" if item.is_once else "常驻定时"
                due_drafts.append(
                    WatchEventDraft(
                        source="watch:due",
                        title=f"嘱托到期（{due_stamp}）：{item.text[:160]}",
                        text=(
                            f"到期时间：{due_stamp}\n"
                            f"嘱托类型：{once_label}\n"
                            f"嘱托内容：{item.text}\n"
                            f"原文行（第 {item.line_no} 行）：{item.raw_line}"
                        ),
                        key=item.stable_key,
                        at=item.due_at.isoformat(),
                    )
                )
            emitted_due = store.emit_many(due_drafts, now=ref_now)
            reports.append(
                SourceCollectReport(
                    source="watch:due",
                    status="ok" if emitted_due else "empty",
                    emitted=len(emitted_due),
                    deduped=len(due_drafts) - len(emitted_due),
                )
            )
    return reports


# 统一纯异步巡检入口：执行工作区维护与四类观察源采集并返回完整可观测报告（支持原生 CancelledError 即时退出）
async def collect_all_sources(
    store: WatchStore,
    *,
    enable_probes: bool = False,
    fetch_fn: FeedFetchFn | None = None,
    http_client: AsyncSafeHttpClient | None = None,
    probe_timeout_seconds: float = DEFAULT_PROBE_TIMEOUT_SECONDS,
    feed_timeout_seconds: float = DEFAULT_FEED_TIMEOUT_SECONDS,
    deadline_lookahead_days: int = DEFAULT_DEADLINE_LOOKAHEAD_DAYS,
    now: datetime | None = None,
) -> list[SourceCollectReport]:
    ref_now = to_shanghai_datetime(now) if now is not None else store.now()
    ref_day = ref_now.date()
    store.ensure_workspace()
    store.archive_expired_watches(today=ref_day)
    store.prune_expired_inbox(today=ref_day)
    store.prune_old_events(today=ref_day)

    reports: list[SourceCollectReport] = []
    reports.extend(collect_jsonl_sources(store, now=ref_now))
    reports.extend(
        await collect_script_probes(
            store,
            enable_probes=enable_probes,
            timeout_seconds=probe_timeout_seconds,
            now=ref_now,
        )
    )
    reports.extend(
        await collect_rss_feeds(
            store,
            fetch_fn=fetch_fn,
            http_client=http_client,
            timeout_seconds=feed_timeout_seconds,
            now=ref_now,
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
