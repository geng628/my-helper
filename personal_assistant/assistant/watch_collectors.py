"""Layer 3 统一观察事件采集器：JSONL 增量流、受控脚本探针、纯标准库 RSS/Atom 与本地到期扫描（PRO-001 / PRO-004）。"""
from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import stat
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import BinaryIO, Literal

from personal_assistant.ai import AbortSignal, StreamAbortedError
from personal_assistant.ai.providers.http import redact_error_tokens
from personal_assistant.assistant.memory_lifecycle import extract_until_date, parse_memory_bullet
from personal_assistant.assistant.schedule_store import parse_shanghai_datetime, to_shanghai_datetime
from personal_assistant.assistant.watch_store import WatchEventDraft, WatchStore, normalize_event_url
from personal_assistant.shared.net_http import (
    pinned_http_get,
    resolve_and_validate_public_url as _resolve_public_feed_url,
)
from personal_assistant.shared.primitives import (
    parse_iso_date,
    require_non_negative_float,
    require_positive_int,
    supports_nonreaping_wait,
    wait_process_exit_without_reaping,
)

CollectStatus = Literal["ok", "empty", "skipped", "failed"]
FeedFetchFn = Callable[[str, float, int, AbortSignal | None], bytes]

MAX_JSONL_READ_BYTES = 1024 * 1024
MAX_PROBE_OUTPUT_BYTES = 256 * 1024
MAX_FEED_BYTES = 2 * 1024 * 1024
DEFAULT_PROBE_TIMEOUT_SECONDS = 30.0
DEFAULT_FEED_TIMEOUT_SECONDS = 15.0
DEFAULT_DEADLINE_LOOKAHEAD_DAYS = 3

_FEED_USER_AGENT = "MyHelperWatch/1.0 (+stdlib-rss)"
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


# 增量采集 data/workspace/watch/sources/*.jsonl：O_NOFOLLOW + fstat 防轮转竞态，支持截断归零持久化与原子偏移提交
def collect_jsonl_sources(
    store: WatchStore,
    *,
    now: datetime | None = None,
    abort_signal: AbortSignal | None = None,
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
        if abort_signal is not None and abort_signal.aborted:
            reports.append(SourceCollectReport(source=src, status="skipped", detail="已收到取消信号"))
            break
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


# 在独立进程组中执行单个受控探针脚本：非回收等待保 PID 钉住、os.read 排空防缓冲锁死锁、回收前整组清孙防泄漏与 PID 复用误杀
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
    wake = threading.Event()
    reap_lock = threading.Lock()
    reaped = False

    # 用底层 os.read 排空管道并由读线程自身收口 close，彻底避开 CPython BufferedReader 跨线程 close 锁竞态
    def _drain(stream: BinaryIO | None, bucket: list[bytes], limit: int) -> None:
        if stream is None:
            return
        fd = stream.fileno()
        total = 0
        try:
            while True:
                try:
                    data = os.read(fd, 4096)
                except InterruptedError:
                    continue
                except OSError:
                    break
                if not data:
                    break
                if total < limit:
                    take = data[: limit - total]
                    bucket.append(take)
                    total += len(take)
        finally:
            try:
                stream.close()
            except OSError:
                pass

    # 仅在主进程尚未被回收（PID 仍钉住）时向进程组发送 SIGKILL，严防回收后 PID 复用误杀
    def _kill_group() -> None:
        with reap_lock:
            if reaped or proc.returncode is not None:
                return
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except OSError:
                try:
                    proc.kill()
                except OSError:
                    pass

    # 在进程组清理完成后原子回收主进程退出码并锁定后续 killpg
    def _reap_proc(timeout: float = 2.0) -> None:
        nonlocal reaped
        with reap_lock:
            if reaped:
                return
            try:
                proc.wait(timeout=timeout)
                reaped = True
            except subprocess.TimeoutExpired:
                pass

    # 等待探针主进程退出并唤醒主线程（优先非回收等待，让主线程在回收 PID 前彻底清理残留孙进程）
    def _wait_leader() -> None:
        try:
            if supports_nonreaping_wait():
                wait_process_exit_without_reaping(proc.pid, timeout=None)
            else:
                _reap_proc(timeout=timeout_seconds + 2.0)
        finally:
            wake.set()

    # 取消信号回调：在 PID 未回收前立即强杀进程组并唤醒主等待线程
    def _on_abort() -> None:
        _kill_group()
        wake.set()

    t_out = threading.Thread(target=_drain, args=(proc.stdout, out_chunks, MAX_PROBE_OUTPUT_BYTES), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, err_chunks, 16 * 1024), daemon=True)
    t_wait = threading.Thread(target=_wait_leader, daemon=True)
    out_started = False
    err_started = False
    wait_started = False
    unsub = abort_signal.subscribe(_on_abort) if abort_signal is not None else None
    reason = ""
    try:
        t_out.start()
        out_started = True
        t_err.start()
        err_started = True
        t_wait.start()
        wait_started = True

        waited = wake.wait(timeout=timeout_seconds)
        if abort_signal is not None and abort_signal.aborted:
            _kill_group()
            reason = "aborted"
        elif not waited:
            _kill_group()
            reason = "timeout"
        else:
            # 主进程已退出且 PID 仍钉住：给管道读线程短暂收尾窗口，随后无条件清理同组残留孙进程再回收主进程
            drain_deadline = time.monotonic() + 0.15
            for th in (t_out, t_err):
                rem = max(0.0, drain_deadline - time.monotonic())
                if th.is_alive():
                    th.join(timeout=rem)
            _kill_group()
            if abort_signal is not None and abort_signal.aborted:
                reason = "aborted"
        _reap_proc(timeout=2.0)
    except BaseException:
        _kill_group()
        _reap_proc(timeout=2.0)
        raise
    finally:
        if unsub is not None:
            unsub()
        _kill_group()
        _reap_proc(timeout=1.0)
        for th, started in ((t_out, out_started), (t_err, err_started), (t_wait, wait_started)):
            if started and th.is_alive():
                th.join(timeout=2.0)
        if not out_started and proc.stdout is not None:
            try:
                proc.stdout.close()
            except OSError:
                pass
        if not err_started and proc.stderr is not None:
            try:
                proc.stderr.close()
            except OSError:
                pass
    return proc.returncode, b"".join(out_chunks), b"".join(err_chunks), reason


# 受控执行 data/workspace/watch/sources/*.py（python -I 隔离模式）与 *.sh 探针（显式开启 + 必须 chmod +x 且属主匹配）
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
        if abort_signal is not None and abort_signal.aborted:
            reports.append(SourceCollectReport(source=src, status="skipped", detail="已收到取消信号"))
            break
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
            rc, raw_out, raw_err, stop_reason = _run_probe_process(
                argv,
                cwd=store.watch_dir,
                timeout_seconds=timeout_val,
                abort_signal=abort_signal,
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


# 委托共享安全网络底座直连抓取公开 RSS/Atom 源（DNS Pinning 防 SSRF、有界下载、重定向上限与协同取消）
def _default_fetch_feed(
    url: str,
    timeout_seconds: float,
    max_bytes: int,
    abort_signal: AbortSignal | None,
) -> bytes:
    _, _, raw = pinned_http_get(
        url,
        None,
        timeout_seconds,
        max_bytes,
        user_agent=_FEED_USER_AGENT,
        resolve_url=_resolve_public_feed_url,
        abort_signal=abort_signal,
        abort_exc_factory=StreamAbortedError,
    )
    if len(raw) > max_bytes:
        raise ValueError(f"订阅响应超过 {max_bytes} 字节上限")
    return raw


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


# 读取 sources/feeds.json 并逐源拉取解析 RSS/Atom 订阅，单源故障隔离上报不影响其他源
def collect_rss_feeds(
    store: WatchStore,
    *,
    fetch_fn: FeedFetchFn | None = None,
    timeout_seconds: float = DEFAULT_FEED_TIMEOUT_SECONDS,
    now: datetime | None = None,
    abort_signal: AbortSignal | None = None,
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

    fetcher = fetch_fn if fetch_fn is not None else _default_fetch_feed
    ref_now = to_shanghai_datetime(now) if now is not None else store.now()
    reports: list[SourceCollectReport] = []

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
            raw_xml = fetcher(raw_url.strip(), timeout_val, MAX_FEED_BYTES, abort_signal)
            drafts = parse_feed_xml(raw_xml, source_name=src, max_items=raw_max)
            emitted = store.emit_many(drafts, now=ref_now) if drafts else []
        except StreamAbortedError:
            reports.append(SourceCollectReport(source=src, status="skipped", detail="抓取期间收到取消信号"))
            break
        except Exception as exc:  # noqa: BLE001
            detail = redact_error_tokens(f"{type(exc).__name__}: {exc}")
            reports.append(SourceCollectReport(source=src, status="failed", detail=detail))
            continue

        deduped = len(drafts) - len(emitted)
        status: CollectStatus = "ok" if emitted else "empty"
        reports.append(SourceCollectReport(source=src, status=status, emitted=len(emitted), deduped=deduped))
    return reports


# 扫描本地学习复习卡片到期情况与长期记忆临近 (until: YYYY-MM-DD) 截止事项（零插件依赖、目录异常严格 fail-loud）
def collect_local_signals(
    store: WatchStore,
    *,
    lookahead_days: int = DEFAULT_DEADLINE_LOOKAHEAD_DAYS,
    now: datetime | None = None,
    abort_signal: AbortSignal | None = None,
) -> list[SourceCollectReport]:
    if isinstance(lookahead_days, bool) or not isinstance(lookahead_days, int) or lookahead_days < 0:
        raise ValueError("lookahead_days 必须为非负整数。")
    if abort_signal is not None and abort_signal.aborted:
        return [SourceCollectReport(source="local:signals", status="skipped", detail="已收到取消信号")]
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

    if abort_signal is not None and abort_signal.aborted:
        reports.append(SourceCollectReport(source="local:memory_deadline", status="skipped", detail="已收到取消信号"))
        return reports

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
    return reports


# 统一巡检入口：先查取消信号防停机后脏写，再执行工作区维护与四类观察源采集并返回完整可观测报告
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
    if abort_signal is not None and abort_signal.aborted:
        return [SourceCollectReport(source="watch", status="skipped", detail="巡检开始前已收到取消信号")]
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
            abort_signal=abort_signal,
        )
    )
    return reports
