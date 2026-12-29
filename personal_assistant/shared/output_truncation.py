"""TOAST 超长输出安全截断、原子卸载落盘与按行分页渲染原语（仅依赖 shared.primitives）。"""
from __future__ import annotations

import hashlib
import os
import re
import stat
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from personal_assistant.shared.primitives import (
    REPO_ROOT,
    atomic_write_text,
    require_positive_int,
)

OFFLOAD_SUBDIR = "tool_outputs"
DEFAULT_MAX_OFFLOAD_BYTES = 1024 * 1024
DEFAULT_MAX_PREVIEW_LINES = 200
DEFAULT_SOFT_WRAP_CHARS = 1000
DEFAULT_OFFLOAD_MAX_FILES = 20
DEFAULT_OFFLOAD_TTL_SECONDS = 24 * 3600
_OFFLOAD_CAP_NOTICE = "…（原始输出超过落盘上限，后续字节未保存）"

__all__ = [
    "DEFAULT_MAX_OFFLOAD_BYTES",
    "DEFAULT_MAX_PREVIEW_LINES",
    "DEFAULT_OFFLOAD_MAX_FILES",
    "DEFAULT_OFFLOAD_TTL_SECONDS",
    "DEFAULT_SOFT_WRAP_CHARS",
    "OFFLOAD_SUBDIR",
    "default_offload_dir",
    "read_bounded_utf8_file",
    "read_text_file_page",
    "truncate_or_offload",
    "truncate_utf8",
]


# 按 UTF-8 字节上限安全截断长文本，避免单次工具输出撑爆上下文
def truncate_utf8(text: str, max_bytes: int) -> str:
    data = text.encode("utf-8")
    if len(data) <= max_bytes:
        return text
    return data[:max_bytes].decode("utf-8", errors="ignore") + "\n…（输出已截断）"


# 返回默认工具大输出落盘目录（遵循 MY_HELPER_DATA 环境变量，回退至仓库 data/workspace/tool_outputs）
def default_offload_dir() -> Path:
    data_root = Path(os.getenv("MY_HELPER_DATA", str(REPO_ROOT / "data"))).resolve()
    return data_root / "workspace" / OFFLOAD_SUBDIR


# 清洗落盘文件名前缀标签，剔除路径穿越字符与非安全符号
def _sanitize_tag(tag: str) -> str:
    cleaned = re.sub(r"[^a-z0-9_-]+", "-", (tag or "").strip().lower()).strip("-_")
    return cleaned[:24] or "output"


# 对超长无换行单行做软折行，确保 read_markdown 按行分页与 FTS5 检索有效
def _soft_wrap_lines(text: str, max_line_chars: int) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    if max_line_chars <= 0:
        return normalized
    wrapped: list[str] = []
    for line in normalized.split("\n"):
        if len(line) <= max_line_chars:
            wrapped.append(line)
            continue
        pos = 0
        length = len(line)
        while pos < length:
            end = min(pos + max_line_chars, length)
            if end < length:
                split_at = line.rfind(" ", pos + max_line_chars // 2, end + 1)
                if split_at > pos:
                    end = split_at
            piece = line[pos:end].rstrip(" ") if end < length else line[pos:end]
            wrapped.append(piece if piece else line[pos:end])
            pos = end + 1 if (end < length and line[end] == " ") else end
    return "\n".join(wrapped)


# 将待落盘文本严格裁剪到 max_offload_bytes 以内，保证不超过 FTS5 检索文件上限
def _cap_offload_text(text: str, max_offload_bytes: int) -> str:
    raw = text.encode("utf-8")
    if len(raw) <= max_offload_bytes:
        return text
    notice = f"\n{_OFFLOAD_CAP_NOTICE}"
    notice_bytes = len(notice.encode("utf-8"))
    if max_offload_bytes <= notice_bytes:
        return raw[:max_offload_bytes].decode("utf-8", errors="ignore")
    budget = max_offload_bytes - notice_bytes
    trimmed = raw[:budget].decode("utf-8", errors="ignore")
    if "\n" in trimmed:
        head_part = trimmed.rsplit("\n", 1)[0]
        if head_part:
            trimmed = head_part
    return trimmed + notice


# 懒清理落盘目录中的过期或超量临时输出文件，防止磁盘堆积与 FTS5 内存膨胀
def _cleanup_offload_dir(
    target_dir: Path,
    *,
    keep_name: str,
    max_files: int,
    ttl_seconds: float,
) -> None:
    now = time.time()
    others: list[tuple[int, str, Path]] = []
    for item in target_dir.iterdir():
        if item.name == keep_name or not item.name.endswith(".txt") or item.name.startswith("."):
            continue
        try:
            if not item.is_file() or item.is_symlink():
                continue
            st = item.stat()
        except OSError:
            continue
        if ttl_seconds > 0 and (now - st.st_mtime) > ttl_seconds:
            try:
                item.unlink()
            except OSError:
                pass
            continue
        others.append((st.st_mtime_ns, item.name, item))

    if max_files > 0:
        others.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)
        for _, _, path in others[max(0, max_files - 1) :]:
            try:
                path.unlink()
            except OSError:
                pass


# 将超长工具输出原子落盘到目标目录并触发懒清理（单线程同步无让出执行，天然避免并发写入与清理互删）
def _write_offload_file(
    target_dir: Path,
    *,
    tag: str,
    content: str,
    max_files: int,
    ttl_seconds: float,
) -> str:
    payload = content.encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()[:8]
    target_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    filename = f"{stamp}-{_sanitize_tag(tag)}-{digest}.txt"
    atomic_write_text(target_dir / filename, content)
    _cleanup_offload_dir(
        target_dir,
        keep_name=filename,
        max_files=max_files,
        ttl_seconds=ttl_seconds,
    )
    return filename


# 按 UTF-8 字节上限安全截取文本前缀，不切碎多字节字符
def _slice_utf8_prefix(text: str, max_bytes: int) -> str:
    if max_bytes <= 0:
        return ""
    return text.encode("utf-8")[:max_bytes].decode("utf-8", errors="ignore")


# 按 UTF-8 字节上限安全截取文本后缀，不切碎多字节字符
def _slice_utf8_suffix(text: str, max_bytes: int) -> str:
    if max_bytes <= 0:
        return ""
    raw = text.encode("utf-8")
    return raw[-max_bytes:].decode("utf-8", errors="ignore")


# 在字节与行数双重预算内从头部贪心选取尽可能多的完整行，返回选取行数
def _take_head_lines(lines: list[str], budget: int, max_lines: int) -> int:
    used = 0
    count = 0
    for line in lines:
        if count >= max_lines:
            break
        size = len(line.encode("utf-8")) + (1 if count > 0 else 0)
        if used + size > budget:
            break
        used += size
        count += 1
    return count


# 在字节与行数双重预算内从尾部贪心选取尽可能多的完整行（不越过 min_index），返回选取行数
def _take_tail_lines(lines: list[str], budget: int, max_lines: int, min_index: int = 0) -> int:
    used = 0
    count = 0
    for idx in range(len(lines) - 1, min_index - 1, -1):
        if count >= max_lines:
            break
        size = len(lines[idx].encode("utf-8")) + (1 if count > 0 else 0)
        if used + size > budget:
            break
        used += size
        count += 1
    return count


# 统一拼装 TOAST 输出截断说明与分页续读/全文检索调用提示
def _format_offload_notice(
    *,
    summary: str,
    total: int,
    display_path: str,
    display_root: str,
    start_line: int,
    end_line: int,
    action: str = "分页读取",
) -> str:
    return (
        f"…（输出已截断：{summary}完整共 {total} 行，已保存至 {display_path}；"
        f'可用 read_markdown(path="{display_path}", start_line={start_line}, end_line={end_line}) {action}，'
        f'或用 search_markdown(query="关键词", root="{display_root}") 检索）'
    )


# 渲染 head 模式整行预览与 TOAST 续读指针（适合网页正文与长文章）
def _render_head_preview(
    lines: list[str],
    max_bytes: int,
    max_lines: int,
    display_path: str,
    display_root: str,
) -> str:
    total = len(lines)
    head_count = _take_head_lines(lines, max_bytes, max_lines)
    if head_count == 0:
        preview = _slice_utf8_prefix(lines[0], max_bytes)
        notice = _format_offload_notice(
            summary="以上仅含第 1 行前缀，",
            total=total,
            display_path=display_path,
            display_root=display_root,
            start_line=1,
            end_line=min(total, 200),
        )
        return f"{preview}\n{notice}"

    preview = "\n".join(lines[:head_count])
    notice = _format_offload_notice(
        summary=f"以上为第 1-{head_count} 行预览，",
        total=total,
        display_path=display_path,
        display_root=display_root,
        start_line=min(total, head_count + 1),
        end_line=min(total, head_count + 200),
        action="续读",
    )
    return f"{preview}\n{notice}"


# 渲染 head_tail 模式首尾整行预览与中间省略行号指针（适合 pytest 与命令日志）
def _render_head_tail_preview(
    lines: list[str],
    max_bytes: int,
    max_lines: int,
    display_path: str,
    display_root: str,
) -> str:
    if max_lines < 2:
        return _render_head_preview(lines, max_bytes, max_lines, display_path, display_root)
    total = len(lines)
    head_budget = max_bytes // 2
    tail_budget = max_bytes - head_budget
    head_line_budget = max_lines // 2
    tail_line_budget = max_lines - head_line_budget
    head_count = _take_head_lines(lines, head_budget, head_line_budget)
    tail_count = _take_tail_lines(lines, tail_budget, tail_line_budget, min_index=head_count)

    # 若首尾恰好贴合（仅因拼接换行多出 1 字节触发卸载），退让 1 行以保证存在明确的省略区间
    if head_count + tail_count >= total:
        if head_count > 1:
            head_count -= 1
        elif tail_count > 1:
            tail_count -= 1
        else:
            return _render_head_preview(lines, max_bytes, max_lines, display_path, display_root)

    if head_count >= 1 and tail_count >= 1:
        omit_start = head_count + 1
        omit_end = total - tail_count
        omitted = omit_end - omit_start + 1
        head_block = "\n".join(lines[:head_count])
        tail_block = "\n".join(lines[total - tail_count :])
        notice = _format_offload_notice(
            summary=f"中间省略第 {omit_start}-{omit_end} 行，共省略 {omitted} 行；",
            total=total,
            display_path=display_path,
            display_root=display_root,
            start_line=omit_start,
            end_line=min(omit_end, omit_start + 199),
            action="查看中间内容",
        )
        return f"{head_block}\n\n{notice}\n\n{tail_block}"

    head_block = "\n".join(lines[:head_count]) if head_count > 0 else _slice_utf8_prefix(lines[0], head_budget)
    tail_block = (
        "\n".join(lines[total - tail_count :])
        if tail_count > 0
        else _slice_utf8_suffix(lines[-1], tail_budget)
    )
    start_hint = max(1, head_count + 1)
    notice = _format_offload_notice(
        summary="",
        total=total,
        display_path=display_path,
        display_root=display_root,
        start_line=start_hint,
        end_line=min(total, start_hint + 199),
    )
    return f"{head_block}\n\n{notice}\n\n{tail_block}"


# 极简 TOAST 输出卸载原语：未超行数与字节双重上限直接透传，先触者胜触发原子落盘与带行号指针预览
def truncate_or_offload(
    text: str,
    max_bytes: int,
    *,
    max_lines: int = DEFAULT_MAX_PREVIEW_LINES,
    tag: str = "output",
    mode: str = "head",
    offload_dir: Path | None = None,
    display_root: str = f"data/workspace/{OFFLOAD_SUBDIR}",
    max_offload_bytes: int = DEFAULT_MAX_OFFLOAD_BYTES,
    soft_wrap_chars: int = DEFAULT_SOFT_WRAP_CHARS,
    max_files: int = DEFAULT_OFFLOAD_MAX_FILES,
    ttl_seconds: float = DEFAULT_OFFLOAD_TTL_SECONDS,
) -> str:
    max_bytes = require_positive_int(max_bytes, "max_bytes")
    max_lines = require_positive_int(max_lines, "max_lines")
    if mode not in {"head", "head_tail"}:
        raise ValueError("mode 只能是 head 或 head_tail。")
    if len(text.encode("utf-8")) <= max_bytes and len(text.splitlines()) <= max_lines:
        return text

    prepared = _cap_offload_text(_soft_wrap_lines(text, soft_wrap_chars), max_offload_bytes)
    lines = prepared.splitlines() or [""]
    if len(prepared.encode("utf-8")) <= max_bytes and len(lines) <= max_lines:
        return prepared

    target_dir = offload_dir.resolve() if offload_dir is not None else default_offload_dir()
    try:
        filename = _write_offload_file(
            target_dir,
            tag=tag,
            content=prepared,
            max_files=max_files,
            ttl_seconds=ttl_seconds,
        )
    except OSError:
        head_count = _take_head_lines(lines, max_bytes, max_lines)
        if head_count > 0:
            return "\n".join(lines[:head_count]) + "\n…（输出已截断）"
        return truncate_utf8(text, max_bytes)

    clean_root = display_root.rstrip("/") or f"data/workspace/{OFFLOAD_SUBDIR}"
    display_path = f"{clean_root}/{filename}"
    if mode == "head_tail":
        return _render_head_tail_preview(lines, max_bytes, max_lines, display_path, clean_root)
    return _render_head_preview(lines, max_bytes, max_lines, display_path, clean_root)


# 单源按行号与单次读取字节上限渲染单页行切片（支持传统 'N: ' 与 Akashic '     N→' 两种格式及续读提示）
def _render_numbered_page(
    page_lines: list[str],
    *,
    display_path: str,
    total: int,
    start_line: int,
    end_line: int,
    max_bytes: int,
    arrow_format: bool = False,
    page_limit: int | None = None,
) -> str:
    actual_end = min(total, end_line)
    numbered = (
        [f"{start_line + idx:>6}→{line}" for idx, line in enumerate(page_lines)]
        if arrow_format
        else [f"{start_line + idx}: {line}" for idx, line in enumerate(page_lines)]
    )

    # 按当前坐标系拼装下一步续读调用示例
    def _next_call_hint(next_line: int) -> str:
        if arrow_format:
            next_offset = next_line - 1
            lim = page_limit if page_limit is not None else max(1, end_line - start_line + 1)
            return f'read_markdown(path="{display_path}", offset={next_offset}, limit={lim})'
        return f'read_markdown(path="{display_path}", start_line={next_line}, end_line={actual_end})'

    full_header = f"文件：{display_path}（共 {total} 行，显示第 {start_line}-{actual_end} 行）"
    full_output = f"{full_header}\n" + "\n".join(numbered)
    if len(full_output.encode("utf-8")) <= max_bytes:
        if arrow_format and actual_end < total:
            return (
                f"{full_output}\n"
                f"（后续还有第 {actual_end + 1}-{total} 行，可用 {_next_call_hint(actual_end + 1)} 续读）"
            )
        return full_output

    body_budget = max(0, max_bytes - len(full_header.encode("utf-8")) - 1)
    count = _take_head_lines(numbered, body_budget, len(numbered))
    if count > 0:
        shown_end = start_line + count - 1
        header = f"文件：{display_path}（共 {total} 行，显示第 {start_line}-{shown_end} 行）"
        body = "\n".join(numbered[:count])
        notice = (
            f"…（输出已截断：单次读取达到 {max_bytes} 字节上限，已显示第 {start_line}-{shown_end} 行；"
            f"可用 {_next_call_hint(shown_end + 1)} 续读）"
        )
        return f"{header}\n{body}\n{notice}"

    header = f"文件：{display_path}（共 {total} 行，第 {start_line} 行单行超过单次 {max_bytes} 字节上限，仅显示前缀）"
    prefix = _slice_utf8_prefix(numbered[0], body_budget)
    if start_line < actual_end or (arrow_format and start_line < total):
        notice = (
            f"…（输出已截断：第 {start_line} 行单行超过 {max_bytes} 字节上限，仅显示安全前缀；"
            f"可用 {_next_call_hint(start_line + 1)} 读取后续行）"
        )
    else:
        notice = f"…（输出已截断：第 {start_line} 行单行超过 {max_bytes} 字节上限，仅显示安全前缀）"
    return f"{header}\n{prefix}\n{notice}" if prefix else f"{header}\n{notice}"


# 流式逐行分页读取任意大小 UTF-8 文本文件（按 readline 有界块读防超长单行 OOM，O(页大小) 内存）
def read_text_file_page(
    target: Path,
    *,
    display_path: str,
    start_line: int | None = None,
    end_line: int | None = None,
    offset: int | None = None,
    limit: int | None = None,
    max_lines: int = 400,
    max_bytes: int = 65536,
    max_line_bytes: int = 256 * 1024,
    line_filter: Callable[[str], str] | None = None,
) -> str:
    if isinstance(max_line_bytes, bool) or not isinstance(max_line_bytes, int) or max_line_bytes < 1:
        raise ValueError("max_line_bytes 必须是正整数。")
    use_offset = offset is not None or limit is not None
    if use_offset and (start_line is not None or end_line is not None):
        raise ValueError("不能同时混用 start_line/end_line 与 offset/limit，请二选一。")
    if use_offset:
        off = 0 if offset is None else offset
        lim = min(120, max_lines) if limit is None else limit
        if isinstance(off, bool) or not isinstance(off, int) or off < 0:
            raise ValueError("offset 必须是非负整数（>= 0）。")
        if isinstance(lim, bool) or not isinstance(lim, int) or lim < 1:
            raise ValueError("limit 必须是正整数（>= 1）。")
        if lim > max_lines:
            raise ValueError(f"单次最多读取 {max_lines} 行。")
        s_line, e_line, page_lim = off + 1, off + lim, lim
    else:
        s_line = 1 if start_line is None else start_line
        e_line = 120 if end_line is None else end_line
        if isinstance(s_line, bool) or not isinstance(s_line, int) or isinstance(e_line, bool) or not isinstance(e_line, int):
            raise ValueError("行号范围无效：start_line 与 end_line 必须是整数。")
        if s_line < 1 or e_line < s_line:
            raise ValueError("行号范围无效：start_line >= 1 且 end_line >= start_line。")
        if e_line - s_line + 1 > max_lines:
            raise ValueError(f"单次最多读取 {max_lines} 行。")
        off, page_lim = 0, None

    page_lines: list[str] = []
    truncated_lines: list[int] = []
    page_bytes_accum = 0
    page_cap = max_bytes + 4096
    # 每次 readline 上限与单行保留前缀均严格有界，防止百兆单行在截断前撑爆内存
    chunk_limit = min(max_line_bytes, max(max_bytes + 64, 65536))
    keep_limit = min(max_line_bytes, max_bytes + 64)
    total = 0
    try:
        with target.open("r", encoding="utf-8", errors="strict") as stream:
            while True:
                chunk = stream.readline(chunk_limit)
                if not chunk:
                    break
                total += 1
                in_page = s_line <= total <= e_line and page_bytes_accum <= page_cap
                kept = chunk[:keep_limit] if in_page else ""
                line_truncated = bool(in_page and len(chunk) > keep_limit and chunk[keep_limit:].rstrip("\r\n"))
                while not chunk.endswith("\n"):
                    nxt = stream.readline(chunk_limit)
                    if not nxt:
                        break
                    if in_page:
                        rem_keep = keep_limit - len(kept)
                        if rem_keep > 0:
                            kept += nxt[:rem_keep]
                        if len(nxt) > rem_keep and nxt[rem_keep:].rstrip("\r\n"):
                            line_truncated = True
                    chunk = nxt
                if in_page:
                    clean_line = kept.rstrip("\r\n")
                    if line_filter is not None:
                        clean_line = line_filter(clean_line)
                    if line_truncated:
                        truncated_lines.append(total)
                        clean_line = f"{clean_line} …[单行超过安全读取上限，已截断]"
                    page_lines.append(clean_line)
                    page_bytes_accum += len(clean_line.encode("utf-8")) + 16
    except UnicodeDecodeError as error:
        raise ValueError("目标文件不是有效的 UTF-8 文本。") from error
    if total == 0:
        return f"文件：{display_path}（空文件，共 0 行）"
    if s_line > total:
        if use_offset:
            raise ValueError(
                f"文件：{display_path} 共 {total} 行，offset={off} 超出范围；有效范围为 0 到 {total - 1}。"
            )
        raise ValueError(
            f"文件：{display_path} 共 {total} 行，没有第 {s_line} 行；请使用 1 到 {total} 之间的有效行号范围重试。"
        )
    rendered = _render_numbered_page(
        page_lines,
        display_path=display_path,
        total=total,
        start_line=s_line,
        end_line=e_line,
        max_bytes=max_bytes,
        arrow_format=use_offset,
        page_limit=page_lim,
    )
    if truncated_lines and "输出已截断" not in rendered:
        shown_lines = ", ".join(str(n) for n in truncated_lines[:5])
        suffix = "…" if len(truncated_lines) > 5 else ""
        rendered = (
            f"{rendered}\n"
            f"…（输出已截断：第 {shown_lines}{suffix} 行超过单行 {max_line_bytes} 字符安全读取上限，仅显示安全前缀）"
        )
    return rendered


# 以先 lstat/大小预检再 O_NONBLOCK/O_NOFOLLOW 限长读的方式安全读取常规 UTF-8 文本文件（免疫 FIFO 阻塞与大文件 OOM）
def read_bounded_utf8_file(target: Path, *, path: str, max_bytes: int) -> str:
    try:
        st = target.lstat()
    except FileNotFoundError as error:
        raise ValueError(f"文件不存在：{path}") from error
    if stat.S_ISDIR(st.st_mode):
        raise ValueError("目标路径是目录，不能读取或编辑。")
    if not stat.S_ISREG(st.st_mode):
        raise ValueError("目标路径不是普通文件，拒绝操作符号链接、管道或设备文件。")
    if st.st_size > max_bytes:
        raise ValueError(f"目标文件超过 {max_bytes} 字节上限，拒绝加载。")
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(target, flags)
    except FileNotFoundError as error:
        raise ValueError(f"文件不存在：{path}") from error
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("目标路径不是普通文件，拒绝操作符号链接、管道或设备文件。")
        raw = stream.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError(f"目标文件超过 {max_bytes} 字节上限，拒绝加载。")
    try:
        return raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as error:
        raise ValueError("目标文件不是有效的 UTF-8 文本。") from error
