"""Layer 3 无内部依赖基础原语：仓库根目录、时间/日期、正整数校验、原子写盘、.env 加载与 TOAST 输出卸载。"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import threading
import time
from datetime import UTC, date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
_CN_WEEKDAYS = ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日")
OFFLOAD_SUBDIR = "tool_outputs"
DEFAULT_MAX_OFFLOAD_BYTES = 1024 * 1024
DEFAULT_MAX_PREVIEW_LINES = 200
DEFAULT_SOFT_WRAP_CHARS = 1000
DEFAULT_OFFLOAD_MAX_FILES = 20
DEFAULT_OFFLOAD_TTL_SECONDS = 24 * 3600
_OFFLOAD_CAP_NOTICE = "…（原始输出超过落盘上限，后续字节未保存）"
_OFFLOAD_LOCK = threading.Lock()


# 获取当前北京时间（Asia/Shanghai 带时区 datetime）
def now_shanghai() -> datetime:
    return datetime.now(SHANGHAI_TZ)


# 获取当前北京时间自然日日期
def today_shanghai() -> date:
    return datetime.now(SHANGHAI_TZ).date()


# 安全解析可选日期对象或 YYYY-MM-DD 字符串，非法或空值返回 None
def parse_iso_date(raw: object) -> date | None:
    if isinstance(raw, datetime):
        return raw.date()
    if isinstance(raw, date):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    candidate = text[:10] if len(text) > 10 and text[10] in {"T", " "} else text
    try:
        return date.fromisoformat(candidate)
    except ValueError:
        return None


# 严格校验参数为正整数（>= 1 且拒绝布尔值）
def require_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} 必须是正整数。")
    return value


# 严格校验参数为非负有限浮点数（>= 0 且拒绝布尔值、NaN 与 Inf）
def require_non_negative_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} 必须是非负有限数字。")
    return float(value)


# 通过同目录 .tmp- 临时文件与 os.replace 原子落盘 UTF-8 文本（可选在写内容前通过 fchmod 设置权限如 0o600）
def atomic_write_text(target: Path, content: str, *, mode: int | None = None) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            if mode is not None and hasattr(os, "fchmod"):
                os.fchmod(handle.fileno(), mode)
            handle.write(content)
        if mode is not None and not hasattr(os, "fchmod"):
            os.chmod(tmp_path, mode)
        os.replace(tmp_path, target)
        if mode is not None:
            os.chmod(target, mode)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


# 将日期格式化为带中文星期与时区的统一展示文本（如 2026-11-16（星期一，北京时间））
def format_date_with_weekday(day: date) -> str:
    return f"{day.isoformat()}（{_CN_WEEKDAYS[day.weekday()]}，北京时间）"


# 读取本地 .env 文件（默认仓库根目录 .env）并将未设置的 KEY=VALUE 注入当前进程环境变量
def load_dotenv(dotenv_path: Path | None = None) -> None:
    target = dotenv_path if dotenv_path is not None else (REPO_ROOT / ".env")
    if not target.is_file():
        return
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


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


# 将超长工具输出在互斥锁保护下原子落盘到目标目录并触发懒清理，避免并发写入与清理互删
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
    with _OFFLOAD_LOCK:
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


# 按行号与单次读取字节上限分页渲染文件内容，触发字节截断时更新真实页眉区间并附带续读指针
def format_read_markdown_page(
    lines: list[str],
    *,
    display_path: str,
    start_line: int,
    end_line: int,
    max_bytes: int,
) -> str:
    total = len(lines)
    actual_end = min(total, end_line)
    numbered = [f"{n}: {lines[n - 1]}" for n in range(start_line, actual_end + 1)]
    full_header = f"文件：{display_path}（共 {total} 行，显示第 {start_line}-{actual_end} 行）"
    full_output = f"{full_header}\n" + "\n".join(numbered)
    if len(full_output.encode("utf-8")) <= max_bytes:
        return full_output

    body_budget = max(0, max_bytes - len(full_header.encode("utf-8")) - 1)
    count = _take_head_lines(numbered, body_budget, len(numbered))
    if count > 0:
        shown_end = start_line + count - 1
        header = f"文件：{display_path}（共 {total} 行，显示第 {start_line}-{shown_end} 行）"
        body = "\n".join(numbered[:count])
        notice = (
            f"…（输出已截断：单次读取达到 {max_bytes} 字节上限，已显示第 {start_line}-{shown_end} 行；"
            f'可用 read_markdown(path="{display_path}", start_line={shown_end + 1}, end_line={actual_end}) 续读）'
        )
        return f"{header}\n{body}\n{notice}"

    header = f"文件：{display_path}（共 {total} 行，第 {start_line} 行单行超过单次 {max_bytes} 字节上限，仅显示前缀）"
    prefix = _slice_utf8_prefix(numbered[0], body_budget)
    if start_line < actual_end:
        notice = (
            f"…（输出已截断：第 {start_line} 行单行超过 {max_bytes} 字节上限，仅显示安全前缀；"
            f'可用 read_markdown(path="{display_path}", start_line={start_line + 1}, end_line={actual_end}) 读取后续行）'
        )
    else:
        notice = f"…（输出已截断：第 {start_line} 行单行超过 {max_bytes} 字节上限，仅显示安全前缀）"
    return f"{header}\n{prefix}\n{notice}" if prefix else f"{header}\n{notice}"


# 从模型输出文本中稳健提取首个完整 JSON 对象（兼容 Markdown 代码块、前置说明与尾部多余内容）
def parse_json_object(raw: str) -> dict[str, object]:
    text = raw.strip()
    candidates: list[str] = []
    fence = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL)
    if fence:
        candidates.append(fence.group(1).strip())
    candidates.append(text)

    decoder = json.JSONDecoder()
    last_error: json.JSONDecodeError | None = None
    for candidate in candidates:
        pos = 0
        while True:
            start = candidate.find("{", pos)
            if start == -1:
                break
            try:
                parsed, _ = decoder.raw_decode(candidate, start)
            except json.JSONDecodeError as error:
                last_error = error
                pos = start + 1
                continue
            if isinstance(parsed, dict):
                return parsed
            pos = start + 1

    if last_error is not None:
        raise last_error
    raise ValueError("结果必须是 JSON 对象。")


# 将待处理的历史消息格式化为紧凑文本，供记忆整理或上下文压缩模型阅读
def format_message_transcript(batch: list[dict[str, object]], max_item_chars: int = 1000) -> str:
    lines: list[str] = []
    for msg in batch:
        role = "用户" if msg.get("role") == "user" else "助手"
        content = str(msg.get("content") or "").strip()
        if len(content) > max_item_chars:
            content = content[:max_item_chars] + "…"
        lines.append(f"[{role} #{msg.get('id')}] {content}")
    return "\n".join(lines)


# 按轮次边界对齐并截断消息批次，避免在上限处劈开同一组 user 与 assistant 对话
def select_turn_aligned_batch(
    messages: list[dict[str, object]],
    cutoff: int,
    max_batch: int,
) -> list[dict[str, object]]:
    clamped = min(cutoff, len(messages))
    if clamped <= 0:
        return []
    if max_batch > 0 and clamped > max_batch:
        clamped = max_batch - (max_batch % 2) if max_batch >= 2 else max_batch
    if (
        1 < clamped < len(messages)
        and messages[clamped - 1].get("role") == "user"
        and messages[clamped].get("role") == "assistant"
    ):
        clamped -= 1
    clamped = max(1, clamped)
    return messages[:clamped]


# 按消息条数、总字符数或强制动态红线挑选保留最近消息后的待处理前缀批次，未达门槛或不足最小批大小时返回 None
def select_threshold_batch(
    messages: list[dict[str, object]],
    *,
    max_messages: int | None,
    max_chars: int | None,
    keep_recent: int,
    min_batch: int,
    max_batch: int,
    force_trigger: bool = False,
) -> list[dict[str, object]] | None:
    if not messages:
        return None
    if not force_trigger:
        total_chars = sum(len(str(msg.get("content") or "")) for msg in messages)
        hit_messages = max_messages is not None and len(messages) >= max_messages
        hit_chars = max_chars is not None and total_chars >= max_chars
        if not hit_messages and not hit_chars:
            return None
    cutoff = len(messages) - max(0, keep_recent)
    if cutoff < min_batch or cutoff <= 0:
        return None
    return select_turn_aligned_batch(messages, cutoff, max_batch)
