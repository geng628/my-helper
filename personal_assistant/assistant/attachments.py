"""工作区附件原子落盘原语、安全普通文件打开与回合作用域出站收集器（纯标准库）。"""
from __future__ import annotations

import hashlib
import io
import mimetypes
import os
import re
import stat
import tempfile
import threading
import unicodedata
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import BinaryIO, Literal
from urllib.parse import quote

from personal_assistant.ai import ImageBlock
from personal_assistant.shared.files_policy import (
    DEFAULT_REJECT_PATHS,
    DEFAULT_REJECT_SEGMENTS,
    collect_protected_inodes,
    hits_protected_inode,
    is_sensitive_path,
    normalize_segment,
    protected_data_subdirs,
)
from personal_assistant.shared.primitives import (
    normalize_unfollowed_path,
    reject_symlink,
    require_positive_int,
    today_shanghai,
)

MAX_ATTACHMENT_BYTES = 20 * 1024 * 1024
MAX_OUTBOUND_FILES_PER_TURN = 10
MAX_VISION_IMAGE_BYTES = 5 * 1024 * 1024
MAX_VISION_IMAGES_PER_TURN = 4
MAX_VISION_IMAGES_PER_CONTEXT = 4
MAX_VISION_HISTORY_TURNS = 2
UPLOADS_SUBDIR = "uploads"
DEFAULT_INBOUND_ATTACHMENT_PROMPT = "我刚刚发送了上述附件，请查看并说明内容或等待我的进一步指示。"
_INBOUND_ATTACHMENT_HEADER = "【用户本轮附带以下工作区文件】"
_DATE_ENVELOPE_LINE_RE = re.compile(r"^\[当前日期：[^\]]+\]\r?\n")
_HEADER_BODY_SPLIT_RE = re.compile(r"\r?\n\r?\n")
_INBOUND_IMAGE_LINE_RE = re.compile(r"^- 图片：`([^`\r\n]+)`（")
_MAX_FILENAME_CHARS = 120
_MAX_CAPTION_CHARS = 1024
_STREAM_CHUNK_BYTES = 64 * 1024
_MIME_TOKEN_RE = re.compile(r"^[a-z0-9][a-z0-9.!#$&^_+-]*/[a-z0-9][a-z0-9.!#$&^_+-]*$")

__all__ = [
    "AttachmentMeta",
    "DEFAULT_INBOUND_ATTACHMENT_PROMPT",
    "LoadedWorkspaceImages",
    "MAX_ATTACHMENT_BYTES",
    "MAX_OUTBOUND_FILES_PER_TURN",
    "MAX_VISION_HISTORY_TURNS",
    "MAX_VISION_IMAGES_PER_CONTEXT",
    "MAX_VISION_IMAGES_PER_TURN",
    "MAX_VISION_IMAGE_BYTES",
    "OutboundFile",
    "OutboundFileCollector",
    "TurnImageCollector",
    "UPLOADS_SUBDIR",
    "build_inbound_attachments_prompt",
    "detect_media_type",
    "extract_inbound_image_paths",
    "format_content_disposition_attachment",
    "format_inbound_attachments_note",
    "load_workspace_image",
    "load_workspace_images",
    "open_safe_regular_file",
    "open_workspace_file",
    "resolve_workspace_outbound_file",
    "sanitize_attachment_filename",
    "save_uploaded_bytes",
    "save_uploaded_stream",
    "sniff_image_magic",
]


# 已原子落盘到 data/workspace/uploads/ 的入站附件元数据
@dataclass(frozen=True)
class AttachmentMeta:
    rel_path: str
    filename: str
    kind: Literal["image", "file"]
    media_type: str
    size_bytes: int
    sha256: str

    # 序列化为适合 HTTP JSON 与日志消费的标准字典
    def to_dict(self) -> dict[str, object]:
        return {
            "rel_path": self.rel_path,
            "filename": self.filename,
            "kind": self.kind,
            "media_type": self.media_type,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
        }


# 已通过工作区安全边界校验的待回传出站文件描述
@dataclass(frozen=True)
class OutboundFile:
    rel_path: str
    filename: str
    kind: Literal["image", "file"]
    media_type: str
    size_bytes: int
    caption: str = ""

    # 序列化为适合 SSE done 帧与通道发送消费的标准字典
    def to_dict(self) -> dict[str, object]:
        return {
            "rel_path": self.rel_path,
            "filename": self.filename,
            "kind": self.kind,
            "media_type": self.media_type,
            "size_bytes": self.size_bytes,
            "caption": self.caption,
        }


# 单回合作用域的线程安全出站文件收集器（每轮独立实例化，严防并发会话串文件）
class OutboundFileCollector:
    # 初始化单轮出站文件上限与互斥锁
    def __init__(self, *, max_files: int = MAX_OUTBOUND_FILES_PER_TURN) -> None:
        self._max_files = require_positive_int(max_files, "max_files")
        self._lock = threading.Lock()
        self._items: list[OutboundFile] = []

    # 将已校验的出站文件加入当前回合队列，超出每轮上限时抛出 ValueError
    def add(self, item: OutboundFile) -> int:
        with self._lock:
            if len(self._items) >= self._max_files:
                raise ValueError(f"单轮最多回传 {self._max_files} 个文件，已达上限。")
            self._items.append(item)
            return len(self._items)

    # 返回当前回合已入队出站文件的不可变元组快照
    def snapshot(self) -> tuple[OutboundFile, ...]:
        with self._lock:
            return tuple(self._items)


# 批量加载工作区图片的结构化结果：已校验多模态图片块与优雅降级提示元组
@dataclass(frozen=True)
class LoadedWorkspaceImages:
    images: tuple[ImageBlock, ...] = ()
    notices: tuple[str, ...] = ()


# 单回合作用域的线程安全工作区图片收集器（供 inspect_image 在 ReAct 轮内注入多模态图片，严防跨会话串图）
class TurnImageCollector:
    # 初始化单轮图片张数上限、互斥锁与待注入队列
    def __init__(self, *, max_images: int = MAX_VISION_IMAGES_PER_TURN) -> None:
        self._max_images = require_positive_int(max_images, "max_images")
        self._lock = threading.Lock()
        self._total = 0
        self._pending: list[tuple[str, ImageBlock]] = []

    # 返回当前回合已累计收集的图片总数
    @property
    def count(self) -> int:
        with self._lock:
            return self._total

    # 校验单轮上限后将工作区图片加入待注入队列，返回当前累计张数
    def add(self, rel_path: str, image: ImageBlock) -> int:
        with self._lock:
            if self._total >= self._max_images:
                raise ValueError(f"单轮最多加载 {self._max_images} 张工作区图片，已达上限。")
            self._total += 1
            self._pending.append((rel_path, image))
            return self._total

    # 原子取出并清空当前轮次新收集的待注入图片列表（供 TurnContextProjector 消费）
    def drain_pending(self) -> tuple[tuple[str, ImageBlock], ...]:
        with self._lock:
            if not self._pending:
                return ()
            items = tuple(self._pending)
            self._pending.clear()
            return items


# 严格净化上传或下载文件名：剥离目录与控制字符、消除引号/特殊符号与连续点，保留安全 Unicode 词干并回退 file.bin
def sanitize_attachment_filename(raw_name: str | None, *, fallback: str = "file.bin") -> str:
    text = str(raw_name or "")
    text = "".join(
        ch for ch in text if unicodedata.category(ch) not in {"Cc", "Cf", "Cs", "Zl", "Zp"}
    )
    segments = [seg for seg in re.split(r"[/\\]+", text) if seg and seg not in {".", ".."}]
    base = (segments[-1] if segments else "").strip().lstrip(".")
    if not base:
        return fallback

    stem = base
    ext = ""
    if "." in base:
        cand_stem, cand_ext = base.rsplit(".", 1)
        clean_ext = re.sub(r"[^A-Za-z0-9]+", "", cand_ext).lower()
        if clean_ext and len(clean_ext) <= 16:
            stem = cand_stem
            ext = f".{clean_ext}"

    cleaned_chars = [ch if (ch.isalnum() or ch in {"_", "-"}) else "_" for ch in stem]
    safe_stem = re.sub(r"_+", "_", "".join(cleaned_chars)).strip("._-")
    if not safe_stem:
        return f"file{ext}" if ext else fallback

    max_stem_len = max(1, _MAX_FILENAME_CHARS - len(ext))
    safe_stem = safe_stem[:max_stem_len].rstrip("._-") or "file"
    return f"{safe_stem}{ext}"


# 生成防响应头注入且兼容非 ASCII 文件名的 Content-Disposition: attachment 响应头值（ASCII 回退保留扩展名）
def format_content_disposition_attachment(filename: str) -> str:
    safe = sanitize_attachment_filename(filename)
    if "." in safe:
        stem, _, ext = safe.rpartition(".")
        ascii_ext = re.sub(r"[^A-Za-z0-9]+", "", ext)
    else:
        stem, ascii_ext = safe, ""
    ascii_chars = [ch if (ch.isascii() and (ch.isalnum() or ch in {"_", "-"})) else "_" for ch in stem]
    ascii_stem = re.sub(r"_+", "_", "".join(ascii_chars)).strip("._-") or "file"
    ascii_name = f"{ascii_stem}.{ascii_ext}" if ascii_ext else ascii_stem
    encoded = quote(safe, safe="")
    return f'attachment; filename="{ascii_name}"; filename*=UTF-8\'\'{encoded}'


# 严格按文件头魔数识别受支持的多模态图片 MIME（仅 PNG/JPEG/GIF/WEBP，绝不信任扩展名或声明头）
def sniff_image_magic(head: bytes) -> str | None:
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    return None


# 基于图片文件头魔数、声明类型与扩展名推断规范 MIME 类型（优先识别真实 PNG/JPEG/GIF/WEBP）
def detect_media_type(filename: str, head: bytes, declared_media_type: str = "") -> str:
    magic = sniff_image_magic(head)
    if magic is not None:
        return magic

    clean_declared = str(declared_media_type or "").split(";", 1)[0].strip().lower()
    if (
        clean_declared
        and clean_declared != "application/octet-stream"
        and _MIME_TOKEN_RE.fullmatch(clean_declared)
    ):
        return clean_declared

    guessed, _ = mimetypes.guess_type(filename, strict=False)
    if guessed and _MIME_TOKEN_RE.fullmatch(guessed.lower()):
        return guessed.lower()
    return "application/octet-stream"


# 将字节数格式化为简洁可读的大小标签（供模型提示与界面复用）
def _format_size_bytes(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KiB"
    return f"{size_bytes / (1024 * 1024):.2f} MiB"


# 逐级确保工作区下的上传目录链存在且全路径不含符号链接（阻断中间软链目录逃逸）
def _ensure_safe_upload_dir(workspace_root: Path | str, day_str: str) -> Path:
    ws = normalize_unfollowed_path(workspace_root)
    reject_symlink(ws, "工作区目录")
    if ws.exists() and not ws.is_dir():
        raise ValueError(f"工作区路径不是目录：{ws}")
    ws.mkdir(parents=True, exist_ok=True)
    reject_symlink(ws, "工作区目录")

    cur = ws
    for part in (UPLOADS_SUBDIR, day_str):
        cur = cur / part
        reject_symlink(cur, f"上传目录 {part}")
        if cur.exists() and not cur.is_dir():
            raise ValueError(f"上传目录路径不是有效目录：{cur}")
        cur.mkdir(exist_ok=True)
        reject_symlink(cur, f"上传目录 {part}")
    return cur


# 流式有界读取上传字节流并经 .tmp -> fsync -> os.replace 原子落盘到 workspace/uploads/YYYY-MM-DD/
def save_uploaded_stream(
    workspace_root: Path | str,
    stream: BinaryIO,
    *,
    filename: str | None = None,
    media_type: str = "",
    max_bytes: int = MAX_ATTACHMENT_BYTES,
    today: date | None = None,
) -> AttachmentMeta:
    limit = require_positive_int(max_bytes, "max_bytes")
    day_str = (today if today is not None else today_shanghai()).isoformat()
    day_dir = _ensure_safe_upload_dir(workspace_root, day_str)
    safe_name = sanitize_attachment_filename(filename)
    stored_name = f"{uuid.uuid4().hex[:8]}_{safe_name}"
    target = day_dir / stored_name
    reject_symlink(target, "附件目标文件")

    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-upload-", dir=str(day_dir))
    tmp_path = Path(tmp_name)
    hasher = hashlib.sha256()
    head = bytearray()
    total_bytes = 0
    try:
        with os.fdopen(fd, "wb") as handle:
            if hasattr(os, "fchmod"):
                os.fchmod(handle.fileno(), 0o600)
            while True:
                read_size = min(_STREAM_CHUNK_BYTES, limit - total_bytes + 1)
                chunk = stream.read(read_size)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > limit:
                    raise ValueError(f"附件大小超过上限（最大 {limit} 字节）。")
                if len(head) < 16:
                    head.extend(chunk[: 16 - len(head)])
                hasher.update(chunk)
                handle.write(chunk)
            if total_bytes == 0:
                raise ValueError("附件内容为空，拒绝保存。")
            handle.flush()
            os.fsync(handle.fileno())
        if not hasattr(os, "fchmod"):
            os.chmod(tmp_path, 0o600)
        reject_symlink(target, "附件目标文件")
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    detected_mime = detect_media_type(safe_name, bytes(head), media_type)
    kind: Literal["image", "file"] = "image" if detected_mime.startswith("image/") else "file"
    return AttachmentMeta(
        rel_path=f"{UPLOADS_SUBDIR}/{day_str}/{stored_name}",
        filename=safe_name,
        kind=kind,
        media_type=detected_mime,
        size_bytes=total_bytes,
        sha256=hasher.hexdigest(),
    )


# 校验非空与上限后将内存字节串原子落盘到 workspace/uploads/YYYY-MM-DD/
def save_uploaded_bytes(
    workspace_root: Path | str,
    data: bytes,
    *,
    filename: str | None = None,
    media_type: str = "",
    max_bytes: int = MAX_ATTACHMENT_BYTES,
    today: date | None = None,
) -> AttachmentMeta:
    limit = require_positive_int(max_bytes, "max_bytes")
    if not isinstance(data, (bytes, bytearray)):
        raise ValueError("上传内容必须是字节串。")
    if not data:
        raise ValueError("附件内容为空，拒绝保存。")
    if len(data) > limit:
        raise ValueError(f"附件大小超过上限（最大 {limit} 字节）。")
    return save_uploaded_stream(
        workspace_root,
        io.BytesIO(data),
        filename=filename,
        media_type=media_type,
        max_bytes=limit,
        today=today,
    )


# 单源安全打开普通文件原语：先 lstat 校验再 O_NOFOLLOW|O_NONBLOCK 打开并 fstat 复核（零 TOCTOU、统一收口 OSError）
def open_safe_regular_file(
    path: Path | str,
    *,
    max_bytes: int = MAX_ATTACHMENT_BYTES,
    allow_empty: bool = True,
    label: str = "",
) -> tuple[BinaryIO, int]:
    limit = require_positive_int(max_bytes, "max_bytes")
    target = Path(os.path.abspath(Path(path)))
    display = label or target.name
    try:
        st = os.lstat(target)
    except FileNotFoundError as exc:
        raise ValueError(f"文件不存在：{display}") from exc
    except OSError as exc:
        raise ValueError(f"无法访问文件：{display}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise ValueError(f"禁止访问符号链接：{display}")
    if stat.S_ISDIR(st.st_mode):
        raise ValueError(f"目标路径是目录而非普通文件：{display}")
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"目标路径不是普通文件（拒绝管道、设备或特殊文件）：{display}")
    if not allow_empty and st.st_size <= 0:
        raise ValueError(f"文件内容为空，拒绝操作：{display}")
    if st.st_size > limit:
        raise ValueError(f"文件大小（{st.st_size} 字节）超过上限（最大 {limit} 字节）。")

    open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(target, open_flags)
    except FileNotFoundError as exc:
        raise ValueError(f"文件不存在：{display}") from exc
    except OSError as exc:
        raise ValueError(f"无法打开文件：{display}") from exc

    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise ValueError(f"目标路径不是普通文件：{display}")
        if not allow_empty and fst.st_size <= 0:
            raise ValueError(f"文件内容为空，拒绝操作：{display}")
        if fst.st_size > limit:
            raise ValueError(f"文件大小（{fst.st_size} 字节）超过上限（最大 {limit} 字节）。")
        size_bytes = fst.st_size
    except BaseException:
        os.close(fd)
        raise

    return os.fdopen(fd, "rb"), size_bytes


# 校验并归一化工作区内相对路径（允许 data/workspace/<subpath> 或 <subpath>，拦截绝对路径、.. 与敏感段）
def _normalize_workspace_subpath(raw_path: str, *, require_uploads_prefix: bool) -> Path:
    if not isinstance(raw_path, str) or not raw_path.strip() or "\x00" in raw_path:
        raise ValueError("文件路径必须是非空字符串。")
    rel = Path(raw_path.strip().replace("\\", "/"))
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError("文件路径必须是 data/workspace 内的相对路径，且不能包含 ..。")
    parts = tuple(p for p in rel.parts if p not in {"", "."})
    if not parts:
        raise ValueError("请指定 data/workspace 内的具体文件路径。")

    if normalize_segment(parts[0]) == "data":
        if len(parts) < 2 or normalize_segment(parts[1]) != "workspace":
            raise ValueError("只能访问 data/workspace 目录内的文件，禁止访问 data/config、data/memory 或其他数据目录。")
        sub_parts = parts[2:]
    else:
        sub_parts = parts

    if not sub_parts:
        raise ValueError("请指定 data/workspace 内的具体文件路径。")
    bad_seg = is_sensitive_path(sub_parts, DEFAULT_REJECT_SEGMENTS, DEFAULT_REJECT_PATHS)
    if bad_seg is None:
        bad_seg = is_sensitive_path(("data", "workspace", *sub_parts), DEFAULT_REJECT_SEGMENTS, DEFAULT_REJECT_PATHS)
    if bad_seg is not None:
        raise ValueError(f"禁止访问受保护路径：{bad_seg}")
    if require_uploads_prefix and (len(sub_parts) < 2 or sub_parts[0] != UPLOADS_SUBDIR):
        raise ValueError("附件路径必须位于 data/workspace/uploads/ 目录内。")
    return Path(*sub_parts)


# 严格校验并打开工作区普通文件流，返回 (TOCTOU 安全文件流, OutboundFile)；全链路拦截软链、硬链敏感文件、FIFO 与越界
def open_workspace_file(
    workspace_root: Path | str,
    path: str,
    *,
    caption: str = "",
    max_bytes: int = MAX_ATTACHMENT_BYTES,
    data_root: Path | None = None,
    require_uploads_prefix: bool = False,
) -> tuple[BinaryIO, OutboundFile]:
    limit = require_positive_int(max_bytes, "max_bytes")
    sub = _normalize_workspace_subpath(path, require_uploads_prefix=require_uploads_prefix)
    rel_posix = sub.as_posix()
    ws = normalize_unfollowed_path(workspace_root)
    reject_symlink(ws, "工作区目录")
    if not ws.is_dir():
        raise ValueError("工作区目录不存在。")
    try:
        ws_resolved = ws.resolve(strict=True)
    except OSError as exc:
        raise ValueError("工作区目录不可访问。") from exc

    cur = ws
    for idx, part in enumerate(sub.parts):
        cur = cur / part
        try:
            st = os.lstat(cur)
        except FileNotFoundError as exc:
            raise ValueError(f"文件不存在：{rel_posix}") from exc
        except OSError as exc:
            raise ValueError(f"无法访问工作区路径：{rel_posix}") from exc
        if stat.S_ISLNK(st.st_mode):
            raise ValueError(f"禁止访问符号链接：{rel_posix}")
        is_last = idx == len(sub.parts) - 1
        if not is_last and not stat.S_ISDIR(st.st_mode):
            raise ValueError(f"路径中间段不是目录：{rel_posix}")

    try:
        resolved = cur.resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"无法解析工作区路径：{rel_posix}") from exc
    if not resolved.is_relative_to(ws_resolved):
        raise ValueError("文件路径超出工作区范围。")

    inferred_data = normalize_unfollowed_path(data_root) if data_root is not None else ws.parent
    protected_dirs = [
        *protected_data_subdirs((inferred_data,), DEFAULT_REJECT_PATHS),
        inferred_data / "memory",
    ]
    scan_roots = [inferred_data, ws]
    stop_roots = [ws, inferred_data]
    if inferred_data.parent != inferred_data:
        proj_root = inferred_data.parent
        scan_roots.extend((proj_root, proj_root / "config"))
        protected_dirs.append(proj_root / "config")
        stop_roots.append(proj_root)
    protected_inodes = collect_protected_inodes(
        scan_roots,
        DEFAULT_REJECT_SEGMENTS,
        reject_paths=DEFAULT_REJECT_PATHS,
        protected_dirs=protected_dirs,
    )
    if hits_protected_inode(cur, stop_roots, protected_inodes):
        raise ValueError("禁止访问指向受保护目录或凭据文件的硬链接。")

    stream, size_bytes = open_safe_regular_file(
        cur,
        max_bytes=limit,
        allow_empty=True,
        label=rel_posix,
    )
    try:
        head = stream.read(16)
        stream.seek(0)
    except OSError as exc:
        stream.close()
        raise ValueError(f"读取工作区文件失败：{rel_posix}") from exc

    safe_name = sanitize_attachment_filename(cur.name)
    detected_mime = detect_media_type(safe_name, head)
    kind: Literal["image", "file"] = "image" if detected_mime.startswith("image/") else "file"
    clean_caption = str(caption or "").strip()[:_MAX_CAPTION_CHARS]
    outbound = OutboundFile(
        rel_path=rel_posix,
        filename=safe_name,
        kind=kind,
        media_type=detected_mime,
        size_bytes=size_bytes,
        caption=clean_caption,
    )
    return stream, outbound


# 校验并返回工作区出站文件元信息 OutboundFile（打开校验后即刻关闭句柄，无文件描述符泄漏）
def resolve_workspace_outbound_file(
    workspace_root: Path | str,
    path: str,
    *,
    caption: str = "",
    max_bytes: int = MAX_ATTACHMENT_BYTES,
    data_root: Path | None = None,
    require_uploads_prefix: bool = False,
) -> OutboundFile:
    stream, outbound = open_workspace_file(
        workspace_root,
        path,
        caption=caption,
        max_bytes=max_bytes,
        data_root=data_root,
        require_uploads_prefix=require_uploads_prefix,
    )
    stream.close()
    return outbound


# 安全加载单张工作区图片为中立 ImageBlock：复用 open_workspace_file 安全边界 + 5 MiB 上限 + 严格魔数校验
def load_workspace_image(
    workspace_root: Path | str,
    path: str,
    *,
    max_bytes: int = MAX_VISION_IMAGE_BYTES,
    data_root: Path | None = None,
    require_uploads_prefix: bool = False,
) -> ImageBlock:
    limit = require_positive_int(max_bytes, "max_bytes")
    stream, outbound = open_workspace_file(
        workspace_root,
        path,
        max_bytes=limit,
        data_root=data_root,
        require_uploads_prefix=require_uploads_prefix,
    )
    try:
        with stream:
            data = stream.read(limit + 1)
    except OSError as exc:
        raise ValueError(f"读取图片文件失败：{outbound.rel_path}") from exc
    if not data:
        raise ValueError(f"图片文件内容为空：{outbound.rel_path}")
    if len(data) > limit:
        raise ValueError(f"图片大小超过多模态上限（最大 {limit} 字节）：{outbound.rel_path}")
    magic_mime = sniff_image_magic(data[:16])
    if magic_mime is None:
        raise ValueError("文件头魔数校验未通过，仅支持真实的 PNG、JPEG、WEBP 或 GIF 图片。")
    return ImageBlock.from_bytes(data, magic_mime, filename=outbound.filename)


# 归一化用于去重的工作区图片路径键（剥离可选 data/workspace/ 前缀，保留原始展示串）
def _dedup_workspace_path_key(raw_path: str) -> str:
    cleaned = raw_path.strip().replace("\\", "/")
    if cleaned.startswith("data/workspace/"):
        return cleaned[len("data/workspace/") :]
    return cleaned


# 批量安全加载工作区图片：严格限流与魔数校验，单张缺失/伪造/超限/越界均优雅降级为可读提示而不崩溃回合
def load_workspace_images(
    workspace_root: Path | str,
    paths: Sequence[str],
    *,
    max_images: int = MAX_VISION_IMAGES_PER_TURN,
    max_bytes: int = MAX_VISION_IMAGE_BYTES,
    data_root: Path | None = None,
    require_uploads_prefix: bool = False,
) -> LoadedWorkspaceImages:
    cap = require_positive_int(max_images, "max_images")
    limit = require_positive_int(max_bytes, "max_bytes")
    unique_paths: list[str] = []
    seen_keys: set[str] = set()
    for raw in paths:
        clean = str(raw or "").strip()
        if not clean:
            continue
        key = _dedup_workspace_path_key(clean)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        unique_paths.append(clean)

    images: list[ImageBlock] = []
    notices: list[str] = []
    if len(unique_paths) > cap:
        excess = len(unique_paths) - cap
        notices.append(f"[图片数量超出上限（最多 {cap} 张），其余 {excess} 张仅以路径保留]")
        unique_paths = unique_paths[:cap]

    for item_path in unique_paths:
        try:
            block = load_workspace_image(
                workspace_root,
                item_path,
                max_bytes=limit,
                data_root=data_root,
                require_uploads_prefix=require_uploads_prefix,
            )
        except ValueError as exc:
            notices.append(f"[图片不可读取/已移除: {item_path}（{exc}）]")
            continue
        images.append(block)
    return LoadedWorkspaceImages(images=tuple(images), notices=tuple(notices))


# 仅从标准入站附件提示头（首段空行 LF/CRLF 之前）提取图片路径列表，绝不扫描普通对话正文
def extract_inbound_image_paths(text: str) -> tuple[str, ...]:
    if not isinstance(text, str) or not text:
        return ()
    stripped = _DATE_ENVELOPE_LINE_RE.sub("", text.lstrip())
    if not stripped.startswith(_INBOUND_ATTACHMENT_HEADER):
        return ()
    header_block = _HEADER_BODY_SPLIT_RE.split(stripped, maxsplit=1)[0]
    found: list[str] = []
    for line in header_block.splitlines()[1:]:
        matched = _INBOUND_IMAGE_LINE_RE.match(line.strip())
        if matched is not None:
            candidate = matched.group(1).strip()
            if candidate:
                found.append(candidate)
    return tuple(found)


# 将入站附件列表格式化为附着在当轮用户消息前的简洁中文说明，指引模型路径与可用处理方式
def format_inbound_attachments_note(items: Sequence[AttachmentMeta | OutboundFile]) -> str:
    if not items:
        return ""
    lines = [_INBOUND_ATTACHMENT_HEADER]
    for item in items:
        kind_label = "图片" if item.kind == "image" else "文件"
        lines.append(
            f"- {kind_label}：`data/workspace/{item.rel_path}`"
            f"（文件名：{item.filename}，类型：{item.media_type}，大小：{_format_size_bytes(item.size_bytes)}）"
        )
    lines.append(
        "提示：支持视觉的模型可直接查看本轮附带图片；文本/代码文件可用 `read_markdown` 查看，"
        "二进制/表格/图片也可用脚本或 `run_command` 处理；"
        "如需把生成的结果文件直接发回给用户，请调用 `send_file`。"
    )
    return "\n".join(lines)


# 将已校验入站附件与可选用户文案合并为单源回合提示词（供 Telegram 与网页端复用，空文案自动补默认引导）
def build_inbound_attachments_prompt(
    items: Sequence[AttachmentMeta | OutboundFile],
    user_text: str = "",
) -> str:
    clean_text = user_text.strip()
    if not items:
        return user_text
    note = format_inbound_attachments_note(items)
    body = clean_text or DEFAULT_INBOUND_ATTACHMENT_PROMPT
    return f"{note}\n\n{body}"
