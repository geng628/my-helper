"""附件原子落盘、工作区安全出站解析与 send_file 回合隔离单元测试（TDD）。"""
from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import stat
from collections.abc import AsyncIterator
from datetime import date
from pathlib import Path

import pytest

from personal_assistant.assistant.attachments import (
    MAX_ATTACHMENT_BYTES,
    MAX_OUTBOUND_FILES_PER_TURN,
    AttachmentMeta,
    OutboundFile,
    OutboundFileCollector,
    build_inbound_attachments_prompt,
    detect_media_type,
    format_content_disposition_attachment,
    format_inbound_attachments_note,
    open_safe_regular_file,
    open_workspace_file,
    resolve_workspace_outbound_file,
    sanitize_attachment_filename,
    save_uploaded_bytes,
    save_uploaded_stream,
)

_PNG_SAMPLE = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDRfake-png-bytes"
_JPEG_SAMPLE = b"\xff\xd8\xff\xe0\x00\x10JFIFfake-jpeg-bytes"
_GIF_SAMPLE = b"GIF89a\x01\x00\x01\x00fake-gif"
_WEBP_SAMPLE = b"RIFF\x18\x00\x00\x00WEBPfake-webp-bytes"


# 记录读取字节数的有界测试流（用于验证超限上传在读满流前即中止，防止 OOM）
class _CountingInfiniteStream(io.RawIOBase):
    # 初始化总长度与已读取字节计数器
    def __init__(self, total_bytes: int, fill: bytes = b"x") -> None:
        self._remaining = total_bytes
        self._fill = fill
        self.bytes_read = 0

    # 按请求块大小吐出字节并累计读取量
    def read(self, size: int = -1) -> bytes:
        if self._remaining <= 0:
            return b""
        take = self._remaining if size is None or size < 0 else min(size, self._remaining)
        self._remaining -= take
        self.bytes_read += take
        return self._fill * take


# 测试文件名净化：剥离路径穿越、控制符、引号、连点与过长名称，保留安全 Unicode 词干并回退 file.bin
def test_sanitize_attachment_filename_and_content_disposition() -> None:
    assert sanitize_attachment_filename("report.pdf") == "report.pdf"
    assert sanitize_attachment_filename("学习笔记 (终版).MD") == "学习笔记_终版.md"
    assert sanitize_attachment_filename("../../etc/passwd") == "passwd"
    assert sanitize_attachment_filename(r"C:\Users\alice\photo (1).PNG") == "photo_1.png"
    assert sanitize_attachment_filename('bad"name;evil\r\nX-Inject: 1.txt') == "bad_name_evilX-Inject_1.txt"
    assert sanitize_attachment_filename("a..b..txt") == "a_b.txt"
    assert sanitize_attachment_filename("") == "file.bin"
    assert sanitize_attachment_filename("   ") == "file.bin"
    assert sanitize_attachment_filename("../..") == "file.bin"
    assert sanitize_attachment_filename("....") == "file.bin"
    assert sanitize_attachment_filename("???.png") == "file.png"
    long_name = sanitize_attachment_filename("a" * 300 + ".txt")
    assert long_name.endswith(".txt") and len(long_name) <= 120

    disp = format_content_disposition_attachment("中文 报告.pdf")
    assert disp.startswith('attachment; filename="file.pdf"; filename*=UTF-8\'\'')
    assert "\r" not in disp and "\n" not in disp
    disp_png = format_content_disposition_attachment("截图.png")
    assert disp_png.startswith('attachment; filename="file.png"; filename*=UTF-8\'\'')
    disp_ascii = format_content_disposition_attachment("summary_2026.md")
    assert disp_ascii.startswith('attachment; filename="summary_2026.md"; filename*=UTF-8\'\'')


# 测试魔数与 MIME 检测：PNG/JPEG/GIF/WEBP 即使以通用二进制类型或无扩展名上传也能识别为 image/*
def test_detect_media_type_image_magic_and_fallbacks() -> None:
    assert detect_media_type("blob.bin", _PNG_SAMPLE, "application/octet-stream") == "image/png"
    assert detect_media_type("blob", _JPEG_SAMPLE, "") == "image/jpeg"
    assert detect_media_type("anim.dat", _GIF_SAMPLE, "") == "image/gif"
    assert detect_media_type("pic.unknown", _WEBP_SAMPLE, "") == "image/webp"
    assert detect_media_type("note.txt", b"hello", "") == "text/plain"
    assert detect_media_type("custom.dat", b"abc", "application/pdf; charset=utf-8") == "application/pdf"
    assert detect_media_type("opaque.unknownext123", b"abc", "bad mime/with spaces") == "application/octet-stream"


# 测试原子上传落盘：目录结构、0600 权限、SHA-256、零临时文件残留、空/超限拒绝与流式早停防 OOM
def test_save_uploaded_bytes_and_stream_atomic_and_limits(tmp_path: Path) -> None:
    ws = tmp_path / "data" / "workspace"
    ws.mkdir(parents=True)

    meta = save_uploaded_bytes(
        ws,
        _PNG_SAMPLE,
        filename="截图 01.png",
        media_type="application/octet-stream",
        today=date(2026, 12, 6),
    )
    assert isinstance(meta, AttachmentMeta)
    assert meta.rel_path.startswith("uploads/2026-12-06/")
    assert meta.rel_path.endswith("_截图_01.png")
    assert meta.filename == "截图_01.png"
    assert meta.kind == "image"
    assert meta.media_type == "image/png"
    assert meta.size_bytes == len(_PNG_SAMPLE)
    assert meta.sha256 == hashlib.sha256(_PNG_SAMPLE).hexdigest()

    saved_file = ws / meta.rel_path
    assert saved_file.is_file()
    assert saved_file.read_bytes() == _PNG_SAMPLE
    assert stat.S_IMODE(saved_file.stat().st_mode) == 0o600
    assert not list(saved_file.parent.glob(".tmp-*"))

    # 空文件与超限字节立即拒绝且不落盘
    with pytest.raises(ValueError, match="空"):
        save_uploaded_bytes(ws, b"", filename="empty.txt", today=date(2026, 12, 6))
    with pytest.raises(ValueError, match="上限"):
        save_uploaded_bytes(ws, b"abcdef", filename="big.txt", max_bytes=5, today=date(2026, 12, 6))

    # 流式上传超限时必须在读完前中止（绝不把超大流全读入内存），且自动清理临时文件
    huge_stream = _CountingInfiniteStream(total_bytes=10 * 1024 * 1024)
    with pytest.raises(ValueError, match="上限"):
        save_uploaded_stream(
            ws,
            huge_stream,
            filename="huge.bin",
            max_bytes=1024,
            today=date(2026, 12, 6),
        )
    assert huge_stream.bytes_read <= 128 * 1024
    assert not list((ws / "uploads" / "2026-12-06").glob(".tmp-*"))


# 测试上传落盘拒绝工作区、uploads 目录或日期子目录为符号链接
def test_save_uploaded_bytes_rejects_symlink_directories(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()

    ws_sym = tmp_path / "ws_link"
    os.symlink(outside, ws_sym)
    with pytest.raises(ValueError, match="符号链接"):
        save_uploaded_bytes(ws_sym, b"hi", filename="a.txt", today=date(2026, 12, 6))

    ws = tmp_path / "ws"
    ws.mkdir()
    os.symlink(outside, ws / "uploads")
    with pytest.raises(ValueError, match="符号链接"):
        save_uploaded_bytes(ws, b"hi", filename="a.txt", today=date(2026, 12, 6))

    (ws / "uploads").unlink()
    (ws / "uploads").mkdir()
    os.symlink(outside, ws / "uploads" / "2026-12-06")
    with pytest.raises(ValueError, match="符号链接"):
        save_uploaded_bytes(ws, b"hi", filename="a.txt", today=date(2026, 12, 6))


# 测试工作区安全出站解析：阻断越界、软链、中间软链目录、FIFO、目录、data/config/memory、硬链与超限文件
def test_resolve_workspace_outbound_file_security_boundaries(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    ws = data_root / "workspace"
    cfg = data_root / "config"
    mem = data_root / "memory"
    st_dir = data_root / "state"
    for d in (ws / "reports", ws / "uploads" / "2026-12-06", cfg, mem, st_dir):
        d.mkdir(parents=True)

    (tmp_path / ".env").write_text("SECRET_ENV=1\n", encoding="utf-8")
    (tmp_path / "config").mkdir(parents=True)
    (tmp_path / "config" / "models.dsl").write_text("use deepseek sk-proj-secret\n", encoding="utf-8")
    (cfg / "models.dsl").write_text("use deepseek sk-secret\n", encoding="utf-8")
    (mem / "MEMORY.md").write_text("# Memory\n", encoding="utf-8")
    (st_dir / "web_auth.token").write_text("secret-token\n", encoding="utf-8")
    (ws / "reports" / "chart.png").write_bytes(_PNG_SAMPLE)
    (ws / "uploads" / "2026-12-06" / "abc12345_doc.txt").write_text("hello", encoding="utf-8")
    (ws / "big.bin").write_bytes(b"0" * 32)
    (ws / "telegram.json").write_text('{"bot_token": "x"}', encoding="utf-8")

    # 合法工作区相对路径与 data/workspace/ 前缀均应解析成功，且 open_workspace_file 返回定位在 0 的流
    out1 = resolve_workspace_outbound_file(ws, "reports/chart.png", caption=" 走势图 ", data_root=data_root)
    assert isinstance(out1, OutboundFile)
    assert out1.rel_path == "reports/chart.png"
    assert out1.kind == "image"
    assert out1.media_type == "image/png"
    assert out1.caption == "走势图"

    stream2, out2 = open_workspace_file(
        ws,
        "data/workspace/uploads/2026-12-06/abc12345_doc.txt",
        data_root=data_root,
        require_uploads_prefix=True,
    )
    with stream2:
        assert stream2.read() == b"hello"
    assert out2.rel_path == "uploads/2026-12-06/abc12345_doc.txt"
    assert out2.kind == "file"

    # open_safe_regular_file 拒绝空文件（allow_empty=False）与 OSError 过长路径转 ValueError
    empty_file = ws / "empty.txt"
    empty_file.write_bytes(b"")
    with pytest.raises(ValueError, match="空"):
        open_safe_regular_file(empty_file, allow_empty=False)

    # require_uploads_prefix=True 拒绝非 uploads/ 路径
    with pytest.raises(ValueError, match="uploads"):
        resolve_workspace_outbound_file(
            ws,
            "reports/chart.png",
            data_root=data_root,
            require_uploads_prefix=True,
        )

    # 符号链接（末段与中间目录）、硬链接指向 config/state/memory/.env/project config、FIFO、目录、路径穿越、ENAMETOOLONG 与敏感路径全部拦截
    os.symlink(cfg / "models.dsl", ws / "sym_cfg.txt")
    os.symlink(ws / "reports" / "chart.png", ws / "sym_inside.png")
    os.symlink(ws / "reports", ws / "sym_dir")
    os.link(cfg / "models.dsl", ws / "hl_models.txt")
    os.link(st_dir / "web_auth.token", ws / "hl_token.txt")
    os.link(mem / "MEMORY.md", ws / "hl_memory.txt")
    os.link(tmp_path / ".env", ws / "hl_dotenv.txt")
    os.link(tmp_path / "config" / "models.dsl", ws / "hl_proj_cfg.txt")
    fifo_path = ws / "pipe.fifo"
    os.mkfifo(fifo_path)

    for bad_path in (
        "",
        "   ",
        "bad\x00path",
        str(ws / "reports" / "chart.png"),
        "../config/models.dsl",
        "reports/../../memory/MEMORY.md",
        "data/config/models.dsl",
        "data/memory/MEMORY.md",
        "data/state/web_auth.token",
        "data/workspace",
        "telegram.json",
        "reports",
        "sym_cfg.txt",
        "sym_inside.png",
        "sym_dir/chart.png",
        "hl_models.txt",
        "hl_token.txt",
        "hl_memory.txt",
        "hl_dotenv.txt",
        "hl_proj_cfg.txt",
        "pipe.fifo",
        "missing.txt",
        "uploads/" + ("a" * 300),
    ):
        with pytest.raises(ValueError):
            resolve_workspace_outbound_file(ws, bad_path, data_root=data_root)

    # 超出 max_bytes 拒绝
    with pytest.raises(ValueError, match="上限"):
        resolve_workspace_outbound_file(ws, "big.bin", max_bytes=16, data_root=data_root)


# 测试单线程无锁 OutboundFileCollector 的上限校验、顺序快照与零线程锁属性
def test_outbound_file_collector_lockless_limits_and_snapshot() -> None:
    collector = OutboundFileCollector(max_files=2)
    assert not hasattr(collector, "_lock")
    f1 = OutboundFile("a.txt", "a.txt", "file", "text/plain", 5, "first")
    f2 = OutboundFile("b.png", "b.png", "image", "image/png", 10, "second")
    f3 = OutboundFile("c.txt", "c.txt", "file", "text/plain", 3, "third")
    assert collector.add(f1) == 1
    assert collector.add(f2) == 2
    with pytest.raises(ValueError, match="上限"):
        collector.add(f3)
    assert collector.snapshot() == (f1, f2)


# 测试 FilesPolicy 允许助手读取 data/workspace/uploads/ 中的上传文本，同时保持 config/state 隔离
def test_memory_store_can_read_uploaded_text_in_workspace_uploads(tmp_path: Path) -> None:
    from personal_assistant.assistant.memory import MemoryStore

    data_root = tmp_path / "data"
    mem = MemoryStore(data_root)
    meta = save_uploaded_bytes(
        mem.workspace_dir,
        "第一行上传文本\n第二行内容\n".encode("utf-8"),
        filename="notes.txt",
        today=date(2026, 12, 6),
    )
    content = mem.read_markdown(f"data/workspace/{meta.rel_path}")
    assert "第一行上传文本" in content
    listed = mem.list_files("data/workspace/uploads", "*.txt")
    assert meta.rel_path in listed

    note = format_inbound_attachments_note([meta])
    assert f"data/workspace/{meta.rel_path}" in note
    assert "notes.txt" in note
    assert format_inbound_attachments_note([]) == ""
    assert "请帮我总结" in build_inbound_attachments_prompt([meta], "请帮我总结")
    assert "查看并说明内容" in build_inbound_attachments_prompt([meta], "")
    assert build_inbound_attachments_prompt([], "纯文本") == "纯文本"


# 用于并发回合隔离测试的纯异步脚本化假模型（双会话在异步屏障处重叠调用 send_file，验证零串文件）
class _BarrierSendFileLLM:
    # 保存目标文件路径与并发异步屏障
    def __init__(self, files_by_prompt: dict[str, str], barrier: asyncio.Barrier) -> None:
        self._files_by_prompt = files_by_prompt
        self._barrier = barrier
        self._step_by_session: dict[str, int] = {}
        self.last_usage = None
        self.abort_entered = asyncio.Event()
        self._abort_never = asyncio.Event()

    # 首步同步进入 send_file 工具调用，第二步输出纯文本结束回合；指定中止会话则挂起等待取消
    async def stream(
        self,
        context: object,
        options: object = None,
    ) -> AsyncIterator[object]:
        from personal_assistant.ai import (
            AssistantMessage,
            StreamDone,
            TextDelta,
            ToolCall,
        )

        del context
        sid = getattr(options, "session_id", None) or "default"
        if sid == "session-c":
            self.abort_entered.set()
            await self._abort_never.wait()
        step = self._step_by_session.get(sid, 0)
        self._step_by_session[sid] = step + 1
        if step == 0:
            await self._barrier.wait()
            target_file = self._files_by_prompt[sid]
            call = ToolCall(
                id=f"call_{sid}",
                name="send_file",
                arguments=json.dumps({"path": target_file, "caption": f"from-{sid}"}),
            )
            msg = AssistantMessage(blocks=(call,), stop_reason="toolUse")
            yield StreamDone(reason="toolUse", message=msg)
            return
        reply = f"sent:{sid}"
        msg = AssistantMessage.from_text(reply, stop_reason="stop")
        yield TextDelta(content_index=0, text=reply, partial=msg)
        yield StreamDone(reason="stop", message=msg)

    # 满足 ModelInvoker 协议
    async def complete(self, context: object, options: object = None) -> object:
        async for ev in self.stream(context, options):
            if hasattr(ev, "message"):
                return ev.message  # type: ignore[union-attr]
        raise AssertionError("unreachable")

    # 异步关闭空实现
    async def aclose(self) -> None:
        return None


# 测试 send_file 工具配置启用、独立无采集器容错、单轮上限、并发回合严格隔离与取消不泄漏
async def test_send_file_tool_isolation_limits_and_standalone_fallback(tmp_path: Path) -> None:
    from personal_assistant.agent.tools import ToolRegistry
    from personal_assistant.assistant.app import AssistantApp
    from personal_assistant.assistant.background_turn import BLOCKED_BACKGROUND_TOOLS
    from personal_assistant.assistant.builtin_tools import MemoryToolsetProvider
    from personal_assistant.assistant.commands import ToolsConfig
    from personal_assistant.assistant.memory import MemoryStore
    from personal_assistant.shared.primitives import REPO_ROOT

    cfg = ToolsConfig.load(REPO_ROOT / "config" / "tools.json", project_root=REPO_ROOT)
    assert "send_file" in cfg.enabled_tools
    assert "send_file" in BLOCKED_BACKGROUND_TOOLS
    await cfg.plugin_manager.terminate_all()

    data_root = tmp_path / "data"
    ws = data_root / "workspace"
    ws.mkdir(parents=True)
    (ws / "a.txt").write_text("alpha", encoding="utf-8")
    (ws / "b.txt").write_text("beta", encoding="utf-8")
    (data_root / "config").mkdir(parents=True)
    (data_root / "config" / "models.dsl").write_text("use deepseek sk-secret\n", encoding="utf-8")

    # 1. 无回合收集器（如独立 CLI/单测直接调工具）时仍严格校验并友好提示，不崩溃
    mem = MemoryStore(data_root)
    reg = ToolRegistry()
    reg.register_provider(MemoryToolsetProvider(mem))
    r_plain = await reg.execute("send_file", json.dumps({"path": "a.txt", "caption": ""}))
    assert r_plain.is_error is False
    assert "a.txt" in r_plain.content
    r_bad = await reg.execute("send_file", json.dumps({"path": "../config/models.dsl"}))
    assert r_bad.is_error is True

    # 2. 单轮数量上限（10 个）验证
    collector = OutboundFileCollector(max_files=MAX_OUTBOUND_FILES_PER_TURN)
    for idx in range(MAX_OUTBOUND_FILES_PER_TURN):
        r_ok = await reg.execute(
            "send_file",
            json.dumps({"path": "a.txt", "caption": f"#{idx}"}),
            context={"outbound_collector": collector},
        )
        assert r_ok.is_error is False
    r_cap = await reg.execute(
        "send_file",
        json.dumps({"path": "a.txt"}),
        context={"outbound_collector": collector},
    )
    assert r_cap.is_error is True and "上限" in r_cap.content
    assert len(collector.snapshot()) == MAX_OUTBOUND_FILES_PER_TURN

    # 3. 双会话并发重叠调用 send_file：零跨会话串文件泄漏
    barrier = asyncio.Barrier(2)
    llm = _BarrierSendFileLLM({"session-a": "a.txt", "session-b": "b.txt"}, barrier)
    app = await AssistantApp.create(
        data_root=data_root,
        config_path=REPO_ROOT / "config" / "tools.json",
        project_root=REPO_ROOT,
        llm=llm,
        auto_consolidate=False,
        auto_compact=False,
    )
    try:
        res_a, res_b = await asyncio.gather(
            app.chat("请发送 session-a 的文件", chat_id="session-a"),
            app.chat("请发送 session-b 的文件", chat_id="session-b"),
        )
        files_a = res_a["files"]
        files_b = res_b["files"]
        assert isinstance(files_a, list) and len(files_a) == 1
        assert isinstance(files_b, list) and len(files_b) == 1
        assert files_a[0]["rel_path"] == "a.txt" and files_a[0]["caption"] == "from-session-a"
        assert files_b[0]["rel_path"] == "b.txt" and files_b[0]["caption"] == "from-session-b"

        # 4. 在途取消的回合不发射 done 也不泄漏文件
        frames: list[dict[str, object]] = []

        # 消费挂起流并收集全部事件帧
        async def _consume_abort() -> None:
            async for frame in app.stream_chat("取消测试", chat_id="session-c"):
                frames.append(frame)

        consume_task = asyncio.create_task(_consume_abort())
        await llm.abort_entered.wait()
        assert app.abort_turn("session-c", reason="测试中止") is True
        await consume_task
        assert len(frames) == 1 and frames[0]["type"] == "aborted"
        assert MAX_ATTACHMENT_BYTES == 20 * 1024 * 1024
    finally:
        await app.aclose()


# 回归测试：确定性模拟 lstat 与 os.open 之间的 TOCTOU 竞争（膨胀超限、截断为空、软链 ELOOP、硬链 models.dsl）并断言零 FD 泄漏
def test_open_safe_regular_file_and_workspace_toctou_guards_zero_fd_leak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import personal_assistant.assistant.attachments as att_mod

    data_root = tmp_path / "data"
    ws = data_root / "workspace"
    cfg = data_root / "config"
    ws.mkdir(parents=True)
    cfg.mkdir(parents=True)
    secret_file = cfg / "models.dsl"
    secret_file.write_text("use deepseek sk-TOCTOU-SECRET-KEY\n", encoding="utf-8")

    real_open = os.open
    real_close = os.close

    # 1) 竞态膨胀超 max_bytes：预检通过后 os.open 前文件增大，fstat 必须拦截并精确关闭 fd（零 FD 泄漏）
    grow_file = ws / "grow.txt"
    grow_file.write_bytes(b"ok")
    closed_fds: list[int] = []
    opened_fds: list[int] = []

    # 包装 os.open：在打开前把目标文件撑大超过 max_bytes 并记录返回的 fd
    def _open_after_grow(path: object, flags: int, *args: object, **kwargs: object) -> int:
        grow_file.write_bytes(b"X" * 64)
        fd = real_open(path, flags, *args, **kwargs)  # type: ignore[arg-type]
        opened_fds.append(fd)
        return fd

    # 包装 os.close 记录已释放的 fd
    def _spy_close(fd: int) -> None:
        closed_fds.append(fd)
        real_close(fd)

    with monkeypatch.context() as mp:
        mp.setattr(att_mod.os, "open", _open_after_grow)
        mp.setattr(att_mod.os, "close", _spy_close)
        with pytest.raises(ValueError, match="上限"):
            open_safe_regular_file(grow_file, max_bytes=16, allow_empty=False)
    assert len(opened_fds) == 1 and closed_fds == opened_fds

    # 2) 竞态截断为空（allow_empty=False）：fstat 必须拦截并精确关闭 fd（零 FD 泄漏）
    trunc_file = ws / "trunc.txt"
    trunc_file.write_bytes(b"non-empty")
    opened_fds.clear()
    closed_fds.clear()

    # 在 os.open 前将目标文件截断为 0 字节
    def _open_after_trunc(path: object, flags: int, *args: object, **kwargs: object) -> int:
        trunc_file.write_bytes(b"")
        fd = real_open(path, flags, *args, **kwargs)  # type: ignore[arg-type]
        opened_fds.append(fd)
        return fd

    with monkeypatch.context() as mp:
        mp.setattr(att_mod.os, "open", _open_after_trunc)
        mp.setattr(att_mod.os, "close", _spy_close)
        with pytest.raises(ValueError, match="为空"):
            open_safe_regular_file(trunc_file, max_bytes=64, allow_empty=False)
    assert len(opened_fds) == 1 and closed_fds == opened_fds

    # 3) 竞态替换为符号链接：O_NOFOLLOW 触发 ELOOP 并被收口为 ValueError（未打开任何 fd）
    sym_swap = ws / "sym_swap.txt"
    sym_swap.write_bytes(b"safe")

    # 在 os.open 前将普通文件替换为指向受保护文件的符号链接
    def _open_after_symlink_swap(path: object, flags: int, *args: object, **kwargs: object) -> int:
        sym_swap.unlink()
        os.symlink(secret_file, sym_swap)
        return real_open(path, flags, *args, **kwargs)  # type: ignore[arg-type]

    with monkeypatch.context() as mp:
        mp.setattr(att_mod.os, "open", _open_after_symlink_swap)
        with pytest.raises(ValueError, match="无法打开文件"):
            open_safe_regular_file(sym_swap, max_bytes=1024)

    # 4) open_workspace_file 竞态硬链替换：预检通过后在 os.open 前将工作区文件替换为 data/config/models.dsl 硬链接，
    #    打开后 fstat(fd) 必须复核 (st_dev, st_ino) 并拦截且精确关闭 fd，绝不泄漏 SECRET
    victim = ws / "report.txt"
    victim.write_text("harmless", encoding="utf-8")
    opened_fds.clear()
    closed_fds.clear()

    # 在 os.open 前将工作区文件替换为受保护凭据文件的硬链接
    def _open_after_hardlink_swap(path: object, flags: int, *args: object, **kwargs: object) -> int:
        victim.unlink()
        os.link(secret_file, victim)
        fd = real_open(path, flags, *args, **kwargs)  # type: ignore[arg-type]
        opened_fds.append(fd)
        return fd

    with monkeypatch.context() as mp:
        mp.setattr(att_mod.os, "open", _open_after_hardlink_swap)
        mp.setattr(att_mod.os, "close", _spy_close)
        with pytest.raises(ValueError, match="硬链接|受保护"):
            open_workspace_file(ws, "report.txt", data_root=data_root)
    assert len(opened_fds) == 1 and closed_fds == opened_fds
