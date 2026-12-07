"""edit_file 精确编辑工具与 read_markdown 大文件流式分页（offset/limit + N→ 行号）TDD 单元测试。"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from personal_assistant.assistant.app import AssistantApp
from personal_assistant.assistant.builtin_tools import MemoryToolsetProvider
from personal_assistant.assistant.memory import MemoryStore
from personal_assistant.shared.files_policy import FilesPolicy
from personal_assistant.shared.primitives import REPO_ROOT


# 测试 edit_file 精确替换、批量 replace_all、删除空串 new_text、自动备份与审计日志
async def test_edit_file_exact_replace_all_delete_and_backup(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    memory = MemoryStore(data_root)
    memory.write_workspace_file(
        "demo.py",
        "def greet(name: str) -> str:\n    msg = 'hello ' + name\n    return msg\n",
        mode="create",
    )

    provider = MemoryToolsetProvider(memory)
    registry_tools = {t.name: t for t in provider.build_tools()}
    assert "edit_file" in registry_tools

    app = await AssistantApp.create(
        data_root=data_root,
        config_path=REPO_ROOT / "config" / "tools.json",
        project_root=REPO_ROOT,
        auto_consolidate=False,
        auto_compact=False,
    )
    try:
        assert "edit_file" in app.tools.names

        # 1. 精确单处替换
        res1 = await app.tools.execute(
            "edit_file",
            json.dumps(
                {
                    "path": "data/workspace/demo.py",
                    "old_text": "msg = 'hello ' + name",
                    "new_text": "msg = f'hi {name}'",
                }
            ),
        )
        assert res1.is_error is False
        assert "1 处" in res1.content
        content1 = (memory.workspace_dir / "demo.py").read_text(encoding="utf-8")
        assert "msg = f'hi {name}'" in content1
        assert "msg = 'hello ' + name" not in content1
        backups = list((memory.workspace_dir / ".backups").glob("*-demo.py"))
        assert len(backups) == 1
        assert "msg = 'hello ' + name" in backups[0].read_text(encoding="utf-8")

        # 2. new_text 为空字符串时可精确删除目标片段（必须通过 ToolRegistry 参数校验）
        res_del = await app.tools.execute(
            "edit_file",
            json.dumps(
                {
                    "path": "demo.py",
                    "old_text": "    msg = f'hi {name}'\n",
                    "new_text": "",
                }
            ),
        )
        assert res_del.is_error is False
        content_del = (memory.workspace_dir / "demo.py").read_text(encoding="utf-8")
        assert "msg = f'hi {name}'" not in content_del

        # 3. 出现多处匹配：默认拒绝并报告准确次数且不修改文件；传 replace_all=true 批量替换
        memory.write_workspace_file("multi.txt", "alpha beta alpha gamma alpha\n", mode="create")
        amb = await app.tools.execute(
            "edit_file",
            json.dumps({"path": "multi.txt", "old_text": "alpha", "new_text": "ALPHA"}),
        )
        assert amb.is_error is True
        assert "3" in amb.content
        assert (memory.workspace_dir / "multi.txt").read_text(encoding="utf-8") == "alpha beta alpha gamma alpha\n"

        rep_all = await app.tools.execute(
            "edit_file",
            json.dumps(
                {
                    "path": "multi.txt",
                    "old_text": "alpha",
                    "new_text": "ALPHA",
                    "replace_all": True,
                }
            ),
        )
        assert rep_all.is_error is False
        assert "3 处" in rep_all.content
        assert (memory.workspace_dir / "multi.txt").read_text(encoding="utf-8") == "ALPHA beta ALPHA gamma ALPHA\n"
    finally:
        await app.aclose()


# 测试 edit_file 严格错误拦截与 FilesPolicy 安全边界（空 old_text、未命中、不存在、软链接、data/config 与路径逃逸）
async def test_edit_file_errors_and_security_boundaries(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    policy = FilesPolicy(
        project_root=tmp_path,
        read_roots=(data_root / "memory", data_root / "workspace"),
        write_root=data_root / "workspace",
        max_write_bytes=128,
    )
    memory = MemoryStore(data_root, policy=policy)
    memory.write_workspace_file("target.txt", "hello world\n", mode="create")
    (data_root / "config").mkdir(parents=True, exist_ok=True)
    (data_root / "config" / "models.dsl").write_text("use deepseek sk-test\n", encoding="utf-8")
    (tmp_path / "outside.txt").write_text("outside secret\n", encoding="utf-8")
    os.symlink(tmp_path / "outside.txt", memory.workspace_dir / "escape_link.txt")

    provider = MemoryToolsetProvider(memory)
    from personal_assistant.agent.tools import ToolRegistry

    registry = ToolRegistry()
    registry.register_provider(provider)

    # 1. 空 old_text、未匹配文本、文件不存在、超出写入字节上限均报错且不改文件
    res_empty = await registry.execute(
        "edit_file", json.dumps({"path": "target.txt", "old_text": "", "new_text": "x"})
    )
    assert res_empty.is_error is True

    res_missing = await registry.execute(
        "edit_file", json.dumps({"path": "target.txt", "old_text": "not-here", "new_text": "x"})
    )
    assert res_missing.is_error is True
    assert (memory.workspace_dir / "target.txt").read_text(encoding="utf-8") == "hello world\n"

    res_nofile = await registry.execute(
        "edit_file", json.dumps({"path": "missing.txt", "old_text": "a", "new_text": "b"})
    )
    assert res_nofile.is_error is True and "不存在" in res_nofile.content

    res_huge = await registry.execute(
        "edit_file", json.dumps({"path": "target.txt", "old_text": "hello", "new_text": "X" * 200})
    )
    assert res_huge.is_error is True and "上限" in res_huge.content
    assert (memory.workspace_dir / "target.txt").read_text(encoding="utf-8") == "hello world\n"

    # 2. 严禁编辑符号链接、data/config、data/memory 或 .. 逃逸路径
    for bad_path in (
        "escape_link.txt",
        "data/workspace/escape_link.txt",
        "data/config/models.dsl",
        "data/memory/MEMORY.md",
        "../outside.txt",
        "/etc/passwd",
    ):
        res_bad = await registry.execute(
            "edit_file", json.dumps({"path": bad_path, "old_text": "a", "new_text": "b"})
        )
        assert res_bad.is_error is True, f"应拦截越权编辑路径：{bad_path}"
    assert (tmp_path / "outside.txt").read_text(encoding="utf-8") == "outside secret\n"


# 测试 read_markdown 对 >64KB 大文件执行流式 offset/limit 分页与 N→ 行号输出，且保持旧 start_line/end_line 兼容
async def test_read_markdown_large_file_streaming_offset_limit_and_arrow_numbers(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    policy = FilesPolicy(
        project_root=tmp_path,
        read_roots=(data_root / "memory", data_root / "workspace"),
        write_root=data_root / "workspace",
        max_read_bytes=65536,
        max_lines=400,
    )
    memory = MemoryStore(data_root, policy=policy)

    # 构造 >120KB 的大文本文件（远超 64KB max_read_bytes）
    big_path = memory.workspace_dir / "big_log.txt"
    total_lines = 1500
    line_payload = "x" * 80
    big_path.write_text(
        "\n".join(f"row-{i:04d} {line_payload}" for i in range(1, total_lines + 1)) + "\n",
        encoding="utf-8",
    )
    assert big_path.stat().st_size > 100_000

    provider = MemoryToolsetProvider(memory)
    from personal_assistant.agent.tools import ToolRegistry

    registry = ToolRegistry()
    registry.register_provider(provider)

    # 1. offset/limit 模式按 Akashic 风格输出 '     N→内容'，可精准定位大文件头中尾
    chunk1 = await registry.execute(
        "read_markdown",
        json.dumps({"path": "data/workspace/big_log.txt", "offset": 0, "limit": 5}),
    )
    assert chunk1.is_error is False
    assert "     1→row-0001 " in chunk1.content
    assert "     5→row-0005 " in chunk1.content
    assert "row-0006" not in chunk1.content
    assert "offset=5" in chunk1.content

    chunk_tail = await registry.execute(
        "read_markdown",
        json.dumps({"path": "data/workspace/big_log.txt", "offset": 1495, "limit": 10}),
    )
    assert chunk_tail.is_error is False
    assert "  1496→row-1496 " in chunk_tail.content
    assert "  1500→row-1500 " in chunk_tail.content
    assert f"共 {total_lines} 行" in chunk_tail.content

    # 2. 旧版 start_line/end_line 调用对大文件同样可用，并保持原有 'N: 内容' 格式
    legacy_chunk = await registry.execute(
        "read_markdown",
        json.dumps({"path": "data/workspace/big_log.txt", "start_line": 10, "end_line": 12}),
    )
    assert legacy_chunk.is_error is False
    assert "10: row-0010 " in legacy_chunk.content
    assert "12: row-0012 " in legacy_chunk.content

    # 3. 混用 start_line/end_line 与 offset/limit、负 offset 或超界 offset 返回清晰错误
    for bad_args in (
        {"path": "data/workspace/big_log.txt", "start_line": 1, "offset": 0},
        {"path": "data/workspace/big_log.txt", "offset": -1, "limit": 5},
        {"path": "data/workspace/big_log.txt", "offset": 0, "limit": 0},
        {"path": "data/workspace/big_log.txt", "offset": 0, "limit": 999},
        {"path": "data/workspace/big_log.txt", "offset": 2000, "limit": 5},
    ):
        err_res = await registry.execute("read_markdown", json.dumps(bad_args))
        assert err_res.is_error is True, f"应拦截非法分页参数：{bad_args}"

    # 4. 窄字节上限下 offset/limit 截断应产出 offset 续读指针；二进制非 UTF-8 文件与目录编辑明确报错
    tight_mem = MemoryStore(
        data_root,
        policy=FilesPolicy(
            project_root=tmp_path,
            read_roots=(data_root / "workspace",),
            write_root=data_root / "workspace",
            max_read_bytes=300,
        ),
    )
    tight_chunk = tight_mem.read_markdown("data/workspace/big_log.txt", offset=0, limit=20)
    assert "输出已截断" in tight_chunk and "offset=" in tight_chunk

    (memory.workspace_dir / "empty.txt").write_text("", encoding="utf-8")
    assert "空文件" in memory.read_markdown("data/workspace/empty.txt", offset=0, limit=10)

    (memory.workspace_dir / "bin.dat").write_bytes(b"\xff\xfe\x00\x01")
    with pytest.raises(ValueError, match="UTF-8"):
        memory.read_markdown("data/workspace/bin.dat", offset=0, limit=5)
    with pytest.raises(ValueError, match="UTF-8"):
        memory.edit_workspace_file("bin.dat", "a", "b")

    (memory.workspace_dir / "subdir").mkdir(exist_ok=True)
    with pytest.raises(ValueError, match="目录"):
        memory.edit_workspace_file("subdir", "a", "b")

    # 5. read_text_file_page 对 start_line/end_line/offset/limit 均拒绝 bool 假整型
    for bool_kwargs in (
        {"start_line": True},
        {"end_line": True},
        {"offset": False},
        {"limit": True},
    ):
        with pytest.raises(ValueError):
            memory.read_markdown("data/workspace/big_log.txt", **bool_kwargs)


# 测试 edit_workspace_file 与 write_workspace_file 拦截命名管道 FIFO（不阻塞）与超限大文件预读 OOM 防护
def test_edit_and_write_reject_fifo_and_oversized_preread(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    policy = FilesPolicy(
        project_root=tmp_path,
        read_roots=(data_root / "workspace",),
        write_root=data_root / "workspace",
        max_write_bytes=128,
    )
    memory = MemoryStore(data_root, policy=policy)

    # 1. FIFO 命名管道必须立即报错拒绝，绝不能阻塞在 read_text/copy2 上
    if hasattr(os, "mkfifo"):
        fifo_path = memory.workspace_dir / "hang.fifo"
        os.mkfifo(fifo_path)
        with pytest.raises(ValueError, match="普通文件"):
            memory.edit_workspace_file("hang.fifo", "a", "b")
        with pytest.raises(ValueError, match="普通文件"):
            memory.write_workspace_file("hang.fifo", "hello", mode="overwrite")
        with pytest.raises(ValueError, match="文件不存在"):
            memory.read_markdown("data/workspace/hang.fifo", offset=0, limit=5)

    # 2. 磁盘上已超过 max_write_bytes 的大文件在读取前即拦截（不整文件载入内存且不改动原文件）
    oversized = memory.workspace_dir / "giant.txt"
    payload = "A" * 1024 + "\n"
    oversized.write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError, match="超过 128 字节上限"):
        memory.edit_workspace_file("giant.txt", "AAAA", "B")
    assert oversized.read_text(encoding="utf-8") == payload
