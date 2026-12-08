"""安全沙箱守卫测试：验证 Agent 文件/记忆/检索/沙箱工具边界全面封锁 data/config、Web 鉴权令牌与敏感环境变量。"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from personal_assistant.assistant.background_turn import BLOCKED_BACKGROUND_TOOLS
from personal_assistant.assistant.builtin_tools import MemoryToolsetProvider
from personal_assistant.assistant.commands import ToolsConfig
from personal_assistant.assistant.memory import MemoryStore
from personal_assistant.shared.files_policy import (
    DEFAULT_REJECT_PATHS,
    DEFAULT_REJECT_SEGMENTS,
    FilesPolicy,
    collect_protected_inodes,
    hits_protected_inode,
    is_sensitive_path,
    is_sensitive_segment,
)
from personal_assistant.shared.primitives import REPO_ROOT
from plugins.fts5_retriever import FTS5Retriever
from plugins.tools.shell_tools import _build_sandbox_env


# 测试 NFKC 连字/长 s、大小写折叠与零宽字符净化在路径段与多段路径层全面拦截 data/config 与 Web 鉴权令牌
def test_sensitive_path_normalization_blocks_data_config_and_web_auth_tokens() -> None:
    for seg in ("telegram.json", "web_auth.token", "web_tickets.json"):
        assert seg in DEFAULT_REJECT_SEGMENTS
    assert ("data", "config") in DEFAULT_REJECT_PATHS

    for variant in (
        "telegram.json",
        "TELEGRAM.JSON",
        "tele\u200bgram.json",
        "web_auth.token",
        "WEB_AUTH.TOKEN",
        "web\u200b_auth.token",
        "web_tickets.json",
        "web_ticketſ.json",
        "WEB_TICKETS.JSON",
    ):
        assert is_sensitive_segment(variant) is True, f"应拦截敏感文件名变体：{variant!r}"

    for bad_parts in (
        ("data", "config"),
        ("data", "config", "custom.txt"),
        ("data", "config", "nested", "secret.key"),
        ("data", "CONFIG", "custom.txt"),
        ("DATA", "con\ufb01g", "custom.txt"),
        ("data", "con\u200bfig", "models.dsl"),
        ("data", "state", "web_auth.token"),
        ("data", "ſtate", "web_tickets.json"),
        ("data", "workspace", "telegram.json"),
        ("data", "workspace", "web_auth.token"),
        ("data", "workspace", "web_tickets.json"),
    ):
        assert is_sensitive_path(bad_parts) is not None, f"应拦截敏感路径：{bad_parts!r}"

    # 工作区普通项目子目录 config 与非敏感文件不应被误杀
    assert is_sensitive_path(("data", "workspace", "my_app", "config", "notes.md")) is None
    assert is_sensitive_path(("config", "tools.json")) is None


# 测试 FilesPolicy 与 MemoryStore 在读/写/列举/线性与 FTS5 检索全链路封锁 data/config/* 与 web_auth.token（含硬链接/软链接与自定义数据目录名）
async def test_files_policy_and_memory_tools_block_data_config_and_web_auth_via_path_symlink_and_hardlink(
    tmp_path: Path,
) -> None:
    data_root = tmp_path / "custom_runtime_store"
    (data_root / "config" / "nested").mkdir(parents=True)
    (data_root / "state").mkdir(parents=True)
    (data_root / "memory").mkdir(parents=True)
    (data_root / "workspace").mkdir(parents=True)

    secrets = {
        data_root / "config" / "models.dsl": "use deepseek sk-data-cfg-dsl-secret\n",
        data_root / "config" / "models.json": '{"api_key": "sk-data-cfg-json-secret"}\n',
        data_root / "config" / "telegram.json": '{"bot_token": "123:XTGSECRET776655"}\n',
        data_root / "config" / "custom_cred.txt": "XCFGTOKEN918273=1\n",
        data_root / "config" / "nested" / "deep.txt": "XDEEPTOKEN445566=1\n",
        data_root / "state" / "web_auth.token": "XWEBAUTH998877\n",
        data_root / "state" / "web_tickets.json": '{"ticket": "XWEBTICKET665544"}\n',
    }
    for path, content in secrets.items():
        path.write_text(content, encoding="utf-8")

    # 工作区内合法普通笔记与名为 config 的普通子目录必须继续可用
    (data_root / "workspace" / "my_app" / "config").mkdir(parents=True)
    (data_root / "workspace" / "my_app" / "config" / "notes.md").write_text("# Safe Note\n", encoding="utf-8")

    policy = FilesPolicy(
        project_root=tmp_path,
        read_roots=(data_root / "memory", data_root / "workspace", tmp_path / "docs"),
        write_root=data_root / "workspace",
    )
    mem = MemoryStore(data_root, policy=policy)
    fts_mem = MemoryStore(data_root, policy=policy, retriever=FTS5Retriever())

    # 1. 直接路径与 Unicode 变体：读/写/列举/检索全部拒绝
    for bad_rel in (
        "data/config",
        "data/config/models.dsl",
        "data/config/models.json",
        "data/config/telegram.json",
        "data/config/custom_cred.txt",
        "data/config/nested/deep.txt",
        "data/CONFIG/custom_cred.txt",
        "data/con\ufb01g/custom_cred.txt",
        "data/con\u200bfig/telegram.json",
        "data/state/web_auth.token",
        "data/state/web_tickets.json",
        "data/STATE/WEB_AUTH.TOKEN",
        "data/workspace/telegram.json",
        "data/workspace/web_auth.token",
        "data/workspace/web_tickets.json",
        "data/workspace/tele\u200bgram.json",
    ):
        with pytest.raises(ValueError):
            mem.resolve_path(bad_rel, write=False)
        with pytest.raises(ValueError):
            mem.resolve_path(bad_rel, write=True)

    with pytest.raises(ValueError):
        mem.list_files("data/config", "*")
    with pytest.raises(ValueError):
        mem.search_markdown("SECRET", root="data/config")

    # 2. 硬链接穿透测试：即使 data_root 不叫 "data"，protected_inodes 仍必须拦截全部受保护文件与嵌套目录
    protected = policy.protected_inodes(data_root)
    hardlinks = {
        "hl_custom.md": data_root / "config" / "custom_cred.txt",
        "hl_deep.md": data_root / "config" / "nested" / "deep.txt",
        "hl_tg.md": data_root / "config" / "telegram.json",
        "hl_token.md": data_root / "state" / "web_auth.token",
        "hl_tickets.md": data_root / "state" / "web_tickets.json",
    }
    for alias, src in hardlinks.items():
        dst = data_root / "workspace" / alias
        os.link(src, dst)
        assert hits_protected_inode(dst, (tmp_path, data_root), protected) is True, f"未保护硬链接目标：{src}"
        with pytest.raises(ValueError):
            mem.resolve_path(f"data/workspace/{alias}", write=False)
        with pytest.raises(ValueError):
            mem.resolve_path(f"data/workspace/{alias}", write=True)

    # 3. 软链接穿透测试：指向 data/config 目录、单文件与 web_auth.token 全部阻断
    os.symlink(data_root / "config", data_root / "workspace" / "sym_config_dir")
    os.symlink(data_root / "config" / "custom_cred.txt", data_root / "workspace" / "sym_custom.md")
    os.symlink(data_root / "state" / "web_auth.token", data_root / "workspace" / "sym_token.md")
    for sym_rel in (
        "data/workspace/sym_config_dir/custom_cred.txt",
        "data/workspace/sym_config_dir/nested/deep.txt",
        "data/workspace/sym_custom.md",
        "data/workspace/sym_token.md",
    ):
        with pytest.raises(ValueError):
            mem.resolve_path(sym_rel, write=False)
        with pytest.raises(ValueError):
            mem.resolve_path(sym_rel, write=True)

    # 4. list_files 与线性/FTS5 检索绝不暴露硬链接或软链接文件，且合法工作区文件正常可见
    listed = mem.list_files("data/workspace", "*")
    assert "data/workspace/my_app/config/notes.md" in listed
    for alias in (*hardlinks, "sym_config_dir", "sym_custom.md", "sym_token.md"):
        assert alias not in listed

    for store in (mem, fts_mem):
        for marker in ("XCFGTOKEN918273", "XDEEPTOKEN445566", "XTGSECRET776655", "XWEBAUTH998877", "XWEBTICKET665544"):
            assert store.search_hits(marker, root="data/workspace") == []
            search_out = store.search_markdown(marker, root="data/workspace")
            assert search_out.startswith("未在")
            for alias in hardlinks:
                assert alias not in search_out
        assert len(store.search_hits("Safe Note", root="data/workspace")) == 1

    # 5. collect_protected_inodes 对以 "data" 命名的根目录自动识别 data/config 子树
    named_data = tmp_path / "data"
    (named_data / "config").mkdir(parents=True)
    secret_named = named_data / "config" / "auto_secret.txt"
    secret_named.write_text("AUTO_DETECT\n", encoding="utf-8")
    auto_inodes = collect_protected_inodes((named_data,))
    st = os.stat(secret_named)
    assert (st.st_dev, st.st_ino) in auto_inodes

    # 6. 通过完整 Agent ToolRegistry 调用 read_markdown / write_file / list_files / search_markdown 全部返回 is_error=True
    tcfg = ToolsConfig.load(REPO_ROOT / "config" / "tools.json", project_root=REPO_ROOT)
    try:
        reg = tcfg.build_registry(providers=[MemoryToolsetProvider(mem)], data_root=data_root)
        res_read = await reg.execute("read_markdown", json.dumps({"path": "data/config/telegram.json"}))
        res_write = await reg.execute("write_file", json.dumps({"path": "data/config/pwn.txt", "content": "x"}))
        res_write_tok = await reg.execute("write_file", json.dumps({"path": "data/workspace/web_auth.token", "content": "x"}))
        res_list = await reg.execute("list_files", json.dumps({"root": "data/config", "pattern": "*"}))
        res_hl = await reg.execute("read_markdown", json.dumps({"path": "data/workspace/hl_token.md"}))
        for res in (res_read, res_write, res_write_tok, res_list, res_hl):
            assert res.is_error is True
            assert "XTGSECRET776655" not in res.content
            assert "XWEBAUTH998877" not in res.content
    finally:
        await tcfg.plugin_manager.terminate_all()


# 测试沙箱 Shell 纵深防线：剥离敏感凭据与含密码代理环境变量，且后台无人值守回合硬封锁全部 Shell 工具
def test_sandbox_shell_env_scrubbing_and_background_turn_blocking() -> None:
    scrubbed = _build_sandbox_env(
        {
            "LLM_API_KEY": "sk-sandbox-secret",
            "OPENAI_API_KEYS": "sk-multi-secret",
            "TELEGRAM_BOT_TOKEN": "123:AAHsecret",
            "MY_HELPER_WEB_TOKEN": "web-tok-secret",
            "TELEGRAM_PROXY": "http://127.0.0.1:7890",
            "HTTPS_PROXY": "http://u:SecretPass@127.0.0.1:7890",
            "ALL_PROXY": "socks5://u:p@127.0.0.1:1080",
            "DB_PASSWORD": "db-secret",
            "PRIVATE_KEY": "pem-secret",
            "GOOGLE_APPLICATION_CREDENTIALS": "/tmp/cred.json",
            "HTTP_PROXY": "http://127.0.0.1:7890",
            "NORMAL_OPT": "keep-me",
        }
    )
    for blocked_key in (
        "LLM_API_KEY",
        "OPENAI_API_KEYS",
        "TELEGRAM_BOT_TOKEN",
        "MY_HELPER_WEB_TOKEN",
        "TELEGRAM_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "DB_PASSWORD",
        "PRIVATE_KEY",
        "GOOGLE_APPLICATION_CREDENTIALS",
    ):
        assert blocked_key not in scrubbed
    assert scrubbed["HTTP_PROXY"] == "http://127.0.0.1:7890"
    assert scrubbed["NORMAL_OPT"] == "keep-me"
    assert {"run_command", "read_task_output", "stop_task"} <= set(BLOCKED_BACKGROUND_TOOLS)
