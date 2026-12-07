"""安全沙箱守卫测试：验证 Agent 工具（读写、列举、检索与 Shell）全面封锁 data/config 与 Web 鉴权令牌。"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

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
from plugins.tools.shell_tools import ShellPolicy, _augment_safe_argv, execute_safe_command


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


# 测试 Shell 插件对 data/config/*、web_auth.token、web_tickets.json 的直接访问、Unicode 变体、硬/软链接与递归检索拦截
async def test_shell_sandbox_blocks_data_config_and_web_auth_across_commands_and_links(tmp_path: Path) -> None:
    (tmp_path / "data" / "config" / "nested").mkdir(parents=True)
    (tmp_path / "data" / "state").mkdir(parents=True)
    (tmp_path / "data" / "workspace").mkdir(parents=True)
    (tmp_path / "docs").mkdir(parents=True)
    (tmp_path / "docs" / "ok.md").write_text("PUBLIC_DOC_OK\n", encoding="utf-8")

    cfg_secret = tmp_path / "data" / "config" / "custom_secret.txt"
    cfg_secret.write_text("SHELL_CFG_SECRET=abc\n", encoding="utf-8")
    nested_secret = tmp_path / "data" / "config" / "nested" / "inner.txt"
    nested_secret.write_text("SHELL_NESTED_SECRET=def\n", encoding="utf-8")
    tg_cfg = tmp_path / "data" / "config" / "telegram.json"
    tg_cfg.write_text('{"bot_token":"999:SHELL-TG-SECRET"}\n', encoding="utf-8")
    web_tok = tmp_path / "data" / "state" / "web_auth.token"
    web_tok.write_text("SHELL_WEB_TOKEN_SECRET\n", encoding="utf-8")
    web_tkt = tmp_path / "data" / "state" / "web_tickets.json"
    web_tkt.write_text('{"k":"SHELL_WEB_TICKET_SECRET"}\n', encoding="utf-8")

    policy = ShellPolicy(
        project_root=tmp_path,
        cwd=tmp_path,
        allowed_executables=("cat", "ls", "find", "grep", "rg", "git"),
        offload_dir=tmp_path / "data" / "workspace" / "tool_outputs",
    )
    all_secrets = (
        "SHELL_CFG_SECRET",
        "SHELL_NESTED_SECRET",
        "SHELL-TG-SECRET",
        "SHELL_WEB_TOKEN_SECRET",
        "SHELL_WEB_TICKET_SECRET",
    )

    # grep -r 递归扫描整个仓库与 data/ 时自动排除 data/config/* 与 data/state/*，绝不泄漏敏感文件
    for grep_cmd in ("grep -r SHELL_ .", "grep -r SHELL_ data"):
        res = await execute_safe_command(grep_cmd, policy)
        for secret in all_secrets:
            assert secret not in res.content

    os.link(cfg_secret, tmp_path / "data" / "workspace" / "hl_cfg.txt")
    os.link(nested_secret, tmp_path / "data" / "workspace" / "hl_nested.txt")
    os.link(web_tok, tmp_path / "data" / "workspace" / "hl_tok.txt")
    os.symlink(tmp_path / "data" / "config", tmp_path / "data" / "workspace" / "sym_cfg")
    os.symlink(web_tok, tmp_path / "data" / "workspace" / "sym_tok.txt")

    blocked_cmds = [
        "cat data/config/custom_secret.txt",
        "cat data/config/nested/inner.txt",
        "cat data/config/telegram.json",
        "cat data/CONFIG/custom_secret.txt",
        "cat data/con\ufb01g/custom_secret.txt",
        "cat data/con\u200bfig/telegram.json",
        "ls data/config",
        "find data/config",
        "find data -path '*con\ufb01g*'",
        "find data -name '*telegram*'",
        "find data -name '*web_auth*'",
        "cat data/state/web_auth.token",
        "cat data/state/web_tickets.json",
        "cat data/workspace/hl_cfg.txt",
        "cat data/workspace/hl_nested.txt",
        "cat data/workspace/hl_tok.txt",
        "grep SHELL_ data/workspace/hl_tok.txt",
        "ls data/workspace/sym_cfg",
        "cat data/workspace/sym_cfg/custom_secret.txt",
        "cat data/workspace/sym_tok.txt",
        "rg -g '*telegram*' SHELL .",
        "rg -g '*.token' SHELL .",
        "rg -g '*config*' SHELL .",
    ]
    for cmd in blocked_cmds:
        out = await execute_safe_command(cmd, policy)
        assert out.is_error is True and out.content.startswith("错误："), f"应拦截命令：{cmd!r} -> {out!r}"
        assert "找不到可执行程序" not in out.content
        for secret in all_secrets:
            assert secret not in out.content

    # 验证 rg 与 grep 自动注入了 data/config、telegram.json、web_auth.token、web_tickets.json 排除参数
    aug_rg = _augment_safe_argv(["rg", "-n", "SHELL_", "."], policy)
    assert "--iglob=!data/config" in aug_rg
    assert "--iglob=!**/data/config/**" in aug_rg
    assert "--iglob=!telegram.json" in aug_rg
    assert "--iglob=!web_auth.token" in aug_rg
    assert "--iglob=!web_tickets.json" in aug_rg

    aug_grep = _augment_safe_argv(["grep", "-r", "SHELL_", "."], policy)
    assert "--exclude-dir=config" in aug_grep
    assert "--exclude=telegram.json" in aug_grep
    assert "--exclude=web_auth.token" in aug_grep
    assert "--exclude=web_tickets.json" in aug_grep

    # 正常只读命令仍放行
    ok_res = await execute_safe_command("cat docs/ok.md", policy)
    assert ok_res.is_error is False and "PUBLIC_DOC_OK" in ok_res.content


# 回归测试：Shell rg 自定义 data_root / cwd=data 排除、以及 BSD/GNU grep 对大写 data/CONFIG 的大小写无关排除
async def test_shell_sandbox_rg_custom_data_root_cwd_data_and_grep_uppercase_config(tmp_path: Path) -> None:
    import shutil

    # 1) 大写 data/CONFIG：大小写敏感的 grep --exclude-dir 必须经字符类通配符与兄弟目录扫描彻底屏蔽
    upper_dir = tmp_path / "upper_case_repo"
    (upper_dir / "data" / "CONFIG").mkdir(parents=True)
    (upper_dir / "data" / "CONFIG" / "cred.txt").write_text("UPPER_CFG_SECRET=1\n", encoding="utf-8")
    (upper_dir / "docs").mkdir(parents=True)
    (upper_dir / "docs" / "pub.md").write_text("UPPER_PUBLIC_OK\n", encoding="utf-8")
    upper_policy = ShellPolicy(
        project_root=upper_dir,
        cwd=upper_dir,
        allowed_executables=("grep", "rg", "cat"),
        offload_dir=upper_dir / "data" / "workspace" / "tool_outputs",
    )
    aug_upper_grep = _augment_safe_argv(["grep", "-r", "UPPER_", "."], upper_policy)
    assert "--exclude-dir=[cC][oO][nN][fF][iI][gG]" in aug_upper_grep
    for grep_cmd in ("grep -r UPPER_ .", "grep -r UPPER_ data"):
        res = await execute_safe_command(grep_cmd, upper_policy)
        assert "UPPER_CFG_SECRET" not in res.content

    # 2) 自定义 data_root 位于项目内（offload_dir = <root>/custom_data/workspace/tool_outputs）与 cwd = <root>/data
    custom_repo = tmp_path / "custom_repo"
    (custom_repo / "custom_data" / "config").mkdir(parents=True)
    (custom_repo / "custom_data" / "config" / "cred.txt").write_text("CUSTOM_DATA_CFG_SECRET=1\n", encoding="utf-8")
    (custom_repo / "data" / "config").mkdir(parents=True)
    (custom_repo / "data" / "config" / "inner.txt").write_text("CWD_DATA_CFG_SECRET=1\n", encoding="utf-8")
    (custom_repo / "data" / "workspace").mkdir(parents=True)
    (custom_repo / "data" / "workspace" / "ok.md").write_text("SAFE_WS_MARKER\n", encoding="utf-8")

    custom_policy = ShellPolicy(
        project_root=custom_repo,
        cwd=custom_repo,
        allowed_executables=("rg", "grep", "cat"),
        offload_dir=custom_repo / "custom_data" / "workspace" / "tool_outputs",
    )
    aug_custom_rg = _augment_safe_argv(["rg", "CUSTOM_DATA_CFG_SECRET", "."], custom_policy)
    assert "--iglob=!custom_data/config" in aug_custom_rg
    assert "--iglob=!custom_data/config/**" in aug_custom_rg
    assert "--iglob=!**/custom_data/config/**" in aug_custom_rg
    # 即使目标文件尚不存在，访问自定义数据目录下的 config 路径也必须被拦截
    cat_uncreated = await execute_safe_command("cat custom_data/config/uncreated.txt", custom_policy)
    assert cat_uncreated.is_error is True and cat_uncreated.content.startswith("错误：")

    cwd_data_policy = ShellPolicy(
        project_root=custom_repo,
        cwd=custom_repo / "data",
        allowed_executables=("rg", "grep", "cat"),
        offload_dir=custom_repo / "data" / "workspace" / "tool_outputs",
    )
    aug_cwd_rg = _augment_safe_argv(["rg", "CWD_DATA_CFG_SECRET", "."], cwd_data_policy)
    assert "--iglob=!config" in aug_cwd_rg
    assert "--iglob=!config/**" in aug_cwd_rg
    assert "--iglob=!**/config/**" in aug_cwd_rg

    # 若本机安装了真实 rg 二进制，顺带实跑验证零泄漏
    if shutil.which("rg", path="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"):
        for cmd, pol, secret in (
            ("rg CUSTOM_DATA_CFG_SECRET .", custom_policy, "CUSTOM_DATA_CFG_SECRET"),
            ("rg CUSTOM_DATA_CFG_SECRET custom_data", custom_policy, "CUSTOM_DATA_CFG_SECRET"),
            ("rg CWD_DATA_CFG_SECRET .", cwd_data_policy, "CWD_DATA_CFG_SECRET"),
        ):
            r = await execute_safe_command(cmd, pol)
            assert secret not in r.content
