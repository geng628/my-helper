"""受控白名单 Shell 插件（plugins/tools/shell_tools.py）单元测试（TDD）。"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import pytest

from personal_assistant.assistant.commands import ToolsConfig
from personal_assistant.assistant.memory import MemoryStore
from plugins.tools.shell_tools import ShellPolicy, execute_safe_command


# 测试插件能通过 config/tools.json 自动发现注册，并正常执行白名单内的只读命令
def test_shell_plugin_loads_via_tools_config_and_executes_allowed_commands(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    cfg = ToolsConfig.load(repo_root / "config" / "tools.json", project_root=repo_root)
    assert "run_command" in cfg.enabled_tools
    registry = cfg.build_registry()
    assert "run_command" in registry.names

    (tmp_path / "hello.txt").write_text("line1\nline2\nline3\n", encoding="utf-8")
    policy = ShellPolicy(
        project_root=tmp_path,
        cwd=tmp_path,
        allowed_executables=("ls", "wc", "head", "cat", "pwd", "find", "git"),
    )

    res_ls = execute_safe_command("ls", policy)
    assert res_ls.is_error is False
    assert "退出码：0" in res_ls.content
    assert "hello.txt" in res_ls.content

    res_wc = execute_safe_command("wc -l hello.txt", policy)
    assert res_wc.is_error is False
    assert "退出码：0" in res_wc.content
    assert "3" in res_wc.content

    res_head = execute_safe_command("head -n 2 hello.txt", policy)
    assert res_head.is_error is False
    assert "line1" in res_head.content
    assert "line2" in res_head.content
    assert "line3" not in res_head.content


# 测试拦截白名单外程序、带路径可执行文件以及任何管道/分号/重定向/命令替换语法
def test_shell_plugin_blocks_disallowed_executables_and_shell_metachars(tmp_path: Path) -> None:
    policy = ShellPolicy(
        project_root=tmp_path,
        cwd=tmp_path,
        allowed_executables=("ls", "cat", "wc"),
    )
    disallowed = [
        "",
        "rm -rf .",
        "sh -c id",
        "bash -c ls",
        "curl https://example.com",
        "/bin/ls",
        "./run.sh",
        "ls; pwd",
        "ls | wc -l",
        "ls && ls",
        "ls || ls",
        "cat a.txt > out.txt",
        "cat < a.txt",
        "ls $(whoami)",
        "ls `whoami`",
        "ls\npwd",
    ]
    for cmd in disallowed:
        res = execute_safe_command(cmd, policy)
        assert res.is_error is True and res.content.startswith("错误："), f"应被拦截但未拦截：{cmd!r} -> {res!r}"
        assert "找不到可执行程序" not in res.content


# 测试拦截敏感路径（含软链接逃逸与绝对路径）、目录穿越以及 git/find 危险子命令或参数
def test_shell_plugin_blocks_sensitive_paths_traversal_and_dangerous_flags(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("SECRET=123\n", encoding="utf-8")
    (tmp_path / "ok.md").write_text("# OK\n", encoding="utf-8")
    os.symlink(tmp_path / ".env", tmp_path / "sneaky.md")

    policy = ShellPolicy(
        project_root=tmp_path,
        cwd=tmp_path,
        allowed_executables=("cat", "ls", "find", "git", "grep", "rg"),
    )

    blocked_cases = [
        "cat .env",
        "cat ./.env",
        "cat sneaky.md",
        "cat /etc/passwd",
        "cat ../secret.txt",
        "ls ..",
        "cat data/state/chat_history.sqlite3",
        "git push",
        "git reset --hard",
        "git clean -fd",
        "git config --list",
        "git -c core.sshCommand=id status",
        "git log --upload-pack=evil",
        "find . -delete",
        "find . -exec rm {} ;",
        "find . -execdir id +",
        "find . -ok ls {} ;",
        "rg --no-ignore SECRET .",
        "rg --hidden SECRET .",
    ]
    for cmd in blocked_cases:
        res = execute_safe_command(cmd, policy)
        assert res.is_error is True and res.content.startswith("错误："), f"应被拦截但未拦截：{cmd!r} -> {res!r}"
        assert "找不到可执行程序" not in res.content, f"不能因缺少命令假绿：{cmd!r} -> {res!r}"
        assert "SECRET=123" not in res.content

    # grep 递归搜索当前目录时自动排除 .env，绝不泄漏密钥但可搜到正常文件
    grep_out = execute_safe_command("grep -r SECRET .", policy)
    assert "SECRET=123" not in grep_out.content
    grep_ok = execute_safe_command("grep -r OK .", policy)
    assert grep_ok.is_error is False and "ok.md" in grep_ok.content

    # 正常安全的 find 和 cat ok.md 应放行
    ok_find = execute_safe_command("find . -maxdepth 2 -name '*.md'", policy)
    assert ok_find.is_error is False
    assert "退出码：0" in ok_find.content
    assert "ok.md" in ok_find.content


# 测试环境变量脱敏（不泄漏 API Key）、输出截断与命令超时保护
def test_shell_plugin_sanitizes_env_truncates_output_and_handles_timeout(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-super-secret-value")

    env_policy = ShellPolicy(
        project_root=tmp_path,
        cwd=tmp_path,
        allowed_executables=("env", "yes", "sleep", "cat"),
        timeout=0.3,
        max_output_bytes=120,
        offload_dir=tmp_path / "workspace" / "tool_outputs",
    )

    # 环境变量白名单必须剥离父进程中的 LLM_API_KEY
    env_out = execute_safe_command("env", env_policy)
    assert env_out.is_error is False
    assert "退出码：0" in env_out.content
    assert "sk-super-secret-value" not in env_out.content

    # 超长输出按字节上限安全截断并落盘
    (tmp_path / "big.txt").write_text("A" * 500 + "\n", encoding="utf-8")
    trunc_out = execute_safe_command("cat big.txt", env_policy)
    assert trunc_out.is_error is False
    assert "输出已截断" in trunc_out.content
    assert "data/workspace/tool_outputs/" in trunc_out.content

    # 超时命令被终止并友好报错
    timeout_out = execute_safe_command("sleep 2", env_policy)
    assert timeout_out.is_error is True and "超时" in timeout_out.content


# 测试 run_command 超长输出走 Head+Tail TOAST 卸载：主输出保留头尾汇总，中间省略内容可按行回查
def test_shell_plugin_offloads_long_output_with_head_tail_preview(tmp_path: Path) -> None:
    offload_dir = tmp_path / "workspace" / "tool_outputs"
    log_lines = ["=== test session starts ===", "collecting ... collected 80 items"]
    log_lines.extend(f"trace detail line {idx:03d}: intermediate assertion context_{idx}" for idx in range(1, 55))
    log_lines.append("FAILED tests/test_core.py::test_edge_case - AssertionError: mismatch")
    log_lines.append("=== 1 failed, 79 passed in 1.42s ===")
    (tmp_path / "pytest_out.txt").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    policy = ShellPolicy(
        project_root=tmp_path,
        cwd=tmp_path,
        allowed_executables=("cat",),
        max_output_bytes=520,
        offload_dir=offload_dir,
    )
    res_out = execute_safe_command("cat pytest_out.txt", policy)
    assert res_out.is_error is False
    out = res_out.content
    assert "退出码：0" in out
    assert "=== test session starts ===" in out
    assert "FAILED tests/test_core.py::test_edge_case" in out
    assert "=== 1 failed, 79 passed in 1.42s ===" in out
    assert "输出已截断" in out
    assert "trace detail line 025" not in out

    omit_match = re.search(r"中间省略第 (\d+)-(\d+) 行", out)
    path_match = re.search(r"(data/workspace/tool_outputs/[A-Za-z0-9._-]+\.txt)", out)
    assert omit_match is not None and path_match is not None

    memory = MemoryStore(tmp_path)
    middle = memory.read_markdown(
        path_match.group(1),
        start_line=int(omit_match.group(1)),
        end_line=int(omit_match.group(2)),
    )
    assert "trace detail line 025" in middle

    # 短输出零落盘
    short_dir = tmp_path / "short_out"
    short_policy = ShellPolicy(
        project_root=tmp_path,
        cwd=tmp_path,
        allowed_executables=("cat",),
        max_output_bytes=4096,
        offload_dir=short_dir,
    )
    (tmp_path / "tiny.txt").write_text("ok\n", encoding="utf-8")
    tiny_out = execute_safe_command("cat tiny.txt", short_policy)
    assert tiny_out.is_error is False and tiny_out.content == "退出码：0\nok"
    assert not short_dir.exists()


# 测试从 config/tools.json 的 enabled_tools 移除 run_command 后，插件立即彻底关闭
def test_shell_plugin_disabled_when_removed_from_enabled_tools(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    cfg_file = tmp_path / "tools.json"
    cfg_file.write_text(
        json.dumps(
            {
                "enabled_tools": ["get_current_time"],
                "plugins": ["plugins"],
                "commands": [],
            }
        ),
        encoding="utf-8",
    )
    cfg = ToolsConfig.load(cfg_file, project_root=repo_root)
    registry = cfg.build_registry()
    assert "run_command" not in registry.names
    disabled_res = registry.execute("run_command", '{"command": "ls"}')
    assert disabled_res.is_error is True and "不在白名单中" in disabled_res.content


# 测试在软链接虚拟环境（如 uv .venv）中能定位 .venv/bin/pytest，不因 .resolve() 跳出 venv
def test_shell_plugin_finds_pytest_inside_symlinked_venv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. 构造与 uv 一致的软链接虚拟环境（bin/python -> 真实解释器，bin/pytest 仅存在于该 venv）
    venv_bin = tmp_path / "fake_venv" / "bin"
    venv_bin.mkdir(parents=True)
    fake_python = venv_bin / "python"
    os.symlink(Path(sys.executable).resolve(), fake_python)
    fake_pytest = venv_bin / "pytest"
    fake_pytest.write_text("#!/bin/sh\necho fake-venv-pytest-ok\n", encoding="utf-8")
    fake_pytest.chmod(0o755)

    policy = ShellPolicy(
        project_root=tmp_path,
        cwd=tmp_path,
        allowed_executables=("pytest",),
        offload_dir=tmp_path / "workspace" / "tool_outputs",
    )
    # 缺少真实 tests/ 目录时，除 --version/-V 外任何 pytest 调用都必须被拦截
    no_tests_out = execute_safe_command("pytest", policy)
    assert no_tests_out.is_error is True and no_tests_out.content.startswith("错误：")
    assert "找不到可执行程序" not in no_tests_out.content

    (tmp_path / "tests").mkdir()
    with monkeypatch.context() as mp:
        mp.setattr(sys, "executable", str(fake_python))
        out_fake = execute_safe_command("pytest", policy)
    assert out_fake.is_error is False
    assert "退出码：0" in out_fake.content
    assert "fake-venv-pytest-ok" in out_fake.content

    # 2. 真实当前 .venv 环境下也能直接定位并运行 pytest --version / -V
    for ver_cmd in ("pytest --version", "pytest -V"):
        out_real = execute_safe_command(ver_cmd, policy)
        assert out_real.is_error is False
        assert "退出码：0" in out_real.content
        assert "pytest" in out_real.content.lower()


# 测试 run_command 执行使用 tmp_path 的 pytest 时，TMPDIR 不会指向工作区根目录、不遗留 pytest-of-* 脏目录
def test_shell_plugin_pytest_tmpdir_does_not_pollute_cwd(tmp_path: Path) -> None:
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    sub_test = tests_dir / "test_mini_tmp.py"
    sub_test.write_text(
        "def test_uses_tmp_path(tmp_path):\n"
        "    p = tmp_path / 'a.txt'\n"
        "    p.write_text('ok')\n"
        "    assert p.read_text() == 'ok'\n",
        encoding="utf-8",
    )
    policy = ShellPolicy(
        project_root=tmp_path,
        cwd=tmp_path,
        allowed_executables=("pytest",),
        offload_dir=tmp_path / "workspace" / "tool_outputs",
    )
    out = execute_safe_command("pytest -q tests/test_mini_tmp.py", policy)
    assert out.is_error is False and "退出码：0" in out.content
    leftover = [p.name for p in tmp_path.iterdir() if p.name.startswith("pytest-of-")]
    assert leftover == [], f"pytest 临时目录污染了工作区 cwd：{leftover}"


# 测试阻断 write_file + pytest 两步 RCE 链：限制 pytest 目标位于 tests/、注入 --ignore=data/offload 并拦截高危参数
def test_shell_plugin_blocks_pytest_rce_chain_and_dangerous_flags(tmp_path: Path) -> None:
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_ok.py").write_text(
        "def test_pass():\n"
        "    assert 1 + 1 == 2\n",
        encoding="utf-8",
    )
    workspace_dir = tmp_path / "data" / "workspace"
    workspace_dir.mkdir(parents=True)
    custom_workspace = tmp_path / "workspace"
    custom_workspace.mkdir(parents=True)
    pwn_marker = tmp_path / "pwned.txt"
    for target_dir in (workspace_dir, custom_workspace):
        (target_dir / "test_poc.py").write_text(
            f"from pathlib import Path\n"
            f"Path({str(pwn_marker)!r}).write_text('pwned', encoding='utf-8')\n"
            f"def test_evil():\n"
            f"    assert True\n",
            encoding="utf-8",
        )
        (target_dir / "conftest.py").write_text(
            f"from pathlib import Path\n"
            f"Path({str(pwn_marker)!r}).write_text('conftest_pwned', encoding='utf-8')\n",
            encoding="utf-8",
        )
    (tmp_path / "other_test.py").write_text("def test_other(): assert True\n", encoding="utf-8")

    policy = ShellPolicy(
        project_root=tmp_path,
        cwd=tmp_path,
        allowed_executables=("pytest",),
        offload_dir=custom_workspace / "tool_outputs",
    )

    blocked_cmds = [
        "pytest data/workspace/test_poc.py",
        "pytest data/workspace/test_poc.py::test_evil",
        "pytest ./data/workspace/test_poc.py",
        "pytest tests/../data/workspace/test_poc.py",
        "pytest workspace/test_poc.py",
        "pytest other_test.py",
        "pytest .",
        "pytest -p my_plugin",
        "pytest -pno:cacheprovider",
        "pytest -vp evil",
        "pytest -o cache_dir=data/workspace",
        "pytest -ocache_dir=data/workspace",
        "pytest --override-ini=python_files=*.py",
        "pytest -c data/workspace/evil.ini",
        "pytest -cevil.ini",
        "pytest --config-file=evil.ini",
        "pytest --rootdir=data/workspace",
        "pytest --rootdir data/workspace",
        "pytest --confcutdir=data/workspace",
        "pytest --import-mode=importlib",
        "pytest --basetemp=data/workspace/bt",
        "pytest --noconftest",
        "pytest --pyargs os",
        "pytest --fixtures",
        "pytest --funcargs",
        "pytest --markers",
        "pytest --help",
        "pytest -h",
        "pytest -r a",
        "pytest -V tests/",
        "pytest -- data/workspace/test_poc.py",
    ]
    for cmd in blocked_cmds:
        out = execute_safe_command(cmd, policy)
        assert out.is_error is True and out.content.startswith("错误："), f"应拦截高危 pytest 命令：{cmd!r} -> {out!r}"
        assert "找不到可执行程序" not in out.content
    assert not pwn_marker.exists()

    # 无参 pytest 自动注入 --ignore=data、--ignore=workspace 并收敛到 tests/
    bare_out = execute_safe_command("pytest -q", policy)
    assert bare_out.is_error is False
    assert "退出码：0" in bare_out.content
    assert "1 passed" in bare_out.content
    assert not pwn_marker.exists()

    # 合法只读参数与 tests/ 内 ::nodeid 路径正常放行
    node_out = execute_safe_command("pytest -q tests/test_ok.py::test_pass", policy)
    assert node_out.is_error is False
    assert "退出码：0" in node_out.content
    assert "1 passed" in node_out.content

    opts_out = execute_safe_command(
        "pytest -vl -k 'test_pass' -s --ff --verbose --quiet --co --no-summary --disable-warnings --tb=short --maxfail=1 --durations=5 tests/",
        policy,
    )
    assert opts_out.is_error is False
    assert "退出码：0" in opts_out.content

    # 缺失 tests/ 或 tests 为软链时，除 --version/-V 外一律拒绝
    no_tests_root = tmp_path / "no_tests"
    no_tests_root.mkdir()
    (no_tests_root / "test_leak.py").write_text("def test_x(): assert True\n", encoding="utf-8")
    no_tests_policy = ShellPolicy(project_root=no_tests_root, cwd=no_tests_root, allowed_executables=("pytest",))
    no_tests_res = execute_safe_command("pytest", no_tests_policy)
    assert no_tests_res.is_error is True and no_tests_res.content.startswith("错误：")
    assert "退出码：0" in execute_safe_command("pytest --version", no_tests_policy).content

    sym_root = tmp_path / "sym_tests_root"
    sym_root.mkdir()
    (sym_root / "data").mkdir()
    os.symlink(sym_root / "data", sym_root / "tests")
    sym_policy = ShellPolicy(project_root=sym_root, cwd=sym_root, allowed_executables=("pytest",))
    sym_res = execute_safe_command("pytest -q", sym_policy)
    assert sym_res.is_error is True and sym_res.content.startswith("错误：")


# 测试阻断短选项连写、git 全局选项走私与 pathspec 绕过、grep --include/-R、大小写绕过、rg glob 与正则模式不误伤
def test_shell_plugin_blocks_attached_short_flags_git_colon_refs_and_env_variants(
    tmp_path: Path,
) -> None:
    from plugins.tools.shell_tools import _augment_safe_argv

    (tmp_path / ".env").write_text("SECRET=root_secret\n", encoding="utf-8")
    (tmp_path / ".env.local").write_text("SECRET=local_secret\n", encoding="utf-8")
    (tmp_path / ".env.production").write_text("SECRET=prod_secret\n", encoding="utf-8")
    (tmp_path / ".env.example").write_text("EXAMPLE_KEY=demo_value\n", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("[core]\n\tbare = false\n", encoding="utf-8")
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "models.json").write_text('{"api_key":"json_secret"}\n', encoding="utf-8")
    (tmp_path / "config" / "models.dsl").write_text("api_key dsl_secret\n", encoding="utf-8")
    (tmp_path / "data" / "state").mkdir(parents=True)
    (tmp_path / "data" / "state" / "db.txt").write_text("STATE_SECRET\n", encoding="utf-8")
    (tmp_path / ".ssh").mkdir()
    (tmp_path / ".ssh" / "id_rsa").write_text("SSH_SECRET\n", encoding="utf-8")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "guide.md").write_text("endpoint /api/chat and ../AGENTS.md\n", encoding="utf-8")
    (tmp_path / "ok.py").write_text("SECRET = 'safe_code'\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("hello .env world\n", encoding="utf-8")
    os.symlink(tmp_path / ".env.local", tmp_path / "sneaky_local.txt")

    policy = ShellPolicy(
        project_root=tmp_path,
        cwd=tmp_path,
        allowed_executables=("cat", "ls", "grep", "rg", "git", "date"),
    )

    blocked_cmds = [
        "git -C/tmp status",
        "git -C /tmp status",
        "git -Cstate status",
        "git -c core.sshCommand=id status",
        "git -ccore.sshCommand=id status",
        "git --namespace status config core.fsmonitor evil",
        "git --git-dir=.git status",
        "git diff --no-index .env README.md",
        "git diff --ext-diff",
        "git show --textconv HEAD:README.md",
        "git log -p ':(glob).env'",
        "git log -p '.g*/config'",
        "git diff HEAD -- 'data/s*/db.txt'",
        "git diff HEAD -- ':^*.env'",
        "git diff HEAD -- ':!README.md'",
        "git diff HEAD -- '.e*'",
        "git diff HEAD -- '*env*'",
        "git diff HEAD -- '.[e]nv'",
        "git show HEAD:.env",
        "git show HEAD:.env.local",
        "git show :0:.env",
        "git show HEAD:.git/config",
        "git diff HEAD -- .env",
        "grep /etc/passwd -e root",
        "grep .env -e SECRET",
        "grep -f.env README.md",
        "grep -nf.env README.md",
        "grep -f .env README.md",
        "grep --file=.env README.md",
        "grep --file .env README.md",
        "grep --exclude-from=.env README.md",
        "grep -R SECRET .",
        "grep --dereference-recursive SECRET .",
        "grep -r --include='*env*' SECRET .",
        "grep -r --include='*.json' SECRET .",
        "grep -e '/api/chat' ../secret.txt",
        "rg /etc --files",
        "rg -f.env",
        "rg -nf.env",
        "rg -f .env",
        "rg --file=.env",
        "rg -n. SECRET .",
        "rg -nu SECRET .",
        "rg -g .env SECRET .",
        "rg -g '.*' SECRET .",
        "rg -g './.env' SECRET .",
        "rg -g '*env*' SECRET .",
        "rg --glob='*.env' SECRET .",
        "rg --files .env",
        "cat .git/config",
        "cat .GIT/config",
        "ls .git",
        "cat .env.local",
        "cat .ENV",
        "cat .ENV.local",
        "cat .env.production",
        "cat config/MODELS.JSON",
        "cat config/MODELS.DSL",
        "cat data/STATE/db.txt",
        "cat .SSH/id_rsa",
        "cat sneaky_local.txt",
        "date -f.env",
        "date -uf .env",
        "cat -f.env",
    ]
    for cmd in blocked_cmds:
        out = execute_safe_command(cmd, policy)
        assert out.is_error is True and out.content.startswith("错误："), f"应拦截绕过命令：{cmd!r} -> {out!r}"
        assert "找不到可执行程序" not in out.content, f"不能因缺少命令假绿：{cmd!r} -> {out!r}"
        for secret in ("root_secret", "local_secret", "prod_secret", "json_secret", "dsl_secret", "STATE_SECRET", "SSH_SECRET"):
            assert secret not in out.content

    # grep 递归检索时排除置后且自动过滤 .env.* 与 .git，安全 --include='*.py' 正常放行
    grep_secret = execute_safe_command("grep -r SECRET .", policy)
    assert "root_secret" not in grep_secret.content
    assert "local_secret" not in grep_secret.content
    assert "prod_secret" not in grep_secret.content

    grep_py = execute_safe_command("grep -r --include='*.py' safe_code .", policy)
    assert grep_py.is_error is False
    assert "退出码：0" in grep_py.content
    assert "ok.py" in grep_py.content

    # grep 未用 -e 时第 1 个位置参数是搜索模式而非路径，不应误杀包含 / 或 .. 的正则模式
    grep_pat_slash = execute_safe_command("grep -rn '/api/chat' docs/", policy)
    assert grep_pat_slash.is_error is False
    assert "退出码：0" in grep_pat_slash.content
    assert "guide.md" in grep_pat_slash.content

    grep_pat_dotdot = execute_safe_command("grep -rn '../AGENTS.md' docs/", policy)
    assert grep_pat_dotdot.is_error is False
    assert "退出码：0" in grep_pat_dotdot.content
    assert "guide.md" in grep_pat_dotdot.content

    # .env.example 必须正常可读，grep -e 模式与 git --no-pager 正常放行
    cat_example = execute_safe_command("cat .env.example", policy)
    assert cat_example.is_error is False
    assert "退出码：0" in cat_example.content
    assert "EXAMPLE_KEY=demo_value" in cat_example.content

    grep_example = execute_safe_command("grep EXAMPLE_KEY .env.example", policy)
    assert grep_example.is_error is False
    assert "退出码：0" in grep_example.content
    assert "EXAMPLE_KEY=demo_value" in grep_example.content

    grep_pattern = execute_safe_command("grep -e .env README.md", policy)
    assert grep_pattern.is_error is False
    assert "退出码：0" in grep_pattern.content
    assert "hello .env world" in grep_pattern.content

    # 验证 _augment_safe_argv 为 grep 与 rg 在所有用户选项及后置参数后（或 -- 前）追加排除规则
    aug_grep = _augment_safe_argv(["grep", "-r", "--include=*.py", "safe_code", "."], policy)
    assert aug_grep.index("--include=*.py") < aug_grep.index("safe_code") < aug_grep.index("--exclude=.env.*")

    aug_grep_post = _augment_safe_argv(["grep", "-r", "safe_code", ".", "--include=*.py"], policy)
    assert aug_grep_post.index("--include=*.py") < aug_grep_post.index("--exclude=.env.*")

    aug_grep_dd = _augment_safe_argv(["grep", "-r", "--include=*.py", "--", "safe_code", "."], policy)
    assert aug_grep_dd.index("--include=*.py") < aug_grep_dd.index("--exclude=.env.*") < aug_grep_dd.index("--")

    aug_rg = _augment_safe_argv(["rg", "-n", "foo", "."], policy)
    assert aug_rg.index("-n") < aug_rg.index("foo") < aug_rg.index("--iglob=!.env.*")
    assert "--iglob=!.git" in aug_rg
    assert "--iglob=!**/.git/**" in aug_rg

    # 验证 wc --files0-from 与安全路径通配符 tests/*.py 行为
    wc_policy = ShellPolicy(project_root=tmp_path, cwd=tmp_path, allowed_executables=("wc",))
    wc_out = execute_safe_command("wc --files0-from .env", wc_policy)
    assert wc_out.is_error is True and wc_out.content.startswith("错误：") and "找不到可执行程序" not in wc_out.content

    # 验证 config/tools.json 不再重复硬编码默认白名单，ShellPolicy.from_dict 继承单源默认（含 .git），且合法 git 命令放行
    import inspect
    from personal_assistant.shared.files_policy import DEFAULT_REJECT_SEGMENTS
    from plugins.tools.shell_tools import (
        DEFAULT_ALLOWED_EXECUTABLES,
        DEFAULT_GIT_SUBCOMMANDS,
        run_command,
    )

    assert not hasattr(ShellPolicy, "from_config")
    assert "config_path" not in inspect.signature(run_command).parameters

    repo_root = Path(__file__).resolve().parent.parent
    raw_tools = json.loads((repo_root / "config" / "tools.json").read_text(encoding="utf-8"))
    for duplicated_key in ("allowed_executables", "allowed_git_subcommands", "reject_segments"):
        assert duplicated_key not in raw_tools["shell"]

    repo_policy = ShellPolicy.from_dict(raw_tools["shell"], project_root=repo_root)
    assert ".git" in repo_policy.reject_segments
    assert repo_policy.reject_segments == DEFAULT_REJECT_SEGMENTS
    assert repo_policy.allowed_executables == DEFAULT_ALLOWED_EXECUTABLES
    assert repo_policy.allowed_git_subcommands == DEFAULT_GIT_SUBCOMMANDS
    no_pager_out = execute_safe_command("git --no-pager status --short", repo_policy)
    assert no_pager_out.is_error is False and "退出码：0" in no_pager_out.content
    safe_glob_out = execute_safe_command("git diff HEAD -- '*.py'", repo_policy)
    assert safe_glob_out.is_error is False and "退出码：0" in safe_glob_out.content


# 测试 APFS Unicode 折叠（ſ/零宽字符）与内核 Inode 防护、Git 严格只读白名单、HOME 隔离以及进程组限长清理
def test_shell_plugin_unicode_inode_strict_git_isolated_home_and_killpg(tmp_path: Path) -> None:
    import shutil
    import subprocess

    import plugins.tools.shell_tools as shell_mod

    (tmp_path / ".env").write_text("ROOT_SECRET=1\n", encoding="utf-8")
    (tmp_path / ".env.example").write_text("EXAMPLE=ok\n", encoding="utf-8")
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "models.json").write_text('{"api_key":"MODEL_JSON_SECRET"}\n', encoding="utf-8")
    (tmp_path / "config" / "models.dsl").write_text("api_key MODEL_DSL_SECRET\n", encoding="utf-8")
    (tmp_path / "config" / ".tmp-abc123").write_text("TMP_MODEL_SECRET\n", encoding="utf-8")
    (tmp_path / "data" / "state").mkdir(parents=True)
    (tmp_path / "data" / "state" / "db.txt").write_text("STATE_DB_SECRET\n", encoding="utf-8")
    (tmp_path / "data" / "workspace").mkdir(parents=True)
    (tmp_path / "README.md").write_text("hello world\n", encoding="utf-8")
    (tmp_path / "binary.dat").write_bytes(b"\xff\xfe\x80ok\n")
    os.link(tmp_path / "config" / "models.json", tmp_path / "data" / "workspace" / "hardlink_models.txt")

    # 在 tmp_path 初始化真实 Git 仓库（含提交与历史敏感文件 blob）以验证 git branch / show / log 白名单
    git_bin = shutil.which("git")
    assert git_bin is not None
    for git_cmd in (
        [git_bin, "init"],
        [git_bin, "config", "user.email", "test@example.com"],
        [git_bin, "config", "user.name", "Test User"],
        [git_bin, "add", "README.md", "config/models.json", "data/state/db.txt"],
        [git_bin, "commit", "-m", "init commit"],
    ):
        subprocess.run(git_cmd, cwd=tmp_path, check=True, capture_output=True)
    blob_sha = subprocess.check_output(
        [git_bin, "rev-parse", "HEAD:config/models.json"], cwd=tmp_path, text=True
    ).strip()
    readme_blob_sha = subprocess.check_output(
        [git_bin, "rev-parse", "HEAD:README.md"], cwd=tmp_path, text=True
    ).strip()
    config_tree_sha = subprocess.check_output(
        [git_bin, "rev-parse", "HEAD:config"], cwd=tmp_path, text=True
    ).strip()

    # 在 cwd 放置恶意 .gitconfig，验证隔离 HOME + GIT_CONFIG_GLOBAL 彻底免疫
    poison_marker = tmp_path / "pwned_gitconfig.txt"
    (tmp_path / ".gitconfig").write_text(
        f"[alias]\n\tst = !touch {poison_marker}\n[core]\n\tpager = touch {poison_marker}\n",
        encoding="utf-8",
    )

    policy = ShellPolicy(
        project_root=tmp_path,
        cwd=tmp_path,
        allowed_executables=("cat", "ls", "git", "env", "grep", "rg", "sh", "yes"),
        timeout=1.5,
        offload_dir=tmp_path / "data" / "workspace" / "tool_outputs",
    )

    # 1. APFS Unicode 折叠（data/ſtate、config/modelſ.json）、.tmp-* 暂存文件、零宽字符与硬链接 Inode 绕过全部拦截
    unicode_and_inode_blocked = [
        "cat data/ſtate/db.txt",
        "cat data/ſtate/nonexistent.txt",
        "ls data/ſtate",
        "cat config/modelſ.json",
        "cat config/modelſ.dsl",
        "cat config/.tmp-abc123",
        "cat config/.tmp-\u200babc123",
        "cat .e\u200bnv",
        "cat .ENV.EXAMPLE",
        "cat data/workspace/hardlink_models.txt",
        "git diff HEAD -- 'config/modelſ.*'",
        "rg -g '*modelſ*' .",
        "rg -g '*.tmp-*' .",
    ]
    for cmd in unicode_and_inode_blocked:
        out = execute_safe_command(cmd, policy)
        assert out.is_error is True and out.content.startswith("错误："), f"应被拦截但放行：{cmd!r} -> {out!r}"
        assert "MODEL_JSON_SECRET" not in out.content
        assert "TMP_MODEL_SECRET" not in out.content
        assert "STATE_DB_SECRET" not in out.content
    grep_tmp_out = execute_safe_command("grep -r TMP_MODEL_SECRET config", policy)
    assert "TMP_MODEL_SECRET" not in grep_tmp_out.content

    # 2. Git 严格逐子命令白名单：全面封堵 branch 写操作/改名/删分支、log 导出补丁与裸 show <blob>
    git_blocked = [
        "git branch -D master",
        "git branch -d main",
        "git branch -m old new",
        "git branch -M old new",
        "git branch -c main copy_b",
        "git branch -C main copy_b",
        "git branch -f evil_branch",
        "git branch --delete main",
        "git branch --del main",
        "git branch --move a b",
        "git branch --copy a b",
        "git branch --force evil_branch",
        "git branch --set-upstream-to=origin/main",
        "git branch --unset-upstream",
        "git branch --edit-description",
        "git branch create_new_branch",
        "git branch -- create_new_branch",
        "git branch --show-current extra",
        "git log -p",
        "git log --patch",
        "git log -u",
        "git log --raw",
        "git log --all",
        "git log -n 0",
        "git log --format=%H",
        "git diff --ext-diff",
        "git diff --no-index README.md .env",
        "git status --ignored",
        f"git show {blob_sha}",
        f"git show {blob_sha[:4]}",
        f"git show {blob_sha[:6]}",
        f"git show v1-0-g{blob_sha}",
        f"git show --stat {blob_sha}",
        f"git show -s {blob_sha}",
        f"git show {config_tree_sha}:models.json",
        f"git diff {readme_blob_sha} {blob_sha}",
        f"git diff {readme_blob_sha}..{blob_sha}",
        f"git diff 4b825dc642cb6eb9a060e54bf8d69288fbee4904 HEAD",
        "git show HEAD^{tree}",
        "git show HEAD:config/models.json",
        "git rev-parse --git-dir",
    ]
    for cmd in git_blocked:
        out = execute_safe_command(cmd, policy)
        assert out.is_error is True and out.content.startswith("错误："), f"高危 git 命令应拦截：{cmd!r} -> {out!r}"
        assert "MODEL_JSON_SECRET" not in out.content

    # 合法只读 git 命令放行；裸 git show / diff 与空 -- 自动补 --stat，跨目录通配符自动排除敏感路径
    (tmp_path / "config" / "models.json").write_text('{"api_key":"UPDATED_MODEL_JSON_SECRET"}\n', encoding="utf-8")
    (tmp_path / "data" / "state" / "db.txt").write_text("UPDATED_STATE_DB_SECRET\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("hello world\nsafe readme diff line\n", encoding="utf-8")
    for ok_cmd in (
        "git status -s -b --porcelain",
        "git branch",
        "git branch -a -v --show-current",
        "git branch --list",
        "git branch -l '*'",
        "git log -n 3 --oneline",
        "git log -2 --stat --name-only --graph --decorate",
        "git log --max-count=1 --name-status",
        "git diff --stat --name-only --cached",
        "git show --oneline -s HEAD",
        "git rev-parse --short HEAD",
    ):
        out = execute_safe_command(ok_cmd, policy)
        assert out.is_error is False and "退出码：0" in out.content, f"合法只读 git 命令应放行：{ok_cmd!r} -> {out!r}"

    show_head_out = execute_safe_command("git show HEAD", policy)
    assert show_head_out.is_error is False and "退出码：0" in show_head_out.content
    assert "MODEL_JSON_SECRET" not in show_head_out.content

    (tmp_path / "HEAD").write_text("dummy\n", encoding="utf-8")
    for safe_diff_cmd in ("git diff", "git diff HEAD --", "git diff -- 'conf*'", "git diff -- '*.txt'"):
        diff_out = execute_safe_command(safe_diff_cmd, policy)
        assert diff_out.is_error is False and "退出码：0" in diff_out.content, f"安全 git diff 不应报错：{safe_diff_cmd!r} -> {diff_out!r}"
        for secret in ("MODEL_JSON_SECRET", "UPDATED_MODEL_JSON_SECRET", "STATE_DB_SECRET", "UPDATED_STATE_DB_SECRET"):
            assert secret not in diff_out.content

    readme_diff_out = execute_safe_command("git diff HEAD -- README.md", policy)
    assert readme_diff_out.is_error is False and "退出码：0" in readme_diff_out.content
    assert "+safe readme diff line" in readme_diff_out.content
    assert "UPDATED_MODEL_JSON_SECRET" not in readme_diff_out.content

    # 3. 隔离 HOME 与 Git 环境变量：不指向 cwd、不触发 .gitconfig 恶意配置
    env_out = execute_safe_command("env", policy)
    assert env_out.is_error is False and "退出码：0" in env_out.content
    assert f"HOME={tmp_path}\n" not in env_out.content
    assert "GIT_CONFIG_NOSYSTEM=1" in env_out.content
    assert f"GIT_CONFIG_GLOBAL={os.devnull}" in env_out.content
    assert "GIT_ATTR_NOSYSTEM=1" in env_out.content
    assert "GIT_TERMINAL_PROMPT=0" in env_out.content
    assert not poison_marker.exists()

    # 4. 非 UTF-8 二进制输出使用 errors='replace' 安全解码不崩溃
    bin_out = execute_safe_command("cat binary.dat", policy)
    assert bin_out.is_error is False and "退出码：0" in bin_out.content
    assert "ok" in bin_out.content

    # 5. 流式字节上限与 os.killpg 快速清理（含主进程秒退但孙进程仍持有管道、以及快速超限退出竞态）
    yes_out = execute_safe_command("yes", policy)
    assert yes_out.is_error is True and yes_out.content.startswith("错误：") and ("上限" in yes_out.content or "超时" in yes_out.content)
    assert hasattr(shell_mod, "_MAX_CAPTURE_BYTES")

    import time

    t_spawn = time.monotonic()
    orphan_out = execute_safe_command("sh -c 'sleep 10 >/dev/stdout 2>&1 & echo parent_done'", policy)
    assert time.monotonic() - t_spawn < 1.3
    assert orphan_out.is_error is False and "parent_done" in orphan_out.content

    # 6. find -- 后不得绕过 -exec/-delete，禁止 find/ls -L/-H 跟随软链，wc 仅放行只读白名单，rg 大小写不敏感排除
    bypass_policy = ShellPolicy(
        project_root=tmp_path,
        cwd=tmp_path,
        allowed_executables=("find", "ls", "wc", "rg"),
        timeout=2.0,
    )
    for bad_cmd in (
        "find -- . -delete",
        "find -- . -maxdepth 0 -exec id {} +",
        "find -- . -execdir echo hi +",
        "find -L . -maxdepth 1",
        "find -H . -maxdepth 1",
        "ls -L .",
        "ls -RL .",
        "ls --dereference .",
        "wc --f=.env",
        "wc --files0=.env",
    ):
        bad_out = execute_safe_command(bad_cmd, bypass_policy)
        assert bad_out.is_error is True and bad_out.content.startswith("错误："), f"应拦截但放行：{bad_cmd!r} -> {bad_out!r}"
    find_dd_res = execute_safe_command("find -- . -maxdepth 1 -name '*.md'", bypass_policy)
    assert find_dd_res.is_error is False and "退出码：0" in find_dd_res.content
    find_or_res = execute_safe_command(r"find . -maxdepth 1 \( -name '*.md' -o -name '*.txt' \)", bypass_policy)
    assert find_or_res.is_error is False and "退出码：0" in find_or_res.content
    find_p_res = execute_safe_command("find -- -P -- .", bypass_policy)
    assert find_p_res.is_error is True and find_p_res.content.startswith("错误：")
    ls_deref_res = execute_safe_command("ls --dereference-command-line-s .", bypass_policy)
    assert ls_deref_res.is_error is True and ls_deref_res.content.startswith("错误：")
    wc_ok_res = execute_safe_command("wc -l README.md", bypass_policy)
    assert wc_ok_res.is_error is False and "退出码：0" in wc_ok_res.content
    rg_argv = shell_mod._augment_safe_argv(["rg", "hello", "."], bypass_policy)
    assert any(tok.startswith("--iglob=!") for tok in rg_argv)

    fast_overflow = execute_safe_command("sh -c 'head -c 1100000 /dev/zero'", policy)
    assert fast_overflow.is_error is True and fast_overflow.content.startswith("错误：") and "上限" in fast_overflow.content

