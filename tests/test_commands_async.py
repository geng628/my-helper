"""commands.py 全异步子进程执行器（asyncio.create_subprocess_exec）与 API Key 校验/同源密钥解析单元测试。"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

from personal_assistant.assistant.commands import (
    CommandSpec,
    ParamSpec,
    ToolsConfig,
    validate_model_api_key,
)
from personal_assistant.shared.primitives import REPO_ROOT


# 验证 CommandSpec.run 通过原生 asyncio.create_subprocess_exec 异步执行、正确捕获输出/退出码并在超时与取消时杀净进程组
async def test_command_spec_async_exec_timeout_and_cancellation_cleanup(tmp_path: Path) -> None:
    # 1. 正常输出与参数校验
    echo_spec = CommandSpec(
        name="greet",
        description="回显参数",
        argv=(sys.executable, "-c", "import sys; print('hello:' + sys.argv[1])", "{target}"),
        params={"target": ParamSpec(description="目标", pattern=r"^[A-Za-z0-9_-]+$")},
        cwd=tmp_path,
        timeout=5.0,
    )
    ok_res = await echo_spec.run(target="AsyncWorld")
    assert ok_res.is_error is False
    assert "hello:AsyncWorld" in ok_res.content
    assert ok_res.details == {"returncode": 0}

    bad_arg = await echo_spec.run(target="bad; rm -rf /")
    assert bad_arg.is_error is True

    # 2. 非零退出码标为 is_error=True 且记录 stderr 与 returncode
    fail_spec = CommandSpec(
        name="fail_cmd",
        description="返回失败退出码",
        argv=(sys.executable, "-c", "import sys; sys.stderr.write('boom\\n'); sys.exit(7)"),
        params={},
        cwd=tmp_path,
        timeout=5.0,
    )
    fail_res = await fail_spec.run()
    assert fail_res.is_error is True
    assert "boom" in fail_res.content
    assert fail_res.details == {"returncode": 7}

    # 3. 缺失可执行程序返回错误结果
    missing_spec = CommandSpec(
        name="missing_bin",
        description="不存在命令",
        argv=("__definitely_missing_binary_xyz__",),
        params={},
        cwd=tmp_path,
    )
    missing_res = await missing_spec.run()
    assert missing_res.is_error is True and "找不到可执行程序" in missing_res.content

    # 4. 超时必须立刻返回错误并终止整个子进程组
    pid_file = tmp_path / "timeout_child.pid"
    slow_spec = CommandSpec(
        name="slow_cmd",
        description="超时测试",
        argv=(
            sys.executable,
            "-c",
            f"import os, time; open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(30)",
        ),
        params={},
        cwd=tmp_path,
        timeout=0.15,
    )
    timeout_res = await slow_spec.run()
    assert timeout_res.is_error is True and "超时" in timeout_res.content
    if pid_file.exists():
        child_pid = int(pid_file.read_text(encoding="utf-8").strip())
        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)

    # 5. CancelledError 必须同步终止子进程组并向上透传，零孤儿子进程
    cancel_pid_file = tmp_path / "cancel_child.pid"
    cancel_spec = CommandSpec(
        name="cancel_cmd",
        description="取消测试",
        argv=(
            sys.executable,
            "-c",
            (
                f"import os, time; open({str(cancel_pid_file)!r}, 'w').write(str(os.getpid())); "
                "time.sleep(30)"
            ),
        ),
        params={},
        cwd=tmp_path,
        timeout=10.0,
    )
    task = asyncio.create_task(cancel_spec.run())
    deadline = asyncio.get_running_loop().time() + 3.0
    while not cancel_pid_file.exists():
        assert asyncio.get_running_loop().time() < deadline
        await asyncio.sleep(0.01)
    cancel_pid = int(cancel_pid_file.read_text(encoding="utf-8").strip())
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    with pytest.raises(ProcessLookupError):
        os.kill(cancel_pid, 0)


# 有界轮询确认目标 PID 已彻底消失（兼顾 Linux 上 SIGKILL 后内核关闭管道早于 PID 1 回收孤儿僵尸进程的毫秒窗口）
async def _assert_pid_dead(pid: int, *, timeout: float = 2.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        if asyncio.get_running_loop().time() >= deadline:
            pytest.fail(f"进程 {pid} 在 {timeout:.1f}s 内仍存活，未被进程组 SIGKILL 回收")
        await asyncio.sleep(0.02)


# 回归测试：组长进程先退出（returncode=0）而孙进程仍持 stdout/stderr 管道时，超时与 CancelledError 仍须杀灭进程组
async def test_command_spec_kills_orphan_grandchild_when_leader_exits_before_timeout_and_cancel(
    tmp_path: Path,
) -> None:
    # 1. 超时场景：leader 立即退出，grandchild 继承 stdout/stderr 并 sleep 30
    timeout_gpid_file = tmp_path / "timeout_grandchild.pid"
    leader_script = (
        "import subprocess, sys; "
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
        "open(sys.argv[1], 'w', encoding='utf-8').write(str(p.pid)); "
        "print('leader-exiting', flush=True)"
    )
    timeout_spec = CommandSpec(
        name="grandchild_timeout",
        description="孙进程超时清理测试",
        argv=(sys.executable, "-c", leader_script, str(timeout_gpid_file)),
        params={},
        cwd=tmp_path,
        timeout=0.3,
    )
    res = await timeout_spec.run()
    assert res.is_error is True and "超时" in res.content
    assert timeout_gpid_file.exists()
    timeout_gpid = int(timeout_gpid_file.read_text(encoding="utf-8").strip())
    try:
        await _assert_pid_dead(timeout_gpid)
    finally:
        try:
            os.kill(timeout_gpid, 9)
        except ProcessLookupError:
            pass

    # 2. CancelledError 场景：等 leader 退出且孙进程写入 PID 后取消，孙进程必须被同步杀灭
    cancel_gpid_file = tmp_path / "cancel_grandchild.pid"
    cancel_spec = CommandSpec(
        name="grandchild_cancel",
        description="孙进程取消清理测试",
        argv=(sys.executable, "-c", leader_script, str(cancel_gpid_file)),
        params={},
        cwd=tmp_path,
        timeout=10.0,
    )
    task = asyncio.create_task(cancel_spec.run())
    deadline = asyncio.get_running_loop().time() + 3.0
    while not cancel_gpid_file.exists():
        assert asyncio.get_running_loop().time() < deadline
        await asyncio.sleep(0.01)
    # 留出足够时间确保 leader 已退出（proc.returncode == 0）而孙进程仍持管道阻塞 communicate
    await asyncio.sleep(0.08)
    cancel_gpid = int(cancel_gpid_file.read_text(encoding="utf-8").strip())
    task.cancel()
    try:
        with pytest.raises(asyncio.CancelledError):
            await task
        await _assert_pid_dead(cancel_gpid)
    finally:
        try:
            os.kill(cancel_gpid, 9)
        except ProcessLookupError:
            pass


# 验证 validate_model_api_key 与 ToolsConfig.resolve_saved_api_key 同地址复用规则完整保留
def test_validate_model_api_key_and_resolve_saved_api_key(tmp_path: Path) -> None:
    assert validate_model_api_key("  sk-valid-key-123  ") == "sk-valid-key-123"
    assert validate_model_api_key("   ") == ""
    with pytest.raises(ValueError, match="网址或代理"):
        validate_model_api_key("https://proxy.example.com:7890")
    with pytest.raises(ValueError, match="Telegram"):
        validate_model_api_key("12345678:AABBCCDDEEFFGGHHIIJJKKLLMM")
    with pytest.raises(ValueError, match="控制字符"):
        validate_model_api_key("sk-bad\nkey")

    cfg_path = tmp_path / "tools.json"
    cfg_path.write_text(
        json.dumps({"enabled_tools": [], "plugins": ["plugins/models_dsl.py"], "commands": []}),
        encoding="utf-8",
    )
    tcfg = ToolsConfig.load(cfg_path, project_root=REPO_ROOT)
    user_cfg_dir = tmp_path / "user_config"
    tcfg.save_model_setup(user_cfg_dir, preset="deepseek", api_key="sk-saved-ds-key")

    # 同预设且同 base_url 时安全复用已保存密钥；换不同 base_url 时严禁泄漏旧密钥
    assert tcfg.resolve_saved_api_key(user_cfg_dir, preset="deepseek") == "sk-saved-ds-key"
    assert (
        tcfg.resolve_saved_api_key(
            user_cfg_dir,
            preset="deepseek",
            base_url="https://evil.example.com/v1",
        )
        == ""
    )
