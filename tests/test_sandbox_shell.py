"""Docker 沙箱完整 Shell、统一执行句柄、增量读取、进程组清理与完成回调 TDD 单元测试。"""
from __future__ import annotations

import errno
import json
import os
import shlex
import sys
import threading
import time
from pathlib import Path

import pytest

from personal_assistant.ai import AbortController
from personal_assistant.assistant.app import AssistantApp
from personal_assistant.assistant.proactive_runtime import (
    ProactiveRuntime,
    _format_background_task_notice,
)
from personal_assistant.shared.primitives import REPO_ROOT
import plugins.tools.shell_tools as shell_tools_mod
from plugins.tools.shell_tools import (
    SandboxExecutionResult,
    SandboxProcessManager,
    _build_sandbox_env,
    _format_sandbox_result,
    _kill_process_group,
    read_task_output,
    run_command,
    stop_task,
)


# 检查指定 OS PID 是否已彻底退出（ESRCH 表示进程已不存在，杜绝孤儿/孙进程残留）
def _pid_is_dead(pid: int, *, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            return False
        except OSError as exc:
            if exc.errno == errno.ESRCH:
                return True
            return False
        time.sleep(0.03)
    return False


# 测试默认宿主机只读模式（host-readonly）依然严格拦截 python3/bash/rm/管道，且后台任务工具安全拒绝
def test_host_readonly_mode_preserves_whitelist_and_blocks_arbitrary_shell(tmp_path: Path) -> None:
    app = AssistantApp(
        data_root=tmp_path / "data",
        config_path=REPO_ROOT / "config" / "tools.json",
        project_root=REPO_ROOT,
        auto_consolidate=False,
        auto_compact=False,
    )
    try:
        assert app.execution_mode() == "host-readonly"
        assert {"run_command", "read_task_output", "stop_task"} <= set(app.tools.names)

        for blocked in (
            f"{sys.executable} -c 'print(1)'",
            "python3 -c 'print(1)'",
            "bash -c 'echo hi'",
            "rm -rf /tmp/never",
            "ls | wc -l",
            "echo a && echo b",
        ):
            res = app.tools.execute("run_command", json.dumps({"command": blocked}))
            assert res.is_error is True and res.content.startswith("错误："), f"宿主机只读模式必须拦截：{blocked!r}"

        # 宿主机只读模式下显式传入 cwd 或 run_in_background 均明确拒绝
        bg_res = app.tools.execute(
            "run_command", json.dumps({"command": "pwd", "run_in_background": True})
        )
        assert bg_res.is_error is True and "只读" in bg_res.content

        cwd_res = app.tools.execute(
            "run_command", json.dumps({"command": "pwd", "cwd": str(tmp_path)})
        )
        assert cwd_res.is_error is True and "只读" in cwd_res.content

        # read_task_output 与 stop_task 在只读模式下安全返回提示错误
        out_res = app.tools.execute("read_task_output", json.dumps({"execution_id": 1}))
        assert out_res.is_error is True and "只读" in out_res.content
        stop_res = app.tools.execute("stop_task", json.dumps({"execution_id": 1}))
        assert stop_res.is_error is True and "只读" in stop_res.content
    finally:
        app.close()


# 测试沙箱模式执行 python3 脚本、bash 管道、工作区落盘、cwd 覆盖与敏感环境变量脱敏
def test_sandbox_mode_runs_python_pipelines_cwd_and_scrubs_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MY_HELPER_SANDBOX_SHELL", "1")
    monkeypatch.setenv("LLM_API_KEY", "sk-never-leak-sandbox-llm")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "987654321:AAHneverLeakTelegramTokenXYZ")
    monkeypatch.setenv("MY_HELPER_WEB_TOKEN", "web-secret-token-xyz")
    monkeypatch.setenv("HTTPS_PROXY", "http://alice:SecretProxyPass99@127.0.0.1:7890")
    monkeypatch.setenv("SAFE_CUSTOM_FLAG", "visible-value")

    data_root = tmp_path / "data"
    sub_dir = tmp_path / "custom_cwd"
    sub_dir.mkdir()

    app = AssistantApp(
        data_root=data_root,
        config_path=REPO_ROOT / "config" / "tools.json",
        project_root=REPO_ROOT,
        auto_consolidate=False,
        auto_compact=False,
    )
    try:
        assert app.execution_mode() == "docker-sandbox"

        # 1. 默认 cwd 落在 data/workspace/，执行 python 脚本与 bash 管道并真实创建文件
        py_cmd = (
            f'"{sys.executable}" -c "from pathlib import Path; '
            "Path('hello.txt').write_text('line1\\nline2\\nline3\\n', encoding='utf-8')\" "
            "&& cat hello.txt | wc -l"
        )
        res_py = app.tools.execute("run_command", json.dumps({"command": py_cmd}))
        assert res_py.is_error is False
        assert "退出码：0" in res_py.content
        assert "3" in res_py.content
        assert (app.memory.workspace_dir / "hello.txt").read_text(encoding="utf-8") == "line1\nline2\nline3\n"

        # 2. 支持显式 cwd（绝对路径与相对 workspace 路径）
        res_cwd = app.tools.execute("run_command", json.dumps({"command": "pwd", "cwd": str(sub_dir)}))
        assert res_cwd.is_error is False
        assert str(sub_dir.resolve()) in res_cwd.content

        # 3. 剥离全部凭据与含密码代理环境变量，保留普通变量并设置非交互环境
        env_cmd = (
            f'"{sys.executable}" -c "import json, os; '
            "print(json.dumps({k: os.environ.get(k) for k in ("
            "'LLM_API_KEY', 'TELEGRAM_BOT_TOKEN', 'MY_HELPER_WEB_TOKEN', 'HTTPS_PROXY', "
            "'SAFE_CUSTOM_FLAG', 'NO_COLOR', 'TERM', 'PAGER', 'GIT_PAGER', 'PYTHONUNBUFFERED')}))\""
        )
        res_env = app.tools.execute("run_command", json.dumps({"command": env_cmd}))
        assert res_env.is_error is False
        for leaked in (
            "sk-never-leak-sandbox-llm",
            "AAHneverLeakTelegramTokenXYZ",
            "web-secret-token-xyz",
            "SecretProxyPass99",
        ):
            assert leaked not in res_env.content
        json_line = [ln for ln in res_env.content.splitlines() if ln.strip().startswith("{")][-1]
        observed_env = json.loads(json_line)
        assert observed_env["LLM_API_KEY"] is None
        assert observed_env["TELEGRAM_BOT_TOKEN"] is None
        assert observed_env["MY_HELPER_WEB_TOKEN"] is None
        assert observed_env["HTTPS_PROXY"] is None
        assert observed_env["SAFE_CUSTOM_FLAG"] == "visible-value"
        assert observed_env["NO_COLOR"] == "1"
        assert observed_env["TERM"] == "dumb"
        assert observed_env["PAGER"] == "cat"
        assert observed_env["GIT_PAGER"] == "cat"
        assert observed_env["PYTHONUNBUFFERED"] == "1"
    finally:
        app.close()


# 测试长命令超初始等待转 execution_id、增量 read_task_output 零重复分片与退出后自动收尾
def test_sandbox_long_command_incremental_read_task_output_no_duplicates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MY_HELPER_SANDBOX_SHELL", "1")
    app = AssistantApp(
        data_root=tmp_path / "data",
        config_path=REPO_ROOT / "config" / "tools.json",
        project_root=REPO_ROOT,
        auto_consolidate=False,
        auto_compact=False,
    )
    try:
        # 分三批吐出唯一标记行，总耗时约 0.5s，超过初始 yield_time_ms=100ms
        cmd = (
            f'"{sys.executable}" -c "import time; '
            "print('CHUNK_ONE', flush=True); time.sleep(0.25); "
            "print('CHUNK_TWO', flush=True); time.sleep(0.25); "
            "print('CHUNK_THREE', flush=True)\""
        )
        first = app.tools.execute(
            "run_command",
            json.dumps({"command": cmd, "yield_time_ms": 80, "timeout": 10}),
        )
        assert first.is_error is False
        assert first.details is not None
        exec_id = first.details.get("execution_id")
        assert isinstance(exec_id, int) and exec_id >= 1
        assert first.details.get("status") == "running"

        chunks = [first.content]
        final_details: dict[str, object] = dict(first.details)
        deadline = time.monotonic() + 5.0
        while final_details.get("status") == "running" and time.monotonic() < deadline:
            nxt = app.tools.execute(
                "read_task_output",
                json.dumps({"execution_id": exec_id, "wait_seconds": 1.0}),
            )
            assert nxt.is_error is False
            chunks.append(nxt.content)
            final_details = dict(nxt.details or {})

        assert final_details.get("status") == "completed"
        assert final_details.get("exit_code") == 0
        combined = "\n".join(chunks)
        # 每个标记必须严格只出现 1 次（增量游标零重复泛洪）
        assert combined.count("CHUNK_ONE") == 1
        assert combined.count("CHUNK_TWO") == 1
        assert combined.count("CHUNK_THREE") == 1

        # 终态消费完毕后再次读取应明确提示任务不存在
        after_done = app.tools.execute("read_task_output", json.dumps({"execution_id": exec_id}))
        assert after_done.is_error is True
    finally:
        app.close()


# 测试 stop_task 按 POSIX 进程组彻底回收父进程与孙子进程（验证真实 PID 均死亡，零孤儿残留）
def test_sandbox_stop_task_kills_entire_process_group_including_grandchildren(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MY_HELPER_SANDBOX_SHELL", "1")
    pid_file = tmp_path / "pids.json"

    app = AssistantApp(
        data_root=tmp_path / "data",
        config_path=REPO_ROOT / "config" / "tools.json",
        project_root=REPO_ROOT,
        auto_consolidate=False,
        auto_compact=False,
    )
    try:
        # 父脚本派生一个长休眠孙子进程，并把两者 PID 写入文件后进入阻塞
        spawn_script = (
            "import json, os, subprocess, sys, time; "
            "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
            f"open({str(pid_file)!r}, 'w').write(json.dumps({{'parent': os.getpid(), 'child': child.pid}})); "
            "print('SPAWNED', flush=True); "
            "time.sleep(60)"
        )
        res = app.tools.execute(
            "run_command",
            json.dumps({"command": f'"{sys.executable}" -c "{spawn_script}"', "yield_time_ms": 150}),
        )
        assert res.is_error is False
        assert res.details is not None
        exec_id = res.details["execution_id"]
        assert isinstance(exec_id, int)

        # 等待 pid 文件就绪
        deadline = time.monotonic() + 3.0
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.03)
        assert pid_file.is_file()
        pids = json.loads(pid_file.read_text(encoding="utf-8"))
        parent_pid, child_pid = int(pids["parent"]), int(pids["child"])

        stopped = app.tools.execute("stop_task", json.dumps({"execution_id": exec_id}))
        assert stopped.is_error is False
        assert stopped.details is not None and stopped.details.get("status") == "stopped"

        assert _pid_is_dead(parent_pid, timeout=3.0), f"父进程未死亡：{parent_pid}"
        assert _pid_is_dead(child_pid, timeout=3.0), f"孙子进程未随进程组死亡：{child_pid}"

        # 僵尸组长 + 忽略 SIGTERM 的存活孙子进程：stop_task 仍须继续发送 SIGKILL 回收孙子进程
        gc_pid_file = tmp_path / "zombie_leader_gc.pid"
        zombie_leader_cmd = (
            f"{shlex.quote(sys.executable)} -c \"import os, signal, time; "
            "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            f"open({str(gc_pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(60)\" & "
            "echo LEADER_EXITED"
        )
        z_res = app.tools.execute(
            "run_command",
            json.dumps({"command": zombie_leader_cmd, "yield_time_ms": 200}),
        )
        assert z_res.is_error is False and z_res.details is not None
        z_exec_id = z_res.details.get("execution_id")
        assert isinstance(z_exec_id, int), f"期望僵尸组长留下存活孙子进程返回 execution_id：{z_res!r}"
        deadline = time.monotonic() + 3.0
        while not gc_pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.03)
        assert gc_pid_file.is_file()
        gc_pid = int(gc_pid_file.read_text(encoding="utf-8").strip())
        z_stop = app.tools.execute("stop_task", json.dumps({"execution_id": z_exec_id}))
        assert z_stop.is_error is False
        assert _pid_is_dead(gc_pid, timeout=3.0), f"僵尸组长下的孙子进程未被 SIGKILL 回收：{gc_pid}"
    finally:
        app.close()


# 测试 run_in_background=True 完成后触发 on_task_complete 回调，以及 manager.terminate_all/close 清理全部运行中作业
def test_sandbox_background_completion_callback_and_manager_shutdown_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. 后台任务完成触发回调，携带 execution_id / exit_code / status / output_tail
    completed_events: list[dict[str, object]] = []
    done_flag = threading.Event()

    # 记录后台命令完成事件并唤醒主测试线程
    def _on_complete(payload: dict[str, object]) -> None:
        completed_events.append(dict(payload))
        done_flag.set()

    manager = SandboxProcessManager(max_executions=4, max_buffer_bytes=256)
    try:
        bg_cmd = f'"{sys.executable}" -c "import time; time.sleep(0.15); print(\'BG_FINISHED_OK\', flush=True)"'
        res = manager.start_command(
            bg_cmd,
            cwd=tmp_path,
            yield_time_ms=20,
            hard_timeout_s=0.0,
            run_in_background=True,
            on_complete=_on_complete,
        )
        assert res.status == "running" and isinstance(res.execution_id, int)
        assert done_flag.wait(timeout=5.0), "后台任务完成回调未在超时内触发"
        assert len(completed_events) == 1
        ev = completed_events[0]
        assert ev["execution_id"] == res.execution_id
        assert ev["status"] == "completed"
        assert ev["exit_code"] == 0
        assert "BG_FINISHED_OK" in str(ev.get("output_tail", ""))

        # 2. 有界环形缓冲截断验证（仅保留尾部有界字节，绝不 OOM）
        flood_cmd = f'"{sys.executable}" -c "print(\'A\' * 1200 + \'TAIL_MARKER\')"'
        flood_res = manager.start_command(flood_cmd, cwd=tmp_path, yield_time_ms=3000, hard_timeout_s=10.0)
        assert flood_res.exit_code == 0
        assert "TAIL_MARKER" in flood_res.output
        assert "已省略" in flood_res.output

        # 3. 挂起长任务后调用 terminate_all() 与 close() 彻底杀掉进程组并禁止后续启动
        pid_file = tmp_path / "shutdown_pid.txt"
        hang_cmd = (
            f'"{sys.executable}" -c "import os, time; '
            f"open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(60)\""
        )
        hang_res = manager.start_command(hang_cmd, cwd=tmp_path, yield_time_ms=120, hard_timeout_s=0.0)
        assert hang_res.status == "running"
        deadline = time.monotonic() + 3.0
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.03)
        hang_pid = int(pid_file.read_text(encoding="utf-8").strip())

        killed = manager.terminate_all()
        assert killed >= 1
        assert _pid_is_dead(hang_pid, timeout=3.0)
    finally:
        manager.close()

    with pytest.raises(RuntimeError, match="已关闭"):
        manager.start_command("echo nope", cwd=tmp_path)

    # 4. 集成 AssistantApp：set_background_task_notifier 收到后台完成通知，app.close() 自动关闭插件进程管理器
    monkeypatch.setenv("MY_HELPER_SANDBOX_SHELL", "1")
    app_notified = threading.Event()
    app_events: list[dict[str, object]] = []
    app = AssistantApp(
        data_root=tmp_path / "app_data",
        config_path=REPO_ROOT / "config" / "tools.json",
        project_root=REPO_ROOT,
        auto_consolidate=False,
        auto_compact=False,
    )
    app.set_background_task_notifier(lambda ev: (app_events.append(dict(ev)), app_notified.set()))
    try:
        bg_tool_res = app.tools.execute(
            "run_command",
            json.dumps(
                {
                    "command": f'"{sys.executable}" -c "import time; time.sleep(0.12); print(\'APP_BG_OK\')"',
                    "run_in_background": True,
                    "yield_time_ms": 20,
                }
            ),
        )
        assert bg_tool_res.is_error is False
        assert app_notified.wait(timeout=5.0)
        assert app_events and app_events[0]["exit_code"] == 0

        # 启动常驻任务后由 app.close() 自动终止清理
        pid_file2 = tmp_path / "app_hang_pid.txt"
        app.tools.execute(
            "run_command",
            json.dumps(
                {
                    "command": (
                        f'"{sys.executable}" -c "import os, time; '
                        f"open({str(pid_file2)!r}, 'w').write(str(os.getpid())); time.sleep(60)\""
                    ),
                    "run_in_background": True,
                    "yield_time_ms": 120,
                }
            ),
        )
        deadline = time.monotonic() + 3.0
        while not pid_file2.exists() and time.monotonic() < deadline:
            time.sleep(0.03)
        app_hang_pid = int(pid_file2.read_text(encoding="utf-8").strip())
    finally:
        app.close()
    assert _pid_is_dead(app_hang_pid, timeout=3.0)


# 测试硬超时强杀、容量淘汰（LRU 杀最旧进程）、协同取消语义、非零退出码与后台通知格式化脱敏
def test_sandbox_hard_timeout_eviction_abort_and_error_edges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. 硬超时按进程组终止，状态为 timeout
    manager = SandboxProcessManager(max_executions=2)
    try:
        to_res = manager.start_command(
            f'"{sys.executable}" -c "import time; time.sleep(30)"',
            cwd=tmp_path,
            yield_time_ms=5000,
            hard_timeout_s=0.2,
        )
        assert to_res.status == "timeout"
        assert to_res.finish_reason == "timeout"

        # 2. 容量上限 max_executions=2：启动第 3 个运行中任务自动按 LRU 淘汰并杀死第 1 个进程
        p1_file = tmp_path / "evict1.pid"
        r1 = manager.start_command(
            f'"{sys.executable}" -c "import os, time; open({str(p1_file)!r}, \'w\').write(str(os.getpid())); time.sleep(60)"',
            cwd=tmp_path,
            yield_time_ms=100,
            hard_timeout_s=0.0,
        )
        assert r1.status == "running" and r1.execution_id is not None
        deadline = time.monotonic() + 3.0
        while not p1_file.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        evicted_pid = int(p1_file.read_text(encoding="utf-8").strip())

        r2 = manager.start_command(
            f'"{sys.executable}" -c "import time; time.sleep(60)"',
            cwd=tmp_path,
            yield_time_ms=50,
            hard_timeout_s=0.0,
        )
        assert r2.status == "running"

        # 触发第 3 个任务，淘汰并杀死 r1
        r3 = manager.start_command(
            f'"{sys.executable}" -c "print(\'EVICT_TRIGGER\')"',
            cwd=tmp_path,
            yield_time_ms=2000,
            hard_timeout_s=10.0,
        )
        assert r3.exit_code == 0
        assert _pid_is_dead(evicted_pid, timeout=3.0)

        # 3. read_output 等待期收到 AbortSignal 立即返回且不杀死后台进程
        abort_ctrl = AbortController()
        threading.Timer(0.1, lambda: abort_ctrl.abort("cancel-wait")).start()
        assert r2.execution_id is not None
        wait_res = manager.read_output(r2.execution_id, wait_seconds=10.0, abort_signal=abort_ctrl.signal)
        assert wait_res.status == "running"

        # 4. 前台 start_command 等待期收到 AbortSignal 会立即终止进程组
        fg_ctrl = AbortController()
        threading.Timer(0.1, lambda: fg_ctrl.abort("cancel-fg")).start()
        fg_res = manager.start_command(
            f'"{sys.executable}" -c "import time; time.sleep(60)"',
            cwd=tmp_path,
            yield_time_ms=5000,
            hard_timeout_s=30.0,
            abort_signal=fg_ctrl.signal,
        )
        assert fg_res.status == "stopped"
    finally:
        manager.close()

    # 5. 工具层边界校验：非零退出码、非法 cwd、非法 execution_id、不存在的任务编号与通知脱敏
    monkeypatch.setenv("MY_HELPER_SANDBOX_SHELL", "1")
    app = AssistantApp(
        data_root=tmp_path / "edge_data",
        config_path=REPO_ROOT / "config" / "tools.json",
        project_root=REPO_ROOT,
        auto_consolidate=False,
        auto_compact=False,
    )
    try:
        fail_res = app.tools.execute(
            "run_command",
            json.dumps({"command": f'"{sys.executable}" -c "import sys; sys.exit(7)"'}),
        )
        assert fail_res.is_error is True
        assert fail_res.details is not None and fail_res.details.get("exit_code") == 7

        bad_cwd = app.tools.execute(
            "run_command", json.dumps({"command": "pwd", "cwd": "/nonexistent_dir_xyz_999"})
        )
        assert bad_cwd.is_error is True and "工作目录不存在" in bad_cwd.content

        bad_stop = app.tools.execute("stop_task", json.dumps({"execution_id": 99999}))
        assert bad_stop.is_error is True

        bad_id = app.tools.execute("read_task_output", json.dumps({"execution_id": 0}))
        assert bad_id.is_error is True

        notice = _format_background_task_notice(
            {
                "execution_id": 3,
                "status": "completed",
                "exit_code": 0,
                "duration_ms": 1250.0,
                "command": "echo sk-secret-abc-1234567890",
                "output_tail": "done 123456789:AAHsecretBotTokenXYZ",
            },
            "123456789:AAHsecretBotTokenXYZ",
        )
        assert "[后台命令完成] #3" in notice
        assert "sk-secret-abc-1234567890" not in notice
        assert "AAHsecretBotTokenXYZ" not in notice
    finally:
        app.close()


# 测试并发竞态与安全加固：_collect_result 原子终态不丢尾输出、已回收 PID 不触发 killpg、close/Popen 竞态不漏 FD、并发 max_executions 不变量
def test_sandbox_concurrency_races_pid_reuse_and_strict_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Blocker 1 回归：consume_new_output 返回后、_collect_result 判定前发生 mark_finished 时不丢末尾输出且不返回退出码 None
    manager1 = SandboxProcessManager(max_executions=4)
    try:
        res_start = manager1.start_command(
            f'"{sys.executable}" -c "import time; print(\'PART1\', flush=True); time.sleep(0.4)"',
            cwd=tmp_path,
            yield_time_ms=80,
            hard_timeout_s=5.0,
        )
        assert res_start.status == "running" and res_start.execution_id is not None
        exec_id = res_start.execution_id
        rec = manager1._records[exec_id]
        orig_consume = rec.consume_new_output
        injected = {"done": False}

        # 精确复现消费释放锁后、_collect_result 读取终态前的竞态窗口
        def _racy_consume() -> tuple[str, str, int | None, str, float, bool]:
            out = orig_consume()
            if not injected["done"]:
                injected["done"] = True
                rec.append_bytes(b"FINAL_RACE_CHUNK\n")
                rec.mark_finished(0)
            return out

        monkeypatch.setattr(rec, "consume_new_output", _racy_consume)
        mid = manager1._collect_result(rec)
        assert mid.status == "running" and mid.execution_id == exec_id
        assert exec_id in manager1._records

        monkeypatch.setattr(rec, "consume_new_output", orig_consume)
        final = manager1.read_output(exec_id, wait_seconds=0.0)
        assert final.status == "completed" and final.exit_code == 0 and final.execution_id is None
        assert "FINAL_RACE_CHUNK" in final.output
        assert exec_id not in manager1._records
    finally:
        manager1.close()

    # 2. Blocker 2a 回归：已自然退出并回收（returncode != None）的进程绝不再调用 os.killpg，杜绝 PID 复用误杀
    manager2 = SandboxProcessManager(max_executions=4)
    try:
        fast = manager2.start_command(
            f'"{sys.executable}" -c "import time; time.sleep(0.15); print(\'FAST_DONE\')"',
            cwd=tmp_path,
            yield_time_ms=0,
            hard_timeout_s=5.0,
        )
        assert fast.execution_id is not None
        rec2 = manager2._records[fast.execution_id]
        assert rec2.done_event.wait(timeout=5.0)
        assert rec2.proc.returncode == 0
        killpg_calls: list[tuple[int, int]] = []
        real_killpg = os.killpg

        # 拦截对目标已回收 PID 的 killpg 调用以验证零误杀
        def _guarded_killpg(pgid: int, sig: int) -> None:
            killpg_calls.append((pgid, sig))
            real_killpg(pgid, sig)

        monkeypatch.setattr(shell_tools_mod.os, "killpg", _guarded_killpg)
        _kill_process_group(rec2.proc, graceful_timeout=0.1)
        stop_res = manager2.stop_execution(fast.execution_id)
        assert stop_res.status == "completed" and stop_res.exit_code == 0
        assert killpg_calls == []
    finally:
        monkeypatch.undo()
        manager2.close()

    # 3. Blocker 2b 回归：Popen 后并发 close() 时释放锁再关闭 stdout 并强杀子进程（零 FD 泄漏、零孤儿）
    manager3 = SandboxProcessManager(max_executions=4)
    real_popen = shell_tools_mod.subprocess.Popen
    spawned_procs: list[object] = []

    # 包装 Popen 在子进程创建后立即关闭 manager3，精确触发 start_command 与 close 的竞态窗口
    def _close_after_popen(*args: object, **kwargs: object) -> object:
        proc = real_popen(*args, **kwargs)
        spawned_procs.append(proc)
        manager3.close()
        return proc

    monkeypatch.setattr(shell_tools_mod.subprocess, "Popen", _close_after_popen)
    try:
        with pytest.raises(RuntimeError, match="已关闭"):
            manager3.start_command(
                f'"{sys.executable}" -c "import time; time.sleep(30)"',
                cwd=tmp_path,
                yield_time_ms=50,
            )
    finally:
        monkeypatch.undo()
    assert len(spawned_procs) == 1
    leaked_proc = spawned_procs[0]
    assert getattr(leaked_proc, "stdout").closed is True
    assert _pid_is_dead(int(getattr(leaked_proc, "pid")), timeout=3.0)

    # 4. Blocker 2c 回归：6 线程并发启动长任务严格满足 len(_records) <= max_executions=2 不变量
    manager4 = SandboxProcessManager(max_executions=2)
    barrier = threading.Barrier(6)
    pid_dir = tmp_path / "conc_pids"
    pid_dir.mkdir()
    errors: list[BaseException] = []

    # 并发启动受管长休眠子进程以压测原子容量淘汰
    def _worker(idx: int) -> None:
        try:
            barrier.wait(timeout=5.0)
            pfile = pid_dir / f"p{idx}.pid"
            manager4.start_command(
                f'"{sys.executable}" -c "import os, time; open({str(pfile)!r}, \'w\').write(str(os.getpid())); time.sleep(30)"',
                cwd=tmp_path,
                yield_time_ms=20,
                hard_timeout_s=0.0,
            )
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(6)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=10.0)
    try:
        assert not errors, f"并发启动不应抛异常：{errors}"
        assert len(manager4._records) <= 2
    finally:
        manager4.close()
    assert len(manager4._records) == 0
    for pfile in pid_dir.glob("*.pid"):
        assert _pid_is_dead(int(pfile.read_text(encoding="utf-8").strip()), timeout=3.0)


# 测试显式缺失 sandbox_manager 报错、复数敏感环境变量与泛化 *_PROXY 脱敏、前台取消无 None 句柄、回调抛异常韧性与 ProactiveRuntime 解绑
def test_sandbox_explicit_manager_error_env_scrubbing_formatting_and_callback_resilience(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Blocker 4：未注入 sandbox_manager 时沙箱工具显式返回错误（无隐式全局单例兜底）
    cfg = {"sandbox_shell": True}
    assert run_command("echo hi", shell_config=cfg, sandbox_manager=None).is_error is True
    assert read_task_output(1, shell_config=cfg, sandbox_manager=None).is_error is True
    assert stop_task(1, shell_config=cfg, sandbox_manager=None).is_error is True

    # 2. Nit 1：复数形态凭据键与任意含 @ 的 *_PROXY 均被剥离，不含凭据代理与普通变量保留
    scrubbed = _build_sandbox_env(
        {
            "GOOGLE_APPLICATION_CREDENTIALS": "/secret/gcp.json",
            "MY_API_KEYS": "k1,k2",
            "APP_TOKENS": "tok1",
            "VAULT_SECRETS": "sec1",
            "DB_PASSWORDS": "pwd1",
            "CUSTOM_SOCKS_PROXY": "socks5://user:pass@127.0.0.1:1080",
            "PROXY": "http://u:p@proxy.local:8080",
            "HTTP_PROXY": "http://127.0.0.1:7890",
            "SAFE_VAR": "ok",
        }
    )
    for secret_key in (
        "GOOGLE_APPLICATION_CREDENTIALS",
        "MY_API_KEYS",
        "APP_TOKENS",
        "VAULT_SECRETS",
        "DB_PASSWORDS",
        "CUSTOM_SOCKS_PROXY",
        "PROXY",
    ):
        assert secret_key not in scrubbed
    assert scrubbed["HTTP_PROXY"] == "http://127.0.0.1:7890"
    assert scrubbed["SAFE_VAR"] == "ok"

    # 3. Nit 2：前台被取消（execution_id=None）格式化绝不打印 execution_id=None
    fmt_abort = _format_sandbox_result(
        SandboxExecutionResult(
            execution_id=None,
            status="stopped",
            exit_code=-15,
            output="",
            duration_ms=12.0,
            finish_reason="stopped",
        ),
        max_output_bytes=4096,
        offload_dir=None,
    )
    assert "execution_id=None" not in fmt_abort.content
    assert "状态：stopped（进程组已终止" in fmt_abort.content

    # 4. Nit 3：on_task_complete 回调抛异常绝不拖垮回收线程与 AssistantApp；ProactiveRuntime.close() 必须解绑状态提供器
    raised_in_mgr = threading.Event()

    # 模拟抛异常的底层后台完成回调以验证回收线程韧性
    def _boom_mgr(_payload: dict[str, object]) -> None:
        raised_in_mgr.set()
        raise RuntimeError("callback boom")

    mgr = SandboxProcessManager(max_executions=2)
    try:
        r_bg = mgr.start_command(
            f'"{sys.executable}" -c "import time; time.sleep(0.08); print(\'BOOM_OK\')"',
            cwd=tmp_path,
            yield_time_ms=10,
            hard_timeout_s=5.0,
            run_in_background=True,
            on_complete=_boom_mgr,
        )
        assert r_bg.execution_id is not None
        assert raised_in_mgr.wait(timeout=5.0)
        done_res = mgr.read_output(r_bg.execution_id, wait_seconds=2.0)
        assert done_res.status == "completed" and done_res.exit_code == 0
    finally:
        mgr.close()

    monkeypatch.setenv("MY_HELPER_SANDBOX_SHELL", "1")
    raised_in_app = threading.Event()
    app = AssistantApp(
        data_root=tmp_path / "cb_data",
        config_path=REPO_ROOT / "config" / "tools.json",
        project_root=REPO_ROOT,
        auto_consolidate=False,
        auto_compact=False,
    )

    # 模拟抛异常的 app 级后台完成通知回调以验证安全分发
    def _boom_app(_payload: object) -> None:
        raised_in_app.set()
        raise RuntimeError("app notifier boom")

    app.set_background_task_notifier(_boom_app)
    runtime = ProactiveRuntime(app)
    try:
        pro_before = app.runtime_status_snapshot()["proactive"]
        assert isinstance(pro_before, dict) and pro_before.get("wired") is True
        bg_res = app.tools.execute(
            "run_command",
            json.dumps(
                {
                    "command": f'"{sys.executable}" -c "import time; time.sleep(0.08); print(\'APP_CB_OK\')"',
                    "run_in_background": True,
                    "yield_time_ms": 10,
                }
            ),
        )
        assert bg_res.is_error is False and bg_res.details is not None
        assert raised_in_app.wait(timeout=5.0)
        exec_id = bg_res.details["execution_id"]
        final_tool = app.tools.execute("read_task_output", json.dumps({"execution_id": exec_id, "wait_seconds": 2.0}))
        assert final_tool.is_error is False and "退出码：0" in final_tool.content
        runtime.close()
        assert app.runtime_status_snapshot()["proactive"] == {"wired": False, "state": "not_wired"}
    finally:
        runtime.close()
        app.close()
