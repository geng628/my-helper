"""Docker 沙箱完整 Shell、统一执行句柄、增量读取、实时 ToolUpdate、进程组清理与完成回调纯异步单元测试。"""
from __future__ import annotations

import asyncio
import errno
import json
import os
import shlex
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from personal_assistant.agent.tools import ToolRegistry
from personal_assistant.assistant.commands import ToolsConfig
from personal_assistant.shared.primitives import REPO_ROOT
import plugins.tools.shell_tools as shell_tools_mod
from plugins.tools.shell_tools import (
    SandboxExecutionResult,
    SandboxProcessManager,
    TaskCompleteCallback,
    _build_sandbox_env,
    _format_sandbox_result,
    _kill_process_group,
    _ThrottledUtf8Emitter,
    read_task_output,
    run_command,
    stop_task,
)


# 异步检查指定 OS PID 是否已彻底退出（ESRCH 表示进程已不存在，杜绝孤儿/孙进程残留）
async def _pid_is_dead(pid: int, *, timeout: float = 3.0) -> bool:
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
        await asyncio.sleep(0.03)
    return False


# 构造真实 ToolsConfig + ToolsPlugin 工具注册表（脱离 Layer 3 AssistantApp，独立验证 L2/工具插件生命周期）
def _build_tools_registry(
    data_root: Path,
    *,
    on_task_complete: TaskCompleteCallback | None = None,
) -> tuple[ToolsConfig, ToolRegistry]:
    cfg = ToolsConfig.load(REPO_ROOT / "config" / "tools.json", project_root=REPO_ROOT)
    extra_ctx: dict[str, object] = {}
    if on_task_complete is not None:
        extra_ctx["on_task_complete"] = on_task_complete
    registry = cfg.build_registry(data_root=data_root, tool_context=extra_ctx)
    return cfg, registry


# 测试单轨沙箱模式执行 python3 脚本、bash 管道、工作区落盘、cwd 覆盖与敏感环境变量脱敏
async def test_sandbox_mode_runs_python_pipelines_cwd_and_scrubs_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-never-leak-sandbox-llm")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "987654321:AAHneverLeakTelegramTokenXYZ")
    monkeypatch.setenv("MY_HELPER_WEB_TOKEN", "web-secret-token-xyz")
    monkeypatch.setenv("HTTPS_PROXY", "http://alice:SecretProxyPass99@127.0.0.1:7890")
    monkeypatch.setenv("SAFE_CUSTOM_FLAG", "visible-value")

    data_root = tmp_path / "data"
    sub_dir = tmp_path / "custom_cwd"
    sub_dir.mkdir()

    cfg, registry = _build_tools_registry(data_root)
    try:
        assert {"run_command", "read_task_output", "stop_task"} <= set(registry.names)

        # 1. 默认 cwd 落在 data/workspace/，执行 python 脚本与 bash 管道并真实创建文件
        py_cmd = (
            f'"{sys.executable}" -c "from pathlib import Path; '
            "Path('hello.txt').write_text('line1\\nline2\\nline3\\n', encoding='utf-8')\" "
            "&& cat hello.txt | wc -l"
        )
        res_py = await registry.execute("run_command", json.dumps({"command": py_cmd}))
        assert res_py.is_error is False
        assert "退出码：0" in res_py.content
        assert "3" in res_py.content
        assert (data_root / "workspace" / "hello.txt").read_text(encoding="utf-8") == "line1\nline2\nline3\n"

        # 2. 支持显式 cwd（绝对路径与相对 workspace 路径）
        res_cwd = await registry.execute("run_command", json.dumps({"command": "pwd", "cwd": str(sub_dir)}))
        assert res_cwd.is_error is False
        assert str(sub_dir.resolve()) in res_cwd.content

        # 3. 剥离全部凭据与含密码代理环境变量，保留普通变量并设置非交互环境
        env_cmd = (
            f'"{sys.executable}" -c "import json, os; '
            "print(json.dumps({k: os.environ.get(k) for k in ("
            "'LLM_API_KEY', 'TELEGRAM_BOT_TOKEN', 'MY_HELPER_WEB_TOKEN', 'HTTPS_PROXY', "
            "'SAFE_CUSTOM_FLAG', 'NO_COLOR', 'TERM', 'PAGER', 'GIT_PAGER', 'PYTHONUNBUFFERED')}))\""
        )
        res_env = await registry.execute("run_command", json.dumps({"command": env_cmd}))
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
        await cfg.plugin_manager.terminate_all()


# 测试长命令超初始等待转 execution_id、增量 read_task_output 零重复分片、前台 ToolUpdate 流与转后台自动解绑
async def test_sandbox_long_command_incremental_read_task_output_no_duplicates(
    tmp_path: Path,
) -> None:
    cfg, registry = _build_tools_registry(tmp_path / "data")
    try:
        # 分三批吐出唯一标记行，总耗时约 0.5s，超过初始 yield_time_ms=100ms
        live_chunks: list[tuple[str, str]] = []

        # 记录前台窗口收到的实时输出块
        def _on_live_update(chunk: str, *, stream: str = "stdout") -> None:
            live_chunks.append((stream, chunk))

        cmd = (
            f'"{sys.executable}" -S -c "import time; '
            "print('CHUNK_ONE', flush=True); time.sleep(0.65); "
            "print('CHUNK_TWO', flush=True); time.sleep(0.25); "
            "print('CHUNK_THREE', flush=True)\""
        )
        first = await registry.execute(
            "run_command",
            json.dumps({"command": cmd, "yield_time_ms": 300, "timeout": 10}),
            context={"on_update": _on_live_update},
        )
        assert first.is_error is False
        assert first.details is not None
        exec_id = first.details.get("execution_id")
        assert isinstance(exec_id, int) and exec_id >= 1
        assert first.details.get("status") == "running"

        # 转入后台 execution_id 后，前台 on_update 回调必须彻底解绑（后续 CHUNK_TWO/CHUNK_THREE 绝不再触发回调）
        live_snapshot_after_handoff = list(live_chunks)
        assert any("CHUNK_ONE" in chunk for _, chunk in live_snapshot_after_handoff)

        chunks = [first.content]
        final_details: dict[str, object] = dict(first.details)
        deadline = time.monotonic() + 5.0
        while final_details.get("status") == "running" and time.monotonic() < deadline:
            nxt = await registry.execute(
                "read_task_output",
                json.dumps({"execution_id": exec_id, "wait_seconds": 1.0}),
            )
            assert nxt.is_error is False
            chunks.append(nxt.content)
            final_details = dict(nxt.details or {})

        assert final_details.get("status") == "completed"
        assert final_details.get("exit_code") == 0
        # 校验转后台后零滞后 ToolUpdate 泄漏
        assert live_chunks == live_snapshot_after_handoff
        assert all("CHUNK_TWO" not in chunk and "CHUNK_THREE" not in chunk for _, chunk in live_chunks)

        combined = "\n".join(chunks)
        assert combined.count("CHUNK_ONE") == 1
        assert combined.count("CHUNK_TWO") == 1
        assert combined.count("CHUNK_THREE") == 1

        # 终态消费完毕后再次读取应明确提示任务不存在
        after_done = await registry.execute("read_task_output", json.dumps({"execution_id": exec_id}))
        assert after_done.is_error is True
    finally:
        await cfg.plugin_manager.terminate_all()


# 测试 stop_task 按 POSIX 进程组彻底回收父进程与孙子进程（含僵尸组长 + 忽略 SIGTERM 孙子进程，零孤儿残留）
async def test_sandbox_stop_task_kills_entire_process_group_including_grandchildren(
    tmp_path: Path,
) -> None:
    pid_file = tmp_path / "pids.json"

    cfg, registry = _build_tools_registry(tmp_path / "data")
    try:
        spawn_script = (
            "import json, os, subprocess, sys, time; "
            "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
            f"open({str(pid_file)!r}, 'w').write(json.dumps({{'parent': os.getpid(), 'child': child.pid}})); "
            "print('SPAWNED', flush=True); "
            "time.sleep(60)"
        )
        res = await registry.execute(
            "run_command",
            json.dumps({"command": f'"{sys.executable}" -c "{spawn_script}"', "yield_time_ms": 150}),
        )
        assert res.is_error is False
        assert res.details is not None
        exec_id = res.details["execution_id"]
        assert isinstance(exec_id, int)

        deadline = time.monotonic() + 3.0
        while not pid_file.exists() and time.monotonic() < deadline:
            await asyncio.sleep(0.03)
        assert pid_file.is_file()
        pids = json.loads(pid_file.read_text(encoding="utf-8"))
        parent_pid, child_pid = int(pids["parent"]), int(pids["child"])

        stopped = await registry.execute("stop_task", json.dumps({"execution_id": exec_id}))
        assert stopped.is_error is False
        assert stopped.details is not None and stopped.details.get("status") == "stopped"

        assert await _pid_is_dead(parent_pid, timeout=3.0), f"父进程未死亡：{parent_pid}"
        assert await _pid_is_dead(child_pid, timeout=3.0), f"孙子进程未随进程组死亡：{child_pid}"

        # 僵尸组长 + 忽略 SIGTERM 的存活孙子进程：stop_task 仍须继续发送 SIGKILL 回收孙子进程
        gc_pid_file = tmp_path / "zombie_leader_gc.pid"
        zombie_leader_cmd = (
            f"{shlex.quote(sys.executable)} -c \"import os, signal, time; "
            "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            f"open({str(gc_pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(60)\" & "
            "echo LEADER_EXITED"
        )
        z_res = await registry.execute(
            "run_command",
            json.dumps({"command": zombie_leader_cmd, "yield_time_ms": 200}),
        )
        assert z_res.is_error is False and z_res.details is not None
        z_exec_id = z_res.details.get("execution_id")
        assert isinstance(z_exec_id, int), f"期望僵尸组长留下存活孙子进程返回 execution_id：{z_res!r}"
        deadline = time.monotonic() + 3.0
        while not gc_pid_file.exists() and time.monotonic() < deadline:
            await asyncio.sleep(0.03)
        assert gc_pid_file.is_file()
        gc_pid = int(gc_pid_file.read_text(encoding="utf-8").strip())
        z_stop = await registry.execute("stop_task", json.dumps({"execution_id": z_exec_id}))
        assert z_stop.is_error is False
        assert await _pid_is_dead(gc_pid, timeout=3.0), f"僵尸组长下的孙子进程未被 SIGKILL 回收：{gc_pid}"
    finally:
        await cfg.plugin_manager.terminate_all()


# 测试 run_in_background=True 完成后触发同步/异步 on_task_complete 回调，以及 terminate_all/aclose 与插件卸载彻底清理
async def test_sandbox_background_completion_callback_and_manager_shutdown_cleanup(
    tmp_path: Path,
) -> None:
    # 1. 后台任务完成触发异步回调，携带 execution_id / exit_code / status / output_tail
    completed_events: list[dict[str, object]] = []
    done_flag = asyncio.Event()

    # 记录后台命令完成事件并唤醒等待协程
    async def _on_complete(payload: dict[str, object]) -> None:
        completed_events.append(dict(payload))
        done_flag.set()

    manager = SandboxProcessManager(max_executions=4, max_buffer_bytes=256)
    try:
        bg_cmd = f'"{sys.executable}" -c "import time; time.sleep(0.15); print(\'BG_FINISHED_OK\', flush=True)"'
        res = await manager.start_command(
            bg_cmd,
            cwd=tmp_path,
            yield_time_ms=20,
            hard_timeout_s=0.0,
            run_in_background=True,
            on_complete=_on_complete,
        )
        assert res.status == "running" and isinstance(res.execution_id, int)
        await asyncio.wait_for(done_flag.wait(), timeout=5.0)
        assert len(completed_events) == 1
        ev = completed_events[0]
        assert ev["execution_id"] == res.execution_id
        assert ev["status"] == "completed"
        assert ev["exit_code"] == 0
        assert "BG_FINISHED_OK" in str(ev.get("output_tail", ""))

        # 2. 有界环形缓冲截断验证（仅保留尾部有界字节，绝不 OOM）
        flood_cmd = f'"{sys.executable}" -c "print(\'A\' * 1200 + \'TAIL_MARKER\')"'
        flood_res = await manager.start_command(flood_cmd, cwd=tmp_path, yield_time_ms=3000, hard_timeout_s=10.0)
        assert flood_res.exit_code == 0
        assert "TAIL_MARKER" in flood_res.output
        assert "已省略" in flood_res.output

        # 3. 挂起长任务后调用 terminate_all() 与 aclose() 彻底杀掉进程组并禁止后续启动
        pid_file = tmp_path / "shutdown_pid.txt"
        hang_cmd = (
            f'"{sys.executable}" -c "import os, time; '
            f"open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(60)\""
        )
        hang_res = await manager.start_command(hang_cmd, cwd=tmp_path, yield_time_ms=120, hard_timeout_s=0.0)
        assert hang_res.status == "running"
        deadline = time.monotonic() + 3.0
        while not pid_file.exists() and time.monotonic() < deadline:
            await asyncio.sleep(0.03)
        hang_pid = int(pid_file.read_text(encoding="utf-8").strip())

        killed = await manager.terminate_all()
        assert killed >= 1
        assert await _pid_is_dead(hang_pid, timeout=3.0)
    finally:
        await manager.aclose()

    with pytest.raises(RuntimeError, match="已关闭"):
        await manager.start_command("echo nope", cwd=tmp_path)

    # 4. 集成 ToolsPlugin：on_task_complete 收到后台完成通知，plugin_manager.terminate_all() 自动关闭沙箱进程管理器
    plugin_notified = asyncio.Event()
    plugin_events: list[dict[str, object]] = []

    # 记录插件后台任务完成事件
    def _on_plugin_bg(ev: dict[str, object]) -> None:
        plugin_events.append(dict(ev))
        plugin_notified.set()

    cfg, registry = _build_tools_registry(tmp_path / "plugin_data", on_task_complete=_on_plugin_bg)
    try:
        bg_tool_res = await registry.execute(
            "run_command",
            json.dumps(
                {
                    "command": f'"{sys.executable}" -c "import time; time.sleep(0.12); print(\'PLUGIN_BG_OK\')"',
                    "run_in_background": True,
                    "yield_time_ms": 20,
                }
            ),
        )
        assert bg_tool_res.is_error is False
        await asyncio.wait_for(plugin_notified.wait(), timeout=5.0)
        assert plugin_events and plugin_events[0]["exit_code"] == 0

        pid_file2 = tmp_path / "plugin_hang_pid.txt"
        await registry.execute(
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
            await asyncio.sleep(0.03)
        plugin_hang_pid = int(pid_file2.read_text(encoding="utf-8").strip())
    finally:
        await cfg.plugin_manager.terminate_all()
    assert await _pid_is_dead(plugin_hang_pid, timeout=3.0)


# 测试硬超时强杀、容量淘汰（LRU 杀最旧进程）、原生 asyncio 取消语义与边界参数校验
async def test_sandbox_hard_timeout_eviction_cancel_and_error_edges(
    tmp_path: Path,
) -> None:
    # 1. 硬超时按进程组终止，状态为 timeout
    manager = SandboxProcessManager(max_executions=2)
    try:
        to_res = await manager.start_command(
            f'"{sys.executable}" -c "import time; time.sleep(30)"',
            cwd=tmp_path,
            yield_time_ms=5000,
            hard_timeout_s=0.2,
        )
        assert to_res.status == "timeout"
        assert to_res.finish_reason == "timeout"

        # 2. 容量上限 max_executions=2：启动第 3 个运行中任务自动按 LRU 淘汰并杀死第 1 个进程
        p1_file = tmp_path / "evict1.pid"
        r1 = await manager.start_command(
            f'"{sys.executable}" -c "import os, time; open({str(p1_file)!r}, \'w\').write(str(os.getpid())); time.sleep(60)"',
            cwd=tmp_path,
            yield_time_ms=100,
            hard_timeout_s=0.0,
        )
        assert r1.status == "running" and r1.execution_id is not None
        deadline = time.monotonic() + 3.0
        while not p1_file.exists() and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        evicted_pid = int(p1_file.read_text(encoding="utf-8").strip())

        r2_pid_file = tmp_path / "r2.pid"
        r2 = await manager.start_command(
            f'"{sys.executable}" -c "import os, time; open({str(r2_pid_file)!r}, \'w\').write(str(os.getpid())); time.sleep(60)"',
            cwd=tmp_path,
            yield_time_ms=50,
            hard_timeout_s=0.0,
        )
        assert r2.status == "running" and r2.execution_id is not None
        deadline = time.monotonic() + 3.0
        while not r2_pid_file.exists() and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        r2_pid = int(r2_pid_file.read_text(encoding="utf-8").strip())

        # 触发第 3 个任务，淘汰并杀死 r1
        r3 = await manager.start_command(
            f'"{sys.executable}" -c "print(\'EVICT_TRIGGER\')"',
            cwd=tmp_path,
            yield_time_ms=2000,
            hard_timeout_s=10.0,
        )
        assert r3.exit_code == 0
        assert await _pid_is_dead(evicted_pid, timeout=3.0)

        # 3. read_output 等待期收到 asyncio.CancelledError 立即退出且绝不杀死后台进程 r2
        read_task = asyncio.create_task(manager.read_output(r2.execution_id, wait_seconds=10.0))
        await asyncio.sleep(0.08)
        read_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await read_task
        # 验证 r2 仍在运行且句柄完好
        os.kill(r2_pid, 0)
        peek_r2 = await manager.read_output(r2.execution_id, wait_seconds=0.0)
        assert peek_r2.status == "running"

        # 4. 前台 start_command 等待期收到 CancelledError 会立即同步按组强杀进程树并重抛 CancelledError
        fg_pid_file = tmp_path / "fg_cancel.pid"
        fg_task = asyncio.create_task(
            manager.start_command(
                f'"{sys.executable}" -c "import os, time; open({str(fg_pid_file)!r}, \'w\').write(str(os.getpid())); time.sleep(60)"',
                cwd=tmp_path,
                yield_time_ms=5000,
                hard_timeout_s=30.0,
            )
        )
        deadline = time.monotonic() + 3.0
        while not fg_pid_file.exists() and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        fg_pid = int(fg_pid_file.read_text(encoding="utf-8").strip())
        t0 = time.monotonic()
        fg_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await fg_task
        assert time.monotonic() - t0 < 1.5
        assert await _pid_is_dead(fg_pid, timeout=3.0)
    finally:
        await manager.aclose()

    # 5. 工具层边界校验：非零退出码、非法 cwd、非法 execution_id、不存在的任务编号
    cfg, registry = _build_tools_registry(tmp_path / "edge_data")
    try:
        fail_res = await registry.execute(
            "run_command",
            json.dumps({"command": f'"{sys.executable}" -c "import sys; sys.exit(7)"'}),
        )
        assert fail_res.is_error is True
        assert fail_res.details is not None and fail_res.details.get("exit_code") == 7

        bad_cwd = await registry.execute(
            "run_command", json.dumps({"command": "pwd", "cwd": "/nonexistent_dir_xyz_999"})
        )
        assert bad_cwd.is_error is True and "工作目录不存在" in bad_cwd.content

        bad_stop = await registry.execute("stop_task", json.dumps({"execution_id": 99999}))
        assert bad_stop.is_error is True

        bad_id = await registry.execute("read_task_output", json.dumps({"execution_id": 0}))
        assert bad_id.is_error is True
    finally:
        await cfg.plugin_manager.terminate_all()


# 测试并发竞态与安全加固：_collect_result 原子终态不丢尾输出、已回收 PID 不触发 killpg、aclose/spawn 竞态不漏进程、并发 max_executions 不变量
async def test_sandbox_concurrency_races_pid_reuse_and_strict_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Blocker 1 回归：consume_new_output 返回后、_collect_result 判定前发生终态更新时不丢末尾输出且不返回退出码 None
    manager1 = SandboxProcessManager(max_executions=4)
    rec: shell_tools_mod._ExecutionRecord | None = None
    try:
        res_start = await manager1.start_command(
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

        # 精确复现消费后、_collect_result 读取终态前的竞态窗口
        def _racy_consume() -> tuple[str, shell_tools_mod.SandboxStatus, int | None, shell_tools_mod.SandboxFinishReason, float, bool]:
            out = orig_consume()
            if not injected["done"]:
                injected["done"] = True
                rec._buffer.extend(b"FINAL_RACE_CHUNK\n")
                rec._total_bytes_received += len(b"FINAL_RACE_CHUNK\n")
                rec.exit_code = 0
                rec.status = "completed"
                rec.finish_reason = "natural"
                rec.done_event.set()
            return out

        monkeypatch.setattr(rec, "consume_new_output", _racy_consume)
        mid = manager1._collect_result(rec)
        assert mid.status == "running" and mid.execution_id == exec_id
        assert exec_id in manager1._records

        monkeypatch.setattr(rec, "consume_new_output", orig_consume)
        final = await manager1.read_output(exec_id, wait_seconds=0.0)
        assert final.status == "completed" and final.exit_code == 0 and final.execution_id is None
        assert "FINAL_RACE_CHUNK" in final.output
        assert exec_id not in manager1._records
    finally:
        if rec is not None:
            await manager1._reap_record(rec, graceful_timeout=0.0)
        await manager1.aclose()

    # 2. Blocker 2a 回归：已自然退出且管道 EOF（returncode != None 且 pipe_eof）的进程绝不再调用 os.killpg，杜绝 PID 复用误杀
    manager2 = SandboxProcessManager(max_executions=4)
    try:
        fast = await manager2.start_command(
            f'"{sys.executable}" -c "import time; time.sleep(0.1); print(\'FAST_DONE\')"',
            cwd=tmp_path,
            yield_time_ms=0,
            hard_timeout_s=5.0,
        )
        assert fast.execution_id is not None
        rec2 = manager2._records[fast.execution_id]
        await asyncio.wait_for(rec2.done_event.wait(), timeout=5.0)
        assert rec2.proc.returncode == 0
        assert rec2.pipe_eof_event.is_set()
        killpg_calls: list[tuple[int, int]] = []
        real_killpg = os.killpg

        # 拦截对目标已回收 PID 的 killpg 调用以验证零误杀
        def _guarded_killpg(pgid: int, sig: int) -> None:
            killpg_calls.append((pgid, sig))
            real_killpg(pgid, sig)

        monkeypatch.setattr(shell_tools_mod.os, "killpg", _guarded_killpg)
        await _kill_process_group(rec2.proc, pipe_eof_event=rec2.pipe_eof_event, graceful_timeout=0.1)
        await _kill_process_group(rec2.proc, graceful_timeout=0.1)
        stop_res = await manager2.stop_execution(fast.execution_id)
        assert stop_res.status == "completed" and stop_res.exit_code == 0
        assert killpg_calls == []
    finally:
        monkeypatch.undo()
        await manager2.aclose()

    # 3. Blocker 2b 回归：create_subprocess_exec 后并发 aclose() 时立即强杀并排空子进程（零孤儿泄漏）
    manager3 = SandboxProcessManager(max_executions=4)
    real_spawn = shell_tools_mod.asyncio.create_subprocess_exec
    spawned_procs: list[asyncio.subprocess.Process] = []

    # 包装 create_subprocess_exec 在子进程创建后立即关闭 manager3，精确触发 start_command 与 aclose 的竞态窗口
    async def _close_after_spawn(*args: Any, **kwargs: Any) -> asyncio.subprocess.Process:
        proc = await real_spawn(*args, **kwargs)
        spawned_procs.append(proc)
        await manager3.aclose()
        return proc

    monkeypatch.setattr(shell_tools_mod.asyncio, "create_subprocess_exec", _close_after_spawn)
    try:
        with pytest.raises(RuntimeError, match="已关闭"):
            await manager3.start_command(
                f'"{sys.executable}" -c "import time; time.sleep(30)"',
                cwd=tmp_path,
                yield_time_ms=50,
            )
    finally:
        monkeypatch.undo()
    assert len(spawned_procs) == 1
    leaked_proc = spawned_procs[0]
    assert leaked_proc.returncode is not None
    assert await _pid_is_dead(int(leaked_proc.pid), timeout=3.0)

    # 4. Blocker 2c 回归：6 协程并发启动长任务严格满足 len(_records) <= max_executions=2 不变量
    manager4 = SandboxProcessManager(max_executions=2)
    pid_dir = tmp_path / "conc_pids"
    pid_dir.mkdir()

    # 并发启动受管长休眠子进程以压测原子容量淘汰
    async def _worker(idx: int) -> None:
        pfile = pid_dir / f"p{idx}.pid"
        await manager4.start_command(
            f'"{sys.executable}" -c "import os, time; open({str(pfile)!r}, \'w\').write(str(os.getpid())); time.sleep(30)"',
            cwd=tmp_path,
            yield_time_ms=20,
            hard_timeout_s=0.0,
        )

    try:
        await asyncio.gather(*(_worker(i) for i in range(6)))
        assert len(manager4._records) <= 2
    finally:
        await manager4.aclose()
    assert len(manager4._records) == 0
    for pfile in pid_dir.glob("*.pid"):
        assert await _pid_is_dead(int(pfile.read_text(encoding="utf-8").strip()), timeout=3.0)


# 测试显式缺失 sandbox_manager 报错、复数敏感环境变量与泛化 *_PROXY 脱敏、前台取消无 None 句柄、同步/异步回调抛异常韧性
async def test_sandbox_explicit_manager_error_env_scrubbing_formatting_and_callback_resilience(
    tmp_path: Path,
) -> None:
    # 1. Blocker 4：未注入 sandbox_manager 时沙箱工具显式返回错误（无隐式全局单例兜底）
    assert (await run_command("echo hi", sandbox_manager=None)).is_error is True
    assert (await read_task_output(1, sandbox_manager=None)).is_error is True
    assert (await stop_task(1, sandbox_manager=None)).is_error is True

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

    # 4. Nit 3：on_task_complete 回调抛异常（同步与异步）绝不拖垮回收协程与 ToolsPlugin
    raised_in_mgr = asyncio.Event()

    # 模拟抛异常的底层同步后台完成回调以验证回收协程韧性
    def _boom_mgr(_payload: dict[str, object]) -> None:
        raised_in_mgr.set()
        raise RuntimeError("callback boom")

    mgr = SandboxProcessManager(max_executions=2)
    try:
        r_bg = await mgr.start_command(
            f'"{sys.executable}" -c "import time; time.sleep(0.08); print(\'BOOM_OK\')"',
            cwd=tmp_path,
            yield_time_ms=10,
            hard_timeout_s=5.0,
            run_in_background=True,
            on_complete=_boom_mgr,
        )
        assert r_bg.execution_id is not None
        await asyncio.wait_for(raised_in_mgr.wait(), timeout=5.0)
        done_res = await mgr.read_output(r_bg.execution_id, wait_seconds=2.0)
        assert done_res.status == "completed" and done_res.exit_code == 0
    finally:
        await mgr.aclose()

    raised_in_plugin = asyncio.Event()

    # 模拟抛异常的异步后台完成回调以验证安全分发
    async def _boom_async_plugin(_payload: dict[str, object]) -> None:
        raised_in_plugin.set()
        raise RuntimeError("async notifier boom")

    cfg, registry = _build_tools_registry(tmp_path / "cb_data", on_task_complete=_boom_async_plugin)
    try:
        bg_res = await registry.execute(
            "run_command",
            json.dumps(
                {
                    "command": f'"{sys.executable}" -c "import time; time.sleep(0.08); print(\'PLUGIN_CB_OK\')"',
                    "run_in_background": True,
                    "yield_time_ms": 10,
                }
            ),
        )
        assert bg_res.is_error is False and bg_res.details is not None
        await asyncio.wait_for(raised_in_plugin.wait(), timeout=5.0)
        exec_id = bg_res.details["execution_id"]
        final_tool = await registry.execute(
            "read_task_output",
            json.dumps({"execution_id": exec_id, "wait_seconds": 2.0}),
        )
        assert final_tool.is_error is False and "退出码：0" in final_tool.content
    finally:
        await cfg.plugin_manager.terminate_all()


# 回归测试：单轨沙箱 run_command 静态工具声明零“白名单/双模”暗示、系统提示词与记忆整理器禁止自限固化
async def test_sandbox_single_mode_tool_description_and_anti_stale_self_limitation_prompts(
    tmp_path: Path,
) -> None:
    import inspect

    from personal_assistant.assistant.consolidator import CONSOLIDATION_SYSTEM_PROMPT
    from personal_assistant.assistant.memory import MemoryStore
    from personal_assistant.assistant.prompts import format_system_prompt

    # 1. 单轨沙箱模式下 run_command 声明不得出现“白名单/host-readonly/MY_HELPER_SANDBOX_SHELL”，且明确声明完整 bash 能力
    sb_cfg, sb_registry = _build_tools_registry(tmp_path / "sb_data")
    try:
        sb_schema = next(s for s in sb_registry.schemas() if s.name == "run_command")
        for forbidden in ("白名单", "host-readonly", "MY_HELPER_SANDBOX_SHELL"):
            assert forbidden not in sb_schema.description
            assert all(forbidden not in desc for desc in sb_schema.parameters.values())
        assert "完整 bash" in sb_schema.description
        assert sb_registry.display_label("run_command") == "执行沙箱命令"

        built_tools = sb_cfg.plugin_manager.build_tools()
        sb_tool = next(t for t in built_tools if t.name == "run_command")
        assert sb_tool.label == "执行沙箱命令"
        assert sb_tool.param_enums.get("run_in_background") == ("true", "false")
        assert sb_tool.prepare_arguments is not None
        assert "config_path" not in inspect.signature(run_command).parameters
    finally:
        await sb_cfg.plugin_manager.terminate_all()

    # 2. 系统提示词使用【可用工具】而非【可用白名单工具】，并强调当前运行环境优先于旧记忆自限描述
    mem = MemoryStore(tmp_path / "mem_data")
    prompt = format_system_prompt(mem, tool_names=["run_command"], runtime_identity="- 执行模式：docker-sandbox")
    assert "【可用工具】" in prompt
    assert "【可用白名单工具】" not in prompt
    assert "以当前环境为准" in prompt

    # 3. 后台记忆整理提示词明确禁止固化助手自限/命令白名单，并指示 op=remove 清理过时条目
    assert "严禁把助手自身当前的权限限制" in CONSOLIDATION_SYSTEM_PROMPT
    assert "op=remove" in CONSOLIDATION_SYSTEM_PROMPT


# 测试从 tools.json 的 enabled_tools 移除 run_command 后，沙箱命令工具立即彻底关闭
async def test_sandbox_plugin_disabled_when_removed_from_enabled_tools(tmp_path: Path) -> None:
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
    cfg = ToolsConfig.load(cfg_file, project_root=REPO_ROOT)
    try:
        registry = cfg.build_registry()
        assert "run_command" not in registry.names
        disabled_res = await registry.execute("run_command", '{"command": "pwd"}')
        assert disabled_res.is_error is True and "不在白名单中" in disabled_res.content
    finally:
        await cfg.plugin_manager.terminate_all()


# 测试单轨沙箱 run_command 超长输出走 Head+Tail TOAST 卸载：主输出保头尾、中间可按行回读、短输出零落盘
async def test_sandbox_offloads_long_output_with_head_tail_preview(tmp_path: Path) -> None:
    import re

    from personal_assistant.assistant.memory import MemoryStore

    data_root = tmp_path / "data"
    ws_dir = data_root / "workspace"
    offload_dir = ws_dir / "tool_outputs"
    ws_dir.mkdir(parents=True)

    log_lines = ["=== test session starts ===", "collecting ... collected 80 items"]
    log_lines.extend(f"trace detail line {idx:03d}: intermediate assertion context_{idx}" for idx in range(1, 55))
    log_lines.append("FAILED tests/test_core.py::test_edge_case - AssertionError: mismatch")
    log_lines.append("=== 1 failed, 79 passed in 1.42s ===")
    (ws_dir / "pytest_out.txt").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    (ws_dir / "tiny.txt").write_text("ok\n", encoding="utf-8")

    manager = SandboxProcessManager(max_executions=4)
    try:
        res_out = await run_command(
            "cat pytest_out.txt",
            data_root=data_root,
            offload_dir=offload_dir,
            shell_config={"max_output_bytes": 520},
            sandbox_manager=manager,
        )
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

        memory = MemoryStore(data_root)
        middle = memory.read_markdown(
            path_match.group(1),
            start_line=int(omit_match.group(1)),
            end_line=int(omit_match.group(2)),
        )
        assert "trace detail line 025" in middle

        short_dir = tmp_path / "short_out"
        tiny_out = await run_command(
            "cat tiny.txt",
            data_root=data_root,
            offload_dir=short_dir,
            shell_config={"max_output_bytes": 4096},
            sandbox_manager=manager,
        )
        assert tiny_out.is_error is False and tiny_out.content == "退出码：0\nok"
        assert not short_dir.exists()
    finally:
        await manager.aclose()


# 测试 _ThrottledUtf8Emitter 逐字节中文/emoji 无乱码拼接、解绑防残留、Pipe A fail-open 与前台取消杀父+孙进程组
async def test_sandbox_utf8_emitter_fail_open_and_fg_cancel_grandchild_killpg(tmp_path: Path) -> None:
    # 1. 增量 UTF-8 发射器逐字节喂入多字节中文与 emoji，绝不产生 U+FFFD，detach 后零残留回调
    emitter_chunks: list[tuple[str, str]] = []

    # 收集发射器推送片段
    def _collect(chunk: str, *, stream: str = "stdout") -> None:
        emitter_chunks.append((stream, chunk))

    emitter = _ThrottledUtf8Emitter(_collect, stream="stdout", interval_s=0.0)
    raw_cjk = "中文实时流测试🚀".encode("utf-8")
    for idx in range(len(raw_cjk)):
        emitter.feed(raw_cjk[idx : idx + 1])
    emitter.flush(final=True)
    joined_cjk = "".join(text for _, text in emitter_chunks)
    assert joined_cjk == "中文实时流测试🚀"
    assert "\ufffd" not in joined_cjk
    emitter.detach()
    before_detach_len = len(emitter_chunks)
    emitter.feed("解绑后不可见".encode("utf-8"))
    emitter.flush(final=True)
    assert len(emitter_chunks) == before_detach_len

    # 2. 节流窗口延迟冲刷 + 真实子进程多字节中文合并流 + Pipe A fail-open 异常隔离
    throttled_chunks: list[str] = []

    # 记录节流推送片段
    def _collect_throttled(chunk: str, *, stream: str = "stdout") -> None:
        del stream
        throttled_chunks.append(chunk)

    throttled = _ThrottledUtf8Emitter(_collect_throttled, stream="stdout", interval_s=0.05)
    throttled.feed(b"first-")
    throttled.feed(b"second")
    await asyncio.sleep(0.08)
    throttled.detach()
    assert "".join(throttled_chunks) == "first-second"

    manager = SandboxProcessManager(max_executions=4)
    try:
        received: list[tuple[str, str]] = []

        # 记录真实沙箱子进程推送的实时块
        def _on_update(chunk: str, *, stream: str = "stdout") -> None:
            received.append((stream, chunk))

        res_live = await manager.start_command(
            'printf "你好世界\\n"; printf "告警流\\n" >&2',
            cwd=tmp_path,
            yield_time_ms=5000,
            hard_timeout_s=5.0,
            on_update=_on_update,
        )
        assert res_live.exit_code == 0
        live_joined = "".join(text for _, text in received)
        assert "你好世界" in live_joined and "告警流" in live_joined
        assert "\ufffd" not in live_joined

        # Pipe A fail-open：on_update 抛异常绝不破坏命令执行与输出采集
        def _boom_update(_chunk: str, *, stream: str = "stdout") -> None:
            del stream
            raise RuntimeError("ui callback boom")

        res_fail_open = await manager.start_command(
            "echo FAIL_OPEN_OK",
            cwd=tmp_path,
            yield_time_ms=5000,
            hard_timeout_s=5.0,
            on_update=_boom_update,
        )
        assert res_fail_open.exit_code == 0 and "FAIL_OPEN_OK" in res_fail_open.output

        # 3. 前台 start_command 遭遇 CancelledError 立即同步强杀父进程与孙子进程（零孤儿）
        pid_file = tmp_path / "cancel_pids.txt"
        spawn_cmd = f'sleep 60 & printf "%s %s\\n" $$ $! > {shlex.quote(str(pid_file))}; wait'
        task = asyncio.create_task(
            manager.start_command(spawn_cmd, cwd=tmp_path, yield_time_ms=5000, hard_timeout_s=15.0)
        )
        deadline = time.monotonic() + 3.0
        while (not pid_file.exists() or len(pid_file.read_text(encoding="utf-8").strip().split()) < 2) and time.monotonic() < deadline:
            await asyncio.sleep(0.03)
        assert pid_file.is_file()
        parent_pid, child_pid = (int(x) for x in pid_file.read_text(encoding="utf-8").strip().split())

        t0 = time.monotonic()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert (time.monotonic() - t0) < 1.5
        assert await _pid_is_dead(parent_pid, timeout=3.0), f"父进程未随 CancelledError 退出：{parent_pid}"
        assert await _pid_is_dead(child_pid, timeout=3.0), f"孙子进程未随 CancelledError 按进程组退出：{child_pid}"
    finally:
        await manager.aclose()
