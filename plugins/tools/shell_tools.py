"""Docker 容器沙箱完整 Shell 与后台进程组插件（纯原生 asyncio.create_subprocess_exec + ToolUpdate 实时流）。"""
from __future__ import annotations

import asyncio
import codecs
import inspect
import os
import re
import shutil
import signal
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from personal_assistant.agent.tools import ToolExecutionResult, ToolUpdateCallback, ToolUpdateStream, tool
from personal_assistant.shared.output_truncation import truncate_or_offload
from personal_assistant.shared.primitives import (
    REPO_ROOT,
    require_non_negative_float,
)


_LIVE_UPDATE_INTERVAL_S = 0.2
_LIVE_UPDATE_MAX_CHUNK_CHARS = 4096


# 增量 UTF-8 节流实时进度发射器（Pipe A fail-open）：无损拼接跨块中文多字节、~200ms 节流合并并在结束/转后台时确定性解绑
class _ThrottledUtf8Emitter:
    # 初始化增量解码器、节流窗口与可解绑回调句柄
    def __init__(
        self,
        callback: ToolUpdateCallback | None,
        *,
        stream: ToolUpdateStream = "stdout",
        interval_s: float = _LIVE_UPDATE_INTERVAL_S,
        max_chunk_chars: int = _LIVE_UPDATE_MAX_CHUNK_CHARS,
    ) -> None:
        self._callback: ToolUpdateCallback | None = callback
        self._stream: ToolUpdateStream = stream
        self._interval_s = max(0.0, float(interval_s))
        self._max_chunk_chars = max(64, int(max_chunk_chars))
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._pending: list[str] = []
        self._pending_chars = 0
        self._last_emit_at = 0.0
        self._flush_handle: asyncio.TimerHandle | None = None

    # 取消挂起的延迟冲刷定时器
    def _cancel_flush_timer(self) -> None:
        if self._flush_handle is not None:
            self._flush_handle.cancel()
            self._flush_handle = None

    # 按单块上限切片推送缓冲文本（Pipe A fail-open：吞掉回调普通异常，绝不中断子进程管道读取）
    def _emit_pending(self, now: float) -> None:
        self._cancel_flush_timer()
        cb = self._callback
        if cb is None or not self._pending:
            self._pending.clear()
            self._pending_chars = 0
            return
        combined = "".join(self._pending)
        self._pending.clear()
        self._pending_chars = 0
        self._last_emit_at = now
        for start in range(0, len(combined), self._max_chunk_chars):
            part = combined[start : start + self._max_chunk_chars]
            if not part:
                continue
            try:
                cb(part, stream=self._stream)
            except Exception:
                return

    # 喂入管道原始字节块：经增量 UTF-8 解码后按节流窗口立即推送或挂起短定时冲刷
    def feed(self, data: bytes) -> None:
        if self._callback is None or not data:
            return
        text = self._decoder.decode(data, final=False)
        if not text:
            return
        self._pending.append(text)
        self._pending_chars += len(text)
        now = time.monotonic()
        if (
            self._last_emit_at == 0.0
            or (now - self._last_emit_at) >= self._interval_s
            or self._pending_chars >= self._max_chunk_chars
        ):
            self._emit_pending(now)
        elif self._flush_handle is None:
            delay = max(0.01, self._interval_s - (now - self._last_emit_at))
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                self._emit_pending(now)
            else:
                self._flush_handle = loop.call_later(delay, self.flush)

    # 冲刷缓冲中的未发片段；final=True 时额外吐出不完整 UTF-8 尾字节替代符
    def flush(self, *, final: bool = False) -> None:
        self._cancel_flush_timer()
        if self._callback is None:
            self._pending.clear()
            self._pending_chars = 0
            return
        if final:
            tail = self._decoder.decode(b"", final=True)
            if tail:
                self._pending.append(tail)
                self._pending_chars += len(tail)
        if self._pending:
            self._emit_pending(time.monotonic())

    # 永久解绑实时回调并清理挂起定时器（用于任务完成、取消或移交后台 execution_id 后杜绝滞后事件）
    def detach(self) -> None:
        self._cancel_flush_timer()
        self._callback = None
        self._pending.clear()
        self._pending_chars = 0


# 同步向子进程组发信号：仅在主进程未回收或管道未 EOF（后代仍钉住 PGID）时调用 os.killpg，彻底杜绝 PID 复用误杀
def _signal_process_group_sync(
    proc: asyncio.subprocess.Process,
    sig: int,
    *,
    pipe_eof: bool,
) -> bool:
    if proc.returncode is not None and pipe_eof:
        return False
    try:
        os.killpg(proc.pid, sig)
        return True
    except ProcessLookupError:
        return False
    except OSError:
        if proc.returncode is None:
            try:
                if sig == signal.SIGTERM:
                    proc.terminate()
                else:
                    proc.kill()
                return True
            except OSError:
                return False
        return False


# 异步按进程组终止子进程树：支持可选优雅 SIGTERM 窗口，严格以 (returncode is None or not pipe_eof) 防 PID 复用误杀
async def _kill_process_group(
    proc: asyncio.subprocess.Process,
    *,
    pipe_eof_event: asyncio.Event | None = None,
    graceful_timeout: float = 0.0,
) -> None:
    is_eof = True if pipe_eof_event is None else pipe_eof_event.is_set()
    if proc.returncode is not None and is_eof:
        return
    try:
        if graceful_timeout > 0.0:
            _signal_process_group_sync(proc, signal.SIGTERM, pipe_eof=is_eof)
            try:
                async with asyncio.timeout(graceful_timeout):
                    if pipe_eof_event is not None:
                        await pipe_eof_event.wait()
                    if proc.returncode is None:
                        await proc.wait()
            except TimeoutError:
                pass
    except BaseException:
        is_eof = True if pipe_eof_event is None else pipe_eof_event.is_set()
        _signal_process_group_sync(proc, signal.SIGKILL, pipe_eof=is_eof)
        raise
    is_eof = True if pipe_eof_event is None else pipe_eof_event.is_set()
    if proc.returncode is not None and is_eof:
        return
    _signal_process_group_sync(proc, signal.SIGKILL, pipe_eof=is_eof)
    try:
        async with asyncio.timeout(2.0):
            if pipe_eof_event is not None and not pipe_eof_event.is_set():
                await pipe_eof_event.wait()
            await proc.wait()
    except TimeoutError:
        pass


DEFAULT_SANDBOX_FOREGROUND_TIMEOUT_S = 60.0
DEFAULT_SANDBOX_YIELD_MS = 5000
DEFAULT_SANDBOX_BG_YIELD_MS = 250
MAX_SANDBOX_YIELD_MS = 30_000
DEFAULT_SANDBOX_READ_WAIT_S = 5.0
MAX_SANDBOX_READ_WAIT_S = 60.0
DEFAULT_SANDBOX_MAX_EXECUTIONS = 12
DEFAULT_SANDBOX_BUFFER_BYTES = 512 * 1024
_SECRET_ENV_KEY_RE = re.compile(
    r"(?:^|_)(?:API_?KEYS?|SECRETS?|TOKENS?|PASSWORDS?|PASSWD|PRIVATE_KEYS?|CREDENTIALS?|AUTH)(?:$|_)",
    re.IGNORECASE,
)
SandboxStatus = Literal["running", "completed", "failed", "timeout", "stopped"]
SandboxFinishReason = Literal["", "natural", "timeout", "stopped", "shutdown", "evicted"]
TaskCompleteCallback = Callable[[dict[str, object]], None | Awaitable[None]]


# 沙箱统一执行协议结构化返回结果（覆盖短命令终态、长命令 execution_id 句柄与终止结果）
@dataclass(frozen=True)
class SandboxExecutionResult:
    execution_id: int | None
    status: SandboxStatus
    exit_code: int | None
    output: str
    duration_ms: float
    finish_reason: SandboxFinishReason = ""


# 构造沙箱子进程环境：剥离敏感凭据与含密码代理环境变量，设置非交互终端默认值
def _build_sandbox_env(base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    source = os.environ if base_env is None else base_env
    cleaned: dict[str, str] = {}
    for key, val in source.items():
        upper = key.upper()
        if upper == "TELEGRAM_PROXY":
            continue
        if _SECRET_ENV_KEY_RE.search(upper):
            continue
        if (upper == "PROXY" or upper.endswith("_PROXY")) and "@" in val:
            continue
        cleaned[key] = val
    cleaned["NO_COLOR"] = "1"
    cleaned["TERM"] = "dumb"
    cleaned["PAGER"] = "cat"
    cleaned["GIT_PAGER"] = "cat"
    cleaned["GIT_TERMINAL_PROMPT"] = "0"
    cleaned["PYTHONUNBUFFERED"] = "1"
    cleaned.setdefault("LANG", "C.UTF-8")
    cleaned.setdefault("LC_ALL", "C.UTF-8")
    return cleaned


# 解析沙箱默认 Shell 执行 argv（优先 /bin/bash -lc，缺失时回退 /bin/sh -c）
def _resolve_sandbox_shell_argv(command: str) -> tuple[str, ...]:
    bash_path = "/bin/bash" if Path("/bin/bash").is_file() else shutil.which("bash")
    if bash_path:
        return (bash_path, "-lc", command)
    sh_path = "/bin/sh" if Path("/bin/sh").is_file() else (shutil.which("sh") or "/bin/sh")
    return (sh_path, "-c", command)


# 解析沙箱命令工作目录：默认落于 data_root/workspace，支持相对或绝对 cwd 覆盖并校验目录存在
def _resolve_sandbox_cwd(
    cwd: str | None,
    *,
    data_root: Path | None,
    offload_dir: Path | None,
    project_root: Path,
) -> Path:
    if data_root is not None:
        default_dir = data_root.resolve() / "workspace"
        default_dir.mkdir(parents=True, exist_ok=True)
    elif offload_dir is not None:
        default_dir = offload_dir.resolve().parent
        default_dir.mkdir(parents=True, exist_ok=True)
    else:
        default_dir = project_root.resolve()
    if cwd is None or not cwd.strip():
        return default_dir
    raw = Path(cwd.strip()).expanduser()
    resolved = raw.resolve() if raw.is_absolute() else (default_dir / raw).resolve()
    if not resolved.is_dir():
        raise ValueError(f"工作目录不存在或不是目录：{cwd}")
    return resolved


# 单个受管异步沙箱进程执行记录：零线程无锁维护有界环形缓冲、增量读游标、实时流发射器与事件循环超时句柄
class _ExecutionRecord:
    # 初始化异步进程记录、asyncio 同步原语与可选前台实时输出发射器
    def __init__(
        self,
        *,
        execution_id: int,
        command: str,
        cwd: str,
        proc: asyncio.subprocess.Process,
        run_in_background: bool,
        max_buffer_bytes: int,
        on_complete: TaskCompleteCallback | None,
        on_update: ToolUpdateCallback | None = None,
    ) -> None:
        self.execution_id = execution_id
        self.command = command
        self.cwd = cwd
        self.proc = proc
        self.run_in_background = run_in_background
        self.on_complete = on_complete
        self._max_buffer_bytes = max(64, max_buffer_bytes)
        self.started_at = time.monotonic()
        self.last_accessed = self.started_at
        self._update_cond = asyncio.Condition()
        self._buffer = bytearray()
        self._buffer_start_offset = 0
        self._total_bytes_received = 0
        self._read_offset = 0
        self.status: SandboxStatus = "running"
        self.exit_code: int | None = None
        self.finish_reason: SandboxFinishReason = ""
        self.finished_at: float | None = None
        self.done_event = asyncio.Event()
        self.pipe_eof_event = asyncio.Event()
        self.timeout_handle: asyncio.TimerHandle | None = None
        self.timeout_kill_task: asyncio.Task[None] | None = None
        self.pump_task: asyncio.Task[None] | None = None
        self._live_emitter: _ThrottledUtf8Emitter | None = (
            _ThrottledUtf8Emitter(on_update, stream="stdout") if on_update is not None else None
        )

    # 取消挂起的事件循环超时回调句柄
    def cancel_timeout(self) -> None:
        if self.timeout_handle is not None:
            self.timeout_handle.cancel()
            self.timeout_handle = None

    # 解绑前台实时 ToolUpdate 发射器（支持移交后台前先冲刷前台窗口已收字节，解绑后零滞后回调）
    def detach_live_callback(self, *, flush: bool = False, final: bool = False) -> None:
        emitter = self._live_emitter
        if emitter is None:
            return
        if flush:
            emitter.flush(final=final)
        emitter.detach()
        self._live_emitter = None

    # 追加新到达的输出字节并按有界上限滚动裁掉最旧头部，同时喂给前台实时流并唤醒等待协程
    async def append_bytes(self, data: bytes) -> None:
        if not data:
            return
        async with self._update_cond:
            self._buffer.extend(data)
            self._total_bytes_received += len(data)
            overflow = len(self._buffer) - self._max_buffer_bytes
            if overflow > 0:
                del self._buffer[:overflow]
                self._buffer_start_offset += overflow
            if self._live_emitter is not None:
                self._live_emitter.feed(data)
            self._update_cond.notify_all()

    # 标记外部触发的终止原因（仅在尚未记录原因时生效，防止退出协程覆盖 timeout/stopped 标记）
    def mark_finish_reason(self, reason: SandboxFinishReason) -> bool:
        if self.done_event.is_set() or self.finish_reason:
            return False
        self.finish_reason = reason
        return True

    # 在子进程退出且管道读尽后收敛终态、取消定时器、冲刷并解绑实时流并唤醒全部等待协程
    async def mark_finished(self, exit_code: int) -> dict[str, object]:
        self.cancel_timeout()
        self.detach_live_callback(flush=True, final=True)
        async with self._update_cond:
            self.exit_code = exit_code
            self.finished_at = time.monotonic()
            if not self.finish_reason:
                self.finish_reason = "natural"
            if self.finish_reason == "timeout":
                self.status = "timeout"
            elif self.finish_reason in {"stopped", "shutdown", "evicted"}:
                self.status = "stopped"
            else:
                self.status = "completed" if exit_code == 0 else "failed"
            tail_bytes = bytes(self._buffer[-2048:])
            duration_ms = round((self.finished_at - self.started_at) * 1000.0, 1)
            payload: dict[str, object] = {
                "execution_id": self.execution_id,
                "command": self.command,
                "cwd": self.cwd,
                "status": self.status,
                "exit_code": exit_code,
                "finish_reason": self.finish_reason,
                "duration_ms": duration_ms,
                "output_tail": tail_bytes.decode("utf-8", errors="replace").strip(),
            }
            self.done_event.set()
            self._update_cond.notify_all()
        return payload

    # 异步等待新输出到达或进程退出（最多等待 wait_seconds 秒；绝不吞掉 CancelledError）
    async def wait_for_update(
        self,
        wait_seconds: float,
        *,
        wait_until_exit: bool = False,
    ) -> None:
        if wait_seconds <= 0.0:
            return
        if self.done_event.is_set():
            return
        if not wait_until_exit and self._total_bytes_received > self._read_offset:
            return
        try:
            async with asyncio.timeout(wait_seconds):
                async with self._update_cond:
                    await self._update_cond.wait_for(
                        lambda: self.done_event.is_set()
                        or (not wait_until_exit and self._total_bytes_received > self._read_offset)
                    )
        except TimeoutError:
            return

    # 同步原子消费自上次读取以来的新增字节并同帧采样终态标志（单线程事件循环天然无锁防竞态）
    def consume_new_output(self) -> tuple[str, SandboxStatus, int | None, SandboxFinishReason, float, bool]:
        omitted = max(0, self._buffer_start_offset - self._read_offset)
        rel_start = max(0, self._read_offset - self._buffer_start_offset)
        raw = bytes(self._buffer[rel_start:])
        self._read_offset = self._total_bytes_received
        self.last_accessed = time.monotonic()
        end_ts = self.finished_at if self.finished_at is not None else self.last_accessed
        duration_ms = round((end_ts - self.started_at) * 1000.0, 1)
        status = self.status
        exit_code = self.exit_code
        reason = self.finish_reason
        is_finished = self.done_event.is_set()
        text = raw.decode("utf-8", errors="replace")
        if omitted > 0:
            prefix = f"[输出缓冲区溢出，已省略 {omitted} 字节较早输出]\n"
            text = prefix + text
        return text, status, exit_code, reason, duration_ms, is_finished


# 纯异步沙箱统一进程管理器（零线程零锁，大幅节省 Docker pids_limit）：进程组隔离、实时流、增量游标与优雅停机
class SandboxProcessManager:
    # 初始化最大并发/驻留执行数与单任务内存缓冲上限
    def __init__(
        self,
        *,
        max_executions: int = DEFAULT_SANDBOX_MAX_EXECUTIONS,
        max_buffer_bytes: int = DEFAULT_SANDBOX_BUFFER_BYTES,
    ) -> None:
        self._max_executions = max(1, int(max_executions))
        self._max_buffer_bytes = max(64, int(max_buffer_bytes))
        self._records: dict[int, _ExecutionRecord] = {}
        self._next_id = 1
        self._closed = False

    # 异步流式读取子进程合并输出管道直至真实 EOF，回收退出码并在后台任务结束时触发同步/异步完成回调
    async def _pump_and_reap(self, rec: _ExecutionRecord) -> None:
        stream = rec.proc.stdout
        try:
            if stream is not None:
                while True:
                    chunk = await stream.read(8192)
                    if not chunk:
                        break
                    await rec.append_bytes(chunk)
        finally:
            rec.pipe_eof_event.set()
        try:
            code = await rec.proc.wait()
        except OSError:
            code = -1
        if rec.timeout_kill_task is not None and not rec.timeout_kill_task.done():
            rec.timeout_kill_task.cancel()
            await asyncio.gather(rec.timeout_kill_task, return_exceptions=True)
        payload = await rec.mark_finished(code)
        if (
            rec.run_in_background
            and rec.on_complete is not None
            and payload.get("finish_reason") != "shutdown"
        ):
            try:
                cb_res = rec.on_complete(payload)
                if inspect.isawaitable(cb_res):
                    await cb_res
            except Exception:
                pass

    # 硬超时事件循环回调：标记 timeout 原因并异步整组回收目标进程树
    def _on_hard_timeout(self, rec: _ExecutionRecord) -> None:
        rec.timeout_handle = None
        if rec.mark_finish_reason("timeout"):
            rec.timeout_kill_task = asyncio.create_task(
                _kill_process_group(
                    rec.proc,
                    pipe_eof_event=rec.pipe_eof_event,
                    graceful_timeout=0.2,
                )
            )

    # 安全回收单条被淘汰或中途关闭的记录（取消定时器、按组强杀并有界等待 pump_task 退出）
    async def _reap_record(self, rec: _ExecutionRecord, *, graceful_timeout: float = 0.15) -> None:
        rec.cancel_timeout()
        rec.detach_live_callback(flush=False)
        await _kill_process_group(
            rec.proc,
            pipe_eof_event=rec.pipe_eof_event,
            graceful_timeout=graceful_timeout,
        )
        if rec.timeout_kill_task is not None and not rec.timeout_kill_task.done():
            rec.timeout_kill_task.cancel()
            await asyncio.gather(rec.timeout_kill_task, return_exceptions=True)
        if rec.pump_task is not None and not rec.pump_task.done():
            try:
                await asyncio.wait_for(asyncio.shield(rec.pump_task), timeout=1.5)
            except BaseException:
                pass

    # 启动一条异步沙箱命令：原子完成容量淘汰、超时句柄/读协程挂载与入表，前台窗口推送 ToolUpdate，转后台时自动解绑
    async def start_command(
        self,
        command: str,
        *,
        cwd: Path,
        yield_time_ms: int = DEFAULT_SANDBOX_YIELD_MS,
        hard_timeout_s: float = DEFAULT_SANDBOX_FOREGROUND_TIMEOUT_S,
        run_in_background: bool = False,
        on_complete: TaskCompleteCallback | None = None,
        on_update: ToolUpdateCallback | None = None,
    ) -> SandboxExecutionResult:
        if not isinstance(command, str) or not command.strip() or "\x00" in command:
            raise ValueError("command 必须是非空有效命令且不能包含 NUL。")
        if self._closed:
            raise RuntimeError("沙箱进程管理器已关闭，无法启动新命令。")

        argv = _resolve_sandbox_shell_argv(command)
        env = _build_sandbox_env()
        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=cwd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )

        # 若并发 aclose() 在 create_subprocess_exec 挂起期间已发生，立即按组强杀并排空管道防 FD 与孤儿泄漏
        if self._closed:
            _signal_process_group_sync(proc, signal.SIGKILL, pipe_eof=False)
            if proc.stdout is not None:
                try:
                    async with asyncio.timeout(1.0):
                        await proc.stdout.read()
                except (OSError, TimeoutError):
                    pass
            try:
                async with asyncio.timeout(1.0):
                    await proc.wait()
            except TimeoutError:
                pass
            raise RuntimeError("沙箱进程管理器已关闭，无法启动新命令。")

        # 同步无 await 段内完成入表与 LRU 容量淘汰，严格保证 len(self._records) <= self._max_executions 不变量
        exec_id = self._next_id
        self._next_id += 1
        rec = _ExecutionRecord(
            execution_id=exec_id,
            command=command,
            cwd=str(cwd),
            proc=proc,
            run_in_background=run_in_background,
            max_buffer_bytes=self._max_buffer_bytes,
            on_complete=on_complete,
            on_update=on_update,
        )
        loop = asyncio.get_running_loop()
        if hard_timeout_s > 0.0:
            rec.timeout_handle = loop.call_later(hard_timeout_s, self._on_hard_timeout, rec)
        rec.pump_task = asyncio.create_task(self._pump_and_reap(rec))

        evicted_running: list[_ExecutionRecord] = []
        while len(self._records) >= self._max_executions:
            finished = [r for r in self._records.values() if r.done_event.is_set()]
            if finished:
                oldest = min(finished, key=lambda r: r.last_accessed)
                self._records.pop(oldest.execution_id, None)
            else:
                oldest_running = min(self._records.values(), key=lambda r: r.last_accessed)
                victim = self._records.pop(oldest_running.execution_id, None)
                if victim is not None:
                    evicted_running.append(victim)
        self._records[exec_id] = rec

        clamped_ms = max(0, min(int(yield_time_ms), MAX_SANDBOX_YIELD_MS))
        try:
            for victim in evicted_running:
                victim.mark_finish_reason("evicted")
                await self._reap_record(victim, graceful_timeout=0.15)
            await rec.wait_for_update(clamped_ms / 1000.0, wait_until_exit=True)
        except BaseException:
            # 遇 CancelledError：同步解绑实时流；前台任务与未回收被淘汰任务先同步强杀进程组，再统一有界 shield 回收并原样重抛
            rec.detach_live_callback(flush=False)
            pumps_to_wait: list[asyncio.Task[None]] = []
            for victim in evicted_running:
                victim.cancel_timeout()
                victim.detach_live_callback(flush=False)
                _signal_process_group_sync(
                    victim.proc,
                    signal.SIGKILL,
                    pipe_eof=victim.pipe_eof_event.is_set(),
                )
                if victim.pump_task is not None and not victim.pump_task.done():
                    pumps_to_wait.append(victim.pump_task)
            if not run_in_background and not rec.done_event.is_set():
                rec.mark_finish_reason("stopped")
                rec.cancel_timeout()
                _signal_process_group_sync(
                    rec.proc,
                    signal.SIGKILL,
                    pipe_eof=rec.pipe_eof_event.is_set(),
                )
                self._records.pop(rec.execution_id, None)
                if rec.pump_task is not None and not rec.pump_task.done():
                    pumps_to_wait.append(rec.pump_task)
            if pumps_to_wait:
                try:
                    await asyncio.wait_for(
                        asyncio.shield(asyncio.gather(*pumps_to_wait, return_exceptions=True)),
                        timeout=1.0,
                    )
                except BaseException:
                    pass
            raise
        finally:
            # 离开前台窗口（自然完成或转入后台 execution_id）时冲刷前台缓存并彻底解绑 ToolUpdate 回调
            rec.detach_live_callback(flush=True, final=rec.done_event.is_set())

        return self._collect_result(rec)

    # 统一消费单条任务的新增输出：严格依据同帧采样的 is_finished 决定出表与终态，杜绝末尾丢字节
    def _collect_result(self, rec: _ExecutionRecord) -> SandboxExecutionResult:
        output, status, exit_code, reason, duration_ms, is_finished = rec.consume_new_output()
        if is_finished:
            self._records.pop(rec.execution_id, None)
            return SandboxExecutionResult(
                execution_id=None,
                status=status,
                exit_code=exit_code,
                output=output,
                duration_ms=duration_ms,
                finish_reason=reason,
            )
        return SandboxExecutionResult(
            execution_id=rec.execution_id,
            status="running",
            exit_code=None,
            output=output,
            duration_ms=duration_ms,
            finish_reason="",
        )

    # 增量读取指定 execution_id 的新增输出：有新数据立即返回，否则最多等待 wait_seconds 秒（取消等待绝不杀后台进程）
    async def read_output(
        self,
        execution_id: int,
        *,
        wait_seconds: float = DEFAULT_SANDBOX_READ_WAIT_S,
    ) -> SandboxExecutionResult:
        rec = self._records.get(execution_id)
        if rec is None:
            raise KeyError(f"未找到 execution_id={execution_id} 对应的运行任务。")
        clamped_wait = max(0.0, min(float(wait_seconds), MAX_SANDBOX_READ_WAIT_S))
        await rec.wait_for_update(clamped_wait, wait_until_exit=False)
        return self._collect_result(rec)

    # 按 POSIX 进程组异步终止指定 execution_id 的全部子孙进程并回收句柄（已结束+EOF 进程跳过 killpg 防 PID 复用）
    async def stop_execution(self, execution_id: int) -> SandboxExecutionResult:
        rec = self._records.pop(execution_id, None)
        if rec is None:
            raise KeyError(f"未找到 execution_id={execution_id} 对应的运行任务。")
        rec.cancel_timeout()
        rec.detach_live_callback(flush=False)
        if rec.mark_finish_reason("stopped"):
            await _kill_process_group(
                rec.proc,
                pipe_eof_event=rec.pipe_eof_event,
                graceful_timeout=0.2,
            )
        if rec.timeout_kill_task is not None and not rec.timeout_kill_task.done():
            rec.timeout_kill_task.cancel()
            await asyncio.gather(rec.timeout_kill_task, return_exceptions=True)
        if rec.pump_task is not None and not rec.pump_task.done():
            try:
                await asyncio.wait_for(asyncio.shield(rec.pump_task), timeout=2.0)
            except BaseException:
                pass
        output, status, exit_code, reason, duration_ms, _ = rec.consume_new_output()
        return SandboxExecutionResult(
            execution_id=execution_id,
            status=status,
            exit_code=exit_code,
            output=output,
            duration_ms=duration_ms,
            finish_reason=reason,
        )

    # 异步终止并回收管理器内全部活跃进程组，返回被终止的运行中任务数（管理器仍可继续接收新任务）
    async def terminate_all(self, *, reason: SandboxFinishReason = "stopped") -> int:
        records = list(self._records.values())
        self._records.clear()
        to_kill: list[_ExecutionRecord] = []
        for rec in records:
            rec.cancel_timeout()
            rec.detach_live_callback(flush=False)
            if rec.mark_finish_reason(reason):
                to_kill.append(rec)
        if to_kill:
            await asyncio.gather(
                *(self._reap_record(rec, graceful_timeout=0.15) for rec in to_kill),
                return_exceptions=True,
            )
        remaining_pumps = [
            rec.pump_task
            for rec in records
            if rec.pump_task is not None and not rec.pump_task.done()
        ]
        if remaining_pumps:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*remaining_pumps, return_exceptions=True),
                    timeout=1.5,
                )
            except TimeoutError:
                pass
        return len(to_kill)

    # 永久异步关闭沙箱进程管理器：拒绝新任务并按进程组彻底清理所有残留作业
    async def aclose(self) -> None:
        self._closed = True
        await self.terminate_all(reason="shutdown")


# 解析并校验工具入参中的布尔开关字符串或布尔值（仅允许 true/false）
def _parse_bool_flag(raw: object, name: str, *, default: bool = False) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    norm = str(raw).strip().lower()
    if norm == "true":
        return True
    if norm == "false":
        return False
    raise ValueError(f"{name} 只能是 true 或 false。")


# 解析并校验非负数字工具参数（复用 require_non_negative_float 拒绝布尔值、NaN、Inf 与负数）
def _parse_optional_non_negative_float(raw: object, name: str) -> float | None:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    if isinstance(raw, bool):
        raise ValueError(f"{name} 必须是非负有限数字。")
    try:
        val = float(str(raw).strip())
    except (ValueError, TypeError) as error:
        raise ValueError(f"{name} 必须是非负有限数字。") from error
    return require_non_negative_float(val, name)


# 从 shell_config 提取正整数单次输出截断上限（缺省 8192 字节）
def _resolve_max_output_bytes(shell_config: Mapping[str, object] | None) -> int:
    raw = (shell_config or {}).get("max_output_bytes", 8192)
    return int(raw) if isinstance(raw, (int, float, str)) and not isinstance(raw, bool) else 8192


# 解析并校验正整数 execution_id 参数（拒绝布尔值与非正整数）
def _parse_execution_id(raw: object) -> int:
    if isinstance(raw, bool):
        raise ValueError("execution_id 必须是正整数。")
    try:
        val = int(str(raw).strip())
    except (ValueError, TypeError) as error:
        raise ValueError("execution_id 必须是正整数。") from error
    if val < 1:
        raise ValueError("execution_id 必须是正整数。")
    return val


# 格式化沙箱统一执行结果为 ToolExecutionResult（按状态与输出上限接入 TOAST 卸载）
def _format_sandbox_result(
    res: SandboxExecutionResult,
    *,
    max_output_bytes: int,
    offload_dir: Path | None,
) -> ToolExecutionResult:
    clean_out = res.output.strip()
    body = (
        truncate_or_offload(
            clean_out,
            max_output_bytes,
            tag="sandbox-shell",
            mode="head_tail",
            offload_dir=offload_dir,
        )
        if clean_out
        else ""
    )
    details: dict[str, object] = {
        "mode": "docker-sandbox",
        "status": res.status,
        "duration_ms": res.duration_ms,
    }
    if res.execution_id is not None:
        details["execution_id"] = res.execution_id
    if res.exit_code is not None:
        details["exit_code"] = res.exit_code
    if res.finish_reason:
        details["finish_reason"] = res.finish_reason

    if res.status == "running" and res.execution_id is not None:
        header = (
            f"状态：running（execution_id={res.execution_id}；可用 "
            f"read_task_output(execution_id={res.execution_id}) 增量读取输出，"
            f"或 stop_task(execution_id={res.execution_id}) 终止）"
        )
        content = f"{header}\n{body}" if body else f"{header}\n（暂无新增输出）"
        return ToolExecutionResult(content=content, is_error=False, details=details)

    if res.status == "timeout":
        header = f"错误：命令执行超时（退出码：{res.exit_code}，耗时 {res.duration_ms:.0f}ms）"
        content = f"{header}\n{body}" if body else header
        return ToolExecutionResult(content=content, is_error=True, details=details)

    if res.status == "stopped":
        id_part = f"execution_id={res.execution_id}，" if res.execution_id is not None else ""
        header = f"状态：stopped（{id_part}进程组已终止，退出码：{res.exit_code}）"
        content = f"{header}\n{body}" if body else header
        return ToolExecutionResult(content=content, is_error=False, details=details)

    header = f"退出码：{res.exit_code}"
    content = f"{header}\n{body}" if body else header
    return ToolExecutionResult(content=content, is_error=(res.exit_code != 0), details=details)


# 预处理 run_command 参数：规范化 run_in_background 布尔值与数字参数为工具流水线标准字符串
def _prepare_run_command_args(raw: Mapping[str, object]) -> Mapping[str, object]:
    cleaned = dict(raw)
    if "run_in_background" in cleaned and cleaned["run_in_background"] is not None:
        val = cleaned["run_in_background"]
        if isinstance(val, bool):
            cleaned["run_in_background"] = "true" if val else "false"
        elif isinstance(val, str):
            cleaned["run_in_background"] = val.strip().lower()
    for key in ("timeout", "yield_time_ms"):
        if key in cleaned and isinstance(cleaned[key], float) and cleaned[key].is_integer():
            cleaned[key] = str(int(cleaned[key]))
    if isinstance(cleaned.get("cwd"), str):
        stripped = str(cleaned["cwd"]).strip()
        if stripped:
            cleaned["cwd"] = stripped
    return cleaned


# 预处理任务控制工具参数：将浮点整数形式的 execution_id / wait_seconds 归一化为字符串
def _prepare_task_id_args(raw: Mapping[str, object]) -> Mapping[str, object]:
    cleaned = dict(raw)
    for key in ("execution_id", "wait_seconds"):
        if key in cleaned and isinstance(cleaned[key], float) and cleaned[key].is_integer():
            cleaned[key] = str(int(cleaned[key]))
    return cleaned


# 插件异步工具入口：在 Docker 容器沙箱中直接执行完整 bash/管道/后台命令并实时推送 ToolUpdate
@tool(
    name="run_command",
    description=(
        "在当前 Docker 容器沙箱中直接执行完整 bash 命令（支持管道、重定向、任意容器内已安装系统命令与可选 cwd）；"
        "支持后台运行（run_in_background=true）与统一 execution_id 句柄"
        "（超时未结束自动返回 execution_id，供 read_task_output 增量读取与 stop_task 按进程组终止）。"
    ),
    parameters={
        "command": "要执行的 bash 命令字符串（支持完整 bash 语法、管道与系统命令）",
        "cwd": "可选：工作目录路径，默认 data/workspace/",
        "timeout": "可选：硬超时秒数（前台默认 60，后台默认 0 不设截止）",
        "yield_time_ms": "可选：初始等待毫秒数（0..30000，前台默认 5000，后台默认 250）",
        "run_in_background": "可选：是否后台运行并在完成时回调通知：true 或 false（默认 false）",
    },
    param_enums={"run_in_background": ("true", "false")},
    label="执行沙箱命令",
    risk="exec",
    prepare_arguments=_prepare_run_command_args,
)
async def run_command(
    command: str,
    cwd: str | None = None,
    timeout: str | int | float | None = None,
    yield_time_ms: str | int | None = None,
    run_in_background: str | bool = "false",
    *,
    project_root: Path | None = None,
    data_root: Path | None = None,
    offload_dir: Path | None = None,
    shell_config: Mapping[str, object] | None = None,
    sandbox_manager: SandboxProcessManager | None = None,
    on_task_complete: TaskCompleteCallback | None = None,
    on_update: ToolUpdateCallback | None = None,
) -> ToolExecutionResult:
    try:
        is_bg = _parse_bool_flag(run_in_background, "run_in_background", default=False)
    except ValueError as error:
        return ToolExecutionResult(content=f"错误：{error}", is_error=True)

    try:
        parsed_timeout = _parse_optional_non_negative_float(timeout, "timeout")
        parsed_yield = _parse_optional_non_negative_float(yield_time_ms, "yield_time_ms")
        resolved_cwd = _resolve_sandbox_cwd(
            cwd,
            data_root=data_root,
            offload_dir=offload_dir,
            project_root=project_root or REPO_ROOT,
        )
    except ValueError as error:
        return ToolExecutionResult(content=f"错误：{error}", is_error=True)

    max_out = _resolve_max_output_bytes(shell_config)
    eff_timeout = (
        parsed_timeout
        if parsed_timeout is not None
        else (0.0 if is_bg else DEFAULT_SANDBOX_FOREGROUND_TIMEOUT_S)
    )
    eff_yield_ms = (
        int(parsed_yield)
        if parsed_yield is not None
        else (DEFAULT_SANDBOX_BG_YIELD_MS if is_bg else DEFAULT_SANDBOX_YIELD_MS)
    )
    if sandbox_manager is None:
        return ToolExecutionResult(
            content="错误：沙箱进程管理器未初始化，无法执行沙箱命令。",
            is_error=True,
        )
    try:
        res = await sandbox_manager.start_command(
            command,
            cwd=resolved_cwd,
            yield_time_ms=eff_yield_ms,
            hard_timeout_s=eff_timeout,
            run_in_background=is_bg,
            on_complete=on_task_complete if is_bg else None,
            on_update=on_update,
        )
    except (ValueError, RuntimeError, OSError) as error:
        return ToolExecutionResult(content=f"错误：{error}", is_error=True)
    return _format_sandbox_result(res, max_output_bytes=max_out, offload_dir=offload_dir)


# 插件异步工具入口：按 execution_id 增量读取沙箱运行中任务的新增输出与最终退出状态
@tool(
    name="read_task_output",
    description=(
        "读取正在运行或刚结束命令（由 run_command 返回 execution_id）的增量输出。"
        "仅返回自上次读取以来的新增片段（零重复），进程退出后返回最终退出码并释放句柄。"
    ),
    parameters={
        "execution_id": "run_command 返回的整数任务句柄 execution_id",
        "wait_seconds": "可选：若尚无新输出最多等待秒数（0..60，默认 5）",
    },
    label="读取任务输出",
    risk="read",
    parallel=True,
    prepare_arguments=_prepare_task_id_args,
)
async def read_task_output(
    execution_id: str | int,
    wait_seconds: str | int | float | None = None,
    *,
    offload_dir: Path | None = None,
    shell_config: Mapping[str, object] | None = None,
    sandbox_manager: SandboxProcessManager | None = None,
) -> ToolExecutionResult:
    try:
        exec_id = _parse_execution_id(execution_id)
        parsed_wait = _parse_optional_non_negative_float(wait_seconds, "wait_seconds")
    except ValueError as error:
        return ToolExecutionResult(content=f"错误：{error}", is_error=True)
    max_out = _resolve_max_output_bytes(shell_config)
    if sandbox_manager is None:
        return ToolExecutionResult(
            content="错误：沙箱进程管理器未初始化，无法读取后台任务输出。",
            is_error=True,
        )
    try:
        res = await sandbox_manager.read_output(
            exec_id,
            wait_seconds=parsed_wait if parsed_wait is not None else DEFAULT_SANDBOX_READ_WAIT_S,
        )
    except KeyError as error:
        return ToolExecutionResult(content=f"错误：{error.args[0]}", is_error=True)
    return _format_sandbox_result(res, max_output_bytes=max_out, offload_dir=offload_dir)


# 插件异步工具入口：按 execution_id 沿 POSIX 进程组终止沙箱任务及全部派生子孙进程
@tool(
    name="stop_task",
    description="按 execution_id 终止沙箱中运行中的命令及其整个进程组（父进程与子孙进程一并回收）并释放句柄。",
    parameters={"execution_id": "要终止的整数任务句柄 execution_id"},
    label="终止任务",
    risk="exec",
    prepare_arguments=_prepare_task_id_args,
)
async def stop_task(
    execution_id: str | int,
    *,
    offload_dir: Path | None = None,
    shell_config: Mapping[str, object] | None = None,
    sandbox_manager: SandboxProcessManager | None = None,
) -> ToolExecutionResult:
    try:
        exec_id = _parse_execution_id(execution_id)
    except ValueError as error:
        return ToolExecutionResult(content=f"错误：{error}", is_error=True)
    max_out = _resolve_max_output_bytes(shell_config)
    if sandbox_manager is None:
        return ToolExecutionResult(
            content="错误：沙箱进程管理器未初始化，无法终止后台任务。",
            is_error=True,
        )
    try:
        res = await sandbox_manager.stop_execution(exec_id)
    except KeyError as error:
        return ToolExecutionResult(content=f"错误：{error.args[0]}", is_error=True)
    return _format_sandbox_result(res, max_output_bytes=max_out, offload_dir=offload_dir)
