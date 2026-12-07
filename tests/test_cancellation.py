"""全链路原生 asyncio 协同取消端到端 TDD 验收测试（L1/L2/Tools 纯异步覆盖 + L3/Web/CLI 回归契约）。"""
from __future__ import annotations

import asyncio
import contextlib
import errno
import json
import os
import signal
import socket
import sys
import threading
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import closing
from pathlib import Path
from typing import Any

import httpx
import pytest

from personal_assistant.agent import ToolRegistry, iter_react, run_react, tool
from personal_assistant.ai import (
    AnthropicMessagesProvider,
    ApiProviderRegistry,
    AssistantMessage,
    CacheMonitor,
    Context,
    GoogleGenAIProvider,
    ModelClient,
    ModelProfile,
    OpenAICompletionsProvider,
    OpenAIReasoningProvider,
    StreamDone,
    StreamError,
    StreamOptions,
    StreamStart,
    TextDelta,
    TextEnd,
    TextStart,
    ToolCall,
    UserMessage,
    complete,
)
from personal_assistant.ai.providers import http as http_mod
from personal_assistant.ai.providers.http import AsyncProviderHttpClient, ProviderHttpStatusError
from personal_assistant.shared import net_http as net_http_mod
from plugins.telemetry import TelemetryObserver
from plugins.tools import shell_tools, web_tools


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


# 启动纯异步一次性本地挂起 TCP 服务端（用于确定性模拟 TTFB 挂起或 SSE 中途挂起，不依赖外网与线程）
async def _start_async_stalling_server(
    *,
    send_before_stall: bytes = b"",
    on_connected: asyncio.Event | None = None,
) -> tuple[int, asyncio.AbstractServer, asyncio.Event]:
    release = asyncio.Event()

    # 接受单条连接、消费请求头、按需发送半截字节后异步挂起直至释放
    async def _handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            try:
                await asyncio.wait_for(reader.read(4096), timeout=2.0)
            except (TimeoutError, ConnectionError, OSError):
                pass
            if send_before_stall:
                try:
                    writer.write(send_before_stall)
                    await writer.drain()
                except (ConnectionError, OSError):
                    pass
            if on_connected is not None:
                on_connected.set()
            try:
                await asyncio.wait_for(release.wait(), timeout=10.0)
            except TimeoutError:
                pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass

    server = await asyncio.start_server(_handle, "127.0.0.1", 0)
    port = int(server.sockets[0].getsockname()[1])
    return port, server, release


# 启动一次性线程版挂起 TCP 服务端（仅保留供尚未迁移至纯异步的 Layer 3 SIGINT 契约测试使用）
def _start_stalling_tcp_server(
    *,
    send_before_stall: bytes = b"",
    on_connected: threading.Event | None = None,
    release: threading.Event | None = None,
) -> tuple[int, threading.Thread, threading.Event]:
    srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv_sock.bind(("127.0.0.1", 0))
    port = int(srv_sock.getsockname()[1])
    srv_sock.listen(4)
    srv_sock.settimeout(5.0)
    stop_event = release or threading.Event()

    # 接受单条连接、消费请求头、按需发送半截字节后阻塞等待释放信号
    def _serve() -> None:
        try:
            conn, _ = srv_sock.accept()
            with conn:
                conn.settimeout(2.0)
                try:
                    conn.recv(4096)
                except OSError:
                    pass
                if send_before_stall:
                    try:
                        conn.sendall(send_before_stall)
                    except OSError:
                        pass
                if on_connected is not None:
                    on_connected.set()
                stop_event.wait(timeout=5.0)
        except OSError:
            pass
        finally:
            srv_sock.close()

    thread = threading.Thread(target=_serve, daemon=True)
    thread.start()
    return port, thread, stop_event


# 测试 1：原生 asyncio.Task.cancel() 与 contextlib.aclosing 确定性清理语义（零 AbortSignal / 零线程）
async def test_native_asyncio_cancellation_and_aclosing_cleanup() -> None:
    cleaned_task = False
    started = asyncio.Event()

    # 模拟长时间异步等待并记录 finally 清理状态
    async def _long_wait() -> None:
        nonlocal cleaned_task
        started.set()
        try:
            await asyncio.sleep(30.0)
        finally:
            cleaned_task = True

    task = asyncio.create_task(_long_wait())
    await started.wait()
    t0 = time.monotonic()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert (time.monotonic() - t0) < 0.5
    assert cleaned_task is True

    # async with contextlib.aclosing(...) 提前 break 必须确定性触发异步生成器 finally 清理
    cleaned_gen = False

    # 产出多帧并校验提前退出时触发 finally
    async def _stream_gen() -> AsyncIterator[int]:
        nonlocal cleaned_gen
        try:
            yield 1
            await asyncio.sleep(30.0)
            yield 2
        finally:
            cleaned_gen = True

    seen: list[int] = []
    async with contextlib.aclosing(_stream_gen()) as gen:
        async for item in gen:
            seen.append(item)
            break
    assert seen == [1]
    assert cleaned_gen is True


# 测试 2：Layer 1 AsyncProviderHttpClient 毫秒级打断 429 退避睡眠、真实阻塞 TTFB 与 SSE 中途挂起
async def test_http_transport_cancels_retry_backoff_and_blocking_socket_immediately() -> None:
    # 2a) HTTP 429 Retry-After: 10 退避睡眠期间取消应在 <0.5s 立即中断且不重试第二次
    attempts = 0
    entered_429 = asyncio.Event()

    # 首次返回带 10s Retry-After 的 429 响应
    def _mock_429(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        entered_429.set()
        return httpx.Response(
            429,
            headers={"Retry-After": "10"},
            json={"error": "rate_limited"},
            request=request,
        )

    async with AsyncProviderHttpClient(transport=httpx.MockTransport(_mock_429)) as client_429:
        t0 = time.monotonic()
        task_429 = asyncio.create_task(client_429.post_json("http://example.invalid/v1", {"a": 1}, {}))
        await asyncio.wait_for(entered_429.wait(), timeout=2.0)
        await asyncio.sleep(0.03)
        task_429.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task_429
        assert (time.monotonic() - t0) < 0.8
        assert attempts == 1

    # 2b) 真实异步 TCP 服务端接收请求后永不发响应头（TTFB 挂起），取消后应立刻中断
    ttfb_connected = asyncio.Event()
    ttfb_port, ttfb_srv, ttfb_release = await _start_async_stalling_server(on_connected=ttfb_connected)
    async with AsyncProviderHttpClient(trust_env=False) as client_ttfb:
        # 消费挂起 TTFB 流以验证 task.cancel 毫秒级退出
        async def _consume_ttfb() -> list[str]:
            out: list[str] = []
            async with contextlib.aclosing(
                client_ttfb.post_stream(
                    f"http://127.0.0.1:{ttfb_port}/v1/chat/completions",
                    {"messages": []},
                    {},
                    max_retries=0,
                )
            ) as stream:
                async for line in stream:
                    out.append(line)
            return out

        t0 = time.monotonic()
        task_ttfb = asyncio.create_task(_consume_ttfb())
        try:
            await asyncio.wait_for(ttfb_connected.wait(), timeout=2.0)
            await asyncio.sleep(0.02)
            task_ttfb.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task_ttfb
        finally:
            ttfb_release.set()
            ttfb_srv.close()
            await ttfb_srv.wait_closed()
        assert (time.monotonic() - t0) < 0.8

    # 2c) 真实异步 TCP 服务端发送首帧 SSE 后挂起：读完首帧后取消应在 <0.8s 立即穿透
    sse_head = (
        b"HTTP/1.1 200 OK\r\n"
        b"Content-Type: text/event-stream\r\n"
        b"Connection: close\r\n\r\n"
        b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
    )
    sse_port, sse_srv, sse_release = await _start_async_stalling_server(send_before_stall=sse_head)
    first_frame_read = asyncio.Event()
    received: list[str] = []

    async with AsyncProviderHttpClient(trust_env=False) as client_sse:
        # 逐行消费 SSE 并在收到首帧后挂起等待取消
        async def _consume_sse() -> None:
            async with contextlib.aclosing(
                client_sse.post_stream(
                    f"http://127.0.0.1:{sse_port}/v1/chat/completions",
                    {"messages": []},
                    {},
                    max_retries=0,
                )
            ) as stream:
                async for line in stream:
                    received.append(line)
                    if "hello" in line:
                        first_frame_read.set()

        t0 = time.monotonic()
        task_sse = asyncio.create_task(_consume_sse())
        try:
            await asyncio.wait_for(first_frame_read.wait(), timeout=2.0)
            await asyncio.sleep(0.03)
            task_sse.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task_sse
        finally:
            sse_release.set()
            sse_srv.close()
            await sse_srv.wait_closed()
        assert any("hello" in line for line in received)
        assert (time.monotonic() - t0) < 0.8

    # 2d) AsyncProviderHttpClient 绝不能吞掉 KeyboardInterrupt 等 BaseException
    def _raise_kb(_request: httpx.Request) -> httpx.Response:
        raise KeyboardInterrupt("forced second ctrl-c")

    async with AsyncProviderHttpClient(transport=httpx.MockTransport(_raise_kb)) as client_kb:
        with pytest.raises(KeyboardInterrupt, match="forced second ctrl-c"):
            await client_kb.post_json("http://example.invalid/v1", {"a": 1}, {}, max_retries=0)


# 测试 3：四大内建协议翻译器均原生穿透 CancelledError、确定性关闭底层流、不污染 CacheMonitor 且 400 降级不误重试
async def test_all_four_providers_propagate_cancelled_error_cleanly() -> None:
    ctx = Context(system_prompt="sys", messages=(UserMessage("hi"),))
    specs = [
        (
            "openai-completions",
            OpenAICompletionsProvider,
            [
                'data: {"choices":[{"delta":{"content":"part1"}}]}\n\n',
                'data: {"choices":[{"delta":{"content":"part2"}}]}\n\n',
            ],
        ),
        (
            "openai-reasoning",
            OpenAIReasoningProvider,
            [
                'data: {"choices":[{"delta":{"reasoning_content":"think1"}}]}\n\n',
                'data: {"choices":[{"delta":{"content":"ans"}}]}\n\n',
            ],
        ),
        (
            "anthropic-messages",
            AnthropicMessagesProvider,
            [
                'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n',
                'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"part1"}}\n\n',
                'event: message_stop\ndata: {"type":"message_stop"}\n\n',
            ],
        ),
        (
            "google-generative-ai",
            GoogleGenAIProvider,
            [
                'data: {"candidates":[{"content":{"parts":[{"text":"part1"}]}}]}\n\n',
                'data: {"candidates":[{"content":{"parts":[{"text":"part2"}]}}]}\n\n',
            ],
        ),
    ]

    for api_name, provider_cls, lines in specs:
        model = ModelProfile(name="m", api=api_name, base_url="http://x.invalid/v1", model="m", api_key="sk-test")
        first_emitted = asyncio.Event()
        stream_closed = False

        # 产出首帧后挂起，验证取消穿透与 finally 关闭底层流
        async def _stalling_stream(
            url: str,
            payload: dict[str, object],
            headers: dict[str, str],
            *,
            _lines: list[str] = lines,
            _api: str = api_name,
        ) -> AsyncIterator[str]:
            nonlocal stream_closed
            del url, payload, headers
            try:
                yield _lines[0]
                if len(_lines) > 1 and _api == "anthropic-messages":
                    yield _lines[1]
                first_emitted.set()
                await asyncio.sleep(30.0)
            finally:
                stream_closed = True

        reg = ApiProviderRegistry()
        reg.register(provider_cls(post_stream=_stalling_stream))
        monitor = CacheMonitor()
        client = monitor.wrap(ModelClient(profile=model, registry=reg), session_key="s-cancel")

        seen_events: list[object] = []

        # 消费翻译器流直至被外部取消
        async def _consume_provider() -> None:
            async with contextlib.aclosing(client.stream(ctx, StreamOptions())) as gen:
                async for ev in gen:
                    seen_events.append(ev)

        task = asyncio.create_task(_consume_provider())
        await asyncio.wait_for(first_emitted.wait(), timeout=2.0)
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert stream_closed is True
        assert any(isinstance(e, StreamStart) for e in seen_events)
        assert not any(isinstance(e, StreamDone) for e in seen_events)
        assert monitor.summary()["llm_calls"] == 0

        # complete() 遇取消同样原生重抛 CancelledError 且不污染统计
        first_emitted.clear()
        stream_closed = False
        comp_task = asyncio.create_task(complete(model, ctx, StreamOptions(), registry=reg))
        await asyncio.wait_for(first_emitted.wait(), timeout=2.0)
        comp_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await comp_task
        assert stream_closed is True
        assert monitor.summary()["llm_calls"] == 0

    # 3d) OpenAI stream_options 400 降级路径在取消态绝不发起第二次重试
    fallback_attempts = 0

    # 首次即模拟取消，验证绝不触发二次降级请求
    async def _cancel_before_400(
        url: str,
        payload: dict[str, object],
        headers: dict[str, str],
    ) -> AsyncIterator[str]:
        nonlocal fallback_attempts
        del url, payload, headers
        fallback_attempts += 1
        if False:
            yield ""
        raise asyncio.CancelledError

    oa_model = ModelProfile(name="m", api="openai-completions", base_url="http://x.invalid/v1", model="m", api_key="sk-test")
    with pytest.raises(asyncio.CancelledError):
        async with contextlib.aclosing(
            OpenAICompletionsProvider(post_stream=_cancel_before_400).stream(oa_model, ctx, StreamOptions())
        ) as gen:
            async for _ in gen:
                pass
    assert fallback_attempts == 1


# 测试 4：Layer 2 iter_react / run_react 原生 asyncio 取消（并发批上限 2 取消、排队工具与写路障不启动、原上下文零变异、aclosing 清理）
async def test_react_loop_native_cancellation_parallel_batch_and_queued_tasks() -> None:
    started_parallel: list[str] = []
    cleaned_parallel: list[str] = []
    two_running = asyncio.Event()
    write_called = False

    # 可中断并发只读异步工具：挂起等待取消并记录清理
    @tool(description="可中断只读工具", parameters={"tag": "标记"}, parallel=True)
    async def slow_read(tag: str) -> str:
        started_parallel.append(tag)
        if len(started_parallel) >= 2:
            two_running.set()
        try:
            await asyncio.sleep(30.0)
            return f"done:{tag}"
        finally:
            cleaned_parallel.append(tag)

    # 后续串行写路障：取消后绝不应被执行
    @tool(description="写路障", parameters={"x": "值"}, risk="write", parallel=False)
    async def write_barrier(x: str) -> str:
        nonlocal write_called
        write_called = True
        return f"wrote:{x}"

    # 固定返回 [r1, r2, r3, r4, write_barrier] 的单轮纯异步模型桩
    class _ToolBatchLLM:
        last_usage = None

        # 初始化调用计数
        def __init__(self) -> None:
            self.calls = 0

        # 异步产出 4 个并发只读工具加 1 个写路障
        async def stream(self, context: Context, options: StreamOptions | None = None) -> AsyncIterator[Any]:
            del context, options
            self.calls += 1
            msg = AssistantMessage(
                blocks=(
                    ToolCall(id="c1", name="slow_read", arguments='{"tag":"r1"}'),
                    ToolCall(id="c2", name="slow_read", arguments='{"tag":"r2"}'),
                    ToolCall(id="c3", name="slow_read", arguments='{"tag":"r3"}'),
                    ToolCall(id="c4", name="slow_read", arguments='{"tag":"r4"}'),
                    ToolCall(id="c5", name="write_barrier", arguments='{"x":"1"}'),
                ),
                stop_reason="toolUse",
            )
            yield StreamDone(reason="toolUse", message=msg)

        # 异步占位
        async def complete(self, context: Context, options: StreamOptions | None = None) -> AssistantMessage:
            raise NotImplementedError

    registry = ToolRegistry(slow_read.__agent_tool__, write_barrier.__agent_tool__)

    # 4a) 并发批上限 2：r1/r2 同时进入后取消 task，r3/r4 与 write_barrier 绝不启动，caller_ctx 零变异
    caller_ctx: dict[str, object] = {"custom": "keep"}
    llm = _ToolBatchLLM()

    # 驱动 iter_react 直至被取消
    async def _drive_react() -> None:
        async with contextlib.aclosing(
            iter_react(
                llm,
                Context(messages=(UserMessage("go"),)),
                registry,
                tool_context=caller_ctx,
                max_parallel_tools=2,
            )
        ) as gen:
            async for _ in gen:
                pass

    t0 = time.monotonic()
    task = asyncio.create_task(_drive_react())
    await asyncio.wait_for(two_running.wait(), timeout=2.0)
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    elapsed = time.monotonic() - t0

    assert elapsed < 1.5
    assert llm.calls == 1
    assert set(started_parallel) == {"r1", "r2"}
    assert set(cleaned_parallel) == {"r1", "r2"}
    assert write_called is False
    assert caller_ctx == {"custom": "keep"}

    # 4b) run_react 同样原生重抛 CancelledError 并触发子工具清理
    started_parallel.clear()
    cleaned_parallel.clear()
    two_running.clear()
    run_task = asyncio.create_task(
        run_react(
            _ToolBatchLLM(),
            Context(messages=(UserMessage("go"),)),
            registry,
            max_parallel_tools=2,
        )
    )
    await asyncio.wait_for(two_running.wait(), timeout=2.0)
    run_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run_task
    assert set(started_parallel) == {"r1", "r2"}
    assert set(cleaned_parallel) == {"r1", "r2"}
    assert write_called is False


# 测试 4b：并行工具批结构化取消（Mode A 外部取消等完异步 finally 零悬挂任务；Mode B 同伴抛 CancelledError 同步清杀兄弟子进程）
async def test_react_parallel_batch_structured_cancellation_mode_a_and_b(tmp_path: Path) -> None:
    # Mode A：外部取消并行批（2 个带异步 finally 的只读工具 + 1 个只读 Shell 子进程）必须等完异步清理、零悬挂任务且杀尽进程组
    a_started: set[str] = set()
    a_cleanup_finished: set[str] = set()
    a_all_started = asyncio.Event()
    mode_a_pid_file = tmp_path / "mode_a_pids.txt"
    shell_policy = shell_tools.ShellPolicy(
        project_root=tmp_path,
        cwd=tmp_path,
        allowed_executables=("sh",),
        timeout=15.0,
    )

    # 模拟带异步 finally 清理的并发只读工具
    @tool(description="异步清理并发工具", parameters={"tag": "标记"}, parallel=True)
    async def async_teardown_tool(tag: str) -> str:
        a_started.add(tag)
        if len(a_started) >= 3:
            a_all_started.set()
        try:
            await asyncio.sleep(30.0)
            return f"ok:{tag}"
        finally:
            await asyncio.sleep(0.05)
            a_cleanup_finished.add(tag)

    # 模拟并发只读 Shell 子进程工具（派生孙子进程并写入双 PID）
    @tool(description="并发只读 Shell", parameters={"pid_name": "PID 文件名"}, parallel=True)
    async def parallel_shell(pid_name: str) -> str:
        a_started.add("shell")
        if len(a_started) >= 3:
            a_all_started.set()
        cmd = f"sh -c 'sleep 60 & printf \"%s %s\\n\" $$ $! > {pid_name}; wait'"
        res = await shell_tools.execute_safe_command(cmd, shell_policy)
        return res.content

    # 返回单轮并行工具调用的模型桩
    class _ParallelCancelLLM:
        last_usage = None

        # 绑定待发出的工具调用列表
        def __init__(self, calls: tuple[ToolCall, ...]) -> None:
            self._calls = calls

        # 异步产出指定并发工具批次
        async def stream(self, context: Context, options: StreamOptions | None = None) -> AsyncIterator[Any]:
            del context, options
            yield StreamDone(
                reason="toolUse",
                message=AssistantMessage(blocks=self._calls, stop_reason="toolUse"),
            )

        # 异步占位
        async def complete(self, context: Context, options: StreamOptions | None = None) -> AssistantMessage:
            raise NotImplementedError

    reg_a = ToolRegistry(async_teardown_tool.__agent_tool__, parallel_shell.__agent_tool__)
    llm_a = _ParallelCancelLLM(
        (
            ToolCall(id="a1", name="async_teardown_tool", arguments='{"tag":"a1"}'),
            ToolCall(id="a2", name="async_teardown_tool", arguments='{"tag":"a2"}'),
            ToolCall(id="a3", name="parallel_shell", arguments='{"pid_name":"mode_a_pids.txt"}'),
        )
    )

    # 驱动 Mode A iter_react 流直至被取消
    async def _drive_a() -> None:
        async with contextlib.aclosing(
            iter_react(llm_a, Context(messages=(UserMessage("mode-a"),)), reg_a, max_parallel_tools=4)
        ) as gen:
            async for _ in gen:
                pass

    task_a = asyncio.create_task(_drive_a())
    await asyncio.wait_for(a_all_started.wait(), timeout=2.0)
    deadline = time.monotonic() + 3.0
    while (
        not mode_a_pid_file.exists() or len(mode_a_pid_file.read_text(encoding="utf-8").strip().split()) < 2
    ) and time.monotonic() < deadline:
        await asyncio.sleep(0.02)
    assert mode_a_pid_file.is_file()
    a_parent_pid, a_child_pid = (int(x) for x in mode_a_pid_file.read_text(encoding="utf-8").strip().split())

    t0 = time.monotonic()
    task_a.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task_a
    assert (time.monotonic() - t0) < 1.5
    # 取消返回前两个异步 finally 必须均已执行完毕，且事件循环零悬挂子任务
    assert a_cleanup_finished == {"a1", "a2"}
    dangling_a = {t for t in asyncio.all_tasks() if t is not asyncio.current_task() and not t.done()}
    assert dangling_a == set(), f"Mode A 取消后遗留悬挂任务：{dangling_a}"
    assert await _pid_is_dead(a_parent_pid, timeout=3.0)
    assert await _pid_is_dead(a_child_pid, timeout=3.0)

    # Mode B：同一并发批内一个同伴抛出 CancelledError，必须同步取消并等完兄弟 Shell 子进程与异步清理（零悬挂任务、零孤儿）
    b_sibling_ready = asyncio.Event()
    b_sibling_cleaned = False
    mode_b_pid_file = tmp_path / "mode_b_pids.txt"

    # 待兄弟子进程启动就绪后主动抛出 CancelledError 的并发工具
    @tool(description="同伴抛出取消", parameters={}, parallel=True)
    async def cancel_raiser() -> str:
        await asyncio.wait_for(b_sibling_ready.wait(), timeout=3.0)
        raise asyncio.CancelledError("peer cancelled")

    # 并发兄弟 Shell 工具：启动长休眠子进程组并在取消时记录清理完成
    @tool(description="兄弟 Shell 工具", parameters={}, parallel=True)
    async def sibling_shell() -> str:
        nonlocal b_sibling_cleaned
        cmd = "sh -c 'sleep 60 & printf \"%s %s\\n\" $$ $! > mode_b_pids.txt; wait'"

        # 轮询等待 PID 文件就绪后唤醒 cancel_raiser
        async def _notify_ready() -> None:
            while not mode_b_pid_file.exists() or len(mode_b_pid_file.read_text(encoding="utf-8").strip().split()) < 2:
                await asyncio.sleep(0.02)
            b_sibling_ready.set()

        notifier = asyncio.create_task(_notify_ready())
        try:
            res = await shell_tools.execute_safe_command(cmd, shell_policy)
            return res.content
        finally:
            if not notifier.done():
                notifier.cancel()
                await asyncio.gather(notifier, return_exceptions=True)
            b_sibling_cleaned = True

    reg_b = ToolRegistry(cancel_raiser.__agent_tool__, sibling_shell.__agent_tool__)
    llm_b = _ParallelCancelLLM(
        (
            ToolCall(id="b1", name="cancel_raiser", arguments="{}"),
            ToolCall(id="b2", name="sibling_shell", arguments="{}"),
        )
    )

    t1 = time.monotonic()
    with pytest.raises(asyncio.CancelledError):
        async with contextlib.aclosing(
            iter_react(llm_b, Context(messages=(UserMessage("mode-b"),)), reg_b, max_parallel_tools=4)
        ) as gen:
            async for _ in gen:
                pass
    assert (time.monotonic() - t1) < 1.5
    assert b_sibling_cleaned is True
    dangling_b = {t for t in asyncio.all_tasks() if t is not asyncio.current_task() and not t.done()}
    assert dangling_b == set(), f"Mode B 取消后遗留悬挂任务：{dangling_b}"
    b_parent_pid, b_child_pid = (int(x) for x in mode_b_pid_file.read_text(encoding="utf-8").strip().split())
    assert await _pid_is_dead(b_parent_pid, timeout=3.0)
    assert await _pid_is_dead(b_child_pid, timeout=3.0)

    # Mode A2：aclosing() 在并行批发出首条 ToolUpdate 后立刻提前 break，所有同伴的异步 finally 必须完整收尾且零悬挂任务
    from personal_assistant.agent import ToolUpdate, ToolUpdateCallback

    a2_cleaned: set[str] = set()
    a2_both_started = asyncio.Event()
    a2_started: set[str] = set()

    # 发出进度后挂起并在 finally 中执行异步清理的并发工具
    @tool(description="进度后挂起并发工具", parameters={"tag": "标记"}, parallel=True)
    async def parallel_update_and_wait(tag: str, *, on_update: ToolUpdateCallback | None = None) -> str:
        a2_started.add(tag)
        if len(a2_started) >= 2:
            a2_both_started.set()
        await asyncio.wait_for(a2_both_started.wait(), timeout=2.0)
        if tag == "u1" and on_update is not None:
            on_update("first-progress", stream="stdout")
        try:
            await asyncio.sleep(30.0)
            return f"ok:{tag}"
        finally:
            await asyncio.sleep(0.04)
            a2_cleaned.add(tag)

    reg_a2 = ToolRegistry(parallel_update_and_wait.__agent_tool__)
    llm_a2 = _ParallelCancelLLM(
        (
            ToolCall(id="u1", name="parallel_update_and_wait", arguments='{"tag":"u1"}'),
            ToolCall(id="u2", name="parallel_update_and_wait", arguments='{"tag":"u2"}'),
        )
    )
    async with contextlib.aclosing(
        iter_react(llm_a2, Context(messages=(UserMessage("mode-a2"),)), reg_a2, max_parallel_tools=2)
    ) as gen:
        async for ev in gen:
            if isinstance(ev, ToolUpdate) and ev.chunk == "first-progress":
                break
    assert a2_cleaned == {"u1", "u2"}
    dangling_a2 = {t for t in asyncio.all_tasks() if t is not asyncio.current_task() and not t.done()}
    assert dangling_a2 == set(), f"Mode A2 aclose 后遗留悬挂任务：{dangling_a2}"


# 测试 5：慢 I/O 工具（shell_tools 子进程组秒杀 + 沙箱前台/读输出取消 + web_tools 挂起中断与 DDG 不回退 Bing）且零泄漏 abort_signal
async def test_shell_and_web_tools_honor_native_cancellation_and_clean_up(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 5a) ToolSchema 与 accepted_context_keys 均不包含已废弃的 abort_signal
    for fn in (
        shell_tools.run_command,
        shell_tools.read_task_output,
        shell_tools.stop_task,
        web_tools.web_search,
        web_tools.fetch_webpage,
    ):
        spec = fn.__agent_tool__
        assert "abort_signal" not in spec.parameters
        assert "abort_signal" not in spec.required_names
        if spec.accepted_context_keys is not None:
            assert "abort_signal" not in spec.accepted_context_keys

    # 5b) shell_tools._run_subprocess_limited：正在 sleep 30s 的子进程组在取消后 <1s 内被 SIGKILL 强杀并原样重抛
    pid_file = tmp_path / "limited_cancel.pid"
    sh_task = asyncio.create_task(
        shell_tools._run_subprocess_limited(
            (
                sys.executable,
                "-c",
                f"import os, time; open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(30)",
            ),
            cwd=tmp_path,
            timeout=15.0,
            env={"PATH": "/usr/bin:/bin"},
            max_capture_bytes=65536,
        )
    )
    deadline = time.monotonic() + 3.0
    while not pid_file.exists() and time.monotonic() < deadline:
        await asyncio.sleep(0.02)
    assert pid_file.is_file()
    sub_pid = int(pid_file.read_text(encoding="utf-8").strip())
    t0 = time.monotonic()
    sh_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await sh_task
    assert (time.monotonic() - t0) < 1.5
    assert await _pid_is_dead(sub_pid, timeout=3.0)

    # 5c) SandboxProcessManager：前台取消杀 PGID，read_output 取消绝不杀后台任务
    mgr = shell_tools.SandboxProcessManager(max_executions=4)
    try:
        bg_pid_file = tmp_path / "bg_keep.pid"
        bg_res = await mgr.start_command(
            f'"{sys.executable}" -c "import os, time; open({str(bg_pid_file)!r}, \'w\').write(str(os.getpid())); time.sleep(60)"',
            cwd=tmp_path,
            yield_time_ms=80,
            hard_timeout_s=0.0,
            run_in_background=True,
        )
        assert bg_res.execution_id is not None
        deadline = time.monotonic() + 3.0
        while not bg_pid_file.exists() and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        bg_pid = int(bg_pid_file.read_text(encoding="utf-8").strip())

        read_task = asyncio.create_task(mgr.read_output(bg_res.execution_id, wait_seconds=10.0))
        await asyncio.sleep(0.06)
        read_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await read_task
        # 后台进程必须依然存活
        os.kill(bg_pid, 0)
    finally:
        await mgr.aclose()
    assert await _pid_is_dead(bg_pid, timeout=3.0)

    # 5d) web_tools：阻塞抓页套接字被原生 task.cancel() 在 <0.8s 内打断并重抛 CancelledError
    web_connected = asyncio.Event()
    web_port, web_srv, web_release = await _start_async_stalling_server(on_connected=web_connected)

    # 将测试 URL 指向本地挂起服务端以验证底层异步连接取消打断
    async def _fake_async_resolve(url: str, **_kwargs: object) -> tuple[str, str, int, str]:
        return url, "example.test", web_port, "127.0.0.1"

    monkeypatch.setattr(net_http_mod, "async_resolve_and_validate_public_url", _fake_async_resolve)

    t0 = time.monotonic()
    web_task = asyncio.create_task(
        web_tools.execute_fetch_webpage(
            f"http://example.test:{web_port}/slow",
            web_tools.WebPolicy(timeout=15.0),
        )
    )
    try:
        await asyncio.wait_for(web_connected.wait(), timeout=2.0)
        await asyncio.sleep(0.02)
        web_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await web_task
    finally:
        web_release.set()
        web_srv.close()
        await web_srv.wait_closed()
        monkeypatch.undo()
    assert (time.monotonic() - t0) < 0.8

    # 5e) web_search 在 DDG 请求期间被取消时，绝不能吞掉 CancelledError 去回退查 Bing RSS
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("BRAVE_API_KEY", raising=False)
    search_urls: list[str] = []
    ddg_started = asyncio.Event()

    # 模拟 DDG 请求挂起等待取消
    async def _stall_on_ddg(
        url: str, headers: dict[str, str], timeout: float, max_bytes: int
    ) -> tuple[str, str, bytes]:
        del headers, timeout, max_bytes
        search_urls.append(url)
        ddg_started.set()
        await asyncio.sleep(30.0)
        return url, "text/html", b""

    search_task = asyncio.create_task(
        web_tools.execute_web_search(
            "python",
            web_tools.WebPolicy(timeout=10.0),
            http_get=_stall_on_ddg,
        )
    )
    await asyncio.wait_for(ddg_started.wait(), timeout=2.0)
    search_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await search_task
    assert len(search_urls) == 1 and "duckduckgo" in search_urls[0]


# 测试 6（Layer 3，Phase 3C 纯异步）：AssistantApp.abort_turn 与任务取消回滚 facts、零写 SQLite、清遥测并即释邮箱
async def test_app_abort_turn_rolls_back_facts_telemetry_and_releases_lock_plus_cli(tmp_path: Path) -> None:
    from personal_assistant.assistant.app import AssistantApp
    from personal_assistant.assistant.mailbox import TurnAbortedError
    from personal_assistant.assistant.turn_guard import GuardedTurnLLM

    round2_entered = asyncio.Event()
    round2_cancelled = asyncio.Event()

    # 第 1 轮调用 remember_fact，第 2 轮异步挂起等待取消；后续新回合直接正常回答
    class _BlockingAppLLM:
        last_usage = None

        # 初始化回合计数
        def __init__(self) -> None:
            self.calls = 0

        # 异步模拟先写暂存事实再挂起等待取消的多步流
        async def stream(self, context: Context, options: StreamOptions | None = None) -> AsyncIterator[object]:
            del context, options
            self.calls += 1
            if self.calls == 1:
                msg = AssistantMessage(
                    blocks=(ToolCall(id="tc1", name="remember_fact", arguments='{"fact":"这是一条应被回滚的暂存事实"}'),),
                    stop_reason="toolUse",
                )
                yield StreamStart(partial=AssistantMessage())
                yield StreamDone(reason="toolUse", message=msg)
                return
            if self.calls == 2:
                yield StreamStart(partial=AssistantMessage())
                yield TextStart(content_index=0, partial=AssistantMessage())
                yield TextDelta(content_index=0, text="半截回复", partial=AssistantMessage.from_text("半截回复"))
                round2_entered.set()
                try:
                    await asyncio.sleep(30.0)
                except asyncio.CancelledError:
                    round2_cancelled.set()
                    raise
                return
            reply = AssistantMessage.from_text("恢复后正常回复", stop_reason="stop")
            yield StreamStart(partial=AssistantMessage())
            yield TextStart(content_index=0, partial=AssistantMessage())
            yield TextDelta(content_index=0, text="恢复后正常回复", partial=reply)
            yield TextEnd(content_index=0, text="恢复后正常回复", partial=reply)
            yield StreamDone(reason="stop", message=reply)

        # 异步占位
        async def complete(self, context: Context, options: StreamOptions | None = None) -> AssistantMessage:
            raise NotImplementedError

        # 异步关闭（无资源可释放）
        async def aclose(self) -> None:
            return None

    observer = TelemetryObserver()
    app = await AssistantApp.create(
        tmp_path / "data",
        llm=_BlockingAppLLM(),
        auto_consolidate=False,
        observers=(observer,),
    )
    try:
        assert app.abort_turn("s1") is False

        frames: list[dict[str, object]] = []

        # 异步消费 stream_chat 全部输出帧
        async def _run_stream() -> None:
            async for frame in app.stream_chat("记住这个并回答", chat_id="s1"):
                frames.append(frame)

        t_stream = asyncio.create_task(_run_stream())
        await asyncio.wait_for(round2_entered.wait(), timeout=2.0)

        t0 = time.monotonic()
        assert app.abort_turn("s1", reason="测试停止") is True
        await asyncio.wait_for(t_stream, timeout=2.0)
        assert (time.monotonic() - t0) < 1.0
        assert round2_cancelled.is_set()

        assert frames[-1] == {"type": "aborted", "reason": "测试停止", "chat_id": "s1"}
        assert not any(f.get("type") == "done" for f in frames)
        assert await app.state.count_messages("s1") == 0
        facts_file = tmp_path / "data" / "memory" / "facts.md"
        if facts_file.exists():
            assert "应被回滚的暂存事实" not in facts_file.read_text(encoding="utf-8")
        assert "s1" not in observer._in_flight

        follow = await app.chat("继续聊", chat_id="s1")
        assert follow["reply"] == "恢复后正常回复"
        assert await app.state.count_messages("s1") == 2

        # 外部原生 Task.cancel() 直接取消 app.chat() 应即时穿透并清理在途邮箱
        round2_entered.clear()
        round2_cancelled.clear()
        app.llm = _BlockingAppLLM()
        chat_task = asyncio.create_task(app.chat("外部取消测试", chat_id="s-ext"))
        await asyncio.wait_for(round2_entered.wait(), timeout=2.0)
        chat_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await chat_task
        assert round2_cancelled.is_set()
        assert await app.state.count_messages("s-ext") == 0
        if facts_file.exists():
            assert "应被回滚的暂存事实" not in facts_file.read_text(encoding="utf-8")
        assert "s-ext" not in observer._in_flight

        # GuardedTurnLLM 内部步数超限产出熔断回复，外部 Task.cancel() 穿透且绝不误判 breach
        guarded = GuardedTurnLLM(
            _BlockingAppLLM(),
            max_steps=1,
            max_tokens=100,
            max_seconds=10.0,
            max_repeated_tool_calls=1,
            clock=time.monotonic,
        )
        guarded.steps = 1
        g_evs = [ev async for ev in guarded.stream(Context(messages=(UserMessage("x"),)))]
        assert isinstance(g_evs[-1], StreamDone) and guarded.breach is not None and guarded.breach.kind == "max_steps"

        cancel_entered = asyncio.Event()

        # 挂起等待原生取消的最小假模型，用于校验 GuardedTurnLLM 穿透 CancelledError 且不误记 breach
        class _GuardCancelLLM:
            last_usage = None

            # 触发进入信号后挂起等待取消
            async def stream(self, context: Context, options: StreamOptions | None = None) -> AsyncIterator[object]:
                del context, options
                yield StreamStart(partial=AssistantMessage())
                cancel_entered.set()
                await asyncio.sleep(30.0)

            # 异步占位
            async def complete(self, context: Context, options: StreamOptions | None = None) -> AssistantMessage:
                raise NotImplementedError

            # 异步关闭
            async def aclose(self) -> None:
                return None

        guarded_cancel = GuardedTurnLLM(
            _GuardCancelLLM(),
            max_steps=5,
            max_tokens=100,
            max_seconds=10.0,
            max_repeated_tool_calls=2,
            clock=time.monotonic,
        )

        # 消费带熔断守卫的流直至被外部任务取消
        async def _consume_guarded() -> None:
            async for _ in guarded_cancel.stream(Context(messages=(UserMessage("y"),))):
                pass

        gtask = asyncio.create_task(_consume_guarded())
        await asyncio.wait_for(cancel_entered.wait(), timeout=2.0)
        gtask.cancel()
        with pytest.raises(asyncio.CancelledError):
            await gtask
        assert guarded_cancel.breach is None

        # 客户端中途断连关闭异步生成器时自动回滚 facts、零写 SQLite、清遥测并立即释放邮箱
        round2_entered.clear()
        round2_cancelled.clear()
        app.llm = _BlockingAppLLM()
        async with contextlib.aclosing(app.stream_chat("中途断连测试", chat_id="s-drop")) as drop_gen:
            async for frame in drop_gen:
                if frame.get("type") == "text_delta":
                    break
        assert await app.state.count_messages("s-drop") == 0
        if facts_file.exists():
            assert "应被回滚的暂存事实" not in facts_file.read_text(encoding="utf-8")
        assert "s-drop" not in observer._in_flight
        next_llm = _BlockingAppLLM()
        next_llm.calls = 2
        app.llm = next_llm
        assert (await app.chat("断连后继续", chat_id="s-drop"))["reply"] == "恢复后正常回复"

        # abort_turn 打断 app.chat() 时应抛出强类型 TurnAbortedError
        round2_entered.clear()
        round2_cancelled.clear()
        app.llm = _BlockingAppLLM()
        abort_chat_task = asyncio.create_task(app.chat("主动中止测试", chat_id="s-err"))
        await asyncio.wait_for(round2_entered.wait(), timeout=2.0)
        assert app.abort_turn("s-err", reason="用户按下停止") is True
        with pytest.raises(TurnAbortedError, match="用户按下停止"):
            await abort_chat_task
        assert await app.state.count_messages("s-err") == 0

        # aclose() 关服时即时取消在途流并产出 aborted 帧
        close_entered = asyncio.Event()

        # 异步阻塞等待关服取消的最小模型桩
        class _CloseBlockingLLM:
            last_usage = None

            # 进入后挂起直至收到 CancelledError
            async def stream(self, context: Context, options: StreamOptions | None = None) -> AsyncIterator[object]:
                del context, options
                yield StreamStart(partial=AssistantMessage())
                close_entered.set()
                await asyncio.sleep(30.0)

            # 异步占位
            async def complete(self, context: Context, options: StreamOptions | None = None) -> AssistantMessage:
                raise NotImplementedError

            # 异步关闭（无资源可释放）
            async def aclose(self) -> None:
                return None

        close_app = await AssistantApp.create(tmp_path / "data_close", llm=_CloseBlockingLLM(), auto_consolidate=False)
        close_frames: list[dict[str, object]] = []

        # 收集关服前在途流的帧输出
        async def _consume_close_stream() -> None:
            async for f in close_app.stream_chat("关服测试", chat_id="s-close"):
                close_frames.append(f)

        t_close = asyncio.create_task(_consume_close_stream())
        await asyncio.wait_for(close_entered.wait(), timeout=2.0)
        t0 = time.monotonic()
        await close_app.aclose()
        await asyncio.wait_for(t_close, timeout=2.0)
        assert (time.monotonic() - t0) < 1.0
        assert close_frames[-1]["type"] == "aborted"
    finally:
        await app.aclose()


# 测试 8（Layer 3/CLI）：CLIChannel 原生 loop.add_signal_handler(SIGINT) -> TurnAbortRequested 零线程无死锁与二次按键回退
async def test_sigint_to_abort_real_signal_no_deadlock_and_second_sigint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io

    from personal_assistant.assistant.app import AssistantApp
    from personal_assistant.assistant.channels import ChannelAdapter
    from personal_assistant.assistant.channels.cli import CLIChannel
    from personal_assistant.assistant.events import BaseEvent, TurnAbortRequested, TurnError
    from personal_assistant.assistant.runtime import AssistantRuntime

    started_ev = asyncio.Event()
    second_sig_started = asyncio.Event()
    release_swallow = asyncio.Event()

    # 阻塞等待原生协程取消的异步模型替身（支持模拟忽略首次取消的场景）
    class _BlockingAsyncCliLLM:
        last_usage = None

        # 初始化阻塞模式
        def __init__(self, *, swallow_cancel: bool = False) -> None:
            self._swallow_cancel = swallow_cancel

        # 挂起等待取消信号或二次 SIGINT 强退
        async def stream(
            self,
            context: Context,
            options: StreamOptions | None = None,
        ) -> AsyncIterator[AssistantMessageEvent]:
            del context, options
            if self._swallow_cancel:
                second_sig_started.set()
                try:
                    await release_swallow.wait()
                except asyncio.CancelledError:
                    await release_swallow.wait()
                    raise
            else:
                started_ev.set()
                await asyncio.sleep(30.0)
            yield StreamDone(reason="stop", message=AssistantMessage.from_text("never"))

        # 兼容关闭协议
        async def aclose(self) -> None:
            return None

    app = await AssistantApp.create(
        data_root=tmp_path / "data_sig",
        llm=_BlockingAsyncCliLLM(swallow_cancel=False),
        auto_consolidate=False,
        auto_compact=False,
    )
    out_buf = io.StringIO()
    channel = CLIChannel(app=app, chat_id="cli", output_stream=out_buf)
    assert isinstance(channel, ChannelAdapter)
    runtime = AssistantRuntime(app, start_scheduler=False, start_watchman=False)
    runtime.register_channel(channel)
    orig_handler = signal.getsignal(signal.SIGINT)

    observed_aborts: list[TurnAbortRequested] = []

    # 监听总线 TurnAbortRequested 事件验证原生信号驱动精准取消
    def _record_abort(ev: BaseEvent) -> None:
        if isinstance(ev, TurnAbortRequested):
            observed_aborts.append(ev)

    app.bus.subscribe(TurnAbortRequested, _record_abort)

    try:
        await runtime.start(install_signals=False)

        # 1) 首次真实 SIGINT：经 loop.add_signal_handler 发射 TurnAbortRequested，毫秒级中止回合、零脏写并还原信号处理器
        # 待模型进入流式阻塞后向本进程发送真实 SIGINT
        async def _send_first_sigint() -> None:
            await asyncio.wait_for(started_ev.wait(), timeout=2.0)
            os.kill(os.getpid(), signal.SIGINT)

        sig_task = asyncio.create_task(_send_first_sigint())
        t0 = time.monotonic()
        outcome = await channel.send_user_message("执行长时间任务")
        await sig_task
        assert (time.monotonic() - t0) < 1.0
        assert isinstance(outcome, TurnError)
        assert outcome.aborted is True
        assert len(observed_aborts) == 1
        assert observed_aborts[0].chat_id == "cli"
        assert observed_aborts[0].clear_pending is True
        assert observed_aborts[0].target_correlation_id != ""
        assert "已中断本轮回复" in out_buf.getvalue()
        assert await app.state.count_messages("cli") == 0
        assert signal.getsignal(signal.SIGINT) is orig_handler

        # 2) 二次真实 SIGINT：立即触发 KeyboardInterrupt 打破阻塞并恢复原信号处理器
        app.llm = _BlockingAsyncCliLLM(swallow_cancel=True)

        # 连续两次发送 SIGINT 触发强制中断路径
        async def _send_double_sigint() -> None:
            await asyncio.wait_for(second_sig_started.wait(), timeout=2.0)
            os.kill(os.getpid(), signal.SIGINT)
            await asyncio.sleep(0.03)
            os.kill(os.getpid(), signal.SIGINT)

        sig2_task = asyncio.create_task(_send_double_sigint())
        try:
            with pytest.raises(KeyboardInterrupt):
                await channel.send_user_message("忽略首次取消的任务")
            await sig2_task
        finally:
            release_swallow.set()
        assert signal.getsignal(signal.SIGINT) is orig_handler

        # 3) 平台不支持 add_signal_handler 时优雅降级不崩退
        loop = asyncio.get_running_loop()

        # 模拟不支持信号注册的运行环境
        def _unsupported_signal(*_a: object, **_kw: object) -> None:
            raise NotImplementedError("signals unsupported")

        with monkeypatch.context() as mp:
            mp.setattr(loop, "add_signal_handler", _unsupported_signal)
            # 即时完成模型验证降级路径下对话仍可正常完成
            class _QuickLLM:
                last_usage = None

                # 立即产出单条回复
                async def stream(
                    self,
                    context: Context,
                    options: StreamOptions | None = None,
                ) -> AsyncIterator[AssistantMessageEvent]:
                    del context, options
                    yield StreamDone(reason="stop", message=AssistantMessage.from_text("ok"))

                # 兼容关闭协议
                async def aclose(self) -> None:
                    return None

            app.llm = _QuickLLM()
            res_ok = await channel.send_user_message("降级路径测试")
            assert getattr(res_ok, "reply", "") == "ok"
        assert signal.getsignal(signal.SIGINT) is orig_handler
    finally:
        await runtime.aclose()


# 测试 7（Layer 3/Web，待 Phase 4 迁移）：Web 服务 POST /api/chat/abort 打断在途 SSE 流与安全守卫
def test_web_chat_abort_endpoint_and_security_boundaries(tmp_path: Path) -> None:
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    from personal_assistant.assistant.app import AssistantApp
    from scripts.web_chat import create_web_server

    stream_entered = threading.Event()
    blocking_entered = threading.Event()

    # 阻塞直到取消触发的最小模型桩
    class _WebBlockingLLM:
        last_usage = None

        # 根据用户输入阻塞等待取消信号
        def stream(self, context: Context, options: StreamOptions | None = None) -> Iterator[object]:
            sig = getattr(options, "abort_signal", None)
            last_msg = context.messages[-1].content if context.messages else ""
            yield StreamStart(partial=AssistantMessage())
            yield TextStart(content_index=0, partial=AssistantMessage())
            yield TextDelta(content_index=0, text="思考中", partial=AssistantMessage.from_text("思考中"))
            if "sync-block" in str(last_msg):
                blocking_entered.set()
            else:
                stream_entered.set()
            assert sig is not None
            sig.wait(timeout=5.0)
            reason = sig.reason or "用户已停止生成"
            yield StreamError(
                reason="aborted",
                message=AssistantMessage(stop_reason="aborted", error_message=reason),
                error_message=reason,
            )

        # 同步占位
        def complete(self, context: Context, options: StreamOptions | None = None) -> AssistantMessage:
            raise NotImplementedError

    app = AssistantApp(tmp_path / "data", llm=_WebBlockingLLM(), auto_consolidate=False)
    server = create_web_server(app, host="127.0.0.1", port=0, auth_token="secret-token")
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    auth_headers = {"Content-Type": "application/json", "Authorization": "Bearer secret-token"}

    try:
        with pytest.raises(HTTPError) as unauth:
            urlopen(
                Request(f"{base}/api/chat/abort", data=b'{"chat_id":"web"}', headers={"Content-Type": "application/json"}, method="POST"),
                timeout=3,
            )
        assert unauth.value.code == 401

        with pytest.raises(HTTPError) as cross_origin:
            urlopen(
                Request(
                    f"{base}/api/chat/abort",
                    data=b'{"chat_id":"web"}',
                    headers={**auth_headers, "Origin": "http://evil.example"},
                    method="POST",
                ),
                timeout=3,
            )
        assert cross_origin.value.code == 403

        sse_frames: list[dict[str, object]] = []

        # 读取 SSE 响应帧直至流结束
        def _consume_sse() -> None:
            req = Request(
                f"{base}/api/chat/stream",
                data=json.dumps({"message": "长任务", "chat_id": "w1"}).encode("utf-8"),
                headers=auth_headers,
                method="POST",
            )
            with urlopen(req, timeout=5) as resp:
                for raw in resp:
                    line = raw.decode("utf-8").strip()
                    if line.startswith("data:"):
                        sse_frames.append(json.loads(line[5:].strip()))

        t_sse = threading.Thread(target=_consume_sse, daemon=True)
        t_sse.start()
        assert stream_entered.wait(timeout=2.0)

        t0 = time.monotonic()
        abort_req = Request(
            f"{base}/api/chat/abort",
            data=json.dumps({"chat_id": "w1"}).encode("utf-8"),
            headers=auth_headers,
            method="POST",
        )
        with urlopen(abort_req, timeout=3) as abort_resp:
            abort_body = json.loads(abort_resp.read().decode("utf-8"))
        t_sse.join(timeout=2.0)
        assert (time.monotonic() - t0) < 1.0
        assert abort_body == {"ok": True, "chat_id": "w1", "aborted": True}
        assert any(f.get("type") == "text_delta" for f in sse_frames)
        assert sse_frames[-1]["type"] == "aborted"
        assert app.state.count_messages("w1") == 0

        sync_status: list[tuple[int, dict[str, object]]] = []

        # 调用同步 /api/chat 并记录返回的 HTTP 状态码与体
        def _call_sync_chat() -> None:
            req = Request(
                f"{base}/api/chat",
                data=json.dumps({"message": "sync-block", "chat_id": "w2"}).encode("utf-8"),
                headers=auth_headers,
                method="POST",
            )
            try:
                with urlopen(req, timeout=5) as resp:
                    sync_status.append((resp.status, json.loads(resp.read().decode("utf-8"))))
            except HTTPError as err:
                sync_status.append((err.code, json.loads(err.read().decode("utf-8"))))

        t_sync = threading.Thread(target=_call_sync_chat, daemon=True)
        t_sync.start()
        assert blocking_entered.wait(timeout=2.0)
        with urlopen(
            Request(
                f"{base}/api/chat/abort",
                data=json.dumps({"chat_id": "w2"}).encode("utf-8"),
                headers=auth_headers,
                method="POST",
            ),
            timeout=3,
        ) as resp2:
            assert json.loads(resp2.read().decode("utf-8"))["aborted"] is True
        t_sync.join(timeout=2.0)
        assert len(sync_status) == 1
        assert sync_status[0][0] == 409
        assert sync_status[0][1]["aborted"] is True

        html = (Path(__file__).resolve().parent.parent / "scripts" / "web_ui.html").read_text(encoding="utf-8")
        assert 'id="btnStop"' in html
        assert "/api/chat/abort" in html
    finally:
        server.shutdown()
        server.server_close()
        srv_thread.join(timeout=2.0)
        app.close()
