"""纯异步后台会话调度器（AsyncBackgroundRunner）、周期巡检循环（AsyncPeriodicLoop）与流消费器单元测试。"""
from __future__ import annotations

import asyncio
import io
from collections.abc import AsyncIterator

import pytest

from personal_assistant.agent.plugins import TaskEvent
from personal_assistant.ai import (
    AssistantMessage,
    AssistantMessageEvent,
    Context,
    StreamDone,
    StreamError,
    StreamOptions,
    TextDelta,
    TokenUsage,
    UserMessage,
)
from personal_assistant.assistant.async_bg_runner import (
    AsyncBackgroundRunner,
    AsyncPeriodicLoop,
    complete_via_stream,
)


# 测试 AsyncBackgroundRunner 同会话互斥、跨会话并发、指数退避与过期淘汰、TaskEvent fail-open 与 CancelledError 干净退场
async def test_async_background_runner_exclusion_backoff_eviction_and_clean_cancel() -> None:
    now = [100.0]
    started = asyncio.Event()
    release = asyncio.Event()
    events: list[tuple[str, TaskEvent]] = []
    completed: list[str] = []
    attempts: dict[str, int] = {}

    # 判定当前会话是否仍有待处理任务
    async def _has_work(cid: str) -> bool:
        await asyncio.sleep(0)
        return cid != "empty"

    # 模拟不同会话的后台执行路径：slow 挂起等取消，flaky 首次失败并带敏感串、二次成功，ok 立即成功
    async def _run(cid: str) -> str | None:
        attempts[cid] = attempts.get(cid, 0) + 1
        if cid == "slow":
            started.set()
            await release.wait()
            return "slow-done"
        if cid == "flaky":
            if attempts[cid] == 1:
                raise RuntimeError("upstream failed with sk-proj-SECRET999999999")
            return "flaky-ok"
        return f"done:{cid}"

    # 记录事件并在指定会话故意抛异常验证 fail-open 隔离
    async def _on_event(cid: str, ev: TaskEvent) -> None:
        events.append((cid, ev))
        if cid == "ok-boom":
            raise RuntimeError("observer exploded")

    runner: AsyncBackgroundRunner[str] = AsyncBackgroundRunner(
        kind="consolidation",
        task_prefix="test-bg",
        has_work_fn=_has_work,
        run_fn=_run,
        result_to_dict=lambda res: {"value": res},
        result_details=lambda res: {"len": len(res)},
        usage_fn=lambda: TokenUsage(prompt_tokens=10, completion_tokens=5),
        on_event=_on_event,
        clock=lambda: now[0],
        base_backoff_seconds=2.0,
        max_failures_tracked=3,
    )

    # 1. 空任务会话不拉起；正常会话完成后清空在途集合并广播 TaskEvent（observer 崩溃不影响清理）
    assert await runner.maybe_schedule("empty") is False
    assert await runner.maybe_schedule("ok-boom", on_complete=lambda r: completed.append(r)) is True
    await runner.wait(timeout=2.0)
    assert completed == ["done:ok-boom"]
    assert runner.status()["running_sessions"] == []
    assert runner.status()["last_result"] == {"value": "done:ok-boom"}
    assert len(events) == 1 and events[0][0] == "ok-boom" and events[0][1].error is None

    # 2. 失败记录脱敏错误与指数退避，冷却期内跳过，冷却过期后恢复成功并清零退避
    assert await runner.maybe_schedule("flaky") is True
    await runner.wait(timeout=2.0)
    st_fail = runner.status()
    assert st_fail["backoff_sessions"] == 1
    assert "sk-proj-SECRET" not in str(st_fail["last_error"])
    assert "sk-***" in str(st_fail["last_error"])
    now[0] = 101.0
    assert await runner.maybe_schedule("flaky") is False
    now[0] = 102.0
    assert await runner.maybe_schedule("flaky") is True
    await runner.wait(timeout=2.0)
    assert runner.status()["backoff_sessions"] == 0
    assert runner.status()["last_error"] is None

    # 3. 同会话在途互斥：slow 运行中重复调度被拒绝，但其他会话并发执行不受影响；aclose() 干净取消且不污染退避表
    assert await runner.maybe_schedule("slow") is True
    await asyncio.wait_for(started.wait(), timeout=2.0)
    assert await runner.maybe_schedule("slow") is False
    assert runner.status()["running_sessions"] == ["slow"]

    assert await runner.maybe_schedule("parallel") is True
    await asyncio.wait_for(runner._tasks["parallel"], timeout=2.0)  # noqa: SLF001
    assert runner.status()["last_result"] == {"value": "done:parallel"}

    await runner.aclose(timeout=2.0)
    assert runner.status()["running_sessions"] == []
    assert runner.status()["backoff_sessions"] == 0
    assert runner.status()["last_error"] is None
    # 关闭后拒绝任何新派发
    assert await runner.maybe_schedule("after-close") is False


# 测试 AsyncPeriodicLoop 立即 wake() 唤醒、异常脱敏隔离、aclose() 零延迟取消在途巡检与参数校验
async def test_async_periodic_loop_wake_error_isolation_and_clean_aclose() -> None:
    with pytest.raises(ValueError, match="poll_interval"):
        AsyncPeriodicLoop(poll_interval=0, task_name="bad", log_prefix="bad")

    log_buf = io.StringIO()
    ticks: list[int] = []
    third_entered = asyncio.Event()
    third_cancelled = asyncio.Event()

    # 第 1 轮抛含密钥异常，第 2 轮被 wake() 立刻触发，第 3 轮挂起等待 aclose() 取消
    async def _tick() -> None:
        idx = len(ticks) + 1
        ticks.append(idx)
        if idx == 1:
            raise RuntimeError("transient probe error Bearer tok-secret-xyz")
        if idx == 3:
            third_entered.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                third_cancelled.set()
                raise

    loop_runner = AsyncPeriodicLoop(
        poll_interval=60.0,
        task_name="test-periodic",
        log_prefix="scheduler",
        tick_fn=_tick,
        log_stream=log_buf,
    )
    loop_runner.start()
    # 幂等二次 start 不会创建第二个任务
    loop_runner.start()
    await asyncio.sleep(0.02)
    assert ticks == [1]
    assert "tok-secret-xyz" not in log_buf.getvalue()
    assert "Bearer ***" in log_buf.getvalue()

    # 无需等待 60s poll_interval，调用 wake() 后立即进入第 2 轮
    loop_runner.wake()
    await asyncio.sleep(0.02)
    assert ticks == [1, 2]

    # 再次 wake() 进入第 3 轮挂起态，调用 aclose() 立即以 CancelledError 中止并在 <0.5s 干净退出
    loop_runner.wake()
    await asyncio.wait_for(third_entered.wait(), timeout=2.0)
    await asyncio.wait_for(loop_runner.aclose(timeout=2.0), timeout=1.0)
    assert third_cancelled.is_set() is True
    assert loop_runner.is_running is False
    # 停机后拒绝再次 start
    loop_runner.start()
    assert loop_runner.is_running is False


# 测试 complete_via_stream 正常收包、StreamError 转 RuntimeError 及取消时确定性关闭底层异步生成器
async def test_complete_via_stream_done_error_and_cancel_closes_iterator() -> None:
    closed_flag = [False]
    yielded_first = asyncio.Event()

    # 模拟实现 ModelInvoker.stream() 的流式模型客户端
    class _StreamingStub:
        last_usage: TokenUsage | None = None

        # 按预设模式吐出流式事件并在 finally 记录是否被正确关闭
        def __init__(self, mode: str) -> None:
            self._mode = mode

        # 异步产出流式事件
        async def stream(
            self,
            context: Context,
            options: StreamOptions | None = None,
        ) -> AsyncIterator[AssistantMessageEvent]:
            del context, options
            try:
                if self._mode == "done":
                    msg = AssistantMessage.from_text("ok", stop_reason="stop")
                    yield TextDelta(content_index=0, text="ok", partial=msg)
                    yield StreamDone(
                        reason="stop",
                        message=msg,
                        usage=TokenUsage(prompt_tokens=12, completion_tokens=3),
                    )
                elif self._mode == "error":
                    yield StreamError(
                        reason="error",
                        message=AssistantMessage(),
                        error_message="upstream 502",
                    )
                else:
                    msg = AssistantMessage.from_text("part", stop_reason=None)
                    yield TextDelta(content_index=0, text="part", partial=msg)
                    yielded_first.set()
                    await asyncio.Future()
            finally:
                if self._mode == "hang":
                    closed_flag[0] = True

        # 满足 ModelInvoker 协议
        async def complete(
            self,
            context: Context,
            options: StreamOptions | None = None,
        ) -> AssistantMessage:
            msg, _ = await complete_via_stream(self, context, options)
            return msg

        # 空关闭
        async def aclose(self) -> None:
            return None

    ctx = Context(messages=(UserMessage("hi"),))
    msg, usage = await complete_via_stream(_StreamingStub("done"), ctx)
    assert msg.text == "ok"
    assert usage == TokenUsage(prompt_tokens=12, completion_tokens=3)

    with pytest.raises(RuntimeError, match="upstream 502"):
        await complete_via_stream(_StreamingStub("error"), ctx)

    task = asyncio.create_task(complete_via_stream(_StreamingStub("hang"), ctx))
    await asyncio.wait_for(yielded_first.wait(), timeout=2.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert closed_flag[0] is True
