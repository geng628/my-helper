"""长耗时工具 ToolUpdate 增量进度流确定性单测：覆盖流式顺序、有界限频、转后台解绑、前后置 fail-closed 边界与 App 帧转换。"""
from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator, Mapping
from pathlib import Path

from personal_assistant.agent import (
    AfterToolCallOverride,
    BeforeToolCallDecision,
    ToolCallContext,
    ToolExecutionResult,
    ToolRegistry,
    ToolStart,
    ToolStep,
    ToolUpdate,
    TurnEnd,
    iter_react,
    tool,
)
from personal_assistant.ai import (
    AbortController,
    AssistantMessage,
    Context,
    StreamDone,
    StreamError,
    StreamOptions,
    ToolCall,
    UserMessage,
)
from personal_assistant.assistant.app import AssistantApp
from plugins.tools.shell_tools import (
    SandboxProcessManager,
    ShellPolicy,
    _ThrottledOutputEmitter,
    execute_safe_command,
    run_command,
)


# 最小假模型客户端：按预定回合依次产出工具调用或最终文本答复
class _ScriptedLLM:
    last_usage = None

    # 初始化各轮预定回复消息序列
    def __init__(self, messages: list[AssistantMessage]) -> None:
        self._messages = list(messages)

    # 流式产出单轮 StreamDone 事件
    def stream(
        self, context: Context, options: StreamOptions | None = None
    ) -> Iterator[StreamDone]:
        del context, options
        msg = self._messages.pop(0)
        yield StreamDone(reason="toolUse" if msg.tool_calls else "stop", message=msg)

    # 同步返回单轮助手消息
    def complete(
        self, context: Context, options: StreamOptions | None = None
    ) -> AssistantMessage:
        del context, options
        return self._messages.pop(0)


# 验证 iter_react 边执行长耗时工具边产出 ToolUpdate，严格保证 ToolStart -> ToolUpdate+ -> ToolStep -> TurnEnd 顺序与解绑隔离
def test_iter_react_streams_tool_updates_and_detaches_after_completion() -> None:
    leaked_cb_holder: list[object] = []

    # 模拟长耗时工具：分阶段推送进度并保留回调引用以验证结束后已解绑
    @tool(description="增量任务", parameters={"task": "任务名"}, label="慢任务")
    def slow_job(task: str, *, on_tool_update: object = None) -> str:
        assert callable(on_tool_update)
        leaked_cb_holder.append(on_tool_update)
        on_tool_update(f"stage1:{task}\n", stream="stdout")
        time.sleep(0.03)
        on_tool_update(f"stage2:{task}\n", stream="stderr", details={"pct": 50})
        return f"done:{task}"

    llm = _ScriptedLLM(
        [
            AssistantMessage(
                blocks=(ToolCall(id="call-1", name="slow_job", arguments='{"task": "build"}'),),
                stop_reason="toolUse",
            ),
            AssistantMessage.from_text("构建已完成", stop_reason="stop"),
        ]
    )
    reg = ToolRegistry(slow_job)
    events = list(iter_react(llm, Context(messages=(UserMessage("run"),)), reg))

    types_order = [type(ev) for ev in events]
    start_idx = types_order.index(ToolStart)
    update_indices = [idx for idx, tp in enumerate(types_order) if tp is ToolUpdate]
    step_idx = types_order.index(ToolStep)
    end_idx = types_order.index(TurnEnd)

    assert len(update_indices) == 2
    assert start_idx < update_indices[0] < update_indices[1] < step_idx < end_idx

    u1, u2 = events[update_indices[0]], events[update_indices[1]]
    assert isinstance(u1, ToolUpdate) and isinstance(u2, ToolUpdate)
    assert u1.tool == "slow_job" and u1.call_id == "call-1" and u1.label == "慢任务"
    assert u1.chunk == "stage1:build\n" and u1.stream == "stdout"
    assert u2.chunk == "stage2:build\n" and u2.stream == "stderr" and u2.details == {"pct": 50}
    assert u2.elapsed_ms >= u1.elapsed_ms >= 0.0

    # 工具返回后再次调用残留的 on_tool_update 必须静默丢弃且绝不抛错
    assert len(leaked_cb_holder) == 1
    cb = leaked_cb_holder[0]
    assert callable(cb)
    cb("late-chunk-must-be-ignored")


# 验证并发批中支持 ToolUpdate 的工具边跑边吐进度，且 Stage 3 仍严格按模型原序发射 ToolStep，单块受长度上限约束
def test_iter_react_parallel_tool_updates_preserve_step_order_and_bound_chunks() -> None:
    barrier = threading.Barrier(2, timeout=2.0)

    # 并发只读工具：推送超长分片以验证单块截断上限，并交错完成以验证 ToolStep 仍按模型原序输出
    @tool(description="并发流工具", parameters={"name": "标识"}, parallel=True)
    def par_stream(name: str, *, on_tool_update: object = None) -> str:
        assert callable(on_tool_update)
        barrier.wait()
        if name == "first":
            time.sleep(0.04)
            on_tool_update("A" * 5000, stream="stdout")
        else:
            on_tool_update("B-fast", stream="stdout")
        return f"res:{name}"

    llm = _ScriptedLLM(
        [
            AssistantMessage(
                blocks=(
                    ToolCall(id="c1", name="par_stream", arguments='{"name": "first"}'),
                    ToolCall(id="c2", name="par_stream", arguments='{"name": "second"}'),
                ),
                stop_reason="toolUse",
            ),
            AssistantMessage.from_text("all ok", stop_reason="stop"),
        ]
    )
    reg = ToolRegistry(par_stream)
    events = list(iter_react(llm, Context(messages=(UserMessage("go"),)), reg, max_parallel_tools=2))

    updates = [ev for ev in events if isinstance(ev, ToolUpdate)]
    steps = [ev for ev in events if isinstance(ev, ToolStep)]
    assert len(updates) == 2
    assert all(len(u.chunk) <= 2048 for u in updates)
    # 即使 second 先完成，ToolStep 仍严格按 c1 -> c2 原序提交，守护 KV Cache 前缀确定性
    assert [s.call_id for s in steps] == ["c1", "c2"]
    assert [s.observation for s in steps] == ["res:first", "res:second"]


# 验证 fail-closed 前后置钩子边界与 fail-open ToolUpdate 彻底隔离，且协同取消可立即中止流式工具
def test_tool_updates_preserve_fail_closed_hooks_and_abort_signal() -> None:
    ran = {"count": 0}

    # 支持增量回调的工具，用于验证前置拦截时零执行、后置覆盖时严格生效
    @tool(description="受控工具", parameters={"arg": "参数"})
    def guarded_tool(arg: str, *, on_tool_update: object = None) -> str:
        ran["count"] += 1
        assert callable(on_tool_update)
        on_tool_update(f"running:{arg}")
        return f"ok:{arg}"

    reg = ToolRegistry(guarded_tool)

    # 1. before_tool_call 拦截：绝不执行工具、零 ToolUpdate
    llm_blocked = _ScriptedLLM(
        [
            AssistantMessage(
                blocks=(ToolCall(id="cb1", name="guarded_tool", arguments='{"arg": "x"}'),),
                stop_reason="toolUse",
            ),
            AssistantMessage.from_text("blocked handled", stop_reason="stop"),
        ]
    )

    # 前置安全钩子直接拦截
    def _block_hook(ctx: ToolCallContext) -> BeforeToolCallDecision:
        del ctx
        return BeforeToolCallDecision(block=True, reason="策略拦截")

    ev_blocked = list(
        iter_react(
            llm_blocked,
            Context(messages=(UserMessage("hi"),)),
            reg,
            before_tool_call=_block_hook,
        )
    )
    assert ran["count"] == 0
    assert not any(isinstance(ev, ToolUpdate) for ev in ev_blocked)
    steps_blocked = [ev for ev in ev_blocked if isinstance(ev, ToolStep)]
    assert len(steps_blocked) == 1 and steps_blocked[0].is_error is True

    # 2. after_tool_call 覆盖/异常仍严格 fail-closed
    llm_after = _ScriptedLLM(
        [
            AssistantMessage(
                blocks=(ToolCall(id="ca1", name="guarded_tool", arguments='{"arg": "y"}'),),
                stop_reason="toolUse",
            ),
            AssistantMessage.from_text("after handled", stop_reason="stop"),
        ]
    )

    # 后置钩子覆盖为错误结果
    def _after_override(ctx: ToolCallContext, res: ToolExecutionResult) -> AfterToolCallOverride:
        del ctx, res
        return AfterToolCallOverride(content="错误：后置审计拒绝", is_error=True)

    ev_after = list(
        iter_react(
            llm_after,
            Context(messages=(UserMessage("hi"),)),
            reg,
            after_tool_call=_after_override,
        )
    )
    assert ran["count"] == 1
    assert any(isinstance(ev, ToolUpdate) for ev in ev_after)
    steps_after = [ev for ev in ev_after if isinstance(ev, ToolStep)]
    assert len(steps_after) == 1 and steps_after[0].is_error is True
    assert steps_after[0].observation == "错误：后置审计拒绝"

    # 3. abort_signal 协同取消可立即打断长耗时流式工具
    ctrl = AbortController()
    started = threading.Event()

    # 阻塞等待取消信号的流式工具
    @tool(description="可取消工具", parameters={})
    def abortable_tool(*, abort_signal: object = None, on_tool_update: object = None) -> str:
        assert callable(on_tool_update)
        on_tool_update("booting")
        started.set()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if abort_signal is not None and getattr(abort_signal, "aborted", False):
                return "cancelled"
            time.sleep(0.01)
        return "timeout"

    reg_abort = ToolRegistry(abortable_tool)
    llm_abort = _ScriptedLLM(
        [
            AssistantMessage(
                blocks=(ToolCall(id="cab1", name="abortable_tool", arguments="{}"),),
                stop_reason="toolUse",
            )
        ]
    )

    # 在工具发出首帧后触发取消
    def _trigger_abort() -> None:
        assert started.wait(timeout=2.0)
        ctrl.abort("测试取消")

    ab_thread = threading.Thread(target=_trigger_abort, daemon=True)
    ab_thread.start()
    ev_abort = list(
        iter_react(
            llm_abort,
            Context(messages=(UserMessage("cancel me"),)),
            reg_abort,
            options=StreamOptions(abort_signal=ctrl.signal),
        )
    )
    ab_thread.join(timeout=2.0)
    assert any(isinstance(ev, StreamError) and ev.reason == "aborted" for ev in ev_abort)


# 验证限频有界发射器能正确处理跨字节 UTF-8 中文分片、时间节流与解绑后静默拒收
def test_throttled_output_emitter_utf8_throttling_and_detach() -> None:
    emitted: list[tuple[str, str]] = []

    # 收集发射出的增量块与通道名
    def _cb(chunk: str, *, stream: str = "stdout") -> None:
        emitted.append((stream, chunk))

    emitter = _ThrottledOutputEmitter(_cb, stream="stdout", min_interval_s=0.2, max_chunk_chars=64)
    # 将多字节中文拆成单字节喂入，绝不应出现 UTF-8 解码乱码替换符
    raw_cn = "你好世界增量进度".encode("utf-8")
    emitter.feed_bytes(raw_cn[:2])  # 不完整首字，不发射
    assert emitted == []
    emitter.feed_bytes(raw_cn[2:])  # 补齐首字后首次立刻发射
    assert len(emitted) == 1
    assert "\ufffd" not in emitted[0][1]
    assert emitted[0][1] == "你好世界增量进度"

    # 200ms 节流窗口内的短写入先缓冲，不立即发射；flush 时合并吐出
    emitter.feed_bytes(b"line-a\n")
    emitter.feed_bytes(b"line-b\n")
    assert len(emitted) == 1
    emitter.flush()
    assert len(emitted) == 2
    assert emitted[1] == ("stdout", "line-a\nline-b\n")

    # detach 后后续字节与 flush 均被彻底忽略
    emitter.detach()
    emitter.feed_bytes(b"after-detach")
    emitter.flush()
    assert len(emitted) == 2


# 验证 shell_tools 的 run_command 模式签名不暴露上下文键，前台流式输出工作，转入后台 execution_id 时彻底解绑
def test_shell_run_command_streams_foreground_and_detaches_on_background_transition(tmp_path: Path) -> None:
    # 1. Schema 不暴露内部上下文参数 on_tool_update / chat_id，但 accepted_context_keys 包含二者
    spec = getattr(run_command, "__agent_tool__")
    assert "on_tool_update" not in spec.parameters
    assert "chat_id" not in spec.parameters
    assert spec.accepted_context_keys is not None
    assert {"on_tool_update", "chat_id"} <= spec.accepted_context_keys

    # 2. 宿主机只读模式通过 execute_safe_command 也能透出 stdout 增量块
    sample_file = tmp_path / "hello.txt"
    sample_file.write_text("host-readonly-line\n", encoding="utf-8")
    host_chunks: list[str] = []
    policy = ShellPolicy(project_root=tmp_path, cwd=tmp_path)
    host_res = execute_safe_command(
        f"cat {sample_file.name}",
        policy,
        on_tool_update=lambda chunk, **_kw: host_chunks.append(chunk),
    )
    assert host_res.is_error is False
    assert "host-readonly-line" in "".join(host_chunks)

    # 3. 沙箱模式前台同步命令：边跑边收到增量块
    mgr = SandboxProcessManager()
    try:
        fg_chunks: list[str] = []
        fg_res = mgr.start_command(
            "printf 'step1\\n'; sleep 0.3; printf 'step2\\n'",
            cwd=tmp_path,
            yield_time_ms=5000,
            on_tool_update=lambda chunk, **_kw: fg_chunks.append(chunk),
        )
        assert fg_res.status == "completed" and fg_res.exit_code == 0
        joined_fg = "".join(fg_chunks)
        assert "step1" in joined_fg and "step2" in joined_fg
        assert len(fg_chunks) >= 2

        # 4. 前台命令超过 yield_time_ms 转入后台 execution_id 后必须立刻解绑，后续输出绝不再发 on_tool_update
        bg_transition_chunks: list[str] = []
        trans_res = mgr.start_command(
            "printf 'before_yield\\n'; sleep 0.4; printf 'after_yield_must_not_stream\\n'",
            cwd=tmp_path,
            yield_time_ms=120,
            on_tool_update=lambda chunk, **_kw: bg_transition_chunks.append(chunk),
        )
        assert trans_res.status == "running" and trans_res.execution_id is not None
        snapshot_count = len(bg_transition_chunks)
        # 等待后台进程打印完后半段并退出
        tail_res = mgr.read_output(trans_res.execution_id, wait_seconds=3.0)
        if tail_res.status == "running":
            tail_res = mgr.read_output(trans_res.execution_id, wait_seconds=3.0)
        assert "after_yield_must_not_stream" not in "".join(bg_transition_chunks)
        assert len(bg_transition_chunks) == snapshot_count

        # 5. run_in_background=True 透传 chat_id 到 on_complete 载荷且不触发 on_tool_update
        completed_payloads: list[dict[str, object]] = []
        done_ev = threading.Event()

        # 记录后台任务完成回调载荷
        def _on_complete(payload: dict[str, object]) -> None:
            completed_payloads.append(payload)
            done_ev.set()

        bg_updates: list[str] = []
        res_bg = run_command(
            "echo bg-ok",
            run_in_background="true",
            yield_time_ms="50",
            data_root=tmp_path,
            shell_config={"sandbox_shell": True},
            sandbox_manager=mgr,
            on_task_complete=_on_complete,
            chat_id="web-session-9",
            on_tool_update=lambda chunk, **_kw: bg_updates.append(chunk),
        )
        assert res_bg.is_error is False
        assert bg_updates == []
        assert done_ev.wait(timeout=3.0)
        assert len(completed_payloads) == 1
        assert completed_payloads[0]["chat_id"] == "web-session-9"
    finally:
        mgr.close()


# 验证 AssistantApp.stream_chat 将 ToolUpdate 转换为脱敏 tool_execution_update 帧并保持回合规整落库
def test_assistant_app_stream_chat_emits_redacted_tool_execution_update(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir(parents=True)

    # 构造带自定义流式工具调用的脚本模型
    llm = _ScriptedLLM(
        [
            AssistantMessage(
                blocks=(ToolCall(id="tc-1", name="live_demo", arguments='{"msg": "ok"}'),),
                stop_reason="toolUse",
            ),
            AssistantMessage.from_text("全部完成", stop_reason="stop"),
        ]
    )
    app = AssistantApp(
        data_root=tmp_path / "data",
        llm=llm,
        auto_consolidate=False,
        auto_compact=False,
    )

    # 向注册表挂载测试流式工具（推送含敏感密钥形态的分片以验证脱敏）
    @tool(description="测试流式输出", parameters={"msg": "文本"}, label="实时演示")
    def live_demo(msg: str, *, on_tool_update: object = None) -> str:
        assert callable(on_tool_update)
        on_tool_update(f"progress:{msg} sk-leakedtoken123", stream="stdout")
        return f"final:{msg}"

    app.tools.register(live_demo)
    try:
        frames = list(app.stream_chat("运行实时工具", chat_id="web-live"))
        update_frames = [f for f in frames if f.get("type") == "tool_execution_update"]
        assert len(update_frames) == 1
        uf = update_frames[0]
        assert uf["tool"] == "live_demo"
        assert uf["call_id"] == "tc-1"
        assert uf["label"] == "实时演示"
        assert uf["stream"] == "stdout"
        assert "progress:ok" in str(uf["chunk"])
        assert "sk-leakedtoken123" not in str(uf["chunk"])
        assert "sk-***" in str(uf["chunk"])
        done_frames = [f for f in frames if f.get("type") == "done"]
        assert len(done_frames) == 1 and done_frames[0]["reply"] == "全部完成"
        # 验证 JSON 可正常序列化
        assert json.dumps(uf, ensure_ascii=False)
    finally:
        app.close()
