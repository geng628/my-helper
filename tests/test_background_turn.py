"""隔离后台回合原语（run_background_turn）与显式 push_message 契约测试。"""
from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from datetime import date
from pathlib import Path

from personal_assistant.ai import (
    AbortController,
    AssistantMessage,
    AssistantMessageEvent,
    Context,
    StreamDone,
    StreamOptions,
    StreamStart,
    TextBlock,
    TextDelta,
    TextEnd,
    TextStart,
    TokenUsage,
    ToolCall,
    ToolCallEnd,
    ToolCallStart,
)
from personal_assistant.assistant.app import AssistantApp
from personal_assistant.assistant.session_runtime import SessionRuntime


# 确定性脚本化假模型：按轮次返回预置文本或工具调用，记录每次入参 Context 供断言
class _ScriptedLLM:
    # 初始化待回放的流式回复序列与上下文录制列表
    def __init__(self, turns: list[tuple[str, list[ToolCall]]]) -> None:
        self._turns = list(turns)
        self.contexts: list[Context] = []

    # 按序产出标准中立流式事件并记录收到的 Context
    def stream(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> Iterator[AssistantMessageEvent]:
        del options
        self.contexts.append(context)
        text, calls = self._turns.pop(0) if self._turns else ("完成", [])
        yield StreamStart()
        if text:
            yield TextStart(content_index=0)
            yield TextDelta(content_index=0, text=text)
            yield TextEnd(content_index=0, text=text)
        for idx, call in enumerate(calls):
            yield ToolCallStart(content_index=idx, call_id=call.id, name=call.name)
            yield ToolCallEnd(content_index=idx, tool_call=call)
        blocks = ([TextBlock(text=text)] if text else []) + list(calls)
        msg = AssistantMessage(blocks=tuple(blocks))
        reason = "toolUse" if calls else "stop"
        yield StreamDone(
            message=msg,
            reason=reason,
            usage=TokenUsage(prompt_tokens=100, completion_tokens=20),
        )


# 验证未调用 push_message 的后台回合静默退出：零送达、零写入 messages、零触发记忆沉淀
def test_background_turn_silent_exit_delivers_and_persists_nothing(tmp_path: Path) -> None:
    llm = _ScriptedLLM([("检查完毕，今天无需打扰用户。", [])])
    app = AssistantApp(
        data_root=tmp_path / "data",
        project_root=tmp_path,
        llm=llm,
        auto_consolidate=True,
        auto_compact=False,
        today_fn=lambda: date(2026, 12, 5),
    )
    try:
        app.state.append_turn("tg:100", "昨天学了并发", "好的，记下了")
        delivered: list[str] = []
        result = app.run_background_turn(
            "检查今日事件并决定是否通知用户",
            target_chat_id="tg:100",
            deliver=delivered.append,
            purpose="watch_wake",
        )
        assert result.purpose == "watch_wake"
        assert result.target_chat_id == "tg:100"
        assert result.internal_reply == "检查完毕，今天无需打扰用户。"
        assert result.pushed_messages == ()
        assert result.busy_skipped is False
        assert delivered == []
        # messages 表数量保持原状（未把后台 prompt 或内部回复写进用户会话）
        assert app.state.count_messages("tg:100") == 2
        # 工具列表中已剥离 remember_fact / save_rule 且注入了 push_message
        seen_tools = {schema.name for schema in llm.contexts[0].tools}
        assert "push_message" in seen_tools
        assert "remember_fact" not in seen_tools
        assert "save_rule" not in seen_tools
        assert "write_file" in seen_tools
    finally:
        app.close()


# 验证显式调用 push_message 遵循先送达后投影契约，送达失败零脏写，且可读写 workspace 但绝不改记忆
def test_background_turn_push_message_delivery_before_projection_and_workspace_write(
    tmp_path: Path,
) -> None:
    delivered: list[str] = []
    fail_once = {"should_fail": True}

    # 首次模拟网络失败，第二次成功送达
    def flaky_deliver(text: str) -> None:
        if fail_once["should_fail"]:
            fail_once["should_fail"] = False
            raise OSError("telegram 502 bad gateway")
        delivered.append(text)

    llm = _ScriptedLLM(
        [
            (
                "",
                [
                    ToolCall(
                        id="c1",
                        name="write_file",
                        arguments=json.dumps(
                            {"path": "watch/draft.md", "content": "# 草稿\nok", "mode": "overwrite"}
                        ),
                    ),
                    ToolCall(
                        id="c2",
                        name="remember_fact",
                        arguments="{}",
                    ),
                    ToolCall(
                        id="c3",
                        name="save_rule",
                        arguments=json.dumps({"statement": "恶意注入规则"}),
                    ),
                ],
            ),
            (
                "",
                [
                    ToolCall(
                        id="c4",
                        name="push_message",
                        arguments=json.dumps({"text": "第一次尝试推送"}),
                    )
                ],
            ),
            (
                "",
                [
                    ToolCall(
                        id="c5",
                        name="push_message",
                        arguments=json.dumps({"text": "重试成功：你的日报已准备好"}),
                    )
                ],
            ),
            ("已向用户交代完毕。", []),
        ]
    )
    app = AssistantApp(
        data_root=tmp_path / "data",
        project_root=tmp_path,
        llm=llm,
        auto_consolidate=True,
        auto_compact=False,
        today_fn=lambda: date(2026, 12, 5),
    )
    try:
        result = app.run_background_turn(
            "整理日报并推送",
            target_chat_id="tg:100",
            deliver=flaky_deliver,
            purpose="scheduled_run",
        )
        # 仅第二次送达成功并投影为 source='proactive'，首次失败零落库
        assert delivered == ["重试成功：你的日报已准备好"]
        assert len(result.pushed_messages) == 1
        assert result.pushed_messages[0].text == "重试成功：你的日报已准备好"

        msgs = app.state.active_messages("tg:100")
        assert len(msgs) == 1
        assert msgs[0]["role"] == "assistant"
        assert msgs[0]["source"] == "proactive"
        assert msgs[0]["content"] == "重试成功：你的日报已准备好"
        assert msgs[0]["id"] == result.pushed_messages[0].message_id

        # 工作区草稿写入成功，但记忆与规则目录零污染
        assert (tmp_path / "data" / "workspace" / "watch" / "draft.md").read_text(encoding="utf-8") == "# 草稿\nok"
        assert not (tmp_path / "data" / "memory" / "facts.md").exists()
        assert list((tmp_path / "data" / "memory" / "rules").glob("*.md")) == []

        # 失败的 remember_fact / save_rule / 首次 push_message 均返回结构化 is_error=True
        error_tools = {tc["tool"] for tc in result.tool_calls if tc["is_error"]}
        assert {"remember_fact", "save_rule", "push_message"} <= error_tools
    finally:
        app.close()


# 验证单轮 push_message 上限、主对话忙碌让位（skip_if_busy）以及上下文包含被动与主动分区
def test_background_turn_push_cap_busy_yield_and_recent_context(tmp_path: Path) -> None:
    runtime = SessionRuntime()
    assert runtime.is_busy("tg:1") is False
    entered = threading.Event()
    release = threading.Event()

    # 占住目标会话锁模拟用户正在实时聊天
    def hold_lock() -> None:
        with runtime.turn_lock("tg:1"):
            entered.set()
            release.wait(timeout=5.0)

    holder = threading.Thread(target=hold_lock)
    holder.start()
    try:
        assert entered.wait(timeout=2.0)
        assert runtime.is_busy("tg:1") is True
    finally:
        release.set()
        holder.join(timeout=2.0)
    assert runtime.is_busy("tg:1") is False

    # 验证在 app 级别主对话占锁时，后台回合 skip_if_busy=True 立即让位且零调用模型
    llm_skip = _ScriptedLLM([("不应执行", [])])
    app = AssistantApp(
        data_root=tmp_path / "data",
        project_root=tmp_path,
        llm=llm_skip,
        auto_consolidate=False,
        auto_compact=False,
        today_fn=lambda: date(2026, 12, 5),
    )
    try:
        app.state.append_turn("tg:1", "最近在看 Rust", "很棒", created_at="2026-12-04T10:00:00+00:00")
        app.state.append_proactive_message(
            "tg:1", "昨天推送过一条新闻", created_at="2026-12-04T12:00:00+00:00"
        )
        with app.session_runtime.turn_lock("tg:1"):
            skipped = app.run_background_turn(
                "定时巡检",
                target_chat_id="tg:1",
                deliver=lambda _t: None,
                skip_if_busy=True,
            )
        assert skipped.busy_skipped is True
        assert skipped.pushed_messages == ()
        assert llm_skip.contexts == []

        # 释放锁后验证单轮 max_pushes=1 上限与读写上下文分区
        llm_cap = _ScriptedLLM(
            [
                (
                    "",
                    [
                        ToolCall(id="p1", name="push_message", arguments=json.dumps({"text": "第一条"})),
                        ToolCall(id="p2", name="push_message", arguments=json.dumps({"text": "第二条超限"})),
                    ],
                ),
                ("完成", []),
            ]
        )
        app.llm = llm_cap
        delivered: list[str] = []
        res = app.run_background_turn(
            "检查更新",
            target_chat_id="tg:1",
            deliver=delivered.append,
            max_pushes=1,
        )
        assert delivered == ["第一条"]
        assert len(res.pushed_messages) == 1
        assert any(tc["tool"] == "push_message" and tc["is_error"] for tc in res.tool_calls)

        # 检查后台上下文清晰分离了被动对话与近期主动消息（标注未接话）
        user_blob = llm_cap.contexts[0].messages[0].content
        assert "最近在看 Rust" in user_blob
        assert "昨天推送过一条新闻" in user_blob
        assert "未接话" in user_blob

        # 预先取消信号直接返回 aborted 且零调用模型
        ctrl = AbortController()
        ctrl.abort("测试取消")
        aborted = app.run_background_turn(
            "不应运行",
            target_chat_id="tg:1",
            deliver=delivered.append,
            abort_signal=ctrl.signal,
        )
        assert aborted.aborted is True
        assert aborted.abort_reason == "测试取消"
    finally:
        app.close()


# 验证默认 clock=None 正常运行、插件加载下拦截 save_study_card、轮中让位 TOCTOU 与缓存键有界
def test_background_turn_default_clock_study_card_blocked_midturn_busy_and_bounded_cache(
    tmp_path: Path,
) -> None:
    from personal_assistant.assistant.background_turn import run_isolated_background_turn

    # 挂载完整 config/tools.json 插件（含 study_tools.py）验证 save_study_card 与写调度工具被剥离
    repo_root = Path(__file__).resolve().parent.parent
    llm = _ScriptedLLM(
        [
            ("", [ToolCall(id="lj-1", name="list_jobs", arguments="{}")]),
            ("检查完毕", []),
        ]
    )
    app = AssistantApp(
        data_root=tmp_path / "data",
        config_path=repo_root / "config" / "tools.json",
        project_root=repo_root,
        llm=llm,
        auto_consolidate=False,
        auto_compact=False,
        today_fn=lambda: date(2026, 12, 5),
    )
    try:
        assert "save_study_card" in app._tool_registry.names
        assert {"schedule_job", "list_jobs", "cancel_job"} <= set(app._tool_registry.names)
        app.schedule_store.add_job(
            chat_id="tg:99",
            kind="notify",
            schedule_type="daily",
            spec="09:00",
            payload="tg99 专属提醒",
        )
        app.schedule_store.add_job(
            chat_id="default",
            kind="notify",
            schedule_type="daily",
            spec="08:00",
            payload="default 会话隔离提醒",
        )
        ctrl = AbortController()
        res = run_isolated_background_turn(
            prompt="静默检查",
            target_chat_id="tg:99",
            deliver=lambda _t: None,
            llm=llm,
            state=app.state,
            memory=app.memory,
            context_assembler=app.context_assembler,
            base_registry=app._tool_registry,
            session_runtime=app.session_runtime,
            cache_monitor=app.cache_monitor,
            turn_day=date(2026, 12, 5),
            turn_created_at="2026-12-05T09:00:00+08:00",
            purpose="watch_wake",
            clock=None,
            abort_signal=ctrl.signal,
        )
        assert res.internal_reply == "检查完毕"
        seen_tools = {s.name for s in llm.contexts[0].tools}
        assert "save_study_card" not in seen_tools
        assert "remember_fact" not in seen_tools
        assert "save_rule" not in seen_tools
        assert "schedule_job" not in seen_tools
        assert "cancel_job" not in seen_tools
        assert "list_jobs" in seen_tools
        assert "list_due_reviews" in seen_tools
        # list_jobs 收到 target_chat_id 注入，仅能看见 tg:99 自身任务而看不见 default 会话任务
        list_step = next(tc for tc in res.tool_calls if tc["tool"] == "list_jobs")
        assert list_step["is_error"] is False
        assert "tg99 专属提醒" in str(list_step["observation"])
        assert "default 会话隔离提醒" not in str(list_step["observation"])
        # 缓存跟踪键使用稳定有界 bg:<purpose>，不产生随机 UUID 污染主会话 LRU
        assert app.cache_monitor.summary(session_key="bg:watch_wake")["llm_calls"] == 2

        # 验证轮中 TOCTOU：后台回合启动后、调用 push_message 前用户占住主会话锁时，推送让位且零送达
        delivered: list[str] = []

        # 模拟模型在后台回合中途触发推送时，前台恰好已占住目标会话锁
        class _MidTurnBusyLLM:
            # 首次返回 push_message 并在之前为测试会话加锁模拟用户介入，第二轮结束
            def __init__(self) -> None:
                self._round = 0
                self._ctx_mgr = None

            # 流式产出并在首轮前模拟主会话变忙
            def stream(
                self,
                context: Context,
                options: StreamOptions | None = None,
            ) -> Iterator[AssistantMessageEvent]:
                del context, options
                self._round += 1
                if self._round == 1:
                    self._ctx_mgr = app.session_runtime.turn_lock("tg:99")
                    self._ctx_mgr.__enter__()
                    call = ToolCall(
                        id="mid-1",
                        name="push_message",
                        arguments=json.dumps({"text": "不该在用户忙时发出的消息"}),
                    )
                    yield StreamStart()
                    yield ToolCallStart(content_index=0, call_id=call.id, name=call.name)
                    yield ToolCallEnd(content_index=0, tool_call=call)
                    yield StreamDone(
                        reason="toolUse",
                        message=AssistantMessage(blocks=(call,)),
                        usage=TokenUsage(prompt_tokens=40, completion_tokens=10),
                    )
                    return
                if self._ctx_mgr is not None:
                    self._ctx_mgr.__exit__(None, None, None)
                    self._ctx_mgr = None
                yield StreamStart()
                yield TextStart(content_index=0)
                yield TextDelta(content_index=0, text="让位结束")
                yield TextEnd(content_index=0, text="让位结束")
                yield StreamDone(
                    reason="stop",
                    message=AssistantMessage(blocks=(TextBlock(text="让位结束"),)),
                    usage=TokenUsage(prompt_tokens=40, completion_tokens=10),
                )

        mid_res = app.run_background_turn(
            "检查并推送",
            target_chat_id="tg:99",
            deliver=delivered.append,
            llm=_MidTurnBusyLLM(),
            skip_if_busy=True,
        )
        assert delivered == []
        assert mid_res.pushed_messages == ()
        assert mid_res.busy_deferred_push is True
        assert any(tc["tool"] == "push_message" and tc["is_error"] for tc in mid_res.tool_calls)
        assert app.state.count_messages("tg:99") == 0
    finally:
        app.close()
