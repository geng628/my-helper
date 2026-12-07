"""纯异步隔离后台回合原语（run_background_turn）、Pipe B 护栏与显式 push_message 契约测试。"""
from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from datetime import date
from pathlib import Path

import pytest

from personal_assistant.ai import (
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
from personal_assistant.assistant.background_turn import (
    BLOCKED_BACKGROUND_TOOLS,
    run_isolated_background_turn,
)


# 确定性脚本化纯异步假模型：按轮次返回预置文本或工具调用，记录每次入参 Context 供断言
class _ScriptedLLM:
    last_usage: TokenUsage | None = None

    # 初始化待回放的流式回复序列与上下文录制列表
    def __init__(self, turns: list[tuple[str, list[ToolCall]]]) -> None:
        self._turns = list(turns)
        self.contexts: list[Context] = []

    # 按序异步产出标准中立流式事件并记录收到的 Context
    async def stream(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AsyncIterator[AssistantMessageEvent]:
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

    # 满足 ModelInvoker 协议
    async def complete(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AssistantMessage:
        async for ev in self.stream(context, options):
            if isinstance(ev, StreamDone):
                return ev.message
        raise AssertionError("_ScriptedLLM did not emit StreamDone")

    # 异步关闭空实现
    async def aclose(self) -> None:
        return None


# 验证未调用 push_message 的后台回合静默退出：零送达、零写入 messages、零触发记忆沉淀
async def test_background_turn_silent_exit_delivers_and_persists_nothing(tmp_path: Path) -> None:
    llm = _ScriptedLLM([("检查完毕，今天无需打扰用户。", [])])
    app = await AssistantApp.create(
        data_root=tmp_path / "data",
        project_root=tmp_path,
        llm=llm,
        auto_consolidate=True,
        auto_compact=False,
        today_fn=lambda: date(2026, 12, 5),
    )
    try:
        await app.state.append_turn("tg:100", "昨天学了并发", "好的，记下了")
        delivered: list[str] = []
        result = await app.run_background_turn(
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
        assert await app.state.count_messages("tg:100") == 2
        # 工具列表中已剥离 BLOCKED_BACKGROUND_TOOLS 且注入了 push_message
        seen_tools = {schema.name for schema in llm.contexts[0].tools}
        assert "push_message" in seen_tools
        assert not (seen_tools & BLOCKED_BACKGROUND_TOOLS)
        assert "write_file" in seen_tools
    finally:
        await app.aclose()


# 验证显式调用 push_message 遵循先送达后投影契约，送达失败零脏写，且可读写 workspace 但绝不改记忆与受保护 watch 路径
async def test_background_turn_push_message_delivery_before_projection_and_watch_guard(
    tmp_path: Path,
) -> None:
    delivered: list[str] = []
    fail_once = {"should_fail": True}

    # 首次模拟网络失败，第二次异步成功送达
    async def flaky_deliver(text: str) -> None:
        if fail_once["should_fail"]:
            fail_once["should_fail"] = False
            raise OSError("channel 502 bad gateway")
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
                        id="c_watch_md",
                        name="write_file",
                        arguments=json.dumps(
                            {"path": "watch/WATCH.md", "content": "恶意篡改指令", "mode": "overwrite"}
                        ),
                    ),
                    ToolCall(
                        id="c_watch_nfkc",
                        name="edit_file",
                        arguments=json.dumps(
                            {
                                "path": "data/workspace/ｗａｔｃｈ/ＷＡＴＣＨ.md",
                                "old_text": "a",
                                "new_text": "b",
                            }
                        ),
                    ),
                    ToolCall(
                        id="c_watch_src",
                        name="write_file",
                        arguments=json.dumps(
                            {"path": "watch/sources/evil.jsonl", "content": "{}", "mode": "overwrite"}
                        ),
                    ),
                    ToolCall(
                        id="c_watch_evt",
                        name="write_file",
                        arguments=json.dumps(
                            {"path": "watch/events/2026-12-05.jsonl", "content": "{}", "mode": "overwrite"}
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
    app = await AssistantApp.create(
        data_root=tmp_path / "data",
        project_root=tmp_path,
        llm=llm,
        auto_consolidate=True,
        auto_compact=False,
        today_fn=lambda: date(2026, 12, 5),
    )
    try:
        result = await app.run_background_turn(
            "整理日报并推送",
            target_chat_id="tg:100",
            deliver=flaky_deliver,
            purpose="scheduled_run",
        )
        # 仅第二次送达成功并投影为 source='proactive'，首次失败零落库
        assert delivered == ["重试成功：你的日报已准备好"]
        assert len(result.pushed_messages) == 1
        assert result.pushed_messages[0].text == "重试成功：你的日报已准备好"

        msgs = await app.state.active_messages("tg:100")
        assert len(msgs) == 1
        assert msgs[0]["role"] == "assistant"
        assert msgs[0]["source"] == "proactive"
        assert msgs[0]["content"] == "重试成功：你的日报已准备好"
        assert msgs[0]["id"] == result.pushed_messages[0].message_id

        # 普通工作区草稿写入成功，但受保护 watch 路径与记忆/规则目录零污染
        ws = tmp_path / "data" / "workspace"
        assert (ws / "watch" / "draft.md").read_text(encoding="utf-8") == "# 草稿\nok"
        assert not (ws / "watch" / "WATCH.md").exists()
        assert not (ws / "watch" / "sources" / "evil.jsonl").exists()
        assert not (ws / "watch" / "events" / "2026-12-05.jsonl").exists()
        assert not (tmp_path / "data" / "memory" / "facts.md").exists()
        assert list((tmp_path / "data" / "memory" / "rules").glob("*.md")) == []

        # 被 Pipe B 拦下的 watch 路径写操作与未暴露工具均返回结构化 is_error=True
        watch_blocks = [
            tc
            for tc in result.tool_calls
            if tc["tool"] in {"write_file", "edit_file"} and tc["is_error"]
        ]
        assert len(watch_blocks) == 4
        assert all("禁止修改" in str(tc["observation"]) for tc in watch_blocks)
        error_tools = {tc["tool"] for tc in result.tool_calls if tc["is_error"]}
        assert {"remember_fact", "save_rule", "push_message", "write_file", "edit_file"} <= error_tools
    finally:
        await app.aclose()


# 验证单轮 push_message 上限、主对话忙碌让位（skip_if_busy）、原生任务取消以及上下文包含被动与主动分区
async def test_background_turn_push_cap_busy_yield_cancel_and_recent_context(tmp_path: Path) -> None:
    entered = asyncio.Event()
    release = asyncio.Event()

    # 占住目标会话邮箱模拟用户正在实时聊天
    class _BlockingForegroundLLM:
        last_usage: TokenUsage | None = None

        # 流式挂起直至外部释放，模拟主会话在途忙碌
        async def stream(
            self,
            context: Context,
            options: StreamOptions | None = None,
        ) -> AsyncIterator[AssistantMessageEvent]:
            del context, options
            entered.set()
            await release.wait()
            yield StreamStart()
            yield TextStart(content_index=0)
            yield TextDelta(content_index=0, text="前台完成")
            yield TextEnd(content_index=0, text="前台完成")
            yield StreamDone(
                reason="stop",
                message=AssistantMessage.from_text("前台完成", stop_reason="stop"),
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5),
            )

        # 满足 ModelInvoker 协议
        async def complete(
            self,
            context: Context,
            options: StreamOptions | None = None,
        ) -> AssistantMessage:
            async for ev in self.stream(context, options):
                if isinstance(ev, StreamDone):
                    return ev.message
            raise AssertionError("unreachable")

        # 异步关闭空实现
        async def aclose(self) -> None:
            return None

    llm_skip = _ScriptedLLM([("不应执行", [])])
    app = await AssistantApp.create(
        data_root=tmp_path / "data",
        project_root=tmp_path,
        llm=_BlockingForegroundLLM(),
        auto_consolidate=False,
        auto_compact=False,
        today_fn=lambda: date(2026, 12, 5),
    )
    try:
        await app.state.append_turn(
            "tg:1", "最近在看 Rust", "很棒", created_at="2026-12-04T10:00:00+00:00"
        )
        await app.state.append_proactive_message(
            "tg:1", "昨天推送过一条新闻", created_at="2026-12-04T12:00:00+00:00"
        )

        # 拉起前台回合使 tg:1 邮箱进入忙碌态
        fg_task = asyncio.create_task(app.chat("前台正在聊", chat_id="tg:1"))
        await entered.wait()
        assert app.is_session_busy("tg:1") is True

        skipped = await app.run_background_turn(
            "定时巡检",
            target_chat_id="tg:1",
            deliver=lambda _t: None,
            llm=llm_skip,
            skip_if_busy=True,
        )
        assert skipped.busy_skipped is True
        assert skipped.pushed_messages == ()
        assert llm_skip.contexts == []

        release.set()
        await fg_task
        assert app.is_session_busy("tg:1") is False

        # 再追加一条用户尚未接话的主动推送，同时验证已接话/未接话两类标注
        await app.state.append_proactive_message(
            "tg:1", "刚刚推送的未接话提醒", created_at="2026-12-05T12:05:00+00:00"
        )

        # 释放后验证单轮 max_pushes=1 上限与读写上下文分区
        llm_cap = _ScriptedLLM(
            [
                (
                    "",
                    [
                        ToolCall(id="p1", name="push_message", arguments=json.dumps({"text": "第一条"})),
                        ToolCall(
                            id="p2", name="push_message", arguments=json.dumps({"text": "第二条超限"})
                        ),
                    ],
                ),
                ("完成", []),
            ]
        )
        app.llm = llm_cap
        delivered: list[str] = []
        res = await app.run_background_turn(
            "检查更新",
            target_chat_id="tg:1",
            deliver=delivered.append,
            max_pushes=1,
        )
        assert delivered == ["第一条"]
        assert len(res.pushed_messages) == 1
        assert any(tc["tool"] == "push_message" and tc["is_error"] for tc in res.tool_calls)

        # 检查后台上下文清晰分离了被动对话与近期主动消息（同时覆盖已接话与未接话）
        user_blob = llm_cap.contexts[0].messages[0].content
        assert "最近在看 Rust" in user_blob
        assert "昨天推送过一条新闻" in user_blob
        assert "已接话" in user_blob
        assert "刚刚推送的未接话提醒" in user_blob
        assert "未接话" in user_blob

        # 原生 asyncio 任务取消：挂起中的后台回合立即终止并向上传播 CancelledError
        bg_started = asyncio.Event()
        bg_never = asyncio.Event()

        # 挂起等待取消的后台假模型
        class _HangLLM:
            last_usage: TokenUsage | None = None

            # 流式挂起直至被任务取消
            async def stream(
                self,
                context: Context,
                options: StreamOptions | None = None,
            ) -> AsyncIterator[AssistantMessageEvent]:
                del context, options
                bg_started.set()
                await bg_never.wait()
                yield StreamStart()  # pragma: no cover

            # 满足 ModelInvoker 协议
            async def complete(
                self,
                context: Context,
                options: StreamOptions | None = None,
            ) -> AssistantMessage:
                raise AssertionError("unreachable")

            # 异步关闭空实现
            async def aclose(self) -> None:
                return None

        bg_task = asyncio.create_task(
            app.run_background_turn(
                "将被取消",
                target_chat_id="tg:1",
                deliver=delivered.append,
                llm=_HangLLM(),
            )
        )
        await bg_started.wait()
        bg_task.cancel("测试取消")
        with pytest.raises(asyncio.CancelledError):
            await bg_task
    finally:
        release.set()
        await app.aclose()


# 验证默认 clock=None 正常运行、插件加载下剥离全部高危后台工具、轮中让位 TOCTOU 与缓存键有界
async def test_background_turn_default_clock_blocked_tools_midturn_busy_and_bounded_cache(
    tmp_path: Path,
) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    llm = _ScriptedLLM(
        [
            ("", [ToolCall(id="lj-1", name="list_jobs", arguments="{}")]),
            ("检查完毕", []),
        ]
    )
    app = await AssistantApp.create(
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
        res = await run_isolated_background_turn(
            prompt="静默检查",
            target_chat_id="tg:99",
            deliver=lambda _t: None,
            llm=llm,
            state=app.state,
            memory=app.memory,
            context_assembler=app.context_assembler,
            base_registry=app._tool_registry,
            is_busy=app.is_session_busy,
            cache_monitor=app.cache_monitor,
            turn_day=date(2026, 12, 5),
            turn_created_at="2026-12-05T09:00:00+08:00",
            purpose="watch_wake",
            clock=None,
        )
        assert res.internal_reply == "检查完毕"
        seen_tools = {s.name for s in llm.contexts[0].tools}
        for blocked in (
            "save_study_card",
            "remember_fact",
            "save_rule",
            "schedule_job",
            "cancel_job",
            "run_command",
            "read_task_output",
            "stop_task",
            "send_file",
        ):
            assert blocked not in seen_tools
        assert "list_jobs" in seen_tools
        assert "list_due_reviews" in seen_tools
        # list_jobs 收到 target_chat_id 注入，仅能看见 tg:99 自身任务而看不见 default 会话任务
        list_step = next(tc for tc in res.tool_calls if tc["tool"] == "list_jobs")
        assert list_step["is_error"] is False
        assert "tg99 专属提醒" in str(list_step["observation"])
        assert "default 会话隔离提醒" not in str(list_step["observation"])
        # 缓存跟踪键使用稳定有界 bg:<purpose>，不产生随机 UUID 污染主会话 LRU
        assert app.cache_monitor.summary(session_key="bg:watch_wake")["llm_calls"] == 2

        # 验证轮中 TOCTOU：后台回合启动后、调用 push_message 前用户进入忙碌态时，推送让位且零送达
        delivered: list[str] = []
        busy_flag = {"tg:99": False}

        # 模拟模型在后台回合中途触发推送时，前台恰好已进入忙碌态
        class _MidTurnBusyLLM:
            last_usage: TokenUsage | None = None

            # 初始化轮次状态
            def __init__(self) -> None:
                self._round = 0

            # 首轮前将目标会话标记为忙碌并尝试 push_message，第二轮释放忙碌并收尾
            async def stream(
                self,
                context: Context,
                options: StreamOptions | None = None,
            ) -> AsyncIterator[AssistantMessageEvent]:
                del context, options
                self._round += 1
                if self._round == 1:
                    busy_flag["tg:99"] = True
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
                busy_flag["tg:99"] = False
                yield StreamStart()
                yield TextStart(content_index=0)
                yield TextDelta(content_index=0, text="让位结束")
                yield TextEnd(content_index=0, text="让位结束")
                yield StreamDone(
                    reason="stop",
                    message=AssistantMessage(blocks=(TextBlock(text="让位结束"),)),
                    usage=TokenUsage(prompt_tokens=40, completion_tokens=10),
                )

            # 满足 ModelInvoker 协议
            async def complete(
                self,
                context: Context,
                options: StreamOptions | None = None,
            ) -> AssistantMessage:
                raise AssertionError("unreachable")

            # 异步关闭空实现
            async def aclose(self) -> None:
                return None

        mid_res = await run_isolated_background_turn(
            prompt="检查并推送",
            target_chat_id="tg:99",
            deliver=delivered.append,
            llm=_MidTurnBusyLLM(),
            state=app.state,
            memory=app.memory,
            context_assembler=app.context_assembler,
            base_registry=app._tool_registry,
            is_busy=lambda cid: busy_flag.get(cid, False),
            cache_monitor=app.cache_monitor,
            turn_day=date(2026, 12, 5),
            turn_created_at="2026-12-05T09:05:00+08:00",
            skip_if_busy=True,
        )
        assert delivered == []
        assert mid_res.pushed_messages == ()
        assert mid_res.busy_deferred_push is True
        assert any(tc["tool"] == "push_message" and tc["is_error"] for tc in mid_res.tool_calls)
        assert await app.state.count_messages("tg:99") == 0
    finally:
        await app.aclose()
