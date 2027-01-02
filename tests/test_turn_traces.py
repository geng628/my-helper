"""回合轨迹与用量持久化（PR 1）单元测试：验证原子落盘、取消回滚、旧库迁移、脱敏截断、聚合查询与重启后 /status 持久化展示。"""
from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import AsyncIterator
from datetime import date
from pathlib import Path

import pytest

from personal_assistant.agent import ToolExecutionResult, build_tool
from personal_assistant.ai import (
    AssistantMessage,
    AssistantMessageEvent,
    Context,
    ModelClient,
    ModelProfile,
    StreamDone,
    StreamOptions,
    TextDelta,
    TokenUsage,
    ToolCall,
    ToolCallEnd,
    ToolCallStart,
    ToolResultMessage,
)
from personal_assistant.assistant.app import AssistantApp
from personal_assistant.assistant.channels.telegram import TelegramChannel
from personal_assistant.assistant.channels.telegram_config import TelegramStoredConfig
from personal_assistant.assistant.db import StateStore
from personal_assistant.assistant.events import SecretRedactor
from personal_assistant.assistant.turn_trace import _build_persisted_turn_trace


# 用于验证工具轨迹落盘与跨轮零工具注入的确定性双步流式桩模型
class _TraceStubLLM:
    # 初始化模型名称、预设流式回复脚本与调用记录
    def __init__(self, *, model: str = "deepseek-chat", secret_in_obs: str = "") -> None:
        self.model = model
        self.secret_in_obs = secret_in_obs
        self.calls: int = 0
        self.seen_contexts: list[Context] = []

    # 按调用顺序返回先调工具、再答复的确定性流式事件（含非零缓存命中与耗时）
    async def stream(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AsyncIterator[AssistantMessageEvent]:
        del options
        self.calls += 1
        self.seen_contexts.append(context)
        if self.calls == 1:
            call_ok = ToolCall(id="call_ok", name="trace_echo", arguments='{"q":"alpha"}')
            call_err = ToolCall(id="call_err", name="trace_fail", arguments='{"q":"beta"}')
            yield ToolCallStart(content_index=0, call_id=call_ok.id, name=call_ok.name)
            yield ToolCallEnd(content_index=0, tool_call=call_ok)
            yield ToolCallStart(content_index=1, call_id=call_err.id, name=call_err.name)
            yield ToolCallEnd(content_index=1, tool_call=call_err)
            usage = TokenUsage(prompt_tokens=1000, cached_tokens=800, completion_tokens=40)
            yield StreamDone(
                reason="toolUse",
                message=AssistantMessage(
                    blocks=(call_ok, call_err), stop_reason="toolUse", usage=usage
                ),
                usage=usage,
                latency_ms=120.5,
                ttft_ms=42.25,
            )
            return
        reply_text = f"第 {self.calls} 次调用完成。"
        yield TextDelta(content_index=0, text=reply_text)
        usage2 = TokenUsage(prompt_tokens=1200, cached_tokens=1080, completion_tokens=60)
        yield StreamDone(
            reason="stop",
            message=AssistantMessage.from_text(reply_text, stop_reason="stop", usage=usage2),
            usage=usage2,
            latency_ms=95.0,
            ttft_ms=30.0,
        )

    # 提供非流式 complete 兼容实现（复用 stream）
    async def complete(
        self, context: Context, options: StreamOptions | None = None
    ) -> AssistantMessage:
        final = AssistantMessage()
        async for ev in self.stream(context, options=options):
            if isinstance(ev, StreamDone):
                final = ev.message
        return final


# 用于测试单轮超步数截断的流式桩模型（26 个并发工具调用一次触发）
class _ManyToolsStubLLM:
    # 初始化模型名与期望生成的工具调用总数
    def __init__(self, *, count: int = 26) -> None:
        self.model = "deepseek-reasoner"
        self.count = count
        self.calls = 0

    # 首轮一次性发起 count 个工具调用，次轮给出最终回复
    async def stream(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AsyncIterator[AssistantMessageEvent]:
        del context, options
        self.calls += 1
        if self.calls == 1:
            tcs = tuple(
                ToolCall(id=f"c{i}", name="trace_echo", arguments=f'{{"idx":{i}}}')
                for i in range(self.count)
            )
            for idx, tc in enumerate(tcs):
                yield ToolCallStart(content_index=idx, call_id=tc.id, name=tc.name)
                yield ToolCallEnd(content_index=idx, tool_call=tc)
            usage = TokenUsage(prompt_tokens=500, cached_tokens=250, completion_tokens=50)
            yield StreamDone(
                reason="toolUse",
                message=AssistantMessage(blocks=tcs, stop_reason="toolUse", usage=usage),
                usage=usage,
                latency_ms=50.0,
                ttft_ms=10.0,
            )
            return
        yield TextDelta(content_index=0, text="全部工具已完成。")
        usage2 = TokenUsage(prompt_tokens=600, cached_tokens=500, completion_tokens=20)
        yield StreamDone(
            reason="stop",
            message=AssistantMessage.from_text("全部工具已完成。", stop_reason="stop", usage=usage2),
            usage=usage2,
            latency_ms=40.0,
            ttft_ms=12.0,
        )

    # 非流式 complete 兼容实现
    async def complete(
        self, context: Context, options: StreamOptions | None = None
    ) -> AssistantMessage:
        final = AssistantMessage()
        async for ev in self.stream(context, options=options):
            if isinstance(ev, StreamDone):
                final = ev.message
        return final


# 用于触发取消路径验证零孤儿写入的阻塞桩模型
class _AbortableStubLLM:
    # 初始化已进入流式的信号事件
    def __init__(self) -> None:
        self.model = "deepseek-chat"
        self.started = asyncio.Event()

    # 发出一个分片后永久挂起，等待外部取消
    async def stream(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AsyncIterator[AssistantMessageEvent]:
        del context, options
        self.started.set()
        yield TextDelta(content_index=0, text="半截输出")
        await asyncio.sleep(30.0)

    # 非流式 complete 兼容实现
    async def complete(
        self, context: Context, options: StreamOptions | None = None
    ) -> AssistantMessage:
        del context, options
        return AssistantMessage()


# 验证旧版数据库自动迁移建表 turn_traces、批量查询、超 500 键分片、损坏 JSON 容错与 /new 非破坏保留
async def test_turn_traces_migration_crud_chunking_and_corrupt_json_tolerance(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "legacy_traces.sqlite3"
    raw = sqlite3.connect(db_path)
    try:
        raw.executescript(
            """
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT 'chat'
            );
            INSERT INTO messages(chat_id, role, content, created_at, source)
            VALUES ('web', 'user', '历史提问', '2026-12-01T10:00:00+08:00', 'chat');
            """
        )
        raw.commit()
    finally:
        raw.close()

    async with await StateStore.open(db_path) as store:
        # 校验 turn_traces 仅保留有效复合索引，无不可用于 julianday 过滤的死索引 idx_turn_traces_created
        async with store.conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'turn_traces'"
        ) as cursor:
            trace_indexes = {str(row["name"]) for row in await cursor.fetchall()}
        assert "idx_turn_traces_chat_msg" in trace_indexes
        assert "idx_turn_traces_created" not in trace_indexes

        # 旧库升级后无轨迹数据，聚合应全零且 cache_hit_rate / avg_* 为 None
        empty_summary = await store.usage_summary()
        assert empty_summary["turns"] == 0
        assert empty_summary["total_tokens"] == 0
        assert empty_summary["cache_hit_rate"] is None
        assert empty_summary["avg_total_ms"] is None
        assert empty_summary["avg_ttft_ms"] is None
        assert empty_summary["by_model"] == []
        assert await store.recent_turn_traces(limit=10) == []
        assert await store.recent_turn_traces(limit=0) == []
        assert await store.get_turn_traces([]) == {}

        # 原子写入含轨迹的回合（校验数值与工具步）
        _, a1 = await store.append_turn(
            "web",
            "查一下日志",
            "已查完。",
            created_at="2026-12-07T09:00:00+08:00",
            trace={
                "model": "deepseek-chat",
                "llm_calls": 2,
                "prompt_tokens": 1000,
                "cached_tokens": 750,
                "completion_tokens": 100,
                "prefix_reuse_rate": 0.9125,
                "total_ms": 320.5,
                "ttft_ms": 40.0,
                "llm_ms": 210.0,
                "tool_ms": 95.5,
                "tool_calls_count": 2,
                "tool_errors_count": 1,
                "tool_calls": [
                    {
                        "tool": "read_file",
                        "label": "读文件",
                        "arguments": '{"path":"a.md"}',
                        "observation": "ok",
                        "duration_ms": 15.5,
                        "is_error": False,
                        "call_id": "c1",
                    },
                    {
                        "tool": "run_command",
                        "label": "跑命令",
                        "arguments": '{"cmd":"false"}',
                        "observation": "exit 1",
                        "duration_ms": 80.0,
                        "is_error": True,
                        "call_id": "c2",
                    },
                ],
            },
        )
        _, a2 = await store.append_turn(
            "telegram:888",
            "今天天气",
            "晴天。",
            created_at="2026-12-08T10:30:00+08:00",
            trace={
                "model": "deepseek-reasoner",
                "llm_calls": 1,
                "prompt_tokens": 400,
                "cached_tokens": 0,
                "completion_tokens": 200,
                "prefix_reuse_rate": None,
                "total_ms": 500.0,
                "ttft_ms": None,
                "llm_ms": 490.0,
                "tool_ms": 0.0,
                "tool_calls_count": 0,
                "tool_errors_count": 0,
                "tool_calls": [],
            },
        )

        # 批量查询（含重复键、非法 <=0 键、以及超过 500 个参数触发分片查询）
        many_ids = [0, -3, a1, a1, a2] + list(range(10000, 10600))
        fetched = await store.get_turn_traces(many_ids)
        assert set(fetched.keys()) == {a1, a2}
        assert fetched[a1]["model"] == "deepseek-chat"
        assert fetched[a1]["cache_hit_rate"] == 0.75
        assert fetched[a1]["prefix_reuse_rate"] == 0.9125
        assert len(fetched[a1]["tool_calls"]) == 2
        assert fetched[a2]["ttft_ms"] is None
        assert fetched[a2]["cache_hit_rate"] == 0.0

        # 全量聚合与按时间/会话过滤（含 +08:00 与 Z 跨时区比较）
        all_sum = await store.usage_summary()
        assert all_sum["turns"] == 2
        assert all_sum["llm_calls"] == 3
        assert all_sum["prompt_tokens"] == 1400
        assert all_sum["cached_tokens"] == 750
        assert all_sum["completion_tokens"] == 300
        assert all_sum["total_tokens"] == 1700
        assert all_sum["cache_hit_rate"] == round(750 / 1400, 4)
        assert all_sum["tool_calls"] == 2
        assert all_sum["tool_errors"] == 1
        assert all_sum["avg_total_ms"] == 410.25
        assert all_sum["avg_ttft_ms"] == 40.0
        assert [m["model"] for m in all_sum["by_model"]] == ["deepseek-chat", "deepseek-reasoner"]

        today_sum = await store.usage_summary(since_iso="2026-12-08T00:00:00+08:00")
        assert today_sum["turns"] == 1
        assert today_sum["prompt_tokens"] == 400
        assert today_sum["by_model"][0]["model"] == "deepseek-reasoner"

        # 跨时区等价边界（UTC Z 与 +08:00 精确等价，naive 按 UTC 解释）与 bool limit 拦截
        utc_equiv_sum = await store.usage_summary(since_iso="2026-12-07T16:00:00Z")
        assert utc_equiv_sum["turns"] == 1
        assert await store.recent_turn_traces(limit=True) == []

        web_sum = await store.usage_summary(chat_id="web")
        assert web_sum["turns"] == 1
        assert web_sum["prompt_tokens"] == 1000

        with pytest.raises(ValueError, match="since_iso"):
            await store.usage_summary(since_iso="bad-time")

        # recent_turn_traces 按最新 message_id 倒序返回
        recent = await store.recent_turn_traces(limit=5)
        assert [int(str(r["message_id"])) for r in recent] == [a2, a1]

        # /new（clear_session_context）非破坏推进游标，绝不删除历史轨迹与累计用量
        await store.clear_session_context("web")
        assert (await store.usage_summary(chat_id="web"))["turns"] == 1

        # 人为破坏 tool_calls_json 后读取必须 fail-open 回退空列表而非抛异常
        async with store.conn.execute(
            "UPDATE turn_traces SET tool_calls_json = '{not-json' WHERE message_id = ?",
            (a1,),
        ):
            pass
        reloaded = await store.get_turn_traces([a1])
        assert reloaded[a1]["tool_calls"] == []


# 验证 append_turn 在非法 trace 或写轨迹中途遭遇 CancelledError 时与 messages 严格原子回滚，零孤儿行与零通知
async def test_append_turn_trace_atomicity_on_validation_error_and_cancel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    notified: list[tuple[str, str, str]] = []
    async with await StateStore.open(
        tmp_path / "atomic.sqlite3",
        on_change=lambda s, c, d: notified.append((s, c, d)),
    ) as store:
        # 1. 非法 trace 字段（负数 / bool / NaN / 越界比率 / 工具步含 NaN）必须整体回滚，messages 与 turn_traces 均为 0 行
        for bad_trace in (
            {"prompt_tokens": -1},
            {"prompt_tokens": True},
            {"total_ms": float("nan")},
            {"prefix_reuse_rate": 1.5},
            {"tool_calls": [{"tool": "bad", "duration_ms": float("nan")}]},
        ):
            with pytest.raises(ValueError):
                await store.append_turn("web", "u", "a", trace=bad_trace)
            assert await store.count_messages() == 0
            assert (await store.usage_summary())["turns"] == 0
            assert store.conn.in_transaction is False
            assert notified == []

        # 2. 写完 user+assistant 后、写 turn_traces 前被 CancelledError 打断 -> 整笔回滚
        hit_trace_write = asyncio.Event()
        orig_insert_trace = store._insert_turn_trace_locked  # noqa: SLF001

        # 在写 turn_traces 入口挂起，制造确定性中途取消点
        async def _slow_trace(*args: object, **kwargs: object) -> None:
            hit_trace_write.set()
            await asyncio.sleep(10.0)
            await orig_insert_trace(*args, **kwargs)  # pragma: no cover

        monkeypatch.setattr(store, "_insert_turn_trace_locked", _slow_trace)
        task = asyncio.create_task(
            store.append_turn("web", "半途提问", "半途回复", trace={"model": "deepseek-chat"})
        )
        await hit_trace_write.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert store.conn.in_transaction is False
        assert await store.count_messages() == 0
        assert (await store.usage_summary())["turns"] == 0
        assert notified == []


# 验证 AssistantApp 真实 ReAct 回合原子落盘、凭据先脱敏再截断、超步数保真计数、跨轮零工具注入与取消零孤儿
async def test_app_persists_redacted_bounded_turn_trace_and_preserves_kv_prefix(
    tmp_path: Path,
) -> None:
    secret_tok = "sk-live-secret9876543210abcdef"
    supplier_tok = "custom-supplier-secret-xyz98765"
    long_prefix = "A" * 1018
    obs_with_boundary_secret = f"{long_prefix} {secret_tok} TAIL"

    llm = _TraceStubLLM(model="deepseek-chat", secret_in_obs=secret_tok)
    app = await AssistantApp.create(
        data_root=tmp_path / "data",
        llm=llm,
        auto_consolidate=False,
        auto_compact=False,
        today_fn=lambda: date(2026, 12, 8),
    )
    try:
        app.bus.redactor.register_supplier(lambda: (supplier_tok,))
        # 注册两个自定义工具：一个返回跨截断边界的敏感串，一个返回报错
        async def _echo_fn(**kwargs: object) -> ToolExecutionResult:
            del kwargs
            return ToolExecutionResult(content=obs_with_boundary_secret, is_error=False)

        # 模拟执行失败的工具，验证 is_error、动态供应器脱敏与 tool_errors_count 统计
        async def _fail_fn(**kwargs: object) -> ToolExecutionResult:
            del kwargs
            return ToolExecutionResult(
                content=f"permission denied with {supplier_tok}", is_error=True
            )

        app._tool_registry.register(  # noqa: SLF001
            build_tool(
                _echo_fn,
                name="trace_echo",
                description="回显测试工具",
                parameters={"q": "查询参数"},
            )
        )
        app._tool_registry.register(  # noqa: SLF001
            build_tool(
                _fail_fn,
                name="trace_fail",
                description="报错测试工具",
                parameters={"q": "查询参数"},
            )
        )

        # 1. 第 1 轮：触发 2 个工具（1 成功 + 1 失败）并验证脱敏优先于截断
        res1 = await app.chat("帮我执行工具测试", chat_id="web")
        msg_id1 = int(str(res1["message_id"]))
        traces_map = await app.state.get_turn_traces([msg_id1])
        assert msg_id1 in traces_map
        tr1 = traces_map[msg_id1]
        assert tr1["model"] == "deepseek-chat"
        assert tr1["llm_calls"] == 2
        assert tr1["prompt_tokens"] == 2200
        assert tr1["cached_tokens"] == 1880
        assert tr1["completion_tokens"] == 100
        assert tr1["cache_hit_rate"] == round(1880 / 2200, 4)
        assert tr1["ttft_ms"] == 42.25
        assert tr1["llm_ms"] == 215.5
        assert tr1["tool_calls_count"] == 2
        assert tr1["tool_errors_count"] == 1
        assert float(str(tr1["total_ms"])) >= 0.0

        steps = tr1["tool_calls"]
        assert isinstance(steps, list) and len(steps) == 2
        obs0 = str(steps[0]["observation"])
        # 绝不能出现敏感串原文或截断残片（必须先脱敏为 sk-*** 再截断）
        assert "sk-live-secret" not in obs0
        assert "sk-li" not in obs0
        assert "sk-**" in obs0
        assert obs0.endswith("…")
        assert len(obs0) <= 1025
        assert steps[1]["is_error"] is True
        assert supplier_tok not in str(steps[1]["observation"])

        # 2. 第 2 轮：发给大模型的上下文绝不能包含第 1 轮的历史 tool_calls（保住 KV Cache 纯文本契约）
        await app.chat("继续聊纯文本", chat_id="web")
        ctx_turn2 = llm.seen_contexts[-1]
        assert all(not isinstance(m, ToolResultMessage) for m in ctx_turn2.messages)
        assert all(
            not (isinstance(m, AssistantMessage) and m.tool_calls) for m in ctx_turn2.messages
        )
    finally:
        await app.aclose()

    # 3. 超过 24 步工具调用：持久化详情有界截断为 24 步，但 tool_calls_count 保真为 26
    many_llm = _ManyToolsStubLLM(count=26)
    app_many = await AssistantApp.create(
        data_root=tmp_path / "data_many",
        llm=many_llm,
        auto_consolidate=False,
        auto_compact=False,
        max_turn_steps=30,
    )
    try:
        # 轻量回显工具供 26 步压测
        async def _tiny_echo(**kwargs: object) -> ToolExecutionResult:
            return ToolExecutionResult(content=f"ok:{kwargs.get('idx')}", is_error=False)

        app_many._tool_registry.register(  # noqa: SLF001
            build_tool(
                _tiny_echo,
                name="trace_echo",
                description="轻量回显",
                parameters={"idx": "步骤序号"},
            )
        )
        res_many = await app_many.chat("跑 26 个工具", chat_id="web")
        tr_many = (await app_many.state.get_turn_traces([int(str(res_many["message_id"]))]))[
            int(str(res_many["message_id"]))
        ]
        assert tr_many["tool_calls_count"] == 26
        assert len(tr_many["tool_calls"]) == 24
        assert tr_many["model"] == "deepseek-reasoner"
    finally:
        await app_many.aclose()

    # 4. 取消在途回合：messages 与 turn_traces 严格保持 0 写入
    abort_llm = _AbortableStubLLM()
    app_abort = await AssistantApp.create(
        data_root=tmp_path / "data_abort",
        llm=abort_llm,
        auto_consolidate=False,
        auto_compact=False,
    )
    try:
        t = asyncio.create_task(app_abort.chat("会被取消的问题", chat_id="web"))
        await abort_llm.started.wait()
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
        assert await app_abort.state.count_messages() == 0
        assert (await app_abort.state.usage_summary())["turns"] == 0
    finally:
        await app_abort.aclose()


    # 5. StreamDone 返回 usage=None 与负延迟 / 非有限延迟时，绝不伪造 0.0 污染 ttft_ms 且不阻断后续合法采样
    class _NegativeTelemetryStubLLM:
        # 首轮产负延迟与负 ttft_ms（验证纯单轮落 None），次轮先负后正（验证不阻断后续合法采样）
        model = "weird-model"
        last_usage: TokenUsage | None = None

        # 初始化场景模式标记
        def __init__(self, *, two_step: bool = False) -> None:
            self._two_step = two_step
            self._calls = 0

        # 按模式产出负延迟、NaN/Inf 与后续合法 StreamDone
        async def stream(
            self,
            context: Context,
            options: StreamOptions | None = None,
        ) -> AsyncIterator[AssistantMessageEvent]:
            del context, options
            self._calls += 1
            if self._two_step and self._calls == 1:
                tc = ToolCall(id="c-neg", name="trace_echo", arguments='{"q":"x"}')
                yield ToolCallStart(content_index=0, call_id=tc.id, name=tc.name)
                yield ToolCallEnd(content_index=0, tool_call=tc)
                yield StreamDone(
                    reason="toolUse",
                    message=AssistantMessage(blocks=(tc,), stop_reason="toolUse", usage=None),
                    usage=None,
                    latency_ms=float("nan"),
                    ttft_ms=-7.0,
                )
                return
            if self._two_step and self._calls == 2:
                yield TextDelta(content_index=0, text="次步合法完成")
                yield StreamDone(
                    reason="stop",
                    message=AssistantMessage.from_text("次步合法完成", stop_reason="stop", usage=None),
                    usage=None,
                    latency_ms=33.25,
                    ttft_ms=18.5,
                )
                return
            yield TextDelta(content_index=0, text="容错完成")
            yield StreamDone(
                reason="stop",
                message=AssistantMessage.from_text("容错完成", stop_reason="stop", usage=None),
                usage=None,
                latency_ms=-12.5,
                ttft_ms=-7.0,
            )

        # 非流式兼容实现
        async def complete(
            self, context: Context, options: StreamOptions | None = None
        ) -> AssistantMessage:
            del context, options
            return AssistantMessage.from_text("容错完成", stop_reason="stop")

    app_weird = await AssistantApp.create(
        data_root=tmp_path / "data_weird",
        llm=_NegativeTelemetryStubLLM(two_step=False),
        auto_consolidate=False,
        auto_compact=False,
        today_fn=lambda: date(2026, 12, 8),
    )
    try:
        res_weird = await app_weird.chat("遥测负数测试", chat_id="web")
        mid_w = int(str(res_weird["message_id"]))
        tr_w = (await app_weird.state.get_turn_traces([mid_w]))[mid_w]
        assert tr_w["model"] == "weird-model"
        assert tr_w["prompt_tokens"] == 0
        assert tr_w["cache_hit_rate"] is None
        assert tr_w["ttft_ms"] is None
        assert tr_w["llm_ms"] == 0.0

        # usage_since_iso 边界：拒绝 bool / 非正数 / 溢出，合法天数返回北京时间零点 ISO
        assert app_weird.usage_since_iso(True) is None
        assert app_weird.usage_since_iso(False) is None
        assert app_weird.usage_since_iso(0) is None
        assert app_weird.usage_since_iso(-5) is None
        assert app_weird.usage_since_iso(10**9) is None
        assert app_weird.usage_since_iso(1) == "2026-12-08T00:00:00+08:00"
        assert app_weird.usage_since_iso(3) == "2026-12-06T00:00:00+08:00"
    finally:
        await app_weird.aclose()

    app_two = await AssistantApp.create(
        data_root=tmp_path / "data_two_step",
        llm=_NegativeTelemetryStubLLM(two_step=True),
        auto_consolidate=False,
        auto_compact=False,
    )
    try:
        # 轻量回显工具配合两步遥测恢复测试
        async def _ok_echo(**kwargs: object) -> ToolExecutionResult:
            del kwargs
            return ToolExecutionResult(content="ok", is_error=False)

        app_two._tool_registry.register(  # noqa: SLF001
            build_tool(_ok_echo, name="trace_echo", description="回显", parameters={"q": "参数"})
        )
        res_two = await app_two.chat("先负后正遥测测试", chat_id="web")
        mid_2 = int(str(res_two["message_id"]))
        tr_2 = (await app_two.state.get_turn_traces([mid_2]))[mid_2]
        assert tr_2["ttft_ms"] == 18.5
        assert tr_2["llm_ms"] == 33.25
    finally:
        await app_two.aclose()

    # 6. 结构化 JSON 脱敏（含敏感键名、反转义 supplier 凭据）与 tool/call_id 脱敏防跨截断泄漏
    escaped_supplier = 'my"secret\\key123'
    redactor = SecretRedactor()
    redactor.register_supplier(lambda: (escaped_supplier,))
    built = _build_persisted_turn_trace(
        model="deepseek-chat",
        cache_summary={"llm_calls": 1, "prompt_tokens": 10, "cached_tokens": 0, "completion_tokens": 5},
        traces=[
            {
                "tool": ("x" * 57) + " sk-live-toolsecret9876543210",
                "label": "危险调用",
                "call_id": ("y" * 57) + ":sk-live-callid9876543210",
                "arguments": json.dumps(
                    {
                        "api_key": "plain-opaque-key-789012",
                        "password": "MyDbPassword!42",
                        "headers": {
                            "Authorization": "Token raw-non-bearer-token",
                            "Cookie": "sid=secret999",
                        },
                        "cmd": f"echo {escaped_supplier}",
                    }
                ),
                "observation": json.dumps(
                    {
                        "access_token": "opaque-obs-token-556677",
                        "note": f"seen {escaped_supplier}",
                    }
                ),
                "duration_ms": -5.0,
                "is_error": False,
            }
        ],
        total_ms=10.0,
        ttft_ms=-1.0,
        llm_ms=5.0,
        tool_ms=2.0,
        redactor=redactor,
    )
    assert built["ttft_ms"] is None
    built_steps = built["tool_calls"]
    assert isinstance(built_steps, list) and len(built_steps) == 1
    sec_step = built_steps[0]
    assert isinstance(sec_step, dict)
    assert sec_step["duration_ms"] == 0.0
    for leaked in (
        "sk-live-toolsecret",
        "sk-li",
        "sk-live-callid",
        "plain-opaque-key-789012",
        "MyDbPassword!42",
        "raw-non-bearer-token",
        "sid=secret999",
        "secret",
        "opaque-obs-token-556677",
    ):
        assert leaked not in str(sec_step["tool"])
        assert leaked not in str(sec_step["call_id"])
        assert leaked not in str(sec_step["arguments"])
        assert leaked not in str(sec_step["observation"])
    assert len(str(sec_step["tool"])) <= 65
    assert len(str(sec_step["call_id"])) <= 65


# 验证重启（新 AssistantApp 实例、内存 CacheMonitor 为空）后，Telegram /status 仍能准确展示今日与累计持久化用量（含空库、今日 0 轮与今日有数据三态）
async def test_telegram_status_shows_persisted_usage_after_restart(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    llm1 = _TraceStubLLM(model="deepseek-chat")
    app1 = await AssistantApp.create(
        data_root=data_root,
        llm=llm1,
        auto_consolidate=False,
        auto_compact=False,
        today_fn=lambda: date(2026, 12, 8),
    )
    tg_cfg = TelegramStoredConfig(
        enabled=True,
        bot_token="123456:fake-bot-token-for-unit-test",
        allowed_chat_id="777",
    )
    try:
        tg1 = TelegramChannel(app=app1, config_path=data_root / "config" / "telegram.json")
        # 态 1：完全无历史记录 -> 展示暂无记录
        assert "持久化用量：暂无记录" in await tg1._format_status(tg_cfg)  # noqa: SLF001

        # 写入一条昨日历史轨迹 -> 态 2：今日 0 轮但累计 > 0 轮
        await app1.state.append_turn(
            "telegram:777",
            "昨天的问题",
            "昨天的回答",
            created_at="2026-12-07T15:00:00+08:00",
            trace={
                "model": "deepseek-chat",
                "llm_calls": 1,
                "prompt_tokens": 1000,
                "cached_tokens": 500,
                "completion_tokens": 100,
                "total_ms": 100.0,
                "llm_ms": 90.0,
                "tool_ms": 0.0,
                "tool_calls_count": 0,
                "tool_errors_count": 0,
                "tool_calls": [],
            },
        )
        status_zero_today = await tg1._format_status(tg_cfg)  # noqa: SLF001
        assert "持久化用量：今日 0 轮（0 tok，缓存 N/A）｜累计 1 轮（1,100 tok，缓存 50.0%）" in status_zero_today

        # 无工具单轮对话（让 llm1.calls 从 1 开始以直接走纯文本答复分支）
        llm1.calls = 1
        await app1.chat("今天的问题", chat_id="telegram:777")
    finally:
        await app1.aclose()

    # 模拟容器重启：重新创建 AssistantApp（此时内存 CacheMonitor 为空，llm_calls=0）
    profile = ModelProfile(
        name="deepseek",
        api="openai-completions",
        model="deepseek-chat",
        base_url="https://api.deepseek.com/v1",
        api_key="sk-test-placeholder-0000",
    )
    restarted_llm = ModelClient(profile)
    app2 = await AssistantApp.create(
        data_root=data_root,
        llm=restarted_llm,
        auto_consolidate=False,
        auto_compact=False,
        today_fn=lambda: date(2026, 12, 8),
    )
    try:
        st = await app2.status()
        assert st["cache"]["llm_calls"] == 0
        usage = st["usage"]
        assert isinstance(usage, dict)
        assert usage["today"]["turns"] == 1
        assert usage["today"]["total_tokens"] == 1260
        assert usage["all_time"]["turns"] == 2
        assert usage["all_time"]["total_tokens"] == 2360

        tg = TelegramChannel(app=app2, config_path=data_root / "config" / "telegram.json")
        status_text = await tg._format_status(tg_cfg)  # noqa: SLF001
        assert "持久化用量：今日 1 轮（1,260 tok，缓存 90.0%）" in status_text
        assert "累计 2 轮（2,360 tok，缓存 71.8%）" in status_text
        # 非有限缓存命中率（NaN / Inf）必须安全回退为 N/A，禁止输出 nan% / inf%
        assert (
            TelegramChannel._format_usage_brief(  # noqa: SLF001
                {"turns": 1, "total_tokens": 100, "cache_hit_rate": float("nan")}
            )
            == "1 轮（100 tok，缓存 N/A）"
        )
        assert (
            TelegramChannel._format_usage_brief(  # noqa: SLF001
                {"turns": 1, "total_tokens": 100, "cache_hit_rate": float("inf")}
            )
            == "1 轮（100 tok，缓存 N/A）"
        )
    finally:
        await app2.aclose()
