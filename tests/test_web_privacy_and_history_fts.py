"""Web 跨通道隐私脱敏（/api/jobs、/api/jobs/cancel、/api/status）与历史检索线程卸载回归测试（TDD）。"""
from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
from collections.abc import AsyncIterator, Callable, Mapping
from pathlib import Path
from typing import Any

import httpx
import pytest

from personal_assistant.ai import (
    AssistantMessage,
    AssistantMessageEvent,
    Context,
    StreamDone,
    StreamOptions,
    TextDelta,
    TokenUsage,
    ToolCall,
)
from personal_assistant.agent import TaskEvent, TurnEnd
from personal_assistant.assistant.app import AssistantApp
from personal_assistant.assistant.channels import ChannelCapabilities, ChannelRegistry
from personal_assistant.assistant.channels.web import WebChannel
from personal_assistant.assistant.db import StateStore
from personal_assistant.assistant.events import EventBus, OutboundMessage
from personal_assistant.assistant.runtime import AssistantRuntime
from personal_assistant.shared.primitives import REPO_ROOT


# 测试用自定义不透明外部通道适配器（支持任意冒号/连字符前缀，验证零硬编码通道名）
class _CustomOpaqueChannel:
    # 初始化通道标识、声明前缀与唯一授权会话 ID
    def __init__(self, *, channel_id: str, prefix: str, allowed_chat_id: str) -> None:
        self.channel_id = channel_id
        self.chat_prefixes: tuple[str, ...] = (prefix,)
        self.mirrors_proactive_to_peers = False
        self.receives_proactive_mirror = False
        self._allowed = allowed_chat_id
        self.capabilities = ChannelCapabilities(
            chat_prefixes=self.chat_prefixes,
            mirrors_proactive_to_peers=False,
            receives_proactive_mirror=False,
            default_chat_id=allowed_chat_id,
        )

    # 仅归属自身唯一授权外部会话
    def owns(self, chat_id: str) -> bool:
        return chat_id == self._allowed

    # 声明通道就绪
    def is_ready(self) -> bool:
        return True

    # 返回含原始 allowed_chat_id、primary_chat_id 与错误文本的通道状态快照
    def status_snapshot(self) -> Mapping[str, object]:
        return {
            "state": "running",
            "allowed_chat_id": self._allowed,
            "primary_chat_id": self._allowed,
            "last_error": f"probe warn for {self._allowed} token=sk-chansecret1234567890",
        }

    # 空启动实现
    async def start(self, bus: EventBus, registry: ChannelRegistry) -> None:
        del bus, registry

    # 空投递实现
    async def deliver(self, event: OutboundMessage) -> None:
        del event

    # 空停机实现
    async def stop(self) -> None:
        return None


# 测试用脚本化异步模拟模型（驱动 AssistantApp 调用 search_chat_history）
class _ScriptedSearchLLM:
    # 保存预设回复序列
    def __init__(self, responses: list[AssistantMessage]) -> None:
        self._responses = list(responses)
        self.last_usage: TokenUsage | None = None

    # 流式弹出预设回复
    async def stream(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AsyncIterator[AssistantMessageEvent]:
        del context, options
        msg = self._responses.pop(0)
        if msg.text:
            yield TextDelta(content_index=0, text=msg.text, partial=msg)
        reason = "toolUse" if msg.tool_calls else "stop"
        yield StreamDone(reason=reason, message=msg, usage=msg.usage)

    # 聚合弹出预设回复
    async def complete(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AssistantMessage:
        async for ev in self.stream(context, options):
            if isinstance(ev, StreamDone):
                return ev.message
        raise AssertionError("未收到 StreamDone 事件")

    # 异步关闭空实现
    async def aclose(self) -> None:
        return None


# 构造挂载 WebChannel 与多个自定义不透明外部通道的轻量运行态
async def _build_web_runtime(
    tmp_path: Path,
    *,
    llm: _ScriptedSearchLLM | None = None,
) -> tuple[AssistantRuntime, WebChannel]:
    app = await AssistantApp.create(
        data_root=tmp_path / "data",
        config_path=REPO_ROOT / "config" / "tools.json",
        project_root=REPO_ROOT,
        llm=llm,
        auto_consolidate=False,
        auto_compact=False,
    )
    runtime = AssistantRuntime(
        app,
        start_scheduler=False,
        start_watchman=False,
    )
    web = WebChannel(runtime, host="127.0.0.1", port=0)
    runtime.register_channel(web)
    runtime.register_channel(
        _CustomOpaqueChannel(
            channel_id="telegram",
            prefix="telegram:",
            allowed_chat_id="telegram:99887766",
        )
    )
    runtime.register_channel(
        _CustomOpaqueChannel(
            channel_id="feishu",
            prefix="feishu:",
            allowed_chat_id="feishu:ou_1001",
        )
    )
    runtime.register_channel(
        _CustomOpaqueChannel(
            channel_id="dingtalk",
            prefix="dingtalk-",
            allowed_chat_id="dingtalk-889900",
        )
    )
    return runtime, web


# 验真 1：/api/jobs 与 /api/jobs/cancel 对外部不透明通道隐藏 chat_id/正文/错误，对本地任务脱敏凭据，且拒收显式外部 chat_id 探测
async def test_web_jobs_and_cancel_mask_opaque_chat_ids_and_redact_secrets(tmp_path: Path) -> None:
    runtime, web = await _build_web_runtime(tmp_path)
    try:
        store = runtime.app.schedule_store
        local_clean = store.add_job(
            chat_id="web",
            kind="notify",
            schedule_type="daily",
            spec="09:00",
            payload="晨间复习提醒",
        )
        local_secret = store.add_job(
            chat_id="web-study",
            kind="notify",
            schedule_type="daily",
            spec="10:00",
            payload="续费 sk-secret1234567890abcdef 并同步 telegram:99887766 与 feishu:ou_secret99",
        )
        store.record_error(
            local_secret.job_id,
            "dispatch err Bearer super_secret_token_xyz to dingtalk-889900",
        )
        tg_job = store.add_job(
            chat_id="telegram:99887766",
            kind="notify",
            schedule_type="daily",
            spec="11:00",
            payload="PRIVATE_TG_REMINDER_CANARY sk-tgsecret1234567890",
        )
        store.record_error(tg_job.job_id, "PRIVATE_TG_ERR_CANARY telegram:99887766")
        feishu_job = store.add_job(
            chat_id="feishu:ou_1001",
            kind="notify",
            schedule_type="daily",
            spec="12:00",
            payload="PRIVATE_FEISHU_REMINDER_CANARY",
        )
        ding_job = store.add_job(
            chat_id="dingtalk-889900",
            kind="notify",
            schedule_type="daily",
            spec="13:00",
            payload="PRIVATE_DING_REMINDER_CANARY",
        )
        slack_job = store.add_job(
            chat_id="slack:C777888",
            kind="notify",
            schedule_type="daily",
            spec="14:00",
            payload="PRIVATE_SLACK_REMINDER_CANARY",
        )
        mystery_job = store.add_job(
            chat_id="mystery_peer_777",
            kind="notify",
            schedule_type="daily",
            spec="15:00",
            payload="PRIVATE_MYSTERY_REMINDER_CANARY",
        )

        forbidden_tokens = (
            "99887766",
            "ou_1001",
            "ou_secret99",
            "889900",
            "C777888",
            "mystery_peer_777",
            "sk-secret1234567890abcdef",
            "sk-tgsecret1234567890",
            "super_secret_token_xyz",
            "PRIVATE_TG_REMINDER_CANARY",
            "PRIVATE_TG_ERR_CANARY",
            "PRIVATE_FEISHU_REMINDER_CANARY",
            "PRIVATE_DING_REMINDER_CANARY",
            "PRIVATE_SLACK_REMINDER_CANARY",
            "PRIVATE_MYSTERY_REMINDER_CANARY",
        )

        transport = httpx.ASGITransport(app=web.asgi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            r_jobs = await client.get("/api/jobs")
            assert r_jobs.status_code == 200
            raw_jobs_text = r_jobs.text
            for secret in forbidden_tokens:
                assert secret not in raw_jobs_text, f"/api/jobs 发生敏感信息泄漏：{secret}"

            by_id = {item["job_id"]: item for item in r_jobs.json()["jobs"]}
            assert by_id[local_clean.job_id]["chat_id"] == "web"
            assert by_id[local_clean.job_id]["channel_scope"] == "local"
            assert by_id[local_clean.job_id]["payload"] == "晨间复习提醒"

            assert by_id[local_secret.job_id]["chat_id"] == "web-study"
            assert by_id[local_secret.job_id]["channel_scope"] == "local"
            assert "sk-***" in by_id[local_secret.job_id]["payload"]
            assert "telegram:***" in by_id[local_secret.job_id]["payload"]
            assert "feishu:***" in by_id[local_secret.job_id]["payload"]
            assert "Bearer ***" in by_id[local_secret.job_id]["last_error"]
            assert "dingtalk-***" in by_id[local_secret.job_id]["last_error"]

            assert by_id[tg_job.job_id]["chat_id"] == "telegram:***"
            assert by_id[tg_job.job_id]["channel_scope"] == "external"
            assert by_id[tg_job.job_id]["last_error"] != ""

            assert by_id[feishu_job.job_id]["chat_id"] == "feishu:***"
            assert by_id[feishu_job.job_id]["channel_scope"] == "external"
            assert by_id[ding_job.job_id]["chat_id"] == "dingtalk-***"
            assert by_id[ding_job.job_id]["channel_scope"] == "external"
            assert by_id[slack_job.job_id]["chat_id"] == "slack:***"
            assert by_id[slack_job.job_id]["channel_scope"] == "external"
            assert by_id[mystery_job.job_id]["chat_id"] == "***"
            assert by_id[mystery_job.job_id]["channel_scope"] == "external"

            # 验证 active_only=1 同样走隐私脱敏门控
            r_active = await client.get("/api/jobs?active_only=1")
            assert r_active.status_code == 200
            for secret in forbidden_tokens:
                assert secret not in r_active.text

            # 1) 显式携带外部 chat_id 取消必须 403 拒绝（防止通过取消接口探测外部会话归属），且不反射原始 ID
            r_probe = await client.post(
                "/api/jobs/cancel",
                json={"job_id": tg_job.job_id, "chat_id": "telegram:99887766"},
            )
            assert r_probe.status_code == 403
            assert "99887766" not in r_probe.text
            assert store.get_job(tg_job.job_id).status == "active"

            # 2) 按 Web 面板约定仅传 job_id 取消外部任务，返回体必须完全脱敏与隐藏私密正文
            for ext_job, expected_mask in (
                (tg_job, "telegram:***"),
                (feishu_job, "feishu:***"),
                (ding_job, "dingtalk-***"),
            ):
                r_cancel = await client.post("/api/jobs/cancel", json={"job_id": ext_job.job_id})
                assert r_cancel.status_code == 200
                for secret in forbidden_tokens:
                    assert secret not in r_cancel.text, f"/api/jobs/cancel 泄漏：{secret}"
                job_data = r_cancel.json()["job"]
                assert job_data["status"] == "cancelled"
                assert job_data["chat_id"] == expected_mask
                assert job_data["channel_scope"] == "external"

            # 3) 取消本地含密钥任务时返回体保留本地 chat_id 并脱敏凭据与外嵌不透明前缀
            r_local_cancel = await client.post("/api/jobs/cancel", json={"job_id": local_secret.job_id})
            assert r_local_cancel.status_code == 200
            for secret in forbidden_tokens:
                assert secret not in r_local_cancel.text, f"本地取消响应泄漏：{secret}"
            local_job_data = r_local_cancel.json()["job"]
            assert local_job_data["chat_id"] == "web-study"
            assert local_job_data["channel_scope"] == "local"
            assert "sk-***" in local_job_data["payload"]
    finally:
        await runtime.aclose(timeout=3.0)


# 验真 2：/api/status 对 consolidation、compaction、telemetry 与 channels 全量擦除外部会话标识并脱敏凭据
async def test_web_status_masks_external_sessions_and_redacts_secrets(tmp_path: Path) -> None:
    runtime, web = await _build_web_runtime(tmp_path)
    try:
        app = runtime.app
        # 注入后台沉淀与压缩的在途外部会话、最近结果与含密钥报错
        cons_runner = app.background_consolidator._runner  # noqa: SLF001
        cons_runner._in_flight.update(  # noqa: SLF001
            {"web", "telegram:99887766", "feishu:ou_1001", "dingtalk-889900", "slack:C777888", "mystery_peer_777"}
        )
        cons_runner.last_result = {
            "chat_id": "telegram:99887766",
            "consolidated_messages": 6,
            "consolidated_until_id": 12,
            "saved_files": ["data/memory/facts.md"],
            "source_raw_ids": [1, 2],
            "trigger": "cap",
        }
        cons_runner.last_error = "consolidate failed for feishu:ou_1001 key=sk-statussecret1234567890"

        comp_runner = app.background_compactor._runner  # noqa: SLF001
        comp_runner._in_flight.update({"web-1", "feishu:ou_1001"})  # noqa: SLF001
        comp_runner.last_result = {
            "chat_id": "dingtalk-889900",
            "compacted_messages": 10,
            "compacted_until_id": 20,
            "summary_chars": 256,
        }
        comp_runner.last_error = "compact failed Bearer status_secret_token_999 on telegram:99887766"

        # 注入 telemetry 外部会话 TurnEnd 与后台 TaskEvent（含 session_key、details.chat_id 与错误密钥）
        app._emit_event("telegram:99887766", TurnEnd(reply="ok", total_ms=123.4))  # noqa: SLF001
        app._emit_event(  # noqa: SLF001
            "feishu:ou_1001",
            TaskEvent(
                kind="consolidate",
                duration_ms=45.6,
                error="task err dingtalk-889900 sk-tasksecret1234567890",
                details={"chat_id": "feishu:ou_1001", "note": "sync telegram:99887766"},
            ),
        )

        forbidden_tokens = (
            "99887766",
            "ou_1001",
            "889900",
            "C777888",
            "mystery_peer_777",
            "sk-statussecret1234567890",
            "sk-tasksecret1234567890",
            "sk-chansecret1234567890",
            "status_secret_token_999",
        )

        transport = httpx.ASGITransport(app=web.asgi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            r_status = await client.get("/api/status")
            assert r_status.status_code == 200
            for secret in forbidden_tokens:
                assert secret not in r_status.text, f"/api/status 发生隐私或凭据泄漏：{secret}"

            data = r_status.json()
            assert data["status"] == "ok"

            cons = data["consolidation"]
            assert sorted(cons["running_sessions"]) == sorted(
                ["web", "telegram:***", "feishu:***", "dingtalk-***", "slack:***", "***"]
            )
            assert cons["last_result"]["chat_id"] == "telegram:***"
            assert "feishu:***" in cons["last_error"]
            assert "sk-***" in cons["last_error"]

            comp = data["compaction"]
            assert sorted(comp["running_sessions"]) == sorted(["web-1", "feishu:***"])
            assert comp["last_result"]["chat_id"] == "dingtalk-***"
            assert "Bearer ***" in comp["last_error"]
            assert "telegram:***" in comp["last_error"]

            tel = data["telemetry"]["telemetry"]
            assert tel["last_turn"]["session_key"] == "telegram:***"
            assert tel["background"]["last_task"]["session_key"] == "feishu:***"
            assert tel["background"]["last_task"]["details"]["chat_id"] == "feishu:***"
            assert "telegram:***" in tel["background"]["last_task"]["details"]["note"]
            assert "dingtalk-***" in tel["background"]["last_error"]
            assert "sk-***" in tel["background"]["last_error"]

            assert data["channels"]["telegram"]["allowed_chat_id"] == "telegram:***"
            assert data["channels"]["feishu"]["allowed_chat_id"] == "feishu:***"
            assert data["channels"]["dingtalk"]["allowed_chat_id"] == "dingtalk-***"

            # 未注册外部会话作为 telemetry.last_turn.session_key 时也必须经键名守卫故障关闭掩码
            app._emit_event("mystery_peer_777", TurnEnd(reply="unreg", total_ms=11.0))  # noqa: SLF001
            r_unreg = await client.get("/api/status")
            assert r_unreg.status_code == 200
            assert "mystery_peer_777" not in r_unreg.text
            assert r_unreg.json()["telemetry"]["telemetry"]["last_turn"]["session_key"] == "***"

            # 本地会话最近回合应保持原样不误脱敏
            app._emit_event("web-1", TurnEnd(reply="local ok", total_ms=10.0))  # noqa: SLF001
            r_local = await client.get("/api/status")
            assert r_local.status_code == 200
            assert r_local.json()["telemetry"]["telemetry"]["last_turn"]["session_key"] == "web-1"
    finally:
        await runtime.aclose(timeout=3.0)


# 验真 3：search_chat_history 支持 scope=current|all、默认隔离当前会话，并对外部不透明 chat_id 全面脱敏（含持久化轨迹零泄漏）
async def test_search_chat_history_scope_filtering_and_opaque_masking_end_to_end(tmp_path: Path) -> None:
    from plugins.tools.history_tools import search_chat_history

    db_path = tmp_path / "standalone" / "chat_history.sqlite3"
    state = await StateStore.open(db_path)
    try:
        await state.append_message("web", "assistant", "WebOnlyTopic 方案采用单线程异步。")
        await state.append_message("web-other", "assistant", "CrossWebTopic 方案使用 SQLite WAL。")
        await state.append_message("telegram:99887766", "assistant", "SharedMarkerAlpha 来自 Telegram 私聊。")
        await state.append_message("feishu:ou_1001", "assistant", "SharedMarkerAlpha 来自飞书群聊。")
        await state.append_message("dingtalk-889900", "assistant", "SharedMarkerAlpha 来自钉钉私聊。")
        await state.append_message("slack:C777888", "assistant", "SharedMarkerAlpha 来自未注册 Slack。")
    finally:
        await state.close()

    # 1) 默认 scope="current" 绑定 chat_id="web" 时，绝不串查其他网页或外部 IM 会话
    res_default = await search_chat_history(
        "SharedMarkerAlpha",
        history_db_path=db_path,
        chat_id="web",
        opaque_chat_prefixes=("telegram:", "feishu:", "dingtalk-"),
    )
    assert res_default == "未找到匹配的历史对话记录。"

    res_web_only = await search_chat_history(
        "WebOnlyTopic",
        history_db_path=db_path,
        chat_id="web",
        opaque_chat_prefixes=("telegram:", "feishu:", "dingtalk-"),
    )
    assert "chat=web" in res_web_only
    assert "WebOnlyTopic" in res_web_only

    # 2) 显式 scope="all" 跨会话回溯时，外部不透明前缀（含连字符自定义前缀与未注册冒号通道）均脱敏
    res_all = await search_chat_history(
        "SharedMarkerAlpha",
        scope="all",
        history_db_path=db_path,
        chat_id="web",
        opaque_chat_prefixes=("telegram:", "feishu:", "dingtalk-"),
    )
    for leaked in ("99887766", "ou_1001", "889900", "C777888"):
        assert leaked not in res_all, f"search_chat_history 输出泄漏原始外部 chat_id：{leaked}"
    assert "chat=telegram:***" in res_all
    assert "chat=feishu:***" in res_all
    assert "chat=dingtalk-***" in res_all
    assert "chat=slack:***" in res_all

    # 3) 即使 opaque_chat_prefixes 为空，未注册的 <channel>:<id> 也必须故障关闭脱敏
    res_fail_closed = await search_chat_history(
        "SharedMarkerAlpha",
        scope="all",
        history_db_path=db_path,
        chat_id="web",
    )
    assert "99887766" not in res_fail_closed
    assert "C777888" not in res_fail_closed
    assert "chat=telegram:***" in res_fail_closed
    assert "chat=slack:***" in res_fail_closed

    # 4) 非法或空字符串 scope 立即抛出 ValueError，且经 ToolRegistry.execute 返回结构化 is_error
    with pytest.raises(ValueError):
        await search_chat_history("SharedMarkerAlpha", scope="invalid", history_db_path=db_path)
    with pytest.raises(ValueError):
        await search_chat_history("SharedMarkerAlpha", scope="", history_db_path=db_path)

    # 5) 端到端 AssistantApp ReAct：验证默认 scope 隔离、显式 scope=all 透传 opaque_chat_prefixes 且 turn_traces 零泄漏
    llm = _ScriptedSearchLLM(
        [
            AssistantMessage(
                blocks=(
                    ToolCall(
                        id="c_cur",
                        name="search_chat_history",
                        arguments='{"query": "ExternalCanaryToken"}',
                    ),
                ),
                stop_reason="toolUse",
            ),
            AssistantMessage.from_text("当前会话未查到 ExternalCanaryToken。", stop_reason="stop"),
            AssistantMessage(
                blocks=(
                    ToolCall(
                        id="c_all",
                        name="search_chat_history",
                        arguments='{"query": "ExternalCanaryToken", "scope": "all"}',
                    ),
                ),
                stop_reason="toolUse",
            ),
            AssistantMessage.from_text("跨会话已查到 ExternalCanaryToken。", stop_reason="stop"),
        ]
    )
    runtime, _ = await _build_web_runtime(tmp_path / "e2e", llm=llm)
    try:
        app = runtime.app
        await app.state.append_message("telegram:99887766", "assistant", "ExternalCanaryToken 来自 TG 通道。")
        await app.state.append_message("dingtalk-889900", "assistant", "ExternalCanaryToken 来自钉钉通道。")

        # 第 1 轮：未传 scope（默认 current），本地 web 不得拉出外部 IM 内容
        r1 = await app.chat("查一下 ExternalCanaryToken", chat_id="web")
        assert r1["tool_calls"][0]["observation"] == "未找到匹配的历史对话记录。"

        # 第 2 轮：显式传 scope="all"，可检索到并自动脱敏 chat=telegram:*** 与 chat=dingtalk-***
        r2 = await app.chat("请跨全部会话查一下 ExternalCanaryToken", chat_id="web")
        obs2 = str(r2["tool_calls"][0]["observation"])
        assert "chat=telegram:***" in obs2
        assert "chat=dingtalk-***" in obs2
        assert "99887766" not in obs2
        assert "889900" not in obs2

        # 核查持久化到本地 web 的 turn_traces.tool_calls_json 零原始外部 chat_id 泄漏
        traces = await app.state.recent_turn_traces(limit=10)
        dumped = json.dumps(traces, ensure_ascii=False)
        assert "99887766" not in dumped
        assert "889900" not in dumped
        assert "chat=telegram:***" in dumped
        assert "chat=dingtalk-***" in dumped

        # 核查 ToolRegistry.execute 对非法 scope 严格拦截返回 is_error=True
        bad_scope_res = await app.tools.execute(
            "search_chat_history",
            '{"query": "ExternalCanaryToken", "scope": "other"}',
        )
        assert bad_scope_res.is_error is True
        assert "scope" in bad_scope_res.content
    finally:
        await runtime.aclose(timeout=3.0)


# 验真 4：FTS5 同步与检索通过 asyncio.to_thread 卸载至工作线程（主事件循环持续心跳不阻塞，且取消后安全延迟关库）
async def test_history_fts5_offloads_to_worker_thread_and_never_blocks_event_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import plugins.tools.history_tools as history_mod

    db_path = tmp_path / "threaded" / "chat_history.sqlite3"
    state = await StateStore.open(db_path)
    try:
        await state.append_message("web", "assistant", "WorkerThreadCanary 异步线程池验证记录。")
    finally:
        await state.close()

    main_tid = threading.get_ident()
    worker_tids: list[int] = []
    entered_worker = threading.Event()
    release_worker = threading.Event()
    to_thread_calls = 0
    orig_tokenize = history_mod.tokenize_text
    orig_to_thread = asyncio.to_thread

    # 统计 asyncio.to_thread 真实调用次数
    async def _counting_to_thread(func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        nonlocal to_thread_calls
        to_thread_calls += 1
        return await orig_to_thread(func, *args, **kwargs)

    # 在分词钩子内记录执行线程并通过双事件门控确定性暂停工作线程，验证主循环完全不被冻结
    def _gated_tokenize(text: str, *, for_query: bool = False) -> list[str]:
        worker_tids.append(threading.get_ident())
        if not for_query and "WorkerThreadCanary" in text and not entered_worker.is_set():
            entered_worker.set()
            assert release_worker.wait(timeout=3.0), "主事件循环未释放工作线程门控"
        return orig_tokenize(text, for_query=for_query)

    monkeypatch.setattr(history_mod.asyncio, "to_thread", _counting_to_thread)
    monkeypatch.setattr(history_mod, "tokenize_text", _gated_tokenize)

    ticks = 0
    stop_heartbeat = asyncio.Event()

    # 主事件循环心跳协程：在工作线程被门控暂停期间持续推进滴答计数
    async def _heartbeat() -> None:
        nonlocal ticks
        while not stop_heartbeat.is_set():
            ticks += 1
            if entered_worker.is_set() and ticks >= 8:
                release_worker.set()
            await asyncio.sleep(0.005)

    hb_task = asyncio.create_task(_heartbeat())
    try:
        out = await asyncio.wait_for(
            history_mod.execute_search_chat_history(db_path, "WorkerThreadCanary"),
            timeout=3.0,
        )
    finally:
        release_worker.set()
        stop_heartbeat.set()
        await hb_task

    assert "WorkerThreadCanary" in out
    assert to_thread_calls >= 1
    assert worker_tids and all(tid != main_tid for tid in worker_tids), (
        f"分词/FTS5 不得运行在主事件循环线程 {main_tid}，实际线程：{worker_tids}"
    )
    assert ticks >= 8

    # 验证取消在途工作线程后立即调用 close() 绝不阻塞事件循环，且工作线程收尾时自动关闭底层 SQLite 连接
    entered_cancel = threading.Event()
    release_cancel = threading.Event()
    db_cancel = tmp_path / "cancel_close" / "chat_history.sqlite3"
    st2 = await StateStore.open(db_cancel)
    try:
        await st2.append_message("web", "assistant", "CancelCloseCanary 延迟关库回归样本。")
    finally:
        await st2.close()

    # 在途取消场景的确定性暂停分词钩子
    def _cancel_gated_tokenize(text: str, *, for_query: bool = False) -> list[str]:
        if not for_query and "CancelCloseCanary" in text and not entered_cancel.is_set():
            entered_cancel.set()
            release_cancel.wait(timeout=3.0)
        return orig_tokenize(text, for_query=for_query)

    monkeypatch.setattr(history_mod, "tokenize_text", _cancel_gated_tokenize)
    idx = history_mod._HistoryFTSIndex()
    search_task = asyncio.create_task(idx.search(db_cancel, "CancelCloseCanary"))
    for _ in range(200):
        if entered_cancel.is_set():
            break
        await asyncio.sleep(0.005)
    assert entered_cancel.is_set(), "工作线程未进入分词阶段"

    search_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await search_task

    # 工作线程仍被门控占锁，主循环调用 close() 必须非阻塞立即返回
    idx.close()
    release_cancel.set()
    # 等待工作线程退出后验证连接已自动关闭
    for _ in range(200):
        if idx._closed:
            break
        await asyncio.sleep(0.005)
    assert idx._closed is True
    with pytest.raises(sqlite3.ProgrammingError):
        idx.conn.execute("SELECT 1")
