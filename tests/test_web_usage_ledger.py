"""Web 用量账本与历史回合轨迹接口（PR 2）单元测试：验证 /api/history 批量挂接轨迹、/api/usage 鉴权/参数/聚合与跨通道零硬编码隐私隔离。"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path

import httpx
import pytest

from personal_assistant.agent import ToolExecutionResult, build_tool
from personal_assistant.ai import (
    AssistantMessage,
    ModelInvoker,
    StreamDone,
    TextDelta,
    TokenUsage,
    ToolCall,
    ToolCallEnd,
    ToolCallStart,
)
from personal_assistant.assistant.channels import ChannelAdapter
from personal_assistant.assistant.channels.web import WebChannel
from personal_assistant.assistant.runtime import AssistantRuntime
from personal_assistant.shared.primitives import SHANGHAI_TZ
from tests._fakes import MockChannel, ScriptedModelClient
from tests._harness import open_web_runtime


def _single_tool_usage_llm(model: str = "deepseek-chat") -> ScriptedModelClient:
    tc = ToolCall(id="tc_usage_1", name="usage_probe", arguments='{"topic":"ledger"}')
    u1 = TokenUsage(prompt_tokens=800, cached_tokens=600, completion_tokens=30)
    u2 = TokenUsage(prompt_tokens=1000, cached_tokens=900, completion_tokens=50)
    reply = "已完成账本探针查询。"
    return ScriptedModelClient(
        [
            [
                ToolCallStart(content_index=0, call_id=tc.id, name=tc.name),
                ToolCallEnd(content_index=0, tool_call=tc),
                StreamDone(reason="toolUse", message=AssistantMessage(blocks=(tc,), stop_reason="toolUse", usage=u1), usage=u1, latency_ms=110.0, ttft_ms=35.0),
            ],
            [
                TextDelta(content_index=0, text=reply),
                StreamDone(reason="stop", message=AssistantMessage.from_text(reply, stop_reason="stop", usage=u2), usage=u2, latency_ms=85.0, ttft_ms=25.0),
            ],
        ],
        model=model,
    )


def _web_runtime(
    tmp_path: Path,
    *,
    llm: ModelInvoker | None = None,
    auth_token: str | None = None,
    now_fn: Callable[[], datetime] | None = None,
    extra_channels: Sequence[ChannelAdapter] = (),
):
    return open_web_runtime(
        tmp_path,
        llm=llm,
        port=8765,
        auth_token=auth_token,
        now_fn=now_fn,
        extra_channels=extra_channels,
    )


# 测试 GET /api/history 单次批量挂接持久化回合轨迹（零 N+1）、保留旧无轨迹消息兼容与 403 跨会话隔离
async def test_web_history_attaches_persisted_traces_in_single_batch_and_preserves_legacy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _web_runtime(tmp_path) as (runtime, web):
        state = runtime.app.state
        # 1) 旧无轨迹历史回合
        _, legacy_aid = await state.append_turn(
            "web",
            "旧问题",
            "旧回复（无轨迹）",
            created_at="2026-12-06T10:00:00+08:00",
        )
        # 2) 带工具步（含报错）的轨迹回合
        _, traced_aid_1 = await state.append_turn(
            "web",
            "查笔记并跑命令",
            "已查完笔记。",
            created_at="2026-12-08T09:00:00+08:00",
            trace={
                "model": "deepseek-chat",
                "llm_calls": 2,
                "prompt_tokens": 1200,
                "cached_tokens": 900,
                "completion_tokens": 80,
                "prefix_reuse_rate": 0.92,
                "total_ms": 340.5,
                "ttft_ms": 42.0,
                "llm_ms": 220.0,
                "tool_ms": 110.5,
                "tool_calls_count": 2,
                "tool_errors_count": 1,
                "tool_calls": [
                    {
                        "tool": "read_file",
                        "label": "读取笔记",
                        "call_id": "c1",
                        "arguments": '{"path":"notes.md"}',
                        "observation": "笔记内容 ok",
                        "duration_ms": 20.5,
                        "is_error": False,
                    },
                    {
                        "tool": "run_command",
                        "label": "执行命令",
                        "call_id": "c2",
                        "arguments": '{"command":"false"}',
                        "observation": "exit 1",
                        "duration_ms": 90.0,
                        "is_error": True,
                    },
                ],
            },
        )
        # 3) 无工具步的纯对话轨迹回合
        _, traced_aid_2 = await state.append_turn(
            "web",
            "总结一下",
            "总结完毕。",
            created_at="2026-12-08T09:05:00+08:00",
            trace={
                "model": "deepseek-reasoner",
                "llm_calls": 1,
                "prompt_tokens": 500,
                "cached_tokens": 400,
                "completion_tokens": 120,
                "prefix_reuse_rate": 0.85,
                "total_ms": 210.0,
                "ttft_ms": 55.0,
                "llm_ms": 200.0,
                "tool_ms": 0.0,
                "tool_calls_count": 0,
                "tool_errors_count": 0,
                "tool_calls": [],
            },
        )
        # 4) 主动提醒消息（无轨迹）
        proactive_aid = await state.append_proactive_message(
            "web",
            "定时提醒：交周报",
            created_at="2026-12-08T09:10:00+08:00",
        )

        # 监控 get_turn_traces 调用次数，硬核证明单次批量查询零 N+1
        batch_calls: list[list[int]] = []
        orig_get_traces = state.get_turn_traces

        # 包装批量轨迹查询并记录每次传入的消息编号列表
        async def _spy_get_turn_traces(message_ids: Sequence[int]) -> dict[int, dict[str, object]]:
            batch_calls.append([int(x) for x in message_ids])
            return await orig_get_traces(message_ids)

        monkeypatch.setattr(state, "get_turn_traces", _spy_get_turn_traces)

        transport = httpx.ASGITransport(app=web.asgi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            # 拦截非本地会话（403 门禁不变）
            assert (await client.get("/api/history?chat_id=telegram:12345")).status_code == 403
            assert (await client.get("/api/history?chat_id=feishu:1001")).status_code == 403

            resp = await client.get("/api/history?chat_id=web")
            assert resp.status_code == 200
            data = resp.json()
            assert data["chat_id"] == "web"
            msgs = data["messages"]
            assert len(msgs) == 7

            # 证明仅执行 1 次批量轨迹查询（含全部 4 条 assistant 消息 ID）
            assert len(batch_calls) == 1
            assert set(batch_calls[0]) == {legacy_aid, traced_aid_1, traced_aid_2, proactive_aid}

            by_id = {int(m["id"]): m for m in msgs}
            # 用户消息、旧无轨迹助手消息与主动消息均不附带 trace，且既有键完整保留
            for m in msgs:
                assert {"id", "chat_id", "role", "content", "created_at", "source"} <= set(m.keys())
                if m["role"] == "user":
                    assert "trace" not in m
            assert "trace" not in by_id[legacy_aid]
            assert "trace" not in by_id[proactive_aid]

            # 有轨迹的助手消息精准挂载对应 trace
            t1 = by_id[traced_aid_1]["trace"]
            assert t1["model"] == "deepseek-chat"
            assert t1["prompt_tokens"] == 1200
            assert t1["cached_tokens"] == 900
            assert t1["cache_hit_rate"] == 0.75
            assert t1["total_ms"] == 340.5
            assert t1["ttft_ms"] == 42.0
            assert t1["tool_calls_count"] == 2
            assert t1["tool_errors_count"] == 1
            assert len(t1["tool_calls"]) == 2
            assert t1["tool_calls"][0]["tool"] == "read_file"
            assert t1["tool_calls"][1]["is_error"] is True

            t2 = by_id[traced_aid_2]["trace"]
            assert t2["model"] == "deepseek-reasoner"
            assert t2["tool_calls"] == []
            assert t2["completion_tokens"] == 120


# 测试 GET /api/usage 的 401/403 门禁、非法参数 400、超大 days/limit 安全夹紧与跨天时间窗口聚合
async def test_web_usage_endpoint_auth_validation_aggregation_and_window_clamping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixed_now = datetime(2026, 12, 8, 14, 30, tzinfo=SHANGHAI_TZ)

    async with _web_runtime(tmp_path, auth_token="usage-secret-tok", now_fn=lambda: fixed_now) as (runtime, web):
        auth_hdr = {"Authorization": "Bearer usage-secret-tok"}
        transport = httpx.ASGITransport(app=web.asgi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            # 未鉴权 401 + 跨源 403
            r_unauth = await client.get("/api/usage")
            assert r_unauth.status_code == 401
            assert r_unauth.headers.get("www-authenticate") == "Bearer"
            assert (
                await client.get("/api/usage", headers={**auth_hdr, "Origin": "https://evil.example"})
            ).status_code == 403

            # 空库零态返回
            r_empty = await client.get("/api/usage", headers=auth_hdr)
            assert r_empty.status_code == 200
            empty_body = r_empty.json()
            assert empty_body["days"] == 0
            assert empty_body["summary"]["turns"] == 0
            assert empty_body["summary"]["cache_hit_rate"] is None
            assert empty_body["summary"]["avg_total_ms"] is None
            assert empty_body["summary"]["avg_ttft_ms"] is None
            assert empty_body["summary"]["by_model"] == []
            assert empty_body["recent"] == []

            # 非法查询参数统一返回 HTTP 400
            for bad_q in (
                "days=-1",
                "days=-100",
                "days=abc",
                "days=1.5",
                "days=true",
                "limit=0",
                "limit=-5",
                "limit=abc",
                "limit=2.5",
            ):
                resp_bad = await client.get(f"/api/usage?{bad_q}", headers=auth_hdr)
                assert resp_bad.status_code == 400, f"期望 {bad_q} 返回 400，实际 {resp_bad.status_code}"

            # 写入跨 3 个时间窗口的持久化轨迹（20 天前 / 3 天前 / 今日）
            state = runtime.app.state
            await state.append_turn(
                "web",
                "旧回合",
                "旧答复",
                created_at="2026-11-18T10:00:00+08:00",
                trace={
                    "model": "gpt-4o-mini",
                    "llm_calls": 1,
                    "prompt_tokens": 300,
                    "cached_tokens": 0,
                    "completion_tokens": 100,
                    "total_ms": 400.0,
                    "ttft_ms": 60.0,
                    "llm_ms": 380.0,
                    "tool_ms": 0.0,
                    "tool_calls": [],
                },
            )
            await state.append_turn(
                "web",
                "三天前回合",
                "三天前答复",
                created_at="2026-12-05T11:00:00+08:00",
                trace={
                    "model": "deepseek-chat",
                    "llm_calls": 1,
                    "prompt_tokens": 1000,
                    "cached_tokens": 600,
                    "completion_tokens": 200,
                    "total_ms": 300.0,
                    "ttft_ms": 30.0,
                    "llm_ms": 290.0,
                    "tool_ms": 0.0,
                    "tool_calls": [],
                },
            )
            await state.append_turn(
                "web-today",
                "今日回合",
                "今日答复",
                created_at="2026-12-08T08:00:00+08:00",
                trace={
                    "model": "deepseek-chat",
                    "llm_calls": 2,
                    "prompt_tokens": 2000,
                    "cached_tokens": 1600,
                    "completion_tokens": 100,
                    "total_ms": 500.0,
                    "ttft_ms": 50.0,
                    "llm_ms": 300.0,
                    "tool_ms": 180.0,
                    "tool_calls_count": 1,
                    "tool_errors_count": 0,
                    "tool_calls": [
                        {
                            "tool": "search_memory",
                            "label": "检索记忆",
                            "call_id": "c_today",
                            "arguments": '{"query":"plan"}',
                            "observation": "found",
                            "duration_ms": 180.0,
                            "is_error": False,
                        }
                    ],
                },
            )

            # days=1（今日）：仅含今日 1 轮
            r_1d = await client.get("/api/usage?days=1", headers=auth_hdr)
            assert r_1d.status_code == 200
            d1 = r_1d.json()
            assert d1["days"] == 1
            assert d1["summary"]["turns"] == 1
            assert d1["summary"]["total_tokens"] == 2100
            assert d1["summary"]["cache_hit_rate"] == 0.8
            assert len(d1["recent"]) == 1

            # days=7（近 7 天）：含今日 + 3 天前共 2 轮
            r_7d = await client.get("/api/usage?days=7", headers=auth_hdr)
            assert r_7d.status_code == 200
            d7 = r_7d.json()
            assert d7["days"] == 7
            assert d7["summary"]["turns"] == 2
            assert d7["summary"]["total_tokens"] == 3300
            assert len(d7["recent"]) == 2

            # days=0（全部）：含全部 3 轮，且 by_model 按总 Token 倒序
            r_all = await client.get("/api/usage?days=0", headers=auth_hdr)
            assert r_all.status_code == 200
            dall = r_all.json()
            assert dall["days"] == 0
            assert dall["summary"]["turns"] == 3
            assert dall["summary"]["total_tokens"] == 3700
            assert [m["model"] for m in dall["summary"]["by_model"]] == ["deepseek-chat", "gpt-4o-mini"]
            assert len(dall["recent"]) == 3

            # 超大 days（含公元 0001 年跨 UTC 边界与超大整数）绝不 500，优雅回落全量
            for huge_days in ("739958", "999999999", str(10**25)):
                r_huge = await client.get(f"/api/usage?days={huge_days}", headers=auth_hdr)
                assert r_huge.status_code == 200, f"days={huge_days} 不应崩溃"
                assert r_huge.json()["summary"]["turns"] == 3

            # limit 截断与 >100 夹紧至 100
            r_lim1 = await client.get("/api/usage?days=0&limit=1", headers=auth_hdr)
            assert r_lim1.status_code == 200
            assert len(r_lim1.json()["recent"]) == 1
            assert r_lim1.json()["recent"][0]["chat_id"] == "web-today"

            seen_limits: list[int] = []
            orig_recent = state.recent_turn_traces

            # 监听 recent_turn_traces 实收 limit 参数，验证超 100 已被夹紧
            async def _spy_recent(
                *,
                limit: int = 30,
                since_iso: str | None = None,
                chat_id: str | None = None,
            ) -> list[dict[str, object]]:
                seen_limits.append(limit)
                return await orig_recent(limit=limit, since_iso=since_iso, chat_id=chat_id)

            monkeypatch.setattr(state, "recent_turn_traces", _spy_recent)
            r_lim500 = await client.get("/api/usage?limit=500", headers=auth_hdr)
            assert r_lim500.status_code == 200
            assert seen_limits == [100]


# 测试 GET /api/usage 严格外部通道隐私隔离（覆盖 telegram:*、自定义 feishu:* / dingtalk-*、未注册外部通道与损坏耗时容错）
async def test_web_usage_strict_external_channel_privacy_isolation(
    tmp_path: Path,
) -> None:
    tg_mock = MockChannel.opaque("telegram", chat_prefixes=("telegram:",), allowed_chat_id="telegram:987654321", ready_requires_running=True)
    feishu_mock = MockChannel.opaque("feishu", chat_prefixes=("feishu:",), allowed_chat_id="feishu:1001", ready_requires_running=True)
    ding_mock = MockChannel.opaque("dingtalk", chat_prefixes=("dingtalk-",), allowed_chat_id="dingtalk-889900", ready_requires_running=True)

    async with _web_runtime(tmp_path, extra_channels=(tg_mock, feishu_mock, ding_mock)) as (runtime, web):
        state = runtime.app.state
        # 1) 本地 web 会话（应标记 local 并保留脱敏后的工具参数与观察）
        await state.append_turn(
            "web-study",
            "本地提问",
            "本地回答",
            created_at="2026-12-08T09:00:00+08:00",
            trace={
                "model": "deepseek-chat",
                "llm_calls": 1,
                "prompt_tokens": 500,
                "cached_tokens": 300,
                "completion_tokens": 50,
                "total_ms": 200.0,
                "tool_calls": [
                    {
                        "tool": "read_file",
                        "label": "本地读文件",
                        "call_id": "local_c1",
                        "arguments": '{"path":"LOCAL_SAFE_ARG"}',
                        "observation": "LOCAL_SAFE_OBS",
                        "duration_ms": 12.5,
                        "is_error": False,
                    }
                ],
            },
        )
        # 2) Telegram 外部会话（必须脱敏为 telegram:*** 且剥离 arguments/observation/label/call_id）
        await state.append_turn(
            "telegram:987654321",
            "私聊机密",
            "私聊回复",
            created_at="2026-12-08T09:01:00+08:00",
            trace={
                "model": "deepseek-chat",
                "llm_calls": 1,
                "prompt_tokens": 400,
                "cached_tokens": 200,
                "completion_tokens": 40,
                "total_ms": 180.0,
                "tool_calls": [
                    {
                        "tool": "run_command",
                        "label": "PRIVATE_TG_LABEL_CANARY",
                        "call_id": "PRIVATE_TG_CALLID",
                        "arguments": '{"cmd":"PRIVATE_TG_ARG_CANARY"}',
                        "observation": "PRIVATE_TG_OBS_CANARY",
                        "duration_ms": 45.2,
                        "is_error": True,
                    }
                ],
            },
        )
        # 3) 自定义冒号前缀 feishu:1001 外部会话
        await state.append_turn(
            "feishu:1001",
            "飞书私聊",
            "飞书回复",
            created_at="2026-12-08T09:02:00+08:00",
            trace={
                "model": "deepseek-chat",
                "llm_calls": 1,
                "prompt_tokens": 300,
                "cached_tokens": 100,
                "completion_tokens": 30,
                "total_ms": 150.0,
                "tool_calls": [
                    {
                        "tool": "search_memory",
                        "label": "PRIVATE_FEISHU_LABEL",
                        "call_id": "PRIVATE_FEISHU_CID",
                        "arguments": '{"query":"PRIVATE_FEISHU_ARG_CANARY"}',
                        "observation": "PRIVATE_FEISHU_OBS_CANARY",
                        "duration_ms": 18.0,
                        "is_error": False,
                    }
                ],
            },
        )
        # 4) 自定义连字符前缀 dingtalk-889900 外部会话（验证动态走 opaque_chat_prefixes 而非只靠冒号切分）
        await state.append_turn(
            "dingtalk-889900",
            "钉钉私聊",
            "钉钉回复",
            created_at="2026-12-08T09:03:00+08:00",
            trace={
                "model": "deepseek-chat",
                "llm_calls": 1,
                "prompt_tokens": 250,
                "cached_tokens": 0,
                "completion_tokens": 25,
                "total_ms": 120.0,
                "tool_calls": [
                    {
                        "tool": "read_file",
                        "label": "PRIVATE_DING_LABEL",
                        "arguments": '{"path":"PRIVATE_DING_ARG"}',
                        "observation": "PRIVATE_DING_OBS",
                        "duration_ms": 9.0,
                        "is_error": False,
                    }
                ],
            },
        )
        # 5) 未注册通道（带冒号与无冒号两种形态），也必须故障关闭按外部会话脱敏与剥离
        await state.append_turn(
            "slack:C777888",
            "Slack 私聊",
            "Slack 回复",
            created_at="2026-12-08T09:04:00+08:00",
            trace={
                "model": "deepseek-chat",
                "llm_calls": 1,
                "prompt_tokens": 200,
                "cached_tokens": 0,
                "completion_tokens": 20,
                "total_ms": 90.0,
                "tool_calls": [
                    {
                        "tool": "web_search",
                        "label": "PRIVATE_SLACK_LABEL",
                        "arguments": '{"q":"PRIVATE_SLACK_ARG"}',
                        "observation": "PRIVATE_SLACK_OBS",
                        "duration_ms": 33.0,
                        "is_error": False,
                    }
                ],
            },
        )
        _, mystery_aid = await state.append_turn(
            "mystery_peer_777",
            "未知外部会话",
            "未知外部回复",
            created_at="2026-12-08T09:05:00+08:00",
            trace={
                "model": "deepseek-chat",
                "llm_calls": 1,
                "prompt_tokens": 100,
                "cached_tokens": 0,
                "completion_tokens": 10,
                "total_ms": 60.0,
                "tool_calls": [
                    {
                        "tool": "read_file",
                        "label": "PRIVATE_MYSTERY_LABEL",
                        "arguments": '{"p":"PRIVATE_MYSTERY_ARG"}',
                        "observation": "PRIVATE_MYSTERY_OBS",
                        "duration_ms": 5.0,
                        "is_error": False,
                    }
                ],
            },
        )
        # 构造外部轨迹里损坏的非有限 duration_ms，确认服务端优雅兜底为 None 不抛 500
        async with state.conn.execute(
            "UPDATE turn_traces SET tool_calls_json = ? WHERE message_id = ?",
            ('[{"tool":"read_file","arguments":"PRIVATE_MYSTERY_ARG","duration_ms":"bad","is_error":false}]', mystery_aid),
        ):
            pass

        transport = httpx.ASGITransport(app=web.asgi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            resp = await client.get("/api/usage?days=0&limit=50")
            assert resp.status_code == 200
            raw_text = resp.text
            data = resp.json()

            # 严厉全局泄漏扫描：任何外部原始 chat_id 或私密工具参数/观察/标签绝不得出现在响应体中
            for forbidden in (
                "987654321",
                "feishu:1001",
                "889900",
                "C777888",
                "mystery_peer_777",
                "PRIVATE_TG_LABEL_CANARY",
                "PRIVATE_TG_CALLID",
                "PRIVATE_TG_ARG_CANARY",
                "PRIVATE_TG_OBS_CANARY",
                "PRIVATE_FEISHU_LABEL",
                "PRIVATE_FEISHU_CID",
                "PRIVATE_FEISHU_ARG_CANARY",
                "PRIVATE_FEISHU_OBS_CANARY",
                "PRIVATE_DING_LABEL",
                "PRIVATE_DING_ARG",
                "PRIVATE_DING_OBS",
                "PRIVATE_SLACK_LABEL",
                "PRIVATE_SLACK_ARG",
                "PRIVATE_SLACK_OBS",
                "PRIVATE_MYSTERY_LABEL",
                "PRIVATE_MYSTERY_ARG",
                "PRIVATE_MYSTERY_OBS",
            ):
                assert forbidden not in raw_text, f"外部会话隐私泄漏：{forbidden}"

            recent = data["recent"]
            assert len(recent) == 6
            # 按 message_id 倒序核对每一条记录的 chat_id、channel_scope 与 tool_calls 白名单键
            assert [r["chat_id"] for r in recent] == [
                "***",
                "slack:***",
                "dingtalk-***",
                "feishu:***",
                "telegram:***",
                "web-study",
            ]
            assert [r["channel_scope"] for r in recent] == [
                "external",
                "external",
                "external",
                "external",
                "external",
                "local",
            ]

            for ext_row in recent[:5]:
                assert len(ext_row["tool_calls"]) == 1
                step = ext_row["tool_calls"][0]
                assert set(step.keys()) == {"tool", "duration_ms", "is_error"}
            assert recent[0]["tool_calls"][0]["duration_ms"] is None
            assert recent[4]["tool_calls"][0] == {
                "tool": "run_command",
                "duration_ms": 45.2,
                "is_error": True,
            }

            # 本地会话完整保留脱敏后的工具详情
            local_row = recent[5]
            assert local_row["tool_calls"][0]["arguments"] == '{"path":"LOCAL_SAFE_ARG"}'
            assert local_row["tool_calls"][0]["observation"] == "LOCAL_SAFE_OBS"
            assert local_row["tool_calls"][0]["label"] == "本地读文件"


# 测试真实 POST /api/chat -> /api/history 轨迹回放与 /api/usage 统计在重启前后保持一致
async def test_web_chat_persists_trace_for_history_and_usage_across_restart(
    tmp_path: Path,
) -> None:
    llm = _single_tool_usage_llm(model="deepseek-chat")
    async with _web_runtime(tmp_path, llm=llm) as (runtime, web):
        async def _probe_tool(**kwargs: object) -> ToolExecutionResult:
            return ToolExecutionResult(content=f"probe_ok:{kwargs.get('topic', '')}", is_error=False)

        runtime.app._tool_registry.register(  # noqa: SLF001
            build_tool(_probe_tool, name="usage_probe", description="用量账本探针工具", parameters={"topic": "主题"})
        )
        transport = httpx.ASGITransport(app=web.asgi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            r_chat = await client.post("/api/chat", json={"chat_id": "web", "message": "跑一下账本探针"})
            assert r_chat.status_code == 200
            assert r_chat.json()["reply"] == "已完成账本探针查询。"

    # 模拟服务完全重启（同一 data_root，无活跃 LLM），验证历史轨迹与用量账本持久不丢
    async with _web_runtime(tmp_path) as (_, web2):
        transport2 = httpx.ASGITransport(app=web2.asgi_app)
        async with httpx.AsyncClient(transport=transport2, base_url="http://127.0.0.1:8765") as client2:
            r_hist = await client2.get("/api/history?chat_id=web")
            assert r_hist.status_code == 200
            asst_msgs = [m for m in r_hist.json()["messages"] if m["role"] == "assistant"]
            assert len(asst_msgs) == 1
            trace = asst_msgs[0]["trace"]
            assert (trace["model"], trace["llm_calls"], trace["prompt_tokens"], trace["cached_tokens"], trace["completion_tokens"]) == (
                "deepseek-chat", 2, 1800, 1500, 80,
            )
            assert trace["tool_calls_count"] == 1 and trace["tool_calls"][0]["tool"] == "usage_probe"
            assert "probe_ok:ledger" in trace["tool_calls"][0]["observation"]

            r_usage = await client2.get("/api/usage?days=1")
            assert r_usage.status_code == 200
            u_data = r_usage.json()
            assert (u_data["summary"]["turns"], u_data["summary"]["total_tokens"], u_data["summary"]["tool_calls"]) == (1, 1880, 1)
            assert len(u_data["recent"]) == 1
            assert u_data["recent"][0]["channel_scope"] == "local" and u_data["recent"][0]["chat_id"] == "web"
