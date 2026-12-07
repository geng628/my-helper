"""运行时自省（静态运行身份、只读脱敏 get_runtime_status）与登录链接 TTL 扩展 TDD 单元测试。"""
from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping
from pathlib import Path

import pytest

from personal_assistant.ai import (
    AssistantMessage,
    AssistantMessageEvent,
    Context,
    StreamDone,
    StreamOptions,
    TokenUsage,
)
from personal_assistant.assistant.app import AssistantApp, build_app
from personal_assistant.assistant.builtin_tools import MemoryToolsetProvider
from personal_assistant.assistant.channels import ChannelCapabilities, ChannelRegistry
from personal_assistant.assistant.events import EventBus, OutboundMessage
from personal_assistant.assistant.memory import MemoryStore
from personal_assistant.assistant.prompts import format_system_prompt
from personal_assistant.assistant.web_auth import DEFAULT_TICKET_TTL_SECONDS, WebAuthStore
from personal_assistant.shared.primitives import REPO_ROOT, is_sandbox_shell_enabled


# 捕获每次模型请求上下文的异步假模型，用于验证系统提示词冻结与切换模型后的即时刷新
class _CapturingLLM:
    last_usage: TokenUsage | None = None

    # 初始化预设回复文本列表与请求捕获列表
    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)
        self.requests: list[Context] = []

    # 异步流式记录 Context 并返回单条完成回复
    async def stream(
        self, context: Context, options: StreamOptions | None = None
    ) -> AsyncIterator[AssistantMessageEvent]:
        del options
        self.requests.append(context)
        text = self._replies.pop(0) if self._replies else "ok"
        yield StreamDone(reason="stop", message=AssistantMessage.from_text(text, stop_reason="stop"))

    # 异步返回单条完成回复
    async def complete(
        self, context: Context, options: StreamOptions | None = None
    ) -> AssistantMessage:
        del options
        self.requests.append(context)
        text = self._replies.pop(0) if self._replies else "ok"
        return AssistantMessage.from_text(text, stop_reason="stop")

    # 兼容异步资源释放契约
    async def aclose(self) -> None:
        return None


# 模拟带敏感字段与可选故障注入的通道适配器，用于验证通用 channels 快照聚合与中心脱敏
class _IntrospectionMockChannel:
    # 初始化通道元信息、状态快照与故障开关
    def __init__(
        self,
        channel_id: str,
        prefix: str,
        *,
        snapshot: Mapping[str, object] | None = None,
        raise_on_status: str = "",
    ) -> None:
        self.channel_id = channel_id
        self.chat_prefixes = (prefix,)
        self.mirrors_proactive_to_peers = False
        self.receives_proactive_mirror = True
        self.capabilities = ChannelCapabilities(
            chat_prefixes=(prefix,),
            mirrors_proactive_to_peers=False,
            receives_proactive_mirror=True,
            default_chat_id=f"{prefix}42",
        )
        self._snapshot = dict(snapshot or {"state": "disabled", "proxy_configured": True})
        self._raise_on_status = raise_on_status

    # 判定是否拥有匹配前缀的会话
    def owns(self, chat_id: str) -> bool:
        return chat_id.startswith(self.chat_prefixes[0])

    # 返回通道就绪态
    def is_ready(self) -> bool:
        return False

    # 返回通道状态快照或触发模拟异常
    def status_snapshot(self) -> Mapping[str, object]:
        if self._raise_on_status:
            raise RuntimeError(self._raise_on_status)
        return dict(self._snapshot)

    # 兼容启动协议
    async def start(self, bus: EventBus, registry: ChannelRegistry) -> None:
        del bus, registry

    # 兼容出站投递协议
    async def deliver(self, event: OutboundMessage) -> None:
        del event

    # 兼容停止协议
    async def stop(self) -> None:
        return None


# 测试共享沙箱模式判断单源函数：显式配置优先，缺省时按 MY_HELPER_SANDBOX_SHELL 环境变量判定
def test_is_sandbox_shell_enabled_precedence() -> None:
    assert is_sandbox_shell_enabled(None, {}) is False
    assert is_sandbox_shell_enabled({}, {"MY_HELPER_SANDBOX_SHELL": "0"}) is False
    assert is_sandbox_shell_enabled({}, {"MY_HELPER_SANDBOX_SHELL": "1"}) is True
    assert is_sandbox_shell_enabled({}, {"MY_HELPER_SANDBOX_SHELL": "true"}) is True
    assert is_sandbox_shell_enabled({"sandbox_shell": True}, {"MY_HELPER_SANDBOX_SHELL": "0"}) is True
    assert is_sandbox_shell_enabled({"sandbox_shell": False}, {"MY_HELPER_SANDBOX_SHELL": "1"}) is False


# 测试静态运行身份注入、热聊期系统提示词冻结（守护 KV Cache）与切换模型后立即刷新
async def test_runtime_identity_in_system_prompt_freezes_and_refreshes_on_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_dir = tmp_path / "config"
    data_dir = tmp_path / "data"
    cfg_dir.mkdir()
    data_dir.mkdir()
    (cfg_dir / "tools.json").write_text(
        (REPO_ROOT / "config" / "tools.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (cfg_dir / "models.dsl").write_text(
        "use deepseek-reasoner sk-secret-main-key\n"
        "add deepseek sk-secret-chat-key\n"
        "consolidator deepseek\n"
        "watch deepseek\n",
        encoding="utf-8",
    )

    # 1. format_system_prompt 可选拼接【当前运行环境】区块，缺省时不注入空区块
    mem = MemoryStore(data_dir)
    plain_prompt = format_system_prompt(mem, tool_names=["get_runtime_status"])
    assert "【当前运行环境】" not in plain_prompt
    with_id = format_system_prompt(
        mem,
        tool_names=["get_runtime_status"],
        runtime_identity="- 当前模型：deepseek\n- 执行模式：docker-sandbox",
    )
    assert "【当前运行环境】" in with_id
    assert "docker-sandbox" in with_id

    # 2. AssistantApp 在热聊期冻结系统提示词；切换模型（reload_llm）必须清缓存并立即反映新模型
    fake_now = [1000.0]
    app = await AssistantApp.create(
        data_root=data_dir,
        config_path=cfg_dir / "tools.json",
        project_root=REPO_ROOT,
        auto_consolidate=False,
        auto_compact=False,
        clock=lambda: fake_now[0],
        prompt_cache_ttl_seconds=300.0,
    )
    try:
        p1 = app.get_session_system_prompt("s1", app.tools)
        assert "【当前运行环境】" in p1
        assert "deepseek-reasoner" in p1
        assert "host-readonly" in p1
        assert str(app.memory.workspace_dir) in p1
        assert "sk-secret-main-key" not in p1
        assert "sk-secret-chat-key" not in p1

        # 热聊期内即使环境变量变化，未触发刷新前冻结前缀保持字节一致（保护 KV Cache）
        fake_now[0] += 30.0
        monkeypatch.setenv("MY_HELPER_SANDBOX_SHELL", "1")
        p2 = app.get_session_system_prompt("s1", app.tools)
        assert p2 == p1

        # 切换模型后必须立刻重置会话提示词，下一轮即看到新激活模型与新执行模式
        app.reload_llm(model_name="deepseek")
        p3 = app.get_session_system_prompt("s1", app.tools)
        assert p3 != p1
        assert "deepseek-chat" in p3
        assert "docker-sandbox" in p3
        assert "sk-secret-" not in p3
    finally:
        await app.aclose()

    # 3. 通过真实异步 app.chat() 验证两轮热聊 system_prompt 字节级冻结且包含当前运行环境
    capturing = _CapturingLLM(["回复1", "回复2"])
    chat_app = await AssistantApp.create(
        data_root=tmp_path / "chat_data",
        llm=capturing,
        auto_consolidate=False,
        auto_compact=False,
        clock=lambda: fake_now[0],
        prompt_cache_ttl_seconds=300.0,
    )
    try:
        await chat_app.chat("第一问", chat_id="c1")
        fake_now[0] += 10.0
        await chat_app.chat("第二问", chat_id="c1")
        assert len(capturing.requests) == 2
        assert capturing.requests[0].system_prompt == capturing.requests[1].system_prompt
        assert "【当前运行环境】" in capturing.requests[0].system_prompt
        assert "_CapturingLLM" in capturing.requests[0].system_prompt
    finally:
        await chat_app.aclose()


# 测试 get_runtime_status 只读工具与 app.status() 同源快照：通用通道聚合、异常隔离且严格零凭据泄漏
async def test_get_runtime_status_tool_accuracy_and_strict_redaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_dir = tmp_path / "config"
    data_dir = tmp_path / "data"
    cfg_dir.mkdir()
    data_dir.mkdir()
    (cfg_dir / "tools.json").write_text(
        (REPO_ROOT / "config" / "tools.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    secret_api_key = "sk-top-secret-llm-99999"
    secret_bot_token = "123456:INTROSPECT-SECRET-TOKEN"
    secret_proxy_pass = "UltraSecretProxyPass888"
    (cfg_dir / "models.dsl").write_text(
        f"use deepseek-reasoner {secret_api_key}\n"
        f"add deepseek {secret_api_key}\n"
        "consolidator deepseek\n"
        "watch deepseek\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("MY_HELPER_SANDBOX_SHELL", "1")

    app = await build_app(
        data_root=data_dir,
        config_root=cfg_dir,
        project_root=REPO_ROOT,
        auto_consolidate=False,
        auto_compact=False,
    )
    try:
        # 注册敏感词供应器与两个通用通道（含带凭据快照与故障快照）
        app.bus.redactor.register_supplier(
            lambda: (secret_bot_token, f"http://proxyuser:{secret_proxy_pass}@127.0.0.1:7890")
        )
        app.channels.register(
            _IntrospectionMockChannel(
                "mock_remote",
                "remote:",
                snapshot={
                    "state": "disabled",
                    "proxy_configured": True,
                    "debug_url": f"http://proxyuser:{secret_proxy_pass}@127.0.0.1:7890",
                    "hint": f"tok={secret_bot_token}",
                },
            )
        )

        # 写入记忆索引、定时任务与待看 inbox
        app.memory.remember_user_statement("记录一条事实用于统计索引", message_id=1)
        app.schedule_store.add_job(
            chat_id="remote:42",
            kind="notify",
            schedule_type="daily",
            spec="09:00",
            payload="每日晨会提醒",
        )
        app.watch_store.append_inbox("重要待看事项 1", detail="详情", source="rss:test")
        app.watch_store.append_inbox("重要待看事项 2", detail="详情", source="rss:test")

        # 1. get_runtime_status 工具默认在白名单内、只读可并行、返回脱敏 JSON
        assert "get_runtime_status" in app.tools.names
        assert app.tools.is_parallel("get_runtime_status") is True
        tool_res = await app.tools.execute("get_runtime_status", "{}")
        assert tool_res.is_error is False

        # 严格零密钥/令牌/代理密码泄漏检查
        for secret in (secret_api_key, secret_bot_token, secret_proxy_pass):
            assert secret not in tool_res.content
        payload = json.loads(tool_res.content)
        status_payload = await app.status()
        status_json = json.dumps(status_payload, ensure_ascii=False)
        for secret in (secret_api_key, secret_bot_token, secret_proxy_pass):
            assert secret not in status_json

        # 2. 核心自省字段与 app.status() 同源一致（通过通用 channels 字典聚合）
        assert payload["llm_configured"] is True
        assert payload["active_model"]["alias"] == "deepseek-reasoner"
        assert payload["active_model"]["model"] == "deepseek-reasoner"
        assert payload["active_model"]["api"] == "openai-reasoning"
        assert payload["configured_models"] == ["deepseek", "deepseek-reasoner"]
        assert payload["model_roles"]["default"] == "deepseek-reasoner"
        assert payload["model_roles"]["consolidator"]["alias"] == "deepseek"
        assert payload["model_roles"]["watch"]["alias"] == "deepseek"
        assert payload["execution_mode"] == "docker-sandbox"
        assert payload["workspace_path"] == str(app.memory.workspace_dir)
        assert payload["scheduled_jobs"] == 1
        assert payload["pending_inbox"] == 2
        assert payload["memory_index"]["exists"] is True
        assert payload["memory_index"]["lines"] >= 1
        assert payload["memory_index"]["files"] >= 2
        assert payload["channels"]["mock_remote"]["state"] == "disabled"
        assert payload["channels"]["mock_remote"]["proxy_configured"] is True

        for key in (
            "active_model",
            "configured_models",
            "model_roles",
            "execution_mode",
            "workspace_path",
            "channels",
            "pending_inbox",
            "memory_index",
        ):
            assert status_payload[key] == payload[key]

        # 3. 未绑定 runtime_status 回调的独立 MemoryToolsetProvider 返回清晰结构化错误
        standalone = MemoryToolsetProvider(app.memory)
        standalone_tool = {t.name: t for t in standalone.build_tools()}["get_runtime_status"]
        unbound = await standalone_tool.run()
        assert unbound.is_error is True and "运行时状态" in unbound.content

        # 4. 单个通道状态快照抛出异常时被 ChannelRegistry 隔离为 state=error 且绝不泄密或拖垮其他通道
        app.channels.register(
            _IntrospectionMockChannel(
                "broken_channel",
                "broken:",
                raise_on_status=f"boom {secret_bot_token}",
            )
        )
        err_snap = await app.runtime_status_snapshot()
        channels_map = err_snap["channels"]
        assert isinstance(channels_map, dict)
        assert channels_map["broken_channel"]["state"] == "error"
        assert channels_map["mock_remote"]["state"] == "disabled"
        assert secret_bot_token not in json.dumps(err_snap, ensure_ascii=False)
    finally:
        await app.aclose()

    # 5. 未配置真实模型（NoopModelClient）且无 MEMORY.md 时运行身份与索引统计均返回安全空值
    noop_app = await AssistantApp.create(
        data_root=tmp_path / "noop_data",
        auto_consolidate=False,
        auto_compact=False,
    )
    try:
        assert "未配置" in noop_app.runtime_identity()
        noop_snap = await noop_app.runtime_status_snapshot()
        assert noop_snap["llm_configured"] is False
        assert noop_snap["active_model"] is None
        assert noop_snap["memory_index"] == {"exists": False, "lines": 0, "chars": 0, "files": 0}
        assert noop_snap["channels"] == {}
    finally:
        await noop_app.aclose()


# 测试登录链接默认有效期升级为 600 秒（10 分钟）以及 scripts/web_chat.py --ticket-ttl 校验与生效
def test_login_ticket_default_600s_and_cli_ticket_ttl_option(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from scripts.web_chat import main as web_main

    assert DEFAULT_TICKET_TTL_SECONDS == 600

    # 1. 默认 WebAuthStore 票据在 599 秒时仍有效，满 601 秒后过期
    now = [1_700_000_000.0]
    store = WebAuthStore(tmp_path / "ttl_data", now_fn=lambda: now[0])
    ticket_default = store.issue_ticket()
    now[0] += 599.0
    assert store.redeem_ticket(ticket_default) is not None

    ticket_expire = store.issue_ticket()
    now[0] += 601.0
    assert store.redeem_ticket(ticket_expire) is None

    # 2. --login-url --ticket-ttl <seconds> 签发指定有效期票据，且拒绝 0 / 负数
    cli_data = tmp_path / "cli_ttl_data"
    monkeypatch.setattr(
        "scripts.web_chat.build_app",
        lambda **_kw: (_ for _ in ()).throw(AssertionError("--login-url 不应触发 build_app")),
    )
    rc = web_main(["--data-dir", str(cli_data), "--login-url", "--ticket-ttl", "1800"])
    assert rc == 0
    url = capsys.readouterr().out.strip()
    assert url.startswith("http://127.0.0.1:8765/#t=")
    saved_tickets = json.loads((cli_data / "state" / "web_tickets.json").read_text(encoding="utf-8"))
    assert len(saved_tickets["tickets"]) == 1
    # 校验落盘过期时间大约距今 1800 秒（明显大于 600 秒默认）
    import time

    remaining = saved_tickets["tickets"][0]["expires_at"] - time.time()
    assert 1700 <= remaining <= 1810

    for bad_ttl in ("0", "-10"):
        with pytest.raises(ValueError, match="ticket-ttl|正整数"):
            web_main(["--data-dir", str(cli_data), "--login-url", "--ticket-ttl", bad_ttl])
