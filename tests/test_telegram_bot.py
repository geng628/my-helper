"""零依赖纯标准库 Telegram 客户端、单人白名单轮询守护、/stop 实时打断、可中断长轮询与后台推送测试。"""
from __future__ import annotations

import importlib.util
import io
import json
import random
import threading
import time
from collections.abc import Iterator
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from personal_assistant.ai import (
    AssistantMessage,
    AssistantMessageEvent,
    Context,
    StreamDone,
    StreamError,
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
from personal_assistant.assistant.telegram_bot import (
    TelegramBotConfig,
    TelegramBotRunner,
    TelegramIncomingMessage,
    load_update_offset,
    save_update_offset,
)
from personal_assistant.assistant.telegram_client import (
    TELEGRAM_MAX_MESSAGE_LEN,
    TelegramAPIError,
    TelegramClient,
    redact_telegram_token,
    split_telegram_message,
)


# 轮询等待条件满足（避免测试中使用盲目 sleep）
def _wait_until(predicate: object, *, timeout: float = 4.0) -> bool:
    assert callable(predicate)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return bool(predicate())


# 本地回环假 Telegram Bot API 服务器：支持常规调用、429、截断连接（IncompleteRead）与长轮询阻塞
class _MockTelegramServer:
    # 启动本地回环 HTTP 监听并准备更新队列与故障注入开关
    def __init__(self, expected_token: str) -> None:
        self.expected_token = expected_token
        self.updates: list[dict[str, object]] = []
        self.sent_messages: list[dict[str, object]] = []
        self.chat_actions: list[dict[str, object]] = []
        self.fail_next_send_429: float | None = None
        self.fail_next_500 = False
        self.fail_next_truncated = False
        self.block_get_updates_event: threading.Event | None = None
        self.get_updates_entered = threading.Event()
        self.get_updates_calls = 0
        self._lock = threading.Lock()
        parent = self

        # 处理模拟 Telegram Bot API 的 POST JSON 请求
        class _Handler(BaseHTTPRequestHandler):
            # 静音标准 HTTP 访问日志避免污染 pytest 输出
            def log_message(self, format: str, *args: object) -> None:
                del format, args

            # 处理所有 Telegram Bot API 方法调用
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8"))
                prefix = f"/bot{parent.expected_token}/"
                if not self.path.startswith(prefix):
                    self._send_json(401, {"ok": False, "description": "Unauthorized"})
                    return
                method = self.path[len(prefix) :]
                block_ev: threading.Event | None = None
                with parent._lock:
                    if parent.fail_next_truncated:
                        parent.fail_next_truncated = False
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", "200")
                        self.end_headers()
                        self.wfile.write(b'{"ok":true')
                        self.wfile.flush()
                        return
                    if parent.fail_next_500:
                        parent.fail_next_500 = False
                        self._send_json(
                            500,
                            {"ok": False, "description": f"boom with {parent.expected_token} and sk-leak123"},
                        )
                        return
                    if method == "getMe":
                        self._send_json(200, {"ok": True, "result": {"id": 999, "username": "my_helper_bot"}})
                        return
                    if method == "getUpdates":
                        parent.get_updates_calls += 1
                        parent.get_updates_entered.set()
                        block_ev = parent.block_get_updates_event
                if method == "getUpdates" and block_ev is not None:
                    block_ev.wait(timeout=15.0)
                    try:
                        self._send_json(200, {"ok": True, "result": []})
                    except OSError:
                        pass
                    return
                with parent._lock:
                    if method == "getUpdates":
                        offset = int(payload.get("offset") or 0)
                        due = [u for u in parent.updates if int(u["update_id"]) >= offset]
                        self._send_json(200, {"ok": True, "result": due})
                        return
                    if method == "sendMessage":
                        if parent.fail_next_send_429 is not None:
                            retry_after = parent.fail_next_send_429
                            parent.fail_next_send_429 = None
                            self._send_json(
                                429,
                                {
                                    "ok": False,
                                    "description": "Too Many Requests",
                                    "parameters": {"retry_after": retry_after},
                                },
                            )
                            return
                        parent.sent_messages.append(payload)
                        self._send_json(
                            200,
                            {
                                "ok": True,
                                "result": {
                                    "message_id": len(parent.sent_messages),
                                    "text": payload.get("text", ""),
                                },
                            },
                        )
                        return
                    if method == "sendChatAction":
                        parent.chat_actions.append(payload)
                        self._send_json(200, {"ok": True, "result": True})
                        return
                self._send_json(404, {"ok": False, "description": f"Unknown method: {method}"})

            # 写入 JSON HTTP 响应
            def _send_json(self, status: int, body: dict[str, object]) -> None:
                encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    # 关闭本地回环测试服务器
    def close(self) -> None:
        if self.block_get_updates_event is not None:
            self.block_get_updates_event.set()
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


# 确定性脚本化模型：支持常规回复、缓存命中率上报、工具调用及阻塞等待取消信号
class _FakeTelegramLLM:
    # 初始化待回放回复、可选阻塞取消事件与预设缓存命中 token
    def __init__(
        self,
        replies: list[tuple[str, list[ToolCall]]] | None = None,
        *,
        block_until_abort: bool = False,
        cached_tokens: int = 50,
    ) -> None:
        self._replies = list(replies or [("收到，这是一条测试回复。", [])])
        self.block_until_abort = block_until_abort
        self.cached_tokens = cached_tokens
        self.started_event = threading.Event()
        self.calls: int = 0

    # 流式产出测试回复，或在阻塞模式下响应 AbortSignal 立即中止
    def stream(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> Iterator[AssistantMessageEvent]:
        del context
        self.calls += 1
        self.started_event.set()
        if self.block_until_abort:
            sig = options.abort_signal if options is not None else None
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if sig is not None and sig.aborted:
                    yield StreamError(
                        reason="aborted",
                        message=AssistantMessage(),
                        error_message=sig.reason or "用户已中止",
                    )
                    return
                time.sleep(0.01)
            raise AssertionError("测试超时：未能收到 /stop 中止信号")

        text, calls = self._replies.pop(0) if self._replies else ("默认回复", [])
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
        yield StreamDone(
            reason="toolUse" if calls else "stop",
            message=msg,
            usage=TokenUsage(
                prompt_tokens=100,
                completion_tokens=20,
                cached_tokens=self.cached_tokens,
            ),
        )


# 固定种子模糊测试：校验 split_telegram_message 始终满足 <= max_len、零内容丢失与边界参数拒绝
def test_split_telegram_message_fuzz_and_edge_cases() -> None:
    assert split_telegram_message("") == []
    assert split_telegram_message("   \n\t  ") == []
    with pytest.raises(ValueError, match="max_len"):
        split_telegram_message("abc", max_len=0)

    exact = "a" * TELEGRAM_MAX_MESSAGE_LEN
    assert split_telegram_message(exact) == [exact]
    assert len(split_telegram_message("a" * (TELEGRAM_MAX_MESSAGE_LEN + 1))) == 2

    rng = random.Random(20261205)
    alphabet = ["中文测试片段", "hello", "world", "\n\n", "\n", " ", "X" * 90]
    for _ in range(150):
        max_len = rng.choice([16, 64, 256, 1024])
        raw = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 40))).strip()
        if not raw:
            assert split_telegram_message(raw, max_len=max_len) == []
            continue
        chunks = split_telegram_message(raw, max_len=max_len)
        assert chunks
        assert all(1 <= len(chunk) <= max_len for chunk in chunks)
        assert "".join(raw.split()) == "".join("".join(chunks).split())


# 验证 TelegramClient 经本地回环 Mock API 通信、分段、429、IncompleteRead 恢复及全链路脱敏
def test_telegram_client_loopback_http_redaction_429_truncated_and_proxy_validation() -> None:
    secret_token = "123456:ABC-SECRET-TOKEN-999"
    mock = _MockTelegramServer(secret_token)
    try:
        # 校验代理/基地址报错绝不泄漏内嵌账号密码
        with pytest.raises(ValueError, match="SOCKS") as exc_socks:
            TelegramClient(
                secret_token,
                api_base=mock.base_url,
                proxy_url="socks5://alice:supersecret@127.0.0.1:1080",
            )
        assert "supersecret" not in str(exc_socks.value)
        with pytest.raises(ValueError, match="api_base") as exc_base:
            TelegramClient(secret_token, api_base="ftp://bob:pw999@example.com")
        assert "pw999" not in str(exc_base.value)

        # 验证 URL 编码 token、URL 账密与 LLM sk- 密钥全部脱敏
        masked = redact_telegram_token(
            f"err {secret_token} 123456%3AABC-SECRET-TOKEN-999 http://u:p@127.0.0.1:7890 sk-abc999",
            secret_token,
        )
        assert secret_token not in masked
        assert "ABC-SECRET-TOKEN-999" not in masked
        assert "u:p@" not in masked
        assert "sk-abc999" not in masked

        client = TelegramClient(secret_token, api_base=mock.base_url, timeout=5.0)
        me = client.get_me()
        assert me["username"] == "my_helper_bot"

        long_text = ("第一段内容\n\n" * 600).strip()
        sent = client.send_message("42", long_text)
        assert len(sent) >= 2
        assert all(len(str(m["text"])) <= TELEGRAM_MAX_MESSAGE_LEN for m in mock.sent_messages)

        # HTTP 429 保留合法有界 retry_after
        mock.fail_next_send_429 = 3.5
        with pytest.raises(TelegramAPIError) as exc_429:
            client.send_message("42", "rate limited")
        assert exc_429.value.status_code == 429
        assert exc_429.value.retry_after == 3.5

        # HTTP 500 报错彻底脱敏 bot_token 与 sk- 密钥
        mock.fail_next_500 = True
        with pytest.raises(TelegramAPIError) as exc_500:
            client.get_me()
        assert secret_token not in str(exc_500.value)
        assert "sk-leak123" not in str(exc_500.value)

        # 截断响应（IncompleteRead）收敛为 TelegramAPIError 而非未捕获崩溃
        mock.fail_next_truncated = True
        with pytest.raises(TelegramAPIError):
            client.get_me()

        assert client.send_chat_action("42", "typing") is True
        assert mock.chat_actions[-1]["action"] == "typing"
    finally:
        mock.close()


# 验证 update_offset 持久化、损坏 fail-loud 与配置数字 chat_id / 小写代理环境变量解析
def test_telegram_offset_persistence_and_config_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    offset_file = tmp_path / "state" / "telegram_offset.json"
    assert load_update_offset(offset_file) == 0

    save_update_offset(offset_file, 108)
    assert load_update_offset(offset_file) == 108

    offset_file.write_text("{corrupt json", encoding="utf-8")
    with pytest.raises(ValueError, match="offset"):
        load_update_offset(offset_file)

    offset_file.write_text(json.dumps({"offset": -5}), encoding="utf-8")
    with pytest.raises(ValueError, match="offset"):
        load_update_offset(offset_file)

    with pytest.raises(ValueError, match="TELEGRAM_ALLOWED_CHAT_ID"):
        TelegramBotConfig(bot_token="1:abc", allowed_chat_id="not_a_number")

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "1:abc")
    monkeypatch.setenv("TELEGRAM_ALLOWED_CHAT_ID", "-100123")
    monkeypatch.setenv("https_proxy", "http://127.0.0.1:7890")
    cfg = TelegramBotConfig.from_env()
    assert cfg.allowed_chat_id == "-100123"
    assert cfg.proxy_url == "http://127.0.0.1:7890"


# 验证单人白名单拦截（含异常 chat.id / 非文本）、完整命令（含真 KV 命中率与 /model 热切）、实时 /stop 零脏写与后台推送
def test_telegram_bot_runner_allowlist_commands_live_stop_and_background_push(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_token = "888888:XYZ-TOKEN"
    mock = _MockTelegramServer(secret_token)
    try:
        # 准备临时 models.dsl 以验证 /model 列表与真实热切换
        cfg_dir = tmp_path / "config"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        (cfg_dir / "tools.json").write_text(
            json.dumps({"plugins": ["plugins/models_dsl.py"], "enabled_tools": ["list_files"]}),
            encoding="utf-8",
        )
        (cfg_dir / "models.dsl").write_text(
            "use deepseek sk-test-primary\nadd openai sk-test-secondary\n",
            encoding="utf-8",
        )

        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", secret_token)
        monkeypatch.setenv("TELEGRAM_ALLOWED_CHAT_ID", "777")
        monkeypatch.setenv("TELEGRAM_API_BASE", mock.base_url)
        cfg = TelegramBotConfig.from_env(offset_path=tmp_path / "data" / "state" / "telegram_offset.json")
        assert cfg.chat_id == "telegram:777"

        llm = _FakeTelegramLLM([("你好，这是 Telegram 助手回复。", [])], cached_tokens=50)
        app = AssistantApp(
            data_root=tmp_path / "data",
            config_path=cfg_dir / "tools.json",
            project_root=Path(__file__).resolve().parent.parent,
            llm=llm,
            auto_consolidate=False,
            auto_compact=False,
            today_fn=lambda: date(2026, 12, 5),
        )
        client = TelegramClient(cfg.bot_token, api_base=cfg.api_base, timeout=5.0)
        log_buf = io.StringIO()
        runner = TelegramBotRunner(app=app, client=client, config=cfg, log_stream=log_buf)

        try:
            # 1) 陌生人、chat.id=None/True、edited_message 与纯图片消息均不误触发回复
            mock.updates = [
                {"update_id": 10, "message": {"chat": {"id": 999999}, "text": "陌生人试探"}},
                {"update_id": 11, "message": {"chat": {"id": None}, "text": "空 ID"}},
                {"update_id": 12, "message": {"chat": {"id": True}, "text": "布尔 ID"}},
                {"update_id": 13, "edited_message": {"chat": {"id": 777}, "text": "编辑消息"}},
                {"update_id": 14, "message": {"chat": {"id": 777}, "photo": [{"file_id": "x"}]}},
                {"update_id": 15, "message": {"chat": {"id": 777}, "text": "你好机器人"}},
            ]
            assert runner.poll_once() == 6
            assert _wait_until(
                lambda: any("你好，这是 Telegram 助手回复。" in str(m["text"]) for m in mock.sent_messages)
            )
            assert llm.calls == 1
            assert "已静默拦截未授权会话消息：chat_id=999999" in log_buf.getvalue()
            assert load_update_offset(cfg.offset_path) == 16

            # 2) 验证 /help、/status（必须精确显示消息总数与 50.0% 真实 KV 命中率）、/model、/memory、/refresh、未知命令
            mock.updates.extend(
                [
                    {"update_id": 16, "message": {"chat": {"id": 777}, "text": "/help"}},
                    {"update_id": 17, "message": {"chat": {"id": 777}, "text": "/status"}},
                    {"update_id": 18, "message": {"chat": {"id": 777}, "text": "/model"}},
                    {"update_id": 19, "message": {"chat": {"id": 777}, "text": "/model nope"}},
                    {"update_id": 20, "message": {"chat": {"id": 777}, "text": "/model openai"}},
                    {"update_id": 21, "message": {"chat": {"id": 777}, "text": "/memory"}},
                    {"update_id": 22, "message": {"chat": {"id": 777}, "text": "/refresh"}},
                    {"update_id": 23, "message": {"chat": {"id": 777}, "text": "/nope"}},
                ]
            )
            assert runner.poll_once() == 8
            texts = [str(m["text"]) for m in mock.sent_messages]
            status_msgs = [t for t in texts if "状态：运行中（会话 telegram:777）" in t]
            assert len(status_msgs) == 1
            assert "消息总数：2" in status_msgs[0]
            assert "服务端 KV 命中率：50.0%" in status_msgs[0]
            assert any("已配置模型：deepseek、openai" in t for t in texts)
            assert any("未找到模型 'nope'" in t for t in texts)
            assert any("已热切换当前模型为：openai" in t for t in texts)
            assert any("MEMORY.md" in t for t in texts)
            assert any("已刷新" in t for t in texts)
            assert any("未知命令：/nope" in t for t in texts)
            assert all(str(m["chat_id"]) == "777" for m in mock.sent_messages)

            # 3) 验证同批次 [排队消息, /stop] 丢弃排队消息，且实时 /stop 真正中止在途回合且零脏写 SQLite
            blocking_llm = _FakeTelegramLLM(block_until_abort=True)
            app.llm = blocking_llm
            msg_count_before = app.state.count_messages(cfg.chat_id)
            mock.updates.extend(
                [
                    {"update_id": 24, "message": {"chat": {"id": 777}, "text": "开始长任务"}},
                    {"update_id": 25, "message": {"chat": {"id": 777}, "text": "排队不该跑的第二句"}},
                ]
            )
            runner.poll_once()
            assert blocking_llm.started_event.wait(timeout=2.0)

            mock.updates.append({"update_id": 26, "message": {"chat": {"id": 777}, "text": "/stop"}})
            runner.poll_once()
            assert _wait_until(
                lambda: any(str(m["text"]) == "已停止本次生成。" for m in mock.sent_messages)
            )
            assert blocking_llm.calls == 1
            assert app.state.count_messages(cfg.chat_id) == msg_count_before

            # 4) 验证隔离后台回合通过 runner.deliver 推送消息至 Telegram 并写入 source='proactive'
            bg_llm = _FakeTelegramLLM(
                [
                    (
                        "",
                        [
                            ToolCall(
                                id="push-1",
                                name="push_message",
                                arguments=json.dumps({"text": "主动推送：你的晚间复盘好了"}),
                            )
                        ],
                    ),
                    ("内部结束", []),
                ]
            )
            bg_res = app.run_background_turn(
                "发一条复盘提醒",
                target_chat_id=cfg.chat_id,
                deliver=runner.deliver,
                purpose="daily_review",
                llm=bg_llm,
            )
            assert len(bg_res.pushed_messages) == 1
            assert str(mock.sent_messages[-1]["text"]) == "主动推送：你的晚间复盘好了"
            pro = app.state.recent_proactive_messages(cfg.chat_id)
            assert len(pro) == 1
            assert pro[0]["content"] == "主动推送：你的晚间复盘好了"
        finally:
            runner.stop()
            app.close()
    finally:
        mock.close()


# 验证 serve_forever 毫秒级打断 30s 阻塞长轮询、IncompleteRead/500 退避恢复、stop() 不再续跑排队消息与脚本参数解析
def test_telegram_runner_interruptible_long_poll_stop_race_and_script_parser(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_token = "555555:SERVE-TOKEN"
    mock = _MockTelegramServer(secret_token)
    try:
        cfg = TelegramBotConfig(
            bot_token=secret_token,
            allowed_chat_id="42",
            api_base=mock.base_url,
            poll_timeout=30,
            offset_path=tmp_path / "data" / "state" / "telegram_offset.json",
            retry_base_seconds=0.02,
            retry_max_seconds=0.05,
        )
        app = AssistantApp(
            data_root=tmp_path / "data",
            project_root=tmp_path,
            auto_consolidate=False,
            auto_compact=False,
            today_fn=lambda: date(2026, 12, 5),
        )
        client = TelegramClient(cfg.bot_token, api_base=cfg.api_base, timeout=5.0)
        runner = TelegramBotRunner(app=app, client=client, config=cfg, log_stream=io.StringIO())
        try:
            # 1) 首次 500 自动退避恢复，随后进入 30s 阻塞长轮询并被 stop() 毫秒级打断
            mock.fail_next_500 = True
            mock.updates = [{"update_id": 1, "message": {"chat": {"id": 42}, "text": "试试未配置模型"}}]
            block_ev = threading.Event()
            t = threading.Thread(target=runner.serve_forever, daemon=True)
            t.start()
            assert _wait_until(
                lambda: any("尚未配置可用模型" in str(m["text"]) for m in mock.sent_messages)
            )
            # 开启阻塞长轮询并验证 stop() 在远小于 30s 内（< 2s）立即打断退出
            mock.get_updates_entered.clear()
            mock.block_get_updates_event = block_ev
            assert mock.get_updates_entered.wait(timeout=2.0)
            started_stop = time.monotonic()
            runner.stop()
            t.join(timeout=2.0)
            elapsed = time.monotonic() - started_stop
            assert not t.is_alive()
            assert elapsed < 2.0

            # 2) stop() 之后的新入队直接拒绝，绝不再启动工作线程
            assert runner._enqueue_user_message(TelegramIncomingMessage(text="停机后不该执行")) is False
        finally:
            runner.stop()
            app.close()
    finally:
        mock.close()

    # 验证 scripts/telegram_bot.py 参数解析器可独立导入与解析
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "telegram_bot.py"
    spec = importlib.util.spec_from_file_location("telegram_bot_script_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    parser = mod._build_parser()
    assert "data/workspace/watch/sources/" in parser.format_help()
    assert "sources/probes/" not in parser.format_help()
    parsed = parser.parse_args(
        [
            "--allowed-chat-id",
            "123",
            "--proxy",
            "http://127.0.0.1:7890",
            "--poll-timeout",
            "15",
            "--scheduler-interval",
            "2.5",
        ]
    )
    assert parsed.allowed_chat_id == "123"
    assert parsed.proxy == "http://127.0.0.1:7890"
    assert parsed.poll_timeout == 15
    assert parsed.scheduler_interval == 2.5

    # 验证启动期非法 --scheduler-interval 抛错时仍确定性调用 app.close()，绝不泄漏资源
    closed = {"flag": False}
    real_build_app = mod.build_app

    # 包装 build_app 以记录 app.close() 是否在启动失败路径被确定性执行
    def _tracking_build_app(*args: object, **kwargs: object) -> AssistantApp:
        inst = real_build_app(*args, **kwargs)
        orig_close = inst.close

        # 记录关闭调用并透传原关闭逻辑
        def _wrapped_close() -> None:
            closed["flag"] = True
            orig_close()

        monkeypatch.setattr(inst, "close", _wrapped_close)
        return inst

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123456:TEST-CLOSE")
    monkeypatch.setattr(mod, "build_app", _tracking_build_app)
    with pytest.raises(ValueError, match="poll_interval"):
        mod.main(
            [
                "--allowed-chat-id",
                "123",
                "--scheduler-interval",
                "0",
                "--data-dir",
                str(tmp_path / "bad_start_data"),
                "--config-dir",
                str(tmp_path / "empty_cfg"),
            ]
        )
    assert closed["flag"] is True


# 验证 Telegram /jobs 命令家族、SchedulerDaemon 并发触发 notify/run、跨会话隔离与非阻塞响应
def test_telegram_jobs_commands_and_non_blocking_scheduler_daemon(tmp_path: Path) -> None:
    from datetime import datetime

    from personal_assistant.assistant.scheduler import SchedulerDaemon
    from personal_assistant.shared.primitives import SHANGHAI_TZ

    secret_token = "555555:SCHED-BOT"
    mock = _MockTelegramServer(secret_token)
    try:
        cfg = TelegramBotConfig(
            bot_token=secret_token,
            allowed_chat_id="777",
            api_base=mock.base_url,
            poll_timeout=1,
            offset_path=tmp_path / "data" / "state" / "telegram_offset.json",
        )
        llm = _FakeTelegramLLM(
            [
                ("", [ToolCall(id="bg-push", name="push_message", arguments=json.dumps({"text": "定时巡检汇总完毕"}))]),
                ("巡检结束", []),
            ]
        )
        app = AssistantApp(
            data_root=tmp_path / "data",
            project_root=tmp_path,
            llm=llm,
            auto_consolidate=False,
            auto_compact=False,
            today_fn=lambda: date(2026, 12, 5),
        )
        client = TelegramClient(cfg.bot_token, api_base=cfg.api_base, timeout=5.0)
        runner = TelegramBotRunner(app=app, client=client, config=cfg, log_stream=io.StringIO())
        try:
            # 1) 空列表时 /jobs 返回清晰提示，/status 含 生效定时任务：0
            mock.updates = [
                {"update_id": 1, "message": {"chat": {"id": 777}, "text": "/jobs"}},
                {"update_id": 2, "message": {"chat": {"id": 777}, "text": "/status"}},
            ]
            runner.poll_once()
            texts = [str(m["text"]) for m in mock.sent_messages]
            assert any("当前没有生效中的定时任务" in t for t in texts)
            assert any("生效定时任务：0" in t for t in texts)

            # 2) 创建本会话 3 条任务与 default 会话 1 条干扰任务（验证跨会话隔离）
            t0 = datetime(2026, 12, 5, 10, 0, tzinfo=SHANGHAI_TZ)
            job_cancel = app.schedule_store.add_job(
                chat_id=cfg.chat_id,
                kind="notify",
                schedule_type="daily",
                spec="20:00",
                payload="准备取消的晚间提醒",
                now=t0,
            )
            job_notify = app.schedule_store.add_job(
                chat_id=cfg.chat_id,
                kind="notify",
                schedule_type="once",
                spec="2026-12-05 10:05",
                payload="十点零五喝水提醒",
                now=t0,
            )
            job_run = app.schedule_store.add_job(
                chat_id=cfg.chat_id,
                kind="run",
                schedule_type="once",
                spec="2026-12-05 10:05",
                payload="运行一次后台定时汇总",
                now=t0,
            )
            other_job = app.schedule_store.add_job(
                chat_id="default",
                kind="notify",
                schedule_type="once",
                spec="2026-12-05 10:05",
                payload="不应发到 Telegram 的 CLI 提醒",
                now=t0,
            )

            # 3) 验证 /jobs 列表、/status 仅统计本会话任务数（不混入 default）、/jobs cancel 与 /jobs all
            mock.updates = [
                {"update_id": 3, "message": {"chat": {"id": 777}, "text": "/jobs"}},
                {"update_id": 4, "message": {"chat": {"id": 777}, "text": "/status"}},
                {"update_id": 5, "message": {"chat": {"id": 777}, "text": f"/jobs cancel {other_job.job_id}"}},
                {"update_id": 6, "message": {"chat": {"id": 777}, "text": f"/jobs cancel {job_cancel.job_id}"}},
                {"update_id": 7, "message": {"chat": {"id": 777}, "text": "/jobs badarg"}},
                {"update_id": 8, "message": {"chat": {"id": 777}, "text": "/jobs all"}},
            ]
            runner.poll_once()
            texts = [str(m["text"]) for m in mock.sent_messages]
            assert any(job_notify.job_id in t and other_job.job_id not in t for t in texts)
            assert any("生效定时任务：3" in t for t in texts)
            assert any("无权取消" in t for t in texts)
            assert any(f"已取消定时任务 `{job_cancel.job_id}`" in t for t in texts)
            assert any("用法：/jobs [all | cancel <job_id>]" in t for t in texts)
            assert any("[cancelled]" in t and job_cancel.job_id in t for t in texts)

            # 4) 启动限定 chat_id=cfg.chat_id 的 SchedulerDaemon：触发本会话 notify + run，不碰 default 任务
            engine = app.create_scheduler_engine(
                deliver=lambda _cid, text: runner.deliver(text),
                chat_id=cfg.chat_id,
                now_fn=lambda: datetime(2026, 12, 5, 10, 6, tzinfo=SHANGHAI_TZ),
            )
            daemon = SchedulerDaemon(engine, poll_interval=0.02, log_stream=io.StringIO())
            daemon.start()
            try:
                assert _wait_until(
                    lambda: (
                        any("十点零五喝水提醒" in str(m["text"]) for m in mock.sent_messages)
                        and any("定时巡检汇总完毕" in str(m["text"]) for m in mock.sent_messages)
                        and app.schedule_store.get_job(job_notify.job_id).status == "completed"
                        and app.schedule_store.get_job(job_run.job_id).status == "completed"
                    )
                )
            finally:
                daemon.stop(timeout=2.0)

            # default 会话任务原封不动，telegram:777 两条任务均已完成并投影为 source='proactive'
            assert app.schedule_store.get_job(other_job.job_id).status == "active"
            assert not any("不应发到 Telegram" in str(m["text"]) for m in mock.sent_messages)
            assert app.schedule_store.get_job(job_notify.job_id).status == "completed"
            assert app.schedule_store.get_job(job_run.job_id).status == "completed"
            pro_contents = {
                m["content"]
                for m in app.state.active_messages(cfg.chat_id)
                if m["source"] == "proactive"
            }
            assert pro_contents == {"十点零五喝水提醒", "定时巡检汇总完毕"}
        finally:
            runner.stop()
            app.close()
    finally:
        mock.close()


# 多线程随机风暴并发测试：混入陌生人/异常帧/命令/随机故障/并发后台推送与随机停机，严守安全、零脏写与停机不变式
def test_telegram_bot_runner_concurrent_storm_fuzz_and_invariants(tmp_path: Path) -> None:
    rng = random.Random(2026120502)
    secret_token = "777777:STORM-TOKEN-XYZ"
    secret_llm_key = "sk-storm-secret-999"

    for round_idx in range(6):
        mock = _MockTelegramServer(secret_token)
        round_dir = tmp_path / f"round_{round_idx}"
        offset_file = round_dir / "data" / "state" / "telegram_offset.json"
        log_buf = io.StringIO()
        thread_errors: list[BaseException] = []

        # 模拟带随机延迟、偶发抛密错与实时响应 AbortSignal 的并发模型
        class _StormLLM:
            # 绑定随机种子与凭据字符串用于验证异常全脱敏
            def __init__(self, seed: int) -> None:
                self._rng = random.Random(seed)

            # 按随机节奏产出回复、模拟异常或响应取消
            def stream(
                self,
                context: Context,
                options: StreamOptions | None = None,
            ) -> Iterator[AssistantMessageEvent]:
                del context
                sig = options.abort_signal if options is not None else None
                delay = self._rng.uniform(0.002, 0.02)
                deadline = time.monotonic() + delay
                while time.monotonic() < deadline:
                    if sig is not None and sig.aborted:
                        yield StreamError(
                            reason="aborted",
                            message=AssistantMessage(),
                            error_message=sig.reason or "aborted",
                        )
                        return
                    time.sleep(0.002)
                if self._rng.random() < 0.15:
                    raise RuntimeError(f"upstream failed with {secret_llm_key} and {secret_token}")
                text = f"storm-reply-{round_idx}-{self._rng.randint(1, 999)}"
                yield StreamStart()
                yield TextStart(content_index=0)
                yield TextDelta(content_index=0, text=text)
                yield TextEnd(content_index=0, text=text)
                yield StreamDone(
                    reason="stop",
                    message=AssistantMessage(blocks=(TextBlock(text=text),)),
                    usage=TokenUsage(prompt_tokens=80, completion_tokens=16, cached_tokens=40),
                )

        app = AssistantApp(
            data_root=round_dir / "data",
            project_root=tmp_path,
            llm=_StormLLM(2026120502 + round_idx),
            auto_consolidate=False,
            auto_compact=False,
            today_fn=lambda: date(2026, 12, 5),
        )
        cfg = TelegramBotConfig(
            bot_token=secret_token,
            allowed_chat_id="777",
            api_base=mock.base_url,
            poll_timeout=0,
            offset_path=offset_file,
            retry_base_seconds=0.005,
            retry_max_seconds=0.02,
        )
        client = TelegramClient(cfg.bot_token, api_base=cfg.api_base, timeout=5.0)
        runner = TelegramBotRunner(app=app, client=client, config=cfg, log_stream=log_buf)

        try:
            # 守护线程持续运行 serve_forever，捕获任何未处理崩溃
            def _run_serve() -> None:
                try:
                    runner.serve_forever()
                except BaseException as exc:  # noqa: BLE001
                    thread_errors.append(exc)

            # 并发后台回合线程：在风暴期间尝试带 skip_if_busy 的后台推送
            def _run_bg() -> None:
                bg_llm = _FakeTelegramLLM(
                    [
                        (
                            "",
                            [
                                ToolCall(
                                    id=f"bg-{round_idx}",
                                    name="push_message",
                                    arguments=json.dumps({"text": f"bg-push-{round_idx}"}),
                                )
                            ],
                        ),
                        ("done", []),
                    ]
                )
                try:
                    app.run_background_turn(
                        "风暴期间后台检查",
                        target_chat_id=cfg.chat_id,
                        deliver=runner.deliver,
                        purpose="watch_wake",
                        llm=bg_llm,
                        skip_if_busy=True,
                    )
                except BaseException as exc:  # noqa: BLE001
                    thread_errors.append(exc)

            serve_thread = threading.Thread(target=_run_serve, daemon=True)
            bg_thread = threading.Thread(target=_run_bg, daemon=True)
            bg_started = False
            serve_thread.start()

            next_uid = 1
            for _ in range(18):
                kind = rng.choices(
                    ["stranger", "bad_shape", "cmd", "chat", "stop_cmd", "fault"],
                    weights=[18, 12, 18, 28, 12, 12],
                    k=1,
                )[0]
                with mock._lock:
                    if kind == "stranger":
                        bad_cid = rng.choice([999, -42, None, True, "abc"])
                        mock.updates.append({"update_id": next_uid, "message": {"chat": {"id": bad_cid}, "text": "hi"}})
                        next_uid += 1
                    elif kind == "bad_shape":
                        mock.updates.append(
                            rng.choice(
                                [
                                    {"update_id": next_uid, "edited_message": {"chat": {"id": 777}, "text": "edit"}},
                                    {"update_id": next_uid, "message": {"chat": {"id": 777}, "photo": []}},
                                ]
                            )
                        )
                        next_uid += 1
                    elif kind == "cmd":
                        cmd = rng.choice(["/help", "/status", "/inbox", "/watches", "/log", "/refresh", "/memory", "/unknown"])
                        mock.updates.append({"update_id": next_uid, "message": {"chat": {"id": 777}, "text": cmd}})
                        next_uid += 1
                    elif kind == "chat":
                        mock.updates.append(
                            {"update_id": next_uid, "message": {"chat": {"id": 777}, "text": f"msg-{next_uid}"}}
                        )
                        next_uid += 1
                    elif kind == "stop_cmd":
                        mock.updates.append({"update_id": next_uid, "message": {"chat": {"id": 777}, "text": "/stop"}})
                        next_uid += 1
                    else:
                        fault = rng.choice(["500", "truncated", "429"])
                        if fault == "500":
                            mock.fail_next_500 = True
                        elif fault == "truncated":
                            mock.fail_next_truncated = True
                        else:
                            mock.fail_next_send_429 = 0.005
                if next_uid >= 8 and not bg_started:
                    bg_started = True
                    bg_thread.start()
                time.sleep(0.004)

            if not bg_started:
                bg_started = True
                bg_thread.start()
            bg_thread.join(timeout=3.0)
            runner.stop(timeout=3.0)
            serve_thread.join(timeout=3.0)

            # 不变式 1：零未捕获异常，全部线程干净退出，停机后拒绝入队
            assert thread_errors == []
            assert not serve_thread.is_alive()
            assert runner._enqueue_user_message(TelegramIncomingMessage(text="after-stop")) is False

            # 不变式 2：零未授权外发，零密钥/令牌泄漏
            with mock._lock:
                sent_snapshot = list(mock.sent_messages)
            assert all(str(m["chat_id"]) == "777" for m in sent_snapshot)
            all_sent_text = "\n".join(str(m.get("text") or "") for m in sent_snapshot)
            all_logs = log_buf.getvalue()
            for leaked in (secret_token, secret_llm_key):
                assert leaked not in all_sent_text
                assert leaked not in all_logs

            # 不变式 3：持久化 offset 合法且与内存同步
            persisted_offset = load_update_offset(offset_file)
            assert persisted_offset == runner._offset
            assert persisted_offset >= 0

            # 不变式 4：SessionRuntime 与 SQLite 零脏写（chat 消息严格成对，proactive 消息必已真实外发）
            app.session_runtime.verify_invariants()
            assert app.session_runtime.active_abort_count() == 0
            all_msgs = app.state.active_messages(cfg.chat_id)
            chat_msgs = [m for m in all_msgs if m["source"] == "chat"]
            pro_msgs = [m for m in all_msgs if m["source"] == "proactive"]
            assert len(chat_msgs) % 2 == 0
            for idx in range(0, len(chat_msgs), 2):
                assert chat_msgs[idx]["role"] == "user"
                assert chat_msgs[idx + 1]["role"] == "assistant"
            sent_texts_set = {str(m.get("text") or "") for m in sent_snapshot}
            for pm in pro_msgs:
                assert pm["role"] == "assistant"
                assert str(pm["content"]) in sent_texts_set
        finally:
            runner.stop()
            app.close()
            mock.close()


# 验证 Telegram /inbox /watches /log /status 命令、WatchDaemon 端到端主动唤醒推送与 scripts/telegram_bot.py 三守护参数
def test_telegram_watch_commands_watch_daemon_e2e_and_script_watch_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from datetime import datetime

    from personal_assistant.assistant.watch_store import WatchEventDraft
    from personal_assistant.assistant.watchman import WatchDaemon, WatchmanPolicy
    from personal_assistant.shared.primitives import SHANGHAI_TZ

    secret_token = "555555:WATCH-BOT"
    mock = _MockTelegramServer(secret_token)
    try:
        cfg = TelegramBotConfig(
            bot_token=secret_token,
            allowed_chat_id="777",
            api_base=mock.base_url,
            poll_timeout=1,
            offset_path=tmp_path / "data" / "state" / "telegram_offset.json",
        )
        main_llm = _FakeTelegramLLM(
            [
                (
                    "",
                    [
                        ToolCall(
                            id="wake-push-1",
                            name="push_message",
                            arguments=json.dumps({"text": "【值班唤醒】论文截稿就在明天！"}),
                        )
                    ],
                ),
                ("已告知用户", []),
            ]
        )
        watch_llm = _FakeTelegramLLM(
            [
                (
                    json.dumps(
                        {
                            "decisions": [
                                {"id": "evt-000001", "action": "wake", "reason": "命中嘱托"},
                                {"id": "evt-000002", "action": "inbox", "reason": "稍后阅读"},
                            ]
                        },
                        ensure_ascii=False,
                    ),
                    [],
                ),
            ]
        )
        fixed_now = datetime(2026, 12, 5, 15, 0, tzinfo=SHANGHAI_TZ)
        app = AssistantApp(
            data_root=tmp_path / "data",
            project_root=tmp_path,
            llm=main_llm,
            watch_llm=watch_llm,
            auto_consolidate=False,
            auto_compact=False,
            today_fn=lambda: fixed_now.date(),
        )
        client = TelegramClient(cfg.bot_token, api_base=cfg.api_base, timeout=5.0)
        runner = TelegramBotRunner(app=app, client=client, config=cfg, log_stream=io.StringIO())
        try:
            # 1) 工作区尚空时，/inbox、/watches、/log 返回友好中文空提示，/help 列出三个新命令
            mock.updates.extend(
                [
                    {"update_id": 1, "message": {"chat": {"id": 777}, "text": "/help"}},
                    {"update_id": 2, "message": {"chat": {"id": 777}, "text": "/inbox"}},
                    {"update_id": 3, "message": {"chat": {"id": 777}, "text": "/watches"}},
                    {"update_id": 4, "message": {"chat": {"id": 777}, "text": "/log"}},
                    {"update_id": 5, "message": {"chat": {"id": 777}, "text": "/log bad-date"}},
                    {"update_id": 6, "message": {"chat": {"id": 777}, "text": "/log 2026-02-30"}},
                ]
            )
            assert runner.poll_once() == 6
            initial_texts = [str(m["text"]) for m in mock.sent_messages]
            assert any("/inbox" in t and "/watches" in t and "/log" in t for t in initial_texts)
            assert any("待看列表（inbox.md）为空" in t for t in initial_texts)
            assert any("嘱托清单（WATCH.md）为空" in t for t in initial_texts)
            assert any("暂无值班流水记录" in t for t in initial_texts)
            assert any("用法：/log [YYYY-MM-DD]" in t for t in initial_texts)
            assert any("日期无效" in t for t in initial_texts)

            # 2) 写入嘱托与观察事件，通过 app.create_watchman_engine + WatchDaemon.run_once 真实走完端到端推送
            app.watch_store.ensure_workspace()
            app.watch_store.watch_file.write_text("# 嘱托\n- 论文截稿务必提醒\n", encoding="utf-8")
            app.watch_store.emit_many(
                [
                    WatchEventDraft(source="local:memory_deadline", title="论文截稿提醒"),
                    WatchEventDraft(source="rss:tech", title="内核架构长文", url="https://example.com/kernel"),
                ],
                now=fixed_now,
            )
            engine = app.create_watchman_engine(
                target_chat_id=cfg.chat_id,
                deliver=runner.deliver,
                policy=WatchmanPolicy(max_wakes_per_day=5, daily_review_time="21:30"),
                now_fn=lambda: fixed_now,
            )
            daemon = WatchDaemon(engine, poll_interval=1.0, log_stream=io.StringIO())
            tick_out, rev_out = daemon.run_once(now=fixed_now)
            assert tick_out.status == "ok" and tick_out.waked == 1 and tick_out.inboxed == 1 and tick_out.pushed == 1
            assert rev_out.status == "not_due"
            assert any("【值班唤醒】论文截稿就在明天！" in str(m["text"]) for m in mock.sent_messages)

            # 3) 通过 Telegram 命令实时查看 /inbox、/watches、/log、/log 2026-12-05 与 /status
            before_count = len(mock.sent_messages)
            mock.updates.extend(
                [
                    {"update_id": 7, "message": {"chat": {"id": 777}, "text": "/inbox"}},
                    {"update_id": 8, "message": {"chat": {"id": 777}, "text": "/watches"}},
                    {"update_id": 9, "message": {"chat": {"id": 777}, "text": "/log 2026-12-05"}},
                    {"update_id": 10, "message": {"chat": {"id": 777}, "text": "/status"}},
                ]
            )
            assert runner.poll_once() == 4
            after_texts = [str(m["text"]) for m in mock.sent_messages[before_count:]]
            assert any("内核架构长文" in t for t in after_texts)
            assert any("论文截稿务必提醒" in t for t in after_texts)
            assert any("evt-000001" in t and "值班模型" in t for t in after_texts)
            assert any("值班：未消费事件 0 条｜今日唤醒 1 次" in t for t in after_texts)

            # 4) 超长日志/待看有界截断防 429 与全角数字日期拒绝；软链接篡改 inbox.md 友好报错；事件损坏时 /status 展示异常
            (app.watch_store.log_dir / "2026-12-04.md").write_text("L" * 9500 + "\nTAIL_MARKER\n", encoding="utf-8")
            mock.updates.extend(
                [
                    {"update_id": 11, "message": {"chat": {"id": 777}, "text": "/log 2026-12-04"}},
                    {"update_id": 12, "message": {"chat": {"id": 777}, "text": "/log ２０２６-１２-０５"}},
                ]
            )
            before_trunc = len(mock.sent_messages)
            assert runner.poll_once() == 2
            trunc_joined = "\n".join(str(m["text"]) for m in mock.sent_messages[before_trunc:])
            assert "日志较长，仅展示最近部分" in trunc_joined and "TAIL_MARKER" in trunc_joined
            assert "用法：/log [YYYY-MM-DD]" in trunc_joined

            decoy = tmp_path / "decoy.md"
            decoy.write_text("secret", encoding="utf-8")
            app.watch_store.inbox_file.unlink()
            app.watch_store.inbox_file.symlink_to(decoy)
            mock.updates.append({"update_id": 13, "message": {"chat": {"id": 777}, "text": "/inbox"}})
            assert runner.poll_once() == 1
            assert "读取值班文件失败" in str(mock.sent_messages[-1]["text"])

            (app.watch_store.events_dir / "2026-12-05.jsonl").write_text("{broken\n", encoding="utf-8")
            mock.updates.append({"update_id": 14, "message": {"chat": {"id": 777}, "text": "/status"}})
            assert runner.poll_once() == 1
            assert "值班状态异常" in str(mock.sent_messages[-1]["text"])
        finally:
            runner.stop()
            app.close()
    finally:
        mock.close()

    # 5) 验证 scripts/telegram_bot.py 新增值班 CLI 参数解析、非法值 fail-fast 与 --watch-interval 0/正值三守护停机
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "telegram_bot.py"
    spec = importlib.util.spec_from_file_location("telegram_bot_script_watch_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    parser = mod._build_parser()
    assert "data/workspace/watch/sources/" in parser.format_help()
    assert "sources/probes/" not in parser.format_help()
    parsed = parser.parse_args(
        [
            "--watch-interval",
            "120",
            "--enable-watch-probes",
            "--watch-max-wakes",
            "3",
            "--daily-review-time",
            "22:00",
        ]
    )
    assert parsed.watch_interval == 120.0
    assert parsed.enable_watch_probes is True
    assert parsed.watch_max_wakes == 3
    assert parsed.daily_review_time == "22:00"

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123456:WATCH-SCRIPT")
    with pytest.raises(ValueError, match="--watch-interval"):
        mod.main(["--allowed-chat-id", "123", "--watch-interval", "-1"])
    with pytest.raises(ValueError, match="daily_review_time"):
        mod.main(["--allowed-chat-id", "123", "--daily-review-time", "99:99"])

    # 6) 真实跑通 scripts/telegram_bot.py main() 三守护（WatchDaemon + SchedulerDaemon + TelegramBotRunner）启动与 SIGTERM 并发停机
    import os
    import signal

    live_token = "555555:LIVE-THREE-DAEMONS"
    live_mock = _MockTelegramServer(live_token)
    try:
        live_mock.block_get_updates_event = threading.Event()
        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", live_token)

        # 等长轮询进入阻塞后向本进程发送 SIGTERM，验证三守护在 2 秒内协同干净退出
        def _trigger_sigterm() -> None:
            if live_mock.get_updates_entered.wait(timeout=3.0):
                os.kill(os.getpid(), signal.SIGTERM)

        killer = threading.Thread(target=_trigger_sigterm, daemon=True)
        killer.start()
        started = time.monotonic()
        rc = mod.main(
            [
                "--allowed-chat-id",
                "777",
                "--api-base",
                live_mock.base_url,
                "--poll-timeout",
                "10",
                "--scheduler-interval",
                "0.5",
                "--watch-interval",
                "0.5",
                "--data-dir",
                str(tmp_path / "live_three_data"),
                "--config-dir",
                str(tmp_path / "live_three_empty_cfg"),
            ]
        )
        killer.join(timeout=2.0)
        assert rc == 0
        assert (time.monotonic() - started) < 3.0

        # 7) 实测 --watch-interval 0 显式关闭 WatchDaemon 时同样正常启停
        live_mock.get_updates_entered.clear()
        killer2 = threading.Thread(target=_trigger_sigterm, daemon=True)
        killer2.start()
        rc_off = mod.main(
            [
                "--allowed-chat-id",
                "777",
                "--api-base",
                live_mock.base_url,
                "--poll-timeout",
                "10",
                "--scheduler-interval",
                "0.5",
                "--watch-interval",
                "0",
                "--data-dir",
                str(tmp_path / "live_no_watch_data"),
                "--config-dir",
                str(tmp_path / "live_three_empty_cfg"),
            ]
        )
        killer2.join(timeout=2.0)
        assert rc_off == 0
    finally:
        live_mock.close()


# 验证独立脚本 scripts/telegram_bot.py 启动期 getMe 有界退避重试、401 永久错误快速失败与停机中断
def test_telegram_bot_script_boot_get_me_bounded_retry_and_abort() -> None:
    import scripts.telegram_bot as script_mod
    from personal_assistant.ai import AbortController

    secret_tok = "666666:BOOT-RETRY-SECRET-999"
    cfg = TelegramBotConfig(
        bot_token=secret_tok,
        allowed_chat_id="777",
        proxy_url="http://user:p@ssBoot99@127.0.0.1:7890",
    )

    # 模拟可控返回序列的 TelegramClient 替身
    class _FakeBootClient:
        # 初始化每次 get_me 调用的结果队列（dict 或待抛异常）
        def __init__(self, responses: list[object]) -> None:
            self._responses = list(responses)
            self.calls = 0

        # 按序返回成功结果或抛出预设异常
        def get_me(self, *, abort_signal: object = None) -> dict[str, object]:
            del abort_signal
            self.calls += 1
            item = self._responses.pop(0)
            if isinstance(item, BaseException):
                raise item
            assert isinstance(item, dict)
            return item

    # 1) 503 + 429(retry_after=0.01) 后第 3 次成功，日志彻底脱敏令牌与代理密码
    log1 = io.StringIO()
    c_ok = _FakeBootClient(
        [
            TelegramAPIError(f"HTTP 503 for {secret_tok} p@ssBoot99", method="getMe", status_code=503),
            TelegramAPIError("HTTP 429", method="getMe", status_code=429, retry_after=0.01),
            {"id": 1, "username": "boot_ok_bot"},
        ]
    )
    me = script_mod._connect_get_me_with_retry(
        c_ok,  # type: ignore[arg-type]
        config=cfg,
        max_attempts=4,
        retry_base_seconds=0.01,
        retry_max_seconds=0.05,
        log_stream=log1,
    )
    assert me == {"id": 1, "username": "boot_ok_bot"}
    assert c_ok.calls == 3
    assert secret_tok not in log1.getvalue() and "p@ssBoot99" not in log1.getvalue()

    # 2) 401 永久鉴权错误立即失败（仅调用 1 次，绝不空转重试）
    log2 = io.StringIO()
    c_401 = _FakeBootClient([TelegramAPIError(f"HTTP 401 {secret_tok}", method="getMe", status_code=401)])
    with pytest.raises(TelegramAPIError) as exc_401:
        script_mod._connect_get_me_with_retry(
            c_401,  # type: ignore[arg-type]
            config=cfg,
            max_attempts=5,
            retry_base_seconds=0.01,
            retry_max_seconds=0.05,
            log_stream=log2,
        )
    assert exc_401.value.status_code == 401
    assert c_401.calls == 1
    assert secret_tok not in log2.getvalue()

    # 3) 持续 500 耗尽有界次数后抛出异常（精确重试 max_attempts 次）
    c_exhaust = _FakeBootClient(
        [TelegramAPIError("HTTP 500", method="getMe", status_code=500) for _ in range(3)]
    )
    with pytest.raises(TelegramAPIError):
        script_mod._connect_get_me_with_retry(
            c_exhaust,  # type: ignore[arg-type]
            config=cfg,
            max_attempts=3,
            retry_base_seconds=0.01,
            retry_max_seconds=0.02,
            log_stream=io.StringIO(),
        )
    assert c_exhaust.calls == 3

    # 4) 退避睡眠期间收到 AbortSignal 立即中断并返回 None（绝不睡满退避时长）
    abort_ctrl = AbortController()
    c_abort = _FakeBootClient([TelegramAPIError("network down", method="getMe", status_code=None)])

    # 50ms 后触发取消信号唤醒退避等待
    def _fire_abort() -> None:
        time.sleep(0.05)
        abort_ctrl.abort("SIGTERM")

    t_ab = threading.Thread(target=_fire_abort, daemon=True)
    t_ab.start()
    t0 = time.monotonic()
    res_ab = script_mod._connect_get_me_with_retry(
        c_abort,  # type: ignore[arg-type]
        config=cfg,
        abort_signal=abort_ctrl.signal,
        max_attempts=5,
        retry_base_seconds=30.0,
        retry_max_seconds=60.0,
        log_stream=io.StringIO(),
    )
    t_ab.join(timeout=2.0)
    assert res_ab is None
    assert (time.monotonic() - t0) < 1.5

    # 5) 服务端返回 retry_after=0.0 时必须回退到 retry_base_seconds（绝不 0ms 热旋）
    c_zero = _FakeBootClient(
        [
            TelegramAPIError("HTTP 429 zero", method="getMe", status_code=429, retry_after=0.0),
            {"id": 2, "username": "zero_fallback_bot"},
        ]
    )
    t_z = time.monotonic()
    me_z = script_mod._connect_get_me_with_retry(
        c_zero,  # type: ignore[arg-type]
        config=cfg,
        max_attempts=3,
        retry_base_seconds=0.05,
        retry_max_seconds=0.1,
        log_stream=io.StringIO(),
    )
    assert me_z == {"id": 2, "username": "zero_fallback_bot"}
    assert c_zero.calls == 2
    assert (time.monotonic() - t_z) >= 0.04
