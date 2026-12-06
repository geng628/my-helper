"""持久化 Telegram 配置存储与可热启停 ProactiveRuntime 单元测试（TDD）。"""
from __future__ import annotations

import io
import json
import os
import random
import stat
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from personal_assistant.assistant.app import AssistantApp
from personal_assistant.assistant.proactive_runtime import (
    ProactiveRuntime,
    TelegramStoredConfig,
    load_telegram_config,
    save_telegram_config,
)


_PROACTIVE_THREAD_NAMES = frozenset(
    {
        "my-helper-telegram-poll",
        "my-helper-telegram-turn-worker",
        "my-helper-telegram-reconnect",
        "my-helper-scheduler-daemon",
        "my-helper-watch-daemon",
    }
)


# 收集当前进程内仍存活的主动守护相关线程列表（用于零线程泄漏断言）
def _live_proactive_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.is_alive() and t.name in _PROACTIVE_THREAD_NAMES]


# 有界轮询等待谓词成立（禁止盲目 sleep）
def _wait_until(predicate: object, *, timeout: float = 3.0) -> bool:
    assert callable(predicate)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return bool(predicate())


# 本地回环模拟 Telegram Bot API 服务器，支持多令牌切换、长轮询阻塞与请求计数
class _LoopbackTelegramServer:
    # 启动绑定 127.0.0.1:0 的回环测试服务并初始化可动态调整的令牌与响应钩子
    def __init__(self, valid_tokens: dict[str, str], *, updates_hold_seconds: float = 0.0) -> None:
        self.valid_tokens = dict(valid_tokens)
        self.updates_hold_seconds = updates_hold_seconds
        self.sent_messages: list[dict[str, object]] = []
        self.get_me_calls: list[str] = []
        self.get_updates_calls: list[str] = []
        self.get_updates_payloads: list[dict[str, object]] = []
        self.proxy_auth_headers: list[str] = []
        self.updates_response: object = []
        self.updates_error_status: int | None = None
        self.updates_error_description: str = ""
        self.block_updates_event: threading.Event | None = None
        self.updates_entered = threading.Event()
        self.block_get_me_event: threading.Event | None = None
        self.get_me_entered = threading.Event()
        self._closing = threading.Event()
        self.fail_get_me_token: str | None = None
        self.get_me_error_queue: list[tuple[int, dict[str, object]]] = []
        self.fail_send_message = False
        self._lock = threading.Lock()
        parent = self

        # 处理模拟 Telegram Bot API 的 JSON POST 请求
        class _Handler(BaseHTTPRequestHandler):
            # 静音标准 HTTP 日志输出
            def log_message(self, format: str, *args: object) -> None:
                del format, args

            # 路由 getMe / getUpdates / sendMessage / sendChatAction
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8"))
                proxy_auth = self.headers.get("Proxy-Authorization")
                if proxy_auth:
                    with parent._lock:
                        parent.proxy_auth_headers.append(proxy_auth)
                    self._reply(
                        407,
                        {"ok": False, "description": "Proxy auth failed for p@ssPROXY99 and p%40ssPROXY99"},
                    )
                    return
                if not self.path.startswith("/bot"):
                    self._reply(404, {"ok": False, "description": "Not Found"})
                    return
                rest = self.path[4:]
                token, sep, method = rest.partition("/")
                if not sep:
                    self._reply(404, {"ok": False, "description": "Bad Path"})
                    return
                block_ev: threading.Event | None = None
                block_me_ev: threading.Event | None = None
                hold_sec = 0.0
                username = ""
                with parent._lock:
                    found_username = parent.valid_tokens.get(token)
                    if found_username is None:
                        self._reply(401, {"ok": False, "description": f"Unauthorized token {token}"})
                        return
                    username = found_username
                    if method == "getMe":
                        parent.get_me_calls.append(token)
                        parent.get_me_entered.set()
                        block_me_ev = parent.block_get_me_event
                        if block_me_ev is None and parent.get_me_error_queue:
                            err_code, err_body = parent.get_me_error_queue.pop(0)
                            self._reply(err_code, err_body)
                            return
                        if block_me_ev is None and parent.fail_get_me_token == token:
                            self._reply(500, {"ok": False, "description": f"Server boom for {token}"})
                            return
                    elif method == "sendMessage":
                        if parent.fail_send_message:
                            self._reply(403, {"ok": False, "description": f"Forbidden for {token}"})
                            return
                        parent.sent_messages.append({"token": token, **payload})
                        self._reply(200, {"ok": True, "result": {"message_id": len(parent.sent_messages)}})
                        return
                    elif method == "sendChatAction":
                        self._reply(200, {"ok": True, "result": True})
                        return
                    elif method == "getUpdates":
                        parent.get_updates_calls.append(token)
                        parent.get_updates_payloads.append(dict(payload))
                        parent.updates_entered.set()
                        block_ev = parent.block_updates_event
                        hold_sec = parent.updates_hold_seconds
                        err_status = parent.updates_error_status
                        err_desc = parent.updates_error_description
                        raw_updates = parent.updates_response
                        allowed_types = payload.get("allowed_updates")
                        if isinstance(raw_updates, list):
                            if isinstance(allowed_types, list) and allowed_types:
                                allowed_set = {str(x) for x in allowed_types}
                                updates_snapshot: object = [
                                    item
                                    for item in raw_updates
                                    if (not isinstance(item, dict))
                                    or any(k in item for k in allowed_set)
                                ]
                            else:
                                updates_snapshot = list(raw_updates)
                        else:
                            updates_snapshot = raw_updates
                if method == "getMe":
                    if block_me_ev is not None:
                        block_me_ev.wait(timeout=15.0)
                    if parent.fail_get_me_token == token:
                        self._reply(500, {"ok": False, "description": f"Server boom for {token}"})
                        return
                    self._reply(
                        200,
                        {
                            "ok": True,
                            "result": {"id": 10001, "username": username, "first_name": f"Bot {username}"},
                        },
                    )
                    return
                if method == "getUpdates":
                    if block_ev is not None:
                        block_ev.wait(timeout=15.0)
                    elif hold_sec > 0.0:
                        parent._closing.wait(timeout=hold_sec)
                    if err_status is not None:
                        self._reply(err_status, {"ok": False, "description": err_desc or f"Error {err_status}"})
                        return
                    self._reply(200, {"ok": True, "result": updates_snapshot})
                    return
                self._reply(404, {"ok": False, "description": f"Unknown method {method}"})

            # 输出 JSON 响应，客户端提前断开时静默忽略 BrokenPipe/ConnectionReset
            def _reply(self, code: int, body: dict[str, object]) -> None:
                data = json.dumps(body, ensure_ascii=False).encode("utf-8")
                try:
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except OSError:
                    pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    # 释放阻塞请求并优雅关闭本地回环测试服务
    def close(self) -> None:
        self._closing.set()
        if self.block_updates_event is not None:
            self.block_updates_event.set()
        if self.block_get_me_event is not None:
            self.block_get_me_event.set()
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=3.0)


# 测试 TelegramStoredConfig 复用底座严格校验、脱敏视图与 load/save 权限、fail-loud 及防符号链接
def test_telegram_stored_config_validation_redaction_and_secure_persistence(tmp_path: Path) -> None:
    cfg = TelegramStoredConfig(
        bot_token="123456:SECRET-BOT-TOKEN-XYZ",
        allowed_chat_id="987654321",
        proxy_url="http://alice:superpass@127.0.0.1:7890",
        api_base="https://api.telegram.org/",
        enabled=True,
        poll_timeout=25,
        scheduler_interval=2.5,
        watch_interval=0.0,
        watch_max_wakes=3,
        daily_review_time="9:05",
        enable_watch_probes=False,
    )
    assert cfg.api_base == "https://api.telegram.org"
    assert cfg.daily_review_time == "09:05"

    redacted = cfg.redacted_dict()
    redacted_text = json.dumps(redacted, ensure_ascii=False)
    assert redacted["token_configured"] is True
    assert redacted["proxy_configured"] is True
    assert "123456:SECRET-BOT-TOKEN-XYZ" not in redacted_text
    assert "superpass" not in redacted_text
    assert "alice" not in redacted_text
    assert "http://***@127.0.0.1:7890" == redacted["proxy_url"]

    # 各类非法参数必须直接 fail-loud 抛 ValueError，且 SOCKS 报错脱敏账密
    for bad_kwargs in (
        {"bot_token": "", "allowed_chat_id": "123"},
        {"bot_token": "1:tok", "allowed_chat_id": "not-a-number"},
        {"bot_token": "1:tok", "allowed_chat_id": "123", "api_base": "ftp://bad.host"},
        {"bot_token": "1:tok", "allowed_chat_id": "123", "poll_timeout": -1},
        {"bot_token": "1:tok", "allowed_chat_id": "123", "poll_timeout": True},
        {"bot_token": "1:tok", "allowed_chat_id": "123", "scheduler_interval": 0.0},
        {"bot_token": "1:tok", "allowed_chat_id": "123", "watch_interval": -1.0},
        {"bot_token": "1:tok", "allowed_chat_id": "123", "watch_max_wakes": -1},
        {"bot_token": "1:tok", "allowed_chat_id": "123", "daily_review_time": "25:99"},
        {"bot_token": "1:tok", "allowed_chat_id": "123", "enabled": "yes"},
        {"bot_token": "1:tok", "allowed_chat_id": "123", "enable_watch_probes": 1},
    ):
        with pytest.raises(ValueError):
            TelegramStoredConfig(**bad_kwargs)  # type: ignore[arg-type]

    # 密码包含 @ 符号的代理地址在脱敏快照与 SOCKS 报错中均不得泄漏明文片段
    at_cfg = TelegramStoredConfig(
        bot_token="123456:SECRET-BOT-TOKEN-XYZ",
        allowed_chat_id="987654321",
        proxy_url="http://alice:p@ssSECRET@127.0.0.1:7890",
    )
    at_redacted = at_cfg.redacted_dict()
    assert at_redacted["proxy_url"] == "http://***@127.0.0.1:7890"
    assert "ssSECRET" not in json.dumps(at_redacted, ensure_ascii=False)

    with pytest.raises(ValueError) as socks_err:
        TelegramStoredConfig(
            bot_token="1:tok",
            allowed_chat_id="123",
            proxy_url="socks5://alice:p@ssTOPSECRET@127.0.0.1:1080",
        )
    assert "TOPSECRET" not in str(socks_err.value)
    assert "alice" not in str(socks_err.value)

    # 持久化：缺省返回 None；保存后 0700 目录 + 0600 文件；往返加载一致
    cfg_dir = tmp_path / "data" / "config"
    cfg_path = cfg_dir / "telegram.json"
    assert load_telegram_config(cfg_path) is None
    save_telegram_config(cfg_path, cfg)
    assert stat.S_IMODE(cfg_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(cfg_path.stat().st_mode) == 0o600
    assert load_telegram_config(cfg_path) == cfg

    # 损坏 JSON / 非对象根 / 非法字段类型必须 fail-loud 抛 ValueError
    cfg_path.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(ValueError):
        load_telegram_config(cfg_path)
    cfg_path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError):
        load_telegram_config(cfg_path)
    cfg_path.write_text(json.dumps({"bot_token": "1:tok", "allowed_chat_id": "123", "enabled": "true"}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_telegram_config(cfg_path)
    cfg_path.unlink()

    # 严格拦截符号链接（悬空文件软链与软链目录）
    os.symlink(tmp_path / "missing_target.json", cfg_path)
    with pytest.raises(ValueError, match="符号链接"):
        load_telegram_config(cfg_path)
    with pytest.raises(ValueError, match="符号链接"):
        save_telegram_config(cfg_path, cfg)
    cfg_path.unlink()

    sym_dir = tmp_path / "sym_cfg_dir"
    os.symlink(cfg_dir, sym_dir)
    with pytest.raises(ValueError, match="符号链接"):
        load_telegram_config(sym_dir / "telegram.json")
    with pytest.raises(ValueError, match="符号链接"):
        save_telegram_config(sym_dir / "telegram.json", cfg)


# 测试 ProactiveRuntime 零配置启动、禁用配置、环境变量回退、损坏文件 fail-loud 与 test_connection 连通校验
def test_proactive_runtime_startup_modes_and_test_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = _LoopbackTelegramServer({"100:TOK-ONE": "helper_one_bot"})
    data_dir = tmp_path / "data"
    user_cfg_dir = data_dir / "config"
    app = AssistantApp(
        data_root=data_dir,
        user_config_dir=user_cfg_dir,
        auto_consolidate=False,
        auto_compact=False,
    )
    runtime = ProactiveRuntime(app)
    try:
        # 1) 零配置启动：保持 not_configured，绝不崩溃
        st0 = runtime.start_from_saved_or_env()
        assert st0["state"] == "not_configured"
        assert st0["bot_username"] == ""
        assert st0["config_redacted"] is None

        # 2) test_connection：有效令牌 + 可选测试消息推送 + 无效令牌脱敏报错
        ok_res = runtime.test_connection(
            bot_token="100:TOK-ONE",
            allowed_chat_id="777",
            api_base=server.base_url,
            send_test_message=True,
        )
        assert ok_res["ok"] is True
        assert ok_res["bot_username"] == "helper_one_bot"
        assert ok_res["test_message_sent"] is True
        assert len(server.sent_messages) == 1
        assert server.sent_messages[0]["chat_id"] == "777"

        bad_res = runtime.test_connection(
            bot_token="999:BAD-SECRET-TOKEN",
            api_base=server.base_url,
        )
        assert bad_res["ok"] is False
        assert "999:BAD-SECRET-TOKEN" not in str(bad_res["error"])

        # 3) 环境变量回退启动（不落盘 telegram.json）
        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "100:TOK-ONE")
        monkeypatch.setenv("TELEGRAM_ALLOWED_CHAT_ID", "777")
        monkeypatch.setenv("TELEGRAM_API_BASE", server.base_url)
        st_env = runtime.start_from_saved_or_env()
        assert st_env["state"] == "running"
        assert st_env["bot_username"] == "helper_one_bot"
        assert st_env["allowed_chat_id"] == "777"
        assert not (user_cfg_dir / "telegram.json").exists()
        runtime.stop()
        assert runtime.status()["state"] == "disabled"

        # 4) 保存 enabled=False 优先于环境变量，停留 disabled 不启动守护
        disabled_cfg = TelegramStoredConfig(
            bot_token="100:TOK-ONE",
            allowed_chat_id="777",
            api_base=server.base_url,
            enabled=False,
        )
        st_dis = runtime.configure_and_apply(disabled_cfg)
        assert st_dis["state"] == "disabled"
        assert (user_cfg_dir / "telegram.json").is_file()
        assert runtime.start_from_saved_or_env()["state"] == "disabled"

        # 5) 损坏 telegram.json（及误把 bot_token 填入 allowed_chat_id）时 fail-loud 且 status()["last_error"] 彻底脱敏
        (user_cfg_dir / "telegram.json").write_text("{broken json", encoding="utf-8")
        with pytest.raises(ValueError):
            runtime.start_from_saved_or_env()
        assert runtime.status()["state"] == "error"
        assert runtime.status()["last_error"]

        swapped_secret = "123456789:AAH_SWAPPED_REAL_BOT_SECRET_999"
        (user_cfg_dir / "telegram.json").write_text(
            json.dumps({"bot_token": "12345", "allowed_chat_id": swapped_secret}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError):
            runtime.start_from_saved_or_env()
        swapped_st = runtime.status()
        assert swapped_st["state"] == "error"
        assert swapped_secret not in json.dumps(swapped_st, ensure_ascii=False)
        assert "AAH_SWAPPED_REAL_BOT_SECRET_999" not in str(swapped_st["last_error"])
    finally:
        runtime.close()
        app.close()
        server.close()

    # close 后拒绝再次启停，防止关闭后泄漏僵尸线程
    with pytest.raises(RuntimeError):
        runtime.start_from_saved_or_env()


# 测试回环热启停全链路：零配置启动 -> 连通校验 -> 热启三守护 -> 热切换令牌/关闭值班 -> 禁用停机 -> 阻塞长轮询/启动期毫秒级并发停机
def test_proactive_runtime_loopback_hot_start_reload_disable_and_fast_stop(tmp_path: Path) -> None:
    tok_a = "101:ALPHA-SECRET-999"
    tok_b = "202:BETA-SECRET-888"
    server = _LoopbackTelegramServer(
        {tok_a: "alpha_bot", tok_b: "beta_bot"},
        updates_hold_seconds=0.05,
    )
    log_buf = io.StringIO()
    data_dir = tmp_path / "data"
    app = AssistantApp(
        data_root=data_dir,
        user_config_dir=data_dir / "config",
        auto_consolidate=False,
        auto_compact=False,
    )
    runtime = ProactiveRuntime(app, log_stream=log_buf)
    try:
        # 1) 零配置空闲启动：Telegram 保持 not_configured，但本地定时提醒守护必须就绪
        assert runtime.start_from_saved_or_env()["state"] == "not_configured"
        assert sorted(t.name for t in _live_proactive_threads()) == ["my-helper-scheduler-daemon"]

        server.fail_send_message = True
        send_fail = runtime.test_connection(
            bot_token=tok_a,
            allowed_chat_id="1001",
            api_base=server.base_url,
            send_test_message=True,
        )
        assert send_fail["ok"] is False
        assert send_fail["bot_username"] == "alpha_bot"
        assert send_fail["test_message_sent"] is False
        assert tok_a not in str(send_fail["error"])
        server.fail_send_message = False

        # 2) configure_and_apply 热启动：同时拉起 poll + scheduler + watch 三守护线程并确认落盘 0600
        cfg_a = TelegramStoredConfig(
            bot_token=tok_a,
            allowed_chat_id="1001",
            api_base=server.base_url,
            enabled=True,
            poll_timeout=10,
            scheduler_interval=0.2,
            watch_interval=0.2,
            daily_review_time="",
        )
        st_a = runtime.configure_and_apply(cfg_a)
        assert st_a["state"] == "running"
        assert st_a["bot_username"] == "alpha_bot"
        assert st_a["allowed_chat_id"] == "1001"
        assert tok_a not in json.dumps(st_a, ensure_ascii=False)
        assert _wait_until(lambda: tok_a in server.get_updates_calls)
        live_names = sorted(t.name for t in _live_proactive_threads())
        assert live_names == [
            "my-helper-scheduler-daemon",
            "my-helper-telegram-poll",
            "my-helper-watch-daemon",
        ]

        # 3) 热切换新令牌与新 chat_id（且关闭 watch_interval=0）：旧守护全回收、新令牌立即接管且零值班线程
        cfg_b = TelegramStoredConfig(
            bot_token=tok_b,
            allowed_chat_id="2002",
            api_base=server.base_url,
            enabled=True,
            poll_timeout=10,
            scheduler_interval=0.2,
            watch_interval=0.0,
            daily_review_time="",
        )
        st_b = runtime.configure_and_apply(cfg_b)
        assert st_b["state"] == "running"
        assert st_b["bot_username"] == "beta_bot"
        assert st_b["allowed_chat_id"] == "2002"
        assert tok_b not in json.dumps(st_b, ensure_ascii=False)
        assert _wait_until(lambda: tok_b in server.get_updates_calls)
        live_names_b = sorted(t.name for t in _live_proactive_threads())
        assert live_names_b == [
            "my-helper-scheduler-daemon",
            "my-helper-telegram-poll",
        ]

        # 4) enabled=False 热停机：Telegram 轮询/值班守护退出，持久化保留 enabled=False，本地定时守护仍保持在线
        cfg_disabled = TelegramStoredConfig(
            bot_token=tok_b,
            allowed_chat_id="2002",
            api_base=server.base_url,
            enabled=False,
            daily_review_time="",
        )
        st_off = runtime.configure_and_apply(cfg_disabled)
        assert st_off["state"] == "disabled"
        assert sorted(t.name for t in _live_proactive_threads()) == ["my-helper-scheduler-daemon"]
        saved_off = load_telegram_config(runtime.config_path)
        assert saved_off is not None and saved_off.enabled is False

        # 5) 阻塞在 getUpdates 长轮询期间并发调用 stop()，必须在 < 2s 内毫秒级打断并零线程残留
        block_ev = threading.Event()
        server.block_updates_event = block_ev
        server.updates_entered.clear()
        st_block = runtime.configure_and_apply(cfg_a)
        assert st_block["state"] == "running"
        assert server.updates_entered.wait(timeout=3.0)

        t0 = time.monotonic()
        stop_thread = threading.Thread(target=runtime.stop, kwargs={"timeout": 3.0}, daemon=True)
        stop_thread.start()
        stop_thread.join(timeout=2.5)
        elapsed = time.monotonic() - t0
        assert not stop_thread.is_alive()
        assert elapsed < 2.0, f"阻塞长轮询期间 stop() 耗时过长：{elapsed:.2f}s"
        assert runtime.status()["state"] == "disabled"
        assert _live_proactive_threads() == []
        block_ev.set()
        server.block_updates_event = None

        # 6) 阻塞在启动期 getMe 时并发调用 stop()，也必须在 < 2s 内立即打断且绝不启动守护线程
        block_me = threading.Event()
        server.block_get_me_event = block_me
        server.get_me_entered.clear()
        apply_result: list[dict[str, object]] = []
        apply_thread = threading.Thread(
            target=lambda: apply_result.append(runtime.configure_and_apply(cfg_a)),
            daemon=True,
        )
        apply_thread.start()
        assert server.get_me_entered.wait(timeout=3.0)
        t1 = time.monotonic()
        runtime.stop(timeout=3.0)
        apply_thread.join(timeout=2.5)
        elapsed_me = time.monotonic() - t1
        assert not apply_thread.is_alive()
        assert elapsed_me < 2.0, f"阻塞 getMe 期间 stop() 耗时过长：{elapsed_me:.2f}s"
        assert runtime.status()["state"] == "disabled"
        assert _live_proactive_threads() == []
        block_me.set()
        server.block_get_me_event = None
    finally:
        runtime.close()
        app.close()
        server.close()

    assert _live_proactive_threads() == []
    assert tok_a not in log_buf.getvalue()
    assert tok_b not in log_buf.getvalue()


# 100 步确定性种子状态机与影子参考模型差分测试 + 并发读/写压力测试：零线程泄漏、零凭据泄漏、损坏文件 fail-loud
def test_proactive_runtime_100_step_seeded_state_machine_and_concurrency_stress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tok_1 = "301:SEED-SECRET-ALPHA"
    tok_2 = "302:SEED-SECRET-BETA"
    bad_tok = "399:SEED-SECRET-INVALID"
    all_secrets = (tok_1, tok_2, bad_tok, "proxypass123")

    server = _LoopbackTelegramServer(
        {tok_1: "seed_alpha_bot", tok_2: "seed_beta_bot"},
        updates_hold_seconds=0.05,
    )
    log_buf = io.StringIO()
    data_dir = tmp_path / "data"
    app = AssistantApp(
        data_root=data_dir,
        user_config_dir=data_dir / "config",
        auto_consolidate=False,
        auto_compact=False,
    )
    runtime = ProactiveRuntime(app, log_stream=log_buf)
    rng = random.Random(20261205)

    # 影子参考模型（Oracle）状态
    oracle_state = "not_configured"
    oracle_bot_username = ""
    oracle_file_kind = "absent"  # absent | valid | corrupt
    oracle_saved_cfg: TelegramStoredConfig | None = None

    try:
        # 边界补测：部分环境变量缺失合法 chat_id 时返回 error 且脱敏 token，绝不崩溃
        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", bad_tok)
        st_partial = runtime.start_from_saved_or_env()
        assert st_partial["state"] == "error"
        assert bad_tok not in json.dumps(st_partial, ensure_ascii=False)
        monkeypatch.delenv("TELEGRAM_BOT_TOKEN")
        assert runtime.start_from_saved_or_env()["state"] == "not_configured"

        # 100 步确定性随机状态机差分校验
        for step in range(100):
            op = rng.choice(
                (
                    "configure_tok1_watch",
                    "configure_tok2_nowatch",
                    "configure_bad_tok",
                    "disable",
                    "stop",
                    "restart",
                    "corrupt_and_restart",
                    "delete_and_restart",
                )
            )
            if op == "configure_tok1_watch":
                cfg = TelegramStoredConfig(
                    bot_token=tok_1,
                    allowed_chat_id="5001",
                    api_base=server.base_url,
                    enabled=True,
                    poll_timeout=5,
                    scheduler_interval=0.2,
                    watch_interval=0.2,
                    daily_review_time="",
                )
                st = runtime.configure_and_apply(cfg)
                oracle_state = "running"
                oracle_bot_username = "seed_alpha_bot"
                oracle_file_kind = "valid"
                oracle_saved_cfg = cfg
            elif op == "configure_tok2_nowatch":
                cfg = TelegramStoredConfig(
                    bot_token=tok_2,
                    allowed_chat_id="5002",
                    api_base=server.base_url,
                    enabled=True,
                    poll_timeout=5,
                    scheduler_interval=0.2,
                    watch_interval=0.0,
                    daily_review_time="",
                )
                st = runtime.configure_and_apply(cfg)
                oracle_state = "running"
                oracle_bot_username = "seed_beta_bot"
                oracle_file_kind = "valid"
                oracle_saved_cfg = cfg
            elif op == "configure_bad_tok":
                cfg = TelegramStoredConfig(
                    bot_token=bad_tok,
                    allowed_chat_id="5003",
                    api_base=server.base_url,
                    enabled=True,
                    poll_timeout=5,
                    scheduler_interval=0.2,
                    watch_interval=0.0,
                    daily_review_time="",
                )
                st = runtime.configure_and_apply(cfg)
                oracle_state = "error"
                oracle_bot_username = ""
                oracle_file_kind = "valid"
                oracle_saved_cfg = cfg
            elif op == "disable":
                cfg = TelegramStoredConfig(
                    bot_token=tok_1,
                    allowed_chat_id="5001",
                    api_base=server.base_url,
                    enabled=False,
                    daily_review_time="",
                )
                st = runtime.configure_and_apply(cfg)
                oracle_state = "disabled"
                oracle_bot_username = ""
                oracle_file_kind = "valid"
                oracle_saved_cfg = cfg
            elif op == "stop":
                runtime.stop(timeout=3.0)
                st = runtime.status()
                if oracle_state == "running":
                    oracle_state = "disabled"
                oracle_bot_username = ""
            elif op == "restart":
                if oracle_file_kind == "corrupt":
                    with pytest.raises(ValueError):
                        runtime.start_from_saved_or_env()
                    oracle_state = "error"
                    oracle_bot_username = ""
                else:
                    st = runtime.start_from_saved_or_env()
                    if oracle_file_kind == "absent" or oracle_saved_cfg is None:
                        oracle_state = "not_configured"
                        oracle_bot_username = ""
                    elif not oracle_saved_cfg.enabled:
                        oracle_state = "disabled"
                        oracle_bot_username = ""
                    elif oracle_saved_cfg.bot_token == bad_tok:
                        oracle_state = "error"
                        oracle_bot_username = ""
                    else:
                        oracle_state = "running"
                        oracle_bot_username = (
                            "seed_alpha_bot" if oracle_saved_cfg.bot_token == tok_1 else "seed_beta_bot"
                        )
                st = runtime.status()
            elif op == "corrupt_and_restart":
                runtime.config_path.parent.mkdir(parents=True, exist_ok=True)
                runtime.config_path.write_text("{corrupt-step-" + str(step), encoding="utf-8")
                oracle_file_kind = "corrupt"
                oracle_saved_cfg = None
                with pytest.raises(ValueError):
                    runtime.start_from_saved_or_env()
                oracle_state = "error"
                oracle_bot_username = ""
                st = runtime.status()
            else:  # delete_and_restart
                runtime.config_path.unlink(missing_ok=True)
                oracle_file_kind = "absent"
                oracle_saved_cfg = None
                st = runtime.start_from_saved_or_env()
                oracle_state = "not_configured"
                oracle_bot_username = ""

            assert st["state"] == oracle_state, f"step={step} op={op}: {st!r} != {oracle_state}"
            assert st["bot_username"] == oracle_bot_username, f"step={step} op={op}: {st!r}"
            snapshot_json = json.dumps(st, ensure_ascii=False)
            for secret in all_secrets:
                assert secret not in snapshot_json, f"step={step} 状态快照泄漏凭据 {secret!r}"

            live = sorted(t.name for t in _live_proactive_threads())
            if op == "stop":
                assert live == [], f"step={step} op={op} stop() 后不应残留线程：{live}"
            elif oracle_state == "running":
                expected_threads = ["my-helper-scheduler-daemon", "my-helper-telegram-poll"]
                if oracle_saved_cfg is not None and oracle_saved_cfg.watch_interval > 0.0:
                    expected_threads.append("my-helper-watch-daemon")
                assert live == sorted(expected_threads), f"step={step} op={op} 线程集合异常：{live}"
            else:
                assert live == ["my-helper-scheduler-daemon"], (
                    f"step={step} op={op} Telegram 离线态应仅保活本地定时守护：{live}"
                )

        # 并发压力测试：多线程同时触发 configure_and_apply / stop / test_connection / status，无死锁、无异常、零泄漏
        stress_done = threading.Event()
        errors: list[BaseException] = []
        cfg_ok_1 = TelegramStoredConfig(
            bot_token=tok_1,
            allowed_chat_id="5001",
            api_base=server.base_url,
            enabled=True,
            poll_timeout=5,
            scheduler_interval=0.2,
            watch_interval=0.2,
            daily_review_time="",
        )
        cfg_ok_2 = TelegramStoredConfig(
            bot_token=tok_2,
            allowed_chat_id="5002",
            api_base=server.base_url,
            enabled=False,
            daily_review_time="",
        )

        # 持续无阻塞轮询 status() 并校验每个快照绝不泄漏任何凭据
        def _status_reader() -> None:
            try:
                while not stress_done.is_set():
                    snap = json.dumps(runtime.status(), ensure_ascii=False)
                    for secret in all_secrets:
                        assert secret not in snap
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        # 并发切换启用/禁用/停机/连通性测试
        def _mutator(worker_id: int) -> None:
            try:
                for i in range(6):
                    if (worker_id + i) % 3 == 0:
                        runtime.configure_and_apply(cfg_ok_1)
                    elif (worker_id + i) % 3 == 1:
                        runtime.configure_and_apply(cfg_ok_2)
                    else:
                        runtime.stop(timeout=3.0)
                    res = runtime.test_connection(
                        bot_token=bad_tok,
                        proxy_url="socks5://u:proxypass123@127.0.0.1:1080",
                        api_base=server.base_url,
                    )
                    assert res["ok"] is False
                    for secret in all_secrets:
                        assert secret not in str(res["error"])
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        reader = threading.Thread(target=_status_reader, daemon=True)
        workers = [threading.Thread(target=_mutator, args=(wid,), daemon=True) for wid in range(3)]
        reader.start()
        for w in workers:
            w.start()
        for w in workers:
            w.join(timeout=15.0)
            assert not w.is_alive(), "并发压力测试工作线程疑似死锁"
        stress_done.set()
        reader.join(timeout=3.0)
        assert not errors, f"并发压力测试出现异常：{errors!r}"
    finally:
        runtime.close()
        app.close()
        server.close()

    assert _live_proactive_threads() == []
    logs = log_buf.getvalue()
    for secret in all_secrets:
        assert secret not in logs


# 故障注入回归测试：保存失败保活旧守护、慢重载不虚报 running、局部初始化/启动失败零泄漏、轮询崩溃级联回收与停机纪元竞态
def test_proactive_runtime_fault_injection_save_failure_partial_start_poll_crash_and_stop_epoch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import personal_assistant.assistant.proactive_runtime as pr_mod
    from personal_assistant.assistant.telegram_bot import TelegramBotRunner
    from personal_assistant.assistant.watchman import WatchDaemon

    tok_a = "401:FAULT-SECRET-ALPHA"
    tok_b = "402:FAULT-SECRET-BETA"
    server = _LoopbackTelegramServer(
        {tok_a: "fault_alpha_bot", tok_b: "fault_beta_bot"},
        updates_hold_seconds=0.05,
    )
    data_dir = tmp_path / "data"
    app = AssistantApp(
        data_root=data_dir,
        user_config_dir=data_dir / "config",
        auto_consolidate=False,
        auto_compact=False,
    )
    runtime = ProactiveRuntime(app)
    cfg_a = TelegramStoredConfig(
        bot_token=tok_a,
        allowed_chat_id="6001",
        api_base=server.base_url,
        enabled=True,
        poll_timeout=5,
        scheduler_interval=0.2,
        watch_interval=0.2,
        daily_review_time="",
    )
    cfg_b = TelegramStoredConfig(
        bot_token=tok_b,
        allowed_chat_id="6002",
        api_base=server.base_url,
        enabled=True,
        poll_timeout=5,
        scheduler_interval=0.2,
        watch_interval=0.2,
        daily_review_time="",
    )
    try:
        # 1) 运行态下若 save_telegram_config 失败（如磁盘异常/软链拦截），旧守护与 running 状态必须原样保留
        assert runtime.configure_and_apply(cfg_a)["state"] == "running"
        assert len(_live_proactive_threads()) == 3
        with monkeypatch.context() as mp:
            # 模拟保存配置阶段失败
            def _boom_save(_path: Path, _cfg: TelegramStoredConfig) -> None:
                raise OSError("simulated disk full")

            mp.setattr(pr_mod, "save_telegram_config", _boom_save)
            with pytest.raises(OSError, match="simulated disk full"):
                runtime.configure_and_apply(cfg_b)
        st_kept = runtime.status()
        assert st_kept["state"] == "running"
        assert st_kept["bot_username"] == "fault_alpha_bot"
        assert len(_live_proactive_threads()) == 3

        # 2) 重载进入慢 getMe 期间，旧守护已停，status() 绝不能继续虚报 running 或旧 bot_username
        block_me = threading.Event()
        server.block_get_me_event = block_me
        server.get_me_entered.clear()
        reload_t = threading.Thread(target=runtime.configure_and_apply, args=(cfg_b,), daemon=True)
        reload_t.start()
        assert server.get_me_entered.wait(timeout=3.0)
        mid_st = runtime.status()
        assert mid_st["state"] != "running"
        assert mid_st["bot_username"] == ""
        block_me.set()
        server.block_get_me_event = None
        reload_t.join(timeout=3.0)
        assert runtime.status()["state"] == "running"
        assert runtime.status()["bot_username"] == "fault_beta_bot"

        # 3) 局部初始化失败（create_scheduler_engine 抛错）必须回落为 error + 清空 bot_username + 零残留线程
        with monkeypatch.context() as mp:
            # 模拟定时调度引擎构造失败
            def _boom_sched(**_kwargs: object) -> object:
                raise RuntimeError(f"scheduler init boom with {tok_a}")

            mp.setattr(app, "create_scheduler_engine", _boom_sched)
            with pytest.raises(RuntimeError, match="scheduler init boom"):
                runtime.configure_and_apply(cfg_a)
        st_sched_err = runtime.status()
        assert st_sched_err["state"] == "error"
        assert st_sched_err["bot_username"] == ""
        assert tok_a not in str(st_sched_err["last_error"])
        assert _live_proactive_threads() == []

        # 4) 局部启动失败（scheduler_daemon.start 成功后 watch_daemon.start 抛错）必须立即回收已启动的 scheduler_daemon
        with monkeypatch.context() as mp:
            # 模拟值班守护启动失败
            def _boom_watch_start(self: WatchDaemon) -> None:
                del self
                raise RuntimeError(f"watch start boom with {tok_b}")

            mp.setattr(WatchDaemon, "start", _boom_watch_start)
            with pytest.raises(RuntimeError, match="watch start boom"):
                runtime.configure_and_apply(cfg_b)
        st_watch_err = runtime.status()
        assert st_watch_err["state"] == "error"
        assert st_watch_err["bot_username"] == ""
        assert tok_b not in str(st_watch_err["last_error"])
        assert _live_proactive_threads() == []

        # 5) 轮询线程意外崩溃：自动清空 bot_username、置 state=error、脱敏日志并回收 Telegram/值班守护，本地定时守护保持存活
        with monkeypatch.context() as mp:
            # 模拟 serve_forever 意外抛出未捕获异常
            def _boom_poll(self: TelegramBotRunner) -> None:
                del self
                raise RuntimeError(f"fatal poll crash {tok_a}")

            mp.setattr(TelegramBotRunner, "serve_forever", _boom_poll)
            runtime.configure_and_apply(cfg_a)
            assert _wait_until(
                lambda: runtime.status()["state"] == "error"
                and sorted(t.name for t in _live_proactive_threads()) == ["my-helper-scheduler-daemon"],
                timeout=3.0,
            )
        st_crash = runtime.status()
        assert st_crash["state"] == "error"
        assert st_crash["bot_username"] == ""
        assert tok_a not in str(st_crash["last_error"])
        assert sorted(t.name for t in _live_proactive_threads()) == ["my-helper-scheduler-daemon"]

        # 6) stop() 在 configure_and_apply 刚持有 _op_lock、尚未进入 getMe 前触发：停机纪元必须立即拦截 getMe 且零线程启动
        save_entered = threading.Event()
        save_release = threading.Event()
        real_save = pr_mod.save_telegram_config
        calls_before = len(server.get_me_calls)

        # 在 save_telegram_config 处设置同步屏障，精确复现 stop() 抢在 _startup_abort 创建前抵达的窗口
        def _gated_save(path: Path, cfg: TelegramStoredConfig) -> None:
            real_save(path, cfg)
            save_entered.set()
            save_release.wait(timeout=5.0)

        with monkeypatch.context() as mp:
            mp.setattr(pr_mod, "save_telegram_config", _gated_save)
            apply_t = threading.Thread(target=runtime.configure_and_apply, args=(cfg_a,), daemon=True)
            apply_t.start()
            assert save_entered.wait(timeout=3.0)

            stop_t = threading.Thread(target=runtime.stop, kwargs={"timeout": 3.0}, daemon=True)
            stop_t.start()
            # 等待 stop() 递增 _stop_epoch 后放行保存阶段
            assert _wait_until(lambda: runtime._stop_epoch > 0, timeout=2.0)
            save_release.set()

            apply_t.join(timeout=3.0)
            stop_t.join(timeout=3.0)
            assert not apply_t.is_alive() and not stop_t.is_alive()

        assert len(server.get_me_calls) == calls_before, "停机纪元递增后不应再发起 getMe"
        assert runtime.status()["state"] == "disabled"
        assert runtime.status()["bot_username"] == ""
        assert _live_proactive_threads() == []
    finally:
        runtime.close()
        app.close()
        server.close()
    assert _live_proactive_threads() == []


# 测试 ProactiveRuntime 后台命令完成推送：活跃期脱敏送达、停机后守卫拦截陈旧回调与 close() 解绑状态提供器
def test_proactive_runtime_bg_task_push_guard_and_close_unbind(tmp_path: Path) -> None:
    tok = "123456789:AAHbgPushGuardToken0123456789"
    server = _LoopbackTelegramServer({tok: "bg_guard_bot"})
    cfg_dir = tmp_path / "user_cfg"
    app = AssistantApp(
        data_root=tmp_path / "data",
        config_path=Path(__file__).resolve().parent.parent / "config" / "tools.json",
        user_config_dir=cfg_dir,
        auto_consolidate=False,
        auto_compact=False,
    )
    log_buf = io.StringIO()
    runtime = ProactiveRuntime(app, log_stream=log_buf)
    try:
        cfg = TelegramStoredConfig(
            enabled=True,
            bot_token=tok,
            allowed_chat_id="10001",
            api_base=server.base_url,
            watch_interval=0,
        )
        runtime.configure_and_apply(cfg)
        assert runtime.status()["state"] == "running"
        notifier = app._bg_task_notifier
        assert callable(notifier)

        # 1. 运行期送达脱敏简报
        notifier(
            {
                "execution_id": 7,
                "status": "completed",
                "exit_code": 0,
                "duration_ms": 200.0,
                "command": f"echo {tok}",
                "output_tail": "done",
            }
        )
        assert len(server.sent_messages) == 1
        sent_text = str(server.sent_messages[0].get("text", ""))
        assert "[后台命令完成] #7" in sent_text
        assert tok not in sent_text

        # 2. 发送失败时仅记录脱敏日志不抛出
        server.fail_send_message = True
        notifier({"execution_id": 8, "status": "failed", "exit_code": 1, "duration_ms": 50.0, "command": "false", "output_tail": ""})
        assert tok not in log_buf.getvalue()
        server.fail_send_message = False

        # 3. stop() 后旧回调必须被 _state_lock 守卫静默拦截（零二次送达），close() 必须解绑 proactive 状态提供器
        runtime.stop(timeout=3.0)
        notifier({"execution_id": 9, "status": "completed", "exit_code": 0, "duration_ms": 10.0, "command": "echo late", "output_tail": ""})
        assert len(server.sent_messages) == 1
        runtime.close(timeout=3.0)
        assert app.runtime_status_snapshot()["proactive"] == {"wired": False, "state": "not_wired"}
    finally:
        runtime.close(timeout=3.0)
        app.close()
        server.close()
    assert _live_proactive_threads() == []


# 测试官方 getUpdates 一键识别 Chat ID（私聊优先/最新消息/群聊回退/空列表引导/409 冲突/运行中提示/保存复用/双形态脱敏）
def test_detect_telegram_chat_id_and_proactive_runtime_reuse(tmp_path: Path) -> None:
    from personal_assistant.assistant.proactive_runtime import detect_telegram_chat_id

    tok = "123456789:AAHdetectChatIdSecretToken0001"
    tok_other = "223456789:AAHdetectChatIdSecretToken0002"
    server = _LoopbackTelegramServer({tok: "detect_bot", tok_other: "other_bot"})
    cfg_dir = tmp_path / "user_cfg"
    app = AssistantApp(
        data_root=tmp_path / "data",
        user_config_dir=cfg_dir,
        auto_consolidate=False,
        auto_compact=False,
    )
    runtime = ProactiveRuntime(app)
    try:
        # 1) 空更新列表返回清晰中文引导，且 getUpdates 纯只读（无 offset、timeout=0、limit=20）
        empty_res = detect_telegram_chat_id(tok, api_base=server.base_url)
        assert empty_res["ok"] is False
        assert "Start" in str(empty_res["error"]) and "hi" in str(empty_res["error"])
        last_payload = server.get_updates_payloads[-1]
        assert "offset" not in last_payload
        assert last_payload["timeout"] == 0 and last_payload["limit"] == 20

        # 2) 私聊优先于更新更晚的群聊，且选最新私聊（含 edited_message）
        server.updates_response = [
            {"update_id": 1, "message": {"chat": {"id": 11111, "type": "private", "first_name": "Old", "username": "old_u"}}},
            {"update_id": 2, "edited_message": {"chat": {"id": 22222, "type": "private", "first_name": "Alice", "last_name": "Lin", "username": "alice_tg"}}},
            {"update_id": 3, "message": {"chat": {"id": -100999, "type": "supergroup", "title": "Team Group"}}},
        ]
        priv_res = detect_telegram_chat_id(tok, api_base=server.base_url)
        assert priv_res == {
            "ok": True,
            "chat_id": "22222",
            "chat_name": "Alice Lin",
            "username": "alice_tg",
            "error": "",
        }

        # 3) 无私聊时回退到最新含整数 chat.id 的群聊会话（遵循 allowed_updates 过滤，拒绝布尔/字符串 id 与畸形结构）
        server.updates_response = [
            {"update_id": 4, "message": {"chat": {"id": -100111, "type": "group", "title": "Older Group"}}},
            {"update_id": 5, "edited_message": {"chat": {"id": -100222, "type": "supergroup", "title": "Team Room"}}},
            {"update_id": 6, "message": {"chat": {"id": True, "type": "private"}}},
            {"update_id": 7, "message": {"chat": {"id": "99999", "type": "private"}}},
            {"update_id": 8, "message": "not-a-dict"},
            "non-dict-update",
        ]
        fallback_res = detect_telegram_chat_id(tok, api_base=server.base_url)
        assert fallback_res["ok"] is True
        assert fallback_res["chat_id"] == "-100222"
        assert fallback_res["chat_name"] == "Team Room"

        # 畸形非列表 result 与全畸形条目均安全收敛为 ok=False（绝不崩溃）
        server.updates_response = {"not": "a-list"}
        malformed_res = detect_telegram_chat_id(tok, api_base=server.base_url)
        assert malformed_res["ok"] is False and tok not in json.dumps(malformed_res, ensure_ascii=False)
        server.updates_response = [
            {"update_id": 9, "message": {"chat": "not-a-dict"}},
            {"update_id": 10, "message": {"chat": {"id": "string-id", "type": "private"}}},
        ]
        malformed_items = detect_telegram_chat_id(tok, api_base=server.base_url)
        assert malformed_items["ok"] is False and "Start" in str(malformed_items["error"])
        assert detect_telegram_chat_id("")["ok"] is False

        # 4) HTTP 409 冲突给出友好中文提示，且绝不泄漏 bot_token 或 proxy 密码（含原始与解码形态）
        server.updates_error_status = 409
        server.updates_error_description = f"Conflict for {tok} proxy p@ssTOPSECRET"
        conflict_res = detect_telegram_chat_id(tok, api_base=server.base_url)
        assert conflict_res["ok"] is False
        assert "409" in str(conflict_res["error"])
        assert tok not in json.dumps(conflict_res, ensure_ascii=False)

        # SOCKS 代理错误必须严格脱敏 bot_token 及编码/解码双形态代理密码
        socks_res = detect_telegram_chat_id(
            tok,
            proxy_url="socks5://alice:p%40ssTOPSECRET@127.0.0.1:1080",
            api_base=server.base_url,
        )
        assert socks_res["ok"] is False
        socks_dump = json.dumps(socks_res, ensure_ascii=False)
        assert tok not in socks_dump and "p@ssTOPSECRET" not in socks_dump and "p%40ssTOPSECRET" not in socks_dump

        # 5) ProactiveRuntime：运行中同令牌提示已绑定 chat_id 且不触发冲突；停用后留空参数复用已存令牌
        server.updates_error_status = None
        server.updates_response = [
            {"update_id": 7, "message": {"chat": {"id": 555666, "type": "private", "first_name": "Alice", "username": "alice"}}},
        ]
        runtime.configure_and_apply(
            TelegramStoredConfig(
                bot_token=tok,
                allowed_chat_id="555666",
                api_base=server.base_url,
                enabled=True,
                poll_timeout=1,
                watch_interval=0,
            )
        )
        running_res = runtime.detect_chat_id()
        assert running_res["ok"] is False
        assert running_res["chat_id"] == "555666"
        assert "轮询中" in str(running_res["error"])
        assert tok not in json.dumps(running_res, ensure_ascii=False)

        # 停用后省略 bot_token 与 proxy_url 可直接复用已存配置并成功识别
        runtime.configure_and_apply(
            TelegramStoredConfig(
                bot_token=tok,
                allowed_chat_id="555666",
                api_base=server.base_url,
                enabled=False,
                watch_interval=0,
            )
        )
        reused_res = runtime.detect_chat_id()
        assert reused_res["ok"] is True and reused_res["chat_id"] == "555666"
        assert reused_res["username"] == "alice"
        assert tok not in json.dumps(reused_res, ensure_ascii=False)

        # 保存含账密代理后：留空全部参数复用已存代理并脱敏原始/解码双形态密码；留空 bot_token 改 api_base/proxy_url 严格拒绝；显式传 bot_token 才可直连覆盖
        proxy_port = server._server.server_address[1]
        runtime.configure_and_apply(
            TelegramStoredConfig(
                bot_token=tok,
                allowed_chat_id="555666",
                proxy_url=f"http://alice:p%40ssPROXY99@127.0.0.1:{proxy_port}",
                api_base="http://telegram.invalid",
                enabled=False,
                watch_interval=0,
            )
        )
        proxied_err = runtime.detect_chat_id()
        assert proxied_err["ok"] is False
        assert len(server.proxy_auth_headers) == 1
        proxied_dump = json.dumps(proxied_err, ensure_ascii=False)
        assert "p@ssPROXY99" not in proxied_dump and "p%40ssPROXY99" not in proxied_dump and tok not in proxied_dump
        with pytest.raises(ValueError, match="api_base"):
            runtime.detect_chat_id(api_base=server.base_url)
        with pytest.raises(ValueError, match="proxy_url"):
            runtime.detect_chat_id(proxy_url="")
        direct_override = runtime.detect_chat_id(bot_token=tok, proxy_url="", api_base=server.base_url)
        assert direct_override["ok"] is True and direct_override["chat_id"] == "555666"
    finally:
        runtime.close(timeout=3.0)
        app.close()
        server.close()
    assert _live_proactive_threads() == []


# 测试启动瞬断自动重连：瞬态/永久错误分类、429 retry_after 与指数退避自愈、遇 401 停试、stop/configure 即时取消零泄漏
def test_proactive_runtime_boot_transient_reconnect_and_permanent_stop(tmp_path: Path) -> None:
    from personal_assistant.assistant.telegram_client import TelegramAPIError, is_transient_telegram_error

    # 1) 瞬态 vs 永久错误单源分类校验
    assert is_transient_telegram_error(TelegramAPIError("net", status_code=None)) is True
    assert is_transient_telegram_error(TelegramAPIError("timeout", status_code=408)) is True
    assert is_transient_telegram_error(TelegramAPIError("rate", status_code=429, retry_after=1.0)) is True
    assert is_transient_telegram_error(TelegramAPIError("srv", status_code=500)) is True
    assert is_transient_telegram_error(TelegramAPIError("gw", status_code=502)) is True
    assert is_transient_telegram_error(TelegramAPIError("unavail", status_code=503)) is True
    assert is_transient_telegram_error(TelegramAPIError("unauth", status_code=401)) is False
    assert is_transient_telegram_error(TelegramAPIError("forbid", status_code=403)) is False
    assert is_transient_telegram_error(TelegramAPIError("notfound", status_code=404)) is False
    assert is_transient_telegram_error(TelegramAPIError("badreq", status_code=400)) is False

    tok = "701:RECONNECT-SECRET-TOKEN"
    server = _LoopbackTelegramServer({tok: "recover_bot"}, updates_hold_seconds=0.05)
    log_buf = io.StringIO()
    data_dir = tmp_path / "data"
    app = AssistantApp(
        data_root=data_dir,
        user_config_dir=data_dir / "config",
        auto_consolidate=False,
        auto_compact=False,
    )
    runtime = ProactiveRuntime(
        app,
        log_stream=log_buf,
        scheduler_interval=0.05,
        reconnect_base_seconds=0.03,
        reconnect_max_seconds=0.12,
    )
    cfg = TelegramStoredConfig(
        bot_token=tok,
        allowed_chat_id="8801",
        api_base=server.base_url,
        enabled=True,
        poll_timeout=5,
        scheduler_interval=0.05,
        watch_interval=0.0,
        daily_review_time="",
    )
    save_telegram_config(runtime.config_path, cfg)

    try:
        # 2) 启动期连续 503 + 429(retry_after=0.02) 后恢复 200：先返回 error（后台自动重连中…），随后自动自愈为 running
        server.get_me_error_queue = [
            (503, {"ok": False, "description": f"Upstream 503 for {tok}"}),
            (429, {"ok": False, "description": "Too Many Requests", "parameters": {"retry_after": 0.02}}),
        ]
        st_boot = runtime.start_from_saved_or_env()
        assert st_boot["state"] == "error"
        assert "后台自动重连中" in str(st_boot["last_error"])
        assert tok not in str(st_boot["last_error"])

        assert _wait_until(lambda: runtime.status()["state"] == "running", timeout=3.0)
        st_ok = runtime.status()
        assert st_ok["bot_username"] == "recover_bot"
        assert st_ok["last_error"] == ""
        assert len(server.get_me_calls) >= 3
        assert _wait_until(
            lambda: "my-helper-telegram-reconnect" not in [t.name for t in _live_proactive_threads()],
            timeout=2.0,
        )

        # 3) 瞬断重连途中遇到永久 401：立即停止重连并清除「后台自动重连中…」后缀，不再继续发请求
        runtime.stop(timeout=3.0)
        server.get_me_calls.clear()
        server.get_me_error_queue = [
            (502, {"ok": False, "description": "Bad Gateway"}),
            (401, {"ok": False, "description": f"Unauthorized {tok}"}),
        ]
        st_502 = runtime.start_from_saved_or_env()
        assert st_502["state"] == "error"
        assert "后台自动重连中" in str(st_502["last_error"])
        assert _wait_until(
            lambda: "my-helper-telegram-reconnect" not in [t.name for t in _live_proactive_threads()]
            and "后台自动重连中" not in str(runtime.status()["last_error"]),
            timeout=3.0,
        )
        assert runtime.status()["state"] == "error"
        assert "401" in str(runtime.status()["last_error"])
        assert tok not in str(runtime.status()["last_error"])
        calls_after_401 = len(server.get_me_calls)
        assert calls_after_401 == 2

        # 4) 在慢退避等待期间调用 stop() 与 configure_and_apply()：必须毫秒级取消重连线程且零残留
        runtime_slow = ProactiveRuntime(
            app,
            config_path=runtime.config_path,
            log_stream=log_buf,
            scheduler_interval=0.05,
            reconnect_base_seconds=30.0,
            reconnect_max_seconds=60.0,
        )
        try:
            server.fail_get_me_token = tok
            st_wait = runtime_slow.start_from_saved_or_env()
            assert st_wait["state"] == "error"
            assert "后台自动重连中" in str(st_wait["last_error"])
            assert "my-helper-telegram-reconnect" in [t.name for t in _live_proactive_threads()]
            t0 = time.monotonic()
            runtime_slow.stop(timeout=3.0)
            assert (time.monotonic() - t0) < 1.5
            assert "my-helper-telegram-reconnect" not in [t.name for t in _live_proactive_threads()]
            assert "后台自动重连中" not in str(runtime_slow.status()["last_error"])
            server.fail_get_me_token = None
        finally:
            runtime_slow.close(timeout=3.0)
    finally:
        runtime.close(timeout=3.0)
        app.close()
        server.close()

    assert _live_proactive_threads() == []
    assert tok not in log_buf.getvalue()


# 测试单人拥有者定时路由：无 Telegram/停用/离线时网页提醒照常触发落库+inbox.md；在线时同步推 Telegram；外源 telegram:* 硬拒绝
def test_proactive_runtime_web_scheduled_reminders_and_single_owner_routing(tmp_path: Path) -> None:
    from datetime import datetime, timedelta

    from personal_assistant.assistant.proactive_runtime import is_local_owner_chat_id
    from personal_assistant.shared.primitives import SHANGHAI_TZ

    assert is_local_owner_chat_id("web") is True
    assert is_local_owner_chat_id("web-20261206-ab12") is True
    assert is_local_owner_chat_id("default") is True
    assert is_local_owner_chat_id("web-") is False
    assert is_local_owner_chat_id("telegram:999") is False
    assert is_local_owner_chat_id("other") is False

    clock = {"now": datetime(2026, 12, 6, 8, 0, tzinfo=SHANGHAI_TZ)}
    tok = "801:WEB-SCHED-SECRET"
    server = _LoopbackTelegramServer({tok: "web_sched_bot"}, updates_hold_seconds=0.05)
    log_buf = io.StringIO()
    data_dir = tmp_path / "data"
    app = AssistantApp(
        data_root=data_dir,
        user_config_dir=data_dir / "config",
        auto_consolidate=False,
        auto_compact=False,
        today_fn=lambda: clock["now"].date(),
    )
    app._scheduler_now = lambda: clock["now"]  # 统一调度器逻辑时钟实现毫秒级确定性触发
    runtime = ProactiveRuntime(
        app,
        log_stream=log_buf,
        scheduler_interval=0.02,
        reconnect_base_seconds=30.0,
        reconnect_max_seconds=60.0,
    )
    try:
        # 1) 未配置 Telegram（not_configured）：web / web-* / default 定时提醒照常触发，外源 telegram:999 绝不触发
        assert runtime.start_from_saved_or_env()["state"] == "not_configured"
        j_web = app.schedule_store.add_job(
            chat_id="web",
            kind="notify",
            schedule_type="once",
            spec="2026-12-06 08:05",
            payload="交周报提醒",
            now=clock["now"],
        )
        j_web_tab = app.schedule_store.add_job(
            chat_id="web-20261206-x1",
            kind="notify",
            schedule_type="once",
            spec="2026-12-06 08:05",
            payload="子会话定时提醒",
            now=clock["now"],
        )
        j_default = app.schedule_store.add_job(
            chat_id="default",
            kind="notify",
            schedule_type="once",
            spec="2026-12-06 08:05",
            payload="默认会话提醒",
            now=clock["now"],
        )
        j_foreign = app.schedule_store.add_job(
            chat_id="telegram:999",
            kind="notify",
            schedule_type="once",
            spec="2026-12-06 08:05",
            payload="外源会话绝不触发",
            now=clock["now"],
        )
        j_owner_tg = app.schedule_store.add_job(
            chat_id="telegram:1001",
            kind="notify",
            schedule_type="once",
            spec="2026-12-06 08:05",
            payload="离线待发 Telegram 提醒",
            now=clock["now"],
        )

        clock["now"] = datetime(2026, 12, 6, 8, 6, tzinfo=SHANGHAI_TZ)
        assert _wait_until(
            lambda: all(
                app.schedule_store.get_job(jid).status == "completed"
                for jid in (j_web.job_id, j_web_tab.job_id, j_default.job_id)
            ),
            timeout=3.0,
        )
        # 三条本地会话均已投影为 proactive 消息，且写入 inbox.md
        assert any(
            m["source"] == "proactive" and m["content"] == "交周报提醒"
            for m in app.state.active_messages("web")
        )
        assert any(
            m["source"] == "proactive" and m["content"] == "子会话定时提醒"
            for m in app.state.active_messages("web-20261206-x1")
        )
        assert any(
            m["source"] == "proactive" and m["content"] == "默认会话提醒"
            for m in app.state.active_messages("default")
        )
        inbox_text = app.watch_store.read_inbox()
        assert "交周报提醒" in inbox_text and "子会话定时提醒" in inbox_text and "[scheduler]" in inbox_text
        # 外源 telegram:999 与尚未启用的 telegram:1001 均保持 active、零误消费
        assert app.schedule_store.get_job(j_foreign.job_id).status == "active"
        assert app.schedule_store.get_job(j_owner_tg.job_id).status == "active"

        # 2) Telegram 在线后：授权 telegram:1001 自动补发（延迟 20 分钟带延迟标注），新增 web-live 同步推送 Telegram，外源仍拒收
        clock["now"] = clock["now"] + timedelta(minutes=20)
        cfg = TelegramStoredConfig(
            bot_token=tok,
            allowed_chat_id="1001",
            api_base=server.base_url,
            enabled=True,
            poll_timeout=5,
            scheduler_interval=0.02,
            watch_interval=0.0,
            daily_review_time="",
        )
        assert runtime.configure_and_apply(cfg)["state"] == "running"
        assert _wait_until(
            lambda: app.schedule_store.get_job(j_owner_tg.job_id).status == "completed",
            timeout=3.0,
        )
        assert any(
            "[延迟触发，原定 12-06 08:05] 离线待发 Telegram 提醒" in str(m.get("text", ""))
            for m in server.sent_messages
        )

        j_web_live = app.schedule_store.add_job(
            chat_id="web-live",
            kind="notify",
            schedule_type="once",
            spec="2026-12-06 08:30",
            payload="在线双写网页提醒",
            now=clock["now"],
        )
        clock["now"] = datetime(2026, 12, 6, 8, 31, tzinfo=SHANGHAI_TZ)
        assert _wait_until(
            lambda: app.schedule_store.get_job(j_web_live.job_id).status == "completed",
            timeout=3.0,
        )
        assert any(
            m["source"] == "proactive" and m["content"] == "在线双写网页提醒"
            for m in app.state.active_messages("web-live")
        )
        assert any(str(m.get("text", "")) == "在线双写网页提醒" for m in server.sent_messages)

        # 3) Telegram 推送失败时，本地会话提醒自动降级落盘 inbox.md 且仍完成 SQLite 投影；外源 telegram:999 直接调用硬拒绝
        server.fail_send_message = True
        j_web_fb = app.schedule_store.add_job(
            chat_id="web-fallback",
            kind="notify",
            schedule_type="once",
            spec="2026-12-06 08:35",
            payload="推送失败降级待看",
            now=clock["now"],
        )
        clock["now"] = datetime(2026, 12, 6, 8, 36, tzinfo=SHANGHAI_TZ)
        assert _wait_until(
            lambda: app.schedule_store.get_job(j_web_fb.job_id).status == "completed",
            timeout=3.0,
        )
        assert "推送失败降级待看" in app.watch_store.read_inbox()
        assert any(
            m["source"] == "proactive" and m["content"] == "推送失败降级待看"
            for m in app.state.active_messages("web-fallback")
        )
        server.fail_send_message = False

        sent_before = len(server.sent_messages)
        with pytest.raises(ValueError, match="拒绝跨会话投递"):
            runtime._deliver_scheduled("telegram:999", "越权内容")
        assert len(server.sent_messages) == sent_before
        assert app.schedule_store.get_job(j_foreign.job_id).status == "active"
    finally:
        runtime.close(timeout=3.0)
        app.close()
        server.close()
    assert _live_proactive_threads() == []
    assert tok not in log_buf.getvalue()


# 回归测试：retry_after=0 绝不触发 0ms 热旋刷屏，且 close()/stop() 与启动失败分支竞态绝不泄漏重连线程
def test_proactive_runtime_retry_after_zero_backoff_and_shutdown_reconnect_race(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from personal_assistant.assistant.telegram_client import (
        TelegramAPIError,
        TelegramClient,
        resolve_telegram_retry_delay,
    )

    assert resolve_telegram_retry_delay(None, 5.0) == 5.0
    assert resolve_telegram_retry_delay(0.0, 5.0) == 5.0
    assert resolve_telegram_retry_delay(-1.0, 5.0) == 5.0
    assert resolve_telegram_retry_delay(1.5, 5.0) == 1.5

    tok = "802:RACE-ZERO-RETRY-SECRET"
    server = _LoopbackTelegramServer({tok: "race_bot"}, updates_hold_seconds=0.05)
    log_buf = io.StringIO()
    data_dir = tmp_path / "data"
    app = AssistantApp(
        data_root=data_dir,
        user_config_dir=data_dir / "config",
        auto_consolidate=False,
        auto_compact=False,
    )
    cfg = TelegramStoredConfig(
        bot_token=tok,
        allowed_chat_id="8802",
        api_base=server.base_url,
        enabled=True,
        poll_timeout=5,
        scheduler_interval=0.1,
        watch_interval=0.0,
        daily_review_time="",
    )

    # 1) 服务端返回 HTTP 429 且 retry_after=0：必须回退到 reconnect_base_seconds，60ms 内仅 1 次 getMe（绝不热旋）
    rt_zero = ProactiveRuntime(
        app,
        config_path=data_dir / "config" / "tg_zero.json",
        log_stream=log_buf,
        scheduler_interval=0.1,
        reconnect_base_seconds=5.0,
        reconnect_max_seconds=60.0,
    )
    try:
        server.get_me_calls.clear()
        server.get_me_error_queue = [
            (429, {"ok": False, "description": "Too Many Requests", "parameters": {"retry_after": 0}})
            for _ in range(10)
        ]
        st_zero = rt_zero.configure_and_apply(cfg)
        assert st_zero["state"] == "error"
        assert "后台自动重连中" in str(st_zero["last_error"])
        time.sleep(0.08)
        assert len(server.get_me_calls) == 1, f"retry_after=0 触发了热旋重试：{len(server.get_me_calls)} 次"
        rt_zero.stop(timeout=2.0)
        assert _live_proactive_threads() == []
    finally:
        rt_zero.close(timeout=2.0)

    # 2) 确定性竞态：复现 _shutdown 与 _start_with_config_locked 瞬断分支撞车（含两段锁窗口与 Thread.start 窗口），
    #    断言 close() 返回后零重连线程泄漏、无死锁且清除「后台自动重连中…」后缀
    rt_race = ProactiveRuntime(
        app,
        config_path=data_dir / "config" / "tg_race.json",
        log_stream=log_buf,
        scheduler_interval=0.1,
        reconnect_base_seconds=10.0,
        reconnect_max_seconds=60.0,
    )
    save_telegram_config(rt_race.config_path, cfg)
    err_entered = threading.Event()
    release_err = threading.Event()
    reconnect_staged = threading.Event()
    real_cancel_rec = rt_race._cancel_reconnect_signal
    real_thread_start = threading.Thread.start

    # 在 get_me() 抛出 429(retry_after=120) 前挂起，等待外部精确同步释放
    def _racy_get_me(self: TelegramClient, *, abort_signal: object = None) -> dict[str, object]:
        del self, abort_signal
        err_entered.set()
        release_err.wait(timeout=3.0)
        raise TelegramAPIError("HTTP 429 rate limited", method="getMe", status_code=429, retry_after=120.0)

    # 若 _shutdown 在置 _closed=True 前过早调用 _cancel_reconnect_signal，精确放行瞬断线程造出新重连线程以暴露两段锁竞态
    def _gated_cancel_reconnect() -> threading.Thread | None:
        res = real_cancel_rec()
        if not rt_race._closed:
            release_err.set()
            reconnect_staged.wait(timeout=2.0)
        return res

    # 在重连线程调用 start() 处记录已入场，用于屏障同步
    def _spy_thread_start(self: threading.Thread) -> None:
        if self.name == "my-helper-telegram-reconnect":
            reconnect_staged.set()
        real_thread_start(self)

    try:
        with monkeypatch.context() as mp:
            mp.setattr(TelegramClient, "get_me", _racy_get_me)
            mp.setattr(threading.Thread, "start", _spy_thread_start)
            start_t = threading.Thread(target=rt_race.start_from_saved_or_env, daemon=True)
            start_t.start()
            assert err_entered.wait(timeout=3.0)
            mp.setattr(rt_race, "_cancel_reconnect_signal", _gated_cancel_reconnect)
            close_done = threading.Event()

            # 并发调用 close() 并在释放 get_me() 异常后断言无重连线程残留
            def _do_close() -> None:
                rt_race.close(timeout=2.0)
                close_done.set()

            close_t = threading.Thread(target=_do_close, daemon=True)
            close_t.start()
            assert _wait_until(lambda: rt_race._closed or reconnect_staged.is_set(), timeout=2.0)
            release_err.set()
            assert close_done.wait(timeout=3.0)
            start_t.join(timeout=3.0)
            close_t.join(timeout=3.0)

        assert rt_race._closed is True
        assert rt_race._reconnect_thread is None
        assert _live_proactive_threads() == []
        assert "后台自动重连中" not in str(rt_race.status()["last_error"])

        # 2b) 另一竞态方向：重连线程已注册并刚抵达 Thread.start() 时并发调用 close()，close() 必须原子取消并回收它
        rt_race2 = ProactiveRuntime(
            app,
            config_path=data_dir / "config" / "tg_race2.json",
            log_stream=log_buf,
            scheduler_interval=0.1,
            reconnect_base_seconds=10.0,
            reconnect_max_seconds=60.0,
        )
        save_telegram_config(rt_race2.config_path, cfg)
        before_start = threading.Event()
        allow_start = threading.Event()

        # 立即抛出 429(retry_after=120) 触发重连线程创建
        def _fast_429(self: TelegramClient, *, abort_signal: object = None) -> dict[str, object]:
            del self, abort_signal
            raise TelegramAPIError("HTTP 429 rate limited", method="getMe", status_code=429, retry_after=120.0)

        # 拦截重连线程 start()，等并发 close() 置位 _closed 后再放行 start()
        def _paused_reconnect_start(self: threading.Thread) -> None:
            if self.name == "my-helper-telegram-reconnect":
                before_start.set()
                allow_start.wait(timeout=3.0)
            real_thread_start(self)

        try:
            with monkeypatch.context() as mp:
                mp.setattr(TelegramClient, "get_me", _fast_429)
                mp.setattr(threading.Thread, "start", _paused_reconnect_start)
                st_t2 = threading.Thread(target=rt_race2.start_from_saved_or_env, daemon=True)
                st_t2.start()
                assert before_start.wait(timeout=3.0)
                cl_t2 = threading.Thread(target=rt_race2.close, kwargs={"timeout": 2.0}, daemon=True)
                cl_t2.start()
                assert _wait_until(lambda: rt_race2._closed, timeout=2.0)
                allow_start.set()
                st_t2.join(timeout=3.0)
                cl_t2.join(timeout=3.0)
            assert rt_race2._closed is True
            assert rt_race2._reconnect_thread is None
            assert _live_proactive_threads() == []
            assert "后台自动重连中" not in str(rt_race2.status()["last_error"])
        finally:
            allow_start.set()
            rt_race2.close(timeout=2.0)
    finally:
        release_err.set()
        rt_race.close(timeout=2.0)
        app.close()
        server.close()
    assert _live_proactive_threads() == []
