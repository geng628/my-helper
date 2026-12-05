"""持久化 Telegram 配置存储与可热启停 ProactiveRuntime 单元测试（TDD）。"""
from __future__ import annotations

import json
import os
import stat
import threading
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


# 本地回环模拟 Telegram Bot API 服务器，支持多令牌切换、长轮询阻塞与请求计数
class _LoopbackTelegramServer:
    # 启动绑定 127.0.0.1:0 的回环测试服务并初始化可动态调整的令牌与响应钩子
    def __init__(self, valid_tokens: dict[str, str]) -> None:
        self.valid_tokens = dict(valid_tokens)
        self.sent_messages: list[dict[str, object]] = []
        self.get_me_calls: list[str] = []
        self.get_updates_calls: list[str] = []
        self.block_updates_event: threading.Event | None = None
        self.updates_entered = threading.Event()
        self.fail_get_me_token: str | None = None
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
                if not self.path.startswith("/bot"):
                    self._reply(404, {"ok": False, "description": "Not Found"})
                    return
                rest = self.path[4:]
                token, sep, method = rest.partition("/")
                if not sep:
                    self._reply(404, {"ok": False, "description": "Bad Path"})
                    return
                block_ev: threading.Event | None = None
                with parent._lock:
                    username = parent.valid_tokens.get(token)
                    if username is None:
                        self._reply(401, {"ok": False, "description": f"Unauthorized token {token}"})
                        return
                    if method == "getMe":
                        parent.get_me_calls.append(token)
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
                    if method == "sendMessage":
                        if parent.fail_send_message:
                            self._reply(403, {"ok": False, "description": f"Forbidden for {token}"})
                            return
                        parent.sent_messages.append({"token": token, **payload})
                        self._reply(200, {"ok": True, "result": {"message_id": len(parent.sent_messages)}})
                        return
                    if method == "sendChatAction":
                        self._reply(200, {"ok": True, "result": True})
                        return
                    if method == "getUpdates":
                        parent.get_updates_calls.append(token)
                        parent.updates_entered.set()
                        block_ev = parent.block_updates_event
                if method == "getUpdates":
                    if block_ev is not None:
                        block_ev.wait(timeout=15.0)
                    self._reply(200, {"ok": True, "result": []})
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
        if self.block_updates_event is not None:
            self.block_updates_event.set()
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

    with pytest.raises(ValueError) as socks_err:
        TelegramStoredConfig(
            bot_token="1:tok",
            allowed_chat_id="123",
            proxy_url="socks5://user:topsecret@127.0.0.1:1080",
        )
    assert "topsecret" not in str(socks_err.value)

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

        # 5) 损坏 telegram.json 时 start_from_saved_or_env fail-loud 抛 ValueError 且状态记录 error
        (user_cfg_dir / "telegram.json").write_text("{broken json", encoding="utf-8")
        with pytest.raises(ValueError):
            runtime.start_from_saved_or_env()
        assert runtime.status()["state"] == "error"
        assert runtime.status()["last_error"]
    finally:
        runtime.close()
        app.close()
        server.close()

    # close 后拒绝再次启停，防止关闭后泄漏僵尸线程
    with pytest.raises(RuntimeError):
        runtime.start_from_saved_or_env()
