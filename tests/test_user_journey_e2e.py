"""模拟真实新手完整生命周期的离线端到端数字孪生测试：零外网、全链路 HTTP/SSE/Cookie/沙箱/Telegram 闭环。"""
from __future__ import annotations

import http.client
import json
import re
import shlex
import stat
import sys
import threading
import time
from email.parser import BytesParser
from email.policy import default as email_default_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from personal_assistant.assistant.app import build_app
from personal_assistant.assistant.proactive_runtime import ProactiveRuntime
from personal_assistant.assistant.web_auth import WebAuthStore
from personal_assistant.shared.primitives import REPO_ROOT
from scripts.web_chat import create_web_server

_UPLOAD_CSV_RE = re.compile(r"uploads/\d{4}-\d{2}-\d{2}/[0-9a-f]{8}_numbers\.csv")


# 轮询等待异步条件成立（有界超时，避免盲目 sleep）
def _wait_until(predicate: object, *, timeout: float = 8.0) -> bool:
    assert callable(predicate)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return bool(predicate())


# 解析标准 multipart/form-data 请求体为普通字段字典与上传文件字典
def _parse_multipart(content_type: str, body: bytes) -> tuple[dict[str, str], dict[str, dict[str, object]]]:
    raw_msg = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + body
    msg = BytesParser(policy=email_default_policy).parsebytes(raw_msg)
    fields: dict[str, str] = {}
    files: dict[str, dict[str, object]] = {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if not isinstance(name, str):
            continue
        if filename is not None:
            files[name] = {
                "filename": filename,
                "content_type": part.get_content_type(),
                "content": payload,
            }
        else:
            fields[name] = payload.decode("utf-8")
    return fields, files


# 发送本机回环 HTTP 请求并返回 (状态码, 响应头列表, UTF-8 响应体)
def _http_call(
    port: int,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: dict[str, object] | None = None,
) -> tuple[int, list[tuple[str, str]], str]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10.0)
    try:
        req_headers = dict(headers or {})
        raw: bytes | None = None
        if body is not None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            req_headers.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=raw, headers=req_headers)
        resp = conn.getresponse()
        return resp.status, list(resp.getheaders()), resp.read().decode("utf-8")
    finally:
        conn.close()


# 提取当前存活的 my-helper 与沙箱命令后台守护线程名列表（用于验证关闭后零线程泄漏）
def _live_helper_threads() -> list[str]:
    return sorted(
        t.name
        for t in threading.enumerate()
        if t.is_alive() and t.name.startswith(("my-helper-", "sandbox-shell-"))
    )


# 确定性离线 OpenAI SSE 回环模拟服务：按真实对话消息流驱动 run_command / edit_file / send_file / get_runtime_status
class _LoopbackOpenAIServer:
    # 启动本地回环 OpenAI 兼容 SSE 模拟服务并校验期望的 API Key
    def __init__(self, expected_api_key: str) -> None:
        self.expected_api_key = expected_api_key
        self.requests: list[dict[str, object]] = []
        self.observed_runtime_tool_outputs: list[str] = []
        self.scripted_tool_calls: list[str] = []
        self.errors: list[str] = []
        self._lock = threading.Lock()
        parent = self

        # 处理 /v1/chat/completions SSE 请求
        class _Handler(BaseHTTPRequestHandler):
            # 静音测试访问日志
            def log_message(self, format: str, *args: object) -> None:
                del format, args

            # 发送单帧 OpenAI SSE 文本或工具调用响应
            def _send_sse_frames(self, frames: list[dict[str, object]]) -> None:
                chunks = [f"data: {json.dumps(frame, ensure_ascii=False)}\n\n" for frame in frames]
                chunks.append("data: [DONE]\n\n")
                payload = "".join(chunks).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            # 校验鉴权头并根据当前上下文消息吐出确定性 SSE 剧本响应
            def do_POST(self) -> None:
                if self.path != "/v1/chat/completions":
                    self.send_error(404, "Not Found")
                    return
                auth = self.headers.get("Authorization", "")
                if auth != f"Bearer {parent.expected_api_key}":
                    err = json.dumps({"error": {"message": "Unauthorized"}}).encode("utf-8")
                    self.send_response(401)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return

                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                req = json.loads(raw.decode("utf-8"))
                with parent._lock:
                    parent.requests.append(req)

                messages = req.get("messages") or []
                tools = req.get("tools") or []
                frames = parent._script_response(messages, tools)
                self._send_sse_frames(frames)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.base_url = f"http://127.0.0.1:{self._server.server_port}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, name="e2e-mock-llm", daemon=True)
        self._thread.start()

    # 构造文本回复对应的 OpenAI SSE 帧序列
    @staticmethod
    def _text_frames(text: str) -> list[dict[str, object]]:
        return [
            {"choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 32, "completion_tokens": 12}},
        ]

    # 构造单次工具调用对应的 OpenAI SSE 帧序列
    @staticmethod
    def _tool_call_frames(call_id: str, name: str, arguments: dict[str, object]) -> list[dict[str, object]]:
        arg_json = json.dumps(arguments, ensure_ascii=False)
        return [
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": call_id,
                                    "type": "function",
                                    "function": {"name": name, "arguments": arg_json},
                                }
                            ],
                        },
                        "finish_reason": None,
                    }
                ]
            },
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
            {"choices": [], "usage": {"prompt_tokens": 48, "completion_tokens": 20}},
        ]

    # 按最近一条用户消息与当前回合工具执行结果决定下一步工具调用或最终文本
    def _script_response(
        self,
        messages: list[dict[str, object]],
        tools: list[dict[str, object]],
    ) -> list[dict[str, object]]:
        last_user_idx = -1
        last_user_text = ""
        for idx, msg in enumerate(messages):
            if msg.get("role") == "user":
                last_user_idx = idx
                last_user_text = str(msg.get("content") or "")

        # 1) /api/models/test 极简连通探测（无 tools 且消息为 hi）
        if not tools and last_user_text.strip() == "hi":
            return self._text_frames("pong")

        turn_tools = [msg for msg in messages[last_user_idx + 1 :] if msg.get("role") == "tool"]

        # 2) Telegram 附件处理全闭环：run_command(真实 Python 统计) -> edit_file(修订标题) -> send_file(回传) -> 文本答复
        csv_match = _UPLOAD_CSV_RE.search(last_user_text)
        if csv_match is not None:
            upload_rel = csv_match.group(0)
            if len(turn_tools) == 0:
                py_code = (
                    "from pathlib import Path; "
                    f"nums = [int(x) for x in Path({upload_rel!r}).read_text(encoding='utf-8').strip().split(',')]; "
                    "Path('processed_report.txt').write_text("
                    "f'STATUS: DRAFT\\nCOUNT: {len(nums)}\\nSUM: {sum(nums)}\\n', encoding='utf-8'); "
                    "print(f'computed_sum={sum(nums)}')"
                )
                cmd = f"{shlex.quote(sys.executable)} -c {shlex.quote(py_code)}"
                with self._lock:
                    self.scripted_tool_calls.append("run_command")
                return self._tool_call_frames("call_run_py", "run_command", {"command": cmd})
            if len(turn_tools) == 1:
                run_out = str(turn_tools[0].get("content") or "")
                if "退出码：0" not in run_out or "computed_sum=60" not in run_out:
                    with self._lock:
                        self.errors.append(f"run_command 异常：{run_out}")
                with self._lock:
                    self.scripted_tool_calls.append("edit_file")
                return self._tool_call_frames(
                    "call_edit_report",
                    "edit_file",
                    {
                        "path": "processed_report.txt",
                        "old_text": "STATUS: DRAFT",
                        "new_text": "STATUS: VERIFIED",
                    },
                )
            if len(turn_tools) == 2:
                edit_out = str(turn_tools[1].get("content") or "")
                if "已编辑：" not in edit_out or "processed_report.txt" not in edit_out:
                    with self._lock:
                        self.errors.append(f"edit_file 异常：{edit_out}")
                with self._lock:
                    self.scripted_tool_calls.append("send_file")
                return self._tool_call_frames(
                    "call_send_report",
                    "send_file",
                    {"path": "processed_report.txt", "caption": "数字汇总报告"},
                )
            send_out = str(turn_tools[2].get("content") or "")
            if "已加入本轮待发文件队列" not in send_out or "processed_report.txt" not in send_out:
                with self._lock:
                    self.errors.append(f"send_file 异常：{send_out}")
            return self._text_frames("已用沙箱 Python 处理 numbers.csv（合计 60），修订并回传 processed_report.txt。")

        # 3) 运行态自省问答：调用真实 get_runtime_status 并如实播报激活模型与运行模式
        if "什么模型" in last_user_text or "运行模式" in last_user_text:
            if len(turn_tools) == 0:
                with self._lock:
                    self.scripted_tool_calls.append("get_runtime_status")
                return self._tool_call_frames("call_status", "get_runtime_status", {})
            raw_status = str(turn_tools[0].get("content") or "")
            with self._lock:
                self.observed_runtime_tool_outputs.append(raw_status)
            parsed = json.loads(raw_status)
            active_model = parsed.get("active_model") or {}
            model_name = active_model.get("model") if isinstance(active_model, dict) else "unknown"
            exec_mode = parsed.get("execution_mode") or "unknown"
            return self._text_frames(f"当前激活模型为 {model_name}，运行模式为 {exec_mode}。")

        return self._text_frames("收到。")

    # 关闭模拟 OpenAI HTTP 服务并回收服务线程
    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=3.0)


# 确定性离线回环 Telegram Bot API 模拟服务：完整支持 getMe/getUpdates/getFile/下载/sendMessage/sendDocument
class _LoopbackTelegramServer:
    # 启动本地回环 Telegram 模拟服务并初始化更新队列与条件变量
    def __init__(self, expected_token: str) -> None:
        self.expected_token = expected_token
        self.updates: list[dict[str, object]] = []
        self.files_by_id: dict[str, dict[str, object]] = {}
        self.file_bytes_by_path: dict[str, bytes] = {}
        self.sent_messages: list[dict[str, object]] = []
        self.sent_documents: list[dict[str, object]] = []
        self._closed = False
        self._cond = threading.Condition()
        parent = self

        # 处理 Telegram JSON/Multipart POST 与 /file/bot<token>/ GET 请求
        class _Handler(BaseHTTPRequestHandler):
            # 静音测试访问日志
            def log_message(self, format: str, *args: object) -> None:
                del format, args

            # 发送 JSON 响应
            def _send_json(self, status: int, body: dict[str, object]) -> None:
                encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            # 处理 Telegram 文件下载 GET /file/bot<token>/<file_path>
            def do_GET(self) -> None:
                prefix = f"/file/bot{parent.expected_token}/"
                if not self.path.startswith(prefix):
                    self._send_json(401, {"ok": False, "description": "Unauthorized"})
                    return
                rel = self.path[len(prefix) :]
                with parent._cond:
                    data = parent.file_bytes_by_path.get(rel)
                if data is None:
                    self._send_json(404, {"ok": False, "description": "File not found"})
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            # 处理 Telegram Bot API POST 请求（getMe/getUpdates/getFile/sendMessage/sendDocument/sendChatAction）
            def do_POST(self) -> None:
                prefix = f"/bot{parent.expected_token}/"
                if not self.path.startswith(prefix):
                    self._send_json(401, {"ok": False, "description": "Unauthorized"})
                    return
                method = self.path[len(prefix) :]
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b""
                ct = self.headers.get("Content-Type", "")

                if ct.lower().startswith("multipart/form-data"):
                    fields, files = _parse_multipart(ct, raw)
                    if method == "sendDocument":
                        with parent._cond:
                            parent.sent_documents.append({"fields": fields, "files": files})
                            msg_id = len(parent.sent_documents)
                        self._send_json(200, {"ok": True, "result": {"message_id": msg_id}})
                        return
                    self._send_json(404, {"ok": False, "description": f"Unknown multipart method {method}"})
                    return

                payload = json.loads(raw.decode("utf-8") or "{}")
                if method == "getMe":
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "result": {
                                "id": 424242,
                                "is_bot": True,
                                "username": "e2e_helper_bot",
                                "first_name": "E2E Helper",
                            },
                        },
                    )
                    return

                if method == "getUpdates":
                    raw_offset = payload.get("offset")
                    offset = int(raw_offset) if isinstance(raw_offset, int) else 0
                    raw_timeout = payload.get("timeout")
                    wait_sec = min(float(raw_timeout), 0.25) if isinstance(raw_timeout, (int, float)) and raw_timeout > 0 else 0.0
                    deadline = time.monotonic() + wait_sec
                    with parent._cond:
                        while True:
                            matched = [u for u in parent.updates if int(str(u["update_id"])) >= offset]
                            if matched or parent._closed or wait_sec <= 0.0:
                                break
                            remaining = deadline - time.monotonic()
                            if remaining <= 0.0:
                                break
                            parent._cond.wait(timeout=remaining)
                    self._send_json(200, {"ok": True, "result": matched})
                    return

                if method == "getFile":
                    fid = str(payload.get("file_id") or "")
                    with parent._cond:
                        info = parent.files_by_id.get(fid)
                    if info is None:
                        self._send_json(400, {"ok": False, "description": "Bad file_id"})
                        return
                    self._send_json(200, {"ok": True, "result": info})
                    return

                if method == "sendMessage":
                    with parent._cond:
                        parent.sent_messages.append(payload)
                        msg_id = len(parent.sent_messages)
                    self._send_json(200, {"ok": True, "result": {"message_id": msg_id}})
                    return

                if method == "sendChatAction":
                    self._send_json(200, {"ok": True, "result": True})
                    return

                self._send_json(404, {"ok": False, "description": f"Unknown method {method}"})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.base_url = f"http://127.0.0.1:{self._server.server_port}"
        self._thread = threading.Thread(target=self._server.serve_forever, name="e2e-mock-tg", daemon=True)
        self._thread.start()

    # 向模拟队列注入新 Telegram Update 并立即唤醒阻塞中的长轮询请求
    def push_update(self, update: dict[str, object]) -> None:
        with self._cond:
            self.updates.append(update)
            self._cond.notify_all()

    # 注册可被 getFile 与 /file/bot<token>/ 下载的虚拟附件内容
    def add_file(self, file_id: str, remote_path: str, content: bytes) -> None:
        with self._cond:
            self.files_by_id[file_id] = {
                "file_id": file_id,
                "file_path": remote_path,
                "file_size": len(content),
            }
            self.file_bytes_by_path[remote_path] = content

    # 唤醒所有等待中的长轮询并优雅关闭本地 Telegram 模拟服务
    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=3.0)


# 完整模拟新手零配置启动 -> 鉴权登录 -> 防误填拒写 -> 模型连通与热重载 -> 自动识别 Chat ID 与热启 Telegram -> 附件沙箱处理回传 -> 脱敏自省 -> 零泄漏停机
def test_complete_new_user_journey_e2e_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_api_key = "sk-e2e-journey-secret-99887766"
    secret_bot_token = "12345678:AAH-e2e-journey-bot-secret-token"
    chat_id = "9001001"

    # 确保沙箱模式开启且不受宿主机 .env 或外部代理环境变量干扰
    monkeypatch.setenv("MY_HELPER_SANDBOX_SHELL", "1")
    for env_key in (
        "LLM_MODE",
        "LLM_API_KEY",
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_ALLOWED_CHAT_ID",
        "TELEGRAM_PROXY",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        monkeypatch.delenv(env_key, raising=False)

    mock_llm = _LoopbackOpenAIServer(secret_api_key)
    mock_tg = _LoopbackTelegramServer(secret_bot_token)
    # 预置新手给机器人发送 /start 的私聊消息，供一键自动识别 Chat ID 发现
    mock_tg.push_update(
        {
            "update_id": 100,
            "message": {
                "message_id": 1,
                "chat": {"id": int(chat_id), "type": "private", "first_name": "Lin", "username": "lin_user"},
                "text": "/start",
            },
        }
    )

    data_root = tmp_path / "data"
    user_cfg_dir = data_root / "config"
    app = build_app(
        data_root=data_root,
        config_root=REPO_ROOT / "config",
        user_config_dir=user_cfg_dir,
        project_root=REPO_ROOT,
        auto_consolidate=False,
        auto_compact=False,
    )
    auth_store = WebAuthStore(app.data_root)
    proactive_runtime = ProactiveRuntime(app)
    web_server = create_web_server(
        app,
        host="127.0.0.1",
        port=0,
        auth_store=auth_store,
        proactive_runtime=proactive_runtime,
    )
    web_port = web_server.server_port
    web_thread = threading.Thread(target=web_server.serve_forever, name="e2e-web-server", daemon=True)
    web_thread.start()

    try:
        # 1) 未登录拦截（/api/status 与 /api/chat 均返回 401）；兑换 10 分钟 #t= 登录票据换取 HttpOnly Cookie 并拦截重放
        st_status_unauth, _, _ = _http_call(web_port, "GET", "/api/status")
        assert st_status_unauth == 401
        st_chat_unauth, _, _ = _http_call(web_port, "POST", "/api/chat", body={"message": "hello"})
        assert st_chat_unauth == 401

        login_url = auth_store.build_login_url(f"http://127.0.0.1:{web_port}")
        assert f"http://127.0.0.1:{web_port}/#t=" in login_url
        ticket = login_url.split("#t=", 1)[1]

        st_redeem, redeem_hdrs, redeem_body = _http_call(
            web_port,
            "POST",
            "/api/auth/ticket",
            body={"ticket": ticket},
        )
        assert st_redeem == 200 and json.loads(redeem_body) == {"ok": True}
        set_cookies = [val for key, val in redeem_hdrs if key.lower() == "set-cookie"]
        assert len(set_cookies) == 1
        assert "HttpOnly" in set_cookies[0] and "SameSite=Lax" in set_cookies[0]
        cookie_hdr = {"Cookie": set_cookies[0].split(";", 1)[0]}

        # 票据用后即销毁，重放必须被 401 拒绝
        st_replay, _, _ = _http_call(web_port, "POST", "/api/auth/ticket", body={"ticket": ticket})
        assert st_replay == 401

        st_status_init, _, status_init_body = _http_call(web_port, "GET", "/api/status", headers=cookie_hdr)
        assert st_status_init == 200
        init_status = json.loads(status_init_body)
        assert init_status["llm_configured"] is False
        assert init_status["execution_mode"] == "docker-sandbox"

        # 2) 新手误把代理地址填入 API Key：/api/models/setup 在落盘前直接返回 400 且零写入 models.dsl
        st_bad_key, _, bad_key_body = _http_call(
            web_port,
            "POST",
            "/api/models/setup",
            headers=cookie_hdr,
            body={"preset": "deepseek", "api_key": "http://host.docker.internal:7898"},
        )
        assert st_bad_key == 400
        assert "网址" in bad_key_body or "代理" in bad_key_body
        assert not (user_cfg_dir / "models.dsl").exists()
        assert not (user_cfg_dir / "models.json").exists()

        # 3) 填写真实可用 Key -> 非侵入 /api/models/test 通过 -> /api/models/setup 以 0600 落盘并热生效
        model_payload = {
            "preset": "deepseek",
            "api_key": secret_api_key,
            "base_url": mock_llm.base_url,
        }
        st_test_llm, _, test_llm_body = _http_call(
            web_port,
            "POST",
            "/api/models/test",
            headers=cookie_hdr,
            body=model_payload,
        )
        assert st_test_llm == 200 and secret_api_key not in test_llm_body
        test_llm_data = json.loads(test_llm_body)
        assert test_llm_data["ok"] is True and test_llm_data["model"] == "deepseek-chat"
        # 测试连通绝不提前写盘
        assert not (user_cfg_dir / "models.dsl").exists()

        st_setup_llm, _, setup_llm_body = _http_call(
            web_port,
            "POST",
            "/api/models/setup",
            headers=cookie_hdr,
            body=model_payload,
        )
        assert st_setup_llm == 200 and secret_api_key not in setup_llm_body
        setup_llm_data = json.loads(setup_llm_body)
        assert setup_llm_data["ok"] is True and setup_llm_data["status"]["llm_configured"] is True
        assert stat.S_IMODE(user_cfg_dir.stat().st_mode) == 0o700
        assert stat.S_IMODE((user_cfg_dir / "models.dsl").stat().st_mode) == 0o600
        assert stat.S_IMODE((user_cfg_dir / "models.json").stat().st_mode) == 0o600

        # 4) 一键自动识别私聊 Chat ID -> /api/telegram/setup 以 0600 落盘并热启 ProactiveRuntime
        st_detect, _, detect_body = _http_call(
            web_port,
            "POST",
            "/api/telegram/detect-chat-id",
            headers=cookie_hdr,
            body={"bot_token": secret_bot_token, "api_base": mock_tg.base_url},
        )
        assert st_detect == 200 and secret_bot_token not in detect_body
        detect_data = json.loads(detect_body)
        assert detect_data["ok"] is True and detect_data["chat_id"] == chat_id

        st_tg_setup, _, tg_setup_body = _http_call(
            web_port,
            "POST",
            "/api/telegram/setup",
            headers=cookie_hdr,
            body={
                "bot_token": secret_bot_token,
                "allowed_chat_id": detect_data["chat_id"],
                "api_base": mock_tg.base_url,
                "enabled": True,
                "poll_timeout": 1,
                "scheduler_interval": 60.0,
                "watch_interval": 3600.0,
            },
        )
        assert st_tg_setup == 200 and secret_bot_token not in tg_setup_body
        tg_setup_data = json.loads(tg_setup_body)
        assert tg_setup_data["ok"] is True
        assert tg_setup_data["telegram"]["state"] == "running"
        assert tg_setup_data["telegram"]["bot_username"] == "e2e_helper_bot"
        assert stat.S_IMODE((user_cfg_dir / "telegram.json").stat().st_mode) == 0o600

        # 5) 通过 Telegram 发送文档 numbers.csv -> 自动下载落盘至 uploads/ -> 沙箱 Python 处理 + edit_file + send_file 真实回传
        csv_bytes = b"10,20,30\n"
        mock_tg.add_file("doc-csv-001", "documents/numbers.csv", csv_bytes)
        mock_tg.push_update(
            {
                "update_id": 101,
                "message": {
                    "message_id": 2,
                    "chat": {"id": int(chat_id), "type": "private", "first_name": "Lin"},
                    "caption": "请处理 numbers.csv 并把汇总报告发回给我",
                    "document": {
                        "file_id": "doc-csv-001",
                        "file_name": "numbers.csv",
                        "mime_type": "text/csv",
                        "file_size": len(csv_bytes),
                    },
                },
            }
        )

        assert _wait_until(
            lambda: len(mock_tg.sent_documents) >= 1
            and any("processed_report.txt" in str(m.get("text") or "") for m in mock_tg.sent_messages),
            timeout=10.0,
        ), f"Telegram 附件处理闭环超时：docs={mock_tg.sent_documents}, msgs={mock_tg.sent_messages}"

        uploaded_files = list((app.memory.workspace_dir / "uploads").rglob("*_numbers.csv"))
        assert len(uploaded_files) == 1
        assert uploaded_files[0].read_bytes() == csv_bytes

        delivered = mock_tg.sent_documents[0]
        assert delivered["fields"]["chat_id"] == chat_id
        assert delivered["fields"]["caption"] == "数字汇总报告"
        doc_part = delivered["files"]["document"]
        assert doc_part["filename"] == "processed_report.txt"
        assert doc_part["content"] == b"STATUS: VERIFIED\nCOUNT: 3\nSUM: 60\n"

        # 6) 询问当前激活模型与运行模式 -> 触发真实 get_runtime_status -> 精准汇报且零明文凭据泄漏
        st_chat, _, chat_body = _http_call(
            web_port,
            "POST",
            "/api/chat",
            headers=cookie_hdr,
            body={"chat_id": "web-e2e", "message": "你现在用的是什么模型？当前是什么运行模式？"},
        )
        assert st_chat == 200
        assert secret_api_key not in chat_body
        assert secret_bot_token not in chat_body
        chat_data = json.loads(chat_body)
        reply_text = str(chat_data.get("reply") or "")
        assert "deepseek-chat" in reply_text
        assert "docker-sandbox" in reply_text

        assert len(mock_llm.observed_runtime_tool_outputs) == 1
        raw_rt = mock_llm.observed_runtime_tool_outputs[0]
        assert secret_api_key not in raw_rt and secret_bot_token not in raw_rt
        rt_json = json.loads(raw_rt)
        assert rt_json["execution_mode"] == "docker-sandbox"
        assert rt_json["active_model"]["model"] == "deepseek-chat"
        assert rt_json["proactive"]["state"] == "running"
        assert rt_json["proactive"]["bot_username"] == "e2e_helper_bot"

        # 核查全部发往 Telegram 的消息中同样零凭据泄漏，且全链路工具顺序无错
        all_tg_dump = json.dumps(mock_tg.sent_messages, ensure_ascii=False)
        assert secret_api_key not in all_tg_dump and secret_bot_token not in all_tg_dump
        assert mock_llm.errors == []
        assert mock_llm.scripted_tool_calls == ["run_command", "edit_file", "send_file", "get_runtime_status"]
    finally:
        # 7) 优雅关闭全部守护、HTTP 服务与应用资源
        proactive_runtime.close(timeout=5.0)
        web_server.shutdown()
        web_server.server_close()
        web_thread.join(timeout=3.0)
        app.close()
        mock_llm.close()
        mock_tg.close()

    # 验证所有后台守护线程与模拟服务线程全部干净退出，零泄漏
    assert proactive_runtime.status()["state"] != "running"
    assert _live_helper_threads() == []
    assert not web_thread.is_alive()
    assert not mock_llm._thread.is_alive()
    assert not mock_tg._thread.is_alive()
