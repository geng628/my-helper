"""模拟真实新手完整生命周期的离线端到端全异步数字孪生测试：零线程、零外网、全链路 HTTP/SSE/Cookie/沙箱/Telegram 闭环。"""
from __future__ import annotations

import asyncio
import contextlib
import json
import re
import shlex
import socket
import stat
import sys
import time
from collections.abc import AsyncIterator, Callable
from email.parser import BytesParser
from email.policy import default as email_default_policy
from pathlib import Path

import httpx
import pytest
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from personal_assistant.assistant.app import build_app
from personal_assistant.assistant.channels.telegram import TelegramChannel
from personal_assistant.assistant.channels.web import WebChannel, _EmbeddedUvicornServer
from personal_assistant.assistant.runtime import AssistantRuntime
from personal_assistant.assistant.web_auth import WebAuthStore
from personal_assistant.shared.primitives import REPO_ROOT

_UPLOAD_CSV_RE = re.compile(r"uploads/\d{4}-\d{2}-\d{2}/[0-9a-f]{8}_numbers\.csv")


# 异步有界等待条件成立（基于短周期异步让出，绝不阻塞事件循环）
async def _wait_until(predicate: Callable[[], bool], *, timeout: float = 8.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.02)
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


# 在同一单线程 asyncio 事件循环上托管本地回环 Starlette ASGI 服务（零线程）
class _LoopbackASGIHost:
    # 绑定 Starlette 应用并初始化套接字与 Uvicorn 句柄
    def __init__(self, asgi_app: Starlette, *, name: str) -> None:
        self._app = asgi_app
        self._name = name
        self._sock: socket.socket | None = None
        self._server: _EmbeddedUvicornServer | None = None
        self._task: asyncio.Task[None] | None = None
        self.port: int = 0

    # 启动回环 TCP 监听并等待 Uvicorn 完成就绪握手
    async def start(self) -> str:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        sock.listen(128)
        sock.setblocking(False)
        self._sock = sock
        self.port = int(sock.getsockname()[1])
        config = uvicorn.Config(
            app=self._app,
            host="127.0.0.1",
            port=self.port,
            lifespan="off",
            log_config=None,
            access_log=False,
            timeout_graceful_shutdown=1.0,
        )
        server = _EmbeddedUvicornServer(config)
        self._server = server
        self._task = asyncio.create_task(server.serve(sockets=[sock]), name=f"e2e-asgi-{self._name}")
        await asyncio.wait_for(server.started_event.wait(), timeout=5.0)
        return f"http://127.0.0.1:{self.port}"

    # 幂等关闭回环 Uvicorn 服务并回收监听套接字
    async def aclose(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._task is not None:
            try:
                await asyncio.wait_for(self._task, timeout=3.0)
            except TimeoutError:
                if self._server is not None:
                    self._server.force_exit = True
                self._task.cancel()
                with contextlib.suppress(BaseException):
                    await self._task
        self._server = None
        self._task = None
        if self._sock is not None:
            with contextlib.suppress(OSError):
                self._sock.close()
            self._sock = None


# 确定性离线纯异步 OpenAI SSE 回环模拟服务：驱动 run_command / edit_file / send_file / get_runtime_status
class _LoopbackOpenAIServer:
    # 构建 Starlette 路由并准备脚本化观测状态
    def __init__(self, expected_api_key: str) -> None:
        self.expected_api_key = expected_api_key
        self.requests: list[dict[str, object]] = []
        self.observed_runtime_tool_outputs: list[str] = []
        self.scripted_tool_calls: list[str] = []
        self.errors: list[str] = []
        self.base_url: str = ""
        asgi = Starlette(routes=[Route("/v1/chat/completions", self._handle_completions, methods=["POST"])])
        self._host = _LoopbackASGIHost(asgi, name="mock-llm")

    # 启动回环 OpenAI 模拟服务并返回 /v1 基地址
    async def start(self) -> str:
        origin = await self._host.start()
        self.base_url = f"{origin}/v1"
        return self.base_url

    # 校验 Bearer 鉴权并根据上下文消息返回确定性 OpenAI SSE 流响应
    async def _handle_completions(self, request: Request) -> Response:
        auth = request.headers.get("authorization", "")
        if auth != f"Bearer {self.expected_api_key}":
            return JSONResponse({"error": {"message": "Unauthorized"}}, status_code=401)
        raw = await request.body()
        req = json.loads(raw.decode("utf-8") or "{}")
        self.requests.append(req)
        messages = req.get("messages") or []
        tools = req.get("tools") or []
        frames = self._script_response(messages, tools)
        chunks = [f"data: {json.dumps(frame, ensure_ascii=False)}\n\n" for frame in frames]
        chunks.append("data: [DONE]\n\n")
        return Response(
            content="".join(chunks).encode("utf-8"),
            status_code=200,
            media_type="text/event-stream; charset=utf-8",
        )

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
                self.scripted_tool_calls.append("run_command")
                return self._tool_call_frames("call_run_py", "run_command", {"command": cmd})
            if len(turn_tools) == 1:
                run_out = str(turn_tools[0].get("content") or "")
                if "退出码：0" not in run_out or "computed_sum=60" not in run_out:
                    self.errors.append(f"run_command 异常：{run_out}")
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
                    self.errors.append(f"edit_file 异常：{edit_out}")
                self.scripted_tool_calls.append("send_file")
                return self._tool_call_frames(
                    "call_send_report",
                    "send_file",
                    {"path": "processed_report.txt", "caption": "数字汇总报告"},
                )
            send_out = str(turn_tools[2].get("content") or "")
            if "已加入本轮待发文件队列" not in send_out or "processed_report.txt" not in send_out:
                self.errors.append(f"send_file 异常：{send_out}")
            return self._text_frames("已用沙箱 Python 处理 numbers.csv（合计 60），修订并回传 processed_report.txt。")

        # 3) 运行态自省问答：调用真实 get_runtime_status 并如实播报激活模型与运行模式
        if "什么模型" in last_user_text or "运行模式" in last_user_text:
            if len(turn_tools) == 0:
                self.scripted_tool_calls.append("get_runtime_status")
                return self._tool_call_frames("call_status", "get_runtime_status", {})
            raw_status = str(turn_tools[0].get("content") or "")
            self.observed_runtime_tool_outputs.append(raw_status)
            parsed = json.loads(raw_status)
            active_model = parsed.get("active_model") or {}
            model_name = active_model.get("model") if isinstance(active_model, dict) else "unknown"
            exec_mode = parsed.get("execution_mode") or "unknown"
            return self._text_frames(f"当前激活模型为 {model_name}，运行模式为 {exec_mode}。")

        return self._text_frames("收到。")

    # 关闭模拟 OpenAI HTTP 服务
    async def aclose(self) -> None:
        await self._host.aclose()


# 确定性离线纯异步回环 Telegram Bot API 模拟服务：完整支持 getMe/getUpdates/getFile/下载/sendMessage/sendDocument
class _LoopbackTelegramServer:
    # 构建纯异步 Starlette Telegram 模拟服务并初始化更新事件通知
    def __init__(self, expected_token: str) -> None:
        self.expected_token = expected_token
        self.updates: list[dict[str, object]] = []
        self.files_by_id: dict[str, dict[str, object]] = {}
        self.file_bytes_by_path: dict[str, bytes] = {}
        self.sent_messages: list[dict[str, object]] = []
        self.sent_documents: list[dict[str, object]] = []
        self._closed = False
        self._notify_event = asyncio.Event()
        self.base_url: str = ""
        asgi = Starlette(
            routes=[
                Route("/file/bot{token}/{file_path:path}", self._handle_file_download, methods=["GET"]),
                Route("/bot{token}/{method}", self._handle_api, methods=["POST"]),
            ]
        )
        self._host = _LoopbackASGIHost(asgi, name="mock-tg")

    # 启动回环 Telegram 模拟服务并返回基地址
    async def start(self) -> str:
        self.base_url = await self._host.start()
        return self.base_url

    # 处理 Telegram 文件下载 GET /file/bot<token>/<file_path>
    async def _handle_file_download(self, request: Request) -> Response:
        if request.path_params.get("token") != self.expected_token:
            return JSONResponse({"ok": False, "description": "Unauthorized"}, status_code=401)
        rel = str(request.path_params.get("file_path") or "")
        data = self.file_bytes_by_path.get(rel)
        if data is None:
            return JSONResponse({"ok": False, "description": "File not found"}, status_code=404)
        return Response(content=data, status_code=200, media_type="application/octet-stream")

    # 处理 Telegram Bot API POST 请求（getMe/getUpdates/getFile/sendMessage/sendDocument/sendChatAction）
    async def _handle_api(self, request: Request) -> Response:
        if request.path_params.get("token") != self.expected_token:
            return JSONResponse({"ok": False, "description": "Unauthorized"}, status_code=401)
        method = str(request.path_params.get("method") or "")
        raw = await request.body()
        ct = request.headers.get("content-type", "")

        if ct.lower().startswith("multipart/form-data"):
            fields, files = _parse_multipart(ct, raw)
            if method == "sendDocument":
                self.sent_documents.append({"fields": fields, "files": files})
                return JSONResponse({"ok": True, "result": {"message_id": len(self.sent_documents)}})
            return JSONResponse({"ok": False, "description": f"Unknown multipart method {method}"}, status_code=404)

        payload = json.loads(raw.decode("utf-8") or "{}")
        if method == "getMe":
            return JSONResponse(
                {
                    "ok": True,
                    "result": {
                        "id": 424242,
                        "is_bot": True,
                        "username": "e2e_helper_bot",
                        "first_name": "E2E Helper",
                    },
                }
            )

        if method == "getUpdates":
            raw_offset = payload.get("offset")
            offset = int(raw_offset) if isinstance(raw_offset, int) else 0
            raw_timeout = payload.get("timeout")
            wait_sec = min(float(raw_timeout), 0.25) if isinstance(raw_timeout, (int, float)) and raw_timeout > 0 else 0.0
            deadline = time.monotonic() + wait_sec
            while True:
                matched = [u for u in self.updates if int(str(u["update_id"])) >= offset]
                if matched or self._closed or wait_sec <= 0.0:
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                self._notify_event.clear()
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._notify_event.wait(), timeout=remaining)
            return JSONResponse({"ok": True, "result": matched})

        if method == "getFile":
            fid = str(payload.get("file_id") or "")
            info = self.files_by_id.get(fid)
            if info is None:
                return JSONResponse({"ok": False, "description": "Bad file_id"}, status_code=400)
            return JSONResponse({"ok": True, "result": info})

        if method == "sendMessage":
            self.sent_messages.append(payload)
            return JSONResponse({"ok": True, "result": {"message_id": len(self.sent_messages)}})

        if method == "sendChatAction":
            return JSONResponse({"ok": True, "result": True})

        return JSONResponse({"ok": False, "description": f"Unknown method {method}"}, status_code=404)

    # 向模拟队列注入新 Telegram Update 并立即唤醒异步长轮询协程
    def push_update(self, update: dict[str, object]) -> None:
        self.updates.append(update)
        self._notify_event.set()

    # 注册可被 getFile 与 /file/bot<token>/ 下载的虚拟附件内容
    def add_file(self, file_id: str, remote_path: str, content: bytes) -> None:
        self.files_by_id[file_id] = {
            "file_id": file_id,
            "file_path": remote_path,
            "file_size": len(content),
        }
        self.file_bytes_by_path[remote_path] = content

    # 唤醒等待中的长轮询并优雅关闭本地 Telegram 模拟服务
    async def aclose(self) -> None:
        self._closed = True
        self._notify_event.set()
        await self._host.aclose()


# 完整模拟新手零配置启动 -> 鉴权登录 -> 防误填拒写 -> 模型连通与热重载 -> 自动识别 Chat ID 与热启 TelegramChannel -> 附件沙箱处理回传 -> 脱敏自省 -> 零任务泄漏停机
async def test_complete_new_user_journey_e2e_offline(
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
    await mock_llm.start()
    await mock_tg.start()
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
    app = await build_app(
        data_root=data_root,
        config_root=REPO_ROOT / "config",
        user_config_dir=user_cfg_dir,
        project_root=REPO_ROOT,
        auto_consolidate=False,
        auto_compact=False,
    )
    auth_store = WebAuthStore(app.data_root)
    runtime = AssistantRuntime(
        app,
        scheduler_interval=60.0,
        watch_interval=3600.0,
        start_scheduler=True,
        start_watchman=False,
    )
    web_channel = WebChannel(
        runtime,
        host="127.0.0.1",
        port=0,
        auth_store=auth_store,
        proactive_enabled=True,
    )
    tg_channel = TelegramChannel.from_app(app)
    runtime.register_channel(web_channel)
    runtime.register_channel(tg_channel)

    try:
        await runtime.start()
        web_port = web_channel.bound_port
        async with httpx.AsyncClient(base_url=web_channel.base_url, trust_env=False, timeout=15.0) as client:
            # 1) 未登录拦截（/api/status 与 /api/chat 均返回 401）；兑换 10 分钟 #t= 登录票据换取 HttpOnly Cookie 并拦截重放
            assert (await client.get("/api/status")).status_code == 401
            assert (await client.post("/api/chat", json={"message": "hello"})).status_code == 401

            login_url = auth_store.build_login_url(f"http://127.0.0.1:{web_port}")
            assert f"http://127.0.0.1:{web_port}/#t=" in login_url
            ticket = login_url.split("#t=", 1)[1]

            r_redeem = await client.post("/api/auth/ticket", json={"ticket": ticket})
            assert r_redeem.status_code == 200 and r_redeem.json() == {"ok": True}
            set_cookies = r_redeem.headers.get_list("set-cookie")
            assert len(set_cookies) == 1
            assert "HttpOnly" in set_cookies[0] and "SameSite=Lax" in set_cookies[0]
            cookie_hdr = {"Cookie": set_cookies[0].split(";", 1)[0]}

            # 票据用后即销毁，重放必须被 401 拒绝
            r_replay = await client.post("/api/auth/ticket", json={"ticket": ticket})
            assert r_replay.status_code == 401

            r_status_init = await client.get("/api/status", headers=cookie_hdr)
            assert r_status_init.status_code == 200
            init_status = r_status_init.json()
            assert init_status["llm_configured"] is False
            assert init_status["execution_mode"] == "docker-sandbox"

            # 2) 新手误把代理地址填入 API Key：/api/models/setup 在落盘前直接返回 400 且零写入 models.dsl
            r_bad_key = await client.post(
                "/api/models/setup",
                headers=cookie_hdr,
                json={"preset": "deepseek", "api_key": "http://host.docker.internal:7898"},
            )
            assert r_bad_key.status_code == 400
            assert "网址" in r_bad_key.text or "代理" in r_bad_key.text
            assert not (user_cfg_dir / "models.dsl").exists()
            assert not (user_cfg_dir / "models.json").exists()

            # 3) 填写真实可用 Key -> 非侵入 /api/models/test 通过 -> /api/models/setup 以 0600 落盘并热生效
            model_payload = {
                "preset": "deepseek",
                "api_key": secret_api_key,
                "base_url": mock_llm.base_url,
            }
            r_test_llm = await client.post("/api/models/test", headers=cookie_hdr, json=model_payload)
            assert r_test_llm.status_code == 200 and secret_api_key not in r_test_llm.text
            test_llm_data = r_test_llm.json()
            assert test_llm_data["ok"] is True and test_llm_data["model"] == "deepseek-chat"
            # 测试连通绝不提前写盘
            assert not (user_cfg_dir / "models.dsl").exists()

            r_setup_llm = await client.post("/api/models/setup", headers=cookie_hdr, json=model_payload)
            assert r_setup_llm.status_code == 200 and secret_api_key not in r_setup_llm.text
            setup_llm_data = r_setup_llm.json()
            assert setup_llm_data["ok"] is True and setup_llm_data["status"]["llm_configured"] is True
            assert stat.S_IMODE(user_cfg_dir.stat().st_mode) == 0o700
            assert stat.S_IMODE((user_cfg_dir / "models.dsl").stat().st_mode) == 0o600
            assert stat.S_IMODE((user_cfg_dir / "models.json").stat().st_mode) == 0o600

            # 4) 一键自动识别私聊 Chat ID -> /api/telegram/setup 以 0600 落盘并热启真实 TelegramChannel
            r_detect = await client.post(
                "/api/telegram/detect-chat-id",
                headers=cookie_hdr,
                json={"bot_token": secret_bot_token, "api_base": mock_tg.base_url},
            )
            assert r_detect.status_code == 200 and secret_bot_token not in r_detect.text
            detect_data = r_detect.json()
            assert detect_data["ok"] is True and detect_data["chat_id"] == chat_id

            r_tg_setup = await client.post(
                "/api/telegram/setup",
                headers=cookie_hdr,
                json={
                    "bot_token": secret_bot_token,
                    "allowed_chat_id": detect_data["chat_id"],
                    "api_base": mock_tg.base_url,
                    "enabled": True,
                    "poll_timeout": 1,
                    "scheduler_interval": 60.0,
                    "watch_interval": 3600.0,
                },
            )
            assert r_tg_setup.status_code == 200 and secret_bot_token not in r_tg_setup.text
            tg_setup_data = r_tg_setup.json()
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

            assert await _wait_until(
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
            r_chat = await client.post(
                "/api/chat",
                headers=cookie_hdr,
                json={"chat_id": "web-e2e", "message": "你现在用的是什么模型？当前是什么运行模式？"},
            )
            assert r_chat.status_code == 200
            assert secret_api_key not in r_chat.text
            assert secret_bot_token not in r_chat.text
            chat_data = r_chat.json()
            reply_text = str(chat_data.get("reply") or "")
            assert "deepseek-chat" in reply_text
            assert "docker-sandbox" in reply_text

            assert len(mock_llm.observed_runtime_tool_outputs) == 1
            raw_rt = mock_llm.observed_runtime_tool_outputs[0]
            assert secret_api_key not in raw_rt and secret_bot_token not in raw_rt
            rt_json = json.loads(raw_rt)
            assert rt_json["execution_mode"] == "docker-sandbox"
            assert rt_json["active_model"]["model"] == "deepseek-chat"
            assert rt_json["channels"]["telegram"]["state"] == "running"
            assert rt_json["channels"]["telegram"]["bot_username"] == "e2e_helper_bot"

            # 核查全部发往 Telegram 的消息中同样零凭据泄漏，且全链路工具顺序无错
            all_tg_dump = json.dumps(mock_tg.sent_messages, ensure_ascii=False)
            assert secret_api_key not in all_tg_dump and secret_bot_token not in all_tg_dump
            assert mock_llm.errors == []
            assert mock_llm.scripted_tool_calls == ["run_command", "edit_file", "send_file", "get_runtime_status"]
    finally:
        # 7) 优雅关闭全部通道、运行时、模拟服务与底层异步资源
        await runtime.aclose(timeout=5.0)
        await mock_llm.aclose()
        await mock_tg.aclose()

    # 验证所有后台协程与通道全部干净退出，零悬挂任务泄漏
    assert tg_channel.status_snapshot()["state"] != "running"
    current_task = asyncio.current_task()
    dangling = [t for t in asyncio.all_tasks() if t is not current_task and not t.done()]
    assert dangling == [], f"停机后发现未清理的悬挂异步任务：{dangling}"
