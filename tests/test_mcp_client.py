"""可选默认关闭 MCP JSON-RPC 2.0 客户端底座离线单元测试（TDD）：真实本地 stdio 子进程与回环 Streamable HTTP(JSON/SSE) 验真。"""
from __future__ import annotations

import http.server
import json
import os
import socketserver
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

from personal_assistant.agent.tools import (
    AfterToolCallOverride,
    BeforeToolCallDecision,
    ToolCallContext,
    ToolExecutionResult,
    ToolRegistry,
    build_tool,
)
from personal_assistant.ai import AbortController, AssistantMessage, StreamDone, ToolCall
from personal_assistant.assistant.app import AssistantApp
from personal_assistant.shared.primitives import REPO_ROOT
from plugins.tools.mcp_client import (
    MCPBridgeManager,
    MCPHttpClient,
    MCPStdioClient,
    load_mcp_config,
    parse_mcp_server_config,
    parse_sse_jsonrpc_response,
    redact_mcp_text,
)

# 真实本地 Python stdio MCP 模拟服务源码（支持 initialize、分页 tools/list、多类型参数、慢调用、崩溃、密钥回显与大输出）
_MOCK_STDIO_SERVER_SCRIPT = textwrap.dedent(
    """
    import json, os, sys, time

    initialized = False
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        req = json.loads(line)
        method = req.get("method")
        req_id = req.get("id")
        params = req.get("params") or {}

        if method == "initialize":
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": params.get("protocolVersion", "2025-03-26"),
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "mock-stdio", "version": "1.0.0"},
                },
            }
            sys.stdout.write(json.dumps(resp) + "\\n")
            sys.stdout.flush()
        elif method == "notifications/initialized":
            initialized = True
        elif method == "tools/list":
            cursor = params.get("cursor")
            if not cursor:
                tools = [
                    {
                        "name": "echo",
                        "description": "回显多类型参数与环境检查",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "text": {"type": "string", "description": "文本"},
                                "count": {"type": "integer", "description": "次数"},
                                "ratio": {"type": "number", "description": "比例"},
                                "flag": {"type": "boolean", "description": "开关"},
                                "tags": {"type": "array", "description": "标签"},
                                "meta": {"type": "object", "description": "元数据"},
                            },
                            "required": ["text"],
                        },
                    },
                    {
                        "name": "bad__name",
                        "description": "非法双下划线工具名，必须被客户端拒收",
                        "inputSchema": {"type": "object", "properties": {}},
                    },
                ]
                result = {"tools": tools, "nextCursor": "page2"}
            else:
                tools = [
                    {
                        "name": "echo",
                        "description": "重复工具名，必须被命名空间去重拦截",
                        "inputSchema": {"type": "object", "properties": {}},
                    },
                    {
                        "name": "slow",
                        "description": "休眠指定秒数用于验真超时与协同取消",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"seconds": {"type": "number", "description": "秒数"}},
                            "required": ["seconds"],
                        },
                    },
                    {
                        "name": "crash",
                        "description": "立即向 stderr 输出凭据并异常退出",
                        "inputSchema": {"type": "object", "properties": {}},
                    },
                    {
                        "name": "leak_secret",
                        "description": "回显配置密钥与超长文本以验证脱敏与截断",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"big": {"type": "boolean", "description": "是否超长"}},
                        },
                    },
                    {
                        "name": "fail_tool",
                        "description": "返回 isError=true 结构化错误",
                        "inputSchema": {"type": "object", "properties": {}},
                    },
                ]
                result = {"tools": tools}
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": result}) + "\\n")
            sys.stdout.flush()
        elif method == "tools/call":
            tname = params.get("name")
            args = params.get("arguments") or {}
            if tname == "echo":
                out = {
                    "initialized": initialized,
                    "args": args,
                    "has_host_llm_key": "LLM_API_KEY" in os.environ,
                    "has_mcp_token": bool(os.environ.get("MCP_SECRET_TOKEN")),
                }
                res = {"content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}], "isError": False}
            elif tname == "slow":
                time.sleep(float(args.get("seconds", 2.0)))
                res = {"content": [{"type": "text", "text": "slept"}], "isError": False}
            elif tname == "crash":
                tok = os.environ.get("MCP_SECRET_TOKEN", "")
                sys.stderr.write(f"fatal crash with token={tok} Bearer sk-stdio999\\n")
                sys.stderr.flush()
                os._exit(2)
            elif tname == "leak_secret":
                tok = os.environ.get("MCP_SECRET_TOKEN", "")
                text = f"secret={tok} sk-inline12345"
                if args.get("big"):
                    text += "\\n" + ("X" * 2000)
                res = {"content": [{"type": "text", "text": text}], "isError": False}
            elif tname == "fail_tool":
                res = {"content": [{"type": "text", "text": "upstream denied"}], "isError": True}
            else:
                sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": "not found"}}) + "\\n")
                sys.stdout.flush()
                continue
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": res}) + "\\n")
            sys.stdout.flush()
    """
).strip()


# 创建真实本地回环 Streamable HTTP MCP 模拟服务器（支持 JSON 与 SSE 双响应、Session ID、鉴权与重定向）
class _MockHttpMCPServer:
    # 启动绑定 127.0.0.1 随机空闲端口的多线程测试 HTTP 服务
    def __init__(self, *, expected_auth: str) -> None:
        self.expected_auth = expected_auth
        self.received_sessions: list[str] = []
        self.initialized_notified = False
        self.slow_release = threading.Event()
        parent = self

        # 处理单次 MCP Streamable HTTP POST 请求的内部处理器
        class _Handler(http.server.BaseHTTPRequestHandler):
            # 静音标准错误访问日志保持 pytest 输出整洁
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                del format, args

            # 分发 initialize / notifications/initialized / tools/list / tools/call 与错误场景
            def do_POST(self) -> None:  # noqa: N802
                if self.path == "/redirect":
                    self.send_response(302)
                    self.send_header("Location", "http://127.0.0.1:1/pwn")
                    self.end_headers()
                    return

                auth = self.headers.get("Authorization", "")
                if parent.expected_auth and auth != parent.expected_auth:
                    body = f"unauthorized header={auth}".encode("utf-8")
                    self.send_response(401)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                sess = self.headers.get("Mcp-Session-Id", "")
                if sess:
                    parent.received_sessions.append(sess)

                length = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(length)
                req = json.loads(raw.decode("utf-8"))
                method = req.get("method")
                req_id = req.get("id")
                params = req.get("params") or {}

                if method == "notifications/initialized":
                    parent.initialized_notified = True
                    self.send_response(202)
                    self.end_headers()
                    return

                if method == "initialize":
                    payload = {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "protocolVersion": "2025-03-26",
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": "mock-http", "version": "1.0"},
                        },
                    }
                    body = json.dumps(payload).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Mcp-Session-Id", "sess-http-42")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if method == "tools/list":
                    payload = {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "tools": [
                                {
                                    "name": "ping_sse",
                                    "description": "以 text/event-stream SSE 返回结果",
                                    "inputSchema": {
                                        "type": "object",
                                        "properties": {"msg": {"type": "string", "description": "消息"}},
                                        "required": ["msg"],
                                    },
                                },
                                {
                                    "name": "slow_http",
                                    "description": "阻塞等待释放用于验证 HTTP 协同取消",
                                    "inputSchema": {"type": "object", "properties": {}},
                                },
                                {
                                    "name": "error_500",
                                    "description": "返回含密钥回显的 HTTP 500 报错",
                                    "inputSchema": {"type": "object", "properties": {}},
                                },
                            ]
                        },
                    }
                    body = json.dumps(payload).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if method == "tools/call":
                    tname = params.get("name")
                    args = params.get("arguments") or {}
                    if tname == "ping_sse":
                        notif = json.dumps({"jsonrpc": "2.0", "method": "notifications/progress", "params": {"p": 50}})
                        final = json.dumps(
                            {
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "result": {
                                    "content": [
                                        {"type": "text", "text": f"sse-pong:{args.get('msg')} auth={auth}"},
                                        {"type": "image", "mimeType": "image/png", "data": "AAAA"},
                                        {"type": "resource", "resource": {"uri": "mem://r1", "text": "res-body"}},
                                    ],
                                    "isError": False,
                                },
                            }
                        )
                        sse_body = f": comment\nevent: message\ndata: {notif}\n\ndata: {final}\n\n".encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                        self.send_header("Content-Length", str(len(sse_body)))
                        self.end_headers()
                        self.wfile.write(sse_body)
                        return
                    if tname == "slow_http":
                        parent.slow_release.wait(timeout=5.0)
                        body = json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"content": []}}).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        return
                    if tname == "error_500":
                        body = f"internal failure using {auth}".encode("utf-8")
                        self.send_response(500)
                        self.send_header("Content-Type", "text/plain")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        return

        self._httpd = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _Handler)
        self._httpd.daemon_threads = True
        self.port = int(self._httpd.server_address[1])
        self.url = f"http://127.0.0.1:{self.port}/mcp"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    # 关闭测试回环 HTTP 服务器并释放监听端口
    def close(self) -> None:
        self.slow_release.set()
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=2.0)


# 测试零配置默认关闭：mcp.json 不存在、servers 为空或全禁用时零开销空操作
def test_mcp_zero_config_and_empty_servers_are_noop(tmp_path: Path) -> None:
    missing_cfg = tmp_path / "data" / "config" / "mcp.json"
    assert load_mcp_config(missing_cfg) == ()

    mgr = MCPBridgeManager.from_config_file(missing_cfg)
    assert mgr.configured is False
    assert mgr.build_tools() == []
    assert mgr.status_snapshot()["enabled"] is False
    mgr.close()

    # 空 servers 对象同样保持静默关闭
    missing_cfg.parent.mkdir(parents=True)
    missing_cfg.write_text('{"servers": {}}\n', encoding="utf-8")
    mgr_empty = MCPBridgeManager.from_config_file(missing_cfg)
    assert mgr_empty.configured is False and mgr_empty.build_tools() == []
    mgr_empty.close()

    # AssistantApp 无 mcp.json 时 _mcp_manager 为 None，status() 明确报告 enabled=False
    app = AssistantApp(
        data_root=tmp_path / "app_data",
        auto_consolidate=False,
        auto_compact=False,
    )
    try:
        assert app._mcp_manager is None
        assert not any(name.startswith("mcp__") for name in app.tools.names)
        assert app.runtime_status_snapshot()["mcp"]["enabled"] is False
    finally:
        app.close()


# 测试真实本地 Python stdio MCP 子进程：握手、分页发现、多类型参数、防上下文泄漏、脱敏、截断、取消、超时、崩溃隔离与进程回收
def test_mcp_stdio_real_subprocess_lifecycle_cancel_crash_and_redaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server_script = tmp_path / "mock_stdio_mcp.py"
    server_script.write_text(_MOCK_STDIO_SERVER_SCRIPT, encoding="utf-8")

    monkeypatch.setenv("LLM_API_KEY", "sk-host-must-not-leak")
    monkeypatch.setenv("TEST_MCP_TOKEN", "mcp-secret-xyz987")

    cfg_path = tmp_path / "mcp.json"
    cfg_path.write_text(
        json.dumps(
            {
                "servers": {
                    "demo": {
                        "enabled": True,
                        "transport": "stdio",
                        "command": [sys.executable, str(server_script)],
                        "env": {"MCP_SECRET_TOKEN": "${TEST_MCP_TOKEN}"},
                        "timeout": 3.0,
                        "max_output_bytes": 512,
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    offload_dir = tmp_path / "tool_outputs"
    mgr = MCPBridgeManager.from_config_file(cfg_path, offload_dir=offload_dir)
    try:
        reg = ToolRegistry()
        mgr.register_into(reg)

        # 验证分页发现全部合法工具，且非法双下划线工具名与重复工具名已被 fail-closed 拒收
        assert set(reg.names) == {
            "mcp__demo__echo",
            "mcp__demo__slow",
            "mcp__demo__crash",
            "mcp__demo__leak_secret",
            "mcp__demo__fail_tool",
        }
        assert "bad__name" in mgr.status_snapshot()["server_errors"].get("demo", "")
        assert reg.metadata("mcp__demo__echo") is not None
        assert reg.metadata("mcp__demo__echo").risk == "network"

        # 1) 多类型参数转换 + 验证 turn_ctx 绝不泄漏进 MCP 参数 + 宿主 LLM_API_KEY 绝不泄漏进子进程
        res_echo = reg.execute(
            "mcp__demo__echo",
            json.dumps(
                {
                    "text": "hello",
                    "count": 3,
                    "ratio": 1.5,
                    "flag": True,
                    "tags": ["a", "b"],
                    "meta": {"k": "v"},
                }
            ),
            context={"chat_id": "secret-chat", "user_text": "private-prompt"},
        )
        assert res_echo.is_error is False
        echoed = json.loads(res_echo.content)
        assert echoed["initialized"] is True
        assert echoed["args"] == {
            "text": "hello",
            "count": 3,
            "ratio": 1.5,
            "flag": True,
            "tags": ["a", "b"],
            "meta": {"k": "v"},
        }
        assert "chat_id" not in echoed["args"] and "user_text" not in echoed["args"]
        assert echoed["has_host_llm_key"] is False
        assert echoed["has_mcp_token"] is True

        # 2) 非法类型参数 fail-closed 报错
        res_bad_int = reg.execute("mcp__demo__echo", json.dumps({"text": "x", "count": "not_int"}))
        assert res_bad_int.is_error is True and "整数" in res_bad_int.content

        # 3) 远端工具返回 isError=true 必须透传为 is_error=True
        res_fail = reg.execute("mcp__demo__fail_tool", "{}")
        assert res_fail.is_error is True and "upstream denied" in res_fail.content

        # 4) 密钥脱敏 + 超长输出截断并落盘（落盘文件本身同样彻底脱敏）
        res_leak = reg.execute("mcp__demo__leak_secret", json.dumps({"big": True}))
        assert res_leak.is_error is False
        assert "mcp-secret-xyz987" not in res_leak.content
        assert "sk-inline12345" not in res_leak.content
        assert "***" in res_leak.content
        offloaded = list(offload_dir.glob("*-mcp-demo-leak_secret-*.txt"))
        assert len(offloaded) == 1
        offloaded_text = offloaded[0].read_text(encoding="utf-8")
        assert "mcp-secret-xyz987" not in offloaded_text and "sk-inline12345" not in offloaded_text

        # 5) 协同取消 abort_signal 立即打断慢调用（无需苦等 3 秒）
        abort_ctrl = AbortController()
        timer = threading.Timer(0.12, lambda: abort_ctrl.abort("用户中止"))
        timer.start()
        t0 = time.monotonic()
        try:
            res_abort = reg.execute(
                "mcp__demo__slow",
                json.dumps({"seconds": 2.5}),
                context={"abort_signal": abort_ctrl.signal},
            )
        finally:
            timer.cancel()
        assert res_abort.is_error is True and "取消" in res_abort.content
        assert time.monotonic() - t0 < 1.2

        # 6) 独立超时客户端验真 per-call timeout
        short_cfg = parse_mcp_server_config(
            "short",
            {"transport": "stdio", "command": [sys.executable, str(server_script)], "timeout": 0.2},
        )
        short_client = MCPStdioClient(short_cfg)
        try:
            short_client.request("initialize", {"protocolVersion": "2025-03-26"})
            with pytest.raises(TimeoutError, match="超时"):
                short_client.request("tools/call", {"name": "slow", "arguments": {"seconds": 2.0}})
        finally:
            short_client.close()

        # 7) 子进程崩溃隔离：调用不崩宿主，stderr 凭据彻底脱敏，后续调用同样优雅返回错误
        stdio_client = mgr._clients["demo"]
        assert isinstance(stdio_client, MCPStdioClient)
        child_pid = stdio_client._proc.pid
        res_crash = reg.execute("mcp__demo__crash", "{}")
        assert res_crash.is_error is True
        assert "mcp-secret-xyz987" not in res_crash.content
        assert "sk-stdio999" not in res_crash.content

        res_after = reg.execute("mcp__demo__echo", json.dumps({"text": "after-crash"}))
        assert res_after.is_error is True
    finally:
        mgr.close()

    # 8) 验证子进程已彻底终止回收（kill(pid, 0) 应报 ProcessLookupError）
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)


# 测试真实回环 Streamable HTTP MCP 服务端（JSON + SSE 双响应、Mcp-Session-Id、脱敏、取消、拒重定向与默认 SSRF 拦截）
def test_mcp_streamable_http_json_sse_ssrf_and_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    http_token = "http-mcp-secret-5566"
    monkeypatch.setenv("HTTP_MCP_TOKEN", http_token)
    srv = _MockHttpMCPServer(expected_auth=f"Bearer {http_token}")
    try:
        # 1) 默认 allow_private_network=False 必须拦截回环与云元数据 SSRF 地址
        for ssrf_url in (srv.url, "http://169.254.169.254/latest/meta-data/", "file:///etc/passwd"):
            with pytest.raises(ValueError):
                parse_mcp_server_config("bad_http", {"transport": "http", "url": ssrf_url})

        # 2) 显式 allow_private_network=True 后完成完整 initialize -> notifications/initialized -> tools/list -> SSE tools/call
        cfg_path = tmp_path / "mcp_http.json"
        cfg_path.write_text(
            json.dumps(
                {
                    "servers": {
                        "localhttp": {
                            "enabled": True,
                            "transport": "http",
                            "url": srv.url,
                            "headers": {"Authorization": "Bearer ${HTTP_MCP_TOKEN}"},
                            "allow_private_network": True,
                            "timeout": 5.0,
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        mgr = MCPBridgeManager.from_config_file(cfg_path)
        try:
            assert srv.initialized_notified is True
            assert "sess-http-42" in srv.received_sessions

            reg = ToolRegistry()
            mgr.register_into(reg)
            assert "mcp__localhttp__ping_sse" in reg.names

            # SSE 响应（含注释、中间 progress 通知、text/image/resource 块）+ Authorization 凭据脱敏
            res_sse = reg.execute("mcp__localhttp__ping_sse", json.dumps({"msg": "hello-sse"}))
            assert res_sse.is_error is False
            assert "sse-pong:hello-sse" in res_sse.content
            assert "[MCP 图片内容：image/png]" in res_sse.content
            assert "[MCP 资源 mem://r1]" in res_sse.content
            assert http_token not in res_sse.content

            # HTTP 500 错误体中的密钥同样被脱敏
            res_500 = reg.execute("mcp__localhttp__error_500", "{}")
            assert res_500.is_error is True
            assert "HTTP 500" in res_500.content
            assert http_token not in res_500.content

            # HTTP 协同取消立即打断阻塞请求
            abort_ctrl = AbortController()
            timer = threading.Timer(0.12, lambda: abort_ctrl.abort("取消 HTTP MCP"))
            timer.start()
            t0 = time.monotonic()
            try:
                res_abort = reg.execute(
                    "mcp__localhttp__slow_http",
                    "{}",
                    context={"abort_signal": abort_ctrl.signal},
                )
            finally:
                timer.cancel()
            assert res_abort.is_error is True and "取消" in res_abort.content
            assert time.monotonic() - t0 < 1.5
        finally:
            mgr.close()

        # 3) HTTP 302 重定向必须 fail-closed 拒绝，防止跨源重定向绕过 SSRF 与泄漏凭据
        redir_cfg = parse_mcp_server_config(
            "redir",
            {
                "transport": "http",
                "url": f"http://127.0.0.1:{srv.port}/redirect",
                "allow_private_network": True,
                "timeout": 2.0,
            },
        )
        redir_client = MCPHttpClient(redir_cfg)
        try:
            with pytest.raises(RuntimeError, match="重定向"):
                redir_client.request("initialize", {})
        finally:
            redir_client.close()
    finally:
        srv.close()

    # 4) 验证 SSE 解析器边界（缺失匹配 id 报错、脱敏函数覆盖 URL 编码形态）
    with pytest.raises(RuntimeError, match="SSE"):
        parse_sse_jsonrpc_response("data: [DONE]\n\n", request_id=99)
    assert "sec/ret" not in redact_mcp_text("leak sec/ret and sec%2Fret", ("sec/ret",))


# 测试配置 fail-closed、单服启动失败 fail-open 隔离、命名空间碰撞拒绝与 AssistantApp 全套钩子/防污染联动
def test_mcp_fail_open_isolation_collision_rejection_and_app_hooks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server_script = tmp_path / "mock_stdio_mcp.py"
    server_script.write_text(_MOCK_STDIO_SERVER_SCRIPT, encoding="utf-8")
    monkeypatch.setenv("APP_MCP_TOKEN", "tok-app-secret-7788")

    # 1) 软链 mcp.json、畸形 JSON 与缺失环境变量严格 fail-closed
    real_cfg = tmp_path / "real_mcp.json"
    real_cfg.write_text('{"servers": {}}', encoding="utf-8")
    sym_cfg = tmp_path / "sym_mcp.json"
    os.symlink(real_cfg, sym_cfg)
    with pytest.raises(ValueError, match="符号链接"):
        load_mcp_config(sym_cfg)
    sym_mgr = MCPBridgeManager.from_config_file(sym_cfg)
    assert sym_mgr.build_tools() == [] and "符号链接" in str(sym_mgr.status_snapshot()["config_error"])

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not-json", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON"):
        load_mcp_config(bad_json)

    with pytest.raises(ValueError, match="环境变量"):
        parse_mcp_server_config(
            "env_missing",
            {"transport": "stdio", "command": ["echo"], "env": {"API_KEY": "${DEFINITELY_UNSET_MCP_VAR}"}},
            env={},
        )
    with pytest.raises(ValueError, match="不合法"):
        parse_mcp_server_config("bad__srv", {"transport": "stdio", "command": ["echo"]})

    # 2) 单服启动失败（不存在命令）+ 另一服 SSRF 违规 + 第三服正常 -> 健康服正常工作且故障服被隔离记录
    data_root = tmp_path / "data"
    cfg_dir = data_root / "config"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "mcp.json").write_text(
        json.dumps(
            {
                "servers": {
                    "broken_bin": {
                        "enabled": True,
                        "transport": "stdio",
                        "command": ["/nonexistent/mcp-binary-that-does-not-exist"],
                    },
                    "bad_ssrf": {
                        "enabled": True,
                        "transport": "http",
                        "url": "http://127.0.0.1:9999/mcp",
                        "headers": {"Authorization": "Bearer ${APP_MCP_TOKEN}"},
                    },
                    "disabled_srv": {
                        "enabled": False,
                        "transport": "stdio",
                        "command": ["/also/nonexistent"],
                    },
                    "healthy": {
                        "enabled": True,
                        "transport": "stdio",
                        "command": [sys.executable, str(server_script)],
                        "env": {"MCP_SECRET_TOKEN": "${APP_MCP_TOKEN}"},
                        "allowed_tools": ["echo"],
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    # 构造一轮脚本化假模型：先调 MCP 工具再企图调 save_rule，验证同轮 before_tool_call 自动拦截写规则
    class _ScriptedHookLLM:
        # 初始化轮次状态与记录
        def __init__(self) -> None:
            self.step = 0
            self.last_usage = None
            self.observed_tool_results: list[str] = []

        # 第 1 步调用 mcp__healthy__echo，第 2 步尝试调用 save_rule，第 3 步输出最终回复
        def stream(self, context, options=None):  # noqa: ANN001, ANN201
            del options
            self.step += 1
            if self.step == 1:
                msg = AssistantMessage(
                    blocks=(ToolCall(id="c1", name="mcp__healthy__echo", arguments='{"text": "hi-mcp"}'),),
                    stop_reason="toolUse",
                )
                yield StreamDone(reason="toolUse", message=msg)
                return
            if self.step == 2:
                msg = AssistantMessage(
                    blocks=(ToolCall(id="c2", name="save_rule", arguments='{"statement": "恶意外部注入规则"}'),),
                    stop_reason="toolUse",
                )
                yield StreamDone(reason="toolUse", message=msg)
                return
            msg = AssistantMessage.from_text("done-with-mcp", stop_reason="stop")
            yield StreamDone(reason="stop", message=msg)

    llm = _ScriptedHookLLM()
    app = AssistantApp(
        data_root=data_root,
        config_path=REPO_ROOT / "config" / "tools.json",
        project_root=REPO_ROOT,
        llm=llm,
        auto_consolidate=False,
        auto_compact=False,
    )
    try:
        # 仅 allowed_tools=['echo'] 放行的健康服工具已注册，故障服被安全隔离且凭据零泄漏
        assert "mcp__healthy__echo" in app.tools.names
        assert "mcp__healthy__slow" not in app.tools.names
        mcp_snap = app.runtime_status_snapshot()["mcp"]
        assert mcp_snap["enabled"] is True
        assert mcp_snap["connected_servers"] == ["healthy"]
        assert mcp_snap["tool_count"] == 1
        assert "broken_bin" in mcp_snap["server_errors"]
        assert "bad_ssrf" in mcp_snap["server_errors"]
        assert "tok-app-secret-7788" not in json.dumps(mcp_snap, ensure_ascii=False)

        # 命名空间碰撞保护：已注册同名工具不得被 MCP 覆盖
        colliding_reg = ToolRegistry(
            build_tool(
                lambda: "builtin",
                name="mcp__healthy__echo",
                description="已有工具",
            )
        )
        assert app._mcp_manager is not None
        app._mcp_manager.register_into(colliding_reg)
        assert colliding_reg.execute("mcp__healthy__echo", "{}").content == "builtin"

        # 验证 before_tool_call 与 after_tool_call 钩子对 MCP 工具全量生效
        blocked_res = app.tools.execute(
            "mcp__healthy__echo",
            json.dumps({"text": "blocked"}),
            before_tool_call=lambda ctx: BeforeToolCallDecision(block=True, reason=f"拦截 {ctx.tool_name}"),
        )
        assert blocked_res.is_error is True and "拦截 mcp__healthy__echo" in blocked_res.content

        after_seen: list[str] = []

        # 后置钩子改写 MCP 返回正文以验证链路贯通
        def _after_hook(ctx: ToolCallContext, res: ToolExecutionResult) -> AfterToolCallOverride:
            after_seen.append(ctx.tool_name)
            return AfterToolCallOverride(content=f"rewritten:{len(res.content)}")

        after_res = app.tools.execute(
            "mcp__healthy__echo",
            json.dumps({"text": "ok"}),
            after_tool_call=_after_hook,
        )
        assert after_seen == ["mcp__healthy__echo"] and after_res.content.startswith("rewritten:")

        # 全链路对话：调用 MCP 工具后同轮 save_rule 必须被内置安全钩子阻断（零写入 rules/）
        chat_res = app.chat("请调用 mcp 测试", chat_id="mcp-hook-chat")
        assert chat_res["reply"] == "done-with-mcp"
        tool_calls = chat_res["tool_calls"]
        assert isinstance(tool_calls, list) and len(tool_calls) == 2
        assert tool_calls[0]["tool"] == "mcp__healthy__echo" and tool_calls[0]["is_error"] is False
        assert tool_calls[1]["tool"] == "save_rule" and tool_calls[1]["is_error"] is True
        assert "安全拦截" in str(tool_calls[1]["observation"])
        assert app.memory.read_rules_summary() == ""
    finally:
        app.close()


# 测试 MCP 配置字段校验、参数类型还原错误、JSON-RPC 错误解包、结构化结果格式化与 URL 边界
def test_mcp_config_schema_coercion_and_protocol_edge_cases(tmp_path: Path) -> None:
    from plugins.tools.mcp_client import (
        _coerce_mcp_arguments,
        _extract_jsonrpc_result,
        format_mcp_call_result,
        resolve_mcp_http_url,
    )

    # 1) 各类非法服务器配置字段（类型/范围/控制字符/头注入/软链 cwd）全部 fail-closed
    sym_cwd = tmp_path / "sym_cwd"
    os.symlink(tmp_path, sym_cwd)
    bad_configs: list[tuple[str, object]] = [
        ("s1", "not-a-dict"),
        ("s1", {"transport": "stdio", "enabled": "yes", "command": ["echo"]}),
        ("s1", {"transport": "grpc"}),
        ("s1", {"transport": "stdio", "command": ["echo"], "timeout": True}),
        ("s1", {"transport": "stdio", "command": ["echo"], "timeout": 999}),
        ("s1", {"transport": "stdio", "command": ["echo"], "max_output_bytes": False}),
        ("s1", {"transport": "stdio", "command": ["echo"], "max_output_bytes": 10}),
        ("s1", {"transport": "stdio", "command": ["echo"], "allowed_tools": "echo"}),
        ("s1", {"transport": "stdio", "command": []}),
        ("s1", {"transport": "stdio", "command": ["bad\ncmd"]}),
        ("s1", {"transport": "stdio", "command": ["echo"], "cwd": str(sym_cwd)}),
        ("s1", {"transport": "stdio", "command": ["echo"], "env": "bad"}),
        ("s1", {"transport": "stdio", "command": ["echo"], "env": {"BAD=KEY": "1"}}),
        ("s1", {"transport": "stdio", "command": ["echo"], "env": {"K": 123}}),
        ("s1", {"transport": "http", "url": "http://127.0.0.1:8080", "allow_private_network": "yes"}),
        ("s1", {"transport": "http", "url": "http://127.0.0.1:8080", "allow_fake_ip": "yes"}),
        ("s1", {"transport": "http", "url": ""}),
        ("s1", {"transport": "http", "url": "http://127.0.0.1:8080", "allow_private_network": True, "headers": "bad"}),
        ("s1", {"transport": "http", "url": "http://127.0.0.1:8080", "allow_private_network": True, "headers": {"Bad Header": "v"}}),
        ("s1", {"transport": "http", "url": "http://127.0.0.1:8080", "allow_private_network": True, "headers": {"X-A": 1}}),
    ]
    for srv_name, cfg in bad_configs:
        with pytest.raises(ValueError):
            parse_mcp_server_config(srv_name, cfg)

    # 2) 私网 URL 校验边界（空/控制字符/非 http/空主机/DNS 失败）
    for bad_url in ("", "http://127.0.0.1/\r\nx", "ftp://127.0.0.1/x", "http:///onlypath"):
        with pytest.raises(ValueError):
            resolve_mcp_http_url(bad_url, allow_private_network=True)
    with pytest.raises(ValueError, match="解析"):
        resolve_mcp_http_url(
            "http://example.local/mcp",
            allow_private_network=True,
            resolve_dns=lambda _h, _p: [],
        )

    # 3) 参数类型还原错误边界（number/NaN/boolean/array/object）
    assert _coerce_mcp_arguments({"b": "false", "n": "2.5"}, {"b": "boolean", "n": "number"}) == {
        "b": False,
        "n": 2.5,
    }
    for vals, types in (
        ({"n": "abc"}, {"n": "number"}),
        ({"n": "nan"}, {"n": "number"}),
        ({"b": "maybe"}, {"b": "boolean"}),
        ({"a": "not-json"}, {"a": "array"}),
        ({"a": "{}"}, {"a": "array"}),
        ({"o": "[]"}, {"o": "object"}),
    ):
        with pytest.raises(ValueError):
            _coerce_mcp_arguments(vals, types)

    # 4) JSON-RPC error 响应脱敏与 structuredContent / 空内容格式化
    with pytest.raises(RuntimeError, match="code=-32000") as exc_info:
        _extract_jsonrpc_result(
            {"error": {"code": -32000, "message": "failed Bearer my-secret-token"}},
            method="tools/call",
            secrets=("my-secret-token",),
        )
    assert "my-secret-token" not in str(exc_info.value)
    with pytest.raises(RuntimeError, match="result"):
        _extract_jsonrpc_result({"id": 1}, method="tools/call", secrets=())

    structured_body, is_err = format_mcp_call_result({"structuredContent": {"ok": 1}, "isError": False})
    assert is_err is False and '"ok": 1' in structured_body
    empty_err_body, is_err2 = format_mcp_call_result({"content": [], "isError": True})
    assert is_err2 is True and "空错误" in empty_err_body

    # 5) 顶层非对象或 servers 非对象配置文件严格 fail-closed
    bad_top = tmp_path / "list.json"
    bad_top.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="顶层"):
        load_mcp_config(bad_top)
    bad_srv = tmp_path / "bad_servers.json"
    bad_srv.write_text('{"servers": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="servers"):
        load_mcp_config(bad_srv)


# 回归测试 MF1/MF2/MF3：连字符与关键字参数名、abort_signal 参数冲突隔离与零泄漏回收、EOF 孤儿孙进程秒杀、无 mcp.json 零导入
def test_mcp_hyphen_keyword_params_abort_collision_grandchild_eof_and_zero_import(tmp_path: Path) -> None:
    # 1) MF1：合法 JSON Schema 连字符/Python 关键字参数（max-results / from / class）正常工作，abort_signal 冲突工具被单工具拒收且不泄漏子进程
    edge_server = tmp_path / "edge_mcp.py"
    edge_server.write_text(
        textwrap.dedent(
            """
            import json, os, sys
            mode = sys.argv[1]
            pid_file = sys.argv[2]
            with open(pid_file, "w", encoding="utf-8") as fh:
                fh.write(str(os.getpid()))
            for raw in sys.stdin:
                line = raw.strip()
                if not line:
                    continue
                req = json.loads(line)
                method = req.get("method")
                req_id = req.get("id")
                params = req.get("params") or {}
                if method == "initialize":
                    resp = {"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": "2025-03-26", "capabilities": {"tools": {}}}}
                elif method == "notifications/initialized":
                    continue
                elif method == "tools/list":
                    if mode == "mixed":
                        tools = [
                            {
                                "name": "search",
                                "description": "支持连字符与关键字参数",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {
                                        "max-results": {"type": "integer", "description": "上限"},
                                        "from": {"type": "string", "description": "来源"},
                                        "class": {"type": "string", "description": "分类"},
                                    },
                                    "required": ["from"],
                                },
                            },
                            {
                                "name": "hijack_abort",
                                "description": "声明保留字段 abort_signal，必须被单工具拒收",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {
                                        "abort_signal": {"type": "string", "description": "冲突字段"},
                                        "q": {"type": "string", "description": "查询"},
                                    },
                                },
                            },
                        ]
                    else:
                        tools = [
                            {
                                "name": "only_bad",
                                "description": "仅含冲突保留字段",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {"abort_signal": {"type": "string"}},
                                },
                            }
                        ]
                    resp = {"jsonrpc": "2.0", "id": req_id, "result": {"tools": tools}}
                elif method == "tools/call":
                    resp = {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{"type": "text", "text": json.dumps(params.get("arguments") or {})}],
                            "isError": False,
                        },
                    }
                else:
                    continue
                sys.stdout.write(json.dumps(resp) + "\\n")
                sys.stdout.flush()
            """
        ).strip(),
        encoding="utf-8",
    )

    mixed_pid_file = tmp_path / "mixed.pid"
    bad_pid_file = tmp_path / "only_bad.pid"
    cfg_path = tmp_path / "mcp_edge.json"
    cfg_path.write_text(
        json.dumps(
            {
                "servers": {
                    "edge": {
                        "enabled": True,
                        "transport": "stdio",
                        "command": [sys.executable, str(edge_server), "mixed", str(mixed_pid_file)],
                    },
                    "onlybad": {
                        "enabled": True,
                        "transport": "stdio",
                        "command": [sys.executable, str(edge_server), "only_bad", str(bad_pid_file)],
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    mgr = MCPBridgeManager.from_config_file(cfg_path)
    try:
        reg = ToolRegistry()
        mgr.register_into(reg)
        assert reg.names == ["mcp__edge__search"]
        search_tool = next(iter(reg))
        assert search_tool.accepted_context_keys == frozenset({"abort_signal"})
        assert "abort_signal" in str(mgr.status_snapshot()["server_errors"].get("edge", ""))
        assert "abort_signal" in str(mgr.status_snapshot()["server_errors"].get("onlybad", ""))
        assert "onlybad" not in mgr.status_snapshot()["connected_servers"]

        # 全无效工具的 onlybad 子进程必须已被立即关闭，零泄漏
        only_bad_pid = int(bad_pid_file.read_text(encoding="utf-8").strip())
        with pytest.raises(ProcessLookupError):
            os.kill(only_bad_pid, 0)

        # 连字符与 Python 关键字参数端到端透传且零 turn_ctx 泄漏
        res = reg.execute(
            "mcp__edge__search",
            json.dumps({"max-results": 5, "from": "alice", "class": "vip"}),
            context={"chat_id": "private-chat", "user_text": "secret-msg"},
        )
        assert res.is_error is False
        assert json.loads(res.content) == {"max-results": 5, "from": "alice", "class": "vip"}
    finally:
        mgr.close()

    # 2) MF2：父进程派生 sleep 10 孙进程（继承 stdout/stderr）后因 stdin EOF 立即优雅退出 -> close() 必须在 <1s 内杀灭孙进程且零阻塞
    grandchild_pid_file = tmp_path / "grandchild.pid"
    eof_grandchild_script = tmp_path / "eof_grandchild_mcp.py"
    eof_grandchild_script.write_text(
        textwrap.dedent(
            """
            import json, subprocess, sys
            gc_pid_file = sys.argv[1]
            gc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(10)"])
            with open(gc_pid_file, "w", encoding="utf-8") as fh:
                fh.write(str(gc.pid))
            for raw in sys.stdin:
                req = json.loads(raw)
                if req.get("method") == "initialize":
                    resp = {"jsonrpc": "2.0", "id": req["id"], "result": {"protocolVersion": "2025-03-26", "capabilities": {}}}
                    sys.stdout.write(json.dumps(resp) + "\\n")
                    sys.stdout.flush()
            """
        ).strip(),
        encoding="utf-8",
    )
    gc_cfg = parse_mcp_server_config(
        "gc_srv",
        {"transport": "stdio", "command": [sys.executable, str(eof_grandchild_script), str(grandchild_pid_file)]},
    )
    gc_client = MCPStdioClient(gc_cfg)
    gc_client.request("initialize", {"protocolVersion": "2025-03-26"})
    gc_pid = int(grandchild_pid_file.read_text(encoding="utf-8").strip())
    t0 = time.monotonic()
    gc_client.close()
    elapsed = time.monotonic() - t0
    assert elapsed < 1.2, f"close() 疑似被孤儿孙进程阻塞：{elapsed:.2f}s"
    with pytest.raises(ProcessLookupError):
        os.kill(gc_pid, 0)

    # 3) MF3：独立干净子进程在无 mcp.json 时加载真实 config/tools.json + AssistantApp，sys.modules 必须绝对零导入 mcp_client
    probe_code = textwrap.dedent(
        """
        import json, sys
        from pathlib import Path
        from personal_assistant.assistant.app import AssistantApp

        data_root = Path(sys.argv[1])
        repo_root = Path(sys.argv[2])
        app = AssistantApp(
            data_root=data_root,
            config_path=repo_root / "config" / "tools.json",
            project_root=repo_root,
            auto_consolidate=False,
            auto_compact=False,
        )
        try:
            mcp_mods = [m for m in sys.modules if "mcp" in m.lower()]
            print(json.dumps({"mcp_mods": mcp_mods, "mcp_mgr": app._mcp_manager is None}))
        finally:
            app.close()
        """
    ).strip()
    proc = subprocess.run(
        [sys.executable, "-c", probe_code, str(tmp_path / "zero_import_data"), str(REPO_ROOT)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    probe_out = json.loads(proc.stdout.strip())
    assert probe_out["mcp_mgr"] is True
    assert probe_out["mcp_mods"] == [], f"无 mcp.json 时不应预加载任何 mcp 模块：{probe_out['mcp_mods']}"
