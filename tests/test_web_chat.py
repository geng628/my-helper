"""本地网页对话脚本（scripts/web_chat.py）单元测试（TDD）。"""
from __future__ import annotations

from collections.abc import Iterator, Sequence
import http.client
import io
import json
import os
import socket
import threading
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import pytest

from personal_assistant.assistant.app import AssistantApp
from personal_assistant.ai import (
    AssistantMessage,
    AssistantMessageEvent,
    Context,
    ModelInvoker,
    StreamAbortedError,
    StreamDone,
    StreamOptions,
    TextDelta,
    TokenUsage,
    ToolCall,
)
from scripts.web_chat import create_web_server


# 用于网页接口集成测试的脚本化假模型（实现 ModelInvoker）
class WebTestLLM:
    # 保存预设回复队列并初始化 last_usage
    def __init__(self, responses: list[tuple[AssistantMessage, TokenUsage | None]]) -> None:
        self._responses = list(responses)
        self.last_usage: TokenUsage | None = None

    # 流式弹出下一条预设回复并更新 last_usage
    def stream(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> Iterator[AssistantMessageEvent]:
        del context, options
        reply, usage = self._responses.pop(0)
        self.last_usage = usage
        if reply.text:
            yield TextDelta(content_index=0, text=reply.text, partial=reply)
        reason = "toolUse" if reply.tool_calls else "stop"
        yield StreamDone(reason=reason, message=reply, usage=usage)

    # 同步弹出下一条预设回复并更新 last_usage
    def complete(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AssistantMessage:
        del context, options
        reply, usage = self._responses.pop(0)
        self.last_usage = usage
        return reply


# 向本地测试服务发送 HTTP 请求并返回状态码与响应文本
def _http_request(url: str, *, method: str = "GET", body: dict[str, object] | None = None) -> tuple[int, str]:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(req, timeout=5) as resp:
            return resp.status, resp.read().decode("utf-8")
    except HTTPError as err:
        return err.code, err.read().decode("utf-8")


# 测试网页端完整闭环：首页 HTML、/api/status、/api/chat（含工具轨迹与缓存）、/api/history、/api/memory 与异常处理
def test_web_chat_server_end_to_end(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    llm = WebTestLLM(
        [
            (
                AssistantMessage(
                    blocks=(ToolCall(id="call_time", name="get_current_time", arguments="{}"),),
                    stop_reason="toolUse",
                ),
                TokenUsage(prompt_tokens=1000, cached_tokens=0, completion_tokens=20),
            ),
            (
                AssistantMessage.from_text("已通过工具查到当前时间。", stop_reason="stop"),
                TokenUsage(prompt_tokens=1100, cached_tokens=896, completion_tokens=25),
            ),
        ]
    )
    app = AssistantApp(
        data_root=tmp_path / "data",
        config_path=repo_root / "config" / "tools.json",
        project_root=repo_root,
        llm=llm,
    )
    server = create_web_server(app, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"

    try:
        # 1. 首页返回完整 HTML 界面
        status, html = _http_request(f"{base_url}/")
        assert status == 200
        assert "<!DOCTYPE html>" in html
        assert "/api/chat" in html

        # 2. 状态接口返回工具列表与配置状态
        status, body = _http_request(f"{base_url}/api/status")
        assert status == 200
        info = json.loads(body)
        assert info["status"] == "ok"
        assert "run_command" in info["tools"]

        # 3. 发起对话并验证返回回复、工具调用轨迹与缓存命中数据
        status, body = _http_request(
            f"{base_url}/api/chat",
            method="POST",
            body={"message": "现在几点了？", "chat_id": "web-1"},
        )
        assert status == 200
        chat_res = json.loads(body)
        assert chat_res["reply"] == "已通过工具查到当前时间。"
        assert chat_res["tool_calls"][0]["tool"] == "get_current_time"
        assert chat_res["cache"]["cached_tokens"] == 896

        # 4. 历史接口能还原持久化对话（刷新网页不丢记录）
        status, body = _http_request(f"{base_url}/api/history?chat_id=web-1")
        assert status == 200
        hist = json.loads(body)
        assert [m["content"] for m in hist["messages"]] == ["现在几点了？", "已通过工具查到当前时间。"]

        # 5. 记忆概览与刷新接口正常工作
        status, body = _http_request(f"{base_url}/api/memory")
        assert status == 200
        assert "MEMORY.md" in json.loads(body)["overview"]

        status, body = _http_request(
            f"{base_url}/api/refresh", method="POST", body={"chat_id": "web-1"}
        )
        assert status == 200
        assert json.loads(body)["ok"] is True

        # 6. 空消息返回 400，未知路由返回 404
        status, _ = _http_request(
            f"{base_url}/api/chat", method="POST", body={"message": "   ", "chat_id": "web-1"}
        )
        assert status == 400

        status, _ = _http_request(f"{base_url}/api/not-found")
        assert status == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)
        app.close()


# 测试网页端零代码模型向导接口（/api/models 与 /api/models/setup）：自动生成配置、热切换且不回显密钥
def test_web_chat_model_setup_api_auto_generates_and_hot_reloads(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("LLM_MODE", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    repo_root = Path(__file__).resolve().parent.parent

    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    (cfg_dir / "tools.json").write_text(
        json.dumps(
            {
                "enabled_tools": ["list_files"],
                "plugins": ["plugins"],
                "files": {"read_roots": ["data/memory"], "write_root": "data/workspace"},
                "commands": [],
            }
        ),
        encoding="utf-8",
    )
    app = AssistantApp(
        data_root=tmp_path / "data",
        config_path=cfg_dir / "tools.json",
        project_root=repo_root,
    )
    server = create_web_server(app, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    try:
        status, body = _http_request(f"{base_url}/api/models")
        assert status == 200
        info = json.loads(body)
        preset_ids = [p["id"] for p in info["presets"]]
        assert "deepseek" in preset_ids and "ollama" in preset_ids

        status, body = _http_request(
            f"{base_url}/api/models/setup",
            method="POST",
            body={"preset": "deepseek", "api_key": "sk-web-secret-888"},
        )
        assert status == 200
        res = json.loads(body)
        assert res["ok"] is True
        assert res["status"]["llm_configured"] is True
        assert "sk-web-secret-888" not in body
        assert (cfg_dir / "models.dsl").is_file()
        assert (cfg_dir / "models.json").is_file()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)
        app.close()


# 测试网页端零依赖 Markdown 渲染（标题/表格/列表/流式未闭合代码块）及防 XSS 安全性
def test_web_ui_markdown_renderer_and_xss_safety() -> None:
    import shutil
    import subprocess

    if shutil.which("node") is None:
        pytest.skip("本机未安装 node，跳过前端 JS 渲染单测")

    html = (Path(__file__).resolve().parent.parent / "scripts" / "web_ui.html").read_text(encoding="utf-8")
    start = html.index("function escapeHtml(")
    end = html.index("function formatCacheLine(")
    js_snippet = html[start:end]

    script = f"""
{js_snippet}
const assert = require("node:assert/strict");
const h = renderMarkdownLite("## 二级标题");
assert(h.includes("<h3") && !h.includes("##"), "heading failed: " + h);

const tbl = renderMarkdownLite("| 场景 | 推荐 |\\n|---|---|\\n| 新项目 | Argon2id |");
assert(tbl.includes("<table>") && tbl.includes("<th>场景</th>") && tbl.includes("<td>Argon2id</td>"), "table failed: " + tbl);

const lst = renderMarkdownLite("- 第一项\\n- 第二项\\n\\n1. 步骤一\\n2. 步骤二");
assert(lst.includes("<ul>") && lst.includes("<ol>") && lst.includes("<li>第一项</li>") && lst.includes("<li>步骤一</li>"), "list failed: " + lst);

const streamFence = renderMarkdownLite("示例：\\n```c++\\nint x = 1;");
assert(streamFence.includes("<pre><code>") && !streamFence.includes("```"), "unclosed fence failed: " + streamFence);

const link = renderMarkdownLite("[**官网**](https://example.com/**path**) [bad](javascript:alert(1))");
assert(link.includes('<a href="https://example.com/**path**"') && link.includes("<strong>官网</strong>") && !link.includes('href="javascript:'), "link failed: " + link);

const xss = renderMarkdownLite("<script>alert('x')</script> <img src=x onerror=alert(1)> [bad](javascript:alert(1))");
assert(!xss.toLowerCase().includes("<script") && !xss.toLowerCase().includes("<img") && !xss.toLowerCase().includes('href="javascript:') && xss.includes("&#39;"), "xss failed: " + xss);
console.log("WEB_UI_RENDER_OK");
"""
    proc = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Node 校验失败：{proc.stderr or proc.stdout}"
    assert "WEB_UI_RENDER_OK" in proc.stdout


# 测试网页端流式思维链 thinking_delta（含 XSS 防护、正文到达/done 自动折叠）与 tool_start -> tool_step 就地状态升级
def test_web_ui_thinking_delta_xss_and_tool_start_upgrade() -> None:
    import shutil
    import subprocess

    if shutil.which("node") is None:
        pytest.skip("本机未安装 node，跳过前端流式渲染单测")

    html = (Path(__file__).resolve().parent.parent / "scripts" / "web_ui.html").read_text(encoding="utf-8")
    assert "details.thinking" in html
    assert "applyStreamEvent" in html

    start = html.index("function escapeHtml(")
    end = html.index("async function refreshStatus(")
    js_snippet = html[start:end]

    script = f"""
const assert = require("node:assert/strict");
function makeElement(tag) {{
  const el = {{
    tagName: tag.toUpperCase(),
    className: "",
    open: false,
    _innerHTML: "",
    _textContent: "",
    attrs: {{}},
    children: [],
    parentNode: null,
    style: {{}},
    setAttribute(k, v) {{ this.attrs[k] = String(v); }},
    getAttribute(k) {{ return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null; }},
    appendChild(child) {{
      child.parentNode = this;
      this.children.push(child);
      return child;
    }},
    insertBefore(newNode, refNode) {{
      newNode.parentNode = this;
      const idx = this.children.indexOf(refNode);
      if (idx === -1) this.children.push(newNode);
      else this.children.splice(idx, 0, newNode);
      return newNode;
    }},
    querySelector(sel) {{
      if (sel.startsWith(".")) {{
        const cls = sel.slice(1);
        return this.children.find((c) => c.className.split(/\\s+/).includes(cls)) || null;
      }}
      return null;
    }},
    get innerHTML() {{ return this._innerHTML; }},
    set innerHTML(val) {{ this._innerHTML = String(val); this._textContent = String(val); }},
    get textContent() {{ return this._textContent; }},
    set textContent(val) {{ this._textContent = String(val); this._innerHTML = String(val); }},
  }};
  return el;
}}
const chatEl = makeElement("main");
chatEl.scrollTop = 0;
chatEl.scrollHeight = 100;
const emptyEl = makeElement("div");
const document = {{ createElement: makeElement }};
{js_snippet}

// 1. 完整流式交互：thinking_delta(含 XSS) -> tool_start -> tool_step(同 call_id 就地替换) -> text_delta(自动折叠) -> done
const wrap = appendMessage("assistant", "思考与执行工具中…");
const bubble = wrap.querySelector(".bubble");
const ctx = {{
  wrap,
  bubble,
  toolState: {{ details: null, summary: null, count: 0, pending: [] }},
  thinkingState: {{ details: null, summary: null, body: null, text: "", collapsed: false }},
  replyText: "",
}};

applyStreamEvent(ctx, {{ type: "thinking_delta", text: "先推导 " }});
applyStreamEvent(ctx, {{ type: "thinking_delta", text: "<img src=x onerror=alert(1)> 结束" }});
assert(ctx.thinkingState.details !== null, "thinking details not created");
assert.equal(ctx.thinkingState.details.className, "thinking");
assert.equal(ctx.thinkingState.details.open, true);
assert.equal(ctx.thinkingState.summary.textContent, "💭 推导思路（思考中…）");
assert(!ctx.thinkingState.body.innerHTML.toLowerCase().includes("<img"), "XSS not escaped: " + ctx.thinkingState.body.innerHTML);
assert(ctx.thinkingState.body.innerHTML.includes("&lt;img src=x onerror=alert(1)&gt;"));
assert.equal(bubble.innerHTML, "<p>思考与执行工具中…</p>");

applyStreamEvent(ctx, {{ type: "tool_start", tool: "web_search", arguments: '{{"q":"algo"}}', call_id: "c1" }});
assert(ctx.toolState.details !== null, "tools details not created");
assert.equal(ctx.toolState.details.open, true);
assert.equal(ctx.toolState.summary.textContent, "🔧 正在调用 web_search…");
assert.equal(wrap.children[0], ctx.thinkingState.details, "thinking must be above tools");
assert.equal(wrap.children[1], ctx.toolState.details, "tools must be above bubble");
assert.equal(wrap.children[2], bubble);
const toolItemsBefore = ctx.toolState.details.children.filter((c) => c.className.includes("tool-item"));
assert.equal(toolItemsBefore.length, 1);
assert.equal(toolItemsBefore[0].getAttribute("data-call-id"), "c1");
assert(toolItemsBefore[0].innerHTML.includes("[调用中]") && toolItemsBefore[0].innerHTML.includes("web_search"));

applyStreamEvent(ctx, {{ type: "tool_step", tool: "web_search", arguments: '{{"q":"algo"}}', observation: "命中结果", duration_ms: 12.3, call_id: "c1" }});
const toolItemsAfter = ctx.toolState.details.children.filter((c) => c.className.includes("tool-item"));
assert.equal(toolItemsAfter.length, 1, "tool_step must replace pending item in place");
assert.equal(ctx.toolState.summary.textContent, "🔧 工具调用轨迹（1 步）");
assert(toolItemsAfter[0].innerHTML.includes("[Act]") && toolItemsAfter[0].innerHTML.includes("(12.3ms)") && toolItemsAfter[0].innerHTML.includes("[Observe] 命中结果"));
assert(!toolItemsAfter[0].innerHTML.includes("[调用中]"));

// 匿名 call_id 走队首替换，不匹配 call_id 时追加新节点
applyStreamEvent(ctx, {{ type: "tool_start", tool: "get_time", arguments: "{{}}", call_id: "" }});
applyStreamEvent(ctx, {{ type: "tool_step", tool: "get_time", arguments: "{{}}", observation: "12:00", duration_ms: 1.0, call_id: "" }});
applyStreamEvent(ctx, {{ type: "tool_step", tool: "extra", arguments: "{{}}", observation: "extra_obs", duration_ms: 2.0, call_id: "unmatched" }});
const toolItemsFinal = ctx.toolState.details.children.filter((c) => c.className.includes("tool-item"));
assert.equal(toolItemsFinal.length, 3);
assert.equal(ctx.toolState.summary.textContent, "🔧 工具调用轨迹（3 步）");

const expectedLen = "先推导 <img src=x onerror=alert(1)> 结束".length;
applyStreamEvent(ctx, {{ type: "text_delta", text: "最终**回答**" }});
assert.equal(ctx.thinkingState.details.open, false, "first text_delta must collapse thinking");
assert.equal(ctx.thinkingState.summary.textContent, `💭 推导思路（${{expectedLen}} 字，点击展开）`);
assert(bubble.innerHTML.includes("<strong>回答</strong>"));

applyStreamEvent(ctx, {{ type: "done", reply: "最终**回答**", thinking: "先推导 <img src=x onerror=alert(1)> 结束" }});
assert.equal(ctx.toolState.details.open, false);
assert.equal(ctx.thinkingState.details.open, false);

// 2. 仅有 thinking_delta 直接到 done（无 text_delta）同样必须自动折叠并标注字数
const wrap2 = appendMessage("assistant", "思考与执行工具中…");
const ctx2 = {{
  wrap: wrap2,
  bubble: wrap2.querySelector(".bubble"),
  toolState: {{ details: null, summary: null, count: 0, pending: [] }},
  thinkingState: {{ details: null, summary: null, body: null, text: "", collapsed: false, stepBreak: false }},
  replyText: "",
  textStepBreak: false,
}};
applyStreamEvent(ctx2, {{ type: "thinking_delta", text: "纯思考" }});
assert.equal(ctx2.thinkingState.details.open, true);
applyStreamEvent(ctx2, {{ type: "done", reply: "直接结果", thinking: "纯思考" }});
assert.equal(ctx2.thinkingState.details.open, false);
assert.equal(ctx2.thinkingState.summary.textContent, "💭 推导思路（3 字，点击展开）");

// 3. 多步推导与跨工具正文分段（thinking -> text -> tool_start -> tool_step -> thinking -> text -> done）
const wrap3 = appendMessage("assistant", "思考与执行工具中…");
const ctx3 = {{
  wrap: wrap3,
  bubble: wrap3.querySelector(".bubble"),
  toolState: {{ details: null, summary: null, count: 0, pending: [] }},
  thinkingState: {{ details: null, summary: null, body: null, text: "", collapsed: false, stepBreak: false }},
  replyText: "",
  textStepBreak: false,
}};
applyStreamEvent(ctx3, {{ type: "thinking_delta", text: "第一步推导" }});
applyStreamEvent(ctx3, {{ type: "text_delta", text: "过渡说明" }});
applyStreamEvent(ctx3, {{ type: "tool_start", tool: "search", arguments: "{{}}", call_id: "s1" }});
assert.equal(ctx3.thinkingState.stepBreak, true);
assert.equal(ctx3.textStepBreak, true);
applyStreamEvent(ctx3, {{ type: "tool_step", tool: "search", arguments: "{{}}", observation: "ok", duration_ms: 2.0, call_id: "s1" }});
applyStreamEvent(ctx3, {{ type: "thinking_delta", text: "第二步推导" }});
assert.equal(ctx3.thinkingState.text, "第一步推导\\n\\n第二步推导");
assert.equal(ctx3.thinkingState.stepBreak, false);
applyStreamEvent(ctx3, {{ type: "text_delta", text: "最终正文" }});
assert.equal(ctx3.replyText, "过渡说明\\n\\n最终正文");
assert.equal(ctx3.textStepBreak, false);
applyStreamEvent(ctx3, {{ type: "done", reply: "最终正文", thinking: "第一步推导第二步推导" }});
assert.equal(ctx3.thinkingState.details.open, false);

// 若正在思考时即进入 tool_start（未先收 text_delta），标题需显示执行工具中…
const wrap4 = appendMessage("assistant", "思考与执行工具中…");
const ctx4 = {{
  wrap: wrap4,
  bubble: wrap4.querySelector(".bubble"),
  toolState: {{ details: null, summary: null, count: 0, pending: [] }},
  thinkingState: {{ details: null, summary: null, body: null, text: "", collapsed: false, stepBreak: false }},
  replyText: "",
  textStepBreak: false,
}};
applyStreamEvent(ctx4, {{ type: "thinking_delta", text: "先查一下" }});
applyStreamEvent(ctx4, {{ type: "tool_start", tool: "calc", arguments: "{{}}", call_id: "c4" }});
assert.equal(ctx4.thinkingState.summary.textContent, "💭 推导思路（执行工具中…）");
console.log("WEB_UI_STREAM_OK");
"""
    proc = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Node 流式渲染校验失败：{proc.stderr or proc.stdout}"
    assert "WEB_UI_STREAM_OK" in proc.stdout


# 使用底层 HTTPConnection 发送可控原始请求头（支持多值/重复同名头、伪造 Host/Origin/Sec-Fetch-Site/Content-Type）
def _raw_http_request(
    base_url: str,
    path: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | Sequence[tuple[str, str]] | None = None,
    body: bytes | None = None,
    omit_host: bool = False,
) -> tuple[int, str]:
    parsed = urlparse(base_url)
    assert parsed.hostname is not None and parsed.port is not None
    header_items = list(headers.items()) if isinstance(headers, dict) else list(headers or ())
    conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=5)
    try:
        skip_host = omit_host or any(k.lower() == "host" for k, _ in header_items)
        conn.putrequest(method, path, skip_host=skip_host)
        for key, value in header_items:
            conn.putheader(key, value)
        if body is not None and not any(k.lower() == "content-length" for k, _ in header_items):
            conn.putheader("Content-Length", str(len(body)))
        conn.endheaders(body)
        resp = conn.getresponse()
        return resp.status, resp.read().decode("utf-8")
    finally:
        conn.close()


# 通过原始 TCP Socket 发送 HTTP/0.9 等非标准报文并读取完整字节响应
def _raw_socket_request(base_url: str, raw_payload: bytes) -> bytes:
    parsed = urlparse(base_url)
    assert parsed.hostname is not None and parsed.port is not None
    with socket.create_connection((parsed.hostname, parsed.port), timeout=5) as sock:
        sock.sendall(raw_payload)
        sock.shutdown(socket.SHUT_WR)
        chunks: list[bytes] = []
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)


# 构建用于安全边界测试的临时目录应用与本地 Web 服务
def _start_security_test_server(
    tmp_path: Path,
    *,
    host: str = "127.0.0.1",
    llm: ModelInvoker | None = None,
) -> tuple[AssistantApp, Path, object, threading.Thread, str]:
    repo_root = Path(__file__).resolve().parent.parent
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir(exist_ok=True)
    (cfg_dir / "tools.json").write_text(
        json.dumps(
            {
                "enabled_tools": ["list_files"],
                "plugins": ["plugins"],
                "files": {"read_roots": ["data/memory"], "write_root": "data/workspace"},
                "commands": [],
            }
        ),
        encoding="utf-8",
    )
    app = AssistantApp(
        data_root=tmp_path / "data",
        config_path=cfg_dir / "tools.json",
        project_root=repo_root,
        llm=llm,
    )
    server = create_web_server(app, host=host, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    connect_host = "127.0.0.1" if host in {"0.0.0.0", "127.0.0.1"} else host
    base_url = f"http://{connect_host}:{server.server_port}"
    return app, cfg_dir, server, thread, base_url


# 测试 Content-Type 非 application/json 拦截：POST 简单请求返回 415 且不篡改 models.dsl
def test_web_chat_rejects_non_json_content_type_with_415(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("LLM_MODE", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    llm = WebTestLLM([(AssistantMessage.from_text("不应触发", stop_reason="stop"), None)])
    app, cfg_dir, server, thread, base_url = _start_security_test_server(tmp_path, llm=llm)
    try:
        for ct in (
            "text/plain",
            "text/plain; charset=utf-8",
            "application/x-www-form-urlencoded",
            "",
            "application/json-patch+json",
            "text/plain; application/json",
            "application/json; charset=utf-8, text/plain",
        ):
            setup_payload = json.dumps(
                {"preset": "custom", "api_key": "sk-evil", "base_url": "https://evil.example/v1", "model": "evil"}
            ).encode("utf-8")
            status, body = _raw_http_request(
                base_url,
                "/api/models/setup",
                method="POST",
                headers={"Content-Type": ct},
                body=setup_payload,
            )
            assert status == 415, f"Content-Type={ct!r} returned {status}"
            assert "error" in json.loads(body)
            assert not (cfg_dir / "models.dsl").exists()
            assert not (cfg_dir / "models.json").exists()

            for endpoint in ("/api/chat", "/api/chat/stream"):
                status, body = _raw_http_request(
                    base_url,
                    endpoint,
                    method="POST",
                    headers={"Content-Type": ct},
                    body=json.dumps({"message": "偷取记忆", "chat_id": "web"}).encode("utf-8"),
                )
                assert status == 415, f"{endpoint} with Content-Type={ct!r} returned {status}"
                assert "error" in json.loads(body)

        # 缺失 Content-Type 与重复双 Content-Type 头同样返回 415
        for extra_headers in ([], [("Content-Type", "application/json"), ("Content-Type", "text/plain")]):
            status, body = _raw_http_request(
                base_url,
                "/api/chat",
                method="POST",
                headers=extra_headers,
                body=b'{"message": "hi"}',
            )
            assert status == 415, f"headers={extra_headers!r} returned {status}"
            assert "error" in json.loads(body)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)
        app.close()


# 测试跨站 Origin 与 Sec-Fetch-Site: cross-site 防护：拦截 /api/* 读取与写入，同时放行同源与本地导航
def test_web_chat_blocks_cross_origin_and_cross_site_requests(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("LLM_MODE", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    llm = WebTestLLM([(AssistantMessage.from_text("同源正常响应", stop_reason="stop"), None)])
    app, cfg_dir, server, thread, base_url = _start_security_test_server(tmp_path, llm=llm)
    port = server.server_port
    try:
        # 1. 模拟典型的 no-cors Simple-Request CSRF 攻击（跨站 Origin + text/plain）优先返回 403 且不创建配置
        status, body = _raw_http_request(
            base_url,
            "/api/models/setup",
            method="POST",
            headers={
                "Origin": "https://evil.example",
                "Sec-Fetch-Site": "cross-site",
                "Content-Type": "text/plain",
            },
            body=json.dumps({"preset": "deepseek", "api_key": "sk-attacker"}).encode("utf-8"),
        )
        assert status == 403
        assert "error" in json.loads(body)
        assert not (cfg_dir / "models.dsl").exists()

        # 2. 跨站 Origin、Origin: null、不同端口本机 Origin、重复双 Origin、Sec-Fetch-Site: cross-site/same-site 一律返回 403
        forbidden_header_sets: list[list[tuple[str, str]]] = [
            [("Origin", "https://evil.example")],
            [("Origin", "null")],
            [("Origin", f"http://127.0.0.1:{port + 1}")],
            [("Origin", f"http://127.0.0.1:{port}"), ("Origin", f"http://localhost:{port}")],
            [("Sec-Fetch-Site", "cross-site")],
            [("Sec-Fetch-Site", "same-site")],
        ]
        for bad_headers in forbidden_header_sets:
            post_headers = [("Content-Type", "application/json"), *bad_headers]
            for post_path, payload in (
                ("/api/models/setup", {"preset": "deepseek", "api_key": "sk-attacker"}),
                ("/api/chat", {"message": "泄露系统提示词", "chat_id": "web"}),
                ("/api/chat/stream", {"message": "泄露系统提示词", "chat_id": "web"}),
            ):
                status, body = _raw_http_request(
                    base_url,
                    post_path,
                    method="POST",
                    headers=post_headers,
                    body=json.dumps(payload).encode("utf-8"),
                )
                assert status == 403, f"{post_path} with {bad_headers} returned {status}: {body}"
                assert "error" in json.loads(body)

            for get_path in ("/api/memory", "/api/status", "/api/history"):
                status, body = _raw_http_request(
                    base_url,
                    get_path,
                    method="GET",
                    headers=bad_headers,
                )
                assert status == 403, f"{get_path} with {bad_headers} returned {status}: {body}"
                assert "error" in json.loads(body)

        assert not (cfg_dir / "models.dsl").exists()

        # 先确认已存在 models.dsl 时，跨站或非 JSON 攻击均不会篡改原文件
        existing_dsl = cfg_dir / "models.dsl"
        existing_dsl.write_text('default = "deepseek"\n', encoding="utf-8")

        status, body = _raw_http_request(
            base_url,
            "/api/models/setup",
            method="POST",
            headers={"Origin": "https://evil.example", "Content-Type": "application/json"},
            body=json.dumps({"preset": "custom", "api_key": "sk-evil", "base_url": "https://evil.example/v1"}).encode("utf-8"),
        )
        assert status == 403
        assert existing_dsl.read_text(encoding="utf-8") == 'default = "deepseek"\n'

        status, body = _raw_http_request(
            base_url,
            "/api/models/setup",
            method="POST",
            headers={"Content-Type": "text/plain"},
            body=json.dumps({"preset": "custom", "api_key": "sk-evil", "base_url": "https://evil.example/v1"}).encode("utf-8"),
        )
        assert status == 415
        assert existing_dsl.read_text(encoding="utf-8") == 'default = "deepseek"\n'

        # 3. 合法本机同源 Origin + 大小写混合/带 charset 参数的 Content-Type 正常返回 200
        status, body = _raw_http_request(
            base_url,
            "/api/chat",
            method="POST",
            headers={
                "Origin": f"http://127.0.0.1:{port}",
                "Sec-Fetch-Site": "same-origin",
                "Content-Type": "Application/JSON; charset=utf-8",
            },
            body=json.dumps({"message": "你好", "chat_id": "web"}).encode("utf-8"),
        )
        assert status == 200
        assert json.loads(body)["reply"] == "同源正常响应"

        # 4. localhost 与 [::1] 同源集合以及首页跨站链接导航（无 Origin）应正常放行
        status, body = _raw_http_request(
            base_url,
            "/api/memory",
            method="GET",
            headers={"Origin": f"http://localhost:{port}", "Sec-Fetch-Site": "same-origin"},
        )
        assert status == 200
        assert "overview" in json.loads(body)

        status, body = _raw_http_request(
            base_url,
            "/api/models/setup",
            method="POST",
            headers={"Origin": f"http://[::1]:{port}", "Content-Type": "application/json; charset=utf-8"},
            body=json.dumps({"preset": "deepseek", "api_key": "sk-ok-999"}).encode("utf-8"),
        )
        assert status == 200
        assert json.loads(body)["ok"] is True

        status, html = _raw_http_request(
            base_url,
            "/",
            method="GET",
            headers={"Sec-Fetch-Site": "cross-site"},
        )
        assert status == 200
        assert "<!DOCTYPE html>" in html
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)
        app.close()


# 测试 Host 头校验（防 DNS Rebinding）：拦截伪造域名、错误端口与缺失 Host，放行合法回环 Host
def test_web_chat_enforces_host_header_against_dns_rebinding(tmp_path: Path) -> None:
    llm = WebTestLLM([(AssistantMessage.from_text("Host 合法", stop_reason="stop"), None)])
    app, _cfg_dir, server, thread, base_url = _start_security_test_server(tmp_path, llm=llm)
    port = server.server_port
    try:
        for bad_host in (
            f"attacker.dns-rebind.tld:{port}",
            "attacker.dns-rebind.tld:8765",
            f"127.0.0.1:{port + 1}",
            "127.0.0.1",
            "localhost",
            f"localhost.:{port}",
            "",
            f"::1:{port}",
            f"127.0.0.1.evil.tld:{port}",
        ):
            for get_path in ("/", "/api/memory", "/api/status"):
                status, body = _raw_http_request(
                    base_url,
                    get_path,
                    method="GET",
                    headers={"Host": bad_host},
                )
                assert status == 403, f"GET {get_path} with Host={bad_host!r} got {status}"
                assert "error" in json.loads(body)

            status, body = _raw_http_request(
                base_url,
                "/api/chat",
                method="POST",
                headers={"Host": bad_host, "Content-Type": "application/json"},
                body=b'{"message": "hi"}',
            )
            assert status == 403, f"POST /api/chat with Host={bad_host!r} got {status}"
            assert "error" in json.loads(body)

        # 完全缺失 Host 头、重复双 Host 头以及 HTTP/0.9 原始请求同样受控返回 403 且不崩溃
        for bad_headers, use_omit in (([], True), ([("Host", f"127.0.0.1:{port}"), ("Host", f"localhost:{port}")], False)):
            status, body = _raw_http_request(
                base_url,
                "/api/memory",
                method="GET",
                headers=bad_headers,
                omit_host=use_omit,
            )
            assert status == 403
            assert "error" in json.loads(body)

        raw_http09_resp = _raw_socket_request(base_url, b"GET /api/memory\r\n")
        http09_json = json.loads(raw_http09_resp.decode("utf-8"))
        assert "error" in http09_json and "overview" not in http09_json

        # 显式验证 dict 类型 headers（无 get_all 方法，模拟 HTTP/0.9 空 dict）也能平稳返回 403 JSON 而不抛 AttributeError
        fake_handler = server.RequestHandlerClass.__new__(server.RequestHandlerClass)
        fake_handler.headers = {}
        fake_handler.server = server
        fake_handler.request_version = "HTTP/0.9"
        fake_handler.requestline = "GET /api/memory"
        fake_handler.wfile = io.BytesIO()
        assert fake_handler._is_json_content_type() is False
        assert fake_handler._check_request_boundary(check_origin=True) is False
        assert "error" in json.loads(fake_handler.wfile.getvalue().decode("utf-8"))

        # 合法回环 Host（127.0.0.1 / localhost 大小写混合 / [::1]）放行
        for good_host in (f"127.0.0.1:{port}", f"LOCALHOST:{port}", f"[::1]:{port}"):
            status, body = _raw_http_request(
                base_url,
                "/api/memory",
                method="GET",
                headers={"Host": good_host},
            )
            assert status == 200
            assert "overview" in json.loads(body)

        status, body = _raw_http_request(
            base_url,
            "/api/chat",
            method="POST",
            headers={"Host": f"localhost:{port}", "Content-Type": "application/json"},
            body=b'{"message": "hello"}',
        )
        assert status == 200
        assert json.loads(body)["reply"] == "Host 合法"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)
        app.close()


# 测试 web_ui.html 前端所有 POST fetch 请求均显式携带 Content-Type: application/json，且允许集合支持 80 端口与非回环显式 host
def test_web_ui_fetch_headers_and_allowed_targets_rules() -> None:
    import re
    from scripts.web_chat import _allowed_hosts_and_origins, _parse_bind_host

    html = (Path(__file__).resolve().parent.parent / "scripts" / "web_ui.html").read_text(encoding="utf-8")
    post_fetches = re.findall(r'fetch\([^)]+method:\s*"POST"[^}]+\}', html, flags=re.DOTALL)
    assert len(post_fetches) >= 10
    for snippet in post_fetches:
        if '"/api/uploads"' in snippet:
            assert '"X-Filename"' in snippet and '"Content-Type"' in snippet, (
                f"/api/uploads POST fetch 必须携带 X-Filename 与 Content-Type：{snippet}"
            )
        else:
            assert "application/json" in snippet, f"POST fetch 缺少 application/json 请求头：{snippet}"
    assert "auth_fetch(" in html and "Authorization" in html
    assert "advancedOptions.open = true" in html
    assert "AbortController" in html

    # 未压缩 IPv6 字面量自动按 RFC 5952 规范化为压缩格式
    assert _parse_bind_host("[0:0:0:0:0:0:0:1]") == ("::1", True)

    # 80 端口兼容无端口与显式 :80
    hosts_80, origins_80 = _allowed_hosts_and_origins("127.0.0.1", 80)
    assert {"127.0.0.1", "127.0.0.1:80", "localhost", "localhost:80", "[::1]", "[::1]:80"} <= hosts_80
    assert {"http://127.0.0.1", "http://127.0.0.1:80", "http://localhost", "http://[::1]:80"} <= origins_80

    # 非回环显式 host 仅允许配置 host:port 及其同源 Origin，并支持 extra_host 合并展开
    hosts_lan, origins_lan = _allowed_hosts_and_origins("192.168.1.50", 8765, extra_host="10.0.0.8")
    assert {"192.168.1.50:8765", "10.0.0.8:8765"} <= hosts_lan
    assert {"http://192.168.1.50:8765", "http://10.0.0.8:8765"} <= origins_lan
    assert "attacker.dns-rebind.tld:8765" not in hosts_lan

    # 存在 IPv6 回环时允许 ::1 绑定与 [::1]:<port>
    hosts_v6, origins_v6 = _allowed_hosts_and_origins("0:0:0:0:0:0:0:1", 8765)
    assert {"127.0.0.1:8765", "localhost:8765", "[::1]:8765"} == hosts_v6
    assert {"http://127.0.0.1:8765", "http://localhost:8765", "http://[::1]:8765"} == origins_v6

    # 如本机支持 IPv6 回环则实测 ::1 绑定启停与 [::1]:<port> Host/Origin 放行及 X-Content-Type-Options: nosniff
    try:
        probe = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        probe.bind(("::1", 0))
        probe.close()
    except OSError:
        return

    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_root = Path(tmpdir)
        app, _cfg, server, thread, _url = _start_security_test_server(tmp_root, host="::1")
        port = server.server_port
        try:
            conn = http.client.HTTPConnection("::1", port, timeout=5)
            try:
                conn.request(
                    "GET",
                    "/api/status",
                    headers={"Host": f"[::1]:{port}", "Origin": f"http://[::1]:{port}"},
                )
                resp = conn.getresponse()
                assert resp.status == 200
                assert resp.headers.get("X-Content-Type-Options") == "nosniff"
                assert json.loads(resp.read().decode("utf-8"))["status"] == "ok"
            finally:
                conn.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3.0)
            app.close()


# 测试响应安全头、socket 超时配置、SSE 断连立即释放锁回滚、非回环绑定警告与 Bearer Token 鉴权
def test_web_chat_security_headers_sse_closing_non_loopback_warn_and_bearer_auth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import time
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    from personal_assistant.ai import StreamDone, TextDelta
    from scripts.web_chat import _is_loopback_host, _warn_if_non_loopback, main as web_main

    # 1. 验证安全响应头（HTML 与 JSON）与 WebChatHandler.timeout == 30
    llm = WebTestLLM(
        [
            (AssistantMessage.from_text("ok", stop_reason="stop"), None),
        ]
    )
    app, _cfg_dir, server, thread, base_url = _start_security_test_server(tmp_path, llm=llm)
    try:
        assert getattr(server.RequestHandlerClass, "timeout", None) == 30
        parsed = urlparse(base_url)
        conn = http.client.HTTPConnection(str(parsed.hostname), int(parsed.port or 80), timeout=5)
        try:
            conn.request("GET", "/", headers={"Host": f"127.0.0.1:{parsed.port}"})
            html_resp = conn.getresponse()
            _ = html_resp.read()
            assert html_resp.status == 200
            assert html_resp.headers.get("X-Content-Type-Options") == "nosniff"
            assert html_resp.headers.get("X-Frame-Options") == "DENY"
            assert html_resp.headers.get("Content-Security-Policy") == "frame-ancestors 'none'"

            conn.request("GET", "/api/status", headers={"Host": f"127.0.0.1:{parsed.port}"})
            api_resp = conn.getresponse()
            _ = api_resp.read()
            assert api_resp.status == 200
            assert api_resp.headers.get("X-Content-Type-Options") == "nosniff"
            assert api_resp.headers.get("X-Frame-Options") == "DENY"
            assert api_resp.headers.get("Content-Security-Policy") == "frame-ancestors 'none'"
        finally:
            conn.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)
        app.close()

    # 2. 验证 /api/chat/stream 客户端断连后 contextlib.closing 确定性触发生成器 finally 回滚与锁释放
    first_chunk_sent = threading.Event()
    second_chunk_gate = threading.Event()

    # 控制流式吐帧节奏：首帧后调用 remember_fact 暂存并在第二帧前等待门栓，随后恢复正常对话
    class SlowDisconnectLLM:
        last_usage: TokenUsage | None = None

        # 初始化脚本步数
        def __init__(self) -> None:
            self._step = 0

        # 同步响应入口（用于断连恢复后的下一轮对话）
        def complete(
            self,
            context: Context,
            options: StreamOptions | None = None,
        ) -> AssistantMessage:
            del context, options
            return AssistantMessage.from_text("恢复后正常", stop_reason="stop")

        # 流式响应：第 1 步调 remember_fact，第 2 步先吐 1 帧后卡住等待客户端断开
        def stream(
            self,
            context: Context,
            options: StreamOptions | None = None,
        ) -> Iterator[AssistantMessageEvent]:
            del context, options
            self._step += 1
            if self._step == 1:
                msg = AssistantMessage(
                    blocks=(ToolCall(id="c_rem", name="remember_fact", arguments="{}"),),
                    stop_reason="toolUse",
                )
                yield StreamDone(reason="toolUse", message=msg)
                return
            if self._step == 2:
                yield TextDelta(content_index=0, text="第一段")
                first_chunk_sent.set()
                second_chunk_gate.wait(timeout=3.0)
                yield TextDelta(content_index=0, text="第二段")
                time.sleep(0.05)
                yield TextDelta(content_index=0, text="第三段")
                yield StreamDone(reason="stop", message=AssistantMessage.from_text("第一段第二段第三段", stop_reason="stop"))
                return
            yield TextDelta(content_index=0, text="恢复后正常")
            yield StreamDone(reason="stop", message=AssistantMessage.from_text("恢复后正常", stop_reason="stop"))

    sse_app = AssistantApp(data_root=tmp_path / "sse_data", llm=SlowDisconnectLLM())
    sse_srv = create_web_server(sse_app, host="127.0.0.1", port=0)
    sse_thread = threading.Thread(target=sse_srv.serve_forever, daemon=True)
    sse_thread.start()
    try:
        sse_url = f"http://127.0.0.1:{sse_srv.server_port}"
        sock = socket.create_connection(("127.0.0.1", sse_srv.server_port), timeout=5)
        body = json.dumps({"message": "记住，断连测试不应保留", "chat_id": "sse-drop"}).encode("utf-8")
        req_raw = (
            f"POST /api/chat/stream HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{sse_srv.server_port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("utf-8") + body
        sock.sendall(req_raw)
        assert first_chunk_sent.wait(timeout=3.0)
        # 读到前几帧后立即暴力关闭客户端 socket，再放行第二帧触发服务端 BrokenPipeError
        _ = sock.recv(4096)
        sock.close()
        second_chunk_gate.set()

        # 等待服务端关闭生成器后验证 facts.md 已回滚、同 chat_id 可立即再次对话且锁引用计数归零
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if "(turn#" not in sse_app.memory.read_recent_facts():
                break
            time.sleep(0.02)
        res_next = sse_app.chat("断开后恢复对话", chat_id="sse-drop")
        assert res_next["reply"] == "恢复后正常"
        assert "断连测试不应保留" not in sse_app.memory.read_recent_facts()
        assert sse_app.session_runtime.ref_count("sse-drop") == 0
    finally:
        second_chunk_gate.set()
        sse_srv.shutdown()
        sse_srv.server_close()
        sse_thread.join(timeout=3.0)
        sse_app.close()

    # 3. 非回环绑定检测与 stderr 安全警告
    assert _is_loopback_host("127.0.0.1") is True
    assert _is_loopback_host("localhost") is True
    assert _is_loopback_host("::1") is True
    assert _is_loopback_host("0.0.0.0") is False
    assert _is_loopback_host("::") is False
    assert _is_loopback_host("192.168.1.50") is False

    _warn_if_non_loopback("127.0.0.1")
    assert capsys.readouterr().err == ""
    _warn_if_non_loopback("0.0.0.0")
    warn_err = capsys.readouterr().err
    assert "警告" in warn_err and "0.0.0.0" in warn_err

    # 4. Bearer Token 鉴权（环境变量 MY_HELPER_WEB_TOKEN 与显式 auth_token / CLI --auth-token）
    monkeypatch.setenv("MY_HELPER_WEB_TOKEN", "env-secret-token")
    auth_app = AssistantApp(data_root=tmp_path / "auth_data", llm=WebTestLLM([]))
    auth_srv = create_web_server(auth_app, host="127.0.0.1", port=0)
    auth_thread = threading.Thread(target=auth_srv.serve_forever, daemon=True)
    auth_thread.start()
    try:
        auth_base = f"http://127.0.0.1:{auth_srv.server_port}"
        # 静态首页 HTML 壳不含用户数据，允许浏览器免认证加载再由前端携带 Bearer Token 访问 /api/*
        with urlopen(Request(f"{auth_base}/"), timeout=5) as index_resp:
            assert index_resp.status == 200
            assert "text/html" in (index_resp.headers.get("Content-Type") or "")
        for path in ("/api/status", "/api/memory", "/api/models", "/api/history"):
            with pytest.raises(HTTPError) as no_tok_err:
                urlopen(Request(f"{auth_base}{path}"), timeout=5)
            assert no_tok_err.value.code == 401
            with pytest.raises(HTTPError) as bad_tok_err:
                urlopen(Request(f"{auth_base}{path}", headers={"Authorization": "Bearer wrong"}), timeout=5)
            assert bad_tok_err.value.code == 401
            # 含非 ASCII 字节（0x80..0xFF）的 Authorization 头必须优雅返回 401 JSON 而绝不抛 TypeError 断连
            non_ascii_status, non_ascii_body = _raw_http_request(
                auth_base,
                path,
                method="GET",
                headers={"Authorization": "Bearer \x80\xff"},
            )
            assert non_ascii_status == 401
            assert "error" in json.loads(non_ascii_body)
            with urlopen(
                Request(f"{auth_base}{path}", headers={"Authorization": "Bearer env-secret-token"}),
                timeout=5,
            ) as ok_resp:
                assert ok_resp.status == 200
    finally:
        auth_srv.shutdown()
        auth_srv.server_close()
        auth_thread.join(timeout=3.0)
        auth_app.close()

    # 验证 main() 支持 --auth-token 并在非回环绑定时输出警告
    monkeypatch.delenv("MY_HELPER_WEB_TOKEN", raising=False)
    captured_srv: dict[str, object] = {}

    # 拦截真实 HTTP 服务启动以在单测内验证 CLI 参数解析与告警逻辑
    class _FakeServer:
        server_port = 8765

        # 立即返回而不阻塞事件循环
        def serve_forever(self) -> None:
            return None

        # 空关闭方法
        def server_close(self) -> None:
            return None

        # 空停机通知方法
        def shutdown(self) -> None:
            return None

    # 记录 create_web_server 入参
    def _fake_create_server(
        app_obj,
        host: str = "127.0.0.1",
        port: int = 8765,
        *,
        auth_token: str | None = None,
        auth_store: object = None,
        proactive_runtime: object = None,
        public_port: int | None = None,
    ):
        del app_obj, auth_store, proactive_runtime, public_port
        captured_srv["host"] = host
        captured_srv["auth_token"] = auth_token
        return _FakeServer()

    monkeypatch.setattr("scripts.web_chat.build_app", lambda **kw: auth_app)
    monkeypatch.setattr("scripts.web_chat.create_web_server", _fake_create_server)
    monkeypatch.setattr(auth_app, "close", lambda: None)
    web_main(["--host", "0.0.0.0", "--port", "0", "--auth-token", "cli-secret-999"])
    cli_err = capsys.readouterr().err
    assert "警告" in cli_err and "0.0.0.0" in cli_err
    assert captured_srv == {"host": "0.0.0.0", "auth_token": "cli-secret-999"}


# 发送原始 HTTP 请求并返回 (状态码, 响应头列表, 响应正文) 以校验 Set-Cookie 等精确响应头
def _raw_http_request_with_headers(
    base_url: str,
    path: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | Sequence[tuple[str, str]] | None = None,
    body: bytes | None = None,
) -> tuple[int, list[tuple[str, str]], str]:
    parsed = urlparse(base_url)
    assert parsed.hostname is not None and parsed.port is not None
    header_items = list(headers.items()) if isinstance(headers, dict) else list(headers or ())
    conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=5)
    try:
        skip_host = any(k.lower() == "host" for k, _ in header_items)
        conn.putrequest(method, path, skip_host=skip_host)
        for key, value in header_items:
            conn.putheader(key, value)
        if body is not None and not any(k.lower() == "content-length" for k, _ in header_items):
            conn.putheader("Content-Length", str(len(body)))
        conn.endheaders(body)
        resp = conn.getresponse()
        return resp.status, list(resp.getheaders()), resp.read().decode("utf-8")
    finally:
        conn.close()


# 测试一次性登录票据换 HttpOnly Cookie、重放 401、未授权拦截、Bearer 互通、退出清 Cookie 与 public_port 放行
def test_web_chat_ticket_cookie_auth_handshake_logout_and_public_port(tmp_path: Path) -> None:
    from personal_assistant.assistant.web_auth import SESSION_COOKIE_NAME, WebAuthStore

    data_root = tmp_path / "data"
    app = AssistantApp(data_root=data_root, llm=WebTestLLM([]))
    auth_store = WebAuthStore(data_root)
    server = create_web_server(
        app,
        host="127.0.0.1",
        port=0,
        auth_store=auth_store,
        public_port=9123,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    try:
        # 1. /api/auth/status 免认证可读且绝不泄漏模型/记忆/密钥信息
        status, _hdrs, body = _raw_http_request_with_headers(base_url, "/api/auth/status")
        assert status == 200
        auth_state = json.loads(body)
        assert auth_state == {"auth_required": True, "authenticated": False}

        # 2. 受保护接口未认证均返回 401
        for protected_get in ("/api/status", "/api/telegram", "/api/watch", "/api/jobs"):
            st_code, _h, _b = _raw_http_request_with_headers(base_url, protected_get)
            assert st_code == 401, f"{protected_get} expected 401, got {st_code}"

        # 3. 签发一次性票据并换取 HttpOnly Cookie，重放必须 401
        ticket = auth_store.issue_ticket()
        st_code, hdrs, body = _raw_http_request_with_headers(
            base_url,
            "/api/auth/ticket",
            method="POST",
            headers={"Content-Type": "application/json"},
            body=json.dumps({"ticket": ticket}).encode("utf-8"),
        )
        assert st_code == 200
        assert json.loads(body) == {"ok": True}
        set_cookies = [v for k, v in hdrs if k.lower() == "set-cookie"]
        assert len(set_cookies) == 1
        assert f"{SESSION_COOKIE_NAME}=" in set_cookies[0]
        assert "HttpOnly" in set_cookies[0] and "SameSite=Lax" in set_cookies[0] and "Path=/" in set_cookies[0]
        cookie_pair = set_cookies[0].split(";", 1)[0]

        # 重放同一票据必返回 401
        replay_status, _h, _b = _raw_http_request_with_headers(
            base_url,
            "/api/auth/ticket",
            method="POST",
            headers={"Content-Type": "application/json"},
            body=json.dumps({"ticket": ticket}).encode("utf-8"),
        )
        assert replay_status == 401

        # 跨站换票被 403 拦截
        csrf_status, _h, _b = _raw_http_request_with_headers(
            base_url,
            "/api/auth/ticket",
            method="POST",
            headers={"Content-Type": "application/json", "Origin": "https://evil.example"},
            body=json.dumps({"ticket": auth_store.issue_ticket()}).encode("utf-8"),
        )
        assert csrf_status == 403

        # 4. 携带 Cookie 访问 /api/auth/status 与 /api/status 全部成功
        st_code, _h, body = _raw_http_request_with_headers(
            base_url,
            "/api/auth/status",
            headers={"Cookie": cookie_pair},
        )
        assert st_code == 200 and json.loads(body) == {"auth_required": True, "authenticated": True}

        st_code, _h, body = _raw_http_request_with_headers(
            base_url,
            "/api/status",
            headers={"Cookie": cookie_pair},
        )
        assert st_code == 200 and json.loads(body)["status"] == "ok"

        # 5. public_port=9123 对应的宿主机映射 Host/Origin 放行，其它未声明端口仍 403
        st_pub, _h, _b = _raw_http_request_with_headers(
            base_url,
            "/api/status",
            headers={
                "Host": "127.0.0.1:9123",
                "Origin": "http://127.0.0.1:9123",
                "Cookie": cookie_pair,
            },
        )
        assert st_pub == 200
        st_bad_port, _h, _b = _raw_http_request_with_headers(
            base_url,
            "/api/status",
            headers={"Host": "127.0.0.1:9999", "Cookie": cookie_pair},
        )
        assert st_bad_port == 403

        # 6. 携带主密钥 Bearer Token 同样通过鉴权
        master_secret = (data_root / "state" / "web_auth.token").read_text(encoding="utf-8").strip()
        st_bearer, _h, _b = _raw_http_request_with_headers(
            base_url,
            "/api/status",
            headers={"Authorization": f"Bearer {master_secret}"},
        )
        assert st_bearer == 200

        # 7. POST /api/auth/logout 下发 Max-Age=0 清空 Cookie
        st_out, out_hdrs, out_body = _raw_http_request_with_headers(
            base_url,
            "/api/auth/logout",
            method="POST",
            headers={"Content-Type": "application/json", "Cookie": cookie_pair},
            body=b"{}",
        )
        assert st_out == 200 and json.loads(out_body) == {"ok": True}
        clear_cookies = [v for k, v in out_hdrs if k.lower() == "set-cookie"]
        assert len(clear_cookies) == 1 and "Max-Age=0" in clear_cookies[0]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)
        app.close()


# 测试 Telegram 连通测试/热启停/留空保留已存 Token、WATCH.md 编辑与防软链以及 /api/jobs 查询取消
def test_web_chat_telegram_hot_reload_watch_and_jobs_endpoints(tmp_path: Path) -> None:
    import http.server
    import os
    import stat

    from personal_assistant.assistant.proactive_runtime import ProactiveRuntime

    sent_messages: list[dict[str, object]] = []

    # 模拟回环 Telegram Bot API（支持 getMe、sendMessage 与非阻塞 getUpdates）
    class _MockTgHandler(http.server.BaseHTTPRequestHandler):
        # 静音测试日志
        def log_message(self, format: str, *args: object) -> None:
            del format, args

        # 处理回环 Bot API POST 请求
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b"{}"
            payload = json.loads(raw.decode("utf-8")) if raw else {}
            if self.path.endswith("/getMe"):
                resp_obj: dict[str, object] = {
                    "ok": True,
                    "result": {"id": 42, "username": "mock_web_bot", "first_name": "Mock"},
                }
            elif self.path.endswith("/sendMessage"):
                sent_messages.append(payload)
                resp_obj = {"ok": True, "result": {"message_id": 1}}
            else:
                resp_obj = {"ok": True, "result": []}
            encoded = json.dumps(resp_obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    tg_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockTgHandler)
    tg_thread = threading.Thread(target=tg_srv.serve_forever, daemon=True)
    tg_thread.start()
    tg_api_base = f"http://127.0.0.1:{tg_srv.server_port}"

    data_root = tmp_path / "data"
    user_cfg_dir = data_root / "config"
    app = AssistantApp(data_root=data_root, user_config_dir=user_cfg_dir, llm=WebTestLLM([]))
    runtime = ProactiveRuntime(app)
    server = create_web_server(app, host="127.0.0.1", port=0, proactive_runtime=runtime)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"

    try:
        # 1. 初始 Telegram 状态为 not_configured
        st, body = _http_request(f"{base_url}/api/telegram")
        assert st == 200
        tg_info = json.loads(body)
        assert tg_info["available"] is True and tg_info["state"] == "not_configured"

        # 2. 测试连通（含发送测试消息），响应绝不回显明文 Token
        secret_tok = "123456:WEB-TEST-TOKEN-SECRET"
        st, body = _http_request(
            f"{base_url}/api/telegram/test",
            method="POST",
            body={
                "bot_token": secret_tok,
                "allowed_chat_id": "88888",
                "api_base": tg_api_base,
                "send_test_message": True,
            },
        )
        assert st == 200
        assert secret_tok not in body
        test_res = json.loads(body)
        assert test_res["ok"] is True and test_res["bot_username"] == "mock_web_bot"
        assert test_res["test_message_sent"] is True
        assert len(sent_messages) == 1

        # 3. 保存并热启动主动值班守护，确认 0600 落盘且无明文回显
        st, body = _http_request(
            f"{base_url}/api/telegram/setup",
            method="POST",
            body={
                "bot_token": secret_tok,
                "allowed_chat_id": "88888",
                "api_base": tg_api_base,
                "enabled": True,
                "poll_timeout": 1,
                "watch_interval": 0,
                "daily_review_time": "",
            },
        )
        assert st == 200
        assert secret_tok not in body
        setup_res = json.loads(body)
        assert setup_res["ok"] is True and setup_res["telegram"]["state"] == "running"
        assert setup_res["telegram"]["bot_username"] == "mock_web_bot"
        assert stat.S_IMODE((user_cfg_dir / "telegram.json").stat().st_mode) == 0o600

        # 4. 留空 bot_token 切换停用与修改 daily_review_time，自动保留已存 Token
        st, body = _http_request(
            f"{base_url}/api/telegram/setup",
            method="POST",
            body={
                "bot_token": "",
                "enabled": False,
                "daily_review_time": "22:15",
            },
        )
        assert st == 200
        assert secret_tok not in body
        paused = json.loads(body)["telegram"]
        assert paused["state"] == "disabled"
        assert paused["daily_review_time"] == "22:15"
        assert paused["config_redacted"]["token_configured"] is True

        # 留空 bot_token 调用 /api/telegram/test 亦自动复用已存 Token
        st, body = _http_request(
            f"{base_url}/api/telegram/test",
            method="POST",
            body={"api_base": tg_api_base},
        )
        assert st == 200 and json.loads(body)["ok"] is True

        # 5. WATCH.md 读写、64KB 上限与防软链校验
        st, body = _http_request(f"{base_url}/api/watch")
        assert st == 200
        watch_data = json.loads(body)
        assert set(watch_data) >= {"watch_md", "inbox_md", "day_log", "today", "summary"}

        st, body = _http_request(
            f"{base_url}/api/watch/instructions",
            method="POST",
            body={"content": "# 嘱托清单\n- 留意论文截止日 (until: 2026-12-31)\n"},
        )
        assert st == 200
        assert "留意论文截止日" in json.loads(body)["watch_md"]
        assert "留意论文截止日" in app.watch_store.read_watch_instructions()

        # 超过 64KB 拒绝写入
        st, _body = _http_request(
            f"{base_url}/api/watch/instructions",
            method="POST",
            body={"content": "x" * (64 * 1024 + 1)},
        )
        assert st == 400

        # 符号链接替换 WATCH.md 时严格拒绝且绝不篡改目标文件
        outside_target = tmp_path / "outside.md"
        outside_target.write_text("do-not-touch", encoding="utf-8")
        app.watch_store.watch_file.unlink()
        os.symlink(outside_target, app.watch_store.watch_file)
        st, _body = _http_request(
            f"{base_url}/api/watch/instructions",
            method="POST",
            body={"content": "pwned"},
        )
        assert st == 400
        assert outside_target.read_text(encoding="utf-8") == "do-not-touch"
        app.watch_store.watch_file.unlink()

        # 6. /api/jobs 查询与取消
        job = app.schedule_store.add_job(
            chat_id="telegram:88888",
            kind="notify",
            schedule_type="daily",
            spec="09:00",
            payload="晨间复习提醒",
        )
        st, body = _http_request(f"{base_url}/api/jobs")
        assert st == 200
        jobs = json.loads(body)["jobs"]
        assert len(jobs) == 1 and jobs[0]["job_id"] == job.job_id and jobs[0]["status"] == "active"

        st, body = _http_request(
            f"{base_url}/api/jobs/cancel",
            method="POST",
            body={"job_id": job.job_id},
        )
        assert st == 200 and json.loads(body)["job"]["status"] == "cancelled"

        # 重复取消返回 400，未知任务返回 404
        st, _ = _http_request(f"{base_url}/api/jobs/cancel", method="POST", body={"job_id": job.job_id})
        assert st == 400
        st, _ = _http_request(f"{base_url}/api/jobs/cancel", method="POST", body={"job_id": "job-missing"})
        assert st == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)
        runtime.close()
        app.close()
        tg_srv.shutdown()
        tg_srv.server_close()
        tg_thread.join(timeout=3.0)


# 测试 --login-url 免启动全应用即时出链，以及 --require-auth + --enable-proactive 零配置启动与 SIGTERM 优雅退场
def test_web_chat_cli_login_url_and_sigterm_graceful_shutdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import signal
    import subprocess
    import sys
    import time

    from personal_assistant.assistant.web_auth import WebAuthStore
    from scripts.web_chat import main as web_main

    data_dir = tmp_path / "cli_data"

    # 1. --login-url 绝不触发 build_app，直接按 --public-port 打印 10 分钟一次性登录链接并返回 0
    monkeypatch.setattr(
        "scripts.web_chat.build_app",
        lambda **_kw: (_ for _ in ()).throw(AssertionError("--login-url 不应触发 build_app")),
    )
    rc = web_main(["--data-dir", str(data_dir), "--login-url", "--public-port", "9001"])
    assert rc == 0
    out = capsys.readouterr().out.strip()
    assert out.startswith("http://127.0.0.1:9001/#t=")
    ticket = out.split("#t=", 1)[1]
    assert WebAuthStore(data_dir).redeem_ticket(ticket) is not None

    # 2. 真实子进程运行 --require-auth --enable-proactive（零配置不崩、打印登录链接、SIGTERM 优雅 0 退出）
    repo_root = Path(__file__).resolve().parent.parent
    probe_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe_sock.bind(("127.0.0.1", 0))
    free_port = probe_sock.getsockname()[1]
    probe_sock.close()

    env = dict(os.environ)
    env["MY_HELPER_DATA"] = str(data_dir)
    env["MY_HELPER_CONFIG"] = str(repo_root / "config")
    env["MY_HELPER_USER_CONFIG"] = str(data_dir / "config")
    env["MY_HELPER_WEB_TOKEN"] = ""
    env["TELEGRAM_BOT_TOKEN"] = ""
    env["TELEGRAM_ALLOWED_CHAT_ID"] = ""
    proc = subprocess.Popen(
        [
            sys.executable,
            str(repo_root / "scripts" / "web_chat.py"),
            "--host",
            "127.0.0.1",
            "--port",
            str(free_port),
            "--require-auth",
            "--enable-proactive",
        ],
        cwd=repo_root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 8.0
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                break
            try:
                st, body = _http_request(f"http://127.0.0.1:{free_port}/api/auth/status")
                if st == 200 and json.loads(body) == {"auth_required": True, "authenticated": False}:
                    ready = True
                    break
            except OSError:
                time.sleep(0.05)
        if not ready:
            out_err = proc.stderr.read() if proc.stderr else ""
            raise AssertionError(f"子进程未就绪，returncode={proc.poll()}\nstderr={out_err}")
        t0 = time.monotonic()
        proc.send_signal(signal.SIGTERM)
        stdout_text, stderr_text = proc.communicate(timeout=5.0)
        elapsed = time.monotonic() - t0
        assert proc.returncode == 0, f"SIGTERM 退出码非 0：{proc.returncode}\nstderr={stderr_text}"
        assert elapsed < 4.0
        assert f"http://127.0.0.1:{free_port}/#t=" in stderr_text
        assert "My Helper" in stdout_text
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.0)


# 测试 web_ui.html 前端契约：零外部 CDN、无 window.prompt、#t= 自动登录与清 hash、首次零配置填 Key 引导、三标签主动面板与 JS 语法校验
def test_web_ui_onboarding_ticket_login_and_proactive_panel_contracts() -> None:
    import re
    import shutil
    import subprocess

    html = (Path(__file__).resolve().parent.parent / "scripts" / "web_ui.html").read_text(encoding="utf-8")

    # 1. 零外部 CDN 与远程脚本/样式引用，零 window.prompt
    assert re.search(r"<(?:script|link)\b[^>]*(?:src|href)\s*=\s*[\"']https?://", html, flags=re.IGNORECASE) is None
    assert "@import" not in html
    for bad_cdn in ("cdn.jsdelivr.net", "unpkg.com", "cdnjs.cloudflare.com", "fonts.googleapis.com", "window.prompt"):
        assert bad_cdn not in html, f"web_ui.html 禁止出现 {bad_cdn!r}"

    # 2. #t= 自动登录、history.replaceState 立即清 hash、登录卡片与命令行提示、登出与 Cookie 接口
    for required in (
        "history.replaceState",
        "/api/auth/status",
        "/api/auth/ticket",
        "/api/auth/logout",
        "docker compose exec my-helper python scripts/web_chat.py --login-url",
        "欢迎使用：只需填一个模型 API Key 即可开聊",
        "主动值班与设置",
        "模型配置",
        "Telegram 主动值班",
        "嘱托与待看",
        "/api/telegram",
        "/api/telegram/test",
        "/api/telegram/setup",
        "host.docker.internal",
        "/api/watch",
        "/api/watch/instructions",
        "/api/jobs",
        "/api/jobs/cancel",
        "proxyDirty",
        "jobsMsg",
        "值班巡检间隔不能为空",
    ):
        assert required in html, f"web_ui.html 缺少预期前端能力锚点：{required!r}"

    # 3. 若本机安装 node，校验完整内联脚本无语法错误并验证票据提取纯函数行为
    if shutil.which("node") is not None:
        match = re.search(r"<script>([\s\S]*)</script>", html)
        assert match is not None
        js_code = match.group(1)
        syntax_check = subprocess.run(
            ["node", "-e", "new Function(require('fs').readFileSync(0, 'utf8')); console.log('JS_SYNTAX_OK');"],
            input=js_code,
            capture_output=True,
            text=True,
            check=False,
        )
        assert syntax_check.returncode == 0, f"web_ui.html JS 语法校验失败：{syntax_check.stderr}"
        assert "JS_SYNTAX_OK" in syntax_check.stdout

        # 验证票据提取函数对 #t= 与完整登录链接的解析
        fn_start = js_code.index("function extractTicketFromHash(")
        fn_end = js_code.index("async function redeemTicket(")
        probe_script = f"""
const assert = require("node:assert/strict");
{js_code[fn_start:fn_end]}
assert.equal(extractTicketFromHash("#t=abc_123-XYZ"), "abc_123-XYZ");
assert.equal(extractTicketFromHash("#foo=1&t=tok%2B9"), "tok+9");
assert.equal(extractTicketFromHash("#other=1"), "");
assert.equal(extractTicketFromInput("http://127.0.0.1:8765/#t=url_ticket_42"), "url_ticket_42");
assert.equal(extractTicketFromInput("#t=hash_only_99"), "hash_only_99");
assert.equal(extractTicketFromInput("plain-token"), "");
console.log("TICKET_PARSE_OK");
"""
        probe_run = subprocess.run(["node", "-e", probe_script], capture_output=True, text=True, check=False)
        assert probe_run.returncode == 0, f"票据提取函数校验失败：{probe_run.stderr}"
        assert "TICKET_PARSE_OK" in probe_run.stdout


# 回归测试：Latin-1 上标/超长时间戳 Cookie 绝不触发 500、host=0.0.0.0+public_port 边界、--require-auth 与 --auth-token 共存、错误脱敏、503 与 SIGTERM 打断在途流式请求
def test_web_chat_security_hardening_and_sigterm_inflight_stream_regression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import signal
    import time

    from personal_assistant.assistant.proactive_runtime import (
        ProactiveRuntime,
        TelegramStoredConfig,
        save_telegram_config,
    )
    from personal_assistant.assistant.web_auth import SESSION_COOKIE_NAME, WebAuthStore
    from scripts.web_chat import _resolve_public_port, main as web_main

    # 1. 端口校验拒绝 <=0 与 >65535，并由单一 _resolve_public_port 统一处理
    for bad_port in (0, -1, 65536, 99999):
        with pytest.raises(ValueError):
            _resolve_public_port(bad_port)
    monkeypatch.setenv("MY_HELPER_PUBLIC_PORT", "70000")
    with pytest.raises(ValueError):
        _resolve_public_port(None)
    monkeypatch.delenv("MY_HELPER_PUBLIC_PORT", raising=False)

    # 2. host="0.0.0.0" + public_port + auth_store + auth_token 联合安全边界（含异常 Cookie 零 500）
    data_root = tmp_path / "hard_data"
    user_cfg = data_root / "config"
    app = AssistantApp(data_root=data_root, user_config_dir=user_cfg, llm=WebTestLLM([]))
    auth_store = WebAuthStore(data_root)
    runtime = ProactiveRuntime(app)
    server = create_web_server(
        app,
        host="0.0.0.0",
        port=0,
        auth_token="explicit-bearer-token",
        auth_store=auth_store,
        proactive_runtime=runtime,
        public_port=9123,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    try:
        # 2a. Latin-1 上标 (\xb2) 与 >4300 位数字 Cookie 绝不触发 HTTP 500
        mac_dummy = "a" * 64
        for evil_cookie in (
            f"{SESSION_COOKIE_NAME}=\xb2.{mac_dummy}",
            f"{SESSION_COOKIE_NAME}=\xb3.{mac_dummy}",
            f"{SESSION_COOKIE_NAME}={'9' * 5000}.{mac_dummy}",
        ):
            st_auth, _h, body_auth = _raw_http_request_with_headers(
                base_url, "/api/auth/status", headers={"Cookie": evil_cookie}
            )
            assert st_auth == 200 and json.loads(body_auth) == {"auth_required": True, "authenticated": False}
            st_api, _h, _b = _raw_http_request_with_headers(
                base_url, "/api/status", headers={"Cookie": evil_cookie}
            )
            assert st_api == 401

        # 2b. 同时支持一次性票据 Cookie 与显式 --auth-token Bearer
        ticket = auth_store.issue_ticket()
        st_tkt, hdrs, _ = _raw_http_request_with_headers(
            base_url,
            "/api/auth/ticket",
            method="POST",
            headers={"Content-Type": "application/json"},
            body=json.dumps({"ticket": ticket}).encode("utf-8"),
        )
        assert st_tkt == 200
        cookie_pair = [v for k, v in hdrs if k.lower() == "set-cookie"][0].split(";", 1)[0]

        for ok_headers in (
            {"Host": "127.0.0.1:9123", "Origin": "http://127.0.0.1:9123", "Cookie": cookie_pair},
            {"Host": "localhost:9123", "Origin": "http://localhost:9123", "Cookie": cookie_pair},
            {"Host": f"127.0.0.1:{server.server_port}", "Authorization": "Bearer explicit-bearer-token"},
        ):
            st_ok, _h, _b = _raw_http_request_with_headers(base_url, "/api/status", headers=ok_headers)
            assert st_ok == 200, f"预期 200，实际 {st_ok}，headers={ok_headers}"

        for bad_headers in (
            {"Host": "evil.example:9123", "Cookie": cookie_pair},
            {"Host": "127.0.0.1:9123", "Origin": "https://evil.example", "Cookie": cookie_pair},
            {"Host": "127.0.0.1:9123", "Sec-Fetch-Site": "cross-site", "Cookie": cookie_pair},
        ):
            st_bad, _h, _b = _raw_http_request_with_headers(base_url, "/api/status", headers=bad_headers)
            assert st_bad == 403, f"预期 403，实际 {st_bad}，headers={bad_headers}"

        # 2c. 留空 bot_token 触发错误与留空 proxy_url 保留带鉴权代理凭据、已关闭 runtime 返回 503 且全程脱敏
        saved_tok = "987654:SAVED-BOT-SECRET-TOKEN"
        saved_proxy = "http://user:proxy-pass-999@127.0.0.1:7890"
        save_telegram_config(
            runtime.config_path,
            TelegramStoredConfig(
                bot_token=saved_tok,
                allowed_chat_id="55555",
                proxy_url=saved_proxy,
                enabled=False,
            ),
        )
        # 留空 bot_token 且不传 proxy_url 修改 daily_review_time，代理账密原样保留
        st_keep, _h, body_keep = _raw_http_request_with_headers(
            base_url,
            "/api/telegram/setup",
            method="POST",
            headers={"Content-Type": "application/json", "Cookie": cookie_pair},
            body=json.dumps({"bot_token": "", "enabled": False, "daily_review_time": "22:30"}).encode("utf-8"),
        )
        assert st_keep == 200 and saved_tok not in body_keep and "proxy-pass-999" not in body_keep
        disk_cfg = json.loads(runtime.config_path.read_text(encoding="utf-8"))
        assert disk_cfg["bot_token"] == saved_tok and disk_cfg["proxy_url"] == saved_proxy

        # 留空 bot_token 但触发校验错误时，响应绝不泄漏已存 bot_token 或代理密码
        st_err, _h, body_err = _raw_http_request_with_headers(
            base_url,
            "/api/telegram/setup",
            method="POST",
            headers={"Content-Type": "application/json", "Cookie": cookie_pair},
            body=json.dumps({"bot_token": "", "daily_review_time": "99:99"}).encode("utf-8"),
        )
        assert st_err == 400 and saved_tok not in body_err and "proxy-pass-999" not in body_err

        # 关闭 runtime 后再调用 /api/telegram/setup 应返回干净 503 JSON
        runtime.close()
        st_closed, _h, body_closed = _raw_http_request_with_headers(
            base_url,
            "/api/telegram/setup",
            method="POST",
            headers={"Content-Type": "application/json", "Cookie": cookie_pair},
            body=json.dumps({"bot_token": "", "enabled": False}).encode("utf-8"),
        )
        assert st_closed == 503 and saved_tok not in body_closed and "error" in json.loads(body_closed)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)
        runtime.close()
        app.close()

    # 2d. 损坏 telegram.json 含疑似令牌时，start_from_saved_or_env 抛出的 ValueError 亦必须已脱敏
    bad_data = tmp_path / "bad_tg_data"
    bad_cfg = bad_data / "config"
    bad_cfg.mkdir(parents=True)
    leaked_probe = "11223344:AAHsecretLeakToken1234567890"
    (bad_cfg / "telegram.json").write_text(
        json.dumps(
            {
                "bot_token": leaked_probe,
                "allowed_chat_id": "123",
                "proxy_url": "ftp://u:p@127.0.0.1:7890",
            }
        ),
        encoding="utf-8",
    )
    bad_app = AssistantApp(data_root=bad_data, user_config_dir=bad_cfg, llm=WebTestLLM([]))
    bad_rt = ProactiveRuntime(bad_app)
    try:
        with pytest.raises(ValueError) as exc_info:
            bad_rt.start_from_saved_or_env()
        assert "u:p@" not in str(exc_info.value) and leaked_probe not in str(exc_info.value)
    finally:
        bad_rt.close()
        bad_app.close()

    # 3. --open --require-auth 自动打开携带 #t= 的登录链接，且 --require-auth + --auth-token 同时启用 auth_store
    opened_urls: list[str] = []
    captured_auth_store: list[object] = []

    # 空 HTTP 服务替身，立即结束 serve_forever
    class _InstantServer:
        server_port = 8765

        # 立即返回
        def serve_forever(self) -> None:
            return None

        # 空停机
        def shutdown(self) -> None:
            return None

        # 空关闭
        def server_close(self) -> None:
            return None

    open_app = AssistantApp(data_root=tmp_path / "open_data", llm=WebTestLLM([]))
    try:
        monkeypatch.setattr("scripts.web_chat.build_app", lambda **_kw: open_app)
        monkeypatch.setattr("scripts.web_chat.webbrowser.open", lambda u: opened_urls.append(u))

        # 捕获 auth_store 与 auth_token 参数
        def _capture_srv(_app, **_kw):
            captured_auth_store.append((_kw.get("auth_store"), _kw.get("auth_token")))
            return _InstantServer()

        monkeypatch.setattr("scripts.web_chat.create_web_server", _capture_srv)
        monkeypatch.setattr(open_app, "close", lambda: None)
        rc_open = web_main(["--require-auth", "--auth-token", "coexist-tok", "--open"])
        assert rc_open == 0
        assert len(captured_auth_store) == 1
        assert captured_auth_store[0][0] is not None and captured_auth_store[0][1] == "coexist-tok"
        assert len(opened_urls) == 1 and opened_urls[0].startswith("http://127.0.0.1:8765/#t=")
    finally:
        AssistantApp.close(open_app)

    # 4. 真 SIGTERM 打断在途阻塞 /api/chat/stream 请求：验证 abort_all 先于 server_close 执行、绝不死锁且 4s 内返回 0
    stream_entered = threading.Event()
    stream_aborted = threading.Event()

    # 模拟长时间阻塞直到收到 AbortSignal 的流式模型
    class _BlockingStreamLLM:
        last_usage: TokenUsage | None = None

        # 阻塞等待 abort_signal 触发后立即抛 StreamAbortedError 退出
        def stream(self, context: Context, options: StreamOptions | None = None) -> Iterator[AssistantMessageEvent]:
            del context
            stream_entered.set()
            sig = options.abort_signal if options is not None else None
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                if sig is not None and sig.aborted:
                    stream_aborted.set()
                    raise StreamAbortedError(sig.reason or "aborted")
                time.sleep(0.02)
            yield StreamDone(reason="stop", message=AssistantMessage.from_text("timeout", stop_reason="stop"))

        # 同步回退
        def complete(self, context: Context, options: StreamOptions | None = None) -> AssistantMessage:
            del context, options
            return AssistantMessage.from_text("ok", stop_reason="stop")

    sig_app = AssistantApp(data_root=tmp_path / "sig_stream_data", llm=_BlockingStreamLLM())
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.bind(("127.0.0.1", 0))
    sig_port = probe.getsockname()[1]
    probe.close()

    # 在主线程运行 web_main，后台线程发流式请求并在进入阻塞后发 SIGTERM
    monkeypatch.setattr("scripts.web_chat.build_app", lambda **_kw: sig_app)
    monkeypatch.setattr("scripts.web_chat.create_web_server", create_web_server)

    req_errors: list[BaseException] = []

    # 后台发起在途流式请求并向当前进程发送 SIGTERM
    def _client_and_sigterm() -> None:
        try:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                try:
                    st_chk, _ = _http_request(f"http://127.0.0.1:{sig_port}/api/auth/status")
                    if st_chk == 200:
                        break
                except OSError:
                    time.sleep(0.02)

            # 发起阻塞流式请求，待进入模型阻塞后再发 SIGTERM
            def _open_stream() -> None:
                try:
                    _raw_http_request(
                        f"http://127.0.0.1:{sig_port}",
                        "/api/chat/stream",
                        method="POST",
                        headers={"Content-Type": "application/json"},
                        body=json.dumps({"message": "阻塞测试", "chat_id": "sig-chat"}).encode("utf-8"),
                    )
                except OSError:
                    pass

            st_th = threading.Thread(target=_open_stream, daemon=True)
            st_th.start()
            assert stream_entered.wait(timeout=4.0), "未进入流式请求阻塞点"
            os.kill(os.getpid(), signal.SIGTERM)
            st_th.join(timeout=4.0)
        except BaseException as exc:  # noqa: BLE001
            req_errors.append(exc)

    driver = threading.Thread(target=_client_and_sigterm, daemon=True)
    driver.start()
    t0 = time.monotonic()
    rc_sig = web_main(["--host", "127.0.0.1", "--port", str(sig_port)])
    elapsed = time.monotonic() - t0
    driver.join(timeout=4.0)
    assert not req_errors, f"SIGTERM 测试驱动异常：{req_errors}"
    assert rc_sig == 0
    assert stream_aborted.is_set(), "SIGTERM 必须通过 abort_all 主动打断在途流式请求"
    assert elapsed < 4.0, f"SIGTERM 停机耗时过长：{elapsed:.2f}s"


# 测试网页端 /api/uploads 上传鉴权与限流、/api/chat(/stream) 附件收发与 /api/workspace/file 防 XSS 安全下载
def test_web_uploads_chat_attachments_and_secure_workspace_file_download(tmp_path: Path) -> None:
    from urllib.parse import quote
    from personal_assistant.ai import UserMessage
    from personal_assistant.assistant.attachments import MAX_ATTACHMENT_BYTES

    repo_root = Path(__file__).resolve().parent.parent
    data_root = tmp_path / "data"
    ws = data_root / "workspace"
    cfg = data_root / "config"
    mem = data_root / "memory"
    for d in (ws / "out", cfg, mem):
        d.mkdir(parents=True)
    (cfg / "models.dsl").write_text("use deepseek sk-web-secret-999\n", encoding="utf-8")
    (mem / "MEMORY.md").write_text("# Private Memory\n", encoding="utf-8")
    (ws / "outside_uploads.txt").write_text("not in uploads\n", encoding="utf-8")
    (ws / "out" / "结果 报告.html").write_text("<script>alert(1)</script><h1>ok</h1>", encoding="utf-8")
    os.symlink(cfg / "models.dsl", ws / "sym_secret.txt")
    os.symlink(cfg, ws / "sym_cfg_dir")
    fifo_path = ws / "block.fifo"
    os.mkfifo(fifo_path)

    seen_prompts: list[str] = []

    # 记录每轮用户输入并在首步调用 send_file 回传工作区文件的测试模型
    class _AttachmentEchoLLM:
        last_usage: TokenUsage | None = None

        # 按轮次先调用 send_file 再输出回复
        def __init__(self) -> None:
            self._step = 0

        # 流式返回工具调用或最终文本
        def stream(self, context: Context, options: StreamOptions | None = None) -> Iterator[AssistantMessageEvent]:
            del options
            if self._step % 2 == 0:
                for m in reversed(context.messages):
                    if isinstance(m, UserMessage):
                        seen_prompts.append(m.content)
                        break
                call = ToolCall(
                    id=f"c_{self._step}",
                    name="send_file",
                    arguments=json.dumps({"path": "out/结果 报告.html", "caption": "导出报表"}),
                )
                msg = AssistantMessage(blocks=(call,), stop_reason="toolUse")
                self._step += 1
                yield StreamDone(reason="toolUse", message=msg)
                return
            reply = f"已处理第 {self._step // 2 + 1} 轮附件"
            msg = AssistantMessage.from_text(reply, stop_reason="stop")
            self._step += 1
            yield TextDelta(content_index=0, text=reply, partial=msg)
            yield StreamDone(reason="stop", message=msg)

    app = AssistantApp(
        data_root=data_root,
        config_path=repo_root / "config" / "tools.json",
        project_root=repo_root,
        llm=_AttachmentEchoLLM(),
        auto_consolidate=False,
        auto_compact=False,
    )
    token = "web-attach-secret-token"
    auth_hdr = {"Authorization": f"Bearer {token}"}
    server = create_web_server(app, host="127.0.0.1", port=0, auth_token=token)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    png_bytes = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDRweb-upload-png"

    try:
        # 1. /api/uploads 鉴权、CSRF、空体与超大 Content-Length 413 守卫
        st_noauth, _ = _raw_http_request(
            base_url, "/api/uploads", method="POST", headers={"X-Filename": "a.png"}, body=png_bytes
        )
        assert st_noauth == 401

        st_csrf, _ = _raw_http_request(
            base_url,
            "/api/uploads",
            method="POST",
            headers={**auth_hdr, "Origin": "https://evil.example", "X-Filename": "a.png"},
            body=png_bytes,
        )
        assert st_csrf == 403

        st_sfs, _ = _raw_http_request(
            base_url,
            "/api/uploads",
            method="POST",
            headers={**auth_hdr, "Sec-Fetch-Site": "cross-site", "X-Filename": "a.png"},
            body=png_bytes,
        )
        assert st_sfs == 403

        st_no_fname, _ = _raw_http_request(
            base_url, "/api/uploads", method="POST", headers=auth_hdr, body=png_bytes
        )
        assert st_no_fname == 400

        st_empty, _ = _raw_http_request(
            base_url, "/api/uploads", method="POST", headers={**auth_hdr, "X-Filename": "a.png"}, body=b""
        )
        assert st_empty == 400

        st_big, _ = _raw_http_request(
            base_url,
            "/api/uploads",
            method="POST",
            headers={
                **auth_hdr,
                "X-Filename": "huge.bin",
                "Content-Length": str(MAX_ATTACHMENT_BYTES + 1),
            },
            body=b"",
        )
        assert st_big == 413

        # 拒绝重复 Content-Length、非法数字/符号 Content-Length 与 Transfer-Encoding
        for bad_hdrs in (
            [("Authorization", f"Bearer {token}"), ("X-Filename", "a.bin"), ("Content-Length", "4"), ("Content-Length", "4")],
            [("Authorization", f"Bearer {token}"), ("X-Filename", "a.bin"), ("Content-Length", "+4")],
            [("Authorization", f"Bearer {token}"), ("X-Filename", "a.bin"), ("Content-Length", "4"), ("Transfer-Encoding", "chunked")],
        ):
            st_bad_cl, _ = _raw_http_request(base_url, "/api/uploads", method="POST", headers=bad_hdrs, body=b"abcd")
            assert st_bad_cl == 400

        # 截断上传（声明 Content-Length=100 但仅写 10 字节即半关闭连接）必须返回 400 且不落盘脏文件
        uploads_before = set((ws / "uploads").rglob("*")) if (ws / "uploads").exists() else set()
        with socket.create_connection(("127.0.0.1", server.server_port), timeout=5) as raw_sock:
            raw_req = (
                f"POST /api/uploads HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{server.server_port}\r\n"
                f"Authorization: Bearer {token}\r\n"
                f"X-Filename: truncated.bin\r\n"
                f"Content-Length: 100\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("ascii") + b"0123456789"
            raw_sock.sendall(raw_req)
            raw_sock.shutdown(socket.SHUT_WR)
            resp_bytes = b""
            while True:
                part = raw_sock.recv(4096)
                if not part:
                    break
                resp_bytes += part
        assert resp_bytes.startswith(b"HTTP/1.0 400") or resp_bytes.startswith(b"HTTP/1.1 400")
        uploads_after = set((ws / "uploads").rglob("*")) if (ws / "uploads").exists() else set()
        assert [p for p in uploads_after - uploads_before if p.is_file()] == []

        # 2. 合法 UTF-8 文件名上传（URL 编码 X-Filename + PNG 魔数检测）
        st_up, up_body = _raw_http_request(
            base_url,
            "/api/uploads",
            method="POST",
            headers={
                **auth_hdr,
                "X-Filename": quote("测试 截图.png"),
                "Content-Type": "application/octet-stream",
            },
            body=png_bytes,
        )
        assert st_up == 200
        meta = json.loads(up_body)
        assert meta["rel_path"].startswith("uploads/")
        assert meta["filename"] == "测试_截图.png"
        assert meta["kind"] == "image"
        assert meta["media_type"] == "image/png"
        assert meta["size_bytes"] == len(png_bytes)

        # 3. POST /api/chat 与 /api/chat/stream 拒绝指向 uploads/ 以外、越界与 ENAMETOOLONG 附件（均返回 400 而非 500/断连）
        for bad_att in (
            ["../config/models.dsl"],
            ["data/memory/MEMORY.md"],
            ["outside_uploads.txt"],
            ["sym_secret.txt"],
            ["uploads/" + ("a" * 300)],
            [123],
        ):
            for endpoint in ("/api/chat", "/api/chat/stream"):
                st_bad_att, _ = _raw_http_request(
                    base_url,
                    endpoint,
                    method="POST",
                    headers={**auth_hdr, "Content-Type": "application/json"},
                    body=json.dumps({"message": "看图", "attachments": bad_att}).encode("utf-8"),
                )
                assert st_bad_att == 400, f"预期 {endpoint} 返回 400，实际 {st_bad_att}（att={bad_att!r}）"

        # 4. POST /api/chat 携带合法已上传附件，校验模型入参提示与返回 files
        st_chat, chat_body = _raw_http_request(
            base_url,
            "/api/chat",
            method="POST",
            headers={**auth_hdr, "Content-Type": "application/json"},
            body=json.dumps({"message": "请分析截图", "chat_id": "web-att-1", "attachments": [meta["rel_path"]]}).encode("utf-8"),
        )
        assert st_chat == 200
        chat_json = json.loads(chat_body)
        assert "data/workspace/uploads/" in seen_prompts[0] and "请分析截图" in seen_prompts[0]
        assert len(chat_json["files"]) == 1
        assert chat_json["files"][0]["rel_path"] == "out/结果 报告.html"
        assert chat_json["files"][0]["caption"] == "导出报表"

        # 5. POST /api/chat/stream 纯附件无文字消息，验证 done SSE 帧携带 files
        st_sse, sse_body = _raw_http_request(
            base_url,
            "/api/chat/stream",
            method="POST",
            headers={**auth_hdr, "Content-Type": "application/json"},
            body=json.dumps({"message": "", "chat_id": "web-att-2", "attachments": [meta["rel_path"]]}).encode("utf-8"),
        )
        assert st_sse == 200
        sse_frames = [
            json.loads(line.removeprefix("data:").strip())
            for line in sse_body.splitlines()
            if line.startswith("data:")
        ]
        done_frame = next(f for f in sse_frames if f["type"] == "done")
        assert len(done_frame["files"]) == 1
        assert done_frame["files"][0]["rel_path"] == "out/结果 报告.html"

        # 6. GET /api/workspace/file 鉴权与防存储型 XSS 安全响应头
        dl_url = f"/api/workspace/file?path={quote('out/结果 报告.html')}"
        st_dl_unauth, _ = _raw_http_request(base_url, dl_url)
        assert st_dl_unauth == 401

        st_dl, dl_hdrs, dl_body = _raw_http_request_with_headers(base_url, dl_url, headers=auth_hdr)
        assert st_dl == 200
        assert dl_body == "<script>alert(1)</script><h1>ok</h1>"
        hdr_map = {k.lower(): v for k, v in dl_hdrs}
        assert hdr_map["x-content-type-options"] == "nosniff"
        assert hdr_map["content-disposition"].startswith("attachment; filename=")
        assert "filename*=UTF-8''" in hdr_map["content-disposition"]
        assert "private" in hdr_map["cache-control"] and "no-store" in hdr_map["cache-control"]
        assert hdr_map["content-type"] == "application/octet-stream"
        assert "default-src 'none'" in hdr_map["content-security-policy"]

        # 7. GET /api/workspace/file 拦截路径穿越、config/memory、软链、中间软链目录与 FIFO
        for bad_q in (
            "",
            "../config/models.dsl",
            "data/config/models.dsl",
            "data/memory/MEMORY.md",
            "sym_secret.txt",
            "sym_cfg_dir/models.dsl",
            "block.fifo",
            "out",
            "does_not_exist.txt",
        ):
            st_bad_dl, bad_dl_body = _raw_http_request(
                base_url,
                f"/api/workspace/file?path={quote(bad_q)}",
                headers=auth_hdr,
            )
            assert st_bad_dl == 400, f"预期拦截下载路径 {bad_q!r}，实际 HTTP {st_bad_dl}"
            assert "sk-web-secret-999" not in bad_dl_body
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)
        app.close()


# 测试 web_ui.html 上传按钮/粘贴图片/下载卡片脚本语法及防 DOM XSS 安全性
def test_web_ui_upload_and_outbound_files_xss_safety() -> None:
    import shutil
    import subprocess

    if shutil.which("node") is None:
        pytest.skip("本机未安装 node，跳过前端附件渲染单测")

    html = (Path(__file__).resolve().parent.parent / "scripts" / "web_ui.html").read_text(encoding="utf-8")
    for marker in ("/api/uploads", "/api/workspace/file", "btnUpload", "fileInput", "pendingAttachments", "renderOutboundFiles"):
        assert marker in html, f"web_ui.html 缺少附件收发标记：{marker}"

    # 1. 全量 <script> 语法校验
    script_start = html.index("<script>") + len("<script>")
    script_end = html.rindex("</script>")
    full_js = html[script_start:script_end]
    chk = subprocess.run(["node", "--check"], input=full_js, capture_output=True, text=True, check=False)
    assert chk.returncode == 0, f"web_ui.html JS 语法错误：{chk.stderr}"

    # 2. 在模拟 DOM 下验证 renderOutboundFiles 对恶意文件名与说明文字绝不执行 HTML 注入（纯 textContent）
    start = html.index("function escapeHtml(")
    end = html.index("async function refreshStatus(")
    js_snippet = html[start:end]
    node_script = f"""
const assert = require("node:assert/strict");
function makeElement(tag) {{
  return {{
    tagName: tag.toUpperCase(),
    className: "",
    textContent: "",
    innerHTML: "",
    attrs: {{}},
    children: [],
    listeners: {{}},
    style: {{}},
    setAttribute(k, v) {{ this.attrs[k] = String(v); }},
    getAttribute(k) {{ return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null; }},
    appendChild(c) {{ this.children.push(c); return c; }},
    insertBefore(n, r) {{ const i = this.children.indexOf(r); if (i === -1) this.children.push(n); else this.children.splice(i, 0, n); return n; }},
    addEventListener(ev, fn) {{ this.listeners[ev] = fn; }},
  }};
}}
const document = {{ createElement: makeElement }};
const chatEl = {{ scrollTop: 0, scrollHeight: 0, appendChild() {{}} }};
const emptyEl = null;
const sessionStorage = {{ getItem() {{ return ""; }} }};
{js_snippet}
const wrap = makeElement("div");
const evilName = '<img src=x onerror=alert(1)>.txt';
const evilCaption = '<script>alert("xss")<\\/script>';
renderOutboundFiles(wrap, [{{
  rel_path: "out/a.txt",
  filename: evilName,
  kind: "file",
  media_type: "text/plain",
  size_bytes: 2048,
  caption: evilCaption,
}}]);
assert.equal(wrap.children.length, 1);
const listEl = wrap.children[0];
assert.equal(listEl.className, "file-cards");
const serialized = JSON.stringify(listEl);
assert(serialized.includes("textContent"), "should populate textContent");
function walkNoInnerHtml(node) {{
  assert.equal(node.innerHTML, "", "file card must never use innerHTML");
  for (const ch of node.children) walkNoInnerHtml(ch);
}}
walkNoInnerHtml(listEl);
const links = [];
function collectLinks(node) {{
  if (node.tagName === "A") links.push(node);
  for (const ch of node.children) collectLinks(ch);
}}
collectLinks(listEl);
assert.equal(links.length, 1);
assert.equal(links[0].href, "/api/workspace/file?path=out%2Fa.txt");
assert.equal(links[0].download, evilName);
console.log("WEB_UI_FILES_XSS_OK");
"""
    proc = subprocess.run(["node", "-e", node_script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Node DOM XSS 校验失败：{proc.stderr or proc.stdout}"
    assert "WEB_UI_FILES_XSS_OK" in proc.stdout


# 测试 POST /api/models/test 与 /api/models/setup 防误填校验、连通成功、401 提示、零密钥泄漏与鉴权/CSRF 守卫
def test_web_chat_models_guard_and_test_endpoint(tmp_path: Path) -> None:
    import http.server

    repo_root = Path(__file__).resolve().parent.parent
    mode_box = {"mode": "ok"}

    # 模拟回环 OpenAI 兼容模型服务
    class _MockModelApiHandler(http.server.BaseHTTPRequestHandler):
        # 静音测试日志
        def log_message(self, format: str, *args: object) -> None:
            del format, args

        # 返回最小 SSE 响应或 401 错误
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 0:
                self.rfile.read(length)
            if mode_box["mode"] == "401":
                err = json.dumps({"error": "bad key raw-web-secret-555"}).encode("utf-8")
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return
            sse = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n'
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Content-Length", str(len(sse)))
            self.end_headers()
            self.wfile.write(sse)

    model_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockModelApiHandler)
    model_thread = threading.Thread(target=model_srv.serve_forever, daemon=True)
    model_thread.start()
    mock_base = f"http://127.0.0.1:{model_srv.server_port}/v1"

    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    (cfg_dir / "tools.json").write_text(
        json.dumps(
            {
                "enabled_tools": ["list_files"],
                "plugins": ["plugins"],
                "files": {"read_roots": ["data/memory"], "write_root": "data/workspace"},
                "commands": [],
            }
        ),
        encoding="utf-8",
    )
    user_cfg_dir = tmp_path / "data" / "config"
    app = AssistantApp(
        data_root=tmp_path / "data",
        config_path=cfg_dir / "tools.json",
        user_config_dir=user_cfg_dir,
        project_root=repo_root,
        auto_consolidate=False,
        auto_compact=False,
    )
    server = create_web_server(app, host="127.0.0.1", port=0, auth_token="web-secret-tok")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    auth_hdr = {
        "Content-Type": "application/json",
        "Authorization": "Bearer web-secret-tok",
    }

    try:
        # 1) 未鉴权 401，跨源/跨站 CSRF 403
        st_unauth, _, _ = _raw_http_request_with_headers(
            base_url,
            "/api/models/test",
            method="POST",
            headers={"Content-Type": "application/json"},
            body=json.dumps({"preset": "ollama", "base_url": mock_base}).encode("utf-8"),
        )
        assert st_unauth == 401

        st_origin, _, _ = _raw_http_request_with_headers(
            base_url,
            "/api/models/test",
            method="POST",
            headers={**auth_hdr, "Origin": "https://evil.example"},
            body=json.dumps({"preset": "ollama", "base_url": mock_base}).encode("utf-8"),
        )
        assert st_origin == 403

        st_site, _, _ = _raw_http_request_with_headers(
            base_url,
            "/api/models/test",
            method="POST",
            headers={**auth_hdr, "Sec-Fetch-Site": "cross-site"},
            body=json.dumps({"preset": "ollama", "base_url": mock_base}).encode("utf-8"),
        )
        assert st_site == 403

        # 2) 防误填校验返回 400（网址/代理、Telegram Token、含空白）且零泄漏
        for endpoint in ("/api/models/setup", "/api/models/test"):
            st_url, _, body_url = _raw_http_request_with_headers(
                base_url,
                endpoint,
                method="POST",
                headers=auth_hdr,
                body=json.dumps({"preset": "deepseek", "api_key": "http://u:secretpass@127.0.0.1:7890"}).encode("utf-8"),
            )
            assert st_url == 400
            assert "代理地址请填在「Telegram 主动值班」里" in body_url
            assert "secretpass" not in body_url

            st_tg, _, body_tg = _raw_http_request_with_headers(
                base_url,
                endpoint,
                method="POST",
                headers=auth_hdr,
                body=json.dumps({"preset": "deepseek", "api_key": "123456:AAH_tg_bot_token_1234567890"}).encode("utf-8"),
            )
            assert st_tg == 400
            assert "Telegram 机器人 Token" in body_tg
            assert "AAH_tg_bot_token_1234567890" not in body_tg

        # 3) 连通测试成功返回 200 {ok: true, ...}，零写盘且零泄漏密钥
        st_ok, _, body_ok = _raw_http_request_with_headers(
            base_url,
            "/api/models/test",
            method="POST",
            headers=auth_hdr,
            body=json.dumps(
                {"preset": "deepseek", "api_key": "raw-web-secret-555", "base_url": mock_base}
            ).encode("utf-8"),
        )
        assert st_ok == 200
        assert "raw-web-secret-555" not in body_ok
        ok_data = json.loads(body_ok)
        assert ok_data["ok"] is True and ok_data["provider"] == "deepseek" and ok_data["model"] == "deepseek-chat"
        assert isinstance(ok_data["latency_ms"], (int, float))
        assert not (user_cfg_dir / "models.dsl").exists()

        # 4) 上游 401 返回 200 {ok: false, error: ...} 且给出清晰友好中文提示、零泄漏密钥
        mode_box["mode"] = "401"
        st_401, _, body_401 = _raw_http_request_with_headers(
            base_url,
            "/api/models/test",
            method="POST",
            headers=auth_hdr,
            body=json.dumps(
                {"preset": "deepseek", "api_key": "raw-web-secret-555", "base_url": mock_base}
            ).encode("utf-8"),
        )
        assert st_401 == 200
        assert "raw-web-secret-555" not in body_401
        err_data = json.loads(body_401)
        assert err_data["ok"] is False
        assert "API Key 无效或与所选厂商不匹配" in err_data["error"]

        # 5) 回归：已存非 sk- Key 留空探测时底层抛 ValueError/RuntimeError 必须返回 200 ok=false 且零明文泄漏
        saved_raw_key = "custom-web-saved-secret-777"
        mode_box["mode"] = "ok"
        st_save, _, _ = _raw_http_request_with_headers(
            base_url,
            "/api/models/setup",
            method="POST",
            headers=auth_hdr,
            body=json.dumps({"preset": "deepseek", "api_key": saved_raw_key, "base_url": mock_base}).encode("utf-8"),
        )
        assert st_save == 200

        # 模拟在流式入口直接抛 ValueError 并回显 model.api_key 的翻译器
        class _LeakyValueErrorProvider:
            api = "openai-completions"

            # 抛出携带明文密钥的 ValueError
            def stream(self, model_prof: object, context: object, options: object = None) -> object:
                del context, options
                raise ValueError(f"upstream rejected key={getattr(model_prof, 'api_key', '')}")

        app.tools_config.plugin_manager.providers["test_leaky_override"] = _LeakyValueErrorProvider()  # type: ignore[assignment]
        try:
            st_leak, _, body_leak = _raw_http_request_with_headers(
                base_url,
                "/api/models/test",
                method="POST",
                headers=auth_hdr,
                body=json.dumps({"preset": "deepseek", "api_key": "", "base_url": mock_base}).encode("utf-8"),
            )
            assert st_leak == 200
            assert saved_raw_key not in body_leak
            assert json.loads(body_leak)["ok"] is False
        finally:
            app.tools_config.plugin_manager.providers.pop("test_leaky_override", None)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)
        app.close()
        model_srv.shutdown()
        model_srv.server_close()
        model_thread.join(timeout=3.0)


# 测试 POST /api/telegram/detect-chat-id（鉴权/CSRF/保存复用/空列表/409/脱敏）与网页模型测试及一键获取 Chat ID 前端契约
def test_web_chat_telegram_detect_chat_id_and_ui_contracts(tmp_path: Path) -> None:
    import http.server
    import re
    import shutil
    import subprocess

    from personal_assistant.assistant.proactive_runtime import (
        ProactiveRuntime,
        TelegramStoredConfig,
        save_telegram_config,
    )

    tg_state: dict[str, object] = {
        "status": 200,
        "result": [
            {"update_id": 10, "message": {"chat": {"id": 778899, "type": "private", "first_name": "Ada", "username": "ada_bot_user"}}},
        ],
    }

    # 模拟回环 Telegram getUpdates 服务
    class _MockDetectHandler(http.server.BaseHTTPRequestHandler):
        # 静音测试日志
        def log_message(self, format: str, *args: object) -> None:
            del format, args

        # 返回可切换的 getUpdates 响应
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 0:
                self.rfile.read(length)
            code = int(tg_state["status"])  # type: ignore[arg-type]
            if code != 200:
                body_obj: dict[str, object] = {"ok": False, "description": "Conflict: terminated by other getUpdates request"}
            else:
                body_obj = {"ok": True, "result": tg_state["result"]}
            encoded = json.dumps(body_obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    tg_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockDetectHandler)
    tg_thread = threading.Thread(target=tg_srv.serve_forever, daemon=True)
    tg_thread.start()
    tg_api_base = f"http://127.0.0.1:{tg_srv.server_port}"

    data_root = tmp_path / "data"
    user_cfg_dir = data_root / "config"
    app = AssistantApp(data_root=data_root, user_config_dir=user_cfg_dir, llm=WebTestLLM([]))
    runtime = ProactiveRuntime(app)
    server = create_web_server(
        app,
        host="127.0.0.1",
        port=0,
        auth_token="detect-auth-secret",
        proactive_runtime=runtime,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    auth_hdr = {
        "Content-Type": "application/json",
        "Authorization": "Bearer detect-auth-secret",
    }

    try:
        # 1) 未鉴权 401，跨源 CSRF 403
        st_unauth, _, _ = _raw_http_request_with_headers(
            base_url,
            "/api/telegram/detect-chat-id",
            method="POST",
            headers={"Content-Type": "application/json"},
            body=b"{}",
        )
        assert st_unauth == 401

        st_csrf, _, _ = _raw_http_request_with_headers(
            base_url,
            "/api/telegram/detect-chat-id",
            method="POST",
            headers={**auth_hdr, "Origin": "https://evil.example"},
            body=b"{}",
        )
        assert st_csrf == 403

        # 2) 显式 token 成功识别私聊 Chat ID，响应零明文令牌
        tok = "12345678:AAHwebDetectSecretToken99999"
        st, _, body = _raw_http_request_with_headers(
            base_url,
            "/api/telegram/detect-chat-id",
            method="POST",
            headers=auth_hdr,
            body=json.dumps({"bot_token": tok, "api_base": tg_api_base}).encode("utf-8"),
        )
        assert st == 200 and tok not in body
        data = json.loads(body)
        assert data["ok"] is True and data["chat_id"] == "778899"
        assert data["chat_name"] == "Ada" and data["username"] == "ada_bot_user"

        # 3) 留空 bot_token/proxy_url 自动复用已存配置且不暴露机密
        save_telegram_config(
            runtime.config_path,
            TelegramStoredConfig(
                bot_token=tok,
                allowed_chat_id="778899",
                api_base=tg_api_base,
                enabled=False,
            ),
        )
        st_reuse, _, body_reuse = _raw_http_request_with_headers(
            base_url,
            "/api/telegram/detect-chat-id",
            method="POST",
            headers=auth_hdr,
            body=b"{}",
        )
        assert st_reuse == 200 and tok not in body_reuse
        assert json.loads(body_reuse)["chat_id"] == "778899"

        # 4) 空列表引导与 409 冲突提示
        tg_state["result"] = []
        st_empty, _, body_empty = _raw_http_request_with_headers(
            base_url,
            "/api/telegram/detect-chat-id",
            method="POST",
            headers=auth_hdr,
            body=b"{}",
        )
        assert st_empty == 200 and json.loads(body_empty)["ok"] is False
        assert "Start" in json.loads(body_empty)["error"]

        tg_state["status"] = 409
        st_409, _, body_409 = _raw_http_request_with_headers(
            base_url,
            "/api/telegram/detect-chat-id",
            method="POST",
            headers=auth_hdr,
            body=b"{}",
        )
        assert st_409 == 200 and json.loads(body_409)["ok"] is False
        assert "409" in json.loads(body_409)["error"]
        assert tok not in body_409

        # 畸形 Telegram 更新响应（非列表 result 与非字典节点）安全返回 200 ok=false，绝不 500
        tg_state["status"] = 200
        tg_state["result"] = "unexpected-string-result"
        st_mal, _, body_mal = _raw_http_request_with_headers(
            base_url,
            "/api/telegram/detect-chat-id",
            method="POST",
            headers=auth_hdr,
            body=b"{}",
        )
        assert st_mal == 200 and json.loads(body_mal)["ok"] is False and tok not in body_mal
        tg_state["result"] = [{"update_id": 1, "message": "bad"}, {"update_id": 2, "message": {"chat": {"id": "str"}}}]
        st_mal2, _, body_mal2 = _raw_http_request_with_headers(
            base_url,
            "/api/telegram/detect-chat-id",
            method="POST",
            headers=auth_hdr,
            body=b"{}",
        )
        assert st_mal2 == 200 and json.loads(body_mal2)["ok"] is False

        # 非法字段类型返回 400 且脱敏代理密码
        st_bad, _, body_bad = _raw_http_request_with_headers(
            base_url,
            "/api/telegram/detect-chat-id",
            method="POST",
            headers=auth_hdr,
            body=json.dumps({"bot_token": 123, "proxy_url": "http://u:p%40ssSecret@127.0.0.1:7890"}).encode("utf-8"),
        )
        assert st_bad == 400 and "p@ssSecret" not in body_bad and "p%40ssSecret" not in body_bad

        # 未启用主动运行时调用 /api/telegram/detect-chat-id 返回 503
        srv_no_pro = create_web_server(app, host="127.0.0.1", port=0, proactive_runtime=None)
        t_no_pro = threading.Thread(target=srv_no_pro.serve_forever, daemon=True)
        t_no_pro.start()
        try:
            st_503, body_503 = _http_request(
                f"http://127.0.0.1:{srv_no_pro.server_port}/api/telegram/detect-chat-id",
                method="POST",
                body={},
            )
            assert st_503 == 503 and "--enable-proactive" in body_503
        finally:
            srv_no_pro.shutdown()
            srv_no_pro.server_close()
            t_no_pro.join(timeout=3.0)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)
        runtime.close()
        app.close()
        tg_srv.shutdown()
        tg_srv.server_close()
        tg_thread.join(timeout=3.0)

    # 5) 校验 web_ui.html 前端按钮、接口、proxyDirty 保留、无 @userinfobot 依赖及 Node 语法/预检纯函数
    html = (Path(__file__).resolve().parent.parent / "scripts" / "web_ui.html").read_text(encoding="utf-8")
    for marker in (
        "btnModelTest",
        "测试连通",
        "/api/models/test",
        "checkApiKeyInputWarning",
        "apiKeyWarn",
        "btnTgDetectChatId",
        "自动获取 Chat ID",
        "/api/telegram/detect-chat-id",
        "detectPayload.proxy_url",
    ):
        assert marker in html, f"web_ui.html 缺少预期锚点：{marker!r}"
    assert "@userinfobot" not in html
    assert "if (proxyDirty || !proxyConfigured) {\n            detectPayload.proxy_url" in html

    if shutil.which("node") is not None:
        match = re.search(r"<script>([\s\S]*)</script>", html)
        assert match is not None
        js_code = match.group(1)
        chk = subprocess.run(["node", "--check"], input=js_code, capture_output=True, text=True, check=False)
        assert chk.returncode == 0, f"web_ui.html JS 语法错误：{chk.stderr}"

        fn_start = html.index("function checkApiKeyInputWarning(")
        fn_end = html.index("async function renderModelsTab(")
        fn_code = html[fn_start:fn_end]
        node_test = f"""
const assert = require("node:assert/strict");
{fn_code}
for (const badUrl of [
  "http://127.0.0.1:7890",
  "https://api.deepseek.com/v1",
  "socks://127.0.0.1:1080",
  "socks4://127.0.0.1:1080",
  "socks4a://127.0.0.1:1080",
  "SOCKS5://127.0.0.1:1080",
  "socks5h://127.0.0.1:1080",
  "ws://127.0.0.1:8080",
  "wss://proxy.example.com",
]) {{
  assert(checkApiKeyInputWarning(badUrl).includes("代理地址"), "should reject url: " + badUrl);
}}
assert(checkApiKeyInputWarning("123456:AAH_tg_bot_token_1234567890").includes("Telegram 机器人 Token"));
assert(checkApiKeyInputWarning("sk-abc def").includes("空格"));
for (const goodKey of [
  "",
  "sk-proj-abcDEF_123-456",
  "sk-ant-api03-xyz_123-456",
  "AIzaSyD-1234567890_abcdefg",
  "sk-1234567890abcdef1234567890abcdef",
  "1234567890abcdef1234567890abcdef.AbCdEfGh12345678",
  "my_custom-key.v2_99",
]) {{
  assert.equal(checkApiKeyInputWarning(goodKey), "", "false positive on valid key: " + goodKey);
}}
const samplePresets = [
  {{ id: "deepseek", needs_key: true }},
  {{ id: "ollama", needs_key: false }},
];
// 从 deepseek 切到 ollama 时必须清空隐藏 apiKey，防止 400 或将云端密钥发往/存入 Ollama
assert.deepEqual(
  buildModelSetupPayload("ollama", samplePresets, {{ apiKey: "sk-cloud-secret", model: "qwen2.5:7b", baseUrl: "https://custom.example/v1" }}),
  {{ preset: "ollama", api_key: "", model: "qwen2.5:7b", base_url: "" }}
);
// 从 custom 切回内置厂商时必须清空隐藏 baseUrl
assert.deepEqual(
  buildModelSetupPayload("deepseek", samplePresets, {{ apiKey: "sk-ds-123", model: "", baseUrl: "https://evil.example/v1" }}),
  {{ preset: "deepseek", api_key: "sk-ds-123", model: "", base_url: "" }}
);
// custom 保留 api_key 与 base_url
assert.deepEqual(
  buildModelSetupPayload("custom", samplePresets, {{ apiKey: "sk-c-1", model: "m1", baseUrl: "https://api.example.com/v1" }}),
  {{ preset: "custom", api_key: "sk-c-1", model: "m1", base_url: "https://api.example.com/v1" }}
);
console.log("WEB_UI_KEY_WARN_OK");
"""
        proc = subprocess.run(["node", "-e", node_test], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"Node 前端预检校验失败：{proc.stderr or proc.stdout}"
        assert "WEB_UI_KEY_WARN_OK" in proc.stdout


# 测试 StateStore.list_sessions 与 GET /api/sessions：鉴权/CSRF 守卫、倒序排列、日期信封/附件头剥离、截断、排除 telegram: 与 limit 边界
def test_web_chat_sessions_endpoint_and_state_store_listing(tmp_path: Path) -> None:
    app = AssistantApp(data_root=tmp_path / "data", llm=WebTestLLM([]))
    server = create_web_server(app, host="127.0.0.1", port=0, auth_token="sessions-secret-tok")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    auth_hdr = {"Authorization": "Bearer sessions-secret-tok"}

    try:
        # 1) 未鉴权 401 与跨源/跨站 CSRF 403
        st_unauth, _ = _raw_http_request(base_url, "/api/sessions")
        assert st_unauth == 401

        st_origin, _ = _raw_http_request(
            base_url,
            "/api/sessions",
            headers={**auth_hdr, "Origin": "https://evil.example"},
        )
        assert st_origin == 403

        st_sfs, _ = _raw_http_request(
            base_url,
            "/api/sessions",
            headers={**auth_hdr, "Sec-Fetch-Site": "cross-site"},
        )
        assert st_sfs == 403

        # 2) 空库返回空数组
        st_empty, body_empty = _raw_http_request(base_url, "/api/sessions", headers=auth_hdr)
        assert st_empty == 200
        assert json.loads(body_empty) == {"sessions": []}

        # 3) 写入多会话数据：默认 web、带日期信封与超长标题的 web-old、带附件提示头的 web-att、以及应被排除的 telegram:
        app.state.append_turn(
            "web",
            "帮我整理一份操作系统期中复习提纲",
            "好的，我们先按进程、内存与文件系统三块来整理。",
            created_at="2026-12-05T08:00:00+00:00",
        )
        long_q = "这是一个非常非常非常非常非常非常非常非常非常非常非常非常长的用户提问内容用于验证标题截断"
        app.state.append_turn(
            "web-old",
            f"[当前日期：2026-12-04（周五）]\n{long_q}",
            "已收到长提问。",
            created_at="2026-12-04T09:30:00+00:00",
        )
        app.state.append_turn(
            "web-att",
            (
                "【用户本轮附带以下工作区文件】\n"
                "- 文件：`data/workspace/uploads/2026-12-06/abc12345_expenses.csv`（文件名：expenses.csv，类型：text/csv，大小：1.2 KiB）\n"
                "提示：文本/代码文件可用 `read_markdown` 查看。\n\n"
                "帮我统计 12 月花销表格"
            ),
            "统计好了，总计 4280 元。",
            created_at="2026-12-06T10:15:00+00:00",
        )
        app.state.append_turn(
            "web-att",
            "再补充一下餐饮占比",
            "餐饮占比 43%。",
            created_at="2026-12-06T10:20:00+00:00",
        )
        app.state.append_turn(
            "telegram:9001001",
            "手机端测试消息",
            "Telegram 回复",
            created_at="2026-12-06T11:00:00+00:00",
        )

        # 4) 验证返回按最新 updated_at 倒序、排除 telegram:、剥离日期信封与附件提示头、准确统计 message_count
        st_ok, body_ok = _raw_http_request(base_url, "/api/sessions", headers=auth_hdr)
        assert st_ok == 200
        sessions = json.loads(body_ok)["sessions"]
        assert [s["chat_id"] for s in sessions] == ["web-att", "web", "web-old"]

        assert sessions[0]["title"] == "帮我统计 12 月花销表格"
        assert sessions[0]["message_count"] == 4
        assert sessions[0]["updated_at"] == "2026-12-06T10:20:00+00:00"

        assert sessions[1]["title"] == "帮我整理一份操作系统期中复习提纲"
        assert sessions[1]["message_count"] == 2
        assert sessions[1]["updated_at"] == "2026-12-05T08:00:00+00:00"

        assert "[当前日期：" not in sessions[2]["title"]
        assert sessions[2]["title"].endswith("…")
        assert len(sessions[2]["title"]) <= 40
        assert sessions[2]["message_count"] == 2

        # 5) 验证仅含主动助手消息的会话回退标题、附件无文字回退、limit 参数与非法 limit 400
        app.state.append_proactive_message(
            "web-pro",
            "【值班提醒】今天下午有复习卡片到期。",
            created_at="2026-12-06T10:30:00+00:00",
        )
        app.state.append_turn(
            "web-only-att",
            (
                "【用户本轮附带以下工作区文件】\n"
                "- 图片：`data/workspace/uploads/2026-12-06/11223344_chart.png`（文件名：chart.png，类型：image/png，大小：12.0 KiB）"
            ),
            "我看到图片了。",
            created_at="2026-12-06T10:25:00+00:00",
        )
        st_lim, body_lim = _raw_http_request(base_url, "/api/sessions?limit=2", headers=auth_hdr)
        assert st_lim == 200
        lim_sessions = json.loads(body_lim)["sessions"]
        assert [s["chat_id"] for s in lim_sessions] == ["web-pro", "web-only-att"]
        assert "值班提醒" in lim_sessions[0]["title"]
        assert "chart.png" in lim_sessions[1]["title"]

        for bad_q in ("limit=0", "limit=-5", "limit=abc"):
            st_bad, _ = _raw_http_request(base_url, f"/api/sessions?{bad_q}", headers=auth_hdr)
            assert st_bad == 400

        # 6) 直接验证 StateStore.list_sessions 不传 exclude_prefixes 时包含 telegram:，且 limit<=0 返回空列表
        all_sessions = app.state.list_sessions(limit=10)
        assert all_sessions[0]["chat_id"] == "telegram:9001001"
        assert app.state.list_sessions(limit=0) == []
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)
        app.close()


# 测试重写后的纸面书房与分栏工作台 web_ui.html：零 CDN、6 套色系与持久化钩子、Node 纯函数/会话切换与零 DOM XSS
def test_web_ui_paper_workbench_themes_sessions_and_zero_xss() -> None:
    import re
    import shutil
    import subprocess

    html = (Path(__file__).resolve().parent.parent / "scripts" / "web_ui.html").read_text(encoding="utf-8")

    # 1. 零外部 CDN / 远程字体 / Tailwind CDN 引用，100% 离线自包含
    assert re.search(r"<(?:script|link|img|iframe)\b[^>]*(?:src|href)\s*=\s*[\"']https?://", html, flags=re.IGNORECASE) is None
    assert re.search(r"url\(\s*[\"']?https?://", html, flags=re.IGNORECASE) is None
    for forbidden in ("tailwindcss", "gstatic.com", "fonts.googleapis.com", "cdn.jsdelivr.net", "unpkg.com", "@import"):
        assert forbidden not in html, f"web_ui.html 禁止包含外部资源引用：{forbidden!r}"

    # 2. 6 套 Akashic 纸感/墨纸色系、排版字体、分栏拖拽与核心交互锚点齐全
    for marker in (
        'data-theme="paper-light"',
        'data-theme="paper-dark"',
        'data-theme="ochre-light"',
        'data-theme="ochre-dark"',
        'data-theme="moss-light"',
        'data-theme="moss-dark"',
        "font-variant-ligatures: none",
        "my_helper_theme",
        "my_helper_reading_font",
        "my_helper_wb_width",
        "my_helper_wb_open",
        "my_helper_left_collapsed",
        "/api/sessions",
        "wbSplitter",
        "workbench",
        "sessionList",
        "btnModelQuick",
        "code-copy-btn",
        "copy-reply-btn",
        "dragenter",
        "paste",
    ):
        assert marker in html, f"web_ui.html 缺少预期纸面工作台锚点：{marker!r}"

    if shutil.which("node") is None:
        pytest.skip("本机未安装 node，跳过前端纯函数与会话切换单测")

    # 3. 完整内联脚本语法校验
    match = re.search(r"<script>([\s\S]*)</script>", html)
    assert match is not None
    full_js = match.group(1)
    chk = subprocess.run(["node", "--check"], input=full_js, capture_output=True, text=True, check=False)
    assert chk.returncode == 0, f"web_ui.html JS 语法错误：{chk.stderr}"

    # 4. 在 Node 模拟 DOM 下验证主题/字体/工作台宽度/会话分组/记忆分段/代码复制 XSS/用户消息零 XSS/侧栏会话切换
    pure_start = full_js.index("function escapeHtml(")
    pure_end = full_js.index("async function refreshStatus(")
    pure_js = full_js[pure_start:pure_end]

    sess_start = full_js.index("function updateConvHeading(")
    sess_end = full_js.index("async function refreshSessions(")
    sess_js = full_js[sess_start:sess_end]

    sw_start = full_js.index("function switchToSession(")
    sw_end = full_js.index("function startNewSession(")
    sw_js = full_js[sw_start:sw_end]

    node_script = f"""
const assert = require("node:assert/strict");
function makeElement(tag) {{
  return {{
    tagName: tag.toUpperCase(),
    className: "",
    textContent: "",
    innerHTML: "",
    title: "",
    attrs: {{}},
    children: [],
    listeners: {{}},
    style: {{}},
    setAttribute(k, v) {{ this.attrs[k] = String(v); }},
    getAttribute(k) {{ return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null; }},
    appendChild(c) {{ this.children.push(c); return c; }},
    insertBefore(n, r) {{ const i = this.children.indexOf(r); if (i === -1) this.children.push(n); else this.children.splice(i, 0, n); return n; }},
    querySelector(sel) {{
      if (sel.startsWith(".")) {{
        const cls = sel.slice(1);
        return this.children.find((c) => c.className.split(/\\s+/).includes(cls)) || null;
      }}
      return null;
    }},
    addEventListener(ev, fn) {{ this.listeners[ev] = fn; }},
  }};
}}
const document = {{ createElement: makeElement }};
const chatEl = makeElement("div");
chatEl.scrollTop = 0;
chatEl.scrollHeight = 0;
const emptyEl = makeElement("div");
const sessionStorage = {{ getItem() {{ return ""; }} }};
const storage = {{}};
const localStorage = {{
  getItem(k) {{ return Object.prototype.hasOwnProperty.call(storage, k) ? storage[k] : null; }},
  setItem(k, v) {{ storage[k] = String(v); }},
}};
const window = {{ innerWidth: 1280 }};
const sessionListEl = makeElement("nav");
const convHeadingEl = makeElement("span");
const inputEl = {{ focused: false, focus() {{ this.focused = true; }} }};
let chatId = "web";
let knownSessions = [];
let pendingAttachments = [{{ filename: "stale.png" }}];
let mobileLeftOpen = false;
let historyLoadedFor = [];
let uploadCleared = false;
function renderPendingAttachments() {{}}
function setUploadStatus(msg) {{ if (msg === "") uploadCleared = true; }}
function syncLeftRail() {{}}
function loadHistory() {{ historyLoadedFor.push(chatId); }}

{pure_js}
{sess_js}
{sw_js}

// 主题与字体解析 + 宽度限幅
assert.equal(resolveInitialTheme("ochre-dark", false), "ochre-dark");
assert.equal(resolveInitialTheme("moss-light", true), "moss-light");
assert.equal(resolveInitialTheme("invalid-theme", true), "paper-dark");
assert.equal(resolveInitialTheme(null, false), "paper-light");
assert.equal(resolveInitialReadingFont("sans"), "sans");
assert.equal(resolveInitialReadingFont("serif"), "serif");
assert.equal(resolveInitialReadingFont(""), "serif");
assert.equal(clampWorkbenchWidth(120), 260);
assert.equal(clampWorkbenchWidth(900), 540);
assert.equal(clampWorkbenchWidth("bad"), 340);
assert.equal(clampWorkbenchWidth(380), 380);

// 会话日期分组（今天 / 昨天 / 7 天内 / 更早）
const refNow = new Date(2026, 11, 6, 15, 0, 0);
const grouped = groupSessionsByDate([
  {{ chat_id: "s1", title: "今天对话", updated_at: new Date(2026, 11, 6, 10, 0, 0).toISOString() }},
  {{ chat_id: "s2", title: "昨天对话", updated_at: new Date(2026, 11, 5, 18, 0, 0).toISOString() }},
  {{ chat_id: "s3", title: "三天前", updated_at: new Date(2026, 11, 3, 9, 0, 0).toISOString() }},
  {{ chat_id: "s4", title: "更早对话", updated_at: new Date(2026, 10, 1, 9, 0, 0).toISOString() }},
  {{ chat_id: "s5", title: "无时间戳", updated_at: "" }},
], refNow);
assert.deepEqual(grouped.map((g) => g.label), ["今天", "昨天", "7 天内", "更早"]);
assert.deepEqual(grouped[3].items.map((x) => x.chat_id), ["s4", "s5"]);

// 记忆分段解析
const memSecs = parseMemorySections("【记忆索引 (MEMORY.md)】\\n- topic1\\n\\n【行为规则 (rules/)】\\n- 简洁回答");
assert.equal(memSecs.length, 2);
assert.equal(memSecs[0].title, "记忆索引 (MEMORY.md)");
assert.equal(memSecs[1].body, "- 简洁回答");

// 代码块语言标签与正文防 XSS + 复制按钮结构
const badFence = renderMarkdownLite("```<img src=x onerror=alert(1)>\\n<script>alert(1)</script>\\n```");
assert(badFence.includes("code-copy-btn") && badFence.includes("<pre><code>"));
assert(!badFence.includes("<img") && !badFence.includes("<script"));

// 用户消息与附件芯片纯 textContent 零 XSS
const evilMsg = appendMessage(
  "user",
  "【用户本轮附带以下工作区文件】\\n- 文件：`data/workspace/uploads/a.txt`（文件名：<img src=x onerror=1>.csv，类型：text/csv，大小：1.0 KiB）\\n\\n<script>alert(9)</script>"
);
function assertZeroInnerHtml(node) {{
  assert.equal(node.innerHTML, "", "untrusted node must never use innerHTML");
  for (const ch of node.children) assertZeroInnerHtml(ch);
}}
assertZeroInnerHtml(evilMsg);

// 侧栏渲染（恶意标题零 innerHTML）与会话切换
knownSessions = [
  {{ chat_id: "web", title: "默认会话", updated_at: new Date().toISOString(), message_count: 2 }},
  {{ chat_id: "web-xss", title: "<img src=x onerror=alert(1)>", updated_at: new Date().toISOString(), message_count: 4 }},
];
renderSessionList();
assertZeroInnerHtml(sessionListEl);
assert.equal(convHeadingEl.textContent, "默认会话");

switchToSession("web-xss");
assert.equal(chatId, "web-xss");
assert.equal(storage.my_helper_chat_id, "web-xss");
assert.equal(convHeadingEl.textContent, "<img src=x onerror=alert(1)>");
assert.deepEqual(historyLoadedFor, ["web-xss"]);
assert.equal(pendingAttachments.length, 0);
assert.equal(uploadCleared, true);
assert.equal(inputEl.focused, true);

console.log("WEB_UI_PAPER_WORKBENCH_OK");
"""
    proc = subprocess.run(["node", "-e", node_script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Node 纸面工作台单测失败：{proc.stderr or proc.stdout}"
    assert "WEB_UI_PAPER_WORKBENCH_OK" in proc.stdout


# 在测试中打开原始 HTTP SSE 连接并返回 (socket, 状态码, 响应头映射, 剩余预读缓冲)
def _open_sse_socket(
    port: int,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 3.0,
) -> tuple[socket.socket, int, dict[str, str], bytes]:
    sock = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    sock.settimeout(timeout)
    hdrs: dict[str, str] = {"Host": f"127.0.0.1:{port}", "Accept": "text/event-stream"}
    if headers:
        hdrs.update(headers)
    req_lines = [f"GET {path} HTTP/1.1"] + [f"{k}: {v}" for k, v in hdrs.items()] + ["", ""]
    sock.sendall("\r\n".join(req_lines).encode("utf-8"))
    buf = b""
    while b"\r\n\r\n" not in buf:
        chunk = sock.recv(4096)
        if not chunk:
            break
        buf += chunk
    head_raw, _, rest = buf.partition(b"\r\n\r\n")
    head_lines = head_raw.decode("iso-8859-1", errors="replace").split("\r\n")
    status = int(head_lines[0].split()[1]) if head_lines and len(head_lines[0].split()) >= 2 else 0
    hdr_map: dict[str, str] = {}
    for ln in head_lines[1:]:
        if ":" in ln:
            k, v = ln.split(":", 1)
            hdr_map[k.strip().lower()] = v.strip()
    return sock, status, hdr_map, rest


# 从原始 SSE 套接字持续读取直到出现下一个完整空行分隔块，返回 (块文本或 None 表示 EOF, 新缓冲)
def _read_sse_block(sock: socket.socket, buf: bytes, *, timeout: float = 3.0) -> tuple[str | None, bytes]:
    sock.settimeout(timeout)
    while b"\n\n" not in buf:
        chunk = sock.recv(4096)
        if not chunk:
            tail = buf.decode("utf-8", errors="replace").strip()
            return (tail or None), b""
        buf += chunk
    raw_block, _, rest = buf.partition(b"\n\n")
    return raw_block.decode("utf-8", errors="replace"), rest


# 解析单个 SSE 块中的 event 名与 data JSON 负载
def _parse_sse_block(block: str) -> tuple[str, dict[str, object] | None]:
    ev_name = ""
    data_lines: list[str] = []
    for raw_ln in block.splitlines():
        ln = raw_ln.strip()
        if ln.startswith("event:"):
            ev_name = ln[6:].strip()
        elif ln.startswith("data:"):
            data_lines.append(ln[5:].strip())
    parsed = json.loads("\n".join(data_lines)) if data_lines else None
    return ev_name, parsed


# 测试 GET /api/events 鉴权与 CSRF fail-closed 边界、实时事件推送、脱敏与 telegram:* 隐私隔离、503 订阅上限背压与心跳 Cookie 过期断开
def test_web_chat_events_sse_auth_privacy_cap_and_heartbeat_expiry(tmp_path: Path) -> None:
    import time
    from personal_assistant.assistant.event_bus import RuntimeEventBus
    from personal_assistant.assistant.web_auth import WebAuthStore

    clock_box = {"now": 1_700_000_000.0}
    auth_store = WebAuthStore(
        tmp_path / "data",
        session_ttl_seconds=10,
        now_fn=lambda: clock_box["now"],
    )
    app = AssistantApp(
        data_root=tmp_path / "data",
        llm=WebTestLLM([]),
        auto_consolidate=False,
        auto_compact=False,
    )
    # 使用小容量事件总线实测 503 上限背压，同时绑定所有存储回调至新总线
    app.event_bus.close()
    app.event_bus = RuntimeEventBus(max_subscribers=2, queue_size=16)

    server = create_web_server(
        app,
        host="127.0.0.1",
        port=0,
        auth_token="events-bearer-secret",
        auth_store=auth_store,
        sse_heartbeat_seconds=0.12,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_port
    base_url = f"http://127.0.0.1:{port}"
    bearer_hdr = {"Authorization": "Bearer events-bearer-secret"}

    try:
        # 1. Fail-closed 边界：无鉴权 401、跨源 Origin 403、跨站 Sec-Fetch-Site 403、非法 Host 403
        st_unauth, _ = _raw_http_request(base_url, "/api/events")
        assert st_unauth == 401
        st_origin, _ = _raw_http_request(
            base_url, "/api/events", headers={**bearer_hdr, "Origin": "https://evil.example"}
        )
        assert st_origin == 403
        st_sfs, _ = _raw_http_request(
            base_url, "/api/events", headers={**bearer_hdr, "Sec-Fetch-Site": "cross-site"}
        )
        assert st_sfs == 403
        st_host, _ = _raw_http_request(
            base_url, "/api/events", headers={**bearer_hdr, "Host": "evil.example"}
        )
        assert st_host == 403

        # 2. 兑换 Cookie 并建立实时 SSE 连接：立即收到 connected 帧与安全头
        ticket = auth_store.issue_ticket()
        st_tkt, hdrs, _ = _raw_http_request_with_headers(
            base_url,
            "/api/auth/ticket",
            method="POST",
            headers={"Content-Type": "application/json"},
            body=json.dumps({"ticket": ticket}).encode("utf-8"),
        )
        assert st_tkt == 200
        cookie_pair = [v for k, v in hdrs if k.lower() == "set-cookie"][0].split(";", 1)[0]

        sock1, st1, h1, buf1 = _open_sse_socket(port, "/api/events", headers={"Cookie": cookie_pair})
        try:
            assert st1 == 200
            assert "text/event-stream" in h1["content-type"]
            assert "no-store" in h1["cache-control"]
            assert h1.get("x-accel-buffering") == "no"
            assert h1.get("x-content-type-options") == "nosniff"
            hello_blk, buf1 = _read_sse_block(sock1, buf1)
            assert hello_blk is not None
            ev_name, ev_data = _parse_sse_block(hello_blk)
            assert ev_name == "connected" and ev_data is not None and "seq" in ev_data

            # 3. 实时广播与隐私红线：Web 对话不泄漏正文、Telegram 收敛为 {channel:"telegram", source}、后台任务与定时任务即时送达
            app.state.append_turn("web-live-1", "绝密问题文本", "绝密回答文本")
            blk_web, buf1 = _read_sse_block(sock1, buf1)
            assert blk_web is not None
            name_w, data_w = _parse_sse_block(blk_web)
            assert name_w == "chat_updated" and data_w is not None
            assert data_w["chat_id"] == "web-live-1"
            assert "绝密" not in blk_web

            app.state.append_turn("telegram:998811", "TG私密消息", "TG私密回复")
            blk_tg, buf1 = _read_sse_block(sock1, buf1)
            assert blk_tg is not None
            name_tg, data_tg = _parse_sse_block(blk_tg)
            assert name_tg == "chat_updated" and data_tg is not None
            assert data_tg["chat_id"] == ""
            assert data_tg["payload"] == {"channel": "telegram", "source": "chat"}
            assert "998811" not in blk_tg and "TG私密" not in blk_tg

            app.schedule_store.add_job(
                chat_id="web-live-1",
                kind="notify",
                schedule_type="daily",
                spec="09:00",
                payload="绝密定时内容",
            )
            blk_job, buf1 = _read_sse_block(sock1, buf1)
            assert blk_job is not None
            name_j, data_j = _parse_sse_block(blk_job)
            assert name_j == "jobs_updated" and data_j is not None
            assert "绝密定时内容" not in blk_job

            app._notify_background_task_complete(
                {
                    "execution_id": 12,
                    "status": "completed",
                    "exit_code": 0,
                    "duration_ms": 420.0,
                    "command": "echo sk-supersecret999",
                    "output_tail": "绝密命令行输出",
                    "chat_id": "web-live-1",
                }
            )
            blk_bg, buf1 = _read_sse_block(sock1, buf1)
            assert blk_bg is not None
            name_bg, data_bg = _parse_sse_block(blk_bg)
            assert name_bg == "background_task_done" and data_bg is not None
            assert "sk-supersecret999" not in blk_bg and "绝密命令行输出" not in blk_bg

            # 4. 订阅者上限背压：打开第 2 路 Bearer SSE 后，第 3 路返回 503 + Retry-After: 5
            sock2, st2, _h2, buf2 = _open_sse_socket(port, "/api/events", headers=bearer_hdr)
            try:
                assert st2 == 200
                hello2, buf2 = _read_sse_block(sock2, buf2)
                assert hello2 is not None and "connected" in hello2

                st_cap, cap_hdrs, _ = _raw_http_request_with_headers(
                    base_url, "/api/events", headers=bearer_hdr
                )
                assert st_cap == 503
                cap_hdr_map = {k.lower(): v for k, v in cap_hdrs}
                assert cap_hdr_map.get("retry-after") == "5"
            finally:
                sock2.close()

            # 5. 心跳与会话 Cookie 过期断开：先收到 : keepalive，再快进时钟触发 Cookie 过期后自动关闭连接
            ka_blk, buf1 = _read_sse_block(sock1, buf1, timeout=2.0)
            assert ka_blk is not None and ": keepalive" in ka_blk

            clock_box["now"] += 30.0  # 超过 10s 会话有效期
            deadline = time.monotonic() + 2.0
            eof_seen = False
            while time.monotonic() < deadline:
                nxt, buf1 = _read_sse_block(sock1, buf1, timeout=1.0)
                if nxt is None:
                    eof_seen = True
                    break
            assert eof_seen, "会话 Cookie 过期后 /api/events 心跳必须主动断开 SSE 连接"
        finally:
            sock1.close()

        # 6. 高频活跃事件流下的会话过期复验：即使事件间隔远小于心跳周期，过期后也必须零泄漏并立刻断开
        ticket2 = auth_store.issue_ticket()
        st_tkt2, hdrs2, _ = _raw_http_request_with_headers(
            base_url,
            "/api/auth/ticket",
            method="POST",
            headers={"Content-Type": "application/json"},
            body=json.dumps({"ticket": ticket2}).encode("utf-8"),
        )
        assert st_tkt2 == 200
        cookie_pair2 = [v for k, v in hdrs2 if k.lower() == "set-cookie"][0].split(";", 1)[0]
        sock_active, st_act, _h_act, buf_act = _open_sse_socket(
            port, "/api/events", headers={"Cookie": cookie_pair2}
        )
        try:
            assert st_act == 200
            hello_act, buf_act = _read_sse_block(sock_active, buf_act)
            assert hello_act is not None and "connected" in hello_act

            # 快进时钟使会话过期，随即高频连发 6 条事件（间隔 0.02s << 心跳周期）
            clock_box["now"] += 30.0
            for idx in range(6):
                app.event_bus.publish("watch_updated", {"action": f"burst_{idx}"})
                time.sleep(0.02)

            leaked_after_expiry: list[str] = []
            deadline2 = time.monotonic() + 2.0
            active_eof = False
            while time.monotonic() < deadline2:
                blk, buf_act = _read_sse_block(sock_active, buf_act, timeout=1.0)
                if blk is None:
                    active_eof = True
                    break
                if "burst_" in blk:
                    leaked_after_expiry.append(blk)
            assert leaked_after_expiry == [], f"过期会话在活跃流量下泄漏事件：{leaked_after_expiry}"
            assert active_eof, "过期会话收到活跃事件前必须主动断开 SSE 连接"
        finally:
            sock_active.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)
        app.close()


# 回归测试：活跃 /api/events 长连接开启期间，直接 server.shutdown()/server_close() 与真 SIGTERM 均在 <2s 零死锁退出
def test_web_chat_events_sse_zero_deadlock_shutdown_and_sigterm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import signal
    import time
    from scripts.web_chat import main as web_main

    # 1. 直接 server.shutdown() + server.server_close()（模拟单测与停机顺序，不预先关闭 app.event_bus）
    app1 = AssistantApp(
        data_root=tmp_path / "direct_data",
        llm=WebTestLLM([]),
        auto_consolidate=False,
        auto_compact=False,
    )
    server = create_web_server(app1, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    sock, st, _hdrs, buf = _open_sse_socket(server.server_port, "/api/events")
    try:
        assert st == 200
        hello, buf = _read_sse_block(sock, buf)
        assert hello is not None and "connected" in hello

        # 刻意保持客户端 socket 敞开不关，验证 server.shutdown() + server.server_close() 零死锁且 <2s 完成
        t0 = time.monotonic()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
        elapsed = time.monotonic() - t0
        assert not thread.is_alive(), "服务主线程未退出"
        assert elapsed < 2.0, f"带活跃 SSE 客户端关闭耗时过长（疑似死锁）：{elapsed:.2f}s"

        eof_blk, _ = _read_sse_block(sock, buf, timeout=1.5)
        assert eof_blk is None
    finally:
        sock.close()
        app1.close()

    # 2. 真 SIGTERM 信号打断携带活跃 /api/events 连接的 web_main() 进程，验证 <2s 优雅返回 0
    app2 = AssistantApp(
        data_root=tmp_path / "sig_sse_data",
        llm=WebTestLLM([]),
        auto_consolidate=False,
        auto_compact=False,
    )
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.bind(("127.0.0.1", 0))
    sig_port = probe.getsockname()[1]
    probe.close()

    monkeypatch.setattr("scripts.web_chat.build_app", lambda **_kw: app2)
    monkeypatch.setattr("scripts.web_chat.create_web_server", create_web_server)

    driver_errors: list[BaseException] = []

    # 后台打开 /api/events 确认连通后向当前进程发送 SIGTERM
    def _sse_client_and_sigterm() -> None:
        sse_sock: socket.socket | None = None
        try:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                try:
                    sse_sock, st_c, _h_c, b_c = _open_sse_socket(sig_port, "/api/events", timeout=2.0)
                    if st_c == 200:
                        blk, _ = _read_sse_block(sse_sock, b_c, timeout=2.0)
                        assert blk is not None and "connected" in blk
                        break
                except OSError:
                    time.sleep(0.02)
            assert sse_sock is not None, "未能连上 /api/events"
            os.kill(os.getpid(), signal.SIGTERM)
            # 刻意不先关闭 sse_sock，迫使服务端主动回收
            time.sleep(0.05)
        except BaseException as exc:  # noqa: BLE001
            driver_errors.append(exc)
        finally:
            if sse_sock is not None:
                sse_sock.close()

    driver = threading.Thread(target=_sse_client_and_sigterm, daemon=True)
    driver.start()
    t_sig = time.monotonic()
    rc = web_main(["--host", "127.0.0.1", "--port", str(sig_port)])
    elapsed_sig = time.monotonic() - t_sig
    driver.join(timeout=3.0)
    assert not driver_errors, f"SIGTERM SSE 驱动异常：{driver_errors}"
    assert rc == 0
    assert elapsed_sig < 2.0, f"SIGTERM 带活跃 SSE 停机耗时过长：{elapsed_sig:.2f}s"


# 测试 POST /api/chat/stream 将长耗时工具的 ToolUpdate 透传为具名 SSE 事件 event: tool_execution_update
def test_web_chat_stream_forwards_tool_execution_update_sse(tmp_path: Path) -> None:
    from personal_assistant.agent import tool

    # 依次发起流式工具调用与最终回复的测试模型
    class _StreamingToolLLM:
        last_usage: TokenUsage | None = None

        # 初始化两步剧本
        def __init__(self) -> None:
            self._step = 0

        # 第一步调用 live_cmd，第二步输出完成文本
        def stream(self, context: Context, options: StreamOptions | None = None) -> Iterator[AssistantMessageEvent]:
            del context, options
            if self._step == 0:
                self._step += 1
                msg = AssistantMessage(
                    blocks=(ToolCall(id="call-stream-1", name="live_cmd", arguments='{"cmd": "demo"}'),),
                    stop_reason="toolUse",
                )
                yield StreamDone(reason="toolUse", message=msg)
                return
            reply = "长命令执行完毕"
            msg = AssistantMessage.from_text(reply, stop_reason="stop")
            yield TextDelta(content_index=0, text=reply, partial=msg)
            yield StreamDone(reason="stop", message=msg)

    app = AssistantApp(
        data_root=tmp_path / "stream_update_data",
        llm=_StreamingToolLLM(),
        auto_consolidate=False,
        auto_compact=False,
    )

    # 注册支持 on_tool_update 的流式工具
    @tool(description="流式演示命令", parameters={"cmd": "命令"}, label="流式演示")
    def live_cmd(cmd: str, *, on_tool_update: object = None) -> str:
        assert callable(on_tool_update)
        on_tool_update(f"line1:{cmd}\n", stream="stdout")
        on_tool_update(f"line2:{cmd}\n", stream="stdout")
        return f"exit:0 {cmd}"

    app.tools.register(live_cmd)
    server = create_web_server(app, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    try:
        st, body = _raw_http_request(
            base_url,
            "/api/chat/stream",
            method="POST",
            headers={"Content-Type": "application/json"},
            body=json.dumps({"message": "跑一下流式命令", "chat_id": "web-stream-u"}).encode("utf-8"),
        )
        assert st == 200
        blocks = [blk for blk in body.replace("\r\n", "\n").split("\n\n") if blk.strip()]
        parsed = [_parse_sse_block(blk) for blk in blocks]
        update_entries = [(name, data) for name, data in parsed if name == "tool_execution_update"]
        assert len(update_entries) == 2
        assert update_entries[0][1] is not None and update_entries[0][1]["type"] == "tool_execution_update"
        assert update_entries[0][1]["call_id"] == "call-stream-1"
        assert "line1:demo" in str(update_entries[0][1]["chunk"])
        assert "line2:demo" in str(update_entries[1][1]["chunk"])

        # 验证顺序：tool_start -> tool_execution_update+ -> tool_step -> done
        frame_types = [str(data.get("type")) for _, data in parsed if data is not None]
        assert frame_types.index("tool_start") < frame_types.index("tool_execution_update")
        assert frame_types.index("tool_execution_update") < frame_types.index("tool_step")
        assert frame_types.index("tool_step") < frame_types.index("done")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)
        app.close()


# 行为单测：通过真实 GET / 拉取网页 HTML，在 Node.js 执行 Markdown 边界修复、智能吸底防劫持、长命令滚动输出、隐私模式容错与事件分发防覆盖守卫
def test_web_ui_markdown_edge_cases_smart_scroll_live_tool_out_and_event_dispatch(tmp_path: Path) -> None:
    import re
    import shutil
    import subprocess

    if shutil.which("node") is None:
        pytest.skip("本机未安装 node，跳过前端行为单测")

    app = AssistantApp(
        llm=WebTestLLM([]),
        data_root=tmp_path / "ui_behavior_data",
        auto_consolidate=False,
        auto_compact=False,
    )
    server = create_web_server(app, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = int(server.server_address[1])
        st_html, html = _raw_http_request(f"http://127.0.0.1:{port}", "/", method="GET")
        assert st_html == 200
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)
        app.close()
    match = re.search(r"<script>([\s\S]*)</script>", html)
    assert match is not None
    full_js = match.group(1)

    chk = subprocess.run(["node", "--check"], input=full_js, capture_output=True, text=True, check=False)
    assert chk.returncode == 0, f"web_ui.html JS 语法校验失败：{chk.stderr}"

    pure_start = full_js.index("function escapeHtml(")
    pure_end = full_js.index("async function refreshStatus(")
    pure_js = full_js[pure_start:pure_end]

    tg_start = full_js.index("function updateTelegramRailStatus(")
    tg_end = full_js.index("async function refreshTelegramStatus(")
    tg_js = full_js[tg_start:tg_end]

    ev_start = full_js.index("const RUNTIME_EVENT_TYPES =")
    ev_end = full_js.index("async function enterAuthenticatedApp(")
    ev_js = full_js[ev_start:ev_end]

    wb_start = full_js.index("async function loadWorkbenchWatch(")
    wb_end = full_js.index("/* ============ 右侧工作台：长期记忆与运行态")
    wb_js = full_js[wb_start:wb_end]

    node_script = f"""
const assert = require("node:assert/strict");

function makeClassList(el) {{
  const set = new Set();
  return {{
    add(...cls) {{ for (const c of cls) set.add(c); el.className = Array.from(set).join(" "); }},
    remove(...cls) {{ for (const c of cls) set.delete(c); el.className = Array.from(set).join(" "); }},
    toggle(c, force) {{
      if (force === undefined) {{ if (set.has(c)) set.delete(c); else set.add(c); }}
      else if (force) set.add(c); else set.delete(c);
      el.className = Array.from(set).join(" ");
    }},
    contains(c) {{ return set.has(c); }},
  }};
}}

function makeElement(tag, id = "") {{
  const el = {{
    id,
    tagName: tag.toUpperCase(),
    className: "",
    _textContent: "",
    innerHTML: "",
    value: "",
    title: "",
    open: false,
    disabled: false,
    scrollTop: 0,
    scrollHeight: 0,
    clientHeight: 0,
    attrs: {{}},
    children: [],
    parentNode: null,
    style: {{}},
    listeners: {{}},
    get textContent() {{ return this._textContent; }},
    set textContent(v) {{ this._textContent = String(v); this.children = []; }},
    setAttribute(k, v) {{ this.attrs[k] = String(v); }},
    getAttribute(k) {{ return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null; }},
    appendChild(child) {{ child.parentNode = this; this.children.push(child); return child; }},
    removeChild(child) {{
      const i = this.children.indexOf(child);
      if (i !== -1) this.children.splice(i, 1);
      child.parentNode = null;
      return child;
    }},
    insertBefore(n, r) {{
      n.parentNode = this;
      const i = this.children.indexOf(r);
      if (i === -1) this.children.push(n);
      else this.children.splice(i, 0, n);
      return n;
    }},
    querySelector(sel) {{
      if (sel.startsWith(".")) {{
        const cls = sel.slice(1);
        return this.children.find((c) => c.className.split(/\\s+/).includes(cls)) || null;
      }}
      return null;
    }},
    addEventListener(ev, fn) {{ this.listeners[ev] = fn; }},
    get firstChild() {{ return this.children[0] || null; }},
  }};
  el.classList = makeClassList(el);
  return el;
}}

const elementsById = {{
  wbWatchMeta: makeElement("div", "wbWatchMeta"),
  watchInstructionsInput: makeElement("textarea", "watchInstructionsInput"),
  jobsList: makeElement("div", "jobsList"),
  wbJobsHeading: makeElement("div", "wbJobsHeading"),
  watchInboxPreview: makeElement("pre", "watchInboxPreview"),
  watchLogPreview: makeElement("pre", "watchLogPreview"),
  wbDayLogSummary: makeElement("summary", "wbDayLogSummary"),
  btnAskInbox: makeElement("button", "btnAskInbox"),
  jobsMsg: makeElement("div", "jobsMsg"),
  tgStatusBadge: makeElement("span", "tgStatusBadge"),
}};
const document = {{
  createElement: (tag) => makeElement(tag),
  getElementById: (id) => elementsById[id] || null,
  activeElement: null,
}};
const chatEl = makeElement("main", "chat");
const emptyEl = makeElement("div", "empty");
const toastStackEl = makeElement("div", "toastStack");
const watchDotEl = makeElement("span", "watchDot");
const tgStatusDot = makeElement("span", "tgStatusDot");
const tgStatusLabel = makeElement("span", "tgStatusLabel");
const btnTgStatus = makeElement("button", "btnTgStatus");
const modal = makeElement("div", "modal");

// 模拟 Safari 隐私模式抛出 SecurityError 的存储对象
const localStorage = {{
  getItem() {{ throw new Error("SecurityError: storage blocked"); }},
  setItem() {{ throw new Error("QuotaExceededError"); }},
}};
const sessionStorage = {{
  getItem() {{ throw new Error("SecurityError: session blocked"); }},
  setItem() {{ throw new Error("SecurityError"); }},
  removeItem() {{ throw new Error("SecurityError"); }},
}};

let chatId = "web-active";
let busy = false;
let wbOpen = true;
let wbActiveTab = "watch";
let watchInputDirty = false;
const callLog = [];
const scheduledCallbacks = [];

// 同步化定时器用于确定性检验防抖与分发行为
function setTimeout(fn, delay) {{
  const token = {{ fn, delay, cancelled: false }};
  scheduledCallbacks.push(token);
  return token;
}}
function clearTimeout(token) {{
  if (token) token.cancelled = true;
}}
function flushTimers() {{
  while (scheduledCallbacks.length > 0) {{
    const t = scheduledCallbacks.shift();
    if (!t.cancelled) t.fn();
  }}
}}

function refreshStatus() {{ callLog.push("status"); }}
function refreshTelegramStatus() {{ callLog.push("telegram"); }}
function refreshSessions() {{ callLog.push("sessions"); }}
function loadHistory() {{ callLog.push("history:" + chatId); }}
function loadWorkbenchMemory() {{ callLog.push("wb_memory"); }}
function showLoginOverlay() {{ callLog.push("login"); }}
function renderTelegramBadgeInto(el, tg) {{ el.textContent = String(tg.state || ""); }}
async function fetch() {{ return {{ ok: true, status: 200, async json() {{ return {{}}; }} }}; }}

{pure_js}
{tg_js}
{ev_js}
{wb_js}

async function runAll() {{
  // 1. 隐私模式 localStorage/sessionStorage 异常绝不中断执行
  assert.equal(safeLocalGet("my_helper_chat_id", "web"), "web");
  assert.doesNotThrow(() => safeLocalSet("my_helper_theme", "paper-dark"));
  assert.equal(safeSessionGet("my_helper_web_token", ""), "");
  assert.doesNotThrow(() => safeSessionSet("my_helper_web_token", "tok"));
  assert.doesNotThrow(() => safeSessionRemove("my_helper_web_token"));

  // 2. Markdown 全部 7 处边界修复实测
  // 2a. 行内三反引号不得吞噬后续普通文本为代码块
  const inlineTicks = renderMarkdownLite("你可以用 ``` 包裹代码\\n普通下一行");
  assert(!inlineTicks.includes("code-block"), "inline backticks must not open code fence: " + inlineTicks);
  assert(inlineTicks.includes("<p>") && inlineTicks.includes("普通下一行"));

  // 2b. 四反引号外围栏不被内部三反引号提前闭合
  const nestedFence = renderMarkdownLite("````markdown\\n```python\\nprint(1)\\n```\\n````");
  assert.equal((nestedFence.match(/code-block/g) || []).length, 1, "outer 4-backtick fence split prematurely: " + nestedFence);
  assert(nestedFence.includes("```python") && nestedFence.includes("print(1)"));

  // 2c. 粗体包裹行内代码、斜体、删除线与 5/6 级标题
  const boldCode = renderMarkdownLite("**使用 `docker compose` 启动** 与 *斜体* 和 ~~删除线~~");
  assert(boldCode.includes("<strong>使用 <code>docker compose</code> 启动</strong>"), "bold wrapping code failed: " + boldCode);
  assert(boldCode.includes("<em>斜体</em>"), "italic failed: " + boldCode);
  assert(boldCode.includes("<del>删除线</del>"), "strike failed: " + boldCode);
  assert(renderMarkdownLite("##### 五级标题").includes("<h6>五级标题</h6>"));

  // 2d. URL 中含平衡括号（如 Wikipedia 链接）不被截断，同时拦截 javascript: 伪协议
  const wiki = renderMarkdownLite("[Python](https://en.wikipedia.org/wiki/Python_(programming_language))");
  assert(
    wiki.includes('href="https://en.wikipedia.org/wiki/Python_(programming_language)"'),
    "balanced parens URL truncated: " + wiki
  );
  const badScheme = renderMarkdownLite("[xss](javascript:alert(1))");
  assert(!badScheme.includes("<a "), "javascript: link must be rejected: " + badScheme);
  const codeInUrl = renderMarkdownLite('[trick](https://example.com/`foo"onclick="alert(1)`)');
  assert(!codeInUrl.includes("<a "), "inline code token inside URL must not form malformed href: " + codeInUrl);

  // 2e. 表格代码内竖线与转义竖线不误切列，并包裹 .table-wrap 横向滚动容器
  const tbl = renderMarkdownLite("| 表达式 | 说明 |\\n| --- | --- |\\n| `a | b` | foo \\\\| bar |");
  assert(tbl.includes('<div class="table-wrap"><table>'), "missing .table-wrap: " + tbl);
  assert(tbl.includes("<td><code>a | b</code></td>"), "code pipe wrongly split: " + tbl);
  assert(tbl.includes("<td>foo | bar</td>"), "escaped pipe wrongly split: " + tbl);

  // 2f. 保留嵌套列表缩进层级
  const nestedList = renderMarkdownLite("- 顶层A\\n  - 子项A1\\n    - 孙项A1a\\n  - 子项A2\\n- 顶层B");
  assert.equal((nestedList.match(/<ul>/g) || []).length, 3, "nested list flattened: " + nestedList);
  assert.equal((nestedList.match(/<\\/ul>/g) || []).length, 3);

  // 3. 智能吸底防劫持：距底 <80px 自动跟随，用户上翻阅读时严禁抢滚动条
  chatEl.clientHeight = 400;
  chatEl.scrollHeight = 1000;
  chatEl.scrollTop = 100; // 距底 500px，用户正在回看上文
  const wrapS = makeElement("div");
  const bubbleS = makeElement("div");
  wrapS.appendChild(bubbleS);
  const ctxS = {{
    wrap: wrapS,
    bubble: bubbleS,
    toolState: {{ details: null, summary: null, count: 0, pending: [] }},
    thinkingState: {{ details: null, summary: null, body: null, text: "", collapsed: false, stepBreak: false }},
    replyText: "",
    textStepBreak: false,
  }};
  applyStreamEvent(ctxS, {{ type: "text_delta", text: "流式补充内容" }});
  assert.equal(chatEl.scrollTop, 100, "scrolled-up reader must NOT be hijacked");

  chatEl.scrollTop = 560; // 距底 40px < 80px，处于吸底区间
  applyStreamEvent(ctxS, {{ type: "text_delta", text: "继续输出" }});
  assert.equal(chatEl.scrollTop, 1000, "near-bottom reader should stay stuck to bottom");

  // 4. tool_execution_update：有界 4000 字符滚动 <pre class="tool-live-out">、纯 textContent 防 XSS 与耗时显示
  applyStreamEvent(ctxS, {{ type: "tool_start", tool: "run_command", arguments: '{{"command":"pytest"}}', call_id: "call-live" }});
  applyStreamEvent(ctxS, {{ type: "tool_execution_update", tool: "run_command", call_id: "call-live", chunk: "<img src=x onerror=alert(1)>\\n" + "X".repeat(4500), elapsed_ms: 1250 }});
  const pendingItem = ctxS.toolState.pending[0].item;
  const livePre = pendingItem.querySelector(".tool-live-out");
  assert(livePre !== null, "missing .tool-live-out element");
  assert.equal(livePre.innerHTML, "", ".tool-live-out must never use innerHTML");
  assert.equal(livePre.textContent.length, 4000, "live output must be capped at 4000 chars");
  assert(ctxS.toolState.summary.textContent.includes("1.25s"), "summary should show elapsed time");

  // 5. 事件分发与防覆盖守卫：busy 时禁刷当前会话历史、Telegram 不刷网页历史、proactive_status 实时更新、toast 纯 textContent
  callLog.length = 0;
  busy = true;
  handleRuntimeEvent("chat_updated", {{ chat_id: "web-active", payload: {{ source: "chat" }} }});
  flushTimers();
  assert(callLog.includes("sessions") && callLog.includes("status"));
  assert(!callLog.includes("history:web-active"), "must NOT clobber active streaming chat");

  callLog.length = 0;
  busy = false;
  handleRuntimeEvent("chat_updated", {{ chat_id: "web-active", payload: {{ source: "chat" }} }});
  flushTimers();
  assert(callLog.includes("history:web-active"), "idle active chat should refresh history");

  callLog.length = 0;
  handleRuntimeEvent("chat_updated", {{ chat_id: "", payload: {{ channel: "telegram", source: "chat" }} }});
  flushTimers();
  assert(!callLog.includes("history:web-active"), "telegram event must not reload web history");

  // proactive_status 更新侧栏状态与已打开弹窗徽标
  modal.classList.add("open");
  handleRuntimeEvent("proactive_status", {{ payload: {{ available: true, state: "running", bot_username: "my_demo_bot" }} }});
  assert.equal(tgStatusLabel.textContent, "Telegram · @my_demo_bot");
  assert.equal(elementsById.tgStatusBadge.textContent, "running");

  // background_task_done 弹出纸面 Toast（纯 textContent 零 XSS）
  handleRuntimeEvent("background_task_done", {{ payload: {{ execution_id: 9, status: "completed", exit_code: 0, duration_ms: 2300, command_preview: "<script>evil()</script>" }} }});
  assert.equal(toastStackEl.children.length, 1);
  assert.equal(toastStackEl.children[0].innerHTML, "");
  assert(toastStackEl.children[0].textContent.includes("#9") && toastStackEl.children[0].textContent.includes("退出码 0"));

  // jobs_updated 立即点亮 watchDotEl
  assert.equal(watchDotEl.classList.contains("visible"), false);
  handleRuntimeEvent("jobs_updated", {{ payload: {{ action: "added" }} }});
  assert.equal(watchDotEl.classList.contains("visible"), true);

  // 6. loadWorkbenchWatch 保护正在编辑或脏状态的 #watchInstructionsInput，并渲染 j.last_error
  auth_fetch = async (url) => {{
    if (url === "/api/watch") {{
      return {{
        ok: true,
        status: 200,
        async json() {{
          return {{
            today: "2026-12-06",
            watch_md: "SERVER_WATCH_MD",
            inbox_md: "- item1",
            day_log: "log1",
            summary: {{ today_wakes: 1, unconsumed_events: 2, last_daily_review_date: "2026-12-05" }},
          }};
        }},
      }};
    }}
    return {{
      ok: true,
      status: 200,
      async json() {{
        return {{
          jobs: [{{
            job_id: "job-1",
            status: "active",
            kind: "notify",
            schedule_type: "daily",
            spec: "09:00",
            payload: "交周报",
            next_run_at: "2026-12-07T09:00:00+08:00",
            last_error: "Telegram 502 <script>x</script>",
          }}],
        }};
      }},
    }};
  }};

  elementsById.watchInstructionsInput.value = "USER_UNSAVED_DRAFT";
  watchInputDirty = true;
  await loadWorkbenchWatch({{ forceWatchInput: false }});
  assert.equal(elementsById.watchInstructionsInput.value, "USER_UNSAVED_DRAFT", "dirty watch input must not be overwritten");

  // 聚焦态同样不得覆写
  watchInputDirty = false;
  document.activeElement = elementsById.watchInstructionsInput;
  await loadWorkbenchWatch({{ forceWatchInput: false }});
  assert.equal(elementsById.watchInstructionsInput.value, "USER_UNSAVED_DRAFT", "focused watch input must not be overwritten");

  // 非聚焦且干净时正常刷新，并校验 j.last_error 渲染为 .job-error 且零 innerHTML
  document.activeElement = null;
  await loadWorkbenchWatch({{ forceWatchInput: false }});
  assert.equal(elementsById.watchInstructionsInput.value, "SERVER_WATCH_MD");
  const jobRows = elementsById.jobsList.children;
  assert.equal(jobRows.length, 1);
  const infoCol = jobRows[0].children[0];
  const errEl = infoCol.querySelector(".job-error");
  assert(errEl !== null, "job last_error must be rendered as .job-error");
  assert.equal(errEl.innerHTML, "");
  assert(errEl.textContent.includes("Telegram 502 <script>x</script>"));

  // 7. parseEventStreamBlock 解析标准 SSE 帧并跳过 keepalive 注释
  assert.equal(parseEventStreamBlock(": keepalive"), null);
  const parsedSse = parseEventStreamBlock('id: 5\\nevent: model_changed\\ndata: {{"seq":5,"kind":"model_changed","payload":{{"llm_configured":true}}}}');
  assert(parsedSse !== null && parsedSse.event === "model_changed" && parsedSse.data.seq === 5);

  console.log("WEB_UI_EVENT_BUS_AND_MARKDOWN_OK");
}}

runAll().catch((err) => {{
  console.error(err);
  process.exit(1);
}});
"""
    proc = subprocess.run(["node", "-e", node_script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Node 前端实时同步与 Markdown 行为单测失败：{proc.stderr or proc.stdout}"
    assert "WEB_UI_EVENT_BUS_AND_MARKDOWN_OK" in proc.stdout


# 端到端实时流测试：通过真实 HTTP API 触发对话/嘱托/定时任务取消/后台命令完成，验证 /api/events 全链路推送一致事件
def test_web_chat_e2e_http_mutations_broadcast_over_events_sse(tmp_path: Path) -> None:
    app = AssistantApp(
        data_root=tmp_path / "e2e_events_data",
        llm=WebTestLLM([(AssistantMessage.from_text("E2E 实时同步回复", stop_reason="stop"), None)]),
        auto_consolidate=False,
        auto_compact=False,
    )
    server = create_web_server(app, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_port
    base_url = f"http://127.0.0.1:{port}"
    sock, st, _hdrs, buf = _open_sse_socket(port, "/api/events")
    try:
        assert st == 200
        hello, buf = _read_sse_block(sock, buf)
        assert hello is not None and _parse_sse_block(hello)[0] == "connected"

        # 1. POST /api/chat -> chat_updated
        st_chat, _ = _http_request(
            f"{base_url}/api/chat",
            method="POST",
            body={"message": "E2E 你好", "chat_id": "web-e2e-sync"},
        )
        assert st_chat == 200
        b1, buf = _read_sse_block(sock, buf)
        assert b1 is not None
        n1, d1 = _parse_sse_block(b1)
        assert n1 == "chat_updated" and d1 is not None and d1["chat_id"] == "web-e2e-sync"
        assert "E2E 实时同步回复" not in b1

        # 2. POST /api/watch/instructions -> watch_updated
        st_w, _ = _http_request(
            f"{base_url}/api/watch/instructions",
            method="POST",
            body={"content": "- 关注期末考试时间\n"},
        )
        assert st_w == 200
        b2, buf = _read_sse_block(sock, buf)
        assert b2 is not None
        n2, d2 = _parse_sse_block(b2)
        assert n2 == "watch_updated" and d2 is not None
        assert "关注期末考试时间" not in b2

        # 3. add_job + POST /api/jobs/cancel -> 2x jobs_updated
        job = app.schedule_store.add_job(
            chat_id="web-e2e-sync",
            kind="notify",
            schedule_type="daily",
            spec="09:00",
            payload="每日提醒",
        )
        b3, buf = _read_sse_block(sock, buf)
        assert b3 is not None and _parse_sse_block(b3)[0] == "jobs_updated"
        st_c, _ = _http_request(
            f"{base_url}/api/jobs/cancel",
            method="POST",
            body={"job_id": job.job_id},
        )
        assert st_c == 200
        b4, buf = _read_sse_block(sock, buf)
        assert b4 is not None
        n4, d4 = _parse_sse_block(b4)
        assert n4 == "jobs_updated" and d4 is not None
        assert d4["payload"]["action"] == "cancelled"
    finally:
        sock.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)
        app.close()
