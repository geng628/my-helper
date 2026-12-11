"""零构建原生静态前端（scripts/web_ui/）测试：/static/* 安全边界、零 CDN/零循环门禁与 Node 原生 ESM 行为验证。"""
from __future__ import annotations

import contextlib
import re
import shutil
import subprocess
from collections import deque
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
from starlette.types import ASGIApp, Message, Scope

from personal_assistant.assistant.app import build_app
from personal_assistant.assistant.channels.web import WebChannel
from personal_assistant.assistant.runtime import AssistantRuntime
from personal_assistant.assistant.web_auth import WebAuthStore
from personal_assistant.shared.primitives import REPO_ROOT

_LINK_CSS_RE = re.compile(r'<link\s+rel="stylesheet"\s+href="(/static/css/[^"]+)"\s*/?>')
_SCRIPT_MOD_RE = re.compile(r'<script\s+type="module"\s+src="(/static/js/[^"]+)"></script>')
_ESM_REL_IMPORT_RE = re.compile(r"""import\s+(?:[\s\S]*?from\s+)?["']\.\/([^"']+\.js)["']""")


@contextlib.asynccontextmanager
async def _open_web_channel(
    root: Path,
    *,
    auth_store: WebAuthStore | None = None,
    ui_html_path: Path | None = None,
    ui_static_dir: Path | None = None,
) -> AsyncIterator[WebChannel]:
    app = await build_app(
        data_root=root / "data", config_root=REPO_ROOT / "config", project_root=REPO_ROOT,
        auto_consolidate=False, auto_compact=False,
    )
    runtime = AssistantRuntime(app, start_scheduler=False, start_watchman=False, start_idle_consolidator=False)
    web = WebChannel(
        runtime, host="127.0.0.1", port=0, auth_store=auth_store,
        ui_html_path=ui_html_path, ui_static_dir=ui_static_dir, serve_http=False,
    )
    runtime.register_channel(web)
    await runtime.start()
    try:
        yield web
    finally:
        await runtime.aclose(timeout=3.0)


async def _raw_asgi_get(
    asgi_app: ASGIApp, *, path: str, raw_path: bytes, headers: list[tuple[bytes, bytes]] | None = None,
) -> tuple[int, dict[str, str], str]:
    status_code, resp_headers, body_chunks = 0, {}, []
    scope: Scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "GET", "scheme": "http",
        "path": path, "raw_path": raw_path, "query_string": b"",
        "headers": [(b"host", b"127.0.0.1:8765"), *(headers or ())],
        "server": ("127.0.0.1", 8765), "client": ("127.0.0.1", 54321),
    }

    async def receive() -> Message:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: Message) -> None:
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = int(message["status"])
            for k, v in message.get("headers", ()):
                resp_headers[k.decode("latin-1").lower()] = v.decode("latin-1")
        elif message["type"] == "http.response.body":
            chunk = message.get("body", b"")
            if isinstance(chunk, (bytes, bytearray)):
                body_chunks.append(bytes(chunk))

    await asgi_app(scope, receive, send)
    return status_code, resp_headers, b"".join(body_chunks).decode("utf-8", errors="replace")


async def _fetch_live_web_ui(
    client: httpx.AsyncClient,
) -> tuple[str, dict[str, str], dict[str, str]]:
    idx = await client.get("/")
    assert idx.status_code == 200 and idx.headers.get("cache-control") == "no-cache"
    html = idx.text

    css_urls = _LINK_CSS_RE.findall(html)
    assert len(css_urls) == 9 and css_urls[0] == "/static/css/tokens.css" and css_urls[-1] == "/static/css/overlays.css"
    css_map: dict[str, str] = {}
    for url in css_urls:
        r = await client.get(url)
        assert r.status_code == 200 and r.headers.get("content-type") == "text/css; charset=utf-8"
        assert r.headers.get("x-content-type-options") == "nosniff" and r.headers.get("cache-control") == "no-cache"
        assert r.headers.get("x-frame-options") == "DENY"
        assert r.headers.get("content-security-policy") == "frame-ancestors 'none'"
        css_map[url.rsplit("/", 1)[-1]] = r.text

    assert _SCRIPT_MOD_RE.findall(html) == ["/static/js/main.js"]
    js_map: dict[str, str] = {}
    queue: deque[str] = deque(["main.js"])
    while queue:
        name = queue.popleft()
        if name in js_map:
            continue
        r = await client.get(f"/static/js/{name}")
        assert r.status_code == 200 and r.headers.get("content-type") == "text/javascript; charset=utf-8"
        assert r.headers.get("x-content-type-options") == "nosniff" and r.headers.get("cache-control") == "no-cache"
        assert r.headers.get("x-frame-options") == "DENY"
        js_map[name] = r.text
        for dep in _ESM_REL_IMPORT_RE.findall(r.text):
            if dep not in js_map:
                queue.append(dep)
    assert len(js_map) == 18
    return html, css_map, js_map


async def test_static_assets_security_and_auth_boundary(tmp_path: Path) -> None:
    auth_store = WebAuthStore(tmp_path / "auth" / "web_auth.json")
    ticket = auth_store.issue_ticket()

    async with _open_web_channel(tmp_path / "sec", auth_store=auth_store) as web:
        transport = httpx.ASGITransport(app=web.asgi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            for url, expected_ct in (
                ("/", "text/html; charset=utf-8"),
                ("/index.html", "text/html; charset=utf-8"),
                ("/static/css/tokens.css", "text/css; charset=utf-8"),
                ("/static/js/main.js", "text/javascript; charset=utf-8"),
            ):
                r = await client.get(url)
                assert r.status_code == 200 and r.headers["content-type"] == expected_ct
                assert r.headers["x-content-type-options"] == "nosniff" and r.headers["cache-control"] == "no-cache"
                assert r.headers["x-frame-options"] == "DENY"

            assert (await client.post("/static/js/main.js", json={})).status_code == 401
            assert (await client.get("/static/js/main.js", headers={"Host": "evil.example"})).status_code == 403

            # 原始/解码穿越（.. / %2e / %2E / \ / NUL）绝不可绕过鉴权
            for raw_p, dec_p in (
                (b"/static/../api/status", "/static/../api/status"),
                (b"/static/../api/status", "/api/status"),
                (b"/static/%2e%2e/api/status", "/static/../api/status"),
                (b"/static/%2E%2E/api/status", "/static/../api/status"),
                (b"/static/..\\api/status", "/static/..\\api/status"),
                (b"/static/js/main%00.js", "/static/js/main\x00.js"),
                (b"/static/css/%2e%2e/js/main.js", "/static/css/../js/main.js"),
            ):
                st, _h, body = await _raw_asgi_get(web.asgi_app, path=dec_p, raw_path=raw_p)
                assert st == 401 and "llm_configured" not in body

            redeem = await client.post("/api/auth/ticket", json={"ticket": ticket})
            assert redeem.status_code == 200
            cookie_val = redeem.headers["set-cookie"].split(";", 1)[0].encode("latin-1")

            # 登录后测穿越、非 CSS/JS 扩展名、隐藏文件与多级子目录均统一 404
            for bad_raw, bad_path in (
                (b"/static/../api/status", "/static/../api/status"),
                (b"/static/%2e%2e/web_chat.py", "/static/../web_chat.py"),
                (b"/static/../../config/models.dsl", "/static/../../config/models.dsl"),
                (b"/static/index.html", "/static/index.html"),
                (b"/static/js/evil.py", "/static/js/evil.py"),
                (b"/static/.DS_Store", "/static/.DS_Store"),
                (b"/static/css/.hidden.css", "/static/css/.hidden.css"),
                (b"/static/js/nested/a.js", "/static/js/nested/a.js"),
                (b"/static/css/missing.css", "/static/css/missing.css"),
                (b"/static/css/%2e%2e/js/main.js", "/static/css/../js/main.js"),
            ):
                st, _h, body = await _raw_asgi_get(
                    web.asgi_app, path=bad_path, raw_path=bad_raw, headers=[(b"cookie", cookie_val)]
                )
                assert st == 404 and "llm_configured" not in body and "DEFAULT_UI_DIR" not in body

    # 符号链接逃逸（文件软链 + 目录软链）均必须 fail-closed 返回 404
    custom_root = tmp_path / "custom_ui"
    (custom_root / "js").mkdir(parents=True)
    (custom_root / "index.html").write_text("<!doctype html><html></html>", encoding="utf-8")
    secret_file = tmp_path / "secret.txt"
    secret_file.write_text("TOP_SECRET_LEAK", encoding="utf-8")
    (custom_root / "js" / "escape.js").symlink_to(secret_file)
    outside_css = tmp_path / "outside_css"
    outside_css.mkdir()
    (outside_css / "leak.css").write_text("body { color: red; }", encoding="utf-8")
    (custom_root / "css").symlink_to(outside_css)

    async with _open_web_channel(
        tmp_path / "sym", ui_html_path=custom_root / "index.html", ui_static_dir=custom_root
    ) as web_sym:
        transport = httpx.ASGITransport(app=web_sym.asgi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            for probe in ("/static/js/escape.js", "/static/css/leak.css"):
                r = await client.get(probe)
                assert r.status_code == 404 and "TOP_SECRET_LEAK" not in r.text


async def test_web_ui_live_bundle_zero_cdn_zero_cycles_and_syntax(tmp_path: Path) -> None:
    if shutil.which("node") is None:
        pytest.skip("本机未安装 node，跳过前端 ESM 语法与依赖门禁")

    async with _open_web_channel(tmp_path / "bundle") as web:
        transport = httpx.ASGITransport(app=web.asgi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            html, css_map, js_map = await _fetch_live_web_ui(client)

    assert re.search(r"\bon[a-z]+\s*=", html, flags=re.IGNORECASE) is None
    assert re.search(r"<script(?![^>]*\bsrc=)[^>]*>[\s\S]*?</script>", html, flags=re.IGNORECASE) is None
    combined = "\n".join([html, *css_map.values(), *js_map.values()])
    assert re.search(r"<(?:script|link|img|iframe)\b[^>]*(?:src|href)\s*=\s*[\"']https?://", html, flags=re.IGNORECASE) is None
    assert re.search(r"url\(\s*[\"']?https?://", combined, flags=re.IGNORECASE) is None
    for forbidden in (
        "@import", "cdn.jsdelivr.net", "unpkg.com", "cdnjs.cloudflare.com",
        "fonts.googleapis.com", "gstatic.com", "tailwindcss", "window.prompt",
        "EventSource", "@userinfobot",
    ):
        assert forbidden not in combined, f"发现禁止出现的外部依赖或符号：{forbidden!r}"

    # Kahn 拓扑排序验证 18 个 JS 模块 0 循环依赖
    adj: dict[str, list[str]] = {name: [] for name in js_map}
    indeg: dict[str, int] = {name: 0 for name in js_map}
    for name, src in js_map.items():
        for dep in _ESM_REL_IMPORT_RE.findall(src):
            assert dep in js_map, f"{name} 导入不存在模块：{dep}"
            adj[dep].append(name)
            indeg[name] += 1
    q = deque(sorted(k for k, v in indeg.items() if v == 0))
    visited = 0
    while q:
        u = q.popleft()
        visited += 1
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    assert visited == len(js_map), f"检测到 JS 模块循环依赖：{[k for k, v in indeg.items() if v > 0]}"

    js_dir = tmp_path / "js"
    js_dir.mkdir()
    for name, src in js_map.items():
        target = js_dir / name
        target.write_text(src, encoding="utf-8")
        proc = subprocess.run(["node", "--check", str(target)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"node --check 失败 ({name})：{proc.stderr}"


async def test_web_ui_esm_markdown_format_parts_and_settings(tmp_path: Path) -> None:
    if shutil.which("node") is None:
        pytest.skip("本机未安装 node，跳过前端原生 ESM 单元测试")

    async with _open_web_channel(tmp_path / "esm") as web:
        transport = httpx.ASGITransport(app=web.asgi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            _html, _css_map, js_map = await _fetch_live_web_ui(client)

    js_dir = tmp_path / "js"
    js_dir.mkdir()
    for name, src in js_map.items():
        (js_dir / name).write_text(src, encoding="utf-8")

    harness = r"""
import assert from "node:assert/strict";
import path from "node:path";
import { pathToFileURL } from "node:url";

const dir = process.argv[1];
const imp = (f) => import(pathToFileURL(path.join(dir, f)).href);

// 1) markdown.js：7 项格式边界修复 + 22 组 XSS 载荷拦截 + ReDoS <50ms
const { renderMarkdownLite, isSafeMarkdownHref } = await imp("markdown.js");
const midFence = renderMarkdownLite("前缀 ```not_block``` 后缀");
assert(!midFence.includes("code-block") && midFence.includes("<code>not_block</code>"));
const inlineTriple = renderMarkdownLite("```inline_code```");
assert(!inlineTriple.includes("code-block") && inlineTriple.includes("<code>inline_code</code>"));
const nestedFence = renderMarkdownLite("````markdown\n```python\nprint('hi')\n```\n````");
assert(nestedFence.includes('<span class="code-lang">markdown</span>') && nestedFence.includes("print(&#39;hi&#39;)"));
const nestedList = renderMarkdownLite("- 父1\n  - 子1a\n    - 孙1a1\n- 父2\n  1. 有序1\n  2. 有序2");
assert(nestedList.includes("<ul><li>父1<ul><li>子1a<ul><li>孙1a1</li></ul></li></ul></li>"));
assert(nestedList.includes("<li>父2<ol><li>有序1</li><li>有序2</li></ol></li>"));
const boldCode = renderMarkdownLite("**`npm run test`** 和 ``a `b` c`` 以及 **粗体 *斜体***, ***双强***");
assert(boldCode.includes("<strong><code>npm run test</code></strong>") && boldCode.includes("<code>a `b` c</code>"));
assert(boldCode.includes("<strong>粗体 <em>斜体</em></strong>, <strong><em>双强</em></strong>"));
const wiki = renderMarkdownLite("[Rust](https://en.wikipedia.org/wiki/Rust_(programming_language))");
assert(wiki.includes('href="https://en.wikipedia.org/wiki/Rust_(programming_language)"'));
assert(!renderMarkdownLite("[bad](https://example.com/\u0000evil)").includes("<a "));
assert.equal(isSafeMarkdownHref("https://example.com/\u0000x", "@@MKDPH"), false);
assert(!renderMarkdownLite("[broken](https://example.com/a_(b)").includes("<a "));
const tbl = renderMarkdownLite("| 表达式 | 说明 |\n|---|---|\n| `a|b` | x\\|y |");
assert(tbl.includes('<div class="table-wrap"><table>') && tbl.includes("<td><code>a|b</code></td><td>x|y</td>"));
const h56 = renderMarkdownLite("##### 五级\n###### 六级\n*斜体* 2 * 3 * 4 ~~删除~~");
assert(h56.includes("<h6>五级</h6>") && h56.includes("<em>斜体</em>") && h56.includes("2 * 3 * 4") && h56.includes("<del>删除</del>"));

const xssPayloads = [
  "<script>alert(1)</script>", "<img src=x onerror=alert(1)>", "<svg/onload=alert(1)>",
  '<iframe src="javascript:alert(1)"></iframe>', "<body onload=alert(1)>", "<details open ontoggle=alert(1)>",
  "[c](javascript:alert(1))", "[c](JAVASCRIPT:alert(1))", "[c](data:text/html,<script>alert(1)</script>)",
  "[c](vbscript:msgbox(1))", '[c](https://example.com/"onclick="alert(1))', "[c](https://example.com/'onmouseover='alert(1))",
  "[c](https://example.com/\u0000alert(1))", "[c](https://example.com/\njavascript:alert(1))",
  "[c](https://example.com/<script>)", "[c](https://example.com/`alert`)", "```<script>alert(1)</script>\ncode\n```",
  "| <img src=x onerror=alert(1)> | [b](javascript:alert(1)) |\n|---|---|\n| <svg onload=alert(1)> | ok |",
  "##### <script>alert(1)</script>", "- <img src=x onerror=alert(1)>\n  - <svg onload=alert(1)>",
  "**`<script>alert(1)</script>`**", "[<img src=x onerror=alert(1)>](https://example.com/safe)",
];
assert.equal(xssPayloads.length, 22);
const allowedTags = new Set([
  "p", "br", "h2", "h3", "h4", "h5", "h6", "hr", "blockquote", "ul", "ol", "li",
  "strong", "em", "del", "code", "pre", "div", "span", "button", "table", "thead", "tbody", "tr", "th", "td", "a",
]);
for (const payload of xssPayloads) {
  const rendered = renderMarkdownLite(payload);
  for (const m of rendered.matchAll(/<\s*(\/?)\s*([a-zA-Z0-9-]+)([^>]*)>/g)) {
    const isClose = m[1] === "/", tag = m[2].toLowerCase(), attrs = m[3] || "";
    assert(allowedTags.has(tag), `disallowed <${tag}> for ${payload}`);
    if (!isClose) {
      assert(!/\bon[a-z]+\s*=/i.test(attrs) && !/\b(?:src|style|srcdoc)\s*=/i.test(attrs));
      if (tag === "a") {
        const href = attrs.match(/\bhref\s*=\s*"([^"]*)"/i);
        assert(href && /^https?:\/\//i.test(href[1]) && attrs.includes('rel="noopener noreferrer"'));
      }
    }
  }
}
for (const adv of ["**" + " *a*".repeat(40), "***" + " *a*".repeat(40), "~~" + " ~a".repeat(40)]) {
  const t0 = performance.now();
  assert(renderMarkdownLite(adv).length > 0 && performance.now() - t0 < 50);
}

// 2) format.js：票据提取、主题/字体/宽度、日期分组与 SSE 块解析
const fmt = await imp("format.js");
assert.equal(fmt.extractTicketFromHash("#t=abc_123-XYZ"), "abc_123-XYZ");
assert.equal(fmt.extractTicketFromHash("#foo=1&t=tok%2B9"), "tok+9");
assert.equal(fmt.extractTicketFromInput("http://127.0.0.1:8765/#t=url_42"), "url_42");
assert.equal(fmt.extractTicketFromInput("plain-token"), "");
assert.equal(fmt.resolveInitialTheme("ochre-dark", false), "ochre-dark");
assert.equal(fmt.resolveInitialTheme("bad", true), "paper-dark");
assert.equal(fmt.resolveInitialReadingFont("sans"), "sans");
assert.equal(fmt.clampWorkbenchWidth(120), 260);
assert.equal(fmt.clampWorkbenchWidth(900), 540);
const refNow = new Date(2026, 11, 6, 15, 0, 0);
const grouped = fmt.groupSessionsByDate([
  { chat_id: "s1", title: "今", updated_at: new Date(2026, 11, 6, 10, 0, 0).toISOString() },
  { chat_id: "s2", title: "昨", updated_at: new Date(2026, 11, 5, 18, 0, 0).toISOString() },
  { chat_id: "s3", title: "周", updated_at: new Date(2026, 11, 3, 9, 0, 0).toISOString() },
  { chat_id: "s4", title: "早", updated_at: new Date(2026, 10, 1, 9, 0, 0).toISOString() },
], refNow);
assert.deepEqual(grouped.map((g) => g.label), ["今天", "昨天", "7 天内", "更早"]);
assert.deepEqual(fmt.parseSseEventBlock('event: text_delta\ndata: {"text":"hi"}'), {
  event: "text_delta", data: '{"text":"hi"}',
});

// 3) settings_models.js：防误填 API Key 预警与无损 payload 裁剪
const { checkApiKeyInputWarning, buildModelSetupPayload } = await imp("settings_models.js");
for (const u of ["http://127.0.0.1:7890", "https://api.deepseek.com/v1", "socks5://127.0.0.1:1080", "wss://p.example"]) {
  assert(checkApiKeyInputWarning(u).includes("代理地址"));
}
assert(checkApiKeyInputWarning("123456:AAH_tg_bot_token_1234567890").includes("Telegram 机器人 Token"));
assert(checkApiKeyInputWarning("sk-abc def").includes("空格"));
assert.equal(checkApiKeyInputWarning("sk-proj-abcDEF_123-456"), "");
const presets = [{ id: "deepseek", needs_key: true }, { id: "ollama", needs_key: false }];
assert.deepEqual(
  buildModelSetupPayload("ollama", presets, { apiKey: "sk-x", model: "qwen2.5:7b", baseUrl: "https://x" }),
  { preset: "ollama", api_key: "", model: "qwen2.5:7b", base_url: "" }
);

// 3b) watch_render.js：默认参数 state.watchInstructionsDirty 与 formatWatchEventTime 回退 formatTraceTime
const wr = await imp("watch_render.js"), { state: appState } = await imp("state.js");
appState.watchInstructionsDirty = false;
assert.equal(wr.shouldOverwriteWatchInput({}), true);
appState.watchInstructionsDirty = true;
assert.equal(wr.shouldOverwriteWatchInput({}), false);
appState.watchInstructionsDirty = false;
assert.equal(wr.formatWatchEventTime("2026-12-11T09:15:00Z"), "12-11 09:15");
assert.equal(wr.formatWatchEventTime("12:34:56"), fmt.formatTraceTime("12:34:56"));
assert.equal(wr.shiftIsoDate("2026-12-11", -1), "2026-12-10");
assert(wr.isSafeWatchHref("https://example.com/feed.xml") && !wr.isSafeWatchHref("javascript:alert(1)"));

// 4) 极简 DOM stub 验证 message_parts.js、stream_messages.js 与 model_quick.js 零 innerHTML 安全渲染
function makeEl(tag) {
  return {
    tagName: String(tag).toUpperCase(), className: "", _text: "", _html: "", title: "", open: false, disabled: false,
    attrs: {}, children: [], listeners: {}, style: {}, parentNode: null, scrollTop: 0, scrollHeight: 100, clientHeight: 100,
    classList: { toggle() {}, add() {}, remove() {}, contains() { return false; } },
    get textContent() { return this._text; },
    set textContent(v) { this._text = String(v); if (this._text === "") this.children = []; },
    get innerHTML() { return this._html; }, set innerHTML(v) { this._html = String(v); },
    setAttribute(k, v) { this.attrs[k] = String(v); },
    getAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null; },
    appendChild(c) { c.parentNode = this; this.children.push(c); return c; },
    insertBefore(n, r) { n.parentNode = this; const i = this.children.indexOf(r); i === -1 ? this.children.push(n) : this.children.splice(i, 0, n); return n; },
    querySelector(sel) {
      const cls = sel.startsWith(".") ? sel.slice(1) : null;
      for (const c of this.children) { if (cls && c.className.split(/\s+/).includes(cls)) return c; const d = c.querySelector(sel); if (d) return d; }
      return null;
    },
    addEventListener(ev, fn) { this.listeners[ev] = fn; },
  };
}
const byId = { chat: makeEl("div"), emptyState: makeEl("div") };
globalThis.document = { documentElement: makeEl("html"), getElementById: (id) => byId[id] || null, createElement: makeEl, createElementNS: (_ns, tag) => makeEl(tag) };
const { initDom } = await imp("state.js");
initDom(globalThis.document);
const { renderOutboundFiles } = await imp("message_parts.js");
const { appendMessage, applyStreamEvent } = await imp("stream_messages.js");
const { renderModelQuickMenuItems } = await imp("model_quick.js");

const wrap = appendMessage("assistant", "思考中…");
const ctx = {
  wrap, bubble: wrap.querySelector(".bubble"),
  toolState: { details: null, summary: null, count: 0, pending: [] },
  thinkingState: { details: null, summary: null, body: null, text: "", collapsed: false }, replyText: "",
};
applyStreamEvent(ctx, { type: "thinking_delta", text: "推导 <img src=x onerror=alert(1)>" });
assert(ctx.thinkingState.details.open && !ctx.thinkingState.body.innerHTML.toLowerCase().includes("<img"));
applyStreamEvent(ctx, { type: "tool_start", tool: "run_command", arguments: '{"cmd":"ls"}', call_id: "c1" });
applyStreamEvent(ctx, { type: "tool_execution_update", tool: "run_command", call_id: "c1", chunk: "A".repeat(3000) });
applyStreamEvent(ctx, { type: "tool_execution_update", tool: "run_command", call_id: "c1", chunk: "B".repeat(2500) });
const livePre = ctx.toolState.pending[0].item.querySelector(".tool-live-out");
assert.equal(livePre.textContent.length, 4000);
assert.equal(livePre.innerHTML, "");
applyStreamEvent(ctx, { type: "tool_step", tool: "run_command", arguments: '{"cmd":"ls"}', observation: "ok", duration_ms: 5, call_id: "c1" });
assert.equal(ctx.toolState.summary.textContent, "工具调用轨迹（1 步）");
applyStreamEvent(ctx, { type: "text_delta", text: "最终**回答**" });
assert.equal(ctx.thinkingState.details.open, false);
assert(ctx.bubble.innerHTML.includes("<strong>回答</strong>"));

const cardWrap = makeEl("div");
renderOutboundFiles(cardWrap, [{
  rel_path: "out/a.txt", filename: "<img src=x onerror=alert(1)>.txt", kind: "file", media_type: "text/plain", size_bytes: 2048, caption: "<script>alert(1)</script>",
}]);
let svgCount = 0;
function assertZeroInnerHtml(node) { assert.equal(node.innerHTML, ""); if (node.tagName === "SVG") svgCount += 1; for (const ch of node.children) assertZeroInnerHtml(ch); }
assertZeroInnerHtml(cardWrap.children[0]);
assert(svgCount >= 2);

const qList = makeEl("div"), picked = [];
const cnt = renderModelQuickMenuItems(qList, {
  configured: {
    default: "deepseek", roles: { watch: "xss<img src=x>" },
    models: { deepseek: { model: "deepseek-chat", api: "openai-completions", api_key_configured: true }, "xss<img src=x>": { model: "<script>evil()</script>", api: "openai-completions", api_key_configured: true } },
  },
}, { activeAlias: "deepseek", switching: false, onSelect: (a) => picked.push(a) });
assert.equal(cnt, 2);
assertZeroInnerHtml(qList);
qList.children[1].listeners.click({ stopPropagation() {} });
assert.deepEqual(picked, ["xss<img src=x>"]);
renderModelQuickMenuItems(qList, { configured: { default: "deepseek", roles: {}, models: { deepseek: { model: "deepseek-chat", api: "openai-completions" } } } }, { activeAlias: "deepseek", switching: true });
assert.equal(qList.children[0].disabled, true);
console.log("WEB_UI_ESM_OK");
"""
    proc = subprocess.run(["node", "--input-type=module", "-e", harness, str(js_dir)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Node ESM 单测失败：{proc.stderr or proc.stdout}"
    assert "WEB_UI_ESM_OK" in proc.stdout
