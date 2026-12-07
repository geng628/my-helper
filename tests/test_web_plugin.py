"""联网搜索与网页正文提取插件（plugins/tools/web_tools.py）纯异步单元测试（TDD）。"""
from __future__ import annotations

import asyncio
import inspect
import json
import re
import socket
import time
from pathlib import Path
from typing import Any

import pytest

from personal_assistant.assistant.commands import ToolsConfig
from personal_assistant.assistant.memory import MemoryStore
from personal_assistant.shared import net_http as net_http_mod
from personal_assistant.shared.net_http import AsyncSafeHttpClient, SafeHttpResponse, SafeHttpStatusError
from plugins.fts5_retriever import FTS5Retriever
from plugins.tools import web_tools as wt
from plugins.tools.web_tools import (
    WebPolicy,
    async_resolve_and_validate_public_url,
    async_validate_public_url,
    execute_fetch_webpage,
    execute_web_search,
    extract_text_from_html,
    fetch_webpage,
    parse_bing_rss,
    parse_duckduckgo_html,
    validate_public_url,
    web_search,
)


# 测试插件能通过 config/tools.json 自动加载 web_search 与 fetch_webpage，且可由白名单随时开关
async def test_web_plugin_loads_via_tools_config_and_can_be_disabled(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    cfg = ToolsConfig.load(repo_root / "config" / "tools.json", project_root=repo_root)
    off_cfg_path = tmp_path / "tools.json"
    off_cfg_path.write_text(
        json.dumps({"enabled_tools": ["get_current_time"], "plugins": ["plugins"], "commands": []}),
        encoding="utf-8",
    )
    off_cfg = ToolsConfig.load(off_cfg_path, project_root=repo_root)
    try:
        assert "web_search" in cfg.enabled_tools
        assert "fetch_webpage" in cfg.enabled_tools
        registry = cfg.build_registry()
        assert "web_search" in registry.names
        assert "fetch_webpage" in registry.names

        off_reg = off_cfg.build_registry()
        assert "web_search" not in off_reg.names
        assert "fetch_webpage" not in off_reg.names
    finally:
        await cfg.plugin_manager.terminate_all()
        await off_cfg.plugin_manager.terminate_all()


# 测试 SSRF 护栏（同步与异步一致）：拦截非 http(s)、本机/内网/IDNA 变体、私网/云元数据与 Fake-IP 字面量绕过
async def test_validate_public_url_blocks_ssrf_and_non_http_schemes() -> None:
    # 构造返回固定 IP 的假 DNS 解析器
    def make_resolver(ip: str):
        # 返回与 socket.getaddrinfo 兼容的元组列表
        def _resolve(host: str, port: object, *args: object):
            del host, port, args
            return [(0, 0, 0, "", (ip, 0))]

        return _resolve

    for bad_url in (
        "",
        "file:///etc/passwd",
        "ftp://example.com/a.txt",
        "javascript:alert(1)",
        "http:///etc/passwd",
        "http://localhost:8765/api/status",
        "http://localhost。:8765/api/status",
        "http://mybox.local/secret",
        "https://service.internal/admin",
        "http://service。internal/admin",
    ):
        with pytest.raises(ValueError):
            validate_public_url(bad_url, resolve_dns=make_resolver("93.184.216.34"))
        with pytest.raises(ValueError):
            await async_validate_public_url(bad_url, resolve_dns=make_resolver("93.184.216.34"))

    for private_ip in (
        "127.0.0.1",
        "10.0.0.8",
        "172.16.0.1",
        "192.168.1.10",
        "169.254.169.254",
        "::1",
        "fc00::1",
        "fe80::1",
        "0.0.0.0",
    ):
        with pytest.raises(ValueError, match="公网"):
            validate_public_url("https://evil.example.com/", resolve_dns=make_resolver(private_ip))
        with pytest.raises(ValueError, match="公网"):
            await async_validate_public_url("https://evil.example.com/", resolve_dns=make_resolver(private_ip))

    assert validate_public_url("https://example.com/docs", resolve_dns=make_resolver("93.184.216.34")) == (
        "https://example.com/docs"
    )
    assert (
        await async_validate_public_url("https://example.com/docs", resolve_dns=make_resolver("93.184.216.34"))
        == "https://example.com/docs"
    )

    # 默认严格拦截 198.18.0.0/15 Fake-IP；仅显式 allow_fake_ip=True 时才允许域名解析到 Fake-IP（仍禁字面量及非规范 IP）
    with pytest.raises(ValueError, match="公网"):
        await async_validate_public_url("https://docs.python.org/", resolve_dns=make_resolver("198.18.0.1"))
    with pytest.raises(ValueError, match="公网"):
        await async_validate_public_url("https://docs.python.org/", resolve_dns=make_resolver("198.18.1.170"))
    assert (
        await async_validate_public_url(
            "https://docs.python.org/",
            resolve_dns=make_resolver("198.18.1.170"),
            allow_fake_ip=True,
        )
        == "https://docs.python.org/"
    )
    for fake_literal in ("http://198.18.1.170/", "http://198。18。1。170/", "http://0xc61201aa/"):
        with pytest.raises(ValueError, match="公网"):
            await async_validate_public_url(
                fake_literal,
                resolve_dns=make_resolver("198.18.1.170"),
                allow_fake_ip=True,
            )


# 测试 HTML 正文提取：保留标题和正文段落，剔除 script/style/nav/footer 噪声
def test_extract_text_from_html_strips_scripts_styles_and_extracts_title() -> None:
    html = """
    <html>
      <head>
        <title>测试文章标题 &amp; 副标题</title>
        <style>body { color: red; }</style>
        <script>console.log("secret_script");</script>
      </head>
      <body>
        <nav>首页 | 登录 | 广告</nav>
        <main>
          <h1>核心结论</h1>
          <p>Python 3.12 支持轻量构建个人 Agent。</p>
          <p>标准库与纯异步客户端足够轻量。</p>
        </main>
        <footer>版权所有 2026</footer>
      </body>
    </html>
    """
    title, text = extract_text_from_html(html)
    assert title == "测试文章标题 & 副标题"
    assert "核心结论" in text
    assert "Python 3.12 支持轻量构建个人 Agent。" in text
    assert "secret_script" not in text
    assert "color: red" not in text
    assert "首页 | 登录" not in text
    assert "版权所有" not in text


# 测试 fetch_webpage 的正常异步抓取、二进制拦截、TOAST 卸载保护与私网 SSRF 拦截
async def test_fetch_webpage_parses_html_enforces_limits_and_blocks_binary(tmp_path: Path) -> None:
    offload_dir = tmp_path / "workspace" / "tool_outputs"
    policy = WebPolicy(timeout=5.0, max_download_bytes=4096, max_output_bytes=200, offload_dir=offload_dir)

    # 固定公网 DNS
    def public_dns(host: str, port: object, *args: object):
        del host, port, args
        return [(0, 0, 0, "", ("93.184.216.34", 0))]

    long_html = "<html><head><title>示例</title></head><body><p>" + ("正文内容" * 80) + "</p></body></html>"

    # 返回 HTML 响应的异步桩
    async def _get_html(url: str, headers: dict[str, str], timeout: float, max_bytes: int) -> tuple[str, str, bytes]:
        del headers, timeout, max_bytes
        return url, "text/html; charset=utf-8", long_html.encode("utf-8")

    res_html = await execute_fetch_webpage(
        "https://example.com/article",
        policy,
        resolve_dns=public_dns,
        http_get=_get_html,
    )
    assert res_html.is_error is False
    out_html = res_html.content
    assert "标题：示例" in out_html
    assert "正文内容" in out_html
    assert "输出已截断" in out_html
    assert "data/workspace/tool_outputs/" in out_html

    # 二进制文件（如 PDF/图片）应明确拒绝
    async def _get_pdf(url: str, headers: dict[str, str], timeout: float, max_bytes: int) -> tuple[str, str, bytes]:
        del headers, timeout, max_bytes
        return url, "application/pdf", b"%PDF-1.7"

    res_bin = await execute_fetch_webpage(
        "https://example.com/file.pdf",
        policy,
        resolve_dns=public_dns,
        http_get=_get_pdf,
    )
    assert res_bin.is_error is True
    assert res_bin.content.startswith("错误：")
    assert "不支持" in res_bin.content

    # 尝试抓取本机回环地址应直接拦截（绝不发网络请求）
    called = {"flag": False}

    # 若被调用说明 SSRF 拦截失效
    async def should_not_run(*args: object) -> tuple[str, str, bytes]:
        del args
        called["flag"] = True
        return "", "text/plain", b""

    res_ssrf = await execute_fetch_webpage(
        "http://127.0.0.1:8765/api/status",
        policy,
        http_get=should_not_run,
    )
    assert res_ssrf.is_error is True
    assert res_ssrf.content.startswith("错误：")
    assert called["flag"] is False


# 测试 fetch_webpage 的 TOAST 卸载分页续读、2MB 下载上限与 SafeHttpResponse.truncated 显式提醒、以及 JSON 自动美化
async def test_fetch_webpage_toast_offload_download_cap_notice_and_json_pretty(tmp_path: Path) -> None:
    assert not hasattr(WebPolicy, "from_config")
    assert "config_path" not in inspect.signature(web_search).parameters
    assert "config_path" not in inspect.signature(fetch_webpage).parameters
    assert "abort_signal" not in inspect.signature(web_search).parameters
    assert "abort_signal" not in inspect.signature(fetch_webpage).parameters

    repo_root = Path(__file__).resolve().parent.parent
    raw_tools = json.loads((repo_root / "config" / "tools.json").read_text(encoding="utf-8"))
    default_policy = WebPolicy.from_dict(raw_tools["web"])
    assert default_policy.max_download_bytes >= 2 * 1024 * 1024

    offload_dir = tmp_path / "workspace" / "tool_outputs"
    policy = WebPolicy(timeout=5.0, max_download_bytes=64 * 1024, max_output_bytes=450, offload_dir=offload_dir)

    # 固定公网 DNS
    def public_dns(host: str, port: object, *args: object):
        del host, port, args
        return [(0, 0, 0, "", ("93.184.216.34", 0))]

    paragraphs = [f"<p>第 {i:02d} 段：分布式存储与一致性协议的详细工程说明。</p>" for i in range(1, 35)]
    paragraphs[29] = "<p>第 30 段：隐藏在文章尾部的核心基准指标 TOAST_ARTICLE_MARKER_881。</p>"
    article_html = f"<html><head><title>长文测试</title></head><body>{''.join(paragraphs)}</body></html>"
    res_out = await execute_fetch_webpage(
        "https://example.com/long-post",
        policy,
        resolve_dns=public_dns,
        http_get=lambda url, headers, timeout, max_bytes: (
            url,
            "text/html; charset=utf-8",
            article_html.encode("utf-8"),
        ),
    )
    assert res_out.is_error is False
    out = res_out.content
    assert "标题：长文测试" in out
    assert "输出已截断" in out
    assert "TOAST_ARTICLE_MARKER_881" not in out
    path_match = re.search(r"(data/workspace/tool_outputs/[A-Za-z0-9._-]+\.txt)", out)
    next_match = re.search(r"start_line=(\d+)", out)
    assert path_match is not None and next_match is not None

    memory = MemoryStore(tmp_path, retriever=FTS5Retriever())
    rest = memory.read_markdown(path_match.group(1), start_line=int(next_match.group(1)), end_line=100)
    assert "TOAST_ARTICLE_MARKER_881" in rest
    hits = memory.search_markdown("TOAST_ARTICLE_MARKER_881", root="data/workspace/tool_outputs")
    assert path_match.group(1) in hits

    # 原始响应超过 max_download_bytes（无论是元组超长还是 AsyncSafeHttpClient 返回已切片的 truncated=True）均须显式提示
    small_cap_policy = WebPolicy(timeout=5.0, max_download_bytes=120, max_output_bytes=4096, offload_dir=offload_dir)
    oversized_html = ("<html><body><p>" + ("超长源码" * 60) + "</p></body></html>").encode("utf-8")
    res_dl_cap = await execute_fetch_webpage(
        "https://example.com/huge",
        small_cap_policy,
        resolve_dns=public_dns,
        http_get=lambda url, headers, timeout, max_bytes: (url, "text/html; charset=utf-8", oversized_html),
    )
    assert res_dl_cap.is_error is False
    assert "下载上限" in res_dl_cap.content

    res_dl_safe_resp = await execute_fetch_webpage(
        "https://example.com/huge-safe-resp",
        small_cap_policy,
        resolve_dns=public_dns,
        http_get=lambda url, headers, timeout, max_bytes: SafeHttpResponse(
            url=url,
            status_code=200,
            content_type="text/html; charset=utf-8",
            headers={"content-type": "text/html; charset=utf-8"},
            body=oversized_html[:max_bytes],
            truncated=True,
        ),
    )
    assert res_dl_safe_resp.is_error is False
    assert "下载上限" in res_dl_safe_resp.content

    # 压缩单行 JSON 响应自动缩进换行，便于按行阅读与分页
    minified_json = json.dumps(
        {"items": [{"id": idx, "name": f"entry_{idx}", "detail": "x" * 20} for idx in range(25)]},
        separators=(",", ":"),
    ).encode("utf-8")
    res_json = await execute_fetch_webpage(
        "https://api.example.com/data",
        policy,
        resolve_dns=public_dns,
        http_get=lambda url, headers, timeout, max_bytes: (url, "application/json", minified_json),
    )
    assert res_json.is_error is False
    out_json = res_json.content
    assert "输出已截断" in out_json
    json_path_match = re.search(r"(data/workspace/tool_outputs/[A-Za-z0-9._-]+\.txt)", out_json)
    assert json_path_match is not None
    saved_json_lines = (tmp_path / "workspace" / "tool_outputs" / Path(json_path_match.group(1)).name).read_text(
        encoding="utf-8"
    ).splitlines()
    assert len(saved_json_lines) > 50
    assert any('"name": "entry_24"' in line for line in saved_json_lines)


# 测试 web_search：DuckDuckGo HTML 解包与优先搜索、Bing RSS 兜底、Tavily/Brave 切换以及空查询拦截
async def test_web_search_supports_duckduckgo_bing_tavily_and_brave(monkeypatch: pytest.MonkeyPatch) -> None:
    ddg_html = """
    <div class="result">
      <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fdocs.python.org%2F3%2Fwhatsnew%2F3.14.html&amp;rut=abc">
        What&#x27;s new in Python 3.14
      </a>
      <a class="result__snippet">Template strings (PEP 750) and deferred annotations.</a>
    </div>
    """
    ddg_items = parse_duckduckgo_html(ddg_html, limit=5)
    assert len(ddg_items) == 1
    assert ddg_items[0]["title"] == "What's new in Python 3.14"
    assert ddg_items[0]["url"] == "https://docs.python.org/3/whatsnew/3.14.html"
    assert "PEP 750" in ddg_items[0]["snippet"]

    rss_xml = """<?xml version="1.0" encoding="utf-8"?>
    <rss version="2.0"><channel>
      <item>
        <title>Python 官方文档</title>
        <link>https://docs.python.org/3/</link>
        <description>Python 标准库与语言参考。</description>
      </item>
      <item>
        <title>PEP 701</title>
        <link>https://peps.python.org/pep-0701/</link>
        <description>f-string 语法增强说明。</description>
      </item>
    </channel></rss>
    """
    parsed = parse_bing_rss(rss_xml, limit=5)
    assert len(parsed) == 2
    assert parsed[0]["title"] == "Python 官方文档"
    assert parsed[0]["url"] == "https://docs.python.org/3/"

    policy = WebPolicy(max_results=5)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("BRAVE_API_KEY", raising=False)

    res_ddg = await execute_web_search(
        "Python 3.14",
        policy,
        http_get=lambda url, headers, timeout, max_bytes: (url, "text/html", ddg_html.encode("utf-8")),
    )
    assert res_ddg.is_error is False
    assert "What's new in Python 3.14" in res_ddg.content
    assert "https://docs.python.org/3/whatsnew/3.14.html" in res_ddg.content

    res_fallback = await execute_web_search(
        "Python 3.12",
        policy,
        http_get=lambda url, headers, timeout, max_bytes: (
            (url, "text/html", b"<html></html>")
            if "duckduckgo" in url
            else (url, "application/xml", rss_xml.encode("utf-8"))
        ),
    )
    assert res_fallback.is_error is False
    assert "Python 官方文档" in res_fallback.content
    assert "https://docs.python.org/3/" in res_fallback.content

    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    res_tavily = await execute_web_search(
        "ReAct agent",
        policy,
        http_post_json=lambda url, payload, headers, timeout: {
            "results": [
                {"title": "ReAct Paper", "url": "https://arxiv.org/abs/2210.03629", "content": "Synergizing reasoning and acting."}
            ]
        },
    )
    assert res_tavily.is_error is False
    assert "ReAct Paper" in res_tavily.content
    assert "arxiv.org" in res_tavily.content

    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setenv("BRAVE_API_KEY", "brave-test")
    res_brave = await execute_web_search(
        "SQLite WAL",
        policy,
        http_get=lambda url, headers, timeout, max_bytes: (
            url,
            "application/json",
            json.dumps(
                {
                    "web": {
                        "results": [
                            {"title": "WAL Mode", "url": "https://sqlite.org/wal.html", "description": "Write-Ahead Logging."}
                        ]
                    }
                }
            ).encode("utf-8"),
        ),
    )
    assert res_brave.is_error is False
    assert "WAL Mode" in res_brave.content
    assert "sqlite.org/wal.html" in res_brave.content

    empty_search = await execute_web_search("   ", policy)
    assert empty_search.is_error is True and empty_search.content.startswith("错误：")


# 测试 SSRF 纵深防护：IPv6 内嵌私网、AsyncSafeHttpClient DNS Pinning 防 Rebinding、禁系统代理、跨域剥离鉴权头、慢滴超时与编码校验
async def test_web_plugin_ssrf_ipv6_dns_pinning_proxy_redirect_deadline_and_charset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    del tmp_path
    assert WebPolicy().allow_fake_ip is False
    assert WebPolicy.from_dict({}).allow_fake_ip is False
    assert WebPolicy.from_dict({"allow_fake_ip": True}).allow_fake_ip is True

    # 构造固定 IP 的假 DNS 解析器
    def make_resolver(ip: str):
        # 返回兼容 getaddrinfo 结构的单 IP 记录
        def _resolve(host: str, port: object, *args: object):
            del host, port, args
            return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", (ip, 0))]

        return _resolve

    # 1. 拦截 NAT64、ipv4_mapped、sixtofour、Teredo、deprecated IPv4-compatible 及多播地址
    for sneaky_ip in (
        "64:ff9b::127.0.0.1",
        "64:ff9b::169.254.169.254",
        "64:ff9b:1::127.0.0.1",
        "::ffff:127.0.0.1",
        "::ffff:169.254.169.254",
        "2002:7f00:0001::1",
        "2001:0000:4136:e378:8000:63bf:80ff:ffff",
        "::127.0.0.1",
        "::10.0.0.1",
        "224.0.0.1",
        "ff0e::1",
    ):
        with pytest.raises(ValueError, match="公网"):
            await async_validate_public_url("https://ipv6-ssrf.example/", resolve_dns=make_resolver(sneaky_ip))

    assert await async_resolve_and_validate_public_url(
        " https://Example.COM:8443/path ",
        resolve_dns=make_resolver("93.184.216.34"),
    ) == ("https://Example.COM:8443/path", "example.com", 8443, "93.184.216.34")

    # 2. 启动纯异步本地 TCP HTTP 服务器模拟远端目标（经 open_connection 桩将 93.184.216.34 导向本机端口）
    received_headers: list[dict[str, str]] = []
    received_paths: list[str] = []
    server_port_box: dict[str, int] = {"port": 0}

    # 处理单条原始 HTTP/1.1 测试连接（覆盖重定向、404、空体关闭、慢速滴水与 JSON POST 回显）
    async def _handle_conn(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            head = await reader.readuntil(b"\r\n\r\n")
        except (asyncio.IncompleteReadError, ConnectionError):
            writer.close()
            return
        lines = head.decode("latin-1").split("\r\n")
        req_line = lines[0].split(" ")
        method, path = req_line[0], req_line[1]
        hdrs: dict[str, str] = {}
        for line in lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                hdrs[k.strip().lower()] = v.strip()
        received_paths.append(path)
        received_headers.append(hdrs)
        port = server_port_box["port"]

        try:
            if method == "POST":
                content_len = int(hdrs.get("content-length") or "0")
                raw_body = await reader.readexactly(content_len) if content_len > 0 else b"{}"
                payload = json.loads(raw_body.decode("utf-8"))
                resp_body = json.dumps({"echo": payload.get("q"), "host": hdrs.get("host")}).encode("utf-8")
                writer.write(
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: application/json\r\n"
                    + f"Content-Length: {len(resp_body)}\r\nConnection: close\r\n\r\n".encode("ascii")
                    + resp_body
                )
                await writer.drain()
                return

            if path == "/redirect-cross":
                writer.write(
                    b"HTTP/1.1 302 Found\r\n"
                    + f"Location: http://other.example:{port}/target\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".encode("ascii")
                )
                await writer.drain()
                return
            if path == "/redirect-rebind":
                writer.write(
                    b"HTTP/1.1 302 Found\r\n"
                    + f"Location: http://rebind.example:{port}/secret\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".encode("ascii")
                )
                await writer.drain()
                return
            if path == "/redirect-loop":
                writer.write(
                    b"HTTP/1.1 302 Found\r\n"
                    + f"Location: http://origin.example:{port}/redirect-loop\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".encode("ascii")
                )
                await writer.drain()
                return
            if path == "/status-404":
                writer.write(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                await writer.drain()
                return
            if path == "/empty-close":
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                )
                await writer.drain()
                return
            if path == "/slow-close":
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nConnection: close\r\n\r\n")
                await writer.drain()
                for _ in range(15):
                    writer.write(b"x")
                    await writer.drain()
                    await asyncio.sleep(0.08)
                return

            body = json.dumps({"ok": True, "path": path}).encode("utf-8")
            writer.write(
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: application/json; charset=utf-8\r\n"
                + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode("ascii")
                + body
            )
            await writer.drain()
        except (ConnectionError, OSError):
            pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass

    server = await asyncio.start_server(_handle_conn, "127.0.0.1", 0)
    srv_port = int(server.sockets[0].getsockname()[1])
    server_port_box["port"] = srv_port

    captured_targets: list[tuple[str, int]] = []
    dns_calls = {"count": 0}

    # 第 1 次返回公网 IP，若后续误触发二次解析则故意返回 127.0.0.1（模拟 DNS Rebinding）
    def rebinding_dns(host: str, port: object, *args: object):
        del host, args
        dns_calls["count"] += 1
        ip = "93.184.216.34" if dns_calls["count"] == 1 else "127.0.0.1"
        return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", (ip, int(port) if isinstance(port, int) else 80))]

    real_open_conn = asyncio.open_connection

    # 拦截底层异步建连：记录真实直连目标（必须为 pinned_ip 而非域名）并将测试公网 IP 导向本机端口
    async def spy_open_connection(host: str, port: int, **kwargs: Any) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        captured_targets.append((host, port))
        if host == "93.184.216.34":
            return await real_open_conn("127.0.0.1", port, **kwargs)
        raise AssertionError(f"PinnedSSRFBackend 不应直连非钉住公网 IP：{host}")

    try:
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
        monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
        monkeypatch.setattr(net_http_mod.asyncio, "open_connection", spy_open_connection)

        # 2a. 单跳请求仅解析 1 次 DNS、TCP 直连 93.184.216.34、忽略 HTTP_PROXY、Host 保留原域名
        async with AsyncSafeHttpClient(resolve_dns=rebinding_dns) as rebind_client:
            resp_ok = await rebind_client.get(
                f"http://rebind.example:{srv_port}/ok",
                headers={"Authorization": "Bearer top-secret"},
                timeout=5.0,
                max_bytes=4096,
            )
            assert resp_ok.url.endswith("/ok")
            assert json.loads(resp_ok.body.decode("utf-8")) == {"ok": True, "path": "/ok"}
            assert dns_calls["count"] == 1
            assert captured_targets[0] == ("93.184.216.34", srv_port)
            assert received_headers[0]["host"] == f"rebind.example:{srv_port}"

        async with AsyncSafeHttpClient(resolve_dns=make_resolver("93.184.216.34")) as pub_client:
            # 保留 ;params 与中文非 ASCII 路径自动百分号编码
            semi_resp = await pub_client.get(
                f"http://rebind.example:{srv_port}/matrix;v=1.2?k=v",
                timeout=5.0,
                max_bytes=4096,
            )
            assert json.loads(semi_resp.body.decode("utf-8"))["path"] == "/matrix;v=1.2?k=v"

            zh_resp = await pub_client.get(
                f"http://rebind.example:{srv_port}/词条/中文?q=你好",
                timeout=5.0,
                max_bytes=4096,
            )
            zh_path = json.loads(zh_resp.body.decode("utf-8"))["path"]
            assert "%E8%AF%8D%E6%9D%A1" in zh_path and "q=%E4%BD%A0%E5%A5%BD" in zh_path

            # 2b. 跨域重定向剥离 Authorization 与 X-Subscription-Token
            received_headers.clear()
            received_paths.clear()
            await pub_client.get(
                f"http://origin.example:{srv_port}/redirect-cross",
                headers={"Authorization": "Bearer secret-auth", "X-Subscription-Token": "brave-secret"},
                timeout=5.0,
                max_bytes=4096,
            )
            assert received_paths == ["/redirect-cross", "/target"]
            assert "authorization" in received_headers[0]
            assert "x-subscription-token" in received_headers[0]
            assert "authorization" not in received_headers[1]
            assert "x-subscription-token" not in received_headers[1]

            # 2c. 重定向环超上限与 HTTP 404 结构化状态码错误
            with pytest.raises(ValueError, match="重定向次数"):
                await pub_client.get(
                    f"http://origin.example:{srv_port}/redirect-loop",
                    timeout=5.0,
                    max_bytes=4096,
                )
            with pytest.raises(SafeHttpStatusError) as http_exc:
                await pub_client.get(
                    f"http://origin.example:{srv_port}/status-404",
                    timeout=5.0,
                    max_bytes=4096,
                )
            assert http_exc.value.status_code == 404

            # execute_fetch_webpage 遇到 HTTP 404 返回结构化 is_error=True
            res_404 = await execute_fetch_webpage(
                f"http://origin.example:{srv_port}/status-404",
                WebPolicy(timeout=5.0),
                http_client=pub_client,
            )
            assert res_404.is_error is True
            assert "HTTP 404" in res_404.content
            assert res_404.details is not None and res_404.details.get("status") == 404

            # 2d. Connection: close 空响应与慢速滴水总截止时间超时
            empty_resp = await pub_client.get(
                f"http://origin.example:{srv_port}/empty-close",
                timeout=3.0,
                max_bytes=4096,
            )
            assert empty_resp.body == b""

            t_slow = time.monotonic()
            res_slow = await execute_fetch_webpage(
                f"http://origin.example:{srv_port}/slow-close",
                WebPolicy(timeout=0.25),
                http_client=pub_client,
            )
            assert time.monotonic() - t_slow < 0.6
            assert res_slow.is_error is True

        # 2e. 重定向跳发生 DNS Rebinding（第 2 次解析落入 127.0.0.1）必须立即拦截
        dns_calls["count"] = 0
        async with AsyncSafeHttpClient(resolve_dns=rebinding_dns) as rebind_client2:
            with pytest.raises(ValueError, match="公网"):
                await rebind_client2.get(
                    f"http://rebind.example:{srv_port}/redirect-rebind",
                    timeout=5.0,
                    max_bytes=4096,
                )

        # 2f. post_json 同样走 DNS Pinning（仅 1 次解析且直连 93.184.216.34，保留 Host）
        dns_calls["count"] = 0
        async with AsyncSafeHttpClient(resolve_dns=rebinding_dns) as post_client:
            post_res = await post_client.post_json(
                f"http://rebind.example:{srv_port}/search",
                {"q": "pinned-post"},
                timeout=5.0,
            )
            assert post_res == {"echo": "pinned-post", "host": f"rebind.example:{srv_port}"}
            assert dns_calls["count"] == 1

        # 2g. HTTPS 直连 pinned_ip 时仍保留逻辑主机名供 TLS SNI 与证书主机名校验
        observed_sni: list[str] = []

        # 记录 start_tls 传入的 server_hostname 而不执行真实 TLS 握手，验证 SNI 为逻辑域名而非 IP
        async def _fake_start_tls(
            self: net_http_mod._AsyncioPinnedStream,
            ssl_context: Any,
            server_hostname: str | bytes | None = None,
            timeout: float | None = None,
        ) -> net_http_mod._AsyncioPinnedStream:
            del ssl_context, timeout
            name = server_hostname.decode("ascii") if isinstance(server_hostname, bytes) else str(server_hostname)
            observed_sni.append(name)
            return self

        monkeypatch.setattr(net_http_mod._AsyncioPinnedStream, "start_tls", _fake_start_tls)
        async with AsyncSafeHttpClient(resolve_dns=make_resolver("93.184.216.34")) as tls_client:
            tls_resp = await tls_client.get(
                f"https://tls.example:{srv_port}/ok",
                timeout=3.0,
                max_bytes=4096,
            )
            assert tls_resp.url.endswith("/ok")
            assert json.loads(tls_resp.body.decode("utf-8")) == {"ok": True, "path": "/ok"}
            assert observed_sni == ["tls.example"]
            assert captured_targets[-1] == ("93.184.216.34", srv_port)
    finally:
        server.close()
        await server.wait_closed()

    # 3. DuckDuckGo 备用分支（href 位于 class="result__a" 之前）不得把 URL 与标题解包写反
    swapped_ddg_html = (
        '<a href="https://duckduckgo.com/l/?uddg=https%3A%2F%2Fdocs.python.org%2F3%2F" class="result__a">'
        'Python Official Docs</a><div class="result__snippet">Python docs snippet</div>'
    )
    ddg_items = wt.parse_duckduckgo_html(swapped_ddg_html, limit=5)
    assert ddg_items == [
        {
            "title": "Python Official Docs",
            "url": "https://docs.python.org/3/",
            "snippet": "Python docs snippet",
        }
    ]

    # 4. _extract_charset 通过 codecs.lookup 校验合法文本编码，未知或伪编码回退 utf-8
    assert wt._extract_charset("text/html; charset=gbk") == "gbk"
    assert wt._extract_charset("text/html; charset=rot13") == "utf-8"
    assert wt._extract_charset("text/html; charset=base64") == "utf-8"
    assert wt._extract_charset("text/html; charset=nonexistent-enc-99") == "utf-8"


# 回归测试（PR #170）：Tavily/Brave 返回非字典 JSON（如列表、字符串或 {"web": "bad"}）时安全返回 is_error=True
async def test_web_search_malformed_non_dict_json_payloads_return_error(monkeypatch: pytest.MonkeyPatch) -> None:
    policy = WebPolicy(max_results=5)

    monkeypatch.setenv("TAVILY_API_KEY", "tvly-malformed-test")
    monkeypatch.delenv("BRAVE_API_KEY", raising=False)
    for bad_tavily in (["err"], "plain-string", 42, None):
        # 返回非字典异常载荷以验证 Tavily 顶层类型守卫
        async def _bad_post(_u: str, _p: dict[str, object], _h: dict[str, str], _t: float, val: Any = bad_tavily) -> Any:
            return val

        res = await execute_web_search("test query", policy, http_post_json=_bad_post)
        assert res.is_error is True
        assert res.content.startswith("错误：")

    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setenv("BRAVE_API_KEY", "brave-malformed-test")
    for raw_payload in (b'["err"]', b'"oops"', b"null", b'{"web": "bad"}', b'{"web": [1, 2]}'):
        res_b = await execute_web_search(
            "test brave",
            policy,
            http_get=lambda u, _h, _t, _m, body=raw_payload: (u, "application/json", body),
        )
        assert res_b.is_error is True
        assert res_b.content.startswith("错误：")

    for empty_payload in (b"{}", b'{"web": null}'):
        res_empty = await execute_web_search(
            "empty brave",
            policy,
            http_get=lambda u, _h, _t, _m, body=empty_payload: (u, "application/json", body),
        )
        assert res_empty.is_error is False
        assert "未搜索到" in res_empty.content

    monkeypatch.delenv("BRAVE_API_KEY", raising=False)
    res_xml = await execute_web_search(
        "corrupt rss",
        policy,
        http_get=lambda u, _h, _t, _m: (
            (u, "text/html", b"<html></html>")
            if "duckduckgo" in u
            else (u, "application/xml", b"<rss><broken")
        ),
    )
    assert res_xml.is_error is True
    assert res_xml.content.startswith("错误：")
