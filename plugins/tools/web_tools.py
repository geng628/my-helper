"""联网搜索与网页正文提取插件（零第三方依赖）：支持防 SSRF DNS Pinning 直连抓网页与多后端联网搜索。"""
from __future__ import annotations

import codecs
import http.client
import json
import os
import re
import socket
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, quote, unquote, urlparse, urlsplit

from personal_assistant.agent.tools import ToolExecutionResult, tool
from personal_assistant.ai.protocol import AbortSignal, StreamAbortedError
from personal_assistant.shared.net_http import (
    DEFAULT_USER_AGENT,
    DnsResolver,
    abort_http_connection as _abort_http_connection,
    connect_pinned as _connect_pinned,
    encode_request_target as _encode_request_target,
    pinned_http_get,
    read_body_with_deadline,
    refresh_socket_timeout as _refresh_socket_timeout,
    resolve_and_validate_public_url,
    validate_public_url,
)
from personal_assistant.shared.output_truncation import DEFAULT_SOFT_WRAP_CHARS, truncate_or_offload, truncate_utf8

SKIP_HTML_TAGS = frozenset({"script", "style", "noscript", "svg", "iframe", "nav", "footer", "header"})
BLOCK_HTML_TAGS = frozenset(
    {"p", "div", "section", "article", "main", "h1", "h2", "h3", "h4", "h5", "h6", "li", "tr", "br", "pre", "blockquote"}
)
ALLOWED_CONTENT_PREFIXES = ("text/", "application/json", "application/xml", "application/xhtml+xml")

HttpGetFn = Callable[[str, dict[str, str], float, int], tuple[str, str, bytes]]
HttpPostJsonFn = Callable[[str, dict[str, object], dict[str, str], float], dict[str, object]]


# 联网插件的安全与资源限制策略（从 config/tools.json 的 web 段读取）
@dataclass(frozen=True)
class WebPolicy:
    timeout: float = 15.0
    max_download_bytes: int = 2 * 1024 * 1024
    max_output_bytes: int = 8192
    max_results: int = 5
    offload_dir: Path | None = None
    allow_fake_ip: bool = False

    # 从主板注入的 web 配置字典直接构建 WebPolicy（缺省使用安全默认值）
    @classmethod
    def from_dict(cls, web_cfg: Mapping[str, object] | None = None, *, offload_dir: Path | None = None) -> "WebPolicy":
        cfg = web_cfg or {}
        raw_timeout = cfg.get("timeout", 15.0)
        raw_dl = cfg.get("max_download_bytes", 2 * 1024 * 1024)
        raw_out = cfg.get("max_output_bytes", 8192)
        raw_res = cfg.get("max_results", 5)
        timeout = float(raw_timeout) if isinstance(raw_timeout, (int, float, str)) and not isinstance(raw_timeout, bool) else 15.0
        max_download = int(raw_dl) if isinstance(raw_dl, (int, float, str)) and not isinstance(raw_dl, bool) else 2 * 1024 * 1024
        max_output = int(raw_out) if isinstance(raw_out, (int, float, str)) and not isinstance(raw_out, bool) else 8192
        max_results = int(raw_res) if isinstance(raw_res, (int, float, str)) and not isinstance(raw_res, bool) else 5
        return cls(
            timeout=timeout,
            max_download_bytes=max_download,
            max_output_bytes=max_output,
            max_results=max(1, min(10, max_results)),
            offload_dir=offload_dir,
            allow_fake_ip=bool(cfg.get("allow_fake_ip", False)),
        )


# 基于标准库 HTMLParser 的轻量网页标题与可见正文提取器
class _HTMLTextExtractor(HTMLParser):
    # 初始化标签跳过深度、标题状态与文本缓冲
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []

    # 遇到起始标签时更新忽略深度、标题状态或插入段落换行
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower = tag.lower()
        if lower in SKIP_HTML_TAGS:
            self._skip_depth += 1
        elif lower == "title" and self._skip_depth == 0:
            self._in_title = True
        elif lower in BLOCK_HTML_TAGS and self._skip_depth == 0:
            self.text_parts.append("\n")

    # 遇到闭合标签时恢复嵌套状态或追加段落换行
    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if lower in SKIP_HTML_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
        elif lower == "title":
            self._in_title = False
        elif lower in BLOCK_HTML_TAGS and self._skip_depth == 0:
            self.text_parts.append("\n")

    # 收集可见文本节点（忽略脚本、样式与页眉页脚区域）
    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            (self.title_parts if self._in_title else self.text_parts).append(data)


# 从 HTML 字符串提取干净的页面标题与纯文本正文
def extract_text_from_html(html: str) -> tuple[str, str]:
    parser = _HTMLTextExtractor()
    parser.feed(html)
    parser.close()
    title = " ".join("".join(parser.title_parts).split())
    lines = [" ".join(line.split()) for line in "".join(parser.text_parts).splitlines()]
    return title, "\n".join(line for line in lines if line)


# 从 Content-Type 提取并校验合法文本字符编码，未知或伪编码安全回退 utf-8
def _extract_charset(content_type: str) -> str:
    match = re.search(r"charset\s*=\s*\"?([A-Za-z0-9._-]+)\"?", content_type, flags=re.IGNORECASE)
    if not match:
        return "utf-8"
    try:
        info = codecs.lookup(match.group(1))
    except LookupError:
        return "utf-8"
    return info.name if getattr(info, "_is_text_encoding", True) else "utf-8"


# 若协同取消信号已触发，立即抛出 StreamAbortedError 终止网页/搜索请求
def _raise_if_web_aborted(abort_signal: AbortSignal | None) -> None:
    if abort_signal is not None and abort_signal.aborted:
        raise StreamAbortedError(abort_signal.reason or "请求已取消")


# 委托共享底座在总截止时间与字节上限内读取响应体，取消时映射为 StreamAbortedError
def _read_body_with_deadline(
    resp: object,
    max_bytes: int,
    deadline: float,
    *,
    sock: Any = None,
    abort_signal: AbortSignal | None = None,
) -> bytes:
    return read_body_with_deadline(
        resp,
        max_bytes,
        deadline,
        sock=sock,
        abort_signal=abort_signal,
        abort_exc_factory=StreamAbortedError,
    )


# 委托共享安全网络底座发起 DNS Pinning GET 请求（保留 web_tools.resolve_and_validate_public_url 解析口）
def _default_http_get(
    url: str,
    headers: dict[str, str],
    timeout: float,
    max_bytes: int,
    *,
    resolve_dns: DnsResolver = socket.getaddrinfo,
    allow_fake_ip: bool = False,
    ssl_context: Any = None,
    abort_signal: AbortSignal | None = None,
) -> tuple[str, str, bytes]:
    return pinned_http_get(
        url,
        headers,
        timeout,
        max_bytes,
        user_agent=DEFAULT_USER_AGENT,
        resolve_url=lambda u: resolve_and_validate_public_url(u, resolve_dns=resolve_dns, allow_fake_ip=allow_fake_ip),
        ssl_context=ssl_context,
        abort_signal=abort_signal,
        abort_exc_factory=StreamAbortedError,
    )


# 尝试将压缩 JSON 响应格式化为多行缩进文本，便于分页阅读
def _format_json_text(text: str) -> str:
    stripped = text.strip()
    if not stripped:
        return ""
    try:
        return json.dumps(json.loads(stripped), ensure_ascii=False, indent=2)
    except json.JSONDecodeError:
        return stripped


# 基于 http.client 直连钉住 IP 发送 JSON POST 请求（供 Tavily 搜索接口使用，支持即时协同取消）
def _default_http_post_json(
    url: str,
    payload: dict[str, object],
    headers: dict[str, str],
    timeout: float,
    *,
    resolve_dns: DnsResolver = socket.getaddrinfo,
    allow_fake_ip: bool = False,
    max_bytes: int = 2 * 1024 * 1024,
    abort_signal: AbortSignal | None = None,
) -> dict[str, object]:
    _raise_if_web_aborted(abort_signal)
    deadline = time.monotonic() + timeout
    clean_url, host, port, pinned_ip = resolve_and_validate_public_url(
        url, resolve_dns=resolve_dns, allow_fake_ip=allow_fake_ip
    )
    _raise_if_web_aborted(abort_signal)
    parts = urlsplit(clean_url)
    target_path = _encode_request_target(parts.path, parts.query)
    conn = _connect_pinned(
        parts.scheme.lower(),
        host,
        port,
        pinned_ip,
        max(0.001, deadline - time.monotonic()),
        abort_signal=abort_signal,
        abort_exc_factory=StreamAbortedError,
    )
    raw_sock = conn.sock
    unsub = (
        abort_signal.subscribe(lambda s=raw_sock, c=conn: _abort_http_connection(s, c))
        if abort_signal is not None
        else None
    )
    resp: http.client.HTTPResponse | None = None
    try:
        _raise_if_web_aborted(abort_signal)
        _refresh_socket_timeout(raw_sock, deadline, "搜索请求超过总时长限制。")
        conn.request(
            "POST",
            target_path,
            body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"User-Agent": DEFAULT_USER_AGENT, "Content-Type": "application/json", **headers},
        )
        _raise_if_web_aborted(abort_signal)
        _refresh_socket_timeout(raw_sock, deadline, "搜索请求超过总时长限制。")
        resp = conn.getresponse()
        _raise_if_web_aborted(abort_signal)
        if resp.status >= 400:
            raise HTTPError(clean_url, resp.status, resp.reason, resp.headers, None)
        raw_bytes = _read_body_with_deadline(
            resp,
            max_bytes,
            deadline,
            sock=conn.sock or raw_sock,
            abort_signal=abort_signal,
        )
    except StreamAbortedError:
        raise
    except Exception:
        if abort_signal is not None and abort_signal.aborted:
            raise StreamAbortedError(abort_signal.reason or "请求已取消") from None
        raise
    finally:
        if unsub is not None:
            unsub()
        if resp is not None:
            resp.close()
        conn.close()
    decoded = json.loads(raw_bytes[:max_bytes].decode("utf-8", errors="replace"))
    if not isinstance(decoded, dict):
        raise ValueError(f"远端接口返回非 JSON 对象：{type(decoded).__name__}")
    return decoded


# 抓取公开网页并提取标题与纯文本正文，返回结构化 ToolExecutionResult（取消、SSRF、HTTP 与类型错误标为 is_error）
def execute_fetch_webpage(
    url: str,
    policy: WebPolicy,
    *,
    resolve_dns: DnsResolver = socket.getaddrinfo,
    http_get: HttpGetFn | None = None,
    abort_signal: AbortSignal | None = None,
) -> ToolExecutionResult:
    if abort_signal is not None and abort_signal.aborted:
        return ToolExecutionResult(content="错误：网页抓取已取消。", is_error=True)
    if http_get is not None:
        try:
            safe_url = validate_public_url(url, resolve_dns=resolve_dns, allow_fake_ip=policy.allow_fake_ip)
        except ValueError as error:
            return ToolExecutionResult(content=f"错误：{error}", is_error=True)
        getter = http_get
    else:
        safe_url = (url or "").strip()
        getter = lambda u, h, t, m: _default_http_get(
            u,
            h,
            t,
            m,
            resolve_dns=resolve_dns,
            allow_fake_ip=policy.allow_fake_ip,
            abort_signal=abort_signal,
        )
    try:
        final_url, content_type, raw_bytes = getter(
            safe_url,
            {"Accept": "text/html,application/json,text/plain;q=0.9,*/*;q=0.1"},
            policy.timeout,
            policy.max_download_bytes,
        )
    except StreamAbortedError:
        return ToolExecutionResult(content="错误：网页抓取已取消。", is_error=True)
    except HTTPError as error:
        if abort_signal is not None and abort_signal.aborted:
            return ToolExecutionResult(content="错误：网页抓取已取消。", is_error=True)
        return ToolExecutionResult(
            content=f"错误：网页请求失败（HTTP {error.code} {error.reason}）。",
            is_error=True,
            details={"status": error.code, "url": safe_url},
        )
    except (URLError, http.client.HTTPException, TimeoutError, OSError, ValueError) as error:
        if abort_signal is not None and abort_signal.aborted:
            return ToolExecutionResult(content="错误：网页抓取已取消。", is_error=True)
        return ToolExecutionResult(content=f"错误：网页抓取失败（{error}）。", is_error=True)
    if abort_signal is not None and abort_signal.aborted:
        return ToolExecutionResult(content="错误：网页抓取已取消。", is_error=True)

    mime = content_type.split(";", 1)[0].strip().lower()
    if mime and not mime.startswith(ALLOWED_CONTENT_PREFIXES):
        return ToolExecutionResult(
            content=f"错误：不支持抓取该内容类型（{mime}），仅支持网页与纯文本/JSON。",
            is_error=True,
            details={"mime": mime, "url": final_url},
        )

    download_truncated = len(raw_bytes) > policy.max_download_bytes
    raw_bytes = raw_bytes[: policy.max_download_bytes]
    trunc_note = (
        f"注意：原始响应超过下载上限（{policy.max_download_bytes} 字节），已仅解析前部内容。\n"
        if download_truncated
        else ""
    )
    text = raw_bytes.decode(_extract_charset(content_type), errors="replace")
    if "html" in mime:
        title, body = extract_text_from_html(text)
        header = f"网页：{final_url}\n" + (f"标题：{title}\n" if title else "") + trunc_note + "\n"
        content = header + (body or "（页面未提取到可见正文）")
    elif "json" in mime:
        content = f"网页：{final_url}\n{trunc_note}\n{_format_json_text(text)}"
    else:
        content = f"网页：{final_url}\n{trunc_note}\n{text.strip()}"

    wrap_chars = min(DEFAULT_SOFT_WRAP_CHARS, max(32, policy.max_output_bytes // 6))
    formatted = truncate_or_offload(
        content, policy.max_output_bytes, tag="webpage", mode="head", offload_dir=policy.offload_dir, soft_wrap_chars=wrap_chars
    )
    return ToolExecutionResult(
        content=formatted,
        is_error=False,
        details={"url": final_url, "mime": mime},
    )


# 解包 DuckDuckGo 跳转链接中的真实目标 URL（提取 uddg 参数）
def _unwrap_ddg_url(raw_href: str) -> str:
    href = unescape(raw_href.strip())
    if href.startswith("//"):
        href = "https:" + href
    uddg = parse_qs(urlparse(href).query).get("uddg")
    return unquote(uddg[0]) if uddg and uddg[0] else href


# 解析 DuckDuckGo HTML 搜索页，提取真实链接、标题与摘要片段
def parse_duckduckgo_html(html: str, limit: int = 5) -> list[dict[str, str]]:
    anchors = re.findall(
        r'<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', html, flags=re.S | re.I
    ) or re.findall(
        r'<a[^>]*href="([^"]+)"[^>]*class="[^"]*result__a[^"]*"[^>]*>(.*?)</a>', html, flags=re.S | re.I
    )
    snippets = re.findall(r'class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</(?:a|div|span)>', html, flags=re.S | re.I)
    results: list[dict[str, str]] = []
    for idx, (href, raw_title) in enumerate(anchors[:limit]):
        title = " ".join(unescape(re.sub(r"<[^>]+>", "", raw_title)).split())
        url = _unwrap_ddg_url(href)
        snippet = " ".join(unescape(re.sub(r"<[^>]+>", "", snippets[idx] if idx < len(snippets) else "")).split())
        if title or url:
            results.append({"title": title, "url": url, "snippet": snippet})
    return results


# 解析 Bing 标准 RSS 2.0 搜索结果 XML，返回结构化列表
def parse_bing_rss(xml_text: str, limit: int = 5) -> list[dict[str, str]]:
    root = ET.fromstring(xml_text)
    results: list[dict[str, str]] = []
    for item in root.findall(".//item")[:limit]:
        title = unescape(" ".join((item.findtext("title") or "").split()))
        link = (item.findtext("link") or "").strip()
        snippet = unescape(" ".join((item.findtext("description") or "").split()))
        if title or link:
            results.append({"title": title, "url": link, "snippet": snippet})
    return results


# 将多后端统一结构化的搜索结果格式化为易读编号列表
def _format_search_results(query: str, provider: str, items: list[dict[str, str]], max_bytes: int) -> str:
    if not items:
        return f"未搜索到与「{query}」相关的结果（来源：{provider}）。"
    lines = [f"联网搜索结果（关键词：{query}，引擎：{provider}）："]
    for idx, item in enumerate(items, start=1):
        lines.append(f"{idx}. {item.get('title') or '（无标题）'}")
        if item.get("url"):
            lines.append(f"   链接：{item['url']}")
        if item.get("snippet"):
            lines.append(f"   摘要：{item['snippet']}")
    return truncate_utf8("\n".join(lines), max_bytes)


# 从 JSON 搜索结果字典列表提取统一结构化条目
def _extract_json_items(records: object, snippet_key: str, limit: int) -> list[dict[str, str]]:
    if not isinstance(records, list):
        return []
    return [
        {
            "title": str(r.get("title") or ""),
            "url": str(r.get("url") or ""),
            "snippet": " ".join(str(r.get(snippet_key) or "").split())[:260],
        }
        for r in records[:limit]
        if isinstance(r, dict)
    ]


# 执行联网搜索并返回结构化 ToolExecutionResult（取消、空关键词、HTTP 与网络解析异常标为 is_error）
def execute_web_search(
    query: str,
    policy: WebPolicy,
    *,
    http_get: HttpGetFn | None = None,
    http_post_json: HttpPostJsonFn | None = None,
    abort_signal: AbortSignal | None = None,
) -> ToolExecutionResult:
    if abort_signal is not None and abort_signal.aborted:
        return ToolExecutionResult(content="错误：联网搜索已取消。", is_error=True)
    clean_query = " ".join((query or "").split())
    if not clean_query:
        return ToolExecutionResult(content="错误：搜索关键词不能为空。", is_error=True)

    getter = http_get or (
        lambda u, h, t, m: _default_http_get(
            u, h, t, m, allow_fake_ip=policy.allow_fake_ip, abort_signal=abort_signal
        )
    )
    poster = http_post_json or (
        lambda u, p, h, t: _default_http_post_json(
            u,
            p,
            h,
            t,
            allow_fake_ip=policy.allow_fake_ip,
            max_bytes=policy.max_download_bytes,
            abort_signal=abort_signal,
        )
    )
    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
    brave_key = os.getenv("BRAVE_API_KEY", "").strip()

    try:
        if tavily_key:
            data = poster(
                "https://api.tavily.com/search",
                {"api_key": tavily_key, "query": clean_query, "max_results": policy.max_results},
                {},
                policy.timeout,
            )
            _raise_if_web_aborted(abort_signal)
            if not isinstance(data, dict):
                raise ValueError("Tavily 搜索响应格式异常（预期 JSON 对象）。")
            items = _extract_json_items(data.get("results"), "content", policy.max_results)
            return ToolExecutionResult(
                content=_format_search_results(clean_query, "tavily", items, policy.max_output_bytes),
                is_error=False,
                details={"provider": "tavily", "count": len(items)},
            )

        if brave_key:
            url = f"https://api.search.brave.com/res/v1/web/search?q={quote(clean_query)}&count={policy.max_results}"
            _, _, raw = getter(
                url, {"Accept": "application/json", "X-Subscription-Token": brave_key}, policy.timeout, policy.max_download_bytes
            )
            _raise_if_web_aborted(abort_signal)
            data = json.loads(raw.decode("utf-8", errors="replace"))
            if not isinstance(data, dict):
                raise ValueError("Brave 搜索响应格式异常（预期 JSON 对象）。")
            web_section = data.get("web")
            if web_section is not None and not isinstance(web_section, dict):
                raise ValueError("Brave 搜索响应 web 字段格式异常（预期 JSON 对象）。")
            results_node = web_section.get("results") if isinstance(web_section, dict) else None
            items = _extract_json_items(results_node, "description", policy.max_results)
            return ToolExecutionResult(
                content=_format_search_results(clean_query, "brave", items, policy.max_output_bytes),
                is_error=False,
                details={"provider": "brave", "count": len(items)},
            )

        try:
            ddg_url = f"https://html.duckduckgo.com/html/?q={quote(clean_query)}"
            _, _, ddg_raw = getter(ddg_url, {}, policy.timeout, policy.max_download_bytes)
            _raise_if_web_aborted(abort_signal)
            ddg_items = parse_duckduckgo_html(ddg_raw.decode("utf-8", errors="replace"), limit=policy.max_results)
            if ddg_items:
                return ToolExecutionResult(
                    content=_format_search_results(clean_query, "duckduckgo", ddg_items, policy.max_output_bytes),
                    is_error=False,
                    details={"provider": "duckduckgo", "count": len(ddg_items)},
                )
        except StreamAbortedError:
            raise
        except (HTTPError, URLError, http.client.HTTPException, TimeoutError, OSError, ValueError):
            _raise_if_web_aborted(abort_signal)

        _raise_if_web_aborted(abort_signal)
        rss_url = f"https://www.bing.com/search?format=rss&q={quote(clean_query)}"
        _, _, raw = getter(rss_url, {}, policy.timeout, policy.max_download_bytes)
        _raise_if_web_aborted(abort_signal)
        items = parse_bing_rss(raw.decode("utf-8", errors="replace"), limit=policy.max_results)
        return ToolExecutionResult(
            content=_format_search_results(clean_query, "bing_rss", items, policy.max_output_bytes),
            is_error=False,
            details={"provider": "bing_rss", "count": len(items)},
        )
    except StreamAbortedError:
        return ToolExecutionResult(content="错误：联网搜索已取消。", is_error=True)
    except HTTPError as error:
        if abort_signal is not None and abort_signal.aborted:
            return ToolExecutionResult(content="错误：联网搜索已取消。", is_error=True)
        return ToolExecutionResult(
            content=f"错误：联网搜索请求失败（HTTP {error.code} {error.reason}）。",
            is_error=True,
            details={"status": error.code},
        )
    except (URLError, http.client.HTTPException, TimeoutError, OSError, ET.ParseError, json.JSONDecodeError, ValueError) as error:
        if abort_signal is not None and abort_signal.aborted:
            return ToolExecutionResult(content="错误：联网搜索已取消。", is_error=True)
        return ToolExecutionResult(content=f"错误：联网搜索失败（{error}）。", is_error=True)


# 插件工具入口：联网搜索实时信息或最新资料，返回标题、链接与摘要
@tool(
    name="web_search",
    description="联网搜索实时信息、最新技术文档或公开网页，返回排名前几条的标题、链接与摘要。",
    parameters={"query": "搜索关键词，例如 'Python 3.14 新特性'"},
    label="联网搜索",
    risk="network",
    parallel=True,
)
def web_search(
    query: str,
    *,
    web_config: Mapping[str, object] | None = None,
    abort_signal: AbortSignal | None = None,
) -> ToolExecutionResult:
    return execute_web_search(query, WebPolicy.from_dict(web_config), abort_signal=abort_signal)


# 插件工具入口：抓取指定公开网页并提取标题与纯文本正文（超长自动落盘分页）
@tool(
    name="fetch_webpage",
    description=(
        "抓取指定公开 http/https 网页链接并提取标题与纯文本正文，适合阅读文章或核对 web_search 返回的页面细节；"
        "超长正文会自动保存至 data/workspace/tool_outputs/ 供 read_markdown 分页续读。"
    ),
    parameters={"url": "完整的公开 http/https 网址"},
    label="抓取网页",
    risk="network",
    parallel=True,
)
def fetch_webpage(
    url: str,
    *,
    offload_dir: Path | None = None,
    web_config: Mapping[str, object] | None = None,
    abort_signal: AbortSignal | None = None,
) -> ToolExecutionResult:
    return execute_fetch_webpage(
        url,
        WebPolicy.from_dict(web_config, offload_dir=offload_dir),
        abort_signal=abort_signal,
    )
