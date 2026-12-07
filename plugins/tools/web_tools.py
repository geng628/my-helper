"""联网搜索与网页正文提取插件（纯异步 httpx + DNS Pinning）：防 SSRF 直连抓网页与多后端联网搜索。"""
from __future__ import annotations

import codecs
import inspect
import json
import os
import re
import xml.etree.ElementTree as ET
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse

import httpx

from personal_assistant.agent.tools import ToolExecutionResult, tool
from personal_assistant.shared.net_http import (
    AsyncSafeHttpClient,
    DEFAULT_USER_AGENT,
    FlexibleDnsResolver,
    SafeHttpResponse,
    SafeHttpStatusError,
    async_resolve_and_validate_public_url,
    async_validate_public_url,
    resolve_and_validate_public_url,
    validate_public_url,
)
from personal_assistant.shared.output_truncation import DEFAULT_SOFT_WRAP_CHARS, truncate_or_offload, truncate_utf8

SKIP_HTML_TAGS = frozenset({"script", "style", "noscript", "svg", "iframe", "nav", "footer", "header"})
BLOCK_HTML_TAGS = frozenset(
    {"p", "div", "section", "article", "main", "h1", "h2", "h3", "h4", "h5", "h6", "li", "tr", "br", "pre", "blockquote"}
)
ALLOWED_CONTENT_PREFIXES = ("text/", "application/json", "application/xml", "application/xhtml+xml")

HttpGetResult = SafeHttpResponse | tuple[str, str, bytes]
HttpGetFn = Callable[[str, dict[str, str], float, int], HttpGetResult | Awaitable[HttpGetResult]]
HttpPostJsonFn = Callable[
    [str, dict[str, object], dict[str, str], float],
    dict[str, object] | Awaitable[dict[str, object]],
]

__all__ = [
    "ALLOWED_CONTENT_PREFIXES",
    "HttpGetFn",
    "HttpGetResult",
    "HttpPostJsonFn",
    "WebPolicy",
    "async_resolve_and_validate_public_url",
    "async_validate_public_url",
    "execute_fetch_webpage",
    "execute_web_search",
    "extract_text_from_html",
    "fetch_webpage",
    "parse_bing_rss",
    "parse_duckduckgo_html",
    "resolve_and_validate_public_url",
    "validate_public_url",
    "web_search",
]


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
        del attrs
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


# 尝试将压缩 JSON 响应格式化为多行缩进文本，便于分页阅读
def _format_json_text(text: str) -> str:
    stripped = text.strip()
    if not stripped:
        return ""
    try:
        return json.dumps(json.loads(stripped), ensure_ascii=False, indent=2)
    except json.JSONDecodeError:
        return stripped


# 统一通过注入回调、外部 AsyncSafeHttpClient 或临时防 SSRF 客户端执行异步 GET，返回 (url, content_type, body, truncated)
async def _perform_http_get(
    url: str,
    headers: dict[str, str],
    timeout: float,
    max_bytes: int,
    *,
    policy: WebPolicy,
    resolve_dns: FlexibleDnsResolver | None = None,
    http_client: AsyncSafeHttpClient | None = None,
    http_get: HttpGetFn | None = None,
) -> tuple[str, str, bytes, bool]:
    if http_get is not None:
        raw_res = http_get(url, headers, timeout, max_bytes)
        result = await raw_res if inspect.isawaitable(raw_res) else raw_res
        if isinstance(result, SafeHttpResponse):
            return result.url, result.content_type, result.body, result.truncated
        final_url, content_type, raw_bytes = result
        return final_url, content_type, raw_bytes, len(raw_bytes) > max_bytes

    if http_client is not None:
        resp = await http_client.get(
            url,
            headers=headers,
            timeout=timeout,
            max_bytes=max_bytes,
            strict_max_bytes=False,
        )
        return resp.url, resp.content_type, resp.body, resp.truncated

    async with AsyncSafeHttpClient(
        user_agent=DEFAULT_USER_AGENT,
        allow_fake_ip=policy.allow_fake_ip,
        resolve_dns=resolve_dns,
    ) as client:
        resp = await client.get(
            url,
            headers=headers,
            timeout=timeout,
            max_bytes=max_bytes,
            strict_max_bytes=False,
        )
        return resp.url, resp.content_type, resp.body, resp.truncated


# 统一通过注入回调、外部 AsyncSafeHttpClient 或临时防 SSRF 客户端执行异步 JSON POST
async def _perform_http_post_json(
    url: str,
    payload: dict[str, object],
    headers: dict[str, str],
    timeout: float,
    *,
    policy: WebPolicy,
    resolve_dns: FlexibleDnsResolver | None = None,
    http_client: AsyncSafeHttpClient | None = None,
    http_post_json: HttpPostJsonFn | None = None,
) -> object:
    if http_post_json is not None:
        raw_res = http_post_json(url, payload, headers, timeout)
        return await raw_res if inspect.isawaitable(raw_res) else raw_res

    if http_client is not None:
        return await http_client.post_json(
            url,
            payload,
            headers=headers,
            timeout=timeout,
            max_bytes=policy.max_download_bytes,
        )

    async with AsyncSafeHttpClient(
        user_agent=DEFAULT_USER_AGENT,
        allow_fake_ip=policy.allow_fake_ip,
        resolve_dns=resolve_dns,
    ) as client:
        return await client.post_json(
            url,
            payload,
            headers=headers,
            timeout=timeout,
            max_bytes=policy.max_download_bytes,
        )


# 异步抓取公开网页并提取标题与纯文本正文（SSRF/HTTP/内容类型错误返回 is_error=True，绝不吞掉 CancelledError）
async def execute_fetch_webpage(
    url: str,
    policy: WebPolicy,
    *,
    resolve_dns: FlexibleDnsResolver | None = None,
    http_client: AsyncSafeHttpClient | None = None,
    http_get: HttpGetFn | None = None,
) -> ToolExecutionResult:
    if http_get is not None:
        try:
            safe_url = await async_validate_public_url(
                url,
                resolve_dns=resolve_dns,
                allow_fake_ip=policy.allow_fake_ip,
            )
        except ValueError as error:
            return ToolExecutionResult(content=f"错误：{error}", is_error=True)
    else:
        safe_url = (url or "").strip()

    try:
        final_url, content_type, raw_bytes, resp_truncated = await _perform_http_get(
            safe_url,
            {"Accept": "text/html,application/json,text/plain;q=0.9,*/*;q=0.1"},
            policy.timeout,
            policy.max_download_bytes,
            policy=policy,
            resolve_dns=resolve_dns,
            http_client=http_client,
            http_get=http_get,
        )
    except SafeHttpStatusError as error:
        reason_suffix = f" {error.reason}" if error.reason else ""
        return ToolExecutionResult(
            content=f"错误：网页请求失败（HTTP {error.status_code}{reason_suffix}）。",
            is_error=True,
            details={"status": error.status_code, "url": error.url or safe_url},
        )
    except (httpx.HTTPError, TimeoutError, OSError, ValueError) as error:
        return ToolExecutionResult(content=f"错误：网页抓取失败（{error}）。", is_error=True)

    mime = content_type.split(";", 1)[0].strip().lower()
    if mime and not mime.startswith(ALLOWED_CONTENT_PREFIXES):
        return ToolExecutionResult(
            content=f"错误：不支持抓取该内容类型（{mime}），仅支持网页与纯文本/JSON。",
            is_error=True,
            details={"mime": mime, "url": final_url},
        )

    download_truncated = resp_truncated or len(raw_bytes) > policy.max_download_bytes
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
        content,
        policy.max_output_bytes,
        tag="webpage",
        mode="head",
        offload_dir=policy.offload_dir,
        soft_wrap_chars=wrap_chars,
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


# 异步执行多后端联网搜索（保留 Tavily/Brave 非字典 JSON 防护，绝不吞掉 CancelledError 防取消后误回退 Bing）
async def execute_web_search(
    query: str,
    policy: WebPolicy,
    *,
    resolve_dns: FlexibleDnsResolver | None = None,
    http_client: AsyncSafeHttpClient | None = None,
    http_get: HttpGetFn | None = None,
    http_post_json: HttpPostJsonFn | None = None,
) -> ToolExecutionResult:
    clean_query = " ".join((query or "").split())
    if not clean_query:
        return ToolExecutionResult(content="错误：搜索关键词不能为空。", is_error=True)

    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
    brave_key = os.getenv("BRAVE_API_KEY", "").strip()

    try:
        if tavily_key:
            data = await _perform_http_post_json(
                "https://api.tavily.com/search",
                {"api_key": tavily_key, "query": clean_query, "max_results": policy.max_results},
                {},
                policy.timeout,
                policy=policy,
                resolve_dns=resolve_dns,
                http_client=http_client,
                http_post_json=http_post_json,
            )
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
            _, _, raw, _ = await _perform_http_get(
                url,
                {"Accept": "application/json", "X-Subscription-Token": brave_key},
                policy.timeout,
                policy.max_download_bytes,
                policy=policy,
                resolve_dns=resolve_dns,
                http_client=http_client,
                http_get=http_get,
            )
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

        # DuckDuckGo -> Bing RSS 降级：只捕获常规网络/协议 Exception，asyncio.CancelledError 作为 BaseException 原样穿透绝不回退 Bing
        try:
            ddg_url = f"https://html.duckduckgo.com/html/?q={quote(clean_query)}"
            _, _, ddg_raw, _ = await _perform_http_get(
                ddg_url,
                {},
                policy.timeout,
                policy.max_download_bytes,
                policy=policy,
                resolve_dns=resolve_dns,
                http_client=http_client,
                http_get=http_get,
            )
            ddg_items = parse_duckduckgo_html(ddg_raw.decode("utf-8", errors="replace"), limit=policy.max_results)
            if ddg_items:
                return ToolExecutionResult(
                    content=_format_search_results(clean_query, "duckduckgo", ddg_items, policy.max_output_bytes),
                    is_error=False,
                    details={"provider": "duckduckgo", "count": len(ddg_items)},
                )
        except (SafeHttpStatusError, httpx.HTTPError, TimeoutError, OSError, ValueError):
            pass

        rss_url = f"https://www.bing.com/search?format=rss&q={quote(clean_query)}"
        _, _, raw, _ = await _perform_http_get(
            rss_url,
            {},
            policy.timeout,
            policy.max_download_bytes,
            policy=policy,
            resolve_dns=resolve_dns,
            http_client=http_client,
            http_get=http_get,
        )
        items = parse_bing_rss(raw.decode("utf-8", errors="replace"), limit=policy.max_results)
        return ToolExecutionResult(
            content=_format_search_results(clean_query, "bing_rss", items, policy.max_output_bytes),
            is_error=False,
            details={"provider": "bing_rss", "count": len(items)},
        )
    except SafeHttpStatusError as error:
        reason_suffix = f" {error.reason}" if error.reason else ""
        return ToolExecutionResult(
            content=f"错误：联网搜索请求失败（HTTP {error.status_code}{reason_suffix}）。",
            is_error=True,
            details={"status": error.status_code},
        )
    except (httpx.HTTPError, TimeoutError, OSError, ET.ParseError, json.JSONDecodeError, ValueError) as error:
        return ToolExecutionResult(content=f"错误：联网搜索失败（{error}）。", is_error=True)


# 插件异步工具入口：联网搜索实时信息或最新资料，返回标题、链接与摘要
@tool(
    name="web_search",
    description="联网搜索实时信息、最新技术文档或公开网页，返回排名前几条的标题、链接与摘要。",
    parameters={"query": "搜索关键词，例如 'Python 3.14 新特性'"},
    label="联网搜索",
    risk="network",
    parallel=True,
)
async def web_search(
    query: str,
    *,
    web_config: Mapping[str, object] | None = None,
) -> ToolExecutionResult:
    return await execute_web_search(query, WebPolicy.from_dict(web_config))


# 插件异步工具入口：抓取指定公开网页并提取标题与纯文本正文（超长自动落盘分页）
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
async def fetch_webpage(
    url: str,
    *,
    offload_dir: Path | None = None,
    web_config: Mapping[str, object] | None = None,
) -> ToolExecutionResult:
    return await execute_fetch_webpage(
        url,
        WebPolicy.from_dict(web_config, offload_dir=offload_dir),
    )
