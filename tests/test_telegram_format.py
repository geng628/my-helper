"""Telegram 富文本排版渲染、安全分块与单轮 Token/缓存脚注的全面单测与确定性模糊测试。"""
from __future__ import annotations

import random
import re
from html.parser import HTMLParser
from typing import Any

import pytest

from personal_assistant.assistant.channels.telegram_format import (
    TELEGRAM_ALLOWED_TAGS,
    TELEGRAM_MAX_MESSAGE_LEN,
    format_turn_usage_footer,
    markdown_to_telegram_html,
    render_telegram_html_chunks,
    strip_telegram_html_to_plain,
    utf16_len,
)

_LANG_CLASS_RE = re.compile(r"^language-[A-Za-z0-9_+#.-]+$", re.ASCII)
_SAFE_HREF_PREFIXES: tuple[str, ...] = ("http://", "https://", "tg://", "mailto:")


# 严格校验 Telegram HTML 子集、标签 LIFO 闭合、属性白名单、禁空标签与禁 <pre>/<code> 内嵌格式标签的测试解析器
class _StrictTelegramHTMLValidator(HTMLParser):
    # 初始化标签栈、内容计数栈、已出现标签集合与解析错误列表
    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.stack: list[str] = []
        self._has_content: list[bool] = []
        self.errors: list[str] = []
        self.seen_tags: set[str] = set()
        self.hrefs: list[str] = []

    # 标记当前最内层标签已收到可见文本或合法子标签
    def _mark_non_empty(self) -> None:
        if self._has_content:
            self._has_content[-1] = True

    # 校验每个开始标签必须在白名单内、无非法嵌套且属性严格合法
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag not in TELEGRAM_ALLOWED_TAGS:
            self.errors.append(f"出现不支持标签: <{tag}>")
        self.seen_tags.add(tag)
        if "code" in self.stack:
            self.errors.append(f"禁止在 <code> 内嵌套标签: <{tag}>")
        if "pre" in self.stack and tag != "code":
            self.errors.append(f"禁止在 <pre> 内嵌套非 <code> 标签: <{tag}>")
        if tag == "a" and "a" in self.stack:
            self.errors.append("发现非法嵌套 <a>")
        if tag == "blockquote" and "blockquote" in self.stack:
            self.errors.append("发现非法嵌套 <blockquote>")
        if tag == "b" and "b" in self.stack:
            self.errors.append("发现冗余嵌套 <b><b>")

        attr_map = dict(attrs)
        if tag == "a":
            if set(attr_map.keys()) != {"href"}:
                self.errors.append(f"<a> 属性集合非法: {attr_map!r}")
            href = attr_map.get("href") or ""
            if not href.lower().startswith(_SAFE_HREF_PREFIXES):
                self.errors.append(f"<a> href 协议越权: {href!r}")
            self.hrefs.append(href)
        elif tag == "code":
            if attr_map:
                if set(attr_map.keys()) != {"class"}:
                    self.errors.append(f"<code> 属性集合非法: {attr_map!r}")
                cls_val = attr_map.get("class") or ""
                if not _LANG_CLASS_RE.fullmatch(cls_val):
                    self.errors.append(f"<code> class 非法: {cls_val!r}")
                if not self.stack or self.stack[-1] != "pre":
                    self.errors.append("带 language class 的 <code> 必须位于 <pre> 内")
        elif attr_map:
            self.errors.append(f"<{tag}> 不允许携带属性: {attr_map!r}")

        self._mark_non_empty()
        self.stack.append(tag)
        self._has_content.append(False)

    # 记录非空文本节点以识别空标签对
    def handle_data(self, data: str) -> None:
        if data:
            self._mark_non_empty()

    # 记录字符实体引用以识别实体内容
    def handle_entityref(self, name: str) -> None:
        if name:
            self._mark_non_empty()

    # 记录数值实体引用以识别实体内容
    def handle_charref(self, name: str) -> None:
        if name:
            self._mark_non_empty()

    # 校验每个结束标签必须与栈顶严格匹配且不得为空标签对
    def handle_endtag(self, tag: str) -> None:
        if not self.stack or self.stack[-1] != tag:
            self.errors.append(f"闭合标签失配: </{tag}>，当前栈={self.stack!r}")
            return
        self.stack.pop()
        if not self._has_content.pop():
            self.errors.append(f"发现空标签对: <{tag}></{tag}>")

    # 结束解析并断言标签栈清空且零错误
    def assert_valid(self) -> None:
        self.close()
        if self.stack:
            self.errors.append(f"存在未闭合标签: {self.stack!r}")
        assert not self.errors, f"Telegram HTML 校验失败: {self.errors}"


# 使用严格 HTMLParser 校验整段输出合法并返回校验器实例
def _assert_valid_telegram_html(html_text: str) -> _StrictTelegramHTMLValidator:
    validator = _StrictTelegramHTMLValidator()
    validator.feed(html_text)
    validator.assert_valid()
    return validator


# 校验单个分块满足 HTML 规范、零空可见文本、plain 非空且双形态与解析后纯文本 UTF-16 均 <= max_len
def _assert_valid_chunk(html_c: str, plain_c: str, max_len: int) -> None:
    _assert_valid_telegram_html(html_c)
    visible = strip_telegram_html_to_plain(html_c)
    assert visible.strip(), f"分块可见文本为空: html={html_c!r}"
    assert plain_c.strip(), f"分块纯文本兜底为空: plain={plain_c!r}"
    assert utf16_len(html_c) <= max_len, f"HTML UTF-16 超限: {utf16_len(html_c)} > {max_len}"
    assert utf16_len(visible) <= max_len, f"可见文本 UTF-16 超限: {utf16_len(visible)} > {max_len}"
    assert utf16_len(plain_c) <= max_len, f"plain UTF-16 超限: {utf16_len(plain_c)} > {max_len}"


# 验证围栏代码块（``` 与 ~~~、合法/非法语言名、未闭合 EOF 与内部原文零解析）
def test_markdown_fenced_code_blocks() -> None:
    md = (
        "```python\n"
        "def greet(x):\n"
        '    return "<b>" + **not_bold** + " & " + x\n'
        "```\n\n"
        "~~~c++\n"
        "std::vector<int> v;\n"
        "~~~\n\n"
        '```python"><script>alert(1)</script>\n'
        "x = 1 < 2\n"
        "```\n\n"
        "````markdown\n"
        "```js\n"
        "console.log(1)\n"
        "```\n"
        "````\n\n"
        "```c#\n"
        "var a = b & c;"
    )
    out = markdown_to_telegram_html(md)
    _assert_valid_telegram_html(out)
    assert '<pre><code class="language-python">def greet(x):\n    return "&lt;b&gt;" + **not_bold** + " &amp; " + x</code></pre>' in out
    assert '<pre><code class="language-c++">std::vector&lt;int&gt; v;</code></pre>' in out
    assert "<pre><code>x = 1 &lt; 2</code></pre>" in out
    assert "<script>" not in out
    assert '<pre><code class="language-markdown">```js\nconsole.log(1)\n```</code></pre>' in out
    assert '<pre><code class="language-c#">var a = b &amp; c;</code></pre>' in out


# 验证 2 列表、3+ 排名表、非排名多列表、转义竖线、行内代码竖线与仅表头降级
def test_markdown_tables_rendering_and_edge_cases() -> None:
    # 1) 2 列表：防 <b><b>、空 col1 省略冒号、支持 \| 与 `a|b` 不误拆列
    md_2col = (
        "| 项目 | 说明 |\n"
        "| --- | :---: |\n"
        "| **CPU** | `i7_13650HX` |\n"
        "| 表达式 | `a|b` 与普通 a\\|b |\n"
        "| 空值项 | |\n"
    )
    out_2col = markdown_to_telegram_html(md_2col)
    _assert_valid_telegram_html(out_2col)
    assert out_2col == (
        "• <b>CPU</b>：<code>i7_13650HX</code>\n"
        "• <b>表达式</b>：<code>a|b</code> 与普通 a|b\n"
        "• <b>空值项</b>"
    )

    # 2) 3+ 列排名表（排名列含 1. / 2) 防双点，保留链接，忽略空列，空表头省略冒号，卡片间空一行）
    md_rank = (
        "| 排名 | 项目 | Stars | |\n"
        "| :---: | --- | ---: | --- |\n"
        "| 1. | [**openclaw/openclaw**](https://github.com/openclaw/openclaw) | 12.3k | 热门 |\n"
        "| 2) | [anthropics/claude-code](https://github.com/anthropics/claude-code) | | CLI 助手 |\n"
    )
    out_rank = markdown_to_telegram_html(md_rank)
    v_rank = _assert_valid_telegram_html(out_rank)
    assert "<b>1. <a href=\"https://github.com/openclaw/openclaw\">openclaw/openclaw</a></b>" in out_rank
    assert "1.." not in out_rank
    assert "2)." not in out_rank
    assert "• Stars：12.3k" in out_rank
    assert "• 热门" in out_rank
    assert "\n\n<b>2. <a href=\"https://github.com/anthropics/claude-code\">anthropics/claude-code</a></b>" in out_rank
    assert "• CLI 助手" in out_rank
    assert "Stars：" not in out_rank.split("\n\n")[1]
    assert len(v_rank.hrefs) == 2

    # 3) 3+ 列纯数字第 0 列（即使表头不是排名关键词也自动识别为序号列）
    md_num_rank = (
        "| 列 | 名称 | 备注 |\n"
        "| --- | --- | --- |\n"
        "| 1 | Alpha | 首项 |\n"
        "| 2 | Beta | 次项 |\n"
    )
    out_num = markdown_to_telegram_html(md_num_rank)
    _assert_valid_telegram_html(out_num)
    assert "<b>1. Alpha</b>\n• 备注：首项\n\n<b>2. Beta</b>\n• 备注：次项" == out_num

    # 4) 3+ 列非序号表（首行 <b>{col0}</b>，其余非空列逐行）
    md_plain3 = (
        "| 模型 | 上下文 | 价格 |\n"
        "| --- | --- | --- |\n"
        "| **DeepSeek-V3** | 128K | 低 |\n"
        "| Claude | 200K | |\n"
    )
    out_plain3 = markdown_to_telegram_html(md_plain3)
    _assert_valid_telegram_html(out_plain3)
    assert out_plain3 == (
        "<b>DeepSeek-V3</b>\n• 上下文：128K\n• 价格：低\n\n"
        "<b>Claude</b>\n• 上下文：200K"
    )

    # 5) 仅表头无数据行平滑降级不崩溃
    md_header_only = "| 名称 | 状态 |\n| --- | --- |"
    out_header_only = markdown_to_telegram_html(md_header_only)
    _assert_valid_telegram_html(out_header_only)
    assert out_header_only == "<b>名称</b> | <b>状态</b>"


# 验证标题、引用块、分割线、嵌套无序/复选框/有序列表等块级语法
def test_markdown_headings_quotes_hr_and_lists() -> None:
    md = (
        "# 一级标题 ###\n"
        "## **加粗标题**\n"
        "### **左** 与 **右** C#\n\n"
        "> 第一行 **强调**\n"
        "> > 嵌套引用不产双层标签\n"
        "> - 引用内列表\n\n"
        "---\n\n"
        "- 顶层项\n"
        "  - 嵌套项\n"
        "* [x] 已完成任务\n"
        "+ [ ] 待办任务\n"
        "  - [X] 嵌套已完成\n"
        "1. 第一步\n"
        "2. 第二步\n"
    )
    out = markdown_to_telegram_html(md)
    v = _assert_valid_telegram_html(out)
    assert "<b>一级标题</b>" in out
    assert "<b>加粗标题</b>" in out
    assert "<b>左 与 右 C#</b>" in out
    assert "<blockquote>第一行 <b>强调</b>\n嵌套引用不产双层标签\n• 引用内列表</blockquote>" in out
    assert "────────" in out
    assert "• 顶层项\n  ◦ 嵌套项\n☑ 已完成任务\n☐ 待办任务\n  ☑ 嵌套已完成\n1. 第一步\n2. 第二步" in out
    assert v.seen_tags <= TELEGRAM_ALLOWED_TAGS


# 验证真实复现样本：电脑配置汇总 + GitHub Top 5 含链接表格
def test_markdown_real_world_samples() -> None:
    pc_sample = (
        "## 本机硬件配置\n\n"
        "| 组件 | 详情 |\n"
        "| --- | --- |\n"
        "| **CPU** | Intel Core `i7_13650HX` (20 线程) |\n"
        "| **内存限制** | cgroup `memory.max` = 32GiB |\n"
        "| **系统盘** | `/dev/nvme1n1p2` NVMe 1TB |\n\n"
        "检查命令：\n"
        "```bash\n"
        "df -h /dev/nvme1n1p2 && cat /sys/fs/cgroup/memory.max\n"
        "```\n"
        "> 提示：不要修改 `chat_id` 与 `__init__` 字段。\n"
    )
    out_pc = markdown_to_telegram_html(pc_sample)
    _assert_valid_telegram_html(out_pc)
    assert "<b>本机硬件配置</b>" in out_pc
    assert "• <b>CPU</b>：Intel Core <code>i7_13650HX</code> (20 线程)" in out_pc
    assert "• <b>内存限制</b>：cgroup <code>memory.max</code> = 32GiB" in out_pc
    assert "• <b>系统盘</b>：<code>/dev/nvme1n1p2</code> NVMe 1TB" in out_pc
    assert '<pre><code class="language-bash">df -h /dev/nvme1n1p2 &amp;&amp; cat /sys/fs/cgroup/memory.max</code></pre>' in out_pc
    assert "<blockquote>提示：不要修改 <code>chat_id</code> 与 <code>__init__</code> 字段。</blockquote>" in out_pc

    gh_sample = (
        "### GitHub Top 5\n\n"
        "| # | 仓库 | Stars | 语言 | 简介 |\n"
        "| --- | --- | --- | --- | --- |\n"
        "| 1 | [torvalds/linux](https://github.com/torvalds/linux) | 190k | C | Linux 内核 |\n"
        "| 2 | [python/cpython](https://github.com/python/cpython) | 66k | Python | Python 解释器 |\n"
        "| 3 | [rust-lang/rust](https://github.com/rust-lang/rust) | 102k | Rust | 系统编程语言 |\n"
        "| 4 | [astral-sh/uv](https://github.com/astral-sh/uv) | 50k | Rust | 极速包管理器 |\n"
        "| 5 | [encode/httpx](https://github.com/encode/httpx) | 14k | Python | 异步 HTTP 客户端 |\n"
    )
    out_gh = markdown_to_telegram_html(gh_sample)
    v_gh = _assert_valid_telegram_html(out_gh)
    assert len(v_gh.hrefs) == 5
    assert '<b>1. <a href="https://github.com/torvalds/linux">torvalds/linux</a></b>' in out_gh
    assert '<b>5. <a href="https://github.com/encode/httpx">encode/httpx</a></b>' in out_gh
    assert "• 简介：异步 HTTP 客户端" in out_gh


# 验证行内对抗输入：XSS 协议拦截、平衡括号 URL、原始 HTML 转义、\ue000 哨兵撞车、交叉样式与标识符保护
def test_markdown_inline_adversarial_and_identifier_protection() -> None:
    # 1) 协议白名单与 XSS 拒绝
    xss = (
        "[safe1](https://en.wikipedia.org/wiki/Python_(programming_language)) "
        "[safe2](tg://user?id=123) "
        "[safe3](mailto:dev@example.com) "
        "[safe4](http://example.com/a?x=1&y=2) "
        "![图](https://example.com/pic.png) "
        "[bad1](javascript:alert(1)) "
        "[bad2](JaVaScRiPt:alert(1)) "
        "[bad3](data:text/html,<script>alert(1)</script>) "
        "[bad4](file:///etc/passwd) "
        "![bad5](javascript:evil())"
    )
    out_xss = markdown_to_telegram_html(xss)
    v_xss = _assert_valid_telegram_html(out_xss)
    assert "https://en.wikipedia.org/wiki/Python_(programming_language)" in v_xss.hrefs
    assert "tg://user?id=123" in v_xss.hrefs
    assert "mailto:dev@example.com" in v_xss.hrefs
    assert "http://example.com/a?x=1&y=2" in v_xss.hrefs
    assert "https://example.com/pic.png" in v_xss.hrefs
    assert len(v_xss.hrefs) == 5
    assert "<script>" not in out_xss
    assert "[bad1](javascript:alert(1))" in out_xss
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in out_xss
    assert "[bad4](file:///etc/passwd)" in out_xss
    assert "![bad5](javascript:evil())" in out_xss

    # 2) 链接 label 内含粗体/斜体/删除线/行内代码但绝不嵌套 <a>
    rich_link = "[**加粗** *斜体* ~~删除~~ `code`](https://example.com/q?a=1&b=2) 和 [外层 [内链](https://ok.example.com)](javascript:x)"
    out_rl = markdown_to_telegram_html(rich_link)
    v_rl = _assert_valid_telegram_html(out_rl)
    assert (
        '<a href="https://example.com/q?a=1&amp;b=2"><b>加粗</b> <i>斜体</i> <s>删除</s> <code>code</code></a>'
        in out_rl
    )
    assert '<a href="https://ok.example.com">内链</a>' in out_rl
    assert len(v_rl.hrefs) == 2

    # 3) 原始 HTML 标签与双反引号行内代码
    raw_html = "直接 <script>x</script> 与 <b>raw</b> 以及 ``a `b` c`` 和 `` `quoted` ``"
    out_raw = markdown_to_telegram_html(raw_html)
    _assert_valid_telegram_html(out_raw)
    assert "&lt;script&gt;x&lt;/script&gt;" in out_raw
    assert "&lt;b&gt;raw&lt;/b&gt;" in out_raw
    assert "<code>a `b` c</code>" in out_raw
    assert "<code>`quoted`</code>" in out_raw

    # 4) 哨兵撞车攻击：用户输入自带 \ue000 / \ue001 / 伪造占位符串绝不能伪造或吞掉真实占位符
    sentinel_attack = "\ue0000\ue001 \ue000TGPH0A0\ue001TGPH0Z `real_code` **bold** [link](https://example.com)"
    out_sen = markdown_to_telegram_html(sentinel_attack)
    _assert_valid_telegram_html(out_sen)
    assert "\ue0000\ue001" in out_sen
    assert "\ue000TGPH0A0\ue001TGPH0Z" in out_sen
    assert "<code>real_code</code>" in out_sen
    assert "<b>bold</b>" in out_sen
    assert '<a href="https://example.com">link</a>' in out_sen

    # 5) 标识符、表达式与交叉样式保护
    ident_text = (
        "保留 chat_id、snake_case、__init__、def __init__(self):、memory.max、"
        "/dev/nvme1n1p2、i7_13650HX、foo__bar__baz、2 * 3 * 4；"
        "渲染 **粗体**、__双下粗体__、~~删除线~~、*斜体*、_下划斜体_、***粗斜***；"
        "交叉 **foo *bar** baz* 与 _foo **bar_ baz** 与 ~~a **b~~ c**"
    )
    out_id = markdown_to_telegram_html(ident_text)
    _assert_valid_telegram_html(out_id)
    for literal in (
        "chat_id",
        "snake_case",
        "__init__",
        "def __init__(self):",
        "memory.max",
        "/dev/nvme1n1p2",
        "i7_13650HX",
        "foo__bar__baz",
        "2 * 3 * 4",
    ):
        assert literal in out_id
    assert "<b>粗体</b>" in out_id
    assert "<b>双下粗体</b>" in out_id
    assert "<s>删除线</s>" in out_id
    assert "<i>斜体</i>" in out_id
    assert "<i>下划斜体</i>" in out_id
    assert "<b><i>粗斜</i></b>" in out_id


# 验证块级安全分块：5000 字符代码块、单行超长代码、海量 <>& 长正文、超长表格/引用与脚注智能拼接/独立发送
def test_render_telegram_html_chunks_splitting_and_footer() -> None:
    assert render_telegram_html_chunks("") == []
    assert render_telegram_html_chunks("   \n\t ") == []
    with pytest.raises(ValueError, match="max_len"):
        render_telegram_html_chunks("abc", max_len=0)

    # 1) 退化输入（如孤立 ">"）绝不静默丢弃
    deg = render_telegram_html_chunks(">")
    assert len(deg) == 1
    assert deg[0][0] == "&gt;" and deg[0][1] == ">"

    # 2) 超长 5000 字符多行 Python 代码块：每块均为闭合 <pre><code class="language-python">...</code></pre> 且 <= 4096
    code_lines = [f"line_{i:03d} = '{'x' * 35}'  # <tag & val>" for i in range(120)]
    big_code_md = "```python\n" + "\n".join(code_lines) + "\n```"
    code_chunks = render_telegram_html_chunks(big_code_md, max_len=TELEGRAM_MAX_MESSAGE_LEN)
    assert len(code_chunks) >= 2
    for html_c, plain_c in code_chunks:
        assert 1 <= len(html_c) <= TELEGRAM_MAX_MESSAGE_LEN
        assert 1 <= len(plain_c) <= TELEGRAM_MAX_MESSAGE_LEN
        assert html_c.startswith('<pre><code class="language-python">')
        assert html_c.endswith("</code></pre>")
        _assert_valid_telegram_html(html_c)
    assert "\n".join(plain_c for _, plain_c in code_chunks) == "\n".join(code_lines)

    # 3) 超长单行代码（无换行且含 <>&）：硬切绝不劈断实体
    one_line_code = "```\n" + ("a<b&c>" * 900) + "\n```"
    one_chunks = render_telegram_html_chunks(one_line_code, max_len=1024)
    assert len(one_chunks) >= 6
    for html_c, plain_c in one_chunks:
        assert len(html_c) <= 1024 and len(plain_c) <= 1024
        _assert_valid_telegram_html(html_c)
    assert "".join(plain_c for _, plain_c in one_chunks) == ("a<b&c>" * 900)

    # 4) 海量 <>& 长正文（原始 3000 字符转义后超 12000 字符）+ 超长粗体与超长引用块
    heavy_body = "<>&" * 1200
    heavy_chunks = render_telegram_html_chunks(heavy_body, max_len=TELEGRAM_MAX_MESSAGE_LEN)
    assert len(heavy_chunks) >= 4
    for html_c, plain_c in heavy_chunks:
        assert len(html_c) <= TELEGRAM_MAX_MESSAGE_LEN
        assert len(plain_c) <= TELEGRAM_MAX_MESSAGE_LEN
        _assert_valid_telegram_html(html_c)
    assert "".join(plain_c for _, plain_c in heavy_chunks) == heavy_body

    long_bold_and_quote = (
        "**" + ("加粗长句" * 400) + "**\n\n"
        + "\n".join(f"> 引用行 {i} 含 `code_{i}` 与 **强调**" for i in range(80))
    )
    bq_chunks = render_telegram_html_chunks(long_bold_and_quote, max_len=512)
    assert len(bq_chunks) >= 6
    for html_c, plain_c in bq_chunks:
        assert 1 <= len(html_c) <= 512 and 1 <= len(plain_c) <= 512
        _assert_valid_telegram_html(html_c)

    # 5) 脚注拼接：装得下时 \n\n 拼最后一块，双形态任一超限时单独发最后一条轻量消息
    footer_html, footer_plain = format_turn_usage_footer(
        {
            "prompt_tokens": 2480,
            "completion_tokens": 146,
            "server_cache_hit_rate": 0.852,
            "llm_calls": 1,
        }
    )
    fit_chunks = render_telegram_html_chunks(
        "简短回复 **ok**",
        max_len=200,
        footer_html=footer_html,
        footer_plain=footer_plain,
    )
    assert len(fit_chunks) == 1
    assert fit_chunks[0][0] == f"简短回复 <b>ok</b>\n\n{footer_html}"
    assert fit_chunks[0][1] == f"简短回复 **ok**\n\n{footer_plain}"
    _assert_valid_telegram_html(fit_chunks[0][0])

    # 精确卡边界：正文恰好装满 limit - 5，再拼 \n\n + footer 会超限 -> 拆出独立脚注块
    tight_limit = 120
    tight_body = "A" * (tight_limit - 5)
    split_chunks = render_telegram_html_chunks(
        tight_body,
        max_len=tight_limit,
        footer_html=footer_html,
        footer_plain=footer_plain,
    )
    assert len(split_chunks) == 2
    assert split_chunks[0] == (tight_body, tight_body)
    assert split_chunks[1] == (footer_html, footer_plain)
    for html_c, plain_c in split_chunks:
        assert len(html_c) <= tight_limit and len(plain_c) <= tight_limit
        _assert_valid_telegram_html(html_c)


# 固定种子模糊测试：随机拼接全部 Markdown 块与对抗片段，校验每一分块长度有界且 HTML 标签严格合法
def test_render_telegram_html_chunks_seeded_fuzz_invariants() -> None:
    rng = random.Random(20261208)
    snippets = [
        "## **标题** C# ###",
        "普通段落含 chat_id、__init__、2 * 3 * 4、**粗体**、*斜体*、~~删~~ 与 <script>x</script>",
        "链接 [维基](https://en.wikipedia.org/wiki/Foo_(bar)) 与 [恶链](javascript:alert(1))",
        "哨兵 \ue0000\ue001 与 ``双`反`引号`` 与 **交 *叉** 样式*",
        "| 键 | 值 |\n| --- | --- |\n| **CPU** | `i7_13650HX` |\n| 管道 | `a|b` 和 x\\|y |",
        "| # | 仓库 | 简介 |\n| --- | --- | --- |\n| 1. | [repo](https://github.com/a/b) | 描述 |\n| 2 | Demo | |",
        "```python\nfor i in range(5):\n    print('<a & b>', i)\n```",
        "> 引用第一行 **bold**\n> > 引用第二行 `code`",
        "- [x] 完成\n  - 嵌套 *项*\n1. 有序项",
        "---",
        "<>&" * 60,
    ]
    fh, fp = format_turn_usage_footer(
        {"prompt_tokens": 1200, "completion_tokens": 80, "cached_tokens": 900, "llm_calls": 2}
    )
    for _ in range(80):
        doc = "\n\n".join(rng.choice(snippets) for _ in range(rng.randint(1, 8)))
        max_len = rng.choice([128, 256, 512, 1024])
        chunks = render_telegram_html_chunks(
            doc,
            max_len=max_len,
            footer_html=fh if rng.random() < 0.5 else "",
            footer_plain=fp if rng.random() < 0.5 else "",
        )
        assert chunks
        for html_c, plain_c in chunks:
            _assert_valid_chunk(html_c, plain_c, max_len)


# 验证 format_turn_usage_footer 全部格式、边界与非法值拒绝规则（bool/NaN/Inf/负数/0 token）
def test_format_turn_usage_footer_formatting_and_validation() -> None:
    # 1) 缺失/非法/零 token 统一返回 ("", "")
    bad_caches: list[Any] = [
        None,
        "not-a-mapping",
        {},
        {"prompt_tokens": 0, "completion_tokens": 0, "llm_calls": 1},
        {"prompt_tokens": True, "completion_tokens": 10},
        {"prompt_tokens": 10, "completion_tokens": False},
        {"prompt_tokens": -1, "completion_tokens": 10},
        {"prompt_tokens": 10, "completion_tokens": -5},
        {"prompt_tokens": float("nan"), "completion_tokens": 10},
        {"prompt_tokens": float("inf"), "completion_tokens": 10},
        {"prompt_tokens": "100", "completion_tokens": 10},
    ]
    for bad_cache in bad_caches:
        assert format_turn_usage_footer(bad_cache) == ("", "")

    # 2) 单次调用标准样式
    fh1, fp1 = format_turn_usage_footer(
        {
            "prompt_tokens": 2480,
            "completion_tokens": 146,
            "cached_tokens": 2113,
            "server_cache_hit_rate": 0.852,
            "llm_calls": 1,
        }
    )
    assert fp1 == "⚡ 2,626 tok（入 2,480 / 出 146）· 缓存 85.2%"
    assert fh1 == f"<i>{fp1}</i>"
    _assert_valid_telegram_html(fh1)

    # 3) 多次调用追加 " · N次"
    fh2, fp2 = format_turn_usage_footer(
        {
            "prompt_tokens": 4820,
            "completion_tokens": 360,
            "server_cache_hit_rate": 0.814,
            "llm_calls": 2,
        }
    )
    assert fp2 == "⚡ 5,180 tok（入 4,820 / 出 360 · 2次）· 缓存 81.4%"
    assert fh2 == f"<i>{fp2}</i>"

    # 4) 命中率 > 1.0 夹紧至 100.0%；缺省时回退 cached_tokens 估算并夹紧；两者均非法或缺失时展示 N/A
    _, fp_clamp = format_turn_usage_footer(
        {"prompt_tokens": 100, "completion_tokens": 20, "server_cache_hit_rate": 1.35}
    )
    assert fp_clamp == "⚡ 120 tok（入 100 / 出 20）· 缓存 100.0%"

    _, fp_from_cached = format_turn_usage_footer(
        {"prompt_tokens": 200, "completion_tokens": 50, "cached_tokens": 250}
    )
    assert fp_from_cached == "⚡ 250 tok（入 200 / 出 50）· 缓存 100.0%"

    _, fp_zero_cached = format_turn_usage_footer(
        {"prompt_tokens": 200, "completion_tokens": 50, "cached_tokens": 0}
    )
    assert fp_zero_cached == "⚡ 250 tok（入 200 / 出 50）· 缓存 0.0%"

    for bad_rate in (None, True, False, float("nan"), float("inf"), float("-inf"), -0.2, "0.5"):
        _, fp_na = format_turn_usage_footer(
            {
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "server_cache_hit_rate": bad_rate,
                "cached_tokens": -3,
                "llm_calls": True,
            }
        )
        assert fp_na == "⚡ 120 tok（入 100 / 出 20）· 缓存 N/A"

    # 5) 仅输出 token（prompt_tokens == 0 and completion_tokens > 0）
    fh_out, fp_out = format_turn_usage_footer(
        {"prompt_tokens": 0, "completion_tokens": 146, "llm_calls": 3}
    )
    assert fp_out == "⚡ 146 tok（出 146 · 3次）"
    assert fh_out == f"<i>{fp_out}</i>"
    _assert_valid_telegram_html(fh_out)


# 验证额外边缘路径：CRLF、尖括号/带标题/空文本链接、1 列表、超大单卡片表格与超长链接切分
def test_markdown_additional_edge_cases() -> None:
    md_crlf = "# 标题\r\n\r\n[带标题](https://example.com/p \"说明\") 与 [](https://example.com/empty) 与 [尖括号](<https://example.com/a(b)>)\r\n\r\n| 单列 |\r\n| --- |\r\n| 第一项 |\r\n| 第二项 |\r\n\r\n***\r\n___\r\n- - -"
    out = markdown_to_telegram_html(md_crlf)
    v = _assert_valid_telegram_html(out)
    assert "\r" not in out
    assert '<a href="https://example.com/p">带标题</a>' in out
    assert '<a href="https://example.com/empty">https://example.com/empty</a>' in out
    assert '<a href="https://example.com/a(b)">尖括号</a>' in out
    assert "• 第一项\n• 第二项" in out
    assert out.count("────────") == 3
    assert len(v.hrefs) == 3

    # 超大表格（含单行超长单元格）与超长链接文字按小 max_len 安全切分
    big_table = (
        "| # | 项目 | 详情 |\n| --- | --- | --- |\n"
        + "\n".join(f"| {i} | 项目_{i} | {'描述文字' * 25} |" for i in range(1, 12))
    )
    t_chunks = render_telegram_html_chunks(big_table, max_len=160)
    assert len(t_chunks) >= 8
    for html_c, plain_c in t_chunks:
        assert 1 <= len(html_c) <= 160 and 1 <= len(plain_c) <= 160
        _assert_valid_telegram_html(html_c)

    long_link = f"[{'超长链接标题' * 40}](https://example.com/long/path)"
    l_chunks = render_telegram_html_chunks(long_link, max_len=120)
    assert len(l_chunks) >= 3
    for html_c, plain_c in l_chunks:
        assert 1 <= len(html_c) <= 120 and 1 <= len(plain_c) <= 120
        _assert_valid_telegram_html(html_c)

    # 覆盖极端私用区占满回退哨兵、未闭合反引号/链接、空主机/控制符 URL、嵌套非链接方括号与自定义双下划线调用
    exhausted_pua = "".join(chr(c) for c in range(0xE000, 0xF000))
    out_pua = markdown_to_telegram_html(f"{exhausted_pua} `ok` **b**")
    _assert_valid_telegram_html(out_pua)
    assert "<code>ok</code> <b>b</b>" in out_pua

    misc_md = (
        "未闭合 `tick 与 [空url]() 与 [控制](java\tscript:1) 与 [空主机](https://) "
        "与 [未闭合](https://example.com 与 [未闭合尖](<https://example.com) "
        "与 [带括号 [WIP]](https://example.com/a\\(b\\)) 与 [转义 \\[x\\]](https://example.com) "
        "与 __my_hook__(x) 与 ## ###\n\n"
        "```\n```\n\n"
        "> ---\n> ## 引用标题\n> " + ("超长引用" * 40) + "\n\n"
        "| 键 | 值 |\n| --- | --- |\n| | 仅右列 |\n| | |\n| 短行 |\n\n"
        "| # | 标题 | 备注 |\n| --- | --- | --- |\n| | 无号标题 | 说明 |\n| 1 | | 仅有号 |\n\n"
        "- " + ("超长列表项" * 30) + "\n"
        "## " + ("超长标题" * 30)
    )
    misc_chunks = render_telegram_html_chunks(misc_md, max_len=90, footer_plain="单纯文本脚注")
    assert misc_chunks
    for html_c, plain_c in misc_chunks:
        assert 1 <= len(html_c) <= 90 and 1 <= len(plain_c) <= 90
        _assert_valid_telegram_html(html_c)
    assert "单纯文本脚注" in misc_chunks[-1][1]

    # 极小 max_len 边界（代码块/引用/长链接/超长脚注均不超限且标签合法）
    tiny_chunks = render_telegram_html_chunks(
        "```python\nabcdefghijklmnop\n```\n\n> quoted text here\n\n[click](https://example.com/very/long/url/path)",
        max_len=24,
        footer_html="<i>" + ("脚注" * 20) + "</i>",
    )
    assert tiny_chunks
    for html_c, plain_c in tiny_chunks:
        _assert_valid_chunk(html_c, plain_c, 24)


# L2 对抗回归测试：UTF-16 4096 边界、ZWJ 不腰斩、零哨兵泄露、4200 字符超长 URL 保全、空代码块零空标签与高发边界
def test_l2_adversarial_utf16_sentinel_oversized_url_empty_code_and_markdown_edges() -> None:
    # 1) UTF-16 4096 边界（emoji 正文/代码块/引用/脚注拆分 + ZWJ 复合 emoji 不腰斩）
    rocket_chunks = render_telegram_html_chunks("🚀" * 3000)
    assert len(rocket_chunks) >= 2
    for h_c, p_c in rocket_chunks:
        _assert_valid_chunk(h_c, p_c, TELEGRAM_MAX_MESSAGE_LEN)
    assert "".join(p_c for _, p_c in rocket_chunks) == "🚀" * 3000

    fh, fp = format_turn_usage_footer(
        {"prompt_tokens": 100, "completion_tokens": 20, "cached_tokens": 50}
    )
    rocket_footer = render_telegram_html_chunks("🚀" * 2040, footer_html=fh, footer_plain=fp)
    assert len(rocket_footer) == 2
    for h_c, p_c in rocket_footer:
        _assert_valid_chunk(h_c, p_c, TELEGRAM_MAX_MESSAGE_LEN)
    assert rocket_footer[-1] == (fh, fp)

    for emoji_block in ("```python\n" + "🚀" * 3000 + "\n```", "> " + "🚀" * 3000):
        eb_chunks = render_telegram_html_chunks(emoji_block)
        assert len(eb_chunks) >= 2
        for h_c, p_c in eb_chunks:
            _assert_valid_chunk(h_c, p_c, TELEGRAM_MAX_MESSAGE_LEN)

    zwj_emoji = "\U0001f9d1\u200d\U0001f4bb"
    zwj_chunks = render_telegram_html_chunks("**" + zwj_emoji * 40 + "**", max_len=60)
    assert len(zwj_chunks) >= 4
    for h_c, p_c in zwj_chunks:
        _assert_valid_chunk(h_c, p_c, 60)
        vis = strip_telegram_html_to_plain(h_c)
        assert not vis.startswith("\u200d") and not vis.endswith("\u200d")
        assert vis.count(zwj_emoji) * len(zwj_emoji) == len(vis)

    # 2) URL 含反引号代码零哨兵泄露、\( \) 反转义、非法引号 URL 拒绝与嵌套 **[`code`](url)**
    out_code_url1 = markdown_to_telegram_html("[点我](https://example.com/`code`)")
    out_code_url2 = markdown_to_telegram_html("[](https://example.com/`code`)")
    for s in (out_code_url1, out_code_url2):
        _assert_valid_telegram_html(s)
        assert "<a " not in s
        assert all(not (0xE000 <= ord(ch) <= 0xF8FF) for ch in s)
        assert "<code>code</code>" in s
    assert markdown_to_telegram_html(r"[wiki](https://example.com/a\(b\))") == (
        '<a href="https://example.com/a(b)">wiki</a>'
    )
    out_quote_url = markdown_to_telegram_html('[x](https://evil.com"onclick="alert(1))')
    _assert_valid_telegram_html(out_quote_url)
    assert "<a " not in out_quote_url
    assert markdown_to_telegram_html("**[`code`](https://example.com/a_(b)&c=1)**") == (
        '<b><a href="https://example.com/a_(b)&amp;c=1"><code>code</code></a></b>'
    )

    # 3) 超长 4200 字符 URL 与 &amp; 膨胀长 URL 保留完整 URL 且不毁同行格式（含正文与表格）
    long_url = "https://example.com/" + "a" * 4200
    line_url_chunks = render_telegram_html_chunks(
        f"前置说明 **重要**：请点 [点击查看]({long_url}) 结束"
    )
    assert len(line_url_chunks) >= 2
    for h_c, p_c in line_url_chunks:
        _assert_valid_chunk(h_c, p_c, TELEGRAM_MAX_MESSAGE_LEN)
    assert "<b>重要</b>" in line_url_chunks[0][0]
    assert long_url in "".join(strip_telegram_html_to_plain(h) for h, _ in line_url_chunks)
    assert long_url in "".join(p for _, p in line_url_chunks)

    amp_url = "https://example.com/?" + "a=1&" * 800
    amp_chunks = render_telegram_html_chunks(f"[查询]({amp_url})")
    assert len(amp_chunks) >= 2
    for h_c, p_c in amp_chunks:
        _assert_valid_chunk(h_c, p_c, TELEGRAM_MAX_MESSAGE_LEN)
    assert amp_url in "".join(strip_telegram_html_to_plain(h) for h, _ in amp_chunks)

    tbl_url_chunks = render_telegram_html_chunks(
        f"| 键 | 值 |\n| --- | --- |\n| 链接 | [点此]({long_url}) |"
    )
    assert len(tbl_url_chunks) >= 2
    for h_c, p_c in tbl_url_chunks:
        _assert_valid_chunk(h_c, p_c, TELEGRAM_MAX_MESSAGE_LEN)
    assert "• <b>链接</b>：" in tbl_url_chunks[0][0]
    assert long_url in "".join(strip_telegram_html_to_plain(h) for h, _ in tbl_url_chunks)

    # 3b) 嵌套样式 ~~***[...]***~~ + 复合 emoji 链接击穿固定余量场景：完整保留 URL 且不丢同行 <b>前置</b>
    for url_tail_len, limit in ((4036, TELEGRAM_MAX_MESSAGE_LEN), (40, 100)):
        nested_url = "https://example.com/" + ("x" * url_tail_len)
        nested_md = f"**前置** ~~***[{zwj_emoji}]({nested_url})***~~ 尾巴"
        nested_chunks = render_telegram_html_chunks(nested_md, max_len=limit)
        assert len(nested_chunks) >= 2
        for h_c, p_c in nested_chunks:
            _assert_valid_chunk(h_c, p_c, limit)
        assert "<b>前置</b>" in nested_chunks[0][0]
        assert nested_url in "".join(strip_telegram_html_to_plain(h) for h, _ in nested_chunks)
        assert nested_url in "".join(p for _, p in nested_chunks)

    # 3c) 同行存在短链接与超长链接时：短链接仍保留可点击 <a>，仅局部展开超长链接且零 URL 蒸发
    mixed_chunks = render_telegram_html_chunks(
        f"**头** [短链](https://ok.example.com) 与 [长链]({long_url})"
    )
    assert len(mixed_chunks) >= 2
    for h_c, p_c in mixed_chunks:
        _assert_valid_chunk(h_c, p_c, TELEGRAM_MAX_MESSAGE_LEN)
    assert '<a href="https://ok.example.com">短链</a>' in mixed_chunks[0][0]
    assert long_url in "".join(strip_telegram_html_to_plain(h) for h, _ in mixed_chunks)

    # 4) 空/纯空白代码块零空标签且 max_len < 5 明确拒收（绝不输出未转义 < >）
    for empty_code in ("```\n```", "```python\n   \n```"):
        ec_chunks = render_telegram_html_chunks(empty_code)
        assert ec_chunks
        for h_c, p_c in ec_chunks:
            assert "<pre>" not in h_c
            _assert_valid_chunk(h_c, p_c, TELEGRAM_MAX_MESSAGE_LEN)
    assert markdown_to_telegram_html("说明\n\n```\n```") == "说明"
    with pytest.raises(ValueError, match="max_len"):
        render_telegram_html_chunks("<>&abc", max_len=3)

    # 5) 引用内围栏代码块不解析行内 Markdown、*** 嵌套边界、中文标点紧贴 **、-0.0 归零与 2 列表保留多余列
    q_code = markdown_to_telegram_html("> ```python\n> if a < b and **x**:\n>     print(1)\n> ```")
    _assert_valid_telegram_html(q_code)
    assert "<b>" not in q_code
    assert q_code == "<blockquote>if a &lt; b and **x**:\n    print(1)</blockquote>"

    tri = markdown_to_telegram_html("***粗斜体*** 与 ***内斜* 外粗** 与 **外粗 *内斜***")
    _assert_valid_telegram_html(tri)
    assert tri == "<b><i>粗斜体</i></b> 与 <b><i>内斜</i> 外粗</b> 与 <b>外粗 <i>内斜</i></b>"

    cn_bold = markdown_to_telegram_html("但容器被限制在 **512 MB**（cgroup `memory.max`）")
    _assert_valid_telegram_html(cn_bold)
    assert cn_bold == "但容器被限制在 <b>512 MB</b>（cgroup <code>memory.max</code>）"

    _, neg_zero_plain = format_turn_usage_footer(
        {"prompt_tokens": 100, "completion_tokens": 0, "server_cache_hit_rate": -0.0}
    )
    assert "缓存 0.0%" in neg_zero_plain and "-0.0%" not in neg_zero_plain

    extra_2col = markdown_to_telegram_html("| A | B |\n| --- | --- |\n| 1 | 2 | 3 | 4 |")
    _assert_valid_telegram_html(extra_2col)
    assert extra_2col == "• <b>1</b>：2 | 3 | 4"
