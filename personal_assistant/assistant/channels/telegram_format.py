"""Telegram 富文本排版渲染模块：Markdown -> Telegram HTML、块级安全分块与单轮 Token/缓存脚注格式化。"""
from __future__ import annotations

import html
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from html.parser import HTMLParser

from personal_assistant.shared.primitives import require_positive_int

TELEGRAM_MAX_MESSAGE_LEN = 4096
TELEGRAM_ALLOWED_TAGS: frozenset[str] = frozenset(
    {"b", "i", "s", "code", "pre", "a", "blockquote"}
)
_HR_LINE = "────────"
_ALLOWED_URL_SCHEMES: tuple[str, ...] = ("http://", "https://", "tg://", "mailto:")

_FENCE_OPEN_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})(.*)$")
_CODE_LANG_RE = re.compile(r"^[A-Za-z0-9_+#.-]+$", re.ASCII)
_HEADING_RE = re.compile(r"^[ \t]{0,3}#{1,6}[ \t]+(.*)$")
_TRAILING_HASH_RE = re.compile(r"[ \t]+#+[ \t]*$")
_HR_RE = re.compile(r"^[ \t]{0,3}(?:(?:-[ \t]*){3,}|(?:\*[ \t]*){3,}|(?:_[ \t]*){3,})$")
_QUOTE_RE = re.compile(r"^[ \t]{0,3}>[ \t]?(.*)$")
_UL_RE = re.compile(r"^([ \t]*)([-*+])[ \t]+(.*)$")
_OL_RE = re.compile(r"^([ \t]*)(\d+)\.[ \t]+(.*)$")
_CHECKBOX_RE = re.compile(r"^\[([ xX])\](?:[ \t]+(.*))?$")
_TABLE_SEP_CELL_RE = re.compile(r"^:?-{1,}:?$")
_RANK_CELL_RE = re.compile(r"^\d+[.)]?$", re.ASCII)
_RANK_HEADERS: frozenset[str] = frozenset({"#", "no", "no.", "id", "序号", "排名", "rank"})

# 仅剥离内部冗余加粗标签（绝不误伤已转义为 &lt;b&gt; 的文本）
_BOLD_TAG_RE = re.compile(r"</?b>")

# 行内样式正则（匹配单行内容，避免跨行失配并配合占位符封印杜绝标签交叉）
_TRIPLE_STAR_RE = re.compile(r"(?<!\*)\*\*\*(?!\s)(?!\*)(.+?)(?<!\s)\*\*\*(?!\*)")
_DOUBLE_STAR_RE = re.compile(r"(?<!\*)\*\*(?!\s)(?!\*)(.+?)(?<!\s)\*\*(?!\*)")
_DOUBLE_UNDER_RE = re.compile(
    r"(?<![A-Za-z0-9_])__(?!_)(?!\s)(.+?)(?<!\s)__(?![A-Za-z0-9_])"
)
_STRIKE_RE = re.compile(r"(?<!~)~~(?!\s)(?!~)(.+?)(?<!\s)~~(?!~)")
_SINGLE_STAR_RE = re.compile(r"(?<!\*)\*(?!\s)(?!\*)([^*\n]+?)(?<!\s)\*(?!\*)")
_SINGLE_UNDER_RE = re.compile(
    r"(?<![A-Za-z0-9_])_(?!_)(?!\s)(.+?)(?<!\s)(?<!_)_(?![A-Za-z0-9_])"
)

# 保护常见 Python 双下划线魔术名不被 __粗体__ 误吞，同时保留常规 __粗体__/__bold__ 渲染
_PYTHON_DUNDER_NAMES: frozenset[str] = frozenset(
    {
        "abs", "add", "aenter", "aexit", "aiter", "all", "and", "anext", "annotations",
        "await", "bases", "bool", "bytes", "call", "class", "contains", "del", "delattr",
        "delitem", "dict", "dir", "doc", "enter", "eq", "exit", "file", "floordiv",
        "format", "future", "ge", "getattr", "getattribute", "getitem", "gt", "hash",
        "init", "iter", "le", "len", "lt", "main", "mod", "module", "mro", "mul", "name",
        "ne", "new", "next", "or", "package", "path", "post_init", "pow", "qualname",
        "repr", "setattr", "setitem", "slots", "spec", "str", "sub", "subclasses",
        "truediv", "version", "wrapped", "xor",
    }
)

# HTML 安全切分器的原子令牌正则：完整开闭标签、完整实体或单个字符（防止腰斩标签或实体）
_HTML_TOKEN_RE = re.compile(
    r"</?(?:b|i|s|code|pre|a|blockquote)(?:\s+[^<>]*?)?>|&(?:[A-Za-z]+|#\d+|#x[0-9A-Fa-f]+);|.",
    re.DOTALL,
)
_OPEN_TAG_NAME_RE = re.compile(r"^<([a-z]+)(?:\s|>)", re.ASCII)
_CLOSE_TAG_NAME_RE = re.compile(r"^</([a-z]+)>$", re.ASCII)
_EMPTY_TAG_PAIR_RE = re.compile(r"<([a-z]+)(?:\s+[^<>]*?)?></\1>")

__all__ = [
    "TELEGRAM_ALLOWED_TAGS",
    "TELEGRAM_MAX_MESSAGE_LEN",
    "format_turn_usage_footer",
    "markdown_to_telegram_html",
    "render_telegram_html_chunks",
]


# 单个已解析 Markdown 逻辑块（保留与前块之间的自然分隔符及原始纯文本以便安全分块与兜底）
@dataclass(frozen=True, slots=True)
class _MarkdownBlock:
    kind: str
    lines: tuple[str, ...]
    sep_before: str = ""
    lang: str = ""
    headers: tuple[str, ...] = ()
    rows: tuple[tuple[str, ...], ...] = ()


# 轻量 HTML 转纯文本解析器：供超长单行切分后同步产出严格有界的纯文本兜底
class _PlainTextExtractor(HTMLParser):
    # 初始化纯文本片段缓冲，开启实体自动解码
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []

    # 收集文本节点内容
    def handle_data(self, data: str) -> None:
        self._parts.append(data)

    # 返回提取后的完整纯文本
    def text(self) -> str:
        return "".join(self._parts)


# 将 Telegram HTML 片段剥离标签并反转义为长度严格不大于原 HTML 的纯文本
def _html_to_plain(html_text: str) -> str:
    parser = _PlainTextExtractor()
    parser.feed(html_text)
    parser.close()
    return parser.text()


# 从指定私用区码位段挑选首个未出现在输入中的防撞哨兵；耗尽时回退递增字符串令牌
def _pick_sentinel(source: str, start: int, end: int, fallback_prefix: str) -> str:
    for code in range(start, end):
        ch = chr(code)
        if ch not in source:
            return ch
    idx = 0
    while f"{fallback_prefix}{idx}" in source:
        idx += 1
    return f"{fallback_prefix}{idx}"


# 动态生成绝不与用户输入冲突的占位符哨兵对，彻底杜绝输入自带 \ue000 等字符伪造占位符
def _allocate_sentinel_pair(source: str) -> tuple[str, str]:
    open_tok = _pick_sentinel(source, 0xE000, 0xF000, "\ue000TGPHA")
    close_tok = _pick_sentinel(source, 0xF000, 0xF900, "\ue001TGPHZ")
    return open_tok, close_tok


# 单次渲染上下文内的防撞占位符表：把已生成的合法 HTML 节点封印起来，阻断后续正则误改与标签交叉
class _PlaceholderStore:
    # 基于原始文本动态分配防撞起止哨兵并预编译单遍还原正则
    def __init__(self, source: str) -> None:
        self._open, self._close = _allocate_sentinel_pair(source)
        self._items: list[str] = []
        self._pattern = re.compile(
            re.escape(self._open) + r"(\d+)" + re.escape(self._close)
        )

    # 存储一个最终态 HTML 片段并返回占位符令牌
    def store(self, html_fragment: str) -> str:
        idx = len(self._items)
        self._items.append(html_fragment)
        return f"{self._open}{idx}{self._close}"

    # 单遍无回扫还原文本中的全部占位符（回调返回值不再被二次扫描，免疫递归注入）
    def restore(self, text: str) -> str:
        if not self._items or self._open not in text:
            return text
        return self._pattern.sub(lambda m: self._items[int(m.group(1))], text)


# 校验链接 URL 是否属于严格协议白名单（拒绝控制字符、空白以及 javascript:/data:/file: 等协议）
def _is_safe_url(raw_url: str) -> bool:
    if not raw_url:
        return False
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw_url):
        return False
    lower = raw_url.lower()
    for scheme in _ALLOWED_URL_SCHEMES:
        if lower.startswith(scheme):
            rest = raw_url[len(scheme) :]
            if not rest:
                return False
            if scheme in {"http://", "https://"}:
                host = rest.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
                return bool(host)
            return True
    return False


# 从指定起点查找与起始反引号长度精确匹配的闭合反引号索引（前后不可紧贴额外反引号），未找到返回 -1
def _find_matching_backticks(text: str, start: int, tick_len: int) -> int:
    pos = start
    n = len(text)
    while pos < n:
        if text[pos] == "`":
            end = pos
            while end < n and text[end] == "`":
                end += 1
            if (end - pos) == tick_len:
                return pos
            pos = end
        else:
            pos += 1
    return -1


# 扫描单行内的反引号行内代码片段（支持单/双/多反引号精确配对与 CommonMark 首尾单空格剥离），替换为占位符
def _extract_inline_code(text: str, store: _PlaceholderStore) -> str:
    if "`" not in text:
        return text
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] != "`":
            out.append(text[i])
            i += 1
            continue
        run_end = i
        while run_end < n and text[run_end] == "`":
            run_end += 1
        tick_len = run_end - i
        close_start = _find_matching_backticks(text, run_end, tick_len)
        if close_start == -1:
            out.append(text[i:run_end])
            i = run_end
            continue
        code_body = text[run_end:close_start]
        if (
            len(code_body) >= 2
            and code_body.startswith(" ")
            and code_body.endswith(" ")
            and code_body.strip(" ")
        ):
            code_body = code_body[1:-1]
        escaped = html.escape(code_body, quote=False)
        out.append(store.store(f"<code>{escaped}</code>"))
        i = close_start + tick_len
    return "".join(out)


# 解析 `[label](url)` 中括号起点的 URL（支持维基百科式平衡圆括号、尖括号包裹与可选标题），返回 (url, 闭合右括号后索引)
def _parse_link_destination(text: str, open_paren_idx: int) -> tuple[str, int] | None:
    n = len(text)
    pos = open_paren_idx + 1
    while pos < n and text[pos] in {" ", "\t"}:
        pos += 1
    if pos >= n:
        return None

    # 支持 `<https://example.com/a(b)>` 尖括号目标形式
    if text[pos] == "<":
        close_angle = text.find(">", pos + 1)
        if close_angle == -1 or "\n" in text[pos:close_angle]:
            return None
        url = text[pos + 1 : close_angle].strip()
        tail = close_angle + 1
        while tail < n and text[tail] in {" ", "\t"}:
            tail += 1
        if tail < n and text[tail] == ")":
            return url, tail + 1
        return None

    start = pos
    paren_depth = 0
    url_end = -1
    while pos < n:
        ch = text[pos]
        if ch == "\n":
            return None
        if ch == "\\":
            if pos + 1 < n and text[pos + 1] in {"(", ")", "\\"}:
                pos += 2
                continue
        if ch == "(":
            paren_depth += 1
            pos += 1
            continue
        if ch == ")":
            if paren_depth == 0:
                url = text[start:pos].strip()
                return url, pos + 1
            paren_depth -= 1
            pos += 1
            continue
        if ch in {" ", "\t"} and paren_depth == 0:
            url_end = pos
            break
        pos += 1

    if url_end == -1:
        return None

    # 允许链接后附带可选标题，如 `[label](https://example.com "title")`
    url = text[start:url_end].strip()
    rest = url_end
    while rest < n and text[rest] in {" ", "\t"}:
        rest += 1
    if rest < n and text[rest] == ")":
        return url, rest + 1
    if rest < n and text[rest] in {'"', "'"}:
        quote_ch = text[rest]
        rest += 1
        while rest < n and text[rest] != quote_ch:
            if text[rest] == "\n":
                return None
            if text[rest] == "\\" and rest + 1 < n:
                rest += 2
                continue
            rest += 1
        if rest >= n:
            return None
        rest += 1
        while rest < n and text[rest] in {" ", "\t"}:
            rest += 1
        if rest < n and text[rest] == ")":
            return url, rest + 1
    return None


# 扫描 `[label]` 方括号段：允许非链接嵌套方括号（如 `[WIP]`），遇到内嵌链接 `](` 时放弃外层避免嵌套 <a>
def _find_label_close(text: str, open_bracket_idx: int) -> int:
    depth = 1
    pos = open_bracket_idx + 1
    n = len(text)
    while pos < n:
        ch = text[pos]
        if ch == "\n":
            return -1
        if ch == "\\" and pos + 1 < n and text[pos + 1] in {"[", "]", "\\"}:
            pos += 2
            continue
        if ch == "[":
            depth += 1
        elif ch == "]":
            if depth == 1:
                return pos
            # 内层 `]` 紧跟 `(` 说明内部已是一个链接，按 CommonMark 放弃外层链接匹配
            if pos + 1 < n and text[pos + 1] == "(":
                return -1
            depth -= 1
        pos += 1
    return -1


# 仅对已提取行内代码且不含链接的文本执行 HTML 转义与行内样式（加粗/斜体/删除线），杜绝标签交叉
def _apply_emphasis_and_escape(
    text: str,
    store: _PlaceholderStore,
    *,
    already_escaped: bool = False,
    disabled: frozenset[str] = frozenset(),
) -> str:
    work = text if already_escaped else html.escape(text, quote=False)

    # 递归渲染匹配到的样式内部并立刻用占位符封印，使后续正则无法跨越已闭合标签
    def _seal(inner: str, open_tag: str, close_tag: str, extra_disabled: set[str]) -> str:
        rendered_inner = _apply_emphasis_and_escape(
            inner,
            store,
            already_escaped=True,
            disabled=disabled | extra_disabled,
        )
        final_inner = store.restore(rendered_inner)
        return store.store(f"{open_tag}{final_inner}{close_tag}")

    if "bold" not in disabled and "italic" not in disabled and "***" in work:
        work = _TRIPLE_STAR_RE.sub(
            lambda m: _seal(m.group(1), "<b><i>", "</i></b>", {"bold", "italic"}),
            work,
        )

    if "bold" not in disabled and "**" in work:
        work = _DOUBLE_STAR_RE.sub(
            lambda m: _seal(m.group(1), "<b>", "</b>", {"bold"}),
            work,
        )

    if "bold" not in disabled and "__" in work:
        # 跳过 Python 常见 dunder 标识符及紧跟左括号的方法调用，保留普通 __粗体__
        def _replace_double_under(match: re.Match[str]) -> str:
            inner = match.group(1)
            end_pos = match.end()
            if inner in _PYTHON_DUNDER_NAMES:
                return match.group(0)
            if end_pos < len(work) and work[end_pos] == "(":
                return match.group(0)
            return _seal(inner, "<b>", "</b>", {"bold"})

        work = _DOUBLE_UNDER_RE.sub(_replace_double_under, work)

    if "strike" not in disabled and "~~" in work:
        work = _STRIKE_RE.sub(
            lambda m: _seal(m.group(1), "<s>", "</s>", {"strike"}),
            work,
        )

    if "italic" not in disabled and "*" in work:
        work = _SINGLE_STAR_RE.sub(
            lambda m: _seal(m.group(1), "<i>", "</i>", {"italic"}),
            work,
        )

    if "italic" not in disabled and "_" in work:
        work = _SINGLE_UNDER_RE.sub(
            lambda m: _seal(m.group(1), "<i>", "</i>", {"italic"}),
            work,
        )

    return work


# 提取并转换 `[label](url)` 与 `![alt](url)`（白名单校验协议，拒绝非法协议并退回转义纯文本）
def _extract_links(text: str, store: _PlaceholderStore) -> str:
    if "[" not in text or "](" not in text:
        return text
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        is_image = text[i] == "!" and i + 1 < n and text[i + 1] == "["
        if not is_image and text[i] != "[":
            out.append(text[i])
            i += 1
            continue
        bracket_start = i + 1 if is_image else i
        bracket_end = _find_label_close(text, bracket_start)
        if bracket_end == -1 or bracket_end + 1 >= n or text[bracket_end + 1] != "(":
            out.append(text[i])
            i += 1
            continue
        dest = _parse_link_destination(text, bracket_end + 1)
        if dest is None:
            out.append(text[i])
            i += 1
            continue
        raw_url, next_idx = dest
        raw_label = text[bracket_start + 1 : bracket_end]
        if not _is_safe_url(raw_url):
            # 非白名单协议（javascript:/data:/file: 等）退回转义纯文本，严禁生成 <a> 标签
            raw_literal = text[i:next_idx]
            escaped_literal = store.restore(html.escape(raw_literal, quote=False))
            out.append(store.store(escaped_literal))
            i = next_idx
            continue
        safe_href = html.escape(raw_url, quote=True)
        if raw_label.strip():
            rendered_label = _apply_emphasis_and_escape(raw_label, store)
            label_html = store.restore(rendered_label)
        else:
            label_html = html.escape(raw_url, quote=False)
        out.append(store.store(f'<a href="{safe_href}">{label_html}</a>'))
        i = next_idx
    return "".join(out)


# 执行完整五步防撞占位符行内渲染管线：行内代码 -> 链接/图片 -> HTML 转义 -> 粗体/删除线/斜体 -> 还原占位符
def _render_inline(text: str) -> str:
    if not text:
        return ""
    store = _PlaceholderStore(text)
    step1 = _extract_inline_code(text, store)
    step2 = _extract_links(step1, store)
    step3_4 = _apply_emphasis_and_escape(step2, store)
    return store.restore(step3_4)


# 为整段已渲染 HTML 安全包裹单层 <b>...</b>，剥离内部冗余 <b>/</b> 防止产生 <b><b> 双层嵌套
def _wrap_bold(rendered_html: str) -> str:
    if not rendered_html:
        return ""
    cleaned = _BOLD_TAG_RE.sub("", rendered_html)
    if not cleaned:
        return ""
    return f"<b>{cleaned}</b>"


# 拆分 Markdown 表格单行单元格：支持转义 \| 与单/双反引号行内代码内的竖线不误拆列
def _split_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if not stripped:
        return []
    cells: list[str] = []
    buf: list[str] = []
    i = 0
    n = len(stripped)
    in_code_ticks = 0
    had_leading_pipe = False
    had_trailing_pipe = False

    while i < n:
        ch = stripped[i]
        if in_code_ticks == 0 and ch == "\\" and i + 1 < n and stripped[i + 1] == "|":
            buf.append("|")
            i += 2
            continue
        if ch == "`":
            run_end = i
            while run_end < n and stripped[run_end] == "`":
                run_end += 1
            tick_len = run_end - i
            if in_code_ticks == 0:
                if _find_matching_backticks(stripped, run_end, tick_len) != -1:
                    in_code_ticks = tick_len
            elif tick_len == in_code_ticks:
                in_code_ticks = 0
            buf.append(stripped[i:run_end])
            i = run_end
            continue
        if in_code_ticks == 0 and ch == "|":
            if i == 0 and not buf and not cells:
                had_leading_pipe = True
                i += 1
                continue
            if i == n - 1:
                had_trailing_pipe = True
                i += 1
                continue
            cells.append("".join(buf).strip())
            buf.clear()
            i += 1
            continue
        buf.append(ch)
        i += 1

    if buf or had_trailing_pipe or (not had_leading_pipe and cells):
        if buf or not had_trailing_pipe:
            cells.append("".join(buf).strip())
        elif had_trailing_pipe and not cells:
            cells.append("")
    return cells


# 判断某行是否包含未转义且不在行内代码中的竖线分隔符（用于识别表格起止）
def _has_unescaped_table_pipe(line: str) -> bool:
    i = 0
    n = len(line)
    in_code_ticks = 0
    while i < n:
        ch = line[i]
        if in_code_ticks == 0 and ch == "\\" and i + 1 < n and line[i + 1] == "|":
            i += 2
            continue
        if ch == "`":
            run_end = i
            while run_end < n and line[run_end] == "`":
                run_end += 1
            tick_len = run_end - i
            if in_code_ticks == 0:
                if _find_matching_backticks(line, run_end, tick_len) != -1:
                    in_code_ticks = tick_len
            elif tick_len == in_code_ticks:
                in_code_ticks = 0
            i = run_end
            continue
        if in_code_ticks == 0 and ch == "|":
            return True
        i += 1
    return False


# 判断相邻两行是否构成合法 Markdown 表格头（表头行 + 全列匹配 :?-{1,}:? 的分隔行）
def _try_parse_table_header(
    header_line: str,
    sep_line: str,
) -> tuple[str, ...] | None:
    if not _has_unescaped_table_pipe(header_line) or not _has_unescaped_table_pipe(sep_line):
        return None
    header_cells = _split_table_row(header_line)
    sep_cells = _split_table_row(sep_line)
    if not header_cells or len(header_cells) != len(sep_cells):
        return None
    if len(sep_cells) == 1 and not (
        header_line.strip().startswith("|") or header_line.strip().endswith("|")
    ):
        return None
    if not all(_TABLE_SEP_CELL_RE.fullmatch(cell) for cell in sep_cells):
        return None
    return tuple(header_cells)


# 归一化单行列表项为带层级项目符号或复选框（☑/☐）的 Telegram HTML 行
def _render_list_line(line: str) -> str:
    ul_match = _UL_RE.match(line)
    if ul_match is not None:
        indent_raw, _, body = ul_match.groups()
        indent_spaces = len(indent_raw.replace("\t", "  "))
        depth = indent_spaces // 2
        cb_match = _CHECKBOX_RE.match(body)
        if cb_match is not None:
            mark = "☑" if cb_match.group(1).lower() == "x" else "☐"
            rest = cb_match.group(2) or ""
            prefix = ("  " * depth) + mark
            rendered = _render_inline(rest)
            return f"{prefix} {rendered}" if rendered else prefix
        bullet = "• " if depth == 0 else ("  " * depth) + "◦ "
        return f"{bullet}{_render_inline(body)}"

    ol_match = _OL_RE.match(line)
    if ol_match is not None:
        indent_raw, num, body = ol_match.groups()
        indent_spaces = len(indent_raw.replace("\t", "  "))
        prefix = ("  " * (indent_spaces // 2)) + f"{num}. "
        return f"{prefix}{_render_inline(body)}"

    return _render_inline(line)


# 渲染单行标题（剥离可选尾部 #+ 装饰符并防双层 <b><b>）
def _render_heading_line(line: str) -> str:
    match = _HEADING_RE.match(line)
    if match is None:
        return _render_inline(line)
    raw_title = match.group(1).strip()
    cleaned_title = _TRAILING_HASH_RE.sub("", raw_title).strip()
    if cleaned_title and set(cleaned_title) == {"#"}:
        cleaned_title = ""
    if not cleaned_title:
        return ""
    return _wrap_bold(_render_inline(cleaned_title))


# 将整个 Markdown 文本拆解为有序逻辑块序列，保留相邻块之间的自然换行分隔
def _parse_markdown_blocks(markdown_text: str) -> list[_MarkdownBlock]:
    normalized = markdown_text.replace("\r\n", "\n").replace("\r", "\n")
    raw_lines = normalized.split("\n")
    blocks: list[_MarkdownBlock] = []
    i = 0
    n = len(raw_lines)
    pending_blank = False

    # 计算当前块与前一个已产出块之间的自然分隔符
    def _consume_sep() -> str:
        nonlocal pending_blank
        if not blocks:
            pending_blank = False
            return ""
        sep = "\n\n" if pending_blank else "\n"
        pending_blank = False
        return sep

    while i < n:
        line = raw_lines[i]
        if not line.strip():
            pending_blank = True
            i += 1
            continue

        # 1) 围栏代码块（```lang 或 ~~~lang，容忍 EOF 未闭合围栏）
        fence_match = _FENCE_OPEN_RE.match(line)
        if fence_match is not None:
            fence_seq, info = fence_match.groups()
            fence_char = fence_seq[0]
            # CommonMark 规则：反引号围栏的 info 字符串不可含反引号（否则属于单行行内代码）
            if not (fence_char == "`" and "`" in info):
                sep = _consume_sep()
                lang_token = info.strip().split()[0] if info.strip() else ""
                valid_lang = lang_token if _CODE_LANG_RE.fullmatch(lang_token) else ""
                close_re = re.compile(
                    rf"^[ \t]{{0,3}}{re.escape(fence_char)}{{{len(fence_seq)},}}[ \t]*$"
                )
                code_lines: list[str] = []
                i += 1
                while i < n and not close_re.match(raw_lines[i]):
                    code_lines.append(raw_lines[i])
                    i += 1
                if i < n:
                    i += 1
                blocks.append(
                    _MarkdownBlock(
                        kind="code",
                        lines=tuple(code_lines),
                        sep_before=sep,
                        lang=valid_lang,
                    )
                )
                continue

        # 2) Markdown 表格（表头行 + 分隔行 + 0 或多行数据）
        if i + 1 < n:
            headers = _try_parse_table_header(line, raw_lines[i + 1])
            if headers is not None:
                sep = _consume_sep()
                table_raw_lines = [line, raw_lines[i + 1]]
                data_rows: list[tuple[str, ...]] = []
                i += 2
                while i < n:
                    cand = raw_lines[i]
                    if not cand.strip():
                        break
                    if (
                        _FENCE_OPEN_RE.match(cand) is not None
                        or _HEADING_RE.match(cand) is not None
                        or _QUOTE_RE.match(cand) is not None
                        or _HR_RE.match(cand) is not None
                    ):
                        break
                    if not _has_unescaped_table_pipe(cand):
                        break
                    row_cells = _split_table_row(cand)
                    if len(row_cells) < len(headers):
                        row_cells.extend([""] * (len(headers) - len(row_cells)))
                    data_rows.append(tuple(row_cells))
                    table_raw_lines.append(cand)
                    i += 1
                blocks.append(
                    _MarkdownBlock(
                        kind="table",
                        lines=tuple(table_raw_lines),
                        sep_before=sep,
                        headers=headers,
                        rows=tuple(data_rows),
                    )
                )
                continue

        # 3) 独立分割线（须置于无序列表之前，避免 * * * 或 - - - 被误认成列表）
        if _HR_RE.match(line) is not None:
            blocks.append(_MarkdownBlock(kind="hr", lines=(line,), sep_before=_consume_sep()))
            i += 1
            continue

        # 4) 标题（#{1,6}）
        if _HEADING_RE.match(line) is not None:
            blocks.append(
                _MarkdownBlock(kind="heading", lines=(line,), sep_before=_consume_sep())
            )
            i += 1
            continue

        # 5) 引用块（合并连续 > 行）
        if _QUOTE_RE.match(line) is not None:
            sep = _consume_sep()
            quote_lines: list[str] = []
            while i < n:
                q_match = _QUOTE_RE.match(raw_lines[i])
                if q_match is None:
                    break
                quote_lines.append(q_match.group(1))
                i += 1
            blocks.append(
                _MarkdownBlock(kind="quote", lines=tuple(quote_lines), sep_before=sep)
            )
            continue

        # 6) 无序/有序列表块
        if _UL_RE.match(line) is not None or _OL_RE.match(line) is not None:
            sep = _consume_sep()
            list_lines: list[str] = []
            while i < n:
                cand = raw_lines[i]
                if not cand.strip():
                    break
                if _HR_RE.match(cand) is not None:
                    break
                if _UL_RE.match(cand) is not None or _OL_RE.match(cand) is not None:
                    list_lines.append(cand)
                    i += 1
                else:
                    break
            blocks.append(
                _MarkdownBlock(kind="list", lines=tuple(list_lines), sep_before=sep)
            )
            continue

        # 7) 普通段落（直到空行或其他块级语法起点）
        sep = _consume_sep()
        para_lines: list[str] = []
        while i < n:
            cand = raw_lines[i]
            if not cand.strip():
                break
            if para_lines and (
                _FENCE_OPEN_RE.match(cand) is not None
                or _HR_RE.match(cand) is not None
                or _HEADING_RE.match(cand) is not None
                or _QUOTE_RE.match(cand) is not None
                or _UL_RE.match(cand) is not None
                or _OL_RE.match(cand) is not None
                or (i + 1 < n and _try_parse_table_header(cand, raw_lines[i + 1]) is not None)
            ):
                break
            para_lines.append(cand)
            i += 1
        blocks.append(
            _MarkdownBlock(kind="paragraph", lines=tuple(para_lines), sep_before=sep)
        )

    return blocks


# 渲染引用块单行内容（剥离额外嵌套 >，并支持引用内标题、列表、分割线与行内语法，杜绝嵌套 <blockquote>）
def _render_quote_inner_line(raw_line: str) -> str:
    clean = raw_line
    while True:
        nested = _QUOTE_RE.match(clean)
        if nested is None:
            break
        clean = nested.group(1)
    if not clean.strip():
        return ""
    if _HR_RE.match(clean) is not None:
        return _HR_LINE
    if _HEADING_RE.match(clean) is not None:
        return _render_heading_line(clean)
    if _UL_RE.match(clean) is not None or _OL_RE.match(clean) is not None:
        return _render_list_line(clean)
    return _render_inline(clean)


# 判断 3+ 列表的第 0 列是否为序号/排名列（表头命中排名词集，或全部数据行第 0 列均为纯数字序号）
def _is_rank_column(headers: tuple[str, ...], rows: tuple[tuple[str, ...], ...]) -> bool:
    header0 = headers[0].strip().strip("*_").strip().lower() if headers else ""
    if header0 in _RANK_HEADERS:
        return True
    if not rows:
        return False
    return all(
        _RANK_CELL_RE.fullmatch(row[0].strip().strip("*_").strip()) is not None
        for row in rows
    )


# 将 Markdown 表格转换为按条目拆分的可读卡片列表，返回 (卡片 HTML 列表, 条目间分隔符)
def _render_table_cards(
    headers: tuple[str, ...],
    rows: tuple[tuple[str, ...], ...],
) -> tuple[list[str], str]:
    num_cols = len(headers)
    if not rows:
        rendered_headers = [_wrap_bold(_render_inline(h)) for h in headers if h.strip()]
        return ([" | ".join(rendered_headers)] if rendered_headers else []), "\n"

    if num_cols == 1:
        items = [f"• {_render_inline(row[0])}" for row in rows if row and row[0].strip()]
        return items, "\n"

    if num_cols == 2:
        items_2: list[str] = []
        for row in rows:
            c0 = row[0].strip() if len(row) > 0 else ""
            c1 = row[1].strip() if len(row) > 1 else ""
            if not c0 and not c1:
                continue
            c0_html = _wrap_bold(_render_inline(c0)) if c0 else ""
            c1_html = _render_inline(c1) if c1 else ""
            if c0_html and c1_html:
                items_2.append(f"• {c0_html}：{c1_html}")
            elif c0_html:
                items_2.append(f"• {c0_html}")
            else:
                items_2.append(f"• {c1_html}")
        return items_2, "\n"

    is_rank = _is_rank_column(headers, rows)
    header_htmls = [_render_inline(h.strip()) if h.strip() else "" for h in headers]
    cards: list[str] = []

    for row in rows:
        card_lines: list[str] = []
        if is_rank:
            raw_rank = row[0].strip() if len(row) > 0 else ""
            raw_title = row[1].strip() if len(row) > 1 else ""
            rank_norm = _BOLD_TAG_RE.sub("", _render_inline(raw_rank)).rstrip(".)").strip()
            title_html = _render_inline(raw_title) if raw_title else ""
            if rank_norm and title_html:
                card_lines.append(_wrap_bold(f"{rank_norm}. {title_html}"))
            elif title_html:
                card_lines.append(_wrap_bold(title_html))
            elif rank_norm:
                card_lines.append(_wrap_bold(rank_norm))
            start_col = 2
        else:
            raw_head = row[0].strip() if len(row) > 0 else ""
            if raw_head:
                card_lines.append(_wrap_bold(_render_inline(raw_head)))
            start_col = 1

        for col_idx in range(start_col, len(row)):
            raw_cell = row[col_idx].strip()
            if not raw_cell:
                continue
            cell_html = _render_inline(raw_cell)
            hdr_html = header_htmls[col_idx] if col_idx < len(header_htmls) else ""
            if hdr_html:
                card_lines.append(f"• {hdr_html}：{cell_html}")
            else:
                card_lines.append(f"• {cell_html}")

        if card_lines:
            cards.append("\n".join(card_lines))

    return cards, "\n\n"


# 渲染单个 Markdown 逻辑块为合法 Telegram HTML 字符串
def _render_block_html(block: _MarkdownBlock) -> str:
    if block.kind == "code":
        code_body = html.escape("\n".join(block.lines), quote=False)
        if block.lang:
            return f'<pre><code class="language-{block.lang}">{code_body}</code></pre>'
        return f"<pre><code>{code_body}</code></pre>"
    if block.kind == "table":
        cards, joiner = _render_table_cards(block.headers, block.rows)
        return joiner.join(cards)
    if block.kind == "hr":
        return _HR_LINE
    if block.kind == "heading":
        return _render_heading_line(block.lines[0])
    if block.kind == "quote":
        rendered_lines = [_render_quote_inner_line(line) for line in block.lines]
        inner = "\n".join(rendered_lines).strip("\n")
        return f"<blockquote>{inner}</blockquote>" if inner else ""
    if block.kind == "list":
        return "\n".join(_render_list_line(line) for line in block.lines)
    return "\n".join(_render_inline(line) for line in block.lines)


# 将 Markdown 全文转换为严格闭合且仅含 Telegram 支持标签子集的 HTML 文本
def markdown_to_telegram_html(text: str) -> str:
    if not text or not text.strip():
        return ""
    blocks = _parse_markdown_blocks(text)
    out: list[str] = []
    for block in blocks:
        rendered = _render_block_html(block)
        if not rendered:
            continue
        if out:
            out.append(block.sep_before or "\n")
        out.append(rendered)
    return "".join(out)


# 清理 HTML 切分边界可能残留的空标签对（如 <b></b>），保持分块整洁合法
def _strip_empty_tags(fragment: str) -> str:
    prev = fragment
    while True:
        cleaned = _EMPTY_TAG_PAIR_RE.sub("", prev)
        if cleaned == prev:
            return cleaned
        prev = cleaned


# 将超长单行合法 Telegram HTML 按 max_len 安全切分，自动闭合与重开活动标签且绝不腰斩标签或 HTML 实体
def _split_html_atom(html_text: str, max_len: int) -> list[tuple[str, str]]:
    if not html_text:
        return []
    plain_full = _html_to_plain(html_text)
    if len(html_text) <= max_len and len(plain_full) <= max_len:
        return [(html_text, plain_full)]

    tokens = _HTML_TOKEN_RE.findall(html_text)
    chunks: list[tuple[str, str]] = []
    stack: list[tuple[str, str]] = []
    buf: list[str] = []
    buf_len = 0

    # 生成当前活跃标签栈对应的闭合尾串
    def _close_suffix() -> str:
        return "".join(f"</{name}>" for name, _ in reversed(stack))

    # 生成当前活跃标签栈对应的重开头串
    def _reopen_prefix() -> str:
        return "".join(open_tag for _, open_tag in stack)

    # 切出当前已累积缓冲并补齐闭合标签，随后用重开标签初始化下一块
    def _flush() -> None:
        nonlocal buf, buf_len
        if not buf:
            return
        piece = _strip_empty_tags("".join(buf) + _close_suffix())
        if piece:
            piece_plain = _html_to_plain(piece)
            chunks.append((piece, piece_plain))
        reopen = _reopen_prefix()
        buf = [reopen] if reopen else []
        buf_len = len(reopen)

    for tok in tokens:
        if tok.startswith("</"):
            close_m = _CLOSE_TAG_NAME_RE.match(tok)
            if close_m is not None:
                # 闭合标签长度已被当前 _close_suffix() 计入预算，直接落入缓冲并出栈不会增加总长
                buf.append(tok)
                buf_len += len(tok)
                if stack and stack[-1][0] == close_m.group(1):
                    stack.pop()
                continue

        if tok.startswith("<") and not tok.startswith("</"):
            open_m = _OPEN_TAG_NAME_RE.match(tok)
            if open_m is not None:
                tag_name = open_m.group(1)
                close_len = len(f"</{tag_name}>")
                needed = len(tok) + close_len + len(_close_suffix())
                # 极端小 max_len 或超长 href 导致重开前缀+当前开闭标签已占满限额时，退化为安全转义纯文本硬切
                if len(_reopen_prefix()) + needed >= max_len:
                    return _split_escaped_plain(plain_full, max_len)
                if buf and buf_len + needed >= max_len:
                    _flush()
                buf.append(tok)
                buf_len += len(tok)
                stack.append((tag_name, tok))
                continue

        close_len = len(_close_suffix())
        if buf_len + len(tok) + close_len > max_len:
            if not buf or (len(buf) == 1 and buf_len == len(_reopen_prefix())):
                # 当前活跃标签头尾已占满限额，改按转义纯文本安全切分保底不超限
                return _split_escaped_plain(plain_full, max_len)
            _flush()
            if buf_len + len(tok) + len(_close_suffix()) > max_len:
                return _split_escaped_plain(plain_full, max_len)
        buf.append(tok)
        buf_len += len(tok)

    _flush()
    return chunks


# 将纯文本逐字符做 HTML 转义并按 max_len 硬切，保证绝不劈断实体且双形态均 <= max_len
def _split_escaped_plain(plain_text: str, max_len: int) -> list[tuple[str, str]]:
    chunks: list[tuple[str, str]] = []
    html_buf: list[str] = []
    plain_buf: list[str] = []
    html_len = 0
    for ch in plain_text:
        esc = html.escape(ch, quote=False)
        if html_buf and html_len + len(esc) > max_len:
            chunks.append(("".join(html_buf), "".join(plain_buf)))
            html_buf = []
            plain_buf = []
            html_len = 0
        if len(esc) > max_len:
            # 极罕见 max_len < 5 兜底，仅确保不无限循环
            chunks.append((ch[:max_len], ch[:max_len]))
            continue
        html_buf.append(esc)
        plain_buf.append(ch)
        html_len += len(esc)
    if html_buf:
        chunks.append(("".join(html_buf), "".join(plain_buf)))
    return chunks


# 将超大围栏代码块按行（超长单行按转义后长度硬切）拆分为多个各自闭合的 <pre><code> 块
def _split_code_block(block: _MarkdownBlock, max_len: int) -> list[tuple[str, str]]:
    open_tag = f'<pre><code class="language-{block.lang}">' if block.lang else "<pre><code>"
    close_tag = "</code></pre>"
    if len(open_tag) + len(close_tag) >= max_len:
        open_tag = "<pre><code>"
    if len(open_tag) + len(close_tag) >= max_len:
        return _split_escaped_plain("\n".join(block.lines), max_len)

    budget = max_len - len(open_tag) - len(close_tag)
    chunks: list[tuple[str, str]] = []
    cur_esc: list[str] = []
    cur_raw: list[str] = []
    cur_esc_len = 0

    # 提交当前已打包的代码行片段
    def _emit_current() -> None:
        nonlocal cur_esc, cur_raw, cur_esc_len
        if not cur_esc:
            return
        chunks.append((f"{open_tag}{''.join(cur_esc)}{close_tag}", "".join(cur_raw)))
        cur_esc = []
        cur_raw = []
        cur_esc_len = 0

    # 按字符硬切单条超长代码行，避免切断 HTML 转义实体
    def _append_oversized_line(raw_line: str) -> None:
        _emit_current()
        for esc_sub, raw_sub in _split_escaped_plain(raw_line, budget):
            chunks.append((f"{open_tag}{esc_sub}{close_tag}", raw_sub))

    if not block.lines:
        return [(f"{open_tag}{close_tag}", "")]

    for line in block.lines:
        esc_line = html.escape(line, quote=False)
        if len(esc_line) > budget:
            _append_oversized_line(line)
            continue
        sep_len = 1 if cur_esc else 0
        if cur_esc and cur_esc_len + sep_len + len(esc_line) > budget:
            _emit_current()
            sep_len = 0
        if sep_len:
            cur_esc.append("\n")
            cur_raw.append("\n")
            cur_esc_len += 1
        cur_esc.append(esc_line)
        cur_raw.append(line)
        cur_esc_len += len(esc_line)

    _emit_current()
    return chunks


# 将超大引用块按行安全切分，使每一块都包裹在独立闭合的 <blockquote>...</blockquote> 内
def _split_quote_block(block: _MarkdownBlock, max_len: int) -> list[tuple[str, str]]:
    open_tag = "<blockquote>"
    close_tag = "</blockquote>"
    if len(open_tag) + len(close_tag) >= max_len:
        inner_html = "\n".join(_render_quote_inner_line(line) for line in block.lines).strip("\n")
        return _split_html_atom(inner_html, max_len)

    budget = max_len - len(open_tag) - len(close_tag)
    atom_lines: list[tuple[str, str]] = []
    for raw_line in block.lines:
        rendered = _render_quote_inner_line(raw_line)
        plain_line = f"> {raw_line}" if raw_line else ">"
        if len(rendered) <= budget and len(plain_line) <= max_len:
            atom_lines.append((rendered, plain_line))
        else:
            for sub_html, sub_plain in _split_html_atom(rendered, budget):
                prefixed_plain = f"> {sub_plain}" if len(sub_plain) + 2 <= max_len else sub_plain
                atom_lines.append((sub_html, prefixed_plain))

    packed = _pack_pairs(atom_lines, sep="\n", max_html_len=budget, max_plain_len=max_len)
    result: list[tuple[str, str]] = []
    for html_body, plain_body in packed:
        stripped = html_body.strip("\n")
        if stripped:
            result.append((f"{open_tag}{stripped}{close_tag}", plain_body))
    return result


# 将任意原子 (html, plain) 条目列表按双形态长度上限贪心装箱
def _pack_pairs(
    items: list[tuple[str, str]],
    *,
    sep: str,
    max_html_len: int,
    max_plain_len: int,
) -> list[tuple[str, str]]:
    packed: list[tuple[str, str]] = []
    cur_h = ""
    cur_p = ""
    for item_h, item_p in items:
        if not item_h and not item_p:
            continue
        if not cur_h:
            cur_h = item_h
            cur_p = item_p
            continue
        cand_h = f"{cur_h}{sep}{item_h}"
        cand_p = f"{cur_p}{sep}{item_p}"
        if len(cand_h) <= max_html_len and len(cand_p) <= max_plain_len:
            cur_h = cand_h
            cur_p = cand_p
        else:
            packed.append((cur_h, cur_p))
            cur_h = item_h
            cur_p = item_p
    if cur_h or cur_p:
        packed.append((cur_h, cur_p))
    return packed


# 将单个 Markdown 块渲染为一组满足 len(html)<=max_len 且 len(plain)<=max_len 的安全子块
def _block_to_safe_pieces(block: _MarkdownBlock, max_len: int) -> list[tuple[str, str, str]]:
    full_html = _render_block_html(block)
    if not full_html:
        return []
    full_plain = "\n".join(block.lines)
    if len(full_html) <= max_len and len(full_plain) <= max_len:
        return [(block.sep_before, full_html, full_plain)]

    if block.kind == "code":
        pieces = _split_code_block(block, max_len)
        return [
            (block.sep_before if idx == 0 else "\n", h, p)
            for idx, (h, p) in enumerate(pieces)
        ]

    if block.kind == "quote":
        pieces = _split_quote_block(block, max_len)
        return [
            (block.sep_before if idx == 0 else "\n", h, p)
            for idx, (h, p) in enumerate(pieces)
        ]

    if block.kind == "table":
        cards, joiner = _render_table_cards(block.headers, block.rows)
        card_atoms: list[tuple[str, str]] = []
        for card in cards:
            card_plain = _html_to_plain(card)
            if len(card) <= max_len and len(card_plain) <= max_len:
                card_atoms.append((card, card_plain))
            else:
                line_atoms: list[tuple[str, str]] = []
                for card_line in card.split("\n"):
                    line_atoms.extend(_split_html_atom(card_line, max_len))
                card_atoms.extend(
                    _pack_pairs(
                        line_atoms,
                        sep="\n",
                        max_html_len=max_len,
                        max_plain_len=max_len,
                    )
                )
        packed_cards = _pack_pairs(
            card_atoms,
            sep=joiner,
            max_html_len=max_len,
            max_plain_len=max_len,
        )
        return [
            (block.sep_before if idx == 0 else joiner, h, p)
            for idx, (h, p) in enumerate(packed_cards)
        ]

    # 列表、段落、标题等按行拆分并对超长单行执行标签感知切分
    line_pairs: list[tuple[str, str]] = []
    for raw_line in block.lines:
        if block.kind == "list":
            rendered = _render_list_line(raw_line)
        elif block.kind == "heading":
            rendered = _render_heading_line(raw_line)
        elif block.kind == "hr":
            rendered = _HR_LINE
        else:
            rendered = _render_inline(raw_line)
        if len(rendered) <= max_len and len(raw_line) <= max_len:
            line_pairs.append((rendered, raw_line))
        else:
            line_pairs.extend(_split_html_atom(rendered, max_len))

    packed_lines = _pack_pairs(
        line_pairs,
        sep="\n",
        max_html_len=max_len,
        max_plain_len=max_len,
    )
    return [
        (block.sep_before if idx == 0 else "\n", h, p)
        for idx, (h, p) in enumerate(packed_lines)
    ]


# 将 Markdown 正文按逻辑块渲染并贪心装箱为 <= max_len 的 (html_chunk, plain_chunk) 序列，并在末尾智能附带可选脚注
def render_telegram_html_chunks(
    markdown_text: str,
    *,
    max_len: int = TELEGRAM_MAX_MESSAGE_LEN,
    footer_html: str = "",
    footer_plain: str = "",
) -> list[tuple[str, str]]:
    limit = require_positive_int(max_len, "max_len")
    if not markdown_text or not markdown_text.strip():
        return []

    blocks = _parse_markdown_blocks(markdown_text)
    pieces: list[tuple[str, str, str]] = []
    for block in blocks:
        pieces.extend(_block_to_safe_pieces(block, limit))

    chunks: list[tuple[str, str]] = []
    cur_html = ""
    cur_plain = ""
    for sep, piece_html, piece_plain in pieces:
        if not piece_html:
            continue
        if not cur_html:
            cur_html = piece_html
            cur_plain = piece_plain
            continue
        joiner = sep or "\n"
        cand_html = f"{cur_html}{joiner}{piece_html}"
        cand_plain = f"{cur_plain}{joiner}{piece_plain}"
        if len(cand_html) <= limit and len(cand_plain) <= limit:
            cur_html = cand_html
            cur_plain = cand_plain
        else:
            chunks.append((cur_html, cur_plain))
            cur_html = piece_html
            cur_plain = piece_plain
    if cur_html:
        chunks.append((cur_html, cur_plain))

    if not chunks:
        # 极端退化输入（如孤立 ">" 或空表头）渲染全空时仍回退转义原文，绝不静默吞掉非空回复
        chunks = _split_escaped_plain(markdown_text.strip(), limit)
    if not chunks:
        return []

    clean_fh = footer_html.strip()
    clean_fp = footer_plain.strip()
    if not clean_fh and not clean_fp:
        return chunks
    if clean_fh and not clean_fp:
        clean_fp = _html_to_plain(clean_fh)
    elif clean_fp and not clean_fh:
        clean_fh = html.escape(clean_fp, quote=False)

    last_html, last_plain = chunks[-1]
    cand_last_html = f"{last_html}\n\n{clean_fh}"
    cand_last_plain = f"{last_plain}\n\n{clean_fp}"
    if len(cand_last_html) <= limit and len(cand_last_plain) <= limit:
        chunks[-1] = (cand_last_html, cand_last_plain)
    elif len(clean_fh) <= limit and len(clean_fp) <= limit:
        chunks.append((clean_fh, clean_fp))
    else:
        chunks.extend(_split_html_atom(clean_fh, limit))
    return chunks


# 严格解析可选非负整数计数（缺省/None 返回 0；遇到 bool、负数、非整数返回 None 标识非法）
def _parse_optional_non_negative_int(raw: object) -> int | None:
    if raw is None:
        return 0
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        return None
    return raw


# 严格解析可选非负有限浮点数命中率并夹紧至 [0.0, 1.0]（拒绝 bool、NaN、Inf 与负数）
def _parse_optional_hit_rate(raw: object) -> float | None:
    if raw is None or isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    val = float(raw)
    if not math.isfinite(val) or val < 0.0:
        return None
    return min(1.0, val)


# 将单轮对话缓存摘要格式化为精简单行 Token 消耗与缓存命中率脚注，返回 (html_footer, plain_footer)
def format_turn_usage_footer(cache: Mapping[str, object] | None) -> tuple[str, str]:
    if not isinstance(cache, Mapping):
        return "", ""

    prompt_tokens = _parse_optional_non_negative_int(cache.get("prompt_tokens"))
    completion_tokens = _parse_optional_non_negative_int(cache.get("completion_tokens"))
    if prompt_tokens is None or completion_tokens is None:
        return "", ""
    if prompt_tokens <= 0 and completion_tokens <= 0:
        return "", ""

    raw_calls = cache.get("llm_calls")
    llm_calls = (
        raw_calls
        if isinstance(raw_calls, int) and not isinstance(raw_calls, bool) and raw_calls > 0
        else 0
    )
    calls_part = f" · {llm_calls}次" if llm_calls > 1 else ""

    if prompt_tokens > 0:
        total = prompt_tokens + completion_tokens
        hit_rate = _parse_optional_hit_rate(cache.get("server_cache_hit_rate"))
        if hit_rate is None and "cached_tokens" in cache and cache.get("cached_tokens") is not None:
            cached_tokens = _parse_optional_non_negative_int(cache.get("cached_tokens"))
            if cached_tokens is not None:
                hit_rate = min(cached_tokens, prompt_tokens) / prompt_tokens
        hit_str = f"{hit_rate * 100:.1f}%" if hit_rate is not None else "N/A"
        plain_line = (
            f"⚡ {total:,} tok（入 {prompt_tokens:,} / 出 {completion_tokens:,}{calls_part}）"
            f"· 缓存 {hit_str}"
        )
    else:
        plain_line = f"⚡ {completion_tokens:,} tok（出 {completion_tokens:,}{calls_part}）"

    html_line = f"<i>{html.escape(plain_line, quote=False)}</i>"
    return html_line, plain_line
