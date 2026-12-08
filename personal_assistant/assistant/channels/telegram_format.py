"""Telegram 富文本排版渲染模块：Markdown -> Telegram HTML、UTF-16 块级安全分块与单轮 Token/缓存脚注格式化。"""
from __future__ import annotations

import html
from html.parser import HTMLParser
import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from personal_assistant.shared.primitives import require_positive_int

TELEGRAM_MAX_MESSAGE_LEN = 4096
MIN_TELEGRAM_CHUNK_LEN = 5
TELEGRAM_ALLOWED_TAGS: frozenset[str] = frozenset({"b", "i", "s", "code", "pre", "a", "blockquote"})
_HR_LINE = "────────"
_ALLOWED_URL_SCHEMES: tuple[str, ...] = ("http://", "https://", "tg://", "mailto:")
_FORBIDDEN_URL_CHARS: frozenset[str] = frozenset({'"', "'", "<", ">", "`", "\\"})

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

_INLINE_CODE_PAT = r"(?<!`)(`+)(?!`)(.+?)(?<!`)\1(?!`)"
_INLINE_CODE_RE = re.compile(_INLINE_CODE_PAT)
_TABLE_TOKEN_RE = re.compile(rf"\\\||{_INLINE_CODE_PAT}|\|")
_LINK_TITLE_CLOSE_RE = re.compile(r"""[ \t]*(?:(?:"(?:\\.|[^"\n])*"|'(?:\\.|[^'\n])*')[ \t]*)?\)""")
_TAG_STRIP_RE = re.compile(r"</?(?:b|i|s|code|pre|a|blockquote)(?:\s+[^<>]*?)?>")
_BOLD_TAG_RE = re.compile(r"</?b>")
_ANCHOR_RE = re.compile(r'<a href="([^"]*)">(.*?)</a>', re.DOTALL)
_EMPTY_TAG_PAIR_RE = re.compile(r"<([a-z]+)(?:\s+[^<>]*?)?></\1>")
_HTML_TOKEN_RE = re.compile(
    r"</?(?:b|i|s|code|pre|a|blockquote)(?:\s+[^<>]*?)?>|&(?:[A-Za-z]+|#\d+|#x[0-9A-Fa-f]+);|[^<&]+|.",
    re.DOTALL,
)
_OPEN_TAG_NAME_RE = re.compile(r"^<([a-z]+)(?:\s|>)", re.ASCII)
_CLOSE_TAG_NAME_RE = re.compile(r"^</([a-z]+)>$", re.ASCII)

# 行内样式规则表：*** 禁止跨 * 防吞噬独立样式，** 允许内嵌 *斜体* 且用占位符封印杜绝标签交叉
_DOUBLE_UNDER_RE = re.compile(r"(?<![A-Za-z0-9_])__(?!_)(?!\s)(.+?)(?<!\s)__(?![A-Za-z0-9_])")
_EMPHASIS_RULES: tuple[tuple[str, str, re.Pattern[str], str, str, frozenset[str]], ...] = (
    ("triple", "***", re.compile(r"(?<!\*)\*\*\*(?!\s)([^*\n]+?)(?<!\s)\*\*\*(?!\*)"), "<b><i>", "</i></b>", frozenset({"bold", "italic"})),
    ("bold", "**", re.compile(r"(?<!\*)\*\*(?!\s)(?!\*\*)(.+?)(?<!\s)\*\*(?!\*)"), "<b>", "</b>", frozenset({"bold"})),
    ("strike", "~~", re.compile(r"(?<!~)~~(?!\s)(?!~)(.+?)(?<!\s)~~(?!~)"), "<s>", "</s>", frozenset({"strike"})),
    ("italic", "*", re.compile(r"(?<!\*)\*(?!\s)(?!\*)([^*\n]+?)(?<!\s)\*(?!\*)"), "<i>", "</i>", frozenset({"italic"})),
    ("italic", "_", re.compile(r"(?<![A-Za-z0-9_])_(?!_)(?!\s)(.+?)(?<!\s)(?<!_)_(?![A-Za-z0-9_])"), "<i>", "</i>", frozenset({"italic"})),
)

# 保护常见 Python 双下划线魔术名不被 __粗体__ 误吞，同时保留常规 __粗体__/__bold__ 渲染
_PYTHON_DUNDER_NAMES: frozenset[str] = frozenset(
    "abs add aenter aexit aiter all and anext annotations await bases bool bytes call class "
    "contains del delattr delitem dict dir doc enter eq exit file floordiv format future ge "
    "getattr getattribute getitem gt hash init iter le len lt main mod module mro mul name ne "
    "new next or package path post_init pow qualname repr setattr setitem slots spec str sub "
    "subclasses truediv version wrapped xor".split()
)

__all__ = [
    "MIN_TELEGRAM_CHUNK_LEN", "TELEGRAM_ALLOWED_TAGS", "TELEGRAM_MAX_MESSAGE_LEN",
    "TelegramHTMLValidator", "format_turn_usage_footer", "markdown_to_telegram_html",
    "render_telegram_html_chunks", "split_plain_utf16", "strip_telegram_html_to_plain",
    "utf16_len", "validate_telegram_chunks",
]


# 单个已解析 Markdown 逻辑块（保留块间自然分隔符与原始行供纯文本兜底）
@dataclass(frozen=True, slots=True)
class _MarkdownBlock:
    kind: str
    lines: tuple[str, ...]
    sep_before: str = ""
    lang: str = ""
    headers: tuple[str, ...] = ()
    rows: tuple[tuple[str, ...], ...] = ()


# 计算字符串占用的 UTF-16 码元数（与 Telegram Bot API 4096 限制口径严格一致）
def utf16_len(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


# 剥离本模块白名单 HTML 标签并反转义实体，返回严格不长于原 HTML 的纯文本
def strip_telegram_html_to_plain(html_text: str) -> str:
    return html.unescape(_TAG_STRIP_RE.sub("", html_text))


# 按用户感知字素簇拆分文本（保护 ZWJ 复合 emoji、变体选择符、肤色修饰符、组合音标与国旗对不被腰斩）
def _iter_grapheme_clusters(text: str) -> list[str]:
    clusters: list[str] = []
    i, n = 0, len(text)
    while i < n:
        start, cp = i, ord(text[i])
        i += 1
        if 0x1F1E6 <= cp <= 0x1F1FF and i < n and 0x1F1E6 <= ord(text[i]) <= 0x1F1FF:
            i += 1
        while i < n:
            ch = text[i]
            if ch == "\u200d":
                i = min(n, i + 2)
            elif ch in {"\ufe0e", "\ufe0f"} or 0x1F3FB <= ord(ch) <= 0x1F3FF or unicodedata.combining(ch):
                i += 1
            else:
                break
        clusters.append(text[start:i])
    return clusters


# 单次渲染防撞占位符表：动态挑选输入中不存在的起止哨兵，阻断伪造、哨兵泄露与标签交叉
class _PlaceholderStore:
    # 基于原始文本动态分配私用区起止哨兵（耗尽时回退递增令牌）
    def __init__(self, source: str) -> None:
        self._open = next((chr(c) for c in range(0xE000, 0xF000) if chr(c) not in source), "")
        if not self._open:
            self._open = next(f"\ue000TGPHA{i}" for i in range(len(source) + 1) if f"\ue000TGPHA{i}" not in source)
        self._close = next((chr(c) for c in range(0xF000, 0xF900) if chr(c) not in source), "")
        if not self._close:
            self._close = next(f"\ue001TGPHZ{i}" for i in range(len(source) + 1) if f"\ue001TGPHZ{i}" not in source)
        self._items: list[str] = []
        self._pattern = re.compile(re.escape(self._open) + r"(\d+)" + re.escape(self._close))

    # 存储最终态 HTML 片段并返回占位符令牌
    def store(self, html_fragment: str) -> str:
        self._items.append(html_fragment)
        return f"{self._open}{len(self._items) - 1}{self._close}"

    # 单遍无回扫还原文本中的全部占位符
    def restore(self, text: str) -> str:
        return self._pattern.sub(lambda m: self._items[int(m.group(1))], text) if (self._items and self._open in text) else text


# 校验链接 URL 是否属于严格协议白名单且不含哨兵、空白、控制符或未编码非法字符
def _is_safe_url(raw_url: str, store: _PlaceholderStore) -> bool:
    if not raw_url or store._open in raw_url or store._close in raw_url:
        return False
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F or ch in _FORBIDDEN_URL_CHARS for ch in raw_url):
        return False
    lower = raw_url.lower()
    for scheme in _ALLOWED_URL_SCHEMES:
        if lower.startswith(scheme):
            rest = raw_url[len(scheme) :]
            if not rest:
                return False
            return bool(rest.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]) if scheme in {"http://", "https://"} else True
    return False


# 解析 `[label](url)` 括号内 URL（支持平衡圆括号、\( \) 反转义、尖括号与可选标题）
def _parse_link_destination(text: str, open_paren_idx: int) -> tuple[str, int] | None:
    n = len(text)
    pos = open_paren_idx + 1
    while pos < n and text[pos] in {" ", "\t"}:
        pos += 1
    if pos >= n:
        return None
    if text[pos] == "<":
        end_ang = text.find(">", pos + 1)
        tail = _LINK_TITLE_CLOSE_RE.match(text, end_ang + 1) if (end_ang != -1 and "\n" not in text[pos:end_ang]) else None
        return (text[pos + 1 : end_ang].strip(), tail.end()) if tail is not None else None
    chars, depth = [], 0
    while pos < n and text[pos] != "\n":
        ch = text[pos]
        if ch == "\\" and pos + 1 < n and text[pos + 1] in {"(", ")"}:
            chars.append(text[pos + 1])
            pos += 2
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            if depth == 0:
                return "".join(chars).strip(), pos + 1
            depth -= 1
        elif ch in {" ", "\t"} and depth == 0:
            tail = _LINK_TITLE_CLOSE_RE.match(text, pos)
            return ("".join(chars).strip(), tail.end()) if tail is not None else None
        chars.append(ch)
        pos += 1
    return None


# 查找 `[label]` 闭合右方括号：支持非链接嵌套方括号，遇内嵌链接 `](` 则放弃外层防嵌套 <a>
def _find_label_close(text: str, open_idx: int) -> int:
    depth, pos, n = 1, open_idx + 1, len(text)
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
            if pos + 1 < n and text[pos + 1] == "(":
                return -1
            depth -= 1
        pos += 1
    return -1


# 对不含链接的文本执行 HTML 转义与递归封印行内样式，结构上杜绝交叉 HTML 标签
def _apply_emphasis_and_escape(
    text: str,
    store: _PlaceholderStore,
    *,
    already_escaped: bool = False,
    disabled: frozenset[str] = frozenset(),
) -> str:
    work = text if already_escaped else html.escape(text, quote=False)

    # 递归渲染样式内部并立即封印为占位符，阻断后续正则跨标签匹配
    def _seal(inner: str, open_tag: str, close_tag: str, extra: frozenset[str]) -> str:
        rendered = _apply_emphasis_and_escape(inner, store, already_escaped=True, disabled=disabled | extra)
        return store.store(f"{open_tag}{store.restore(rendered)}{close_tag}")

    for flag, trigger, pattern, open_tag, close_tag, extra in _EMPHASIS_RULES:
        if (flag == "triple" and ("bold" in disabled or "italic" in disabled)) or (flag != "triple" and flag in disabled):
            continue
        if trigger in work:
            work = pattern.sub(lambda m, o=open_tag, c=close_tag, e=extra: _seal(m.group(1), o, c, e), work)
        if flag == "bold" and "__" in work:
            # 跳过常见 Python 双下划线魔术名与紧跟左括号的方法调用，保留普通 __粗体__
            def _sub_under(match: re.Match[str]) -> str:
                inner = match.group(1)
                if inner in _PYTHON_DUNDER_NAMES or (match.end() < len(work) and work[match.end()] == "("):
                    return match.group(0)
                return _seal(inner, "<b>", "</b>", frozenset({"bold"}))

            work = _DOUBLE_UNDER_RE.sub(_sub_under, work)
    return work


# 提取 `[label](url)` 与 `![alt](url)`（拒绝非白名单或含哨兵 URL 并还原内部代码，绝不泄露哨兵）
def _extract_links(text: str, store: _PlaceholderStore) -> str:
    if "[" not in text or "](" not in text:
        return text
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        is_img = text[i] == "!" and i + 1 < n and text[i + 1] == "["
        if not is_img and text[i] != "[":
            out.append(text[i])
            i += 1
            continue
        b_start = i + 1 if is_img else i
        b_end = _find_label_close(text, b_start)
        dest = _parse_link_destination(text, b_end + 1) if (b_end != -1 and b_end + 1 < n and text[b_end + 1] == "(") else None
        if dest is None:
            out.append(text[i])
            i += 1
            continue
        raw_url, next_idx = dest
        if not _is_safe_url(raw_url, store):
            out.append(store.store(store.restore(html.escape(text[i:next_idx], quote=False))))
            i = next_idx
            continue
        raw_label = text[b_start + 1 : b_end]
        label_html = (
            store.restore(_apply_emphasis_and_escape(raw_label, store))
            if raw_label.strip()
            else html.escape(raw_url, quote=False)
        )
        out.append(store.store(f'<a href="{html.escape(raw_url, quote=True)}">{label_html}</a>'))
        i = next_idx
    return "".join(out)


# 执行五步防撞占位符行内渲染管线：行内代码 -> 链接/图片 -> HTML 转义 -> 行内样式 -> 还原占位符
def _render_inline(text: str) -> str:
    if not text:
        return ""
    store = _PlaceholderStore(text)
    if "`" in text:
        # 提取单/双/多反引号行内代码片段为 <code> 占位符（遵循 CommonMark 首尾单空格剥离）
        def _sub_code(match: re.Match[str]) -> str:
            body = match.group(2)
            if len(body) >= 2 and body.startswith(" ") and body.endswith(" ") and body.strip(" "):
                body = body[1:-1]
            return store.store(f"<code>{html.escape(body, quote=False)}</code>")

        text = _INLINE_CODE_RE.sub(_sub_code, text)
    return store.restore(_apply_emphasis_and_escape(_extract_links(text, store), store))


# 安全包裹单层 <b>...</b>，剥离内部冗余 <b>/</b> 防止双层嵌套
def _wrap_bold(rendered_html: str) -> str:
    cleaned = _BOLD_TAG_RE.sub("", rendered_html)
    return f"<b>{cleaned}</b>" if cleaned else ""


# 判定单行是否为合法围栏代码块起点（反引号围栏 info 不得含反引号），返回 (围栏串, info)
def _match_fence_open(line: str) -> tuple[str, str] | None:
    match = _FENCE_OPEN_RE.match(line)
    if match is None or (match.group(1)[0] == "`" and "`" in match.group(2)):
        return None
    return match.group(1), match.group(2)


# 单源表格行扫描器：复用行内代码正则拆分单元格并报告是否含未转义竖线（支持 \| 与 `a|b`）
def _scan_table_row(line: str) -> tuple[list[str], bool]:
    stripped = line.strip()
    if not stripped:
        return [], False
    cells: list[str] = []
    buf: list[str] = []
    last, n = 0, len(stripped)
    has_pipe = ended_with_pipe = False
    for m in _TABLE_TOKEN_RE.finditer(stripped):
        if m.start() > last:
            buf.append(stripped[last : m.start()])
        tok = m.group(0)
        if tok == r"\|":
            buf.append("|")
        elif tok == "|":
            has_pipe = True
            if not (m.start() == 0 and not buf and not cells):
                ended_with_pipe = m.end() == n
                cells.append("".join(buf).strip())
                buf.clear()
        else:
            buf.append(tok)
        last = m.end()
    if last < n:
        buf.append(stripped[last:])
    if buf or not ended_with_pipe:
        cells.append("".join(buf).strip())
    return cells, has_pipe


# 判定相邻两行是否构成合法 Markdown 表格头（列数一致且分隔行全列匹配 :?-{1,}:?）
def _try_parse_table_header(header_line: str, sep_line: str) -> tuple[str, ...] | None:
    h_cells, h_pipe = _scan_table_row(header_line)
    s_cells, s_pipe = _scan_table_row(sep_line)
    if not h_pipe or not s_pipe or not h_cells or len(h_cells) != len(s_cells):
        return None
    if len(s_cells) == 1 and not (header_line.strip().startswith("|") or header_line.strip().endswith("|")):
        return None
    return tuple(h_cells) if all(_TABLE_SEP_CELL_RE.fullmatch(c) for c in s_cells) else None


# 判定第 idx 行是否为独立块级语法起点（供段落与表格边界复用）
def _is_block_start(lines: list[str], idx: int, *, include_list: bool = True) -> bool:
    cand = lines[idx]
    if _match_fence_open(cand) or _HR_RE.match(cand) or _HEADING_RE.match(cand) or _QUOTE_RE.match(cand):
        return True
    if include_list and (_UL_RE.match(cand) or _OL_RE.match(cand)):
        return True
    return idx + 1 < len(lines) and _try_parse_table_header(cand, lines[idx + 1]) is not None


# 渲染单行列表项（支持顶层 •、缩进嵌套   ◦、复选框 ☑/☐ 与有序列表）
def _render_list_line(line: str) -> str:
    if (ul_m := _UL_RE.match(line)) is not None:
        indent, _, body = ul_m.groups()
        depth = len(indent.replace("\t", "  ")) // 2
        if (cb_m := _CHECKBOX_RE.match(body)) is not None:
            prefix = ("  " * depth) + ("☑" if cb_m.group(1).lower() == "x" else "☐")
            rendered = _render_inline(cb_m.group(2) or "")
            return f"{prefix} {rendered}" if rendered else prefix
        return f"{'• ' if depth == 0 else ('  ' * depth) + '◦ '}{_render_inline(body)}"
    if (ol_m := _OL_RE.match(line)) is not None:
        indent, num, body = ol_m.groups()
        return f"{'  ' * (len(indent.replace('\t', '  ')) // 2)}{num}. {_render_inline(body)}"
    return _render_inline(line)


# 渲染单行标题（剥离可选尾部 #+ 装饰并防双层 <b><b>）
def _render_heading_line(line: str) -> str:
    match = _HEADING_RE.match(line)
    if match is None:
        return _render_inline(line)
    cleaned = _TRAILING_HASH_RE.sub("", match.group(1).strip()).strip()
    return _wrap_bold(_render_inline(cleaned)) if (cleaned and set(cleaned) != {"#"}) else ""


# 将 Markdown 全文拆解为有序逻辑块序列，保留块间自然换行分隔
def _parse_markdown_blocks(markdown_text: str) -> list[_MarkdownBlock]:
    lines = markdown_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks: list[_MarkdownBlock] = []
    i, n, pending_blank = 0, len(lines), False

    # 消费并返回当前块与前块之间的自然分隔符
    def _sep() -> str:
        nonlocal pending_blank
        sep = "" if not blocks else ("\n\n" if pending_blank else "\n")
        pending_blank = False
        return sep

    while i < n:
        line = lines[i]
        if not line.strip():
            pending_blank = True
            i += 1
            continue
        if (fence := _match_fence_open(line)) is not None:
            seq, info = fence
            lang_tok = info.strip().split()[0] if info.strip() else ""
            close_re = re.compile(rf"^[ \t]{{0,3}}{re.escape(seq[0])}{{{len(seq)},}}[ \t]*$")
            code_lines: list[str] = []
            i += 1
            while i < n and not close_re.match(lines[i]):
                code_lines.append(lines[i])
                i += 1
            i = min(n, i + 1)
            blocks.append(_MarkdownBlock("code", tuple(code_lines), _sep(), lang=lang_tok if _CODE_LANG_RE.fullmatch(lang_tok) else ""))
        elif i + 1 < n and (headers := _try_parse_table_header(line, lines[i + 1])) is not None:
            raw_table, rows = [line, lines[i + 1]], []
            i += 2
            while i < n and lines[i].strip() and not _is_block_start(lines, i, include_list=False):
                cells, has_pipe = _scan_table_row(lines[i])
                if not has_pipe:
                    break
                if len(cells) < len(headers):
                    cells.extend([""] * (len(headers) - len(cells)))
                rows.append(tuple(cells))
                raw_table.append(lines[i])
                i += 1
            blocks.append(_MarkdownBlock("table", tuple(raw_table), _sep(), headers=headers, rows=tuple(rows)))
        elif _HR_RE.match(line):
            blocks.append(_MarkdownBlock("hr", (line,), _sep()))
            i += 1
        elif _HEADING_RE.match(line):
            blocks.append(_MarkdownBlock("heading", (line,), _sep()))
            i += 1
        elif _QUOTE_RE.match(line):
            q_lines: list[str] = []
            while i < n and (q_m := _QUOTE_RE.match(lines[i])) is not None:
                q_lines.append(q_m.group(1))
                i += 1
            blocks.append(_MarkdownBlock("quote", tuple(q_lines), _sep()))
        elif _UL_RE.match(line) or _OL_RE.match(line):
            l_lines: list[str] = []
            while i < n and lines[i].strip() and not _HR_RE.match(lines[i]) and (_UL_RE.match(lines[i]) or _OL_RE.match(lines[i])):
                l_lines.append(lines[i])
                i += 1
            blocks.append(_MarkdownBlock("list", tuple(l_lines), _sep()))
        else:
            p_lines: list[str] = []
            while i < n and lines[i].strip() and (not p_lines or not _is_block_start(lines, i)):
                p_lines.append(lines[i])
                i += 1
            blocks.append(_MarkdownBlock("paragraph", tuple(p_lines), _sep()))
    return blocks


# 渲染引用块内部行列表：剥离多余嵌套 >，引用内围栏代码块仅纯文本 HTML 转义（不解析行内 Markdown）
def _render_quote_inner_lines(lines: tuple[str, ...]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    fence_close_re: re.Pattern[str] | None = None
    for raw_line in lines:
        clean = raw_line
        while (nested := _QUOTE_RE.match(clean)) is not None:
            clean = nested.group(1)
        plain = f"> {clean}" if clean else ">"
        if fence_close_re is not None:
            if fence_close_re.match(clean):
                fence_close_re = None
            else:
                out.append((html.escape(clean, quote=False), plain))
            continue
        if (fence := _match_fence_open(clean)) is not None:
            seq = fence[0]
            fence_close_re = re.compile(rf"^[ \t]{{0,3}}{re.escape(seq[0])}{{{len(seq)},}}[ \t]*$")
            continue
        rendered = (
            ""
            if not clean.strip()
            else _HR_LINE
            if _HR_RE.match(clean)
            else _render_heading_line(clean)
            if _HEADING_RE.match(clean)
            else _render_list_line(clean)
            if (_UL_RE.match(clean) or _OL_RE.match(clean))
            else _render_inline(clean)
        )
        out.append((rendered, plain))
    while out and not out[0][0]:
        out.pop(0)
    while out and not out[-1][0]:
        out.pop()
    return out


# 将 Markdown 表格转换为卡片 HTML 列表与条目间分隔符（1/2 列保留多余列，3+ 列自动识别序号列）
def _render_table_cards(headers: tuple[str, ...], rows: tuple[tuple[str, ...], ...]) -> tuple[list[str], str]:
    if not rows:
        hdrs = [_wrap_bold(_render_inline(h)) for h in headers if h.strip()]
        return ([" | ".join(hdrs)] if hdrs else []), "\n"

    if len(headers) <= 2:
        items: list[str] = []
        for row in rows:
            if len(headers) == 1:
                parts = [_render_inline(c.strip()) for c in row if c.strip()]
                if parts:
                    items.append(f"• {' | '.join(parts)}")
                continue
            c0, extras = (row[0].strip() if row else ""), [c.strip() for c in row[1:] if c.strip()]
            if not c0 and not extras:
                continue
            c0_h = _wrap_bold(_render_inline(c0)) if c0 else ""
            c1_h = " | ".join(_render_inline(p) for p in extras)
            items.append(f"• {c0_h}：{c1_h}" if (c0_h and c1_h) else f"• {c0_h or c1_h}")
        return items, "\n"

    header0 = headers[0].strip().strip("*_").strip().lower()
    is_rank = (header0 in _RANK_HEADERS) or all(
        _RANK_CELL_RE.fullmatch(row[0].strip().strip("*_").strip()) is not None for row in rows
    )
    header_htmls = [_render_inline(h.strip()) if h.strip() else "" for h in headers]
    cards: list[str] = []
    for row in rows:
        card_lines: list[str] = []
        if is_rank:
            rank_norm = _BOLD_TAG_RE.sub("", _render_inline(row[0].strip())).rstrip(".)").strip()
            title_h = _render_inline(row[1].strip()) if len(row) > 1 and row[1].strip() else ""
            head = f"{rank_norm}. {title_h}" if (rank_norm and title_h) else (title_h or rank_norm)
            if head:
                card_lines.append(_wrap_bold(head))
            start_col = 2
        else:
            if row and row[0].strip():
                card_lines.append(_wrap_bold(_render_inline(row[0].strip())))
            start_col = 1
        for idx in range(start_col, len(row)):
            if cell := row[idx].strip():
                hdr = header_htmls[idx] if idx < len(header_htmls) else ""
                card_lines.append(f"• {hdr}：{_render_inline(cell)}" if hdr else f"• {_render_inline(cell)}")
        if card_lines:
            cards.append("\n".join(card_lines))
    return cards, "\n\n"


# 剥离可能产生的空标签对（如 <b></b>），确保零空标签输出
def _strip_empty_tags(fragment: str) -> str:
    while (cleaned := _EMPTY_TAG_PAIR_RE.sub("", fragment)) != fragment:
        fragment = cleaned
    return fragment


# 按 UTF-16 限额基于字素簇安全切分纯文本，复用 _pack_chunks 同步产出可选 HTML 转义版（不劈断复合 emoji）
def _split_utf16_clusters(text: str, max_len: int, *, escape_html: bool) -> list[tuple[str, str]]:
    units: list[tuple[str, str, str]] = []
    for cluster in _iter_grapheme_clusters(text):
        out_c = html.escape(cluster, quote=False) if escape_html else cluster
        if utf16_len(out_c) <= max_len:
            units.append(("", out_c, cluster))
        else:
            units.extend(("", html.escape(ch, quote=False) if escape_html else ch, ch) for ch in cluster)
    return _pack_chunks(units, max_html_len=max_len, max_plain_len=max_len, default_sep="")


# 将纯文本按 UTF-16 限额安全切分为非空纯文本列表（供 400 纯文本兜底复用，不劈断复合 emoji）
def split_plain_utf16(text: str, max_len: int = TELEGRAM_MAX_MESSAGE_LEN) -> list[str]:
    limit = require_positive_int(max_len, "max_len")
    clean = text.strip()
    if not clean:
        return []
    if utf16_len(clean) <= limit:
        return [clean]
    return [piece.strip() for _, piece in _split_utf16_clusters(clean, limit, escape_html=False) if piece.strip()]


# 将单个 <a> 标签展开为保留完整 URL 的可读 HTML 文本（label 与 url 一致时不重复）
def _expand_anchor(escaped_href: str, inner_html: str) -> str:
    raw_url = html.unescape(escaped_href)
    safe_url = html.escape(raw_url, quote=False)
    return safe_url if strip_telegram_html_to_plain(inner_html) == raw_url else f"{inner_html} ({safe_url})"


# 将单行合法 Telegram HTML 按 UTF-16 max_len 标签与字素簇感知切分，超限 <a> 按需局部展开绝不蒸发 URL
def _split_html_atom(html_text: str, max_len: int) -> list[tuple[str, str]]:
    prepared = _strip_empty_tags(html_text)
    plain_full = strip_telegram_html_to_plain(prepared)
    if not prepared or not plain_full.strip():
        return []
    if utf16_len(prepared) <= max_len and utf16_len(plain_full) <= max_len:
        return [(prepared, plain_full)]

    # 遇到单块无法容纳的 <a> 时仅局部展开该 <a> 并重试标签切分；无 <a> 残留时才安全退化为纯文本切分
    def _fallback_or_degrade(offending_anchor_open: str | None = None) -> list[tuple[str, str]]:
        if offending_anchor_open is not None:
            href_m = re.match(r'^<a href="([^"]*)">$', offending_anchor_open)
            if href_m is not None:
                esc_href = href_m.group(1)
                degraded = re.sub(
                    re.escape(offending_anchor_open) + r"(.*?)</a>",
                    lambda m: _expand_anchor(esc_href, m.group(1)),
                    prepared,
                    count=1,
                    flags=re.DOTALL,
                )
                if degraded != prepared:
                    return _split_html_atom(degraded, max_len)
        if "<a " in prepared:
            degraded_all = _ANCHOR_RE.sub(lambda m: _expand_anchor(m.group(1), m.group(2)), prepared)
            if degraded_all != prepared:
                return _split_html_atom(degraded_all, max_len)
        return _split_utf16_clusters(plain_full, max_len, escape_html=True)

    tokens: list[str] = []
    for raw_tok in _HTML_TOKEN_RE.findall(prepared):
        tokens.extend([raw_tok] if raw_tok.startswith(("<", "&")) else _iter_grapheme_clusters(raw_tok))

    chunks: list[tuple[str, str]] = []
    stack: list[tuple[str, str]] = []
    buf: list[str] = []
    buf_u16 = 0

    # 闭合当前活跃标签并提交可见文本非空的分块，随后用重开标签初始化下一块
    def _flush() -> None:
        nonlocal buf, buf_u16
        if not buf:
            return
        piece = _strip_empty_tags("".join(buf) + "".join(f"</{n}>" for n, _ in reversed(stack)))
        piece_p = strip_telegram_html_to_plain(piece)
        if piece and piece_p.strip():
            chunks.append((piece, piece_p))
        reopen = "".join(o for _, o in stack)
        buf, buf_u16 = ([reopen] if reopen else []), utf16_len(reopen)

    for tok in tokens:
        if tok.startswith("</") and (c_m := _CLOSE_TAG_NAME_RE.match(tok)) is not None:
            buf.append(tok)
            buf_u16 += utf16_len(tok)
            if stack and stack[-1][0] == c_m.group(1):
                stack.pop()
            continue
        close_u16 = sum(len(n) + 3 for n, _ in stack)
        reopen_u16 = sum(utf16_len(o) for _, o in stack)
        if tok.startswith("<") and (o_m := _OPEN_TAG_NAME_RE.match(tok)) is not None:
            tag_name = o_m.group(1)
            needed = utf16_len(tok) + len(tag_name) + 3 + close_u16
            if reopen_u16 + needed >= max_len:
                active_a = tok if tag_name == "a" else next((o for n, o in reversed(stack) if n == "a"), None)
                return _fallback_or_degrade(active_a)
            if buf and buf_u16 + needed >= max_len:
                _flush()
            buf.append(tok)
            buf_u16 += utf16_len(tok)
            stack.append((tag_name, tok))
            continue
        tok_u16 = utf16_len(tok)
        if buf_u16 + tok_u16 + close_u16 > max_len:
            active_a = next((o for n, o in reversed(stack) if n == "a"), None)
            if not buf or (len(buf) == 1 and buf_u16 == reopen_u16):
                return _fallback_or_degrade(active_a)
            _flush()
            if buf_u16 + tok_u16 + close_u16 > max_len:
                return _fallback_or_degrade(active_a)
        buf.append(tok)
        buf_u16 += tok_u16
    _flush()
    return chunks


# 单一 O(N) UTF-16 双形态贪心装箱原语：统一服务于字素簇切分、代码块、引用块、表格与顶层分块
def _pack_chunks(
    items: list[tuple[str, str, str]],
    *,
    max_html_len: int,
    max_plain_len: int,
    default_sep: str = "\n",
) -> list[tuple[str, str]]:
    packed: list[tuple[str, str]] = []
    h_parts: list[str] = []
    p_parts: list[str] = []
    h_u16 = p_u16 = 0
    for sep, item_h, item_p in items:
        if not item_h and not item_p:
            continue
        ih, ip = utf16_len(item_h), utf16_len(item_p)
        if not h_parts:
            h_parts, p_parts, h_u16, p_u16 = [item_h], [item_p], ih, ip
            continue
        joiner = sep or default_sep
        j_len = utf16_len(joiner)
        if h_u16 + j_len + ih <= max_html_len and p_u16 + j_len + ip <= max_plain_len:
            h_parts.extend((joiner, item_h) if joiner else (item_h,))
            p_parts.extend((joiner, item_p) if joiner else (item_p,))
            h_u16 += j_len + ih
            p_u16 += j_len + ip
        else:
            packed.append(("".join(h_parts), "".join(p_parts)))
            h_parts, p_parts, h_u16, p_u16 = [item_h], [item_p], ih, ip
    if h_parts:
        packed.append(("".join(h_parts), "".join(p_parts)))
    return packed


# 将带外层容器标签的块（<pre><code> 或 <blockquote>）按 UTF-16 限额安全装箱并包裹闭合标签
def _pack_wrapped_block(
    sep_before: str,
    open_tag: str,
    close_tag: str,
    inner_lines: list[tuple[str, str]],
    max_len: int | None,
    *,
    is_code: bool,
) -> list[tuple[str, str, str]]:
    if not inner_lines:
        return []
    if max_len is None:
        body_h, body_p = "\n".join(h for h, _ in inner_lines), "\n".join(p for _, p in inner_lines)
        visible = body_p if is_code else strip_telegram_html_to_plain(body_h)
        return [(sep_before, f"{open_tag}{body_h}{close_tag}", body_p)] if visible.strip() else []
    if is_code and utf16_len(open_tag) + len(close_tag) >= max_len:
        open_tag = "<pre><code>"
    if utf16_len(open_tag) + len(close_tag) >= max_len:
        full_src = "\n".join(p if is_code else h for h, p in inner_lines)
        split = _split_utf16_clusters(full_src, max_len, escape_html=True) if is_code else _split_html_atom(full_src, max_len)
        return [(sep_before if idx == 0 else "\n", h, p) for idx, (h, p) in enumerate(split) if p.strip()]

    budget = max_len - utf16_len(open_tag) - len(close_tag)
    atoms: list[tuple[str, str, str]] = []
    for line_h, line_p in inner_lines:
        if utf16_len(line_h) <= budget and utf16_len(line_p) <= max_len:
            atoms.append(("\n", line_h, line_p))
        elif is_code:
            atoms.extend(("\n", esc, raw) for esc, raw in _split_utf16_clusters(line_p, budget, escape_html=True))
        else:
            atoms.extend(
                ("\n", sh, f"> {sp}" if utf16_len(sp) + 2 <= max_len else sp)
                for sh, sp in _split_html_atom(line_h, budget)
            )
    out: list[tuple[str, str, str]] = []
    for idx, (h_body, p_body) in enumerate(_pack_chunks(atoms, max_html_len=budget, max_plain_len=max_len)):
        clean_body = h_body if is_code else h_body.strip("\n")
        if (p_body if is_code else strip_telegram_html_to_plain(clean_body)).strip():
            out.append((sep_before if idx == 0 else "\n", f"{open_tag}{clean_body}{close_tag}", p_body))
    return out


# 单源块渲染器：max_len=None 时产出整块 HTML，否则按 UTF-16 限额安全拆分（零双轨重渲、零空标签）
def _render_block_pieces(block: _MarkdownBlock, max_len: int | None) -> list[tuple[str, str, str]]:
    if block.kind == "code":
        if not "\n".join(block.lines).strip():
            return []
        open_tag = f'<pre><code class="language-{block.lang}">' if block.lang else "<pre><code>"
        return _pack_wrapped_block(
            block.sep_before, open_tag, "</code></pre>",
            [(html.escape(line, quote=False), line) for line in block.lines], max_len, is_code=True,
        )
    if block.kind == "quote":
        return _pack_wrapped_block(
            block.sep_before, "<blockquote>", "</blockquote>",
            _render_quote_inner_lines(block.lines), max_len, is_code=False,
        )

    atoms: list[tuple[str, str, str]] = []
    joiner = "\n"
    if block.kind == "table":
        cards, joiner = _render_table_cards(block.headers, block.rows)
        for card in cards:
            card_p = strip_telegram_html_to_plain(card)
            if max_len is None or (utf16_len(card) <= max_len and utf16_len(card_p) <= max_len):
                atoms.append((joiner, card, card_p))
            else:
                for idx_l, c_line in enumerate(card.split("\n")):
                    atoms.extend((joiner if idx_l == 0 else "\n", sh, sp) for sh, sp in _split_html_atom(c_line, max_len))
    else:
        for raw_line in block.lines:
            rendered = (
                _render_list_line(raw_line) if block.kind == "list"
                else _render_heading_line(raw_line) if block.kind == "heading"
                else _HR_LINE if block.kind == "hr"
                else _render_inline(raw_line)
            )
            if not rendered or not strip_telegram_html_to_plain(rendered).strip():
                continue
            if max_len is None or (utf16_len(rendered) <= max_len and utf16_len(raw_line) <= max_len):
                atoms.append(("\n", rendered, raw_line))
            else:
                atoms.extend(("\n", sh, sp) for sh, sp in _split_html_atom(rendered, max_len))

    if not atoms:
        return []
    if max_len is None:
        return [(block.sep_before, joiner.join(h for _, h, _ in atoms), joiner.join(p for _, _, p in atoms))]
    return [
        (block.sep_before if idx == 0 else joiner, h, p)
        for idx, (h, p) in enumerate(_pack_chunks(atoms, max_html_len=max_len, max_plain_len=max_len))
    ]


# 将 Markdown 全文转换为严格闭合、零空标签且仅含 Telegram 支持标签子集的 HTML 文本
def markdown_to_telegram_html(text: str) -> str:
    if not text or not text.strip():
        return ""
    out: list[str] = []
    for block in _parse_markdown_blocks(text):
        for sep, rendered, _ in _render_block_pieces(block, max_len=None):
            if rendered:
                if out:
                    out.append(sep or "\n")
                out.append(rendered)
    return "".join(out)


# 将 Markdown 正文按逻辑块渲染并按 UTF-16 max_len 装箱为 (html_chunk, plain_chunk) 序列，末尾智能附带可选脚注
def render_telegram_html_chunks(
    markdown_text: str,
    *,
    max_len: int = TELEGRAM_MAX_MESSAGE_LEN,
    footer_html: str = "",
    footer_plain: str = "",
) -> list[tuple[str, str]]:
    limit = require_positive_int(max_len, "max_len")
    if limit < MIN_TELEGRAM_CHUNK_LEN:
        raise ValueError(f"max_len 必须是不小于 {MIN_TELEGRAM_CHUNK_LEN} 的正整数。")
    if not markdown_text or not markdown_text.strip():
        return []

    pieces: list[tuple[str, str, str]] = []
    for block in _parse_markdown_blocks(markdown_text):
        pieces.extend(_render_block_pieces(block, max_len=limit))

    chunks: list[tuple[str, str]] = []
    for h_chunk, p_chunk in _pack_chunks(pieces, max_html_len=limit, max_plain_len=limit):
        clean_h = _strip_empty_tags(h_chunk)
        visible = strip_telegram_html_to_plain(clean_h)
        if clean_h and visible.strip():
            chunks.append((clean_h, p_chunk if p_chunk.strip() else visible.strip()))
    if not chunks:
        # 极端退化输入（如孤立 ">" 或空代码块 ```\n```）回退转义原文，绝不静默丢弃且零空标签
        chunks = [
            (h, p)
            for h, p in _split_utf16_clusters(markdown_text.strip(), limit, escape_html=True)
            if p.strip()
        ]

    clean_fh = _strip_empty_tags(footer_html.strip())
    clean_fp = footer_plain.strip()
    if clean_fh and not strip_telegram_html_to_plain(clean_fh).strip():
        clean_fh = ""
    if not clean_fh and not clean_fp:
        return chunks
    clean_fp = clean_fp or strip_telegram_html_to_plain(clean_fh).strip()
    clean_fh = clean_fh or html.escape(clean_fp, quote=False)

    last_h, last_p = chunks[-1]
    cand_h, cand_p = f"{last_h}\n\n{clean_fh}", f"{last_p}\n\n{clean_fp}"
    if utf16_len(cand_h) <= limit and utf16_len(cand_p) <= limit:
        chunks[-1] = (cand_h, cand_p)
    elif utf16_len(clean_fh) <= limit and utf16_len(clean_fp) <= limit:
        chunks.append((clean_fh, clean_fp))
    else:
        chunks.extend(_split_html_atom(clean_fh, limit))
    return chunks


# 严格解析可选非负整数计数（缺省/None 返回 0；bool/负数/非整数返回 None）
def _parse_non_negative_int(raw: object) -> int | None:
    if raw is None:
        return 0
    return raw if (isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0) else None


# 将单轮对话缓存摘要格式化为精简单行 Token 消耗与缓存命中率脚注，返回 (html_footer, plain_footer)
def format_turn_usage_footer(cache: Mapping[str, object] | None) -> tuple[str, str]:
    if not isinstance(cache, Mapping):
        return "", ""
    prompt_tokens = _parse_non_negative_int(cache.get("prompt_tokens"))
    completion_tokens = _parse_non_negative_int(cache.get("completion_tokens"))
    if prompt_tokens is None or completion_tokens is None or (prompt_tokens <= 0 and completion_tokens <= 0):
        return "", ""

    raw_calls = cache.get("llm_calls")
    calls_part = f" · {raw_calls}次" if (isinstance(raw_calls, int) and not isinstance(raw_calls, bool) and raw_calls > 1) else ""
    if prompt_tokens > 0:
        total = prompt_tokens + completion_tokens
        raw_rate = cache.get("server_cache_hit_rate")
        hit_rate: float | None = None
        if isinstance(raw_rate, (int, float)) and not isinstance(raw_rate, bool):
            val = float(raw_rate)
            if math.isfinite(val) and val >= 0.0:
                hit_rate = min(1.0, val) + 0.0
        if hit_rate is None and cache.get("cached_tokens") is not None:
            cached = _parse_non_negative_int(cache.get("cached_tokens"))
            if cached is not None:
                hit_rate = (min(cached, prompt_tokens) / prompt_tokens) + 0.0
        hit_str = f"{hit_rate * 100:.1f}%" if hit_rate is not None else "N/A"
        plain_line = f"⚡ {total:,} tok（入 {prompt_tokens:,} / 出 {completion_tokens:,}{calls_part}）· 缓存 {hit_str}"
    else:
        plain_line = f"⚡ {completion_tokens:,} tok（出 {completion_tokens:,}{calls_part}）"
    return f"<i>{html.escape(plain_line, quote=False)}</i>", plain_line


# 严格校验 Telegram HTML 子集、LIFO 标签闭合、属性白名单、禁空标签与禁 <pre>/<code> 非法嵌套的共享解析器
class TelegramHTMLValidator(HTMLParser):
    # 初始化标签栈、内容计数栈、错误列表、已见标签集与合法超链接表
    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.stack: list[str] = []
        self._has_content: list[bool] = []
        self.errors: list[str] = []
        self.seen_tags: set[str] = set()
        self.hrefs: list[str] = []

    # 标记当前最内层标签已包含可见文本、实体或子标签
    def _mark_non_empty(self) -> None:
        if self._has_content:
            self._has_content[-1] = True

    # 校验开始标签的白名单归属、嵌套约束与属性安全性
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag not in TELEGRAM_ALLOWED_TAGS:
            self.errors.append(f"出现不支持标签: <{tag}>")
        self.seen_tags.add(tag)
        if "code" in self.stack:
            self.errors.append(f"禁止在 <code> 内嵌套标签: <{tag}>")
        if "pre" in self.stack and tag != "code":
            self.errors.append(f"禁止在 <pre> 内嵌套非 <code> 标签: <{tag}>")
        if tag in {"a", "blockquote", "b"} and tag in self.stack:
            self.errors.append(f"发现非法嵌套 <{tag}>")

        attr_map = dict(attrs)
        if tag == "a":
            if set(attr_map.keys()) != {"href"}:
                self.errors.append(f"<a> 属性集合非法: {attr_map!r}")
            href = attr_map.get("href") or ""
            if not href.lower().startswith(_ALLOWED_URL_SCHEMES):
                self.errors.append(f"<a> href 协议越权: {href!r}")
            self.hrefs.append(href)
        elif tag == "code":
            if attr_map:
                cls_val = attr_map.get("class") or ""
                if set(attr_map.keys()) != {"class"} or not cls_val.startswith("language-") or not _CODE_LANG_RE.fullmatch(cls_val[len("language-"):]):
                    self.errors.append(f"<code> 属性或 language class 非法: {attr_map!r}")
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

    # 记录命名字符实体以识别非空标签
    def handle_entityref(self, name: str) -> None:
        if name:
            self._mark_non_empty()

    # 记录数值字符实体以识别非空标签
    def handle_charref(self, name: str) -> None:
        if name:
            self._mark_non_empty()

    # 校验结束标签与栈顶严格匹配且不是空标签对
    def handle_endtag(self, tag: str) -> None:
        if not self.stack or self.stack[-1] != tag:
            self.errors.append(f"闭合标签失配: </{tag}>，当前栈={self.stack!r}")
            return
        self.stack.pop()
        if not self._has_content.pop():
            self.errors.append(f"发现空标签对: <{tag}></{tag}>")

    # 收尾校验未闭合标签并返回错误列表
    def validate(self, html_text: str) -> list[str]:
        self.feed(html_text)
        self.close()
        if self.stack:
            self.errors.append(f"存在未闭合标签: {self.stack!r}")
        return list(self.errors)


# 校验一组 (html_chunk, plain_chunk) 分块均满足严格 Telegram HTML 语法、非空可见正文与 UTF-16 长度上限
def validate_telegram_chunks(
    chunks: Sequence[tuple[str, str]],
    *,
    max_len: int = TELEGRAM_MAX_MESSAGE_LEN,
) -> list[str]:
    if not chunks:
        return ["分块列表为空"]
    errors: list[str] = []
    for idx, (html_chunk, plain_chunk) in enumerate(chunks):
        visible = strip_telegram_html_to_plain(html_chunk)
        for label, text in (("HTML", html_chunk), ("可见文本", visible), ("plain", plain_chunk)):
            if not text.strip():
                errors.append(f"chunk[{idx}] {label} 为空")
            elif utf16_len(text) > max_len:
                errors.append(f"chunk[{idx}] {label} UTF-16 超限: {utf16_len(text)} > {max_len}")
        for err in TelegramHTMLValidator().validate(html_chunk):
            errors.append(f"chunk[{idx}] {err}")
    return errors
