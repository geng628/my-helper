"""办公文档安全分页读取插件（ADR 0003 路线 B）：支持在 data/workspace 边界内分页提取 PDF、Word(.docx) 与 Excel(.xlsx) 文本。"""
from __future__ import annotations

import io
import zipfile
from collections.abc import Mapping
from pathlib import Path

from personal_assistant.agent.tools import ToolExecutionResult, tool
from personal_assistant.shared.files_policy import FilesPolicy, open_safe_workspace_file

MAX_DOCUMENT_BYTES = 25 * 1024 * 1024
MAX_UNCOMPRESSED_ARCHIVE_BYTES = 100 * 1024 * 1024
MAX_ARCHIVE_ENTRIES = 4096
DEFAULT_MAX_CHARS = 12_000
MIN_MAX_CHARS = 200
HARD_MAX_CHARS = 32_000
DEFAULT_MAX_PAGES = 10
HARD_MAX_PAGES = 50
DEFAULT_MAX_ROWS = 50
HARD_MAX_ROWS = 200
DEFAULT_MAX_COLS = 30
HARD_MAX_COLS = 60
MAX_CELL_CHARS = 200
SUPPORTED_DOCUMENT_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".docx", ".xlsx"})
_OLE2_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"


# 预处理 read_document 参数：剥离空白并将整数形式浮点参数规范化为字符串
def _prepare_read_document_args(raw: Mapping[str, object]) -> Mapping[str, object]:
    cleaned = dict(raw)
    for key in (
        "path",
        "start_page",
        "end_page",
        "max_pages",
        "sheet",
        "start_row",
        "max_rows",
        "max_cols",
        "offset",
        "max_chars",
    ):
        if key not in cleaned or cleaned[key] is None:
            continue
        val = cleaned[key]
        if isinstance(val, float) and val.is_integer():
            cleaned[key] = str(int(val))
        elif isinstance(val, str):
            stripped = val.strip()
            if stripped:
                cleaned[key] = stripped
    return cleaned


# 解析可选整数参数并按闭区间 [min_val, max_val] 严格校验（显式拒绝布尔值与越界值）
def _parse_bounded_int(
    raw: str | int | None,
    *,
    default: int | None,
    min_val: int,
    max_val: int,
    name: str,
) -> int | None:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return default
    if isinstance(raw, bool):
        raise ValueError(f"{name} 必须是整数。")
    try:
        value = int(str(raw).strip())
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} 必须是整数。") from exc
    if value < min_val or value > max_val:
        raise ValueError(f"{name} 必须在 {min_val}..{max_val} 之间（收到：{value}）。")
    return value


# 将单个单元格文本清洗为安全的单行 Markdown 表格内容（转义竖线、折叠换行并限制单格长度）
def _sanitize_table_cell(raw: object) -> str:
    if raw is None:
        return ""
    text = " ".join(str(raw).replace("\r", " ").replace("\n", " ").split())
    text = text.replace("|", r"\|")
    if len(text) > MAX_CELL_CHARS:
        return text[: MAX_CELL_CHARS - 1] + "…"
    return text


# 将二维单元格数组渲染为紧凑规范的 Markdown 表格
def _render_markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    width = len(headers)
    if width == 0:
        return ""
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in range(width)) + " |",
    ]
    for row in rows:
        padded = row[:width] + [""] * max(0, width - len(row))
        lines.append("| " + " | ".join(padded) + " |")
    return "\n".join(lines)


# 预检 OOXML（.docx/.xlsx）ZIP 容器完整性、加密标记与解压体积上限，防止 ZIP 炸弹耗尽内存
def _validate_ooxml_archive(
    raw_bytes: bytes,
    ext: str,
    *,
    max_uncompressed_bytes: int = MAX_UNCOMPRESSED_ARCHIVE_BYTES,
) -> None:
    if raw_bytes.startswith(_OLE2_MAGIC):
        raise ValueError(
            f"该 {ext} 文件可能是受密码保护的加密 Office 文档或旧版二进制格式，请先解密或另存为未加密的 {ext} 后重试。"
        )
    try:
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            infos = zf.infolist()
            if len(infos) > MAX_ARCHIVE_ENTRIES:
                raise ValueError(f"{ext} 文档内部压缩条目超过安全上限（>{MAX_ARCHIVE_ENTRIES}），已拒绝解析。")
            total_uncompressed = 0
            for info in infos:
                if info.flag_bits & 0x1:
                    raise ValueError(f"{ext} 文档已加密，暂不支持直接读取；请先解除密码保护后重试。")
                total_uncompressed += max(0, info.file_size)
                if total_uncompressed > max_uncompressed_bytes:
                    raise ValueError(
                        f"{ext} 文档解压后体积超过安全上限（最大 {max_uncompressed_bytes // (1024 * 1024)} MiB），已拒绝解析以防内存膨胀。"
                    )
    except zipfile.BadZipFile as exc:
        raise ValueError(f"无法解析 {ext} 文档：文件不是有效的 ZIP/OOXML 压缩包（可能已损坏或扩展名不匹配）。") from exc


# 安全提取 PDF 指定页区间文本，检测加密/扫描无字文档并按 max_chars 截断续读
def _read_pdf_document(
    raw_bytes: bytes,
    rel_path: str,
    *,
    start_page: int,
    end_page: int | None,
    max_pages: int,
    max_chars: int,
) -> ToolExecutionResult:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    if b"%PDF-" not in raw_bytes[:1024]:
        raise ValueError("无法解析 .pdf 文档：缺少有效的 PDF 文件头（文件可能已损坏或不是 PDF）。")

    try:
        reader = PdfReader(io.BytesIO(raw_bytes), strict=False)
    except (PdfReadError, ValueError, OSError, KeyError) as exc:
        raise ValueError(f"无法解析 .pdf 文档（文件可能已损坏或格式不受支持）：{exc}") from exc

    if reader.is_encrypted:
        raise ValueError("PDF 文档已加密，暂不支持直接读取；请先解除密码保护后重试。")

    total_pages = len(reader.pages)
    if total_pages == 0:
        raise ValueError("PDF 文档不包含任何页面。")
    if start_page > total_pages:
        raise ValueError(f"start_page={start_page} 超出 PDF 总页数（共 {total_pages} 页）。")
    if end_page is not None and end_page < start_page:
        raise ValueError(f"end_page（{end_page}）不能小于 start_page（{start_page}）。")

    window_end = min(total_pages, start_page + max_pages - 1)
    effective_end = min(window_end, end_page) if end_page is not None else window_end
    capped_by_max_pages = end_page is not None and end_page > window_end

    sections: list[str] = []
    used_chars = 0
    non_empty_pages = 0
    last_page = start_page - 1
    truncated_by_chars = False

    for page_num in range(start_page, effective_end + 1):
        try:
            extracted = (reader.pages[page_num - 1].extract_text() or "").strip()
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"提取 PDF 第 {page_num} 页文本失败：{exc}") from exc
        if extracted:
            non_empty_pages += 1
        page_block = f"--- 第 {page_num} 页 / 共 {total_pages} 页 ---\n{extracted or '（本页无可提取文本）'}"
        remaining = max_chars - used_chars
        if len(page_block) > remaining:
            if remaining > 40:
                sections.append(page_block[: remaining - 12].rstrip() + "\n…（本页已按字符上限截断）")
                last_page = page_num
            truncated_by_chars = True
            break
        sections.append(page_block)
        used_chars += len(page_block) + 2
        last_page = page_num

    shown_end = max(start_page, last_page)
    lines = [
        f"文档：data/workspace/{rel_path}（PDF，共 {total_pages} 页，本次读取第 {start_page}–{shown_end} 页）",
    ]
    if non_empty_pages == 0:
        lines.append("（提示：当前页区间未提取到可选中文本，该 PDF 可能是扫描件或纯图片页面，无法直接提取文字。）")
    lines.append("")
    lines.append("\n\n".join(sections))

    hints: list[str] = []
    if truncated_by_chars:
        next_page = shown_end + 1 if shown_end < total_pages else shown_end
        hints.append(
            f"输出已达字符上限（{max_chars} 字符）；可减小 max_pages 或传 start_page={next_page} 续读。"
        )
    elif shown_end < total_pages:
        extra = f"（已按单次上限 max_pages={max_pages} 截断）" if capped_by_max_pages else ""
        hints.append(f"后续仍有第 {shown_end + 1}–{total_pages} 页{extra}；续读请传 start_page={shown_end + 1}。")
    if hints:
        lines.append("")
        lines.append("提示：" + " ".join(hints))

    return ToolExecutionResult(
        content="\n".join(lines),
        is_error=False,
        details={
            "format": "pdf",
            "path": f"data/workspace/{rel_path}",
            "total_pages": total_pages,
            "start_page": start_page,
            "end_page": shown_end,
            "empty_text": non_empty_pages == 0,
            "truncated": truncated_by_chars or shown_end < total_pages,
        },
    )


# 按文档阅读顺序提取 Word(.docx) 段落与表格并按 offset/max_chars 分页切片
def _read_docx_document(
    raw_bytes: bytes,
    rel_path: str,
    *,
    offset: int,
    max_chars: int,
    max_uncompressed_bytes: int = MAX_UNCOMPRESSED_ARCHIVE_BYTES,
) -> ToolExecutionResult:
    from docx import Document
    from docx.opc.exceptions import PackageNotFoundError
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    _validate_ooxml_archive(raw_bytes, ".docx", max_uncompressed_bytes=max_uncompressed_bytes)
    try:
        doc = Document(io.BytesIO(raw_bytes))
    except (PackageNotFoundError, ValueError, KeyError, OSError) as exc:
        raise ValueError(f"无法解析 .docx 文档（文件可能已损坏或结构异常）：{exc}") from exc

    blocks: list[str] = []
    para_count = 0
    table_count = 0

    for item in doc.iter_inner_content():
        if isinstance(item, Paragraph):
            text = " ".join(item.text.replace("\r", " ").split())
            if not text:
                continue
            para_count += 1
            style_name = str(getattr(item.style, "name", "") or "")
            if style_name.startswith("Heading "):
                level_raw = style_name[len("Heading ") :].strip()
                if level_raw.isdigit():
                    level = max(1, min(6, int(level_raw)))
                    blocks.append(f"{'#' * level} {text}")
                    continue
            blocks.append(text)
        elif isinstance(item, Table):
            raw_rows = [[_sanitize_table_cell(cell.text) for cell in row.cells] for row in item.rows]
            non_empty_rows = [r for r in raw_rows if any(cell for cell in r)]
            if not non_empty_rows:
                continue
            table_count += 1
            col_count = max(len(r) for r in non_empty_rows)
            headers = non_empty_rows[0] + [""] * (col_count - len(non_empty_rows[0]))
            body_rows = non_empty_rows[1:]
            blocks.append(_render_markdown_table(headers, body_rows))

    full_text = "\n\n".join(blocks)
    total_chars = len(full_text)
    if total_chars == 0:
        return ToolExecutionResult(
            content=(
                f"文档：data/workspace/{rel_path}（Word .docx，0 段、0 张表）\n\n"
                "（文档未提取到文本或表格内容，可能为空文档或仅包含图片。）"
            ),
            is_error=False,
            details={
                "format": "docx",
                "path": f"data/workspace/{rel_path}",
                "paragraphs": 0,
                "tables": 0,
                "total_chars": 0,
                "offset": 0,
                "end_offset": 0,
                "truncated": False,
            },
        )

    if offset >= total_chars:
        raise ValueError(f"offset={offset} 超出文档总字符数（共 {total_chars} 字符，合法范围 0..{total_chars - 1}）。")

    end_offset = min(total_chars, offset + max_chars)
    chunk = full_text[offset:end_offset]
    lines = [
        f"文档：data/workspace/{rel_path}（Word .docx，共 {para_count} 段、{table_count} 张表、{total_chars} 字符；当前区间：{offset}..{end_offset}）",
        "",
        chunk,
    ]
    if end_offset < total_chars:
        lines.append("")
        lines.append(
            f"提示：后续仍有 {total_chars - end_offset} 字符；继续阅读请传入 offset={end_offset}。"
        )
    return ToolExecutionResult(
        content="\n".join(lines),
        is_error=False,
        details={
            "format": "docx",
            "path": f"data/workspace/{rel_path}",
            "paragraphs": para_count,
            "tables": table_count,
            "total_chars": total_chars,
            "offset": offset,
            "end_offset": end_offset,
            "truncated": end_offset < total_chars,
        },
    )


# 以只读流式模式提取 Excel(.xlsx) 工作表目录与分页 Markdown 表格（始终关闭 workbook 防句柄泄漏）
def _read_xlsx_document(
    raw_bytes: bytes,
    rel_path: str,
    *,
    sheet: str | None,
    start_row: int,
    max_rows: int,
    max_cols: int,
    max_chars: int,
    max_uncompressed_bytes: int = MAX_UNCOMPRESSED_ARCHIVE_BYTES,
) -> ToolExecutionResult:
    import openpyxl
    from openpyxl.utils import get_column_letter
    from openpyxl.utils.exceptions import InvalidFileException

    _validate_ooxml_archive(raw_bytes, ".xlsx", max_uncompressed_bytes=max_uncompressed_bytes)
    try:
        wb = openpyxl.load_workbook(io.BytesIO(raw_bytes), read_only=True, data_only=True)
    except (InvalidFileException, ValueError, KeyError, OSError) as exc:
        raise ValueError(f"无法解析 .xlsx 文档（文件可能已损坏或格式不受支持）：{exc}") from exc

    try:
        sheet_names = list(wb.sheetnames)
        if not sheet_names:
            raise ValueError("Excel 文档不包含任何工作表。")
        if sheet is not None and sheet not in sheet_names:
            raise ValueError(f"工作表 {sheet!r} 不存在。可用工作表：{'、'.join(sheet_names)}")
        target_sheet = sheet if sheet is not None else sheet_names[0]
        ws = wb[target_sheet]

        fetched: list[tuple[int, list[str]]] = []
        has_more_rows = False
        has_more_cols = False
        used_cols = 0

        # 多探 1 行与 1 列以在 read_only 无 dimension 元数据时仍准确判断是否存在后续行列
        row_iter = ws.iter_rows(
            min_row=start_row,
            max_row=start_row + max_rows,
            max_col=max_cols + 1,
            values_only=True,
        )
        for row_idx, raw_row in enumerate(row_iter, start=start_row):
            if len(fetched) >= max_rows:
                has_more_rows = True
                break
            row_values = list(raw_row)
            if len(row_values) > max_cols and row_values[max_cols] is not None:
                has_more_cols = True
            bounded = row_values[:max_cols]
            cleaned = [_sanitize_table_cell(v) for v in bounded]
            last_non_empty = 0
            for col_i, cell_val in enumerate(cleaned, start=1):
                if cell_val:
                    last_non_empty = col_i
            if last_non_empty > used_cols:
                used_cols = last_non_empty
            fetched.append((row_idx, cleaned))
    finally:
        wb.close()

    header_lines = [
        f"文档：data/workspace/{rel_path}（Excel .xlsx）",
        f"全部工作表（{len(sheet_names)}）：{'、'.join(sheet_names)}",
        f"当前工作表：{target_sheet}（起始行：{start_row}）",
    ]

    if not fetched or used_cols == 0:
        header_lines.append("")
        header_lines.append(f"（工作表「{target_sheet}」自第 {start_row} 行起无可见数据。）")
        return ToolExecutionResult(
            content="\n".join(header_lines),
            is_error=False,
            details={
                "format": "xlsx",
                "path": f"data/workspace/{rel_path}",
                "sheets": sheet_names,
                "sheet": target_sheet,
                "start_row": start_row,
                "end_row": start_row - 1,
                "rows_returned": 0,
                "has_more_rows": False,
                "has_more_cols": False,
                "truncated": False,
            },
        )

    col_headers = ["行号", *[get_column_letter(i) for i in range(1, used_cols + 1)]]
    table_lines = [
        "| " + " | ".join(col_headers) + " |",
        "| " + " | ".join("---" for _ in col_headers) + " |",
    ]
    used_chars = sum(len(ln) + 1 for ln in header_lines) + sum(len(ln) + 1 for ln in table_lines)
    rendered_rows = 0
    last_rendered_row = start_row - 1
    truncated_by_chars = False

    for row_idx, cells in fetched:
        trimmed = cells[:used_cols] + [""] * max(0, used_cols - len(cells))
        row_line = "| " + " | ".join([str(row_idx), *trimmed]) + " |"
        if rendered_rows > 0 and used_chars + len(row_line) + 1 > max_chars:
            truncated_by_chars = True
            break
        table_lines.append(row_line)
        used_chars += len(row_line) + 1
        rendered_rows += 1
        last_rendered_row = row_idx

    output_lines = [*header_lines, "", *table_lines]
    hints: list[str] = []
    if truncated_by_chars:
        hints.append(
            f"输出已达字符上限（{max_chars} 字符），已展示至第 {last_rendered_row} 行；续读请传 start_row={last_rendered_row + 1}。"
        )
    elif has_more_rows:
        hints.append(f"后续仍有更多行；续读请传 start_row={last_rendered_row + 1}。")
    if has_more_cols:
        hints.append(f"当前仅展示前 {max_cols} 列，表格后部还有更多列（可调大 max_cols，最大 {HARD_MAX_COLS}）。")
    if hints:
        output_lines.append("")
        output_lines.append("提示：" + " ".join(hints))

    return ToolExecutionResult(
        content="\n".join(output_lines),
        is_error=False,
        details={
            "format": "xlsx",
            "path": f"data/workspace/{rel_path}",
            "sheets": sheet_names,
            "sheet": target_sheet,
            "start_row": start_row,
            "end_row": last_rendered_row,
            "rows_returned": rendered_rows,
            "has_more_rows": has_more_rows or truncated_by_chars,
            "has_more_cols": has_more_cols,
            "truncated": truncated_by_chars or has_more_rows or has_more_cols,
        },
    )


# 解析当前运行上下文的工作区目录（遵循 files_config.write_root，缺省回退 <data_root>/workspace）
def _resolve_workspace_dir(
    data_root: Path | None,
    project_root: Path | None,
    files_config: Mapping[str, object] | None,
) -> Path:
    if data_root is None:
        raise ValueError("缺少数据目录 data_root，无法定位工作区。")
    resolved_data = Path(data_root)
    if files_config:
        proj = Path(project_root) if project_root is not None else resolved_data.parent
        return FilesPolicy.from_dict(dict(files_config), project_root=proj, data_root=resolved_data).write_root
    return resolved_data / "workspace"


# 执行办公文档安全分页读取核心逻辑（单源复用 open_safe_workspace_file 防越界、软链与硬链接逃逸）
def execute_read_document(
    path: str,
    *,
    workspace_root: Path | str,
    data_root: Path | None = None,
    start_page: str | int | None = None,
    end_page: str | int | None = None,
    max_pages: str | int | None = None,
    sheet: str | None = None,
    start_row: str | int | None = None,
    max_rows: str | int | None = None,
    max_cols: str | int | None = None,
    offset: str | int | None = None,
    max_chars: str | int | None = None,
    max_bytes: int = MAX_DOCUMENT_BYTES,
    max_uncompressed_bytes: int = MAX_UNCOMPRESSED_ARCHIVE_BYTES,
) -> ToolExecutionResult:
    try:
        eff_max_chars = _parse_bounded_int(
            max_chars,
            default=DEFAULT_MAX_CHARS,
            min_val=MIN_MAX_CHARS,
            max_val=HARD_MAX_CHARS,
            name="max_chars",
        )
        eff_start_page = _parse_bounded_int(
            start_page, default=1, min_val=1, max_val=100_000, name="start_page"
        )
        eff_end_page = _parse_bounded_int(
            end_page, default=None, min_val=1, max_val=100_000, name="end_page"
        )
        eff_max_pages = _parse_bounded_int(
            max_pages,
            default=DEFAULT_MAX_PAGES,
            min_val=1,
            max_val=HARD_MAX_PAGES,
            name="max_pages",
        )
        eff_start_row = _parse_bounded_int(
            start_row, default=1, min_val=1, max_val=1_048_576, name="start_row"
        )
        eff_max_rows = _parse_bounded_int(
            max_rows,
            default=DEFAULT_MAX_ROWS,
            min_val=1,
            max_val=HARD_MAX_ROWS,
            name="max_rows",
        )
        eff_max_cols = _parse_bounded_int(
            max_cols,
            default=DEFAULT_MAX_COLS,
            min_val=1,
            max_val=HARD_MAX_COLS,
            name="max_cols",
        )
        eff_offset = _parse_bounded_int(
            offset, default=0, min_val=0, max_val=50_000_000, name="offset"
        )
        assert eff_max_chars is not None
        assert eff_start_page is not None
        assert eff_max_pages is not None
        assert eff_start_row is not None
        assert eff_max_rows is not None
        assert eff_max_cols is not None
        assert eff_offset is not None

        stream, rel_posix, raw_name, _size_bytes = open_safe_workspace_file(
            workspace_root,
            path,
            max_bytes=max_bytes,
            data_root=data_root,
            allow_empty=False,
        )
        with stream:
            ext = Path(raw_name).suffix.lower()
            if ext not in SUPPORTED_DOCUMENT_EXTENSIONS:
                raise ValueError(
                    f"read_document 仅支持 .pdf、.docx、.xlsx 文档（收到：{ext or '无扩展名'}）；"
                    "纯文本或 Markdown 文件请改用 read_markdown。"
                )
            raw_bytes = stream.read(max_bytes + 1)
            if not raw_bytes:
                raise ValueError(f"文件内容为空，拒绝读取：{rel_posix}")
            if len(raw_bytes) > max_bytes:
                raise ValueError(f"文件大小超过上限（最大 {max_bytes} 字节）。")

        if ext == ".pdf":
            return _read_pdf_document(
                raw_bytes,
                rel_posix,
                start_page=eff_start_page,
                end_page=eff_end_page,
                max_pages=eff_max_pages,
                max_chars=eff_max_chars,
            )
        if ext == ".docx":
            return _read_docx_document(
                raw_bytes,
                rel_posix,
                offset=eff_offset,
                max_chars=eff_max_chars,
                max_uncompressed_bytes=max_uncompressed_bytes,
            )
        clean_sheet = sheet.strip() if isinstance(sheet, str) and sheet.strip() else None
        return _read_xlsx_document(
            raw_bytes,
            rel_posix,
            sheet=clean_sheet,
            start_row=eff_start_row,
            max_rows=eff_max_rows,
            max_cols=eff_max_cols,
            max_chars=eff_max_chars,
            max_uncompressed_bytes=max_uncompressed_bytes,
        )
    except ValueError as exc:
        return ToolExecutionResult(content=f"错误：{exc}", is_error=True)
    except Exception as exc:  # noqa: BLE001
        return ToolExecutionResult(
            content=f"错误：读取文档时发生异常（{type(exc).__name__}: {exc}）。",
            is_error=True,
        )


# 插件工具入口：安全分页读取 data/workspace 内的 PDF、Word(.docx) 与 Excel(.xlsx) 文档
@tool(
    name="read_document",
    description=(
        "安全分页读取 data/workspace 目录内的 PDF（.pdf）、Word（.docx）与 Excel（.xlsx）文档（单文件上限 25 MiB）。"
        "PDF 支持 start_page/end_page/max_pages 按页读取；Word 按阅读顺序提取段落与表格并支持 offset/max_chars 分页续读；"
        "Excel 列出全部工作表名并以紧凑 Markdown 表格分页返回指定工作表内容。"
    ),
    parameters={
        "path": "data/workspace 内的相对文档路径（仅支持 .pdf、.docx、.xlsx，例如 uploads/2026-12-06/report.pdf）",
        "start_page": "可选（仅 PDF）：起始页码（从 1 开始，默认 1）",
        "end_page": "可选（仅 PDF）：结束页码（含该页；省略时从 start_page 起最多读 max_pages 页）",
        "max_pages": "可选（仅 PDF）：单次最多读取页数（1..50，默认 10）",
        "sheet": "可选（仅 Excel）：工作表名称（省略时默认读取第一个工作表）",
        "start_row": "可选（仅 Excel）：起始行号（从 1 开始，默认 1）",
        "max_rows": "可选（仅 Excel）：单次最多读取行数（1..200，默认 50）",
        "max_cols": "可选（仅 Excel）：单次最多读取列数（1..60，默认 30）",
        "offset": "可选（仅 Word）：起始字符偏移（从 0 开始，默认 0，用于长文档续读）",
        "max_chars": "可选：本次输出字符上限（200..32000，默认 12000）",
    },
    required=("path",),
    label="读取文档",
    risk="read",
    parallel=True,
    prepare_arguments=_prepare_read_document_args,
)
def read_document(
    path: str,
    start_page: str | None = None,
    end_page: str | None = None,
    max_pages: str | None = None,
    sheet: str | None = None,
    start_row: str | None = None,
    max_rows: str | None = None,
    max_cols: str | None = None,
    offset: str | None = None,
    max_chars: str | None = None,
    *,
    data_root: Path | None = None,
    project_root: Path | None = None,
    files_config: Mapping[str, object] | None = None,
) -> ToolExecutionResult:
    try:
        workspace_dir = _resolve_workspace_dir(data_root, project_root, files_config)
    except ValueError as exc:
        return ToolExecutionResult(content=f"错误：{exc}", is_error=True)
    return execute_read_document(
        path,
        workspace_root=workspace_dir,
        data_root=data_root,
        start_page=start_page,
        end_page=end_page,
        max_pages=max_pages,
        sheet=sheet,
        start_row=start_row,
        max_rows=max_rows,
        max_cols=max_cols,
        offset=offset,
        max_chars=max_chars,
    )
