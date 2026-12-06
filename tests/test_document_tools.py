"""办公文档读取工具 read_document 离线单元测试（TDD）：动态生成真实 PDF/Word/Excel 验真分页、表格顺序、防炸弹与工作区安全边界。"""
from __future__ import annotations

import io
import json
import os
import zipfile
from datetime import date
from pathlib import Path

import docx
import openpyxl
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from personal_assistant.assistant.app import build_app
from personal_assistant.assistant.attachments import (
    format_inbound_attachments_note,
    save_uploaded_bytes,
)
from personal_assistant.assistant.commands import ToolsConfig
from personal_assistant.shared.primitives import REPO_ROOT
from plugins.tools.document_tools import execute_read_document


# 使用 pypdf 在内存中生成带可选中文本（或纯空白扫描页）的真实 PDF 字节串，零二进制提交物
def _make_pdf_bytes(pages: list[str], *, password: str | None = None) -> bytes:
    writer = PdfWriter()
    for text in pages:
        page = writer.add_blank_page(width=612, height=792)
        if text:
            font = DictionaryObject(
                {
                    NameObject("/Type"): NameObject("/Font"),
                    NameObject("/Subtype"): NameObject("/Type1"),
                    NameObject("/BaseFont"): NameObject("/Helvetica"),
                }
            )
            page[NameObject("/Resources")] = DictionaryObject(
                {NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})}
            )
            escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1"))
            page[NameObject("/Contents")] = writer._add_object(stream)
    if password:
        writer.encrypt(password)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


# 使用 python-docx 在内存中生成含标题、段落与交错表格的真实 Word(.docx) 字节串
def _make_docx_bytes(
    *,
    blocks: list[tuple[str, object]],
) -> bytes:
    doc = docx.Document()
    for kind, payload in blocks:
        if kind == "heading":
            text, level = payload  # type: ignore[misc]
            doc.add_heading(str(text), level=int(level))
        elif kind == "paragraph":
            doc.add_paragraph(str(payload))
        elif kind == "table":
            rows = payload  # type: ignore[assignment]
            tbl = doc.add_table(rows=len(rows), cols=len(rows[0]))
            for r_idx, row in enumerate(rows):
                for c_idx, val in enumerate(row):
                    tbl.cell(r_idx, c_idx).text = str(val)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


# 使用 openpyxl 在内存中生成多工作表真实 Excel(.xlsx) 字节串
def _make_xlsx_bytes(sheets: dict[str, list[list[object]]]) -> bytes:
    wb = openpyxl.Workbook()
    first = True
    for sheet_name, rows in sheets.items():
        if first:
            ws = wb.active
            assert ws is not None
            ws.title = sheet_name
            first = False
        else:
            ws = wb.create_sheet(title=sheet_name)
        for row in rows:
            ws.append(row)
    buf = io.BytesIO()
    wb.save(buf)
    wb.close()
    return buf.getvalue()


# 构造高压缩比伪造 ZIP 炸弹字节串，验证 OOXML 解析前即被安全体积门禁拦截
def _make_zip_bomb_bytes(uncompressed_size: int) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", b"0" * uncompressed_size)
    return buf.getvalue()


# 测试 PDF 多页分页提取、max_pages 限页、字符上限截断、扫描空页提示、加密与损坏 PDF 拦截
def test_read_document_pdf_pagination_scanned_encrypted_and_corrupt(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    ws = data_root / "workspace"
    ws.mkdir(parents=True)

    pdf_path = ws / "report.pdf"
    pdf_path.write_bytes(
        _make_pdf_bytes([f"Page {i} alpha beta gamma" for i in range(1, 6)])
    )

    # 1) 分页读取第 1..2 页，验证总页数与续读提示
    r1 = execute_read_document(
        "report.pdf",
        workspace_root=ws,
        data_root=data_root,
        start_page="1",
        max_pages="2",
    )
    assert r1.is_error is False
    assert "共 5 页" in r1.content
    assert "Page 1 alpha beta gamma" in r1.content
    assert "Page 2 alpha beta gamma" in r1.content
    assert "Page 3 alpha beta gamma" not in r1.content
    assert "start_page=3" in r1.content
    assert r1.details is not None and r1.details["end_page"] == 2 and r1.details["truncated"] is True

    # 2) 使用 data/workspace/ 前缀续读第 3..5 页（end_page 超出 max_pages 时仍遵守 max_pages 上限）
    r2 = execute_read_document(
        "data/workspace/report.pdf",
        workspace_root=ws,
        data_root=data_root,
        start_page=3,
        end_page=5,
        max_pages=2,
    )
    assert r2.is_error is False
    assert "Page 3 alpha beta gamma" in r2.content
    assert "Page 4 alpha beta gamma" in r2.content
    assert "Page 5 alpha beta gamma" not in r2.content
    assert "max_pages=2" in r2.content

    # 3) max_chars 触发截断
    long_pdf = ws / "long.pdf"
    long_pdf.write_bytes(_make_pdf_bytes(["A" * 260, "B" * 260]))
    r_cap = execute_read_document(
        "long.pdf",
        workspace_root=ws,
        data_root=data_root,
        max_chars=220,
    )
    assert r_cap.is_error is False
    assert "字符上限" in r_cap.content

    # 4) 扫描/纯图片无文本 PDF 返回明确中文提示而非报错
    scanned_pdf = ws / "scanned.pdf"
    scanned_pdf.write_bytes(_make_pdf_bytes(["", ""]))
    r_scan = execute_read_document("scanned.pdf", workspace_root=ws, data_root=data_root)
    assert r_scan.is_error is False
    assert "扫描件" in r_scan.content
    assert r_scan.details is not None and r_scan.details["empty_text"] is True

    # 5) 加密 PDF、损坏 PDF 与非法页码参数返回清晰中文错误（is_error=True）
    enc_pdf = ws / "encrypted.pdf"
    enc_pdf.write_bytes(_make_pdf_bytes(["Top secret"], password="pw123"))
    r_enc = execute_read_document("encrypted.pdf", workspace_root=ws, data_root=data_root)
    assert r_enc.is_error is True and "加密" in r_enc.content

    bad_pdf = ws / "corrupt.pdf"
    bad_pdf.write_bytes(b"not a real pdf binary blob")
    r_bad = execute_read_document("corrupt.pdf", workspace_root=ws, data_root=data_root)
    assert r_bad.is_error is True and "PDF" in r_bad.content

    r_oob = execute_read_document("report.pdf", workspace_root=ws, data_root=data_root, start_page=9)
    assert r_oob.is_error is True and "超出" in r_oob.content
    r_rev = execute_read_document(
        "report.pdf", workspace_root=ws, data_root=data_root, start_page=3, end_page=2
    )
    assert r_rev.is_error is True and "小于" in r_rev.content


# 测试 Word(.docx) 按阅读顺序提取标题/段落/表格、竖线转义、offset/max_chars 分页、空文档与加密/ZIP 炸弹拦截
def test_read_document_docx_reading_order_tables_pagination_and_guards(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    ws = data_root / "workspace"
    ws.mkdir(parents=True)

    doc_bytes = _make_docx_bytes(
        blocks=[
            ("heading", ("季度复盘", 1)),
            ("paragraph", "第一段位于表格之前。"),
            (
                "table",
                [
                    ["项目", "状态 | 说明"],
                    ["路线B", "已完成\n含换行"],
                ],
            ),
            ("paragraph", "第二段位于表格之后，用于验证严格阅读顺序。"),
        ]
    )
    (ws / "review.docx").write_bytes(doc_bytes)

    r_full = execute_read_document("review.docx", workspace_root=ws, data_root=data_root)
    assert r_full.is_error is False
    idx_h1 = r_full.content.index("# 季度复盘")
    idx_p1 = r_full.content.index("第一段位于表格之前。")
    idx_tbl = r_full.content.index(r"| 项目 | 状态 \| 说明 |")
    idx_row = r_full.content.index("| 路线B | 已完成 含换行 |")
    idx_p2 = r_full.content.index("第二段位于表格之后")
    assert idx_h1 < idx_p1 < idx_tbl < idx_row < idx_p2
    assert r_full.details is not None and r_full.details["paragraphs"] == 3 and r_full.details["tables"] == 1

    # 长文档按 offset / max_chars 分两页无漏无重续读
    long_doc = _make_docx_bytes(
        blocks=[("paragraph", f"第 {i:02d} 节内容：这是用于验证 Word 字符偏移分页的长文本段落。") for i in range(1, 25)]
    )
    (ws / "long.docx").write_bytes(long_doc)
    p1 = execute_read_document("long.docx", workspace_root=ws, data_root=data_root, offset=0, max_chars=260)
    assert p1.is_error is False and p1.details is not None and p1.details["truncated"] is True
    next_off = int(p1.details["end_offset"])  # type: ignore[arg-type]
    assert f"offset={next_off}" in p1.content

    p2 = execute_read_document("long.docx", workspace_root=ws, data_root=data_root, offset=next_off, max_chars=5000)
    assert p2.is_error is False and p2.details is not None and p2.details["truncated"] is False
    assert "第 24 节内容" in p2.content

    # 越界 offset 报错
    r_oob = execute_read_document("review.docx", workspace_root=ws, data_root=data_root, offset=999999)
    assert r_oob.is_error is True and "offset" in r_oob.content

    # 空 Word 文档返回友好非错误提示
    (ws / "empty.docx").write_bytes(_make_docx_bytes(blocks=[]))
    r_empty = execute_read_document("empty.docx", workspace_root=ws, data_root=data_root)
    assert r_empty.is_error is False and "未提取到文本或表格" in r_empty.content

    # 损坏 docx、OLE2 加密头 docx、ZIP 炸弹 docx 全部优雅拦截
    (ws / "corrupt.docx").write_bytes(b"broken docx payload")
    r_corrupt = execute_read_document("corrupt.docx", workspace_root=ws, data_root=data_root)
    assert r_corrupt.is_error is True and "ZIP" in r_corrupt.content

    (ws / "ole2.docx").write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 64)
    r_ole2 = execute_read_document("ole2.docx", workspace_root=ws, data_root=data_root)
    assert r_ole2.is_error is True and "加密" in r_ole2.content

    (ws / "bomb.docx").write_bytes(_make_zip_bomb_bytes(2 * 1024 * 1024))
    r_bomb = execute_read_document(
        "bomb.docx",
        workspace_root=ws,
        data_root=data_root,
        max_uncompressed_bytes=512 * 1024,
    )
    assert r_bomb.is_error is True and "解压后体积超过安全上限" in r_bomb.content


# 测试 Excel(.xlsx) 多工作表列举、按 sheet/start_row/max_rows/max_cols/max_chars 分页与空表/不存在表/损坏拦截
def test_read_document_xlsx_multisheet_pagination_and_guards(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    ws = data_root / "workspace"
    ws.mkdir(parents=True)

    sales_rows: list[list[object]] = [["日期", "品名", "金额", "备注"]]
    for idx in range(1, 12):
        sales_rows.append([f"2026-12-{idx:02d}", f"商品{idx}", idx * 100, f"note|{idx}"])
    wide_rows: list[list[object]] = [[f"C{c}" for c in range(1, 8)]]

    (ws / "ledger.xlsx").write_bytes(
        _make_xlsx_bytes(
            {
                "销售明细": sales_rows,
                "宽表": wide_rows,
                "空白表": [],
            }
        )
    )

    # 1) 默认读取首表并列出全部工作表名，按 max_rows=3 分页
    r1 = execute_read_document(
        "ledger.xlsx",
        workspace_root=ws,
        data_root=data_root,
        start_row=1,
        max_rows=3,
    )
    assert r1.is_error is False
    assert "销售明细、宽表、空白表" in r1.content
    assert "| 行号 | A | B | C | D |" in r1.content
    assert r"| 2 | 2026-12-01 | 商品1 | 100 | note\|1 |" in r1.content
    assert "start_row=4" in r1.content
    assert r1.details is not None and r1.details["rows_returned"] == 3 and r1.details["has_more_rows"] is True

    # 2) 续读后续行
    r2 = execute_read_document(
        "ledger.xlsx",
        workspace_root=ws,
        data_root=data_root,
        sheet="销售明细",
        start_row=11,
        max_rows=10,
    )
    assert r2.is_error is False
    assert "商品11" in r2.content
    assert r2.details is not None and r2.details["has_more_rows"] is False

    # 3) 切换宽表并验证 max_cols 截断提示
    r_wide = execute_read_document(
        "ledger.xlsx",
        workspace_root=ws,
        data_root=data_root,
        sheet="宽表",
        max_cols=3,
    )
    assert r_wide.is_error is False
    assert "C1" in r_wide.content and "C3" in r_wide.content and "C4" not in r_wide.content
    assert "更多列" in r_wide.content
    assert r_wide.details is not None and r_wide.details["has_more_cols"] is True

    # 4) 空白工作表友好提示
    r_blank = execute_read_document(
        "ledger.xlsx",
        workspace_root=ws,
        data_root=data_root,
        sheet="空白表",
    )
    assert r_blank.is_error is False and "无可见数据" in r_blank.content

    # 5) 字符上限触发按行截断并给出下一行 start_row
    r_char_cap = execute_read_document(
        "ledger.xlsx",
        workspace_root=ws,
        data_root=data_root,
        sheet="销售明细",
        max_chars=260,
    )
    assert r_char_cap.is_error is False and "字符上限" in r_char_cap.content and "start_row=" in r_char_cap.content

    # 6) 不存在的工作表名报错并列出全部可用工作表
    r_missing = execute_read_document(
        "ledger.xlsx",
        workspace_root=ws,
        data_root=data_root,
        sheet="不存在的表",
    )
    assert r_missing.is_error is True and "销售明细" in r_missing.content and "宽表" in r_missing.content

    # 7) 损坏 xlsx 报错
    (ws / "corrupt.xlsx").write_bytes(b"not-an-xlsx")
    r_bad = execute_read_document("corrupt.xlsx", workspace_root=ws, data_root=data_root)
    assert r_bad.is_error is True and ".xlsx" in r_bad.content


# 测试工作区安全边界：拦截路径穿越、符号链接、中间软链目录、敏感目录硬链接、超限体积、空文件与不支持扩展名
def test_read_document_security_boundaries_and_unsupported_files(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    ws = data_root / "workspace"
    cfg = data_root / "config"
    mem = data_root / "memory"
    for d in (ws / "sub", cfg, mem):
        d.mkdir(parents=True)

    (tmp_path / ".env").write_text("SECRET_TOKEN=topsecret\n", encoding="utf-8")
    (cfg / "models.dsl").write_text("use deepseek sk-topsecret\n", encoding="utf-8")
    (cfg / "secret_cfg.pdf").write_bytes(_make_pdf_bytes(["Config Secret PDF"]))
    (mem / "MEMORY.md").write_text("# secret memory\n", encoding="utf-8")

    outside_pdf = tmp_path / "outside.pdf"
    outside_pdf.write_bytes(_make_pdf_bytes(["Outside Secret"]))
    inside_pdf = ws / "sub" / "ok.pdf"
    inside_pdf.write_bytes(_make_pdf_bytes(["Inside OK"]))
    (ws / "plain.txt").write_text("hello plain text", encoding="utf-8")
    (ws / "empty.pdf").write_bytes(b"")

    os.symlink(outside_pdf, ws / "sym_outside.pdf")
    os.symlink(inside_pdf, ws / "sym_inside.pdf")
    os.symlink(ws / "sub", ws / "sym_dir")
    os.link(cfg / "models.dsl", ws / "hl_models.pdf")
    os.link(cfg / "secret_cfg.pdf", ws / "hl_real_cfg.pdf")
    os.link(tmp_path / ".env", ws / "hl_env.docx")
    os.link(mem / "MEMORY.md", ws / "hl_mem.xlsx")

    # 指向 data/config 内真实有效 PDF 的硬链接必须在打开解析前即被受保护 Inode 守卫拦截（绝不泄漏正文）
    res_hl_real = execute_read_document("hl_real_cfg.pdf", workspace_root=ws, data_root=data_root)
    assert res_hl_real.is_error is True
    assert "硬链接" in res_hl_real.content
    assert "Config Secret PDF" not in res_hl_real.content

    for bad_path in (
        "",
        "../outside.pdf",
        str(outside_pdf),
        "data/config/models.dsl",
        "data/memory/MEMORY.md",
        "sym_outside.pdf",
        "sym_inside.pdf",
        "sym_dir/ok.pdf",
        "hl_models.pdf",
        "hl_env.docx",
        "hl_mem.xlsx",
        "sub",
        "missing.pdf",
        "empty.pdf",
        "plain.txt",
    ):
        res = execute_read_document(bad_path, workspace_root=ws, data_root=data_root)
        assert res.is_error is True, f"预期拒绝非法/越界路径：{bad_path!r}，实际返回：{res}"
        assert "sk-topsecret" not in res.content and "topsecret" not in res.content and "Outside Secret" not in res.content

    # 文件体积超过上限必须拒绝
    res_big = execute_read_document("sub/ok.pdf", workspace_root=ws, data_root=data_root, max_bytes=16)
    assert res_big.is_error is True and "上限" in res_big.content

    # 非法整数/布尔参数必须拒绝
    res_bad_int = execute_read_document("sub/ok.pdf", workspace_root=ws, data_root=data_root, start_page="abc")
    assert res_bad_int.is_error is True and "整数" in res_bad_int.content
    res_bad_chars = execute_read_document("sub/ok.pdf", workspace_root=ws, data_root=data_root, max_chars=999999)
    assert res_bad_chars.is_error is True and "max_chars" in res_bad_chars.content


# 测试 read_document 接入 config/tools.json、AssistantApp、白名单关闭隔离与入站附件提示语
def test_read_document_registered_in_app_allowlist_and_upload_prompt_hint(tmp_path: Path) -> None:
    cfg = ToolsConfig.load(REPO_ROOT / "config" / "tools.json", project_root=REPO_ROOT)
    assert "read_document" in cfg.enabled_tools
    cfg.plugin_manager.terminate_all()

    data_root = tmp_path / "data"
    app = build_app(
        data_root=data_root,
        config_root=REPO_ROOT / "config",
        project_root=REPO_ROOT,
        auto_consolidate=False,
        auto_compact=False,
    )
    try:
        assert "read_document" in app.tools.names
        meta = save_uploaded_bytes(
            app.memory.workspace_dir,
            _make_pdf_bytes(["Uploaded PDF Ready"]),
            filename="contract.pdf",
            today=date(2026, 12, 6),
        )
        note = format_inbound_attachments_note([meta])
        assert "read_document" in note and f"data/workspace/{meta.rel_path}" in note

        result = app.tools.execute(
            "read_document",
            json.dumps({"path": f"data/workspace/{meta.rel_path}", "start_page": 1.0, "max_pages": 2}),
        )
        assert result.is_error is False
        assert "Uploaded PDF Ready" in result.content
    finally:
        app.close()

    # 从 enabled_tools 移除后必须立即被注册表白名单拦截
    custom_cfg = tmp_path / "tools_no_doc.json"
    custom_cfg.write_text(
        json.dumps({"enabled_tools": ["list_files"], "plugins": ["plugins"], "commands": []}),
        encoding="utf-8",
    )
    restricted = ToolsConfig.load(custom_cfg, project_root=REPO_ROOT)
    try:
        reg = restricted.build_registry(data_root=data_root)
        assert "read_document" not in reg.names
        blocked = reg.execute("read_document", json.dumps({"path": "any.pdf"}))
        assert blocked.is_error is True and "白名单" in blocked.content
    finally:
        restricted.plugin_manager.terminate_all()
