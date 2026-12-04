"""零向上依赖共享底座包：提供跨层复用的基础原语与 TOAST 截断分页工具，绝不导入 ai/agent/assistant/evals。"""
from __future__ import annotations

from personal_assistant.shared.output_truncation import (
    DEFAULT_MAX_OFFLOAD_BYTES,
    DEFAULT_MAX_PREVIEW_LINES,
    DEFAULT_OFFLOAD_MAX_FILES,
    DEFAULT_OFFLOAD_TTL_SECONDS,
    DEFAULT_SOFT_WRAP_CHARS,
    OFFLOAD_SUBDIR,
    default_offload_dir,
    format_read_markdown_page,
    truncate_or_offload,
    truncate_utf8,
)
from personal_assistant.shared.primitives import (
    REPO_ROOT,
    SHANGHAI_TZ,
    atomic_write_text,
    format_date_with_weekday,
    load_dotenv,
    now_shanghai,
    parse_iso_date,
    require_non_negative_float,
    require_positive_int,
    today_shanghai,
)

__all__ = [
    "DEFAULT_MAX_OFFLOAD_BYTES",
    "DEFAULT_MAX_PREVIEW_LINES",
    "DEFAULT_OFFLOAD_MAX_FILES",
    "DEFAULT_OFFLOAD_TTL_SECONDS",
    "DEFAULT_SOFT_WRAP_CHARS",
    "OFFLOAD_SUBDIR",
    "REPO_ROOT",
    "SHANGHAI_TZ",
    "atomic_write_text",
    "default_offload_dir",
    "format_date_with_weekday",
    "format_read_markdown_page",
    "load_dotenv",
    "now_shanghai",
    "parse_iso_date",
    "require_non_negative_float",
    "require_positive_int",
    "today_shanghai",
    "truncate_or_offload",
    "truncate_utf8",
]
