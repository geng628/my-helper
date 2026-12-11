"""WebChannel 附件上传、工作区文件安全流式下载与入站附件提示拼装路由模块。"""
from __future__ import annotations

import contextlib
import tempfile
from collections.abc import AsyncIterator
from urllib.parse import unquote

from starlette.requests import ClientDisconnect, Request
from starlette.responses import Response

from personal_assistant.assistant.app import AssistantApp
from personal_assistant.assistant.attachments import (
    MAX_ATTACHMENT_BYTES,
    MAX_OUTBOUND_FILES_PER_TURN,
    build_inbound_attachments_prompt,
    format_content_disposition_attachment,
    open_workspace_file,
    resolve_workspace_outbound_file,
    save_uploaded_stream,
)
from personal_assistant.assistant.channels.web_security import json_response
from personal_assistant.assistant.channels.web_sse import _ClosingStreamingResponse

_DOWNLOAD_CHUNK_BYTES = 64 * 1024
_UPLOAD_SPOOL_MAX_BYTES = 2 * 1024 * 1024
_ACTIVE_WEB_MIME_TYPES = frozenset(
    {"text/html", "application/xhtml+xml", "image/svg+xml", "text/xml", "application/xml"}
)

__all__ = [
    "WebFilesRoutes",
    "compose_chat_input_with_attachments",
]


# 校验聊天请求中的可选 uploads 附件相对路径列表并拼装为附带工作区说明的回合输入文本
def compose_chat_input_with_attachments(
    app: AssistantApp,
    raw_message: str,
    raw_attachments: object,
) -> str:
    if raw_attachments is None:
        return raw_message
    if not isinstance(raw_attachments, list):
        raise ValueError("attachments 必须是字符串数组。")
    if len(raw_attachments) > MAX_OUTBOUND_FILES_PER_TURN:
        raise ValueError(f"单条消息最多附带 {MAX_OUTBOUND_FILES_PER_TURN} 个附件。")
    if not raw_attachments:
        return raw_message

    validated = []
    for entry in raw_attachments:
        if not isinstance(entry, str) or not entry.strip():
            raise ValueError("attachments 中的每一项必须是非空相对路径字符串。")
        validated.append(
            resolve_workspace_outbound_file(
                app.memory.workspace_dir,
                entry,
                max_bytes=MAX_ATTACHMENT_BYTES,
                data_root=app.data_root,
                require_uploads_prefix=True,
            )
        )
    return build_inbound_attachments_prompt(validated, raw_message)


# 工作区文件上传与安全下载 HTTP 路由处理器集合
class WebFilesRoutes:
    # 绑定 AssistantApp 以访问工作区根目录与数据根目录安全策略
    def __init__(self, app: AssistantApp) -> None:
        self._app = app

    # POST /api/uploads：严格单值 Content-Length、拒 Transfer-Encoding、20 MiB 上限与整长完整性校验后原子落盘
    async def handle_uploads(self, request: Request) -> Response:
        if request.headers.getlist("transfer-encoding"):
            return json_response(
                400,
                {"error": "上传接口不支持 Transfer-Encoding，请提供明确 Content-Length。"},
            )
        cl_values = request.headers.getlist("content-length")
        if len(cl_values) != 1:
            return json_response(400, {"error": "必须提供唯一的 Content-Length 请求头。"})
        raw_cl = cl_values[0].strip()
        if not raw_cl or not raw_cl.isascii() or not raw_cl.isdigit():
            return json_response(400, {"error": "无效的 Content-Length 请求头。"})
        length = int(raw_cl)
        if length <= 0:
            return json_response(400, {"error": "上传内容不能为空。"})
        if length > MAX_ATTACHMENT_BYTES:
            return json_response(
                413,
                {"error": f"上传文件大小超过上限（最大 {MAX_ATTACHMENT_BYTES // (1024 * 1024)} MiB）。"},
            )
        raw_x_filename = str(request.headers.get("x-filename") or "").strip()
        if not raw_x_filename:
            return json_response(400, {"error": "缺少 X-Filename 请求头。"})
        raw_filename = unquote(raw_x_filename)
        raw_ct = str(request.headers.get("content-type") or "").strip()

        received = 0
        with tempfile.SpooledTemporaryFile(max_size=_UPLOAD_SPOOL_MAX_BYTES, mode="w+b") as spool:
            try:
                async for chunk in request.stream():
                    if not chunk:
                        continue
                    received += len(chunk)
                    if received > MAX_ATTACHMENT_BYTES:
                        return json_response(
                            413,
                            {"error": f"上传文件大小超过上限（最大 {MAX_ATTACHMENT_BYTES // (1024 * 1024)} MiB）。"},
                        )
                    if received > length:
                        return json_response(400, {"error": "上传请求体超出声明的 Content-Length。"})
                    spool.write(chunk)
            except ClientDisconnect:
                return json_response(
                    400,
                    {"error": "上传请求体未完整传输（连接提前中断）。"},
                )

            if received != length:
                return json_response(
                    400,
                    {"error": "上传请求体未完整传输（实际字节数少于 Content-Length）。"},
                )
            spool.seek(0)
            try:
                meta = save_uploaded_stream(
                    self._app.memory.workspace_dir,
                    spool,
                    filename=raw_filename,
                    media_type=raw_ct,
                    max_bytes=MAX_ATTACHMENT_BYTES,
                )
            except ValueError as exc:
                return json_response(400, {"error": str(exc)})
        return json_response(200, meta.to_dict())

    # GET /api/workspace/file：TOCTOU 安全打开工作区文件并以强安全头 + 64 KiB 分块流式下载
    async def handle_workspace_file(self, request: Request) -> Response:
        raw_rel = request.query_params.get("path") or ""
        if not raw_rel.strip():
            return json_response(400, {"error": "缺少文件路径参数 path。"})
        try:
            stream, outbound = open_workspace_file(
                self._app.memory.workspace_dir,
                raw_rel,
                max_bytes=MAX_ATTACHMENT_BYTES,
                data_root=self._app.data_root,
            )
        except ValueError as exc:
            return json_response(400, {"error": str(exc)})

        dl_mime = (
            "application/octet-stream"
            if outbound.media_type in _ACTIVE_WEB_MIME_TYPES
            else outbound.media_type
        )

        # 按 64 KiB 分块读取已安全打开的文件描述符并在结束/断连时立即关闭句柄
        async def _file_chunks() -> AsyncIterator[bytes]:
            remaining = outbound.size_bytes
            try:
                while remaining > 0:
                    chunk = stream.read(min(_DOWNLOAD_CHUNK_BYTES, remaining))
                    if not chunk:
                        break
                    remaining -= len(chunk)
                    yield chunk
            finally:
                with contextlib.suppress(OSError):
                    stream.close()

        return _ClosingStreamingResponse(
            _file_chunks(),
            status_code=200,
            media_type=dl_mime,
            headers={
                "Content-Length": str(outbound.size_bytes),
                "Content-Disposition": format_content_disposition_attachment(outbound.filename),
                "Cache-Control": "private, no-store",
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
                "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
            },
        )
