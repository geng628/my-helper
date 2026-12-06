"""Telegram 文档/图片收发闭环、multipart 编码、流式大小上限与全链路脱敏离线测试（TDD）。"""
from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Iterator
from email.parser import BytesParser
from email.policy import default as email_default_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from personal_assistant.ai import (
    AssistantMessage,
    AssistantMessageEvent,
    Context,
    StreamDone,
    StreamOptions,
    TextDelta,
    ToolCall,
    UserMessage,
)
from personal_assistant.assistant.app import AssistantApp
from personal_assistant.assistant.attachments import MAX_ATTACHMENT_BYTES
from personal_assistant.assistant.telegram_bot import (
    TelegramBotConfig,
    TelegramBotRunner,
    parse_telegram_incoming_message,
)
from personal_assistant.assistant.telegram_client import (
    TELEGRAM_MAX_PHOTO_BYTES,
    TelegramAPIError,
    TelegramClient,
    encode_multipart_form,
)
from personal_assistant.shared.primitives import REPO_ROOT

_PNG_BYTES = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR-telegram-test-png"
_JPEG_BYTES = b"\xff\xd8\xff\xe0\x00\x10JFIF-telegram-test-jpg"


# 轮询等待条件成立（避免盲目 sleep）
def _wait_until(predicate: object, *, timeout: float = 4.0) -> bool:
    assert callable(predicate)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return bool(predicate())


# 解析标准 HTTP multipart/form-data 请求体为字段字典与文件信息字典
def _parse_multipart_body(content_type: str, body: bytes) -> tuple[dict[str, str], dict[str, dict[str, object]]]:
    raw_msg = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + body
    msg = BytesParser(policy=email_default_policy).parsebytes(raw_msg)
    fields: dict[str, str] = {}
    files: dict[str, dict[str, object]] = {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if not isinstance(name, str):
            continue
        if filename is not None:
            files[name] = {
                "filename": filename,
                "content_type": part.get_content_type(),
                "content": payload,
                "disposition": str(part.get("Content-Disposition") or ""),
            }
        else:
            fields[name] = payload.decode("utf-8")
    return fields, files


# 本地回环假 Telegram 媒体 API 服务器：支持 getFile、/file/bot<token>/ 下载、sendDocument、sendPhoto 与故障注入
class _MockTelegramMediaServer:
    # 启动回环 HTTP 服务并初始化文件仓库、发送记录与故障注入标志
    def __init__(self, expected_token: str) -> None:
        self.expected_token = expected_token
        self.files_by_id: dict[str, dict[str, object]] = {}
        self.file_bytes_by_path: dict[str, bytes] = {}
        self.stream_oversized_path: str | None = None
        self.fail_download_500 = False
        self.fail_send_photo_status: int | None = None
        self.fail_send_document_500 = False
        self.get_file_calls = 0
        self.download_calls = 0
        self.sent_messages: list[dict[str, object]] = []
        self.sent_documents: list[dict[str, object]] = []
        self.sent_photos: list[dict[str, object]] = []
        self._lock = threading.Lock()
        parent = self

        # 处理 Telegram JSON/Multipart POST 与 /file/bot<token>/ GET 请求
        class _Handler(BaseHTTPRequestHandler):
            # 静音标准访问日志
            def log_message(self, format: str, *args: object) -> None:
                del format, args

            # 处理文件下载 GET 请求
            def do_GET(self) -> None:
                prefix = f"/file/bot{parent.expected_token}/"
                if not self.path.startswith(prefix):
                    self._send_json(401, {"ok": False, "description": "Unauthorized"})
                    return
                rel = self.path[len(prefix) :]
                with parent._lock:
                    parent.download_calls += 1
                    fail_500 = parent.fail_download_500
                    oversized_target = parent.stream_oversized_path
                    data = parent.file_bytes_by_path.get(rel)
                if fail_500:
                    self._send_json(
                        500,
                        {"ok": False, "description": f"download boom {parent.expected_token}"},
                    )
                    return
                if oversized_target is not None and rel == oversized_target:
                    # 省略 Content-Length 并持续流式输出超过上限的字节，验证客户端有界流式早停
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.end_headers()
                    chunk = b"Z" * 16384
                    try:
                        for _ in range(32):
                            self.wfile.write(chunk)
                            self.wfile.flush()
                    except OSError:
                        pass
                    return
                if data is None:
                    self._send_json(404, {"ok": False, "description": f"missing {rel} {parent.expected_token}"})
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            # 处理 Bot API JSON 与 Multipart POST 请求
            def do_POST(self) -> None:
                prefix = f"/bot{parent.expected_token}/"
                if not self.path.startswith(prefix):
                    self._send_json(401, {"ok": False, "description": "Unauthorized"})
                    return
                method = self.path[len(prefix) :]
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b""
                ct = self.headers.get("Content-Type", "")

                if ct.lower().startswith("multipart/form-data"):
                    fields, files = _parse_multipart_body(ct, raw)
                    with parent._lock:
                        if method == "sendPhoto":
                            if parent.fail_send_photo_status is not None:
                                st_code = parent.fail_send_photo_status
                                desc = (
                                    f"Bad Request: PHOTO_INVALID_DIMENSIONS ({parent.expected_token})"
                                    if st_code == 400
                                    else f"Rate limited or server error ({parent.expected_token})"
                                )
                                self._send_json(st_code, {"ok": False, "description": desc})
                                return
                            record = {"fields": fields, "files": files}
                            parent.sent_photos.append(record)
                            self._send_json(200, {"ok": True, "result": {"message_id": len(parent.sent_photos)}})
                            return
                        if method == "sendDocument":
                            if parent.fail_send_document_500:
                                self._send_json(
                                    500,
                                    {
                                        "ok": False,
                                        "description": f"upload boom {parent.expected_token}",
                                    },
                                )
                                return
                            record = {"fields": fields, "files": files, "raw_body": raw}
                            parent.sent_documents.append(record)
                            self._send_json(200, {"ok": True, "result": {"message_id": len(parent.sent_documents)}})
                            return
                    self._send_json(404, {"ok": False, "description": f"Unknown multipart method {method}"})
                    return

                payload = json.loads(raw.decode("utf-8") or "{}")
                with parent._lock:
                    if method == "getFile":
                        parent.get_file_calls += 1
                        fid = str(payload.get("file_id") or "")
                        info = parent.files_by_id.get(fid)
                        if info is None:
                            self._send_json(
                                400,
                                {"ok": False, "description": f"Bad file_id {fid} {parent.expected_token}"},
                            )
                            return
                        self._send_json(200, {"ok": True, "result": info})
                        return
                    if method == "sendMessage":
                        parent.sent_messages.append(payload)
                        self._send_json(200, {"ok": True, "result": {"message_id": len(parent.sent_messages)}})
                        return
                    if method == "sendChatAction":
                        self._send_json(200, {"ok": True, "result": True})
                        return
                self._send_json(404, {"ok": False, "description": f"Unknown method {method}"})

            # 发送标准 JSON 响应
            def _send_json(self, status: int, body: dict[str, object]) -> None:
                encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    # 关闭本地回环测试服务器
    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


# 记录每轮模型输入并按剧本调用 send_file 或返回文本的假模型
class _ScriptedAttachmentLLM:
    # 保存预设每轮响应剧本与捕获的用户消息列表
    def __init__(self, script: list[list[tuple[str, list[ToolCall]]]]) -> None:
        self._script = [list(turn) for turn in script]
        self._current_turn: list[tuple[str, list[ToolCall]]] = []
        self.seen_user_texts: list[str] = []
        self.last_usage = None

    # 弹出下一条预设流式回复并记录首步用户消息
    def stream(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> Iterator[AssistantMessageEvent]:
        del options
        if not self._current_turn:
            self._current_turn = self._script.pop(0)
            for msg in reversed(context.messages):
                if isinstance(msg, UserMessage):
                    self.seen_user_texts.append(msg.content)
                    break
        text, calls = self._current_turn.pop(0)
        if calls:
            msg = AssistantMessage(blocks=tuple(calls), stop_reason="toolUse")
            yield StreamDone(reason="toolUse", message=msg)
            return
        msg = AssistantMessage.from_text(text, stop_reason="stop")
        yield TextDelta(content_index=0, text=text, partial=msg)
        yield StreamDone(reason="stop", message=msg)


# 测试 TelegramClient 的 get_file、有界流式 download_file、multipart 编码与 send_document/send_photo 及全链路脱敏
def test_telegram_client_file_download_upload_multipart_and_redaction(tmp_path: Path) -> None:
    secret_token = "987654:XYZ-TOP-SECRET-TOKEN-12345"
    mock = _MockTelegramMediaServer(secret_token)
    try:
        mock.files_by_id["doc-1"] = {
            "file_id": "doc-1",
            "file_path": "documents/report.txt",
            "file_size": 12,
        }
        mock.file_bytes_by_path["documents/report.txt"] = b"hello report"
        mock.stream_oversized_path = "documents/huge.bin"

        client = TelegramClient(secret_token, api_base=mock.base_url, timeout=5.0)
        info = client.get_file("doc-1")
        assert info["file_path"] == "documents/report.txt"
        assert client.download_file("documents/report.txt") == b"hello report"

        # 路径穿越、空路径与查询注入拒绝
        for bad_remote in ("", "   ", "../secret", "documents/../../etc/passwd", "a?b=1", "http://evil/x"):
            with pytest.raises(ValueError):
                client.download_file(bad_remote)

        # 超限流式下载立即截停报错且不 OOM
        with pytest.raises(ValueError, match="上限"):
            client.download_file("documents/huge.bin", max_bytes=1024)

        # 下载 500 错误必须彻底脱敏 bot_token
        mock.fail_download_500 = True
        with pytest.raises(TelegramAPIError) as exc_dl:
            client.download_file("documents/report.txt")
        assert secret_token not in str(exc_dl.value)
        mock.fail_download_500 = False

        # multipart 编码器支持 UTF-8 文件名且不注入 CRLF
        body, ct = encode_multipart_form(
            {"chat_id": "12345", "caption": "中文说明"},
            file_field="document",
            filename='年度 报告"2026\r\n.pdf',
            file_bytes=b"%PDF-1.4\nbody",
            media_type="application/pdf",
        )
        assert ct.startswith("multipart/form-data; boundary=")
        fields, files = _parse_multipart_body(ct, body)
        assert fields == {"chat_id": "12345", "caption": "中文说明"}
        assert files["document"]["content"] == b"%PDF-1.4\nbody"
        assert files["document"]["content_type"] == "application/pdf"
        assert "年度_报告_2026.pdf" in str(files["document"]["filename"])

        # send_document 与 send_photo 真实走本地回环 multipart 上传
        doc_path = tmp_path / "中文报告.txt"
        doc_path.write_text("测试文档正文", encoding="utf-8")
        pic_path = tmp_path / "chart.png"
        pic_path.write_bytes(_PNG_BYTES)

        res_doc = client.send_document("12345", doc_path, caption="请查收报告")
        assert res_doc["message_id"] == 1
        assert mock.sent_documents[0]["fields"] == {"chat_id": "12345", "caption": "请查收报告"}
        doc_part = mock.sent_documents[0]["files"]["document"]
        assert doc_part["content"] == "测试文档正文".encode("utf-8")
        assert doc_part["filename"] == "中文报告.txt"
        assert b"filename*=UTF-8''" in mock.sent_documents[0]["raw_body"]

        res_pic = client.send_photo("12345", pic_path, caption="统计图表")
        assert res_pic["message_id"] == 1
        pic_part = mock.sent_photos[0]["files"]["photo"]
        assert pic_part["content"] == _PNG_BYTES
        assert pic_part["content_type"] == "image/png"

        # 拒绝空文件、符号链接、FIFO 与超限图片
        empty_file = tmp_path / "empty.txt"
        empty_file.write_bytes(b"")
        sym_file = tmp_path / "sym.txt"
        os.symlink(doc_path, sym_file)
        fifo_file = tmp_path / "pipe.fifo"
        os.mkfifo(fifo_file)
        for bad_local in (empty_file, sym_file, fifo_file, tmp_path):
            with pytest.raises(ValueError):
                client.send_document("12345", bad_local)

        # 上传 500 错误必须彻底脱敏 bot_token；代理账密报错也必须彻底脱敏
        mock.fail_send_document_500 = True
        with pytest.raises(TelegramAPIError) as exc_up:
            client.send_document("12345", doc_path)
        assert secret_token not in str(exc_up.value)
        mock.fail_send_document_500 = False

        proxy_client = TelegramClient(
            secret_token,
            api_base="http://api.telegram.invalid",
            proxy_url="http://alice:p%40ssSecret99@127.0.0.1:1",
            timeout=1.0,
        )
        assert "p@ssSecret99" not in proxy_client._redact("boom p@ssSecret99 and p%40ssSecret99")
        assert "p%40ssSecret99" not in proxy_client._redact("boom p@ssSecret99 and p%40ssSecret99")
        with pytest.raises(TelegramAPIError) as exc_proxy:
            proxy_client.download_file("documents/report.txt")
        assert secret_token not in str(exc_proxy.value)
        assert "p%40ssSecret99" not in str(exc_proxy.value)
        assert "p@ssSecret99" not in str(exc_proxy.value)
        with pytest.raises(TelegramAPIError) as exc_proxy_up:
            proxy_client.send_document("12345", doc_path)
        assert secret_token not in str(exc_proxy_up.value)
        assert "p%40ssSecret99" not in str(exc_proxy_up.value)
        assert "p@ssSecret99" not in str(exc_proxy_up.value)
        with pytest.raises(ValueError, match="file_id"):
            client.get_file("   ")
        assert TELEGRAM_MAX_PHOTO_BYTES == 10 * 1024 * 1024
    finally:
        mock.close()


# 测试 TelegramBotRunner 入站文档/无说明图片落盘、超限前置拦截、下载异常不崩溃及 send_file 出站回传与图片降级
def test_telegram_bot_inbound_attachments_and_outbound_send_file_loop(tmp_path: Path) -> None:
    secret_token = "112233:SECRET-BOT-KEY-ABCDEFGH"
    mock = _MockTelegramMediaServer(secret_token)
    data_root = tmp_path / "data"
    ws = data_root / "workspace"
    ws.mkdir(parents=True)
    (ws / "summary.txt").write_text("这是生成好的摘要文件", encoding="utf-8")
    (ws / "plot.png").write_bytes(_PNG_BYTES)

    mock.files_by_id["f-doc"] = {"file_id": "f-doc", "file_path": "docs/spec.txt", "file_size": 15}
    mock.file_bytes_by_path["docs/spec.txt"] = "需求文档内容".encode("utf-8")
    mock.files_by_id["f-photo-lg"] = {
        "file_id": "f-photo-lg",
        "file_path": "photos/big.jpg",
        "file_size": len(_JPEG_BYTES),
    }
    mock.file_bytes_by_path["photos/big.jpg"] = _JPEG_BYTES

    llm = _ScriptedAttachmentLLM(
        [
            # 第 1 轮：接收带说明文档后，调用 send_file 回传 summary.txt 与 plot.png
            [
                (
                    "",
                    [
                        ToolCall(
                            id="c1",
                            name="send_file",
                            arguments=json.dumps({"path": "summary.txt", "caption": "摘要文档"}),
                        ),
                        ToolCall(
                            id="c2",
                            name="send_file",
                            arguments=json.dumps({"path": "plot.png", "caption": "图表"}),
                        ),
                    ],
                ),
                ("已为你处理完文档并发回摘要和图表。", []),
            ],
            # 第 2 轮：接收无说明纯图片，触发 sendPhoto HTTP 400 维度错自动降级 sendDocument
            [
                (
                    "",
                    [
                        ToolCall(
                            id="c3",
                            name="send_file",
                            arguments=json.dumps({"path": "plot.png", "caption": "降级图"}),
                        ),
                    ],
                ),
                ("已收到图片并回传处理结果。", []),
            ],
            # 第 3 轮：sendPhoto 返回 HTTP 429 限流时严禁重复上传回退 sendDocument，仅脱敏报错
            [
                (
                    "",
                    [
                        ToolCall(
                            id="c4",
                            name="send_file",
                            arguments=json.dumps({"path": "plot.png", "caption": "限流图"}),
                        ),
                    ],
                ),
                ("准备发送图表。", []),
            ],
            # 第 4 轮：前置超限拒绝与下载报错后，后续普通文本消息仍能正常对话（轮询线程不崩）
            [("服务依然健康运行。", [])],
        ]
    )
    app = AssistantApp(
        data_root=data_root,
        config_path=REPO_ROOT / "config" / "tools.json",
        project_root=REPO_ROOT,
        llm=llm,
        auto_consolidate=False,
        auto_compact=False,
    )
    client = TelegramClient(secret_token, api_base=mock.base_url, timeout=5.0)
    cfg = TelegramBotConfig(bot_token=secret_token, allowed_chat_id="4242", api_base=mock.base_url)
    runner = TelegramBotRunner(app=app, client=client, config=cfg)

    try:
        # 解析器检查：选择最大尺寸 photo 并支持无说明
        parsed_photo = parse_telegram_incoming_message(
            {
                "photo": [
                    {"file_id": "f-photo-sm", "width": 100, "height": 100, "file_size": 500},
                    {"file_id": "f-photo-lg", "width": 1280, "height": 720, "file_size": len(_JPEG_BYTES)},
                ]
            }
        )
        assert parsed_photo is not None
        assert parsed_photo.text == ""
        assert len(parsed_photo.attachments) == 1
        assert parsed_photo.attachments[0].file_id == "f-photo-lg"

        # 1) 入站文档 + caption，验证落盘与出站 sendDocument + sendPhoto
        runner.handle_update(
            {
                "update_id": 1,
                "message": {
                    "chat": {"id": 4242},
                    "caption": "请总结这个文件",
                    "document": {
                        "file_id": "f-doc",
                        "file_name": "需求.txt",
                        "mime_type": "text/plain",
                        "file_size": 18,
                    },
                },
            }
        )
        assert _wait_until(lambda: len(mock.sent_documents) == 1 and len(mock.sent_photos) == 1)
        assert "请总结这个文件" in llm.seen_user_texts[0]
        assert "data/workspace/uploads/" in llm.seen_user_texts[0]
        assert mock.sent_documents[0]["fields"]["caption"] == "摘要文档"
        assert mock.sent_photos[0]["fields"]["caption"] == "图表"
        uploaded_files = list((ws / "uploads").rglob("*_需求.txt"))
        assert len(uploaded_files) == 1 and uploaded_files[0].read_text(encoding="utf-8") == "需求文档内容"

        # 2) 无说明图片入站 + sendPhoto 报 400 维度错自动降级为 sendDocument
        mock.fail_send_photo_status = 400
        runner.handle_update(
            {
                "update_id": 2,
                "message": {
                    "chat": {"id": 4242},
                    "photo": [
                        {"file_id": "f-photo-sm", "width": 100, "height": 100, "file_size": 500},
                        {"file_id": "f-photo-lg", "width": 1280, "height": 720, "file_size": len(_JPEG_BYTES)},
                    ],
                },
            }
        )
        assert _wait_until(lambda: len(mock.sent_documents) == 2)
        assert "data/workspace/uploads/" in llm.seen_user_texts[1]
        assert mock.sent_documents[1]["fields"]["caption"] == "降级图"
        assert mock.sent_documents[1]["files"]["document"]["content"] == _PNG_BYTES

        # 2b) sendPhoto 返回 429 限流时绝不二次上传降级 sendDocument，而是向用户发送脱敏错误提示
        mock.fail_send_photo_status = 429
        msg_count_before = len(mock.sent_messages)
        runner.handle_update(
            {
                "update_id": 20,
                "message": {"chat": {"id": 4242}, "text": "发图表"},
            }
        )
        assert _wait_until(lambda: len(mock.sent_messages) >= msg_count_before + 2)
        assert len(mock.sent_documents) == 2
        assert "发送文件 plot.png 失败" in str(mock.sent_messages[-1]["text"])
        assert secret_token not in str(mock.sent_messages[-1]["text"])
        mock.fail_send_photo_status = None

        # 3) 超大入站文档在调用 getFile/download 前即被拒绝（不消耗带宽/内存）
        gf_before, dl_before = mock.get_file_calls, mock.download_calls
        msg_count_before = len(mock.sent_messages)
        runner.handle_update(
            {
                "update_id": 3,
                "message": {
                    "chat": {"id": 4242},
                    "document": {
                        "file_id": "f-huge",
                        "file_name": "huge.zip",
                        "file_size": MAX_ATTACHMENT_BYTES + 1,
                    },
                },
            }
        )
        assert _wait_until(lambda: len(mock.sent_messages) > msg_count_before)
        assert mock.get_file_calls == gf_before
        assert mock.download_calls == dl_before
        assert "上限" in str(mock.sent_messages[-1]["text"])

        # 4) 下载 500 故障：向用户发送脱敏报错，绝不泄漏 bot_token 且不崩溃
        mock.fail_download_500 = True
        msg_count_before = len(mock.sent_messages)
        runner.handle_update(
            {
                "update_id": 4,
                "message": {
                    "chat": {"id": 4242},
                    "document": {
                        "file_id": "f-doc",
                        "file_name": "fail.txt",
                        "file_size": 10,
                    },
                },
            }
        )
        assert _wait_until(lambda: len(mock.sent_messages) > msg_count_before)
        err_reply = str(mock.sent_messages[-1]["text"])
        assert "接收附件失败" in err_reply and secret_token not in err_reply
        mock.fail_download_500 = False

        # 5) 故障之后普通消息依然能正常回复
        msg_count_before = len(mock.sent_messages)
        runner.handle_update(
            {
                "update_id": 5,
                "message": {"chat": {"id": 4242}, "text": "还在吗？"},
            }
        )
        assert _wait_until(lambda: len(mock.sent_messages) > msg_count_before)
        assert "健康运行" in str(mock.sent_messages[-1]["text"])
    finally:
        runner.stop()
        app.close()
        mock.close()
