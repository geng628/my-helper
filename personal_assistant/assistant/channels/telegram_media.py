"""Layer 3 Telegram 入站消息解析、连通性/Chat ID 探测与附件收发辅助模块。"""
from __future__ import annotations

import asyncio
import re
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from personal_assistant.assistant.attachments import (
    MAX_ATTACHMENT_BYTES,
    AttachmentMeta,
    OutboundFile,
    build_inbound_attachments_prompt,
    open_workspace_file,
    save_uploaded_bytes,
)
from personal_assistant.assistant.channels.telegram_config import (
    DEFAULT_TELEGRAM_API_BASE,
    TelegramStoredConfig,
    resolve_telegram_connection_params,
)
from personal_assistant.assistant.events import EventBus, InboundMessage
from personal_assistant.assistant.telegram_client import (
    TELEGRAM_MAX_PHOTO_BYTES,
    TelegramAPIError,
    TelegramClient,
    redact_telegram_secrets,
)

_CHAT_ID_RE = re.compile(r"-?\d+", re.ASCII)
_TELEGRAM_PHOTO_MIMES = frozenset({"image/png", "image/jpeg", "image/webp"})
_DETECT_CHAT_UPDATE_TYPES: tuple[str, ...] = ("message", "edited_message", "channel_post")

TelegramClientFactory = Callable[[str, str, str, float], TelegramClient]

__all__ = [
    "TelegramClientFactory",
    "TelegramIncomingAttachment",
    "TelegramIncomingMessage",
    "default_telegram_client_factory",
    "deliver_telegram_outbound_files",
    "detect_telegram_chat_id",
    "download_and_dispatch_telegram_inbound",
    "download_telegram_inbound_attachments",
    "enqueue_telegram_inbound_attachments",
    "extract_telegram_chat_id",
    "find_oversized_telegram_attachment",
    "parse_telegram_incoming_message",
    "probe_telegram_chat_id",
    "probe_telegram_connection",
    "test_telegram_connection",
]


# 从聊天对象中严格提取规范数字字符串 chat_id（显式拒绝 None 与 bool，防止字符串化误匹配）
def extract_telegram_chat_id(chat: Mapping[str, object]) -> str | None:
    raw = chat.get("id")
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return str(raw)
    if isinstance(raw, str):
        clean = raw.strip()
        return clean if _CHAT_ID_RE.fullmatch(clean) else None
    return None


# 从 Telegram 字典中安全提取非负整数字节数（忽略 bool 与非法类型）
def _parse_optional_file_size(raw: object) -> int | None:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        return None
    return raw


# 格式化 Telegram 聊天展示名称（优先群名，其次姓名，再回退 @username）
def _format_telegram_chat_name(chat: Mapping[str, object]) -> str:
    title = str(chat.get("title") or "").strip()
    if title:
        return title
    first = str(chat.get("first_name") or "").strip()
    last = str(chat.get("last_name") or "").strip()
    full = " ".join(part for part in (first, last) if part)
    if full:
        return full
    username = str(chat.get("username") or "").strip()
    return f"@{username}" if username else ""


# 从单条 Telegram update 对象提取受支持消息承载字段中的合法整数 chat.id 与展示名（显式拒绝 bool）
def _extract_chat_candidate(
    update: Mapping[str, object],
    *,
    private_only: bool,
) -> tuple[str, str, str] | None:
    for key in _DETECT_CHAT_UPDATE_TYPES:
        node = update.get(key)
        if not isinstance(node, Mapping):
            continue
        chat = node.get("chat")
        if not isinstance(chat, Mapping):
            continue
        raw_id = chat.get("id")
        if isinstance(raw_id, bool) or not isinstance(raw_id, int):
            continue
        if private_only and chat.get("type") != "private":
            continue
        username = str(chat.get("username") or "").strip()
        return str(raw_id), _format_telegram_chat_name(chat), username
    return None


# 单条 Telegram 入站附件描述符（文档或最大尺寸图片）
@dataclass(frozen=True, slots=True)
class TelegramIncomingAttachment:
    kind: Literal["document", "photo"]
    file_id: str
    filename: str
    media_type: str = ""
    file_size: int | None = None


# 已解析并归类的授权用户入站消息（支持纯文本、图文混排或无说明纯附件）
@dataclass(frozen=True, slots=True)
class TelegramIncomingMessage:
    text: str = ""
    attachments: tuple[TelegramIncomingAttachment, ...] = ()


# 解析 Telegram message 字典中的文本/说明文字、document 与最大尺寸 photo（支持无说明纯附件）
def parse_telegram_incoming_message(message: Mapping[str, object]) -> TelegramIncomingMessage | None:
    raw_text = message.get("text")
    raw_caption = message.get("caption")
    text = raw_text.strip() if isinstance(raw_text, str) else ""
    if not text and isinstance(raw_caption, str):
        text = raw_caption.strip()

    attachments: list[TelegramIncomingAttachment] = []
    doc = message.get("document")
    if isinstance(doc, Mapping):
        file_id = str(doc.get("file_id") or "").strip()
        if file_id:
            attachments.append(
                TelegramIncomingAttachment(
                    kind="document",
                    file_id=file_id,
                    filename=str(doc.get("file_name") or "").strip() or "document.bin",
                    media_type=str(doc.get("mime_type") or "").strip(),
                    file_size=_parse_optional_file_size(doc.get("file_size")),
                )
            )

    raw_photos = message.get("photo")
    if isinstance(raw_photos, list):
        candidates = [
            item
            for item in raw_photos
            if isinstance(item, Mapping) and str(item.get("file_id") or "").strip()
        ]
        if candidates:
            # 选取最高分辨率（优先最大像素面积，其次最大 file_size）的图片条目
            best = max(
                candidates,
                key=lambda item: (
                    (_parse_optional_file_size(item.get("width")) or 0)
                    * (_parse_optional_file_size(item.get("height")) or 0),
                    _parse_optional_file_size(item.get("file_size")) or 0,
                ),
            )
            attachments.append(
                TelegramIncomingAttachment(
                    kind="photo",
                    file_id=str(best.get("file_id") or "").strip(),
                    filename="photo.jpg",
                    media_type="image/jpeg",
                    file_size=_parse_optional_file_size(best.get("file_size")),
                )
            )

    if not text and not attachments:
        return None
    return TelegramIncomingMessage(text=text, attachments=tuple(attachments))


# 默认 TelegramClient 构造工厂（封装标准 httpx 异步客户端构造）
def default_telegram_client_factory(
    bot_token: str,
    api_base: str,
    proxy_url: str,
    timeout: float,
) -> TelegramClient:
    return TelegramClient(
        bot_token,
        api_base=api_base,
        proxy_url=proxy_url,
        timeout=timeout,
    )


# 纯异步只读探测 Telegram 最新 Chat ID（getUpdates offset=None timeout=0，优先私聊，全链路脱敏）
async def detect_telegram_chat_id(
    bot_token: str,
    *,
    proxy_url: str = "",
    api_base: str = DEFAULT_TELEGRAM_API_BASE,
    client_factory: TelegramClientFactory | None = None,
) -> dict[str, object]:
    raw_token = str(bot_token or "").strip()
    if not raw_token:
        return {
            "ok": False,
            "chat_id": "",
            "chat_name": "",
            "username": "",
            "error": "请先填写 Bot Token，再点击「自动获取 Chat ID」。",
        }
    factory = client_factory or default_telegram_client_factory
    try:
        async with factory(raw_token, api_base, proxy_url, 10.0) as client:
            updates = await client.get_updates(
                offset=None,
                timeout=0,
                limit=20,
                allowed_updates=_DETECT_CHAT_UPDATE_TYPES,
            )
    except TelegramAPIError as exc:
        if exc.status_code == 409:
            return {
                "ok": False,
                "chat_id": "",
                "chat_name": "",
                "username": "",
                "error": (
                    "检测到该机器人正在被其他轮询实例占用（HTTP 409 冲突）："
                    "请先停用已开启的 Telegram 轮询或 webhook，再点击「自动获取 Chat ID」。"
                ),
            }
        safe_err = redact_telegram_secrets(
            str(exc), bot_token=raw_token, proxy_url=proxy_url, api_base=api_base
        )
        return {
            "ok": False,
            "chat_id": "",
            "chat_name": "",
            "username": "",
            "error": safe_err,
        }
    except ValueError as exc:
        safe_err = redact_telegram_secrets(
            str(exc), bot_token=raw_token, proxy_url=proxy_url, api_base=api_base
        )
        return {
            "ok": False,
            "chat_id": "",
            "chat_name": "",
            "username": "",
            "error": safe_err,
        }

    for private_only in (True, False):
        for update in reversed(updates):
            if not isinstance(update, Mapping):
                continue
            found = _extract_chat_candidate(update, private_only=private_only)
            if found is not None:
                cid, chat_name, username = found
                return {
                    "ok": True,
                    "chat_id": cid,
                    "chat_name": chat_name,
                    "username": username,
                    "error": "",
                }

    return {
        "ok": False,
        "chat_id": "",
        "chat_name": "",
        "username": "",
        "error": (
            "还没收到你给机器人发的消息：请先在 Telegram 打开你自己的机器人点 Start 并随便发一句 hi，"
            "然后再点一次「自动获取」。"
        ),
    }


# 纯异步非侵入连通测试：调用 getMe 并可选发送测试消息，异常与代理账密严格全链路脱敏
async def test_telegram_connection(
    *,
    bot_token: str,
    allowed_chat_id: str = "",
    proxy_url: str = "",
    api_base: str = DEFAULT_TELEGRAM_API_BASE,
    send_test_message: bool = False,
    client_factory: TelegramClientFactory | None = None,
) -> dict[str, object]:
    raw_token = str(bot_token or "").strip()
    clean_chat_id = str(allowed_chat_id or "").strip()
    bot_id: object = None
    bot_username = ""
    bot_first_name = ""
    factory = client_factory or default_telegram_client_factory
    try:
        if clean_chat_id and not _CHAT_ID_RE.fullmatch(clean_chat_id):
            raise ValueError(
                f"TELEGRAM_ALLOWED_CHAT_ID 必须是有效的 Telegram 数字会话 ID：{allowed_chat_id!r}"
            )
        async with factory(raw_token, api_base, proxy_url, 10.0) as client:
            me = await client.get_me()
            bot_id = me.get("id")
            bot_username = str(me.get("username") or "")
            bot_first_name = str(me.get("first_name") or "")
            sent_ok = False
            if send_test_message and clean_chat_id:
                await client.send_message(clean_chat_id, "My Helper v2 Telegram 连接测试成功。")
                sent_ok = True
            return {
                "ok": True,
                "bot_id": bot_id,
                "bot_username": bot_username,
                "bot_first_name": bot_first_name,
                "test_message_sent": sent_ok,
                "error": "",
            }
    except (ValueError, TelegramAPIError) as exc:
        safe_err = redact_telegram_secrets(
            str(exc), bot_token=raw_token, proxy_url=proxy_url, api_base=api_base
        )
        return {
            "ok": False,
            "bot_id": bot_id,
            "bot_username": bot_username,
            "bot_first_name": bot_first_name,
            "test_message_sent": False,
            "error": safe_err,
        }


# 对探测返回结果中的错误字段叠加已保存配置凭据的二次脱敏
def _redact_probe_error(
    result: dict[str, object],
    saved: TelegramStoredConfig | None,
) -> dict[str, object]:
    if saved is not None and isinstance(result.get("error"), str) and result["error"]:
        result["error"] = redact_telegram_secrets(
            result["error"],
            bot_token=saved.bot_token,
            proxy_url=saved.proxy_url,
            api_base=saved.api_base,
        )
    return result


# 结合已存配置防令牌跨源转发守卫执行连通性探测并对双份凭据全脱敏
async def probe_telegram_connection(
    *,
    saved: TelegramStoredConfig | None,
    bot_token: str = "",
    allowed_chat_id: str = "",
    proxy_url: str | None = None,
    api_base: str = "",
    send_test_message: bool = False,
    client_factory: TelegramClientFactory | None = None,
) -> dict[str, object]:
    effective_token, effective_proxy, effective_api = resolve_telegram_connection_params(
        saved,
        bot_token=bot_token,
        proxy_url=proxy_url,
        api_base=api_base,
    )
    effective_chat_id = str(allowed_chat_id or "").strip() or (
        saved.allowed_chat_id if saved is not None else ""
    )
    result = await test_telegram_connection(
        bot_token=effective_token,
        allowed_chat_id=effective_chat_id,
        proxy_url=effective_proxy,
        api_base=effective_api,
        send_test_message=send_test_message,
        client_factory=client_factory,
    )
    return _redact_probe_error(result, saved)


# 结合已存配置与运行态防 409 冲突守卫执行 Chat ID 自动识别并全脱敏
async def probe_telegram_chat_id(
    *,
    saved: TelegramStoredConfig | None,
    running_config: TelegramStoredConfig | None,
    is_running: bool,
    bot_token: str = "",
    proxy_url: str | None = None,
    api_base: str = "",
    client_factory: TelegramClientFactory | None = None,
) -> dict[str, object]:
    effective_token, effective_proxy, effective_api = resolve_telegram_connection_params(
        saved,
        bot_token=bot_token,
        proxy_url=proxy_url,
        api_base=api_base,
    )
    if (
        is_running
        and running_config is not None
        and effective_token
        and running_config.bot_token == effective_token
    ):
        return {
            "ok": False,
            "chat_id": running_config.allowed_chat_id,
            "chat_name": "",
            "username": "",
            "error": (
                f"当前机器人正在主动值班轮询中（已绑定 chat_id：{running_config.allowed_chat_id}），"
                "无法同时调用 getUpdates；如需重新自动获取，请先取消勾选「启用」并保存停用后再试。"
            ),
        }
    result = await detect_telegram_chat_id(
        effective_token,
        proxy_url=effective_proxy,
        api_base=effective_api,
        client_factory=client_factory,
    )
    return _redact_probe_error(result, saved)


# 在触发后台下载前快速预检入站附件元信息是否已明显超过 20 MiB 大小上限
def find_oversized_telegram_attachment(
    attachments: tuple[TelegramIncomingAttachment, ...],
) -> TelegramIncomingAttachment | None:
    for att in attachments:
        if att.file_size is not None and att.file_size > MAX_ATTACHMENT_BYTES:
            return att
    return None


# 预检大小上限后异步下载 Telegram 入站附件并原子落盘至工作区 uploads/
async def download_telegram_inbound_attachments(
    client: TelegramClient,
    workspace_dir: Path,
    attachments: tuple[TelegramIncomingAttachment, ...],
) -> list[AttachmentMeta]:
    saved: list[AttachmentMeta] = []
    for att in attachments:
        if att.file_size is not None and att.file_size > MAX_ATTACHMENT_BYTES:
            raise ValueError(
                f"附件 {att.filename} 大小（{att.file_size} 字节）超过 20 MiB 上限，已拒绝下载。"
            )
        file_info = await client.get_file(att.file_id)
        info_size = _parse_optional_file_size(file_info.get("file_size"))
        if info_size is not None and info_size > MAX_ATTACHMENT_BYTES:
            raise ValueError(
                f"附件 {att.filename} 大小（{info_size} 字节）超过 20 MiB 上限，已拒绝下载。"
            )
        remote_path = str(file_info.get("file_path") or "").strip()
        raw = await client.download_file(remote_path, max_bytes=MAX_ATTACHMENT_BYTES)
        effective_name = att.filename
        if att.kind == "photo":
            remote_name = Path(remote_path).name
            if remote_name:
                effective_name = remote_name
        meta = save_uploaded_bytes(
            workspace_dir,
            raw,
            filename=effective_name,
            media_type=att.media_type,
            max_bytes=MAX_ATTACHMENT_BYTES,
        )
        saved.append(meta)
    return saved


# 后台下载入站附件并向 EventBus 发布 InboundMessage（异常全脱敏不拖垮轮询，/stop 可随时打断）
async def download_and_dispatch_telegram_inbound(
    *,
    incoming: TelegramIncomingMessage,
    cfg: TelegramStoredConfig,
    bus: EventBus,
    channel_id: str,
    download_fn: Callable[[tuple[TelegramIncomingAttachment, ...]], Awaitable[list[AttachmentMeta]]],
    is_stopping: Callable[[], bool],
    redact: Callable[[str], str],
    log: Callable[[str], None],
    safe_deliver: Callable[[str], Awaitable[None]],
) -> None:
    try:
        saved = await download_fn(incoming.attachments)
    except asyncio.CancelledError:
        if not is_stopping():
            await safe_deliver("已停止本次生成。")
        raise
    except (ValueError, TelegramAPIError) as exc:
        safe_err = redact(str(exc))
        log(f"接收附件失败：{safe_err}")
        await safe_deliver(f"接收附件失败：{safe_err}")
        return

    if is_stopping() or bus.closed:
        return
    turn_text = build_inbound_attachments_prompt(saved, incoming.text)
    await bus.publish(
        InboundMessage(
            chat_id=cfg.chat_id,
            channel_id=channel_id,
            text=turn_text,
            attachments=tuple(saved),
            correlation_id=uuid.uuid4().hex,
        )
    )


# 预检超限附件并在合规时登记后台下载与总线派发任务（零带宽拦截明显超限文件）
async def enqueue_telegram_inbound_attachments(
    *,
    incoming: TelegramIncomingMessage,
    cfg: TelegramStoredConfig,
    bus: EventBus,
    channel_id: str,
    inbound_tasks: set[asyncio.Task[None]],
    download_fn: Callable[[tuple[TelegramIncomingAttachment, ...]], Awaitable[list[AttachmentMeta]]],
    is_stopping: Callable[[], bool],
    redact: Callable[[str], str],
    log: Callable[[str], None],
    safe_deliver: Callable[[str], Awaitable[None]],
) -> None:
    oversized = find_oversized_telegram_attachment(incoming.attachments)
    if oversized is not None:
        msg = (
            f"接收附件失败：附件 {oversized.filename} 大小（{oversized.file_size} 字节）"
            "超过 20 MiB 上限，已拒绝下载。"
        )
        log(msg)
        await safe_deliver(msg)
        return
    task = asyncio.create_task(
        download_and_dispatch_telegram_inbound(
            incoming=incoming,
            cfg=cfg,
            bus=bus,
            channel_id=channel_id,
            download_fn=download_fn,
            is_stopping=is_stopping,
            redact=redact,
            log=log,
            safe_deliver=safe_deliver,
        ),
        name=f"telegram-inbound-attachment:{cfg.allowed_chat_id}",
    )
    inbound_tasks.add(task)
    task.add_done_callback(inbound_tasks.discard)


# 将本轮 send_file 收集到的出站文件逐个经零 TOCTOU 打开并回传（仅 sendPhoto 400 降级 sendDocument）
async def deliver_telegram_outbound_files(
    client: TelegramClient,
    cfg: TelegramStoredConfig,
    files: tuple[OutboundFile, ...],
    *,
    workspace_dir: Path,
    data_root: Path,
    is_stopping: Callable[[], bool],
    redact: Callable[[str], str],
    log: Callable[[str], None],
    safe_deliver: Callable[[str], Awaitable[None]],
) -> None:
    for item in files:
        if is_stopping():
            return
        rel_path = str(item.rel_path or "").strip()
        caption = str(item.caption or "").strip()
        if not rel_path:
            continue
        try:
            stream, outbound = open_workspace_file(
                workspace_dir,
                rel_path,
                caption=caption,
                max_bytes=MAX_ATTACHMENT_BYTES,
                data_root=data_root,
            )
            with stream:
                is_photo = (
                    outbound.media_type in _TELEGRAM_PHOTO_MIMES
                    and 0 < outbound.size_bytes <= TELEGRAM_MAX_PHOTO_BYTES
                )
                if is_photo:
                    try:
                        await client.send_photo(
                            cfg.allowed_chat_id,
                            stream,
                            caption=outbound.caption,
                            filename=outbound.filename,
                        )
                    except TelegramAPIError as photo_exc:
                        if photo_exc.status_code != 400:
                            raise
                        log(f"sendPhoto 返回 400（将回退 sendDocument）：{photo_exc}")
                        stream.seek(0)
                        await client.send_document(
                            cfg.allowed_chat_id,
                            stream,
                            caption=outbound.caption,
                            filename=outbound.filename,
                        )
                else:
                    await client.send_document(
                        cfg.allowed_chat_id,
                        stream,
                        caption=outbound.caption,
                        filename=outbound.filename,
                    )
        except asyncio.CancelledError:
            raise
        except (ValueError, TelegramAPIError) as exc:
            safe_err = redact(str(exc))
            log(f"回传文件失败（{rel_path}）：{safe_err}")
            await safe_deliver(f"发送文件 {Path(rel_path).name} 失败：{safe_err}")
