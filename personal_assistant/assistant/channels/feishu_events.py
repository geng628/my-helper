"""飞书入站消息解析、斜杠命令与入站派发辅助模块（从 FeishuChannel 拆分以保持高内聚）。"""
from __future__ import annotations

import asyncio
import contextlib
import json
import re
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal

from personal_assistant.ai import NoopModelClient
from personal_assistant.assistant.app import AssistantApp
from personal_assistant.assistant.attachments import (
    AttachmentMeta, build_inbound_attachments_prompt, save_uploaded_bytes,
)
from personal_assistant.assistant.channels.feishu_client import FeishuAPIError, FeishuClient
from personal_assistant.assistant.channels.feishu_config import FeishuStoredConfig
from personal_assistant.assistant.events import (
    EventBus, InboundMessage, StateChanged, TurnAbortRequested,
)
from personal_assistant.assistant.scheduler import format_jobs_list

_CHANNEL_ID = "feishu"
_MENTION_RE = re.compile(r"@_user_\d+\s*")
_HELP_TEXT = (
    "可用命令：\n/help - 查看命令说明\n/stop - 中止当前回复并清空排队消息\n"
    "/brief [on [时间] [主题] | off] - 查看、开启或关闭个性化早报\n"
    "/status - 查看当前状态与用量\n/jobs [all | cancel <id>] - 查看或取消定时任务\n"
    "/gmail [check | on | list | off] - 自检与重要未读邮件提醒\n"
    "/model [名称] - 查看或热切换模型\n/memory - 查看记忆索引\n"
    "/new - 开启新对话（旧记录保留可检索）\n/refresh - 刷新系统提示词并重置压缩状态"
)

__all__ = [
    "FeishuIncomingAttachment", "FeishuIncomingMessage",
    "dispatch_feishu_inbound", "dispatch_feishu_slash_command", "parse_feishu_event",
]


# 飞书入站消息解析后的单个媒体附件描述
@dataclass(frozen=True, slots=True)
class FeishuIncomingAttachment:
    resource_type: Literal["image", "file"]
    file_key: str
    filename: str
    media_type: str = ""


# 飞书入站消息归一化结构（支持文本、富文本、图片、文件及图文混排）
@dataclass(frozen=True, slots=True)
class FeishuIncomingMessage:
    message_id: str
    open_id: str
    text: str = ""
    attachments: tuple[FeishuIncomingAttachment, ...] = ()


# 提取 post 富文本结构中的正文与内嵌图片（兼容带语言包装与裸结构）
def _parse_post_content(raw: dict[str, object]) -> tuple[str, list[FeishuIncomingAttachment]]:
    node: dict[str, object] = raw
    if "content" not in node:
        for lang in ("zh_cn", "en_us"):
            cand = node.get(lang)
            if isinstance(cand, dict):
                node = cand
                break
    lines: list[str] = []
    title = str(node.get("title") or "").strip()
    if title:
        lines.append(title)
    atts: list[FeishuIncomingAttachment] = []
    rows = node.get("content")
    if isinstance(rows, list):
        for row in rows:
            if not isinstance(row, list):
                continue
            seg_parts: list[str] = []
            for item in row:
                if not isinstance(item, dict):
                    continue
                tag = str(item.get("tag") or "")
                if tag in {"text", "a"}:
                    seg_parts.append(str(item.get("text") or ""))
                elif tag == "img" and str(item.get("image_key") or "").strip():
                    ikey = str(item["image_key"]).strip()
                    atts.append(
                        FeishuIncomingAttachment("image", ikey, f"{ikey}.png", "image/png")
                    )
            joined = "".join(seg_parts).strip()
            if joined:
                lines.append(joined)
    return _MENTION_RE.sub("", "\n".join(lines)).strip(), atts


# 解析飞书 im.message.receive_v1 事件载荷并过滤非用户/非私聊消息
def parse_feishu_event(
    payload: dict[str, object],
) -> tuple[str, str, FeishuIncomingMessage | None]:
    header = payload.get("header") if isinstance(payload.get("header"), dict) else {}
    event_id = str(header.get("event_id") or "").strip()
    if str(header.get("event_type") or "") != "im.message.receive_v1":
        return event_id, "", None
    event = payload.get("event") if isinstance(payload.get("event"), dict) else {}
    sender = event.get("sender") if isinstance(event.get("sender"), dict) else {}
    if str(sender.get("sender_type") or "") != "user":
        return event_id, "", None
    sender_id = sender.get("sender_id") if isinstance(sender.get("sender_id"), dict) else {}
    open_id = str(sender_id.get("open_id") or "").strip()
    message = event.get("message") if isinstance(event.get("message"), dict) else {}
    msg_id = str(message.get("message_id") or "").strip()
    if not open_id or not msg_id or str(message.get("chat_type") or "") != "p2p":
        return event_id, msg_id, None
    msg_type = str(message.get("message_type") or "")
    try:
        content = json.loads(str(message.get("content") or "{}"))
    except json.JSONDecodeError:
        return event_id, msg_id, None
    if not isinstance(content, dict):
        return event_id, msg_id, None
    text = ""
    atts: list[FeishuIncomingAttachment] = []
    if msg_type == "text":
        text = _MENTION_RE.sub("", str(content.get("text") or "")).strip()
    elif msg_type == "post":
        text, atts = _parse_post_content(content)
    elif msg_type == "image" and str(content.get("image_key") or "").strip():
        ikey = str(content["image_key"]).strip()
        atts.append(FeishuIncomingAttachment("image", ikey, f"{ikey}.png", "image/png"))
    elif msg_type in {"file", "media", "audio"} and str(content.get("file_key") or "").strip():
        fkey = str(content["file_key"]).strip()
        fname = str(content.get("file_name") or f"{fkey}.bin").strip() or f"{fkey}.bin"
        atts.append(FeishuIncomingAttachment("file", fkey, fname))
    if not text and not atts:
        return event_id, msg_id, None
    return event_id, msg_id, FeishuIncomingMessage(msg_id, open_id, text, tuple(atts))


# 分发单条已授权飞书用户的斜杠命令（/stop 经总线发中止信号绝不绕过总线）
async def dispatch_feishu_slash_command(
    app: AssistantApp, bus: EventBus | None, cfg: FeishuStoredConfig,
    text: str, cancel_inbound: Callable[[], Awaitable[int]],
) -> str:
    parts = text.strip().split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""
    if cmd in {"/start", "/help"}:
        return _HELP_TEXT
    if cmd == "/stop":
        cancelled = await cancel_inbound()
        was_busy = app.is_session_busy(cfg.chat_id) or cancelled > 0
        if bus is not None and not bus.closed:
            ev = TurnAbortRequested(
                chat_id=cfg.chat_id, reason="用户在飞书发送了 /stop", clear_pending=True
            )
            await bus.publish(ev)
        return "已发送停止信号，正在中止当前生成。" if was_busy else "当前没有正在进行的回复。"
    if cmd == "/status":
        st = await app.status()
        jobs = len(app.schedule_store.list_jobs(chat_id=cfg.chat_id, active_only=True))
        llm_ready = "是" if st.get("llm_configured") else "否"
        return (
            f"状态：运行中（会话 {cfg.chat_id}）\n模型已配置：{llm_ready}\n"
            f"消息数：{st.get('messages', 0)}｜记忆文件数：{st.get('memory_files', 0)}"
            f"｜生效定时任务：{jobs}"
        )
    if cmd == "/brief":
        return await app.brief_command(cfg.chat_id, arg)
    if cmd == "/jobs":
        toks = arg.split()
        if not toks:
            active_jobs = app.schedule_store.list_jobs(chat_id=cfg.chat_id, active_only=True)
            return format_jobs_list(active_jobs, include_inactive=False)
        if toks == ["all"]:
            all_jobs = app.schedule_store.list_jobs(chat_id=cfg.chat_id, active_only=False)
            return format_jobs_list(all_jobs, include_inactive=True)
        if len(toks) == 2 and toks[0].lower() == "cancel":
            cancelled_job = app.schedule_store.cancel_job(toks[1], chat_id=cfg.chat_id)
            if bus is not None and not bus.closed:
                detail = f"cancel:{cancelled_job.job_id}"
                await bus.publish(StateChanged(scope="jobs", chat_id=cfg.chat_id, detail=detail))
            return f"已取消定时任务 `{cancelled_job.job_id}`。"
        return "用法：/jobs [all | cancel <job_id>]"
    if cmd == "/gmail":
        return await app.gmail.command(cfg.chat_id, arg)
    if cmd == "/model":
        raw_cfg = app.models_overview().get("configured")
        configured = raw_cfg if isinstance(raw_cfg, dict) else None
        if configured is None:
            return "当前尚未配置 config/models.dsl。"
        models_map = configured.get("models")
        names = sorted(models_map.keys()) if isinstance(models_map, dict) else []
        if not arg:
            current_default = configured.get("default") or "（未设置）"
            return f"当前默认模型：{current_default}\n已配置模型：{'、'.join(names)}"
        if arg not in names:
            return f"未找到模型 {arg!r}，当前可选：{'、'.join(names) or '（无）'}"
        app.reload_llm(model_name=arg)
        if bus is not None and not bus.closed:
            await bus.publish(StateChanged(scope="models", detail=arg))
        return f"已热切换当前模型为：{arg}"
    if cmd == "/memory":
        return app.memory_overview()
    if cmd == "/new":
        await cancel_inbound()
        await app.start_new_session(cfg.chat_id)
        return "已开启全新空白对话（旧记录保留可检索）。"
    if cmd == "/refresh":
        await app.reset_session_prompt(cfg.chat_id)
        return "已刷新系统提示词并重置压缩状态。"
    return f"未知命令：{cmd}\n\n{_HELP_TEXT}"


# 校验白名单、处理首次绑定引导与斜杠命令，或下载附件后向总线发布 InboundMessage
async def dispatch_feishu_inbound(
    *, app: AssistantApp, bus: EventBus | None, cfg: FeishuStoredConfig | None,
    client: FeishuClient | None, incoming: FeishuIncomingMessage,
    cancel_inbound: Callable[[], Awaitable[int]], log_fn: Callable[[str], None],
    redact_fn: Callable[[str], str],
) -> None:
    if cfg is None or client is None or bus is None or bus.closed:
        return
    if not cfg.allowed_open_id:
        log_fn(f"未绑定 allowed_open_id，收到私聊 open_id={incoming.open_id}（未调用模型）。")
        guide = (
            "已收到连接！请将你的 `open_id` 填入 `data/config/feishu.json` "
            f"的 `allowed_open_id` 并重启服务：\n`{incoming.open_id}`"
        )
        with contextlib.suppress(FeishuAPIError):
            await client.send_formatted_message(incoming.open_id, guide)
        return
    if incoming.open_id != cfg.allowed_open_id:
        log_fn(f"已静默拦截未授权飞书用户：open_id={incoming.open_id}")
        return
    try:
        if not incoming.attachments and incoming.text.startswith("/"):
            reply = await dispatch_feishu_slash_command(
                app, bus, cfg, incoming.text, cancel_inbound
            )
            await client.send_formatted_message(cfg.allowed_open_id, reply)
            return
        if isinstance(app.llm, NoopModelClient):
            tip = "尚未配置大模型密钥，请先在网页端或 config/models.dsl 完成配置。"
            await client.send_formatted_message(cfg.allowed_open_id, tip)
            return
        saved: list[AttachmentMeta] = []
        for att in incoming.attachments:
            raw = await client.download_message_resource(
                incoming.message_id, att.file_key, resource_type=att.resource_type
            )
            meta = save_uploaded_bytes(
                app.memory.workspace_dir, raw, filename=att.filename, media_type=att.media_type
            )
            saved.append(meta)
        turn_text = build_inbound_attachments_prompt(saved, incoming.text) if saved else incoming.text
        await bus.publish(
            InboundMessage(
                chat_id=cfg.chat_id, channel_id=_CHANNEL_ID, text=turn_text,
                attachments=tuple(saved), correlation_id=uuid.uuid4().hex,
            )
        )
    except asyncio.CancelledError:
        raise
    except (ValueError, FeishuAPIError) as exc:
        safe_err = redact_fn(str(exc))
        log_fn(f"处理飞书消息失败：{safe_err}")
        with contextlib.suppress(FeishuAPIError):
            await client.send_formatted_message(cfg.allowed_open_id, f"处理消息失败：{safe_err}")
