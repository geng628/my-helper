"""Telegram 双向单人常驻守护运行时：单人白名单、持久化 offset、可中断长轮询、实时 /stop 打断与快捷命令。"""
from __future__ import annotations

import json
import os
import re
import sys
import threading
from collections import deque
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal, TextIO

from personal_assistant.ai import AbortController, AbortSignal, LLMNotConfigured, StreamAbortedError
from personal_assistant.assistant.app import AssistantApp
from personal_assistant.assistant.attachments import (
    MAX_ATTACHMENT_BYTES,
    AttachmentMeta,
    build_inbound_attachments_prompt,
    open_workspace_file,
    save_uploaded_bytes,
)
from personal_assistant.assistant.scheduler import format_jobs_list
from personal_assistant.assistant.telegram_client import (
    DEFAULT_TELEGRAM_API_BASE,
    TELEGRAM_MAX_PHOTO_BYTES,
    TelegramAPIError,
    TelegramClient,
    redact_telegram_token,
)
from personal_assistant.shared.primitives import (
    atomic_write_text,
    require_non_negative_float,
)

__all__ = [
    "TelegramBotConfig",
    "TelegramBotRunner",
    "TelegramIncomingAttachment",
    "TelegramIncomingMessage",
    "load_update_offset",
    "parse_telegram_incoming_message",
    "save_update_offset",
]

_CHAT_ID_RE = re.compile(r"-?\d+", re.ASCII)
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}", re.ASCII)
_MAX_WATCH_VIEW_CHARS = 8000
_TELEGRAM_PHOTO_MIMES = frozenset({"image/png", "image/jpeg", "image/webp"})
_HELP_TEXT = (
    "可用命令：\n"
    "/help - 查看命令说明\n"
    "/stop - 立即中止当前正在生成的回复并清空排队消息\n"
    "/status - 查看当前模型、记忆、定时任务、值班与缓存状态\n"
    "/jobs [all | cancel <job_id>] - 查看或取消当前会话的定时任务\n"
    "/inbox - 查看值班员整理的待看列表（inbox.md）\n"
    "/watches - 查看当前嘱托清单（WATCH.md）\n"
    "/log [YYYY-MM-DD] - 查看今日或指定日期的值班决策流水\n"
    "/model [名称] - 查看或热切换已配置模型\n"
    "/memory - 查看 MEMORY.md 索引、规则与最近备忘\n"
    "/refresh - 刷新系统提示词并重置压缩降级状态"
)


# 从持久化状态文件读取 Telegram update_offset；文件不存在返回 0，内容损坏则 fail-loud 抛错
def load_update_offset(path: Path) -> int:
    if not path.exists():
        return 0
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Telegram offset 状态文件损坏（{path}）：{exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"Telegram offset 状态文件格式非法（{path}）：根节点必须为对象。")
    val = raw.get("offset")
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"Telegram offset 值非法（{path}）：{val!r}")
    return val


# 原子持久化最新 Telegram update_offset（防止进程重启后重复消费旧消息）
def save_update_offset(path: Path, offset: int) -> None:
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError(f"offset 必须是非负整数：{offset!r}")
    atomic_write_text(path, json.dumps({"offset": offset}, ensure_ascii=False) + "\n")


# 从聊天对象中严格提取规范数字字符串 chat_id（显式拒绝 None 与 bool，防止字符串化误匹配）
def _extract_chat_id(chat: dict[str, object]) -> str | None:
    raw = chat.get("id")
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return str(raw)
    if isinstance(raw, str):
        clean = raw.strip()
        return clean if _CHAT_ID_RE.fullmatch(clean) else None
    return None


# 单条 Telegram 入站附件描述符（文档或最大尺寸图片）
@dataclass(frozen=True)
class TelegramIncomingAttachment:
    kind: Literal["document", "photo"]
    file_id: str
    filename: str
    media_type: str = ""
    file_size: int | None = None


# 已解析并归类的授权用户入站消息（支持纯文本、图文混排或无说明纯附件）
@dataclass(frozen=True)
class TelegramIncomingMessage:
    text: str = ""
    attachments: tuple[TelegramIncomingAttachment, ...] = ()


# 从 Telegram 字典中安全提取非负整数字节数（忽略 bool 与非法类型）
def _parse_optional_file_size(raw: object) -> int | None:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        return None
    return raw


# 解析 Telegram message 字典中的文本/说明文字、document 与最大尺寸 photo（支持无说明纯附件）
def parse_telegram_incoming_message(message: dict[str, object]) -> TelegramIncomingMessage | None:
    raw_text = message.get("text")
    raw_caption = message.get("caption")
    text = raw_text.strip() if isinstance(raw_text, str) else ""
    if not text and isinstance(raw_caption, str):
        text = raw_caption.strip()

    attachments: list[TelegramIncomingAttachment] = []
    doc = message.get("document")
    if isinstance(doc, dict):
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
            if isinstance(item, dict) and str(item.get("file_id") or "").strip()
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


# Telegram 双向守护配置对象：严格绑定唯一授权数字 chat_id 与可选代理/反代参数
@dataclass(frozen=True)
class TelegramBotConfig:
    bot_token: str
    allowed_chat_id: str
    api_base: str = DEFAULT_TELEGRAM_API_BASE
    proxy_url: str = ""
    poll_timeout: int = 30
    chat_id: str = ""
    offset_path: Path | None = None
    retry_base_seconds: float = 2.0
    retry_max_seconds: float = 30.0

    # 校验必填凭据、纯数字授权 chat_id、默认会话 ID 与轮询退避参数
    def __post_init__(self) -> None:
        clean_token = str(self.bot_token or "").strip()
        clean_allowed = str(self.allowed_chat_id or "").strip()
        if not clean_token:
            raise ValueError("缺少 TELEGRAM_BOT_TOKEN，无法启动 Telegram 通道。")
        if not clean_allowed or not _CHAT_ID_RE.fullmatch(clean_allowed):
            raise ValueError(
                f"TELEGRAM_ALLOWED_CHAT_ID 必须是有效的 Telegram 数字会话 ID：{self.allowed_chat_id!r}"
            )
        object.__setattr__(self, "bot_token", clean_token)
        object.__setattr__(self, "allowed_chat_id", clean_allowed)
        resolved_chat_id = str(self.chat_id or "").strip() or f"telegram:{clean_allowed}"
        object.__setattr__(self, "chat_id", resolved_chat_id)
        if isinstance(self.poll_timeout, bool) or not isinstance(self.poll_timeout, int) or self.poll_timeout < 0:
            raise ValueError("poll_timeout 必须是非负整数。")
        require_non_negative_float(self.retry_base_seconds, "retry_base_seconds")
        require_non_negative_float(self.retry_max_seconds, "retry_max_seconds")
        if self.retry_base_seconds <= 0 or self.retry_max_seconds < self.retry_base_seconds:
            raise ValueError("retry_base_seconds 必须 > 0 且 <= retry_max_seconds。")

    # 从环境变量与可选覆盖参数组装 TelegramBotConfig（代理兼容大小写 HTTPS_PROXY / HTTP_PROXY）
    @classmethod
    def from_env(
        cls,
        *,
        bot_token: str | None = None,
        allowed_chat_id: str | None = None,
        api_base: str | None = None,
        proxy_url: str | None = None,
        poll_timeout: int = 30,
        chat_id: str = "",
        offset_path: Path | None = None,
    ) -> TelegramBotConfig:
        resolved_token = (bot_token if bot_token is not None else os.getenv("TELEGRAM_BOT_TOKEN", "")).strip()
        resolved_allowed = (
            allowed_chat_id if allowed_chat_id is not None else os.getenv("TELEGRAM_ALLOWED_CHAT_ID", "")
        ).strip()
        resolved_base = (
            api_base
            if api_base is not None
            else (os.getenv("TELEGRAM_API_BASE", "").strip() or DEFAULT_TELEGRAM_API_BASE)
        )
        if proxy_url is not None:
            resolved_proxy = proxy_url.strip()
        else:
            resolved_proxy = (
                os.getenv("TELEGRAM_PROXY", "").strip()
                or os.getenv("HTTPS_PROXY", "").strip()
                or os.getenv("https_proxy", "").strip()
                or os.getenv("HTTP_PROXY", "").strip()
                or os.getenv("http_proxy", "").strip()
            )
        return cls(
            bot_token=resolved_token,
            allowed_chat_id=resolved_allowed,
            api_base=resolved_base,
            proxy_url=resolved_proxy,
            poll_timeout=poll_timeout,
            chat_id=chat_id,
            offset_path=offset_path,
        )


# 单人白名单 Telegram 双向守护进程：主轮询线程处理 /stop 与入队，工作线程串行执行对话，暴露 deliver 给后台推送
class TelegramBotRunner:
    # 绑定 AssistantApp、TelegramClient 与配置，初始化持久化 offset、取消控制器与受控工作队列
    def __init__(
        self,
        *,
        app: AssistantApp,
        client: TelegramClient,
        config: TelegramBotConfig,
        log_stream: TextIO | None = None,
    ) -> None:
        self.app = app
        self.client = client
        self.config = config
        self._log_stream = log_stream if log_stream is not None else sys.stderr
        self._offset_path = (
            config.offset_path
            if config.offset_path is not None
            else (app.data_root / "state" / "telegram_offset.json")
        )
        self._offset = load_update_offset(self._offset_path)
        self._stop_event = threading.Event()
        self._poll_abort = AbortController()
        self._state_lock = threading.Lock()
        self._cond = threading.Condition(self._state_lock)
        self._pending: deque[TelegramIncomingMessage] = deque()
        self._worker_thread: threading.Thread | None = None
        self._stopped = False

    # 暴露只读轮询取消信号，供启动期 get_me 与长轮询共享毫秒级停机打断能力
    @property
    def poll_abort_signal(self) -> AbortSignal:
        return self._poll_abort.signal

    # 输出带全链路凭据脱敏的运行诊断日志到指定流
    def _log(self, message: str) -> None:
        safe = redact_telegram_token(message, self.config.bot_token)
        print(f"[telegram] {safe}", file=self._log_stream, flush=True)

    # 原子入队用户消息（含可选附件）并懒启动唯一工作线程；若守护进程已进入停机态则直接拒绝入队与建线程
    def _enqueue_user_message(self, incoming: TelegramIncomingMessage) -> bool:
        with self._cond:
            if self._stopped or self._stop_event.is_set():
                return False
            self._pending.append(incoming)
            if self._worker_thread is None or not self._worker_thread.is_alive():
                worker = threading.Thread(
                    target=self._turn_worker_loop,
                    name="my-helper-telegram-turn-worker",
                    daemon=True,
                )
                self._worker_thread = worker
                worker.start()
            self._cond.notify()
            return True

    # 后台对话工作线程主循环：串行消费用户消息，停机标志置位后立即退出不再开启剩余排队回合
    def _turn_worker_loop(self) -> None:
        while True:
            with self._cond:
                while not self._pending and not self._stopped:
                    self._cond.wait()
                if self._stopped:
                    self._pending.clear()
                    return
                incoming = self._pending.popleft()
            self._run_user_chat_turn(incoming)

    # 预检大小上限后下载 Telegram 入站附件并原子落盘至工作区 uploads/
    def _download_inbound_attachments(
        self, attachments: tuple[TelegramIncomingAttachment, ...]
    ) -> list[AttachmentMeta]:
        saved: list[AttachmentMeta] = []
        for att in attachments:
            if att.file_size is not None and att.file_size > MAX_ATTACHMENT_BYTES:
                raise ValueError(
                    f"附件 {att.filename} 大小（{att.file_size} 字节）超过 20 MiB 上限，已拒绝下载。"
                )
            file_info = self.client.get_file(att.file_id, abort_signal=self._poll_abort.signal)
            info_size = _parse_optional_file_size(file_info.get("file_size"))
            if info_size is not None and info_size > MAX_ATTACHMENT_BYTES:
                raise ValueError(
                    f"附件 {att.filename} 大小（{info_size} 字节）超过 20 MiB 上限，已拒绝下载。"
                )
            remote_path = str(file_info.get("file_path") or "").strip()
            raw = self.client.download_file(
                remote_path,
                max_bytes=MAX_ATTACHMENT_BYTES,
                abort_signal=self._poll_abort.signal,
            )
            effective_name = att.filename
            if att.kind == "photo":
                remote_name = Path(remote_path).name
                if remote_name:
                    effective_name = remote_name
            meta = save_uploaded_bytes(
                self.app.memory.workspace_dir,
                raw,
                filename=effective_name,
                media_type=att.media_type,
                max_bytes=MAX_ATTACHMENT_BYTES,
            )
            saved.append(meta)
        return saved

    # 将本轮 send_file 收集到的出站文件逐个回传到授权 Telegram 会话（图片维度异常时优雅降级 sendDocument）
    def _deliver_outbound_files(self, raw_files: object) -> None:
        if not isinstance(raw_files, list) or not raw_files:
            return
        for item in raw_files:
            if self._stop_event.is_set() or not isinstance(item, dict):
                continue
            rel_path = str(item.get("rel_path") or "").strip()
            caption = str(item.get("caption") or "").strip()
            if not rel_path:
                continue
            try:
                stream, outbound = open_workspace_file(
                    self.app.memory.workspace_dir,
                    rel_path,
                    caption=caption,
                    max_bytes=MAX_ATTACHMENT_BYTES,
                    data_root=self.app.data_root,
                )
                with stream:
                    is_photo = (
                        outbound.media_type in _TELEGRAM_PHOTO_MIMES
                        and 0 < outbound.size_bytes <= TELEGRAM_MAX_PHOTO_BYTES
                    )
                    if is_photo:
                        try:
                            self.client.send_photo(
                                self.config.allowed_chat_id,
                                stream,
                                caption=outbound.caption,
                                filename=outbound.filename,
                                abort_signal=self._poll_abort.signal,
                            )
                        except TelegramAPIError as photo_exc:
                            if photo_exc.status_code != 400:
                                raise
                            self._log(f"sendPhoto 返回 400（将回退 sendDocument）：{photo_exc}")
                            stream.seek(0)
                            self.client.send_document(
                                self.config.allowed_chat_id,
                                stream,
                                caption=outbound.caption,
                                filename=outbound.filename,
                                abort_signal=self._poll_abort.signal,
                            )
                    else:
                        self.client.send_document(
                            self.config.allowed_chat_id,
                            stream,
                            caption=outbound.caption,
                            filename=outbound.filename,
                            abort_signal=self._poll_abort.signal,
                        )
            except StreamAbortedError:
                return
            except (ValueError, TelegramAPIError) as exc:
                safe_err = redact_telegram_token(str(exc), self.config.bot_token)
                self._log(f"回传文件失败（{rel_path}）：{safe_err}")
                self._safe_deliver(f"发送文件 {Path(rel_path).name} 失败：{safe_err}")

    # 执行单轮普通用户对话（含入站附件落盘与 send_file 自动回传；异常统一脱敏，绝不拖垮守护进程）
    def _run_user_chat_turn(self, incoming: TelegramIncomingMessage) -> None:
        if self._stop_event.is_set():
            return
        try:
            self.client.send_chat_action(
                self.config.allowed_chat_id,
                "typing",
                abort_signal=self._poll_abort.signal,
            )
        except (TelegramAPIError, StreamAbortedError):
            pass
        if self._stop_event.is_set():
            return

        turn_text = incoming.text
        if incoming.attachments:
            try:
                saved = self._download_inbound_attachments(incoming.attachments)
            except StreamAbortedError:
                self._safe_deliver("已停止本次生成。")
                return
            except (ValueError, TelegramAPIError) as exc:
                safe_err = redact_telegram_token(str(exc), self.config.bot_token)
                self._log(f"接收附件失败：{safe_err}")
                self._safe_deliver(f"接收附件失败：{safe_err}")
                return
            turn_text = build_inbound_attachments_prompt(saved, incoming.text)

        try:
            result = self.app.chat(
                turn_text,
                chat_id=self.config.chat_id,
                abort_signal=self._poll_abort.signal,
            )
            reply = str(result.get("reply") or "").strip() or "（本轮回复为空）"
            self.deliver(reply)
            self._deliver_outbound_files(result.get("files"))
        except StreamAbortedError:
            self._safe_deliver("已停止本次生成。")
        except LLMNotConfigured:
            self._safe_deliver(
                "尚未配置可用模型，请先在 Linux 主机运行 `uv run python -m personal_assistant setup` 配置 config/models.dsl。"
            )
        except Exception as exc:  # noqa: BLE001
            safe_err = redact_telegram_token(f"{type(exc).__name__}: {exc}", self.config.bot_token)
            self._log(f"对话回合异常：{safe_err}")
            self._safe_deliver(f"执行出错：{safe_err}")

    # 面向后台定时/值班回合与普通回复的统一送达入口（接入轮询取消信号支持停机毫秒级打断，失败原样抛异常）
    def deliver(self, text: str) -> None:
        self.client.send_message(
            self.config.allowed_chat_id,
            text,
            abort_signal=self._poll_abort.signal,
        )

    # 尽力送达辅助提示消息，吞掉二次网络错误并写入脱敏日志
    def _safe_deliver(self, text: str) -> None:
        try:
            self.deliver(text)
        except (TelegramAPIError, StreamAbortedError) as exc:
            self._log(f"发送提示消息失败：{exc}")

    # 格式化 /status 命令返回的精简中文状态摘要（与 CacheMonitor.summary 字段名严格对齐）
    def _format_status(self) -> str:
        st = self.app.status()
        cache = st.get("cache") if isinstance(st.get("cache"), dict) else {}
        hit_rate = cache.get("server_cache_hit_rate")
        hit_str = (
            f"{float(hit_rate) * 100:.1f}%"
            if (isinstance(hit_rate, (int, float)) and not isinstance(hit_rate, bool))
            else "N/A"
        )
        chat_jobs = len(self.app.schedule_store.list_jobs(chat_id=self.config.chat_id, active_only=True))
        watch = st.get("watch") if isinstance(st.get("watch"), dict) else {}
        if "error" in watch:
            safe_watch_err = redact_telegram_token(str(watch["error"]), self.config.bot_token)
            watch_line = f"值班状态异常：{safe_watch_err}"
        else:
            last_rev = str(watch.get("last_daily_review_date") or "").strip()
            rev_suffix = f"｜最近复盘 {last_rev}" if last_rev else ""
            watch_line = (
                f"值班：未消费事件 {watch.get('unconsumed_events', 0)} 条"
                f"｜今日唤醒 {watch.get('today_wakes', 0)} 次{rev_suffix}"
            )
        return (
            f"状态：运行中（会话 {self.config.chat_id}）\n"
            f"模型已配置：{'是' if st.get('llm_configured') else '否'}\n"
            f"消息总数：{st.get('messages', 0)}｜记忆文件数：{st.get('memory_files', 0)}｜生效定时任务：{chat_jobs}\n"
            f"{watch_line}\n"
            f"服务端 KV 命中率：{hit_str}｜检索引擎：{st.get('retriever', '-')}"
        )

    # 处理 /jobs、/jobs all 与 /jobs cancel <job_id> 命令（严格限定当前授权会话）
    def _handle_jobs_command(self, arg: str) -> str:
        clean_arg = arg.strip()
        if not clean_arg:
            jobs = self.app.schedule_store.list_jobs(chat_id=self.config.chat_id, active_only=True)
            body = format_jobs_list(jobs, include_inactive=False)
            if jobs:
                return f"{body}\n\n取消用法：/jobs cancel <job_id>｜查看全部：/jobs all"
            return body
        tokens = clean_arg.split()
        sub = tokens[0].lower()
        if sub == "all" and len(tokens) == 1:
            jobs = self.app.schedule_store.list_jobs(chat_id=self.config.chat_id, active_only=False)
            return format_jobs_list(jobs, include_inactive=True)
        if sub == "cancel" and len(tokens) == 2:
            try:
                cancelled = self.app.schedule_store.cancel_job(tokens[1], chat_id=self.config.chat_id)
            except Exception as exc:  # noqa: BLE001
                safe_err = redact_telegram_token(str(exc), self.config.bot_token)
                return f"取消定时任务失败：{safe_err}"
            return f"已取消定时任务 `{cancelled.job_id}`（原内容：{cancelled.payload}）。"
        return "用法：/jobs [all | cancel <job_id>]"

    # 处理 /inbox、/watches 与 /log [YYYY-MM-DD] 值班透明查看命令（有界截断防 429 阻塞主轮询，报错统一脱敏）
    def _handle_watch_view_command(self, cmd: str, arg: str) -> str:
        try:
            if cmd == "/inbox":
                body = self.app.watch_store.read_inbox().strip()
                if not body:
                    return "当前待看列表（inbox.md）为空。"
                if len(body) > _MAX_WATCH_VIEW_CHARS:
                    return (
                        "（待看列表较长，仅展示最近部分；完整内容见 data/workspace/watch/inbox.md）\n\n"
                        + body[-_MAX_WATCH_VIEW_CHARS:]
                    )
                return body
            if cmd == "/watches":
                body = self.app.watch_store.read_watch_instructions().strip()
                if not body:
                    return "当前嘱托清单（WATCH.md）为空。"
                if len(body) > _MAX_WATCH_VIEW_CHARS:
                    return (
                        body[:_MAX_WATCH_VIEW_CHARS]
                        + "\n\n（嘱托清单较长已截断；完整内容见 data/workspace/watch/WATCH.md）"
                    )
                return body
            clean_arg = arg.strip()
            if not clean_arg:
                target_day = self.app.watch_store.now().date()
            else:
                if not _ISO_DATE_RE.fullmatch(clean_arg):
                    return "用法：/log [YYYY-MM-DD]（例如：/log 2026-12-05）"
                try:
                    target_day = date.fromisoformat(clean_arg)
                except ValueError:
                    return f"日期无效：{clean_arg!r}，请使用 YYYY-MM-DD 格式。"
            body = self.app.watch_store.read_day_log(target_day).strip()
            if not body:
                return f"{target_day.isoformat()} 暂无值班流水记录。"
            if len(body) > _MAX_WATCH_VIEW_CHARS:
                return (
                    f"（{target_day.isoformat()} 日志较长，仅展示最近部分；完整内容见 data/workspace/watch/log/{target_day.isoformat()}.md）\n\n"
                    + body[-_MAX_WATCH_VIEW_CHARS:]
                )
            return body
        except Exception as exc:  # noqa: BLE001
            safe_err = redact_telegram_token(f"{type(exc).__name__}: {exc}", self.config.bot_token)
            return f"读取值班文件失败：{safe_err}"

    # 处理 /model 与 /model <name> 命令：无参列出模型，有参先校验配置存在再执行热切换（报错统一脱敏）
    def _handle_model_command(self, arg: str) -> str:
        overview = self.app.models_overview()
        configured = overview.get("configured")
        if not isinstance(configured, dict):
            return "当前尚未配置 config/models.dsl。"
        models = configured.get("models")
        names = sorted(models.keys()) if isinstance(models, dict) else []
        if not arg:
            default_name = str(configured.get("default") or "")
            lines = [f"当前默认模型：{default_name or '（未设置）'}"]
            if names:
                lines.append("已配置模型：" + "、".join(names))
            lines.append("切换用法：/model <模型名>")
            return "\n".join(lines)
        if arg not in names:
            available = "、".join(names) or "（无）"
            return f"切换模型失败：未找到模型 {arg!r}，当前可选：{available}"
        try:
            self.app.reload_llm(model_name=arg)
        except Exception as exc:  # noqa: BLE001
            safe_err = redact_telegram_token(str(exc), self.config.bot_token)
            return f"切换模型失败：{safe_err}"
        return f"已热切换当前模型为：{arg}"

    # 分发单条已授权用户的斜杠命令，返回可直接回传的提示文本
    def _handle_slash_command(self, text: str) -> str:
        parts = text.strip().split(maxsplit=1)
        cmd_raw = parts[0].split("@", 1)[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""
        if cmd_raw in {"/start", "/help"}:
            return _HELP_TEXT
        if cmd_raw == "/stop":
            with self._cond:
                cleared = len(self._pending)
                self._pending.clear()
            stopped = self.app.abort_turn(self.config.chat_id, reason="用户在 Telegram 发送了 /stop")
            if stopped or cleared > 0:
                return "已发送停止信号，正在中止当前生成。"
            return "当前没有正在进行的回复。"
        if cmd_raw == "/status":
            return self._format_status()
        if cmd_raw == "/jobs":
            return self._handle_jobs_command(arg)
        if cmd_raw in {"/inbox", "/watches", "/log"}:
            return self._handle_watch_view_command(cmd_raw, arg)
        if cmd_raw == "/model":
            return self._handle_model_command(arg)
        if cmd_raw == "/memory":
            return self.app.memory_overview()
        if cmd_raw == "/refresh":
            self.app.reset_session_prompt(self.config.chat_id)
            return "已刷新系统提示词并重置压缩状态。"
        return f"未知命令：{cmd_raw}\n\n{_HELP_TEXT}"

    # 处理单条 Telegram Update：先落盘持久化 offset 再更新内存，严格单人白名单过滤并分流命令/对话
    def handle_update(self, update: dict[str, object]) -> None:
        raw_uid = update.get("update_id")
        if isinstance(raw_uid, int) and not isinstance(raw_uid, bool) and raw_uid >= self._offset:
            next_offset = raw_uid + 1
            save_update_offset(self._offset_path, next_offset)
            self._offset = next_offset

        message = update.get("message")
        if not isinstance(message, dict):
            return
        chat = message.get("chat")
        if not isinstance(chat, dict):
            return
        incoming_chat_id = _extract_chat_id(chat)
        if incoming_chat_id is None or incoming_chat_id != self.config.allowed_chat_id:
            self._log(f"已静默拦截未授权会话消息：chat_id={incoming_chat_id or '?'}")
            return

        incoming = parse_telegram_incoming_message(message)
        if incoming is None:
            return
        if not incoming.attachments and incoming.text.startswith("/"):
            reply = self._handle_slash_command(incoming.text)
            self._safe_deliver(reply)
            return
        self._enqueue_user_message(incoming)

    # 执行单轮可中断 getUpdates 拉取与分发（便于确定性单元测试），返回本次处理的更新条数
    def poll_once(self, *, timeout: int | None = None) -> int:
        poll_sec = self.config.poll_timeout if timeout is None else max(0, int(timeout))
        updates = self.client.get_updates(
            offset=self._offset if self._offset > 0 else None,
            timeout=poll_sec,
            abort_signal=self._poll_abort.signal,
        )
        for update in updates:
            if self._stop_event.is_set():
                break
            self.handle_update(update)
        return len(updates)

    # 常驻长轮询主循环：支持毫秒级停机取消，遇瞬态网络/429 异常执行有界指数退避
    def serve_forever(self) -> None:
        backoff = self.config.retry_base_seconds
        while not self._stop_event.is_set():
            try:
                self.poll_once()
                backoff = self.config.retry_base_seconds
            except StreamAbortedError:
                break
            except TelegramAPIError as exc:
                if self._stop_event.is_set():
                    break
                wait_sec = exc.retry_after if exc.retry_after is not None else backoff
                self._log(f"轮询失败（{wait_sec:.1f}s 后重试）：{exc}")
                self._stop_event.wait(timeout=max(0.1, wait_sec))
                backoff = min(self.config.retry_max_seconds, backoff * 2.0)

    # 非阻塞广播停机信号、打断阻塞长轮询与在途回合、清空待执行队列（供组合停机优先调用）
    def request_stop(self) -> None:
        self._stop_event.set()
        self._poll_abort.abort("Telegram 守护进程正在关闭")
        with self._cond:
            self._stopped = True
            self._pending.clear()
            self._cond.notify_all()
        self.app.abort_turn(self.config.chat_id, reason="Telegram 守护进程正在关闭")

    # 触发优雅停机：毫秒级打断阻塞长轮询与在途回合、丢弃未开始排队消息并安全回收工作线程
    def stop(self, *, timeout: float = 5.0) -> None:
        self.request_stop()
        with self._cond:
            worker = self._worker_thread
        if worker is not None and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=timeout)
