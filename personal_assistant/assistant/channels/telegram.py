"""Layer 3 纯异步事件驱动 TelegramChannel：零线程长轮询、指数退避重连、单人白名单、热重载与收发附件闭环。"""
from __future__ import annotations

import asyncio
import contextlib
import json
import math
import re
import sys
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal, TextIO

from personal_assistant.ai import NoopModelClient
from personal_assistant.assistant.app import AssistantApp
from personal_assistant.assistant.attachments import (
    MAX_ATTACHMENT_BYTES,
    AttachmentMeta,
    OutboundFile,
    build_inbound_attachments_prompt,
    open_workspace_file,
    save_uploaded_bytes,
)
from personal_assistant.assistant.channels import (
    ChannelCapabilities,
    ChannelRegistry,
)
from personal_assistant.assistant.channels.telegram_config import (
    DEFAULT_TELEGRAM_API_BASE,
    TelegramStoredConfig,
    load_telegram_config,
    resolve_telegram_connection_params,
    save_telegram_config,
)
from personal_assistant.assistant.channels.telegram_format import format_turn_usage_footer
from personal_assistant.assistant.events import (
    BaseEvent,
    ChannelState,
    ChannelStatusChanged,
    EventBus,
    InboundMessage,
    OutboundMessage,
    StateChanged,
    TurnAbortRequested,
    TurnError,
    TurnStarted,
)
from personal_assistant.assistant.scheduler import format_jobs_list
from personal_assistant.assistant.telegram_client import (
    TELEGRAM_MAX_PHOTO_BYTES,
    TelegramAPIError,
    TelegramClient,
    is_transient_telegram_error,
    redact_telegram_secrets,
    redact_telegram_token,
    resolve_telegram_retry_delay,
)
from personal_assistant.assistant.watchman import (
    DEFAULT_DAILY_REVIEW_TIME,
    DEFAULT_WATCH_INTERVAL_SECONDS,
)
from personal_assistant.shared.primitives import (
    atomic_write_text,
    reject_symlink,
    require_non_negative_float,
)

DEFAULT_RECONNECT_BASE_SECONDS = 2.0
DEFAULT_RECONNECT_MAX_SECONDS = 60.0

_CHAT_ID_RE = re.compile(r"-?\d+", re.ASCII)
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}", re.ASCII)
_MAX_WATCH_VIEW_CHARS = 8000
_TELEGRAM_PHOTO_MIMES = frozenset({"image/png", "image/jpeg", "image/webp"})
_RECONNECT_NOTE_SUFFIX = "（后台自动重连中…）"
_DETECT_CHAT_UPDATE_TYPES: tuple[str, ...] = ("message", "edited_message", "channel_post")

_HELP_TEXT = (
    "可用命令：\n"
    "/help - 查看命令说明\n"
    "/stop - 立即中止当前正在生成的回复并清空排队消息\n"
    "/brief [on [时间] [主题] | off] - 查看、开启或关闭个性化早报\n"
    "/status - 查看当前模型、记忆、定时任务、值班与缓存状态\n"
    "/jobs [all | cancel <job_id>] - 查看或取消当前会话的定时任务\n"
    "/inbox - 查看值班员整理的待看列表（inbox.md）\n"
    "/watch（或 /watches） - 查看当前嘱托清单（WATCH.md）\n"
    "/log [YYYY-MM-DD] - 查看今日或指定日期的值班决策流水\n"
    "/gmail [check | on | list | off] - 自检与重要未读邮件提醒\n"
    "/model [名称] - 查看或热切换已配置模型\n"
    "/memory - 查看 MEMORY.md 索引、规则与最近备忘\n"
    "/new - 开启全新空白对话（不带入历史上下文，旧记录仍保留可检索）\n"
    "/refresh - 刷新系统提示词并重置压缩降级状态（保留当前上下文）"
)

TelegramClientFactory = Callable[[str, str, str, float], TelegramClient]

__all__ = [
    "DEFAULT_RECONNECT_BASE_SECONDS",
    "DEFAULT_RECONNECT_MAX_SECONDS",
    "TelegramChannel",
    "TelegramClientFactory",
    "TelegramIncomingAttachment",
    "TelegramIncomingMessage",
    "detect_telegram_chat_id",
    "load_update_offset",
    "parse_telegram_incoming_message",
    "save_update_offset",
    "test_telegram_connection",
]


# 从持久化状态文件读取 Telegram update_offset；不存在返回 0，软链或损坏内容 fail-loud 抛错
def load_update_offset(path: Path) -> int:
    reject_symlink(path.parent, "状态目录")
    reject_symlink(path, "Telegram offset 状态文件")
    if not path.exists():
        return 0
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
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
    reject_symlink(path.parent, "状态目录")
    reject_symlink(path, "Telegram offset 状态文件")
    atomic_write_text(path, json.dumps({"offset": offset}, ensure_ascii=False) + "\n")


# 从聊天对象中严格提取规范数字字符串 chat_id（显式拒绝 None 与 bool，防止字符串化误匹配）
def _extract_chat_id(chat: Mapping[str, object]) -> str | None:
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
def _default_client_factory(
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
    factory = client_factory or _default_client_factory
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
    factory = client_factory or _default_client_factory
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


# 纯异步事件驱动 TelegramChannel（实现 ChannelAdapter 协议，零线程、零绕过 EventBus）
class TelegramChannel:
    channel_id: str = "telegram"
    chat_prefixes: tuple[str, ...] = ("telegram:",)
    opaque_chat_prefix: str = "telegram:"
    mirrors_proactive_to_peers: bool = False
    receives_proactive_mirror: bool = True

    # 绑定 AssistantApp、可选持久化配置与退避策略，初始化防软链 offset 与零线程生命周期状态
    def __init__(
        self,
        *,
        app: AssistantApp,
        config: TelegramStoredConfig | None = None,
        config_path: Path | None = None,
        offset_path: Path | None = None,
        client: TelegramClient | None = None,
        client_factory: TelegramClientFactory | None = None,
        retry_base_seconds: float = DEFAULT_RECONNECT_BASE_SECONDS,
        retry_max_seconds: float = DEFAULT_RECONNECT_MAX_SECONDS,
        boot_error: str = "",
        log_stream: TextIO | None = None,
    ) -> None:
        base_sec = require_non_negative_float(retry_base_seconds, "retry_base_seconds")
        max_sec = require_non_negative_float(retry_max_seconds, "retry_max_seconds")
        if base_sec <= 0.0 or max_sec < base_sec:
            raise ValueError("retry_base_seconds 必须 > 0 且 <= retry_max_seconds。")

        self.app = app
        self._config: TelegramStoredConfig | None = config
        base_cfg_dir = (
            app.user_config_dir if app.user_config_dir is not None else (app.data_root / "config")
        )
        self._config_path = (
            config_path if config_path is not None else (base_cfg_dir / "telegram.json")
        )
        self._offset_path = (
            offset_path
            if offset_path is not None
            else (app.data_root / "state" / "telegram_offset.json")
        )
        self._offset = load_update_offset(self._offset_path)
        self._retry_base_seconds = base_sec
        self._retry_max_seconds = max_sec
        self._log_stream = log_stream if log_stream is not None else sys.stderr
        self._client_factory: TelegramClientFactory = client_factory or _default_client_factory
        self._injected_client: TelegramClient | None = client
        self._client: TelegramClient | None = client

        self._bus: EventBus | None = None
        self._registry: ChannelRegistry | None = None
        clean_boot_err = str(boot_error or "").strip()
        if config is None and clean_boot_err:
            self._state: ChannelState = "error"
        elif config is None:
            self._state = "not_configured"
        elif not config.enabled:
            self._state = "disabled"
        else:
            self._state = "stopped"
        self._bot_username: str = ""
        self._last_error: str = clean_boot_err if config is None else ""
        self._stopping: bool = False
        self._ready_event = asyncio.Event()
        self._initial_probe_event = asyncio.Event()
        if config is None or not config.enabled:
            self._initial_probe_event.set()
        self._lifecycle_lock = asyncio.Lock()
        self._lifecycle_task: asyncio.Task[None] | None = None
        self._inbound_tasks: set[asyncio.Task[None]] = set()
        self._aux_tasks: set[asyncio.Task[None]] = set()
        self._started_correlations: set[str] = set()
        self._secret_unsub: Callable[[], None] | None = None
        self._bus_unsubs: list[Callable[[], None]] = []

    # 从 AssistantApp 自动装配 TelegramChannel：加载磁盘 telegram.json，损坏时脱敏记日志并置为 error 态不崩主循环
    @classmethod
    def from_app(
        cls,
        app: AssistantApp,
        *,
        config_path: Path | None = None,
        offset_path: Path | None = None,
        client_factory: TelegramClientFactory | None = None,
        retry_base_seconds: float = DEFAULT_RECONNECT_BASE_SECONDS,
        retry_max_seconds: float = DEFAULT_RECONNECT_MAX_SECONDS,
        log_stream: TextIO | None = None,
    ) -> TelegramChannel:
        stream = log_stream if log_stream is not None else sys.stderr
        base_cfg_dir = (
            app.user_config_dir if app.user_config_dir is not None else (app.data_root / "config")
        )
        resolved_cfg_path = config_path if config_path is not None else (base_cfg_dir / "telegram.json")
        saved: TelegramStoredConfig | None = None
        boot_error = ""
        try:
            saved = load_telegram_config(resolved_cfg_path)
        except ValueError as exc:
            boot_error = app.bus.redactor.redact_text(redact_telegram_token(str(exc)))
            print(
                f"[proactive] 已存 Telegram 配置异常，将在网页设置页展示错误：{boot_error}",
                file=stream,
                flush=True,
            )
        return cls(
            app=app,
            config=saved,
            config_path=resolved_cfg_path,
            offset_path=offset_path,
            client_factory=client_factory,
            retry_base_seconds=retry_base_seconds,
            retry_max_seconds=retry_max_seconds,
            boot_error=boot_error,
            log_stream=stream,
        )

    # 返回当前已配置的规范化主会话标识（未配置时返回空串）
    @property
    def primary_chat_id(self) -> str:
        return self._config.chat_id if self._config is not None else ""

    # 返回当前生效的只读配置对象（未配置时返回 None）
    @property
    def config(self) -> TelegramStoredConfig | None:
        return self._config

    # 返回最新持久化配置文件路径
    @property
    def config_path(self) -> Path:
        return self._config_path

    # 动态声明通道静态能力，确保热重载后 default_chat_id 与 supports_attachments 实时同步
    @property
    def capabilities(self) -> ChannelCapabilities:
        return ChannelCapabilities(
            chat_prefixes=self.chat_prefixes,
            mirrors_proactive_to_peers=self.mirrors_proactive_to_peers,
            receives_proactive_mirror=self.receives_proactive_mirror,
            default_chat_id=self.primary_chat_id,
            supports_attachments=True,
            supports_streaming=False,
        )

    # 仅唯一授权配置中的非空 telegram:<allowed_chat_id>，未配凭据或其余任何会话均返回 False
    def owns(self, chat_id: str) -> bool:
        return self._config is not None and bool(self._config.chat_id) and chat_id == self._config.chat_id

    # 显式识别未授权外部 Telegram 会话（任意 telegram:<other> != 允许会话），用于故障关闭拦截
    def is_foreign_chat(self, chat_id: str) -> bool:
        return (
            isinstance(chat_id, str)
            and chat_id.startswith(self.opaque_chat_prefix)
            and not self.owns(chat_id)
        )

    # 仅在已完成 getMe 握手且处于 running 态时声明就绪，避免离线阶段接收主动镜像
    def is_ready(self) -> bool:
        return (
            self._state == "running"
            and self._client is not None
            and self._config is not None
            and self._config.enabled
        )

    # 导出严格脱敏后的通道运行状态只读快照（绝不含 bot_token 或代理明文密码）
    def status_snapshot(self) -> dict[str, object]:
        cfg = self._config
        return {
            "state": self._state,
            "bot_username": self._bot_username,
            "allowed_chat_id": cfg.allowed_chat_id if cfg is not None else "",
            "primary_chat_id": cfg.chat_id if cfg is not None else "",
            "proxy_configured": bool(cfg.proxy_url) if cfg is not None else False,
            "watch_interval": (
                cfg.watch_interval if cfg is not None else DEFAULT_WATCH_INTERVAL_SECONDS
            ),
            "daily_review_time": (
                cfg.daily_review_time if cfg is not None else DEFAULT_DAILY_REVIEW_TIME
            ),
            "last_error": self._last_error,
            "config_redacted": cfg.redacted_dict() if cfg is not None else None,
        }

    # 等待通道完成启动握手进入 running 态（供启动日志与确定性测试使用，绝不忙等）
    async def wait_until_ready(self, *, timeout: float = 5.0) -> bool:
        wait_sec = require_non_negative_float(timeout, "timeout")
        try:
            await asyncio.wait_for(self._ready_event.wait(), timeout=wait_sec)
            return True
        except TimeoutError:
            return False

    # 等待首轮 getMe 探测落定（成功进入 running 或报错进入 error 即刻返回，供 Web 热配置及时反馈状态）
    async def wait_initial_probe(self, *, timeout: float = 5.0) -> bool:
        wait_sec = require_non_negative_float(timeout, "timeout")
        try:
            await asyncio.wait_for(self._initial_probe_event.wait(), timeout=wait_sec)
            return True
        except TimeoutError:
            return False

    # 全链路脱敏文本中的 bot_token 与代理/反代 URL 凭据
    def _redact(self, text: str, *, cfg: TelegramStoredConfig | None = None) -> str:
        active = cfg if cfg is not None else self._config
        if active is None:
            return redact_telegram_token(text)
        return redact_telegram_secrets(
            text,
            bot_token=active.bot_token,
            proxy_url=active.proxy_url,
            api_base=active.api_base,
        )

    # 写入经全链路脱敏的运行诊断日志到指定输出流
    def _log(self, message: str, *, cfg: TelegramStoredConfig | None = None) -> None:
        safe = self._redact(message, cfg=cfg)
        print(f"[telegram] {safe}", file=self._log_stream, flush=True)

    # 发布脱敏后的通道生命周期状态变更事件到 EventBus
    async def _emit_status(self) -> None:
        bus = self._bus
        if bus is None or bus.closed:
            return
        await bus.publish(
            ChannelStatusChanged(
                channel_id=self.channel_id,
                state=self._state,
                summary=self.status_snapshot(),
                last_error=self._last_error,
            )
        )

    # 注册当前配置的敏感词供应器至中心 SecretRedactor（先清理旧句柄防泄漏）
    def _bind_secret_supplier(self, bus: EventBus, cfg: TelegramStoredConfig | None) -> None:
        if self._secret_unsub is not None:
            self._secret_unsub()
            self._secret_unsub = None
        if cfg is not None:
            self._secret_unsub = bus.redactor.register_supplier(cfg.secret_values)

    # 创建或复用底层 TelegramClient（首次启动若注入自定义客户端则直接使用，重载时按新配置新建）
    def _ensure_client(self, cfg: TelegramStoredConfig) -> TelegramClient:
        if self._injected_client is not None:
            client = self._injected_client
            self._injected_client = None
            self._client = client
            return client
        if self._client is not None:
            return self._client
        client = self._client_factory(cfg.bot_token, cfg.api_base, cfg.proxy_url, 15.0)
        self._client = client
        return client

    # 非阻塞接入 EventBus 与 ChannelRegistry：在生命周期锁保护下原子拉起后台握手、自动重连与长轮询任务
    async def start(self, bus: EventBus, registry: ChannelRegistry) -> None:
        async with self._lifecycle_lock:
            await self._start_locked(bus, registry)

    # 持有 _lifecycle_lock 时执行启动装配，防止并发 start()/reconfigure() 覆盖孤儿轮询任务或产生凭据裂脑
    async def _start_locked(self, bus: EventBus, registry: ChannelRegistry) -> None:
        if self._lifecycle_task is not None and not self._lifecycle_task.done():
            return
        self._bus = bus
        self._registry = registry
        self._stopping = False
        self._ready_event.clear()

        for unsub in self._bus_unsubs:
            with contextlib.suppress(Exception):
                unsub()
        self._bus_unsubs.clear()

        cfg = self._config
        self._bind_secret_supplier(bus, cfg)

        if cfg is None:
            self._state = "error" if self._last_error else "not_configured"
            self._bot_username = ""
            self._initial_probe_event.set()
            await self._emit_status()
            return

        if not cfg.enabled:
            self._state = "not_configured" if (not cfg.bot_token and not cfg.allowed_chat_id) else "disabled"
            self._bot_username = ""
            self._last_error = ""
            self._initial_probe_event.set()
            await self._emit_status()
            return

        client = self._ensure_client(cfg)
        self._bus_unsubs.append(bus.subscribe(TurnStarted, self._on_turn_started))
        self._bus_unsubs.append(bus.subscribe(TurnError, self._on_turn_error))

        self._state = "starting"
        self._bot_username = ""
        self._last_error = ""
        self._initial_probe_event.clear()
        await self._emit_status()
        self._lifecycle_task = asyncio.create_task(
            self._run_lifecycle(cfg, client),
            name="telegram-channel-lifecycle",
        )

    # 幂等停止通道：在生命周期锁保护下立刻取消长轮询/重连、下载与辅助协程并关闭底层 httpx 连接池
    async def stop(self) -> None:
        async with self._lifecycle_lock:
            await self._stop_locked()

    # 持有 _lifecycle_lock 时执行确定性停机与资源回收（含清空已注入旧客户端防重启崩溃）
    async def _stop_locked(self) -> None:
        self._stopping = True
        self._ready_event.clear()

        tasks: list[asyncio.Task[None]] = []
        if self._lifecycle_task is not None:
            if not self._lifecycle_task.done():
                self._lifecycle_task.cancel()
                tasks.append(self._lifecycle_task)
            self._lifecycle_task = None

        for task in list(self._inbound_tasks):
            if not task.done():
                task.cancel()
                tasks.append(task)
        self._inbound_tasks.clear()

        for task in list(self._aux_tasks):
            if not task.done():
                task.cancel()
                tasks.append(task)
        self._aux_tasks.clear()

        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

        for unsub in reversed(self._bus_unsubs):
            with contextlib.suppress(Exception):
                unsub()
        self._bus_unsubs.clear()

        if self._secret_unsub is not None:
            with contextlib.suppress(Exception):
                self._secret_unsub()
            self._secret_unsub = None

        injected = self._injected_client
        self._injected_client = None
        client = self._client
        self._client = None
        if client is not None:
            await client.aclose()
        if injected is not None and injected is not client:
            await injected.aclose()

        self._started_correlations.clear()
        self._bot_username = ""
        if self._config is None:
            self._state = "error" if self._last_error else "not_configured"
        elif not self._config.enabled:
            self._state = "disabled"
        else:
            self._state = "stopped"
        self._initial_probe_event.set()
        await self._emit_status()

    # 后台单协程全生命周期：先执行 getMe（瞬态指数退避 2s->60s、永久 401/403/404 立刻停试），就绪后进入长轮询
    async def _run_lifecycle(
        self,
        cfg: TelegramStoredConfig,
        client: TelegramClient,
    ) -> None:
        backoff = self._retry_base_seconds
        try:
            while not self._stopping:
                try:
                    me = await client.get_me()
                except asyncio.CancelledError:
                    raise
                except TelegramAPIError as exc:
                    if self._stopping:
                        return
                    safe_err = self._redact(str(exc), cfg=cfg)
                    if not is_transient_telegram_error(exc):
                        self._state = "error"
                        self._bot_username = ""
                        self._last_error = safe_err
                        self._ready_event.clear()
                        self._initial_probe_event.set()
                        self._log(f"启动鉴权或配置失败，停止重连：{safe_err}", cfg=cfg)
                        await self._emit_status()
                        return
                    wait_sec = resolve_telegram_retry_delay(exc.retry_after, backoff)
                    self._state = "error"
                    self._bot_username = ""
                    self._last_error = f"{safe_err}{_RECONNECT_NOTE_SUFFIX}"
                    self._ready_event.clear()
                    self._initial_probe_event.set()
                    self._log(f"启动连接瞬态失败（{wait_sec:.1f}s 后后台自动重连）：{safe_err}", cfg=cfg)
                    await self._emit_status()
                    await asyncio.sleep(wait_sec)
                    backoff = min(self._retry_max_seconds, max(self._retry_base_seconds, backoff * 2.0))
                    continue
                except Exception as exc:  # noqa: BLE001
                    if self._stopping:
                        return
                    safe_err = self._redact(f"{type(exc).__name__}: {exc}", cfg=cfg)
                    self._state = "error"
                    self._bot_username = ""
                    self._last_error = safe_err
                    self._ready_event.clear()
                    self._initial_probe_event.set()
                    self._log(f"启动连接发生未预期异常，停止重连：{safe_err}", cfg=cfg)
                    await self._emit_status()
                    return
                else:
                    self._bot_username = str(me.get("username") or me.get("id") or "bot")
                    self._state = "running"
                    self._last_error = ""
                    self._ready_event.set()
                    self._initial_probe_event.set()
                    self._log(
                        f"已连接 @{self._bot_username}，仅响应授权会话 chat_id={cfg.allowed_chat_id}"
                        f"（主会话 {cfg.chat_id}）。",
                        cfg=cfg,
                    )
                    await self._emit_status()
                    break

            poll_backoff = self._retry_base_seconds
            while not self._stopping:
                try:
                    await self.poll_once()
                    poll_backoff = self._retry_base_seconds
                except asyncio.CancelledError:
                    raise
                except TelegramAPIError as exc:
                    if self._stopping:
                        return
                    safe_err = self._redact(str(exc), cfg=cfg)
                    if not is_transient_telegram_error(exc):
                        self._state = "error"
                        self._last_error = safe_err
                        self._ready_event.clear()
                        self._log(f"轮询遭遇永久错误，停止轮询：{safe_err}", cfg=cfg)
                        await self._emit_status()
                        return
                    wait_sec = resolve_telegram_retry_delay(exc.retry_after, poll_backoff)
                    self._log(f"轮询失败（{wait_sec:.1f}s 后重试）：{safe_err}", cfg=cfg)
                    await asyncio.sleep(wait_sec)
                    poll_backoff = min(
                        self._retry_max_seconds,
                        max(self._retry_base_seconds, poll_backoff * 2.0),
                    )
                except Exception as exc:  # noqa: BLE001
                    if self._stopping:
                        return
                    safe_err = self._redact(f"{type(exc).__name__}: {exc}", cfg=cfg)
                    self._log(f"轮询处理异常（{poll_backoff:.1f}s 后重试）：{safe_err}", cfg=cfg)
                    await asyncio.sleep(poll_backoff)
                    poll_backoff = min(
                        self._retry_max_seconds,
                        max(self._retry_base_seconds, poll_backoff * 2.0),
                    )
        finally:
            self._initial_probe_event.set()
            if self._state == "starting":
                self._ready_event.clear()
                if self._stopping:
                    self._state = "stopped"
                else:
                    self._state = "error"
                    if not self._last_error:
                        self._last_error = "Telegram 生命周期任务在启动握手期间意外退出。"
                    with contextlib.suppress(Exception):
                        await self._emit_status()

    # 运行中免重启热更新 Telegram 配置：在生命周期锁内原子停旧、落盘与按新配置拉起，杜绝并发热切裂脑
    async def reconfigure(
        self,
        cfg: TelegramStoredConfig | None,
        *,
        persist: bool = True,
    ) -> dict[str, object]:
        if cfg is not None and not isinstance(cfg, TelegramStoredConfig):
            raise TypeError("cfg 必须是 TelegramStoredConfig 或 None。")
        async with self._lifecycle_lock:
            self._last_error = ""
            await self._stop_locked()
            if cfg is not None and persist:
                save_telegram_config(self._config_path, cfg)
            self._config = cfg
            if self._bus is not None and self._registry is not None:
                await self._start_locked(self._bus, self._registry)
            else:
                if cfg is None or (not cfg.enabled and not cfg.bot_token and not cfg.allowed_chat_id):
                    self._state = "not_configured"
                elif not cfg.enabled:
                    self._state = "disabled"
                else:
                    self._state = "stopped"
                self._initial_probe_event.set()
            return self.status_snapshot()

    # 读取当前已生效或落盘保存的配置，供探测接口执行防令牌转发守卫与双密钥脱敏
    def _resolve_saved_config(self, *, need_saved: bool) -> TelegramStoredConfig | None:
        if self._config is not None:
            return self._config
        if not need_saved:
            return None
        try:
            return load_telegram_config(self._config_path)
        except ValueError:
            return None

    # 非侵入连通测试：强制经 resolve_telegram_connection_params 防已存令牌跨源转发，且双份凭据全脱敏
    async def test_connection(
        self,
        *,
        bot_token: str = "",
        allowed_chat_id: str = "",
        proxy_url: str | None = None,
        api_base: str = "",
        send_test_message: bool = False,
    ) -> dict[str, object]:
        raw_token = str(bot_token or "").strip()
        raw_api = str(api_base or "").strip()
        saved = self._resolve_saved_config(
            need_saved=not raw_token or proxy_url is None or not raw_api
        )
        effective_token, effective_proxy, effective_api = resolve_telegram_connection_params(
            saved,
            bot_token=raw_token,
            proxy_url=proxy_url,
            api_base=raw_api,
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
            client_factory=self._client_factory,
        )
        if saved is not None and isinstance(result.get("error"), str) and result["error"]:
            result["error"] = redact_telegram_secrets(
                result["error"],
                bot_token=saved.bot_token,
                proxy_url=saved.proxy_url,
                api_base=saved.api_base,
            )
        return result

    # 非侵入自动识别 Chat ID：强制经 resolve_telegram_connection_params 校验，运行中同令牌提前引导防 409 冲突
    async def detect_chat_id(
        self,
        *,
        bot_token: str = "",
        proxy_url: str | None = None,
        api_base: str = "",
    ) -> dict[str, object]:
        raw_token = str(bot_token or "").strip()
        raw_api = str(api_base or "").strip()
        saved = self._resolve_saved_config(
            need_saved=not raw_token or proxy_url is None or not raw_api
        )
        effective_token, effective_proxy, effective_api = resolve_telegram_connection_params(
            saved,
            bot_token=raw_token,
            proxy_url=proxy_url,
            api_base=raw_api,
        )
        if (
            self._state == "running"
            and self._config is not None
            and effective_token
            and self._config.bot_token == effective_token
        ):
            return {
                "ok": False,
                "chat_id": self._config.allowed_chat_id,
                "chat_name": "",
                "username": "",
                "error": (
                    f"当前机器人正在主动值班轮询中（已绑定 chat_id：{self._config.allowed_chat_id}），"
                    "无法同时调用 getUpdates；如需重新自动获取，请先取消勾选「启用」并保存停用后再试。"
                ),
            }
        result = await detect_telegram_chat_id(
            effective_token,
            proxy_url=effective_proxy,
            api_base=effective_api,
            client_factory=self._client_factory,
        )
        if saved is not None and isinstance(result.get("error"), str) and result["error"]:
            result["error"] = redact_telegram_secrets(
                result["error"],
                bot_token=saved.bot_token,
                proxy_url=saved.proxy_url,
                api_base=saved.api_base,
            )
        return result

    # 后台尽力发送短超时 typing 状态反馈，避免阻塞 EventBus.publish(TurnStarted) 扇出延迟
    async def _send_typing_action(
        self,
        client: TelegramClient,
        allowed_chat_id: str,
    ) -> None:
        try:
            await client.send_chat_action(allowed_chat_id, "typing", timeout=3.0)
        except (TelegramAPIError, RuntimeError):
            pass

    # 观测本通道会话回合开始：登记活跃 correlation_id 并派生受追踪短超时后台任务发送 typing 反馈
    def _on_turn_started(self, event: BaseEvent) -> None:
        if not isinstance(event, TurnStarted) or self._stopping:
            return
        if not self.owns(event.chat_id):
            return
        if event.correlation_id:
            self._started_correlations.add(event.correlation_id)
        cfg = self._config
        client = self._client
        if cfg is None or not cfg.enabled or client is None:
            return
        task = asyncio.create_task(
            self._send_typing_action(client, cfg.allowed_chat_id),
            name=f"telegram-typing:{cfg.allowed_chat_id}",
        )
        self._aux_tasks.add(task)
        task.add_done_callback(self._aux_tasks.discard)

    # 观测本通道回合失败或取消事件：去重通知用户已停止或脱敏报错，停机阶段静默避免二次网络失败
    async def _on_turn_error(self, event: BaseEvent) -> None:
        if not isinstance(event, TurnError) or self._stopping:
            return
        if not self.owns(event.chat_id):
            return
        was_started = (
            event.correlation_id in self._started_correlations if event.correlation_id else True
        )
        if event.correlation_id:
            self._started_correlations.discard(event.correlation_id)
        if event.aborted:
            if was_started:
                await self._safe_deliver("已停止本次生成。")
            return
        safe_err = self._redact(event.error)
        self._log(f"对话回合异常：{safe_err}")
        await self._safe_deliver(f"执行出错：{safe_err}")

    # 出站投递入口：故障关闭拦截未启用/停机态与未授权 telegram:<other>，支持 >4096 分段、原生 CancelledError 与附件回传
    async def deliver(self, event: OutboundMessage) -> None:
        cfg = self._config
        client = self._client
        if cfg is None or not cfg.enabled or client is None or self._stopping:
            raise RuntimeError("Telegram 通道未就绪，无法投递消息。")
        if self.is_foreign_chat(event.chat_id):
            raise ValueError(f"拒绝向未授权 Telegram 会话投递：{event.chat_id!r}")
        if not self.owns(event.chat_id) and not event.mirror_proactive:
            raise ValueError(f"拒绝向非本通道归属会话投递：{event.chat_id!r}")

        if event.correlation_id:
            self._started_correlations.discard(event.correlation_id)

        clean_text = event.text.strip()
        if clean_text:
            footer_html, footer_plain = (
                format_turn_usage_footer(event.cache) if event.source == "chat" else ("", "")
            )
            await client.send_formatted_message(
                cfg.allowed_chat_id,
                event.text,
                footer_html=footer_html,
                footer_plain=footer_plain,
            )
        elif event.source == "chat" and not event.files:
            await client.send_message(cfg.allowed_chat_id, "（本轮回复为空）")

        if event.files:
            await self._deliver_outbound_files(event.files)

    # 尽力发送辅助提示消息（命令回复或脱敏错误提示），吞掉二次网络错误并写入脱敏日志
    async def _safe_deliver(self, text: str) -> None:
        cfg = self._config
        client = self._client
        if cfg is None or client is None or self._stopping:
            return
        try:
            await client.send_message(cfg.allowed_chat_id, text)
        except TelegramAPIError as exc:
            self._log(f"发送提示消息失败：{exc}", cfg=cfg)

    # 将本轮 send_file 收集到的出站文件逐个经零 TOCTOU 打开并回传（仅 sendPhoto 400 降级 sendDocument）
    async def _deliver_outbound_files(self, files: tuple[OutboundFile, ...]) -> None:
        cfg = self._config
        client = self._client
        if cfg is None or client is None:
            return
        for item in files:
            if self._stopping:
                return
            rel_path = str(item.rel_path or "").strip()
            caption = str(item.caption or "").strip()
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
                            await client.send_photo(
                                cfg.allowed_chat_id,
                                stream,
                                caption=outbound.caption,
                                filename=outbound.filename,
                            )
                        except TelegramAPIError as photo_exc:
                            if photo_exc.status_code != 400:
                                raise
                            self._log(f"sendPhoto 返回 400（将回退 sendDocument）：{photo_exc}", cfg=cfg)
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
                safe_err = self._redact(str(exc), cfg=cfg)
                self._log(f"回传文件失败（{rel_path}）：{safe_err}", cfg=cfg)
                await self._safe_deliver(f"发送文件 {Path(rel_path).name} 失败：{safe_err}")

    # 预检大小上限后异步下载 Telegram 入站附件并原子落盘至工作区 uploads/
    async def _download_inbound_attachments(
        self,
        attachments: tuple[TelegramIncomingAttachment, ...],
    ) -> list[AttachmentMeta]:
        client = self._client
        if client is None:
            raise RuntimeError("Telegram 客户端未初始化。")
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
                self.app.memory.workspace_dir,
                raw,
                filename=effective_name,
                media_type=att.media_type,
                max_bytes=MAX_ATTACHMENT_BYTES,
            )
            saved.append(meta)
        return saved

    # 后台下载入站附件并向 EventBus 发布 InboundMessage（异常全脱敏不拖垮轮询，/stop 可随时打断）
    async def _download_and_dispatch_inbound(
        self,
        incoming: TelegramIncomingMessage,
        cfg: TelegramStoredConfig,
        bus: EventBus,
    ) -> None:
        try:
            saved = await self._download_inbound_attachments(incoming.attachments)
        except asyncio.CancelledError:
            if not self._stopping:
                await self._safe_deliver("已停止本次生成。")
            raise
        except (ValueError, TelegramAPIError) as exc:
            safe_err = self._redact(str(exc), cfg=cfg)
            self._log(f"接收附件失败：{safe_err}", cfg=cfg)
            await self._safe_deliver(f"接收附件失败：{safe_err}")
            return

        if self._stopping or bus.closed:
            return
        turn_text = build_inbound_attachments_prompt(saved, incoming.text)
        await bus.publish(
            InboundMessage(
                chat_id=cfg.chat_id,
                channel_id=self.channel_id,
                text=turn_text,
                attachments=tuple(saved),
                correlation_id=uuid.uuid4().hex,
            )
        )

    # 格式化有限比率为一位小数百分比（拒绝布尔值、非数值与 NaN/Inf，非法值统一回退 N/A）
    @staticmethod
    def _format_rate_pct(rate: object) -> str:
        if isinstance(rate, (int, float)) and not isinstance(rate, bool):
            val = float(rate)
            if math.isfinite(val):
                return f"{val * 100:.1f}%"
        return "N/A"

    # 格式化单段持久化用量摘要（轮数、总 Token 与服务端缓存命中率）
    @staticmethod
    def _format_usage_brief(summary: object) -> str:
        if not isinstance(summary, dict):
            return "0 轮（0 tok，缓存 N/A）"
        raw_turns = summary.get("turns")
        turns = raw_turns if isinstance(raw_turns, int) and not isinstance(raw_turns, bool) else 0
        raw_total = summary.get("total_tokens")
        total_tok = raw_total if isinstance(raw_total, int) and not isinstance(raw_total, bool) else 0
        hit_str = TelegramChannel._format_rate_pct(summary.get("cache_hit_rate"))
        return f"{turns} 轮（{total_tok:,} tok，缓存 {hit_str}）"

    # 格式化 /status 命令返回的精简中文状态摘要（与 CacheMonitor.summary 与持久化 usage 字段严格对齐）
    async def _format_status(self, cfg: TelegramStoredConfig) -> str:
        st = await self.app.status()
        cache = st.get("cache") if isinstance(st.get("cache"), dict) else {}
        hit_str = self._format_rate_pct(cache.get("server_cache_hit_rate"))
        chat_jobs = len(self.app.schedule_store.list_jobs(chat_id=cfg.chat_id, active_only=True))
        watch = st.get("watch") if isinstance(st.get("watch"), dict) else {}
        if "error" in watch:
            safe_watch_err = self._redact(str(watch["error"]), cfg=cfg)
            watch_line = f"值班状态异常：{safe_watch_err}"
        else:
            last_rev = str(watch.get("last_daily_review_date") or "").strip()
            rev_suffix = f"｜最近复盘 {last_rev}" if last_rev else ""
            watch_line = (
                f"值班：未消费事件 {watch.get('unconsumed_events', 0)} 条"
                f"｜今日唤醒 {watch.get('today_wakes', 0)} 次{rev_suffix}"
            )
        usage = st.get("usage") if isinstance(st.get("usage"), dict) else {}
        all_time = usage.get("all_time") if isinstance(usage.get("all_time"), dict) else {}
        raw_all_turns = all_time.get("turns")
        all_turns = raw_all_turns if isinstance(raw_all_turns, int) and not isinstance(raw_all_turns, bool) else 0
        if all_turns > 0:
            usage_line = (
                f"持久化用量：今日 {self._format_usage_brief(usage.get('today'))}"
                f"｜累计 {self._format_usage_brief(all_time)}"
            )
        else:
            usage_line = "持久化用量：暂无记录"
        return (
            f"状态：运行中（会话 {cfg.chat_id}）\n"
            f"模型已配置：{'是' if st.get('llm_configured') else '否'}\n"
            f"消息总数：{st.get('messages', 0)}｜记忆文件数：{st.get('memory_files', 0)}｜生效定时任务：{chat_jobs}\n"
            f"{watch_line}\n"
            f"服务端 KV 命中率：{hit_str}｜检索引擎：{st.get('retriever', '-')}\n"
            f"{usage_line}"
        )

    # 处理 /jobs、/jobs all 与 /jobs cancel <job_id> 命令（严格限定当前授权会话并广播状态失效）
    async def _handle_jobs_command(self, cfg: TelegramStoredConfig, arg: str) -> str:
        clean_arg = arg.strip()
        if not clean_arg:
            jobs = self.app.schedule_store.list_jobs(chat_id=cfg.chat_id, active_only=True)
            body = format_jobs_list(jobs, include_inactive=False)
            if jobs:
                return f"{body}\n\n取消用法：/jobs cancel <job_id>｜查看全部：/jobs all"
            return body
        tokens = clean_arg.split()
        sub = tokens[0].lower()
        if sub == "all" and len(tokens) == 1:
            jobs = self.app.schedule_store.list_jobs(chat_id=cfg.chat_id, active_only=False)
            return format_jobs_list(jobs, include_inactive=True)
        if sub == "cancel" and len(tokens) == 2:
            try:
                cancelled = self.app.schedule_store.cancel_job(tokens[1], chat_id=cfg.chat_id)
            except Exception as exc:  # noqa: BLE001
                safe_err = self._redact(str(exc), cfg=cfg)
                return f"取消定时任务失败：{safe_err}"
            if self._bus is not None and not self._bus.closed:
                await self._bus.publish(
                    StateChanged(
                        scope="jobs",
                        chat_id=cfg.chat_id,
                        detail=f"cancel:{cancelled.job_id}",
                    )
                )
            return f"已取消定时任务 `{cancelled.job_id}`（原内容：{cancelled.payload}）。"
        return "用法：/jobs [all | cancel <job_id>]"

    # 处理 /inbox、/watch（/watches）与 /log [YYYY-MM-DD] 值班透明查看命令（有界截断防 429，报错统一脱敏）
    def _handle_watch_view_command(self, cfg: TelegramStoredConfig, cmd: str, arg: str) -> str:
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
            if cmd in {"/watch", "/watches"}:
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
                    f"（{target_day.isoformat()} 日志较长，仅展示最近部分；"
                    f"完整内容见 data/workspace/watch/log/{target_day.isoformat()}.md）\n\n"
                    + body[-_MAX_WATCH_VIEW_CHARS:]
                )
            return body
        except Exception as exc:  # noqa: BLE001
            safe_err = self._redact(f"{type(exc).__name__}: {exc}", cfg=cfg)
            return f"读取值班文件失败：{safe_err}"

    # 处理 /model 与 /model <name> 命令：无参列出模型，有参先校验配置存在再执行热切换并广播模型失效
    async def _handle_model_command(self, cfg: TelegramStoredConfig, arg: str) -> str:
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
            safe_err = self._redact(str(exc), cfg=cfg)
            return f"切换模型失败：{safe_err}"
        if self._bus is not None and not self._bus.closed:
            await self._bus.publish(StateChanged(scope="models", detail=arg))
        return f"已热切换当前模型为：{arg}"

    # 取消全部在途附件下载任务并等待其彻底退场，防止陈旧附件在 /new 之后继续向总线派发入站消息
    async def _cancel_and_wait_inbound_tasks(self) -> int:
        tasks = [t for t in list(self._inbound_tasks) if not t.done()]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        return len(tasks)

    # 分发单条已授权用户的斜杠命令（/stop 经 EventBus 发布 TurnAbortRequested 绝不绕过总线）
    async def _handle_slash_command(self, cfg: TelegramStoredConfig, text: str) -> str:
        parts = text.strip().split(maxsplit=1)
        cmd_raw = parts[0].split("@", 1)[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""
        if cmd_raw in {"/start", "/help"}:
            return _HELP_TEXT
        if cmd_raw == "/stop":
            cancelled_dl = 0
            for task in list(self._inbound_tasks):
                if not task.done():
                    task.cancel()
                    cancelled_dl += 1
            was_busy = self.app.is_session_busy(cfg.chat_id) or cancelled_dl > 0
            if self._bus is not None and not self._bus.closed:
                await self._bus.publish(
                    TurnAbortRequested(
                        chat_id=cfg.chat_id,
                        reason="用户在 Telegram 发送了 /stop",
                        clear_pending=True,
                    )
                )
            if was_busy:
                return "已发送停止信号，正在中止当前生成。"
            return "当前没有正在进行的回复。"
        if cmd_raw == "/status":
            return await self._format_status(cfg)
        if cmd_raw == "/brief":
            return await self.app.brief_command(cfg.chat_id, arg)
        if cmd_raw == "/jobs":
            return await self._handle_jobs_command(cfg, arg)
        if cmd_raw in {"/inbox", "/watch", "/watches", "/log"}:
            return self._handle_watch_view_command(cfg, cmd_raw, arg)
        if cmd_raw == "/gmail":
            if cfg.allowed_chat_id.startswith("-"):
                return "Gmail 仅支持私聊。"
            return await self.app.gmail.command(cfg.chat_id, arg)
        if cmd_raw == "/model":
            return await self._handle_model_command(cfg, arg)
        if cmd_raw == "/memory":
            return self.app.memory_overview()
        if cmd_raw == "/new":
            await self._cancel_and_wait_inbound_tasks()
            await self.app.start_new_session(cfg.chat_id)
            return "已开启全新空白对话（历史聊天记录已保留，不会再带入当前上下文）。"
        if cmd_raw == "/refresh":
            await self.app.reset_session_prompt(cfg.chat_id)
            return "已刷新系统提示词并重置压缩状态。"
        return f"未知命令：{cmd_raw}\n\n{_HELP_TEXT}"

    # 处理单条 Telegram Update：先原子持久化 offset 再更新内存，严格单人白名单过滤并经 EventBus 派发
    async def handle_update(self, update: Mapping[str, object]) -> None:
        cfg = self._config
        if cfg is None:
            return
        raw_uid = update.get("update_id")
        if isinstance(raw_uid, int) and not isinstance(raw_uid, bool) and raw_uid >= self._offset:
            next_offset = raw_uid + 1
            save_update_offset(self._offset_path, next_offset)
            self._offset = next_offset

        message = update.get("message")
        if not isinstance(message, Mapping):
            return
        chat = message.get("chat")
        if not isinstance(chat, Mapping):
            return
        incoming_chat_id = _extract_chat_id(chat)
        if incoming_chat_id is None or incoming_chat_id != cfg.allowed_chat_id:
            self._log(f"已静默拦截未授权会话消息：chat_id={incoming_chat_id or '?'}", cfg=cfg)
            return

        incoming = parse_telegram_incoming_message(message)
        if incoming is None:
            return

        if not incoming.attachments and incoming.text.startswith("/"):
            reply = await self._handle_slash_command(cfg, incoming.text)
            await self._safe_deliver(reply)
            return

        if isinstance(self.app.llm, NoopModelClient):
            await self._safe_deliver(
                "尚未配置可用模型，请先在 Linux 主机运行 `uv run python -m personal_assistant setup` 配置 config/models.dsl。"
            )
            return

        bus = self._bus
        if bus is None or bus.closed:
            raise RuntimeError("TelegramChannel 尚未绑定活跃 EventBus，拒绝绕过总线执行对话。")

        if incoming.attachments:
            # 下载前即刻拦截明显超限附件，零带宽消耗且不派生后台下载任务
            for att in incoming.attachments:
                if att.file_size is not None and att.file_size > MAX_ATTACHMENT_BYTES:
                    msg = (
                        f"接收附件失败：附件 {att.filename} 大小（{att.file_size} 字节）"
                        "超过 20 MiB 上限，已拒绝下载。"
                    )
                    self._log(msg, cfg=cfg)
                    await self._safe_deliver(msg)
                    return
            task = asyncio.create_task(
                self._download_and_dispatch_inbound(incoming, cfg, bus),
                name=f"telegram-inbound-attachment:{cfg.allowed_chat_id}",
            )
            self._inbound_tasks.add(task)
            task.add_done_callback(self._inbound_tasks.discard)
            return

        await bus.publish(
            InboundMessage(
                chat_id=cfg.chat_id,
                channel_id=self.channel_id,
                text=incoming.text,
                correlation_id=uuid.uuid4().hex,
            )
        )

    # 执行单轮纯异步 getUpdates 拉取与分发（便于确定性单元测试），返回本次处理的更新条数
    async def poll_once(self, *, timeout: int | None = None) -> int:
        cfg = self._config
        if cfg is None:
            return 0
        client = self._ensure_client(cfg)
        poll_sec = cfg.poll_timeout if timeout is None else max(0, int(timeout))
        updates = await client.get_updates(
            offset=self._offset if self._offset > 0 else None,
            timeout=poll_sec,
        )
        for update in updates:
            if self._stopping:
                break
            await self.handle_update(update)
        return len(updates)
