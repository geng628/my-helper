"""Layer 3 纯异步事件驱动 TelegramChannel：零线程长轮询、指数退避重连、单人白名单、热重载与收发附件闭环。"""
from __future__ import annotations

import asyncio
import contextlib
import json
import sys
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, TextIO

from personal_assistant.ai import NoopModelClient
from personal_assistant.assistant.app import AssistantApp
from personal_assistant.assistant.attachments import AttachmentMeta
from personal_assistant.assistant.channels import ChannelCapabilities, ChannelRegistry
from personal_assistant.assistant.channels import telegram_commands as _telegram_commands
from personal_assistant.assistant.channels import telegram_media as _telegram_media
from personal_assistant.assistant.channels.telegram_config import (
    TelegramStoredConfig, load_telegram_config, save_telegram_config,
)
from personal_assistant.assistant.channels.telegram_format import format_turn_usage_footer
from personal_assistant.assistant.events import (
    BaseEvent, ChannelState, ChannelStatusChanged, EventBus,
    InboundMessage, OutboundMessage, TurnError, TurnStarted,
)
from personal_assistant.assistant.telegram_client import (
    TelegramAPIError, TelegramClient, is_transient_telegram_error,
    redact_telegram_secrets, redact_telegram_token, resolve_telegram_retry_delay,
)
from personal_assistant.assistant.watchman import DEFAULT_DAILY_REVIEW_TIME, DEFAULT_WATCH_INTERVAL_SECONDS
from personal_assistant.shared.primitives import atomic_write_text, reject_symlink, require_non_negative_float

if TYPE_CHECKING:
    from personal_assistant.assistant.channels.telegram_media import (
        TelegramClientFactory,
        TelegramIncomingAttachment,
    )

DEFAULT_RECONNECT_BASE_SECONDS = 2.0
DEFAULT_RECONNECT_MAX_SECONDS = 60.0

_RECONNECT_NOTE_SUFFIX = "（后台自动重连中…）"

__all__ = [
    "DEFAULT_RECONNECT_BASE_SECONDS",
    "DEFAULT_RECONNECT_MAX_SECONDS",
    "TelegramChannel",
    "load_update_offset",
    "save_update_offset",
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


# 根据配置对象与可选错误文案解析非运行态通道状态
def _resolve_inactive_state(
    cfg: TelegramStoredConfig | None,
    *,
    last_error: str = "",
    empty_disabled_as_unconfigured: bool = False,
) -> ChannelState:
    if cfg is None:
        return "error" if last_error else "not_configured"
    if not cfg.enabled:
        if empty_disabled_as_unconfigured and not cfg.bot_token and not cfg.allowed_chat_id:
            return "not_configured"
        return "disabled"
    return "stopped"


# 解析 Telegram 配置文件默认路径（优先用户配置目录，回退数据根目录）
def _default_config_path(app: AssistantApp, config_path: Path | None) -> Path:
    if config_path is not None:
        return config_path
    base_dir = app.user_config_dir if app.user_config_dir is not None else (app.data_root / "config")
    return base_dir / "telegram.json"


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
        self._config_path = _default_config_path(app, config_path)
        self._offset_path = (
            offset_path if offset_path is not None else (app.data_root / "state" / "telegram_offset.json")
        )
        self._offset = load_update_offset(self._offset_path)
        self._retry_base_seconds = base_sec
        self._retry_max_seconds = max_sec
        self._log_stream = log_stream if log_stream is not None else sys.stderr
        self._client_factory: TelegramClientFactory = client_factory or _telegram_media.default_telegram_client_factory
        self._injected_client: TelegramClient | None = client
        self._client: TelegramClient | None = client

        self._bus: EventBus | None = None
        self._registry: ChannelRegistry | None = None
        clean_boot_err = str(boot_error or "").strip()
        self._state: ChannelState = _resolve_inactive_state(config, last_error=clean_boot_err)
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
        resolved_cfg_path = _default_config_path(app, config_path)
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
            "watch_interval": cfg.watch_interval if cfg is not None else DEFAULT_WATCH_INTERVAL_SECONDS,
            "daily_review_time": cfg.daily_review_time if cfg is not None else DEFAULT_DAILY_REVIEW_TIME,
            "last_error": self._last_error,
            "config_redacted": cfg.redacted_dict() if cfg is not None else None,
        }

    # 有界等待指定 asyncio.Event 置位，超时返回 False（绝不忙等）
    async def _wait_event(self, event: asyncio.Event, timeout: float) -> bool:
        wait_sec = require_non_negative_float(timeout, "timeout")
        try:
            await asyncio.wait_for(event.wait(), timeout=wait_sec)
            return True
        except TimeoutError:
            return False

    # 等待通道完成启动握手进入 running 态（供启动日志与确定性测试使用，绝不忙等）
    async def wait_until_ready(self, *, timeout: float = 5.0) -> bool:
        return await self._wait_event(self._ready_event, timeout)

    # 等待首轮 getMe 探测落定（成功进入 running 或报错进入 error 即刻返回，供 Web 热配置及时反馈状态）
    async def wait_initial_probe(self, *, timeout: float = 5.0) -> bool:
        return await self._wait_event(self._initial_probe_event, timeout)

    # 全链路脱敏文本中的 bot_token 与代理/反代 URL 凭据
    def _redact(self, text: str, *, cfg: TelegramStoredConfig | None = None) -> str:
        active = cfg if cfg is not None else self._config
        if active is None:
            return redact_telegram_token(text)
        return redact_telegram_secrets(
            text, bot_token=active.bot_token, proxy_url=active.proxy_url, api_base=active.api_base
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

    # 逆序解绑全部已登记的 EventBus 订阅回调并清空列表
    def _clear_bus_unsubs(self) -> None:
        for unsub in reversed(self._bus_unsubs):
            with contextlib.suppress(Exception):
                unsub()
        self._bus_unsubs.clear()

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

    # 计算下一次指数退避等待秒数（受限于基础退避与上限退避）
    def _next_backoff(self, current: float) -> float:
        return min(self._retry_max_seconds, max(self._retry_base_seconds, current * 2.0))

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
        self._clear_bus_unsubs()

        cfg = self._config
        self._bind_secret_supplier(bus, cfg)

        if cfg is None or not cfg.enabled:
            self._state = _resolve_inactive_state(
                cfg, last_error=self._last_error, empty_disabled_as_unconfigured=True
            )
            self._bot_username = ""
            if cfg is not None:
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
            self._run_lifecycle(cfg, client), name="telegram-channel-lifecycle"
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

        for bucket in (self._inbound_tasks, self._aux_tasks):
            for task in list(bucket):
                if not task.done():
                    task.cancel()
                    tasks.append(task)
            bucket.clear()

        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

        self._clear_bus_unsubs()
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
        self._state = _resolve_inactive_state(self._config, last_error=self._last_error)
        self._initial_probe_event.set()
        await self._emit_status()

    # 统一更新通道错误态字段、输出脱敏日志并向总线广播状态变更
    async def _fail_lifecycle(
        self,
        cfg: TelegramStoredConfig,
        *,
        error: str,
        log_msg: str,
        clear_bot_username: bool = True,
        mark_initial_probe: bool = False,
    ) -> None:
        self._state = "error"
        if clear_bot_username:
            self._bot_username = ""
        self._last_error = error
        self._ready_event.clear()
        if mark_initial_probe:
            self._initial_probe_event.set()
        self._log(log_msg, cfg=cfg)
        await self._emit_status()

    # 后台单协程全生命周期：先执行 getMe（瞬态指数退避 2s->60s、永久 401/403/404 立刻停试），就绪后进入长轮询
    async def _run_lifecycle(self, cfg: TelegramStoredConfig, client: TelegramClient) -> None:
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
                        await self._fail_lifecycle(
                            cfg, error=safe_err, log_msg=f"启动鉴权或配置失败，停止重连：{safe_err}", mark_initial_probe=True
                        )
                        return
                    wait_sec = resolve_telegram_retry_delay(exc.retry_after, backoff)
                    await self._fail_lifecycle(
                        cfg, error=f"{safe_err}{_RECONNECT_NOTE_SUFFIX}",
                        log_msg=f"启动连接瞬态失败（{wait_sec:.1f}s 后后台自动重连）：{safe_err}", mark_initial_probe=True,
                    )
                    await asyncio.sleep(wait_sec)
                    backoff = self._next_backoff(backoff)
                    continue
                except Exception as exc:  # noqa: BLE001
                    if self._stopping:
                        return
                    safe_err = self._redact(f"{type(exc).__name__}: {exc}", cfg=cfg)
                    await self._fail_lifecycle(
                        cfg, error=safe_err, log_msg=f"启动连接发生未预期异常，停止重连：{safe_err}", mark_initial_probe=True
                    )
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
                        await self._fail_lifecycle(
                            cfg, error=safe_err, log_msg=f"轮询遭遇永久错误，停止轮询：{safe_err}", clear_bot_username=False
                        )
                        return
                    wait_sec = resolve_telegram_retry_delay(exc.retry_after, poll_backoff)
                    self._log(f"轮询失败（{wait_sec:.1f}s 后重试）：{safe_err}", cfg=cfg)
                    await asyncio.sleep(wait_sec)
                    poll_backoff = self._next_backoff(poll_backoff)
                except Exception as exc:  # noqa: BLE001
                    if self._stopping:
                        return
                    safe_err = self._redact(f"{type(exc).__name__}: {exc}", cfg=cfg)
                    self._log(f"轮询处理异常（{poll_backoff:.1f}s 后重试）：{safe_err}", cfg=cfg)
                    await asyncio.sleep(poll_backoff)
                    poll_backoff = self._next_backoff(poll_backoff)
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
        self, cfg: TelegramStoredConfig | None, *, persist: bool = True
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
                self._state = _resolve_inactive_state(cfg, empty_disabled_as_unconfigured=True)
                self._initial_probe_event.set()
            return self.status_snapshot()

    # 读取当前已生效或落盘保存的配置，供探测接口执行防令牌转发守卫与双密钥脱敏
    def _resolve_saved_config(
        self, *, raw_token: str, proxy_url: str | None, raw_api: str
    ) -> TelegramStoredConfig | None:
        if self._config is not None:
            return self._config
        if raw_token and proxy_url is not None and raw_api:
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
        raw_token, raw_api = str(bot_token or "").strip(), str(api_base or "").strip()
        saved = self._resolve_saved_config(raw_token=raw_token, proxy_url=proxy_url, raw_api=raw_api)
        return await _telegram_media.probe_telegram_connection(
            saved=saved,
            bot_token=raw_token,
            allowed_chat_id=allowed_chat_id,
            proxy_url=proxy_url,
            api_base=raw_api,
            send_test_message=send_test_message,
            client_factory=self._client_factory,
        )

    # 非侵入自动识别 Chat ID：强制经 resolve_telegram_connection_params 校验，运行中同令牌提前引导防 409 冲突
    async def detect_chat_id(
        self, *, bot_token: str = "", proxy_url: str | None = None, api_base: str = ""
    ) -> dict[str, object]:
        raw_token, raw_api = str(bot_token or "").strip(), str(api_base or "").strip()
        saved = self._resolve_saved_config(raw_token=raw_token, proxy_url=proxy_url, raw_api=raw_api)
        return await _telegram_media.probe_telegram_chat_id(
            saved=saved,
            running_config=self._config,
            is_running=self._state == "running",
            bot_token=raw_token,
            proxy_url=proxy_url,
            api_base=raw_api,
            client_factory=self._client_factory,
        )

    # 后台尽力发送短超时 typing 状态反馈，避免阻塞 EventBus.publish(TurnStarted) 扇出延迟
    async def _send_typing_action(self, client: TelegramClient, allowed_chat_id: str) -> None:
        try:
            await client.send_chat_action(allowed_chat_id, "typing", timeout=3.0)
        except (TelegramAPIError, RuntimeError):
            pass

    # 观测本通道会话回合开始：登记活跃 correlation_id 并派生受追踪短超时后台任务发送 typing 反馈
    def _on_turn_started(self, event: BaseEvent) -> None:
        if not isinstance(event, TurnStarted) or self._stopping or not self.owns(event.chat_id):
            return
        if event.correlation_id:
            self._started_correlations.add(event.correlation_id)
        cfg, client = self._config, self._client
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
        if not isinstance(event, TurnError) or self._stopping or not self.owns(event.chat_id):
            return
        was_started = event.correlation_id in self._started_correlations if event.correlation_id else True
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
        cfg, client = self._config, self._client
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
                cfg.allowed_chat_id, event.text, footer_html=footer_html, footer_plain=footer_plain
            )
        elif event.source == "chat" and not event.files:
            await client.send_message(cfg.allowed_chat_id, "（本轮回复为空）")

        if event.files:
            await _telegram_media.deliver_telegram_outbound_files(
                client, cfg, event.files,
                workspace_dir=self.app.memory.workspace_dir, data_root=self.app.data_root,
                is_stopping=lambda: self._stopping,
                redact=lambda text: self._redact(text, cfg=cfg),
                log=lambda msg: self._log(msg, cfg=cfg), safe_deliver=self._safe_deliver,
            )

    # 尽力发送辅助提示消息（命令回复或脱敏错误提示），吞掉二次网络错误并写入脱敏日志
    async def _safe_deliver(self, text: str) -> None:
        cfg, client = self._config, self._client
        if cfg is None or client is None or self._stopping:
            return
        try:
            await client.send_message(cfg.allowed_chat_id, text)
        except TelegramAPIError as exc:
            self._log(f"发送提示消息失败：{exc}", cfg=cfg)

    # 薄委托入站附件下载入口（保留方法边界以便测试精确拦截与验证取消退场）
    async def _download_inbound_attachments(
        self, attachments: tuple[TelegramIncomingAttachment, ...]
    ) -> list[AttachmentMeta]:
        client = self._client
        if client is None:
            raise RuntimeError("Telegram 客户端未初始化。")
        return await _telegram_media.download_telegram_inbound_attachments(client, self.app.memory.workspace_dir, attachments)

    # 同步发出取消信号中断全部在途附件下载任务并返回受影响数量（供 /stop 使用）
    def _cancel_inbound_tasks(self) -> int:
        tasks = [task for task in list(self._inbound_tasks) if not task.done()]
        for task in tasks:
            task.cancel()
        return len(tasks)

    # 取消全部在途附件下载任务并等待其彻底退场，防止陈旧附件在 /new 之后继续向总线派发入站消息
    async def _cancel_and_wait_inbound_tasks(self) -> int:
        tasks = [task for task in list(self._inbound_tasks) if not task.done()]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        return len(tasks)

    # 薄委托格式化单段持久化用量摘要（保留类内入口供状态单测复用）
    @staticmethod
    def _format_usage_brief(summary: object) -> str:
        return _telegram_commands.format_usage_brief(summary)

    # 薄委托格式化 /status 状态摘要
    async def _format_status(self, cfg: TelegramStoredConfig) -> str:
        return await _telegram_commands.format_telegram_status(
            self.app, cfg, redact=lambda text: self._redact(text, cfg=cfg)
        )

    # 薄委托分发已授权用户的斜杠命令
    async def _handle_slash_command(self, cfg: TelegramStoredConfig, text: str) -> str:
        return await _telegram_commands.dispatch_telegram_slash_command(
            self.app,
            self._bus,
            cfg,
            text,
            redact=lambda raw: self._redact(raw, cfg=cfg),
            cancel_inbound_tasks=self._cancel_inbound_tasks,
            cancel_and_wait_inbound_tasks=self._cancel_and_wait_inbound_tasks,
        )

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
        incoming_chat_id = _telegram_media.extract_telegram_chat_id(chat)
        if incoming_chat_id is None or incoming_chat_id != cfg.allowed_chat_id:
            self._log(f"已静默拦截未授权会话消息：chat_id={incoming_chat_id or '?'}", cfg=cfg)
            return

        incoming = _telegram_media.parse_telegram_incoming_message(message)
        if incoming is None:
            return

        if not incoming.attachments and incoming.text.startswith("/"):
            await self._safe_deliver(await self._handle_slash_command(cfg, incoming.text))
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
            await _telegram_media.enqueue_telegram_inbound_attachments(
                incoming=incoming, cfg=cfg, bus=bus, channel_id=self.channel_id,
                inbound_tasks=self._inbound_tasks, download_fn=self._download_inbound_attachments,
                is_stopping=lambda: self._stopping, redact=lambda raw: self._redact(raw, cfg=cfg),
                log=lambda msg: self._log(msg, cfg=cfg), safe_deliver=self._safe_deliver,
            )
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
            offset=self._offset if self._offset > 0 else None, timeout=poll_sec
        )
        for update in updates:
            if self._stopping:
                break
            await self.handle_update(update)
        return len(updates)
