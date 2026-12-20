"""Layer 3 纯异步事件驱动 FeishuChannel：零 SDK 长连接收消息、极速 ACK、白名单与附件收发。"""
from __future__ import annotations

import asyncio
import contextlib
import json
import random
import sys
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TextIO

from personal_assistant.assistant.app import AssistantApp
from personal_assistant.assistant.attachments import MAX_ATTACHMENT_BYTES, OutboundFile, open_workspace_file
from personal_assistant.assistant.channels import ChannelCapabilities, ChannelRegistry
from personal_assistant.assistant.channels.feishu_client import (
    FeishuAPIError, FeishuClient, is_transient_feishu_error,
)
from personal_assistant.assistant.channels.feishu_config import (
    FeishuStoredConfig, load_feishu_config, redact_feishu_secrets,
)
from personal_assistant.assistant.channels.feishu_events import (
    FeishuIncomingAttachment, FeishuIncomingMessage, dispatch_feishu_inbound, parse_feishu_event,
)
from personal_assistant.assistant.channels.feishu_pbbp2 import (
    FRAME_TYPE_CONTROL, FRAME_TYPE_DATA, MSG_TYPE_EVENT, MSG_TYPE_PONG, FeishuFrameCombiner,
    FeishuWSAuthError, FeishuWSError, build_ack_frame, build_ping_frame,
    decode_frame_payload, decode_pbbp2_frame, encode_pbbp2_frame,
)
from personal_assistant.assistant.channels.feishu_ws import AsyncFeishuWebSocket
from personal_assistant.assistant.channels.usage_footer import format_plain_usage_footer
from personal_assistant.assistant.events import (
    ChannelState, ChannelStatusChanged, EventBus, OutboundMessage,
)
from personal_assistant.assistant.watchman import DEFAULT_DAILY_REVIEW_TIME, DEFAULT_WATCH_INTERVAL_SECONDS
from personal_assistant.shared.primitives import require_non_negative_float as _nnf

DEFAULT_RECONNECT_BASE_SECONDS = 2.0
DEFAULT_RECONNECT_MAX_SECONDS = 60.0
FEISHU_MAX_IMAGE_BYTES = 10 * 1024 * 1024
_DEDUP_CAPACITY = 512
_FEISHU_PHOTO_MIMES = frozenset({"image/png", "image/jpeg", "image/webp", "image/gif"})
FeishuClientFactory = Callable[[FeishuStoredConfig], FeishuClient]
FeishuWSConnector = Callable[[str], Awaitable[AsyncFeishuWebSocket]]

__all__ = [
    "DEFAULT_RECONNECT_BASE_SECONDS", "DEFAULT_RECONNECT_MAX_SECONDS", "FEISHU_MAX_IMAGE_BYTES",
    "FeishuChannel", "FeishuClientFactory", "FeishuIncomingAttachment", "FeishuIncomingMessage",
    "FeishuWSConnector", "parse_feishu_event",
]


# 构造默认飞书 REST 客户端工厂
def _default_client_factory(cfg: FeishuStoredConfig) -> FeishuClient:
    return FeishuClient(cfg.app_id, cfg.app_secret, domain=cfg.domain)


# 构造默认纯异步 RFC 6455 WebSocket 建连工厂
async def _default_ws_connector(url: str) -> AsyncFeishuWebSocket:
    return await AsyncFeishuWebSocket.connect(url)


# 根据启动配置与初始化错误解析通道初始状态
def _resolve_initial_state(config: FeishuStoredConfig | None, boot_error: str) -> ChannelState:
    if boot_error:
        return "error"
    if config is None:
        return "not_configured"
    if not config.enabled:
        return "disabled"
    return "stopped"


# 纯异步事件驱动 FeishuChannel（实现 ChannelAdapter 协议，零重型 SDK 依赖）
class FeishuChannel:
    channel_id: str = "feishu"
    chat_prefixes: tuple[str, ...] = ("feishu:",)
    mirrors_proactive_to_peers: bool = False
    receives_proactive_mirror: bool = True

    # 初始化通道依赖、重连退避参数与去重状态
    def __init__(
        self, *, app: AssistantApp, config: FeishuStoredConfig | None = None, config_path: Path | None = None,
        client_factory: FeishuClientFactory | None = None, ws_connector: FeishuWSConnector | None = None,
        retry_base_seconds: float = DEFAULT_RECONNECT_BASE_SECONDS, boot_error: str = "",
        retry_max_seconds: float = DEFAULT_RECONNECT_MAX_SECONDS, log_stream: TextIO | None = None,
    ) -> None:
        self.app, self._config = app, config
        self._config_path = config_path or (app.user_config_dir or app.data_root / "config") / "feishu.json"
        self._client_factory = client_factory or _default_client_factory
        self._ws_connector = ws_connector or _default_ws_connector
        self._retry_base = max(0.05, _nnf(retry_base_seconds, "retry_base_seconds"))
        self._retry_max = max(self._retry_base, _nnf(retry_max_seconds, "retry_max_seconds"))
        self._log_stream = log_stream if log_stream is not None else sys.stderr
        self._bus: EventBus | None = None
        self._client: FeishuClient | None = None
        self._ws: AsyncFeishuWebSocket | None = None
        self._loop_task: asyncio.Task[None] | None = None
        self._inbound_tasks: set[asyncio.Task[None]] = set()
        self._seen_ids: OrderedDict[str, None] = OrderedDict()
        self._ready_event, self._stopping = asyncio.Event(), False
        self._state: ChannelState = _resolve_initial_state(config, boot_error)
        self._last_error, self._last_pong_at = boot_error, 0.0
        self._unregister_redactor: Callable[[], None] | None = None

    # 从 AssistantApp 自动装配 FeishuChannel（加载 feishu.json，损坏记错不崩主循环）
    @classmethod
    def from_app(
        cls, app: AssistantApp, *, config_path: Path | None = None, log_stream: TextIO | None = None,
        client_factory: FeishuClientFactory | None = None, ws_connector: FeishuWSConnector | None = None,
        retry_base_seconds: float = DEFAULT_RECONNECT_BASE_SECONDS,
        retry_max_seconds: float = DEFAULT_RECONNECT_MAX_SECONDS,
    ) -> FeishuChannel:
        stream = log_stream if log_stream is not None else sys.stderr
        resolved = config_path or ((app.user_config_dir or (app.data_root / "config")) / "feishu.json")
        saved, boot_error = None, ""
        try:
            saved = load_feishu_config(resolved)
        except ValueError as exc:
            boot_error = app.bus.redactor.redact_text(redact_feishu_secrets(str(exc)))
            print(f"[feishu] 已存配置异常：{boot_error}", file=stream, flush=True)
        return cls(
            app=app, config=saved, config_path=resolved, client_factory=client_factory,
            ws_connector=ws_connector, retry_base_seconds=retry_base_seconds,
            retry_max_seconds=retry_max_seconds, boot_error=boot_error, log_stream=stream,
        )

    # 返回当前绑定后的规范化主会话 ID
    @property
    def primary_chat_id(self) -> str:
        return self._config.chat_id if self._config is not None else ""

    # 返回当前生效的只读配置对象
    @property
    def config(self) -> FeishuStoredConfig | None:
        return self._config

    # 声明通道静态能力供注册表零硬编码路由
    @property
    def capabilities(self) -> ChannelCapabilities:
        return ChannelCapabilities(
            chat_prefixes=self.chat_prefixes, default_chat_id=self.primary_chat_id,
            mirrors_proactive_to_peers=False, receives_proactive_mirror=True, supports_attachments=True,
        )

    # 仅唯一授权配置中非空的 feishu:<allowed_open_id>
    def owns(self, chat_id: str) -> bool:
        return self._config is not None and bool(self._config.chat_id) and chat_id == self._config.chat_id

    # 仅在长连接已建连且已绑定授权用户时声明可接收主动镜像
    def is_ready(self) -> bool:
        cfg = self._config
        return bool(self._state == "running" and self._client and cfg and cfg.allowed_open_id and cfg.enabled)

    # 导出绝不含 app_secret 的脱敏运行状态快照
    def status_snapshot(self) -> dict[str, object]:
        cfg = self._config
        return {
            "state": self._state,
            "allowed_open_id": cfg.allowed_open_id if cfg is not None else "",
            "primary_chat_id": cfg.chat_id if cfg is not None else "",
            "watch_interval": cfg.watch_interval if cfg is not None else DEFAULT_WATCH_INTERVAL_SECONDS,
            "daily_review_time": cfg.daily_review_time if cfg is not None else DEFAULT_DAILY_REVIEW_TIME,
            "last_error": self._last_error,
            "config_redacted": cfg.redacted_dict() if cfg is not None else None,
        }

    # 等待通道完成长连接握手进入 running 态
    async def wait_until_ready(self, *, timeout: float = 5.0) -> bool:
        limit = _nnf(timeout, "timeout")
        try:
            await asyncio.wait_for(self._ready_event.wait(), timeout=limit)
            return True
        except TimeoutError:
            return False

    # 统一脱敏日志文本
    def _redact(self, text: str) -> str:
        secret = self._config.app_secret if self._config is not None else ""
        return self.app.bus.redactor.redact_text(redact_feishu_secrets(text, app_secret=secret))

    # 输出带通道前缀的脱敏运行日志
    def _log(self, message: str) -> None:
        print(f"[feishu] {self._redact(message)}", file=self._log_stream, flush=True)

    # 更新状态并向事件总线广播脱敏状态变更
    async def _set_state(self, state: ChannelState, *, last_error: str = "") -> None:
        self._state = state
        self._last_error = self._redact(last_error) if last_error else ""
        if self._bus is not None and not self._bus.closed:
            snap = self.status_snapshot()
            await self._bus.publish(ChannelStatusChanged(self.channel_id, state, snap, self._last_error))

    # 启动通道：注册脱敏供应器并在后台任务维持长连接循环
    async def start(self, bus: EventBus, registry: ChannelRegistry) -> None:
        del registry
        self._bus, self._stopping, err = bus, False, self._last_error
        self._ready_event.clear()
        cfg = self._config
        if cfg is None:
            await self._set_state("error" if err else "not_configured", last_error=err)
            return
        if not cfg.enabled:
            await self._set_state("disabled")
            return
        self._client = self._client_factory(cfg)
        self._unregister_redactor = bus.redactor.register_supplier(
            lambda: tuple(s for s in (cfg.app_secret, self._client.cached_token if self._client else "") if s)
        )
        await self._set_state("starting")
        self._loop_task = asyncio.create_task(self._connection_loop(cfg), name="feishu-ws-loop")

    # 幂等停止通道：取消重连与入站任务并释放 Socket 与 HTTP 连接池
    async def stop(self) -> None:
        self._stopping = True
        self._ready_event.clear()
        if self._ws is not None:
            await self._ws.aclose()
            self._ws = None
        if self._loop_task is not None:
            self._loop_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._loop_task
            self._loop_task = None
        await self._cancel_inbound_tasks()
        if self._client is not None:
            await self._client.aclose()
            self._client = None
        if self._unregister_redactor is not None:
            self._unregister_redactor()
            self._unregister_redactor = None
        if self._state not in {"not_configured", "disabled"}:
            await self._set_state("stopped")

    # 取消全部在途入站处理协程并等待退场（排除当前协程自身防 /stop 与 /new 递归自取消）
    async def _cancel_inbound_tasks(self) -> int:
        current = asyncio.current_task()
        tasks = [t for t in list(self._inbound_tasks) if not t.done() and t is not current]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        return len(tasks)

    # 判断 event_id 或 message_id 是否已处理并维护有界去重 LRU 集合
    def _is_duplicate(self, *keys: str) -> bool:
        clean = [k for k in keys if k]
        if any(k in self._seen_ids for k in clean):
            return True
        for k in clean:
            self._seen_ids[k] = None
            self._seen_ids.move_to_end(k)
        while len(self._seen_ids) > _DEDUP_CAPACITY:
            self._seen_ids.popitem(last=False)
        return False

    # 将出站回复与工作区附件通过飞书 REST API 投递给已授权用户
    async def deliver(self, event: OutboundMessage) -> None:
        cfg, client = self._config, self._client
        if cfg is None or client is None or not cfg.allowed_open_id:
            raise RuntimeError("FeishuChannel 尚未就绪或未绑定 allowed_open_id。")
        footer = format_plain_usage_footer(event.cache) if event.source == "chat" else ""
        if event.text.strip():
            await client.send_formatted_message(cfg.allowed_open_id, event.text, footer_plain=footer)
        for item in event.files:
            if self._stopping:
                return
            await self._deliver_single_file(cfg, client, item)

    # 零 TOCTOU 打开单个工作区文件并回传至飞书（图片 400 自动回退文件消息）
    async def _deliver_single_file(
        self, cfg: FeishuStoredConfig, client: FeishuClient, item: OutboundFile
    ) -> None:
        rel_path = str(item.rel_path or "").strip()
        if not rel_path:
            return
        try:
            stream, out = open_workspace_file(
                self.app.memory.workspace_dir, rel_path, caption=item.caption,
                max_bytes=MAX_ATTACHMENT_BYTES, data_root=self.app.data_root,
            )
            with stream:
                raw = stream.read(MAX_ATTACHMENT_BYTES + 1)
            if len(raw) > MAX_ATTACHMENT_BYTES:
                raise ValueError(f"工作区文件超过 {MAX_ATTACHMENT_BYTES} 字节上限。")
            sent_via_image = False
            if out.media_type in _FEISHU_PHOTO_MIMES and 0 < len(raw) <= FEISHU_MAX_IMAGE_BYTES:
                try:
                    await client.upload_and_send_image(cfg.allowed_open_id, raw, out.filename, out.media_type)
                    sent_via_image = True
                except FeishuAPIError as exc:
                    if exc.status_code != 400:
                        raise
            if not sent_via_image:
                await client.upload_and_send_file(cfg.allowed_open_id, raw, out.filename, out.media_type)
        except asyncio.CancelledError:
            raise
        except (ValueError, FeishuAPIError) as exc:
            safe_err = self._redact(str(exc))
            self._log(f"回传文件失败（{rel_path}）：{safe_err}")
            err_msg = f"发送文件 {Path(rel_path).name} 失败：{safe_err}"
            with contextlib.suppress(FeishuAPIError):
                await client.send_formatted_message(cfg.allowed_open_id, err_msg)
            return
        if out.caption.strip():
            try:
                await client.send_formatted_message(cfg.allowed_open_id, out.caption.strip())
            except FeishuAPIError as exc:
                safe_err = self._redact(str(exc))
                self._log(f"文件已发送但附言失败（{rel_path}）：{safe_err}")
                err_msg = f"文件 {Path(rel_path).name} 已发送，但附言发送失败：{safe_err}"
                with contextlib.suppress(FeishuAPIError):
                    await client.send_formatted_message(cfg.allowed_open_id, err_msg)

    # 维持长连接、定期发心跳并按指数退避重连（遇永久鉴权失败立即停止空转）
    async def _connection_loop(self, cfg: FeishuStoredConfig) -> None:
        assert self._client is not None
        backoff = self._retry_base
        while not self._stopping:
            ping_task: asyncio.Task[None] | None = None
            ws: AsyncFeishuWebSocket | None = None
            try:
                ep = await self._client.fetch_ws_endpoint()
                ws = await self._ws_connector(ep.url)
                self._ws, backoff, self._last_pong_at = ws, self._retry_base, time.monotonic()
                await self._set_state("running")
                self._ready_event.set()
                self._log(f"长连接已建立（绑定会话：{cfg.chat_id or '未绑定，首条私聊将回显 open_id'}）。")
                ping_task = asyncio.create_task(self._ping_loop(ws, ep.service_id, ep.ping_interval))
                combiner = FeishuFrameCombiner()
                while not self._stopping:
                    await self._handle_ws_frame(ws, await ws.recv_binary(), combiner)
            except asyncio.CancelledError:
                raise
            except (FeishuWSAuthError, FeishuAPIError) as exc:
                self._ready_event.clear()
                safe_err = self._redact(str(exc))
                await self._set_state("error", last_error=safe_err)
                if isinstance(exc, FeishuWSAuthError) or not is_transient_feishu_error(exc):
                    reason = "长连接永久鉴权失败" if isinstance(exc, FeishuWSAuthError) else "端点协商永久失败"
                    self._log(f"{reason}，已停止重试：{safe_err}")
                    return
                self._log(f"长连接失败（{backoff:.1f}s 后重试）：{safe_err}")
            except (FeishuWSError, ConnectionError, OSError, TimeoutError) as exc:
                self._ready_event.clear()
                if self._stopping:
                    break
                safe_err = self._redact(str(exc))
                await self._set_state("error", last_error=safe_err)
                self._log(f"长连接断开（{backoff:.1f}s 后重连）：{safe_err}")
            finally:
                if ping_task is not None:
                    ping_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await ping_task
                if ws is not None:
                    await ws.aclose()
                self._ws = None
            if self._stopping:
                break
            await asyncio.sleep(backoff + random.uniform(0.0, min(1.0, backoff * 0.25)))
            backoff = min(self._retry_max, backoff * 2.0)

    # 周期性发送 pbbp2 应用层 PING 帧保活，长时间未收到 PONG 时主动断线重连
    async def _ping_loop(self, ws: AsyncFeishuWebSocket, service_id: int, interval: float) -> None:
        ping_bytes = encode_pbbp2_frame(build_ping_frame(service_id))
        pong_timeout = max(interval * 3.0, 90.0)
        while not self._stopping:
            await asyncio.sleep(interval)
            if time.monotonic() - self._last_pong_at > pong_timeout:
                await ws.aclose()
                return
            try:
                await ws.send_binary(ping_bytes)
            except (FeishuWSError, ConnectionError, OSError):
                await ws.aclose()
                return

    # 解码单条 pbbp2 帧并在收到事件后微秒级回 ACK 再派发后台处理协程
    async def _handle_ws_frame(
        self, ws: AsyncFeishuWebSocket, raw: bytes, combiner: FeishuFrameCombiner
    ) -> None:
        started = time.monotonic()
        try:
            frame = decode_pbbp2_frame(raw)
        except FeishuWSError as exc:
            self._log(f"忽略畸形 pbbp2 帧：{self._redact(str(exc))}")
            return
        if frame.method == FRAME_TYPE_CONTROL:
            if frame.header("type") == MSG_TYPE_PONG:
                self._last_pong_at = time.monotonic()
            return
        if frame.method != FRAME_TYPE_DATA:
            return
        try:
            assembled = combiner.push(frame)
        except FeishuWSError as exc:
            self._log(f"忽略异常分片帧：{self._redact(str(exc))}")
            return
        if assembled is None or frame.header("type") != MSG_TYPE_EVENT:
            return
        biz_rt_ms = int(round((time.monotonic() - started) * 1000))
        await ws.send_binary(encode_pbbp2_frame(build_ack_frame(frame, code=200, biz_rt_ms=biz_rt_ms)))
        try:
            payload = json.loads(decode_frame_payload(frame, assembled).decode("utf-8"))
        except (FeishuWSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._log(f"忽略损坏的飞书事件载荷：{exc}")
            return
        if not isinstance(payload, dict):
            return
        event_id, msg_id, incoming = parse_feishu_event(payload)
        if self._is_duplicate(event_id, msg_id) or incoming is None:
            return
        task = asyncio.create_task(self._dispatch_incoming(incoming), name=f"feishu-{incoming.message_id}")
        self._inbound_tasks.add(task)
        task.add_done_callback(self._inbound_tasks.discard)

    # 委派入站消息至 feishu_events 处理白名单、命令与附件转发
    async def _dispatch_incoming(self, incoming: FeishuIncomingMessage) -> None:
        await dispatch_feishu_inbound(
            app=self.app, bus=self._bus, cfg=self._config, client=self._client, incoming=incoming,
            cancel_inbound=self._cancel_inbound_tasks, log_fn=self._log, redact_fn=self._redact,
        )
