"""WebChannel 内置纯异步 Telegram 探针协议、httpx 探针与配置状态控制器。"""
from __future__ import annotations

import asyncio
import contextlib
import json
import re
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Protocol, TextIO, runtime_checkable

import httpx

from personal_assistant.assistant.channels.telegram_config import (
    DEFAULT_TELEGRAM_API_BASE,
    TelegramStoredConfig,
    _validate_api_base,
    _validate_proxy_url,
    load_telegram_config,
    redact_telegram_secrets,
    redact_telegram_token,
    save_telegram_config,
)
from personal_assistant.assistant.events import ChannelState, ChannelStatusChanged
from personal_assistant.assistant.runtime import AssistantRuntime
from personal_assistant.assistant.watchman import (
    DEFAULT_DAILY_REVIEW_TIME,
    DEFAULT_WATCH_INTERVAL_SECONDS,
)
from personal_assistant.shared.primitives import require_non_negative_float

_MAX_TG_PROBE_JSON_BYTES = 16 * 1024 * 1024
_MAX_TG_PROBE_ERR_BYTES = 64 * 1024
_NUMERIC_CHAT_ID_RE = re.compile(r"-?\d+", re.ASCII)

__all__ = [
    "TelegramControllerProtocol",
    "TelegramProbeProtocol",
    "_BuiltinHttpxTelegramProbe",
    "_BuiltinTelegramConfigController",
    "_NUMERIC_CHAT_ID_RE",
]


# 可注入的纯异步 Telegram 探针协议（用于解耦连通测试与 Chat ID 自动识别，零旧同步客户端依赖）
@runtime_checkable
class TelegramProbeProtocol(Protocol):
    # 测试 Telegram Bot API 连通性并可选发送测试消息
    async def test_connection(
        self,
        *,
        bot_token: str,
        allowed_chat_id: str = "",
        proxy_url: str = "",
        api_base: str = DEFAULT_TELEGRAM_API_BASE,
        send_test_message: bool = False,
    ) -> dict[str, object]: ...

    # 调用官方 getUpdates 自动识别最近一条私聊会话 ID
    async def detect_chat_id(
        self,
        *,
        bot_token: str,
        proxy_url: str = "",
        api_base: str = DEFAULT_TELEGRAM_API_BASE,
    ) -> dict[str, object]: ...


# 可注入的纯异步 Telegram 通道控制协议（兼容 TelegramChannel 与内置兜底控制器）
@runtime_checkable
class TelegramControllerProtocol(Protocol):
    # 返回脱敏后的 Telegram 通道运行状态快照
    def status_snapshot(self) -> Mapping[str, object]: ...

    # 持久化并热应用新的 TelegramStoredConfig，返回更新后的脱敏状态快照
    async def reconfigure(self, cfg: TelegramStoredConfig) -> Mapping[str, object]: ...


# 内置纯异步 httpx Telegram 探针：直连官方 Bot API（禁用重定向、有界读体、全链路脱敏，零旧同步客户端依赖）
class _BuiltinHttpxTelegramProbe:
    # 初始化单次探测超时时间
    def __init__(self, *, timeout_seconds: float = 15.0) -> None:
        self._timeout = require_non_negative_float(timeout_seconds, "timeout_seconds") or 15.0

    # 执行一次有界 POST Bot API JSON 调用，拦截 3xx 重定向与超限响应体并全链路脱敏
    async def _post_api(
        self,
        *,
        bot_token: str,
        method: str,
        payload: dict[str, object],
        api_base: str,
        proxy_url: str,
    ) -> tuple[int, dict[str, object] | None, str]:
        clean_token = str(bot_token or "").strip()
        if not clean_token:
            raise ValueError("缺少 Telegram Bot Token。")
        clean_api = _validate_api_base(api_base or DEFAULT_TELEGRAM_API_BASE)
        clean_proxy = _validate_proxy_url(proxy_url)
        url = f"{clean_api}/bot{clean_token}/{method}"

        try:
            async with httpx.AsyncClient(
                proxy=clean_proxy or None,
                follow_redirects=False,
                timeout=self._timeout,
                trust_env=False,
            ) as client:
                async with client.stream("POST", url, json=payload) as resp:
                    status = resp.status_code
                    if 300 <= status < 400:
                        return status, None, f"Telegram API 返回意外重定向（HTTP {status}），已按安全策略拒绝跟随。"
                    limit = _MAX_TG_PROBE_JSON_BYTES if status == 200 else _MAX_TG_PROBE_ERR_BYTES
                    buf = bytearray()
                    async for chunk in resp.aiter_bytes():
                        if len(buf) + len(chunk) > limit:
                            if status == 200:
                                return status, None, "Telegram API 响应体积超出上限。"
                            buf.extend(chunk[: max(0, limit - len(buf))])
                            break
                        buf.extend(chunk)
        except httpx.HTTPError as exc:
            safe_err = redact_telegram_secrets(
                f"{type(exc).__name__}: {exc}",
                bot_token=clean_token,
                proxy_url=clean_proxy,
                api_base=clean_api,
            )
            return 0, None, safe_err

        raw_text = bytes(buf).decode("utf-8", errors="replace")
        try:
            decoded = json.loads(raw_text)
        except json.JSONDecodeError:
            safe_text = redact_telegram_secrets(
                raw_text[:300],
                bot_token=clean_token,
                proxy_url=clean_proxy,
                api_base=clean_api,
            )
            return status, None, f"Telegram API 返回非 JSON 响应（HTTP {status}）：{safe_text}"

        if not isinstance(decoded, dict):
            return status, None, f"Telegram API 响应根节点非 JSON 对象（HTTP {status}）。"
        return status, decoded, ""

    # 测试 Bot Token 连通性（getMe）并在配置 allowed_chat_id 时可选发送验证消息
    async def test_connection(
        self,
        *,
        bot_token: str,
        allowed_chat_id: str = "",
        proxy_url: str = "",
        api_base: str = DEFAULT_TELEGRAM_API_BASE,
        send_test_message: bool = False,
    ) -> dict[str, object]:
        clean_token = str(bot_token or "").strip()
        if not clean_token:
            raise ValueError("请填写 Telegram Bot Token。")
        clean_chat = str(allowed_chat_id or "").strip()
        if send_test_message and (not clean_chat or not _NUMERIC_CHAT_ID_RE.fullmatch(clean_chat)):
            raise ValueError("发送测试消息时必须填写纯数字 allowed_chat_id。")

        status, data, err = await self._post_api(
            bot_token=clean_token,
            method="getMe",
            payload={},
            api_base=api_base,
            proxy_url=proxy_url,
        )
        if err or data is None or status != 200 or not data.get("ok"):
            desc = str(data.get("description") or "") if isinstance(data, dict) else ""
            raw_msg = err or desc or f"HTTP {status}"
            safe_err = redact_telegram_secrets(
                raw_msg,
                bot_token=clean_token,
                proxy_url=proxy_url,
                api_base=api_base,
            )
            return {"ok": False, "error": f"Telegram 连通测试失败：{safe_err}"}

        result_obj = data.get("result")
        if not isinstance(result_obj, dict):
            return {"ok": False, "error": "Telegram getMe 返回数据结构异常。"}
        bot_id = result_obj.get("id")
        bot_username = str(result_obj.get("username") or "")

        sent = False
        if send_test_message and clean_chat:
            s_status, s_data, s_err = await self._post_api(
                bot_token=clean_token,
                method="sendMessage",
                payload={"chat_id": int(clean_chat), "text": "My Helper 连接测试成功。"},
                api_base=api_base,
                proxy_url=proxy_url,
            )
            if s_err or s_data is None or s_status != 200 or not s_data.get("ok"):
                s_desc = str(s_data.get("description") or "") if isinstance(s_data, dict) else ""
                safe_send_err = redact_telegram_secrets(
                    s_err or s_desc or f"HTTP {s_status}",
                    bot_token=clean_token,
                    proxy_url=proxy_url,
                    api_base=api_base,
                )
                return {
                    "ok": False,
                    "bot_id": bot_id,
                    "bot_username": bot_username,
                    "test_message_sent": False,
                    "error": f"Bot 验证成功，但发送测试消息失败：{safe_send_err}",
                }
            sent = True

        return {
            "ok": True,
            "bot_id": bot_id,
            "bot_username": bot_username,
            "test_message_sent": sent,
        }

    # 通过官方 getUpdates 探测最近私聊消息并提取 chat_id（安全容错 409、空列表与畸形结构）
    async def detect_chat_id(
        self,
        *,
        bot_token: str,
        proxy_url: str = "",
        api_base: str = DEFAULT_TELEGRAM_API_BASE,
    ) -> dict[str, object]:
        clean_token = str(bot_token or "").strip()
        if not clean_token:
            raise ValueError("请先填写 Telegram Bot Token。")

        status, data, err = await self._post_api(
            bot_token=clean_token,
            method="getUpdates",
            payload={"limit": 20, "timeout": 0},
            api_base=api_base,
            proxy_url=proxy_url,
        )
        if status == 409:
            return {
                "ok": False,
                "error": "检测到 409 冲突：已有其他 Telegram 轮询实例或 Webhook 在运行，请先暂停后再自动获取。",
            }
        if err or data is None or status != 200 or not data.get("ok"):
            desc = str(data.get("description") or "") if isinstance(data, dict) else ""
            safe_err = redact_telegram_secrets(
                err or desc or f"HTTP {status}",
                bot_token=clean_token,
                proxy_url=proxy_url,
                api_base=api_base,
            )
            return {"ok": False, "error": f"获取 Telegram 更新失败：{safe_err}"}

        updates = data.get("result")
        if not isinstance(updates, list):
            return {"ok": False, "error": "Telegram getUpdates 返回数据格式异常。"}
        if not updates:
            return {
                "ok": False,
                "error": "未检测到最近消息：请先在 Telegram 打开你的机器人点 Start 并随便发一句 hi，然后再试。",
            }

        best_chat: dict[str, object] | None = None
        for upd in reversed(updates):
            if not isinstance(upd, dict):
                continue
            msg = upd.get("message") or upd.get("edited_message")
            if not isinstance(msg, dict):
                continue
            chat = msg.get("chat")
            if not isinstance(chat, dict):
                continue
            raw_id = chat.get("id")
            if isinstance(raw_id, bool) or not isinstance(raw_id, int):
                continue
            if chat.get("type") == "private":
                best_chat = chat
                break
            if best_chat is None:
                best_chat = chat

        if best_chat is None:
            return {
                "ok": False,
                "error": "最近的更新中未找到有效会话 ID，请先在 Telegram 私聊机器人点 Start 后重试。",
            }

        first = str(best_chat.get("first_name") or "").strip()
        last = str(best_chat.get("last_name") or "").strip()
        title = str(best_chat.get("title") or "").strip()
        username = str(best_chat.get("username") or "").strip()
        chat_name = " ".join(p for p in (first, last) if p) or title or (f"@{username}" if username else "")
        return {
            "ok": True,
            "chat_id": str(best_chat["id"]),
            "chat_name": chat_name,
            "username": username,
        }


# 内置纯异步 Telegram 配置状态控制器（在未单独注入 TelegramChannel 时承接 /api/telegram/* 配置落盘与非阻塞启动探测）
class _BuiltinTelegramConfigController:
    # 绑定配置文件路径、运行时事件总线、异步探针与日志流
    def __init__(
        self,
        *,
        config_path: Path,
        runtime: AssistantRuntime,
        probe: TelegramProbeProtocol,
        log_stream: TextIO | None = None,
    ) -> None:
        self.config_path = config_path
        self._runtime = runtime
        self._probe = probe
        self._log_stream = log_stream if log_stream is not None else sys.stderr
        self._state: ChannelState = "not_configured"
        self._bot_username: str = ""
        self._last_error: str = ""
        self._config: TelegramStoredConfig | None = None
        self._boot_task: asyncio.Task[None] | None = None
        self._lock = asyncio.Lock()
        self._closed: bool = False
        self._unregister_redactor: Callable[[], None] = self._runtime.bus.redactor.register_supplier(
            lambda: self._config.secret_values() if self._config is not None else ()
        )

    # 返回当前脱敏后的 Telegram 状态快照（与前端表单和状态灯契约 100% 对齐）
    def status_snapshot(self) -> dict[str, object]:
        cfg = self._config
        return {
            "state": self._state,
            "bot_username": self._bot_username,
            "allowed_chat_id": cfg.allowed_chat_id if cfg is not None else "",
            "proxy_configured": bool(cfg and cfg.proxy_url),
            "watch_interval": cfg.watch_interval if cfg is not None else DEFAULT_WATCH_INTERVAL_SECONDS,
            "daily_review_time": cfg.daily_review_time if cfg is not None else DEFAULT_DAILY_REVIEW_TIME,
            "last_error": self._last_error,
            "config_redacted": cfg.redacted_dict() if cfg is not None else None,
        }

    # 非阻塞加载已存 telegram.json 并在启用时后台验证连通性（绝不阻塞 Web 服务端口监听与健康检查）
    def start_nonblocking_boot(self) -> None:
        if self._boot_task is not None and not self._boot_task.done():
            return
        self._boot_task = asyncio.create_task(
            self._boot_from_saved(),
            name="web-telegram-nonblocking-boot",
        )

    # 异步执行配置读取与可选 getMe 连通性校验，损坏配置脱敏写入 stderr 并标为 error 绝不崩溃
    async def _boot_from_saved(self) -> None:
        try:
            saved = load_telegram_config(self.config_path)
        except ValueError as exc:
            safe_err = self._runtime.bus.redactor.redact_text(redact_telegram_token(str(exc)))
            self._state = "error"
            self._last_error = safe_err
            self._log_stream.write(
                f"[proactive] 已存 Telegram 配置异常，将在网页设置页展示错误：{safe_err}\n"
            )
            self._log_stream.flush()
            await self._publish_status()
            return

        if saved is None:
            self._state = "not_configured"
            self._last_error = ""
            return

        self._config = saved
        if not saved.enabled:
            self._state = "not_configured" if (not saved.bot_token and not saved.allowed_chat_id) else "disabled"
            self._last_error = ""
            await self._publish_status()
            return

        self._state = "starting"
        self._last_error = ""
        await self._publish_status()
        try:
            probe_res = await self._probe.test_connection(
                bot_token=saved.bot_token,
                allowed_chat_id=saved.allowed_chat_id,
                proxy_url=saved.proxy_url,
                api_base=saved.api_base,
                send_test_message=False,
            )
        except asyncio.CancelledError:
            return
        except Exception as exc:  # noqa: BLE001
            safe_err = redact_telegram_secrets(
                f"{type(exc).__name__}: {exc}",
                bot_token=saved.bot_token,
                proxy_url=saved.proxy_url,
                api_base=saved.api_base,
            )
            self._state = "error"
            self._last_error = safe_err
            await self._publish_status()
            return

        if self._closed:
            return
        if probe_res.get("ok"):
            self._state = "running"
            self._bot_username = str(probe_res.get("bot_username") or "")
            self._last_error = ""
        else:
            self._state = "error"
            self._last_error = str(probe_res.get("error") or "Telegram 连接失败")
        await self._publish_status()

    # 持久化新配置并立刻应用状态（加异步锁防并发 POST /api/telegram/setup 竞态裂脑，停机后抛 RuntimeError 触发 503）
    async def reconfigure(self, cfg: TelegramStoredConfig) -> Mapping[str, object]:
        async with self._lock:
            if self._closed or self._runtime.bus.closed:
                raise RuntimeError("主动运行时已关闭，无法应用新的 Telegram 配置。")
            if self._boot_task is not None and not self._boot_task.done():
                self._boot_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await self._boot_task
            save_telegram_config(self.config_path, cfg)
            self._config = cfg
            if not cfg.enabled:
                self._state = "not_configured" if (not cfg.bot_token and not cfg.allowed_chat_id) else "disabled"
                self._last_error = ""
                await self._publish_status()
                return self.status_snapshot()

            probe_res = await self._probe.test_connection(
                bot_token=cfg.bot_token,
                allowed_chat_id=cfg.allowed_chat_id,
                proxy_url=cfg.proxy_url,
                api_base=cfg.api_base,
                send_test_message=False,
            )
            if self._closed:
                return self.status_snapshot()
            if probe_res.get("ok"):
                self._state = "running"
                self._bot_username = str(probe_res.get("bot_username") or "")
                self._last_error = ""
            else:
                self._state = "error"
                self._last_error = str(probe_res.get("error") or "Telegram 启动失败")
            await self._publish_status()
            return self.status_snapshot()

    # 向总线广播脱敏后的通道状态变化事件
    async def _publish_status(self) -> None:
        if self._runtime.bus.closed:
            return
        await self._runtime.bus.publish(
            ChannelStatusChanged(
                channel_id="telegram",
                state=self._state,
                summary=self.status_snapshot(),
                last_error=self._last_error,
            )
        )

    # 取消在途启动探测任务、注销动态脱敏供应器并标记控制器关闭（绝不阻塞停机路径）
    async def aclose(self) -> None:
        self._closed = True
        self._unregister_redactor()
        if self._boot_task is not None and not self._boot_task.done():
            self._boot_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._boot_task
