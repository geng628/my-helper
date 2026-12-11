"""WebChannel Telegram 配置解析、控制器生命周期代理与 /api/telegram/* HTTP 路由模块。"""
from __future__ import annotations

import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from starlette.requests import Request
from starlette.responses import Response

from personal_assistant.assistant.channels.telegram_config import (
    TelegramStoredConfig,
    load_telegram_config,
    resolve_telegram_connection_params,
)
from personal_assistant.assistant.channels.web_privacy import (
    _extract_secret_for_redact,
    _redact_error_with_tokens,
    _redact_value_with_tokens,
)
from personal_assistant.assistant.channels.web_security import (
    _opt_bool,
    _opt_float,
    _opt_int,
    _opt_str,
    json_response,
    read_json_or_error,
)
from personal_assistant.assistant.channels.web_telegram import (
    _NUMERIC_CHAT_ID_RE,
    TelegramControllerProtocol,
    TelegramProbeProtocol,
    _BuiltinHttpxTelegramProbe,
    _BuiltinTelegramConfigController,
)
from personal_assistant.assistant.events import ConfigReloadRequested
from personal_assistant.assistant.runtime import AssistantRuntime
from personal_assistant.assistant.watchman import (
    DEFAULT_DAILY_REVIEW_TIME,
    DEFAULT_MAX_WAKES_PER_DAY,
    DEFAULT_WATCH_INTERVAL_SECONDS,
)

__all__ = [
    "WebTelegramRoutes",
    "_build_telegram_config_from_body",
    "_unavailable_telegram_status",
]


# 汇总单次 Telegram 请求中需协同脱敏的请求态与持久化态敏感凭据
@dataclass(frozen=True, slots=True)
class _TgRedactContext:
    raw_token: str = ""
    saved_token: str = ""
    raw_proxy: str = ""
    saved_proxy: str = ""
    raw_api: str = ""
    saved_api: str = ""


# 从请求体与已存配置中提取候选 Telegram 脱敏上下文（安全容错非字符串字段）
def _make_tg_redact_ctx(
    body: dict[str, object] | None,
    saved: TelegramStoredConfig | None,
) -> _TgRedactContext:
    raw_token = _extract_secret_for_redact(body, "bot_token") if body is not None else ""
    raw_proxy = body.get("proxy_url") if (body is not None and isinstance(body.get("proxy_url"), str)) else ""
    raw_api = body.get("api_base") if (body is not None and isinstance(body.get("api_base"), str)) else ""
    return _TgRedactContext(
        raw_token=raw_token,
        saved_token=saved.bot_token if saved is not None else "",
        raw_proxy=raw_proxy,
        saved_proxy=saved.proxy_url if saved is not None else "",
        raw_api=raw_api,
        saved_api=saved.api_base if saved is not None else "",
    )


# 解析并经 resolve_telegram_connection_params 防令牌跨址/跨代理转发校验连接参数
def _resolve_tg_probe_params(
    body: dict[str, object],
    saved: TelegramStoredConfig | None,
) -> tuple[str, str, str]:
    raw_token = (_opt_str(body, "bot_token") or "").strip()
    proxy_opt = (
        _opt_str(body, "proxy_url")
        if "proxy_url" in body and body["proxy_url"] is not None
        else None
    )
    raw_api = (_opt_str(body, "api_base") or "").strip()
    effective_bot_token, proxy_url, api_base = resolve_telegram_connection_params(
        saved,
        bot_token=raw_token,
        proxy_url=proxy_opt,
        api_base=raw_api,
    )
    if not effective_bot_token:
        raise ValueError("缺少 TELEGRAM_BOT_TOKEN，请先填写 Bot Token。")
    return effective_bot_token, proxy_url, api_base


# 将 /api/telegram/setup 请求体与既有持久化配置合并为单源校验的 TelegramStoredConfig
def _build_telegram_config_from_body(
    body: dict[str, object],
    saved: TelegramStoredConfig | None,
) -> TelegramStoredConfig:
    raw_token = _opt_str(body, "bot_token")
    raw_chat = _opt_str(body, "allowed_chat_id")
    chat_id = (raw_chat or "").strip() or (saved.allowed_chat_id if saved is not None else "")

    proxy_opt = (
        _opt_str(body, "proxy_url")
        if "proxy_url" in body and body["proxy_url"] is not None
        else None
    )
    raw_api_base = _opt_str(body, "api_base")
    token, proxy_url, api_base = resolve_telegram_connection_params(
        saved,
        bot_token=raw_token or "",
        proxy_url=proxy_opt,
        api_base=raw_api_base or "",
    )

    enabled_opt = _opt_bool(body, "enabled")
    poll_opt = _opt_int(body, "poll_timeout")
    sched_opt = _opt_float(body, "scheduler_interval")
    watch_opt = _opt_float(body, "watch_interval")
    wakes_opt = _opt_int(body, "watch_max_wakes")
    probes_opt = _opt_bool(body, "enable_watch_probes")

    if "daily_review_time" in body and body["daily_review_time"] is not None:
        review_opt = _opt_str(body, "daily_review_time")
        daily_review_time = review_opt if review_opt is not None else ""
    else:
        daily_review_time = saved.daily_review_time if saved is not None else DEFAULT_DAILY_REVIEW_TIME

    return TelegramStoredConfig(
        bot_token=token,
        allowed_chat_id=chat_id,
        proxy_url=proxy_url,
        api_base=api_base,
        enabled=enabled_opt if enabled_opt is not None else (saved.enabled if saved is not None else True),
        poll_timeout=poll_opt if poll_opt is not None else (saved.poll_timeout if saved is not None else 30),
        scheduler_interval=(
            sched_opt if sched_opt is not None else (saved.scheduler_interval if saved is not None else 5.0)
        ),
        watch_interval=(
            watch_opt
            if watch_opt is not None
            else (saved.watch_interval if saved is not None else DEFAULT_WATCH_INTERVAL_SECONDS)
        ),
        watch_max_wakes=(
            wakes_opt
            if wakes_opt is not None
            else (saved.watch_max_wakes if saved is not None else DEFAULT_MAX_WAKES_PER_DAY)
        ),
        daily_review_time=daily_review_time,
        enable_watch_probes=(
            probes_opt if probes_opt is not None else (saved.enable_watch_probes if saved is not None else False)
        ),
    )


# 构造未启用主动运行时时的只读 Telegram 默认状态字典
def _unavailable_telegram_status() -> dict[str, object]:
    return {
        "available": False,
        "state": "not_configured",
        "bot_username": "",
        "allowed_chat_id": "",
        "proxy_configured": False,
        "watch_interval": DEFAULT_WATCH_INTERVAL_SECONDS,
        "daily_review_time": DEFAULT_DAILY_REVIEW_TIME,
        "last_error": "",
        "config_redacted": None,
    }


# Telegram 网页设置接口处理器：统一托管内置兜底控制器生命周期、凭据防转发校验与全链路脱敏
class WebTelegramRoutes:
    # 绑定运行时、主动开关、可选外部控制器/探针、配置路径与日志流
    def __init__(
        self,
        *,
        runtime: AssistantRuntime,
        proactive_enabled: bool,
        telegram_controller: TelegramControllerProtocol | None = None,
        telegram_probe: TelegramProbeProtocol | None = None,
        telegram_config_path: Path | None = None,
        log_stream: TextIO | None = None,
    ) -> None:
        self._runtime = runtime
        self._proactive_enabled = bool(proactive_enabled or telegram_controller is not None)
        self._telegram_controller = telegram_controller
        self._telegram_probe: TelegramProbeProtocol = (
            telegram_probe if telegram_probe is not None else _BuiltinHttpxTelegramProbe()
        )
        if telegram_config_path is not None:
            self._telegram_config_path = Path(telegram_config_path)
        else:
            cfg_base = (
                runtime.app.user_config_dir
                if runtime.app.user_config_dir is not None
                else (runtime.app.data_root / "config")
            )
            self._telegram_config_path = cfg_base / "telegram.json"
        self._log_stream = log_stream if log_stream is not None else sys.stderr
        self._builtin_controller: _BuiltinTelegramConfigController | None = None

    # 当启用主动模式且未注册独立 TelegramChannel 时，非阻塞启动内置配置状态控制器探测
    def start_nonblocking_boot_if_needed(self) -> None:
        if (
            self._proactive_enabled
            and self._telegram_controller is None
            and self._runtime.channels.get("telegram") is None
        ):
            if self._builtin_controller is None:
                self._builtin_controller = _BuiltinTelegramConfigController(
                    config_path=self._telegram_config_path,
                    runtime=self._runtime,
                    probe=self._telegram_probe,
                    log_stream=self._log_stream,
                )
            self._builtin_controller.start_nonblocking_boot()

    # 幂等关闭内置兜底控制器并取消在途探测任务
    async def aclose(self) -> None:
        if self._builtin_controller is not None:
            await self._builtin_controller.aclose()

    # 动态解析当前生效的 Telegram 通道控制器（优先注入控制器 -> 注册表 telegram 通道 -> 懒创建内置兜底控制器）
    def _resolve_controller(self) -> TelegramControllerProtocol | None:
        if self._telegram_controller is not None:
            return self._telegram_controller
        registered = self._runtime.channels.get("telegram")
        if registered is not None and isinstance(registered, TelegramControllerProtocol):
            return registered
        if self._proactive_enabled:
            if self._builtin_controller is None:
                self._builtin_controller = _BuiltinTelegramConfigController(
                    config_path=self._telegram_config_path,
                    runtime=self._runtime,
                    probe=self._telegram_probe,
                    log_stream=self._log_stream,
                )
            return self._builtin_controller
        return None

    # 定位当前 Telegram 配置文件路径（支持外部控制器自带 config_path 属性）
    def _resolve_config_path(self, controller: object | None) -> Path:
        raw_path = getattr(controller, "config_path", None)
        if isinstance(raw_path, Path):
            return raw_path
        if isinstance(raw_path, str) and raw_path.strip():
            return Path(raw_path)
        return self._telegram_config_path

    # 读取用于错误兜底脱敏的已存 Telegram 配置（优先磁盘最新配置，缺省回退控制器内存态并容错损坏文件）
    def _read_saved_config(
        self,
        config_path: Path,
        *,
        controller: object | None = None,
    ) -> TelegramStoredConfig | None:
        mem_raw = getattr(controller, "config", None)
        mem_cfg = mem_raw if isinstance(mem_raw, TelegramStoredConfig) else None
        saved: TelegramStoredConfig | None = None
        try:
            saved = load_telegram_config(config_path)
        except ValueError:
            saved = None
        return saved if saved is not None else mem_cfg

    # 按统一脱敏上下文净化错误字符串
    def _redact_error(self, message: str, ctx: _TgRedactContext) -> str:
        return _redact_error_with_tokens(
            message,
            ctx.raw_token,
            ctx.saved_token,
            proxy_url=ctx.raw_proxy,
            saved_proxy_url=ctx.saved_proxy,
            api_base=ctx.raw_api,
            saved_api_base=ctx.saved_api,
            extra_redactor=self._runtime.bus.redactor.redact_text,
        )

    # 先走总线 SecretRedactor，再叠加候选 Telegram 敏感上下文递归脱敏 JSON 响应对象
    def _redact_payload(self, value: object, ctx: _TgRedactContext) -> object:
        bus_redacted = self._runtime.bus.redactor.redact_value(value)
        return _redact_value_with_tokens(
            bus_redacted,
            ctx.raw_token,
            ctx.saved_token,
            proxy_url=ctx.raw_proxy,
            saved_proxy_url=ctx.saved_proxy,
            api_base=ctx.raw_api,
            saved_api_base=ctx.saved_api,
            extra_redactor=self._runtime.bus.redactor.redact_text,
        )

    # GET /api/telegram 与 /api/telegram/status：返回脱敏后的 Telegram 主动值班运行态
    async def handle_telegram_status(self, request: Request) -> Response:
        del request
        controller = self._resolve_controller()
        if controller is None:
            return json_response(200, _unavailable_telegram_status())
        saved = self._read_saved_config(self._resolve_config_path(controller), controller=controller)
        ctx = _make_tg_redact_ctx(None, saved)
        redacted = self._redact_payload(dict(controller.status_snapshot()), ctx)
        payload = redacted if isinstance(redacted, dict) else {}
        return json_response(200, {"available": True, **payload})

    # POST /api/telegram/test：强制经 resolve_telegram_connection_params 防令牌跨址/跨代理转发并全链路脱敏
    async def handle_telegram_test(self, request: Request) -> Response:
        body, err_resp = await read_json_or_error(request)
        if err_resp is not None or body is None:
            return err_resp if err_resp is not None else json_response(400, {"error": "无效请求体。"})

        controller = self._resolve_controller()
        if controller is None:
            return json_response(503, {"error": "当前未启用主动值班运行时（请使用 --enable-proactive 启动）。"})
        saved = self._read_saved_config(self._resolve_config_path(controller), controller=controller)
        ctx = _make_tg_redact_ctx(body, saved)

        try:
            effective_bot_token, proxy_url, api_base = _resolve_tg_probe_params(body, saved)
            chat_id = (_opt_str(body, "allowed_chat_id") or "").strip() or (
                saved.allowed_chat_id if saved is not None else ""
            )
            send_msg = _opt_bool(body, "send_test_message")
            if bool(send_msg) and (not chat_id or not _NUMERIC_CHAT_ID_RE.fullmatch(chat_id)):
                raise ValueError("发送测试消息时必须填写纯数字 allowed_chat_id。")
            probe_fn = getattr(controller, "test_connection", None)
            runner = probe_fn if callable(probe_fn) else self._telegram_probe.test_connection
            result = await runner(
                bot_token=effective_bot_token,
                allowed_chat_id=chat_id,
                proxy_url=proxy_url,
                api_base=api_base,
                send_test_message=bool(send_msg) if send_msg is not None else False,
            )
        except ValueError as exc:
            return json_response(400, {"error": self._redact_error(str(exc), ctx)})
        safe_result = self._redact_payload(result, ctx)
        return json_response(200, safe_result if isinstance(safe_result, Mapping) else {"ok": False})

    # POST /api/telegram/detect-chat-id：强制经 resolve_telegram_connection_params 守卫并自动识别私聊 ID
    async def handle_telegram_detect_chat_id(self, request: Request) -> Response:
        body, err_resp = await read_json_or_error(request)
        if err_resp is not None or body is None:
            return err_resp if err_resp is not None else json_response(400, {"error": "无效请求体。"})

        controller = self._resolve_controller()
        if controller is None:
            return json_response(503, {"error": "当前未启用主动值班运行时（请使用 --enable-proactive 启动）。"})
        saved = self._read_saved_config(self._resolve_config_path(controller), controller=controller)
        ctx = _make_tg_redact_ctx(body, saved)

        try:
            effective_bot_token, proxy_url, api_base = _resolve_tg_probe_params(body, saved)
            detect_fn = getattr(controller, "detect_chat_id", None)
            runner = detect_fn if callable(detect_fn) else self._telegram_probe.detect_chat_id
            result = await runner(
                bot_token=effective_bot_token,
                proxy_url=proxy_url,
                api_base=api_base,
            )
        except ValueError as exc:
            return json_response(400, {"error": self._redact_error(str(exc), ctx)})
        safe_result = self._redact_payload(result, ctx)
        return json_response(200, safe_result if isinstance(safe_result, Mapping) else {"ok": False})

    # POST /api/telegram/setup：合并校验配置（防令牌转发）、0600 热应用并全链路脱敏
    async def handle_telegram_setup(self, request: Request) -> Response:
        body, err_resp = await read_json_or_error(request)
        if err_resp is not None or body is None:
            return err_resp if err_resp is not None else json_response(400, {"error": "无效请求体。"})

        controller = self._resolve_controller()
        if controller is None:
            return json_response(503, {"error": "当前未启用主动值班运行时（请使用 --enable-proactive 启动）。"})
        config_path = self._resolve_config_path(controller)
        has_explicit_token = isinstance(body.get("bot_token"), str) and bool(body["bot_token"].strip())
        ctx = _make_tg_redact_ctx(body, None)
        try:
            saved: TelegramStoredConfig | None = None
            try:
                saved = load_telegram_config(config_path)
            except ValueError:
                if not has_explicit_token:
                    raise
            if saved is None:
                mem_raw = getattr(controller, "config", None)
                if isinstance(mem_raw, TelegramStoredConfig):
                    saved = mem_raw
            if saved is not None:
                ctx = _make_tg_redact_ctx(body, saved)
            cfg = _build_telegram_config_from_body(body, saved)
            tg_status = await controller.reconfigure(cfg)
            if cfg.enabled:
                wait_probe = getattr(controller, "wait_initial_probe", None)
                if callable(wait_probe):
                    await wait_probe(timeout=5.0)
                    tg_status = controller.status_snapshot()
            watchman_status = await self._runtime.reconfigure_watchman(
                watch_interval=cfg.watch_interval,
                daily_review_time=cfg.daily_review_time,
                watch_max_wakes=cfg.watch_max_wakes,
                enable_watch_probes=cfg.enable_watch_probes,
            )
        except ValueError as exc:
            return json_response(400, {"error": self._redact_error(str(exc), ctx)})
        except RuntimeError as exc:
            return json_response(503, {"error": self._redact_error(str(exc), ctx)})
        if not self._runtime.bus.closed:
            await self._runtime.bus.publish(
                ConfigReloadRequested(scope="channels", target="telegram", reason="web_setup")
            )
        safe_status = self._redact_payload(dict(tg_status), ctx)
        status_dict = safe_status if isinstance(safe_status, dict) else {}
        return json_response(
            200,
            {
                "ok": True,
                "telegram": {"available": True, **status_dict},
                "watchman": watchman_status,
            },
        )
