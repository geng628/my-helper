"""持久化 Telegram 配置存储与可热启停 ProactiveRuntime（统一托管轮询、定时与值班守护生命周期）。"""
from __future__ import annotations

import json
import os
import signal
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TextIO

from personal_assistant.ai import AbortController, AbortSignal, StreamAbortedError
from personal_assistant.assistant.app import AssistantApp
from personal_assistant.assistant.scheduler import SchedulerDaemon
from personal_assistant.assistant.telegram_bot import TelegramBotConfig, TelegramBotRunner
from personal_assistant.assistant.telegram_client import (
    DEFAULT_TELEGRAM_API_BASE,
    TelegramAPIError,
    TelegramClient,
    is_transient_telegram_error,
    redact_telegram_secrets,
    redact_telegram_token,
    resolve_telegram_retry_delay,
)
from personal_assistant.assistant.watch_store import WatchStoreError
from personal_assistant.assistant.watchman import (
    DEFAULT_DAILY_REVIEW_TIME,
    DEFAULT_MAX_WAKES_PER_DAY,
    DEFAULT_WATCH_INTERVAL_SECONDS,
    WatchDaemon,
    WatchmanPolicy,
)
from personal_assistant.shared.primitives import (
    atomic_write_text,
    ensure_private_dir,
    reject_symlink,
    require_non_negative_float,
)

ProactiveState = Literal["not_configured", "disabled", "running", "error"]
DEFAULT_SCHEDULER_INTERVAL_SECONDS = 5.0
DEFAULT_RECONNECT_BASE_SECONDS = 2.0
DEFAULT_RECONNECT_MAX_SECONDS = 60.0
_RECONNECT_NOTE_SUFFIX = "（后台自动重连中…）"
_DETECT_CHAT_UPDATE_TYPES: tuple[str, ...] = ("message", "edited_message")

__all__ = [
    "DEFAULT_RECONNECT_BASE_SECONDS",
    "DEFAULT_RECONNECT_MAX_SECONDS",
    "DEFAULT_SCHEDULER_INTERVAL_SECONDS",
    "ProactiveRuntime",
    "ProactiveState",
    "TelegramStoredConfig",
    "detect_telegram_chat_id",
    "install_graceful_shutdown",
    "is_local_owner_chat_id",
    "load_telegram_config",
    "resolve_telegram_connection_params",
    "save_telegram_config",
]


# 判断会话标识是否属于本机单人拥有者的本地会话（仅放行 web / web-* / default，严禁放行未授权外部通道）
def is_local_owner_chat_id(chat_id: str) -> bool:
    clean = str(chat_id or "").strip()
    return clean in {"web", "default"} or (clean.startswith("web-") and len(clean) > 4)


# 通过异步信号安全管道将 SIGINT/SIGTERM 转交后台线程触发停机回调，彻底规避信号处理器内锁/stderr 重入死锁
@contextmanager
def install_graceful_shutdown(
    on_shutdown: Callable[[], None],
    *,
    label: str = "service",
    log_stream: TextIO | None = None,
) -> Iterator[None]:
    read_fd, write_fd = os.pipe()
    os.set_blocking(write_fd, False)
    target_stream = log_stream if log_stream is not None else sys.stderr
    prev_int = signal.getsignal(signal.SIGINT)
    prev_term = signal.getsignal(signal.SIGTERM)
    triggered = False

    # 在后台线程阻塞读管道，收到停机标记后安全调用停机回调打断阻塞服务与守护线程
    def _watch_pipe() -> None:
        try:
            while True:
                try:
                    chunk = os.read(read_fd, 16)
                except InterruptedError:
                    continue
                except OSError:
                    break
                if not chunk or b"Q" in chunk:
                    break
                if b"S" in chunk:
                    print(f"\n[{label}] 收到停机信号，正在优雅停机…", file=target_stream, flush=True)
                    on_shutdown()
                    break
        finally:
            try:
                os.close(read_fd)
            except OSError:
                pass

    # 信号处理器仅做异步信号安全的非阻塞管道写入，严禁获取任何锁或写 stderr
    def _handle_signal(_signum: int, _frame: object) -> None:
        nonlocal triggered
        if triggered:
            return
        triggered = True
        try:
            os.write(write_fd, b"S")
        except OSError:
            pass

    watcher = threading.Thread(target=_watch_pipe, name=f"{label}-signal-watcher", daemon=True)
    watcher.start()
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)
        try:
            os.write(write_fd, b"Q")
        except OSError:
            pass
        try:
            os.close(write_fd)
        except OSError:
            pass
        watcher.join(timeout=2.0)


# 校验 JSON 字典中的字符串字段类型（拒绝非字符串与隐式强转）
def _require_str_field(raw: dict[str, object], key: str, *, default: str | None = None) -> str:
    if key not in raw:
        if default is not None:
            return default
        raise ValueError(f"Telegram 配置缺少必填字段：{key}")
    val = raw[key]
    if not isinstance(val, str):
        raise ValueError(f"Telegram 配置字段 {key} 必须是字符串。")
    return val


# 校验 JSON 字典中的布尔字段类型
def _require_bool_field(raw: dict[str, object], key: str, *, default: bool) -> bool:
    if key not in raw:
        return default
    val = raw[key]
    if not isinstance(val, bool):
        raise ValueError(f"Telegram 配置字段 {key} 必须是布尔值。")
    return val


# 校验 JSON 字典中的整数字段类型（显式拒绝 bool）
def _require_int_field(raw: dict[str, object], key: str, *, default: int) -> int:
    if key not in raw:
        return default
    val = raw[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Telegram 配置字段 {key} 必须是整数。")
    return val


# 校验 JSON 字典中的数字字段类型（显式拒绝 bool）
def _require_float_field(raw: dict[str, object], key: str, *, default: float) -> float:
    if key not in raw:
        return default
    return require_non_negative_float(raw[key], key)


# 单源校验并合并 Telegram 连接参数：留空 bot_token 时禁止变更 api_base/proxy_url，变更 api_base 时亦禁止隐式复用已存代理凭据
def resolve_telegram_connection_params(
    saved: TelegramStoredConfig | None,
    *,
    bot_token: str = "",
    proxy_url: str | None = None,
    api_base: str = "",
) -> tuple[str, str, str]:
    raw_token = str(bot_token or "").strip()
    raw_api = str(api_base or "").strip().rstrip("/")
    saved_api = saved.api_base.rstrip("/") if saved is not None else ""
    saved_proxy = saved.proxy_url.strip() if saved is not None else ""
    explicit_proxy = proxy_url.strip() if proxy_url is not None else None

    api_changed = bool(saved is not None and raw_api and raw_api != saved_api)
    proxy_changed = bool(saved is not None and explicit_proxy is not None and explicit_proxy != saved_proxy)

    if not raw_token and saved is not None:
        if api_changed:
            raise ValueError("修改 api_base 时必须重新填写 bot_token，禁止将已保存的令牌转发至新地址。")
        if proxy_changed:
            raise ValueError("修改 proxy_url 时必须重新填写 bot_token，禁止将已保存的令牌经变更后的代理路径发送。")

    if api_changed and explicit_proxy is None and saved_proxy:
        raise ValueError("修改 api_base 时必须显式指定 proxy_url（或置空直连），禁止自动复用已保存的代理凭据。")

    effective_token = raw_token or (saved.bot_token if saved is not None else "")
    effective_proxy = explicit_proxy if explicit_proxy is not None else saved_proxy
    effective_api = raw_api or (saved_api or DEFAULT_TELEGRAM_API_BASE)
    return effective_token, effective_proxy, effective_api


# 持久化 Telegram 通道与主动守护配置（严格复用 TelegramBotConfig / TelegramClient / WatchmanPolicy 单源校验）
@dataclass(frozen=True)
class TelegramStoredConfig:
    bot_token: str
    allowed_chat_id: str
    proxy_url: str = ""
    api_base: str = DEFAULT_TELEGRAM_API_BASE
    enabled: bool = True
    poll_timeout: int = 30
    scheduler_interval: float = 5.0
    watch_interval: float = DEFAULT_WATCH_INTERVAL_SECONDS
    watch_max_wakes: int = DEFAULT_MAX_WAKES_PER_DAY
    daily_review_time: str = DEFAULT_DAILY_REVIEW_TIME
    enable_watch_probes: bool = False

    # 复用单源配置与策略校验全部字段合法性并规范化取值（零重复校验逻辑）
    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("enabled 必须是布尔值。")
        if not isinstance(self.enable_watch_probes, bool):
            raise ValueError("enable_watch_probes 必须是布尔值。")
        if not isinstance(self.bot_token, str):
            raise ValueError("bot_token 必须是字符串。")
        if not isinstance(self.allowed_chat_id, str):
            raise ValueError("allowed_chat_id 必须是字符串。")
        if not isinstance(self.proxy_url, str):
            raise ValueError("proxy_url 必须是字符串。")
        if not isinstance(self.api_base, str):
            raise ValueError("api_base 必须是字符串。")
        if not isinstance(self.daily_review_time, str):
            raise ValueError("daily_review_time 必须是字符串。")

        bot_cfg = TelegramBotConfig(
            bot_token=self.bot_token,
            allowed_chat_id=self.allowed_chat_id,
            api_base=self.api_base,
            proxy_url=self.proxy_url,
            poll_timeout=self.poll_timeout,
        )
        client = TelegramClient(
            bot_cfg.bot_token,
            api_base=bot_cfg.api_base,
            proxy_url=bot_cfg.proxy_url,
        )
        sched_interval = require_non_negative_float(self.scheduler_interval, "scheduler_interval")
        if sched_interval <= 0.0:
            raise ValueError("scheduler_interval 必须大于 0。")
        watch_interval = require_non_negative_float(self.watch_interval, "watch_interval")
        watch_policy = WatchmanPolicy(
            max_wakes_per_day=self.watch_max_wakes,
            daily_review_time=self.daily_review_time,
        )

        object.__setattr__(self, "bot_token", bot_cfg.bot_token)
        object.__setattr__(self, "allowed_chat_id", bot_cfg.allowed_chat_id)
        object.__setattr__(self, "api_base", client.api_base)
        object.__setattr__(self, "proxy_url", client.proxy_url)
        object.__setattr__(self, "scheduler_interval", sched_interval)
        object.__setattr__(self, "watch_interval", watch_interval)
        object.__setattr__(self, "daily_review_time", watch_policy.daily_review_time)

    # 转换为 TelegramBotRunner 消费的 TelegramBotConfig
    def to_bot_config(self) -> TelegramBotConfig:
        return TelegramBotConfig(
            bot_token=self.bot_token,
            allowed_chat_id=self.allowed_chat_id,
            api_base=self.api_base,
            proxy_url=self.proxy_url,
            poll_timeout=self.poll_timeout,
        )

    # 转换为 WatchmanEngine 消费的 WatchmanPolicy
    def to_watch_policy(self) -> WatchmanPolicy:
        return WatchmanPolicy(
            max_wakes_per_day=self.watch_max_wakes,
            daily_review_time=self.daily_review_time,
        )

    # 序列化为持久化 JSON 字典（仅供 0600 落盘使用）
    def to_dict(self) -> dict[str, object]:
        return {
            "bot_token": self.bot_token,
            "allowed_chat_id": self.allowed_chat_id,
            "proxy_url": self.proxy_url,
            "api_base": self.api_base,
            "enabled": self.enabled,
            "poll_timeout": self.poll_timeout,
            "scheduler_interval": self.scheduler_interval,
            "watch_interval": self.watch_interval,
            "watch_max_wakes": self.watch_max_wakes,
            "daily_review_time": self.daily_review_time,
            "enable_watch_probes": self.enable_watch_probes,
        }

    # 返回全链路脱敏的非机密视图（绝不暴露 bot_token 与代理/反代 URL 账密）
    def redacted_dict(self) -> dict[str, object]:
        return {
            "enabled": self.enabled,
            "token_configured": bool(self.bot_token),
            "allowed_chat_id": self.allowed_chat_id,
            "api_base": redact_telegram_token(self.api_base, self.bot_token),
            "proxy_url": redact_telegram_token(self.proxy_url, self.bot_token),
            "proxy_configured": bool(self.proxy_url),
            "poll_timeout": self.poll_timeout,
            "scheduler_interval": self.scheduler_interval,
            "watch_interval": self.watch_interval,
            "watch_max_wakes": self.watch_max_wakes,
            "daily_review_time": self.daily_review_time,
            "enable_watch_probes": self.enable_watch_probes,
        }

    # 从 JSON 对象严格反序列化并校验 TelegramStoredConfig（缺必填项或类型异常直接 fail-loud）
    @classmethod
    def from_dict(cls, raw: object) -> TelegramStoredConfig:
        if not isinstance(raw, dict):
            raise ValueError("Telegram 配置文件根节点必须是 JSON 对象。")
        return cls(
            bot_token=_require_str_field(raw, "bot_token"),
            allowed_chat_id=_require_str_field(raw, "allowed_chat_id"),
            proxy_url=_require_str_field(raw, "proxy_url", default=""),
            api_base=_require_str_field(raw, "api_base", default=DEFAULT_TELEGRAM_API_BASE),
            enabled=_require_bool_field(raw, "enabled", default=True),
            poll_timeout=_require_int_field(raw, "poll_timeout", default=30),
            scheduler_interval=_require_float_field(raw, "scheduler_interval", default=5.0),
            watch_interval=_require_float_field(
                raw, "watch_interval", default=DEFAULT_WATCH_INTERVAL_SECONDS
            ),
            watch_max_wakes=_require_int_field(
                raw, "watch_max_wakes", default=DEFAULT_MAX_WAKES_PER_DAY
            ),
            daily_review_time=_require_str_field(
                raw, "daily_review_time", default=DEFAULT_DAILY_REVIEW_TIME
            ),
            enable_watch_probes=_require_bool_field(raw, "enable_watch_probes", default=False),
        )

    # 复用 TelegramBotConfig.from_env 从环境变量组装配置（用于未落盘 telegram.json 时的环境回退）
    @classmethod
    def from_env(cls) -> TelegramStoredConfig:
        bot_cfg = TelegramBotConfig.from_env()
        return cls(
            bot_token=bot_cfg.bot_token,
            allowed_chat_id=bot_cfg.allowed_chat_id,
            proxy_url=bot_cfg.proxy_url,
            api_base=bot_cfg.api_base,
            enabled=True,
            poll_timeout=bot_cfg.poll_timeout,
        )


# 从指定路径加载 telegram.json：文件不存在返回 None；损坏 JSON、非法字段或符号链接直接 fail-loud 抛 ValueError
def load_telegram_config(path: Path) -> TelegramStoredConfig | None:
    target = Path(os.path.abspath(Path(path)))
    reject_symlink(target.parent, "用户配置目录")
    reject_symlink(target, "Telegram 配置文件")
    if not target.exists():
        return None
    if not target.is_file():
        raise ValueError(f"Telegram 配置文件不是普通文件：{target}")
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Telegram 配置文件损坏（{target}）：{exc}") from exc
    return TelegramStoredConfig.from_dict(raw)


# 校验防软链后以 0700 目录与 0600 文件权限原子落盘 telegram.json
def save_telegram_config(path: Path, cfg: TelegramStoredConfig) -> None:
    if not isinstance(cfg, TelegramStoredConfig):
        raise TypeError("cfg 必须是 TelegramStoredConfig 实例。")
    target = Path(os.path.abspath(Path(path)))
    ensure_private_dir(target.parent, mode=0o700, label="用户配置目录")
    reject_symlink(target, "Telegram 配置文件")
    atomic_write_text(
        target,
        json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2) + "\n",
        mode=0o600,
    )


# 从单条 Telegram chat 字典提取可读展示名（群名/姓名/用户名）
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


# 从单条 Telegram update 对象提取受支持消息承载字段中的 chat 字典与合法整数 chat.id（显式拒绝 bool）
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


# 纯只读调用 Telegram 官方 getUpdates(offset=None, timeout=0, limit=20) 自动识别最新 Chat ID（优先私聊，零消费 offset）
def detect_telegram_chat_id(
    bot_token: str,
    *,
    proxy_url: str = "",
    api_base: str = DEFAULT_TELEGRAM_API_BASE,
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
    try:
        client = TelegramClient(
            raw_token,
            api_base=api_base,
            proxy_url=proxy_url,
            timeout=10.0,
        )
        updates = client.get_updates(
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
    except (ValueError, StreamAbortedError) as exc:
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
        "error": "还没收到你给机器人发的消息：请先在 Telegram 打开你自己的机器人点 Start 并随便发一句 hi，然后再点一次「自动获取」。",
    }


# 将后台沙箱命令完成事件格式化为简洁脱敏的 Telegram 主动通知文本
def _format_background_task_notice(result: Mapping[str, object], bot_token: str) -> str:
    exec_id = result.get("execution_id", "?")
    status = str(result.get("status") or "completed")
    exit_code = result.get("exit_code")
    duration_ms = result.get("duration_ms")
    cmd_preview = " ".join(str(result.get("command") or "").split())[:100]
    tail = str(result.get("output_tail") or "").strip()
    if len(tail) > 600:
        tail = "…" + tail[-600:]
    dur_str = f"{float(duration_ms) / 1000.0:.1f}s" if isinstance(duration_ms, (int, float)) else "-"
    lines = [
        f"[后台命令完成] #{exec_id}（状态：{status}，退出码：{exit_code}，耗时：{dur_str}）",
        f"命令：{cmd_preview}" if cmd_preview else "",
        f"输出尾部：\n{tail}" if tail else "",
    ]
    return redact_telegram_token("\n".join(line for line in lines if line), bot_token)


# 当前活跃的 Telegram 轮询与可选值班守护句柄集合（定时调度由 ProactiveRuntime 独立保活），统一并发停机与限时回收
@dataclass(frozen=True)
class _ActiveDaemons:
    chat_id: str
    runner: TelegramBotRunner
    poll_thread: threading.Thread
    watch_daemon: WatchDaemon | None = None

    # 非阻塞并发广播停机信号给全部活跃 Telegram 相关守护，消除串行等待叠加延迟
    def request_stop_all(self) -> None:
        if self.watch_daemon is not None:
            self.watch_daemon.request_stop()
        self.runner.request_stop()

    # 并发通知停机后在共享截止时间内依次回收值班与轮询线程
    def join_all(self, *, timeout: float = 5.0) -> None:
        self.request_stop_all()
        deadline = time.monotonic() + max(0.0, float(timeout))
        cur = threading.current_thread()

        # 计算距离共享截止时间剩余的可等待秒数
        def _remaining() -> float:
            return max(0.0, deadline - time.monotonic())

        if self.watch_daemon is not None:
            self.watch_daemon.stop(timeout=_remaining())
        self.runner.stop(timeout=_remaining())
        if self.poll_thread.is_alive() and self.poll_thread is not cur:
            self.poll_thread.join(timeout=_remaining())


# 在不阻塞当前线程的前提下限时回收已发出取消信号的后台线程
def _join_thread_if_other(thread: threading.Thread | None, *, timeout: float = 2.0) -> None:
    if thread is not None and thread.is_alive() and thread is not threading.current_thread():
        thread.join(timeout=timeout)


# 线程安全的主动通道生命周期管理器：托管本地定时守护、Telegram 轮询/值班守护的零配置启动、瞬断重连、热重载与并发停机
class ProactiveRuntime:
    # 绑定 AssistantApp、持久化配置路径、默认定时巡检间隔与瞬断重连退避边界
    def __init__(
        self,
        app: AssistantApp,
        *,
        config_path: Path | None = None,
        log_stream: TextIO | None = None,
        scheduler_interval: float = DEFAULT_SCHEDULER_INTERVAL_SECONDS,
        reconnect_base_seconds: float = DEFAULT_RECONNECT_BASE_SECONDS,
        reconnect_max_seconds: float = DEFAULT_RECONNECT_MAX_SECONDS,
    ) -> None:
        sched_iv = require_non_negative_float(scheduler_interval, "scheduler_interval")
        if sched_iv <= 0.0:
            raise ValueError("scheduler_interval 必须大于 0。")
        rec_base = require_non_negative_float(reconnect_base_seconds, "reconnect_base_seconds")
        rec_max = require_non_negative_float(reconnect_max_seconds, "reconnect_max_seconds")
        if rec_base <= 0.0 or rec_max < rec_base:
            raise ValueError("reconnect_base_seconds 必须 > 0 且 <= reconnect_max_seconds。")
        self.app = app
        if config_path is not None:
            self.config_path = Path(os.path.abspath(Path(config_path)))
        else:
            base_dir = (
                app.user_config_dir
                if app.user_config_dir is not None
                else (app.data_root / "config")
            )
            self.config_path = Path(os.path.abspath(base_dir / "telegram.json"))
        self._log_stream = log_stream if log_stream is not None else sys.stderr
        self._default_scheduler_interval = sched_iv
        self._reconnect_base_seconds = rec_base
        self._reconnect_max_seconds = rec_max
        self._op_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._state: ProactiveState = "not_configured"
        self._config: TelegramStoredConfig | None = None
        self._bot_username = ""
        self._last_error = ""
        self._active: _ActiveDaemons | None = None
        self._scheduler_daemon: SchedulerDaemon | None = None
        self._startup_abort: AbortController | None = None
        self._reconnect_thread: threading.Thread | None = None
        self._reconnect_cancel: threading.Event | None = None
        self._reconnect_abort: AbortController | None = None
        self._stop_epoch = 0
        self._reconnect_epoch = 0
        self._closed = False
        self.app.bind_proactive_status(self.status)

    # 校验运行时尚未关闭并采样当前停机纪元（需在持有 _op_lock 时调用）
    def _ensure_open_and_epoch(self) -> int:
        with self._state_lock:
            if self._closed:
                raise RuntimeError("ProactiveRuntime 已关闭。")
            return self._stop_epoch

    # 持有 _state_lock 时原子递增重连纪元、摘除重连句柄并清理重连后缀，供停机与重载单源复用
    def _pop_reconnect_handles_locked(
        self,
    ) -> tuple[threading.Event | None, AbortController | None, threading.Thread | None]:
        self._reconnect_epoch += 1
        cancel_ev = self._reconnect_cancel
        rec_abort = self._reconnect_abort
        thread = self._reconnect_thread
        self._reconnect_cancel = None
        self._reconnect_abort = None
        self._reconnect_thread = None
        if thread is not None and self._last_error.endswith(_RECONNECT_NOTE_SUFFIX):
            self._last_error = self._last_error[: -len(_RECONNECT_NOTE_SUFFIX)]
        return cancel_ev, rec_abort, thread

    # 在锁外触发重连取消事件与 AbortController（绝不在持有 _state_lock 时执行外部取消回调）
    @staticmethod
    def _signal_reconnect_handles(
        cancel_ev: threading.Event | None,
        rec_abort: AbortController | None,
        *,
        reason: str = "ProactiveRuntime 已停止或变更配置",
    ) -> None:
        if cancel_ev is not None:
            cancel_ev.set()
        if rec_abort is not None:
            rec_abort.abort(reason)

    # 递增重连纪元并即时发出取消/中止信号，返回待在 _op_lock 之外 join 的旧重连线程（避免锁序死锁）
    def _cancel_reconnect_signal(self) -> threading.Thread | None:
        with self._state_lock:
            cancel_ev, rec_abort, thread = self._pop_reconnect_handles_locked()
        self._signal_reconnect_handles(cancel_ev, rec_abort)
        return thread

    # 单人拥有者定时会话白名单：始终允许本机 web/web-*/default，Telegram 在线时同时放行授权 chat_id，严格拒收外源 telegram:*
    def _is_scheduled_chat_allowed(self, target_chat_id: str) -> bool:
        if is_local_owner_chat_id(target_chat_id):
            return True
        with self._state_lock:
            active = self._active
        return active is not None and target_chat_id == active.chat_id

    # 将本地定时提醒摘要尽力追加到 inbox.md（写入失败仅记脱敏日志，绝不阻断 SQLite 主动消息投影）
    def _safe_append_scheduler_inbox(self, target_chat_id: str, text: str) -> None:
        compact = " ".join(str(text or "").split())[:500]
        try:
            self.app.watch_store.append_inbox(
                title=f"定时提醒（{target_chat_id}）",
                detail=compact,
                source="scheduler",
            )
        except (OSError, WatchStoreError, ValueError) as exc:
            safe_err = redact_telegram_token(str(exc))
            print(
                f"[proactive] 定时提醒写入 inbox.md 失败：{safe_err}",
                file=self._log_stream,
                flush=True,
            )

    # 统一路由定时消息投递：授权 Telegram 会话直发 Telegram；本地会话在线时同步推 Telegram（失败降级 inbox.md），离线时写入 inbox.md；陌生会话硬拒绝
    def _deliver_scheduled(self, target_chat_id: str, text: str) -> None:
        with self._state_lock:
            active = self._active
            cfg = self._config
        if active is not None and target_chat_id == active.chat_id:
            active.runner.deliver(text)
            return
        if is_local_owner_chat_id(target_chat_id):
            if active is not None:
                try:
                    active.runner.deliver(text)
                    return
                except (TelegramAPIError, StreamAbortedError) as exc:
                    safe_err = redact_telegram_secrets(
                        str(exc),
                        bot_token=cfg.bot_token if cfg is not None else "",
                        proxy_url=cfg.proxy_url if cfg is not None else "",
                        api_base=cfg.api_base if cfg is not None else "",
                    )
                    print(
                        f"[proactive] 本地定时提醒同步推送 Telegram 失败，已降级写入 inbox.md：{safe_err}",
                        file=self._log_stream,
                        flush=True,
                    )
            self._safe_append_scheduler_inbox(target_chat_id, text)
            return
        raise ValueError(f"拒绝跨会话投递：{target_chat_id!r}")

    # 持有 _op_lock 时确保单实例定时调度守护在运行（仅在未关闭且停机纪元匹配时启动）
    def _start_scheduler_locked(self, *, interval: float, entry_epoch: int) -> SchedulerDaemon | None:
        with self._state_lock:
            if self._closed or self._stop_epoch != entry_epoch:
                return None
            if self._scheduler_daemon is not None:
                return self._scheduler_daemon
        scheduler_engine = self.app.create_scheduler_engine(
            deliver=self._deliver_scheduled,
            chat_filter=self._is_scheduled_chat_allowed,
        )
        scheduler_daemon = SchedulerDaemon(
            scheduler_engine,
            poll_interval=interval,
            log_stream=self._log_stream,
        )
        with self._state_lock:
            if self._closed or self._stop_epoch != entry_epoch:
                return None
            self._scheduler_daemon = scheduler_daemon
        scheduler_daemon.start()
        return scheduler_daemon

    # 持有 _op_lock 时停止并清理当前定时调度守护（供局部初始化回滚与整机停机复用）
    def _stop_scheduler_locked(self, *, timeout: float = 5.0) -> None:
        with self._state_lock:
            sched = self._scheduler_daemon
            self._scheduler_daemon = None
        if sched is not None:
            sched.stop(timeout=timeout)

    # 在后台守护线程运行 Telegram 长轮询，捕获意外致命异常后回收同批值班守护并保留本地定时提醒运行
    def _run_poll_loop(self, runner: TelegramBotRunner, bot_token: str) -> None:
        try:
            runner.serve_forever()
        except Exception as exc:  # noqa: BLE001
            safe_err = redact_telegram_token(f"{type(exc).__name__}: {exc}", bot_token)
            failed_active: _ActiveDaemons | None = None
            with self._state_lock:
                if self._active is not None and self._active.runner is runner and not self._closed:
                    failed_active = self._active
                    self._active = None
                    self._state = "error"
                    self._bot_username = ""
                    self._last_error = safe_err
            if failed_active is not None:
                self.app.set_background_task_notifier(None)
                failed_active.join_all(timeout=5.0)

    # 持有 _op_lock 时停止并回收活跃 Telegram 守护（及可选定时守护），同步清理 running 状态与 bot_username
    def _stop_active_locked(self, *, timeout: float = 5.0, stop_scheduler: bool = True) -> None:
        self.app.set_background_task_notifier(None)
        with self._state_lock:
            active = self._active
            self._active = None
            sched = self._scheduler_daemon if stop_scheduler else None
            if stop_scheduler:
                self._scheduler_daemon = None
            startup_abort = self._startup_abort
            self._bot_username = ""
            if self._state == "running":
                self._state = "disabled" if self._config is not None else "not_configured"
        if startup_abort is not None:
            startup_abort.abort("ProactiveRuntime 正在停止或重载")
        if active is not None:
            active.request_stop_all()
        if sched is not None:
            sched.request_stop()
        deadline = time.monotonic() + max(0.0, float(timeout))
        if active is not None:
            active.join_all(timeout=max(0.0, deadline - time.monotonic()))
        if sched is not None:
            sched.stop(timeout=max(0.0, deadline - time.monotonic()))

    # 在 getMe 校验成功后拉起 Telegram 轮询、可选值班守护与后台命令推送回调，局部失败严格回滚零线程泄漏
    def _activate_telegram_daemons_locked(
        self,
        cfg: TelegramStoredConfig,
        *,
        client: TelegramClient,
        me: Mapping[str, object],
        entry_epoch: int,
        abort_signal: AbortSignal,
        rollback_scheduler_on_error: bool,
    ) -> bool:
        bot_cfg = cfg.to_bot_config()
        watch_policy = cfg.to_watch_policy()
        runner: TelegramBotRunner | None = None
        watch_daemon: WatchDaemon | None = None
        active: _ActiveDaemons | None = None
        try:
            bound_runner = TelegramBotRunner(
                app=self.app,
                client=client,
                config=bot_cfg,
                log_stream=self._log_stream,
            )
            runner = bound_runner
            if cfg.watch_interval > 0.0:
                watch_engine = self.app.create_watchman_engine(
                    target_chat_id=bot_cfg.chat_id,
                    deliver=runner.deliver,
                    policy=watch_policy,
                )
                watch_daemon = WatchDaemon(
                    watch_engine,
                    poll_interval=cfg.watch_interval,
                    enable_probes=cfg.enable_watch_probes,
                    log_stream=self._log_stream,
                )

            poll_thread = threading.Thread(
                target=self._run_poll_loop,
                args=(runner, cfg.bot_token),
                name="my-helper-telegram-poll",
                daemon=True,
            )
            active = _ActiveDaemons(
                chat_id=bot_cfg.chat_id,
                runner=runner,
                poll_thread=poll_thread,
                watch_daemon=watch_daemon,
            )
            username = str(me.get("username") or me.get("id") or "")
            with self._state_lock:
                if self._closed or abort_signal.aborted or self._stop_epoch != entry_epoch:
                    self._config = cfg
                    self._state = "disabled"
                    self._bot_username = ""
                    self._last_error = ""
                    cancelled = True
                else:
                    self._active = active
                    self._config = cfg
                    self._state = "running"
                    self._bot_username = username
                    self._last_error = ""
                    cancelled = False
            if cancelled:
                if rollback_scheduler_on_error:
                    self._stop_scheduler_locked(timeout=5.0)
                return False

            if self._start_scheduler_locked(interval=cfg.scheduler_interval, entry_epoch=entry_epoch) is None:
                active.join_all(timeout=5.0)
                with self._state_lock:
                    if self._active is active:
                        self._active = None
                        self._state = "disabled"
                        self._bot_username = ""
                        self._last_error = ""
                return False

            if watch_daemon is not None:
                watch_daemon.start()
            poll_thread.start()

            # 后台沙箱命令完成时主动经活跃 Telegram 通道推送脱敏简报并记录主动消息来源
            def _push_bg_task_summary(result: Mapping[str, object]) -> None:
                with self._state_lock:
                    if self._closed or self._active is None or self._active.runner is not bound_runner:
                        return
                notice = _format_background_task_notice(result, cfg.bot_token)
                try:
                    bound_runner.deliver(notice)
                    self.app.state.append_proactive_message(bot_cfg.chat_id, notice)
                except (TelegramAPIError, StreamAbortedError) as exc:
                    safe_err = redact_telegram_token(str(exc), cfg.bot_token)
                    print(
                        f"[proactive] 后台命令完成通知发送失败：{safe_err}",
                        file=self._log_stream,
                        flush=True,
                    )

            self.app.set_background_task_notifier(_push_bg_task_summary)
            return True
        except Exception as exc:  # noqa: BLE001
            if active is not None:
                active.join_all(timeout=5.0)
            else:
                if watch_daemon is not None:
                    watch_daemon.request_stop()
                if runner is not None:
                    runner.request_stop()
                if watch_daemon is not None:
                    watch_daemon.stop(timeout=5.0)
                if runner is not None:
                    runner.stop(timeout=5.0)
            if rollback_scheduler_on_error:
                self._stop_scheduler_locked(timeout=5.0)
            safe_err = redact_telegram_secrets(
                f"{type(exc).__name__}: {exc}",
                bot_token=cfg.bot_token,
                proxy_url=cfg.proxy_url,
                api_base=cfg.api_base,
            )
            with self._state_lock:
                self._active = None
                self._config = cfg
                self._state = "error"
                self._bot_username = ""
                self._last_error = safe_err
            raise

    # 后台瞬断自动重连循环：受停机/重连双纪元保护，按 Event.wait 指数退避（2s->60s，优先遵从 retry_after），遇 401/403/404 即刻停试
    def _run_reconnect_loop(
        self,
        cfg: TelegramStoredConfig,
        *,
        stop_epoch: int,
        reconnect_epoch: int,
        initial_delay: float,
        cancel_event: threading.Event,
        reconnect_abort: AbortController,
    ) -> None:
        backoff = self._reconnect_base_seconds
        wait_sec = max(0.0, float(initial_delay))
        client = TelegramClient(
            cfg.bot_token,
            api_base=cfg.api_base,
            proxy_url=cfg.proxy_url,
        )
        while True:
            if cancel_event.is_set():
                return
            if wait_sec > 0.0 and cancel_event.wait(timeout=wait_sec):
                return
            with self._state_lock:
                if (
                    self._closed
                    or self._stop_epoch != stop_epoch
                    or self._reconnect_epoch != reconnect_epoch
                ):
                    return
            try:
                me = client.get_me(abort_signal=reconnect_abort.signal)
            except StreamAbortedError:
                return
            except TelegramAPIError as exc:
                safe_err = redact_telegram_secrets(
                    str(exc),
                    bot_token=cfg.bot_token,
                    proxy_url=cfg.proxy_url,
                    api_base=cfg.api_base,
                )
                permanent = not is_transient_telegram_error(exc)
                with self._state_lock:
                    if (
                        self._closed
                        or self._stop_epoch != stop_epoch
                        or self._reconnect_epoch != reconnect_epoch
                    ):
                        return
                    self._state = "error"
                    self._bot_username = ""
                    if permanent:
                        self._last_error = safe_err
                        if self._reconnect_thread is threading.current_thread():
                            self._reconnect_thread = None
                            self._reconnect_cancel = None
                            self._reconnect_abort = None
                    else:
                        self._last_error = f"{safe_err}{_RECONNECT_NOTE_SUFFIX}"
                if permanent:
                    print(
                        f"[proactive] Telegram 后台重连遇到永久性鉴权/配置错误，已停止自动重连：{safe_err}",
                        file=self._log_stream,
                        flush=True,
                    )
                    return
                backoff = min(self._reconnect_max_seconds, backoff * 2.0)
                wait_sec = resolve_telegram_retry_delay(exc.retry_after, backoff)
                print(
                    f"[proactive] Telegram 后台重连失败，将在 {wait_sec:.1f}s 后重试：{safe_err}",
                    file=self._log_stream,
                    flush=True,
                )
                continue

            with self._op_lock:
                with self._state_lock:
                    if (
                        self._closed
                        or self._stop_epoch != stop_epoch
                        or self._reconnect_epoch != reconnect_epoch
                    ):
                        return
                try:
                    activated = self._activate_telegram_daemons_locked(
                        cfg,
                        client=client,
                        me=me,
                        entry_epoch=stop_epoch,
                        abort_signal=reconnect_abort.signal,
                        rollback_scheduler_on_error=False,
                    )
                except Exception as exc:  # noqa: BLE001
                    safe_err = redact_telegram_secrets(
                        f"{type(exc).__name__}: {exc}",
                        bot_token=cfg.bot_token,
                        proxy_url=cfg.proxy_url,
                        api_base=cfg.api_base,
                    )
                    print(
                        f"[proactive] Telegram 后台重连激活守护失败：{safe_err}",
                        file=self._log_stream,
                        flush=True,
                    )
                    with self._state_lock:
                        if self._reconnect_thread is threading.current_thread():
                            self._reconnect_thread = None
                            self._reconnect_cancel = None
                            self._reconnect_abort = None
                    return
                with self._state_lock:
                    if self._reconnect_thread is threading.current_thread():
                        self._reconnect_thread = None
                        self._reconnect_cancel = None
                        self._reconnect_abort = None
                    username = self._bot_username
                if activated:
                    print(
                        f"[proactive] Telegram 后台重连成功（@{username}，chat_id={cfg.allowed_chat_id}）。",
                        file=self._log_stream,
                        flush=True,
                    )
                return

    # 持有 _op_lock 时校验停机纪元、先保活本地定时守护，再校验远端连通并在瞬断时拉起单条自动重连线程
    def _start_with_config_locked(
        self,
        cfg: TelegramStoredConfig,
        *,
        entry_epoch: int,
    ) -> dict[str, object]:
        startup_abort = AbortController()
        with self._state_lock:
            if self._closed:
                raise RuntimeError("ProactiveRuntime 已关闭。")
            if self._stop_epoch != entry_epoch:
                self._config = cfg
                self._state = "disabled"
                self._bot_username = ""
                self._last_error = ""
                return self._snapshot_locked()
            self._startup_abort = startup_abort

        bot_cfg = cfg.to_bot_config()
        client = TelegramClient(
            bot_cfg.bot_token,
            api_base=bot_cfg.api_base,
            proxy_url=bot_cfg.proxy_url,
        )
        try:
            try:
                if self._start_scheduler_locked(interval=cfg.scheduler_interval, entry_epoch=entry_epoch) is None:
                    with self._state_lock:
                        self._config = cfg
                        self._state = "disabled"
                        self._bot_username = ""
                        self._last_error = ""
                        return self._snapshot_locked()
            except Exception as exc:  # noqa: BLE001
                safe_err = redact_telegram_secrets(
                    f"{type(exc).__name__}: {exc}",
                    bot_token=cfg.bot_token,
                    proxy_url=cfg.proxy_url,
                    api_base=cfg.api_base,
                )
                with self._state_lock:
                    self._active = None
                    self._config = cfg
                    self._state = "error"
                    self._bot_username = ""
                    self._last_error = safe_err
                raise

            try:
                me = client.get_me(abort_signal=startup_abort.signal)
            except StreamAbortedError:
                with self._state_lock:
                    should_stop_sched = self._closed or self._stop_epoch != entry_epoch
                    self._config = cfg
                    self._state = "disabled"
                    self._bot_username = ""
                    self._last_error = ""
                if should_stop_sched:
                    self._stop_scheduler_locked(timeout=5.0)
                return self.status()
            except TelegramAPIError as exc:
                safe_err = redact_telegram_secrets(
                    str(exc),
                    bot_token=cfg.bot_token,
                    proxy_url=cfg.proxy_url,
                    api_base=cfg.api_base,
                )
                transient = is_transient_telegram_error(exc)
                initial_delay = resolve_telegram_retry_delay(
                    exc.retry_after,
                    self._reconnect_base_seconds,
                )
                reconnect_thread: threading.Thread | None = None
                cancelled_midflight = False
                with self._state_lock:
                    if self._closed or self._stop_epoch != entry_epoch:
                        self._config = cfg
                        self._state = "disabled"
                        self._bot_username = ""
                        self._last_error = ""
                        cancelled_midflight = True
                    else:
                        self._config = cfg
                        self._state = "error"
                        self._bot_username = ""
                        if transient:
                            self._last_error = f"{safe_err}{_RECONNECT_NOTE_SUFFIX}"
                            self._reconnect_epoch += 1
                            rec_epoch = self._reconnect_epoch
                            cancel_ev = threading.Event()
                            rec_abort = AbortController()
                            reconnect_thread = threading.Thread(
                                target=self._run_reconnect_loop,
                                args=(cfg,),
                                kwargs={
                                    "stop_epoch": entry_epoch,
                                    "reconnect_epoch": rec_epoch,
                                    "initial_delay": initial_delay,
                                    "cancel_event": cancel_ev,
                                    "reconnect_abort": rec_abort,
                                },
                                name="my-helper-telegram-reconnect",
                                daemon=True,
                            )
                            self._reconnect_cancel = cancel_ev
                            self._reconnect_abort = rec_abort
                            self._reconnect_thread = reconnect_thread
                        else:
                            self._last_error = safe_err
                if cancelled_midflight:
                    self._stop_scheduler_locked(timeout=5.0)
                    return self.status()
                if reconnect_thread is not None:
                    print(
                        f"[proactive] Telegram 启动连接失败，将在 {initial_delay:.1f}s 后后台自动重连：{safe_err}",
                        file=self._log_stream,
                        flush=True,
                    )
                    reconnect_thread.start()
                else:
                    print(
                        f"[proactive] Telegram 启动鉴权或配置失败，不自动重连：{safe_err}",
                        file=self._log_stream,
                        flush=True,
                    )
                return self.status()

            self._activate_telegram_daemons_locked(
                cfg,
                client=client,
                me=me,
                entry_epoch=entry_epoch,
                abort_signal=startup_abort.signal,
                rollback_scheduler_on_error=True,
            )
            return self.status()
        finally:
            with self._state_lock:
                if self._startup_abort is startup_abort:
                    self._startup_abort = None

    # 优先加载持久化 telegram.json，缺省再读环境变量；无论 Telegram 是否配置或离线均拉起本地定时守护，损坏文件仍严格 fail-loud
    def start_from_saved_or_env(self) -> dict[str, object]:
        old_reconnect: threading.Thread | None = None
        try:
            with self._op_lock:
                entry_epoch = self._ensure_open_and_epoch()
                old_reconnect = self._cancel_reconnect_signal()
                self._stop_active_locked(stop_scheduler=True)
                try:
                    saved = load_telegram_config(self.config_path)
                except ValueError as exc:
                    safe_err = redact_telegram_token(str(exc))
                    with self._state_lock:
                        self._config = None
                        self._state = "error"
                        self._bot_username = ""
                        self._last_error = safe_err
                    self._start_scheduler_locked(
                        interval=self._default_scheduler_interval,
                        entry_epoch=entry_epoch,
                    )
                    raise ValueError(safe_err) from None

                if saved is not None:
                    if not saved.enabled:
                        with self._state_lock:
                            self._config = saved
                            self._state = "disabled"
                            self._bot_username = ""
                            self._last_error = ""
                        self._start_scheduler_locked(
                            interval=saved.scheduler_interval,
                            entry_epoch=entry_epoch,
                        )
                        return self.status()
                    return self._start_with_config_locked(saved, entry_epoch=entry_epoch)

                raw_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
                raw_chat = os.getenv("TELEGRAM_ALLOWED_CHAT_ID", "").strip()
                if not raw_token and not raw_chat:
                    with self._state_lock:
                        self._config = None
                        self._state = "not_configured"
                        self._bot_username = ""
                        self._last_error = ""
                    self._start_scheduler_locked(
                        interval=self._default_scheduler_interval,
                        entry_epoch=entry_epoch,
                    )
                    return self.status()

                try:
                    env_cfg = TelegramStoredConfig.from_env()
                except ValueError as exc:
                    safe_err = redact_telegram_token(str(exc), raw_token)
                    with self._state_lock:
                        self._config = None
                        self._state = "error"
                        self._bot_username = ""
                        self._last_error = safe_err
                    self._start_scheduler_locked(
                        interval=self._default_scheduler_interval,
                        entry_epoch=entry_epoch,
                    )
                    return self.status()
                return self._start_with_config_locked(env_cfg, entry_epoch=entry_epoch)
        finally:
            _join_thread_if_other(old_reconnect, timeout=2.0)

    # 原子持久化 0600 telegram.json 并并发热停旧守护后按新配置热启或停用（停用 Telegram 时仍保留本地定时守护）
    def configure_and_apply(self, cfg: TelegramStoredConfig) -> dict[str, object]:
        if not isinstance(cfg, TelegramStoredConfig):
            raise TypeError("cfg 必须是 TelegramStoredConfig 实例。")
        old_reconnect: threading.Thread | None = None
        try:
            with self._op_lock:
                entry_epoch = self._ensure_open_and_epoch()
                save_telegram_config(self.config_path, cfg)
                old_reconnect = self._cancel_reconnect_signal()
                self._stop_active_locked(stop_scheduler=True)
                if not cfg.enabled:
                    with self._state_lock:
                        self._config = cfg
                        self._state = "disabled"
                        self._bot_username = ""
                        self._last_error = ""
                    self._start_scheduler_locked(
                        interval=cfg.scheduler_interval,
                        entry_epoch=entry_epoch,
                    )
                    return self.status()
                return self._start_with_config_locked(cfg, entry_epoch=entry_epoch)
        finally:
            _join_thread_if_other(old_reconnect, timeout=2.0)

    # 非侵入连通测试：调用 getMe（可选发送测试消息），全链路异常与账密严格脱敏
    def test_connection(
        self,
        *,
        bot_token: str,
        allowed_chat_id: str = "",
        proxy_url: str = "",
        api_base: str = DEFAULT_TELEGRAM_API_BASE,
        send_test_message: bool = False,
    ) -> dict[str, object]:
        raw_token = str(bot_token or "").strip()
        clean_chat_id = str(allowed_chat_id or "").strip()
        bot_id: object = None
        bot_username = ""
        bot_first_name = ""
        try:
            if clean_chat_id:
                validated = TelegramBotConfig(
                    bot_token=raw_token,
                    allowed_chat_id=clean_chat_id,
                    api_base=api_base,
                    proxy_url=proxy_url,
                )
                clean_chat_id = validated.allowed_chat_id
            client = TelegramClient(
                raw_token,
                api_base=api_base,
                proxy_url=proxy_url,
                timeout=10.0,
            )
            me = client.get_me()
            bot_id = me.get("id")
            bot_username = str(me.get("username") or "")
            bot_first_name = str(me.get("first_name") or "")
            sent_ok = False
            if send_test_message and clean_chat_id:
                client.send_message(clean_chat_id, "My Helper v2 Telegram 连接测试成功。")
                sent_ok = True
            return {
                "ok": True,
                "bot_id": bot_id,
                "bot_username": bot_username,
                "bot_first_name": bot_first_name,
                "test_message_sent": sent_ok,
                "error": "",
            }
        except (ValueError, TelegramAPIError, StreamAbortedError) as exc:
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

    # 非侵入自动识别 Chat ID：省略 bot_token/proxy_url/api_base 时安全复用已存配置，运行中同令牌给出清晰引导不破坏轮询
    def detect_chat_id(
        self,
        *,
        bot_token: str = "",
        proxy_url: str | None = None,
        api_base: str = "",
    ) -> dict[str, object]:
        raw_token = str(bot_token or "").strip()
        raw_api = str(api_base or "").strip()
        with self._state_lock:
            live_cfg = self._config
            live_state = self._state
        saved: TelegramStoredConfig | None = live_cfg
        if saved is None and (not raw_token or proxy_url is None or not raw_api):
            try:
                saved = load_telegram_config(self.config_path)
            except ValueError:
                saved = None
        effective_token, effective_proxy, effective_api = resolve_telegram_connection_params(
            saved,
            bot_token=raw_token,
            proxy_url=proxy_url,
            api_base=raw_api,
        )
        if (
            live_state == "running"
            and live_cfg is not None
            and effective_token
            and live_cfg.bot_token == effective_token
        ):
            return {
                "ok": False,
                "chat_id": live_cfg.allowed_chat_id,
                "chat_name": "",
                "username": "",
                "error": (
                    f"当前机器人正在主动值班轮询中（已绑定 chat_id：{live_cfg.allowed_chat_id}），"
                    "无法同时调用 getUpdates；如需重新自动获取，请先取消勾选「启用」并保存停用后再试。"
                ),
            }
        return detect_telegram_chat_id(
            effective_token,
            proxy_url=effective_proxy,
            api_base=effective_api,
        )

    # 持有 _state_lock 时构造结构化非机密运行状态快照（避免锁内重入）
    def _snapshot_locked(self) -> dict[str, object]:
        cfg = self._config
        return {
            "state": self._state,
            "bot_username": self._bot_username,
            "allowed_chat_id": cfg.allowed_chat_id if cfg is not None else "",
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

    # 返回结构化非机密运行状态快照（O(1) 无阻塞读取，绝不泄漏任何凭据）
    def status(self) -> dict[str, object]:
        with self._state_lock:
            return self._snapshot_locked()

    # 统一执行非阻塞停机广播与限时线程回收（mark_closed=True 时永久禁止后续启停并解绑应用状态提供器）
    def _shutdown(self, *, mark_closed: bool, timeout: float) -> None:
        if mark_closed:
            self.app.bind_proactive_status(None)
        reason = "ProactiveRuntime 正在关闭" if mark_closed else "ProactiveRuntime 正在停止"
        with self._state_lock:
            if mark_closed:
                self._closed = True
            self._stop_epoch += 1
            cancel_ev, rec_abort, old_reconnect = self._pop_reconnect_handles_locked()
            active = self._active
            sched = self._scheduler_daemon
            startup_abort = self._startup_abort
        self._signal_reconnect_handles(cancel_ev, rec_abort, reason=reason)
        if startup_abort is not None:
            startup_abort.abort(reason)
        if active is not None:
            active.request_stop_all()
        if sched is not None:
            sched.request_stop()
        deadline = time.monotonic() + max(0.0, float(timeout))
        late_reconnect: threading.Thread | None = None
        with self._op_lock:
            late_reconnect = self._cancel_reconnect_signal()
            self._stop_active_locked(
                timeout=max(0.0, deadline - time.monotonic()),
                stop_scheduler=True,
            )
        _join_thread_if_other(old_reconnect, timeout=min(max(0.0, deadline - time.monotonic()), 2.0))
        if late_reconnect is not old_reconnect:
            _join_thread_if_other(late_reconnect, timeout=min(max(0.0, deadline - time.monotonic()), 2.0))

    # 并发广播停机信号给全部活跃守护（及启动期 getMe）后等待线程退出（允许后续重新启动）
    def stop(self, timeout: float = 5.0) -> None:
        self._shutdown(mark_closed=False, timeout=timeout)

    # 永久关闭 ProactiveRuntime：立即打断在途启动/长轮询并回收全部后台守护线程
    def close(self, timeout: float = 5.0) -> None:
        self._shutdown(mark_closed=True, timeout=timeout)
