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

from personal_assistant.ai import AbortController, StreamAbortedError
from personal_assistant.assistant.app import AssistantApp
from personal_assistant.assistant.event_bus import EVENT_PROACTIVE_STATUS
from personal_assistant.assistant.scheduler import SchedulerDaemon
from personal_assistant.assistant.telegram_bot import TelegramBotConfig, TelegramBotRunner
from personal_assistant.assistant.telegram_client import (
    DEFAULT_TELEGRAM_API_BASE,
    TelegramAPIError,
    TelegramClient,
    redact_telegram_secrets,
    redact_telegram_token,
)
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
_DETECT_CHAT_UPDATE_TYPES: tuple[str, ...] = ("message", "edited_message")

__all__ = [
    "ProactiveRuntime",
    "ProactiveState",
    "TelegramStoredConfig",
    "detect_telegram_chat_id",
    "install_graceful_shutdown",
    "load_telegram_config",
    "save_telegram_config",
]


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


# 当前活跃的 Telegram 轮询、定时与可选值班三守护句柄集合，统一执行并发停机广播与共享限时线程回收
@dataclass(frozen=True)
class _ActiveDaemons:
    runner: TelegramBotRunner
    poll_thread: threading.Thread
    scheduler_daemon: SchedulerDaemon
    watch_daemon: WatchDaemon | None = None

    # 非阻塞并发广播停机信号给全部活跃守护，消除串行等待叠加延迟
    def request_stop_all(self) -> None:
        if self.watch_daemon is not None:
            self.watch_daemon.request_stop()
        self.scheduler_daemon.request_stop()
        self.runner.request_stop()

    # 并发通知停机后在共享截止时间内依次回收全部守护与轮询线程
    def join_all(self, *, timeout: float = 5.0) -> None:
        self.request_stop_all()
        deadline = time.monotonic() + max(0.0, float(timeout))
        cur = threading.current_thread()

        # 计算距离共享截止时间剩余的可等待秒数
        def _remaining() -> float:
            return max(0.0, deadline - time.monotonic())

        if self.watch_daemon is not None:
            self.watch_daemon.stop(timeout=_remaining())
        self.scheduler_daemon.stop(timeout=_remaining())
        self.runner.stop(timeout=_remaining())
        if self.poll_thread.is_alive() and self.poll_thread is not cur:
            self.poll_thread.join(timeout=_remaining())


# 线程安全的主动通道生命周期管理器：托管 Telegram 轮询、定时调度与值班守护的零配置启动、热重载与并发停机
class ProactiveRuntime:
    # 绑定 AssistantApp 与持久化配置路径（默认 <user_config_dir>/telegram.json）
    def __init__(
        self,
        app: AssistantApp,
        *,
        config_path: Path | None = None,
        log_stream: TextIO | None = None,
    ) -> None:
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
        self._op_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._state: ProactiveState = "not_configured"
        self._config: TelegramStoredConfig | None = None
        self._bot_username = ""
        self._last_error = ""
        self._active: _ActiveDaemons | None = None
        self._startup_abort: AbortController | None = None
        self._stop_epoch = 0
        self._closed = False
        self.app.bind_proactive_status(self.status)

    # 校验运行时尚未关闭并采样当前停机纪元（需在持有 _op_lock 时调用）
    def _ensure_open_and_epoch(self) -> int:
        with self._state_lock:
            if self._closed:
                raise RuntimeError("ProactiveRuntime 已关闭。")
            return self._stop_epoch

    # 在释放 _state_lock 后向事件总线发布脱敏主动通道状态摘要（绝不携带令牌、代理凭据或授权会话号）
    def _publish_status_event(self, snapshot: Mapping[str, object]) -> None:
        self.app.event_bus.publish(
            EVENT_PROACTIVE_STATUS,
            {
                "available": True,
                "state": str(snapshot.get("state") or "not_configured"),
                "bot_username": str(snapshot.get("bot_username") or ""),
                "proxy_configured": bool(snapshot.get("proxy_configured", False)),
                "watch_interval": snapshot.get("watch_interval"),
                "daily_review_time": str(snapshot.get("daily_review_time") or ""),
                "last_error": redact_telegram_token(str(snapshot.get("last_error") or "")),
            },
        )

    # 在后台守护线程运行 Telegram 长轮询，捕获意外致命异常后回收同批定时/值班守护并记录脱敏 error 状态
    def _run_poll_loop(self, runner: TelegramBotRunner, bot_token: str) -> None:
        try:
            runner.serve_forever()
        except Exception as exc:  # noqa: BLE001
            safe_err = redact_telegram_token(f"{type(exc).__name__}: {exc}", bot_token)
            failed_active: _ActiveDaemons | None = None
            status_snap: dict[str, object] | None = None
            with self._state_lock:
                if self._active is not None and self._active.runner is runner and not self._closed:
                    failed_active = self._active
                    self._active = None
                    self._state = "error"
                    self._bot_username = ""
                    self._last_error = safe_err
                    status_snap = self._snapshot_locked()
            if failed_active is not None:
                failed_active.join_all(timeout=5.0)
            if status_snap is not None:
                self._publish_status_event(status_snap)

    # 持有 _op_lock 时停止并回收当前全部活跃守护线程，返回待在锁外广播的脱敏快照（绝不在持锁期发布事件）
    def _stop_active_locked(
        self,
        *,
        timeout: float = 5.0,
        emit_event: bool = True,
    ) -> dict[str, object] | None:
        self.app.set_background_task_notifier(None)
        status_snap: dict[str, object] | None = None
        with self._state_lock:
            active = self._active
            self._active = None
            startup_abort = self._startup_abort
            self._bot_username = ""
            if self._state == "running":
                self._state = "disabled" if self._config is not None else "not_configured"
                if emit_event:
                    status_snap = self._snapshot_locked()
        if startup_abort is not None:
            startup_abort.abort("ProactiveRuntime 正在停止或重载")
        if active is not None:
            active.join_all(timeout=timeout)
        return status_snap

    # 持有 _op_lock 时校验停机纪元与远端连通，拉起三守护并记录待在 _op_lock 外广播的最终状态快照（局部失败自动回滚）
    def _start_with_config_locked(
        self,
        cfg: TelegramStoredConfig,
        *,
        entry_epoch: int,
        pending_publish: list[dict[str, object]],
    ) -> dict[str, object]:
        startup_abort = AbortController()
        early_snap: dict[str, object] | None = None
        with self._state_lock:
            if self._closed:
                raise RuntimeError("ProactiveRuntime 已关闭。")
            if self._stop_epoch != entry_epoch:
                self._config = cfg
                self._state = "disabled"
                self._bot_username = ""
                self._last_error = ""
                early_snap = self._snapshot_locked()
            else:
                self._startup_abort = startup_abort
        if early_snap is not None:
            pending_publish.append(early_snap)
            return early_snap

        bot_cfg = cfg.to_bot_config()
        watch_policy = cfg.to_watch_policy()
        client = TelegramClient(
            bot_cfg.bot_token,
            api_base=bot_cfg.api_base,
            proxy_url=bot_cfg.proxy_url,
        )
        try:
            try:
                me = client.get_me(abort_signal=startup_abort.signal)
            except StreamAbortedError:
                with self._state_lock:
                    self._config = cfg
                    self._state = "disabled"
                    self._bot_username = ""
                    self._last_error = ""
                    snap = self._snapshot_locked()
                pending_publish.append(snap)
                return snap
            except TelegramAPIError as exc:
                safe_err = redact_telegram_token(str(exc), cfg.bot_token)
                with self._state_lock:
                    self._config = cfg
                    self._state = "error"
                    self._bot_username = ""
                    self._last_error = safe_err
                    snap = self._snapshot_locked()
                pending_publish.append(snap)
                return snap

            runner: TelegramBotRunner | None = None
            scheduler_daemon: SchedulerDaemon | None = None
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

                # 严格校验目标会话归属后再向唯一授权 Telegram chat_id 外发定时消息
                def _deliver_scheduled(target_chat_id: str, text: str) -> None:
                    if target_chat_id != bot_cfg.chat_id:
                        raise ValueError(f"拒绝跨会话投递：{target_chat_id!r} != {bot_cfg.chat_id!r}")
                    bound_runner.deliver(text)

                scheduler_engine = self.app.create_scheduler_engine(
                    deliver=_deliver_scheduled,
                    chat_id=bot_cfg.chat_id,
                )
                scheduler_daemon = SchedulerDaemon(
                    scheduler_engine,
                    poll_interval=cfg.scheduler_interval,
                    log_stream=self._log_stream,
                )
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
                    runner=runner,
                    poll_thread=poll_thread,
                    scheduler_daemon=scheduler_daemon,
                    watch_daemon=watch_daemon,
                )
                username = str(me.get("username") or me.get("id") or "")
                aborted_snap: dict[str, object] | None = None
                with self._state_lock:
                    if self._closed or startup_abort.signal.aborted or self._stop_epoch != entry_epoch:
                        self._config = cfg
                        self._state = "disabled"
                        self._bot_username = ""
                        self._last_error = ""
                        aborted_snap = self._snapshot_locked()
                    else:
                        self._active = active
                        self._config = cfg
                        self._state = "running"
                        self._bot_username = username
                        self._last_error = ""
                if aborted_snap is not None:
                    pending_publish.append(aborted_snap)
                    return aborted_snap

                scheduler_daemon.start()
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
                        print(f"[proactive] 后台命令完成通知发送失败：{safe_err}", file=self._log_stream, flush=True)

                self.app.set_background_task_notifier(_push_bg_task_summary)
                running_snap = self.status()
                pending_publish.append(running_snap)
                return running_snap
            except Exception as exc:  # noqa: BLE001
                if active is not None:
                    active.join_all(timeout=5.0)
                else:
                    if watch_daemon is not None:
                        watch_daemon.request_stop()
                    if scheduler_daemon is not None:
                        scheduler_daemon.request_stop()
                    if runner is not None:
                        runner.request_stop()
                    if watch_daemon is not None:
                        watch_daemon.stop(timeout=5.0)
                    if scheduler_daemon is not None:
                        scheduler_daemon.stop(timeout=5.0)
                    if runner is not None:
                        runner.stop(timeout=5.0)
                safe_err = redact_telegram_token(f"{type(exc).__name__}: {exc}", cfg.bot_token)
                with self._state_lock:
                    self._active = None
                    self._config = cfg
                    self._state = "error"
                    self._bot_username = ""
                    self._last_error = safe_err
                    err_snap = self._snapshot_locked()
                pending_publish.append(err_snap)
                raise
        finally:
            with self._state_lock:
                if self._startup_abort is startup_abort:
                    self._startup_abort = None

    # 优先加载持久化 telegram.json，缺省再读环境变量；未配置或已禁用时保持静默空闲，损坏文件严格 fail-loud，并在释放 _op_lock 后广播状态
    def start_from_saved_or_env(self) -> dict[str, object]:
        pending_publish: list[dict[str, object]] = []
        try:
            with self._op_lock:
                entry_epoch = self._ensure_open_and_epoch()
                self._stop_active_locked(emit_event=False)
                try:
                    saved = load_telegram_config(self.config_path)
                except ValueError as exc:
                    safe_err = redact_telegram_token(str(exc))
                    with self._state_lock:
                        self._config = None
                        self._state = "error"
                        self._bot_username = ""
                        self._last_error = safe_err
                        err_snap = self._snapshot_locked()
                    pending_publish.append(err_snap)
                    raise ValueError(safe_err) from None

                if saved is not None:
                    if not saved.enabled:
                        with self._state_lock:
                            self._config = saved
                            self._state = "disabled"
                            self._bot_username = ""
                            self._last_error = ""
                            snap = self._snapshot_locked()
                        pending_publish.append(snap)
                        return snap
                    return self._start_with_config_locked(
                        saved, entry_epoch=entry_epoch, pending_publish=pending_publish
                    )

                raw_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
                raw_chat = os.getenv("TELEGRAM_ALLOWED_CHAT_ID", "").strip()
                if not raw_token and not raw_chat:
                    with self._state_lock:
                        self._config = None
                        self._state = "not_configured"
                        self._bot_username = ""
                        self._last_error = ""
                        snap = self._snapshot_locked()
                    pending_publish.append(snap)
                    return snap

                try:
                    env_cfg = TelegramStoredConfig.from_env()
                except ValueError as exc:
                    safe_err = redact_telegram_token(str(exc), raw_token)
                    with self._state_lock:
                        self._config = None
                        self._state = "error"
                        self._bot_username = ""
                        self._last_error = safe_err
                        snap = self._snapshot_locked()
                    pending_publish.append(snap)
                    return snap
                return self._start_with_config_locked(
                    env_cfg, entry_epoch=entry_epoch, pending_publish=pending_publish
                )
        finally:
            for snap_item in pending_publish:
                self._publish_status_event(snap_item)

    # 原子持久化 0600 telegram.json 并并发热停旧守护后按新配置热启或停用，在完全释放 _op_lock 后再广播状态变更
    def configure_and_apply(self, cfg: TelegramStoredConfig) -> dict[str, object]:
        if not isinstance(cfg, TelegramStoredConfig):
            raise TypeError("cfg 必须是 TelegramStoredConfig 实例。")
        pending_publish: list[dict[str, object]] = []
        try:
            with self._op_lock:
                entry_epoch = self._ensure_open_and_epoch()
                save_telegram_config(self.config_path, cfg)
                self._stop_active_locked(emit_event=False)
                if not cfg.enabled:
                    with self._state_lock:
                        self._config = cfg
                        self._state = "disabled"
                        self._bot_username = ""
                        self._last_error = ""
                        snap = self._snapshot_locked()
                    pending_publish.append(snap)
                    return snap
                return self._start_with_config_locked(
                    cfg, entry_epoch=entry_epoch, pending_publish=pending_publish
                )
        finally:
            for snap_item in pending_publish:
                self._publish_status_event(snap_item)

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
        effective_token = raw_token or (saved.bot_token if saved is not None else "")
        effective_proxy = (
            proxy_url
            if proxy_url is not None
            else (saved.proxy_url if saved is not None else "")
        )
        effective_api = raw_api or (saved.api_base if saved is not None else DEFAULT_TELEGRAM_API_BASE)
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
        with self._state_lock:
            if mark_closed:
                self._closed = True
            self._stop_epoch += 1
            active = self._active
            startup_abort = self._startup_abort
        reason = "ProactiveRuntime 正在关闭" if mark_closed else "ProactiveRuntime 正在停止"
        if startup_abort is not None:
            startup_abort.abort(reason)
        if active is not None:
            active.request_stop_all()
        with self._op_lock:
            status_snap = self._stop_active_locked(timeout=timeout)
        if status_snap is not None:
            self._publish_status_event(status_snap)

    # 并发广播停机信号给全部活跃守护（及启动期 getMe）后等待线程退出（允许后续重新启动）
    def stop(self, timeout: float = 5.0) -> None:
        self._shutdown(mark_closed=False, timeout=timeout)

    # 永久关闭 ProactiveRuntime：立即打断在途启动/长轮询并回收全部后台守护线程
    def close(self, timeout: float = 5.0) -> None:
        self._shutdown(mark_closed=True, timeout=timeout)
