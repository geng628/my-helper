"""零第三方依赖的 Telegram 双向常驻守护脚本：适用于 Linux systemd 常驻运行（异步信号安全优雅停机）。"""
from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from personal_assistant.ai import StreamAbortedError
from personal_assistant.assistant.app import build_app
from personal_assistant.assistant.scheduler import SchedulerDaemon
from personal_assistant.assistant.telegram_bot import TelegramBotConfig, TelegramBotRunner
from personal_assistant.assistant.telegram_client import TelegramClient
from personal_assistant.assistant.watchman import (
    DEFAULT_DAILY_REVIEW_TIME,
    DEFAULT_MAX_WAKES_PER_DAY,
    DEFAULT_WATCH_INTERVAL_SECONDS,
    WatchDaemon,
    WatchmanPolicy,
)
from personal_assistant.shared.primitives import load_dotenv, require_non_negative_float


# 解析 Telegram 常驻守护进程的命令行覆盖参数
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="启动 My Helper v2 零依赖 Telegram 双向常驻守护进程")
    parser.add_argument("--data-dir", type=Path, default=None, help="数据目录路径（默认读取 MY_HELPER_DATA 或 data/）")
    parser.add_argument("--config-dir", type=Path, default=None, help="配置目录路径（默认读取 MY_HELPER_CONFIG 或 config/）")
    parser.add_argument("--model", type=str, default=None, help="覆盖默认对话模型名称")
    parser.add_argument("--allowed-chat-id", type=str, default=None, help="唯一授权的 Telegram chat_id（覆盖 TELEGRAM_ALLOWED_CHAT_ID）")
    parser.add_argument("--api-base", type=str, default=None, help="Telegram Bot API 基地址（覆盖 TELEGRAM_API_BASE）")
    parser.add_argument("--proxy", type=str, default=None, help="HTTP/HTTPS 代理地址（覆盖 TELEGRAM_PROXY）")
    parser.add_argument("--poll-timeout", type=int, default=30, help="getUpdates 长轮询秒数（默认 30）")
    parser.add_argument("--scheduler-interval", type=float, default=5.0, help="定时任务后台巡检间隔秒数（默认 5.0）")
    parser.add_argument(
        "--watch-interval",
        type=float,
        default=DEFAULT_WATCH_INTERVAL_SECONDS,
        help="值班员与观察源后台巡检间隔秒数（默认 600.0；设为 0 关闭）",
    )
    parser.add_argument(
        "--enable-watch-probes",
        action="store_true",
        help="允许执行 data/workspace/watch/sources/ 下的可控探针脚本（*.py/*.sh，需 chmod +x，默认关闭）",
    )
    parser.add_argument(
        "--watch-max-wakes",
        type=int,
        default=DEFAULT_MAX_WAKES_PER_DAY,
        help="值班员每日最多主动唤醒主助手次数（默认 5，超限转待看）",
    )
    parser.add_argument(
        "--daily-review-time",
        type=str,
        default=DEFAULT_DAILY_REVIEW_TIME,
        help="每日晚间复盘北京时间 HH:MM（默认 21:30；设为空串关闭）",
    )
    return parser


# 通过异步信号安全管道将 SIGINT/SIGTERM 转交后台线程触发停机回调，彻底规避信号处理器内锁/stderr 重入死锁
@contextmanager
def _install_graceful_shutdown(on_shutdown: Callable[[], None]) -> Iterator[None]:
    read_fd, write_fd = os.pipe()
    os.set_blocking(write_fd, False)
    prev_int = signal.getsignal(signal.SIGINT)
    prev_term = signal.getsignal(signal.SIGTERM)
    triggered = False

    # 在后台线程阻塞读管道，收到停机标记后安全调用停机回调打断定时巡检、长轮询套接字与在途回合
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
                    print("\n[telegram] 收到停机信号，正在优雅停机…", file=sys.stderr, flush=True)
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

    watcher = threading.Thread(target=_watch_pipe, name="telegram-signal-watcher", daemon=True)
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


# 启动 Telegram 双向守护主流程并在异步信号安全上下文中常驻服务
def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = _build_parser().parse_args(argv)
    config = TelegramBotConfig.from_env(
        allowed_chat_id=args.allowed_chat_id,
        api_base=args.api_base,
        proxy_url=args.proxy,
        poll_timeout=args.poll_timeout,
    )
    watch_interval = require_non_negative_float(args.watch_interval, "--watch-interval")
    watch_policy = WatchmanPolicy(
        max_wakes_per_day=args.watch_max_wakes,
        daily_review_time=args.daily_review_time,
    )
    app = build_app(
        data_root=args.data_dir,
        config_root=args.config_dir,
        model_name=args.model,
    )
    runner: TelegramBotRunner | None = None
    scheduler_daemon: SchedulerDaemon | None = None
    watch_daemon: WatchDaemon | None = None

    # 并发无阻断广播停机信号给值班、定时与 Telegram 三守护，再顺序回收后台线程
    def _stop_all() -> None:
        if watch_daemon is not None:
            watch_daemon.request_stop()
        if scheduler_daemon is not None:
            scheduler_daemon.request_stop()
        if runner is not None:
            runner.request_stop()
        if watch_daemon is not None:
            watch_daemon.stop()
        if scheduler_daemon is not None:
            scheduler_daemon.stop()
        if runner is not None:
            runner.stop()

    try:
        client = TelegramClient(
            config.bot_token,
            api_base=config.api_base,
            proxy_url=config.proxy_url,
        )
        bound_runner = TelegramBotRunner(app=app, client=client, config=config)
        runner = bound_runner

        # 严格校验目标会话归属后再向 Telegram 唯一授权 chat_id 外发定时消息
        def _deliver_to_telegram(target_chat_id: str, text: str) -> None:
            if target_chat_id != config.chat_id:
                raise ValueError(f"拒绝跨会话投递：{target_chat_id!r} != {config.chat_id!r}")
            bound_runner.deliver(text)

        scheduler_engine = app.create_scheduler_engine(
            deliver=_deliver_to_telegram,
            chat_id=config.chat_id,
        )
        scheduler_daemon = SchedulerDaemon(
            scheduler_engine,
            poll_interval=args.scheduler_interval,
        )
        if watch_interval > 0:
            watch_engine = app.create_watchman_engine(
                target_chat_id=config.chat_id,
                deliver=bound_runner.deliver,
                policy=watch_policy,
            )
            watch_daemon = WatchDaemon(
                watch_engine,
                poll_interval=watch_interval,
                enable_probes=args.enable_watch_probes,
            )

        with _install_graceful_shutdown(_stop_all):
            try:
                me = client.get_me(abort_signal=runner.poll_abort_signal)
            except StreamAbortedError:
                return 0
            username = str(me.get("username") or me.get("id") or "bot")
            watch_desc = (
                f"值班巡检 {watch_interval:.1f}s（日上限 {watch_policy.max_wakes_per_day}，复盘 {watch_policy.daily_review_time or '关闭'}）"
                if watch_daemon is not None
                else "值班巡检已关闭"
            )
            print(
                f"[telegram] 已连接 @{username}，仅响应授权会话 chat_id={config.allowed_chat_id}"
                f"（主会话 {config.chat_id}，定时巡检 {args.scheduler_interval:.1f}s，{watch_desc}）。",
                file=sys.stderr,
                flush=True,
            )
            scheduler_daemon.start()
            if watch_daemon is not None:
                watch_daemon.start()
            runner.serve_forever()
    finally:
        _stop_all()
        app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
