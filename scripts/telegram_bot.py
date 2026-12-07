"""纯异步 Telegram 双向常驻守护脚本：基于单线程 asyncio AssistantRuntime + TelegramChannel 运行与优雅停机。"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from personal_assistant.assistant.app import build_app
from personal_assistant.assistant.channels.telegram import TelegramChannel
from personal_assistant.assistant.channels.telegram_config import (
    DEFAULT_TELEGRAM_API_BASE,
    TelegramStoredConfig,
)
from personal_assistant.assistant.runtime import AssistantRuntime
from personal_assistant.assistant.watchman import (
    DEFAULT_DAILY_REVIEW_TIME,
    DEFAULT_MAX_WAKES_PER_DAY,
    DEFAULT_WATCH_INTERVAL_SECONDS,
    WatchmanPolicy,
)
from personal_assistant.shared.primitives import load_dotenv, require_non_negative_float


# 解析 Telegram 常驻守护进程的命令行覆盖参数
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="启动 My Helper v2 纯异步 Telegram 双向常驻守护进程")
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


# 按命令行覆盖参数与环境变量组装并校验 TelegramStoredConfig（启动前 fail-fast 拦截非法配置）
def _resolve_config_from_args(args: argparse.Namespace) -> TelegramStoredConfig:
    resolved_proxy = (
        args.proxy.strip()
        if args.proxy is not None
        else (
            os.getenv("TELEGRAM_PROXY", "").strip()
            or os.getenv("HTTPS_PROXY", "").strip()
            or os.getenv("https_proxy", "").strip()
            or os.getenv("HTTP_PROXY", "").strip()
            or os.getenv("http_proxy", "").strip()
        )
    )
    resolved_api = (
        args.api_base.strip()
        if args.api_base is not None
        else (os.getenv("TELEGRAM_API_BASE", "").strip() or DEFAULT_TELEGRAM_API_BASE)
    )
    resolved_allowed = (
        args.allowed_chat_id.strip()
        if args.allowed_chat_id is not None
        else os.getenv("TELEGRAM_ALLOWED_CHAT_ID", "").strip()
    )
    watch_interval = require_non_negative_float(args.watch_interval, "--watch-interval")
    return TelegramStoredConfig(
        bot_token=os.getenv("TELEGRAM_BOT_TOKEN", "").strip(),
        allowed_chat_id=resolved_allowed,
        proxy_url=resolved_proxy,
        api_base=resolved_api,
        enabled=True,
        poll_timeout=args.poll_timeout,
        scheduler_interval=args.scheduler_interval,
        watch_interval=watch_interval,
        watch_max_wakes=args.watch_max_wakes,
        daily_review_time=args.daily_review_time,
        enable_watch_probes=bool(args.enable_watch_probes),
    )


# 异步主协程：挂载 TelegramChannel 至单线程 AssistantRuntime，接入原生 SIGINT/SIGTERM 停机并保证异常释放
async def _run_async(args: argparse.Namespace) -> int:
    config = _resolve_config_from_args(args)
    watch_policy = WatchmanPolicy(
        max_wakes_per_day=config.watch_max_wakes,
        daily_review_time=config.daily_review_time,
    )
    app = await build_app(
        data_root=args.data_dir,
        config_root=args.config_dir,
        model_name=args.model,
    )
    runtime: AssistantRuntime | None = None
    try:
        channel = TelegramChannel(app=app, config=config)
        runtime = AssistantRuntime(
            app,
            scheduler_interval=config.scheduler_interval,
            watch_interval=config.watch_interval,
            watch_policy=watch_policy,
            enable_watch_probes=config.enable_watch_probes,
            start_scheduler=True,
            start_watchman=config.watch_interval > 0.0,
        )
        runtime.register_channel(channel)
        await runtime.start(install_signals=True)
        await runtime.wait_until_shutdown()
    finally:
        if runtime is not None:
            await runtime.aclose()
        else:
            await app.aclose()
    return 0


# 启动纯异步 Telegram 双向守护进程（薄入口，完整生命周期由 AssistantRuntime 托管）
def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = _build_parser().parse_args(argv)
    return asyncio.run(_run_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
