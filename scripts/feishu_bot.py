"""纯异步飞书长连接双向常驻守护脚本：基于单线程 asyncio AssistantRuntime + FeishuChannel 运行与优雅停机。"""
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
from personal_assistant.assistant.channels.feishu import FeishuChannel
from personal_assistant.assistant.channels.feishu_config import (
    DEFAULT_FEISHU_DOMAIN,
    FeishuStoredConfig,
    load_feishu_config,
)
from personal_assistant.assistant.watchman import (
    DEFAULT_DAILY_REVIEW_TIME,
    DEFAULT_MAX_WAKES_PER_DAY,
    DEFAULT_WATCH_INTERVAL_SECONDS,
    WatchmanPolicy,
)
from personal_assistant.assistant.runtime import AssistantRuntime
from personal_assistant.shared.primitives import load_dotenv, require_non_negative_float


# 解析飞书长连接守护进程的命令行覆盖参数
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="启动 My Helper v2 纯异步飞书 WebSocket 长连接守护进程")
    parser.add_argument("--data-dir", type=Path, default=None, help="数据目录路径（默认读取 MY_HELPER_DATA 或 data/）")
    parser.add_argument("--config-dir", type=Path, default=None, help="配置目录路径（默认读取 MY_HELPER_CONFIG 或 config/）")
    parser.add_argument("--model", type=str, default=None, help="覆盖默认对话模型名称")
    parser.add_argument("--allowed-open-id", type=str, default=None, help="唯一授权的飞书 open_id（覆盖配置）")
    parser.add_argument("--domain", type=str, default=None, help="飞书开放平台域名（默认 https://open.feishu.cn）")
    parser.add_argument("--scheduler-interval", type=float, default=None, help="定时任务巡检间隔秒数")
    parser.add_argument("--watch-interval", type=float, default=None, help="值班巡检间隔秒数（0 关闭）")
    parser.add_argument("--watch-max-wakes", type=int, default=None, help="值班每日最大唤醒次数")
    parser.add_argument("--daily-review-time", type=str, default=None, help="每日晚间复盘 HH:MM")
    parser.add_argument("--enable-watch-probes", action="store_true", help="允许执行可控值班探针脚本")
    return parser


# 结合 feishu.json、环境变量与命令行覆盖参数解析最终 FeishuStoredConfig
def _resolve_config(args: argparse.Namespace, config_path: Path) -> FeishuStoredConfig:
    env_app_id = os.getenv("FEISHU_APP_ID", "").strip()
    env_secret = os.getenv("FEISHU_APP_SECRET", "").strip()
    saved = load_feishu_config(config_path) if config_path.exists() else None
    app_id = env_app_id or (saved.app_id if saved is not None else "")
    app_secret = env_secret or (saved.app_secret if saved is not None else "")
    allowed_open_id = (
        args.allowed_open_id.strip()
        if args.allowed_open_id is not None
        else (os.getenv("FEISHU_ALLOWED_OPEN_ID", "").strip() or (saved.allowed_open_id if saved is not None else ""))
    )
    domain = (
        args.domain.strip()
        if args.domain is not None
        else (os.getenv("FEISHU_DOMAIN", "").strip() or (saved.domain if saved is not None else DEFAULT_FEISHU_DOMAIN))
    )
    sched_iv = args.scheduler_interval if args.scheduler_interval is not None else (saved.scheduler_interval if saved is not None else 5.0)
    watch_iv = (
        require_non_negative_float(args.watch_interval, "--watch-interval")
        if args.watch_interval is not None
        else (saved.watch_interval if saved is not None else DEFAULT_WATCH_INTERVAL_SECONDS)
    )
    max_wakes = args.watch_max_wakes if args.watch_max_wakes is not None else (saved.watch_max_wakes if saved is not None else DEFAULT_MAX_WAKES_PER_DAY)
    review_time = (
        args.daily_review_time
        if args.daily_review_time is not None
        else (saved.daily_review_time if saved is not None else DEFAULT_DAILY_REVIEW_TIME)
    )
    return FeishuStoredConfig(
        app_id=app_id,
        app_secret=app_secret,
        allowed_open_id=allowed_open_id,
        domain=domain,
        enabled=True,
        scheduler_interval=sched_iv,
        watch_interval=watch_iv,
        watch_max_wakes=max_wakes,
        daily_review_time=review_time,
        enable_watch_probes=bool(args.enable_watch_probes or (saved.enable_watch_probes if saved is not None else False)),
    )


# 异步主协程：挂载 FeishuChannel 至单线程 AssistantRuntime，响应原生信号优雅停机
async def _run_async(args: argparse.Namespace) -> int:
    app = await build_app(data_root=args.data_dir, config_root=args.config_dir, model_name=args.model)
    runtime: AssistantRuntime | None = None
    try:
        cfg_path = (app.user_config_dir or (app.data_root / "config")) / "feishu.json"
        config = _resolve_config(args, cfg_path)
        watch_policy = WatchmanPolicy(max_wakes_per_day=config.watch_max_wakes, daily_review_time=config.daily_review_time)
        channel = FeishuChannel(app=app, config=config, config_path=cfg_path)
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


# 启动纯异步飞书长连接守护进程入口
def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = _build_parser().parse_args(argv)
    return asyncio.run(_run_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
