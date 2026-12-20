"""精简全异步本地网页对话与主动值班启动脚本：单线程 asyncio 挂载 AssistantRuntime 与 Starlette+Uvicorn WebChannel。"""
from __future__ import annotations

import argparse
import asyncio
import inspect
import os
import sys
import webbrowser
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from personal_assistant.assistant.app import AssistantApp, build_app
from personal_assistant.assistant.channels.feishu import FeishuChannel
from personal_assistant.assistant.channels.feishu_config import load_feishu_config
from personal_assistant.assistant.channels.telegram import TelegramChannel
from personal_assistant.assistant.channels.telegram_config import load_telegram_config
from personal_assistant.assistant.channels.web import WebChannel
from personal_assistant.assistant.channels.web_security import (
    _parse_bind_host,
    _resolve_public_port,
    _warn_if_non_loopback,
)
from personal_assistant.assistant.runtime import (
    DEFAULT_SCHEDULER_INTERVAL_SECONDS,
    AssistantRuntime,
)
from personal_assistant.assistant.watchman import (
    DEFAULT_WATCH_INTERVAL_SECONDS,
    WatchmanPolicy,
)
from personal_assistant.assistant.web_auth import DEFAULT_TICKET_TTL_SECONDS, WebAuthStore
from personal_assistant.shared.primitives import load_dotenv, require_positive_int


# 按需装配真实单循环 TelegramChannel（自动读取并容错磁盘 telegram.json）
def _build_telegram_channel(app: AssistantApp) -> TelegramChannel:
    return TelegramChannel.from_app(app)


# 按需装配真实单循环 FeishuChannel（自动读取并容错磁盘 feishu.json）
def _build_feishu_channel(app: AssistantApp) -> FeishuChannel:
    return FeishuChannel.from_app(app)


# 构造统一命令行参数解析器（完整兼容 Dockerfile ENTRYPOINT、--login-url、--allow-remote 与 --no-open）
def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="启动 My Helper 全异步本地网页对话与主动值班控制台")
    parser.add_argument("--data-dir", type=Path, default=None, help="数据目录路径（默认读取 MY_HELPER_DATA 或 data/）")
    parser.add_argument("--config-dir", type=Path, default=None, help="配置目录路径（默认读取 MY_HELPER_CONFIG 或 config/）")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址（默认仅本机 127.0.0.1）")
    parser.add_argument("--port", type=int, default=8765, help="监听端口（默认 8765）")
    parser.add_argument(
        "--public-port",
        type=int,
        default=None,
        help="对外映射端口（默认读取 MY_HELPER_PUBLIC_PORT，否则沿用 --port）",
    )
    parser.add_argument(
        "--allow-remote",
        action="store_true",
        help="允许局域网或远程访问（未显式指定 --host 时自动切换绑定 0.0.0.0）",
    )
    parser.add_argument("--model", default=None, help="指定 models.dsl 或 models.json 中的模型名称")
    parser.add_argument("--consolidator-model", default=None, help="指定后台记忆沉淀专用模型名称")
    parser.add_argument("--auth-token", default=None, help="设置 Bearer 访问令牌（默认读取 MY_HELPER_WEB_TOKEN）")
    parser.add_argument(
        "--require-auth",
        action="store_true",
        help="启用一次性登录链接（默认 10 分钟）与 HttpOnly Cookie 鉴权（兼容 Bearer Token）",
    )
    parser.add_argument(
        "--enable-proactive",
        action="store_true",
        help="同时托管定时调度、值班巡检与可选 Telegram/飞书双向通道（未配置时安全空闲待命）",
    )
    parser.add_argument(
        "--login-url",
        action="store_true",
        help="仅签发一条一次性登录链接（默认 10 分钟）并立即退出（无需启动完整应用）",
    )
    parser.add_argument(
        "--ticket-ttl",
        type=int,
        default=None,
        help=f"一次性登录链接有效期（秒，正整数，默认 {DEFAULT_TICKET_TTL_SECONDS} 秒即 10 分钟）",
    )
    parser.add_argument("--open", action="store_true", help="启动后自动打开系统默认浏览器")
    parser.add_argument("--no-open", action="store_true", help="禁用启动后自动打开浏览器")
    return parser


# 在单线程 asyncio 事件循环内拉起 AssistantRuntime、WebChannel 与可选 TelegramChannel，等待信号并零死锁退场
async def _serve_async(
    args: argparse.Namespace,
    *,
    bind_host: str,
    ticket_ttl: int,
    explicit_public_port: int | None,
) -> int:
    built = build_app(
        data_root=args.data_dir,
        config_root=args.config_dir,
        model_name=args.model,
        consolidator_model=args.consolidator_model,
    )
    app = await built if inspect.isawaitable(built) else built
    tg_channel = _build_telegram_channel(app) if args.enable_proactive else None
    feishu_channel = _build_feishu_channel(app) if args.enable_proactive else None
    tg_cfg = tg_channel.config if tg_channel is not None else None
    fs_cfg = feishu_channel.config if feishu_channel is not None else None
    proactive_cfg = (
        tg_cfg
        if (tg_cfg is not None and tg_cfg.enabled)
        else (fs_cfg if (fs_cfg is not None and fs_cfg.enabled) else (tg_cfg or fs_cfg))
    )
    watch_policy = (
        WatchmanPolicy(
            max_wakes_per_day=proactive_cfg.watch_max_wakes,
            daily_review_time=proactive_cfg.daily_review_time,
        )
        if proactive_cfg is not None
        else None
    )
    # 从持久化用户配置目录按需读取最新值班策略字典，供 ConfigReloadRequested(scope="watch") 真热重载使用
    def _load_watch_config() -> dict[str, object] | None:
        cfg_dir = app.user_config_dir
        if cfg_dir is None:
            return None
        loaded_tg = load_telegram_config(cfg_dir / "telegram.json")
        if loaded_tg is not None and loaded_tg.enabled:
            return {
                "watch_interval": loaded_tg.watch_interval,
                "daily_review_time": loaded_tg.daily_review_time,
                "watch_max_wakes": loaded_tg.watch_max_wakes,
                "enable_watch_probes": loaded_tg.enable_watch_probes,
            }
        loaded_fs = load_feishu_config(cfg_dir / "feishu.json")
        if loaded_fs is not None and loaded_fs.enabled:
            return {
                "watch_interval": loaded_fs.watch_interval,
                "daily_review_time": loaded_fs.daily_review_time,
                "watch_max_wakes": loaded_fs.watch_max_wakes,
                "enable_watch_probes": loaded_fs.enable_watch_probes,
            }
        return None

    runtime = AssistantRuntime(
        app,
        scheduler_interval=(
            proactive_cfg.scheduler_interval if proactive_cfg is not None else DEFAULT_SCHEDULER_INTERVAL_SECONDS
        ),
        watch_interval=(
            proactive_cfg.watch_interval if proactive_cfg is not None else DEFAULT_WATCH_INTERVAL_SECONDS
        ),
        watch_policy=watch_policy,
        enable_watch_probes=bool(proactive_cfg.enable_watch_probes) if proactive_cfg is not None else False,
        watch_config_loader=_load_watch_config if args.enable_proactive else None,
        start_scheduler=bool(args.enable_proactive),
        start_watchman=bool(args.enable_proactive) and (proactive_cfg is None or proactive_cfg.watch_interval > 0.0),
    )
    auth_store = WebAuthStore(app.data_root, ticket_ttl_seconds=ticket_ttl) if args.require_auth else None
    web_channel = WebChannel(
        runtime,
        host=bind_host,
        port=args.port,
        auth_token=args.auth_token,
        auth_store=auth_store,
        public_port=explicit_public_port,
        proactive_enabled=bool(args.enable_proactive),
    )
    runtime.register_channel(web_channel)
    if tg_channel is not None:
        runtime.register_channel(tg_channel)
    if feishu_channel is not None:
        runtime.register_channel(feishu_channel)

    try:
        await runtime.start(install_signals=True)
        clean_host, is_ipv6 = _parse_bind_host(bind_host)
        url_host = f"[{clean_host}]" if is_ipv6 else (clean_host or bind_host)
        display_port = explicit_public_port if explicit_public_port is not None else web_channel.bound_port
        url = f"http://{url_host}:{web_channel.bound_port}"
        print(f"My Helper 本地网页对话已启动：{url}", flush=True)
        open_url = url
        if auth_store is not None:
            login_url = auth_store.build_login_url(f"http://127.0.0.1:{display_port}", ttl_seconds=ticket_ttl)
            open_url = login_url
            ttl_label = f"{ticket_ttl // 60} 分钟" if ticket_ttl % 60 == 0 else f"{ticket_ttl} 秒"
            print(f"[auth] {ttl_label}一次性登录链接（用后即失效）：{login_url}", file=sys.stderr, flush=True)
        print("按 Ctrl+C 停止服务（退出前会自动等待后台记忆沉淀完成）。", flush=True)
        if args.open and not args.no_open:
            webbrowser.open(open_url)
        await runtime.wait_until_shutdown()
    except KeyboardInterrupt:
        print("\n正在收尾并关闭服务…", flush=True)
    finally:
        await runtime.aclose(timeout=5.0)
    return 0


# 命令行启动入口：支持 --login-url 免启全应用即时出链，以及单循环全异步服务托管
def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = _build_arg_parser().parse_args(argv)
    ticket_ttl = (
        require_positive_int(args.ticket_ttl, "--ticket-ttl")
        if args.ticket_ttl is not None
        else DEFAULT_TICKET_TTL_SECONDS
    )

    if args.login_url:
        data_dir = args.data_dir if args.data_dir is not None else Path(os.getenv("MY_HELPER_DATA", "data"))
        pub_port = _resolve_public_port(args.public_port, fallback_port=args.port)
        assert pub_port is not None
        store = WebAuthStore(data_dir, ticket_ttl_seconds=ticket_ttl)
        print(store.build_login_url(f"http://127.0.0.1:{pub_port}", ttl_seconds=ticket_ttl), flush=True)
        return 0

    bind_host = "0.0.0.0" if (args.allow_remote and args.host == "127.0.0.1") else args.host
    _warn_if_non_loopback(bind_host)
    explicit_public_port = _resolve_public_port(args.public_port)
    return asyncio.run(
        _serve_async(
            args,
            bind_host=bind_host,
            ticket_ttl=ticket_ttl,
            explicit_public_port=explicit_public_port,
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
