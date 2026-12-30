"""Layer 3 全异步终端交互（REPL）入口：基于 AssistantRuntime 与 EventBus CLIChannel 提供持久化对话、一键向导与快捷命令。"""
from __future__ import annotations

import argparse
import asyncio
import getpass
import inspect
import json
import os
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TextIO

from personal_assistant.ai import (
    ModelInvoker,
    ModelsConfig,
    NoopModelClient,
)
from personal_assistant.assistant.app import AssistantApp, build_app
from personal_assistant.assistant.channels.cli import CLIChannel
from personal_assistant.assistant.commands import ToolsConfig
from personal_assistant.assistant.db import StateStore
from personal_assistant.assistant.runtime import AssistantRuntime
from personal_assistant.shared.primitives import REPO_ROOT, load_dotenv


# 处理终端本地快捷命令（/status、/memory、/search、/new、/refresh），不消耗模型 Token
async def _handle_repl_command(app: AssistantApp, text: str, chat_id: str = "cli") -> str | None:
    if text == "/status":
        return json.dumps(await app.status(), ensure_ascii=False, indent=2)
    if text == "/memory":
        return app.memory_overview()
    if text == "/new":
        await app.start_new_session(chat_id)
        return "已开启全新空白对话（历史聊天记录已保留，不会再带入当前上下文）。"
    if text == "/refresh":
        await app.reset_session_prompt(chat_id)
        return "已清空当前会话冻结的系统提示词，下一轮将重新加载最新规则与 MEMORY.md 索引。"
    if text.startswith("/search "):
        query = text.removeprefix("/search ").strip()
        return app.search(query) if query else "用法：/search <关键词>"
    return None


# 启动全异步交互式终端对话循环：将 CLIChannel 挂载至 AssistantRuntime 并通过 EventBus 收发回合
async def run_repl(
    app: AssistantApp | None = None,
    *,
    llm: ModelInvoker | None = None,
    chat_id: str = "cli",
    input_fn: Callable[[str], str | Awaitable[str]] | None = None,
    output_stream: TextIO | None = None,
    flush_on_exit: bool = True,
) -> None:
    owned = app is None
    active_app = app if app is not None else await build_app(llm=llm)

    # 读取单行终端用户输入：默认 stdin 经 asyncio.to_thread 卸载避免冻结事件循环，同时兼容同步与异步测试 input_fn
    async def _read_user_line(prompt: str) -> str:
        if input_fn is None:
            return await asyncio.to_thread(input, prompt)
        raw = input_fn(prompt)
        if inspect.isawaitable(raw):
            return str(await raw)
        return str(raw)

    existing = active_app.channels.get("cli")
    if isinstance(existing, CLIChannel):
        channel = existing
        registered_here = False
    else:
        channel = CLIChannel(app=active_app, chat_id=chat_id, output_stream=output_stream)
        registered_here = True
    runtime = AssistantRuntime(
        active_app,
        start_scheduler=False,
        start_watchman=False,
    )
    repl_entered = False
    try:
        if registered_here:
            runtime.register_channel(channel)
        await runtime.start(install_signals=False)
        repl_entered = True
        tool_names = ", ".join(active_app.tools.names)
        banner = f"My Helper REPL（可用工具：{tool_names}；命令：/status /memory /search /new /refresh；exit 退出）"
        if output_stream is not None:
            print(banner, file=output_stream, flush=True)
        else:
            print(banner, flush=True)

        while True:
            try:
                user_text = (await _read_user_line("\n你> ")).strip()
            except (EOFError, KeyboardInterrupt, asyncio.CancelledError):
                if output_stream is not None:
                    print(file=output_stream, flush=True)
                else:
                    print(flush=True)
                break
            if not user_text:
                continue
            if user_text.lower() in {"exit", "quit", "/quit"}:
                break
            cmd_reply = await _handle_repl_command(active_app, user_text, chat_id=chat_id)
            if cmd_reply is not None:
                reply_line = f"助手>\n{cmd_reply}"
                if output_stream is not None:
                    print(reply_line, file=output_stream, flush=True)
                else:
                    print(reply_line, flush=True)
                continue
            try:
                await channel.send_user_message(user_text)
            except KeyboardInterrupt:
                if output_stream is not None:
                    print("\n助手> 已中断本轮回复。", file=output_stream, flush=True)
                else:
                    print("\n助手> 已中断本轮回复。", flush=True)
            except Exception as error:  # noqa: BLE001
                err_line = f"\n助手> 本轮请求出错：{error}"
                if output_stream is not None:
                    print(err_line, file=output_stream, flush=True)
                else:
                    print(err_line, flush=True)
    finally:
        try:
            await runtime.aclose(close_app=False)
        finally:
            if registered_here:
                active_app.channels.unregister(channel.channel_id)
            try:
                # 无论 app 由外层 _run_chat_command 传入还是由本函数构建，REPL 正常退场均按配置冲刷短会话记忆沉淀
                if repl_entered and flush_on_exit and active_app.auto_consolidate:
                    await active_app.flush_consolidation(chat_id, timeout=5.0)
            finally:
                if owned:
                    await active_app.aclose()


# 零代码终端交互配置向导：只需选厂商编号并粘贴 API Key，自动生成 0600 权限的 models.dsl 与 models.json
def run_setup_wizard(
    config_dir: Path,
    *,
    project_root: Path = REPO_ROOT,
    input_fn: Callable[[str], str] = input,
    secret_fn: Callable[[str], str] = getpass.getpass,
    print_fn: Callable[[str], None] = print,
) -> ModelsConfig | None:
    cfg_dir = config_dir.resolve()
    tools_json = cfg_dir / "tools.json"
    tcfg = ToolsConfig.load(tools_json, project_root=project_root)
    try:
        presets = tcfg.model_presets()

        print_fn("=== My Helper 一键模型配置向导（零代码，10 秒配好）===")
        for idx, item in enumerate(presets, start=1):
            print_fn(f"  {idx}. {item['label']}（默认模型：{item['default_model']}）")
        custom_idx = len(presets) + 1
        print_fn(f"  {custom_idx}. 自定义 OpenAI 兼容接口（手动填写网址与模型名）")

        raw_choice = input_fn(f"请选择编号 [1-{custom_idx}]（直接回车默认选 1）：").strip() or "1"
        try:
            choice = int(raw_choice)
        except ValueError as error:
            raise ValueError(f"请输入 1 到 {custom_idx} 之间的数字。") from error
        if not (1 <= choice <= custom_idx):
            raise ValueError(f"请输入 1 到 {custom_idx} 之间的数字。")

        if choice == custom_idx:
            name = input_fn("给这个模型起个简短名字（如 my_model）：").strip() or "custom"
            base_url = input_fn("接口地址（例如 https://api.deepseek.com/v1）：").strip()
            model = input_fn("模型名称（例如 deepseek-chat）：").strip()
            api_key = secret_fn("API Key（输入不回显，自动本地加密权限保存）：").strip()
            saved = tcfg.save_model_setup(
                cfg_dir, preset="custom", name=name, base_url=base_url, model=model, api_key=api_key
            )
        else:
            picked = presets[choice - 1]
            api_key = ""
            if picked["needs_key"]:
                api_key = secret_fn(f"请粘贴 {picked['label']} 的 API Key（输入不回显）：").strip()
                if not api_key:
                    raise ValueError("API Key 不能为空。")
            model = input_fn(f"模型名（直接回车使用默认 {picked['default_model']}）：").strip()
            saved = tcfg.save_model_setup(
                cfg_dir,
                preset=str(picked["id"]),
                api_key=api_key,
                model=model,
            )

        print_fn(
            f"\n配置已自动生成：{cfg_dir / 'models.dsl'} 与 {cfg_dir / 'models.json'}"
            "（权限 0600，已由 .gitignore 与沙箱自动保护）"
        )
        print_fn(json.dumps(saved.redacted_dict(), ensure_ascii=False, indent=2))
        print_fn("现在可以直接运行 `uv run python -m personal_assistant chat` 开始对话！")
        return saved
    finally:
        asyncio.run(tcfg.plugin_manager.terminate_all())


# 异步执行终端 chat 子命令并在退出或异常路径确定性关闭 AssistantApp
async def _run_chat_command(args: argparse.Namespace, cfg_dir: Path) -> None:
    app = await build_app(
        data_root=Path(args.data) if args.data else None,
        config_root=cfg_dir,
        model_name=args.model,
        consolidator_model=args.consolidator_model,
    )
    try:
        if isinstance(app.llm, NoopModelClient):
            print("提示：当前尚未配置大模型。运行 `uv run python -m personal_assistant setup` 可 10 秒零代码一键配置。")
        await run_repl(app)
    finally:
        await app.aclose()


# 待核对的原始对话只允许本机显式查看，不经模型、消息总线或外部通道
async def _review_memory(args: argparse.Namespace) -> None:
    root = Path(args.data or os.getenv("MY_HELPER_DATA", "data"))
    path = root / "state/chat_history.sqlite3"
    if not path.is_file():
        raise SystemExit("未找到本机对话数据库，请检查 --data。")
    state = await StateStore.open(path)
    try:
        if args.show is not None:
            rows = await state.memory_failed_messages(review_id=args.show)
            if not rows:
                raise SystemExit("未找到该待核对批次。")
            result = [{k: row[k] for k in ("id", "role", "created_at", "content")} for row in rows]
        elif args.resolve is not None:
            if not await state.resolve_memory_review(args.resolve):
                raise SystemExit("未找到该待核对批次。")
            print("已移除待核对标记，原始对话和记忆未改动。")
            return
        else:
            result = await state.memory_reviews()
        print(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        await state.close()


# 命令行总入口：加载 .env 并解析子命令（支持 setup 一键向导、chat 异步对话与 compile-config 编译）
def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(prog="my-helper")
    parser.add_argument("--data", default=None, help="数据目录路径（默认读取 MY_HELPER_DATA 或 data）")
    parser.add_argument("--config", default=None, help="配置目录路径（默认读取 MY_HELPER_CONFIG 或 config）")
    parser.add_argument("--model", default=None, help="指定 models.dsl / models.json 中定义的模型档案名称")
    parser.add_argument("--consolidator-model", default=None, help="指定后台记忆沉淀专用模型档案名称")
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("chat", help="在终端运行纯异步 EventBus 对话循环")
    subparsers.add_parser("setup", help="10 秒零代码交互式向导：选厂商 + 贴密钥，自动生成模型配置")
    subparsers.add_parser("compile-config", help="将 config/models.dsl 编译为 0600 权限的标准 config/models.json")
    review = subparsers.add_parser("memory-review", help="列出自动整理失败、需要人工核对的批次")
    actions = review.add_mutually_exclusive_group()
    actions.add_argument("--show", type=int, metavar="FIRST_ID", help="查看指定批次的原始对话")
    actions.add_argument("--resolve", type=int, metavar="FIRST_ID", help="确认已人工处理，仅清除待办")
    args = parser.parse_args(argv)
    if args.command == "memory-review":
        asyncio.run(_review_memory(args))
        return
    cfg_dir = (Path(args.config) if args.config else Path(os.getenv("MY_HELPER_CONFIG", "config"))).resolve()
    if args.command == "setup":
        run_setup_wizard(cfg_dir, project_root=cfg_dir.parent if (cfg_dir / "tools.json").is_file() else REPO_ROOT)
        return
    if args.command == "compile-config":
        tools_json = cfg_dir / "tools.json"
        tcfg = ToolsConfig.load(tools_json, project_root=cfg_dir.parent)
        try:
            compiled = tcfg.load_models_config(cfg_dir, write_json=True)
            if compiled is None:
                print(
                    f"未在 {cfg_dir} 下找到 models.dsl 或 models.json"
                    "（运行 `uv run python -m personal_assistant setup` 可 10 秒自动生成）。"
                )
                return
            print(f"已编译并写入：{cfg_dir / 'models.json'}（权限 0600，已由 .gitignore 保护）")
            print(json.dumps(compiled.redacted_dict(), ensure_ascii=False, indent=2))
            return
        finally:
            asyncio.run(tcfg.plugin_manager.terminate_all())
    if args.command in (None, "chat"):
        asyncio.run(_run_chat_command(args, cfg_dir))
