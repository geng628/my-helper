"""Layer 3 Telegram 斜杠命令分发与状态/用量摘要格式化辅助模块。"""
from __future__ import annotations

import math
import re
from collections.abc import Awaitable, Callable
from datetime import date

from personal_assistant.assistant.app import AssistantApp
from personal_assistant.assistant.channels.telegram_config import TelegramStoredConfig
from personal_assistant.assistant.events import (
    EventBus,
    StateChanged,
    TurnAbortRequested,
)
from personal_assistant.assistant.scheduler import format_jobs_list

_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}", re.ASCII)
_MAX_WATCH_VIEW_CHARS = 8000

TELEGRAM_HELP_TEXT = (
    "可用命令：\n"
    "/help - 查看命令说明\n"
    "/stop - 立即中止当前正在生成的回复并清空排队消息\n"
    "/brief [on [时间] [主题] | off] - 查看、开启或关闭个性化早报\n"
    "/status - 查看当前模型、记忆、定时任务、值班与缓存状态\n"
    "/jobs [all | cancel <job_id>] - 查看或取消当前会话的定时任务\n"
    "/inbox - 查看值班员整理的待看列表（inbox.md）\n"
    "/watch（或 /watches） - 查看当前嘱托清单（WATCH.md）\n"
    "/log [YYYY-MM-DD] - 查看今日或指定日期的值班决策流水\n"
    "/gmail [check | on | list | off] - 自检与重要未读邮件提醒\n"
    "/model [名称] - 查看或热切换已配置模型\n"
    "/memory - 查看 MEMORY.md 索引、规则与最近备忘\n"
    "/new - 开启全新空白对话（不带入历史上下文，旧记录仍保留可检索）\n"
    "/refresh - 刷新系统提示词并重置压缩降级状态（保留当前上下文）"
)

__all__ = [
    "TELEGRAM_HELP_TEXT",
    "dispatch_telegram_slash_command",
    "format_rate_pct",
    "format_telegram_status",
    "format_usage_brief",
    "handle_telegram_jobs_command",
    "handle_telegram_model_command",
    "handle_telegram_watch_view_command",
]


# 格式化有限比率为一位小数百分比（拒绝布尔值、非数值与 NaN/Inf，非法值统一回退 N/A）
def format_rate_pct(rate: object) -> str:
    if isinstance(rate, (int, float)) and not isinstance(rate, bool):
        val = float(rate)
        if math.isfinite(val):
            return f"{val * 100:.1f}%"
    return "N/A"


# 格式化单段持久化用量摘要（轮数、总 Token 与服务端缓存命中率）
def format_usage_brief(summary: object) -> str:
    if not isinstance(summary, dict):
        return "0 轮（0 tok，缓存 N/A）"
    raw_turns = summary.get("turns")
    turns = raw_turns if isinstance(raw_turns, int) and not isinstance(raw_turns, bool) else 0
    raw_total = summary.get("total_tokens")
    total_tok = raw_total if isinstance(raw_total, int) and not isinstance(raw_total, bool) else 0
    hit_str = format_rate_pct(summary.get("cache_hit_rate"))
    return f"{turns} 轮（{total_tok:,} tok，缓存 {hit_str}）"


# 格式化 /status 命令返回的精简中文状态摘要（与 CacheMonitor.summary 与持久化 usage 字段严格对齐）
async def format_telegram_status(
    app: AssistantApp,
    cfg: TelegramStoredConfig,
    *,
    redact: Callable[[str], str],
) -> str:
    st = await app.status()
    cache = st.get("cache") if isinstance(st.get("cache"), dict) else {}
    hit_str = format_rate_pct(cache.get("server_cache_hit_rate"))
    chat_jobs = len(app.schedule_store.list_jobs(chat_id=cfg.chat_id, active_only=True))
    watch = st.get("watch") if isinstance(st.get("watch"), dict) else {}
    if "error" in watch:
        safe_watch_err = redact(str(watch["error"]))
        watch_line = f"值班状态异常：{safe_watch_err}"
    else:
        last_rev = str(watch.get("last_daily_review_date") or "").strip()
        rev_suffix = f"｜最近复盘 {last_rev}" if last_rev else ""
        watch_line = (
            f"值班：未消费事件 {watch.get('unconsumed_events', 0)} 条"
            f"｜今日唤醒 {watch.get('today_wakes', 0)} 次{rev_suffix}"
        )
    usage = st.get("usage") if isinstance(st.get("usage"), dict) else {}
    all_time = usage.get("all_time") if isinstance(usage.get("all_time"), dict) else {}
    raw_all_turns = all_time.get("turns")
    all_turns = raw_all_turns if isinstance(raw_all_turns, int) and not isinstance(raw_all_turns, bool) else 0
    if all_turns > 0:
        usage_line = (
            f"持久化用量：今日 {format_usage_brief(usage.get('today'))}"
            f"｜累计 {format_usage_brief(all_time)}"
        )
    else:
        usage_line = "持久化用量：暂无记录"
    return (
        f"状态：运行中（会话 {cfg.chat_id}）\n"
        f"模型已配置：{'是' if st.get('llm_configured') else '否'}\n"
        f"消息总数：{st.get('messages', 0)}｜记忆文件数：{st.get('memory_files', 0)}｜生效定时任务：{chat_jobs}\n"
        f"{watch_line}\n"
        f"服务端 KV 命中率：{hit_str}｜检索引擎：{st.get('retriever', '-')}\n"
        f"{usage_line}"
    )


# 处理 /jobs、/jobs all 与 /jobs cancel <job_id> 命令（严格限定当前授权会话并广播状态失效）
async def handle_telegram_jobs_command(
    app: AssistantApp,
    bus: EventBus | None,
    cfg: TelegramStoredConfig,
    arg: str,
    *,
    redact: Callable[[str], str],
) -> str:
    clean_arg = arg.strip()
    if not clean_arg:
        jobs = app.schedule_store.list_jobs(chat_id=cfg.chat_id, active_only=True)
        body = format_jobs_list(jobs, include_inactive=False)
        if jobs:
            return f"{body}\n\n取消用法：/jobs cancel <job_id>｜查看全部：/jobs all"
        return body
    tokens = clean_arg.split()
    sub = tokens[0].lower()
    if sub == "all" and len(tokens) == 1:
        jobs = app.schedule_store.list_jobs(chat_id=cfg.chat_id, active_only=False)
        return format_jobs_list(jobs, include_inactive=True)
    if sub == "cancel" and len(tokens) == 2:
        try:
            cancelled = app.schedule_store.cancel_job(tokens[1], chat_id=cfg.chat_id)
        except Exception as exc:  # noqa: BLE001
            safe_err = redact(str(exc))
            return f"取消定时任务失败：{safe_err}"
        if bus is not None and not bus.closed:
            await bus.publish(
                StateChanged(
                    scope="jobs",
                    chat_id=cfg.chat_id,
                    detail=f"cancel:{cancelled.job_id}",
                )
            )
        return f"已取消定时任务 `{cancelled.job_id}`（原内容：{cancelled.payload}）。"
    return "用法：/jobs [all | cancel <job_id>]"


# 处理 /inbox、/watch（/watches）与 /log [YYYY-MM-DD] 值班透明查看命令（有界截断防 429，报错统一脱敏）
def handle_telegram_watch_view_command(
    app: AssistantApp,
    cmd: str,
    arg: str,
    *,
    redact: Callable[[str], str],
) -> str:
    try:
        if cmd == "/inbox":
            body = app.watch_store.read_inbox().strip()
            if not body:
                return "当前待看列表（inbox.md）为空。"
            if len(body) > _MAX_WATCH_VIEW_CHARS:
                return (
                    "（待看列表较长，仅展示最近部分；完整内容见 data/workspace/watch/inbox.md）\n\n"
                    + body[-_MAX_WATCH_VIEW_CHARS:]
                )
            return body
        if cmd in {"/watch", "/watches"}:
            body = app.watch_store.read_watch_instructions().strip()
            if not body:
                return "当前嘱托清单（WATCH.md）为空。"
            if len(body) > _MAX_WATCH_VIEW_CHARS:
                return (
                    body[:_MAX_WATCH_VIEW_CHARS]
                    + "\n\n（嘱托清单较长已截断；完整内容见 data/workspace/watch/WATCH.md）"
                )
            return body
        clean_arg = arg.strip()
        if not clean_arg:
            target_day = app.watch_store.now().date()
        else:
            if not _ISO_DATE_RE.fullmatch(clean_arg):
                return "用法：/log [YYYY-MM-DD]（例如：/log 2026-12-05）"
            try:
                target_day = date.fromisoformat(clean_arg)
            except ValueError:
                return f"日期无效：{clean_arg!r}，请使用 YYYY-MM-DD 格式。"
        body = app.watch_store.read_day_log(target_day).strip()
        if not body:
            return f"{target_day.isoformat()} 暂无值班流水记录。"
        if len(body) > _MAX_WATCH_VIEW_CHARS:
            return (
                f"（{target_day.isoformat()} 日志较长，仅展示最近部分；"
                f"完整内容见 data/workspace/watch/log/{target_day.isoformat()}.md）\n\n"
                + body[-_MAX_WATCH_VIEW_CHARS:]
            )
        return body
    except Exception as exc:  # noqa: BLE001
        safe_err = redact(f"{type(exc).__name__}: {exc}")
        return f"读取值班文件失败：{safe_err}"


# 处理 /model 与 /model <name> 命令：无参列出模型，有参先校验配置存在再执行热切换并广播模型失效
async def handle_telegram_model_command(
    app: AssistantApp,
    bus: EventBus | None,
    arg: str,
    *,
    redact: Callable[[str], str],
) -> str:
    overview = app.models_overview()
    configured = overview.get("configured")
    if not isinstance(configured, dict):
        return "当前尚未配置 config/models.dsl。"
    models = configured.get("models")
    names = sorted(models.keys()) if isinstance(models, dict) else []
    if not arg:
        default_name = str(configured.get("default") or "")
        lines = [f"当前默认模型：{default_name or '（未设置）'}"]
        if names:
            lines.append("已配置模型：" + "、".join(names))
        lines.append("切换用法：/model <模型名>")
        return "\n".join(lines)
    if arg not in names:
        available = "、".join(names) or "（无）"
        return f"切换模型失败：未找到模型 {arg!r}，当前可选：{available}"
    try:
        app.reload_llm(model_name=arg)
    except Exception as exc:  # noqa: BLE001
        safe_err = redact(str(exc))
        return f"切换模型失败：{safe_err}"
    if bus is not None and not bus.closed:
        await bus.publish(StateChanged(scope="models", detail=arg))
    return f"已热切换当前模型为：{arg}"


# 分发单条已授权用户的斜杠命令（/stop 经 EventBus 发布 TurnAbortRequested 绝不绕过总线）
async def dispatch_telegram_slash_command(
    app: AssistantApp,
    bus: EventBus | None,
    cfg: TelegramStoredConfig,
    text: str,
    *,
    redact: Callable[[str], str],
    cancel_inbound_tasks: Callable[[], int],
    cancel_and_wait_inbound_tasks: Callable[[], Awaitable[int]],
) -> str:
    parts = text.strip().split(maxsplit=1)
    cmd_raw = parts[0].split("@", 1)[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""
    if cmd_raw in {"/start", "/help"}:
        return TELEGRAM_HELP_TEXT
    if cmd_raw == "/stop":
        cancelled_dl = cancel_inbound_tasks()
        was_busy = app.is_session_busy(cfg.chat_id) or cancelled_dl > 0
        if bus is not None and not bus.closed:
            await bus.publish(
                TurnAbortRequested(
                    chat_id=cfg.chat_id,
                    reason="用户在 Telegram 发送了 /stop",
                    clear_pending=True,
                )
            )
        if was_busy:
            return "已发送停止信号，正在中止当前生成。"
        return "当前没有正在进行的回复。"
    if cmd_raw == "/status":
        return await format_telegram_status(app, cfg, redact=redact)
    if cmd_raw == "/brief":
        return await app.brief_command(cfg.chat_id, arg)
    if cmd_raw == "/jobs":
        return await handle_telegram_jobs_command(app, bus, cfg, arg, redact=redact)
    if cmd_raw in {"/inbox", "/watch", "/watches", "/log"}:
        return handle_telegram_watch_view_command(app, cmd_raw, arg, redact=redact)
    if cmd_raw == "/gmail":
        if cfg.allowed_chat_id.startswith("-"):
            return "Gmail 仅支持私聊。"
        return await app.gmail.command(cfg.chat_id, arg)
    if cmd_raw == "/model":
        return await handle_telegram_model_command(app, bus, arg, redact=redact)
    if cmd_raw == "/memory":
        return app.memory_overview()
    if cmd_raw == "/new":
        await cancel_and_wait_inbound_tasks()
        await app.start_new_session(cfg.chat_id)
        return "已开启全新空白对话（历史聊天记录已保留，不会再带入当前上下文）。"
    if cmd_raw == "/refresh":
        await app.reset_session_prompt(cfg.chat_id)
        return "已刷新系统提示词并重置压缩状态。"
    return f"未知命令：{cmd_raw}\n\n{TELEGRAM_HELP_TEXT}"
