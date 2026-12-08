"""可一键复现、口径透明的系统量化基准评测模块：覆盖检索扩展性与准确率消融、单线程异步微内核压测、Telegram 排版微基准与 KV Cache 前缀冻结消融。"""
from __future__ import annotations

import asyncio
import contextlib
import errno
import json
import os
import platform
import random
import re
import resource
import shlex
import subprocess
import sys
import tempfile
import threading
import time
import tracemalloc
import uuid
from collections.abc import AsyncIterator, Mapping, Sequence
from datetime import UTC, date, datetime
from html.parser import HTMLParser
from pathlib import Path
from statistics import mean
from time import perf_counter

import httpx

from evals.common import (
    current_git_commit,
    load_cases,
    resolve_eval_tools_config,
)
from evals.search_eval import evaluate_search
from personal_assistant.agent.plugins import PluginManager, RetrieverProtocol
from personal_assistant.ai import (
    ApiProviderRegistry,
    AssistantMessage,
    AssistantMessageEvent,
    Context,
    LLMNotConfigured,
    ModelClient,
    ModelInvoker,
    ModelProfile,
    NoopModelClient,
    OpenAICompletionsProvider,
    StreamOptions,
    TokenUsage,
    unwrap_invoker,
)
from personal_assistant.ai.providers import AsyncProviderHttpClient
from personal_assistant.assistant.app import AssistantApp
from personal_assistant.assistant.channels import ChannelCapabilities, ChannelRegistry
from personal_assistant.assistant.channels.telegram_format import (
    TELEGRAM_ALLOWED_TAGS,
    TELEGRAM_MAX_MESSAGE_LEN,
    format_turn_usage_footer,
    render_telegram_html_chunks,
    utf16_len,
)
from personal_assistant.assistant.commands import ToolsConfig
from personal_assistant.assistant.events import (
    BaseEvent,
    EventBus,
    InboundMessage,
    OutboundMessage,
    StreamDelta,
    TurnAbortRequested,
)
from personal_assistant.assistant.mailbox import TurnAbortedError
from personal_assistant.assistant.memory import LinearRetriever, MemoryStore
from personal_assistant.assistant.runtime import AssistantRuntime
from personal_assistant.shared.primitives import REPO_ROOT, require_positive_int
from plugins.fts5_retriever import FTS5Retriever
from plugins.tools.shell_tools import SandboxProcessManager, stop_task

DEFAULT_BENCH_SCALES: tuple[int, ...] = (100, 500, 2000, 5000)
DEFAULT_BENCH_CONCURRENCIES: tuple[int, ...] = (1, 10, 32)
DEFAULT_BENCH_QUERIES = 50
DEFAULT_CANCEL_RUNS = 20
DEFAULT_SUBPROCESS_CANCEL_RUNS = 10
DEFAULT_FORMATTER_ITERATIONS = 500
DEFAULT_KV_TURNS = 8
DEFAULT_CACHE_HIT_PRICE_RATIO = 0.1

_SYNTHETIC_REF_DAY = date(2026, 11, 20)
_BENCH_TOKEN_RE = re.compile(r"\[BENCH_TOKEN:([A-Za-z0-9_-]+)\]")
_PIDS_LINE_RE = re.compile(r"PIDS:(\d+):(\d+)")
_LANG_CLASS_RE = re.compile(r"^language-[A-Za-z0-9_+#.-]+$", re.ASCII)
_SAFE_HREF_PREFIXES: tuple[str, ...] = ("http://", "https://", "tg://", "mailto:")

# 固定双语语料词池：使合成笔记在长度与词频分布上贴近真实个人助手记忆库，避免空查或极端低噪假快
_CORPUS_DOMAINS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "分布式架构",
        "Distributed Architecture",
        (
            "SQLite WAL 模式在单连接异步写入下保持低锁竞争与高吞吐。",
            "EventBus 采用单线程事件循环广播并由中心 SecretRedactor 脱敏。",
            "SessionMailbox 保证同会话 FIFO 串行、跨会话高并发且支持精准取消。",
            "AsyncIO event loop heartbeat monitors scheduling latency under bursty IO.",
        ),
    ),
    (
        "运维与安全",
        "Operations & Security",
        (
            "沙箱命令通过 POSIX start_new_session 进程组隔离并按 PGID 彻底回收。",
            "DNS Pinning 与私网段拦截共同阻断 SSRF 内网探测和云元数据访问。",
            "FilesPolicy 强制 write_root=data/workspace 并拦截敏感段和越权软链接。",
            "Credential files are stored with 0600 permissions inside data/config directory.",
        ),
    ),
    (
        "产品与工程纪律",
        "Engineering Discipline",
        (
            "所有检索和提示词改动必须留存改前基线并在同口径下全量回归。",
            "系统提示词动静分离：日期放入用户消息信封，静态指令与目录索引冻结保活。",
            "后台记忆沉淀与上下文压缩彻底解耦，避免单点失败连坐另一条流水线。",
            "Benchmark reproducibility requires fixed random seeds and explicit methodology notes.",
        ),
    ),
    (
        "读书与研究笔记",
        "Reading & Research Notes",
        (
            "DDIA 讨论快照隔离、写偏斜以及顺序追加日志对存储引擎的深远影响。",
            "LongMemEval 与 LoCoMo 分别考察跨会话知识更新、时间推理与长程回忆。",
            "BM25 相关性排序通过词频饱和与逆文档频率有效抑制高频停用词干扰。",
            "Prefix KV caching reduces prefill compute when prompt prefixes stay byte-identical.",
        ),
    ),
    (
        "日常项目排期",
        "Project Milestones",
        (
            "每周五下午完成回归体检并检查覆盖率阈值与离线检索通过率。",
            "客户端流式输出按 UTF-16 码元切块，避免超长表格或 emoji 破坏 HTML 结构。",
            "定时调度器在主会话繁忙时礼貌让位，空闲后立即唤醒补发提醒。",
            "Release checklist verifies clean git diff, dependency hygiene, and privacy scan.",
        ),
    ),
)

# 基准 C 确定性 8 轮个人助手多轮纯问答脚本（问题 + 每轮程序侧注入的新事实）
_KV_ABLATION_SCRIPT: tuple[tuple[str, str], ...] = (
    (
        "我们在规划下周的个人助手版本发布，请用三句话总结为什么单线程异步事件循环适合 I/O 密集型本地助手。",
        "项目排期：v2.4 发布窗口定在 2026-11-28 晚 20:00，由主干 rebase 合并。",
    ),
    (
        "承接刚才的讨论，如果同时接入 Web 控制台、Telegram 机器人和定时调度器，跨通道会话隔离最需要注意什么？请简明回答三点。",
        "通道配置：Telegram 生产环境开启 HTML 富文本分块与单轮缓存脚注显示。",
    ),
    (
        "在实际使用中，用户可能在中途点击取消或输入 /new 开启新对话，请简要说明取消链路为什么不能残留半截脏消息入库。",
        "稳定性要求：/new 必须先中止并等待在途回合退场，再推进会话压缩游标。",
    ),
    (
        "结合上面提到的取消与持久化机制，SQLite 开启 WAL 模式和单连接串行写入能帮我们规避哪些常见并发问题？请简要说明。",
        "存储策略：状态库 chat_history.sqlite3 保持单连接 WAL 与 BEGIN IMMEDIATE 事务。",
    ),
    (
        "接下来聊聊检索子系统：当本地 Markdown 笔记增长到数千篇时，线性全表扫描为什么会遇到延迟瓶颈？请给三点分析。",
        "检索基线：SQLite FTS5 + BM25 插件使用文件指纹 (mtime_ns, size, ino) 做增量刷新。",
    ),
    (
        "针对刚才的 FTS5 增量同步设计，如何确保它既不拖慢主事件循环，又不会发生多线程同时写同一内存连接？",
        "异步卸载规范：FTS5 重索引通过 asyncio.Lock + 单在途 Future 串行卸载到工作线程。",
    ),
    (
        "回到多轮长对话成本优化：请结合前面所有轮次的上下文，简要解释为什么把动态事实写入独立 facts.md 比反复改写系统提示词更省 Token。",
        "成本观测：CacheMonitor 区分 cold_start、append 与 system/tools/message 前缀断档。",
    ),
    (
        "最后帮我把前面七轮讨论浓缩成一份 4 条要点的架构复盘清单，每条不超过 30 字。",
        "复盘结论：系统量化基准统一收口至 evals/system_bench.py 并绑定 git_commit。",
    ),
)

# 基准 B.3 Telegram HTML 渲染微基准复杂综合样本（标题 + 样式 + 嵌套列表 + 代码块 + 5 行含链接表格 + emoji）
_TELEGRAM_BENCH_MARKDOWN = (
    "# 🚀 My Helper v2 系统基准测试日报\n\n"
    "本次回归覆盖 **单线程异步微内核**、*SQLite FTS5 检索*、~~旧版线性扫描~~ 与 `UTF-16` 安全分块。\n\n"
    "## 📊 核心检查清单\n"
    "- [x] **事件驱动微内核**：零业务线程锁，支持 `TurnAbortRequested` 毫秒级打断\n"
    "  - 子项 1：验证 `AssistantRuntime` + `SessionMailboxManager` 跨会话零串话\n"
    "  - 子项 2：校验 `aiosqlite` WAL 模式下 0 条脏消息落库 ✅\n"
    "- [x] **记忆检索与缓存**：\n"
    "  1. 对比 `linear` 与 `fts5_bm25` 在 100→5000 篇笔记下的 P95 加速比\n"
    "  2. 对比 `unfrozen_prefix` 与 `frozen_prefix` 的真实服务端 KV Cache 命中率\n\n"
    "## 🧪 关键代码片段\n"
    "```python\n"
    "async def check_bounds(lhs: int, rhs: int) -> bool:\n"
    "    # 包含 HTML 特殊字符 < > & 与引号，验证转义与闭合\n"
    "    return lhs < rhs and (lhs & rhs) >= 0 and 'ok' != \"<bad>\"\n"
    "```\n\n"
    "## 📌 5 行对比结果（GitHub 表格含超链接）\n"
    "| 指标项 | 基线方案 | 当前方案 | 关键收益 | 源码入口 |\n"
    "| --- | --- | --- | --- | --- |\n"
    "| 记忆检索 | `linear` 扫描 | `fts5_bm25` | P95 显著加速 | [fts5_retriever.py](https://example.com/repo/plugins/fts5_retriever.py) |\n"
    "| 流式取消 | 等待超时 | `Task.cancel()` | 毫秒级收口 | [mailbox.py](https://example.com/repo/personal_assistant/assistant/mailbox.py) |\n"
    "| 进程回收 | 单进程 kill | POSIX `killpg` | 0 孤儿残留 | [shell_tools.py](https://example.com/repo/plugins/tools/shell_tools.py) |\n"
    "| 前缀缓存 | 每轮刷新索引 | 冻结 + `facts.md` | 0 前缀断档 | [context.py](https://example.com/repo/personal_assistant/assistant/context.py) |\n"
    "| 富文本排版 | 纯文本截断 | HTML 块装箱 | 严格合法 UTF-16 | [telegram_format.py](https://example.com/repo/personal_assistant/assistant/channels/telegram_format.py) |\n\n"
    "> 🔍 备注：含代理对与组合 emoji（🇨🇳 \U0001f468\u200d\U0001f4bb ⚡）用于验证 UTF-16 码元计数与安全分块边界。\n"
)


# 收集脱敏的运行环境元信息（仅含 Python/OS/架构/CPU，绝不泄漏宿主机用户名或个人路径）
def collect_environment_info() -> dict[str, object]:
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
    }


# 计算非空样本序列的线性插值百分位数（保留 3 位小数）
def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    pos = (len(ordered) - 1) * (pct / 100.0)
    low = int(pos)
    high = min(len(ordered) - 1, low + 1)
    frac = pos - low
    return round(ordered[low] + (ordered[high] - ordered[low]) * frac, 3)


# 汇总一组毫秒耗时样本的计数、均值与核心分位数
def _latency_stats(samples_ms: Sequence[float]) -> dict[str, float | int]:
    if not samples_ms:
        return {
            "count": 0,
            "min_ms": 0.0,
            "mean_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "max_ms": 0.0,
        }
    vals = [float(v) for v in samples_ms]
    return {
        "count": len(vals),
        "min_ms": round(min(vals), 3),
        "mean_ms": round(mean(vals), 3),
        "p50_ms": _percentile(vals, 50.0),
        "p95_ms": _percentile(vals, 95.0),
        "p99_ms": _percentile(vals, 99.0),
        "max_ms": round(max(vals), 3),
    }


# 读取当前进程常驻内存 RSS（MiB）：Linux 优先读 /proc/self/status，其余 POSIX 走 ps，最后兜底 ru_maxrss
def _current_rss_mib() -> float:
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        try:
            for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        return round(int(parts[1]) / 1024.0, 3)
        except OSError:
            pass
    try:
        proc = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(os.getpid())],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        raw = proc.stdout.strip()
        if raw.isdigit():
            return round(int(raw) / 1024.0, 3)
    except (OSError, subprocess.SubprocessError):
        pass
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(usage / (1024.0 * 1024.0), 3)
    return round(usage / 1024.0, 3)


# 安全关闭检索后端可能持有的内存 SQLite 连接
def _close_retriever(retriever: RetrieverProtocol | None) -> None:
    close_fn = getattr(retriever, "close", None)
    if callable(close_fn):
        close_fn()


# 按项目配置构造全新隔离的 fts5_bm25 检索器实例（无配置时回退默认参数 FTS5Retriever）
def _build_fresh_fts5_retriever(tools_config: ToolsConfig | None) -> RetrieverProtocol:
    if tools_config is not None:
        built = tools_config.build_retriever(override_name="fts5_bm25")
        if built is not None:
            return built
    return FTS5Retriever()


# 提炼 evaluate_search 报告的核心对照指标，供仓内与 LoCoMo 对比共用
def _compact_search_summary(report: Mapping[str, object]) -> dict[str, object]:
    summary_raw = report.get("summary")
    summary = summary_raw if isinstance(summary_raw, Mapping) else {}
    return {
        "total_cases": summary.get("total_cases"),
        "answerable_cases": summary.get("answerable_cases"),
        "negative_cases": summary.get("negative_cases"),
        "passed_cases": summary.get("passed_cases"),
        "failed_cases": summary.get("failed_cases"),
        "pass_rate": summary.get("pass_rate"),
        "mean_source_recall": summary.get("mean_source_recall"),
        "mean_mrr": summary.get("mean_mrr"),
        "mean_quote_coverage": summary.get("mean_quote_coverage"),
        "negative_clean_rate": summary.get("negative_clean_rate"),
        "mean_latency_ms": summary.get("mean_latency_ms"),
        "by_category": summary.get("by_category"),
    }


# 计算两个可选浮点指标的差值（fts5 - linear），任一缺失返回 None
def _opt_diff(a: object, b: object, digits: int = 4) -> float | None:
    if isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b, (int, float)) and not isinstance(b, bool):
        return round(float(a) - float(b), digits)
    return None


# 在指定检索评测集上同口径对比 linear 与 fts5_bm25 的准确率、Recall、MRR、负例干净度与均值延迟
def _compare_retrievers_on_dataset(
    data_dir: Path,
    cases_path: Path,
    *,
    tools_config: ToolsConfig | None,
    root: str = "data/memory",
    limit: int = 5,
) -> dict[str, object]:
    cases = load_cases(cases_path)
    linear_mem = MemoryStore(data_dir, create_dirs=False, retriever=LinearRetriever())
    corpus_files = linear_mem.count_files()
    linear_report = evaluate_search(linear_mem, cases, root=root, limit=limit)

    fts5_ret = _build_fresh_fts5_retriever(tools_config)
    try:
        fts5_mem = MemoryStore(data_dir, create_dirs=False, retriever=fts5_ret)
        fts5_report = evaluate_search(fts5_mem, cases, root=root, limit=limit)
    finally:
        _close_retriever(fts5_ret)

    lin_sum = _compact_search_summary(linear_report)
    fts_sum = _compact_search_summary(fts5_report)
    return {
        "available": True,
        "corpus_files": corpus_files,
        "total_cases": len(cases),
        "limit": limit,
        "linear": lin_sum,
        "fts5_bm25": fts_sum,
        "delta_fts5_minus_linear": {
            "pass_rate": _opt_diff(fts_sum.get("pass_rate"), lin_sum.get("pass_rate")),
            "mean_source_recall": _opt_diff(fts_sum.get("mean_source_recall"), lin_sum.get("mean_source_recall")),
            "mean_mrr": _opt_diff(fts_sum.get("mean_mrr"), lin_sum.get("mean_mrr")),
            "mean_quote_coverage": _opt_diff(fts_sum.get("mean_quote_coverage"), lin_sum.get("mean_quote_coverage")),
            "negative_clean_rate": _opt_diff(fts_sum.get("negative_clean_rate"), lin_sum.get("negative_clean_rate")),
            "mean_latency_ms": _opt_diff(fts_sum.get("mean_latency_ms"), lin_sum.get("mean_latency_ms"), digits=3),
        },
    }


# 以固定随机种子生成贴近真实个人助手的双语中英文 Markdown 笔记语料，并返回确定性查询集 (query, expected_display_path)
def _generate_synthetic_corpus(
    memory_dir: Path,
    *,
    num_docs: int,
    num_queries: int,
    seed: int,
) -> tuple[list[tuple[str, str]], float, float]:
    memory_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    chosen_indices: list[int] = (
        rng.sample(range(num_docs), num_queries)
        if num_queries <= num_docs
        else [rng.randrange(num_docs) for _ in range(num_queries)]
    )
    target_map: dict[int, list[tuple[str, str, str]]] = {}
    query_specs: list[tuple[str, str]] = []

    topics_cn = ("网关服务", "同步引擎", "排班调度", "读书摘录", "模型配置", "前端面板", "审计策略", "缓存治理")
    topics_en = ("Gateway", "SyncEngine", "Scheduler", "Digest", "ModelSpec", "ConsoleUI", "AuditRule", "CacheGuard")

    for q_idx, doc_idx in enumerate(chosen_indices):
        codename = f"Astra{seed}Q{q_idx:04d}"
        port = 12000 + q_idx * 7
        t_cn = topics_cn[q_idx % len(topics_cn)]
        t_en = topics_en[q_idx % len(topics_en)]
        fact_line = (
            f"- [2026-11-{(q_idx % 20) + 1:02d}] {t_cn}（{t_en}）核心节点代号 {codename}，"
            f"监听端口 {port}，使用 SQLite WAL 与异步邮箱持久化状态。[until: 2026-12-31]"
        )
        query = f"{codename} {t_cn} 端口 {port} {t_en}"
        expected_path = f"data/memory/note_{doc_idx + 1:05d}.md"
        target_map.setdefault(doc_idx, []).append((codename, fact_line, query))
        query_specs.append((query, expected_path))

    total_bytes = 0
    for idx in range(num_docs):
        dom_cn, dom_en, sentences = _CORPUS_DOMAINS[idx % len(_CORPUS_DOMAINS)]
        month = (idx % 10) + 1
        day = (idx % 27) + 1
        note_date = f"2026-{month:02d}-{day:02d}"
        other_dom = _CORPUS_DOMAINS[rng.randrange(len(_CORPUS_DOMAINS))]
        lines = [
            f"# {note_date} {dom_cn}笔记 #{idx + 1:05d} ({dom_en})",
            "",
            "## 背景与决策 / Context & Decisions",
            f"- 记录编号 DOC-{idx + 1:05d}，所属模块 {dom_cn}（{dom_en}），状态：active。",
            f"- {sentences[idx % len(sentences)]}",
            f"- {sentences[(idx + 1) % len(sentences)]}",
            f"- {other_dom[2][rng.randrange(len(other_dom[2]))]}",
            "",
            "## 行动项与配置 / Action Items",
            f"- 检查点：批次 B{(idx % 32) + 1:02d} 需在 2026-12-28 前复核索引完整性与告警阈值。",
            f"- {sentences[(idx + 2) % len(sentences)]}",
            f"- {sentences[(idx + 3) % len(sentences)]}",
            f"- 参考标签：personal-assistant, markdown-memory, batch-{(idx % 16) + 1:02d}, review-{note_date}。",
        ]
        if idx in target_map:
            lines.append("")
            lines.append("## 专项参数 / Specific Parameters")
            for _, fact_line, _ in target_map[idx]:
                lines.append(fact_line)

        content = "\n".join(lines) + "\n"
        file_path = memory_dir / f"note_{idx + 1:05d}.md"
        file_path.write_text(content, encoding="utf-8")
        total_bytes += len(content.encode("utf-8"))

    avg_bytes = round(total_bytes / num_docs, 1) if num_docs else 0.0
    total_kib = round(total_bytes / 1024.0, 2)
    return query_specs, avg_bytes, total_kib


# 基准 A：记忆检索准确度对照（sample_cases + 可选 LoCoMo Search）与多规模语料扩展性压测
def benchmark_retrieval_scaling(
    *,
    scales: Sequence[int] = DEFAULT_BENCH_SCALES,
    queries: int = DEFAULT_BENCH_QUERIES,
    limit: int = 5,
    seed: int = 42,
    sample_data_dir: Path | None = None,
    sample_cases_path: Path | None = None,
    locomo_data_dir: Path | None = None,
    locomo_cases_path: Path | None = None,
    config_path: Path | None = None,
    tools_config: ToolsConfig | None = None,
) -> dict[str, object]:
    if not scales:
        raise ValueError("scales 不能为空。")
    valid_scales = tuple(require_positive_int(s, "scale") for s in scales)
    valid_queries = require_positive_int(queries, "queries")
    valid_limit = require_positive_int(limit, "limit")

    _, _, loaded_cfg, owns_cfg = resolve_eval_tools_config(config_path, tools_config)
    s_data = (sample_data_dir or (REPO_ROOT / "evals" / "sample_data")).resolve()
    s_cases = (sample_cases_path or (REPO_ROOT / "evals" / "sample_cases.jsonl")).resolve()

    try:
        sample_cmp = _compare_retrievers_on_dataset(
            s_data,
            s_cases,
            tools_config=loaded_cfg,
            root="data/memory",
            limit=valid_limit,
        )

        locomo_cmp: dict[str, object]
        if (
            locomo_data_dir is not None
            and locomo_cases_path is not None
            and locomo_data_dir.is_dir()
            and locomo_cases_path.is_file()
        ):
            locomo_cmp = _compare_retrievers_on_dataset(
                locomo_data_dir.resolve(),
                locomo_cases_path.resolve(),
                tools_config=loaded_cfg,
                root="data/memory",
                limit=valid_limit,
            )
        else:
            locomo_cmp = {
                "available": False,
                "reason": "未提供或本地不存在 LoCoMo Search 数据集目录与案例文件（可通过 --mode download --dataset locomo 获取）。",
            }

        scale_rows: list[dict[str, object]] = []
        for scale_idx, num_docs in enumerate(valid_scales):
            with tempfile.TemporaryDirectory(prefix=f"bench-retrieval-{num_docs}-") as tmp:
                data_dir = Path(tmp) / "data"
                memory_dir = data_dir / "memory"
                query_specs, avg_doc_bytes, total_corpus_kib = _generate_synthetic_corpus(
                    memory_dir,
                    num_docs=num_docs,
                    num_queries=valid_queries,
                    seed=seed + scale_idx,
                )

                # 1. linear 同口径压测（全量未修改语料）
                linear_mem = MemoryStore(data_dir, create_dirs=False, retriever=LinearRetriever())
                linear_latencies: list[float] = []
                linear_hits = 0
                for q_text, expected_path in query_specs:
                    t0 = perf_counter()
                    hits = linear_mem.search_hits(
                        q_text,
                        root="data/memory",
                        limit=valid_limit,
                        today=_SYNTHETIC_REF_DAY,
                    )
                    linear_latencies.append((perf_counter() - t0) * 1000.0)
                    if any(h.path == expected_path for h in hits[:5]):
                        linear_hits += 1

                # 2. fts5_bm25 冷建索引 + 稳态查询 + 单篇变更增量刷新压测
                fts5_ret = _build_fresh_fts5_retriever(loaded_cfg)
                try:
                    fts5_mem = MemoryStore(data_dir, create_dirs=False, retriever=fts5_ret)
                    t_build = perf_counter()
                    fts5_mem.search_hits(
                        "分布式架构 SQLite WAL",
                        root="data/memory",
                        limit=valid_limit,
                        today=_SYNTHETIC_REF_DAY,
                    )
                    index_build_ms = round((perf_counter() - t_build) * 1000.0, 3)

                    fts5_latencies: list[float] = []
                    fts5_hits = 0
                    for q_text, expected_path in query_specs:
                        t0 = perf_counter()
                        hits = fts5_mem.search_hits(
                            q_text,
                            root="data/memory",
                            limit=valid_limit,
                            today=_SYNTHETIC_REF_DAY,
                        )
                        fts5_latencies.append((perf_counter() - t0) * 1000.0)
                        if any(h.path == expected_path for h in hits[:5]):
                            fts5_hits += 1

                    # 修改第 1 篇笔记触发真实增量刷新，并用唯一新词验真新内容立即可检索
                    first_note = memory_dir / "note_00001.md"
                    inc_token = f"NebulaInc{seed}N{num_docs}"
                    with first_note.open("a", encoding="utf-8") as fh:
                        fh.write(
                            f"\n- [2026-11-20] 增量索引验证：{inc_token} 断路器阈值更新为 180ms。\n"
                        )
                    t_inc = perf_counter()
                    inc_hits = fts5_mem.search_hits(
                        f"{inc_token} 断路器阈值",
                        root="data/memory",
                        limit=valid_limit,
                        today=_SYNTHETIC_REF_DAY,
                    )
                    incremental_reindex_ms = round((perf_counter() - t_inc) * 1000.0, 3)
                    incremental_hit = any(h.path == "data/memory/note_00001.md" for h in inc_hits)
                finally:
                    _close_retriever(fts5_ret)

                lin_stats = _latency_stats(linear_latencies)
                fts_stats = _latency_stats(fts5_latencies)
                lin_p95 = float(lin_stats["p95_ms"])
                fts_p95 = float(fts_stats["p95_ms"])
                lin_mean = float(lin_stats["mean_ms"])
                fts_mean = float(fts_stats["mean_ms"])
                speedup_p95 = round(lin_p95 / max(fts_p95, 0.001), 2)
                speedup_mean = round(lin_mean / max(fts_mean, 0.001), 2)

                scale_rows.append(
                    {
                        "num_docs": num_docs,
                        "avg_doc_bytes": avg_doc_bytes,
                        "total_corpus_kib": total_corpus_kib,
                        "linear": {
                            **lin_stats,
                            "top5_hit_rate": round(linear_hits / valid_queries, 4),
                        },
                        "fts5_bm25": {
                            "index_build_ms": index_build_ms,
                            "incremental_reindex_ms": incremental_reindex_ms,
                            "incremental_hit": incremental_hit,
                            **fts_stats,
                            "top5_hit_rate": round(fts5_hits / valid_queries, 4),
                        },
                        "speedup_p95": speedup_p95,
                        "speedup_mean": speedup_mean,
                    }
                )

        return {
            "accuracy": {
                "sample_cases": sample_cmp,
                "locomo_search": locomo_cmp,
            },
            "scaling": {
                "seed": seed,
                "queries": valid_queries,
                "limit": valid_limit,
                "scales": scale_rows,
            },
        }
    finally:
        if owns_cfg and loaded_cfg is not None:
            asyncio.run(loaded_cfg.plugin_manager.terminate_all())


# 严格校验 Telegram HTML 子集、LIFO 标签闭合、属性安全白名单与零空标签的轻量解析器
class _StrictTelegramHTMLValidator(HTMLParser):
    # 初始化标签栈、非空标记栈与校验错误收集表
    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.stack: list[str] = []
        self._has_content: list[bool] = []
        self.errors: list[str] = []

    # 标记当前最内层打开标签已包含可见文本或合法子元素
    def _mark_non_empty(self) -> None:
        if self._has_content:
            self._has_content[-1] = True

    # 校验每个开始标签属于白名单子集且嵌套与属性均合法
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag not in TELEGRAM_ALLOWED_TAGS:
            self.errors.append(f"出现不支持标签: <{tag}>")
        if "code" in self.stack:
            self.errors.append(f"禁止在 <code> 内嵌套标签: <{tag}>")
        if "pre" in self.stack and tag != "code":
            self.errors.append(f"禁止在 <pre> 内嵌套非 <code> 标签: <{tag}>")
        if tag == "a" and "a" in self.stack:
            self.errors.append("发现非法嵌套 <a>")
        if tag == "blockquote" and "blockquote" in self.stack:
            self.errors.append("发现非法嵌套 <blockquote>")
        if tag == "b" and "b" in self.stack:
            self.errors.append("发现冗余嵌套 <b><b>")

        attr_map = dict(attrs)
        if tag == "a":
            if set(attr_map.keys()) != {"href"}:
                self.errors.append(f"<a> 属性集合非法: {attr_map!r}")
            href = attr_map.get("href") or ""
            if not href.lower().startswith(_SAFE_HREF_PREFIXES):
                self.errors.append(f"<a> href 协议越权: {href!r}")
        elif tag == "code":
            if attr_map:
                if set(attr_map.keys()) != {"class"}:
                    self.errors.append(f"<code> 属性集合非法: {attr_map!r}")
                cls_val = attr_map.get("class") or ""
                if not _LANG_CLASS_RE.fullmatch(cls_val):
                    self.errors.append(f"<code> class 非法: {cls_val!r}")
                if not self.stack or self.stack[-1] != "pre":
                    self.errors.append("带 language class 的 <code> 必须位于 <pre> 内")
        elif attr_map:
            self.errors.append(f"<{tag}> 不允许携带属性: {attr_map!r}")

        self._mark_non_empty()
        self.stack.append(tag)
        self._has_content.append(False)

    # 记录文本内容以判定标签非空
    def handle_data(self, data: str) -> None:
        if data:
            self._mark_non_empty()

    # 记录命名字符实体引用以判定标签非空
    def handle_entityref(self, name: str) -> None:
        if name:
            self._mark_non_empty()

    # 记录数值字符实体引用以判定标签非空
    def handle_charref(self, name: str) -> None:
        if name:
            self._mark_non_empty()

    # 校验结束标签与栈顶严格匹配且不是空标签对
    def handle_endtag(self, tag: str) -> None:
        if not self.stack or self.stack[-1] != tag:
            self.errors.append(f"闭合标签失配: </{tag}>，当前栈={self.stack!r}")
            return
        self.stack.pop()
        if not self._has_content.pop():
            self.errors.append(f"发现空标签对: <{tag}></{tag}>")

    # 收尾校验并返回所有错误列表
    def finalize(self) -> list[str]:
        self.close()
        if self.stack:
            self.errors.append(f"存在未闭合标签: {self.stack!r}")
        return list(self.errors)


# 校验单组 (html_chunk, plain_chunk) 分块均满足 UTF-16 长度上限与严格 Telegram HTML 语法
def _validate_telegram_chunks(
    chunks: Sequence[tuple[str, str]],
    *,
    max_len: int = TELEGRAM_MAX_MESSAGE_LEN,
) -> list[str]:
    errors: list[str] = []
    if not chunks:
        return ["render_telegram_html_chunks 返回空分块列表"]
    for idx, (html_chunk, plain_chunk) in enumerate(chunks):
        h_u16 = utf16_len(html_chunk)
        p_u16 = utf16_len(plain_chunk)
        if h_u16 > max_len:
            errors.append(f"chunk[{idx}] HTML UTF-16 长度超限：{h_u16} > {max_len}")
        if p_u16 > max_len:
            errors.append(f"chunk[{idx}] plain UTF-16 长度超限：{p_u16} > {max_len}")
        if not html_chunk.strip() or not plain_chunk.strip():
            errors.append(f"chunk[{idx}] 存在空白分块")
        validator = _StrictTelegramHTMLValidator()
        validator.feed(html_chunk)
        for err in validator.finalize():
            errors.append(f"chunk[{idx}] {err}")
    return errors


# 基准 B.3：Telegram HTML 富文本排版吞吐与 UTF-16 合法性微基准
def benchmark_telegram_formatter(
    *,
    iterations: int = DEFAULT_FORMATTER_ITERATIONS,
    max_len: int = TELEGRAM_MAX_MESSAGE_LEN,
) -> dict[str, object]:
    valid_iters = require_positive_int(iterations, "iterations")
    valid_max_len = require_positive_int(max_len, "max_len")
    footer_html, footer_plain = format_turn_usage_footer(
        {
            "prompt_tokens": 18420,
            "cached_tokens": 16128,
            "completion_tokens": 486,
            "llm_calls": 2,
        }
    )

    samples_ms: list[float] = []
    last_chunks: list[tuple[str, str]] = []
    all_chunks_under_limit = True
    t_total = perf_counter()
    for _ in range(valid_iters):
        t0 = perf_counter()
        chunks = render_telegram_html_chunks(
            _TELEGRAM_BENCH_MARKDOWN,
            max_len=valid_max_len,
            footer_html=footer_html,
            footer_plain=footer_plain,
        )
        samples_ms.append((perf_counter() - t0) * 1000.0)
        last_chunks = chunks
        if not chunks or any(utf16_len(h) > valid_max_len or utf16_len(p) > valid_max_len for h, p in chunks):
            all_chunks_under_limit = False
    total_ms = round((perf_counter() - t_total) * 1000.0, 3)

    validation_errors = _validate_telegram_chunks(last_chunks, max_len=valid_max_len)
    all_valid = all_chunks_under_limit and not validation_errors
    stats = _latency_stats(samples_ms)
    msgs_per_sec = round(valid_iters / max(total_ms / 1000.0, 1e-6), 2)

    return {
        "iterations": valid_iters,
        "max_len_utf16": valid_max_len,
        "sample_chars": len(_TELEGRAM_BENCH_MARKDOWN),
        "sample_utf16_len": utf16_len(_TELEGRAM_BENCH_MARKDOWN),
        "chunks_per_render": len(last_chunks),
        "total_ms": total_ms,
        "msgs_per_sec": msgs_per_sec,
        "all_valid_utf16_chunks": all_valid,
        "validation_errors": validation_errors,
        **stats,
    }


# 基准测试专用单线程零依赖本地通道适配器：承接 bench:* 会话并记录全部出站投递供完整性与防串话核验
class _BenchChannel:
    # 初始化通道标识、能力声明与出站消息记录表
    def __init__(self) -> None:
        self.channel_id = "bench"
        self.chat_prefixes = ("bench:",)
        self.mirrors_proactive_to_peers = False
        self.receives_proactive_mirror = False
        self.capabilities = ChannelCapabilities(
            chat_prefixes=("bench:",),
            mirrors_proactive_to_peers=False,
            receives_proactive_mirror=False,
            default_chat_id="bench:default",
            supports_attachments=False,
            supports_streaming=True,
        )
        self.delivered_by_chat: dict[str, list[OutboundMessage]] = {}
        self._running = False

    # 声明归属全部 bench:* 前缀会话
    def owns(self, chat_id: str) -> bool:
        return chat_id.startswith("bench:") and len(chat_id) > len("bench:")

    # 返回通道就绪状态
    def is_ready(self) -> bool:
        return self._running

    # 返回脱敏通道运行快照
    def status_snapshot(self) -> Mapping[str, object]:
        return {"state": "running" if self._running else "stopped", "ready": self._running}

    # 启动通道适配器
    async def start(self, bus: EventBus, registry: ChannelRegistry) -> None:
        del bus, registry
        self._running = True

    # 记录收到的出站投递消息
    async def deliver(self, event: OutboundMessage) -> None:
        self.delivered_by_chat.setdefault(event.chat_id, []).append(event)

    # 停止通道适配器
    async def stop(self) -> None:
        self._running = False


# 纯单线程异步本地回环模拟 OpenAI SSE 服务端（零额外线程）：支持“首字后挂起（取消压测）”与“分片固定间隔推流（并发压测）”两种模式
class _LocalMockOpenAIServer:
    # 初始化推流模式、分片数、分片间隔与连接任务追踪集
    def __init__(
        self,
        *,
        mode: str,
        chunks: int = 5,
        chunk_delay_s: float = 0.012,
        stall_timeout_s: float = 15.0,
    ) -> None:
        self._mode = mode
        self._chunks = chunks
        self._chunk_delay_s = chunk_delay_s
        self._stall_timeout_s = stall_timeout_s
        self._server: asyncio.AbstractServer | None = None
        self._port = 0
        self._stop_event = asyncio.Event()
        self._client_tasks: set[asyncio.Task[None]] = set()

    # 返回已绑定的本地回环端口
    @property
    def port(self) -> int:
        return self._port

    # 返回 OpenAI 兼容基础接口地址
    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._port}/v1"

    # 启动纯 asyncio TCP 服务端（绑定 127.0.0.1 随机空闲端口）
    async def start(self, *, backlog: int = 128) -> None:
        self._server = await asyncio.start_server(
            self._on_client_connected,
            "127.0.0.1",
            0,
            backlog=max(64, backlog),
        )
        sockets = self._server.sockets
        if not sockets:
            raise RuntimeError("本地模拟 OpenAI 服务端启动失败：未分配监听套接字。")
        self._port = int(sockets[0].getsockname()[1])

    # 读取单次 HTTP/1.1 请求头与 Content-Length 请求体并提取最后一条用户消息文本
    @staticmethod
    async def _read_request_user_text(reader: asyncio.StreamReader) -> str:
        raw_head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=5.0)
        content_len = 0
        for line in raw_head.decode("latin-1", errors="ignore").split("\r\n")[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                if k.strip().lower() == "content-length":
                    with contextlib.suppress(ValueError):
                        content_len = max(0, int(v.strip()))
        body = await asyncio.wait_for(reader.readexactly(content_len), timeout=5.0) if content_len > 0 else b""
        if not body:
            return ""
        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return ""
        messages = payload.get("messages") if isinstance(payload, dict) else None
        if isinstance(messages, list):
            for msg in reversed(messages):
                if isinstance(msg, dict) and msg.get("role") == "user":
                    return str(msg.get("content") or "")
        return ""

    # 注册并托管单个客户端连接任务，确保关闭时零残留任务与零未关闭套接字
    def _on_client_connected(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        task = asyncio.create_task(self._handle_client(reader, writer))
        self._client_tasks.add(task)
        task.add_done_callback(self._client_tasks.discard)

    # 处理单次 SSE 流式请求：stall 模式吐首字后挂起，stream 模式推送固定段数唯一会话标记分片
    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            user_text = await self._read_request_user_text(reader)
            headers = (
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: text/event-stream; charset=utf-8\r\n"
                b"Cache-Control: no-cache\r\n"
                b"Connection: close\r\n\r\n"
            )
            writer.write(headers)
            await writer.drain()

            if self._mode == "stall":
                first_chunk = {
                    "id": "bench-stall",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": "首字流开始..."}}],
                }
                writer.write(f"data: {json.dumps(first_chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                await writer.drain()
                # 等待客户端主动取消断连或服务端关闭，绝不提前发 [DONE]
                read_eof = asyncio.create_task(reader.read(1))
                stop_wait = asyncio.create_task(self._stop_event.wait())
                try:
                    _, pending = await asyncio.wait(
                        {read_eof, stop_wait},
                        timeout=self._stall_timeout_s,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for task in pending:
                        task.cancel()
                    if pending:
                        await asyncio.gather(*pending, return_exceptions=True)
                finally:
                    for task in (read_eof, stop_wait):
                        if not task.done():
                            task.cancel()
                        with contextlib.suppress(BaseException):
                            await task
                return

            match = _BENCH_TOKEN_RE.search(user_text)
            token = match.group(1) if match else "UNKNOWN"
            for idx in range(1, self._chunks + 1):
                if self._stop_event.is_set():
                    return
                if self._chunk_delay_s > 0.0:
                    await asyncio.sleep(self._chunk_delay_s)
                part_text = f"[{token}:part{idx}]"
                delta: dict[str, object] = {"content": part_text}
                if idx == 1:
                    delta["role"] = "assistant"
                frame = {
                    "id": f"bench-{token}",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                }
                writer.write(f"data: {json.dumps(frame, ensure_ascii=False)}\n\n".encode("utf-8"))
                await writer.drain()

            done_frame = {
                "id": f"bench-{token}",
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 128,
                    "prompt_cache_hit_tokens": 64,
                    "completion_tokens": 32,
                },
            }
            writer.write(f"data: {json.dumps(done_frame, ensure_ascii=False)}\n\n".encode("utf-8"))
            writer.write(b"data: [DONE]\n\n")
            await writer.drain()
        except (asyncio.CancelledError, ConnectionError, OSError, TimeoutError, asyncio.IncompleteReadError):
            return
        finally:
            writer.close()
            with contextlib.suppress(OSError):
                await writer.wait_closed()

    # 幂等关闭模拟服务端并回收全部在途客户端连接协程
    async def aclose(self) -> None:
        self._stop_event.set()
        if self._server is not None:
            self._server.close()
        tasks = list(self._client_tasks)
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._client_tasks.clear()
        if self._server is not None:
            await self._server.wait_closed()
            self._server = None


# 构造关闭全部工具的精简隔离 ToolsConfig（供异步压测与 KV 消融排除外部工具波动）
def _make_no_tools_config(project_root: Path) -> ToolsConfig:
    resolved = project_root.resolve()
    return ToolsConfig(
        enabled_tools=(),
        files={},
        commands=(),
        plugin_manager=PluginManager(project_root=resolved),
        project_root=resolved,
        restrict_tools=True,
    )


# 异步检查指定 OS PID 是否已彻底退出（ESRCH / ProcessLookupError 表示已无残留进程）
async def _pid_is_dead(pid: int, *, timeout: float = 1.5) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            return False
        except OSError as exc:
            if exc.errno == errno.ESRCH:
                return True
            return False
        await asyncio.sleep(0.02)
    return False


# 构造连接本地回环模拟 OpenAI 服务的真实 Layer 1 ModelClient（禁用系统代理避免 127.0.0.1 被外部代理劫持）
def _build_loopback_openai_client(
    base_url: str,
    *,
    max_connections: int = 32,
) -> tuple[ModelClient, ApiProviderRegistry, AsyncProviderHttpClient]:
    limits = httpx.Limits(
        max_connections=max(32, max_connections),
        max_keepalive_connections=max(16, max_connections),
    )
    http_client = AsyncProviderHttpClient(trust_env=False, limits=limits)
    provider = OpenAICompletionsProvider(http_client=http_client)
    registry = ApiProviderRegistry({"openai-completions": provider})
    profile = ModelProfile(
        name="bench-loopback",
        api="openai-completions",
        base_url=base_url,
        model="bench-loopback-model",
        api_key="bench-local-key",
    )
    return ModelClient(profile=profile, registry=registry), registry, http_client


# 基准 B.1a：真实 AssistantRuntime + SessionMailbox + aiosqlite + 本地回环慢速流式服务的毫秒级取消压测
async def _benchmark_stream_cancellation_async(*, runs: int) -> dict[str, object]:
    server = _LocalMockOpenAIServer(mode="stall", stall_timeout_s=15.0)
    await server.start()
    llm, registry, http_client = _build_loopback_openai_client(server.base_url)

    with tempfile.TemporaryDirectory(prefix="bench-cancel-stream-") as tmp:
        tmp_path = Path(tmp)
        data_root = tmp_path / "data"
        app = await AssistantApp.create(
            data_root=data_root,
            tools_config=_make_no_tools_config(tmp_path),
            llm=llm,
            auto_consolidate=False,
            auto_compact=False,
        )
        runtime = AssistantRuntime(app, start_scheduler=False, start_watchman=False)
        channel = _BenchChannel()
        runtime.register_channel(channel)
        await runtime.start()

        abort_latencies_ms: list[float] = []
        new_session_latencies_ms: list[float] = []
        new_session_runs = max(1, min(runs, 10))
        drained_pending_verified = True
        dirty_abort_msgs = 0
        dirty_new_session_msgs = 0

        try:
            # 场景 1：收到首字流后发布 TurnAbortRequested 事件中止在途流式回合
            for idx in range(runs):
                chat_id = f"bench:cancel-{idx}"
                corr_id = f"corr-cancel-{idx}-{uuid.uuid4().hex[:6]}"
                first_delta = asyncio.Event()

                # 观测到当前回合首个正文流增量后立即唤醒取消动作
                def _on_delta(event: BaseEvent, target_corr: str = corr_id, flag: asyncio.Event = first_delta) -> None:
                    if isinstance(event, StreamDelta) and event.correlation_id == target_corr:
                        flag.set()

                unsub = runtime.bus.subscribe(StreamDelta, _on_delta)
                try:
                    msg = InboundMessage(
                        chat_id=chat_id,
                        channel_id="bench",
                        text=f"流式取消压测 #{idx}",
                        correlation_id=corr_id,
                    )
                    fut = await runtime.dispatch_inbound(msg)
                    await asyncio.wait_for(first_delta.wait(), timeout=5.0)

                    t0 = perf_counter()
                    await runtime.bus.publish(
                        TurnAbortRequested(
                            chat_id=chat_id,
                            reason="bench_stream_abort",
                            clear_pending=True,
                            target_correlation_id=corr_id,
                        )
                    )
                    try:
                        await asyncio.wait_for(fut, timeout=5.0)
                    except TurnAbortedError:
                        pass
                    elapsed_ms = (perf_counter() - t0) * 1000.0
                    abort_latencies_ms.append(elapsed_ms)
                finally:
                    unsub()

                if app.is_session_busy(chat_id):
                    raise RuntimeError(f"取消回合后会话 {chat_id} 仍处于忙态。")
                persisted = await app.state.active_messages(chat_id)
                dirty_abort_msgs += len(persisted)

            # 场景 2：收到首字流且邮箱存在排队消息时触发 start_new_session（/new 翻页中止并清空排队）
            for idx in range(new_session_runs):
                chat_id = f"bench:new-sess-{idx}"
                corr1 = f"corr-new-1-{idx}-{uuid.uuid4().hex[:6]}"
                corr2 = f"corr-new-2-{idx}-{uuid.uuid4().hex[:6]}"
                first_delta = asyncio.Event()

                # 观测到首轮首字流到达后再排入第二条待执行消息并执行 start_new_session
                def _on_delta_new(
                    event: BaseEvent,
                    target_corr: str = corr1,
                    flag: asyncio.Event = first_delta,
                ) -> None:
                    if isinstance(event, StreamDelta) and event.correlation_id == target_corr:
                        flag.set()

                unsub = runtime.bus.subscribe(StreamDelta, _on_delta_new)
                try:
                    fut1 = await runtime.dispatch_inbound(
                        InboundMessage(
                            chat_id=chat_id,
                            channel_id="bench",
                            text=f"/new 场景首轮 #{idx}",
                            correlation_id=corr1,
                        )
                    )
                    await asyncio.wait_for(first_delta.wait(), timeout=5.0)
                    fut2 = await runtime.dispatch_inbound(
                        InboundMessage(
                            chat_id=chat_id,
                            channel_id="bench",
                            text=f"/new 场景排队消息 #{idx}",
                            correlation_id=corr2,
                        )
                    )

                    t0 = perf_counter()
                    await app.start_new_session(chat_id)
                    elapsed_ms = (perf_counter() - t0) * 1000.0
                    new_session_latencies_ms.append(elapsed_ms)

                    for fut in (fut1, fut2):
                        if not fut.done():
                            drained_pending_verified = False
                        else:
                            exc = fut.exception() if not fut.cancelled() else None
                            if not isinstance(exc, TurnAbortedError):
                                drained_pending_verified = False
                finally:
                    unsub()

                if app.is_session_busy(chat_id):
                    raise RuntimeError(f"start_new_session 后会话 {chat_id} 仍处于忙态。")
                persisted = await app.state.active_messages(chat_id)
                dirty_new_session_msgs += len(persisted)

            total_persisted_rows = await app.state.max_message_id()
        finally:
            await runtime.aclose()
            await registry.aclose_all()
            await http_client.aclose()
            await server.aclose()

    abort_stats = _latency_stats(abort_latencies_ms)
    new_session_stats = _latency_stats(new_session_latencies_ms)
    total_dirty = max(dirty_abort_msgs + dirty_new_session_msgs, total_persisted_rows)

    return {
        "runs": runs,
        **abort_stats,
        "dirty_messages_persisted": total_dirty,
        "start_new_session": {
            "runs": new_session_runs,
            **new_session_stats,
            "dirty_messages_persisted": dirty_new_session_msgs,
            "drained_pending_verified": drained_pending_verified,
        },
    }


# 基准 B.1b：真实 SandboxProcessManager + stop_task 终止双层父子进程组并校验 0 残留孤儿进程
async def _benchmark_subprocess_cancellation_async(*, runs: int) -> dict[str, object]:
    latencies_ms: list[float] = []
    orphans_remaining = 0
    stopped_ok_count = 0

    with tempfile.TemporaryDirectory(prefix="bench-cancel-proc-") as tmp:
        tmp_path = Path(tmp)
        script_path = tmp_path / "spawn_tree.py"
        script_path.write_text(
            "import os, subprocess, sys, time\n"
            "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            "print(f'PIDS:{os.getpid()}:{child.pid}', flush=True)\n"
            "time.sleep(60)\n",
            encoding="utf-8",
        )
        cmd = f"{shlex.quote(sys.executable)} {shlex.quote(str(script_path))}"
        manager = SandboxProcessManager(max_executions=max(12, runs + 2))
        try:
            for _ in range(runs):
                started = await manager.start_command(
                    cmd,
                    cwd=tmp_path,
                    run_in_background=True,
                    yield_time_ms=0,
                    hard_timeout_s=0.0,
                )
                if started.execution_id is None:
                    raise RuntimeError("后台沙箱子进程未返回有效 execution_id。")
                exec_id = started.execution_id
                collected = started.output
                parent_pid = 0
                child_pid = 0
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    match = _PIDS_LINE_RE.search(collected)
                    if match is not None:
                        parent_pid = int(match.group(1))
                        child_pid = int(match.group(2))
                        break
                    chunk_res = await manager.read_output(exec_id, wait_seconds=1.0)
                    collected += chunk_res.output
                if parent_pid <= 0 or child_pid <= 0 or parent_pid == os.getpid() or child_pid == os.getpid():
                    raise RuntimeError(f"未能解析派生父子进程 PID，输出：{collected!r}")

                t0 = perf_counter()
                stop_res = await stop_task(exec_id, sandbox_manager=manager)
                elapsed_ms = (perf_counter() - t0) * 1000.0
                latencies_ms.append(elapsed_ms)

                details = stop_res.details if isinstance(stop_res.details, Mapping) else {}
                if not stop_res.is_error and details.get("status") == "stopped":
                    stopped_ok_count += 1

                for pid in (parent_pid, child_pid):
                    if not await _pid_is_dead(pid, timeout=1.5):
                        orphans_remaining += 1
        finally:
            await manager.aclose()

    return {
        "runs": runs,
        "stopped_ok_count": stopped_ok_count,
        "orphans_remaining": orphans_remaining,
        **_latency_stats(latencies_ms),
    }


# 基准 B.2：多会话并发吞吐、5ms 心跳事件循环延迟探针、线程常数水位与内存资源采样
async def _benchmark_concurrency_scaling_async(
    *,
    concurrencies: Sequence[int],
    stream_chunks: int = 5,
    chunk_delay_ms: float = 12.0,
    heartbeat_interval_ms: float = 5.0,
) -> dict[str, object]:
    max_conc = max(concurrencies)
    server = _LocalMockOpenAIServer(
        mode="stream",
        chunks=stream_chunks,
        chunk_delay_s=chunk_delay_ms / 1000.0,
    )
    await server.start(backlog=max(128, max_conc * 2))
    level_rows: list[dict[str, object]] = []

    try:
        for concurrency in concurrencies:
            with tempfile.TemporaryDirectory(prefix=f"bench-conc-{concurrency}-") as tmp:
                tmp_path = Path(tmp)
                threads_before = threading.active_count()
                llm, registry, http_client = _build_loopback_openai_client(
                    server.base_url,
                    max_connections=max(32, concurrency),
                )
                app = await AssistantApp.create(
                    data_root=tmp_path / "data",
                    tools_config=_make_no_tools_config(tmp_path),
                    llm=llm,
                    auto_consolidate=False,
                    auto_compact=False,
                    max_session_mailboxes=max(256, concurrency + 16),
                )
                runtime = AssistantRuntime(app, start_scheduler=False, start_watchman=False)
                channel = _BenchChannel()
                runtime.register_channel(channel)
                await runtime.start()

                threads_after_setup = threading.active_count()
                threads_peak = max(threads_before, threads_after_setup)
                lags_ms: list[float] = []
                probe_stop = asyncio.Event()
                interval_s = heartbeat_interval_ms / 1000.0

                # 以固定 5ms 周期唤醒采样事件循环调度抖动与并发峰值线程数
                async def _heartbeat_probe() -> None:
                    nonlocal threads_peak
                    expected = perf_counter() + interval_s
                    while not probe_stop.is_set():
                        await asyncio.sleep(interval_s)
                        now = perf_counter()
                        lags_ms.append(max(0.0, (now - expected) * 1000.0))
                        active_now = threading.active_count()
                        if active_now > threads_peak:
                            threads_peak = active_now
                        expected = now + interval_s

                was_tracing = tracemalloc.is_tracing()
                if not was_tracing:
                    tracemalloc.start()
                tracemalloc.reset_peak()

                probe_task = asyncio.create_task(_heartbeat_probe())
                try:
                    expected_by_chat: dict[str, tuple[str, str]] = {}
                    messages: list[InboundMessage] = []
                    for idx in range(concurrency):
                        chat_id = f"bench:c{concurrency}-s{idx:03d}"
                        token = f"C{concurrency}S{idx:03d}"
                        expected_reply = "".join(f"[{token}:part{k}]" for k in range(1, stream_chunks + 1))
                        expected_by_chat[chat_id] = (token, expected_reply)
                        messages.append(
                            InboundMessage(
                                chat_id=chat_id,
                                channel_id="bench",
                                text=f"并发压测请求 [BENCH_TOKEN:{token}]",
                                correlation_id=f"corr-{token}",
                            )
                        )

                    t0 = perf_counter()
                    futures = [await runtime.dispatch_inbound(msg) for msg in messages]
                    await asyncio.gather(*futures)
                    wall_ms = round((perf_counter() - t0) * 1000.0, 3)

                    active_now = threading.active_count()
                    if active_now > threads_peak:
                        threads_peak = active_now

                    probe_stop.set()
                    await probe_task

                    _, peak_bytes = tracemalloc.get_traced_memory()
                    tracemalloc_peak_mib = round(peak_bytes / (1024.0 * 1024.0), 3)

                    # 严格核验每一路独立会话的出站投递与 SQLite 落库完整性及零跨会话串话
                    all_tokens = [tok for tok, _ in expected_by_chat.values()]
                    complete_replies = 0
                    persisted_ok = 0
                    crosstalk_count = 0
                    for chat_id, (token, expected_reply) in expected_by_chat.items():
                        delivered = channel.delivered_by_chat.get(chat_id, [])
                        if len(delivered) == 1 and delivered[0].text == expected_reply:
                            complete_replies += 1
                        for msg_out in delivered:
                            if any(other != token and f"[{other}:" in msg_out.text for other in all_tokens):
                                crosstalk_count += 1
                        rows = await app.state.active_messages(chat_id)
                        if (
                            len(rows) == 2
                            and rows[0].get("role") == "user"
                            and rows[1].get("role") == "assistant"
                            and rows[1].get("content") == expected_reply
                        ):
                            persisted_ok += 1
                        for row in rows:
                            content = str(row.get("content") or "")
                            if any(other != token and f"[{other}:" in content for other in all_tokens):
                                crosstalk_count += 1

                    rss_mib = _current_rss_mib()
                finally:
                    probe_stop.set()
                    if not probe_task.done():
                        probe_task.cancel()
                        with contextlib.suppress(BaseException):
                            await probe_task
                    if not was_tracing:
                        tracemalloc.stop()
                    await runtime.aclose()
                    await registry.aclose_all()
                    await http_client.aclose()

                lag_stats = _latency_stats(lags_ms)
                turns_per_sec = round(concurrency / max(wall_ms / 1000.0, 1e-6), 2)
                level_rows.append(
                    {
                        "concurrency": concurrency,
                        "wall_ms": wall_ms,
                        "turns_per_sec": turns_per_sec,
                        "heartbeat_samples": lag_stats["count"],
                        "event_loop_lag_p50_ms": lag_stats["p50_ms"],
                        "event_loop_lag_p95_ms": lag_stats["p95_ms"],
                        "event_loop_lag_max_ms": lag_stats["max_ms"],
                        "threads_before": threads_before,
                        "threads_after_setup": threads_after_setup,
                        "threads_peak": threads_peak,
                        "threads_delta": threads_peak - threads_before,
                        "threads_delta_under_load": threads_peak - threads_after_setup,
                        "tracemalloc_peak_mib": tracemalloc_peak_mib,
                        "rss_mib": rss_mib,
                        "replies_complete": complete_replies,
                        "persisted_verified": persisted_ok,
                        "all_replies_complete": complete_replies == concurrency and persisted_ok == concurrency,
                        "crosstalk_count": crosstalk_count,
                    }
                )
    finally:
        await server.aclose()

    max_delta_under_load = max((int(row["threads_delta_under_load"]) for row in level_rows), default=0)
    return {
        "stream_chunks_per_turn": stream_chunks,
        "chunk_delay_ms": chunk_delay_ms,
        "simulated_turn_io_ms": round(stream_chunks * chunk_delay_ms, 2),
        "heartbeat_interval_ms": heartbeat_interval_ms,
        "thread_model_note": (
            "主事件循环单线程执行全部会话协程；额外 +1 常驻后台线程来自 aiosqlite 单连接 SQLite 工作线程，"
            "并发会话数从 1 扩展到 32 期间不产生线性线程增长。"
        ),
        "max_threads_delta_under_load": max_delta_under_load,
        "levels": level_rows,
    }


# 基准 B 异步内部总入口：串联流式取消、沙箱子进程组取消、并发事件循环压测与 Telegram HTML 排版微基准
async def _benchmark_async_kernel_async(
    *,
    cancel_runs: int = DEFAULT_CANCEL_RUNS,
    subprocess_cancel_runs: int = DEFAULT_SUBPROCESS_CANCEL_RUNS,
    concurrencies: Sequence[int] = DEFAULT_BENCH_CONCURRENCIES,
    formatter_iterations: int = DEFAULT_FORMATTER_ITERATIONS,
) -> dict[str, object]:
    valid_cancel = require_positive_int(cancel_runs, "cancel_runs")
    valid_subproc = require_positive_int(subprocess_cancel_runs, "subprocess_cancel_runs")
    if not concurrencies:
        raise ValueError("concurrencies 不能为空。")
    valid_concs = tuple(require_positive_int(c, "concurrency") for c in concurrencies)
    valid_fmt = require_positive_int(formatter_iterations, "formatter_iterations")

    stream_cancel = await _benchmark_stream_cancellation_async(runs=valid_cancel)
    subprocess_cancel = await _benchmark_subprocess_cancellation_async(runs=valid_subproc)
    concurrency_scaling = await _benchmark_concurrency_scaling_async(concurrencies=valid_concs)
    telegram_formatter = benchmark_telegram_formatter(iterations=valid_fmt)
    return {
        "stream_cancellation": stream_cancel,
        "subprocess_cancellation": subprocess_cancel,
        "concurrency_scaling": concurrency_scaling,
        "telegram_formatter": telegram_formatter,
    }


# 基准 B 公开同步入口：单线程异步微内核工程压测（取消延迟 + 多会话并发 + Telegram 渲染吞吐）
def benchmark_async_kernel(
    *,
    cancel_runs: int = DEFAULT_CANCEL_RUNS,
    subprocess_cancel_runs: int = DEFAULT_SUBPROCESS_CANCEL_RUNS,
    concurrencies: Sequence[int] = DEFAULT_BENCH_CONCURRENCIES,
    formatter_iterations: int = DEFAULT_FORMATTER_ITERATIONS,
) -> dict[str, object]:
    return asyncio.run(
        _benchmark_async_kernel_async(
            cancel_runs=cancel_runs,
            subprocess_cancel_runs=subprocess_cancel_runs,
            concurrencies=concurrencies,
            formatter_iterations=formatter_iterations,
        )
    )


# 透明不关闭代理模型：保护调用方传入的 ModelInvoker 在双组消融实验切换时不提前关闭底层连接池
class _NonClosingModelInvoker:
    # 绑定底层被测模型实例
    def __init__(self, inner: ModelInvoker) -> None:
        self._inner = inner

    # 透传最近一次调用的 TokenUsage
    @property
    def last_usage(self) -> TokenUsage | None:
        return self._inner.last_usage

    # 透传异步流式调用
    def stream(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AsyncIterator[AssistantMessageEvent]:
        return self._inner.stream(context, options)

    # 透传异步完整调用
    async def complete(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AssistantMessage:
        return await self._inner.complete(context, options)

    # 保持幂等空实现，由外部调用方统一释放模型连接
    async def aclose(self) -> None:
        return None


# 按轮数生成确定性的个人助手多轮问答与每轮程序侧注入事实脚本（支持任意 turns >= 2）
def _build_kv_ablation_turns(turns: int) -> list[tuple[str, str]]:
    script: list[tuple[str, str]] = []
    for idx in range(turns):
        if idx < len(_KV_ABLATION_SCRIPT):
            script.append(_KV_ABLATION_SCRIPT[idx])
        else:
            round_no = idx + 1
            script.append(
                (
                    f"第 {round_no} 轮补充：请结合前文用两句话总结第 {round_no - 1} 轮讨论中最值得优先落地的验证指标。",
                    f"扩展记录 #{round_no}：批次 R{round_no:02d} 压测阈值校验已完成归档。",
                )
            )
    return script


# 为单组 KV 消融实验初始化含唯一隔离 nonce 与真实主题目录索引的记忆库（保证初始长度远低于截断上限）
def _seed_kv_ablation_memory(memory: MemoryStore, *, group_nonce: str) -> None:
    memory.memory_dir.mkdir(parents=True, exist_ok=True)
    memory.rules_dir.mkdir(parents=True, exist_ok=True)
    (memory.rules_dir / "01-reply-style.md").write_text(
        "# Rule: 简洁中文回复\n"
        f"Statement: [会话隔离 {group_nonce}] 回答保持简洁清晰，分点控制在 3 至 4 句以内，直接切入技术要点。\n",
        encoding="utf-8",
    )
    (memory.rules_dir / "02-architecture-focus.md").write_text(
        "# Rule: 架构事实严谨性\n"
        "Statement: 涉及性能与并发设计时明确区分实测与假设，避免泛化表述。\n",
        encoding="utf-8",
    )
    initial_memory_md = "\n".join(
        [
            f"# 记忆索引 (MEMORY.md) — 隔离标识 {group_nonce}",
            "",
            "- data/memory/architecture.md — 单线程异步事件驱动微内核、EventBus、SessionMailbox 与 KV Cache 前缀冻结架构。",
            "- data/memory/projects.md — Atlas 网关（端口 9092）、Nova 遥测采集器（端口 8443）与本地 SQLite WAL 状态库规范。",
            "- data/memory/tooling.md — Docker 沙箱 Shell 进程组管理、SSRF 防护、TOAST 截断卸载与 Web/Telegram 通道约定。",
            "- data/memory/preferences.md — 简洁中文注释、TDD 先红后绿、改前留基线与零取巧验证红线。",
            "- data/memory/reading.md — DDIA 快照隔离笔记、LongMemEval 与 LoCoMo 公开长期记忆基准拆解。",
            "- data/memory/schedule.md — 2026 年第四季度压测演练、安全合规复查与架构文档维护排期。",
            "- data/memory/deployment.md — 只读容器根目录挂载、data/ 卷隔离、非 root 用户运行与优雅停机检查表。",
            "- data/memory/observability.md — CacheMonitor 三元缓存统计、前缀断档归因与单轮 Token 消耗观测规范。",
            "",
            "## 近期事实摘要",
            f"- [基准会话] 隔离随机串：{group_nonce}（防止两组消融实验共享远端服务端前缀缓存）。",
        ]
    ) + "\n"
    memory.memory_file.write_text(initial_memory_md, encoding="utf-8")


# 提取待测模型的脱敏元信息（仅保留 alias/model/api，绝不记录凭据）
def _redacted_model_info(llm: ModelInvoker) -> dict[str, object]:
    raw = unwrap_invoker(llm)
    if isinstance(raw, ModelClient):
        return {
            "alias": raw.profile.name,
            "model": raw.profile.model,
            "api": raw.profile.api,
        }
    return {
        "alias": type(raw).__name__,
        "model": type(raw).__name__,
        "api": "custom",
    }


# 执行单组 KV Cache 前缀消融（unfrozen_prefix 或 frozen_prefix），借助真实 AssistantApp 与 CacheMonitor 逐轮采样
async def _run_kv_ablation_arm(
    llm: ModelInvoker,
    *,
    arm: str,
    group_nonce: str,
    turn_script: Sequence[tuple[str, str]],
    cache_hit_price_ratio: float,
) -> dict[str, object]:
    chat_id = f"kv-ablation-{arm}-{group_nonce}"
    per_turn: list[dict[str, object]] = []
    ttft_samples: list[float] = []
    total_samples: list[float] = []
    ref_day = _SYNTHETIC_REF_DAY

    with tempfile.TemporaryDirectory(prefix=f"bench-kv-{arm}-") as tmp:
        tmp_path = Path(tmp)
        app = await AssistantApp.create(
            data_root=tmp_path / "data",
            tools_config=_make_no_tools_config(tmp_path),
            llm=_NonClosingModelInvoker(llm),
            auto_consolidate=False,
            auto_compact=False,
            today_fn=lambda: ref_day,
            prompt_cache_ttl_seconds=3600.0,
        )
        try:
            _seed_kv_ablation_memory(app.memory, group_nonce=group_nonce)

            for turn_idx, (user_prompt, new_fact) in enumerate(turn_script, start=1):
                if arm == "unfrozen_prefix" and turn_idx > 1:
                    # 复现 7f32529 前反模式：每轮前主动失效冻结快照，迫使系统提示词重读已被改写的 MEMORY.md
                    await app.reset_session_prompt(chat_id)

                snap_idx = app.cache_monitor.snapshot_index()
                t0 = perf_counter()
                ttft_ms: float | None = None
                done_seen = False

                stream = app.stream_chat(user_prompt, chat_id=chat_id)
                async with contextlib.aclosing(stream):
                    async for frame in stream:
                        ftype = frame.get("type")
                        if ftype in {"text_delta", "thinking_delta"} and ttft_ms is None and str(frame.get("text") or ""):
                            ttft_ms = round((perf_counter() - t0) * 1000.0, 3)
                        elif ftype == "aborted":
                            raise RuntimeError(f"KV 消融第 {turn_idx} 轮被意外中止：{frame.get('reason')}")
                        elif ftype == "done":
                            done_seen = True

                total_ms = round((perf_counter() - t0) * 1000.0, 3)
                if not done_seen:
                    raise RuntimeError(f"KV 消融第 {turn_idx} 轮未收到 done 帧。")
                if ttft_ms is None:
                    ttft_ms = total_ms
                ttft_samples.append(ttft_ms)
                total_samples.append(total_ms)

                turn_summary = app.cache_monitor.summary(since=snap_idx, session_key=chat_id)
                all_recs = app.cache_monitor.records
                window_start = app.cache_monitor.snapshot_index() - len(all_recs)
                offset = max(0, snap_idx - window_start)
                turn_records = [r for r in all_recs[offset:] if r.session_key == chat_id]
                last_rec = turn_records[-1] if turn_records else None
                per_turn.append(
                    {
                        "turn": turn_idx,
                        "prompt_tokens": int(turn_summary.get("prompt_tokens") or 0),
                        "cached_tokens": int(turn_summary.get("cached_tokens") or 0),
                        "cache_write_tokens": int(turn_summary.get("cache_write_tokens") or 0),
                        "uncached_input_tokens": int(turn_summary.get("uncached_input_tokens") or 0),
                        "completion_tokens": int(turn_summary.get("completion_tokens") or 0),
                        "server_cache_hit_rate": turn_summary.get("server_cache_hit_rate"),
                        "prefix_reuse_rate": last_rec.prefix_reuse_rate if last_rec is not None else None,
                        "break_section": last_rec.break_section if last_rec is not None else None,
                        "prefix_breaks": int(turn_summary.get("prefix_breaks") or 0),
                        "ttft_ms": ttft_ms,
                        "total_ms": total_ms,
                    }
                )

                # 本轮结束后程序侧注入 1 条新事实：对照组改写 MEMORY.md，实验组写入独立 facts.md 且保持前缀冻结
                # 本轮结束后程序侧注入 1 条新事实：对照组改写 MEMORY.md，实验组写入独立 facts.md 且保持前缀冻结
                fact_line = f"- [2026-11-20] Turn {turn_idx} ({group_nonce}) {new_fact}\n"
                if arm == "unfrozen_prefix":
                    with app.memory.memory_file.open("a", encoding="utf-8") as fh:
                        fh.write(fact_line)
                else:
                    app.memory.facts_file.parent.mkdir(parents=True, exist_ok=True)
                    with app.memory.facts_file.open("a", encoding="utf-8") as fh:
                        fh.write(fact_line)

            group_summary = app.cache_monitor.summary(session_key=chat_id)
        finally:
            await app.aclose()

    prompt_tokens = int(group_summary.get("prompt_tokens") or 0)
    cached_tokens = int(group_summary.get("cached_tokens") or 0)
    cache_write_tokens = int(group_summary.get("cache_write_tokens") or 0)
    uncached_input_tokens = int(group_summary.get("uncached_input_tokens") or 0)
    completion_tokens = int(group_summary.get("completion_tokens") or 0)
    effective_cost_units = round(
        uncached_input_tokens + cache_write_tokens + cached_tokens * cache_hit_price_ratio,
        2,
    )
    ttft_stats = _latency_stats(ttft_samples)
    total_stats = _latency_stats(total_samples)

    return {
        "arm": arm,
        "nonce": group_nonce,
        "turns": len(turn_script),
        "llm_calls": int(group_summary.get("llm_calls") or 0),
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "cache_write_tokens": cache_write_tokens,
        "uncached_input_tokens": uncached_input_tokens,
        "completion_tokens": completion_tokens,
        "server_cache_hit_rate": group_summary.get("server_cache_hit_rate"),
        "mean_prefix_reuse_rate": group_summary.get("mean_prefix_reuse_rate"),
        "prefix_breaks": int(group_summary.get("prefix_breaks") or 0),
        "last_break_section": group_summary.get("last_break_section"),
        "effective_input_token_units": effective_cost_units,
        "mean_ttft_ms": ttft_stats["mean_ms"],
        "p50_ttft_ms": ttft_stats["p50_ms"],
        "p95_ttft_ms": ttft_stats["p95_ms"],
        "mean_total_ms": total_stats["mean_ms"],
        "p50_total_ms": total_stats["p50_ms"],
        "p95_total_ms": total_stats["p95_ms"],
        "per_turn": per_turn,
    }


# 基准 C 异步内部实现：同口径对比 unfrozen_prefix 与 frozen_prefix 两组并计算节省比例与 TTFT 差异
async def _benchmark_kv_prefix_ablation_async(
    llm: ModelInvoker,
    *,
    turns: int = DEFAULT_KV_TURNS,
    cache_hit_price_ratio: float = DEFAULT_CACHE_HIT_PRICE_RATIO,
    nonce: str | None = None,
    live: bool = False,
) -> dict[str, object]:
    if isinstance(unwrap_invoker(llm), NoopModelClient):
        raise LLMNotConfigured("KV Cache 消融实验需要有效大模型或测试 ModelInvoker，当前为 NoopModelClient。")
    valid_turns = require_positive_int(turns, "turns")
    if valid_turns < 2:
        raise ValueError("turns 必须 >= 2，否则无法观测跨轮前缀复用。")
    if isinstance(cache_hit_price_ratio, bool) or not (0.0 <= float(cache_hit_price_ratio) <= 1.0):
        raise ValueError("cache_hit_price_ratio 必须在 [0.0, 1.0] 之间。")
    ratio = float(cache_hit_price_ratio)

    base_nonce = (nonce or uuid.uuid4().hex[:12]).strip() or uuid.uuid4().hex[:12]
    turn_script = _build_kv_ablation_turns(valid_turns)

    # 先跑实验组 frozen_prefix 再跑对照组 unfrozen_prefix：确保 frozen_prefix 首轮 100% 冷启动，
    # 即使远端服务端对公共静态 SYSTEM_PROMPT 头有残余缓存，也只会保守偏向对照组，绝不虚增实验组收益
    frozen = await _run_kv_ablation_arm(
        llm,
        arm="frozen_prefix",
        group_nonce=f"{base_nonce}-frozen",
        turn_script=turn_script,
        cache_hit_price_ratio=ratio,
    )
    unfrozen = await _run_kv_ablation_arm(
        llm,
        arm="unfrozen_prefix",
        group_nonce=f"{base_nonce}-unfrozen",
        turn_script=turn_script,
        cache_hit_price_ratio=ratio,
    )

    uncached_unfrozen = int(unfrozen["uncached_input_tokens"])
    uncached_frozen = int(frozen["uncached_input_tokens"])
    uncached_saved = uncached_unfrozen - uncached_frozen
    uncached_saved_pct = (
        round((uncached_saved / uncached_unfrozen) * 100.0, 2)
        if uncached_unfrozen > 0
        else None
    )

    cost_unfrozen = float(unfrozen["effective_input_token_units"])
    cost_frozen = float(frozen["effective_input_token_units"])
    cost_saved_pct = (
        round(((cost_unfrozen - cost_frozen) / cost_unfrozen) * 100.0, 2)
        if cost_unfrozen > 0.0
        else None
    )

    breaks_unfrozen = int(unfrozen["prefix_breaks"])
    breaks_frozen = int(frozen["prefix_breaks"])
    mean_ttft_unfrozen = float(unfrozen["mean_ttft_ms"])
    mean_ttft_frozen = float(frozen["mean_ttft_ms"])

    return {
        "executed": True,
        "live": bool(live),
        "model": _redacted_model_info(llm),
        "turns": valid_turns,
        "nonce": base_nonce,
        "methodology": (
            "受控多轮纯问答（通过 restrict_tools=True 关闭工具调用，排除工具路径随机波动干扰），"
            "每轮结束后由程序侧注入 1 条新事实；两组在初始规则与 MEMORY.md 中嵌入唯一隔离 nonce "
            "并保守先跑 frozen_prefix 再跑 unfrozen_prefix（保证实验组首轮 100% 冷启动，公共静态头任何残余缓存"
            "仅可能偏向对照组而不虚增实验组收益）。unfrozen_prefix 复现 7f32529 前反模式（写入 MEMORY.md 并每轮前 "
            "reset_session_prompt）；frozen_prefix 对应当前设计（前缀冻结 + 新事实写入独立 facts.md）。"
        ),
        "unfrozen_prefix": unfrozen,
        "frozen_prefix": frozen,
        "comparison": {
            "cache_hit_price_ratio": ratio,
            "pricing_assumption": (
                f"effective_input_cost = uncached_input_tokens + cache_write_tokens + "
                f"cached_tokens * {ratio}（按缓存命中 {ratio * 100:.0f}% 计费，如 DeepSeek 缓存命中价）"
            ),
            "server_cache_hit_rate_unfrozen": unfrozen["server_cache_hit_rate"],
            "server_cache_hit_rate_frozen": frozen["server_cache_hit_rate"],
            "server_cache_hit_rate_gain": _opt_diff(
                frozen["server_cache_hit_rate"], unfrozen["server_cache_hit_rate"]
            ),
            "mean_prefix_reuse_rate_unfrozen": unfrozen["mean_prefix_reuse_rate"],
            "mean_prefix_reuse_rate_frozen": frozen["mean_prefix_reuse_rate"],
            "prefix_reuse_rate_gain": _opt_diff(
                frozen["mean_prefix_reuse_rate"], unfrozen["mean_prefix_reuse_rate"]
            ),
            "prefix_breaks_unfrozen": breaks_unfrozen,
            "prefix_breaks_frozen": breaks_frozen,
            "prefix_breaks_eliminated": breaks_unfrozen - breaks_frozen,
            "uncached_input_tokens_unfrozen": uncached_unfrozen,
            "uncached_input_tokens_frozen": uncached_frozen,
            "uncached_input_tokens_saved": uncached_saved,
            "uncached_input_tokens_saved_pct": uncached_saved_pct,
            "estimated_input_cost_saved_pct": cost_saved_pct,
            "mean_ttft_ms_unfrozen": mean_ttft_unfrozen,
            "mean_ttft_ms_frozen": mean_ttft_frozen,
            "p95_ttft_ms_unfrozen": unfrozen["p95_ttft_ms"],
            "p95_ttft_ms_frozen": frozen["p95_ttft_ms"],
            "mean_ttft_delta_ms": round(mean_ttft_frozen - mean_ttft_unfrozen, 3),
        },
    }


# 基准 C 公开同步入口：KV Cache 前缀冻结消融实验（支持离线模拟 ModelInvoker 与真实模型）
def benchmark_kv_prefix_ablation(
    llm: ModelInvoker,
    *,
    turns: int = DEFAULT_KV_TURNS,
    cache_hit_price_ratio: float = DEFAULT_CACHE_HIT_PRICE_RATIO,
    nonce: str | None = None,
    live: bool = False,
) -> dict[str, object]:
    return asyncio.run(
        _benchmark_kv_prefix_ablation_async(
            llm,
            turns=turns,
            cache_hit_price_ratio=cache_hit_price_ratio,
            nonce=nonce,
            live=live,
        )
    )


# 校验三大基准的关键工程不变量并汇总失败项，杜绝假绿或静默异常
def _collect_benchmark_failures(
    retrieval: Mapping[str, object],
    async_kernel: Mapping[str, object],
    kv_ablation: Mapping[str, object],
) -> list[dict[str, object]]:
    failures: list[dict[str, object]] = []

    scaling = retrieval.get("scaling")
    if isinstance(scaling, Mapping):
        raw_scales = scaling.get("scales")
        if isinstance(raw_scales, list):
            for row in raw_scales:
                if not isinstance(row, Mapping):
                    continue
                n_docs = row.get("num_docs")
                fts = row.get("fts5_bm25")
                if isinstance(fts, Mapping):
                    if not fts.get("incremental_hit"):
                        failures.append(
                            {
                                "id": f"retrieval-inc-{n_docs}",
                                "category": "retrieval_scaling",
                                "reason": f"规模 {n_docs} 下修改单篇笔记后 FTS5 增量刷新未命中新写入内容",
                            }
                        )
                    hit_rate = fts.get("top5_hit_rate")
                    if isinstance(hit_rate, (int, float)) and float(hit_rate) < 0.9:
                        failures.append(
                            {
                                "id": f"retrieval-hit-{n_docs}",
                                "category": "retrieval_scaling",
                                "reason": f"规模 {n_docs} 下 FTS5 top5_hit_rate={hit_rate} 过低",
                            }
                        )

    stream_cancel = async_kernel.get("stream_cancellation")
    if isinstance(stream_cancel, Mapping):
        dirty = int(stream_cancel.get("dirty_messages_persisted") or 0)
        if dirty != 0:
            failures.append(
                {
                    "id": "async-stream-cancel-dirty",
                    "category": "async_kernel",
                    "reason": f"流式取消后发现 {dirty} 条脏消息落库",
                }
            )
        new_sess = stream_cancel.get("start_new_session")
        if isinstance(new_sess, Mapping) and not new_sess.get("drained_pending_verified"):
            failures.append(
                {
                    "id": "async-new-session-drain",
                    "category": "async_kernel",
                    "reason": "start_new_session 未能完整中止在途回合与排队消息",
                }
            )

    sub_cancel = async_kernel.get("subprocess_cancellation")
    if isinstance(sub_cancel, Mapping):
        orphans = int(sub_cancel.get("orphans_remaining") or 0)
        if orphans != 0:
            failures.append(
                {
                    "id": "async-subprocess-orphans",
                    "category": "async_kernel",
                    "reason": f"POSIX 进程组取消后残留 {orphans} 个孤儿进程",
                }
            )

    conc = async_kernel.get("concurrency_scaling")
    if isinstance(conc, Mapping):
        levels = conc.get("levels")
        if isinstance(levels, list):
            for lv in levels:
                if not isinstance(lv, Mapping):
                    continue
                c_val = lv.get("concurrency")
                if not lv.get("all_replies_complete"):
                    failures.append(
                        {
                            "id": f"async-conc-incomplete-{c_val}",
                            "category": "async_kernel",
                            "reason": f"并发 {c_val} 存在未完整送达或未完整落库会话",
                        }
                    )
                if int(lv.get("crosstalk_count") or 0) != 0:
                    failures.append(
                        {
                            "id": f"async-conc-crosstalk-{c_val}",
                            "category": "async_kernel",
                            "reason": f"并发 {c_val} 检测到跨会话串话",
                        }
                    )

    fmt = async_kernel.get("telegram_formatter")
    if isinstance(fmt, Mapping) and not fmt.get("all_valid_utf16_chunks"):
        failures.append(
            {
                "id": "telegram-formatter-invalid",
                "category": "async_kernel",
                "reason": f"Telegram HTML 分块合法性校验失败：{fmt.get('validation_errors')}",
            }
        )

    if kv_ablation.get("executed"):
        frozen = kv_ablation.get("frozen_prefix")
        if isinstance(frozen, Mapping) and int(frozen.get("prefix_breaks") or 0) != 0:
            failures.append(
                {
                    "id": "kv-frozen-prefix-break",
                    "category": "kv_prefix_ablation",
                    "reason": f"frozen_prefix 组出现非预期前缀断档：{frozen.get('prefix_breaks')} 次",
                }
            )

    return failures


# 聚合三大基准的简洁核心摘要字典，方便终端速览与报告索引
def _build_bench_summary(
    retrieval: Mapping[str, object],
    async_kernel: Mapping[str, object],
    kv_ablation: Mapping[str, object],
) -> dict[str, object]:
    accuracy = retrieval.get("accuracy")
    sample_summary: dict[str, object] = {}
    locomo_summary: dict[str, object] = {"available": False}
    if isinstance(accuracy, Mapping):
        sample = accuracy.get("sample_cases")
        if isinstance(sample, Mapping):
            lin = sample.get("linear") if isinstance(sample.get("linear"), Mapping) else {}
            fts = sample.get("fts5_bm25") if isinstance(sample.get("fts5_bm25"), Mapping) else {}
            sample_summary = {
                "total_cases": sample.get("total_cases"),
                "linear_pass_rate": lin.get("pass_rate"),
                "fts5_pass_rate": fts.get("pass_rate"),
                "linear_mrr": lin.get("mean_mrr"),
                "fts5_mrr": fts.get("mean_mrr"),
            }
        locomo = accuracy.get("locomo_search")
        if isinstance(locomo, Mapping) and locomo.get("available"):
            lin = locomo.get("linear") if isinstance(locomo.get("linear"), Mapping) else {}
            fts = locomo.get("fts5_bm25") if isinstance(locomo.get("fts5_bm25"), Mapping) else {}
            locomo_summary = {
                "available": True,
                "corpus_files": locomo.get("corpus_files"),
                "total_cases": locomo.get("total_cases"),
                "linear_pass_rate": lin.get("pass_rate"),
                "fts5_pass_rate": fts.get("pass_rate"),
                "linear_recall": lin.get("mean_source_recall"),
                "fts5_recall": fts.get("mean_source_recall"),
            }

    scaling_highlights: list[dict[str, object]] = []
    scaling = retrieval.get("scaling")
    if isinstance(scaling, Mapping) and isinstance(scaling.get("scales"), list):
        for row in scaling["scales"]:
            if not isinstance(row, Mapping):
                continue
            lin = row.get("linear") if isinstance(row.get("linear"), Mapping) else {}
            fts = row.get("fts5_bm25") if isinstance(row.get("fts5_bm25"), Mapping) else {}
            scaling_highlights.append(
                {
                    "num_docs": row.get("num_docs"),
                    "linear_p95_ms": lin.get("p95_ms"),
                    "fts5_p95_ms": fts.get("p95_ms"),
                    "speedup_p95": row.get("speedup_p95"),
                    "fts5_index_build_ms": fts.get("index_build_ms"),
                    "fts5_incremental_reindex_ms": fts.get("incremental_reindex_ms"),
                    "fts5_top5_hit_rate": fts.get("top5_hit_rate"),
                }
            )

    stream_c = async_kernel.get("stream_cancellation") if isinstance(async_kernel.get("stream_cancellation"), Mapping) else {}
    sub_c = async_kernel.get("subprocess_cancellation") if isinstance(async_kernel.get("subprocess_cancellation"), Mapping) else {}
    conc = async_kernel.get("concurrency_scaling") if isinstance(async_kernel.get("concurrency_scaling"), Mapping) else {}
    fmt = async_kernel.get("telegram_formatter") if isinstance(async_kernel.get("telegram_formatter"), Mapping) else {}

    conc_highlights: list[dict[str, object]] = []
    if isinstance(conc.get("levels"), list):
        for lv in conc["levels"]:
            if not isinstance(lv, Mapping):
                continue
            conc_highlights.append(
                {
                    "concurrency": lv.get("concurrency"),
                    "wall_ms": lv.get("wall_ms"),
                    "turns_per_sec": lv.get("turns_per_sec"),
                    "event_loop_lag_p95_ms": lv.get("event_loop_lag_p95_ms"),
                    "threads_delta": lv.get("threads_delta"),
                    "threads_delta_under_load": lv.get("threads_delta_under_load"),
                    "rss_mib": lv.get("rss_mib"),
                }
            )

    kv_summary: dict[str, object]
    if kv_ablation.get("executed") and isinstance(kv_ablation.get("comparison"), Mapping):
        cmp_data = kv_ablation["comparison"]
        kv_summary = {
            "executed": True,
            "live": kv_ablation.get("live"),
            "server_cache_hit_rate_unfrozen": cmp_data.get("server_cache_hit_rate_unfrozen"),
            "server_cache_hit_rate_frozen": cmp_data.get("server_cache_hit_rate_frozen"),
            "prefix_breaks_unfrozen": cmp_data.get("prefix_breaks_unfrozen"),
            "prefix_breaks_frozen": cmp_data.get("prefix_breaks_frozen"),
            "uncached_input_tokens_saved_pct": cmp_data.get("uncached_input_tokens_saved_pct"),
            "estimated_input_cost_saved_pct": cmp_data.get("estimated_input_cost_saved_pct"),
        }
    else:
        kv_summary = {
            "executed": False,
            "live": False,
            "reason": kv_ablation.get("reason"),
        }

    return {
        "retrieval_sample": sample_summary,
        "retrieval_locomo": locomo_summary,
        "retrieval_scaling": scaling_highlights,
        "stream_cancel_p95_ms": stream_c.get("p95_ms"),
        "stream_cancel_dirty_messages": stream_c.get("dirty_messages_persisted"),
        "subprocess_cancel_p95_ms": sub_c.get("p95_ms"),
        "subprocess_orphans_remaining": sub_c.get("orphans_remaining"),
        "concurrency_scaling": conc_highlights,
        "telegram_formatter_msgs_per_sec": fmt.get("msgs_per_sec"),
        "telegram_formatter_valid": fmt.get("all_valid_utf16_chunks"),
        "kv_prefix_ablation": kv_summary,
    }


# 系统量化基准总入口：一键串行执行基准 A/B/(可选)C，并产出绑定 Git SHA 与运行环境的完整报告
def run_system_benchmark(
    *,
    scales: Sequence[int] = DEFAULT_BENCH_SCALES,
    queries: int = DEFAULT_BENCH_QUERIES,
    limit: int = 5,
    seed: int = 42,
    sample_data_dir: Path | None = None,
    sample_cases_path: Path | None = None,
    locomo_data_dir: Path | None = None,
    locomo_cases_path: Path | None = None,
    concurrencies: Sequence[int] = DEFAULT_BENCH_CONCURRENCIES,
    cancel_runs: int = DEFAULT_CANCEL_RUNS,
    subprocess_cancel_runs: int = DEFAULT_SUBPROCESS_CANCEL_RUNS,
    formatter_iterations: int = DEFAULT_FORMATTER_ITERATIONS,
    kv_llm: ModelInvoker | None = None,
    kv_turns: int = DEFAULT_KV_TURNS,
    kv_live: bool = False,
    kv_nonce: str | None = None,
    config_path: Path | None = None,
    tools_config: ToolsConfig | None = None,
    git_commit: str | None = None,
) -> dict[str, object]:
    _, _, loaded_cfg, owns_cfg = resolve_eval_tools_config(config_path, tools_config)
    try:
        retrieval_report = benchmark_retrieval_scaling(
            scales=scales,
            queries=queries,
            limit=limit,
            seed=seed,
            sample_data_dir=sample_data_dir,
            sample_cases_path=sample_cases_path,
            locomo_data_dir=locomo_data_dir,
            locomo_cases_path=locomo_cases_path,
            config_path=config_path,
            tools_config=loaded_cfg,
        )
        async_kernel_report = benchmark_async_kernel(
            cancel_runs=cancel_runs,
            subprocess_cancel_runs=subprocess_cancel_runs,
            concurrencies=concurrencies,
            formatter_iterations=formatter_iterations,
        )
        if kv_llm is not None:
            kv_report = benchmark_kv_prefix_ablation(
                kv_llm,
                turns=kv_turns,
                nonce=kv_nonce,
                live=kv_live,
            )
        else:
            kv_report = {
                "executed": False,
                "live": False,
                "reason": "未开启 --live-kv-ablation（离线基准不调用外部模型 API，避免伪造服务端 KV Cache 命中率）。",
            }
    finally:
        if owns_cfg and loaded_cfg is not None:
            asyncio.run(loaded_cfg.plugin_manager.terminate_all())

    failures = _collect_benchmark_failures(retrieval_report, async_kernel_report, kv_report)
    summary = _build_bench_summary(retrieval_report, async_kernel_report, kv_report)
    return {
        "mode": "bench",
        "git_commit": git_commit or current_git_commit(),
        "timestamp": datetime.now(UTC).isoformat(),
        "environment": collect_environment_info(),
        "summary": summary,
        "failures": failures,
        "retrieval_scaling": retrieval_report,
        "async_kernel": async_kernel_report,
        "kv_prefix_ablation": kv_report,
    }
