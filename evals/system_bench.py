"""可一键复现、口径透明的系统量化基准评测模块：检索扩展与准确率消融、异步微内核压测、Telegram 排版微基准与 KV Cache 前缀冻结消融。"""
from __future__ import annotations

import asyncio
import contextlib
import dataclasses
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
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from statistics import mean
from time import perf_counter

import httpx

from evals.common import current_git_commit, load_cases, resolve_eval_tools_config
from evals.search_eval import evaluate_search
from personal_assistant.agent.plugins import PluginManager, RetrieverProtocol
from personal_assistant.ai import (
    ApiProviderRegistry, AssistantMessage, AssistantMessageEvent, Context, LLMNotConfigured,
    ModelClient, ModelInvoker, ModelProfile, NoopModelClient, OpenAICompletionsProvider,
    StreamOptions, TokenUsage, serialize_context, unwrap_invoker,
)
from personal_assistant.ai.providers import AsyncProviderHttpClient
from personal_assistant.assistant.app import AssistantApp
from personal_assistant.assistant.channels import ChannelCapabilities, ChannelRegistry
from personal_assistant.assistant.channels.telegram_format import (
    TELEGRAM_MAX_MESSAGE_LEN, format_turn_usage_footer, render_telegram_html_chunks, utf16_len, validate_telegram_chunks,
)
from personal_assistant.assistant.commands import ToolsConfig
from personal_assistant.assistant.events import BaseEvent, EventBus, InboundMessage, OutboundMessage, StreamDelta, TurnAbortRequested
from personal_assistant.assistant.mailbox import TurnAbortedError
from personal_assistant.assistant.memory import LinearRetriever, MemoryStore
from personal_assistant.assistant.runtime import AssistantRuntime
from personal_assistant.shared.primitives import REPO_ROOT, require_positive_int
from plugins.fts5_retriever import FTS5Retriever
from plugins.tools.shell_tools import SandboxProcessManager, stop_task

DEFAULT_BENCH_SCALES: tuple[int, ...] = (100, 500, 2000, 5000)
DEFAULT_BENCH_CONCURRENCIES: tuple[int, ...] = (1, 10, 32)
DEFAULT_BENCH_QUERIES, DEFAULT_CANCEL_RUNS, DEFAULT_SUBPROCESS_CANCEL_RUNS = 50, 20, 10
DEFAULT_FORMATTER_ITERATIONS, DEFAULT_KV_TURNS, DEFAULT_CACHE_HIT_PRICE_RATIO = 500, 8, 0.1
_SYNTHETIC_REF_DAY = date(2026, 11, 20)
_BENCH_TOKEN_RE = re.compile(r"\[BENCH_TOKEN:([A-Za-z0-9_-]+)\]")
_PIDS_LINE_RE = re.compile(r"PIDS:(\d+):(\d+)")

# 4 维正交业务词池（单维 DF 约 8%-20%），以 4 维特征组合区分目标文档而非 DF=1 主键点查
_SYN_PROJECTS = ("Atlas网关", "Nova遥测", "Orion同步引擎", "Helios调度器", "Lumen控制台", "Vega记忆库", "Pulse值班服务", "Kestrel沙箱", "Solstice归档器", "Quasar索引器", "Zephyr总线", "Vertex审计")
_SYN_SUBSYSTEMS = ("SQLite WAL", "FTS5 BM25", "AsyncIO 邮箱", "SSE 流式推送", "POSIX 进程组", "DNS Pinning", "UTF-16 分块", "KV Cache 冻结", "TOAST 截断卸载", "BEGIN IMMEDIATE")
_SYN_ENVS = ("杭州机房", "上海节点", "北京边缘", "深圳灾备", "新加坡集群", "东京镜像", "本地开发机", "只读容器", "灰度预发环境", "压测隔离环境")
_SYN_ACTIONS = ("端口监听配置", "断路器超时阈值", "内存水位告警", "慢查询索引调优", "凭据权限审计", "跨会话取消回滚", "过期日程归档", "压缩游标推进", "连接池上限治理", "优雅停机排空")
_SYN_PROSE = (
    "架构评审要求全部状态变更路径保留单线程异步串行边界，避免隐式线程池与跨锁死锁，同时记录关键可观测指标便于事后回溯。",
    "安全基线明确约定所有外部网络访问必须经过公网 IP 校验与重定向剥头处理，本地文件读写严格收口在 workspace 白名单目录内。",
    "Engineering review emphasizes deterministic benchmarks with fixed seeds, reproducible datasets, and honest latency reporting across corpus scales.",
    "Operational runbook documents incremental fingerprint synchronization via mtime_ns, byte size, and inode tuple so unmodified files skip re-tokenization.",
    "长期记忆治理强调将高频追加的原始事实沉淀在独立 facts.md 中，仅通过后台异步归纳定期更新受限长的 MEMORY.md 目录索引。",
    "多端通道投递统一经 ChannelRegistry 能力路由与中心 SecretRedactor 脱敏，确保任何凭据、私钥与不透明会话编号均不经 SSE 泄漏。",
    "Performance profiling tracks event loop scheduling lag via a 5ms heartbeat probe alongside peak heap allocation and resident memory footprint.",
    "Release verification requires zero type-ignore comments in production trees, complete Chinese doc-comments, and strict architecture import guards.",
)

# 基准 C 确定性 8 轮个人助手多轮纯问答脚本（运行时统一追加纯文字约束防工具波动 + 每轮程序侧注入 1 条新事实）
_PURE_QA_PREFIX = "（纯概念分析，请勿调用任何工具）"
_KV_ABLATION_SCRIPT: tuple[tuple[str, str], ...] = (
    ("我们正在规划个人助手版本发布，请用三句话总结为什么单线程异步事件循环适合 I/O 密集型本地助手。", "项目排期：v2.4 发布窗口定在 2026-11-28 晚 20:00，由主干 rebase 合并。"),
    ("承接刚才的讨论，同时接入 Web 控制台、Telegram 与定时调度器时，跨通道会话隔离最需要注意哪三点？", "通道配置：Telegram 生产环境开启 HTML 富文本分块与单轮缓存脚注显示。"),
    ("如果用户在流式生成中途点击取消或执行 /new，为什么必须确保取消链路不会把半截脏消息落入 SQLite？", "稳定性要求：/new 必须先中止并等待在途回合退场，再推进会话压缩游标。"),
    ("结合前面提到的取消与持久化设计，SQLite 开启 WAL 与单连接串行写入能规避哪些并发问题？请简明概括。", "存储策略：状态库 chat_history.sqlite3 保持单连接 WAL 与 BEGIN IMMEDIATE 事务。"),
    ("接下来看检索子系统：当本地 Markdown 笔记增长到数千篇时，线性全表扫描为什么会成为延迟瓶颈？", "检索基线：SQLite FTS5 + BM25 插件使用文件指纹 (mtime_ns, size, ino) 做增量刷新。"),
    ("针对刚才的 FTS5 增量同步设计，如何做到既不阻塞主事件循环又避免多线程撞库？", "异步卸载规范：FTS5 重索引通过 asyncio.Lock + 单在途 Future 串行卸载到工作线程。"),
    ("回到多轮长对话成本优化：结合前六轮上下文，说明为何把新事实写进独立 facts.md 比改写系统前缀更省钱。", "成本观测：CacheMonitor 区分 cold_start、append 与 system/tools/message 前缀断档。"),
    ("最后请把前面七轮讨论浓缩成 4 条不超过 30 字的架构复盘要点。", "复盘结论：系统量化基准统一收口至 evals/system_bench.py 并绑定 git_commit。"),
)

# 基准 B.3 Telegram HTML 排版微基准复杂综合样本（标题 + 样式 + 嵌套列表 + 代码块 + 含链接 5 行表格 + emoji）
_TELEGRAM_BENCH_MARKDOWN = (
    "# 🚀 My Helper v2 系统基准测试日报\n\n"
    "本次回归覆盖 **单线程异步微内核**、*SQLite FTS5 检索*、~~旧版线性扫描~~ 与 `UTF-16` 安全分块。\n\n"
    "## 📊 核心检查清单\n"
    "- [x] **事件驱动微内核**：零业务线程锁，支持 `TurnAbortRequested` 毫秒级打断\n"
    "  - 子项 1：验证 `AssistantRuntime` + `SessionMailboxManager` 跨会话零串话\n"
    "  - 子项 2：校验 `aiosqlite` WAL 模式下 0 条脏消息落库 ✅\n"
    "- [x] **记忆检索与缓存**：\n  1. 对比 `linear` 与 `fts5_bm25` 在 100→5000 篇笔记下的 P95 加速比\n"
    "  2. 对比 `unfrozen_prefix` 与 `frozen_prefix` 的真实服务端 KV Cache 命中率\n\n"
    "## 🧪 关键代码片段\n```python\nasync def check_bounds(lhs: int, rhs: int) -> bool:\n"
    "    return lhs < rhs and (lhs & rhs) >= 0 and 'ok' != \"<bad>\"\n```\n\n"
    "## 📌 5 行对比结果（GitHub 表格含超链接）\n"
    "| 指标项 | 基线方案 | 当前方案 | 关键收益 | 源码入口 |\n| --- | --- | --- | --- | --- |\n"
    "| 记忆检索 | `linear` 扫描 | `fts5_bm25` | P95 加速 | [fts5_retriever.py](https://example.com/repo/plugins/fts5_retriever.py) |\n"
    "| 流式取消 | 等待超时 | `Task.cancel()` | 毫秒级收口 | [mailbox.py](https://example.com/repo/personal_assistant/assistant/mailbox.py) |\n"
    "| 进程回收 | 单进程 kill | POSIX `killpg` | 0 孤儿残留 | [shell_tools.py](https://example.com/repo/plugins/tools/shell_tools.py) |\n"
    "| 前缀缓存 | 每轮刷新索引 | 冻结 + `facts.md` | 0 前缀断档 | [context.py](https://example.com/repo/personal_assistant/assistant/context.py) |\n"
    "| 富文本排版 | 纯文本截断 | HTML 块装箱 | 合法 UTF-16 | [telegram_format.py](https://example.com/repo/personal_assistant/assistant/channels/telegram_format.py) |\n\n"
    "> 🔍 备注：含代理对与组合 emoji（🇨🇳 \U0001f468\u200d\U0001f4bb ⚡）用于验证 UTF-16 码元计数与安全分块边界。\n"
)


# 收集脱敏运行环境元信息（仅含 Python/OS/架构/CPU，绝不泄漏宿主机用户名或路径）
def collect_environment_info() -> dict[str, object]:
    return {"python_version": platform.python_version(), "platform": platform.platform(), "system": platform.system(), "machine": platform.machine(), "cpu_count": os.cpu_count()}


# 计算样本序列的线性插值百分位数（保留 3 位小数）
def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    pos = (len(ordered) - 1) * (pct / 100.0)
    low, high = int(pos), min(len(ordered) - 1, int(pos) + 1)
    return round(ordered[low] + (ordered[high] - ordered[low]) * (pos - low), 3)


# 汇总一组毫秒耗时样本的计数、极值、均值与核心分位数
def _latency_stats(samples_ms: Sequence[float]) -> dict[str, float | int]:
    if not samples_ms:
        return {"count": 0, "min_ms": 0.0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "max_ms": 0.0}
    vals = [float(v) for v in samples_ms]
    return {"count": len(vals), "min_ms": round(min(vals), 3), "mean_ms": round(mean(vals), 3), "p50_ms": _percentile(vals, 50.0), "p95_ms": _percentile(vals, 95.0), "p99_ms": _percentile(vals, 99.0), "max_ms": round(max(vals), 3)}


# 读取当前进程常驻内存 RSS（MiB）：Linux 优先 /proc/self/status，其余 POSIX 走 ps，回退 ru_maxrss（严格区分 darwin bytes 与 Linux KiB）
def _current_rss_mib() -> float:
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        with contextlib.suppress(OSError):
            for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("VmRSS:") and len(parts := line.split()) >= 2 and parts[1].isdigit():
                    return round(int(parts[1]) / 1024.0, 3)
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        proc = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True, check=True, timeout=5)
        if proc.stdout.strip().isdigit():
            return round(int(proc.stdout.strip()) / 1024.0, 3)
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(usage / ((1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0), 3)


# 计算两个可选浮点数的差值（a - b），任一非数字返回 None
def _opt_diff(a: object, b: object, digits: int = 4) -> float | None:
    if isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b, (int, float)) and not isinstance(b, bool):
        return round(float(a) - float(b), digits)
    return None


# 按嵌套键路径安全读取映射字段，消除重复 isinstance(..., Mapping) 样板
def _dig(obj: object, *keys: str) -> object:
    cur = obj
    for key in keys:
        if not isinstance(cur, Mapping):
            return None
        cur = cur.get(key)
    return cur


# 按配置构造全新隔离的 fts5_bm25 检索器（确保每次冷建索引），退出上下文时自动关库
@contextlib.contextmanager
def _fresh_fts5_retriever(tools_config: ToolsConfig | None) -> Iterator[RetrieverProtocol]:
    ret: RetrieverProtocol = (tools_config.build_retriever(override_name="fts5_bm25") if tools_config is not None else None) or FTS5Retriever()
    try:
        yield ret
    finally:
        if callable(close_fn := getattr(ret, "close", None)):
            close_fn()


# 在指定检索集上同口径对比 linear 与 fts5_bm25 的通过率、Recall、MRR、负例干净度与均值延迟
def _compare_retrievers_on_dataset(data_dir: Path, cases_path: Path, *, tools_config: ToolsConfig | None, root: str = "data/memory", limit: int = 5) -> dict[str, object]:
    cases = load_cases(cases_path)
    linear_mem = MemoryStore(data_dir, create_dirs=False, retriever=LinearRetriever())
    lin_sum = evaluate_search(linear_mem, cases, root=root, limit=limit)["summary"]
    with _fresh_fts5_retriever(tools_config) as fts5_ret:
        fts_sum = evaluate_search(MemoryStore(data_dir, create_dirs=False, retriever=fts5_ret), cases, root=root, limit=limit)["summary"]
    assert isinstance(lin_sum, Mapping) and isinstance(fts_sum, Mapping)
    return {
        "available": True, "corpus_files": linear_mem.count_files(), "total_cases": len(cases), "limit": limit,
        "linear": dict(lin_sum), "fts5_bm25": dict(fts_sum),
        "delta_fts5_minus_linear": {k: _opt_diff(fts_sum.get(k), lin_sum.get(k), digits=3 if k == "mean_latency_ms" else 4) for k in ("pass_rate", "mean_source_recall", "mean_mrr", "mean_quote_coverage", "negative_clean_rate", "mean_latency_ms")},
    }


# 以固定种子生成 ~3.8KB/篇的双语个人助手笔记语料：背景笔记共享查询维度（单维 DF 约 8%-20%），目标笔记靠 4 维特征组合区分
def _generate_synthetic_corpus(memory_dir: Path, *, num_docs: int, num_queries: int, seed: int) -> tuple[list[tuple[str, str]], float, float, float]:
    memory_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    all_combos = [(p, s, e, a) for p in _SYN_PROJECTS for s in _SYN_SUBSYSTEMS for e in _SYN_ENVS for a in _SYN_ACTIONS]
    rng.shuffle(all_combos)
    target_combos, target_set = all_combos[:num_queries], set(all_combos[:num_queries])
    chosen_docs = rng.sample(range(num_docs), num_queries) if num_queries <= num_docs else [rng.randrange(num_docs) for _ in range(num_queries)]
    target_by_doc: dict[int, list[tuple[str, str, str, str]]] = {}
    query_specs: list[tuple[str, str]] = []
    for combo, doc_idx in zip(target_combos, chosen_docs, strict=True):
        target_by_doc.setdefault(doc_idx, []).append(combo)
        query_specs.append((" ".join(combo), f"data/memory/note_{doc_idx + 1:05d}.md"))

    term_doc_counts, total_bytes = dict[str, int](), 0
    for idx in range(num_docs):
        bg: list[tuple[str, str, str, str]] = []
        while len(bg) < 2:
            if (cand := (rng.choice(_SYN_PROJECTS), rng.choice(_SYN_SUBSYSTEMS), rng.choice(_SYN_ENVS), rng.choice(_SYN_ACTIONS))) not in target_set:
                bg.append(cand)
        (p1, s1, e1, a1), (p2, s2, e2, a2) = bg
        note_date = f"2026-{(idx % 10) + 1:02d}-{(idx % 27) + 1:02d}"
        lines = [
            f"# {note_date} 个人工程笔记 #{idx + 1:05d}：{p1} 与 {s1}", "", f"## 巡检记录 / {e1} · {a1}",
            f"- 归档条目 DOC-{idx + 1:05d}：在 {e1} 排查 {p1} 的 {a1}，底层涉及 {s1} 组件状态核验。",
            f"- 协同事项：{p2} 在 {e2} 同步开展 {a2}，并对比 {s2} 在持续写入下的尾延迟表现。",
            *(f"- [{note_date} 备忘 {k + 1:02d}] {_SYN_PROSE[(idx + k) % len(_SYN_PROSE)]}" for k in range(18)),
            f"- 复核截止：批次 B{(idx % 24) + 1:02d} 需在 2026-12-28 前完成回溯验收。[until: 2026-12-31]",
        ]
        doc_terms = {p1, s1, e1, a1, p2, s2, e2, a2}
        if idx in target_by_doc:
            lines.extend(["", "## 关键决策与专项基线 / Target Record", *(f"- [{note_date}] 专项基线：{tp} 在 {te} 围绕 {ts} 完成 {ta} 终审并落地监控告警。[until: 2026-12-31]" for tp, ts, te, ta in target_by_doc[idx])])
            for combo in target_by_doc[idx]:
                doc_terms.update(combo)
        for term in doc_terms:
            term_doc_counts[term] = term_doc_counts.get(term, 0) + 1
        content = "\n".join(lines) + "\n"
        (memory_dir / f"note_{idx + 1:05d}.md").write_text(content, encoding="utf-8")
        total_bytes += len(content.encode("utf-8"))

    target_terms = [t for combo in target_combos for t in combo]
    avg_df = round(mean(term_doc_counts.get(t, 0) / num_docs for t in target_terms), 4) if (num_docs and target_terms) else 0.0
    return query_specs, round(total_bytes / num_docs, 1), round(total_bytes / 1024.0, 2), avg_df


# 在给定 MemoryStore 上顺序计时执行全部查询并返回延迟统计与 Top-5 命中率
def _run_timed_search_queries(memory: MemoryStore, query_specs: Sequence[tuple[str, str]], *, limit: int) -> dict[str, float | int]:
    lats, hits_ok = list[float](), 0
    for q_text, expected_path in query_specs:
        t0 = perf_counter()
        hits = memory.search_hits(q_text, root="data/memory", limit=limit, today=_SYNTHETIC_REF_DAY)
        lats.append((perf_counter() - t0) * 1000.0)
        hits_ok += int(any(h.path == expected_path for h in hits[:5]))
    return {**_latency_stats(lats), "top5_hit_rate": round(hits_ok / max(len(query_specs), 1), 4)}


# 基准 A：记忆检索准确度对照（sample_cases + 可选 LoCoMo Search）与多规模语料扩展性压测
def benchmark_retrieval_scaling(
    *, scales: Sequence[int] = DEFAULT_BENCH_SCALES, queries: int = DEFAULT_BENCH_QUERIES, limit: int = 5, seed: int = 42,
    sample_data_dir: Path | None = None, sample_cases_path: Path | None = None,
    locomo_data_dir: Path | None = None, locomo_cases_path: Path | None = None,
    config_path: Path | None = None, tools_config: ToolsConfig | None = None,
) -> dict[str, object]:
    if not scales:
        raise ValueError("scales 不能为空。")
    valid_scales = tuple(require_positive_int(s, "scale") for s in scales)
    valid_queries, valid_limit = require_positive_int(queries, "queries"), require_positive_int(limit, "limit")
    _, _, loaded_cfg, owns_cfg = resolve_eval_tools_config(config_path, tools_config)
    s_data, s_cases = (sample_data_dir or (REPO_ROOT / "evals" / "sample_data")).resolve(), (sample_cases_path or (REPO_ROOT / "evals" / "sample_cases.jsonl")).resolve()
    try:
        sample_cmp = _compare_retrievers_on_dataset(s_data, s_cases, tools_config=loaded_cfg, limit=valid_limit)
        locomo_cmp: dict[str, object] = (
            _compare_retrievers_on_dataset(locomo_data_dir.resolve(), locomo_cases_path.resolve(), tools_config=loaded_cfg, limit=valid_limit)
            if (locomo_data_dir and locomo_cases_path and locomo_data_dir.is_dir() and locomo_cases_path.is_file())
            else {"available": False, "reason": "未提供或本地不存在 LoCoMo Search 数据集（可通过 --mode download --dataset locomo 获取）。"}
        )
        scale_rows: list[dict[str, object]] = []
        for scale_idx, num_docs in enumerate(valid_scales):
            with tempfile.TemporaryDirectory(prefix=f"bench-retrieval-{num_docs}-") as tmp:
                data_dir = Path(tmp) / "data"
                memory_dir = data_dir / "memory"
                q_specs, avg_bytes, total_kib, avg_df = _generate_synthetic_corpus(memory_dir, num_docs=num_docs, num_queries=valid_queries, seed=seed + scale_idx)
                lin_res = _run_timed_search_queries(MemoryStore(data_dir, create_dirs=False, retriever=LinearRetriever()), q_specs, limit=valid_limit)
                with _fresh_fts5_retriever(loaded_cfg) as fts5_ret:
                    fts5_mem = MemoryStore(data_dir, create_dirs=False, retriever=fts5_ret)
                    t_build = perf_counter()
                    fts5_mem.search_hits("Atlas网关 SQLite WAL 杭州机房", root="data/memory", limit=valid_limit, today=_SYNTHETIC_REF_DAY)
                    index_build_ms = round((perf_counter() - t_build) * 1000.0, 3)
                    fts_res = _run_timed_search_queries(fts5_mem, q_specs, limit=valid_limit)
                    inc_marker = f"星云增量验收窗口-{seed}-{num_docs}"
                    with (memory_dir / "note_00001.md").open("a", encoding="utf-8") as fh:
                        fh.write(f"\n- [2026-11-20] 增量索引实测：{inc_marker} 熔断策略切换为 180ms。\n")
                    t_inc = perf_counter()
                    inc_hits = fts5_mem.search_hits(f"{inc_marker} 熔断策略", root="data/memory", limit=valid_limit, today=_SYNTHETIC_REF_DAY)
                    inc_ms, inc_hit = round((perf_counter() - t_inc) * 1000.0, 3), any(h.path == "data/memory/note_00001.md" for h in inc_hits)
                scale_rows.append({
                    "num_docs": num_docs, "avg_doc_bytes": avg_bytes, "total_corpus_kib": total_kib, "avg_query_term_df_ratio": avg_df,
                    "linear": lin_res, "fts5_bm25": {"index_build_ms": index_build_ms, "incremental_reindex_ms": inc_ms, "incremental_hit": inc_hit, **fts_res},
                    "speedup_p95": round(float(lin_res["p95_ms"]) / max(float(fts_res["p95_ms"]), 0.001), 2),
                    "speedup_mean": round(float(lin_res["mean_ms"]) / max(float(fts_res["mean_ms"]), 0.001), 2),
                })
        return {
            "accuracy": {"sample_cases": sample_cmp, "locomo_search": locomo_cmp},
            "scaling": {
                "seed": seed, "queries": valid_queries, "limit": valid_limit, "scales": scale_rows,
                "methodology": (
                    "合成语料采用 4 维业务属性正交组合（单维词频 DF 约 8%-20%、单篇 ~3.8KB 双语笔记），避免 DF=1 主键点查失真；"
                    "fts5_bm25 端到端耗时诚实包含 MemoryStore.iter_searchable_files 安全目录扫描与文件指纹校验（含 O(N) stat 开销，非纯 O(log N) SQL）；"
                    "index_build_ms 为全新 FTS5Retriever 冷建全量索引+首次查询耗时；incremental_reindex_ms 为热索引改写单篇后增量同步+命中验证耗时。"
                ),
            },
        }
    finally:
        if owns_cfg and loaded_cfg is not None:
            asyncio.run(loaded_cfg.plugin_manager.terminate_all())


# 基准 B.3：Telegram HTML 富文本排版吞吐与 UTF-16 合法性微基准（复用 telegram_format 共享严格校验器）
def benchmark_telegram_formatter(*, iterations: int = DEFAULT_FORMATTER_ITERATIONS, max_len: int = TELEGRAM_MAX_MESSAGE_LEN) -> dict[str, object]:
    valid_iters, valid_max = require_positive_int(iterations, "iterations"), require_positive_int(max_len, "max_len")
    fh, fp = format_turn_usage_footer({"prompt_tokens": 18420, "cached_tokens": 16128, "completion_tokens": 486, "llm_calls": 2})
    samples_ms, last_chunks, under_limit, t_total = list[float](), list[tuple[str, str]](), True, perf_counter()
    for _ in range(valid_iters):
        t0 = perf_counter()
        chunks = render_telegram_html_chunks(_TELEGRAM_BENCH_MARKDOWN, max_len=valid_max, footer_html=fh, footer_plain=fp)
        samples_ms.append((perf_counter() - t0) * 1000.0)
        last_chunks = chunks
        if not chunks or any(utf16_len(h) > valid_max or utf16_len(p) > valid_max for h, p in chunks):
            under_limit = False
    total_ms = round((perf_counter() - t_total) * 1000.0, 3)
    errors = validate_telegram_chunks(last_chunks, max_len=valid_max)
    return {
        "iterations": valid_iters, "max_len_utf16": valid_max, "sample_chars": len(_TELEGRAM_BENCH_MARKDOWN),
        "sample_utf16_len": utf16_len(_TELEGRAM_BENCH_MARKDOWN), "chunks_per_render": len(last_chunks),
        "total_ms": total_ms, "msgs_per_sec": round(valid_iters / max(total_ms / 1000.0, 1e-6), 2),
        "all_valid_utf16_chunks": under_limit and not errors, "validation_errors": errors, **_latency_stats(samples_ms),
    }


# 基准测试专用单线程通道适配器：托管 bench:* 会话并记录全部出站投递供完整性与防串话核验
class _BenchChannel:
    # 初始化通道标识、能力声明与出站记录表
    def __init__(self) -> None:
        self.channel_id, self.chat_prefixes = "bench", ("bench:",)
        self.mirrors_proactive_to_peers = self.receives_proactive_mirror = self._running = False
        self.capabilities = ChannelCapabilities(chat_prefixes=("bench:",), default_chat_id="bench:default", supports_streaming=True)
        self.delivered_by_chat: dict[str, list[OutboundMessage]] = {}

    # 判定是否拥有 bench:* 前缀会话
    def owns(self, chat_id: str) -> bool:
        return chat_id.startswith("bench:") and len(chat_id) > len("bench:")

    # 返回通道就绪态
    def is_ready(self) -> bool:
        return self._running

    # 返回脱敏运行状态快照
    def status_snapshot(self) -> Mapping[str, object]:
        return {"state": "running" if self._running else "stopped", "ready": self._running}

    # 启动通道适配器
    async def start(self, bus: EventBus, registry: ChannelRegistry) -> None:
        del bus, registry
        self._running = True

    # 记录出站投递消息
    async def deliver(self, event: OutboundMessage) -> None:
        self.delivered_by_chat.setdefault(event.chat_id, []).append(event)

    # 停止通道适配器
    async def stop(self) -> None:
        self._running = False


# 紧凑纯单线程 asyncio 本地回环 OpenAI SSE 服务（零额外线程）：支持 stall 取消压测与 stream 固定间隔推流
class _LocalMockOpenAIServer:
    # 初始化推流模式、分片参数与连接协程追踪集
    def __init__(self, *, mode: str, chunks: int = 5, chunk_delay_s: float = 0.012, stall_timeout_s: float = 15.0) -> None:
        self._mode, self._chunks, self._chunk_delay_s, self._stall_timeout_s = mode, chunks, chunk_delay_s, stall_timeout_s
        self._server: asyncio.AbstractServer | None = None
        self.base_url, self._stop, self._tasks = "", asyncio.Event(), set[asyncio.Task[None]]()

    # 返回仍在途的客户端连接协程数（供取消后验真 TCP/SSE 连接彻底断连）
    @property
    def active_clients(self) -> int:
        return sum(1 for t in self._tasks if not t.done())

    # 绑定 127.0.0.1 随机空闲端口并开始监听
    async def start(self, *, backlog: int = 128) -> None:
        # 注册并跟踪单个客户端连接协程
        def _accept(r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
            t = asyncio.create_task(self._handle(r, w))
            self._tasks.add(t)
            t.add_done_callback(self._tasks.discard)

        self._server = await asyncio.start_server(_accept, "127.0.0.1", 0, backlog=max(64, backlog))
        self.base_url = f"http://127.0.0.1:{int(self._server.sockets[0].getsockname()[1])}/v1"

    # 解析 HTTP/1.1 请求体末条用户消息并按模式输出 SSE 帧
    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=5.0)
            cl = next((int(v.strip()) for ln in head.decode("latin-1", "ignore").split("\r\n")[1:] if ":" in ln and ln.split(":", 1)[0].strip().lower() == "content-length" and (v := ln.split(":", 1)[1]).strip().isdigit()), 0)
            body = await asyncio.wait_for(reader.readexactly(cl), timeout=5.0) if cl > 0 else b""
            user_text = ""
            with contextlib.suppress(UnicodeDecodeError, json.JSONDecodeError):
                if body:
                    user_text = next((str(m.get("content") or "") for m in reversed(json.loads(body.decode("utf-8")).get("messages", [])) if isinstance(m, dict) and m.get("role") == "user"), "")
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nConnection: close\r\n\r\n")
            await writer.drain()
            if self._mode == "stall":
                writer.write(f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': '首字流开始...'}}]}, ensure_ascii=False)}\n\n".encode("utf-8"))
                await writer.drain()
                eof_t, stop_t = asyncio.create_task(reader.read(1)), asyncio.create_task(self._stop.wait())
                try:
                    await asyncio.wait({eof_t, stop_t}, timeout=self._stall_timeout_s, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    for t in (eof_t, stop_t):
                        t.cancel()
                    await asyncio.gather(eof_t, stop_t, return_exceptions=True)
                return
            tok = m.group(1) if (m := _BENCH_TOKEN_RE.search(user_text)) else "UNKNOWN"
            for i in range(1, self._chunks + 1):
                if self._stop.is_set():
                    return
                if self._chunk_delay_s > 0.0:
                    await asyncio.sleep(self._chunk_delay_s)
                delta: dict[str, object] = {"content": f"[{tok}:part{i}]"} | ({"role": "assistant"} if i == 1 else {})
                writer.write(f"data: {json.dumps({'choices': [{'index': 0, 'delta': delta, 'finish_reason': None}]}, ensure_ascii=False)}\n\n".encode("utf-8"))
                await writer.drain()
            done = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 128, "prompt_cache_hit_tokens": 64, "completion_tokens": 32}}
            writer.write(f"data: {json.dumps(done, ensure_ascii=False)}\n\ndata: [DONE]\n\n".encode("utf-8"))
            await writer.drain()
        except (asyncio.CancelledError, ConnectionError, OSError, TimeoutError, asyncio.IncompleteReadError):
            return
        finally:
            writer.close()
            with contextlib.suppress(OSError):
                await writer.wait_closed()

    # 幂等关闭模拟服务端并回收全部在途客户端协程
    async def aclose(self) -> None:
        self._stop.set()
        if self._server is not None:
            self._server.close()
        for t in list(self._tasks):
            t.cancel()
        if self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)
        self._tasks.clear()
        if self._server is not None:
            await self._server.wait_closed()
            self._server = None


# 共享异步上下文管理器：统一装配并确定性回收 loopback ModelClient + AssistantApp + AssistantRuntime + _BenchChannel
@contextlib.asynccontextmanager
async def _open_bench_runtime(tmp_path: Path, base_url: str, *, max_connections: int = 32, max_mailboxes: int = 256) -> AsyncIterator[tuple[AssistantApp, AssistantRuntime, _BenchChannel]]:
    resolved = tmp_path.resolve()
    http_client = AsyncProviderHttpClient(trust_env=False, limits=httpx.Limits(max_connections=max(32, max_connections), max_keepalive_connections=max(16, max_connections)))
    registry = ApiProviderRegistry({"openai-completions": OpenAICompletionsProvider(http_client=http_client)})
    no_tools = ToolsConfig(enabled_tools=(), files={}, commands=(), plugin_manager=PluginManager(project_root=resolved), project_root=resolved, restrict_tools=True)
    app = await AssistantApp.create(
        data_root=resolved / "data", tools_config=no_tools,
        llm=ModelClient(profile=ModelProfile(name="bench-loopback", api="openai-completions", base_url=base_url, model="bench-mock", api_key="bench-local-key"), registry=registry),
        auto_consolidate=False, auto_compact=False, max_session_mailboxes=max_mailboxes,
    )
    runtime, channel = AssistantRuntime(app, start_scheduler=False, start_watchman=False), _BenchChannel()
    runtime.register_channel(channel)
    await runtime.start()
    try:
        yield app, runtime, channel
    finally:
        await runtime.aclose()
        await registry.aclose_all()
        await http_client.aclose()


# 派发入站消息并等待首个 StreamDelta 到达，确保取消精准发生在活跃 SSE 流中途
async def _dispatch_until_first_delta(runtime: AssistantRuntime, *, chat_id: str, text: str, corr_id: str) -> asyncio.Future[None]:
    first_delta = asyncio.Event()

    # 捕获目标关联号的首条流式正文增量并唤醒等待者
    def _on_delta(event: BaseEvent) -> None:
        if isinstance(event, StreamDelta) and event.correlation_id == corr_id:
            first_delta.set()

    unsub = runtime.bus.subscribe(StreamDelta, _on_delta)
    try:
        fut = await runtime.dispatch_inbound(InboundMessage(chat_id=chat_id, channel_id="bench", text=text, correlation_id=corr_id))
        await asyncio.wait_for(first_delta.wait(), timeout=5.0)
        return fut
    finally:
        unsub()


# 异步检查指定 OS PID 是否已彻底退出（ESRCH / ProcessLookupError 表示零残留）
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
            return exc.errno == errno.ESRCH
        await asyncio.sleep(0.02)
    return False


# 基准 B.1a：真实 AssistantRuntime + SessionMailbox + aiosqlite + 本地回环慢速 SSE 流式取消压测
async def _benchmark_stream_cancellation_async(*, runs: int) -> dict[str, object]:
    server = _LocalMockOpenAIServer(mode="stall", stall_timeout_s=15.0)
    await server.start()
    abort_ms, new_sess_ms, new_sess_runs, drained_ok = list[float](), list[float](), max(1, min(runs, 10)), True
    spurious = dirty_abort = dirty_new = total_rows = active_after = 0
    try:
        with tempfile.TemporaryDirectory(prefix="bench-cancel-stream-") as tmp:
            async with _open_bench_runtime(Path(tmp), server.base_url) as (app, runtime, channel):
                for idx in range(runs):
                    cid, corr = f"bench:cancel-{idx}", f"corr-cancel-{idx}-{uuid.uuid4().hex[:6]}"
                    fut = await _dispatch_until_first_delta(runtime, chat_id=cid, text=f"流式取消压测 #{idx}", corr_id=corr)
                    t0 = perf_counter()
                    await runtime.bus.publish(TurnAbortRequested(chat_id=cid, reason="bench_abort", clear_pending=True, target_correlation_id=corr))
                    aborted_ok = False
                    try:
                        await asyncio.wait_for(fut, timeout=5.0)
                    except TurnAbortedError:
                        aborted_ok = True
                    if not aborted_ok:
                        raise RuntimeError(f"取消回合 {cid} 未触发 TurnAbortedError，存在假绿风险。")
                    abort_ms.append((perf_counter() - t0) * 1000.0)
                    if app.is_session_busy(cid):
                        raise RuntimeError(f"取消回合后会话 {cid} 仍处于忙态。")
                    spurious += len(channel.delivered_by_chat.get(cid, ()))
                    dirty_abort += len(await app.state.active_messages(cid))

                for idx in range(new_sess_runs):
                    cid = f"bench:new-sess-{idx}"
                    fut1 = await _dispatch_until_first_delta(runtime, chat_id=cid, text=f"/new 首轮 #{idx}", corr_id=f"c1-{idx}")
                    fut2 = await runtime.dispatch_inbound(InboundMessage(chat_id=cid, channel_id="bench", text=f"/new 排队 #{idx}", correlation_id=f"c2-{idx}"))
                    t0 = perf_counter()
                    await app.start_new_session(cid)
                    new_sess_ms.append((perf_counter() - t0) * 1000.0)
                    if any(not f.done() or f.cancelled() or not isinstance(f.exception(), TurnAbortedError) for f in (fut1, fut2)):
                        drained_ok = False
                    if app.is_session_busy(cid):
                        raise RuntimeError(f"start_new_session 后会话 {cid} 仍处于忙态。")
                    spurious += len(channel.delivered_by_chat.get(cid, ()))
                    dirty_new += len(await app.state.active_messages(cid))

                total_rows = await app.state.max_message_id()
                deadline = time.monotonic() + 1.0
                while server.active_clients > 0 and time.monotonic() < deadline:
                    await asyncio.sleep(0.01)
                active_after = server.active_clients
    finally:
        await server.aclose()
    return {
        "runs": runs, **_latency_stats(abort_ms), "dirty_messages_persisted": max(dirty_abort + dirty_new, total_rows),
        "spurious_deliveries": spurious, "server_active_clients_after_cancel": active_after,
        "start_new_session": {"runs": new_sess_runs, **_latency_stats(new_sess_ms), "dirty_messages_persisted": dirty_new, "drained_pending_verified": drained_ok},
    }


# 基准 B.1b：真实 SandboxProcessManager + stop_task 终止双层父子进程组（取消前验存活与同 PGID，取消后验 0 孤儿）
async def _benchmark_subprocess_cancellation_async(*, runs: int) -> dict[str, object]:
    latencies_ms, orphans, stopped_ok, pre_alive = list[float](), 0, 0, True
    with tempfile.TemporaryDirectory(prefix="bench-cancel-proc-") as tmp:
        tmp_path = Path(tmp)
        script = tmp_path / "spawn_tree.py"
        script.write_text("import os, subprocess, sys, time\nchild = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\nprint(f'PIDS:{os.getpid()}:{child.pid}', flush=True)\ntime.sleep(60)\n", encoding="utf-8")
        cmd = f"{shlex.quote(sys.executable)} {shlex.quote(str(script))}"
        manager = SandboxProcessManager(max_executions=max(12, runs + 2))
        try:
            for _ in range(runs):
                started = await manager.start_command(cmd, cwd=tmp_path, run_in_background=True, yield_time_ms=0, hard_timeout_s=0.0)
                if started.execution_id is None:
                    raise RuntimeError("后台沙箱子进程未返回有效 execution_id。")
                exec_id, collected, ppid, cpid, deadline = started.execution_id, started.output, 0, 0, time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    if (m := _PIDS_LINE_RE.search(collected)) is not None:
                        ppid, cpid = int(m.group(1)), int(m.group(2))
                        break
                    collected += (await manager.read_output(exec_id, wait_seconds=1.0)).output
                if ppid <= 0 or cpid <= 0 or os.getpid() in {ppid, cpid}:
                    raise RuntimeError(f"未能解析派生父子进程 PID，输出：{collected!r}")
                try:
                    os.kill(ppid, 0)
                    os.kill(cpid, 0)
                    pre_alive = pre_alive and (os.getpgid(ppid) == os.getpgid(cpid))
                except OSError:
                    pre_alive = False
                t0 = perf_counter()
                stop_res = await stop_task(exec_id, sandbox_manager=manager)
                latencies_ms.append((perf_counter() - t0) * 1000.0)
                stopped_ok += int(not stop_res.is_error and _dig(stop_res.details, "status") == "stopped")
                for pid in (ppid, cpid):
                    orphans += int(not await _pid_is_dead(pid, timeout=1.5))
        finally:
            await manager.aclose()
    return {"runs": runs, "stopped_ok_count": stopped_ok, "pre_stop_liveness_verified": pre_alive, "orphans_remaining": orphans, **_latency_stats(latencies_ms)}


# 基准 B.2：多会话并发吞吐、5ms 事件循环心跳延迟、常驻线程水位与内存采样
async def _benchmark_concurrency_scaling_async(*, concurrencies: Sequence[int], stream_chunks: int = 5, chunk_delay_ms: float = 12.0, heartbeat_interval_ms: float = 5.0) -> dict[str, object]:
    server = _LocalMockOpenAIServer(mode="stream", chunks=stream_chunks, chunk_delay_s=chunk_delay_ms / 1000.0)
    await server.start(backlog=max(128, max(concurrencies) * 2))
    levels, interval_s = list[dict[str, object]](), heartbeat_interval_ms / 1000.0
    try:
        for conc in concurrencies:
            with tempfile.TemporaryDirectory(prefix=f"bench-conc-{conc}-") as tmp:
                threads_before = threading.active_count()
                async with _open_bench_runtime(Path(tmp), server.base_url, max_connections=max(32, conc), max_mailboxes=max(256, conc + 16)) as (app, runtime, channel):
                    threads_setup = threading.active_count()
                    threads_peak, lags_ms, probe_stop = max(threads_before, threads_setup), list[float](), asyncio.Event()

                    # 以 5ms 周期采样事件循环调度抖动与并发峰值线程数
                    async def _heartbeat() -> None:
                        nonlocal threads_peak
                        expected = perf_counter() + interval_s
                        while not probe_stop.is_set():
                            await asyncio.sleep(interval_s)
                            now = perf_counter()
                            lags_ms.append(max(0.0, (now - expected) * 1000.0))
                            threads_peak = max(threads_peak, threading.active_count())
                            expected = now + interval_s

                    was_tracing = tracemalloc.is_tracing()
                    if not was_tracing:
                        tracemalloc.start()
                    tracemalloc.reset_peak()
                    probe_task = asyncio.create_task(_heartbeat())
                    try:
                        expected_map = {f"bench:c{conc}-s{i:03d}": (f"C{conc}S{i:03d}", "".join(f"[C{conc}S{i:03d}:part{k}]" for k in range(1, stream_chunks + 1))) for i in range(conc)}
                        t0 = perf_counter()
                        futs = [await runtime.dispatch_inbound(InboundMessage(chat_id=cid, channel_id="bench", text=f"并发压测 [BENCH_TOKEN:{tok}]", correlation_id=f"corr-{tok}")) for cid, (tok, _) in expected_map.items()]
                        await asyncio.gather(*futs)
                        wall_ms = round((perf_counter() - t0) * 1000.0, 3)
                        threads_peak = max(threads_peak, threading.active_count())
                        probe_stop.set()
                        await probe_task
                        tracemalloc_peak_mib = round(tracemalloc.get_traced_memory()[1] / (1024.0 * 1024.0), 3)
                        all_toks, complete, persisted, crosstalk = [tok for tok, _ in expected_map.values()], 0, 0, 0
                        for cid, (tok, exp) in expected_map.items():
                            dlv = channel.delivered_by_chat.get(cid, [])
                            complete += int(len(dlv) == 1 and dlv[0].text == exp)
                            crosstalk += sum(1 for m in dlv if any(o != tok and f"[{o}:" in m.text for o in all_toks))
                            rows = await app.state.active_messages(cid)
                            persisted += int(len(rows) == 2 and rows[0].get("role") == "user" and rows[1].get("content") == exp)
                            crosstalk += sum(1 for r in rows if any(o != tok and f"[{o}:" in str(r.get("content") or "") for o in all_toks))
                        rss_mib = _current_rss_mib()
                    finally:
                        probe_stop.set()
                        if not probe_task.done():
                            probe_task.cancel()
                            with contextlib.suppress(BaseException):
                                await probe_task
                        if not was_tracing:
                            tracemalloc.stop()
                lag_st = _latency_stats(lags_ms)
                levels.append({
                    "concurrency": conc, "wall_ms": wall_ms, "turns_per_sec": round(conc / max(wall_ms / 1000.0, 1e-6), 2),
                    "heartbeat_samples": lag_st["count"], "event_loop_lag_p50_ms": lag_st["p50_ms"], "event_loop_lag_p95_ms": lag_st["p95_ms"], "event_loop_lag_max_ms": lag_st["max_ms"],
                    "threads_before": threads_before, "threads_after_setup": threads_setup, "threads_peak": threads_peak,
                    "threads_delta": threads_peak - threads_before, "threads_delta_under_load": threads_peak - threads_setup,
                    "tracemalloc_peak_mib": tracemalloc_peak_mib, "rss_mib": rss_mib, "replies_complete": complete,
                    "persisted_verified": persisted, "all_replies_complete": complete == conc and persisted == conc, "crosstalk_count": crosstalk,
                })
    finally:
        await server.aclose()
    return {
        "stream_chunks_per_turn": stream_chunks, "chunk_delay_ms": chunk_delay_ms, "simulated_turn_io_ms": round(stream_chunks * chunk_delay_ms, 2),
        "heartbeat_interval_ms": heartbeat_interval_ms, "levels": levels,
        "thread_model_note": "主事件循环单线程执行全部会话协程；额外 +1 常驻线程来自 aiosqlite 单连接 SQLite 工作线程，不随并发会话数线性增长。",
        "max_threads_delta_under_load": max((int(lv["threads_delta_under_load"]) for lv in levels), default=0),
    }


# 基准 B 公开同步入口：串联流式取消、沙箱子进程组取消、多会话并发与 Telegram 排版微基准
def benchmark_async_kernel(
    *, cancel_runs: int = DEFAULT_CANCEL_RUNS, subprocess_cancel_runs: int = DEFAULT_SUBPROCESS_CANCEL_RUNS,
    concurrencies: Sequence[int] = DEFAULT_BENCH_CONCURRENCIES, formatter_iterations: int = DEFAULT_FORMATTER_ITERATIONS,
) -> dict[str, object]:
    if not concurrencies:
        raise ValueError("concurrencies 不能为空。")
    v_cancel, v_sub = require_positive_int(cancel_runs, "cancel_runs"), require_positive_int(subprocess_cancel_runs, "subprocess_cancel_runs")
    v_concs, v_fmt = tuple(require_positive_int(c, "concurrency") for c in concurrencies), require_positive_int(formatter_iterations, "formatter_iterations")

    # 在单一事件循环内依次执行全部微内核压测
    async def _run() -> dict[str, object]:
        return {
            "stream_cancellation": await _benchmark_stream_cancellation_async(runs=v_cancel),
            "subprocess_cancellation": await _benchmark_subprocess_cancellation_async(runs=v_sub),
            "concurrency_scaling": await _benchmark_concurrency_scaling_async(concurrencies=v_concs),
            "telegram_formatter": benchmark_telegram_formatter(iterations=v_fmt),
        }

    return asyncio.run(_run())


# 不关闭且在首工具描述注入等长隔离标签的透明代理模型：保护调用方连接池、阻断跨组 tools 缓存串用并采样首轮上下文体量
class _AblationScopedInvoker:
    # 绑定底层模型与当前实验组的等长隔离 nonce
    def __init__(self, inner: ModelInvoker, *, group_nonce: str) -> None:
        self._inner, self._group_nonce, self.first_context = inner, group_nonce, None

    # 透传最近一次用量
    @property
    def last_usage(self) -> TokenUsage | None:
        return self._inner.last_usage

    # 在首项工具描述末尾附加等长隔离标签（同组零变动，跨组阻断首轮 tools 缓存借用）
    def _scope(self, context: Context) -> Context:
        scoped = dataclasses.replace(context, tools=(dataclasses.replace(context.tools[0], description=f"{context.tools[0].description} [bench:{self._group_nonce}]"), *context.tools[1:])) if context.tools else context
        if self.first_context is None:
            self.first_context = scoped
        return scoped

    # 透传流式调用
    def stream(self, context: Context, options: StreamOptions | None = None) -> AsyncIterator[AssistantMessageEvent]:
        return self._inner.stream(self._scope(context), options)

    # 透传完整调用
    async def complete(self, context: Context, options: StreamOptions | None = None) -> AssistantMessage:
        return await self._inner.complete(self._scope(context), options)

    # 保持空关闭，由外部调用方统一释放底层连接
    async def aclose(self) -> None:
        return None


# 初始化贴近真实长期用户体量的 rules/ 与 MEMORY.md（约 2.6KB，留足追加空间防触发 4000 字符截断）
def _seed_kv_ablation_memory(memory: MemoryStore, *, group_nonce: str) -> None:
    memory.memory_dir.mkdir(parents=True, exist_ok=True)
    memory.rules_dir.mkdir(parents=True, exist_ok=True)
    for fname, stmt in (
        ("01-reply-style.md", f"[会话隔离 {group_nonce}] 本次讨论为纯架构概念分析，严禁调用任何工具，直接以 3-4 句简洁中文文字回答。"),
        ("02-honest-metrics.md", "涉及性能、延迟与缓存命中率时必须明确区分实测值与计费假设，不得编造数据。"),
        ("03-code-hygiene.md", "生产代码零类型忽略注释，全部类与函数紧贴中文注释，保持小步原子提交。"),
        ("04-security-redline.md", "写操作严格收口在 data/workspace，敏感凭据以 0600 权限保存在 data/config。"),
    ):
        (memory.rules_dir / fname).write_text(f"# Rule: {fname}\nStatement: {stmt}\n", encoding="utf-8")
    memory.memory_file.write_text("\n".join([
        f"# 记忆索引 (MEMORY.md) — 隔离标识 {group_nonce}", "", "## 核心系统与架构主题",
        "- data/memory/architecture.md — 单线程 100% 事件驱动微内核（EventBus + SessionMailbox + AssistantRuntime），零业务线程锁，遵循 ADR 0003 精简异步依赖。",
        "- data/memory/kv_cache.md — 系统提示词动静分离（日期移入用户信封、摘要移出系统前缀）、会话级 TTL=300s 冻结、粘性按块裁剪与 CacheMonitor 三元观测。",
        "- data/memory/memory_lifecycle.md — 后台记忆沉淀（consolidator）与上下文压缩（compactor）彻底解耦，双独立 SQLite 游标推进，支持过期日程自动归档。",
        "- data/memory/retrieval.md — SQLite FTS5 + BM25 检索插件，中英双语分词、SQL 级过期过滤、(mtime_ns, size, ino) 增量同步与单在途 Future 线程池卸载。",
        "- data/memory/channels.md — 零硬编码通道名设计（ChannelRegistry 能力谓词路由、Pipe B 故障关闭入站鉴权、主通道跨端主动提醒镜像与 inbox 降级）。",
        "- data/memory/telegram.md — Telegram Markdown 转受限 HTML 富文本、UTF-16 码元安全分块（4096 上限）、超长表格/链接防蒸发与单轮 Token/缓存脚注。",
        "- data/memory/sandbox_shell.md — 单轨 Docker 沙箱完整 Shell（SandboxProcessManager + start_new_session 进程组按 PGID 回收 + 200ms 节流 ToolUpdate 实时流）。",
        "- data/memory/security.md — FilesPolicy 白名单读写、APFS Unicode/Inode 防护、DNS Pinning 防 SSRF、同轮联网锁 save_rule 与 SecretRedactor 中心脱敏。",
        "", "## 项目与环境基线",
        "- data/memory/projects_atlas.md — Atlas 网关（监听 9092）、Nova 遥测采集器（端口 8443）与本地 SQLite WAL 状态库运维规范。",
        "- data/memory/projects_evals.md — 仓内 40 题检索集、LongMemEval（ICLR 2025）与 LoCoMo（ACL 2024）公开长期记忆基准适配与复现脚本。",
        "- data/memory/deployment.md — 只读容器根文件系统、data/ 卷持久化、非 root 用户、SIGTERM 优雅停机与启动前 check.py 13 项门禁清单。",
        "- data/memory/reading_notes.md — DDIA 快照隔离与写偏斜读书笔记、LLM Prefix KV Caching 区块对齐机制与 RAG 分块评估对比。",
        "- data/memory/schedule.md — 2026 年第四季度压测演练、安全合规复查、季度依赖升级窗口与简历量化实证汇总排期。",
        "", "## 近期事实摘要", f"- [基准隔离] 当前实验组隔离标识：{group_nonce}（确保双组实验首轮独立冷启动）。",
    ]) + "\n", encoding="utf-8")


# 执行单组 KV Cache 前缀消融（frozen_prefix 或 unfrozen_prefix）并采集逐轮 token/缓存/TTFT/工具调用指标
async def _run_kv_ablation_arm(llm: ModelInvoker, *, arm: str, group_nonce: str, turn_script: Sequence[tuple[str, str]], cache_hit_price_ratio: float, tools_config: ToolsConfig | None) -> dict[str, object]:
    chat_id, per_turn, ttfts, totals, total_tool_calls = f"kv-{arm}-{group_nonce}", list[dict[str, object]](), list[float](), list[float](), 0
    scoped_llm = _AblationScopedInvoker(llm, group_nonce=group_nonce)
    with tempfile.TemporaryDirectory(prefix=f"bench-kv-{arm}-") as tmp:
        tmp_path = Path(tmp)
        app = await AssistantApp.create(
            data_root=tmp_path / "data", tools_config=tools_config if tools_config is not None else ToolsConfig.empty(tmp_path),
            llm=scoped_llm, auto_consolidate=False, auto_compact=False, today_fn=lambda: _SYNTHETIC_REF_DAY, prompt_cache_ttl_seconds=3600.0,
        )
        try:
            _seed_kv_ablation_memory(app.memory, group_nonce=group_nonce)
            for turn_idx, (prompt, new_fact) in enumerate(turn_script, start=1):
                if arm == "unfrozen_prefix" and turn_idx > 1:
                    await app.reset_session_prompt(chat_id)
                snap_idx, t0, ttft_ms, done_frame = app.cache_monitor.snapshot_index(), perf_counter(), None, None
                async with contextlib.aclosing(app.stream_chat(prompt, chat_id=chat_id)) as stream:
                    async for frame in stream:
                        ftype = frame.get("type")
                        if ftype in {"text_delta", "thinking_delta"} and ttft_ms is None and str(frame.get("text") or ""):
                            ttft_ms = round((perf_counter() - t0) * 1000.0, 3)
                        elif ftype == "aborted":
                            raise RuntimeError(f"KV 消融第 {turn_idx} 轮被意外中止：{frame.get('reason')}")
                        elif ftype == "done":
                            done_frame = frame
                total_ms = round((perf_counter() - t0) * 1000.0, 3)
                if done_frame is None:
                    raise RuntimeError(f"KV 消融第 {turn_idx} 轮未收到 done 帧。")
                turn_tools = len(done_frame["tool_calls"]) if isinstance(done_frame.get("tool_calls"), list) else 0
                total_tool_calls += turn_tools
                ttft_val = total_ms if ttft_ms is None else ttft_ms
                ttfts.append(ttft_val)
                totals.append(total_ms)
                turn_sum, all_recs = app.cache_monitor.summary(since=snap_idx, session_key=chat_id), app.cache_monitor.records
                offset = max(0, snap_idx - (app.cache_monitor.snapshot_index() - len(all_recs)))
                last_rec = next((r for r in reversed(all_recs[offset:]) if r.session_key == chat_id), None)
                per_turn.append({
                    "turn": turn_idx, "prompt_tokens": int(turn_sum.get("prompt_tokens") or 0), "cached_tokens": int(turn_sum.get("cached_tokens") or 0),
                    "cache_write_tokens": int(turn_sum.get("cache_write_tokens") or 0), "uncached_input_tokens": int(turn_sum.get("uncached_input_tokens") or 0),
                    "completion_tokens": int(turn_sum.get("completion_tokens") or 0), "server_cache_hit_rate": turn_sum.get("server_cache_hit_rate"),
                    "prefix_reuse_rate": last_rec.prefix_reuse_rate if last_rec is not None else None,
                    "break_section": last_rec.break_section if last_rec is not None else None,
                    "prefix_breaks": int(turn_sum.get("prefix_breaks") or 0), "tool_calls": turn_tools, "ttft_ms": ttft_val, "total_ms": total_ms,
                })
                target_file = app.memory.memory_file if arm == "unfrozen_prefix" else app.memory.facts_file
                target_file.parent.mkdir(parents=True, exist_ok=True)
                with target_file.open("a", encoding="utf-8") as fh:
                    fh.write(f"- [2026-11-20] Turn {turn_idx} ({group_nonce}) {new_fact}\n")
            group_sum = app.cache_monitor.summary(session_key=chat_id)
        finally:
            await app.aclose()

    first_ctx = scoped_llm.first_context
    prompt_toks, cached_toks, write_toks, uncached_toks = (int(group_sum.get(k) or 0) for k in ("prompt_tokens", "cached_tokens", "cache_write_tokens", "uncached_input_tokens"))
    ttft_st, total_st = _latency_stats(ttfts), _latency_stats(totals)
    return {
        "arm": arm, "nonce": group_nonce, "turns": len(turn_script), "llm_calls": int(group_sum.get("llm_calls") or 0),
        "tools_count": len(first_ctx.tools) if first_ctx is not None else 0,
        "initial_system_chars": len(first_ctx.system_prompt) if first_ctx is not None else 0,
        "initial_context_chars": len(serialize_context(first_ctx)) if first_ctx is not None else 0,
        "initial_prompt_tokens": per_turn[0]["prompt_tokens"] if per_turn else 0, "total_tool_calls": total_tool_calls,
        "prompt_tokens": prompt_toks, "cached_tokens": cached_toks, "cache_write_tokens": write_toks, "uncached_input_tokens": uncached_toks,
        "completion_tokens": int(group_sum.get("completion_tokens") or 0), "server_cache_hit_rate": group_sum.get("server_cache_hit_rate"),
        "mean_prefix_reuse_rate": group_sum.get("mean_prefix_reuse_rate"), "prefix_breaks": int(group_sum.get("prefix_breaks") or 0),
        "last_break_section": group_sum.get("last_break_section"), "effective_input_token_units": round(uncached_toks + write_toks + cached_toks * cache_hit_price_ratio, 2),
        "mean_ttft_ms": ttft_st["mean_ms"], "p50_ttft_ms": ttft_st["p50_ms"], "p95_ttft_ms": ttft_st["p95_ms"],
        "mean_total_ms": total_st["mean_ms"], "p50_total_ms": total_st["p50_ms"], "p95_total_ms": total_st["p95_ms"], "per_turn": per_turn,
    }


# 基准 C 公开同步入口：KV Cache 前缀冻结消融实验（保留真实生产工具与长记忆索引体量，支持离线 Mock 与真实模型）
def benchmark_kv_prefix_ablation(
    llm: ModelInvoker, *, turns: int = DEFAULT_KV_TURNS, cache_hit_price_ratio: float = DEFAULT_CACHE_HIT_PRICE_RATIO,
    nonce: str | None = None, live: bool = False, config_path: Path | None = None, tools_config: ToolsConfig | None = None,
) -> dict[str, object]:
    raw_llm = unwrap_invoker(llm)
    if isinstance(raw_llm, NoopModelClient):
        raise LLMNotConfigured("KV Cache 消融实验需要有效大模型或测试 ModelInvoker，当前为 NoopModelClient。")
    valid_turns = require_positive_int(turns, "turns")
    if valid_turns < 2:
        raise ValueError("turns 必须 >= 2，否则无法观测跨轮前缀复用。")
    if isinstance(cache_hit_price_ratio, bool) or not (0.0 <= float(cache_hit_price_ratio) <= 1.0):
        raise ValueError("cache_hit_price_ratio 必须在 [0.0, 1.0] 之间。")
    ratio, base_nonce = float(cache_hit_price_ratio), (nonce or uuid.uuid4().hex[:12]).strip() or uuid.uuid4().hex[:12]
    script = [
        (f"{_PURE_QA_PREFIX}{_KV_ABLATION_SCRIPT[i][0]}", _KV_ABLATION_SCRIPT[i][1]) if i < len(_KV_ABLATION_SCRIPT)
        else (f"{_PURE_QA_PREFIX}第 {i + 1} 轮补充：用两句话概括第 {i} 轮讨论的核心验证指标。", f"扩展记录 #{i + 1}：批次 R{i + 1:02d} 压测阈值校验已归档。")
        for i in range(valid_turns)
    ]
    _, _, loaded_cfg, owns_cfg = resolve_eval_tools_config(config_path, tools_config)

    # 先跑 frozen_prefix 再跑 unfrozen_prefix，且双组注入等长隔离 nonce 杜绝跨组缓存借用
    async def _run_arms() -> tuple[dict[str, object], dict[str, object]]:
        return (
            await _run_kv_ablation_arm(llm, arm="frozen_prefix", group_nonce=f"{base_nonce}-f", turn_script=script, cache_hit_price_ratio=ratio, tools_config=loaded_cfg),
            await _run_kv_ablation_arm(llm, arm="unfrozen_prefix", group_nonce=f"{base_nonce}-u", turn_script=script, cache_hit_price_ratio=ratio, tools_config=loaded_cfg),
        )

    try:
        frozen, unfrozen = asyncio.run(_run_arms())
    finally:
        if owns_cfg and loaded_cfg is not None:
            asyncio.run(loaded_cfg.plugin_manager.terminate_all())

    model_info = {"alias": raw_llm.profile.name, "model": raw_llm.profile.model, "api": raw_llm.profile.api} if isinstance(raw_llm, ModelClient) else {"alias": type(raw_llm).__name__, "model": type(raw_llm).__name__, "api": "custom"}
    uncached_u, uncached_f = int(unfrozen["uncached_input_tokens"]), int(frozen["uncached_input_tokens"])
    cost_u, cost_f = float(unfrozen["effective_input_token_units"]), float(frozen["effective_input_token_units"])
    ttft_u, ttft_f = float(unfrozen["mean_ttft_ms"]), float(frozen["mean_ttft_ms"])
    return {
        "executed": True, "live": bool(live), "model": model_info, "turns": valid_turns, "nonce": base_nonce,
        "tools_count": frozen["tools_count"], "initial_system_chars": frozen["initial_system_chars"],
        "initial_context_chars": frozen["initial_context_chars"], "initial_prompt_tokens": frozen["initial_prompt_tokens"],
        "methodology": (
            "保留生产 tools.json 静态工具声明与 ~2.6KB MEMORY.md/rules 初始上下文（真实达到 2,000+ token 前缀水位），"
            "通过提示词约束纯文字分析并校验每轮 tool_calls == 0 排除工具波动；双组在首工具描述、规则与 MEMORY.md "
            "中注入等长隔离 nonce 并先跑 frozen_prefix，确保两组首轮 100% 独立冷启动。"
            "unfrozen_prefix 每轮追加新事实到 MEMORY.md 并 reset_session_prompt；frozen_prefix 冻结前缀并将新事实写入独立 facts.md。"
        ),
        "unfrozen_prefix": unfrozen, "frozen_prefix": frozen,
        "comparison": {
            "cache_hit_price_ratio": ratio,
            "pricing_assumption": f"effective_input_cost = uncached_input_tokens + cache_write_tokens + cached_tokens * {ratio}（按缓存命中 {ratio * 100:.0f}% 计费）",
            "server_cache_hit_rate_unfrozen": unfrozen["server_cache_hit_rate"], "server_cache_hit_rate_frozen": frozen["server_cache_hit_rate"],
            "server_cache_hit_rate_gain": _opt_diff(frozen["server_cache_hit_rate"], unfrozen["server_cache_hit_rate"]),
            "mean_prefix_reuse_rate_unfrozen": unfrozen["mean_prefix_reuse_rate"], "mean_prefix_reuse_rate_frozen": frozen["mean_prefix_reuse_rate"],
            "prefix_reuse_rate_gain": _opt_diff(frozen["mean_prefix_reuse_rate"], unfrozen["mean_prefix_reuse_rate"]),
            "prefix_breaks_unfrozen": int(unfrozen["prefix_breaks"]), "prefix_breaks_frozen": int(frozen["prefix_breaks"]),
            "prefix_breaks_eliminated": int(unfrozen["prefix_breaks"]) - int(frozen["prefix_breaks"]),
            "uncached_input_tokens_unfrozen": uncached_u, "uncached_input_tokens_frozen": uncached_f,
            "uncached_input_tokens_saved": uncached_u - uncached_f,
            "uncached_input_tokens_saved_pct": round((uncached_u - uncached_f) / uncached_u * 100.0, 2) if uncached_u > 0 else None,
            "estimated_input_cost_saved_pct": round((cost_u - cost_f) / cost_u * 100.0, 2) if cost_u > 0.0 else None,
            "mean_ttft_ms_unfrozen": ttft_u, "mean_ttft_ms_frozen": ttft_f,
            "p95_ttft_ms_unfrozen": unfrozen["p95_ttft_ms"], "p95_ttft_ms_frozen": frozen["p95_ttft_ms"],
            "mean_ttft_delta_ms": round(ttft_f - ttft_u, 3),
        },
    }


# 校验三大基准的全部关键工程不变量并返回结构化失败列表，杜绝假绿
def _collect_benchmark_failures(retrieval: Mapping[str, object], async_kernel: Mapping[str, object], kv_ablation: Mapping[str, object]) -> list[dict[str, object]]:
    failures: list[dict[str, object]] = []
    # 登记单条不变量失败记录
    def _fail(fid: str, category: str, reason: str) -> None:
        failures.append({"id": fid, "category": category, "reason": reason})

    for row in (_dig(retrieval, "scaling", "scales") or []):
        if isinstance(row, Mapping) and isinstance(fts := row.get("fts5_bm25"), Mapping):
            n = row.get("num_docs")
            if not fts.get("incremental_hit"):
                _fail(f"retrieval-inc-{n}", "retrieval_scaling", f"规模 {n} 修改单篇笔记后 FTS5 增量刷新未命中")
            if isinstance(hr := fts.get("top5_hit_rate"), (int, float)) and float(hr) < 0.9:
                _fail(f"retrieval-hit-{n}", "retrieval_scaling", f"规模 {n} FTS5 top5_hit_rate={hr} < 0.9")

    zero_checks = (
        (("stream_cancellation", "dirty_messages_persisted"), "async-stream-cancel-dirty", "流式取消后存在脏消息落库"),
        (("stream_cancellation", "spurious_deliveries"), "async-stream-cancel-delivery", "流式取消后误投递出站消息"),
        (("stream_cancellation", "server_active_clients_after_cancel"), "async-stream-cancel-leak", "流式取消后服务端仍有 SSE 连接未断开"),
        (("subprocess_cancellation", "orphans_remaining"), "async-subprocess-orphans", "POSIX 进程组取消后残留孤儿进程"),
    )
    for path, fid, label in zero_checks:
        if (val := int(_dig(async_kernel, *path) or 0)) != 0:
            _fail(fid, "async_kernel", f"{label}：{val}")
    if _dig(async_kernel, "stream_cancellation", "start_new_session", "drained_pending_verified") is False:
        _fail("async-new-session-drain", "async_kernel", "start_new_session 未完整中止在途回合与排队消息")
    if _dig(async_kernel, "subprocess_cancellation", "pre_stop_liveness_verified") is False:
        _fail("async-subprocess-precheck", "async_kernel", "取消前父子进程存活或同 PGID 校验未通过")
    for lv in (_dig(async_kernel, "concurrency_scaling", "levels") or []):
        if isinstance(lv, Mapping):
            c = lv.get("concurrency")
            if not lv.get("all_replies_complete"):
                _fail(f"async-conc-incomplete-{c}", "async_kernel", f"并发 {c} 存在未完整送达或未落库会话")
            if int(lv.get("crosstalk_count") or 0) != 0:
                _fail(f"async-conc-crosstalk-{c}", "async_kernel", f"并发 {c} 检测到跨会话串话")
    if _dig(async_kernel, "telegram_formatter", "all_valid_utf16_chunks") is False:
        _fail("telegram-formatter-invalid", "async_kernel", f"Telegram HTML 分块校验失败：{_dig(async_kernel, 'telegram_formatter', 'validation_errors')}")
    if kv_ablation.get("executed"):
        if int(_dig(kv_ablation, "frozen_prefix", "prefix_breaks") or 0) != 0:
            _fail("kv-frozen-prefix-break", "kv_prefix_ablation", f"frozen_prefix 出现非预期前缀断档：{_dig(kv_ablation, 'frozen_prefix', 'prefix_breaks')} 次")
        for arm in ("frozen_prefix", "unfrozen_prefix"):
            if int(_dig(kv_ablation, arm, "total_tool_calls") or 0) != 0:
                _fail(f"kv-{arm}-tool-drift", "kv_prefix_ablation", f"{arm} 触发 {_dig(kv_ablation, arm, 'total_tool_calls')} 次非预期工具调用")
    return failures


# 聚合三大基准的简洁核心摘要字典，方便终端速览与报告索引
def _build_bench_summary(retrieval: Mapping[str, object], async_kernel: Mapping[str, object], kv_ablation: Mapping[str, object]) -> dict[str, object]:
    samp, loc, cmp_kv = _dig(retrieval, "accuracy", "sample_cases"), _dig(retrieval, "accuracy", "locomo_search"), _dig(kv_ablation, "comparison")
    return {
        "retrieval_sample": {"total_cases": _dig(samp, "total_cases"), "linear_pass_rate": _dig(samp, "linear", "pass_rate"), "fts5_pass_rate": _dig(samp, "fts5_bm25", "pass_rate"), "linear_mrr": _dig(samp, "linear", "mean_mrr"), "fts5_mrr": _dig(samp, "fts5_bm25", "mean_mrr")},
        "retrieval_locomo": ({"available": True, "corpus_files": _dig(loc, "corpus_files"), "total_cases": _dig(loc, "total_cases"), "linear_pass_rate": _dig(loc, "linear", "pass_rate"), "fts5_pass_rate": _dig(loc, "fts5_bm25", "pass_rate"), "linear_recall": _dig(loc, "linear", "mean_source_recall"), "fts5_recall": _dig(loc, "fts5_bm25", "mean_source_recall")} if _dig(loc, "available") else {"available": False}),
        "retrieval_scaling": [{"num_docs": r.get("num_docs"), "avg_doc_bytes": r.get("avg_doc_bytes"), "avg_query_term_df_ratio": r.get("avg_query_term_df_ratio"), "linear_p95_ms": _dig(r, "linear", "p95_ms"), "fts5_p95_ms": _dig(r, "fts5_bm25", "p95_ms"), "speedup_p95": r.get("speedup_p95"), "fts5_index_build_ms": _dig(r, "fts5_bm25", "index_build_ms"), "fts5_incremental_reindex_ms": _dig(r, "fts5_bm25", "incremental_reindex_ms"), "linear_top5_hit_rate": _dig(r, "linear", "top5_hit_rate"), "fts5_top5_hit_rate": _dig(r, "fts5_bm25", "top5_hit_rate")} for r in (_dig(retrieval, "scaling", "scales") or []) if isinstance(r, Mapping)],
        "stream_cancel_p95_ms": _dig(async_kernel, "stream_cancellation", "p95_ms"),
        "stream_cancel_dirty_messages": _dig(async_kernel, "stream_cancellation", "dirty_messages_persisted"),
        "subprocess_cancel_p95_ms": _dig(async_kernel, "subprocess_cancellation", "p95_ms"),
        "subprocess_orphans_remaining": _dig(async_kernel, "subprocess_cancellation", "orphans_remaining"),
        "concurrency_scaling": [{"concurrency": lv.get("concurrency"), "wall_ms": lv.get("wall_ms"), "turns_per_sec": lv.get("turns_per_sec"), "event_loop_lag_p95_ms": lv.get("event_loop_lag_p95_ms"), "threads_delta": lv.get("threads_delta"), "threads_delta_under_load": lv.get("threads_delta_under_load"), "rss_mib": lv.get("rss_mib")} for lv in (_dig(async_kernel, "concurrency_scaling", "levels") or []) if isinstance(lv, Mapping)],
        "telegram_formatter_msgs_per_sec": _dig(async_kernel, "telegram_formatter", "msgs_per_sec"),
        "telegram_formatter_valid": _dig(async_kernel, "telegram_formatter", "all_valid_utf16_chunks"),
        "kv_prefix_ablation": ({"executed": True, "live": kv_ablation.get("live"), "tools_count": kv_ablation.get("tools_count"), "initial_context_chars": kv_ablation.get("initial_context_chars"), "initial_prompt_tokens": kv_ablation.get("initial_prompt_tokens"), "server_cache_hit_rate_unfrozen": _dig(cmp_kv, "server_cache_hit_rate_unfrozen"), "server_cache_hit_rate_frozen": _dig(cmp_kv, "server_cache_hit_rate_frozen"), "prefix_breaks_unfrozen": _dig(cmp_kv, "prefix_breaks_unfrozen"), "prefix_breaks_frozen": _dig(cmp_kv, "prefix_breaks_frozen"), "uncached_input_tokens_saved_pct": _dig(cmp_kv, "uncached_input_tokens_saved_pct"), "estimated_input_cost_saved_pct": _dig(cmp_kv, "estimated_input_cost_saved_pct")} if kv_ablation.get("executed") else {"executed": False, "live": False, "reason": kv_ablation.get("reason")}),
    }


# 系统量化基准总入口：一键串行执行基准 A/B/(可选)C，产出绑定 Git SHA 与运行环境的完整报告
def run_system_benchmark(
    *, scales: Sequence[int] = DEFAULT_BENCH_SCALES, queries: int = DEFAULT_BENCH_QUERIES, limit: int = 5, seed: int = 42,
    sample_data_dir: Path | None = None, sample_cases_path: Path | None = None,
    locomo_data_dir: Path | None = None, locomo_cases_path: Path | None = None,
    concurrencies: Sequence[int] = DEFAULT_BENCH_CONCURRENCIES, cancel_runs: int = DEFAULT_CANCEL_RUNS,
    subprocess_cancel_runs: int = DEFAULT_SUBPROCESS_CANCEL_RUNS, formatter_iterations: int = DEFAULT_FORMATTER_ITERATIONS,
    kv_llm: ModelInvoker | None = None, kv_turns: int = DEFAULT_KV_TURNS, kv_live: bool = False,
    kv_nonce: str | None = None, config_path: Path | None = None, tools_config: ToolsConfig | None = None, git_commit: str | None = None,
) -> dict[str, object]:
    _, _, loaded_cfg, owns_cfg = resolve_eval_tools_config(config_path, tools_config)
    try:
        retrieval = benchmark_retrieval_scaling(
            scales=scales, queries=queries, limit=limit, seed=seed, sample_data_dir=sample_data_dir,
            sample_cases_path=sample_cases_path, locomo_data_dir=locomo_data_dir, locomo_cases_path=locomo_cases_path,
            config_path=config_path, tools_config=loaded_cfg,
        )
        async_kernel = benchmark_async_kernel(
            cancel_runs=cancel_runs, subprocess_cancel_runs=subprocess_cancel_runs,
            concurrencies=concurrencies, formatter_iterations=formatter_iterations,
        )
        kv_report: dict[str, object] = (
            benchmark_kv_prefix_ablation(kv_llm, turns=kv_turns, nonce=kv_nonce, live=kv_live, config_path=config_path, tools_config=loaded_cfg)
            if kv_llm is not None
            else {"executed": False, "live": False, "reason": "未开启 --live-kv-ablation（离线基准不调用外部模型 API，避免伪造服务端 KV Cache 命中率）。"}
        )
    finally:
        if owns_cfg and loaded_cfg is not None:
            asyncio.run(loaded_cfg.plugin_manager.terminate_all())

    return {
        "mode": "bench", "git_commit": git_commit or current_git_commit(),
        "timestamp": datetime.now(UTC).isoformat(), "environment": collect_environment_info(),
        "summary": _build_bench_summary(retrieval, async_kernel, kv_report),
        "failures": _collect_benchmark_failures(retrieval, async_kernel, kv_report),
        "retrieval_scaling": retrieval, "async_kernel": async_kernel, "kv_prefix_ablation": kv_report,
    }
