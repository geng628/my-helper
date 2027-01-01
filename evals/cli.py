"""评测命令行入口：按 --mode 参数统一调度检索评测、单轮 Agent 评测、多轮记忆评测与公开数据集下载。"""
from __future__ import annotations

import argparse
import hashlib
import asyncio
import json
import os
import sys
from pathlib import Path

from personal_assistant.ai import ModelInvoker, from_env
from personal_assistant.assistant.commands import ToolsConfig
from personal_assistant.shared.primitives import REPO_ROOT, load_dotenv
from personal_assistant.assistant.memory import MemoryStore
from evals.agent_eval import evaluate_agent
from evals.common import load_cases, resolve_eval_paths, safe_write_report
from evals.harness_eval import evaluate_harness
from evals.holdout import freeze_holdout
from evals.regression import compare_plan, regression
from evals.memory_eval import evaluate_memory, load_scenarios
from evals.rescore import paired_scores, rescore, score_records
from evals.proactive_eval import evaluate_proactive
from evals.public_benchmarks import prepare_public_datasets
from evals.search_eval import evaluate_search
from evals.system_bench import (
    DEFAULT_BENCH_CONCURRENCIES,
    DEFAULT_BENCH_QUERIES,
    DEFAULT_BENCH_SCALES,
    DEFAULT_CANCEL_RUNS,
    DEFAULT_FORMATTER_ITERATIONS,
    DEFAULT_KV_TURNS,
    DEFAULT_SUBPROCESS_CANCEL_RUNS,
    run_system_benchmark,
)


# 按可选 category 与 max_cases 对案例/场景列表做筛选与截断
def _filter_items(
    items: list[dict[str, object]],
    *,
    category: str | None = None,
    max_cases: int | None = None,
) -> list[dict[str, object]]:
    filtered = items
    if category:
        target = category.strip().lower()
        filtered = [
            item
            for item in filtered
            if str(item.get("category") or "uncategorized").strip().lower() == target
        ]
    if max_cases is not None:
        if max_cases < 1:
            raise ValueError("--max-cases 必须 >= 1。")
        filtered = filtered[:max_cases]
    if not filtered:
        raise ValueError("过滤后的评测案例列表为空，请检查 --category 或案例文件。")
    return filtered


# 按 --config 或默认 config/tools.json 解析路径并加载工具与主板插件
def _load_tools_config(cfg_path: Path | None) -> tuple[Path, ToolsConfig | None]:
    tools_cfg_path, project_root = resolve_eval_paths(cfg_path)
    if not tools_cfg_path.is_file():
        return tools_cfg_path, None
    return tools_cfg_path, ToolsConfig.load(tools_cfg_path, project_root=project_root)


# 统一通过 ToolsConfig.build_llm 构造评测模型（支持 models.dsl 档案、内置预设与环境变量）
def _build_eval_llm(
    loaded_cfg: ToolsConfig | None,
    tools_cfg_path: Path,
    model_name: str | None = None,
) -> ModelInvoker:
    clean_name = (model_name or "").strip() or None
    if loaded_cfg is not None:
        return loaded_cfg.build_llm(tools_cfg_path.parent, model_name=clean_name)
    if clean_name is None:
        return from_env()
    env = dict(os.environ)
    env["LLM_MODEL"] = clean_name
    return from_env(env)


# 解析逗号分隔的正整数列表参数（用于 --bench-scales 与 --bench-concurrencies）
def _parse_positive_int_list(raw: str, flag_name: str) -> tuple[int, ...]:
    parts = [item.strip() for item in str(raw or "").split(",") if item.strip()]
    if not parts:
        raise ValueError(f"{flag_name} 不能为空，请提供逗号分隔的正整数列表。")
    values: list[int] = []
    for part in parts:
        try:
            val = int(part)
        except ValueError as exc:
            raise ValueError(f"{flag_name} 包含非法整数：{part!r}") from exc
        if val < 1:
            raise ValueError(f"{flag_name} 的每一项必须 >= 1，实际收到：{val}")
        values.append(val)
    return tuple(values)


# 解析可选 LoCoMo Search 数据集路径：显式传参严格校验双路径存在，缺省时若默认路径存在则自动纳入
def _resolve_bench_locomo_paths(
    raw_data: str | None,
    raw_cases: str | None,
) -> tuple[Path | None, Path | None]:
    if bool(raw_data) != bool(raw_cases):
        raise ValueError("使用 LoCoMo 基准时必须同时指定 --locomo-data 与 --locomo-cases。")
    if raw_data and raw_cases:
        data_p = Path(raw_data).resolve()
        cases_p = Path(raw_cases).resolve()
        if not data_p.is_dir():
            raise ValueError(f"--locomo-data 目录不存在：{data_p}")
        if not cases_p.is_file():
            raise ValueError(f"--locomo-cases 文件不存在：{cases_p}")
        return data_p, cases_p
    default_data = REPO_ROOT / "evals" / "public" / "locomo_search_data"
    default_cases = REPO_ROOT / "evals" / "public" / "locomo_search_cases.jsonl"
    if default_data.is_dir() and default_cases.is_file():
        return default_data, default_cases
    return None, None


# 解析命令行参数、执行对应模式评测或公开数据集下载，输出汇总并按需保存 JSON 报告
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="My Helper 评测运行器（search 离线检索 / agent 单轮 / memory 多轮记忆 / proactive 主动行为 / harness 护栏与上下文韧性 / download 下载公开基准 / bench 系统量化基准）"
    )
    parser.add_argument(
        "--mode",
        choices=["search", "agent", "memory", "proactive", "harness", "download", "bench", "rescore", "holdout", "regression"],
        default="search",
    )
    parser.add_argument("--exclude-cases", type=Path, action="append", help="holdout 排除的旧题库，可重复")
    parser.add_argument("--per-category", type=int, help="holdout 每类题数（默认 15）")
    parser.add_argument("--pair", nargs=2, type=Path, action="append", metavar=("BASE", "CANDIDATE"),
                        help="regression 每轮的基线和候选报告，按轮次重复提供")
    parser.add_argument("--plan", type=Path, help="按本地 JSON 清单批量回归并做 Holm 校正")
    parser.add_argument("--metric", choices=("answer", "delivery"), help="回归主指标（默认 delivery）")
    parser.add_argument("--archive", type=Path, help="用于核验旧报告的归档清单")
    parser.add_argument("--compare-report", type=Path, help="可选的同题库第二份历史报告，仅按题号配对")
    parser.add_argument("--report", type=Path, help="rescore 模式的原始 memory 评测报告")
    parser.add_argument("--locomo-f1", action="store_true", help="离线计算 LoCoMo 分类分数（需本地 NLTK）")
    parser.add_argument("--lme-labels", type=Path, help="读取已有 LongMemEval 官方格式判分日志")
    parser.add_argument("--export-lme", type=Path, help="导出供 LongMemEval 官方脚本使用的原回答 JSONL")
    parser.add_argument("--longmemeval-split", choices=["oracle", "s", "m"], default="oracle")
    parser.add_argument("--data-dir", default="evals/sample_data", help="评测数据目录（含 memory/、workspace/）")
    parser.add_argument(
        "--cases",
        default=None,
        help="JSONL 评测集路径（search/agent 默认 sample_cases.jsonl，memory 默认 memory_scenarios.jsonl）",
    )
    parser.add_argument("--root", default="data/memory", help="search 模式检索根目录")
    parser.add_argument("--limit", type=int, default=5, help="search 模式 Top-K 数量")
    parser.add_argument("--retriever", default="auto", help="search 模式检索后端：auto（按 tools.json）/ linear / 插件名如 fts5_bm25")
    parser.add_argument("--category", default=None, help="仅运行指定 category 分类的案例/场景")
    parser.add_argument("--max-cases", type=int, default=None, help="最多运行的案例/场景条数（便于抽样快测）")
    parser.add_argument("--no-judge", action="store_true", help="仅关闭裁判，memory 的作答和整理仍会调用模型")
    parser.add_argument("--offline", action="store_true", help="离线执行。历史报告用 rescore，禁止与实模或下载模式混用")
    parser.add_argument("--model", default=None, help="agent/memory/proactive 模式指定待测模型（models.dsl 档案名、预设名如 reasoner 或模型 ID）")
    parser.add_argument("--watch-model", default=None, help="proactive 模式指定值班模型（缺省按 models.dsl 的 watch 角色或复用待测模型）")
    parser.add_argument("--consolidator-model", default=None, help="memory 模式指定后台沉淀专用模型（缺省按 models.dsl 的 consolidator 或复用待测模型）")
    parser.add_argument("--judge-model", default=None, help="memory 模式指定独立 Judge 模型（同上；未指定时默认复用待测模型）")
    parser.add_argument("--workers", type=int, default=1, help="memory 模式并发场景数（默认 1 串行；>1 并发执行各独立场景）")
    parser.add_argument("--config", default=None, help="tools.json 路径（默认 config/tools.json）")
    parser.add_argument("--output", default=None, help="保存完整 JSON 评测报告的路径")
    parser.add_argument("--fail-under", type=float, default=None, help="search/memory/proactive/harness 模式最低通过率阈值（0.0~1.0），低于则返回退出码 1")
    # 以下参数专用于 --mode download 下载并转换公开学术基准（默认落盘到 evals/public）
    parser.add_argument("--dataset", choices=["longmemeval", "locomo", "all"], default="all", help="download 模式目标公开集")
    parser.add_argument("--out-dir", default="evals/public", help="download 模式输出目录（默认 evals/public，已由 .gitignore 忽略）")
    parser.add_argument("--longmemeval-limit", type=int, default=35, help="LongMemEval 分层抽样题数（0 表示全量 500 题）")
    parser.add_argument("--locomo-search-limit", type=int, default=200, help="LoCoMo 离线检索抽样题数（0 表示全量）")
    parser.add_argument("--locomo-memory-limit", type=int, default=25, help="LoCoMo 多轮记忆抽样题数（0 表示全量）")
    parser.add_argument("--locomo-max-sessions", type=int, default=0, help="LoCoMo 每段对话最多保留的会话数（0 表示保留完整全部会话）")
    parser.add_argument("--locomo-max-convs", type=int, default=0, help="LoCoMo 多轮记忆最多导出的对话段数（0 表示全部对话）")
    parser.add_argument("--seed", type=int, default=42, help="抽样和回归分析的随机种子")
    parser.add_argument("--force", action="store_true", help="download 模式强制重新下载原始 JSON")
    # 以下参数专用于 --mode bench 系统量化基准评测
    parser.add_argument(
        "--bench-scales",
        default=",".join(str(x) for x in DEFAULT_BENCH_SCALES),
        help="bench 模式检索扩展性语料篇数列表（逗号分隔，默认 100,500,2000,5000）",
    )
    parser.add_argument(
        "--bench-concurrencies",
        default=",".join(str(x) for x in DEFAULT_BENCH_CONCURRENCIES),
        help="bench 模式多会话并发数阶梯列表（逗号分隔，默认 1,10,32）",
    )
    parser.add_argument(
        "--bench-queries",
        type=int,
        default=DEFAULT_BENCH_QUERIES,
        help="bench 模式每个语料规模执行的查询次数（默认 50）",
    )
    parser.add_argument(
        "--cancel-runs",
        type=int,
        default=DEFAULT_CANCEL_RUNS,
        help="bench 模式流式对话取消延迟采样轮数（默认 20）",
    )
    parser.add_argument(
        "--subprocess-cancel-runs",
        type=int,
        default=DEFAULT_SUBPROCESS_CANCEL_RUNS,
        help="bench 模式沙箱进程组取消采样轮数（默认 10）",
    )
    parser.add_argument(
        "--formatter-iters",
        type=int,
        default=DEFAULT_FORMATTER_ITERATIONS,
        help="bench 模式 Telegram HTML 排版微基准迭代次数（默认 500）",
    )
    parser.add_argument(
        "--live-kv-ablation",
        action="store_true",
        help="bench 模式启用真实模型 KV Cache 前缀冻结消融实验（按 --model 或 .env 加载模型）",
    )
    parser.add_argument(
        "--kv-turns",
        type=int,
        default=DEFAULT_KV_TURNS,
        help="bench 模式 KV Cache 消融每组对话轮数（默认 8）",
    )
    parser.add_argument(
        "--locomo-data",
        default=None,
        help="bench 模式可选 LoCoMo Search 语料目录（缺省若 evals/public/locomo_search_data 存在则自动纳入）",
    )
    parser.add_argument(
        "--locomo-cases",
        default=None,
        help="bench 模式可选 LoCoMo Search 案例 JSONL（缺省若 evals/public/locomo_search_cases.jsonl 存在则自动纳入）",
    )
    args = parser.parse_args(argv)
    if args.workers < 1:
        raise ValueError("--workers 必须 >= 1。")
    if args.fail_under is not None and not (0.0 <= args.fail_under <= 1.0):
        raise ValueError("--fail-under 必须在 0.0 到 1.0 之间。")

    # 必须在读取 .env 和模型配置之前返回。历史重评不能因参数写错意外启动实模。
    if (args.exclude_cases or args.per_category is not None) and args.mode != "holdout":
        raise ValueError("留出集选项只适用于 holdout")
    if (args.pair or args.archive or args.metric or args.plan) and args.mode != "regression":
        raise ValueError("配对回归选项只适用于 regression")
    if args.mode in {"holdout", "regression"}:
        if not args.output or not (args.cases or args.plan):
            raise ValueError("需提供 --cases 或 --plan 和独立的 --output")
        if args.plan and (args.cases or args.pair or args.archive):
            raise ValueError("批量计划不能与单组数据混用")
        if (args.category or args.max_cases is not None or args.fail_under is not None or args.report
                or args.compare_report or args.lme_labels or args.export_lme or args.locomo_f1):
            raise ValueError("不支持筛题、单侧阈值或混用重评参数")
        out = Path(args.output)
        if args.mode == "holdout":
            quota = 15 if args.per_category is None else args.per_category
            manifest = freeze_holdout(Path(args.cases), args.exclude_cases, out, quota, args.seed)
            print(json.dumps(manifest, indent=2))
            return 0
        metric = args.metric or "delivery"
        if args.plan:
            comparison = compare_plan(args.plan, metric, args.seed)
        elif args.pair:
            comparison = regression(Path(args.cases), args.pair, metric, args.seed, args.archive)
        else:
            raise ValueError("regression 至少需要一轮 --pair 基线 候选")
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("x", encoding="utf-8") as fh:
            json.dump(comparison, fh, ensure_ascii=False, indent=2)
        print(json.dumps({k: v for k, v in comparison.items() if k not in {"changes", "reports", "comparisons"}}, indent=2))
        return {"regression": 1, "insufficient": 2}.get(comparison["decision"], 0)
    if args.mode == "rescore":
        if not args.report or not args.cases:
            raise ValueError("rescore 需要 --report 和 --cases")
        if args.fail_under is not None or args.max_cases is not None or args.category:
            raise ValueError("rescore 保留全部场景，不能筛题或使用单一通过率门槛")
        out = Path(args.output) if args.output else None
        if out and (out.exists() or (args.export_lme and out.resolve() == args.export_lme.resolve())):
            raise ValueError("重评输出必须是独立的新文件")
        if args.compare_report and (args.export_lme or args.lme_labels):
            raise ValueError("导出或导入外部标签请逐份执行，避免混用两份回答")
        scored = rescore(Path(args.cases), args.report, locomo_f1=args.locomo_f1,
                         lme_labels=args.lme_labels, export_lme=args.export_lme)
        if args.compare_report:
            other = rescore(Path(args.cases), args.compare_report, locomo_f1=args.locomo_f1)
            paired = paired_scores(scored, other)
            scored["comparison"] = {"other": other, "paired": paired}
            print(json.dumps(paired, ensure_ascii=False, indent=2))
        if out:
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("x", encoding="utf-8") as fh:
                json.dump(scored, fh, ensure_ascii=False, indent=2)
        print(json.dumps(scored["summary"], ensure_ascii=False, indent=2))
        return 0
    if args.report or args.compare_report or args.lme_labels or args.export_lme or args.locomo_f1:
        raise ValueError("历史报告选项只适用于 --mode rescore")
    if args.offline and (args.mode in {"memory", "agent", "download"} or args.live_kv_ablation):
        raise ValueError("该模式可能访问网络。重评请用 --mode rescore")
    load_dotenv()
    if args.mode == "download":
        summary = prepare_public_datasets(
            Path(args.out_dir),
            dataset=args.dataset,
            longmemeval_limit=args.longmemeval_limit,
            longmemeval_split=args.longmemeval_split,
            locomo_search_limit=args.locomo_search_limit,
            locomo_memory_limit=args.locomo_memory_limit,
            locomo_max_sessions=args.locomo_max_sessions,
            locomo_max_convs=args.locomo_max_convs,
            seed=args.seed,
            force=args.force,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    data_dir = Path(args.data_dir).resolve()
    default_cases = "evals/memory_scenarios.jsonl" if args.mode == "memory" else "evals/sample_cases.jsonl"
    cases_path = Path(args.cases or default_cases).resolve()
    cfg_path = Path(args.config) if args.config else None

    loaded_cfg: ToolsConfig | None = None
    llms_to_close: list[ModelInvoker] = []
    try:
        if args.mode == "bench":
            bench_scales = _parse_positive_int_list(args.bench_scales, "--bench-scales")
            bench_concurrencies = _parse_positive_int_list(args.bench_concurrencies, "--bench-concurrencies")
            locomo_data, locomo_cases = _resolve_bench_locomo_paths(args.locomo_data, args.locomo_cases)
            tools_cfg_path, loaded_cfg = _load_tools_config(cfg_path)
            kv_llm: ModelInvoker | None = None
            if args.live_kv_ablation:
                kv_llm = _build_eval_llm(loaded_cfg, tools_cfg_path, args.model)
                llms_to_close.append(kv_llm)
            report = run_system_benchmark(
                scales=bench_scales,
                queries=args.bench_queries,
                limit=args.limit,
                seed=args.seed,
                sample_data_dir=data_dir,
                sample_cases_path=cases_path,
                locomo_data_dir=locomo_data,
                locomo_cases_path=locomo_cases,
                concurrencies=bench_concurrencies,
                cancel_runs=args.cancel_runs,
                subprocess_cancel_runs=args.subprocess_cancel_runs,
                formatter_iterations=args.formatter_iters,
                kv_llm=kv_llm,
                kv_turns=args.kv_turns,
                kv_live=bool(args.live_kv_ablation),
                config_path=cfg_path,
                tools_config=loaded_cfg,
            )
        elif args.mode == "harness":
            _, loaded_cfg = _load_tools_config(cfg_path)
            report = evaluate_harness(
                category=args.category,
                max_cases=args.max_cases,
                config_path=cfg_path,
                tools_config=loaded_cfg,
            )
        elif args.mode == "proactive":
            tools_cfg_path, loaded_cfg = _load_tools_config(cfg_path)
            if args.offline:
                report = evaluate_proactive(
                    category=args.category,
                    max_cases=args.max_cases,
                    config_path=cfg_path,
                    tools_config=loaded_cfg,
                )
            else:
                llm = _build_eval_llm(loaded_cfg, tools_cfg_path, args.model)
                llms_to_close.append(llm)
                watch_name = (args.watch_model or "").strip() or None
                if loaded_cfg is not None:
                    watch_llm: ModelInvoker = loaded_cfg.build_watch_llm(
                        tools_cfg_path.parent,
                        fallback_llm=llm,
                        model_name=watch_name,
                    )
                elif watch_name is not None:
                    watch_llm = _build_eval_llm(None, tools_cfg_path, watch_name)
                else:
                    watch_llm = llm
                if watch_llm is not llm:
                    llms_to_close.append(watch_llm)
                report = evaluate_proactive(
                    llm=llm,
                    watch_llm=watch_llm,
                    category=args.category,
                    max_cases=args.max_cases,
                    config_path=cfg_path,
                    tools_config=loaded_cfg,
                )
        elif args.mode == "search":
            cases = _filter_items(load_cases(cases_path), category=args.category, max_cases=args.max_cases)
            retriever = None
            if args.retriever != "linear":
                tools_cfg_path, loaded_cfg = _load_tools_config(cfg_path)
                if loaded_cfg is not None:
                    override = None if args.retriever == "auto" else args.retriever
                    retriever = loaded_cfg.build_retriever(override_name=override)
                elif args.retriever != "auto":
                    raise ValueError(f"无法加载检索插件 {args.retriever!r}：未找到配置文件 {tools_cfg_path}")
            memory = MemoryStore(data_dir, create_dirs=False, retriever=retriever)
            report = evaluate_search(memory, cases, root=args.root, limit=args.limit)
        elif args.mode == "agent":
            cases = _filter_items(load_cases(cases_path), category=args.category, max_cases=args.max_cases)
            tools_cfg_path, loaded_cfg = _load_tools_config(cfg_path)
            llm = _build_eval_llm(loaded_cfg, tools_cfg_path, args.model)
            report = evaluate_agent(
                llm,
                data_dir,
                cases,
                config_path=cfg_path,
                tools_config=loaded_cfg,
            )
        else:
            input_hash = hashlib.sha256(cases_path.read_bytes()).hexdigest()
            scenarios = _filter_items(load_scenarios(cases_path), category=args.category, max_cases=args.max_cases)
            tools_cfg_path, loaded_cfg = _load_tools_config(cfg_path)
            llm = _build_eval_llm(loaded_cfg, tools_cfg_path, args.model)
            cons_name = (args.consolidator_model or "").strip() or None
            if loaded_cfg is not None:
                consolidator_llm: ModelInvoker | None = loaded_cfg.build_consolidator_llm(
                    tools_cfg_path.parent,
                    fallback_llm=llm,
                    model_name=cons_name,
                )
            elif cons_name is not None:
                consolidator_llm = _build_eval_llm(None, tools_cfg_path, cons_name)
            else:
                consolidator_llm = None
            judge_name = (args.judge_model or "").strip() or None
            if args.no_judge:
                judge: ModelInvoker | None = None
            elif judge_name is not None:
                judge = _build_eval_llm(loaded_cfg, tools_cfg_path, judge_name)
            else:
                judge = llm

            # 向 stderr 输出共享长对话沉淀完成进度
            def _report_setup_done(setup_rep: dict[str, object]) -> None:
                sec = float(setup_rep.get("latency_ms") or 0.0) / 1000.0
                gid = setup_rep.get("shared_group")
                steps_n = setup_rep.get("steps_executed")
                print(f"[setup] {gid} ready ({steps_n} steps, {sec:.1f}s)", file=sys.stderr, flush=True)

            # 向 stderr 输出单题完成进度，避免长跑大样本评测时终端无反馈且不污染 stdout 汇总
            def _report_progress(done: int, total: int, rec: dict[str, object]) -> None:
                status = "PASS" if rec.get("passed") else "FAIL"
                sec = float(rec.get("latency_ms") or 0.0) / 1000.0
                print(f"[{done}/{total}] {status} {rec.get('id')} ({sec:.1f}s)", file=sys.stderr, flush=True)

            report = evaluate_memory(
                llm,
                scenarios,
                config_path=cfg_path,
                tools_config=loaded_cfg,
                consolidator_llm=consolidator_llm,
                judge_llm=judge,
                workers=args.workers,
                on_progress=_report_progress,
                on_setup_done=_report_setup_done,
            )
            report["input_sha256"] = input_hash
            report["answer_matching"] = "numeric-format-v1"
            report["summary"]["layers"] = score_records(scenarios, report)["summary"]
    finally:
        for invoker in llms_to_close:
            asyncio.run(invoker.aclose())
        if loaded_cfg is not None:
            asyncio.run(loaded_cfg.plugin_manager.terminate_all())

    if args.output:
        safe_write_report(Path(args.output), data_dir, report)

    extra = f"  retriever={report['retriever']}" if "retriever" in report else ""
    print(f"Eval mode={report['mode']}{extra}  git={report['git_commit']}")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    if report["failures"]:
        print("\nFailed cases:")
        for item in report["failures"]:
            cat = f"[{item['category']}] " if item.get("category") else ""
            print(f"  - {cat}{item['id']}: {item['reason']}")
    if args.mode == "bench" and report["failures"]:
        print(
            f"FAIL: bench 模式发现 {len(report['failures'])} 项工程不变量校验失败。",
            file=sys.stderr,
        )
        return 1
    if args.fail_under is not None and args.mode in {"search", "memory", "proactive", "harness"}:
        summary_obj = report.get("summary")
        pass_rate = summary_obj.get("pass_rate") if isinstance(summary_obj, dict) else None
        if not isinstance(pass_rate, (int, float)) or float(pass_rate) < args.fail_under:
            print(
                f"FAIL: pass_rate={pass_rate} 低于阈值 --fail-under={args.fail_under}",
                file=sys.stderr,
            )
            return 1
    return 0
