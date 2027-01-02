# 评测指南与历史结果

[返回项目首页](../README.md) · [离线重评说明](offline-rescore.md) · [当前状态](dev-log.md)

先确定要回答的问题。检索命中、模型的回答质量和工具操作是否成功，分别对应不同指标。引用旧结果时，请同时注明提交、题集范围、模型和判分规则。

## 选择命令

| 目的 | `python -m evals` 模式 | 外部请求 |
| --- | --- | --- |
| 核对本地 Markdown 检索 | `search` | 使用本地 FTS5 时无需模型 |
| 检查上下文护栏与主动行为 | `harness`、`proactive` | 以下示例使用 `--offline` |
| 复核已有回答、生成留出集、对比两版 | `rescore`、`holdout`、`regression` | 本地文件即可 |
| 测量检索扩展性与异步调度 | `bench` | 默认离线，`--live-kv-ablation` 会调用模型 |
| 获取公开数据 | `download` | 联网下载 |
| 测试单轮工具使用与多轮记忆 | `agent`、`memory` | 调用配置的模型，可能计费 |

### 本地检查

在仓库根目录完成 `uv sync --frozen` 后，可按需选择下列命令。

```bash
uv run python scripts/check.py
uv run python scripts/coverage_report.py --fail-under 85
uv run python -m evals --help
uv run python -m evals --mode search --offline --retriever fts5_bm25 --fail-under 0.90
uv run python -m evals --mode proactive --offline
uv run python -m evals --mode harness --offline --fail-under 1.0
uv run python -m evals --mode bench --output evals/public/bench-report.json
```

仓内 [40 道检索题](../evals/sample_cases.jsonl)和 [16 个多轮场景](../evals/memory_scenarios.jsonl)用于开发回归。单看总分可能掩盖某一题的退步。已有历史报告时，先按[离线重评说明](offline-rescore.md)核对输入哈希、作答状态和判分来源，再看配对结果。

### 下载后在本地做检索

下面第一条命令需要联网，第二条只查已下载的材料。默认输出目录 `evals/public/` 受 Git 忽略。

```bash
uv run python -m evals --mode download --dataset all --longmemeval-limit 70 --locomo-memory-limit 100 --locomo-max-convs 1
uv run python -m evals --mode search --offline --retriever fts5_bm25 --data-dir evals/public/locomo_search_data --cases evals/public/locomo_search_cases.jsonl
```

### 使用真实模型

**以下命令可能产生模型费用。** 每轮整理、作答和判分都可能发出请求。`--no-judge` 只关掉裁判。把示例模型名换成自己的已配置档案，先用少量样本检查接入，再确定完整评测规模。

```bash
uv run python -m evals --mode memory --model deepseek --max-cases 1 --output evals/public/smoke.json
uv run python -m evals --mode memory --model deepseek --cases evals/public/longmemeval_scenarios.jsonl --max-cases 1 --output evals/public/oracle-smoke.json
uv run python -m evals --mode bench --live-kv-ablation --kv-turns 8 --output evals/public/bench-kv.json
```

第一条使用仓内场景。第二条使用上一步下载的 Oracle 样本。冒烟测试只能证明流程能否执行，不宜拿来报告准确率。不要上传原始回答、私有题集、凭据或带身份信息的运行日志。

## 如何读记忆结果

- [LongMemEval](https://github.com/xiaowu0162/LongMemEval) 的 Oracle 只提供证据会话。S 和 M 含干扰对话，应分别报告。当前 [`lme-qa-v1`](../evals/longmemeval.py) 按题型判分，拒答子集归回原始六类后再算等权平均。
- [LoCoMo](https://github.com/snap-research/locomo) 的多道题可能来自同一段对话。共用初始化的题不能当成相互独立的实验。可选的英文词干 F1 需要单独安装 NLTK。
- 新转换的公开问答不要求指定工具。检索行为单列，自定义场景仍可显式要求工具或文件结果。旧报告保留原始口径，不会自动获得新裁判的评分。

## 历史基准

以下保留项目此前公布的数据。这些模型成绩沿用原报告。不同题集、判分方式或硬件下的结果不能直接相减。当前持续集成结果见[首页](../README.md#测试与评测)。

| 基准 | 历史结果 | 读数边界 |
| --- | --- | --- |
| 仓内多轮记忆 | `1b421d2` 为 15/16，`ca7fbd1` 严格文件断言为 13/16 | 后者语义判定 16/16，142 次调用中服务端缓存命中率 77.3%，前缀复用率 93.4%。存在绕过编辑工具直接写文件并保留旧值的失败案例 |
| LoCoMo Memory | 80/100，原报告区间 71.1%–86.7% | `v2-neutral` 判分。来自同一段含 19 次会话的对话，不代表跨对话准确率 |
| LongMemEval Oracle | 63/70，原报告区间 80.8%–95.1% | `v2-neutral` 判分。从 500 题抽取 70 题，7 个抽样层各 10 题，时间推理 7/10 |
| LoCoMo Search | FTS5 命中 121/200，Recall 73.8%，MRR 0.690 | 272 篇材料。线性检索命中率 28.5%，单跳和时间题的 FTS5 命中率均为 94% |

旧的通用判分提示指纹为 `08e7c0adcb56`。核对旧分数时也要看 `self_judged`，区分同模型自评和独立判分。

### 缓存与检索扩展性

以下是 [系统基准](../evals/system_bench.py) 在 `f61ab8e` 和 `ca7fbd1` 时期记录的实验。

![对比固定与未固定系统提示前缀时的缓存命中](assets/bench-kv-ablation.svg)

8 轮 DeepSeek 对话，23 个工具，未触发工具调用。冻结提示前缀后，输入缓存命中率从 20.2% 变为 86.5%，其中第 2–8 轮为 96.2%。未命中输入由 37,951 降至 6,535 Token，平均首字延迟由 718.7 降至 610.6 毫秒。网络会影响延迟，热轮结果不能当作日常命中率。

![不同语料规模的检索对比和异步并发测试](assets/bench-retrieval-kernel.svg)

| 场景 | 历史观测 | 条件 |
| --- | --- | --- |
| 双语高干扰检索 | FTS5 Top-5 命中率均为 100%，线性检索依次为 100%、90%、20%、10% | 50 题，依次为 100、500、2,000、5,000 篇，最大规模 P95 为 450.6 与 825.8 毫秒 |
| 会话并发 | 吞吐依次为 14.0、92.3、112.7 回合/秒，事件循环 P95 抖动为 0.76、1.50、3.80 毫秒 | 1、10、32 个会话，每回合约 60 毫秒模拟流式 I/O。该负载未新增线程，其他任务仍可启用辅助线程 |
| 取消操作 | 流式中止、会话队列排空、进程组取消的 P95 分别为 0.37、1.25、0.72 毫秒 | 本地回环和隔离进程测试 |
| 容器资源 | 常驻内存 41.0 MiB，CPU 0.28% | 一次 Linux 容器观测，内存上限 512 MiB，开启 Web、Telegram、调度和值班 |
| Telegram 排版 | 500 次样本，2,494 条/秒 | 仅测本地格式转换，不含投递时间 |
