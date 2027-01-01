# 历史测评复核

当答案正确但没有使用指定工具时，用户体验和工程检查会给出不同结论。保留原始通过标记，分别报告答案、工具、文件与执行状态。不要把它们平均为单个记忆准确率。

## 只读重评

给出生成原报告时使用的同一份 JSONL，包含共享准备行。输出必须使用新文件名。重评入口在加载环境配置和模型前返回，不执行工具、检索或模型请求。

```bash
uv run --offline python -m evals --mode rescore --offline \
  --cases evals/memory_scenarios.jsonl --report evals/public/before.json \
  --compare-report evals/public/after.json --output evals/public/pair.json
```

单份报告省略 `--compare-report`。按 ID、类别、共享组、提问步骤和可用的题库 SHA-256 校验。新生成的 CLI 报告自动带哈希，老报告没有时 `input_verified=false`，需另外核对归档清单。每轮单独配对，未作答的题不填假答案。不要同时改变版本、题库、判分器、工具集和采样参数。

- `original` 保存原通过标记，`normalized` 在有回答且证据充足的题上重算格式断言，其余失败保留。只清理合法千位分隔符和中文日期时间数字的空格。正、负词面断言应用同样规则。否定句、近义表达仍需人工复核。
- `answer` 只看回答断言与已保存的 Judge 结果。未另行产生新判决。按 `source_judge` 和每个提问的 `judge` 区分自评、独立模型与词面兜底。一次场景中多个提问必须全部满足相应要求。没有可用证据时显示空值。
- `tools` 检查命中指定工具名，不能证明取回了正确证据。`files` 复用原文件断言日志，不读取当前文件冒充历史状态。缺少检索片段或证据 ID 时，不重新声称测出了 Recall@K。
- `delivery` 把已知的准备和执行失败计入流程失分，排除缺题、接口错误和记录不足。单列共享准备失败组数及受影响的题数。配对表为各列分别给出交集分母、两侧均值和各自胜出数。不同轮次同一问题不独立，单段对话的多道题也不独立。
- 新的 `memory` 报告在 `summary.layers` 保留上述分层统计。原模式下的 `--no-judge` 仅关闭裁判，仍可能产生作答费用；`--mode memory --offline` 会明确报错，不能用来读取历史报告。

## 公开基准

**LoCoMo**　加 `--locomo-f1` 后按[作者的 QA 评分函数](https://github.com/snap-research/locomo/blob/main/task_eval/evaluation.py)计算。使用预先装好 NLTK 的独立评测环境，复核版本为 3.9.2。无需下载语料，不改变助手运行依赖。多跳按逗号分项匹配，开放域取分号前答案，其他普通题使用英文词干 F1。对抗题检查原脚本的英文拒答短语。结果在 `locomo_qa`，为有回答样本的算术平均。长中文回答与英文短答案可能重合很少，不能解释为语义正确率。

**LongMemEval**　[官方项目](https://github.com/xiaowu0162/LongMemEval)区分 oracle、S 和 M。下载模式新增 `--longmemeval-split oracle|s|m`，默认仍是只含证据会话的 oracle，非默认版本单独命名。下载会联网，旧报告重评不需要下载。需全量时按原方式设 `--longmemeval-limit 0`。每种版本需使用独立报告，不要把子集或旧 Judge 称为论文成绩。

单份重评可用 `--export-lme 新文件.jsonl` 导出 question_id 和 hypothesis。仅在已有独立产生的[官方格式判分日志](https://github.com/xiaowu0162/LongMemEval/blob/main/src/evaluation/evaluate_qa.py)时用 `--lme-labels 日志.jsonl`，按题号、回答原文和布尔标签校验，并记录标签模型。若没有外部标签，`lme_label` 分母为 0，分数为空。不会调用官方的在线判分程序。导出文件含原回答，请保存在私有目录。

## 版本边界

公开题库转换器过去为每段会话只安排一次整理，但未覆盖超过 24 条的尾部。新转换的样本显式设置足以覆盖最长会话的批容量，核对实际处理条数；不足时报告准备失败。只改评测输入和断言。历史报告不补写缺失证据，也不假定每条内容都被正确理解。长消息仍受被测程序输入截断和模型上下文限制。

历史数据与重评文件应保留在 Git 忽略目录中。

## 冻结独立测试集

```bash
uv run --offline python -m evals --mode holdout --offline \
  --cases evals/public/raw/longmemeval_oracle.json \
  --exclude-cases evals/public/longmemeval_scenarios.jsonl \
  --per-category 15 --seed 42 --output evals/public/holdout-v1
```

只用本地 Oracle 源文件。用重复的 `--exclude-cases` 提供**全部已见题库**。原始池补回旧版丢失的证据编号。排除同题族（含拒答变体）、规范化后相同的问题、同编号或内容相同的会话，留出题之间也检查。先选候选少的类别，类内按种子和题号的哈希排序。不同版本的旧题仍按题号和历史排除。旧题无法对齐、原始池含干扰会话或配额不足直接失败，不从旧题补齐。

目录必须不存在。保存 `cases.jsonl` 和 `manifest.json`（源文件、旧题库及输出 SHA-256、种子和分层数）。首次使用前固定清单与主指标，核对输出指纹；不要按结果换种子或用留出题调参。已看过失败案例的版本只能用下一套未见题做确认。这个去重范围限于提供的历史记录，不能排除语义改写或预训练污染。均衡抽样不代表真实使用频率，Oracle 也不测试长上下文干扰。

## 断网自动回归

```bash
uv run --offline python -m evals --mode regression --offline \
  --cases evals/public/holdout-v1/cases.jsonl --metric delivery \
  --pair evals/public/base-1.json evals/public/candidate-1.json \
  --pair evals/public/base-2.json evals/public/candidate-2.json \
  --output evals/public/comparison.json
```

以上报告是未来实验的输入示例。命令不会生成回答，也不读取线上配置。每个 `--pair` 是相同条件的一轮，基线在前。每侧绑定同一提交，校验题库、模型、Judge 配置和重复报告。旧报告缺哈希时，需显式提供 `--archive`，其 `raw` 对象的各项必须含匹配的 `report_sha256`、`cases_sha256` 和 `sha`。旧记录未保存的采样参数、工具及环境仍需人工确认。报告只写新文件，含逐题变化，留在私有目录。

多个任务一起分析时，提前固定本地 JSON 清单。路径相对于清单，可另加每项的 `archive` 路径。

```json
[
  {"name":"core","cases":"core.jsonl","pairs":[["old1.json","new1.json"],["old2.json","new2.json"]]},
  {"name":"oracle","cases":"oracle.jsonl","pairs":[["before.json","after.json"]]}
]
```

```bash
uv run --offline python -m evals --mode regression --offline \
  --plan evals/public/plan.json --output evals/public/batch.json
```

- 预先选一个二值主指标。默认 `delivery` 反映端到端交付，`answer` 只看可评分回答。每次按题号配对，输出候选减基线的通过率差、胜负平和状态计数。缺少任一配对或少于两个独立组时，只列描述统计，不做推断。
- 同题多轮、同一共享准备、相同历史及有证据交集的题合成一组，间接重叠同样合并。假定组之间独立、零假设下组内两版可整体互换。用整数和的分布精确计算[双侧配对置换检验](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html)。组内题次不单独翻转。区间用固定种子按组有放回抽样 10,000 次，每次按题次加权，取 95% 百分位区间。组间差值比例完全相同时不报区间。小样本区间只供参考。
- 显著性水平 0.05。批量按[Holm 法](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html)校正，保留计划内证据不足的检验次数。看 `p_adjusted` 和 `decision`，区间仍是单项区间。退出码 1 表示检出显著退步，2 表示没有检出显著退步但有任务证据不足，0 表示完成且未检出显著退步。输入错误也会使进程失败，只有成功产出的新 JSON 才能用于判读。未显著不等于等效，也不能证明改动安全。
- 常规 CI 的 pytest 自动跑合成对照及仓内 40 题检索基线，逐题拦截新增失败。私有记忆报告由持有者在本机按清单运行，CI 不上传旧答案，也不运行付费测评。
