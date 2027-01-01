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

历史数据与重评文件应保留在 Git 忽略目录中。建议固定一套未参与开发的留出题，再用相同评分器比较两版，失败题可单独用于回归测试。
