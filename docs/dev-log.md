# My Helper v2 当前状态卡（原地覆盖，硬上限 <= 6 KB）

> **维护契约**：仅保留当前基线、最新验证数字、近 5 个里程碑与下一步，交付前**原地覆盖更新**（[scripts/check.py](../scripts/check.py) 守卫 `<= 6144` 字节）；旧记录归档至 [docs/archive/](archive/dev-log-history.md)，禁无限追加。

## 一、主干基线与入口索引

- **当前主线**：`#173` 单线程全异步微内核（[ADR 0003](decisions/0003-single-thread-async-event-driven-architecture.md)）+ 单轨完整沙箱 Shell（[ADR 0004](decisions/0004-single-mode-sandbox-shell.md)）+ Telegram 真 `/new`、HTML 富文本排版与单轮 Token/缓存脚注 + FTS5 文档+行两层融合检索 + 一键量化基准（`evals/system_bench.py`）。
- **核心文档**：[AGENTS.md](../AGENTS.md)（`<= 5 KB`）｜[non-goals.md](non-goals.md)（`<= 3 KB`）｜[architecture.md](architecture.md)（`<= 12 KB`）｜[ADR 目录](decisions/README.md)（[0001](decisions/0001-docker-sandbox-full-shell.md) / [0002](decisions/0002-channel-attachments-and-runtime-introspection.md) / [0003](decisions/0003-single-thread-async-event-driven-architecture.md) / [0004](decisions/0004-single-mode-sandbox-shell.md)）
- **历史归档**：[archive/dev-log-history.md](archive/dev-log-history.md)｜[archive/mvp-design-v1.md](archive/mvp-design-v1.md)｜[archive/dev-log-2026-11.md](archive/dev-log-2026-11.md)

## 二、最新验证与量化基线（`f61ab8e` / `ca7fbd1`）

| 维度 | 口径与规模 | 实测结果 |
| --- | --- | --- |
| 一键体检 `scripts/check.py` | 13 项全量门禁 | **13/13 全绿**：`513 passed`（含整车 6 场景 + 真 Chrome CDP E2E）、覆盖率 **`92.15%`**、5 树注释 0 缺失、4 树 0 `type: ignore` |
| 检索准确率与扩展消融 | 仓内 40 题 / `LoCoMo` 200 题 / `100~5000` 篇高干扰双语（`avg_df~19%`） | 仓内 `fts5` **`95.0%`**（负例 `100%`）；`LoCoMo` **`60.5%`**（Recall **`73.8%`**，MRR `0.690`，单跳/时序均 **`94%`**，较旧版 `+8.0pp`、较 `linear` **`+32.0pp`**）；5,000 篇 Top-5 **`100%`** vs `10%`（P95 **`450.6ms`** vs `825.8ms`，**1.83×**） |
| 异步微内核工程压测 | 流式/进程组取消 + `1/10/32` 并发 + Linux 只读 Docker 实机 | 流式取消 P95 **`0.37ms`**（0 脏写/0 SSE 泄漏）、进程组 P95 **`0.72ms`**（0 孤儿）；32 并发 **`112.7 turns/s`**（8.06×）、事件循环 P95 **`3.80ms`**、并发新增线程 **`0`**；实机容器常驻 **`41.0 MiB`**（`4 PIDs`） |
| KV 前缀冻结消融（实模） | `deepseek-chat` 8 轮、23 工具、首轮 `4,895` tok、`tool_calls=0` | 命中率 **`20.2% → 86.5%`**（热轮 T2–T8 **`96.2%`**），断档 `7 → 0`，未命中输入 **-82.8%**，估算费用 **-72.5%**，均值 TTFT **-108ms** |
| 实模多轮记忆（`v2-neutral`） | 仓内 16 场景 + 公开 `LoCoMo` / `LongMemEval` | 公开集基线 `LoCoMo conv-26` `80/100`、`LongMemEval_oracle` `63/70 (90.0%)`；`ca7fbd1` 重测 16 场景严格文件断言 `13/16`（语义 `16/16`，142 调用缓存命中 `77.3%`；2 例暴露 ADR 0004 下模型经 `run_command` 改写 `projects.md` 留旧串） |

## 三、近 5 个里程碑

1. **零依赖 FTS5 文档+行两层过期安全融合检索**：基于 95 题错题诊断升级 `plugins/fts5_retriever.py`（788 行）与 `shared/text_search.py`（`lru_cache` + Porter 哑音 `e` 一致化），实现永久/限时分舱文档级+行级融合与单文件 1 槽多窗口合并（MMR），零过拟合下 `LoCoMo Search` 由 `52.5%` 跃升至 **`60.5%`**（Recall `73.8%`、`single-hop`/`temporal` 双达 `94%`），5,000 篇 P95 反降至 `450.6ms`（`1.83×`）。
2. **一键系统量化基准套件与论文风静态图（PR `#190`）**：新增 `evals/system_bench.py`（`--mode bench`），完成检索扩展、单线程微内核与实模 KV 消融全套量化并沉淀 2 张极简静态 SVG 图表至 `docs/assets/`。
3. **Telegram 富文本排版与单轮 Token/缓存脚注（PR `#189`）**：零依赖 `telegram_format.py`（Markdown→HTML 卡片、UTF-16 4096 安全分块、超长 URL 局部展开）、HTTP 400 纯文本兜底与 `OutboundMessage.cache` 透传展示（SQLite 零污染）。
4. **真 `/new` 空白会话翻页与 `/refresh` 职责分离（PR `#188`）**：`clear_session_context` 无损单调推游标，`abort_and_wait` 与附件下载取消杜绝并发泄漏。
5. **单轨沙箱 Shell 减法与 `#173` 全异步微内核（PR `#183`、`#185`）**：依 [ADR 0004](decisions/0004-single-mode-sandbox-shell.md) 净减 `2,259` 行宿主白名单代码，三通道运行于单线程 `asyncio` 微内核。

## 四、已知边界与下一步

- **边界**：纯词法 BM25 对零词面重合的语义改写与 4+ 跳推理仍有词面天花板（如需语义检索可经 `RetrieverProtocol` 外挂 Hybrid 插件）；`ca7fbd1` 重测暴露 `run_command` 绕过 `edit_file` 直写 `data/memory/` 待收口。
- **下一步**：合入 FTS5 两层融合升级 PR；按需收口 `data/memory/` 写边界并复测 16 场景。
