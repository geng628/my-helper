# My Helper v2 当前状态卡（原地覆盖，硬上限 <= 6 KB）

> **维护契约**：仅保留当前基线、最新验证数字、近 5 个里程碑与下一步，交付前**原地覆盖更新**（[scripts/check.py](../scripts/check.py) 守卫 `<= 6144` 字节）；旧记录归档至 [docs/archive/](archive/dev-log-history.md)，禁无限追加。

## 一、主干基线与入口索引

- **当前主线**：`#173` 单线程全异步微内核（[ADR 0003](decisions/0003-single-thread-async-event-driven-architecture.md)）+ 单轨完整沙箱 Shell（[ADR 0004](decisions/0004-single-mode-sandbox-shell.md)）+ SQLite 持久化回合轨迹与跨通道隐私隔离 Web 用量账本（`#192`）+ FTS5 文档+行两层融合检索 + 一键量化基准（`evals/system_bench.py`）。
- **核心文档**：[AGENTS.md](../AGENTS.md)（`<= 5 KB`）｜[non-goals.md](non-goals.md)（`<= 3 KB`）｜[architecture.md](architecture.md)（`<= 12 KB`）｜[ADR 目录](decisions/README.md)（[0001](decisions/0001-docker-sandbox-full-shell.md) / [0002](decisions/0002-channel-attachments-and-runtime-introspection.md) / [0003](decisions/0003-single-thread-async-event-driven-architecture.md) / [0004](decisions/0004-single-mode-sandbox-shell.md)）
- **历史归档**：[archive/dev-log-history.md](archive/dev-log-history.md)｜[archive/mvp-design-v1.md](archive/mvp-design-v1.md)｜[archive/dev-log-2026-11.md](archive/dev-log-2026-11.md)

## 二、最新验证与量化基线（`9c7dcb4` + `#192`）

| 维度 | 口径与规模 | 实测结果 |
| --- | --- | --- |
| 全量测试与门禁 | `pytest`（含 2 条真 Chrome CDP E2E）+ `coverage_report.py` + `check.py --static-only` | **`522 passed`**、语句覆盖率 **`92.21%`**（`17351/18817`）、静态门禁 **10/10 全绿**（5 树注释 0 缺失、4 树 0 `type: ignore`、0 新增源码抓取） |
| 检索准确率与扩展消融 | 仓内 40 题 / `LoCoMo` 200 题 / `100~5000` 篇高干扰双语（`avg_df~19%`） | 仓内 `fts5` **`95.0%`**（负例 `100%`）；`LoCoMo` **`60.5%`**（Recall **`73.8%`**，MRR `0.690`，单跳/时序均 **`94%`**，较旧版 `+8.0pp`、较 `linear` **`+32.0pp`**）；5,000 篇 Top-5 **`100%`** vs `10%`（P95 **`450.6ms`** vs `825.8ms`，**1.83×**） |
| 异步微内核工程压测 | 流式/进程组取消 + `1/10/32` 并发 + Linux 只读 Docker 实机 | 流式取消 P95 **`0.37ms`**（0 脏写/0 SSE 泄漏）、进程组 P95 **`0.72ms`**（0 孤儿）；32 并发 **`112.7 turns/s`**（8.06×）、事件循环 P95 **`3.80ms`**、并发新增线程 **`0`**；实机容器常驻 **`41.0 MiB`**（`4 PIDs`） |
| KV 前缀冻结消融（实模） | `deepseek-chat` 8 轮、23 工具、首轮 `4,895` tok、`tool_calls=0` | 命中率 **`20.2% → 86.5%`**（热轮 T2–T8 **`96.2%`**），断档 `7 → 0`，未命中输入 **-82.8%**，估算费用 **-72.5%**，均值 TTFT **-108ms** |
| 实模多轮记忆（`v2-neutral`） | 仓内 16 场景 + 公开 `LoCoMo` / `LongMemEval` | 公开集基线 `LoCoMo conv-26` `80/100`、`LongMemEval_oracle` `63/70 (90.0%)`；`ca7fbd1` 重测 16 场景严格文件断言 `13/16`（语义 `16/16`，142 调用缓存命中 `77.3%`；2 例暴露 ADR 0004 下模型经 `run_command` 改写 `projects.md` 留旧串） |

## 三、近 5 个里程碑

1. **Web 历史轨迹回放与「用量与轨迹」工作台（`#192` PR 2）**：`GET /api/history` 单次批量挂接持久化轨迹（零 N+1，兼容旧无轨迹消息）；新增 `GET /api/usage` 并在 `events.py` 单源复用 `mask_opaque_chat_id` 实施零硬编码跨通道隐私隔离（外部会话擦除原始 `chat_id` 且工具步白名单仅留 `tool`/`duration_ms`/`is_error`）；零依赖单文件前端复原可折叠工具卡片与缓存/耗时/模型元信息，并新增亮/暗纸面风第 3 工作台 Tab（KPI/按模型表/时间窗切换/SSE 静默刷新/全 DOM API 防 XSS）。
2. **回合轨迹与用量持久化及 Telegram `/status` 展示（PR `#193`）**：在 SQLite `StateStore` 新增 `turn_traces` 表，支持旧库幂等迁移、与 `append_turn` 同事务原子落盘/取消回滚、500 键分片批量查与跨时区聚合；`AssistantApp` 先脱敏后截断落盘且绝不污染跨轮上下文，Telegram `/status` 展示重启不丢的今日/累计持久化用量。
3. **零依赖 FTS5 文档+行两层过期安全融合检索（PR `#191`）**：升级 `plugins/fts5_retriever.py` 与 `shared/text_search.py`，实现永久/限时分舱两层融合与 MMR 多窗口合并，`LoCoMo Search` 升至 **`60.5%`**（Recall `73.8%`、`single-hop`/`temporal` 双 `94%`），5,000 篇 P95 降至 `450.6ms`（`1.83×`）。
4. **一键系统量化基准套件与论文风静态图（PR `#190`）**：新增 `evals/system_bench.py`（`--mode bench`），完成检索扩展、单线程微内核与实模 KV 消融全套量化并沉淀 2 张静态 SVG 图表至 `docs/assets/`。
5. **Telegram 富文本排版、真 `/new` 与单轨沙箱 Shell（PR `#185`/`#188`/`#189`）**：落地 `telegram_format.py`、无损翻页 `clear_session_context` 与 [ADR 0004](decisions/0004-single-mode-sandbox-shell.md) 净减 `2,259` 行宿主白名单代码。

## 四、已知边界与下一步

- **边界**：纯词法 BM25 对零词面重合的语义改写与 4+ 跳推理仍有词面天花板（可经 `RetrieverProtocol` 外挂 Hybrid 插件）；`run_command` 绕过 `edit_file` 直写 `data/memory/` 待按需收口；历史轨迹回放依赖 `#193` 之后的新落盘回合，升级前旧消息按无轨迹兼容渲染。
- **下一步**：合入 `#192` PR 2 完成可观测性闭环；按需收口 `data/memory/` 写边界并复测 16 场景。
