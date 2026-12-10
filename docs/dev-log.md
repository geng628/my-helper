# My Helper v2 当前状态卡（原地覆盖，硬上限 <= 6 KB）

> **维护契约**：仅保留当前基线、最新验证数字、近 5 个里程碑与下一步，交付前**原地覆盖更新**（[scripts/check.py](../scripts/check.py) 守卫 `<= 6144` 字节）；旧记录归档至 [docs/archive/](archive/dev-log-history.md)，禁无限追加。

## 一、主干基线与入口索引

- **当前主线**：`#173` 单线程全异步微内核（[ADR 0003](decisions/0003-single-thread-async-event-driven-architecture.md)）+ 单轨完整沙箱 Shell（[ADR 0004](decisions/0004-single-mode-sandbox-shell.md)）+ 回合轨迹与跨通道隔离用量账本（`#192`）+ 透明主动值班工作台（`#195`）+ `#199`–`#203` 思维链保真、空闲沉淀、全端点隐私、历史分页与模型/值班热重载闭环。
- **核心文档**：[AGENTS.md](../AGENTS.md)（`<= 5 KB`）｜[non-goals.md](non-goals.md)（`<= 3 KB`）｜[architecture.md](architecture.md)（`<= 12 KB`）｜[ADR 目录](decisions/README.md)（[0001](decisions/0001-docker-sandbox-full-shell.md) / [0002](decisions/0002-channel-attachments-and-runtime-introspection.md) / [0003](decisions/0003-single-thread-async-event-driven-architecture.md) / [0004](decisions/0004-single-mode-sandbox-shell.md)）
- **历史归档**：[archive/dev-log-history.md](archive/dev-log-history.md)｜[archive/mvp-design-v1.md](archive/mvp-design-v1.md)｜[archive/dev-log-2026-11.md](archive/dev-log-2026-11.md)

## 二、最新验证与量化基线（`#203` 闭环）

| 维度 | 口径与规模 | 实测结果 |
| --- | --- | --- |
| 全量测试与门禁 | `pytest`（含 5 条真 Chrome CDP E2E）+ `coverage_report.py` + `check.py --static-only` | **`575 passed`**、语句覆盖率 **`92.40%`**（`19369/20961`）、静态门禁 **10/10 全绿**（5 树注释 0 缺失、4 树 0 `type: ignore`、0 新增源码抓取） |
| 主动值班离线评测 | `evals --mode proactive --offline`（18 题：9 主动召回 + 9 克制与安全） | 总通过率 **`100.0%`**（`18/18`，召回 `100%`、克制与防注入 `100%`） |
| 检索准确率与扩展消融 | 仓内 40 题 / `LoCoMo` 200 题 / `100~5000` 篇高干扰双语（`avg_df~19%`） | 仓内 `fts5` **`95.0%`**（负例 `100%`）；`LoCoMo` **`60.5%`**（Recall **`73.8%`**，MRR `0.690`，单跳/时序均 **`94%`**，较 `linear` **`+32.0pp`**）；5,000 篇 Top-5 **`100%`** vs `10%`（P95 **`450.6ms`**，**1.83×**） |
| 异步微内核工程压测 | 流式/进程组取消 + `1/10/32` 并发 + Linux 只读 Docker 实机 | 流式取消 P95 **`0.37ms`**（0 脏写/0 SSE 泄漏）、进程组 P95 **`0.72ms`**（0 孤儿）；32 并发 **`112.7 turns/s`**（8.06×）、事件循环 P95 **`3.80ms`**、新增线程 **`0`**；实机容器 **`41.0 MiB`**（`4 PIDs`） |
| KV 前缀冻结消融（实模） | `deepseek-chat` 8 轮、23 工具、首轮 `4,895` tok、`tool_calls=0` | 命中率 **`20.2% → 86.5%`**（热轮 T2–T8 **`96.2%`**），断档 `7 → 0`，未命中输入 **-82.8%**，费用 **-72.5%**，均值 TTFT **-108ms** |
| 实模多轮记忆（`v2-neutral`） | 仓内 16 场景 + 公开 `LoCoMo` / `LongMemEval` | `LoCoMo conv-26` `80/100`、`LongMemEval_oracle` `63/70 (90.0%)`；`ca7fbd1` 16 场景严格文件断言 `13/16`（语义 `16/16`，缓存命中 `77.3%`） |

## 三、近 5 个里程碑

1. **五项高危稳定性、安全与热重载修复闭环（`#199`–`#203`）**：
   - `#199` 补齐 Gemini `functionCall`/文本分片 `thoughtSignature`/`id` 透传与 Anthropic `redacted_thinking` 加密块多轮保真且展示层零密文泄漏；
   - `#200` 接通运行时周期空闲沉淀、LRU 活跃跟踪与停机有界宽限等待，修复 CLI 退出冲刷与同步 `input` 阻塞；
   - `#201` 收口 `/api/status` 与 `/api/jobs*` 全端点跨通道脱敏、`search_chat_history` 默认会话隔离与 FTS5 `asyncio.to_thread` 卸载；
   - `#202` 补齐 `/api/sessions` SQL 白名单与 `/new` 标题刷新、`/api/history` 穿越压缩游标分页、SSE 竞态防冲刷与 `send_file` 卡片持久化；
   - `#203` 实现 `configure_model` 留空 Key 同上游/同协议安全复用与无损保留多模型/`consolidator`/`watch` 槽位，新增受鉴权 `POST /api/models/switch` 与网页模型胶囊快捷热切菜单，落地 `AssistantRuntime.reconfigure_watchman` 真热重载（策略热更、周期启停防双任务泄漏、`/api/status` 与 `/api/watch` 实时同步）并加固无头 Chrome E2E 稳定性。
2. **主动值班闭环与 Web 透明值班工作台（`#195`：`#196`/`#197`/PR 3）**：落地定时到期嘱托与窄工具、后台三选一着落与脱敏留痕审计、`proactive` 18 题离线评测（100%）、`/api/watch*` 全套接口与亮/暗纸面风值班工作台。
3. **Web 历史轨迹回放与「用量与轨迹」工作台（`#192` PR 2 + `#193`）**：SQLite `turn_traces` 同事务原子落盘、`GET /api/history` 单次批量挂接、`GET /api/usage` 跨通道零硬编码隐私隔离与用量账本。
4. **零依赖 FTS5 两层融合检索与一键量化基准（`#190`/`#191`）**：`LoCoMo Search` 升至 **`60.5%`**（Recall `73.8%`），5,000 篇 P95 `450.6ms`（`1.83×`），图表沉淀至 `docs/assets/`。
5. **单线程全异步微内核与单轨容器沙箱（`#173` / ADR 0003–0004）**：收口纯异步事件总线、会话邮箱排程、单轨 `SandboxProcessManager` 与只读 Docker 内核隔离。

## 四、已知边界与下一步

- **边界**：纯词法 BM25 对零词面重合改写与 4+ 跳推理仍有词面天花板（可经 `RetrieverProtocol` 外挂 Hybrid 插件）；`run_command` 绕过 `edit_file` 直写 `data/memory/` 待按需收口；历史轨迹回放依赖 `#193` 之后的新落盘回合。
- **下一步**：合入 `#203` 收口本轮五项修复；按需收口 `data/memory/` 写边界并复测 16 场景。
