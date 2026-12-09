# My Helper v2 当前状态卡（原地覆盖，硬上限 <= 6 KB）

> **维护契约**：仅保留当前基线、最新验证数字、近 5 个里程碑与下一步，交付前**原地覆盖更新**（[scripts/check.py](../scripts/check.py) 守卫 `<= 6144` 字节）；旧记录归档至 [docs/archive/](archive/dev-log-history.md)，禁无限追加。

## 一、主干基线与入口索引

- **当前主线**：`#173` 单线程全异步微内核（[ADR 0003](decisions/0003-single-thread-async-event-driven-architecture.md)）+ 单轨完整沙箱 Shell（[ADR 0004](decisions/0004-single-mode-sandbox-shell.md)）+ SQLite 持久化回合轨迹与跨通道隐私隔离 Web 用量账本（`#192`）+ 透明主动值班闭环与 Web 值班工作台（`#195`）+ FTS5 文档+行两层融合检索 + 一键量化基准（`evals/system_bench.py`）。
- **核心文档**：[AGENTS.md](../AGENTS.md)（`<= 5 KB`）｜[non-goals.md](non-goals.md)（`<= 3 KB`）｜[architecture.md](architecture.md)（`<= 12 KB`）｜[ADR 目录](decisions/README.md)（[0001](decisions/0001-docker-sandbox-full-shell.md) / [0002](decisions/0002-channel-attachments-and-runtime-introspection.md) / [0003](decisions/0003-single-thread-async-event-driven-architecture.md) / [0004](decisions/0004-single-mode-sandbox-shell.md)）
- **历史归档**：[archive/dev-log-history.md](archive/dev-log-history.md)｜[archive/mvp-design-v1.md](archive/mvp-design-v1.md)｜[archive/dev-log-2026-11.md](archive/dev-log-2026-11.md)

## 二、最新验证与量化基线（`#195` 闭环）

| 维度 | 口径与规模 | 实测结果 |
| --- | --- | --- |
| 全量测试与门禁 | `pytest`（含 3 条真 Chrome CDP E2E）+ `coverage_report.py` + `check.py --static-only` | **`544 passed`**、语句覆盖率 **`92.26%`**（`18562/20119`）、静态门禁 **10/10 全绿**（5 树注释 0 缺失、4 树 0 `type: ignore`、0 新增源码抓取） |
| 主动值班离线评测 | `evals --mode proactive --offline`（18 题：9 主动召回 + 9 克制与安全） | 总通过率 **`100.0%`**（`18/18`，召回 `100%`、克制与防注入 `100%`） |
| 检索准确率与扩展消融 | 仓内 40 题 / `LoCoMo` 200 题 / `100~5000` 篇高干扰双语（`avg_df~19%`） | 仓内 `fts5` **`95.0%`**（负例 `100%`）；`LoCoMo` **`60.5%`**（Recall **`73.8%`**，MRR `0.690`，单跳/时序均 **`94%`**，较旧版 `+8.0pp`、较 `linear` **`+32.0pp`**）；5,000 篇 Top-5 **`100%`** vs `10%`（P95 **`450.6ms`** vs `825.8ms`，**1.83×**） |
| 异步微内核工程压测 | 流式/进程组取消 + `1/10/32` 并发 + Linux 只读 Docker 实机 | 流式取消 P95 **`0.37ms`**（0 脏写/0 SSE 泄漏）、进程组 P95 **`0.72ms`**（0 孤儿）；32 并发 **`112.7 turns/s`**（8.06×）、事件循环 P95 **`3.80ms`**、并发新增线程 **`0`**；实机容器常驻 **`41.0 MiB`**（`4 PIDs`） |
| KV 前缀冻结消融（实模） | `deepseek-chat` 8 轮、23 工具、首轮 `4,895` tok、`tool_calls=0` | 命中率 **`20.2% → 86.5%`**（热轮 T2–T8 **`96.2%`**），断档 `7 → 0`，未命中输入 **-82.8%**，估算费用 **-72.5%**，均值 TTFT **-108ms** |
| 实模多轮记忆（`v2-neutral`） | 仓内 16 场景 + 公开 `LoCoMo` / `LongMemEval` | 公开集基线 `LoCoMo conv-26` `80/100`、`LongMemEval_oracle` `63/70 (90.0%)`；`ca7fbd1` 重测 16 场景严格文件断言 `13/16`（语义 `16/16`，142 调用缓存命中 `77.3%`） |

## 三、近 5 个里程碑

1. **Web 透明值班工作台与 `#195` 闭环（PR 3）**：升级 `GET /api/watch`（兼容旧键并支持 `?date=YYYY-MM-DD`、结构化留痕日志、`feeds.json`/事件流子字段故障宽容与先脱敏后截断），新增受安全与鉴权边界保护的 `/api/watch/notes`、`/api/watch/feeds`、`/api/watch/inbox/resolve` 并广播 `watch_updated`；零依赖单文件前端升级亮/暗纸面风「值班与提醒」面板（日期切换、留痕高亮、事件流、RSS 增删、便签保存、待看一键消解、脏稿防覆写与全 DOM API 防 XSS），补齐后端单测与真 Chrome CDP E2E。
2. **后台三选一着落、状态留痕审计与主动行为评测（PR `#197`）**：在 `background_turn.py` / `watchman.py` / `watch_store.py` 落地受限 `schedule_checkback` / `retire_tentative_watch` / `resolve_inbox`、`后台变更留痕` 自动快照脱敏审计、复盘提示词升级与 `evals/proactive_eval.py` 18 题离线评测（100%）。
3. **定时到期嘱托、值班管理工具与便签指针注入（PR `#196`）**：支持 `WATCH.md` `(at: ...)` 到点提醒与 `(once)` 自动归档、`manage_watch` / `manage_notes` / `manage_feeds` 窄工具与 `notes.md` 轻量指针注入。
4. **Web 历史轨迹回放与「用量与轨迹」工作台（`#192` PR 2 + PR `#193`）**：SQLite `turn_traces` 同事务原子落盘、`GET /api/history` 单次批量挂接（零 N+1）、`GET /api/usage` 跨通道零硬编码隐私隔离与亮/暗纸面风用量账本。
5. **零依赖 FTS5 文档+行两层融合检索与一键量化基准（PR `#190` / `#191`）**：`LoCoMo Search` 升至 **`60.5%`**（Recall `73.8%`），5,000 篇 P95 降至 `450.6ms`（`1.83×`），沉淀论文风静态图表至 `docs/assets/`。

## 四、已知边界与下一步

- **边界**：纯词法 BM25 对零词面重合的语义改写与 4+ 跳推理仍有词面天花板（可经 `RetrieverProtocol` 外挂 Hybrid 插件）；`run_command` 绕过 `edit_file` 直写 `data/memory/` 待按需收口；历史轨迹回放依赖 `#193` 之后的新落盘回合。
- **下一步**：合入 `#195` PR 3 完成主动值班全链路收口；按需收口 `data/memory/` 写边界并复测 16 场景。
