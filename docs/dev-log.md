# My Helper v2 当前状态卡（原地覆盖，硬上限 <= 6 KB）

> **维护契约**：仅保留当前基线、最新验证数字、近 5 个里程碑与下一步，交付前**原地覆盖更新**（[scripts/check.py](../scripts/check.py) 守卫 `<= 6144` 字节）；旧记录归档至 [docs/archive/](archive/dev-log-history.md)，禁无限追加。

## 一、主干基线与入口索引

- **当前主线**：[使用与架构入口](../README.md)（#247）。异步事件循环与会话队列（[ADR 0003](decisions/0003-single-thread-async-event-driven-architecture.md)）、容器沙箱（[ADR 0004](decisions/0004-single-mode-sandbox-shell.md)）、回合轨迹与用量账本（#192）、主动值班（#195）、Web 工作台（[ADR 0005](decisions/0005-zero-build-modular-web-ui.md)）、明确遗忘过滤（[forgetting.md](forgetting.md)）。
- **核心文档**：[AGENTS.md](../AGENTS.md)（`<= 5 KB`）｜[non-goals.md](non-goals.md)（`<= 3 KB`）｜[architecture.md](architecture.md)（`<= 12 KB`）｜[ADR 目录](decisions/README.md)（[0001](decisions/0001-docker-sandbox-full-shell.md)–[0006](decisions/0006-feishu-long-connection-channel.md)）
- **历史归档**：[archive/dev-log-history.md](archive/dev-log-history.md)｜[archive/mvp-design-v1.md](archive/mvp-design-v1.md)｜[archive/dev-log-2026-11.md](archive/dev-log-2026-11.md)

## 二、最新验证与量化基线

| 维度 | 口径与规模 | 实测结果 |
| --- | --- | --- |
| 全量测试与门禁 | GitHub Actions `verify`（含 4 条 Playwright E2E）+ 本地 `scripts/check.py` | CI **`803 passed, 1 skipped`**、本机无浏览器 **`799 passed, 5 skipped`**、语句覆盖率 **`91.64%`**（门禁 `>= 85%`）、体检 **13/13 全绿**（4 树注释 0 缺失、0 `type: ignore`、棘轮 `7`、0 断链） |
| Harness 护栏离线评测 | `evals --mode harness --offline --fail-under 1.0`（4 类×4 题 = 16 场景） | 总通过率 **`100.0%`**（`16/16`：防注入/SSRF、权限/Inode 隔离、折叠/降级/KV 冻结、自愈/取消/脱敏各 `4/4`） |
| 主动值班离线评测 | `evals --mode proactive --offline`（18 题：9 主动召回 + 9 克制与安全） | 总通过率 **`100.0%`**（`18/18`，召回 `100%`、克制与防注入 `100%`） |
| 检索准确率与扩展消融 | 仓内 40 题 / `LoCoMo` 200 题 / `100~5000` 篇高干扰双语（`avg_df~19%`） | 仓内 `fts5` **`95.0%`**（负例 `100%`）；`LoCoMo` **`60.5%`**（Recall **`73.8%`**，MRR `0.690`，单跳/时序 **`94%`**，较 `linear` **`+32.0pp`**）；5,000 篇 Top-5 **`100%`** vs `10%`（P95 **`450.6ms`**，**1.83×**） |
| 异步微内核工程压测 | 流式/进程组取消 + `1/10/32` 并发 + Linux 只读 Docker 实机 | 流式取消 P95 **`0.37ms`**（0 脏写/0 SSE 泄漏）、进程组 P95 **`0.72ms`**（0 孤儿）；32 并发 **`112.7 turns/s`**（8.06×）、事件循环 P95 **`3.80ms`**、新增线程 **`0`**；实机容器 **`41.0 MiB`**（`4 PIDs`） |
| KV 前缀冻结消融（实模） | `deepseek-chat` 8 轮、23 工具、首轮 `4,895` tok、`tool_calls=0` | 命中率 **`20.2% → 86.5%`**（热轮 T2–T8 **`96.2%`**），断档 `7 → 0`，未命中输入 **-82.8%**，费用 **-72.5%**，均值 TTFT **-108ms** |
| [历史实模记忆](benchmarks.md)（`v2-neutral`） | 仓内 16 场景 + 公开 `LoCoMo` / `LongMemEval` | `LoCoMo conv-26` `80/100`、`LongMemEval_oracle` `63/70 (90.0%)`；`ca7fbd1` 16 场景严格文件断言 `13/16`（语义 `16/16`，缓存命中 `77.3%`） |

## 三、近 5 个里程碑

1. **拆分 `watch_store.py` 纯文档辅助至 `watch_docs.py`（#251）**
   - 将 `WATCH.md`、`notes.md`、`inbox.md` 与 `feeds.json` 的无 I/O 解析、消毒、行选择、到期筛选与格式化逻辑迁出至 [watch_docs.py](../personal_assistant/assistant/watch_docs.py)（964 行），[watch_store.py](../personal_assistant/assistant/watch_store.py) 保留磁盘原子写与公共接口并收敛至 1,024 行。
2. **按职责拆分 `app.py` 为 `turn_trace` / `model_ops` / `turn_pipeline`（#250 / #253）**
   - 迁出回合轨迹构造（[turn_trace.py](../personal_assistant/assistant/turn_trace.py)）、模型配置与热重载（[model_ops.py](../personal_assistant/assistant/model_ops.py)）和回合流水线（[turn_pipeline.py](../personal_assistant/assistant/turn_pipeline.py)），[app.py](../personal_assistant/assistant/app.py) 收敛至 1,391 行，公共签名与分层边界不变。
3. **[明确遗忘与普通取消分离及读取层过滤](forgetting.md)（#239 / #240）**
   - 普通取消保留追溯历史；明确遗忘要求唯一完整事实与原话校验，指纹落入独立规则文件并在记忆、检索、审计、历史与摘要读取路径统一遮盖，不改变原始聊天分页。
4. **[离线重评与自动回归](offline-rescore.md)（#242 / #243）**
   - 公开历史按原日导入，LongMemEval 分题型判答案，工具另记；留出集去重并按组配对校正多重比较。
5. **[QQ 邮箱重要未读提醒](qqmail.md)与[Gmail 只读提醒](gmail.md)（#235 / #223）**
   - 独立只读邮件巡检仅发往绑定私聊，邮件正文不进入模型；支持去重、失败重试与授权验证。

## 四、已知边界与下一步

- **边界**：纯词法 BM25 对零词面重合改写与 4+ 跳推理仍有词面天花板（可经 `RetrieverProtocol` 外挂 Hybrid 插件）；明确遗忘作用于助手受控读取层而非物理擦除，按有边界完整原句匹配；`run_command` 绕过 `edit_file` 直写 `data/memory/` 待按需收口；`install.ps1` 待真实 Windows 环境实机验证。
- **下一步**：继续推进大文件模块化拆分（通道层等）与核心记忆视图；长期日常试用收集真实痛点。
