# My Helper v2 当前状态卡（原地覆盖，硬上限 <= 6 KB）

> **维护契约**：仅保留当前基线、最新验证数字、近 5 个里程碑与下一步，交付前**原地覆盖更新**（[scripts/check.py](../scripts/check.py) 守卫 `<= 6144` 字节）；旧记录归档至 [docs/archive/](archive/dev-log-history.md)，禁无限追加。

## 一、主干基线与入口索引

- **当前主线**：`#173` 单线程全异步微内核（[ADR 0003](decisions/0003-single-thread-async-event-driven-architecture.md)）+ 单轨完整沙箱 Shell（[ADR 0004](decisions/0004-single-mode-sandbox-shell.md)）+ 回合轨迹与用量账本（`#192`）+ 主动值班工作台（`#195`）+ 现代复古档案风 UI（`#209`）+ `web.py` 后端拆分 + 零构建原生模块化前端与 Playwright/ESM 测试体系（[ADR 0005](decisions/0005-zero-build-modular-web-ui.md)）。
- **核心文档**：[AGENTS.md](../AGENTS.md)（`<= 5 KB`）｜[non-goals.md](non-goals.md)（`<= 3 KB`）｜[architecture.md](architecture.md)（`<= 12 KB`）｜[ADR 目录](decisions/README.md)（[0001](decisions/0001-docker-sandbox-full-shell.md) / [0002](decisions/0002-channel-attachments-and-runtime-introspection.md) / [0003](decisions/0003-single-thread-async-event-driven-architecture.md) / [0004](decisions/0004-single-mode-sandbox-shell.md) / [0005](decisions/0005-zero-build-modular-web-ui.md)）
- **历史归档**：[archive/dev-log-history.md](archive/dev-log-history.md)｜[archive/mvp-design-v1.md](archive/mvp-design-v1.md)｜[archive/dev-log-2026-11.md](archive/dev-log-2026-11.md)

## 二、最新验证与量化基线

| 维度 | 口径与规模 | 实测结果 |
| --- | --- | --- |
| 全量测试与门禁 | 单遍 `pytest-cov`（含 4 条 Playwright E2E + Node ESM 单测）+ `check.py` | **`579 passed`**、语句覆盖率 **`92.23%`**（门禁 `>= 85%`）、静态门禁 **10/10 全绿**（4 树注释 0 缺失、0 `type: ignore`、棘轮 `7`、0 断链） |
| Harness 护栏离线评测 | `evals --mode harness --offline --fail-under 1.0`（4 类×4 题 = 16 场景） | 总通过率 **`100.0%`**（`16/16`：防注入/SSRF、权限/Inode 隔离、折叠/降级/KV 冻结、自愈/取消/脱敏各 `4/4`） |
| 主动值班离线评测 | `evals --mode proactive --offline`（18 题：9 主动召回 + 9 克制与安全） | 总通过率 **`100.0%`**（`18/18`，召回 `100%`、克制与防注入 `100%`） |
| 检索准确率与扩展消融 | 仓内 40 题 / `LoCoMo` 200 题 / `100~5000` 篇高干扰双语（`avg_df~19%`） | 仓内 `fts5` **`95.0%`**（负例 `100%`）；`LoCoMo` **`60.5%`**（Recall **`73.8%`**，MRR `0.690`，单跳/时序 **`94%`**，较 `linear` **`+32.0pp`**）；5,000 篇 Top-5 **`100%`** vs `10%`（P95 **`450.6ms`**，**1.83×**） |
| 异步微内核工程压测 | 流式/进程组取消 + `1/10/32` 并发 + Linux 只读 Docker 实机 | 流式取消 P95 **`0.37ms`**（0 脏写/0 SSE 泄漏）、进程组 P95 **`0.72ms`**（0 孤儿）；32 并发 **`112.7 turns/s`**（8.06×）、事件循环 P95 **`3.80ms`**、新增线程 **`0`**；实机容器 **`41.0 MiB`**（`4 PIDs`） |
| KV 前缀冻结消融（实模） | `deepseek-chat` 8 轮、23 工具、首轮 `4,895` tok、`tool_calls=0` | 命中率 **`20.2% → 86.5%`**（热轮 T2–T8 **`96.2%`**），断档 `7 → 0`，未命中输入 **-82.8%**，费用 **-72.5%**，均值 TTFT **-108ms** |
| 实模多轮记忆（`v2-neutral`） | 仓内 16 场景 + 公开 `LoCoMo` / `LongMemEval` | `LoCoMo conv-26` `80/100`、`LongMemEval_oracle` `63/70 (90.0%)`；`ca7fbd1` 16 场景严格文件断言 `13/16`（语义 `16/16`，缓存命中 `77.3%`） |

## 三、近 5 个里程碑

1. **离线确定性 Harness 护栏与上下文韧性评测（`evals --mode harness --offline`）**：
   - 新增 [evals/harness_eval.py](../evals/harness_eval.py)（`<= 420` 行）驱动真实生产运行态验证 4 类 16 场景（`16/16 = 100.0%`）：防注入/DNS 钉死防 SSRF/跨源剥鉴权头/后台工具剥离、`blocks_exec_in_turn`/Inode 软硬链守卫/NFKC 防穿越/`tools.local.json` 保留键拦截、超水位折叠/压缩 `raw#` 降级/前缀冻结/并发保序、错误自愈/流式取消零孤儿/重复熔断/`0600` 脱敏，并接入 `check.py` 门禁。
2. **启动期本地插件叠加（`tools.local.json`）与工具执行/后台隔离元数据**：
   - `ToolMetadata` 新增 `blocks_exec_in_turn` 与 `allow_in_background`（同轮阻断本地命令操控、后台剥离禁后台工具）；`ToolsConfig.load` 启动期单次叠加 `tools.local.json`（拒绝软链、越界与保留键覆盖），`check.py` 拦截跟踪态私有插件配置。
3. **时钟注入接缝、值班工厂与测试深度瘦身（`tests/` 净减 `3,501` 行）**：
   - `AssistantApp`/`build_app` 贯通 `now_fn` 并新增 `WatchmanEngine.for_app`，清零时间补丁；拆分 [tests/_fakes_llm.py](../tests/_fakes_llm.py) / [tests/_fakes_telegram.py](../tests/_fakes_telegram.py) 与 [tests/_harness.py](../tests/_harness.py)。
4. **零构建原生模块化 Web UI 与 Playwright / Node ESM 重构（[ADR 0005](decisions/0005-zero-build-modular-web-ui.md)）**：
   - 拆分为 [scripts/web_ui/](../scripts/web_ui/)（1 HTML + 9 CSS + 18 无环 ESM，0 CDN）与受限 `/static/*`；Playwright 4 旅程与 [test_web_ui_modules.py](../tests/test_web_ui_modules.py) 替换手写 CDP。
5. **测试共享底座与单遍 `pytest-cov` 提速（净减 >1,200 行，`172.4s → 73.6s`）**：切单遍 `pytest-cov`（`>= 85%`），沉淀共享 [tests/_fakes.py](../tests/_fakes.py) 与 [tests/_harness.py](../tests/_harness.py)。

## 四、已知边界与下一步

- **边界**：纯词法 BM25 对零词面重合改写与 4+ 跳推理仍有词面天花板（可经 `RetrieverProtocol` 外挂 Hybrid 插件）；`run_command` 绕过 `edit_file` 直写 `data/memory/` 待按需收口；自定义藏书票存 `localStorage` 不跨设备同步；`install.ps1` 待在真实 Windows 环境实机验证。
- **下一步**：长期日常试用收集真实痛点；按需推进会话管理、识图或轻量只读调研能力。
