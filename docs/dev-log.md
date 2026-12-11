# My Helper v2 当前状态卡（原地覆盖，硬上限 <= 6 KB）

> **维护契约**：仅保留当前基线、最新验证数字、近 5 个里程碑与下一步，交付前**原地覆盖更新**（[scripts/check.py](../scripts/check.py) 守卫 `<= 6144` 字节）；旧记录归档至 [docs/archive/](archive/dev-log-history.md)，禁无限追加。

## 一、主干基线与入口索引

- **当前主线**：`#173` 单线程全异步微内核（[ADR 0003](decisions/0003-single-thread-async-event-driven-architecture.md)）+ 单轨完整沙箱 Shell（[ADR 0004](decisions/0004-single-mode-sandbox-shell.md)）+ 回合轨迹与用量账本（`#192`）+ 主动值班工作台（`#195`）+ 现代复古档案风 UI（`#209`）+ `web.py` 后端拆分 + 零构建原生模块化前端与 Playwright/ESM 测试体系（[ADR 0005](decisions/0005-zero-build-modular-web-ui.md)）。
- **核心文档**：[AGENTS.md](../AGENTS.md)（`<= 5 KB`）｜[non-goals.md](non-goals.md)（`<= 3 KB`）｜[architecture.md](architecture.md)（`<= 12 KB`）｜[ADR 目录](decisions/README.md)（[0001](decisions/0001-docker-sandbox-full-shell.md) / [0002](decisions/0002-channel-attachments-and-runtime-introspection.md) / [0003](decisions/0003-single-thread-async-event-driven-architecture.md) / [0004](decisions/0004-single-mode-sandbox-shell.md) / [0005](decisions/0005-zero-build-modular-web-ui.md)）
- **历史归档**：[archive/dev-log-history.md](archive/dev-log-history.md)｜[archive/mvp-design-v1.md](archive/mvp-design-v1.md)｜[archive/dev-log-2026-11.md](archive/dev-log-2026-11.md)

## 二、最新验证与量化基线

| 维度 | 口径与规模 | 实测结果 |
| --- | --- | --- |
| 全量测试与门禁 | 单遍 `pytest-cov`（含 4 条 Playwright 真浏览器 E2E + Node 原生 ESM 单测）+ `check.py --static-only` | **`570 passed`**（含 `test_system_bench` 核心项；本机 `73.6s → 59.95s`）、语句覆盖率 **`92.15%`**（门禁 `>= 85%`）、静态门禁 **10/10 全绿**（4 树注释 0 缺失、0 `type: ignore`、源码抓取棘轮 `19 → 11`、0 断链） |
| 主动值班离线评测 | `evals --mode proactive --offline`（18 题：9 主动召回 + 9 克制与安全） | 总通过率 **`100.0%`**（`18/18`，召回 `100%`、克制与防注入 `100%`） |
| 检索准确率与扩展消融 | 仓内 40 题 / `LoCoMo` 200 题 / `100~5000` 篇高干扰双语（`avg_df~19%`） | 仓内 `fts5` **`95.0%`**（负例 `100%`）；`LoCoMo` **`60.5%`**（Recall **`73.8%`**，MRR `0.690`，单跳/时序均 **`94%`**，较 `linear` **`+32.0pp`**）；5,000 篇 Top-5 **`100%`** vs `10%`（P95 **`450.6ms`**，**1.83×**） |
| 异步微内核工程压测 | 流式/进程组取消 + `1/10/32` 并发 + Linux 只读 Docker 实机 | 流式取消 P95 **`0.37ms`**（0 脏写/0 SSE 泄漏）、进程组 P95 **`0.72ms`**（0 孤儿）；32 并发 **`112.7 turns/s`**（8.06×）、事件循环 P95 **`3.80ms`**、新增线程 **`0`**；实机容器 **`41.0 MiB`**（`4 PIDs`） |
| KV 前缀冻结消融（实模） | `deepseek-chat` 8 轮、23 工具、首轮 `4,895` tok、`tool_calls=0` | 命中率 **`20.2% → 86.5%`**（热轮 T2–T8 **`96.2%`**），断档 `7 → 0`，未命中输入 **-82.8%**，费用 **-72.5%**，均值 TTFT **-108ms** |
| 实模多轮记忆（`v2-neutral`） | 仓内 16 场景 + 公开 `LoCoMo` / `LongMemEval` | `LoCoMo conv-26` `80/100`、`LongMemEval_oracle` `63/70 (90.0%)`；`ca7fbd1` 16 场景严格文件断言 `13/16`（语义 `16/16`，缓存命中 `77.3%`） |

## 三、近 5 个里程碑

1. **零构建原生模块化 Web UI 与 Playwright / Node ESM 测试重构（[ADR 0005](decisions/0005-zero-build-modular-web-ui.md)）**：
   - 将 9,679 行 `scripts/web_ui.html` 拆为 [scripts/web_ui/](../scripts/web_ui/)（1 HTML + 9 CSS + 18 无环 ES Modules，全量 `<= 466` 行、0 循环、0 外链 CDN）并删旧单体；后端新增受限只读 `/static/*`（仅放行 `css/*.css`、`js/*.js`，双层拒穿越与 `O_NOFOLLOW` 拒软链）。
   - dev 组引入 `playwright`（运行期 4 依赖与 Docker `--no-dev` 不变），以 459 行 Playwright 4 大旅程替换 3,362 行手写 CDP E2E，以 Node 原生 ESM（[test_web_ui_modules.py](../tests/test_web_ui_modules.py)）替换 536 行 `vm` 假 DOM 与前端正则抓取，前端源码抓取棘轮归零（`19 → 11`），测试提速至 `59.95s`。
2. **测试套件瘦身、共享底座与单遍 `pytest-cov` 提速（净减 >1,200 行，`172.4s → 73.6s`）**：
   - 切单遍 `pytest-cov`（`>= 85%`），沉淀共享 [tests/_fakes.py](../tests/_fakes.py) 与 [tests/_harness.py](../tests/_harness.py)，清理历史冗余与竞态阻塞。
3. **`WebChannel` 零行为变更模块化拆分（11 个职责内聚模块，均 `<= 473` 行）**：
   - 将 3,621 行单体 `channels/web.py` 按无环 DAG 拆分为安全边界、隐私脱敏、SSE、Telegram、值班、对话/文件/管理路由与精简门面 `web.py`。
4. **跨平台一行启动脚本与 README 翻新**：新增严格 POSIX `install.sh` 与纯 ASCII `install.ps1`（自动校验 Docker/端口避让/自动登录 + 10 条测试），翻新 [README.md](../README.md)。
5. **现代复古档案风 UI 丝滑度升级与两项值班后端修复（`#209`）**：落地 6 套档案配色、默认无衬线体、自定义藏书票、rAF 流式合批与长会话虚拟化；修复否定语境日志误报红与纯网页端热重载值班策略。

## 四、已知边界与下一步

- **边界**：纯词法 BM25 对零词面重合改写与 4+ 跳推理仍有词面天花板（可经 `RetrieverProtocol` 外挂 Hybrid 插件）；`run_command` 绕过 `edit_file` 直写 `data/memory/` 待按需收口；自定义藏书票存浏览器 `localStorage` 不跨设备同步；`install.ps1` 尚需在真实 Windows PowerShell 环境做端到端实机验证。
- **下一步**：长期日常试用收集真实痛点；按需推进会话管理、识图或轻量只读调研能力。
