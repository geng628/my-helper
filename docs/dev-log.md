# My Helper v2 当前状态卡（原地覆盖，硬上限 <= 6 KB）

> **维护契约**：仅保留当前基线、最新验证数字、近 5 个里程碑与下一步，交付前**原地覆盖更新**（[scripts/check.py](../scripts/check.py) 守卫 `<= 6144` 字节）；旧记录归档至 [docs/archive/](archive/dev-log-history.md)，禁无限追加。

## 一、主干基线与入口索引

- **当前主线**：单轨完整沙箱 Shell 减法重构（[ADR 0004](decisions/0004-single-mode-sandbox-shell.md)，淘汰 `host-readonly` 命令白名单与 `MY_HELPER_SANDBOX_SHELL` 双模开关）与 `#173` 单线程全异步事件驱动架构（[ADR 0003](decisions/0003-single-thread-async-event-driven-architecture.md)，Python 3.12+，`httpx`/`aiosqlite`/`starlette`/`uvicorn`，生产零 `threading`）。
- **核心文档**：[AGENTS.md](../AGENTS.md)（`<= 5 KB`）｜[non-goals.md](non-goals.md)（`<= 3 KB`）｜[architecture.md](architecture.md)（`<= 12 KB`）｜[ADR 目录](decisions/README.md)（[0001 沙箱与编辑](decisions/0001-docker-sandbox-full-shell.md)、[0002 附件与自省](decisions/0002-channel-attachments-and-runtime-introspection.md)、[0003 单线程全异步](decisions/0003-single-thread-async-event-driven-architecture.md)、[0004 单轨沙箱 Shell](decisions/0004-single-mode-sandbox-shell.md)）
- **历史归档**：[archive/dev-log-history.md](archive/dev-log-history.md)（截至 `#157` 全量详录与评测总账）｜[archive/mvp-design-v1.md](archive/mvp-design-v1.md)（早期设计稿）｜[archive/dev-log-2026-11.md](archive/dev-log-2026-11.md)（早期至 `#119`）

## 二、最新验证与评测基线

| 维度 | 阶段 / 基线 | 结果与口径 |
| --- | --- | --- |
| 一键体检 `scripts/check.py` | ADR 0004 单轨 Shell | **13/13 全项通过**：单测 `480 passed`（含真浏览器 E2E）、语句覆盖率 `91.80%`（`>= 90%`）、5 树注释 0 缺失、4 树 0 `type: ignore`、依赖白名单/隐私/怪字符/测试棘轮/0 断链/文档体积合规 |
| 整车与真浏览器 E2E | `#173` Phase 4B | 6 场全栈整车黑盒联调（[tests/test_whole_car_e2e.py](../tests/test_whole_car_e2e.py)）+ 真实无头 Chrome/Chromium CDP E2E（[tests/test_web_browser_e2e.py](../tests/test_web_browser_e2e.py)）全绿、0 控制台异常、0 残留进程 |
| 离线检索 `fts5_bm25` | `#173` Phase 4B | 仓内 40 题 `38/40 (95.0%)`（Recall/MRR `0.9483`，负例干净 `100%`）；公开 `LoCoMo Search` 200 题 `105/200 (52.5%)`（Recall `68.5%`） |
| 实模多轮记忆（`v2-neutral`） | `1b421d2` | 仓内 16 场景 `15/16 (93.8%)`（KV 升级后复测 `16/16`，命中 `93.39%`）；`LoCoMo conv-26` `80/100`；`LongMemEval_oracle` `63/70 (90.0%)` |

## 三、近 5 个里程碑

1. **单轨完整沙箱 Shell 减法重构（[ADR 0004](decisions/0004-single-mode-sandbox-shell.md)）**：彻底移除 `host-readonly` 宿主机只读命令白名单、`MY_HELPER_SANDBOX_SHELL` 双模开关与 `Plugin.adapt_tool` 脚手架（`plugins/tools/shell_tools.py` 从 `2214` 行净减至 `1020` 行），100% 保留 `SandboxProcessManager` 凭据/代理脱敏、POSIX 进程组回收、TOAST 卸载、实时 `ToolUpdate`、无人值守后台封锁与全部非 Shell 安全边界，实跑 `scripts/check.py` 13/13 全绿。
2. **`#173` 阶段 4B（整车联调与收口）**：修复 Web/Telegram 实机接缝（`TelegramChannel.from_app`、`reconfigure` 首探同步、`deliver_proactive` SQLite 先写后广播、后台任务去重广播、开机握手有界宽限防饿死与 `get_me` 未预期异常兜底、应用级 `AsyncProviderHttpClient` 池生命周期与跨事件循环自愈、内联 `favicon.ico`）；完成存量测试全异步迁移、6 场整车黑盒 E2E 与真实 Chromium CDP E2E。
3. **`#173` 阶段 4A（三通道事件总线插拔）**：落地 `WebChannel`（Starlette + Uvicorn 原生 SSE `/api/chat/stream` + `/api/events`）、`TelegramChannel`（长轮询 + 附件 + 主动镜像 + 热重载）与 `CLIChannel`，全面移除旧同步 HTTP/线程壳与冗余回调线束。
4. **`#173` 阶段 3（单线程微内核与后台服务）**：落地无锁 `EventBus`、`ChannelRegistry`、`SessionMailboxManager`、`aiosqlite` 异步存储、`AssistantRuntime` 以及纯异步 `SchedulerService` / `WatchmanService` / 后台沉淀与压缩任务。
5. **`#173` 阶段 1–2（全异步 AI 与 ReAct 沙箱）**：4 大模型翻译器迁移至 `AsyncProviderHttpClient`（`httpx` + DNS 钉死 `PinnedSSRFBackend`），Layer 2 `iter_react`、`ToolPipeline` 与 `async_bg_runner` 切换至原生 `asyncio` 子进程、实时 `ToolUpdate` 进度流与 `Task.cancel()` 毫秒级取消。

## 四、已知边界与下一步

- **边界**：整车与浏览器 E2E 基于本机回环 mock OpenAI/Telegram API 验真（不消耗外部真实配额）；真实只读 Docker 容器验证由 CI `docker-sandbox` 独立执行；浏览器 E2E 需本机 Chrome/Chromium（缺失且非 `CI`/`MY_HELPER_REQUIRE_BROWSER_E2E=1` 时自动跳过）；`scripts/coverage_report.py` 开发态覆盖率脚本保留 `threading.settrace` 以统计 `asyncio.to_thread` 回退路径。
- **下一步**：完成单轨沙箱 Shell 独立实证 Review 与 CI `docker-sandbox` 实容器验收并合入 `main`，持续推进多通道与多模态能力演进。
