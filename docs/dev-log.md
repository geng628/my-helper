# My Helper v2 当前状态卡（原地覆盖，硬上限 <= 6 KB）

> **维护契约**：仅保留当前基线、最新验证数字、近 5 个里程碑与下一步，交付前**原地覆盖更新**（[scripts/check.py](../scripts/check.py) 守卫 `<= 6144` 字节）；旧记录归档至 [docs/archive/](archive/dev-log-history.md)，禁无限追加。

## 一、主干基线与入口索引

- **主干**：`main @ 4b8fb23`（Python 3.12+；遵循 [ADR 0003](decisions/0003-single-thread-async-event-driven-architecture.md) 精简成熟异步基座策略；`shared/` + `ai ← agent ← assistant`；`main` 受 `verify` + `docker-sandbox` 保护）。
- **核心文档**：[AGENTS.md](../AGENTS.md)（`<= 5 KB`）｜[non-goals.md](non-goals.md)（`<= 3 KB`）｜[architecture.md](architecture.md)（`<= 12 KB`）｜[ADR 目录](decisions/README.md)（[0001 沙箱 Shell](decisions/0001-docker-sandbox-full-shell.md)、[0002 附件与自省](decisions/0002-channel-attachments-and-runtime-introspection.md)、[0003 单线程全异步事件驱动](decisions/0003-single-thread-async-event-driven-architecture.md)）
- **历史归档**：[archive/dev-log-history.md](archive/dev-log-history.md)（截至 `#157` 全量详录与评测总账）｜[archive/mvp-design-v1.md](archive/mvp-design-v1.md)（早期设计稿）｜[archive/dev-log-2026-11.md](archive/dev-log-2026-11.md)（早期至 `#119`）

## 二、最新验证与评测基线

| 维度 | 基线 SHA | 结果与口径 |
| --- | --- | --- |
| 一键体检 `scripts/check.py` | `4b8fb23` | 全项通过：单测 `420 passed`、覆盖率门禁 `>= 90%`、5 树注释 0 缺失、4 树 0 `type: ignore`、YAML/bash/Compose 合法、隐私/怪字符/测试棘轮/0 断链/文档体积合规 |
| 离线检索 `fts5_bm25` | `4b8fb23` | 仓内 40 题 `38/40 (95.0%)`（Recall/MRR `0.9483`，负例干净 `100%`）；公开 `LoCoMo Search` 200 题 `105/200 (52.5%)`（Recall `68.5%`） |
| 实模多轮记忆（`v2-neutral`） | `1b421d2` | 仓内 16 场景 `15/16 (93.8%)`（KV 升级后复测 `16/16`，命中 `93.39%`）；`LoCoMo conv-26` `80/100`；`LongMemEval_oracle` `63/70 (90.0%)` |

## 三、近 5 个里程碑

1. **`#173` 阶段 0（本分支 `feat/phase0-async-event-foundation`）**：落地 [ADR 0003](decisions/0003-single-thread-async-event-driven-architecture.md) 确立单线程 `asyncio` + 100% 事件驱动微内核路线并摘除零第三方运行依赖死规矩；引入精简纯 Python 异步基座（`httpx`/`aiosqlite`/`starlette`/`uvicorn` + `pytest-asyncio`），更新 `Dockerfile` 与 `docker-publish.yml`，并在 `scripts/check.py` 上线依赖卫生白名单/禁用框架/防偷渡门禁。
2. **`#171`（`4b8fb23`，Issue `#167`）**：安全与运行时系统加固——阻断无人值守后台回合执行 Shell/写值班配置与跨源密钥转发，修复 Watch 管道挂死、探针进程组竞态与沙箱泄漏，补强宿主机只读过滤、`find .env.*` 剪枝、IDNA 标点与短 IPv4/流读上限。
3. **`#170`（`de121ed`，Issue `#163`）**：修复启动瞬断永久停机不重连、网页定时提醒不触发、SQLite 写失败事务泄漏、附件硬链接 TOCTOU 绕过、调度投递后落盘异常与停机重连竞态。
4. **`#162`（`17ad686`，Issue `#161`）**：在 [scripts/check.py](../scripts/check.py) 上线开源隐私防泄漏、隐形怪字符与孤儿/防源码抓取测试棘轮门禁；归档旧设计稿，将 [architecture.md](architecture.md) 精简至 `<= 12 KB` 并落地 [non-goals.md](non-goals.md)。
5. **`#160`（`18ad9c5`，Issue `#159`）**：融合 4 条协作与验真规范至 [AGENTS.md](../AGENTS.md)，归档 133 KB 历史至 [archive/dev-log-history.md](archive/dev-log-history.md)，转为 `<= 6 KB` 原地状态卡并落地文档体积门禁。

## 四、已知边界与下一步

- **边界**：阶段 0 仅完成架构定调与精简异步依赖栈接入，现有运行态代码尚未切换至单线程 `asyncio`；Layer 1 暂以纯文本路径消费附件；网页侧栏默认展示非 `telegram:` 会话。
- **下一步（Issue `#173` 阶段 1–4）**：阶段 1（Layer 1 `httpx` 全异步 4 厂商与 DNS 钉死 SSRF）→ 阶段 2（Layer 2 纯异步 ReAct 与原生 `asyncio` 子进程沙箱）→ 阶段 3（单线程 `EventBus` + `ChannelRegistry` + `aiosqlite` + 异步定时/值班）→ 阶段 4（`WebChannel`/`TelegramChannel`/`CLIChannel` 插拔 + 整车联合测试与 Playwright 浏览器端到端验真）。
