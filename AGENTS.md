# My Helper v2 协作约定（硬上限 <= 5 KB）

先读本文件、[非目标清单](docs/non-goals.md)、[ADR](docs/decisions/README.md)、[architecture.md](docs/architecture.md) 与当前状态卡 [dev-log.md](docs/dev-log.md)。

## 一、架构与安全红线

1. **精简异步依赖（[ADR 0003](docs/decisions/0003-single-thread-async-event-driven-architecture.md)）**：按需引入精简异步基座（`httpx`/`aiosqlite`/`starlette`/`uvicorn`，测试 `pytest`/`pytest-asyncio`），不预埋无用功能，拒重型框架与中间件集群，受 `scripts/check.py` 白名单锁死。
2. **底座+三层漏斗+插件隔离**（[架构守卫](tests/test_architecture.py)）：
   - `personal_assistant/`：`shared/`（零向上依赖，供 `assistant/`/`plugins/`，`ai/`/`agent/` 禁导）；单向漏斗 `ai/`（`protocol`←`registry`←`providers`+`cache`）←`agent/`（ReAct/`Tool`/零业务 `Plugin`）←`assistant/`。
   - L2/L3 禁渗 OpenAI 方言（消费 `Context`/`Message`/`ToolSchema`/`ModelInvoker`）；`evals/` 零反向依赖且不导 `assistant.cli`。
   - `plugins/` 禁导 `personal_assistant.assistant.*`（仅 `fts5_retriever.py` 白名单放行 `memory`/`memory_lifecycle`）；工具入 [plugins/tools/](plugins/tools/)，其余写 `plugins/*.py`。
3. **安全与隐私**：
   - `write_root=data/workspace`、APFS Unicode/Inode 隔离、凭据 `0600` 存 `data/config/`、DNS Pinning 防 SSRF、同轮联网锁 `save_rule`；禁 LLM 写 `plugins/`/`personal_assistant/`。
   - Shell 见 [ADR 0001](docs/decisions/0001-docker-sandbox-full-shell.md)（宿主 `host-readonly`，Docker `MY_HELPER_SANDBOX_SHELL=1` 启 `SandboxProcessManager`+`edit_file`）；附件/自省见 [ADR 0002](docs/decisions/0002-channel-attachments-and-runtime-introspection.md)。
   - 禁提交 `.env`/`data/`/`evals/public/`；禁改父目录旧仓库。

## 二、研发纪律与测试验真

1. **对齐意图 & 搜全状态入口**：
   - 遇异常/新需求，先复现留原始报错并查文档/`git blame` 区分真 Bug 与有意设计，汇报「现象→根因与边界→最小方案」经确认再改生产代码。
   - 改状态/生命周期前，先搜全读写入口防旁路。
2. **TDD 与防“假绿”验真**：
   - 先红后绿（修前必败）；禁假桩、删弱断言或盲目 `sleep`/加超时/重跑遮掩根因。
   - 新增测试/断言/检查脚本须故意改坏一行验红；并发/偶发/长耗时优先确定性单测或差分测试。
   - 报“全绿”须坦白兜住的错与未覆盖盲区；收尾自检“新增同类后端/模块会否逼出到处特判”。
3. **减法、Why 注释与类型守卫**：
   - 单轨重构改齐调用方与测试；禁兼容壳/双轨 API/死代码/跨文件重复/魔法字符串猜错或状态（命中即 `Blocker`）。
   - 5 树（`personal_assistant`/`plugins`/`scripts`/`tests`/`evals`）`class`/`def`/`async def`（含嵌套、装饰器上）紧贴中文 `#` 注释；4 非测试树 `0` `# type: ignore`。
   - 注释、PR 与文档只写反推不出的 Why（选型、否决方案、历史坑），不复述代码。
4. **自检门禁**：快速 `uv run python scripts/check.py --quick`；PR 前全绿 `uv run python scripts/check.py`（pytest、覆盖率`>=90%`、`fts5_bm25>=90%`、依赖卫生、注释/类型、配置/CI、隐私/怪字符/测试卫生棘轮、0 断链、文档体积、`git diff --check`）。

## 三、评测、Review 与 GitHub 交付

1. **评测诚实**：涉检索/记忆/提示词/上下文/模型，留基线与同口径对比（绑 SHA），不挑拣不删失败题，走 `uv run python -m evals`。
2. **分支与 Rebase（禁裸推 `main`）**：
   - `gh auth status` 认 `geng628` → Issue（`.github/ISSUE_TEMPLATE/`）→ 从 `main` 切 `feat|fix|refactor|chore|docs|test/issue-<N>-<slug>` → 原子提交（提交/交付前贴 `git diff --stat`）。
   - `GIT_SSH_COMMAND="ssh -o BatchMode=yes" git push -u origin <branch>` → PR（`.github/PULL_REQUEST_TEMPLATE.md`，`Closes #<N>`）→ CI（`verify`+`docker-sandbox`）全绿且 Owner 确认后 `gh pr merge --rebase`（保 `git bisect`）。
3. **并行与三层实证 Review**：
   - 零交集任务最多 2–3 路 worktree 并行，核心串行；并行不抢写 [dev-log.md](docs/dev-log.md)，合入前按序原地更新。
   - **L1** `scripts/check.py` + CI；
   - **L2** 独立只读 Reviewer 审 `git diff main...HEAD`，减法拦截且禁泛泛好评（挑 2–3 处最可疑逻辑构造输入实跑取证）；
   - **L3** Owner 终审合并。
4. **单源状态卡与三句收口**：
   - 本文件 `<= 5 KB`（5120 B）、[dev-log.md](docs/dev-log.md) `<= 6 KB`（6144 B）、[architecture.md](docs/architecture.md) `<= 12 KB`（12288 B）、[non-goals.md](docs/non-goals.md) `<= 3 KB`（3072 B），交付前原地更新状态卡，旧历史归档 `docs/archive/`。
   - 独立任务/PR 完成后，主动用 ≤3 句大白话讲清：① 什么边界会出事 ② 靠哪条核心规则兜底 ③ 为何不能更简单一刀切。
