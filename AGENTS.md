# My Helper v2 协作约定（跨会话交接必读）

动手改代码前先读本文件、[docs/decisions/](docs/decisions/README.md)、[docs/architecture.md](docs/architecture.md) 与 [docs/dev-log.md](docs/dev-log.md)。

## 一、不可逾越的架构与安全红线

1. **零第三方运行依赖**：生产代码仅用 Python 3.12+ 标准库；`pytest` 仅作开发测试依赖。
2. **共享底座 + 三层漏斗 + 插件隔离**（全部由 [tests/test_architecture.py](tests/test_architecture.py) 机器守卫）：
   - `personal_assistant/` 仅保留四子包：`shared/`（零向上依赖底座，供 `assistant/` 与 `plugins/` 复用，`ai/` 与 `agent/` 禁导 `shared/`）与单向漏斗 `ai/`（Layer 1：Pi ch04 `protocol` ← `registry` ← `providers` + `cache`） ← `agent/`（Layer 2：通用 ReAct、`Tool` 与零业务字段 `Plugin` 主板） ← `assistant/`（Layer 3：业务层）。
   - Layer 2/3 **禁渗入 OpenAI 方言**（统一消费 `Context`/`Message`/`ToolSchema`/`ModelInvoker`）；顶层 `evals/` 绝不被 `personal_assistant/` 或 `plugins/` 反向依赖，也不导入 `assistant.cli`。
   - 通用 `plugins/` 零依赖 `personal_assistant.assistant.*`（仅 `plugins/fts5_retriever.py` 白名单放行 `memory` 与 `memory_lifecycle`）；新工具优先写进 [plugins/tools/](plugins/tools/)，新检索/编译/协议/观测写为 `plugins/*.py` 独立插件。
3. **纵深安全与隐私边界**：
   - `write_root = data/workspace`、APFS Unicode/Inode 隔离、敏感凭据 `0600` 落盘于 `data/config/`、DNS Pinning 防 SSRF 与同轮联网后锁死 `save_rule`；**严禁**开放 LLM 写入 `plugins/` 或 `personal_assistant/`。
   - Shell 执行双模式详见 [ADR 0001](docs/decisions/0001-docker-sandbox-full-shell.md)：宿主机默认 `host-readonly` 只读白名单，Docker 只读容器通过 `MY_HELPER_SANDBOX_SHELL=1` 启用完整 `SandboxProcessManager` + `edit_file`；附件收发与脱敏自省详见 [ADR 0002](docs/decisions/0002-channel-attachments-and-runtime-introspection.md)。
   - 严禁提交 `.env`、`data/`、`evals/public/`；严禁修改父目录中的旧版仓库。

## 二、编码、TDD 与减法纪律

1. **TDD（Red → Green → Refactor）**：先写失败测试确认红灯，再做最小实现跑绿灯，最后收敛清理。
2. **零向后兼容垫片与零孤儿代码**：重构直接单轨修改所有业务调用方与测试；严禁保留兼容壳/双轨 API/死字段，严禁跨层重复实现或用魔法字符串/子串猜错误与状态。
3. **注释与类型硬守卫**：5 棵目录树（`personal_assistant`、`plugins`、`scripts`、`tests`、`evals`）每个 `class`/`def`/`async def`（含嵌套，且写在装饰器正上方）必须紧贴含中文字符的 `#` 注释；4 棵非测试目录树保持 `0` 处 `# type: ignore`。
4. **单一确定性自检门禁**：快速迭代跑 `uv run python scripts/check.py --quick`；提 PR 前必须全项跑绿 `uv run python scripts/check.py`（统一覆盖 pytest、覆盖率 `>= 90%`、离线检索 `fts5_bm25 >= 90%`、5 树中文注释、4 树类型忽略、TOML/JSON/YAML/CI `bash -n`/Docker Compose 校验、Markdown 0 断链与 `git diff --check`）。

## 三、评测诚信与 GitHub 协作流

1. **评测诚实汇报**：涉及检索/记忆/提示词/上下文/模型的改动，须保留改前基线与同口径改后对比（绑定 Commit SHA），不挑拣、不删失败题，统一走 `uv run python -m evals`。
2. **正规分支与 Rebase Merge（禁止裸推 `main`）**：
   - `gh auth status` 确认 `geng628` → 开 Issue（`.github/ISSUE_TEMPLATE/`）→ 从最新 `main` 切分支（`feat|fix|refactor|chore|docs|test/issue-<N>-<slug>`）→ 小步原子提交（每条提交独立可测）。
   - SSH 推送 `GIT_SSH_COMMAND="ssh -o BatchMode=yes" git push -u origin <branch>` → 按 `.github/PULL_REQUEST_TEMPLATE.md` 提 PR（含 `Closes #<N>`）。
   - 等待 GitHub Actions 必过检查（`verify` + `docker-sandbox`）全绿与 Owner 确认后，用 `gh pr merge --rebase` 合入以保留可 `git bisect` 的原子历史。
3. **受控并行与三层接力 Review**：
   - 文件零交集的独立小任务最多 2–3 路在独立 worktree 并行，核心架构/高碰撞模块必须串行；并行阶段不抢写 [docs/dev-log.md](docs/dev-log.md)，合入前按序 `append-only` 追加。
   - **第 1 层**：`uv run python scripts/check.py` 与 GitHub Actions CI；
   - **第 2 层**：独立只读 Reviewer 逐行审 `git diff main...HEAD` 执行**减法 Code Review**（硬拦截：跨文件重复、兼容垫片/双轨壳、孤儿代码/死字段、魔法字符串猜错/猜状态，命中即 `Blocker`）；
   - **第 3 层**：Owner 终审并 Rebase Merge。
4. **交接日志**：每次完成开发/修复/重构提交前，按文末模板向 [docs/dev-log.md](docs/dev-log.md) 追加记录（Commit SHA、核心改动、同口径验证数字与遗留边界）。
