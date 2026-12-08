# ADR 0001：宿主机保持只读白名单，Docker 只读沙箱启用完整 Shell 与精准编辑

- **状态**：已部分替代——双模 Shell 分流由 [ADR 0004](0004-single-mode-sandbox-shell.md) 替代（原采纳于 2026-12-05，Issue `#149`；精准编辑 `edit_file` 与大文件流式分页继续有效）
- **替代**：在 Docker 只读容器沙箱内替代早期“所有环境一律强制只读 Shell 白名单”前提

## 背景

My Helper v2 早期默认在用户宿主机直接运行，为防止模型误删或污染宿主机文件，[../../plugins/tools/shell_tools.py](../../plugins/tools/shell_tools.py) 采用严格单命令只读白名单（禁用管道、拼接、重定向与写操作），文件修改仅支持整文件覆盖的 `write_file`。

随着只读内核硬隔离 Docker 容器（[../../compose.yaml](../../compose.yaml) 与 [../../Dockerfile](../../Dockerfile)）落地，容器层已通过 Linux 内核提供非 root、`read_only: true`、`cap_drop: [ALL]`、`no-new-privileges`、`noexec /tmp`、内存/PID 上限与隔离命名卷 `data:/app/data`。在此环境下继续禁止管道、脚本运行、局部编辑与后台任务，会严重限制助手处理数据、跑脚本与协助开发的实际价值。

## 决策

1. **双模式单源分流（`is_sandbox_shell_enabled`）**：
   - **宿主机默认模式（`host-readonly`）**：零退化保留完整只读命令白名单（含 `find` 原语白名单、`git` 逐子命令只读白名单、APFS Unicode/Inode 敏感路径封锁与禁壳操作符）。
   - **Docker 容器沙箱模式（`docker-sandbox`，`MY_HELPER_SANDBOX_SHELL=1`）**：启用纯标准库 `SandboxProcessManager` 执行完整 `/bin/bash -lc`（回退 `/bin/sh -c`）、管道、自定义 `cwd`（默认 `data/workspace/`）、前台超时自动转句柄与后台运行（`run_in_background=true`），配套增量输出工具 `read_task_output` 与整组进程回收工具 `stop_task`。
2. **容器内纵深防线不降级**：
   - 执行前自动剥离敏感凭据与含 `@` 代理环境变量；子进程置于独立 POSIX 进程组（`start_new_session=True`），超时、`stop_task` 或 `app.close()` 按整组 `SIGTERM → SIGKILL` 回收父子孙进程；后台任务结束后支持经 `ProactiveRuntime` 向 Telegram 主动推送脱敏完成简报。
   - 容器镜像内置 `git` 与 `curl`（保持零第三方 Python 依赖），内核只读根文件系统强制以 `EROFS` 阻断写入 `/app/personal_assistant`、`/app/plugins` 与 `/app/config`。
3. **补齐精准文件编辑与大文件流式分页**：
   - 在 `data/workspace/` 写边界内新增 `edit_file`（精确局部替换、写前自动备份、拒绝多处歧义除非显式 `replace_all=true`），并为 `read_markdown` 增加 O(页大小) 流式分页与 0-based `offset`/`limit` 行号输出。

## 权衡与边界

- **收益**：宿主机裸跑安全性零回退；容器内助手获得真实编程、脚本数据处理与长耗时后台任务能力，且全链路在 Linux CI 实容器（[../../.github/workflows/test.yml](../../.github/workflows/test.yml) 的 `docker-sandbox` 任务）中验真。
- **代价与限制**：`SandboxProcessManager` 的后台任务句柄驻留进程内存，容器重启后自动清空；宿主机仅推荐在明确受控环境手动开启 `MY_HELPER_SANDBOX_SHELL=1`，日常默认坚持 `host-readonly`。
- **相关实现与守卫**：[../../plugins/tools/shell_tools.py](../../plugins/tools/shell_tools.py)、[../../personal_assistant/assistant/memory.py](../../personal_assistant/assistant/memory.py)、[../../tests/test_sandbox_shell.py](../../tests/test_sandbox_shell.py)、[../../tests/test_files_edit_and_paging.py](../../tests/test_files_edit_and_paging.py)。
