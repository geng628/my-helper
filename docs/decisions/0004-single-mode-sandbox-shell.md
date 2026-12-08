# ADR 0004：单轨完整沙箱 Shell（淘汰宿主机只读命令白名单与双模开关）

- **状态**：已采纳（2026-12-08）
- **替代**：[ADR 0001](0001-docker-sandbox-full-shell.md) 中的 `host-readonly` 只读命令白名单与 `MY_HELPER_SANDBOX_SHELL` 双模分流（ADR 0001 中的 `edit_file` 与大文件流式分页继续有效）

## 背景

[ADR 0001](0001-docker-sandbox-full-shell.md) 落地后，项目实际同时维护了两套完全不同的 Shell 执行实现：
1. 早期遗留的 ~1,200 行用户态命令白名单解析器（`ShellPolicy`、`find`/`git`/`grep`/`rg`/`pytest`/`ls`/`wc` 逐选项词法过滤与参数重写）；
2. 面向 Docker 只读内核沙箱的纯异步 `SandboxProcessManager`（完整 `/bin/bash -lc`、管道、后台句柄、增量读取与进程组回收）。

双轨并存带来三类净负收益：用户态正则/参数白名单天然脆弱且长期挤压维护成本；双模开关（`MY_HELPER_SANDBOX_SHELL`）被迫穿透 `shared/primitives.py`、`app.py`、`compose.yaml`、CI 与全部测试；甚至需要额外 `adapt_tool` 钩子动态改写 `run_command` 工具描述，才能避免模型因残留白名单措辞而自我设限。

## 决策

1. **单轨完整沙箱 Shell**：彻底删除 `host-readonly` 命令白名单、`ShellPolicy`、`execute_safe_command`、`is_sandbox_shell_enabled`、`MY_HELPER_SANDBOX_SHELL` 及 `Plugin.adapt_tool` 脚手架。[../../plugins/tools/shell_tools.py](../../plugins/tools/shell_tools.py) 唯一保留纯异步 `SandboxProcessManager` 与 `run_command` / `read_task_output` / `stop_task`，`run_command` 使用单一纯净静态 `@tool` 声明（`label="执行沙箱命令"`）；`AssistantApp.execution_mode()` 恒返回 `"docker-sandbox"`。
2. **纵深防线 100% 原样保留、不降级**：
   - **容器内核边界**：生产与日常部署唯一推荐只读无特权 Docker 沙箱（[../../compose.yaml](../../compose.yaml)：非 root、`read_only: true`、`cap_drop: [ALL]`、`no-new-privileges`、`noexec /tmp`、内存/PID 上限与隔离卷 `data:/app/data`），由 Linux CI `docker-sandbox` 实容器持续验真。
   - **执行期纵深防线**：`_build_sandbox_env` 剥离全部敏感凭据键与含 `@` 代理环境变量；独立 POSIX 进程组（`start_new_session=True`）+ `SIGTERM → SIGKILL` 整组回收父子孙进程并防 PID 复用误杀；有界环形缓冲 + Head+Tail TOAST 输出卸载；`ToolUpdate` 增量 UTF-8 实时流（Pipe A fail-open）。
   - **全部非 Shell 安全边界不动**：`shared/files_policy.py`（APFS Unicode 折叠与 Inode 软硬链接隔离）、`attachments.py`/`send_file`、`shared/net_http.py` 单次 DNS 钉死防 SSRF、`BLOCKED_BACKGROUND_TOOLS`（无人值守后台回合仍硬封锁 `run_command`/`read_task_output`/`stop_task`）、`prompts.py` 与 `consolidator.py` 防自限固化规则全部保持不变。

## 权衡与边界

- **收益**：`plugins/tools/shell_tools.py` 净减约 1,200 行复杂解析代码；消除双模状态分裂与工具描述动态补丁；代码结构对齐单轨沙箱原则，开发、测试与生产运行同一套执行引擎。
- **代价与限制**：在宿主机直接裸跑 `uv run` 时，`run_command` 同样执行本机完整 bash（受当前系统用户权限约束）；不希望开放本机 Shell 权限的日常使用场景，必须通过只读内核 Docker 容器（[../../compose.yaml](../../compose.yaml)）运行，或在 [../../config/tools.json](../../config/tools.json) 的 `enabled_tools` 中移除 `run_command`。
- **相关实现与守卫**：[../../plugins/tools/shell_tools.py](../../plugins/tools/shell_tools.py)、[../../personal_assistant/assistant/app.py](../../personal_assistant/assistant/app.py)、[../../compose.yaml](../../compose.yaml)、[../../.github/workflows/test.yml](../../.github/workflows/test.yml)、[../../tests/test_sandbox_shell.py](../../tests/test_sandbox_shell.py)。
