# My Helper v2 架构详解

> 本文档完整沉淀 My Helper v2 的分层架构、模型协议翻译体系、插件主板、KV Cache 与动态压缩红线、运行时护栏及纵深安全边界。
> 若希望快速上手安装与使用，请先阅读 [README.md](../README.md)；系统设计图与阶段演进见 [mvp-design.md](./mvp-design.md) 与 [dev-log.md](./dev-log.md)；协作红线与研发流程见 [AGENTS.md](../AGENTS.md)。

My Helper v2 是一个**零第三方运行依赖**的纯 Python 个人与学习 AI Agent：生产代码仅使用 Python 3.12+ 标准库（`urllib`、`http.client`、`sqlite3`、`threading`、`http.server`、`shlex`、`ipaddress`、`unicodedata` 等），`pytest` 仅作开发测试依赖。整体采用**分层清晰的架构**——以零向上依赖的共享底座 `shared/` 搭配三层单向依赖漏斗（`ai ← agent ← assistant`），结合单层 ReAct 循环与外置插件主板，在保持核心路径简洁可控的前提下叠加纯 Markdown 长期记忆、流式推导视图、间隔复习卡片与前后台双模型分槽。

---

## 一、共享底座与三层单向依赖漏斗（`shared/` + `ai ← agent ← assistant`）

### 1. 共享零依赖底座 `personal_assistant/shared/`
- 绝不依赖 `ai/`、`agent/`、`assistant/` 或 `evals/`（同时 `ai/` 与 `agent/` 也绝不导入 `shared/`），为 Layer 3 业务层与外围通用插件提供纯标准库复用底座：
  - [primitives.py](../personal_assistant/shared/primitives.py)（零内部依赖）：`REPO_ROOT`、上海时区日期时间工具（`now_shanghai` / `today_shanghai` / `parse_iso_date`）、正整数/非负浮点数参数校验（`require_positive_int` / `require_non_negative_float`）、原子落盘（`atomic_write_text`）、防软链私密目录原语（`normalize_unfollowed_path` / `reject_symlink` / `ensure_private_dir`）、沙箱 Shell 开关单源判定（`is_sandbox_shell_enabled`）与 `.env` 加载（`load_dotenv`）。
  - [output_truncation.py](../personal_assistant/shared/output_truncation.py)（仅依赖 `shared.primitives`）：TOAST 双重行数/字节上限截断与大输出溢写落盘（`truncate_or_offload`，默认 `200` 行 / `8KB` 先触者胜，并附带 `read_markdown` 回读指针，由 `_OFFLOAD_LOCK` 互斥保护并发写盘与懒清理），以及 `read_markdown` 按整行边界流式分页（`read_text_file_page`，O(页大小) 内存支持 `>64KB` 大文件，兼容传统 `start_line`/`end_line` 与 Akashic 风格 `0-based` `offset`/`limit` + `N→` 行号续读）。
  - [files_policy.py](../personal_assistant/shared/files_policy.py)（零内部依赖）：文件读写根目录白名单、APFS Unicode 折叠净化（NFKC + casefold + 零宽剥离）、单段敏感文件（含 `telegram.json`、`web_auth.token`、`web_tickets.json`）与多段敏感子路径（`DEFAULT_REJECT_PATHS = (("data", "config"),)`）拦截，以及受保护子树（含 `data/config` 与 `data/state` 递归子树）`(st_dev, st_ino)` Inode 隔离策略（`FilesPolicy`）。
  - [text_search.py](../personal_assistant/shared/text_search.py)（零内部依赖）：中英双语分词（对称支持 `C++`/`C#`/`g++`/`F#` 等符号后缀词与 `a-b` 短连字符复合词）与检索阈值解析校验（`validate_retrieval_thresholds` / `parse_retrieval_thresholds`）。
  - [net_http.py](../personal_assistant/shared/net_http.py)（零内部依赖）：防 SSRF 公网 URL/IP 校验（含端口 `> 0`、IPv6/NAT64/隧道拦截）、DNS Pinning 直连 `http.client`、逐跳重定向重验与可中断有界 `read1()` 读取，供 `plugins/tools/web_tools.py` 与 `watch_collectors.py` 共享复用。

### 2. Layer 1 `personal_assistant/ai/`（Pi ch04 三层模型调用翻译架构 + 缓存观测）
Layer 1 零向上依赖（不导入 `shared/`、`agent/`、`assistant/`、`evals/`），内部遵循 **Pi ch04 三层解耦**：
- **第二层·事件与契约协议层**（[protocol.py](../personal_assistant/ai/protocol.py)，零内部依赖）：
  - 定义厂商中立的 `Context` / `Message`（`UserMessage`、`AssistantMessage`、`ToolResultMessage`）/ `ToolSchema` / `ToolCall`；
  - 定义 **12 种统一流式事件**：`StreamStart`、`TextStart` / `TextDelta` / `TextEnd`、`ThinkingStart` / `ThinkingDelta` / `ThinkingEnd`、`ToolCallStart` / `ToolCallDelta` / `ToolCallEnd`、`StreamDone`、`StreamError`；
  - 定义协同取消原语（只读 `AbortSignal`、触发端 `AbortController` 与 `StreamAbortedError`）、语义思考级别 `ThinkingLevel` 与缓存保留策略 `CacheRetention`、单一路由键 `api` 的 `ModelProfile`（含 `max_tokens` 与可选 `context_window`）、通用命名角色表 `ModelsConfig.roles`、翻译器入职宪法 `ApiProvider` 与前台句柄协议 `ModelInvoker`。
- **第一层·统一前台与通讯录**（[registry.py](../personal_assistant/ai/registry.py)，仅依赖 `protocol.py`）：
  - 零感知具体翻译器实现，提供 `stream()` / `stream_simple()` / `complete()` 统一入口、线程安全可隔离拷贝的 `ApiProviderRegistry` 通讯录（支持 `copy()`/`snapshot()`/`restore()`）、`ModelClient`（线程局部 `last_usage`） / `NoopModelClient` 与直通工厂 `from_model_profile()` / `from_env()`（支持 `LLM_CONTEXT_WINDOW`）。
- **第三层·原生协议翻译器**（[providers/](../personal_assistant/ai/providers/)）：
  - 共享标准库可中断连接/重试/429 `Retry-After`/密钥脱敏/错误收口与通用 SSE 解析底座 [http.py](../personal_assistant/ai/providers/http.py)（仅依赖 `protocol.py`，支持 `AbortSignal` 毫秒级打断 TTFB/SSE 套接字与退避睡眠）；
  - 内置四大原生翻译器（导入期自动注册）：
    1. [openai_completions.py](../personal_assistant/ai/providers/openai_completions.py)（`openai-completions`）：覆盖 OpenAI / DeepSeek Chat / 通义千问 / Kimi / GLM / Ollama，兼容 `prompt_cache_hit_tokens` 与三元 Token 守恒夹紧；
    2. [openai_reasoning.py](../personal_assistant/ai/providers/openai_reasoning.py)（`openai-reasoning`）：覆盖 DeepSeek Reasoner / R1 等 `reasoning_content` 推理方言，支持轮内续传与跨轮剥离；
    3. [anthropic_messages.py](../personal_assistant/ai/providers/anthropic_messages.py)（`anthropic-messages`）：支持 Prompt Caching 断点、严格三元守恒 `cache_write_tokens` 解析与带签名 Extended Thinking；
    4. [google_genai.py](../personal_assistant/ai/providers/google_genai.py)（`google-generative-ai`）：支持 `systemInstruction` / `functionDeclarations` / `thinkingConfig`。
  - **单点扩展**：接入任意全新模型厂商或私有协议只需编写 **1 个 `ApiProvider` 翻译器 + 注册到通讯录（或 Slot 4 插件）+ 在 `models.dsl` 配 `api`**，上层零改动。
- **中立 KV Cache 观测**（[cache.py](../personal_assistant/ai/cache.py)，仅依赖 `protocol.py`）：
  - 基于中立 `Context` 序列化（`serialize_context` / `context_composition`）与 `TrackingModelClient` 按会话统计服务端真实命中率、三元输入拆分（`cache_read_tokens` / `cache_write_tokens` / `uncached_input_tokens`、写入复用比 `cache_write_utilization` 与单次调用未命中增量 `uncached_tokens_per_call`）、本地前缀复用率、失配段归因（`cold_start` / `append` / `tools` / `system` / `message[i]:role`）与上下文各段字符构成；跨协议热切换时统计连续无断层，遇 `StreamError` 不污染指标。

### 3. Layer 2 `personal_assistant/agent/`
- 仅依赖 `ai/`（严禁依赖 `shared/`、`assistant/`、`evals/`），彻底清除 OpenAI 字典渗透（无 `to_openai_schema` / `to_openai_dict` / `extract_tool_calls`）；
- 包含中立 `Context` 驱动的单层 ReAct 循环（[react.py](../personal_assistant/agent/react.py)）、纯值对象工具递进扩展与 5 步垂直工具流水线（[tools.py](../personal_assistant/agent/tools.py)：`ToolSchema → Tool(label/prepare_arguments)` + `ToolExecutionResult` + `PreparedToolCall` + `bind_tool_context`，`Tool.run_with_context()` 与 `ToolRegistry.execute()` 单轨返回 `ToolExecutionResult` 与真结构化 `is_error`，`ToolRegistry.schemas()` 仅导出中立签名），以及零业务字段 `PluginContext` 统一插件主板（[plugins.py](../personal_assistant/agent/plugins.py)，Slot 4 直接复刻 Layer 1 `ApiProvider` 协议）。

### 4. Layer 3 `personal_assistant/assistant/`
- 个人与学习助手业务层，全程面向中立 `Context` / `Message` / `ModelInvoker` 编排：
  - 零内部依赖底座：对话与批次原语 [common.py](../personal_assistant/assistant/common.py) 与 SQLite 双独立游标存储 [db.py](../personal_assistant/assistant/db.py)；
  - 工具定义、附件原语与提示词：[tool_definitions.py](../personal_assistant/assistant/tool_definitions.py)（Layer 3 `ToolDefinition → wrap_tool_definition → Tool` 闭包注入 `ToolExtensionContext`、`allow_empty_params` 透传与 `ToolPresentationCatalog` 展示目录）、[attachments.py](../personal_assistant/assistant/attachments.py)（`AttachmentMeta` / `OutboundFile`、20 MiB 上限有界流式原子落盘 `save_uploaded_stream`/`save_uploaded_bytes` 至 `data/workspace/uploads/YYYY-MM-DD/`、单源防软链/硬链/FIFO/`data/config`/`data/memory`/`.env` 安全打开原语 `open_safe_regular_file`/`open_workspace_file`/`resolve_workspace_outbound_file`、统一入站附件提示拼装 `build_inbound_attachments_prompt` 及按回合隔离的 `OutboundFileCollector`）、[builtin_tools.py](../personal_assistant/assistant/builtin_tools.py)（9 个内核工具：新增 `edit_file` 精确编辑、`send_file` 安全回传工作区文件与 `get_runtime_status` 只读脱敏自省）与 [prompts.py](../personal_assistant/assistant/prompts.py)（支持低频静态 `runtime_identity` 注入，热聊期随 `ContextAssembler` 冻结、切换模型时由 `reload_llm` 即时重置刷新）；
  - 记忆与检索：[memory.py](../personal_assistant/assistant/memory.py)（`MemoryStore` 与内置零索引 `LinearRetriever` 兜底）、[linear_search.py](../personal_assistant/assistant/linear_search.py)（线性打分纯函数 `extract_linear_terms` / `score_markdown_file`）与 [memory_lifecycle.py](../personal_assistant/assistant/memory_lifecycle.py)（`MemoryEnvelope` 生命周期与 `extract_until_date` 单源解析）；
  - 上下文与运行态：[context.py](../personal_assistant/assistant/context.py)（`ContextAssembler` / `TurnContextProjector`）、[turn_guard.py](../personal_assistant/assistant/turn_guard.py)（`GuardedTurnLLM` 外层回合预算护栏）、[session_runtime.py](../personal_assistant/assistant/session_runtime.py)（`SessionRuntime` 有界会话互斥锁与取消表）、[bg_runner.py](../personal_assistant/assistant/bg_runner.py)（`BackgroundSessionRunner` 共享后台会话调度）；
  - 读写解耦双后台：写路径 [consolidator.py](../personal_assistant/assistant/consolidator.py) 与读路径 [compactor.py](../personal_assistant/assistant/compactor.py)；
  - 隔离后台回合、持久化定时调度、统一观察源、轻量值班、Web 鉴权与远程通道：[background_turn.py](../personal_assistant/assistant/background_turn.py)（`run_isolated_background_turn` 与显式 `push_message`，屏蔽 `send_file` 等非后台工具）、[schedule_store.py](../personal_assistant/assistant/schedule_store.py)（候选提交持久化定时任务存储，严格 fail-loud）、[scheduler.py](../personal_assistant/assistant/scheduler.py)（`SchedulerEngine`、`SchedulerDaemon` 非阻塞巡检线程与 `SchedulerToolsetProvider` 3 个定时工具）、[watch_store.py](../personal_assistant/assistant/watch_store.py)（`data/workspace/watch/` 透明 Markdown 状态文件、`write_watch_instructions` 64KB 上限防软链原子写盘、`pending_inbox_count` 待看计数与候选提交统一事件/值班连续性存储）、[watch_collectors.py](../personal_assistant/assistant/watch_collectors.py)（JSONL 增量流、受控脚本探针、纯标准库 RSS/Atom 防 XXE/SSRF 采集与本地复习/截止日期扫描）、[watchman.py](../personal_assistant/assistant/watchman.py)（严格只读 `WatchmanEngine` `wake`/`inbox`/`log`、静默时段与每日 5 次上限硬门禁、每日 21:30 复盘与非阻塞 `WatchDaemon`）、[web_auth.py](../personal_assistant/assistant/web_auth.py)（`WebAuthStore` 默认 10 分钟一次性 `#t=` 登录票据仅存 SHA-256 哈希与原子单次兑换、HMAC-SHA256 `HttpOnly` Cookie 会话及跨进程目录锁）、[telegram_client.py](../personal_assistant/assistant/telegram_client.py)（零依赖可中断 Telegram API 客户端，含 `get_file`、有界流式 `download_file`、纯标准库 `multipart/form-data` 编码与 `send_document`/`send_photo` 全链路令牌/代理账密脱敏）、[telegram_bot.py](../personal_assistant/assistant/telegram_bot.py)（单人白名单轮询守护、支持带/无说明文档与最大尺寸图片入站落盘、`send_file` 自动 `sendPhoto`/`sendDocument` 回传与尺寸失败降级，以及 `/jobs`/`/inbox`/`/watches`/`/log` 命令）与 [proactive_runtime.py](../personal_assistant/assistant/proactive_runtime.py)（`TelegramStoredConfig` `0600` 持久化存储、连通校验、可热启停三守护生命周期管理 `ProactiveRuntime`、后台沙箱命令完成主动推送简报与共享异步信号安全 `install_graceful_shutdown`）；
  - 装配与入口：[commands.py](../personal_assistant/assistant/commands.py)（`ToolsConfig`）、[app.py](../personal_assistant/assistant/app.py)（`AssistantApp` 与 `build_app()`，支持通过 `user_config_dir` / `MY_HELPER_USER_CONFIG` 将可写用户凭据目录与只读 `config/tools.json` 分离）与 [cli.py](../personal_assistant/assistant/cli.py)。

### 5. 顶层评测与静态/子进程架构守卫
- 顶层评测包 `evals/` 与 `plugins/`、`tests/` 平级（产品包绝不反向依赖 `evals/`，`evals/` 绝不反向依赖 `assistant/cli.py`）。
- [tests/test_architecture.py](../tests/test_architecture.py) 通过 8 项自动化守卫锁死架构边界：
  1. AST 依赖漏斗与零环守卫（`shared/` 零向上依赖、`ai/` 与 `agent/` 零 `shared/` 依赖、`ai/` 内部三层解耦、`consolidator`/`compactor` 零互导、`evals/` 双向隔离）；
  2. `ToolSchema → Tool → ToolDefinition` 三层递进隔离与上层零 OpenAI 方言/双轨兼容符号扫描；
  3. 干净子进程逐层独立运行测试（单独运行 `ai`、`ai + agent` 与 `python -m evals` 的 `sys.modules` 零越层泄漏）；
  4. 底层（`ai/` + `agent/`）零业务字面量与禁止 `__setattr__` / 动态 `type()` 造类守卫；
  5. 四棵受管目录树（`personal_assistant/`、`plugins/`、`scripts/`、`evals/`）零 `# type: ignore`、`PluginContext` 零业务字段及延迟导出守卫；
  6. **`plugins/` 全量 AST 依赖守卫**：全部 8 个通用插件文件（`plugins/models_dsl.py`、`plugins/telemetry.py`、`plugins/tools/plugin.py` 及 5 个工具模块）零依赖 `personal_assistant.assistant.*`；仅记忆域检索插件 `plugins/fts5_retriever.py` 精确白名单放行 `assistant.memory` 与 `assistant.memory_lifecycle`；任意插件严禁依赖 `evals/` 或 `assistant.cli`；
  7. **通用插件子进程隔离守卫**：干净子进程加载 `plugins/tools`、`plugins/models_dsl.py`、`plugins/telemetry.py` 并实跑工具后，断言 `sys.modules` 零加载 `personal_assistant.assistant*` 与 `evals*`；
  8. `config/tools.json` 配置单源默认不变式守卫（禁止与 `ShellPolicy` / `FilesPolicy` 代码默认白名单重复硬编码）。

---

## 二、单层 ReAct 循环、并发工具调度、外层护栏与学习能力

### 1. 单层 ReAct 循环与三阶段并行只读工具
- 面向个人伴读与学习辅导场景，[personal_assistant/agent/react.py](../personal_assistant/agent/react.py) 保持为单层 `while True` 循环（`iter_react()` / `run_react()`），仅以 `done.reason != "toolUse" or not assistant_msg.tool_calls` 作为自然终止信号，遇 `StreamError` 透传退出（`run_react()` 对取消抛 `StreamAbortedError`、其余抛 `RuntimeError`）。
- 支持单步 `convert_to_llm: ContextTransformer` 非破坏性上下文投影、执行期 `tool_context` 注入、`StreamOptions`（含 `abort_signal` 全链路协同取消与 `ChainMap` 只读透传至慢 I/O 工具）全链路透传，以及 `before_tool_call` / `after_tool_call` 拦截与覆盖钩子。
- **三阶段批调度**：基于 `ToolMetadata.parallel`（默认 `False` 安全串行），主线程顺序发 `ToolStart` 与 `prepare_call` → 连续只读工具经有界 `ThreadPoolExecutor` 并发执行（默认上限 `max_parallel_tools=4`），写/执行/未知工具作为串行路障 → 主线程严格按模型发射原序执行 `finalize_call` 并提交 `ToolStep` / `ToolResultMessage`，守护 KV Cache 前缀确定性。

### 2. Layer 3 外层回合护栏与会话运行态
- **外层安全预算**（[turn_guard.py](../personal_assistant/assistant/turn_guard.py)）：`GuardedTurnLLM`（实现 `ModelInvoker`）在零侵入 Layer 2 前提下实施五维熔断——默认单轮上限 `24` 步、`250,000` Token、`180s` 墙钟、连续 `3` 次等价工具调用（经 `canonical_tool_args` 规范化判定）及 `StreamDone.reason == "length"` 截断工具调用（取消态始终优先）；同时记录单轮多步 ReAct 中的单调非减 `peak_prompt_tokens`，供动态压缩红线消费。
- **会话互斥锁与取消表**（[session_runtime.py](../personal_assistant/assistant/session_runtime.py)）：`SessionRuntime` 维护有界会话级互斥锁表（`DEFAULT_MAX_SESSION_LOCKS = 256`，阻塞期中断绝不误释放、引用计数防下溢并按需 LRU 淘汰空闲条目）及按对象身份 `is` 解绑的在途取消控制器表。
- **全链路协同取消**：`AssistantApp.abort_turn(chat_id)` 联动 CLI `SIGINT` 与 Web `POST /api/chat/abort`「停止」按钮，毫秒级打断在途 LLM 套接字、`429/5xx` 退避睡眠、Shell 子进程组与联网抓取，自动回滚 `(turn#)` 暂存事实、零写入 SQLite、广播 `turn_aborted` 清理遥测并即刻释放会话锁。

### 3. 学习助手叠加能力（非侵入核心层）
- **流式推导视图与跨协议热切换**：通过 12 种统一流事件（含 `ThinkingDelta`、`TextDelta`）与 `ToolStart` 事件，在 CLI 与本地网页端实时展示可折叠的推理过程与慢工具执行状态；同一条中立对话轨迹支持跨 `anthropic-messages` / `openai-completions` / `google-generative-ai` / `openai-reasoning` 无缝热切换，落库历史始终仅含纯净问答正文。
- **前后台与值班多模型分槽**：支持在 `config/models.dsl` 中配置 `consolidator <模型名>`（编译至通用角色映射 `ModelsConfig.roles["consolidator"]`）与可选 `watch <模型名>`（编译至 `ModelsConfig.roles["watch"]`，缺省自动复用 `consolidator`），前台使用推理或旗舰模型（如 `deepseek-reasoner`、`anthropic`、`gemini`）讲题推导，后台与只读值班使用轻量对话模型（如 `deepseek-chat`）执行结构化记忆沉淀与事件分拣。
- **纯 Markdown 间隔复习卡片**：通过外围插件 [plugins/tools/study_tools.py](../plugins/tools/study_tools.py) 提供 `save_study_card` 与 `list_due_reviews`，在 `data/workspace/study/` 下维护人类可读的复习卡片与调度计划。

---

## 三、五大插件主板插槽与单次初始化生命周期

外层基类 `Plugin(ABC)` 在启动期执行一次 `initialize()`，向零业务字段的 `PluginContext` 注册五类强类型子协议（业务配置与运行时绑定统一由 Layer 3 `_build_plugin_bindings()` 注入 `context.bindings`），关闭时经 `AssistantApp.close()` 触发 `terminate_all()` 统一释放资源；`AssistantApp` 在启动期构建一次常驻 `_tool_registry`，每轮通过 `bind_tool_context` / `tool_context` 注入动态回合上下文，`build_tool()` 自动从 Python 默认参数推断精简 `ToolSchema.required`：

1. **工具插槽 `Tool(ToolSchema)`**：[plugins/tools/plugin.py](../plugins/tools/plugin.py) 自动扫描 `plugins/tools/*.py` 命名空间子包（5 个工具模块共 10 个 `@tool` 函数，并在 `initialize()` 为沙箱 Shell 工具绑定隔离 `SandboxProcessManager` 实例、在 `terminate()` 统一回收全部进程组），与 9 个内置记忆/文件/发送/自省工具、3 个内置定时工具合计 22 个代码工具，并结合 `config/tools.json` 中的 `enabled_tools` 白名单（默认启用 21 个工具）与配置式只读命令（`cmd_git_status` / `cmd_disk_usage`）管控暴露面；`shell_tools.py`/`web_tools.py`/`study_tools.py` 单轨消费主板注入配置与 `data_root`，无旧配置文件回退或隐式 CWD 落盘。
2. **检索插槽 `RetrieverProtocol`**：[plugins/fts5_retriever.py](../plugins/fts5_retriever.py)（`fts5_bm25`）外挂双语 BM25 索引，未启用插件时由 `MemoryStore` 内置零索引 `LinearRetriever`（委托 [linear_search.py](../personal_assistant/assistant/linear_search.py)）自动兜底；与 `history_tools.py` 正交共享零内部依赖底座 [shared/text_search.py](../personal_assistant/shared/text_search.py) 的双语分词与检索阈值校验。
3. **配置编译插槽 `ConfigCompilerProtocol`**：[plugins/models_dsl.py](../plugins/models_dsl.py)，手写词法与递归下降解析器，将精简 DSL（支持 `api`、`reasoning`、`max_tokens`、`context_window`、`cache_retention` 及 `anthropic`/`gemini`/`deepseek-reasoner` 等内置预设）编译为含通用 `roles` 映射的 `ModelsConfig` 标准字典；`ConfigCompilerProtocol.render` 与 `ModelsDSLCompiler.render` 均采用显式强类型具名参数（插件按需以带默认值参数扩展，不向 Layer 2 泄漏业务角色名）。
4. **协议翻译器插槽 `ApiProvider`**：直接复用 Layer 1 `ApiProvider` 宪法，支持外部/私有协议插件通过 `PluginContext.register_provider()` 零核心改动接入新厂商（`ToolsConfig.build_provider_registry()` 将插件翻译器与内建四大翻译器合并为应用级隔离副本，不污染进程全局注册表）。
5. **运行观测插槽 `ObserverProtocol`**：[plugins/telemetry.py](../plugins/telemetry.py)，以显式字段累加与有界 MRU 会话账本（`max_sessions`）统计分阶段耗时（`total_ms` / `ttft_ms` / `llm_ms` / `tool_ms`）及后台任务分类型账本（`background["by_kind"]` 独立追踪 `consolidation` 写路径与 `compaction` 读路径的运行次数、失败数、耗时与 Token），遇 `StreamError` 或 `turn_aborted` 自动清理在途状态防止跨轮污染。

---

## 四、全链路 KV Cache 动静分离、读写解耦与动态上下文压缩红线

### 1. 动静分离与空闲 TTL 刷新
由独立上下文装配引擎 [personal_assistant/assistant/context.py](../personal_assistant/assistant/context.py)（`ContextAssembler`）统一收口：
- `system_prompt` 仅包含静态指令（含冻结 `MEMORY.md` 索引可能滞后、冲突时以最新对话与 `search_markdown`/`read_markdown` 为准的静态声明）、白名单工具、规则摘要与 `MEMORY.md` 索引（前 100 行 / 4000 字符），不含逐日日期与滚动前情摘要；
- 当前逻辑日期通过 `format_user_envelope()` 下沉至每条用户消息头（库内仍存干净原话，回放按 `created_at` 逐字节还原）；
- 前情摘要经 `format_compaction_summary()` 包裹 `<system-reminder>` 信源与权限隔离围栏（并消毒内嵌闭合标签防逃逸）后置于 `messages` 头部；
- 热聊期内（默认 5 分钟 `prompt_cache_ttl_seconds=300`）死锁 `system` 前缀，跨自然日若无过期记忆归档亦零击穿，待空闲超时或用户显式执行 `/refresh` 时再刷新最新索引。

### 2. 双独立游标与读写彻底解耦（`consolidator.py` vs `compactor.py`）
- `StateStore`（[db.py](../personal_assistant/assistant/db.py)）在单库内维护两套互不干扰的单调游标——`session_consolidations.consolidated_until_id`（写路径：记忆沉淀）与 `session_compactions.compacted_until_id`（读路径：上下文压缩），`unconsolidated_messages()` 完全盲于压缩游标且以 `raw_log` 原始对话为唯一信源（保证 `[compact→consolidate]` 与 `[consolidate→compact]` 顺序无关）。
- 共享后台调度器 [bg_runner.py](../personal_assistant/assistant/bg_runner.py)（`BackgroundSessionRunner`）统一承载按会话互斥、有界指数退避（`2s -> 4s -> ... -> 256s`，上限封顶）与 `TaskEvent` 分账上报。
- **纯写路径**（[consolidator.py](../personal_assistant/assistant/consolidator.py)）：`MemoryConsolidator` / `BackgroundConsolidator` 仅提炼 `memories`（不生成 `session_summary`），支持条数/字符阈值、空闲时钟（`idle_seconds` / `flush_idle_consolidations()`）与 REPL 退出强刷（`flush_consolidation()`），完成写盘后绝不重置 `history_floor` 或 `system_prompt`（热聊期 `prefix_breaks == 0`）。
- **纯读路径**（[compactor.py](../personal_assistant/assistant/compactor.py)）：`SessionCompactor` / `BackgroundCompactor`（AST 守卫零导入 `consolidator`/`memory`/`memory_lifecycle`）独立维护会话窗口高水位与滚动摘要；连续失败达 `retry_budget=2` 冻结 `compacted_until_id` 并标记 `degraded=True` 停止无效重试，由 `ContextAssembler.select_history()` + `build_deterministic_elision_notice()` 在 `<system-reminder>` 内输出零 LLM 确定性省略指针（`raw#<first>-<last>`，`【确定性降级窗口省略】`），`/refresh`（`reset_session_prompt`）可清除降级状态恢复压缩。

### 3. 动态上下文压缩红线（`context_window - reserve_tokens`）
- `ModelProfile` 支持显式 `context_window`（`plugins/models_dsl.py` 为主流预设提供默认窗口，环境变量支持 `LLM_CONTEXT_WINDOW`），`CompactionPolicy` 支持可选 `reserve_tokens` 与 `max_active_messages=None`/`max_active_chars=None` 纯动态模式。
- `compute_compaction_budget(profile, policy)` 结合默认预留 `min(16384, context_window // 4)` 与当前模型的 `reasoning` / `max_tokens` 输出思考预算，计算动态压缩红线 `redline = context_window - effective_reserve`（同时保护 `moonshot-v1-8k` 等小窗口模型与高 `reasoning` 长思考模型）。
- `SessionCompactor.observe_prompt_tokens(..., compacted_until_id=...)` 消费 `GuardedTurnLLM.peak_prompt_tokens`（256 会话 LRU，带游标防回退与压缩后清理机制防止陈旧观测死循环；无服务端 usage 时自动回退 `estimate_active_tokens()` 文本估算；小窗口短轮次按 `select_turn_aligned_batch` 应急选批并至少保留最新 1 轮），`AssistantApp` 随 `reload_llm` 热刷新并在 `/status` 展示实时 `context_window` / `reserve_tokens` / `redline_tokens`。

### 4. 统一记忆信封、成对落库、按块裁剪与轮内高水位投影
- **统一记忆信封（`MemoryEnvelope`）**：`remember_fact` 轮内先写入 `(turn#<tag>)` 暂存行，回合成功落库后升级为 `(msg#<id>)`，流中断或 `StreamError` 时自动回滚；后台沉淀统一采用版本化信封格式（`- [YYYY-MM-DD] [vN] (until: ...) (supersedes: topic.md@vM) (src: raw#1-3,5-6) 正文`，支持 `extract_until_date` 单源前缀元数据解析、`format_raw_id_span` / `parse_raw_id_span` 与 `parse_memory_bullet` 新旧兼容解析），支持 `add` / `merge` / `replace` / `remove`，被替换或删除的旧事实（零旧值残留于活跃主题文件）附带 `from: topic.md@vM -> superseded_by: topic.md@vN` 软退休至 `data/memory/archive/YYYY-MM.md`（热检索默认隔离归档目录）。
- **成对原子落库与按块裁剪**：`StateStore.append_turn()` 单事务成对写入问答消息，`get_context_snapshot()` 单锁原子读取压缩摘要与活跃历史二元组；超限时通过 `select_chunked_history()` 按会话粘性 `floor_id` 整块切至目标水位（避免逐条滑窗每轮击穿历史缓存）并附带稳定省略窗口提示。
- **轮内高水位投影**：单轮长工具链经 `TurnContextProjector` 接入 `convert_to_llm`，低水位（`<= 48,000` 字符）零改写吃满轮内缓存，超水位一次性折叠前半批大 `ToolResultMessage`（保留 `read_markdown` 回读指针与完整 `TurnEnd.messages` 原文）并按滞回水位锁定折叠下标使后续步骤恢复纯追加。

---

## 五、纵深安全边界

1. **APFS Unicode 折叠与 Inode 文件隔离**：零内部依赖的 [personal_assistant/shared/files_policy.py](../personal_assistant/shared/files_policy.py) 剥离零宽格式符并执行 `NFKC + casefold()`，同时封锁单段敏感名称（含 `models.dsl`/`models.json`/`telegram.json`/`web_auth.token`/`web_tickets.json`）与多段敏感子路径（`data/config` 整棵目录树），配合受保护路径 `(st_dev, st_ino)` 硬链接/软链接递归校验（统一覆盖文件读写、`list_files` 列举、`LinearRetriever`/`FTS5Retriever` 检索遍历与 `ShellPolicy` 命令/通配符/递归 `grep`/`rg`/`git` 排除），阻断 macOS APFS 字符折叠绕过（如 `ſ -> s`、`ﬁ -> fi`），严格限制只读根目录与唯一写目录 `data/workspace/`。
2. **双模 Shell 执行引擎（宿主机只读白名单 + Docker 沙箱统一执行协议）**：[plugins/tools/shell_tools.py](../plugins/tools/shell_tools.py) 宿主机默认保持 `host-readonly` 模式——以 `shell=False`、隔离空 `HOME`（禁用系统/全局 `.gitconfig`）与独立进程组运行白名单命令（`find` 独立只读表达式白名单、`ls`/`wc`/`rg` 防解引用、`pytest` 强制限定 `tests/`、`git` 逐子命令只读白名单与负向排除、超 1 MB 或超时经 `os.killpg` 整组回收）；在 Docker 只读内核沙箱中通过 `MY_HELPER_SANDBOX_SHELL=1`（或 `sandbox_shell=True`）启用纯标准库 `SandboxProcessManager`（对齐 Akashic 统一执行协议）：`/bin/bash -lc`（回退 `/bin/sh -c`）、默认工作目录 `data/workspace/`（支持 `cwd` 覆盖）、自动剥离敏感凭据与含密码代理环境变量、固定非交互终端环境、`start_new_session=True` 独立进程组与 `SIGTERM → SIGKILL` 整组回收、有界环形尾部内存缓冲与增量读游标（`read_task_output` 零重复输出）、`stop_task` 整组强杀、LRU 容量淘汰、应用关闭时经 `ToolsPlugin.terminate()` 全量清理，以及 `run_in_background=True` 结束触发 `on_task_complete` 回调（Telegram 活跃时主动推送脱敏简报）。
3. **直连 `http.client` + TLS/DNS Pinning 防 SSRF 与间接注入防护**：[plugins/tools/web_tools.py](../plugins/tools/web_tools.py) 基于标准库 `http.client` + `socket.create_connection` + TLS SNI/证书校验直接连接已校验公网 IP（天然不走系统环境代理、消除二次 DNS 解析 Rebinding 窗口，自动处理非 ASCII URL 百分号与 IDNA 编码，每次阻塞读前刷新 socket 剩余截止超时），默认关闭 Fake-IP 放行（`allow_fake_ip=False`），拦截私网及 NAT64/6to4/Teredo 隧道内嵌私网地址；同轮一旦调用网络类工具，执行期 `before_tool_call` 钩子立即锁死 `save_rule` 写入，防范网页内容持久化篡改全局系统提示词。
4. **本地 Web 控制台、附件安全收发、一次性登录 Cookie 鉴权、用户凭据目录隔离、Telegram 可热启停运行时、持久化定时调度、受控观察源、轻量只读值班员与密钥防护**：[scripts/web_chat.py](../scripts/web_chat.py) 与 [scripts/web_ui.html](../scripts/web_ui.html) 校验 `Host`（支持 `--public-port` / `MY_HELPER_PUBLIC_PORT` 容器端口映射白名单）、`Origin`、`Sec-Fetch-Site` 与单一 `Content-Type: application/json`（二进制上传端点 `POST /api/uploads` 同样强制鉴权、同源 CSRF、`X-Filename` 自定义头与 `Content-Length` + 流式 20 MiB 有界读取，`POST /api/chat` 与 `/api/chat/stream` 严格限定 `attachments` 仅可引用 `data/workspace/uploads/` 普通文件，`GET /api/workspace/file` 强制鉴权、逐段拒软链/硬链/FIFO/`data/config`/`data/memory` 并下发 `Content-Disposition: attachment`、`X-Content-Type-Options: nosniff`、`Cache-Control: private, no-store`、`Content-Security-Policy: default-src 'none'; frame-ancestors 'none'` 且将 HTML/SVG/XML 降级为 `application/octet-stream` 杜绝存储型 XSS，前端文件芯片与下载卡片全程纯 `textContent` 渲染零 DOM XSS），下发 CSP / `nosniff` / `DENY` 响应头，支持 [web_auth.py](../personal_assistant/assistant/web_auth.py) 的 10 分钟一次性 `#t=` 登录票据（默认 600 秒，支持 `--ticket-ttl` 调整；前端即时 `history.replaceState` 清除 URL 片段，后端原子换取 `HttpOnly; SameSite=Lax` Cookie 并销毁票据防重放，同步兼容恒定时间 Bearer Token）；内置零配置首次填 Key 引导、Telegram 连通测试与热启停管理（`/api/telegram*`，留空保留已存 Token）、`WATCH.md` 防软链 64KB 原子编辑与待看/定时任务面板（`/api/watch*`、`/api/jobs*`），并与 [scripts/telegram_bot.py](../scripts/telegram_bot.py) 共用 `install_graceful_shutdown` 实现异步信号安全 `SIGTERM` 优雅退场；`AssistantApp` 与 `build_app()` 支持通过 `user_config_dir` / `MY_HELPER_USER_CONFIG` 将可写用户凭据目录（如 `data/config`，保存时拒绝符号链接并以 `0700` 目录 + `0600` 文件落盘 `models.dsl`/`models.json`/`telegram.json`）与 `0555` 只读 `config/tools.json` 彻底解耦（未设置时回退 `config_dir` 保持宿主机默认行为）；零依赖 Telegram 通道（[telegram_client.py](../personal_assistant/assistant/telegram_client.py)、[telegram_bot.py](../personal_assistant/assistant/telegram_bot.py)、[proactive_runtime.py](../personal_assistant/assistant/proactive_runtime.py)、[scripts/telegram_bot.py](../scripts/telegram_bot.py)）基于纯标准库 `getUpdates` 长轮询，[proactive_runtime.py](../personal_assistant/assistant/proactive_runtime.py) 的 `ProactiveRuntime` 支持零配置空闲启动、`test_connection` 非侵入连通测试、运行期 `configure_and_apply` 原子保存与热启停/热切换 `TelegramBotRunner` + `SchedulerDaemon` + 可选 `WatchDaemon` 三守护，以及并发无阻断广播 `request_stop()` 毫秒级回收阻塞长轮询与启动期 `getMe`；强制单人 `TELEGRAM_ALLOWED_CHAT_ID` 白名单、令牌与代理账密全链路脱敏、持久化 `update_offset` 与 `telegram.json` 损坏 fail-loud，以及隔离后台回合（[background_turn.py](../personal_assistant/assistant/background_turn.py)：仅显式 `push_message` 先送达后投影为 `source='proactive'`，禁止无人值守写长期记忆、规则或创建/取消定时任务，主对话忙时自动让位）；轻量值班员（[watchman.py](../personal_assistant/assistant/watchman.py)）全程 `tools=()` 严格只读、对 `<untrusted-events>` 执行闭合标签消毒防提示词注入、JSON 解析失败或上游报错绝不前进事件游标，并在静默时段（北京时间 23:00–08:00）或触达每日唤醒上限（默认 5 次，持久化跨重启不重置）时确定性将 `wake` 降级为 `inbox` 避免夜间或高频骚扰；统一观察源（[watch_store.py](../personal_assistant/assistant/watch_store.py)、[watch_collectors.py](../personal_assistant/assistant/watch_collectors.py)）全链路先校验符号链接（含悬空链接）再查存在性、默认关闭脚本探针执行并强制 `python -I` 隔离模式 + `PYTHONSAFEPATH=1` + 属主匹配与 `chmod +x`（阻断 LLM `write_file` 同目录 `sys.path[0]` 劫持与覆写提权）、剥离探针凭据/代理/`PYTHON*` 环境变量并按进程组超时强杀、RSS/Atom 解析拒绝 `DOCTYPE`/`ENTITY` 防 XXE 并复用 [shared/net_http.py](../personal_assistant/shared/net_http.py) 执行公网 DNS Pinning 防 SSRF；密钥配置文件纳入 `.gitignore` 并以 `0600` 权限原子写入。
5. **操作系统 / 内核级只读 Docker 沙箱与多架构预构建分发（第二道防线）**：根目录 [Dockerfile](../Dockerfile)、[.dockerignore](../.dockerignore)、[compose.yaml](../compose.yaml) 与极简开发者叠加配置 [compose.dev.yaml](../compose.dev.yaml) 在应用层护栏之外叠加 Linux 内核硬隔离——纯 `python:3.12-slim-bookworm` 镜像仅装 `ca-certificates`、`tzdata`、`git` 与 `curl`（零第三方 Python 包，附标准 OCI `org.opencontainers.image.*` 标签），源码目录与内置 `/app/config` 设为 `chmod -R a=rX` 只读，`.dockerignore` 与显式文件 `COPY` 双重阻断 `.env`、`config/models.*`、`data/`、`.git/` 进入镜像层；由 [.github/workflows/docker-publish.yml](../.github/workflows/docker-publish.yml) 基于 Buildx + QEMU 自动构建并发布 `linux/amd64` + `linux/arm64` 双架构镜像至 `ghcr.io/geng628/my-helper:latest`（最小权限 `packages: write` 仅限作业级，PR 阶段禁登录/禁推送执行真实双架构 dry-run 验真）；默认入口为 `scripts/web_chat.py --host 0.0.0.0 --port 8765 --require-auth --enable-proactive`（支持 `--ticket-ttl` 自定义一次性登录票据有效期，默认 600 秒即 10 分钟；`MY_HELPER_USER_CONFIG=/app/data/config`，`HEALTHCHECK` 免代理直探 `http://127.0.0.1:8765/api/auth/status` 与 `/app/data` 可写）；[compose.yaml](../compose.yaml) 作为零克隆单文件部署入口直接拉取 `${MY_HELPER_IMAGE:-ghcr.io/geng628/my-helper:latest}` 且不含本地 `build:` 段，在默认开启 `MY_HELPER_SANDBOX_SHELL: "1"` 的同时完整守住全部安全与运行态边界——非 root（`1000:1000` 或 `MY_HELPER_UID`/`MY_HELPER_GID`）、`read_only: true`、`cap_drop: [ALL]`、`no-new-privileges:true`、`/tmp` 启用 `noexec,nosuid,nodev` 内存盘、`mem_limit: 512m`、`pids_limit: 64`、`init: true`、`restart: unless-stopped`、默认命名卷 `data:/app/data`（免 `mkdir`、跨平台零权限坑）与仅映射宿主机回环 `127.0.0.1:${MY_HELPER_PORT:-8765}:8765`（宿主机 `$HOME`/`~/.ssh`/`.env` 文件绝不挂入）；贡献者需要从本地源码构建时通过 `docker compose -f compose.yaml -f compose.dev.yaml up -d --build` 叠加 [compose.dev.yaml](../compose.dev.yaml)（仅声明 `build:` 与本地镜像名 `my-helper-v2:local`，零重复安全字段）；GitHub Actions Linux CI 的 `docker-sandbox` 任务同步校验空目录孤立解析 `compose.yaml`、叠加解析 `compose.dev.yaml`，并在 `--network=none` 实容器内全链路验真五项能力位全零、`NoNewPrivs=1`、`EROFS`、`noexec /tmp`、`git`/`curl` 就绪、`MY_HELPER_SANDBOX_SHELL=1` 下 `run_command` + `edit_file` + `send_file` + `/api/uploads` + `/api/workspace/file`（含阻断 `../config/models.dsl`）+ 脱敏 `get_runtime_status` 实跑、零配置启动、`--login-url` 换 Cookie、网页写 `0600 /app/data/config/models.dsl`、更新 `WATCH.md` 与 `SIGTERM` 4 秒内优雅停机。

---

## 六、已知工程取舍

- **跨轮历史剥离工具轨迹**：跨轮对话历史仅持久化 `user` 与 `assistant` 文本，剥离轮内 `tool_calls` 与原始 `tool` 观察以控制 Token 与保护缓存前缀；代价是若上轮工具细节未写入回复正文，追问时模型需重新调工具读取。
- **工作区写文件不做跨文件事务回滚**：回合中断仅回滚未提交问答对与 `turn_tag` 暂存事实，已落盘的 `write_file` / `save_study_card` 属于即时写入，覆盖模式依赖 `data/workspace/.backups/` 时间戳备份恢复。
- **零依赖词面检索上限**：主线优先使用零外部依赖的中英双语分词 + SQLite FTS5 BM25，单跳事实与显式时间线延迟仅数毫秒且完全可解释；面对零共享词同义改写与跨文档隐式多跳检索存在明确词面上限，如需向量/混合检索可通过 `RetrieverProtocol` 外挂独立插件。
- **记忆域检索插件的白名单耦合**：8 个通用插件文件与 `assistant/` 完全零耦合，唯独 `plugins/fts5_retriever.py` 按设计保留对 `assistant.memory` 与 `assistant.memory_lifecycle` 的记忆契约依赖，并由 AST 守卫严格锁死不外扩。
