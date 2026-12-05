# My Helper v2 架构基线、工程权衡与演进日志（跨模型交接文档）

> 本文档按「当前架构快照 → 关键工程权衡（ADR） → 真实排坑与红队修复档案 → 同口径评测总账 → 近期迭代明细」组织。
> 新会话或切换模型后，先通读本文件第 1–4 节、[architecture.md](architecture.md) 与根目录 [AGENTS.md](../AGENTS.md)，即可准确掌握最新代码状态与设计边界。

---

## 一、当前架构快照与核心不变量（最新主干基线）

1. **零第三方运行依赖**：生产代码仅使用 Python 3.12+ 标准库（`urllib`、`http.client`、`sqlite3`、`threading`、`http.server`、`shlex`、`ipaddress`、`unicodedata` 等）；`pytest` 仅作开发测试依赖。
2. **共享底座与三层单向依赖漏斗（`shared/` + `ai ← agent ← assistant`）及 Layer 1 Pi ch04 三层翻译架构**：
   - `personal_assistant/shared/`（共享零向上依赖底座）：绝不依赖 `ai/`、`agent/`、`assistant/` 或 `evals/`（同时 `ai/` 与 `agent/` 也绝不导入 `shared/`），承载跨层与通用插件复用的纯标准库原语：`primitives.py`（零内部依赖）、`output_truncation.py`（TOAST 双重行数/字节上限截断分页与 `read_markdown` 按行分页，仅依 `shared.primitives`）、`files_policy.py`（APFS Unicode/Inode 文件隔离，零内部依赖）、`text_search.py`（双语分词与检索阈值校验，支持 `C++`/`C#`/`g++`/`F#` 与短连字符复合词，零内部依赖）与 `net_http.py`（防 SSRF 公网 URL/IP 校验、DNS Pinning 直连与可中断有界 `read1()` 读取，零内部依赖，供 `web_tools.py` 与 `watch_collectors.py` 共用）；
   - `personal_assistant/ai/`（Layer 1，零向上依赖）：
     - **第二层·事件与契约协议层**（`protocol.py`，零内部依赖）：厂商中立的 `Context` / `Message`（`UserMessage`、`AssistantMessage`、`ToolResultMessage`）/ `ToolSchema` / `ToolCall`、12 种规范流式事件（`StreamStart`、`TextStart/Delta/End`、`ThinkingStart/Delta/End`、`ToolCallStart/Delta/End`、`StreamDone`、`StreamError`）、协同取消原语（`AbortSignal` / `AbortController` / `StreamAbortedError`）、`ThinkingLevel` + `clamp_thinking_level`、`CacheRetention`、`ModelProfile`（单一路由键 `api`，含 `max_tokens` 与可选 `context_window`，拒绝废弃 `provider`）、`ModelsConfig.roles`、翻译器宪法 `ApiProvider` 与前台句柄协议 `ModelInvoker`；
     - **第一层·统一前台与通讯录**（`registry.py`，仅依 `protocol.py`）：`stream()` / `stream_simple()` / `complete()`、`ApiProviderRegistry`（支持 `copy()`/`snapshot()`/`restore()`）、`ModelClient`（线程局部 `last_usage`）/ `NoopModelClient` 与 `from_model_profile()` / `from_env()`（支持 `LLM_CONTEXT_WINDOW`）；
     - **第三层·原生协议翻译器**（`providers/`）：共享 `http.py`（重试、429 `Retry-After`、密钥脱敏、协同取消套接字打断、通用 `iter_sse_events`）+ 四大原生翻译器 `openai_completions.py`（`openai-completions`）、`openai_reasoning.py`（`openai-reasoning`，DeepSeek Reasoner / R1 推理方言）、`anthropic_messages.py`（`anthropic-messages`）、`google_genai.py`（`google-generative-ai`），导入期自动注册；接入全新模型厂商只需 1 个 `ApiProvider` 翻译器 + 注册 + `models.dsl` 的 `api` 字段；
     - **中立 KV Cache 观测**（`cache.py`）：基于中立 `serialize_context` 与 `TrackingModelClient` 按会话统计本地前缀复用率、服务端缓存命中率、三元输入账本（`cache_read_tokens` / `cache_write_tokens` / `uncached_input_tokens`、写入复用比 `cache_write_utilization` 与单次调用未命中增量 `uncached_tokens_per_call`）及失配段归因，跨厂商热切换统计连续且遇 `StreamError` 不污染指标。
   - `personal_assistant/agent/`（Layer 2）：仅依赖 `ai/`（零依赖 `shared/`/`assistant/`/`evals/`），彻底清除 OpenAI 字典渗透（无 `to_openai_schema`/`to_openai_dict`/`extract_tool_calls`）；包含中立 `Context` 驱动的单层 ReAct 循环（`iter_react` / `run_react`，`done.reason != "toolUse" or not assistant_msg.tool_calls` 自然结束、遇 `StreamError` 透传退出，支持单步 `convert_to_llm: ContextTransformer`、三阶段并发批调度与 `before_tool_call` / `after_tool_call` 钩子）、纯值对象工具递进类型（`Tool(ToolSchema)` + `ToolExecutionResult` + `PreparedToolCall` + `bind_tool_context`，5 步垂直工具流水线与真结构化 `is_error`，`ToolRegistry.schemas()` 仅导出中立签名）与零业务字段 `PluginContext` 五大插件主板插槽（`Plugin(ABC)`），零业务路径、插件名或配置段硬编码；
   - `personal_assistant/assistant/`（Layer 3）：个人与学习助手业务编排层——对话/批次零依赖底座（`common.py`）、SQLite 双独立游标与消息溯源存储（`db.py`：`messages.source`、`session_consolidations` 写游标与 `session_compactions` 读游标及 `retry_failures`/`degraded` 降级保护）、Markdown 记忆与内置零索引 `LinearRetriever` 兜底（`memory.py` / `linear_search.py` / `memory_lifecycle.py` / `builtin_tools.py`）、Layer 3 工具扩展定义与展示目录（`tool_definitions.py`）、上下文与 KV Cache 装配引擎（`context.py` / `prompts.py`）、外层回合预算护栏（`turn_guard.py`：`GuardedTurnLLM`）、有界会话互斥锁与取消表（`session_runtime.py`：`SessionRuntime`）、共享后台会话调度（`bg_runner.py`）、读写彻底解耦的后台记忆沉淀（`consolidator.py`）与动态红线会话压缩（`compactor.py`）、隔离后台回合与显式推送原语（`background_turn.py`）、候选提交持久化定时调度器与非阻塞守护线程（`schedule_store.py` / `scheduler.py`）、透明 Markdown 观察工作区与四类统一事件采集器（`watch_store.py` / `watch_collectors.py`）、严格只读轻量值班员与每日 21:30 复盘守护（`watchman.py`）、零依赖可中断 Telegram 双向通道（`telegram_client.py` / `telegram_bot.py`）、总配置装配（`commands.py`）、统一编排（`app.py`）及终端入口（`cli.py`）；
   - 顶层 `evals/` 与 `plugins/`、`tests/` 平级；[../tests/test_architecture.py](../tests/test_architecture.py) 强制执行全套架构守卫：三层漏斗与 `shared/` 零向上依赖、`ai/` 内部三层解耦、`consolidator`/`compactor` 零互导、`evals/` 双向隔离、**`plugins/` 全量 AST 与干净子进程隔离**（8 个通用插件文件零依赖 `assistant`，仅 `plugins/fts5_retriever.py` 精确白名单放行 `assistant.memory` 与 `assistant.memory_lifecycle`）、`config/tools.json` 配置单源默认不变式、上层零 OpenAI 方言/双轨符号及四棵非测试目录树零 `# type: ignore`。
3. **五大主板插件插槽与生命周期**：
   - Slot 1 `Tool`（`plugins/tools/plugin.py` 扫描命名空间子包 `custom_tools`、`shell_tools`、`web_tools`、`history_tools`、`study_tools`，单轨消费主板注入的配置与 `data_root`）；
   - Slot 2 `RetrieverProtocol`（`plugins/fts5_retriever.py`，未挂载时由 `LinearRetriever` 兜底）；
   - Slot 3 `ConfigCompilerProtocol`（`plugins/models_dsl.py`，支持 `api`/`reasoning`/`max_tokens`/`context_window`/`cache_retention` 及 `anthropic`/`gemini`/`deepseek-reasoner` 等内置预设，`render` 采用显式强类型具名参数，核心参数对齐纯通用协议、扩展参数收敛于插件侧）；
   - Slot 4 `ApiProvider`（直接复用 Layer 1 宪法，供外部/私有协议插件通过 `PluginContext.register_provider()` 零核心改动扩展，由 `ToolsConfig.build_provider_registry()` 与内建四大翻译器合并为应用级隔离副本）；
   - Slot 5 `ObserverProtocol`（`plugins/telemetry.py`，显式字段累加与有界 MRU 会话账本，遇 `StreamError` 或 `turn_aborted` 自动清理在途态）；
   - 所有插件在启动期仅执行一次 `initialize()`，零跨插件横向导入，并在 `AssistantApp.close()` 时经 `terminate_all()` 统一释放资源。
4. **纵深安全与测试隔离基线**：
   - 文件层：零内部依赖的 `shared/files_policy.py` 执行 `NFKC + casefold()` + 零宽格式符剥离 + `protected_inodes(data_root)` 敏感目标 `(st_dev, st_ino)` Inode 校验（统一覆盖读写、`list_files` 与检索遍历），写权限严格收敛于 `data/workspace/`；
   - Shell 层：`shell=False`、隔离空 `HOME`、`find` 独立只读表达式白名单（不因 `--` 绕过且禁 `-L`/`-H`）、`ls`/`wc`/`rg` 边界加固、语法级逐子命令只读 `git` 白名单、`pytest` 强制限定 `tests/` 与 `--ignore=data`、1 MB 流式管道上限与 `os.killpg` 进程组强杀；
   - 网络与防注入层：直连 `http.client` + `socket.create_connection((pinned_ip, port))` + TLS SNI/证书校验防 DNS Rebinding（支持非 ASCII URL/IDNA 编码与每次阻塞读前刷新 socket 剩余截止超时，天然不读环境代理）、`allow_fake_ip` 默认关闭、同轮触发 `risk="network"` 工具后经 `before_tool_call` 硬性锁死 `save_rule`；
   - 单测与覆盖率门禁层：[../tests/conftest.py](../tests/conftest.py) 全局 `autouse` fixture 默认隔离宿主机 `.env`、`LLM_*` / `TELEGRAM_*` / 代理环境变量、`config/models.*` 与 `default_registry()`（当前确定性单测 `322 passed`，[../scripts/coverage_report.py](../scripts/coverage_report.py) 多线程语句覆盖率 `92.73%`，CI 强制 `>= 90%` 门禁并并行执行真实 Linux `docker-sandbox` 容器硬隔离实测，四棵非测试目录树 `# type: ignore` 均为 `0`）。

---

## 二、关键架构决策与工程权衡（ADRs & Trade-offs）

### ADR-1：保持纯净单层 `react.py` 核心循环，将安全预算下放至 Layer 3 `turn_guard.py` 的 `GuardedTurnLLM`
- **背景**：移除早期硬编码 `MAX_TOOL_ROUNDS = 4` 与 `tools=None` 强行总结后，内核回归自然终止，但在工具持续报错或参数被 `max_tokens` 截断时存在无限重试消耗费用与锁死会话的风险。
- **决策**：不在 Layer 2 `agent/react.py` 重新塞回业务计数器或中文降级文案，而是在 Layer 3 [../personal_assistant/assistant/turn_guard.py](../personal_assistant/assistant/turn_guard.py) 定义 `GuardedTurnLLM`（实现 `ModelInvoker`），在 `AssistantApp._run_stream_turn` 外层包装底层流式调用，实施单轮步数（`24`）、累计 Token（`250,000`）、墙钟（`180s`）、连续等价工具调用（`3` 次）与 `StreamDone.reason == "length"` 截断工具调用五项熔断（取消态优先），并记录单调非减 `peak_prompt_tokens` 供动态压缩红线消费。
- **权衡**：通用内核保持零侵入；直接绕过 `AssistantApp` 调用底层 `run_react()` 的外部调用方则需自行负责超时控制。

### ADR-2：独立 `ContextAssembler` 动静分离冻结前缀，跨轮仅持久化问答正文（剥离轮内工具轨迹）
- **背景**：个人伴读场景多轮连续追问频繁，若每轮动态改写 `system` 提示词（如混入日期或滚动摘要）或把上轮几千字网页/命令原始 `tool` 观察全量重放进历史，会迅速撑爆上下文并破坏服务端 Prefix Caching。
- **决策**：由独立模块 `assistant/context.py`（`ContextAssembler`）按变化频率分层组装：纯静态/低频 `system_prompt` 按 5 分钟空闲 TTL 冻结（热聊死锁、空闲免费刷新），日期通过 `format_user_envelope()` 随用户消息定格，前情摘要经 `<system-reminder>` 信源隔离后置于 `messages` 头部；`StateStore.messages` 仅保存每轮 `user` 与 `assistant` 最终回复，跨轮剥离中间 `tool_calls` 与 `ToolResultMessage` 观察。
- **权衡**：实测多轮服务端 KV Cache 命中率稳定在 `87%–93%+`（`kv-cache-efficiency` 终轮 `93.39%`），大幅节省输入 Token；代价是若上一轮工具返回的细枝末节未被助手写进回复正文，下一轮追问该细节时模型需重新调用读取工具。

### ADR-3：成对原子落库、单锁上下文快照与分层回滚语义
- **背景**：流式输出中途断网若残留单条 `user` 消息会引发后续推理模型连续同角色 HTTP 400；而分两次查询 `session_compactions` 与 `active_messages` 在后台压缩并发提交时会出现窗口断层。
- **决策**：`StateStore.append_turn` 在单事务内成对写入问答消息（只追不删）；`get_context_snapshot` 在单把锁内原子读取 `(compaction, active_messages)` 二元组（快照上界由 `max_message_id()` 提供）。
- **权衡与边界**：回合遇 `StreamError` 或异常中断时，未完成的问答对不会入库，`remember_fact` 的 `(turn#<tag>)` 暂存行会在流生成器的 `finally` 分支自动回滚清理并广播 `turn_aborted` 清理在途遥测；但回合内已执行的 `write_file` 与 `save_study_card` 属于即时工作区文件写入，不做跨文件事务回滚（覆盖模式依赖 `data/workspace/.backups/` 时间戳备份恢复）。

### ADR-4：前后台双模型分槽、粘性按块裁剪与沉淀指数退避
- **背景**：推理模型（如 `deepseek-reasoner`）在复杂多步推理上准确率更高，但后台输出 JSON 摘要与记忆操作时消耗大量思维链输出 Token；此外后台沉淀若遇上游故障，固定 `20` 条历史截断会导致超出窗口的未压缩消息从上下文中暂时不可见，而超窗后逐条滑窗会每轮击穿历史前缀缓存。
- **决策**：`models.dsl` 支持 `consolidator` 独立轻量模型槽位；`context.py` 的 `select_chunked_history()` 在 `60` 条 / `24,000` 字符上限内保持队头纹丝不动，超限时按会话粘性 `floor_id` 整块切至目标水位（对齐首条 `user` 边界）；`BackgroundConsolidator` 按会话实施 `2s -> 4s -> ... -> 256s`（上限封顶 `300s`）指数退避，单批上限 `max_batch_messages=24`，在途 `(turn#...)` 暂存事实在 `memory_lifecycle.py` 存储层通过单点 `_is_inflight_turn_line` 原生隔离。

### ADR-5：零依赖词面检索（SQLite FTS5 + BM25）优先，保留 `RetrieverProtocol` 扩展口
- **决策**：主线采用零依赖中英双语分词 + SQLite FTS5 BM25，不内置重型本地向量模型依赖。
- **权衡**：单跳精确事实与显式时间线检索延迟仅数毫秒且可解释性强；但面对零词面重叠的同义改写与跨会话隐式多跳问题（如 LoCoMo Search 的 `multi-hop` 与 `open-domain` 子类）存在明确词面上限。

### ADR-6：对标 Pi ch04 落地三层模型调用翻译架构，彻底清除上层 OpenAI 字典渗透（`d833400`；`#93` 收编第 4 套内建推理翻译器）
- **背景**：早期 `ai/types.py` 与 `ai/client.py` 将 OpenAI Chat Completions 字典格式（`to_openai_schema`、`to_openai_dict`、`extract_tool_calls`、裸 `dict` 消息列表）直接暴露给 Layer 2 `react.py` 与 Layer 3 `app.py`/`consolidator.py`，导致接入原生 Anthropic Messages（`system` 块、`cache_control`、`tool_use`/`tool_result`、带签名 `thinking`）或原生 Google Gemini（`systemInstruction`/`contents`/`parts`/`functionDeclarations`/`functionResponse`）时阻力极大且无法跨厂商热切换。
- **决策**：采取**零兼容一次性切换**，按 Pi ch04 将 `personal_assistant/ai/` 拆为 `protocol.py`（中立 `Context`/`Message`/`ToolSchema` + 12 种规范流事件 + `ApiProvider` 宪法）← `registry.py`（`stream`/`stream_simple`/`complete` 统一前台 + `ApiProviderRegistry` 通讯录 + `ModelClient`）← `providers/`（共享 `http.py` + OpenAI / DeepSeek 推理 / Anthropic / Gemini 四大原生翻译器）；`ModelProfile` 与 `models.dsl` 统一使用单一路由键 `api`，Layer 2 Slot 4 直接复刻 `ApiProvider`。
- **收益与权衡**：同一条对话轨迹可在中途跨 4 种异构协议无损热切换，新增第 5 套任意私有协议仅需编写 1 个 `ApiProvider` 翻译器 + 1 行注册 + `models.dsl` 配置，上层 `agent/`、`assistant/`、`cache.py`、`telemetry.py` 均 0 行改动；代价是废弃旧 `provider` 字段与 OpenAI 字典接口（单轨零双轨包袱）。

---

## 三、典型排坑根因与红队修复档案（防重踩清单）

1. **`MEMORY.md` 逐轮改写击穿 KV Cache（`7f32529`）**：早期每次 `remember_fact` 直接追加 `MEMORY.md`，导致系统前缀每轮变化、缓存命中率接近 0%。改为 `MEMORY.md` 限长索引会话内冻结 + `facts.md` 按需检索。
2. **`facts.md` 幽灵裸行导致过期事件复活（`be1325b`）**：后台沉淀把事件带 `(until: YYYY-MM-DD)` 写入主题文件后未清理 `facts.md` 中的原始裸句。新增 `prune_raw_facts_for_batch()` 自动按批次消息 ID 与文本重叠清理已吸收裸行。
3. **模型在 `replace.new` 中复读旧时间戳（`f08b187`）**：沉淀输出常自带 `[YYYY-MM-DD]` 造成双时间戳落盘。新增 `clean_memory_body()` 正则剥离复读前缀。
4. **Python 3.14 动态加载 `@dataclass` 插件崩溃（`5dbed3f`）**：`exec_module` 前未写入 `sys.modules[module_name]` 导致注解反射失败；改为执行前先登记、异常时回滚移除。
5. **`list_files("data/memory")` 暴露 `archive/` 目录（`1343b0d`）**：模型通过列目录绕过热检索过滤直读已过期事件；改为默认隐藏 `archive/`，仅显式传 `root="data/memory/archive"` 时开放。
6. **极小语料（`N < 10`）下 SQLite FTS5 `bm25() == 0` 漏召回（`d2e20e3`）**：原生 IDF 公式在 2 行文档命中 1 行时输出 `0.0`；改为仅在语料块数 `>= 10` 时启用 `min_bm25_score` 门控。
7. **`Path.rglob().resolve()` 拖慢检索延迟（`d2e20e3`）**：272 个文件每次查询触发大量 `lstat` 占去 80% 耗时；改用 `os.scandir` 遍历后 LoCoMo 单题检索耗时由 ~29 ms 降至 ~9–14 ms。
8. **流前预写 `user` + 异常 `DELETE` 制造内存 FTS5 幽灵索引（`932a72c9`）**：`history_tools` 以 `(max_id, total_count)` 判断增量同步，删行重插会导致缓存失步；彻底改为流完成后 `append_turn` 单事务成对只追不删。
9. **macOS APFS Unicode 大小写折叠绕过路径黑名单（`1ad1e0d`）**：APFS 将拉丁长 s `ſ`（U+017F）折叠为 `s`，旧版仅做 `.lower()`（`'ſtate'.lower() == 'ſtate'`），实测 `ls data/ſtate` 与 `cat config/modelſ.json` 可绕过敏感段黑名单；修复为剥离 `Cf` 格式符 + `NFKC` + `.casefold()`（`'ſ'.casefold() == 's'`）并叠加受保护文件 `(st_dev, st_ino)` 硬链接/软链接拦截（经全量 111 万 Unicode 码点对 APFS 实测验证）。
10. **`git branch` 写操作与裸 `<blob>`/`<tree>` 历史泄密（`1ad1e0d`）**：旧版仅放行 `git` 子命令名而未逐子命令锁死写标志，导致 `git branch -D` 可删分支、`--edit-description` 拉起编辑器挂起，且 `git show <blob>` 或 `git diff 4b825dc6... HEAD`（Git 内置空树 SHA）可读取历史提交中的敏感文件；修复为逐子命令严格只读参数白名单、`git diff` 自动注入 `:(exclude,glob,icase)` 负向排除、隔离空 `HOME` 与 `os.killpg` 整组回收。
11. **`urllib` 二次 DNS 解析重绑定与默认 Fake-IP 放行风险（`1ad1e0d`）**：校验阶段与实际建连各自解析 DNS 存在 TOCTOU 窗口，且默认走系统环境代理并放行 `198.18.0.0/15`；修复为直连 `http.client` + `socket.create_connection((pinned_ip, port))` + TLS SNI/证书校验（天然禁代理）、`allow_fake_ip` 默认改为 `False` 并补齐 NAT64/6to4/Teredo 校验。
12. **间接提示词注入持久化篡改 `rules/`（`1ad1e0d` + `1b421d2`）**：恶意网页可诱导模型调用 `save_rule` 写入全局系统提示词；修复为同轮调用任何 `risk="network"` 工具后经 `turn_ctx["untrusted_tool_seen"]` 硬性锁死 `save_rule`。
13. **评测 Judge 提示词混入测试集人物实体与短词子串误判（`c761c81`）**：早期 `memory_eval.py` 的 `JUDGE_SYSTEM_PROMPT` 针对 LoCoMo 失败题写死测试集人物示例（`Caroline` / `Melanie`），且期望词匹配对 `"Go"` 使用普通子串包含可误中 `"Google"`；已清除全部具名示例升级为 `JUDGE_PROMPT_VERSION = "v2-neutral"`（记录 `prompt_sha256`），并于 Wave 7（`#84`）统一为全长度纯 ASCII 词/数字字符边界匹配。
14. **`find --` 绕过表达拦截、检索 Inode 盲区与 FTS5 高频主题词归零（`19f2595`）**：旧版通用参数扫描遇 `--` 停止检查选项导致 `find . -- -exec ...` 绕过拦截，且 `list_files`/检索遍历未核验硬链接 Inode；同时 FTS5 在高频主题词跨多文档命中时 IDF 钳位到 `~1e-6` 触发 `min_bm25_score` 漏召回，且回合异常中断未清理 `TelemetryObserver._in_flight`。修复为独立 `_validate_find_args` 只读白名单、`FilesPolicy.protected_inodes` 全链路拦截、FTS5 `coverage >= 0.6` 正值托底以及异常退出广播 `turn_aborted`。
15. **实网异构线协议细节陷阱（`d833400`）**：Gemini 拒绝零参数工具携带空 `OBJECT.properties`（返回 HTTP 400）；Anthropic `message_delta.usage` 会对输入/缓存字段传 `null`，若直接覆盖会抹零 `message_start` 的真实缓存命中数，且 Anthropic 严格禁止空 `text` 块与无签名 `thinking` 块。修复为 Gemini 零参工具省略 `parameters` 字段、Anthropic 仅在非 `null` 时更新计数、跨协议翻译自动跳过无签名 `ThinkingBlock` 且绝不发空文本块。

---

## 四、Benchmark 演进总账（均绑定 Git SHA 与评测口径）

### 1. 离线检索评测（确定性，零 API 调用）

| Commit | 检索后端 | 仓库内回归集 `sample_cases.jsonl`（40 题） | 外部公开集 `LoCoMo Search`（ACL 2024，200 题 / 272 篇 `.md`） |
| --- | --- | --- | --- |
| `552863d` | `linear` | 通过 `32/40 (80.0%)`；Recall `96.6%`，MRR `0.908`，负例干净度 `63.6%` | 通过 `57/200 (28.5%)`；Recall `42.75%`，MRR `0.3587` |
| `d2e20e3` ~ `1b421d2` | `fts5_bm25` | 通过 `38/40 (95.0%)`；Recall `94.83%`，MRR `0.9483`，Quote `94.83%`，负例干净度 `100%` | 通过 `105/200 (52.5%)`；Recall `68.51%`（`single-hop` `94.0%` / `temporal` `92.0%` / `open-domain` `44.2%` / `multi-hop` `43.9%`），MRR `0.6221`，Quote `60.17%` |

### 2. 真实模型多轮记忆评测（区分历史 `v1` Judge 与去泄漏 `v2-neutral` Judge）

> **口径备忘**：
> - `LongMemEval_oracle`（`70/500` 或早期 `35/500`，`seed=42`）仅含证据会话，测多会话提炼与时序问答准确率，不含海量无关会话检索；
> - `LoCoMo Memory`（100 题）全部出自单段含 19 个会话的长对话 `conv-26`（`shared_setup` 共享一次沉淀后逐题隔离问答）。

| Commit | Judge 版本 | `memory_scenarios.jsonl`（16 场景，开发回归集） | `LoCoMo conv-26`（100 题，单段 19 会话长对话） | `LongMemEval_oracle`（证据会话分层抽样） | 关键说明 |
| --- | --- | --- | --- | --- | --- |
| `cffbf26` | `v1` | `deepseek-chat`：`13/16 (81.25%)`，KV 60.4% | — | `10/14 (71.43%)`（早期 14 题子集） | 初始多轮记忆基线 |
| `dba72a3` / `16ebd78` | `v1`（含 LoCoMo 具名示例） | `deepseek-chat`：`16/16`；`deepseek-reasoner`：`15/16` | `deepseek-chat`：`84/100 (84.0%)`，95% CI `[75.6%, 89.9%]` | `35/500` 子集（固定 `deepseek-chat` Judge）：`deepseek-chat` `30/35 (85.7%)`，CI `[70.6%, 93.7%]`；`deepseek-reasoner` `34/35 (97.1%)`，CI `[85.5%, 99.5%]` | `reasoner` 输出 Token 增至约 `4.2×`，推动前后台 `consolidator` 双模型分槽；`n=35` 置信区间重叠 |
| `f039de1`（Wave 4 合流） | `v1` | `deepseek-chat`：`15/16 (93.75%)`，KV 命中 `82.37%`，输出 Token `9,919` | — | — | 精简默认参数 `required` 后输出 Token 较 `623f357`（`12,674`）下降 `21.7%`；唯一未过项为 `企业微信` 未命中缩写 `企微` |
| `1b421d2`（Wave 5 合流） | **`v2-neutral`**（`sha256=08e7c0adcb56`，零测试集实体） | `deepseek-chat`：`15/16 (93.8%)`，CI `[71.7%, 98.9%]`，KV 命中 `81.31%`，前缀复用 `92.91%` | `deepseek-chat`：`80/100 (80.0%)`，CI `[71.1%, 86.7%]`（`adversarial` `19/22`、`single-hop` `19/22`、`multi-hop` `17/22`、`temporal` `16/21`、`open-domain` `9/13`） | **`70/500` 扩充子集**（每类 10 题，`deepseek-chat`）：`63/70 (90.0%)`，CI `[80.8%, 95.1%]`（`abstention`/`single-session-user`/`assistant` 各 `10/10`，`temporal-reasoning` `7/10`） | 彻底剥离评分提示词泄漏后，LoCoMo 较旧 `v1` 回落 `4` 题，LongMemEval 在双倍样本量（70 题）且零具名提示下拒答类 `10/10` 全过 |

---

## 五、分阶段演进里程碑与近期迭代记录

### 5.1 历史演进归档索引（早期里程碑至 `2026-12-01` / Issue `#119`）

> 为控制主日志体积，早期起步至 `2026-12-01` 的完整历史记录已无损归档至 [archive/dev-log-2026-11.md](archive/dev-log-2026-11.md)（共涵盖以下阶段）：
> - 早期至中期核心里程碑（`8ea727e` ~ `623f357`：Step 1–4、Markdown 记忆生命周期、SQLite FTS5 + BM25、三层漏斗与插件主板、学习卡片与双模型分槽）
> - `2026-11-26` ~ `2026-11-27`：插件正交解耦与参数推断（`#68`/`#69`）、红队安全闭环与 `v2-neutral` 评测去泄漏（`#72`/`#73`/`#74`）、单轨去双轨提纯（`#79`/`#80`/`#83`/`#84`）、Pi ch04 三层协议翻译重构与 `OpenAIReasoningProvider` 收编（`#87`/`#89`/`#91`/`#93`）
> - `2026-11-27` ~ `2026-12-01`：全链路 KV Cache 动静分离升级与生产加固（`#95`/`#113`）、并行只读工具（`#97`）、全链路协同取消（`#99`）、ch05 三层工具流水线与结构化 `is_error`（`#115`）、TOAST 双重截断与 `read_markdown` 按行分页（`#117`）、记忆沉淀写路径与会话压缩读路径 Day-1 解耦（`#119`）

---

### [2026-12-04] 模糊测试、差分 Oracle 与故障注入套件及 3 项真实根因修复（Issue `#121`，待提交）
- **背景与目标**：补充针对双游标状态机、有界缓存统计、FTS5 与线性检索引擎、安全解析边界、掉电写盘自愈与中止回滚的自动化压测与差分验证；同步闭环测试发现的 3 处真实内核/插件缺陷，并落地零第三方依赖多线程语句覆盖率统计工具。
- **核心改动**：
  - **3 项根因修复与单源收口（[../personal_assistant/assistant/memory_lifecycle.py](../personal_assistant/assistant/memory_lifecycle.py)、[../plugins/fts5_retriever.py](../plugins/fts5_retriever.py)、[../personal_assistant/shared/text_search.py](../personal_assistant/shared/text_search.py)）**：
    - 新增单一事实来源 `extract_until_date(line)`（结构化 `[vN]` 条目仅在前缀元数据区匹配 `(until: YYYY-MM-DD)`，旧格式兼容匹配前缀或行尾），消除正文引用 `(until: 2020-01-01)` 误触发永久记忆过期及劫持 `parse_memory_bullet`；移除 `fts5_retriever.py` 重复 `_extract_until_date` 改为直接复用；
    - 修复 `apply_topic_operations` 在主题文件已落盘但 `MEMORY.md` 索引写入前崩溃时，重试因 `not changed` 提前返回导致的孤儿主题问题：检测到已存在非在途 `- ` 条目时先通过 `ensure_index_fn` 幂等自愈索引；
    - 在 `tokenize_text` 中对称支持符号后缀词（`C++`/`C#`/`g++`/`F#` 归一化为 `c_plus_plus`/`c_sharp` 等合法 FTS5 `tokenchars '_'` 词元）及短连字符复合词（如 `a-b` 补齐 `a_b`），修复静默零命中。
  - **永久 Fuzz / DiffTest / 故障注入套件与多线程覆盖率脚本（[../tests/test_fuzz_difftest_fault_injection.py](../tests/test_fuzz_difftest_fault_injection.py)、[../scripts/coverage_report.py](../scripts/coverage_report.py)）**：
    - 固定种子 `20261204` 新增 6 项确定性零 `sleep` 测试（约 `0.52s`）：250 步双游标状态机 Oracle 差分、400 步有界 `CacheMonitor` 差分与三元 Token 守恒、FTS5 vs 线性检索差分与恶意语法防御、8 大解析/安全边界 Fuzz、多主题写盘第 1–5 次 `OSError` 注入自愈及 `remember_fact` 中止回滚；
    - 新增纯标准库 `scripts/coverage_report.py`（`sys.settrace` + `threading.settrace` + AST 可执行语句行分析，准确计入后台工作线程与 `--fail-under` 门禁）。
- **验证与同口径对比（`a2cbd98` → 本次提交）**：
  - 单元测试：`249 passed → 255 passed`（`uv run pytest -v`，`13.69s` 100% 通过，含 `test_architecture.py` 与 `memory.py == 600` 行守卫）；
  - 多线程语句覆盖率（`uv run python scripts/coverage_report.py`）：`TOTAL_STMT_COV=92.14% (covered=7656/8309, miss=653)`（`bg_runner.py` `97.73%`、`memory_lifecycle.py` `94.40%`、`fts5_retriever.py` `94.03%`、`text_search.py` `88.30%`、`ai/cache.py`/`prompts.py`/`telemetry.py` `100.00%`）；
  - 离线检索（`fts5_bm25`）：`38/40 (95.0%)`（`mean_source_recall: 0.9483`、`mean_mrr: 0.9483`、`negative_clean_rate: 1.0`）；`scripts/demo.py --show-messages` 通过；AST 五树中文 `#` 注释缺失 `0`、四树 `# type: ignore` 为 `0`、文档相对链接断链 `0`；
  - 实模评测口径：本次聚焦确定性测试基础设施与检索/生命周期缺陷修复，未发起新实模 API 跑分，沿用 `9a9d000` / `1b421d2` 实模基线。
- **已知边界与下一步**：覆盖率统计基于 `sys.settrace`/`threading.settrace` 采集工作线程与主线程；`plugins/tools/custom_tools.py` 等少数工具分支及未连外网真实 API 路径留待按需补强或实模验收。

### [2026-12-04] 协议翻译器三项边缘缺陷修复、对抗性/多线程/跨重启 E2E 套件与 CI 90% 覆盖率门禁（Issue `#123`，待提交）
- **背景与目标**：针对四大 Layer 1 协议翻译器在极端畸形/负值/类型错位 SSE 分片下的健壮性、HTTP 传输层边界、并发生命周期竞态及跨冷重启全链路持久化闭环开展对抗性加固，并将多线程语句覆盖率 `>= 90%` 纳入 CI 强制门禁。
- **核心改动**：
  - **协议翻译器修复（[../personal_assistant/ai/providers/openai_completions.py](../personal_assistant/ai/providers/openai_completions.py)、[../personal_assistant/ai/providers/anthropic_messages.py](../personal_assistant/ai/providers/anthropic_messages.py)）**：
    - `extract_openai_usage` 移除 `if prompt_tokens > 0:` 条件，强制对任意非负输入执行 `cached_tokens = min(cached_tokens, prompt_tokens)`，确保负/零 `prompt_tokens` 场景仍严守三元 Token 守恒；
    - `OpenAICompletionsProvider.stream` 在初始化新工具槽前跳过 `id`/`name`/`arguments` 全空畸形分片（如 `{"index": "bad", "function": null}`），杜绝幽灵无名 `ToolCall`；
    - `AnthropicMessagesProvider.stream` 在 `content_block_start` 改用 `isinstance(..., str)` 校验文本/思考/签名/工具名字段，并在 `content_block_delta` 校验 `b_type`、缓冲区成员存在性与字符串类型，彻底消除类型错位 delta 引发的 `KeyError` 与 `str(123)` 污染。
  - **对抗性测试套件与 CI 门禁（[../tests/test_adversarial_providers_concurrency_e2e.py](../tests/test_adversarial_providers_concurrency_e2e.py)、[../.github/workflows/test.yml](../.github/workflows/test.yml)）**：
    - 固定种子 `20261204` 新增 4 项确定性零 `sleep` 测试：四大协议对抗 SSE Fuzz + Bug #1/#2/#3 不变量、`http.py` 边界/`Retry-After`/脱敏/`_abort_response`/`_post_with_retry` 重试路径、多线程并发 `AssistantApp` 竞态（含 `reload_llm`/`abort_turn`/双后台等待/游标与零 `.tmp-*` 守卫）以及跨冷重启端到端完整旅程（`9091 -> 9092` 冲突替换、`remember_fact` 中止回滚、压缩失败降级 + `【确定性降级窗口省略】`、`/refresh` 恢复、退出冲刷与冷重启工具查证）；
    - CI 新增 `Run multi-thread coverage gate (>= 90%)`（`uv run python scripts/coverage_report.py --fail-under 90`）。
- **验证与同口径对比（`55f243e` → 本次提交）**：
  - 单元测试：`255 passed → 259 passed`（`uv run pytest -v`，`14.54s` 100% 通过）；
  - 多线程语句覆盖率（`uv run python scripts/coverage_report.py --fail-under 90`）：`TOTAL_STMT_COV=92.61% (covered=7696/8310, miss=614)`（[../personal_assistant/ai/providers/http.py](../personal_assistant/ai/providers/http.py) `89.29%`、[../personal_assistant/ai/providers/anthropic_messages.py](../personal_assistant/ai/providers/anthropic_messages.py) `93.21%`、[../personal_assistant/ai/providers/openai_completions.py](../personal_assistant/ai/providers/openai_completions.py) `94.54%`、[../personal_assistant/ai/providers/openai_reasoning.py](../personal_assistant/ai/providers/openai_reasoning.py) `100.00%`）；
  - 实模评测口径：本次聚焦协议边缘修复、离线并发/跨重启测试与 CI 门禁，未发起新实模 API 跑分，沿用 `9a9d000` / `1b421d2` 实模基线。
- **已知边界与下一步**：全量离线测试、并发竞态与覆盖率门禁均已闭环；真实外网模型端点长连接流式表现仍以实模评测账本为准。

### [2026-12-04] 按模型 `context_window - reserve_tokens` 动态触发会话上下文压缩红线（Issue `#125`，待提交）
- **背景与目标**：原 `CompactionPolicy` 仅依靠固定 `40` 条 / `20_000` 字符阈值触发会话压缩，既无法保护 `moonshot-v1-8k` 等小窗口模型，也无法在开启 `reasoning` 深度思考或较大 `max_tokens` 时预留足额输出/思考预算；同时长系统提示词与多工具定义占用场景下，仅看消息文本易与服务端真实 `prompt_tokens` 脱节。
- **核心改动**：
  - **模型窗口字段与配置透传（[../personal_assistant/ai/protocol.py](../personal_assistant/ai/protocol.py)、[../personal_assistant/ai/registry.py](../personal_assistant/ai/registry.py)、[../plugins/models_dsl.py](../plugins/models_dsl.py)、[../personal_assistant/assistant/commands.py](../personal_assistant/assistant/commands.py)）**：`ModelProfile` 泛化 `_parse_optional_positive_int` 统一校验 `max_tokens` 与可选 `context_window`；`from_env` 支持 `LLM_CONTEXT_WINDOW`；`models_dsl` 抽取 `_parse_dsl_positive_int` 单点校验、支持 `context_window` 编译/渲染与主流预设默认窗口（覆盖默认模型名时不误套预设窗口）；`ToolsConfig.build_llm` 预设回退同步透传 `LLM_CONTEXT_WINDOW`（不覆盖显式设置）。
  - **动态红线预算与防陈旧观测单轨设计（[../personal_assistant/assistant/compactor.py](../personal_assistant/assistant/compactor.py)、[../personal_assistant/assistant/common.py](../personal_assistant/assistant/common.py)、[../personal_assistant/assistant/app.py](../personal_assistant/assistant/app.py)、[../evals/memory_eval.py](../evals/memory_eval.py)）**：`CompactionPolicy` 支持可选 `reserve_tokens` 与 `None` 上限纯动态模式并在 `__post_init__` 拒绝布尔与非法数值；新增 `compute_compaction_budget`（结合 `min(16384, window//4)` 与 `reasoning`/`max_tokens` 思考输出预留）与 `estimate_text_tokens`/`estimate_active_tokens`；`SessionCompactor` 单轨采用 `observe_prompt_tokens(..., compacted_until_id=...)`（256 会话 LRU + 防游标回退 + 压缩后清理防死循环 + 无 usage 文本估算回退 + 小窗口短轮次按 `select_turn_aligned_batch` 应急选批保留至少最新 1 轮）；`AssistantApp` 始终绑定前台 `ModelProfile`、随 `reload_llm` 热刷新、由 `_GuardedTurnLLM.peak_prompt_tokens` 记录多步 ReAct 峰值且中止不污染观测，并在 `/status` 展示实时 `context_window`/`reserve_tokens`/`redline_tokens`。
  - **TDD 测试与性质 Fuzz（[../tests/test_dynamic_compaction_redline.py](../tests/test_dynamic_compaction_redline.py)）**：覆盖配置校验与预设边界、200 组固定种子 `20261204` 单调性性质 Fuzz、小窗口应急选批/防陈旧循环/无 usage 回退/纯动态模式及多步峰值与工具在途中止端到端验证。
- **验证与同口径对比（`ed49652` → 本次提交）**：
  - 单元测试：`259 passed → 263 passed`（`uv run pytest -v`，含 `tests/test_architecture.py`）；
  - 多线程语句覆盖率（`uv run python scripts/coverage_report.py --fail-under 90`）：`TOTAL_STMT_COV=92.75% (covered=7825/8437, miss=612)`（[../personal_assistant/assistant/compactor.py](../personal_assistant/assistant/compactor.py) `95.93%`）；
  - 离线检索（`fts5_bm25`）：保持 `38/40 (95.0%)`、`negative_clean_rate=1.0`；`scripts/demo.py --show-messages` 通过；AST 五树中文 `#` 注释缺失 `0`、四树 `# type: ignore` 为 `0`、文档相对链接断链 `0`；
  - 独立只读减法 Code Review：`VERDICT: APPROVE`（`0 Blockers`）；
  - 实模评测口径：本次聚焦动态压缩红线机制与确定性测试，未发起新实模 API 跑分，沿用 `9a9d000` / `1b421d2` 实模基线。
- **已知边界与下一步**：动态红线在各模型预设与模拟场景均通过确定性测试与性质 Fuzz；真实长上下文外网 API 会话表现留待按需补跑实模多轮记忆基准；后续可执行轻量核心模块瘦身拆分（`app.py` / `common.py` / `memory.py`）。

### [2026-12-04] 拆分 AssistantApp 护栏/会话锁与流式主流程并给 memory.py 腾出余量（Issue `#127`，分支 `refactor/issue-127-slim-app-and-memory`）
- **背景与目标**：`app.py` 膨胀至 1069 行，将回合预算护栏、会话互斥锁/取消表与超长流式编排紧耦合在一起，难以独立单测与并发差分；同时 `memory.py` 达到 600 行恰好卡死 `tests/test_step3_memory.py` 的 `<= 600` 行守卫。本次以纯单轨重构（零兼容垫片、零重导出壳、零孤儿代码）完成高内聚拆分与独立测试加固。
- **核心改动**：
  - **Commit 1（`a1bcc9c`）— 抽离回合预算护栏（[../personal_assistant/assistant/turn_guard.py](../personal_assistant/assistant/turn_guard.py)）**：移入 `TurnBudgetExceeded`、`canonical_tool_args` 与 `GuardedTurnLLM`；复用 `common.require_positive_int` / `require_non_negative_float` 严格校验构造参数，守住 `steps >= 0`、`total_tokens >= 0`、`repeat_streak >= 0` 与 `peak_prompt_tokens` 单调非减不变式；单轨更新 `app.py` 与 `tests/test_step4_app.py`、`tests/test_cancellation.py` 导入路径。
  - **Commit 2（`9c6c454`）— 抽离会话锁与取消注册表（[../personal_assistant/assistant/session_runtime.py](../personal_assistant/assistant/session_runtime.py)）**：新增 `DEFAULT_MAX_SESSION_LOCKS = 256` 与 `SessionRuntime`，提供 `turn_lock`（阻塞期中断绝不误释放锁、引用计数防下溢与空闲淘汰）、按对象身份 `is` 解绑的 `register_abort`/`unregister_abort`、`abort`/`abort_all`、`lock_count`/`ref_count`/`active_abort_count` 及 `verify_invariants()`；`AssistantApp` 增加 `max_session_locks` 并单轨委托 `self.session_runtime`，同步更新 `tests/test_step4_app.py`、`tests/test_web_chat.py`、`tests/test_cancellation.py`。
  - **Commit 3（`fc16281`）— 拆清流式主流程与线性打分纯函数（[../personal_assistant/assistant/app.py](../personal_assistant/assistant/app.py)、[../personal_assistant/assistant/linear_search.py](../personal_assistant/assistant/linear_search.py)、[../personal_assistant/assistant/memory.py](../personal_assistant/assistant/memory.py)）**：将 `_run_stream_turn` 拆为 `_prepare_turn_context`、`_make_before_tool_call`、`_stream_event_to_frame`、`_finalize_persisted_turn` 四阶段辅助方法（`app.py` 1069 → 878 行）；将 `extract_linear_terms` 与 `score_markdown_file` 抽至 `linear_search.py`（仅依赖 `memory_lifecycle.is_line_expired`），移除 `memory.py` 中冗余 `_atomic_write` 别名（`memory.py` 600 → 540 行，保留 `memory.__all__` 不变）并同步更新 `tests/test_step3_memory.py`、`tests/test_fuzz_difftest_fault_injection.py`。
  - **Commit 4（`c650a37`）— 独立单测、不变式与并发差分压测（[../tests/test_turn_guard_and_session_runtime.py](../tests/test_turn_guard_and_session_runtime.py)）**：固定种子 `20261204` 新增 14 项确定性测试，覆盖 `GuardedTurnLLM` 5 类熔断/取消优先/`complete()` 全部路径/100 组性质 Fuzz、`SessionRuntime` 互斥并行/中断保护/身份解绑/8 线程 × 40 步影子模型并发压测及 `linear_search` 纯函数单测。
- **验证与同口径对比（`0570835` → 本次提交）**：
  - 单元测试：`263 passed → 277 passed`（`uv run pytest -v`，`15.01s`，含 `test_architecture.py` 与 `test_step3_memory.py`）；
  - 多线程语句覆盖率（`uv run python scripts/coverage_report.py --fail-under 90`）：`92.75% → 93.08% (covered=7937/8527, miss=590)`（`turn_guard.py` `100.00%`、`linear_search.py` `100.00%`、`session_runtime.py` `98.98%`、`app.py` `97.25%`、`memory.py` `86.67%`）；
  - 文件行数变化：`app.py` `1069 → 878`（`-191` 行）、`memory.py` `600 → 540`（`-60` 行），新增 `turn_guard.py`（260 行）、`session_runtime.py`（132 行）、`linear_search.py`（96 行）；
  - 离线检索（`fts5_bm25`）：保持 `38/40 (0.95)` 无退步；`scripts/demo.py --show-messages` 退出码 `0`；5 棵树中文 `#` 注释缺失 `0`、4 棵受管树 `# type: ignore` 为 `0`、文档相对链接断链 `0`；
  - 独立只读减法 Code Review：`VERDICT: APPROVE`（`0 Blockers`）；
  - 实模评测口径：本次为纯结构重构与确定性测试加固，未发起新实模 API 跑分，沿用 `9a9d000` / `1b421d2` 实模基线。
- **已知边界与下一步**：本次拆分已解决 `memory.py` 行数触顶与 `app.py` 核心运行态/护栏耦合问题；后续可按需继续观察 `common.py` 体积，待评审确认后采用 Rebase 合并保留 5 条原子提交历史。

### [2026-12-04] 抽离零依赖 shared 底座、解耦通用插件并纳入 AST 依赖守卫（Issue `#129`，分支 `refactor/issue-129-plugin-shared-decoupling`）
- **背景与目标**：`personal_assistant/assistant/common.py`（570 行）混放通用基础原语、TOAST 截断分页与 Layer 3 对话批次函数，且通用插件（`plugins/tools/*`）因复用 `common.py`、`files_policy.py`、`text_search.py` 被迫导入 `personal_assistant.assistant.*`，无法脱离 Layer 3 业务层独立运行；同时 `config/tools.json` 重复硬编码了 `shell`/`files` 默认白名单，且 `tests/test_architecture.py` 尚未覆盖 `plugins/` AST 依赖边界。本次按纯单轨重构（零重导出兼容壳、零第三方依赖）拆出零向上依赖底座 `personal_assistant/shared/`，彻底解耦通用插件并补齐静态/子进程双守卫。
- **核心改动**：
  - **Commit 1（`66b00bf`）— 抽离零依赖基础原语与 TOAST 截断分页（[../personal_assistant/shared/primitives.py](../personal_assistant/shared/primitives.py)、[../personal_assistant/shared/output_truncation.py](../personal_assistant/shared/output_truncation.py)、[../personal_assistant/shared/__init__.py](../personal_assistant/shared/__init__.py)、[../personal_assistant/assistant/common.py](../personal_assistant/assistant/common.py)）**：新建零向上依赖底座包 `personal_assistant/shared/`；迁入时间/日期、参数校验、原子写盘、`.env` 加载（`primitives.py`）与 TOAST 输出卸载/分页（`output_truncation.py`，仅依赖 `shared.primitives`）；`assistant/common.py` 瘦身至 95 行仅保留 Layer 3 对话/批次原语；`assistant/__init__.py` 移除 `REPO_ROOT`/`load_dotenv`/`truncate_utf8` 重导出；单轨更新全仓全部调用方，同步更新 [../tests/conftest.py](../tests/conftest.py) 守护 `shared.primitives.load_dotenv` 并补齐 `LLM_CONTEXT_WINDOW` 宿主环境变量隔离。
  - **Commit 2（`ff2c8ae`）— 迁移 `files_policy` 与 `text_search` 至 `shared` 并断开通用插件对 `assistant` 依赖（[../personal_assistant/shared/files_policy.py](../personal_assistant/shared/files_policy.py)、[../personal_assistant/shared/text_search.py](../personal_assistant/shared/text_search.py)）**：`git mv` 迁移两份零内部依赖底座至 `personal_assistant/shared/`（100% 保留重命名历史），移除 `assistant/__init__.py` 中 `FilesPolicy`/`tokenize_text` 重导出，单轨更新全仓导入；全部通用插件（`plugins/tools/*`、`plugins/models_dsl.py`、`plugins/telemetry.py`）实现 `0` 导入 `personal_assistant.assistant`（仅记忆域插件 `plugins/fts5_retriever.py` 保留 `memory`/`memory_lifecycle` 契约依赖）。
  - **Commit 3（`27a157c`）— 消除 `config/tools.json` 重复白名单默认值（[../config/tools.json](../config/tools.json)、[../tests/test_shell_plugin.py](../tests/test_shell_plugin.py)）**：移除 `config/tools.json` 中与代码单源默认重复的 `shell.allowed_executables`、`shell.allowed_git_subcommands`、`shell.reject_segments` 与 `files.reject_segments`，由 `ShellPolicy.from_dict` / `FilesPolicy.from_dict` 缺省自动继承单源默认并继续支持显式覆盖。
  - **Commit 4（`8dce075`）— 架构 AST 守卫、插件子进程隔离与配置单源守卫（[../tests/test_architecture.py](../tests/test_architecture.py)）**：升级三层漏斗与 `shared/` AST 守卫（`ai`/`agent` 零 `shared` 依赖，`shared` 零向上依赖）；新增 `test_plugins_ast_dependency_boundaries` 全量扫描 `plugins/**/*.py`、`test_generic_plugins_run_without_importing_assistant_in_subprocess`（干净子进程实跑 `get_current_time`/`add_numbers`/`run_command("pwd")` 断言 `sys.modules` 零 `personal_assistant.assistant*`）及 `test_tools_json_single_source_policy_defaults`；同步更新 [../README.md](../README.md)、[mvp-design.md](mvp-design.md) 与本文件历史相对链接确保全站 0 断链。
- **验证与同口径对比（`b17cb0a` → 本次提交）**：
  - 单元测试：`277 passed → 280 passed`（`uv run pytest -v`，`17.25s`，含新增 `plugins/` AST 守卫、通用插件子进程隔离与配置单源守卫）；
  - 多线程语句覆盖率（`uv run python scripts/coverage_report.py --fail-under 90`）：`93.08% → 93.10% (covered=7956/8546, miss=590)`（`shared/__init__.py` `100.00%`、`shared/output_truncation.py` `94.01%`、`shared/primitives.py` `92.42%`、`shared/files_policy.py` `88.74%`、`shared/text_search.py` `88.30%`、`assistant/common.py` `93.44%`）；
  - 模块瘦身与插件解耦：`assistant/common.py` `570 → 95` 行（`-475` 行）；`grep -rn "personal_assistant\.assistant" plugins/` 由 5 个文件 `11` 处收敛为仅 `plugins/fts5_retriever.py` 的 `3` 处记忆契约引用，所有通用插件均为 `0`；
  - 离线检索（`fts5_bm25`）：保持 `38/40 (0.95)`（recall `0.9483` / MRR `0.9483` / `negative_clean_rate=1.0`）无退步；`scripts/demo.py --show-messages` 退出码 `0`；5 棵树 AST 中文 `#` 注释缺失 `0`（1667 个定义）、4 棵受管树 `# type: ignore` 为 `0`、全仓受跟踪 Markdown 相对链接断链 `0`、`git diff --check` 零告警；
  - 独立只读减法 Code Review：`VERDICT: APPROVE`（`0 Blockers`）；
  - 实模评测口径：本次为纯模块边界重构与配置单源收敛，未发起新实模 API 跑分，沿用 `9a9d000` / `1b421d2` 实模基线。
- **已知边界与下一步**：记忆域插件 `plugins/fts5_retriever.py` 按设计仍依赖 `assistant.memory`（`SearchHit`/`MemoryStore`）与 `assistant.memory_lifecycle.extract_until_date` 记忆契约，由 `tests/test_architecture.py` 精确白名单锁死不外扩；待评审确认后采用 Rebase 合并保留 5 条原子提交历史。

### [2026-12-04] 重写面向人类的 README、拆分详尽架构文档、归档 dev-log 并同步 AGENTS.md（Issue `#131`，分支 `docs/issue-131-human-readme-and-devlog-archive`）
- **背景与目标**：此前 [../README.md](../README.md) 膨胀至 `30,577` 字节（`218` 行），开篇前 55 行堆叠密集架构术语并残留“极简”“微内核”夸大措辞及过期单测计数（`249 passed`）；[dev-log.md](dev-log.md) 累积至 `100,183` 字节（`420` 行）抬高查阅与交接成本；[../AGENTS.md](../AGENTS.md) 尚未同步 `#129` 引入的 `personal_assistant/shared/` 底座、`plugins/` AST/子进程隔离边界及“小步原子提交 + Rebase Merge”合入约定。本次严格限定纯文档改动（零生产与测试代码修改），按 3 条原子提交完成人类友好重写、架构深潜外迁、历史无损归档与规范同步。
- **核心改动**：
  - **Commit 1（`f1669da`）— 面向人类的 README 重写与详尽架构外迁（[../README.md](../README.md)、[architecture.md](architecture.md)）**：将原 README 中的完整分层依赖、Pi ch04 三层翻译架构、12 种流事件、五大插件主板插槽、KV Cache 动静分离与读写解耦、动态压缩红线（`context_window - reserve_tokens`）、`turn_guard.py`/`session_runtime.py`/`linear_search.py`、插件隔离守卫、纵深安全边界及已知工程取舍无损迁入 `docs/architecture.md`（`137` 行 / `27,559` 字节）；重写 `README.md`（`138` 行 / `8,889` 字节），前 20 行直接讲清项目用途与 `uv sync` / `uv run pytest -v` / CLI·Web 启动三条命令，补齐经实盘核对的精确工具计数（6 内置 + 8 插件 = 14 代码工具；`config/tools.json` 默认启用 13 工具 + 2 只读命令）、`280 passed` / `93.10%` 覆盖率 / `38/40` `fts5_bm25` 诚实基线与文档导航表；清除“极简”“微内核”夸大表述。
  - **Commit 2（`a10fe14`）— 历史 dev-log 无损归档与 `AGENTS.md` 同步（[archive/dev-log-2026-11.md](archive/dev-log-2026-11.md)、[dev-log.md](dev-log.md)、[../AGENTS.md](../AGENTS.md)）**：将 `main:docs/dev-log.md` 第 113–327 行（`5.1` 早期里程碑至 `2026-12-01` Issue `#119`，共 215 行）原样无损归档至 `docs/archive/dev-log-2026-11.md`（`222` 行 / `56,942` 字节）并校正全部 111 处相对链接；更新本文件第 1 节架构快照与 ADR-1（`turn_guard.py` `GuardedTurnLLM`、`shared/`、`plugins/` 隔离、`280 passed` / `93.10%` 覆盖率门禁），以归档索引替换旧段并原样保留 `2026-12-04`（`#121`–`#129`）记录与第 6 节模板；更新 `AGENTS.md` 链接 `docs/architecture.md`、补齐 `shared/` + 三层漏斗 + `plugins/` AST/子进程隔离规范，并将合入流程由 Squash Merge 更新为小步原子提交 + Rebase Merge（`gh pr merge --rebase`）。
- **验证与同口径对比（`2a88afe` → 本次提交）**：
  - 单元测试与覆盖率：`uv run pytest -v` 保持 `280 passed`，`uv run python scripts/coverage_report.py --fail-under 90` 保持 `93.10% (covered=7956/8546, miss=590)`；
  - 离线检索（`fts5_bm25`）：保持 `38/40 (95.0%)`（`MRR=0.9483`、`negative_clean_rate=1.0`）；
  - 文档完整性与范围守卫：全仓 17 个受跟踪 Markdown 文件全部相对链接断链 **`0`**、`README.md` 与 `docs/architecture.md` 含“极简/微内核” **`0`** 处、`git diff --name-only main..HEAD` 严格限定于 5 个文档文件、`git diff --check` 零告警；
  - 独立只读文档审核：`VERDICT: APPROVE`（`0 Blockers`）；
  - 实模评测口径：本次为纯文档重构，未改动任何 Python 源码，沿用 `9a9d000` / `1b421d2` 实模基线。
- **已知边界与下一步**：后续月度/阶段日志继续按 `docs/archive/dev-log-YYYY-MM.md` 滚动归档以控制主日志阅读体量；待 CI 全绿与审阅确认后以 `gh pr merge --rebase` 合入 `main` 保留 3 条原子提交历史。

### [2026-12-05] 阶段 1：零依赖 Telegram 双向常驻通道、消息溯源与隔离后台回合原语（Issue `#133`，分支 `feat/issue-133-telegram-channel-and-background-turn`）
- **背景与目标**：为将 `my-helper` 演进为部署在 Linux 常开主机、以 Telegram 为日常主入口的轻量主动个人助手（四阶段演进的第 1 阶段），落地底层消息溯源、隔离后台执行原语与纯标准库 Telegram 双向守护通道，并正式修订 [../AGENTS.md](../AGENTS.md) 放开零依赖 Telegram 通道适配器。
- **核心改动**：
  - **Commit 1 — 消息账本 `source` 溯源与主动消息隔离（[../personal_assistant/assistant/db.py](../personal_assistant/assistant/db.py)、[../personal_assistant/assistant/common.py](../personal_assistant/assistant/common.py)、[../personal_assistant/assistant/consolidator.py](../personal_assistant/assistant/consolidator.py)、[../personal_assistant/assistant/context.py](../personal_assistant/assistant/context.py)）**：幂等迁移 `messages.source` 列（`chat` / `proactive`），新增 `append_proactive_message`、`recent_passive_messages` 与 `recent_proactive_messages`（SQLite `EXISTS` 单查询计算 `user_replied`，按 `julianday()` 跨时区精确比较 `since_iso`）；`MemoryConsolidator.select_batch` 在切批前后双重剥离尾部未接话主动消息并校验含真实用户发言（兼顾大批量前置主动消息不活锁）；`ContextAssembler` 保留开篇主动消息并在首条为 `AssistantMessage` 时前置中性 `<system-reminder>` 用户帧以兼容 Anthropic/Google 严格交替协议；新增 [../tests/test_proactive_provenance.py](../tests/test_proactive_provenance.py)。
  - **Commit 2 — 隔离后台回合原语与显式 `push_message`（[../personal_assistant/assistant/background_turn.py](../personal_assistant/assistant/background_turn.py)、[../personal_assistant/assistant/session_runtime.py](../personal_assistant/assistant/session_runtime.py)、[../personal_assistant/assistant/app.py](../personal_assistant/assistant/app.py)）**：`SessionRuntime` 新增 `is_busy()`；`run_isolated_background_turn` 与 `AssistantApp.run_background_turn` 在隔离工具注册表中剥离 `remember_fact`/`save_rule`/`save_study_card`、关闭自动沉淀、开放 `data/workspace/` 写入与只读/联网工具，仅在显式 `push_message` 复核主对话空闲并真实送达成功后再投影为 `source='proactive'`（送达失败零脏写），使用稳定有界缓存键 `bg:<purpose>` 守护主会话 KV LRU；新增 [../tests/test_background_turn.py](../tests/test_background_turn.py)。
  - **Commit 3 — 零依赖可中断 Telegram 客户端、单人白名单守护与 `systemd` 模板（[../personal_assistant/ai/providers/http.py](../personal_assistant/ai/providers/http.py)、[../personal_assistant/assistant/telegram_client.py](../personal_assistant/assistant/telegram_client.py)、[../personal_assistant/assistant/telegram_bot.py](../personal_assistant/assistant/telegram_bot.py)、[../scripts/telegram_bot.py](../scripts/telegram_bot.py)、[../deploy/my-helper-telegram.service](../deploy/my-helper-telegram.service)）**：复用 Layer 1 `open_http_request`（扩展可选 `proxies`）与 `redact_error_tokens` 实现可被 `AbortSignal` 毫秒级打断的 `getUpdates` 长轮询、`sendMessage`（4096 字符智能分段）与 `sendChatAction`，覆盖直连、HTTP/HTTPS 代理（拦截 SOCKS 并脱敏内嵌账密）、自定义反代、`IncompleteRead`/`HTTPException` 容错与有界 429 `retry_after`；单人数字 `TELEGRAM_ALLOWED_CHAT_ID` 白名单、先落盘后更新内存的 `update_offset` 损坏 fail-loud、条件变量工作队列消除停机竞态并支持 `/stop` 实时中止与清空排队、`scripts/telegram_bot.py` 采用异步信号安全管道优雅停机；在 [../tests/conftest.py](../tests/conftest.py) 隔离 `TELEGRAM_*` 与代理环境变量并新增 [../tests/test_telegram_bot.py](../tests/test_telegram_bot.py)。
- **验证与同口径对比（`f4adee8` → 本次提交）**：
  - 单元测试：`280 passed → 295 passed`（`uv run pytest -v`，含 200 步跨时区主动/被动消息与沉淀影子模型差分测试、6 轮 Telegram 多线程并发风暴测试连续 5 遍零偶发通过、30s 长轮询毫秒级打断、150 组固定种子分段模糊测试、`/status` 真实 KV 命中率与并发 `/stop` 零脏写）；
  - 多线程语句覆盖率（`uv run python scripts/coverage_report.py --fail-under 90`）：**`93.05%` (`covered=8564/9204, miss=640`)**（`db.py` `98.49%`、`session_runtime.py` `99.00%`、`app.py` `97.30%`、`background_turn.py` `94.41%`、`consolidator.py` `94.18%`、`telegram_bot.py` `93.17%`、`telegram_client.py` `87.28%`）；
  - 离线检索（`fts5_bm25`）：保持 `38/40 (95.0%)`（`negative_clean_rate=1.0`）；`scripts/demo.py --show-messages` 通过；五树 AST 中文 `#` 注释缺失 **`0`**，四树 `# type: ignore` 为 **`0`**，全仓 Markdown 相对链接断链 **`0`**，`git diff --check` 零告警；
  - 实模评测口径：本次未修改检索与核心问答提示词，沿用 `9a9d000` / `1b421d2` 实模基线。
- **已知边界与下一步**：标准库客户端仅原生支持直连、HTTP/HTTPS 代理与自定义反代（SOCKS5 需借助主机侧 HTTP 混合端口）；下一阶段（阶段 2）基于独立非阻塞调度线程与 `run_background_turn` 接入持久化定时调度器（`notify` / `run`）与聊天定时工具。

### [2026-12-05] 阶段 2：持久化定时调度器、聊天定时工具与非阻塞守护线程（Issue `#135`，分支 `feat/issue-135-persistent-scheduler`）
- **背景与目标**：完成四阶段主动个人助手演进的第 2 阶段——在纯标准库零第三方依赖约束下落地遵循 `SCH-001`~`SCH-003` 契约的持久化定时调度系统，使助手既能由用户在自然对话或 Telegram 命令中随时创建/查看/取消提醒与周期后台任务，又能与主对话完全异步解耦，并在进程停机恢复后做到零雪崩补发、零重复推送。
- **核心改动**：
  - **Commit 1（`e7aef91`）— 持久化任务存储、调度引擎、非阻塞守护线程与定时工具集（[../personal_assistant/assistant/schedule_store.py](../personal_assistant/assistant/schedule_store.py)、[../personal_assistant/assistant/scheduler.py](../personal_assistant/assistant/scheduler.py)、[../tests/test_scheduler.py](../tests/test_scheduler.py)）**：实现 `ScheduleStore`（`data/state/schedules.json`，支持 `once`/`daily`/`weekly`/`interval` 与 `notify`/`run`，活跃上限 100，跨会话取消校验；遵循 `SCH-001` 损坏 fail-loud 抛 `ScheduleStoreError` 与 `SCH-002` 候选状态先原子落盘后替换内存）；实现 `SchedulerEngine`（主对话忙时让位 `deferred_busy`、`notify` 先送达后投影、`run` 走隔离后台回合、失败指数退避、停机恢复仅推至严格 `> now` 防雪崩与 `last_fired_key` 幂等）；实现 `SchedulerDaemon`（独立非阻塞线程 + `AbortController` 优雅停机）与 `SchedulerToolsetProvider`（`schedule_job`/`list_jobs`/`cancel_job`，`chat_id` 仅由执行期上下文注入）；补齐 200 步固定种子影子模型差分测试。
  - **Commit 2（`35a575a`）— 接入 `AssistantApp` 定时工具集并锁死后台回合写调度权限（[../personal_assistant/assistant/app.py](../personal_assistant/assistant/app.py)、[../personal_assistant/assistant/background_turn.py](../personal_assistant/assistant/background_turn.py)、[../config/tools.json](../config/tools.json)）**：`AssistantApp` 初始化 `schedule_store` 与 `SchedulerToolsetProvider`、并入常驻注册表与提示词目录、向 `_prepare_turn_context` 注入 `chat_id`、提供 `create_scheduler_engine()` 并在 `status()` 汇报 `scheduled_jobs`；`BLOCKED_BACKGROUND_TOOLS` 纳入 `schedule_job`/`cancel_job`（仅放行绑定 `target_chat_id` 的只读 `list_jobs`），防止无人值守后台回合受外部注入建/删定时任务；`config/tools.json` 默认启用 3 个定时工具并更新单测覆盖。
  - **Commit 3（`3797693`）— Telegram `/jobs` 快捷管理与非阻塞守护线程接线（[../personal_assistant/assistant/telegram_bot.py](../personal_assistant/assistant/telegram_bot.py)、[../scripts/telegram_bot.py](../scripts/telegram_bot.py)、[../personal_assistant/assistant/schedule_store.py](../personal_assistant/assistant/schedule_store.py)、[../personal_assistant/assistant/scheduler.py](../personal_assistant/assistant/scheduler.py)）**：`TelegramBotRunner` 新增 `/jobs`、`/jobs all`、`/jobs cancel <job_id>` 命令并在 `/status` 展示生效定时任务数；`SchedulerEngine` 支持按 `chat_id` 过滤，修复并发取消保护（`mark_fired` 不将已取消任务回写为 `completed`）与已推送后遇停机中止仍提交触发态防重启重复推送；`scripts/telegram_bot.py` 新增 `--scheduler-interval` 参数并挂载限定 `config.chat_id` 的 `SchedulerDaemon` 与统一异步信号安全停机；补齐 Telegram + 定时守护并发端到端测试。
  - **Commit 4–5 — 文档同步与独立审阅加固（[../personal_assistant/ai/providers/http.py](../personal_assistant/ai/providers/http.py)、[../personal_assistant/assistant/schedule_store.py](../personal_assistant/assistant/schedule_store.py)、[../personal_assistant/assistant/scheduler.py](../personal_assistant/assistant/scheduler.py)、[../personal_assistant/assistant/background_turn.py](../personal_assistant/assistant/background_turn.py)、[../personal_assistant/assistant/telegram_bot.py](../personal_assistant/assistant/telegram_bot.py)、[../scripts/telegram_bot.py](../scripts/telegram_bot.py)）**：收紧 `SCH-001` 磁盘反序列化（严格校验字符串类型拒绝 `bool`/`int`/`list`/`dict`、校验 `version==1` 与可选触发时间戳、捕获 `UnicodeDecodeError` 并归一化 UTC/非 `+08:00` 时间戳）；修复 `SchedulerEngine` 连续失败超 `1024` 次指数退避 `OverflowError`、满盘先写内存退避防紧循环、清理已取消任务退避状态、加锁串行化 `tick()` 并逐条复核最新任务态防误发中途取消任务；支持轮中忙让位保留一次性 `run` 任务、长执行后按完工时刻推进下一次槽位、统一脱敏 URL 账密；`scripts/telegram_bot.py` 并发广播 `request_stop()`、启动期 `get_me()` 支持 `abort_signal` 并在任意初始化失败路径确定性关闭 `app`；升级 200 步影子模型差分测试为非同义反复独立活性预言并补全回归测例。
- **验证与同口径对比（`708f02b` → 本次提交）**：
  - 单元测试：`295 passed → 303 passed`（`uv run pytest -v`，含独立活性预言 200 步调度影子模型差分测试、`SCH-001` 严格反序列化与 1050 次退避防溢出/中途取消回归、`AssistantApp` 前后台定时端到端测试与 `tests/test_scheduler.py` + `tests/test_background_turn.py` + `tests/test_telegram_bot.py` 连续 5 遍零偶发通过）；
  - 多线程语句覆盖率（`uv run python scripts/coverage_report.py --fail-under 90`）：**`93.12%` (`covered=9064/9734, miss=670`)**（`schedule_store.py` `92.81%`、`scheduler.py` `94.41%`、`telegram_bot.py` `94.96%`、`background_turn.py` `93.88%`、`app.py` `97.38%`）；
  - 离线检索（`fts5_bm25`）：保持 `38/40 (95.0%)`（`negative_clean_rate=1.0`）；`scripts/demo.py --show-messages` 通过；五树 AST 中文 `#` 注释缺失 **`0`**，四树 `# type: ignore` 为 **`0`**，全仓 Markdown 相对链接断链 **`0`**，`git diff --check` 零告警；
  - 实模评测口径：本次未修改检索与核心问答提示词，沿用 `9a9d000` / `1b421d2` 实模基线。
- **已知边界与下一步**：当前调度线程随 `scripts/telegram_bot.py` 守护进程运行（CLI/Web 模式下创建的 `default` 会话定时任务不跨会话混发至 Telegram）；下一阶段（阶段 3）接入统一事件观察源（RSS/Atom + 脚本探针 + 本地到期扫描）与 `data/workspace/watch/` 透明 Markdown 状态文件。

### [2026-12-05] 阶段 3：统一事件观察源与透明 Markdown 状态工作区（Issue `#137`，分支 `feat/issue-137-watch-sources-and-state`）
- **背景与目标**：完成主动个人助手四阶段演进的第 3 阶段——落地纯标准库统一观察事件入口（`PRO-001`、`PRO-002`、`PRO-004`、`PRO-005`、`PRO-006`）与透明可读写的 `data/workspace/watch/` Markdown 状态工作区，覆盖 JSONL 增量流、受控脚本探针、纯标准库 RSS/Atom 订阅与本地复习/截止日期扫描四类来源，为阶段 4 轻量值班员与每日复盘提供完整事件底座。
- **核心改动**：
  - **Commit 1（`b35c311`）— 透明 Markdown 工作区与候选提交统一事件存储（[../personal_assistant/assistant/watch_store.py](../personal_assistant/assistant/watch_store.py)、[../tests/test_watch_store.py](../tests/test_watch_store.py)）**：维护 `WATCH.md`（嘱托与 `(until: YYYY-MM-DD)` 过期自动归档至 `archive/YYYY-MM.md`）、`inbox.md`（待看与 14 天保留期自动清理）、`notes.md`（便签）、`events/YYYY-MM-DD.jsonl`（按入库日落盘的统一 `WatchEvent`）与 `log/YYYY-MM-DD.md`（按日值班日志）；运行连续性状态 `data/state/watch_state.json` 严格 fail-loud 校验并按候选提交落盘，支持 14 天 `(source, key)` 去重、`state` 未变抑制、单调 `event_cursor` 与 `sources/*.jsonl` 字节/Inode 偏移；补齐 200 步独立活性预言影子模型差分测试。
  - **Commit 2（`c298e9c`）— 四类统一观察事件采集器（[../personal_assistant/assistant/watch_collectors.py](../personal_assistant/assistant/watch_collectors.py)、[../tests/test_watch_collectors.py](../tests/test_watch_collectors.py)）**：实现 `collect_jsonl_sources`（增量字节偏移、完整换行边界、截断/轮转重置与单行报错隔离）、`collect_script_probes`（默认关闭、要求属主匹配与 `chmod +x` 阻断 LLM `write_file` 越权 RCE、剥离环境变量凭据、独立进程组超时/`AbortSignal` 强杀、失败按日去重转事件）、`collect_rss_feeds`（纯标准库 `xml.etree.ElementTree` 支持 RSS 2.0/Atom 1.0、拒绝 `DOCTYPE`/`ENTITY` 防 XXE、公网 DNS Pinning 防 SSRF 与有界下载）及 `collect_local_signals`（扫描 `data/workspace/study/` 到期卡片与 `data/memory/` 临近截止记忆，忽略 `archive/` 与在途 `(turn#...)` 暂存行）；统一返回 `SourceCollectReport` 区分 `ok`/`empty`/`skipped`/`failed`。
  - **Commit 3（`55fcefd`）— 接入 `AssistantApp.watch_store` 与统一采集入口（[../personal_assistant/assistant/app.py](../personal_assistant/assistant/app.py)）**：`AssistantApp` 初始化 `watch_store`、暴露 `collect_watch_events()` 并在 `status()` 汇报 `watch.event_cursor` 与 `watch.unconsumed_events`，补齐真实 `study_tools` + `MemoryStore` + JSONL 端到端集成测试。
  - **Commit 5–6 — 共享安全网络底座抽取与独立审阅加固（[../personal_assistant/shared/net_http.py](../personal_assistant/shared/net_http.py)、[../plugins/tools/web_tools.py](../plugins/tools/web_tools.py)、[../personal_assistant/assistant/watch_store.py](../personal_assistant/assistant/watch_store.py)、[../personal_assistant/assistant/watch_collectors.py](../personal_assistant/assistant/watch_collectors.py)、[../personal_assistant/assistant/app.py](../personal_assistant/assistant/app.py)）**：抽取零内部依赖防 SSRF DNS Pinning HTTP 底座 `shared/net_http.py` 消除 `web_tools.py` 与 `watch_collectors.py` 跨文件重复并补齐端口 `> 0`、IPv6、`read1()` 截止刷新与在途取消映射；`.py` 探针强制 `python -I` + `PYTHONSAFEPATH=1` 并剥离代理/`PYTHON*`/Cookie/密钥环境变量彻底封堵同目录 `sys.path[0]` 劫持 RCE；`WatchStore.emit_many` 增加写状态失败自动截断/删除回滚、启动期崩溃尾部对账（防 `SIGKILL` 游标死锁）与重复 `seq` fail-loud；全链路改用纯 LF（`\n`）切分 JSONL 修复 `\u2028`/`\u2029`/`\x85` 撕行；`collect_jsonl_sources` 改用 `O_NOFOLLOW` + `os.fstat`、修复截断归零持久偏移并支持与 `emit_many` 单次原子提交；`archive_expired_watches` 跳过代码块与标题仅归档列表项；全链路先校验符号链接（含悬空链接）再查存在性；`WatchStore.status_summary()` 单锁容错使 `app.status()` 不被损坏事件日志拖垮；升级 200 步影子模型差分测试校验完整 `(seq, source, title)` 与满盘回滚并补全全套回归测例。
- **验证与同口径对比（`c654dbd` → 本次提交）**：
  - 单元测试：`303 passed → 312 passed`（`uv run pytest -v`，含 200 步观察存储影子模型差分测试、真实回环 HTTP RSS 重定向 SSRF 阻断/中途取消测试、探针 `python -I` 防 `sys.path[0]` 劫持与覆写剥离 `+x` 测试及 `tests/test_watch_store.py` + `tests/test_watch_collectors.py` + `tests/test_web_plugin.py` 连续 5 遍零偶发通过）；
  - 多线程语句覆盖率（`uv run python scripts/coverage_report.py --fail-under 90`）：**`92.68%` (`covered=10034/10827, miss=793`)**（`shared/net_http.py` `92.08%`、`watch_store.py` `91.95%`、`watch_collectors.py` `85.77%`、`web_tools.py` `91.54%`、`app.py` `97.41%`）；
  - 离线检索（`fts5_bm25`）：保持 `38/40 (95.0%)`；`scripts/demo.py --show-messages` 通过；五树 AST 中文 `#` 注释缺失 **`0`**，四树 `# type: ignore` 为 **`0`**，全仓 Markdown 相对链接断链 **`0`**，`git diff --check` 零告警；
  - 实模评测口径：本次未修改检索与核心问答提示词，沿用 `9a9d000` / `1b421d2` 实模基线。
- **已知边界与下一步**：脚本探针默认关闭（需显式 `enable_probes=True` 且宿主机手动 `chmod +x`）；下一阶段（阶段 4）基于 `watch_store` 与 `collect_watch_events` 接入轻量值班员（`wake`/`inbox`/`log`、每日 5 次唤醒上限、23:00–08:00 静默时段）、每日 21:30 复盘与 Telegram `/inbox`、`/watches`、`/log` 命令。

### [2026-12-05] 阶段 4：轻量只读值班员、每日 21:30 复盘、三守护协同与 Telegram 值班命令（Issue `#139`，分支 `feat/issue-139-light-watchman-and-daily-review`）
- **背景与目标**：完成主动个人助手四阶段演进的收官阶段（阶段 4）——在阶段 1–3 沉淀的消息溯源、隔离后台回合、持久化定时调度与统一观察工作区基础上，接入零评分池的严格只读轻量值班员（`wake`/`inbox`/`log`，遵循 `PRO-003`/`PRO-005`/`PRO-006`）、每日 21:30 晚间复盘、非阻塞 `WatchDaemon` 以及 Telegram `/inbox`、`/watches`、`/log [YYYY-MM-DD]` 透明查看命令，使 Linux `systemd` 单进程具备完整的主动感知、克制提醒与晚间收尾能力。
- **核心改动**：
  - **Commit 1（`dad7b73`）— 持久值班连续性状态扩展与 `models.dsl` 可选 `watch` 模型角色（[../personal_assistant/assistant/watch_store.py](../personal_assistant/assistant/watch_store.py)、[../plugins/models_dsl.py](../plugins/models_dsl.py)、[../personal_assistant/assistant/commands.py](../personal_assistant/assistant/commands.py)、[../personal_assistant/assistant/app.py](../personal_assistant/assistant/app.py)）**：`WatchStore` 新增持久化 `daily_wakes`（按日保留最近 14 天，跨重启不重置每日唤醒次数）与单调 `last_daily_review_date`（同日防重复复盘），提供原子 `commit_watch_batch()`、`mark_daily_review_done()` 并在 `status_summary()` 汇报 `today_wakes` 与 `last_daily_review_date`；`plugins/models_dsl.py` 新增可选顶层 `watch <model>` 指令（拒绝重复声明），`commands.py` 抽取共享 `_build_role_llm` 支持 `explicit > roles["watch"] > LLM_WATCH_MODEL > fallback_llm`；`AssistantApp` 新增 `self.watch_llm`（缺省自动复用 `consolidator` 模型，支持 `reload_llm` 热重载）。
  - **Commit 2（`a0d71ca`）— 严格只读轻量值班员、每日 21:30 复盘与非阻塞 `WatchDaemon`（[../personal_assistant/assistant/background_turn.py](../personal_assistant/assistant/background_turn.py)、[../personal_assistant/assistant/watchman.py](../personal_assistant/assistant/watchman.py)、[../tests/test_watchman.py](../tests/test_watchman.py)）**：`background_turn.py` 公开复用 `format_passive_section` / `format_proactive_section` 消除重复拼装；`WatchmanEngine.tick` 强制 `tools=()` 只读评判、对 `<untrusted-events>` 执行闭合标签消毒、对返回 JSON 实施严格完整校验（失败/无模型绝不前进游标并记日志）、主会话忙时零调用让位且不消耗唤醒配额、在静默时段（北京时间 23:00–08:00）或达每日上限（默认 5 次）时确定性降级 `wake -> inbox`、`commit_watch_batch` 失败时回滚 `inbox.md` 防重复追加；`maybe_run_daily_review` 在 21:30–22:59 执行隔离晚间复盘（静默时段跳过不扰眠、单调落盘防同日重跑）；`WatchDaemon` 在后台非阻塞周期执行「采源 → 记采集故障 → 值班评判 → 每日复盘」并支持 `request_stop()` / `stop()` 毫秒级协同停机；补齐 320 步固定种子影子模型差分测试。
  - **Commit 3（`0d34544`）— Telegram `/inbox`、`/watches`、`/log` 命令与三守护并发优雅停机（[../personal_assistant/assistant/app.py](../personal_assistant/assistant/app.py)、[../personal_assistant/assistant/telegram_bot.py](../personal_assistant/assistant/telegram_bot.py)、[../scripts/telegram_bot.py](../scripts/telegram_bot.py)、[../tests/test_telegram_bot.py](../tests/test_telegram_bot.py)）**：`AssistantApp` 新增线程安全 `_get_watch_llm()` 与 `create_watchman_engine()` 工厂（同时补齐 `build_app` 的 `watch_model`/`watch_llm` 参数）；`TelegramBotRunner` 接入 `/inbox`、`/watches`、`/log [YYYY-MM-DD]`（含严格日期校验与脱敏容错）并在 `/status` 展示值班事件、今日唤醒数与异常态；`scripts/telegram_bot.py` 新增 `--watch-interval`（默认 600s，设为 0 关闭）、`--enable-watch-probes`、`--watch-max-wakes`、`--daily-review-time` 参数（启动前 fail-fast 校验零泄漏），`_stop_all()` 向 `WatchDaemon`、`SchedulerDaemon` 与 `TelegramBotRunner` 并发广播 `request_stop()` 再回收线程；补齐回环 Mock Telegram 端到端主动唤醒与真实 `SIGTERM` 三守护协同停机测试。
  - **Commit 5 — 独立减法审阅加固（[../personal_assistant/ai/cache.py](../personal_assistant/ai/cache.py)、[../personal_assistant/assistant/bg_runner.py](../personal_assistant/assistant/bg_runner.py)、[../personal_assistant/assistant/scheduler.py](../personal_assistant/assistant/scheduler.py)、[../personal_assistant/assistant/watch_store.py](../personal_assistant/assistant/watch_store.py)、[../personal_assistant/assistant/watchman.py](../personal_assistant/assistant/watchman.py)、[../personal_assistant/assistant/app.py](../personal_assistant/assistant/app.py)、[../personal_assistant/assistant/telegram_bot.py](../personal_assistant/assistant/telegram_bot.py)、[../scripts/telegram_bot.py](../scripts/telegram_bot.py)）**：`reload_llm` 支持 `watch_model` 参数并在 `configure_model` 覆盖单模型时清空 `_watch_model` 防裂脑（同时保留自定义 `consolidator_llm` 回退一致性）；收紧唤醒与每日复盘提示词安全边界（`dec.reason`、`inbox.md` 与 `log/` 全部经 `_sanitize_untrusted` 并包裹在 `<untrusted-events>` 围栏内）；移除零生产调用方的孤儿 `advance_event_cursor`，抽取共享 `PeriodicDaemon` 消除 `SchedulerDaemon` 与 `WatchDaemon` 重复代码，在 `ai/cache.py` 抽取 `unwrap_invoker` 消除重复解包；将批量写 `inbox.md` 与失败回滚收敛进 `WatchStore.commit_watch_batch` 单把锁内，新增唤醒前 `validate_inbox_writable()` 预检、已推后末步流异常保底提交防重推、严格规范 `YYYY-MM-DD` 落盘日期校验、`/inbox`/`/watches`/`/log` 8000 字符有界截断与 `re.ASCII` 日期匹配，并修正 `--enable-watch-probes` 帮助文案路径为 `data/workspace/watch/sources/`；升级 320 步影子模型差分测试为完全独立预言并补齐 `watch` 模型全链路单测。
- **验证与同口径对比（`659b195` → 本次提交）**：
  - 单元测试：`312 passed → 318 passed`（`uv run pytest -v`，含完全独立 320 步值班状态机影子模型差分测试、`watch` 角色热重载与 `configure_model` 清空测试、唤醒/复盘围栏消毒与单锁回滚测试、真实回环 Telegram 值班唤醒与 `SIGTERM` 三守护停机测试及连续 5 遍稳定性零偶发通过）；
  - 多线程语句覆盖率（`uv run python scripts/coverage_report.py --fail-under 90`）：**`92.73%` (`covered=10568/11397, miss=829`)**（`app.py` `98.07%`、`bg_runner.py` `96.24%`、`scheduler.py` `95.24%`、`telegram_bot.py` `94.72%`、`watch_store.py` `92.48%`、`watchman.py` `90.05%`）；
  - 离线检索（`fts5_bm25`）：保持 `38/40 (95.0%)`；`scripts/demo.py --show-messages` 通过；五树 AST 中文 `#` 注释缺失 **`0`**，四树 `# type: ignore` 为 **`0`**，全仓 Markdown 相对链接断链 **`0`**，`git diff --check` 零告警；
  - 实模评测口径：本次未修改检索与核心问答提示词，沿用 `9a9d000` / `1b421d2` 实模基线。
- **已知边界与下一步**：主动助手 1–4 阶段主体能力全部闭环；脚本探针仍保持默认关闭（需显式加 `--enable-watch-probes` 且宿主机手动 `chmod +x`），静默时段 23:00–08:00 内值班员全部 `wake` 确定性转 `inbox`（不开放 LLM 覆盖以防外部 RSS 提示词注入深夜吵醒，显式创建的 `schedule_job` 闹钟不受静默时段限制）。

### [2026-12-05] 提供只读内核硬隔离 Docker 沙箱部署与 Linux CI 实容器安全验真（Issue `#141`，分支 `feat/issue-141-hardened-docker-sandbox`）
- **背景与目标**：此前应用层已覆盖文件/Shell/SSRF/只读值班员等最小权限护栏，但默认宿主机裸跑缺少操作系统/内核级第二道防线。面向公开开源仓库需求，提供零第三方依赖、跨平台的只读 Docker 沙箱部署模板，并在 Linux GitHub Actions CI 中通过真实容器实证全部内核级安全不变量。
- **核心改动**：
  - **Commit 1（`90b4362`）— 零依赖只读镜像、硬隔离 Compose 与防泄密 `.dockerignore`（[../Dockerfile](../Dockerfile)、[../.dockerignore](../.dockerignore)、[../compose.yaml](../compose.yaml)）**：基于 `python:3.12-slim-bookworm` 仅装 `ca-certificates` 与 `tzdata`（零 pip/第三方包），源码/文档 `chmod -R a=rX`，非 root `1000:1000` 运行，显式只拷贝 `config/tools.json` 与 `config/models.example.dsl` 并配合 `.dockerignore` 双重防密钥入镜像；`compose.yaml` 强制 `read_only: true`、`cap_drop: [ALL]`、`no-new-privileges:true`、`/tmp:rw,noexec,nosuid,nodev,size=64m`、`mem_limit: 512m`、`pids_limit: 64`、`init: true`、`restart: unless-stopped`、`stop_grace_period: 20s` 与零暴露端口，仅挂读写 `./data:/app/data` 与只读 `./config:/app/config:ro`（支持 `MY_HELPER_UID`/`MY_HELPER_GID` 映射宿主机 UID）。
  - **Commit 2（`c00cf5e`）— 静态契约单测与 GitHub Actions 真实容器内核验真（[../tests/test_docker_deploy.py](../tests/test_docker_deploy.py)、[../.github/workflows/test.yml](../.github/workflows/test.yml)）**：新增 4 项确定性单测锁死 `.dockerignore` / `Dockerfile` / `compose.yaml` 红线并在 `0555` 只读 `config/` 目录（含 `0400` `models.dsl`）下验证 `build_app` / `reload_llm` / `WatchmanEngine` / `SchedulerEngine` 零写配置目录；CI 新增并行 `docker-sandbox` 任务，向构建上下文注入诱饵凭据实证零泄漏入镜像，并在 `--network=none` 只读无特权实容器内断言 `euid != 0`、五项能力位全零（含 `CapBnd=0` 与 `CapEff=0`）、`NoNewPrivs=1`、`EROFS`、`/tmp` `noexec`、`Asia/Shanghai` 与三守护 `SIGTERM` 优雅退场。
  - **Commit 3–4 — 文档同步与独立安全审阅加固（[../.env.example](../.env.example)、[../deploy/my-helper-telegram.service](../deploy/my-helper-telegram.service)、[../README.md](../README.md)、[architecture.md](architecture.md)、[dev-log.md](dev-log.md)）**：补齐 Telegram 与 Docker UID/代理配置提醒，在 `my-helper-telegram.service` 注明 `sudo loginctl enable-linger $USER` 开机自启要点；按独立审阅意见补齐 CI `--network=none` + `--daily-review-time ""` 彻底杜绝 21:30–22:59 外发请求、升级 `--cap-drop=ALL` 断言检查全部 5 项能力位（含 `CapBnd=0`）、改用 `tee` 流式日志防错误隐藏、在 `.dockerignore` 补齐 `**/` 递归忽略、`Dockerfile` 补 `DEBIAN_FRONTEND=noninteractive` 与 tmpfs `nodev`。
- **验证与同口径对比（`6a25f54` → 本次提交）**：
  - 单元测试：`318 passed → 322 passed`（`uv run pytest -v`）；多线程语句覆盖率保持 **`92.73%` (`covered=10569/11397, miss=828`)**；
  - 离线检索（`fts5_bm25`）：保持 `38/40 (95.0%)`；五树 AST 中文注释缺失 **`0`**，四树 `# type: ignore` 为 **`0`**，全仓 Markdown 相对链接断链 **`0`**，`git diff --check` 零告警；
  - Linux CI 实容器验证：待推送 PR 后由 GitHub Actions `ubuntu-latest` `docker-sandbox` 与 `verify` 双任务同步验真。
- **已知边界与下一步**：极简 `python:3.12-slim-bookworm` 镜像默认不装 `git` 以保持最小攻击面，故容器内调用 `cmd_git_status` 会明确返回 `错误：找不到可执行程序 git。`；若需通过交互向导写 `config/models.dsl`，可直接在宿主机编辑或一次性执行 `docker run --rm -it --user "$(id -u):$(id -g)" -v "$PWD/config:/app/config" --entrypoint python my-helper-v2:local -m personal_assistant setup`。

### [2026-12-05] 分离只读应用配置与可写用户凭据目录并实现可热启停 ProactiveRuntime（Issue `#143`，分支 `feat/issue-143-user-config-and-proactive-runtime`）
- **背景与目标**：为支持只读 `config/` 容器沙箱下的在线凭据配置与远程控制面热运维，按小步原子提交完成三项基础能力：（1）在共享文件/Shell 安全底座全面封锁 `data/config` 整棵子树与 `data/state/web_auth.token` / `web_tickets.json`；（2）通过 `MY_HELPER_USER_CONFIG` / `user_config_dir` 解耦只读 `config/tools.json` 与可写用户凭据目录；（3）实现零第三方依赖的持久化 Telegram 配置存储与线程安全可热启停 `ProactiveRuntime`。
- **核心改动**：
  - **Commit 1（`a745172`）— 安全底座封锁 `data/config` 与 Web 鉴权令牌（[../personal_assistant/shared/files_policy.py](../personal_assistant/shared/files_policy.py)、[../personal_assistant/shared/__init__.py](../personal_assistant/shared/__init__.py)、[../plugins/tools/shell_tools.py](../plugins/tools/shell_tools.py)、[../tests/test_architecture.py](../tests/test_architecture.py)、[../tests/test_security_sandbox.py](../tests/test_security_sandbox.py)）**：`DEFAULT_REJECT_SEGMENTS` 新增 `telegram.json`、`web_auth.token`、`web_tickets.json`，新增多段敏感路径守卫 `DEFAULT_REJECT_PATHS = (("data", "config"),)`、`is_sensitive_path()` 与共享 `protected_data_subdirs()`；`collect_protected_inodes` 对 `data/config` 与非 `.git` 敏感目录（含自定义非 `data` 命名的数据根目录及其 Unicode/大小写等价目录）执行不跟随软链的递归 Inode 采集（`.git` 仍保持单层扫描保性能）；同步接入 `FilesPolicy` 读/写/列举/线性与 FTS5 检索及 `ShellPolicy` 命令/通配符/`grep`/`rg`/`git diff` 负向排除。
  - **Commit 2（`94db32a`）— 可写用户凭据目录 `MY_HELPER_USER_CONFIG` 与只读 `tools.json` 分离（[../personal_assistant/shared/primitives.py](../personal_assistant/shared/primitives.py)、[../personal_assistant/assistant/commands.py](../personal_assistant/assistant/commands.py)、[../personal_assistant/assistant/app.py](../personal_assistant/assistant/app.py)、[../tests/conftest.py](../tests/conftest.py)、[../tests/test_models_dsl.py](../tests/test_models_dsl.py)、[../tests/test_docker_deploy.py](../tests/test_docker_deploy.py)）**：在 `shared/primitives.py` 新增 `normalize_unfollowed_path` / `reject_symlink` / `ensure_private_dir`；`AssistantApp` 与 `build_app()` 新增 `user_config_dir`（读取 `MY_HELPER_USER_CONFIG`，未设置时回退 `config_path.parent` 保持宿主机零破坏），`load_models_config` / `build_llm` / `build_consolidator_llm` / `build_watch_llm` / `models_overview` / `reload_llm` / `configure_model` 统一单轨消费 `self.user_config_dir`，保存时拒绝软链并以 `0700` 目录 + `0600` 文件落盘；`tests/conftest.py` 补齐 `MY_HELPER_USER_CONFIG` / `LLM_WATCH_MODEL` 环境变量隔离，并保持原样传参避免预解析绕过符号链接单测。
  - **Commit 3–4（`2fa5f44`、`d53bf6a`）— 持久化 Telegram 配置与可热启停 `ProactiveRuntime` 及回环并发/状态机差分测试（[../personal_assistant/assistant/proactive_runtime.py](../personal_assistant/assistant/proactive_runtime.py)、[../tests/test_proactive_runtime.py](../tests/test_proactive_runtime.py)）**：新增 `TelegramStoredConfig`（零重复校验，直接复用 `TelegramBotConfig`、`TelegramClient`、`WatchmanPolicy` 与 `require_non_negative_float`）、`load_telegram_config` / `save_telegram_config`（防目录与文件软链、`0700`/`0600` 原子写盘、损坏 fail-loud、脱敏视图 `redacted_dict()`）以及线程安全 `ProactiveRuntime`（`_op_lock` 串行化启停变更、`_state_lock` 支撑 O(1) 无阻塞 `status()`、并发广播 `request_stop_all()` 与共享截止时间回收全部守护线程、毫秒级打断阻塞 `getUpdates` 与启动期 `getMe`、`test_connection` 全链路脱敏）；补齐回环热启停测试、100 步固定种子影子模型状态机差分测试与多线程并发压力测试，并连续 5 遍零偶发通过。
  - **Commit 5（`58474aa`）— 架构文档同步（[architecture.md](architecture.md)、[dev-log.md](dev-log.md)）**：同步更新共享底座安全策略、用户凭据目录隔离与 `ProactiveRuntime` 架构说明。
  - **Commit 6–7（`6e44dee`、`222bdd6`）— 独立审阅安全与并发加固（[../plugins/tools/shell_tools.py](../plugins/tools/shell_tools.py)、[../personal_assistant/ai/providers/http.py](../personal_assistant/ai/providers/http.py)、[../personal_assistant/assistant/telegram_client.py](../personal_assistant/assistant/telegram_client.py)、[../personal_assistant/assistant/app.py](../personal_assistant/assistant/app.py)、[../personal_assistant/assistant/proactive_runtime.py](../personal_assistant/assistant/proactive_runtime.py)）**：`shell_tools.py` 抽取共享 `_policy_data_roots` 与 `_protected_dir_variants`，按相对 `policy.cwd` 生成 `rg`/`git diff` 排除项（覆盖自定义 `data_root` 与 `cwd=data`）并为 BSD/GNU `grep` 补充大小写字符类通配符与 Unicode 兄弟目录排除；统一 `http.py` 的 `_URL_USERINFO_RE` 修复含 `@` 代理密码脱敏并在 `telegram_client.py` 删除重复正则同时补齐 `/bot<token>` 与通用 Telegram 令牌正则脱敏；`AssistantApp` 严格拒绝空白 `user_config_dir`；`ProactiveRuntime` 补齐 `_stop_active_locked` 状态复位、局部构造/启动失败自动回滚、轮询崩溃级联回收同批守护线程，以及 `_stop_epoch` 停机纪元与锁内无重入 `_snapshot_locked()`，补齐全部故障注入与安全回归单测。
- **验证与同口径对比（`3448350` → 本次提交）**：
  - 单元测试：`322 passed → 333 passed`（`uv run pytest -v`，含 `tests/test_proactive_runtime.py` 连续 5 遍稳定性零偶发、零死锁、零线程与凭据泄漏）；
  - 多线程语句覆盖率（`uv run python scripts/coverage_report.py --fail-under 90`）：`92.73% → 92.96%`（`covered=11151/11996, miss=845`；`app.py` `98.15%`、`proactive_runtime.py` `93.25%`、`files_policy.py` `91.64%`、`primitives.py` `91.57%`、`shell_tools.py` `91.11%`、`commands.py` `90.56%`）；
  - 离线检索（`fts5_bm25`）：保持 `38/40 (95.0%)`；五树 AST 中文 `#` 注释缺失 **`0`**，四树 `# type: ignore` 为 **`0`**，全仓 17 份受管 Markdown 相对链接断链 **`0`**，`git diff --check` 零告警。
- **已知边界与下一步**：本 PR 聚焦底层凭据隔离与 `ProactiveRuntime` 内核，未改动 `scripts/telegram_bot.py` 与 `scripts/web_chat.py`；后续 PR 可直接基于 `MY_HELPER_USER_CONFIG` 与 `ProactiveRuntime` 接入统一 Web 控制台设置页与容器一体化入口。

### [2026-12-05] 零手写配置网页引导、2 分钟一次性登录链接、主动控制面板与 Docker 命名卷统一入口（Issue `#145`，分支 `feat/issue-145-foolproof-onboarding-and-docker-entry`）
- **背景与目标**：承接 Issue `#143` 的只读/可写配置分离与 `ProactiveRuntime`，彻底消除新手首次部署需要手写 `.env`/`models.dsl`、提前 `mkdir -p data` 与手动对齐 UID 权限的门槛，保留原有 Web Chat 完整流式对话能力，补齐 Akashic 风格 2 分钟一次性 `#t=` 登录链路、网页主动值班设置面板与 Docker 命名卷统一只读沙箱入口。
- **核心改动**：
  - **Commit 1（`e19b891`）— 一次性登录票据与 HttpOnly Cookie 会话原语（[../personal_assistant/assistant/web_auth.py](../personal_assistant/assistant/web_auth.py)、[../tests/test_web_auth.py](../tests/test_web_auth.py)）**：纯标准库实现 `WebAuthStore`（`0700` `data/state/` + `0600` `web_auth.token` / `web_tickets.json`、进程内互斥锁 + POSIX 目录级 `flock` 跨进程同步、全路径拒软链含悬空软链、磁盘仅存 SHA-256 哈希、首次兑换原子销毁防并发重放、HMAC-SHA256 签名 `<exp>.<hex_mac>` 会话 Cookie 及 `verify_bearer_header` 共享恒定时间校验）；单测覆盖 8 线程并发抢兑 1 票仅 1 胜、过期清理与 32 上限、伪造篡改拦截与跨实例互通。
  - **Commit 2（`b0bcc06`）— Web 鉴权握手、Telegram 热启停与 WATCH/jobs 管理接口（[../scripts/web_chat.py](../scripts/web_chat.py)、[../personal_assistant/assistant/watch_store.py](../personal_assistant/assistant/watch_store.py)、[../personal_assistant/assistant/proactive_runtime.py](../personal_assistant/assistant/proactive_runtime.py)、[../scripts/telegram_bot.py](../scripts/telegram_bot.py)、[../tests/conftest.py](../tests/conftest.py)、[../tests/test_web_chat.py](../tests/test_web_chat.py)、[../tests/test_models_dsl.py](../tests/test_models_dsl.py)）**：在 `WatchStore` 新增单锁防软链 64KB 上限 `write_watch_instructions()`；将异步信号安全管道停机逻辑抽离为共享 `install_graceful_shutdown` 供 `scripts/telegram_bot.py` 与 `scripts/web_chat.py` 复用（零跨文件重复）；`scripts/web_chat.py` 接入 `/api/auth/status`、`/api/auth/ticket`、`/api/auth/logout`、`/api/telegram`、`/api/telegram/test`、`/api/telegram/setup`（留空自动保留已存 Token）、`/api/watch`、`/api/watch/instructions`、`/api/jobs`、`/api/jobs/cancel` 及 `--require-auth` / `--enable-proactive` / `--login-url` / `--public-port`（自动将对外映射端口并入 `Host`/`Origin` 白名单），并验证真实子进程零配置启动与 `SIGTERM` 优雅退出。
  - **Commit 3（`54598e1`）— 网页端 `#t=` 自动登录、首次零配置填 Key 引导与三标签主动面板（[../scripts/web_ui.html](../scripts/web_ui.html)、[../tests/test_web_chat.py](../tests/test_web_chat.py)）**：纯原生 HTML/CSS/JS（零外部 CDN、零 `window.prompt`），启动自动解析 `#t=` 并立即 `history.replaceState` 清历史换取 `HttpOnly` Cookie、未认证展示含 `--login-url` 命令提示的中文登录卡片、未配置模型时自动弹出「欢迎使用：只需填一个模型 API Key 即可开聊」弹窗，顶栏新增「主动值班与设置」三标签面板（模型配置 / Telegram 主动值班 / 嘱托与待看）并通过 Node 全脚本语法与票据解析校验。
  - **Commit 4（`569a760`）— Docker 命名卷零权限坑统一入口与 Linux 实容器全链路 CI（[../Dockerfile](../Dockerfile)、[../compose.yaml](../compose.yaml)、[../.env.example](../.env.example)、[../.github/workflows/test.yml](../.github/workflows/test.yml)、[../tests/test_docker_deploy.py](../tests/test_docker_deploy.py)）**：`Dockerfile` 配置 `MY_HELPER_USER_CONFIG=/app/data/config`、`EXPOSE 8765`、免代理直探 `/api/auth/status` 的 `HEALTHCHECK` 与默认 Web+主动统一 `ENTRYPOINT`；`compose.yaml` 切换为命名卷 `data:/app/data`、仅映射 `127.0.0.1:${MY_HELPER_PORT:-8765}:8765`、保留全部内核硬隔离并注释宿主机挂载与 `host.docker.internal` 代理；升级 `docker-sandbox` CI 在 `--network=none` 只读非 root 实容器内验真零配置启动、`--login-url` 换 Cookie、网页填 Key 写 `0600 /app/data/config/models.dsl`、编辑 `WATCH.md` 与 `SIGTERM` 退场，并在单测中对 CI 内嵌 Python 做 AST 语法守卫。
  - **Commit 5（本次文档提交）— 同步 README 三步上手指南、架构文档与交接日志（[../README.md](../README.md)、[architecture.md](architecture.md)、[dev-log.md](dev-log.md)）**。
- **验证与同口径对比（`58d402b` → 本次提交）**：
  - 单元测试：`333 passed → 345 passed`（`uv run pytest -v`，零失败、零跳过）；
  - 多线程语句覆盖率（`uv run python scripts/coverage_report.py --fail-under 90`）：`92.96% → 92.94%`（`covered=11432/12301, miss=869`；新增 `web_auth.py` `95.36%`、`proactive_runtime.py` `92.17%`、`watch_store.py` `92.24%`）；
  - 离线检索（`fts5_bm25`）：保持 `38/40 (95.0%)`（recall `0.9483` / MRR `0.9483` / `negative_clean_rate=1.0`）；
  - 静态守卫：五树 AST 中文 `#` 注释缺失 **`0`**（`2130` 个定义），四树 `# type: ignore` 为 **`0`**，全仓 `17` 份受管 Markdown 相对链接断链 **`0`**，`docker compose config -q` 通过，`git diff --check` 零告警；
  - 实模评测口径：本次仅涉及 Web 鉴权、控制面 UI、观察存储写接口与 Docker 容器入口，未改动检索/记忆/提示词/上下文，沿用既有实模基线。
- **已知边界与下一步**：Docker 默认仅映射 `127.0.0.1:${MY_HELPER_PORT:-8765}:8765`；如需经宿主机代理访问 Telegram，需取消 `compose.yaml` 中 `extra_hosts` 注释并在网页端填写 `http://host.docker.internal:<端口>`；后续推送 PR 后由 GitHub Actions `ubuntu-latest` 的 `verify` 与 `docker-sandbox` 双任务完成实容器端到端验收。

---

## 六、后续迭代追加记录模板

```markdown
### [YYYY-MM-DD] <简短标题>（Issue `#N`，Commit `<short-sha>`）
- **背景与目标**：说明问题根因、设计取舍与涉及模块。
- **核心改动**：列出关键文件与核心机制变化。
- **验证与同口径对比（`<old-sha>` → `<new-sha>`）**：
  - 单元测试：`XX passed`
  - 离线/实模评测（注明数据集口径、Judge 版本与失败/退步项）：...
- **已知边界与下一步**：如实说明残余限制与后续跟进项。
```
