# My Helper v2 架构基线、工程权衡与演进日志（跨模型交接文档）

> 本文档按「当前架构快照 → 关键工程权衡（ADR） → 真实排坑与红队修复档案 → 同口径评测总账 → 近期迭代明细」组织。
> 新会话或切换模型后，先通读本文件第 1–4 节与根目录 [AGENTS.md](../AGENTS.md)，即可准确掌握最新代码状态与设计边界。

---

## 一、当前架构快照与核心不变量（最新主干基线）

1. **零第三方运行依赖**：生产代码仅使用 Python 3.12+ 标准库（`urllib`、`http.client`、`sqlite3`、`threading`、`http.server`、`shlex`、`ipaddress`、`unicodedata` 等）；`pytest` 仅作开发测试依赖。
2. **三层单向依赖漏斗（`ai ← agent ← assistant`）与 Layer 1 Pi ch04 三层翻译架构**：
   - `personal_assistant/ai/`（Layer 1，零向上依赖）：
     - **第二层·事件与契约协议层**（`protocol.py`，零内部依赖）：厂商中立的 `Context` / `Message`（`UserMessage`、`AssistantMessage`、`ToolResultMessage`）/ `ToolSchema` / `ToolCall`、12 种规范流式事件（`StreamStart`、`TextStart/Delta/End`、`ThinkingStart/Delta/End`、`ToolCallStart/Delta/End`、`StreamDone`、`StreamError`）、`ThinkingLevel` + `clamp_thinking_level`、`CacheRetention`、`ModelProfile`（单一路由键 `api`，拒绝废弃 `provider`）、`ModelsConfig.roles`、翻译器宪法 `ApiProvider` 与前台句柄协议 `ModelInvoker`；
     - **第一层·统一前台与通讯录**（`registry.py`，仅依 `protocol.py`）：`stream()` / `stream_simple()` / `complete()`、`ApiProviderRegistry`（支持 `copy()`/`snapshot()`/`restore()`）、`ModelClient`（线程局部 `last_usage`）/ `NoopModelClient` 与 `from_model_profile()` / `from_env()`；
     - **第三层·原生协议翻译器**（`providers/`）：共享 `http.py`（重试、429 `Retry-After`、密钥脱敏、通用 `iter_sse_events`）+ 四大原生翻译器 `openai_completions.py`（`openai-completions`）、`openai_reasoning.py`（`openai-reasoning`，DeepSeek Reasoner / R1 推理方言）、`anthropic_messages.py`（`anthropic-messages`）、`google_genai.py`（`google-generative-ai`），导入期自动注册；接入全新模型厂商只需 1 个 `ApiProvider` 翻译器 + 注册 + `models.dsl` 的 `api` 字段；
     - **中立 KV Cache 观测**（`cache.py`）：基于中立 `serialize_context` 与 `TrackingModelClient` 按会话统计本地前缀复用率、服务端缓存命中率与三元输入账本（`cache_read_tokens` / `cache_write_tokens` / `uncached_input_tokens` 及写入复用比 `cache_write_utilization`），跨厂商热切换统计连续且遇 `StreamError` 不污染指标。
   - `personal_assistant/agent/`（Layer 2）：仅依赖 `ai/`，彻底清除 OpenAI 字典渗透（无 `to_openai_schema`/`to_openai_dict`/`extract_tool_calls`）；包含中立 `Context` 驱动的单层 ReAct 循环（`iter_react` / `run_react`，`done.reason != "toolUse" or not assistant_msg.tool_calls` 自然结束、遇 `StreamError` 透传退出，支持单步 `convert_to_llm: ContextTransformer`、三阶段分批执行与 `before_tool_call` / `after_tool_call` 钩子）、纯值对象工具递进类型（`Tool(ToolSchema)` + `ToolExecutionResult` + `PreparedToolCall` + `bind_tool_context`，5 步垂直工具流水线与真结构化 `is_error`，`ToolRegistry.schemas()` 仅导出中立签名）与零业务字段 `PluginContext` 五大插件主板插槽（`Plugin(ABC)`），零业务路径、插件名或配置段硬编码；
   - `personal_assistant/assistant/`（Layer 3）：Markdown 记忆与内置零索引 `LinearRetriever` 兜底（`memory.py` / `memory_lifecycle.py` / `builtin_tools.py`）、Layer 3 工具扩展定义与展示目录（`tool_definitions.py`：`ToolDefinition` / `ToolExtensionContext` / `wrap_tool_definition` / `ToolPresentationCatalog`）、零内部依赖底座（`common.py` / `text_search.py` / `files_policy.py`）、上下文与 KV Cache 装配引擎（`context.py` / `prompts.py`）、SQLite 会话存储（`db.py`）、外层回合预算与统一编排（`app.py`，暴露常驻 `app.tools`、`app.tool_catalog` 与 `app.context_assembler` 并支撑 `evals/` 统一 `AssistantApp(auto_consolidate=False)` 装配）、后台沉淀（`consolidator.py`）及终端入口（`cli.py`）；
   - 顶层 `evals/` 与 `plugins/`、`tests/` 平级，双向隔离守卫、`ai/` 内部三层解耦守卫、上层零 OpenAI 方言符号守卫及 `personal_assistant/`、`plugins/`、`scripts/`、`evals/` 四棵目录树零 `# type: ignore` 静态硬守卫由 [../tests/test_architecture.py](../tests/test_architecture.py) 强制执行。
3. **五大主板插件插槽与生命周期**：
   - Slot 1 `Tool`（`plugins/tools/plugin.py` 扫描命名空间子包 `custom_tools`、`shell_tools`、`web_tools`、`history_tools`、`study_tools`，单轨消费主板注入的配置与 `data_root`）；
   - Slot 2 `RetrieverProtocol`（`plugins/fts5_retriever.py`，未挂载时由 `LinearRetriever` 兜底）；
   - Slot 3 `ConfigCompilerProtocol`（`plugins/models_dsl.py`，支持 `api`/`reasoning`/`max_tokens`/`cache_retention` 及 `anthropic`/`gemini`/`deepseek-reasoner` 等内置预设，`render` 采用显式强类型具名参数，核心参数对齐纯通用协议、扩展参数收敛于插件侧）；
   - Slot 4 `ApiProvider`（直接复用 Layer 1 宪法，供外部/私有协议插件通过 `PluginContext.register_provider()` 零核心改动扩展，由 `ToolsConfig.build_provider_registry()` 与内建四大翻译器合并为应用级隔离副本）；
   - Slot 5 `ObserverProtocol`（`plugins/telemetry.py`，显式字段累加与有界 MRU 会话账本，遇 `StreamError` 或 `turn_aborted` 自动清理在途态）；
   - 所有插件在启动期仅执行一次 `initialize()`，零跨插件横向导入，并在 `AssistantApp.close()` 时经 `terminate_all()` 统一释放资源。
4. **纵深安全与测试隔离基线**：
   - 文件层：零内部依赖的 `files_policy.py` 执行 `NFKC + casefold()` + 零宽格式符剥离 + `protected_inodes(data_root)` 敏感目标 `(st_dev, st_ino)` Inode 校验（统一覆盖读写、`list_files` 与检索遍历），写权限严格收敛于 `data/workspace/`；
   - Shell 层：`shell=False`、隔离空 `HOME`、`find` 独立只读表达式白名单（不因 `--` 绕过且禁 `-L`/`-H`）、`ls`/`wc`/`rg` 边界加固、语法级逐子命令只读 `git` 白名单、`pytest` 强制限定 `tests/` 与 `--ignore=data`、1 MB 流式管道上限与 `os.killpg` 进程组强杀；
   - 网络与防注入层：直连 `http.client` + `socket.create_connection((pinned_ip, port))` + TLS SNI/证书校验防 DNS Rebinding（支持非 ASCII URL/IDNA 编码与每次阻塞读前刷新 socket 剩余截止超时，天然不读环境代理）、`allow_fake_ip` 默认关闭、同轮触发 `risk="network"` 工具后硬性锁死 `save_rule`；
   - 单测与静态守卫层：[../tests/conftest.py](../tests/conftest.py) 全局 `autouse` fixture 默认隔离宿主机 `.env`、`LLM_*` 环境变量、`config/models.*` 与 `default_registry()`（当前确定性单测 `242 passed`，四棵非测试目录树 `# type: ignore` 均为 `0`）。

---

## 二、关键架构决策与工程权衡（ADRs & Trade-offs）

### ADR-1：保持极简单层 `react.py` 核心循环纯净，将安全预算下放至 Layer 3 `_GuardedTurnLLM`
- **背景**：移除早期硬编码 `MAX_TOOL_ROUNDS = 4` 与 `tools=None` 强行总结后，内核回归自然终止，但在工具持续报错或参数被 `max_tokens` 截断时存在无限重试消耗费用与锁死会话的风险。
- **决策**：不在 Layer 2 `agent/react.py` 重新塞回业务计数器或中文降级文案，而是在 Layer 3 `AssistantApp._run_stream_turn` 外层用 `_GuardedTurnLLM`（实现 `ModelInvoker`）包装底层流式调用，实施单轮步数（`24`）、累计 Token（`250,000`）、墙钟（`180s`）、连续等价工具调用（`3` 次）与 `StreamDone.reason == "length"` 截断工具调用五项熔断。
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

### 5.1 早期至中期关键里程碑摘要

| 阶段 / Commit | 核心变更 | 结果与意义 |
| --- | --- | --- |
| `8ea727e` ~ `383d956` | Step 1–4 最小 ReAct 循环、白名单 `ToolRegistry`、纯 Markdown 记忆与 SQLite `StateStore` | 确立零第三方依赖、工具异常转观察回传模型的自愈闭环 |
| `7f32529` ~ `f08b187` | `MEMORY.md` 限长索引会话内冻结 + 阈值后台沉淀 `consolidator.py` + `memory_lifecycle.py` 冲突替换与过期归档 | 解决前缀膨胀击穿 KV Cache 与旧记忆冲突、过期日程污染问题 |
| `d2e20e3` ~ `263cf37` | 实现 SQLite FTS5 + BM25 双语检索插件，并将评测代码与数据统一收拢至顶层 `evals/` | LoCoMo Search 200 题 Recall 由 `42.8%` 提升至 `68.5%`，产品包与评测包双向解耦 |
| `3510a16` ~ `cf85539` | 落地 `ai ← agent ← assistant` 三层单向依赖漏斗、五大 `Plugin(ABC)` 插槽、`models_dsl` 与 `reasoning_provider` | 通过 AST 与子进程断层测试验证每层可剥离上层独立运行 |
| `ee36ba3` ~ `119cd07` | 移除内核 `MAX_TOOL_ROUNDS`、激活强类型 `ToolCall` / `ThinkingDelta` / `ToolStart`、加固 `web_chat.py` 防 CSRF 与 `shell_tools.py` 防 `pytest` 两步执行 | 打通流式推导协议并封堵首批本地 Web 与命令行高危向量 |
| `932a72c9` ~ `623f357` | 插件单次 `initialize()` 解耦、`StateStore.append_turn` 成对原子落库、`study_tools.py` 间隔复习卡片与前后台 `consolidator` 双模型分槽 | 完成个人学习助手核心功能叠加 |

---

### [2026-11-26] 插件正交解耦、Layer 2 洋葱微内核提纯与默认参数推断（Issues `#68` / `#69`，Commits `d15ed09`、`f039de1`）
- **目标与思路**：
  1. 消除 `plugins/tools/history_tools.py -> plugins.fts5_retriever` 跨插件导入耦合，并将 `972` 行的 `memory.py` 拆分为单一职责模块；
  2. 清除 Layer 2 `agent/plugins.py` 中残留的业务目录字面量、具名插件配置键、动态 `type()` 造类与 `object.__setattr__`，实现 `AssistantApp._tool_registry` 启动期单次构建与 `ToolSchema.required` 默认参数自动推断。
- **核心改动**：
  - 新增零内部依赖底座 `personal_assistant/assistant/text_search.py` 与 `personal_assistant/assistant/files_policy.py`（后于 `#129` 迁至 [../personal_assistant/shared/text_search.py](../personal_assistant/shared/text_search.py) 与 [../personal_assistant/shared/files_policy.py](../personal_assistant/shared/files_policy.py)），新增 [../personal_assistant/assistant/builtin_tools.py](../personal_assistant/assistant/builtin_tools.py)，`memory.py` 精简至 `570` 行；
  - `ToolSchema` 支持精确 `required`，`build_tool` 自动识别 Python 默认参数与执行期 `accepted_context_keys`，`iter_react(..., tool_context=turn_ctx)` 按轮注入动态上下文，`plugins.py` 精简至 `431` 行并由 `test_architecture.py` AST 硬守卫锁死零业务字面量。
- **验证结果（`cede4bb` → `f039de1`）**：确定性单测 `167 → 179 passed`；16 场景实模配对回归保持 `15/16 (93.75%)`，因省略默认参数重复输出，`completion_tokens` 由 `12,674` 降至 `9,919`（`-21.7%`），服务端 KV Cache 命中率升至 `82.37%`。

---

### [2026-11-26] 红队安全闭环、外层回合预算与沉淀韧性、评测去泄漏及文档口径修订（Issues `#72` / `#73` / `#74`，Commits `c761c81`、`1ad1e0d`、`1b421d2`）
- **背景与目标**：针对独立四路红队与代码审查暴露的安全绕过、无限循环/沉淀退避缺失及评测可信度问题，按文件零交集拆分为三条正交 PR 依次通过独立二审合入主干，全程保持 Layer 2 `personal_assistant/agent/react.py` **0 行改动**。
- **核心改动**：
  1. **评测去泄漏与单测宿主隔离（Issue `#74` / PR `#75`，`c761c81`）**：
     - 清除 `evals/memory_eval.py` 评分提示词中的公开集人物名（`Caroline` / `Melanie`），升级为 `JUDGE_PROMPT_VERSION = "v2-neutral"` 并在报告中记录 `prompt_sha256`、`model` 与 `self_judged`；补齐单场景异常隔离与短 ASCII 词边界匹配（避免 `"Go"` 误中 `"Google"`），收紧 `memory_scenarios.jsonl` 断言并兼容 `"企微"` / `"企业微信"`；
     - `evals/agent_eval.py` 改为逐题独立临时 `MemoryStore`；`evals/cli.py` 与 `.github/workflows/test.yml` 增加 `--fail-under 0.90` 与 `timeout-minutes: 10`；新增 [../tests/conftest.py](../tests/conftest.py) 全局隔离宿主机 `.env`、环境变量与 `models.*`。
  2. **沙箱绕过、SSRF 二次解析与规则注入封堵（Issue `#72` / PR `#77`，`1ad1e0d`）**：
     - [../personal_assistant/shared/files_policy.py](../personal_assistant/shared/files_policy.py) 统一实现 `Cf` 格式符剥离 + `NFKC + casefold()` 与受保护目录有界递归 `(st_dev, st_ino)` 采集，彻底拦截 macOS APFS `ſ -> s` 折叠与硬链接绕过；
     - [../plugins/tools/shell_tools.py](../plugins/tools/shell_tools.py) 实装逐子命令只读 `git` 白名单（封堵 `git branch -D/-m/--edit-description`、`git log -p` 及 `git show`/`diff` 裸 `<blob>`/`<tree>`/空树 SHA，自动为 `git diff` 注入 `:(exclude,glob,icase)` 敏感路径排除），启用隔离空 `HOME`、1 MB 流式管道上限与 `os.killpg` 整组强杀（含父进程秒退后残留持管道孙进程回收）；
     - [../plugins/tools/web_tools.py](../plugins/tools/web_tools.py) 实装 `_PinnedHTTPConnection` / `_PinnedHTTPSConnection` 直连已校验 IP 消除 DNS Rebinding、`ProxyHandler({})` 禁系统代理、`allow_fake_ip` 默认关闭、NAT64/6to4/Teredo 私网拦截与单调总截止时间；
     - [../personal_assistant/assistant/builtin_tools.py](../personal_assistant/assistant/builtin_tools.py) 与 [../personal_assistant/assistant/prompts.py](../personal_assistant/assistant/prompts.py) 增加 `rules/` 注入非越权边界声明与 `save_rule` 双重门控（同轮运行过 `risk="network"` 工具即硬拒，且校验显式长期规则设定意图）；[../scripts/web_chat.py](../scripts/web_chat.py) 补齐安全响应头、SSE `closing()` 与 `--auth-token` / `MY_HELPER_WEB_TOKEN` 常量时间 UTF-8 Bearer 鉴权。
  3. **外层回合预算、原子上下文快照与沉淀退避（Issue `#73` / PR `#76`，`1b421d2`）**：
     - [../personal_assistant/assistant/app.py](../personal_assistant/assistant/app.py) 新增 `_GuardedTurnLLM` 五维预算熔断、沉淀滞后自适应历史滑窗（`20 -> 60` 条 / `24,000` 字符，首条对齐 `user`）、`finally` 分支（覆盖 `GeneratorExit` 等 `BaseException`）流中断 `turn_tag` 回滚、`untrusted_tool_seen` 联动注入、`_llm_lock` 串行热重载与 `close()` 插件 `terminate_all()`；
     - [../personal_assistant/assistant/db.py](../personal_assistant/assistant/db.py) 新增 `get_context_snapshot()` 单锁原子读取二元组；[../personal_assistant/assistant/consolidator.py](../personal_assistant/assistant/consolidator.py) 新增 `max_batch_messages=24`、按会话指数退避冷却（默认 `2s` 起步至 `256s`）与写锁内 `_filter_safe_operations` 在途 `(turn#...)` 事实保护；
     - [../personal_assistant/ai/cache.py](../personal_assistant/ai/cache.py) 与旧版 `ai/client.py` 补齐无 `index` SSE 工具流切槽、外发剥离 `finish_reason`、`HTTPError` 脱敏错误体保留与按 `session_key` 隔离的缓存统计。
  4. **诚实文档改写与去泄漏复测**：修订 [../README.md](../README.md)、[mvp-design.md](mvp-design.md) 与本文件，去除夸大措辞，明确披露 `sample_cases.jsonl` 开发集属性、`LongMemEval_oracle` 证据会话子集属性、`LoCoMo conv-26` 单段 19 会话结构、置信区间及跨轮剥离工具观察/非事务写文件边界。
- **验证与复测对比（`f039de1` → `1b421d2`）**：
  - 确定性单元测试：`179 passed → 198 passed`（在 `tests/conftest.py` 宿主隔离下全绿，`react.py` 0 行改动），AST 中文 `#` 注释缺失为 `0`；
  - 离线检索基准（`fts5_bm25`）：40 题 `38/40 (95.0%)`，LoCoMo Search 200 题 `105/200 (52.5%)`（零退步）；
  - 去泄漏 `v2-neutral` 实模复测（`1b421d2`，`prompt_sha256="08e7c0adcb56"`）：16 场景开发集 `15/16 (93.8%)`（KV 命中 `81.31%`，唯一未过项 `chained-three-step-update` 磁盘旧词检查残留 `PostgreSQL`）；`LoCoMo conv-26` 100 题 `80/100 (80.0%)`（95% CI `[71.1%, 86.7%]`，较含具名提示泄漏的旧 `v1` 回落 `4` 题）；`LongMemEval_oracle` 70 题扩充抽样 `63/70 (90.0%)`（95% CI `[80.8%, 95.1%]`，`abstention` 拒答类在零具名示例下 `10/10` 全过，未过项主要为时序先后与日期换算 `temporal-reasoning` `7/10`）。
- **下一步**：当前安全边界、运行期有界性、测试隔离与评测口径均已收敛完备；后续仅在真实伴读场景遇到跨主题零词面重叠召回瓶颈时，按需通过 `RetrieverProtocol` 扩展可选混合检索插件。

---

### [2026-11-26] 去补丁与去双轨兼容提纯：回归单一契约与精简外围沙箱插件（Issues `#79` / `#80`，Commits `956e739`、`6bfe67b`）
- **背景与目标**：清理前期快速演进与红队攻防中遗留的「新旧双轨兼容壳」与「特判补丁堆叠」，使全仓代码回归从数据结构自然生长出来的简洁对称形态，保持核心微内核 `react.py` **0 行改动** 与全部安全防线不退步。
- **核心改动（两路合计净删生产代码逾 810 行，全仓净减近 900 行）**：
  1. **核心层单轨契约提纯（Issue `#79` / PR `#81`，`956e739`）**：
     - `StreamDone` 原生携带强类型 `finish_reason: str | None = None`，彻底拔除往业务 `message` 字典塞 `"finish_reason"` 及下游三处外发剥离补丁；SSE `tool_calls` 拔除 60 余行跨帧猜槽状态机，回归 7 行标准 `index` 归槽；
     - 删除废弃 `AssistantApp.build_tools()`、`cli.py` 零调用 `build_repl_tools` / `run_repl(tools=...)` 分支及 `memory.py` 搬家重导出兼容壳；`AssistantApp` 暴露只读属性 `app.tools`，`MemoryToolsetProvider` 彻底移除全部构造期闭包回调（`get_user_message` / `get_today` / `turn_tag` / `on_remember`），动态回合状态 100% 统一经 `tool_context` 注入；
     - 删除 `builtin_tools.py` 硬编码关键词表 `RULE_INTENT_KEYWORDS`（保留正交的 `untrusted_tool_seen` 联网轮锁死 `save_rule` 机制）；将未提交 `(turn#...)` 暂存行隔离全部内聚至 `memory_lifecycle.py` 单点 `_is_inflight_turn_line` 与真实落盘 `applied_texts`，删除 `consolidator.py` 模糊子串过滤补丁（`consolidator.py` 对 `turn#` 100% 零感知）。
  2. **外围沙箱与联网插件去臃肿提纯（Issue `#80` / PR `#82`，`6bfe67b`）**：
     - `web_tools.py`（`824 -> 573` 行，`-30.5%`，`0` 处 `# type: ignore`）：删除 5 个自定义 `urllib.request` 子类（约 180 行），改用标准库 `http.client` + `socket.create_connection((pinned_ip, port))` + `ssl` 直接实现重定向循环（天然不读环境代理、天然钉住已校验 IP 并确定性关闭 `HTTPResponse` 套接字）；
     - `shell_tools.py`（`942 -> 713` 行，`-24.3%`）：删除预派生 `git cat-file -t` 子进程补丁与启发式修订号切分，在语法层直接拦截冒号对象引用 `:`、解引用 `^{`/`@{` 与裸对象哈希（含 4 位起短哈希与 `describe -g<sha>`），无显式安全文件时自动为 `git show`/`git diff` 补 `--stat`；
     - `files_policy.py`（`474 -> 337` 行，`-28.9%`）：移除 512 项 DFS 目录栈与双父链拼装，收敛为轻量单层敏感 Inode 采集与单一父链回溯。
- **验证对比**：确定性单测保持 `198 passed`，离线检索保持 `38/40 (95.0%)`，AST 中文 `#` 注释与架构纯度守卫 `0` 违规。

---

### [2026-11-27] 三层核心净洁提纯、外围插件单轨化、评测统一装配与全仓零 `# type: ignore` 收官（Issues `#83` / `#84`，Commits `a775b7e`、`5c7785c`）
- **背景与目标**：在 Wave 6 清除高频补丁后，继续沿「最小对称原语」收官两类残余耦合：其一是三层核心中仍存在的配置散包传参、`ModelsConfig` 业务角色字段、`PluginContext` 业务化绑定与 `transform_context` 冗余钩子；其二是外围 `plugins/` 的旧配置文件回退与重复工具函数、`evals/` 手搓装配（导致 `agent_eval.py` 漏传 `case["today"]` 存在时效用例到期隐患）、`scripts/` 测试迁就补丁及外围目录残余 `# type: ignore`。
- **核心改动**：
  1. **阶段一：三层净洁核心提纯（Issue `#83` / PR `#85`，`a775b7e`）**：
     - Layer 1 `ai/`：`ProviderFactory` 改为 `ModelProfile` 直通工厂（`from_model_profile(profile)`）；`ModelsConfig` 以通用 `roles: dict[str, str]` 取代硬编码业务角色字段；
     - Layer 2 `agent/`：`Tool(ToolSchema)` 回归纯值对象并提炼 `bind_tool_context()`；`react.py` 删除未使用的 `transform_context`，仅保留单步 `convert_to_llm`；`PluginContext` 清零业务字段与 `tool_bindings()`，由 Layer 3 `commands.py._build_plugin_bindings()` 注入运行时绑定；
     - Layer 3 `assistant/`：`MemoryStore` 抽出内置零索引 `LinearRetriever` 兜底；`common.py` 沉淀 `today_shanghai`、`parse_iso_date`、`require_positive_int`、`atomic_write_text`；`assistant/__init__.py` 改为按需懒加载导出；`personal_assistant/` 全目录清零 `# type: ignore`。
  2. **阶段二：外围插件单轨化、评测统一装配与四树零 `# type: ignore` 收官（Issue `#84` / PR `#86`，`5c7785c`）**：
     - **外围插件 `plugins/`**：`shell_tools.py` 与 `web_tools.py` 移除 `from_config` 与 `config_path` 回退，统一单轨消费主板注入配置字典；`study_tools.py` 复用 `common.py` 原子写盘与日期工具，移除冗余 `project_root` 与隐式 CWD `Path("data")` 兜底（缺省显式报错）；`fts5_retriever.py` 与 `history_tools.py` 复用 `text_search.py` 新增的 `validate_retrieval_thresholds` / `parse_retrieval_thresholds`，删除 `_HistoryThresholdConfig` 鸭子协议与未使用分词重导出；`ConfigCompilerProtocol.render` 与 `ModelsDSLCompiler.render` 改为显式强类型具名参数（Layer 2 协议零 `consolidator` 业务名泄漏，具体插件以带默认值可选参数扩展）；`telemetry.py` 移除 `getattr`/`setattr` 反射累加及 0 生产调用的 `recent_turns`/`recent_tasks`（`config/tools.json` 同步切换为 `max_sessions`）；删除冗余 `plugins/tools/__init__.py`；
     - **评测统一装配 `evals/`**：`AssistantApp` 支持接收外部预加载 `tools_config`（按所有权释放）与 `auto_consolidate=False`；`evals/agent_eval.py` 改为基于 `AssistantApp(..., auto_consolidate=False, today_fn=...)` 执行并透传每题 `case["today"]` 修复 2026-11-30 时效到期隐患；`evals/memory_eval.py` 与 `evals/public_benchmarks.py` 移除 `setup_step_count` 旧格式双轨（统一 `shared_setup`）、通过 `AssistantApp` + `app.consolidator` 使双模型沉淀真实生效，并将 `_contains_keyword` 升级为无长度魔法阈值的全长度纯 ASCII 字母数字边界匹配；`evals/cli.py` 单次加载 `ToolsConfig` 向下透传、支持 `--consolidator-model` 并清理未使用导入；
     - **入口脚本与静态守卫**：`scripts/web_chat.py` 移除迁就旧测试桩的 `auth_token` 三元分支，复用 `_is_loopback_host` 与 `StateStore.get_context_snapshot(chat_id, limit=40)`；`scripts/demo.py` 的 `run_live_ask` 对齐 `ToolsConfig` 加载；`tests/test_architecture.py` 将 `0` 处 `# type: ignore` 静态硬守卫扩大覆盖 `personal_assistant/`、`plugins/`、`scripts/`、`evals/` 全部四棵目录树。
- **验证与同口径说明（`1b421d2` → `5c7785c`）**：
  - 确定性单元测试：`198 passed → 202 passed`（100% 通过）；
  - 离线检索基准（确定性）：`fts5_bm25` 保持 `38/40 (95.0%)`（Recall `0.9483`，MRR `0.9483`，负例干净度 `100%`）；内置 `linear` 保持 `32/40 (80.0%)`（Recall `0.9655`，MRR `0.908`）；
  - 离线演示与静态硬守卫：`scripts/demo.py` 离线场景全部通过；AST 全仓（含 `tests/`）中文 `#` 注释缺失 `0`；`personal_assistant/`、`plugins/`、`scripts/`、`evals/` 四棵目录树 `# type: ignore` 命中 `0`；
  - 实模评测口径：Wave 6 / Wave 7 均为架构提纯与装配统一，未发起新的实模 API 跑分，表四中的 `v2-neutral`（`sha256=08e7c0adcb56`）实模基线保持锚定于 `1b421d2`（`15/16`、`80/100`、`63/70`）。

---

### [2026-11-27] Wave 8：封版安全与缺陷修复、Pi ch04 三层模型调用翻译架构重构及跨协议契约测试与文档收官（Issues `#87` / `#89` / `#91`，Commits `19f2595`、`d833400`、`065405f`）
- **背景与目标**：
  1. 封版前清零红队与代码审查发现的高影响安全绕过（`find --`、列举/检索硬链接 Inode）及真实可用性/资源缺陷；
  2. 对标 Pi ch04 对 Layer 1 `personal_assistant/ai/` 实施零兼容三层模型调用翻译架构重构，彻底消除 Layer 2/3 对 OpenAI 字典格式的耦合，原生支持 OpenAI / Anthropic / Google Gemini / DeepSeek Reasoner 四套协议并实现单点扩展；
  3. 补齐跨厂商热切换与第 5 套虚构私有协议单点扩展的端到端契约测试，并全量同步项目架构、协作与演进文档。
- **核心改动**：
  1. **封版前安全与关键缺陷修复（Issue `#87` / PR `#88`，`19f2595`）**：
     - [../plugins/tools/shell_tools.py](../plugins/tools/shell_tools.py)：新增独立 `_validate_find_args` 只读原语白名单（含括号分组），阻断 `--` 绕过 `-exec`/`-delete` 并禁 `-L`/`-H`；加固 `ls`/`wc`/`rg`（`--iglob`）；
     - [../personal_assistant/shared/files_policy.py](../personal_assistant/shared/files_policy.py) 与 [../personal_assistant/assistant/memory.py](../personal_assistant/assistant/memory.py)：暴露 `FilesPolicy.protected_inodes(data_root)` 并在 `list_files` 与 `iter_searchable_files` 全链路阻断敏感硬链接/软链接；
     - [../plugins/tools/web_tools.py](../plugins/tools/web_tools.py)：修复 DuckDuckGo 备用解析解包反转，支持非 ASCII URL 百分号编码与 IDNA 主机名，每次 `getresponse` 与阻塞读前刷新 socket 剩余截止超时；
     - [../scripts/web_chat.py](../scripts/web_chat.py)、[../scripts/web_ui.html](../scripts/web_ui.html)、[../personal_assistant/assistant/cli.py](../personal_assistant/assistant/cli.py)、[../plugins/fts5_retriever.py](../plugins/fts5_retriever.py) 与 [../plugins/telemetry.py](../plugins/telemetry.py)：补齐静态壳免头 + `/api/*` Bearer 鉴权、前端 `AbortController` 切流、CLI `finally: app.close()` 与 REPL 异常容错、FTS5 高频词 `coverage >= 0.6` 正值托底、`configure_model` 纳锁与异常中止广播 `turn_aborted` 清理在途遥测。
  2. **Pi ch04 三层模型调用翻译架构零兼容重构（Issue `#89` / PR `#90`，`d833400`）**：
     - 删除旧版 `ai/types.py` 与 `ai/client.py`，新建 [../personal_assistant/ai/protocol.py](../personal_assistant/ai/protocol.py)（中立 `Context`/`Message`/`ToolSchema` + 12 种规范流事件 + `ThinkingLevel`/`CacheRetention` + `ModelProfile(api=...)` + `ApiProvider`/`ModelInvoker`）、[../personal_assistant/ai/registry.py](../personal_assistant/ai/registry.py)（`stream`/`stream_simple`/`complete`、`ApiProviderRegistry`、`ModelClient`/`NoopModelClient`、`from_model_profile`/`from_env`）与 [../personal_assistant/ai/providers/](../personal_assistant/ai/providers/)（`http.py` + `openai_completions.py` + `anthropic_messages.py` + `google_genai.py`），重写 [../personal_assistant/ai/cache.py](../personal_assistant/ai/cache.py) 面向中立 `Context` 计算缓存指标；
     - Layer 2 `agent/tools.py`、`agent/react.py`、`agent/plugins.py` 与 Layer 3 `assistant/` 全面切换至中立 `Context` / `Message` / `ModelInvoker`，彻底清除 `to_openai_schema`/`to_openai_dict`/`extract_tool_calls`，Slot 4 直接复刻 `ApiProvider`；
     - `plugins/reasoning_provider.py`（后于 `#93` 收编为内建 [../personal_assistant/ai/providers/openai_reasoning.py](../personal_assistant/ai/providers/openai_reasoning.py)）升级为 `OpenAIReasoningProvider`（`api="openai-reasoning"`）；[../plugins/models_dsl.py](../plugins/models_dsl.py) 切单一 `api` 路由键，新增 `anthropic`/`gemini` 预设与 `reasoning`/`max_tokens`/`cache_retention` 字段；[../tests/test_architecture.py](../tests/test_architecture.py) 新增 `ai/` 内部三层依赖与上层零 OpenAI 方言符号硬守卫。
  3. **阶段二收官：跨协议热切换与第 5 协议单点扩展契约测试 + 全套文档同步（Issue `#91` / PR `#92`，`065405f`）**：
     - 在 [../tests/test_providers.py](../tests/test_providers.py) 新增 `test_mid_conversation_cross_protocol_hot_swap_end_to_end`（同一条真实 `iter_react` + `ToolRegistry` + `CacheMonitor` + `TelemetryObserver` 对话轨迹依次热切换 `anthropic-messages` → `openai-completions` → `google-generative-ai` → `openai-reasoning` → `anthropic-messages`，逐轮校验线协议载荷与统计准确性）与 `test_new_fifth_protocol_extension_requires_only_one_translator_and_registration`（动态写入第 5 套虚构私有协议 `custom-acme-rpc` Slot 4 插件 + `models.dsl` 装配真实 `AssistantApp`，零核心改动跑通思考流、工具调用、`StreamError` 完整回滚与后续正常恢复）；
     - 全量同步 [../README.md](../README.md)、[mvp-design.md](mvp-design.md)、本文件与 [../AGENTS.md](../AGENTS.md)，清除所有已删除旧文件与旧符号的过时描述并校验全站相对链接 0 断链。
- **验证与同口径说明（`5c7785c` → `065405f`）**：
  - 确定性单元测试：`202 passed → 209 passed`（100% 通过）；
  - 离线检索基准（确定性）：`fts5_bm25` 保持 `38/40 (95.0%)`（Recall `0.9483`，MRR `0.9483`，负例干净度 `100%`）；
  - 离线演示与静态硬守卫：`scripts/demo.py` 离线场景全部通过；AST 全仓（含 `tests/`）中文 `#` 注释缺失 `0`；`personal_assistant/`、`plugins/`、`scripts/`、`evals/` 四棵目录树 `# type: ignore` 命中 `0`；4 份 Markdown 文档相对链接断链 `0`；
  - 实模评测口径：Wave 8 为封版安全修复、Layer 1 协议翻译架构重构与契约测试收官，未发起新的实模 API 跑分，表四中 Wave 5 `1b421d2` `v2-neutral`（`sha256=08e7c0adcb56`）实模基线保持原样不变（`15/16`、`80/100`、`63/70`）。

---

### [2026-11-27] 将 `OpenAIReasoningProvider`（DeepSeek Reasoner）收编为 Layer 1 内建翻译器（Issue `#93`，本次提交）
- **背景与目标**：OpenAI、Anthropic、Gemini 均已内建于 `personal_assistant/ai/providers/`，而项目主打的 DeepSeek Reasoner（`api="openai-reasoning"`）仍滞留于 `plugins/reasoning_provider.py`，导致单独使用 Layer 1（不加载 `plugins/`）时无法开箱调用 `openai-reasoning`。本次将其收编为第四大内建原生翻译器，同时保留 Slot 4 供外部/私有协议插件扩展。
- **核心改动**：
  - 新增 [../personal_assistant/ai/providers/openai_reasoning.py](../personal_assistant/ai/providers/openai_reasoning.py)（继承 `OpenAICompletionsProvider`，实现 `reasoning_content` 双向翻译与跨轮剥离/轮内续传），并在 [../personal_assistant/ai/providers/__init__.py](../personal_assistant/ai/providers/__init__.py) 与 [../personal_assistant/ai/__init__.py](../personal_assistant/ai/__init__.py) 导出及默认注册；
  - 删除 `plugins/reasoning_provider.py`（`plugins/` 现保留 `tools` / `fts5_bm25` / `models_dsl` / `telemetry` 4 个仓库插件；Slot 4 外部协议插槽能力由 `tests/test_plugins.py` 动态插件与 `tests/test_providers.py` `custom-acme-rpc` 端到端测试持续守护）；
  - 更新 [../tests/test_architecture.py](../tests/test_architecture.py)（精确放行 `providers.openai_reasoning -> providers.openai_completions`，并校验独立 Layer 1 子进程开箱注册全部 4 大协议）、`tests/test_reasoning_provider.py`、`tests/test_providers.py`、`tests/test_plugins.py`、`tests/test_history_plugin.py` 与三份主文档。
- **验证与同口径对比（`065405f` → 本次提交）**：
  - 单元测试：`209 passed`（100% 通过）；
  - 离线检索（`fts5_bm25`）：保持 `38/40 (95.0%)`；四树 `# type: ignore` 为 `0`，AST 中文 `#` 注释缺失为 `0`，文档相对链接断链为 `0`；
  - 实模评测口径：本次仅为 `OpenAIReasoningProvider` 归属层迁移，未改动线协议行为，沿用表四 `1b421d2` `v2-neutral` 实模基线。
- **已知边界与下一步**：四大核心协议（`openai-completions` / `openai-reasoning` / `anthropic-messages` / `google-generative-ai`）现均在 Layer 1 开箱可用；后续新增私有或小众模型厂商继续沿 Slot 4 单点扩展即可。

### [2026-11-27] 全链路 KV Cache 架构升级：动静分离、按块裁剪、空闲 TTL、非破坏性投影与失配归因（Issue `#95`，Commit `93a12ce`）
- **背景与目标**：消除多轮对话与长工具链中 4 处会主动击穿 Prefix / KV Cache 的结构性问题（日期与摘要混入 `system_prompt`、超窗逐条滑窗、Layer 2 未透传 `StreamOptions` 与未激活 `convert_to_llm`、`CacheMonitor` 缺少失配定位与上下文构成统计），并同步放开 [../AGENTS.md](../AGENTS.md) 中“非必要不动 `react.py`”的硬性约束（保留 Layer 2 零业务耦合与零厂商方言红线）。
- **核心改动**：
  - **Layer 1（[../personal_assistant/ai/cache.py](../personal_assistant/ai/cache.py)、[../personal_assistant/ai/__init__.py](../personal_assistant/ai/__init__.py)）**：新增 `context_composition(context)` 与段级前缀对比 `_locate_prefix_break`，为 `CallCacheRecord` / `CacheMonitor.summary()` 增量追加 `break_section`（`cold_start` / `append` / `tools` / `system` / `message[i]:role`）、`prefix_breaks`、`last_break_section`、`last_composition`，`TrackingModelClient` 优先消费 `StreamOptions.session_id`；
  - **Layer 2（[../personal_assistant/agent/react.py](../personal_assistant/agent/react.py)）**：`iter_react()` / `run_react()` 补齐 `options: StreamOptions | None = None` 全链路透传至 `llm.stream(llm_ctx, options)`；
  - **Layer 3（[../personal_assistant/assistant/context.py](../personal_assistant/assistant/context.py)、[../personal_assistant/assistant/prompts.py](../personal_assistant/assistant/prompts.py)、[../personal_assistant/assistant/db.py](../personal_assistant/assistant/db.py)、[../personal_assistant/assistant/app.py](../personal_assistant/assistant/app.py)）**：从 `app.py` 抽离出独立上下文与 KV Cache 装配引擎 `ContextAssembler` + `TurnContextProjector` + `select_chunked_history`（`app.py` 瘦身 `300+` 行）；日期下沉至 `format_user_envelope()`（`StateStore.append_turn` 支持统一 `created_at`，回放逐字节还原且库内存干净原话）；前情摘要经 `format_compaction_summary()` 包裹 `<system-reminder>` 信源与权限隔离围栏（并消毒内嵌闭合标签防逃逸）后置于 `messages` 头部；`get_session_system_prompt()` 升级为 5 分钟空闲 TTL（热聊死锁，跨天无实际过期归档不击穿，空闲超时免费刷新）；粘性按块裁剪 `select_chunked_history()` 与带滞回防抖的轮内非破坏性投影器 `TurnContextProjector`（接入 `convert_to_llm`）；
  - **测试与文档**：新增 [../tests/test_kv_cache_architecture.py](../tests/test_kv_cache_architecture.py) 覆盖全部验收项、边界回归及独立 `ContextAssembler` + `<system-reminder>` 防逃逸测试，并同步更新 `README.md`、`docs/mvp-design.md`、`AGENTS.md` 与相关旧测试断言。
- **验证与同口径对比（`eadc201` → 本次提交）**：
  - 单元测试：`209 passed → 219 passed`（含 10 项全链路 KV Cache 架构、边界回归与 `ContextAssembler` 信源隔离测试及三层依赖守卫全绿）；
  - 离线检索（`fts5_bm25`）：保持 `38/40 (95.0%)`；四树 `# type: ignore` 为 `0`，AST 中文 `#` 注释缺失为 `0`，文档相对链接断链为 `0`；
  - 实模评测（`9a9d000`，即抽离 `context.py` 与追加 `<system-reminder>` 围栏前同机制提交，`evals/memory_scenarios.jsonl` 16 场景，`deepseek-chat`，`v2-neutral` Judge，`--workers 4`）：通过率 **`16/16 (100.0%)`**（较 `1b421d2` `15/16 = 93.8%` 提升，6/6 类别全过），`kv-cache-efficiency` 服务端 KV 命中 **`90.63%`**（终轮 **`93.39%`**，`prefix_breaks=0`，`last_break_section="append"`）、`rolling-multi-compaction` 两次压缩后终轮服务端 KV 命中 **`87.44%`**（本地前缀复用 `87.91%`，`last_break_section="append"`），16 场景并发总口径服务端命中 `72.85%`（4 并发冷启动摊薄）、本地前缀复用 `90.12%`；表四 `1b421d2` 历史实模基线保持原样不篡改。
- **已知边界与下一步**：紧接着推进 PR 2——在 `tools.py` 与 `react.py` 实现「并行只读工具 + 写工具串行路障 + 按模型原序提交」（见下方 Issue `#97`）。

### [2026-11-27] 并行只读工具执行、写工具串行路障与按模型原序提交（Issue `#97`，Commit `760b54c`）
- **背景与目标**：消除单轮模型并发发出多个只读/无状态网络工具调用时的串行耗时叠加，同时守住写操作一致性、同轮网络污染阻断 `save_rule` 安全不变量与确定性 KV Cache 前缀顺序。
- **核心改动**：
  - **Layer 2（[../personal_assistant/agent/tools.py](../personal_assistant/agent/tools.py)、[../personal_assistant/agent/react.py](../personal_assistant/agent/react.py)、[../personal_assistant/agent/plugins.py](../personal_assistant/agent/plugins.py)、[../personal_assistant/agent/__init__.py](../personal_assistant/agent/__init__.py)）**：`ToolMetadata`、`build_tool()` 与 `@tool()` 新增 `parallel: bool = False`（默认安全串行，不泄漏至 `ToolSchema`），`ToolRegistry` 新增 `is_parallel(name)`；`iter_react()` / `run_react()` 新增 `max_parallel_tools: int = DEFAULT_MAX_PARALLEL_TOOLS`（默认 `4`，即时正整数校验），通过 `_split_tool_batches()` 与 `_execute_tool_batch()` 对连续并发只读调用经标准库有界 `ThreadPoolExecutor`（异常中止时 `cancel_futures=True` 且等待在途线程退出）与只读 `MappingProxyType` 上下文快照并发执行（单条/串行/`max_parallel_tools=1` 主线程内联零线程开销），写/执行/未知工具作为串行路障，完成后严格按模型发射原序产出 `ToolStep` 与 `ToolResultMessage`；
  - **全量工具线程安全审计、TOAST 并发锁加固与标注（[../personal_assistant/assistant/common.py](../personal_assistant/assistant/common.py) 等）**：为 `common._write_offload_file()` 增加 `_OFFLOAD_LOCK` 互斥锁保护并发落盘与懒清理（防止多路并发 `fetch_webpage` 互删临时文件）；为经审计确认线程安全的 9 个只读/锁保护工具标记 `parallel=True`（`list_files`、`search_markdown`、`read_markdown`、`get_current_time`、`add_numbers`、`search_chat_history`、`web_search`、`fetch_webpage`、`list_due_reviews`），写/执行工具（`write_file`、`remember_fact`、`save_rule`、`save_study_card`、`run_command`、`cmd_*`）保持 `parallel=False`；
  - **测试与文档**：新增 [../tests/test_parallel_tools.py](../tests/test_parallel_tools.py)（`threading.Barrier` 真实并发重叠、`Event` 确定性验证快调用不抢跑原序提交、`[r1, r2, w1, r3, r4]` 写路障、`[save_rule, network, save_rule]` 写前放行与写后安全拦截、并发上限 `max_parallel_tools` 峰值校验、只读 `MappingProxyType` 隔离、并发 TOAST 落盘互斥、异常隔离、即时参数校验与五只读工具并发烟测），更新相关旧测试与三份主文档。
- **验证与同口径对比（`93a12ce` → `760b54c`）**：
  - 单元测试：`219 passed → 225 passed`（100% 通过）；
  - 离线检索（`fts5_bm25`）：保持 `38/40 (95.0%)`；演示脚本通过；四树 `# type: ignore` 为 `0`，AST 中文 `#` 注释缺失为 `0`，文档相对链接断链为 `0`；
  - 实模评测口径：本次仅优化单轮多只读工具并发调度并严格保持与串行一致的 `ToolResultMessage` 发射顺序，未改动任何提示词、检索或记忆语义，沿用 `9a9d000` / `1b421d2` 实模基线。
- **已知边界与下一步**：默认单批并发上限 `max_parallel_tools=4`（可通过 `iter_react`/`run_react` 覆盖或设 `1` 退回单线程）；两项高杠杆借鉴改造（KV Cache 架构 + 只读并发调度）至此均已闭环。

### [2026-11-28] 全链路协同取消（`AbortController`/`AbortSignal` 贯通 L1→L2→L3→CLI/Web）（Issue `#99`，Commit `8b19d97`）
- **背景与目标**：补齐 `protocol.py` 中已声明的 `ErrorReason = Literal["error", "aborted"]` 与前端 `AbortController` 对应的全栈后端取消能力，解决长思考 TTFB 等待、SSE 流读取、`429/5xx` 重试退避与慢工具阻塞期间后端线程死占 `_chat_turn_lock(chat_id)` 和子进程无法瞬时终止的问题；全程采用纯单轨契约（零双轨兼容壳、零 `inspect.signature` 反射补丁）。
- **核心改动**：
  - **Layer 1（[../personal_assistant/ai/protocol.py](../personal_assistant/ai/protocol.py)、[../personal_assistant/ai/registry.py](../personal_assistant/ai/registry.py)、[../personal_assistant/ai/providers/http.py](../personal_assistant/ai/providers/http.py) 及四大翻译器）**：新增只读观察端 `AbortSignal`、触发端 `AbortController` 与 `StreamAbortedError(RuntimeError)`，`StreamOptions` 新增 `abort_signal`；`providers/http.py` 按 Pi ch04 `providers/ → protocol.py` 单轨依赖 `protocol.py`，统一收口 `open_http_request()`（自定义 `_AbortableHTTPHandler`/`_AbortableHTTPSHandler` 保留代理并建连后跟踪 socket，取消时 `shutdown(SHUT_RDWR)` 毫秒级打断阻塞）、可中断退避 `abort_signal.wait(delay)`、单轨 `PostStream(url, payload, headers, *, abort_signal=None)` 协议与统一 `build_stream_error()` 收口；四大原生翻译器在请求前、每帧 SSE 与发 `StreamDone` 前校验取消态，统一产出 `StreamError(reason="aborted")` 且不污染 `CacheMonitor`。
  - **Layer 2（[../personal_assistant/agent/react.py](../personal_assistant/agent/react.py)）**：轮间、流中与工具批次前后校验 `options.abort_signal`，通过 `collections.ChainMap` 将只读 `abort_signal` 零拷贝零变异透传给工具层（`tools.py` 0 行改动），并行批取消时跳过未启动排队 Future 并安全等待在途线程收口，绝不产出 `TurnEnd`；`run_react()` 遇取消抛 `StreamAbortedError`。
  - **慢 I/O 插件与 Layer 3 / CLI / Web（[../plugins/tools/shell_tools.py](../plugins/tools/shell_tools.py)、[../plugins/tools/web_tools.py](../plugins/tools/web_tools.py)、[../personal_assistant/assistant/app.py](../personal_assistant/assistant/app.py)、[../personal_assistant/assistant/cli.py](../personal_assistant/assistant/cli.py)、[../scripts/web_chat.py](../scripts/web_chat.py)、[../scripts/web_ui.html](../scripts/web_ui.html)）**：`run_command` 取消即唤醒并 `SIGKILL` 整个子进程组；`web_search` / `fetch_webpage` 取消即断 socket（DDG 取消绝不回退 Bing RSS）；`_GuardedTurnLLM` 取消优先于预算兜底；`AssistantApp` 提供 `abort_turn(chat_id)`（零写 SQLite、回滚 `(turn#)` 暂存事实、发 `turn_aborted` 清遥测、释放会话锁并在 `close()` 中止在途回合）；CLI `run_repl()` 临时将首次 `SIGINT` 转接为 `abort_turn`；Web 新增受同源/Bearer 保护的 `POST /api/chat/abort` 与前端「停止」按钮（切「新会话」同步通知后端停算）。
  - **测试与守卫**：新增 [../tests/test_cancellation.py](../tests/test_cancellation.py)（8 大端到端测试，涵盖真 TCP Socket 跨线程毫秒级打断、`BaseException` 穿透保护、真实 `SIGINT` 异步信号安全管道无自死锁与二次按键回退、`GeneratorExit` 断连回滚、`close()` 中止在途与 Web `/api/chat/abort` 安全边界），全仓同步迁移 9 个既有测试文件至单轨 `PostStream`/`open_http_request` 契约与 `test_architecture.py` 依赖规则。
- **验证与同口径对比（`760b54c` → 本次提交）**：
  - 单元测试：`225 passed → 233 passed`（100% 通过）；
  - 离线检索（`fts5_bm25`）：保持 `38/40 (95.0%)`，负例干净度 `100%`；`scripts/demo.py` 通过；四树 `# type: ignore` 为 `0`，AST 中文 `#` 注释缺失为 `0`，文档相对链接断链为 `0`；
  - 实模评测口径：本次为运行时协同取消架构改造，未改动正常完成路径的提示词、检索或记忆语义，沿用 `9a9d000` / `1b421d2` 实模基线。
- **已知边界与下一步**：客户端若仅物理断开 SSE TCP 连接且上游未吐新帧，需配合 `/api/chat/abort`（前端「停止」与「新会话」已自动触发）方可在静默思考期毫秒级唤醒；后续如继续演进，可考虑 Pi 风格 Append-only 树状会话（`/undo`/`/fork`）或多模态 `ImageBlock`。

### [2026-11-29] 全链路 KV Cache 生产加固：热聊沉淀保活与三元写入观测（Issue `#113`，本次提交）
- **背景与目标**：在 Issue `#95` 动静分离与 5 分钟空闲 TTL 的基础上，消除生产热聊中的两处 KV Cache 损耗与观测盲区：(1) 后台沉淀写入新记忆后 `on_complete` 仍调用 `reset_session_prompt()` 主动击穿热聊 `system_prompt` 前缀；(2) 缺少缓存写入（`cache_write_tokens`）与未命中输入（`uncached_input_tokens`）三元守恒核算及写入复用比（`cache_write_utilization`）观测。
- **核心改动**：
  - **Layer 1 三元观测（[../personal_assistant/ai/protocol.py](../personal_assistant/ai/protocol.py)、[../personal_assistant/ai/cache.py](../personal_assistant/ai/cache.py)、[../personal_assistant/ai/providers/anthropic_messages.py](../personal_assistant/ai/providers/anthropic_messages.py)）**：
    - `TokenUsage` 追加 `cache_write_tokens: int = 0` 及只读属性 `cache_read_tokens` / `uncached_input_tokens`，`AnthropicMessagesProvider.build_usage()` 严格夹紧 `bounded_cache` 与 `bounded_creation`（跨 `message_start` / `message_delta` 保持三元求和恒等于 `prompt_tokens`）；
    - `CallCacheRecord`、`summarize_records()` 与 `CacheMonitor` 补齐 `cache_write_tokens`、`uncached_input_tokens` 与写入复用比 `cache_write_utilization`（有界/无界与 `since=` 切片完全一致）。
  - **Layer 3 热聊沉淀保活与静态滞后声明（[../personal_assistant/assistant/prompts.py](../personal_assistant/assistant/prompts.py)、[../personal_assistant/assistant/app.py](../personal_assistant/assistant/app.py)）**：
    - `prompts.py` 保持 `SYSTEM_PROMPT` 不动，在 `format_system_prompt()` 无条件拼接纯静态 `_MEMORY_INDEX_FRESHNESS_NOTE`（明确说明冻结 `MEMORY.md` 索引可能滞后、事实冲突以最新对话与 `search_markdown`/`read_markdown` 为准，零动态日期）；
    - `app.py` 后台沉淀 `on_complete` 不再调用 `reset_session_prompt()`，仅调用 `context_assembler.clear_history_floor(res.chat_id)`，使热聊 `system_prompt` 逐字节保活至 5 分钟空闲 TTL 自然到期或用户显式 `/refresh`（`maybe_archive_expired` 真实归档仍按需失效）。
  - **测试与文档（[../tests/test_kv_cache_architecture.py](../tests/test_kv_cache_architecture.py)、[../tests/test_providers.py](../tests/test_providers.py)、[../tests/test_consolidator.py](../tests/test_consolidator.py)、[../README.md](../README.md)、[mvp-design.md](mvp-design.md)）**：新增 3 项确定性零波动测试覆盖热聊沉淀保活/TTL/显式 `/refresh`、三元 `TokenUsage` 与 Anthropic 夹紧、`CacheMonitor` 三元有界一致性与写入复用比；同步更新 3 处旧断言（2 处 Anthropic `cache_write_tokens=50` 与 1 处沉淀后热聊保活断言）及三份主文档。
- **验证与同口径对比（`8b19d97` → 本次提交）**：
  - 单元测试：`233 passed → 236 passed`（100% 通过）；
  - 离线检索（`fts5_bm25`）：保持 `38/40 (95.0%)`（Recall `0.9483`，MRR `0.9483`，负例干净度 `100%`）；`scripts/demo.py` 通过；四树 `# type: ignore` 为 `0`，AST 中文 `#` 注释缺失为 `0`，文档相对链接断链为 `0`；
  - 实模评测口径：本次聚焦热聊前缀保活与三元缓存写入观测，未发起新的实模 API 跑分，沿用 `9a9d000` / `1b421d2` 实模基线。
- **已知边界与下一步**：热聊期内后台沉淀新增的记忆主题索引将在 5 分钟空闲 TTL 到期或显式执行 `/refresh` 后注入 `system_prompt`，期间模型可按静态提示词指引通过最新对话上下文与 `search_markdown`/`read_markdown` 读取最新事实。

### [2026-11-29] ch05 三层工具体系、5 步垂直流水线、真三阶段并发与结构化 `is_error`（Issue `#115`，本次提交）
- **背景与目标**：在三层微内核与全链路 KV Cache/协同取消基线上，解决旧版工具链的三处架构与可靠性缺口：(1) `react.py` 依赖 `observation.startswith("错误：")` 启发式判断 `ToolResultMessage.is_error`，读取以 `"错误："` 开头的正常日志文本会被误判为工具报错；(2) `ToolRegistry.execute` 为单块黑盒，缺少独立可测的参数预处理、前后置拦截/覆盖钩子与结构化 `details` 载荷；(3) Layer 3 业务上下文（`memory`、`data_root`）、中文展示标签、静态工具指引与终端渲染逻辑散落硬编码，且缺少 `ToolSchema → Tool → ToolDefinition` 三层递进隔离。
- **核心改动**：
  - **Layer 2 5 步垂直流水线与真单轨三阶段批调度（[../personal_assistant/agent/tools.py](../personal_assistant/agent/tools.py)、[../personal_assistant/agent/react.py](../personal_assistant/agent/react.py)、[../personal_assistant/agent/plugins.py](../personal_assistant/agent/plugins.py)、[../personal_assistant/agent/__init__.py](../personal_assistant/agent/__init__.py)）**：
    - 新增 `ToolExecutionResult(content, is_error, details)`、`ToolCallContext`、`BeforeToolCallDecision`、`AfterToolCallOverride`、`PreparedToolCall` 与三类钩子类型别名；`Tool` 扩展 `label`、`display_label`、`prepare_arguments`，并将 `Tool.run_with_context()` / `Tool.run()` 单轨收口为直接返回 `ToolExecutionResult`（彻底清除 `run_result` 兼容壳）；`ToolRegistry` 拆出 `display_label()`、`prepare_call()`、`execute_prepared()`、`finalize_call()`，并将 `ToolRegistry.execute()` 单轨收口为直接返回 `ToolExecutionResult`（彻底清除 `execute_result` 兼容壳且零新增 `definitions` 属性）；
    - `ToolStart` 新增 `label`，`ToolStep` 新增 `is_error`、`label`、`details`；`iter_react()` / `run_react()` 新增 `before_tool_call` 与 `after_tool_call` 钩子并实施纯单轨真三阶段调度（主线程顺序发 `ToolStart` 与 `prepare_call` -> 仅可运行 `PreparedToolCall` 进串行或并发批 -> 主线程按原序 `finalize_call`、发 `ToolStep`/`ToolResultMessage` 及响应 `AfterToolCallOverride.terminate`），彻底删除 `observation.startswith("错误：")` 与全部鸭子类型/`_uses_legacy_execute_override`/`_prepare_duck_call` 兼容分支。
  - **Layer 3 工具定义目录、插件结构化结果与网络污染钩子收口（[../personal_assistant/assistant/tool_definitions.py](../personal_assistant/assistant/tool_definitions.py)、[../personal_assistant/assistant/builtin_tools.py](../personal_assistant/assistant/builtin_tools.py)、[../personal_assistant/assistant/prompts.py](../personal_assistant/assistant/prompts.py)、[../personal_assistant/assistant/context.py](../personal_assistant/assistant/context.py)、[../personal_assistant/assistant/app.py](../personal_assistant/assistant/app.py)、[../personal_assistant/assistant/cli.py](../personal_assistant/assistant/cli.py)、[../personal_assistant/assistant/commands.py](../personal_assistant/assistant/commands.py)、`plugins/tools/*.py`）**：
    - 新建 `tool_definitions.py`（零反向依赖 `cli.py`），定义 `ToolExtensionContext`、`ToolDefinition`、`wrap_tool_definition`（直接复用 `build_tool` 必填推断并以闭包按需注入 `ctx`，绝不泄漏进 Layer 2 `Tool`）与 `ToolPresentationCatalog`；
    - `MemoryToolsetProvider.definitions()` 以 `ToolDefinition` 声明全部 6 个内置工具（`memory.read_markdown` 对 `start_line > total` 直接抛带总行数提示的 `ValueError`，工具层统一捕获转为 `ToolExecutionResult(is_error=True)`，消除子串猜测；`save_rule` 彻底移除 `untrusted_tool_seen` 冗余上下文分支）；`prompts.py` 与 `context.py` 支持可选 `tool_catalog` 确定性追加静态 `【工具使用指引】`（`tool_catalog=None` 时保持逐字节兼容）；
    - `app.py` 复用单一 `MemoryToolsetProvider` 挂载 `app.tool_catalog` 并在 `_run_stream_turn` 以单源 `before_tool_call` 钩子阻断同轮联网后的 `save_rule` 调用，流式帧透传 `label`/`is_error`/`details`；`cli.py` `_stream_printer` 与 `_print_tool_step` 统一委托 `ToolPresentationCatalog` 渲染调用与 `[失败]` 态；`CommandSpec.run`、`shell_tools.execute_safe_command`、`web_tools.execute_fetch_webpage`/`execute_web_search` 均单轨直接返回 `ToolExecutionResult`（彻底清除 `_run_result` / `_execute_*_result` 包装壳），`custom_tools.py`、`history_tools.py`、`study_tools.py` 全面补齐中文 `label` 与显式结构化错误（`add_numbers` 明确整数错误提示）。
  - **测试与架构守卫（[../tests/test_ch05_tools_pipeline.py](../tests/test_ch05_tools_pipeline.py)、[../tests/test_architecture.py](../tests/test_architecture.py)、[../tests/test_step1_react.py](../tests/test_step1_react.py)、[../tests/test_streaming.py](../tests/test_streaming.py) 等）**：新增 6 项确定性零 sleep 综合 TDD 测试覆盖三层隔离、5 步流水线全量错误收口、消除 `"错误："` 前缀启发式、真三阶段并发与同批污染拦截、`terminate`、Layer 3 接线与两层错误提示实践；同步更新 4 处 `ToolStart.label` / `tool_start["label"]` 断言、全部单测的 `ToolExecutionResult` 单轨契约及三层递进隔离与零双轨残余符号守卫。
- **验证与同口径对比（`main` → 本次提交）**：
  - 单元测试：`236 passed → 242 passed`（100% 通过）；
  - 离线检索（`fts5_bm25`）：保持 `38/40 (95.0%)`；`scripts/demo.py --show-messages` 通过；AST 全仓（含 `tests/`）中文 `#` 注释缺失为 `0`；四棵非测试目录树 `# type: ignore` 为 `0`；4 份 Markdown 文档相对链接断链为 `0`；
  - 实模评测口径：本次聚焦工具体系分层、流水线可观测性与结构化错误处理，未发起新的实模 API 跑分，沿用 `9a9d000` / `1b421d2` 实模基线。
- **已知边界与下一步**：当前仅有 6 个内置工具进入 `app.tool_catalog`（`plugins/tools/*.py` 继续经 `@tool(label=...)` 向 Layer 2 提供展示标签并在 `ToolStart`/`ToolStep` 透传）；后续若需插件工具提供静态 `prompt_snippet` 或自定义终端 `render_call`/`render_result`，可按 `ToolDefinition` 契约平滑扩展。

### [2026-11-30] TOAST 双重行数/字节上限与 `read_markdown` 按行字节截断续读提示（Issue `#117`，本次提交）
- **背景与目标**：(1) [../personal_assistant/assistant/common.py](../personal_assistant/assistant/common.py) 的 `truncate_or_offload()` 原先仅限制 `max_bytes`（8KB），面对大量短行时仍可一次性透传上千行撑爆视野；(2) [../personal_assistant/assistant/memory.py](../personal_assistant/assistant/memory.py) 的 `read_markdown()` 虽受 `FilesPolicy.max_lines`（400）与 `max_read_bytes`（65536）双重保护，但触发字节截断时仅在末尾用 `truncate_utf8()` 硬切，导致页眉仍虚报完整请求行号且缺少精准的下一行续读提示。
- **核心改动**：
  - **TOAST 双重预算（`common.py`）**：新增 `DEFAULT_MAX_PREVIEW_LINES = 200`，为 `truncate_or_offload()` 增设 `max_lines` 正整数上限（行数与字节先触者胜）；`_take_head_lines` / `_take_tail_lines` 统一受行数与字节双重约束，`head_tail` 在 `max_lines < 2` 时平稳退化为 `head` 预览，磁盘 `OSError` 回退分支同步受 `max_lines` + `max_bytes` 约束。
  - **`read_markdown` 按行字节分页（`common.py` + `memory.py`）**：在 `common.py` 新增复用 `_take_head_lines` / `_slice_utf8_prefix` 的 `format_read_markdown_page()`，由 `MemoryStore.read_markdown()` 直接委托并移除未使用的 `truncate_utf8` 导入，使 `memory.py` 保持在 `<= 600` 行预算内；超 `max_read_bytes` 时按整行边界截断并刷新页眉真实范围（`显示第 start-shown_end 行`）及下一行 `read_markdown(...)` 续读指针；首行单行超限时按 UTF-8 安全前缀切片并在存在后续行时给出续读指针。
  - **测试与文档（[../tests/test_toast_offload.py](../tests/test_toast_offload.py)、[../tests/test_step3_memory.py](../tests/test_step3_memory.py)、[mvp-design.md](mvp-design.md)）**：新增 `max_lines` 参数校验、短行洪水 `head` / `head_tail` / `max_lines=1` / `OSError` 兜底及 `read_markdown` 多页整行接力 + 单行超限安全切片 TDD 测试；独立只读“减法 Code Review”输出 `VERDICT: APPROVE`（零 Blocker）。
- **验证与同口径对比（`7931527` → 本次提交）**：
  - 单元测试：`242 passed → 244 passed`（100% 通过，含 [../tests/test_architecture.py](../tests/test_architecture.py) 与 `memory.py <= 600` 行守卫）；
  - 离线检索（`fts5_bm25`）：保持 `38/40 (95.0%)`（Recall `0.9483`，MRR `0.9483`，负例干净度 `100%`）；`scripts/demo.py --show-messages` 通过；AST 五树中文 `#` 注释缺失为 `0`；四树 `# type: ignore` 为 `0`；4 份 Markdown 相对链接断链为 `0`；
  - 实模评测口径：本次仅收紧工具截断边界与续读提示，未发起新的实模 API 跑分，沿用 `9a9d000` / `1b421d2` 实模基线。
- **已知边界与下一步**：极端人为配置 `max_read_bytes` 小于单条页眉本身长度时，前缀兜底提示仍能安全返回且不越界崩溃；后续可继续按需推进 TUI 或模型路由优化。

### [2026-12-01] 记忆沉淀写路径与上下文压缩读路径彻底解耦 Day-1 内核（Issue `#119`，待提交）
- **背景与目标**：此前 [../personal_assistant/assistant/consolidator.py](../personal_assistant/assistant/consolidator.py) 同时承担“提炼长期记忆写盘”与“生成 `session_summary` 推进 `compacted_until_id`”两项正交职责，导致长上下文压缩与短对话沉淀阈值相互绑架、压缩失败拖累记忆沉淀、沉淀回调清理 `history_floor` 扰动热聊 KV Cache、且不同执行顺序难以验证只以 `raw_log` 为单一真相源的幂等性。本次在保留纯净三层架构（`memory.py` 严格控制在 `600` 行以内）下完成 Day-1 读写解耦内核重构。
- **核心改动**：
  - **共享底座与双独立游标（[../personal_assistant/assistant/common.py](../personal_assistant/assistant/common.py)、[../personal_assistant/assistant/db.py](../personal_assistant/assistant/db.py)、[../personal_assistant/assistant/bg_runner.py](../personal_assistant/assistant/bg_runner.py)）**：将 `parse_json_object`、`format_message_transcript`、`select_turn_aligned_batch` 与 `select_threshold_batch` 收拢至零内部依赖的 `common.py`；在 `db.py` 新增 `session_consolidations`（`consolidated_until_id`）及 `PRAGMA table_info` 幂等迁移 `session_compactions` 的 `retry_failures`/`degraded` 列，提供 `record_compaction_failure(..., retry_budget=2)`、`reset_compaction_degraded`、`get_consolidation_cursor`、`advance_consolidation_cursor`、`unconsolidated_messages`（盲于 `compacted_until_id`）、`degraded_session_stats` 与 `cursor_diagnostics`；新增 `BackgroundSessionRunner` 统一承载按会话互斥、有界指数退避与 `TaskEvent` 分账上报。
  - **纯写路径 vs 纯读路径与混合触发（[../personal_assistant/assistant/consolidator.py](../personal_assistant/assistant/consolidator.py)、[../personal_assistant/assistant/compactor.py](../personal_assistant/assistant/compactor.py)、[../personal_assistant/assistant/app.py](../personal_assistant/assistant/app.py)、[../personal_assistant/assistant/cli.py](../personal_assistant/assistant/cli.py)）**：`MemoryConsolidator` 仅输出 `memories` 并推进写游标（`ConsolidationPolicy` 启用 `max_unconsolidated_messages`/`chars` 与 `idle_seconds`/`min_idle_messages`），支持热聊阈值、`flush_idle_consolidations()` 与 REPL 退出 `flush_consolidation()`，写盘后绝不重置 `history_floor` 或 `system_prompt`；新增纯读路径 `SessionCompactor` / `BackgroundCompactor`（零导入 `consolidator`/`memory`），连续失败达 `retry_budget=2` 标记 `degraded=True` 并冻结游标停调模型，由 `ContextAssembler.select_history()` + `build_deterministic_elision_notice()` 在 `<system-reminder>` 内生成仅引用持久化整数 `id` 的零 LLM `【确定性降级窗口省略】`（`raw#<first>-<last>`），`/refresh`（`reset_session_prompt`）恢复降级态。
  - **统一记忆信封与分离观测（[../personal_assistant/assistant/memory_lifecycle.py](../personal_assistant/assistant/memory_lifecycle.py)、[../personal_assistant/assistant/memory.py](../personal_assistant/assistant/memory.py)、[../personal_assistant/ai/cache.py](../personal_assistant/ai/cache.py)、[../plugins/telemetry.py](../plugins/telemetry.py)）**：新增 `MemoryEnvelope`、`format_raw_id_span`/`parse_raw_id_span`（`raw#1-3,5-6`）与新旧兼容 `parse_memory_bullet`，`add`/`merge`/`replace` 推进 `[vN]` 版本并写入 `(supersedes: topic.md@vM)` / `(src: raw#...)`，软退休归档记录 `from: slug.md@vM -> superseded_by: slug.md@vN`；`CacheMonitor.summary()` 新增 `uncached_tokens_per_call`；`TelemetryObserver` 复用 `_TurnMetrics` 在 `background["by_kind"]` 区分 `consolidation` 与 `compaction` 统计；同步更新 `evals/` 与 `scripts/web_ui.html`。
  - **单轨测试、AST 守卫与文档（[../tests/test_decoupled_consolidation_compaction.py](../tests/test_decoupled_consolidation_compaction.py)、[../tests/test_architecture.py](../tests/test_architecture.py) 等）**：新增 5 项 Day-1 核心不变量 TDD 测试与 `consolidator` / `compactor` / `memory` / `context` AST 零互导守卫，单轨重构全部受影响单测与三份主文档。
- **验证与同口径对比（`main` → 本次提交）**：
  - 单元测试：`244 passed → 249 passed`（100% 通过，含 `memory.py == 600` 行守卫）；
  - 离线检索（`fts5_bm25`）：保持 `38/40 (95.0%)`（Recall `0.9483`，MRR `0.9483`，负例干净度 `100%`）；`scripts/demo.py --show-messages` 通过；AST 五树中文 `#` 注释缺失为 `0`；四树 `# type: ignore` 为 `0`；4 份 Markdown 相对链接断链为 `0`；
  - 实模评测口径：本次未发起新的实模 API 跑分，沿用 `9a9d000` / `1b421d2` 实模基线。
- **已知边界与下一步**：当前未启用定时后台扫描线程，`flush_idle_consolidations()` 由宿主或空闲检查按注入时钟显式触发、`run_repl` 在退出时自动 `flush_consolidation()`；后续可按需扩展实模场景验证 `action="compact"`。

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
