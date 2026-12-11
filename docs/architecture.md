# My Helper v2 架构总览（硬上限 <= 12 KB）

> 本文档只保留**分层依赖图、核心数据流、不可妥协的不变量与 Why 指针**（受 [scripts/check.py](../scripts/check.py) `<= 12288` 字节守卫）；具体方法签名、路由表与字段清单以源码为唯一真相源。
> 快速上手见 [README.md](../README.md)；产品边界见 [non-goals.md](non-goals.md)；关键边界决策见 [ADR 目录](decisions/README.md)；实时基线见 [dev-log.md](dev-log.md)；早期设计稿已归档至 [archive/mvp-design-v1.md](archive/mvp-design-v1.md)。

My Helper v2 遵循 [ADR 0003](decisions/0003-single-thread-async-event-driven-architecture.md) 的**单线程全异步事件驱动与精简成熟依赖策略**（按需引入 `httpx`/`aiosqlite`/`starlette`/`uvicorn` 等纯 Python 异步基座，不预埋无用功能，仍拒重型框架与外部中间件集群），采用**零向上依赖的共享底座 `shared/` + 三层单向漏斗（`ai ← agent ← assistant`）+ 外置插件主板**架构，以极简单层 ReAct 核心承载透明 Markdown 记忆与纵深安全护栏。

---

## 一、底座与三层单向依赖漏斗

```mermaid
flowchart TD
    Entry["接入层: CLIChannel / WebChannel(Starlette+Uvicorn) / TelegramChannel"] --> L3
    subgraph L3["Layer 3: personal_assistant/assistant/（单线程事件驱动个人助手层）"]
        App["AssistantRuntime + EventBus + ChannelRegistry + SessionMailbox"]
        Ctx["AssistantApp + ContextAssembler + TurnContextProjector"]
        Store["Markdown 记忆 + aiosqlite 双游标 StateStore"]
        Bg["写路径 consolidator / 读路径 compactor（零互导）"]
        Pro["SchedulerService / WatchmanService / 异步观察源"]
    end
    subgraph L2["Layer 2: personal_assistant/agent/（零业务微内核）"]
        React["单层 ReAct 循环 + 三阶段批调度"]
        ToolReg["Tool 值对象与 5 步流水线"]
        Board["Plugin(ABC) + 零业务字段 PluginContext"]
    end
    subgraph L1["Layer 1: personal_assistant/ai/（Pi ch04 三层翻译 + 缓存观测）"]
        Reg["registry: 统一前台 & ApiProviderRegistry"]
        Proto["protocol: Context / Message / 12 流事件 / ApiProvider"]
        Prov["providers: http 底座 + 4 大原生翻译器"]
        Cache["cache: 中立 Context 有界 KV 观测"]
        Reg --> Proto
        Prov --> Proto
        Cache --> Proto
    end
    Shared["personal_assistant/shared/（零向上依赖共享底座）"]
    Plugins["plugins/（工具 / FTS5 / DSL / 协议 / 遥测）"]
    Evals["evals/（顶层独立评测，零反向依赖）"]

    L3 --> L2
    L3 --> L1
    L3 --> Shared
    L2 --> L1
    Plugins -.注册.-> Board
    Plugins --> Shared
    Evals --> L3
```

### 为什么这样分层（Why）

1. **`shared/` 严禁被 `ai/` 与 `agent/` 导入**：`shared/` 沉淀时间、路径安全策略、TOAST 截断、双语分词与防 SSRF HTTP 原语，供 `assistant/` 与通用 `plugins/` 复用，彻底消除插件对业务层的倒灌；同时保持 Layer 1/2 自身独立可复用、零外围耦合。
2. **Layer 1 `ai/` 采用 Pi ch04 三层解耦**：`protocol.py`（零内部依赖）← `registry.py`（零感知具体厂商）← `providers/`（四大原生翻译器 + 共享可中断 `http.py`）。**核心收益**：接入任意全新大模型厂商或私有协议只需编写 **1 个 `ApiProvider` 翻译器 + 注册（内建或 Slot 4 插件）+ 在 `models.dsl` 配 `api`**，上层 0 行改动；中立 `Context` 也使同一会话可跨协议热切换且 KV Cache 观测不断层。
3. **Layer 2 `agent/` 零业务与零 OpenAI 方言渗透**：严禁 `to_openai_*` 字典、业务配置名或启发式字符串猜错（统一走 `ToolExecutionResult.is_error`），并由 [tests/test_architecture.py](../tests/test_architecture.py) 以 AST 依赖图 + 干净子进程 `sys.modules` 断层隔离 + 4 树零 `# type: ignore` 机械锁死，防止演进中悄悄长出环形依赖。

---

## 二、五大插件主板插槽与隔离契约

`Plugin(ABC)` 在装配期执行单次 `initialize()` 向零业务字段 `PluginContext` 注册扩展（业务配置由 Layer 3 单轨注入 `bindings`），关闭时由 `AssistantApp.aclose()` 统一 `terminate_all()` 回收资源：

| 插槽 | 协议 / 作用 | 默认实现 / 兜底 | 隔离红线 |
| --- | --- | --- | --- |
| Slot 1 工具 | `Tool(ToolSchema)`（`plugins/tools/*.py`） | 内置记忆/文件/自省/定时工具 | 零导入 `assistant.*`；受 `config/tools.json` 白名单管控 |
| Slot 2 检索 | `RetrieverProtocol`（`plugins/fts5_retriever.py`） | 内置零索引 `LinearRetriever` | 唯一白名单允许导入 `assistant.memory` 与 `memory_lifecycle` |
| Slot 3 编译 | `ConfigCompilerProtocol`（`plugins/models_dsl.py`） | 显式具名参数渲染 | 零导入 `assistant.*`，不向 Layer 2 泄漏业务角色名 |
| Slot 4 翻译器 | 直接复刻 Layer 1 `ApiProvider` | 4 大内建原生翻译器 | 合并为应用级隔离注册表副本，不污染全局表 |
| Slot 5 观测 | `ObserverProtocol`（`plugins/telemetry.py`） | 可选无观测运行 | 有界 MRU 会话账本，遇取消/错误自动清在途态 |

---

## 三、核心数据流与不可妥协的不变量

### 1. 单层 ReAct、外层护栏与协同取消
- **单层循环 + 外层预算解耦**：Layer 2 `agent/react.py` 刻意不引入多路插队队列或业务预算，只以 `done.reason != "toolUse"` 自然结束；步数、Token、墙钟、连续重复调用与 `length` 截断熔断由 Layer 3 `GuardedTurnLLM` 在外层包裹，避免策略侵入通用内核。
- **三阶段只读并发**：仅显式声明 `parallel=True` 的只读工具经 `asyncio.gather` 按批并发执行，写/执行/未知工具作为串行路障；单线程事件循环严格按模型发射原序 `finalize_call` 与落入 `ToolResultMessage`，确保 KV Cache 前缀确定性，并透传实时 `ToolUpdate` 流。
- **取消与异常零污染**：原生 `asyncio.Task.cancel()` / `CancelledError` 与总线 `TurnAbortRequested` 贯通 `httpx` 流、重试退避、`asyncio` 子进程组与网页抓取；取消或 `StreamError` 时绝不写 SQLite 孤儿消息，在 `finally` 必然回滚 `(turn#)` 暂存事实并保持会话 `SessionMailbox` 健康可用。

### 2. KV Cache 动静分离与动态压缩红线
- **动静分离**：`system_prompt` 只含静态规则、工具清单与限长 `MEMORY.md` 索引，热聊期（默认 5 分钟空闲 TTL）死锁不变；当前逻辑日期下沉至用户消息信封，前情摘要包裹消毒后的 `<system-reminder>` 围栏置于历史头部，避免逐轮或跨日击穿服务端前缀缓存。
- **动态红线与轮内投影**：依据当前模型的 `context_window` 与 `reasoning`/`max_tokens` 输出预算动态计算压缩红线（`context_window - effective_reserve`），支持切模型热刷新；历史超限时按会话粘性 `floor_id` 整块裁剪而非逐条滑窗；单轮长工具链经 `TurnContextProjector` 超水位一次性折叠旧大输出并留 `read_markdown` 回读指针。

### 3. 读写彻底解耦的双独立游标
- `StateStore` 以 SQLite `messages`（`raw_log`）为唯一信源，在单事务成对落盘问答并维护两条互不干扰的单调游标：
  - **写路径（`consolidator.py` → `consolidated_until_id`）**：从原始对话提炼版本化 `MemoryEnvelope` 长期事实，旧值软退休至 `data/memory/archive/YYYY-MM.md`（热检索默认隔离）；沉淀落盘绝不打破热聊期 `system_prompt` 或 `history_floor`。
  - **读路径（`compactor.py` → `compacted_until_id`）**：AST 守卫零导入 `consolidator`/`memory`；连续失败达重试预算后冻结游标并切入零 LLM 确定性省略指针（`raw#first-last`），`/refresh` 可恢复。
- **顺序无关不变量**：`[compact → consolidate]` 与 `[consolidate → compact]` 严格等价。

### 4. 主动值班、多通道自注册与单线程事件驱动内核
- `CLIChannel`、`WebChannel`（Starlette + 裸 Uvicorn + `/api/events` 实时 SSE + 零死锁停机）与 `TelegramChannel`（纯异步 `httpx` 长轮询与指数退避重连）共享唯一单线程 `asyncio` 主循环上的 `AssistantRuntime`、`EventBus`、`SessionMailbox` 与自注册 `ChannelRegistry`（零核心通道路由硬编码、零内部线程锁与停机死锁，新增通道 0 改动核心代码）。
- **事件驱动三红线（ADR 0003）**：① **双通道物理隔离**——`EventBus` 仅做消息路由与只读广播（fail-open、慢订阅者丢旧保新、异常隔离），安全钩子（`before_tool_call`/`after_tool_call`/Pipe B 入站鉴权/HTTP 鉴权与跨源边界）走独立门禁（同步等待、异常一律 fail-closed）；② **轻主循环 + 受控重体力隔离 + 同会话排队**——网络/路由/调度/子进程全走单线程主循环，重索引检索交受控后台执行器隔离防冻主循环，同会话经 `SessionMailbox` 串行、跨会话并发互不阻塞；③ **单次 DNS 钉死**——`PinnedSSRFBackend` 仅解析校验一次公网 IP 即直连并保留逻辑 Host/SNI，绝不二次解析。
- 后台定时（`SchedulerService`）与值班（`WatchmanService`）均与主对话隔离：无人值守回合禁止写规则/长期记忆/值班配置与 Shell 工具，仅经 `push_message` 先送达后投影；值班员 `tools=()` 严格只读，对不可信事件消毒并受静默时段与每日唤醒上限硬门禁约束。

---

## 四、纵深安全不变量（Why 指针）

1. **文件系统与凭据隔离**：`shared/files_policy.py` 以 `NFKC + casefold + 零宽剥离` 阻断 APFS 大小写折叠绕过，并以 `(st_dev, st_ino)` 递归封堵指向 `data/config`/`data/state`/凭据文件的软硬链接（统一覆盖文件工具、列举、检索与附件）；`write_root` 严格限定 `data/workspace/` 且覆盖自动备份；用户密钥以 `0700/0600` 存于 `data/config/`，与只读 `/app/config` 解耦。
2. **单轨沙箱 Shell 与内核级只读 Docker 隔离**：淘汰脆弱的用户态命令白名单，全环境单轨运行纯异步 `SandboxProcessManager`（凭据/含 `@` 代理剥离、独立 POSIX 进程组整组回收、TOAST 卸载与后台无人值守硬封锁）；生产部署以单文件零克隆 [compose.yaml](../compose.yaml) 落实只读根文件系统、`cap_drop: [ALL]`、`no-new-privileges`、`noexec /tmp` 与非 root 硬隔离（详见 [ADR 0004](decisions/0004-single-mode-sandbox-shell.md)）。
3. **直连防 SSRF 与防间接提示词注入**：联网与 RSS 采集统一经 `shared/net_http.py`（`AsyncSafeHttpClient` + `PinnedSSRFBackend`）做单次公网 IP 校验（拦截私网/隧道/IDNA 句号与非规范 IPv4）并直连已校验 IP（保留逻辑 Host/SNI、禁用跨源连接复用与环境代理）；同轮一旦调用任意网络工具，执行期门禁钩子立即 fail-closed 锁死 `save_rule`，防止网页内容持久化篡改全局规则。
4. **Web 鉴权、静态边界与附件自省**：一次性 `#t=` 票据仅存 SHA-256 哈希并兑换 `HttpOnly; SameSite=Lax` Cookie，全路由强校验 `Host`/`Origin`/`Sec-Fetch-Site` 与安全头；零构建前端（`scripts/web_ui/`）经受限只读 `/static/*`（仅放行 `css/*.css`、`js/*.js`，拒穿越与 `O_NOFOLLOW` 拒软链，[ADR 0005](decisions/0005-zero-build-modular-web-ui.md)）分发；附件闭环与脱敏自省见 [ADR 0002](decisions/0002-channel-attachments-and-runtime-introspection.md)。

---

## 五、明确工程取舍

- **跨轮历史剥离工具轨迹**：只持久化 `user`/`assistant` 正文以控 Token 与稳前缀缓存；追问上轮未写入正文的工具细节需重读。
- **工作区写文件不做跨文件回滚**：回合中止仅回滚未提交问答与暂存事实，已落盘文件靠 `data/workspace/.backups/` 恢复。
- **轻量词面检索上限**：内置双语 SQLite FTS5 BM25 兼顾毫秒级延迟与可解释性，零词面重叠改写/多跳可经 `RetrieverProtocol` 外挂插件。
- **记忆插件白名单耦合**：仅 `plugins/fts5_retriever.py` 允许依赖 `assistant.memory` 与 `memory_lifecycle`，其余插件零耦合 `assistant.*` 且由 AST 守卫锁死。
