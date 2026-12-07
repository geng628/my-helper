# ADR 0003：单线程全异步事件驱动架构与精简成熟依赖策略

- **状态**：已采纳（2026-12-07，Issue `#173`）
- **替代**：替代早期“全栈严守 Python 标准库零第三方运行依赖”与“多线程阻塞 I/O + 通道路由硬编码”前提

## 背景

从第一性原理审视，个人 AI 助手约 **99% 的耗时都在等待网络与外部事件**（大模型流式输出、Telegram 长轮询、本地网页 HTTP/SSE、定时闹钟、值班探针与沙箱子进程）。早期为严守“生产零第三方运行依赖”，系统被迫基于标准库 `urllib`、`http.server.ThreadingHTTPServer`、`threading.Thread`/`Timer` 与多线程 `sqlite3` 搭建阻塞 I/O 运行态，随着通道、定时调度、主动值班与沙箱后台任务演进，暴露出三类结构性债务：

1. **锁与停机竞态债务**：跨线程会话锁、重连/停机代次（epoch）与线程退场同步持续产生细微死锁与竞态隐患（如 `#163`、`#167` 多轮加固所见）。
2. **通道路由硬编码**：定时提醒与主动值班在核心运行态中点名分支 `telegram:` / `web`，未来接入新渠道（如飞书、企业微信或桌面端）被迫修改核心调度代码。
3. **重复造脆弱的异步/HTTP/SSE 轮子**：标准库缺乏原生异步 HTTP 客户端、异步 SQLite 与 ASGI 服务端，继续硬写阻塞封装既难支持原生协程取消，又难以无死锁管理长连接 SSE 与子进程流式输出。

## 决策

1. **收敛至唯一单线程 `asyncio` 原生事件循环**：
   - 所有网络 I/O、定时调度、值班巡检、SSE 推送与子进程管道均采用原生异步实现（`asyncio.create_subprocess_exec`、原生 `CancelledError` 协同取消），彻底消除运行期内部线程锁、停机死锁与跨线程状态交接竞态；严禁以 `asyncio.to_thread` 胶水掩盖阻塞网络或子进程 I/O。
2. **确立 100% 事件驱动微内核与渠道自注册**：
   - 一切外部输入（Web、Telegram、CLI、定时触发、值班信号、后台任务完成）统一封装为强类型事件投递至单一 `EventBus`。
   - 所有交互渠道实现统一 `ChannelAdapter` 协议向 `ChannelRegistry` 自注册；核心引擎、定时闹钟与值班员严禁硬编码通道名，新增渠道零改动核心代码。
3. **摘除“零第三方运行依赖”死规矩，改采“精简成熟异步白名单”策略**：
   - **按需引入精简纯 Python/通用 wheel 异步基座**：生产依赖仅引入 4 个轻量成熟包——`httpx`（全异步 HTTP/SSE）、`aiosqlite`（单连接异步 SQLite）、`starlette` 与裸 `uvicorn`（单线程原生 ASGI/SSE，刻意不选 `uvicorn[standard]` 以免在 `amd64`/`arm64` 容器构建时引入 C 编译器/原生扩展摩擦）；开发测试引入 `pytest-asyncio`（阶段 4 整车联调按需引入真浏览器测试工具 `playwright`）。
   - **减法边界绝不退让**：不预埋用不到的功能；依然坚决拒绝重型 Agent 框架（LangChain、LlamaIndex 等）与外部中间件集群（Redis、PostgreSQL、Celery、独立向量库集群）；网页前端继续严守零构建、零外部 CDN 的单文件原生 HTML/CSS/JS。
   - **机械依赖卫生门禁**：依赖由 [../../pyproject.toml](../../pyproject.toml) 与 [../../uv.lock](../../uv.lock) 锁定，并在 [../../scripts/check.py](../../scripts/check.py) 强制校验运行期白名单、重型框架黑名单，以及禁止直接 VCS/URL/本地路径依赖与 `[tool.uv.sources]` 偷渡。
4. **纵深安全、记忆透明与三层漏斗 100% 继承**：
   - `shared/` + `ai ← agent ← assistant` 单向依赖漏斗、外置插件隔离、透明 Markdown 记忆、只读 Docker 内核沙箱（[0001](0001-docker-sandbox-full-shell.md)）、附件收发闭环与脱敏自省（[0002](0002-channel-attachments-and-runtime-introspection.md)）、DNS Pinning 防 SSRF、IDNA 标点拦截、跨源剥离密钥头与无人值守禁 Shell 全部保留，按 Issue `#173` 分 5 个小步阶段平滑演进。

## 硬性架构红线

在 Issue `#173` 各阶段实现与后续演进中，以下三条架构不变量属于不可妥协的硬红线：

1. **双通道物理隔离（大喇叭 vs 保安门禁）**：
   - `EventBus` 只承担消息路由与只读状态广播职责，遵循 **fail-open** 原则——绝不阻塞主对话推理、慢订阅者采用丢旧保新策略、单个订阅者异常严格隔离不扩散。
   - 安全校验与拦截钩子（`before_tool_call`、`after_tool_call`、HTTP 鉴权及 `Host`/`Origin`/跨源边界）必须走独立门禁通道，遵循同步等待放行、任意异常一律 **fail-closed** 拦死原则；两条通道物理隔离，绝不混用。
2. **单次 DNS 钉死（防中途掉包）**：
   - 迁移至 `httpx` 时，每一跳仅做一次公网 IP 校验与解析，并通过自定义底层连接后端直连已校验 IP（同时保留逻辑 `Host`、TLS SNI `server_hostname` 与按逻辑主机隔离的连接池）；严禁“先查一次 DNS 校验再让 `httpx` 自己重查一次”的假防护，彻底封堵 DNS Rebinding 与跨源连接复用绕过。
3. **轻主循环 + 受控重体力隔离 + 同会话排队**：
   - 所有网络 I/O、事件路由、定时调度、状态机与子进程管道均运行在唯一单线程 `asyncio` 主循环内，避免线程锁与停机竞态。
   - 纯本地重 CPU 计算、大规模检索或重型文件解析允许交由受控后台执行器隔离运行，防止长时间阻塞冻住事件循环。
   - 同一会话的消息经 `SessionMailbox` 严格排队串行执行（防状态撕裂与并发交错写库），不同会话间并发推进互不阻塞。

## 权衡与边界

- **收益**：单线程确定性并发大幅压缩并发缺陷面；全链路原生协程取消与零死锁优雅退场；跨渠道扩展解耦且保留单文件 [../../compose.yaml](../../compose.yaml) 分钟级自托管体验。
- **代价与限制**：[../../Dockerfile](../../Dockerfile) 构建期需使用锁定版本的 `uv` 从 `uv.lock` 安装运行期白名单依赖（安装后删除 `uv` 并将 `/app/.venv` 设为全员只读，兼容 UID `1000` 与 `read_only: true`）；任何新增生产第三方包必须先经新 ADR 或修订评审，并同步更新白名单门禁。
- **相关实现与守卫**：[../../pyproject.toml](../../pyproject.toml)、[../../Dockerfile](../../Dockerfile)、[../../scripts/check.py](../../scripts/check.py)、[../non-goals.md](../non-goals.md)、[../architecture.md](../architecture.md)。
