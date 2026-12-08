# My Helper v2

一个**单人自托管、轻量精简**的 Python 3.12+ 本地个人与学习 AI 助手。它把长期记忆保存为透明可读的 Markdown 文件，支持多厂商模型流式对话、可折叠思考过程、本地工具调用与间隔复习卡片。遵循 [ADR 0003](docs/decisions/0003-single-thread-async-event-driven-architecture.md)，按需引入精简成熟的异步基座（`httpx`、`aiosqlite`、`starlette`、`uvicorn`），不预埋用不到的功能，仍拒绝重型 Agent 框架与外部中间件集群；开发测试使用 `pytest` / `pytest-asyncio`。

## 快速开始

### 方式一：零克隆三步傻瓜式 Docker 启动（推荐，Windows / macOS / Linux 通用）

**无需 `git clone`、无需安装 Python、无需提前建目录或手写 `.env` / `models.dsl`**。官方通过 GHCR 自动发布 `linux/amd64` + `linux/arm64` 双架构预构建镜像（`ghcr.io/geng628/my-helper:latest`），原生支持 Windows、macOS（Apple Silicon / Intel）与 Linux，自带内核级只读沙箱与断电自启。

#### 第 1 步：安装 Docker 并仅下载 `compose.yaml`

先安装并启动 Docker（Windows / macOS 安装 [Docker Desktop](https://docs.docker.com/get-docker/)，Linux 安装 [Docker Engine](https://docs.docker.com/engine/install/)）。然后新建一个空文件夹，仅下载单个 [compose.yaml](https://raw.githubusercontent.com/geng628/my-helper/main/compose.yaml)（也可右键该链接「另存为 `compose.yaml`」）：

- **macOS / Linux**：
  ```bash
  mkdir -p my-helper && cd my-helper
  curl -fsSLO https://raw.githubusercontent.com/geng628/my-helper/main/compose.yaml
  ```
- **Windows（PowerShell）**：
  ```powershell
  mkdir my-helper; cd my-helper
  irm https://raw.githubusercontent.com/geng628/my-helper/main/compose.yaml -OutFile compose.yaml
  ```

#### 第 2 步：一键启动并获取 10 分钟一次性登录链接

```bash
# 拉取预构建镜像并后台启动（命名卷自动对齐权限，仅监听本机 127.0.0.1:8765，内置单轨沙箱完整 Shell）
docker compose up -d

# 生成 10 分钟一次性登录链接（用后即失效，可加 --ticket-ttl <秒> 自定义有效期）
docker compose exec my-helper python scripts/web_chat.py --login-url
```

#### 第 3 步：浏览器打开链接，粘贴 API Key 开聊

1. 在浏览器打开上一步输出的 `http://127.0.0.1:8765/#t=...` 链接，页面自动完成登录并清除地址栏票据；
2. 在首次弹出的「欢迎使用：只需填一个模型 API Key 即可开聊」窗口中选择厂商、粘贴 API Key（自动防误填拦截网址/代理地址与 Telegram Token），可先点「测试连通」确认密钥与厂商匹配，再点击「保存并立即生效」即可开始对话；
3. 后续可随时点击左下角齿轮/Telegram 状态进入设置浮窗，按需配置 Telegram 双向通道（给自己的机器人点 `Start` 发一句 `hi` 后点击「自动获取 Chat ID」一键填入，无需第三方查询机器人）；或在右上角随时展开右侧分栏工作台，边聊边编辑 `WATCH.md` 嘱托、管理定时提醒、查看 `inbox.md` 待看清单与长期记忆，并在左下角切换 6 套纸感/墨纸主题与衬线/无衬线阅读字体。

#### 常用 Docker 操作与说明

- **一行升级**：`docker compose pull && docker compose up -d`（自动沿用已有记忆与密钥）。
- **停止 / 重启 / 看日志**：`docker compose stop` / `docker compose up -d` / `docker compose logs --tail=200`。
- **数据持久化提醒**：长期记忆、工作区与 `0600` 凭据统一保存在 Docker 命名卷 `data`（`/app/data`）中，普通 `docker compose stop` 或 `docker compose down` 不会删除数据；**切勿运行 `docker compose down -v`**，`-v` 会永久清空命名卷内的全部记忆与配置。
- **更换本机端口**：若 `8765` 端口被占用，在 `compose.yaml` 同目录创建 `.env` 文件写入 `MY_HELPER_PORT=9000`（全平台通用；macOS / Linux 也可直接运行 `MY_HELPER_PORT=9000 docker compose up -d`），随后重新执行 `docker compose up -d`。
- **贡献者本地源码构建**：已克隆本仓库开发时，可叠加 [compose.dev.yaml](compose.dev.yaml) 从本地源码构建（自动复用 [compose.yaml](compose.yaml) 全部只读沙箱策略）：
  ```bash
  docker compose -f compose.yaml -f compose.dev.yaml up -d --build
  ```

### 方式二：本机 Python 直接运行（开发与评测）

环境要求：**Python 3.12+** 与 [uv](https://docs.astral.sh/uv/)。

```bash
# 1. 安装运行与开发环境（uv 锁定精简异步基座与测试依赖）
uv sync

# 2. 运行确定性一键体检（pytest + 架构守卫 + 覆盖率 >=90% + 检索 >=90% + 依赖卫生/注释/类型/配置/断链守卫；快速迭代可加 --quick）
uv run python scripts/check.py --quick
# 或直接运行单测：
uv run pytest -v

# 3. 启动本地网页端（或 CLI 终端向导）
uv run python scripts/web_chat.py --open
# 或使用终端交互向导与命令行对话：
uv run python -m personal_assistant setup && uv run python -m personal_assistant chat
```

---

## 核心能力

- **多厂商流式对话与思考视图**
  原生支持 OpenAI、DeepSeek（含 Reasoner 思考流）、Anthropic Claude、Google Gemini、通义千问、Kimi、GLM 与 Ollama；支持同一会话中途热切换模型，以及「前台思考模型 + 后台整理模型」双槽分工，可实时折叠推理过程并随时停止生成。
- **透明可控的 Markdown 长期记忆与主动值班工作区**
  长期记忆以纯文本存储在 `data/memory/`，可用任意编辑器查看或修改；后台自动沉淀新事实、替换冲突旧值并归档过期日程，配合内置 SQLite FTS5 双语全文检索按需召回。统一事件观察工作区位于 `data/workspace/watch/`（`WATCH.md` 嘱托、`inbox.md` 待看、`notes.md` 便签、`events/` 事件流与 `log/` 流水），支持 `sources/*.jsonl`、受控可执行脚本探针、内置轻量 RSS/Atom 订阅与本地复习/截止日期扫描；内置轻量只读值班员（`wake`/`inbox`/`log`，每日最多主动唤醒 5 次、北京时间 23:00–08:00 静默时段自动转待看）与每日 21:30 晚间复盘。
- **开箱即用的工具、附件收发、定时调度与学习插件**
  内置 **9 个文件/记忆/自省/发送工具**（`list_files`、`search_markdown`、`read_markdown`（支持 `offset`/`limit` 流式读取 `>64KB` 大文件并输出 `N→` 行号）、`write_file`、`edit_file`（工作区精确局部编辑与 `replace_all`）、`send_file`（将工作区普通文件按回合安全回传给 Telegram/网页端用户）、`remember_fact`、`save_rule`、`get_runtime_status`（只读脱敏运行态自省））、**3 个持久化定时工具**（`schedule_job`、`list_jobs`、`cancel_job`，支持 `once`/`daily`/`weekly`/`interval` 与 `notify`/`run`）及 **10 个插件工具**（时间、计算示例、跨会话历史检索、命令行与沙箱后台任务 `run_command`/`read_task_output`/`stop_task`、联网搜索与抓取、间隔复习卡片 `save_study_card`/`list_due_reviews`）；默认按 [config/tools.json](config/tools.json) 白名单启用 21 个工具与 2 个只读快捷命令（`cmd_git_status`、`cmd_disk_usage`）。
- **默认开启的纵深安全护栏与只读 Docker 沙箱**
  应用层写文件与精确编辑严格限定在 `data/workspace/` 且改前自动备份；Shell 工具单轨运行完整 `bash`/管道/后台任务统一执行协议（自动剥离敏感环境变量与含 `@` 代理、按 POSIX 进程组清理父子孙进程、无人值守后台回合硬封锁 Shell、并在后台任务结束时支持 Telegram/Web 主动推送完成简报，详见 [ADR 0004](docs/decisions/0004-single-mode-sandbox-shell.md)）；联网工具直连公网 IP 防 SSRF 并在同轮联网后锁死全局规则写入、密钥 `0600` 落盘于 `data/config/` 并受 `.gitignore`/`.dockerignore` 与沙箱屏蔽；网页端支持 10 分钟（可经 `--ticket-ttl` 自定义）一次性 `#t=` 登录票据（磁盘仅存 SHA-256、首次兑换原子销毁防重放）与 `HttpOnly; SameSite=Lax` Cookie 会话；部署层通过 [.github/workflows/docker-publish.yml](.github/workflows/docker-publish.yml) 自动发布 `linux/amd64` + `linux/arm64` 双架构 GHCR 预构建镜像（`ghcr.io/geng628/my-helper:latest`，内置 `git` 与 `curl`），提供零克隆单文件 [compose.yaml](compose.yaml)（配合本地源码叠加配置 [compose.dev.yaml](compose.dev.yaml) 与 [Dockerfile](Dockerfile)）落实只读内核硬隔离（非 root、`read_only: true`、`cap_drop: [ALL]`、`no-new-privileges`、`noexec /tmp`、默认命名卷 `data:/app/data`、镜像内置只读 `/app/config`、仅映射 `127.0.0.1:${MY_HELPER_PORT:-8765}:8765`）。
- **本地 CLI、原生网页控制台与轻量 Telegram 双向守护（支持文件/图片收发闭环与实时事件推送）**
  `CLIChannel`、`WebChannel`（Starlette + 裸 Uvicorn）与 `TelegramChannel`（纯异步 `httpx`）运行在同一单线程 `asyncio` 事件循环的 `AssistantRuntime` / `EventBus` / `ChannelRegistry` 微内核上；网页端为 100% 离线零外部 CDN 单文件原生 HTML/CSS/JS（[scripts/web_ui.html](scripts/web_ui.html)），采用三栏纸面书房与可拖拽右侧分栏工作台设计：内置 6 套纸感/墨纸色系（`paper`/`ochre`/`moss` 各含亮暗两套，默认跟随系统深浅色并持久化）与衬线/无衬线阅读字体切换、左侧可折叠会话边栏（基于受鉴权只读 `GET /api/sessions` 按注册表不透明前缀动态过滤外部通道并按日期分组，支持 `Cmd/Ctrl+Shift+O` 开新对话）、中栏无框书页式阅读流（支持长命令实时 `ToolUpdate` 滚动输出、手动上滚不劫持视口、代码块与回复一键复制、安静可折叠思考与工具轨迹、文件/图片上传与 `send_file` 安全下载卡片，强制 `Content-Disposition: attachment` + `nosniff` + CSP 隔离防存储型 XSS）、右侧可拖拽调宽分栏工作台（经 `GET /api/events` 实时 SSE 免刷新同步提醒/待看/后台任务 Toast 与任务错误详情，支持编辑 `WATCH.md`、管理定时提醒、查阅长期记忆与刷新索引），以及独立设置浮窗（`#t=` 自动登录与首启零配置引导、API Key 防误填校验与非侵入「测试连通」、Telegram 官方 `getUpdates` 一键「自动获取 Chat ID」/ 连通测试与热启停）；统一入口（[scripts/web_chat.py](scripts/web_chat.py) `--require-auth --enable-proactive`）与独立 Telegram 守护脚本（[scripts/telegram_bot.py](scripts/telegram_bot.py)）均支持长轮询、瞬态故障指数退避自愈、文档与图片（含无说明消息）接收落盘及 `send_file` 自动经 `sendPhoto`/`sendDocument` 回传、纯异步定时调度服务（`SchedulerService`）与值班巡检服务（`WatchmanService`），提供 `/jobs`、`/inbox`、`/watches`、`/log [YYYY-MM-DD]`、`/status`、`/model`、`/memory`、`/stop` 命令，推荐通过 [compose.yaml](compose.yaml) 只读 Docker 容器或 Linux `systemd`（模板见 [deploy/my-helper-telegram.service](deploy/my-helper-telegram.service)，需开启 `loginctl enable-linger`）常驻运行。

---

## 模型配置与常用命令

### 快速配置 `config/models.dsl`

除交互向导 `setup` 外，也可复制 [config/models.example.dsl](config/models.example.dsl) 为 `config/models.dsl` 编辑：

```text
# 一行预设（支持 deepseek / deepseek-reasoner / anthropic / gemini / qwen / kimi / glm / openai / siliconflow / ollama）
use deepseek-reasoner sk-你的DeepSeek密钥
add deepseek sk-你的DeepSeek密钥
add anthropic sk-ant-你的Anthropic密钥
consolidator deepseek
# watch deepseek  # 可选：为值班员指定独立廉价模型（默认复用 consolidator）

# 高级块语法：声明 api 协议、思考级别、上下文窗口与缓存保留策略
model claude_deep {
  api             anthropic-messages
  base_url        https://api.anthropic.com
  model           claude-sonnet-4-5
  api_key         sk-ant-你的Anthropic密钥
  max_tokens      8192
  reasoning       medium
  cache_retention long
}
```

### 离线演示与评测命令

```bash
# 一键全量确定性体检（pytest + 覆盖率 >=90% + 离线检索 >=90% + 依赖卫生 + 5 树中文注释 + 4 树零 type: ignore + YAML/bash/Compose + Markdown 断链）
uv run python scripts/check.py

# 零配置离线 ReAct 演示（无需 API Key）
uv run python scripts/demo.py --show-messages

# 语句覆盖率检查（CI 强制 >= 90% 门禁）
uv run python scripts/coverage_report.py --fail-under 90

# 离线检索基准（零 API 调用，支持 --fail-under 门禁）
uv run python -m evals --mode search --retriever fts5_bm25 --fail-under 0.90

# 系统工程与检索扩展量化压测（离线零 API 调用；加 --live-kv-ablation 同步跑实模 KV 前缀冻结消融）
uv run python -m evals --mode bench --output /tmp/bench-report.json
uv run python -m evals --mode bench --live-kv-ablation --kv-turns 8 --output /tmp/bench-kv.json

# 下载公开评测集（存入 gitignore 的 evals/public/）并运行检索或实模评测
uv run python -m evals --mode download --dataset all --longmemeval-limit 70 --locomo-memory-limit 100 --locomo-max-convs 1
uv run python -m evals --mode search --data-dir evals/public/locomo_search_data --cases evals/public/locomo_search_cases.jsonl
uv run python -m evals --mode memory --model deepseek --workers 3 --output /tmp/eval-memory.json
```

---

## 测试基线与评测结果

- **当前质量基线**：确定性单测 **`513 passed`**（含 6 场全链路整车黑盒联合测试、真实无头 Chrome/Chromium 浏览器 CDP E2E、离线新手用户旅程、Telegram HTML/UTF-16 模糊分块与 Node 前端纯函数/XSS 校验），语句覆盖率 **`92.15%`**（CI 门禁 `>= 90%`），离线检索 `fts5_bm25` 回归 **`38/40 (95.0%)`**，统一由 [scripts/check.py](scripts/check.py) 与 GitHub Actions Linux CI（受 `main` 分支保护 `verify` + `docker-sandbox` 强制门禁）同步守卫 13 项门禁：单测、覆盖率、离线检索、5 树 AST 中文注释、4 树零 `# type: ignore`、TOML/JSON/YAML/CI `bash -n`/Compose、ADR 0003 依赖白名单、隐私/怪字符、测试棘轮、Markdown 0 断链、文档体积上限与只读 Docker 沙箱实容器验真。
- **评测方法与局限说明**（当前基线见 [docs/dev-log.md](docs/dev-log.md)，历史逐轮明细见 [docs/archive/dev-log-history.md](docs/archive/dev-log-history.md)）：
  1. [evals/sample_cases.jsonl](evals/sample_cases.jsonl)（40 题）与 [evals/memory_scenarios.jsonl](evals/memory_scenarios.jsonl)（16 场景）为**仓库内开发回归集**，外部泛化请重点参考公开集。
  2. `LongMemEval_oracle` 为仅含证据会话的官方 Oracle 子集分层抽样（`70/500`，每类 10 题），衡量多轮提炼、更新与时序问答准确率，**非全库噪声检索召回率**。
  3. `LoCoMo Memory`（100 题）出自单段 19 会话长对话 `conv-26`（沉淀一次后逐题隔离提问）；跨对话检索由 `LoCoMo Search`（200 题 / 272 篇）单独评估。
  4. 实模评分统一采用零测试集实体的中立提示词 `v2-neutral`（`prompt_sha256 = "08e7c0adcb56"`），并标注 `self_judged`。

### 记忆与检索准确率基准

| 基准集 | 规模与性质 | 最新基线 | 说明与局限 |
| --- | --- | --- | --- |
| [evals/sample_cases.jsonl](evals/sample_cases.jsonl) | 仓内离线检索（40 题） | `fts5_bm25` **`38/40`（`95.0%`）**，MRR `0.931` | `linear` 基线 `32/40`（`80.0%`）；负例干净度 `100%` |
| `LoCoMo Search`（ACL 2024） | 公开多对话检索（200 题 / 272 篇） | `fts5_bm25` **`121/200`（`60.5%`）**，Recall **`73.8%`**，MRR `0.690` | 经文档级+行级两层融合与单文件多段合并从 `52.5%` 提升 **+8.0 pp**（较 `linear` `28.5%` **+32.0 pp**）；`single-hop` / `temporal` 均达 **`94%`**（Recall `98%`/`96%`），零词面重合多跳仍受词法上限约束 |
| [evals/memory_scenarios.jsonl](evals/memory_scenarios.jsonl) | 仓内实模记忆（16 场景，`v2-neutral`） | 历史 `1b421d2` **`15/16`（`93.8%`）**；最新 `ca7fbd1` 严格文件断言 **`13/16`（`81.3%`）** | `ca7fbd1` 16/16 语义答对、142 次调用服务端缓存命中 `77.3%`（前缀复用 `93.4%`）；其中 2 例因 [ADR 0004](docs/decisions/0004-single-mode-sandbox-shell.md) 放开完整 Bash 后模型绕过 `edit_file` 直写 `projects.md` 保留 `[v1]` 历史串所致 |
| `LoCoMo Memory`（`conv-26`） | 公开 19 会话长对话（100 QA，`v2-neutral`） | **`80/100`（`80.0%`）**，CI `[71.1%, 86.7%]` | 去泄漏后较旧 `v1` Judge（`84/100`）回落 4 题 |
| `LongMemEval_oracle`（ICLR 2025） | 公开证据会话抽样（`70/500`，`v2-neutral`） | **`63/70`（`90.0%`）**，CI `[80.8%, 95.1%]` | 拒答/单会话类均 `10/10`；失分集中于时序推理（`7/10`） |

### 系统工程与消融量化基准（[evals/system_bench.py](evals/system_bench.py)，`f61ab8e` / `ca7fbd1` 实测）

![DeepSeek 实模 KV Cache 前缀冻结消融实验](docs/assets/bench-kv-ablation.svg)

![记忆检索扩展消融与单线程异步微内核工程压测](docs/assets/bench-retrieval-kernel.svg)

| 维度 | 对照 / 负载口径 | 实测结果 | 关键结论与诚实边界 |
| --- | --- | --- | --- |
| **KV Cache 前缀冻结消融**（实模 `deepseek-chat`） | 8 轮受控对话、23 生产工具、首轮 `4,895` tok、`tool_calls=0`、保守先跑实验组 | 未冻结对照命中 **`20.2%`**（`7/7` 断档，未命中 `37,951` tok，TTFT `718.7ms`）→ 冻结方案命中 **`86.5%`**（热轮 T2–T8 **`96.2%`**，`0/7` 断档，未命中 `6,535` tok，TTFT `610.6ms`） | 未命中输入 **-82.8%**，按 0.1× 缓存计费估算输入费用 **-72.5%**，均值 TTFT **-108.0ms（-15.0%）**；TTFT 受公网波动影响 |
| **记忆检索扩展性**（`Linear` vs `FTS5 BM25`） | 双语高干扰语料（`~3.8 KB/篇`，`avg_df ~19%`，50 题），`100 → 500 → 2,000 → 5,000` 篇 | Top-5 命中：`Linear` `100%→90%→20%→10%` vs `FTS5` 全程 **`100%`**；P95：`17.0/81.9/361.6/825.8ms` → **`15.7/50.9/181.6/450.6ms`**（最高 **1.99×**） | 5,000 篇高干扰下 `FTS5` 命中率领先 **10×**、延迟快 **1.83×**；端到端含 `iter_searchable_files` 实时安全目录 `O(N) stat` 校验 |
| **毫秒级确定性取消**（单线程微内核） | 流式 SSE 中断（20 轮）、`/new` 队列排空（10 轮）、POSIX 进程组杀父子孙进程树（10 轮） | 流式取消 P95 **`0.37ms`**（0 脏写、0 SSE 泄漏）；`/new` P95 **`1.25ms`**；进程组取消 P95 **`0.72ms`**（取消前验活，0 孤儿进程） | 基于本机回环流式服务（macOS arm64，Python 3.12）消除外网抖动 |
| **多会话并发与内存水位** | `1 → 10 → 32` 并发会话（每回合 ~60ms 流式 IO）+ Linux 实机只读 Docker 生产容器 | 吞吐 **`14.0 → 92.3 → 112.7 turns/s`**（**8.06×**），事件循环 P95 抖动 **`0.76 → 1.50 → 3.80ms`**，并发新增 OS 线程 **`0`**（恒定 2 线程），Python 堆峰值 `0.31 → 1.66 MiB`（0 串话） | 实机只读 Docker 容器（Web + Telegram + 调度 + 值班全开）常驻仅 **`41.0 MiB / 512 MiB`（`8.0%`）**、CPU `0.28%`、`4 PIDs` |
| **Telegram HTML 富文本排版** | 含表格卡片/代码块/链接/emoji/Token 脚注综合样本（500 次） | 吞吐 **`2,494 msgs/s`**（P50 `0.35ms` / P95 `0.63ms`），100% 通过严格 HTML 标签白名单与 UTF-16 4096 校验 | 离线解析器吞吐，不含 Telegram 远端 API 网络往返 |

---

## 项目结构

```text
my_helper_v2/
├── config/                    # tools.json 白名单/安全配置、models.example.dsl 示例
├── personal_assistant/        # 核心包（精简异步基座 + 三层漏斗）
│   ├── shared/                # 共享零向上依赖底座（primitives / output_truncation / files_policy / text_search / net_http）
│   ├── ai/                    # Layer 1：统一流式协议、注册表、四大原生厂商翻译器与 KV Cache 观测
│   ├── agent/                 # Layer 2：单层 ReAct 循环、工具流水线与插件主板
│   └── assistant/             # Layer 3：单线程事件总线/通道注册表/会话邮箱/AssistantRuntime、Markdown 记忆、aiosqlite 双游标、Web/Telegram/CLI 通道、定时与值班服务
├── plugins/                   # 可插拔工具（plugins/tools/*.py）、FTS5 检索、DSL 编译与遥测插件
├── scripts/                   # 确定性一键体检（check.py）、离线演示（demo.py）、本地网页端（web_chat.py）、Telegram 守护（telegram_bot.py）与覆盖率脚本
├── Dockerfile / compose.yaml / compose.dev.yaml  # 只读内核沙箱镜像、零克隆单文件部署与本地源码构建叠加配置
├── deploy/                    # Linux systemd 托管服务模板（my-helper-telegram.service）
├── evals/                     # 顶层离线与实模评测套件（search / agent / memory / download）
├── tests/                     # 确定性单测、离线端到端用户旅程、宿主隔离、跨协议契约、模糊/差分与架构守卫
├── docs/
│   ├── non-goals.md           # 产品定位与“明确不做”清单（防止演进失控膨胀）
│   ├── decisions/             # 轻量架构决策记录（ADR 0001–0004：Docker 沙箱、附件自省、单线程全异步、单轨沙箱 Shell）
│   ├── architecture.md        # 精简架构总览（<= 12 KB：三层依赖图、核心数据流、安全不变量与 Why 指针）
│   ├── archive/               # 历史归档（dev-log 详录与早期设计稿 mvp-design-v1.md）
│   └── dev-log.md             # 原地覆盖当前状态卡（<= 6 KB：基线、指标、近期里程碑与下一步）
├── AGENTS.md                  # 协作规范、TDD 与原子提交/Rebase 研发流程
└── pyproject.toml
```

---

## 延伸文档

| 文档 | 内容说明 |
| --- | --- |
| [docs/non-goals.md](docs/non-goals.md) | 产品定位与“明确不做（Non-Goals）”清单，守住精简依赖边界、单人自托管与极简单层内核 |
| [docs/decisions/](docs/decisions/README.md) | 轻量架构决策目录（ADR）：单轨沙箱完整 Shell、通道附件收发闭环与单线程全异步事件驱动架构 |
| [docs/architecture.md](docs/architecture.md) | 精简架构总览（`<= 12 KB`）：共享底座与三层漏斗依赖图、五大插件插槽、KV Cache/读写解耦与纵深安全不变量 |
| [docs/dev-log.md](docs/dev-log.md) | 原地覆盖更新的当前状态卡（`<= 6 KB`：主干基线、最新验证与评测指标、近期里程碑与下一步） |
| [docs/archive/dev-log-history.md](docs/archive/dev-log-history.md) | 历史全量演进归档（截至 `#157` 的架构快照、排坑档案与评测总账；早期初稿归档见 [mvp-design-v1.md](docs/archive/mvp-design-v1.md)） |
| [AGENTS.md](AGENTS.md) | 跨会话协作红线、代码与测试规范、AST 架构守卫及原子提交/Rebase 流程 |

## License

[MIT](LICENSE)
