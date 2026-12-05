# My Helper v2

一个**零第三方运行依赖**的纯 Python 本地个人与学习 AI 助手。它把长期记忆保存为透明可读的 Markdown 文件，支持多厂商模型流式对话、可折叠思考过程、本地工具调用与间隔复习卡片。生产代码仅使用 Python 3.12+ 标准库，`pytest` 仅作开发测试依赖。

## 快速开始

### 方式一：三步傻瓜式 Docker 启动（推荐，零手写配置、零权限坑）

无需提前 `mkdir -p data`，无需手写 `.env` 或 `models.dsl`，Windows / macOS / Linux 通用，自带内核级只读沙箱与断电自启：

```bash
# 1. 一键构建并后台启动（命名卷自动对齐权限，仅监听本机 127.0.0.1:8765）
docker compose up -d

# 2. 生成 2 分钟一次性登录链接（点击用后即失效，绝不裸奔）
docker compose exec my-helper python scripts/web_chat.py --login-url

# 3. 浏览器打开上一步输出的链接 -> 按首次弹窗粘贴任意模型 API Key 即可开聊！
#    如需更换宿主机端口：MY_HELPER_PORT=9000 docker compose up -d
#    随时点右上角「主动值班与设置」即可热启停 Telegram、编辑 WATCH.md 嘱托与管理定时任务。
```

### 方式二：本机 Python 直接运行（开发与评测）

环境要求：**Python 3.12+** 与 [uv](https://docs.astral.sh/uv/)。

```bash
# 1. 安装开发环境（仅安装开发测试依赖 pytest）
uv sync

# 2. 运行确定性单测与架构/安全守卫（345 passed，零外部 API 调用）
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
  长期记忆以纯文本存储在 `data/memory/`，可用任意编辑器查看或修改；后台自动沉淀新事实、替换冲突旧值并归档过期日程，配合内置 SQLite FTS5 双语全文检索按需召回。统一事件观察工作区位于 `data/workspace/watch/`（`WATCH.md` 嘱托、`inbox.md` 待看、`notes.md` 便签、`events/` 事件流与 `log/` 流水），支持 `sources/*.jsonl`、受控可执行脚本探针、纯标准库 RSS/Atom 订阅与本地复习/截止日期扫描；内置轻量只读值班员（`wake`/`inbox`/`log`，每日最多主动唤醒 5 次、北京时间 23:00–08:00 静默时段自动转待看）与每日 21:30 晚间复盘。
- **开箱即用的工具、定时调度与学习插件**
  内置 **6 个文件/记忆工具**（`list_files`、`search_markdown`、`read_markdown`、`write_file`、`remember_fact`、`save_rule`）、**3 个持久化定时工具**（`schedule_job`、`list_jobs`、`cancel_job`，支持 `once`/`daily`/`weekly`/`interval` 与 `notify`/`run`）及 **8 个插件工具**（时间、计算示例、跨会话历史检索、受控只读命令行、联网搜索与抓取、间隔复习卡片 `save_study_card`/`list_due_reviews`）；默认按 [config/tools.json](config/tools.json) 白名单启用 16 个工具与 2 个只读快捷命令（`cmd_git_status`、`cmd_disk_usage`）。
- **默认开启的纵深安全护栏与只读 Docker 沙箱**
  应用层写文件严格限定在 `data/workspace/` 且覆盖自动备份、命令行仅放行只读白名单、联网工具直连公网 IP 防 SSRF 并在同轮联网后锁死全局规则写入、密钥 `0600` 落盘于 `data/config/` 并受 `.gitignore`/`.dockerignore` 与沙箱屏蔽；网页端支持 2 分钟一次性 `#t=` 登录票据（磁盘仅存 SHA-256、首次兑换原子销毁防重放）与 `HttpOnly; SameSite=Lax` Cookie 会话；部署层提供 [Dockerfile](Dockerfile) 与 [compose.yaml](compose.yaml) 只读内核硬隔离容器（非 root、`read_only: true`、`cap_drop: [ALL]`、`no-new-privileges`、`noexec /tmp`、默认命名卷 `data:/app/data`、镜像内置只读 `/app/config`、仅映射 `127.0.0.1:${MY_HELPER_PORT:-8765}:8765`）。
- **本地 CLI、原生网页控制台与零依赖 Telegram 双向守护**
  终端、网页与 Telegram 共享同一套会话、记忆与工具编排；网页端为单文件零外部 CDN 原生 HTML/JS（[scripts/web_ui.html](scripts/web_ui.html)），内置 `#t=` 自动登录、首次零配置填 Key 引导以及「主动值班与设置」三标签面板（模型配置、Telegram 连通测试与热启停、`WATCH.md` 嘱托编辑 / 待看 / 定时任务管理）；统一入口（[scripts/web_chat.py](scripts/web_chat.py) `--require-auth --enable-proactive`）与独立 Telegram 守护脚本（[scripts/telegram_bot.py](scripts/telegram_bot.py)）均支持纯标准库长轮询、定时调度守护（`SchedulerDaemon`）与值班巡检守护（`WatchDaemon`），提供 `/jobs`、`/inbox`、`/watches`、`/log [YYYY-MM-DD]`、`/status`、`/model`、`/memory`、`/stop` 命令，推荐通过 [compose.yaml](compose.yaml) 只读 Docker 容器或 Linux `systemd`（模板见 [deploy/my-helper-telegram.service](deploy/my-helper-telegram.service)，需开启 `loginctl enable-linger`）常驻运行。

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
# 零配置离线 ReAct 演示（无需 API Key）
uv run python scripts/demo.py --show-messages

# 多线程语句覆盖率检查（CI 强制 >= 90% 门禁）
uv run python scripts/coverage_report.py --fail-under 90

# 离线检索基准（零 API 调用，支持 --fail-under 门禁）
uv run python -m evals --mode search --retriever fts5_bm25 --fail-under 0.90

# 下载公开评测集（存入 gitignore 的 evals/public/）并运行检索或实模评测
uv run python -m evals --mode download --dataset all --longmemeval-limit 70 --locomo-memory-limit 100 --locomo-max-convs 1
uv run python -m evals --mode search --data-dir evals/public/locomo_search_data --cases evals/public/locomo_search_cases.jsonl
uv run python -m evals --mode memory --model deepseek --workers 3 --output /tmp/eval-memory.json
```

---

## 测试基线与评测结果

- **当前质量基线**：确定性单测 **`345 passed`**，多线程语句覆盖率 **`92.94%`**（CI 门禁 `>= 90%`），离线检索 `fts5_bm25` 回归 **`38/40 (95.0%)`**，GitHub Actions Linux CI 同步在只读 Docker 沙箱实容器内验真零配置启动、一次性登录、网页填 Key、`WATCH.md` 落盘与 `SIGTERM` 优雅退场。
- **评测方法与局限说明**（逐轮明细见 [docs/dev-log.md](docs/dev-log.md)）：
  1. [evals/sample_cases.jsonl](evals/sample_cases.jsonl)（40 题）与 [evals/memory_scenarios.jsonl](evals/memory_scenarios.jsonl)（16 场景）为**仓库内开发回归集**，外部泛化请重点参考公开集。
  2. `LongMemEval_oracle` 为仅含证据会话的官方 Oracle 子集分层抽样（`70/500`，每类 10 题），衡量多轮提炼、更新与时序问答准确率，**非全库噪声检索召回率**。
  3. `LoCoMo Memory`（100 题）出自单段 19 会话长对话 `conv-26`（沉淀一次后逐题隔离提问）；跨对话检索由 `LoCoMo Search`（200 题 / 272 篇）单独评估。
  4. 实模评分统一采用零测试集实体的中立提示词 `v2-neutral`（`prompt_sha256 = "08e7c0adcb56"`），并标注 `self_judged`。

| 基准集 | 规模与性质 | 最新基线 | 说明与局限 |
| --- | --- | --- | --- |
| [evals/sample_cases.jsonl](evals/sample_cases.jsonl) | 仓内离线检索（40 题） | `fts5_bm25` **`38/40`（`95.0%`）**，MRR `0.948` | `linear` 基线 `32/40`；负例干净度 `100%` |
| `LoCoMo Search`（ACL 2024） | 公开多对话检索（200 题 / 272 篇） | `fts5_bm25` **`105/200`（`52.5%`）**，Recall `68.5%` | `single-hop` `94.0%`、`temporal` `92.0%`；多跳受词面限制 |
| [evals/memory_scenarios.jsonl](evals/memory_scenarios.jsonl) | 仓内实模记忆（16 场景，`v2-neutral`） | **`15/16`（`93.8%`）**，CI `[71.7%, 98.9%]` | `1b421d2` 基线；KV 升级后复测 `16/16`（终轮命中 `93.39%`） |
| `LoCoMo Memory`（`conv-26`） | 公开 19 会话长对话（100 QA，`v2-neutral`） | **`80/100`（`80.0%`）**，CI `[71.1%, 86.7%]` | 去泄漏后较旧 `v1` Judge（`84/100`）回落 4 题 |
| `LongMemEval_oracle`（ICLR 2025） | 公开证据会话抽样（`70/500`，`v2-neutral`） | **`63/70`（`90.0%`）**，CI `[80.8%, 95.1%]` | 拒答/单会话类均 `10/10`；失分集中于时序推理（`7/10`） |

---

## 项目结构

```text
my_helper_v2/
├── config/                    # tools.json 白名单/安全配置、models.example.dsl 示例
├── personal_assistant/        # 核心包（零第三方运行依赖）
│   ├── shared/                # 共享零向上依赖底座（primitives / output_truncation / files_policy / text_search / net_http）
│   ├── ai/                    # Layer 1：统一流式协议、注册表、四大原生厂商翻译器与 KV Cache 观测
│   ├── agent/                 # Layer 2：单层 ReAct 循环、工具流水线与插件主板
│   └── assistant/             # Layer 3：Markdown 记忆、双游标 SQLite、上下文装配、回合护栏、双后台与 CLI
├── plugins/                   # 可插拔工具（plugins/tools/*.py）、FTS5 检索、DSL 编译与遥测插件
├── scripts/                   # 离线演示（demo.py）、本地网页端（web_chat.py）、Telegram 守护（telegram_bot.py）与覆盖率脚本
├── Dockerfile / compose.yaml  # 零依赖非 root 只读内核硬隔离 Docker 沙箱部署模板
├── deploy/                    # Linux systemd 托管服务模板（my-helper-telegram.service）
├── evals/                     # 顶层离线与实模评测套件（search / agent / memory / download）
├── tests/                     # 确定性单测、宿主隔离、跨协议契约、模糊/差分与架构守卫（345 passed）
├── docs/
│   ├── architecture.md        # 完整架构剖析、插件主板、KV Cache、动态压缩与纵深安全详解
│   ├── mvp-design.md          # 系统设计图、模块职责与工程权衡
│   └── dev-log.md             # 当前基线、ADR 决策、排坑档案、评测总账与演进记录
├── AGENTS.md                  # 协作规范、TDD 与原子提交/Rebase 研发流程
└── pyproject.toml
```

---

## 延伸文档

| 文档 | 内容说明 |
| --- | --- |
| [docs/architecture.md](docs/architecture.md) | 完整架构剖析：共享底座与三层漏斗、Pi ch04 翻译器、五大插件插槽、KV Cache、动态压缩红线与纵深安全 |
| [docs/mvp-design.md](docs/mvp-design.md) | 系统设计图、核心模块职责拆解与工程权衡 |
| [docs/dev-log.md](docs/dev-log.md) | 当前主干架构快照、关键决策（ADR）、典型排坑档案、同口径评测总账与迭代交接日志 |
| [AGENTS.md](AGENTS.md) | 跨会话协作红线、代码与测试规范、AST 架构守卫及原子提交/Rebase 流程 |

## License

[MIT](LICENSE)
