# My Helper v2

一个**单人自托管、轻量精简**的 Python 3.12+ 本地个人与学习 AI 助手：长期记忆、嘱托清单与待看记录全部以透明可读的 Markdown 文件保存在本地，搭配多厂商流式模型、只读 Docker 内核沙箱、100% 离线零构建原生 Web 工作台与单人 Telegram 双向守护。遵循 [ADR 0003](docs/decisions/0003-single-thread-async-event-driven-architecture.md) 仅按需引入精简异步基座（`httpx`、`aiosqlite`、`starlette`、`uvicorn`），拒绝重型 Agent 框架与外部中间件集群。

![My Helper v2 网页工作台（羊皮纸暖昼主题与主动值班面板）](docs/assets/ui-preview-light.png)

<details>
<summary>展开深色主题与模型快捷切换预览</summary>

![My Helper v2 网页工作台（深胡桃暗室主题与模型快捷切换）](docs/assets/ui-preview-dark.png)

</details>

---

## 快速开始

### 方式一：一行命令启动（Docker，推荐，macOS / Linux / Windows 通用）

先安装并启动 Docker（Windows / macOS 安装 [Docker Desktop](https://docs.docker.com/get-docker/)，Linux 安装 [Docker Engine](https://docs.docker.com/engine/install/)），无需 `git clone`、无需安装 Python，直接运行一行命令即可完成部署、拉取预构建镜像（`linux/amd64` + `linux/arm64`）并打开登录页面：

- **macOS / Linux**：
  ```bash
  curl -fsSL https://raw.githubusercontent.com/geng628/my-helper/main/install.sh | sh
  ```
- **Windows（PowerShell）**：
  ```powershell
  irm https://raw.githubusercontent.com/geng628/my-helper/main/install.ps1 | iex
  ```

脚本会自动完成以下全部流程：
1. 在 `~/my-helper` 准备只读沙箱 [compose.yaml](compose.yaml)（若目录已有配置，默认保留你的本地定制与 `.env`），若本机 `8765` 端口已被占用则自动顺延选择空闲端口并写入 `.env`；
2. 拉取最新镜像、启动容器并等待健康检查通过；
3. 生成 10 分钟一次性登录链接（用后即失效）并在默认浏览器自动打开（远程 SSH 会话自动输出本地端口转发命令）；首次打开在弹窗中选择厂商、粘贴 API Key 并可先点「测试连通」，保存后即可开始对话。

后续**升级版本或重新获取登录链接**，直接再次运行同一条命令即可（自动保留全部记忆、工作区与密钥）。支持通过环境变量 `MY_HELPER_DIR`、`MY_HELPER_PORT`、`MY_HELPER_NO_OPEN=1`、`MY_HELPER_NO_PULL=1` 自定义行为。

<details>
<summary>不想直接运行远程脚本？手动部署与常用 Docker 管理命令</summary>

#### 手动三步启动

1. 下载单文件 [compose.yaml](https://raw.githubusercontent.com/geng628/my-helper/main/compose.yaml) 到空目录：
   ```bash
   # macOS / Linux
   mkdir -p my-helper && cd my-helper
   curl -fsSLO https://raw.githubusercontent.com/geng628/my-helper/main/compose.yaml
   ```
   ```powershell
   # Windows PowerShell
   mkdir my-helper; cd my-helper
   irm https://raw.githubusercontent.com/geng628/my-helper/main/compose.yaml -OutFile compose.yaml
   ```
2. 启动容器并等待就绪，随后获取一次性登录链接：
   ```bash
   docker compose up -d --wait
   docker compose exec my-helper python scripts/web_chat.py --login-url
   ```
3. 在浏览器打开输出的 `http://127.0.0.1:8765/#t=...` 链接，填入任意厂商 API Key 即可开聊。

#### 常用操作

- **升级镜像**：`docker compose pull && docker compose up -d`（自动沿用已有记忆与密钥）。
- **停止 / 启动 / 看日志**：`docker compose stop` / `docker compose up -d` / `docker compose logs --tail=200`。
- **更换本机端口**：在 `compose.yaml` 同目录 `.env` 中写入 `MY_HELPER_PORT=9000`，重新执行 `docker compose up -d`。
- **数据持久化提醒**：长期记忆、工作区与 `0600` 凭据统一保存在命名卷 `data`（`/app/data`）中；普通 `stop` / `down` 不会删数据，**切勿运行 `docker compose down -v`**（`-v` 会永久清空数据卷）。
- **贡献者本地源码构建**：已克隆本仓库时，叠加 [compose.dev.yaml](compose.dev.yaml) 从源码构建并复用全部只读沙箱策略：
  ```bash
  docker compose -f compose.yaml -f compose.dev.yaml up -d --build
  ```

</details>

### 方式二：本机 Python 直接运行（开发与评测）

环境要求：**Python 3.12+** 与 [uv](https://docs.astral.sh/uv/)。

```bash
# 1. 安装运行与开发环境（锁定精简异步基座与测试依赖）
uv sync

# 2. 运行确定性一键体检（快速迭代可加 --quick）
uv run python scripts/check.py --quick
# 或直接运行单测：
uv run pytest -v

# 3. 启动本地网页端（自动生成一次性链接并打开浏览器）
uv run python scripts/web_chat.py --open
# 或使用终端交互向导与命令行对话：
uv run python -m personal_assistant setup && uv run python -m personal_assistant chat
```

---

## 核心能力

- **多厂商流式对话与模型热切换**
  原生支持 OpenAI、DeepSeek（含 Reasoner 思考流）、Anthropic Claude、Google Gemini、通义千问、Kimi、GLM 与 Ollama；完整保真多轮思考签名与加密思维块，支持网页底部胶囊随时热切模型，并可按角色分别指定主对话、`consolidator`（后台整理）与 `watch`（值班巡检）模型槽位。
- **离线现代复古档案风 Web 工作台**
  [scripts/web_ui/](scripts/web_ui/) 为 100% 离线、零构建、零外部 CDN 的原生静态目录前端（`index.html` + 9 个原生 CSS + 18 个严格无环 ES Modules，经受限只读 `/static/*` 安全边界分发，见 [ADR 0005](docs/decisions/0005-zero-build-modular-web-ui.md)）：内置 6 套亮暗档案主题（`paper`/`ochre`/`moss` × 亮暗）与无衬线/衬线阅读字体切换、本地自定义星盘藏书票；通过 `requestAnimationFrame` 流式合批与长会话虚拟化保持 60fps 丝滑渲染；支持跨压缩线历史分页、文件/图片上传与安全附件回传卡片，右侧分栏工作台经 SSE 实时同步 **值班**、**记忆** 与 **用量与轨迹** 三个视图。
- **透明 Markdown 长期记忆与主动值班**
  长期记忆以纯文本存放在 `data/memory/`，随时可用任意编辑器直接查看或修改；空闲时自动沉淀新事实、更新冲突条目并归档过期日程，配合零依赖 SQLite FTS5 双语两层融合检索按需召回。主动值班工作区位于 `data/workspace/watch/`（`WATCH.md` 嘱托、`inbox.md` 待看、`notes.md` 便签、RSS/Atom 订阅与受控脚本探针），默认每日最多主动唤醒 5 次、23:00–08:00 静默时段自动转待看、每日 21:30 自动晚间复盘；纯网页用户无需配置 Telegram 也可独立保存并热重载值班策略。
- **24 个开箱即用工具与 Telegram 双向守护**
  [config/tools.json](config/tools.json) 默认启用 24 个工具与 2 个只读快捷命令，覆盖文件检索与精确局部编辑（`edit_file`）、向用户回传工作区文件（`send_file`）、长期记忆、持久化定时任务、值班管理、单轨沙箱 Shell 与后台长任务（`run_command`/`read_task_output`/`stop_task`）、联网搜索抓取、间隔复习卡片与跨会话历史检索。CLI、Web、Telegram 与飞书长连接（零重型 SDK、免公网 IP，见 [ADR 0006](docs/decisions/0006-feishu-long-connection-channel.md)）运行在同一单线程全异步事件微内核上，支持富文本分块、图片/文档双向收发与跨通道隐私脱敏；Linux 常驻亦提供 [deploy/my-helper-telegram.service](deploy/my-helper-telegram.service) 与 [scripts/feishu_bot.py](scripts/feishu_bot.py)。
- **Gmail 重要未读邮件提醒**
  完成[本机只读授权](docs/gmail.md)后，在已绑定的飞书或 Telegram 私聊里先用 `/gmail check` 验证授权，发送 `/gmail on` 开启订阅。`/gmail` 可查看巡检状态和最近成功时间，通过 `/gmail list` 查看发件人和主题，`/gmail off` 停用。邮件不进入模型，默认关闭。
- **默认开启的纵深安全与只读 Docker 沙箱**
  应用层文件写入严格限定在 `data/workspace/` 且改前自动备份；联网工具通过 DNS Pinning 防 SSRF 并在同轮联网后锁死全局规则写入；密钥以 `0600` 存放在 `data/config/` 并屏蔽于沙箱与 Git；网页端采用一次性 SHA-256 登录票据与 `HttpOnly; SameSite=Lax` Cookie 会话；[Dockerfile](Dockerfile) 与 [compose.yaml](compose.yaml) 默认落实非 root、`read_only: true`、`cap_drop: [ALL]`、`noexec /tmp` 与仅监听 `127.0.0.1` 的只读内核硬隔离（见 [ADR 0004](docs/decisions/0004-single-mode-sandbox-shell.md)）。

---

## 记忆更正与恢复

后台整理按条目 ID、版本和原行核对更新目标。连续三次无效的提案会保留在[本机待核对清单](docs/memory-reliability.md)，可用 `uv run python -m personal_assistant memory-review` 查看。

## QQ 邮箱重要未读提醒

[一次性设置与停用](docs/qqmail.md)。通过独立的只读 IMAP 巡检，将新到的未读星标邮件和主题匹配的未读邮件合并提醒到绑定的飞书私聊，默认关闭。

## 在飞书或 Telegram 订阅个性化早报

在已绑定的机器人私聊里发送 `/brief on`，默认每天北京时间 08:30 关注 AI Agent、开源项目和 Rust。早报默认关闭，两个会话各自订阅。需要已配置模型、允许后台使用 `web_search` 和 `fetch_webpage`，并保持机器人服务运行。独立机器人脚本和 Docker 默认启动调度器，本机网页托管机器人时加 `--enable-proactive`。

| 发给机器人 | 效果 |
| --- | --- |
| `/brief on 09:10 Rust,操作系统,AI Agent` | 设置北京时间和 1–3 个公开主题，每个不超过 60 字 |
| `/brief on 08:45` | 只改时间，可选 08:00–11:59 |
| `/brief on 编译器,开源硬件` | 只改主题，重复设置不会新增任务 |
| `/brief` | 查看下次执行时间、主题和最近的失败提示 |
| `/brief off` | 关闭当前会话早报 |

搜索服务会收到**订阅关键词和日期**，请勿填写隐私信息。每轮最多搜索三个主题、抓取六个页面，默认模型会收到有限的网页摘录、记忆索引和本会话近期对话，用于挑选相关内容，可能产生搜索与模型费用。模型无法调用工具。早报每天最多一条，包含最多三项进展、推荐理由和原文链接。

只推送日期能在摘录中找到的近期内容，近七天按当前会话最近 200 条主动消息中的链接去重。日期匹配不能证明文章发布时间或摘要准确，请以原文为准。无合适内容或已过中午就跳过。搜索或抓取全部失败时可用 `/brief` 查看错误，检查部署环境能否正常解析、访问公开站点。

## 模型配置与常用命令

### 快速配置 `config/models.dsl`

除网页首次引导弹窗与交互向导 `setup` 外，也可复制 [config/models.example.dsl](config/models.example.dsl) 为 `config/models.dsl` 编辑：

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
# 一键全量确定性体检（单遍 pytest-cov >=85% + 离线检索 >=90% + Harness 护栏 100% + 静态/配置/断链/安全门禁）
uv run python scripts/check.py

# 零配置离线 ReAct 演示（无需 API Key）
uv run python scripts/demo.py --show-messages

# 语句覆盖率检查（CI 强制 >= 85% 门禁）
uv run python scripts/coverage_report.py --fail-under 85

# 离线检索基准（零 API 调用，支持 --fail-under 门禁）
uv run python -m evals --mode search --retriever fts5_bm25 --fail-under 0.90

# 主动值班行为离线评测（18 题：9 主动召回 + 9 克制与防注入，零 API 调用）
uv run python -m evals --mode proactive --offline

# Harness 护栏与上下文韧性离线评测（4 大类 × 4 题 = 16 场景，零 API 调用）
uv run python -m evals --mode harness --offline --fail-under 1.0

# 系统工程与检索扩展量化压测（加 --live-kv-ablation 同步跑实模 KV 前缀冻结消融）
uv run python -m evals --mode bench --output /tmp/bench-report.json
uv run python -m evals --mode bench --live-kv-ablation --kv-turns 8 --output /tmp/bench-kv.json

# 下载公开评测集（存入 gitignore 的 evals/public/）并运行检索或实模评测
uv run python -m evals --mode download --dataset all --longmemeval-limit 70 --locomo-memory-limit 100 --locomo-max-convs 1
uv run python -m evals --mode search --data-dir evals/public/locomo_search_data --cases evals/public/locomo_search_cases.jsonl
uv run python -m evals --mode memory --model deepseek --workers 3 --output /tmp/eval-memory.json
```

---

## 测试基线与评测结果

- **当前质量基线**：确定性单测全套 **`585 passed`**（含 6 场全链路整车黑盒联合测试、4 条 Playwright 真实浏览器端到端旅程、10 条跨平台一键安装脚本行为校验、7 项系统压测回归、Telegram HTML/UTF-16 模糊分块、`/static/*` 安全边界回归与 Node 原生 ESM 前端单测），单遍 `pytest-cov` 语句覆盖率 **`91.43%`**（CI 门禁 `>= 85%`），4 生产树中文注释与 `0 # type: ignore`，离线检索 `fts5_bm25` 回归 **`38/40 (95.0%)`**，主动值班离线评测 **`18/18 (100.0%)`**，Harness 护栏与上下文韧性离线评测 **`16/16 (100.0%)`**，由 [scripts/check.py](scripts/check.py) 与 GitHub Actions Linux CI 全量同步守卫。
- **评测方法与局限说明**（当前基线见 [docs/dev-log.md](docs/dev-log.md)，历史明细见 [docs/archive/dev-log-history.md](docs/archive/dev-log-history.md)）：
  1. [evals/sample_cases.jsonl](evals/sample_cases.jsonl)（40 题）与 [evals/memory_scenarios.jsonl](evals/memory_scenarios.jsonl)（16 场景）为**仓库内开发回归集**，外部泛化请重点参考公开集。
  2. `LongMemEval_oracle` 为仅含证据会话的官方 Oracle 子集分层抽样（`70/500`，每类 10 题），衡量多轮提炼、更新与时序问答准确率，**非全库噪声检索召回率**。
  3. `LoCoMo Memory`（100 题）出自单段 19 会话长对话 `conv-26`（沉淀一次后逐题隔离提问）；跨对话检索由 `LoCoMo Search`（200 题 / 272 篇）单独评估。
  4. 实模评分统一采用零测试集实体的中立提示词 `v2-neutral`（`prompt_sha256 = "08e7c0adcb56"`），并标注 `self_judged`。

### 记忆、检索与主动行为基准

| 基准集 | 规模与性质 | 最新基线 | 说明与局限 |
| --- | --- | --- | --- |
| [evals/sample_cases.jsonl](evals/sample_cases.jsonl) | 仓内离线检索（40 题） | `fts5_bm25` **`38/40`（`95.0%`）**，MRR `0.931` | `linear` 基线 `32/40`（`80.0%`）；负例干净度 `100%` |
| `evals --mode proactive --offline` | 主动值班离线评测（18 题） | **`18/18`（`100.0%`）** | 9 题主动召回 `100%` + 9 题静默克制与防注入 `100%` |
| `evals --mode harness --offline` | Harness 护栏与上下文韧性（16 场景） | **`16/16`（`100.0%`）** | 4 类×4 题：提示词注入/SSRF、权限与 Inode 隔离、上下文折叠/降级与 KV 冻结、错误自愈与取消脱敏 |
| `LoCoMo Search`（ACL 2024） | 公开多对话检索（200 题 / 272 篇） | `fts5_bm25` **`121/200`（`60.5%`）**，Recall **`73.8%`**，MRR `0.690` | 经文档级+行级两层融合与单文件多段合并从 `52.5%` 提升 **+8.0 pp**（较 `linear` `28.5%` **+32.0 pp**）；`single-hop` / `temporal` 均达 **`94%`**，零词面重合多跳仍受词法上限约束 |
| [evals/memory_scenarios.jsonl](evals/memory_scenarios.jsonl) | 仓内实模记忆（16 场景，`v2-neutral`） | 历史 `1b421d2` **`15/16`（`93.8%`）**；最新 `ca7fbd1` 严格文件断言 **`13/16`（`81.3%`）** | `ca7fbd1` 16/16 语义答对、142 次调用服务端缓存命中 `77.3%`（前缀复用 `93.4%`）；其中 2 例因 [ADR 0004](docs/decisions/0004-single-mode-sandbox-shell.md) 放开完整 Bash 后模型绕过 `edit_file` 直写 `projects.md` 保留旧串所致 |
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
├── install.sh / install.ps1   # macOS / Linux / Windows 一行命令安装、升级与自动登录脚本
├── Dockerfile / compose.yaml / compose.dev.yaml  # 只读内核沙箱镜像、单文件部署与本地源码叠加配置
├── config/                    # tools.json 白名单/安全配置、models.example.dsl 示例
├── personal_assistant/        # 核心包（精简异步基座 + 三层漏斗）
│   ├── shared/                # 共享零向上依赖底座（primitives / output_truncation / files_policy / text_search / net_http）
│   ├── ai/                    # Layer 1：统一流式协议、注册表、四大原生厂商翻译器与 KV Cache 观测
│   ├── agent/                 # Layer 2：单层 ReAct 循环、工具流水线与插件主板
│   └── assistant/             # Layer 3：单线程事件总线/通道注册表/会话邮箱/AssistantRuntime、Markdown 记忆、aiosqlite 双游标与回合轨迹、Web/Telegram/CLI 通道、定时与值班服务
├── plugins/                   # 可插拔工具（plugins/tools/*.py）、FTS5 检索、DSL 编译与遥测插件
├── scripts/                   # 一键体检（check.py）、离线演示（demo.py）、零构建网页端（web_chat.py / web_ui/）、Telegram 守护（telegram_bot.py）与覆盖率脚本
├── deploy/                    # Linux systemd 托管服务模板（my-helper-telegram.service）
├── evals/                     # 顶层离线与实模评测套件（search / agent / memory / proactive / harness / bench / download）
├── tests/                     # 确定性单测、离线端到端用户旅程、Playwright 真实浏览器 E2E、Node 原生 ESM 单测、安装脚本校验与架构守卫
├── docs/
│   ├── non-goals.md           # 产品定位与“明确不做”清单（防止演进失控膨胀）
│   ├── decisions/             # 轻量架构决策记录（ADR 0001–0005）
│   ├── architecture.md        # 精简架构总览（<= 12 KB）
│   ├── assets/                # 界面预览截图与量化消融 SVG 图表
│   ├── archive/               # 历史归档
│   └── dev-log.md             # 原地覆盖当前状态卡（<= 6 KB）
├── AGENTS.md                  # 协作规范、TDD 与原子提交/Rebase 研发流程
└── pyproject.toml
```

---

## 延伸文档

| 文档 | 内容说明 |
| --- | --- |
| [docs/non-goals.md](docs/non-goals.md) | 产品定位与“明确不做（Non-Goals）”清单，守住精简依赖边界、单人自托管与极简单层内核 |
| [docs/decisions/](docs/decisions/README.md) | 轻量架构决策目录（ADR）：单轨沙箱完整 Shell、通道附件收发闭环、单线程全异步事件驱动架构与零构建原生模块化前端 |
| [docs/architecture.md](docs/architecture.md) | 精简架构总览（`<= 12 KB`）：共享底座与三层漏斗依赖图、五大插件插槽、KV Cache/读写解耦与纵深安全不变量 |
| [docs/dev-log.md](docs/dev-log.md) | 原地覆盖更新的当前状态卡（`<= 6 KB`：主干基线、最新验证与评测指标、近期里程碑与下一步） |
| [docs/archive/dev-log-history.md](docs/archive/dev-log-history.md) | 历史全量演进归档（截至 `#157` 的架构快照、排坑档案与评测总账；早期初稿归档见 [mvp-design-v1.md](docs/archive/mvp-design-v1.md)） |
| [AGENTS.md](AGENTS.md) | 跨会话协作红线、代码与测试规范、AST 架构守卫及原子提交/Rebase 流程 |

## License

[MIT](LICENSE)
