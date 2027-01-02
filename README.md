# My Helper v2

**一个自己部署、自己管理记忆的个人 AI 助手。** 在网页里整理资料，在飞书或 Telegram 私聊里收早报、查任务，也可以从终端检索过去的笔记。对话历史保存在 SQLite 里，长期记忆是你能直接阅读的 Markdown 文件。

[快速开始](#快速开始) · [使用场景](#使用场景) · [系统架构](#系统架构) · [隐私与安全](#隐私与安全) · [测试与评测](#测试与评测) · [MIT](LICENSE)

![网页工作台，左侧为会话列表，中间展示文件回传与工具轨迹，右侧是主动值班面板](docs/assets/ui-preview-light.png)

<details>
<summary>查看深色主题和模型切换</summary>

![深色主题下的模型选择菜单及用量面板](docs/assets/ui-preview-dark.png)

两张图展示的是示例会话。可用工具、模型和巡检频率取决于配置。

</details>

## 快速开始

### 用 Docker 启动

先安装并启动 [Docker](https://docs.docker.com/get-started/get-docker/)。安装脚本会在 `~/my-helper` 准备 Compose 配置，拉取预构建镜像并启动服务。可先查看 [Shell 安装脚本](install.sh) 或 [PowerShell 安装脚本](install.ps1)。

**macOS / Linux**

```bash
curl -fsSL https://raw.githubusercontent.com/geng628/my-helper/main/install.sh | sh
```

**Windows PowerShell**

```powershell
irm https://raw.githubusercontent.com/geng628/my-helper/main/install.ps1 | iex
```

1. 打开脚本给出的**一次性登录链接**，默认 10 分钟内有效。端口默认是 `8765`，首次安装若端口被占用，以脚本输出为准。
2. 在网页的模型设置中选服务商、填入自己的密钥并保存。使用远程模型或联网工具可能产生费用。
3. 试着说「请记住，我喜欢先看结论，再看细节」，然后在右侧的记忆面板检查记录。用量面板可以查看这轮调用了哪些工具、用了多少 Token。

<details>
<summary>手动安装、重新登录、升级与数据保留</summary>

在空目录中下载 [compose.yaml](compose.yaml)。macOS / Linux 使用下面的命令。

```bash
curl -fsSLO https://raw.githubusercontent.com/geng628/my-helper/main/compose.yaml
```

Windows PowerShell 使用下面的命令。

```powershell
irm https://raw.githubusercontent.com/geng628/my-helper/main/compose.yaml -OutFile compose.yaml
```

在同一目录启动服务并签发登录链接。以后只需重新登录时，执行第二条即可。

```bash
docker compose up -d --wait
docker compose exec my-helper python scripts/web_chat.py --login-url
```

| 操作 | 在 Compose 项目目录执行 |
| --- | --- |
| 查看状态 | `docker compose ps` |
| 停止 / 恢复 | `docker compose stop` / `docker compose start` |
| 升级 | `docker compose pull` 后执行 `docker compose up -d --wait` |
| 更换端口 | 在 `.env` 设置 `MY_HELPER_PORT=9000`，再执行 `docker compose up -d` |

再次运行安装脚本也可以升级。脚本支持 `MY_HELPER_DIR`、`MY_HELPER_PORT`、`MY_HELPER_NO_OPEN=1` 和 `MY_HELPER_NO_PULL=1`。

默认 Compose 把命名卷 `data` 挂到 `/app/data`。**`docker compose down -v` 会删除命名卷**，其中可能包含唯一的对话、记忆和授权记录。迁移前请先备份。自定义挂载以自己的 Compose 配置为准。

</details>

### 从源码运行

需要 Python 3.12+ 和 [uv](https://docs.astral.sh/uv/)。以下命令在仓库根目录运行。只想看工具如何工作，可以先运行离线演示，无需模型密钥。

```bash
uv sync --frozen
uv run python scripts/demo.py --show-messages
```

要使用网页工作台，运行下面的命令。

```bash
uv run python scripts/web_chat.py --require-auth --open
```

也可以在终端配置模型并开始对话。

```bash
uv run python -m personal_assistant setup
uv run python -m personal_assistant chat
```

源码运行直接使用宿主机环境。需要容器隔离时，请使用上面的 Docker 方式。

## 使用场景

| 想做的事 | 可以这样试 | 在哪里核对 |
| --- | --- | --- |
| 接着上次的讨论 | 「查一下之前讨论的发布步骤，列出还没做的事。」 | 工具轨迹中的笔记检索和历史回查 |
| 处理文件 | 「把我上传的两份记录整理成一份 Markdown 清单，发回文件。」 | 对话中的附件和工作区 |
| 定时提醒 | 「明天上午九点提醒我复查发布清单。」 | 已绑定机器人私聊中的 `/jobs` |
| 跟踪公开信息 | 在私聊发送 `/brief on 09:10 Rust,开源工具` | `/brief` 查看订阅状态与下次执行时间 |
| 复习资料 | 「把这段笔记整理成复习卡片，再列出今天到期的卡片。」 | 学习卡片工具的执行结果 |

### 通道与模型

- **Web** 支持流式对话、附件、模型切换和用量追踪。网页静态资源随项目提供，无需前端构建或外部 CDN。
- **飞书与 Telegram** 支持单人私聊。飞书使用出站 WebSocket 长连接，Telegram 使用长轮询。配置和绑定方式见[飞书通道设计](docs/decisions/0006-feishu-long-connection-channel.md)、[飞书入口](scripts/feishu_bot.py)与 [Telegram 入口](scripts/telegram_bot.py)。
- **CLI** 支持 `/search 关键词` 本地搜索。CLI 和两种私聊均支持 `/status`、`/memory`、`/new` 和 `/refresh`。其中 `/new` 开启新对话，旧记录仍可检索。

支持 OpenAI、DeepSeek、Claude、Gemini、通义千问、Kimi、GLM 和 Ollama 等。可通过网页或终端向导配置，也可参考 [模型配置示例](config/models.example.dsl) 编辑本地 `config/models.dsl`。主对话、后台整理（`consolidator`）和值班判断（`watch`）可分别指定模型。私聊里发 `/model` 查看已配置的模型。

### 主动值班与通知

Docker 默认启用调度和主动值班。源码运行网页端时，若要同时托管已配置的机器人和后台任务，用下面的命令替代普通网页启动命令。避免多个实例共用同一数据目录。

```bash
uv run python scripts/web_chat.py --require-auth --enable-proactive --open
```

值班面板可以管理嘱托、待看事项和 RSS/Atom 订阅。默认按北京时间运行，每日最多主动唤醒 5 次，23:00–08:00 为静默时段，晚间复盘默认为 21:30。

| 订阅 | 接收位置 | 开启和停用 |
| --- | --- | --- |
| 个性化早报 | 飞书或 Telegram，各自订阅 | `/brief on` 开启，`/brief off` 关闭 |
| Gmail 重要未读 | 一个已绑定的飞书或 Telegram 私聊 | 完成[只读授权](docs/gmail.md)，依次发送 `/gmail check` 和 `/gmail on`，用 `/gmail off` 停用 |
| QQ 邮箱重要未读 | 已绑定的飞书私聊 | 按[独立巡检指南](docs/qqmail.md)完成 `setup` 和 `check`，由定时器串行执行 `poll`，停用时先停定时器 |

这三项默认关闭。Gmail 自动提醒新到收件箱的未读重要邮件，旧信可用 `/gmail list` 手动查看。QQ 邮箱筛选仍未读且已加星或主题匹配关键词的新邮件，`poll` 每次只检查一轮。

<details>
<summary>调整早报时间和主题，了解筛选条件</summary>

首次发送 `/brief on` 默认每天 08:30 关注 AI Agent、开源项目和 Rust。时间可设在 08:00–11:59，最多三个公开主题，每个不超过 60 字。

| 私聊命令 | 效果 |
| --- | --- |
| `/brief on 08:45` | 只改时间，保留主题 |
| `/brief on 编译器,开源硬件` | 只改主题，保留时间 |
| `/brief` | 查看订阅和最近的失败提示 |

早报需要可用的模型、`web_search` 和 `fetch_webpage`。搜索服务会收到主题和日期，请勿填写私人信息。模型根据网页摘录、记忆索引和近期对话筛选最多三条进展。程序检查摘录中的日期并按近期链接去重，没有合适内容时可以不发。请打开原文核实发布时间和内容。

</details>

## 系统架构

前台按会话排队，后台按事件和计划运行。下图展示主要处理路径，固定提醒和邮箱巡检无需经过模型推理。虚线表示工具可按需查回的资料。

```mermaid
flowchart TB
    Input["Web · CLI · 飞书 · Telegram"] -->|事件分发| Inbox["会话队列与前台回合"]
    Timer["定时调度 · 主动值班"] --> Back["受限后台回合"]
    Inbox --> Agent["ReAct 执行循环"]
    Back --> Agent
    Agent --> AI["模型适配与流式响应"]
    Agent --> Tools["工具与检索插件"]
    Inbox -->|对话落库| DB[("SQLite 历史记录")]
    DB -->|读路径| Summary["生成前情摘要"]
    DB -->|写路径| Save["整理长期记忆"]
    Save --> Notes["Markdown 记忆库"]
    DB -.->|回查原文| Tools
    Notes -.->|检索笔记| Tools
    classDef entry fill:#e7f0fa,stroke:#466b90,color:#142e49
    classDef store fill:#e3f3ec,stroke:#377459,color:#153e31
    class Input,Timer entry
    class DB,Notes store
```

- **消息调度**采用生产者与消费者模式。通道将消息交给 `AssistantRuntime`，事件总线分发消息，`SessionMailbox` 为每个会话维护先进先出队列并按需启动消费者协程。同一会话顺序处理，不同会话可以并发。默认最多排队 64 条，空闲 5 分钟后消费者退出。主事件循环负责调度，数据库和部分检索操作由辅助线程处理。
- [默认配置](config/tools.json)启用 **24 个工具和 2 个只读快捷命令**。前后台回合在检查累计 Token 预算时，缓存命中输入按 0.1 倍向上取整，其他输入和输出按原量计入。用量记录和压缩器的上下文峰值仍按原量计算。该权重用于回合保护，不能用来估算实际账单。
- 前台读取近期会话、前情摘要、规则和 `MEMORY.md` 索引，按需用 FTS5/BM25 查主题笔记或回看聊天原文。后台用**两个独立游标**分别记录摘要压缩和长期记忆整理的进度，压缩过的消息仍可用于整理。过期或被替换的旧条目可进入归档。

实现细节见[架构总览](docs/architecture.md)、[会话队列](personal_assistant/assistant/mailbox.py)、[回合预算](personal_assistant/assistant/turn_guard.py)和[架构决策 0001–0006](docs/decisions/README.md)。

## 隐私与安全

| 数据 | 默认位置 | 需要注意 |
| --- | --- | --- |
| 聊天原文与用量 | `data/state/` | 历史消息可能作为上下文发送给已配置的模型 |
| 长期记忆与规则 | `data/memory/` | 可直接查看 Markdown，归档仍可能保留旧值 |
| 工作文件 | `data/workspace/` | 写入前检查路径，修改已有文件时保留备份 |
| 网页端配置与授权 | `data/config/` | 切勿分享密钥、授权文件、登录链接或原始日志 |

使用远程模型时，参与推理的上下文会离开本机。邮件提醒将发件人、主题等必要信息发送给绑定的聊天服务，不把邮件内容交给模型。请勿把配置、原始对话或逐题报告提交到 Git。

默认 [Compose](compose.yaml) 只监听本机回环地址，容器以非 root 身份运行，根文件系统只读。应用数据卷允许写入。详见[沙箱设计](docs/decisions/0004-single-mode-sandbox-shell.md)和[系统边界](docs/non-goals.md)。

## 测试与评测

[主干 CI](https://github.com/geng628/my-helper/actions/workflows/test.yml?query=branch%3Amain) 会运行测试、覆盖率检查、离线检索和容器验证。下表为 [`b56b6f8` 的基线](https://github.com/geng628/my-helper/commit/b56b6f8136a41667606f35135c39dbe9688edb12)。

| 检查项 | 结果 |
| --- | --- |
| [GitHub Actions](https://github.com/geng628/my-helper/actions/runs/53110044476) | 736 项通过，1 项可选词干测试跳过，语句覆盖率 91.55% |
| [本地完整环境](docs/dev-log.md) | 737 项通过，含可选词干测试，语句覆盖率 91.54% |
| 仓内检索 | FTS5 命中 38/40，门槛 90% |
| 离线行为 | 工具与上下文护栏 16/16，主动值班 18/18 |

安装依赖后，以下命令无需模型密钥。

```bash
uv run python scripts/check.py
uv run python -m evals --mode search --offline --retriever fts5_bm25 --fail-under 0.90
uv run python -m evals --mode harness --offline --fail-under 1.0
uv run python -m evals --mode proactive --offline
```

已有报告可用 `rescore` 离线重评，`holdout` 从本地数据生成留出集，`regression` 比较同题报告。LongMemEval 按题型应用 `lme-qa-v1` 规则，检索行为与回答质量分开报告。命令、判分边界和可能产生费用的实模测试见[评测指南与历史结果](docs/benchmarks.md)和[离线重评说明](docs/offline-rescore.md)。

## 开发与贡献

| 目录 | 用途 |
| --- | --- |
| [personal_assistant/](personal_assistant/) | 模型协议与提供方、Agent 执行循环、个人助手与通道 |
| [plugins/](plugins/) · [config/](config/) | 工具、检索、模型配置解析与遥测 |
| [scripts/](scripts/) · [deploy/](deploy/) | Web 工作台、机器人入口、授权脚本与服务模板 |
| [evals/](evals/) · [tests/](tests/) | 评测命令、公开数据适配器与回归测试 |

开发时可用 `uv run python scripts/check.py --quick` 快速检查。若要在容器内验证本地源码，在仓库根目录运行 `docker compose -f compose.yaml -f compose.dev.yaml up -d --build`。

提交前请阅读[协作约定](AGENTS.md)，先建 Issue，再从主干开分支。通过完整检查后提交 PR，说明验证范围和已知限制。[当前状态](docs/dev-log.md)和[演进记录](docs/archive/dev-log-history.md)可帮助定位历史决策。

## 许可证

[MIT](LICENSE)
