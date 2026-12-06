# My Helper v2 产品定位与“明确不做”清单

## 产品定位

My Helper v2 是**单人自托管、核心零依赖**（按 [ADR 0003](decisions/0003-curated-runtime-dependencies.md) 仅插件层克制白名单）的轻量 Python 3.12+ 个人助手：
- **核心价值**：把长期记忆、复习卡片、待看清单与值班嘱托保存为透明可读的 Markdown 文件，配合多厂商流式模型、只读 Docker 内核沙箱与低门槛接入（终端 CLI、100% 离线单文件网页端、单人 Telegram 守护），做到“单文件 `compose.yaml` 分钟级启动、数据始终归自己、数年后换工具仍可读”。
- **边界锚点**：本文档与 [architecture.md](architecture.md)、[ADR 目录](decisions/README.md) 共同构成产品减法守门人，防止项目向重型企业框架膨胀。

## 明确不做（Non-Goals）

| 明确不做 | 原因与替代出路 |
| --- | --- |
| **多租户 SaaS、账号体系与 RBAC 权限矩阵** | 定位单人本地/私服自用；引入多用户租户会让存储隔离、鉴权与安全边界成倍复杂化。多人协作请使用专用团队平台。 |
| **重型运行时框架与外部中间件** | 微内核坚持纯标准库，插件仅按 [ADR 0003](decisions/0003-curated-runtime-dependencies.md) 白名单放行轻量文档库（`pypdf`/`python-docx`/`openpyxl`，由 `check.py` 守卫）；禁绑 LangChain/LlamaIndex/重型 MCP SDK/Redis/PostgreSQL/向量库集群。 |
| **多 Agent 编排网或双层插队编码代理** | Layer 2 刻意保持单层 ReAct 循环；多 Agent 状态机与长程抢占队列属于 IDE/编码代理赛道，会破坏个人伴读主路径的简洁可控与可预测性。 |
| **内置插件市场、远程热拉代码或 LLM 自改源码** | 严禁运行期动态下载未审代码或允许 LLM 写入 `personal_assistant/` 与 `plugins/`，防止提示词注入升级为供应链/自我污染失控；扩展必须经代码评审显式合入。 |
| **前端构建链与外部 CDN 依赖** | 网页端坚持零构建、零外部 CDN 的单文件原生 HTML/CSS/JS，不引入 React/Vite/Tailwind 构建体系，降低审计、离线运行与 XSS 暴露面。 |
| **全通道 IM 大一统网关与托管云同步** | 仅维护本机 CLI、离线 Web 与单人 Telegram 双向守护；数据与 `0600` 密钥始终留在本地 `data/` 或 Docker 命名卷，跨机备份由用户自行用文件同步或加密备份解决。 |
| **宿主机默认开放任意 Shell 命令** | 宿主机永远默认 `host-readonly` 只读白名单；需要完整 `bash`/管道/后台任务时，统一使用只读内核 Docker 沙箱（见 [ADR 0001](decisions/0001-docker-sandbox-full-shell.md)）。 |

## 需求准入自检

任何新功能或重构提案若落入上表任一栏，或会破坏“克制白名单与核心纯标准库 / 三层单向漏斗 / 单人透明文件”原则，**默认拒绝**；确需突破历史前提时，必须先在 [docs/decisions/](decisions/README.md) 提交新 ADR 写明替代关系与代价并获 Owner 批准。
