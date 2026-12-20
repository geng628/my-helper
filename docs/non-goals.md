# My Helper v2 产品定位与“明确不做”清单

## 产品定位

My Helper v2 是一个**单人自托管、轻量精简**的 Python 3.12+ 本地个人与学习 AI 助手：
- **核心价值**：把长期记忆、复习卡片、待看与值班嘱托存为可读 Markdown，配合多厂商流式模型、只读 Docker 沙箱与低门槛接入（CLI、100% 离线零构建网页端、单人 Telegram），做到“单文件 `compose.yaml` 分钟级启动、数据归自己、数年后仍可读”。
- **边界锚点**：本文档与 [architecture.md](architecture.md)、[ADR 目录](decisions/README.md) 共同构成产品减法守门人，防止项目向重型企业框架膨胀。

## 明确不做（Non-Goals）

| 明确不做 | 原因与替代出路 |
| --- | --- |
| **多租户 SaaS、账号体系与 RBAC 权限矩阵** | 定位单人本地/私服自用；引入多用户租户会让存储隔离、鉴权与安全边界成倍复杂化。多人协作请使用专用团队平台。 |
| **重型第三方运行时框架与外部中间件** | 遵循 [ADR 0003](decisions/0003-single-thread-async-event-driven-architecture.md) 仅按需引入精简成熟异步基座，不预埋无用功能；仍拒 LangChain/LlamaIndex/Redis/PostgreSQL/独立向量库集群，如确需向量检索仅经 `RetrieverProtocol` 外挂插件。 |
| **多 Agent 编排网或双层插队编码代理** | Layer 2 刻意保持单层 ReAct 循环；多 Agent 状态机与长程抢占队列属于 IDE/编码代理赛道，会破坏个人伴读主路径的简洁可控与可预测性。 |
| **内置插件市场、远程热拉代码或 LLM 自改源码** | 严禁运行期动态下载未审代码或允许 LLM 写入 `personal_assistant/` 与 `plugins/`，防止提示词注入升级为供应链/自我污染失控；扩展必须经代码评审显式合入。 |
| **前端构建链与外部 CDN 依赖** | 网页端坚持零构建、零外部 CDN 的原生静态目录（`scripts/web_ui/`：CSS + ES Modules，见 [ADR 0005](decisions/0005-zero-build-modular-web-ui.md)），不引入 npm/React/Vite/Tailwind，降低审计与 XSS 暴露面。 |
| **全通道 IM 大一统网关与托管云同步** | 仅维护本机 CLI、离线 Web、Telegram 与飞书长连接（见 [ADR 0006](decisions/0006-feishu-long-connection-channel.md)）单人守护；数据与 `0600` 密钥留在本地 `data/`，跨机备份由用户自行处理。 |
| **在应用层维护命令白名单替代内核沙箱** | 淘汰脆弱的 `host-readonly` 参数白名单，统一单轨完整沙箱 Shell 并由只读内核 Docker 容器承担真实隔离（见 [ADR 0004](decisions/0004-single-mode-sandbox-shell.md)）。 |

## 需求准入自检

任何新功能或重构提案若落入上表任一栏，或会破坏“精简依赖边界 / 三层单向漏斗 / 单人透明文件”原则，**默认拒绝**；确需突破历史前提时，必须先在 [docs/decisions/](decisions/README.md) 提交新 ADR 写明替代关系与代价并获 Owner 批准。
