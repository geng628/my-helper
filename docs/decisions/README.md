# 架构决策记录（ADR）

本目录沉淀影响系统安全边界、执行模型或跨层契约的关键架构决策。每篇 ADR 保持一页内说清**背景、决策、权衡与受影响边界**；涉及以下决策相关的重构或功能演进前，请先核对对应记录是否仍然生效或需要新 ADR 替代。

| 编号 | 决策主题 | 状态 | 替代关系 |
| --- | --- | --- | --- |
| [0001](0001-docker-sandbox-full-shell.md) | 宿主机保持只读白名单，Docker 只读沙箱启用完整 Shell 与精准编辑 | 已部分替代（见 0004） | 在容器沙箱内替代“全环境只读 Shell 白名单”前提（双模部分已由 0004 替代） |
| [0002](0002-channel-attachments-and-runtime-introspection.md) | 通道附件收发闭环、单源脱敏运行态自省与防误填配置引导 | 已采纳 | — |
| [0003](0003-single-thread-async-event-driven-architecture.md) | 单线程全异步事件驱动架构与精简成熟异步依赖策略 | 已采纳 | 替代“全栈严守零第三方运行依赖”与“多线程阻塞 I/O + 通道路由硬编码”前提 |
| [0004](0004-single-mode-sandbox-shell.md) | 单轨完整沙箱 Shell（淘汰宿主机只读命令白名单与双模开关） | 已采纳 | 替代 [0001](0001-docker-sandbox-full-shell.md) 中的 `host-readonly` 双模分流与 `MY_HELPER_SANDBOX_SHELL` 开关 |
| [0005](0005-zero-build-modular-web-ui.md) | 零构建原生静态目录前端（演进自单文件 HTML） | 已采纳 | 局部修订 [non-goals.md](../non-goals.md) 中“单文件”措辞，坚守零构建/零 CDN/零新增运行期依赖边界 |
| [0006](0006-feishu-long-connection-channel.md) | 零重型 SDK 的原生飞书 WebSocket 长连接通道 | 已采纳 | 局部修订 [non-goals.md](../non-goals.md) 通道范围，保持零新增依赖与单人自托管边界 |

## 编写约定

1. 仅记录会改变核心不变量、安全边界或跨模块协议的决策（小修小补记入 [../dev-log.md](../dev-log.md) 即可）。
2. 新建决策按四位序号递增命名（如 `0003-short-slug.md`），并在上表登记。
3. 若后续决策推翻旧前提，必须在新 ADR 顶部显式标注 `替代：NNNN`，并在旧 ADR 注明新状态，避免 `AGENTS.md` 或代码注释出现自相矛盾的旧约束。
