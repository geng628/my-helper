# ADR 0006：零重型 SDK 的原生飞书 WebSocket 长连接通道

- **状态**：已采纳（2026-12-20）
- **局部修订**：局部修订 [non-goals.md](../non-goals.md) 中“仅维护本机 CLI、离线 Web 与单人 Telegram”表述，仍拒多租户 IM 大一统网关与托管云同步

## 背景

在无公网 IP 或跨境代理受限的家庭/内网常驻环境下，Telegram 长轮询依赖稳定海外节点，易因节点超时导致收发中断。飞书开放平台提供无需公网 IP 与 Webhook 的出站 WebSocket 长连接模式（`pbbp2` 二进制帧），在国内网络直连即可稳定收发文本、图片与附件。

## 决策

1. **零新增第三方运行依赖**：不引入 `lark-oapi`、`protobuf` 或 `websockets` 等重型/额外运行包，保持 [pyproject.toml](../../pyproject.toml) 依赖白名单不变。REST 调用复用 `httpx`；RFC 6455 客户端与 `pbbp2` Protobuf 帧编解码用 Python 3.12 标准库纯异步实现。
2. **复用零硬编码 `ChannelAdapter` 契约**：新增 `FeishuChannel`（`channel_id="feishu"`、`chat_prefixes=("feishu:",)`），与 `WebChannel`、`TelegramChannel` 平级注册到 `AssistantRuntime`，核心引擎、定时闹钟与主动值班 0 行改动。
3. **默认故障关闭与凭据隔离**：`data/config/feishu.json` 以 `0600` 权限落盘并纳入 `files_policy.py` 与 `SecretRedactor`；`allowed_open_id` 留空时仅回显引导 ID 且绝不触发 LLM，绑定后严格丢弃一切非授权与非私聊消息。收到长连接事件后立即回 `200` ACK，后台协程异步处理防服务端 3 秒重推。

## 权衡

- **收益**：国内直连免代理、零公网 IP、原生收发预览图与附件、零新增运行依赖。
- **代价**：仅实现自用私聊长连接所需的 `pbbp2` 子集与核心 IM 接口，不支持群聊协作、卡片交互回调或复杂多租户授权；若飞书升级底层帧字段，未知 tag 跳过解码可保前向兼容，但新增控制语义需同步维护 `feishu_ws.py`。
