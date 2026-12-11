# ADR 0002：通道附件收发闭环、单源脱敏运行态自省与防误填配置引导

- **状态**：已采纳（2026-12-06，Issue `#149` / `#151` / `#153`）

## 背景

在零克隆 Docker 单文件部署跑通后，真实新手使用仍面临三类高频断点：
1. **文件进不来、出不去**：用户在网页或 Telegram 传文档/日志/截图给助手分析，或让助手生成报告/图表后回传，缺乏统一、安全且零第三方依赖的附件通道。
2. **助手对自身运行态失明**：用户询问“现在用的是什么模型、处于只读还是沙箱模式、值班是否运行”时，模型只能凭猜测作答；若把易变状态直接拼入系统提示词又会破坏 KV Cache 前缀命中率。
3. **首次配置易误填且依赖第三方 Bot**：新手常把代理 URL 或 Telegram Bot Token 误填进模型 API Key 框，保存前无法试连，获取个人 `chat_id` 还被迫求助第三方查询机器人。

## 决策

1. **工作区隔离的双向附件闭环（[../../personal_assistant/assistant/attachments.py](../../personal_assistant/assistant/attachments.py)）**：
   - 入站（网页 `POST /api/uploads` + 剪贴板粘贴、Telegram `getFile` 有界流式下载）：单文件上限 20 MiB，经 `.tmp-upload-* → fsync → os.replace` 与 `0600` 权限原子落盘至 `data/workspace/uploads/YYYY-MM-DD/`，逐级拒软链，仅在当轮用户消息附注入站路径说明（零改动冻结系统提示词）。
   - 出站（内置工具 `send_file`）：每轮挂载独立 `OutboundFileCollector`（单轮上限 10 个，无人值守后台回合禁用），以 `open_workspace_file` 单源 TOCTOU 防护（`lstat` + `S_ISREG` + `O_NOFOLLOW | O_NONBLOCK` + 受保护 Inode 拦截 `data/config` 等目录的硬链接）交付：Telegram 按媒体类型经纯标准库 multipart `sendPhoto`/`sendDocument` 回传，网页端经 `GET /api/workspace/file` 强制 `Content-Disposition: attachment` + `nosniff` + `CSP: default-src 'none'`（活跃网页类型降级为 `application/octet-stream` 防存储型 XSS）。
2. **静动分离的单源脱敏运行态自省**：
   - 低频身份（激活模型、执行模式、工作区路径）通过 `AssistantApp.runtime_identity()` 随会话系统前缀冻结守护 KV Cache，`reload_llm()` 热切模型时自动重置。
   - 实时动态指标通过 `AssistantApp.runtime_status_snapshot()` 单一真相源供 `/api/status`、Telegram `/status` 与只读工具 `get_runtime_status` 共享，严格剔除 API Key、Bot Token 与代理账密。
3. **防误填预检、非侵入连通测试与官方 `getUpdates` 识别 Chat ID**：
   - 单源 `validate_model_api_key` 在写盘前拦截网址/代理地址、Telegram Token 形态与内部空白；`POST /api/models/test` 构造隔离 `ModelClient`（零写盘、零污染缓存、结构化 `StreamError.status_code`/`error_kind` 分类报错）验证连通。
   - `POST /api/telegram/detect-chat-id` 纯只读调用官方 `getUpdates(timeout=0, limit=20)` 逆序识别最新私聊 `chat_id`（移除对第三方查询机器人的依赖），并在运行中同令牌时安全提示而不打断活跃轮询。

## 权衡与边界

- **收益**：零第三方依赖完成“上传 → 沙箱处理 → 精准编辑 → 文件回传”闭环与傻瓜式防呆配置，全链路可由 [../../tests/test_whole_car_e2e.py](../../tests/test_whole_car_e2e.py) 与 [../../tests/test_telegram_attachments.py](../../tests/test_telegram_attachments.py) 纯离线端到端验真。
- **代价与限制**：当前 Layer 1 模型协议以文本路径/说明消费入站附件，图片像素尚未经多模态 Vision API 直传模型（助手可借沙箱脚本与工具处理图片并回传）；后续可在 Layer 1 按需扩展多模态图像块。
- **相关实现与守卫**：[../../personal_assistant/assistant/attachments.py](../../personal_assistant/assistant/attachments.py)、[../../personal_assistant/assistant/app.py](../../personal_assistant/assistant/app.py)、[../../personal_assistant/assistant/runtime.py](../../personal_assistant/assistant/runtime.py)、[../../personal_assistant/assistant/channels/telegram_config.py](../../personal_assistant/assistant/channels/telegram_config.py)、[../../scripts/web_chat.py](../../scripts/web_chat.py)、[../../tests/test_attachments.py](../../tests/test_attachments.py)、[../../tests/test_runtime_introspection.py](../../tests/test_runtime_introspection.py)、[../../tests/test_whole_car_e2e.py](../../tests/test_whole_car_e2e.py)。
