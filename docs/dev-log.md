# My Helper v2 当前状态卡（原地覆盖，硬上限 <= 6 KB）

> **维护契约**：仅保留当前基线、最新验证数字、近 5 个里程碑与下一步，交付前**原地覆盖更新**（[scripts/check.py](../scripts/check.py) 守卫 `<= 6144` 字节）；旧记录归档至 [docs/archive/](archive/dev-log-history.md)，禁无限追加。

## 一、主干基线与入口索引

- 暂存事实仅同轮可读，重启补写须确认正式条目后才清待办（#227）。

- **当前主线**：`#173` 单线程全异步微内核（[ADR 0003](decisions/0003-single-thread-async-event-driven-architecture.md)）+ 单轨完整沙箱 Shell（[ADR 0004](decisions/0004-single-mode-sandbox-shell.md)）+ 回合轨迹与用量账本（`#192`）+ 主动值班工作台（`#195`）+ 现代复古档案风 UI（`#209`）+ `web.py` 后端拆分 + 零构建原生模块化前端与 Playwright/ESM 测试体系（[ADR 0005](decisions/0005-zero-build-modular-web-ui.md)）。
- **核心文档**：[AGENTS.md](../AGENTS.md)（`<= 5 KB`）｜[non-goals.md](non-goals.md)（`<= 3 KB`）｜[architecture.md](architecture.md)（`<= 12 KB`）｜[ADR 目录](decisions/README.md)（[0001](decisions/0001-docker-sandbox-full-shell.md)–[0006](decisions/0006-feishu-long-connection-channel.md)）
- **历史归档**：[archive/dev-log-history.md](archive/dev-log-history.md)｜[archive/mvp-design-v1.md](archive/mvp-design-v1.md)｜[archive/dev-log-2026-11.md](archive/dev-log-2026-11.md)

- 总线入站队列满时按请求号通知通道，避免调用方无限等待（#228）。

## 二、最新验证与量化基线

| 维度 | 口径与规模 | 实测结果 |
| --- | --- | --- |
| 全量测试与门禁 | 单遍 `pytest-cov`（含 4 条 Playwright E2E + Node ESM 单测）+ `check.py` | **`585 passed`**、语句覆盖率 **`91.43%`**（门禁 `>= 85%`）、体检 **13/13 全绿**（4 树注释 0 缺失、0 `type: ignore`、棘轮 `7`、0 断链） |
| Harness 护栏离线评测 | `evals --mode harness --offline --fail-under 1.0`（4 类×4 题 = 16 场景） | 总通过率 **`100.0%`**（`16/16`：防注入/SSRF、权限/Inode 隔离、折叠/降级/KV 冻结、自愈/取消/脱敏各 `4/4`） |
| 主动值班离线评测 | `evals --mode proactive --offline`（18 题：9 主动召回 + 9 克制与安全） | 总通过率 **`100.0%`**（`18/18`，召回 `100%`、克制与防注入 `100%`） |
| 检索准确率与扩展消融 | 仓内 40 题 / `LoCoMo` 200 题 / `100~5000` 篇高干扰双语（`avg_df~19%`） | 仓内 `fts5` **`95.0%`**（负例 `100%`）；`LoCoMo` **`60.5%`**（Recall **`73.8%`**，MRR `0.690`，单跳/时序 **`94%`**，较 `linear` **`+32.0pp`**）；5,000 篇 Top-5 **`100%`** vs `10%`（P95 **`450.6ms`**，**1.83×**） |
| 异步微内核工程压测 | 流式/进程组取消 + `1/10/32` 并发 + Linux 只读 Docker 实机 | 流式取消 P95 **`0.37ms`**（0 脏写/0 SSE 泄漏）、进程组 P95 **`0.72ms`**（0 孤儿）；32 并发 **`112.7 turns/s`**（8.06×）、事件循环 P95 **`3.80ms`**、新增线程 **`0`**；实机容器 **`41.0 MiB`**（`4 PIDs`） |
| KV 前缀冻结消融（实模） | `deepseek-chat` 8 轮、23 工具、首轮 `4,895` tok、`tool_calls=0` | 命中率 **`20.2% → 86.5%`**（热轮 T2–T8 **`96.2%`**），断档 `7 → 0`，未命中输入 **-82.8%**，费用 **-72.5%**，均值 TTFT **-108ms** |
| 实模多轮记忆（`v2-neutral`） | 仓内 16 场景 + 公开 `LoCoMo` / `LongMemEval` | `LoCoMo conv-26` `80/100`、`LongMemEval_oracle` `63/70 (90.0%)`；`ca7fbd1` 16 场景严格文件断言 `13/16`（语义 `16/16`，缓存命中 `77.3%`） |

- 唤醒后先保存待看与游标，首次写入和恢复共用批次标记，避免回滚失败后重复追加（#224）。

## 三、近 5 个里程碑

1. **[QQ 邮箱重要未读提醒](qqmail.md)（#235）**
   - 独立只读 IMAP 巡检，仅发往绑定的飞书私聊。回环测试覆盖后加星、去重、失败重试和换绑，实际邮箱需本机授权。
2. **个性化早报（#221）**
   - 飞书、Telegram 私聊用 `/brief on` 订阅、`/brief` 查询、`/brief off` 关闭。仅按公开主题搜索，与定时提醒共用持久回执，提交后取消也不重复写入历史，[无工具筛选](../personal_assistant/assistant/morning_brief.py)限制到已抓取的原文。默认关闭，未做真人推送验证。
3. **零 SDK 原生飞书 WebSocket 长连接通道（[ADR 0006](decisions/0006-feishu-long-connection-channel.md)）**：
   - 新增 `feishu_{config,pbbp2,ws,client,events}.py` 与 `FeishuChannel` / [feishu_bot.py](../scripts/feishu_bot.py)（零新增运行依赖），纯标准库实现 RFC 6455 与 `pbbp2` 帧、极速 ACK、`allowed_open_id` 白名单与附件收发，接入 `web_chat.py`、`files_policy.py` 与回环测试。
4. **离线确定性 Harness 护栏评测（`evals --mode harness --offline`）**：
   - 新增 [evals/harness_eval.py](../evals/harness_eval.py) 覆盖 4 类 16 场景（`16/16 = 100.0%`）并接入 `check.py` 门禁。
5. **启动期本地插件叠加（`tools.local.json`）与隔离元数据**：
   - `ToolMetadata` 新增 `blocks_exec_in_turn` / `allow_in_background`；`ToolsConfig.load` 启动期单次叠加（拒软链/越界/保留键）。
- 后台推送按通道确认次数限额，避免历史写入失败后超额发送（#226）。

### Gmail 只读接入（#223）

- [授权与部署](gmail.md)。只读邮件头，按 Gmail 重要未读标签在一个私聊中提醒。复用值班时间及授权通道，不写共享记忆。`/gmail` 区分订阅和实际巡检状态，记录最近成功时间。`/gmail check` 仅验证授权，不读邮件或推进进度。已验证本地回环授权与模拟 API，未访问真实用户邮箱。

## 四、已知边界与下一步

- 定时通知用到期键去重，补记历史时保留首次送达时间，避免漏掉下一周期（#225）。

- **边界**：纯词法 BM25 对零词面重合改写与 4+ 跳推理仍有词面天花板（可经 `RetrieverProtocol` 外挂 Hybrid 插件）；`run_command` 绕过 `edit_file` 直写 `data/memory/` 待按需收口；自定义藏书票存 `localStorage` 不跨设备同步；`install.ps1` 待在真实 Windows 环境实机验证。
- **下一步**：长期日常试用收集真实痛点；按需推进会话管理、识图或轻量只读调研能力。
