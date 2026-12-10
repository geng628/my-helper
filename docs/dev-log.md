# My Helper v2 当前状态卡（原地覆盖，硬上限 <= 6 KB）

> **维护契约**：仅保留当前基线、最新验证数字、近 5 个里程碑与下一步，交付前**原地覆盖更新**（[scripts/check.py](../scripts/check.py) 守卫 `<= 6144` 字节）；旧记录归档至 [docs/archive/](archive/dev-log-history.md)，禁无限追加。

## 一、主干基线与入口索引

- **当前主线**：`#173` 单线程全异步微内核（[ADR 0003](decisions/0003-single-thread-async-event-driven-architecture.md)）+ 单轨完整沙箱 Shell（[ADR 0004](decisions/0004-single-mode-sandbox-shell.md)）+ 回合轨迹与跨通道隔离用量账本（`#192`）+ 透明主动值班工作台（`#195`）+ `#199`–`#203` 思维链保真、空闲沉淀、全端点隐私、历史分页与模型/值班热重载闭环。
- **核心文档**：[AGENTS.md](../AGENTS.md)（`<= 5 KB`）｜[non-goals.md](non-goals.md)（`<= 3 KB`）｜[architecture.md](architecture.md)（`<= 12 KB`）｜[ADR 目录](decisions/README.md)（[0001](decisions/0001-docker-sandbox-full-shell.md) / [0002](decisions/0002-channel-attachments-and-runtime-introspection.md) / [0003](decisions/0003-single-thread-async-event-driven-architecture.md) / [0004](decisions/0004-single-mode-sandbox-shell.md)）
- **历史归档**：[archive/dev-log-history.md](archive/dev-log-history.md)｜[archive/mvp-design-v1.md](archive/mvp-design-v1.md)｜[archive/dev-log-2026-11.md](archive/dev-log-2026-11.md)

## 二、最新验证与量化基线（现代复古档案风前端与值班修复闭环）

| 维度 | 口径与规模 | 实测结果 |
| --- | --- | --- |
| 全量测试与门禁 | `pytest`（含 6 条真 Chrome CDP E2E）+ `coverage_report.py` + `check.py --static-only` | **`578 passed`**、语句覆盖率 **`92.42%`**（`19391/20981`）、静态门禁 **10/10 全绿**（5 树注释 0 缺失、4 树 0 `type: ignore`、0 新增源码抓取） |
| 主动值班离线评测 | `evals --mode proactive --offline`（18 题：9 主动召回 + 9 克制与安全） | 总通过率 **`100.0%`**（`18/18`，召回 `100%`、克制与防注入 `100%`） |
| 检索准确率与扩展消融 | 仓内 40 题 / `LoCoMo` 200 题 / `100~5000` 篇高干扰双语（`avg_df~19%`） | 仓内 `fts5` **`95.0%`**（负例 `100%`）；`LoCoMo` **`60.5%`**（Recall **`73.8%`**，MRR `0.690`，单跳/时序均 **`94%`**，较 `linear` **`+32.0pp`**）；5,000 篇 Top-5 **`100%`** vs `10%`（P95 **`450.6ms`**，**1.83×**） |
| 异步微内核工程压测 | 流式/进程组取消 + `1/10/32` 并发 + Linux 只读 Docker 实机 | 流式取消 P95 **`0.37ms`**（0 脏写/0 SSE 泄漏）、进程组 P95 **`0.72ms`**（0 孤儿）；32 并发 **`112.7 turns/s`**（8.06×）、事件循环 P95 **`3.80ms`**、新增线程 **`0`**；实机容器 **`41.0 MiB`**（`4 PIDs`） |
| KV 前缀冻结消融（实模） | `deepseek-chat` 8 轮、23 工具、首轮 `4,895` tok、`tool_calls=0` | 命中率 **`20.2% → 86.5%`**（热轮 T2–T8 **`96.2%`**），断档 `7 → 0`，未命中输入 **-82.8%**，费用 **-72.5%**，均值 TTFT **-108ms** |
| 实模多轮记忆（`v2-neutral`） | 仓内 16 场景 + 公开 `LoCoMo` / `LongMemEval` | `LoCoMo conv-26` `80/100`、`LongMemEval_oracle` `63/70 (90.0%)`；`ca7fbd1` 16 场景严格文件断言 `13/16`（语义 `16/16`，缓存命中 `77.3%`） |

## 三、近 5 个里程碑

1. **现代复古档案风 Web UI 丝滑度升级与两项值班后端修复**：
   - 落地全套 6 组现代复古档案配色（羊皮纸暖昼/深胡桃暗室等）、默认锐利现代无衬线阅读体、古铜双细线角饰欢迎/登录/前情摘要卡、编号卷宗目录与本地自定义藏书票（`<= 512KB` 离线存储 + 解码校验 + 纯 DOM 渲染）；
   - 实现 SSE 流式 `requestAnimationFrame` 单帧合批与读写分离、长会话增量测量虚拟化（翻页零跳动）、工作台三 Tab 滑动指示底托、顶栏无遮挡安全槽 Toast、`renderOutboundFiles` 纯 `createElementNS` 线性 SVG 与全弹窗零遮挡/移动端 390px 零溢出；
   - 修复 `_classify_watch_log_line` 否定/零计数语境（如「无异常」「0 异常」「未见失败」）误标红告警，并支持纯网页用户（无 Telegram Token、`enabled=False`）独立保存热重载值班策略且重启持久生效。
2. **五项高危稳定性、安全与热重载修复闭环（`#199`–`#203`）**：补齐思维链签名/密文多轮保真、周期空闲沉淀、全端点跨通道隐私脱敏、穿越压缩游标分页、`configure_model` 留空密钥安全复用、网页模型热切菜单与 `reconfigure_watchman` 真热重载。
3. **主动值班闭环与 Web 透明值班工作台（`#195`）**：定时到期嘱托与窄工具、后台三选一着落与脱敏留痕、`proactive` 18 题离线评测（100%）与 `/api/watch*` 工作台。
4. **Web 历史轨迹回放与「用量与轨迹」工作台（`#192`/`#193`）**：SQLite `turn_traces` 同事务落盘、历史单次批量挂接与跨通道隔离用量账本。
5. **零依赖 FTS5 两层融合检索与单线程微内核（`#173`/`#190`/`#191`）**：`LoCoMo Search` **`60.5%`**，收口纯异步事件总线、会话邮箱排程与只读 Docker 沙箱（ADR 0003–0004）。

## 四、已知边界与下一步

- **边界**：纯词法 BM25 对零词面重合改写与 4+ 跳推理仍有词面天花板（可经 `RetrieverProtocol` 外挂 Hybrid 插件）；`run_command` 绕过 `edit_file` 直写 `data/memory/` 待按需收口；自定义藏书票图像存于浏览器本地 `localStorage`，不跨设备同步。
- **下一步**：完成本轮前端与值班修复验收；按需收口 `data/memory/` 写边界并复测 16 场景。
