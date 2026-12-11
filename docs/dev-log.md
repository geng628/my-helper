# My Helper v2 当前状态卡（原地覆盖，硬上限 <= 6 KB）

> **维护契约**：仅保留当前基线、最新验证数字、近 5 个里程碑与下一步，交付前**原地覆盖更新**（[scripts/check.py](../scripts/check.py) 守卫 `<= 6144` 字节）；旧记录归档至 [docs/archive/](archive/dev-log-history.md)，禁无限追加。

## 一、主干基线与入口索引

- **当前主线**：`#173` 单线程全异步微内核（[ADR 0003](decisions/0003-single-thread-async-event-driven-architecture.md)）+ 单轨完整沙箱 Shell（[ADR 0004](decisions/0004-single-mode-sandbox-shell.md)）+ 回合轨迹与跨通道隔离用量账本（`#192`）+ 透明主动值班工作台（`#195`）+ `#199`–`#203` 稳定性与热重载闭环 + 现代复古档案风 UI（`#209`）+ 跨平台一行安装脚本与文档翻新。
- **核心文档**：[AGENTS.md](../AGENTS.md)（`<= 5 KB`）｜[non-goals.md](non-goals.md)（`<= 3 KB`）｜[architecture.md](architecture.md)（`<= 12 KB`）｜[ADR 目录](decisions/README.md)（[0001](decisions/0001-docker-sandbox-full-shell.md) / [0002](decisions/0002-channel-attachments-and-runtime-introspection.md) / [0003](decisions/0003-single-thread-async-event-driven-architecture.md) / [0004](decisions/0004-single-mode-sandbox-shell.md)）
- **历史归档**：[archive/dev-log-history.md](archive/dev-log-history.md)｜[archive/mvp-design-v1.md](archive/mvp-design-v1.md)｜[archive/dev-log-2026-11.md](archive/dev-log-2026-11.md)

## 二、最新验证与量化基线

| 维度 | 口径与规模 | 实测结果 |
| --- | --- | --- |
| 全量测试与门禁 | `pytest`（含 6 条真 Chrome CDP E2E + 10 条跨平台安装脚本校验）+ `coverage_report.py` + `check.py --static-only` | **`588 passed`**、语句覆盖率 **`92.42%`**、静态门禁 **10/10 全绿**（5 树注释 0 缺失、4 树 0 `type: ignore`、0 断链） |
| 主动值班离线评测 | `evals --mode proactive --offline`（18 题：9 主动召回 + 9 克制与安全） | 总通过率 **`100.0%`**（`18/18`，召回 `100%`、克制与防注入 `100%`） |
| 检索准确率与扩展消融 | 仓内 40 题 / `LoCoMo` 200 题 / `100~5000` 篇高干扰双语（`avg_df~19%`） | 仓内 `fts5` **`95.0%`**（负例 `100%`）；`LoCoMo` **`60.5%`**（Recall **`73.8%`**，MRR `0.690`，单跳/时序均 **`94%`**，较 `linear` **`+32.0pp`**）；5,000 篇 Top-5 **`100%`** vs `10%`（P95 **`450.6ms`**，**1.83×**） |
| 异步微内核工程压测 | 流式/进程组取消 + `1/10/32` 并发 + Linux 只读 Docker 实机 | 流式取消 P95 **`0.37ms`**（0 脏写/0 SSE 泄漏）、进程组 P95 **`0.72ms`**（0 孤儿）；32 并发 **`112.7 turns/s`**（8.06×）、事件循环 P95 **`3.80ms`**、新增线程 **`0`**；实机容器 **`41.0 MiB`**（`4 PIDs`） |
| KV 前缀冻结消融（实模） | `deepseek-chat` 8 轮、23 工具、首轮 `4,895` tok、`tool_calls=0` | 命中率 **`20.2% → 86.5%`**（热轮 T2–T8 **`96.2%`**），断档 `7 → 0`，未命中输入 **-82.8%**，费用 **-72.5%**，均值 TTFT **-108ms** |
| 实模多轮记忆（`v2-neutral`） | 仓内 16 场景 + 公开 `LoCoMo` / `LongMemEval` | `LoCoMo conv-26` `80/100`、`LongMemEval_oracle` `63/70 (90.0%)`；`ca7fbd1` 16 场景严格文件断言 `13/16`（语义 `16/16`，缓存命中 `77.3%`） |

## 三、近 5 个里程碑

1. **跨平台一行启动脚本与 README 全面翻新**：
   - 新增严格 POSIX `install.sh`（macOS / Linux）与纯 ASCII `install.ps1`（防 Windows PowerShell 5.1 无 BOM 解码乱码），自动完成 Docker 检查、保留既有 `compose.yaml`/`.env`（`0600` 权限）、端口冲突避让、等待健康就绪与桌面自动打开浏览器登录（SSH 会话输出转发指引），补齐 10 条确定性测试；
   - 全面精简翻新 [README.md](../README.md)，嵌入亮暗双主题新版界面预览截图并同步最新功能、工具数量与评测基线。
2. **现代复古档案风 Web UI 丝滑度升级与两项值班后端修复（`#209`）**：
   - 落地 6 套档案配色、默认无衬线体、自定义藏书票、`requestAnimationFrame` 流式合批与长会话虚拟化；修复否定语境日志误报红与纯网页端独立保存热重载值班策略。
3. **五项稳定性、安全与热重载修复闭环（`#199`–`#203`）**：补齐思维链签名/密文保真、周期空闲沉淀、全端点隐私脱敏、跨压缩游标分页、模型热切与 `reconfigure_watchman` 热重载。
4. **主动值班闭环与 Web 透明值班工作台（`#195`）**：定时到期嘱托与窄工具、后台三选一着落与脱敏留痕、`proactive` 18 题离线评测（100%）与 `/api/watch*` 工作台。
5. **Web 回合轨迹账本与 FTS5 两层融合检索（`#191`–`#193`）**：SQLite `turn_traces` 跨通道用量账本与 `LoCoMo Search` **`60.5%`**。

## 四、已知边界与下一步

- **边界**：纯词法 BM25 对零词面重合改写与 4+ 跳推理仍有词面天花板（可经 `RetrieverProtocol` 外挂 Hybrid 插件）；`run_command` 绕过 `edit_file` 直写 `data/memory/` 待按需收口；自定义藏书票存浏览器 `localStorage` 不跨设备同步；`install.ps1` 尚需在真实 Windows PowerShell 环境做端到端实机验证。
- **下一步**：长期日常试用收集真实痛点；按需推进会话管理、识图或轻量只读调研能力。
