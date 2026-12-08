# My Helper v2 当前状态卡（原地覆盖，硬上限 <= 6 KB）

> **维护契约**：仅保留当前基线、最新验证数字、近 5 个里程碑与下一步，交付前**原地覆盖更新**（[scripts/check.py](../scripts/check.py) 守卫 `<= 6144` 字节）；旧记录归档至 [docs/archive/](archive/dev-log-history.md)，禁无限追加。

## 一、主干基线与入口索引

- **当前主线**：`#173` 单线程全异步微内核（[ADR 0003](decisions/0003-single-thread-async-event-driven-architecture.md)）+ 单轨完整沙箱 Shell（[ADR 0004](decisions/0004-single-mode-sandbox-shell.md)）+ Telegram 真 `/new` 翻页、HTML 富文本排版与单轮 Token/缓存脚注 + 一键可复现系统量化基准（`evals/system_bench.py`）。
- **核心文档**：[AGENTS.md](../AGENTS.md)（`<= 5 KB`）｜[non-goals.md](non-goals.md)（`<= 3 KB`）｜[architecture.md](architecture.md)（`<= 12 KB`）｜[ADR 目录](decisions/README.md)（[0001](decisions/0001-docker-sandbox-full-shell.md) / [0002](decisions/0002-channel-attachments-and-runtime-introspection.md) / [0003](decisions/0003-single-thread-async-event-driven-architecture.md) / [0004](decisions/0004-single-mode-sandbox-shell.md)）
- **历史归档**：[archive/dev-log-history.md](archive/dev-log-history.md)（截至 `#157` 全量详录与评测总账）｜[archive/mvp-design-v1.md](archive/mvp-design-v1.md)｜[archive/dev-log-2026-11.md](archive/dev-log-2026-11.md)

## 二、最新验证与量化基线（`ca7fbd1`）

| 维度 | 口径与规模 | 实测结果 |
| --- | --- | --- |
| 一键体检 `scripts/check.py` | 13 项全量门禁 | **13/13 全绿**：`508 passed`（含整车 6 场景 + 真 Chrome CDP E2E）、覆盖率 **`92.04%`**、5 树注释 0 缺失、4 树 0 `type: ignore` |
| 检索准确率与扩展消融 | 仓内 40 题 / `LoCoMo` 200 题 / `100~5000` 篇高干扰双语（`avg_df~19%`） | 仓内 `fts5` **`95.0%`** vs `linear` `80.0%`；`LoCoMo` **`52.5%`**（Recall `68.5%`）vs `28.5%`（**+24.0 pp**）；5,000 篇 Top-5 命中 **`100%`** vs `10%`（P95 `675ms` vs `865ms`，含安全 `O(N) stat`） |
| 异步微内核工程压测 | 流式/进程组取消 + `1/10/32` 并发 + Linux 只读 Docker 实机 | 流式取消 P95 **`0.37ms`**（0 脏写/0 SSE 泄漏）、进程组 P95 **`0.72ms`**（0 孤儿）；32 并发 **`112.7 turns/s`**（8.06×）、事件循环 P95 **`3.80ms`**、并发新增线程 **`0`**；实机容器常驻 **`41.0 MiB`**（`4 PIDs`） |
| KV 前缀冻结消融（实模） | `deepseek-chat` 8 轮、23 工具、首轮 `4,895` tok、`tool_calls=0` | 命中率 **`20.2% → 86.5%`**（热轮 T2–T8 **`96.2%`**），断档 `7 → 0`，未命中输入 **-82.8%**，估算费用 **-72.5%**，均值 TTFT **-108ms** |
| 实模多轮记忆（`v2-neutral`） | 仓内 16 场景 + 公开 `LoCoMo` / `LongMemEval` | 公开集基线 `LoCoMo conv-26` `80/100`、`LongMemEval_oracle` `63/70 (90.0%)`；`ca7fbd1` 重测 16 场景严格文件断言 `13/16`（语义 `16/16`，142 调用缓存命中 `77.3%`；2 例暴露 ADR 0004 下模型经 `run_command` 改写 `projects.md` 留旧串） |

## 三、近 5 个里程碑

1. **一键系统量化基准套件（`evals/system_bench.py`，999 行）**：接入 `python -m evals --mode bench`，提供检索扩展（`100~5000` 篇 + `LoCoMo`）、单线程微内核取消/并发/内存、Telegram 排版吞吐（`2,494 msgs/s`）与实模 `--live-kv-ablation` 消融实验；提取共享 `TelegramHTMLValidator` 消除重复校验。
2. **Telegram 富文本排版与单轮 Token/缓存脚注（PR `#189`）**：新增零依赖 `telegram_format.py`（Markdown→Telegram HTML 卡片、UTF-16 4096 安全分块、字素簇保护与超长 URL 局部展开）、HTTP 400 纯文本自动兜底及 `OutboundMessage.cache` 透传展示（SQLite 零污染）。
3. **真 `/new` 空白会话翻页与 `/refresh` 职责分离（PR `#188`）**：`StateStore.clear_session_context` 单调推游标无损翻页，`SessionMailboxManager.abort_and_wait` 与 Telegram 附件下载取消保证在途回合/排队/后台压缩零泄漏。
4. **规则替换删除与私人助手提示词精修（PR `#184`、`#186`、`#187`）**：`save_rule` 支持原子替换/删除、`SYSTEM_PROMPT` 明确私人专属定位、修复 Linux CI 无头 Chrome `--disable-dev-shm-usage` 冷启动超时。
5. **单轨沙箱 Shell 减法与 `#173` 全异步微内核（PR `#183`、`#185`）**：依 [ADR 0004](decisions/0004-single-mode-sandbox-shell.md) 净减 `2,259` 行宿主白名单代码，三通道统一运行于单线程 `asyncio` 微内核并通过整车与真浏览器 E2E。

## 四、已知边界与下一步

- **边界**：微内核压测采用本机回环流式服务（消除公网抖动）；实模 KV 消融为单次 8 轮受控对话且按 0.1× 缓存计费估算；`ca7fbd1` 重测暴露 `run_command` 在未加提示约束时会绕过 `edit_file` 直写 `data/memory/`（待后续小 PR 收口）。
- **下一步**：合入量化基准与文档更新 PR；按需收口 `data/memory/` 写边界提示/约束并复测 16 场景。
