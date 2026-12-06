# My Helper v2 当前状态卡（原地覆盖，硬上限 <= 6 KB）

> **维护契约**：仅保留当前基线、最新验证数字、近 5 个里程碑与下一步，交付前**原地覆盖更新**（[scripts/check.py](../scripts/check.py) 守卫 `<= 6144` 字节）；旧记录归档至 [docs/archive/](archive/dev-log-history.md)，禁无限追加。

## 一、主干基线与入口索引

- **主干**：`main @ 18ad9c5`（Python 3.12+ 零第三方依赖；`shared/` + `ai ← agent ← assistant`；`main` 受 `verify` + `docker-sandbox` 保护）。
- **核心文档**：[AGENTS.md](../AGENTS.md)（`<= 5 KB`）｜[non-goals.md](non-goals.md)（产品明确不做清单）｜[architecture.md](architecture.md)（`<= 12 KB`）｜[ADR 目录](decisions/README.md)（[0001 Docker 沙箱 Shell](decisions/0001-docker-sandbox-full-shell.md)、[0002 附件与自省](decisions/0002-channel-attachments-and-runtime-introspection.md)）
- **历史归档**：[archive/dev-log-history.md](archive/dev-log-history.md)（截至 `#157` 全量详录与评测总账）｜[archive/mvp-design-v1.md](archive/mvp-design-v1.md)（早期设计稿）｜[archive/dev-log-2026-11.md](archive/dev-log-2026-11.md)（早期至 `#119`）

## 二、最新验证与评测基线

| 维度 | 基线 SHA | 结果与口径 |
| --- | --- | --- |
| 一键体检 `scripts/check.py` | `18ad9c5` | 全项通过：单测 `393 passed`、覆盖率 `92.96%`（`>= 90%`）、5 树注释 0 缺失、4 树 0 `type: ignore`、YAML/bash/Compose 合法、0 断链、文档体积合规、`git diff --check` 洁净 |
| 离线检索 `fts5_bm25` | `18ad9c5` | 仓内 40 题 `38/40 (95.0%)`（Recall/MRR `0.9483`，负例干净 `100%`）；公开 `LoCoMo Search` 200 题 `105/200 (52.5%)`（Recall `68.5%`） |
| 实模多轮记忆（`v2-neutral`） | `1b421d2` | 仓内 16 场景 `15/16 (93.8%)`（KV 升级后复测 `16/16`，命中 `93.39%`）；`LoCoMo conv-26` `80/100`；`LongMemEval_oracle` `63/70 (90.0%)` |

## 三、近 5 个里程碑

1. **`#161`（本分支 `chore/issue-161-privacy-test-hygiene-and-slim-docs`）**：在 [scripts/check.py](../scripts/check.py) 新增开源隐私防泄漏、隐形怪字符与孤儿/防源码抓取测试棘轮门禁并清理个人测试用户名；归档 [archive/mvp-design-v1.md](archive/mvp-design-v1.md)，将 [architecture.md](architecture.md) 精简至 `<= 12 KB` 并纳入体积门禁，落地 [non-goals.md](non-goals.md)。
2. **`#159`（`18ad9c5`）**：融合 4 条协作与验真规范至 [AGENTS.md](../AGENTS.md)，归档 133 KB 历史至 [archive/dev-log-history.md](archive/dev-log-history.md)，转为原地状态卡并在 [scripts/check.py](../scripts/check.py) 落地文档体积门禁。
3. **`#157`（`b745aa8`）**：新增只读 `GET /api/sessions`，零 CDN 单文件重写 [scripts/web_ui.html](../scripts/web_ui.html)（6 套纸感/墨纸色系、三栏纸面书房、可拖拽值班/记忆分栏与纯 `textContent` 防 XSS）。
4. **`#155`（`2bdf035`）**：开启 `main` 分支保护，落地 [scripts/check.py](../scripts/check.py)、离线新手端到端测试（[tests/test_user_journey_e2e.py](../tests/test_user_journey_e2e.py)）与 [docs/decisions/](decisions/README.md) 短 ADR 目录。
5. **`#153` / `#151` / `#149`（`06694f3`）**：API Key 防误填与隔离连通测试、Telegram `getUpdates` 一键获取 Chat ID、通道附件收发闭环（`send_file`）、Docker 沙箱完整 Shell（`MY_HELPER_SANDBOX_SHELL=1`）与脱敏自省。

## 四、已知边界与下一步

- **边界**：Layer 1 暂以纯文本路径/说明消费附件（未直传多模态像素）；网页侧栏默认展示非 `telegram:` 会话；同机启用 Telegram 轮询时重新探测 Chat ID 需先停用以避开 HTTP 409。
- **下一步**：按需扩展 Layer 1 多模态图像输入、网页侧栏多通道筛选，以及遇到跨主题词面瓶颈时按需扩展可选混合检索插件。
