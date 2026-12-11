# ADR 0005：零构建原生静态目录前端（演进自单文件 HTML）

- **状态**：已采纳（2026-12-11）
- **局部修订**：[docs/non-goals.md](../non-goals.md) 中“单文件原生 HTML/CSS/JS”措辞演进为“零构建原生静态目录前端”；核心红线（零 npm/构建链、零打包器、零外部 CDN、零新增运行期依赖）保持不变。

## 背景

随着 6 套档案主题、流式思考与工具轨迹、出站附件卡、模型热切、三栏分栏工作台、SSE 实时事件与长会话虚拟化落地，单文件 `scripts/web_ui.html` 已膨胀至 **9,679 行**（3,372 行内联 CSS + 5,772 行内联 JS）：
1. **可维护与评审上限**：单文件近万行导致局部评审困难、样式级联与状态边界难以追踪，测试被迫通过正则抓取 `<script>` 片段并手写数百行 Node `vm` 假 DOM 拼装执行。
2. **原生浏览器能力已足够**：现代浏览器原生支持 `<link rel="stylesheet">` 顺序层叠与 `<script type="module">` 静态 ES Modules，Node 20+ 原生支持无 `package.json` 的 ESM `import()` 与 `node --check`，完全无需引入前端构建链即可实现清晰模块化。

## 决策

1. **拆分零构建原生静态目录 [scripts/web_ui/](../../scripts/web_ui/)**：
   - 删除旧单体 `scripts/web_ui.html`（零双轨兼容壳），拆分为 `index.html`（纯结构壳，零内联脚本与 `on*=` 句柄）、9 个按源层叠序加载的 `css/*.css` 与 18 个严格无环（`L0 → L7` DAG，0 循环依赖）的 `js/*.js` 原生 ES Modules，全部单文件控制在 `<= 480` 行。
   - `state.js` 采用惰性 `initDom()` 绑定 DOM，使纯逻辑模块可在 Node 环境无 DOM 直接 `import()` 单测。
2. **受限只读免鉴权 `/static/*` 静态资源边界**：
   - [web.py](../../personal_assistant/assistant/channels/web.py) 默认以 `scripts/web_ui/index.html` 为首页（附加 `Cache-Control: no-cache`），新增只读 `GET /static/{asset_path:path}` 路由（[web_admin_routes.py](../../personal_assistant/assistant/channels/web_admin_routes.py)）。
   - [web_security.py](../../personal_assistant/assistant/channels/web_security.py) 的 `_SecurityBoundaryASGI` 仅对 `GET /static/css/*.css` 与 `GET /static/js/*.js` 豁免鉴权，同步在原始 `raw_path` 与解码路径双重拒绝 `..`、`%2e`、`%2E`、`\`、`%5c`、`%2f` 与 NUL，确保 `/static/../api/status` 绝不可绕过鉴权；全路由继续强制 `Host` 校验与防劫持安全头。
   - 处理器端纵深落实两级白名单、`is_symlink()` + `resolve()` + `is_relative_to()` + `O_NOFOLLOW` + `S_ISREG` 校验、严格 MIME（`text/css; charset=utf-8` / `text/javascript; charset=utf-8`）、`X-Content-Type-Options: nosniff` 与 `Cache-Control: no-cache`，异常一律 fail-closed 返回 404。
3. **测试工具链升级（仅限 dev 分组）**：
   - 保持 `[project].dependencies`（4 项纯 Python 运行期依赖）与只读 Docker 镜像 `--no-dev` 零变更；仅在 `[dependency-groups].dev` 引入官方 `playwright` 替代 365 行手写 CDP 协议客户端，并将前端单测全面迁移为 Node 原生 ESM `import()`，彻底消除前端源码正则抓取棘轮。

## 权衡与边界

- **收益**：前端彻底消除近万行单体文件与 0 处循环依赖，样式/模块职责清晰可审计；前端单测直调真实 ES Modules，浏览器 E2E 复用标准 Playwright 驱动系统 Chrome/Chromium，大幅精简测试代码并提升可读性。
- **代价与红线**：首次页面加载由 1 次 HTTP 变为同源本机多文件请求（本机回环/容器内毫秒级开销）；继续严禁引入 npm、Vite、Webpack、React/Tailwind 打包链、外部 CDN 或任何新增运行期 Python 依赖。
- **相关实现与守卫**：[web.py](../../personal_assistant/assistant/channels/web.py)、[web_security.py](../../personal_assistant/assistant/channels/web_security.py)、[web_admin_routes.py](../../personal_assistant/assistant/channels/web_admin_routes.py)、[scripts/web_ui/](../../scripts/web_ui/)、[tests/test_web_ui_modules.py](../../tests/test_web_ui_modules.py)、[tests/test_web_browser_e2e.py](../../tests/test_web_browser_e2e.py)。
