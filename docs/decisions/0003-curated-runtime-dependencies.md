# ADR 0003：确立路线 B——克制运行依赖白名单（保留单人 Docker 沙箱与核心纯标准库）

- **状态**：已采纳（2026-12-06，Issue `#166`）
- **替代**：替代早期“全仓绝对零第三方运行依赖”前提，升级为**路线 B（克制纯 Python 优先运行依赖白名单）**

## 背景

在完成零克隆 Docker 单文件部署（[0001](0001-docker-sandbox-full-shell.md)）与通道附件收发闭环（[0002](0002-channel-attachments-and-runtime-introspection.md)）后，用户上传与处理的日常资料大量以 `.pdf`、`.docx`、`.xlsx` 形式出现。纯 Python 标准库虽能手写基础 ZIP/XML 拼接，但面对真实 PDF 压缩流/字体编码、Word 段落与表格交错结构、Excel 共享字符串表与流式大表时，自研解析器极易出现乱码、漏表或内存炸弹，维护成本远高于引入成熟小库。

与此同时，全仓若不加约束地放开第三方依赖，很快会滑向“装一个功能拖进几十个异步/Web/ORM 传递依赖”的失控状态（例如引入官方 `mcp` Python SDK 会连带引入 `anyio`/`starlette`/`uvicorn`/`httpx`/`pydantic` 等二十余个包），破坏快速启动、镜像体积与可审计性。

## 决策

1. **三条不可动摇的产品底座保持绝对不变**：
   - **单人傻瓜 Docker 部署**：单份 `compose.yaml` + GHCR 双架构预构建镜像（`linux/amd64`、`linux/arm64`），零外置数据库/队列/向量服务。
   - **只读 Linux 内核硬沙箱**：非 root、`read_only: true`、`cap_drop: [ALL]`、`no-new-privileges`、`/tmp` `noexec`，虚拟环境 `/app/.venv` 全员只读（`chmod -R a=rX`）。
   - **透明可读 Markdown 记忆**：`data/memory/*.md` 为唯一真相源，SQLite FTS5 仅作可重建加速索引。
2. **确立“微内核零依赖 + 插件克制白名单”双层边界**：
   - **核心微内核零第三方依赖不变**：`personal_assistant/`（`shared/`、`ai/`、`agent/`、`assistant/`）与体检脚本 [../../scripts/check.py](../../scripts/check.py) 继续 100% 仅用 Python 3.12+ 标准库，由 [../../tests/test_architecture.py](../../tests/test_architecture.py) 通过 AST 机械守卫。
   - **路线 B 运行依赖白名单**（首批仅放行 Office/PDF 文档解析 3 项，由 [../../scripts/check.py](../../scripts/check.py) 机械校验 `pyproject.toml`）：
     - `pypdf`（纯 Python，0 传递依赖，PDF 分页文本提取）
     - `python-docx`（轻量 Word 解析，依赖 `lxml` + `typing-extensions`，`lxml` 对 `linux/amd64` 与 `linux/arm64` 均提供预编译 `manylinux` wheel，镜像构建零 C 编译器）
     - `openpyxl`（纯 Python，仅依赖纯 Python `et-xmlfile`，支持 `read_only=True, data_only=True` 流式读取 Excel）
   - **准入门槛（新增任何运行依赖必须更新本 ADR 并同时满足）**：标准库无法可靠提供且用户高频刚需；纯 Python 优先或双架构均有官方 `manylinux` 预编译 wheel（无需在镜像内安装 gcc/rust 工具链）；传递依赖极少且无常驻后台守护进程；由 `uv.lock` 锁哈希并经 `Dockerfile` 的 `uv sync --frozen --no-dev --no-install-project` 确定性安装。
3. **继续明确拒绝（Hard Non-Goals）**：
   - 拒绝重型编排框架（LangChain、LlamaIndex、AutoGen、CrewAI 等）。
   - 拒绝拖入大串 Web/异步传递依赖的重型 SDK（如 MCP 外部工具客户端采用纯标准库 JSON-RPC 2.0 桥接实现，零新增第三方包）。
   - 拒绝外置集群基础设施（Redis、PostgreSQL、Milvus、Qdrant、Chroma 等）与重型原生编译依赖（PyTorch、OpenCV、镜像内嵌 Chromium/Playwright 等）。
4. **非目标清单同步**：已同步更新 [../non-goals.md](../non-goals.md)，将“绝对零第三方运行依赖”条目调整为“核心微内核纯标准库 + ADR 0003 插件白名单”，同时继续明确拒绝重型框架、重型 SDK、外置集群与原生编译膨胀。

## 权衡与边界

- **收益**：在仅增加 6 个锁定包（3 直接 + 3 轻量传递，构建秒级完成、无需编译工具链）的代价下，赋予助手稳定安全读取真实 PDF/Word/Excel 文档的能力，且不污染 Layer 1/2/3 微内核与只读容器沙箱。
- **代价与限制**：Docker 镜像需在构建期通过 `uv` 执行 `uv sync --frozen --no-dev --no-install-project`（构建完即移除 `uv` 二进制）并将 `/app/.venv` 设为只读；扫描版纯图片 PDF 仍无法直接提取文字（需用户提供文本版或后续结合多模态视觉能力）。
- **相关实现与守卫**：[../../pyproject.toml](../../pyproject.toml)、[../../uv.lock](../../uv.lock)、[../../Dockerfile](../../Dockerfile)、[../../scripts/check.py](../../scripts/check.py)、[../../tests/test_check_script.py](../../tests/test_check_script.py)、[../../tests/test_docker_deploy.py](../../tests/test_docker_deploy.py)、[../../tests/test_architecture.py](../../tests/test_architecture.py)。
