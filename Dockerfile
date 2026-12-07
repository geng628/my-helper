# My Helper v2 只读沙箱镜像（Python 3.12 + ADR 0003 精简异步基座，非 root 运行，Web + 主动值班统一入口）
FROM python:3.12-slim-bookworm

# 安装 HTTPS 证书、IANA 时区数据与基础沙箱工具（git/curl），并创建非 root 运行用户
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ca-certificates tzdata git curl \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 1000 myhelper \
    && useradd --uid 1000 --gid 1000 --no-create-home --shell /usr/sbin/nologin myhelper

WORKDIR /app

# 构建期借用锁定版本 uv 按 uv.lock 冻结安装精简运行期异步依赖（无 dev 依赖、无缓存），装完即移除 uv
COPY --from=ghcr.io/astral-sh/uv:0.11.21 /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock /app/
RUN UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy UV_NO_CACHE=1 uv sync --frozen --no-dev --no-install-project \
    && rm -f /usr/local/bin/uv

# 仅复制运行所需源码与非敏感配置示例（双重防线：绝不复制 .env、models.dsl、models.json 或 data/）
COPY personal_assistant/ /app/personal_assistant/
COPY plugins/ /app/plugins/
COPY scripts/ /app/scripts/
COPY docs/ /app/docs/
COPY config/tools.json config/models.example.dsl /app/config/

# 运行期依赖、代码与默认配置设为全员只读（配合 compose.yaml read_only: true 形成双重不可篡改边界），仅 /app/data 归运行用户可写
RUN chmod -R a=rX /app/.venv /app/pyproject.toml /app/uv.lock /app/personal_assistant /app/plugins /app/scripts /app/docs /app/config \
    && mkdir -p /app/data \
    && chown 1000:1000 /app/data

ENV PATH="/app/.venv/bin:${PATH}" \
    TZ=Asia/Shanghai \
    HOME=/tmp \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MY_HELPER_DATA=/app/data \
    MY_HELPER_CONFIG=/app/config \
    MY_HELPER_USER_CONFIG=/app/data/config

LABEL org.opencontainers.image.source="https://github.com/geng628/my-helper" \
      org.opencontainers.image.title="My Helper v2" \
      org.opencontainers.image.description="Lean async personal AI assistant with read-only kernel sandbox" \
      org.opencontainers.image.licenses="MIT"

USER 1000:1000

EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import os, pathlib, urllib.request; assert pathlib.Path('/app/data').is_dir() and os.access('/app/data', os.W_OK) and pathlib.Path('/app/config/tools.json').is_file(); r = urllib.request.build_opener(urllib.request.ProxyHandler({})).open('http://127.0.0.1:8765/api/auth/status', timeout=3); assert r.status == 200"]

ENTRYPOINT ["python", "scripts/web_chat.py", "--host", "0.0.0.0", "--port", "8765", "--require-auth", "--enable-proactive"]
