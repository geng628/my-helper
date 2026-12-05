"""只读 Docker 内核沙箱配置契约守卫、CI 内嵌实容器脚本语法校验与只读 config 目录实测（全平台确定性运行）。"""
from __future__ import annotations

import ast
import os
import re
import stat
from pathlib import Path

from personal_assistant.ai import ModelClient
from personal_assistant.assistant.app import build_app
from personal_assistant.shared.primitives import REPO_ROOT


# 验证 .dockerignore 严格屏蔽密钥、个人数据、虚拟环境与版本库，防止误打入镜像层
def test_dockerignore_blocks_secrets_and_personal_data() -> None:
    dockerignore = REPO_ROOT / ".dockerignore"
    assert dockerignore.is_file()
    entries = {
        ln.strip()
        for ln in dockerignore.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    }
    required_blocks = {
        ".env",
        "**/.env",
        ".env.*",
        "**/.env.*",
        "config/models.dsl",
        "config/models.json",
        "data/",
        ".git/",
        ".venv/",
        "tests/",
        "evals/",
        "**/.DS_Store",
    }
    assert required_blocks.issubset(entries)


# 验证 Dockerfile 遵循零第三方包、非 root、只读代码、分离用户凭据目录、健康探测 /api/auth/status 与统一 Web+主动入口
def test_dockerfile_enforces_non_root_readonly_zero_pip_and_unified_web_entry() -> None:
    dockerfile = REPO_ROOT / "Dockerfile"
    assert dockerfile.is_file()
    raw = dockerfile.read_text(encoding="utf-8")
    non_comment = "\n".join(
        ln for ln in raw.splitlines() if ln.strip() and not ln.strip().startswith("#")
    )

    assert "FROM python:3.12-slim-bookworm" in non_comment
    assert "ca-certificates" in non_comment and "tzdata" in non_comment
    # 严禁在运行时镜像中安装任何第三方 Python 包
    assert "pip install" not in non_comment and "uv sync" not in non_comment
    # 严禁盲拷贝整个仓库或 config 目录（必须逐文件显式拷贝非敏感 config）
    assert "COPY . " not in non_comment
    assert "COPY config/ " not in non_comment
    assert "COPY config/tools.json config/models.example.dsl /app/config/" in non_comment
    # 强制非 root、只读代码权限、无 pyc 写入、HOME 指向 tmpfs、分离可写凭据目录与 Web 健康检查
    assert "chmod -R a=rX" in non_comment
    assert "PYTHONDONTWRITEBYTECODE=1" in non_comment
    assert "HOME=/tmp" in non_comment
    assert "MY_HELPER_USER_CONFIG=/app/data/config" in non_comment
    assert "USER 1000:1000" in non_comment
    assert "EXPOSE 8765" in non_comment
    assert "HEALTHCHECK " in non_comment
    assert "http://127.0.0.1:8765/api/auth/status" in non_comment
    assert "/app/data" in non_comment
    assert (
        'ENTRYPOINT ["python", "scripts/web_chat.py", "--host", "0.0.0.0", "--port", "8765", "--require-auth", "--enable-proactive"]'
        in non_comment
    )


# 验证 compose.yaml 启用命名卷零权限坑、仅回环端口映射、全套内核硬隔离与宿主机挂载/代理清晰注释
def test_compose_yaml_enforces_kernel_sandbox_named_volume_and_loopback_port() -> None:
    compose = REPO_ROOT / "compose.yaml"
    assert compose.is_file()
    raw = compose.read_text(encoding="utf-8")
    non_comment_lines = [
        ln for ln in raw.splitlines() if ln.strip() and not ln.strip().startswith("#")
    ]
    body = "\n".join(non_comment_lines)

    # 关键内核硬隔离、命名卷持久化、分离用户凭据与仅回环端口映射必须全部声明
    for required in (
        "read_only: true",
        "init: true",
        "restart: unless-stopped",
        "stop_grace_period: 20s",
        "- ALL",
        "- no-new-privileges:true",
        "/tmp:rw,noexec,nosuid,nodev,size=64m",
        "mem_limit: 512m",
        "pids_limit: 64",
        '"127.0.0.1:${MY_HELPER_PORT:-8765}:8765"',
        'MY_HELPER_PUBLIC_PORT: "${MY_HELPER_PORT:-8765}"',
        "MY_HELPER_DATA: /app/data",
        "MY_HELPER_CONFIG: /app/config",
        "MY_HELPER_USER_CONFIG: /app/data/config",
        "HOME: /tmp",
        "- data:/app/data",
    ):
        assert required in body, f"compose.yaml 缺少安全或入口配置：{required}"

    # 必须声明顶级命名卷 volumes: data:，且默认不再要求宿主机绑定 ./config 或 ./data
    assert re.search(r"^volumes:\s*\n\s+data:\s*$", body, flags=re.MULTILINE) is not None
    assert "./config:/app/config:ro" not in body
    assert "./data:/app/data" not in body
    # 严禁将端口暴露到 0.0.0.0 或无主机前缀的裸端口，严禁特权模式/额外能力/宿主机网络或挂载 .env
    assert "0.0.0.0:" not in body
    assert re.search(r'^\s*-\s*["\']?\d+:\d+', body, flags=re.MULTILINE) is None
    assert "privileged:" not in body
    assert "cap_add:" not in body
    assert "network_mode:" not in body
    assert ".env:/" not in body
    assert ":/app/.env" not in body
    assert 'user: "${MY_HELPER_UID:-1000}:${MY_HELPER_GID:-1000}"' in body

    # 保留宿主机编辑器目录挂载与 host.docker.internal 代理的清晰注释说明
    assert "# - ./data:/app/data" in raw
    assert "host.docker.internal:host-gateway" in raw

    # 校验 .env.example 与 systemd 模板关键说明保持完整
    env_example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "TELEGRAM_BOT_TOKEN" in env_example and "TELEGRAM_ALLOWED_CHAT_ID" in env_example
    assert "MY_HELPER_UID" in env_example
    svc_text = (REPO_ROOT / "deploy" / "my-helper-telegram.service").read_text(encoding="utf-8")
    assert "loginctl enable-linger" in svc_text and "KillSignal=SIGTERM" in svc_text


# 验证 GitHub Actions docker-sandbox CI 任务内嵌 Python 脚本语法合法且覆盖全部内核与 Web 全链路断言
def test_ci_docker_sandbox_workflow_script_ast_and_contracts() -> None:
    wf_text = (REPO_ROOT / ".github" / "workflows" / "test.yml").read_text(encoding="utf-8")
    match = re.search(r"<<'PY'[^\n]*\n([\s\S]*?)\n\s*PY\b", wf_text)
    assert match is not None, "未在 .github/workflows/test.yml 中找到 docker-sandbox 内嵌 Python 脚本"
    raw_block = match.group(1)
    # 剥离 YAML 公共缩进后用 ast.parse 校验语法合法性
    lines = raw_block.splitlines()
    non_empty = [ln for ln in lines if ln.strip()]
    indent = min(len(ln) - len(ln.lstrip(" ")) for ln in non_empty)
    dedented = "\n".join(ln[indent:] if len(ln) >= indent else "" for ln in lines)
    ast.parse(dedented, filename=".github/workflows/test.yml:docker-sandbox")

    for required in (
        "CapInh",
        "NoNewPrivs",
        "errno.EROFS",
        "Asia/Shanghai",
        "--require-auth",
        "--enable-proactive",
        "--login-url",
        "/api/auth/ticket",
        "/api/models/setup",
        "/api/watch/instructions",
        "WATCH.md",
        "SIGTERM",
    ):
        assert required in dedented, f"CI docker-sandbox 脚本缺少关键验证项：{required!r}"


# 模拟容器内 /app/config:ro（0555 只读目录 + 0400 models.dsl），验证 build_app 与值班/定时全链路零写配置目录
def test_app_runs_cleanly_with_readonly_config_dir(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "config"
    data_dir = tmp_path / "data"
    cfg_dir.mkdir()
    data_dir.mkdir()
    tools_src = (REPO_ROOT / "config" / "tools.json").read_text(encoding="utf-8")
    (cfg_dir / "tools.json").write_text(tools_src, encoding="utf-8")
    dsl_path = cfg_dir / "models.dsl"
    dsl_path.write_text(
        "use deepseek-reasoner sk-ro-main\nadd deepseek sk-ro-bg\nconsolidator deepseek\nwatch deepseek\n",
        encoding="utf-8",
    )

    os.chmod(dsl_path, 0o400)
    os.chmod(cfg_dir, 0o555)
    try:
        app = build_app(
            data_root=data_dir,
            config_root=cfg_dir,
            project_root=REPO_ROOT,
            auto_consolidate=False,
            auto_compact=False,
        )
        try:
            assert isinstance(app.llm, ModelClient) and app.llm.profile.model == "deepseek-reasoner"
            assert isinstance(app.watch_llm, ModelClient) and app.watch_llm.profile.model == "deepseek-chat"
            # 确认纯内存编译 models.dsl，绝不向只读配置目录写入 models.json
            assert not (cfg_dir / "models.json").exists()
            st = app.status()
            assert st["status"] == "ok" and st["llm_configured"] is True
            app.reload_llm(model_name="deepseek")
            assert isinstance(app.llm, ModelClient) and app.llm.profile.model == "deepseek-chat"
            engine = app.create_watchman_engine(target_chat_id="telegram:1", deliver=lambda _t: None)
            assert engine.tick().status == "empty"
            sched = app.create_scheduler_engine(deliver=lambda _c, _t: None)
            assert sched.tick() == []
        finally:
            app.close()
    finally:
        # 恢复目录与文件可写权限，确保 pytest tmp_path 清理顺利
        os.chmod(cfg_dir, stat.S_IRWXU)
        os.chmod(dsl_path, stat.S_IRUSR | stat.S_IWUSR)


# 模拟只读 /app/config:ro（0555）+ 可写 MY_HELPER_USER_CONFIG=/app/data/config，验证完整配置/热重载/脱敏视图零写 config/
def test_readonly_config_dir_with_writable_user_config_dir_full_lifecycle(
    tmp_path: Path, monkeypatch
) -> None:
    cfg_dir = tmp_path / "config"
    data_dir = tmp_path / "data"
    user_cfg_dir = data_dir / "config"
    cfg_dir.mkdir()
    data_dir.mkdir()
    (cfg_dir / "tools.json").write_text(
        (REPO_ROOT / "config" / "tools.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    os.chmod(cfg_dir, 0o555)
    monkeypatch.setenv("MY_HELPER_USER_CONFIG", str(user_cfg_dir))
    try:
        app = build_app(
            data_root=data_dir,
            config_root=cfg_dir,
            project_root=REPO_ROOT,
            auto_consolidate=False,
            auto_compact=False,
        )
        try:
            saved = app.configure_model(preset="deepseek", api_key="sk-docker-user-cfg")
            assert saved["default"] == "deepseek"
            assert isinstance(app.llm, ModelClient) and app.llm.profile.model == "deepseek-chat"
            # 只读 config/ 目录保持绝对零写入，凭据以 0700 目录 + 0600 文件落盘至 data/config/
            assert sorted(p.name for p in cfg_dir.iterdir()) == ["tools.json"]
            assert stat.S_IMODE(user_cfg_dir.stat().st_mode) == 0o700
            assert stat.S_IMODE((user_cfg_dir / "models.dsl").stat().st_mode) == 0o600
            assert stat.S_IMODE((user_cfg_dir / "models.json").stat().st_mode) == 0o600

            app.reload_llm()
            assert isinstance(app.llm, ModelClient) and app.llm.profile.model == "deepseek-chat"
            overview = app.models_overview()
            assert overview["llm_configured"] is True
            assert isinstance(overview["configured"], dict)
            assert overview["configured"]["default"] == "deepseek"
        finally:
            app.close()
    finally:
        os.chmod(cfg_dir, stat.S_IRWXU)
