"""pytest 全局测试夹具：隔离宿主机环境变量、仓库根目录 .env / models.dsl 与全局默认协议注册表。"""
from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from personal_assistant.ai import default_registry
from personal_assistant.shared import primitives as primitives_mod

try:
    from personal_assistant.assistant import commands as commands_mod
except ImportError:
    commands_mod = None

_HOST_ENV_VARS = (
    "LLM_MODE",
    "LLM_API",
    "LLM_API_KEY",
    "LLM_BASE_URL",
    "LLM_MODEL",
    "LLM_TEMPERATURE",
    "LLM_MAX_TOKENS",
    "LLM_CONTEXT_WINDOW",
    "LLM_REASONING",
    "LLM_CACHE_RETENTION",
    "LLM_CONSOLIDATOR_MODEL",
    "LLM_WATCH_MODEL",
    "TAVILY_API_KEY",
    "BRAVE_API_KEY",
    "BRAVE_SEARCH_API_KEY",
    "MY_HELPER_DATA",
    "MY_HELPER_CONFIG",
    "MY_HELPER_USER_CONFIG",
    "MY_HELPER_WEB_TOKEN",
    "MY_HELPER_PUBLIC_PORT",
    "TELEGRAM_BOT_TOKEN",
    "TELEGRAM_ALLOWED_CHAT_ID",
    "TELEGRAM_API_BASE",
    "TELEGRAM_PROXY",
    "HTTPS_PROXY",
    "HTTP_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "https_proxy",
    "http_proxy",
    "all_proxy",
    "no_proxy",
)

_ORIG_LOAD_DOTENV = primitives_mod.load_dotenv
_ORIG_LOAD_MODELS_CONFIG = commands_mod.ToolsConfig.load_models_config if commands_mod is not None else None
_ORIG_LOAD_TOOLS_CONFIG = (
    commands_mod.ToolsConfig.__dict__["load"].__func__ if commands_mod is not None else None
)
_REAL_REPO_ROOT = primitives_mod.REPO_ROOT.resolve()
_REPO_DOTENV = (_REAL_REPO_ROOT / ".env").resolve()
_REPO_CONFIG_DIR = (_REAL_REPO_ROOT / "config").resolve()
_REPO_TOOLS_LOCAL = primitives_mod.normalize_unfollowed_path(_REPO_CONFIG_DIR / "tools.local.json")


# 统一在每个用例前后隔离宿主机环境变量、仓库根目录 .env / models.dsl 与全局默认 ApiProviderRegistry
@pytest.fixture(autouse=True)
def isolate_host_environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    reg = default_registry()
    saved_providers = reg.snapshot()

    for var in _HOST_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    # 屏蔽宿主机系统代理对本地回环测试服务器的劫持（macOS SCDynamicStore 下 httpx 仍会读取系统代理）
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost,::1")

    # 跳过仓库根目录真实 .env 防止宿主配置污染测试；测试临时目录中的 .env 正常执行原加载逻辑
    def _guarded_load_dotenv(dotenv_path: Path | None = None) -> None:
        target = (dotenv_path if dotenv_path is not None else (primitives_mod.REPO_ROOT / ".env")).resolve()
        if target == _REPO_DOTENV:
            return
        _ORIG_LOAD_DOTENV(target)

    monkeypatch.setattr(primitives_mod, "load_dotenv", _guarded_load_dotenv)
    for mod in list(sys.modules.values()):
        if mod is None or mod is primitives_mod:
            continue
        mod_name = getattr(mod, "__name__", "")
        if not mod_name.startswith(("personal_assistant.", "plugins.", "evals.", "scripts.")):
            continue
        current_fn = getattr(mod, "load_dotenv", None)
        if current_fn is _ORIG_LOAD_DOTENV or getattr(current_fn, "__name__", "") == "_guarded_load_dotenv":
            monkeypatch.setattr(mod, "load_dotenv", _guarded_load_dotenv)

    if commands_mod is not None and _ORIG_LOAD_MODELS_CONFIG is not None:
        # 拦截读取仓库真实 config/models.dsl 或 models.json；测试构造的临时配置目录正常放行
        def _guarded_load_models_config(
            self: Any,
            config_dir: Path | None = None,
            *,
            write_json: bool = False,
        ) -> object:
            resolved_dir = (
                Path(config_dir).resolve()
                if config_dir is not None
                else (self.config_path.parent.resolve() if self.config_path is not None else None)
            )
            if resolved_dir is None or resolved_dir == _REPO_CONFIG_DIR:
                return None
            return _ORIG_LOAD_MODELS_CONFIG(self, config_dir, write_json=write_json)

        monkeypatch.setattr(commands_mod.ToolsConfig, "load_models_config", _guarded_load_models_config)

    if commands_mod is not None and _ORIG_LOAD_TOOLS_CONFIG is not None:
        # 拦截读取仓库真实 config/tools.local.json 防止宿主私有插件污染单测；测试临时目录中的 tools.local.json 正常校验加载
        def _guarded_load_tools_config(
            cls: Any,
            config_path: Path,
            project_root: Path | None = None,
            *,
            local_overlay_path: Path | None = None,
        ) -> Any:
            effective_overlay = local_overlay_path
            if (
                local_overlay_path is not None
                and primitives_mod.normalize_unfollowed_path(local_overlay_path) == _REPO_TOOLS_LOCAL
            ):
                effective_overlay = None
            return _ORIG_LOAD_TOOLS_CONFIG(
                cls,
                config_path,
                project_root=project_root,
                local_overlay_path=effective_overlay,
            )

        monkeypatch.setattr(
            commands_mod.ToolsConfig,
            "load",
            classmethod(_guarded_load_tools_config),
        )

    try:
        yield
    finally:
        for var in _HOST_ENV_VARS:
            os.environ.pop(var, None)
        reg.restore(saved_providers)
