"""Issue #203 回归测试：留空 Key 安全复用、非破坏性多模型与槽位保存、/api/models/switch 鉴权热切与 Watchman 真热重载。"""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import shutil
import socket
import stat
import subprocess
from collections.abc import AsyncIterator
from datetime import datetime
from pathlib import Path

import httpx
import pytest
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from personal_assistant.ai import (
    AssistantMessage,
    ModelClient,
    ModelsConfig,
)
from personal_assistant.assistant.app import AssistantApp, build_app
from personal_assistant.assistant.channels.telegram_config import (
    TelegramStoredConfig,
    load_telegram_config,
    save_telegram_config,
)
from personal_assistant.assistant.channels.web import WebChannel, _EmbeddedUvicornServer
from personal_assistant.assistant.commands import ToolsConfig
from personal_assistant.assistant.events import ConfigReloadRequested, StateChanged
from personal_assistant.assistant.runtime import AssistantRuntime
from personal_assistant.assistant.watch_store import WatchEventDraft
from personal_assistant.assistant.watchman import WatchmanPolicy
from personal_assistant.shared.primitives import REPO_ROOT, SHANGHAI_TZ


# 构造最小可用的 tools.json（启用 models_dsl 插件，隔离测试目录）
def _write_tools_json(cfg_dir: Path) -> Path:
    cfg_dir.mkdir(parents=True, exist_ok=True)
    tools_path = cfg_dir / "tools.json"
    tools_path.write_text(
        json.dumps(
            {
                "enabled_tools": ["list_files"],
                "plugins": ["plugins"],
                "files": {"read_roots": ["data/memory"], "write_root": "data/workspace"},
                "commands": [],
            }
        ),
        encoding="utf-8",
    )
    return tools_path


# 统计当前事件循环中处于活跃未完成态的 WatchmanService 后台任务数量
def _active_watchman_tasks() -> list[asyncio.Task[object]]:
    return [
        task
        for task in asyncio.all_tasks()
        if task.get_name() == "my-helper-watchman-service" and not task.done()
    ]


# 在单线程事件循环中托管轻量回环 Mock HTTP 服务（用于 Telegram setup 接口测试）
@contextlib.asynccontextmanager
async def _run_loopback_asgi(asgi_app: Starlette) -> AsyncIterator[str]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(128)
    sock.setblocking(False)
    port = int(sock.getsockname()[1])
    config = uvicorn.Config(
        app=asgi_app,
        host="127.0.0.1",
        port=port,
        lifespan="off",
        log_config=None,
        access_log=False,
        timeout_graceful_shutdown=1.0,
    )
    server = _EmbeddedUvicornServer(config)
    task = asyncio.create_task(server.serve(sockets=[sock]), name="test-203-mock-server")
    try:
        await asyncio.wait_for(server.started_event.wait(), timeout=5.0)
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        try:
            await asyncio.wait_for(task, timeout=3.0)
        except TimeoutError:
            server.force_exit = True
            task.cancel()
            with contextlib.suppress(BaseException):
                await task
        with contextlib.suppress(OSError):
            sock.close()


# 验证 configure_model 留空 Key 同上游安全复用、key_env 无损保留以及跨主机/跨协议/跨端口严格拦截
async def test_configure_model_blank_key_reuse_and_cross_upstream_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LLM_MODE", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    cfg_dir = tmp_path / "config"
    tools_json = _write_tools_json(cfg_dir)
    user_cfg_dir = tmp_path / "data" / "config"

    app = await build_app(
        data_root=tmp_path / "data",
        config_root=cfg_dir,
        user_config_dir=user_cfg_dir,
        project_root=REPO_ROOT,
        auto_consolidate=False,
        auto_compact=False,
    )
    try:
        # 1) 首次配置 deepseek（验证空环境首次引导与 0600 落盘）
        first = app.configure_model(preset="deepseek", api_key="sk-ds-primary-secret")
        assert first["default"] == "deepseek"
        assert "sk-ds-primary-secret" not in json.dumps(first, ensure_ascii=False)
        assert isinstance(app.llm, ModelClient) and app.llm.profile.model == "deepseek-chat"
        assert stat.S_IMODE((user_cfg_dir / "models.dsl").stat().st_mode) == 0o600
        assert stat.S_IMODE((user_cfg_dir / "models.json").stat().st_mode) == 0o600

        # 2) 仅改模型名且留空 api_key：复用已保存密钥并热生效
        updated = app.configure_model(preset="deepseek", api_key="", model="deepseek-chat-v3")
        assert updated["default"] == "deepseek"
        assert "sk-ds-primary-secret" not in json.dumps(updated, ensure_ascii=False)
        assert isinstance(app.llm, ModelClient)
        assert app.llm.profile.model == "deepseek-chat-v3"
        assert app.llm.profile.api_key == "sk-ds-primary-secret"

        # 同主机规范化等价地址（尾部斜杠与默认端口 443）允许安全复用
        assert (
            app.tools_config.resolve_saved_api_key(
                user_cfg_dir,
                preset="deepseek",
                base_url="https://api.deepseek.com:443/v1/",
            )
            == "sk-ds-primary-secret"
        )

        # 3) 跨主机 / 降级 HTTP / 换端口 / 换路径 / 换协议 / 换厂商留空 Key 必须全部拦截，且不破坏原配置与运行中模型
        prev_dsl = (user_cfg_dir / "models.dsl").read_text(encoding="utf-8")
        prev_llm = app.llm

        blocked_cases = [
            {"preset": "deepseek", "api_key": "", "base_url": "https://attacker.example/v1"},
            {"preset": "deepseek", "api_key": "", "base_url": "http://api.deepseek.com/v1"},
            {"preset": "deepseek", "api_key": "", "base_url": "https://api.deepseek.com:0/v1"},
            {"preset": "deepseek", "api_key": "", "base_url": "https://api.deepseek.com:8443/v1"},
            {"preset": "deepseek", "api_key": "", "base_url": "https://api.deepseek.com/v2"},
            {"preset": "deepseek", "api_key": "", "base_url": "https://api.deepseek.com/v1?leak=1"},
            {"preset": "openai", "api_key": ""},
            {"preset": "openai", "name": "deepseek", "api_key": ""},
            {
                "preset": "anthropic",
                "name": "deepseek",
                "base_url": "https://api.deepseek.com/v1",
                "api_key": "",
            },
            {"preset": "deepseek-reasoner", "name": "deepseek", "api_key": ""},
            {"preset": "deepseek", "name": "deepseek_clone", "api_key": ""},
        ]
        for kwargs in blocked_cases:
            assert (
                app.tools_config.resolve_saved_api_key(
                    user_cfg_dir,
                    preset=str(kwargs["preset"]),
                    base_url=str(kwargs.get("base_url", "")),
                    name=str(kwargs.get("name", "")),
                )
                == ""
            ), f"resolve_saved_api_key 不应放行跨上游/跨协议场景：{kwargs}"
            with pytest.raises(ValueError) as exc_info:
                app.configure_model(**kwargs)
            assert "sk-ds-primary-secret" not in str(exc_info.value)

        assert (user_cfg_dir / "models.dsl").read_text(encoding="utf-8") == prev_dsl
        assert app.llm is prev_llm

        # 4) custom 模型同 base_url 留空 Key 改模型名成功，换 base_url 必须拦截
        app.configure_model(
            preset="custom",
            api_key="sk-custom-gw-secret",
            base_url="https://gw.example.com/v1",
            model="gw-model-1",
        )
        assert isinstance(app.llm, ModelClient) and app.llm.profile.model == "gw-model-1"
        app.configure_model(
            preset="custom",
            api_key="",
            base_url="https://gw.example.com/v1/",
            model="gw-model-2",
        )
        assert isinstance(app.llm, ModelClient)
        assert app.llm.profile.model == "gw-model-2"
        assert app.llm.profile.api_key == "sk-custom-gw-secret"
        with pytest.raises(ValueError, match="API Key"):
            app.configure_model(
                preset="custom",
                api_key="",
                base_url="https://other-gw.example.com/v1",
                model="gw-model-3",
            )
        assert isinstance(app.llm, ModelClient) and app.llm.profile.model == "gw-model-2"

        # 5) 使用 key_env 的模型留空 Key 改模型名时保留 key_env，严禁把环境变量明文落盘
        monkeypatch.setenv("TEST_QWEN_ENV_SECRET", "sk-env-must-not-write-disk")
        (user_cfg_dir / "models.dsl").write_text(
            "default qwen\n"
            "model qwen {\n"
            "  base_url https://dashscope.aliyuncs.com/compatible-mode/v1\n"
            "  model qwen-plus\n"
            "  key_env TEST_QWEN_ENV_SECRET\n"
            "}\n",
            encoding="utf-8",
        )
        app.configure_model(preset="qwen", api_key="", model="qwen-max")
        dsl_after = (user_cfg_dir / "models.dsl").read_text(encoding="utf-8")
        json_after = (user_cfg_dir / "models.json").read_text(encoding="utf-8")
        reloaded_qwen = app.tools_config.load_models_config(user_cfg_dir)
        assert reloaded_qwen is not None
        assert reloaded_qwen.get_profile("qwen").key_env == "TEST_QWEN_ENV_SECRET"
        assert reloaded_qwen.get_profile("qwen").api_key == ""
        assert "key_env" in dsl_after and "TEST_QWEN_ENV_SECRET" in dsl_after
        assert "sk-env-must-not-write-disk" not in dsl_after
        assert "sk-env-must-not-write-disk" not in json_after
        assert isinstance(app.llm, ModelClient)
        assert app.llm.profile.model == "qwen-max"
        assert app.llm.profile.resolve_api_key() == "sk-env-must-not-write-disk"

        # 6) 环境变量未设置的 key_env 模型留空 Key 保存必须拦截，绝不把运行中主模型退化为 NoopModelClient
        monkeypatch.delenv("UNSET_BROKEN_KEY_ENV_203", raising=False)
        (user_cfg_dir / "models.dsl").write_text(
            "default deepseek\n\n"
            "model deepseek {\n"
            "  base_url https://api.deepseek.com/v1\n"
            "  model deepseek-chat\n"
            "  api_key sk-ds-primary-secret\n"
            "}\n\n"
            "model broken_env {\n"
            "  base_url https://api.openai.com/v1\n"
            "  model gpt-4o-mini\n"
            "  key_env UNSET_BROKEN_KEY_ENV_203\n"
            "}\n\n"
            "model WorkClaude {\n"
            "  api anthropic-messages\n"
            "  base_url https://api.anthropic.com\n"
            "  model claude-sonnet-4-5\n"
            "  api_key sk-mixed-case-claude\n"
            "}\n",
            encoding="utf-8",
        )
        app.reload_llm()
        active_before = app.llm
        dsl_before_broken = (user_cfg_dir / "models.dsl").read_text(encoding="utf-8")
        with pytest.raises(ValueError, match="API Key"):
            app.configure_model(
                preset="custom",
                name="broken_env",
                base_url="https://api.openai.com/v1",
                model="gpt-4o",
                api_key="",
            )
        assert app.llm is active_before
        assert isinstance(app.llm, ModelClient) and app.llm.profile.name == "deepseek"
        assert (user_cfg_dir / "models.dsl").read_text(encoding="utf-8") == dsl_before_broken

        # 7) 手写大小写混合别名（WorkClaude）留空 Key 更新：命中原槽位并保留原始大小写不分裂重复条目
        mixed_res = app.configure_model(
            preset="anthropic",
            name="WorkClaude",
            model="claude-opus-4-1",
            api_key="",
        )
        assert mixed_res["default"] == "WorkClaude"
        assert "WorkClaude" in mixed_res["models"]  # type: ignore[operator]
        assert "workclaude" not in mixed_res["models"]  # type: ignore[operator]
        assert isinstance(app.llm, ModelClient)
        assert app.llm.profile.name == "WorkClaude"
        assert app.llm.profile.model == "claude-opus-4-1"
        assert app.llm.profile.api_key == "sk-mixed-case-claude"
    finally:
        await app.aclose()


# 验证 save_model_setup 更新/新增单模型时无损保留其他已配置模型、自定义别名、高级字段与 consolidator/watch 角色槽位
async def test_save_model_setup_preserves_multimodel_and_role_slots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LLM_MODE", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("TEST_WATCH_QWEN_KEY", "sk-watch-env-secret")

    cfg_dir = tmp_path / "config"
    _write_tools_json(cfg_dir)
    user_cfg_dir = tmp_path / "data" / "config"
    user_cfg_dir.mkdir(parents=True, exist_ok=True)
    (user_cfg_dir / "models.dsl").write_text(
        "default deepseek-reasoner\n"
        "consolidator deepseek\n"
        "watch qwen\n\n"
        "model deepseek-reasoner {\n"
        "  api openai-reasoning\n"
        "  base_url https://api.deepseek.com/v1\n"
        "  model deepseek-reasoner\n"
        "  api_key sk-r1-keep\n"
        "  max_tokens 12000\n"
        "  context_window 65536\n"
        "  reasoning high\n"
        "}\n\n"
        "model deepseek {\n"
        "  base_url https://api.deepseek.com/v1\n"
        "  model deepseek-chat\n"
        "  api_key sk-ds-keep\n"
        "  temp 0.4\n"
        "  cache_retention long\n"
        "}\n\n"
        "model qwen {\n"
        "  base_url https://dashscope.aliyuncs.com/compatible-mode/v1\n"
        "  model qwen-plus\n"
        "  key_env TEST_WATCH_QWEN_KEY\n"
        "}\n\n"
        "model work_claude {\n"
        "  api anthropic-messages\n"
        "  base_url https://api.anthropic.com\n"
        "  model claude-sonnet-4-5\n"
        "  api_key sk-ant-keep\n"
        "  cache_retention long\n"
        "}\n",
        encoding="utf-8",
    )

    app = await build_app(
        data_root=tmp_path / "data",
        config_root=cfg_dir,
        user_config_dir=user_cfg_dir,
        project_root=REPO_ROOT,
        auto_consolidate=False,
        auto_compact=False,
    )
    try:
        # 1) 更新已有 deepseek 模型名且留空 Key：保留其余 3 个模型与 consolidator/watch 槽位，且保留原有 temp/cache_retention
        res_upd = app.configure_model(preset="deepseek", api_key="", model="deepseek-chat-latest")
        assert res_upd["default"] == "deepseek"
        assert res_upd["roles"] == {"consolidator": "deepseek", "watch": "qwen"}
        assert set(res_upd["models"].keys()) == {"deepseek-reasoner", "deepseek", "qwen", "work_claude"}  # type: ignore[union-attr]
        assert "sk-ds-keep" not in json.dumps(res_upd, ensure_ascii=False)
        assert "sk-r1-keep" not in json.dumps(res_upd, ensure_ascii=False)
        assert "sk-ant-keep" not in json.dumps(res_upd, ensure_ascii=False)

        reloaded_cfg = app.tools_config.load_models_config(user_cfg_dir)
        assert reloaded_cfg is not None
        assert reloaded_cfg.default == "deepseek"
        assert reloaded_cfg.roles == {"consolidator": "deepseek", "watch": "qwen"}
        assert reloaded_cfg.get_profile("deepseek").model == "deepseek-chat-latest"
        assert reloaded_cfg.get_profile("deepseek").api_key == "sk-ds-keep"
        assert reloaded_cfg.get_profile("deepseek").temperature == 0.4
        assert reloaded_cfg.get_profile("deepseek").cache_retention == "long"
        assert reloaded_cfg.get_profile("deepseek-reasoner").reasoning == "high"
        assert reloaded_cfg.get_profile("deepseek-reasoner").max_tokens == 12000
        assert reloaded_cfg.get_profile("qwen").key_env == "TEST_WATCH_QWEN_KEY"
        assert reloaded_cfg.get_profile("work_claude").api == "anthropic-messages"
        assert reloaded_cfg.get_profile("work_claude").api_key == "sk-ant-keep"
        assert isinstance(app.llm, ModelClient) and app.llm.profile.model == "deepseek-chat-latest"
        assert isinstance(app.consolidator.llm, ModelClient) and app.consolidator.llm.profile.model == "deepseek-chat-latest"
        assert isinstance(app.watch_llm, ModelClient) and app.watch_llm.profile.model == "qwen-plus"

        # 2) 新增第 5 个模型（openai）：所有既有模型与角色槽位无损保留，DSL 与 JSON 往返完全一致
        res_add = app.configure_model(preset="openai", api_key="sk-oa-added")
        assert res_add["default"] == "openai"
        assert res_add["roles"] == {"consolidator": "deepseek", "watch": "qwen"}
        assert set(res_add["models"].keys()) == {  # type: ignore[union-attr]
            "deepseek-reasoner",
            "deepseek",
            "qwen",
            "work_claude",
            "openai",
        }
        assert stat.S_IMODE((user_cfg_dir / "models.dsl").stat().st_mode) == 0o600
        assert stat.S_IMODE((user_cfg_dir / "models.json").stat().st_mode) == 0o600
        from_dsl = app.tools_config.load_models_config(user_cfg_dir)
        from_json = ModelsConfig.from_dict(json.loads((user_cfg_dir / "models.json").read_text(encoding="utf-8")))
        assert from_dsl == from_json
        assert "sk-watch-env-secret" not in (user_cfg_dir / "models.dsl").read_text(encoding="utf-8")

        # 3) 仅有 models.json（无 models.dsl）时，save_model_setup 也能无损读取并合并保留
        json_only_dir = tmp_path / "json_only_cfg"
        json_only_dir.mkdir()
        (json_only_dir / "models.json").write_text(
            (user_cfg_dir / "models.json").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        merged_from_json = app.tools_config.save_model_setup(
            json_only_dir,
            preset="ollama",
            model="qwen2.5:14b",
        )
        assert merged_from_json.default == "ollama"
        assert merged_from_json.roles == {"consolidator": "deepseek", "watch": "qwen"}
        assert {"deepseek-reasoner", "deepseek", "qwen", "work_claude", "openai", "ollama"} == set(
            merged_from_json.models.keys()
        )
    finally:
        await app.aclose()


# 验证 POST /api/models/switch 鉴权/CSRF/415/400/404 门禁、无损持久化默认模型、热切运行态与零密钥泄漏
async def test_web_api_models_switch_auth_persistence_and_redaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LLM_MODE", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("MISSING_KEY_ENV_203", raising=False)

    cfg_dir = tmp_path / "config"
    _write_tools_json(cfg_dir)
    user_cfg_dir = tmp_path / "data" / "config"
    user_cfg_dir.mkdir(parents=True, exist_ok=True)
    (user_cfg_dir / "models.dsl").write_text(
        "default deepseek\n"
        "consolidator deepseek\n"
        "watch qwen\n\n"
        "model deepseek {\n"
        "  base_url https://api.deepseek.com/v1\n"
        "  model deepseek-chat\n"
        "  api_key sk-ds-switch-secret\n"
        "}\n\n"
        "model qwen {\n"
        "  base_url https://dashscope.aliyuncs.com/compatible-mode/v1\n"
        "  model qwen-plus\n"
        "  api_key sk-qwen-switch-secret\n"
        "}\n\n"
        "model broken_env {\n"
        "  base_url https://api.openai.com/v1\n"
        "  model gpt-4o-mini\n"
        "  key_env MISSING_KEY_ENV_203\n"
        "}\n",
        encoding="utf-8",
    )

    app = await build_app(
        data_root=tmp_path / "data",
        config_root=cfg_dir,
        user_config_dir=user_cfg_dir,
        project_root=REPO_ROOT,
        auto_consolidate=False,
        auto_compact=False,
    )
    runtime = AssistantRuntime(app, start_scheduler=False, start_watchman=False, start_idle_consolidator=False)
    web = WebChannel(runtime, host="127.0.0.1", port=0, auth_token="tok-switch-203", serve_http=False)
    runtime.register_channel(web)
    seen_model_events: list[StateChanged] = []
    runtime.bus.subscribe(
        StateChanged,
        lambda ev: seen_model_events.append(ev) if isinstance(ev, StateChanged) and ev.scope == "models" else None,
    )

    await runtime.start()
    try:
        transport = httpx.ASGITransport(app=web.asgi_app)
        auth_hdr = {"Authorization": "Bearer tok-switch-203"}
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            # 1) 安全门禁：未鉴权 401、跨源 403、非 JSON 415
            assert (await client.post("/api/models/switch", json={"model": "qwen"})).status_code == 401
            assert (
                await client.post(
                    "/api/models/switch",
                    json={"model": "qwen"},
                    headers={**auth_hdr, "Origin": "https://evil.example"},
                )
            ).status_code == 403
            assert (
                await client.post(
                    "/api/models/switch",
                    content=b'{"model":"qwen"}',
                    headers={**auth_hdr, "Content-Type": "text/plain"},
                )
            ).status_code == 415

            # 2) 非法请求体 400、不存在模型 404、缺可用密钥模型 400（均不篡改当前运行模型与磁盘文件）
            for bad_body in ({}, {"model": ""}, {"model": "   "}, {"model": 123}, {"model": None}):
                r_bad = await client.post("/api/models/switch", json=bad_body, headers=auth_hdr)
                assert r_bad.status_code == 400

            r_404 = await client.post("/api/models/switch", json={"model": "nonexistent"}, headers=auth_hdr)
            assert r_404.status_code == 404

            r_nokey = await client.post("/api/models/switch", json={"model": "broken_env"}, headers=auth_hdr)
            assert r_nokey.status_code == 400
            assert isinstance(app.llm, ModelClient) and app.llm.profile.name == "deepseek"

            # 3) 正常热切换至 qwen：实时生效、无损持久化全部模型与角色槽位、广播 models 事件且零密钥泄漏
            r_ok = await client.post("/api/models/switch", json={"model": "qwen"}, headers=auth_hdr)
            assert r_ok.status_code == 200
            for secret in ("sk-ds-switch-secret", "sk-qwen-switch-secret"):
                assert secret not in r_ok.text
            data = r_ok.json()
            assert data["ok"] is True
            assert data["default"] == "qwen"
            assert data["configured"]["default"] == "qwen"
            assert data["configured"]["roles"] == {"consolidator": "deepseek", "watch": "qwen"}
            assert set(data["configured"]["models"].keys()) == {"deepseek", "qwen", "broken_env"}
            assert data["status"]["active_model"]["alias"] == "qwen"
            assert data["status"]["active_model"]["model"] == "qwen-plus"
            assert isinstance(app.llm, ModelClient) and app.llm.profile.name == "qwen"
            assert len(seen_model_events) == 1

            # GET /api/models 与 GET /api/status 零明文密钥且同步反映新默认模型
            r_models = await client.get("/api/models", headers=auth_hdr)
            assert r_models.status_code == 200
            assert "sk-ds-switch-secret" not in r_models.text and "sk-qwen-switch-secret" not in r_models.text
            assert r_models.json()["configured"]["default"] == "qwen"
            assert r_models.json()["active_model"]["alias"] == "qwen"

            # 4) 验证持久化后重启直接加载 qwen 为默认模型，且 consolidator/watch 槽位完整保留
            restarted = await build_app(
                data_root=tmp_path / "data",
                config_root=cfg_dir,
                user_config_dir=user_cfg_dir,
                project_root=REPO_ROOT,
                auto_consolidate=False,
                auto_compact=False,
            )
            try:
                assert isinstance(restarted.llm, ModelClient)
                assert restarted.llm.profile.name == "qwen"
                assert restarted.llm.profile.model == "qwen-plus"
                assert isinstance(restarted.consolidator.llm, ModelClient)
                assert restarted.consolidator.llm.profile.name == "deepseek"
                assert isinstance(restarted.watch_llm, ModelClient)
                assert restarted.watch_llm.profile.name == "qwen"
            finally:
                await restarted.aclose()
    finally:
        await runtime.aclose(timeout=3.0)


# 验证 AssistantRuntime.reconfigure_watchman 与 POST /api/telegram/setup 真热重载、防双任务泄漏、非法参数隔离与停机收敛
async def test_runtime_reconfigure_watchman_and_telegram_setup_hot_reload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LLM_MODE", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    # 模拟纯异步回环 Telegram Bot API（供 /api/telegram/setup 启动探测）
    async def _mock_tg_api(request: Request) -> Response:
        if request.url.path.endswith("/getMe"):
            return JSONResponse({"ok": True, "result": {"id": 99, "username": "watch_reload_bot"}})
        return JSONResponse({"ok": True, "result": []})

    tg_mock_app = Starlette(routes=[Route("/{path:path}", _mock_tg_api, methods=["POST"])])

    cfg_dir = tmp_path / "config"
    _write_tools_json(cfg_dir)
    user_cfg_dir = tmp_path / "data" / "config"

    app = await build_app(
        data_root=tmp_path / "data",
        config_root=cfg_dir,
        user_config_dir=user_cfg_dir,
        project_root=REPO_ROOT,
        auto_consolidate=False,
        auto_compact=False,
    )
    runtime = AssistantRuntime(
        app,
        watch_interval=0.0,
        watch_policy=WatchmanPolicy(max_wakes_per_day=5, daily_review_time="21:30"),
        enable_watch_probes=False,
        start_scheduler=False,
        start_watchman=False,
        start_idle_consolidator=False,
    )
    web = WebChannel(
        runtime,
        host="127.0.0.1",
        port=0,
        proactive_enabled=True,
        serve_http=False,
    )
    runtime.register_channel(web)

    watch_events: list[StateChanged] = []
    runtime.bus.subscribe(
        StateChanged,
        lambda ev: watch_events.append(ev) if isinstance(ev, StateChanged) and ev.scope == "watch" else None,
    )

    async with _run_loopback_asgi(tg_mock_app) as tg_api_base:
        await runtime.start()
        try:
            # 1) 初始 watch_interval=0：未启动巡检服务，活跃任务数严格为 0
            assert runtime.watchman_service is None
            assert len(_active_watchman_tasks()) == 0
            assert runtime.watchman_engine.policy.daily_review_time == "21:30"
            assert runtime.watchman_engine.policy.max_wakes_per_day == 5

            # 2) 非法参数必须在生效前拦截，且原运行态零污染
            for bad_kwargs in (
                {"watch_interval": -1.0},
                {"watch_interval": True},
                {"daily_review_time": "25:99"},
                {"watch_max_wakes": -1},
                {"watch_max_wakes": True},
                {"enable_watch_probes": "yes"},
            ):
                with pytest.raises(ValueError):
                    await runtime.reconfigure_watchman(**bad_kwargs)  # type: ignore[arg-type]
            assert runtime.watchman_service is None
            assert runtime.watchman_engine.policy.daily_review_time == "21:30"
            assert runtime.watchman_engine.policy.max_wakes_per_day == 5
            assert len(_active_watchman_tasks()) == 0

            # 3) 热启动 WatchmanService（0 -> 30s），验证策略与任务数严格为 1
            snap_on = await runtime.reconfigure_watchman(
                watch_interval=30.0,
                daily_review_time="22:10",
                watch_max_wakes=7,
                enable_watch_probes=True,
            )
            assert snap_on["running"] is True
            assert snap_on["watch_interval"] == 30.0
            assert snap_on["daily_review_time"] == "22:10"
            assert snap_on["watch_max_wakes"] == 7
            assert snap_on["enable_watch_probes"] is True
            assert runtime.watchman_service is not None and runtime.watchman_service.is_running is True
            assert runtime.watchman_service.poll_interval == 30.0
            assert runtime.watchman_service.enable_probes is True
            assert runtime.watchman_engine.policy.daily_review_time == "22:10"
            assert runtime.watchman_engine.policy.max_wakes_per_day == 7
            assert len(_active_watchman_tasks()) == 1

            # 4) 连续与并发反复 reconfigure：彻底杜绝双后台任务泄漏
            first_svc = runtime.watchman_service
            await runtime.reconfigure_watchman(watch_interval=60.0)
            assert first_svc.is_running is False
            assert runtime.watchman_service is not None and runtime.watchman_service is not first_svc
            assert runtime.watchman_service.poll_interval == 60.0
            assert len(_active_watchman_tasks()) == 1

            await asyncio.gather(
                runtime.reconfigure_watchman(watch_interval=45.0, watch_max_wakes=4),
                runtime.reconfigure_watchman(watch_interval=90.0, watch_max_wakes=6),
                runtime.reconfigure_watchman(watch_interval=120.0, daily_review_time="20:30"),
            )
            assert runtime.watchman_service is not None and runtime.watchman_service.is_running is True
            assert len(_active_watchman_tasks()) == 1

            # 仅改策略不改周期/探针：原子热更新 policy，不额外拉起任务
            same_svc = runtime.watchman_service
            await runtime.reconfigure_watchman(daily_review_time="", watch_max_wakes=2)
            assert runtime.watchman_service is same_svc
            assert runtime.watchman_engine.policy.daily_review_time == ""
            assert runtime.watchman_engine.policy.max_wakes_per_day == 2
            review_disabled = await runtime.watchman_engine.maybe_run_daily_review(
                now=datetime(2026, 12, 10, 21, 40, tzinfo=SHANGHAI_TZ)
            )
            assert review_disabled.status == "disabled"
            assert len(_active_watchman_tasks()) == 1

            # 热停止（>0 -> 0）
            snap_off = await runtime.reconfigure_watchman(watch_interval=0.0)
            assert snap_off["running"] is False
            assert runtime.watchman_service is None
            assert len(_active_watchman_tasks()) == 0

            # 5) 通过 POST /api/telegram/setup 端到端触发值班真热重载，校验 /api/status 与 /api/watch 实时反映
            transport = httpx.ASGITransport(app=web.asgi_app)
            secret_tok = "123456:WATCH-RELOAD-BOT-SECRET"
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
                r_setup = await client.post(
                    "/api/telegram/setup",
                    json={
                        "bot_token": secret_tok,
                        "allowed_chat_id": "556677",
                        "api_base": tg_api_base,
                        "enabled": True,
                        "watch_interval": 180,
                        "daily_review_time": "22:45",
                        "watch_max_wakes": 9,
                        "enable_watch_probes": True,
                    },
                )
                assert r_setup.status_code == 200 and secret_tok not in r_setup.text
                assert r_setup.json()["watchman"]["running"] is True
                assert r_setup.json()["watchman"]["watch_interval"] == 180.0
                assert r_setup.json()["watchman"]["daily_review_time"] == "22:45"
                assert r_setup.json()["watchman"]["watch_max_wakes"] == 9
                assert r_setup.json()["watchman"]["enable_watch_probes"] is True
                assert runtime.watchman_service is not None and runtime.watchman_service.is_running is True
                assert runtime.watchman_service.poll_interval == 180.0
                assert runtime.watchman_service.enable_probes is True
                assert runtime.watchman_engine.policy.daily_review_time == "22:45"
                assert runtime.watchman_engine.policy.max_wakes_per_day == 9
                assert len(_active_watchman_tasks()) == 1

                r_status = await client.get("/api/status")
                assert r_status.status_code == 200
                st_json = r_status.json()
                assert st_json["runtime"]["watchman_running"] is True
                assert st_json["watchman"]["running"] is True
                assert st_json["watchman"]["watch_interval"] == 180.0
                assert st_json["watchman"]["daily_review_time"] == "22:45"
                assert st_json["watchman"]["watch_max_wakes"] == 9
                assert st_json["watchman"]["enable_watch_probes"] is True

                r_watch = await client.get("/api/watch")
                assert r_watch.status_code == 200
                w_json = r_watch.json()
                assert w_json["watchman"]["running"] is True
                assert w_json["watchman"]["watch_interval"] == 180.0
                assert w_json["watchman"]["daily_review_time"] == "22:45"
                assert w_json["watchman"]["watch_max_wakes"] == 9
                assert w_json["watchman"]["enable_watch_probes"] is True

                # 非法值班参数经 /api/telegram/setup 拦截（400），原磁盘配置与运行中值班策略纹丝不动
                r_bad_tg = await client.post(
                    "/api/telegram/setup",
                    json={
                        "bot_token": "",
                        "watch_interval": -10,
                        "daily_review_time": "29:99",
                    },
                )
                assert r_bad_tg.status_code == 400 and secret_tok not in r_bad_tg.text
                disk_cfg = load_telegram_config(user_cfg_dir / "telegram.json")
                assert disk_cfg is not None and disk_cfg.watch_interval == 180.0 and disk_cfg.daily_review_time == "22:45"
                assert runtime.watchman_service is not None and runtime.watchman_service.poll_interval == 180.0
                assert len(_active_watchman_tasks()) == 1

                # 再次保存 watch_interval=0 关闭值班巡检，任务立即归零，/api/status 与 /api/watch 实时同步
                r_stop = await client.post(
                    "/api/telegram/setup",
                    json={
                        "bot_token": "",
                        "watch_interval": 0,
                        "daily_review_time": "21:15",
                        "watch_max_wakes": 3,
                        "enable_watch_probes": False,
                    },
                )
                assert r_stop.status_code == 200 and secret_tok not in r_stop.text
                assert runtime.watchman_service is None
                assert len(_active_watchman_tasks()) == 0
                assert runtime.watchman_engine.policy.daily_review_time == "21:15"
                assert runtime.watchman_engine.policy.max_wakes_per_day == 3

                st_after = (await client.get("/api/status")).json()
                w_after = (await client.get("/api/watch")).json()
                assert st_after["runtime"]["watchman_running"] is False
                assert st_after["watchman"]["running"] is False
                assert st_after["watchman"]["watch_interval"] == 0.0
                assert w_after["watchman"]["running"] is False
                assert w_after["watchman"]["daily_review_time"] == "21:15"
                assert w_after["watchman"]["watch_max_wakes"] == 3
                assert w_after["watchman"]["enable_watch_probes"] is False

                # 重新开启后再停机 aclose()，确认干净收敛零残留且停机后禁止再热重载
                await client.post(
                    "/api/telegram/setup",
                    json={"bot_token": "", "watch_interval": 240, "enable_watch_probes": False},
                )
                assert len(_active_watchman_tasks()) == 1
        finally:
            await runtime.aclose(timeout=3.0)

    assert len(_active_watchman_tasks()) == 0
    with pytest.raises(RuntimeError, match="已关闭"):
        await runtime.reconfigure_watchman(watch_interval=30.0)


# 验证 ConfigReloadRequested(scope="watch") 接入外部 watch_config_loader 时触发真热重载
async def test_config_reload_watch_event_invokes_watchman_reconfigure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LLM_MODE", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    cfg_dir = tmp_path / "config"
    _write_tools_json(cfg_dir)
    app = await build_app(
        data_root=tmp_path / "data",
        config_root=cfg_dir,
        project_root=REPO_ROOT,
        auto_consolidate=False,
        auto_compact=False,
    )
    dynamic_cfg: dict[str, object] = {
        "watch_interval": 75.0,
        "daily_review_time": "20:05",
        "watch_max_wakes": 4,
        "enable_watch_probes": True,
    }
    runtime = AssistantRuntime(
        app,
        watch_interval=0.0,
        start_scheduler=False,
        start_watchman=False,
        start_idle_consolidator=False,
        watch_config_loader=lambda: dict(dynamic_cfg),
    )
    await runtime.start()
    try:
        assert runtime.watchman_service is None
        await runtime.bus.publish(ConfigReloadRequested(scope="watch", reason="disk_updated"))
        assert runtime.watchman_service is not None and runtime.watchman_service.is_running is True
        assert runtime.watchman_service.poll_interval == 75.0
        assert runtime.watchman_service.enable_probes is True
        assert runtime.watchman_engine.policy.daily_review_time == "20:05"
        assert runtime.watchman_engine.policy.max_wakes_per_day == 4
        assert len(_active_watchman_tasks()) == 1

        dynamic_cfg["watch_interval"] = 0.0
        await runtime.bus.publish(ConfigReloadRequested(scope="watch", reason="disable"))
        assert runtime.watchman_service is None
        assert len(_active_watchman_tasks()) == 0
    finally:
        await runtime.aclose(timeout=3.0)
    assert len(_active_watchman_tasks()) == 0


# 验证并发部分 reconfigure_watchman 零 Lost Update，以及并发 runtime.aclose() 必等在途停机服务完全收敛零残留任务
async def test_reconfigure_watchman_concurrent_partial_updates_and_aclose_race(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LLM_MODE", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    cfg_dir = tmp_path / "config"
    _write_tools_json(cfg_dir)
    app = await build_app(
        data_root=tmp_path / "data",
        config_root=cfg_dir,
        project_root=REPO_ROOT,
        auto_consolidate=False,
        auto_compact=False,
    )
    runtime = AssistantRuntime(
        app,
        watch_interval=5.0,
        watch_policy=WatchmanPolicy(max_wakes_per_day=5, daily_review_time="21:30"),
        enable_watch_probes=False,
        start_scheduler=False,
        start_watchman=True,
        start_idle_consolidator=False,
    )
    await runtime.start()
    release_first = asyncio.Event()
    release_second = asyncio.Event()
    try:
        # 1) 并发部分更新零 Lost Update：t1 仅改 watch_interval=10.0（在锁内停旧挂起），t2 并发仅改 policy=(22:45, 9)
        first_svc = runtime.watchman_service
        assert first_svc is not None
        orig_first_aclose = first_svc.aclose
        entered_first = asyncio.Event()

        # 确定性门控 old_service.aclose，精准复现锁内停旧期间的并发部分更新窗口
        async def _gated_first_aclose(*, timeout: float = 5.0) -> None:
            entered_first.set()
            await release_first.wait()
            await orig_first_aclose(timeout=timeout)

        monkeypatch.setattr(first_svc, "aclose", _gated_first_aclose)
        t1 = asyncio.create_task(runtime.reconfigure_watchman(watch_interval=10.0))
        await asyncio.wait_for(entered_first.wait(), timeout=2.0)

        t2 = asyncio.create_task(
            runtime.reconfigure_watchman(daily_review_time="22:45", watch_max_wakes=9)
        )
        await asyncio.sleep(0)
        assert not t2.done()
        release_first.set()
        await asyncio.gather(t1, t2)

        snap_after = runtime.watchman_status_snapshot()
        assert snap_after["watch_interval"] == 10.0
        assert snap_after["daily_review_time"] == "22:45"
        assert snap_after["watch_max_wakes"] == 9
        assert snap_after["running"] is True
        assert runtime.watchman_service is not None and runtime.watchman_service.poll_interval == 10.0
        assert len(_active_watchman_tasks()) == 1

        # 2) 并发停机竞态：reconfigure_watchman 停旧期间触发 runtime.aclose()，aclose 必须等旧服务彻底停稳后才返回
        second_svc = runtime.watchman_service
        assert second_svc is not None
        orig_second_aclose = second_svc.aclose
        entered_second = asyncio.Event()
        second_aclose_finished = False

        # 确定性门控第二次停旧，验证并发 aclose() 不会因 self.watchman_service=None 提前返回遗留活任务
        async def _gated_second_aclose(*, timeout: float = 5.0) -> None:
            nonlocal second_aclose_finished
            entered_second.set()
            await release_second.wait()
            await orig_second_aclose(timeout=timeout)
            second_aclose_finished = True

        monkeypatch.setattr(second_svc, "aclose", _gated_second_aclose)
        orig_app_aclose = app.aclose
        app_aclose_saw_watchman_done = False

        # 验证 LIFO 停机顺序：进入 AssistantApp.aclose 前，在途停机的 WatchmanService 必须已完全收敛
        async def _checked_app_aclose(*, consolidation_timeout: float = 10.0) -> None:
            nonlocal app_aclose_saw_watchman_done
            app_aclose_saw_watchman_done = second_aclose_finished
            assert second_aclose_finished is True, "必须先等在途 WatchmanService 彻底停稳，再关闭 AssistantApp"
            await orig_app_aclose(consolidation_timeout=consolidation_timeout)

        monkeypatch.setattr(app, "aclose", _checked_app_aclose)
        reconf_task = asyncio.create_task(runtime.reconfigure_watchman(watch_interval=20.0))
        await asyncio.wait_for(entered_second.wait(), timeout=2.0)

        close_task = asyncio.create_task(runtime.aclose(timeout=5.0))
        done, _ = await asyncio.wait({close_task}, timeout=0.05)
        assert not done, "runtime.aclose() 不得在 old_service 尚未停稳时提前返回"

        release_second.set()
        await asyncio.wait_for(close_task, timeout=3.0)
        assert second_aclose_finished is True
        assert app_aclose_saw_watchman_done is True
        assert second_svc.is_running is False
        assert len(_active_watchman_tasks()) == 0
        with pytest.raises(RuntimeError, match="已关闭"):
            await reconf_task
    finally:
        release_first.set()
        release_second.set()
        await runtime.aclose(timeout=3.0)
    assert len(_active_watchman_tasks()) == 0


# 验证 WebChannel 实际下发的单文件页面中模型胶囊快捷切换菜单纯 DOM API 渲染（零 innerHTML、防 XSS、角色徽标、激活高亮与防重复提交禁用态）
async def test_web_ui_model_quick_switch_dom_contract_and_zero_xss(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "config"
    _write_tools_json(cfg_dir)
    app = await build_app(
        data_root=tmp_path / "data",
        config_root=cfg_dir,
        project_root=REPO_ROOT,
        auto_consolidate=False,
        auto_compact=False,
    )
    runtime = AssistantRuntime(app, start_scheduler=False, start_watchman=False, start_idle_consolidator=False)
    web = WebChannel(runtime, host="127.0.0.1", port=0, serve_http=False)
    runtime.register_channel(web)
    await runtime.start()
    try:
        transport = httpx.ASGITransport(app=web.asgi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            resp = await client.get("/")
            assert resp.status_code == 200
            html = resp.text
    finally:
        await runtime.aclose(timeout=3.0)

    for marker in (
        "modelQuickWrap",
        "modelQuickPopover",
        "modelQuickList",
        "btnModelQuickConfig",
        "/api/models/switch",
        "renderModelQuickMenuItems",
        "handleQuickModelSwitch",
        "tgWatchMaxWakesInput",
        "tgEnableProbesInput",
        "watchRuntimeStatusPill",
    ):
        assert marker in html

    if shutil.which("node") is None:
        pytest.skip("本机未安装 node，跳过模型胶囊菜单纯函数验证")

    script_match = re.search(r"<script>([\s\S]*)</script>", html)
    assert script_match is not None
    full_js = script_match.group(1)
    chk = subprocess.run(["node", "--check"], input=full_js, capture_output=True, text=True, check=False)
    assert chk.returncode == 0, f"web_ui.html JS 语法错误：{chk.stderr}"

    fn_start = full_js.index("function renderModelQuickMenuItems(")
    fn_end = full_js.index("function setModelQuickMessage(")
    fn_code = full_js[fn_start:fn_end]

    node_script = f"""
const assert = require("node:assert/strict");
function makeElement(tag) {{
  return {{
    tagName: tag.toUpperCase(),
    type: "",
    className: "",
    _text: "",
    get textContent() {{ return this._text; }},
    set textContent(v) {{ this._text = String(v); if (this._text === "") this.children = []; }},
    innerHTML: "",
    title: "",
    disabled: false,
    attrs: {{}},
    children: [],
    listeners: {{}},
    setAttribute(k, v) {{ this.attrs[k] = String(v); }},
    getAttribute(k) {{ return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null; }},
    appendChild(c) {{ this.children.push(c); return c; }},
    addEventListener(ev, fn) {{ this.listeners[ev] = fn; }},
  }};
}}
const document = {{ createElement: makeElement }};
{fn_code}

const listEl = makeElement("div");
const picked = [];
const count = renderModelQuickMenuItems(
  listEl,
  {{
    configured: {{
      default: "deepseek",
      roles: {{ consolidator: "deepseek", watch: "xss<img src=x onerror=alert(1)>" }},
      models: {{
        deepseek: {{ model: "deepseek-chat", api: "openai-completions", api_key_configured: true }},
        "xss<img src=x onerror=alert(1)>": {{ model: "<script>evil()</script>", api: "openai-completions", api_key_configured: true }},
      }},
    }},
  }},
  {{ activeAlias: "deepseek", switching: false, onSelect: (a) => picked.push(a) }}
);
assert.equal(count, 2);
assert.equal(listEl.children.length, 2);
assert.equal(listEl.children[0].attrs["aria-checked"], "true");
assert(listEl.children[0].className.includes("active"));
assert.equal(listEl.children[1].attrs["aria-checked"], "false");
assert.equal(listEl.children[1].disabled, false);

// 确认整个菜单子树零 innerHTML 写入（绝对纯 DOM API 防 XSS）
function assertNoInnerHtml(node) {{
  assert.equal(node.innerHTML, "", "model quick menu must never use innerHTML");
  for (const ch of node.children) assertNoInnerHtml(ch);
}}
assertNoInnerHtml(listEl);

listEl.children[1].listeners.click({{ stopPropagation() {{}} }});
assert.deepEqual(picked, ["xss<img src=x onerror=alert(1)>"]);

// 切换进行中必须禁用全部选项防重复提交
renderModelQuickMenuItems(
  listEl,
  {{
    configured: {{
      default: "deepseek",
      roles: {{}},
      models: {{ deepseek: {{ model: "deepseek-chat", api: "openai-completions" }} }},
    }},
  }},
  {{ activeAlias: "deepseek", switching: true }}
);
assert.equal(listEl.children[0].disabled, true);
console.log("MODEL_QUICK_MENU_DOM_OK");
"""
    proc = subprocess.run(["node", "-e", node_script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0 and "MODEL_QUICK_MENU_DOM_OK" in proc.stdout, proc.stderr


# 验证纯网页用户（无 Telegram Bot Token / chat_id 且 enabled=False）可修改并热重载值班参数、0600 落盘重启持久，同时启用 Telegram 或测试连接缺凭据仍必返 400
async def test_web_only_watchman_setup_without_telegram_token_persists_across_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import stat

    from personal_assistant.assistant.channels.telegram import TelegramChannel
    from personal_assistant.assistant.channels.telegram_config import load_telegram_config

    monkeypatch.delenv("LLM_MODE", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_ALLOWED_CHAT_ID", raising=False)

    cfg_dir = tmp_path / "config"
    _write_tools_json(cfg_dir)
    data_root = tmp_path / "data"
    user_cfg_dir = data_root / "config"

    app1 = await build_app(
        data_root=data_root,
        config_root=cfg_dir,
        user_config_dir=user_cfg_dir,
        project_root=REPO_ROOT,
        auto_consolidate=False,
        auto_compact=False,
    )
    tg1 = TelegramChannel.from_app(app1)
    assert tg1.config is None
    runtime1 = AssistantRuntime(
        app1,
        watch_interval=0.0,
        start_scheduler=False,
        start_watchman=False,
        start_idle_consolidator=False,
    )
    web1 = WebChannel(runtime1, host="127.0.0.1", port=0, proactive_enabled=True, serve_http=False)
    runtime1.register_channel(web1)
    runtime1.register_channel(tg1)
    await runtime1.start()
    try:
        transport = httpx.ASGITransport(app=web1.asgi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            # 1) 纯网页用户未配 Telegram（enabled=False）修改值班参数 -> 200 并立即热启动值班巡检
            r_save = await client.post(
                "/api/telegram/setup",
                json={
                    "bot_token": "",
                    "allowed_chat_id": "",
                    "enabled": False,
                    "watch_interval": 90,
                    "daily_review_time": "22:15",
                    "watch_max_wakes": 7,
                    "enable_watch_probes": True,
                },
            )
            assert r_save.status_code == 200, f"纯网页修改值班参数失败：{r_save.status_code} {r_save.text}"
            body = r_save.json()
            assert body["ok"] is True
            assert body["telegram"]["state"] == "not_configured"
            assert body["telegram"]["config_redacted"]["token_configured"] is False
            assert body["telegram"]["config_redacted"]["watch_interval"] == 90.0
            assert body["watchman"]["running"] is True
            assert body["watchman"]["watch_interval"] == 90.0
            assert body["watchman"]["daily_review_time"] == "22:15"
            assert body["watchman"]["watch_max_wakes"] == 7
            assert body["watchman"]["enable_watch_probes"] is True
            assert len(_active_watchman_tasks()) == 1

            tg_file = user_cfg_dir / "telegram.json"
            assert tg_file.is_file()
            assert stat.S_IMODE(tg_file.stat().st_mode) == 0o600

            # GET /api/telegram、/api/status 与 /api/watch 全部同步
            r_tg = await client.get("/api/telegram")
            assert r_tg.status_code == 200
            assert r_tg.json()["state"] == "not_configured"
            assert r_tg.json()["watch_interval"] == 90.0
            assert r_tg.json()["daily_review_time"] == "22:15"
            assert r_tg.json()["config_redacted"]["watch_max_wakes"] == 7
            assert r_tg.json()["config_redacted"]["enable_watch_probes"] is True

            r_watch = await client.get("/api/watch")
            assert r_watch.status_code == 200
            assert r_watch.json()["watchman"]["running"] is True
            assert r_watch.json()["watchman"]["watch_interval"] == 90.0

            # 2) 安全回归：试图启用 Telegram (enabled=True) 或测试连接却缺凭据必须依然返回 400
            r_enable_no_tok = await client.post(
                "/api/telegram/setup",
                json={"bot_token": "", "allowed_chat_id": "", "enabled": True, "watch_interval": 60},
            )
            assert r_enable_no_tok.status_code == 400
            assert "TELEGRAM_BOT_TOKEN" in r_enable_no_tok.text

            r_bad_chat = await client.post(
                "/api/telegram/setup",
                json={"bot_token": "", "allowed_chat_id": "not_num", "enabled": False, "watch_interval": 60},
            )
            assert r_bad_chat.status_code == 400

            r_test_no_tok = await client.post("/api/telegram/test", json={"bot_token": ""})
            assert r_test_no_tok.status_code == 400

            r_detect_no_tok = await client.post("/api/telegram/detect-chat-id", json={"bot_token": ""})
            assert r_detect_no_tok.status_code == 400

            # 校验安全拒绝未破坏已生效的值班策略
            assert runtime1.watchman_service is not None and runtime1.watchman_service.poll_interval == 90.0
    finally:
        await runtime1.aclose(timeout=3.0)
    assert len(_active_watchman_tasks()) == 0

    # 3) 模拟重启：TelegramChannel.from_app 与 load_telegram_config 准确读回值班策略，且绝不误认空 telegram: 会话
    app2 = await build_app(
        data_root=data_root,
        config_root=cfg_dir,
        user_config_dir=user_cfg_dir,
        project_root=REPO_ROOT,
        auto_consolidate=False,
        auto_compact=False,
    )
    tg2 = TelegramChannel.from_app(app2)
    loaded = load_telegram_config(user_cfg_dir / "telegram.json")
    assert loaded is not None and tg2.config == loaded
    assert loaded.enabled is False and loaded.bot_token == "" and loaded.allowed_chat_id == ""
    assert loaded.chat_id == "" and loaded.secret_values() == ()
    assert loaded.watch_interval == 90.0
    assert loaded.daily_review_time == "22:15"
    assert loaded.watch_max_wakes == 7
    assert loaded.enable_watch_probes is True
    assert tg2.primary_chat_id == ""
    assert tg2.owns("") is False and tg2.owns("telegram:") is False

    runtime2 = AssistantRuntime(
        app2,
        watch_interval=loaded.watch_interval,
        watch_policy=loaded.to_watch_policy(),
        enable_watch_probes=loaded.enable_watch_probes,
        start_scheduler=False,
        start_watchman=loaded.watch_interval > 0.0,
        start_idle_consolidator=False,
    )
    runtime2.register_channel(tg2)
    await runtime2.start()
    try:
        assert tg2.is_ready() is False
        assert tg2.status_snapshot()["state"] == "not_configured"
        assert runtime2.watchman_service is not None and runtime2.watchman_service.is_running is True
        assert runtime2.watchman_service.poll_interval == 90.0
        assert runtime2.watchman_service.enable_probes is True
        assert runtime2.watchman_engine.policy.daily_review_time == "22:15"
        assert runtime2.watchman_engine.policy.max_wakes_per_day == 7
    finally:
        await runtime2.aclose(timeout=3.0)
