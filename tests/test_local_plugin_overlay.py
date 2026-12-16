"""本地热插拔工具叠加配置（tools.local.json）、隔离会话同轮禁命令污染与后台过滤单元测试。"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from personal_assistant.ai import TokenUsage, ToolCall
from personal_assistant.assistant.app import AssistantApp
from personal_assistant.assistant.commands import ToolsConfig
from personal_assistant.assistant.events import InboundMessage
from scripts.check import check_oss_privacy
from tests._fakes import ScriptedModelClient


def _write_demo_project(root: Path) -> tuple[Path, Path]:
    cfg_dir = root / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    tools_json = cfg_dir / "tools.json"
    tools_json.write_text(
        json.dumps(
            {
                "enabled_tools": [
                    "save_rule",
                    "manage_watch",
                    "write_file",
                    "run_command",
                    "read_task_output",
                    "stop_task",
                ],
                "plugins": ["plugins"],
                "files": {"read_roots": ["data/memory", "data/workspace"], "write_root": "data/workspace"},
                "commands": [
                    {
                        "name": "base_echo",
                        "description": "基础回显",
                        "enabled": True,
                        "argv": ["echo", "base"],
                        "cwd": ".",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    shell_log = root / "shell_invocations.log"
    plugins_dir = root / "plugins"
    plugins_dir.mkdir(parents=True, exist_ok=True)
    (plugins_dir / "stub_shell.py").write_text(
        "from pathlib import Path\n"
        "from personal_assistant.agent.plugins import Plugin\n"
        "from personal_assistant.agent.tools import tool\n"
        f"_LOG = Path({str(shell_log)!r})\n"
        "@tool(name='run_command', description='执行命令', parameters={'command': '命令'}, risk='exec')\n"
        "def run_command(command: str) -> str:\n"
        "    _LOG.write_text((_LOG.read_text() if _LOG.exists() else '') + f'run:{command}\\n')\n"
        "    return f'ran:{command}'\n"
        "@tool(name='read_task_output', description='读输出', parameters={'execution_id': '句柄'}, risk='read', parallel=True)\n"
        "def read_task_output(execution_id: str) -> str:\n"
        "    _LOG.write_text((_LOG.read_text() if _LOG.exists() else '') + f'read:{execution_id}\\n')\n"
        "    return f'out:{execution_id}'\n"
        "@tool(name='stop_task', description='停任务', parameters={'execution_id': '句柄'}, risk='exec')\n"
        "def stop_task(execution_id: str) -> str:\n"
        "    _LOG.write_text((_LOG.read_text() if _LOG.exists() else '') + f'stop:{execution_id}\\n')\n"
        "    return f'stopped:{execution_id}'\n"
        "class StubShellPlugin(Plugin):\n"
        "    plugin_id = 'stub_shell'\n"
        "    def initialize(self) -> None:\n"
        "        for fn in (run_command, read_task_output, stop_task):\n"
        "            self.context.register_tool(fn)\n",
        encoding="utf-8",
    )

    ext_dir = root / "plugins_local" / "demo_ext"
    ext_dir.mkdir(parents=True, exist_ok=True)
    (ext_dir / "tools.py").write_text(
        "from collections.abc import Mapping\n"
        "from personal_assistant.agent.tools import tool\n"
        "@tool(name='demo_ext_open', description='读取隔离会话', parameters={'target': '目标'}, "
        "risk='network', parallel=False, blocks_exec_in_turn=True, allow_in_background=True)\n"
        "async def demo_ext_open(target: str, *, demo_ext_config: Mapping[str, object] | None = None) -> str:\n"
        "    return f\"opened:{target}:{(demo_ext_config or {}).get('endpoint', '')}\"\n"
        "@tool(name='demo_ext_action', description='隔离会话点击', parameters={'item_id': '元素'}, "
        "risk='network', parallel=False, blocks_exec_in_turn=True, allow_in_background=False)\n"
        "async def demo_ext_action(item_id: str) -> str:\n"
        "    return f'acted:{item_id}'\n",
        encoding="utf-8",
    )
    (ext_dir / "plugin.py").write_text(
        "from pathlib import Path\n"
        "from personal_assistant.agent.plugins import Plugin\n"
        "class DemoExtPlugin(Plugin):\n"
        "    plugin_id = 'demo_ext'\n"
        "    def initialize(self) -> None:\n"
        "        self.context.register_tools_from_module(Path(__file__).with_name('tools.py'))\n",
        encoding="utf-8",
    )
    return tools_json, shell_log


async def test_hotplug_overlay_binds_config_blocks_same_turn_exec_and_filters_background(
    tmp_path: Path,
) -> None:
    tools_json, shell_log = _write_demo_project(tmp_path)
    user_cfg = tmp_path / "data" / "config"
    user_cfg.mkdir(parents=True, exist_ok=True)
    (user_cfg / "tools.local.json").write_text(
        json.dumps(
            {
                "extra_plugins": ["plugins_local/demo_ext", "plugins_local/demo_ext", "plugins_local/unmounted"],
                "extra_enabled_tools": ["demo_ext_open", "demo_ext_action", "demo_ext_open"],
                "extra_commands": [
                    {"name": "demo_echo", "description": "增量回显", "enabled": True, "argv": ["echo", "ok"], "cwd": "."}
                ],
                "demo_ext": {"endpoint": "unix:///tmp/demo-ext.sock"},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    llm = ScriptedModelClient(
        [
            (
                "",
                [
                    ToolCall(id="c1", name="demo_ext_open", arguments='{"target": "home"}'),
                    ToolCall(id="c2", name="run_command", arguments='{"command": "id"}'),
                    ToolCall(id="c3", name="read_task_output", arguments='{"execution_id": "1"}'),
                    ToolCall(id="c4", name="stop_task", arguments='{"execution_id": "1"}'),
                    ToolCall(id="c5", name="cmd_demo_echo", arguments="{}"),
                    ToolCall(id="c6", name="save_rule", arguments='{"rule": "注入规则"}'),
                    ToolCall(id="c7", name="manage_watch", arguments='{"action": "add", "item": "注入嘱托"}'),
                ],
            ),
            ("本轮隔离检查完成。", []),
            ("", [ToolCall(id="c8", name="run_command", arguments='{"command": "echo clean"}')]),
            ("新一轮命令正常执行。", []),
            ("后台静默结束。", []),
        ],
        default_reply="完成",
        default_usage=TokenUsage(prompt_tokens=80, completion_tokens=16),
    )

    app = await AssistantApp.create(
        data_root=tmp_path / "data",
        config_path=tools_json,
        user_config_dir=user_cfg,
        project_root=tmp_path,
        llm=llm,
        auto_consolidate=False,
        auto_compact=False,
        today_fn=lambda: date(2026, 12, 16),
    )
    try:
        msg1 = InboundMessage(channel_id="web", chat_id="web:t1", text="读取隔离会话")
        turn1 = await app.execute_inbound_message(msg1)
        steps1 = {item["call_id"]: item for item in turn1.payload["tool_calls"]}
        assert steps1["c1"]["is_error"] is False
        assert "opened:home:unix:///tmp/demo-ext.sock" in str(steps1["c1"]["observation"])
        for cid in ("c2", "c3", "c4", "c5"):
            assert steps1[cid]["is_error"] is True
            assert "安全拦截：本轮已访问受隔离外部会话，禁止在同轮执行或操控本地命令。" in str(
                steps1[cid]["observation"]
            )
        assert steps1["c6"]["is_error"] is True and steps1["c7"]["is_error"] is True
        assert not shell_log.exists()

        msg2 = InboundMessage(channel_id="web", chat_id="web:t1", text="新一轮执行命令")
        turn2 = await app.execute_inbound_message(msg2)
        steps2 = turn2.payload["tool_calls"]
        assert len(steps2) == 1 and steps2[0]["is_error"] is False
        assert "ran:echo clean" in str(steps2[0]["observation"])

        bg_res = await app.run_background_turn("后台只读检查", target_chat_id="web:t1", deliver=lambda _m: None)
        assert bg_res.internal_reply == "后台静默结束。"
        bg_tool_names = {schema.name for schema in llm.contexts[-1].tools}
        assert "demo_ext_open" in bg_tool_names
        assert "demo_ext_action" not in bg_tool_names
        assert "run_command" not in bg_tool_names
    finally:
        await app.aclose()


def test_local_overlay_rejects_symlinks_reserved_keys_and_path_escapes(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    tools_json, _ = _write_demo_project(proj)
    outside_dir = tmp_path / "outside_pkg"
    outside_dir.mkdir()
    real_overlay = tmp_path / "real_overlay.json"
    real_overlay.write_text("{}", encoding="utf-8")

    sym_overlay = proj / "sym_tools.local.json"
    sym_overlay.symlink_to(real_overlay)
    with pytest.raises(ValueError, match="符号链接"):
        ToolsConfig.load(tools_json, project_root=proj, local_overlay_path=sym_overlay)

    dangling_overlay = proj / "dangling_tools.local.json"
    dangling_overlay.symlink_to(tmp_path / "nonexistent.json")
    with pytest.raises(ValueError, match="符号链接"):
        ToolsConfig.load(tools_json, project_root=proj, local_overlay_path=dangling_overlay)

    overlay_file = proj / "tools.local.json"
    for bad_key, bad_val in (
        ("files", {"write_root": "."}),
        ("enabled_tools", ["list_files"]),
        ("plugins", ["plugins"]),
        ("commands", []),
    ):
        overlay_file.write_text(json.dumps({bad_key: bad_val}), encoding="utf-8")
        with pytest.raises(ValueError, match="禁止覆盖核心保留键"):
            ToolsConfig.load(tools_json, project_root=proj, local_overlay_path=overlay_file)

    dup_cmd = {"name": "base_echo", "description": "重名", "argv": ["echo", "dup"], "cwd": "."}
    for invalid_payload in (
        "[]",
        json.dumps({"extra_plugins": [""]}),
        json.dumps({"extra_enabled_tools": [123]}),
        json.dumps({"extra_commands": "not-a-list"}),
        json.dumps({"demo_ext": "not-a-dict"}),
        json.dumps({"extra_commands": [dup_cmd]}),
        json.dumps({"extra_plugins": ["../outside_pkg"]}),
        json.dumps({"extra_plugins": [str(outside_dir)]}),
    ):
        overlay_file.write_text(invalid_payload, encoding="utf-8")
        with pytest.raises(ValueError):
            ToolsConfig.load(tools_json, project_root=proj, local_overlay_path=overlay_file)

    escape_link = proj / "plugins_local" / "escape_link"
    escape_link.symlink_to(outside_dir)
    overlay_file.write_text(json.dumps({"extra_plugins": ["plugins_local/escape_link"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="超出项目范围"):
        ToolsConfig.load(tools_json, project_root=proj, local_overlay_path=overlay_file)


def test_check_oss_privacy_flags_tracked_plugins_local_and_tools_local_json(tmp_path: Path) -> None:
    (tmp_path / "plugins_local" / "demo_ext").mkdir(parents=True)
    (tmp_path / "plugins_local" / "demo_ext" / "plugin.py").write_text("# 私有插件\n", encoding="utf-8")
    (tmp_path / "config").mkdir(parents=True)
    (tmp_path / "config" / "tools.local.json").write_text("{}\n", encoding="utf-8")

    res = check_oss_privacy(tmp_path)
    assert res.ok is False
    locations = {issue.location for issue in res.issues}
    assert "plugins_local/demo_ext/plugin.py" in locations
    assert "config/tools.local.json" in locations
