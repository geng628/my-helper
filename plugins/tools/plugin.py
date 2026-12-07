"""工具扩展主板插件（plugins/tools/plugin.py）：将 plugins/tools/ 目录下的全部 @tool 模块统一接入内层 Tool 子协议。"""
from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

from personal_assistant.agent.plugins import Plugin, PluginContext
from personal_assistant.agent.tools import bind_tool_context


# 工具扩展主板插件（与 FTS5RetrieverPlugin、ModelsDSLPlugin 同级，唯一负责内层 Tool 协议插槽与沙箱进程组生命周期）
class ToolsPlugin(Plugin):
    plugin_id = "tools"

    # 初始化插件专属沙箱进程管理器句柄（每个插件实例完全隔离）
    def __init__(self, context: PluginContext) -> None:
        super().__init__(context)
        self._sandbox_manager: Any = None

    # 统一初始化生命周期：自动扫描本目录下的全部工具模块并按需绑定隔离沙箱进程管理器
    def initialize(self) -> None:
        tools_dir = Path(__file__).resolve().parent
        start_idx = len(self.context.tool_specs)
        for py_file in sorted(tools_dir.glob("*.py")):
            if py_file.name == "plugin.py" or py_file.name.startswith("_"):
                continue
            self.context.register_tools_from_module(py_file)
        for idx in range(start_idx, len(self.context.tool_specs)):
            spec = self.context.tool_specs[idx]
            if spec.accepted_context_keys is None or "sandbox_manager" not in spec.accepted_context_keys:
                continue
            if self._sandbox_manager is None:
                mod = inspect.getmodule(spec.handler)
                factory = getattr(mod, "SandboxProcessManager", None)
                if callable(factory):
                    self._sandbox_manager = factory()
            if self._sandbox_manager is not None:
                self.context.tool_specs[idx] = bind_tool_context(
                    spec, {"sandbox_manager": self._sandbox_manager}
                )

    # 统一异步停用清理生命周期：按进程组彻底终止并回收本插件实例启动的全部沙箱后台任务
    async def terminate(self) -> None:
        if self._sandbox_manager is not None:
            aclose_fn = getattr(self._sandbox_manager, "aclose", None)
            if callable(aclose_fn):
                res = aclose_fn()
                if inspect.isawaitable(res):
                    await res
            self._sandbox_manager = None
