"""工具扩展主板插件（plugins/tools/plugin.py）：将 plugins/tools/ 目录下的全部 @tool 模块统一接入内层 Tool 子协议。"""
from __future__ import annotations

import inspect
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from personal_assistant.agent.plugins import Plugin, PluginContext
from personal_assistant.agent.tools import Tool, bind_tool_context


# 工具扩展主板插件（与 FTS5RetrieverPlugin、ModelsDSLPlugin 同级，唯一负责内层 Tool 协议插槽与沙箱进程组生命周期）
class ToolsPlugin(Plugin):
    plugin_id = "tools"

    # 初始化插件专属沙箱进程管理器句柄与自有工具名集合（每个插件实例完全隔离）
    def __init__(self, context: PluginContext) -> None:
        super().__init__(context)
        self._sandbox_manager: Any = None
        self._owned_tool_names: set[str] = set()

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
            self._owned_tool_names.add(spec.name)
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

    # 按构建期上下文仅对本插件注册的工具调用可选 adapt_tool_spec 钩子，生成与运行模式一致的纯净 Tool 声明
    def adapt_tool(self, spec: Tool, context: Mapping[str, object]) -> Tool:
        if spec.name not in self._owned_tool_names:
            return spec
        mod = inspect.getmodule(spec.handler)
        adapt_fn = getattr(mod, "adapt_tool_spec", None)
        if callable(adapt_fn):
            adapted = adapt_fn(spec, context)
            if isinstance(adapted, Tool):
                return adapted
        return spec

    # 统一异步停用清理生命周期：按进程组彻底终止并回收本插件实例启动的全部沙箱后台任务
    async def terminate(self) -> None:
        if self._sandbox_manager is not None:
            aclose_fn = getattr(self._sandbox_manager, "aclose", None)
            if callable(aclose_fn):
                res = aclose_fn()
                if inspect.isawaitable(res):
                    await res
            self._sandbox_manager = None
