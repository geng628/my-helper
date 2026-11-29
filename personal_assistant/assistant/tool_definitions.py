"""Layer 3 业务工具扩展定义、统一包装器与 UI 展示目录（严禁反向依赖 cli.py 与 Layer 2 污染）。"""
from __future__ import annotations

import functools
import inspect
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from personal_assistant.agent.react import ToolStart, ToolStep
from personal_assistant.agent.tools import (
    ArgumentPreparer,
    Tool,
    ToolExecutionResult,
    build_tool,
)


# Layer 3 工具扩展上下文：向业务层工具执行函数按需注入记忆库与工作目录等依赖，绝不泄漏进 Layer 2 Tool
@dataclass(frozen=True)
class ToolExtensionContext:
    memory: Any = None
    data_root: Path | None = None
    project_root: Path | None = None
    extra: Mapping[str, object] = field(default_factory=dict)


# Layer 3 业务工具完整定义：在纯净 ToolSchema 之外承载中文展示标签、提示片段与终端渲染钩子
@dataclass(frozen=True)
class ToolDefinition:
    name: str
    label: str
    description: str
    parameters: dict[str, str]
    execute: Callable[..., str | ToolExecutionResult]
    param_enums: dict[str, tuple[str, ...]] | None = None
    required: tuple[str, ...] | None = None
    risk: str = "read"
    always_on: bool = False
    parallel: bool = False
    prepare_arguments: ArgumentPreparer | None = None
    prompt_snippet: str = ""
    render_call: Callable[[str, str, str], str] | None = None
    render_result: Callable[[ToolStep], str] | None = None


# 一次性解析底层执行函数签名并将 ToolDefinition 适配为纯净 Layer 2 Tool 实例（按需注入 ctx）
def wrap_tool_definition(
    definition: ToolDefinition,
    *,
    ctx_factory: Callable[[], ToolExtensionContext] | None = None,
) -> Tool:
    execute_fn = definition.execute
    try:
        sig = inspect.signature(execute_fn)
    except (TypeError, ValueError):
        sig = None

    accepts_ctx = (
        sig is not None
        and "ctx" in sig.parameters
        and "ctx" not in definition.parameters
    )

    if definition.required is not None:
        resolved_required: Iterable[str] | None = tuple(definition.required)
    elif sig is None:
        resolved_required = tuple(definition.parameters)
    else:
        optional_kinds = (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
        resolved_required = tuple(
            k
            for k in definition.parameters
            if (param := sig.parameters.get(k)) is None
            or param.kind not in optional_kinds
            or param.default is inspect.Parameter.empty
        )

    # 包装执行底层 ToolDefinition.execute，并在其声明接收 ctx 时注入 ToolExtensionContext
    @functools.wraps(execute_fn)
    def _wrapped(**kwargs: object) -> str | ToolExecutionResult:
        if accepts_ctx and "ctx" not in kwargs:
            resolved_ctx = ctx_factory() if ctx_factory is not None else ToolExtensionContext()
            return execute_fn(ctx=resolved_ctx, **kwargs)
        return execute_fn(**kwargs)

    if sig is not None:
        if accepts_ctx:
            visible_params = [param for name, param in sig.parameters.items() if name != "ctx"]
            _wrapped.__signature__ = sig.replace(parameters=visible_params)
        else:
            _wrapped.__signature__ = sig

    return build_tool(
        _wrapped,
        name=definition.name,
        description=definition.description,
        parameters=dict(definition.parameters),
        param_enums=dict(definition.param_enums) if definition.param_enums is not None else None,
        required=resolved_required,
        risk=definition.risk,
        always_on=definition.always_on,
        parallel=definition.parallel,
        label=definition.label,
        prepare_arguments=definition.prepare_arguments,
    )


# 工具展示与静态提示指引目录：集中管理活跃 ToolDefinition 的中文标签、提示片段与终端渲染逻辑
class ToolPresentationCatalog:
    # 使用初始工具定义序列构建按工具名索引的展示目录
    def __init__(self, definitions: Iterable[ToolDefinition] = ()) -> None:
        self._definitions: dict[str, ToolDefinition] = {
            defn.name: defn for defn in definitions
        }

    # 按工具名查询对应的 ToolDefinition（未收录时返回 None）
    def get(self, name: str) -> ToolDefinition | None:
        return self._definitions.get(name)

    # 返回工具的展示标签（优先取目录定义，其次取调用方回退标签，最后回退为工具名）
    def label_for(self, name: str, fallback: str = "") -> str:
        defn = self._definitions.get(name)
        if defn is not None and defn.label:
            return defn.label
        return fallback or name

    # 按工具名确定性排序收集非空静态提示片段（可选按活跃工具名集合过滤以守护 KV Cache 前缀）
    def prompt_snippets(self, active_names: Iterable[str] | None = None) -> list[str]:
        active_set = set(active_names) if active_names is not None else None
        snippets: list[str] = []
        for name in sorted(self._definitions):
            if active_set is not None and name not in active_set:
                continue
            snippet = self._definitions[name].prompt_snippet.strip()
            if snippet:
                snippets.append(snippet)
        return snippets

    # 渲染单次工具开始调用行（优先委派自定义 render_call，否则使用带展示标签的统一格式）
    def render_call(self, event: ToolStart) -> str:
        label = self.label_for(event.tool, fallback=event.label)
        defn = self._definitions.get(event.tool)
        if defn is not None and defn.render_call is not None:
            return defn.render_call(event.tool, label, event.arguments)
        return f"[调用] {label}({event.arguments}) ..."

    # 渲染单步工具执行结果块（优先委派自定义 render_result，否则在失败时加注 [失败] 前缀）
    def render_result(self, step: ToolStep) -> str:
        defn = self._definitions.get(step.tool)
        if defn is not None and defn.render_result is not None:
            return defn.render_result(step)
        label = self.label_for(step.tool, fallback=step.label)
        prefix = "[失败] " if step.is_error else ""
        return f"{prefix}[Act] {label}({step.arguments}) ({step.duration_ms:.1f}ms)\n[Observe] {step.observation}"
