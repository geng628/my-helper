"""Layer 3 公共导出接口（按需延迟导入，避免导入轻量工具子模块时拖入全套应用编排）。"""
from __future__ import annotations

import importlib

_EXPORT_MAP: dict[str, tuple[str, str]] = {
    "AssistantApp": ("personal_assistant.assistant.app", "AssistantApp"),
    "AssistantRuntime": ("personal_assistant.assistant.runtime", "AssistantRuntime"),
    "build_app": ("personal_assistant.assistant.app", "build_app"),
    "ChannelAdapter": ("personal_assistant.assistant.channels", "ChannelAdapter"),
    "ChannelCapabilities": ("personal_assistant.assistant.channels", "ChannelCapabilities"),
    "ChannelRegistry": ("personal_assistant.assistant.channels", "ChannelRegistry"),
    "EventBus": ("personal_assistant.assistant.events", "EventBus"),
    "MemoryToolsetProvider": ("personal_assistant.assistant.builtin_tools", "MemoryToolsetProvider"),
    "SchedulerService": ("personal_assistant.assistant.scheduler", "SchedulerService"),
    "SessionMailboxManager": ("personal_assistant.assistant.mailbox", "SessionMailboxManager"),
    "WatchmanService": ("personal_assistant.assistant.watchman", "WatchmanService"),
    "CommandSpec": ("personal_assistant.assistant.commands", "CommandSpec"),
    "ParamSpec": ("personal_assistant.assistant.commands", "ParamSpec"),
    "ToolsConfig": ("personal_assistant.assistant.commands", "ToolsConfig"),
    "BackgroundCompactor": ("personal_assistant.assistant.compactor", "BackgroundCompactor"),
    "CompactionPolicy": ("personal_assistant.assistant.compactor", "CompactionPolicy"),
    "CompactionResult": ("personal_assistant.assistant.compactor", "CompactionResult"),
    "SessionCompactor": ("personal_assistant.assistant.compactor", "SessionCompactor"),
    "BackgroundConsolidator": ("personal_assistant.assistant.consolidator", "BackgroundConsolidator"),
    "ConsolidationPolicy": ("personal_assistant.assistant.consolidator", "ConsolidationPolicy"),
    "ConsolidationResult": ("personal_assistant.assistant.consolidator", "ConsolidationResult"),
    "ContextAssembler": ("personal_assistant.assistant.context", "ContextAssembler"),
    "MemoryConsolidator": ("personal_assistant.assistant.consolidator", "MemoryConsolidator"),
    "build_deterministic_elision_notice": (
        "personal_assistant.assistant.context",
        "build_deterministic_elision_notice",
    ),
    "StateStore": ("personal_assistant.assistant.db", "StateStore"),
    "LinearRetriever": ("personal_assistant.assistant.memory", "LinearRetriever"),
    "MemoryStore": ("personal_assistant.assistant.memory", "MemoryStore"),
    "SearchHit": ("personal_assistant.assistant.memory", "SearchHit"),
    "TurnContextProjector": ("personal_assistant.assistant.context", "TurnContextProjector"),
    "MemoryEnvelope": ("personal_assistant.assistant.memory_lifecycle", "MemoryEnvelope"),
    "is_line_expired": ("personal_assistant.assistant.memory_lifecycle", "is_line_expired"),
    "parse_memory_bullet": ("personal_assistant.assistant.memory_lifecycle", "parse_memory_bullet"),
    "SYSTEM_PROMPT": ("personal_assistant.assistant.prompts", "SYSTEM_PROMPT"),
    "ToolDefinition": ("personal_assistant.assistant.tool_definitions", "ToolDefinition"),
    "ToolExtensionContext": ("personal_assistant.assistant.tool_definitions", "ToolExtensionContext"),
    "ToolPresentationCatalog": ("personal_assistant.assistant.tool_definitions", "ToolPresentationCatalog"),
    "format_compaction_summary": ("personal_assistant.assistant.prompts", "format_compaction_summary"),
    "format_system_prompt": ("personal_assistant.assistant.prompts", "format_system_prompt"),
    "format_user_envelope": ("personal_assistant.assistant.prompts", "format_user_envelope"),
    "select_chunked_history": ("personal_assistant.assistant.context", "select_chunked_history"),
    "wrap_tool_definition": ("personal_assistant.assistant.tool_definitions", "wrap_tool_definition"),
}

__all__ = sorted(_EXPORT_MAP)


# 按需延迟导入并缓存 Layer 3 公开符号，保持导入底座模块时零耦合开销
def __getattr__(name: str) -> object:
    target = _EXPORT_MAP.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(importlib.import_module(module_name), attr_name)
    globals()[name] = value
    return value


# 返回当前模块已加载属性与延迟公开符号全集
def __dir__() -> list[str]:
    return sorted({*globals(), *_EXPORT_MAP})
