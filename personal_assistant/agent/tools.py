"""Layer 2 通用纯异步工具抽象、统一构建器（build_tool）、上下文重绑器与统一注册表（ToolRegistry）。"""
from __future__ import annotations

import inspect
import json
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from typing import Literal, TypeVar

from personal_assistant.ai.protocol import ToolSchema


# 工具治理元数据：记录风险级别（read / write / exec / network）、常驻激活（always_on）、同轮并发（parallel）、同轮禁命令执行（blocks_exec_in_turn）与后台可用性（allow_in_background）
@dataclass(frozen=True)
class ToolMetadata:
    risk: str = "read"
    always_on: bool = False
    parallel: bool = False
    blocks_exec_in_turn: bool = False
    allow_in_background: bool = True


# 工具执行结构化结果：承载模型可读正文、显式错误标志及供 UI/观测消费的附加细节
@dataclass(frozen=True)
class ToolExecutionResult:
    content: str
    is_error: bool = False
    details: Mapping[str, object] | None = None


# 工具调用统一上下文：贯通准备期与收尾期钩子的不可变只读契约
@dataclass(frozen=True)
class ToolCallContext:
    call_id: str
    tool_name: str
    label: str
    arguments: Mapping[str, str]
    metadata: ToolMetadata
    runtime_context: Mapping[str, object] | None = None


# 前置钩子裁决：决定是否拦截本次工具调用并给出拦截原因
@dataclass(frozen=True)
class BeforeToolCallDecision:
    block: bool = False
    reason: str = ""


# 后置钩子覆盖项：按字段非 None 覆盖工具执行结果，并可显式请求提前结束当前推理回合
@dataclass(frozen=True)
class AfterToolCallOverride:
    content: str | None = None
    is_error: bool | None = None
    details: Mapping[str, object] | None = None
    terminate: bool = False


ToolReturn = str | ToolExecutionResult
ToolHandler = Callable[..., ToolReturn | Awaitable[ToolReturn]]
ToolUpdateStream = Literal["stdout", "stderr", "status"]
ToolUpdateCallback = Callable[..., None]
ArgumentPreparer = Callable[[Mapping[str, object]], Mapping[str, object]]
BeforeToolCallHook = Callable[
    [ToolCallContext],
    BeforeToolCallDecision | None | Awaitable[BeforeToolCallDecision | None],
]
AfterToolCallHook = Callable[
    [ToolCallContext, ToolExecutionResult],
    AfterToolCallOverride | None | Awaitable[AfterToolCallOverride | None],
]
_ToolFn = TypeVar("_ToolFn", bound=ToolHandler)


# 按工具接受键白名单与非空约束过滤上下文参数，绝不覆盖模型声明参数
def _filter_context_kwargs(
    parameters: Mapping[str, str],
    accepted_keys: frozenset[str] | None,
    context: Mapping[str, object] | None,
) -> dict[str, object]:
    if not context:
        return {}
    return {
        key: val
        for key, val in context.items()
        if key not in parameters
        and val is not None
        and (accepted_keys is None or key in accepted_keys)
    }


# 内层子协议 1：纯值对象可执行工具（继承底层 ToolSchema，原生异步执行并兼容纯 CPU 同步工具内联调用）
@dataclass(frozen=True)
class Tool(ToolSchema):
    handler: ToolHandler | None = None
    metadata: ToolMetadata = field(default_factory=ToolMetadata, kw_only=True, repr=False, compare=False)
    bound_kwargs: Mapping[str, object] = field(default_factory=dict, kw_only=True, repr=False, compare=False)
    accepted_context_keys: frozenset[str] | None = field(
        default=frozenset(), kw_only=True, repr=False, compare=False
    )
    label: str = field(default="", kw_only=True, repr=False, compare=False)
    prepare_arguments: ArgumentPreparer | None = field(default=None, kw_only=True, repr=False, compare=False)
    allow_empty_params: frozenset[str] = field(default=frozenset(), kw_only=True, repr=False, compare=False)

    # 返回工具展示标签（未显式配置 label 时回退为工具名 name）
    @property
    def display_label(self) -> str:
        return self.label or self.name

    # 携带执行期上下文异步运行工具并返回结构化 ToolExecutionResult（async 工具原生 await，纯 CPU 同步工具直接内联执行）
    async def run_with_context(
        self,
        values: Mapping[str, str],
        context: Mapping[str, object] | None = None,
    ) -> ToolExecutionResult:
        if self.handler is None:
            raise NotImplementedError(f"工具 {self.name} 未绑定可执行 handler。")
        call_kwargs = dict(self.bound_kwargs)
        call_kwargs.update(_filter_context_kwargs(self.parameters, self.accepted_context_keys, context))
        call_kwargs.update(values)
        raw = self.handler(**call_kwargs)
        if inspect.isawaitable(raw):
            raw = await raw
        if isinstance(raw, ToolExecutionResult):
            return raw
        return ToolExecutionResult(content=str(raw), is_error=False)

    # 无额外运行时上下文时直接委派给唯一异步执行入口 run_with_context
    async def run(self, **values: str) -> ToolExecutionResult:
        return await self.run_with_context(values, None)


# 已完成预处理、参数校验与前置钩子检查的可执行工具调用包
@dataclass(frozen=True)
class PreparedToolCall:
    call_id: str
    tool: Tool
    arguments: dict[str, str]
    context: ToolCallContext


# 统一工具构建器：仅在构造期解析一次函数签名，推断必填参数与可接受上下文键并构造纯净 Tool 实例
def build_tool(
    fn: ToolHandler,
    *,
    description: str,
    parameters: dict[str, str] | None = None,
    name: str | None = None,
    param_enums: dict[str, tuple[str, ...]] | None = None,
    required: Iterable[str] | None = None,
    risk: str = "read",
    always_on: bool = False,
    parallel: bool = False,
    blocks_exec_in_turn: bool = False,
    allow_in_background: bool = True,
    label: str = "",
    prepare_arguments: ArgumentPreparer | None = None,
    allow_empty_params: Iterable[str] = (),
    accept_context: bool = True,
    context: Mapping[str, object] | None = None,
) -> Tool:
    tool_name = name or fn.__name__
    schema_params = dict(parameters or {})

    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        sig = None

    if required is not None:
        required_set = set(required)
        resolved_required = tuple(k for k in schema_params if k in required_set)
    elif sig is None:
        resolved_required = tuple(schema_params)
    else:
        optional_kinds = (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
        resolved_required = tuple(
            k
            for k in schema_params
            if (param := sig.parameters.get(k)) is None
            or param.kind not in optional_kinds
            or param.default is inspect.Parameter.empty
        )

    if not accept_context or sig is None:
        accepted_keys: frozenset[str] | None = frozenset()
    elif any(param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()):
        accepted_keys = None
    else:
        ctx_kinds = (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
        accepted_keys = frozenset(
            param_name
            for param_name, param in sig.parameters.items()
            if param_name not in schema_params and param.kind in ctx_kinds
        )

    bound_context = _filter_context_kwargs(schema_params, accepted_keys, context)
    return Tool(
        name=tool_name,
        description=description,
        parameters=schema_params,
        handler=fn,
        param_enums=param_enums,
        required=resolved_required,
        metadata=ToolMetadata(
            risk=risk,
            always_on=bool(always_on),
            parallel=bool(parallel),
            blocks_exec_in_turn=bool(blocks_exec_in_turn),
            allow_in_background=bool(allow_in_background),
        ),
        bound_kwargs=bound_context,
        accepted_context_keys=accepted_keys,
        label=label,
        prepare_arguments=prepare_arguments,
        allow_empty_params=frozenset(allow_empty_params),
    )


# 纯函数重绑工具上下文与治理元数据（基于 dataclasses.replace，零反射、零属性猴子补丁）
def bind_tool_context(
    item: Tool,
    context: Mapping[str, object] | None = None,
    *,
    metadata: ToolMetadata | None = None,
) -> Tool:
    merged = dict(item.bound_kwargs)
    merged.update(_filter_context_kwargs(item.parameters, item.accepted_context_keys, context))
    return replace(
        item,
        metadata=metadata if metadata is not None else item.metadata,
        bound_kwargs=merged,
    )


# 统一工具集提供方抽象基类（内置 / 插件 / 命令等均实现单一 build_tools 契约）
class ToolsetProvider(ABC):
    # 按可选运行时上下文产出当前提供方的全部纯净 Tool 实例
    @abstractmethod
    def build_tools(self, context: Mapping[str, object] | None = None) -> list[Tool]: ...

    # 将当前提供方的全部 Tool 实例统一注册进目标 ToolRegistry
    def register_into(
        self,
        registry: "ToolRegistry",
        *,
        context: Mapping[str, object] | None = None,
    ) -> None:
        for item in self.build_tools(context=context):
            registry.register(item)


# 装饰器：将同步或异步 Python 函数统一通过 build_tool 包装为纯净 Tool 实例，同时保持原函数可直接调用
def tool(
    *,
    description: str,
    parameters: dict[str, str] | None = None,
    name: str | None = None,
    param_enums: dict[str, tuple[str, ...]] | None = None,
    required: Iterable[str] | None = None,
    risk: str = "read",
    always_on: bool = False,
    parallel: bool = False,
    blocks_exec_in_turn: bool = False,
    allow_in_background: bool = True,
    label: str = "",
    prepare_arguments: ArgumentPreparer | None = None,
    allow_empty_params: Iterable[str] = (),
) -> Callable[[_ToolFn], _ToolFn]:
    # 为被装饰函数构造 Tool 实例并挂载到 __agent_tool__
    def decorator(fn: _ToolFn) -> _ToolFn:
        spec = build_tool(
            fn,
            description=description,
            parameters=parameters,
            name=name,
            param_enums=param_enums,
            required=required,
            risk=risk,
            always_on=always_on,
            parallel=parallel,
            blocks_exec_in_turn=blocks_exec_in_turn,
            allow_in_background=allow_in_background,
            label=label,
            prepare_arguments=prepare_arguments,
            allow_empty_params=allow_empty_params,
        )
        setattr(fn, "__agent_tool__", spec)
        return fn

    return decorator


# 判断对象是否为 Tool 实例或经过 @tool 装饰的函数
def is_tool(item: object) -> bool:
    return isinstance(item, Tool) or isinstance(getattr(item, "__agent_tool__", None), Tool)


# 从 Tool 实例或 @tool 装饰的函数中提取底层 Tool 对象
def extract_tool(item: object) -> Tool:
    if isinstance(item, Tool):
        return item
    marked = getattr(item, "__agent_tool__", None)
    if isinstance(marked, Tool):
        return marked
    raise TypeError(f"对象不是合法的 Tool 或 @tool 函数：{item!r}")


# 统一异步工具注册表：汇聚所有 ToolsetProvider 与工具对象，注册期一次性完成白名单（含 always_on）激活
class ToolRegistry:
    # 初始化统一工具表并按可选 allowed_names 白名单（含 always_on）激活工具
    def __init__(
        self,
        *tools: Tool | ToolHandler,
        allowed_names: Iterable[str] | None = None,
    ) -> None:
        self._all_tools: dict[str, Tool] = {}
        self._tools: dict[str, Tool] = {}
        self._allowed_names: set[str] | None = (
            set(allowed_names) if allowed_names is not None else None
        )
        for item in tools:
            self.register(item)

    # 将单个 Tool 实例或 @tool 函数注册入表，按白名单与 always_on 一次性决定是否激活
    def register(
        self,
        item: Tool | ToolHandler,
        *,
        metadata: ToolMetadata | None = None,
    ) -> None:
        resolved = extract_tool(item)
        if metadata is not None:
            resolved = bind_tool_context(resolved, None, metadata=metadata)
        if resolved.name in self._all_tools:
            raise ValueError(f"工具名称不能重复：{resolved.name}")
        self._all_tools[resolved.name] = resolved
        if (
            self._allowed_names is None
            or resolved.name in self._allowed_names
            or resolved.metadata.always_on
        ):
            self._tools[resolved.name] = resolved

    # 将任意 ToolsetProvider（内置 / 插件 / 命令）按统一上下文批量注册进当前注册表
    def register_provider(
        self,
        provider: ToolsetProvider,
        *,
        context: Mapping[str, object] | None = None,
    ) -> None:
        provider.register_into(self, context=context)

    # 直接从单一真源 _all_tools 查询指定工具的治理元数据（risk / always_on / parallel）
    def metadata(self, name: str) -> ToolMetadata | None:
        item = self._all_tools.get(name)
        return item.metadata if item is not None else None

    # 返回已注册工具的展示标签（未注册工具回退为原始工具名）
    def display_label(self, name: str) -> str:
        item = self._all_tools.get(name)
        return item.display_label if item is not None else name

    # 判断指定已激活工具是否声明允许同轮并发只读执行（未激活或未知工具默认按串行安全处理）
    def is_parallel(self, name: str) -> bool:
        item = self._tools.get(name)
        return bool(item is not None and item.metadata.parallel)

    # 返回当前已激活（在白名单内或 always_on）的所有工具名称列表
    @property
    def names(self) -> list[str]:
        return list(self._tools)

    # 支持直接遍历或解包当前已激活的所有 Tool 对象
    def __iter__(self) -> Iterator[Tool]:
        return iter(self._tools.values())

    # 导出当前已激活工具的中立 ToolSchema 元组（不含任何厂商协议格式与本地执行逻辑）
    def schemas(self) -> tuple[ToolSchema, ...]:
        return tuple(
            ToolSchema(
                name=item.name,
                description=item.description,
                parameters=dict(item.parameters),
                param_enums=dict(item.param_enums) if item.param_enums is not None else None,
                required=item.required,
            )
            for item in self._tools.values()
        )

    # 流水线第 1~3 步（Pipe B fail-closed）：查找激活工具、解析 JSON、参数预处理、参数校验与同步/异步前置钩子检查
    async def prepare_call(
        self,
        name: str,
        raw_arguments: str,
        *,
        call_id: str = "",
        context: Mapping[str, object] | None = None,
        before_tool_call: BeforeToolCallHook | None = None,
    ) -> PreparedToolCall | ToolExecutionResult:
        item = self._tools.get(name)
        if item is None:
            available = "、".join(self._tools) or "（无）"
            return ToolExecutionResult(
                content=f"错误：未知工具或不在白名单中：{name}。可用工具：{available}",
                is_error=True,
            )

        try:
            parsed = json.loads(raw_arguments or "{}")
        except (json.JSONDecodeError, TypeError) as error:
            return ToolExecutionResult(
                content=f"错误：参数 JSON 解析失败（{error}）。",
                is_error=True,
            )

        # 第 1 步：参数预处理（将模型别名或便捷入参归一化为标准参数映射）
        if isinstance(parsed, dict) and item.prepare_arguments is not None:
            try:
                prepared_mapping = item.prepare_arguments(parsed)
                if not isinstance(prepared_mapping, Mapping):
                    raise TypeError("prepare_arguments 必须返回 Mapping 对象")
                parsed = dict(prepared_mapping)
            except Exception as error:
                return ToolExecutionResult(
                    content=f"错误：参数预处理失败（{error}）。",
                    is_error=True,
                )

        # 第 2 步：白名单键、必填项、非空字符串与 enum 取值校验
        values, err = self._validate_values(item, parsed)
        if err:
            return ToolExecutionResult(content=f"错误：{err}", is_error=True)

        # 第 3 步：构建只读 ToolCallContext 并执行 Pipe B fail-closed 前置拦截钩子（绝不吞掉 CancelledError）
        call_ctx = ToolCallContext(
            call_id=call_id,
            tool_name=item.name,
            label=item.display_label,
            arguments=dict(values),
            metadata=item.metadata,
            runtime_context=context,
        )
        if before_tool_call is not None:
            try:
                raw_decision = before_tool_call(call_ctx)
                decision = await raw_decision if inspect.isawaitable(raw_decision) else raw_decision
            except Exception as err_hook:
                return ToolExecutionResult(
                    content=f"错误：前置钩子异常（{type(err_hook).__name__}: {err_hook}）。",
                    is_error=True,
                )
            if decision is not None:
                if not isinstance(decision, BeforeToolCallDecision):
                    return ToolExecutionResult(
                        content=f"错误：前置钩子返回值类型非法（{type(decision).__name__}）。",
                        is_error=True,
                    )
                if decision.block:
                    reason = decision.reason.strip() or f"工具 {name} 已被拦截。"
                    return ToolExecutionResult(
                        content=reason if reason.startswith("错误：") else f"错误：{reason}",
                        is_error=True,
                    )

        return PreparedToolCall(
            call_id=call_id,
            tool=item,
            arguments=values,
            context=call_ctx,
        )

    # 流水线第 4 步：异步执行已准备好的工具调用，捕获普通 Exception 转为结构化错误并原样透传 CancelledError
    async def execute_prepared(
        self,
        prepared: PreparedToolCall,
        *,
        context: Mapping[str, object] | None = None,
    ) -> ToolExecutionResult:
        try:
            return await prepared.tool.run_with_context(prepared.arguments, context)
        except Exception as error:
            return ToolExecutionResult(
                content=f"错误：工具执行异常（{type(error).__name__}: {error}）。",
                is_error=True,
            )

    # 流水线第 5 步（Pipe B fail-closed）：执行同步/异步后置钩子并按字段非 None 覆盖合并结果，绝不吞掉 CancelledError
    async def finalize_call(
        self,
        call_ctx: ToolCallContext,
        result: ToolExecutionResult,
        *,
        after_tool_call: AfterToolCallHook | None = None,
    ) -> tuple[ToolExecutionResult, bool]:
        if after_tool_call is None:
            return result, False
        try:
            raw_override = after_tool_call(call_ctx, result)
            override = await raw_override if inspect.isawaitable(raw_override) else raw_override
        except Exception as error:
            return (
                ToolExecutionResult(
                    content=f"错误：后置钩子异常（{type(error).__name__}: {error}）。",
                    is_error=True,
                ),
                False,
            )
        if override is None:
            return result, False
        if not isinstance(override, AfterToolCallOverride):
            return (
                ToolExecutionResult(
                    content=f"错误：后置钩子返回值类型非法（{type(override).__name__}）。",
                    is_error=True,
                ),
                False,
            )
        merged = ToolExecutionResult(
            content=override.content if override.content is not None else result.content,
            is_error=override.is_error if override.is_error is not None else result.is_error,
            details=override.details if override.details is not None else result.details,
        )
        return merged, bool(override.terminate)

    # 异步运行完整 5 步工具流水线并直接返回结构化 ToolExecutionResult
    async def execute(
        self,
        name: str,
        raw_arguments: str,
        *,
        call_id: str = "",
        context: Mapping[str, object] | None = None,
        before_tool_call: BeforeToolCallHook | None = None,
        after_tool_call: AfterToolCallHook | None = None,
    ) -> ToolExecutionResult:
        prepared = await self.prepare_call(
            name,
            raw_arguments,
            call_id=call_id,
            context=context,
            before_tool_call=before_tool_call,
        )
        if not isinstance(prepared, PreparedToolCall):
            return prepared
        raw_result = await self.execute_prepared(prepared, context=context)
        final_result, _ = await self.finalize_call(
            prepared.context,
            raw_result,
            after_tool_call=after_tool_call,
        )
        return final_result

    # 校验模型传入的 JSON 参数键名、非空字符串类型、必填约束及可选 enum 取值范围
    @staticmethod
    def _validate_values(item: Tool, parsed: object) -> tuple[dict[str, str], str]:
        if not isinstance(parsed, dict):
            return {}, f"{item.name} 的参数必须是 JSON 对象。"
        if not item.parameters:
            if parsed:
                return {}, f"{item.name} 不接受参数，请传空对象 {{}}。"
            return {}, ""
        required_keys = set(item.required_names)
        if any(k not in item.parameters for k in parsed) or any(k not in parsed for k in required_keys):
            return {}, f"{item.name} 需要参数：{', '.join(item.parameters)}。"
        clean: dict[str, str] = {}
        for key in item.parameters:
            if key not in parsed or (parsed[key] is None and key not in required_keys):
                continue
            val = parsed[key]
            # 兼容模型直接传入数字参数（如 start_line: 1），同时严格拒绝布尔值与未放行的空串
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                val = str(val)
            if not isinstance(val, str):
                return {}, f"{item.name} 的参数 {key} 必须是非空字符串。"
            if key not in item.allow_empty_params and not val.strip():
                return {}, f"{item.name} 的参数 {key} 必须是非空字符串。"
            if item.param_enums and key in item.param_enums and val not in item.param_enums[key]:
                return {}, f"{item.name} 的参数 {key} 只能取：{', '.join(item.param_enums[key])}。"
            clean[key] = val
        return clean, ""
