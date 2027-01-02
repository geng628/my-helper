"""模型配置运维辅助：提供配置脱敏视图、凭据收集、连通性探测、保存与无损热重载构建。"""
from __future__ import annotations

import asyncio
import contextlib
import inspect
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from personal_assistant.ai import (
    ApiProviderRegistry,
    Context,
    ModelInvoker,
    ModelProfile,
    ModelsConfig,
    NoopModelClient,
    StreamDone,
    StreamError,
    StreamOptions,
    UserMessage,
    from_model_profile,
)
from personal_assistant.ai.providers import AsyncProviderHttpClient
from personal_assistant.assistant.commands import ToolsConfig, validate_model_api_key
from personal_assistant.assistant.events import SecretRedactor
from personal_assistant.assistant.turn_trace import resolve_model_profile
from personal_assistant.shared.primitives import require_non_negative_float


# 热重载阶段原子构建的新模型角色集合，供 AssistantApp 一次性切换引用（失败零污染）
@dataclass(frozen=True, slots=True)
class ReloadedModelBundle:
    provider_registry: ApiProviderRegistry
    llm: ModelInvoker
    active_profile: ModelProfile | None
    consolidator_model: str | None
    watch_model: str | None
    bg_llm: ModelInvoker | None
    watch_llm: ModelInvoker | None


# 将 ModelProfile 转换为纯脱敏摘要字典（绝不包含 api_key 或带凭据的 base_url）
def redacted_profile_summary(profile: ModelProfile | None) -> dict[str, object] | None:
    if profile is None:
        return None
    return {
        "alias": profile.name,
        "model": profile.model,
        "api": profile.api,
        "reasoning": profile.reasoning,
        "context_window": profile.context_window,
        "max_tokens": profile.max_tokens,
    }


# 通过中心 SecretRedactor 脱敏模型配置与探测报错中的通用凭据与候选 api_key（零通道耦合）
def redact_model_secret(text: str, secret_key: str = "") -> str:
    clean = secret_key.strip()
    extras = (clean,) if (len(clean) >= 4 and clean.lower() != "ollama") else ()
    return SecretRedactor(extra_secrets=extras).redact_text(text)


# 收集运行中各模型角色配置的真实 API Key，供中心 SecretRedactor 实时脱敏
def collect_active_model_secrets(invokers: Iterable[ModelInvoker]) -> tuple[str, ...]:
    secrets: list[str] = []
    for invoker in invokers:
        profile = resolve_model_profile(invoker)
        if profile is None:
            continue
        key = profile.resolve_api_key()
        if len(key) >= 4 and key.lower() != "ollama" and key not in secrets:
            secrets.append(key)
    return tuple(secrets)


# 按结构化 StreamError 状态码/分类映射为脱敏友好中文提示（零字符串猜错）
def format_model_probe_error(
    event: StreamError,
    *,
    timed_out: bool,
    timeout_seconds: float,
    secret_key: str,
) -> str:
    detail = redact_model_secret(event.error_message, secret_key)
    if timed_out or event.error_kind == "timeout":
        return f"连接模型服务超时（>{timeout_seconds:g}s），请检查网络或接口地址后重试。"
    if event.status_code in {401, 403}:
        return "API Key 无效或与所选厂商不匹配，请核对后重试。"
    if event.status_code == 404:
        return "模型名称或接口地址不存在（HTTP 404），请核对厂商、模型名与接口地址。"
    if event.status_code == 429:
        return "模型接口返回限流或额度不足（HTTP 429），请稍后重试或检查账户余额。"
    if event.error_kind == "network":
        return f"无法连接到模型服务，请检查网络或接口地址：{detail}"
    return f"模型连通测试失败：{detail}" if detail else "模型连通测试失败。"


# 返回当前模型预设、激活模型摘要与已配置模型的脱敏视图（绝不包含明文 api_key）
def build_models_overview(
    *,
    tools_config: ToolsConfig,
    user_config_dir: Path | None,
    active_llm: ModelInvoker,
) -> dict[str, object]:
    cfg = tools_config.load_models_config(user_config_dir)
    active_profile = resolve_model_profile(active_llm)
    return {
        "presets": tools_config.model_presets(),
        "configured": cfg.redacted_dict() if cfg is not None else None,
        "active_model": redacted_profile_summary(active_profile),
        "llm_configured": not isinstance(active_llm, NoopModelClient),
    }


# 按最新 models.dsl / models.json 构建待切换的主模型、后台沉淀与值班 ModelInvoker 集合（单次编译、失败零污染）
def build_reloaded_models(
    *,
    tools_config: ToolsConfig,
    user_config_dir: Path | None,
    http_client: AsyncProviderHttpClient,
    current_consolidator_model: str | None,
    current_watch_model: str | None,
    current_consolidator_llm: ModelInvoker,
    custom_consolidator_llm: bool,
    custom_compactor_llm: bool,
    custom_watch_llm: bool,
    model_name: str | None = None,
    consolidator_model: str | None = None,
    watch_model: str | None = None,
    models_cfg: ModelsConfig | None = None,
) -> ReloadedModelBundle:
    next_cons_model = (
        current_consolidator_model
        if consolidator_model is None
        else (consolidator_model.strip() or None)
    )
    next_watch_model = (
        current_watch_model
        if watch_model is None
        else (watch_model.strip() or None)
    )
    resolved_cfg = (
        models_cfg
        if models_cfg is not None
        else tools_config.load_models_config(user_config_dir)
    )
    provider_registry = tools_config.build_provider_registry(http_client=http_client)
    new_llm = tools_config.build_llm(
        user_config_dir,
        model_name=model_name,
        models_cfg=resolved_cfg,
        registry=provider_registry,
    )
    need_bg_llm = not custom_consolidator_llm or not custom_compactor_llm
    resolved_bg_llm = (
        tools_config.build_consolidator_llm(
            user_config_dir,
            fallback_llm=new_llm,
            model_name=next_cons_model,
            models_cfg=resolved_cfg,
            registry=provider_registry,
        )
        if need_bg_llm
        else None
    )
    watch_fallback = (
        current_consolidator_llm
        if custom_consolidator_llm
        else (resolved_bg_llm if resolved_bg_llm is not None else new_llm)
    )
    resolved_watch_llm = (
        None
        if custom_watch_llm
        else tools_config.build_watch_llm(
            user_config_dir,
            fallback_llm=watch_fallback,
            model_name=next_watch_model,
            models_cfg=resolved_cfg,
            registry=provider_registry,
        )
    )
    return ReloadedModelBundle(
        provider_registry=provider_registry,
        llm=new_llm,
        active_profile=resolve_model_profile(new_llm),
        consolidator_model=next_cons_model,
        watch_model=next_watch_model,
        bg_llm=resolved_bg_llm,
        watch_llm=resolved_watch_llm,
    )


# 纯异步非侵入模型连通性测试：基于 asyncio.wait_for 限时探测，零线程定时器、零写盘、零改动运行中模型、全链路脱敏
async def probe_model_connection(
    *,
    tools_config: ToolsConfig,
    user_config_dir: Path | None,
    preset: str,
    api_key: str = "",
    model: str = "",
    base_url: str = "",
    name: str = "",
    temperature: float = 0.2,
    timeout: float = 15.0,
) -> dict[str, object]:
    clean_timeout = require_non_negative_float(timeout, "timeout")
    if clean_timeout <= 0.0 or clean_timeout > 60.0:
        raise ValueError("timeout 必须在 (0, 60] 秒之间。")
    clean_key = validate_model_api_key(api_key)
    effective_key = clean_key
    if not effective_key:
        effective_key = tools_config.resolve_saved_api_key(
            user_config_dir,
            preset=preset,
            base_url=base_url,
            name=name,
        )
    async with AsyncProviderHttpClient() as probe_http:
        try:
            _, _, models_cfg = tools_config.compile_model_setup(
                preset=preset,
                api_key=effective_key,
                model=model,
                base_url=base_url,
                name=name,
                temperature=temperature,
            )
            profile = models_cfg.get_profile()
            invoker = from_model_profile(
                profile,
                registry=tools_config.build_provider_registry(http_client=probe_http),
            )
        except ValueError as exc:
            raise ValueError(redact_model_secret(str(exc), effective_key)) from None
        if isinstance(invoker, NoopModelClient):
            raise ValueError("测试模型连通需要填写 API Key。")
        secret_key = profile.resolve_api_key()
        started_at = time.perf_counter()

        # 消费单次极简探测流，早退或取消时确定性关闭底层异步流
        async def _probe() -> dict[str, object]:
            event_iter = invoker.stream(
                Context(messages=(UserMessage(content="hi"),)),
                options=StreamOptions(
                    max_tokens=16,
                    reasoning="off",
                    cache_retention="none",
                ),
            )
            try:
                async for event in event_iter:
                    if isinstance(event, StreamError):
                        latency_ms = round((time.perf_counter() - started_at) * 1000, 1)
                        return {
                            "ok": False,
                            "provider": profile.name,
                            "api": profile.api,
                            "model": profile.model,
                            "latency_ms": latency_ms,
                            "error": format_model_probe_error(
                                event,
                                timed_out=False,
                                timeout_seconds=clean_timeout,
                                secret_key=secret_key,
                            ),
                        }
                    if isinstance(event, StreamDone):
                        latency_ms = round((time.perf_counter() - started_at) * 1000, 1)
                        return {
                            "ok": True,
                            "provider": profile.name,
                            "api": profile.api,
                            "model": profile.model,
                            "latency_ms": latency_ms,
                            "error": "",
                        }
            finally:
                aclose_fn = getattr(event_iter, "aclose", None)
                if callable(aclose_fn):
                    res = aclose_fn()
                    if inspect.isawaitable(res):
                        await res
            latency_ms = round((time.perf_counter() - started_at) * 1000, 1)
            return {
                "ok": False,
                "provider": profile.name,
                "api": profile.api,
                "model": profile.model,
                "latency_ms": latency_ms,
                "error": "模型流式响应异常终止，未收到完成信号。",
            }

        try:
            return await asyncio.wait_for(_probe(), timeout=clean_timeout)
        except TimeoutError:
            latency_ms = round((time.perf_counter() - started_at) * 1000, 1)
            return {
                "ok": False,
                "provider": profile.name,
                "api": profile.api,
                "model": profile.model,
                "latency_ms": latency_ms,
                "error": f"连接模型服务超时（>{clean_timeout:g}s），请检查网络或接口地址后重试。",
            }
        except Exception as exc:  # noqa: BLE001
            latency_ms = round((time.perf_counter() - started_at) * 1000, 1)
            detail = redact_model_secret(f"{type(exc).__name__}: {exc}", secret_key)
            return {
                "ok": False,
                "provider": profile.name,
                "api": profile.api,
                "model": profile.model,
                "latency_ms": latency_ms,
                "error": f"模型连通测试失败：{detail}",
            }
        finally:
            with contextlib.suppress(Exception):
                await invoker.aclose()


# 非破坏性生成或更新模型配置（留空 Key 同上游安全复用，保留既有模型与角色槽位，0700/0600 原子写盘）并立即热生效
def save_and_reload_model(
    *,
    tools_config: ToolsConfig,
    user_config_dir: Path | None,
    reload_fn: Callable[..., None],
    preset: str,
    api_key: str = "",
    model: str = "",
    base_url: str = "",
    name: str = "",
    temperature: float | None = None,
) -> dict[str, object]:
    if user_config_dir is None:
        raise ValueError("当前实例未配置用户凭据目录或 config/tools.json，无法写入模型配置。")
    resolved_saved_key = ""
    try:
        clean_key = validate_model_api_key(api_key)
        if not clean_key:
            resolved_saved_key = tools_config.resolve_saved_api_key(
                user_config_dir,
                preset=preset,
                base_url=base_url,
                name=name,
            )
        models_cfg = tools_config.save_model_setup(
            user_config_dir,
            preset=preset,
            api_key=clean_key,
            model=model,
            base_url=base_url,
            name=name,
            temperature=temperature,
        )
        reload_fn(
            model_name=models_cfg.default,
            consolidator_model="",
            watch_model="",
            models_cfg=models_cfg,
        )
    except ValueError as exc:
        redacted_msg = redact_model_secret(str(exc), api_key)
        if resolved_saved_key:
            redacted_msg = redact_model_secret(redacted_msg, resolved_saved_key)
        raise ValueError(redacted_msg) from None
    return models_cfg.redacted_dict()


# 无损热切换已配置默认模型并持久化至 models.dsl / models.json（保留其余模型与 consolidator/watch 角色槽位）
def switch_default_model_and_reload(
    *,
    tools_config: ToolsConfig,
    user_config_dir: Path | None,
    http_client: AsyncProviderHttpClient,
    reload_fn: Callable[..., None],
    model_name: str,
) -> dict[str, object]:
    if user_config_dir is None:
        raise ValueError("当前实例未配置用户凭据目录或 config/tools.json，无法切换模型配置。")
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("目标模型名称必须是非空字符串。")
    registry = tools_config.build_provider_registry(http_client=http_client)
    models_cfg = tools_config.switch_default_model(
        user_config_dir,
        model_name,
        registry=registry,
    )
    reload_fn(
        model_name=models_cfg.default,
        models_cfg=models_cfg,
    )
    return models_cfg.redacted_dict()
