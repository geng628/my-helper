"""Layer 1 内建纯异步协议翻译器汇总包（Pi ch04 第三层）：统一注册 OpenAI / DeepSeek 推理 / Anthropic / Gemini 四大原生协议。"""
from __future__ import annotations

from personal_assistant.ai.providers.anthropic_messages import AnthropicMessagesProvider
from personal_assistant.ai.providers.google_genai import GoogleGenAIProvider
from personal_assistant.ai.providers.http import (
    AsyncPostJson,
    AsyncPostStream,
    AsyncProviderHttpClient,
    ProviderHttpStatusError,
    aiter_sse_events,
    build_stream_error,
    default_post_json,
    default_post_stream,
    parse_retry_after_seconds,
    redact_error_tokens,
)
from personal_assistant.ai.providers.openai_completions import (
    OpenAICompletionsProvider,
    extract_openai_usage,
)
from personal_assistant.ai.providers.openai_reasoning import OpenAIReasoningProvider
from personal_assistant.ai.registry import ApiProviderRegistry


# 向目标注册表登记四大内建原生协议翻译器（支持可选注入共享 AsyncProviderHttpClient）
def register_builtin_providers(
    registry: ApiProviderRegistry,
    *,
    http_client: AsyncProviderHttpClient | None = None,
) -> None:
    registry.register(OpenAICompletionsProvider(http_client=http_client))
    registry.register(OpenAIReasoningProvider(http_client=http_client))
    registry.register(AnthropicMessagesProvider(http_client=http_client))
    registry.register(GoogleGenAIProvider(http_client=http_client))


__all__ = [
    "AnthropicMessagesProvider",
    "AsyncPostJson",
    "AsyncPostStream",
    "AsyncProviderHttpClient",
    "GoogleGenAIProvider",
    "OpenAICompletionsProvider",
    "OpenAIReasoningProvider",
    "ProviderHttpStatusError",
    "aiter_sse_events",
    "build_stream_error",
    "default_post_json",
    "default_post_stream",
    "extract_openai_usage",
    "parse_retry_after_seconds",
    "redact_error_tokens",
    "register_builtin_providers",
]
