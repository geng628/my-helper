"""Shared test doubles facade re-exporting LLM, Channel, and Telegram test doubles."""
from __future__ import annotations

from tests._fakes_llm import (
    FakeModelInvoker,
    MockChannel,
    ScriptedItem,
    ScriptedModelClient,
    ScriptedResult,
    aiter_lines,
    emit_assistant_message,
)
from tests._fakes_telegram import AsyncMockTelegramServer

__all__ = [
    "AsyncMockTelegramServer",
    "FakeModelInvoker",
    "MockChannel",
    "ScriptedItem",
    "ScriptedModelClient",
    "ScriptedResult",
    "aiter_lines",
    "emit_assistant_message",
]
