"""Shared LLM and Channel test doubles: ScriptedModelClient, emit_assistant_message, aiter_lines, MockChannel."""
from __future__ import annotations

import asyncio
import inspect
from collections.abc import AsyncIterator, Callable, Mapping, Sequence

from personal_assistant.ai import (
    AssistantMessage,
    AssistantMessageEvent,
    Context,
    StreamDone,
    StreamError,
    StreamOptions,
    StreamStart,
    TextBlock,
    TextDelta,
    TextEnd,
    TextStart,
    ThinkingBlock,
    ThinkingDelta,
    ThinkingEnd,
    ThinkingStart,
    TokenUsage,
    ToolCall,
    ToolCallEnd,
    ToolCallStart,
)
from personal_assistant.assistant.channels import ChannelCapabilities, ChannelRegistry
from personal_assistant.assistant.events import ChannelState, EventBus, OutboundMessage

ScriptedResult = (
    AssistantMessage
    | str
    | tuple[AssistantMessage, TokenUsage | None]
    | tuple[str, Sequence[ToolCall]]
    | Exception
    | StreamError
    | list[AssistantMessageEvent]
)
ScriptedItem = ScriptedResult | Callable[..., ScriptedResult]


async def aiter_lines(lines: Sequence[str]) -> AsyncIterator[str]:
    """Wrap a sequence of SSE/text lines into an async iterator."""
    for line in lines:
        yield line


async def emit_assistant_message(
    msg: AssistantMessage,
    *,
    usage: TokenUsage | None = None,
    emit_lifecycle_events: bool = True,
) -> AsyncIterator[AssistantMessageEvent]:
    """Expand an AssistantMessage into canonical AssistantMessageEvent stream frames."""
    if emit_lifecycle_events:
        yield StreamStart(partial=AssistantMessage())
    for idx, block in enumerate(msg.blocks):
        if isinstance(block, ThinkingBlock):
            if emit_lifecycle_events:
                yield ThinkingStart(content_index=idx, partial=AssistantMessage())
            yield ThinkingDelta(content_index=idx, text=block.text, partial=msg)
            if emit_lifecycle_events:
                yield ThinkingEnd(content_index=idx, text=block.text, partial=msg)
        elif isinstance(block, TextBlock):
            if emit_lifecycle_events:
                yield TextStart(content_index=idx, partial=AssistantMessage())
            yield TextDelta(content_index=idx, text=block.text, partial=msg)
            if emit_lifecycle_events:
                yield TextEnd(content_index=idx, text=block.text, partial=msg)
        elif isinstance(block, ToolCall):
            if emit_lifecycle_events:
                yield ToolCallStart(content_index=idx, call_id=block.id, name=block.name, partial=msg)
                yield ToolCallEnd(content_index=idx, tool_call=block, partial=msg)
    reason = (
        msg.stop_reason
        if msg.stop_reason in {"stop", "length", "toolUse"}
        else ("toolUse" if msg.tool_calls else "stop")
    )
    resolved_usage = usage if usage is not None else msg.usage
    yield StreamDone(reason=reason, message=msg, usage=resolved_usage)


def _invoke_scripted_callable(
    fn: Callable[..., ScriptedResult],
    client: ScriptedModelClient,
    context: Context,
    options: StreamOptions | None,
) -> ScriptedResult:
    sig = inspect.signature(fn)
    params = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
    if has_varargs or len(params) == 2:
        return fn(context, options)
    if len(params) == 1:
        return fn(context)
    return fn(client, context, options)


class ScriptedModelClient:
    """Configurable async ModelInvoker test double for streaming and completion calls."""

    def __init__(
        self,
        responses: Sequence[ScriptedItem] | Callable[..., ScriptedResult] = (),
        *,
        default_reply: str | None = None,
        default_usage: TokenUsage | None = None,
        block_until_cancelled: bool = False,
        emit_lifecycle_events: bool = True,
        model: str = "",
    ) -> None:
        self._responder: Callable[..., ScriptedResult] | None = responses if callable(responses) else None
        self._responses: list[ScriptedItem] = [] if callable(responses) else list(responses)
        self._default_reply = default_reply
        self._default_usage = default_usage
        self.block_until_cancelled = block_until_cancelled
        self._emit_lifecycle_events = emit_lifecycle_events
        self.model = model
        self.started_event = asyncio.Event()
        self.calls: int = 0
        self.contexts: list[Context] = []
        self.options_seen: list[StreamOptions | None] = []
        self.last_usage: TokenUsage | None = None

    @property
    def requests(self) -> list[Context]:
        return self.contexts

    def _record_call(self, context: Context, options: StreamOptions | None) -> Context:
        snapshot = Context(
            system_prompt=context.system_prompt,
            messages=tuple(context.messages),
            tools=tuple(context.tools),
        )
        self.contexts.append(snapshot)
        self.options_seen.append(options)
        self.calls += 1
        self.started_event.set()
        return snapshot

    def _resolve_item(
        self,
        snapshot: Context,
        options: StreamOptions | None,
    ) -> tuple[str, object]:
        if self._responder is not None:
            raw: object = _invoke_scripted_callable(self._responder, self, snapshot, options)
        elif self._responses:
            item = self._responses.pop(0)
            raw = _invoke_scripted_callable(item, self, snapshot, options) if callable(item) else item
        elif self._default_reply is not None:
            return "message", (
                AssistantMessage.from_text(self._default_reply, stop_reason="stop"),
                self._default_usage,
            )
        else:
            raise IndexError("ScriptedModelClient has no remaining scripted responses")

        if isinstance(raw, Exception):
            raise raw
        if isinstance(raw, StreamError):
            return "error", raw
        if isinstance(raw, list):
            return "events", raw
        if isinstance(raw, AssistantMessage):
            return "message", (raw, raw.usage if raw.usage is not None else self._default_usage)
        if isinstance(raw, str):
            return "message", (AssistantMessage.from_text(raw, stop_reason="stop"), self._default_usage)
        if isinstance(raw, tuple) and len(raw) == 2:
            first, second = raw
            if isinstance(first, AssistantMessage):
                usage = second if isinstance(second, TokenUsage) else (first.usage or self._default_usage)
                return "message", (first, usage)
            text, calls = str(first), list(second) if second else []
            blocks = ([TextBlock(text=text)] if text else []) + calls
            return "message", (
                AssistantMessage(blocks=tuple(blocks), stop_reason="toolUse" if calls else "stop"),
                self._default_usage,
            )
        raise TypeError(f"Unsupported scripted response item: {type(raw).__name__}")

    async def stream(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AsyncIterator[AssistantMessageEvent]:
        snapshot = self._record_call(context, options)
        if self.block_until_cancelled:
            await asyncio.sleep(30.0)
            yield StreamError(reason="aborted", message=AssistantMessage(), error_message="timeout")
            return

        kind, payload = self._resolve_item(snapshot, options)
        if kind == "error":
            assert isinstance(payload, StreamError)
            yield payload
            return
        if kind == "events":
            assert isinstance(payload, list)
            for ev in payload:
                if isinstance(ev, asyncio.Event):
                    await ev.wait()
                    continue
                if isinstance(ev, BaseException):
                    raise ev
                if isinstance(ev, StreamDone):
                    self.last_usage = ev.usage if ev.usage is not None else self.last_usage
                yield ev
            return

        assert isinstance(payload, tuple)
        reply, usage = payload
        assert isinstance(reply, AssistantMessage)
        self.last_usage = usage if usage is not None else self.last_usage
        async for ev in emit_assistant_message(
            reply,
            usage=usage,
            emit_lifecycle_events=self._emit_lifecycle_events,
        ):
            yield ev

    async def complete(
        self,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AssistantMessage:
        snapshot = self._record_call(context, options)
        kind, payload = self._resolve_item(snapshot, options)
        if kind == "error":
            assert isinstance(payload, StreamError)
            raise RuntimeError(payload.error_message)
        if kind == "events":
            assert isinstance(payload, list)
            for ev in payload:
                if isinstance(ev, StreamError):
                    raise RuntimeError(ev.error_message)
                if isinstance(ev, StreamDone):
                    self.last_usage = ev.usage if ev.usage is not None else self.last_usage
                    return ev.message
            raise AssertionError("ScriptedModelClient event list did not emit StreamDone")
        assert isinstance(payload, tuple)
        reply, usage = payload
        assert isinstance(reply, AssistantMessage)
        self.last_usage = usage if usage is not None else self.last_usage
        return reply

    async def aclose(self) -> None:
        return None


FakeModelInvoker = ScriptedModelClient


class MockChannel:
    """Configurable ChannelAdapter test double for local, remote, and opaque channels."""

    def __init__(
        self,
        channel_id: str = "feishu",
        *,
        chat_prefixes: tuple[str, ...] = ("feishu:",),
        allowed_chat_id: str | None = "feishu:1001",
        owns_fn: Callable[[str], bool] | None = None,
        mirrors_proactive_to_peers: bool = False,
        receives_proactive_mirror: bool = False,
        default_chat_id: str | None = None,
        supports_attachments: bool = True,
        supports_streaming: bool = False,
        lifecycle_log: list[str] | None = None,
        secret_token: str = "",
        ready: bool = True,
        ready_requires_running: bool = False,
    ) -> None:
        self.channel_id = channel_id
        self.chat_prefixes = chat_prefixes
        self.mirrors_proactive_to_peers = mirrors_proactive_to_peers
        self.receives_proactive_mirror = receives_proactive_mirror
        self._allowed_chat_id = allowed_chat_id
        self._owns_fn = owns_fn
        self.capabilities = ChannelCapabilities(
            chat_prefixes=chat_prefixes,
            mirrors_proactive_to_peers=mirrors_proactive_to_peers,
            receives_proactive_mirror=receives_proactive_mirror,
            default_chat_id=default_chat_id if default_chat_id is not None else (allowed_chat_id or ""),
            supports_attachments=supports_attachments,
            supports_streaming=supports_streaming,
        )
        self.ready = ready
        self._ready_requires_running = ready_requires_running
        self.fail_deliver = False
        self.delivered: list[OutboundMessage] = []
        self.delivered_event = asyncio.Event()
        self._lifecycle_log = lifecycle_log if lifecycle_log is not None else []
        self._secret_token = secret_token
        self._running = False

    @classmethod
    def local(cls, *, lifecycle_log: list[str] | None = None) -> MockChannel:
        return cls(
            "local",
            chat_prefixes=("local:",),
            allowed_chat_id=None,
            owns_fn=lambda cid: cid.startswith("local:") and len(cid) > len("local:"),
            mirrors_proactive_to_peers=True,
            receives_proactive_mirror=False,
            default_chat_id="local:main",
            supports_attachments=True,
            supports_streaming=True,
            lifecycle_log=lifecycle_log,
        )

    @classmethod
    def web_mirror_source(cls) -> MockChannel:
        return cls(
            "web",
            chat_prefixes=("web", "web-"),
            allowed_chat_id=None,
            owns_fn=lambda cid: cid == "web" or cid.startswith("web-"),
            mirrors_proactive_to_peers=True,
            receives_proactive_mirror=False,
            default_chat_id="web",
            supports_attachments=False,
            supports_streaming=False,
        )

    @classmethod
    def opaque(
        cls,
        channel_id: str = "feishu",
        *,
        chat_prefixes: tuple[str, ...] | None = None,
        allowed_chat_id: str = "feishu:1001",
        receives_proactive_mirror: bool = False,
        lifecycle_log: list[str] | None = None,
        secret_token: str = "",
        ready_requires_running: bool = False,
    ) -> MockChannel:
        prefixes = chat_prefixes if chat_prefixes is not None else (f"{channel_id}:",)
        return cls(
            channel_id,
            chat_prefixes=prefixes,
            allowed_chat_id=allowed_chat_id,
            mirrors_proactive_to_peers=False,
            receives_proactive_mirror=receives_proactive_mirror,
            default_chat_id=allowed_chat_id,
            lifecycle_log=lifecycle_log,
            secret_token=secret_token,
            ready_requires_running=ready_requires_running,
        )

    def owns(self, chat_id: str) -> bool:
        if self._owns_fn is not None:
            return self._owns_fn(chat_id)
        return self._allowed_chat_id is not None and chat_id == self._allowed_chat_id

    def is_ready(self) -> bool:
        return (self._running and self.ready) if self._ready_requires_running else self.ready

    def status_snapshot(self) -> Mapping[str, object]:
        state: ChannelState = "running" if self._running else "stopped"
        snap: dict[str, object] = {"state": state, "ready": self.is_ready()}
        if self._allowed_chat_id:
            snap["allowed_chat_id"] = self._allowed_chat_id
        if self._secret_token:
            snap["debug_hint"] = f"token={self._secret_token}"
        return snap

    async def start(self, bus: EventBus, registry: ChannelRegistry) -> None:
        del bus, registry
        self._running = True
        self._lifecycle_log.append(f"start:{self.channel_id}")

    async def deliver(self, event: OutboundMessage) -> None:
        if self.fail_deliver:
            raise RuntimeError(f"{self.channel_id} channel deliver boom")
        self.delivered.append(event)
        self.delivered_event.set()

    async def stop(self) -> None:
        self._running = False
        self._lifecycle_log.append(f"stop:{self.channel_id}")
