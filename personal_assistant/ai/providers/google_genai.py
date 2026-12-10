"""Layer 1 原生 Google Gemini API 纯异步翻译器（api = "google-generative-ai"）：支持原生思考与函数调用。"""
from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from urllib.parse import quote

from personal_assistant.ai.protocol import (
    THINKING_BUDGETS,
    AssistantBlock,
    AssistantMessage,
    AssistantMessageEvent,
    Context,
    DoneReason,
    ModelProfile,
    StreamDone,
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
    ToolCallDelta,
    ToolCallEnd,
    ToolCallStart,
    ToolResultMessage,
    ToolSchema,
    UserMessage,
    clamp_thinking_level,
)
from personal_assistant.ai.providers.http import (
    AsyncPostStream,
    AsyncProviderHttpClient,
    _aclose_async_iter,
    aiter_sse_events,
    build_stream_error,
    non_negative_int,
    running_loop_or_none,
)


# 将中立 ToolSchema 翻译为 Gemini functionDeclarations 条目（零参数工具省略空 OBJECT.properties 防 400）
def _translate_tool_declaration(schema: ToolSchema) -> dict[str, object]:
    properties: dict[str, dict[str, object]] = {}
    for param, desc in schema.parameters.items():
        prop: dict[str, object] = {"type": "STRING", "description": desc}
        if schema.param_enums and param in schema.param_enums:
            prop["enum"] = list(schema.param_enums[param])
        properties[param] = prop
    decl: dict[str, object] = {
        "name": schema.name,
        "description": schema.description,
    }
    if properties:
        params: dict[str, object] = {
            "type": "OBJECT",
            "properties": properties,
        }
        if schema.required_names:
            params["required"] = list(schema.required_names)
        decl["parameters"] = params
    return decl


# 将工具调用 JSON 字符串安全解析为参数字典
def _parse_function_args(raw_arguments: str) -> dict[str, object]:
    try:
        parsed = json.loads(raw_arguments or "{}")
    except (json.JSONDecodeError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


# 将中立消息序列翻译为 Gemini contents 数组（合并连续 ToolResultMessage 为单条 user functionResponse）
def _serialize_contents(context: Context) -> list[dict[str, object]]:
    contents: list[dict[str, object]] = []
    for msg in context.messages:
        if isinstance(msg, UserMessage):
            part: dict[str, object] = {"text": msg.content}
            if contents and contents[-1]["role"] == "user":
                parts_list = contents[-1]["parts"]
                assert isinstance(parts_list, list)
                parts_list.append(part)
            else:
                contents.append({"role": "user", "parts": [part]})
        elif isinstance(msg, AssistantMessage):
            model_parts: list[dict[str, object]] = []
            for block in msg.blocks:
                if isinstance(block, ThinkingBlock):
                    # 跳过 Anthropic 等异构协议的加密隐藏思维链，防止密文误作为 Gemini thoughtSignature 发出
                    if block.redacted:
                        continue
                    if block.text or block.signature:
                        t_part: dict[str, object] = {"thought": True, "text": block.text}
                        if block.signature:
                            t_part["thoughtSignature"] = block.signature
                        model_parts.append(t_part)
                elif isinstance(block, TextBlock):
                    if block.text:
                        model_parts.append({"text": block.text})
                elif isinstance(block, ToolCall):
                    fc_body: dict[str, object] = {
                        "name": block.name,
                        "args": _parse_function_args(block.arguments),
                    }
                    if block.id:
                        fc_body["id"] = block.id
                    fc_part: dict[str, object] = {"functionCall": fc_body}
                    if block.thought_signature:
                        fc_part["thoughtSignature"] = block.thought_signature
                    model_parts.append(fc_part)
            if model_parts:
                contents.append({"role": "model", "parts": model_parts})
        elif isinstance(msg, ToolResultMessage):
            response_obj: dict[str, object] = (
                {"error": msg.content} if msg.is_error else {"result": msg.content}
            )
            fr_body: dict[str, object] = {
                "name": msg.tool_name,
                "response": response_obj,
            }
            if msg.tool_call_id:
                fr_body["id"] = msg.tool_call_id
            fr_part: dict[str, object] = {"functionResponse": fr_body}
            if contents and contents[-1]["role"] == "user":
                parts_list = contents[-1]["parts"]
                assert isinstance(parts_list, list)
                parts_list.append(fr_part)
            else:
                contents.append({"role": "user", "parts": [fr_part]})
    return contents


# 将 Gemini finishReason 映射为中立 DoneReason
def _map_finish_reason(raw_reason: str | None, *, has_tool_calls: bool) -> DoneReason:
    if raw_reason == "MAX_TOKENS":
        return "length"
    if has_tool_calls:
        return "toolUse"
    return "stop"


# 原生 Google Gemini API 纯异步翻译器
@dataclass
class GoogleGenAIProvider:
    api: str = "google-generative-ai"
    http_client: AsyncProviderHttpClient | None = field(default=None, kw_only=True)
    post_stream: AsyncPostStream | None = field(default=None, kw_only=True)
    _owned_http_client: AsyncProviderHttpClient | None = field(default=None, init=False, repr=False)
    _owned_http_loop: asyncio.AbstractEventLoop | None = field(default=None, init=False, repr=False)

    # 解析实际使用的异步流式 POST 函数（优先显式注入，其次外部客户端，最后按当前事件循环懒创建自有 httpx 连接池）
    def _resolve_post_stream(self) -> AsyncPostStream:
        if self.post_stream is not None:
            return self.post_stream
        if self.http_client is not None:
            return self.http_client.post_stream
        current_loop = running_loop_or_none()
        if (
            self._owned_http_client is None
            or self._owned_http_client.is_closed
            or (
                current_loop is not None
                and self._owned_http_loop is not None
                and self._owned_http_loop is not current_loop
            )
        ):
            self._owned_http_client = AsyncProviderHttpClient()
            self._owned_http_loop = current_loop
        return self._owned_http_client.post_stream

    # 异步关闭仅由本翻译器懒创建的底层 httpx 客户端（容忍已关闭旧事件循环）
    async def aclose(self) -> None:
        if self._owned_http_client is not None:
            client = self._owned_http_client
            owner_loop = self._owned_http_loop
            self._owned_http_client = None
            self._owned_http_loop = None
            if owner_loop is None or not owner_loop.is_closed():
                await client.aclose()

    # 组装 Gemini :streamGenerateContent?alt=sse 请求地址、JSON 载荷与 x-goog-api-key 鉴权头
    def _build_request(
        self,
        model: ModelProfile,
        context: Context,
        options: StreamOptions | None,
    ) -> tuple[str, dict[str, object], dict[str, str]]:
        base = model.base_url.rstrip("/")
        prefix = base if base.endswith(("/v1beta", "/v1", "/v1alpha")) else f"{base}/v1beta"
        raw_model = model.model.strip()
        model_id = raw_model[len("models/") :] if raw_model.startswith("models/") else raw_model
        url = f"{prefix}/models/{quote(model_id, safe='')}:streamGenerateContent?alt=sse"

        gen_cfg: dict[str, object] = {}
        temp = options.temperature if (options is not None and options.temperature is not None) else model.temperature
        gen_cfg["temperature"] = temp
        max_tok = options.max_tokens if (options is not None and options.max_tokens is not None) else model.max_tokens
        if max_tok is not None:
            gen_cfg["maxOutputTokens"] = max_tok
        reasoning = options.reasoning if (options is not None and options.reasoning is not None) else model.reasoning
        if reasoning != "off":
            clamped = clamp_thinking_level(reasoning, ("minimal", "low", "medium", "high", "xhigh"))
            gen_cfg["thinkingConfig"] = {
                "includeThoughts": True,
                "thinkingBudget": THINKING_BUDGETS[clamped],
            }

        payload: dict[str, object] = {
            "contents": _serialize_contents(context),
            "generationConfig": gen_cfg,
        }
        if context.system_prompt:
            payload["systemInstruction"] = {"parts": [{"text": context.system_prompt}]}
        if context.tools:
            payload["tools"] = [
                {"functionDeclarations": [_translate_tool_declaration(schema) for schema in context.tools]}
            ]

        headers = {"x-goog-api-key": model.api_key}
        return url, payload, headers

    # 异步发送原生 Gemini 流式请求并解析 SSE 分片吐出 12 种统一事件（普通异常收敛为 StreamError，CancelledError 原样穿透）
    async def stream(
        self,
        model: ModelProfile,
        context: Context,
        options: StreamOptions | None = None,
    ) -> AsyncIterator[AssistantMessageEvent]:
        t0 = time.perf_counter()
        blocks: list[AssistantBlock] = []
        usage: TokenUsage | None = None
        ttft_ms: float | None = None
        finish_reason_raw: str | None = None

        thinking_idx: int | None = None
        thinking_open = False
        thinking_buf: list[str] = []
        thinking_sig = ""

        text_idx: int | None = None
        text_open = False
        text_buf: list[str] = []

        call_seq = 0

        # 生成当前不可变部分消息快照
        def snapshot() -> AssistantMessage:
            return AssistantMessage(blocks=tuple(blocks))

        # 闭合当前打开的思维链内容块并返回 ThinkingEnd（同步清零当前块签名防泄漏至后续块）
        def close_thinking() -> AssistantMessageEvent | None:
            nonlocal thinking_open, thinking_sig
            if thinking_open and thinking_idx is not None:
                full = "".join(thinking_buf)
                blocks[thinking_idx] = ThinkingBlock(text=full, signature=thinking_sig)
                thinking_open = False
                thinking_sig = ""
                return ThinkingEnd(content_index=thinking_idx, text=full, partial=snapshot())
            return None

        # 闭合当前打开的正文内容块并返回 TextEnd
        def close_text() -> AssistantMessageEvent | None:
            nonlocal text_open
            if text_open and text_idx is not None:
                full = "".join(text_buf)
                blocks[text_idx] = TextBlock(text=full)
                text_open = False
                return TextEnd(content_index=text_idx, text=full, partial=snapshot())
            return None

        yield StreamStart(partial=snapshot())

        line_iter: AsyncIterator[str] | None = None
        sse_iter: AsyncIterator[tuple[str, str]] | None = None
        try:
            url, payload, headers = self._build_request(model, context, options)
            line_iter = self._resolve_post_stream()(url, payload, headers)
            sse_iter = aiter_sse_events(line_iter)
            async for _, data_str in sse_iter:
                if data_str == "[DONE]":
                    break
                chunk = json.loads(data_str)
                if not isinstance(chunk, dict):
                    continue
                if chunk.get("error") is not None:
                    raise RuntimeError(f"Gemini 流式响应返回错误：{chunk['error']}")

                meta = chunk.get("usageMetadata")
                if isinstance(meta, dict):
                    prompt_tokens = non_negative_int(meta.get("promptTokenCount"))
                    cached_tokens = non_negative_int(meta.get("cachedContentTokenCount"))
                    completion_tokens = non_negative_int(meta.get("candidatesTokenCount")) + non_negative_int(
                        meta.get("thoughtsTokenCount")
                    )
                    if prompt_tokens > 0:
                        cached_tokens = min(cached_tokens, prompt_tokens)
                    usage = TokenUsage(
                        prompt_tokens=prompt_tokens,
                        cached_tokens=cached_tokens,
                        completion_tokens=completion_tokens,
                    )

                candidates = chunk.get("candidates")
                if not isinstance(candidates, list) or not candidates or not isinstance(candidates[0], dict):
                    continue
                first = candidates[0]
                raw_finish = first.get("finishReason")
                if isinstance(raw_finish, str) and raw_finish:
                    finish_reason_raw = raw_finish
                content_obj = first.get("content")
                parts = content_obj.get("parts") if isinstance(content_obj, dict) else None
                if not isinstance(parts, list):
                    continue

                for part in parts:
                    if not isinstance(part, dict):
                        continue
                    if part.get("thought") is True:
                        raw_piece = part.get("text")
                        piece = raw_piece if isinstance(raw_piece, str) else ""
                        raw_sig = part.get("thoughtSignature")
                        sig = raw_sig if isinstance(raw_sig, str) else ""
                        if sig:
                            thinking_sig = sig
                        if not piece and not sig:
                            continue
                        closed_text = close_text()
                        if closed_text is not None:
                            yield closed_text
                        if not thinking_open:
                            thinking_idx = len(blocks)
                            thinking_buf = []
                            blocks.append(ThinkingBlock(text="", signature=thinking_sig))
                            thinking_open = True
                            yield ThinkingStart(content_index=thinking_idx, partial=snapshot())
                        assert thinking_idx is not None
                        if piece:
                            if ttft_ms is None:
                                ttft_ms = round((time.perf_counter() - t0) * 1000, 3)
                            thinking_buf.append(piece)
                            blocks[thinking_idx] = ThinkingBlock(
                                text="".join(thinking_buf),
                                signature=thinking_sig,
                            )
                            yield ThinkingDelta(
                                content_index=thinking_idx,
                                text=piece,
                                partial=snapshot(),
                            )
                        else:
                            blocks[thinking_idx] = ThinkingBlock(
                                text="".join(thinking_buf),
                                signature=thinking_sig,
                            )
                        continue

                    if "functionCall" in part and isinstance(part["functionCall"], dict):
                        if ttft_ms is None:
                            ttft_ms = round((time.perf_counter() - t0) * 1000, 3)
                        closed_thinking = close_thinking()
                        if closed_thinking is not None:
                            yield closed_thinking
                        closed_text = close_text()
                        if closed_text is not None:
                            yield closed_text
                        fc = part["functionCall"]
                        call_seq += 1
                        raw_id = fc.get("id")
                        call_id = raw_id if isinstance(raw_id, str) and raw_id else f"gemini_call_{call_seq}"
                        raw_name = fc.get("name")
                        fn_name = raw_name if isinstance(raw_name, str) else ""
                        raw_args = fc.get("args")
                        args_json = json.dumps(raw_args if isinstance(raw_args, dict) else {}, ensure_ascii=False)
                        raw_fc_sig = part.get("thoughtSignature")
                        fc_sig = raw_fc_sig if isinstance(raw_fc_sig, str) else ""
                        cidx = len(blocks)
                        blocks.append(ToolCall(id=call_id, name=fn_name, arguments="", thought_signature=fc_sig))
                        yield ToolCallStart(
                            content_index=cidx,
                            call_id=call_id,
                            name=fn_name,
                            partial=snapshot(),
                        )
                        final_tc = ToolCall(
                            id=call_id,
                            name=fn_name,
                            arguments=args_json,
                            thought_signature=fc_sig,
                        )
                        blocks[cidx] = final_tc
                        yield ToolCallDelta(content_index=cidx, delta=args_json, partial=snapshot())
                        yield ToolCallEnd(content_index=cidx, tool_call=final_tc, partial=snapshot())
                        continue

                    raw_text = part.get("text")
                    raw_part_sig = part.get("thoughtSignature")
                    part_sig = raw_part_sig if isinstance(raw_part_sig, str) else ""
                    if isinstance(raw_text, str) and raw_text:
                        if ttft_ms is None:
                            ttft_ms = round((time.perf_counter() - t0) * 1000, 3)
                        closed_thinking = close_thinking()
                        if closed_thinking is not None:
                            yield closed_thinking
                        if not text_open:
                            text_idx = len(blocks)
                            text_buf = []
                            blocks.append(TextBlock(text=""))
                            text_open = True
                            yield TextStart(content_index=text_idx, partial=snapshot())
                        text_buf.append(raw_text)
                        assert text_idx is not None
                        blocks[text_idx] = TextBlock(text="".join(text_buf))
                        yield TextDelta(content_index=text_idx, text=raw_text, partial=snapshot())
                    if part_sig:
                        # Gemini 可能在无 thought=true 的非空文本或末尾空文本分片上附带 thoughtSignature，保真为仅签名 ThinkingBlock
                        closed_text = close_text()
                        if closed_text is not None:
                            yield closed_text
                        thinking_sig = part_sig
                        if not thinking_open:
                            thinking_idx = len(blocks)
                            thinking_buf = []
                            blocks.append(ThinkingBlock(text="", signature=thinking_sig))
                            thinking_open = True
                            yield ThinkingStart(content_index=thinking_idx, partial=snapshot())
                        else:
                            assert thinking_idx is not None
                            blocks[thinking_idx] = ThinkingBlock(
                                text="".join(thinking_buf),
                                signature=thinking_sig,
                            )

            closed_thinking = close_thinking()
            if closed_thinking is not None:
                yield closed_thinking
            closed_text = close_text()
            if closed_text is not None:
                yield closed_text
            has_tools = any(isinstance(b, ToolCall) for b in blocks)
            done_reason = _map_finish_reason(finish_reason_raw, has_tool_calls=has_tools)
            final_msg = AssistantMessage(blocks=tuple(blocks), stop_reason=done_reason, usage=usage)
            yield StreamDone(
                reason=done_reason,
                message=final_msg,
                usage=usage,
                ttft_ms=ttft_ms,
                latency_ms=round((time.perf_counter() - t0) * 1000, 3),
            )
        except Exception as exc:  # noqa: BLE001
            yield build_stream_error(
                exc,
                blocks=blocks,
                usage=usage,
                started_at=t0,
            )
        finally:
            if sse_iter is not None:
                await _aclose_async_iter(sse_iter)
            if line_iter is not None:
                await _aclose_async_iter(line_iter)
