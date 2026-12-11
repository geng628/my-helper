import { scrollChatToBottomIfPinned } from "./api_ui.js";
import { formatFileSize, parseInboundAttachmentMessage } from "./format.js";
import { escapeHtml, renderMarkdownLite } from "./markdown.js";
import {
  appendReplyActionsRow,
  appendToolStep,
  appendToolUpdate,
  renderMetaRow,
  renderOutboundFiles,
  startToolStep,
} from "./message_parts.js";
import { dom, state } from "./state.js";

export function appendThinkingDelta(wrap, bubble, thinkingState, toolState, text, { deferRender = false } = {}) {
  const chunk = String(text || "");
  if (!chunk) return;
  if (!thinkingState.details) {
    const details = document.createElement("details");
    details.className = "thinking";
    details.open = true;
    const summary = document.createElement("summary");
    const body = document.createElement("div");
    body.className = "thinking-body";
    details.appendChild(summary);
    details.appendChild(body);
    wrap.insertBefore(details, (toolState && toolState.details) || bubble);
    thinkingState.details = details;
    thinkingState.summary = summary;
    thinkingState.body = body;
  }
  if (thinkingState.stepBreak) {
    if (thinkingState.text && !thinkingState.text.endsWith("\n")) {
      thinkingState.text += "\n\n";
    }
    thinkingState.stepBreak = false;
  }
  thinkingState.details.open = true;
  thinkingState.collapsed = false;
  thinkingState.summary.textContent = "推导思路（思考中…）";
  thinkingState.text += chunk;
  if (!deferRender) {
    thinkingState.body.innerHTML = escapeHtml(thinkingState.text);
  }
}

export function markStepBreak(ctx, { runningTool = false } = {}) {
  if (ctx.thinkingState) {
    ctx.thinkingState.stepBreak = true;
    if (runningTool && ctx.thinkingState.details && ctx.thinkingState.text && !ctx.thinkingState.collapsed) {
      ctx.thinkingState.summary.textContent = "推导思路（执行工具中…）";
    }
  }
  if (ctx.replyText) {
    ctx.textStepBreak = true;
  }
}

export function collapseThinking(thinkingState) {
  if (!thinkingState || !thinkingState.details) return;
  thinkingState.summary.textContent = `推导思路（${thinkingState.text.length} 字，点击展开）`;
  if (!thinkingState.collapsed) {
    thinkingState.details.open = false;
    thinkingState.collapsed = true;
  }
}

export function flushStreamRender(ctx) {
  if (!ctx) return;
  if (ctx._rafId != null && typeof cancelAnimationFrame === "function") {
    cancelAnimationFrame(ctx._rafId);
    ctx._rafId = null;
  }
  let didRender = false;
  if (ctx._dirtyThinking && ctx.thinkingState && ctx.thinkingState.body) {
    ctx.thinkingState.body.innerHTML = escapeHtml(ctx.thinkingState.text);
    ctx._dirtyThinking = false;
    didRender = true;
  }
  if (ctx._dirtyText && ctx.bubble) {
    ctx.bubble.innerHTML = renderMarkdownLite(ctx.replyText);
    ctx._dirtyText = false;
    didRender = true;
  }
  const dirtyToolPres = [];
  if (ctx._dirtyToolLive && ctx.toolState && Array.isArray(ctx.toolState.pending)) {
    for (const p of ctx.toolState.pending) {
      if (p && p._dirty && p.liveOutEl) {
        p.liveOutEl.textContent = p.liveText;
        p._dirty = false;
        dirtyToolPres.push(p.liveOutEl);
        didRender = true;
      }
    }
    ctx._dirtyToolLive = false;
  }
  if (didRender) {
    ctx._renderCount = (ctx._renderCount || 0) + 1;
    if (typeof window !== "undefined") {
      const stats = window.__streamRenderStats || (window.__streamRenderStats = { chunks: 0, renders: 0 });
      stats.renders += 1;
    }
  }
  for (const pre of dirtyToolPres) {
    if (typeof pre.scrollHeight === "number") {
      pre.scrollTop = pre.scrollHeight;
    }
  }
  if (ctx._pendingScroll) {
    ctx._pendingScroll = false;
    scrollChatToBottomIfPinned();
  }
}

export function scheduleStreamRender(ctx) {
  if (!ctx) return;
  ctx._pendingScroll = true;
  if (typeof requestAnimationFrame !== "function") {
    flushStreamRender(ctx);
    return;
  }
  if (ctx._rafId == null) {
    ctx._rafId = requestAnimationFrame(() => {
      ctx._rafId = null;
      flushStreamRender(ctx);
    });
  }
}

export function applyStreamEvent(ctx, ev) {
  const recordChunk = () => {
    ctx._chunkCount = (ctx._chunkCount || 0) + 1;
    if (typeof window !== "undefined") {
      const stats = window.__streamRenderStats || (window.__streamRenderStats = { chunks: 0, renders: 0 });
      stats.chunks += 1;
    }
  };
  if (ev.type === "thinking_delta") {
    const hasRaf = typeof requestAnimationFrame === "function";
    appendThinkingDelta(ctx.wrap, ctx.bubble, ctx.thinkingState, ctx.toolState, ev.text, { deferRender: hasRaf });
    if (hasRaf) {
      ctx._dirtyThinking = true;
      recordChunk();
      scheduleStreamRender(ctx);
    } else {
      scrollChatToBottomIfPinned();
    }
  } else if (ev.type === "tool_start") {
    flushStreamRender(ctx);
    markStepBreak(ctx, { runningTool: true });
    startToolStep(ctx.wrap, ctx.bubble, ctx.toolState, ev);
    scrollChatToBottomIfPinned();
  } else if (ev.type === "tool_execution_update") {
    const hasRaf = typeof requestAnimationFrame === "function";
    appendToolUpdate(ctx.wrap, ctx.bubble, ctx.toolState, ev, { deferRender: hasRaf });
    if (hasRaf) {
      ctx._dirtyToolLive = true;
      recordChunk();
      scheduleStreamRender(ctx);
    } else {
      scrollChatToBottomIfPinned();
    }
  } else if (ev.type === "tool_step") {
    flushStreamRender(ctx);
    markStepBreak(ctx);
    appendToolStep(ctx.wrap, ctx.bubble, ctx.toolState, ev);
    scrollChatToBottomIfPinned();
  } else if (ev.type === "text_delta") {
    if (ctx.thinkingState && ctx.thinkingState.details && !ctx.thinkingState.collapsed) {
      flushStreamRender(ctx);
      collapseThinking(ctx.thinkingState);
    }
    const piece = String(ev.text || "");
    if (piece) {
      if (ctx.textStepBreak) {
        if (ctx.replyText && !ctx.replyText.endsWith("\n")) {
          ctx.replyText += "\n\n";
        }
        ctx.textStepBreak = false;
      }
      ctx.replyText += piece;
      ctx._dirtyText = true;
      recordChunk();
      scheduleStreamRender(ctx);
    } else {
      scrollChatToBottomIfPinned();
    }
  } else if (ev.type === "done") {
    flushStreamRender(ctx);
    if (ctx.thinkingState && !ctx.thinkingState.details && ev.thinking) {
      appendThinkingDelta(ctx.wrap, ctx.bubble, ctx.thinkingState, ctx.toolState, ev.thinking);
    }
    collapseThinking(ctx.thinkingState);
    const finalReply = String(ev.reply || ctx.replyText);
    ctx.wrap.setAttribute("data-raw-content", finalReply);
    ctx.bubble.innerHTML = renderMarkdownLite(finalReply);
    if (ctx.toolState && ctx.toolState.details) ctx.toolState.details.open = false;
    if (Array.isArray(ev.files) && ev.files.length > 0) {
      renderOutboundFiles(ctx.wrap, ev.files);
    }
    appendReplyActionsRow(ctx.wrap);
    renderMetaRow(
      ctx.wrap,
      ev.cache,
      ev.consolidation_scheduled,
      ev.compaction_scheduled,
      ev.telemetry,
      typeof state.currentModelLabel === "string" ? state.currentModelLabel : ""
    );
    scrollChatToBottomIfPinned();
  } else if (ev.type === "aborted") {
    flushStreamRender(ctx);
    collapseThinking(ctx.thinkingState);
    if (ctx.toolState && ctx.toolState.pending && ctx.toolState.pending.length > 0) {
      for (const pending of ctx.toolState.pending) {
        pending.item.className = "tool-item";
        pending.item.textContent = `${pending.item.textContent} [已取消]`;
      }
      ctx.toolState.pending = [];
      if (ctx.toolState.summary) ctx.toolState.summary.textContent = "工具调用已取消";
    }
    const noteText = `（${String(ev.reason || "已停止生成")}，本轮未写入历史）`;
    if (ctx.replyText) {
      const note = document.createElement("div");
      note.className = "aborted-note";
      note.textContent = noteText;
      ctx.wrap.appendChild(note);
    } else {
      ctx.bubble.textContent = String(ev.reason || "已停止生成");
    }
    scrollChatToBottomIfPinned();
  } else if (ev.type === "error") {
    flushStreamRender(ctx);
    ctx.wrap.className = `${ctx.wrap.className} error`.trim();
    ctx.bubble.textContent = String(ev.error || "流式对话失败");
    scrollChatToBottomIfPinned();
  }
}

export function buildMessageNode(role, content, extra = {}) {
  const wrap = document.createElement("div");
  const enterCls = extra.animate ? " msg-enter" : "";
  const virtCls = extra.virtualize ? " msg-virtualized" : "";
  wrap.className = `msg ${role}${extra.error ? " error" : ""}${enterCls}${virtCls}`;
  wrap.setAttribute("data-raw-content", String(content || ""));
  if (typeof extra.messageId === "number" && Number.isFinite(extra.messageId) && extra.messageId > 0) {
    wrap.setAttribute("data-msg-id", String(extra.messageId));
  }

  let displayContent = String(content || "");
  let userChips = Array.isArray(extra.attachments) ? extra.attachments : [];
  if (role === "user" && userChips.length === 0) {
    const parsed = parseInboundAttachmentMessage(displayContent);
    if (parsed.attachments.length > 0) {
      userChips = parsed.attachments;
      displayContent = parsed.body;
    }
  }

  if (role === "user" && userChips.length > 0) {
    const chipsWrap = document.createElement("div");
    chipsWrap.className = "user-att-chips";
    for (const att of userChips) {
      const chip = document.createElement("div");
      chip.className = "user-att-chip";
      const label = att.kind === "image" || att.kind === "图片" ? "图片" : "文档";
      const sizePart = att.size || (typeof att.size_bytes === "number" ? formatFileSize(att.size_bytes) : "");
      chip.textContent = `${label} · ${String(att.filename || "")}${sizePart ? ` · ${sizePart}` : ""}`;
      chipsWrap.appendChild(chip);
    }
    wrap.appendChild(chipsWrap);
  }

  const bubble = document.createElement("div");
  bubble.className = role === "assistant" ? "bubble ak-reading" : "bubble";
  if (role === "assistant") {
    bubble.innerHTML = renderMarkdownLite(displayContent);
  } else {
    bubble.textContent = displayContent || (userChips.length > 0 ? "（已发送附件）" : "");
  }
  wrap.appendChild(bubble);

  if (extra.toolCalls && extra.toolCalls.length > 0) {
    const state = { details: null, summary: null, count: 0, pending: [] };
    for (const step of extra.toolCalls) {
      appendToolStep(wrap, bubble, state, step, { openOnCreate: false });
    }
    if (typeof extra.toolCallsCount === "number" && extra.toolCallsCount > extra.toolCalls.length && state.summary) {
      state.summary.textContent = `工具调用轨迹（共 ${extra.toolCallsCount} 步，已展示前 ${extra.toolCalls.length} 步）`;
    }
  }

  if (extra.files && extra.files.length > 0) {
    renderOutboundFiles(wrap, extra.files);
  }

  if (role === "assistant" && !extra.streaming && !extra.error) {
    appendReplyActionsRow(wrap, extra.model || "");
  }

  renderMetaRow(wrap, extra.cache, extra.consolidationScheduled, extra.compactionScheduled, extra.telemetry, extra.model || "");
  return wrap;
}

export function appendMessage(role, content, extra = {}) {
  if (dom.emptyEl) dom.emptyEl.style.display = "none";
  const wrap = buildMessageNode(role, content, extra);
  if (typeof extra.messageId === "number" && Number.isFinite(extra.messageId) && extra.messageId > 0) {
    if (typeof state.loadedMessageIds !== "undefined") state.loadedMessageIds.add(extra.messageId);
    if (typeof state.lastRenderedMessageId !== "undefined" && extra.messageId > state.lastRenderedMessageId) {
      state.lastRenderedMessageId = extra.messageId;
    }
  }
  dom.chatEl.appendChild(wrap);
  scrollChatToBottomIfPinned({ force: Boolean(extra.forceScroll) });
  return wrap;
}
