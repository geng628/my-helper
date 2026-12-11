import {
  auth_fetch,
  cancelDebouncedTask,
  copyTextWithFeedback,
  refreshStatus,
  requestBackendAbort,
  scheduleDebouncedTask,
  scrollChatToBottomIfPinned,
} from "./api_ui.js";
import { formatFileSize, isFileDragEvent, parseSseEventBlock } from "./format.js";
import { loadHistory } from "./history.js";
import { renderPendingAttachments, setUploadStatus } from "./message_parts.js";
import { refreshSessions } from "./sidebar.js";
import { dom, state } from "./state.js";
import { appendMessage, applyStreamEvent, flushStreamRender } from "./stream_messages.js";
import { loadWorkbenchMemory } from "./workbench.js";
import { loadWorkbenchUsage } from "./workbench_usage.js";
import { loadWorkbenchWatch } from "./workbench_watch.js";

const MAX_UPLOAD_BYTES = 20 * 1024 * 1024;
let stopFallbackTimer = null;
let composerDragDepth = 0;

export async function uploadSingleFile(file) {
  if (!file) return;
  if (file.size <= 0) {
    setUploadStatus("不能上传空文件。", true);
    return;
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    setUploadStatus(`文件「${file.name || "未命名"}」超过 20 MiB 上限。`, true);
    return;
  }
  const fallbackName = file.type && file.type.startsWith("image/") ? "pasted_image.png" : "upload.bin";
  const fileName = file.name || fallbackName;
  setUploadStatus(`正在上传：${fileName}…`, false);
  try {
    const resp = await auth_fetch("/api/uploads", {
      method: "POST",
      headers: {
        "X-Filename": encodeURIComponent(fileName),
        "Content-Type": file.type || "application/octet-stream",
      },
      body: file,
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      setUploadStatus(data.error || `上传失败（HTTP ${resp.status}）`, true);
      return;
    }
    state.pendingAttachments.push(data);
    renderPendingAttachments();
    setUploadStatus("", false);
  } catch (err) {
    setUploadStatus(`上传请求异常：${err}`, true);
  }
}

/* ============ 流式对话主循环 ============ */
export async function sendMessage(overrideText = null) {
  const text = (overrideText !== null ? String(overrideText) : dom.inputEl.value).trim();
  if ((!text && state.pendingAttachments.length === 0) || state.busy) return;
  const attached = state.pendingAttachments.slice();
  state.pendingAttachments = [];
  renderPendingAttachments();
  setUploadStatus("", false);

  state.busy = true;
  dom.sendBtn.disabled = true;
  dom.stopBtn.classList.remove("hidden");
  dom.stopBtn.disabled = false;
  dom.stopBtn.textContent = "停止";
  if (overrideText === null) {
    dom.inputEl.value = "";
    dom.inputEl.style.height = "auto";
  }

  const targetChatId = state.chatId;
  const userWrap = appendMessage("user", text, { attachments: attached, forceScroll: true, animate: true });
  const wrap = appendMessage("assistant", "思考与执行工具中…", { streaming: true, animate: true });
  const bubble = wrap.querySelector(".bubble");
  const streamCtx = {
    wrap,
    bubble,
    toolState: { details: null, summary: null, count: 0, pending: [] },
    thinkingState: { details: null, summary: null, body: null, text: "", collapsed: false, stepBreak: false },
    replyText: "",
    textStepBreak: false,
    _rafId: null,
    _dirtyText: false,
    _dirtyThinking: false,
    _dirtyToolLive: false,
    _pendingScroll: false,
    _chunkCount: 0,
    _renderCount: 0,
  };
  let streamClosedCleanly = false;
  let turnSucceeded = false;
  const controller = new AbortController();
  state.activeAbortController = controller;
  state.activeStreamChatId = targetChatId;
  state.activeStreamSawAppendEcho = false;

  function handleSseBlock(block) {
    if (state.chatId !== targetChatId) return;
    const parsed = parseSseEventBlock(block);
    if (!parsed.data) return;
    let ev;
    try {
      ev = JSON.parse(parsed.data);
    } catch (_) {
      return;
    }
    if (parsed.event && !ev.type) {
      ev.type = parsed.event;
    }
    if (ev.type === "done") {
      turnSucceeded = true;
      const doneMsgId =
        typeof ev.message_id === "number" && Number.isFinite(ev.message_id) && ev.message_id > 0
          ? Math.floor(ev.message_id)
          : 0;
      if (doneMsgId > 0) {
        streamCtx.wrap.setAttribute("data-msg-id", String(doneMsgId));
        userWrap.setAttribute("data-paired-assistant-id", String(doneMsgId));
        state.loadedMessageIds.add(doneMsgId);
        if (doneMsgId > state.lastRenderedMessageId) {
          state.lastRenderedMessageId = doneMsgId;
        }
      }
      state.lastCompletedLocalTurn = {
        chatId: targetChatId,
        messageId: doneMsgId,
        atMs: Date.now(),
        awaitingEcho: !state.activeStreamSawAppendEcho,
      };
      cancelDebouncedTask("history");
    }
    if (ev.type === "done" || ev.type === "error" || ev.type === "aborted") streamClosedCleanly = true;
    applyStreamEvent(streamCtx, ev);
  }

  const payload = { message: text, chat_id: targetChatId };
  if (attached.length > 0) {
    payload.attachments = attached.map((a) => a.rel_path);
  }

  try {
    const res = await auth_fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });
    if (state.chatId !== targetChatId) return;
    if (!res.ok) {
      const data = await res.json().catch(() => ({}));
      wrap.classList.add("error");
      bubble.textContent = data.error || `请求失败（HTTP ${res.status}）`;
    } else if (res.body) {
      const reader = res.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";
      while (true) {
        const { value, done } = await reader.read();
        if (value) {
          buffer += decoder.decode(value, { stream: !done }).replace(/\r\n/g, "\n");
          let sep;
          while ((sep = buffer.indexOf("\n\n")) !== -1) {
            const block = buffer.slice(0, sep);
            buffer = buffer.slice(sep + 2);
            if (block.trim()) handleSseBlock(block);
          }
        }
        if (done) {
          buffer += decoder.decode().replace(/\r\n/g, "\n");
          if (buffer.trim()) handleSseBlock(buffer);
          break;
        }
      }
      if (state.chatId === targetChatId && !streamClosedCleanly && !streamCtx.replyText) {
        wrap.classList.add("error");
        bubble.textContent = "连接已提前中断，未收到完整回复。";
      }
    }
  } catch (err) {
    if (state.chatId !== targetChatId) return;
    if (err && err.name === "AbortError") {
      if (!streamClosedCleanly) {
        applyStreamEvent(streamCtx, { type: "aborted", reason: "已停止生成" });
      }
    } else {
      wrap.classList.add("error");
      bubble.textContent = `网络异常：${err}`;
    }
  } finally {
    flushStreamRender(streamCtx);
    if (stopFallbackTimer) {
      clearTimeout(stopFallbackTimer);
      stopFallbackTimer = null;
    }
    if (state.activeAbortController === controller) {
      state.activeAbortController = null;
      state.activeStreamChatId = null;
    }
    state.busy = false;
    dom.sendBtn.disabled = false;
    dom.stopBtn.classList.add("hidden");
    dom.stopBtn.disabled = false;
    dom.stopBtn.textContent = "停止";
    dom.inputEl.focus();
    refreshStatus();
    if (turnSucceeded) {
      refreshSessions();
      if (state.wbOpen) {
        if (state.wbActiveTab === "watch") loadWorkbenchWatch();
        else if (state.wbActiveTab === "memory") loadWorkbenchMemory();
        else if (state.wbActiveTab === "usage") loadWorkbenchUsage({ quiet: true });
      }
    }
    if (state.pendingBusyHistorySync.chatId && state.pendingBusyHistorySync.chatId === state.chatId) {
      const forcePending = Boolean(state.pendingBusyHistorySync.forceRerender);
      state.pendingBusyHistorySync = { chatId: "", forceRerender: false };
      scheduleDebouncedTask("history", () => {
        if (!state.busy) loadHistory({ preserveScroll: true, forceRerender: forcePending });
      });
    }
  }
}

export function canAcceptComposerFileDrop(ev) {
  const loginOpen = Boolean(dom.loginOverlay && dom.loginOverlay.classList.contains("open"));
  return isFileDragEvent(ev) && !state.busy && !loginOpen;
}

export function bindComposerEvents() {
  dom.chatEl.addEventListener("click", (ev) => {
    const quickChip = ev.target && ev.target.closest ? ev.target.closest(".quick-chip") : null;
    if (quickChip) {
      const prompt = quickChip.getAttribute("data-quick") || "";
      if (prompt) sendMessage(prompt);
      return;
    }
    const copyCodeBtn = ev.target && ev.target.closest ? ev.target.closest(".code-copy-btn") : null;
    if (copyCodeBtn) {
      const block = copyCodeBtn.closest(".code-block");
      const codeEl = block && block.querySelector("pre code");
      if (codeEl) copyTextWithFeedback(codeEl.textContent || "", copyCodeBtn, "复制");
      return;
    }
    const copyReplyBtn = ev.target && ev.target.closest ? ev.target.closest(".copy-reply-btn") : null;
    if (copyReplyBtn) {
      const wrap = copyReplyBtn.closest(".msg");
      const raw = (wrap && wrap.getAttribute("data-raw-content")) || "";
      const bubbleEl = wrap && wrap.querySelector(".bubble");
      copyTextWithFeedback(raw || (bubbleEl ? bubbleEl.textContent || "" : ""), copyReplyBtn, "复制全文");
    }
  });
  dom.stopBtn.addEventListener("click", () => {
    if (!state.activeAbortController) return;
    dom.stopBtn.disabled = true;
    dom.stopBtn.textContent = "停止中…";
    const controller = state.activeAbortController;
    requestBackendAbort(state.activeStreamChatId || state.chatId);
    if (stopFallbackTimer) clearTimeout(stopFallbackTimer);
    stopFallbackTimer = setTimeout(() => {
      if (state.activeAbortController === controller) controller.abort();
    }, 1500);
  });

  dom.sendBtn.addEventListener("click", () => sendMessage());
  if (dom.uploadBtn && dom.fileInputEl) {
    dom.uploadBtn.addEventListener("click", () => {
      if (!state.busy) dom.fileInputEl.click();
    });
    dom.fileInputEl.addEventListener("change", async () => {
      const files = Array.from(dom.fileInputEl.files || []);
      dom.fileInputEl.value = "";
      for (const file of files) {
        await uploadSingleFile(file);
      }
    });
  }

  dom.inputEl.addEventListener("paste", async (ev) => {
    const items = ev.clipboardData && ev.clipboardData.items ? Array.from(ev.clipboardData.items) : [];
    const files = items
      .filter((item) => item.kind === "file")
      .map((item) => item.getAsFile())
      .filter(Boolean);
    if (files.length === 0) return;
    ev.preventDefault();
    for (const file of files) {
      await uploadSingleFile(file);
    }
  });

  window.addEventListener("dragover", (ev) => {
    if (isFileDragEvent(ev)) {
      ev.preventDefault();
    }
  });
  window.addEventListener("drop", (ev) => {
    if (isFileDragEvent(ev)) {
      ev.preventDefault();
    }
  });
  dom.composerBoxEl.addEventListener("dragenter", (ev) => {
    if (canAcceptComposerFileDrop(ev)) {
      ev.preventDefault();
      composerDragDepth += 1;
      dom.composerBoxEl.classList.add("drag-over");
    }
  });
  dom.composerBoxEl.addEventListener("dragover", (ev) => {
    if (isFileDragEvent(ev)) {
      ev.preventDefault();
    }
  });
  dom.composerBoxEl.addEventListener("dragleave", () => {
    composerDragDepth = Math.max(0, composerDragDepth - 1);
    if (composerDragDepth === 0) dom.composerBoxEl.classList.remove("drag-over");
  });
  dom.composerBoxEl.addEventListener("drop", async (ev) => {
    const hasFiles = isFileDragEvent(ev);
    if (hasFiles) ev.preventDefault();
    composerDragDepth = 0;
    dom.composerBoxEl.classList.remove("drag-over");
    if (!canAcceptComposerFileDrop(ev)) return;
    const files = ev.dataTransfer && ev.dataTransfer.files ? Array.from(ev.dataTransfer.files) : [];
    for (const file of files) {
      await uploadSingleFile(file);
    }
  });

  dom.inputEl.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" && !ev.shiftKey && !ev.isComposing) {
      ev.preventDefault();
      sendMessage();
    }
  });
  dom.inputEl.addEventListener("input", () => {
    dom.inputEl.style.height = "auto";
    dom.inputEl.style.height = `${Math.min(160, dom.inputEl.scrollHeight)}px`;
  });
}
