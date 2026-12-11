import { auth_fetch, scrollChatToBottomIfPinned } from "./api_ui.js";
import { createLinearSvgIcon, formatCacheLine, formatFileSize, formatMs, formatTelemetryLine } from "./format.js";
import { escapeHtml } from "./markdown.js";
import { dom, readStoredBearerToken, state } from "./state.js";

const MAX_TOOL_LIVE_CHARS = 4000;

export function renderOutboundFiles(wrap, files) {
  if (!Array.isArray(files) || files.length === 0) return;
  const listEl = document.createElement("div");
  listEl.className = "file-cards";
  for (const file of files) {
    if (!file || typeof file.rel_path !== "string" || !file.rel_path) continue;
    const card = document.createElement("div");
    card.className = "file-card";

    const iconBox = document.createElement("div");
    iconBox.className = "file-card-icon";
    iconBox.setAttribute("aria-hidden", "true");
    iconBox.appendChild(createLinearSvgIcon(file.kind === "image" ? "image" : "file", 19));

    const info = document.createElement("div");
    info.className = "file-card-info";

    const nameEl = document.createElement("div");
    nameEl.className = "file-card-name";
    const safeName = String(file.filename || file.rel_path);
    nameEl.textContent = safeName;
    nameEl.title = safeName;
    info.appendChild(nameEl);

    const metaEl = document.createElement("div");
    metaEl.className = "file-card-meta";
    const sizeLabel = formatFileSize(file.size_bytes);
    const mimeLabel = String(file.media_type || file.mime_type || "");
    metaEl.textContent = [sizeLabel, mimeLabel].filter(Boolean).join(" · ");
    info.appendChild(metaEl);

    if (file.caption) {
      const capEl = document.createElement("div");
      capEl.className = "file-card-caption";
      capEl.textContent = String(file.caption);
      info.appendChild(capEl);
    }

    const dlLink = document.createElement("a");
    dlLink.className = "file-card-dl";
    const dlUrl = `/api/workspace/file?path=${encodeURIComponent(file.rel_path)}`;
    dlLink.href = dlUrl;
    dlLink.download = safeName;
    dlLink.appendChild(createLinearSvgIcon("download", 13));
    const dlText = document.createElement("span");
    dlText.textContent = "下载";
    dlLink.appendChild(dlText);
    dlLink.addEventListener("click", async (ev) => {
      const bearerToken = readStoredBearerToken();
      if (!bearerToken) return;
      ev.preventDefault();
      try {
        const resp = await auth_fetch(dlUrl);
        if (!resp.ok) return;
        const blob = await resp.blob();
        const objUrl = URL.createObjectURL(blob);
        const tmp = document.createElement("a");
        tmp.href = objUrl;
        tmp.download = safeName;
        document.body.appendChild(tmp);
        tmp.click();
        tmp.remove();
        setTimeout(() => URL.revokeObjectURL(objUrl), 2000);
      } catch (_) {}
    });

    card.appendChild(iconBox);
    card.appendChild(info);
    card.appendChild(dlLink);
    listEl.appendChild(card);
  }
  if (listEl.children.length > 0) {
    wrap.appendChild(listEl);
  }
}

export function appendReplyActionsRow(wrap, explicitModel = "") {
  if (wrap.querySelector && wrap.querySelector(".msg-footer")) return null;
  const footer = document.createElement("div");
  footer.className = "msg-footer";

  const actions = document.createElement("div");
  actions.className = "msg-actions";

  const copyBtn = document.createElement("button");
  copyBtn.type = "button";
  copyBtn.className = "copy-reply-btn";
  copyBtn.textContent = "复制全文";
  actions.appendChild(copyBtn);

  const modelText = String(explicitModel || (typeof state.currentModelLabel === "string" ? state.currentModelLabel : "")).trim();
  if (modelText) {
    const sep = document.createElement("span");
    sep.textContent = "·";
    const modelSpan = document.createElement("span");
    modelSpan.textContent = modelText;
    actions.appendChild(sep);
    actions.appendChild(modelSpan);
  }

  footer.appendChild(actions);
  wrap.appendChild(footer);
  return footer;
}

export function renderMetaRow(wrap, cache, consolidationScheduled, compactionScheduled, telemetry, model = "") {
  const items = [];
  const cleanModel = String(model || "").trim();
  if (cleanModel) items.push({ text: cleanModel, cls: "meta-model-tag" });
  const perfText = formatTelemetryLine(telemetry);
  if (perfText) items.push({ text: perfText, cls: "" });
  const cacheText = formatCacheLine(cache);
  if (cacheText) items.push({ text: cacheText, cls: "" });
  if (consolidationScheduled) items.push({ text: "后台沉淀长期记忆中", cls: "badge-mem" });
  if (compactionScheduled) items.push({ text: "后台压缩摘要中", cls: "badge-mem" });
  if (items.length === 0) return;

  const sub = document.createElement("div");
  sub.className = "submeta";
  for (const item of items) {
    const span = document.createElement("span");
    if (item.cls) span.className = item.cls;
    span.textContent = item.text;
    sub.appendChild(span);
  }
  wrap.appendChild(sub);
}

export function ensureToolsPanel(wrap, bubble, state, { openOnCreate = true } = {}) {
  if (!state.details) {
    const details = document.createElement("details");
    details.className = "tools";
    details.open = openOnCreate;
    const summary = document.createElement("summary");
    details.appendChild(summary);
    wrap.insertBefore(details, bubble);
    state.details = details;
    state.summary = summary;
  }
  if (!state.pending) state.pending = [];
}

export function startToolStep(wrap, bubble, state, ev) {
  ensureToolsPanel(wrap, bubble, state, { openOnCreate: true });
  state.details.open = true;
  const toolName = String(ev.tool || "");
  const argsText = String(ev.arguments || "");
  const callId = String(ev.call_id || "");
  state.summary.textContent = `正在调用 ${toolName}…`;
  const item = document.createElement("div");
  item.className = "tool-item pending";
  item.setAttribute("data-call-id", callId);
  item.innerHTML = `<span class="tool-name">[调用中] ${escapeHtml(toolName)}</span>(${escapeHtml(argsText)}) …`;
  state.details.appendChild(item);
  state.pending.push({ callId, item, liveOutEl: null, liveText: "", _dirty: false });
}

export function appendToolUpdate(wrap, bubble, state, ev, { deferRender = false } = {}) {
  const chunk = String(ev && ev.chunk !== undefined ? ev.chunk : "");
  if (!chunk) return;
  ensureToolsPanel(wrap, bubble, state, { openOnCreate: true });
  const callId = String((ev && ev.call_id) || "");
  let target = null;
  if (state.pending && state.pending.length > 0) {
    if (callId) {
      target = state.pending.find((p) => p.callId === callId) || null;
    }
    if (!target) {
      target = state.pending[state.pending.length - 1];
    }
  }
  if (!target) {
    startToolStep(wrap, bubble, state, {
      tool: (ev && ev.tool) || "tool",
      arguments: "",
      call_id: callId,
    });
    target = state.pending[state.pending.length - 1];
  }
  if (!target.liveOutEl) {
    const pre = document.createElement("pre");
    pre.className = "tool-live-out tool-live-output";
    target.item.appendChild(pre);
    target.liveOutEl = pre;
    target.liveText = "";
  }
  let nextText = (target.liveText || "") + chunk;
  if (nextText.length > MAX_TOOL_LIVE_CHARS) {
    nextText = nextText.slice(-MAX_TOOL_LIVE_CHARS);
  }
  target.liveText = nextText;
  if (deferRender) {
    target._dirty = true;
  } else {
    target._dirty = false;
    target.liveOutEl.textContent = nextText;
    if (typeof target.liveOutEl.scrollHeight === "number") {
      target.liveOutEl.scrollTop = target.liveOutEl.scrollHeight;
    }
  }
}

export function appendToolStep(wrap, bubble, state, step, { openOnCreate = true } = {}) {
  ensureToolsPanel(wrap, bubble, state, { openOnCreate });
  const stepCallId = String(step.call_id || "");
  let item = null;
  if (state.pending.length > 0) {
    let idx = -1;
    if (stepCallId) {
      idx = state.pending.findIndex((p) => p.callId === stepCallId);
      if (idx === -1) idx = state.pending.findIndex((p) => !p.callId);
    } else {
      idx = 0;
    }
    if (idx !== -1) {
      item = state.pending.splice(idx, 1)[0].item;
    }
  }
  const isNew = item === null;
  if (isNew) {
    item = document.createElement("div");
  }
  item.className = step && step.is_error ? "tool-item err" : "tool-item";
  state.count += 1;
  state.summary.textContent = `工具调用轨迹（${state.count} 步）`;
  const obs = String(step.observation || "");
  const preview = obs.length > 600 ? obs.slice(0, 600) + "\n…（已折叠）" : obs;
  const durText = typeof step.duration_ms === "number" ? ` (${step.duration_ms.toFixed(1)}ms)` : "";
  item.innerHTML =
    `<span class="tool-name">[Act] ${escapeHtml(step.tool)}</span>(${escapeHtml(step.arguments)})${escapeHtml(durText)}\n` +
    `[Observe] ${escapeHtml(preview)}`;
  if (isNew) {
    state.details.appendChild(item);
  }
}

export function setUploadStatus(text, isError = false) {
  if (!dom.uploadStatusEl) return;
  if (!text) {
    dom.uploadStatusEl.classList.add("hidden");
    dom.uploadStatusEl.textContent = "";
    dom.uploadStatusEl.className = "upload-status hidden";
    return;
  }
  dom.uploadStatusEl.className = `upload-status${isError ? " err" : ""}`;
  dom.uploadStatusEl.textContent = text;
}

export function renderPendingAttachments() {
  if (!dom.pendingAttachmentsEl) return;
  dom.pendingAttachmentsEl.textContent = "";
  if (state.pendingAttachments.length === 0) {
    dom.pendingAttachmentsEl.classList.add("hidden");
    return;
  }
  dom.pendingAttachmentsEl.classList.remove("hidden");
  state.pendingAttachments.forEach((att, idx) => {
    const chip = document.createElement("span");
    chip.className = "attach-chip";
    const label = document.createElement("span");
    const tag = att.kind === "image" ? "[图] " : "[文] ";
    label.textContent = `${tag}${att.filename} · ${formatFileSize(att.size_bytes)}`;
    const removeBtn = document.createElement("button");
    removeBtn.type = "button";
    removeBtn.title = "移除附件";
    removeBtn.textContent = "×";
    removeBtn.addEventListener("click", () => {
      state.pendingAttachments.splice(idx, 1);
      renderPendingAttachments();
    });
    chip.appendChild(label);
    chip.appendChild(removeBtn);
    dom.pendingAttachmentsEl.appendChild(chip);
  });
}
