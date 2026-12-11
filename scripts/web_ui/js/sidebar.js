import { auth_fetch, cancelDebouncedTask, requestBackendAbort, showLiveToast, syncLeftRail } from "./api_ui.js";
import { createLinearSvgIcon, formatGreeting, groupSessionsByDate } from "./format.js";
import { loadHistory, resetHistoryViewState } from "./history.js";
import { renderPendingAttachments, setUploadStatus } from "./message_parts.js";
import { closeModelQuickPopover } from "./model_quick.js";
import { dom, safeLocalGet, safeLocalRemove, safeLocalSet, state } from "./state.js";

let knownSessions = [];

export function setKnownSessions(list) {
  knownSessions = Array.isArray(list) ? list : [];
}

export function updateConvHeading() {
  const hitIdx = knownSessions.findIndex((s) => s.chat_id === state.chatId);
  const hit = hitIdx >= 0 ? knownSessions[hitIdx] : null;
  if (hit && hit.title) {
    dom.convHeadingEl.textContent = hit.title;
  } else {
    dom.convHeadingEl.textContent = state.chatId === "web" ? "默认对话" : "新对话";
  }
  if (typeof dom.convFolioTagEl !== "undefined" && dom.convFolioTagEl) {
    const folioNum = hitIdx >= 0 ? hitIdx + 1 : 1;
    dom.convFolioTagEl.textContent = `FOLIO ${String(folioNum).padStart(2, "0")}`;
  }
}

export function renderSessionList() {
  dom.sessionListEl.textContent = "";
  const hasActiveInList = knownSessions.some((s) => s.chat_id === state.chatId);
  const groupLatinMap = { "当前": "ACTIVE", "今天": "TODAY", "昨天": "YESTERDAY", "7 天内": "RECENT", "更早": "ARCHIVE" };
  const makeGroupHeader = (labelText) => {
    const label = document.createElement("div");
    label.className = "session-group-label";
    const zh = document.createElement("span");
    zh.textContent = labelText;
    const latin = document.createElement("span");
    latin.className = "session-group-latin";
    latin.textContent = groupLatinMap[labelText] || "INDEX";
    label.appendChild(zh);
    label.appendChild(latin);
    return label;
  };
  const makeFolioRow = (seqNum, cid, titleText, active, fullTitle) => {
    const row = document.createElement("button");
    row.type = "button";
    row.className = `session-row${active ? " active" : ""}`;
    row.setAttribute("data-chat-id", cid);
    if (fullTitle) row.title = fullTitle;
    const numSpan = document.createElement("span");
    numSpan.className = "folio-num";
    numSpan.textContent = String(seqNum).padStart(2, "0");
    const titleSpan = document.createElement("span");
    titleSpan.className = "folio-title-text";
    titleSpan.textContent = titleText;
    row.appendChild(numSpan);
    row.appendChild(titleSpan);
    return row;
  };

  let folioSeq = 0;
  if (!hasActiveInList) {
    folioSeq += 1;
    const draftGroup = document.createElement("div");
    draftGroup.className = "session-group";
    draftGroup.appendChild(makeGroupHeader("当前"));
    draftGroup.appendChild(makeFolioRow(folioSeq, state.chatId, state.chatId === "web" ? "默认对话" : "新对话", true, ""));
    dom.sessionListEl.appendChild(draftGroup);
  }

  const groups = groupSessionsByDate(knownSessions);
  if (groups.length === 0 && hasActiveInList) {
    const emptyNote = document.createElement("div");
    emptyNote.className = "session-empty";
    emptyNote.textContent = "暂无历史卷宗，发一条消息即可开始归档。";
    dom.sessionListEl.appendChild(emptyNote);
  }

  for (const group of groups) {
    const sec = document.createElement("div");
    sec.className = "session-group";
    sec.appendChild(makeGroupHeader(group.label));

    for (const sess of group.items) {
      folioSeq += 1;
      const titleStr = String(sess.title || sess.chat_id);
      const row = makeFolioRow(
        folioSeq,
        sess.chat_id,
        titleStr,
        sess.chat_id === state.chatId,
        `${titleStr}（${sess.message_count || 0} 条消息）`
      );
      sec.appendChild(row);
    }
    dom.sessionListEl.appendChild(sec);
  }
  updateConvHeading();
}

export async function refreshSessions() {
  try {
    const res = await auth_fetch("/api/sessions?limit=50");
    if (!res.ok) return;
    const data = await res.json().catch(() => ({}));
    knownSessions = Array.isArray(data.sessions) ? data.sessions : [];
    renderSessionList();
  } catch (_) {}
}

export function switchToSession(nextChatId) {
  if (!nextChatId || nextChatId === state.chatId) {
    if (window.innerWidth < 768) {
      state.mobileLeftOpen = false;
      syncLeftRail();
    }
    return;
  }
  if (state.activeAbortController) {
    requestBackendAbort(state.activeStreamChatId || state.chatId);
    state.activeAbortController.abort();
    state.activeAbortController = null;
    state.activeStreamChatId = null;
  }
  cancelDebouncedTask("history");
  if (typeof state.lastCompletedLocalTurn !== "undefined") {
    state.lastCompletedLocalTurn = { chatId: "", messageId: 0, atMs: 0, awaitingEcho: false };
  }
  if (typeof state.pendingBusyHistorySync !== "undefined") {
    state.pendingBusyHistorySync = { chatId: "", forceRerender: false };
  }
  state.pendingAttachments = [];
  renderPendingAttachments();
  setUploadStatus("", false);
  state.chatId = nextChatId;
  safeLocalSet("my_helper_chat_id", state.chatId);
  if (window.innerWidth < 768) {
    state.mobileLeftOpen = false;
    syncLeftRail();
  }
  renderSessionList();
  loadHistory();
  dom.inputEl.focus();
}

export function startNewSession() {
  if (state.activeAbortController) {
    requestBackendAbort(state.activeStreamChatId || state.chatId);
    state.activeAbortController.abort();
    state.activeAbortController = null;
    state.activeStreamChatId = null;
  }
  cancelDebouncedTask("history");
  if (typeof state.lastCompletedLocalTurn !== "undefined") {
    state.lastCompletedLocalTurn = { chatId: "", messageId: 0, atMs: 0, awaitingEcho: false };
  }
  if (typeof state.pendingBusyHistorySync !== "undefined") {
    state.pendingBusyHistorySync = { chatId: "", forceRerender: false };
  }
  state.pendingAttachments = [];
  renderPendingAttachments();
  setUploadStatus("", false);
  const stamp = new Date().toTimeString().slice(0, 8).replace(/:/g, "");
  const rand = Math.random().toString(36).slice(2, 6);
  state.chatId = `web-${stamp}-${rand}`;
  safeLocalSet("my_helper_chat_id", state.chatId);
  if (window.innerWidth < 768) {
    state.mobileLeftOpen = false;
    syncLeftRail();
  }
  renderSessionList();
  loadHistory();
  dom.inputEl.focus();
}

const MAX_EXLIBRIS_BYTES = 512 * 1024;
const ALLOWED_EXLIBRIS_MIMES = new Set(["image/png", "image/jpeg", "image/webp", "image/gif"]);
const EXLIBRIS_PRESET_LABELS = {
  astrolabe: "星盘徽印 · 可本地替换",
  hourglass: "沙漏印记 · 可本地替换",
  quill: "羽笔藏书票 · 可本地替换",
};

export function isSafeExLibrisDataUrl(rawUrl) {
  const s = String(rawUrl || "").trim();
  if (!s || s.length > 760000) return false;
  return /^data:image\/(?:png|jpeg|webp|gif);base64,[A-Za-z0-9+/=]+$/i.test(s);
}

export function renderExLibris() {
  const savedImg = safeLocalGet("my_helper_exlibris_image", "");
  const savedName = safeLocalGet("my_helper_exlibris_name", "");
  const savedPresetRaw = safeLocalGet("my_helper_exlibris_preset", "astrolabe");
  const preset = Object.prototype.hasOwnProperty.call(EXLIBRIS_PRESET_LABELS, savedPresetRaw)
    ? savedPresetRaw
    : "astrolabe";
  const hasCustomImg = isSafeExLibrisDataUrl(savedImg);

  const mountTarget = (container, size) => {
    if (!container) return;
    container.textContent = "";
    if (hasCustomImg) {
      const img = document.createElement("img");
      img.src = savedImg;
      img.alt = "自定义个人藏书票";
      img.onerror = () => {
        safeLocalRemove("my_helper_exlibris_image");
        safeLocalRemove("my_helper_exlibris_name");
        container.textContent = "";
        container.appendChild(createLinearSvgIcon(preset, size));
        if (dom.exLibrisLabelEl) dom.exLibrisLabelEl.textContent = EXLIBRIS_PRESET_LABELS[preset];
      };
      container.appendChild(img);
    } else {
      container.appendChild(createLinearSvgIcon(preset, size));
    }
  };

  mountTarget(dom.sidebarExLibrisPreviewEl, 24);
  mountTarget(dom.welcomeEmblemBtnEl, 46);
  if (dom.exLibrisLabelEl) {
    dom.exLibrisLabelEl.textContent = hasCustomImg
      ? (savedName ? `已载入 · ${savedName}` : "已载入自定义头像")
      : EXLIBRIS_PRESET_LABELS[preset];
  }
  for (const btn of document.querySelectorAll("[data-seal-preset]")) {
    const isSel = !hasCustomImg && btn.getAttribute("data-seal-preset") === preset;
    btn.classList.toggle("selected", isSel);
  }
}

export function setExLibrisMessage(text, kind = "") {
  if (!dom.exLibrisMsgEl) return;
  dom.exLibrisMsgEl.textContent = String(text || "");
  dom.exLibrisMsgEl.className = kind ? `setup-msg ${kind}` : "setup-msg";
}

export function openExLibrisModal() {
  if (!dom.exLibrisModalEl) return;
  dom.themePopoverEl.classList.add("hidden");
  closeModelQuickPopover();
  setExLibrisMessage("");
  dom.exLibrisModalEl.classList.add("open");
}

export function closeExLibrisModal() {
  if (dom.exLibrisModalEl) dom.exLibrisModalEl.classList.remove("open");
}

export function bindSidebarEvents() {
  const btnOpenExLibris = document.getElementById("btnOpenExLibris");
  if (btnOpenExLibris) btnOpenExLibris.addEventListener("click", openExLibrisModal);
  if (dom.welcomeEmblemBtnEl) dom.welcomeEmblemBtnEl.addEventListener("click", openExLibrisModal);
  const btnCloseExLibrisModal = document.getElementById("btnCloseExLibrisModal");
  if (btnCloseExLibrisModal) btnCloseExLibrisModal.addEventListener("click", closeExLibrisModal);
  if (dom.exLibrisModalEl) {
    dom.exLibrisModalEl.addEventListener("click", (ev) => {
      if (ev.target === dom.exLibrisModalEl) closeExLibrisModal();
    });
  }
  for (const sealBtn of document.querySelectorAll("[data-seal-preset]")) {
    sealBtn.addEventListener("click", () => {
      const nextPreset = sealBtn.getAttribute("data-seal-preset") || "astrolabe";
      safeLocalRemove("my_helper_exlibris_image");
      safeLocalRemove("my_helper_exlibris_name");
      safeLocalSet("my_helper_exlibris_preset", nextPreset);
      renderExLibris();
      closeExLibrisModal();
      showLiveToast("藏书票已更新", `已切换为${(EXLIBRIS_PRESET_LABELS[nextPreset] || "星盘徽印").split(" · ")[0]}`);
    });
  }
  const btnUploadExLibris = document.getElementById("btnUploadExLibris");
  if (btnUploadExLibris && dom.exLibrisFileInputEl) {
    btnUploadExLibris.addEventListener("click", () => dom.exLibrisFileInputEl.click());
    dom.exLibrisFileInputEl.addEventListener("change", () => {
      const file = dom.exLibrisFileInputEl.files && dom.exLibrisFileInputEl.files[0];
      dom.exLibrisFileInputEl.value = "";
      if (!file) return;
      const mime = String(file.type || "").toLowerCase();
      if (!ALLOWED_EXLIBRIS_MIMES.has(mime)) {
        setExLibrisMessage("仅支持 PNG / JPG / WebP / GIF 格式图片。", "err");
        return;
      }
      if (file.size <= 0 || file.size > MAX_EXLIBRIS_BYTES) {
        setExLibrisMessage("图片大小须在 1 B ~ 512 KB 之间。", "err");
        return;
      }
      const reader = new FileReader();
      reader.onload = () => {
        const dataUrl = String(reader.result || "");
        if (!isSafeExLibrisDataUrl(dataUrl)) {
          setExLibrisMessage("图片数据校验未通过，请更换标准 PNG/JPG/WebP/GIF 图片。", "err");
          return;
        }
        const probeImg = new Image();
        probeImg.onload = () => {
          if (!(probeImg.naturalWidth > 0 && probeImg.naturalHeight > 0)) {
            setExLibrisMessage("图片已损坏或尺寸无效，请更换有效图片。", "err");
            return;
          }
          safeLocalSet("my_helper_exlibris_image", dataUrl);
          safeLocalSet("my_helper_exlibris_name", String(file.name || "自定义头像").slice(0, 48));
          renderExLibris();
          closeExLibrisModal();
          showLiveToast("自定义藏书票已保存", "已安全保存在本机浏览器中。");
        };
        probeImg.onerror = () => {
          setExLibrisMessage("图片内容已损坏或非有效图像，请更换标准图片文件。", "err");
        };
        probeImg.src = dataUrl;
      };
      reader.onerror = () => {
        setExLibrisMessage("读取本地图片失败，请重试。", "err");
      };
      reader.readAsDataURL(file);
    });
  }
  const btnResetExLibris = document.getElementById("btnResetExLibris");
  if (btnResetExLibris) {
    btnResetExLibris.addEventListener("click", () => {
      safeLocalRemove("my_helper_exlibris_image");
      safeLocalRemove("my_helper_exlibris_name");
      safeLocalSet("my_helper_exlibris_preset", "astrolabe");
      renderExLibris();
      setExLibrisMessage("已恢复默认星盘徽印。", "ok");
    });
  }
  dom.sessionListEl.addEventListener("click", (ev) => {
    const row = ev.target && ev.target.closest ? ev.target.closest(".session-row") : null;
    if (!row) return;
    const targetId = row.getAttribute("data-chat-id");
    if (targetId) switchToSession(targetId);
  });
  document.getElementById("btnNewSession").addEventListener("click", startNewSession);
}
