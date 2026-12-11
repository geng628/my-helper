import {
  auth_fetch,
  isChatNearBottom,
  scrollChatToBottomIfPinned,
  showLiveToast,
  syncScrollBottomBtn,
} from "./api_ui.js";
import { formatGreeting, traceToMessageExtra } from "./format.js";
import { dom, state } from "./state.js";
import { buildMessageNode } from "./stream_messages.js";

const HISTORY_PAGE_LIMIT = 40;
let historyRequestSeq = 0;
let historyLoadingMore = false;
let historyHasMore = false;
let historyNextBeforeId = null;
let historySummary = "";
let historyCompactedUntilId = 0;

export function resetHistoryViewState() {
  historyLoadingMore = false;
  historyHasMore = false;
  historyNextBeforeId = null;
  historySummary = "";
  historyCompactedUntilId = 0;
  state.loadedMessageIds = new Set();
  state.lastRenderedMessageId = 0;
  state.pendingBusyHistorySync = { chatId: "", forceRerender: false };
}

export function findChatChildByClass(cls) {
  if (!dom.chatEl || !dom.chatEl.children) return null;
  for (const ch of Array.from(dom.chatEl.children)) {
    if (ch && ch.classList && ch.classList.contains(cls)) return ch;
  }
  return null;
}

export function findFirstChatMessageNode() {
  return findChatChildByClass("msg");
}

export function buildHistoryMessageExtra(msg) {
  const role = msg && msg.role === "user" ? "user" : "assistant";
  const extra = role === "assistant" && msg && msg.trace ? traceToMessageExtra(msg.trace) : {};
  const msgId = msg && typeof msg.id === "number" && Number.isFinite(msg.id) && msg.id > 0 ? msg.id : 0;
  if (msgId > 0) extra.messageId = msgId;
  return { role, extra, msgId };
}

export function renderHistoryLoadMoreBar() {
  if (!dom.chatEl) return;
  let bar = findChatChildByClass("history-load-more");
  if (!historyHasMore || !historyNextBeforeId) {
    if (bar && typeof bar.remove === "function") bar.remove();
    return;
  }
  if (!bar) {
    bar = document.createElement("div");
    bar.className = "history-load-more";
    const btn = document.createElement("button");
    btn.type = "button";
    btn.id = "btnLoadMoreHistory";
    btn.className = "history-load-more-btn";
    btn.addEventListener("click", () => {
      loadOlderHistory();
    });
    bar.appendChild(btn);
  }
  const btn = bar.querySelector(".history-load-more-btn");
  if (btn) {
    btn.disabled = historyLoadingMore;
    btn.textContent = historyLoadingMore ? "正在加载更早消息…" : "加载更早消息";
  }
  if (bar.parentNode) bar.remove();
  const firstNonEmpty = Array.from(dom.chatEl.children || []).find((ch) => ch !== dom.emptyEl) || null;
  if (firstNonEmpty) dom.chatEl.insertBefore(bar, firstNonEmpty);
  else dom.chatEl.appendChild(bar);
}

export function syncHistorySummaryDivider() {
  if (!dom.chatEl) return;
  let divider = findChatChildByClass("history-summary-divider");
  const cleanSummary = String(historySummary || "").trim();
  if (!cleanSummary) {
    if (divider && typeof divider.remove === "function") divider.remove();
    return;
  }
  if (!divider) {
    divider = document.createElement("details");
    divider.className = "history-summary-divider archival-framed";
    divider.open = false;

    for (const cornerPos of ["tl", "tr", "bl", "br"]) {
      const corner = document.createElement("span");
      corner.className = `archival-corner ${cornerPos}`;
      corner.setAttribute("aria-hidden", "true");
      divider.appendChild(corner);
    }

    const sum = document.createElement("summary");
    const code = document.createElement("span");
    code.className = "history-summary-code";
    code.textContent = "DIGEST";
    const dot = document.createElement("span");
    dot.className = "history-summary-dot";
    dot.setAttribute("aria-hidden", "true");
    const badge = document.createElement("span");
    badge.className = "history-summary-badge";
    badge.textContent = "前情摘要";
    const title = document.createElement("span");
    title.className = "history-summary-title";
    title.textContent = "更早对话已压缩为上下文摘要";
    const hint = document.createElement("span");
    hint.className = "history-summary-hint";
    sum.appendChild(code);
    sum.appendChild(dot);
    sum.appendChild(badge);
    sum.appendChild(title);
    sum.appendChild(hint);

    const body = document.createElement("div");
    body.className = "history-summary-body";
    divider.appendChild(sum);
    divider.appendChild(body);
  }
  const bodyEl = divider.querySelector(".history-summary-body");
  if (bodyEl) bodyEl.textContent = cleanSummary;
  if (divider.parentNode) divider.remove();

  const kids = Array.from(dom.chatEl.children || []);
  let anchor = null;
  if (historyCompactedUntilId > 0) {
    for (let i = 0; i < kids.length; i += 1) {
      const ch = kids[i];
      if (!ch || !ch.classList || !ch.classList.contains("msg")) continue;
      const mid = Number((ch.getAttribute && ch.getAttribute("data-msg-id")) || 0);
      if (mid > historyCompactedUntilId) {
        anchor = ch;
        const prev = i > 0 ? kids[i - 1] : null;
        if (
          prev &&
          prev.classList &&
          prev.classList.contains("msg") &&
          prev.classList.contains("user") &&
          !Number((prev.getAttribute && prev.getAttribute("data-msg-id")) || 0)
        ) {
          anchor = prev;
        }
        break;
      }
    }
  } else {
    anchor = findFirstChatMessageNode();
  }

  if (anchor) dom.chatEl.insertBefore(divider, anchor);
  else dom.chatEl.appendChild(divider);
  if (dom.emptyEl) dom.emptyEl.style.display = "none";
}

export function applyLongHistoryVirtualization() {
  if (!dom.chatEl || !dom.chatEl.querySelectorAll) return;
  const msgs = Array.from(dom.chatEl.querySelectorAll(".msg"));
  if (msgs.length <= 50) return;
  const cutoff = msgs.length - 40;
  const toMeasure = [];
  for (let i = 0; i < cutoff; i += 1) {
    const el = msgs[i];
    if (!el || !el.classList || el.classList.contains("msg-virtualized")) continue;
    toMeasure.push(el);
  }
  if (toMeasure.length === 0) return;
  // 严格读写分离：先批量读取亚像素真实高度，再以 contain-intrinsic-block-size 锁定块高并启用 content-visibility: auto
  const heights = toMeasure.map((el) => {
    const rectH = typeof el.getBoundingClientRect === "function" ? Number(el.getBoundingClientRect().height || 0) : 0;
    const h = rectH > 0 ? rectH : Number(el.offsetHeight || 96);
    return Math.max(32, Math.round(h * 10) / 10);
  });
  for (let i = 0; i < toMeasure.length; i += 1) {
    const el = toMeasure[i];
    if (el.style) el.style.containIntrinsicBlockSize = `auto ${heights[i]}px`;
    el.classList.add("msg-virtualized");
  }
}

export function applyHistoryPagePayload(data, { preserveScroll = false, forceRerender = false } = {}) {
  const serverMessages = Array.isArray(data && data.messages) ? data.messages : [];
  const serverSummary = String((data && data.summary) || "").trim();
  const serverCompactedUntil =
    data && typeof data.compacted_until_id === "number" && Number.isFinite(data.compacted_until_id)
      ? Math.max(0, Math.floor(data.compacted_until_id))
      : 0;
  const serverHasMore = Boolean(data && data.has_more);
  const serverNextBeforeId =
    serverHasMore && data && typeof data.next_before_id === "number" && Number.isFinite(data.next_before_id) && data.next_before_id > 0
      ? Math.floor(data.next_before_id)
      : null;

  const allHaveIds =
    serverMessages.length > 0 &&
    serverMessages.every((m) => m && typeof m.id === "number" && Number.isFinite(m.id) && m.id > 0);
  if (preserveScroll && !forceRerender && state.lastRenderedMessageId > 0 && allHaveIds) {
    const serverMaxId = Number(serverMessages[serverMessages.length - 1].id);
    const pairedUserNodes = new Map();
    for (const ch of Array.from(dom.chatEl.children || [])) {
      if (!ch || !ch.classList || !ch.classList.contains("msg")) continue;
      const pairedId = Number((ch.getAttribute && ch.getAttribute("data-paired-assistant-id")) || 0);
      if (pairedId > 0) pairedUserNodes.set(pairedId, ch);
    }
    for (let i = 0; i + 1 < serverMessages.length; i += 1) {
      const cur = serverMessages[i];
      const nxt = serverMessages[i + 1];
      if (cur.role === "user" && nxt.role === "assistant") {
        const pairedNode = pairedUserNodes.get(Number(nxt.id));
        if (pairedNode) {
          const uid = Number(cur.id);
          pairedNode.setAttribute("data-msg-id", String(uid));
          if (typeof pairedNode.removeAttribute === "function") {
            pairedNode.removeAttribute("data-paired-assistant-id");
          } else {
            pairedNode.setAttribute("data-paired-assistant-id", "");
          }
          state.loadedMessageIds.add(uid);
          pairedUserNodes.delete(Number(nxt.id));
        }
      }
    }

    let minLoadedId = Infinity;
    for (const mid of state.loadedMessageIds) {
      if (mid > 0 && mid < minLoadedId) minLoadedId = mid;
    }
    if (!Number.isFinite(minLoadedId)) minLoadedId = 0;

    const missingInWindow = serverMessages.filter((m) => {
      const mid = Number(m.id);
      if (state.loadedMessageIds.has(mid)) return false;
      if (mid > state.lastRenderedMessageId) return true;
      return !historyHasMore || mid >= minLoadedId;
    });
    const newer = missingInWindow.filter((m) => Number(m.id) > state.lastRenderedMessageId);
    const isLargeGap =
      newer.length === serverMessages.length &&
      serverHasMore &&
      Number(newer[0].id) > state.lastRenderedMessageId + 1;
    if (!isLargeGap && serverMaxId >= state.lastRenderedMessageId) {
      for (const msg of missingInWindow) {
        const { role, extra, msgId } = buildHistoryMessageExtra(msg);
        const node = buildMessageNode(role, msg.content, extra);
        if (dom.emptyEl) dom.emptyEl.style.display = "none";
        let anchor = null;
        const kids = Array.from(dom.chatEl.children || []);
        for (let k = 0; k < kids.length; k += 1) {
          const ch = kids[k];
          if (!ch || !ch.classList || !ch.classList.contains("msg")) continue;
          const chId = Number((ch.getAttribute && ch.getAttribute("data-msg-id")) || 0);
          if (chId > msgId) {
            anchor = ch;
            const prev = k > 0 ? kids[k - 1] : null;
            if (
              prev &&
              prev.classList &&
              prev.classList.contains("msg") &&
              prev.classList.contains("user") &&
              !Number((prev.getAttribute && prev.getAttribute("data-msg-id")) || 0)
            ) {
              anchor = prev;
            }
            break;
          }
        }
        if (anchor) dom.chatEl.insertBefore(node, anchor);
        else dom.chatEl.appendChild(node);
        if (msgId > 0) {
          state.loadedMessageIds.add(msgId);
          if (msgId > state.lastRenderedMessageId) state.lastRenderedMessageId = msgId;
        }
      }
      const summaryChanged =
        serverSummary !== historySummary || serverCompactedUntil !== historyCompactedUntilId;
      historySummary = serverSummary;
      historyCompactedUntilId = serverCompactedUntil;
      renderHistoryLoadMoreBar();
      if (summaryChanged) {
        syncHistorySummaryDivider();
      }
      return "incremental";
    }
  }

  dom.chatEl.textContent = "";
  if (dom.emptyGreetingEl) dom.emptyGreetingEl.textContent = formatGreeting();
  dom.chatEl.appendChild(dom.emptyEl);
  dom.emptyEl.style.display = "flex";
  resetHistoryViewState();

  historyHasMore = serverHasMore;
  historyNextBeforeId = serverNextBeforeId;
  historySummary = serverSummary;
  historyCompactedUntilId = serverCompactedUntil;

  renderHistoryLoadMoreBar();
  for (const msg of serverMessages) {
    const { role, extra, msgId } = buildHistoryMessageExtra(msg);
    const node = buildMessageNode(role, msg.content, extra);
    if (dom.emptyEl) dom.emptyEl.style.display = "none";
    dom.chatEl.appendChild(node);
    if (msgId > 0) {
      state.loadedMessageIds.add(msgId);
      if (msgId > state.lastRenderedMessageId) state.lastRenderedMessageId = msgId;
    }
  }
  syncHistorySummaryDivider();
  applyLongHistoryVirtualization();
  if (serverMessages.length > 0 || historySummary) {
    if (dom.emptyEl) dom.emptyEl.style.display = "none";
  }
  return "full";
}

export async function loadOlderHistory() {
  if (historyLoadingMore || !historyHasMore || !historyNextBeforeId) return;
  const targetId = state.chatId;
  const reqSeq = historyRequestSeq;
  const cursorId = historyNextBeforeId;
  historyLoadingMore = true;
  renderHistoryLoadMoreBar();
  try {
    const res = await auth_fetch(
      `/api/history?chat_id=${encodeURIComponent(targetId)}&before_id=${encodeURIComponent(cursorId)}&limit=${HISTORY_PAGE_LIMIT}`
    );
    if (reqSeq !== historyRequestSeq || state.chatId !== targetId) return;
    if (!res.ok) {
      historyLoadingMore = false;
      renderHistoryLoadMoreBar();
      return;
    }
    const data = await res.json();
    if (reqSeq !== historyRequestSeq || state.chatId !== targetId) return;

    const prevScrollHeight = Number(dom.chatEl.scrollHeight || 0);
    const prevScrollTop = Number(dom.chatEl.scrollTop || 0);
    const anchorEl = findFirstChatMessageNode();
    const anchorBeforeTop =
      anchorEl && typeof anchorEl.getBoundingClientRect === "function"
        ? anchorEl.getBoundingClientRect().top
        : null;

    const olderMessages = Array.isArray(data && data.messages) ? data.messages : [];
    historyHasMore = Boolean(data && data.has_more);
    historyNextBeforeId =
      historyHasMore && data && typeof data.next_before_id === "number" && Number.isFinite(data.next_before_id) && data.next_before_id > 0
        ? Math.floor(data.next_before_id)
        : null;
    if (data && typeof data.summary === "string") {
      historySummary = data.summary.trim();
    }
    if (data && typeof data.compacted_until_id === "number" && Number.isFinite(data.compacted_until_id)) {
      historyCompactedUntilId = Math.max(0, Math.floor(data.compacted_until_id));
    }
    historyLoadingMore = false;

    const firstMsg = findFirstChatMessageNode();
    for (const msg of olderMessages) {
      const { role, extra, msgId } = buildHistoryMessageExtra(msg);
      if (msgId > 0 && state.loadedMessageIds.has(msgId)) continue;
      const node = buildMessageNode(role, msg.content, extra);
      if (dom.emptyEl) dom.emptyEl.style.display = "none";
      if (firstMsg) dom.chatEl.insertBefore(node, firstMsg);
      else dom.chatEl.appendChild(node);
      if (msgId > 0) {
        state.loadedMessageIds.add(msgId);
        if (msgId > state.lastRenderedMessageId) state.lastRenderedMessageId = msgId;
      }
    }

    renderHistoryLoadMoreBar();
    syncHistorySummaryDivider();

    const nextScrollHeight = Number(dom.chatEl.scrollHeight || 0);
    const delta = nextScrollHeight - prevScrollHeight;
    dom.chatEl.scrollTop = Math.max(0, prevScrollTop + delta);
    applyLongHistoryVirtualization();
    if (anchorEl && anchorBeforeTop !== null && typeof anchorEl.getBoundingClientRect === "function") {
      const drift = anchorEl.getBoundingClientRect().top - anchorBeforeTop;
      if (Number.isFinite(drift) && Math.abs(drift) > 0.5) {
        dom.chatEl.scrollTop = Math.max(0, dom.chatEl.scrollTop + drift);
      }
    }
    state.chatAutoScrollPinned = isChatNearBottom(dom.chatEl);
    syncScrollBottomBtn();
  } catch (_) {
    if (reqSeq === historyRequestSeq && state.chatId === targetId) {
      historyLoadingMore = false;
      renderHistoryLoadMoreBar();
    }
  }
}

export async function loadHistory({ preserveScroll = false, forceRerender = false } = {}) {
  const targetId = state.chatId;
  const reqSeq = (historyRequestSeq += 1);
  historyLoadingMore = false;
  const wasPinned = preserveScroll ? (state.chatAutoScrollPinned && isChatNearBottom(dom.chatEl)) : true;
  const prevScrollTop = preserveScroll ? dom.chatEl.scrollTop : 0;
  if (!preserveScroll) {
    state.chatAutoScrollPinned = true;
    dom.chatEl.textContent = "";
    if (dom.emptyGreetingEl) dom.emptyGreetingEl.textContent = formatGreeting();
    dom.chatEl.appendChild(dom.emptyEl);
    dom.emptyEl.style.display = "flex";
    resetHistoryViewState();
  }
  try {
    const res = await auth_fetch(`/api/history?chat_id=${encodeURIComponent(targetId)}&limit=${HISTORY_PAGE_LIMIT}`);
    if (!res.ok || reqSeq !== historyRequestSeq || state.chatId !== targetId) return;
    const data = await res.json();
    if (reqSeq !== historyRequestSeq || state.chatId !== targetId) return;
    if (preserveScroll && state.busy) return;
    const mode = applyHistoryPagePayload(data, { preserveScroll, forceRerender });
    if (!preserveScroll || wasPinned) {
      state.chatAutoScrollPinned = true;
      scrollChatToBottomIfPinned({ force: true });
    } else if (mode === "full") {
      dom.chatEl.scrollTop = Math.min(prevScrollTop, Math.max(0, dom.chatEl.scrollHeight - dom.chatEl.clientHeight));
      state.chatAutoScrollPinned = isChatNearBottom(dom.chatEl);
    }
    syncScrollBottomBtn();
  } catch (_) {}
}
