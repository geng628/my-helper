import { VALID_THEMES } from "./format.js";
import { clearStoredBearerToken, dom, readStoredBearerToken, safeLocalSet, state } from "./state.js";

const AUTO_SCROLL_THRESHOLD_PX = 80;

export function isChatNearBottom(el = dom.chatEl, thresholdPx = AUTO_SCROLL_THRESHOLD_PX) {
  if (!el) return true;
  const sh = Number(el.scrollHeight || 0);
  const ch = Number(el.clientHeight || 0);
  const st = Number(el.scrollTop || 0);
  if (sh <= ch) return true;
  return (sh - st - ch) <= thresholdPx;
}

export function syncScrollBottomBtn() {
  if (typeof dom.scrollBottomBtn === "undefined" || !dom.scrollBottomBtn) return;
  const show = !state.chatAutoScrollPinned && !isChatNearBottom(dom.chatEl);
  dom.scrollBottomBtn.classList.toggle("hidden", !show);
}

export function handleChatScroll() {
  state.chatAutoScrollPinned = isChatNearBottom(dom.chatEl);
  syncScrollBottomBtn();
}

export function prefersReducedMotion() {
  return Boolean(
    typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches
  );
}

export function scrollChatToBottomIfPinned({ force = false, smooth = false } = {}) {
  if (!dom.chatEl) return;
  if (force) {
    state.chatAutoScrollPinned = true;
  }
  if (state.chatAutoScrollPinned) {
    if (smooth && force && typeof dom.chatEl.scrollTo === "function" && !prefersReducedMotion()) {
      dom.chatEl.scrollTo({ top: dom.chatEl.scrollHeight, behavior: "smooth" });
    } else {
      dom.chatEl.scrollTop = dom.chatEl.scrollHeight;
    }
  }
  syncScrollBottomBtn();
}

export function showLiveToast(title, detail = "", { container = (dom.toastStackEl || null), maxVisible = 4, ttlMs = 7000 } = {}) {
  if (!container) return null;
  const removeCard = (node) => {
    if (!node) return;
    if (typeof node.remove === "function") {
      node.remove();
    } else if (Array.isArray(container.children)) {
      const idx = container.children.indexOf(node);
      if (idx !== -1) container.children.splice(idx, 1);
    }
  };
  while (container.children && container.children.length >= maxVisible) {
    removeCard(container.children[0]);
  }
  const card = document.createElement("div");
  card.className = "toast-card";

  const body = document.createElement("div");
  body.className = "toast-body";

  const titleEl = document.createElement("div");
  titleEl.className = "toast-title";
  titleEl.textContent = String(title || "通知");
  body.appendChild(titleEl);

  const cleanDetail = String(detail || "").trim();
  if (cleanDetail) {
    const detailEl = document.createElement("div");
    detailEl.className = "toast-detail";
    detailEl.textContent = cleanDetail;
    body.appendChild(detailEl);
  }

  const closeBtn = document.createElement("button");
  closeBtn.type = "button";
  closeBtn.className = "toast-close";
  closeBtn.title = "关闭通知";
  closeBtn.textContent = "×";
  if (typeof closeBtn.addEventListener === "function") {
    closeBtn.addEventListener("click", () => removeCard(card));
  }

  card.appendChild(body);
  card.appendChild(closeBtn);
  container.appendChild(card);

  if (ttlMs > 0 && typeof setTimeout === "function") {
    setTimeout(() => removeCard(card), ttlMs);
  }
  return card;
}

export function requestBackendAbort(targetChatId) {
  if (!targetChatId) return;
  auth_fetch("/api/chat/abort", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ chat_id: targetChatId }),
    keepalive: true,
  }).catch(() => {});
}

export function copyTextWithFeedback(text, btn, origLabel) {
  const finish = () => {
    if (!btn) return;
    btn.textContent = "已复制";
    setTimeout(() => { btn.textContent = origLabel; }, 1100);
  };
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(text).then(finish).catch(() => {
      fallbackCopyText(text);
      finish();
    });
  } else {
    fallbackCopyText(text);
    finish();
  }
}

export function fallbackCopyText(text) {
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.style.position = "fixed";
  ta.style.opacity = "0";
  document.body.appendChild(ta);
  ta.select();
  try { document.execCommand("copy"); } catch (_) {}
  ta.remove();
}

export function showLoginOverlay(message = "", isError = false) {
  if (dom.loginMsg) {
    dom.loginMsg.className = `setup-msg${isError ? " err" : ""}`;
    dom.loginMsg.textContent = message;
  }
  if (dom.loginOverlay) dom.loginOverlay.classList.add("open");
  if (dom.loginTokenInput) dom.loginTokenInput.focus();
}

export function hideLoginOverlay() {
  if (dom.loginOverlay) dom.loginOverlay.classList.remove("open");
  if (dom.loginMsg) {
    dom.loginMsg.className = "setup-msg";
    dom.loginMsg.textContent = "";
  }
  if (dom.loginTokenInput) dom.loginTokenInput.value = "";
}

export async function auth_fetch(url, options = {}) {
  const headers = { ...(options.headers || {}) };
  const token = readStoredBearerToken();
  if (token && !headers["Authorization"]) {
    headers["Authorization"] = `Bearer ${token}`;
  }
  const res = await fetch(url, { credentials: "same-origin", ...options, headers });
  if (res.status === 401) {
    if (typeof _onUnauthorized === "function") _onUnauthorized();
    clearStoredBearerToken();
    showLoginOverlay("会话已失效或尚未登录，请重新登录。", true);
  }
  return res;
}

export async function refreshStatus() {
  try {
    const res = await auth_fetch("/api/status");
    if (!res.ok) return null;
    const data = await res.json();
    return applyStatusSnapshot(data);
  } catch (_) {
    return null;
  }
}

export function applyStatusSnapshot(data) {
  if (!data || typeof data !== "object") return null;
  const configured = Boolean(data.llm_configured);
  dom.statusDot.className = `status-dot${configured ? " ok" : ""}`;
  dom.statusDot.title = configured ? "模型已就绪" : "尚未配置模型";

  const activeModel = data.active_model && (data.active_model.model || data.active_model.alias);
  state.currentModelAlias = configured && data.active_model && data.active_model.alias
    ? String(data.active_model.alias)
    : "";
  state.currentModelLabel = configured ? String(activeModel || "已配置模型") : "";
  dom.modelPillLabel.textContent = configured ? state.currentModelLabel : "未配置模型";
  dom.modelPillBtn.classList.toggle("unconfigured", !configured);

  const c = data.cache || {};
  const subParts = [];
  if (Array.isArray(data.tools)) subParts.push(`${data.tools.length} 工具`);
  if (c.prompt_tokens > 0 && c.server_cache_hit_rate != null) {
    subParts.push(`缓存 ${(c.server_cache_hit_rate * 100).toFixed(0)}%`);
  }
  dom.convSubEl.textContent = subParts.join(" · ");
  dom.convSubEl.title = (data.tools || []).join(", ");

  const jobCount = Number(data.scheduled_jobs || 0);
  const inboxCount = Number(data.pending_inbox || 0);
  dom.watchDotEl.classList.toggle("visible", jobCount > 0 || inboxCount > 0);
  const watchBtn = document.getElementById("btnWorkbenchWatch");
  if (watchBtn) {
    const wm = data.watchman && typeof data.watchman === "object" ? data.watchman : null;
    const wmHint = wm
      ? (wm.running ? `，巡检运行中（每 ${wm.watch_interval}s）` : "，巡检已关闭")
      : "";
    watchBtn.title = `值班与提醒（${jobCount} 条生效定时任务，${inboxCount} 条待看${wmHint}）`;
  }
  return data;
}

export function applyTheme(themeId, { persist = true } = {}) {
  const safe = VALID_THEMES.includes(themeId) ? themeId : "paper-light";
  dom.rootEl.setAttribute("data-theme", safe);
  if (persist) safeLocalSet("my_helper_theme", safe);
  for (const btn of document.querySelectorAll("[data-theme-pick]")) {
    btn.classList.toggle("active", btn.getAttribute("data-theme-pick") === safe);
  }
}

export function applyReadingFont(fontId, { persist = true } = {}) {
  const safe = fontId === "serif" ? "serif" : "sans";
  dom.rootEl.setAttribute("data-reading", safe);
  if (persist) safeLocalSet("my_helper_reading_font", safe);
  for (const btn of document.querySelectorAll("[data-font-pick]")) {
    btn.classList.toggle("active", btn.getAttribute("data-font-pick") === safe);
  }
}

export function syncWorkbenchTabIndicator() {
  if (!dom.wbTabIndicatorEl) return;
  const order = { watch: 0, memory: 1, usage: 2 };
  const idx = Object.prototype.hasOwnProperty.call(order, state.wbActiveTab) ? order[state.wbActiveTab] : 0;
  dom.wbTabIndicatorEl.style.transform = `translateX(${idx * 100}%)`;
}

export function syncMaskVisibility() {
  const showMask = (window.innerWidth < 768 && state.mobileLeftOpen) || (window.innerWidth < 1024 && state.wbOpen);
  dom.mobileMaskEl.classList.toggle("open", showMask);
}

export function syncLeftRail() {
  if (window.innerWidth >= 768) {
    state.mobileLeftOpen = false;
    dom.leftRailEl.classList.remove("mobile-open");
    dom.leftRailEl.classList.toggle("desktop-collapsed", state.desktopLeftCollapsed);
    dom.btnExpandLeft.classList.toggle("hidden", !state.desktopLeftCollapsed);
  } else {
    dom.leftRailEl.classList.remove("desktop-collapsed");
    dom.leftRailEl.classList.toggle("mobile-open", state.mobileLeftOpen);
    dom.btnExpandLeft.classList.remove("hidden");
  }
  syncMaskVisibility();
}

export function updateTelegramRailStatus(tg) {
  if (!tg || !tg.available) {
    dom.tgStatusDot.className = "status-dot muted";
    dom.tgStatusLabel.textContent = "仅网页模式";
    dom.btnTgStatus.title = "未启用主动值班运行时（启动加 --enable-proactive）";
    return;
  }
  if (tg.state === "running") {
    dom.tgStatusDot.className = "status-dot ok";
    dom.tgStatusLabel.textContent = tg.bot_username ? `Telegram · @${tg.bot_username}` : "Telegram 在线";
    dom.btnTgStatus.title = `Telegram 运行中${tg.bot_username ? ` (@${tg.bot_username})` : ""}`;
  } else if (tg.state === "starting") {
    dom.tgStatusDot.className = "status-dot";
    dom.tgStatusLabel.textContent = "Telegram 连接中…";
    dom.btnTgStatus.title = "Telegram 正在连接与握手…";
  } else if (tg.state === "error") {
    dom.tgStatusDot.className = "status-dot err";
    dom.tgStatusLabel.textContent = "Telegram 异常";
    dom.btnTgStatus.title = String(tg.last_error || "Telegram 连接异常");
  } else if (tg.state === "disabled") {
    dom.tgStatusDot.className = "status-dot muted";
    dom.tgStatusLabel.textContent = "Telegram 已停用";
    dom.btnTgStatus.title = "Telegram 主动值班已停用";
  } else {
    dom.tgStatusDot.className = "status-dot";
    dom.tgStatusLabel.textContent = "Telegram 未配置";
    dom.btnTgStatus.title = "点击配置手机 Telegram 双向通道";
  }
}

export async function refreshTelegramStatus() {
  try {
    const res = await auth_fetch("/api/telegram");
    if (!res.ok) return null;
    const data = await res.json();
    updateTelegramRailStatus(data);
    return data;
  } catch (_) {
    return null;
  }
}

export async function redeemTicket(ticket) {
  const res = await fetch("/api/auth/ticket", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    credentials: "same-origin",
    body: JSON.stringify({ ticket }),
  });
  const data = await res.json().catch(() => ({}));
  return { ok: res.ok, status: res.status, data };
}

const LIVE_REFRESH_DEBOUNCE_MS = 150;

const _liveDebounceTimers = Object.create(null);

export function scheduleDebouncedTask(key, fn, delayMs = LIVE_REFRESH_DEBOUNCE_MS) {
  if (_liveDebounceTimers[key]) {
    clearTimeout(_liveDebounceTimers[key]);
  }
  _liveDebounceTimers[key] = setTimeout(() => {
    delete _liveDebounceTimers[key];
    try { fn(); } catch (_) {}
  }, delayMs);
}

export function cancelDebouncedTask(key) {
  if (_liveDebounceTimers[key]) {
    clearTimeout(_liveDebounceTimers[key]);
    delete _liveDebounceTimers[key];
  }
}

export function clearLiveDebounceTimers() {
  for (const key of Object.keys(_liveDebounceTimers)) {
    clearTimeout(_liveDebounceTimers[key]);
    delete _liveDebounceTimers[key];
  }
}

let _onUnauthorized = null;

export function registerUnauthorizedHandler(fn) {
  _onUnauthorized = typeof fn === "function" ? fn : null;
}

export function bindApiUiEvents() {
  if (dom.chatEl) dom.chatEl.addEventListener("scroll", handleChatScroll);
  if (dom.scrollBottomBtn) {
    dom.scrollBottomBtn.addEventListener("click", () => {
      scrollChatToBottomIfPinned({ force: true, smooth: true });
    });
  }
}
