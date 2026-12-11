import {
  applyReadingFont,
  applyTheme,
  bindApiUiEvents,
  copyTextWithFeedback,
  hideLoginOverlay,
  redeemTicket,
  refreshStatus,
  refreshTelegramStatus,
  registerUnauthorizedHandler,
  showLoginOverlay,
  syncLeftRail,
} from "./api_ui.js";
import { bindComposerEvents } from "./composer.js";
import { bindEventsLifecycle, startLiveEvents, stopLiveEvents } from "./events.js";
import {
  clampWorkbenchWidth,
  extractTicketFromHash,
  extractTicketFromInput,
  normalizeUsageDays,
  normalizeWorkbenchTab,
  resolveInitialReadingFont,
  resolveInitialTheme,
} from "./format.js";
import { loadHistory } from "./history.js";
import { bindModelQuickEvents, closeModelQuickPopover } from "./model_quick.js";
import { bindSettingsEvents, openSettingsModal } from "./settings_telegram.js";
import {
  bindSidebarEvents,
  closeExLibrisModal,
  refreshSessions,
  renderExLibris,
  startNewSession,
} from "./sidebar.js";
import {
  clearStoredBearerToken,
  dom,
  initDom,
  readStoredBearerToken,
  safeLocalGet,
  safeLocalSet,
  safeSessionSet,
  state,
} from "./state.js";
import { bindWorkbenchEvents, renderWorkbenchState } from "./workbench.js";
import { bindUsageEvents, syncUsageRangeButtons } from "./workbench_usage.js";
import { bindWatchEvents } from "./workbench_watch.js";

let authRequired = false;
let onboardingPrompted = false;

export async function enterAuthenticatedApp() {
  hideLoginOverlay();
  if (dom.logoutBtn) dom.logoutBtn.classList.toggle("hidden", !authRequired);
  const [statusData] = await Promise.all([
    refreshStatus(),
    refreshTelegramStatus(),
    refreshSessions(),
    loadHistory(),
  ]);
  if (state.wbOpen) {
    renderWorkbenchState({ loadData: true });
  }
  startLiveEvents();
  if (statusData && statusData.llm_configured === false && !onboardingPrompted) {
    onboardingPrompted = true;
    openSettingsModal("models", { onboarding: true });
  } else {
    dom.inputEl.focus();
  }
}

export async function bootstrapApp() {
  state.desktopLeftCollapsed = safeLocalGet("my_helper_left_collapsed") === "1";
  state.wbOpen = window.innerWidth >= 1024 && safeLocalGet("my_helper_wb_open") === "1";
  state.wbActiveTab = normalizeWorkbenchTab(safeLocalGet("my_helper_wb_tab"));
  state.wbWidth = clampWorkbenchWidth(safeLocalGet("my_helper_wb_width"));
  state.usageRangeDays = normalizeUsageDays(safeLocalGet("my_helper_usage_days"));
  syncUsageRangeButtons();

  const prefersDark = Boolean(window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches);
  applyTheme(resolveInitialTheme(safeLocalGet("my_helper_theme"), prefersDark), { persist: false });
  applyReadingFont(resolveInitialReadingFont(safeLocalGet("my_helper_reading_font")), { persist: false });
  renderExLibris();
  syncLeftRail();
  renderWorkbenchState({ loadData: false });

  let ticketError = "";
  const hashTicket = extractTicketFromHash(window.location.hash);
  if (hashTicket) {
    history.replaceState(null, "", window.location.pathname + window.location.search);
    try {
      const redeemed = await redeemTicket(hashTicket);
      if (!redeemed.ok) {
        ticketError = redeemed.data.error || "一次性登录链接无效或已过期，请重新生成。";
      }
    } catch (err) {
      ticketError = `登录链接校验异常：${err}`;
    }
  }

  try {
    const token = readStoredBearerToken();
    const headers = token ? { Authorization: `Bearer ${token}` } : {};
    const statusRes = await fetch("/api/auth/status", { credentials: "same-origin", headers });
    if (!statusRes.ok) {
      const errBody = await statusRes.json().catch(() => ({}));
      showLoginOverlay(errBody.error || `无法校验登录状态（HTTP ${statusRes.status}），请刷新重试。`, true);
      return;
    }
    const authInfo = await statusRes.json().catch(() => null);
    if (!authInfo || typeof authInfo.auth_required !== "boolean") {
      showLoginOverlay("服务端返回了异常的鉴权状态，请刷新重试。", true);
      return;
    }
    authRequired = authInfo.auth_required;
    if (authRequired && !authInfo.authenticated) {
      showLoginOverlay(ticketError, Boolean(ticketError));
      return;
    }
  } catch (err) {
    showLoginOverlay(`无法连接本地服务：${err}`, true);
    return;
  }

  await enterAuthenticatedApp();
}

export function bindMainEvents() {
  for (const btn of document.querySelectorAll("[data-theme-pick]")) {
    btn.addEventListener("click", () => {
      applyTheme(btn.getAttribute("data-theme-pick"));
      dom.themePopoverEl.classList.add("hidden");
    });
  }
  for (const btn of document.querySelectorAll("[data-font-pick]")) {
    btn.addEventListener("click", () => {
      applyReadingFont(btn.getAttribute("data-font-pick"));
    });
  }

  document.getElementById("btnOpenThemePopover").addEventListener("click", (ev) => {
    ev.stopPropagation();
    closeModelQuickPopover();
    dom.themePopoverEl.classList.toggle("hidden");
  });
  document.addEventListener("click", (ev) => {
    if (!dom.themePopoverEl.classList.contains("hidden") && !dom.themePopoverEl.contains(ev.target)) {
      dom.themePopoverEl.classList.add("hidden");
    }
    if (state.modelQuickOpen && dom.modelQuickWrapEl && !dom.modelQuickWrapEl.contains(ev.target)) {
      closeModelQuickPopover();
    }
  });

  dom.btnCollapseLeft.addEventListener("click", () => {
    if (window.innerWidth >= 768) {
      state.desktopLeftCollapsed = true;
      safeLocalSet("my_helper_left_collapsed", "1");
    } else {
      state.mobileLeftOpen = false;
    }
    syncLeftRail();
  });
  dom.btnExpandLeft.addEventListener("click", () => {
    if (window.innerWidth >= 768) {
      state.desktopLeftCollapsed = false;
      safeLocalSet("my_helper_left_collapsed", "0");
    } else {
      state.mobileLeftOpen = true;
      state.wbOpen = false;
      renderWorkbenchState({ loadData: false });
    }
    syncLeftRail();
  });
  dom.mobileMaskEl.addEventListener("click", () => {
    state.mobileLeftOpen = false;
    if (window.innerWidth < 1024) state.wbOpen = false;
    syncLeftRail();
    renderWorkbenchState({ loadData: false });
  });
  window.addEventListener("resize", () => {
    syncLeftRail();
    renderWorkbenchState({ loadData: false });
  });
  document.getElementById("btnCopyLoginCmd").addEventListener("click", (ev) => {
    const cmd = document.getElementById("loginCmdBox").textContent || "";
    copyTextWithFeedback(cmd, ev.currentTarget, "复制");
  });

  dom.loginForm.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const raw = dom.loginTokenInput.value.trim();
    if (!raw) {
      showLoginOverlay("请粘贴登录链接、一次性票据或 Bearer Token。", true);
      return;
    }
    dom.loginMsg.className = "setup-msg";
    dom.loginMsg.textContent = "正在验证登录凭据…";

    const ticketFromLink = extractTicketFromInput(raw);
    if (ticketFromLink) {
      try {
        const redeemed = await redeemTicket(ticketFromLink);
        if (redeemed.ok) {
          await enterAuthenticatedApp();
          return;
        }
        showLoginOverlay(redeemed.data.error || "登录链接无效或已过期。", true);
      } catch (err) {
        showLoginOverlay(`登录请求异常：${err}`, true);
      }
      return;
    }

    try {
      const ticketTry = await redeemTicket(raw);
      if (ticketTry.ok) {
        await enterAuthenticatedApp();
        return;
      }
    } catch (err) {
      showLoginOverlay(`登录请求异常：${err}`, true);
      return;
    }
    try {
      const bearerCheck = await fetch("/api/auth/status", {
        credentials: "same-origin",
        headers: { Authorization: `Bearer ${raw}` },
      });
      const info = await bearerCheck.json().catch(() => ({}));
      if (bearerCheck.ok && info.authenticated) {
        safeSessionSet("my_helper_web_token", raw);
        await enterAuthenticatedApp();
        return;
      }
    } catch (err) {
      showLoginOverlay(`鉴权校验异常：${err}`, true);
      return;
    }
    showLoginOverlay("凭据无效或已过期，请运行命令重新生成登录链接。", true);
  });
  dom.logoutBtn.addEventListener("click", async () => {
    stopLiveEvents();
    closeModelQuickPopover();
    try {
      await fetch("/api/auth/logout", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        credentials: "same-origin",
        body: JSON.stringify({}),
      });
    } catch (_) {}
    clearStoredBearerToken();
    dom.modal.classList.remove("open");
    showLoginOverlay("已退出登录。", false);
  });
  document.addEventListener("keydown", (ev) => {
    if ((ev.metaKey || ev.ctrlKey) && ev.shiftKey && ev.key.toLowerCase() === "o") {
      if (!dom.loginOverlay.classList.contains("open")) {
        ev.preventDefault();
        startNewSession();
      }
      return;
    }
    if (ev.key === "Escape") {
      dom.themePopoverEl.classList.add("hidden");
      closeModelQuickPopover();
      closeExLibrisModal();
      dom.modal.classList.remove("open");
      if (window.innerWidth < 768 && state.mobileLeftOpen) {
        state.mobileLeftOpen = false;
        syncLeftRail();
      }
      if (window.innerWidth < 1024 && state.wbOpen) {
        state.wbOpen = false;
        renderWorkbenchState({ loadData: false });
      }
    }
  });
}

export function initApp() {
  initDom();
  state.chatId = safeLocalGet("my_helper_chat_id") || "web";
  registerUnauthorizedHandler(stopLiveEvents);
  bindApiUiEvents();
  bindModelQuickEvents();
  bindUsageEvents();
  bindWatchEvents();
  bindSettingsEvents();
  bindWorkbenchEvents();
  bindSidebarEvents();
  bindComposerEvents();
  bindEventsLifecycle();
  bindMainEvents();
  return bootstrapApp();
}

if (typeof document !== "undefined" && typeof window !== "undefined") {
  initApp();
}
