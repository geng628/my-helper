import {
  auth_fetch,
  clearLiveDebounceTimers,
  refreshStatus,
  refreshTelegramStatus,
  scheduleDebouncedTask,
  showLiveToast,
  showLoginOverlay,
} from "./api_ui.js";
import { parseSseEventBlock } from "./format.js";
import { loadHistory } from "./history.js";
import { loadModelQuickMenu } from "./model_quick.js";
import { refreshSessions } from "./sidebar.js";
import { clearStoredBearerToken, dom, LOCAL_TURN_ECHO_WINDOW_MS, state } from "./state.js";
import { loadWorkbenchMemory } from "./workbench.js";
import { loadWorkbenchUsage } from "./workbench_usage.js";
import { loadWorkbenchWatch } from "./workbench_watch.js";

const LIVE_EVENTS_MIN_BACKOFF_MS = 1000;
const LIVE_EVENTS_MAX_BACKOFF_MS = 30000;
const LIVE_EVENTS_HIDDEN_SUSPEND_MS = 60000;
let liveEventsEnabled = false;
let liveEventsController = null;
let liveEventsReconnectTimer = null;
let liveEventsHiddenTimer = null;
let liveEventsSuspendedForHidden = false;
let liveEventsBackoffMs = LIVE_EVENTS_MIN_BACKOFF_MS;
let liveEventsHasConnectedOnce = false;
let liveEventsGeneration = 0;

export function formatBackgroundTaskToastDetail(payload) {
  if (!payload || typeof payload !== "object") return "后台任务已执行完毕。";
  const parts = [];
  if (payload.command) parts.push(String(payload.command));
  if (typeof payload.exit_code === "number") parts.push(`退出码 ${payload.exit_code}`);
  if (payload.summary) parts.push(String(payload.summary));
  else if (payload.detail) parts.push(String(payload.detail));
  return parts.filter(Boolean).join(" · ") || "后台任务已执行完毕。";
}

export function resyncAllAfterReconnect() {
  refreshStatus();
  refreshTelegramStatus();
  refreshSessions();
  if (!state.busy) {
    loadHistory({ preserveScroll: true });
  }
  if (state.wbOpen) {
    if (state.wbActiveTab === "watch") loadWorkbenchWatch();
    else if (state.wbActiveTab === "memory") loadWorkbenchMemory();
    else if (state.wbActiveTab === "usage") loadWorkbenchUsage({ quiet: true });
  }
}

export function dispatchLiveEvent(eventName, payload = {}) {
  const evType = String(eventName || (payload && payload.event) || "state_changed").trim();
  const scope = String((payload && payload.scope) || "").trim();
  const evChatId = String((payload && payload.chat_id) || "").trim();
  const detail = String((payload && payload.detail) || "").trim();

  if (evType === "auth_expired") {
    stopLiveEvents();
    clearStoredBearerToken();
    showLoginOverlay("会话已过期，请重新登录。", true);
    return;
  }

  if (
    evType === "chat_updated" ||
    evType === "proactive_message" ||
    (evType === "state_changed" && (scope === "messages" || scope === "sessions"))
  ) {
    scheduleDebouncedTask("sessions", () => refreshSessions());
    scheduleDebouncedTask("status", () => refreshStatus());
    if (state.wbOpen && state.wbActiveTab === "usage") {
      scheduleDebouncedTask("usage", () => loadWorkbenchUsage({ quiet: true }));
    }
    const isSessionMetaOnly =
      scope === "sessions" &&
      (detail === "save_compaction" ||
        detail === "record_compaction_failure" ||
        detail === "reset_compaction_degraded" ||
        detail === "advance_consolidation_cursor");
    if (isSessionMetaOnly) {
      return;
    }
    const isAppendTurnEcho =
      evType === "chat_updated" &&
      scope === "messages" &&
      (detail === "append_turn" || !detail);
    if (state.busy && state.activeStreamChatId && evChatId === state.activeStreamChatId && isAppendTurnEcho) {
      state.activeStreamSawAppendEcho = true;
      if (state.lastCompletedLocalTurn.chatId === evChatId) {
        state.lastCompletedLocalTurn.awaitingEcho = false;
      }
      return;
    }
    const targetsActiveChat = !evChatId || evChatId === state.chatId;
    if (!targetsActiveChat) {
      return;
    }
    const isClearContext = scope === "sessions" && detail === "clear_session_context";
    if (state.busy) {
      if (!isAppendTurnEcho) {
        state.pendingBusyHistorySync = {
          chatId: state.chatId,
          forceRerender: Boolean(
            (state.pendingBusyHistorySync.chatId === state.chatId && state.pendingBusyHistorySync.forceRerender) ||
              isClearContext
          ),
        };
      }
      return;
    }
    if (
      isAppendTurnEcho &&
      state.lastCompletedLocalTurn.chatId === state.chatId &&
      state.lastCompletedLocalTurn.awaitingEcho &&
      (Date.now() - state.lastCompletedLocalTurn.atMs) <= LOCAL_TURN_ECHO_WINDOW_MS
    ) {
      state.lastCompletedLocalTurn.awaitingEcho = false;
      return;
    }
    scheduleDebouncedTask("history", () => {
      if (!state.busy) loadHistory({ preserveScroll: true, forceRerender: isClearContext });
    });
    return;
  }

  if (
    evType === "jobs_updated" ||
    evType === "watch_updated" ||
    (evType === "state_changed" && (scope === "jobs" || scope === "watch"))
  ) {
    if (dom.watchDotEl) dom.watchDotEl.classList.add("visible");
    scheduleDebouncedTask("status", () => refreshStatus());
    if (state.wbOpen && state.wbActiveTab === "watch") {
      scheduleDebouncedTask("watch", () => loadWorkbenchWatch());
    }
    return;
  }

  if (
    evType === "channel_status_changed" ||
    (evType === "state_changed" && scope === "channels")
  ) {
    scheduleDebouncedTask("telegram", () => refreshTelegramStatus());
    scheduleDebouncedTask("status", () => refreshStatus());
    return;
  }

  if (
    evType === "model_changed" ||
    (evType === "state_changed" && scope === "models")
  ) {
    state.cachedModelsOverview = null;
    scheduleDebouncedTask("status", () => refreshStatus());
    if (state.modelQuickOpen && !state.modelQuickSwitching) {
      scheduleDebouncedTask("modelQuick", () => loadModelQuickMenu());
    }
    return;
  }

  if (
    evType === "memory_updated" ||
    (evType === "state_changed" && scope === "memory")
  ) {
    scheduleDebouncedTask("status", () => refreshStatus());
    if (state.wbOpen && state.wbActiveTab === "memory") {
      scheduleDebouncedTask("memory", () => loadWorkbenchMemory());
    }
    return;
  }

  if (
    evType === "background_task_done" ||
    (evType === "state_changed" && scope === "tasks")
  ) {
    showLiveToast("后台任务已完成", formatBackgroundTaskToastDetail(payload));
    scheduleDebouncedTask("status", () => refreshStatus());
    scheduleDebouncedTask("sessions", () => refreshSessions());
    if (state.wbOpen && state.wbActiveTab === "usage") {
      scheduleDebouncedTask("usage", () => loadWorkbenchUsage({ quiet: true }));
    }
    const targetsActiveChat = !evChatId || evChatId === state.chatId;
    if (targetsActiveChat) {
      if (state.busy) {
        state.pendingBusyHistorySync = {
          chatId: state.chatId,
          forceRerender: Boolean(
            state.pendingBusyHistorySync.chatId === state.chatId && state.pendingBusyHistorySync.forceRerender
          ),
        };
      } else {
        scheduleDebouncedTask("history", () => {
          if (!state.busy) loadHistory({ preserveScroll: true });
        });
      }
    }
    return;
  }

  scheduleDebouncedTask("status", () => refreshStatus());
}

export function stopLiveEvents({ keepHiddenState = false } = {}) {
  liveEventsEnabled = false;
  liveEventsHasConnectedOnce = false;
  liveEventsGeneration += 1;
  if (!keepHiddenState) {
    liveEventsSuspendedForHidden = false;
  }
  if (liveEventsReconnectTimer) {
    clearTimeout(liveEventsReconnectTimer);
    liveEventsReconnectTimer = null;
  }
  if (liveEventsHiddenTimer) {
    clearTimeout(liveEventsHiddenTimer);
    liveEventsHiddenTimer = null;
  }
  clearLiveDebounceTimers();
  if (liveEventsController) {
    try { liveEventsController.abort(); } catch (_) {}
    liveEventsController = null;
  }
}

export function parseRetryAfterMs(res) {
  try {
    const raw = res && res.headers && res.headers.get ? res.headers.get("Retry-After") : null;
    const sec = Number(raw);
    if (Number.isFinite(sec) && sec > 0) {
      return Math.min(60000, Math.max(1000, Math.round(sec * 1000)));
    }
  } catch (_) {}
  return null;
}

export function scheduleLiveEventsReconnect(gen, explicitDelayMs = null) {
  if (!liveEventsEnabled || gen !== liveEventsGeneration || liveEventsSuspendedForHidden) return;
  if (liveEventsReconnectTimer) clearTimeout(liveEventsReconnectTimer);
  const delay = explicitDelayMs !== null ? explicitDelayMs : liveEventsBackoffMs;
  if (explicitDelayMs === null) {
    liveEventsBackoffMs = Math.min(LIVE_EVENTS_MAX_BACKOFF_MS, liveEventsBackoffMs * 2);
  }
  liveEventsReconnectTimer = setTimeout(() => {
    liveEventsReconnectTimer = null;
    connectLiveEventsLoop(gen);
  }, delay);
}

export async function connectLiveEventsLoop(gen) {
  if (!liveEventsEnabled || gen !== liveEventsGeneration || liveEventsSuspendedForHidden) return;
  const controller = new AbortController();
  liveEventsController = controller;
  let retryOverrideMs = null;

  try {
    const res = await auth_fetch("/api/events", {
      method: "GET",
      headers: { Accept: "text/event-stream" },
      signal: controller.signal,
    });
    if (!liveEventsEnabled || gen !== liveEventsGeneration) return;
    if (res.status === 401) {
      stopLiveEvents();
      return;
    }
    if (res.status === 503 || res.status === 429) {
      retryOverrideMs = parseRetryAfterMs(res) || 5000;
      scheduleLiveEventsReconnect(gen, retryOverrideMs);
      return;
    }
    if (!res.ok || !res.body) {
      scheduleLiveEventsReconnect(gen);
      return;
    }

    const isReconnect = liveEventsHasConnectedOnce;
    liveEventsHasConnectedOnce = true;
    liveEventsBackoffMs = LIVE_EVENTS_MIN_BACKOFF_MS;
    if (isReconnect) {
      resyncAllAfterReconnect();
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    while (liveEventsEnabled && gen === liveEventsGeneration) {
      const { value, done } = await reader.read();
      if (value) {
        buffer += decoder.decode(value, { stream: !done }).replace(/\r\n/g, "\n");
        let sep;
        while ((sep = buffer.indexOf("\n\n")) !== -1) {
          const block = buffer.slice(0, sep);
          buffer = buffer.slice(sep + 2);
          const parsed = parseSseEventBlock(block);
          if (!parsed.data) continue;
          let payload = {};
          try {
            payload = JSON.parse(parsed.data);
          } catch (_) {
            continue;
          }
          dispatchLiveEvent(parsed.event || payload.event || "state_changed", payload);
          if (!liveEventsEnabled || gen !== liveEventsGeneration) break;
        }
      }
      if (done) break;
    }
  } catch (err) {
    if (err && err.name === "AbortError") {
      return;
    }
  } finally {
    if (liveEventsController === controller) {
      liveEventsController = null;
    }
  }

  if (liveEventsEnabled && gen === liveEventsGeneration && !liveEventsSuspendedForHidden) {
    scheduleLiveEventsReconnect(gen, retryOverrideMs);
  }
}

export function startLiveEvents() {
  stopLiveEvents();
  liveEventsEnabled = true;
  liveEventsSuspendedForHidden = false;
  liveEventsBackoffMs = LIVE_EVENTS_MIN_BACKOFF_MS;
  const gen = liveEventsGeneration;
  connectLiveEventsLoop(gen);
  if (typeof document !== "undefined" && document.hidden) {
    scheduleHiddenSuspend();
  }
}

export function scheduleHiddenSuspend() {
  if (liveEventsHiddenTimer) clearTimeout(liveEventsHiddenTimer);
  liveEventsHiddenTimer = setTimeout(() => {
    liveEventsHiddenTimer = null;
    if (typeof document !== "undefined" && document.hidden && liveEventsEnabled) {
      liveEventsSuspendedForHidden = true;
      liveEventsGeneration += 1;
      if (liveEventsReconnectTimer) {
        clearTimeout(liveEventsReconnectTimer);
        liveEventsReconnectTimer = null;
      }
      if (liveEventsController) {
        try { liveEventsController.abort(); } catch (_) {}
        liveEventsController = null;
      }
    }
  }, LIVE_EVENTS_HIDDEN_SUSPEND_MS);
}

export function handleVisibilityChange() {
  if (typeof document === "undefined") return;
  if (document.hidden) {
    if (liveEventsEnabled) scheduleHiddenSuspend();
    return;
  }
  if (liveEventsHiddenTimer) {
    clearTimeout(liveEventsHiddenTimer);
    liveEventsHiddenTimer = null;
  }
  const loginOpen = Boolean(dom.loginOverlay && dom.loginOverlay.classList.contains("open"));
  if (liveEventsEnabled && !loginOpen && (liveEventsSuspendedForHidden || !liveEventsController)) {
    liveEventsSuspendedForHidden = false;
    liveEventsBackoffMs = LIVE_EVENTS_MIN_BACKOFF_MS;
    liveEventsGeneration += 1;
    liveEventsHasConnectedOnce = false;
    resyncAllAfterReconnect();
    connectLiveEventsLoop(liveEventsGeneration);
  }
}

export function getLiveEventsState() {
  return {
    enabled: liveEventsEnabled,
    hasConnectedOnce: liveEventsHasConnectedOnce,
    suspendedForHidden: liveEventsSuspendedForHidden,
  };
}

export function bindEventsLifecycle() {
  window.addEventListener("pagehide", () => {
    stopLiveEvents();
  });
  document.addEventListener("visibilitychange", handleVisibilityChange);
}
