import { auth_fetch, cancelDebouncedTask, refreshStatus } from "./api_ui.js";
import { dom, state } from "./state.js";
import {
  renderJobsList,
  renderWatchDayEvents,
  renderWatchFeeds,
  renderWatchInboxItems,
  renderWatchLogEntries,
  shiftIsoDate,
  shouldOverwriteWatchInput,
} from "./watch_render.js";

let watchNotesDirty = false;
let watchSelectedDate = "";
let watchPendingDate = null;
let watchTodayDate = "";
let watchRequestSeq = 0;

export async function handleRemoveWatchFeed(feed, btn) {
  const feedsMsg = document.getElementById("watchFeedsMsg");
  const feedsListEl = document.getElementById("watchFeedsList");
  const feedsHeading = document.getElementById("watchFeedsHeading");
  const feedsErrEl = document.getElementById("watchFeedsError");
  if (btn) btn.disabled = true;
  if (feedsMsg) {
    feedsMsg.className = "setup-msg";
    feedsMsg.textContent = "正在移除订阅源…";
  }
  try {
    const resp = await auth_fetch("/api/watch/feeds", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        action: "remove",
        name: String((feed && feed.name) || ""),
        url: String((feed && feed.url) || ""),
      }),
    });
    const out = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      if (feedsMsg) {
        feedsMsg.className = "setup-msg err";
        feedsMsg.textContent = out.error || `删除订阅源失败（HTTP ${resp.status}）`;
      }
      if (btn) btn.disabled = false;
      return;
    }
    renderWatchFeeds(feedsListEl, feedsHeading, feedsErrEl, out.feeds || [], "", {
      onRemove: handleRemoveWatchFeed,
    });
    if (feedsMsg) {
      feedsMsg.className = "setup-msg ok";
      feedsMsg.textContent = `已移除订阅源：${String((feed && feed.name) || "")}`;
    }
    refreshStatus();
  } catch (err) {
    if (feedsMsg) {
      feedsMsg.className = "setup-msg err";
      feedsMsg.textContent = `删除订阅源异常：${err}`;
    }
    if (btn) btn.disabled = false;
  }
}

export async function handleResolveInboxItem(item, btn) {
  const inboxMsg = document.getElementById("watchInboxMsg");
  const inboxListEl = document.getElementById("watchInboxItems");
  const inboxHeading = document.getElementById("wbInboxHeading");
  const inboxPre = document.getElementById("watchInboxPreview");
  const askInboxBtn = document.getElementById("btnAskInbox");
  if (btn) btn.disabled = true;
  if (inboxMsg) {
    inboxMsg.className = "setup-msg";
    inboxMsg.textContent = "正在更新待看清单…";
  }
  const query = String((item && (item.resolve_query || (item.index ? `#${item.index}` : item.raw))) || "").trim();
  try {
    const resp = await auth_fetch("/api/watch/inbox/resolve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query }),
    });
    const out = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      if (inboxMsg) {
        inboxMsg.className = "setup-msg err";
        inboxMsg.textContent = out.error || `更新待看清单失败（HTTP ${resp.status}）`;
      }
      if (btn) btn.disabled = false;
      return;
    }
    const rawInbox = String(out.inbox_md || "").trim();
    if (inboxPre) inboxPre.textContent = rawInbox || "（暂无待看事项）";
    const nextItems = Array.isArray(out.inbox_items) ? out.inbox_items : [];
    if (askInboxBtn) askInboxBtn.classList.toggle("hidden", nextItems.length === 0 && !rawInbox);
    renderWatchInboxItems(inboxListEl, inboxHeading, nextItems, {
      onResolve: handleResolveInboxItem,
    });
    if (inboxMsg) {
      inboxMsg.className = "setup-msg ok";
      inboxMsg.textContent = "已移出待看清单。";
    }
    refreshStatus();
  } catch (err) {
    if (inboxMsg) {
      inboxMsg.className = "setup-msg err";
      inboxMsg.textContent = `更新待看清单异常：${err}`;
    }
    if (btn) btn.disabled = false;
  }
}

export async function loadWorkbenchWatch(opts = {}) {
  const hasExplicitDate = Boolean(opts && typeof opts.date === "string");
  if (hasExplicitDate) cancelDebouncedTask("watch");
  const pendingFallback = (
    watchPendingDate !== null &&
    (watchPendingDate === "" || /^\d{4}-\d{2}-\d{2}$/.test(watchPendingDate))
  ) ? watchPendingDate : watchSelectedDate;
  const candidateDate = hasExplicitDate ? opts.date.trim() : pendingFallback;
  if (hasExplicitDate) {
    watchPendingDate = candidateDate;
  }
  const metaEl = document.getElementById("wbWatchMeta");
  const watchInput = document.getElementById("watchInstructionsInput");
  const notesInput = document.getElementById("watchNotesInput");
  const jobsListEl = document.getElementById("jobsList");
  const jobsHeading = document.getElementById("wbJobsHeading");
  const inboxPre = document.getElementById("watchInboxPreview");
  const inboxListEl = document.getElementById("watchInboxItems");
  const inboxHeading = document.getElementById("wbInboxHeading");
  const inboxMsg = document.getElementById("watchInboxMsg");
  const logPre = document.getElementById("watchLogPreview");
  const logSummary = document.getElementById("wbDayLogSummary");
  const logEntriesEl = document.getElementById("watchLogEntries");
  const activityHeading = document.getElementById("wbWatchActivityHeading");
  const activityMsg = document.getElementById("watchActivityMsg");
  const dateInput = document.getElementById("watchDateInput");
  const todayBtn = document.getElementById("btnWatchToday");
  const eventsListEl = document.getElementById("watchEventsList");
  const eventsSummaryEl = document.getElementById("watchEventsSummary");
  const eventsErrEl = document.getElementById("watchEventsError");
  const feedsListEl = document.getElementById("watchFeedsList");
  const feedsHeading = document.getElementById("watchFeedsHeading");
  const feedsErrEl = document.getElementById("watchFeedsError");
  const askInboxBtn = document.getElementById("btnAskInbox");
  const jobsMsg = document.getElementById("jobsMsg");

  const syncCommittedDateControls = () => {
    const committedStr = watchSelectedDate || watchTodayDate || "";
    const committedIsToday = !watchSelectedDate || (Boolean(watchTodayDate) && watchSelectedDate === watchTodayDate);
    if (dateInput) dateInput.value = committedStr;
    if (todayBtn) todayBtn.disabled = committedIsToday;
  };

  if (jobsMsg) {
    jobsMsg.className = "setup-msg";
    jobsMsg.textContent = "";
  }
  if (inboxMsg) {
    inboxMsg.className = "setup-msg hidden";
    inboxMsg.textContent = "";
  }
  if (activityMsg) {
    activityMsg.className = "setup-msg hidden";
    activityMsg.textContent = "";
  }

  const reqSeq = ++watchRequestSeq;
  const targetDate = candidateDate && candidateDate !== watchTodayDate ? candidateDate : "";
  const watchUrl = targetDate ? `/api/watch?date=${encodeURIComponent(targetDate)}` : "/api/watch";

  try {
    const [watchRes, jobsRes] = await Promise.all([auth_fetch(watchUrl), auth_fetch("/api/jobs")]);
    const watchData = await watchRes.json().catch(() => ({}));
    const jobsData = await jobsRes.json().catch(() => ({}));
    if (reqSeq !== watchRequestSeq) return;
    if (!watchRes.ok || !jobsRes.ok) {
      watchPendingDate = null;
      syncCommittedDateControls();
      const errText = watchData.error || jobsData.error || "读取值班与定时任务失败";
      if (inboxPre && !hasExplicitDate) inboxPre.textContent = errText;
      if (activityMsg) {
        activityMsg.className = "setup-msg err";
        activityMsg.textContent = errText;
      }
      return;
    }
    const summary = watchData.summary || {};
    const todayStr = String(watchData.today || "").trim();
    const selectedStr = String(watchData.selected_date || todayStr || "").trim();
    if (todayStr) watchTodayDate = todayStr;
    const isToday = !selectedStr || !todayStr || selectedStr === todayStr;
    watchPendingDate = null;
    watchSelectedDate = isToday ? "" : selectedStr;

    if (dateInput) dateInput.value = selectedStr;
    if (todayBtn) todayBtn.disabled = isToday;
    if (activityHeading) {
      activityHeading.textContent = isToday
        ? "今日值班动态与留痕"
        : `值班动态与留痕（${selectedStr}）`;
    }
    if (activityMsg) {
      const logErr = String(watchData.log_error || "").trim();
      activityMsg.className = logErr ? "setup-msg err" : "setup-msg hidden";
      activityMsg.textContent = logErr ? `值班日志读取异常：${logErr}` : "";
    }

    metaEl.textContent = "";
    const wm = watchData.watchman && typeof watchData.watchman === "object" ? watchData.watchman : null;
    if (wm) {
      const runPill = document.createElement("span");
      runPill.id = "watchRuntimeStatusPill";
      runPill.className = wm.running ? "ak-pill ok" : "ak-pill";
      runPill.textContent = wm.running
        ? `巡检运行中 · 每 ${wm.watch_interval}s`
        : "巡检已关闭";
      metaEl.appendChild(runPill);

      const reviewPill = document.createElement("span");
      reviewPill.id = "watchReviewPolicyPill";
      reviewPill.className = "ak-pill";
      reviewPill.textContent = `复盘 ${wm.daily_review_time || "关闭"} · 上限 ${wm.watch_max_wakes ?? 5}/日`;
      metaEl.appendChild(reviewPill);

      if (wm.enable_watch_probes) {
        const probePill = document.createElement("span");
        probePill.id = "watchProbesPolicyPill";
        probePill.className = "ak-pill warn";
        probePill.textContent = "脚本探针 已开启";
        metaEl.appendChild(probePill);
      }
    }
    for (const pillText of [
      `日期 ${todayStr || "-"}`,
      `今日唤醒 ${summary.today_wakes ?? 0}`,
      `待处理事件 ${summary.unconsumed_events ?? 0}`,
      `上次复盘 ${summary.last_daily_review_date || "无"}`,
    ]) {
      const pill = document.createElement("span");
      pill.className = "ak-pill";
      pill.textContent = pillText;
      metaEl.appendChild(pill);
    }

    renderWatchLogEntries(logEntriesEl, watchData.log_entries);
    renderWatchDayEvents(
      eventsListEl,
      eventsSummaryEl,
      eventsErrEl,
      watchData.day_events,
      watchData.events_error || ""
    );
    renderWatchFeeds(
      feedsListEl,
      feedsHeading,
      feedsErrEl,
      watchData.feeds,
      watchData.feeds_error || "",
      { onRemove: handleRemoveWatchFeed }
    );

    if (shouldOverwriteWatchInput(watchInput, state.watchInstructionsDirty)) {
      watchInput.value = watchData.watch_md || "";
    }
    if (shouldOverwriteWatchInput(notesInput, watchNotesDirty)) {
      notesInput.value = watchData.notes_md || "";
    }

    const rawInbox = String(watchData.inbox_md || "").trim();
    inboxPre.textContent = rawInbox || "（暂无待看事项）";
    const inboxItems = Array.isArray(watchData.inbox_items) ? watchData.inbox_items : [];
    renderWatchInboxItems(inboxListEl, inboxHeading, inboxItems, {
      onResolve: handleResolveInboxItem,
    });
    askInboxBtn.classList.toggle("hidden", inboxItems.length === 0 && !rawInbox);

    logSummary.textContent = isToday
      ? `原始值班日志（${selectedStr || "-"}）`
      : `原始值班日志（${selectedStr}）`;
    logPre.textContent = String(watchData.day_log || "").trim() || (watchData.log_error ? "（当日日志文件异常，已跳过展示）" : "（当日暂无值班日志）");

    const jobs = Array.isArray(jobsData.jobs) ? jobsData.jobs : [];
    jobsHeading.textContent = `定时提醒（${jobs.length}）`;
    renderJobsList(jobsListEl, jobs, {
      onCancel: async (j, cancelBtn) => {
        cancelBtn.disabled = true;
        jobsMsg.className = "setup-msg";
        jobsMsg.textContent = "";
        try {
          const resp = await auth_fetch("/api/jobs/cancel", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ job_id: String(j.job_id) }),
          });
          if (resp.ok) {
            await loadWorkbenchWatch();
            refreshStatus();
          } else {
            const out = await resp.json().catch(() => ({}));
            jobsMsg.className = "setup-msg err";
            jobsMsg.textContent = out.error || `取消任务失败（HTTP ${resp.status}）`;
            cancelBtn.disabled = false;
          }
        } catch (err) {
          jobsMsg.className = "setup-msg err";
          jobsMsg.textContent = `取消任务请求异常：${err}`;
          cancelBtn.disabled = false;
        }
      },
    });
  } catch (err) {
    if (reqSeq !== watchRequestSeq) return;
    watchPendingDate = null;
    syncCommittedDateControls();
    const errText = `读取值班与定时任务失败：${err}`;
    if (inboxPre && !hasExplicitDate) inboxPre.textContent = errText;
    if (activityMsg) {
      activityMsg.className = "setup-msg err";
      activityMsg.textContent = errText;
    }
  }
}

export function bindWatchEvents() {
  document.getElementById("watchInstructionsInput").addEventListener("input", () => {
    state.watchInstructionsDirty = true;
  });
  document.getElementById("watchForm").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const watchInput = document.getElementById("watchInstructionsInput");
    const watchMsg = document.getElementById("watchMsg");
    watchMsg.className = "setup-msg";
    watchMsg.textContent = "正在保存 WATCH.md…";
    try {
      const resp = await auth_fetch("/api/watch/instructions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ content: watchInput.value }),
      });
      const out = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        watchMsg.className = "setup-msg err";
        watchMsg.textContent = out.error || `保存失败（HTTP ${resp.status}）`;
        return;
      }
      state.watchInstructionsDirty = false;
      watchInput.value = out.watch_md || "";
      watchMsg.className = "setup-msg ok";
      watchMsg.textContent = "WATCH.md 已保存。";
      refreshStatus();
    } catch (err) {
      watchMsg.className = "setup-msg err";
      watchMsg.textContent = `保存异常：${err}`;
    }
  });

  document.getElementById("watchNotesInput").addEventListener("input", () => {
    watchNotesDirty = true;
  });
  document.getElementById("watchNotesForm").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const notesInput = document.getElementById("watchNotesInput");
    const notesMsg = document.getElementById("watchNotesMsg");
    notesMsg.className = "setup-msg";
    notesMsg.textContent = "正在保存 notes.md…";
    try {
      const resp = await auth_fetch("/api/watch/notes", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ content: notesInput.value }),
      });
      const out = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        notesMsg.className = "setup-msg err";
        notesMsg.textContent = out.error || `保存失败（HTTP ${resp.status}）`;
        return;
      }
      watchNotesDirty = false;
      notesInput.value = out.notes_md || "";
      notesMsg.className = "setup-msg ok";
      notesMsg.textContent = "notes.md 已保存。";
      refreshStatus();
    } catch (err) {
      notesMsg.className = "setup-msg err";
      notesMsg.textContent = `保存异常：${err}`;
    }
  });

  document.getElementById("watchFeedForm").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const nameInput = document.getElementById("watchFeedNameInput");
    const urlInput = document.getElementById("watchFeedUrlInput");
    const addBtn = document.getElementById("btnAddFeed");
    const feedsMsg = document.getElementById("watchFeedsMsg");
    const feedsListEl = document.getElementById("watchFeedsList");
    const feedsHeading = document.getElementById("watchFeedsHeading");
    const feedsErrEl = document.getElementById("watchFeedsError");
    const name = String(nameInput.value || "").trim();
    const url = String(urlInput.value || "").trim();
    if (!name || !url) {
      feedsMsg.className = "setup-msg err";
      feedsMsg.textContent = "请填写订阅源名称与 http(s) 地址。";
      return;
    }
    addBtn.disabled = true;
    feedsMsg.className = "setup-msg";
    feedsMsg.textContent = "正在添加订阅源…";
    try {
      const resp = await auth_fetch("/api/watch/feeds", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action: "add", name, url }),
      });
      const out = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        feedsMsg.className = "setup-msg err";
        feedsMsg.textContent = out.error || `添加订阅源失败（HTTP ${resp.status}）`;
        return;
      }
      nameInput.value = "";
      urlInput.value = "";
      renderWatchFeeds(feedsListEl, feedsHeading, feedsErrEl, out.feeds || [], "", {
        onRemove: handleRemoveWatchFeed,
      });
      feedsMsg.className = "setup-msg ok";
      feedsMsg.textContent = `已添加订阅源：${name}`;
      refreshStatus();
    } catch (err) {
      feedsMsg.className = "setup-msg err";
      feedsMsg.textContent = `添加订阅源异常：${err}`;
    } finally {
      addBtn.disabled = false;
    }
  });

  document.getElementById("btnWatchPrevDay").addEventListener("click", () => {
    const dateInput = document.getElementById("watchDateInput");
    const activeDate = watchPendingDate !== null ? watchPendingDate : watchSelectedDate;
    const baseDate = String(activeDate || (dateInput && dateInput.value) || watchTodayDate || "").trim();
    const prev = shiftIsoDate(baseDate, -1);
    if (prev) loadWorkbenchWatch({ date: prev });
  });
  document.getElementById("btnWatchToday").addEventListener("click", () => {
    loadWorkbenchWatch({ date: "" });
  });
  document.getElementById("watchDateInput").addEventListener("change", (ev) => {
    const val = String((ev && ev.target && ev.target.value) || "").trim();
    loadWorkbenchWatch({ date: val });
  });
  document.getElementById("btnReloadWatch").addEventListener("click", () => loadWorkbenchWatch());
  document.getElementById("btnAskInbox").addEventListener("click", () => {
    dom.inputEl.value = "帮我梳理一下待看清单（inbox.md）里的事项，看看哪些需要今天优先处理。";
    dom.inputEl.style.height = "auto";
    dom.inputEl.style.height = `${Math.min(160, dom.inputEl.scrollHeight)}px`;
    dom.inputEl.focus();
  });
}
