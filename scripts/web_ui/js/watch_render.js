import { formatTraceTime } from "./format.js";
import { state } from "./state.js";

export function isSafeWatchHref(rawUrl) {
  const url = String(rawUrl || "").trim();
  if (!url || url.length > 2048) return false;
  if (!/^https?:\/\/[^/\s]+/i.test(url)) return false;
  if (/[\x00-\x1f\x7f\s`"<>']/.test(url)) return false;
  return true;
}

export function shiftIsoDate(isoDate, deltaDays) {
  const match = String(isoDate || "").trim().match(/^(\d{4})-(\d{2})-(\d{2})$/);
  if (!match) return "";
  const dt = new Date(Date.UTC(Number(match[1]), Number(match[2]) - 1, Number(match[3]) + Number(deltaDays || 0)));
  if (!Number.isFinite(dt.getTime())) return "";
  const y = String(dt.getUTCFullYear()).padStart(4, "0");
  const m = String(dt.getUTCMonth() + 1).padStart(2, "0");
  const d = String(dt.getUTCDate()).padStart(2, "0");
  return `${y}-${m}-${d}`;
}

export function shouldOverwriteWatchInput(
  watchInput,
  isDirty = state.watchInstructionsDirty,
  activeEl = (typeof document !== "undefined" ? document.activeElement : null)
) {
  if (!watchInput) return false;
  if (isDirty) return false;
  if (activeEl && activeEl === watchInput) return false;
  return true;
}

export function formatWatchEventTime(isoStr) {
  const raw = String(isoStr || "").trim();
  if (!raw) return "";
  const m = raw.match(/^\d{4}-(\d{2}-\d{2})[T ](\d{2}:\d{2})/);
  if (m) return `${m[1]} ${m[2]}`;
  return formatTraceTime(raw);
}

export function orderWatchLogEntriesNewestBlockFirst(entries) {
  const blocks = [];
  for (const entry of entries) {
    if (!entry || typeof entry !== "object") continue;
    const timeKey = String(entry.time || "").trim();
    const prev = blocks.length > 0 ? blocks[blocks.length - 1] : null;
    if (prev && prev.time === timeKey) {
      prev.items.push(entry);
    } else {
      blocks.push({ time: timeKey, items: [entry] });
    }
  }
  const ordered = [];
  for (let i = blocks.length - 1; i >= 0; i -= 1) {
    for (const item of blocks[i].items) {
      ordered.push(item);
    }
  }
  return ordered;
}

export function renderWatchLogEntries(container, entries) {
  if (!container) return;
  container.textContent = "";
  const items = orderWatchLogEntriesNewestBlockFirst(Array.isArray(entries) ? entries : []);
  if (items.length === 0) {
    const empty = document.createElement("div");
    empty.className = "setup-hint";
    empty.textContent = "当日暂无值班动态或留痕记录。";
    container.appendChild(empty);
    return;
  }
  const kindLabels = {
    audit: "变更留痕",
    wake: "唤醒",
    review: "晚间复盘",
    error: "异常",
    info: "记录",
  };
  for (const entry of items) {
    const rawKind = String(entry.kind || "info");
    const kind = Object.prototype.hasOwnProperty.call(kindLabels, rawKind) ? rawKind : "info";
    const memChanged = Boolean(entry.memory_changed);

    const card = document.createElement("div");
    card.className = `watch-log-item kind-${kind}${memChanged ? " mem-diff" : ""}`;
    card.setAttribute("data-log-kind", kind);

    const head = document.createElement("div");
    head.className = "watch-log-head";

    const badge = document.createElement("span");
    badge.className = `watch-kind-pill kind-${kind}`;
    badge.textContent = kindLabels[kind];
    head.appendChild(badge);

    if (memChanged) {
      const memPill = document.createElement("span");
      memPill.className = "watch-kind-pill mem-diff";
      memPill.textContent = "含记忆变动";
      head.appendChild(memPill);
    }

    const timeStr = String(entry.time || "").trim();
    if (timeStr) {
      const timeEl = document.createElement("span");
      timeEl.className = "watch-log-time";
      timeEl.textContent = timeStr;
      head.appendChild(timeEl);
    }

    const textEl = document.createElement("div");
    textEl.className = "watch-log-text";
    textEl.textContent = String(entry.text || "");

    card.appendChild(head);
    card.appendChild(textEl);
    container.appendChild(card);
  }
}

export function renderWatchDayEvents(listEl, summaryEl, errEl, events, eventsError = "") {
  const items = Array.isArray(events) ? events : [];
  if (summaryEl) {
    summaryEl.textContent = `当日事件流（${items.length}）`;
  }
  if (errEl) {
    const cleanErr = String(eventsError || "").trim();
    errEl.classList.toggle("hidden", !cleanErr);
    errEl.textContent = cleanErr ? `事件流读取异常：${cleanErr}` : "";
  }
  if (!listEl) return;
  listEl.textContent = "";
  if (items.length === 0) {
    const empty = document.createElement("div");
    empty.className = "setup-hint";
    empty.textContent = eventsError ? "当前日期的事件文件异常，已跳过展示。" : "当日暂无采集到的观察事件。";
    listEl.appendChild(empty);
    return;
  }
  for (const ev of items) {
    if (!ev || typeof ev !== "object") continue;
    const card = document.createElement("div");
    card.className = "watch-event-card";

    const head = document.createElement("div");
    head.className = "watch-event-head";

    const srcBadge = document.createElement("span");
    srcBadge.className = "watch-src-badge";
    srcBadge.textContent = String(ev.source || "unknown");
    srcBadge.title = String(ev.source || "");
    head.appendChild(srcBadge);

    const atStr = String(ev.at || "").trim();
    if (atStr) {
      const timeEl = document.createElement("span");
      timeEl.className = "watch-log-time";
      timeEl.textContent = formatWatchEventTime(atStr);
      head.appendChild(timeEl);
    }

    const idStr = String(ev.id || "").trim();
    if (idStr) {
      const idEl = document.createElement("span");
      idEl.className = "watch-event-id";
      idEl.textContent = idStr;
      head.appendChild(idEl);
    }
    card.appendChild(head);

    const titleText = String(ev.title || "（无标题）");
    const safeUrl = String(ev.url || "").trim();
    if (isSafeWatchHref(safeUrl)) {
      const link = document.createElement("a");
      link.className = "watch-event-title watch-ext-link";
      link.href = safeUrl;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.textContent = titleText;
      card.appendChild(link);
    } else {
      const titleDiv = document.createElement("div");
      titleDiv.className = "watch-event-title";
      titleDiv.textContent = titleText;
      card.appendChild(titleDiv);
    }

    const bodyText = String(ev.text || "").trim();
    if (bodyText) {
      const textDiv = document.createElement("div");
      textDiv.className = "watch-event-text";
      textDiv.textContent = bodyText;
      card.appendChild(textDiv);
    }
    listEl.appendChild(card);
  }
}

export function renderWatchFeeds(listEl, headingEl, errEl, feeds, feedsError = "", { onRemove = null } = {}) {
  const items = Array.isArray(feeds) ? feeds : [];
  if (headingEl) {
    headingEl.textContent = items.length > 0 ? `订阅信息源（RSS/Atom · ${items.length}）` : "订阅信息源（RSS/Atom）";
  }
  if (errEl) {
    const cleanErr = String(feedsError || "").trim();
    errEl.classList.toggle("hidden", !cleanErr);
    errEl.textContent = cleanErr ? `feeds.json 读取异常：${cleanErr}` : "";
  }
  if (!listEl) return;
  listEl.textContent = "";
  if (items.length === 0) {
    const empty = document.createElement("div");
    empty.className = "setup-hint";
    empty.textContent = feedsError ? "订阅配置文件异常，请修复后再添加。" : "暂未配置 RSS/Atom 订阅源，可在下方直接添加。";
    listEl.appendChild(empty);
    return;
  }
  for (const feed of items) {
    if (!feed || typeof feed !== "object") continue;
    const row = document.createElement("div");
    row.className = "watch-feed-row";

    const info = document.createElement("div");
    info.className = "watch-feed-info";

    const head = document.createElement("div");
    head.className = "watch-feed-head";

    const nameEl = document.createElement("span");
    nameEl.className = "watch-feed-name";
    nameEl.textContent = String(feed.name || "");
    head.appendChild(nameEl);

    if (feed.enabled === false) {
      const disPill = document.createElement("span");
      disPill.className = "ak-pill";
      disPill.textContent = "已停用";
      head.appendChild(disPill);
    }
    info.appendChild(head);

    const rawUrl = String(feed.url || "").trim();
    if (isSafeWatchHref(rawUrl)) {
      const link = document.createElement("a");
      link.className = "watch-feed-url watch-ext-link";
      link.href = rawUrl;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.textContent = rawUrl;
      link.title = rawUrl;
      info.appendChild(link);
    } else {
      const urlSpan = document.createElement("span");
      urlSpan.className = "watch-feed-url";
      urlSpan.textContent = rawUrl;
      urlSpan.title = rawUrl;
      info.appendChild(urlSpan);
    }
    row.appendChild(info);

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "btn-cancel-job watch-feed-del-btn";
    delBtn.setAttribute("data-feed-name", String(feed.name || ""));
    delBtn.textContent = "删除";
    if (typeof onRemove === "function") {
      delBtn.addEventListener("click", () => onRemove(feed, delBtn));
    }
    row.appendChild(delBtn);
    listEl.appendChild(row);
  }
}

export function renderWatchInboxItems(listEl, headingEl, items, { onResolve = null } = {}) {
  const rows = Array.isArray(items) ? items : [];
  if (headingEl) {
    headingEl.textContent = rows.length > 0 ? `待看清单（inbox.md · ${rows.length}）` : "待看清单（inbox.md）";
  }
  if (!listEl) return;
  listEl.textContent = "";
  if (rows.length === 0) {
    const empty = document.createElement("div");
    empty.className = "setup-hint";
    empty.textContent = "（暂无待看事项）";
    listEl.appendChild(empty);
    return;
  }
  for (const item of rows) {
    if (!item || typeof item !== "object") continue;
    const row = document.createElement("div");
    row.className = "watch-inbox-row";

    const body = document.createElement("div");
    body.className = "watch-inbox-body";

    const atStr = String(item.at || "").trim();
    const srcStr = String(item.source || "").trim();
    if (atStr || srcStr) {
      const meta = document.createElement("div");
      meta.className = "watch-inbox-meta";
      if (srcStr) {
        const srcBadge = document.createElement("span");
        srcBadge.className = "watch-src-badge";
        srcBadge.textContent = srcStr;
        meta.appendChild(srcBadge);
      }
      if (atStr) {
        const timeEl = document.createElement("span");
        timeEl.className = "watch-log-time";
        timeEl.textContent = atStr;
        meta.appendChild(timeEl);
      }
      body.appendChild(meta);
    }

    const textEl = document.createElement("div");
    textEl.className = "watch-inbox-text";
    textEl.textContent = String(item.text || item.raw || "");
    body.appendChild(textEl);

    const safeUrl = String(item.url || "").trim();
    if (isSafeWatchHref(safeUrl)) {
      const link = document.createElement("a");
      link.className = "watch-ext-link watch-inbox-link";
      link.href = safeUrl;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.textContent = safeUrl;
      body.appendChild(link);
    }
    row.appendChild(body);

    const resolveBtn = document.createElement("button");
    resolveBtn.type = "button";
    resolveBtn.className = "watch-resolve-btn";
    resolveBtn.setAttribute("data-inbox-index", String(item.index || ""));
    resolveBtn.textContent = "已处理";
    if (typeof onResolve === "function") {
      resolveBtn.addEventListener("click", () => onResolve(item, resolveBtn));
    }
    row.appendChild(resolveBtn);
    listEl.appendChild(row);
  }
}

export function renderJobsList(jobsListEl, jobs, { onCancel = null } = {}) {
  if (!jobsListEl) return;
  jobsListEl.textContent = "";
  if (!Array.isArray(jobs) || jobs.length === 0) {
    const empty = document.createElement("div");
    empty.className = "setup-hint";
    empty.textContent = "当前暂无定时提醒，可以直接在对话里让我帮你定。";
    jobsListEl.appendChild(empty);
    return;
  }
  for (const j of jobs) {
    const row = document.createElement("div");
    row.className = "job-row";

    const info = document.createElement("div");
    info.className = "job-info";

    const titleRow = document.createElement("div");
    titleRow.style.display = "flex";
    titleRow.style.alignItems = "center";
    titleRow.style.gap = "6px";
    titleRow.style.flexWrap = "wrap";

    const badge = document.createElement("span");
    const isActive = j.status === "active";
    const isFailed = j.status === "failed" || j.status === "error";
    badge.className = `ak-pill${isActive ? " ok" : (isFailed ? " err" : "")}`;
    badge.textContent = isActive ? "生效中" : String(j.status || "");

    const titleSpan = document.createElement("span");
    titleSpan.className = "job-title";
    titleSpan.textContent = String(j.payload || "");

    titleRow.appendChild(badge);
    titleRow.appendChild(titleSpan);
    info.appendChild(titleRow);

    const meta = document.createElement("div");
    meta.className = "job-meta";
    const nextStr = String(j.next_run_at || "").slice(0, 16).replace("T", " ");
    meta.textContent = `${String(j.schedule_type || "")} ${String(j.spec || "")} · ${String(j.kind || "")}${nextStr ? ` · 下次 ${nextStr}` : ""}`;
    info.appendChild(meta);

    const errText = String(j.last_error || "").trim();
    if (errText) {
      const errEl = document.createElement("div");
      errEl.className = "job-error";
      errEl.textContent = `最近错误：${errText}`;
      info.appendChild(errEl);
    }
    row.appendChild(info);

    if (isActive && j.job_id) {
      const cancelBtn = document.createElement("button");
      cancelBtn.type = "button";
      cancelBtn.className = "btn-cancel-job";
      cancelBtn.setAttribute("data-job-id", String(j.job_id));
      cancelBtn.textContent = "取消";
      if (typeof onCancel === "function") {
        cancelBtn.addEventListener("click", () => onCancel(j, cancelBtn));
      }
      row.appendChild(cancelBtn);
    }
    jobsListEl.appendChild(row);
  }
}
