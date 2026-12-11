import { auth_fetch } from "./api_ui.js";
import { formatCompactTokens, formatMs, formatPercent, formatTraceTime, normalizeUsageDays } from "./format.js";
import { safeLocalSet, state } from "./state.js";

let usageRequestSeq = 0;

export function syncUsageRangeButtons() {
  for (const btn of document.querySelectorAll("[data-usage-days]")) {
    const d = normalizeUsageDays(btn.getAttribute("data-usage-days"));
    const active = d === state.usageRangeDays;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  }
}

export function renderUsageKpis(container, summary) {
  if (!container) return;
  container.textContent = "";
  const s = summary && typeof summary === "object" ? summary : {};
  const turns = Number(s.turns || 0);
  const llmCalls = Number(s.llm_calls || 0);
  const totalTokens = Number(s.total_tokens || 0);
  const promptTokens = Number(s.prompt_tokens || 0);
  const cachedTokens = Number(s.cached_tokens || 0);
  const completionTokens = Number(s.completion_tokens || 0);
  const hitRate = typeof s.cache_hit_rate === "number" && Number.isFinite(s.cache_hit_rate) ? s.cache_hit_rate : null;
  const avgTotal = typeof s.avg_total_ms === "number" && Number.isFinite(s.avg_total_ms) ? formatMs(s.avg_total_ms) : "—";
  const avgTtft = typeof s.avg_ttft_ms === "number" && Number.isFinite(s.avg_ttft_ms) ? formatMs(s.avg_ttft_ms) : "—";
  const toolCalls = Number(s.tool_calls || 0);
  const toolErrors = Number(s.tool_errors || 0);

  const cards = [
    {
      kpi: "turns",
      label: "轮次",
      val: String(turns),
      sub: `模型调用 ${llmCalls} 次`,
      subCls: "",
      title: `共 ${turns} 轮，${llmCalls} 次模型调用`,
    },
    {
      kpi: "tokens",
      label: "总 Token",
      val: formatCompactTokens(totalTokens),
      sub: `缓存命中 ${formatPercent(hitRate)}`,
      subCls: hitRate !== null && hitRate >= 0.5 ? "ok" : "",
      title: `输入 ${promptTokens}（缓存 ${cachedTokens}）+ 输出 ${completionTokens} = ${totalTokens}`,
    },
    {
      kpi: "latency",
      label: "平均耗时",
      val: avgTotal,
      sub: `首字 TTFT ${avgTtft}`,
      subCls: "",
      title: `平均单轮耗时 ${avgTotal}，平均首字延迟 ${avgTtft}`,
    },
    {
      kpi: "tools",
      label: "工具调用",
      val: String(toolCalls),
      sub: `报错 ${toolErrors} 次`,
      subCls: toolErrors > 0 ? "err" : (toolCalls > 0 ? "ok" : ""),
      title: `共调用工具 ${toolCalls} 次，失败 ${toolErrors} 次`,
    },
  ];

  for (const spec of cards) {
    const card = document.createElement("div");
    card.className = "usage-kpi-card";
    card.title = spec.title;

    const lbl = document.createElement("div");
    lbl.className = "usage-kpi-label";
    lbl.textContent = spec.label;

    const val = document.createElement("div");
    val.className = "usage-kpi-val";
    val.setAttribute("data-kpi", spec.kpi);
    val.textContent = spec.val;

    const sub = document.createElement("div");
    sub.className = `usage-kpi-sub${spec.subCls ? ` ${spec.subCls}` : ""}`;
    sub.textContent = spec.sub;

    card.appendChild(lbl);
    card.appendChild(val);
    card.appendChild(sub);
    container.appendChild(card);
  }
}

export function renderUsageModels(container, byModel) {
  if (!container) return;
  container.textContent = "";
  const rows = Array.isArray(byModel) ? byModel : [];
  if (rows.length === 0) {
    const empty = document.createElement("div");
    empty.className = "setup-hint";
    empty.textContent = "当前时间窗口内暂无模型用量记录。";
    container.appendChild(empty);
    return;
  }

  const wrap = document.createElement("div");
  wrap.className = "usage-table-card";
  const table = document.createElement("table");
  table.className = "usage-table";

  const thead = document.createElement("thead");
  const headTr = document.createElement("tr");
  for (const col of ["模型", "轮次", "Token", "命中率"]) {
    const th = document.createElement("th");
    th.textContent = col;
    headTr.appendChild(th);
  }
  thead.appendChild(headTr);
  table.appendChild(thead);

  const tbody = document.createElement("tbody");
  for (const m of rows) {
    const tr = document.createElement("tr");
    const modelName = String(m.model || "未命名");
    const totalTok = Number(m.total_tokens || 0);
    const promptTok = Number(m.prompt_tokens || 0);
    const cachedTok = Number(m.cached_tokens || 0);
    const compTok = Number(m.completion_tokens || 0);
    const tools = Number(m.tool_calls || 0);
    const errs = Number(m.tool_errors || 0);
    tr.title = `${modelName} · 输入 ${promptTok}（缓存 ${cachedTok}）+ 输出 ${compTok} · 工具 ${tools}（报错 ${errs}）`;

    const tdModel = document.createElement("td");
    tdModel.textContent = modelName;
    tdModel.title = modelName;

    const tdTurns = document.createElement("td");
    tdTurns.textContent = String(Number(m.turns || 0));

    const tdTok = document.createElement("td");
    tdTok.textContent = formatCompactTokens(totalTok);

    const tdHit = document.createElement("td");
    tdHit.textContent = formatPercent(m.cache_hit_rate);

    tr.appendChild(tdModel);
    tr.appendChild(tdTurns);
    tr.appendChild(tdTok);
    tr.appendChild(tdHit);
    tbody.appendChild(tr);
  }
  table.appendChild(tbody);
  wrap.appendChild(table);
  container.appendChild(wrap);
}

export function renderUsageRecent(container, headingEl, recent, openTraceIds = new Set()) {
  if (!container) return;
  const items = Array.isArray(recent) ? recent : [];
  if (headingEl) {
    headingEl.textContent = items.length > 0 ? `近期回合轨迹（${items.length}）` : "近期回合轨迹";
  }
  container.textContent = "";
  if (items.length === 0) {
    const empty = document.createElement("div");
    empty.className = "setup-hint";
    empty.textContent = "暂无回合轨迹。发送一条消息后这里会记录耗时、缓存与工具步骤。";
    container.appendChild(empty);
    return;
  }

  for (const item of items) {
    const isExternal = item.channel_scope === "external";
    const toolErrs = Number(item.tool_errors_count || 0);
    const toolCount = Number(item.tool_calls_count || 0);
    const traceId = String(item.message_id ?? "");

    const row = document.createElement("div");
    row.className = "usage-row";

    const head = document.createElement("div");
    head.className = "usage-row-head";

    const dot = document.createElement("span");
    dot.className = `status-dot ${toolErrs > 0 ? "err" : "ok"}`;
    dot.title = toolErrs > 0 ? `含 ${toolErrs} 次工具报错` : "回合正常";
    head.appendChild(dot);

    const timeEl = document.createElement("span");
    timeEl.className = "usage-row-time";
    timeEl.textContent = formatTraceTime(item.created_at);
    head.appendChild(timeEl);

    if (item.model) {
      const modelBadge = document.createElement("span");
      modelBadge.className = "usage-badge model";
      modelBadge.textContent = String(item.model);
      modelBadge.title = String(item.model);
      head.appendChild(modelBadge);
    }

    const sessBadge = document.createElement("span");
    sessBadge.className = `usage-badge${isExternal ? " external" : ""}`;
    const rawCid = String(item.chat_id || "");
    sessBadge.textContent = isExternal ? rawCid : (rawCid === "web" ? "默认会话" : rawCid);
    sessBadge.title = isExternal ? "外部通道会话（已脱敏）" : `本地会话：${rawCid}`;
    head.appendChild(sessBadge);

    row.appendChild(head);

    const meta = document.createElement("div");
    meta.className = "usage-row-meta";

    const tokSpan = document.createElement("span");
    tokSpan.textContent = `${formatCompactTokens(Number(item.total_tokens || 0))} tok · 命中 ${formatPercent(item.cache_hit_rate)}`;
    meta.appendChild(tokSpan);

    const latParts = [];
    if (typeof item.total_ms === "number" && Number.isFinite(item.total_ms)) {
      latParts.push(formatMs(item.total_ms));
    }
    if (typeof item.ttft_ms === "number" && Number.isFinite(item.ttft_ms)) {
      latParts.push(`TTFT ${formatMs(item.ttft_ms)}`);
    }
    if (latParts.length > 0) {
      const latSpan = document.createElement("span");
      latSpan.textContent = latParts.join(" / ");
      meta.appendChild(latSpan);
    }

    if (toolCount > 0) {
      const toolSpan = document.createElement("span");
      toolSpan.textContent = `${toolCount} 工具`;
      meta.appendChild(toolSpan);
      if (toolErrs > 0) {
        const errSpan = document.createElement("span");
        errSpan.className = "usage-err-text";
        errSpan.textContent = `${toolErrs} 报错`;
        meta.appendChild(errSpan);
      }
    }
    row.appendChild(meta);

    if (isExternal) {
      const extNote = document.createElement("div");
      extNote.className = "usage-ext-note";
      extNote.textContent = "外部会话参数已脱敏";
      row.appendChild(extNote);
    }

    const steps = Array.isArray(item.tool_calls) ? item.tool_calls : [];
    if (steps.length > 0 || toolCount > 0) {
      const details = document.createElement("details");
      details.className = "usage-tools";
      if (traceId) details.setAttribute("data-trace-id", traceId);
      if (traceId && openTraceIds.has(traceId)) details.open = true;

      const summary = document.createElement("summary");
      const stepNum = toolCount || steps.length;
      summary.textContent = `展开工具步骤（${stepNum} 步${toolErrs > 0 ? `，${toolErrs} 报错` : ""}）`;
      details.appendChild(summary);

      const list = document.createElement("div");
      list.className = "usage-tools-list";

      for (const st of steps) {
        const stepBox = document.createElement("div");
        stepBox.className = `usage-tool-step${st.is_error ? " err" : ""}`;

        const stHead = document.createElement("div");
        stHead.className = "usage-tool-head";

        const stName = document.createElement("span");
        stName.className = "usage-tool-name";
        const labelPart = !isExternal && st.label ? ` · ${String(st.label)}` : "";
        stName.textContent = `${String(st.tool || "tool")}${labelPart}`;
        stHead.appendChild(stName);

        const stDur = document.createElement("span");
        stDur.className = "usage-tool-dur";
        const durText = typeof st.duration_ms === "number" && Number.isFinite(st.duration_ms)
          ? formatMs(st.duration_ms)
          : "—";
        stDur.textContent = `${durText}${st.is_error ? " · 报错" : ""}`;
        stHead.appendChild(stDur);

        stepBox.appendChild(stHead);

        if (!isExternal) {
          const argsStr = String(st.arguments || "").trim();
          if (argsStr) {
            const argPre = document.createElement("pre");
            argPre.className = "usage-tool-pre";
            argPre.textContent = `参数: ${argsStr}`;
            stepBox.appendChild(argPre);
          }
          const obsStr = String(st.observation || "").trim();
          if (obsStr) {
            const obsPre = document.createElement("pre");
            obsPre.className = "usage-tool-pre";
            const clipped = obsStr.length > 260 ? `${obsStr.slice(0, 260)}…` : obsStr;
            obsPre.textContent = `结果: ${clipped}`;
            stepBox.appendChild(obsPre);
          }
        }
        list.appendChild(stepBox);
      }

      if (toolCount > steps.length) {
        const truncNote = document.createElement("div");
        truncNote.className = "setup-hint";
        truncNote.textContent = `共 ${toolCount} 步，已持久化展示前 ${steps.length} 步。`;
        list.appendChild(truncNote);
      }

      details.appendChild(list);
      row.appendChild(details);
    }

    container.appendChild(row);
  }
}

export async function loadWorkbenchUsage({ quiet = false } = {}) {
  const msgEl = document.getElementById("wbUsageMsg");
  const kpisEl = document.getElementById("wbUsageKpis");
  const modelsEl = document.getElementById("wbUsageModels");
  const recentEl = document.getElementById("wbUsageRecent");
  const recentHeadingEl = document.getElementById("wbUsageRecentHeading");
  syncUsageRangeButtons();

  const reqSeq = ++usageRequestSeq;
  const openTraceIds = new Set();
  if (recentEl && recentEl.querySelectorAll) {
    for (const d of recentEl.querySelectorAll("details[open][data-trace-id]")) {
      const tid = d.getAttribute("data-trace-id");
      if (tid) openTraceIds.add(tid);
    }
  }

  if (!quiet && msgEl) {
    msgEl.className = "setup-msg";
    msgEl.textContent = "正在读取用量与回合轨迹…";
  }

  try {
    const res = await auth_fetch(`/api/usage?days=${encodeURIComponent(String(state.usageRangeDays))}&limit=30`);
    const data = await res.json().catch(() => ({}));
    if (reqSeq !== usageRequestSeq) return;
    if (!res.ok) {
      if (msgEl) {
        msgEl.className = "setup-msg err";
        msgEl.textContent = data.error || `读取用量失败（HTTP ${res.status}）`;
      }
      return;
    }
    if (msgEl) {
      msgEl.className = "setup-msg hidden";
      msgEl.textContent = "";
    }
    renderUsageKpis(kpisEl, data.summary);
    renderUsageModels(modelsEl, data.summary && data.summary.by_model);
    renderUsageRecent(recentEl, recentHeadingEl, data.recent, openTraceIds);
  } catch (err) {
    if (reqSeq !== usageRequestSeq) return;
    if (msgEl) {
      msgEl.className = "setup-msg err";
      msgEl.textContent = `读取用量与轨迹失败：${err}`;
    }
  }
}

export function bindUsageEvents() {
  for (const rangeBtn of document.querySelectorAll("[data-usage-days]")) {
    rangeBtn.addEventListener("click", () => {
      state.usageRangeDays = normalizeUsageDays(rangeBtn.getAttribute("data-usage-days"));
      safeLocalSet("my_helper_usage_days", String(state.usageRangeDays));
      loadWorkbenchUsage();
    });
  }
  const reloadUsageBtn = document.getElementById("btnReloadUsage");
  if (reloadUsageBtn) {
    reloadUsageBtn.addEventListener("click", () => loadWorkbenchUsage());
  }
}
