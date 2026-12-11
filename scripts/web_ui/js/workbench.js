import { auth_fetch, syncLeftRail, syncMaskVisibility, syncWorkbenchTabIndicator } from "./api_ui.js";
import { clampWorkbenchWidth, normalizeWorkbenchTab, parseMemorySections } from "./format.js";
import { dom, safeLocalSet, state } from "./state.js";
import { loadWorkbenchUsage } from "./workbench_usage.js";
import { loadWorkbenchWatch } from "./workbench_watch.js";

export function renderWorkbenchState({ loadData = false } = {}) {
  state.wbActiveTab = normalizeWorkbenchTab(state.wbActiveTab);
  dom.workbenchEl.style.width = `${state.wbWidth}px`;
  dom.workbenchEl.classList.toggle("hidden", !state.wbOpen);
  dom.wbSplitterEl.classList.toggle("hidden", !state.wbOpen || window.innerWidth < 1024);
  for (const btn of document.querySelectorAll("[data-wb]")) {
    btn.classList.toggle("active", state.wbOpen && btn.getAttribute("data-wb") === state.wbActiveTab);
  }
  for (const tab of document.querySelectorAll("[data-wb-tab]")) {
    const isActive = tab.getAttribute("data-wb-tab") === state.wbActiveTab;
    tab.classList.toggle("active", isActive);
    tab.setAttribute("aria-selected", isActive ? "true" : "false");
  }
  syncWorkbenchTabIndicator();
  const watchPane = document.getElementById("wb-watch");
  const memPane = document.getElementById("wb-memory");
  const usagePane = document.getElementById("wb-usage");
  if (watchPane) watchPane.classList.toggle("hidden", state.wbActiveTab !== "watch");
  if (memPane) memPane.classList.toggle("hidden", state.wbActiveTab !== "memory");
  if (usagePane) usagePane.classList.toggle("hidden", state.wbActiveTab !== "usage");
  syncMaskVisibility();
  if (state.wbOpen && loadData) {
    if (state.wbActiveTab === "watch") loadWorkbenchWatch();
    else if (state.wbActiveTab === "memory") loadWorkbenchMemory();
    else loadWorkbenchUsage();
  }
}

export function renderStructuredMemoryBody(container, bodyText) {
  const clean = String(bodyText || "").trim();
  if (!clean) {
    const empty = document.createElement("div");
    empty.className = "mem-plain-line";
    empty.textContent = "（暂无条目）";
    container.appendChild(empty);
    return;
  }
  for (const rawLine of clean.split("\n")) {
    const trimmed = rawLine.trim();
    if (!trimmed) continue;
    const headMatch = trimmed.match(/^#{1,4}\s+(.*)$/);
    if (headMatch) {
      const sub = document.createElement("div");
      sub.className = "mem-subhead";
      sub.textContent = headMatch[1].trim();
      container.appendChild(sub);
      continue;
    }
    const bulletMatch = trimmed.match(/^[-*+•]\s+(.*)$/);
    if (bulletMatch) {
      const item = document.createElement("div");
      item.className = "mem-item-line";
      item.textContent = bulletMatch[1];
      container.appendChild(item);
    } else {
      const plain = document.createElement("div");
      plain.className = "mem-plain-line";
      plain.textContent = trimmed;
      container.appendChild(plain);
    }
  }
}

export function renderRuntimeDiagnosticSummary(summaryEl, statusData) {
  if (!summaryEl) return;
  summaryEl.textContent = "";
  const st = statusData && typeof statusData === "object" ? statusData : {};
  const tools = Array.isArray(st.tools) ? st.tools : [];
  const cons = st.consolidation && typeof st.consolidation === "object" ? st.consolidation : {};
  const comp = st.compaction && typeof st.compaction === "object" ? st.compaction : {};

  const kvGrid = document.createElement("div");
  kvGrid.className = "runtime-kv-grid";
  const kvs = [
    { k: "执行模式", v: String(st.execution_mode || "-") },
    { k: "已启用工具", v: `${tools.length} 项` },
    { k: "后台沉淀", v: cons.enabled === false ? "已关闭" : (cons.in_flight ? "执行中" : "就绪") },
    { k: "上下文压缩", v: comp.enabled === false ? "已关闭" : (comp.in_flight ? "压缩中" : "就绪") },
  ];
  for (const pair of kvs) {
    const cell = document.createElement("div");
    cell.className = "runtime-kv";
    const kEl = document.createElement("div");
    kEl.className = "runtime-kv-k";
    kEl.textContent = pair.k;
    const vEl = document.createElement("div");
    vEl.className = "runtime-kv-v";
    vEl.textContent = pair.v;
    vEl.title = pair.v;
    cell.appendChild(kEl);
    cell.appendChild(vEl);
    kvGrid.appendChild(cell);
  }
  summaryEl.appendChild(kvGrid);

  if (tools.length > 0) {
    const wrap = document.createElement("div");
    wrap.className = "runtime-tools-wrap";
    for (const t of tools) {
      const chip = document.createElement("span");
      chip.className = "runtime-tool-chip";
      chip.textContent = String(t);
      wrap.appendChild(chip);
    }
    summaryEl.appendChild(wrap);
  }
}

export async function loadWorkbenchMemory() {
  const cardsEl = document.getElementById("memoryCards");
  const runtimeBox = document.getElementById("memoryRuntimeBox");
  const runtimeSummary = document.getElementById("memoryRuntimeSummary");
  cardsEl.textContent = "";
  const loading = document.createElement("div");
  loading.className = "setup-hint";
  loading.textContent = "正在读取长期记忆…";
  cardsEl.appendChild(loading);

  try {
    const [memRes, stRes] = await Promise.all([auth_fetch("/api/memory"), auth_fetch("/api/status")]);
    const mem = await memRes.json().catch(() => ({}));
    const st = await stRes.json().catch(() => ({}));
    cardsEl.textContent = "";
    if (!memRes.ok || !stRes.ok) {
      const errDiv = document.createElement("div");
      errDiv.className = "setup-msg err";
      errDiv.textContent = mem.error || st.error || `读取失败（HTTP ${memRes.ok ? stRes.status : memRes.status}）`;
      cardsEl.appendChild(errDiv);
      return;
    }
    const sections = parseMemorySections(mem.overview || "");
    if (sections.length === 0) {
      const empty = document.createElement("div");
      empty.className = "setup-hint";
      empty.textContent = "暂无长期记忆记录。聊天时告诉助手你的偏好或事实，它会自动沉淀到这里。";
      cardsEl.appendChild(empty);
    } else {
      sections.forEach((sec, idx) => {
        const card = document.createElement("div");
        card.className = "wb-card";

        const head = document.createElement("div");
        head.className = "mem-card-head";
        const code = document.createElement("span");
        code.className = "mem-card-code";
        code.textContent = `M-${String(idx + 1).padStart(2, "0")}`;
        const tag = document.createElement("span");
        tag.className = "mem-card-tag";
        tag.textContent = sec.title || "长期记忆";
        head.appendChild(code);
        head.appendChild(tag);

        const body = document.createElement("div");
        body.className = "mem-card-body";
        renderStructuredMemoryBody(body, sec.body);

        card.appendChild(head);
        card.appendChild(body);
        cardsEl.appendChild(card);
      });
    }
    renderRuntimeDiagnosticSummary(runtimeSummary, st);
    const tools = Array.isArray(st.tools) ? st.tools : [];
    runtimeBox.textContent =
      `执行模式：${st.execution_mode || "-"}\n` +
      `已启用工具 (${tools.length})：${tools.join(", ")}\n\n` +
      `【后台沉淀状态】\n${JSON.stringify(st.consolidation || {}, null, 2)}\n\n` +
      `【上下文压缩状态】\n${JSON.stringify(st.compaction || {}, null, 2)}`;
  } catch (err) {
    cardsEl.textContent = "";
    const errDiv = document.createElement("div");
    errDiv.className = "setup-msg err";
    errDiv.textContent = `读取长期记忆失败：${err}`;
    cardsEl.appendChild(errDiv);
  }
}

export function bindWorkbenchEvents() {
  for (const btn of document.querySelectorAll("[data-wb]")) {
    btn.addEventListener("click", () => {
      const targetTab = normalizeWorkbenchTab(btn.getAttribute("data-wb"));
      if (state.wbOpen && state.wbActiveTab === targetTab) {
        state.wbOpen = false;
      } else {
        state.wbOpen = true;
        state.wbActiveTab = targetTab;
        if (window.innerWidth < 768) {
          state.mobileLeftOpen = false;
          syncLeftRail();
        }
      }
      if (window.innerWidth >= 1024) {
        safeLocalSet("my_helper_wb_open", state.wbOpen ? "1" : "0");
      }
      safeLocalSet("my_helper_wb_tab", state.wbActiveTab);
      renderWorkbenchState({ loadData: true });
    });
  }
  for (const tab of document.querySelectorAll("[data-wb-tab]")) {
    tab.addEventListener("click", () => {
      state.wbActiveTab = normalizeWorkbenchTab(tab.getAttribute("data-wb-tab"));
      safeLocalSet("my_helper_wb_tab", state.wbActiveTab);
      renderWorkbenchState({ loadData: true });
    });
  }
  document.getElementById("btnCloseWorkbench").addEventListener("click", () => {
    state.wbOpen = false;
    if (window.innerWidth >= 1024) safeLocalSet("my_helper_wb_open", "0");
    renderWorkbenchState({ loadData: false });
  });

  // 桌面端右侧工作台拖拽调宽
  let resizingWb = false;
  dom.wbSplitterEl.addEventListener("mousedown", (ev) => {
    resizingWb = true;
    dom.wbSplitterEl.classList.add("dragging");
    document.body.style.userSelect = "none";
    ev.preventDefault();
  });
  window.addEventListener("mousemove", (ev) => {
    if (!resizingWb) return;
    state.wbWidth = clampWorkbenchWidth(window.innerWidth - ev.clientX);
    dom.workbenchEl.style.width = `${state.wbWidth}px`;
  });
  window.addEventListener("mouseup", () => {
    if (!resizingWb) return;
    resizingWb = false;
    dom.wbSplitterEl.classList.remove("dragging");
    document.body.style.userSelect = "";
    safeLocalSet("my_helper_wb_width", String(state.wbWidth));
  });
  document.getElementById("btnReloadMemory").addEventListener("click", loadWorkbenchMemory);
  document.getElementById("btnRefresh").addEventListener("click", async () => {
    const msgEl = document.getElementById("memRefreshMsg");
    msgEl.className = "setup-msg";
    msgEl.textContent = "正在刷新当前会话索引缓存…";
    try {
      const res = await auth_fetch("/api/refresh", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ chat_id: state.chatId }),
      });
      if (!res.ok) {
        const data = await res.json().catch(() => ({}));
        msgEl.className = "setup-msg err";
        msgEl.textContent = data.error || `刷新失败（HTTP ${res.status}）`;
        return;
      }
      msgEl.className = "setup-msg ok";
      msgEl.textContent = "已刷新系统提示词缓存，下一轮将加载最新规则与 MEMORY.md 索引。";
      await loadWorkbenchMemory();
    } catch (err) {
      msgEl.className = "setup-msg err";
      msgEl.textContent = `刷新请求异常：${err}`;
    }
  });
}
