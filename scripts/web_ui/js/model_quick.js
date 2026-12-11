import { applyStatusSnapshot, auth_fetch, refreshStatus, showLiveToast } from "./api_ui.js";
import { dom, state } from "./state.js";

let modelQuickRequestSeq = 0;

export function renderModelQuickMenuItems(listEl, overview, { activeAlias = "", switching = false, onSelect = null } = {}) {
  listEl.textContent = "";
  const configured = overview && overview.configured && typeof overview.configured === "object"
    ? overview.configured
    : null;
  const modelsMap = configured && configured.models && typeof configured.models === "object"
    ? configured.models
    : {};
  const rolesMap = configured && configured.roles && typeof configured.roles === "object"
    ? configured.roles
    : {};
  const aliases = Object.keys(modelsMap);
  const effectiveActive = String(
    activeAlias ||
    (overview && overview.active_model && overview.active_model.alias) ||
    (configured && configured.default) ||
    ""
  );

  if (aliases.length === 0) {
    const emptyEl = document.createElement("div");
    emptyEl.className = "model-quick-empty";
    emptyEl.textContent = "尚未配置模型，请点击下方「配置模型与密钥…」完成引导。";
    listEl.appendChild(emptyEl);
    return 0;
  }

  for (const alias of aliases) {
    const entry = modelsMap[alias] && typeof modelsMap[alias] === "object" ? modelsMap[alias] : {};
    const isActive = alias === effectiveActive;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = isActive ? "model-quick-item active" : "model-quick-item";
    btn.setAttribute("role", "menuitemradio");
    btn.setAttribute("aria-checked", isActive ? "true" : "false");
    btn.setAttribute("data-model-alias", alias);
    btn.disabled = Boolean(switching);

    const main = document.createElement("div");
    main.className = "model-quick-item-main";

    const top = document.createElement("div");
    top.className = "model-quick-item-top";

    const aliasSpan = document.createElement("span");
    aliasSpan.className = "model-quick-alias";
    aliasSpan.textContent = alias;
    top.appendChild(aliasSpan);

    if (rolesMap.consolidator === alias) {
      const b = document.createElement("span");
      b.className = "model-quick-role-badge";
      b.textContent = "沉淀";
      top.appendChild(b);
    }
    if (rolesMap.watch === alias) {
      const b = document.createElement("span");
      b.className = "model-quick-role-badge role-duty";
      b.textContent = "值班";
      top.appendChild(b);
    }
    if (entry.api_key_configured === false) {
      const b = document.createElement("span");
      b.className = "model-quick-role-badge role-warn";
      b.textContent = "缺密钥";
      top.appendChild(b);
    }

    const sub = document.createElement("div");
    sub.className = "model-quick-sub";
    const modelText = String(entry.model || "").trim();
    const apiText = String(entry.api || "").trim();
    sub.textContent = apiText ? `${modelText || alias} · ${apiText}` : (modelText || alias);
    sub.title = sub.textContent;

    main.appendChild(top);
    main.appendChild(sub);
    btn.appendChild(main);

    if (isActive) {
      const chk = document.createElement("span");
      chk.className = "model-quick-check";
      chk.textContent = "✓ 当前";
      btn.appendChild(chk);
    }

    if (typeof onSelect === "function") {
      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        onSelect(alias);
      });
    }
    listEl.appendChild(btn);
  }
  return aliases.length;
}

export function setModelQuickMessage(text, kind = "") {
  if (!dom.modelQuickMsgEl) return;
  const clean = String(text || "").trim();
  dom.modelQuickMsgEl.textContent = clean;
  dom.modelQuickMsgEl.className = clean
    ? `model-quick-msg${kind ? ` ${kind}` : ""}`
    : "model-quick-msg hidden";
}

export function closeModelQuickPopover() {
  state.modelQuickOpen = false;
  if (dom.modelQuickPopoverEl) dom.modelQuickPopoverEl.classList.add("hidden");
  if (dom.modelPillBtn) dom.modelPillBtn.setAttribute("aria-expanded", "false");
  if (!state.modelQuickSwitching) setModelQuickMessage("");
}

export function renderModelQuickFromCache() {
  if (!dom.modelQuickListEl) return;
  const count = renderModelQuickMenuItems(dom.modelQuickListEl, state.cachedModelsOverview, {
    activeAlias: state.currentModelAlias,
    switching: state.modelQuickSwitching,
    onSelect: handleQuickModelSwitch,
  });
  if (dom.modelQuickHintEl) {
    dom.modelQuickHintEl.textContent = count > 0 ? `共 ${count} 个已配置` : "未配置";
  }
}

export async function loadModelQuickMenu() {
  const reqSeq = ++modelQuickRequestSeq;
  if (!state.cachedModelsOverview && dom.modelQuickListEl) {
    dom.modelQuickListEl.textContent = "";
    const loadingEl = document.createElement("div");
    loadingEl.className = "model-quick-empty";
    loadingEl.textContent = "加载已配置模型中…";
    dom.modelQuickListEl.appendChild(loadingEl);
  }
  try {
    const res = await auth_fetch("/api/models");
    const data = await res.json().catch(() => ({}));
    if (reqSeq !== modelQuickRequestSeq) return;
    if (!res.ok) {
      setModelQuickMessage(data.error || `读取模型列表失败（HTTP ${res.status}）`, "err");
      return;
    }
    state.cachedModelsOverview = data;
    if (data.active_model && data.active_model.alias) {
      state.currentModelAlias = String(data.active_model.alias);
    }
    if (state.modelQuickOpen) {
      renderModelQuickFromCache();
    }
  } catch (err) {
    if (reqSeq !== modelQuickRequestSeq) return;
    setModelQuickMessage(`读取模型列表异常：${err}`, "err");
  }
}

export async function openModelQuickPopover() {
  if (!dom.modelQuickPopoverEl) return;
  dom.themePopoverEl.classList.add("hidden");
  state.modelQuickOpen = true;
  dom.modelQuickPopoverEl.classList.remove("hidden");
  dom.modelPillBtn.setAttribute("aria-expanded", "true");
  setModelQuickMessage("");
  if (state.cachedModelsOverview) {
    renderModelQuickFromCache();
  }
  await loadModelQuickMenu();
}

export async function handleQuickModelSwitch(targetAlias) {
  if (state.modelQuickSwitching) return;
  const cleanTarget = String(targetAlias || "").trim();
  if (!cleanTarget) return;
  const savedDefault = state.cachedModelsOverview && state.cachedModelsOverview.configured
    ? String(state.cachedModelsOverview.configured.default || "")
    : "";
  if (cleanTarget === state.currentModelAlias && cleanTarget === savedDefault) {
    closeModelQuickPopover();
    return;
  }
  state.modelQuickSwitching = true;
  setModelQuickMessage(`正在热切换至 ${cleanTarget}…`);
  renderModelQuickFromCache();
  try {
    const resp = await auth_fetch("/api/models/switch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: cleanTarget }),
    });
    const out = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      setModelQuickMessage(out.error || `切换模型失败（HTTP ${resp.status}）`, "err");
      return;
    }
    if (out.status && typeof out.status === "object") {
      applyStatusSnapshot(out.status);
    } else {
      await refreshStatus();
    }
    if (out.configured && typeof out.configured === "object") {
      state.cachedModelsOverview = {
        ...(state.cachedModelsOverview || {}),
        configured: out.configured,
        active_model: (out.status && out.status.active_model) || { alias: out.default || cleanTarget },
        llm_configured: true,
      };
      state.currentModelAlias = String(out.default || out.configured.default || cleanTarget);
    }
    closeModelQuickPopover();
    showLiveToast("模型已切换", `当前默认模型：${state.currentModelLabel || state.currentModelAlias}`);
  } catch (err) {
    setModelQuickMessage(`切换模型请求异常：${err}`, "err");
  } finally {
    state.modelQuickSwitching = false;
    if (state.modelQuickOpen) {
      renderModelQuickFromCache();
    }
  }
}

export function bindModelQuickEvents() {
  if (dom.modelPillBtn) {
    dom.modelPillBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      if (state.modelQuickOpen) {
        closeModelQuickPopover();
      } else {
        openModelQuickPopover();
      }
    });
  }
}
