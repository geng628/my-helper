import { applyStatusSnapshot, auth_fetch, refreshStatus } from "./api_ui.js";
import { formatMs } from "./format.js";
import { dom, state } from "./state.js";

export function checkApiKeyInputWarning(rawKey) {
  const text = String(rawKey || "");
  if (!text) return "";
  if (/[\x00-\x1f\x7f]/.test(text)) {
    return "API Key 不能包含空格或换行，请重新粘贴纯密钥。";
  }
  const clean = text.replace(/^ +| +$/g, "");
  if (!clean) return "";
  if (/\s/.test(clean)) {
    return "API Key 不能包含空格或换行，请重新粘贴纯密钥。";
  }
  if (/^(https?|socks(?:4a?|5h?)?|wss?):\/\//i.test(clean)) {
    return "填的像是网址或代理地址，不是模型 API Key；代理地址请填在「Telegram 主动值班」里。";
  }
  if (/^\d{6,}:[A-Za-z0-9_-]{20,}$/.test(clean)) {
    return "填的像是 Telegram 机器人 Token，不是模型 API Key。";
  }
  return "";
}

export function buildModelSetupPayload(presetId, presets, { apiKey = "", model = "", baseUrl = "" } = {}) {
  const picked = (presets || []).find((p) => p.id === presetId);
  const needsKey = !picked || Boolean(picked.needs_key);
  const isCustom = presetId === "custom";
  return {
    preset: presetId,
    api_key: needsKey ? String(apiKey || "").trim() : "",
    model: String(model || "").trim(),
    base_url: isCustom ? String(baseUrl || "").trim() : "",
  };
}

export async function renderModelsTab({ onboarding = false } = {}) {
  dom.modalBody.textContent = "加载模型配置预设中…";
  try {
    const res = await auth_fetch("/api/models");
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      dom.modalBody.textContent = data.error || `读取模型预设失败（HTTP ${res.status}）`;
      return;
    }
    const presets = Array.isArray(data.presets) ? data.presets : [];
    const formatConfiguredHint = (cfgObj) => {
      if (!cfgObj) {
        return "尚未配置模型：选择厂商并粘贴 API Key，点「保存并立即生效」即可直接开始对话。";
      }
      const roles = cfgObj.roles && typeof cfgObj.roles === "object" ? cfgObj.roles : {};
      const roleNotes = [];
      if (roles.consolidator) roleNotes.push(`后台沉淀：${roles.consolidator}`);
      if (roles.watch) roleNotes.push(`值班：${roles.watch}`);
      const count = cfgObj.models && typeof cfgObj.models === "object" ? Object.keys(cfgObj.models).length : 0;
      const extra = roleNotes.length ? `（${roleNotes.join("，")}）` : "";
      return `当前已生效默认模型：${cfgObj.default}${extra}${count > 1 ? ` · 共保留 ${count} 个已配置模型` : ""}`;
    };
    const configuredText = formatConfiguredHint(data.configured);

    dom.modalBody.innerHTML = `
      <form id="modelSetupForm" class="setup-form">
        <div class="setup-hint"><span id="configuredModelHint"></span><br/>密钥仅以 0600 权限保存在本机数据卷（不上传、不回显，已由沙箱隔离）。</div>
        <label>
          选择模型厂商（模型配置）
          <select id="presetSelect" class="ak-input"></select>
        </label>
        <label id="apiKeyRow">
          API Key（粘贴即可，误填网址或代理地址会自动拦截提醒）
          <input id="apiKeyInput" type="password" class="ak-input" autocomplete="off" placeholder="例如 sk-..." />
          <div id="apiKeyWarn" class="setup-msg err hidden" style="min-height:0;"></div>
        </label>
        <details id="advancedOptions">
          <summary style="cursor:pointer;color:var(--ak-ink-muted);font-size:12px;">高级选项（一般不用填）</summary>
          <div style="display:flex;flex-direction:column;gap:10px;margin-top:10px;">
            <label>
              自定义模型名（留空使用厂商默认）
              <input id="modelNameInput" type="text" class="ak-input" placeholder="留空即可" />
            </label>
            <label id="baseUrlRow" class="hidden">
              自定义接口地址 (base_url)
              <input id="baseUrlInput" type="text" class="ak-input" placeholder="https://api.example.com/v1" />
            </label>
          </div>
        </details>
        <div id="setupMsg" class="setup-msg"></div>
        <div class="btn-row">
          <div class="btn-group">
            <button type="button" id="btnModelTest" class="ak-btn">测试连通</button>
            <button type="submit" id="btnModelSave" class="ak-btn primary">保存并立即生效</button>
          </div>
          ${onboarding ? '<button type="button" id="btnSkipOnboarding" class="ak-btn">稍后再配</button>' : ""}
        </div>
      </form>
    `;

    document.getElementById("configuredModelHint").textContent = configuredText;
    const presetSel = document.getElementById("presetSelect");
    for (const p of presets) {
      const opt = document.createElement("option");
      opt.value = String(p.id || "");
      opt.textContent = `${String(p.label || p.id || "")}（默认：${String(p.default_model || "")}）`;
      presetSel.appendChild(opt);
    }
    const customOpt = document.createElement("option");
    customOpt.value = "custom";
    customOpt.textContent = "自定义 OpenAI 兼容接口";
    presetSel.appendChild(customOpt);

    const apiKeyRow = document.getElementById("apiKeyRow");
    const apiKeyInput = document.getElementById("apiKeyInput");
    const apiKeyWarn = document.getElementById("apiKeyWarn");
    const baseUrlRow = document.getElementById("baseUrlRow");
    const advancedOptions = document.getElementById("advancedOptions");
    const setupMsg = document.getElementById("setupMsg");
    const testModelBtn = document.getElementById("btnModelTest");
    let configuredModels = (data.configured && data.configured.models) || {};

    const defaultModelId = data.configured && data.configured.default;
    if (defaultModelId && (presets.some((p) => p.id === defaultModelId) || defaultModelId === "custom")) {
      presetSel.value = defaultModelId;
    }

    const readModelPayload = () => buildModelSetupPayload(presetSel.value, presets, {
      apiKey: apiKeyInput.value,
      model: document.getElementById("modelNameInput").value,
      baseUrl: document.getElementById("baseUrlInput").value,
    });

    const syncApiKeyWarning = () => {
      const picked = presets.find((p) => p.id === presetSel.value);
      if (picked && !picked.needs_key) {
        apiKeyWarn.classList.add("hidden");
        apiKeyWarn.textContent = "";
        return "";
      }
      const warn = checkApiKeyInputWarning(apiKeyInput.value);
      apiKeyWarn.classList.toggle("hidden", !warn);
      apiKeyWarn.textContent = warn;
      return warn;
    };

    const syncVisibility = () => {
      const picked = presets.find((p) => p.id === presetSel.value);
      apiKeyRow.classList.toggle("hidden", Boolean(picked && !picked.needs_key));
      const isCustom = presetSel.value === "custom";
      baseUrlRow.classList.toggle("hidden", !isCustom);
      if (isCustom) advancedOptions.open = true;
      const savedEntry = configuredModels[presetSel.value];
      apiKeyInput.placeholder = savedEntry && savedEntry.api_key_configured
        ? "已保存（留空直接复用已存密钥，或粘贴新 Key 覆盖）"
        : "例如 sk-...";
      if (isCustom && savedEntry) {
        const baseInput = document.getElementById("baseUrlInput");
        const modelInput = document.getElementById("modelNameInput");
        if (baseInput && !baseInput.value.trim() && savedEntry.base_url) {
          baseInput.value = String(savedEntry.base_url);
        }
        if (modelInput && !modelInput.value.trim() && savedEntry.model) {
          modelInput.value = String(savedEntry.model);
        }
      }
      syncApiKeyWarning();
    };
    presetSel.addEventListener("change", syncVisibility);
    apiKeyInput.addEventListener("input", syncApiKeyWarning);
    syncVisibility();

    const skipBtn = document.getElementById("btnSkipOnboarding");
    if (skipBtn) {
      skipBtn.addEventListener("click", () => dom.modal.classList.remove("open"));
    }

    testModelBtn.addEventListener("click", async () => {
      const preWarn = syncApiKeyWarning();
      if (preWarn) {
        setupMsg.className = "setup-msg err";
        setupMsg.textContent = preWarn;
        return;
      }
      testModelBtn.disabled = true;
      setupMsg.className = "setup-msg";
      setupMsg.textContent = "正在测试模型连通性（最多 15 秒）…";
      try {
        const resp = await auth_fetch("/api/models/test", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(readModelPayload()),
        });
        const out = await resp.json().catch(() => ({}));
        if (!resp.ok || !out.ok) {
          setupMsg.className = "setup-msg err";
          setupMsg.textContent = out.error || `连通测试失败（HTTP ${resp.status}）`;
          return;
        }
        const lat = typeof out.latency_ms === "number" ? `，延迟 ${formatMs(out.latency_ms)}` : "";
        setupMsg.className = "setup-msg ok";
        setupMsg.textContent = `连接成功（${out.model || out.provider}${lat}），可以点击「保存并立即生效」！`;
      } catch (err) {
        setupMsg.className = "setup-msg err";
        setupMsg.textContent = `连通测试请求异常：${err}`;
      } finally {
        testModelBtn.disabled = false;
      }
    });

    document.getElementById("modelSetupForm").addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const preWarn = syncApiKeyWarning();
      if (preWarn) {
        setupMsg.className = "setup-msg err";
        setupMsg.textContent = preWarn;
        return;
      }
      setupMsg.className = "setup-msg";
      setupMsg.textContent = "正在生成配置并切换…";
      try {
        const resp = await auth_fetch("/api/models/setup", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(readModelPayload()),
        });
        const out = await resp.json().catch(() => ({}));
        if (!resp.ok) {
          setupMsg.className = "setup-msg err";
          setupMsg.textContent = out.error || "保存失败";
          return;
        }
        if (out.configured && out.configured.models) {
          configuredModels = out.configured.models;
          state.cachedModelsOverview = {
            ...(state.cachedModelsOverview || {}),
            presets,
            configured: out.configured,
            active_model: out.status && out.status.active_model,
            llm_configured: true,
          };
          const hintEl = document.getElementById("configuredModelHint");
          if (hintEl) hintEl.textContent = formatConfiguredHint(out.configured);
        }
        setupMsg.className = "setup-msg ok";
        setupMsg.textContent = `已保存配置并热生效（默认模型：${out.configured.default}），其余已配置模型与角色槽位已无损保留！`;
        apiKeyInput.value = "";
        syncVisibility();
        if (out.status && typeof out.status === "object") {
          applyStatusSnapshot(out.status);
        } else {
          await refreshStatus();
        }
      } catch (err) {
        setupMsg.className = "setup-msg err";
        setupMsg.textContent = `请求异常：${err}`;
      }
    });
  } catch (err) {
    dom.modalBody.textContent = `读取模型预设失败：${err}`;
  }
}
