import { auth_fetch, refreshStatus, updateTelegramRailStatus } from "./api_ui.js";
import { closeModelQuickPopover } from "./model_quick.js";
import { renderModelsTab } from "./settings_models.js";
import { dom, state } from "./state.js";
import { loadWorkbenchWatch } from "./workbench_watch.js";

let activeSettingsTab = "models";

export function renderTelegramBadgeInto(container, tg) {
  container.textContent = "";
  const pill = document.createElement("span");
  if (!tg || !tg.available) {
    pill.className = "ak-pill";
    pill.textContent = "未启用主动运行时（启动加 --enable-proactive）";
  } else if (tg.state === "running") {
    pill.className = "ak-pill ok";
    pill.textContent = tg.bot_username ? `运行中 @${tg.bot_username}` : "运行中";
  } else if (tg.state === "starting") {
    pill.className = "ak-pill warn";
    pill.textContent = "连接中…";
  } else if (tg.state === "error") {
    pill.className = "ak-pill err";
    pill.textContent = `异常：${String(tg.last_error || "连接失败")}`;
  } else if (tg.state === "disabled") {
    pill.className = "ak-pill";
    pill.textContent = "已停用";
  } else {
    pill.className = "ak-pill warn";
    pill.textContent = "未配置";
  }
  container.appendChild(pill);
}

export async function renderTelegramTab() {
  dom.modalBody.textContent = "加载 Telegram 主动值班状态中…";
  try {
    const res = await auth_fetch("/api/telegram");
    const tg = await res.json().catch(() => ({}));
    if (!res.ok) {
      dom.modalBody.textContent = tg.error || `读取 Telegram 配置失败（HTTP ${res.status}）`;
      return;
    }
    updateTelegramRailStatus(tg);
    const cfg = tg.config_redacted || {};
    const tokenSaved = Boolean(cfg.token_configured);
    const tokenPlaceholder = tokenSaved
      ? "已保存（留空保持原 Bot Token 不变）"
      : "可选：仅绑定手机 Telegram 时填写 @BotFather Token";
    const enabledChecked = cfg.enabled !== undefined ? Boolean(cfg.enabled) : tokenSaved;
    const watchInterval = cfg.watch_interval !== undefined ? cfg.watch_interval : (tg.watch_interval ?? 600);
    const dailyReview = cfg.daily_review_time !== undefined ? cfg.daily_review_time : (tg.daily_review_time ?? "21:30");
    const watchMaxWakes = cfg.watch_max_wakes !== undefined ? cfg.watch_max_wakes : 5;
    const enableWatchProbes = Boolean(cfg.enable_watch_probes);

    dom.modalBody.innerHTML = `
      <form id="telegramSetupForm" class="setup-form">
        <div class="btn-row">
          <span class="setup-hint">纯网页用户可直接修改下方值班参数并保存热生效；如需手机推送再填写 Telegram 凭据（0600 落盘，全链路脱敏）。</span>
          <span id="tgStatusBadge"></span>
        </div>
        <label>
          Bot Token（可选，绑定 Telegram 主动值班时填写）
          <input id="tgTokenInput" type="password" class="ak-input" autocomplete="off" />
        </label>
        <label>
          唯一授权 chat_id
          <div class="input-with-btn">
            <input id="tgChatIdInput" type="text" class="ak-input" placeholder="点右侧按钮自动获取，或手填纯数字" />
            <button type="button" id="btnTgDetectChatId" class="ak-btn">自动获取 Chat ID</button>
          </div>
        </label>
        <label>
          HTTP 代理（可选，国内连 Telegram 填本机代理）
          <input id="tgProxyInput" type="text" class="ak-input" placeholder="http://host.docker.internal:7890" />
        </label>
        <div class="setup-hint">
          先在 Telegram 打开你自己的机器人点 <code>Start</code> 并随便发一句 <code>hi</code>，再点「自动获取 Chat ID」即可一键填入（直接走官方 <code>getUpdates</code>，无需第三方查询机器人）。容器内经宿主机代理访问可填 <code>http://host.docker.internal:7890</code>。
        </div>
        <div class="form-grid">
          <label>
            值班巡检间隔（秒，0 为关闭）
            <input id="tgWatchIntervalInput" type="number" min="0" step="any" class="ak-input" />
          </label>
          <label>
            每日晚间复盘（HH:MM，留空关闭）
            <input id="tgDailyReviewInput" type="text" class="ak-input" placeholder="21:30" />
          </label>
        </div>
        <div class="form-grid">
          <label>
            每日主动唤醒上限（次）
            <input id="tgWatchMaxWakesInput" type="number" min="0" step="1" class="ak-input" />
          </label>
          <label class="inline-check" style="align-self:end;padding-bottom:8px;">
            <input id="tgEnableProbesInput" type="checkbox" />
            <span>启用自定义脚本探针</span>
          </label>
        </div>
        <label class="inline-check">
          <input id="tgEnabledInput" type="checkbox" />
          <span>启用 Telegram 轮询与双向通道（未勾选时仍支持纯网页主动值班）</span>
        </label>
        <div id="tgMsg" class="setup-msg"></div>
        <div class="btn-row">
          <div class="btn-group">
            <button type="button" id="btnTgTest" class="ak-btn">测试连接</button>
            <button type="submit" id="btnTgSave" class="ak-btn primary">保存并立即生效</button>
          </div>
        </div>
      </form>
    `;

    const tgMsg = document.getElementById("tgMsg");
    const tgBadge = document.getElementById("tgStatusBadge");
    const tgTokenInput = document.getElementById("tgTokenInput");
    const tgChatIdInput = document.getElementById("tgChatIdInput");
    const tgProxyInput = document.getElementById("tgProxyInput");
    const tgWatchIntervalInput = document.getElementById("tgWatchIntervalInput");
    const tgDailyReviewInput = document.getElementById("tgDailyReviewInput");
    const tgWatchMaxWakesInput = document.getElementById("tgWatchMaxWakesInput");
    const tgEnableProbesInput = document.getElementById("tgEnableProbesInput");
    const tgEnabledInput = document.getElementById("tgEnabledInput");
    const detectChatIdBtn = document.getElementById("btnTgDetectChatId");
    const tgTestBtn = document.getElementById("btnTgTest");
    const tgSaveBtn = document.getElementById("btnTgSave");

    renderTelegramBadgeInto(tgBadge, tg);
    tgTokenInput.placeholder = tokenPlaceholder;
    tgChatIdInput.value = String(cfg.allowed_chat_id || tg.allowed_chat_id || "");
    tgProxyInput.value = String(cfg.proxy_url || "");
    tgWatchIntervalInput.value = String(watchInterval);
    tgDailyReviewInput.value = String(dailyReview);
    tgWatchMaxWakesInput.value = String(watchMaxWakes);
    tgEnableProbesInput.checked = enableWatchProbes;
    tgEnabledInput.checked = enabledChecked;

    if (!tg.available) {
      detectChatIdBtn.disabled = true;
      tgTestBtn.disabled = true;
      tgSaveBtn.disabled = true;
    }

    let proxyConfigured = Boolean(cfg.proxy_configured);
    let proxyDirty = false;
    tgProxyInput.addEventListener("input", () => {
      proxyDirty = true;
    });

    detectChatIdBtn.addEventListener("click", async () => {
      detectChatIdBtn.disabled = true;
      tgMsg.className = "setup-msg";
      tgMsg.textContent = "正在通过 Telegram 官方接口自动获取 Chat ID…";
      const detectPayload = {
        bot_token: tgTokenInput.value.trim(),
      };
      if (proxyDirty || !proxyConfigured) {
        detectPayload.proxy_url = tgProxyInput.value.trim();
      }
      try {
        const resp = await auth_fetch("/api/telegram/detect-chat-id", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(detectPayload),
        });
        const out = await resp.json().catch(() => ({}));
        if (!resp.ok || !out.ok) {
          tgMsg.className = "setup-msg err";
          tgMsg.textContent = out.error || `自动获取失败（HTTP ${resp.status}）`;
          return;
        }
        const detectedId = String(out.chat_id || "");
        if (detectedId) {
          tgChatIdInput.value = detectedId;
        }
        const whoParts = [];
        if (out.chat_name) whoParts.push(String(out.chat_name));
        if (out.username && String(out.chat_name || "") !== `@${out.username}`) {
          whoParts.push(`@${out.username}`);
        }
        const whoLabel = whoParts.length > 0 ? `（${whoParts.join(" / ")}）` : "";
        tgMsg.className = "setup-msg ok";
        tgMsg.textContent = `已自动识别并填入 Chat ID：${detectedId}${whoLabel}，可点击「测试连接」或「保存并启动」！`;
      } catch (err) {
        tgMsg.className = "setup-msg err";
        tgMsg.textContent = `自动获取请求异常：${err}`;
      } finally {
        detectChatIdBtn.disabled = false;
      }
    });

    tgTestBtn.addEventListener("click", async () => {
      tgMsg.className = "setup-msg";
      tgMsg.textContent = "正在测试 Telegram 连接…";
      const chatIdVal = tgChatIdInput.value.trim();
      const testPayload = {
        bot_token: tgTokenInput.value.trim(),
        allowed_chat_id: chatIdVal,
        send_test_message: Boolean(chatIdVal),
      };
      if (proxyDirty || !proxyConfigured) {
        testPayload.proxy_url = tgProxyInput.value.trim();
      }
      try {
        const resp = await auth_fetch("/api/telegram/test", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(testPayload),
        });
        const out = await resp.json().catch(() => ({}));
        if (!resp.ok || !out.ok) {
          tgMsg.className = "setup-msg err";
          tgMsg.textContent = out.error || `连接失败（HTTP ${resp.status}）`;
          return;
        }
        tgMsg.className = "setup-msg ok";
        const sentHint = out.test_message_sent ? "，已发送测试消息到你的 Telegram" : "";
        tgMsg.textContent = `连接成功：@${out.bot_username || out.bot_id}${sentHint}！`;
      } catch (err) {
        tgMsg.className = "setup-msg err";
        tgMsg.textContent = `测试请求异常：${err}`;
      }
    });

    document.getElementById("telegramSetupForm").addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const rawWatch = tgWatchIntervalInput.value.trim();
      if (!rawWatch) {
        tgMsg.className = "setup-msg err";
        tgMsg.textContent = "值班巡检间隔不能为空（如需关闭巡检请显式填写 0）。";
        return;
      }
      const watchVal = Number(rawWatch);
      if (!Number.isFinite(watchVal) || watchVal < 0) {
        tgMsg.className = "setup-msg err";
        tgMsg.textContent = "值班巡检间隔必须是非负数字。";
        return;
      }
      const rawMaxWakes = tgWatchMaxWakesInput.value.trim();
      const maxWakesVal = Number(rawMaxWakes);
      if (!rawMaxWakes || !Number.isInteger(maxWakesVal) || maxWakesVal < 0) {
        tgMsg.className = "setup-msg err";
        tgMsg.textContent = "每日主动唤醒上限必须是非负整数。";
        return;
      }
      tgMsg.className = "setup-msg";
      tgMsg.textContent = "正在保存并热应用配置…";
      const setupPayload = {
        bot_token: tgTokenInput.value.trim(),
        allowed_chat_id: tgChatIdInput.value.trim(),
        enabled: tgEnabledInput.checked,
        watch_interval: watchVal,
        daily_review_time: tgDailyReviewInput.value.trim(),
        watch_max_wakes: maxWakesVal,
        enable_watch_probes: Boolean(tgEnableProbesInput.checked),
      };
      if (proxyDirty || !proxyConfigured) {
        setupPayload.proxy_url = tgProxyInput.value.trim();
      }
      try {
        const resp = await auth_fetch("/api/telegram/setup", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(setupPayload),
        });
        const out = await resp.json().catch(() => ({}));
        if (!resp.ok) {
          tgMsg.className = "setup-msg err";
          tgMsg.textContent = out.error || `保存失败（HTTP ${resp.status}）`;
          return;
        }
        const nextTg = out.telegram || {};
        const nextCfg = nextTg.config_redacted || {};
        proxyConfigured = Boolean(nextCfg.proxy_configured);
        proxyDirty = false;
        tgProxyInput.value = nextCfg.proxy_url || "";
        renderTelegramBadgeInto(tgBadge, nextTg);
        updateTelegramRailStatus(nextTg);
        tgTokenInput.value = "";
        tgTokenInput.placeholder = nextCfg.token_configured
          ? "已保存（留空保持原 Bot Token 不变）"
          : "可选：仅绑定手机 Telegram 时填写 @BotFather Token";
        const wm = out.watchman && typeof out.watchman === "object" ? out.watchman : null;
        const wmSummary = wm
          ? (wm.running
              ? `值班巡检已热生效（每 ${wm.watch_interval}s，复盘 ${wm.daily_review_time || "关闭"}）`
              : `值班巡检已热停止（复盘 ${wm.daily_review_time || "关闭"}）`)
          : "";
        if (nextTg.state === "error") {
          tgMsg.className = "setup-msg err";
          tgMsg.textContent = `配置已保存，但启动失败：${nextTg.last_error || "未知错误"}${wmSummary ? `；${wmSummary}` : ""}`;
        } else if (nextTg.state === "running") {
          tgMsg.className = "setup-msg ok";
          tgMsg.textContent = `配置已保存并热启动成功（@${nextTg.bot_username || "bot"}）${wmSummary ? `，${wmSummary}` : ""}！`;
        } else if (nextTg.state === "starting") {
          tgMsg.className = "setup-msg ok";
          tgMsg.textContent = `配置已保存，正在后台连接 Telegram${wmSummary ? `；${wmSummary}` : ""}…`;
        } else if (nextTg.state === "not_configured") {
          tgMsg.className = "setup-msg ok";
          tgMsg.textContent = `值班参数已保存${wmSummary ? `：${wmSummary}` : ""}（当前为纯网页模式，未启用 Telegram）。`;
        } else {
          tgMsg.className = "setup-msg ok";
          tgMsg.textContent = `配置已保存，Telegram 已停用${wmSummary ? `；${wmSummary}` : ""}。`;
        }
        await refreshStatus();
        if (state.wbOpen && state.wbActiveTab === "watch") {
          await loadWorkbenchWatch();
        }
      } catch (err) {
        tgMsg.className = "setup-msg err";
        tgMsg.textContent = `保存请求异常：${err}`;
      }
    });
  } catch (err) {
    dom.modalBody.textContent = `读取 Telegram 状态失败：${err}`;
  }
}

export function syncActiveTabButtons(tabName) {
  activeSettingsTab = tabName === "telegram" ? "telegram" : "models";
  for (const btn of dom.modalTabs.querySelectorAll(".tab-btn")) {
    btn.classList.toggle("active", btn.getAttribute("data-tab") === activeSettingsTab);
  }
}

export async function openSettingsModal(tabName = "models", { onboarding = false } = {}) {
  dom.modalTitle.textContent = onboarding
    ? "欢迎使用：只需填一个模型 API Key 即可开聊"
    : "主动值班与设置";
  syncActiveTabButtons(tabName);
  dom.modal.classList.add("open");
  if (activeSettingsTab === "telegram") {
    await renderTelegramTab();
  } else {
    await renderModelsTab({ onboarding });
  }
}

export function bindSettingsEvents() {
  if (dom.modalTabs) {
    for (const tabBtn of dom.modalTabs.querySelectorAll(".tab-btn")) {
      tabBtn.addEventListener("click", () => {
        const nextTab = tabBtn.getAttribute("data-tab") || "models";
        openSettingsModal(nextTab, { onboarding: false });
      });
    }
  }
  const btnSettings = document.getElementById("btnSettings");
  if (btnSettings) {
    btnSettings.addEventListener("click", () => {
      closeModelQuickPopover();
      openSettingsModal("models", { onboarding: false });
    });
  }
  if (dom.btnModelQuickConfig) {
    dom.btnModelQuickConfig.addEventListener("click", (ev) => {
      ev.stopPropagation();
      closeModelQuickPopover();
      openSettingsModal("models", { onboarding: false });
    });
  }
  if (dom.btnTgStatus) {
    dom.btnTgStatus.addEventListener("click", () => {
      closeModelQuickPopover();
      openSettingsModal("telegram", { onboarding: false });
    });
  }
  const btnCloseModal = document.getElementById("btnCloseModal");
  if (btnCloseModal && dom.modal) {
    btnCloseModal.addEventListener("click", () => dom.modal.classList.remove("open"));
  }
  if (dom.modal) {
    dom.modal.addEventListener("click", (ev) => {
      if (ev.target === dom.modal) dom.modal.classList.remove("open");
    });
  }
}
