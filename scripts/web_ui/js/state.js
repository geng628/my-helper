export const LOCAL_TURN_ECHO_WINDOW_MS = 3000;

export const dom = Object.create(null);

export function initDom(doc = typeof document !== "undefined" ? document : null) {
  dom.rootEl = doc ? doc.documentElement : null;
  dom.chatEl = doc ? doc.getElementById("chat") : null;
  dom.emptyEl = doc ? doc.getElementById("emptyState") : null;
  dom.emptyGreetingEl = doc ? doc.getElementById("emptyGreeting") : null;
  dom.inputEl = doc ? doc.getElementById("input") : null;
  dom.composerBoxEl = doc ? doc.getElementById("composerBox") : null;
  dom.fileInputEl = doc ? doc.getElementById("fileInput") : null;
  dom.uploadBtn = doc ? doc.getElementById("btnUpload") : null;
  dom.pendingAttachmentsEl = doc ? doc.getElementById("pendingAttachments") : null;
  dom.uploadStatusEl = doc ? doc.getElementById("uploadStatus") : null;
  dom.sendBtn = doc ? doc.getElementById("btnSend") : null;
  dom.stopBtn = doc ? doc.getElementById("btnStop") : null;
  dom.statusDot = doc ? doc.getElementById("statusDot") : null;
  dom.convFolioTagEl = doc ? doc.getElementById("convFolioTag") : null;
  dom.convHeadingEl = doc ? doc.getElementById("convHeading") : null;
  dom.convSubEl = doc ? doc.getElementById("convSub") : null;
  dom.modelQuickWrapEl = doc ? doc.getElementById("modelQuickWrap") : null;
  dom.modelPillBtn = doc ? doc.getElementById("btnModelQuick") : null;
  dom.modelPillLabel = doc ? doc.getElementById("modelPillLabel") : null;
  dom.modelQuickPopoverEl = doc ? doc.getElementById("modelQuickPopover") : null;
  dom.modelQuickListEl = doc ? doc.getElementById("modelQuickList") : null;
  dom.modelQuickHintEl = doc ? doc.getElementById("modelQuickHint") : null;
  dom.modelQuickMsgEl = doc ? doc.getElementById("modelQuickMsg") : null;
  dom.btnModelQuickConfig = doc ? doc.getElementById("btnModelQuickConfig") : null;
  dom.sessionListEl = doc ? doc.getElementById("sessionList") : null;
  dom.leftRailEl = doc ? doc.getElementById("leftRail") : null;
  dom.mobileMaskEl = doc ? doc.getElementById("mobileMask") : null;
  dom.btnCollapseLeft = doc ? doc.getElementById("btnCollapseLeft") : null;
  dom.btnExpandLeft = doc ? doc.getElementById("btnExpandLeft") : null;
  dom.btnTgStatus = doc ? doc.getElementById("btnTgStatus") : null;
  dom.tgStatusDot = doc ? doc.getElementById("tgStatusDot") : null;
  dom.tgStatusLabel = doc ? doc.getElementById("tgStatusLabel") : null;
  dom.logoutBtn = doc ? doc.getElementById("btnLogout") : null;
  dom.themePopoverEl = doc ? doc.getElementById("themePopover") : null;
  dom.workbenchEl = doc ? doc.getElementById("workbench") : null;
  dom.wbSplitterEl = doc ? doc.getElementById("wbSplitter") : null;
  dom.wbTabIndicatorEl = doc ? doc.getElementById("wbTabIndicator") : null;
  dom.watchDotEl = doc ? doc.getElementById("watchDot") : null;
  dom.exLibrisModalEl = doc ? doc.getElementById("exLibrisModal") : null;
  dom.sidebarExLibrisPreviewEl = doc ? doc.getElementById("sidebarExLibrisPreview") : null;
  dom.welcomeEmblemBtnEl = doc ? doc.getElementById("welcomeEmblemBtn") : null;
  dom.exLibrisLabelEl = doc ? doc.getElementById("exLibrisLabel") : null;
  dom.exLibrisFileInputEl = doc ? doc.getElementById("exLibrisFileInput") : null;
  dom.exLibrisMsgEl = doc ? doc.getElementById("exLibrisMsg") : null;
  dom.modal = doc ? doc.getElementById("modal") : null;
  dom.modalTitle = doc ? doc.getElementById("modalTitle") : null;
  dom.modalTabs = doc ? doc.getElementById("modalTabs") : null;
  dom.modalBody = doc ? doc.getElementById("modalBody") : null;
  dom.loginOverlay = doc ? doc.getElementById("loginOverlay") : null;
  dom.loginForm = doc ? doc.getElementById("loginForm") : null;
  dom.loginTokenInput = doc ? doc.getElementById("loginTokenInput") : null;
  dom.loginMsg = doc ? doc.getElementById("loginMsg") : null;
  dom.scrollBottomBtn = doc ? doc.getElementById("btnScrollBottom") : null;
  dom.toastStackEl = doc ? doc.getElementById("toastStack") : null;
  return dom;
}

const _memLocalStorage = Object.create(null);
const _memSessionStorage = Object.create(null);

export function safeLocalGet(key, fallback = null) {
  try {
    const val = localStorage.getItem(key);
    if (val !== null) return val;
  } catch (_) {}
  return Object.prototype.hasOwnProperty.call(_memLocalStorage, key) ? _memLocalStorage[key] : fallback;
}

export function safeLocalSet(key, val) {
  const strVal = String(val);
  _memLocalStorage[key] = strVal;
  try {
    localStorage.setItem(key, strVal);
  } catch (_) {}
}

export function safeLocalRemove(key) {
  delete _memLocalStorage[key];
  try {
    localStorage.removeItem(key);
  } catch (_) {}
}

export function safeSessionGet(key, fallback = "") {
  try {
    const val = sessionStorage.getItem(key);
    if (val !== null) return val;
  } catch (_) {}
  return Object.prototype.hasOwnProperty.call(_memSessionStorage, key) ? _memSessionStorage[key] : fallback;
}

export function safeSessionSet(key, val) {
  const strVal = String(val);
  _memSessionStorage[key] = strVal;
  try {
    sessionStorage.setItem(key, strVal);
  } catch (_) {}
}

export function safeSessionRemove(key) {
  delete _memSessionStorage[key];
  try {
    sessionStorage.removeItem(key);
  } catch (_) {}
}

export function readStoredBearerToken() {
  if (typeof safeSessionGet === "function") {
    return safeSessionGet("my_helper_web_token", "") || "";
  }
  try {
    return sessionStorage.getItem("my_helper_web_token") || "";
  } catch (_) {
    return "";
  }
}

export function clearStoredBearerToken() {
  if (typeof safeSessionRemove === "function") {
    safeSessionRemove("my_helper_web_token");
    return;
  }
  try {
    sessionStorage.removeItem("my_helper_web_token");
  } catch (_) {}
}

export const state = {
  chatId: "web",
  busy: false,
  pendingAttachments: [],
  activeAbortController: null,
  activeStreamChatId: null,
  loadedMessageIds: new Set(),
  lastRenderedMessageId: 0,
  activeStreamSawAppendEcho: false,
  lastCompletedLocalTurn: { chatId: "", messageId: 0, atMs: 0, awaitingEcho: false },
  pendingBusyHistorySync: { chatId: "", forceRerender: false },
  chatAutoScrollPinned: true,
  desktopLeftCollapsed: false,
  mobileLeftOpen: false,
  wbOpen: false,
  wbActiveTab: "watch",
  wbWidth: 344,
  currentModelLabel: "",
  currentModelAlias: "",
  modelQuickOpen: false,
  modelQuickSwitching: false,
  cachedModelsOverview: null,
  usageRangeDays: 0,
  watchInstructionsDirty: false,
};
