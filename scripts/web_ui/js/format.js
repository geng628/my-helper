export function formatCacheLine(cache) {
  if (!cache || !cache.llm_calls) return "";
  const parts = [];
  if (cache.prompt_tokens > 0 && cache.server_cache_hit_rate != null) {
    parts.push(`服务端缓存 ${cache.cached_tokens}/${cache.prompt_tokens} (${(cache.server_cache_hit_rate * 100).toFixed(1)}%)`);
  }
  if (cache.mean_prefix_reuse_rate != null) {
    parts.push(`前缀复用 ${(cache.mean_prefix_reuse_rate * 100).toFixed(1)}%`);
  }
  parts.push(`调用 ${cache.llm_calls} 次`);
  return parts.join(" · ");
}

export function formatMs(ms) {
  if (typeof ms !== "number" || !Number.isFinite(ms)) return "";
  return ms < 1000 ? `${ms.toFixed(0)}ms` : `${(ms / 1000).toFixed(2)}s`;
}

export function formatTelemetryLine(telemetry) {
  const t = telemetry && telemetry.telemetry && telemetry.telemetry.last_turn;
  if (!t || typeof t.total_ms !== "number") return "";
  const parts = [`总计 ${formatMs(t.total_ms)}`];
  if (typeof t.ttft_ms === "number") parts.push(`首字 ${formatMs(t.ttft_ms)}`);
  if (typeof t.llm_ms === "number") parts.push(`模型 ${formatMs(t.llm_ms)}`);
  if (t.tool_calls > 0 && typeof t.tool_ms === "number") parts.push(`工具 ${formatMs(t.tool_ms)}`);
  return parts.join(" · ");
}

export function formatFileSize(bytes) {
  if (typeof bytes !== "number" || !Number.isFinite(bytes) || bytes < 0) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MiB`;
}

export function formatCompactTokens(count) {
  if (typeof count !== "number" || !Number.isFinite(count) || count <= 0) return "0";
  if (count < 1000) return String(Math.round(count));
  if (count < 1000000) return `${(count / 1000).toFixed(1)}k`;
  return `${(count / 1000000).toFixed(2)}M`;
}

export function formatPercent(rate) {
  if (typeof rate !== "number" || !Number.isFinite(rate)) return "N/A";
  return `${(rate * 100).toFixed(1)}%`;
}

export function formatTraceTime(isoStr) {
  const raw = String(isoStr || "").trim();
  if (!raw) return "—";
  const ts = Date.parse(raw);
  if (Number.isFinite(ts)) {
    const dt = new Date(ts);
    const p2 = (n) => String(n).padStart(2, "0");
    return `${p2(dt.getMonth() + 1)}-${p2(dt.getDate())} ${p2(dt.getHours())}:${p2(dt.getMinutes())}`;
  }
  return raw.slice(5, 16).replace("T", " ") || "—";
}

export function normalizeWorkbenchTab(rawTab) {
  if (rawTab === "memory" || rawTab === "usage") return rawTab;
  return "watch";
}

export function normalizeUsageDays(rawDays) {
  const n = Number(rawDays);
  return (n === 1 || n === 7 || n === 0) ? n : 0;
}

export function traceToMessageExtra(trace) {
  if (!trace || typeof trace !== "object") return {};
  const extra = {};
  if (Array.isArray(trace.tool_calls) && trace.tool_calls.length > 0) {
    extra.toolCalls = trace.tool_calls;
  }
  if (Array.isArray(trace.files) && trace.files.length > 0) {
    extra.files = trace.files;
  }
  if (typeof trace.tool_calls_count === "number" && trace.tool_calls_count > 0) {
    extra.toolCallsCount = trace.tool_calls_count;
  }
  if (typeof trace.model === "string" && trace.model.trim()) {
    extra.model = trace.model.trim();
  }
  if (typeof trace.llm_calls === "number" && trace.llm_calls > 0) {
    extra.cache = {
      llm_calls: trace.llm_calls,
      prompt_tokens: Number(trace.prompt_tokens || 0),
      cached_tokens: Number(trace.cached_tokens || 0),
      completion_tokens: Number(trace.completion_tokens || 0),
      server_cache_hit_rate: trace.cache_hit_rate != null ? trace.cache_hit_rate : null,
      mean_prefix_reuse_rate: trace.prefix_reuse_rate != null ? trace.prefix_reuse_rate : null,
    };
  }
  if (typeof trace.total_ms === "number" && Number.isFinite(trace.total_ms)) {
    extra.telemetry = {
      telemetry: {
        last_turn: {
          total_ms: trace.total_ms,
          ttft_ms: typeof trace.ttft_ms === "number" && Number.isFinite(trace.ttft_ms) ? trace.ttft_ms : null,
          llm_ms: typeof trace.llm_ms === "number" && Number.isFinite(trace.llm_ms) ? trace.llm_ms : null,
          tool_ms: typeof trace.tool_ms === "number" && Number.isFinite(trace.tool_ms) ? trace.tool_ms : null,
          tool_calls: Number(trace.tool_calls_count || (Array.isArray(trace.tool_calls) ? trace.tool_calls.length : 0)),
        },
      },
    };
  }
  return extra;
}

export function parseSseEventBlock(block) {
  let eventName = "";
  const dataLines = [];
  for (const rawLine of String(block || "").split("\n")) {
    const line = rawLine.replace(/\r$/, "");
    if (!line || line.startsWith(":")) continue;
    if (line.startsWith("event:")) {
      eventName = line.slice(6).trim();
    } else if (line.startsWith("data:")) {
      let val = line.slice(5);
      if (val.startsWith(" ")) val = val.slice(1);
      dataLines.push(val);
    }
  }
  return { event: eventName, data: dataLines.join("\n") };
}

export function isFileDragEvent(ev) {
  const dt = ev && ev.dataTransfer;
  if (!dt) return false;
  const types = Array.from(dt.types || []);
  return types.includes("Files");
}

export const VALID_THEMES = [
  "paper-light",
  "paper-dark",
  "ochre-light",
  "ochre-dark",
  "moss-light",
  "moss-dark",
];

export function resolveInitialTheme(savedTheme, prefersDark) {
  const clean = String(savedTheme || "").trim();
  if (VALID_THEMES.includes(clean)) return clean;
  return prefersDark ? "paper-dark" : "paper-light";
}

export function resolveInitialReadingFont(savedFont) {
  return String(savedFont || "").trim() === "serif" ? "serif" : "sans";
}

export function clampWorkbenchWidth(rawWidth) {
  const n = Number(rawWidth);
  if (!Number.isFinite(n)) return 344;
  return Math.min(540, Math.max(260, Math.round(n)));
}

export function formatGreeting(now = new Date()) {
  const hour = now.getHours();
  if (hour < 6) return "夜深了，今日卷宗已备妥";
  if (hour < 11) return "早安，今日卷宗已备妥";
  if (hour < 14) return "午间安好，今日卷宗已备妥";
  if (hour < 18) return "午后安好，今日卷宗已备妥";
  return "晚间安好，今日卷宗已备妥";
}

export function groupSessionsByDate(sessions, now = new Date()) {
  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const dayMs = 24 * 60 * 60 * 1000;
  const buckets = [
    { label: "今天", items: [] },
    { label: "昨天", items: [] },
    { label: "7 天内", items: [] },
    { label: "更早", items: [] },
  ];
  for (const s of sessions || []) {
    if (!s || !s.chat_id) continue;
    const ts = Date.parse(String(s.updated_at || ""));
    if (!Number.isFinite(ts)) {
      buckets[3].items.push(s);
      continue;
    }
    const dt = new Date(ts);
    const startOfItem = new Date(dt.getFullYear(), dt.getMonth(), dt.getDate()).getTime();
    const diffDays = Math.floor((startOfToday - startOfItem) / dayMs);
    if (diffDays <= 0) buckets[0].items.push(s);
    else if (diffDays === 1) buckets[1].items.push(s);
    else if (diffDays < 7) buckets[2].items.push(s);
    else buckets[3].items.push(s);
  }
  return buckets.filter((b) => b.items.length > 0);
}

export function parseMemorySections(overviewText) {
  const raw = String(overviewText || "").trim();
  if (!raw) return [];
  const sections = [];
  const lines = raw.split("\n");
  let current = null;
  for (const line of lines) {
    const headerMatch = line.match(/^【([^】]+)】\s*$/);
    if (headerMatch) {
      if (current) sections.push({ title: current.title, body: current.lines.join("\n").trim() });
      current = { title: headerMatch[1].trim(), lines: [] };
    } else if (current) {
      current.lines.push(line);
    } else {
      current = { title: "长期记忆", lines: [line] };
    }
  }
  if (current) sections.push({ title: current.title, body: current.lines.join("\n").trim() });
  return sections.filter((s) => s.title || s.body);
}

export function parseInboundAttachmentMessage(rawContent) {
  const text = String(rawContent || "");
  if (!text.startsWith("【用户本轮附带以下工作区文件】")) {
    return { attachments: [], body: text };
  }
  const sepIdx = text.indexOf("\n\n");
  const headerBlock = sepIdx === -1 ? text : text.slice(0, sepIdx);
  const body = sepIdx === -1 ? "" : text.slice(sepIdx + 2);
  const attachments = [];
  for (const line of headerBlock.split("\n")) {
    const m = line.match(/^- (图片|文件)：.*（文件名：([^，）]+)(?:，类型：[^，）]+)?(?:，大小：([^）]+))?）/);
    if (m) {
      attachments.push({ kind: m[1], filename: m[2].trim(), size: (m[3] || "").trim() });
    }
  }
  return { attachments, body };
}

export function createLinearSvgIcon(kind, size = 18) {
  const SVG_NS = "http://www.w3.org/2000/svg";
  const makeSvgNode = (tag, attrs = {}) => {
    const el = typeof document.createElementNS === "function"
      ? document.createElementNS(SVG_NS, tag)
      : document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      el.setAttribute(k, String(v));
    }
    return el;
  };
  const isSeal = kind === "astrolabe" || kind === "hourglass" || kind === "quill";
  const svg = makeSvgNode("svg", {
    width: size,
    height: size,
    viewBox: isSeal ? "0 0 48 48" : "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    "stroke-width": isSeal ? "1.5" : "1.6",
    "stroke-linecap": "round",
    "stroke-linejoin": "round",
    "aria-hidden": "true",
  });
  if (kind === "image") {
    svg.appendChild(makeSvgNode("rect", { x: "3.5", y: "4.5", width: "17", height: "15", rx: "2" }));
    svg.appendChild(makeSvgNode("circle", { cx: "9", cy: "9.5", r: "1.5" }));
    svg.appendChild(makeSvgNode("path", { d: "m20.5 15.5-4.5-4.5-6.5 6.5" }));
    svg.appendChild(makeSvgNode("path", { d: "m12 15-2.5-2.5-5 5" }));
  } else if (kind === "download") {
    svg.appendChild(makeSvgNode("path", { d: "M12 4.5v11" }));
    svg.appendChild(makeSvgNode("path", { d: "m7.5 11.5 4.5 4.5 4.5-4.5" }));
    svg.appendChild(makeSvgNode("path", { d: "M4.5 19.5h15" }));
  } else if (kind === "astrolabe") {
    svg.appendChild(makeSvgNode("circle", { cx: "24", cy: "24", r: "18" }));
    svg.appendChild(makeSvgNode("circle", { cx: "24", cy: "24", r: "11.5", stroke: "var(--ak-bronze)" }));
    svg.appendChild(makeSvgNode("ellipse", { cx: "24", cy: "24", rx: "19.5", ry: "7.2", transform: "rotate(-28 24 24)", stroke: "var(--ak-bronze)" }));
    svg.appendChild(makeSvgNode("line", { x1: "24", y1: "24", x2: "24", y2: "14" }));
    svg.appendChild(makeSvgNode("line", { x1: "24", y1: "24", x2: "31", y2: "20" }));
    svg.appendChild(makeSvgNode("circle", { cx: "24", cy: "24", r: "2", fill: "currentColor", stroke: "none" }));
  } else if (kind === "hourglass") {
    svg.appendChild(makeSvgNode("circle", { cx: "24", cy: "24", r: "18", stroke: "var(--ak-bronze)" }));
    svg.appendChild(makeSvgNode("path", { d: "M16 12h16M16 36h16" }));
    svg.appendChild(makeSvgNode("path", { d: "M18 12v4.5c0 3.2 6 5.5 6 7.5s-6 4.3-6 7.5V36" }));
    svg.appendChild(makeSvgNode("path", { d: "M30 12v4.5c0 3.2-6 5.5-6 7.5s6 4.3 6 7.5V36" }));
    svg.appendChild(makeSvgNode("line", { x1: "21", y1: "33", x2: "27", y2: "33", stroke: "var(--ak-bronze)" }));
  } else if (kind === "quill") {
    svg.appendChild(makeSvgNode("circle", { cx: "24", cy: "24", r: "18", stroke: "var(--ak-bronze)" }));
    svg.appendChild(makeSvgNode("path", { d: "M32 13c-6.5 1-12 6-14.5 13.5L15 34l7.5-2.5C30 29 34 22.5 32 13z" }));
    svg.appendChild(makeSvgNode("path", { d: "M15 34 27 22" }));
    svg.appendChild(makeSvgNode("path", { d: "M14 36.5h20", stroke: "var(--ak-bronze)" }));
  } else {
    svg.appendChild(makeSvgNode("path", { d: "M14 3.5H7.5A1.5 1.5 0 0 0 6 5v14a1.5 1.5 0 0 0 1.5 1.5h9A1.5 1.5 0 0 0 18 19V7.5z" }));
    svg.appendChild(makeSvgNode("path", { d: "M14 3.5V7.5h4" }));
    svg.appendChild(makeSvgNode("path", { d: "M9.5 12h5" }));
    svg.appendChild(makeSvgNode("path", { d: "M9.5 15.5h3.5" }));
  }
  return svg;
}

export function extractTicketFromHash(hashStr) {
  const clean = String(hashStr || "").replace(/^#/, "");
  if (!clean) return "";
  const params = new URLSearchParams(clean);
  return (params.get("t") || "").trim();
}

export function extractTicketFromInput(rawInput) {
  const text = String(rawInput || "").trim();
  const idx = text.indexOf("#");
  if (idx === -1) return "";
  return extractTicketFromHash(text.slice(idx));
}
