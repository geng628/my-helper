export function escapeHtml(text) {
  return String(text)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

export function applyInlineFormatting(text) {
  let out = String(text || "");
  out = out.replace(
    /\*\*\*(?!\s)([^*\n]+?)(?<!\s)\*\*\*|\*\*((?:[^*\n]|\*(?!\*))+?)(\*\*\*(?!\*)|\*\*)/g,
    (_m, triple, dbl, close) => {
      if (triple !== undefined) return `<strong><em>${triple}</em></strong>`;
      if (close === "***") {
        const innerStars = (dbl.match(/\*/g) || []).length;
        return innerStars % 2 === 1 ? `<strong>${dbl}*</strong>` : `<strong>${dbl}</strong>*`;
      }
      return `<strong>${dbl}</strong>`;
    }
  );
  out = out.replace(/~~((?:[^~\n]|~(?!~))+?)~~/g, "<del>$1</del>");
  out = out.replace(/(?<!\*)\*(?!\s)([^*\n]+?)(?<!\s)\*(?!\*)/g, "<em>$1</em>");
  return out;
}

export function extractInlineCodeSpans(escapedLine, phPrefix) {
  const codeTokens = [];
  let out = "";
  let i = 0;
  const n = escapedLine.length;
  while (i < n) {
    if (escapedLine[i] === "`") {
      let tickEnd = i;
      while (tickEnd < n && escapedLine[tickEnd] === "`") tickEnd += 1;
      const tickLen = tickEnd - i;
      const opener = escapedLine.slice(i, tickEnd);
      let closeIdx = -1;
      let scan = tickEnd;
      while (scan < n) {
        const pos = escapedLine.indexOf(opener, scan);
        if (pos === -1) break;
        const beforeOk = pos === tickEnd || escapedLine[pos - 1] !== "`";
        const afterOk = pos + tickLen >= n || escapedLine[pos + tickLen] !== "`";
        if (beforeOk && afterOk) {
          closeIdx = pos;
          break;
        }
        scan = pos + 1;
      }
      if (closeIdx !== -1 && closeIdx > tickEnd) {
        let inner = escapedLine.slice(tickEnd, closeIdx);
        if (tickLen > 1 && inner.length >= 2 && inner.startsWith(" ") && inner.endsWith(" ") && inner.trim()) {
          inner = inner.slice(1, -1);
        }
        const idx = codeTokens.length;
        codeTokens.push(`<code>${inner}</code>`);
        out += `${phPrefix}C${idx}${phPrefix}`;
        i = closeIdx + tickLen;
        continue;
      }
      out += opener;
      i = tickEnd;
      continue;
    }
    out += escapedLine[i];
    i += 1;
  }
  return { text: out, codeTokens };
}

export function isSafeMarkdownHref(url, phPrefix) {
  if (!url || !/^https?:\/\//i.test(url)) return false;
  if (phPrefix && url.includes(phPrefix)) return false;
  if (/[\x00-\x1f\x7f\s`"<>']/.test(url)) return false;
  if (/&(?:quot|#39|lt|gt);/i.test(url)) return false;
  return url.length > 8;
}

export function extractMarkdownLinks(text, phPrefix) {
  const linkTokens = [];
  let out = "";
  let i = 0;
  const n = text.length;
  while (i < n) {
    if (text[i] === "[") {
      let labelEnd = -1;
      let bracketDepth = 1;
      for (let j = i + 1; j < n; j += 1) {
        if (text[j] === "[") bracketDepth += 1;
        else if (text[j] === "]") {
          bracketDepth -= 1;
          if (bracketDepth === 0) {
            labelEnd = j;
            break;
          }
        }
      }
      if (labelEnd !== -1 && labelEnd + 1 < n && text[labelEnd + 1] === "(") {
        const label = text.slice(i + 1, labelEnd);
        let parenDepth = 0;
        let urlEnd = -1;
        let invalidChar = false;
        for (let k = labelEnd + 2; k < n; k += 1) {
          const ch = text[k];
          if (/[\x00-\x1f\x7f\s]/.test(ch)) {
            invalidChar = true;
            break;
          }
          if (ch === "(") {
            parenDepth += 1;
          } else if (ch === ")") {
            if (parenDepth === 0) {
              urlEnd = k;
              break;
            }
            parenDepth -= 1;
          }
        }
        if (!invalidChar && urlEnd !== -1 && parenDepth === 0) {
          const url = text.slice(labelEnd + 2, urlEnd);
          if (label && isSafeMarkdownHref(url, phPrefix)) {
            const idx = linkTokens.length;
            linkTokens.push(
              `<a href="${url}" target="_blank" rel="noopener noreferrer">${applyInlineFormatting(label)}</a>`
            );
            out += `${phPrefix}L${idx}${phPrefix}`;
            i = urlEnd + 1;
            continue;
          }
        }
      }
    }
    out += text[i];
    i += 1;
  }
  return { text: out, linkTokens };
}

export function renderInlineMarkdown(escapedLine) {
  const source = String(escapedLine || "");
  let ph = "@@MKDPH";
  while (source.includes(ph)) ph += "X";
  const codeRes = extractInlineCodeSpans(source, ph);
  const linkRes = extractMarkdownLinks(codeRes.text, ph);
  let formatted = applyInlineFormatting(linkRes.text);
  for (let i = 0; i < linkRes.linkTokens.length; i += 1) {
    formatted = formatted.split(`${ph}L${i}${ph}`).join(linkRes.linkTokens[i]);
  }
  for (let i = 0; i < codeRes.codeTokens.length; i += 1) {
    formatted = formatted.split(`${ph}C${i}${ph}`).join(codeRes.codeTokens[i]);
  }
  return formatted;
}

export function splitPipeRow(line) {
  let s = String(line || "").trim();
  if (s.startsWith("|")) s = s.slice(1);
  if (s.endsWith("|") && !s.endsWith("\\|")) s = s.slice(0, -1);
  const cells = [];
  let cur = "";
  let codeTickLen = 0;
  for (let i = 0; i < s.length; i += 1) {
    const ch = s[i];
    if (ch === "`") {
      let end = i;
      while (end < s.length && s[end] === "`") end += 1;
      const runLen = end - i;
      cur += s.slice(i, end);
      if (codeTickLen === 0) codeTickLen = runLen;
      else if (codeTickLen === runLen) codeTickLen = 0;
      i = end - 1;
      continue;
    }
    if (codeTickLen === 0 && ch === "\\" && i + 1 < s.length && s[i + 1] === "|") {
      cur += "|";
      i += 1;
      continue;
    }
    if (codeTickLen === 0 && ch === "|") {
      cells.push(renderInlineMarkdown(escapeHtml(cur.trim())));
      cur = "";
      continue;
    }
    cur += ch;
  }
  cells.push(renderInlineMarkdown(escapeHtml(cur.trim())));
  return cells;
}

export function parseListItemLine(rawLine) {
  const m = String(rawLine || "").match(/^([ \t]*)(?:([-*+])|(\d+)\.)\s+(.*)$/);
  if (!m) return null;
  const indent = m[1].replace(/\t/g, "  ").length;
  const tag = m[2] ? "ul" : "ol";
  return { indent, tag, content: m[4] };
}

export function renderNestedList(lines, startIdx) {
  const html = [];
  const stack = [];
  let i = startIdx;
  while (i < lines.length) {
    const item = parseListItemLine(lines[i]);
    if (!item) break;
    if (stack.length === 0) {
      html.push(`<${item.tag}><li>${renderInlineMarkdown(escapeHtml(item.content))}`);
      stack.push({ tag: item.tag, indent: item.indent });
    } else {
      const top = stack[stack.length - 1];
      if (item.indent > top.indent) {
        html.push(`<${item.tag}><li>${renderInlineMarkdown(escapeHtml(item.content))}`);
        stack.push({ tag: item.tag, indent: item.indent });
      } else {
        while (stack.length > 1 && item.indent < stack[stack.length - 1].indent) {
          const popped = stack.pop();
          html.push(`</li></${popped.tag}>`);
        }
        const cur = stack[stack.length - 1];
        if (cur.tag !== item.tag) {
          stack.pop();
          html.push(`</li></${cur.tag}><${item.tag}><li>${renderInlineMarkdown(escapeHtml(item.content))}`);
          stack.push({ tag: item.tag, indent: item.indent });
        } else {
          html.push(`</li><li>${renderInlineMarkdown(escapeHtml(item.content))}`);
        }
      }
    }
    i += 1;
  }
  while (stack.length > 0) {
    const popped = stack.pop();
    html.push(`</li></${popped.tag}>`);
  }
  return { html: html.join(""), nextIdx: i };
}

export function renderMarkdownBlock(blockText) {
  const lines = blockText.split("\n");
  const out = [];
  let i = 0;
  const para = [];
  const flushPara = () => {
    if (para.length === 0) return;
    out.push(`<p>${para.map((l) => renderInlineMarkdown(escapeHtml(l))).join("<br/>")}</p>`);
    para.length = 0;
  };
  const sepRe = /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$/;
  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();
    if (!trimmed) {
      flushPara();
      i += 1;
      continue;
    }
    const hMatch = trimmed.match(/^(#{1,6})\s+(.+)$/);
    if (hMatch) {
      flushPara();
      const lvl = Math.min(6, hMatch[1].length + 1);
      out.push(`<h${lvl}>${renderInlineMarkdown(escapeHtml(hMatch[2]))}</h${lvl}>`);
      i += 1;
      continue;
    }
    if (/^[-*_]{3,}$/.test(trimmed)) {
      flushPara();
      out.push("<hr/>");
      i += 1;
      continue;
    }
    if (/^>\s?/.test(trimmed)) {
      flushPara();
      const quotes = [];
      while (i < lines.length && /^>\s?/.test(lines[i].trim())) {
        quotes.push(renderInlineMarkdown(escapeHtml(lines[i].trim().replace(/^>\s?/, ""))));
        i += 1;
      }
      out.push(`<blockquote>${quotes.join("<br/>")}</blockquote>`);
      continue;
    }
    if (trimmed.includes("|") && i + 1 < lines.length && sepRe.test(lines[i + 1])) {
      flushPara();
      const headers = splitPipeRow(trimmed);
      i += 2;
      const rows = [];
      while (i < lines.length && lines[i].trim().includes("|")) {
        const cells = splitPipeRow(lines[i]);
        while (cells.length < headers.length) cells.push("");
        rows.push(cells.slice(0, headers.length));
        i += 1;
      }
      const thHtml = headers.map((h) => `<th>${h}</th>`).join("");
      const bodyHtml = rows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("");
      out.push(`<div class="table-wrap"><table><thead><tr>${thHtml}</tr></thead><tbody>${bodyHtml}</tbody></table></div>`);
      continue;
    }
    if (parseListItemLine(line)) {
      flushPara();
      const listRes = renderNestedList(lines, i);
      out.push(listRes.html);
      i = listRes.nextIdx;
      continue;
    }
    para.push(line);
    i += 1;
  }
  flushPara();
  return out.join("");
}

export function renderMarkdownLite(text) {
  const norm = String(text || "").replace(/\r\n/g, "\n");
  const lines = norm.split("\n");
  const chunks = [];
  let textBuf = [];
  let inFence = false;
  let fenceLen = 0;
  let fenceLang = "code";
  let codeBuf = [];

  const flushText = () => {
    if (textBuf.length === 0) return;
    chunks.push(renderMarkdownBlock(textBuf.join("\n")));
    textBuf = [];
  };
  const flushCode = () => {
    const lang = escapeHtml(fenceLang || "code");
    const codeText = escapeHtml(codeBuf.join("\n"));
    chunks.push(
      `<div class="code-block"><div class="code-head"><span class="code-lang">${lang}</span>` +
      `<button type="button" class="code-copy-btn">复制</button></div>` +
      `<pre><code>${codeText}</code></pre></div>`
    );
    codeBuf = [];
  };

  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i];
    if (!inFence) {
      const openMatch = line.match(/^\s*(`{3,})([^`]*)$/);
      if (openMatch) {
        flushText();
        inFence = true;
        fenceLen = openMatch[1].length;
        fenceLang = (openMatch[2] || "").trim() || "code";
        codeBuf = [];
        continue;
      }
      textBuf.push(line);
    } else {
      const closeMatch = line.match(/^\s*(`{3,})\s*$/);
      if (closeMatch && closeMatch[1].length >= fenceLen) {
        flushCode();
        inFence = false;
        fenceLen = 0;
        fenceLang = "code";
        continue;
      }
      codeBuf.push(line);
    }
  }
  if (inFence) flushCode();
  flushText();
  return chunks.join("");
}
