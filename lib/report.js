// Report export: numbers the Markdown report headings, adds a table of contents, and
// converts the Markdown to standalone HTML, PDF or Word (DOCX).

// ---- Headings and contents ----
// URL-safe anchor id from heading text.
export function slugify(text) {
  return text
    .toLowerCase()
    .replace(/[`*_~()[\]{}:;'"!?.,/\\|]+/g, "")
    .replace(/&/g, " and ")
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");
}

// Numbers level 2-6 headings (1, 1.1, ...) outside code blocks and returns the headings with unique anchors.
export function numberHeadings(md) {
  const counters = [0, 0, 0, 0, 0];
  const headings = [];
  const seen = new Map();
  let inFence = false;
  const out = md.split("\n").map((line) => {
    if (/^\s*```/.test(line)) { inFence = !inFence; return line; }
    if (inFence) return line;
    const m = line.match(/^(#{2,6})\s+(.*)$/);
    if (!m) return line;
    const level = m[1].length;
    const idx = level - 2;
    counters[idx] += 1;
    for (let i = idx + 1; i < counters.length; i++) counters[i] = 0;
    const number = counters.slice(0, idx + 1).filter((v) => v > 0).join(".");
    const text = m[2].trim().replace(/^\d+(?:\.\d+)*\s+/, "");
    let slug = slugify(`${number} ${text}`) || "section";
    const n = seen.get(slug) ?? 0;
    seen.set(slug, n + 1);
    if (n > 0) slug = `${slug}-${n + 1}`;
    headings.push({ level, number, text, slug });
    return `${m[1]} ${number} ${text}`;
  }).join("\n");
  return { markdown: out, headings };
}

// Numbers headings and inserts a linked contents list before the first section (when there are two or more).
export function withContents(rawMd) {
  const { markdown, headings } = numberHeadings(rawMd);
  const top = headings.filter((h) => h.level === 2);
  if (top.length < 2) return markdown;
  const toc = ["## Contents", "", ...top.map((h) => `- [${h.number} ${h.text}](#${h.slug})`), ""].join("\n");
  const lines = markdown.split("\n");
  const firstSection = lines.findIndex((l) => /^##\s+\d/.test(l));
  if (firstSection === -1) return markdown;
  lines.splice(firstSection, 0, toc, "");
  return lines.join("\n");
}

// ---- Markdown parsing ----
// Splits Markdown into blocks: headings, paragraphs, lists, tables, quotes, code, rules and PNG images.
function parseBlocks(md) {
  const lines = md.split("\n");
  const blocks = [];
  let i = 0;
  const isTableRow = (s) => /^\s*\|.*\|\s*$/.test(s);
  const isTableSep = (s) => /^\s*\|[\s:|-]+\|\s*$/.test(s);
  const splitRow = (s) => s.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
  while (i < lines.length) {
    const line = lines[i];
    if (/^\s*```/.test(line)) {
      const buf = [];
      i++;
      while (i < lines.length && !/^\s*```/.test(lines[i])) buf.push(lines[i++]);
      i++;
      blocks.push({ type: "code", text: buf.join("\n") });
      continue;
    }
    if (!line.trim()) { i++; continue; }
    const h = line.match(/^(#{1,6})\s+(.*)$/);
    if (h) { blocks.push({ type: "heading", level: h[1].length, text: h[2].trim() }); i++; continue; }
    const img = line.match(/^!\[([^\]]*)\]\((data:image\/png;base64,[^)]+)\)\s*$/);
    if (img) { blocks.push({ type: "image", caption: img[1].trim(), src: img[2] }); i++; continue; }
    if (isTableRow(line) && i + 1 < lines.length && isTableSep(lines[i + 1])) {
      const header = splitRow(line);
      i += 2;
      const rows = [];
      while (i < lines.length && isTableRow(lines[i])) { rows.push(splitRow(lines[i])); i++; }
      blocks.push({ type: "table", header, rows });
      continue;
    }
    if (/^>\s?/.test(line)) {
      const buf = [];
      while (i < lines.length && /^>\s?/.test(lines[i])) { buf.push(lines[i].replace(/^>\s?/, "")); i++; }
      blocks.push({ type: "quote", text: buf.join(" ") });
      continue;
    }
    if (/^[-*]\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^[-*]\s+/.test(lines[i])) { items.push(lines[i].replace(/^[-*]\s+/, "")); i++; }
      blocks.push({ type: "ul", items });
      continue;
    }
    if (/^\d+\.\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\d+\.\s+/.test(lines[i])) { items.push(lines[i].replace(/^\d+\.\s+/, "")); i++; }
      blocks.push({ type: "ol", items });
      continue;
    }
    if (/^---+$/.test(line.trim())) { blocks.push({ type: "hr" }); i++; continue; }
    const buf = [line];
    i++;
    while (i < lines.length && lines[i].trim() && !/^(#{1,6}\s|>\s?|[-*]\s|\d+\.\s|\s*\||\s*```)/.test(lines[i])) buf.push(lines[i++]);
    blocks.push({ type: "p", text: buf.join(" ") });
  }
  return blocks;
}

// Splits inline Markdown into text runs marked bold, italic, code or link.
function tokenizeInline(s) {
  const tokens = [];
  let rest = s;
  const push = (text, extra = {}) => { if (text) tokens.push({ text, ...extra }); };
  while (rest.length) {
    const m = rest.match(/(\*\*[^*]+\*\*)|(\*[^*\s][^*]*\*)|(`[^`]+`)|(\[[^\]]+\]\([^)]+\))/);
    if (!m) { push(rest); break; }
    push(rest.slice(0, m.index));
    const tok = m[0];
    if (tok.startsWith("**")) push(tok.slice(2, -2), { bold: true });
    else if (tok.startsWith("*")) push(tok.slice(1, -1), { italic: true });
    else if (tok.startsWith("`")) push(tok.slice(1, -1), { code: true });
    else { const lm = tok.match(/^\[([^\]]+)\]\(([^)]+)\)$/); push(lm[1], { url: lm[2] }); }
    rest = rest.slice(m.index + tok.length);
  }
  return tokens;
}

const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
const escAttr = (s) => esc(String(s)).replace(/"/g, "&quot;");

// Pixel size from a PNG header, or null when the bytes are not a PNG.
function pngSize(bytes) {
  if (!bytes || bytes.length < 24) return null;

  if (bytes[0] !== 0x89 || bytes[1] !== 0x50 || bytes[2] !== 0x4e || bytes[3] !== 0x47) return null;
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  return { width: dv.getUint32(16), height: dv.getUint32(20) };
}

// Image size for Word, scaled down to fit the page box while keeping the aspect ratio.
function docxImageTransform(bytes, maxWidth = 520, maxHeight = 640) {
  const size = pngSize(bytes);
  if (!size || !size.width || !size.height) return { width: maxWidth, height: 320 };
  const scale = Math.min(maxWidth / size.width, maxHeight / size.height, 1);
  return {
    width: Math.max(1, Math.round(size.width * scale)),
    height: Math.max(1, Math.round(size.height * scale)),
  };
}

// ---- HTML export ----
// Inline Markdown to HTML.
function inlineHtml(s) {
  return tokenizeInline(s).map((t) => {
    if (t.code) return `<code>${esc(t.text)}</code>`;
    if (t.url) return `<a href="${esc(t.url)}">${esc(t.text)}</a>`;
    if (t.bold) return `<strong>${esc(t.text)}</strong>`;
    if (t.italic) return `<em>${esc(t.text)}</em>`;
    return esc(t.text);
  }).join("");
}

// Builds a standalone, styled HTML document from Markdown.
export function mdToHtml(md, title = "Report", options = {}) {
  const blocks = parseBlocks(md);
  const favicon = options.favicon ? `<link rel="icon" type="image/png" href="${escAttr(options.favicon)}">\n` : "";
  const body = blocks.map((b) => {
    if (b.type === "heading") {
      const id = b.level >= 2 ? ` id="${slugify(b.text)}"` : "";
      return `<h${b.level}${id}>${inlineHtml(b.text)}</h${b.level}>`;
    }
    if (b.type === "p") return `<p>${inlineHtml(b.text)}</p>`;
    if (b.type === "quote") return `<blockquote>${inlineHtml(b.text)}</blockquote>`;
    if (b.type === "hr") return "<hr>";
    if (b.type === "code") return `<pre><code>${esc(b.text)}</code></pre>`;
    if (b.type === "ul") return `<ul>${b.items.map((it) => `<li>${inlineHtml(it)}</li>`).join("")}</ul>`;
    if (b.type === "ol") return `<ol>${b.items.map((it) => `<li>${inlineHtml(it)}</li>`).join("")}</ol>`;
    if (b.type === "table") {
      const th = `<tr>${b.header.map((c) => `<th>${inlineHtml(c)}</th>`).join("")}</tr>`;
      const tr = b.rows.map((r) => `<tr>${r.map((c) => `<td>${inlineHtml(c)}</td>`).join("")}</tr>`).join("");
      return `<table><thead>${th}</thead><tbody>${tr}</tbody></table>`;
    }
    if (b.type === "image") {
      return `<figure><img src="${b.src}" alt="${esc(b.caption)}"><figcaption>${inlineHtml(b.caption)}</figcaption></figure>`;
    }
    return "";
  }).join("\n");
  return `<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${esc(title)}</title>
${favicon}<meta name="theme-color" content="#1d4ed8">
<style>
  :root { color-scheme: light; }
  body { font-family: "Fira Sans", -apple-system, Segoe UI, Roboto, sans-serif; color: #1e293b; line-height: 1.6; max-width: 820px; margin: 0 auto; padding: 40px 24px 80px; }
  h1 { font-size: 1.9rem; margin: 0 0 .2em; }
  h2 { font-size: 1.35rem; margin: 1.8em 0 .5em; padding-bottom: .25em; border-bottom: 1px solid #e2e8f0; }
  h3 { font-size: 1.12rem; margin: 1.4em 0 .4em; }
  h4 { font-size: 1rem; margin: 1.2em 0 .3em; color: #334155; }
  p { margin: .5em 0; }
  a { color: #0d9488; text-decoration: none; }
  a:hover { text-decoration: underline; }
  code { background: #f1f5f9; padding: .1em .35em; border-radius: 4px; font-size: .88em; font-family: "Fira Code", ui-monospace, SFMono-Regular, Menlo, monospace; }
  pre { background: #0f172a; color: #e2e8f0; padding: 16px; border-radius: 8px; overflow-x: auto; }
  pre code { background: none; color: inherit; padding: 0; }
  blockquote { margin: .8em 0; padding: .4em .9em; border-left: 3px solid #14b8a6; background: #f0fdfa; color: #334155; }
  table { border-collapse: collapse; width: 100%; margin: .8em 0; font-size: .9rem; }
  th, td { border: 1px solid #e2e8f0; padding: 6px 10px; text-align: left; vertical-align: top; }
  th { background: #f8fafc; font-weight: 600; }
  tbody tr:nth-child(even) { background: #fafafa; }
  ul, ol { margin: .5em 0; padding-left: 1.4em; }
  li { margin: .2em 0; }
  hr { border: none; border-top: 1px solid #e2e8f0; margin: 1.5em 0; }
  figure { margin: 1.1em 0; padding: 10px; border: 1px solid #e2e8f0; background: #f8fafc; break-inside: avoid; }
  figure img { display: block; max-width: 100%; height: auto; margin: 0 auto; }
  figcaption { margin-top: 6px; color: #64748b; font-size: .86rem; font-weight: 600; }
</style></head>
<body>
${body}
</body></html>`;
}

// ---- PDF export ----
// Builds an A4 PDF from Markdown with the standard fonts: wrapped text, tables, embedded
// JPEG images, internal and external links, and a bookmark outline of the main sections.
export async function mdToPdfBlob(md, title = "Report") {
  const blocks = parseBlocks(md);
  const enc = (s) => new TextEncoder().encode(s);
  const A4 = { w: 595.28, h: 841.89 };
  const M = 54;
  const contentW = A4.w - M * 2;
  const pages = [];
  const images = [];
  const dests = {};
  const links = [];
  const outline = [];
  let page = null;
  let y = 0;

  const ascii = (s = "") => String(s)
    .replace(/\u2605/g, "*")
    .normalize("NFKD").replace(/[\u0300-\u036f]/g, "")
    .replace(/\u00b1/g, "+/-")
    .replace(/\u2265/g, ">=")
    .replace(/\u2264/g, "<=")
    .replace(/\u2013|\u2014/g, "-")
    .replace(/\u2192/g, "->")
    .replace(/\u03b1/g, "alpha")
    .replace(/[^\x09\x0a\x0d\x20-\x7e]/g, "");
  const plain = (s = "") => ascii(String(s)
    .replace(/!\[[^\]]*\]\([^)]+\)/g, "")
    .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
    .replace(/[`*_~]/g, ""));
  const pdfText = (s = "") => plain(s).replace(/\\/g, "\\\\").replace(/\(/g, "\\(").replace(/\)/g, "\\)");
  const addPage = () => {
    page = { cmds: [], imageNames: new Set() };
    pages.push(page);
    y = A4.h - M;
  };
  const ensure = (need) => {
    if (!page || y - need < M) addPage();
  };
  const textLine = (text, x, size, font = "F1", leading = size * 1.35) => {
    ensure(leading + 2);
    page.cmds.push(`0 0 0 rg BT /${font} ${size} Tf ${x.toFixed(2)} ${y.toFixed(2)} Td (${pdfText(text)}) Tj ET`);
    y -= leading;
  };
  const wrap = (text, size, width = contentW) => {
    const words = plain(text).split(/\s+/).filter(Boolean);
    const lines = [];
    let line = "";
    const maxChars = Math.max(18, Math.floor(width / (size * 0.52)));
    for (const word of words) {
      if ((line ? line.length + 1 : 0) + word.length > maxChars) {
        if (line) lines.push(line);
        line = word;
      } else {
        line = line ? `${line} ${word}` : word;
      }
    }
    if (line) lines.push(line);
    return lines.length ? lines : [""];
  };
  const paragraph = (text, size = 10.2, font = "F1", indent = 0, after = 7) => {
    const lines = wrap(text, size, contentW - indent);
    ensure(lines.length * size * 1.35 + after);
    lines.forEach((line) => textLine(line, M + indent, size, font, size * 1.35));
    y -= after;
  };
  const rule = () => {
    ensure(14);
    page.cmds.push(`0.85 0.89 0.94 RG ${M} ${y.toFixed(2)} m ${(A4.w - M).toFixed(2)} ${y.toFixed(2)} l S`);
    y -= 14;
  };
  const imageFromDataUrl = (src) => new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      const canvas = document.createElement("canvas");
      canvas.width = img.naturalWidth || img.width;
      canvas.height = img.naturalHeight || img.height;
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0);
      const jpg = canvas.toDataURL("image/jpeg", 0.92).split(",")[1];
      const bin = atob(jpg);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
      resolve({ bytes, width: canvas.width, height: canvas.height });
    };
    img.onerror = reject;
    img.src = src;
  });

  addPage();
  for (const b of blocks) {
    if (b.type === "heading") {
      const sizes = { 1: 20, 2: 15, 3: 12.5, 4: 10.8, 5: 10.2, 6: 10 };
      const size = sizes[b.level] || 10;
      if (b.level <= 2 && pages.length && page.cmds.length && y < A4.h - M - 80) y -= 8;

      ensure(size * 1.35 + (b.level <= 2 ? 10 : 5));
      dests[slugify(b.text)] = { pi: pages.length - 1, y };
      if (b.level === 2 && b.text !== "Contents") outline.push({ title: b.text, pi: pages.length - 1, y });
      paragraph(b.text, size, b.level <= 3 ? "F2" : "F1", 0, b.level <= 2 ? 10 : 5);
      if (b.level === 2) rule();
    } else if (b.type === "p") {
      paragraph(b.text);
    } else if (b.type === "quote") {
      paragraph(b.text, 10, "F3", 14, 7);
    } else if (b.type === "code") {
      b.text.split("\n").forEach((ln) => paragraph(ln || " ", 8.5, "F4", 8, 1));
      y -= 5;
    } else if (b.type === "ul" || b.type === "ol") {
      b.items.forEach((it, idx) => {

        const m = b.type === "ul" ? it.trim().match(/^\[([^\]]+)\]\(([^)]+)\)$/) : null;
        if (m) {
          const url = m[2];
          wrap(`- ${m[1]}`, 10, contentW - 12).forEach((line) => {
            ensure(10 * 1.35 + 2);
            const lx = M + 12, ly = y;
            page.cmds.push(`0.118 0.251 0.686 rg BT /F1 10 Tf ${lx.toFixed(2)} ${ly.toFixed(2)} Td (${pdfText(line)}) Tj ET`);
            const w = Math.min(contentW - 12, line.length * 10 * 0.5 + 6);
            const rect = [lx, ly - 2, lx + w, ly + 10];
            links.push(url.startsWith("#") ? { pi: pages.length - 1, rect, destKey: url.slice(1) } : { pi: pages.length - 1, rect, uri: url });
            y -= 10 * 1.35;
          });
          y -= 3;
        } else {
          paragraph(`${b.type === "ol" ? `${idx + 1}.` : "-"} ${it}`, 10, "F1", 12, 3);
        }
      });
      y -= 4;
    } else if (b.type === "hr") {
      rule();
    } else if (b.type === "table") {
      const rows = [b.header, ...b.rows];
      const cols = Math.max(1, b.header.length);
      const colW = contentW / cols;
      for (const [ri, row] of rows.entries()) {
        const cells = row.map((c) => wrap(c ?? "", 8.2, colW - 8).slice(0, 5));
        const rh = Math.max(18, Math.max(...cells.map((c) => c.length)) * 10 + 8);
        ensure(rh + 4);
        let x = M;
        page.cmds.push(`${ri === 0 ? "0.95 0.97 0.99" : "1 1 1"} rg ${x.toFixed(2)} ${(y - rh + 5).toFixed(2)} ${contentW.toFixed(2)} ${rh.toFixed(2)} re f`);
        page.cmds.push(`0.84 0.88 0.93 RG ${M.toFixed(2)} ${(y - rh + 5).toFixed(2)} ${contentW.toFixed(2)} ${rh.toFixed(2)} re S`);
        cells.forEach((lines) => {
          let cy = y - 8;
          lines.forEach((line) => {
            page.cmds.push(`0 0 0 rg BT /${ri === 0 ? "F2" : "F1"} 8.2 Tf ${(x + 4).toFixed(2)} ${cy.toFixed(2)} Td (${pdfText(line)}) Tj ET`);
            cy -= 10;
          });
          x += colW;
        });
        y -= rh;
      }
      y -= 8;
    } else if (b.type === "image") {
      try {
        const img = await imageFromDataUrl(b.src);
        const maxH = 360;
        const scale = Math.min(contentW / img.width, maxH / img.height, 1);
        const w = img.width * scale;
        const h = img.height * scale;
        ensure(h + 38);
        const name = `Im${images.length + 1}`;
        images.push({ name, ...img });
        page.imageNames.add(name);
        y -= h;
        page.cmds.push(`q ${w.toFixed(2)} 0 0 ${h.toFixed(2)} ${(M + (contentW - w) / 2).toFixed(2)} ${y.toFixed(2)} cm /${name} Do Q`);
        y -= 8;
        if (b.caption) paragraph(b.caption, 8.8, "F3", 0, 12);
      } catch {
        paragraph(`[Figure omitted: ${b.caption || "image could not be rendered"}]`, 9.5, "F3");
      }
    }
  }

  const parts = [];
  const offs = [];
  let offset = 0;
  const push = (u) => { parts.push(u); offset += u.length; };
  const obj = (n, body) => { offs[n] = offset; push(enc(`${n} 0 obj\n${body}\nendobj\n`)); };
  const streamObj = (n, dict, body) => {
    offs[n] = offset;
    const bytes = typeof body === "string" ? enc(body) : body;
    push(enc(`${n} 0 obj\n<<${dict}/Length ${bytes.length}>>\nstream\n`));
    push(bytes);
    push(enc("\nendstream\nendobj\n"));
  };

  push(enc("%PDF-1.4\n"));
  const catalog = 1;
  const pagesObj = 2;
  const fontBase = 3;
  const infoObj = fontBase + 4;
  const firstPageObj = infoObj + 1;
  const pageObjs = pages.map((_, i) => firstPageObj + i * 2);
  const contentObjs = pages.map((_, i) => firstPageObj + i * 2 + 1);
  const firstImageObj = firstPageObj + pages.length * 2;
  const firstAnnotObj = firstImageObj + images.length;

  const annots = links.map((l) => {
    if (l.uri) return { ...l, kind: "uri" };
    const d = dests[l.destKey];
    return d ? { ...l, kind: "goto", tp: d.pi, ty: d.y + 6 } : null;
  }).filter(Boolean).map((a, i) => ({ ...a, obj: firstAnnotObj + i }));
  const annotsByPage = pages.map((_, i) => annots.filter((a) => a.pi === i).map((a) => a.obj));
  const afterAnnots = firstAnnotObj + annots.length;
  const hasOutline = outline.length > 0;
  const outlineRoot = hasOutline ? afterAnnots : 0;
  const outlineObjs = outline.map((_, i) => afterAnnots + 1 + i);
  obj(catalog, `<< /Type /Catalog /Pages ${pagesObj} 0 R${hasOutline ? ` /Outlines ${outlineRoot} 0 R /PageMode /UseOutlines` : ""} >>`);
  obj(pagesObj, `<< /Type /Pages /Kids [${pageObjs.map((n) => `${n} 0 R`).join(" ")}] /Count ${pages.length} >>`);
  obj(fontBase, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>");
  obj(fontBase + 1, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>");
  obj(fontBase + 2, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Oblique >>");
  obj(fontBase + 3, "<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>");
  obj(infoObj, `<< /Title (${pdfText(title)}) /Producer (EasyOmicsMarker) >>`);
  pages.forEach((p, i) => {
    const xobjs = [...p.imageNames].map((name) => `/${name} ${firstImageObj + images.findIndex((im) => im.name === name)} 0 R`).join(" ");
    const resources = `/Font << /F1 ${fontBase} 0 R /F2 ${fontBase + 1} 0 R /F3 ${fontBase + 2} 0 R /F4 ${fontBase + 3} 0 R >>${xobjs ? ` /XObject << ${xobjs} >>` : ""}`;
    const annotsRef = annotsByPage[i].length ? ` /Annots [${annotsByPage[i].map((n) => `${n} 0 R`).join(" ")}]` : "";
    obj(pageObjs[i], `<< /Type /Page /Parent ${pagesObj} 0 R /MediaBox [0 0 ${A4.w} ${A4.h}] /Resources << ${resources} >>${annotsRef} /Contents ${contentObjs[i]} 0 R >>`);
    streamObj(contentObjs[i], "", p.cmds.join("\n"));
  });
  images.forEach((im, i) => {
    streamObj(firstImageObj + i, `/Type /XObject /Subtype /Image /Width ${im.width} /Height ${im.height} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode `, im.bytes);
  });
  annots.forEach((a) => {
    const rect = a.rect.map((v) => v.toFixed(2)).join(" ");
    const action = a.kind === "uri"
      ? `/A << /S /URI /URI (${pdfText(a.uri)}) >>`
      : `/Dest [${pageObjs[a.tp]} 0 R /XYZ ${M} ${a.ty.toFixed(2)} 0]`;
    obj(a.obj, `<< /Type /Annot /Subtype /Link /Rect [${rect}] /Border [0 0 0] ${action} >>`);
  });
  if (hasOutline) {
    obj(outlineRoot, `<< /Type /Outlines /First ${outlineObjs[0]} 0 R /Last ${outlineObjs[outlineObjs.length - 1]} 0 R /Count ${outline.length} >>`);
    outline.forEach((o, i) => {
      const prev = i > 0 ? ` /Prev ${outlineObjs[i - 1]} 0 R` : "";
      const next = i < outline.length - 1 ? ` /Next ${outlineObjs[i + 1]} 0 R` : "";
      obj(outlineObjs[i], `<< /Title (${pdfText(o.title)}) /Parent ${outlineRoot} 0 R${prev}${next} /Dest [${pageObjs[o.pi]} 0 R /XYZ ${M} ${(o.y + 6).toFixed(2)} 0] >>`);
    });
  }
  const xrefPos = offset;
  const objCount = hasOutline ? outlineRoot + outline.length + 1 : afterAnnots;
  let xref = `xref\n0 ${objCount}\n0000000000 65535 f \n`;
  for (let i = 1; i < objCount; i++) xref += `${String(offs[i]).padStart(10, "0")} 00000 n \n`;
  push(enc(xref));
  push(enc(`trailer\n<< /Size ${objCount} /Root ${catalog} 0 R /Info ${infoObj} 0 R >>\nstartxref\n${xrefPos}\n%%EOF`));
  const total = parts.reduce((a, p) => a + p.length, 0);
  const out = new Uint8Array(total);
  let at = 0;
  for (const p of parts) { out.set(p, at); at += p.length; }
  return new Blob([out], { type: "application/pdf" });
}

// ---- Word export ----
// Builds a Word document from Markdown with the docx library (loaded on demand).
export async function mdToDocxBlob(md, title = "Report") {
  const docx = await import("docx");
  const { Document, Packer, Paragraph, TextRun, HeadingLevel, Table, TableRow, TableCell, WidthType, BorderStyle, ExternalHyperlink, ImageRun } = docx;
  const HEADINGS = [HeadingLevel.TITLE, HeadingLevel.HEADING_1, HeadingLevel.HEADING_2, HeadingLevel.HEADING_3, HeadingLevel.HEADING_4, HeadingLevel.HEADING_5];

  const runs = (s) => tokenizeInline(s).map((t) => {
    if (t.url) return new ExternalHyperlink({ children: [new TextRun({ text: t.text, style: "Hyperlink" })], link: t.url });
    return new TextRun({ text: t.text, bold: !!t.bold, italics: !!t.italic, font: t.code ? "Consolas" : undefined });
  });
  const border = { style: BorderStyle.SINGLE, size: 2, color: "D1D5DB" };
  const cellBorders = { top: border, bottom: border, left: border, right: border };
  const cellRuns = (text, header) => {
    const rs = tokenizeInline(String(text)).map((t) =>
      new TextRun({ text: t.text, bold: header || !!t.bold, italics: !!t.italic, font: t.code ? "Consolas" : undefined }));
    return rs.length ? rs : [new TextRun({ text: "" })];
  };
  const tableCell = (text, header) => new TableCell({
    borders: cellBorders,
    shading: header ? { fill: "F1F5F9" } : undefined,
    children: [new Paragraph({ children: cellRuns(text, header) })],
  });

  const children = [];
  for (const b of parseBlocks(md)) {
    if (b.type === "heading") {
      children.push(new Paragraph({ heading: HEADINGS[Math.min(b.level, HEADINGS.length) - 1], children: runs(b.text) }));
    } else if (b.type === "p") {
      children.push(new Paragraph({ children: runs(b.text), spacing: { after: 120 } }));
    } else if (b.type === "quote") {
      children.push(new Paragraph({ children: [new TextRun({ text: b.text, italics: true })], spacing: { after: 120 } }));
    } else if (b.type === "code") {
      b.text.split("\n").forEach((ln) => children.push(new Paragraph({ children: [new TextRun({ text: ln || " ", font: "Consolas", size: 18 })] })));
    } else if (b.type === "ul" || b.type === "ol") {
      b.items.forEach((it) => children.push(new Paragraph({
        children: runs(it),
        ...(b.type === "ul" ? { bullet: { level: 0 } } : { numbering: { reference: "ol", level: 0 } }),
        spacing: { after: 60 },
      })));
    } else if (b.type === "hr") {
      children.push(new Paragraph({ border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: "E2E8F0" } } }));
    } else if (b.type === "table") {
      const rows = [new TableRow({ tableHeader: true, children: b.header.map((c) => tableCell(c, true)) })];
      b.rows.forEach((r) => rows.push(new TableRow({ children: b.header.map((_, ci) => tableCell(r[ci] ?? "", false)) })));
      children.push(new Table({ width: { size: 100, type: WidthType.PERCENTAGE }, rows }));
      children.push(new Paragraph({ text: "" }));
    } else if (b.type === "image") {
      const base64 = b.src.replace(/^data:image\/png;base64,/, "");
      const bytes = Uint8Array.from(atob(base64), (ch) => ch.charCodeAt(0));
      const transformation = docxImageTransform(bytes);
      children.push(new Paragraph({
        children: [new ImageRun({ type: "png", data: bytes, transformation, inline: true })],
        spacing: { after: 80 },
      }));
      if (b.caption) children.push(new Paragraph({ children: [new TextRun({ text: b.caption, italics: true, color: "64748B" })], spacing: { after: 160 } }));
    }
  }

  const doc = new Document({
    title,
    numbering: { config: [{ reference: "ol", levels: [{ level: 0, format: "decimal", text: "%1.", alignment: "left" }] }] },
    sections: [{ properties: {}, children }],
  });
  return Packer.toBlob(doc);
}
