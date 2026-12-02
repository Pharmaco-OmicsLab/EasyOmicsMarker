// Client-side export: file downloads, CSV and ZIP files, and figures rendered from SVG to
// PNG, JPEG, PDF or TIFF at a chosen size and DPI, including multi-panel assembly.

// ---- Downloads, CSV and ZIP ----
// Fetches a URL and saves the response as a file.
export async function downloadUrl(url, filename) {
  const r = await fetch(url);
  if (!r.ok) throw new Error("not found");
  saveBlob(await r.blob(), filename);
}

// Saves a blob as a file through a temporary download link.
export function saveBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}

export function toCSV(headers, rows) {
  const esc = (v) => {
    v = v == null ? "" : String(v);
    return /[",\r\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v;
  };
  return [headers.join(","), ...rows.map((r) => r.map(esc).join(","))].join("\n");
}
// Saves rows as a CSV file.
export function downloadCSV(filename, headers, rows) {
  saveBlob(new Blob([toCSV(headers, rows)], { type: "text/csv;charset=utf-8" }), filename);
}

// Saves files (text or bytes) as an uncompressed ZIP archive.
export function downloadZip(filename, files) {
  const enc = new TextEncoder();
  const dosTime = () => {
    const d = new Date();
    return {
      time: (d.getHours() << 11) | (d.getMinutes() << 5) | Math.floor(d.getSeconds() / 2),
      date: ((d.getFullYear() - 1980) << 9) | ((d.getMonth() + 1) << 5) | d.getDate(),
    };
  };
  const le16 = (n) => new Uint8Array([n & 255, (n >>> 8) & 255]);
  const le32 = (n) => new Uint8Array([n & 255, (n >>> 8) & 255, (n >>> 16) & 255, (n >>> 24) & 255]);
  const parts = [];
  const central = [];
  let offset = 0;
  const push = (arr) => { parts.push(arr); offset += arr.length; };
  const { time, date } = dosTime();
  files.forEach((file) => {
    const name = enc.encode(file.name);
    const data = typeof file.content === "string" ? enc.encode(file.content) : file.content;
    const crc = crc32(data);
    const localOffset = offset;
    [
      le32(0x04034b50), le16(20), le16(0), le16(0), le16(time), le16(date),
      le32(crc), le32(data.length), le32(data.length), le16(name.length), le16(0),
      name, data,
    ].forEach(push);
    central.push({ name, crc, size: data.length, offset: localOffset, time, date });
  });
  const centralOffset = offset;
  central.forEach((c) => [
    le32(0x02014b50), le16(20), le16(20), le16(0), le16(0), le16(c.time), le16(c.date),
    le32(c.crc), le32(c.size), le32(c.size), le16(c.name.length), le16(0), le16(0),
    le16(0), le16(0), le32(0), le32(c.offset), c.name,
  ].forEach(push));
  const centralSize = offset - centralOffset;
  [
    le32(0x06054b50), le16(0), le16(0), le16(central.length), le16(central.length),
    le32(centralSize), le32(centralOffset), le16(0),
  ].forEach(push);
  saveBlob(new Blob(parts, { type: "application/zip" }), filename);
}

// ---- Export: single figures ----
// Renders an SVG element to an image at the given pixel size, with a fixed font.
function svgToImage(svg, pxW, pxH) {
  const clone = svg.cloneNode(true);
  clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
  clone.setAttribute("width", pxW);
  clone.setAttribute("height", pxH);

  const style = document.createElementNS("http://www.w3.org/2000/svg", "style");
  style.textContent = "text{font-family:Arial,Helvetica,sans-serif}";
  clone.insertBefore(style, clone.firstChild);
  const s = new XMLSerializer().serializeToString(clone);
  const url = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(s);
  return new Promise((res, rej) => {
    const img = new Image();
    img.onload = () => res(img);
    img.onerror = rej;
    img.src = url;
  });
}

// Draws SVGs onto one canvas in a grid with an optional title; width in inches at the given DPI.
export async function svgsToCanvas(svgs, { title, wIn = 6.5, dpi = 300, cols = 1, bg = "#ffffff", titleSize = 20 }) {
  if (!svgs.length) throw new Error("No figure to export.");
  const pxW = Math.round(wIn * dpi);
  const gap = Math.round(0.14 * dpi);
  const titleFontPx = Math.round((titleSize / 72) * dpi);
  const titleH = title ? titleFontPx + Math.round(0.16 * dpi) : 0;
  const nCols = Math.min(cols, svgs.length);
  const cellW = Math.floor((pxW - gap * (nCols - 1)) / nCols);

  const cells = [];
  for (const svg of svgs) {
    const vb = (svg.getAttribute("viewBox") || "0 0 260 260").split(/\s+/).map(Number);
    const ar = vb[3] / vb[2];
    const h = Math.round(cellW * ar);
    cells.push({ img: await svgToImage(svg, cellW, h), h });
  }
  const rows = Math.ceil(cells.length / nCols);
  let y = titleH;
  const rowHeights = [];
  for (let r = 0; r < rows; r++) {
    let rh = 0;
    for (let c = 0; c < nCols; c++) { const cell = cells[r * nCols + c]; if (cell) rh = Math.max(rh, cell.h); }
    rowHeights.push(rh);
    y += rh + gap;
  }
  const totalH = titleH + rowHeights.reduce((a, b) => a + b + gap, 0) - gap;

  const canvas = document.createElement("canvas");
  canvas.width = pxW;
  canvas.height = Math.max(1, totalH);
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  if (title) {
    ctx.fillStyle = "#0f172a";
    ctx.font = `bold ${titleFontPx}px Arial, Helvetica, sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(title, pxW / 2, titleH / 2);
  }
  y = titleH;
  for (let r = 0; r < rows; r++) {
    let x = 0;
    for (let c = 0; c < nCols; c++) {
      const cell = cells[r * nCols + c];
      if (cell) ctx.drawImage(cell.img, x, y, cellW, cell.h);
      x += cellW + gap;
    }
    y += rowHeights[r] + gap;
  }
  return canvas;
}
export async function figureToCanvas(container, opts) {
  return svgsToCanvas([...container.querySelectorAll("svg")], opts);
}

// Encodes a canvas in the requested format; returns the blob and file extension.
async function canvasFile(canvas, format, dpi) {
  if (format === "jpg") return { blob: await canvasToJpg(canvas, dpi), ext: "jpg" };
  if (format === "pdf") return { blob: await canvasToPdf(canvas, dpi), ext: "pdf" };
  if (format === "tiff") return { blob: canvasToTiff(canvas, dpi), ext: "tif" };
  return { blob: await canvasToPng(canvas, dpi), ext: "png" };
}
// Encodes a canvas and saves it as a file.
async function saveCanvas(canvas, format, dpi, filename) {
  const { blob, ext } = await canvasFile(canvas, format, dpi);
  saveBlob(blob, `${filename || "figure"}.${ext}`);
}

// Saves the figure in a container as an image or PDF file.
export async function downloadFigure(container, { format = "png", title, wIn = 6.5, dpi = 300, cols = 1, filename, titleSize = 20, bg = "#ffffff" }) {
  await saveCanvas(await figureToCanvas(container, { title, wIn, dpi, cols, titleSize, bg }), format, dpi, filename);
}

// Returns the figure in a container as an encoded file without saving it.
export async function figureFile(container, { format = "png", title, wIn = 6.5, dpi = 300, cols = 1, titleSize = 20, bg = "#ffffff" }) {
  return canvasFile(await figureToCanvas(container, { title, wIn, dpi, cols, titleSize, bg }), format, dpi);
}

// Saves a list of SVGs as one figure file.
export async function downloadFigureFromSvgs(svgs, { format = "png", title, wIn = 6.5, dpi = 300, cols = 1, filename }) {
  await saveCanvas(await svgsToCanvas(svgs, { title, wIn, dpi, cols }), format, dpi, filename);
}

// ---- Export: multi-panel assembly ----
// Panel letter for index i: A..Z, then AA, AB, ...
export function panelLabel(i) {
  let s = "", n = i + 1;
  while (n > 0) { const r = (n - 1) % 26; s = String.fromCharCode(65 + r) + s; n = Math.floor((n - 1) / 26); }
  return s;
}
const svgAr = (svg) => {
  const vb = (svg.getAttribute("viewBox") || "0 0 260 260").split(/\s+/).map(Number);
  return vb[3] / vb[2];
};

// Max panel height in inches.
export const MAX_PANEL_IN = 20;

// Max canvas side and area in pixels that browsers can draw.
const MAX_SIDE = 16000, MAX_AREA = 120e6;

// Places panels on a grid of nCols columns. Panels with a position (moved by the user) go there first,
// the most recently moved first; the others follow in order, each in the first free spot that fits its span
// (columns × rows), so small panels fill the gaps beside larger ones. A position that is taken or off the grid
// falls back to the first free spot.
function placeOnGrid(spans, nCols, pins = []) {
  const taken = [];
  const free = (r, c, cs, rs) => {
    if (r < 0 || c < 0 || c + cs > nCols) return false;
    for (let i = 0; i < rs; i++) for (let j = 0; j < cs; j++) if (taken[r + i]?.[c + j]) return false;
    return true;
  };
  const take = (r, c, cs, rs) => { for (let i = 0; i < rs; i++) { taken[r + i] = taken[r + i] || []; for (let j = 0; j < cs; j++) taken[r + i][c + j] = true; } };
  const out = new Array(spans.length);
  const pinned = spans.map((_, i) => i).filter((i) => pins[i]).sort((x, y) => (pins[y].t || 0) - (pins[x].t || 0) || x - y);
  pinned.forEach((i) => {
    const { c: cs, r: rs } = spans[i];
    const row = Math.max(0, Math.round(+pins[i].row || 0)), col = Math.max(0, Math.min(nCols - cs, Math.round(+pins[i].col || 0)));
    if (free(row, col, cs, rs)) { take(row, col, cs, rs); out[i] = { row, col, cs, rs }; }
  });
  spans.forEach(({ c: cs, r: rs }, i) => {
    if (out[i]) return;
    for (let r = 0; !out[i]; r++) {
      for (let c = 0; c < nCols; c++) {
        if (!free(r, c, cs, rs)) continue;
        take(r, c, cs, rs);
        out[i] = { row: r, col: c, cs, rs };
        break;
      }
    }
  });
  return out;
}

// Panel span clamped to the grid: c columns (1..nCols) and r rows (1..MAX_SPAN_ROWS).
export const MAX_SPAN_ROWS = 4;
const clampSpan = (span, nCols) => ({
  c: Math.max(1, Math.min(nCols, Math.round(+span?.c || 1))),
  r: Math.max(1, Math.min(MAX_SPAN_ROWS, Math.round(+span?.r || 1))),
});

// Computes the pixel layout of a multi-panel figure: grid placement, row heights, title, labels and borders.
// A panel holds one or more columns of SVGs stacked vertically and may span several grid columns and rows.
function assemblyLayout(parts, { wIn, dpi, cols, gapIn, padIn, border, labels, title, titleSize, maxPanelIn = MAX_PANEL_IN }) {
  const pxW = Math.round(wIn * dpi);
  const pad = Math.round(padIn * dpi);
  const gap = Math.round(gapIn * dpi);
  const bw = border ? Math.max(1, Math.round(((border.width || 1) * dpi) / 72)) : 0;
  const widths = parts.map((p) => Math.max(1, Math.round(+p.span?.c || 1)));
  const nCols = Math.max(1, Math.min(cols, Math.max(parts.length, widths.reduce((a, b) => a + b, 0))));
  const labelTop = !!labels && labels.position === "top";
  const labelFont = labels ? Math.round(((labels.size || 14) * dpi) / 72) : 0;
  const labelPad = labelTop ? Math.round(labelFont * 1.4) : 0;
  const letters = parts.map((p, i) => String(p.label || panelLabel(i)));
  const labelGutter = labels && !labelTop ? Math.round(labelFont * (0.8 * Math.max(...letters.map((l) => l.length)) + 0.4)) : 0;
  const cellW = Math.floor((pxW - 2 * pad - gap * (nCols - 1)) / nCols);
  const limitPx = Math.min(+maxPanelIn || MAX_PANEL_IN, MAX_PANEL_IN) * dpi;
  const spans = parts.map((p) => clampSpan(p.span, nCols));
  const place = placeOnGrid(spans, nCols, parts.map((p) => p.pos));
  const cells = parts.map((p, i) => {
    const { row, col, cs, rs } = place[i];
    const w = cellW * cs + gap * (cs - 1);
    const imgW = w - 2 * bw - labelGutter;
    const n = p.cols.length;
    const drawW = n > 1 ? Math.floor((imgW - gap * (n - 1)) / n) : imgW;
    const stacks = p.cols.map((svgs) => {
      const hs = svgs.map((svg) => Math.round(drawW * svgAr(svg)));
      return { svgs, hs, h: hs.reduce((a, b) => a + b, 0) };
    });
    const imgH = Math.max(...stacks.map((st) => st.h));
    const rowW = drawW * n + gap * (n - 1);
    const vbW = Math.max(...p.cols.flat().map((svg) => +(svg.getAttribute("viewBox") || "0 0 260 260").split(/\s+/)[2] || 260));
    return { i, label: letters[i], row, col, cs, rs, w, imgW, stacks, drawW, rowW, imgH, vbW, cellH: imgH + 2 * bw + labelPad, tooTall: imgH > limitPx, heightIn: imgH / dpi };
  });
  const rows = Math.max(1, ...cells.map((c) => c.row + c.rs));
  // Row heights: single-row panels first, then each spanning panel grows its rows evenly until it fits.
  const rowH = new Array(rows).fill(0);
  [...cells].sort((a, b) => a.rs - b.rs).forEach((cell) => {
    const have = rowH.slice(cell.row, cell.row + cell.rs).reduce((a, b) => a + b, 0) + gap * (cell.rs - 1);
    const lack = cell.cellH - have;
    if (lack > 0) for (let k = 0; k < cell.rs; k++) rowH[cell.row + k] += Math.ceil(lack / cell.rs);
  });
  const titleFont = Math.round((titleSize / 72) * dpi);
  const titleH = title ? Math.round(titleFont * 1.6) : 0;
  const rowY = [];
  let y = pad + titleH;
  for (let r = 0; r < rows; r++) { rowY.push(y); y += rowH[r] + (r < rows - 1 ? gap : 0); }
  const totalH = y + pad;
  const colX = Array.from({ length: nCols }, (_, c) => pad + c * (cellW + gap));
  cells.forEach((cell) => {
    cell.x = colX[cell.col];
    cell.y = rowY[cell.row];
    cell.h = rowY[cell.row + cell.rs - 1] + rowH[cell.row + cell.rs - 1] - cell.y;
  });
  return { pxW, pad, gap, bw, nCols, labelTop, labelFont, labelPad, labelGutter, cellW, cells, rows, rowH, rowY, colX, titleFont, titleH, totalH, dpi };
}
// True when a layout fits within the canvas limits.
const fits = (L) => L.pxW <= MAX_SIDE && L.totalH <= MAX_SIDE && L.pxW * L.totalH <= MAX_AREA;

// Thrown when the assembled figure exceeds canvas limits; suggests a column count that fits.
export class FigureTooLargeError extends Error {
  constructor(suggestCols) { super("The combined figure is too large to draw."); this.name = "FigureTooLargeError"; this.suggestCols = suggestCols; }
}

// Thrown when panels are taller than the height limit; lists them with their heights.
export class PanelTooTallError extends Error {
  constructor(panels, limitIn) { super("Some panels are taller than the limit."); this.name = "PanelTooTallError"; this.panels = panels; this.limitIn = limitIn; }
}

// Normalizes assembly items to panels: { cols: [[svg, ...], ...], span: { c, r }, pos: { row, col, t }, label }.
const toParts = (items) => items
  .map((it) => ({ cols: (it?.cols ? it.cols : [Array.isArray(it) ? it : [it]]).filter((c) => c.length), span: it?.span, pos: it?.pos, label: it?.label }))
  .filter((p) => p.cols.length);

// Grid geometry of a layout in pixels, for the interactive preview.
const geometry = (L) => ({
  pxW: L.pxW, totalH: L.totalH, nCols: L.nCols, cellW: L.cellW, gap: L.gap, colX: L.colX, rowY: L.rowY, rowH: L.rowH,
  cells: L.cells.map(({ i, label, row, col, cs, rs, x, y, w, h }) => ({ i, label, row, col, cs, rs, x, y, w, h })),
});

// Readable text size of a panel in points, from its scale (SVG text is about 11 units).
const textPt = (cell, dpi) => (11 * cell.drawW) / cell.vbW / dpi * 72;

// Scores a layout: more of the figure covered by plots, similar text sizes across panels,
// the smallest text at 6 pt or more, a total height that fits a journal page (about 9 in), few empty cells,
// and row spans only where they help.
function layoutScore(L) {
  const area = L.cells.reduce((s, c) => s + c.rowW * c.imgH, 0);
  const fill = area / Math.max(1, (L.pxW - 2 * L.pad) * (L.totalH - 2 * L.pad - L.titleH));
  const pts = L.cells.map((c) => textPt(c, L.dpi));
  const logs = pts.map((p) => Math.log(p));
  const mean = logs.reduce((a, b) => a + b, 0) / logs.length;
  const spread = Math.sqrt(logs.reduce((s, v) => s + (v - mean) ** 2, 0) / logs.length);
  const tiny = Math.max(0, 6 - Math.min(...pts));
  const tall = Math.max(0, L.totalH / L.dpi - 9);
  const holes = (L.rows * L.nCols - L.cells.reduce((s, c) => s + c.cs * c.rs, 0)) / L.nCols;
  const rowSpans = L.cells.reduce((s, c) => s + c.rs - 1, 0);
  return fill - 1.0 * spread - 0.5 * tiny - 0.2 * tall - 0.06 * holes - 0.03 * rowSpans - (L.cells.some((c) => c.tooTall) ? 5 : 0) - (fits(L) ? 0 : 10);
}

// Suggests a column count and a span per panel, keeping the panel order, as in EasyFigAssembler: equal columns
// (1-4), each panel one or more whole cells. For each column count it improves one panel at a time and keeps
// the best-scoring layout.
export function smartLayout(items, opts) {
  const parts = toParts(items);
  if (!parts.length) return null;
  const n = parts.length;
  const evaluate = (spans, cols) => layoutScore(assemblyLayout(parts.map((p, i) => ({ ...p, span: spans[i] })), { ...opts, cols }));
  let best = null;
  const keep = (spans, cols) => {
    const score = evaluate(spans, cols);
    if (!best || score > best.score + 1e-6) best = { score, cols, spans: spans.map((s) => ({ ...s })) };
  };

  // Uniform grids of 1-4 columns, improved one panel at a time (including two-row spans).
  const options = [{ c: 1, r: 1 }, { c: 2, r: 1 }, { c: 1, r: 2 }, { c: 2, r: 2 }, { c: 3, r: 1 }, { c: 3, r: 2 }];
  for (let nCols = 1; nCols <= Math.min(4, n); nCols++) {
    const spans = parts.map(() => ({ c: 1, r: 1 }));
    let cur = evaluate(spans, nCols);
    for (let round = 0; round < 4; round++) {
      let improved = false;
      for (let i = 0; i < n; i++) {
        for (const o of options) {
          if (o.c > nCols || (o.c === spans[i].c && o.r === spans[i].r)) continue;
          const trial = spans.map((s, k) => (k === i ? o : s));
          const v = evaluate(trial, nCols);
          if (v > cur + 1e-4) { cur = v; spans[i] = o; improved = true; }
        }
      }
      if (!improved) break;
    }
    keep(spans, nCols);
  }

  return best;
}

export async function assembleCanvas(items, {
  title, titleSize = 18, wIn = 6.8, dpi = 300, cols = 1, gapIn = 0.12, padIn = 0.15,
  border = null, labels = null, bg = "#ffffff", maxPanelIn = MAX_PANEL_IN,
} = {}) {
  const parts = toParts(items);
  if (!parts.length) throw new Error("No figure to assemble.");
  const opts = { wIn, dpi, cols, gapIn, padIn, border, labels, title, titleSize, maxPanelIn };
  const L = assemblyLayout(parts, opts);
  const tall = L.cells.filter((c) => c.tooTall);
  if (tall.length) throw new PanelTooTallError(tall.map((c) => ({ index: c.i, heightIn: c.heightIn })), Math.min(+maxPanelIn || MAX_PANEL_IN, MAX_PANEL_IN));
  if (!fits(L)) {
    let suggest = null;
    for (let c = Math.max(1, cols) + 1; c <= Math.min(12, parts.length); c++) if (fits(assemblyLayout(parts, { ...opts, cols: c }))) { suggest = c; break; }
    throw new FigureTooLargeError(suggest);
  }
  const { pxW, bw, gap, labelTop, labelFont, labelPad, labelGutter, cells, titleFont, titleH, pad, totalH } = L;
  for (const cell of cells) for (const st of cell.stacks) st.imgs = await Promise.all(st.svgs.map((svg, k) => svgToImage(svg, cell.drawW, st.hs[k])));

  const canvas = document.createElement("canvas");
  canvas.width = pxW; canvas.height = Math.max(1, totalH);
  const ctx = canvas.getContext("2d");
  if (bg && bg !== "transparent") { ctx.fillStyle = bg; ctx.fillRect(0, 0, pxW, totalH); }
  if (title) {
    ctx.fillStyle = "#0f172a";
    ctx.font = `bold ${titleFont}px Arial, Helvetica, sans-serif`;
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText(title, pxW / 2, pad + titleH / 2);
  }
  cells.forEach((cell) => {
    const { x, y, w } = cell;
    // Each plot is centered in its box, so a shorter plot sits in the middle of its row.
    const room = cell.h - cell.cellH;
    const top = y + (room > 0 ? Math.round(room / 2) : 0);
    const imgY = top + labelPad;
    if (bg && bg !== "transparent") { ctx.fillStyle = bg; ctx.fillRect(x, imgY, w, cell.imgH + 2 * bw); }
    if (bw) { ctx.strokeStyle = border.color || "#0f172a"; ctx.lineWidth = bw; ctx.strokeRect(x + labelGutter + bw / 2, imgY + bw / 2, w - labelGutter - bw, cell.imgH + bw); }
    const ix0 = x + labelGutter + bw + Math.round((cell.imgW - cell.rowW) / 2);
    cell.stacks.forEach((st, c) => {
      let iy = imgY + bw;
      const ix = ix0 + c * (cell.drawW + gap);
      st.imgs.forEach((img, k) => { ctx.drawImage(img, ix, iy, cell.drawW, st.hs[k]); iy += st.hs[k]; });
    });
    if (labels) {
      ctx.fillStyle = labels.color || "#0f172a";
      ctx.font = `bold ${labelFont}px Arial, Helvetica, sans-serif`;
      ctx.textAlign = "left"; ctx.textBaseline = "top";
      // Letters above the plot sit at the top-left of the panel's space, level across a row.
      if (labelTop) ctx.fillText(cell.label, x + 2, y + 2);
      else ctx.fillText(cell.label, x, imgY + bw);
    }
  });
  canvas.layout = geometry(L);
  return canvas;
}
// Assembles panels and saves the result as a file.
export async function downloadAssembly(svgs, opts) {
  await saveCanvas(await assembleCanvas(svgs, opts), opts.format || "png", opts.dpi || 300, opts.filename);
}

// ---- Encoders ----
// PNG with the DPI written into a pHYs chunk.
async function canvasToPng(canvas, dpi) {
  const blob = await new Promise((r) => canvas.toBlob(r, "image/png"));
  return new Blob([setPngDpi(new Uint8Array(await blob.arrayBuffer()), dpi)], { type: "image/png" });
}
// JPEG (95% quality) with the DPI written into the JFIF header.
async function canvasToJpg(canvas, dpi) {
  const blob = await new Promise((r) => canvas.toBlob(r, "image/jpeg", 0.95));
  return new Blob([setJpegDpi(new Uint8Array(await blob.arrayBuffer()), dpi)], { type: "image/jpeg" });
}
// Single-page PDF holding the canvas as a JPEG image.
async function canvasToPdf(canvas, dpi) {
  const jblob = await new Promise((r) => canvas.toBlob(r, "image/jpeg", 0.95));
  return buildPdf(new Uint8Array(await jblob.arrayBuffer()), canvas.width, canvas.height, dpi);
}
function canvasToTiff(canvas, dpi) {
  const ctx = canvas.getContext("2d");
  const id = ctx.getImageData(0, 0, canvas.width, canvas.height);
  return new Blob([encodeTiff(id, dpi)], { type: "image/tiff" });
}

// Lookup table for CRC-32.
const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c >>> 0;
  }
  return t;
})();
// CRC-32 checksum of a byte array.
function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}
// Inserts a pHYs chunk with the DPI right after the PNG header chunk.
function setPngDpi(bytes, dpi) {
  const ppm = Math.round(dpi / 0.0254);
  const phys = new Uint8Array(21);
  const dv = new DataView(phys.buffer);
  dv.setUint32(0, 9);
  phys[4] = 0x70; phys[5] = 0x48; phys[6] = 0x59; phys[7] = 0x73;
  dv.setUint32(8, ppm); dv.setUint32(12, ppm); phys[16] = 1;
  dv.setUint32(17, crc32(phys.subarray(4, 17)));
  const pos = 33;
  const out = new Uint8Array(bytes.length + 21);
  out.set(bytes.subarray(0, pos), 0);
  out.set(phys, pos);
  out.set(bytes.subarray(pos), pos + 21);
  return out;
}
// Sets the DPI fields of a JFIF APP0 header when present.
function setJpegDpi(bytes, dpi) {
  if (bytes[2] === 0xff && bytes[3] === 0xe0) {
    bytes[13] = 1;
    bytes[14] = (dpi >> 8) & 255; bytes[15] = dpi & 255;
    bytes[16] = (dpi >> 8) & 255; bytes[17] = dpi & 255;
  }
  return bytes;
}

// Writes a minimal PDF whose page size matches the image at the given DPI.
function buildPdf(jpeg, pw, ph, dpi) {
  const enc = (s) => new TextEncoder().encode(s);
  const W = ((pw / dpi) * 72).toFixed(2);
  const H = ((ph / dpi) * 72).toFixed(2);
  const parts = [];
  let offset = 0;
  const offs = [];
  const push = (u) => { parts.push(u); offset += u.length; };
  const obj = (n, body) => { offs[n] = offset; push(enc(`${n} 0 obj\n${body}\nendobj\n`)); };
  push(enc("%PDF-1.3\n"));
  obj(1, "<</Type/Catalog/Pages 2 0 R>>");
  obj(2, "<</Type/Pages/Kids[3 0 R]/Count 1>>");
  obj(3, `<</Type/Page/Parent 2 0 R/MediaBox[0 0 ${W} ${H}]/Resources<</XObject<</Im0 4 0 R>>>>/Contents 5 0 R>>`);
  offs[4] = offset;
  push(enc(`4 0 obj\n<</Type/XObject/Subtype/Image/Width ${pw}/Height ${ph}/ColorSpace/DeviceRGB/BitsPerComponent 8/Filter/DCTDecode/Length ${jpeg.length}>>\nstream\n`));
  push(jpeg);
  push(enc("\nendstream\nendobj\n"));
  const content = `q ${W} 0 0 ${H} 0 0 cm /Im0 Do Q`;
  obj(5, `<</Length ${content.length}>>\nstream\n${content}\nendstream`);
  const xrefPos = offset;
  let xref = "xref\n0 6\n0000000000 65535 f \n";
  for (let i = 1; i <= 5; i++) xref += String(offs[i]).padStart(10, "0") + " 00000 n \n";
  push(enc(xref));
  push(enc(`trailer\n<</Size 6/Root 1 0 R>>\nstartxref\n${xrefPos}\n%%EOF`));
  const total = parts.reduce((a, p) => a + p.length, 0);
  const out = new Uint8Array(total);
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return new Blob([out], { type: "application/pdf" });
}

// Writes a baseline little-endian TIFF: one RGB strip with resolution tags.
function encodeTiff(img, dpi) {
  const { width: w, height: h, data } = img;
  const nTags = 12;
  const ifdStart = 8;
  const ifdEnd = ifdStart + 2 + nTags * 12 + 4;
  const bpsOff = ifdEnd;
  const xresOff = bpsOff + 6;
  const yresOff = xresOff + 8;
  const stripOff = yresOff + 8;
  const stripBytes = w * h * 3;
  const total = stripOff + stripBytes;
  const buf = new ArrayBuffer(total);
  const dv = new DataView(buf);
  const u8 = new Uint8Array(buf);

  dv.setUint16(0, 0x4949, true); dv.setUint16(2, 42, true); dv.setUint32(4, ifdStart, true);
  dv.setUint16(ifdStart, nTags, true);
  let p = ifdStart + 2;
  const tag = (id, type, count, value) => {
    dv.setUint16(p, id, true); dv.setUint16(p + 2, type, true);
    dv.setUint32(p + 4, count, true); dv.setUint32(p + 8, value, true); p += 12;
  };

  tag(256, 4, 1, w);
  tag(257, 4, 1, h);
  tag(258, 3, 3, bpsOff);
  tag(259, 3, 1, 1);
  tag(262, 3, 1, 2);
  tag(273, 4, 1, stripOff);
  tag(277, 3, 1, 3);
  tag(278, 4, 1, h);
  tag(279, 4, 1, stripBytes);
  tag(282, 5, 1, xresOff);
  tag(283, 5, 1, yresOff);
  tag(296, 3, 1, 2);
  dv.setUint32(p, 0, true);

  dv.setUint16(bpsOff, 8, true); dv.setUint16(bpsOff + 2, 8, true); dv.setUint16(bpsOff + 4, 8, true);
  dv.setUint32(xresOff, dpi, true); dv.setUint32(xresOff + 4, 1, true);
  dv.setUint32(yresOff, dpi, true); dv.setUint32(yresOff + 4, 1, true);

  let o = stripOff;
  for (let i = 0; i < data.length; i += 4) { u8[o++] = data[i]; u8[o++] = data[i + 1]; u8[o++] = data[i + 2]; }
  return u8;
}
