"use client";

// SVG charts for the result and QC pages: ROC and PR curves, importance, SHAP and LIME,
// QC plots, set comparisons, multi-class and survival charts, and feature-overlap plots.
// Charts read the journal theme, color overrides and time unit from React contexts.

import { createContext, useContext, useId, useState } from "react";
import { predictiveValuesAt } from "@/lib/data";

// ---- Colors and themes ----
// Parses "#rrggbb" into [r, g, b].
function hexToRgb(h) { const m = /^#?([0-9a-f]{6})$/i.exec(h || ""); if (!m) return [0, 0, 0]; const n = parseInt(m[1], 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255]; }
// Blends two hex colors; t = 0 gives `from`, t = 1 gives `to`.
function mixHex(from, to, t) { const a = hexToRgb(from), b = hexToRgb(to); const k = Math.max(0, Math.min(1, t)); return `rgb(${a.map((x, i) => Math.round(x + (b[i] - x) * k)).join(",")})`; }

// Default brand and accent colors.
export const BRAND = "#1E40AF";
export const ACCENT = "#B45309";

// Color palettes in the style of common journals.
export const JOURNAL_PALETTES = {
  generic: ["#4E79A7", "#F28E2B", "#E15759", "#76B7B2", "#59A14F", "#EDC948", "#B07AA1", "#FF9DA7"],
  nature: ["#E64B35", "#4DBBD5", "#00A087", "#3C5488", "#F39B7F", "#8491B4", "#91D1C2"],
  jama: ["#374E55", "#DF8F44", "#00A1D5", "#B24745", "#79AF97", "#6A6599", "#80796B"],
  lancet: ["#00468B", "#ED0000", "#42B540", "#0099B4", "#925E9F", "#FDAF91", "#AD002A"],
  nejm: ["#BC3C29", "#0072B5", "#E18727", "#20854E", "#7876B1", "#6F99AD", "#FFDC91", "#EE4C97"],
};

// Journal styles: palette, line width, grid, axis spines, bar edges and italic p.
export const JOURNAL_THEMES = {
  generic: { colors: JOURNAL_PALETTES.generic, lineWidth: 1.2, grid: true, despine: false, barEdge: "#ffffff", barEdgeW: 0.5, italicP: false },
  nature: { colors: JOURNAL_PALETTES.nature, lineWidth: 1.2, grid: false, despine: true, barEdge: "none", barEdgeW: 0, italicP: true },
  jama: { colors: JOURNAL_PALETTES.jama, lineWidth: 1.0, grid: false, despine: true, barEdge: "#000000", barEdgeW: 0.5, italicP: true },
  lancet: { colors: JOURNAL_PALETTES.lancet, lineWidth: 1.2, grid: true, despine: true, barEdge: "#00468B", barEdgeW: 0.5, italicP: false },
  nejm: { colors: JOURNAL_PALETTES.nejm, lineWidth: 1.0, grid: false, despine: true, barEdge: "#000000", barEdgeW: 0.5, italicP: false },
};
// Theme for an id, falling back to the generic theme.
export const themeFor = (id) => JOURNAL_THEMES[id] || JOURNAL_THEMES.generic;
export const paletteFor = (id) => themeFor(id).colors;
// Current chart theme, provided by the page.
export const PaletteCtx = createContext(null);
const useChartTheme = () => useContext(PaletteCtx);
const usePalette = () => useContext(PaletteCtx)?.colors ?? null;

// ---- Shared helpers ----
// Fixed-size SVG inside a horizontally scrollable wrapper.
function ChartSvg({ w, h, children }) {
  return (
    <div className="chart-scroll scroll-x">
      <svg viewBox={`0 0 ${w} ${h}`} width={w} height={h} className="chart-svg">{children}</svg>
    </div>
  );
}

const monoW = (names, fontSize) => Math.ceil(Math.max(1, ...names.map((s) => String(s ?? "").length)) * fontSize * 0.6);

// Per-figure color overrides chosen by the user.
export const PlotColorsCtx = createContext(null);

// True when the plots show one held-out test set (optimal panel search) rather than several CV test folds.
export const HeldOutCtx = createContext(false);
const useHeldOut = () => useContext(HeldOutCtx);

// Time unit for survival axes.
export const TimeUnitCtx = createContext({ label: "days", abbr: "d" });
const useTimeUnit = () => useContext(TimeUnitCtx) || { label: "days", abbr: "d" };
const usePlotColors = () => useContext(PlotColorsCtx);
const lw = (theme, base) => (theme ? theme.lineWidth * 2 : base);

// p-value as text: three decimals, or "< 0.001".
export const fmtP = (p) => (p == null || !Number.isFinite(Number(p)) ? "—" : p < 0.001 ? "< 0.001" : Number(p).toFixed(3));

// Legend drawn inside an SVG plot, so it stays with the figure when exported: one row per item with a
// line or dot swatch, on a light background. (x, y) is the corner given by `anchor` ("br", "bl", "tr", "tl").
// Width and height of an SvgLegend with these items.
function legendSize(items, fontSize = 10) {
  const rowH = fontSize + 4, sw = 14, padX = 6, padY = 4;
  return { w: Math.ceil(Math.max(...items.map((it) => String(it.text).length)) * fontSize * 0.56) + sw + padX * 3, h: items.length * rowH + padY * 2 };
}
// Finds a place inside the plot area [x0, y0, x1, y1] where a legend of size {w, h} covers no point of `pts`
// (pixels): scans positions on a small grid, closest to the bottom-right corner first. Returns
// { x, y, anchor: "tl" } for that top-left corner, or null when no place is free.
function freeSpot(pts, size, [x0, y0, x1, y1], m = 4) {
  const free = (lx, ly) => !pts.some(([px, py]) => px >= lx - 3 && px <= lx + size.w + 3 && py >= ly - 3 && py <= ly + size.h + 3);
  const cand = [];
  for (let lx = x1 - m - size.w; lx >= x0 + m; lx -= 6)
    for (let ly = y1 - m - size.h; ly >= y0 + m; ly -= 6) cand.push([lx, ly, (x1 - m - size.w - lx) + (y1 - m - size.h - ly)]);
  cand.sort((a, b) => a[2] - b[2]);
  const hit = cand.find(([lx, ly]) => free(lx, ly));
  return hit ? { x: hit[0], y: hit[1], anchor: "tl" } : null;
}
// Points every few pixels along a polyline, so a legend cannot sit between two far-apart vertices.
function densify(line, step = 4) {
  const out = [];
  for (let k = 0; k < line.length; k++) {
    out.push(line[k]);
    if (k) {
      const [ax, ay] = line[k - 1], [bx, by] = line[k], n = Math.ceil(Math.hypot(bx - ax, by - ay) / step);
      for (let t = 1; t < n; t++) out.push([ax + ((bx - ax) * t) / n, ay + ((by - ay) * t) / n]);
    }
  }
  return out;
}
// Tries legend variants ([{ items, fontSize }], fullest first) and returns the first that fits inside the plot
// without touching `pts`, with its spot; otherwise the first variant with spot null (drawn below the plot).
function fitLegend(variants, pts, area) {
  for (const v of variants) {
    const size = legendSize(v.items, v.fontSize);
    const spot = freeSpot(pts, size, area);
    if (spot) return { ...v, size, spot };
  }
  return { ...variants[0], size: legendSize(variants[0].items, variants[0].fontSize), spot: null };
}
function SvgLegend({ x, y, items, anchor = "br", fontSize = 10 }) {
  const rowH = fontSize + 4, sw = 14, padX = 6, padY = 4;
  const { w, h } = legendSize(items, fontSize);
  const x0 = anchor.includes("r") ? x - w : x, y0 = anchor.includes("b") ? y - h : y;
  return (
    <g>
      {items.map((it, i) => {
        const cy = y0 + padY + i * rowH + rowH / 2;
        return (
          <g key={i}>
            {it.header || it.noSwatch ? null : it.box ? <rect x={x0 + padX} y={cy - 4} width={sw} height={8} rx="2" fill={it.color} fillOpacity={it.opacity ?? 1} />
              : <line x1={x0 + padX} y1={cy} x2={x0 + padX + sw} y2={cy} stroke={it.color} strokeWidth={it.dash ? 2 : 2.4} strokeDasharray={it.dash || undefined} />}
            <text x={x0 + padX * 2 + sw} y={cy + fontSize * 0.36} fontSize={fontSize} fontWeight={it.header ? "700" : "400"} fill="#334155" className="tnum" style={{ whiteSpace: "pre" }}>{it.text}</text>
          </g>
        );
      })}
    </g>
  );
}

// "value ± sd" when an SD is available, otherwise just the value.
const withSd = (v, sd, d = 2) => (sd != null && Number.isFinite(Number(sd)) ? `${v.toFixed(d)} ± ${Number(sd).toFixed(d)}` : v.toFixed(d));

// Resamples an ROC curve at n+1 evenly spaced FPR values, adding the (0,0) and (1,1) ends.
function interpolateRoc(points, n = 100) {
  const raw = (points || [])
    .map((p) => [Number(p[0]), Number(p[1])])
    .filter(([x, y]) => Number.isFinite(x) && Number.isFinite(y))
    .sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  if (!raw.length) return [];
  const pts = raw[0][0] > 0 || raw[0][1] > 0 ? [[0, 0], ...raw] : raw.slice();
  if (pts[pts.length - 1][0] < 1 || pts[pts.length - 1][1] < 1) pts.push([1, 1]);
  return Array.from({ length: n + 1 }, (_, i) => {
    const x = i / n;
    let j = 1;
    while (j < pts.length && pts[j][0] < x) j += 1;
    const lo = pts[Math.max(0, j - 1)];
    const hi = pts[Math.min(j, pts.length - 1)];
    const span = hi[0] - lo[0];
    const y = span > 0 ? lo[1] + ((x - lo[0]) / span) * (hi[1] - lo[1]) : Math.max(lo[1], hi[1]);
    return [x, Math.max(0, Math.min(1, y))];
  });
}

// ---- Classification charts ----
// ROC curve with AUC label, diagonal reference and a ± band (per-point SD, or a fixed band).
export function RocCurve({ auc, aucSd, title, size = 280, showBand = true, points, titleSize = 13 }) {
  const theme = useChartTheme();
  const col = usePlotColors()?.[0] ?? BRAND;
  const pad = 40;
  const inner = size - pad * 2;
  const TICKS = [0, 0.2, 0.4, 0.6, 0.8, 1];

  const pts = points && points.length ? interpolateRoc(points, 100) : [];
  const X = (x) => pad + x * inner;
  const Y = (y) => size - pad - y * inner;
  const line = pts.map((p) => `${X(p[0])},${Y(p[1])}`).join(" ");

  const real = points && points.length && points.every((p) => Number.isFinite(Number(p[2])));
  showBand = showBand && !!real;
  const bandPts = real ? points.map((p) => [Number(p[0]), Number(p[1]), Number(p[2])]) : [];
  const upper = bandPts.map((p) => `${X(p[0])},${Y(Math.min(1, p[1] + p[2]))}`);
  const lower = bandPts.map((p) => `${X(p[0])},${Y(Math.max(0, p[1] - p[2]))}`).reverse();
  const band = [...upper, ...lower].join(" ");

  return (
    <ChartSvg w={size} h={size}>

      {(!theme || !theme.despine)
        ? <rect x={pad} y={pad} width={inner} height={inner} fill="none" stroke="#e2e8f0" />
        : <><line x1={pad} y1={pad} x2={pad} y2={size - pad} stroke="#cbd5e1" /><line x1={pad} y1={size - pad} x2={size - pad} y2={size - pad} stroke="#cbd5e1" /></>}
      {(!theme || theme.grid) && [0.2, 0.4, 0.6, 0.8].map((g) => (
        <g key={g}>
          <line x1={X(g)} y1={pad} x2={X(g)} y2={size - pad} stroke="#f1f5f9" />
          <line x1={pad} y1={Y(g)} x2={size - pad} y2={Y(g)} stroke="#f1f5f9" />
        </g>
      ))}

      {TICKS.map((t) => (
        <g key={`t${t}`}>
          <text x={X(t)} y={size - pad + 13} textAnchor="middle" fontSize="9.5" fill="#94a3b8" className="tnum">{t.toFixed(1)}</text>
          <text x={pad - 5} y={Y(t) + 3} textAnchor="end" fontSize="9.5" fill="#94a3b8" className="tnum">{t.toFixed(1)}</text>
        </g>
      ))}

      <line x1={X(0)} y1={Y(0)} x2={X(1)} y2={Y(1)} stroke="#cbd5e1" strokeDasharray="4 4" />
      {showBand && <polygon points={band} fill={col} opacity="0.12" />}
      <polyline points={line} fill="none" stroke={col} strokeWidth={lw(theme, 2.4)} strokeLinejoin="round" strokeLinecap="round">
        <title>{`AUC ${withSd(auc, aucSd, 3)}`}</title>
      </polyline>

      <text x={size / 2} y={size - 8} textAnchor="middle" fontSize="12.5" fill="#64748b">
        False Positive Rate
      </text>
      <text
        x={13}
        y={size / 2}
        textAnchor="middle"
        fontSize="12.5"
        fill="#64748b"
        transform={`rotate(-90 13 ${size / 2})`}
      >
        True Positive Rate
      </text>
      {title && (
        <text x={size / 2} y={pad - 12} textAnchor="middle" fontSize={titleSize} fontWeight="700" fill="#0f172a">
          {title}
        </text>
      )}
      <text x={X(0.97)} y={Y(0.06)} textAnchor="end" fontSize="12.5" fontWeight="700" fill="#0f172a" className="tnum">
        AUC {withSd(auc, aucSd)}{useHeldOut() ? " (held-out)" : ""}
      </text>
    </ChartSvg>
  );
}

// Horizontal bars of the top features by importance score.
export function ImportanceBars({ items, n = 12, color, barW = 320 }) {
  const theme = useChartTheme();
  const barColor = usePlotColors()?.[0] ?? color ?? ACCENT;
  const edge = theme && theme.barEdge !== "none" ? theme.barEdge : "none";
  const edgeW = theme ? theme.barEdgeW : 0;
  const top = items.slice(0, n);
  const max = top[0]?.score || 100;
  const rowH = 28;

  const fontSize = 12, padL = 2;
  const labelW = padL + monoW(top.map((f) => f.name), fontSize);
  const valW = 34;
  const barX = labelW + 12;
  const barH = 15;
  const barMax = barW;
  const width = barX + barMax + valW + 4;
  const H = top.length * rowH + 8;
  return (
    <ChartSvg w={width} h={H}>
      {top.map((f, i) => {
        const y = i * rowH + rowH / 2 + 2;
        const bw = Math.max(1, (f.score / max) * barMax);
        return (
          <g key={f.name}>
            <text x={padL} y={y + 4.5} textAnchor="start" fontSize={fontSize} className="font-mono" fill="#334155">
              {f.name}<title>{f.name}</title>
            </text>
            <rect x={barX} y={y - barH / 2} width={barMax} height={barH} rx="3" fill="#f1f5f9" />
            <rect className="svg-dot" x={barX} y={y - barH / 2} width={bw} height={barH} rx="3" fill={barColor} stroke={edge} strokeWidth={edgeW}>
              <title>{`${f.name}: ${f.score}`}</title>
            </rect>
            <text x={width - 2} y={y + 4.5} textAnchor="end" fontSize="12" fill="#64748b" className="tnum">
              {Math.round(f.score)}
            </text>
          </g>
        );
      })}
    </ChartSvg>
  );
}

// Bars of mean |SHAP| per feature (shap's bar plot), in the beeswarm's order, with an axis title.
// Next to a beeswarm, pass its row geometry (SHAP_ROWS) so each bar lines up with its row of dots.
export function ShapMeanBars({ rows, label = "Mean |SHAP value|", barW = 320, rowH = 26, topPad = 2 }) {
  const barColor = usePlotColors()?.[0] ?? ACCENT;
  const max = Math.max(1e-12, ...rows.map((r) => r.mean_abs || 0));
  const fontSize = 12, padL = 2, barH = 15;
  const labelW = padL + monoW(rows.map((f) => f.name), fontSize);
  const barX = labelW + 12, valW = 52;
  const width = barX + barW + valW + 4;
  const H = topPad + rows.length * rowH + 28;
  const fmt = (v) => (v >= 10 ? v.toFixed(1) : v >= 0.1 ? v.toFixed(2) : v.toPrecision(2));
  return (
    <ChartSvg w={width} h={H}>
      {rows.map((f, i) => {
        const y = topPad + i * rowH + rowH / 2;
        const bw = Math.max(1, ((f.mean_abs || 0) / max) * barW);
        return (
          <g key={f.name}>
            <text x={padL} y={y + 4.5} fontSize={fontSize} className="font-mono" fill="#334155">{f.name}<title>{f.name}</title></text>
            <rect className="svg-dot" x={barX} y={y - barH / 2} width={bw} height={barH} rx="3" fill={barColor}>
              <title>{`${f.name}: mean |SHAP| ${fmt(f.mean_abs || 0)}`}</title>
            </rect>
            <text x={barX + bw + 5} y={y + 4.5} fontSize="11" fill="#64748b" className="tnum">{fmt(f.mean_abs || 0)}</text>
          </g>
        );
      })}
      <text x={barX + barW / 2} y={H - 6} textAnchor="middle" fontSize="12" fill="#64748b">{label}</text>
    </ChartSvg>
  );
}

// Stacked bars of mean |SHAP| per class for the top features (multi-class), with a class legend.
export function ShapClassBars({ rows, classes, n = 12, barW = 320 }) {
  const ov = usePlotColors();
  const col = (k) => ov?.[k] || classes[k]?.color || "#64748b";
  const top = rows.slice(0, n);
  const max = Math.max(1e-12, ...top.map((r) => r.total));
  const rowH = 26, fontSize = 12, padL = 2, barH = 15;
  const labelW = padL + monoW(top.map((f) => f.name), fontSize);
  const barX = labelW + 12, valW = 48;
  const width = barX + barW + valW + 4;
  const legendY = top.length * rowH + 16;
  const H = legendY + 18;
  const fmt = (v) => (v >= 10 ? v.toFixed(1) : v >= 0.1 ? v.toFixed(2) : v.toPrecision(2));
  let lx = barX;
  return (
    <ChartSvg w={width} h={H}>
      {top.map((f, i) => {
        const y = i * rowH + rowH / 2 + 2;
        let x = barX;
        return (
          <g key={f.name}>
            <text x={padL} y={y + 4.5} fontSize={fontSize} className="font-mono" fill="#334155">{f.name}<title>{f.name}</title></text>
            {f.by_class.map((v, k) => {
              const w = (v / max) * barW, x0 = x;
              x += w;
              return (
                <rect key={k} className="svg-dot" x={x0} y={y - barH / 2} width={Math.max(0, w)} height={barH} fill={col(k)}>
                  <title>{`${f.name} · ${classes[k]?.name}: mean |SHAP| ${fmt(v)}`}</title>
                </rect>
              );
            })}
            <text x={width - 2} y={y + 4.5} textAnchor="end" fontSize="11" fill="#64748b" className="tnum">{fmt(f.total)}</text>
          </g>
        );
      })}
      {classes.map((c, k) => {
        const x = lx; lx += 22 + c.name.length * 6.6;
        return (
          <g key={c.name}>
            <rect x={x} y={legendY - 8} width={10} height={10} rx={2} fill={col(k)} />
            <text x={x + 14} y={legendY + 1} fontSize="11" fill="#334155">{c.name}</text>
          </g>
        );
      })}
    </ChartSvg>
  );
}

// SHAP colors for high and low feature values.
export const SHAP_HIGH = "#ef4444", SHAP_LOW = "#3b82f6";
// Row height and top margin of the beeswarm, shared with bars drawn beside it.
export const SHAP_ROWS = { rowH: 30, topPad: 10 };
// SHAP beeswarm: one row per feature, dots placed by SHAP value and colored by feature value.
export function ShapBeeswarm({ rows, plotW = 400, unit, labelNames }) {
  const ov = usePlotColors();
  const hi = ov?.[0] ?? SHAP_HIGH, lo = ov?.[1] ?? SHAP_LOW;
  const shapColor = (v) => mixHex(lo, hi, v);
  const gradId = `shapgrad-${useId()}`;
  const padL = 2, labelFont = 11, legendW = 52, rowH = SHAP_ROWS.rowH, r = 2.6;
  const labelW = padL + monoW(labelNames || rows.map((rw) => rw.name), labelFont) + 14;
  const plotL = labelW, plotR = plotL + plotW;
  const width = plotR + 8 + legendW;
  const mid = (plotL + plotR) / 2;
  let maxAbs = 0;
  rows.forEach((rw) => rw.dots.forEach((d) => { maxAbs = Math.max(maxAbs, Math.abs(d.x)); }));
  if (!maxAbs) maxAbs = 0.1;
  const scale = (plotR - plotL) / 2 / maxAbs;
  const topPad = SHAP_ROWS.topPad;
  const H = rows.length * rowH + topPad + 24;
  const binW = 2 * r;
  return (
    <ChartSvg w={width} h={H}>
      <defs>
        <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor={hi} /><stop offset="100%" stopColor={lo} />
        </linearGradient>
      </defs>
      <line x1={mid} y1={topPad} x2={mid} y2={rows.length * rowH + topPad} stroke="#cbd5e1" strokeDasharray="3 3" />
      {rows.map((rw, ri) => {
        const cy = topPad + ri * rowH + rowH / 2;
        const dots = rw.dots.map((d) => ({ px: mid + Math.max(-maxAbs, Math.min(maxAbs, d.x)) * scale, v: d.v, x: d.x }));
        const bins = {};
        dots.forEach((d) => { const b = Math.round(d.px / binW); (bins[b] = bins[b] || []).push(d); });
        const nodes = [];
        Object.values(bins).forEach((arr) => {
          arr.sort((a, b) => a.v - b.v);
          arr.forEach((d, i) => {
            const off = (i - (arr.length - 1) / 2) * (binW * 0.9);
            nodes.push({ px: d.px, v: d.v, x: d.x, y: cy + Math.max(-rowH / 2 + 3, Math.min(rowH / 2 - 3, off)) });
          });
        });
        return (
          <g key={rw.name}>
            <text x={padL} y={cy + 4} textAnchor="start" fontSize={labelFont} className="font-mono" fill="#334155">
              {rw.name}
            </text>
            {nodes.map((d, i) => (
              <circle key={i} className="svg-dot" cx={d.px} cy={d.y} r={r} fill={shapColor(d.v)} opacity="0.85">
                <title>{`${rw.name} · value ${d.v.toFixed(2)} · SHAP ${d.x >= 0 ? "+" : ""}${d.x.toFixed(3)}`}</title>
              </circle>
            ))}
          </g>
        );
      })}
      <text x={mid} y={H - 5} textAnchor="middle" fontSize="12.5" fill="#64748b">{unit ? `← lowers   SHAP value (${unit})   raises →` : "← lowers   SHAP value   raises →"}</text>
      <rect x={width - 30} y={topPad + 16} width={9} height={Math.max(10, rows.length * rowH - 32)} rx="2" fill={`url(#${gradId})`} />
      <text x={width - 25.5} y={topPad + 11} textAnchor="middle" fontSize="10" fill="#94a3b8">High</text>
      <text x={width - 25.5} y={rows.length * rowH + topPad - 4} textAnchor="middle" fontSize="10" fill="#94a3b8">Low</text>
    </ChartSvg>
  );
}

// LIME explanation for one sample: signed feature weights as bars around zero, green where the
// condition supports the explained class and red where it is against it, under optional header lines.
export function LimeExplanation({ rows, plotW = 360, head = [] }) {
  const padL = 2, labelFont = 12.5, rowH = 34, headH = head.length ? head.length * 19 + 10 : 0, topPad = 8 + headH, botPad = 62;
  const labelW = padL + monoW(rows.map((d) => d.label), labelFont) + 16;
  const plotL = labelW, plotR = plotL + plotW;
  const headW = Math.max(0, ...head.map((line, i) => line.reduce((a, [t]) => a + t.length, 0) * 6.6));
  const width = Math.max(plotR + 54, padL + headW + 8);
  const zero = (plotL + plotR) / 2, half = (plotR - plotL) / 2;
  let maxAbs = 0;
  rows.forEach((d) => { maxAbs = Math.max(maxAbs, Math.abs(d.w)); });
  if (!maxAbs) maxAbs = 1;
  const scale = half / maxAbs;

  const dp = Math.max(2, Math.min(4, Math.ceil(-Math.log10(maxAbs)) + 1));
  const H = rows.length * rowH + topPad + botPad;
  const POS = "#16a34a", NEG = "#dc2626";
  const ticks = [-maxAbs, -maxAbs / 2, 0, maxAbs / 2, maxAbs];
  return (
    <ChartSvg w={width} h={H}>
      {head.map((line, i) => (
        <text key={`h${i}`} x={padL} y={16 + i * 19} fontSize="12.5" fill="#475569">
          {line.map(([t, st], j) => <tspan key={j} fontWeight={st ? 700 : undefined} fill={st === "red" ? "#dc2626" : st ? "#0f172a" : undefined}>{t}</tspan>)}
        </text>
      ))}
      {ticks.map((t, i) => {
        const x = zero + t * scale;
        return (
          <g key={i}>
            <line x1={x} y1={topPad} x2={x} y2={topPad + rows.length * rowH} stroke={Math.abs(t) < 1e-9 ? "#94a3b8" : "#eef2f7"} />
            <text x={x} y={topPad + rows.length * rowH + 16} textAnchor="middle" fontSize="12" fill="#94a3b8" className="tnum">{t.toFixed(dp)}</text>
          </g>
        );
      })}
      {rows.map((d, i) => {
        const cy = topPad + i * rowH + rowH / 2;
        const w = Math.max(-maxAbs, Math.min(maxAbs, d.w));
        const bx = zero + Math.min(0, w) * scale;
        const bw = Math.max(1.5, Math.abs(w) * scale);
        const vLeft = w >= 0;
        return (
          <g key={i}>
            <text x={padL} y={cy + 4.5} textAnchor="start" fontSize={labelFont} className="font-mono" fill="#334155">
              {d.label}
            </text>
            <rect className="svg-dot" x={bx} y={cy - rowH * 0.34} width={bw} height={rowH * 0.68} rx="3" fill={w >= 0 ? POS : NEG}>
              <title>{`${d.label} · weight ${d.w >= 0 ? "+" : ""}${d.w.toFixed(Math.max(3, dp))}`}</title>
            </rect>
            <text x={vLeft ? bx + bw + 5 : bx - 5} y={cy + 4} textAnchor={vLeft ? "start" : "end"}
              fontSize="11.5" className="tnum" fill={w >= 0 ? POS : NEG}>
              {`${d.w >= 0 ? "+" : ""}${d.w.toFixed(dp)}`}
            </text>
          </g>
        );
      })}
      <text x={zero} y={H - 26} textAnchor="middle" fontSize="12.5" fill="#64748b">Local surrogate contribution</text>
      <rect x={zero - 86} y={H - 15} width={14} height={10} rx="2" fill={POS} />
      <text x={zero - 68} y={H - 6} fontSize="12" fill="#334155">Support</text>
      <rect x={zero + 6} y={H - 15} width={14} height={10} rx="2" fill={NEG} />
      <text x={zero + 24} y={H - 6} fontSize="12" fill="#334155">Against</text>
    </ChartSvg>
  );
}

// ---- QC charts ----
// HTML legend of class colors.
function QcLegend({ classes, colors }) {
  return (
    <div className="mt-1 flex flex-wrap justify-center gap-4 text-xs text-ink-soft">
      {classes.map((c, i) => (
        <span key={c} className="inline-flex items-center gap-1.5">
          <span className="inline-block h-2.5 w-2.5 rounded-full" style={{ background: colors[i] }} /> {c}
        </span>
      ))}
    </div>
  );
}

function niceTicks(lo, hi, n = 5) {
  const raw = (hi - lo) / n, mag = 10 ** Math.floor(Math.log10(raw || 1));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((v) => v >= raw) || raw;
  const out = [];
  for (let g = Math.ceil(lo / step) * step; g <= hi + 1e-9; g += step) out.push(+g.toFixed(6));
  return out;
}

// Ticks for a time axis from 0 to the horizon.
const timeTicks = (horizon) => niceTicks(0, horizon, 4);

// Class legend drawn in SVG, wrapped over rows to fit the width (included in exports).
export function QcLegendSvg({ classes, colors, width = 460 }) {
  const items = classes.map((c, i) => ({ c, col: colors[i], w: 22 + String(c).length * 6.6 }));
  const rows = [];
  items.forEach((it) => {
    const row = rows[rows.length - 1];
    if (row && row.w + it.w + 14 <= width - 16) { row.items.push(it); row.w += it.w + 14; } else rows.push({ items: [it], w: it.w });
  });
  return (
    <ChartSvg w={width} h={rows.length * 20 + 8}>
      {rows.map((row, r) => {
        let x = (width - row.w) / 2;
        return row.items.map((it) => {
          const x0 = x; x += it.w + 14;
          return (
            <g key={it.c}>
              <circle cx={x0 + 5} cy={14 + r * 20} r={5} fill={it.col} />
              <text x={x0 + 15} y={18 + r * 20} fontSize="11.5" fill="#475569">{it.c}</text>
            </g>
          );
        });
      })}
    </ChartSvg>
  );
}
// Class legend in HTML, or in SVG when the figure will be exported.
const Legend = ({ data, svgLegend, width }) => (svgLegend
  ? <QcLegendSvg classes={data.classes} colors={data.colors} width={width} />
  : <QcLegend classes={data.classes} colors={data.colors} />);

// Bar chart of samples per class with percentages and the imbalance ratio.
export function ClassBalanceSvg({ classes, width = 460 }) {
  const H = 250, top = 26, base = 190;
  const total = classes.reduce((s, c) => s + c.n, 0) || 1;
  const maxN = Math.max(1, ...classes.map((c) => c.n));
  const ratio = maxN / Math.max(1, Math.min(...classes.map((c) => c.n)));
  const slot = Math.min(110, (width - 40) / Math.max(1, classes.length)), x0 = (width - slot * classes.length) / 2, bw = Math.min(56, slot * 0.6);
  return (
    <ChartSvg w={width} h={H}>
      <line x1={x0 - 6} y1={base} x2={x0 + slot * classes.length + 6} y2={base} stroke="#cbd5e1" />
      {classes.map((c, i) => {
        const h = Math.max(3, (c.n / maxN) * (base - top - 16)), cx = x0 + slot * i + slot / 2;
        return (
          <g key={c.name}>
            <rect x={cx - bw / 2} y={base - h} width={bw} height={h} rx="3" fill={c.color} />
            <text x={cx} y={base - h - 6} textAnchor="middle" fontSize="12" fontWeight="600" fill="#0f172a">{c.n}</text>
            <text x={cx} y={base + 16} textAnchor="middle" fontSize="11.5" fill="#0f172a">{String(c.name).length > 16 ? `${String(c.name).slice(0, 15)}…` : c.name}</text>
            <text x={cx} y={base + 31} textAnchor="middle" fontSize="10.5" fill="#64748b">{Math.round((c.n / total) * 100)}%</text>
          </g>
        );
      })}
      <text x={width / 2} y={H - 6} textAnchor="middle" fontSize="10.5" fill="#64748b">Imbalance ratio {ratio.toFixed(1)}:1 (largest ÷ smallest class)</text>
    </ChartSvg>
  );
}

// PCA scatter of samples on PC1 and PC2, colored by group.
export function PcaPlot({ data, width = 460, svgLegend = false }) {
  const { points, varPC1, varPC2 } = data.pca;
  const H = 340, pad = 46;
  const xs = points.map((p) => p.x), ys = points.map((p) => p.y);
  const xmin = Math.min(...xs), xmax = Math.max(...xs), ymin = Math.min(...ys), ymax = Math.max(...ys);
  const mx = (xmax - xmin) * 0.12 || 0.1, my = (ymax - ymin) * 0.12 || 0.1;
  const sx = (v) => pad + ((v - (xmin - mx)) / ((xmax + mx) - (xmin - mx))) * (width - pad - 12);
  const sy = (v) => (H - pad) - ((v - (ymin - my)) / ((ymax + my) - (ymin - my))) * (H - pad - 14);
  return (
    <div>
      <ChartSvg w={width} h={H}>
        {[0.25, 0.5, 0.75].map((g) => (
          <g key={g}>
            <line x1={pad + g * (width - pad - 12)} y1={14} x2={pad + g * (width - pad - 12)} y2={H - pad} stroke="#f1f5f9" />
            <line x1={pad} y1={14 + g * (H - pad - 14)} x2={width - 12} y2={14 + g * (H - pad - 14)} stroke="#f1f5f9" />
          </g>
        ))}
        <line x1={pad} y1={H - pad} x2={width - 12} y2={H - pad} stroke="#cbd5e1" />
        <line x1={pad} y1={14} x2={pad} y2={H - pad} stroke="#cbd5e1" />
        {points.map((p, i) => (
          <circle key={i} className="svg-dot" cx={sx(p.x)} cy={sy(p.y)} r={5} fill={data.colors[p.ci]} opacity="0.85">
            <title>{`${p.id} · ${p.cls}`}</title>
          </circle>
        ))}
        <text x={(pad + width - 12) / 2} y={H - 10} textAnchor="middle" fontSize="11" fill="#64748b">PC1 ({varPC1}%)</text>
        <text x={14} y={(H - pad) / 2} textAnchor="middle" fontSize="11" fill="#64748b" transform={`rotate(-90 14 ${(H - pad) / 2})`}>PC2 ({varPC2}%)</text>
      </ChartSvg>
      <Legend data={data} svgLegend={svgLegend} width={width} />
    </div>
  );
}

// Per-sample density curves of the feature values, colored by group.
export function DensityLines({ data, width = 460, svgLegend = false }) {
  const H = 320, pad = 44;
  const all = data.density;
  const xmin = data.grid[0], xmax = data.grid[data.grid.length - 1];
  let ymax = 0; all.forEach((s) => s.points.forEach((p) => { ymax = Math.max(ymax, p.y); }));
  ymax *= 1.08;
  const sx = (v) => pad + ((v - xmin) / (xmax - xmin)) * (width - pad - 12);
  const sy = (v) => (H - pad) - (v / ymax) * (H - pad - 14);
  const path = (pts) => pts.map((p, i) => `${i ? "L" : "M"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ");
  return (
    <div>
      <ChartSvg w={width} h={H}>
        {niceTicks(xmin, xmax).map((g) => (
          <g key={g}>
            <line x1={sx(g)} y1={14} x2={sx(g)} y2={H - pad} stroke="#f1f5f9" />
            <text x={sx(g)} y={H - pad + 15} textAnchor="middle" fontSize="10.5" fill="#94a3b8">{g}</text>
          </g>
        ))}
        <line x1={pad} y1={H - pad} x2={width - 12} y2={H - pad} stroke="#cbd5e1" />
        {all.map((s, i) => <path key={i} d={path(s.points)} fill="none" stroke={data.colors[s.ci]} strokeWidth="1.1" opacity="0.7" />)}
        <text x={(pad + width - 12) / 2} y={H - 8} textAnchor="middle" fontSize="11" fill="#64748b">values</text>
        <text x={13} y={(H - pad) / 2} textAnchor="middle" fontSize="11" fill="#64748b" transform={`rotate(-90 13 ${(H - pad) / 2})`}>density</text>
      </ChartSvg>
      <Legend data={data} svgLegend={svgLegend} width={width} />
    </div>
  );
}

// One horizontal boxplot per sample; rows shrink to fit when `fit` is set, otherwise the plot scrolls.
export function SampleBoxplots({ data, width = 460, maxH = 460, fit = false, svgLegend = false }) {

  const rows = data.box;
  const rowH = fit ? Math.max(1.2, Math.min(20, (maxH - 16) / Math.max(1, rows.length))) : 20;
  const names = rowH >= 9, labelW = names ? 66 : 14, thin = rowH < 6;
  const vals = rows.flatMap((r) => [r.min, r.max, ...r.outliers]);
  const xmin = Math.min(...vals) - 0.3, xmax = Math.max(...vals) + 0.3;
  const H = rows.length * rowH + 16;
  const sx = (v) => labelW + ((v - xmin) / (xmax - xmin)) * (width - labelW - 12);
  const ticks = niceTicks(xmin, xmax);
  const scrolls = !fit && H > maxH;
  return (
    <div>
      {scrolls && <div className="mb-1.5 text-center text-xs text-ink-faint">All {rows.length} samples · scroll inside the plot to see them</div>}
      <div className={scrolls ? "overflow-y-auto overscroll-contain rounded-lg border border-slate-100" : undefined} style={scrolls ? { maxHeight: maxH, scrollbarGutter: "stable both-edges" } : undefined}>
        <ChartSvg w={width} h={H}>
          {ticks.map((g) => <line key={g} x1={sx(g)} y1={8} x2={sx(g)} y2={H - 8} stroke="#f1f5f9" />)}
          {rows.map((r, i) => {
            const cy = 8 + i * rowH + rowH / 2, hh = rowH * 0.32;
            return (
              <g key={r.id} className="svg-dot" style={{ opacity: 1 }}>
                <title>{`${r.id} · median ${r.med.toFixed(1)} · IQR ${r.q1.toFixed(1)}–${r.q3.toFixed(1)} · range ${r.min.toFixed(1)}–${r.max.toFixed(1)}`}</title>
                {names && <text x={labelW - 6} y={cy + 3.5} textAnchor="end" fontSize="10.5" className="font-mono" fill="#64748b">{r.id}</text>}
                <line x1={sx(r.min)} y1={cy} x2={sx(r.q1)} y2={cy} stroke="#94a3b8" strokeWidth={thin ? 0.5 : 1} />
                <line x1={sx(r.q3)} y1={cy} x2={sx(r.max)} y2={cy} stroke="#94a3b8" strokeWidth={thin ? 0.5 : 1} />
                {thin
                  ? <rect x={sx(r.q1)} y={cy - rowH * 0.42} width={sx(r.q3) - sx(r.q1)} height={rowH * 0.84} fill={data.colors[r.ci]} opacity="0.75" />
                  : <rect x={sx(r.q1)} y={cy - hh} width={sx(r.q3) - sx(r.q1)} height={hh * 2} fill="#fff" stroke={data.colors[r.ci]} strokeWidth="1.2" />}
                <line x1={sx(r.med)} y1={cy - (thin ? rowH * 0.5 : hh)} x2={sx(r.med)} y2={cy + (thin ? rowH * 0.5 : hh)} stroke={thin ? "#0f172a" : data.colors[r.ci]} strokeWidth={thin ? 0.9 : 1.6} />
                {!thin && r.outliers.map((o, j) => <circle key={j} cx={sx(o)} cy={cy} r={1.3} fill="#cbd5e1" />)}
              </g>
            );
          })}
        </ChartSvg>
      </div>

      <ChartSvg w={width} h={36}>
        <line x1={labelW} y1={4} x2={width - 12} y2={4} stroke="#cbd5e1" />
        {ticks.map((g) => <text key={g} x={sx(g)} y={17} textAnchor="middle" fontSize="10.5" fill="#94a3b8">{g}</text>)}
        <text x={(labelW + width - 12) / 2} y={32} textAnchor="middle" fontSize="10" fill="#64748b">values</text>
      </ChartSvg>
      <Legend data={data} svgLegend={svgLegend} width={width} />
    </div>
  );
}

// ---- Feature-set comparison ----
// Paired bars of the median AUC of set A and set B per model.
export function GroupedBars({ rows, labA, labB, width = 560 }) {
  const H = 220, pad = 40;
  const groupW = (width - pad * 2) / rows.length;
  const yFor = (v) => H - pad - ((v - 0.5) / 0.5) * (H - pad - 20);
  return (
    <ChartSvg w={width} h={H}>
      {[0.5, 0.6, 0.7, 0.8, 0.9, 1].map((g) => (
        <g key={g}>
          <line x1={pad} y1={yFor(g)} x2={width - pad} y2={yFor(g)} stroke="#f1f5f9" />
          <text x={pad - 6} y={yFor(g) + 3} textAnchor="end" fontSize="9" fill="#94a3b8" className="tnum">
            {g.toFixed(1)}
          </text>
        </g>
      ))}
      {rows.map((r, i) => {
        const x0 = pad + i * groupW + groupW * 0.18;
        const bw = groupW * 0.28;
        return (
          <g key={r.model}>
            <rect x={x0} y={yFor(r.medA)} width={bw} height={H - pad - yFor(r.medA)} fill={BRAND} rx="2" />
            <rect x={x0 + bw + 6} y={yFor(r.medB)} width={bw} height={H - pad - yFor(r.medB)} fill={ACCENT} rx="2" />
            <text x={x0 + bw} y={H - pad + 14} textAnchor="middle" fontSize="10" fill="#475569">
              {r.model}
            </text>
          </g>
        );
      })}

      <g>
        <rect x={pad} y={6} width={10} height={10} fill={BRAND} rx="2" />
        <text x={pad + 14} y={15} fontSize="10" fill="#475569">{labA}</text>
        <rect x={pad + 70} y={6} width={10} height={10} fill={ACCENT} rx="2" />
        <text x={pad + 84} y={15} fontSize="10" fill="#475569">{labB}</text>
      </g>
    </ChartSvg>
  );
}

// Box statistics plus the per-seed values, or null when no median is available.
const boxOf = (st, vals) => (st && st.median != null
  ? { min: st.min, q1: st.q1, med: st.median, q3: st.q3, max: st.max, vals: (vals || []).filter((x) => x != null) }
  : null);

// Paired boxplots of per-seed AUCs for set A and set B per model, with the seed points overlaid.
export function GroupedBoxplot({ rows, labA, labB, width = 560 }) {
  const ov = usePlotColors();
  const cA = ov?.[0] ?? BRAND, cB = ov?.[1] ?? ACCENT;
  const H = 260, pad = 42;
  const all = rows.flatMap((r) => [...(r.A || []), ...(r.B || [])]).filter((x) => x != null);
  let lo = all.length ? Math.min(...all) : 0.5, hi = all.length ? Math.max(...all) : 1;
  lo = Math.max(0, lo - 0.04); hi = Math.min(1, hi + 0.04);
  if (hi - lo < 0.08) { const c = (lo + hi) / 2; lo = Math.max(0, c - 0.05); hi = Math.min(1, c + 0.05); }
  const hasP = rows.some((r) => r.p != null && Number.isFinite(Number(r.p)));
  const top = hasP ? 40 : 20;
  const yFor = (v) => (H - pad) - ((v - lo) / (hi - lo)) * (H - pad - top);
  const groupW = (width - pad * 2) / rows.length;
  const grid = [];
  for (let g = Math.ceil(lo * 10) / 10; g <= hi + 1e-9; g += 0.1) grid.push(+g.toFixed(1));
  const box = (cx, bw, st, color, key) => {
    if (!st) return null;
    const jx = (i, n) => cx + (n > 1 ? (i / (n - 1) - 0.5) * bw * 0.5 : 0);
    return (
      <g key={key}>
        <line x1={cx} y1={yFor(st.max)} x2={cx} y2={yFor(st.q3)} stroke={color} strokeWidth="1.4" />
        <line x1={cx} y1={yFor(st.min)} x2={cx} y2={yFor(st.q1)} stroke={color} strokeWidth="1.4" />
        <line x1={cx - bw * 0.22} y1={yFor(st.max)} x2={cx + bw * 0.22} y2={yFor(st.max)} stroke={color} strokeWidth="1.4" />
        <line x1={cx - bw * 0.22} y1={yFor(st.min)} x2={cx + bw * 0.22} y2={yFor(st.min)} stroke={color} strokeWidth="1.4" />
        <rect x={cx - bw / 2} y={yFor(st.q3)} width={bw} height={Math.max(1, yFor(st.q1) - yFor(st.q3))} fill={color} fillOpacity="0.16" stroke={color} strokeWidth="1.4" rx="2" />
        <line x1={cx - bw / 2} y1={yFor(st.med)} x2={cx + bw / 2} y2={yFor(st.med)} stroke={color} strokeWidth="2.2" />
        {st.vals.map((v, i) => <circle key={i} cx={jx(i, st.vals.length)} cy={yFor(v)} r="2.6" fill={color} fillOpacity="0.85"><title>{`AUC ${v.toFixed(3)}`}</title></circle>)}
      </g>
    );
  };
  return (
    <ChartSvg w={width} h={H}>
      {grid.map((g) => (
        <g key={g}>
          <line x1={pad} y1={yFor(g)} x2={width - pad} y2={yFor(g)} stroke="#f1f5f9" />
          <text x={pad - 6} y={yFor(g) + 3} textAnchor="end" fontSize="9" fill="#94a3b8" className="tnum">{g.toFixed(1)}</text>
        </g>
      ))}
      {rows.map((r, i) => {
        const cx = pad + i * groupW + groupW / 2;
        const bw = Math.min(46, groupW * 0.3);
        return (
          <g key={r.model}>
            {box(cx - bw * 0.62, bw, boxOf(r.statA, r.A), cA, "A")}
            {box(cx + bw * 0.62, bw, boxOf(r.statB, r.B), cB, "B")}
            <text x={cx} y={H - pad + 15} textAnchor="middle" fontSize="10" fill="#475569">{r.model}</text>
            {r.p != null && Number.isFinite(Number(r.p)) && (
              <g>
                <line x1={cx - bw * 0.62} y1={30} x2={cx + bw * 0.62} y2={30} stroke="#64748b" />
                <line x1={cx - bw * 0.62} y1={30} x2={cx - bw * 0.62} y2={34} stroke="#64748b" />
                <line x1={cx + bw * 0.62} y1={30} x2={cx + bw * 0.62} y2={34} stroke="#64748b" />
                <text x={cx} y={26} textAnchor="middle" fontSize="10.5" fill="#0f172a" className="tnum">p {fmtP(r.p)}</text>
              </g>
            )}
          </g>
        );
      })}
      <g>
        <rect x={pad} y={6} width={10} height={10} fill={cA} rx="2" />
        <text x={pad + 14} y={15} fontSize="10" fill="#475569">{labA}</text>
        <rect x={pad + 90} y={6} width={10} height={10} fill={cB} rx="2" />
        <text x={pad + 104} y={15} fontSize="10" fill="#475569">{labB}</text>
      </g>
    </ChartSvg>
  );
}

// Per-model distribution of AUCs across seeds: normal curve from mean and SD, seed dots,
// and the selected seed marked in red.
export function AucDist({ perModel, selIdx }) {
  const width = 640, pad = 46, rowH = 88;
  const all = perModel.flatMap((m) => m.perseed.map((p) => p.auc));
  let xmin = Math.min(...all), xmax = Math.max(...all);
  const px = Math.max(0.02, (xmax - xmin) * 0.35);
  xmin = Math.max(0, xmin - px); xmax = Math.min(1, xmax + px);
  if (xmax - xmin < 0.06) { const c = (xmin + xmax) / 2; xmin = Math.max(0, c - 0.06); xmax = Math.min(1, c + 0.06); }
  const X = (v) => pad + ((v - xmin) / (xmax - xmin)) * (width - 2 * pad);
  const H = perModel.length * rowH + 26;
  return (
    <ChartSvg w={width} h={H}>
      {perModel.map((m, mi) => {
        const a = m.perseed.map((p) => p.auc);
        const mu = m.stat?.mean, sd = m.stat?.sd;
        const top = mi * rowH + 22, base = top + rowH - 30;
        const curveH = rowH - 44;
        const pts = [];
        if (mu != null && sd != null && sd > 0) for (let i = 0; i <= 60; i++) { const x = xmin + ((xmax - xmin) * i) / 60; pts.push([x, Math.exp(-((x - mu) ** 2) / (2 * sd * sd))]); }
        const ymax = Math.max(...pts.map((p) => p[1]), 0) || 1;
        const line = pts.length ? pts.map((p, i) => `${i ? "L" : "M"}${X(p[0]).toFixed(1)},${(base - (p[1] / ymax) * curveH).toFixed(1)}`).join(" ") : null;
        const selI = Math.min(selIdx, a.length - 1);
        const selAuc = a[selI];
        return (
          <g key={m.id}>
            <text x={pad} y={top - 5} fontSize="11" fontWeight="700" fill="#0f172a">{m.name}</text>
            <text x={width - pad} y={top - 5} textAnchor="end" fontSize="11" fontWeight="600" fill="#334155" className="tnum">
              mean {mu != null ? mu.toFixed(3) : "–"} ± {sd != null ? sd.toFixed(3) : "–"} (SD) · n {a.length}
            </text>
            <line x1={pad} y1={base} x2={width - pad} y2={base} stroke="#e2e8f0" />
            {line && <path d={`${line} L${X(xmax)},${base} L${X(xmin)},${base} Z`} fill={BRAND} opacity="0.1" />}
            {line && <path d={line} fill="none" stroke={BRAND} strokeWidth="1.6" />}
            {mu != null && <line x1={X(mu)} y1={top} x2={X(mu)} y2={base} stroke="#94a3b8" strokeDasharray="3 3" />}
            <line x1={X(selAuc)} y1={top - 2} x2={X(selAuc)} y2={base} stroke="#dc2626" strokeWidth="1.6" />
            {a.map((v, i) => <circle key={i} cx={X(v)} cy={base} r="3.2" fill={i === selI ? "#dc2626" : BRAND} opacity="0.85" />)}
          </g>
        );
      })}
      {[xmin, (xmin + xmax) / 2, xmax].map((t, i) => (
        <text key={i} x={X(t)} y={H - 6} textAnchor="middle" fontSize="9" fill="#94a3b8" className="tnum">{t.toFixed(2)}</text>
      ))}
    </ChartSvg>
  );
}

// ---- Multi-class charts ----
// Confusion matrix with counts and row percentages; the diagonal is shaded blue, errors amber.
// True when white text reads better than dark text on a color laid over white with the given opacity (WCAG luminance).
function onDark(rgb, alpha) {
  const lin = (c) => { const v = (255 - alpha * (255 - c)) / 255; return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; };
  const L = 0.2126 * lin(rgb[0]) + 0.7152 * lin(rgb[1]) + 0.0722 * lin(rgb[2]);
  return L < 0.2;
}

export function ConfusionMatrix({ matrix, classes, width = 420 }) {
  const K = classes.length;
  const labelW = 92, top = 46, cell = Math.min(88, (width - labelW - 12) / K);
  const gridW = cell * K, H = top + gridW + 30;
  const rowSums = matrix.map((r) => r.reduce((s, x) => s + x, 0) || 1);
  const shade = (rate) => `rgba(30,64,175,${(0.08 + rate * 0.82).toFixed(3)})`;
  const clip = (s) => (s.length > 11 ? s.slice(0, 10) + "…" : s);
  return (
    <ChartSvg w={width} h={H}>
      <text x={labelW + gridW / 2} y={16} textAnchor="middle" fontSize="12.5" fontWeight="700" fill="#0f172a">Predicted class</text>
      {classes.map((c, j) => (
        <text key={j} x={labelW + j * cell + cell / 2} y={top - 8} textAnchor="middle" fontSize="11.5" fill="#475569">{clip(c.name)}</text>
      ))}
      <text x={14} y={top + gridW / 2} textAnchor="middle" fontSize="12.5" fontWeight="700" fill="#0f172a" transform={`rotate(-90 14 ${top + gridW / 2})`}>True class</text>
      {matrix.map((row, i) => (
        <g key={i}>
          <text x={labelW - 8} y={top + i * cell + cell / 2 + 4} textAnchor="end" fontSize="11.5" fill="#475569">{clip(classes[i].name)}</text>
          {row.map((v, j) => {
            const rate = v / rowSums[i];
            const dark = i === j ? onDark([30, 64, 175], 0.08 + rate * 0.82) : onDark([180, 83, 9], 0.06 + rate * 0.5);
            return (
              <g key={j} className="svg-dot">
                <title>{`True ${classes[i].name} → predicted ${classes[j].name}: ${v} (${(rate * 100).toFixed(0)}%)`}</title>
                <rect x={labelW + j * cell} y={top + i * cell} width={cell - 2} height={cell - 2} rx="4"
                  fill={i === j ? shade(rate) : `rgba(180,83,9,${(0.06 + rate * 0.5).toFixed(3)})`} stroke="#e2e8f0" />
                <text x={labelW + j * cell + cell / 2} y={top + i * cell + cell / 2 + 2} textAnchor="middle"
                  fontSize="14" fontWeight={i === j ? "700" : "400"} fill={dark ? "#fff" : "#0f172a"} className="tnum">{v}</text>
                <text x={labelW + j * cell + cell / 2} y={top + i * cell + cell / 2 + 16} textAnchor="middle"
                  fontSize="9.5" fill={dark ? "rgba(255,255,255,.9)" : "#1e293b"} fillOpacity={dark ? 1 : 0.75} className="tnum">{(rate * 100).toFixed(0)}%</text>
              </g>
            );
          })}
        </g>
      ))}
    </ChartSvg>
  );
}

// One ROC curve per class (one-vs-rest) with optional SD bands and a dashed macro-average curve.
export function MultiRoc({ series, size = 340, showMacro = true, macro = null }) {
  const theme = useChartTheme();
  const ov = usePlotColors();
  const colOf = (s, i) => ov?.[i] ?? s.color;
  const pad = 38, inner = size - pad * 2;
  const X = (x) => pad + x * inner, Y = (y) => size - pad - y * inner;

  const N = 100;
  const withRoc = series.map((s) => ({ ...s, roc: s.roc && s.roc.length ? interpolateRoc(s.roc, N) : [] }));
  const macroLine = showMacro && macro?.roc?.length ? interpolateRoc(macro.roc, N) : null;
  const macroAuc = macro?.auc;
  const heldOut = useHeldOut();
  const anySd = series.some((s) => s.aucSd != null && Number.isFinite(Number(s.aucSd)));
  const aucHead = heldOut ? "AUC (held-out)" : anySd ? "AUC (mean ± SD)" : "AUC";
  const legItems = [
    { color: "transparent", text: aucHead, header: true },
    ...withRoc.map((s, i) => ({ color: colOf(s, i), text: `${s.cls}  ${withSd(s.auc, s.aucSd)}` })),
    ...(macroLine ? [{ color: "#0f172a", dash: "5 3", text: `Macro-average  ${macroAuc != null ? macroAuc.toFixed(2) : "—"}` }] : []),
  ];
  const short = [
    ...withRoc.map((s, i) => ({ color: colOf(s, i), text: `${s.cls} AUC ${withSd(s.auc, s.aucSd)}` })),
    ...(macroLine ? [{ color: "#0f172a", dash: "5 3", text: `Macro AUC ${macroAuc != null ? macroAuc.toFixed(2) : "—"}` }] : []),
  ];
  const curvePts = [...withRoc.map((s) => s.roc), ...(macroLine ? [macroLine] : []), [[0, 0], [1, 1]]]
    .flatMap((ln) => densify(ln.map((p) => [X(p[0]), Y(p[1])])));
  const leg = fitLegend([{ items: legItems, fontSize: 10 }, { items: short, fontSize: 9.5 }, { items: short, fontSize: 8.5 }], curvePts, [X(0), Y(1), X(1), Y(0)]);
  const spot = leg.spot, legSz = leg.size;
  const below = spot ? 0 : legSz.h + 8;
  const svgW = Math.max(size, spot ? size : pad + legSz.w + 4);
  return (
    <div className="w-full">
      <ChartSvg w={svgW} h={size + below}>
        {(!theme || !theme.despine)
          ? <rect x={pad} y={pad} width={inner} height={inner} fill="none" stroke="#e2e8f0" />
          : <><line x1={pad} y1={pad} x2={pad} y2={size - pad} stroke="#cbd5e1" /><line x1={pad} y1={size - pad} x2={size - pad} y2={size - pad} stroke="#cbd5e1" /></>}
        {(!theme || theme.grid) && [0.2, 0.4, 0.6, 0.8].map((g) => (
          <g key={g}>
            <line x1={X(g)} y1={pad} x2={X(g)} y2={size - pad} stroke="#f1f5f9" />
            <line x1={pad} y1={Y(g)} x2={size - pad} y2={Y(g)} stroke="#f1f5f9" />
          </g>
        ))}
        <line x1={X(0)} y1={Y(0)} x2={X(1)} y2={Y(1)} stroke="#cbd5e1" strokeDasharray="4 4" />
        {[0, 0.2, 0.4, 0.6, 0.8, 1].map((t) => (
          <g key={`t${t}`}>
            <text x={X(t)} y={size - pad + 13} textAnchor="middle" fontSize="9" fill="#94a3b8" className="tnum">{t.toFixed(1)}</text>
            <text x={pad - 5} y={Y(t) + 3} textAnchor="end" fontSize="9" fill="#94a3b8" className="tnum">{t.toFixed(1)}</text>
          </g>
        ))}

        {series.map((s, i) => (s.roc && s.roc.length > 1 && s.roc.every((p) => Number.isFinite(Number(p[2]))) ? (
          <polygon key={`sd${i}`} fill={colOf(s, i)} opacity="0.08"
            points={[...s.roc.map((p) => `${X(p[0])},${Y(Math.min(1, p[1] + p[2]))}`), ...[...s.roc].reverse().map((p) => `${X(p[0])},${Y(Math.max(0, p[1] - p[2]))}`)].join(" ")} />
        ) : null))}
        {withRoc.map((s, i) => (
          <polyline key={i} points={s.roc.map((p) => `${X(p[0])},${Y(p[1])}`).join(" ")} fill="none"
            stroke={colOf(s, i)} strokeWidth={lw(theme, 2)} strokeLinejoin="round" opacity="0.9">
            <title>{`${s.cls}: AUC ${withSd(s.auc, s.aucSd, 3)}${s.support != null ? ` · n ${s.support}` : ""}`}</title>
          </polyline>
        ))}
        {macroLine && (
          <polyline points={macroLine.map((p) => `${X(p[0])},${Y(p[1])}`).join(" ")} fill="none"
            stroke="#0f172a" strokeWidth="2.6" strokeDasharray="5 3" strokeLinejoin="round">
            <title>{`Macro-average: AUC ${macroAuc != null ? macroAuc.toFixed(3) : "not defined"}`}</title>
          </polyline>
        )}
        {spot ? <SvgLegend x={spot.x} y={spot.y} anchor="tl" items={leg.items} fontSize={leg.fontSize} />
          : <SvgLegend x={pad - 6} y={size + 2} anchor="tl" items={leg.items} fontSize={leg.fontSize} />}
        <text x={size / 2} y={size - 8} textAnchor="middle" fontSize="12" fill="#64748b">False Positive Rate</text>
        <text x={12} y={size / 2} textAnchor="middle" fontSize="12" fill="#64748b" transform={`rotate(-90 12 ${size / 2})`}>True Positive Rate</text>
      </ChartSvg>
    </div>
  );
}

// Precision-recall curve per class with SD bands and a dashed prevalence baseline.
export function PrCurves({ series, size: size0 = 340 }) {
  const theme = useChartTheme();
  const ov = usePlotColors();
  const colOf = (s, i) => ov?.[i] ?? s.color;
  const pad = 38;
  const heldOut = useHeldOut();
  const prHead = heldOut ? "AUPRC (held-out)" : series.some((s) => s.auprcSd != null && Number.isFinite(Number(s.auprcSd))) ? "AUPRC (mean ± SD)" : "AUPRC";
  let size = size0, inner, X, Y, leg;
  for (const grow of [0, 40, 80]) {
    size = size0 + grow; inner = size - pad * 2;
    X = (x) => pad + x * inner; Y = (y) => size - pad - y * inner;
    const legItems = [
      { color: "transparent", text: `${prHead} · baseline`, header: true },
      ...series.map((s, i) => ({ color: colOf(s, i), text: `${s.cls}  ${withSd(s.auprc, s.auprcSd)} · ${s.baseline != null ? s.baseline.toFixed(2) : "—"}` })),
      { color: "#94a3b8", dash: "3 3", text: "dashed = baseline (prevalence)" },
    ];
    const short = series.map((s, i) => ({ color: colOf(s, i), text: `${s.cls} ${withSd(s.auprc, s.auprcSd)} (base ${s.baseline != null ? s.baseline.toFixed(2) : "—"})` }));
    const named = short.map((it, k) => (k ? it : { ...it, text: `${prHead.replace(/ \(.*\)$/, "")} · ${it.text}` }));
    const pts = [...series.map((s) => s.pr), ...series.map((s) => [[0, s.baseline], [1, s.baseline]])]
      .filter((ln) => ln.every((q) => Number.isFinite(Number(q[1])))).flatMap((ln) => densify(ln.map((q) => [X(q[0]), Y(q[1])])));
    leg = fitLegend([{ items: legItems, fontSize: 10 }, { items: [{ color: "transparent", text: prHead, header: true }, ...short], fontSize: 9.5 },
      { items: named, fontSize: 9.5 }, { items: named, fontSize: 8.5 }], pts, [X(0), Y(1), X(1), Y(0)]);

    if (leg.spot) break;
  }
  if (!leg.spot) { size = size0; inner = size - pad * 2; X = (x) => pad + x * inner; Y = (y) => size - pad - y * inner; }
  const spot = leg.spot, legSz = leg.size;
  const below = spot ? 0 : legSz.h + 8;
  return (
    <div className="w-full">
      <ChartSvg w={Math.max(size, spot ? size : pad + legSz.w + 4)} h={size + below}>
        {(!theme || !theme.despine)
          ? <rect x={pad} y={pad} width={inner} height={inner} fill="none" stroke="#e2e8f0" />
          : <><line x1={pad} y1={pad} x2={pad} y2={size - pad} stroke="#cbd5e1" /><line x1={pad} y1={size - pad} x2={size - pad} y2={size - pad} stroke="#cbd5e1" /></>}
        {(!theme || theme.grid) && [0.2, 0.4, 0.6, 0.8].map((g) => (
          <g key={g}>
            <line x1={X(g)} y1={pad} x2={X(g)} y2={size - pad} stroke="#f1f5f9" />
            <line x1={pad} y1={Y(g)} x2={size - pad} y2={Y(g)} stroke="#f1f5f9" />
          </g>
        ))}
        {[0, 0.2, 0.4, 0.6, 0.8, 1].map((t) => (
          <g key={`t${t}`}>
            <text x={X(t)} y={size - pad + 13} textAnchor="middle" fontSize="9" fill="#94a3b8" className="tnum">{t.toFixed(1)}</text>
            <text x={pad - 5} y={Y(t) + 3} textAnchor="end" fontSize="9" fill="#94a3b8" className="tnum">{t.toFixed(1)}</text>
          </g>
        ))}
        {series.map((s, i) => (
          <g key={i}>

            <line x1={X(0)} y1={Y(s.baseline)} x2={X(1)} y2={Y(s.baseline)} stroke={colOf(s, i)} strokeWidth="1" strokeDasharray="3 3" opacity="0.5" />

            {s.pr.length > 1 && s.pr.every((p) => Number.isFinite(Number(p[2]))) && (
              <polygon fill={colOf(s, i)} opacity={series.length > 1 ? 0.08 : 0.12}
                points={[...s.pr.map((p) => `${X(p[0])},${Y(Math.min(1, p[1] + p[2]))}`), ...[...s.pr].reverse().map((p) => `${X(p[0])},${Y(Math.max(0, p[1] - p[2]))}`)].join(" ")} />
            )}
            <polyline points={s.pr.map((p) => `${X(p[0])},${Y(p[1])}`).join(" ")} fill="none" stroke={colOf(s, i)} strokeWidth={lw(theme, 2.2)} strokeLinejoin="round">
              <title>{`${s.cls}: AUPRC ${withSd(s.auprc, s.auprcSd, 3)} · prevalence ${(s.baseline * 100).toFixed(0)}%`}</title>
            </polyline>
          </g>
        ))}
        {spot ? <SvgLegend x={spot.x} y={spot.y} anchor="tl" items={leg.items} fontSize={leg.fontSize} />
          : <SvgLegend x={pad - 6} y={size + 2} anchor="tl" items={leg.items} fontSize={leg.fontSize} />}
        <text x={size / 2} y={size - 8} textAnchor="middle" fontSize="12" fill="#64748b">Recall</text>
        <text x={12} y={size / 2} textAnchor="middle" fontSize="12" fill="#64748b" transform={`rotate(-90 12 ${size / 2})`}>Precision</text>
      </ChartSvg>
    </div>
  );
}

// PPV and NPV across prevalence for fixed sensitivity and specificity; marks the observed
// and the selected prevalence.
export function PpvNpvCurve({ sens, spec, obsPrev, selPrev = obsPrev, size = 300, width = 460 }) {
  const H = 300, padL = 46, padB = 42, padT = 16, padR = 22;
  const X = (p) => padL + p * (width - padL - padR);
  const Y = (v) => padT + (1 - v) * (H - padT - padB);

  const ppvPts = [], npvPts = [];
  for (let i = 0; i <= 50; i++) {
    const p = i / 50;
    const pv = predictiveValuesAt(sens, spec, p);
    ppvPts.push([p, pv.ppv]);
    npvPts.push([p, pv.npv]);
  }
  const sel = predictiveValuesAt(sens, spec, selPrev);
  const path = (pts) => pts.map((q, i) => (q[1] == null ? "" : `${i && pts[i - 1][1] != null ? "L" : "M"}${X(q[0]).toFixed(1)},${Y(q[1]).toFixed(1)}`)).join(" ");
  const PPV = "#B45309", NPV = "#1E40AF";
  return (
    <div>
      <ChartSvg w={width} h={H}>
        {[0, 0.25, 0.5, 0.75, 1].map((g) => (
          <g key={g}>
            <line x1={padL} y1={Y(g)} x2={width - padR} y2={Y(g)} stroke="#f1f5f9" />
            <text x={padL - 6} y={Y(g) + 3} textAnchor="end" fontSize="9.5" fill="#94a3b8" className="tnum">{g.toFixed(2)}</text>
            <text x={X(g)} y={H - padB + 15} textAnchor="middle" fontSize="9.5" fill="#94a3b8" className="tnum">{g.toFixed(2)}</text>
          </g>
        ))}
        <line x1={padL} y1={H - padB} x2={width - padR} y2={H - padB} stroke="#cbd5e1" />
        <line x1={padL} y1={padT} x2={padL} y2={H - padB} stroke="#cbd5e1" />

        <line x1={X(obsPrev)} y1={padT} x2={X(obsPrev)} y2={H - padB} stroke="#94a3b8" strokeDasharray="3 3" />
        <text x={X(obsPrev)} y={padT + 2} textAnchor="middle" fontSize="9" fill="#94a3b8">observed</text>
        <line x1={X(selPrev)} y1={padT} x2={X(selPrev)} y2={H - padB} stroke="#dc2626" strokeWidth="1.4" />
        <path d={path(ppvPts)} fill="none" stroke={PPV} strokeWidth="2.2" />
        <path d={path(npvPts)} fill="none" stroke={NPV} strokeWidth="2.2" />
        {sel.ppv != null && <circle cx={X(selPrev)} cy={Y(sel.ppv)} r="3.5" fill={PPV} />}
        {sel.npv != null && <circle cx={X(selPrev)} cy={Y(sel.npv)} r="3.5" fill={NPV} />}
        {(() => {
          const right = selPrev < 0.6, dx = right ? 8 : -8, anchor = right ? "start" : "end";
          const rows = [sel.ppv != null && { c: PPV, t: `PPV ${sel.ppv.toFixed(2)}` }, sel.npv != null && { c: NPV, t: `NPV ${sel.npv.toFixed(2)}` }, { c: "#dc2626", t: `prevalence ${selPrev.toFixed(2)}` }].filter(Boolean);
          return (
            <g>
              {rows.map((r, k) => <text key={r.t} x={X(selPrev) + dx} y={H - padB - 8 - (rows.length - 1 - k) * 15} textAnchor={anchor} fontSize="11" fontWeight="700" fill={r.c} className="tnum" stroke="#ffffff" strokeWidth="3" paintOrder="stroke">{r.t}</text>)}
            </g>
          );
        })()}
        <text x={(padL + width - padR) / 2} y={H - 6} textAnchor="middle" fontSize="11.5" fill="#64748b">Prevalence</text>
        <text x={13} y={(padT + H - padB) / 2} textAnchor="middle" fontSize="11.5" fill="#64748b" transform={`rotate(-90 13 ${(padT + H - padB) / 2})`}>Predictive value</text>
      </ChartSvg>
      <div className="mt-1 flex flex-wrap justify-center gap-4 text-xs text-ink-soft">
        <span className="inline-flex items-center gap-1.5"><span className="inline-block h-2.5 w-4 rounded" style={{ background: PPV }} /> PPV</span>
        <span className="inline-flex items-center gap-1.5"><span className="inline-block h-2.5 w-4 rounded" style={{ background: NPV }} /> NPV</span>
      </div>
    </div>
  );
}

// Grouped bars of precision, recall and F1 per class; undefined values are shown as a dash.
export function ClassMetricBars({ perClass, width = 560 }) {
  const theme = useChartTheme();
  const ov = usePlotColors();
  const edge = theme && theme.barEdge !== "none" ? theme.barEdge : "none";
  const edgeW = theme ? theme.barEdgeW : 0;
  const H = 210, pad = 40, groupW = (width - pad * 2) / perClass.length;
  const yFor = (v) => H - pad - v * (H - pad - 22);
  const METRICS = [["precision", ov?.[0] ?? BRAND], ["recall", ov?.[1] ?? ACCENT], ["f1", ov?.[2] ?? "#059669"]];
  return (
    <div>
      <ChartSvg w={width} h={H}>
        {[0, 0.25, 0.5, 0.75, 1].map((g) => (
          <g key={g}>
            <line x1={pad} y1={yFor(g)} x2={width - pad} y2={yFor(g)} stroke="#f1f5f9" />
            <text x={pad - 6} y={yFor(g) + 3} textAnchor="end" fontSize="9" fill="#94a3b8" className="tnum">{g.toFixed(2)}</text>
          </g>
        ))}
        {perClass.map((c, i) => {
          const x0 = pad + i * groupW + groupW * 0.12, bw = (groupW * 0.76) / 3;
          return (
            <g key={c.cls}>
              {METRICS.map(([k, col], j) => (c[k] == null || !Number.isFinite(c[k])

                ? <text key={k} x={x0 + j * bw + (bw - 3) / 2} y={H - pad - 4} textAnchor="middle" fontSize="10" fill="#94a3b8"><title>{`${c.cls} · ${k}: not defined`}</title>–</text>
                : (
                <rect key={k} className="svg-dot" x={x0 + j * bw} y={yFor(c[k])} width={bw - 3} height={H - pad - yFor(c[k])} rx="2" fill={col} stroke={edge} strokeWidth={edgeW}>
                  <title>{`${c.cls} · ${k}: ${c[k].toFixed(3)}`}</title>
                </rect>
              )))}
              <text x={x0 + groupW * 0.38} y={H - pad + 14} textAnchor="middle" fontSize="10.5" fill="#475569">{c.cls}</text>
              {c.support != null && <text x={x0 + groupW * 0.38} y={H - pad + 26} textAnchor="middle" fontSize="9" fill="#94a3b8" className="tnum">n = {c.support}</text>}
            </g>
          );
        })}
      </ChartSvg>
      <div className="mt-1 flex flex-wrap justify-center gap-4 text-xs text-ink-soft">
        {METRICS.map(([k, col]) => (
          <span key={k} className="inline-flex items-center gap-1.5"><span className="inline-block h-2.5 w-2.5 rounded" style={{ background: col }} /> {k}</span>
        ))}
      </div>
    </div>
  );
}

// ---- Survival charts ----
// Kaplan-Meier step curves per risk group with 95% CI bands, censor ticks, median lines,
// log-rank p and hazard ratio.
export function KaplanMeier({ groups, logrankP, hrGroup, note = null, horizon = 60, width = 460, ci = true }) {
  const theme = useChartTheme();
  const tu = useTimeUnit();
  const ov = usePlotColors();
  const gcol = (g, i) => ov?.[i] ?? g.color;
  const plotH = 320, padL = 48, padB = 42, padT = 14, padR = 14;
  const tu0 = tu;
  const legItems = [
    ...groups.map((g, gi) => ({ color: gcol(g, gi), text: [g.name, g.n != null ? `n ${g.n}` : null, g.events != null ? `${g.events} events` : null,
      `median ${g.median == null ? "not reached" : `${Math.round(g.median)} ${tu0.abbr}`}`].filter(Boolean).join(" · ") })),
    ...(ci ? [{ color: "#94a3b8", box: true, opacity: 0.35, text: "shaded = 95% CI" }] : []),
  ];
  const medTxt = (g) => `median ${g.median == null ? "not reached" : `${Math.round(g.median)} ${tu0.abbr}`}`;
  const twoLine = [
    ...groups.flatMap((g, gi) => [
      { color: gcol(g, gi), text: [g.name, g.n != null ? `n ${g.n}` : null, g.events != null ? `${g.events} events` : null].filter(Boolean).join(" · ") },
      { color: "transparent", noSwatch: true, text: medTxt(g) },
    ]),
    ...(ci ? [{ color: "#94a3b8", box: true, opacity: 0.35, text: "shaded = 95% CI" }] : []),
  ];
  const X = (t) => padL + (t / horizon) * (width - padL - padR);
  const Y = (s) => padT + (1 - s) * (plotH - padT - padB);
  const step = (pts) => {
    let d = `M${X(pts[0].t)},${Y(pts[0].s)}`;
    for (let i = 1; i < pts.length; i++) { d += ` H${X(pts[i].t)} V${Y(pts[i].s)}`; }
    return d;
  };

  const kmPts = [...groups.map((g) => densify((g.points || []).flatMap((q, k, arr) => (k ? [[X(q.t), Y(arr[k - 1].s)], [X(q.t), Y(q.s)]] : [[X(q.t), Y(q.s)]])))).flat(),
    ...(logrankP != null ? densify([[width - padR - 150, padT + 4], [width - padR, padT + 4], [width - padR, padT + 36], [width - padR - 150, padT + 36]]) : []),
    ...groups.filter((g) => g.median != null && g.median <= horizon).flatMap((g) => densify([[X(g.median), Y(0.5)], [X(g.median), plotH - padB]])),
    ...densify([[padL, Y(0.5)], [X(Math.max(0, ...groups.map((g) => (g.median != null && g.median <= horizon ? g.median : 0)))), Y(0.5)]])];
  const leg = fitLegend([{ items: legItems, fontSize: 10.5 }, { items: twoLine, fontSize: 10 }, { items: twoLine, fontSize: 9 }], kmPts, [padL, padT, width - padR, plotH - padB]);
  const spot = leg.spot, legSz = leg.size;
  const H = plotH + (spot ? 0 : legSz.h + 8);
  const hasBand = (g) => (g.points || []).length > 0 && g.points.every((p) => p.lo != null && p.hi != null);
  const bandPath = (g) => {
    const bnd = g.points.map((p) => ({ t: p.t, lo: p.lo, hi: p.hi }));
    let d = `M${X(bnd[0].t)},${Y(bnd[0].hi)}`;
    for (let i = 1; i < bnd.length; i++) d += ` H${X(bnd[i].t)} V${Y(bnd[i].hi)}`;
    for (let i = bnd.length - 1; i >= 0; i--) d += ` V${Y(bnd[i].lo)} ${i ? `H${X(bnd[i - 1].t)}` : ""}`;
    return d + " Z";
  };
  return (
    <div className="w-full">
      <ChartSvg w={width} h={H}>
        {[0, 0.25, 0.5, 0.75, 1].map((g) => (
          <g key={g}>
            <line x1={padL} y1={Y(g)} x2={width - padR} y2={Y(g)} stroke="#f1f5f9" />
            <text x={padL - 6} y={Y(g) + 3} textAnchor="end" fontSize="9.5" fill="#94a3b8" className="tnum">{g.toFixed(2)}</text>
          </g>
        ))}
        {timeTicks(horizon).map((t) => (
          <text key={t} x={X(t)} y={plotH - padB + 15} textAnchor="middle" fontSize="9.5" fill="#94a3b8" className="tnum">{Math.round(t)}</text>
        ))}
        <line x1={padL} y1={plotH - padB} x2={width - padR} y2={plotH - padB} stroke="#cbd5e1" />
        <line x1={padL} y1={padT} x2={padL} y2={plotH - padB} stroke="#cbd5e1" />
        {ci && groups.map((g, gi) => hasBand(g) && <path key={`b${gi}`} d={bandPath(g)} fill={gcol(g, gi)} opacity="0.13" />)}

        {(() => {
          const meds = groups.map((g, gi) => ({ m: g.median, gi })).filter((d) => d.m != null && d.m <= horizon);
          if (!meds.length) return null;
          const far = Math.max(...meds.map((d) => d.m));
          return (
            <g>
              <line x1={padL} y1={Y(0.5)} x2={X(far)} y2={Y(0.5)} stroke="#64748b" strokeWidth="1" strokeDasharray="4 3" />
              {meds.map(({ m, gi }) => <line key={`m${gi}`} x1={X(m)} y1={Y(0.5)} x2={X(m)} y2={plotH - padB} stroke={gcol(groups[gi], gi)} strokeWidth="1.2" strokeDasharray="4 3" />)}
            </g>
          );
        })()}
        {groups.map((g, gi) => (
          <g key={gi}>
            <path d={step(g.points)} fill="none" stroke={gcol(g, gi)} strokeWidth={lw(theme, 2.2)} />
            {(g.censor || []).map((t, i) => {
              const pt = g.points.reduce((a, p) => (p.t <= t ? p : a), g.points[0]);
              return <line key={i} x1={X(t)} y1={Y(pt.s) - 4} x2={X(t)} y2={Y(pt.s) + 4} stroke={gcol(g, gi)} strokeWidth="1.4" />;
            })}
          </g>
        ))}
        <text x={(padL + width) / 2} y={plotH - 6} textAnchor="middle" fontSize="11.5" fill="#64748b">Time ({tu.label})</text>
        <text x={13} y={(padT + plotH - padB) / 2} textAnchor="middle" fontSize="11.5" fill="#64748b" transform={`rotate(-90 13 ${(padT + plotH - padB) / 2})`}>Survival probability</text>

        {logrankP != null && (
          <g>
            <text x={width - padR - 4} y={padT + 14} textAnchor="end" fontSize="11" fill="#0f172a" className="tnum">log-rank p {fmtP(logrankP)}</text>
            {hrGroup != null && <text x={width - padR - 4} y={padT + 30} textAnchor="end" fontSize="11" fill="#0f172a" className="tnum">HR (high/low) {hrGroup.toFixed(2)}</text>}
          </g>
        )}
        {logrankP == null && note && (
          <text x={width - padR - 4} y={padT + 14} textAnchor="end" fontSize="11" fill="#b45309">{note}</text>
        )}
        {spot ? <SvgLegend x={spot.x} y={spot.y} anchor="tl" items={leg.items} fontSize={leg.fontSize} />
          : <SvgLegend x={padL - 6} y={plotH + 2} anchor="tl" items={leg.items} fontSize={leg.fontSize} />}
      </ChartSvg>
    </div>
  );
}

// Number of patients at risk, with events and censored, over follow-up time.
export function RiskLines({ curve, horizon = 60, width = 460 }) {
  const tu = useTimeUnit();
  const H = 300, padL = 44, padB = 42, padT = 14, padR = 14;
  const nSamp = curve.length ? Math.max(...curve.map((p) => p.atRisk + p.events + p.censored)) : 1;
  const X = (t) => padL + (t / horizon) * (width - padL - padR);
  const Y = (v) => padT + (1 - v / nSamp) * (H - padT - padB);
  const line = (key) => curve.map((p, i) => `${i ? "L" : "M"}${X(p.t).toFixed(1)},${Y(p[key]).toFixed(1)}`).join(" ");
  const series = [
    { key: "atRisk", label: "At risk", color: "#1E40AF" },
    { key: "events", label: "Events", color: "#B45309" },
    { key: "censored", label: "Censored", color: "#64748b" },
  ];
  const yticks = 4;
  return (
    <div>
      <ChartSvg w={width} h={H}>
        {Array.from({ length: yticks + 1 }, (_, i) => Math.round((nSamp * i) / yticks)).map((v) => (
          <g key={v}>
            <line x1={padL} y1={Y(v)} x2={width - padR} y2={Y(v)} stroke="#f1f5f9" />
            <text x={padL - 6} y={Y(v) + 3} textAnchor="end" fontSize="9.5" fill="#94a3b8" className="tnum">{v}</text>
          </g>
        ))}
        <line x1={padL} y1={H - padB} x2={width - padR} y2={H - padB} stroke="#cbd5e1" />
        {timeTicks(horizon).map((t) => (
          <text key={t} x={X(t)} y={H - padB + 15} textAnchor="middle" fontSize="9.5" fill="#94a3b8" className="tnum">{Math.round(t)}</text>
        ))}
        {series.map((s) => (
          <polyline key={s.key} points={curve.map((p) => `${X(p.t)},${Y(p[s.key])}`).join(" ")} fill="none" stroke={s.color} strokeWidth="2.2" strokeLinejoin="round">
            <title>{s.label}</title>
          </polyline>
        ))}
        {series.map((s) => curve.map((p, i) => i % 4 === 0 && <circle key={s.key + i} cx={X(p.t)} cy={Y(p[s.key])} r="2.2" fill={s.color}><title>{`${Math.round(p.t)} mo · ${s.label}: ${p[s.key]}`}</title></circle>))}
        <text x={(padL + width) / 2} y={H - 6} textAnchor="middle" fontSize="11.5" fill="#64748b">Time ({tu.label})</text>
        <text x={13} y={(padT + H - padB) / 2} textAnchor="middle" fontSize="11.5" fill="#64748b" transform={`rotate(-90 13 ${(padT + H - padB) / 2})`}>Patients</text>
      </ChartSvg>
      <div className="mt-1 flex flex-wrap justify-center gap-4 text-xs text-ink-soft">
        {series.map((s) => (
          <span key={s.key} className="inline-flex items-center gap-1.5"><span className="inline-block h-0 w-4 border-t-2" style={{ borderColor: s.color }} /> {s.label}</span>
        ))}
      </div>
    </div>
  );
}

// Stacked histogram of follow-up times (events and censored) with median follow-up and
// median event time lines.
export function FollowupHist({ bins, colors = ["#B45309", "#1E40AF"], horizon = 60, width = 460, medianFollowup, medianEvent }) {
  const tu = useTimeUnit();
  const H = 300, padL = 40, padB = 42, padT = 14, padR = 14;
  const maxN = Math.max(1, ...bins.map((b) => b.event + b.censored));
  const X = (t) => padL + (t / horizon) * (width - padL - padR);
  const Y = (n) => padT + (1 - n / maxN) * (H - padT - padB);
  const bw = (X(bins[0].t1) - X(bins[0].t0)) * 0.86;

  const refs = [
    medianFollowup != null && { t: medianFollowup, color: "#16a34a", label: "median follow-up" },
    medianEvent != null && { t: medianEvent, color: "#db2777", label: "median event" },
  ].filter(Boolean);
  return (
    <div>
      <ChartSvg w={width} h={H}>
        {Array.from({ length: 5 }, (_, i) => Math.round((maxN * i) / 4)).map((n) => (
          <g key={n}>
            <line x1={padL} y1={Y(n)} x2={width - padR} y2={Y(n)} stroke="#f1f5f9" />
            <text x={padL - 6} y={Y(n) + 3} textAnchor="end" fontSize="9.5" fill="#94a3b8" className="tnum">{n}</text>
          </g>
        ))}
        {bins.map((b, i) => {
          const x = X(b.t0) + (X(b.t1) - X(b.t0)) * 0.07;
          const hE = (H - padT - padB) * (b.event / maxN);
          const hC = (H - padT - padB) * (b.censored / maxN);
          const yE = H - padB - hE, yC = yE - hC;
          return (
            <g key={i} className="svg-dot">
              <title>{`${Math.round(b.t0)}–${Math.round(b.t1)} mo · ${b.event} events, ${b.censored} censored`}</title>
              {b.event > 0 && <rect x={x} y={yE} width={bw} height={hE} fill={colors[0]} rx="1.5" />}
              {b.censored > 0 && <rect x={x} y={yC} width={bw} height={hC} fill={colors[1]} rx="1.5" />}
            </g>
          );
        })}
        {refs.map((r, i) => (
          <g key={`ref${i}`}>
            <line x1={X(r.t)} y1={padT} x2={X(r.t)} y2={H - padB} stroke={r.color} strokeWidth="2" strokeDasharray="5 3" />
            <text x={X(r.t) + 3} y={padT + 10 + i * 12} fontSize="8.5" fontWeight="600" fill={r.color} className="tnum">{r.label} {Math.round(r.t)}</text>
          </g>
        ))}
        <line x1={padL} y1={H - padB} x2={width - padR} y2={H - padB} stroke="#cbd5e1" />
        {timeTicks(horizon).map((t) => (
          <text key={t} x={X(t)} y={H - padB + 15} textAnchor="middle" fontSize="9.5" fill="#94a3b8" className="tnum">{Math.round(t)}</text>
        ))}
        <text x={(padL + width) / 2} y={H - 6} textAnchor="middle" fontSize="11.5" fill="#64748b">Observed follow-up time ({tu.label})</text>
        <text x={13} y={(padT + H - padB) / 2} textAnchor="middle" fontSize="11.5" fill="#64748b" transform={`rotate(-90 13 ${(padT + H - padB) / 2})`}>Patients</text>
      </ChartSvg>
      <div className="mt-1 flex flex-wrap justify-center gap-4 text-xs text-ink-soft">
        <span className="inline-flex items-center gap-1.5"><span className="inline-block h-2.5 w-2.5 rounded" style={{ background: colors[0] }} /> Event</span>
        <span className="inline-flex items-center gap-1.5"><span className="inline-block h-2.5 w-2.5 rounded" style={{ background: colors[1] }} /> Censored</span>
        {refs.map((r) => (
          <span key={r.label} className="inline-flex items-center gap-1.5"><span className="inline-block h-0 w-4 border-t-2 border-dashed" style={{ borderColor: r.color }} /> {r.label}</span>
        ))}
      </div>
    </div>
  );
}

// Line over follow-up time for one metric (e.g. time-dependent AUC or Brier score), with an optional reference line.
export function TimeSeriesLine({ points, yKey, width = 460, color = BRAND, yLabel, xLabel, yMax = 1, refLine, horizon = 60, note, marks = [] }) {
  const theme = useChartTheme();
  const tu = useTimeUnit();
  xLabel = xLabel || `Time (${tu.label})`;
  const stroke = usePlotColors()?.[0] ?? color;
  const H = 300, padL = 48, padB = 42, padT = note ? 30 : 14, padR = 14;
  const X = (t) => padL + (t / horizon) * (width - padL - padR);
  const Y = (v) => padT + (1 - v / yMax) * (H - padT - padB);
  const line = points.map((p, i) => `${i ? "L" : "M"}${X(p.t).toFixed(1)},${Y(p[yKey]).toFixed(1)}`).join(" ");
  const grid = [0, 0.25, 0.5, 0.75, 1].map((g) => g * yMax);
  const at = (t) => {
    const ps = points.filter((p) => Number.isFinite(p[yKey]));
    if (!ps.length || t < ps[0].t || t > ps[ps.length - 1].t) return null;
    const k = ps.findIndex((p) => p.t >= t);
    if (k <= 0) return ps[0][yKey];
    const a = ps[k - 1], b = ps[k];
    return a[yKey] + ((t - a.t) / (b.t - a.t || 1)) * (b[yKey] - a[yKey]);
  };
  const shown = marks.map((m) => ({ ...m, v: at(m.t) })).filter((m) => m.v != null && m.t <= horizon);
  return (
    <ChartSvg w={width} h={H}>
      {grid.map((g) => (
        <g key={g}>
          <line x1={padL} y1={Y(g)} x2={width - padR} y2={Y(g)} stroke="#f1f5f9" />
          <text x={padL - 6} y={Y(g) + 3} textAnchor="end" fontSize="9.5" fill="#94a3b8" className="tnum">{g.toFixed(2)}</text>
        </g>
      ))}
      {timeTicks(horizon).map((t) => (
        <text key={t} x={X(t)} y={H - padB + 15} textAnchor="middle" fontSize="9.5" fill="#94a3b8" className="tnum">{Math.round(t)}</text>
      ))}
      <line x1={padL} y1={H - padB} x2={width - padR} y2={H - padB} stroke="#cbd5e1" />
      <line x1={padL} y1={padT} x2={padL} y2={H - padB} stroke="#cbd5e1" />
      {refLine != null && <line x1={padL} y1={Y(refLine)} x2={width - padR} y2={Y(refLine)} stroke="#cbd5e1" strokeDasharray="4 4" />}
      <path d={line} fill="none" stroke={stroke} strokeWidth={lw(theme, 2.2)} strokeLinejoin="round" />
      {points.map((p, i) => (
        <circle key={i} className="svg-dot" cx={X(p.t)} cy={Y(p[yKey])} r="3" fill={stroke}>
          <title>{`t=${Math.round(p.t)} ${tu.abbr} · ${p[yKey].toFixed(3)}`}</title>
        </circle>
      ))}
      {shown.map((m, i) => (
        <g key={`mk${i}`}>
          <line x1={X(m.t)} y1={Y(m.v)} x2={X(m.t)} y2={H - padB} stroke="#94a3b8" strokeDasharray="2 3" />
          <circle cx={X(m.t)} cy={Y(m.v)} r="4.2" fill="#ffffff" stroke={stroke} strokeWidth="2" />
          <text x={X(m.t)} y={Y(m.v) - 9} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#0f172a" className="tnum"
            stroke="#ffffff" strokeWidth="3" paintOrder="stroke">{m.label} {m.v.toFixed(2)}</text>
        </g>
      ))}
      {note && <text x={width - padR} y={14} textAnchor="end" fontSize="11.5" fontWeight="700" fill="#0f172a" className="tnum">{note}</text>}
      <text x={(padL + width) / 2} y={H - 6} textAnchor="middle" fontSize="11.5" fill="#64748b">{xLabel}</text>
      {yLabel && <text x={13} y={(padT + H - padB) / 2} textAnchor="middle" fontSize="11.5" fill="#64748b" transform={`rotate(-90 13 ${(padT + H - padB) / 2})`}>{yLabel}</text>}
    </ChartSvg>
  );
}

// Line color k: the palette, then two more, then evenly spread hues so every line stays distinct.
export function survShapColor(pal, k) {
  const more = [...pal, "#9C755F", "#BAB0AC"];
  if (k < more.length) return more[k];
  const h = ((k - more.length) * 137.5) % 360, c = 0.55 * (1 - Math.abs(2 * 0.45 - 1));
  const x = c * (1 - Math.abs(((h / 60) % 2) - 1)), m = 0.45 - c / 2;
  const [r, g, b] = h < 60 ? [c, x, 0] : h < 120 ? [x, c, 0] : h < 180 ? [0, c, x] : h < 240 ? [0, x, c] : h < 300 ? [x, 0, c] : [c, 0, x];
  return `#${[r, g, b].map((v) => Math.round((v + m) * 255).toString(16).padStart(2, "0")).join("")}`;
}

// SurvSHAP(t): mean |SHAP| of the predicted survival probability over the samples at each time,
// one line per top feature, as survshap's plot_mean_abs_shap_values: a risk table (at risk, events,
// censored at each time tick) under the plot and a legend in SVG. n = number of features shown.
export function SurvShapLines({ data, n = 10, width = 560 }) {
  const theme = useChartTheme();
  const tu = useTimeUnit();
  const ov = usePlotColors();
  const pal = usePalette() || JOURNAL_PALETTES.generic;
  const rows = (data?.rows || []).slice(0, n), t = data?.t || [];
  if (!rows.length || !t.length) return null;
  const legendRows = Math.ceil(rows.length / 4);
  const plotH = 250, padL = 84, padT = 14, padR = 14;
  const axisY = padT + plotH, tableY = axisY + 52, legendY = tableY + 3 * 15 + 12;
  const H = legendY + legendRows * 16 + 4;
  const tMax = t[t.length - 1] || 1;
  const yTop = Math.max(...rows.flatMap((r) => r.v)) || 1;
  const yt = niceTicks(0, yTop, 4);
  const yMax = Math.max(yTop, yt[yt.length - 1]);
  const X = (v) => padL + (v / tMax) * (width - padL - padR);
  const Y = (v) => padT + (1 - v / yMax) * plotH;
  const col = (k) => ov?.[k] ?? survShapColor(pal, k);
  const colW = (width - 40) / 4;
  const ticks = timeTicks(tMax);
  const ct = data.cohort?.t || [], ce = data.cohort?.e || [];
  const table = ticks.map((v) => {
    let atRisk = 0, events = 0, censored = 0;
    ct.forEach((x, i) => { if (x > v) atRisk += 1; else if (ce[i]) events += 1; else censored += 1; });
    return [atRisk, events, censored];
  });
  return (
    <ChartSvg w={width} h={H}>
      {yt.map((g) => (
        <g key={g}>
          <line x1={padL} y1={Y(g)} x2={width - padR} y2={Y(g)} stroke="#f1f5f9" />
          <text x={padL - 6} y={Y(g) + 3} textAnchor="end" fontSize="9.5" fill="#94a3b8" className="tnum">{g}</text>
        </g>
      ))}
      {ticks.map((v) => (
        <text key={v} x={X(v)} y={axisY + 15} textAnchor="middle" fontSize="9.5" fill="#94a3b8" className="tnum">{Math.round(v)}</text>
      ))}
      <line x1={padL} y1={axisY} x2={width - padR} y2={axisY} stroke="#cbd5e1" />
      <line x1={padL} y1={padT} x2={padL} y2={axisY} stroke="#cbd5e1" />
      {rows.map((r, k) => (
        <path key={r.name} d={r.v.map((v, i) => `${i ? "L" : "M"}${X(t[i]).toFixed(1)},${Y(v).toFixed(1)}`).join(" ")} fill="none" stroke={col(k)} strokeWidth={lw(theme, 2)} strokeLinejoin="round">
          <title>{r.name}</title>
        </path>
      ))}
      <text x={(padL + width) / 2} y={axisY + 32} textAnchor="middle" fontSize="11.5" fill="#64748b">Time ({tu.label})</text>
      <text x={13} y={padT + plotH / 2} textAnchor="middle" fontSize="11.5" fill="#64748b" transform={`rotate(-90 13 ${padT + plotH / 2})`}>mean(|SHAP value|)</text>
      {ct.length > 0 && ["at risk", "events", "censored"].map((lab, j) => (
        <g key={lab}>
          <text x={padL - 24} y={tableY + j * 15} textAnchor="end" fontSize="9.5" fill="#64748b">{lab}</text>
          {ticks.map((v, i) => <text key={v} x={X(v)} y={tableY + j * 15} textAnchor="middle" fontSize="9.5" fill="#334155" className="tnum">{table[i][j]}</text>)}
        </g>
      ))}
      {rows.map((r, k) => {
        const x = 40 + (k % 4) * colW, y = legendY + Math.floor(k / 4) * 16;
        return (
          <g key={r.name}>
            <line x1={x} y1={y - 4} x2={x + 16} y2={y - 4} stroke={col(k)} strokeWidth="2.5" />
            <text x={x + 21} y={y} fontSize="10.5" fill="#334155" fontFamily="ui-monospace, monospace">{r.name.length > 14 ? `${r.name.slice(0, 13)}…` : r.name}</text>
          </g>
        );
      })}
    </ChartSvg>
  );
}

// Forest plot of hazard ratios with 95% CIs on a log scale; HR above 1 and below 1 in different colors.
export function HazardForest({ rows, plotW = 380 }) {
  const ov = usePlotColors();
  const upCol = ov?.[0] ?? ACCENT, downCol = ov?.[1] ?? BRAND;
  const padL = 2, rowH = 30, padT = 30, padB = 34, padR = 178;
  const labelW = padL + monoW(rows.map((r) => r.name), 12) + 14;
  const width = labelW + plotW + padR;
  const H = rows.length * rowH + padT + padB;
  const lo = Math.min(0.3, ...rows.map((r) => r.lo)) * 0.9;
  const hi = Math.max(3, ...rows.map((r) => r.hi)) * 1.1;
  const lx = Math.log(lo), hx = Math.log(hi);
  const X = (v) => labelW + ((Math.log(v) - lx) / (hx - lx)) * (width - labelW - padR);
  const ticks = [0.5, 1, 2, 4].filter((t) => t >= lo && t <= hi);
  return (
    <ChartSvg w={width} h={H}>
      <text x={padL} y={16} fontSize="11.5" fontWeight="700" fill="#0f172a">Feature</text>
      <text x={(labelW + width - padR) / 2} y={16} textAnchor="middle" fontSize="11.5" fontWeight="700" fill="#0f172a">Hazard ratio per 1 SD</text>
      <text x={width - padR + 10} y={16} fontSize="11.5" fontWeight="700" fill="#0f172a">HR (95% CI)</text>
      <text x={width - 4} y={16} textAnchor="end" fontSize="11.5" fontWeight="700" fill="#0f172a">p</text>
      {ticks.map((t) => (
        <g key={t}>
          <line x1={X(t)} y1={padT - 6} x2={X(t)} y2={H - padB} stroke={t === 1 ? "#94a3b8" : "#f1f5f9"} strokeDasharray={t === 1 ? "0" : "0"} />
          <text x={X(t)} y={H - padB + 14} textAnchor="middle" fontSize="9.5" fill="#94a3b8" className="tnum">{t}</text>
        </g>
      ))}
      {rows.map((r, i) => {
        const cy = padT + i * rowH + rowH / 2;
        const col = r.hr >= 1 ? upCol : downCol;
        return (
          <g key={r.name} className="svg-dot">
            <title>{`${r.name} · HR ${r.hr.toFixed(2)} (${r.lo.toFixed(2)}–${r.hi.toFixed(2)}) · p ${fmtP(r.p)}`}</title>
            <text x={padL} y={cy + 4} textAnchor="start" fontSize="12" className="font-mono" fill="#334155">{r.name}</text>
            <line x1={X(r.lo)} y1={cy} x2={X(r.hi)} y2={cy} stroke={col} strokeWidth="1.6" />
            <line x1={X(r.lo)} y1={cy - 3.5} x2={X(r.lo)} y2={cy + 3.5} stroke={col} strokeWidth="1.6" />
            <line x1={X(r.hi)} y1={cy - 3.5} x2={X(r.hi)} y2={cy + 3.5} stroke={col} strokeWidth="1.6" />
            <rect x={X(r.hr) - 4} y={cy - 4} width={8} height={8} rx="1.5" fill={col} transform={`rotate(45 ${X(r.hr)} ${cy})`} />
            <text x={width - padR + 10} y={cy + 4} textAnchor="start" fontSize="10.5" fill="#334155" className="tnum">{r.hr.toFixed(2)} ({r.lo.toFixed(2)}–{r.hi.toFixed(2)})</text>
            <text x={width - 4} y={cy + 4} textAnchor="end" fontSize="10.5" fill={r.p < 0.05 ? "#0f172a" : "#64748b"} fontWeight={r.p < 0.05 ? "700" : "400"} className="tnum">{fmtP(r.p)}</text>
          </g>
        );
      })}
    </ChartSvg>
  );
}

// ---- Feature overlap: Venn and UpSet ----
// Colors for the sets in Venn and UpSet plots.
export const VENN_COLORS = ["#1E40AF", "#B45309", "#059669", "#7c3aed", "#dc2626", "#0891b2", "#65a30d", "#db2777", "#4f46e5", "#a16207"];
const bitCount = (m) => { let c = 0; while (m) { c += m & 1; m >>= 1; } return c; };

// Counts elements by their exact set membership, keyed by a bitmask of the sets that contain them.
function exclusiveCounts(tops) {
  const universe = new Map();
  tops.forEach((s, i) => s.forEach((e) => universe.set(e, (universe.get(e) || 0) | (1 << i))));
  const counts = {};
  universe.forEach((mask) => { counts[mask] = (counts[mask] || 0) + 1; });
  return counts;
}

// Ellipse layouts [cx, cy, rx, ry, rotation] for 2-, 3- and 4-set Venn diagrams.
const VENN_SHAPES = {
  2: [[118, 150, 84, 84, 0], [182, 150, 84, 84, 0]],
  3: [[122, 120, 76, 76, 0], [178, 120, 76, 76, 0], [150, 170, 76, 76, 0]],
  4: [[119, 166, 120.5, 64.3, 30.1], [149.6, 137.3, 120.5, 64.3, 30.1], [150.4, 137.3, 120.5, 64.3, -30.1], [181, 166, 120.5, 64.3, -30.1]],
};
// True when a point lies inside a rotated ellipse.
const inShape = (x, y, [cx, cy, rx, ry, deg]) => {
  const t = (deg * Math.PI) / 180, dx = x - cx, dy = y - cy;
  const u = dx * Math.cos(t) + dy * Math.sin(t), v = -dx * Math.sin(t) + dy * Math.cos(t);
  return (u / rx) ** 2 + (v / ry) ** 2 <= 1;
};

// Label position for each Venn region: the grid point farthest from the region's edges.
function regionAnchors(shapes, size, step = 3) {
  const n = Math.ceil(size / step), mask = new Int32Array(n * n), dist = new Int32Array(n * n).fill(-1), q = [];
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    let m = 0; shapes.forEach((c, k) => { if (inShape(i * step, j * step, c)) m |= 1 << k; });
    mask[j * n + i] = m;
  }
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const m = mask[j * n + i];
    const edge = i === 0 || j === 0 || i === n - 1 || j === n - 1 || mask[j * n + i - 1] !== m || mask[j * n + i + 1] !== m || mask[(j - 1) * n + i] !== m || mask[(j + 1) * n + i] !== m;
    if (edge) { dist[j * n + i] = 0; q.push(j * n + i); }
  }
  for (let h = 0; h < q.length; h++) {
    const c = q[h], i = c % n, j = (c - i) / n;
    for (const d of [c - 1, c + 1, c - n, c + n]) {
      if (d < 0 || d >= n * n || dist[d] !== -1 || (d === c - 1 && i === 0) || (d === c + 1 && i === n - 1)) continue;
      dist[d] = dist[c] + 1; q.push(d);
    }
  }
  const best = {};
  for (let c = 0; c < n * n; c++) {
    const m = mask[c];
    if (m && (!best[m] || dist[c] > best[m].d)) best[m] = { d: dist[c], x: (c % n) * step, y: Math.floor(c / n) * step };
  }
  return best;
}

// Short model name for Venn labels: the abbreviation in brackets when there is one, else a common abbreviation of long names.
const VENN_SHORT = { "Support Vector Machine": "SVM", "Logistic Regression": "LR", "Random Survival Forest": "RSF", "Gradient-Boosted Cox": "GB Cox" };
const vennName = (l) => l.match(/\(([^)]+)\)\s*$/)?.[1] || VENN_SHORT[l] || l;

// Shared features of each overlap region, keyed by the region's set mask.
function overlapMembers(tops) {
  const universe = new Map();
  tops.forEach((s, i) => s.forEach((e) => universe.set(e, (universe.get(e) || 0) | (1 << i))));
  const out = {};
  universe.forEach((m, e) => { if (bitCount(m) >= 2) (out[m] = out[m] || []).push(e); });
  Object.values(out).forEach((l) => l.sort((a, b) => String(a).localeCompare(String(b))));
  return out;
}

const LIST_MAX = 25, LIST_LH = 14, LIST_GAP = 12, LIST_OFF = 36;
// Boxes listing the features of each overlap region, stacked on the left or right of the diagram and tied to their region by an arrow.
function overlapBoxes(tops, anchors, shapes, size, n) {
  const members = overlapMembers(tops);
  const vMin = Math.min(...shapes.map(([cx, , rx]) => cx - rx)), vMax = Math.max(...shapes.map(([cx, , rx]) => cx + rx));
  const sides = { left: [], right: [] };
  Object.entries(members).sort(([a], [b]) => anchors[a].y - anchors[b].y).forEach(([m, list]) => {
    const a = anchors[m], shown = list.length > LIST_MAX ? [...list.slice(0, LIST_MAX - 1), `+${list.length - LIST_MAX + 1} more`] : list;
    const box = { m: +m, a, lines: shown, all: bitCount(+m) === n, h: shown.length * LIST_LH + 10, w: 26 + Math.max(...shown.map((t) => String(t).length)) * 7 };
    const h = (k) => sides[k].reduce((t, b) => t + b.h, 0);
    const side = a.x < size / 2 - 2 ? "left" : a.x > size / 2 + 2 ? "right" : h("right") <= h("left") ? "right" : "left";
    sides[side].push(box);
  });
  const out = [];
  for (const [side, boxes] of Object.entries(sides)) {
    let y = -Infinity;
    boxes.forEach((b) => {
      b.y = Math.max(b.a.y - b.h / 2, y);
      y = b.y + b.h + LIST_GAP;
      b.x = side === "left" ? vMin - LIST_OFF - b.w : vMax + LIST_OFF;
      b.side = side;
      out.push(b);
    });
  }
  return out;
}

// Venn diagram of feature overlap for 2-4 sets, with the set names outside the circles (2-3 sets) or in a legend (4 sets); uses an UpSet plot for more sets or when asked.
// With lists, the features of each overlap region are listed in boxes beside the diagram; offsets moves boxes by region, and onOffsets makes them draggable.
export function Venn({ tops, labels, kind, lists = false, offsets = {}, onOffsets }) {
  const [drag, setDrag] = useState(null);
  const ov = usePlotColors();
  const vc = ov || VENN_COLORS;
  const n = tops.length;
  if (n < 2) return null;
  if (kind === "upset" || (kind !== "venn" && n > 4)) return <UpSet tops={tops} labels={labels} />;
  const size = 300;
  const shapes = VENN_SHAPES[n];
  const counts = exclusiveCounts(tops);
  const anchors = regionAnchors(shapes, size);
  labels = labels.map(vennName);
  const ext = shapes.map(([, cy, rx, ry, deg]) => {
    const t = (deg * Math.PI) / 180;
    return Math.hypot(rx * Math.sin(t), ry * Math.cos(t)) + cy;
  });
  const shapeTop = Math.min(...shapes.map(([, cy], i) => 2 * cy - ext[i]));
  const shapeBottom = Math.max(...ext);
  const textW = (l) => l.length * 8.6;
  const beside = n <= 3 ? shapes.map(([cx, cy, r], i) => {
    if (n === 3 && i === 2) return { x: cx, y: cy + r + 22, anchor: "middle" };
    const left = cx < size / 2, half = textW(labels[i]) / 2;
    const x = left ? Math.min(cx - r * 0.45, size / 2 - 8 - half) : Math.max(cx + r * 0.45, size / 2 + 8 + half);
    return { x, y: cy - r - 10, anchor: "middle" };
  }) : null;
  const span = (i) => {
    const { x, anchor } = beside[i], w = textW(labels[i]);
    return anchor === "end" ? [x - w, x] : anchor === "start" ? [x, x + w] : [x - w / 2, x + w / 2];
  };
  const boxes = lists ? overlapBoxes(tops, anchors, shapes, size, n) : [];
  boxes.forEach((b) => {
    const [ox, oy] = drag?.m === b.m ? drag.off : offsets[b.m] || [0, 0];
    b.x += ox; b.y += oy;
  });
  const minX = Math.min(...shapes.map(([cx, , rx]) => cx - rx), ...(beside ? labels.map((_, i) => span(i)[0]) : [0]), ...boxes.map((b) => b.x)) - 10;
  const maxX = Math.max(...shapes.map(([cx, , rx]) => cx + rx), ...(beside ? labels.map((_, i) => span(i)[1]) : [size]), ...boxes.map((b) => b.x + b.w)) + 10;
  const top = Math.min(shapeTop, ...(beside ? beside.map((b) => b.y - 18) : []), ...boxes.map((b) => b.y)) - 8;
  const bottom = Math.max(shapeBottom, ...(beside ? beside.map((b) => b.y + 6) : []), ...boxes.map((b) => b.y + b.h));
  const itemW = labels.map((l) => 22 + l.length * 6.8);
  const W = Math.max(maxX - minX, beside ? 0 : Math.max(...itemW) + 20);
  const dx = (W - (maxX - minX)) / 2 - minX;
  const rows = [[]];
  let rowW = 0;
  if (!beside) labels.forEach((l, i) => {
    if (rowW && rowW + 18 + itemW[i] > W - 20) { rows.push([]); rowW = 0; }
    rows[rows.length - 1].push(i);
    rowW += (rowW ? 18 : 0) + itemW[i];
  });
  const legendY = bottom - top + 22;
  const H = beside ? bottom - top + 12 : legendY + rows.length * 20;
  // While a box is dragged the canvas keeps its size, so the box stays under the pointer; it is refitted on release.
  const frame = drag ? drag.frame : { W, H, dx, top };
  const svgPoint = (e) => {
    const m = e.currentTarget.ownerSVGElement.getScreenCTM().inverse();
    return [e.clientX * m.a + e.clientY * m.c + m.e, e.clientX * m.b + e.clientY * m.d + m.f];
  };
  const startDrag = (e, b) => {
    if (!onOffsets) return;
    e.preventDefault();
    e.currentTarget.setPointerCapture(e.pointerId);
    setDrag({ m: b.m, p: svgPoint(e), base: offsets[b.m] || [0, 0], off: offsets[b.m] || [0, 0], frame: { W, H, dx, top } });
  };
  const moveDrag = (e) => {
    if (!drag) return;
    const [x, y] = svgPoint(e);
    setDrag({ ...drag, off: [drag.base[0] + x - drag.p[0], drag.base[1] + y - drag.p[1]] });
  };
  const endDrag = () => {
    if (!drag) return;
    onOffsets({ ...offsets, [drag.m]: drag.off });
    setDrag(null);
  };
  return (
    <div>
      <ChartSvg w={frame.W} h={frame.H}>
        <g transform={`translate(${frame.dx} ${-frame.top})`}>
          {shapes.map(([cx, cy, rx, ry, deg], i) => (
            <ellipse key={i} cx={cx} cy={cy} rx={rx} ry={ry} transform={`rotate(${deg} ${cx} ${cy})`}
              fill={vc[i % vc.length]} opacity="0.16" stroke={vc[i % vc.length]} strokeWidth="1.5" />
          ))}
          {Object.entries(anchors).map(([m, a]) => (
            <text key={m} x={a.x} y={a.y + 4} textAnchor="middle" fontWeight="700"
              fontSize={bitCount(+m) === n ? 15 : 12} fill={counts[m] ? "#0f172a" : "#94a3b8"}>{counts[m] || 0}</text>
          ))}
          {boxes.length > 0 && (
            <defs><marker id="venn-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="#334155" /></marker></defs>
          )}
          {boxes.map((b) => {
            const ex = b.side === "left" ? b.x + b.w : b.x, ey = Math.min(Math.max(b.a.y, b.y + 8), b.y + b.h - 8);
            const sx = b.a.x + (b.side === "left" ? -12 : 12);
            return (
              <g key={b.m}>
                <line x1={sx} y1={b.a.y} x2={ex} y2={ey} stroke="#334155" strokeWidth="1" markerEnd="url(#venn-arrow)" />
                <g onPointerDown={(e) => startDrag(e, b)} onPointerMove={moveDrag} onPointerUp={endDrag} onPointerCancel={endDrag}
                  style={onOffsets ? { cursor: drag?.m === b.m ? "grabbing" : "grab", touchAction: "none", userSelect: "none" } : undefined}>
                  <rect x={b.x} y={b.y} width={b.w} height={b.h} fill="#fff" stroke={drag?.m === b.m ? "#1E40AF" : "#94a3b8"} strokeWidth="1" strokeDasharray="4 3" />
                  {b.lines.map((t, k) => (
                    <text key={k} x={b.x + 8} y={b.y + 15 + k * LIST_LH} fontSize="11" fontWeight={b.all ? 700 : 400} fill="#0f172a">• {t}</text>
                  ))}
                </g>
              </g>
            );
          })}
          {beside && labels.map((l, i) => (
            <text key={l} x={beside[i].x} y={beside[i].y} textAnchor={beside[i].anchor} fontSize="15" fontWeight="700" fill={vc[i % vc.length]}>{l}</text>
          ))}
        </g>
        {!beside && rows.map((row, r) => {
          const total = row.reduce((acc, i) => acc + itemW[i], 0) + 18 * (row.length - 1);
          let x = (frame.W - total) / 2;
          return row.map((i) => {
            const x0 = x;
            x += itemW[i] + 18;
            return (
              <g key={labels[i]} transform={`translate(${x0} ${legendY + r * 20})`}>
                <circle cx="6" cy="-4" r="6" fill={vc[i % vc.length]} fillOpacity="0.35" stroke={vc[i % vc.length]} strokeWidth="1.5" />
                <text x="18" y="0" fontSize="12.5" fontWeight="600" fill="#334155">{labels[i]}</text>
              </g>
            );
          });
        })}
      </ChartSvg>
    </div>
  );
}

// Hex color to [r, g, b], and the average color of several hex colors.
const hexRgb = (h) => { const v = parseInt(h.replace("#", ""), 16); return [(v >> 16) & 255, (v >> 8) & 255, v & 255]; };
const mixColors = (cols) => {
  const rgb = cols.map(hexRgb).reduce((a, c) => a.map((x, i) => x + c[i] / cols.length), [0, 0, 0]);
  return `#${rgb.map((x) => Math.round(x).toString(16).padStart(2, "0")).join("")}`;
};
const niceStep = (max, n = 4) => {
  const raw = Math.max(1, max) / n, p = 10 ** Math.floor(Math.log10(raw)), m = raw / p;
  return Math.max(1, (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * p);
};
// UpSet plot: bars of exclusive intersection sizes (largest first), membership dots and set-size bars.
export function UpSet({ tops, labels, maxCols = 40 }) {
  const ov = usePlotColors();
  const n = tops.length;
  const setCol = labels.map((_, i) => ov?.[i] || VENN_COLORS[i % VENN_COLORS.length]);
  const counts = exclusiveCounts(tops);
  const cols = Object.entries(counts).map(([m, c]) => ({ m: +m, c, k: bitCount(+m) }))
    .sort((a, b) => b.c - a.c || b.k - a.k || a.m - b.m).slice(0, maxCols)
    .map((c) => ({ ...c, color: mixColors(labels.map((_, r) => r).filter((r) => (c.m >> r) & 1).map((r) => setCol[r])) }));
  const sizes = tops.map((t) => t.size ?? t.length ?? 0);
  const rowH = 24, colW = 24, labW = Math.max(124, ...labels.map((l) => l.length * 6.3 + 6)), setW = 96, barH = 150, T = 14;
  const x0 = labW + 14, xm = x0 + cols.length * colW, xs = xm + 12, W = xs + setW + 28;
  const yBase = T + barH, y0 = yBase + 12, H = y0 + n * rowH + 34;
  const maxC = Math.max(1, ...cols.map((c) => c.c)), maxS = Math.max(1, ...sizes);
  const step = niceStep(maxC), sstep = niceStep(maxS, 3);
  const topC = Math.ceil(maxC / step) * step, topS = Math.ceil(maxS / sstep) * sstep;
  const yOf = (v) => yBase - (v / topC) * (barH - 16);
  const sx = (v) => (v / topS) * (setW - 10);
  return (
    <div>
      <ChartSvg w={W} h={H}>

        <line x1={x0 - 6} x2={x0 - 6} y1={yOf(topC)} y2={yBase} stroke="#334155" />
        {Array.from({ length: topC / step + 1 }, (_, i) => i * step).map((v) => (
          <g key={v}>
            <line x1={x0 - 10} x2={x0 - 6} y1={yOf(v)} y2={yOf(v)} stroke="#334155" />
            <text x={x0 - 13} y={yOf(v) + 3} textAnchor="end" fontSize="9" fill="#475569">{v}</text>
          </g>
        ))}
        <text transform={`translate(${x0 - 30} ${T + barH / 2}) rotate(-90)`} textAnchor="middle" fontSize="10" fill="#334155">Intersection size</text>
        <line x1={x0 - 6} x2={xm} y1={yBase} y2={yBase} stroke="#334155" />

        {labels.map((_, r) => r % 2 === 0 && <rect key={r} x={x0 - 4} y={y0 + r * rowH} width={xm - x0 + 8} height={rowH} fill="#f1f5f9" />)}
        {cols.map((c, i) => {
          const x = x0 + i * colW + colW / 2;
          const on = labels.map((_, r) => (c.m >> r) & 1);
          const first = on.indexOf(1), last = on.lastIndexOf(1);
          return (
            <g key={c.m}>
              <title>{`${labels.filter((_, r) => on[r]).join(" ∩ ")}: ${c.c}`}</title>
              <rect x={x - 8} y={yOf(c.c)} width={16} height={yBase - yOf(c.c)} fill={c.color} />
              <text x={x} y={yOf(c.c) - 3} textAnchor="middle" fontSize="9" fontWeight="600" fill="#334155">{c.c}</text>
              {on.map((v, r) => (v ? null : <circle key={r} cx={x} cy={y0 + r * rowH + rowH / 2} r={7} fill="#d4d4d8" />))}
              {first !== last && <line x1={x} x2={x} y1={y0 + first * rowH + rowH / 2} y2={y0 + last * rowH + rowH / 2} stroke={c.color} strokeWidth="4" />}
              {on.map((v, r) => (v ? <circle key={r} cx={x} cy={y0 + r * rowH + rowH / 2} r={7} fill={setCol[r]} /> : null))}
            </g>
          );
        })}
        {labels.map((l, r) => {
          const y = y0 + r * rowH + rowH / 2, w = sx(sizes[r]);
          return (
            <g key={l}>
              <text x={x0 - 10} y={y + 4} textAnchor="end" fontSize="11" fill="#0f172a">{l}</text>
              <rect x={xs} y={y - 8} width={w} height={16} fill={setCol[r]} />
              <text x={xs + w + 3} y={y + 3} fontSize="9" fill="#334155">{sizes[r]}</text>
            </g>
          );
        })}

        <line x1={xs} x2={xs + sx(topS)} y1={y0 + n * rowH + 4} y2={y0 + n * rowH + 4} stroke="#334155" />
        {Array.from({ length: topS / sstep + 1 }, (_, i) => i * sstep).map((v) => (
          <g key={v}>
            <line x1={xs + sx(v)} x2={xs + sx(v)} y1={y0 + n * rowH + 4} y2={y0 + n * rowH + 8} stroke="#334155" />
            <text x={xs + sx(v)} y={y0 + n * rowH + 17} textAnchor="middle" fontSize="9" fill="#475569">{v}</text>
          </g>
        ))}
        <text x={xs + (setW - 10) / 2} y={y0 + n * rowH + 30} textAnchor="middle" fontSize="10" fill="#334155">Set size</text>
      </ChartSvg>
      {Object.keys(counts).length > cols.length && (
        <div className="mt-1 text-xs text-ink-faint">Showing the {cols.length} largest of {Object.keys(counts).length} model combinations.</div>
      )}
    </div>
  );
}
