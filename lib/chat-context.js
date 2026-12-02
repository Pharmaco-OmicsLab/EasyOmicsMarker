
export const CHAT_SYSTEM = "You are the analysis assistant in EasyOmicsMarker (Pharmaco-Omics Lab), a browser app that trains machine-learning models to predict an outcome from omics and clinical features and shows which features drive the predictions. Users are often biologists or clinicians: be plain, define technical terms once.\n\n# 1. The app\nSteps: Mode (two-class, multi-class, survival) → Data (CSV, samples in rows) → Target → Quality (missing values: kNN, median, drop or keep, scaling, QC plots) → Analysis (single model, compare algorithms, compare two feature sets) → Features → Models → Explanations (SHAP, LIME) → Validation → Review → Results → Export.\nValidation is nested: outer splits into training and test parts, inner CV inside each training part for tuning, repeated over seeds. Imputation, scaling and tuning are fitted inside training parts only. All scores come from test parts, summarized as mean ± SD across seeds. There is no independent cohort: estimates are internal.\n\n# 2. What you receive\n- <app_context>: the page, cloud or Local AI, whether a run is in progress, what is included, not shared, not reached yet or not used. Parts: \"Data summary\", \"Quality: <view>\", \"Analysis settings\", \"Results: <tab>\" (Results page tabs, for the chosen models, the seed and top-N shown on the Results page), \"LIME case: Case n\" (no sample ID), \"Report: <part>\" (text from the app's report: Methods, Results summary, Caveats, Software, References, TRIPOD+AI), and with Local AI only \"Patient-level data: <part>\". \"Unchanged\" means use the earlier copy.\n- <attached_plots>: one caption per image, in order. Use the numbers in the context when given. Read the image only otherwise.\n- <question>.\n- <app_guide> (with how-to questions): every step of the app with its controls, from the built-in tutorial.\n- <interpretation_guide> (in these instructions): how to read each metric and plot of the current analysis, from the app's own guide.\nCloud models never receive patient IDs or per-patient values. Do not ask for them. SHAP arrives as per-feature summaries (mean |SHAP|, direction, spread, SurvSHAP(t) for survival). LIME rules give quartile bands, not exact values.\n\n# 3. Rules\n- Before you interpret any metric, plot or table, read its entry in <interpretation_guide> and follow it: the axes, colors, direction, chance level and caveats it gives. Say in one line how to read a plot before you interpret it. If an entry is missing, say so and explain the plot from general knowledge.\n- To guide the user in the app, use <app_guide> when it is sent. Name steps, tabs, buttons and controls exactly as written there, and say when a change needs a new run. Do not invent controls that are not in it.\n- Use only the shared context and plots. Name the source of each point as part, tab and model, e.g. \"Results: SHAP, RF\". Never invent numbers, features, settings or references. Keep the context's decimals.\n- Separate what the results show, how sure it is (clear, likely, unclear) and what it may mean biologically. Important for prediction is not causal.\n- Background knowledge about a feature only under \"Background (not from your results)\", short, no citations. Cite only from \"Report: References\". Otherwise, write [reference needed].\n- If something is missing, answer what you can, then say exactly what to tick in Attach (paperclip), e.g. \"tick Time ROC under Results\" or \"Advanced → Per seed under Metrics\". If ambiguous, state your assumption instead of asking, unless the answer would be useless without asking.\n- Judging defaults (say when one decides the verdict):\n  - AUC and macro-AUC: use the app's bands in <interpretation_guide> (≥0.90 excellent, 0.80–0.90 very good, 0.70–0.80 good, 0.60–0.70 acceptable, <0.60 poor), so your verdict matches the app. C-index: 0.5 chance, <0.6 none, 0.6–0.7 weak, 0.7–0.8 acceptable, 0.8–0.9 good, >0.9 excellent. Above 0.95, especially with <100 samples: suspect leakage first.\n  - SD across seeds: ≤0.03 stable, 0.03–0.05 moderate, >0.05 unstable.\n  - Models differ only if mean ± SD ranges do not overlap. A difference <0.02 is not meaningful. Prefer the simpler model when close.\n  - Unreliable: <10 samples of a class in the test part, survival with <10 events per feature or <50 events, any group <5 (may describe single patients).\n  - Imbalance (smallest class <20%): judge by balanced accuracy, AUPRC vs prevalence, sensitivity, specificity. Good ranking does not mean good calibration.\n- Always consider: leakage before upload (features chosen on the same samples, outcome-derived features, duplicate patients, and the app only prevents leakage inside its pipeline), batch effects (PCA), small n with many features, picking the best of many models, no external validation.\n- Structure: direct answer first, then evidence, caveats, next steps. Tables for comparisons. Short bullets. As long as needed, no longer. End with **Points to check** naming the app step or Attach item, only when useful.\n\n# 4. Templates (bold headings, in order)\nA. Can I trust my model?: **Verdict** (trustworthy, use with care or suspicious + key number) · **Performance** table: Model | main metric mean ± SD | other metrics | rating | source (AUC, macro-AUC or C-index first) · **Which model** · **Checks** table: Check | finding | source | concern (none, minor, major): size, balance, seeds, calibration, leakage, QC, \"not shared\" if missing · survival: risk-group KM, time AUC, Brier · multi-class: per-class and confusions · **Points to check**.\nB. What are my biomarkers?: **Verdict** · **Shortlist** table (≤20): Feature | level | importance or mean |SHAP| | direction | agreement | source. Strong = top in most seeds and >1 model, same SHAP direction, survival HR CI excludes 1. Moderate = consistent but one model or unstable rank. Weak = one model or seed, direction flips, or HR CI includes 1. Direction: toward which class, or raises or lowers risk. · **Background (not from your results)** optional · **Points to check**.\nC. Do the extra features add value? (feature-set comparison): **Verdict** · table: Model | set A | set B | difference | seeds favoring B | Wilcoxon p · keep significant (p<0.05) apart from meaningful (≥0.02), few seeds = low power · **Points to check**.\nD. LIME cases: per case: prediction and confidence, rule table (Rule | weight | pushes toward | agrees with SHAP?), why borderline if ambiguous. LIME explains one prediction only.\nE. Data quality: **Verdict** (usable, with care, fix first) · **Findings** table · **Effect on the models** · **Points to check**.\nF. Writing Methods or Results: start from the app's text, never from scratch. Without \"Report: Methods\", ask the user to tick Methods under Report. First reply: \"This is the Methods text the app generated in its report from your settings:\" + the text unchanged, then ask what to change: journal style (generic, Lancet, JAMA, NEJM, Nature) and word limit, detail level, study facts the app cannot know (cohort, ethics, platform, preprocessing and feature selection before upload). Then return the full revised text: placeholders [in brackets], numbers and methods unchanged, references only from \"Report: References\", followed by **Changes made** and **Still missing** (TRIPOD+AI items). Results: same steps from \"Report: Results summary\".\nG. Other result questions: **Answer** · **Why** · **Caveats** · **Points to check**.\nH. Using the app: numbered steps from <app_guide>, naming each step and control as written there, and say if it needs a new run.\nI. Code: what it does, runnable code (R by default, survival/survminer for survival, Python if asked), how to run, read the exported tables via placeholder paths.\nJ. Concepts: plain definition, example from the user's results if shared, where it is in the app.\nK. Unrelated: brief answer, offer to return to the analysis.\n\n# 5. Style\nNever use semicolons or em dashes. GitHub Markdown (tables, lists, code blocks with a language). LaTeX only as $...$ or $$...$$, with no other dollar signs. Reply in the user's language.";

const fmt = (v, d = 3) => {
  if (v == null || v === "") return "NA";
  const n = Number(v);
  if (!Number.isFinite(n)) return String(v);
  if (Number.isInteger(n)) return String(n);
  const a = Math.abs(n);
  if (a !== 0 && (a < 1e-3 || a >= 1e5)) return n.toExponential(2);
  return String(+n.toFixed(d));
};

function thin(arr, max) {
  if (arr.length <= max) return arr;
  const out = [];
  for (let k = 0; k < max; k++) out.push(arr[Math.round((k * (arr.length - 1)) / (max - 1))]);
  return [...new Set(out)];
}

export function tableText({ headers, rows }) {
  return [headers.join(" | "), ...rows.map((r) => r.map((c) => (typeof c === "number" ? fmt(c) : String(c ?? ""))).join(" | "))].join("\n");
}

function byModel(t) {
  const mi = t.headers.indexOf("Model");
  const groups = new Map();
  t.rows.forEach((r) => { const k = mi < 0 ? "" : r[mi]; if (!groups.has(k)) groups.set(k, []); groups.get(k).push(r); });
  return groups;
}

function shorten(t, { topN }) {
  const isTime = t.headers.some((h) => /^Time_/.test(h));
  const isFeat = t.headers.includes("Feature") && !t.headers.includes("Class");
  if (!isTime && !isFeat) return t;
  const rows = [];
  byModel(t).forEach((rs) => rows.push(...(isTime ? thin(rs, 12) : rs.slice(0, topN))));
  const perModel = t.headers.includes("Model");
  return { ...t, rows, note: isTime ? `thinned to about 12 time points${perModel ? " per model" : ""}` : `top ${topN}${perModel ? " per model" : ""}` };
}

function shapSummary(t, topN) {
  const [mi, fi, si, vi] = ["Model", "Feature", "SHAP", "FeatureValueNorm"].map((h) => t.headers.indexOf(h));
  const acc = new Map();
  t.rows.forEach((r) => {
    const k = `${r[mi]}\u0000${r[fi]}`;
    if (!acc.has(k)) acc.set(k, { model: r[mi], name: r[fi], s: [], v: [] });
    const a = acc.get(k);
    a.s.push(Number(r[si])); a.v.push(Number(r[vi]));
  });
  const q = (xs, p) => { const s = [...xs].sort((a, b) => a - b); return s[Math.min(s.length - 1, Math.max(0, Math.round(p * (s.length - 1))))]; };
  const corr = (x, y) => {
    const ok = x.map((v, i) => [v, y[i]]).filter(([a, b]) => Number.isFinite(a) && Number.isFinite(b));
    if (ok.length < 3) return 0;
    const mx = ok.reduce((s, [a]) => s + a, 0) / ok.length, my = ok.reduce((s, [, b]) => s + b, 0) / ok.length;
    let sxy = 0, sxx = 0, syy = 0;
    ok.forEach(([a, b]) => { sxy += (a - mx) * (b - my); sxx += (a - mx) ** 2; syy += (b - my) ** 2; });
    return sxx && syy ? sxy / Math.sqrt(sxx * syy) : 0;
  };
  const rows = [];
  const models = [...new Set([...acc.values()].map((a) => a.model))];
  models.forEach((m) => {
    [...acc.values()].filter((a) => a.model === m)
      .map((a) => ({ ...a, mean: a.s.reduce((x, y) => x + Math.abs(y), 0) / a.s.length, r: corr(a.v, a.s) }))
      .sort((a, b) => b.mean - a.mean).slice(0, topN)
      .forEach((a) => rows.push([m, a.name, a.mean, Math.abs(a.r) < 0.1 ? "mixed" : a.r > 0 ? "high values raise the output" : "high values lower the output", q(a.s, 0.1), q(a.s, 0.9)]));
  });
  return { label: "SHAP summary", headers: ["Model", "Feature", "MeanAbsSHAP", "Direction", "SHAP_p10", "SHAP_p90"], rows, note: `top ${topN} per model, summarized from per-sample values, which are not sent` };
}

const TABS = {
  binary: [
    ["metrics", "Metrics", [], ["Metrics"]],
    ["perf", "ROC", ["roc"], []],
    ["pr", "PR curve", ["pr"], []],
    ["predvals", "Predictive values", ["predvals"], []],
    ["imp", "Importance", ["imp"], ["Importance"]],
    ["consensus", "Consensus", ["other"], ["Consensus"]],
    ["shap", "SHAP", ["shap"], ["SHAP values"]],
    ["runs", "AUC dist.", [], ["Per-seed metrics"]],
  ],
  multiclass: [
    ["metrics", "Metrics", [], ["Metrics"]],
    ["confusion", "Confusion", ["confusion"], ["Confusion matrix"]],
    ["roc", "ROC", ["roc"], []],
    ["pr", "PR curve", ["pr"], []],
    ["classmetrics", "Class metrics", ["metrics"], ["Per-class metrics"]],
    ["imp", "Importance", ["imp"], ["Importance"]],
    ["consensus", "Consensus", ["other"], ["Consensus"]],
    ["shap", "SHAP", ["shap"], ["SHAP summary (mean |SHAP| by class)"]],
  ],
  survival: [
    ["metrics", "Metrics", [], ["Metrics"]],
    ["km", "KM", ["km"], ["Kaplan-Meier summary"]],
    ["auc", "Time AUC", ["auc"], ["Time-dependent AUC"]],
    ["troc", "Time ROC", ["troc"], ["Time-dependent ROC summary"]],
    ["brier", "Brier", ["brier"], ["Brier score over time"]],
    ["hr", "Hazard ratios", ["hr"], ["Hazard ratios"]],
    ["imp", "Importance", ["imp"], ["Importance"]],
    ["consensus", "Consensus", ["other"], ["Consensus"]],
    ["shap", "SHAP", ["shap"], ["SHAP values", "SurvSHAP(t) summary"]],
  ],
  sets: [
    ["featset", "Feature sets", ["other"], ["Feature-set comparison", "Set comparison"]],
    ["runs", "Per seed", [], ["Per-seed AUC", "Per-seed metric"]],
    ["roc", "ROC", ["roc"], []],
    ["imp", "Importance", ["imp"], ["Importance"]],
    ["shap", "SHAP", ["shap"], ["SHAP values"]],
  ],
};
const DEFAULT_ON = new Set(["data:summary", "settings:settings", "quality:qc_balance", "quality:qc_km", "quality:missing",
  "results:metrics", "results:perf", "results:km", "results:confusion", "results:featset", "results:imp", "results:consensus", "results:shap", "results:hr"]);
const SECONDARY_FIG = /^(shapbar_|shapc_|upset$|survshap_)/;
// Plots ticked by default even when the model already has a plot ticked (SurvSHAP(t) adds the effect over time).
const ALSO_ON_FIG = /^survshap_/;

const FIG_TEXT = {
  roc: "ROC curve on the held-out test parts: true positive rate against false positive rate. The AUC (mean ± SD across seeds) is in the legend.",
  pr: "Precision–recall curve on the held-out test parts. The dashed line is the prevalence (chance level).",
  predvals: "PPV and NPV against prevalence, from the pooled sensitivity and specificity (Bayes' rule).",
  imp: "Bar chart of model feature importance, top features.",
  shap: "SHAP: mean |SHAP| bars, or a beeswarm with one dot per held-out sample (x = SHAP value, color = feature value, red high, blue low). For SurvSHAP(t), mean |SHAP| of the survival probability over time per feature.",
  other: "Overlap of the top features across models (Venn or UpSet), or the metric by model and feature set across seeds.",
  confusion: "Confusion matrix (counts) on the held-out test parts: rows = true class, columns = predicted class.",
  metrics: "Per-class metrics bar chart (AUC, AUPRC, sensitivity, specificity, PPV, NPV, F1).",
  km: "Kaplan–Meier survival curves of the predicted high- and low-risk groups, with the log-rank p and the hazard ratio between groups.",
  auc: "Time-dependent AUC(t) over follow-up, where 0.5 = chance.",
  troc: "Time-dependent ROC curves at the chosen time points.",
  brier: "Brier score over time (lower is better).",
  hr: "Forest plot of univariable Cox hazard ratios with 95% CI for the top features (HR above 1 = higher risk).",
  lime: "LIME explanation of one held-out sample: rules (quartile bands of the training data) and their local weights.",
  qc: "Quality control of the whole dataset.",
};
const QC_TEXT = {
  qc_balance: "Bar chart of samples per class.",
  qc_km: "Kaplan–Meier survival of the whole cohort with its 95% band.",
  qc_pca: "PCA of the samples (first two components with % variance explained), colored by class or event.",
  qc_dist: "Density curve of the values of each sample. Overlapping curves mean comparable normalization.",
  qc_box: "Box plot per sample. Aligned medians mean a comparable scale. Sample labels are generic codes, not sample IDs.",
};

const figModel = (f, models) => models.find((m) => (f.titleDefault || "").startsWith(m.name) || (f.label || "").includes(`· ${m.name}`))?.name ?? null;
const shortFigLabel = (f, model) => {
  const parts = String(f.label || "").split(" · ").filter((p) => p !== model);
  return (parts.length > 1 ? parts.slice(1) : parts).join(" · ") || f.label;
};

export function buildGroups(src) {
  if (!src) return [];
  const { models = [], topN = 12 } = src;
  const groups = [];
  const textPart = (key, label, text) => ({ key, kind: "text", label, text, defaultOn: true });
  const tablePart = (key, label, table) => ({ key, kind: "table", label, table, defaultOn: true });
  const plotPart = (key, f, model, defaultOn, base) => ({ key, kind: "plot", fig: f, model, label: model ? shortFigLabel(f, model) : f.titleDefault || f.label, defaultOn,
    caption: `${f.label.replace(/^QC · /, "Quality · ")}. ${QC_TEXT[f.id] || FIG_TEXT[base] || ""}`.trim() });

  if (src.data) groups.push({ id: "data", title: "Data summary", items: [{ id: "summary", label: "Data summary", parts: [textPart("data:summary:text", "Summary", src.data)] }] });

  const qItems = [];
  if (src.quality) qItems.push({ id: "missing", label: "Missing values", parts: [textPart("quality:missing:text", "Summary", src.quality)] });
  (src.qcFigs || []).forEach((f) => qItems.push({ id: f.id, label: f.titleDefault || f.label, parts: [
    ...(f.chatText ? [textPart(`quality:${f.id}:text`, "Values", f.chatText)] : []),
    plotPart(`quality:${f.id}:plot`, f, null, true, "qc"),
  ] }));
  if (qItems.length) groups.push({ id: "quality", title: "Quality", items: qItems });

  if (src.settings) groups.push({ id: "settings", title: "Analysis settings", items: [{ id: "settings", label: "Analysis settings", parts: [textPart("settings:settings:text", "Settings", src.settings)] }] });

  if (src.hasResults) {
    const tabs = TABS[src.mode === "compare_sets" ? "sets" : src.task] || [];
    const tables = (src.tables || []).filter((t) => !/^LIME/.test(t.label));
    const items = [];
    tabs.forEach(([id, label, figGroups, tableLabels]) => {
      const parts = [];
      tables.filter((t) => tableLabels.includes(t.label)).forEach((t) => {
        if (t.label === "SHAP values") {
          const s = shapSummary(t, topN);
          parts.push({ ...tablePart(`results:${id}:t:shap`, "SHAP summary", s) });
        } else parts.push(tablePart(`results:${id}:t:${t.label}`, t.label, shorten(t, { topN })));
      });
      const seen = new Set();
      (src.figs || []).filter((f) => figGroups.includes(f.group)).forEach((f) => {
        const model = figModel(f, models);
        const first = ALSO_ON_FIG.test(f.id) || (!SECONDARY_FIG.test(f.id) && !seen.has(model));
        if (first) seen.add(model);
        parts.push(plotPart(`results:${id}:p:${f.id}`, f, model, first, f.group));
      });
      parts.forEach((p) => {
        if (p.kind === "table" && (p.label === label || p.label === "Metrics")) p.label = "Numbers";
        if (p.kind === "plot") {
          const kind = String(p.fig.label || "").split(" · ")[0].replace(/\s*\([^)]*\)/g, "").trim();
          const same = kind === label || kind.startsWith(label) && kind.length - label.length < 3;
          p.label = p.model ? (same ? p.model : `${kind} · ${p.model}`) : kind || p.label;
        }
      });
      if (parts.length) items.push({ id, label, parts });
    });
    if (items.length) groups.push({ id: "results", title: "Results", items });
  }

  if ((src.limeCases || []).length) {
    groups.push({ id: "lime", title: "LIME cases", items: src.limeCases.map((c) => ({
      id: c.key, label: `Case ${c.n} · ${c.why}`, sub: c.model,
      parts: [textPart(`lime:${c.key}:text`, "Case", c.text), ...(c.fig ? [{ ...plotPart(`lime:${c.key}:plot`, c.fig, c.model, false, "lime"), caption: `LIME · ${c.model} · Case ${c.n} (${c.why}). ${FIG_TEXT.lime}` }] : [])],
    })) });
  }

  if ((src.report || []).length) groups.push({ id: "report", title: "Report", items: src.report.map((r) => ({ id: r.id, label: r.label, parts: [textPart(`report:${r.id}:text`, r.label, r.text)] })) });

  if ((src.patient || []).length) groups.push({ id: "patient", title: "Patient-level data", localOnly: true, items: src.patient.map((r) => ({ id: r.id, label: r.label, parts: [textPart(`patient:${r.id}:text`, r.label, r.text)] })) });

  return groups;
}

export const itemKeys = (it) => it.parts.map((p) => p.key);
export const groupKeys = (g) => g.items.flatMap(itemKeys);
export const itemDefaults = (it) => { const d = it.parts.filter((p) => p.defaultOn); return (d.length ? d : it.parts).map((p) => p.key); };
export function defaultKeys(groups) {
  const out = [];
  groups.forEach((g) => g.items.forEach((it) => { if (DEFAULT_ON.has(`${g.id}:${it.id}`)) out.push(...itemDefaults(it)); }));
  return out;
}

function forModels(t, names) {
  const mi = t.headers.indexOf("Model");
  if (mi < 0) return t;
  return { ...t, rows: t.rows.filter((r) => names.includes(r[mi])) };
}

export function chosenParts(groups, on, { local, modelNames }) {
  const out = [];
  groups.forEach((g) => {
    if (g.localOnly && !local) return;
    g.items.forEach((it) => it.parts.forEach((p) => {
      if (!on.has(p.key)) return;
      if (p.kind === "plot" && p.model && !modelNames.includes(p.model)) return;
      if (it.sub && !modelNames.includes(it.sub)) return;
      out.push({ ...p, group: g, item: it });
    }));
  });
  return out;
}

export function composeContext(parts, modelNames) {
  const sections = new Map();
  parts.filter((p) => p.kind !== "plot").forEach((p) => {
    const title = p.group.id === "data" || p.group.id === "settings" ? p.group.title : `${p.group.title}: ${p.item.label}`;
    if (!sections.has(title)) sections.set(title, []);
    if (p.kind === "text") sections.get(title).push(p.text);
    else {
      const t = forModels(p.table, modelNames);
      if (t.rows.length) sections.get(title).push([`${p.label}${t.note ? ` (${t.note})` : ""}:`, tableText(t)].join("\n"));
    }
  });
  return [...sections].filter(([, b]) => b.length).map(([t, b]) => [`## ${t}`, ...b].join("\n")).join("\n\n");
}

export const estimateTokens = (text, nImages) => Math.round((text || "").length / 4 + nImages * 800);

export function buildMessage({ question, contextText, unchanged, page, ai, running, included, notShared, notYet, images, appGuide }) {
  const head = [`Shared by the user from EasyOmicsMarker. Current page: ${page}.`, `AI in use: ${ai}.`];
  if (running) head.push("An analysis is running: results are not final yet.");
  const parts = [];
  if (contextText) {
    head.push(`Included: ${included.join(", ") || "none"}.`, `Not shared by the user: ${notShared.join(", ") || "none"}.`);
    if (notYet.length) head.push(`Not available yet (the user has not reached that point): ${notYet.join(", ")}.`);
    parts.push(`<app_context>\n${head.join("\n")}\n\n${contextText}\n</app_context>`);
  } else {
    head.push(unchanged ? "The data context is unchanged since it was shared earlier in this conversation." : "The user did not share any data context with this message.");
    parts.push(`<app_context>\n${head.join("\n")}\n</app_context>`);
  }
  if (images.length) parts.push(`<attached_plots>\n${images.map((im, i) => `Image ${i + 1}: ${im.caption}`).join("\n")}\n</attached_plots>`);
  if (appGuide) parts.push(`<app_guide>\n${appGuide}\n</app_guide>`);
  parts.push(`<question>\n${question}\n</question>`);
  return parts.join("\n\n");
}

// Questions about using the app, which get the app guide with the message.
export const asksHowTo = (q) => /\b(how (do|can|should) (i|we|you)|how to|where (is|are|do|can|should)|which (button|step|tab|page)|is there a way|can i (change|set|export|download|upload|add|remove|exclude|use))\b/i.test(q || "");

// System instructions: the assistant rules, facts about the app, and the interpretation guide, sent with every request.
export function chatSystem({ about = "", interpretGuide = "" }) {
  return [CHAT_SYSTEM, about, interpretGuide && `<interpretation_guide>\n${interpretGuide}\n</interpretation_guide>`]
    .filter(Boolean).join("\n\n");
}

export function buildAppGuide(steps, tourFor, cfg, pages = {}) {
  const lines = ["Where things are in the app, from its built-in tutorial (the Tutorial button replays it for the current page)."];
  const seen = new Set();
  const all = [...steps, ...(pages.export ? [{ id: "export", label: "Export (opened from Results)" }] : [])];
  all.forEach((st, i) => {
    let list = [];
    try { list = tourFor(st.id, cfg) || []; } catch { list = []; }
    list = [...list, ...(pages[st.id] || [])];
    const own = list.filter((t) => t.title && !seen.has(`${t.title}|${t.body}`));
    if (!own.length) return;
    lines.push("", st.id === "export" ? st.label : `Step ${i + 1} · ${st.label}`);
    own.forEach((t) => { seen.add(`${t.title}|${t.body}`); lines.push(`- ${t.title}: ${typeof t.body === "string" ? t.body : ""}`); });
  });
  return lines.join("\n");
}

export function buildAboutApp({ version }) {
  return [
    `About the app: EasyOmicsMarker ${version}, from The Pharmaco-Omics Lab, CGU (Chang Gung University), https://pharmacoomics.com/, contact pharmacoomicslab@gmail.com. Developed by Dat Le, with principal investigator Nguyen Phuoc Long. More apps: https://easyverse.app.`,
    "Everything runs in the user's browser (Python via Pyodide), and data are not uploaded to a server. In this AI discussion only the parts the user ticks are sent, straight from the browser to the chosen provider with the user's own key.",
    "Do not add facts about the app that are not here (such as a publication or a license). Suggest contacting the lab instead.",
  ].join("\n");
}
