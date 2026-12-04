// Data layer: built-in examples, model and task catalogs, registered datasets, feature
// roles, the current results and the getters the result pages read from.

import { inferDataset, classCounts } from "./csv";
import { ENGINE_STEPS, call, loadingNeeded, onStatus } from "./ml-runner";
import { asset } from "./base-path";

// ---- Color palettes ----
// Colors for the two QC groups.
export const QC_COLORS = ["#e5849a", "#49c0bd"];
// Colors for survival event and censoring marks.
export const SURV_EVENT_COLORS = ["#B45309", "#1E40AF"];
// Fixed colors for the first eight classes in multi-class views.
export const MC_COLORS = ["#1E40AF", "#B45309", "#059669", "#7c3aed", "#dc2626", "#0891b2", "#ca8a04", "#db2777"];

// Color for class i: the fixed palette first, then golden-angle hues.
export function classColor(i) {
  if (i < MC_COLORS.length) return MC_COLORS[i];
  const h = (i * 137.508) % 360, sat = 0.62, l = 0.42;
  const f = (k) => { const a = sat * Math.min(l, 1 - l), x = (k + h / 30) % 12; return Math.round(255 * (l - a * Math.max(-1, Math.min(x - 3, 9 - x, 1)))); };
  return `#${[f(0), f(8), f(4)].map((v) => v.toString(16).padStart(2, "0")).join("")}`;
}
// Colors for the low- and high-risk survival groups.
export const SURV_COLORS = { low: "#1E40AF", high: "#B45309" };

// ---- Catalogs: models, tuning, modes, tasks, examples ----
// Classification models offered in the app.
export const MODELS = [
  { id: "RF", name: "Random Forest", blurb: "Robust, handles many features, non-linear." },
  { id: "SVM", name: "Support Vector Machine", blurb: "Strong for high-dimensional data." },
  { id: "PLSDA", name: "PLS-DA", blurb: "Classic for omics, based on latent components." },
  { id: "LOGIT", name: "Logistic Regression", blurb: "Simple, interpretable baseline." },
  { id: "XGB", name: "XGBoost", blurb: "Gradient-boosted trees, a top performer on tabular data.", advanced: true },
  { id: "LGBM", name: "LightGBM", blurb: "Fast histogram-based gradient boosting for large tables.", advanced: true },

  { id: "CATB", name: "CatBoost", blurb: "Gradient boosting with symmetric (oblivious) trees, which tend to resist overfitting on small samples. Runs in NumPy here, so it is slower than XGBoost or LightGBM.", advanced: true },
  { id: "MLP", name: "Neural Net", blurb: "A multi-layer perceptron, deep learning for tabular data.", advanced: true },
  { id: "ENET", name: "Elastic Net", blurb: "Regularized linear model (L1 + L2), popular for sparse omics.", advanced: true },
];

// Hyperparameter search methods: [id, label, description].
export const TUNE_METHODS = [
  ["random", "Random search", "Randomly sampled combinations (RandomizedSearchCV), efficient for many parameters."],
  ["grid", "Grid search", "Exhaustive over a parameter grid (caret tuneGrid)."],
  ["bayes", "Bayesian (Optuna)", "Adaptive search that focuses on promising regions (Optuna TPE). The first 5 trials are random and the rest are guided, so it needs a larger budget than random search. The default is 20 trials."],
];

// Tunable hyperparameters per classification model.
export const TUNE_PARAMS = {
  RF: ["mtry", "min.node.size", "splitrule"],
  SVM: ["C"],
  PLSDA: ["ncomp"],
  LOGIT: ["C (inverse reg. strength)", "penalty (l1/l2)", "class_weight"],
  XGB: ["nrounds", "max_depth", "eta", "subsample", "colsample_bytree", "min_child_weight", "gamma"],
  LGBM: ["num_leaves", "learning_rate", "feature_fraction", "min_data_in_leaf", "n_estimators"],
  CATB: ["depth", "learning_rate", "l2_leaf_reg", "iterations"],
  MLP: ["hidden units", "learning rate", "L2 weight decay (alpha)"],
  ENET: ["alpha (L1 ratio)", "lambda (penalty)"],
};

// Analysis modes for classification tasks.
export const MODES = [
  { id: "single", name: "Single model",
    blurb: "Train one algorithm and evaluate how well it separates the two groups.", rec: true },
  { id: "compare_models", name: "Compare algorithms",
    blurb: "Train several algorithms on the same data and identify the biomarkers they agree on." },
  { id: "compare_sets", name: "Compare feature sets",
    blurb: "Test whether one feature set predicts better, using a paired Wilcoxon test across seeds." },
  { id: "panel", name: "Optimal panel search", isNew: true,
    blurb: "Find the optimal subset of up to 50 candidate features, the smallest panel that predicts almost as well as using them all. External validation is highly recommended for the newly established panel." },
];

// Prediction task types.
export const TASKS = [
  { id: "binary", name: "Two-Class (Binary)", icon: "target",
    blurb: "Compare two groups (e.g., case vs. control) and identify key biomarkers.",
    outcome: "A two-level class label", rec: true },
  { id: "multiclass", name: "Multi-Class", icon: "layers",
    blurb: "Classify 3+ groups (e.g., disease subtypes, tissue stages, or tumor grades).",
    outcome: "A class label with 3+ levels" },
  { id: "survival", name: "Survival Analysis (or Time-to-Event)", icon: "activity",
    blurb: "Model time-to-event outcomes (e.g., overall survival) and stratify risk profiles.",
    outcome: "A follow-up time + an event (0/1) column" },
];

// Survival models offered in the app.
// Model ids sorted as their cards are shown (basic models, then advanced ones), whatever
// order they were clicked in.
export function byCardOrder(ids, task) {
  const list = task === "survival" ? MODELS_SURV : [...MODELS.filter((m) => !m.advanced), ...MODELS.filter((m) => m.advanced)];
  const pos = new Map(list.map((m, i) => [m.id, i]));
  return [...ids].sort((a, b) => (pos.get(a) ?? list.length) - (pos.get(b) ?? list.length));
}

export const MODELS_SURV = [
  { id: "COXPH", name: "Ridge-Penalized Cox (Ridge Cox)", blurb: "Cox proportional hazards with an L2 (ridge) penalty that shrinks the coefficients." },
  { id: "COXNET", name: "Elastic-Net Cox (Coxnet)", blurb: "Sparse regularized Cox model built for high-dimensional omics data." },
  { id: "GBS", name: "Gradient-Boosted Cox", blurb: "Component-wise boosting of the Cox model: each step updates one predictor, giving a sparse linear risk score." },
  { id: "RSF", name: "Random Survival Forest", blurb: "Non-parametric tree ensemble resilient to outliers and high feature collinearity." },
];

// Tunable hyperparameters per survival model.
export const TUNE_PARAMS_SURV = {
  COXPH: ["alpha (ridge penalty)"],
  COXNET: ["l1_ratio", "penalty strength"],
  GBS: ["n_estimators", "learning_rate", "subsample"],
  RSF: ["min_samples_leaf", "max_features"],
};

// Example datasets shipped with the app, one per task. refs: references shown under the example, each with an optional label.
export const BUILTIN_EXAMPLES = [
  { id: "nash_hcc_lipid", task: "binary", name: "HCC lipidomics · steatohepatitic vs conventional HCC", file: "/nash_hcc_lipidomics.csv", labelCol: "Label", pos: "SH-HCC", neg: "cHCC", nSamples: 125, nFeatures: 12, summary: "65 SH-HCC vs 60 cHCC tumors, 12 triacylglycerol species",
    refs: [{ text: "Zhang L, et al. Gut. 2026 (online ahead of print).", doi: "10.1136/gutjnl-2026-339304" }] },
  { id: "pxd046887_hcc", task: "multiclass", name: "Serum proteomics · HCC vs LC vs BLD vs AsC (PXD046887)", file: "/pxd046887_hcc_multiclass.csv", labelCol: "Label", nSamples: 320, nFeatures: 34, summary: "HCC 163, BLD 64, LC 53, AsC 40 (discovery cohort)",
    note: "The 34 serum proteins differentially abundant between HCC and the other groups in the discovery cohort.",
    refs: [{ text: "Xing X, et al. Nat Commun. 2023;14(1):8392.", doi: "10.1038/s41467-023-44255-2" }] },
  { id: "tcga_lihc_immune", task: "survival", name: "TCGA-LIHC · immunomodulator genes, overall survival", file: "/tcga_lihc_os_immune.csv", timeCol: "OS_time", eventCol: "OS_event", eventValue: "1", timeUnit: "days", nSamples: 358, nFeatures: 68, summary: "OS (128 deaths), follow-up in days, 68 immunomodulator genes",
    note: "Expression of the immunomodulator genes defined by Thorsson et al. in TCGA-LIHC tumors.",
    refs: [
      { label: "Data", text: "Cancer Genome Atlas Research Network. Cell. 2017;169(7):1327–1341.e23.", doi: "10.1016/j.cell.2017.05.046" },
      { label: "Gene list", text: "Thorsson V, et al. Immunity. 2018;48(4):812–830.e14.", doi: "10.1016/j.immuni.2018.03.023" },
    ] },
];

// ---- Registered datasets and derived feature lists ----
// Loaded datasets by id, cached example summaries, and the key of the last feature sync.
const DATASETS = {};
const exCache = new Map();
let syncedKey = null;
// Feature lists for the current dataset and outcome, refreshed by syncDataset.
export let FEATURES_ALL = [];
export let FEATURE_KIND = {};
export let FEATURES_AUTO = [];
export let NONCONT_DEFAULT = [];
export let CLINICAL_COLS = [];
export let LIPID_FEATURES = [];
export let FEATURE_MODES = { all: 0, lipids: 0, clinical: 0 };

// Display label for the omics (non-clinical) features.
export let OMICS_LABEL = "Lipids";

// Survival time units: [id, label, short label].
export const TIME_UNITS = [["days", "days", "d"], ["months", "months", "mo"], ["weeks", "weeks", "wk"], ["years", "years", "yr"]];

// ---- Clinical column detection ----
// Words that mark a column as clinical rather than omics.
const CLINICAL_TERMS = new Set(`
  age sex gender male female bmi weight height smoking smoker smoke tobacco alcohol drinking race ethnicity
  stage tnm grade differentiation tumor tumour nodule nodules multifocal invasion vascular metastasis
  afp cea ca199 ca125 psa hbv hcv hbsag hbeag hepatitis cirrhosis fibrosis steatosis nafld nash
  child pugh meld albi bclc ecog kps karnofsky
  bilirubin albumin platelet platelets inr prothrombin ast alt ggt alp creatinine hemoglobin wbc
  treatment therapy chemo chemotherapy radiotherapy radiation surgery resection transplant tace sorafenib
  diabetes hypertension comorbidity`.trim().split(/\s+/));
// Clinical terms that are also gene symbols.
const GENE_SYMBOL_TERMS = new Set(["afp"]);
// Column names shaped like gene symbols (upper case or CxORFy).
const GENE_SHAPED = /^(?:[A-Z][A-Z0-9-]*|C[0-9XY]+orf[0-9]+)$/;
// Splits a column name into lower-case words, also at camelCase boundaries.
const nameWords = (c) => String(c).replace(/([a-z])([A-Z])/g, "$1 $2").toLowerCase().split(/[^a-z0-9]+/).filter(Boolean);
// True when a column name contains a clinical term, or when a non-gene column is binary or categorical.
function isClinicalColumn(c, kind) {
  const name = String(c).trim();
  const geneShaped = GENE_SHAPED.test(name);
  const flat = name.toLowerCase().replace(/[\s._-]/g, "");
  const words = nameWords(name);
  const term = (t) => CLINICAL_TERMS.has(t) && !(geneShaped && words.length <= 1 && GENE_SYMBOL_TERMS.has(t));
  if (term(flat) || words.some(term)) return true;
  return !!kind && kind !== "continuous" && !geneShaped;
}

// ---- Dataset registry and loading ----
// Infers column types for a table, warns about repeated sample IDs, and registers it under an id.
export function registerDataset({ id, name, columns, records, report = [] }) {
  const info = inferDataset(columns, records);
  report = [...report];
  const idCol = info.idCols[0] || (columns.length && !info.meta[0].numeric ? columns[0] : null);
  if (idCol) {
    const seen = new Map();
    for (const r of records) { const v = r[idCol]; if (v !== null && v !== undefined) seen.set(String(v), (seen.get(String(v)) || 0) + 1); }
    const dup = [...seen].filter(([, k]) => k > 1);
    if (dup.length) report.push({ code: "duplicate_ids", message: `Sample IDs repeat in \u201c${idCol}\u201d: ${dup.slice(0, 5).map(([v, k]) => `${v} (\u00d7${k})`).join(", ")}${dup.length > 5 ? ` and ${dup.length - 5} more` : ""}. Each row is used as its own sample, so replicates of one sample can end up in both the training and the test part.`, columns: dup.map(([v]) => v) });
  }
  DATASETS[id] = { id, name, columns, records, info, report };

  for (const k of [...exCache.keys()]) if (k.startsWith(`${id}|`)) exCache.delete(k);
  syncedKey = null;
  return DATASETS[id];
}

// A panel or consensus analyzed in a new run uses only its own features. Once the outcome is confirmed, the uploaded
// table keeps just those, the chosen outcome and ID columns (`extra`) and the few columns the Target step offers
// (survival time and event suggestions, class columns, endpoint-named, two-valued and text columns); the other
// features are dropped to save memory. Returns the table unchanged when none of the panel features is in it.
export function keepPanelColumns(t, info, features, extra = []) {
  const panel = new Set(features);
  if (!t.columns.some((c) => panel.has(c))) return t;
  const sc = survivalColumns({ _ds: { info, columns: t.columns } });
  const need = new Set([...extra.filter(Boolean), ...info.idCols, ...info.labelCandidates, ...sc.timeSuggested, ...sc.eventSuggested]);
  const metaOf = new Map(info.meta.map((m) => [m.col, m]));
  const keep = t.columns.filter((c) => {
    const m = metaOf.get(c);
    return panel.has(c) || need.has(c) || !m || !m.numeric || m.nDistinct <= 2 || ENDPOINT_COL_RE.test(c) || ENDPOINT_BARE_RE.test(c);
  });
  if (keep.length === t.columns.length) return t;
  const records = t.records.map((r) => { const o = {}; for (const c of keep) o[c] = r[c]; return o; });
  return { ...t, columns: keep, records };
}

// Puts back a saved dataset (or removes it) and clears caches derived from it.
export function restoreDataset(id, ds) {
  if (ds) DATASETS[id] = ds; else delete DATASETS[id];
  for (const k of [...exCache.keys()]) if (k.startsWith(`${id}|`)) exCache.delete(k);
  syncedKey = null;
}

export function getDataset(id) {
  return DATASETS[id] || null;
}

// Optional packages needed to read tables.
const READ_EXTRAS = ["pandas"];
// File size as KB or MB.
const sizeText = (b) => (b < 1048576 ? `${Math.max(1, Math.round(b / 1024))} KB` : `${(b / 1048576).toFixed(1)} MB`);
// Reads a CSV or Excel file in the Python worker, reporting loading steps and progress,
// and returns its columns, row records and read warnings.
export async function readTable(bytes, name, { transpose = false, onProgress = () => {}, fileStep = null } = {}) {
  const loading = loadingNeeded(READ_EXTRAS, 1).filter((st) => ENGINE_STEPS[st]);
  const steps = [
    ...(fileStep ? [{ key: "file", title: fileStep.title, detail: fileStep.detail || "", state: "done" }] : []),
    ...loading.map((st) => ({ key: `engine:${st}`, title: ENGINE_STEPS[st], detail: "Once per session", state: "pending" })),
    { key: "table", title: transpose ? "Reading data table (features in rows)" : "Reading data table", detail: sizeText(bytes.byteLength), state: "pending" },
  ];
  const wLoad = loading.length ? 0.6 : 0;
  const t0 = performance.now();
  let frac = 0;
  const emit = (key, f, detail) => {
    const at = steps.findIndex((st) => st.key === key);
    if (at < 0) return;
    steps.forEach((st, i) => { if (st.state !== "done" || i >= at) st.state = i < at ? "done" : i === at ? "active" : "pending"; });
    if (detail != null) steps[at].detail = detail;
    frac = Math.max(frac, f);
    const el = (performance.now() - t0) / 1000;
    onProgress({ steps: steps.map((st) => ({ ...st })), pct: Math.min(99, Math.round(frac * 100)), etaSec: frac > 0.05 ? Math.max(0, Math.round((el * (1 - frac)) / frac)) : null, etaAt: performance.now() });
  };
  if (loading.length) {
    emit(`engine:${loading[0]}`, 0);
    const unsub = onStatus(({ stage }) => {
      const k = loading.indexOf(stage);
      if (k >= 0) emit(`engine:${stage}`, (wLoad * k) / loading.length);
    });
    try { await call("ready", {}, READ_EXTRAS); } finally { unsub(); }
  }
  emit("table", wLoad);
  const res = await call("read_table", { name, transpose, __bin: bytes }, READ_EXTRAS, (m) => {
    if (m.phase !== "read") return;
    emit("table", wLoad + (1 - wLoad) * 0.95 * (m.frac || 0), m.step === "values" && m.frac ? `${Math.round(m.frac * 100)}% of the rows` : null);
  }).catch((err) => {

    throw new Error(String(err?.message || err).replace(/^ValueError: /, ""));
  });
  const n = res.nRows;
  const num = new Map(res.numeric.map((c, k) => [c, k]));
  const bin = res.__bin;
  const records = new Array(n);
  for (let i = 0; i < n; i++) records[i] = {};
  for (const c of res.columns) {
    const k = num.get(c);
    if (k !== undefined) {
      const off = k * n;
      for (let i = 0; i < n; i++) { const v = bin[off + i]; records[i][c] = v === v ? v : null; }
    } else {
      const vals = res.text[c];
      for (let i = 0; i < n; i++) records[i][c] = vals[i] ?? null;
    }
  }
  steps.forEach((st) => { st.state = "done"; });
  onProgress({ steps: steps.map((st) => ({ ...st })), pct: 100, etaSec: 0 });
  return { columns: res.columns, records, report: res.report || [] };
}

// Downloads a built-in example, reads it and registers it.
export async function loadBuiltin(id, onProgress = () => {}) {
  if (DATASETS[id]) return DATASETS[id];
  const ex = BUILTIN_EXAMPLES.find((e) => e.id === id);
  if (!ex) throw new Error(`Unknown example "${id}".`);
  const fileStep = { key: "file", title: "Downloading the example", detail: "", state: "active" };
  onProgress({ steps: [fileStep], pct: 0, etaSec: null });
  const res = await fetch(asset(ex.file));
  if (!res.ok) throw new Error(`Could not load ${ex.file} (${res.status}).`);
  const bytes = new Uint8Array(await res.arrayBuffer());
  const { columns, records, report } = await readTable(bytes, ex.file, { onProgress, fileStep: { title: "Downloading the example", detail: sizeText(bytes.byteLength) } });
  return registerDataset({ id, name: ex.name, columns, records, report });
}

// ---- Column roles and feature universe ----
// Outcome columns for the task: time and event for survival, otherwise the label.
function targetCols(cfg) {
  return cfg.task === "survival" ? [cfg.timeCol, cfg.eventCol].filter(Boolean) : [cfg.labelCol].filter(Boolean);
}

// Column names of survival endpoints. A bare abbreviation (OS, EFS, TTR...) is also a gene symbol (EFS and TTR are
// genes), so it counts only when its values look like an endpoint; a descriptive name (OS_time, PFS months,
// vital_status, relapse-free...) counts on its name alone.
export const ENDPOINT_BARE_RE = /^(os|pfs|rfs|dfs|dss|efs|dfi|pfi|ttp|ttr)$/i;
export const ENDPOINT_COL_RE = /^(os|pfs|rfs|dfs|efs|dss|dfi|pfi|ttp|ttr)[_.\s()-]*(time|event|status|censor(ed)?|months?|days?|years?)\)?$|(^|[_.\s()-])(time|event|status|censor(ed)?|death|dead|died|vital|survival|recurrence|relapse|progression|follow[_.\s-]?up)([_.\s()-]|$)|(disease|progression|recurrence|relapse|event|metastasis)[_.\s-]?free/i;
// Values that look like an endpoint: an event (two whole-number values, e.g. 0/1) or a time in whole units, never
// negative. Decimal values (e.g. expression of a gene named EFS) never count.
function endpointValues(m) {
  if (!m || !m.numeric || !m.whole) return false;
  if (m.nDistinct <= 2) return true;
  return !(m.distinct || []).some((v) => Number(v) < 0);
}
// Whether column c of dataset ds is a survival endpoint.
export function isEndpoint(ds, c) {
  if (ENDPOINT_COL_RE.test(c)) return true;
  return ENDPOINT_BARE_RE.test(c) && endpointValues(metaMap(ds).get(c));
}

// ID columns: the user's choice if set, otherwise the inferred ones.
function idColsOf(ds, cfg) {
  return Array.isArray(cfg.idCols) ? cfg.idCols.filter((c) => ds.columns.includes(c)) : ds.info.idCols;
}
export function idColumns(cfg) {
  const ds = DATASETS[cfg.datasetId];
  return ds ? idColsOf(ds, cfg) : [];
}

// Kind of a numeric column (binary, categorical or continuous), or null.
export function columnKind(cfg, c) {
  const ds = DATASETS[cfg.datasetId];
  const m = ds && metaMap(ds).get(c);
  return m && m.numeric ? featureKind(m) : null;
}

// Automatic role of a column: "id", "endpoint" (survival only) or none.
function autoRole(ds, cfg, c) {
  if (idColsOf(ds, cfg).includes(c)) return "id";
  if (cfg.task === "survival" && isEndpoint(ds, c)) return "endpoint";
  return null;
}

// Max distinct integer values for a column to count as categorical.
export const CATEGORICAL_MAX = 12;
// Binary needs two whole-number values (0/1, 1/2); two decimal values are a continuous measurement, so it is scaled.
function featureKind(m) {
  if (m.nDistinct <= 2 && m.whole) return "binary";
  if (m.nDistinct <= CATEGORICAL_MAX && (m.distinct || []).every((v) => Number.isInteger(Number(v)))) return "categorical";
  return "continuous";
}

// Per-dataset cache of column metadata by name.
const metaMaps = new WeakMap();
function metaMap(ds) {
  let m = metaMaps.get(ds);
  if (!m) { m = new Map(ds.info.meta.map((x) => [x.col, x])); metaMaps.set(ds, m); }
  return m;
}

// Features of a panel or consensus analyzed in a new run: the run is limited to them, or null.
export function panelScope(cfg) {
  return cfg.panelCohort?.features?.length ? cfg.panelCohort.features : null;
}

// Numeric columns usable as features: not outcome, ID or endpoint, unless forced in. A panel analyzed in a new run
// limits them to the panel's features, so every step shows only those.
function universeFor(ds, cfg) {
  const out = new Set(targetCols(cfg));
  const force = new Set(cfg.forceInclude || []);
  const scope = panelScope(cfg) ? new Set(panelScope(cfg)) : null;
  return ds.info.numericColsAll.filter((c) => !out.has(c) && (force.has(c) || !autoRole(ds, cfg, c)) && (!scope || scope.has(c)));
}

// Role list for non-feature columns (outcome, id, text, endpoint) shown in the column editor.
export function columnRoles(cfg) {
  const ds = DATASETS[cfg.datasetId];
  if (!ds) return [];
  const target = targetCols(cfg);
  const numeric = new Set(ds.info.numericColsAll);
  const force = new Set(cfg.forceInclude || []);
  const ids = new Set(idColsOf(ds, cfg));
  const roles = [];
  const scope = panelScope(cfg) ? new Set(panelScope(cfg)) : null;
  for (const c of ds.columns) {
    if (scope && !scope.has(c) && !target.includes(c) && !ids.has(c)) continue;
    if (!numeric.has(c)) roles.push({ name: c, role: target.includes(c) ? "outcome" : ids.has(c) ? "id" : "text", locked: true });
    else if (target.includes(c)) roles.push({ name: c, role: "outcome", locked: true });
    else {
      const r = autoRole(ds, cfg, c);
      if (r) roles.push({ name: c, role: r, locked: false, forced: force.has(c) });
    }
  }
  return roles;
}

// Rebuilds the exported feature lists for the selected dataset and outcome when they change.
export function syncDataset(cfg) {
  const ds = DATASETS[cfg.datasetId];
  const key = ds ? `${ds.id}|${targetCols(cfg).join("|")}|${(cfg.forceInclude || []).join("|")}|${idColsOf(ds, cfg).join("|")}|${(panelScope(cfg) || []).join("|")}` : null;
  if (key === syncedKey) return;
  syncedKey = key;
  if (!ds) {
    FEATURES_ALL = []; FEATURE_KIND = {}; FEATURES_AUTO = []; NONCONT_DEFAULT = [];
    CLINICAL_COLS = []; LIPID_FEATURES = []; FEATURE_MODES = { all: 0, lipids: 0, clinical: 0 };
    return;
  }
  const uni = universeFor(ds, cfg);
  const meta = Object.fromEntries(ds.info.meta.map((m) => [m.col, m]));
  FEATURES_ALL = uni;
  FEATURE_KIND = Object.fromEntries(uni.map((c) => [c, featureKind(meta[c])]));
  FEATURES_AUTO = uni.filter((c) => FEATURE_KIND[c] !== "continuous");
  NONCONT_DEFAULT = FEATURES_AUTO;
  CLINICAL_COLS = uni.filter((c) => isClinicalColumn(c, FEATURE_KIND[c]));
  LIPID_FEATURES = uni.filter((c) => !CLINICAL_COLS.includes(c));
  FEATURE_MODES = { all: uni.length, lipids: LIPID_FEATURES.length, clinical: CLINICAL_COLS.length };
  OMICS_LABEL = ds.id === "nash_hcc_lipid" ? "Lipids" : "Omics";
}

// Drops features that are no longer valid for the dataset; selects all features if none remain.
export function sanitizeCfg(cfg) {
  const ds = DATASETS[cfg.datasetId];
  if (!ds) return cfg;
  const uni = new Set(universeFor(ds, cfg));
  const keep = (arr) => (arr || []).filter((f) => uni.has(f));
  const sel = keep(cfg.selectedFeatures);
  return {
    ...cfg,
    selectedFeatures: sel.length ? sel : [...uni],
    setA: keep(cfg.setA), setB: keep(cfg.setB),
    noncont: keep(cfg.noncont),
  };
}

// ---- Example summary and data check ----
// Cached summary of the selected dataset for a config: classes, counts, sizes and data check.
export function exampleFor(cfg) {
  const ds = DATASETS[cfg.datasetId];
  if (!ds) return null;
  const key = [ds.id, cfg.task, cfg.labelCol, cfg.timeCol, cfg.eventCol, cfg.eventValue, idColsOf(ds, cfg).join(","), (cfg.forceInclude || []).join(","), (panelScope(cfg) || []).join(",")].join("|");
  if (exCache.has(key)) return exCache.get(key);
  const { info, records } = ds;
  const counts = cfg.labelCol ? classCounts(records, cfg.labelCol) : {};
  const classes = Object.keys(counts).sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
  const uni = universeFor(ds, cfg);
  const ex = {
    id: ds.id, key, name: ds.name, labelCol: cfg.labelCol, task: cfg.task,
    classes, counts, nSamples: records.length, nFeatures: uni.length,
    labelCandidates: info.labelCandidates,
    dataCheck: dataCheck(records, uni, metaMap(ds), ds.report),
    timeCol: cfg.timeCol, eventCol: cfg.eventCol, eventValue: cfg.eventValue, panelCohort: cfg.panelCohort || null,
    _ds: ds,
  };
  exCache.set(key, ex);
  return ex;
}

// Missing values per feature, the worst columns, constant and non-numeric features.
function dataCheck(records, feats, metaOf, report = []) {
  const n = records.length;
  let nMissing = 0;
  const perCol = feats.map((f) => {
    let k = 0;
    for (const r of records) { const v = r[f]; if (v === null || v === undefined || (typeof v === "number" && !Number.isFinite(v))) k += 1; }
    nMissing += k;
    return { name: f, n: k };
  });
  const cells = n * feats.length || 1;
  const worst = perCol.filter((c) => c.n > 0).sort((a, b) => b.n - a.n).slice(0, 5);
  const constant = feats.filter((f) => metaOf.get(f).nDistinct <= 1);
  return {
    nMissing, pctMissing: Math.round((nMissing / cells) * 1000) / 10,
    colsWithNa: perCol.filter((c) => c.n > 0).map((c) => c.name), worst, constant,

    nonNumeric: report.filter((r) => r.code === "non_numeric" || r.code === "ambiguous_comma").flatMap((r) => r.columns || []),
  };
}

// ---- Survival and class level ordering ----
// Candidate time and event columns, ordered by name hints, and the event levels of a column.
export function survivalColumns(ex) {
  const ds = ex?._ds;
  if (!ds) return { timeCands: [], eventCands: [], levelsOf: () => ["1", "0"] };
  const meta = ds.info.meta;
  const timeCands = meta.filter((m) => m.numeric && m.nDistinct > 2 && !ds.info.idCols.includes(m.col)).map((m) => m.col);
  const eventCands = meta.filter((m) => m.nDistinct === 2).map((m) => m.col);

  const TIME_RE = /time|month|day|year|follow|surv|(^|[_.\s()-])(os|pfs|rfs|dfs|dss|efs|dfi|pfi)([_.\s()-]|$)/i;
  const EVENT_RE = /event|status|death|dead|died|censor|vital|recur|relapse|progress|(^|[_.\s()-])(os|pfs|rfs|dfs|dss|efs|dfi|pfi)([_.\s()-]|$)/i;
  const score = (c, re) => (re.test(c) ? 0 : 1);
  timeCands.sort((a, b) => score(a, TIME_RE) - score(b, TIME_RE));
  eventCands.sort((a, b) => score(a, EVENT_RE) - score(b, EVENT_RE));
  const levelsOf = (col) => {
    const m = meta.find((x) => x.col === col);
    return orderEventLevels(m ? [...(m.distinct || [])] : ["1", "0"], col);
  };
  const timeSuggested = timeCands.filter((c) => TIME_RE.test(c));
  const eventSuggested = eventCands.filter((c) => EVENT_RE.test(c));
  return { timeCands, eventCands, timeSuggested, eventSuggested, levelsOf };
}

// Values that read as an event, and values that read as no event or censored.
const EVENT_WORD = /^(?:[+-]?\d+\s*[:=-]\s*)?(dead|death|died|deceased|event|yes|y|true|relapsed?|recurred|recurrence|progressed|progression|progressive|metastasis|metastatic|failure|failed)$/i;
const NO_EVENT_WORD = /^(?:[+-]?\d+\s*[:=-]\s*)?(alive|living|live|censored?|no|n|false|none|(no|not|non)[\s_-].+|(disease|event|progression|recurrence|relapse)[\s_-]?free)$/i;
// Orders two event levels as [event, no event] using words, then numeric codes.
export function orderEventLevels(levels, col = "") {
  const lv = [...levels];
  if (lv.length !== 2) return lv.sort((a, b) => a.localeCompare(b));
  const [a, b] = lv;
  const ev = (v) => EVENT_WORD.test(v) && !NO_EVENT_WORD.test(v);
  const no = (v) => NO_EVENT_WORD.test(v);
  if (ev(a) !== ev(b)) return ev(a) ? [a, b] : [b, a];
  if (no(a) !== no(b)) return no(a) ? [b, a] : [a, b];
  const code = (v) => { const m = /^\s*([+-]?\d+(?:\.\d+)?)\s*(?:[:=-]|$)/.exec(String(v)); return m ? Number(m[1]) : null; };
  const ca = code(a), cb = code(b);
  if (ca !== null && cb !== null && ca !== cb) {
    const hi = ca > cb ? a : b, lo = hi === a ? b : a;
    return /censor/i.test(col) ? [lo, hi] : [hi, lo];
  }
  return lv.sort((x, y) => x.localeCompare(y));
}

// Values that read as the positive class, and values that read as the negative class.
const POS_WORD = /^(1|yes|y|true|pos|positive|case|cases|patient|patients|tumou?r|cancer|carcinoma|malignant|disease|diseased|affected|responder|response|resistant|dead|event|high)$/i;
const NEG_WORD = /^(0|no|n|false|neg|negative|control|controls|ctrl|normal|healthy|benign|unaffected|non[\s_-]?\w+|nonresponder|sensitive|alive|low)$/i;
// Orders two classes as [positive, negative] using words, then the larger number first.
export function orderBinaryClasses(classes) {
  const c = [...classes];
  if (c.length !== 2) return c;
  const [a, b] = c;
  const p = (v) => POS_WORD.test(v), n = (v) => NEG_WORD.test(v);
  if (p(a) !== p(b)) return p(a) ? [a, b] : [b, a];
  if (n(a) !== n(b)) return n(a) ? [b, a] : [a, b];
  const na = Number(a), nb = Number(b);
  if (Number.isFinite(na) && Number.isFinite(nb) && na !== nb) return na > nb ? [a, b] : [b, a];
  return c;
}

// True when a value is a valid non-negative follow-up time.
const timeOk = (v) => v !== null && v !== undefined && v !== "" && Number.isFinite(Number(v)) && Number(v) >= 0;
// Follow-up times and 0/1 event indicators for samples with both values.
function survivalArrays(ex) {
  const recs = ex._ds.records;
  const t = [], e = [];
  recs.forEach((r) => {
    const ev = r[ex.eventCol];
    if (!timeOk(r[ex.timeCol]) || ev === null || ev === undefined) return;
    const tv = Number(r[ex.timeCol]);
    t.push(tv); e.push(String(ev) === String(ex.eventValue) || Number(ev) === Number(ex.eventValue) ? 1 : 0);
  });
  return { t, e };
}

// Default survival horizon: the first round value at or above the longest follow-up.
export function survivalHorizon(ex) {
  const { t } = survivalArrays(ex);
  const mx = Math.max(1, ...t);
  const steps = [6, 12, 24, 36, 48, 60, 72, 84, 96, 120, 180, 240, 360, 600, 1200, 2400, 3650];
  return steps.find((s) => s >= mx) || Math.ceil(mx / 100) * 100;
}

// ---- Quality control (QC) ----
// Per-example caches of QC results and of the multi-class QC view.
const fqCache = new WeakMap();
const qcCache = new WeakMap();
// Up to three upper-case letters of a group name, used for sample labels.
function abbr(s) { return (s || "S").replace(/[^A-Za-z0-9]/g, "").slice(0, 3).toUpperCase() || "S"; }

// Matrix of continuous features for the samples that belong to a QC group.
function qcMatrix(ex, groupOf) {
  const ds = ex._ds;
  const feats = universeFor(ds, { task: ex.task, labelCol: ex.labelCol, timeCol: ex.timeCol, eventCol: ex.eventCol, panelCohort: ex.panelCohort })
    .filter((c) => FEATURE_KIND_OF(ds, c) === "continuous");
  const idx = [], gis = [];
  ds.records.forEach((r, i) => { const gi = groupOf(r); if (gi >= 0) { idx.push(i); gis.push(gi); } });
  const n = idx.length, p = feats.length;
  if (n < 3 || !p) return { n, p: 0, gis, X: null };
  const X = new Float64Array(n * p);
  feats.forEach((f, j) => {
    const a = ds.info.values?.get(f);
    for (let i = 0; i < n; i++) {
      const v = a ? a[idx[i]] : (ds.records[idx[i]][f] === null ? NaN : Number(ds.records[idx[i]][f]));
      X[i * p + j] = Number.isFinite(v) ? v : NaN;
    }
  });
  return { n, p, gis, X };
}

// QC groups and a function mapping a record to its group index, by task.
function qcSetup(ex, task) {
  if (task === "survival") {
    return [[{ name: "Event", color: SURV_EVENT_COLORS[0] }, { name: "Censored", color: SURV_EVENT_COLORS[1] }], (r) => {
      const ev = r[ex.eventCol];
      if (!timeOk(r[ex.timeCol]) || ev === null || ev === undefined) return -1;
      return String(ev) === String(ex.eventValue) || Number(ev) === Number(ex.eventValue) ? 0 : 1;
    }];
  }
  if (task === "multiclass") {
    const classes = multiclassClasses(ex);
    const names = classes.map((c) => c.name);
    return [classes, (r) => names.indexOf(String(r[ex.labelCol]))];
  }
  const cls = (ex.classes || []).slice(0, 2);
  return [cls.map((c, i) => ({ name: c, color: QC_COLORS[i] })), (r) => cls.indexOf(String(r[ex.labelCol]))];
}

// QC progress steps: [key, title].
const QC_STEPS = [
  ["read", "Reading the features"],
  ["dist", "Computing per-sample distributions"],
  ["pca", "Computing the sample PCA"],
  ["pcs", "Finding the principal components"],
];
const QC_EXTRAS = ["statsmodels"];

// Time points for the at-risk table: about five round steps up to the horizon.
function riskTimes(horizon) {
  const raw = horizon / 5, mag = 10 ** Math.floor(Math.log10(raw || 1));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((v) => v >= raw) || raw;
  return Array.from({ length: Math.floor(horizon / step + 1e-9) + 1 }, (_, i) => +(i * step).toFixed(6));
}

// True when QC results are cached for the example.
export function qcReady(ex) {
  return !ex || fqCache.has(ex);
}
// Computes QC in the Python worker (density, boxplots, PCA, and Kaplan-Meier for survival)
// with progress steps, and caches the result.
export async function precomputeQC(ex, task, onProgress = () => {}) {
  if (!ex || fqCache.has(ex)) return;
  const [groups, groupOf] = qcSetup(ex, task);
  if (task !== "survival" && task !== "multiclass" && groups.length < 2) return;
  const survival = task === "survival";
  const loading = loadingNeeded(QC_EXTRAS, 1).filter((st) => ENGINE_STEPS[st]);
  const steps = [
    { key: "data", title: "Checking the dataset", detail: `${ex.nSamples} samples × ${(ex.nFeatures || 0).toLocaleString("en-US")} features`, state: "done" },
    ...loading.map((st) => ({ key: `engine:${st}`, title: ENGINE_STEPS[st], detail: "Once per session", state: "pending" })),
    ...QC_STEPS.map(([key, title]) => ({ key, title, detail: "", state: "pending" })),
    ...(survival ? [{ key: "km", title: "Estimating the Kaplan–Meier curve", detail: "", state: "pending" }] : []),
  ];

  const wLoad = loading.length ? 0.5 : 0;
  const AT = { read: 0, dist: 0.05, pca: 0.55, pcs: 0.85, km: 0.95 };
  const t0 = performance.now();
  let frac = 0;
  const emit = (key, f, detail) => {
    const at = steps.findIndex((st) => st.key === key);
    if (at < 0) return;
    steps.forEach((st, i) => { if (i > 0) st.state = i < at ? "done" : i === at ? "active" : "pending"; });
    if (detail != null) steps[at].detail = detail;
    frac = Math.max(frac, f);
    const el = (performance.now() - t0) / 1000;
    const etaSec = frac > 0.05 ? Math.max(0, Math.round((el * (1 - frac)) / frac)) : null;
    onProgress({ steps: steps.map((st) => ({ ...st })), pct: Math.min(99, Math.round(frac * 100)), etaSec, etaAt: performance.now() });
  };
  emit("data", 0);

  if (loading.length) {
    const unsub = onStatus(({ stage }) => {
      const k = loading.indexOf(stage);
      if (k >= 0) emit(`engine:${stage}`, (wLoad * k) / loading.length);
    });
    try { await call("ready", {}, QC_EXTRAS); } finally { unsub(); }
  }
  const qcAt = (key, within = 0) => wLoad + (1 - wLoad) * (AT[key] + within * ((AT[{ read: "dist", dist: "pca", pca: "pcs", pcs: "km", km: "km" }[key]] ?? 1) - AT[key]));

  emit("read", qcAt("read"), `${(ex.nFeatures || 0).toLocaleString("en-US")} features`);
  await new Promise((res) => setTimeout(res, 0));
  const { n, p, gis, X } = qcMatrix(ex, groupOf);
  let surv = null;
  if (survival) {
    const { t, e } = survivalArrays(ex);
    const horizon = survivalHorizon(ex);
    surv = { time: t, event: e, horizon, riskTimes: riskTimes(horizon), curveTimes: Array.from({ length: 25 }, (_, i) => (i * horizon) / 24) };
  }

  emit("dist", qcAt("dist"), n ? `${n} samples` : "");
  let res = null;
  try {
    res = await call("qc_summary", { n, p, survival: surv && surv.time.length >= 3 ? surv : null, ...(X ? { __bin: X } : {}) }, QC_EXTRAS, (m) => {
      if (m.phase !== "qc") return;
      const detail = m.step === "dist" ? `Density and boxplot, ${Math.round(m.frac * n)} of ${n} samples`
        : m.step === "pca" ? `Comparing ${n} samples over ${p.toLocaleString("en-US")} features` : m.step === "pcs" ? "PC1 and PC2" : "";
      emit(m.step, qcAt(m.step, m.frac || 0), detail);
    });
    if (survival) emit("km", qcAt("km"));
  } catch { res = null; }

  const counters = {};
  const ids = gis.map((gi) => { counters[gi] = (counters[gi] || 0) + 1; return `${abbr(groups[gi].name)}${counters[gi]}`; });
  const features = res && res.pca ? {
    classes: groups.map((g) => g.name), colors: groups.map((g) => g.color),
    pca: {
      points: gis.map((gi, i) => ({ id: ids[i], cls: groups[gi].name, ci: gi, x: res.pca.x[i], y: res.pca.y[i] })),
      varPC1: Math.round(res.pca.varPC1 * 10) / 10, varPC2: Math.round(res.pca.varPC2 * 10) / 10,
    },
    density: res.density.map((d, i) => d && { id: ids[i], ci: gis[i], points: res.grid.map((x, k) => ({ x, y: d[k] })) }).filter(Boolean),
    box: res.box.map((b, i) => b && { id: ids[i], ci: gis[i], min: b.min, q1: b.q1, med: b.med, q3: b.q3, max: b.max, outliers: b.outliers }).filter(Boolean),
    grid: res.grid,
  } : null;
  fqCache.set(ex, { features, survival: res?.survival || null });
  steps.forEach((st) => { st.state = "done"; });
  onProgress({ steps: steps.map((st) => ({ ...st })), pct: 100, etaSec: 0 });
}

// Feature kind of a column of a dataset, or "binary" when unknown.
function FEATURE_KIND_OF(ds, c) {
  const m = metaMap(ds).get(c);
  return m ? featureKind(m) : "binary";
}

export function getQC(ex) {
  if (!ex || !ex.classes || ex.classes.length < 2) return null;
  return fqCache.get(ex)?.features || null;
}

export function multiclassClasses(ex) {
  if (!ex) return [];
  return (ex.classes || []).map((name, i) => ({ name, color: classColor(i), n: ex.counts[name] || 0 }));
}

// Multi-class QC view: class balance and imbalance ratio, plus the QC features once computed.
export function getMulticlassQC(ex) {
  if (!ex) return null;
  if (qcCache.has(ex)) return qcCache.get(ex);
  const classes = multiclassClasses(ex);
  const fq = fqCache.get(ex)?.features;
  const total = classes.reduce((s, c) => s + c.n, 0) || 1;
  const balance = classes.map((c) => ({ name: c.name, color: c.color, n: c.n, pct: c.n / total }));
  const imbalanceRatio = Math.max(...classes.map((c) => c.n)) / Math.max(1, Math.min(...classes.map((c) => c.n)));
  const out = fq ? { ...fq, balance, total, imbalanceRatio } : { balance, total, imbalanceRatio };
  if (fqCache.has(ex)) qcCache.set(ex, out);
  return out;
}

// Survival QC view: event and censoring counts, the overall Kaplan-Meier curve and the risk table.
export function getSurvivalQC(ex) {
  if (!ex || !ex.timeCol || !ex.eventCol) return null;
  if (qcCache.has(ex)) return qcCache.get(ex);
  const { t, e } = survivalArrays(ex);
  if (t.length < 3) return null;
  const horizon = survivalHorizon(ex);
  const nSamp = t.length, nEvents = e.reduce((s, x) => s + x, 0), nCensored = nSamp - nEvents;
  const counts = { nSamp, nEvents, nCensored, censRate: nCensored / nSamp, horizon };
  const cached = fqCache.get(ex);
  const sv = cached?.survival;
  if (!sv) return { ...(cached?.features || {}), summary: { ...counts, medianFollowup: null, medianEvent: null, medianOS: null }, km: null, riskTable: [], riskCurve: [], horizon };
  const last = sv.km[sv.km.length - 1];
  const points = [...sv.km.filter((p) => p.t <= horizon), { ...last, t: horizon }];
  const censor = t.filter((_, i) => e[i] === 0).sort((a, b) => a - b);
  const km = { name: "All patients", color: "#1E40AF", points, censor, median: sv.median };
  const out = {
    ...(cached.features || {}),
    summary: { ...counts, medianFollowup: sv.medianFollowup, medianEvent: sv.medianEvent, medianOS: sv.median },
    km, riskTable: sv.riskTable, riskCurve: sv.riskCurve, horizon,
  };
  qcCache.set(ex, out);
  return out;
}

// PPV and NPV from sensitivity, specificity and prevalence (Bayes' rule).
export function predictiveValuesAt(sens, spec, p) {
  if (![sens, spec, p].every((v) => v != null && Number.isFinite(v))) return { ppv: null, npv: null };
  const ppvNum = sens * p, ppvDen = sens * p + (1 - spec) * (1 - p);
  const npvNum = spec * (1 - p), npvDen = spec * (1 - p) + (1 - sens) * p;
  return { ppv: ppvDen > 0 ? ppvNum / ppvDen : null, npv: npvDen > 0 ? npvNum / npvDen : null };
}

// ---- Stored results and result getters ----
// Results of the last completed run.
let RESULTS = null;
export function setResults(r) { RESULTS = r; }
export function getStoredResults() { return RESULTS; }
// How long the last run took ({ startedAt, totalSec, trainSec }), or null.
export function getRunTiming() { return RESULTS?.timing || null; }

// Result bucket for a config: the chosen feature set, set B in set comparisons, or the main run.
function bucket(cfg) {
  if (!RESULTS) return null;
  if (cfg.featureSet) return RESULTS.sets?.[cfg.featureSet] || null;
  if (RESULTS.mode === "compare_sets") return RESULTS.sets?.B || null;
  const sel = cfg.__panelSel ?? cfg.__view?.panelSel;
  if (RESULTS.mode === "panel" && sel != null) return panelBucket(RESULTS.main, sel);
  return RESULTS.main || null;
}

// Optimal panel search: the main bucket with the recommended panel replaced by another panel of the
// Pareto front (by size), when that panel was evaluated on the held-out samples; its id is model + "@k" + size.
function panelBucket(main, k) {
  const P = RESULTS.panel || {};
  const E = P.evals?.[k];
  if (!main || k === P.knee_k || !E?.models?.length) return main;
  const mid = P.model, all = `${mid}@all`, id = `${mid}@k${k}`;
  return {
    ...main, models: [{ ...E.models[0], id }, main.models[1]],
    stats: { [id]: E.stats?.[mid] || {}, [all]: main.stats?.[all] || {} },
    classMetrics: main.classMetrics ? { [id]: E.classMetrics?.[mid] || null, [all]: main.classMetrics[all] } : null,
  };
}

// Summary statistic (mean, sd, n) of a metric across seeds, or an empty one.
const seedStat = (b, mid, k) => b.stats?.[mid]?.[k] || { mean: null, sd: null, n: 0 };
const nameOf = (mid) => {
  if (RESULTS?.mode === "panel") {
    const P = RESULTS.panel || {};
    if (String(mid).endsWith("@all")) return `All ${(P.candidates || []).length} candidates (reference)`;
    const sel = String(mid).match(/@k(\d+)$/);
    if (sel) return `Selected panel · ${sel[1]} feature${sel[1] === "1" ? "" : "s"}`;
    return `Recommended panel · ${(P.knee || []).length} feature${(P.knee || []).length === 1 ? "" : "s"}`;
  }
  return (MODELS.find((m) => m.id === mid) || MODELS_SURV.find((m) => m.id === mid) || {}).name || mid;
};
const num = (v, d = 0) => (v == null || Number.isNaN(Number(v)) ? d : Number(v));

// Binary classification results per model, with per-seed metrics and curves.
export function getResults(cfg) {
  const b = bucket(cfg);
  if (!b || b.task !== "binary") return { perModel: [], modeKey: "all", repIdx: 0 };
  const perModel = b.models.map((m) => ({
    id: m.id, name: nameOf(m.id), stats: b.stats?.[m.id] || {}, shap: m.seeds[0]?.shap || [], lime: m.seeds[0]?.lime || [], limeCases: m.seeds[0]?.lime_cases || [],
    perseed: m.seeds.map((s) => ({
      seed: s.seed, auc: num(s.auc), aucSd: s.auc_sd ?? null, bal: num(s.bal), sen: num(s.sen), spe: num(s.spe),
      auprc: num(s.auprc), auprcSd: s.auprc_sd ?? null, f1: num(s.f1), ppv: num(s.ppv), npv: num(s.npv), prevalence: s.prevalence,
      roc: s.roc || [], pr: s.pr || [], imp: s.imp || [], tuning: s.tuning, shap: s.shap || [], lime: s.lime || [], limeCases: s.lime_cases || [],
      pooled: s.pooled || null,
    })),
  }));

  return { perModel, modeKey: "all", repIdx: b.rep ?? 0 };
}

// Picks one seed run per model (clamped to the available seeds) as a flat result row.
export function projectRun(perModel, idx) {
  return perModel.map((m) => {
    const r = m.perseed[Math.min(idx, m.perseed.length - 1)] || {};
    return { id: m.id, name: m.name, shap: r.shap || m.shap, lime: r.lime || m.lime, limeCases: r.limeCases || m.limeCases || [], auc: r.auc, aucSd: r.aucSd, auprcSd: r.auprcSd, bal: r.bal, sen: r.sen,
      spe: r.spe, roc: r.roc, importance: r.imp || [], auprc: r.auprc, pr: r.pr, f1: r.f1, ppv: r.ppv,
      npv: r.npv, prevalence: r.prevalence, pooled: r.pooled || null };
  });
}

// Median metric of set A and set B and their difference for a model.
function setMed(mid) {
  const m = RESULTS?.setMedians?.[mid] || {};
  return { medA: m.medA ?? NaN, medB: m.medB ?? NaN, delta: m.medDelta ?? NaN };
}

// Binary feature-set comparison: per-model AUCs per seed, medians and the Wilcoxon test.
export function getSetComparison(cfg) {
  if (!RESULTS || RESULTS.mode !== "compare_sets" || RESULTS.task !== "binary") return { rows: [], setA: {}, setB: {}, seeds: [], repIdx: 0 };
  const A = getResults({ ...cfg, featureSet: "A" }), B = getResults({ ...cfg, featureSet: "B" });
  const rows = A.perModel.map((ma) => {
    const mb = B.perModel.find((x) => x.id === ma.id);
    if (!mb) return null;
    const a = ma.perseed.map((p) => p.auc), bb = mb.perseed.map((p) => p.auc);
    const w = RESULTS.wilcoxon?.[ma.id] || {};
    return {
      model: ma.name, A: a, B: bb, perseedA: ma.perseed, perseedB: mb.perseed,
      statA: seedStat(RESULTS.sets.A, ma.id, "auc"), statB: seedStat(RESULTS.sets.B, ma.id, "auc"), meanDelta: RESULTS.pairedDelta?.[ma.id] ?? null,
      ...setMed(ma.id),
      nPairs: Math.min(a.length, bb.length), W: a.length >= 2 ? w.W ?? null : null, p: w.p ?? null,
    };
  }).filter(Boolean);
  return {
    rows,
    setA: { label: cfg.setALabel || "Set A", n: (cfg.setA || []).length },
    setB: { label: cfg.setBLabel || "Set B", n: (cfg.setB || []).length },
    seeds: rows[0]?.perseedA.map((p) => p.seed) || [],
    repIdx: RESULTS.combosRep ?? 0,
  };
}

// Multi-class results per model, with the representative seed run expanded.
export function getMulticlass(cfg) {
  const b = bucket(cfg);
  const empty = { classes: [], perModel: [], modeKey: "all", total: 0, minSupport: 0, imbalanceRatio: 1, nSamp: 0, repIdx: 0 };
  if (!b || b.task !== "multiclass") return empty;
  const classes = b.classes.map((name, i) => ({ name, color: classColor(i), n: b.counts[name] || 0 }));
  const K = classes.length;
  const total = classes.reduce((s, c) => s + c.n, 0);
  const minSupport = Math.min(...classes.map((c) => c.n));
  const imbalanceRatio = Math.max(...classes.map((c) => c.n)) / Math.max(1, minSupport);
  const perModelBase = b.models.map((m) => {
    const perseed = m.seeds.map((s) => ({ seed: s.seed, macroAuc: num(s.macroAuc), macroF1: num(s.macroF1), balAcc: num(s.balAcc),
      kappa: num(s.kappa), mcc: num(s.mcc), macroAuprc: num(s.macroAuprc), auc: num(s.macroAuc) }));
    const runs = m.seeds.map((s, i) => buildMcRun(s, classes, b.classMetrics?.[m.id]?.[i]));
    const stat = (k) => { const st = seedStat(b, m.id, k); return { mean: st.mean ?? NaN, sd: st.sd }; };
    const summary = { macroAuc: stat("macroAuc"), macroF1: stat("macroF1"), balAcc: stat("balAcc"), kappa: stat("kappa"), macroAuprc: stat("macroAuprc") };
    return { id: m.id, name: nameOf(m.id), stats: b.stats?.[m.id] || {}, classes, perseed, runs, summary, importance: m.seeds[0]?.imp || [], shap: m.seeds[0]?.shap || [],
      shapClass: m.seeds[0]?.shap_class || [], lime: m.seeds[0]?.lime || [], limeClass: m.seeds[0]?.lime_class ?? null, limeCases: m.seeds[0]?.lime_cases || [] };
  });
  const repIdx = b.rep ?? 0;
  const perModel = perModelBase.map((m) => {
    const run = m.runs[Math.min(repIdx, m.runs.length - 1)] || m.runs[0];
    return { ...m, confusion: run.confusion, perClass: run.perClass, macroRoc: run.macroRoc, macroAucRun: run.macroAucRun, macroAuprc: run.macroAuprc, macroPpv: run.macroPpv, macroNpv: run.macroNpv,
      importance: run.importance, shap: run.shap, shapClass: run.shapClass, lime: run.lime, limeClass: run.limeClass, limeCases: run.limeCases,
      summary: { ...m.summary, mcc: run.mccObs, acc: run.accObs } };
  });
  return { classes, perModel, modeKey: "all", total, minSupport, imbalanceRatio, nSamp: total, repIdx, K };
}

// Per-class metrics, curves and the confusion matrix of one multi-class seed run.
function buildMcRun(s, classes, cm) {
  const C = s.confusion;
  const per = cm?.perClass || [];
  const perClass = classes.map((c, i) => {
    const d = per[i] || {};
    const cv = s.curves?.[i] || {};
    return {
      cls: c.name, color: c.color, support: d.support ?? 0, prevalence: d.prevalence ?? null, baseline: d.prevalence ?? null,
      sensitivity: d.sensitivity ?? null, specificity: d.specificity ?? null, ppv: d.ppv ?? null, npv: d.npv ?? null,
      lrPos: d.lrPos ?? null, lrNeg: d.lrNeg ?? null,
      auc: num(cv.auc), aucSd: cv.auc_sd ?? null, auprcSd: cv.auprc_sd ?? null, mcc: d.mcc ?? null,
      precision: d.ppv ?? null, recall: d.sensitivity ?? null, f1: d.f1 ?? null,
      auprc: num(cv.auprc), pr: cv.pr || [], roc: cv.roc || [],
      nSens: d.nSens ?? 0, nSpec: d.nSpec ?? 0, nPpv: d.nPpv ?? 0, nNpv: d.nNpv ?? 0, ci: d.ci || {},
    };
  });
  return { confusion: C, perClass, macroRoc: s.macroRoc || [], macroAucRun: s.macroAuc ?? null, macroAuprc: num(s.macroAuprc), mccObs: cm?.mcc ?? null, accObs: cm?.acc ?? null,
    macroPpv: cm?.macroPpv ?? null, macroNpv: cm?.macroNpv ?? null, avg: { macro: cm?.macro || {}, weighted: cm?.weighted || {} },
    importance: s.imp || [], shap: s.shap || [], shapClass: s.shap_class || [], lime: s.lime || [], limeClass: s.lime_class ?? null, limeCases: s.lime_cases || [] };
}

// Survival results per model: C-index, IBS, risk-group Kaplan-Meier curves, time-dependent AUC and Brier scores.
export function getSurvival(cfg) {
  const b = bucket(cfg);
  if (!b || b.task !== "survival") return { models: [], hr: [], times: [], horizon: 60, nSamp: 0, nEvents: 0, repIdx: 0 };
  const models = b.models.map((m) => {
    const perseed = m.seeds.map((s) => ({ seed: s.seed, cIndex: num(s.cIndex), ibs: num(s.ibs), auc: num(s.cIndex) }));
    const runs = m.seeds.map((s) => ({
      cIndex: num(s.cIndex), ibs: num(s.ibs), iAuc: num(s.iAuc), calib: num(s.calib, null),
      km: {
        groups: (s.km?.groups || []).map((g, gi) => ({ ...g, color: gi === 0 ? SURV_COLORS.low : SURV_COLORS.high, median: g.median ?? null })),
        logrankP: s.km?.logrankP ?? null, hrGroup: s.km?.hrGroup ?? null, note: s.km?.note ?? null,
      },
      timeAuc: s.timeAuc || [], brier: s.brier || [], tdSplits: s.td_splits || [],
      importance: s.imp || [], shap: s.shap || [], survshap: s.survshap || null,
    }));
    return { id: m.id, name: nameOf(m.id), stats: b.stats?.[m.id] || {}, perseed, runs, importance: m.seeds[0]?.imp || [], shap: m.seeds[0]?.shap || [] };
  });
  const repIdx = b.rep ?? 0;
  models.forEach((m) => Object.assign(m, m.runs[Math.min(repIdx, m.runs.length - 1)] || m.runs[0]));
  return { models, hr: b.hr || [], times: b.times || [], horizon: b.horizon, nSamp: b.nSamp, nEvents: b.nEvents, repIdx };
}

// ---- Time-dependent ROC (survival) ----
// Time units per year.
export const UNIT_PER_YEAR = { years: 1, months: 12, weeks: 52.1775, days: 365.25 };
// Cached time-dependent ROC results per run, pending requests, the request queue,
// a version counter and change subscribers.
const tdCache = new WeakMap();
const tdAsked = new WeakMap();
let tdWanted = [];
let tdVersion = 0;
const tdListeners = new Set();
// Subscribes to new time-dependent ROC results; returns an unsubscribe function.
export function onTdRoc(fn) { tdListeners.add(fn); return () => tdListeners.delete(fn); }
// Counter that increases whenever new results arrive.
export const tdRocVersion = () => tdVersion;
function tdStore(splits, times, results) {
  let c = tdCache.get(splits);
  if (!c) tdCache.set(splits, (c = new Map()));
  times.forEach((t, i) => c.set(t, results[i] ?? null));
}

// Sends the queued requests to the worker, one call per run, and notifies subscribers.
function tdFlush() {
  const byRun = new Map();
  for (const [sp, t, done] of tdWanted.splice(0)) {
    if (!byRun.has(sp)) byRun.set(sp, { times: [], done: [] });
    byRun.get(sp).times.push(t); byRun.get(sp).done.push(done);
  }
  for (const [sp, { times, done }] of byRun) {
    call("td_roc", { groups: [sp], times })
      .then((r) => tdStore(sp, times, r.results?.[0] || []))
      .catch(() => tdStore(sp, times, []))
      .finally(() => { done.forEach((f) => f()); tdVersion++; tdListeners.forEach((f) => f()); });
  }
}
// Queues a request for one run and time point, batched in a microtask; returns its promise.
function tdRequest(splits, t) {
  let asked = tdAsked.get(splits);
  if (!asked) tdAsked.set(splits, (asked = new Map()));
  if (!asked.has(t)) {
    if (!tdWanted.length) queueMicrotask(tdFlush);
    asked.set(t, new Promise((res) => tdWanted.push([splits, t, res])));
  }
  return asked.get(t);
}
// Cached ROC at time t for a run; returns undefined and requests it when not computed yet.
export function tdRoc(splits, t) {
  if (!splits || !splits.length) return null;
  const c = tdCache.get(splits);
  if (c && c.has(t)) return c.get(t);
  tdRequest(splits, t);
  return undefined;
}

export async function ensureTdRoc(pairs) {
  await Promise.all(pairs.filter(([sp, t]) => sp && sp.length && !tdCache.get(sp)?.has(t)).map(([sp, t]) => tdRequest(sp, t)));
}

export const getTrocDefaultYears = () => RESULTS?.trocYears || [];
// Computes ROC at the default time points for the given runs; returns those years.
export async function precomputeTdRoc(runs, unit) {
  const live = runs.filter((sp) => sp && sp.length);
  if (!live.length) return [];
  const k = UNIT_PER_YEAR[unit] || 365.25;
  const r = await call("td_roc", { groups: live, per_year: k });
  const years = r.defaults || [];
  live.forEach((sp, i) => tdStore(sp, years.map((y) => y * k), r.results?.[i] || []));
  return years;
}

// Feature-set comparison for multi-class or survival runs (macro AUC or C-index).
export function getTaskSetComparison(cfg) {
  const isSurv = cfg.task === "survival";
  const metric = isSurv ? "C-index" : "Macro-AUC";
  if (!RESULTS || RESULTS.mode !== "compare_sets") return { rows: [], setA: {}, setB: {}, seeds: [], metric, repIdx: 0 };
  const A = RESULTS.sets.A, B = RESULTS.sets.B;
  const key = isSurv ? "cIndex" : "macroAuc";
  const rows = A.models.map((ma) => {
    const mb = B.models.find((x) => x.id === ma.id);
    if (!mb) return null;
    const a = ma.seeds.map((s) => num(s[key])), bb = mb.seeds.map((s) => num(s[key]));
    const w = RESULTS.wilcoxon?.[ma.id] || {};
    return {
      model: nameOf(ma.id), A: a, B: bb,
      impA: ma.seeds[0]?.imp || [], impB: mb.seeds[0]?.imp || [],
      statA: seedStat(A, ma.id, key), statB: seedStat(B, ma.id, key), meanDelta: RESULTS.pairedDelta?.[ma.id] ?? null,
      ...setMed(ma.id),
      nPairs: Math.min(a.length, bb.length), W: a.length >= 2 ? w.W ?? null : null, p: w.p ?? null,
    };
  }).filter(Boolean);
  return {
    rows, metric,
    setA: { label: cfg.setALabel || "Set A", n: (cfg.setA || []).length },
    setB: { label: cfg.setBLabel || "Set B", n: (cfg.setB || []).length },
    seeds: (rows[0]?.A || []).map((_, i) => i + 1),
    repIdx: RESULTS.combosRep ?? 0,
  };
}
