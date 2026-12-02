"use client";

// Orchestrates a live analysis run: builds one worker job per model, feature set and seed,
// tracks progress as a list of steps, then summarizes the results and stores them.

import { ENGINE_STEPS, call, cancelAll, loadedWorkers, loadingCounts, loadingNeeded, onStatus, poolStats, setRunMemory, warmUp, workersFor } from "./ml-runner";
import {
  getDataset, exampleFor, setResults, getStoredResults, precomputeTdRoc, survivalHorizon, multiclassClasses, idColumns,
  TUNE_PARAMS, TUNE_PARAMS_SURV, MODELS, MODELS_SURV, byCardOrder,
} from "./data";

// ---- Job helpers ----
// Display name of a model id (classification or survival), or the id itself.
const nameOf = (mid) => (MODELS.find((m) => m.id === mid) || MODELS_SURV.find((m) => m.id === mid) || {}).name || mid;

function extrasFor(cfg, mid) {
  const x = [];
  if (mid === "XGB") x.push("xgboost");
  if (mid === "LGBM") x.push("lightgbm");
  if (cfg.tuneMethod === "bayes") x.push("optuna");
  if (cfg.lime && cfg.task !== "survival") x.push("lime");
  return x;
}

// Tuning settings for one model: method, budget, search space and the selected parameters.
function tuneFor(cfg, mid) {
  const params = (cfg.task === "survival" ? TUNE_PARAMS_SURV : TUNE_PARAMS)[mid] || [];
  const tunable = params.filter((p) => !p.startsWith("("));
  const selected = (cfg.tuneParams?.[mid] ?? tunable).filter((p) => tunable.includes(p));
  return { method: cfg.tuneMethod || "random", budget: Number(cfg.tuneBudget) || 10, space: cfg.tuneSpace || "default", params: selected };
}

// RAM figure for progress text, marked as estimated when not measured.
// RAM as the Compute panel shows it: measured worker memory, or nothing when the browser can't report it.
const ramText = (gb, measured) => (measured ? `, ${(+gb).toFixed(1)} GB RAM` : "");

// Feature values as one float64 matrix (records by features) for the binary job hand-off, holding
// each value as the JSON records would carry it: missing, empty or non-finite becomes NaN and -0
// becomes 0. Returns null when a cell is not a number, so those data keep the JSON records.
function featureMatrix(records, feats) {
  const p = feats.length;
  const X = new Float64Array(records.length * p);
  for (let i = 0; i < records.length; i++) {
    const r = records[i];
    for (let j = 0; j < p; j++) {
      const v = r[feats[j]];
      if (v == null || v === "") X[i * p + j] = NaN;
      else if (typeof v === "number") X[i * p + j] = Number.isFinite(v) ? (v === 0 ? 0 : v) : NaN;
      else return null;
    }
  }
  return X;
}

// Copies only the given columns from each record, with missing values as null.
function project(records, cols) {
  return records.map((r) => {
    const o = {};
    for (const c of cols) o[c] = r[c] ?? null;
    return o;
  });
}

// ---- Run entry points ----
// The run in progress, so a repeated request with the same settings joins it.
let current = null;

// Cancels the current run and stops all workers.
export function cancelAnalysis() {
  cancelAll();
  current = null;
}

// Starts a run, or attaches to the identical one already running; resolves when results are stored.
export function runAnalysis(cfg, onProgress) {
  const key = JSON.stringify(cfg);
  if (current && current.key === key) {
    if (onProgress) current.listeners.add(onProgress);
    return current.promise;
  }
  const listeners = new Set(onProgress ? [onProgress] : []);
  const emit = (p) => listeners.forEach((fn) => fn(p));
  const promise = execute(cfg, emit).finally(() => { if (current && current.key === key) current = null; });
  current = { key, promise, listeners };
  return promise;
}

// ---- Progress estimation ----
// Fraction of a CV split reached at each phase (tuning fills 0 to 0.8).
const PHASE_AT = { prep: 0, fit: 0.85, test: 0.9 };

// Slow models whose random or grid tuning is spread over threads, one job per candidate,
// when the outer splits alone leave threads idle.
const SPREAD_TUNING = new Set(["RF", "XGB", "LGBM", "CATB", "MLP", "RSF", "GBS", "LOGIT", "ENET", "COXNET"]);
// Runs started in this session, for the key of each run's shared data.
let runCount = 0;

// Models whose SHAP values are sampled and so take a larger share of the run time.
const SAMPLED_SHAP = new Set(["RF", "MLP", "CATB", "RSF"]);
// Share of a job's run time spent on SHAP and LIME explanations.
const explainShare = (cfg, mid) => ({
  shap: cfg.shap ? (SAMPLED_SHAP.has(mid) || (mid === "SVM" && cfg.task === "multiclass") ? 0.6 : 0.12) : 0,
  lime: cfg.lime && cfg.task !== "survival" ? 0.04 : 0,
});

// Progress message for one worker phase of a split.
function phaseText(p) {
  switch (p.phase) {
    case "prep": return "Preprocessing the training part";
    case "tune": return `Tuning, candidate ${p.cand} of ${p.cands}${p.folds ? `, inner fold ${p.fold} of ${p.folds}` : ""}`;
    case "fit": return "Fitting the model";
    case "test": return "Scoring the test part";
    case "shap": return `Computing SHAP values${p.threads ? ` · on ${p.threads} thread${p.threads > 1 ? "s" : ""}` : ""}`;
    case "lime": return "Computing the LIME explanation";
    default: return "Working";
  }
}

// True when a survival event value matches the event code, as text or as a number.
const isEvent = (v, ev) => v != null && (String(v) === String(ev)
  || (Number.isFinite(Number(v)) && Number.isFinite(Number(ev)) && Number(v) === Number(ev)));

// ---- Step summaries ----
// One-line description of the samples and features used, by task.
function dataSummary(cfg, records, nFeat) {
  const has = (r, c) => r[c] != null && r[c] !== "";
  const feats = cfg.mode === "compare_sets" ? `${nFeat.A} and ${nFeat.B} features` : `${nFeat.main} features`;
  if (cfg.task === "survival") {
    const rows = records.filter((r) => has(r, cfg.timeCol) && has(r, cfg.eventCol) && Number.isFinite(Number(r[cfg.timeCol])) && Number(r[cfg.timeCol]) >= 0);
    const ev = rows.filter((r) => isEvent(r[cfg.eventCol], cfg.eventValue ?? "1")).length;
    return `${rows.length} samples · ${ev} events · ${feats}`;
  }
  if (cfg.task === "multiclass") {
    const classes = new Set(cfg.classOrder || []);
    const rows = records.filter((r) => has(r, cfg.labelCol) && (!classes.size || classes.has(String(r[cfg.labelCol]))));
    const k = classes.size || new Set(rows.map((r) => String(r[cfg.labelCol]))).size;
    return `${rows.length} samples in ${k} classes · ${feats}`;
  }
  const n = (v) => records.filter((r) => String(r[cfg.labelCol]) === String(v)).length;
  return `${n(cfg.pos) + n(cfg.neg)} samples (${n(cfg.pos)} ${cfg.pos}, ${n(cfg.neg)} ${cfg.neg}) · ${feats}`;
}

// One-line description of missing-value handling and scaling.
function prepSummary(cfg, ex, sets, noncont) {
  const feats = [...new Set(Object.values(sets).flat())];
  const nScaled = feats.filter((f) => !noncont.has(f)).length;
  const nLeft = feats.length - nScaled;
  const num = (k) => k.toLocaleString("en-US");
  const missing = (ex?.dataCheck?.nMissing ?? 0) === 0 ? "No missing values" : ({
    impute_knn: "Missing values: k-nearest-neighbor imputation",
    impute_median: "Missing values: training-fold median",
    drop_samples: "Samples with missing values dropped",
    drop_features: "Features with missing values dropped",
    none: "Missing values left as they are",
  }[cfg.na_action] || "Missing values: k-nearest-neighbor imputation");
  const scaling = `${num(nScaled)} feature${nScaled === 1 ? "" : "s"} centered and scaled${nLeft ? `, ${num(nLeft)} left unscaled` : ""}`;
  return `${missing} · ${scaling} · fitted on each training fold`;
}

// ---- Run execution ----
// Runs the analysis, then removes the listeners it added to the worker pool.
async function execute(cfg, emit) {
  const cleanup = [];
  try {
    if (cfg.mode === "panel") return await executePanel(cfg, emit, cleanup);
    return await executeRun(cfg, emit, cleanup);
  } finally {
    cleanup.forEach((fn) => fn());
  }
}

// Runs the full analysis for a config and reports progress snapshots through emit.
// The stored results include how long the run took, from start to stored results.
async function executeRun(cfg, emit, cleanup) {
  const startedAt = new Date();
  const tStart = performance.now();
  const ds = getDataset(cfg.datasetId);
  const ex = exampleFor(cfg);
  if (!ds || !ex) throw new Error("No dataset is loaded.");
  const task = cfg.task;
  const N = Math.max(1, Number(cfg.nRepeats) || 1);
  const models = cfg.mode === "single" ? cfg.models.slice(0, 1) : byCardOrder(cfg.models, task);
  const sets = cfg.mode === "compare_sets"
    ? { A: cfg.setA || [], B: cfg.setB || [] }
    : { main: cfg.selectedFeatures || [] };
  const target = task === "survival" ? [cfg.timeCol, cfg.eventCol] : [cfg.labelCol];
  const noncont = new Set(cfg.noncont || []);
  const classes = task === "multiclass"
    ? ((cfg.classOrder || []).length ? cfg.classOrder : multiclassClasses(ex).map((c) => c.name))
    : null;
  const horizon = task === "survival" ? survivalHorizon(ex) : null;
  const fn = task === "survival" ? "run_survival" : task === "multiclass" ? "run_multiclass" : "run_binary";
  const kInner = cfg.kinner === "loocv" ? "loocv" : Number(cfg.kinner) || 5;

  const base = {
    na_action: cfg.na_action || "impute_knn",
    split_ratio: Number(cfg.split) || 0.7,
    k_outer: Number(cfg.kouter) || 5,
    k_inner: kInner,
    top_k: Number(cfg.topK) || 12,
    ...(task === "survival" ? { time_col: cfg.timeCol, event_col: cfg.eventCol, event_value: String(cfg.eventValue ?? "1"), horizon }
      : task === "multiclass" ? { label_col: cfg.labelCol, classes }
        : { label_col: cfg.labelCol, classname: [cfg.pos, cfg.neg] }),
  };
  const setLabel = (k) => (k === "A" ? cfg.setALabel || "Set A" : k === "B" ? cfg.setBLabel || "Set B" : "");
  const runName = (j) => `${nameOf(j.mid)}${j.setKey !== "main" ? ` · ${setLabel(j.setKey)}` : ""}`;

  for (const [setKey, feats] of Object.entries(sets)) {
    if (!feats.length) throw new Error(`Feature set ${setKey} is empty.`);
  }
  const idCol = idColumns(cfg)[0] || null;
  const jobs = [];

  const setData = Object.fromEntries(Object.entries(sets).map(([k, feats]) => {
    const keep = [...target, ...(idCol ? [idCol] : [])];
    const X = feats.some((f) => keep.includes(f)) ? null : featureMatrix(ds.records, feats);
    return [k, X ? { data: project(ds.records, [...new Set(keep)]), __bin: X } : { data: project(ds.records, [...new Set([...feats, ...keep])]) }];
  }));
  for (const mid of models) {
    for (const [setKey, feats] of Object.entries(sets)) {
      const data = setData[setKey];
      const cont = feats.filter((f) => !noncont.has(f));
      for (let s = 1; s <= N; s++) {
        jobs.push({ key: `run:${mid}:${setKey}:${s}`, setKey, mid, seed: (Number(cfg.seedStart) || 1) + s - 1, frac: 0, splits: 0, shapF: 0, limeF: 0, w: explainShare(cfg, mid), payload: {
          ...base, ...data, features: feats, continuous_cols: cont, model: mid, seed: (Number(cfg.seedStart) || 1) + s - 1,
          tune: tuneFor(cfg, mid), shap: !!cfg.shap, lime: !!cfg.lime && task !== "survival", id_col: idCol,

          ...(cfg.explainAll !== false ? { top_k: feats.length } : {}),
        } });
      }
    }
  }
  const total = jobs.length;
  const metricKey = task === "survival" ? "cIndex" : task === "multiclass" ? "macroAuc" : "auc";
  const metricName = task === "survival" ? "C-index" : task === "multiclass" ? "Macro AUC" : "AUC";

  const steps = [];
  const step = (key) => steps.find((s) => s.key === key);
  const add = (key, title, detail, at = steps.length, sub = 0, parent = null) => {
    const s = { key, title, detail, state: "pending", sub, parent };
    steps.splice(at, 0, s);
    return s;
  };
  const nFeat = Object.fromEntries(Object.entries(sets).map(([k, v]) => [k, v.length]));
  add("data", "Checking the dataset", dataSummary(cfg, ds.records, nFeat)).state = "done";
  add("prep", "Preparing the data", prepSummary(cfg, ex, sets, noncont)).state = "done";

  const extras = [...new Set(models.flatMap((mid) => extrasFor(cfg, mid)))];

  const nCols = Math.max(...Object.values(sets).map((f) => f.length)) + target.length;
  setRunMemory((ds.records.length * nCols * 8) / 1e6);
  const nSplitJobs = total * (base.k_outer || 1);
  const tuneMethod = cfg.tuneMethod || "random";
  const budget = Number(cfg.tuneBudget) || 10;
  const spreadTuning = (tuneMethod === "random" || tuneMethod === "grid") && cfg.kinner !== "none"
    && models.some((mid) => SPREAD_TUNING.has(mid)) && workersFor(nSplitJobs * budget) > nSplitJobs;
  const spreadExplain = (!!cfg.shap || (!!cfg.lime && task !== "survival")) && workersFor(2) > 1;
  const nJobs = spreadTuning ? nSplitJobs * budget : nSplitJobs;
  const nWorkers = workersFor(nJobs);

  const nLoaded = Math.min(loadedWorkers(), nWorkers);
  const threadsText = (k) => `${k} thread${k > 1 ? "s" : ""}`;
  const engineDetail = (stage) => (stage.startsWith("extra:") ? "Once per session"
    : nLoaded ? (stage === "runtime" ? `${threadsText(nWorkers)} in parallel` : "Each thread loads its own copy")
      : stage === "runtime" ? `Once per session · up to ${threadsText(nWorkers)} in parallel` : "Once per session");
  const need = loadingCounts(extras, nJobs);
  for (const stage of loadingNeeded(extras, nJobs)) if (ENGINE_STEPS[stage]) add(`engine:${stage}`, ENGINE_STEPS[stage], engineDetail(stage));
  const runsTitle = `${N} seed${N > 1 ? "s" : ""} × ${models.length} model${models.length > 1 ? "s" : ""}${cfg.mode === "compare_sets" ? " × 2 feature sets" : ""}`;

  const unit = (n) => `${models.length === 1 && Object.keys(sets).length === 1 ? "seed" : "seed run"}${n === 1 ? "" : "s"}`;
  add("runs", "Training and validating the models", `${total} ${unit(total)} · ${runsTitle}`);
  const K = base.k_outer || 1;
  const splitKey = (j, fi) => `${j.key}:split:${fi}`;
  for (const j of jobs) {
    add(j.key, `${runName(j)} · seed ${j.seed} of ${N}`, "Waiting", steps.length, 1);
    for (let fi = 0; fi < K; fi++) add(splitKey(j, fi), `Split ${fi + 1} of ${K}`, "Waiting", steps.length, 2, j.key);
  }
  add("summary", "Summarizing results across seeds", `${N} seed${N > 1 ? "s" : ""} × ${models.length} model${models.length > 1 ? "s" : ""}`);
  if (task === "survival") add("hr", "Estimating hazard ratios", "Univariable Cox model for each predictor");
  if (task === "survival") add("troc", "Computing time-dependent ROC curves", "At the default time points");
  if (cfg.mode === "compare_sets") add("wilcoxon", "Comparing the two feature sets", "Wilcoxon signed-rank test for each model");
  add("versions", "Recording software versions", "Listed in the analysis record of the report");

  let done = 0;
  let finishedAt = 0;
  let tRuns = null;

  const runRank = (s) => (s.state === "done" ? 0 : s.state === "active" ? 1 : 2);
  const orderRuns = () => {
    const first = steps.findIndex((s) => s.sub);
    if (first < 0) return;
    const subs = steps.filter((s) => s.sub);
    const seeds = subs.filter((s) => s.sub === 1);
    const pos = new Map(jobs.map((j, i) => [j.key, i]));
    seeds.sort((a, b) => runRank(a) - runRank(b) || (a.state === "done" ? a.at - b.at : pos.get(a.key) - pos.get(b.key)));
    const splitsOf = (k) => subs.filter((s) => s.parent === k);
    steps.splice(first, subs.length, ...seeds.flatMap((s) => [s, ...splitsOf(s.key)]));
  };
  const runsDetail = () => {
    const running = steps.filter((s) => s.sub === 1 && s.state === "active").length;
    const ps = poolStats();
    return `${done} of ${total} ${unit(total)} done${running ? ` · ${running} running` : ""} · ${ps.busy} thread${ps.busy === 1 ? "" : "s"} in use${ramText(ps.ramGB, ps.measured)}`;
  };
  let finalPct = null;
  const snapshot = () => {
    const f = jobs.reduce((a, j) => a + j.frac, 0) / Math.max(1, total);
    const pct = finalPct ?? Math.round(f * 97);
    const el = tRuns ? (performance.now() - tRuns) / 1000 : 0;

    const etaSec = finalPct != null ? 0 : f > 0.02 ? Math.max(0, Math.round((el * (1 - f)) / f)) : null;
    orderRuns();
    const shown = steps.filter((s) => s.sub !== 2 || step(s.parent).state === "active");
    return { done, total, pct, etaSec, etaAt: performance.now(), steps: shown.map((s) => ({ ...s })) };
  };
  let timer = null;
  const push = (now = false) => {
    if (now) { clearTimeout(timer); timer = null; emit(snapshot()); return; }
    if (!timer) timer = setTimeout(() => { timer = null; emit(snapshot()); }, 120);
  };
  const begin = (key, detail) => { const s = step(key); s.state = "active"; if (detail) s.detail = detail; push(true); };
  const finish = (key, detail) => { const s = step(key); s.state = "done"; if (detail != null) s.detail = detail; push(true); };
  push(true);

  const order = ["runtime", "packages", "code", ...extras.map((x) => `extra:${x}`), "ready"];
  const reached = new Map();
  const went = new Map();
  const unsub = onStatus(({ stage, worker }) => {
    const i = order.indexOf(stage);
    if (i < 0) return;
    reached.set(worker, Math.max(reached.get(worker) ?? -1, i));
    if (!went.has(worker)) went.set(worker, new Set());
    went.get(worker).add(stage);
    for (const s of steps) {
      if (!s.key.startsWith("engine:")) continue;
      const st = s.key.slice(7);
      const last = st === "packages" ? order.indexOf("code") : order.indexOf(st);
      const first = order.indexOf(st);
      const at = [...reached].filter(([w]) => went.get(w).has(st) || went.get(w).has("runtime")).map(([, r]) => r);
      const doneN = at.filter((r) => r > last).length;
      const busyN = at.filter((r) => r >= first && r <= last).length;
      const had = nWorkers - (need[st] || 0);
      const n = had + Math.max(need[st] || 0, at.length);
      if (s.state !== "done") s.state = had + doneN >= n ? "done" : busyN || doneN ? "active" : "pending";
      if (n > 1 && had + doneN < n) s.detail = `${had + doneN} of ${n} threads done`;
      else if (n > 1) s.detail = `${n} threads done`;
      else s.detail = engineDetail(st);
    }
    push();
  });
  cleanup.push(unsub);
  await warmUp(extras, nJobs);
  for (const s of steps) if (s.key.startsWith("engine:")) s.state = "done";
  push(true);

  tRuns = performance.now();
  begin("runs", runsDetail());
  const tick = setInterval(() => {
    const s = step("runs");
    if (s.state !== "active") return;
    const d = runsDetail();
    if (d !== s.detail) { s.detail = d; push(); }
  }, 1000);
  cleanup.push(() => clearInterval(tick));
  const out = {};
  const runKey = `run${++runCount}`;
  await Promise.all(jobs.map(async (j) => {
    let res;
    const callRun = (payload, extras, onP, opts = {}) => call(fn, payload, extras, onP, { ...opts, share: `${runKey}:${j.setKey}` });
    const t0 = performance.now();
    const splitFrac = new Array(K).fill(0);
    const update = () => {
      j.splits = splitFrac.reduce((a, b) => a + b, 0) / K;
      const wFold = 1 - j.w.shap - j.w.lime;
      j.frac = Math.min(0.99, wFold * j.splits + j.w.shap * j.shapF + j.w.lime * j.limeF);
      push();
    };
    const t1 = new Array(K).fill(0);
    const shapIn = new Array(K).fill(0);
    const seedDetail = () => {
      const subs = Array.from({ length: K }, (_, fi) => step(splitKey(j, fi)));
      const nDone = subs.filter((s) => s.state === "done").length;
      const nRun = subs.filter((s) => s.state === "active").length;
      return nDone === K ? "Combining the splits" : `${nDone} of ${K} splits done${nRun ? ` · ${nRun} running` : ""}`;
    };
    const onProgress = (fi) => (p) => {
      const s = step(j.key);
      if (s.state === "pending") { s.state = "active"; step("runs").detail = runsDetail(); }
      const sp = step(splitKey(j, fi));
      if (sp.state === "pending") { sp.state = "active"; t1[fi] = performance.now(); }
      sp.detail = cand[fi] && p.phase === "tune" ? candText(fi) : phaseText(p);
      s.detail = seedDetail();
      if (p.phase === "shap") {
        shapIn[fi] = Math.max(shapIn[fi], p.total ? p.done / p.total : 0);
        j.shapF = shapIn.reduce((a, b) => a + b, 0) / K;
        if (fi === 0 && j.limeF > 0) j.limeF = 1;
      } else if (p.phase === "lime") j.limeF = 0.5;
      else if (p.of && !(cand[fi] && p.phase === "tune")) {
        const within = p.phase === "tune"
          ? 0.8 * ((p.cand - 1 + (p.folds ? p.fold / p.folds : 0)) / Math.max(1, p.cands))
          : (PHASE_AT[p.phase] ?? 0);
        splitFrac[fi] = Math.max(splitFrac[fi], within);
      }
      update();
    };
    const cand = new Array(K).fill(null);
    const candText = (fi) => `Tuning, ${cand[fi].done} of ${cand[fi].n} candidates done${cand[fi].running ? ` · on ${cand[fi].running} thread${cand[fi].running > 1 ? "s" : ""}` : ""}`;
    const blocksOf = (n) => {
      const size = Math.ceil(n / Math.min(n, workersFor(n)));
      return Array.from({ length: Math.ceil(n / size) }, (_, b) => [b * size, Math.min(n, (b + 1) * size)]);
    };
    const finishSplit = async (fi, job, extras, opts) => {
      if (!spreadExplain || (fi !== 0 && !cfg.shap)) return callRun(job, extras, onProgress(fi), opts || { first: fi === 0 });
      const plan = await callRun({ ...job, shap_plan: true }, extras, onProgress(fi), opts || { first: fi === 0 });
      if (plan.shap_n == null && plan.lime_n == null) return plan;
      const n = plan.shap_n || 0;
      const shapBlocks = n ? blocksOf(n) : [];
      const doneIn = new Array(shapBlocks.length).fill(0);
      const running = new Set();
      const phiP = Promise.all(shapBlocks.map(([a, b], k) => call("shap_block", { shap_job: plan.shap_job, rows: [a, b] }, extras, (p) => {
        if (p.phase !== "shap") return;
        doneIn[k] = p.done;
        running.add(k);
        onProgress(fi)({ ...p, done: doneIn.reduce((x, y) => x + y, 0), total: n, threads: running.size });
      }, { first: fi === 0 }).then((r) => {
        doneIn[k] = b - a;
        running.delete(k);
        if (running.size) onProgress(fi)({ phase: "shap", done: doneIn.reduce((x, y) => x + y, 0), total: n, threads: running.size });
        return r.phi;
      })));
      const limeP = Promise.all((plan.lime_n ? blocksOf(plan.lime_n) : []).map(([a, b]) =>
        call("lime_block", { lime_job: plan.lime_job, rows: [a, b] }, extras, (p) => { if (p.phase === "lime") onProgress(fi)(p); }, { first: true })
          .then((r) => r.rows)));
      const [phi, limeRows] = await Promise.all([phiP, limeP]);
      return callRun({ ...job, cand_scores: plan.cand_scores, shap_fit: plan.shap_fit,
        ...(n ? { shap_phi: phi } : {}), ...(plan.lime_n ? { lime_rows: limeRows } : {}) }, extras, onProgress(fi), { front: true });
    };
    const runSplit = async (fi, extras) => {
      const job = { ...j.payload, fold: fi };
      if (!spreadTuning || !SPREAD_TUNING.has(j.mid)) return finishSplit(fi, job, extras);
      const plan = await callRun({ ...job, cand_plan: true }, extras, onProgress(fi), { first: fi === 0 });
      if (plan.cands == null) return plan;
      const c = cand[fi] = { n: plan.cands, done: 0, running: 0 };
      const sp = step(splitKey(j, fi));
      const scored = await Promise.all(blocksOf(c.n).map(([a, b]) => {
        let started = false;
        return callRun({ ...job, cand: [a, b] }, extras, (p) => {
          if (p.phase !== "tune" || p.fold) return;
          if (!started) { started = true; c.running += 1; }
          else c.done += 1;
          splitFrac[fi] = Math.max(splitFrac[fi], 0.8 * (c.done / c.n));
          onProgress(fi)(p);
        }, { first: fi === 0 }).then((r) => {
          c.running = Math.max(0, c.running - 1);
          c.done = Math.min(c.n, c.done + 1);
          splitFrac[fi] = Math.max(splitFrac[fi], 0.8 * (c.done / c.n));
          sp.detail = candText(fi);
          update();
          return r.scores;
        });
      }));
      cand[fi] = null;
      return finishSplit(fi, { ...job, cand_scores: scored.flat() }, extras, { front: true });
    };
    try {
      const extras = extrasFor(cfg, j.mid);
      const splits = await Promise.all(Array.from({ length: K }, (_, fi) =>
        runSplit(fi, extras).then((r) => {
          splitFrac[fi] = 1;
          const sp = step(splitKey(j, fi));
          sp.state = "done";
          sp.detail = `Done · ${Math.max(1, Math.round((performance.now() - (t1[fi] || t0)) / 1000))} s`;
          step(j.key).detail = seedDetail();
          if (j.w.shap) { shapIn[fi] = 1; j.shapF = shapIn.reduce((a, b) => a + b, 0) / K; }
          if (fi === 0 && j.w.lime) j.limeF = 1;
          update();
          return r;
        })));
      res = await callRun({ ...j.payload, folds: splits }, extras, null, { front: true });
    } catch (err) {
      if (err.message === "cancelled") throw err;
      throw new Error(`${runName(j)}, seed ${j.seed}: ${err.message}`);
    }
    out[j.setKey] = out[j.setKey] || {};
    (out[j.setKey][j.mid] = out[j.setKey][j.mid] || []).push(res);
    done += 1;
    j.frac = 1;
    const v = res?.[metricKey];
    const secs = Math.max(1, Math.round((performance.now() - t0) / 1000));
    step(j.key).at = ++finishedAt;
    step(j.key).state = "done";
    step("runs").detail = runsDetail();
    finish(j.key, `${metricName} ${Number.isFinite(v) ? v.toFixed(3) : "n/a"} · ${secs} s`);
  }));
  const trainSec = (performance.now() - tRuns) / 1000;
  const ps = poolStats();
  finish("runs", `${total} ${unit(total)} done · ${runsTitle} · up to ${ps.peak} thread${ps.peak === 1 ? "" : "s"}${ramText(ps.peakRamGB, ps.measured)}${ps.measured ? " at most" : ""}`);

  begin("summary");
  const buckets = {};
  for (const setKey of Object.keys(sets)) {
    const mlist = models.map((mid) => ({ id: mid, seeds: (out[setKey][mid] || []).sort((a, b) => a.seed - b.seed) }));
    const b = { task, models: mlist };
    if (task === "multiclass") {
      b.classes = classes;
      b.counts = Object.fromEntries(classes.map((c) => [c, ex.counts[c] || 0]));
    }
    if (task === "survival") {
      const first = mlist[0].seeds[0];

      b.horizon = horizon; b.times = first.eval_times || [];
      b.nSamp = first.n_samples; b.nEvents = first.n_events;
    }
    buckets[setKey] = b;
  }

  const SKIP = new Set(["seed", "n_samples", "n_events"]);
  const scalarSeeds = (seeds) => seeds.map((r) => Object.fromEntries(Object.entries(r || {})
    .filter(([k, v]) => !SKIP.has(k) && (v === null || typeof v === "number"))));
  const summary = await call("summarize_runs", {
    primary: metricKey,
    buckets: Object.fromEntries(Object.entries(buckets).map(([k, b]) => [k, { models: b.models.map((m) => ({
      id: m.id, seeds: scalarSeeds(m.seeds),
      ...(task === "multiclass" ? {
        confusion: m.seeds.map((r) => r.confusion || null),
        classAuc: m.seeds.map((r) => (r.curves || []).map((c) => c.auc ?? null)),
        classAuprc: m.seeds.map((r) => (r.curves || []).map((c) => c.auprc ?? null)),
      } : {}),
    })) }])),
  }, task === "multiclass" ? ["statsmodels"] : []);
  for (const [k, b] of Object.entries(buckets)) {
    b.stats = summary.buckets[k]?.stats || {};
    b.rep = summary.buckets[k]?.rep ?? 0;
    b.classMetrics = summary.buckets[k]?.classMetrics || null;
  }
  finish("summary");
  if (task === "survival") {
    begin("hr");
    for (const setKey of Object.keys(sets)) {

      const first = buckets[setKey].models[0].seeds[0];
      const top = (first.imp || []).map((d) => d.name);
      const r = await call("hr_table", {
        data: project(ds.records, [...top, cfg.timeCol, cfg.eventCol]), features: top,
        time_col: cfg.timeCol, event_col: cfg.eventCol, event_value: String(cfg.eventValue ?? "1"),
      });
      buckets[setKey].hr = r.hr || [];
    }
    finish("hr", `Univariable Cox model for ${(buckets[Object.keys(sets)[0]].hr || []).length} predictors`);
  }

  let trocYears = null;
  if (task === "survival") {
    begin("troc");
    trocYears = await precomputeTdRoc(Object.values(buckets).flatMap((b) => b.models.map((m) => m.seeds[Math.min(b.rep ?? 0, m.seeds.length - 1)]?.td_splits)),
      cfg.timeUnit || "days").catch(() => []);
    finish("troc", trocYears.length ? `At ${trocYears.map((y) => +y.toPrecision(3)).join(", ")} years` : "No time point could be estimated");
  }
  let wilcoxon = null;
  if (cfg.mode === "compare_sets") {
    begin("wilcoxon");
    const key = metricKey;
    wilcoxon = {};
    for (const mid of models) {
      const A = buckets.A.models.find((m) => m.id === mid).seeds.map((s) => s[key]);
      const B = buckets.B.models.find((m) => m.id === mid).seeds.map((s) => s[key]);
      wilcoxon[mid] = await call("wilcoxon", { A, B });
    }
    finish("wilcoxon");
  }
  begin("versions");
  let versions = null;
  try { versions = await call("versions", {}, [...new Set([...extras, "pandas", "statsmodels"])]); } catch { versions = null; }
  finish("versions");
  setResults({
    task, mode: cfg.mode, key: JSON.stringify(cfg), versions,
    ...(cfg.mode === "compare_sets" ? { sets: { A: buckets.A, B: buckets.B } } : { main: buckets.main }),
    wilcoxon, trocYears, combosRep: summary.combosRep ?? 0, pairedDelta: summary.pairedDelta || {}, setMedians: summary.setMedians || {},
    timing: { startedAt: startedAt.toISOString(), totalSec: (performance.now() - tStart) / 1000, trainSec },
  });
  finalPct = 100;
  push(true);
}

// One held-out split has no spread across splits: drop the per-split SDs (reported as 0) so no "± 0.000" shows.
const noSd = (o) => (Array.isArray(o) ? o.map(noSd) : o && typeof o === "object"
  ? Object.fromEntries(Object.entries(o).map(([k, v]) => [k, /_sd$/.test(k) ? null : noSd(v)])) : o);

// Analyzes another panel of the Pareto front of the stored panel search (by size) the way the recommended
// panel was: fitted on the discovery samples and tested once on the held-out samples, with the same
// explanations. The result is added to the stored results (panel.evals) and the rest is left as it was.
export async function analysePanel(k, onProgress) {
  const R = getStoredResults();
  const P = R?.panel;
  const pn = P?.panels?.find((d) => d.k === k);
  if (!P?.evalCfg || !pn) throw new Error("No panel search result to analyze.");
  const cleanup = [];
  try {
    await executeRun({ ...P.evalCfg, mode: "single", selectedFeatures: pn.genes }, onProgress || (() => {}), cleanup);
    const R2 = getStoredResults();
    setResults({ ...R, panel: { ...P, evals: { ...(P.evals || {}), [k]: noSd(R2.main) } } });
  } catch (e) {
    setResults(R);
    throw e;
  } finally {
    cleanup.forEach((fn) => fn());
  }
}

// ---- Optimal panel search ----
// The most candidate features a panel search takes.
export const PANEL_MAX = 50;
// Search effort presets: population N and generations G.
export const PANEL_PRESETS = { fast: { N: 20, G: 10, label: "Fast" }, balanced: { N: 32, G: 20, label: "Balanced" }, thorough: { N: 64, G: 50, label: "Thorough" } };
// Search settings of a config, with defaults.
export function panelSearchSettings(cfg) {
  const s = cfg.panelSearch || {};
  const preset = PANEL_PRESETS[s.preset] || s.preset === "custom" ? s.preset : "balanced";
  const base = PANEL_PRESETS[preset] || PANEL_PRESETS.balanced;
  const num = (v, d) => (Number.isFinite(Number(v)) && v !== "" && v != null ? Number(v) : d);
  return {
    preset, N: num(s.N, base.N), G: num(s.G, base.G), pc: num(s.pc, 0.33), f: num(s.f, 1),
    early: !!s.early, kmaxMode: s.kmaxMode === "max" ? "max" : "all", kmax: s.kmax ?? "",
  };
}
// Panel scoring CV of a config: a fold count or "loocv".
export function panelCv(cfg) {
  const k = cfg.panelK ?? 5;
  return k === "loocv" ? "loocv" : Math.max(2, Math.round(Number(k)) || 5);
}
// Random seed of a panel search.
export const panelSeed = (cfg) => Math.max(1, Math.round(Number(cfg.panelSeed)) || 1);
// Discovery share of a panel search (0.5 to 0.9); the rest is always held out for testing.
export const panelHold = (cfg) => Math.max(0.5, Math.min(0.9, Number(cfg.panelSplit) || 0.7));

// Runs an optimal panel search: NSGA2-CHS on the discovery samples (each panel scored by k-fold CV with
// the estimator's preset settings), the knee of the Pareto front as the recommended panel, then the
// recommended panel and all candidates fitted on the discovery samples and tested once on the held-out
// samples through the usual pipeline (one outer split at the discovery share and seed, the same split as
// the search; SHAP and LIME included). Every panel of the front also gets a test score. Results are stored
// as one bucket with two entries: the panel (model id) and all candidates (model id + "@all").
async function executePanel(cfg, emit, cleanup) {
  const ds = getDataset(cfg.datasetId);
  const ex = exampleFor(cfg);
  if (!ds || !ex) throw new Error("No dataset is loaded.");
  const task = cfg.task;
  const mid = (cfg.models || [])[0];
  const cand = cfg.selectedFeatures || [];
  if (!mid) throw new Error("Choose an estimator.");
  if (!cand.length) throw new Error("Choose at least one candidate feature.");
  if (cand.length > PANEL_MAX) throw new Error(`Optimal panel search takes at most ${PANEL_MAX} candidate features.`);
  const s = panelSearchSettings(cfg);
  const kcv = panelCv(cfg);
  const seed = panelSeed(cfg);
  const hold = panelHold(cfg);
  const target = task === "survival" ? [cfg.timeCol, cfg.eventCol] : [cfg.labelCol];
  const idCol = idColumns(cfg)[0] || null;
  const keep = [...new Set([...target, ...(idCol ? [idCol] : [])])];
  const X = cand.some((g) => keep.includes(g)) ? null : featureMatrix(ds.records, cand);
  const data = X ? { data: project(ds.records, keep), __bin: X } : { data: project(ds.records, [...new Set([...cand, ...keep])]) };
  const noncont = new Set(cfg.noncont || []);
  const classes = task === "multiclass" ? ((cfg.classOrder || []).length ? cfg.classOrder : multiclassClasses(ex).map((c) => c.name)) : null;
  const kmax = s.kmaxMode === "max" ? Math.max(1, Math.min(cand.length, Math.round(Number(s.kmax)) || cand.length)) : null;
  const payload = {
    ...data, task, features: cand, continuous_cols: cand.filter((g) => !noncont.has(g)), model: mid, na_action: cfg.na_action || "impute_knn", id_col: idCol, seed,
    search: { N: s.N, G: s.G, pc: s.pc, f: s.f, kmax, k_cv: kcv, early_stop: s.early ? 5 : null, holdout: hold },
    ...(task === "survival" ? { time_col: cfg.timeCol, event_col: cfg.eventCol, event_value: String(cfg.eventValue ?? "1") }
      : task === "multiclass" ? { label_col: cfg.labelCol, classes } : { label_col: cfg.labelCol, classname: [cfg.pos, cfg.neg] }),
  };
  const extras = mid === "XGB" ? ["xgboost"] : mid === "LGBM" ? ["lightgbm"] : [];
  const cvText = kcv === "loocv" ? "leave-one-out CV" : `${kcv}-fold CV`;
  const nDisc = Math.round(ds.records.length * hold);
  const nFolds = kcv === "loocv" ? nDisc : kcv;
  const where = `the discovery samples (${Math.round(hold * 100)}%)`;
  const expl = !!cfg.shap || (!!cfg.lime && task !== "survival");
  const explName = cfg.shap && cfg.lime && task !== "survival" ? "SHAP and LIME" : cfg.shap ? "SHAP" : "LIME";
  const node = (key, title, detail, sub = 0, parent = null) => ({ key, title, detail, state: "pending", sub, parent });
  const T = {
    runs: node("runs", "Searching for the optimal panel", `One run · seed ${seed}`),
    seed: node("pseed", `${nameOf(mid)} · seed ${seed}`, "Waiting", 1),
    folds: node("pfolds", "Cross-validation folds", "Waiting", 2, "pseed"),
    search: node("psearch", "NSGA2-CHS search on the discovery samples", "Waiting", 2, "pseed"),
    knee: node("pknee", "Knee of the Pareto front", "Waiting", 2, "pseed"),
    scores: node("pscores", "Held-out test scores of the knee panel", "Waiting", 2, "pseed"),
    ...(expl ? { expl: node("pexpl", `Explanations (${explName}) for the knee panel`, "Waiting", 2, "pseed") } : {}),
  };
  T.runs.state = "active"; T.seed.state = "active"; T.folds.state = "active"; T.seed.detail = "Preparing the folds";
  const tree = () => Object.values(T).map((x) => ({ ...x }));
  const head = [
    { key: "data", title: "Checking the dataset", detail: dataSummary(cfg, ds.records, { main: cand.length }), state: "done", sub: 0 },
    { key: "prep", title: "Preparing the data", detail: prepSummary(cfg, ex, { main: cand }, noncont), state: "done", sub: 0 },
  ];
  const evalText = `fitted on discovery, tested once on the held-out ${100 - Math.round(hold * 100)}%`;
  const tail = [{ key: "summary", title: "Summarizing the results", detail: evalText, state: "pending", sub: 0 }];
  const t0 = performance.now();
  let frac = 0;
  const emitPre = () => {
    const el = (performance.now() - t0) / 1000;
    emit({ done: 0, total: 1, pct: Math.round(55 * frac), etaSec: frac > 0.05 ? Math.round((el * (1 - frac)) / frac) : null, etaAt: performance.now(), steps: [...head, ...tree(), ...tail] });
  };
  emitPre();
  const share = `panel:${seed}:${performance.now()}`;
  const nThreads = workersFor(64);
  T.folds.detail = `Loading on ${nThreads} thread${nThreads > 1 ? "s" : ""}`;
  emitPre();
  await warmUp(extras, 64);
  T.folds.detail = `${Math.round(hold * 100)}% discovery / ${100 - Math.round(hold * 100)}% held-out · ${cvText} on ${where}, seed ${seed}`;
  emitPre();
  let state = null, scores = null, why = null, out = null;
  const tSearch = performance.now();
  for (;;) {
    const o = await call("panel_step", { ...payload, state, scores, why }, extras, null, { front: true, share });
    if (!o || o.error) throw new Error(o?.error || "The panel search failed.");
    if (T.folds.state !== "done") {
      T.folds.state = "done"; T.folds.detail = `Done · ${nFolds} folds on ${nDisc} discovery samples`;
      T.search.state = "active"; T.seed.detail = `Split done · search running on ${nThreads} thread${nThreads > 1 ? "s" : ""}`;
    }
    T.search.detail = `Generation ${Math.min(o.gen + 1, o.gens)} of ${o.gens} · Pareto front of ${o.front} panel${o.front === 1 ? "" : "s"} · ${Number(o.fits).toLocaleString("en-US")} model fits`;
    frac = Math.max(frac, o.gen / Math.max(1, o.gens));
    emitPre();
    if (o.done) { out = o.result; break; }
    const nf = o.folds;
    const pairs = o.need.flatMap((_, pi) => Array.from({ length: nf }, (__, fi) => [pi, fi]))
      .sort((a, b) => o.need[b[0]].length - o.need[a[0]].length || a[0] - b[0] || a[1] - b[1]);
    const nJobs = Math.min(pairs.length, nThreads * 3);
    const chunks = Array.from({ length: nJobs }, () => []);
    pairs.forEach((pr, i) => chunks[i % nJobs].push(pr));
    let scored = 0;
    const res = await Promise.all(chunks.map((ch) => call("panel_score", { ...payload, panels: o.need, pairs: ch }, extras, null, { share }).then((r) => {
      if (!r || r.error) throw new Error(r?.error || "Scoring a panel failed.");
      scored += ch.length;
      T.search.detail = `Generation ${o.gen + 1} of ${o.gens} · scoring ${o.need.length} new panel${o.need.length === 1 ? "" : "s"} (${Math.round((100 * scored) / pairs.length)}%) · Pareto front of ${o.front} panel${o.front === 1 ? "" : "s"}`;
      frac = Math.max(frac, (o.gen + scored / pairs.length) / Math.max(1, o.gens));
      emitPre();
      return r;
    })));
    scores = Object.fromEntries(o.keys.map((k) => [k, Array(nf).fill(null)]));
    why = {};
    for (const r of res) {
      for (const [pi, fi, v] of r.vals) scores[o.keys[pi]][fi] = v;
      for (const [k, n] of Object.entries(r.why || {})) why[k] = (why[k] || 0) + n;
    }
    state = o.state;
  }
  if (!out || out.error) throw new Error(out?.error || "The panel search failed.");
  const searchSec = (performance.now() - tSearch) / 1000;
  T.folds.state = "done";
  T.search.state = "done";
  T.search.detail = `Done in ${Math.round(searchSec)} s on ${nThreads} thread${nThreads > 1 ? "s" : ""} · Pareto front of ${out.panels.length} panels · ${Number(out.fits).toLocaleString("en-US")} model fits`;
  T.knee.state = "done";
  T.knee.detail = `${out.knee.length} feature${out.knee.length === 1 ? "" : "s"} · ${out.knee.join(", ")}`;
  T.scores.state = "active"; T.scores.detail = "The recommended panel and all candidates, on the held-out samples";
  T.seed.detail = "Search done · scoring the recommended panel";
  frac = 1;
  emitPre();
  const cfg2 = {
    ...cfg, mode: "compare_sets", models: [mid], setA: out.knee, setB: cand, setALabel: "Recommended panel", setBLabel: "All candidates",
    nRepeats: 1, seedStart: seed, kinner: "none", tuneParams: { ...(cfg.tuneParams || {}), [mid]: [] }, kouter: 1, split: hold,
  };
  const tScore = performance.now();
  await executeRun(cfg2, (snap) => {
    const runs = snap.steps.find((x) => x.key === "runs");
    const subs = snap.steps.filter((x) => x.sub);
    if (runs?.state === "done") {
      T.scores.state = "done"; T.scores.detail = `Done in ${Math.round((performance.now() - tScore) / 1000)} s`;
      if (T.expl) { T.expl.state = "done"; T.expl.detail = "Done"; }
      T.seed.state = "done"; T.seed.detail = "Done"; T.runs.state = "done"; T.runs.detail = `One run · seed ${seed} · done`;
    } else if (T.expl && subs.some((x) => /SHAP|LIME/.test(x.detail || ""))) {
      T.scores.state = "done"; T.scores.detail = "Done";
      T.expl.state = "active"; T.expl.detail = subs.find((x) => /SHAP|LIME/.test(x.detail || "")).detail;
    } else {
      const d = subs.find((x) => x.sub === 2 && x.state === "active")?.detail;
      if (d) T.scores.detail = d;
    }
    const rest = snap.steps.filter((x) => !x.sub && !["data", "prep", "runs", "wilcoxon"].includes(x.key))
      .map((x) => (x.key === "summary" ? { ...x, title: "Summarizing the results", detail: evalText } : x));
    const at = rest.findIndex((x) => x.key === "summary");
    const before = rest.slice(0, Math.max(0, at)), after = at < 0 ? rest : rest.slice(at);
    emit({ ...snap, pct: Math.round(55 + 0.45 * snap.pct), steps: [...head, ...before, ...tree(), ...after] });
  }, cleanup);
  const R = getStoredResults();
  const A = noSd(R.sets.A), B = noSd(R.sets.B);
  const all = `${mid}@all`;
  const main = {
    ...A, models: [{ ...A.models[0], id: mid }, { ...B.models[0], id: all }],
    stats: { [mid]: A.stats?.[mid] || {}, [all]: B.stats?.[mid] || {} }, rep: 0,
    classMetrics: A.classMetrics || B.classMetrics ? { [mid]: A.classMetrics?.[mid] || null, [all]: B.classMetrics?.[mid] || null } : null,
  };
  setResults({
    ...R, mode: "panel", key: JSON.stringify(cfg), main, sets: undefined, wilcoxon: null,
    panel: { ...out, candidates: cand, model: mid, kcv, seed, hold, evals: {}, evalCfg: { ...cfg2, setA: undefined, setB: undefined },
      fromConsensus: !!cfg.panelFromConsensus,
      timing: { threads: nThreads, searchSec, scoringSec: (performance.now() - tScore) / 1000 } },
    timing: { ...R.timing, totalSec: (performance.now() - t0) / 1000 },
  });
}
