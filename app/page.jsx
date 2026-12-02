"use client";
import katex from "katex";
import { createContext, useCallback, useContext, useMemo, useState, useRef, useEffect, useSyncExternalStore } from "react";
import { createPortal } from "react-dom";
import {
  Upload, ArrowRight, ArrowLeft, Play, RotateCcw, FileSpreadsheet,
  Settings2, BarChart3, CheckCircle2, AlertTriangle, Database, FlaskConical,
  Image as ImageIcon, FileDown, Sliders, Rocket, Wand2, Search, Menu, Layers, Images, HelpCircle,
  BookOpen, ChevronDown, ScatterChart, LineChart, BarChartHorizontal,
  Target, Activity, Clock, Moon, Sun, Lightbulb, GripVertical, Palette, X, Info, Copy, Check, Group,
} from "lucide-react";
import { Tour } from "@/components/tour";
import pkg from "../package.json";
import { ResourceMonitor } from "@/components/resource-monitor";
import { ChatPanel } from "@/components/chat-panel";
import { buildAppGuide, buildAboutApp } from "@/lib/chat-context";
import { downloadFigure, downloadAssembly, assembleCanvas, figureToCanvas, figureFile, downloadCSV, downloadZip, saveBlob, toCSV, FigureTooLargeError, PanelTooTallError, MAX_PANEL_IN, MAX_SPAN_ROWS, panelLabel, smartLayout } from "@/lib/export";
import { withContents, mdToHtml, mdToPdfBlob } from "@/lib/report";
import {
  Button, LoadingButton, Card, Field, Select, ChoiceCard, Toggle, Tile, StatChip, InfoTip, SegTabs, FolderTabs, RangeSlider,
} from "@/components/ui";
import {
  RocCurve, ImportanceBars, ShapBeeswarm, SurvShapLines, survShapColor, ShapClassBars, ShapMeanBars, SHAP_ROWS, LimeExplanation, GroupedBoxplot, Venn, AucDist, PcaPlot, DensityLines, SampleBoxplots, ClassBalanceSvg,
  PrCurves, MultiRoc, ClassMetricBars, PpvNpvCurve, ConfusionMatrix, KaplanMeier, TimeSeriesLine, HazardForest,
  PaletteCtx, PlotColorsCtx, TimeUnitCtx, HeldOutCtx, JOURNAL_PALETTES, BRAND, ACCENT, VENN_COLORS, SHAP_HIGH, SHAP_LOW
} from "@/components/charts";
import {
  MODELS, MODES, TASKS, MODELS_SURV, TUNE_PARAMS_SURV, FEATURE_MODES, NONCONT_DEFAULT, byCardOrder,
  getMulticlass, getSurvival, multiclassClasses, getMulticlassQC, getSurvivalQC, predictiveValuesAt, QC_COLORS,
  FEATURES_ALL, FEATURE_KIND, FEATURES_AUTO, LIPID_FEATURES, CLINICAL_COLS,
  getResults, getRunTiming, getStoredResults, getSetComparison, getTaskSetComparison, projectRun, getQC, precomputeQC, qcReady, CATEGORICAL_MAX, idColumns, columnKind, TUNE_METHODS, TUNE_PARAMS,
  OMICS_LABEL, TIME_UNITS, UNIT_PER_YEAR, tdRoc, onTdRoc, tdRocVersion, getTrocDefaultYears, BUILTIN_EXAMPLES, loadBuiltin, readTable, getDataset, registerDataset, restoreDataset, exampleFor, orderBinaryClasses, syncDataset, sanitizeCfg, survivalColumns, columnRoles,
} from "@/lib/data";
import { inferDataset } from "@/lib/csv";
import { keepPanelColumns } from "@/lib/data";
import { runAnalysis, cancelAnalysis, analysePanel, PANEL_MAX, PANEL_PRESETS, panelSearchSettings, panelCv, panelSeed, panelHold } from "@/lib/live";
import { isSupported } from "@/lib/ml-runner";

// ---- Shared hooks and stores ----

// Returns `value` only after it has stayed unchanged for `delay` ms.
function useDebounced(value, delay = 600) {
  const [v, setV] = useState(value);
  useEffect(() => {
    const t = setTimeout(() => setV(value), delay);
    return () => clearTimeout(t);
  }, [value, delay]);
  return v;
}

// Global store for live run progress, so only subscribers re-render on each update.
const runProgStore = {
  p: null, subs: new Set(),
  set(p) { this.p = p; this.subs.forEach((f) => f()); },
};
const useRunProg = () => useSyncExternalStore(
  (cb) => { runProgStore.subs.add(cb); return () => runProgStore.subs.delete(cb); },
  () => runProgStore.p, () => null);

// Tells steps whether an analysis is running and how to stop or return to it.
const RunLockCtx = createContext({ running: false });

// Shares per-view UI state (e.g. selected repeat) between the results and export pages.
const ViewSyncCtx = createContext(null);
// Like useState, but stored in the shared view state when a ViewSyncCtx is present.
function useSyncedN(key, init) {
  const ctx = useContext(ViewSyncCtx);
  const local = useState(init);
  if (!ctx) return local;
  const v = ctx.view[key] ?? init;
  return [v, (x) => ctx.setView((st) => ({ ...st, [key]: typeof x === "function" ? x(st[key] ?? init) : x }))];
}

const nOf = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
// Reads a shared view value from cfg.__view, falling back to a default.
const viewN = (cfg, key, fallback) => cfg?.__view?.[key] ?? fallback;
// Number of features the SHAP and LIME tabs show (their shared Top N / Top %), for figures.
const explainN = (cfg, max) => {
  const st = cfg?.__view?.explainCut;
  if (!st) return cfg?.topK || 12;
  const base = (cfg.selectedFeatures || FEATURES_ALL).length || max;
  return Math.max(1, Math.min(max, st.mode === "pct" ? Math.round((st.pct / 100) * base) : st.n));
};

// ---- Wizard steps and tours ----

// Ordered wizard steps shown in the side navigation.
const STEPS = [
  { id: "task", label: "Mode" }, { id: "data", label: "Data" },
  { id: "groups", label: "Target" },
  { id: "check", label: "Quality" }, { id: "mode", label: "Analysis" },
  { id: "features", label: "Features" }, { id: "models", label: "Models" },
  { id: "explain", label: "Explanations" }, { id: "validation", label: "Validation" },
  { id: "review", label: "Review" }, { id: "results", label: "Results" },
  { id: "export", label: "Export" },
];

// 1-based step number of a step id.
const sNo = (id) => STEPS.findIndex((s) => s.id === id) + 1;

// Generic tour of the app shell, used when a page has no tour of its own.
const SHELL_STEPS = [
  { sel: '[data-tour="stepnav"]', title: "Your steps", body: "Work through the analysis one small step at a time. This panel shows where you are. Click any step to jump back." },
  { sel: '[data-tour="menu"]', title: "Show / hide steps", body: "Hide or show the steps panel here to free up space." },
  { sel: '[data-tour="tutorial"]', title: "Replay anytime", body: "Click here to replay this page's tutorial whenever you need it." },
];

const nth = (tour, i) => `[data-tour="${tour}"] > :nth-child(${i})`;
const clickTab = (scope, id) => () => document.querySelector(`[data-tour="${scope}"] [data-tab="${id}"]`)?.click();
// What each prediction task needs, in words.
const TASK_NOUN = { binary: "two classes", multiclass: "three or more classes", survival: "a time and an event column" };
// Opens the Compute panel for a tour step (a click elsewhere, such as on Next, closes it).
const openCompute = () => { if (!document.querySelector('[data-tour="compute-panel"]')) document.querySelector('[data-tour="compute"]')?.click(); };
// Tour of the Compute button and panel in the top bar.
const COMPUTE_STEPS = [
  { sel: '[data-tour="compute"]', title: "Compute", body: "Shows the threads and RAM the analysis uses. A green dot on the button means an analysis is using threads right now. We'll open it." },
  { sel: '[data-tour="compute-threads"]', action: openCompute, title: "Threads in use", body: "How many threads are working, out of the most allowed, over the last minute. Each outer split of a seed runs on its own thread. With random or grid tuning of a slower model, its tuning candidates can too when threads are free." },
  { sel: '[data-tour="compute-ram"]', action: openCompute, title: "RAM used", body: "Memory used by the analysis, out of this device's RAM when the browser reports it. It fills in once an analysis starts." },
  { sel: '[data-tour="compute-limit"]', action: openCompute, title: "Threads to use", body: "The most threads the analysis may use, half of this device's by default. Your choice is remembered. More threads finish sooner but leave less for other apps. If RAM runs short, the app uses fewer and says so here." },
];
// Tour step for the banner shown on other pages while a run is going or has just finished.
const RUN_BANNER_STEP = { sel: '[data-tour="run-banner"]', title: "Your analysis", body: "While the analysis runs, this bar shows its progress on every page, and Back to the run opens the step tracker. When it finishes, View results opens the results. Pressing Continue on a step while it runs asks before cancelling the run." };
// Per-page tutorial steps, keyed by view id.
const PAGE_TOURS = {
  task: () => [
    { sel: '[data-tour="stepnav"]', title: "Your steps", body: "The analysis runs one small step at a time. This panel shows every step and where you are. Click any step you have already reached to go back to it." },
    { sel: '[data-tour="menu"]', title: "Show or hide the steps", body: "Fold the steps panel away when you want more room, and bring it back here." },
    ...COMPUTE_STEPS,
    { sel: '[data-tour="theme"]', title: "Light or dark mode", body: "Switch the color theme. Your choice is remembered on this device." },
    { sel: '[data-tour="tutorial"]', title: "Tutorial", body: "Replays the walkthrough of the page you are on. Every page has its own." },
    { sel: '[data-tour="about"]', title: "About", body: "The app version, the team and contact, and how to cite EasyOmicsMarker." },
    { sel: '[data-tour="restart"]', title: "Restart", body: "Starts a new analysis at the Mode step. Your current settings and results are cleared, so export them first if you need them." },
    { sel: '[data-tour="logo"]', title: "Start over", body: "The logo takes you back to the landing page and clears everything, including a panel or consensus run, so export your results first if you need them." },
    { sel: '[data-tour="chat"]', title: "Omics.AI", body: "The round AI button at the top right opens a side panel where you can discuss your data and results with an AI model, using your own API key. Patient IDs and values are never sent to cloud AI. The panel has its own tutorial." },
    { sel: nth("task-cards", 1), title: "Two-class (binary)", body: "Tell two groups apart, e.g. tumor vs normal. Needs a class column with exactly two values, and you choose which one is the positive class." },
    { sel: nth("task-cards", 2), title: "Multi-class", body: "Assign each sample to one of three or more classes, e.g. disease subtypes. Needs a class column with three or more classes." },
    { sel: nth("task-cards", 3), title: "Survival (time to event)", body: "Rank patients by risk of an event over time. Needs a numeric follow-up time and an event column with two values (event / censored)." },
    { sel: '[data-tour="continue"]', title: "Continue to the data", body: "The mode decides which targets, algorithms and metrics are offered. Changing it later starts the setup over, so pick it first." },
  ],
  data: (cfg) => [
    { sel: '[data-tour="data-mode"]', title: "Your prediction mode", body: "The mode chosen on the Mode step and the outcome column(s) your file needs for it. Click Change to go back and pick another mode." },
    { sel: '[data-tour="expected-input"]', title: "What to upload", body: "Values should already be normalized and, for omics data, log-transformed, ideally for the candidate biomarkers from your exploratory study. The app centers and scales the features, but does not normalize or log-transform them." },
    { sel: '[data-tour="upload"]', title: "Upload a file", body: `Click or drop a CSV (or TSV / TXT) with samples in rows and features in columns${cfg.task === "survival" ? ", plus a follow-up time and an event column" : ", plus one class column"}. Excel files must be saved as CSV first. A file with features in rows is turned around automatically. Your data stays on this device and is not sent to a server.` },
    { sel: '[data-tour="sample-data"]', title: "Sample file", body: "Download a small example of the expected layout and copy its structure." },
    { sel: '[data-tour="examples"]', title: "Built-in examples", body: `Ready-made ${cfg.task === "survival" ? "survival" : cfg.task === "multiclass" ? "multi-class" : "two-class"} datasets with their reference. Large ones are cut to their 100 most informative features so an analysis finishes in minutes in the browser. Click a selected example again to unload it.` },
    { sel: '[data-tour="data-loaded"]', title: "What was loaded", body: "The dataset name and its size (samples × features) once it is read. Check the numbers match your file." },
    { sel: '[data-tour="panel-cohort"]', title: "Testing a panel on a new cohort", body: "This run tests a panel or consensus features from an earlier analysis. Upload an independent cohort that measures them with the same names. Only the panel features are used. If some are missing, the note lists them and a smaller panel is tested." },
    { sel: '[data-tour="panel-genes"]', title: "The panel features", body: "The features the new cohort needs. Column names must match exactly." },
    { sel: '[data-tour="continue"]', title: "Continue", body: "Available once a dataset is loaded. Next you confirm the target." },
  ],
  groups: (cfg) => (cfg.task === "survival" ? [
    { sel: '[data-tour="groups-col"]', title: "Follow-up time", body: "The column with the time to the event or to the last follow-up. It must be a number, zero or more, in every row. Set its unit so axes and tables are labeled correctly." },
    { sel: '[data-tour="col-more"]', title: "Column not in the list?", body: "The list shows columns whose name looks like a time or event. Open this to search every column of the file." },
    { sel: '[data-tour="groups-eventcoding"]', title: "Event status", body: "The column that says whether the event happened. It must have exactly two values. Click the value that means the event happened, and the other one counts as censored." },
    { sel: '[data-tour="continue"]', title: "Checked before you continue", body: "Continue stays blocked, with a message, if the time is not numeric or negative, the event column does not have exactly two values, or there are fewer than two events or censored patients." },
  ] : [
    { sel: '[data-tour="groups-col"]', title: "Class column", body: `The column with the class of each sample. It must have ${cfg.task === "multiclass" ? "three or more classes" : "exactly two values"}. The list shows the columns that look like labels, and any other column can be chosen under “Column not in the list?”.` },
    { sel: '[data-tour="col-more"]', title: "Column not in the list?", body: "Open this to search every column of the file by name." },
    cfg.task === "multiclass"
      ? { sel: '[data-tour="groups-classes"]', title: "Order the classes", body: "Drag the rows, most severe first and the control or mildest class last (or focus a row and press Alt + ↑ / ↓). This order is kept in every table and plot. Each row shows its number of samples." }
      : { sel: '[data-tour="groups-classes"]', title: "Positive and reference class", body: "Drag the rows (or Alt + ↑ / ↓). The top row is the positive class, the outcome you want to detect. The bottom row is the reference. Sensitivity, PPV and the ROC curve are all about the positive class." },
    { sel: '[data-tour="continue"]', title: "Checked before you continue", body: cfg.task === "multiclass"
      ? "Continue stays blocked, with a message, if the column has only two classes (that is binary data: choose Two-class on the Mode step), or a class with a single sample."
      : "Continue stays blocked, with a message, if the column does not have exactly two classes (for three or more choose Multi-class on the Mode step), or a class has a single sample." },
  ]),
  check: (cfg) => [
    { sel: '[data-tour="check-panel"]', title: "Panel run", body: "Only the panel features are shown, checked and used. The other features of the new cohort are ignored." },
    { sel: '[data-tour="check-quality"]', title: "Data quality check", body: `Sample and feature counts, ${cfg.task === "survival" ? "events and censored patients" : "how many columns could be a class column"}, and the number of missing values, with the most affected columns listed.` },
    ...(cfg.task === "survival" ? [
      { sel: '[data-tour="check-qc"]', action: clickTab("check-qc", "km"), title: "Overall Kaplan-Meier", body: "Survival of the whole cohort with its 95% band. Check follow-up is long enough to see events." },
      { sel: '[data-tour="check-qc"]', action: clickTab("check-qc", "followup"), title: "Cohort overview", body: "Events, censoring, median follow-up and survival, and the number still at risk over time. Heavy early censoring weakens any survival model." },
    ] : [
      { sel: '[data-tour="check-qc"]', action: clickTab("check-qc", "balance"), title: "Class imbalance", body: "Samples per class. A small class gives unstable metrics, and balanced accuracy and AUPRC account for it." },
    ]),
    { sel: '[data-tour="check-qc"]', action: clickTab("check-qc", "pca"), title: "PCA", body: `Samples on the first two principal components, colored by ${cfg.task === "survival" ? "event status" : "class"}. Look for outliers and batch effects.` },
    { sel: '[data-tour="check-qc"]', action: clickTab("check-qc", "dist"), title: "Distribution", body: "One density curve per sample. Curves that overlap mean the samples are normalized alike." },
    { sel: '[data-tour="check-qc"]', action: clickTab("check-qc", "box"), title: "Boxplot", body: "One box per sample. Aligned medians and boxes mean the samples are on a comparable scale." },
    { sel: '[data-tour="check-missing"]', title: "Missing values", body: "How empty cells are handled: k-nearest-neighbor imputation (recommended), the column median, dropping the affected features or samples, or leaving them (only some models accept gaps). Imputation is fitted inside each training part, so nothing leaks from the test part." },
    { sel: '[data-tour="check-chips"]', title: "Scaling by column type", body: "Predictors are centered and scaled by default. A blue chip means that whole group (continuous, binary, categorical) is scaled. Click it to leave the group unscaled, and click again to scale it." },
    { sel: '[data-tour="cols-search"]', title: "Find a column", body: "Type to filter the column list by name." },
    { sel: '[data-tour="cols-id"]', title: "Sample ID", body: "If the wrong column was taken as the sample ID, drag this ID handle onto the right column. The old ID column becomes a predictor." },
    { sel: '[data-tour="cols-list"]', title: "Columns used", body: "Set-aside columns (ID, the target, text) are listed first and locked or confirmed before use. For each predictor, the tick decides whether it is used and the Scale switch whether it is centered and scaled." },
  ],
  mode: (cfg) => [
    { sel: nth("mode-cards", 1), title: "Single model", body: "Train and evaluate one algorithm. The quickest way to see how well your features predict." },
    { sel: nth("mode-cards", 2), title: "Compare algorithms", body: "Train two or more algorithms on exactly the same splits and seeds. Results add a model switcher and the consensus features the models agree on." },
    { sel: nth("mode-cards", 3), title: "Compare feature sets", body: `Train the same algorithm(s) on two feature sets you define and test which predicts better, with a paired Wilcoxon test on the ${TASK_METRIC[cfg.task] || "AUC"} across seeds. It needs several seeds, so repeats default to 6.` },
    { sel: nth("mode-cards", 4), title: "Optimal panel search", body: "Searches up to 50 candidate features for the smallest panel that predicts almost as well as all of them. A held-out test set is kept aside to check the panel at the end. Testing it on an independent cohort is still recommended." },
    { sel: '[data-tour="continue"]', title: "Continue", body: "The next steps adapt to the analysis you chose." },
  ],
  features: () => [
    { sel: '[data-tour="panel-features"]', title: "Panel features", body: "In a panel run the panel features are ticked for you. A note lists any that are missing from the new cohort." },
    { sel: '[data-tour="feat-presets"]', title: "Feature groups", body: "Click a chip to add that whole group (all features, the omics measurements, or clinical columns) to the selection. Click it again to remove it." },
    { sel: '[data-tour="fl-search"]', title: "Search features", body: "Type part of a name to filter the list." },
    { sel: '[data-tour="fl-selonly"]', title: "Selected only", body: "Show only the features currently ticked, to review the selection." },
    { sel: '[data-tour="feat-list"]', title: "Tick features", body: "Tick or untick single features. The ID and target columns are pinned at the top and never used as predictors." },
    { sel: '[data-tour="fl-bulk"]', title: "Select or clear what is shown", body: "Adds or removes every feature the search currently shows, e.g. search a gene family and select them all at once." },
    { sel: '[data-tour="feat-count"]', title: "Your selection", body: "How many features will be used. Continue needs at least one." },
  ],
  models: (cfg) => {
    const surv = cfg.task === "survival";
    const multi = cfg.mode !== "single";
    return [
      { sel: '[data-tour="models-cards"]', title: multi ? "Tick the algorithms to compare" : "Choose one algorithm", body: multi
        ? "Click cards to add or remove algorithms. All of them run on the same splits and seeds, so the comparison is fair."
        : `Click a card to pick the algorithm. ${surv ? "Ridge-penalized Cox is a solid default." : "Random Forest is a solid default. Logistic Regression and PLS-DA are simple, interpretable baselines."}` },
      { sel: '[data-tour="models-more"]', title: "More algorithms", body: "Reveals XGBoost, LightGBM, CatBoost, a neural network and elastic net. They are slower in the browser, so start with a basic model." },
      { sel: '[data-tour="models-count"]', title: "Selected models", body: "How many algorithms will run. Each one adds to the run time." },
      { sel: '[data-tour="continue"]', title: "Continue", body: multi ? "Comparing algorithms needs at least two, and Continue is blocked with a message until then." : "Hyperparameters are tuned automatically. You can change how on the Validation step." },
    ];
  },
  explain: (cfg) => [
    { sel: nth("shap-choice", 1), title: "SHAP", body: cfg.task === "multiclass"
      ? "How much each feature moves the prediction of each class, as mean |SHAP| stacked by class."
      : cfg.task === "survival" ? "How much each feature raises or lowers each patient's predicted risk, shown as a beeswarm." : "How much each feature pushes each sample's prediction toward the positive class, shown as a beeswarm." },
    { sel: nth("shap-choice", 2), title: "LIME", body: `Explains individual held-out samples: for each class the correctly predicted one the model is most confident about, plus the most ambiguous sample${cfg.task === "multiclass" ? " (smallest gap between its two top classes)" : " (closest to the 0.5 threshold)"}. It shows which feature conditions supported or went against the explained class.` },
    { sel: '[data-tour="explain-scope"]', title: "Which features to explain", body: "All features (default) explains every predictor. Limit explains only the top features by importance, which is much faster with many features." },
    { sel: '[data-tour="explain-topn"]', title: "How many top features", body: "Type the number of top features to explain. It cannot exceed the number of features you selected." },
  ],
  validation: (cfg) => (cfg.mode === "panel" ? [
    { sel: '[data-tour="panel-holdout"]', title: "Discovery and held-out samples", body: "A held-out test set is always kept aside. The search and the choice of the panel use the discovery samples only. The held-out samples are used once, at the end, to test the recommended panel against all candidates." },
    { sel: nth("val-preset", 1), title: "Panel scoring CV", body: "Cross-validation on the discovery samples that scores every candidate panel during the search. 5-fold is a good default. LOOCV leaves one sample out at a time and is slow on large datasets." },
    { sel: nth("val-preset", 2), title: "Random seed", body: "Sets the held-out split, the folds and the search. The same seed gives the same panel, and another seed may pick a different one, which shows how stable the panel is." },
    { sel: '[data-tour="panel-search-settings"]', title: "Search settings (optional)", body: "The NSGA2-CHS genetic search: how many panels are tried per generation and for how many generations, and the largest panel size. The preset suits most studies, and larger searches are slower." },
  ] : [
    { sel: nth("val-preset", 1), title: "Outer splits", body: "How many times the data are split into a training and a test part (stratified, with the ratio below). Every score is measured on test samples the model never saw while training or tuning." },
    { sel: nth("val-preset", 2), title: "Inner CV (tuning)", body: "Cross-validation inside each training part to choose hyperparameters, so tuning never sees the test part (nested). LOOCV leaves one sample out at a time, and None turns tuning off." },
    { sel: '[data-tour="inner-none"]', title: "No tuning", body: "With no inner loop the models keep fixed settings. Pick an inner CV option to tune again." },
    { sel: nth("val-runs", 1), title: "Training ratio", body: "The share of samples used to train in each split, and the rest is the test part." },
    { sel: nth("val-runs", 2), title: "Repeats (seeds)", body: `Each seed redoes everything with new random splits, and the results show the spread across seeds.${cfg.mode === "compare_sets" ? " The paired Wilcoxon test needs several (6 or more)." : ""}` },
    { sel: '[data-tour="val-classsplit"]', title: "Classes in train and test", body: "How many samples of each class land in training and test at this ratio. A rare class can nearly vanish from the test part, making its metrics unreliable." },
    { sel: '[data-tour="val-advanced"]', title: "Advanced tuning (optional)", body: "Choose the search method (grid, random or Bayesian), its budget and breadth, and tick exactly which hyperparameters each model tunes." },
  ]),
  review: () => [
    { sel: '[data-tour="review-data"]', title: "Data", body: "Dataset, size, target and preprocessing. Check the classes or events are the ones you meant." },
    { sel: '[data-tour="review-analysis"]', title: "Analysis", body: "Prediction mode, analysis type, features, models and explanations." },
    { sel: '[data-tour="review-validation"]', title: "Validation", body: "Splits, tuning and repeats. More of each is steadier but slower." },
    { sel: '[data-tour="stepnav"]', title: "Change anything", body: "Click a step to go back and edit it. Your later choices are kept unless the change affects them." },
    { sel: '[data-tour="continue"]', title: "Run analysis", body: "Starts the run in your browser. You can browse the steps while it runs. Changing a step and pressing Continue asks before cancelling the run." },
  ],
  computing: () => [
    { sel: '[data-tour="run-progress"]', title: "Progress", body: "Which step of the run is active, the share done and the estimated time left. The estimate settles after the first few seconds." },
    { sel: '[data-tour="run-current"]', title: "Current step", body: "What the run is doing now, with its detail, e.g. how many seed runs are done and how many threads are in use." },
    { sel: '[data-tour="run-steps"]', title: "Step tracker", body: "Every step of the run in order. Under Training are the seed runs. Under a running seed are its outer splits, each on its own thread, with its current phase. The list follows the current step, so scroll it to see finished ones." },
    ...COMPUTE_STEPS,
    { sel: '[data-tour="stepnav"]', title: "Browse while it runs", body: "The run keeps going if you open other steps. A bar on every page shows its progress and brings you back here. Results opens by itself when the run finishes." },
    { sel: '[data-tour="run-cancel"]', title: "Cancel", body: "Stops the run and returns to Review. Nothing is kept from a canceled run." },
  ],

};

// Tutorial for the features step when comparing two feature sets.
const FEATURE_SETS_TOUR = [
  { sel: '[data-tour="featset-a"]', title: "Two feature sets", body: "Build set A here and set B on the right. The app tests which one predicts better. Start with set A." },
  { sel: '[data-tour="setA-name"]', title: "Name set A", body: "A short, clear name (e.g. \"Clinical only\"). It labels this set in every plot and table." },
  { sel: '[data-tour="setA-presets"]', title: "Groups for set A", body: "Click a chip to add a whole group (all features, the omics measurements, or clinical columns). Click again to remove it." },
  { sel: '[data-tour="setA-list"] [data-tour="fl-search"]', title: "Search", body: "Filter set A's list by name." },
  { sel: '[data-tour="setA-list"]', title: "Tick features for set A", body: "Tick or untick single features. Select shown / Clear shown at the bottom act on everything the search shows." },
  { sel: '[data-tour="featset-b"]', title: "Now set B", body: "The same controls for the alternative set. A common question is whether adding the omics features to the clinical ones improves prediction." },
  { sel: '[data-tour="continue"]', title: "Continue", body: "Each set needs at least one feature, and the two sets must differ. Otherwise, Continue is blocked with a message." },
];
// Picks the tutorial steps for the current view.
// While a run is going or has just finished, the tour opens on the run banner.
function tourFor(view, cfg) {
  const steps = view === "features" && cfg.mode === "compare_sets" ? FEATURE_SETS_TOUR : PAGE_TOURS[view] ? PAGE_TOURS[view](cfg) : SHELL_STEPS;
  return view === "computing" ? steps : [RUN_BANNER_STEP, ...steps];
}

// ---- Default configuration ----

// Default algorithm per prediction task.
const DEFAULT_MODELS = { binary: ["RF"], multiclass: ["RF"], survival: ["COXPH"] };
// Output each model's SHAP values explain, by task (as in the pipeline's SHAP explainers).
const SHAP_UNIT = {
  binary: { RF: "probability", MLP: "probability", XGB: "log-odds", LGBM: "log-odds", CATB: "log-odds", LOGIT: "log-odds", ENET: "log-odds", SVM: "decision score", PLSDA: "discriminant score" },
  multiclass: { RF: "probability", MLP: "probability", SVM: "probability", XGB: "raw margin", LGBM: "raw margin", CATB: "raw margin", LOGIT: "softmax score", ENET: "softmax score", PLSDA: "discriminant score" },
  survival: { COXPH: "log relative hazard", COXNET: "log relative hazard", RSF: "risk score", GBS: "risk score" },
};
const shapUnit = (task, id) => SHAP_UNIT[task]?.[String(id).split("@")[0]] || "model output";
// Multiclass outputs whose class values sum to zero for each feature (a push toward one class is a push away from the others).
const SHAP_SUMS_TO_ZERO = new Set(["probability", "discriminant score"]);

const defaultLabelCol = (task) => BUILTIN_EXAMPLES.find((e) => e.task === task)?.labelCol || "";
// Default target settings (class column, survival columns) for a task.
const defaultTargetForTask = (task) => ({
  labelCol: defaultLabelCol(task),
  timeCol: "OS_time", eventCol: "OS_event", eventValue: "1", timeUnit: "days",
  pos: null, neg: null, classOrder: [],
});
const defaultPreprocessing = () => ({ na_action: "impute_knn", noncont: NONCONT_DEFAULT });
const defaultAnalysisMode = (task) => ({ mode: "single", models: DEFAULT_MODELS[task] || ["RF"] });
const defaultFeatures = () => ({
  featureMode: "all", selectedFeatures: FEATURES_ALL,
  setALabel: "Set A", setA: LIPID_FEATURES,
  setBLabel: "Set B", setB: FEATURES_ALL,
});
// Default SHAP/LIME and consensus settings.
const defaultExplanations = () => ({ shap: true, lime: false, explainAll: true, topK: 12, consensusMinModels: 2 });
const defaultValidation = (mode = "single") => ({
  split: 0.7, kouter: 5, kinner: 5, nRepeats: mode === "compare_sets" ? 6 : 1,
  tuneMethod: "random", tuneBudget: 10, tuneSpace: "default", tuneParams: {},
});
// Resets every setting that depends on `step` to its default, keeping earlier choices.
const resetDownstreamAfter = (step, cfg) => {
  const task = cfg.task || "binary";
  const mode = cfg.mode || "single";
  const reset = {
    task: {
      datasetId: null, datasetName: null,
      ...defaultTargetForTask(task),
      ...defaultPreprocessing(),
      ...defaultAnalysisMode(task),
      ...defaultFeatures(),
      ...defaultExplanations(task),
      ...defaultValidation("single"),
    },
    data: {
      ...defaultPreprocessing(),
      ...defaultAnalysisMode(task),
      ...defaultFeatures(),
      ...defaultExplanations(task),
      ...defaultValidation("single"),
    },
    groups: {
      ...defaultPreprocessing(),
      ...defaultAnalysisMode(task),
      ...defaultFeatures(),
      ...defaultExplanations(task),
      ...defaultValidation("single"),
    },
    check: {
      ...defaultAnalysisMode(task),
      ...defaultFeatures(),
      ...defaultExplanations(task),
      ...defaultValidation("single"),
    },
    mode: {
      ...defaultFeatures(),
      models: mode === "single" ? (cfg.models || DEFAULT_MODELS[task]).slice(0, 1) : DEFAULT_MODELS[task],
      ...defaultExplanations(task),
      ...defaultValidation(mode),
    },
    features: {
      models: DEFAULT_MODELS[task],
      ...defaultExplanations(task),
      ...defaultValidation(mode),
    },
    models: {
      ...defaultExplanations(task),
      ...defaultValidation(mode),
    },
    explain: {
      ...defaultValidation(mode),
    },
  }[step];
  if (!reset) return cfg;
  const keep = cfg.panelCohort && "selectedFeatures" in reset && step !== "task"
    ? { selectedFeatures: cfg.panelCohort.features.filter((f) => FEATURES_ALL.includes(f)) } : {};
  return { ...cfg, ...reset, ...keep };
};

// Initial configuration of a new analysis.
const DEFAULT_CFG = {
  task: "binary",
  datasetId: null, datasetName: null, labelCol: defaultLabelCol("binary"), na_action: "impute_knn",
  timeCol: "OS_time", eventCol: "OS_event", eventValue: "1", timeUnit: "days",
  noncont: NONCONT_DEFAULT,
  pos: null, neg: null, classOrder: [], mode: "single",
  featureMode: "all", selectedFeatures: FEATURES_ALL,
  setALabel: "Set A", setA: LIPID_FEATURES,
  setBLabel: "Set B", setB: FEATURES_ALL,
  models: ["RF"], shap: true, lime: false, explainAll: true, topK: 12, consensusMinModels: 2,
  split: 0.7, kouter: 5, kinner: 5, nRepeats: 1,
  tuneMethod: "random", tuneBudget: 10, tuneSpace: "default", tuneParams: {},
};

// ---- App shell ----

// Main page: holds the configuration, step navigation and analysis run, and renders the current step.
export default function Page() {
  const [view, setView] = useState("welcome");
  const [cfg, setCfg] = useState(DEFAULT_CFG);

  const [committed, setCommitted] = useState(DEFAULT_CFG);
  const [maxIdx, setMaxIdx] = useState(0);
  const [transitionDir, setTransitionDir] = useState("forward");
  const [navOpen, setNavOpen] = useState(true);
  const [tourOpen, setTourOpen] = useState(false);
  const [dark, setDark] = useState(false);

  const [impCutoff, setImpCutoff] = useState({ mode: "pct", pct: DEFAULT_IMPORTANCE_TOP_PCT, n: null });
  const [viewSync, setViewSync] = useState({});
  const viewSyncCtx = useMemo(() => ({ view: viewSync, setView: setViewSync }), [viewSync]);
  const set = (patch) => setCfg((c) => ({ ...c, ...patch }));

  const cfgRef = useRef(cfg);
  cfgRef.current = cfg;

  useEffect(() => {
    try { const t = localStorage.getItem("eom-theme"); if (t === "dark") setDark(true); } catch { }
  }, []);
  useEffect(() => {
    if (typeof document === "undefined") return;
    document.documentElement.dataset.theme = dark ? "dark" : "light";
    try { localStorage.setItem("eom-theme", dark ? "dark" : "light"); } catch { }
  }, [dark]);

  useEffect(() => {
    const onKey = (e) => {
      if (e.key !== "Enter" || e.metaKey || e.ctrlKey || e.altKey) return;
      const t = e.target;
      if (t && (["INPUT", "TEXTAREA", "SELECT", "BUTTON", "A"].includes(t.tagName) || t.isContentEditable)) return;
      const btn = document.querySelector('[data-tour="continue"]:not(:disabled)');
      if (btn) { e.preventDefault(); btn.click(); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const scrollTop = () => { if (typeof document !== "undefined") document.getElementById("app-scroll")?.scrollTo({ top: 0, behavior: "smooth" }); };
  const idxOf = (v) => STEPS.findIndex((s) => s.id === v);

  const forward = (nextView, patch = {}) => {
    const cur = Object.keys(patch).length ? { ...cfg, ...patch } : cfg;
    if (view === "groups" && cur.panelCohort && cur.datasetId === "__upload__") {
      const ds = getDataset("__upload__");
      if (ds) {
        const t = keepPanelColumns({ columns: ds.columns, records: ds.records, report: ds.report }, ds.info, cur.panelCohort.features,
          [cur.timeCol, cur.eventCol, cur.labelCol, ...(Array.isArray(cur.idCols) ? cur.idCols : [])]);
        if (t.columns.length < ds.columns.length) registerDataset({ id: "__upload__", name: ds.name, ...t });
      }
    }
    syncDataset(Object.keys(patch).length ? { ...cfg, ...patch } : cfg);
    const nextCfg = sanitizeCfg(Object.keys(patch).length ? { ...cfg, ...patch } : cfg);
    const i = idxOf(view);
    const changed = JSON.stringify(nextCfg) !== JSON.stringify(committed);
    const committedNext = changed && i >= 0 && i < maxIdx ? resetDownstreamAfter(view, nextCfg) : nextCfg;
    setCfg(committedNext);
    setCommitted(committedNext);
    setMaxIdx((m) => (changed && i >= 0 && i < m) ? idxOf(nextView) : Math.max(m, idxOf(nextView)));
    setTransitionDir("forward");
    setView(nextView);
    scrollTop();
  };

  const goBack = () => {
    setCfg(committed);
    const i = idxOf(view);
    setTransitionDir("back");
    if (i <= 0) { setView("welcome"); scrollTop(); return; }
    setView(STEPS[i - 1].id);
    scrollTop();
  };
  const jumpTo = (targetView) => {
    const t = idxOf(targetView);
    if (t < 0 || t > maxIdx) return;
    setCfg(committed);
    setTransitionDir(t >= stepIndex ? "forward" : "back");
    setView(targetView);
    scrollTop();
  };
  const reopen = (patch, target = "features") => {
    if (run?.status === "running") cancelAnalysis();
    setRun(null); setViewSync({});
    const next = sanitizeCfg({ ...committed, ...patch });
    setCfg(next); setCommitted(next); setMaxIdx(idxOf(target)); setTransitionDir("back"); setView(target); scrollTop();
  };
  const showLanding = () => { if (run?.status === "running") cancelAnalysis(); setRun(null); setViewSync({}); setCfg(DEFAULT_CFG); setCommitted(DEFAULT_CFG); setMaxIdx(0); setTransitionDir("back"); setView("welcome"); scrollTop(); };
  const restart = () => { if (run?.status === "running") cancelAnalysis(); setRun(null); setViewSync({}); setCfg(DEFAULT_CFG); setCommitted(DEFAULT_CFG); setMaxIdx(0); setTransitionDir("back"); setView("task"); scrollTop(); };

  const [run, setRun] = useState(null);
  const running = run?.status === "running";
  // Asks before the tab is closed or reloaded once there is work to lose: a loaded dataset, a running analysis or results.
  useEffect(() => {
    if (!cfg.datasetName && !run) return undefined;
    const warn = (e) => { e.preventDefault(); e.returnValue = ""; };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [cfg.datasetName, run]);
  // A link with ?start (the README's Run analysis button) skips the landing page and opens the first step.
  useEffect(() => {
    const url = new URL(window.location.href);
    if (!url.searchParams.has("start")) return;
    url.searchParams.delete("start");
    window.history.replaceState(null, "", url.pathname + url.search + url.hash);
    forward("task");
  }, []);
  const [chatOpen, setChatOpen] = useState(false);
  const closeChat = useCallback(() => setChatOpen(false), []);
  useEffect(() => {
    if (view !== "computing") return;
    const key = JSON.stringify(committed);
    if (run && run.key === key && run.status !== "error") return;
    if (!isSupported()) { setRun({ key, status: "error", error: "This browser cannot run the analysis (Web Workers and WebAssembly are required)." }); return; }
    runProgStore.set(null);
    setViewSync({});
    setRun({ key, status: "running" });
    runAnalysis(committed, (p) => runProgStore.set(p))
      .then(() => setRun((r) => (r?.key === key ? { ...r, status: "done" } : r)))
      .catch((err) => {
        if (err?.message === "cancelled") return;
        cancelAnalysis();
        setRun((r) => (r?.key === key ? { ...r, status: "error", error: err?.message || String(err) } : r));
      });
  }, [view, committed]);
  const openResults = () => {
    setCfg(committed);
    setMaxIdx((m) => Math.max(m, idxOf("results")));
    setTransitionDir("forward");
    setView("results");
    scrollTop();
  };

  const finished = (run?.status === "done" || run?.status === "seen") && run.key === JSON.stringify(committed);
  useEffect(() => { if (finished && view === "computing") openResults(); }, [finished, view]);
  useEffect(() => { if (run?.status === "done" && view === "results") setRun((r) => ({ ...r, status: "seen" })); }, [run?.status, view]);
  const backToRun = () => { setCfg(committed); setTransitionDir("forward"); setView("computing"); scrollTop(); };
  const stopRun = () => { cancelAnalysis(); setRun(null); runProgStore.set(null); };
  const cancelRun = () => { stopRun(); jumpTo("review"); };

  syncDataset(cfg);
  const ex = exampleFor(cfg);
  const stepIndex = idxOf(view);
  const modePatch = () => (cfg.mode === "compare_sets" && cfg.nRepeats <= 1 ? { nRepeats: 6 } : {});

  if (view === "welcome") return <Splash onStart={() => forward("task")} />;

  const wide = view === "results" || view === "export";
  const onStepJump = (id, i) => {

    if (running && (id === "results" || id === "export")) { if (view !== "computing") backToRun(); return; }
    if (finished && id === "results" && view !== "results") { openResults(); return; }
    if (i === stepIndex) return;
    jumpTo(id);
  };
  const tu = TIME_UNITS.find((u) => u[0] === cfg.timeUnit) || TIME_UNITS[0];
  return (
    <TimeUnitCtx.Provider value={{ label: tu[1], abbr: tu[2] }}>
    <HeldOutCtx.Provider value={cfg.mode === "panel"}>

    <div className="app-shell grid grid-rows-[auto_minmax(0,1fr)] overflow-hidden">
      <Header onRestart={restart} onLanding={showLanding} navOpen={navOpen} onToggleNav={() => setNavOpen((o) => !o)} onTutorial={() => setTourOpen(true)}
        dark={dark} onToggleDark={() => setDark((d) => !d)} />
      <div id="app-scroll" className={`min-h-0 overflow-y-auto overscroll-contain transition-[padding] [container-type:size] ${chatOpen ? "sm:pr-[max(420px,33.333vw)]" : ""}`}>
      <div className="grid min-h-full grid-cols-[auto_minmax(0,1fr)]">
        <SideNav steps={STEPS} current={view === "computing" ? idxOf("results") : stepIndex} reached={running || finished ? Math.max(maxIdx, idxOf("results")) : maxIdx}
          running={running} onJump={onStepJump} open={navOpen} onClose={() => setNavOpen(false)} />
        <main className="min-w-0 px-4 pb-16 pt-6">
          {view !== "computing" && view !== "results" && (running || (finished && run.status === "done")) && (
            <RunBanner done={run.status === "done"} onOpen={run.status === "done" ? openResults : backToRun} wide={wide} />
          )}
          <RunLockCtx.Provider value={{ running, onBackToRun: backToRun, stopRun }}>
          <ViewSyncCtx.Provider value={viewSyncCtx}>
          <div key={view} className={`page-transition page-${transitionDir} mx-auto w-full ${wide ? "max-w-5xl" : "max-w-3xl"}`}>
            {view === "task" && <StepTask cfg={cfg} set={set} onNext={() => forward("data")} />}
            {view === "data" && <StepData cfg={cfg} set={set} ex={ex} onBack={goBack} onNext={() => forward("groups")} />}
            {view === "groups" && <StepGroups cfg={cfg} set={set} ex={ex} onBack={goBack} onNext={() => forward("check")} />}
            {view === "check" && <StepCheck cfg={cfg} set={set} ex={ex} onBack={goBack} onNext={() => forward("mode")} />}
            {view === "mode" && <StepMode cfg={cfg} set={set} onBack={goBack} onNext={() => forward("features", modePatch())} />}
            {view === "features" && <StepFeatures cfg={cfg} set={set} onBack={goBack} onNext={() => forward("models")} />}
            {view === "models" && <StepModels cfg={cfg} set={set} onBack={goBack} onNext={() => forward("explain")} />}
            {view === "explain" && <StepExplain cfg={cfg} set={set} onBack={goBack} onNext={() => forward("validation")} />}
            {view === "validation" && <StepValidation cfg={cfg} set={set} ex={ex} onBack={goBack} onNext={() => forward("review")} />}
            {view === "review" && <StepReview cfg={cfg} ex={ex} onBack={goBack} onRun={() => forward("computing")} />}
            {view === "computing" && <ComputingView error={run?.status === "error" ? run.error : null} onCancel={cancelRun} onBack={() => { setRun(null); jumpTo("review"); }} />}
            {view === "results" && cfg.mode === "compare_sets" && <ResultsSetComparison cfg={cfg} set={set} ex={ex} onRestart={restart} onEdit={goBack} onExport={() => forward("export")} tourOpen={tourOpen} onCloseTour={() => setTourOpen(false)} />}
            {view === "results" && cfg.task === "multiclass" && cfg.mode !== "compare_sets" && <ResultsMulticlass cfg={cfg} set={set} ex={ex} onReopen={reopen} cutoff={impCutoff} onCutoff={setImpCutoff} onRestart={restart} onEdit={goBack} onExport={() => forward("export")} tourOpen={tourOpen} onCloseTour={() => setTourOpen(false)} />}
            {view === "results" && cfg.task === "survival" && cfg.mode !== "compare_sets" && <ResultsSurvival cfg={cfg} set={set} ex={ex} onReopen={reopen} cutoff={impCutoff} onCutoff={setImpCutoff} onRestart={restart} onEdit={goBack} onExport={() => forward("export")} tourOpen={tourOpen} onCloseTour={() => setTourOpen(false)} />}
            {view === "results" && cfg.task === "binary" && cfg.mode !== "compare_sets" && <Results cfg={cfg} set={set} ex={ex} onReopen={reopen} cutoff={impCutoff} onCutoff={setImpCutoff} onRestart={restart} onEdit={goBack} onExport={() => forward("export")} tourOpen={tourOpen} onCloseTour={() => setTourOpen(false)} />}
            {view === "export" && <ExportPage cfg={cfg} cutoff={impCutoff} onBack={goBack} onRestart={restart} tourOpen={tourOpen} onCloseTour={() => setTourOpen(false)} />}
          </div>
          </ViewSyncCtx.Provider>
          </RunLockCtx.Provider>
        </main>
      </div>
      <Footer />
      </div>

      {view !== "results" && view !== "export" && (
        <Tour steps={tourFor(view, cfg)} open={tourOpen} onClose={() => setTourOpen(false)} />
      )}
      {!chatOpen && <AiLauncher view={`${view}:${navOpen}`} onOpen={() => setChatOpen(true)} />}
      <ChatPanel open={chatOpen} onClose={closeChat} running={running} page={STEPS.find((st) => st.id === view)?.label || view}
        getSources={(local) => chatSources(finished ? committed : cfg, { cutoff: impCutoff, sync: viewSync, hasResults: finished, local })}
        sourcesKey={JSON.stringify([finished, finished ? run?.key : cfg, viewSync, impCutoff])}
        getAppGuide={() => { const c = finished ? committed : cfg, n = c.models?.length || 1; return buildAppGuide(STEPS, tourFor, c, { results: buildResultsTour({ cfg: c, nModels: n, tabs: guideTabs(c, n), setTab: () => {} }), export: exportTourSteps(c, 1) }); }} getInterpretGuide={() => buildInterpretGuide(finished ? committed : cfg, (finished ? committed : cfg).models?.length || 1)} about={buildAboutApp({ version: APP_VERSION })} />
    </div>
    </HeldOutCtx.Provider>
    </TimeUnitCtx.Provider>
  );
}

// ---- Layout components ----

const AI_W = 76, AI_H = 100;
function AiLauncher({ onOpen, view }) {
  const [seen, setSeen] = useState(true);
  const [pos, setPos] = useState(null);
  useEffect(() => { try { setSeen(localStorage.getItem("eom-ai-seen") === "1"); } catch { setSeen(false); } }, []);
  useEffect(() => {
    const place = () => {
      const card = document.querySelector("main .page-transition");
      const scroller = document.getElementById("app-scroll");
      if (!card || !scroller) { setPos(null); return; }
      const c = card.getBoundingClientRect();
      const sc = scroller.getBoundingClientRect();
      const right = sc.left + scroller.clientWidth;
      if (right - c.right < AI_W + 40) { setPos(null); return; }
      setPos({ left: Math.round(right - AI_W - 16), top: Math.round(Math.max(sc.top + 12, c.top + scroller.scrollTop + 16)) });
    };
    place();
    const t = [setTimeout(place, 50), setTimeout(place, 400)];
    const ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver(place) : null;
    const main = document.querySelector("main");
    if (ro && main) ro.observe(main);
    window.addEventListener("resize", place);
    return () => { t.forEach(clearTimeout); ro?.disconnect(); window.removeEventListener("resize", place); };
  }, [view]);
  const open = () => { try { localStorage.setItem("eom-ai-seen", "1"); } catch { } setSeen(true); onOpen(); };
  return (
    <div className={`pointer-events-none fixed z-[60] ${pos ? "" : "right-5 top-[76px]"}`} style={pos ? { left: pos.left, top: pos.top } : undefined}>
      <button onClick={open} data-tour="chat" aria-label="Chat with Omics.AI"
        className="group pointer-events-auto relative block rounded-2xl outline-none transition-transform duration-200 hover:scale-105 focus-visible:ring-4 focus-visible:ring-cyan-300/60">
        {!seen && <span aria-hidden="true" className="absolute right-1 top-1 h-3 w-3 animate-ping rounded-full bg-cyan-400 motion-reduce:animate-none" />}
        {!seen && <span aria-hidden="true" className="absolute right-1 top-1 h-3 w-3 rounded-full bg-cyan-400" />}
        <img src="/omics-ai.png" alt="" width={AI_W} height={AI_H} draggable="false" className="block select-none drop-shadow-[0_8px_16px_rgba(30,64,175,0.28)]" style={{ width: AI_W, height: AI_H }} />
        <span role="tooltip" className={`pointer-events-none absolute whitespace-nowrap rounded-full bg-slate-900 px-3.5 py-1.5 text-sm font-semibold text-white opacity-0 shadow-lg transition duration-200 group-hover:opacity-100 group-focus-visible:opacity-100 ${pos ? "right-0 top-full mt-2 -translate-y-1 group-hover:translate-y-0 group-focus-visible:translate-y-0" : "right-full top-1/2 mr-3 -translate-y-1/2 translate-x-2 group-hover:translate-x-0 group-focus-visible:translate-x-0"}`}>
          Ask Omics.AI about your results
        </span>
      </button>
    </div>
  );
}

// Top bar with logo, resource monitor, theme toggle, tutorial and restart buttons.
function Header({ onRestart, onLanding, navOpen, onToggleNav, onTutorial, dark, onToggleDark }) {
  const [about, setAbout] = useState(false);
  const iconBtn = "inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-sm font-medium text-slate-200 hover:bg-white/10";
  return (
    <header className="relative z-30 border-b border-white/10 backdrop-blur-xl"
      style={{ background: "linear-gradient(100deg, rgba(30,27,75,.97) 0%, rgba(55,48,163,.95) 60%, rgba(67,56,202,.95) 100%)" }}>
      <div className="flex items-center justify-between gap-3 px-4 py-3">
        <div className="flex items-center gap-2.5">
          {onToggleNav && (
            <button onClick={onToggleNav} aria-label={navOpen ? "Hide steps" : "Show steps"} data-tour="menu"
              className="grid h-9 w-9 cursor-pointer place-items-center rounded-lg text-slate-200 transition hover:bg-white/10">
              <Menu size={18} />
            </button>
          )}
          <button onClick={onLanding} data-tour="logo" title="Start over: back to the landing page" aria-label="Start over: back to the landing page"
            className="flex items-center gap-2.5 rounded-lg px-1 py-0.5 transition hover:opacity-90 focus:outline-none focus-visible:ring-2 focus-visible:ring-white/50">
            <span className="grid h-7 w-7 place-items-center">
              <img src="/logo.png" alt="Pharmaco-Omics Lab" className="h-full w-full object-contain" />
            </span>
            <div className="flex items-baseline gap-2.5">
              <span className="font-display text-[17px] font-bold tracking-tight text-white">EasyOmicsMarker</span>
              <span className="hidden border-l border-white/20 pl-2.5 text-[12px] font-medium text-slate-300 sm:inline">
                The bench scientist's engine for omics biomarker discovery and validation
              </span>
            </div>
          </button>
        </div>
        <div className="flex items-center gap-1">
          <ResourceMonitor />
          <button onClick={onToggleDark} data-tour="theme" aria-label={dark ? "Switch to light mode" : "Switch to dark mode"} title={dark ? "Light mode" : "Dark mode"}
            className="grid h-9 w-9 place-items-center rounded-lg text-slate-200 hover:bg-white/10">{dark ? <Sun size={16} /> : <Moon size={16} />}</button>
          <button onClick={() => setAbout(true)} data-tour="about" aria-label="About EasyOmicsMarker" title="About"
            className="grid h-9 w-9 place-items-center rounded-lg text-slate-200 hover:bg-white/10"><Info size={16} /></button>
          {onTutorial && (
            <button onClick={onTutorial} data-tour="tutorial" className={iconBtn}><HelpCircle size={15} /><span className="hidden md:inline">Tutorial</span></button>
          )}
          <button onClick={onRestart} data-tour="restart" className={iconBtn}><RotateCcw size={14} /><span className="hidden md:inline">Restart</span></button>
        </div>
      </div>
      <AboutDialog open={about} onClose={() => setAbout(false)} />
    </header>
  );
}

// Side navigation listing the wizard steps; unreached steps are disabled.
function SideNav({ steps, current, reached = 0, onJump, open, running }) {
  if (!open) return null;
  return (

    <div className="w-52 border-r border-slate-200 bg-white/70">
    <aside data-tour="stepnav" className="step-panel sticky top-0 max-h-[100cqh] overflow-y-auto">
      <nav className="space-y-0.5 p-3">
        <div className="mb-2 px-2 text-[11px] font-bold uppercase tracking-wide text-ink-faint">Steps</div>
        {steps.map((s, i) => {
          const active = i === current;
          const visited = i <= reached;
          const done = i < current && visited;
          return (
            <button key={s.id} onClick={() => onJump(s.id, i)} disabled={!visited}
              title={visited ? undefined : "Complete the earlier steps first"}
              className={`step-pill flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-sm font-medium transition-all duration-200 ${active ? "step-pill-active bg-brand text-white shadow-glow"
                : visited ? "text-brand-700 hover:-translate-y-0.5 hover:bg-brand-50 hover:shadow-sm"
                  : "cursor-not-allowed text-ink-faint/60"}`}>
              <span className={`grid h-5 w-5 shrink-0 place-items-center rounded-full text-[11px] font-semibold ${active ? "bg-white/25 text-white" : done ? "bg-brand text-white" : visited ? "bg-brand-100 text-brand-700" : "bg-slate-200 text-slate-400"}`}>{done ? "✓" : i + 1}</span>
              <span className="truncate">{s.label}</span>
              {running && s.id === "results" && (
                <span className={`ml-auto h-3.5 w-3.5 shrink-0 animate-spin rounded-full border-2 ${active ? "border-white/40 border-t-white" : "border-brand-100 border-t-brand"}`} aria-label="Running" />
              )}
            </button>
          );
        })}
        <p className="mt-3 border-t border-slate-200/70 px-2 pt-3 text-[11px] leading-relaxed text-ink-faint">
          Tip: click a step to go back and review. Changes are saved only when you click <b>Continue</b>, so just looking changes nothing. Changing a choice and continuing resets the steps after it.
        </p>
      </nav>
    </aside>
    </div>
  );
}

// Card wrapping a wizard step with title, Back and Continue buttons and blocking/run warnings.
function StepShell({ icon, step, title, subtitle, children, onBack, onNext, nextLabel = "Continue", nextDisabled, disabledTitle, disabledMessage, nextWarning, run }) {
  const [disabledWarning, setDisabledWarning] = useState(false);
  const [warnOpen, setWarnOpen] = useState(false);
  const [lockWarning, setLockWarning] = useState(false);
  const lock = useContext(RunLockCtx);
  const handleNext = () => {
    if (lock.running) { setLockWarning(true); return; }
    if (nextDisabled) {
      setDisabledWarning(true);
      return;
    }
    if (nextWarning) { setWarnOpen(true); return; }
    onNext?.();
  };
  return (
    <Card className="p-6 sm:p-8">
      <div className="mb-1 flex items-center gap-2 text-xs font-bold uppercase tracking-wide text-brand-700">{icon} <span>{step}</span></div>
      <h2 className="text-2xl font-bold text-ink">{title}</h2>
      {subtitle && <p className="mt-1.5 text-[15px] leading-relaxed text-ink-soft">{subtitle}</p>}
      <div className="mt-6" data-tour="stepbody">{children}</div>
      <div className="mt-8 flex items-center justify-between">
        {onBack ? <Button variant="ghost" onClick={onBack}><ArrowLeft size={16} /> Back</Button> : <span />}
        {run ? (
          <Button variant="accent" size="lg" onClick={handleNext} data-tour="continue" aria-disabled={nextDisabled || undefined}
            className={nextDisabled ? "opacity-60" : undefined}><Play size={16} /> {nextLabel}</Button>
        ) : (
          <Button onClick={handleNext} aria-disabled={nextDisabled || undefined} data-tour="continue"
            className={nextDisabled ? "opacity-70" : undefined}>{nextLabel} <ArrowRight size={16} /></Button>
        )}
      </div>
      <WarningDialog
        open={lockWarning}
        title="An analysis is currently running"
        confirmLabel={run ? "Cancel the run and run again" : "Cancel the run and continue"}
        cancelLabel="Keep the run"
        onConfirm={() => { setLockWarning(false); lock.stopRun?.(); if (nextDisabled) setDisabledWarning(true); else onNext?.(); }}
        onClose={() => setLockWarning(false)}
      >
        {run ? "Starting a new run cancels the analysis in progress." : "Continuing from here cancels the analysis in progress. Your changes are applied, and you can run again from Review."}
      </WarningDialog>
      <WarningDialog
        open={disabledWarning}
        tone="blocking"
        title={disabledTitle || "Complete the required step"}
        cancelLabel="Close"
        onClose={() => setDisabledWarning(false)}
      >
        {disabledMessage || "This step has a required selection that must be completed before continuing."}
      </WarningDialog>
      <WarningDialog
        open={warnOpen && !!nextWarning}
        title={nextWarning?.title}
        confirmLabel="Continue anyway"
        cancelLabel="Back"
        onConfirm={() => { setWarnOpen(false); onNext?.(); }}
        onClose={() => setWarnOpen(false)}
      >
        {nextWarning?.message}
      </WarningDialog>
    </Card>
  );
}

// Modal dialog for warnings and blocking messages.
function WarningDialog({ open, tone = "warning", title, children, confirmLabel, cancelLabel = "Back", onConfirm, onClose }) {
  if (!open || typeof document === "undefined") return null;
  const blocking = tone === "blocking";
  return createPortal(
    <div className="fixed inset-0 z-[80] flex items-center justify-center bg-slate-950/35 p-4 backdrop-blur-sm">
      <div className="w-full max-w-lg rounded-2xl border border-slate-200 bg-white p-5 shadow-2xl">
        <div className="flex items-start gap-3">
          <span className={`mt-0.5 grid h-9 w-9 shrink-0 place-items-center rounded-full ${blocking ? "bg-red-50 text-red-600" : "bg-amber-50 text-amber-600"}`}>
            <AlertTriangle size={18} />
          </span>
          <div className="min-w-0 flex-1">
            <div className="text-base font-bold text-ink">{title}</div>
            <div className="mt-1.5 text-sm leading-relaxed text-ink-soft">{children}</div>
          </div>
          <button onClick={onClose} aria-label="Close warning" className="rounded-lg p-1 text-ink-faint hover:bg-slate-100 hover:text-ink">×</button>
        </div>
        <div className="mt-5 flex flex-wrap justify-end gap-2">
          <Button size="sm" variant={blocking ? "subtle" : "outline"} className="whitespace-nowrap" onClick={onClose}>{cancelLabel}</Button>
          {confirmLabel && <Button size="sm" variant={blocking ? "subtle" : "accent"} className="whitespace-nowrap" onClick={onConfirm}>{confirmLabel}</Button>}
        </div>
      </div>
    </div>,
    document.body
  );
}

// Types out `text` one character at a time (shown at once if reduced motion is preferred).
function TypewriterText({ text, speed = 70 }) {
  const [shown, setShown] = useState(text);
  useEffect(() => {
    const reduce = typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    if (reduce) { setShown(text); return; }
    setShown("");
    let i = 0;
    const t = setInterval(() => {
      i += 1;
      setShown(text.slice(0, i));
      if (i >= text.length) clearInterval(t);
    }, speed);
    return () => clearInterval(t);
  }, [text, speed]);
  return <span className="typewriter-text">{shown}<span className="typewriter-caret" /></span>;
}

// Full-screen landing page with the Run Analysis button.
function Splash({ onStart }) {
  return (
    <div className="fluid-bg fixed inset-0 z-50 flex items-center overflow-hidden px-6 py-10 sm:px-12 lg:px-20">
      <div className="landing-copy relative z-10 w-full max-w-2xl text-left">
        <span className="landing-logo mb-7 flex h-28 w-28 items-center justify-center sm:h-32 sm:w-32">
          <img src="/logo.png" alt="Pharmaco-Omics Lab" className="h-full w-auto object-contain drop-shadow-[0_8px_22px_rgba(0,0,0,0.35)]" />
        </span>
        <h1 className="landing-title min-h-[1.15em] bg-gradient-to-r from-cyan-100 via-sky-300 to-brand-500 bg-clip-text text-5xl font-bold tracking-tight text-transparent drop-shadow-[0_4px_18px_rgba(0,0,0,0.45)] sm:text-6xl"><TypewriterText text="EasyOmicsMarker" /></h1>
        <p className="landing-subtitle mt-5 max-w-xl text-xl leading-relaxed text-white/90 drop-shadow-[0_2px_10px_rgba(0,0,0,0.45)] sm:text-2xl">
          The bench scientist's engine for omics biomarker discovery and validation.
        </p>
        <p className="mt-4 text-xs font-semibold uppercase tracking-[0.18em] text-slate-400">CGU · The Pharmaco-Omics Lab</p>
        <button onClick={onStart}
          className="landing-cta group relative mt-10 inline-flex cursor-pointer items-center gap-2 overflow-hidden rounded-full bg-white px-10 py-4 text-lg font-semibold text-brand-700 shadow-[0_18px_44px_rgba(0,0,0,0.28)] transition-all duration-200 hover:-translate-y-0.5 hover:bg-cyan-50 active:translate-y-0">
          <Rocket size={20} className="transition-transform duration-200 group-hover:-translate-y-0.5 group-hover:rotate-12" /> Run Analysis
        </button>
      </div>
    </div>
  );
}

// Page footer with lab address, contacts and links.
// About dialog: name, version, purpose, developers, affiliation, contact and citation.
function AboutDialog({ open, onClose }) {
  useEffect(() => {
    if (!open) return undefined;
    const onKey = (e) => { if (e.key === "Escape") onClose(); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);
  if (!open || typeof document === "undefined") return null;
  const rows = [
    ["Developed by", "Dat Le (main developer)"],
    ["Principal investigator", "Nguyen Phuoc Long"],
    ["Affiliation", <a key="lab" href="https://pharmacoomics.com/" target="_blank" rel="noopener noreferrer" className="font-medium text-brand-700 hover:underline">CGU - The Pharmaco-Omics Lab</a>],
    ["Contact", <a key="mail" href="mailto:pharmacoomicslab@gmail.com" className="font-medium text-brand-700 hover:underline">pharmacoomicslab@gmail.com</a>],
    ["How to cite", "A publication describing EasyOmicsMarker is in preparation. Until then, cite the app with its name, version and web address."],
    ["More apps", <a key="ev" href="https://easyverse.app" target="_blank" rel="noopener noreferrer" className="font-medium text-brand-700 hover:underline">easyverse.app</a>],
  ];
  return createPortal(
    <div className="fixed inset-0 z-[80] flex items-center justify-center bg-slate-950/35 p-4 backdrop-blur-sm" onClick={onClose}>
      <div role="dialog" aria-modal="true" aria-label="About EasyOmicsMarker" onClick={(e) => e.stopPropagation()}
        className="w-full max-w-md rounded-2xl border border-slate-200 bg-white p-5 shadow-2xl">
        <div className="flex items-start gap-3">
          <img src="/logo.png" alt="" className="h-12 w-12 shrink-0 object-contain" />
          <div className="min-w-0 flex-1">
            <div className="font-display text-lg font-bold text-ink">EasyOmicsMarker</div>
            <div className="text-sm text-ink-faint">Version {APP_VERSION}</div>
          </div>
          <button onClick={onClose} aria-label="Close" className="rounded-lg p-1 text-ink-faint hover:bg-slate-100 hover:text-ink"><X size={16} /></button>
        </div>
        <p className="mt-3 text-sm leading-relaxed text-ink-soft">
          The bench scientist's engine for omics biomarker discovery and validation. It builds, validates and explains machine-learning models of omics data for two-class, multi-class and survival outcomes, entirely in the web browser.
        </p>
        <dl className="mt-4 divide-y divide-slate-100 rounded-xl border border-slate-200 text-sm">
          {rows.map(([k, v]) => (
            <div key={k} className="flex gap-3 px-3 py-2">
              <dt className="w-32 shrink-0 font-semibold text-ink">{k}</dt>
              <dd className="min-w-0 text-ink-soft">{v}</dd>
            </div>
          ))}
        </dl>
        <div className="mt-4 flex justify-end"><Button size="sm" variant="outline" onClick={onClose}>Close</Button></div>
      </div>
    </div>,
    document.body
  );
}

function Footer() {
  return (
    <footer className="flex flex-col items-center gap-10 border-t-2 border-[#5eead4] bg-[#0f1f35] px-6 py-10 text-center text-[#cbd5e1] sm:flex-row sm:justify-center sm:gap-12 sm:text-left">
      <img src="/logo.png" alt="Pharmaco-Omics Lab" className="h-[7.2rem] w-auto object-contain" />
      <div>
        <h4 className="mb-1 text-lg font-bold text-white">
          <a href="https://pharmacoomics.com/" target="_blank" rel="noopener noreferrer"
            className="underline-offset-2 hover:underline">CGU - The Pharmaco-Omics Lab</a>
        </h4>
        <p className="my-1 text-sm">Graduate Institute of Biomedical Sciences, College of Medicine, Chang Gung University, Taoyuan 333, Taiwan</p>
        <p className="my-1 text-sm">Molecular Medicine Research Center, Chang Gung University, Taoyuan 333, Taiwan</p>
        <p className="my-1 text-sm">
          Contact:{" "}
          <a href="mailto:pharmacoomicslab@gmail.com" className="text-[#67e8f9] underline-offset-2 hover:underline">Dat Le</a> (Main developer) or{" "}
          <a href="mailto:pharmacoomicslab@gmail.com" className="text-[#67e8f9] underline-offset-2 hover:underline">Nguyen Phuoc Long</a> (PI)
        </p>
        <p className="my-1 text-sm">
          Explore more of our apps at{" "}
          <a href="https://easyverse.app" target="_blank" rel="noopener noreferrer"
            className="font-semibold text-[#67e8f9] underline-offset-2 hover:underline">easyverse.app →</a>
        </p>
        <p className="mt-3 text-xs text-[#94a3b8]">EasyOmicsMarker v{APP_VERSION}</p>
      </div>
    </footer>
  );
}

// ---- Run progress ----

// Formats a remaining time in seconds as "~m min ss s" style text.
const fmtEta = (s) => {
  if (s == null) return null;
  const t = Math.max(0, Math.round(s));
  const pad = (n) => String(n).padStart(2, "0");
  if (t < 60) return `~${t} s`;
  if (t < 3600) return `~${Math.floor(t / 60)} min ${pad(t % 60)} s`;
  return `~${Math.floor(t / 3600)} h ${pad(Math.floor((t % 3600) / 60))} min`;
};

// Formats a run duration in seconds as "45 s", "3 min 12 s" or "1 h 05 min".
const fmtDuration = (s) => {
  const t = Math.max(1, Math.round(s));
  const pad = (n) => String(n).padStart(2, "0");
  if (t < 60) return `${t} s`;
  if (t < 3600) return `${Math.floor(t / 60)} min ${pad(t % 60)} s`;
  return `${Math.floor(t / 3600)} h ${pad(Math.floor((t % 3600) / 60))} min`;
};

// Smooths the estimated time left so it counts down steadily between progress updates.
function useSmoothEta(prog) {
  const [shown, setShown] = useState(null);
  const ref = useRef(prog);
  ref.current = prog;
  const running = prog?.etaSec != null && (prog?.pct ?? 0) < 100;
  useEffect(() => {
    if (!running) { setShown(null); return; }
    const t = setInterval(() => setShown((cur) => {
      const p = ref.current;
      if (p?.etaSec == null) return cur;
      const raw = Math.max(0, p.etaSec - (performance.now() - (p.etaAt ?? performance.now())) / 1000);
      if (cur == null) return raw;
      const next = Math.max(0, cur - 1);
      return next + (raw - next) * (raw < next ? 0.25 : 0.08);
    }), 1000);
    return () => clearInterval(t);
  }, [running]);
  return running ? (shown ?? prog.etaSec) : null;
}
// Height of a step row and number of rows visible in the step tracker.
const ROW_H = 54;
const ROWS_SHOWN = 7;

// Progress bar plus a scrolling list of run steps that follows the current step.
// Rows nest three levels deep (step, seed run, split); a running seed is scrolled to just
// below the pinned "runs" row so its splits are in view, and a solid line joins the steps
// while dashed lines branch to the seeds and splits.
function StepTracker({ prog, idleTitle = "Starting" }) {
  const eta = useSmoothEta(prog);
  const steps = prog?.steps || [];
  const main = steps.filter((s) => !s.sub);
  const numOf = new Map(main.map((s, i) => [s.key, i + 1]));
  const curMain = main.find((s) => s.state === "active") || main.find((s) => s.state === "pending") || main[main.length - 1];
  const now = curMain;
  const pct = prog?.pct ?? 0;

  let cur = steps.indexOf(curMain);
  if (curMain?.key === "runs" && curMain.state === "active") {
    const open = steps.findIndex((s) => s.sub === 1 && s.state !== "done");
    if (open >= 0) cur = open;
  }
  if (cur < 0) cur = 0;
  const last = Math.max(0, steps.length - ROWS_SHOWN);
  const runsIdx = steps.findIndex((s) => s.key === "runs");
  const pinned = runsIdx >= 0 && steps[runsIdx].state !== "done" && Math.min(cur - 2, last) > runsIdx;
  const seedFocus = steps[cur]?.sub === 1;
  const start = pinned ? Math.max(runsIdx, Math.min(cur - (seedFocus ? 1 : 3), last)) : Math.max(0, Math.min(cur - (seedFocus ? 1 : 2), last));

  const boxRef = useRef(null);
  const autoRef = useRef(false);
  const idleRef = useRef(0);
  const [following, setFollowing] = useState(true);
  useEffect(() => {
    const el = boxRef.current;
    if (!following || !el) return undefined;
    autoRef.current = true;
    el.scrollTo({ top: start * ROW_H, behavior: "smooth" });
    const t = setTimeout(() => { autoRef.current = false; }, 700);
    return () => clearTimeout(t);
  }, [start, following, steps.length]);
  useEffect(() => () => clearTimeout(idleRef.current), []);
  const onUserScroll = () => {
    if (autoRef.current) return;
    setFollowing(false);
    clearTimeout(idleRef.current);
    idleRef.current = setTimeout(() => setFollowing(true), 8000);
  };
  const resume = () => { clearTimeout(idleRef.current); setFollowing(true); };

  const TRUNK_X = 27, SUB_X = 48, SEED_X = 56, SPLIT_X = 72;
  const dash = (on) => (on ? "border-brand/40" : "border-slate-300");
  const row = (s) => {
    const i = steps.indexOf(s);
    const trunkOn = s.sub ? steps[runsIdx]?.state === "done" : s.state === "done";
    const next = steps[i + 1];
    const hasSplits = s.sub === 1 && next?.parent === s.key;
    const lastSplit = s.sub === 2 && next?.parent !== s.parent;
    return (
      <li key={s.key} className={`relative flex items-center gap-3 border-b border-slate-100 ${s.sub === 2 ? "pl-[72px] pr-4" : s.sub ? "pl-12 pr-4" : "px-4"}`} style={{ height: ROW_H }}>
        <span aria-hidden className={`absolute border-l-2 border-solid ${dash(trunkOn)}`}
          style={{ left: TRUNK_X - 1, top: i === 0 ? "50%" : 0, bottom: i === steps.length - 1 ? "50%" : 0 }} />
        {s.sub === 1 && <span aria-hidden className={`absolute top-1/2 border-t-2 border-dashed ${dash(s.state === "done")}`} style={{ left: TRUNK_X, width: SUB_X - TRUNK_X }} />}
        {(hasSplits || s.sub === 2) && <span aria-hidden className={`absolute border-l-2 border-dashed ${dash(false)}`}
          style={{ left: SEED_X - 1, top: hasSplits ? "50%" : 0, bottom: lastSplit ? "50%" : 0 }} />}
        {s.sub === 2 && <span aria-hidden className={`absolute top-1/2 border-t-2 border-dashed ${dash(s.state === "done")}`} style={{ left: SEED_X, width: SPLIT_X - SEED_X }} />}
        {s.sub === 2 ? (
          <span className={`relative grid h-3 w-3 shrink-0 place-items-center rounded-full text-[7px] font-bold ${s.state === "done" ? "bg-brand text-white" : s.state === "active" ? "animate-spin border-2 border-slate-200 border-t-brand bg-white" : "border-2 border-slate-300 bg-white"}`}>
            {s.state === "done" ? "✓" : ""}
          </span>
        ) : s.sub ? (
          <span className={`relative grid h-4 w-4 shrink-0 place-items-center rounded-full text-[9px] font-bold ${s.state === "done" ? "bg-brand text-white" : s.state === "active" ? "animate-spin border-2 border-slate-200 border-t-brand bg-white" : "border-2 border-slate-300 bg-white"}`}>
            {s.state === "done" ? "✓" : ""}
          </span>
        ) : (
          <span className={`relative grid h-[22px] min-w-[22px] shrink-0 place-items-center rounded-full px-1 text-[10px] font-bold ${s.state === "done" ? "bg-brand text-white" : s.state === "active" ? "border-2 border-brand bg-white text-brand" : "bg-slate-100 text-ink-soft"}`}>
            {s.state === "done" ? "✓" : numOf.get(s.key)}
          </span>
        )}
        <span className="min-w-0 flex-1">
          <span className={`block truncate ${s.sub === 2 ? "text-[13px]" : "text-sm"} ${s.state === "active" ? "font-semibold text-brand-700" : s.state === "done" ? "text-ink" : "text-ink-soft"}`}>{s.title}</span>
          <span className="block truncate text-xs text-ink-faint">{s.detail}</span>
        </span>
      </li>
    );
  };
  return (
    <>
        <div className="mx-auto mb-5 h-12 w-12 animate-spin rounded-full border-4 border-slate-200 border-t-brand" />
        <div data-tour="run-progress">
          <div className="mb-2 flex items-center justify-between text-xs font-semibold text-ink-soft">
            <span className="tnum">{main.length ? `Step ${numOf.get(curMain.key)} of ${main.length}` : "Starting…"}</span>
            <span className="tnum">{pct}%{eta != null ? ` · ${fmtEta(Math.round(eta))} left` : ""}</span>
          </div>
          <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-200">
            <div className="h-full rounded-full bg-brand transition-all duration-300" style={{ width: `${Math.max(3, pct)}%` }} />
          </div>
        </div>
        <div data-tour="run-current">
          <div className="mt-6 text-lg font-bold text-ink">{now?.title || idleTitle}</div>
          <p className="mt-1.5 truncate text-sm text-ink-soft">{now?.detail || "Working…"}</p>
        </div>
        <div className="relative mt-6 rounded-xl border border-slate-200 text-left" data-tour="run-steps">
          <div ref={boxRef} onScroll={onUserScroll} onWheel={() => { autoRef.current = false; }} onTouchMove={() => { autoRef.current = false; }}
            className="overflow-y-auto overscroll-contain" style={{ height: ROW_H * Math.min(ROWS_SHOWN, Math.max(1, steps.length)) }}
            aria-label="Run steps (scroll to see finished steps)" tabIndex={0}>
            <ol>{steps.map(row)}</ol>
          </div>

          {pinned && following && <ol className="absolute inset-x-0 top-0 z-10 overflow-hidden rounded-t-xl bg-white shadow-sm">{row(steps[runsIdx])}</ol>}
          {!following && (
            <button type="button" onClick={resume}
              className="absolute bottom-2 right-3 z-10 rounded-full bg-brand px-3 py-1 text-xs font-semibold text-white shadow-lift hover:bg-brand-700">
              ↓ Back to current step
            </button>
          )}
        </div>
    </>
  );
}

// Running view: progress tracker and Cancel button, or the error if the run failed.
function ComputingView({ error, onCancel, onBack }) {
  const prog = useRunProg();
  if (error) {
    return (
      <div className="mx-auto max-w-xl py-10 text-center">
        <Card className="p-10">
          <span className="mx-auto mb-4 grid h-12 w-12 place-items-center rounded-full bg-red-50 text-red-600"><AlertTriangle size={22} /></span>
          <div className="text-lg font-bold text-ink">The analysis stopped</div>
          <p className="mt-2 break-words text-sm text-ink-soft">{error}</p>
          <Button className="mt-6" variant="outline" onClick={onBack}><ArrowLeft size={16} /> Back to review</Button>
        </Card>
      </div>
    );
  }
  return (
    <div className="mx-auto max-w-xl py-6 text-center">
      <Card className="p-8 sm:p-10">
        <StepTracker prog={prog} idleTitle="Starting the analysis" />
        <p className="mt-5 text-xs leading-relaxed text-ink-soft">
          Runs on your computer using its own resources, and no data leaves your device. You can browse other steps while it runs and come back from Results.
        </p>
        <Button className="mt-4" onClick={onCancel} data-tour="run-cancel"><X size={16} /> Cancel</Button>
      </Card>
    </div>
  );
}

// Banner shown on other pages while a run is in progress or has just finished.
function RunBanner({ done, onOpen, wide }) {
  const prog = useRunProg();
  const pct = prog?.pct ?? 0;
  return (
    <div role="status" aria-live="polite" data-tour="run-banner"
      className={`mx-auto mb-4 flex w-full items-center gap-3 rounded-xl border px-4 py-2.5 text-sm ${wide ? "max-w-5xl" : "max-w-3xl"} ${done ? "border-emerald-200 bg-emerald-50 text-emerald-800" : "border-brand-100 bg-brand-50 text-brand-700"}`}>
      {done ? <CheckCircle2 size={16} className="shrink-0" />
        : <span className="h-4 w-4 shrink-0 animate-spin rounded-full border-2 border-brand-100 border-t-brand" aria-hidden />}
      <span className="min-w-0 flex-1">
        {done ? <b>The analysis has finished.</b> : <b>Analysis running · {pct}%</b>}
      </span>
      <Button size="sm" variant={done ? "primary" : "outline"} onClick={onOpen} className="shrink-0">{done ? "View results" : "Back to the run"} <ArrowRight size={14} /></Button>
    </div>
  );
}

// ---- Data step ----

// Formats a byte count as KB or MB.
const fmtMB = (b) => (b < 1048576 ? `${Math.max(1, Math.round(b / 1024))} KB` : `${(b / 1048576).toFixed(b < 10485760 ? 1 : 0)} MB`);
function LoadingNote({ prog }) {
  const text = prog ? `${prog.pct ?? 0}%` : "Loading…";
  return (
    <span className="flex items-center gap-2 text-xs font-medium text-brand-700" role="status" aria-live="polite">
      <span className="h-4 w-4 animate-spin rounded-full border-2 border-slate-200 border-t-brand" aria-hidden />
      <span className="tnum">{text}</span>
    </span>
  );
}
// Data step: upload a file or pick a built-in example dataset.
// Data-step note for a panel or consensus analyzed in a new run: upload a new cohort to test it (exploring
// it on the discovery cohort is optimistic), or, once a new cohort is loaded, how many of its features it has.
function PanelCohortNote({ pc, cfg, loaded }) {
  const what = "panel";
  const n = pc.features.length;
  const list = <span className="font-mono text-xs">{pc.features.join(", ")}</span>;
  if (loaded && !pc.onDiscovery) {
    const found = pc.features.filter((f) => FEATURES_ALL.includes(f));
    const missing = pc.features.filter((f) => !FEATURES_ALL.includes(f));
    if (!found.length) return (
      <div className="mt-3 flex items-start gap-2 rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800" data-tour="panel-cohort" role="alert">
        <AlertTriangle size={16} className="mt-0.5 shrink-0 text-red-600" />
        <div>
          <b>None of the {n} {what} features are in this dataset.</b> The {what} cannot be tested on it. Upload a cohort that measures these features, with the same names: <span className="font-mono text-xs">{list}</span>
        </div>
      </div>
    );
    if (missing.length) return (
      <div className="mt-3 flex items-start gap-2 rounded-xl border border-amber-200 bg-amber-50/70 px-4 py-3 text-sm text-amber-900" data-tour="panel-cohort" role="status">
        <AlertTriangle size={16} className="mt-0.5 shrink-0 text-amber-600" />
        <div>
          <b>New cohort loaded, but {missing.length} of {n} {what} features are missing.</b> Only the {found.length} found are ticked, so this tests a smaller {what}. The other features of the new cohort are ignored.
          <div className="mt-1">Not found: <span className="font-mono text-xs">{missing.join(", ")}</span></div>
        </div>
      </div>
    );
    return (
      <div className="mt-3 flex items-start gap-2 rounded-xl border border-emerald-200 bg-emerald-50/70 px-4 py-3 text-sm text-emerald-900" data-tour="panel-cohort">
        <CheckCircle2 size={16} className="mt-0.5 shrink-0 text-emerald-600" />
        <div><b>New cohort loaded.</b> All {n} {what} features found and ticked. The other features of the new cohort are ignored.</div>
      </div>
    );
  }
  const kind = pc.source === "consensus" ? "consensus panel" : "panel";
  return (
    <>
      <div className="mt-3 flex items-start gap-2 rounded-xl border border-amber-200 bg-amber-50/70 px-4 py-3 text-sm text-amber-900" data-tour="panel-cohort">
        <Info size={16} className="mt-0.5 shrink-0 text-amber-600" />
        <div>
          <b>Upload a new cohort to test this {kind}.</b>{loaded && pc.onDiscovery ? " The loaded data is the discovery cohort, so results on it are optimistic." : ""}
        </div>
      </div>
      <div className="mt-2 rounded-xl border border-slate-200 bg-slate-50/70 px-4 py-3 text-sm text-ink" data-tour="panel-genes">
        <b>{kind.charAt(0).toUpperCase() + kind.slice(1)}: {n} features.</b> The new cohort needs these features, with the same names.
        <div className="mt-1.5 flex flex-wrap gap-1.5">{pc.features.map((f) => <span key={f} className="rounded border border-slate-300 bg-white px-1.5 py-0.5 font-mono text-xs text-ink-soft">{f}</span>)}</div>
      </div>
    </>
  );
}

function StepData({ cfg, set, ex, onBack, onNext }) {
  const [busy, setBusy] = useState(null);
  const [loadProg, setLoadProg] = useState(null);
  const [upName, setUpName] = useState("");
  const [upError, setUpError] = useState(null);
  const [loadError, setLoadError] = useState(null);
  const examples = BUILTIN_EXAMPLES.filter((e) => e.task === cfg.task);

  const pc = cfg.panelCohort;
  const resetFor = (patch) => {
    const next = { ...cfg, ...patch };
    syncDataset(next);
    const keepPanel = pc && patch.datasetId;
    const found = keepPanel ? pc.features.filter((f) => FEATURES_ALL.includes(f)) : [];
    return {
      ...patch,
      pos: null, neg: null, classOrder: [], forceInclude: [], idCols: null,
      noncont: NONCONT_DEFAULT, na_action: "impute_knn",
      mode: "single", featureMode: "all", selectedFeatures: keepPanel ? found : FEATURES_ALL,
      ...(pc ? { panelCohort: { ...pc, onDiscovery: patch.datasetId === pc.discoveryId && patch.datasetName === pc.discoveryName } } : {}),
      setALabel: "Set A", setA: LIPID_FEATURES,
      setBLabel: "Set B", setB: FEATURES_ALL,
      models: keepPanel ? cfg.models.slice(0, 1) : DEFAULT_MODELS[cfg.task],
      shap: true, lime: false, explainAll: true, topK: 12, consensusMinModels: 2,
      split: 0.7, kouter: 5, kinner: 5, nRepeats: 1,
      tuneMethod: "random", tuneBudget: 10, tuneSpace: "default", tuneParams: {},
    };
  };
  const targetDefaults = (dsInfo, hint = {}) => {
    if (cfg.task === "survival") {
      const exTmp = { _ds: dsInfo };
      const sc = survivalColumns(exTmp);
      const timeCol = hint.timeCol || sc.timeSuggested[0] || "";
      const eventCol = hint.eventCol || sc.eventSuggested[0] || "";
      return { labelCol: "", timeCol, eventCol, eventValue: hint.eventValue || sc.levelsOf(eventCol)[0] || "1" };
    }

    const cands = dsInfo.info.labelCandidates;
    const wantK = (n) => (cfg.task === "multiclass" ? n >= 3 : n === 2);
    const pick = hint.labelCol && cands.includes(hint.labelCol) ? hint.labelCol
      : cands.find((c) => !dsInfo.info.numericCols.includes(c) && wantK(dsInfo.info.meta.find((m) => m.col === c)?.nDistinct || 0))
      || cands.find((c) => wantK(dsInfo.info.meta.find((m) => m.col === c)?.nDistinct || 0)) || cands[0] || "";
    return { labelCol: pick, timeCol: "OS_time", eventCol: "OS_event", eventValue: "1" };
  };
  const pickExample = async (e) => {
    setLoadError(null);
    setUpError(null);
    if (cfg.datasetId === e.id) {
      set({ ...resetFor({ datasetId: null, datasetName: null }) });
      return;
    }
    setBusy(e.id);
    setLoadProg(null);
    try {
      const dsInfo = await loadBuiltin(e.id, setLoadProg);
      set({
        ...resetFor({ datasetId: e.id, datasetName: e.name, ...targetDefaults(dsInfo, e), ...(e.timeUnit ? { timeUnit: e.timeUnit } : {}) }),

        ...(e.pos && e.neg ? { pos: e.pos, neg: e.neg } : {}),
      });
    } catch (err) {
      setLoadError(err?.message || String(err));
    } finally {
      setBusy(null);
    }
  };
  const onFile = async (file) => {
    if (!file) return;
    setLoadError(null);
    setUpError(null);
    if (/\.xlsx?$/i.test(file.name)) { setUpError({ name: file.name, message: "Excel files aren’t supported. In Excel use “Save As → CSV (Comma delimited)” and upload the .csv." }); return; }
    const prev = getDataset("__upload__");
    setBusy("__upload__");
    setUpName(file.name);
    setLoadProg(null);
    try {

      const bytes = new Uint8Array(await file.arrayBuffer());
      const fileStep = { title: "Loading data", detail: fmtMB(bytes.byteLength) };
      let t = await readTable(bytes, file.name, { onProgress: setLoadProg, fileStep });

      let info = inferDataset(t.columns, t.records);
      const mixedCols = new Set(t.report.filter((r) => r.code === "non_numeric").flatMap((r) => r.columns || []));
      const survOk = (tb, inf) => { const sc = survivalColumns({ _ds: { info: inf, columns: tb.columns } }); return sc.timeSuggested.length > 0 && sc.eventSuggested.length > 0; };
      const needTurn = cfg.task === "survival" ? !survOk(t, info)
        : !info.labelCandidates.length || info.labelCandidates.every((c) => mixedCols.has(c));
      if (needTurn) {
        const t2 = await readTable(bytes, file.name, { transpose: true, onProgress: setLoadProg, fileStep });
        const info2 = inferDataset(t2.columns, t2.records);
        if (cfg.task === "survival" ? survOk(t2, info2) : info2.labelCandidates.length) { t = t2; info = info2; }
      }
      if (!t.columns.length || t.records.length < 4) throw new Error("The file has too few rows. Put samples in rows and features in columns.");
      if (!info.numericCols.length) throw new Error("No numeric feature columns were found.");
      const dsInfo = registerDataset({ id: "__upload__", name: file.name, ...t });
      const td = targetDefaults(dsInfo);
      set(resetFor({ datasetId: "__upload__", datasetName: file.name, ...td }));
    } catch (err) {

      restoreDataset("__upload__", prev);
      setUpError({ name: file.name, message: err?.message || String(err) });
    } finally {
      setBusy(null);
    }
  };
  const uploaded = !!ex && cfg.datasetId === "__upload__";
  const reading = busy === "__upload__";
  const failed = !reading && !!upError;

  const report = ex ? getDataset(cfg.datasetId)?.report || [] : [];
  const panelNone = !!(ex && pc && !pc.onDiscovery && !pc.features.some((f) => FEATURES_ALL.includes(f)));
  const readNotes = report.length > 0 && (
    <ul className="mt-3 space-y-1 border-t border-emerald-200/70 pt-3 text-left text-xs text-ink-soft" data-tour="read-report">
      {report.map((r, i) => <li key={i} className="flex items-start gap-1.5"><Info size={13} className="mt-px shrink-0 text-amber-600" /> {r.message}</li>)}
    </ul>
  );
  return (
    <StepShell icon={<Database size={14} />} step={`Step ${sNo("data")} · Data`} title="Upload Dataset"
      subtitle="Upload a CSV of your measurements, or start from a built-in example. The app auto-detects your layout and candidate label columns so you can get started right away."
      onBack={onBack} onNext={onNext} nextDisabled={!ex || panelNone}
      nextWarning={pc?.onDiscovery ? { title: "Continue on the discovery cohort?", message: <>
        This panel was chosen on these samples, so results will be optimistic.</> } : null}
      disabledTitle={panelNone ? "Panel features not in this dataset" : "Select a dataset first"}
      disabledMessage={panelNone
        ? "None of the panel features are in this dataset, so the panel cannot be tested on it. Upload a cohort that measures these features, with the same names."
        : "Select an example dataset or upload a valid CSV before continuing. The analysis cannot proceed until a dataset is loaded."}>
      {(() => {
        const task = TASKS.find((t) => t.id === cfg.task);
        return task && (
          <div className="mb-3 flex flex-wrap items-center gap-x-3 gap-y-1.5 text-sm" data-tour="data-mode">
            <span className="text-ink-soft">Prediction mode</span>
            <span className="rounded-full bg-brand px-3 py-1 text-xs font-semibold text-white">{task.name}</span>
            <button type="button" onClick={onBack} className="text-xs font-medium text-brand-700 hover:underline">Change</button>
            <span className="w-full text-xs text-ink-faint">The file needs {task.outcome.charAt(0).toLowerCase() + task.outcome.slice(1)}.</span>
          </div>
        );
      })()}
      <div className="mb-4 flex items-start gap-2 rounded-xl border border-brand-100 bg-brand-50/60 px-4 py-3 text-sm text-brand-800" data-tour="expected-input">
        <Info size={16} className="mt-0.5 shrink-0" />
        <div><b>Expected input.</b> EasyOmicsMarker expects normalized, log-transformed data for preselected biomarker candidates from your exploratory study.</div>
      </div>
      <div data-tour="upload" className={`rounded-xl border-2 px-6 py-8 ${failed
        ? "border-solid border-red-300 bg-red-50/60"
        : uploaded ? "border-solid border-emerald-300 bg-emerald-50/60"
        : "border-dashed border-slate-300 bg-slate-50/60 hover:border-brand/50"}`}>
      <label className="flex cursor-pointer flex-col items-center gap-2 text-center">
        {failed ? <AlertTriangle className="text-red-600" /> : uploaded ? <CheckCircle2 className="text-emerald-600" /> : <Upload className="text-brand" />}
        <div className="font-semibold text-ink">{reading ? `Loading ${upName || "the file"}…` : failed ? `Couldn’t load ${upError.name}` : uploaded ? ex.name : "Upload a CSV file"}</div>
        {failed ? (
          <>
            <div className="max-w-2xl text-sm text-red-700">{upError.message}</div>
            <div className="text-xs text-ink-faint">
              {ex ? <>Still loaded: <span className="font-medium text-ink-soft">{ex.name}</span> ({ex.nSamples} samples × {ex.nFeatures} features) · </> : null}
              Click to choose another file
            </div>
          </>
        ) : uploaded && !reading ? (
          <div className="text-xs text-ink-soft">
            <span className="tnum font-medium text-emerald-700">{ex.nSamples} samples × {ex.nFeatures} features</span>
            <span className="text-ink-faint"> · Click to upload a different file</span>
          </div>
        ) : (
          <div className="text-xs text-ink-faint">{cfg.task === "survival"
            ? "Samples in rows, features in columns, plus a follow-up time and an event column. Your data stays on this device and is not sent to a server."
            : "Samples in rows, features in columns, with one class-label column. Your data stays on this device and is not sent to a server."}</div>
        )}
        <input type="file" accept=".csv,.tsv,.txt,text/csv" className="hidden" onChange={(e) => { onFile(e.target.files?.[0]); e.target.value = ""; }} />
      </label>
      {uploaded && !reading && !failed && readNotes}
      </div>
      {busy && loadProg && (
        <div className="mx-auto mt-4 max-w-xl text-center"><StepTracker prog={loadProg} idleTitle="Reading the file" /></div>
      )}
      {loadError && (
        <div className="mt-3 flex items-start gap-2 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-700">
          <AlertTriangle size={15} className="mt-0.5 shrink-0" /> {loadError}
        </div>
      )}
      {pc && <PanelCohortNote pc={pc} cfg={cfg} loaded={!!ex} />}
      <div className="mt-3 flex items-center justify-between gap-4 rounded-xl border border-slate-200 bg-slate-50/70 px-4 py-3">
        <div className="min-w-0 flex-1 text-sm text-ink-soft">
          <span className="font-semibold text-ink">Not sure about the file format?</span> Download a small sample CSV to see the expected layout{cfg.task === "survival" ? " (time + event columns)" : ""}.
        </div>
        <a href={cfg.task === "survival" ? "/template_survival.csv" : "/template.csv"}
          download={cfg.task === "survival" ? "easyomicsmarker_survival_sample.csv" : "easyomicsmarker_sample_data.csv"} data-tour="sample-data"
          className="inline-flex shrink-0 items-center gap-2 rounded-lg border border-brand bg-white px-3.5 py-2 text-sm font-semibold text-brand-700 shadow-sm hover:bg-brand-50">
          <FileDown size={16} /> Download sample data
        </a>
      </div>
      <div className="mt-5" data-tour="examples">
        <Field label="Or select a built-in example dataset">
          <div className="grid gap-2">
            {examples.map((e) => (
              <div key={e.id}>
                <ChoiceCard selected={cfg.datasetId === e.id} title={e.name}
                  aside={busy === e.id && <LoadingNote prog={loadProg} />}
                  blurb={`${e.nSamples} samples · ${e.nFeatures} features · ${e.summary}`}
                  onClick={() => pickExample(e)} />
                {e.note && <p className="mt-1 px-1 text-xs text-ink-soft">{e.note}</p>}
                {ex && cfg.datasetId === e.id && readNotes && <div className="px-1">{readNotes}</div>}
                {e.ref && (
                  <p className="mt-1 truncate px-1 text-xs text-ink-faint" title={e.ref.text}>
                    Reference: {e.ref.text}{" "}
                    <a href={`https://doi.org/${e.ref.doi}`} target="_blank" rel="noopener noreferrer" className="text-brand-700 hover:underline">doi:{e.ref.doi}</a>
                  </p>
                )}
              </div>
            ))}
          </div>
        </Field>
      </div>
      {ex && !uploaded && (
        <div className="mt-5 flex flex-wrap gap-2" data-tour="data-loaded">
          <StatChip><CheckCircle2 size={13} /> Loaded: {ex.name}</StatChip>
          <StatChip><CheckCircle2 size={13} /> {ex.nSamples} samples × {ex.nFeatures} features</StatChip>
        </div>
      )}
    </StepShell>
  );
}

// ---- Feature selection widgets ----

// Row of toggle chips that add or remove a whole group of features.
function GroupChips({ label, groups, selected, onSet, titleOn, titleOff }) {
  const shown = groups.filter(([, , list]) => list.length > 0);
  if (!shown.length) return null;
  return (
    <div className="mb-2">
      <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label={label}>
        {shown.map(([k, lbl, list]) => {
          const on = list.every((f) => selected.has(f));
          return (
            <button key={k} onClick={() => onSet(list, !on)} aria-pressed={on} title={on ? titleOn?.(lbl) : titleOff?.(lbl)}
              className={`rounded-lg border px-2.5 py-1 text-xs font-medium transition ${on ? "border-brand bg-brand text-white hover:bg-brand-700" : "border-slate-300 text-ink-soft hover:border-brand/40 hover:text-brand-700"}`}>
              {on && <span aria-hidden>✓ </span>}{lbl} ({list.length.toLocaleString("en-US")})
            </button>
          );
        })}
      </div>
    </div>
  );
}

// Feature groups offered as chips: all, omics and clinical.
const featureGroups = () => [["all", "All", FEATURES_ALL], ["omics", OMICS_LABEL, LIPID_FEATURES], ["clinical", "Clinical", CLINICAL_COLS]];
const FEATURE_CHIP_NOTE = "Pick a chip to add that whole group to the selection. Pick it again to remove it. Untick a row to exclude a single feature.";
const featureChipTitle = (add) => (lbl) => `${add ? "Add" : "Remove"} ${lbl === "All" ? "all features" : `all ${lbl === "Clinical" ? "clinical" : lbl} features`}`;

// Describes a feature selection in words (all, omics only, clinical only or custom).
function selectionName(sel) {
  const s = sel instanceof Set ? sel : new Set(sel);
  if (!s.size) return "no features selected";
  const eq = (arr) => arr.length > 0 && arr.length === s.size && arr.every((f) => s.has(f));
  if (eq(FEATURES_ALL)) return "all features";
  if (eq(LIPID_FEATURES)) return `${OMICS_LABEL} only`;
  if (eq(CLINICAL_COLS)) return "clinical only";
  return "custom selection";
}

// Searchable checklist of features with bulk select/clear and pinned non-predictor columns.
function FeatureChecklist({ selected, onToggle, onSetAll, all = FEATURES_ALL, kindMap = FEATURE_KIND, showKinds = false, accent = "#1E40AF", pinned = [], initSelOnly = false }) {
  const [q, setQ] = useState("");
  const [selOnly, setSelOnly] = useState(initSelOnly);
  const isDet = (f) => kindMap[f] && kindMap[f] !== "continuous";
  const shown = all.filter((f) => (!q || f.toLowerCase().includes(q.toLowerCase())) && (!selOnly || selected.has(f)));
  const pinnedShown = selOnly ? [] : pinned.filter((p) => !q || p.name.toLowerCase().includes(q.toLowerCase()));
  return (
    <div className="rounded-xl border border-slate-200 bg-white">
      <div className="flex items-center gap-2 border-b border-slate-100 p-2">
        <span className="relative block flex-1">
          <Search size={13} className="pointer-events-none absolute left-2 top-1/2 -translate-y-1/2 text-ink-faint" />
          <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search features…" data-tour="fl-search"
            className="h-8 w-full rounded-lg border border-slate-300 pl-7 pr-2 text-sm outline-none focus:border-brand" />
        </span>
        <button onClick={() => setSelOnly((s) => !s)} data-tour="fl-selonly"
          className={`shrink-0 rounded-lg border px-2 py-1 text-xs font-medium ${selOnly ? "border-brand bg-brand text-white" : "border-slate-300 text-ink-soft hover:border-brand/40 hover:text-brand-700"}`}>
          Selected only
        </button>
      </div>
      <div className="max-h-64 overflow-y-auto">

        {pinnedShown.map((p) => (
          <div key={p.name} className="flex items-center gap-2 bg-slate-50/70 px-3 py-1 text-sm" title={`${p.name}: not used as a predictor`}>
            <input type="checkbox" checked disabled className="h-3.5 w-3.5 shrink-0" />
            <span className="flex-1 truncate font-mono text-[11px] text-ink-faint" title={p.name}>{p.name}</span>
            <span className="shrink-0 rounded bg-slate-200 px-1.5 py-0.5 text-[10px] font-semibold text-ink-soft">{p.tag}</span>
            <span className="shrink-0 rounded bg-amber-50 px-1.5 py-0.5 text-[10px] font-semibold text-amber-700">not used</span>
          </div>
        ))}
        {shown.map((f) => (
          <label key={f} className="flex cursor-pointer items-center gap-2 px-3 py-1 text-sm hover:bg-slate-50">
            <input type="checkbox" checked={selected.has(f)} onChange={() => onToggle(f)}
              className="h-3.5 w-3.5 shrink-0" style={{ accentColor: accent }} />
            <span className="flex-1 truncate font-mono text-[11px] text-ink" title={f}>{f}</span>
            {showKinds && isDet(f) && <span className="shrink-0 rounded bg-accent-soft px-1.5 py-0.5 text-[10px] font-semibold text-accent">{kindMap[f]}</span>}
          </label>
        ))}
        {!shown.length && !pinnedShown.length && (
          <div className="p-3 text-center text-xs text-ink-faint">
            {selOnly && !q ? "No features selected yet." : <>No feature matches “{q}”. <button onClick={() => { setQ(""); setSelOnly(false); }} className="font-medium text-brand-700 hover:underline">Clear filters</button></>}
          </div>
        )}
      </div>
      <div className="flex items-center justify-between border-t border-slate-100 px-3 py-1.5 text-xs text-ink-faint">
        <span>{selected.size.toLocaleString("en-US")} of {all.length.toLocaleString("en-US")} selected{q ? ` · ${shown.length.toLocaleString("en-US")} shown` : ""}</span>
        <span className="flex gap-3" data-tour="fl-bulk">
          <button onClick={() => onSetAll(shown, true)} className="font-medium text-brand-700 hover:underline">Select shown</button>
          <button onClick={() => onSetAll(shown, false)} className="font-medium text-brand-700 hover:underline">Clear shown</button>
        </span>
      </div>
    </div>
  );
}

// ---- Quality step ----

// QC plot views shown on the Quality step.
const QC_VIEWS = [["pca", "PCA", ScatterChart], ["dist", "Distribution", LineChart], ["box", "Boxplot", BarChartHorizontal]];

function MiniStat({ label, value }) {
  return (
    <div className="rounded-lg border border-slate-200 bg-white px-3 py-2">
      <div className="text-[11px] font-medium uppercase tracking-wide text-ink-faint">{label}</div>
      <div className="tnum text-lg font-bold text-ink">{value}</div>
    </div>
  );
}

// Kaplan-Meier risk table: at risk, events and censored at each time point.
function RiskTable({ rows, abbr = "d" }) {
  const ROWS = [["At risk", "atRisk"], ["Events", "events"], ["Censored", "censored"]];
  return (
    <div className="scroll-x">
      <table className="w-full min-w-[420px] text-sm">
        <thead>
          <tr className="text-ink-faint">
            <th className="px-2 py-1.5 text-left font-semibold">Time</th>
            {rows.map((r) => <th key={r.t} className="tnum px-2 py-1.5 text-right font-medium">{Math.round(r.t)}{abbr}</th>)}
          </tr>
        </thead>
        <tbody className="tnum divide-y divide-slate-100">
          {ROWS.map(([label, key]) => (
            <tr key={key}>
              <td className="px-2 py-1.5 font-medium text-ink">{label}</td>
              {rows.map((r) => <td key={r.t} className="px-2 py-1.5 text-right">{r[key]}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

// How each set-aside column role is described in messages and tags.
const ROLE_TEXT = { outcome: "the outcome", text: "a text column", id: "an ID", endpoint: "a survival endpoint" };
const ROLE_TAG = { outcome: "outcome", text: "text", id: "ID", endpoint: "endpoint" };

// Column list on the Quality step: include or exclude columns, toggle scaling and set the sample ID column.
function ColumnsPanel({ cfg, set, onTarget }) {
  const [q, setQ] = useState("");
  const [ask, setAsk] = useState(null);
  const [askOutcome, setAskOutcome] = useState(null);

  const hlRef = useRef(null);
  const roles = columnRoles(cfg);
  const roleOf = Object.fromEntries(roles.map((r) => [r.name, r]));
  const sel = new Set(cfg.selectedFeatures || FEATURES_ALL);
  const noncont = new Set(cfg.noncont || []);
  const force = new Set(cfg.forceInclude || []);
  const match = (c) => !q || c.toLowerCase().includes(q.toLowerCase());

  const setAside = roles.filter((r) => !r.forced && match(r.name)).sort((a, b) => (b.role === "id") - (a.role === "id"));

  const flagged = (c) => !sel.has(c) || noncont.has(c);
  const predictors = FEATURES_ALL.filter(match).sort((a, b) => flagged(b) - flagged(a));
  const include = (c) => {
    set({ forceInclude: [...force, c], selectedFeatures: [...new Set([...sel, c])] });
    setAsk(null);
  };
  const toggleUse = (c) => {
    if (sel.has(c)) {

      set({ selectedFeatures: [...sel].filter((x) => x !== c), ...(force.has(c) ? { forceInclude: [...force].filter((x) => x !== c) } : {}) });
    } else set({ selectedFeatures: [...sel, c] });
  };
  const toggleScale = (c) => set({ noncont: noncont.has(c) ? [...noncont].filter((x) => x !== c) : [...noncont, c] });

  const canBeId = (c) => !["outcome", "endpoint"].includes(roleOf[c]?.role);
  const unscaledByChips = (kind) => {
    if (FEATURES_ALL.length && FEATURES_ALL.every((f) => noncont.has(f))) return true;
    const group = FEATURES_ALL.filter((f) => FEATURE_KIND[f] === kind);
    if (group.length && group.every((f) => noncont.has(f))) return true;
    if (group.length && !group.some((f) => noncont.has(f))) return false;
    return kind !== "continuous";
  };
  const moveId = (to, from) => {
    const cur = idColumns(cfg);
    const replaced = (from ? [from] : cur).filter((c) => c !== to);
    if (cur.includes(to) && !from) return;
    const selected = [...sel].filter((c) => c !== to);
    const nc = [...noncont].filter((c) => c !== to);
    for (const c of replaced) {
      const kind = columnKind(cfg, c);
      if (!kind) continue;
      selected.push(c);
      if (unscaledByChips(kind)) nc.push(c);
    }
    set({ idCols: [...cur.filter((c) => !replaced.includes(c) && c !== to), to], selectedFeatures: [...new Set(selected)], noncont: [...new Set(nc)],
      forceInclude: [...force].filter((c) => c !== to) });
  };
  const highlight = (el) => {
    if (hlRef.current === el) return;
    hlRef.current?.classList.remove("drop-target");
    el?.classList.add("drop-target");
    hlRef.current = el;
  };

  const listRef = useRef(null);
  const rowAt = (x, y) => {
    const el = document.elementFromPoint(x, y)?.closest?.("[data-col]");
    return el && listRef.current?.contains(el) && el.dataset.drop === "1" ? el : null;
  };
  const startIdDrag = (e, from) => {
    if (e.button !== 0) return;
    e.preventDefault();
    const x0 = e.clientX, y0 = e.clientY;
    let on = false, chip = null, scroll = 0, raf = 0, last = null;
    const tick = () => {
      if (scroll && listRef.current) { listRef.current.scrollTop += scroll; if (last) highlight(rowAt(last.x, last.y)); }
      raf = scroll ? requestAnimationFrame(tick) : 0;
    };
    const move = (ev) => {
      if (!on && Math.hypot(ev.clientX - x0, ev.clientY - y0) < 4) return;
      if (!on) {
        on = true;
        document.body.classList.add("dragging-rows");
        chip = document.createElement("div");
        chip.className = "id-drag-chip";
        chip.textContent = "ID";
        document.body.appendChild(chip);
      }
      last = { x: ev.clientX, y: ev.clientY };
      chip.style.transform = `translate(${ev.clientX + 10}px, ${ev.clientY + 8}px)`;
      highlight(rowAt(ev.clientX, ev.clientY));
      const r = listRef.current?.getBoundingClientRect();
      const inX = r && ev.clientX >= r.left && ev.clientX <= r.right;
      scroll = !inX ? 0 : ev.clientY < r.top + 24 ? -12 : ev.clientY > r.bottom - 24 ? 12 : 0;
      if (scroll && !raf) raf = requestAnimationFrame(tick);
    };
    const end = (commit, ev) => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
      window.removeEventListener("pointercancel", cancel);
      window.removeEventListener("keydown", esc);
      cancelAnimationFrame(raf); scroll = 0;
      document.body.classList.remove("dragging-rows");
      chip?.remove();
      const el = commit && on && ev ? rowAt(ev.clientX, ev.clientY) : null;
      highlight(null);
      if (on) {

        const stop = (ce) => { ce.preventDefault(); ce.stopPropagation(); };
        window.addEventListener("click", stop, { capture: true, once: true });
        setTimeout(() => window.removeEventListener("click", stop, { capture: true }), 0);
      }
      if (el) moveId(el.dataset.col, from);
    };
    const up = (ev) => end(true, ev);
    const cancel = () => end(false);
    const esc = (ev) => { if (ev.key === "Escape") end(false); };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
    window.addEventListener("pointercancel", cancel);
    window.addEventListener("keydown", esc);
  };
  const rowProps = (c) => ({ "data-col": c, "data-drop": canBeId(c) ? "1" : "0" });
  const idTag = (from) => (
    <span onPointerDown={(e) => startIdDrag(e, from)} onClick={(e) => { e.preventDefault(); e.stopPropagation(); }}
      title="Drag onto another column to make it the sample ID" data-tour={from == null ? "cols-id" : undefined}
      className="cursor-grab-blue shrink-0 touch-none select-none rounded bg-slate-700 px-1.5 py-0.5 text-[10px] font-semibold text-white">ID ⠿</span>
  );
  return (
    <div className="rounded-xl border border-slate-200 bg-white">
      <div className="flex items-center gap-2 border-b border-slate-100 p-2">
        <span className="relative block flex-1">
          <Search size={13} className="pointer-events-none absolute left-2 top-1/2 -translate-y-1/2 text-ink-faint" />
          <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search columns…" data-tour="cols-search"
            className="h-8 w-full rounded-lg border border-slate-300 pl-7 pr-2 text-sm outline-none focus:border-brand" />
        </span>

        {idTag(null)}
      </div>
      <div ref={listRef} className="max-h-72 overflow-y-auto" data-tour="cols-list">
        {setAside.map((r) => (
          <label key={r.name} {...rowProps(r.name)}
            className={`flex items-center gap-2 bg-slate-50/70 px-3 py-1 text-sm ${r.locked && r.role !== "outcome" ? "" : "cursor-pointer hover:bg-slate-100"}`}
            title={r.locked ? `${r.name}: ${ROLE_TEXT[r.role]}, never used as a predictor${r.role === "outcome" ? ". Choose another outcome on the Target step" : ""}` : `${r.name}: detected as ${ROLE_TEXT[r.role]}. Tick to use it as a predictor`}>
            <input type="checkbox" checked={false} disabled={r.locked && r.role !== "outcome"} onChange={() => (r.role === "outcome" ? setAskOutcome(r) : setAsk(r))} className="h-3.5 w-3.5 shrink-0" />
            <span className="flex-1 truncate font-mono text-[11px] text-ink-faint">{r.name}</span>
            {r.role === "id" ? idTag(r.name)
              : <span className="shrink-0 rounded bg-slate-200 px-1.5 py-0.5 text-[10px] font-semibold text-ink-soft">{ROLE_TAG[r.role]}</span>}
            <span className="shrink-0 rounded bg-amber-50 px-1.5 py-0.5 text-[10px] font-semibold text-amber-700">not used</span>
          </label>
        ))}
        {predictors.map((c) => {
          const used = sel.has(c);
          const kind = FEATURE_KIND[c];
          return (
            <div key={c} {...rowProps(c)} className="flex items-center gap-2 px-3 py-1 text-sm hover:bg-slate-50">
              <input type="checkbox" checked={used} onChange={() => toggleUse(c)} className="h-3.5 w-3.5 shrink-0 cursor-pointer" style={{ accentColor: "#1E40AF" }} />
              <span className={`flex-1 truncate font-mono text-[11px] ${used ? "text-ink" : "text-ink-faint line-through"}`} title={c}>{c}</span>
              {force.has(c) && <span className="shrink-0 rounded bg-amber-100 px-1.5 py-0.5 text-[10px] font-semibold text-amber-800">{ROLE_TAG[roleOf[c]?.role] || "added"} · added</span>}
              {kind && kind !== "continuous" && <span className="shrink-0 rounded bg-accent-soft px-1.5 py-0.5 text-[10px] font-semibold text-accent">{kind}</span>}
              {used && (
                <button onClick={() => toggleScale(c)} title="Center and scale this predictor within each training fold"
                  className={`shrink-0 rounded px-1.5 py-0.5 text-[10px] font-semibold ${noncont.has(c) ? "bg-slate-100 text-ink-faint" : "bg-brand-50 text-brand-700"}`}>
                  {noncont.has(c) ? "not scaled" : "scaled"}
                </button>
              )}
            </div>
          );
        })}
      </div>
      <div className="border-t border-slate-100 px-3 py-1.5 text-xs text-ink-faint">
        {sel.size.toLocaleString("en-US")} of {FEATURES_ALL.length.toLocaleString("en-US")} predictor columns used · {roles.filter((r) => !r.forced).length} set aside
      </div>
      <WarningDialog open={!!askOutcome} title={`${askOutcome?.name} is the outcome`} confirmLabel="Go to the Target step" cancelLabel="Keep it"
        onConfirm={() => { setAskOutcome(null); onTarget?.(); }} onClose={() => setAskOutcome(null)}>
        {askOutcome && <>The outcome is what the model predicts, so it cannot also be a predictor: the model would simply copy it and every score would be meaningless.
          <div className="mt-2">If <b>{askOutcome.name}</b> is the wrong outcome, choose the right {cfg.task === "survival" ? "time and event columns" : "class column"} on the Target step.</div></>}
      </WarningDialog>
      <WarningDialog open={!!ask} title="Use this column as a predictor?" confirmLabel="Use it" cancelLabel="Keep it out"
        onConfirm={() => include(ask.name)} onClose={() => setAsk(null)}>
        {ask && <><b>{ask.name}</b> was detected as {ROLE_TEXT[ask.role]}. Use it as a predictor anyway?</>}
      </WarningDialog>
    </div>
  );
}

// Quality step: precomputes QC views with a progress tracker, then shows the step body.
function StepCheck(props) {
  const { cfg, ex, onBack } = props;
  const [state, setState] = useState(() => ({ ex: qcReady(ex) ? ex : null, prog: null }));
  useEffect(() => {
    if (state.ex === ex) return undefined;
    let alive = true;
    setState({ ex: null, prog: null });
    precomputeQC(ex, cfg.task, (prog) => { if (alive) setState((s) => ({ ...s, prog })); })
      .catch(() => {})
      .finally(() => { if (alive) setState({ ex, prog: null }); });
    return () => { alive = false; };
  }, [ex, cfg.task]);
  if (state.ex === ex) return <StepCheckBody {...props} />;
  return (
    <StepShell icon={<Sliders size={14} />} step={`Step ${sNo("check")} · Quality Control & Preprocessing`} title="Checking data quality"
      subtitle="Preparing the quality-control views (PCA, per-sample distributions and boxplots). Large datasets take a few seconds."
      onBack={onBack} onNext={() => {}} nextDisabled disabledMessage="Wait for the quality checks to finish.">
      <div className="mx-auto max-w-xl text-center">
        <StepTracker prog={state.prog} idleTitle="Starting the checks" />
      </div>
    </StepShell>
  );
}

// Quality step body: data checks, missing-value handling, column scaling and QC plots.
function StepCheckBody({ cfg, set, ex, onBack, onNext }) {
  const q = ex?.dataCheck || { nMissing: 0, pctMissing: 0, worst: [], nonNumeric: [], constant: [] };
  const clean = q.nMissing === 0 && (!q.nonNumeric || q.nonNumeric.length === 0);
  const survival = cfg.task === "survival";
  const multiclass = cfg.task === "multiclass";
  const qc = useMemo(() => survival ? getSurvivalQC(ex) : multiclass ? getMulticlassQC(ex) : getQC(ex), [ex, cfg.task]);

  const balanceClasses = (qc && !survival)
    ? (multiclass
      ? qc.balance.map((b) => ({ name: b.name, color: b.color, n: b.n }))
      : ex.classes.map((c, i) => ({ name: c, color: (qc.colors || [])[i] || "#1E40AF", n: (ex.counts || {})[c] || 0 })))
    : null;
  const qcTabs = balanceClasses ? [["balance", "Class imbalance", Layers], ...QC_VIEWS]
    : survival ? [["km", "Overall KM", Activity], ["followup", "Cohort overview", BarChart3], ...QC_VIEWS]
      : QC_VIEWS;
  const [qcView, setQcView] = useState(balanceClasses ? "balance" : survival ? "km" : "pca");
  const colorBy = survival ? "event status" : "class";
  const toggleNoncont = (c) => {
    const has = (cfg.noncont || []).includes(c);
    set({ noncont: has ? cfg.noncont.filter((x) => x !== c) : [...(cfg.noncont || []), c] });
  };
  const setAllNoncont = (list, add) => {
    const s = new Set(cfg.noncont || []); list.forEach((f) => (add ? s.add(f) : s.delete(f))); set({ noncont: [...s] });
  };
  const nDetectedExcluded = (cfg.noncont || []).filter((f) => FEATURES_AUTO.includes(f)).length;
  const naCheck = useMemo(() => {
    if (!q.nMissing || !["drop_features", "drop_samples"].includes(cfg.na_action)) return {};
    const feats = (cfg.selectedFeatures || []).length ? cfg.selectedFeatures : FEATURES_ALL;
    const recs = ex?._ds?.records || [];
    const isNa = (v) => v === null || v === undefined || (typeof v === "number" && !Number.isFinite(v));
    const switchTip = "Choose an imputation (K-nearest neighbors or median) instead.";
    if (cfg.na_action === "drop_features") {
      const gone = feats.filter((f) => recs.some((r) => isNa(r[f])));
      if (gone.length === feats.length) return { block: { title: "No features would be left", message: `Every one of the ${feats.length} features has at least one missing value, so dropping features that have any missing value would remove all of them. ${switchTip}` } };
      if (!gone.length) return {};
      return { warn: { title: "Features will be removed", message: `${gone.length} of ${feats.length} features have missing values and will be removed. ${feats.length - gone.length} features remain.` } };
    }
    const kept = recs.filter((r) => feats.every((f) => !isNa(r[f])));
    if (kept.length < 10) return { block: { title: "Too few samples would be left", message: `Dropping samples that have any missing value would leave ${kept.length} of ${recs.length} samples, too few to analyze. ${switchTip}` } };
    if (survival) {
      const ev = kept.filter((r) => String(r[cfg.eventCol]) === String(cfg.eventValue ?? "1")).length;
      if (ev < 5) return { block: { title: "Too few events would be left", message: `Dropping samples that have any missing value would leave ${ev} event${ev === 1 ? "" : "s"}, too few to fit a survival model. ${switchTip}` } };
    } else {
      const classes = multiclass ? ((cfg.classOrder || []).length ? cfg.classOrder : ex.classes || []) : [cfg.pos, cfg.neg];
      const small = classes.map((c) => [c, kept.filter((r) => String(r[cfg.labelCol]) === String(c)).length]).filter(([, n]) => n < 3);
      if (small.length) return { block: { title: "Too few samples in a class", message: `Dropping samples that have any missing value would leave ${small.map(([c, n]) => `${n} in ${c}`).join(" and ")}, too few to split for training and testing. ${switchTip}` } };
    }
    if (kept.length === recs.length) return {};
    return { warn: { title: "Samples will be removed", message: `${recs.length - kept.length} of ${recs.length} samples have missing values and will be removed. ${kept.length} samples remain.` } };
  }, [q.nMissing, cfg.na_action, cfg.selectedFeatures, cfg.classOrder, cfg.pos, cfg.neg, cfg.labelCol, cfg.eventCol, cfg.eventValue, ex, survival, multiclass]);
  return (
    <StepShell icon={<Sliders size={14} />} step={`Step ${sNo("check")} · Quality Control & Preprocessing`} title="Review and prepare the data"
      subtitle={survival
        ? "Inspect the survival cohort (overall Kaplan–Meier, censoring and follow-up), then the feature quality (PCA, distribution, boxplot). Then choose how missing values are handled and which columns to leave unscaled before training."
        : multiclass
          ? "Check the class balance and the uploaded data (PCA, distribution, boxplot by class), then choose how missing values are handled and which columns should not be scaled before training."
          : "Inspect the uploaded data with PCA, distribution and boxplot views, then choose how missing values are handled and which columns should not be scaled before training."}
      onBack={onBack} onNext={onNext} nextDisabled={!!naCheck.block} disabledTitle={naCheck.block?.title} disabledMessage={naCheck.block?.message} nextWarning={naCheck.warn}>

      {cfg.panelCohort && (
        <div className="mb-3 flex items-start gap-2 rounded-xl border border-brand-100 bg-brand-50/60 px-4 py-3 text-sm text-brand-800" data-tour="check-panel">
          <Info size={16} className="mt-0.5 shrink-0 text-brand-700" />
          <div>
            <b>Panel run: only the {FEATURES_ALL.length} panel features are shown and used.</b> The other features of the new cohort are ignored.
          </div>
        </div>
      )}
      <div data-tour="check-quality" className="rounded-xl border border-slate-200 bg-slate-50/70 p-4">
        <div className="mb-3 font-semibold text-ink">Data quality check</div>
        <div className="flex flex-wrap gap-2">
          <StatChip><CheckCircle2 size={13} /> {ex?.nSamples} {survival ? "patients" : "samples"}</StatChip>
          <StatChip><CheckCircle2 size={13} /> {ex?.nFeatures} features</StatChip>
          {survival
            ? <StatChip ok><CheckCircle2 size={13} /> {qc?.summary?.nEvents ?? "—"} events / {qc?.summary?.nCensored ?? "—"} censored</StatChip>
            : <StatChip><CheckCircle2 size={13} /> {(ex?.labelCandidates || []).length} candidate {multiclass ? "label" : "class"} columns</StatChip>}
          <StatChip ok={q.nMissing === 0}>
            {q.nMissing === 0 ? <CheckCircle2 size={13} /> : <AlertTriangle size={13} />}
            {q.nMissing === 0 ? "No missing values" : `${q.nMissing} missing values (${q.pctMissing}%)`}
          </StatChip>
          {q.nonNumeric?.length > 0 && (
            <StatChip ok={false}><AlertTriangle size={13} /> {q.nonNumeric.length} column{q.nonNumeric.length > 1 ? "s" : ""} with numbers and text, not used as predictors: {q.nonNumeric.slice(0, 3).join(", ")}{q.nonNumeric.length > 3 ? " …" : ""}</StatChip>
          )}
        </div>
        {q.worst && q.worst.length > 0 && (
          <div className="mt-2 text-xs text-ink-faint">Most affected: {q.worst.map((w) => `${w.name} (${w.n})`).join(" · ")}</div>
        )}
      </div>

      {qc && (
        <div data-tour="check-qc" className="mt-4">
          <div className="mb-2 flex items-center gap-1.5 px-1 text-sm font-semibold text-ink">
            <Sliders size={14} className="text-brand" /> Quality-control plots
            <span className="text-xs font-normal text-ink-faint">· uploaded values, before preprocessing</span>
          </div>
          <p className="mb-2 px-1 text-xs text-ink-faint">These plots show the data as uploaded, before missing values are handled and before scaling. The PCA standardizes the features for this plot only. The settings below change only what the models receive.</p>
          <FolderTabs align="end" tabs={qcTabs} value={qcView} onChange={setQcView}>
            <div key={qcView} className="swap-in">
              <div className="mx-auto max-w-xl">
                {qcView === "balance" && balanceClasses && <ClassBalanceBar classes={balanceClasses} />}
                {qcView === "km" && qc.km && <KaplanMeier groups={[qc.km]} logrankP={null} hrGroup={null} horizon={qc.horizon} />}
                {qcView === "followup" && (
                  <div>
                    <div className="mb-3 grid grid-cols-2 gap-2 sm:grid-cols-4">
                      <MiniStat label="Events" value={qc.summary.nEvents} />
                      <MiniStat label="Censored" value={`${qc.summary.nCensored} (${Math.round(qc.summary.censRate * 100)}%)`} />
                      <MiniStat label="Median follow-up" value={qc.summary.medianFollowup == null ? "Not reached" : `${Math.round(qc.summary.medianFollowup)} ${(TIME_UNITS.find((u) => u[0] === cfg.timeUnit) || TIME_UNITS[0])[2]}`} />
                      <MiniStat label="Median survival" value={qc.summary.medianOS == null ? "Not reached" : `${Math.round(qc.summary.medianOS)} ${(TIME_UNITS.find((u) => u[0] === cfg.timeUnit) || TIME_UNITS[0])[2]}`} />
                    </div>
                    <RiskTable rows={qc.riskTable} abbr={(TIME_UNITS.find((u) => u[0] === cfg.timeUnit) || TIME_UNITS[0])[2]} />
                  </div>
                )}
                {qcView === "pca" && <PcaPlot data={qc} />}
                {qcView === "dist" && <DensityLines data={qc} />}
                {qcView === "box" && <SampleBoxplots data={qc} />}
              </div>
              <p className="mt-2 text-center text-xs text-ink-faint">
                {qcView === "balance" && "Samples per class across the whole dataset (before any train/test split)."}
                {qcView === "km" && "Kaplan-Meier survival of the whole cohort, with its 95% confidence band. Check that follow-up is long enough to observe events."}
                {qcView === "followup" && "Cohort summary (events, censoring, median follow-up and survival) with the numbers at risk over time. A fast-dropping at-risk count or heavy early censoring weakens any survival model."}
                {qcView === "pca" && (survival
                  ? `PCA of patients colored by ${colorBy}. Look for outliers or batch effects (clear event and censored separation is not expected).`
                  : `PCA of samples colored by ${colorBy}. Separation indicates class structure, so check for outliers or batch effects.`)}
                {qcView === "dist" && "Per-sample value distributions. Overlapping curves indicate consistent normalization across samples."}
                {qcView === "box" && "Per-sample boxplots. Aligned medians and boxes indicate the samples are comparably scaled."}
              </p>
            </div>
          </FolderTabs>
        </div>
      )}
      <div className="mt-4" data-tour="check-missing">
        <Field label="How to handle missing values">
          {q.nMissing === 0 ? (

            <div aria-disabled="true" className="flex items-center gap-2 rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-ink-faint">
              <CheckCircle2 size={14} className="text-emerald-600" /> Not needed: this dataset has no missing values.
            </div>
          ) : (
          <Select value={cfg.na_action} onChange={(e) => set({ na_action: e.target.value })}>
            <option value="impute_knn">K-nearest neighbors imputation (recommended)</option>
            <option value="impute_median">Fill with column median</option>
            <option value="drop_features">Drop features that have any missing</option>
            <option value="drop_samples">Drop samples that have any missing</option>
          </Select>
          )}
        </Field>
      </div>

      <div className="mt-6 mb-1 flex items-center gap-1.5 px-1 text-sm font-semibold text-ink">
        <Sliders size={14} className="text-brand" /> Columns &amp; preprocessing
      </div>
      <div data-tour="check-scaling">
        <Field label="Columns used & scaling"
          hint={`Ticked columns are used as predictors. Columns the app set aside are listed first, then unused or unscaled predictors. Any numeric one can be ticked back in after a confirmation, while text columns stay out because the models only take numbers. To change the outcome itself, go back to the Target step. Type in the search box to find a column by name. If the sample ID was detected wrongly, drag the dark "ID ⠿" button (next to the search box, or on the current ID row) onto the right column. That column moves to the top as the ID and the old ID column becomes a predictor, scaled to match the chips.`}>

          <div data-tour="check-chips"><GroupChips label="Scaled columns" selected={new Set(FEATURES_ALL.filter((f) => !(cfg.noncont || []).includes(f)))}
            onSet={(list, scale) => setAllNoncont(list, !scale)}
            groups={[["all", "All", FEATURES_ALL], ...[["continuous", "Continuous"], ["binary", "Binary"], ["categorical", "Categorical"]]
              .map(([k, lbl]) => [k, lbl, FEATURES_ALL.filter((f) => FEATURE_KIND[f] === k)])]}
            titleOn={(lbl) => `Leave all ${lbl === "All" ? "" : `${lbl.toLowerCase()} `}columns unscaled`}
            titleOff={(lbl) => `Scale all ${lbl === "All" ? "" : `${lbl.toLowerCase()} `}columns`} /></div>
          <ColumnsPanel cfg={cfg} set={set} onTarget={onBack} />
        </Field>
        <div className="mt-3 rounded-lg bg-slate-50 px-4 py-3 text-sm text-ink-soft">
          {(cfg.noncont || []).length ? (
            <>Excluding <b>{cfg.noncont.length}</b> column{cfg.noncont.length === 1 ? "" : "s"} from scaling
              {" "}({(cfg.noncont || []).slice(0, 6).join(", ")}{cfg.noncont.length > 6 ? "…" : ""}).
              {FEATURES_ALL.every((f) => cfg.noncont.includes(f)) ? " No feature is centered or scaled." : " The rest are centered & scaled."}
              {nDetectedExcluded < FEATURES_AUTO.length && (
                <span className="text-accent"> ⚠ {FEATURES_AUTO.length - nDetectedExcluded} detected column(s) will be scaled.</span>
              )}
            </>
          ) : <>All features will be centered &amp; scaled.</>}
        </div>
        <p className="mt-2 px-1 text-xs text-ink-faint">
          A blue chip means that whole group is centered and scaled. Pick it to leave the group unscaled, and pick it again to scale it.
          {" "}Use a row's Scale switch to change a single column. Binary = 2 values, categorical = 3 to {CATEGORICAL_MAX} whole-number values, and continuous = everything else.
        </p>
      </div>

    </StepShell>
  );
}

// ---- Mode step ----

// Icons for the prediction task cards.
const TASK_ICON = { target: Target, layers: Layers, activity: Activity };

// Mode step: choose binary, multiclass or survival prediction.
function StepTask({ cfg, set, onBack, onNext }) {
  const pick = (id) => {
    if (id === cfg.task) return;

    set({
      ...DEFAULT_CFG,
      task: id,
      models: DEFAULT_MODELS[id],
      lime: false,
    });
  };
  return (
    <StepShell icon={<FlaskConical size={14} />} step={`Step ${sNo("task")} · Prediction mode`} title="Select Prediction Objective"
      subtitle="Configures compatible targets, algorithms, and evaluation metrics."
      onBack={onBack} onNext={onNext}>
      <div className="grid gap-2.5 stagger" data-tour="task-cards">
        {TASKS.map((t) => {
          const Icon = TASK_ICON[t.icon] || Target;
          return (
            <ChoiceCard key={t.id} selected={cfg.task === t.id} title={t.name} blurb={t.blurb}
              icon={<Icon size={18} />}
              onClick={() => pick(t.id)} />
          );
        })}
      </div>
    </StepShell>
  );
}

// ---- Target step ----

// Class list reordered by pointer drag or Alt + arrow keys.
function ClassOrderList({ order, onReorder, badges = [] }) {
  const [drag, setDrag] = useState(null);
  const rows = useRef([]);
  const names = order.map((c) => c.name);
  const reorder = (from, to) => {
    const arr = [...names];
    const [m] = arr.splice(from, 1);
    arr.splice(to, 0, m);
    return arr;
  };
  const start = (e, from) => {
    if (e.button !== 0) return;
    const y0 = e.clientY;

    const mids = rows.current.slice(0, order.length).map((el) => { const r = el.getBoundingClientRect(); return r.top + r.height / 2; });
    let on = false, to = from;
    const move = (ev) => {
      if (!on && Math.abs(ev.clientY - y0) < 4) return;
      if (!on) { on = true; document.body.classList.add("dragging-rows"); }
      ev.preventDefault();
      to = mids.filter((m, i) => i !== from && m < ev.clientY).length;
      setDrag((d) => (d && d.to === to ? d : { from, to }));
    };
    const end = (commit) => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
      window.removeEventListener("pointercancel", cancel);
      window.removeEventListener("keydown", esc);
      document.body.classList.remove("dragging-rows");
      setDrag(null);
      if (commit && on && to !== from) onReorder(reorder(from, to));
    };
    const up = () => end(true);
    const cancel = () => end(false);
    const esc = (ev) => { if (ev.key === "Escape") end(false); };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
    window.addEventListener("pointercancel", cancel);
    window.addEventListener("keydown", esc);
  };
  const onKey = (e, i) => {
    if (!e.altKey || (e.key !== "ArrowUp" && e.key !== "ArrowDown")) return;
    const to = e.key === "ArrowUp" ? i - 1 : i + 1;
    if (to < 0 || to >= order.length) return;
    e.preventDefault();
    onReorder(reorder(i, to));
    requestAnimationFrame(() => rows.current[to]?.focus());
  };

  const shown = drag ? reorder(drag.from, drag.to).map((n) => order.find((c) => c.name === n)) : order;
  const dragged = drag ? names[drag.from] : null;
  return (
    <ul className="space-y-2" aria-label="Class order (drag, or Alt + arrow keys)">
      {shown.map((c, i) => (
        <li key={c.name} ref={(el) => { if (!drag) rows.current[i] = el; }} tabIndex={0}
          onPointerDown={(e) => start(e, i)} onKeyDown={(e) => onKey(e, i)}
          aria-roledescription="sortable item"
          className={`flex touch-none select-none items-center gap-3 rounded-lg border bg-white px-3 py-2.5 outline-none transition-shadow focus-visible:ring-2 focus-visible:ring-brand/30 ${drag ? "cursor-grabbing-blue" : "cursor-grab-blue"} ${c.name === dragged ? "border-brand shadow-lift ring-2 ring-brand/20" : "border-slate-200"}`}>
          <GripVertical size={16} className="shrink-0 text-ink-faint" />
          <span className="h-3 w-3 shrink-0 rounded-full" style={{ background: c.color }} />
          <span className="truncate text-sm font-semibold text-ink">{c.name}</span>
          {badges[i] && (
            <span className={`shrink-0 rounded-full px-2 py-0.5 text-[10px] font-bold uppercase tracking-wide ${i === 0 ? "bg-brand text-white" : "bg-slate-100 text-ink-soft"}`}>{badges[i]}</span>
          )}
          <span className="ml-auto tnum text-xs text-ink-faint">{c.n}</span>
        </li>
      ))}
    </ul>
  );
}

// Reorders rows by drag or Alt + arrow keys.
function useRowDrag(keys, onReorder) {
  const [drag, setDrag] = useState(null);
  const rows = useRef([]);
  const reorder = (from, to) => {
    const arr = [...keys];
    const [m] = arr.splice(from, 1);
    arr.splice(to, 0, m);
    return arr;
  };
  const start = (e, from) => {
    if (e.button !== 0 || e.target.closest("input, button")) return;
    e.stopPropagation();
    const y0 = e.clientY;
    const mids = rows.current.slice(0, keys.length).map((el) => { const r = el.getBoundingClientRect(); return r.top + r.height / 2; });
    let on = false, to = from;
    const move = (ev) => {
      if (!on && Math.abs(ev.clientY - y0) < 4) return;
      if (!on) { on = true; document.body.classList.add("dragging-rows"); }
      ev.preventDefault();
      to = mids.filter((m, i) => i !== from && m < ev.clientY).length;
      setDrag((d) => (d && d.to === to ? d : { from, to }));
    };
    const end = (commit) => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
      window.removeEventListener("pointercancel", cancel);
      window.removeEventListener("keydown", esc);
      document.body.classList.remove("dragging-rows");
      setDrag(null);
      if (commit && on && to !== from) onReorder(reorder(from, to));
    };
    const up = () => end(true);
    const cancel = () => end(false);
    const esc = (ev) => { if (ev.key === "Escape") end(false); };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
    window.addEventListener("pointercancel", cancel);
    window.addEventListener("keydown", esc);
  };
  const onKey = (e, i) => {
    if (!e.altKey || (e.key !== "ArrowUp" && e.key !== "ArrowDown")) return;
    const to = e.key === "ArrowUp" ? i - 1 : i + 1;
    if (to < 0 || to >= keys.length) return;
    e.preventDefault();
    e.stopPropagation();
    onReorder(reorder(i, to));
    requestAnimationFrame(() => rows.current[to]?.focus());
  };
  return {
    shown: drag ? reorder(drag.from, drag.to) : keys,
    dragged: drag ? keys[drag.from] : null,
    dragging: !!drag,
    rowRef: (i) => (el) => { if (!drag) rows.current[i] = el; },
    start, onKey,
  };
}

// Checkbox with a mixed state for partly ticked groups.
function TriBox({ state, onChange, label }) {
  return (
    <button type="button" role="checkbox" aria-checked={state === "on" ? "true" : state === "some" ? "mixed" : "false"} aria-label={label} onClick={onChange}
      className={`grid h-4 w-4 shrink-0 place-items-center rounded border-[1.5px] ${state === "off" ? "border-slate-400 bg-white" : "border-brand bg-brand"}`}>
      {state === "on" && <Check size={11} strokeWidth={4} className="text-white" />}
      {state === "some" && <span className="h-0.5 w-2 rounded bg-white" />}
    </button>
  );
}

// Plots of the combined figure, grouped by type, with their panel order and letters.
function PanelGroupList({ items, isSel, isJoined, onToggle, onSetMany, onReorder, onJoin, letterFor = () => "", onLetter }) {
  const [openKeys, setOpenKeys] = useState(() => new Set());
  const groups = [];
  items.forEach((f) => {
    const key = f.groupLabel || "Other plots";
    let g = groups.find((x) => x.key === key);
    if (!g) { g = { key, items: [] }; groups.push(g); }
    g.items.push(f);
  });
  const letterOf = {};
  const firstSel = items.find((f) => isSel(f.id))?.id;
  let k = 0, cur = "";
  const starts = new Set();
  groups.forEach((g) => {
    g.items.forEach((f) => {
      if (!isSel(f.id)) return;
      if (isJoined(f.id) && k > 0 && f.id !== firstSel) { letterOf[f.id] = cur; return; }
      cur = letterFor(f.id) || panelLabel(k);
      k++;
      starts.add(f.id);
      letterOf[f.id] = cur;
    });
    const on = g.items.filter((f) => isSel(f.id));
    g.n = on.length;
    const a = on.length ? letterOf[on[0].id] : "", b = on.length ? letterOf[on[on.length - 1].id] : "";
    const typed = on.some((f) => starts.has(f.id) && letterFor(f.id));
    g.letters = typed ? [...new Set(on.map((f) => letterOf[f.id]))].join(", ") : a === b ? a : `${a}–${b}`;
    g.rest = on.slice(1).map((f) => f.id);
    g.merged = g.rest.length > 0 && g.rest.every((id) => isJoined(id));
  });
  const inc = groups.filter((g) => g.n);
  const tourJoin = inc.find((g) => g.n > 1)?.key;
  const exc = groups.filter((g) => !g.n);
  const byKey = new Map(groups.map((g) => [g.key, g]));
  const flat = (order) => order.flatMap((key) => byKey.get(key).items.map((f) => f.id));
  const gd = useRowDrag(inc.map((g) => g.key), (order) => onReorder(flat([...order, ...exc.map((g) => g.key)])));
  const toggleOpen = (key) => setOpenKeys((s) => { const n = new Set(s); n.has(key) ? n.delete(key) : n.add(key); return n; });

  const groupRow = (g, i, included) => {
    const open = openKeys.has(g.key);
    const state = g.n === g.items.length ? "on" : g.n ? "some" : "off";
    return (
      <div key={g.key} ref={included ? gd.rowRef(i) : undefined}
        className={`rounded-lg border bg-white ${included ? "border-slate-200" : "border-dashed border-slate-300 bg-slate-50/60"} ${gd.dragged === g.key ? "border-brand shadow-md ring-2 ring-brand/20" : ""}`}>
        <div tabIndex={included ? 0 : -1} onPointerDown={included ? (e) => gd.start(e, i) : undefined} onKeyDown={included ? (e) => gd.onKey(e, i) : undefined}
          aria-roledescription={included ? "sortable group" : undefined}
          className={`flex touch-none select-none items-center gap-2 rounded-lg px-2 py-1.5 outline-none focus-visible:ring-2 focus-visible:ring-brand/30 ${included ? (gd.dragging ? "cursor-grabbing-blue" : "cursor-grab-blue") : ""}`}>
          <GripVertical size={14} className={`shrink-0 ${included ? "text-ink-faint" : "text-transparent"}`} />
          <TriBox state={state} onChange={() => onSetMany(g.items, state !== "on")} label={`Include ${g.key}`} />
          <span className={`min-w-0 flex-1 truncate text-[13px] font-semibold ${included ? "text-ink" : "font-medium text-ink-soft"}`} title={g.key}>{g.key}</span>
          {g.n > 1 && <button type="button" data-tour={g.key === tourJoin ? "export-join" : undefined} onClick={() => onJoin(g.rest, !g.merged)} aria-pressed={g.merged} aria-label={g.merged ? `Split ${g.key} into separate panels` : `Put ${g.key} in one panel`} title={g.merged ? "Split into separate panels" : "Put these plots in one panel (one letter)"}
            className={`grid h-5 w-5 shrink-0 place-items-center rounded ${g.merged ? "bg-brand-100 text-brand-700" : "text-ink-faint hover:bg-slate-100 hover:text-brand-700"}`}><Group size={13} /></button>}
          {g.letters && <span className="shrink-0 rounded-full bg-brand px-1.5 py-px text-[10px] font-bold text-white">{g.letters}</span>}
          <span className="w-7 shrink-0 text-right text-[11px] text-ink-faint">{g.n}/{g.items.length}</span>
          <button type="button" onClick={() => toggleOpen(g.key)} aria-expanded={open} aria-label={`${open ? "Close" : "Open"} ${g.key}`} className="grid h-5 w-5 shrink-0 place-items-center rounded text-ink-faint hover:bg-slate-100">
            <ChevronDown size={14} className={`transition-transform ${open ? "" : "-rotate-90"}`} />
          </button>
        </div>
        {open && <GroupItems g={g} isSel={isSel} isJoined={isJoined} firstSel={firstSel} onJoin={onJoin} letterOf={letterOf} starts={starts} onLetter={onLetter} onToggle={onToggle}
          onReorder={(ids) => onReorder(groups.flatMap((x) => (x.key === g.key ? ids : x.items.map((f) => f.id))))} />}
      </div>
    );
  };

  return (
    <div className="space-y-1.5" aria-label="Panel groups (drag, or Alt + arrow keys)">
      {gd.shown.map((key, i) => groupRow(byKey.get(key), i, true))}
      {exc.length > 0 && <div className="px-1 pb-0.5 pt-2 text-[11px] font-semibold uppercase tracking-wider text-ink-faint">Not included</div>}
      {exc.map((g) => groupRow(g, -1, false))}
    </div>
  );
}

// Plots inside an open group.
// Panel letter in the Panels list that becomes a text box on click. Enter or leaving the box saves it, Escape cancels,
// and an empty box goes back to the automatic letter. Changing a letter never moves a panel.
function LetterEdit({ value, onChange, label, className = "", style }) {
  const [edit, setEdit] = useState(null);
  const cancel = useRef(false);
  const stop = (e) => e.stopPropagation();
  if (edit != null) return (
    <input autoFocus value={edit} maxLength={4} size={Math.max(2, edit.length + 1)} aria-label={`Letter of ${label}`} onPointerDown={stop} onClick={stop}
      onChange={(e) => setEdit(e.target.value)}
      onKeyDown={(e) => { e.stopPropagation(); if (e.key === "Enter") e.currentTarget.blur(); if (e.key === "Escape") { cancel.current = true; e.currentTarget.blur(); } }}
      onBlur={() => { if (!cancel.current) onChange(edit.trim()); cancel.current = false; setEdit(null); }}
      className={`rounded border border-brand bg-white px-0.5 text-center font-bold !text-ink outline-none ring-2 ring-brand/30 ${className} !w-auto`} style={style} />
  );
  return (
    <button type="button" onPointerDown={stop} onClick={(e) => { e.stopPropagation(); setEdit(value); }} title="Click to type another letter"
      aria-label={`Letter ${value} of ${label}, click to change`} className={`cursor-text ${className}`} style={style}>{value}</button>
  );
}

function GroupItems({ g, isSel, isJoined, firstSel, onJoin, letterOf, starts, onLetter, onToggle, onReorder }) {
  const d = useRowDrag(g.items.map((f) => f.id), onReorder);
  const byId = new Map(g.items.map((f) => [f.id, f]));
  return (
    <ul className="space-y-0.5 rounded-b-lg border-t border-slate-100 bg-slate-50/70 py-1 pl-6 pr-2">
      {d.shown.map((id, i) => {
        const f = byId.get(id);
        const on = isSel(id);
        return (
          <li key={id} ref={d.rowRef(i)} tabIndex={0} onPointerDown={(e) => d.start(e, i)} onKeyDown={(e) => d.onKey(e, i)} aria-roledescription="sortable item"
            className={`flex touch-none select-none items-center gap-2 rounded-md px-1 py-1 outline-none focus-visible:ring-2 focus-visible:ring-brand/30 ${d.dragging ? "cursor-grabbing-blue" : "cursor-grab-blue"} ${d.dragged === id ? "bg-white shadow ring-1 ring-brand/30" : ""}`}>
            <GripVertical size={13} className="shrink-0 text-ink-faint" />
            <input type="checkbox" checked={on} onChange={() => onToggle(id)} aria-label={`Include ${f.label}`} className="h-3.5 w-3.5 shrink-0 cursor-pointer accent-[#1E40AF]" />
            {on && onLetter && starts?.has(id)
              ? <LetterEdit value={letterOf[id]} label={f.label} onChange={(v) => onLetter(id, v)} className="h-[18px] min-w-[18px] shrink-0 rounded bg-brand px-0.5 text-[10px] font-bold text-white hover:ring-2 hover:ring-brand/30" />
              : <span className={`grid h-[18px] min-w-[18px] shrink-0 place-items-center rounded px-0.5 text-[10px] font-bold ${on ? "bg-brand text-white" : "text-transparent"}`}>{letterOf[id] || "·"}</span>}
            <span className={`min-w-0 flex-1 truncate text-xs ${on ? "text-ink" : "text-ink-faint"}`} title={f.label}>{f.label}</span>
            {on && id !== firstSel && <button type="button" onClick={() => onJoin([id], !isJoined(id))} aria-pressed={isJoined(id)} aria-label={isJoined(id) ? `Give ${f.label} its own panel` : `Join ${f.label} to the panel above`}
              title={isJoined(id) ? "Give this plot its own letter" : "Join the panel above (same letter)"}
              className={`grid h-5 w-5 shrink-0 place-items-center rounded ${isJoined(id) ? "bg-brand-100 text-brand-700" : "text-ink-faint hover:bg-slate-100 hover:text-brand-700"}`}><Group size={12} /></button>}
          </li>
        );
      })}
    </ul>
  );
}

// Column dropdown with suggested columns plus a searchable list of every column.
function ColumnPicker({ value, onChange, detected, all, ariaLabel }) {
  const [open, setOpen] = useState(false);
  const [q, setQ] = useState("");
  const list = !value || detected.includes(value) ? detected : [value, ...detected];
  const hits = (all || []).filter((c) => !q || c.toLowerCase().includes(q.toLowerCase()));
  return (
    <div>
      <Select value={value || ""} aria-label={ariaLabel} onChange={(e) => onChange(e.target.value)}>
        {!value && <option value="" disabled>{list.length ? "Choose a column…" : "No column detected: choose one below"}</option>}
        {list.map((c) => <option key={c} value={c}>{c}</option>)}
      </Select>
      <button type="button" data-tour="col-more" onClick={() => setOpen((o) => !o)} className="mt-1.5 flex items-center gap-1 text-xs font-medium text-brand-700 hover:underline">
        <ChevronDown size={13} className={`transition-transform ${open ? "rotate-180" : ""}`} /> Column not in the list?
      </button>
      {open && (
        <div className="mt-1.5 rounded-lg border border-slate-200 bg-white">
          <div className="border-b border-slate-100 p-1.5">
            <span className="relative block">
              <Search size={13} className="pointer-events-none absolute left-2 top-1/2 -translate-y-1/2 text-ink-faint" />
              <input autoFocus value={q} onChange={(e) => setQ(e.target.value)} placeholder={`Search all ${(all || []).length} columns…`}
                className="h-8 w-full rounded-md border border-slate-300 pl-7 pr-2 text-sm outline-none focus:border-brand" />
            </span>
          </div>
          <div className="max-h-44 overflow-y-auto py-1">
            {hits.slice(0, 200).map((c) => (
              <button key={c} type="button" onClick={() => { onChange(c); setOpen(false); setQ(""); }}
                className={`block w-full truncate px-3 py-1 text-left font-mono text-[11px] hover:bg-brand-50 ${c === value ? "font-semibold text-brand-700" : "text-ink"}`}>{c}</button>
            ))}
            {!hits.length && <div className="px-3 py-2 text-xs text-ink-faint">No column matches “{q}”.</div>}
            {hits.length > 200 && <div className="px-3 py-1 text-[11px] text-ink-faint">Showing 200 of {hits.length}. Type to narrow down.</div>}
          </div>
        </div>
      )}
    </div>
  );
}

// Checks the chosen target columns and returns a blocking { title, message }, or null if valid.
function targetIssue(cfg, ex) {
  if (!ex) return null;
  const meta = (col) => ex._ds?.info?.meta?.find((m) => m.col === col);
  const list = (arr) => arr.slice(0, 4).map((c) => `“${c}”`).join(", ") + (arr.length > 4 ? ` and ${arr.length - 4} more` : "");
  if (cfg.task === "survival") {
    if (!cfg.timeCol || !cfg.eventCol) return { title: "Choose the survival columns", message: "Pick both a follow-up time column and an event column before continuing." };
    if (cfg.timeCol === cfg.eventCol) return { title: "Time and event must differ", message: "The follow-up time and the event status must be two different columns." };
    const tm = meta(cfg.timeCol);
    if (!tm?.numeric) return { title: "Time column is not numeric", message: `“${cfg.timeCol}” contains text. The follow-up time must be a number (e.g. days to the event or to the last visit) in every row.` };
    const tv = (ex._ds.records || []).map((r) => r[cfg.timeCol]).filter((v) => typeof v === "number");
    if (tv.some((v) => v < 0)) return { title: "Negative follow-up times", message: `“${cfg.timeCol}” has negative values. Follow-up time must be zero or more. Pick another column or fix the file.` };
    const em = meta(cfg.eventCol);
    const k = em?.nDistinct ?? 0;
    if (k !== 2) return {
      title: k < 2 ? "Event column has one value" : `Event column has ${k} values`,
      message: k < 2
        ? `Every patient has the same value in “${cfg.eventCol}”, so there is nothing to tell events from censored follow-up. Pick a column with exactly two values (e.g. 1 = event, 0 = censored).`
        : `“${cfg.eventCol}” has ${k} different values. The event status must have exactly two (e.g. 1 = event, 0 = censored). Pick another column or recode it in the file.`,
    };
    const lv = em.distinct || [];
    const isEv = (v) => String(v) === String(cfg.eventValue ?? lv[0]);
    const nEv = (ex._ds.records || []).filter((r) => r[cfg.eventCol] != null && isEv(r[cfg.eventCol]) && typeof r[cfg.timeCol] === "number").length;
    const nAll = (ex._ds.records || []).filter((r) => r[cfg.eventCol] != null && typeof r[cfg.timeCol] === "number").length;
    if (nEv < 2 || nAll - nEv < 2) return { title: "Too few events or censored patients", message: `With “${cfg.eventValue}” as the event there are ${nEv} events and ${nAll - nEv} censored patients. Each needs at least two so both appear in training and testing.` };
    return null;
  }
  if (!cfg.labelCol) return { title: "Choose the class column", message: "Pick the column that holds the class labels before continuing." };
  const names = ex.classes || [];
  const k = names.length;
  if (cfg.task === "multiclass" && k < 3) return {
    title: k === 2 ? "This is binary data" : "Not enough classes",
    message: `Multiclass needs at least three classes, but “${cfg.labelCol}” has ${k === 0 ? "no values" : k === 1 ? `only ${list(names)}` : `only two: ${list(names)}`}. Pick a column with three or more classes, or go back to Mode and choose Binary classification${k === 2 ? " for these two groups" : ""}.`,
  };
  if (cfg.task === "binary" && k !== 2) return {
    title: k > 2 ? `This column has ${k} classes` : "Not enough classes",
    message: k > 2
      ? `Binary classification needs exactly two classes, but “${cfg.labelCol}” has ${k}: ${list(names)}. Pick a two-class column, or go back to Mode and choose Multiclass classification to use every class.`
      : `Binary classification needs two classes, but “${cfg.labelCol}” has ${k === 0 ? "no values" : `only ${list(names)}`}. Pick another column.`,
  };
  const tiny = names.filter((c) => (ex.counts?.[c] || 0) < 2);
  if (tiny.length) return { title: "A class has fewer than two samples", message: `${list(tiny)} ${tiny.length > 1 ? "have" : "has"} a single sample, which cannot appear in both the training and the test part. Pick another column or remove ${tiny.length > 1 ? "those samples" : "that sample"} from the file.` };
  return null;
}
// Target step: dispatches to the survival, multiclass or binary target form.
function StepGroups({ cfg, set, ex, onBack, onNext }) {
  if (cfg.task === "survival") return <StepSurvivalTarget cfg={cfg} set={set} ex={ex} onBack={onBack} onNext={onNext} />;
  if (cfg.task === "multiclass") return <StepMulticlassTarget cfg={cfg} set={set} ex={ex} onBack={onBack} onNext={onNext} />;
  return <StepBinaryTarget cfg={cfg} set={set} ex={ex} onBack={onBack} onNext={onNext} />;
}

// Binary target: pick the class column and order positive vs reference class.
function StepBinaryTarget({ cfg, set, ex, onBack, onNext }) {
  const classes = ex ? ex.classes : [];
  const cands = ex ? ex.labelCandidates : [cfg.labelCol];
  const issue = targetIssue(cfg, ex);
  const valid = cfg.pos && cfg.neg && cfg.pos !== cfg.neg && !issue;

  useEffect(() => {
    if (classes.length >= 2 && !(classes.includes(cfg.pos) && classes.includes(cfg.neg) && cfg.pos !== cfg.neg)) {

      const two = classes.length > 2 ? [...classes].sort((x, y) => ((ex?.counts?.[y] || 0) - (ex?.counts?.[x] || 0))).slice(0, 2) : classes;
      const [p, q] = orderBinaryClasses(two);
      set({ pos: p, neg: q });
    }
  }, [ex?.id, cfg.labelCol]);
  const names = (cfg.pos && cfg.neg && classes.includes(cfg.pos) && classes.includes(cfg.neg)) ? [cfg.pos, cfg.neg] : classes.slice(0, 2);
  const orderObjs = names.map((nm, i) => ({ name: nm, color: QC_COLORS[i] || (i === 0 ? "#B45309" : "#1E40AF"), n: (ex && ex.counts && ex.counts[nm]) || 0 }));
  return (
    <StepShell icon={<Settings2 size={14} />} step={`Step ${sNo("groups")} · Target`} title="Select Target & Classes"
      subtitle="Confirm which column holds the class labels, then order the two groups. The top class is the positive class (the outcome you want to detect)."
      onBack={onBack} onNext={onNext} nextDisabled={!valid}
      disabledTitle={issue?.title || "Order the two classes"} disabledMessage={issue?.message || "Choose which class is positive and which is the reference before continuing."}>
      <div data-tour="groups-col">
        <div className="mb-1.5 text-sm font-semibold text-ink">Class column</div>
        <ColumnPicker value={cfg.labelCol} onChange={(c) => set({ labelCol: c })} detected={cands} all={ex?._ds?.columns || cands} ariaLabel="Class column" />
      </div>
      <div className="mt-4" data-tour="groups-classes">
        <div className="mb-1 text-sm font-medium text-ink">Order the two classes</div>
        <p className="mb-2 text-xs text-ink-faint">Drag to reorder. The top row is the <b>positive class</b> (e.g., case / more severe), and the bottom is the reference (e.g., control).</p>
        <ClassOrderList order={orderObjs} badges={["Positive", "Reference"]} onReorder={(o) => set({ pos: o[0], neg: o[1] })} />
      </div>
      {valid && ex && (
        <div className="mt-4 rounded-lg bg-brand-50/70 px-4 py-3 text-sm text-brand-700">
          Comparing <b>{cfg.pos}</b> ({ex.counts[cfg.pos]} samples, positive) vs <b>{cfg.neg}</b> ({ex.counts[cfg.neg]} samples, reference).
        </div>
      )}
    </StepShell>
  );
}

// Multiclass target: pick the class column and order the classes by severity.
function StepMulticlassTarget({ cfg, set, ex, onBack, onNext }) {
  const classes = multiclassClasses(ex);
  const cands = ex ? ex.labelCandidates : [cfg.labelCol];
  const names = classes.map((c) => c.name);
  const validOrder = (cfg.classOrder || []).length === names.length && (cfg.classOrder || []).every((n) => names.includes(n));

  useEffect(() => {
    if (!validOrder && names.length) set({ classOrder: names });
  }, [ex?.id, cfg.labelCol, names.length]);
  const order = validOrder ? cfg.classOrder.map((n) => classes.find((c) => c.name === n)).filter(Boolean) : classes;
  const issue = targetIssue(cfg, ex);
  return (
    <StepShell icon={<Layers size={14} />} step={`Step ${sNo("groups")} · Target`} title="Select Target & Classes"
      subtitle="Pick the column that holds the multi-level label, then order the classes by severity."
      onBack={onBack} onNext={onNext} nextDisabled={!!issue} disabledTitle={issue?.title} disabledMessage={issue?.message}>
      <div data-tour="groups-col">
        <div className="mb-1.5 text-sm font-semibold text-ink">Class column</div>
        <ColumnPicker value={cfg.labelCol} onChange={(c) => set({ labelCol: c })} detected={cands} all={ex?._ds?.columns || cands} ariaLabel="Class column" />
      </div>
      <div className="mt-4" data-tour="groups-classes">
        <div className="mb-1 text-sm font-medium text-ink">Order classes by severity ({order.length})</div>
        <p className="mb-2 text-xs text-ink-faint">Drag to reorder: <b>most severe first</b>, then 2nd, 3rd… with the control or least-severe class last. This order is used consistently across the results (confusion matrix, ROC, per-class metrics).</p>
        <ClassOrderList order={order} onReorder={(o) => set({ classOrder: o })} />
      </div>
    </StepShell>
  );
}

// Survival target: pick the follow-up time, event column and event value.
function StepSurvivalTarget({ cfg, set, ex, onBack, onNext }) {
  const sc = survivalColumns(ex);

  const timeDetected = (sc.timeSuggested || []).length ? sc.timeSuggested : sc.timeCands;
  const eventDetected = (sc.eventSuggested || []).length ? sc.eventSuggested : sc.eventCands;
  const allCols = ex?._ds?.columns || [];
  const issue = targetIssue(cfg, ex);

  const eventLevelsFor = (col) => sc.levelsOf(col);
  const eventLevels = eventLevelsFor(cfg.eventCol);
  const eventPos = eventLevels.includes(cfg.eventValue) ? cfg.eventValue : eventLevels[0];
  const censLevel = eventLevels.find((l) => l !== eventPos) ?? eventLevels[1];
  return (
    <StepShell icon={<Activity size={14} />} step={`Step ${sNo("groups")} · Target`} title="Define the survival outcome"
      subtitle="Survival models need two columns: a follow-up time and a binary event indicator (1 = event occurred, 0 = censored)."
      onBack={onBack} onNext={onNext} nextDisabled={!!issue} disabledTitle={issue?.title} disabledMessage={issue?.message}>

      <div className="grid items-stretch gap-4 md:grid-cols-2" data-tour="groups-classes">
        <div className="flex flex-col rounded-xl border border-slate-200 bg-white p-4" data-tour="groups-col">
          <div className="mb-3 flex items-center gap-2 text-sm font-semibold text-ink"><Clock size={15} className="text-brand" /> Follow-up time</div>
          <div className="grid gap-3 sm:grid-cols-[minmax(0,1fr)_9.5rem]">
            <div>
              <div className="mb-1.5 text-sm font-semibold text-ink">Column<span className="ml-0.5 text-accent">*</span></div>
              <ColumnPicker value={cfg.timeCol} onChange={(c) => set({ timeCol: c })} detected={timeDetected} all={allCols} ariaLabel="Time column" />
              {cfg.timeCol && cfg.timeCol === cfg.eventCol && <div className="mt-1.5 text-xs font-medium text-red-600">Time and event columns must differ.</div>}
            </div>
            <Field label="Unit">
              <Select aria-label="Time unit" value={cfg.timeUnit || "days"} onChange={(e) => set({ timeUnit: e.target.value })}>
                {TIME_UNITS.map(([id, label]) => <option key={id} value={id}>{label}</option>)}
              </Select>
            </Field>
          </div>
          <p className="mt-auto pt-3 text-xs text-ink-faint">Time to the event or to the last follow-up.</p>
        </div>
        <div className="flex flex-col rounded-xl border border-slate-200 bg-white p-4" data-tour="groups-eventcoding">
          <div className="mb-3 flex items-center gap-2 text-sm font-semibold text-ink"><Activity size={15} className="text-brand" /> Event status</div>
          <div className="grid gap-3 sm:grid-cols-[minmax(0,1fr)_auto]">
            <div>
              <div className="mb-1.5 text-sm font-semibold text-ink">Column<span className="ml-0.5 text-accent">*</span></div>
              <ColumnPicker value={cfg.eventCol} onChange={(c) => set({ eventCol: c, eventValue: eventLevelsFor(c)[0] })} detected={eventDetected} all={allCols} ariaLabel="Event column" />
            </div>
            <div>
              <div className="mb-1.5 text-sm font-semibold text-ink">Event value</div>
              <div className="flex gap-2">
                {eventLevels.map((lv) => (
                  <Toggle key={lv} selected={eventPos === lv} onClick={() => set({ eventValue: lv })}>{lv}</Toggle>
                ))}
              </div>
            </div>
          </div>
          <p className="mt-auto pt-3 text-xs text-ink-faint"><b className="text-ink">{eventPos}</b> = event occurred · <b className="text-ink">{censLevel}</b> = censored</p>
        </div>
      </div>
    </StepShell>
  );
}

// ---- Analysis step ----

// Analysis step: single model, compare algorithms or compare feature sets.
function StepMode({ cfg, set, onBack, onNext }) {
  const outcome = cfg.task === "survival" ? "predict risk" : cfg.task === "multiclass" ? "separate the classes" : "separate the groups";

  const setMetric = cfg.task === "survival" ? "C-index" : cfg.task === "multiclass" ? "macro-AUC" : "AUC";
  const [capWarn, setCapWarn] = useState(null);
  const pickMode = (id) => {
    if (id === cfg.mode) return;
    set({
      mode: id,
      ...(id === "single" || id === "panel" ? { models: cfg.models.slice(0, 1) } : {}),
      ...(id === "panel" ? { panelK: 5, panelSeed: 1, panelSplit: 0.7, panelSearch: {},
        panelFromConsensus: cfg.panelCohort?.source === "consensus" && !!cfg.panelCohort.onDiscovery } : {}),
      split: 0.7, kouter: 5, kinner: 5, nRepeats: id === "compare_sets" ? 6 : 1,
      tuneMethod: "random", tuneBudget: 10, tuneSpace: "default", tuneParams: {},
    });
    if (id === "panel" && FEATURES_ALL.length > PANEL_MAX) setCapWarn(cfg.mode);
  };
  const blurbOf = (m) => m.id === "single"
    ? `Train one algorithm and evaluate how well it can ${outcome}.`
    : m.id === "compare_sets"
      ? `Test whether one feature set predicts better, using a paired Wilcoxon test on ${setMetric} across seeds.`
      : m.blurb;
  return (
    <StepShell icon={<FlaskConical size={14} />} step={`Step ${sNo("mode")} · Analysis`} title="Choose an analysis type"
      subtitle={`Pick how you want to analyze the data. Your choice tailors the next steps.`}
      onBack={onBack} onNext={onNext}>
      <div className="grid gap-2.5 stagger" data-tour="mode-cards">
        {MODES.map((m) => (
          <ChoiceCard key={m.id} selected={cfg.mode === m.id} title={m.name}
            blurb={blurbOf(m)}
            badge={m.rec ? "Recommended" : m.isNew ? "New" : null} badgeTone={m.isNew ? "warn" : "ok"}
            onClick={() => pickMode(m.id)} />
        ))}
      </div>
      <WarningDialog open={capWarn != null} title={`This dataset has ${FEATURES_ALL.length.toLocaleString("en-US")} features`}
        cancelLabel="Choose another analysis type" confirmLabel={`Continue and pick ≤ ${PANEL_MAX}`}
        onClose={() => { set({ mode: capWarn || "single" }); setCapWarn(null); }} onConfirm={() => setCapWarn(null)}>
        Optimal panel search takes <b>at most {PANEL_MAX} candidate features</b>. You can choose {PANEL_MAX} or fewer in the Features step.
        <div className="mt-2.5 rounded-lg bg-brand-50/70 px-3 py-2 text-brand-800">We suggest running <b>Compare algorithms</b> on all {FEATURES_ALL.length.toLocaleString("en-US")} features first. Its Consensus tab offers a link to search the consensus features for an optimal panel.</div>
      </WarningDialog>
    </StepShell>
  );
}

// ---- Features step ----

// Features step: tick the features to train on (or build two sets when comparing sets).
// Note on the Features step of a panel or consensus analyzed in a new run: green when all its features are in
// this dataset, amber with the missing ones otherwise (the list below already shows the ones found).
function PanelFeaturesNote({ pc }) {
  const pFound = pc.features.filter((f) => FEATURES_ALL.includes(f));
  const pMissing = pc.features.filter((f) => !FEATURES_ALL.includes(f));
  if (!pMissing.length) return (
    <div className="mb-4 rounded-xl border border-emerald-200 bg-emerald-50/70 px-4 py-3 text-sm text-emerald-900" data-tour="panel-features">
      <b>Panel: all {pc.features.length} features in this dataset.</b>
    </div>
  );
  return (
    <div className="mb-4 rounded-xl border border-amber-200 bg-amber-50/70 px-4 py-3 text-sm text-amber-900" data-tour="panel-features">
      <b>Panel: {pFound.length} of {pc.features.length} features in this dataset.</b>
      <div className="mt-1.5 flex flex-wrap items-center gap-1.5">Not found: {pMissing.map((f) => <span key={f} className="rounded border border-amber-300 bg-white px-1.5 py-0.5 font-mono text-xs text-amber-800 line-through">{f}</span>)}</div>
    </div>
  );
}

function StepFeatures({ cfg, set, onBack, onNext }) {
  if (cfg.mode === "compare_sets") return <StepFeatureSets cfg={cfg} set={set} onBack={onBack} onNext={onNext} />;
  if (cfg.mode === "panel") return <StepPanelFeatures cfg={cfg} set={set} onBack={onBack} onNext={onNext} />;
  const sel = new Set(cfg.selectedFeatures || FEATURES_ALL);
  const commit = (arr) => set({ selectedFeatures: arr, featureMode: modeFromSelection(arr) });
  const toggle = (f) => { const s = new Set(sel); s.has(f) ? s.delete(f) : s.add(f); commit([...s]); };
  const setAll = (list, add) => { const s = new Set(sel); list.forEach((f) => (add ? s.add(f) : s.delete(f))); commit([...s]); };
  const pc = cfg.panelCohort;
  const what = "Panel";
  const pFound = pc ? pc.features.filter((f) => FEATURES_ALL.includes(f)) : [];
  const groups = pFound.length ? [["panel", what, pFound]] : featureGroups();
  return (
    <StepShell icon={<FileSpreadsheet size={14} />} step={`Step ${sNo("features")} · Features`} title="Select features"
      subtitle="Train on all measurements, a preset group, or a custom selection. Search and tick the features to include."
      onBack={onBack} onNext={onNext} nextDisabled={sel.size === 0} disabledMessage="Select at least one feature.">
      {pc && <PanelFeaturesNote pc={pc} />}
      <div data-tour="feat-presets">
        <GroupChips label="Include" groups={groups} selected={sel} onSet={setAll}
          titleOn={featureChipTitle(false)} titleOff={featureChipTitle(true)} />
      </div>
      <div data-tour="feat-list"><FeatureChecklist selected={sel} onToggle={toggle} onSetAll={setAll} initSelOnly={!!pc && pFound.length > 0} /></div>
      <div className="mt-3 rounded-lg bg-slate-50 px-4 py-3 text-sm text-ink-soft" data-tour="feat-count">
        Training on <b>{sel.size.toLocaleString("en-US")}</b> of {FEATURES_ALL.length.toLocaleString("en-US")} features ({pFound.length && pFound.length === sel.size && pFound.every((f) => sel.has(f)) ? what.toLowerCase() : selectionName(sel)}).
      </div>
      <p className="mt-2 px-1 text-xs text-ink-faint">{FEATURE_CHIP_NOTE}</p>
    </StepShell>
  );
}

// Features step of an optimal panel search: up to PANEL_MAX candidate features, from a preset group, a
// consensus of earlier Results, a pasted list or a custom selection. Continue is refused above the cap.
function StepPanelFeatures({ cfg, set, onBack, onNext }) {
  const sel = new Set(cfg.selectedFeatures || FEATURES_ALL);
  const commit = (arr) => set({ selectedFeatures: arr, featureMode: modeFromSelection(arr) });
  const toggle = (f) => { const s = new Set(sel); s.has(f) ? s.delete(f) : s.add(f); commit([...s]); };
  const setAll = (list, add) => { const s = new Set(sel); list.forEach((f) => (add ? s.add(f) : s.delete(f))); commit([...s]); };
  const [block, setBlock] = useState(false);
  const [paste, setPaste] = useState(null);
  const known = new Set(FEATURES_ALL);
  const pasted = (paste || "").split(/[\s,;]+/).map((x) => x.trim()).filter(Boolean);
  const found = [...new Set(pasted.filter((x) => known.has(x)))];
  const over = sel.size > PANEL_MAX;
  const pc = cfg.panelCohort;
  const pFound = pc ? pc.features.filter((f) => known.has(f)) : [];
  const earlier = pc ? [] : [["consensus", "Consensus · earlier Results", (cfg.panelConsensus || []).filter((f) => known.has(f))]];
  const groups = pFound.length ? [["panel", "Panel", pFound]] : [...featureGroups(), ...earlier.filter(([, , l]) => l.length)];
  const eq = (l) => l.length === sel.size && l.every((f) => sel.has(f));
  const source = pFound.length && eq(pFound) ? "panel" : eq(FEATURES_ALL) ? "all features" : earlier[0]?.[2].length && eq(earlier[0][2]) ? "consensus from earlier Results" : "custom selection";
  return (
    <StepShell icon={<FileSpreadsheet size={14} />} step={`Step ${sNo("features")} · Features`} title="Select candidate features"
      subtitle={`Choose up to ${PANEL_MAX} candidates for the panel search from a preset group, features from earlier Results, or ${cfg.panelConsensus?.length ? "a consensus from earlier Results" : "a custom selection"}. Search and tick the features to include.`}
      onBack={onBack} onNext={() => (over ? setBlock(true) : onNext())} nextDisabled={sel.size === 0} disabledMessage="Select at least one feature.">
      {pc && <PanelFeaturesNote pc={pc} />}
      <div data-tour="feat-presets" className="flex flex-wrap items-start gap-1.5">
        <GroupChips label="Include" groups={groups} selected={sel} onSet={setAll}
          titleOn={featureChipTitle(false)} titleOff={featureChipTitle(true)} />
        {earlier.filter(([, , l]) => !l.length).map(([k, lbl]) => (
          <button key={k} disabled title="Available after an earlier analysis of this dataset in this session"
            className="mb-2 cursor-not-allowed rounded-lg border border-slate-200 px-2.5 py-1 text-xs font-medium text-ink-faint">{lbl}</button>
        ))}
        <button onClick={() => setPaste(paste == null ? "" : null)} aria-pressed={paste != null}
          className="mb-2 rounded-lg border border-slate-300 px-2.5 py-1 text-xs font-medium text-ink-soft transition hover:border-brand/40 hover:text-brand-700">Paste a list</button>
      </div>
      {paste != null && (
        <div className="mb-3 rounded-xl border border-slate-200 bg-white p-3">
          <textarea value={paste} onChange={(e) => setPaste(e.target.value)} rows={3} placeholder="Feature names, one per line or separated by commas"
            className="w-full rounded-lg border border-slate-300 px-3 py-2 font-mono text-xs outline-none focus:border-brand focus:ring-2 focus:ring-brand/25" />
          <div className="mt-2 flex flex-wrap items-center gap-2 text-xs text-ink-soft">
            <span>{found.length} of {pasted.length} name{pasted.length === 1 ? "" : "s"} found in the data</span>
            <Button size="sm" variant="subtle" disabled={!found.length} onClick={() => { commit(found); setPaste(null); }}>Use these {found.length}</Button>
          </div>
        </div>
      )}
      <div data-tour="feat-list"><FeatureChecklist selected={sel} onToggle={toggle} onSetAll={setAll} initSelOnly={pFound.length > 0} /></div>
      <div className={`mt-3 rounded-lg px-4 py-3 text-sm ${over ? "bg-red-50 text-red-800" : "bg-slate-50 text-ink-soft"}`} data-tour="feat-count">
        Searching <b>{sel.size.toLocaleString("en-US")}</b> of {FEATURES_ALL.length.toLocaleString("en-US")} features ({source}) · <b>{sel.size.toLocaleString("en-US")}</b> / {PANEL_MAX} maximum
        <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-slate-200"><div className={`h-full rounded-full ${over ? "bg-red-500" : "bg-brand"}`} style={{ width: `${Math.min(100, (100 * sel.size) / PANEL_MAX)}%` }} /></div>
      </div>
      <p className="mt-2 px-1 text-xs text-ink-faint">Pick a chip to add that whole group to the selection, and pick it again to remove it. Untick a row to exclude a single feature. Candidates from earlier Results were ranked on all samples.</p>
      <WarningDialog open={block} tone="blocking" title={`Too many candidate features (${sel.size.toLocaleString("en-US")} of ${PANEL_MAX})`}
        cancelLabel="Back to the feature list" confirmLabel="Choose another analysis type"
        onClose={() => setBlock(false)} onConfirm={() => { setBlock(false); onBack(); }}>
        Optimal panel search can search <b>at most {PANEL_MAX} features</b>. Remove {(sel.size - PANEL_MAX).toLocaleString("en-US")} feature{sel.size - PANEL_MAX === 1 ? "" : "s"} here, or go back and choose another analysis type.
        <div className="mt-2.5 rounded-lg bg-brand-50/70 px-3 py-2 text-brand-800">We suggest <b>Compare algorithms</b> on all features, then the link on its Consensus tab.</div>
      </WarningDialog>
    </StepShell>
  );
}

// Maps a feature selection to its preset mode name ("all", "lipids" or "clinical").
function modeFromSelection(sel) {
  const s = new Set(sel);
  const eq = (arr) => arr.length === s.size && arr.every((f) => s.has(f));
  if (eq(FEATURES_ALL)) return "all";
  if (eq(LIPID_FEATURES)) return "lipids";
  if (eq(CLINICAL_COLS)) return "clinical";
  return "all";
}

// Features step for comparing sets: builds feature set A and set B side by side.
function StepFeatureSets({ cfg, set, onBack, onNext }) {
  const toggle = (key, f) => {
    const cur = new Set(cfg[key] || []); cur.has(f) ? cur.delete(f) : cur.add(f); set({ [key]: [...cur] });
  };
  const setAll = (key, list, add) => {
    const cur = new Set(cfg[key] || []); list.forEach((f) => (add ? cur.add(f) : cur.delete(f))); set({ [key]: [...cur] });
  };
  const A = new Set(cfg.setA || []), B = new Set(cfg.setB || []);
  const valid = A.size > 0 && B.size > 0;

  const identical = valid && A.size === B.size && [...A].every((f) => B.has(f));

  const column = (key, labelKey) => {
    const sel = new Set(cfg[key] || []);
    return (
      <div data-tour={key === "setA" ? "featset-a" : "featset-b"} className="rounded-xl border border-slate-200 p-4">
        <div data-tour={`${key}-name`}>
          <Field label={`Set ${key === "setA" ? "A" : "B"} name`} required
            error={!(cfg[labelKey] || "").trim() ? "Give this set a name." : (cfg[key] || []).length === 0 ? "Add at least one feature." : undefined}>
            <input className="h-10 w-full rounded-lg border border-slate-300 px-3 text-sm"
              value={cfg[labelKey]} onChange={(e) => set({ [labelKey]: e.target.value })} />
          </Field>
        </div>
        <div data-tour={`${key}-presets`} className="my-2">
          <GroupChips label="Include" groups={featureGroups()} selected={sel} onSet={(list, add) => setAll(key, list, add)}
            titleOn={featureChipTitle(false)} titleOff={featureChipTitle(true)} />
        </div>
        <div data-tour={`${key}-list`}><FeatureChecklist selected={sel} onToggle={(f) => toggle(key, f)} onSetAll={(list, add) => setAll(key, list, add)} /></div>
        <div className="mt-2 text-xs text-ink-faint">{sel.size.toLocaleString("en-US")} of {FEATURES_ALL.length.toLocaleString("en-US")} features selected ({selectionName(sel)})</div>
      </div>
    );
  };

  return (
    <StepShell icon={<FileSpreadsheet size={14} />} step={`Step ${sNo("features")} · Feature sets`} title="Define two feature sets"
      subtitle="Build the two sets to compare. Each is evaluated across your models and seeds, then compared with a paired Wilcoxon test. Use the presets or search to assemble a set."
      onBack={onBack} onNext={onNext} nextDisabled={!valid || identical}
      disabledMessage={identical ? "Set A and Set B contain exactly the same features, so there is nothing to compare. Change at least one feature in either set." : "Each set needs at least one feature."}>
      {identical && (
        <div className="mb-3 flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-800" role="alert">
          <AlertTriangle size={16} className="mt-0.5 shrink-0" />
          <span>Set A and Set B contain the same {A.size.toLocaleString("en-US")} features, so there is nothing to compare.
            {!CLINICAL_COLS.length && " This dataset has no clinical columns, so the default sets (omics only vs all features) are identical."}
            {" "}Change at least one feature in either set.</span>
        </div>
      )}
      <div className="grid gap-4 md:grid-cols-2">
        {column("setA", "setALabel")}
        {column("setB", "setBLabel")}
      </div>
      <p className="mt-3 px-1 text-xs text-ink-faint">{FEATURE_CHIP_NOTE} Rename Set A and Set B to describe them, e.g. Clinical only and Omics only.</p>
    </StepShell>
  );
}

// ---- Models step ----

// Models step: pick one algorithm, or several to compare.
function StepModels({ cfg, set, onBack, onNext }) {
  const panel = cfg.mode === "panel";
  const single = cfg.mode === "single" || panel;
  const survival = cfg.task === "survival";
  const noun = survival ? "survival model" : "algorithm";
  const base = survival ? MODELS_SURV : MODELS.filter((m) => !m.advanced);
  const adv = survival ? [] : MODELS.filter((m) => m.advanced);
  const anyAdvSelected = adv.some((m) => cfg.models.includes(m.id));
  const [showMore, setShowMore] = useState(anyAdvSelected);
  const open = showMore || anyAdvSelected;
  const toggle = (id) => {
    if (MODELS.find((m) => m.id === id)?.unavailable) return;
    if (single) {
      if (cfg.models[0] === id) return;
      return set({ models: [id], tuneParams: {} });
    }
    const has = cfg.models.includes(id);
    const next = byCardOrder(has ? cfg.models.filter((m) => m !== id) : [...cfg.models, id], cfg.task);
    if (!next.length) return;
    set({ models: next, tuneParams: {} });
  };

  const tooFew = !single && cfg.mode === "compare_models" && cfg.models.length < 2;
  const models = open ? [...base, ...adv] : base;
  return (
    <StepShell icon={<Settings2 size={14} />} step={`Step ${sNo("models")} · ${single ? "Model" : "Models"}`}
      title={panel ? "Choose the estimator" : single ? (survival ? "Select Survival Model" : "Select Algorithm") : (survival ? "Select Survival Models to Compare" : "Select Algorithms to Compare")}
      subtitle={panel
        ? `Scores each panel with cross-validation on the discovery samples, using the estimator's preset settings without tuning.`
        : single
        ? "Evaluated with nested cross-validation. Hyperparameters are auto-tuned in the inner loop."
        : "Every model is trained on the same data, seeds, and folds, then compared side by side."}
      onBack={onBack} onNext={onNext} nextDisabled={!cfg.models.length || tooFew}
      disabledTitle="Select at least two models" disabledMessage={`Algorithm comparison needs two or more models. Select another ${noun} before continuing.`}>
      <div className="grid gap-2.5" data-tour="models-cards">
        {models.map((m) => (
          <ChoiceCard key={m.id} selected={cfg.models.includes(m.id)} title={m.name}
            blurb={m.unavailable ? `${m.blurb} ${m.unavailable}` : m.blurb} badge={m.unavailable ? "Coming later" : null}
            onClick={() => toggle(m.id)} />
        ))}
      </div>
      {!survival && (
        <button data-tour="models-more" onClick={() => setShowMore((s) => !s)}
          className="mt-3 inline-flex items-center gap-1.5 text-sm font-semibold text-brand-700 hover:underline">
          <ChevronDown size={16} className={`transition-transform ${open ? "rotate-180" : ""}`} />
          {open ? "Hide advanced algorithms" : "Show 5 more algorithms (XGBoost, LightGBM, CatBoost, Neural Net, Elastic Net)"}
        </button>
      )}
      {!single && <div className="mt-3 text-sm text-ink-faint" data-tour="models-count">{cfg.models.length} {noun}(s) selected.</div>}
    </StepShell>
  );
}

// ---- Explanations step ----

// Explanations step: enable SHAP and/or LIME and choose how many features to explain.
function StepExplain({ cfg, set, onBack, onNext }) {
  const survival = cfg.task === "survival";

  const explainAll = cfg.explainAll !== false;
  const nFeat = Math.max(1, cfg.mode === "compare_sets" ? new Set([...(cfg.setA || []), ...(cfg.setB || [])]).size : (cfg.selectedFeatures || FEATURES_ALL).length);
  const [topDraft, setTopDraft] = useState(String(cfg.topK));
  return (
    <StepShell icon={<BarChart3 size={14} />} step={`Step ${sNo("explain")} · Explanation settings`} title={cfg.mode === "panel" ? "Explain the panels" : "Explain the predictions"}
      subtitle={cfg.mode === "panel"
        ? `Explanations are computed after the search for the recommended panel, and for any other panel of the Pareto front you analyze, from its predictions on the held-out samples. They are not used during the search.`
        : survival
        ? "Attribute the predicted risk score to features with SHAP. (LIME is designed for classification and is not offered for survival models.)"
        : "Add feature-attribution views. SHAP and LIME are complementary: SHAP shows each feature's effect across all samples, while LIME explains one prediction at a time."}
      onBack={onBack} onNext={onNext}>
      <div className="grid gap-2.5" data-tour="shap-choice">
        <ChoiceCard selected={cfg.shap} title="SHAP explanations"
          blurb={survival
            ? "SHAP attributes the predicted risk to each feature using Shapley values from cooperative game theory, summarized across patients as a beeswarm."
            : cfg.task === "multiclass"
              ? "SHAP attributes each prediction to its features using Shapley values from cooperative game theory, for every class, summarized as each feature's mean |SHAP| stacked by class."
              : "SHAP attributes each prediction to its features using Shapley values from cooperative game theory, summarized across all samples as a beeswarm."}
          onClick={() => set({ shap: !cfg.shap })} />
        {!survival && (
          <ChoiceCard selected={cfg.lime} title="LIME explanations"
            blurb="Local Interpretable Model-agnostic Explanations. Explains individual held-out predictions, showing which feature conditions drove each one."
            onClick={() => set({ lime: !cfg.lime })} />
        )}
      </div>
      {(cfg.shap || cfg.lime) && cfg.mode !== "panel" && (
        <div className="mt-4" data-tour="shap-topk">
          <div className="mb-1.5 text-sm font-semibold text-ink">Features to explain</div>
          <div>
            <SegTabs data-tour="explain-scope" className="w-fit" tabs={[["all", "All features"], ["limit", "Limit to top features"]]} value={explainAll ? "all" : "limit"}
              onChange={(v) => set({ explainAll: v === "all" })} />
            {!explainAll && (
              <label className="mt-3 flex items-center gap-2 text-sm text-ink">
                Top
                <input data-tour="explain-topn" type="number" min={1} max={nFeat} value={topDraft} aria-label="Number of top features to explain"
                  onChange={(e) => {
                    setTopDraft(e.target.value);
                    const v = Math.round(+e.target.value);
                    if (e.target.value !== "" && v >= 1) set({ topK: Math.min(nFeat, v) });
                  }}
                  onBlur={() => setTopDraft(String(cfg.topK))}
                  className="tnum h-9 w-24 rounded-lg border border-slate-300 bg-white px-2 text-sm outline-none focus:border-brand focus:ring-2 focus:ring-brand/25" />
                features
              </label>
            )}
            <div className="mt-1.5 text-xs text-ink-faint">
              {explainAll
                ? `Every predictor (${nFeat}) is explained. The results can still show just the top ones.`
                : `Only the top features by importance are explained (1 to ${nFeat}).`}
            </div>
          </div>
        </div>
      )}
    </StepShell>
  );
}

// ---- Validation step ----

// Preset choices for the outer split count and the inner tuning CV.
const OUTER_OPTS = [[5, "5-fold"], [3, "3-fold"], [10, "10-fold"]];
const INNER_OPTS = [[5, "5-fold"], [10, "10-fold"], ["loocv", "LOOCV"], ["none", "None"]];
// Whether a fold value is one of the preset options.
const isPresetOuter = (v) => OUTER_OPTS.some(([k]) => k === v);
const isPresetInner = (v) => INNER_OPTS.some(([k]) => k === v);

// Bar chart of samples per class with the largest-to-smallest class ratio.
function ClassBalanceBar({ classes }) {
  const total = classes.reduce((s, c) => s + c.n, 0) || 1;
  const maxN = Math.max(1, ...classes.map((c) => c.n));
  const ratio = maxN / Math.max(1, Math.min(...classes.map((c) => c.n)));
  const H = 170;
  return (
    <div>
      <div className="flex items-end justify-center gap-8" style={{ height: H + 34 }}>
        {classes.map((c) => (
          <div key={c.name} className="flex w-20 flex-col items-center justify-end">
            <div className="tnum text-sm font-semibold text-ink">{c.n}</div>
            <div className="w-14 rounded-t-md transition-all" style={{ height: Math.max(4, (c.n / maxN) * H), background: c.color }}
              title={`${c.name}: ${c.n} (${Math.round((c.n / total) * 100)}%)`} />
            <div className="mt-1.5 max-w-[5.5rem] truncate text-xs font-medium text-ink" title={c.name}>{c.name}</div>
            <div className="tnum text-[11px] text-ink-faint">{Math.round((c.n / total) * 100)}%</div>
          </div>
        ))}
      </div>
      <p className="mt-2 text-center text-xs text-ink-faint">Imbalance ratio {ratio.toFixed(1)}:1 (largest ÷ smallest class).</p>
    </div>
  );
}

// Stacked bars showing how many samples of each class go to training and test.
function ClassSplitBars({ ex, split, showTitle = true, classes: classesProp, names = ["Train", "Test"] }) {
  const classes = classesProp || multiclassClasses(ex);
  const trainCounts = classes.map((c) => (c.n > 1 ? Math.max(1, Math.min(c.n - 1, Math.ceil(c.n * split))) : c.n));
  const testCounts = classes.map((c, i) => Math.max(0, c.n - trainCounts[i]));
  const cols = [
    { name: "Overall", counts: classes.map((c) => c.n) },
    { name: names[0], counts: trainCounts },
    { name: names[1], counts: testCounts },
  ];
  const totals = cols.map((col) => col.counts.reduce((s, x) => s + x, 0));
  const maxTot = Math.max(1, ...totals);
  const H = 150;
  return (
    <div className="mt-4 rounded-xl border border-slate-200 bg-white p-4" data-tour="val-classsplit">
      {showTitle && <div className="mb-3 text-sm font-medium text-ink">Class imbalance (Overall · {names[0]} · {names[1]})</div>}
      <div className="flex items-end gap-6" style={{ height: H + 26 }}>
        {cols.map((col, ci) => {
          const tot = totals[ci] || 1;
          const colH = Math.max(6, (tot / maxTot) * H);
          return (
            <div key={col.name} className="flex w-20 flex-col items-center justify-end">
              <div className="flex w-14 flex-col overflow-hidden rounded-md" style={{ height: colH }}>
                {classes.map((c, i) => col.counts[i] > 0 && (
                  <div key={c.name} style={{ height: `${(col.counts[i] / tot) * 100}%`, background: c.color }}
                    title={`${col.name} · ${c.name}: ${col.counts[i]} (${Math.round((col.counts[i] / tot) * 100)}%)`}
                    className="flex items-center justify-center text-[10px] font-medium text-white">
                    {col.counts[i] / tot > 0.13 ? col.counts[i] : ""}
                  </div>
                ))}
              </div>
              <div className="mt-1.5 text-xs font-semibold text-ink">{col.name}</div>
              <div className="tnum text-[11px] text-ink-faint">n = {tot}</div>
            </div>
          );
        })}
        <div className="flex flex-col gap-1.5 self-center text-xs text-ink-soft">
          {classes.map((c) => (
            <span key={c.name} className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded" style={{ background: c.color }} /> {c.name}
            </span>
          ))}
        </div>
      </div>
      <p className="mt-2 text-xs text-ink-faint">Stratified split keeps each class's proportion (counts rounded up per class for training). Bar height reflects the split's sample count.</p>
    </div>
  );
}

// Validation step: outer splits, inner CV, training ratio, repeats and advanced tuning options.
// Validation step: the usual settings, or those of an optimal panel search.
function StepValidation(props) {
  return props.cfg.mode === "panel" ? <StepPanelValidation {...props} /> : <StepValidationMain {...props} />;
}

// Validation step of an optimal panel search: the discovery share (a held-out test set is always kept), the CV that scores
// each panel on the discovery samples, the random seed, and the NSGA2-CHS search settings. The estimator
// keeps its preset settings (no tuning).
function StepPanelValidation({ cfg, set, ex, onBack, onNext }) {
  const k = panelCv(cfg);
  const hold = panelHold(cfg);
  const dPct = Math.round(hold * 100);
  const [custom, setCustom] = useState(k !== "loocv" && ![5, 10].includes(k));
  const [open, setOpen] = useState(false);
  const s = panelSearchSettings(cfg);
  const setS = (patch) => set({ panelSearch: { ...s, ...patch } });
  const nCand = (cfg.selectedFeatures || FEATURES_ALL).length;
  const folds = k === "loocv" ? Math.max(1, Math.round(ex0(cfg) * hold)) : k;
  const on = "the discovery samples";
  const inp = "h-10 w-full rounded-xl border border-slate-300 bg-white px-3 text-sm outline-none focus:border-brand focus:ring-2 focus:ring-brand/25";
  const num = (key, label, hint, min, max, step = 1) => (
    <Field label={label} hint={hint}>
      <input type="number" min={min} max={max} step={step} value={s[key]} aria-label={label}
        onChange={(e) => setS({ [key]: e.target.value, preset: key === "N" || key === "G" ? "custom" : s.preset })}
        onBlur={() => setS({ [key]: Math.max(min, Math.min(max, Number(s[key]) || min)) })} className={inp} />
    </Field>
  );
  return (
    <StepShell icon={<Settings2 size={14} />} step={`Step ${sNo("validation")} · Validation`} title="Configure Validation Settings"
      subtitle="Set the share of samples held out for testing, the cross-validation that scores each panel and the random seed. More of each gives steadier estimates but takes longer to run." onBack={onBack} onNext={onNext}>
      <div className="mb-5" data-tour="panel-holdout">
        <Field label={`Discovery ratio: ${dPct}% discovery / ${100 - dPct}% held-out`}
          hint="A held-out test set is always kept. The search and the choice of the panel use the discovery samples only. The held-out samples are used once, at the end, to test the recommended panel and all candidates.">
          <RangeSlider min={0} max={100} step={5} value={dPct} aria-label="Discovery ratio"
            onChange={(e) => set({ panelSplit: Math.max(50, Math.min(90, +e.target.value)) / 100 })} />
          <div className="relative mt-1 h-4 text-[11px] text-ink-faint">
            {[0, 25, 50, 75, 100].map((t) => (
              <span key={t} className="tnum absolute" style={{ left: `${t}%`, transform: t === 0 ? "translateX(0)" : t === 100 ? "translateX(-100%)" : "translateX(-50%)" }}>{t}%</span>
            ))}
          </div>
        </Field>
      </div>
      <div className="grid gap-4 sm:grid-cols-2" data-tour="val-preset">
        <Field label="Panel scoring CV" hint={`Scores every candidate panel during the search, on ${on}. LOOCV = leave-one-out.`}>
          <div className="flex flex-wrap gap-1.5">
            {[5, 10].map((v) => <Toggle key={v} selected={!custom && k === v} onClick={() => { setCustom(false); set({ panelK: v }); }}>{v}-fold</Toggle>)}
            <Toggle selected={!custom && k === "loocv"} onClick={() => { setCustom(false); set({ panelK: "loocv" }); }}>LOOCV</Toggle>
            <Toggle selected={custom} onClick={() => { setCustom(true); if (k === "loocv" || [5, 10].includes(k)) set({ panelK: 3 }); }}>Custom</Toggle>
          </div>
          {custom && <input type="number" min={2} max={50} value={k === "loocv" ? 3 : k} aria-label="Custom number of folds"
            onChange={(e) => set({ panelK: Math.max(2, Math.min(50, Math.round(+e.target.value) || 2)) })} className={`mt-2 ${inp} w-28`} />}
        </Field>
        <Field label="Random seed" hint={`Sets the held-out split, the CV folds and the search. The same seed gives the same panel, and another seed may pick a different one.`}>
          <input type="number" min={1} value={cfg.panelSeed ?? 1} aria-label="Random seed"
            onChange={(e) => set({ panelSeed: e.target.value })} onBlur={() => set({ panelSeed: panelSeed(cfg) })} className={inp} />
        </Field>
      </div>
      {cfg.task !== "survival" && ex && (
        <ClassSplitBars ex={ex} split={hold} names={["Discovery", "Held-out"]}
          classes={cfg.task === "binary" ? ex.classes.map((c, i) => ({ name: c, color: QC_COLORS[i] || "#1E40AF", n: (ex.counts || {})[c] || 0 })) : undefined} />
      )}
      <div className="mt-5 rounded-xl border border-slate-200 bg-white" data-tour="panel-search-settings">
        <button onClick={() => setOpen((o) => !o)} className="flex w-full items-center justify-between gap-2 px-4 py-3 text-left">
          <span className="flex flex-wrap items-center gap-2 font-semibold text-ink"><Wand2 size={16} className="text-brand" /> Search settings (NSGA2-CHS)
            <span className="text-xs font-normal text-ink-faint">{PANEL_PRESETS[s.preset]?.label || "Custom"} · {s.N} panels × {s.G} generations</span></span>
          <ChevronDown size={18} className={`text-ink-faint transition-transform ${open ? "rotate-180" : ""}`} />
        </button>
        {open && (
          <div className="space-y-4 border-t border-slate-100 p-4">
            <p className="text-sm text-ink-soft">Settings for the NSGA2-CHS search on {on}. Higher effort explores more panels and takes longer.</p>
            <Field label="Optimization effort" hint="An exploratory search, not a guaranteed optimum. More effort explores more panels.">
              <div className="flex flex-wrap items-center gap-2">
                {Object.entries(PANEL_PRESETS).map(([id, v]) => <Toggle key={id} selected={s.preset === id} onClick={() => setS({ preset: id, N: v.N, G: v.G })}>{v.label}</Toggle>)}
                <span className="text-xs text-ink-soft">{s.N} panels × {s.G} generations · up to {(s.N * s.G * folds).toLocaleString("en-US")} model fits</span>
              </div>
            </Field>
            <div className="grid gap-4 sm:grid-cols-3">
              {num("N", "Population N", "Panels per generation. 20 to 100.", 20, 100)}
              {num("G", "Generations G", "10 to 100.", 10, 100)}
              <Field label="Early stopping" hint={s.early ? "On stops after 5 generations without improvement of the front." : "Off runs all G generations."}>
                <div className="flex gap-1.5"><Toggle selected={!s.early} onClick={() => setS({ early: false })}>Off</Toggle><Toggle selected={s.early} onClick={() => setS({ early: true })}>On</Toggle></div>
              </Field>
              {num("pc", "Crossover probability pc", "0 to 1.", 0, 1, 0.01)}
              {num("f", "Mutation frequency f", "0.25 to 4.", 0.25, 4, 0.25)}
              <Field label="Maximum panel size" hint={`All uses every candidate (${nCand}). Max sets a limit from 1 to ${nCand}.`}>
                <div className="flex items-center gap-1.5">
                  <Toggle selected={s.kmaxMode === "all"} onClick={() => setS({ kmaxMode: "all" })}>All</Toggle>
                  <Toggle selected={s.kmaxMode === "max"} onClick={() => setS({ kmaxMode: "max", kmax: s.kmax || Math.min(nCand, 10) })}>Max</Toggle>
                  <input type="number" min={1} max={nCand} disabled={s.kmaxMode !== "max"} value={s.kmaxMode === "max" ? s.kmax : ""} placeholder="e.g. 5" aria-label="Maximum panel size"
                    onChange={(e) => setS({ kmax: e.target.value })} onBlur={() => setS({ kmax: Math.max(1, Math.min(nCand, Math.round(+s.kmax) || 1)) })}
                    className={`${inp} w-24 disabled:bg-slate-50 disabled:text-ink-faint`} />
                </div>
              </Field>
            </div>
          </div>
        )}
      </div>
    </StepShell>
  );
}
// Samples in the dataset of a config (for the LOOCV fit count).
const ex0 = (cfg) => exampleFor(cfg)?.nSamples || 0;

function StepValidationMain({ cfg, set, ex, onBack, onNext }) {
  const clampFold = (v) => Math.max(2, Math.round(+v) || 2);
  const [outerCustom, setOuterCustom] = useState(!isPresetOuter(cfg.kouter));
  const [innerCustom, setInnerCustom] = useState(!isPresetInner(cfg.kinner));
  const [advOpen, setAdvOpen] = useState(false);
  const [tuningWarning, setTuningWarning] = useState(false);
  const budgetLabel = { grid: "Grid size (values per parameter)", random: "Random draws (n_iter)", bayes: "Optuna trials (n_trials)" }[cfg.tuneMethod] || "Parameter sets to try";
  const tunableParams = (mid) => ((cfg.task === "survival" ? TUNE_PARAMS_SURV : TUNE_PARAMS)[mid] || []).filter((p) => !p.startsWith("("));
  const selParams = (mid) => cfg.tuneParams?.[mid] ?? tunableParams(mid);
  const untunedModels = (cfg.models || []).filter((mid) => tunableParams(mid).length > 0 && selParams(mid).filter((p) => tunableParams(mid).includes(p)).length === 0);
  const modelLabel = (mid) => (MODELS.find((m) => m.id === mid) || MODELS_SURV.find((m) => m.id === mid) || {}).name || mid;
  const toggleParam = (mid, p) => {
    const cur = selParams(mid);
    const next = cur.includes(p) ? cur.filter((x) => x !== p) : [...cur, p];
    set({ tuneParams: { ...cfg.tuneParams, [mid]: next } });
  };
  const setAllParams = (mid, all) => set({ tuneParams: { ...cfg.tuneParams, [mid]: all ? tunableParams(mid) : [] } });

  const anyTuned = (cfg.models || []).some((mid) => selParams(mid).some((p) => tunableParams(mid).includes(p)));
  useEffect(() => {
    if (!anyTuned && cfg.kinner !== "none") { setInnerCustom(false); set({ kinner: "none" }); }
    else if (anyTuned && cfg.kinner === "none") set({ kinner: 5 });
  }, [anyTuned, cfg.kinner]); // eslint-disable-line react-hooks/exhaustive-deps
  const setInnerNone = () => {
    setInnerCustom(false);
    set({ kinner: "none", tuneParams: Object.fromEntries((cfg.models || []).map((mid) => [mid, []])) });
  };
  const setInnerTuned = (v) => {

    set(anyTuned ? { kinner: v } : { kinner: v, tuneParams: Object.fromEntries((cfg.models || []).map((mid) => [mid, tunableParams(mid)])) });
  };
  const handleNext = () => {
    if (untunedModels.length) {
      setTuningWarning(true);
      return;
    }
    onNext();
  };
  return (
    <StepShell icon={<Settings2 size={14} />} step={`Step ${sNo("validation")} · Validation`} title="Configure Validation Settings"
      subtitle="Set the cross-validation folds and repeats. More of each gives steadier estimates but takes longer to run."
      onBack={onBack} onNext={handleNext}>
      <div className="space-y-4" data-tour="val-preset">
        <Field label="Outer CV" hint="The outer loop estimates generalization performance: each fold is scored by a model that never saw it during training or tuning.">
          <div className="flex flex-wrap gap-2">
            {OUTER_OPTS.map(([v, lbl]) => (
              <Toggle key={v} selected={!outerCustom && cfg.kouter === v} onClick={() => { setOuterCustom(false); set({ kouter: v }); }}>{lbl}</Toggle>
            ))}
            <Toggle selected={outerCustom} onClick={() => { setOuterCustom(true); if (isPresetOuter(cfg.kouter)) set({ kouter: 4 }); }}>Custom</Toggle>
          </div>
          {outerCustom && (
            <input type="number" min={2} value={cfg.kouter} aria-label="Custom outer folds"
              className="mt-2 h-10 w-40 rounded-lg border border-slate-300 px-3 text-sm"
              onChange={(e) => set({ kouter: clampFold(e.target.value) })} />
          )}
        </Field>
        <Field label="Inner CV" hint="The inner loop selects hyperparameters within each outer training fold, keeping model tuning separate from evaluation (nested cross-validation). LOOCV = leave-one-out (K equals the training-set size).">
          <div className="flex flex-wrap gap-2">
            {INNER_OPTS.map(([v, lbl]) => (
              <Toggle key={v} selected={!innerCustom && cfg.kinner === v} onClick={() => { if (v === "none") { setInnerNone(); return; } setInnerCustom(false); setInnerTuned(v); }}>{lbl}</Toggle>
            ))}
            <Toggle selected={innerCustom} onClick={() => { setInnerCustom(true); if (isPresetInner(cfg.kinner)) setInnerTuned(4); }}>Custom</Toggle>
          </div>
          {cfg.kinner === "none" && (
            <div className="mt-2 flex gap-2 rounded-lg border border-amber-300 bg-amber-50 px-3 py-2 text-xs text-amber-900" data-tour="inner-none">
              <AlertTriangle size={14} className="mt-0.5 shrink-0" />
              <span>No hyperparameters are selected for tuning, so there is no inner loop. Models keep fixed settings and are evaluated by the outer loop only (non-nested cross-validation). Pick an inner CV option or tick a parameter under Advanced tuning settings to tune again.</span>
            </div>
          )}
          {innerCustom && (
            <input type="number" min={2} value={typeof cfg.kinner === "number" ? cfg.kinner : 4} aria-label="Custom inner folds"
              className="mt-2 h-10 w-40 rounded-lg border border-slate-300 px-3 text-sm"
              onChange={(e) => set({ kinner: clampFold(e.target.value) })} />
          )}
        </Field>
      </div>
      <div className="mt-4 grid gap-4 sm:grid-cols-2" data-tour="val-runs">
        <Field label={`Training ratio: ${Math.round(cfg.split * 100)}% train / ${100 - Math.round(cfg.split * 100)}% test`}>

          <RangeSlider min={0} max={100} step={5} value={Math.round(cfg.split * 100)}
            onChange={(e) => set({ split: Math.max(10, Math.min(90, +e.target.value)) / 100 })} />

          <div className="relative mt-1 h-4 text-[11px] text-ink-faint">
            {[0, 25, 50, 75, 100].map((t) => (
              <span key={t} className="tnum absolute" style={{ left: `${t}%`, transform: t === 0 ? "translateX(0)" : t === 100 ? "translateX(-100%)" : "translateX(-50%)" }}>{t}%</span>
            ))}
          </div>
        </Field>
        <Field label="Number of repeats (seeds)"
          hint={cfg.mode === "compare_sets" ? `The paired Wilcoxon test needs several seeds (6 or more recommended). Each seed adds a full ${cfg.kinner === "none" ? "" : "nested-"}CV run, computed in your browser.` : "Each repeat re-runs with a new random seed."}>
          <input type="number" min={1} value={cfg.nRepeats} className="h-10 w-full rounded-lg border border-slate-300 px-3 text-sm"
            onChange={(e) => set({ nRepeats: Math.max(1, Math.round(+e.target.value) || 1) })} />
        </Field>
      </div>

      {cfg.task !== "survival" && ex && (
        <ClassSplitBars ex={ex} split={cfg.split}
          classes={cfg.task === "binary" ? ex.classes.map((c, i) => ({ name: c, color: QC_COLORS[i] || "#1E40AF", n: (ex.counts || {})[c] || 0 })) : undefined} />
      )}

      <div className="mt-5 rounded-xl border border-slate-200 bg-white" data-tour="val-advanced">
        <button onClick={() => setAdvOpen((o) => !o)} className="flex w-full items-center justify-between gap-2 px-4 py-3 text-left">
          <span className="flex items-center gap-2 font-semibold text-ink"><Wand2 size={16} className="text-brand" /> Advanced tuning settings <span className="text-xs font-normal text-ink-faint">(optional)</span></span>
          <ChevronDown size={18} className={`text-ink-faint transition-transform ${advOpen ? "rotate-180" : ""}`} />
        </button>
        {advOpen && (
          <div className="space-y-4 border-t border-slate-100 p-4">
            <p className="text-sm text-ink-soft">{cfg.kinner === "none"
              ? <>No inner loop is set, so nothing is tuned and these settings are not used. Pick an inner CV above to tune again.</>
              : <>Every model&apos;s hyperparameters are tuned automatically inside the inner CV folds. Here you choose <b>how</b> that search runs.</>}</p>
            <Field label="Search method">
              <div className="flex flex-wrap gap-2">
                {TUNE_METHODS.map(([id, label]) => (
                  <Toggle key={id} selected={cfg.tuneMethod === id} onClick={() => set(bayesBudget(cfg, id))}>{label}</Toggle>
                ))}
              </div>
              <p className="mt-1.5 text-xs text-ink-faint">{TUNE_METHODS.find((m) => m[0] === cfg.tuneMethod)?.[2]}</p>
            </Field>
            <div className="grid gap-4 sm:grid-cols-2">
              <Field label={budgetLabel} hint="A larger search tunes better but takes longer.">
                <input type="number" min={2} value={cfg.tuneBudget} className="h-10 w-full rounded-lg border border-slate-300 px-3 text-sm"
                  onChange={(e) => set({ tuneBudget: Math.max(2, Math.round(+e.target.value) || 2) })} />
              </Field>
              <Field label="Search-space breadth" hint="How wide a range each parameter is searched over.">
                <div className="flex flex-wrap gap-2">
                  {[["default", "Default"], ["narrow", "Narrow"], ["wide", "Wide"]].map(([id, lbl]) => (
                    <Toggle key={id} selected={cfg.tuneSpace === id} onClick={() => set({ tuneSpace: id })}>{lbl}</Toggle>
                  ))}
                </div>
              </Field>
            </div>
            <div>
              <div className="mb-1.5 text-sm font-semibold text-ink">Parameters to tune <span className="font-normal text-ink-faint">: tick the ones the search should optimize</span></div>
              <div className="space-y-2.5">
                {cfg.models.length ? cfg.models.map((mid) => {
                  const all = tunableParams(mid), sel = selParams(mid);
                  return (
                    <div key={mid} className="rounded-lg border border-slate-200 p-3">
                      <div className="mb-2 flex items-center justify-between gap-2">
                        <span className="font-semibold text-ink">{modelLabel(mid)}</span>
                        {all.length > 0 && (
                          <span className="flex gap-3 text-xs">
                            <button onClick={() => setAllParams(mid, true)} className="font-medium text-brand-700 hover:underline">All</button>
                            <button onClick={() => setAllParams(mid, false)} className="font-medium text-brand-700 hover:underline">None</button>
                          </span>
                        )}
                      </div>
                      {all.length ? (
                        <>
                          <div className="flex flex-wrap gap-1.5">
                            {all.map((p) => {
                              const on = sel.includes(p);
                              return (
                                <button key={p} onClick={() => toggleParam(mid, p)}
                                  className={`rounded-lg border px-2.5 py-1 font-mono text-[11px] font-medium transition ${on ? "border-brand bg-brand text-white" : "border-slate-300 text-ink-soft hover:border-brand/40 hover:text-brand-700"}`}>{p}</button>
                              );
                            })}
                          </div>
                          <div className="mt-1.5 text-xs text-ink-faint">{sel.filter((p) => all.includes(p)).length} of {all.length} parameters selected{sel.filter((p) => all.includes(p)).length === 0 ? ", so this model won't be tuned" : ""}</div>
                        </>
                      ) : <div className="text-xs text-ink-faint">No hyperparameters to tune for this model.</div>}
                    </div>
                  );
                }) : <div className="text-sm text-ink-faint">Select a model first.</div>}
              </div>
            </div>
          </div>
        )}
      </div>
      <WarningDialog
        open={tuningWarning}
        title="Continue without selected tuning parameters?"
        confirmLabel="Continue anyway"
        cancelLabel="Review tuning"
        onConfirm={() => { setTuningWarning(false); onNext(); }}
        onClose={() => setTuningWarning(false)}
      >
        {untunedModels.map(modelLabel).join(", ")} has no tuning criteria selected. If you continue, these model settings will remain fixed for this run.{anyTuned ? "" : " Because no model is tuned, no inner loop is run (inner CV: None)."}
      </WarningDialog>
    </StepShell>
  );
}

// ---- Review step ----

// Review step: summary of data, analysis and validation settings before running.
function StepReview({ cfg, ex, onBack, onRun }) {
  const issue = targetIssue(cfg, ex);
  const nUsed = (cfg.selectedFeatures || FEATURES_ALL).length;
  const featTxt = cfg.mode === "compare_sets"
    ? `${cfg.setALabel} (${(cfg.setA || []).length}) vs ${cfg.setBLabel} (${(cfg.setB || []).length})`
    : `${nUsed.toLocaleString("en-US")} of ${FEATURES_ALL.length.toLocaleString("en-US")}${nUsed === FEATURES_ALL.length ? " (all)" : ""}`;
  const naLabel = {
    impute_knn: "KNN impute", impute_median: "median impute", drop_features: "drop features w/ NA",
    drop_samples: "drop samples w/ NA"
  }[cfg.na_action] || cfg.na_action;
  const noMissing = Number(ex?.dataCheck?.nMissing || 0) === 0;
  const nc = cfg.noncont || [];
  const ncLabel = !nc.length ? "none (all scaled)"
    : `${nc.length} column${nc.length === 1 ? "" : "s"} (${nc.slice(0, 4).join(", ")}${nc.length > 4 ? ", ..." : ""})`;
  const modelName = (m) => (MODELS.find((x) => x.id === m) || MODELS_SURV.find((x) => x.id === m) || {}).name || m;
  const taskName = TASKS.find((t) => t.id === cfg.task)?.name || cfg.task;
  const num = (v) => (v ?? 0).toLocaleString("en-US");

  const listN = (items) => items.map(([k, v]) => `${k} (${num(v)})`).join(", ").replace(/, ([^,]*)$/, " and $1");
  const sv = cfg.task === "survival" ? getSurvivalQC(ex)?.summary : null;
  const outcomeRows = cfg.task === "survival"
    ? [["Outcome", `${cfg.timeCol} (time) · ${cfg.eventCol} (event = ${cfg.eventValue ?? "1"})`],
       ["Events", sv ? `${num(sv.nEvents)} events, ${num(sv.nCensored)} censored (${Math.round(sv.censRate * 100)}%)` : "—"]]
    : cfg.task === "multiclass"
      ? [["Classes", listN(multiclassClasses(ex).map((c) => [c.name, c.n]))]]
      : [["Classes", listN([[cfg.pos, ex?.counts?.[cfg.pos]], [cfg.neg, ex?.counts?.[cfg.neg]]])]];

  const panel = cfg.mode === "panel";
  const pk = panelCv(cfg), ps = panelSearchSettings(cfg);
  const pCv = pk === "loocv" ? "LOOCV" : `${pk}-fold CV`;
  const sections = [
    ["Data", [
      ["Dataset", cfg.datasetName],
      ["Dimension", `${num(ex?.nSamples)} samples × ${num(ex?.nFeatures)} features`],
      ...outcomeRows,
      ["Missing values", noMissing ? "No missing" : naLabel],
      ["No scaling", ncLabel],
    ]],
    ...(cfg.panelCohort ? [["Cohort", [
      ["Panel", `${cfg.panelCohort.features.length} features${cfg.panelCohort.source === "consensus" ? " (consensus)" : ""} from ${cfg.panelCohort.discoveryName}`],
      ["Cohort", cfg.panelCohort.onDiscovery ? "discovery cohort · the features were chosen on these samples, so results are optimistic" : `new cohort · ${cfg.datasetName}`],
    ]]] : []),
    panel ? ["Analysis", [
      ["Prediction type", taskName],
      ["Analysis", "Optimal panel search (NSGA2-CHS)"],
      ["Candidates", `${nUsed} of ${FEATURES_ALL.length}${cfg.panelFromConsensus ? " (consensus)" : nUsed === FEATURES_ALL.length ? " (all)" : ""} · up to ${PANEL_MAX}`],
      ["Estimator", cfg.models.slice(0, 1).map(modelName).join("")],
      ["Explanations", [cfg.shap && "SHAP", cfg.lime && cfg.task !== "survival" && "LIME"].filter(Boolean).length ? `${[cfg.shap && "SHAP", cfg.lime && cfg.task !== "survival" && "LIME"].filter(Boolean).join(" + ")} · recommended and analyzed panels` : "off"],
    ]] : ["Analysis", [
      ["Prediction type", taskName],
      ["Analysis", MODES.find((m) => m.id === cfg.mode)?.name],
      ["Features used", featTxt],
      [cfg.mode === "single" ? "Model" : "Models", cfg.models.map(modelName).join(", ")],
      ["Explanations", [cfg.shap && "SHAP", cfg.lime && "LIME"].filter(Boolean).join(" + ") ? `${[cfg.shap && "SHAP", cfg.lime && "LIME"].filter(Boolean).join(" + ")} · ${cfg.explainAll !== false ? "all features" : `top ${cfg.topK}`}` : "off"],
    ]],
    panel ? ["Validation", [
      ["Held-out test set", `${Math.round(panelHold(cfg) * 100)}% discovery / ${100 - Math.round(panelHold(cfg) * 100)}% held-out · stratified`],
      ["Validation", `${pCv} on the discovery samples`],
      ["Search", `NSGA2-CHS · ${PANEL_PRESETS[ps.preset]?.label || "Custom"} (${ps.N} × ${ps.G})${ps.kmaxMode === "max" ? ` · up to ${ps.kmax} features` : ""} · knee of the Pareto front`],
      ["Random seed", String(panelSeed(cfg))],
    ]] : ["Validation", [
      ["Cross-validation", `${cfg.kouter} outer × ${cfg.kinner === "loocv" ? "LOOCV" : cfg.kinner === "none" ? "no" : `${cfg.kinner}`} inner · ${Math.round(cfg.split * 100)}% train`],
      ["Tuning", cfg.kinner === "none" ? "none · fixed settings" : `${(TUNE_METHODS.find((m) => m[0] === cfg.tuneMethod) || [, cfg.tuneMethod])[1]} · ${cfg.tuneBudget} sets · ${cfg.tuneSpace} space`],
      ["Repeats", `${cfg.nRepeats} run${cfg.nRepeats > 1 ? "s" : ""}`],
    ]],
  ];
  return (
    <StepShell icon={<CheckCircle2 size={14} />} step={`Step ${sNo("review")} · Review`} title="Review and run"
      subtitle="Confirm the configuration below, or go back to adjust any step." onBack={onBack} onNext={onRun} nextLabel={panel ? "Run panel search" : "Run analysis"} run
      nextDisabled={!!issue} disabledTitle={issue && `Fix the target first: ${issue.title.charAt(0).toLowerCase()}${issue.title.slice(1)}`} disabledMessage={issue && <>{issue.message} Go back to the <b>Target</b> step to change it.</>}>
      <div className="overflow-hidden rounded-xl border border-slate-200" data-tour="review-summary">
        {sections.map(([title, rows]) => (
          <section key={title} aria-label={title} data-tour={`review-${title.toLowerCase()}`}>
            <div className="border-y border-slate-100 bg-slate-50 px-4 py-1.5 text-[11px] font-bold uppercase tracking-wide text-ink-faint first:border-t-0">{title}</div>
            <div className="divide-y divide-slate-100">
              {rows.map(([k, v]) => (
                <div key={k} className="flex items-start justify-between gap-4 px-4 py-2.5">
                  <span className="shrink-0 text-sm text-ink-faint">{k}</span>
                  <span className="break-words text-right text-sm font-semibold text-ink">{v}</span>
                </div>
              ))}
            </div>
          </section>
        ))}
      </div>
    </StepShell>
  );
}

// ---- Results help text and guides ----

function Tex({ m }) {
  return <span className="whitespace-nowrap text-ink" dangerouslySetInnerHTML={{ __html: katex.renderToString(m, { throwOnError: false }) }} />;
}

// Plain-language explanations of the binary classification metrics.
const METRIC_HELP = {
  auc: "Area under the ROC curve. It measures how well the model discriminates between the two classes, from 0.5 (chance) to 1.0 (perfect).",
  auprc: "Area under the precision-recall curve. It measures how well the model identifies the positive class, from the positive-class prevalence (chance) to 1.0 (perfect).",
  bal: <>The mean of sensitivity and specificity, calculated as <Tex m={String.raw`\frac{\mathrm{Sensitivity}+\mathrm{Specificity}}{2}`} />, so both classes count equally. It ranges from 0.5 (chance) to 1.0 (perfect).</>,
  sen: <>The proportion of truly positive samples that the model predicts as positive (also called recall), calculated as <Tex m={String.raw`\frac{TP}{TP+FN}`} />, where <Tex m="TP" /> is the number of true positives and <Tex m="FN" /> the number of false negatives.</>,
  spe: <>The proportion of truly negative samples that the model predicts as negative, calculated as <Tex m={String.raw`\frac{TN}{TN+FP}`} />, where <Tex m="TN" /> is the number of true negatives and <Tex m="FP" /> the number of false positives.</>,
  acc: "Accuracy is the fraction of all samples the model predicts correctly. It is easy to read but can mislead when the groups are unequal: if 90% of samples belong to one class, always guessing that class already scores 90%, so read it together with balanced accuracy.",
  ppv: <>The proportion of samples predicted positive that are truly positive (also called precision), calculated as <Tex m={String.raw`\frac{TP}{TP+FP}`} />, where <Tex m="TP" /> is the number of true positives and <Tex m="FP" /> the number of false positives. It depends on the prevalence of the positive class.</>,
  npv: <>The proportion of samples predicted negative that are truly negative, calculated as <Tex m={String.raw`\frac{TN}{TN+FN}`} />, where <Tex m="TN" /> is the number of true negatives and <Tex m="FN" /> the number of false negatives. It depends on the prevalence of the positive class.</>,
  f1: <>The harmonic mean of precision and recall, calculated as <Tex m={String.raw`2\times\frac{\mathrm{Precision}\times\mathrm{Recall}}{\mathrm{Precision}+\mathrm{Recall}}`} />. It ranges from 0 to 1 and is high only when the model has both few false positives and few false negatives.</>,
};

// Short explanations of the multiclass summary metrics, with inline formulas.
const MC_METRIC_HELP = {
  ovr: <>Each class is evaluated in turn as the positive class, with all other classes together as the negative class. For class <Tex m={String.raw`k`} />, <Tex m={String.raw`TP`} /> is the number of samples of class <Tex m={String.raw`k`} /> predicted as <Tex m={String.raw`k`} />, <Tex m={String.raw`FN`} /> the samples of class <Tex m={String.raw`k`} /> predicted as another class, <Tex m={String.raw`FP`} /> the samples of other classes predicted as <Tex m={String.raw`k`} />, and <Tex m={String.raw`TN`} /> the samples of other classes not predicted as <Tex m={String.raw`k`} />.</>,
  senSpe: <>For each class <Tex m={String.raw`k`} />, sensitivity is the proportion of samples of class <Tex m={String.raw`k`} /> that are predicted as <Tex m={String.raw`k`} />, <Tex m={String.raw`\frac{TP}{TP+FN}`} />, and specificity is the proportion of samples of other classes that are not predicted as <Tex m={String.raw`k`} />, <Tex m={String.raw`\frac{TN}{TN+FP}`} />.</>,
  ppvNpv: <>For each class <Tex m={String.raw`k`} />, PPV is the proportion of samples predicted as <Tex m={String.raw`k`} /> that truly belong to class <Tex m={String.raw`k`} />, <Tex m={String.raw`\frac{TP}{TP+FP}`} />, and NPV is the proportion of samples not predicted as <Tex m={String.raw`k`} /> that truly belong to other classes, <Tex m={String.raw`\frac{TN}{TN+FN}`} />. Both depend on the prevalence of class <Tex m={String.raw`k`} />.</>,
  support: "The number of samples in each class. Metrics of small classes are less certain, as shown by their wider 95% confidence intervals.",
  macroAuprc: <>The mean of the one-vs-rest areas under the precision-recall curve of all classes, calculated as <Tex m={String.raw`\frac{1}{K}\sum_{k=1}^{K}\mathrm{AUPRC}_k`} />, where <Tex m="K" /> is the number of classes, so every class counts equally. For each class, chance is its prevalence, and 1.0 is perfect.</>,
  macroF1: <>The mean of the per-class F1-scores, calculated as <Tex m={String.raw`\frac{1}{K}\sum_{k=1}^{K}\mathrm{F1}_k`} />, where <Tex m="K" /> is the number of classes and each <Tex m={String.raw`\mathrm{F1}_k`} /> is the harmonic mean of the precision and recall of class <Tex m="k" />. It ranges from 0 to 1, and every class counts equally.</>,
  macroAuc: <>The mean of the one-vs-rest AUCs of all classes, calculated as <Tex m={String.raw`\frac{1}{K}\sum_{k=1}^{K}\mathrm{AUC}_k`} />, where <Tex m="K" /> is the number of classes, so every class counts equally. It ranges from 0.5 (chance) to 1.0 (perfect).</>,
};
// Multiclass balanced accuracy, with the chance level for K classes when the number of classes is given.
const mcBalHelp = (K) => <>The mean of the per-class sensitivities (recall), calculated as <Tex m={String.raw`\frac{1}{K}\sum_{k=1}^{K}\mathrm{Sensitivity}_k`} />, where <Tex m="K" /> is the number of classes, so every class counts equally. It ranges from <Tex m="1/K" /> (chance{K ? `, ${(1 / K).toFixed(2)} here` : ""}) to 1.0 (perfect).</>;

// Short explanations of the survival summary metrics, with inline formulas.
const SURV_METRIC_HELP = {
  calib: <>The slope <Tex m={String.raw`\beta`} /> of a Cox regression of the observed outcome on the model's linear predictor <Tex m={String.raw`\eta`} /> in the test data, <Tex m={String.raw`h(t \mid \eta) = h_0(t)\,e^{\beta\eta}`} />. A slope of 1.0 indicates well-calibrated risks, below 1 the predicted risks are too extreme, and above 1 they are too moderate. It is not available for the random survival forest, which has no linear predictor.</>,
  iAuc: <>The time-dependent AUC averaged over follow-up, with each time weighted by the drop in the Kaplan-Meier survival curve, calculated as <Tex m={String.raw`\frac{\sum_j \mathrm{AUC}(t_j)\,[\hat S(t_{j-1})-\hat S(t_j)]}{1-\hat S(t_{\max})}`} />, where <Tex m={String.raw`\hat S`} /> is the Kaplan-Meier estimate. Times with more events therefore count more. It ranges from 0.5 (chance) to 1.0 (perfect).</>,
  ibs: <>The Brier score averaged over follow-up, calculated as <Tex m={String.raw`\frac{1}{t_{\max}-t_{\min}}\int_{t_{\min}}^{t_{\max}}\mathrm{BS}(t)\,dt`} />, where <Tex m={String.raw`\mathrm{BS}(t)`} /> is the Brier score at time <Tex m="t" />. It summarizes both discrimination and calibration of the predicted survival probabilities. It ranges from 0 (perfect) upward, and lower is better.</>,
  cIndex: <>Harrell's concordance index, the proportion of comparable patient pairs in which the patient with the higher predicted risk has the event first, calculated as <Tex m={String.raw`\frac{\text{concordant pairs}}{\text{comparable pairs}}`} />. It ranges from 0.5 (chance) to 1.0 (perfect) and is the survival counterpart of the AUC.</>,
};

// AUC ranges with their qualitative labels and colors.
const AUC_BANDS = [
  ["≥ 0.90", "Excellent", "#16a34a"],
  ["0.80 – 0.90", "Very good", "#0d9488"],
  ["0.70 – 0.80", "Good", "#ca8a04"],
  ["0.60 – 0.70", "Acceptable", "#ea580c"],
  ["< 0.60", "Poor", "#dc2626"],
];

// Metric terms of the results guide per task, shared by the guide panels and the AI assistant.
const BINARY_GUIDE_ITEMS = [["AUC", METRIC_HELP.auc], ["AUPRC", METRIC_HELP.auprc], ["Balanced accuracy", METRIC_HELP.bal], ["Sensitivity / Recall", METRIC_HELP.sen], ["Specificity", METRIC_HELP.spe], ["Precision (PPV)", METRIC_HELP.ppv], ["NPV", METRIC_HELP.npv], ["F1-score", METRIC_HELP.f1]];
const MC_GUIDE_ITEMS = () => [
  ["One-vs-rest", MC_METRIC_HELP.ovr],
  ["Macro-AUC", MC_METRIC_HELP.macroAuc],
  ["Balanced accuracy", mcBalHelp()],
  ["Macro-F1", MC_METRIC_HELP.macroF1],
  ["Sensitivity and specificity", MC_METRIC_HELP.senSpe],
  ["PPV / NPV (predictive values)", MC_METRIC_HELP.ppvNpv],
  ["Macro-AUPRC", MC_METRIC_HELP.macroAuprc],
  ["Support (n)", MC_METRIC_HELP.support],
];
const SURV_GUIDE_ITEMS = [
  ["C-index (concordance)", SURV_METRIC_HELP.cIndex],
  ["Kaplan–Meier", "The estimated probability of remaining event-free over time, accounting for censored patients. Here, patients are split at the median predicted risk into a low-risk and a high-risk group."],
  ["Log-rank p", "The p-value of the log-rank test comparing survival between the low-risk and high-risk groups. A small p-value (for example, below 0.05) indicates that the groups differ in survival."],
  ["Hazard ratio (HR)", "The ratio of the event rates between two groups or per 1 SD increase of a feature. HR = 2 means twice the event rate, HR = 0.5 half the event rate, and HR = 1 no difference. An effect is not statistically significant when its 95% confidence interval includes 1."],
  ["Integrated Brier score", SURV_METRIC_HELP.ibs],
  ["Calibration slope", SURV_METRIC_HELP.calib],
  ["Integrated AUC", SURV_METRIC_HELP.iAuc],
];
const setsGuideItems = (cfg, metric) => [
  [metric, cfg.task === "survival" ? SURV_METRIC_HELP.cIndex : cfg.task === "multiclass" ? MC_METRIC_HELP.macroAuc : METRIC_HELP.auc],
  ["Paired Wilcoxon test", "A non-parametric test of whether one feature set consistently performs better than the other across runs, comparing the two sets run by run on the same data splits. A p-value below 0.05, the commonly used threshold, indicates a statistically significant difference between the sets."],
  ["Box plot", "The box spans the interquartile range with the median as a line, the whiskers reach the minimum and maximum, and each dot is one run."],
  ["Importance per set", "The features each model relies on most within each feature set, to see whether the additional features bring new signal."],
];

// With four or more models the UpSet plot is shown before the Venn diagram.
const upsetFirst = (n) => n >= 4;
const overlapKind = (n) => (n > 4 ? "UpSet" : "Venn / UpSet");
const consensusTitle = (n) => `Consensus & ${overlapKind(n)}`;
const upsetHelp = (what, who) => `In the UpSet plot, ${who} names are listed on the left, and each column of dots below the bars represents one combination of ${who}s: filled dots mark the ${who}s included, joined by a line, and gray dots mark the ${who}s not included. The bar above each column shows the number of ${what} selected by exactly that combination of ${who}s. The bars on the right show the total number of ${what} selected by each ${who} (set size).`;
// Help text for the consensus overlap view (Venn for 2-4 sets, UpSet always).
const consensusHelp = (n, what = "features", who = "model") => [
  `Each ${who} contributes its top-ranked ${what}, set with the Top N or Top % control.`,
  n > 4 ? "" : `In the Venn diagram, each shape represents one ${who}, and the numbers in the overlapping regions are the ${what} shared by those ${who}s.`,
  upsetHelp(what, who),
  n > 4 ? `With more than four ${who}s, only the UpSet plot is shown.` : "",
  `${what.charAt(0).toUpperCase()}${what.slice(1)} selected by at least the number of ${who}s set in Model agreement are listed as consensus biomarkers, with the number of ${who}s that selected each one.`,
].filter(Boolean).join(" ");

// Headline metric per prediction task.
const TASK_METRIC = { binary: "AUC", multiclass: "macro-AUC", survival: "C-index" };
// Guide text explaining how to read the results for the current analysis mode.
function modeGuide(cfg, nModels = 1) {
  const metric = TASK_METRIC[cfg.task] || "AUC";
  const unit = cfg.task === "survival" ? "patients" : "samples";
  const runs = "Each run uses a different random split of the data. The ± value and the distribution plot show how much the performance varies between splits.";
  if (cfg.mode === "compare_sets") return {
    title: "Feature-set comparison",
    lead: `Each model was trained twice in every run, once on ${cfg.setALabel || "set A"} and once on ${cfg.setBLabel || "set B"}, using the same data splits. The aim is to test whether one feature set predicts better.`,
    items: [
      ["Paired by run", `Both sets use the same training and test ${unit} in each run, so the difference in ${metric} between them reflects the effect of the features.`],
      [`Δ ${metric} (A − B)`, `The median of the paired differences across runs. Positive values favor ${cfg.setALabel || "set A"} and negative values favor ${cfg.setBLabel || "set B"}. Consider its size as well as its sign.`],
      ["Paired Wilcoxon test", "Tests whether one set consistently performs better across runs. A p-value below 0.05, the commonly used threshold, indicates a statistically significant difference."],
      ["Full results per set", "Click a set's name at the top to open its full results with every metric and plot."],
    ],
  };
  if (cfg.mode === "panel") {
    const p = getStoredResults()?.panel || {};
    const n = (cfg.selectedFeatures || FEATURES_ALL).length;
    const k = p.kcv === "loocv" ? "leave-one-out" : `${p.kcv ?? 5}-fold`;
    const dP = Math.round((p.hold || 0.7) * 100);
    return {
      title: "Optimal panel search",
      lead: `The ${unit} were split once, stratified, into ${dP}% discovery and ${100 - dP}% held-out. NSGA2-CHS searched the ${n} candidate features for the smallest panels that keep a high ${metric}, scoring every panel by ${k} cross-validation on the discovery ${unit} only, using the estimator's preset settings without tuning. The knee of the Pareto front is the recommended panel. The recommended panel and all candidates were then fitted on the discovery ${unit} and tested once on the held-out ${unit} for the result boxes and the other result views.`,
      items: [
        ["Pareto front", `The best panel found for each size. Adding features raises the ${metric} less and less, and the knee, farthest above the line joining the smallest and the largest panel, is where adding features stops paying off. The green line shows each panel's ${metric} on the held-out ${unit}. It is reported only and never chooses a panel.`],
        ["Recommended and selected", "The knee is the recommended panel. Click another row of the Pareto front table to select it and Analyze this panel: the result boxes and every result view then show that panel. Analyze the selected panel in a new run studies it further."],
        ["All candidates (reference)", `Use the tabs above the result boxes to compare the selected panel with all ${n} candidates. A panel that comes close to the reference with far fewer features is what the search looks for.`],
        ["Discovery and held-out scores", `The cross-validated scores on the Pareto front come from the search on the discovery ${unit}, so they are optimistic. The held-out scores were never used to choose the panel, so they are a fairer estimate. With few held-out ${unit} they vary a lot, so confirm the panel on an independent cohort.`],
        ...(cfg.panelFromConsensus ? [["Candidates from a consensus", "The candidates were the consensus features of an earlier analysis of these samples, which inflates the scores further."]] : []),
        ["An exploratory search", "A genetic algorithm explores many panels but does not guarantee the best one. Another seed or more search effort may find a different panel."],
      ],
    };
  }
  if (cfg.mode === "compare_models" && nModels >= 2) return {
    title: "Algorithm comparison",
    lead: `${nModels} algorithms were trained and tested on the same data splits, so their results are directly comparable. The result boxes show one model at a time, starting with the one with the highest ${metric}. Use the model tabs to switch.`,
    items: [
      ["Leading model", `The model with the highest ${metric}. If its lead is smaller than the variation across runs, the models perform similarly, and the simpler model may be preferred.`],
      ["Importance across models", "Each algorithm measures importance on its own scale, so compare which features rank highest rather than the bar lengths."],
      ["Consensus biomarkers", "Features selected among the top features by at least the number of models set in Model agreement. Agreement across different algorithms is stronger evidence than the ranking of one model."],
      ["Runs", runs],
    ],
  };
  return {
    title: cfg.featureSet ? `Full results for ${cfg.featureSet === "A" ? (cfg.setALabel || "Set A") : (cfg.setBLabel || "Set B")}` : "Single algorithm",
    lead: cfg.featureSet
      ? "This is one feature set of a feature-set comparison, opened as its own complete analysis. Switch back to Comparison at the top for the paired test."
      : "One algorithm was trained and tested on repeated train/test splits. All results come from test samples that the model did not see during training or tuning.",
    items: [
      ["Runs", runs],
      ["Want consensus biomarkers?", "Choose Compare algorithms in the Analysis step to find features that several algorithms agree on, which is stronger evidence than the ranking of one model."],
    ],
  };
}

// Extra note for a plot's help text that depends on the analysis mode.
function modePlotNote(id, cfg, nModels = 1) {
  const multi = cfg.mode === "compare_models" && nModels >= 2;
  const sets = cfg.mode === "compare_sets";
  const curve = ["perf", "roc", "pr", "km", "auc", "troc", "brier", "confusion", "metrics", "predvals"].includes(id);
  if (curve && multi) return "One panel per model, evaluated on identical splits. A difference in performance smaller than the variation across runs should not be interpreted as a real difference.";
  if (id === "imp" && multi) return "Each model uses its own importance scale, so compare ranks between models, not bar lengths.";
  if (id === "imp" && sets) return "Shown separately for each feature set, so you can see whether the extra features carry new signal.";
  if ((id === "shap" || id === "lime") && multi) return "Explained per model. A feature that drives several models is a stronger candidate.";
  if ((id === "shap" || id === "lime") && sets) return "Explained per model and feature set.";
  if (id === "runs" && multi) return "One distribution per model: when they overlap heavily, the models perform alike.";
  if (id === "runs" && sets) return "One distribution per model and feature set: separated distributions mean one set reliably does better.";
  if (cfg.mode === "panel") {
    if (curve) return "Shown for the panel shown (the recommended panel, or another panel of the Pareto front once selected and analyzed) and for all candidates as a reference, both fitted on the discovery samples and tested on the held-out samples, which the search never used.";
    if (id === "imp") return "Shown for the panel shown (the recommended panel, or another panel of the Pareto front once selected and analyzed) and for all candidates as a reference.";
    if (id === "shap" || id === "lime") return "Shown for the panel shown (the recommended panel, or another panel of the Pareto front once selected and analyzed).";
  }
  return "";
}
// Help text for one held-out test set (optimal panel search): no averaging over test folds and no ± 1 SD bands.
const HELD_OUT_HELP = {
  roc: "One ROC curve per class, each comparing that class against all other classes (one-vs-rest), plotting the true positive rate against the false positive rate across all classification thresholds, on the held-out samples. The black dashed curve is the macro-average across classes, and the legend gives each class's AUC.",
  pr: "One precision-recall curve per class, each comparing that class against all other classes (one-vs-rest), plotting precision against recall across all classification thresholds, on the held-out samples. The dashed lines are each class's baseline (its prevalence), and the legend gives each class's area under the curve (AUPRC).",
};
const heldOutText = (t) => t
  .replace(/ The curves are averaged over the outer test splits, the shaded bands show the variation across them \(±1 SD\), and the legend gives/g, " The curves are computed on the held-out samples, and the legend gives")
  .replace(/ The shaded bands? shows? the variation across the outer test splits \(±1 SD\), and (the \w)/g, (m, x) => ` ${x.charAt(0).toUpperCase()}${x.slice(1)}`)
  .replace(/averaged over the outer test splits of the selected run/g, "on the held-out samples")
  .replace(/averaged over the outer test splits/g, "on the held-out samples");
const withModeNote = (help, id, cfg, n) => {
  if (cfg.mode === "panel") help = typeof help === "string" ? heldOutText(help) : HELD_OUT_HELP[id] && cfg.task === "multiclass" ? HELD_OUT_HELP[id] : help;
  const x = modePlotNote(id, cfg, n); return help && x ? (typeof help === "string" ? `${help} ${x}` : <>{help} {x}</>) : help;
};
const modeHelp = (obj, cfg, n) => Object.fromEntries(Object.entries(obj).map(([k, v]) => [k, withModeNote(v, k, cfg, n)]));

// Builds the tutorial steps for a results page: tiles, tabs, guide, restart and export.
function buildResultsTour({ cfg, nModels, tiles = [], tabs, setTab, titles = {}, help = {}, showRuns }) {
  const g = modeGuide(cfg, nModels);
  const steps = [
    ...(cfg.mode === "panel" ? [{ sel: '[data-tour="panel-selected"]', title: "The panel", body: "The recommended panel, the smallest one that predicts almost as well as all candidates. To look at another size, click its row in the Pareto front table, then Analyze this panel to fit it and test it on the held-out samples." }] : []),
    ...(cfg.mode === "compare_sets" ? [{ sel: '[data-tour="set-view"]', title: "Comparison or full results", body: "The comparison view tests the two feature sets against each other. Click a set's name to open its full results with every metric and plot." }] : []),
    { sel: '[data-tour="results-dataset"]', title: "Your data at a glance", body: "The dataset name, number of samples and features, number of runs and, for classification, the number of samples in each class. Check that these match what you meant to analyze. The clock shows how long the analysis took. Hover over it for details." },
    { sel: '[data-tour="results-tiles"]', title: `${g.title}: headline numbers`, body: `${g.lead} Click the header to fold the boxes away.` },
  ];
  tiles.forEach((t, i) => steps.push({
    sel: `[data-tour="results-tiles"] .grid > :nth-child(${i + 1})`, title: t.label,
    body: t.tour || (typeof t.info === "string" ? t.info : `Hover the ⓘ on the "${t.label}" box for its definition.`),
  }));
  if (cfg.mode === "compare_models" && nModels >= 2) steps.push({ sel: '[data-tour="tiles-models"]', title: "Switch model", body: "The result boxes show one model at a time, starting with the leading model. Click another model's name to see its results." });
  if (showRuns) steps.push({ sel: '[data-tour="runsel"]', title: "Choose the run to inspect", body: "Each run uses a different random split of the data. The representative run is the one closest to the average performance of all models. Select another run to update the plots, or click Reset to return to the representative run." });
  steps.push({ sel: '[data-tour="results-tabs"]', title: "Result views", body: `Each tab shows one view of the results: ${tabs.map(([, l]) => l).join(", ")}. "How to read this" next to each plot title explains how to read it. We'll open each one.` });
  tabs.forEach(([id, label]) => {
    const body = help[id];
    if (body) steps.push({ sel: '[data-tour="results-body"]', action: () => setTab(id), title: titles[id] || label, body });
    if (id === "km" && nModels > 1) steps.push({ sel: '[data-tour="surv-metrics"]', action: () => setTab("km"), title: "Survival metrics side by side", body: "C-index, integrated Brier score, calibration slope, log-rank p and the hazard ratio between risk groups for every model in one table, since survival has no single ROC curve to compare models on." });
    if (id === "consensus" && nModels >= 2 && !upsetFirst(nModels)) steps.push({ sel: '[data-tour="venn-lists"]', action: () => setTab("consensus"), title: "Shared features in the Venn diagram", body: "Tick Show shared features to list the features of each overlap beside the Venn diagram, with an arrow to its region. Features shared by all models are in bold. Drag a box to move it. The setting and box positions also apply to the exported Venn." });
    if (id === "consensus" && cfg.mode === "compare_models") steps.push({ sel: '[data-tour="panel-link"]', action: () => setTab("consensus"), title: "Test the consensus in a new run", body: "Opens a new analysis with the consensus features at the Mode step. Upload an independent cohort to test them, or continue on these samples, for example with Optimal panel search to look for a smaller panel." });
  });
  steps.push({ sel: '[data-tour="results-guide"]', title: "Reference & interpretation guide", body: "Open it for a description of this analysis, the definition of every metric and a detailed guide to each plot." });
  if (cfg.mode === "panel") steps.push({ sel: '[data-tour="panel-reanalyse"]', title: "Test the panel in a new run", body: "Starts a new analysis with the selected panel at the Mode step, so you can then upload an independent cohort to validate it." });
  steps.push({ sel: '[data-tour="results-restart"]', title: "New analysis", body: "Start a new analysis from the beginning. Your current results will be discarded, so export them first if you need them." });
  steps.push({ sel: '[data-tour="results-export"]', title: "Export", body: "Continue to Export for publication-ready figures, CSV tables and the full analysis report with the methods narrative." });
  return steps;
}

// Box with the mode guide's title, lead text and key points.
function ModeGuideBlock({ cfg, nModels }) {
  const g = modeGuide(cfg, nModels);
  return (
    <div className="rounded-lg border border-brand-100 bg-brand-50/50 p-4">
      <div className="mb-1 flex items-center gap-2 font-semibold text-ink"><Lightbulb size={15} className="text-brand-700" /> This analysis: {g.title}</div>
      <p className="mb-2 text-sm text-ink-soft">{g.lead}</p>
      <dl className="space-y-1.5 text-sm">
        {g.items.map(([k, v]) => <div key={k}><dt className="inline font-semibold text-ink">{k}: </dt><dd className="inline text-ink-soft">{v}</dd></div>)}
      </dl>
    </div>
  );
}

// How to read the Pareto front of an optimal panel search (plot help and reference guide).
const PARETO_HELP = "Each dot is the best panel of that size found by the search, at its cross-validated score, and the vertical bar shows ± 1 standard deviation over the folds. The dashed line joins the smallest and the largest panel. The knee (orange), the panel farthest above that line after scaling size and score to 0 to 1, is the recommended panel. The green line shows each panel fitted on the discovery samples and tested once on the held-out samples. These test scores are reported only and never choose a panel. The table lists every panel of the front with its features and scores. The recommended row is marked in amber, and clicking another row selects it (blue) for Analyze the selected panel in a new run. The cross-validated scores come from the search, so they are optimistic.";
// Help text shown for each results plot.
// How to read the SHAP beeswarm and the mean |SHAP| bar plot (results guide, tour and plot help).
const SHAP_BEESWARM_HELP = "SHAP shows how individual features contribute to the model's predictions across samples. Each dot represents one sample, with its color indicating the feature value (blue = low, red = high). Dots to the right indicate positive contributions to the explained model output, while dots to the left indicate negative contributions. Greater distances from zero represent stronger contributions. Features are ranked by their average absolute SHAP values, highlighting those with the greatest overall influence on the model's predictions.";
const SHAP_BAR_HELP = "The mean absolute SHAP plot summarizes each feature's overall importance across samples, with longer bars indicating a greater average contribution to the model's predictions.";
// Binary SHAP guide: the shared texts plus the explained class and the model-dependent unit.
const SHAP_BINARY_HELP = `${SHAP_BAR_HELP} ${SHAP_BEESWARM_HELP.replace("to the explained model output,", "to the explained model output, that is, toward the positive class,")} The SHAP value unit shown on the axis depends on the model (for example, probability or log-odds), so compare feature rankings between models rather than values.`;
// Survival SHAP guide: the shared texts plus the risk direction, the model-dependent unit and the SurvSHAP(t) plot with its risk table.
const SHAP_SURVIVAL_HELP = `${SHAP_BAR_HELP} ${SHAP_BEESWARM_HELP.replace("to the explained model output,", "to the explained model output, that is, toward a higher predicted risk,")} The SHAP value unit depends on the model and is named on each plot, so compare feature rankings between models rather than values. The mean absolute SHAP over time plot (SurvSHAP(t)) shows how much each feature influences the predicted survival at each time point, with higher lines indicating greater influence. The table below it gives the number of patients at risk, events and censored at each time.`;
// Multiclass SHAP guide: the shared texts plus the class-split bars, one beeswarm per class and the model-dependent unit.
const SHAP_MULTICLASS_HELP = `${SHAP_BAR_HELP} Each bar is split by class (colors), showing how much the feature contributes to the output of each class, and features are ranked by the total. ${SHAP_BEESWARM_HELP.replace("across samples. Each dot", "across samples. One beeswarm is shown per class. Each dot").replace("to the explained model output,", "to the explained model output, that is, toward that class,")} The SHAP value unit depends on the model and is named on each plot, so compare feature rankings between models rather than values.`;
// How to read a LIME explanation (results guide, tour and plot help).
const LIME_HELP = "LIME explains how individual features contribute to a model's prediction for a specific sample by approximating the model's behavior locally. Each bar represents a feature condition (e.g., Gene A > 2.5) that describes the range containing the sample's feature value. Green bars indicate conditions that support the explained class, while red bars indicate those that oppose it. Longer bars represent stronger contributions to the local approximation of the prediction. Together, these explanations help users understand which feature conditions are most influential and how they support or oppose the model's prediction for that particular sample.";

const PLOT_HELP = {
  pareto: PARETO_HELP,
  predvals: "This plot shows how the positive predictive value (PPV: the proportion of samples predicted positive that are truly positive) and the negative predictive value (NPV: the proportion of samples predicted negative that are truly negative) change with the prevalence of the positive class, while the model's sensitivity and specificity are held fixed. The gray dashed line marks the prevalence observed in this cohort, and the red line marks the prevalence set with the slider, with the corresponding PPV and NPV shown on the right. Use it to estimate the model's predictive values in a target population where the positive class is more or less common than in this cohort.",
  perf: "The ROC curve plots the true positive rate (sensitivity: the proportion of truly positive samples detected) against the false positive rate (1 − specificity: the proportion of truly negative samples incorrectly predicted positive) across all classification thresholds. Curves closer to the top-left corner indicate better discrimination between the two classes, and the diagonal line represents chance level. The shaded band shows the variation across the outer test splits (±1 SD), and the table below lists the metrics for each model.",
  pr: "The precision-recall curve plots precision against recall for the positive class across all classification thresholds. Precision (positive predictive value) is the proportion of samples predicted positive that are truly positive. Recall (sensitivity) is the proportion of truly positive samples that the model detects. The dashed line is the chance level, equal to the prevalence of the positive class. Curves further above it indicate better performance. The shaded band shows the variation across the outer test splits (±1 SD), and the legend gives the area under the curve (AUPRC) and the number of positive samples (n).",
  imp: "Features are ranked by their importance to the model, from highest to lowest. Longer bars indicate features the model relies on more strongly, with the most important feature scaled to 100. Importance shows the strength of a feature's influence, not whether it increases or decreases the prediction. See SHAP for direction. Use the Top N or Top % control to show more or fewer features.",
  shap: SHAP_BINARY_HELP,
  lime: LIME_HELP,
  consensus: "Each circle contains the selected top-importance features of one model. Overlapping regions, with counts, summarize predictors shared across models under the current voting and importance cut-off settings.",
  featset: "For each model, a box plot of the performance metric across runs for the two feature sets, where each dot is one run, the box spans the interquartile range with the median as a line, and the whiskers reach the minimum and maximum. Higher and narrower boxes indicate better and more stable performance. The table below gives, for each model, the median of each set, the median paired difference (Δ, A − B) and the paired Wilcoxon signed-rank test across runs. A small p-value (for example, below 0.05) indicates that one set consistently performs better.",
  runs: "The AUC of each run is shown as a dot, together with a normal curve fitted to the mean and standard deviation across runs. The gray dashed line marks the mean AUC, and the red line marks the run selected in \"Run to inspect\", whose results are shown in the other plots. A narrower distribution indicates that performance is stable across different data splits.",
};

// Short "How to read this" text per plot and task (plot popups and tour); the guide keeps the full texts.
const HOW_TO_READ = {
  binary: {
    perf: "Curves closer to the top-left corner indicate better discrimination between the two classes. The diagonal represents chance level.",
    pr: "Curves further above the dashed baseline (positive-class prevalence) indicate better performance.",
    predvals: "PPV and NPV at a given prevalence, with sensitivity and specificity held fixed. Use the slider to set the target population's prevalence.",
  },
  multiclass: {
    confusion: "Rows are true classes and columns are predicted classes. Diagonal cells are correct classifications, off-diagonal cells are misclassifications.",
    roc: "One-vs-rest curve per class with the macro-average (dashed). Curves closer to the top-left corner indicate better discrimination.",
    pr: "One-vs-rest curve per class. Curves further above the class's prevalence baseline (dashed) indicate better performance.",
    metrics: "Per-class performance with 95% confidence intervals. Wider intervals reflect fewer samples in that class.",
    predvals: "One-vs-rest PPV and NPV for the selected class across prevalence, with sensitivity and specificity held fixed.",
  },
  survival: {
    km: "Survival curves of the low- and high-risk groups (split at the median predicted risk) with 95% confidence bands. Greater separation indicates better risk stratification.",
    auc: "Time-dependent AUC. Values above 0.5 indicate discrimination better than chance at that time point.",
    troc: "ROC curves at selected time points. Curves closer to the top-left corner indicate better discrimination.",
    brier: "Prediction error at each time point. Lower values indicate better accuracy and calibration.",
    hr: "Univariable hazard ratios per 1 SD with 95% CI. HR > 1 indicates increased risk, and intervals including 1 are not significant.",
    shap: "Features are ranked by mean absolute SHAP value. Points right of zero increase the model output and color shows the feature value (red high, blue low). The lines over time show the mean absolute SHAP value of each feature at each time. Higher lines indicate greater influence on predicted survival.",
  },
  all: {
    pareto: "Each dot is the best panel of that size, with ± 1 SD over the folds as a bar. The knee (orange), farthest above the dashed line, is the recommended panel, marked in amber in the table. The green line is each panel's held-out score, reported only. Click another row to select it (blue) for a new run. The cross-validated scores come from the search, so they are optimistic.",
    imp: "Features ranked by their contribution to the model, in descending order.",
    shap: "Features are ranked by mean absolute SHAP value. Points right of zero increase the model output and color shows the feature value (red high, blue low).",
    lime: "Local explanation of one sample. Green bars support and red bars oppose the explained class, with bar length showing the contribution.",
    consensus: "Overlap of the top-ranked features across models. Features selected by several models are consensus candidates.",
    runs: "Performance per run (seed). A narrower distribution indicates a more stable estimate.",
    featset: "Performance of both feature sets per model across runs. The paired Wilcoxon p-value tests whether the difference is consistent.",
    compare: "Performance of both feature sets per model across runs. The paired Wilcoxon p-value tests whether the difference is consistent.",
  },
};
// Short note added when several models or feature sets are shown.
function shortModeNote(id, cfg, nModels = 1) {
  const multi = cfg.mode === "compare_models" && nModels >= 2;
  if (multi && id === "runs") return "One distribution per model.";
  if (multi && !["consensus", "hr", "featset", "compare"].includes(id)) return "One panel per model.";
  if (cfg.mode === "compare_sets" && ["imp", "shap", "lime"].includes(id)) return "Shown for each feature set.";
  if (cfg.mode === "panel" && !["pareto", "shap", "lime", "hr"].includes(id)) return "Shown for the panel shown (the recommended panel, or another panel of the Pareto front once selected and analyzed) and for all candidates as a reference.";
  return "";
}
function howToRead(tabs, cfg, nModels) {
  const own = HOW_TO_READ[cfg.task] || {};
  return Object.fromEntries(tabs.map(([id]) => {
    const t = own[id] || HOW_TO_READ.all[id];
    const note = shortModeNote(id, cfg, nModels);
    return [id, t && note ? `${t} ${note}` : t];
  }).filter(([, v]) => v));
}

// Plain text of a guide entry for the AI assistant, with inline formulas as $...$.
function helpText(node) {
  if (node == null || typeof node === "boolean") return "";
  if (typeof node === "string" || typeof node === "number") return String(node);
  if (Array.isArray(node)) return node.map(helpText).join("");
  if (node.type === Tex) return `$${node.props.m}$`;
  return helpText(node.props?.children);
}

// Result views per task, in the order of the results page, for the assistant's interpretation guide.
const GUIDE_TABS = {
  binary: [["perf", "ROC curves"], ["pr", "Precision-recall curves"], ["predvals", "Predictive values vs prevalence"]],
  multiclass: [["confusion", "Confusion matrix"], ["roc", "ROC curves (one-vs-rest)"], ["pr", "Precision-recall curves (one-vs-rest)"], ["metrics", "Class metrics"], ["predvals", "Predictive values vs prevalence"]],
  survival: [["km", "Kaplan-Meier of risk groups"], ["auc", "Time-dependent AUC"], ["troc", "Time-dependent ROC"], ["brier", "Brier score over time"], ["hr", "Hazard ratios"]],
};
const SHAP_HELP_BY_TASK = { binary: SHAP_BINARY_HELP, multiclass: SHAP_MULTICLASS_HELP, survival: SHAP_SURVIVAL_HELP };

// Result views of the current analysis, in the order of the results page, for the AI assistant.
function guideTabs(cfg, nModels = 1) {
  const task = cfg.task || "binary";
  return [
    ...(cfg.mode === "panel" ? [["pareto", "Pareto front"]] : []),
    ...(cfg.mode === "compare_sets" ? [["featset", "Feature-set comparison"]] : GUIDE_TABS[task] || []),
    ["imp", "Feature importance"],
    ...(cfg.shap ? [["shap", "SHAP"]] : []),
    ...(cfg.lime && task !== "survival" ? [["lime", "LIME local explanations"]] : []),
    ...(cfg.mode === "compare_models" && nModels >= 2 ? [["consensus", consensusTitle(nModels)]] : []),
    ["runs", "Performance across runs"],
  ];
}

// How to read every result of the current analysis, from the app's own guide texts, for the AI assistant.
function buildInterpretGuide(cfg, nModels = 1) {
  const task = cfg.task || "binary";
  const lines = ["How to read the results of this analysis, from the app's built-in guide and \"How to read this\" texts."];
  const g = modeGuide(cfg, nModels);
  if (g) lines.push("", `This analysis: ${g.title}`, helpText(g.lead), ...g.items.map(([k, v]) => `- ${k}: ${helpText(v)}`));
  const metrics = cfg.mode === "compare_sets" ? setsGuideItems(cfg, TASK_METRIC[task] || "AUC")
    : task === "multiclass" ? MC_GUIDE_ITEMS() : task === "survival" ? SURV_GUIDE_ITEMS : BINARY_GUIDE_ITEMS;
  lines.push("", "Metrics", ...metrics.map(([k, v]) => `- ${k}: ${helpText(v)}`));
  if (task !== "survival") lines.push(`- AUC bands used by the app (Tien et al., J Proteome Res 2025): ${AUC_BANDS.map(([r, d]) => `${r} ${d.toLowerCase()}`).join(", ")}.`);
  const tabs = guideTabs(cfg, nModels);
  const full = (id) => (id === "consensus" ? consensusHelp(nModels)
    : id === "shap" ? SHAP_HELP_BY_TASK[task]
      : task === "binary" || ["pareto", "imp", "lime", "featset", "runs"].includes(id) ? PLOT_HELP[id]
        : null);
  lines.push("", "Plots");
  tabs.forEach(([id, label]) => {
    const short = (HOW_TO_READ[task] || {})[id] || HOW_TO_READ.all[id];
    const text = helpText(withModeNote(full(id) || short, id, cfg, nModels));
    if (text) lines.push(`- ${label}: ${text}`);
  });
  return lines.join("\n");
}

// Collapsible reference and interpretation guide for the results page.
function GuidePanel({ tabs, nModels = 2, cfg }) {
  const [open, setOpen] = useState(false);
  const plotRows = tabs.map(([id]) => id === "consensus"
    ? [consensusTitle(nModels), consensusHelp(nModels)]
    : [OUTPUT_META[id]?.label || (id === "runs" ? "AUC distribution" : id === "pareto" ? "Pareto front" : id), withModeNote(PLOT_HELP[id], id, cfg, nModels)]).filter(([, v]) => v);
  return (
    <div className="mt-5 rounded-xl border border-slate-200 bg-white">
      <button onClick={() => setOpen((o) => !o)} className="flex w-full items-center justify-between gap-2 px-4 py-3 text-left">
        <span className="flex items-center gap-2 font-semibold text-ink"><BookOpen size={16} className="text-brand" /> Reference &amp; interpretation guide</span>
        <ChevronDown size={18} className={`text-ink-faint transition-transform ${open ? "rotate-180" : ""}`} />
      </button>
      {open && (
        <div className="space-y-4 border-t border-slate-100 p-4">
          {cfg && <ModeGuideBlock cfg={cfg} nModels={nModels} />}
          <div className="rounded-lg bg-slate-50/70 p-4">
            <div className="mb-2 font-semibold text-ink">Classification statistics</div>
            <dl className="space-y-1.5 text-sm">
              {BINARY_GUIDE_ITEMS.map(([k, v]) => (
                <div key={k}>
                  <dt className="inline font-semibold text-ink">{k}: </dt>
                  <dd className="inline text-ink-soft">{v}</dd>
                  {k === "AUC" && (
                    <div className="mt-1.5 rounded-md border border-slate-200/70 bg-white px-3 py-2">
                      <div className="flex flex-wrap gap-x-3 gap-y-1 text-xs">
                        {AUC_BANDS.map(([range, desc, color]) => (
                          <span key={range} className="inline-flex items-center gap-1.5">
                            <span className="inline-block h-2 w-2 shrink-0 rounded-full" style={{ background: color }} />
                            <b className="tnum text-ink">{range}</b><span className="text-ink-soft">{desc}</span>
                          </span>
                        ))}
                      </div>
                      <p className="mt-1.5 text-[11px] leading-relaxed text-ink-faint">
                        Thresholds based on Tien et al., <i>J Proteome Res.</i> 2025;24(8):3783–3797,{" "}
                        <a href="https://doi.org/10.1021/acs.jproteome.4c00989" target="_blank" rel="noopener noreferrer" className="text-brand-700 underline-offset-2 hover:underline">doi:10.1021/acs.jproteome.4c00989</a>.
                      </p>
                    </div>
                  )}
                </div>
              ))}
            </dl>
          </div>
          <div className="rounded-lg bg-slate-50/70 p-4">
            <div className="mb-2 font-semibold text-ink">Reading the plots</div>
            <dl className="space-y-1.5 text-sm">
              {plotRows.map(([k, v]) => (
                <div key={k}><dt className="inline font-semibold text-ink">{k}: </dt><dd className="inline text-ink-soft">{v}</dd></div>
              ))}
            </dl>
          </div>
        </div>
      )}
    </div>
  );
}

// ---- Results building blocks ----

// Labels, descriptions and grid columns of each result output.
const OUTPUT_META = {
  perf: { label: "ROC curves", desc: "One ROC panel per model.", cols: 3 },
  pr: { label: "Precision–recall", desc: "One PR panel (positive class) per model.", cols: 3 },
  predvals: { label: "Predictive values vs prevalence", desc: "PPV and NPV across prevalence, per model.", cols: 2 },
  imp: { label: "Feature importance", desc: "Top features per model.", cols: 2 },
  shap: { label: "SHAP", desc: "Mean |SHAP| per feature and the beeswarm of each feature's impact on the prediction.", cols: 1 },
  lime: { label: "LIME local explanation", desc: "Surrogate for one instance, with signed weights on discretized feature conditions.", cols: 1 },
  consensus: { label: "Consensus & overlap", desc: "Biomarkers shared across models.", cols: 2 },
  featset: { label: "Feature-set comparison", desc: "AUC boxplot, ROC panels & Wilcoxon.", cols: 2 },
};
function availableOutputs(cfg) {
  if (cfg.mode === "compare_sets") return ["featset", "imp", cfg.shap ? "shap" : null, cfg.lime ? "lime" : null].filter(Boolean);
  const consensus = cfg.mode === "compare_models" && cfg.models.length >= 2 ? "consensus" : null;
  return ["perf", "pr", "imp", consensus, cfg.shap ? "shap" : null, cfg.lime ? "lime" : null].filter(Boolean);
}
// Default importance cut-off: the top 10% of features.
const DEFAULT_IMPORTANCE_TOP_PCT = 10;
function cutoffNFromPct(perModel, pct = DEFAULT_IMPORTANCE_TOP_PCT) {
  const max = maxTopN(perModel);
  const total = Math.max(max, Math.max(...(perModel || []).map((m) => (m.importance || []).length), 0));
  return Math.max(1, Math.min(max, Math.ceil((pct / 100) * total)));
}
function defaultConsensusN(perModel) {
  return cutoffNFromPct(perModel, DEFAULT_IMPORTANCE_TOP_PCT);
}
// Minimum number of models that must agree for a consensus feature, clamped to 2..nModels.
function consensusVoteThreshold(cfg, nModels = 2) {
  const raw = Number(cfg?.consensusMinModels || 2);
  return Math.min(Math.max(2, raw), Math.max(2, nModels));
}

// Counts how many models have each feature in their top `n`, and keeps those with at least `minVotes`.
function consensusOf(perModel, n, minVotes = 2) {
  const tops = perModel.map((m) => new Set((m.importance || []).slice(0, n).map((x) => x.name)));
  const votes = new Map();
  tops.forEach((set) => set.forEach((name) => votes.set(name, (votes.get(name) || 0) + 1)));
  const threshold = Math.min(Math.max(1, minVotes), Math.max(1, perModel.length));
  const consensus = [...votes.entries()]
    .filter(([, count]) => count >= threshold)
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
    .map(([name]) => name);
  return { tops, consensus, votes, threshold };
}
function maxTopN(perModel) {
  return perModel.length ? Math.max(3, ...perModel.map((m) => (m.importance || []).length)) : 10;
}

// Renders one result output (ROC, importance, SHAP, LIME, consensus or feature sets) by id.
function renderOutput(id, res, setCmp, cfg, title) {
  const single = res.perModel.length === 1;
  if (id === "perf") return <PerfTab res={res} figTitle={single ? title : ""} />;
  if (id === "imp") return cfg.mode === "compare_sets" ? <SetImpTab rows={setCmp.rows} cfg={cfg} /> : <ImpTab res={res} cfg={cfg} />;
  if (id === "shap") return <ShapTab res={res} cfg={cfg} />;
  if (id === "lime") return <LimeTab res={res} cfg={cfg} />;
  if (id === "consensus") return <ConsensusTab res={res} cfg={cfg} />;
  if (id === "featset") return <FeatureSetTab data={setCmp} cfg={cfg} />;
  return null;
}

// Collapsible section headed by a model name.
function ModelSection({ name, children }) {
  const [open, setOpen] = useState(true);
  return (
    <div className="mb-5 overflow-hidden rounded-xl border border-slate-200 bg-white last:mb-0">
      <button onClick={() => setOpen((o) => !o)}
        className="flex w-full items-center gap-2 px-4 py-3 text-left text-sm font-semibold text-brand-700 transition hover:bg-brand-50/60">
        <span className="min-w-0 flex-1 truncate">{name}</span>
        <ChevronDown size={18} className={`shrink-0 text-ink-faint transition-transform ${open ? "rotate-180" : ""}`} />
      </button>
      {open && <div className="swap-in border-t border-slate-100 p-4">{children}</div>}
    </div>
  );
}

// Collapsible row of summary metric tiles, with an optional model switcher.
function SummaryTiles({ tiles, className = "", models, model, onModel, extra }) {
  const [open, setOpen] = useState(true);
  if (!tiles?.length) return null;
  return (
    <div data-tour="results-tiles" className={`mb-4 overflow-hidden rounded-xl border border-slate-200 bg-white ${className}`}>
      <button onClick={() => setOpen((o) => !o)}
        className="flex w-full items-center gap-2 px-4 py-3 text-left text-sm font-semibold text-ink transition hover:bg-slate-50">
        <span className="flex-1">Summary boxes</span>
        <ChevronDown size={18} className={`text-ink-faint transition-transform ${open ? "rotate-180" : ""}`} />
      </button>
      {open && models?.length > 1 && (
        <div className="overflow-x-auto border-t border-slate-100 px-3 pt-3">
          <SegTabs data-tour="tiles-models" className="w-fit" tabs={models.map((m) => [m.id, m.name])} value={model} onChange={onModel} />
        </div>
      )}
      {open && extra && <div className="px-3 pt-3">{extra}</div>}
      {open && (
        <div key={model} className={`swap-in grid grid-cols-2 gap-3 p-3 ${models?.length > 1 ? "" : "border-t border-slate-100"} ${tiles.length >= 5 ? "sm:grid-cols-5" : tiles.length >= 4 ? "sm:grid-cols-4" : "sm:grid-cols-3"}`}>
          {tiles.map((t, i) => <Tile key={t.label} {...t} tone={i % 2 ? "accent" : "brand"} />)}
        </div>
      )}
    </div>
  );
}

// Card with a header that collapses or expands its body.
function CollapsibleCard({ title, defaultOpen = true, className = "", bodyClass = "p-4", tour, right, children }) {
  const [open, setOpen] = useState(defaultOpen);
  const attrs = tour ? { "data-tour": tour } : {};
  return (
    <Card className={`p-0 ${className}`} {...attrs}>
      <div className="flex items-center gap-2 px-4 py-3">
        <button type="button" onClick={() => setOpen((o) => !o)} aria-expanded={open} className="min-w-0 flex-1 text-left font-semibold text-ink">
          <span className="block truncate">{title}</span>
        </button>
        {right && <span className="shrink-0" onClick={(e) => e.stopPropagation()}>{right}</span>}
        <button type="button" onClick={() => setOpen((o) => !o)} aria-expanded={open} aria-label={open ? "Collapse" : "Expand"} className="shrink-0 rounded-md p-1 hover:bg-slate-100">
          <ChevronDown size={18} className={`text-ink-faint transition-transform ${open ? "rotate-180" : ""}`} />
        </button>
      </div>
      {open && <div className={`swap-in border-t border-slate-100 ${bodyClass}`}>{children}</div>}
    </Card>
  );
}

// Survival SHAP per model: mean |SHAP| bars and the beeswarm of the risk score, then SurvSHAP(t), with a shared top-N control.
function ShapSectionTab({ items, total, label = "Top features (SHAP)", empty = "No SHAP values for this model.", impCut }) {
  const maxN = Math.max(3, ...items.map((m) => (m.shap || []).length));
  const cut = useExplainCut(maxN, total, Math.min(12, maxN));
  const n = cut.n;
  return (
    <div>
      <TopNControl n={n} setN={cut.setN} max={maxN} total={total} label={label} heading="SHAP threshold:" ctl={cut}>
        <CopyFromImportance impCut={impCut} explain={cut} />
      </TopNControl>
      {items.map((m) => (
        <ModelSection key={m.key} name={m.name}>
          {(m.shap || []).length
            ? <div className="grid items-start gap-6 xl:grid-cols-2">
                {m.shap[0].mean_abs != null && <div className="min-w-0"><ShapMeanBars rows={m.shap.slice(0, n)} label={`Mean |SHAP value| (${m.unit})`} {...SHAP_ROWS} /></div>}
                <div className="min-w-0"><ShapBeeswarm rows={m.shap.slice(0, n)} unit={m.unit} /></div>
              </div>
            : <p className="text-sm text-ink-faint">{empty}</p>}
          {m.survshap?.rows?.length ? (
            <div className="mt-5">
              <div className="mb-1 text-sm font-semibold text-ink">SurvSHAP(t) · mean(|SHAP value|) of the survival function over time</div>
              <SurvShapLines data={m.survshap} n={n} />
            </div>
          ) : null}
        </ModelSection>
      ))}
    </div>
  );
}

// Multiclass SHAP summary: mean |SHAP| per feature stacked by class, one section per model.
function ShapClassSummaryTab({ items, classes, total, cfg, impCut }) {
  const maxN = Math.max(3, ...items.map((m) => (m.shap || []).length));
  const cut = useExplainCut(maxN, total, Math.min(cfg?.topK || 12, maxN));
  const n = cut.n;
  return (
    <div>
      <TopNControl n={n} setN={cut.setN} max={maxN} total={total} label="Top features (SHAP)" heading={cfg?.lime ? "SHAP / LIME threshold:" : "SHAP threshold:"} ctl={cut}>
        <CopyFromImportance impCut={impCut} explain={cut} />
      </TopNControl>
      {items.map((m) => (
        <ModelSection key={m.key} name={`${m.name} · SHAP`}>
          {(m.shap || []).length && m.shap[0].by_class
            ? <ShapClassBars rows={m.shap} classes={classes} n={n} />
            : <p className="text-sm text-ink-faint">No SHAP values for this model.</p>}
          {(m.shapClass || []).length > 0 && (
            <div className="mt-5 grid gap-6">
              <p className="text-xs text-ink-soft">
                {SHAP_SUMS_TO_ZERO.has(shapUnit("multiclass", m.key))
                  ? "Right of zero: the feature pushed the sample toward this class and, by the same amount in total, away from the other classes."
                  : "Right of zero: the feature raised this class's score above its average. The prediction moves toward this class only where that rise is larger than the same feature's value in the other classes' plots."}
              </p>
              {m.shapClass.map((rows, k) => (
                <div key={k} className="min-w-0">
                  <div className="mb-1 text-sm font-semibold text-ink">{classes[k]?.name}</div>
                  <ShapBeeswarm rows={rows.slice(0, n)} unit={shapUnit("multiclass", m.key)} labelNames={m.shapClass.flatMap((r) => r.slice(0, n).map((rw) => rw.name))} />
                </div>
              ))}
            </div>
          )}
        </ModelSection>
      ))}
    </div>
  );
}

// Top importance features, one section per model; the top-N may be controlled from outside.
function ImpSectionTab({ items, total, cfg, empty = "No importance available for this model.", ctl }) {
  const maxN = Math.max(3, ...items.map((m) => (m.importance || []).length));
  const local = useState(Math.min(cfg?.topK || 12, maxN));
  const n = ctl ? ctl.n : local[0];
  const setN = ctl ? ctl.setN : local[1];
  return (
    <div>
      <TopNControl n={n} setN={setN} max={ctl ? ctl.max : maxN} total={total} label="Features to show" ctl={ctl}>
        <CopyFromExplain cfg={cfg} ctl={ctl} />
      </TopNControl>
      {items.map((m) => (
        <ModelSection key={m.key} name={m.name}>
          {(m.importance || []).length ? <ImportanceBars items={m.importance} n={n} /> : <p className="text-sm text-ink-faint">{empty}</p>}
        </ModelSection>
      ))}
      {cfg && <ExplainMoreHint cfg={cfg} />}
    </div>
  );
}

// Strip summarizing the dataset: name, size chips and class counts.
// Also shows how long the analysis run took.
function DatasetStrip({ name, chips = [], classes = [] }) {
  const num = (v) => (typeof v === "number" ? v.toLocaleString("en-US") : v);
  const timing = getRunTiming();
  return (
    <div className="dataset-strip swap-in hover-lift mb-3 flex flex-wrap items-center gap-x-3 gap-y-2 rounded-xl border border-brand-100 bg-gradient-to-r from-brand-50 via-white to-accent-soft/50 px-4 py-2.5 shadow-sm" data-tour="results-dataset">
      <span className="flex min-w-0 items-center gap-2">
        <span className="grid h-7 w-7 shrink-0 place-items-center rounded-lg bg-brand text-white shadow-sm"><Database size={14} /></span>
        <span className="min-w-0">
          <span className="block text-[10px] font-bold uppercase tracking-wide text-ink-faint">Dataset</span>

          <span className="block max-w-[15rem] truncate text-sm font-semibold text-ink" title={name}>{String(name || "—").split(" · ")[0]}</span>
        </span>
      </span>
      <span className="hidden h-8 w-px bg-slate-200 sm:block" aria-hidden />
      {chips.map(([label, value]) => (
        <span key={label} className="tnum inline-flex items-baseline gap-1 rounded-full bg-white px-2.5 py-1 text-xs text-ink-soft ring-1 ring-slate-200">
          <b className="text-sm text-ink">{num(value)}</b> {label}
        </span>
      ))}
      {classes.map((c) => (
        <span key={c.name} className="tnum inline-flex items-center gap-1.5 rounded-full bg-white px-2.5 py-1 text-xs text-ink-soft ring-1 ring-slate-200" title={`${c.name}: ${c.n} samples`}>
          <span className="h-2.5 w-2.5 rounded-full" style={{ background: c.color }} />
          <span className="max-w-[10rem] truncate font-medium text-ink">{c.name}</span> <b className="text-ink">{num(c.n)}</b>
        </span>
      ))}
      {timing && (
        <span className="tnum inline-flex items-center gap-1 rounded-full bg-white px-2.5 py-1 text-xs text-ink-soft ring-1 ring-slate-200"
          title={`Started ${new Date(timing.startedAt).toLocaleString()}. Time from starting the run to the results, including loading the analysis engine${timing.trainSec != null ? `. Training and validating the models took ${fmtDuration(timing.trainSec)}` : ""}.`}>
          <Clock size={12} className="text-brand" /> <b className="text-sm text-ink">{fmtDuration(timing.totalSec)}</b> run time
        </span>
      )}
    </div>
  );
}

// Common results layout: dataset strip, summary tiles, tabbed result views, guide, navigation and tour.
function ResultsShell({ tiles, tileModels, tileModel, onTileModel, tabs, tab, setTab, plotHelp, titles, guide, children, onRestart, onEdit, onExport, tourOpen, onCloseTour, resultsTour, provenance, dataset, controls, top, footer }) {
  return (
    <div className="mx-auto max-w-5xl">
      {dataset ? <DatasetStrip {...dataset} /> : provenance && <p className="mb-2 px-1 text-xs text-ink-faint">{provenance}</p>}
      <SummaryTiles tiles={tiles} models={tileModels} model={tileModel} onModel={onTileModel} extra={top} />
      <div className="mb-3 flex items-center justify-end gap-2">
        <Button variant="subtle" size="sm" onClick={onRestart} data-tour="results-restart"><RotateCcw size={14} /> New analysis</Button>
      </div>
      {controls}
      <CollapsibleCard title="Result views" tour="results-tabs" bodyClass="p-3">
        <FolderTabs scroll tabs={tabs} value={tab} onChange={setTab}>
          <div key={tab} data-tour="results-body" className="swap-in">
            <div className="mb-3 flex items-center justify-between gap-2 border-b border-slate-100 pb-2.5">
              <div className="text-sm font-semibold text-ink">{(titles && titles[tab]) || (tabs.find(([id]) => id === tab) || [, ""])[1]}</div>
              <InfoTip side="bottom" w={340} text="How to read this">{plotHelp[tab]}</InfoTip>
            </div>
            {children}
          </div>
        </FolderTabs>
      </CollapsibleCard>
      {guide && <div data-tour="results-guide" className="mt-4">{guide}</div>}
      <div className="mt-6 flex items-center justify-between">
        <Button variant="ghost" onClick={onEdit}><ArrowLeft size={16} /> Back</Button>
        <div className="flex flex-wrap items-center justify-end gap-2">
          {footer}
          <Button onClick={onExport} data-tour="results-export">Export figures &amp; data <ArrowRight size={16} /></Button>
        </div>
      </div>
      <Tour steps={resultsTour} open={tourOpen} onClose={onCloseTour} />
    </div>
  );
}

// Collapsible guide listing metric definitions and how to read the plots.
function MiniGuide({ items, plots, cfg, nModels = 1 }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="rounded-xl border border-slate-200 bg-white">
      <button onClick={() => setOpen((o) => !o)} className="flex w-full items-center gap-2 px-4 py-3 text-left text-sm font-semibold text-ink">
        <BookOpen size={15} className="text-brand-700" /> Reference &amp; interpretation guide
        <ChevronDown size={16} className={`ml-auto transition-transform ${open ? "rotate-180" : ""}`} />
      </button>
      {open && (
        <div className="space-y-4 border-t border-slate-100 px-4 py-3 text-sm">
          {cfg && <ModeGuideBlock cfg={cfg} nModels={nModels} />}
          <div>
            <div className="mb-1.5 font-semibold text-ink">Metrics</div>
            <dl>
              {items.map(([term, def]) => (
                <div key={term} className="mb-2 last:mb-0">
                  <dt className="font-semibold text-ink">{term}</dt>
                  <dd className="text-ink-soft">{def}</dd>
                </div>
              ))}
            </dl>
          </div>
          {plots && plots.length > 0 && (
            <div className="border-t border-slate-100 pt-3">
              <div className="mb-1.5 font-semibold text-ink">Reading the plots</div>
              <dl>
                {plots.map(([term, def]) => (
                  <div key={term} className="mb-2 last:mb-0">
                    <dt className="font-semibold text-ink">{term}</dt>
                    <dd className="text-ink-soft">{def}</dd>
                  </div>
                ))}
              </dl>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

// ---- Results: per-class metrics ----

// Per-class metrics that can be ranked in ClassMetricPicker.
const CLASS_METRICS = [["auc", "AUC"], ["auprc", "AUPRC"], ["sensitivity", "Sensitivity"], ["specificity", "Specificity"], ["ppv", "PPV"], ["npv", "NPV"], ["f1", "F1"]];
// Horizontal bars of one chosen per-class metric, sorted from best to worst.
function ClassMetricPicker({ perClass }) {
  const [metric, setMetric] = useState("sensitivity");
  const rows = [...perClass].sort((a, b) => (b[metric] ?? 0) - (a[metric] ?? 0));
  return (
    <div>
      <div className="mb-3 flex flex-wrap items-center gap-1.5">
        <span className="text-sm font-medium text-ink">Metric:</span>
        {CLASS_METRICS.map(([k, lbl]) => <Toggle key={k} selected={metric === k} onClick={() => setMetric(k)}>{lbl}</Toggle>)}
      </div>
      <div className="space-y-1.5">
        {rows.map((c) => {
          const v = c[metric] ?? 0;
          return (
            <div key={c.cls} className="flex items-center gap-3">
              <div className="w-32 shrink-0 truncate text-sm text-ink" title={c.cls}>
                <span className="mr-1.5 inline-block h-2.5 w-2.5 rounded-full align-middle" style={{ background: c.color }} />{c.cls}
              </div>
              <div className="h-4 flex-1 rounded bg-slate-100">
                <div className="h-4 rounded" style={{ width: `${Math.max(2, v * 100)}%`, background: c.color }} title={`${(v * 100).toFixed(0)}%`} />
              </div>
              <div className="tnum w-12 shrink-0 text-right text-sm font-semibold text-ink">{v.toFixed(2)}</div>
              <div className="tnum w-16 shrink-0 text-right text-xs text-ink-faint">n = {c.support}</div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

// Table of per-class diagnostic metrics with macro and weighted averages.
function DiagnosticTable({ perClass, avg = {} }) {
  const pct = (v) => (v == null ? "—" : `${(v * 100).toFixed(0)}%`);
  const num = (v) => (v == null ? "—" : v.toFixed(2));
  const macro = (k) => avg.macro?.[k] ?? null;
  const wtd = (k) => avg.weighted?.[k] ?? null;
  const total = perClass.reduce((s, c) => s + c.support, 0);

  const COLS = [["auc", "AUC", pct], ["auprc", "AUPRC", pct], ["sensitivity", "Sens.", pct], ["specificity", "Spec.", pct], ["ppv", "PPV", pct], ["npv", "NPV", pct], ["f1", "F1", num]];
  const avgRow = (name, fn, bold) => (
    <tr className={`border-t-2 border-slate-200 ${bold ? "font-semibold" : ""}`}>
      <td className="px-2 py-1.5 text-ink">{name}</td>
      <td className="px-2 py-1.5 text-right tnum text-ink-faint">{total}</td>
      <td className="px-2 py-1.5 text-right tnum text-ink-faint">100%</td>
      {COLS.map(([k, , fmt]) => <td key={k} className="px-2 py-1.5 text-right tnum">{fmt(fn(k))}</td>)}
    </tr>
  );
  return (
    <div className="scroll-x">
      <table className="w-full min-w-[640px] text-sm">
        <thead>
          <tr className="text-ink-faint">
            <th className="px-2 py-1.5 text-left font-semibold">Class</th>
            <th className="px-2 py-1.5 text-right font-medium">n</th>
            <th className="px-2 py-1.5 text-right font-medium">Prev.</th>
            {COLS.map(([k, lbl]) => <th key={k} className="px-2 py-1.5 text-right font-semibold text-brand-700">{lbl}</th>)}
          </tr>
        </thead>
        <tbody>
          {perClass.map((c) => (
            <tr key={c.cls} className="border-t border-slate-100">
              <td className="px-2 py-1.5 font-medium text-ink"><span className="mr-1.5 inline-block h-2.5 w-2.5 rounded-full align-middle" style={{ background: c.color }} />{c.cls}</td>
              <td className="px-2 py-1.5 text-right tnum">{c.support}</td>
              <td className="px-2 py-1.5 text-right tnum text-ink-faint">{pct(c.prevalence)}</td>
              {COLS.map(([k, , fmt]) => {
                const ci = c.ci?.[k] || null;
                return (
                  <td key={k} className="px-2 py-1.5 text-right tnum align-top">
                    <div>{fmt(c[k])}</div>
                    {ci && <div className="text-[10px] leading-tight text-ink-faint">{pct(ci[0])}–{pct(ci[1])}</div>}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
        <tfoot className="text-ink-soft">
          {avgRow("Macro avg", macro, true)}
          {avgRow("Weighted avg", wtd, false)}
        </tfoot>
      </table>
    </div>
  );
}

// Formats a proportion as a percentage, or "not defined".
const pctOrNd = (v) => (v != null && Number.isFinite(v) ? `${(v * 100).toFixed(0)}%` : "not defined");
// Shows how PPV and NPV change when the prevalence of a class is varied.
function PrevalenceExplorer({ perClass, binary = false }) {
  const [ci, setCi] = useState(0);
  const c = perClass[ci] || perClass[0];
  const [prev, setPrev] = useState(c.prevalence);
  useEffect(() => { setPrev(c.prevalence); }, [ci]);
  const pv = predictiveValuesAt(c.sensitivity, c.specificity, prev);
  return (
    <div>
      {!binary && (
      <div className="mb-3 flex flex-wrap items-center gap-1.5">
        <span className="mr-1 text-xs font-semibold text-ink-soft">One-vs-rest:</span>
        {perClass.map((k, i) => (
          <button key={k.cls} onClick={() => setCi(i)}
            className={`rounded-lg border px-2.5 py-1 text-xs font-medium ${i === ci ? "border-brand bg-brand text-white" : "border-slate-300 text-ink-soft hover:border-brand/40 hover:text-brand-700"}`}>
            {k.cls} vs rest
          </button>
        ))}
      </div>
      )}
      <div className="grid items-start gap-4 md:grid-cols-2">
        <PpvNpvCurve sens={c.sensitivity} spec={c.specificity} obsPrev={c.prevalence} selPrev={prev} />
        <div>
          <div className="rounded-lg bg-slate-50 px-3 py-2 text-xs text-ink-soft">
            {binary
              ? <>For the positive class <b>{c.cls}</b>, sensitivity <b>{pctOrNd(c.sensitivity)}</b> and specificity <b>{pctOrNd(c.specificity)}</b> stay fixed as prevalence changes.</>
              : <><b>{c.cls}</b> against all other classes (one-vs-rest): sensitivity <b>{pctOrNd(c.sensitivity)}</b> and specificity <b>{pctOrNd(c.specificity)}</b> are held fixed as the prevalence of {c.cls} changes. This assumes the other classes keep their relative mix. If it shifts, specificity shifts too, so read the curve as a guide.</>}
          </div>
          <div className="mt-3">
            <Field label={`Expected prevalence: ${(prev * 100).toFixed(0)}%`}
              hint={`Observed in this cohort: ${(c.prevalence * 100).toFixed(0)}%`}>
              <RangeSlider min={1} max={99} value={Math.round(prev * 100)} onChange={(e) => setPrev(+e.target.value / 100)} />
            </Field>
          </div>
          <div className="mt-3 grid grid-cols-2 gap-2">
            <div className="rounded-lg border border-slate-200 px-3 py-2">
              <div className="flex items-center gap-1 text-[11px] uppercase tracking-wide text-ink-faint">PPV at {(prev * 100).toFixed(0)}%{binary && <InfoTip w={260}>{METRIC_HELP.ppv}</InfoTip>}</div>
              <div className="tnum text-xl font-bold text-accent">{pctOrNd(pv.ppv)}</div>
              <div className="text-[11px] text-ink-faint">observed {pctOrNd(c.ppv)}</div>
            </div>
            <div className="rounded-lg border border-slate-200 px-3 py-2">
              <div className="flex items-center gap-1 text-[11px] uppercase tracking-wide text-ink-faint">NPV at {(prev * 100).toFixed(0)}%{binary && <InfoTip w={260}>{METRIC_HELP.npv}</InfoTip>}</div>
              <div className="tnum text-xl font-bold text-brand-700">{pctOrNd(pv.npv)}</div>
              <div className="text-[11px] text-ink-faint">observed {pctOrNd(c.npv)}</div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

// ---- Results: multiclass ----

// Results page for multiclass classification.
function ResultsMulticlass({ cfg, set, ex, onReopen, cutoff, onCutoff, onRestart, onEdit, onExport, tourOpen, onCloseTour }) {
  const [panelSel] = useSyncedN("panelSel", null);
  const [panelEvalV] = useSyncedN("panelEvalV", 0);
  const raw = useMemo(() => getMulticlass(cfg.mode === "panel" && panelSel != null ? { ...cfg, __panelSel: panelSel } : cfg), [cfg, panelSel, panelEvalV]); // eslint-disable-line react-hooks/exhaustive-deps
  const perModel = raw.perModel;
  const nSeeds = perModel[0]?.perseed.length || 1;
  const rep = raw.repIdx;

  const bestModel = cfg.mode === "panel" ? perModel[0] : perModel.reduce((a, b) => (b.summary.macroAuc.mean > a.summary.macroAuc.mean ? b : a), perModel[0]);

  const [tileId, setTileId] = useState(null);
  const sm = perModel.find((m) => m.id === tileId) || bestModel;
  const pm = (sel) => (sel ? sm.summary[sel] : sm.summary);
  const withSD = (v, sd) => (nSeeds > 1 && sd ? `${v.toFixed(2)} ± ${sd.toFixed(2)}` : v.toFixed(2));
  const leadNote = cfg.mode === "panel" ? ` Shown for ${sm.name}. Use the tabs above the boxes to switch.` : perModel.length > 1 ? ` Shown for ${sm.name}. Use the model tabs above the boxes to switch. ${bestModel.name} leads by macro-AUC.` : "";

  const tabs = useMemo(() => {
    const t = [...(cfg.mode === "panel" ? [["pareto", "Pareto front"]] : []), ["confusion", "Confusion"], ["roc", "ROC"], ["pr", "PR curve"], ["metrics", "Class metrics"], ["predvals", "Predictive values"], ["imp", "Importance"]];
    if (cfg.mode === "compare_models" && perModel.length >= 2) t.push(["consensus", "Consensus"]);
    if (cfg.shap) t.push(["shap", "SHAP"]);
    if (cfg.lime) t.push(["lime", "LIME"]);
    if (nSeeds > 1) t.push(["runs", "Stability"]);
    return t;
  }, [cfg.shap, cfg.lime, cfg.mode, perModel.length, nSeeds]);
  const PLOT_TITLES = {
    confusion: "Confusion matrix", roc: "ROC curve (one-vs-rest)", pr: "Precision-Recall curve",
    metrics: "Per-class metrics", predvals: "Predictive values vs prevalence (one-vs-rest)",
    imp: "Feature importance", shap: "SHAP summary by class", consensus: consensusTitle(perModel.length), runs: "Metric stability across seeds",
    pareto: "Pareto front of the panel search",
  };
  const [tab, setTab] = useState(tabs[0][0]);

  const cut = useCutoff({ max: maxTopN(perModel), total: (cfg.selectedFeatures || FEATURES_ALL).length, value: cutoff, onChange: onCutoff });
  const STAB_METRICS = [["macroAuc", "Macro-AUC"], ["macroAuprc", "Macro-AUPRC"], ["balAcc", "Balanced accuracy"], ["macroF1", "Macro-F1"]];
  const [stabMetric, setStabMetric] = useState("macroAuc");

  const showRuns = nSeeds > 1;
  const [runIdx, setRunIdx] = useSyncedN("run", rep);
  const runOf = (m) => m.runs[Math.min(runIdx, m.runs.length - 1)] || m.runs[0];

  const atRun = (m) => { const r = runOf(m); return { ...m, importance: r.importance ?? m.importance, shap: r.shap ?? m.shap, shapClass: r.shapClass ?? m.shapClass, lime: r.lime ?? m.lime, limeClass: r.limeClass ?? m.limeClass, limeCases: r.limeCases ?? m.limeCases }; };
  const seedNums = perModel[0]?.perseed.map((p) => p.seed) || [];

  const tiles = [
    {
      label: "Macro-AUC", value: withSD(pm("macroAuc").mean, pm("macroAuc").sd), sub: perModel.length > 1 && sm === bestModel && cfg.mode !== "panel" ? `${sm.name} · leading` : sm.name,
      info: <>{MC_METRIC_HELP.macroAuc}{leadNote}</>, tour: MC_METRIC_HELP.macroAuc
    },
    { label: "Balanced acc.", value: withSD(pm("balAcc").mean, pm("balAcc").sd), info: <>{mcBalHelp(raw.classes.length)}{leadNote}</>, tour: mcBalHelp(raw.classes.length) },
    { label: "Macro-F1", value: withSD(pm("macroF1").mean, pm("macroF1").sd), info: <>{MC_METRIC_HELP.macroF1}{leadNote}</>, tour: MC_METRIC_HELP.macroF1 },
    { label: "Macro-AUPRC", value: withSD(pm("macroAuprc").mean, pm("macroAuprc").sd), info: <>{MC_METRIC_HELP.macroAuprc}{leadNote}</>, tour: MC_METRIC_HELP.macroAuprc },
  ];
  if (cfg.mode === "panel") panelTiles(cfg, tiles, panelShownK(panelOut(cfg), panelSel));
  const PLOT_HELP_BASE = {
    confusion: "Rows are the true classes and columns the predicted classes. Each cell shows the number of samples, averaged over the outer test splits of the selected run, and below it the percentage of that true class. Diagonal cells (blue) are correct classifications, and off-diagonal cells (amber) are misclassifications, with darker shading for higher percentages.",
    roc: <>One ROC curve per class, each comparing that class against all other classes (one-vs-rest), plotting the true positive rate (sensitivity of class <Tex m={String.raw`k`} />) against the false positive rate (1 − specificity of class <Tex m={String.raw`k`} />) across all classification thresholds. The black dashed curve is the macro-average across classes. Curves closer to the top-left corner indicate better discrimination, and the diagonal line represents chance level. The shaded bands show the variation across the outer test splits (±1 SD), and the legend gives each class's AUC and number of samples (n). When a class is rare, ROC can appear optimistic, so interpret it together with the precision-recall curve.</>,
    pr: <>One precision-recall curve per class, each comparing that class against all other classes (one-vs-rest), plotting precision (PPV of class <Tex m={String.raw`k`} />) against recall (sensitivity of class <Tex m={String.raw`k`} />) across all classification thresholds. Each dashed line, in the class's color, is the chance level for that class, equal to its prevalence. Curves further above their line indicate better performance. The shaded bands show the variation across the outer test splits (±1 SD), and the legend gives each class's area under the curve (AUPRC) and number of samples (n).</>,
    metrics: "A table of one-vs-rest metrics for each class, with its number of samples (n) and prevalence, followed by the macro average and the prevalence-weighted average across classes. Sensitivity, specificity, PPV and NPV show 95% confidence intervals below their values. PPV, NPV and F1 also depend on how common the class is. The bar chart below ranks the classes by the metric selected with the buttons.",
    predvals: "For the class selected with the buttons, compared against all other classes (one-vs-rest), this plot shows how the PPV and NPV of the selected class change with its prevalence, while its sensitivity and specificity are held fixed. The gray dashed line marks the prevalence observed in this cohort, and the red line marks the prevalence set with the slider, with the corresponding PPV and NPV shown on the right. It assumes that the other classes keep their relative proportions.",
    imp: "Features are ranked by their importance to the model, from highest to lowest. Longer bars indicate features the model relies on more strongly, with the most important feature scaled to 100. Importance shows the strength of a feature's influence, not whether it increases or decreases the prediction. See SHAP for direction. Use the Top N or Top % control to show more or fewer features.",
    shap: SHAP_MULTICLASS_HELP,
    consensus: consensusHelp(perModel.length),
    pareto: PARETO_HELP,
    lime: LIME_HELP,
    runs: "The metric selected with the buttons is shown for each run as a dot, together with a normal curve fitted to the mean and standard deviation across runs. The gray dashed line marks the mean, and the red line marks the run selected in \"Run to inspect\", whose results are shown in the other plots. A narrower distribution indicates that performance is stable across different data splits.",
  };
  const PLOT_HELP = modeHelp(PLOT_HELP_BASE, cfg, perModel.length);
  const HOW = howToRead(tabs, cfg, perModel.length);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const resultsTour = useMemo(() => buildResultsTour({ cfg, nModels: perModel.length, tiles, tabs, setTab, titles: PLOT_TITLES, help: HOW, showRuns }), [tabs, showRuns, cfg, perModel.length]);

  return (
    <ResultsShell tiles={tiles} tileModels={perModel} tileModel={sm.id} onTileModel={setTileId} tabs={tabs} tab={tab} setTab={setTab} plotHelp={HOW} titles={PLOT_TITLES}
      onRestart={onRestart} onEdit={onEdit} onExport={onExport} tourOpen={tourOpen} onCloseTour={onCloseTour} resultsTour={resultsTour}
      controls={showRuns && (
        <div data-tour="runsel" className="mb-4 flex flex-wrap items-center gap-3 rounded-xl border border-slate-200 bg-white p-3">
          <span className="text-sm font-semibold text-ink">Run to inspect:</span>
          <Select className="h-9 w-64" value={runIdx} onChange={(e) => setRunIdx(+e.target.value)}>
            {seedNums.map((sd, i) => <option key={i} value={i}>Seed {sd}{i === rep ? " · representative" : ""}</option>)}
          </Select>
          <button onClick={() => setRunIdx(rep)} className="text-sm font-semibold text-brand-700 hover:underline">Reset to representative</button>
          <span className="text-xs text-ink-faint">Confusion matrix, ROC, PR &amp; class metrics below reflect this run.</span>
        </div>
      )}
      top={cfg.mode === "panel" && <PanelTop cfg={cfg} />} footer={cfg.mode === "panel" && <PanelReanalyse cfg={cfg} onReopen={onReopen} />}
      dataset={{ name: cfg.datasetName, chips: [["samples", raw.total], [cfg.mode === "panel" ? "candidates" : "features", (cfg.selectedFeatures || FEATURES_ALL).length], cfg.mode === "panel" ? ["", `Seed ${panelSeed(cfg)}`] : ["seed" + (nSeeds > 1 ? "s" : ""), nSeeds], ["imbalance", `${raw.imbalanceRatio.toFixed(1)}:1`]], classes: raw.classes }}
      guide={<MiniGuide items={MC_GUIDE_ITEMS()} plots={tabs.map(([id]) => [PLOT_TITLES[id] || id, PLOT_HELP[id]]).filter(([, v]) => v)} cfg={cfg} nModels={perModel.length} />}>
      {tab === "pareto" && <ParetoTab cfg={cfg} />}
      {tab === "confusion" && perModel.map((m) => <ModelSection key={m.id} name={m.name}><div className="flex justify-center"><ConfusionMatrix matrix={runOf(m).confusion} classes={m.classes} /></div></ModelSection>)}
      {tab === "roc" && perModel.map((m) => <ModelSection key={m.id} name={`${m.name} · macro-AUC ${m.summary.macroAuc.mean.toFixed(2)}`}><div className="flex justify-center"><MultiRoc series={runOf(m).perClass} macro={{ roc: runOf(m).macroRoc, auc: runOf(m).macroAucRun }} /></div></ModelSection>)}
      {tab === "pr" && perModel.map((m) => <ModelSection key={m.id} name={`${m.name} · macro-AUPRC ${runOf(m).macroAuprc.toFixed(2)}`}><div className="flex justify-center"><PrCurves series={runOf(m).perClass} /></div></ModelSection>)}
      {tab === "metrics" && perModel.map((m) => <ModelSection key={m.id} name={m.name}><DiagnosticTable perClass={runOf(m).perClass} avg={runOf(m).avg} /><div className="mt-4"><ClassMetricPicker perClass={runOf(m).perClass} /></div></ModelSection>)}
      {tab === "predvals" && perModel.map((m) => <ModelSection key={m.id} name={m.name}><PrevalenceExplorer perClass={runOf(m).perClass} /></ModelSection>)}
      {tab === "imp" && <ImpSectionTab items={perModel.map(atRun).map((m) => ({ key: m.id, name: m.name, importance: m.importance }))} total={(cfg.selectedFeatures || FEATURES_ALL).length} cfg={cfg} ctl={cut} />}
      {tab === "shap" && <ShapClassSummaryTab items={perModel.map(atRun).map((m) => ({ key: m.id, name: m.name, shap: m.shap, shapClass: m.shapClass }))} classes={raw.classes} total={(cfg.selectedFeatures || FEATURES_ALL).length} cfg={cfg} impCut={cut} />}
      {tab === "lime" && <LimeTab res={{ perModel: perModel.map(atRun) }} cfg={cfg} classes={raw.classes.map((c) => c.name)} impCut={cut} />}
      {tab === "consensus" && <ConsensusTab res={{ perModel: perModel.map(atRun) }} cfg={cfg} set={set} ctl={cut} onReopen={onReopen} />}
      {tab === "runs" && <div>
        <div className="mb-3 flex flex-wrap items-center gap-2">
          <span className="text-sm font-medium text-ink">Metric:</span>
          {STAB_METRICS.map(([k, lbl]) => <Toggle key={k} selected={stabMetric === k} onClick={() => setStabMetric(k)}>{lbl}</Toggle>)}
        </div>
        <AucDist perModel={perModel.map((m) => ({ ...m, stat: m.stats?.[stabMetric], perseed: m.perseed.map((p) => ({ ...p, auc: p[stabMetric] })) }))} selIdx={runIdx} />
      </div>}
    </ResultsShell>
  );
}

// ---- Results: survival ----

// Survival metrics of each model (or of the selected panel and all candidates) side by side, the best value of each
// column in bold. With several runs the C-index is the mean ± SD over runs; the other columns are from the selected run.
function SurvMetricsTable({ models, runOf, multi }) {
  const ok = (v) => v != null && Number.isFinite(v);
  const f3 = (v) => (ok(v) ? v.toFixed(3) : "—");
  const f2 = (v) => (ok(v) ? v.toFixed(2) : "—");
  const fp = (v) => (!ok(v) ? "—" : v < 0.001 ? "< 0.001" : v.toFixed(3));
  const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
  const rows = models.map((m) => {
    const r = runOf(m);
    const cs = m.perseed.map((x) => x.cIndex).filter(ok);
    const c = multi && cs.length ? mean(cs) : r.cIndex;
    const cSd = multi && cs.length > 1 ? Math.sqrt(cs.reduce((a, x) => a + (x - c) ** 2, 0) / (cs.length - 1)) : null;
    return { id: m.id, name: m.name, c, cSd, ibs: r.ibs, iAuc: r.iAuc, calib: r.calib, p: r.km?.logrankP, hr: r.km?.hrGroup };
  });
  const pick = (k, score) => {
    const v = rows.map((r) => (ok(r[k]) ? score(r[k]) : null));
    const b = Math.max(...v.filter((x) => x != null));
    return v.map((x) => rows.length > 1 && x != null && x === b);
  };
  const best = { c: pick("c", (x) => x), ibs: pick("ibs", (x) => -x), iAuc: pick("iAuc", (x) => x), calib: pick("calib", (x) => -Math.abs(x - 1)), p: pick("p", (x) => -x), hr: pick("hr", (x) => x) };
  const COLS = [
    ["c", multi ? "C-index (mean ± SD)" : "C-index", (r) => <>{f3(r.c)}{r.cSd != null && <span className="text-ink-faint"> ± {f3(r.cSd)}</span>}</>],
    ["ibs", "Integrated Brier", (r) => f3(r.ibs)],
    ["iAuc", "Integrated AUC", (r) => f3(r.iAuc)],
    ["calib", "Calibration slope", (r) => f2(r.calib)],
    ["p", "Log-rank p", (r) => fp(r.p)],
    ["hr", "HR (high/low)", (r) => f2(r.hr)],
  ];
  return (
    <div className="scroll-x" data-tour="surv-metrics">
      <table className="w-full min-w-[640px] text-sm">
        <thead>
          <tr className="text-ink-faint">
            <th className="px-2 py-1.5 text-left font-semibold">Model</th>
            {COLS.map(([k, lbl]) => <th key={k} className="px-2 py-1.5 text-right font-semibold text-brand-700">{lbl}</th>)}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={r.id} className="border-t border-slate-100">
              <td className="px-2 py-1.5 font-medium text-ink">{r.name}</td>
              {COLS.map(([k, , fmt]) => <td key={k} className={`px-2 py-1.5 text-right tnum ${best[k][i] ? "font-semibold text-ink" : "text-ink-soft"}`}>{fmt(r)}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

// Results page for survival analysis.
function ResultsSurvival({ cfg, set, ex, onReopen, cutoff, onCutoff, onRestart, onEdit, onExport, tourOpen, onCloseTour }) {
  const [panelSel] = useSyncedN("panelSel", null);
  const [panelEvalV] = useSyncedN("panelEvalV", 0);
  const raw = useMemo(() => getSurvival(cfg.mode === "panel" && panelSel != null ? { ...cfg, __panelSel: panelSel } : cfg), [cfg, panelSel, panelEvalV]); // eslint-disable-line react-hooks/exhaustive-deps
  const models = raw.models;
  const nSeeds = models[0]?.perseed.length || 1;
  const rep = raw.repIdx;
  const seedNums = models[0]?.perseed.map((p) => p.seed) || [];
  const showRuns = nSeeds > 1;
  const at = (m) => m.perseed[Math.min(rep, m.perseed.length - 1)] || m.perseed[0];
  const bestC = Math.max(...models.map((m) => at(m).cIndex));
  const bestModel = cfg.mode === "panel" ? models[0] : models.find((m) => at(m).cIndex === bestC) || models[0];

  const [tileId, setTileId] = useState(null);
  const sm = models.find((m) => m.id === tileId) || bestModel;

  const tabs = useMemo(() => {
    const t = [...(cfg.mode === "panel" ? [["pareto", "Pareto front"]] : []), ["km", "KM"], ["auc", "Time AUC"], ["troc", "Time ROC"], ["brier", "Brier"], ["hr", "Hazard ratios"], ["imp", "Importance"]];
    if (cfg.mode === "compare_models" && models.length >= 2) t.push(["consensus", "Consensus"]);
    if (cfg.shap) t.push(["shap", "SHAP"]);
    if (nSeeds > 1) t.push(["runs", "C-index dist."]);
    return t;
  }, [nSeeds, cfg.shap, cfg.mode, models.length]);
  const PLOT_TITLES = {
    km: "Kaplan-Meier curve", auc: "Time-dependent AUC(t)", troc: "Time-dependent ROC", brier: "Brier score over time",
    hr: "Hazard ratios (Cox)", imp: "Feature importance", shap: "SHAP", consensus: consensusTitle(models.length), runs: "C-index distribution",
    pareto: "Pareto front of the panel search",
  };
  const [tab, setTab] = useState(tabs[0][0]);

  const [runIdx, setRunIdx] = useSyncedN("run", rep);
  const runOf = (m) => m.runs[Math.min(runIdx, m.runs.length - 1)] || m.runs[0];

  const atRun = (m) => { const r = runOf(m); return { ...m, importance: r.importance ?? m.importance, shap: r.shap ?? m.shap, shapClass: r.shapClass ?? m.shapClass, lime: r.lime ?? m.lime, limeClass: r.limeClass ?? m.limeClass, limeCases: r.limeCases ?? m.limeCases }; };

  const cut = useCutoff({ max: maxTopN(models), total: (cfg.selectedFeatures || FEATURES_ALL).length, value: cutoff, onChange: onCutoff });

  const svLeadNote = cfg.mode === "panel" ? ` Shown for ${sm.name}. Use the tabs above the boxes to switch.` : models.length > 1 ? ` Shown for ${sm.name}. Use the model tabs above the boxes to switch. ${bestModel.name} leads by C-index.` : "";
  const tiles = [
    {
      label: "C-index", value: at(sm).cIndex.toFixed(3), sub: models.length > 1 && sm === bestModel && cfg.mode !== "panel" ? `${sm.name} · leading` : sm.name,
      info: <>{SURV_METRIC_HELP.cIndex}{svLeadNote}</>, tour: SURV_METRIC_HELP.cIndex
    },
    { label: "Integrated Brier", value: sm.ibs.toFixed(3), info: <>{SURV_METRIC_HELP.ibs}{svLeadNote}</>, tour: SURV_METRIC_HELP.ibs },
    { label: "Integrated AUC", value: sm.iAuc.toFixed(3), info: <>{SURV_METRIC_HELP.iAuc}{svLeadNote}</>, tour: SURV_METRIC_HELP.iAuc },
    { label: "Calibration", value: sm.calib == null ? "—" : sm.calib.toFixed(2), sub: sm.calib == null ? "not for RSF" : undefined,
      info: <>{SURV_METRIC_HELP.calib}{svLeadNote}</>, tour: SURV_METRIC_HELP.calib },
  ];
  if (cfg.mode === "panel") panelTiles(cfg, tiles, panelShownK(panelOut(cfg), panelSel));
  const PLOT_HELP_BASE = {
    km: "Kaplan-Meier curves of the estimated survival probability over time for the low-risk and high-risk groups, split at the median predicted risk. The shaded bands are 95% confidence intervals, vertical ticks mark censored patients, and dashed lines mark the median survival of each group, also given in the legend. The log-rank p-value tests whether the two groups differ in survival, and the hazard ratio (HR, high vs low) shows how many times higher the event rate is in the high-risk group. A clear and sustained separation between the curves indicates that the risk score stratifies patients well. The table below the curves compares the C-index, integrated Brier score (lower is better), integrated AUC, calibration slope (1 is ideal), log-rank p and HR of each model side by side, with the best value of each column in bold.",
    auc: "The time-dependent AUC of the risk score at each follow-up time, averaged over the outer test splits. At each time point, it measures how well the risk score separates patients who had the event by that time from those still event-free after it, with weighting to account for censoring. The dashed line at 0.5 represents chance level. Higher values indicate better discrimination, and a stable curve shows that discrimination is maintained over follow-up.",
    troc: "One ROC curve for each time point entered above the plot. At each time point, patients who had the event by that time are compared with those still event-free after it, with weighting to account for censoring. Curves closer to the top-left corner indicate better discrimination, and the diagonal line represents chance level. The curves are averaged over the outer test splits, the shaded bands show the variation across them (±1 SD), and the legend gives the time-dependent AUC at each time point.",
    brier: "The Brier score of the predicted survival probabilities at each follow-up time, averaged over the outer test splits. It is the mean squared difference between the predicted survival probability and the observed status at that time, with weighting to account for censoring. Lower values indicate more accurate and better calibrated predictions, with 0 being perfect. The integrated Brier score (IBS), shown in the panel title, summarizes the curve over follow-up.",
    hr: "A forest plot with one row per top predictor, showing its univariable Cox hazard ratio (HR) per 1 SD increase as a diamond, with its 95% confidence interval as a horizontal line, on a log scale. HR above 1 (amber) indicates higher risk, HR below 1 (blue) indicates lower risk, and an interval that crosses the reference line at 1 is not statistically significant. The predictors shown are the top ones by importance, set with the Top N control. The hazard ratios are fitted on all samples, one predictor at a time, so they describe associations and are neither cross-validated nor adjusted for the other predictors.",
    imp: "Features are ranked by their importance to the model, from highest to lowest. Longer bars indicate features the model relies on more strongly, with the most important feature scaled to 100. Importance shows the strength of a feature's influence, not whether it increases or decreases the predicted risk. See SHAP for direction. Use the Top N or Top % control to show more or fewer features.",
    shap: SHAP_SURVIVAL_HELP,
    consensus: consensusHelp(models.length, "risk predictors", "survival model"),
    pareto: PARETO_HELP,
    runs: "The C-index of each run is shown as a dot, together with a normal curve fitted to the mean and standard deviation across runs. The gray dashed line marks the mean C-index, and the red line marks the run selected in \"Run to inspect\", whose results are shown in the other plots. A narrower distribution indicates that performance is stable across different data splits.",
  };
  const PLOT_HELP = modeHelp(PLOT_HELP_BASE, cfg, models.length);
  const HOW = howToRead(tabs, cfg, models.length);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const resultsTour = useMemo(() => buildResultsTour({ cfg, nModels: models.length, tiles, tabs, setTab, titles: PLOT_TITLES, help: HOW, showRuns }), [tabs, showRuns, cfg, models.length]);

  return (
    <ResultsShell tiles={tiles} tileModels={models} tileModel={sm.id} onTileModel={setTileId} tabs={tabs} tab={tab} setTab={setTab} plotHelp={HOW} titles={PLOT_TITLES}
      onRestart={onRestart} onEdit={onEdit} onExport={onExport} tourOpen={tourOpen} onCloseTour={onCloseTour} resultsTour={resultsTour}
      controls={showRuns && (
        <div data-tour="runsel" className="mb-4 flex flex-wrap items-center gap-3 rounded-xl border border-slate-200 bg-white p-3">
          <span className="text-sm font-semibold text-ink">Run to inspect:</span>
          <Select className="h-9 w-64" value={runIdx} onChange={(e) => setRunIdx(+e.target.value)}>
            {seedNums.map((sd, i) => <option key={i} value={i}>Seed {sd}{i === rep ? " · representative" : ""}</option>)}
          </Select>
          <button onClick={() => setRunIdx(rep)} className="text-sm font-semibold text-brand-700 hover:underline">Reset to representative</button>
          <span className="text-xs text-ink-faint">Kaplan-Meier, time-dependent AUC and Brier below reflect this run.</span>
        </div>
      )}
      top={cfg.mode === "panel" && <PanelTop cfg={cfg} />} footer={cfg.mode === "panel" && <PanelReanalyse cfg={cfg} onReopen={onReopen} />}
      dataset={{ name: cfg.datasetName, chips: [["patients", raw.nSamp], ["events", raw.nEvents], ["censored", `${Math.round((1 - raw.nEvents / raw.nSamp) * 100)}%`], [cfg.mode === "panel" ? "candidates" : "features", (cfg.selectedFeatures || FEATURES_ALL).length], cfg.mode === "panel" ? ["", `Seed ${panelSeed(cfg)}`] : ["seed" + (nSeeds > 1 ? "s" : ""), nSeeds]] }}
      guide={<MiniGuide items={SURV_GUIDE_ITEMS} plots={tabs.map(([id]) => [PLOT_TITLES[id] || id, PLOT_HELP[id]]).filter(([, v]) => v)} cfg={cfg} nModels={models.length} />}>
      {tab === "pareto" && <ParetoTab cfg={cfg} />}
      {tab === "km" && models.map((m) => <ModelSection key={m.id} name={m.name}><div className="flex justify-center"><KaplanMeier groups={runOf(m).km.groups} logrankP={runOf(m).km.logrankP} hrGroup={runOf(m).km.hrGroup} note={runOf(m).km.note} horizon={raw.horizon} /></div></ModelSection>)}
      {tab === "km" && models.length > 1 && <ModelSection name={cfg.mode === "panel" ? "Panel vs all candidates" : "Models side by side"}><SurvMetricsTable models={models} runOf={runOf} multi={nSeeds > 1} /></ModelSection>}
      {tab === "auc" && models.map((m) => <ModelSection key={m.id} name={m.name}><TimeSeriesLine points={runOf(m).timeAuc} yKey="auc" horizon={raw.horizon} refLine={0.5} yLabel="AUC(t)" color="#1E40AF" note={`iAUC ${runOf(m).iAuc.toFixed(3)}`} marks={yearMarks(cfg, raw.horizon)} /></ModelSection>)}
      {tab === "troc" && <TimeRocTab models={models.map((m) => ({ id: m.id, name: m.name, splits: runOf(m).tdSplits || [] }))} cfg={cfg} />}
      {tab === "brier" && models.map((m) => <ModelSection key={m.id} name={m.name}><TimeSeriesLine points={runOf(m).brier} yKey="b" horizon={raw.horizon} yMax={brierMax(runOf(m).brier)} yLabel="Brier(t)" color="#B45309" note={`IBS ${runOf(m).ibs.toFixed(3)} (lower is better)`} marks={yearMarks(cfg, raw.horizon)} /></ModelSection>)}
      {tab === "hr" && <HazardTab rows={raw.hr} cfg={cfg} />}
      {tab === "imp" && <ImpSectionTab items={models.map(atRun).map((m) => ({ key: m.id, name: m.name, importance: m.importance }))} total={(cfg.selectedFeatures || FEATURES_ALL).length} cfg={cfg} empty="No importance available for this survival model." ctl={cut} />}
      {tab === "shap" && <ShapSectionTab items={models.map(atRun).map((m) => ({ key: m.id, name: m.name, unit: shapUnit("survival", m.id), shap: m.shap, survshap: runOf(m).survshap }))} total={(cfg.selectedFeatures || FEATURES_ALL).length} label="Top features (SHAP)" empty="No SHAP values available." impCut={cut} />}
      {tab === "consensus" && <ConsensusTab res={{ perModel: models.map(atRun) }} cfg={cfg} set={set} ctl={cut} onReopen={onReopen} />}
      {tab === "runs" && <div><AucDist perModel={models.map((m) => ({ ...m, stat: m.stats?.cIndex }))} selIdx={runIdx} /></div>}
    </ResultsShell>
  );
}

// ---- Results: feature-set comparison ----

// Feature-set comparison results with a switch to open either set's full results.
function ResultsSetComparison(props) {
  const { cfg } = props;
  const [view, setView] = useState("cmp");
  const isBinary = cfg.task === "binary";
  const Full = isBinary ? Results : cfg.task === "survival" ? ResultsSurvival : ResultsMulticlass;
  const segs = [["cmp", "Comparison"], ["A", cfg.setALabel || "Set A"], ["B", cfg.setBLabel || "Set B"]];
  const bar = (
    <div data-tour="set-view" className="mx-auto mb-3 flex max-w-5xl flex-wrap items-center gap-2 rounded-xl border border-slate-200 bg-white p-3">
      <span className="text-sm font-semibold text-ink">View:</span>
      {segs.map(([k, lbl]) => <Toggle key={k} selected={view === k} onClick={() => setView(k)}>{lbl}</Toggle>)}
      <span className="text-xs text-ink-faint">Compare the two sets, or open either set's full results (every metric &amp; plot).</span>
    </div>
  );
  if (view === "A" || view === "B") {
    const setCfg = { ...cfg, mode: "single", featureSet: view, selectedFeatures: view === "A" ? cfg.setA : cfg.setB };
    return <div>{bar}<Full {...props} cfg={setCfg} tourOpen={false} /></div>;
  }

  return <div>{bar}{isBinary ? <Results {...props} /> : <SetComparisonView {...props} />}</div>;
}

// Comparison view for multiclass and survival tasks: metric per set, paired Wilcoxon test and importance.
function SetComparisonView({ cfg, ex, onRestart, onEdit, onExport, tourOpen, onCloseTour }) {
  const cmp = useMemo(() => getTaskSetComparison(cfg), [cfg]);
  const rows = cmp.rows;
  const nSeeds = rows[0]?.A.length || 1;
  const lead = rows.length ? rows.reduce((a, b) => (Math.max(b.medA, b.medB) > Math.max(a.medA, a.medB) ? b : a), rows[0]) : {};
  const [tab, setTab] = useState("compare");
  const [impN, setImpN] = useSyncedN("setImp", cfg.topK || 12);
  const tabs = [["compare", "Set comparison"], ["imp", "Importance"]];
  const num = (v) => (v == null ? "—" : v.toFixed(3));
  const pfmt = (p) => (p == null ? "—" : p < 0.001 ? "<0.001" : p.toFixed(3));
  const tiles = [
    { label: `${cmp.metric} · A`, value: num(lead.medA), sub: `${cmp.setA.label} · ${lead.model || ""}`, info: `The median ${cmp.metric} of feature set A (${cmp.setA.label}) across runs for the leading model, ${lead.model}. Every model is shown in the table below.` },
    { label: `${cmp.metric} · B`, value: num(lead.medB), sub: `${cmp.setB.label} · ${lead.model || ""}`, info: `The median ${cmp.metric} of feature set B (${cmp.setB.label}) across runs for the leading model.` },
    { label: "Δ (A − B)", value: (lead.delta >= 0 ? "+" : "") + num(lead.delta), info: `The median of the paired differences in ${cmp.metric} between set A and set B across runs, for the leading model. Positive values favor set A, negative values favor set B.` },
    { label: "Wilcoxon p", value: pfmt(lead.p), info: `The p-value of the paired Wilcoxon signed-rank test comparing the per-run ${cmp.metric} of the two sets, for the leading model. A p-value below 0.05, the commonly used threshold, indicates a statistically significant difference between the sets.` },
  ];
  const PLOT_HELP = {
    compare: "For each model, a box plot of the performance metric across runs for the two feature sets, where each dot is one run, the box spans the interquartile range with the median as a line, and the whiskers reach the minimum and maximum. Higher and narrower boxes indicate better and more stable performance. The table below gives, for each model, the median of each set, the median paired difference (Δ, A − B) and the paired Wilcoxon signed-rank test across runs. A small p-value (for example, below 0.05) indicates that one set consistently performs better.",
    imp: "Features are ranked by their importance to the model, from highest to lowest, shown separately for each feature set. Longer bars indicate features the model relies on more strongly, with the most important feature scaled to 100. Importance shows the strength of a feature's influence, not whether it increases or decreases the prediction. Use the Top N control to show more or fewer features.",
  };
  const HOW = howToRead(tabs, cfg, rows.length);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const resultsTour = useMemo(() => buildResultsTour({ cfg, nModels: rows.length, tiles, tabs, setTab, help: HOW }), [cmp.metric, rows.length, cfg]);
  return (
    <ResultsShell tiles={tiles} tabs={tabs} tab={tab} setTab={setTab} plotHelp={HOW}
      onRestart={onRestart} onEdit={onEdit} onExport={onExport} tourOpen={tourOpen} onCloseTour={onCloseTour} resultsTour={resultsTour}
      dataset={{ name: cfg.datasetName, chips: [[`features in ${cmp.setA.label}`, cmp.setA.n], [`features in ${cmp.setB.label}`, cmp.setB.n], ["model" + (rows.length > 1 ? "s" : ""), rows.length], ["seed" + (nSeeds > 1 ? "s" : ""), nSeeds]] }}
      guide={<MiniGuide items={setsGuideItems(cfg, cmp.metric)} plots={tabs.map(([id, label]) => [label, PLOT_HELP[id]]).filter(([, v]) => v)} cfg={cfg} nModels={rows.length} />}>
      {tab === "compare" && <div>
        <GroupedBoxplot rows={rows} labA={cmp.setA.label} labB={cmp.setB.label} />
        <div className="mt-4 overflow-hidden rounded-xl border border-slate-200">
          <table className="w-full text-sm">
            <thead className="bg-slate-50 text-ink-soft"><tr>{["Model", "N pairs", `Median (${cmp.setA.label})`, `Median (${cmp.setB.label})`, "Δ (A−B)", "W", "Wilcoxon p"].map((h) => (
              <th key={h} className="px-4 py-2 text-left font-semibold">{h}</th>))}</tr></thead>
            <tbody className="tnum divide-y divide-slate-100">
              {rows.map((r) => (
                <tr key={r.model}>
                  <td className="px-4 py-2 font-semibold text-ink">{r.model}</td>
                  <td className="px-4 py-2">{r.nPairs}</td>
                  <td className="px-4 py-2">{num(r.medA)}</td>
                  <td className="px-4 py-2">{num(r.medB)}</td>
                  <td className={`px-4 py-2 ${r.delta >= 0 ? "text-brand-700" : "text-accent"}`}>{(r.delta >= 0 ? "+" : "") + num(r.delta)}</td>
                  <td className="px-4 py-2">{r.W ?? "—"}</td>
                  <td className="px-4 py-2 font-semibold">{pfmt(r.p)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>}
      {tab === "imp" && <div>
        <TopNControl n={impN} setN={setImpN} max={Math.max(3, ...rows.map((r) => Math.max((r.impA || []).length, (r.impB || []).length, 3)))} total={Math.max((cfg.setA || []).length, (cfg.setB || []).length) || FEATURES_ALL.length} />
        <div className="grid gap-6 md:grid-cols-2">
          {rows.map((r) => (
            <div key={r.model}>
              <div className="mb-2 font-semibold text-ink">{r.model}</div>
              <div className="grid gap-4">
                <div><div className="mb-1 text-xs font-semibold text-brand-700">{cmp.setA.label}</div>{r.impA.length ? <ImportanceBars items={r.impA} n={impN} color="#1E40AF" /> : <p className="text-sm text-ink-faint">No importance available.</p>}</div>
                <div><div className="mb-1 text-xs font-semibold text-accent">{cmp.setB.label}</div>{r.impB.length ? <ImportanceBars items={r.impB} n={impN} /> : <p className="text-sm text-ink-faint">No importance available.</p>}</div>
              </div>
            </div>
          ))}
        </div>
      </div>}
    </ResultsShell>
  );
}

// ---- Results: binary ----

// Results page for binary classification (also the comparison view for binary feature sets).
function Results({ cfg, set, ex, onReopen, cutoff, onCutoff, onRestart, onEdit, onExport, tourOpen, onCloseTour }) {
  const [panelSel] = useSyncedN("panelSel", null);
  const [panelEvalV] = useSyncedN("panelEvalV", 0);
  const raw = useMemo(() => getResults(cfg.mode === "panel" && panelSel != null ? { ...cfg, __panelSel: panelSel } : cfg), [cfg, panelSel, panelEvalV]); // eslint-disable-line react-hooks/exhaustive-deps
  const setCmp = useMemo(() => (cfg.mode === "compare_sets" ? getSetComparison(cfg) : null), [cfg]);
  const isSets = cfg.mode === "compare_sets";

  const combos = useMemo(() => (!isSets ? [] : setCmp.rows.flatMap((r) => [
    { id: `${r.model}|A`, name: `${r.model} · ${cfg.setALabel}`, stat: r.statA, perseed: r.A.map((a) => ({ auc: a })) },
    { id: `${r.model}|B`, name: `${r.model} · ${cfg.setBLabel}`, stat: r.statB, perseed: r.B.map((a) => ({ auc: a })) },
  ])), [isSets, setCmp, cfg.setALabel, cfg.setBLabel]);

  const nSeeds = isSets ? (setCmp.rows[0]?.A.length || 1) : (raw.perModel[0]?.perseed.length || 1);
  const seedNums = isSets ? (setCmp.seeds || []) : (raw.perModel[0]?.perseed.map((p) => p.seed) || []);
  const repIdx = isSets ? setCmp.repIdx : raw.repIdx;
  const [runIdx, setRunIdx] = useSyncedN("run", repIdx);
  const res = useMemo(() => ({ perModel: projectRun(raw.perModel, runIdx) }), [raw, runIdx]);
  const showRuns = nSeeds > 1;

  const tabs = useMemo(() => {
    if (isSets) {
      const t = [["featset", "Feature sets"], ["imp", "Importance"]];
      if (cfg.shap) t.push(["shap", "SHAP"]);
      if (cfg.lime) t.push(["lime", "LIME"]);
      if (showRuns) t.push(["runs", "AUC dist."]);
      return t;
    }
    const t = [...(cfg.mode === "panel" ? [["pareto", "Pareto front"]] : []), ["perf", "ROC"], ["pr", "PR curve"], ["predvals", "Predictive values"], ["imp", "Importance"]];
    if (cfg.mode === "compare_models" && cfg.models.length >= 2) t.push(["consensus", "Consensus"]);
    if (cfg.shap) t.push(["shap", "SHAP"]);
    if (cfg.lime) t.push(["lime", "LIME"]);
    if (showRuns) t.push(["runs", "AUC dist."]);
    return t;
  }, [isSets, cfg.shap, cfg.lime, cfg.mode, cfg.models.length, showRuns]);
  const PLOT_TITLES = {
    perf: "ROC curve", pr: "Precision-Recall curve", predvals: "Predictive values vs prevalence", imp: "Feature importance",
    shap: "SHAP feature importance and beeswarm", lime: "LIME explanation", consensus: consensusTitle(res.perModel.length),
    runs: "AUC distribution", featset: "Feature-set comparison", pareto: "Pareto front of the panel search",
  };
  const [tab, setTab] = useState(tabs[0][0]);

  const cut = useCutoff({ max: maxTopN(res.perModel), total: (cfg.selectedFeatures || FEATURES_ALL).length, value: cutoff, onChange: onCutoff });

  const multiModel = res.perModel.length > 1;
  const lead = cfg.mode === "panel" ? res.perModel[0] : res.perModel.length ? res.perModel.reduce((a, b) => (b.auc > a.auc ? b : a), res.perModel[0]) : null;
  const consN = cut.n;
  const hasConsensus = cfg.mode === "compare_models" && res.perModel.length >= 2;

  const [tileId, setTileId] = useState(null);
  const sm = res.perModel.find((m) => m.id === tileId) || lead;
  const smSub = multiModel ? (sm === lead && cfg.mode !== "panel" ? `${sm?.name} · leading` : sm?.name) : undefined;
  const leadNote = cfg.mode === "panel" ? <span className="mt-1.5 block border-t border-slate-100 pt-1.5 text-ink-faint">Shown for {sm?.name}. Use the tabs above the boxes to switch.</span> : multiModel ? <span className="mt-1.5 block border-t border-slate-100 pt-1.5 text-ink-faint">Shown for {sm?.name}. Use the model tabs above the boxes to switch. {lead?.name} leads by AUC.</span> : null;

  const auprcHelp = `Area under the precision-recall curve. It measures how well the model identifies the positive class, from the positive-class prevalence (chance, ${Math.round(binaryPrevalence(cfg) * 100)}% here) to 1.0 (perfect).`;
  const tiles = [
    {
      label: "AUC", value: (sm?.auc ?? 0).toFixed(2), sub: multiModel ? smSub : sm?.name,
      info: <>{METRIC_HELP.auc}<span className="mt-1.5 block border-t border-slate-100 pt-1.5 text-ink-faint">≥0.9 excellent · 0.8–0.9 very good · 0.7–0.8 good · 0.6–0.7 acceptable · &lt;0.6 poor</span>{leadNote}</>
    },
    {
      label: "AUPRC", value: (sm?.auprc ?? 0).toFixed(2), sub: smSub,
      info: <>{auprcHelp}{leadNote}</>
    },
    { label: "Balanced acc.", value: (sm?.bal ?? 0).toFixed(2), sub: smSub, info: <>{METRIC_HELP.bal}{leadNote}</> },
    cfg.mode === "panel" ? { label: "Sensitivity", value: (sm?.sen ?? 0).toFixed(2), sub: smSub, info: METRIC_HELP.sen } : {
      label: "Runs", value: nSeeds, sub: nSeeds > 1 ? `representative = seed ${seedNums[repIdx]}` : "single run",
      info: nSeeds > 1 ? "The number of runs, each with a different random split of the data. The plots show the representative run, the one closest to the average performance of all models." : "A single training run."
    },
  ];
  if (cfg.mode === "panel") panelTiles(cfg, tiles, panelShownK(panelOut(cfg), panelSel));
  if (hasConsensus) tiles.push({ label: "Consensus", value: consensusOf(res.perModel, consN, consensusVoteThreshold(cfg, res.perModel.length)).consensus.length, sub: "shared biomarkers", info: `The number of features selected by at least ${consensusVoteThreshold(cfg, res.perModel.length)} models (Model agreement), using each model's top features.` });
  else if (isSets) tiles.push({ label: "Feature sets", value: 2, sub: "compared", info: "Two feature sets are compared across models and seeds with a paired test." });

  const nShown = isSets ? setCmp.rows.length : res.perModel.length;
  const help = howToRead(tabs, cfg, nShown);
  const tileTour = tiles.map((t) => ({ ...t, tour: {
    AUC: `${METRIC_HELP.auc} Bands: ≥0.9 excellent, 0.8–0.9 very good, 0.7–0.8 good, 0.6–0.7 acceptable, <0.6 poor.`,
    AUPRC: auprcHelp,
    "Balanced acc.": METRIC_HELP.bal,
  }[t.label] }));
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const resultsTour = useMemo(() => buildResultsTour({ cfg, nModels: nShown, tiles: tileTour, tabs, setTab, titles: PLOT_TITLES,
    help, showRuns }), [tabs, showRuns, isSets, cfg, nShown]);

  return (
    <div className="mx-auto max-w-5xl">
      <DatasetStrip name={cfg.datasetName}
        chips={[["samples", (ex?.counts?.[cfg.pos] || 0) + (ex?.counts?.[cfg.neg] || 0)],
          ...(isSets ? [[`features in ${cfg.setALabel || "Set A"}`, (cfg.setA || []).length], [`features in ${cfg.setBLabel || "Set B"}`, (cfg.setB || []).length]] : [[cfg.mode === "panel" ? "candidates" : "features", (cfg.selectedFeatures || FEATURES_ALL).length]]),
          cfg.mode === "panel" ? ["", `Seed ${panelSeed(cfg)}`] : ["seed" + (nSeeds > 1 ? "s" : ""), nSeeds]]}
        classes={[{ name: `${cfg.pos} (positive)`, n: ex?.counts?.[cfg.pos] ?? 0, color: QC_COLORS[0] }, { name: cfg.neg, n: ex?.counts?.[cfg.neg] ?? 0, color: QC_COLORS[1] }]} />
      <SummaryTiles tiles={tiles} models={multiModel ? res.perModel : null} model={sm?.id} onModel={setTileId} extra={cfg.mode === "panel" && <PanelTop cfg={cfg} />} />

      {cfg.mode === "single" && res.perModel.length === 1 && (
        <div className="mb-3 flex items-start gap-2 rounded-xl border border-brand-100 bg-brand-50/60 px-4 py-2.5 text-sm text-brand-700">
          <Lightbulb size={16} className="mt-0.5 shrink-0" />
          <div>Want biomarkers that hold up across methods? Go back to <b>Analysis → Compare algorithms</b> and pick a few models to see the <b>consensus</b> features they all agree on.</div>
        </div>
      )}

      <div className="mb-3 flex items-center justify-end gap-2">
        <Button variant="subtle" size="sm" onClick={onRestart} data-tour="results-restart"><RotateCcw size={14} /> New analysis</Button>
      </div>

      {showRuns && (
        <div data-tour="runsel" className="mb-4 flex flex-wrap items-center gap-3 rounded-xl border border-slate-200 bg-white p-3">
          <span className="text-sm font-semibold text-ink">Run to inspect:</span>
          <Select className="h-9 w-64" value={runIdx} onChange={(e) => setRunIdx(+e.target.value)}>
            {seedNums.map((sd, i) => (
              <option key={i} value={i}>Seed {sd}{i === repIdx ? " · representative" : ""}</option>
            ))}
          </Select>
          <button onClick={() => setRunIdx(repIdx)} className="text-sm font-semibold text-brand-700 hover:underline">Reset to representative</button>
          <span className="text-xs text-ink-faint">ROC &amp; importance below reflect this run.</span>
        </div>
      )}

      <CollapsibleCard title="Result views" tour="results-tabs" bodyClass="p-3">
        <FolderTabs scroll tabs={tabs} value={tab} onChange={setTab}>
          <div key={tab} data-tour="results-body" className="swap-in">
            <div className="mb-3 flex items-center justify-between gap-2 border-b border-slate-100 pb-2.5">
              <div className="text-sm font-semibold text-ink">{PLOT_TITLES[tab] || (tabs.find(([id]) => id === tab) || [, ""])[1]}</div>
              <InfoTip side="bottom" w={340} text="How to read this">{help[tab]}</InfoTip>
            </div>
            <div>
              {tab === "pareto" && <ParetoTab cfg={cfg} />}
              {tab === "perf" && <PerfTab res={res} cfg={cfg} />}
              {tab === "pr" && <PrTabBinary res={res} cfg={cfg} />}
              {tab === "predvals" && res.perModel.map((m) => (
                <ModelSection key={m.id} name={m.name}>
                  <PrevalenceExplorer binary perClass={[{ cls: cfg.pos, sensitivity: m.pooled?.sen ?? null, specificity: m.pooled?.spe ?? null, prevalence: m.pooled?.prevalence ?? binaryPrevalence(cfg), ppv: m.pooled?.ppv ?? null, npv: m.pooled?.npv ?? null }]} />
                </ModelSection>
              ))}
              {tab === "imp" && (isSets ? <SetImpTab rows={setCmp.rows} cfg={cfg} idx={runIdx} /> : <ImpTab res={res} cfg={cfg} ctl={cut} />)}
              {tab === "shap" && <ShapTab res={res} cfg={cfg} impCut={cut} />}
              {tab === "lime" && <LimeTab res={res} cfg={cfg} impCut={cut} />}
              {tab === "consensus" && <ConsensusTab res={res} cfg={cfg} set={set} ctl={cut} onReopen={onReopen} />}
              {tab === "featset" && <FeatureSetTab data={setCmp} cfg={cfg} idx={runIdx} />}
              {tab === "runs" && (
                <div>
                  <AucDist perModel={isSets ? combos : raw.perModel.map((m) => ({ ...m, stat: m.stats?.auc }))} selIdx={runIdx} />
                </div>
              )}
            </div>
          </div>
        </FolderTabs>
      </CollapsibleCard>

      <div data-tour="results-guide"><GuidePanel tabs={tabs} nModels={isSets ? setCmp.rows.length : res.perModel.length} cfg={cfg} /></div>

      <div className="mt-6 flex items-center justify-between">
        <Button variant="ghost" onClick={onEdit}><ArrowLeft size={16} /> Back</Button>
        <div className="flex flex-wrap items-center justify-end gap-2">
          {cfg.mode === "panel" && <PanelReanalyse cfg={cfg} onReopen={onReopen} />}
          <Button onClick={onExport} data-tour="results-export">Export figures &amp; data <ArrowRight size={16} /></Button>
        </div>
      </div>
      <Tour steps={resultsTour} open={tourOpen} onClose={onCloseTour} />
    </div>
  );
}

// ---- Export: figure cards and controls ----

// Figure file formats and resolution presets offered for export.
const FORMATS = ["png", "jpg", "pdf", "tiff"];
const DPI_OPTS = ["300", "600", "custom"];

// Export resolution in DPI, clamped to 72-1200 for a custom value.
const dpiValue = (s) => (s.dpiMode === "custom" ? Math.max(72, Math.min(1200, Math.round(+s.dpiCustom) || 300)) : +s.dpiMode);

// Returns a ref setter and the current width of that element.
function useElementWidth() {
  const [el, setEl] = useState(null);
  const [w, setW] = useState(0);
  useEffect(() => {
    if (!el || typeof ResizeObserver === "undefined") return undefined;
    const ro = new ResizeObserver(([e]) => setW(Math.floor(e.contentRect.width)));
    ro.observe(el);
    return () => ro.disconnect();
  }, [el]);
  return [setEl, w];
}

// Figure previews shrink with the card but never below 60% of their natural width.
const MIN_PREVIEW = 0.6;
// Tall figure previews shrink to fit the preview box height, down to a minimum width.
const PREVIEW_MAX_H = 552, PREVIEW_MIN_W = 320;
const previewWidth = (natural, box) => (box ? Math.max(Math.min(natural, box), natural * MIN_PREVIEW) : natural);
// Lower-case, dash-separated version of a string for file names.
const slug = (s) => s.trim().toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 60);
// Fetches the app icon as a data URL for embedding in reports ("" on failure).
async function appIconDataUrl() {
  try {
    const res = await fetch("/icon.png");
    if (!res.ok) return "";
    const blob = await res.blob();
    return await new Promise((resolve) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result || ""));
      reader.onerror = () => resolve("");
      reader.readAsDataURL(blob);
    });
  } catch {
    return "";
  }
}

// Export card for one figure: live preview with title, exported size, format controls and download.
function FigureCard({ f, card, onChange, onDownload, registerRef }) {
  const shownTitle = useDebounced(card.title, 600);
  const [open, setOpen] = useState(true);

  const [boxRef, boxW] = useElementWidth();
  const plotRef = useRef(null);
  const wIn = +card.wIn || 6.5, dpi = dpiValue(card), pt = +card.titleSize || 18;
  const [size, setSize] = useState(null);
  const fitRef = useRef(null);
  const [hPerW, setHPerW] = useState(null);
  useEffect(() => {
    const el = fitRef.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => {
      if (!el.offsetWidth) return;
      const r = el.offsetHeight / el.offsetWidth;
      setHPerW((old) => (old != null && Math.abs(old - r) < 0.01 ? old : r));
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  const fitW = hPerW ? Math.max(PREVIEW_MIN_W, PREVIEW_MAX_H / hPerW) : Infinity;
  const pw = Math.min(previewWidth(wIn * 96, boxW), fitW);
  const ppi = pw / wIn;
  const titlePx = (pt / 72) * ppi, bandPx = titlePx + 0.16 * ppi;
  useEffect(() => {
    const svgs = [...(plotRef.current?.querySelectorAll("svg") || [])];
    if (!svgs.length) { setSize(null); return; }
    const pxW = Math.round(wIn * dpi), gap = Math.round(0.14 * dpi);
    const titleH = shownTitle ? Math.round((pt / 72) * dpi) + Math.round(0.16 * dpi) : 0;
    const hs = svgs.map((sv) => { const vb = (sv.getAttribute("viewBox") || "0 0 260 260").split(/\s+/).map(Number); return Math.round(pxW * (vb[3] / vb[2])); });
    const pxH = titleH + hs.reduce((a, b) => a + b, 0) + gap * (hs.length - 1);
    setSize({ pxW, pxH, hIn: pxH / dpi });
  }, [wIn, dpi, pt, shownTitle, f]);
  return (
    <Card className="overflow-hidden">
      <div className="flex flex-wrap items-center gap-3 border-b border-slate-100 p-3.5">
        <button type="button" onClick={() => setOpen((o) => !o)} aria-expanded={open} className="min-w-0 flex-1 truncate text-left font-semibold text-ink">{f.label}</button>
        <button type="button" onClick={() => setOpen((o) => !o)} aria-expanded={open} aria-label={open ? "Collapse" : "Expand"} className="shrink-0 rounded-md p-1 hover:bg-slate-100">
          <ChevronDown size={18} className={`text-ink-faint transition-transform ${open ? "rotate-180" : ""}`} />
        </button>
      </div>

      <div className={`grid gap-5 p-4 md:grid-cols-[minmax(0,1fr)_240px] ${open ? "" : "hidden"}`}>
        <div className="order-2 min-w-0 rounded-lg border border-slate-100 bg-white p-3 md:order-1">
          <div ref={boxRef} className="max-h-[560px] overflow-auto overscroll-contain" data-scroll-preview>
          <div ref={fitRef} className="export-fit mx-auto" style={{ width: pw }}>
            {shownTitle && (
              <div className="overflow-hidden whitespace-nowrap text-center font-bold text-ink"
                style={{ fontFamily: "Arial, Helvetica, sans-serif", fontSize: titlePx, height: bandPx, lineHeight: `${bandPx}px` }}>{shownTitle}</div>
            )}
            <div ref={(el) => { plotRef.current = el; registerRef(el); }}>
              <PlotColorsCtx.Provider value={card.plotColors || null}>{f.node}</PlotColorsCtx.Provider>
            </div>
          </div>
          </div>
          {size && (
            <div className="tnum mt-2 text-center text-[11px] text-ink-faint">
              Exported: {wIn.toFixed(1)} × {size.hIn.toFixed(1)} in at {dpi} DPI = {size.pxW.toLocaleString("en-US")} × {size.pxH.toLocaleString("en-US")} px
            </div>
          )}
        </div>
        <div className="order-1 space-y-3 md:order-2">
          <Field label="Title" hint="Shown above the plot (updates when you pause typing) and printed on the exported image. Clear it to remove the title and shrink the figure.">
            <input className="h-9 w-full rounded-lg border border-slate-300 px-3 text-sm"
              placeholder="No title" value={card.title} onChange={(e) => onChange({ title: e.target.value })} />
          </Field>
          <FormatControls st={card} up={onChange} />
          <PlotColorControls slots={f.colorSlots} value={card.plotColors} onChange={(v) => onChange({ plotColors: v })} />
        </div>
      </div>
      {open && (
        <div className="flex justify-end border-t border-slate-100 px-4 py-3">
          <LoadingButton size="sm" onClick={onDownload} loadingLabel={`Preparing ${card.fmt.toUpperCase()}…`}><ImageIcon size={14} /> Download {card.fmt.toUpperCase()}</LoadingButton>
        </div>
      )}
    </Card>
  );
}

// Format, DPI, width, title size and background controls for figure export.
function FormatControls({ st, up, idBase, hideBg, titleToggle }) {
  return (
    <>
      <Field label="Format">
        <div className="flex flex-wrap gap-1.5">
          {FORMATS.map((f) => (
            <Toggle key={f} selected={st.fmt === f} onClick={() => up({ fmt: f })}>{f.toUpperCase()}</Toggle>
          ))}
        </div>
      </Field>
      <Field label="Resolution (DPI)">
        <div className="flex flex-wrap items-center gap-1.5">
          {DPI_OPTS.map((d) => (
            <Toggle key={d} selected={st.dpiMode === d} onClick={() => up({ dpiMode: d })}>{d === "custom" ? "Custom" : d}</Toggle>
          ))}
          {st.dpiMode === "custom" && (
            <input type="number" min={72} max={1200} value={st.dpiCustom} onChange={(e) => up({ dpiCustom: e.target.value })}
              className="h-8 w-20 rounded-lg border border-slate-300 px-2 text-sm" />
          )}
        </div>
      </Field>
      <Field label={`Width: ${(+st.wIn).toFixed(1)} in`}>
        <RangeSlider min={4} max={12} step={0.5} value={st.wIn}
          onChange={(e) => up({ wIn: e.target.value })} />
      </Field>
      <Field label={titleToggle && st.noTitle ? "Title" : `Title size: ${+st.titleSize || 18} pt`}>
        {titleToggle && (
          <div className="mb-2 flex flex-wrap items-center gap-1.5">
            <Toggle selected={!st.noTitle} onClick={() => up({ noTitle: false })}>Title</Toggle>
            <Toggle selected={!!st.noTitle} onClick={() => up({ noTitle: true })}>No title</Toggle>
          </div>
        )}
        {!(titleToggle && st.noTitle) && <RangeSlider min={10} max={36} step={1} value={+st.titleSize || 18}
          onChange={(e) => up({ titleSize: +e.target.value })} />}
      </Field>
      {!hideBg && <Field label="Background" hint="Transparent works for PNG/TIFF. JPG has no transparency and falls back to white.">
        <div className="flex flex-wrap items-center gap-1.5">
          <Toggle selected={(st.bg || "transparent") === "transparent"} onClick={() => up({ bg: "transparent" })}>Transparent</Toggle>
          <Toggle selected={st.bg === "white"} onClick={() => up({ bg: "white" })}>White</Toggle>
        </div>
      </Field>}
    </>
  );
}

// Color pickers for the color slots of a plot.
function PlotColorControls({ slots, value, onChange }) {
  if (!slots || !slots.length) return null;
  const colors = value || slots.map((s) => s.def);
  const setAt = (i, c) => {
    const next = slots.map((s, j) => value?.[j] ?? s.def);
    next[i] = c;
    onChange(next);
  };
  return (
    <details className="group rounded-lg border border-slate-200 bg-slate-50/60">
      <summary className="flex cursor-pointer select-none items-center justify-between gap-2 px-3 py-2 text-sm font-medium text-ink">
        <span className="flex items-center gap-1.5"><Palette size={14} className="text-ink-faint" /> Colors setting</span>
        <span className="flex items-center gap-2">
          {value && <span className="rounded-full bg-brand-100 px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-brand-700">edited</span>}
          <ChevronDown size={15} className="text-ink-faint transition-transform group-open:rotate-180" />
        </span>
      </summary>
      <div className="border-t border-slate-200 px-3 py-2.5">
        <p className="mb-2.5 text-[11px] leading-snug text-ink-faint">One color per {slots.length > 1 ? `series (${slots.length})` : "series"} in this plot. The preview and the exported image update as you change them.</p>
        <div className="space-y-1.5">
          {slots.map((s, i) => (
            <label key={i} className="flex items-center gap-2.5 rounded-md px-1 py-0.5 hover:bg-white">
              <input type="color" value={colors[i] || s.def} onChange={(e) => setAt(i, e.target.value)} className="h-7 w-7 shrink-0 cursor-pointer rounded border border-slate-300 bg-white p-0.5" aria-label={`${s.label} color`} />
              <span className="min-w-0 flex-1 truncate text-xs text-ink" title={s.label}>{s.label}</span>
              <span className="tnum shrink-0 text-[11px] uppercase text-ink-faint">{colors[i] || s.def}</span>
            </label>
          ))}
        </div>
        {value && <button onClick={() => onChange(null)} className="mt-2.5 text-xs font-semibold text-brand-700 hover:underline">Reset to default colors</button>}
      </div>
    </details>
  );
}

// ---- Plot color slots and survival panels ----

const barSlot = (def = ACCENT, label = "Importance bars") => [{ label, def }];
const lineSlot = (def = BRAND, label = "Curve") => [{ label, def }];
const classSlots = (perClass) => perClass.map((c, i) => ({ label: c.cls ?? c.name ?? `Class ${i + 1}`, def: c.color ?? VENN_COLORS[i % VENN_COLORS.length] }));
const groupSlots = (groups) => groups.map((g, i) => ({ label: g.name ?? `Group ${i + 1}`, def: g.color ?? VENN_COLORS[i % VENN_COLORS.length] }));

const vennSlots = (labels) => labels.map((l, i) => ({ label: l, def: VENN_COLORS[i % VENN_COLORS.length] }));
const metricSlots = [{ label: "Precision", def: BRAND }, { label: "Recall", def: ACCENT }, { label: "F1", def: "#059669" }];

const topHazards = (rows, n) => [...(rows || [])].sort((a, b) => (a.rank ?? 0) - (b.rank ?? 0)).slice(0, n).sort((a, b) => b.hr - a.hr);

// Time-dependent ROC: curve colors, maximum number of time points and display units.
const TROC_COLORS = ["#1e3a8a", "#2563eb", "#60a5fa", "#0891b2", "#7c3aed"];
const TROC_MAX = 5;
const TROC_UNITS = [["years", "Years"], ["months", "Months"], ["weeks", "Weeks"], ["days", "Days"]];
const trocFmt = (x) => +(+x).toPrecision(4);

const trocInUnit = (y, u) => trocFmt(y * (UNIT_PER_YEAR[u] || 1));
// Label for a time point, e.g. "3 years" or "1 month".
const trocLabel = (y, u) => { const v = trocInUnit(y, u); return `${v} ${v === 1 ? u.replace(/s$/, "") : u}`; };

// Re-renders when time-dependent ROC results finish computing.
const useTdRocTick = () => useSyncExternalStore(onTdRoc, tdRocVersion, () => 0);
// Marks at 1, 3 and 5 years (those within follow-up) for the time-dependent AUC and Brier lines.
function yearMarks(cfg, horizon) {
  const k = UNIT_PER_YEAR[cfg.timeUnit || "days"] || 365.25;
  return [1, 3, 5].map((y) => ({ t: y * k, label: `${y} y` })).filter((m) => m.t <= horizon);
}

function timeRocSeries(splits, years, unit, labelUnit = "years") {
  const k = UNIT_PER_YEAR[unit] || 365.25;
  return years.map((y, i) => {
    const r = tdRoc(splits, y * k);
    return r && { cls: trocLabel(y, labelUnit), color: TROC_COLORS[i % TROC_COLORS.length], roc: r.roc, auc: r.auc, aucSd: r.aucSd };
  }).filter(Boolean);
}
const trocPending = (splits, years, unit) => years.some((y) => tdRoc(splits, y * (UNIT_PER_YEAR[unit] || 365.25)) === undefined);
// Time-dependent ROC tab: user-chosen time points, one panel per model.
function TimeRocTab({ models, cfg }) {
  const unit = cfg.timeUnit || "days";
  const k = UNIT_PER_YEAR[unit] || 365.25;
  const all = models.flatMap((m) => m.splits || []);
  useTdRocTick();
  const def = getTrocDefaultYears();
  const [years, setYears] = useSyncedN("trocYears", def);
  const [inUnit, setInUnit] = useSyncedN("trocUnit", "years");
  const ku = UNIT_PER_YEAR[inUnit] || 1;
  const shown = years.map((y) => trocInUnit(y, inUnit)).join(", ");
  const [draft, setDraft] = useState(shown);
  const [note, setNote] = useState("");
  useEffect(() => { setDraft(shown); }, [shown]);
  const apply = () => {
    const nums = [...new Set(draft.split(/[,;\s]+/).filter(Boolean).map(Number).filter((x) => Number.isFinite(x) && x > 0))].sort((a, b) => a - b);
    setNote(nums.length > TROC_MAX ? `Only the first ${TROC_MAX} time points are used.` : "");
    if (nums.length) setYears(nums.slice(0, TROC_MAX).map((v) => v / ku)); else setDraft(shown);
  };
  if (!all.length) return <p className="text-sm text-ink-faint">These results were computed before time-dependent ROC curves were added. Run the analysis again to see them.</p>;
  const maxYears = Math.max(...all.flatMap((sp) => sp.t)) / k;
  const skipped = years.filter((y) => models.every((m) => tdRoc(m.splits, y * k) === null));
  return (
    <div>
      <div className="mb-4 rounded-xl border border-slate-200 bg-slate-50/60 p-3 text-sm">
        <div className="flex flex-wrap items-center gap-2">
          <span className="font-medium text-ink">Time points:</span>
          <input value={draft} onChange={(e) => setDraft(e.target.value)} onBlur={apply} onKeyDown={(e) => { if (e.key === "Enter") apply(); }}
            aria-label={`Time points in ${inUnit}, separated by commas`} placeholder={inUnit === "years" ? "e.g. 1, 3, 5" : `e.g. ${trocInUnit(1, inUnit)}, ${trocInUnit(3, inUnit)}`}
            className="tnum h-9 w-44 rounded-lg border border-slate-300 bg-white px-2 text-sm outline-none focus:border-brand focus:ring-2 focus:ring-brand/25" />
          <select value={inUnit} onChange={(e) => setInUnit(e.target.value)} aria-label="Unit of the time points"
            className="h-9 rounded-lg border border-slate-300 bg-white px-2 text-sm outline-none focus:border-brand focus:ring-2 focus:ring-brand/25">
            {TROC_UNITS.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
          </select>
          <Button size="sm" variant="outline" onClick={apply}>Apply</Button>
        </div>
        <div className="mt-2 text-xs text-ink-faint">
          Type one or more time points separated by commas, e.g. <span className="tnum">{inUnit === "years" ? "1, 3, 5" : [1, 3, 5].map((y) => trocInUnit(y, inUnit)).join(", ")}</span> {inUnit}.
          Each time point draws one curve, with at most {TROC_MAX} curves per plot so they stay readable.
          The follow-up reaches about <span className="tnum">{trocInUnit(maxYears, inUnit)}</span> {inUnit}
          {inUnit !== unit ? <> (your data is in {unit}; 1 {inUnit.replace(/s$/, "")} = {trocFmt(k / ku)} {unit})</> : null}.
        </div>
        {note && <div className="mt-1 text-xs text-amber-700">{note}</div>}
        {skipped.length > 0 && (
          <div className="mt-1 text-xs text-amber-700">
            Not shown: {skipped.map((y) => trocLabel(y, inUnit)).join(", ")}. There are no events before, or no patients left after, that time in the test parts.
          </div>
        )}
      </div>
      {models.map((m) => (
        <ModelSection key={m.id} name={m.name}>
          {trocPending(m.splits, years, unit)
            ? <div className="flex h-40 items-center justify-center gap-2 text-sm text-ink-faint"><span className="h-4 w-4 animate-spin rounded-full border-2 border-brand-100 border-t-brand" aria-hidden="true" /> Computing the curves…</div>
            : <div className="flex justify-center"><MultiRoc series={timeRocSeries(m.splits, years, unit, inUnit)} showMacro={false} /></div>}
        </ModelSection>
      ))}
    </div>
  );
}

// Univariable Cox hazard ratios as a forest plot with a top-N control.
function HazardTab({ rows, cfg }) {
  const all = rows || [];
  const [n, setN] = useSyncedN("hr", Math.min(cfg.topK || 12, Math.max(3, all.length)));
  return (
    <div>
      <TopNControl n={n} setN={setN} max={Math.max(3, all.length)} total={(cfg.selectedFeatures || FEATURES_ALL).length} label="Top predictors by importance" />
      <HazardForest rows={topHazards(all, n)} />
    </div>
  );
}

// ---- Export: figure and table lists ----

// Color slots of the hazard-ratio forest plot and the SHAP beeswarm.
const hazardSlots = [{ label: "Higher risk (HR ≥ 1)", def: ACCENT }, { label: "Lower risk (HR < 1)", def: BRAND }];
const shapSlots = [{ label: "High feature value", def: SHAP_HIGH }, { label: "Low feature value", def: SHAP_LOW }];

// Pareto front figure of an optimal panel search, first in every export list.
const paretoFigs = (cfg) => {
  const p = panelOut(cfg);
  return p?.panels?.length ? [{ id: "pareto", label: "Pareto front", node: <ParetoPlot p={p} metric={panelMetric(cfg.task)} selK={viewN(cfg, "panelSel", null)} />, group: "pareto", groupLabel: "Pareto front of the panel search", titleDefault: "Pareto front" }] : [];
};
// Pareto front table of an optimal panel search as CSV rows.
const paretoCsv = (cfg) => {
  const p = panelOut(cfg);
  if (!p?.panels?.length) return null;
  const m = panelMetric(cfg.task).replace(/[^A-Za-z]/g, "");
  return { headers: ["Size", "Panel", `CV_${m}_discovery`, `CV_${m}_SD`, `HeldOut_${m}`, "Recommended"],
    rows: p.panels.map((d) => [d.k, d.genes.join("; "), d.q, d.sd ?? "", d.test ?? "", d.k === p.knee_k ? "yes" : ""]) };
};

// Lists the exportable figures of a binary analysis (or of a binary set comparison).
function figureList(cfg, res, setCmp) {
  const figs = [...paretoFigs(cfg)];

  const add = (id, label, node, group, groupLabel, titleDefault, colorSlots) => figs.push({ id, label, node, group, groupLabel, titleDefault, colorSlots });
  if (cfg.mode === "compare_sets" && setCmp) {
    const ri = viewN(cfg, "run", setCmp.repIdx ?? 0);
    add("aucbox", "AUC by model & set", <GroupedBoxplot rows={setCmp.rows} labA={cfg.setALabel} labB={cfg.setBLabel} />, "other", "Other panels", undefined, [{ label: cfg.setALabel || "Set A", def: BRAND }, { label: cfg.setBLabel || "Set B", def: ACCENT }]);
    setCmp.rows.forEach((r) => {
      const a = atSeed(r.perseedA, ri), b = atSeed(r.perseedB, ri);
      add(`roc_${r.model}_A`, `ROC · ${r.model} · ${cfg.setALabel}`, <RocCurve points={a.roc} auc={a.auc ?? r.medA} aucSd={a.aucSd} />, "roc", "ROC curves", `${r.model} · ${cfg.setALabel}`, lineSlot(BRAND, "ROC curve"));
      add(`roc_${r.model}_B`, `ROC · ${r.model} · ${cfg.setBLabel}`, <RocCurve points={b.roc} auc={b.auc ?? r.medB} aucSd={b.aucSd} />, "roc", "ROC curves", `${r.model} · ${cfg.setBLabel}`, lineSlot(BRAND, "ROC curve"));
    });
    if (cfg.shap) res.perModel.forEach((m) => add(`shap_${m.id}`, `SHAP · ${m.name}`, <ShapBeeswarm rows={(m.shap || []).slice(0, explainN(cfg, 1e9))} unit={shapUnit("binary", m.id)} />, "shap", "SHAP beeswarms", undefined, shapSlots));
    if (cfg.lime) res.perModel.forEach((m) => limeFigs(m, cfg).forEach(([id, label, node]) => add(id, label, node, "lime", "LIME local explanations")));
    setCmp.rows.forEach((r) => {
      add(`imp_${r.model}_A`, `Importance · ${r.model} · ${cfg.setALabel}`, <ImportanceBars items={atSeed(r.perseedA, ri).imp || []} n={viewN(cfg, "setImp", cfg.topK || 12)} color="#1E40AF" />, "imp", "Feature importance", undefined, barSlot("#1E40AF"));
      add(`imp_${r.model}_B`, `Importance · ${r.model} · ${cfg.setBLabel}`, <ImportanceBars items={atSeed(r.perseedB, ri).imp || []} n={viewN(cfg, "setImp", cfg.topK || 12)} />, "imp", "Feature importance", undefined, barSlot(ACCENT));
    });
    if ((setCmp.rows[0]?.A.length || 1) > 1) add("runs", "AUC across runs", <AucDist perModel={setCmp.rows.flatMap((r) => [
      { id: `${r.model}|A`, name: `${r.model} · ${cfg.setALabel}`, stat: r.statA, perseed: r.A.map((a) => ({ auc: a })) },
      { id: `${r.model}|B`, name: `${r.model} · ${cfg.setBLabel}`, stat: r.statB, perseed: r.B.map((a) => ({ auc: a })) },
    ])} />, "runs", "Stability across runs", "AUC across runs");
    return figs;
  }
  res.perModel.forEach((m) => add(`roc_${m.id}`, `ROC · ${m.name}`, <RocCurve points={m.roc} auc={m.auc} aucSd={m.aucSd} />, "roc", "ROC curves", m.name, lineSlot(BRAND, "ROC curve")));
  res.perModel.forEach((m) => add(`pr_${m.id}`, `PR · ${m.name}`, <PrCurves series={binaryPrSeries(cfg, m)} />, "pr", "Precision–recall curves", m.name, lineSlot("#1E40AF", "PR curve")));
  res.perModel.forEach((m) => add(`pv_${m.id}`, `Predictive values · ${m.name}`, <PpvNpvCurve sens={m.pooled?.sen ?? null} spec={m.pooled?.spe ?? null} obsPrev={m.pooled?.prevalence ?? binaryPrevalence(cfg)} selPrev={m.pooled?.prevalence ?? binaryPrevalence(cfg)} />, "predvals", "Predictive values vs prevalence", m.name));
  res.perModel.forEach((m) => add(`imp_${m.id}`, `Importance · ${m.name}`, <ImportanceBars items={m.importance} n={viewN(cfg, "imp", cfg.topK || 12)} />, "imp", "Feature importance", m.name, barSlot(ACCENT)));
  if (cfg.shap) res.perModel.forEach((m) => (m.shap || [])[0]?.mean_abs != null && add(`shapbar_${m.id}`, `SHAP importance · ${m.name}`, <ShapMeanBars rows={m.shap.slice(0, explainN(cfg, 1e9))} label={`Mean |SHAP value| (${shapUnit("binary", m.id)}) for ${cfg.pos}`} />, "shap", "SHAP feature importance", m.name, barSlot(ACCENT)));
  if (cfg.shap) res.perModel.forEach((m) => add(`shap_${m.id}`, `SHAP · ${m.name}`, <ShapBeeswarm rows={(m.shap || []).slice(0, explainN(cfg, 1e9))} unit={shapUnit("binary", m.id)} />, "shap", "SHAP beeswarms", m.name, shapSlots));
  if (cfg.lime) res.perModel.forEach((m) => limeFigs(m, cfg).forEach(([id, label, node]) => add(id, label, node, "lime", "LIME local explanations", m.name)));
  if (cfg.mode === "compare_models" && res.perModel.length >= 2) {
    const { tops } = consensusOf(res.perModel, viewN(cfg, "imp", defaultConsensusN(res.perModel)), consensusVoteThreshold(cfg, res.perModel.length));
    const upsetFig = () => add("upset", "Consensus overlap (UpSet)", <Venn tops={tops} labels={res.perModel.map((m) => m.name)} kind="upset" />, "other", consensusTitle(res.perModel.length), undefined, vennSlots(res.perModel.map((m) => m.name)));
    if (tops.length >= 4) upsetFig();
    if (tops.length <= 4) add("venn", "Consensus overlap (Venn)", <Venn tops={tops} labels={res.perModel.map((m) => m.name)} kind="venn" lists={viewN(cfg, "vennLists", false)} offsets={viewN(cfg, "vennOffsets", {})} />, "other", consensusTitle(res.perModel.length), undefined, vennSlots(res.perModel.map((m) => m.name)));
    if (tops.length < 4) upsetFig();
  }
  if ((res.perModel[0]?.perseed?.length || 1) > 1) add("runs", "AUC across runs", <AucDist perModel={res.perModel.map((m) => ({ ...m, stat: m.stats?.auc }))} />, "runs", "Stability across runs", "AUC across runs");
  return figs;
}

// Lists the exportable figures of a multiclass analysis.
function multiclassFigures(cfg, mc) {
  const figs = [...paretoFigs(cfg)];
  const add = (id, label, node, group, groupLabel, titleDefault, colorSlots) => figs.push({ id, label, node, group, groupLabel, titleDefault, colorSlots });
  mc.perModel.forEach((m) => add(`cm_${m.id}`, `Confusion matrix · ${m.name}`, <ConfusionMatrix matrix={m.confusion} classes={m.classes} />, "confusion", "Confusion matrices", m.name));
  mc.perModel.forEach((m) => add(`roc_${m.id}`, `ROC (OvR) · ${m.name}`, <MultiRoc series={m.perClass} macro={{ roc: m.macroRoc, auc: m.macroAucRun }} />, "roc", "ROC curves (one-vs-rest)", m.name, classSlots(m.perClass)));
  mc.perModel.forEach((m) => add(`pr_${m.id}`, `Per-class PR · ${m.name}`, <PrCurves series={m.perClass} />, "pr", "Per-class precision–recall", m.name, classSlots(m.perClass)));
  mc.perModel.forEach((m) => (m.perClass || []).forEach((c, k) => c.sensitivity != null && c.prevalence != null && add(`pv_${m.id}_${k}`, `Predictive values · ${m.name} · ${c.cls} vs rest`, <PpvNpvCurve sens={c.sensitivity} spec={c.specificity} obsPrev={c.prevalence} />, "pv", "Predictive values (one-vs-rest)", `${m.name} · ${c.cls} vs rest`)));
  mc.perModel.forEach((m) => add(`cmet_${m.id}`, `Class metrics · ${m.name}`, <ClassMetricBars perClass={m.perClass} />, "metrics", "Class metrics", m.name, metricSlots));
  mc.perModel.forEach((m) => (m.importance || []).length && add(`imp_${m.id}`, `Importance · ${m.name}`, <ImportanceBars items={m.importance} n={viewN(cfg, "imp", cfg.topK || 12)} />, "imp", "Feature importance", m.name, barSlot(ACCENT)));
  if (cfg.shap) mc.perModel.forEach((m) => (m.shap || []).length && m.shap[0].by_class && add(`shap_${m.id}`, `SHAP summary · ${m.name}`, <ShapClassBars rows={m.shap} classes={mc.classes} n={explainN(cfg, 1e9)} />, "shap", "SHAP summaries (mean |SHAP| by class)", m.name, classSlots(mc.classes)));
  if (cfg.shap) mc.perModel.forEach((m) => (m.shapClass || []).forEach((rows, k) => add(`shapc_${m.id}_${k}`, `SHAP · ${m.name} · ${mc.classes[k]?.name}`, <ShapBeeswarm rows={rows.slice(0, explainN(cfg, 1e9))} unit={shapUnit("multiclass", m.id)} />, "shap", "SHAP beeswarms per class", `${m.name} · ${mc.classes[k]?.name}`, shapSlots)));
  if (cfg.lime) mc.perModel.forEach((m) => limeFigs(m, cfg).forEach(([id, label, node]) => add(id, label, node, "lime", "LIME local explanations", m.name)));
  if (cfg.mode === "compare_models" && mc.perModel.length >= 2) {
    const { tops } = consensusOf(mc.perModel, viewN(cfg, "imp", defaultConsensusN(mc.perModel)), consensusVoteThreshold(cfg, mc.perModel.length));
    const upsetFig = () => add("upset", "Consensus overlap (UpSet)", <Venn tops={tops} labels={mc.perModel.map((m) => m.name)} kind="upset" />, "other", consensusTitle(mc.perModel.length), undefined, vennSlots(mc.perModel.map((m) => m.name)));
    if (tops.length >= 4) upsetFig();
    if (tops.length <= 4) add("venn", "Consensus overlap (Venn)", <Venn tops={tops} labels={mc.perModel.map((m) => m.name)} kind="venn" lists={viewN(cfg, "vennLists", false)} offsets={viewN(cfg, "vennOffsets", {})} />, "other", consensusTitle(mc.perModel.length), undefined, vennSlots(mc.perModel.map((m) => m.name)));
    if (tops.length < 4) upsetFig();
  }
  if ((mc.perModel[0]?.perseed?.length || 1) > 1) add("runs", "Macro-AUC across runs", <AucDist perModel={mc.perModel.map((m) => ({ ...m, stat: m.stats?.macroAuc, perseed: m.perseed.map((p) => ({ ...p, auc: p.macroAuc })) }))} />, "runs", "Stability across runs", "Macro-AUC across runs");
  return figs;
}

// Lists the exportable figures of a survival analysis.
function survivalFigures(cfg, sv) {
  const figs = [...paretoFigs(cfg)];
  const add = (id, label, node, group, groupLabel, titleDefault, colorSlots) => figs.push({ id, label, node, group, groupLabel, titleDefault, colorSlots });
  sv.models.forEach((m) => add(`km_${m.id}`, `Kaplan–Meier · ${m.name}`, <KaplanMeier groups={m.km.groups} logrankP={m.km.logrankP} hrGroup={m.km.hrGroup} note={m.km.note} horizon={sv.horizon} />, "km", "Kaplan–Meier", m.name, groupSlots(m.km.groups)));
  const trocYrs = viewN(cfg, "trocYears", getTrocDefaultYears());
  sv.models.forEach((m) => {
    const yrs = Array.isArray(trocYrs) ? trocYrs : [];
    const series = timeRocSeries(m.tdSplits || [], yrs, cfg.timeUnit || "days", viewN(cfg, "trocUnit", "years"));
    if (series.length) add(`troc_${m.id}`, `Time-dependent ROC · ${m.name}`, <MultiRoc series={series} showMacro={false} />, "troc", "Time-dependent ROC", m.name, series.map((x) => ({ label: x.cls, def: x.color })));
  });
  sv.models.forEach((m) => add(`auc_${m.id}`, `Time-dependent AUC · ${m.name}`, <TimeSeriesLine points={m.timeAuc} yKey="auc" horizon={sv.horizon} refLine={0.5} yLabel="AUC(t)" color="#1E40AF" note={`iAUC ${m.iAuc.toFixed(3)}`} marks={yearMarks(cfg, sv.horizon)} />, "auc", "Time-dependent AUC", m.name, lineSlot("#1E40AF", "AUC(t) line")));
  sv.models.forEach((m) => add(`brier_${m.id}`, `Brier score · ${m.name}`, <TimeSeriesLine points={m.brier} yKey="b" horizon={sv.horizon} yMax={brierMax(m.brier)} yLabel="Brier(t)" color="#B45309" note={`IBS ${m.ibs.toFixed(3)} (lower is better)`} marks={yearMarks(cfg, sv.horizon)} />, "brier", "Brier score", m.name, lineSlot("#B45309", "Brier(t) line")));
  add("hr", "Hazard ratios (Cox)", <HazardForest rows={topHazards(sv.hr, viewN(cfg, "hr", cfg.topK || 12))} />, "hr", "Hazard ratios", undefined, hazardSlots);
  sv.models.forEach((m) => (m.importance || []).length && add(`imp_${m.id}`, `Importance - ${m.name}`, <ImportanceBars items={m.importance} n={viewN(cfg, "imp", cfg.topK || 12)} />, "imp", "Feature importance", m.name, barSlot(ACCENT)));
  if (cfg.shap) sv.models.forEach((m) => (m.shap || [])[0]?.mean_abs != null && add(`shapbar_${m.id}`, `SHAP importance · ${m.name}`, <ShapMeanBars rows={m.shap.slice(0, explainN(cfg, 1e9))} label={`Mean |SHAP value| (${shapUnit("survival", m.id)})`} />, "shap", "SHAP feature importance", m.name, barSlot(ACCENT)));
  if (cfg.shap) sv.models.forEach((m) => (m.shap || []).length && add(`shap_${m.id}`, `SHAP · ${m.name}`, <ShapBeeswarm rows={(m.shap || []).slice(0, explainN(cfg, 1e9))} unit={shapUnit("survival", m.id)} />, "shap", "SHAP beeswarms", m.name, shapSlots));
  if (cfg.shap) sv.models.forEach((m) => m.survshap?.rows?.length && add(`survshap_${m.id}`, `SurvSHAP(t) · ${m.name}`, <SurvShapLines data={m.survshap} n={explainN(cfg, 1e9)} />, "shap", "SurvSHAP(t)", m.name, m.survshap.rows.slice(0, explainN(cfg, 1e9)).map((r, k) => ({ label: r.name, def: survShapColor(JOURNAL_PALETTES.generic, k) }))));
  if (cfg.mode === "compare_models" && sv.models.length >= 2) {
    const { tops } = consensusOf(sv.models, viewN(cfg, "imp", defaultConsensusN(sv.models)), consensusVoteThreshold(cfg, sv.models.length));
    const upsetFig = () => add("upset", "Consensus overlap (UpSet)", <Venn tops={tops} labels={sv.models.map((m) => m.name)} kind="upset" />, "other", consensusTitle(sv.models.length), undefined, vennSlots(sv.models.map((m) => m.name)));
    if (tops.length >= 4) upsetFig();
    if (tops.length <= 4) add("venn", "Consensus overlap (Venn)", <Venn tops={tops} labels={sv.models.map((m) => m.name)} kind="venn" lists={viewN(cfg, "vennLists", false)} offsets={viewN(cfg, "vennOffsets", {})} />, "other", consensusTitle(sv.models.length), undefined, vennSlots(sv.models.map((m) => m.name)));
    if (tops.length < 4) upsetFig();
  }
  if ((sv.models[0]?.perseed?.length || 1) > 1) add("runs", "C-index across runs", <AucDist perModel={sv.models.map((m) => ({ ...m, stat: m.stats?.cIndex }))} />, "runs", "Stability across runs", "C-index across runs");
  return figs;
}

// Lists the downloadable CSV tables of a multiclass or survival analysis.
function newTaskCsvs(cfg, mc, sv, csv) {
  const out = [];
  const add = (label, name, headers, rows) => out.push({ label, name, headers, rows, onClick: () => csv(name, headers, rows) });
  const pc = paretoCsv(cfg);
  if (pc) add("Pareto front", "pareto_front", pc.headers, pc.rows);
  if (cfg.task === "multiclass" && mc) {

    add("Metrics", "metrics", ["Model", "MacroAUC", "MacroAUC_SD", "BalancedAccuracy", "BalancedAccuracy_SD", "MacroF1", "MacroF1_SD", "MacroAUPRC", "MacroAUPRC_SD", "MacroPPV", "MacroNPV"],
      mc.perModel.map((m) => [m.name, m.summary.macroAuc.mean, m.summary.macroAuc.sd, m.summary.balAcc.mean, m.summary.balAcc.sd, m.summary.macroF1.mean, m.summary.macroF1.sd, m.summary.macroAuprc.mean, m.summary.macroAuprc.sd, m.macroPpv ?? "", m.macroNpv ?? ""]));
    add("Per-class metrics", "per_class", ["Model", "Class", "Support", "Prevalence", "AUC", "AUPRC", "Sensitivity", "Specificity", "PPV", "NPV", "F1"],
      mc.perModel.flatMap((m) => m.perClass.map((c) => [m.name, c.cls, c.support, c.prevalence, c.auc, c.auprc, c.sensitivity, c.specificity, c.ppv, c.npv, c.f1])));
    add("Confusion matrix", "confusion_matrix", ["Model", "TrueClass", "PredictedClass", "Count"],
      mc.perModel.flatMap((m) => m.confusion.flatMap((row, i) => row.map((v, j) => [m.name, m.classes[i].name, m.classes[j].name, v]))));
    add("Importance", "importance", ["Model", "Feature", "Score"],
      mc.perModel.flatMap((m) => (m.importance || []).map((f) => [m.name, f.name, f.score])));
    if (cfg.shap)
      add("SHAP summary (mean |SHAP| by class)", "shap", ["Model", "Feature", "Class", "MeanAbsSHAP"],
        mc.perModel.flatMap((m) => (m.shap || []).flatMap((f) => (f.by_class || []).map((v, k) => [m.name, f.name, mc.classes[k]?.name ?? k, v]))));
    if (cfg.lime)
      add("LIME values", "LIME", ["Model", "Sample", "Case", "TrueClass", "PredictedClass", "PredictedProbability", "ExplainedClass", "Condition", "LocalWeight"],
        mc.perModel.flatMap((m) => limeCsvRows(m, m.limeClass)));
    if (cfg.mode === "compare_models" && mc.perModel.length >= 2)
      add("Consensus", "consensus", ["Biomarker"], consensusOf(mc.perModel, viewN(cfg, "imp", defaultConsensusN(mc.perModel)), consensusVoteThreshold(cfg, mc.perModel.length)).consensus.map((f) => [f]));
  }
  if (cfg.task === "survival" && sv) {
    add("Metrics", "metrics", ["Model", "C_index", "C_index_SD", "IntegratedBrierScore", "IntegratedBrierScore_SD", "IntegratedAUC", "CalibrationSlope"],
      sv.models.map((m) => {
        const st = m.stats || {};
        return [m.name, ...meanSd(st.cIndex), ...meanSd(st.ibs), meanSd(st.iAuc)[0], meanSd(st.calib)[0]];
      }));
    add("Hazard ratios", "hazard_ratios", ["ImportanceRank", "Feature", "HR", "CI_low", "CI_high", "p"],
      [...sv.hr].sort((a, b) => (a.rank ?? 0) - (b.rank ?? 0)).map((h) => [h.rank ?? "", h.name, h.hr, h.lo, h.hi, h.p]));
    add("Importance", "importance", ["Model", "Feature", "Score"],
      sv.models.flatMap((m) => (m.importance || []).map((f) => [m.name, f.name, f.score])));
    add("Time-dependent AUC", "time_auc", ["Model", `Time_${cfg.timeUnit || "days"}`, "AUC"],
      sv.models.flatMap((m) => m.timeAuc.map((p) => [m.name, p.t, p.auc])));
    {
      const unit = cfg.timeUnit || "days", k = UNIT_PER_YEAR[unit] || 365.25;
      const yrs = viewN(cfg, "trocYears", getTrocDefaultYears());
      const lu = viewN(cfg, "trocUnit", "years");
      add("Time-dependent ROC", "time_roc", ["Model", "TimePoint", "TimePointUnit", `Time_${unit}`, "FPR", "TPR", "TPR_SD", "AUC", "AUC_SD"],
        sv.models.flatMap((m) => (Array.isArray(yrs) ? yrs : []).flatMap((y) => {
          const r = tdRoc(m.tdSplits || [], y * k);
          return r ? r.roc.map(([f, t, s]) => [m.name, trocInUnit(y, lu), lu, +(y * k).toFixed(3), f, t, s, r.auc, r.aucSd]) : [];
        })));
    }
    add("Brier score over time", "brier", ["Model", `Time_${cfg.timeUnit || "days"}`, "Brier"],
      sv.models.flatMap((m) => (m.brier || []).map((p) => [m.name, p.t, p.b])));
    add("Kaplan-Meier curve", "kaplan_meier", ["Model", "RiskGroup", `Time_${cfg.timeUnit || "days"}`, "Survival"],
      sv.models.flatMap((m) => (m.km?.groups || []).flatMap((g) => (g.points || []).map((p) => [m.name, g.name, p.t, p.s]))));
    add("Kaplan-Meier summary", "kaplan_meier_summary", ["Model", "LogRankP", "HR_HighVsLow"],
      sv.models.map((m) => [m.name, m.km?.logrankP, m.km?.hrGroup]));
    if (cfg.shap)
      add("SHAP values", "shap", ["Model", "Feature", "SampleIndex", "SHAP", "FeatureValueNorm"],
        sv.models.flatMap((m) => (m.shap || []).flatMap((f) => (f.dots || []).map((d, i) => [m.name, f.name, i, d.x, d.v]))));
    if (cfg.mode === "compare_models" && sv.models.length >= 2)
      add("Consensus", "consensus", ["Biomarker"], consensusOf(sv.models, viewN(cfg, "imp", defaultConsensusN(sv.models)), consensusVoteThreshold(cfg, sv.models.length)).consensus.map((f) => [f]));
  }
  return out;
}

function setComparisonFigures(cfg, cmp) {
  const figs = [];
  const add = (id, label, node, group, groupLabel, titleDefault, colorSlots) => figs.push({ id, label, node, group, groupLabel, titleDefault, colorSlots });
  add("setbox", `${cmp.metric} by model & set`, <GroupedBoxplot rows={cmp.rows} labA={cmp.setA.label} labB={cmp.setB.label} />, "other", "Feature-set comparison", `${cmp.setA.label} vs ${cmp.setB.label}`, [{ label: cmp.setA.label || "Set A", def: BRAND }, { label: cmp.setB.label || "Set B", def: ACCENT }]);
  cmp.rows.forEach((r) => {
    add(`impA_${r.model}`, `Importance · ${r.model} · ${cmp.setA.label}`, <ImportanceBars items={r.impA} n={viewN(cfg, "setImp", cfg.topK || 12)} color="#1E40AF" />, "imp", "Feature importance", `${r.model} · ${cmp.setA.label}`, barSlot("#1E40AF"));
    add(`impB_${r.model}`, `Importance · ${r.model} · ${cmp.setB.label}`, <ImportanceBars items={r.impB} n={viewN(cfg, "setImp", cfg.topK || 12)} />, "imp", "Feature importance", `${r.model} · ${cmp.setB.label}`, barSlot(ACCENT));
  });
  return figs;
}
// Lists the CSV tables of a multiclass or survival feature-set comparison.
function setComparisonCsvs(cfg, cmp, csv) {
  return [
    (() => { const headers = ["Model", "Metric", "MeanA", "SDA", "MeanB", "SDB", "MeanPairedDelta_AminusB", "W", "p"]; const rows =
      cmp.rows.map((r) => [r.model, cmp.metric, ...meanSd(r.statA), ...meanSd(r.statB), r.meanDelta ?? "", r.W ?? "", r.p ?? ""]); return { label: "Set comparison", name: "set_comparison", headers, rows, onClick: () => csv("set_comparison", headers, rows) }; })(),
    (() => { const headers = ["Model", "Set", "Seed", cmp.metric.replace(/[^A-Za-z]/g, "")]; const rows =
      cmp.rows.flatMap((r) => [...r.A.map((v, i) => [r.model, cmp.setA.label, i + 1, v]), ...r.B.map((v, i) => [r.model, cmp.setB.label, i + 1, v])]); return { label: "Per-seed metric", name: "perseed_metric", headers, rows, onClick: () => csv("perseed_metric", headers, rows) }; })(),
    (() => { const headers = ["Model", "Set", "Feature", "Score"]; const rows =
      cmp.rows.flatMap((r) => [
        ...(r.impA || []).map((f) => [r.model, cmp.setA.label, f.name, f.score]),
        ...(r.impB || []).map((f) => [r.model, cmp.setB.label, f.name, f.score]),
      ]); return { label: "Importance", name: "importance", headers, rows, onClick: () => csv("importance", headers, rows) }; })(),
  ];
}

// Multiclass results with each model's plots and tables taken from run `idx`.
function mcAtRun(mc, idx) {
  return { ...mc, perModel: mc.perModel.map((m) => {
    const run = m.runs[Math.min(idx, m.runs.length - 1)] || m.runs[0];
    return { ...m, confusion: run.confusion, perClass: run.perClass, macroRoc: run.macroRoc, macroAucRun: run.macroAucRun, macroAuprc: run.macroAuprc, macroPpv: run.macroPpv, macroNpv: run.macroNpv,
      importance: run.importance, shap: run.shap, shapClass: run.shapClass, lime: run.lime, limeClass: run.limeClass, limeCases: run.limeCases,
      summary: { ...m.summary, mcc: run.mccObs, acc: run.accObs } };
  }) };
}
// Survival results with each model's plots and tables taken from run `idx`.
function svAtRun(sv, idx) {
  return { ...sv, models: sv.models.map((m) => ({ ...m, ...(m.runs[Math.min(idx, m.runs.length - 1)] || m.runs[0]) })) };
}

const runMc = (cfg) => { const mc = getMulticlass(cfg); const r = cfg.__view?.run; return r == null ? mc : mcAtRun(mc, r); };
const runSv = (cfg) => { const sv = getSurvival(cfg); const r = cfg.__view?.run; return r == null ? sv : svAtRun(sv, r); };
// With another analyzed panel selected in an optimal panel search, adds the recommended panel's plots in each
// group, so exports hold the recommended panel, the selected panel and all candidates.
function withRecommendedPanel(cfg, shown) {
  const P = cfg.mode === "panel" ? getStoredResults()?.panel : null;
  const sel = viewN(cfg, "panelSel", null);
  if (!P || sel == null || sel === P.knee_k || !P.evals?.[sel]) return shown;
  const ids = new Set(shown.map((f) => f.id));
  const extra = fullFigsFor({ ...cfg, __panelSel: P.knee_k }).filter((f) => !ids.has(f.id));
  const byGroup = new Map();
  extra.forEach((f) => byGroup.set(f.group, [...(byGroup.get(f.group) || []), f]));
  const out = [];
  shown.forEach((f) => {
    if (byGroup.has(f.group)) { out.push(...byGroup.get(f.group)); byGroup.delete(f.group); }
    out.push(f);
  });
  byGroup.forEach((fs) => out.push(...fs));
  return out;
}

function fullFigsFor(cfg) {
  if (cfg.task === "multiclass") return multiclassFigures(cfg, runMc(cfg));
  if (cfg.task === "survival") return survivalFigures(cfg, runSv(cfg));
  const raw = getResults(cfg);
  const res = { perModel: projectRun(raw.perModel, viewN(cfg, "run", raw.repIdx)) };
  return figureList(cfg, res, null);
}
function fullCsvsFor(cfg, csvFn) {
  if (cfg.task === "multiclass") return newTaskCsvs(cfg, runMc(cfg), null, csvFn);
  if (cfg.task === "survival") return newTaskCsvs(cfg, null, runSv(cfg), csvFn);
  const raw = getResults(cfg);
  const res = { perModel: projectRun(raw.perModel, viewN(cfg, "run", raw.repIdx)) };
  return csvList(cfg, res, null, csvFn, raw);
}

// ---- Export: file names and figure grouping ----

// Makes a string safe for use as part of a file name.
const fnPart = (s) => String(s ?? "").normalize("NFKD").replace(/[^A-Za-z0-9.+-]+/g, "-").replace(/^[-.]+|[-.]+$/g, "").slice(0, 48);

// Short model codes used in exported file names.
const FILE_CODE = { COXPH: "RidgeCox" };
const MODEL_ID_BY_NAME = new Map([...MODELS, ...MODELS_SURV].map((m) => [m.name, FILE_CODE[m.id] || m.id]));
// Date stamp (YYMMDD, e.g. 261030) used as the export file name prefix.
function exportBase(d = new Date()) {
  const pad = (n) => String(n).padStart(2, "0");
  return `${pad(d.getFullYear() % 100)}${pad(d.getMonth() + 1)}${pad(d.getDate())}`;
}

// Run description for the report, zip and figure file names: the task, the analysis type and the
// classes compared, e.g. "binary_compare_algo_Active-vs-Remission"; survival runs have no classes.
const MODE_FILE = { single: "single", compare_models: "compare_algo", compare_sets: "compare_feat", panel: "optimal" };
function runFileTag(cfg) {
  const classes = cfg.task === "binary" ? [cfg.pos, cfg.neg] : cfg.task === "multiclass" ? cfg.classOrder || [] : [];
  return [cfg.task, MODE_FILE[cfg.mode], classes.filter(Boolean).map(fnPart).join("-vs-")].filter(Boolean).join("_");
}

// File name part for a figure label, with model names replaced by their codes.
function exportItem(label) {
  return String(label || "").split(/\s+[·-]\s+/)
    .map((p) => MODEL_ID_BY_NAME.get(p.trim()) || p)
    .map(fnPart).filter(Boolean).join("_");
}

function tagFigs(figs, tag) {
  return figs.map((f) => ({ ...f, id: `${slug(tag)}_${f.id}`, label: `${tag} · ${f.label}`,
    group: `set:${tag}:${f.group}`, groupLabel: `${tag} · ${f.groupLabel}`,
    titleDefault: f.titleDefault ? `${tag} · ${f.titleDefault}` : tag }));
}

// Quality-control figures of the whole dataset for export.
function qcFigures(cfg, ex) {
  if (!ex) return [];
  const survival = cfg.task === "survival", multiclass = cfg.task === "multiclass";
  let qc = null;
  try { qc = survival ? getSurvivalQC(ex) : multiclass ? getMulticlassQC(ex) : getQC(ex); } catch { return []; }
  if (!qc) return [];
  const figs = [];
  const add = (id, label, node) => figs.push({ id: `qc_${id}`, label: `QC · ${label}`, node, group: "qc", groupLabel: "Quality control (whole dataset)", titleDefault: label });
  if (survival) {
    if (qc.km) add("km", "Overall Kaplan–Meier", <KaplanMeier groups={[qc.km]} logrankP={null} hrGroup={null} horizon={qc.horizon} />);
  } else {
    const classes = multiclass
      ? (qc.balance || []).map((b) => ({ name: b.name, color: b.color, n: b.n }))
      : (ex.classes || []).map((c, i) => ({ name: c, color: (qc.colors || [])[i] || "#1E40AF", n: (ex.counts || {})[c] || 0 }));
    if (classes.length) add("balance", "Class imbalance", <ClassBalanceSvg classes={classes} />);
  }
  if (qc.pca) add("pca", "PCA", <PcaPlot data={qc} svgLegend />);
  if (qc.density) add("dist", "Distribution", <DensityLines data={qc} svgLegend />);
  if (qc.box) add("box", "Sample boxplots", <SampleBoxplots data={qc} fit maxH={720} svgLegend />);
  return figs;
}

// LIME figures of a model: one per explained case, or a single one for older results.
// Header lines of a LIME case: true, predicted and explained class, and the predicted probabilities.
function limeHead(c, cfg, classes) {
  const multi = cfg.task === "multiclass";
  const names = (classes || [cfg.neg, cfg.pos]).map((k) => (k && typeof k === "object" ? k.name ?? k.cls : k));
  const order = multi ? names.map((_, k) => k) : [1, 0];
  const probs = c.probs ? order.flatMap((k, i) => [[`${i ? " · " : ""}${names[k]} `], [c.probs[k].toFixed(3), "b"]]) : c.p != null ? [[c.p.toFixed(2), "b"]] : [];
  const probLines = [];
  let cur = [["Predicted probabilities: "]], len = 25;
  probs.forEach((part, i) => {
    if (i % 2 === 0 && len + part[0].length + 6 > 78) { probLines.push(cur); cur = [["   "]]; len = 3; part = [part[0].replace(/^ · /, "")]; }
    cur.push(part); len += part[0].length;
  });
  if (probs.length) probLines.push(cur);
  return [
    [["True class "], [String(c.true), "b"], [" · predicted "], [String(c.pred), c.true !== c.pred ? "red" : "b"], [" · explained class "], [String(c.label), "b"]],
    ...probLines,
  ];
}

function limeFigs(m, cfg) {
  const top = explainN(cfg, Infinity);
  const cases = m.limeCases || [];
  if (!cases.length) return (m.lime || []).length ? [[`lime_${m.id}`, `LIME · ${m.name}${m.limeClass ? ` · class ${m.limeClass}` : ""}`, <LimeExplanation rows={m.lime.slice(0, top)} />]] : [];
  return cases.filter((c) => (c.rows || []).length).map((c, i) => [`lime_${m.id}_${i}`, `LIME · ${m.name} · ${limeKindLabel(c)} (${c.id})`, <LimeExplanation rows={c.rows.slice(0, top)} head={limeHead(c, cfg, cfg.task === "multiclass" ? m.classes : null)} />]);
}

function limeCsvRows(m, explained) {
  const cases = (m.limeCases || []).length ? m.limeCases : [{ id: "", kind: "", true: "", pred: "", p: "", label: explained ?? "", rows: m.lime || [] }];
  return cases.flatMap((c) => (c.rows || []).map((r) => [m.name, c.id, c.kind ? limeKindLabel(c) : "", c.true, c.pred, c.p, c.label ?? explained ?? "", r.label, r.w]));
}
// Lists the downloadable CSV tables of a binary analysis (or of a binary set comparison).
function csvList(cfg, res, setCmp, csv, raw) {
  const out = [];
  const add = (label, name, headers, rows) => out.push({ label, name, headers, rows, onClick: () => csv(name, headers, rows) });
  const pc = paretoCsv(cfg);
  if (pc) add("Pareto front", "pareto_front", pc.headers, pc.rows);
  const statsOf = (m) => (raw?.perModel.find((r) => r.id === m.id)?.stats) || {};
  if (cfg.mode === "compare_sets" && setCmp) {
    add("Feature-set comparison", "feature_set_comparison", ["Model", "NPairs", "MeanAUC_A", "SDAUC_A", "MeanAUC_B", "SDAUC_B", "MeanPairedDelta_AminusB", "W_AUC", "p_AUC"],
      setCmp.rows.map((r) => [r.model, r.nPairs, ...meanSd(r.statA), ...meanSd(r.statB), r.meanDelta ?? "", r.W ?? "", r.p ?? ""]));
    add("Per-seed AUC", "perseed_auc", ["Model", "Set", "Seed", "AUC"],
      setCmp.rows.flatMap((r) => [...r.A.map((v, i) => [r.model, cfg.setALabel, i + 1, v]), ...r.B.map((v, i) => [r.model, cfg.setBLabel, i + 1, v])]));
    add("Importance", "importance", ["Model", "Set", "Feature", "Score"],
      setCmp.rows.flatMap((r) => [
        ...(atSeed(r.perseedA, 0).imp || []).map((f) => [r.model, cfg.setALabel, f.name, f.score]),
        ...(atSeed(r.perseedB, 0).imp || []).map((f) => [r.model, cfg.setBLabel, f.name, f.score]),
      ]));
  } else {
    add("Metrics", "metrics", ["Model", "AUC", "AUC_SD", "AUPRC", "BalancedAccuracy", "BalancedAccuracy_SD", "Sensitivity", "Specificity"],
      res.perModel.map((m) => {
        const st = statsOf(m);
        return [m.name, ...meanSd(st.auc), meanSd(st.auprc)[0], ...meanSd(st.bal), meanSd(st.sen)[0], meanSd(st.spe)[0]];
      }));
    if (raw)
      add("Per-seed metrics", "perseed_metrics", ["Model", "Seed", "AUC", "BalancedAccuracy", "Sensitivity", "Specificity"],
        raw.perModel.flatMap((m) => (m.perseed || []).map((p) => [m.name, p.seed, p.auc, p.bal, p.sen, p.spe])));
    add("Importance", "importance", ["Model", "Feature", "Score"],
      res.perModel.flatMap((m) => m.importance.map((f) => [m.name, f.name, f.score])));
    if (cfg.mode === "compare_models" && res.perModel.length >= 2)
      add("Consensus", "consensus", ["Biomarker"], consensusOf(res.perModel, viewN(cfg, "imp", defaultConsensusN(res.perModel)), consensusVoteThreshold(cfg, res.perModel.length)).consensus.map((f) => [f]));
  }
  if (cfg.shap)
    add("SHAP values", "shap", ["Model", "Feature", "SampleIndex", "SHAP", "FeatureValueNorm"],
      res.perModel.flatMap((m) => (m.shap || []).flatMap((f) => f.dots.map((d, i) => [m.name, f.name, i, d.x, d.v]))));
  if (limeOn(cfg))
    add("LIME values", "LIME", ["Model", "Sample", "Case", "TrueClass", "PredictedClass", "PredictedProbability", "ExplainedClass", "Condition", "LocalWeight"],
      res.perModel.flatMap((m) => limeCsvRows(m, cfg.pos)));
  return out;
}

function mdSection(md, heading) {
  const lines = md.split("\n");
  const i = lines.findIndex((l) => l.trim() === heading);
  if (i < 0) return "";
  const level = heading.match(/^#+/)[0].length;
  const out = [];
  for (let k = i + 1; k < lines.length; k++) {
    const m = lines[k].match(/^(#+) /);
    if (m && m[1].length <= level) break;
    out.push(lines[k]);
  }
  return out.join("\n").trim();
}

function chatSources(baseCfg, { cutoff, sync = {}, hasResults, local }) {
  const ex = exampleFor(baseCfg);
  if (!ex) return null;
  const cfg = { ...baseCfg, __view: { ...sync, imp: cutoff?.n ?? sync.imp } };
  const uploaded = baseCfg.datasetId === "__upload__";
  const fileName = String(baseCfg.datasetName || "");
  const scrub = (t) => {
    if (local || !uploaded || !fileName) return t;
    const base = fileName.replace(/\.[^.]+$/, "");
    return [fileName, base].filter((x) => x.length > 2).reduce((acc, x) => acc.split(x).join("the uploaded dataset"), t);
  };
  const mName = (m) => (MODELS.find((x) => x.id === m) || MODELS_SURV.find((x) => x.id === m) || {}).name || m;
  const survival = cfg.task === "survival", multiclass = cfg.task === "multiclass";
  const taskName = TASKS.find((t) => t.id === cfg.task)?.name || cfg.task;
  const nFeat = (cfg.selectedFeatures || FEATURES_ALL).length;

  let svQc = null;
  try { svQc = survival ? getSurvivalQC(ex) : null; } catch { svQc = null; }
  const data = [
    `Task: ${taskName}.`,
    survival
      ? `Outcome: follow-up time "${cfg.timeCol}" (${cfg.timeUnit || "days"}) and event "${cfg.eventCol}" (${cfg.eventValue} = event).`
      : multiclass ? `Classes (in the user's order, most severe first): ${(multiclassClasses(ex) || []).map((c) => `${c.name} (n = ${c.n})`).join(", ")}.`
        : cfg.pos ? `Positive class: ${cfg.pos} (n = ${ex.counts?.[cfg.pos] ?? "?"}), reference class: ${cfg.neg} (n = ${ex.counts?.[cfg.neg] ?? "?"}).` : null,
    `Dataset: ${uploaded ? (local ? fileName : "uploaded dataset") : ex.name}. Samples: ${ex.nSamples}, candidate features: ${ex.nFeatures}, features used: ${nFeat}.`,
    svQc?.summary ? `Events: ${svQc.summary.nEvents}, censored: ${svQc.summary.nCensored} (${Math.round(svQc.summary.censRate * 100)}%)${svQc.summary.medianFollowup != null ? `, median follow-up ${fmtN(svQc.summary.medianFollowup)} ${cfg.timeUnit || "days"}` : ""}${svQc.summary.medianOS != null ? `, median survival ${fmtN(svQc.summary.medianOS)}` : ", median survival not reached"}.` : null,
  ].filter(Boolean).join("\n");

  const dc = ex.dataCheck || {};
  const naLabel = { impute_knn: "k-nearest-neighbor imputation fitted in each training part", impute_median: "median imputation fitted in each training part", drop_features: "features with missing values dropped", drop_samples: "samples with missing values dropped" }[cfg.na_action] || cfg.na_action;
  const ids = idColumns(cfg);
  const quality = [
    dc.nMissing ? `Missing values: ${dc.nMissing} (${dc.pctMissing}% of cells) in ${(dc.colsWithNa || []).length} columns. Most affected: ${(dc.worst || []).map((w) => `${w.name} (${w.n})`).join(", ")}. Handling: ${naLabel}.` : "Missing values: none.",
    (dc.constant || []).length ? `Constant columns (no information): ${dc.constant.length}.` : null,
    (dc.nonNumeric || []).length ? `Non-numeric columns set aside: ${dc.nonNumeric.join(", ")}.` : null,
    ids.length ? `ID column (not used as a predictor, contents never shared): ${ids.join(", ")}.` : null,
    `Scaling: z-scores fitted in each training part${(cfg.noncont || []).length ? `, except ${cfg.noncont.join(", ")}` : ""} (tree models are not scaled).`,
  ].filter(Boolean).join("\n");

  let qc = null;
  try { qc = survival ? svQc : multiclass ? getMulticlassQC(ex) : getQC(ex); } catch { qc = null; }
  const qcFigs = qcFigures(cfg, ex).map((f) => ({
    ...f,
    chatText: f.id === "qc_pca" && qc?.pca ? `PC1 explains ${qc.pca.varPC1}% and PC2 ${qc.pca.varPC2}% of the variance.`
      : f.id === "qc_km" && (svQc?.riskTable || []).length ? `Number at risk over time (${cfg.timeUnit || "days"}): ${svQc.riskTable.map((r) => `${Math.round(r.t)}: ${r.atRisk} at risk, ${r.events} events`).join("; ")}.`
        : f.id === "qc_balance" ? `Samples per class: ${multiclass ? (qc?.balance || []).map((b) => `${b.name} ${b.n}`).join(", ") : (ex.classes || []).map((c) => `${c} ${ex.counts?.[c] ?? 0}`).join(", ")}.` : null,
  }));

  const tuned = cfg.kinner !== "none";
  const method = (TUNE_METHODS.find((m) => m[0] === cfg.tuneMethod) || [, cfg.tuneMethod])[1];
  const modeName = MODES.find((m) => m.id === cfg.mode)?.name;
  let settings = "";
  try {
    settings = reportSettingsRows(cfg, ex, { mName, missingLabel: dc.nMissing ? naLabel : "No missing values detected", modeName, tuned, method })
      .map(([g, k, v]) => `${String(g).replace(/\*\*/g, "")}${g ? ": " : "  "}${k}: ${v}`).join("\n");
  } catch { settings = `Analysis: ${modeName}, models: ${cfg.models.map(mName).join(", ")}.`; }

  const src = { task: cfg.task, mode: cfg.mode, models: cfg.models.map((id) => ({ id, name: mName(id) })), topN: explainN(cfg, 1e9),
    data: scrub(data), quality: scrub(quality), qcFigs, settings: scrub(settings), hasResults: false,
    sig: JSON.stringify([baseCfg.datasetId, baseCfg.task, sync, cutoff, hasResults]) };
  if (!hasResults || !getStoredResults()) return src;

  const noCsv = () => {};
  const raw = getResults(cfg);
  const runIdx = sync.run ?? raw.repIdx;
  const res = { perModel: projectRun(raw.perModel, runIdx) };
  const isSets = cfg.mode === "compare_sets";
  const isBinary = cfg.task === "binary";
  const setCmp = isBinary && isSets ? getSetComparison(cfg) : null;
  const ntCmp = !isBinary && isSets ? getTaskSetComparison(cfg) : null;
  const mcRaw = multiclass && !isSets ? getMulticlass(cfg) : null;
  const svRaw = survival && !isSets ? getSurvival(cfg) : null;
  const mc = mcRaw && sync.run != null ? mcAtRun(mcRaw, sync.run) : mcRaw;
  const sv = svRaw && sync.run != null ? svAtRun(svRaw, sync.run) : svRaw;
  let figs = [], tables = [];
  try {
    figs = isSets ? (isBinary ? figureList(cfg, res, setCmp) : setComparisonFigures(cfg, ntCmp)) : multiclass ? multiclassFigures(cfg, mc) : survival ? survivalFigures(cfg, sv) : figureList(cfg, res, null);
    tables = isSets ? (isBinary ? csvList(cfg, res, setCmp, noCsv, raw) : setComparisonCsvs(cfg, ntCmp, noCsv)) : isBinary ? csvList(cfg, res, null, noCsv, raw) : newTaskCsvs(cfg, mc, sv, noCsv);
  } catch { figs = []; tables = []; }
  figs = figs.filter((f) => f.group !== "lime");
  tables = tables.map((t) => {
    if (t.label === "Time-dependent ROC") {
      const seen = new Set();
      return { label: "Time-dependent ROC summary", headers: ["Model", "TimePoint", "TimePointUnit", "AUC", "AUC_SD"],
        rows: t.rows.filter((r) => { const k = `${r[0]}|${r[1]}`; if (seen.has(k)) return false; seen.add(k); return true; }).map((r) => [r[0], r[1], r[2], r[7], r[8]]) };
    }
    return t;
  });
  if (sv && cfg.shap) {
    const marks = yearMarks(cfg, Infinity);
    const rows = sv.models.flatMap((m) => {
      const ss = m.survshap;
      if (!ss?.rows?.length) return [];
      const at = (t) => { if (!ss.t.length || t < ss.t[0] || t > ss.t[ss.t.length - 1]) return null; let k = 0; while (k < ss.t.length - 1 && ss.t[k + 1] <= t) k++; return k; };
      return ss.rows.slice(0, explainN(cfg, 1e9)).map((r) => {
        const k = r.v.indexOf(Math.max(...r.v));
        return [m.name, r.name, r.psi, ss.t[k], r.v[k], ...marks.map((mk) => { const j = at(mk.t); return j == null ? "NA" : r.v[j]; })];
      });
    });
    if (rows.length) tables.push({ label: "SurvSHAP(t) summary", headers: ["Model", "Feature", "IntegratedMeanAbsSurvSHAP", `PeakTime_${cfg.timeUnit || "days"}`, "PeakMeanAbsSurvSHAP", ...marks.map((mk) => `MeanAbsSurvSHAP_${mk.label.replace(" ", "")}`)], rows });
  }

  const limeModels = isSets ? [] : multiclass ? (mc?.perModel || []) : survival ? [] : res.perModel;
  const top = explainN(cfg, Infinity);
  let n = 0;
  const limeCases = cfg.lime ? limeModels.flatMap((m) => (m.limeCases || []).filter((c) => (c.rows || []).length).map((c, i) => {
    n += 1;
    const why = c.kind === "confident" ? `Most confident correct ${c.of}` : c.kind === "ambiguous" ? "Most ambiguous sample" : limeKindLabel(c);
    return {
      key: `lime_${m.id}_${i}`, n, model: m.name, why, id: c.id,
      text: [`Case ${n} (${m.name}). Picked as: ${why}. True class: ${c.true}, predicted: ${c.pred} (probability ${fmtN(c.p)}). Explained class: ${c.label}.`,
        `Rules (local weight): ${c.rows.slice(0, top).map((r) => `${r.label} (${r.w >= 0 ? "+" : ""}${fmtN(r.w)})`).join(", ")}.`, "The sample ID is not shared."].join("\n"),
      fig: { id: `lime_${m.id}_${i}`, label: `LIME · ${m.name} · Case ${n}`, titleDefault: m.name, group: "lime", node: <LimeExplanation rows={c.rows.slice(0, top)} /> },
    };
  })) : [];

  const report = [];
  try {
    const md = reproReport(cfg, res, setCmp, ex, { mc, sv, ntCmp, cutoff });
    const methods = mdSection(md, "### Methods narrative").split("\n").filter((l) => l.startsWith(">")).map((l) => l.replace(/^>\s?/, "")).join("\n").replace(/\n{2,}/g, "\n\n").trim();
    const parts = [
      ["methods", "Methods", methods],
      ["results", "Results summary", [mdSection(md, "### Performance summary"), mdSection(md, "### Selected hyperparameter values")].filter(Boolean).join("\n\n")],
      ["caveats", "Caveats", mdSection(md, "### Guardrails and caveats")],
      ["software", "Software", mdSection(md, "## Software and implementation")],
      ["references", "References", mdSection(md, "## References")],
      ["tripod", "TRIPOD+AI", mdSection(md, "### Part 3. TRIPOD+AI checklist map")],
    ];
    parts.forEach(([id, label, text]) => text && report.push({ id, label, text: scrub(text) }));
  } catch { }

  const patient = [];
  if (local) {
    const recs = ex._ds?.records || [];
    const idCol = ids[0];
    const idOf = (r, i) => (idCol && r[idCol] != null ? String(r[idCol]) : `row ${i + 1}`);
    const outcome = survival ? (r) => `${r[cfg.timeCol]} ${cfg.timeUnit || "days"}, ${String(r[cfg.eventCol]) === String(cfg.eventValue) ? "event" : "censored"}` : (r) => String(r[cfg.labelCol]);
    patient.push({ id: "ids", label: "Sample IDs and outcome", text: recs.slice(0, 2000).map((r, i) => `${idOf(r, i)}: ${outcome(r)}`).join("\n") + (recs.length > 2000 ? `\n(first 2000 of ${recs.length})` : "") });
    if (limeCases.length) patient.push({ id: "limeids", label: "LIME case IDs", text: limeCases.map((c) => `Case ${c.n} (${c.model}): ${c.id}`).join("\n") });
    const shapT = tables.find((t) => t.label === "SHAP values");
    if (shapT) patient.push({ id: "shap", label: "SHAP per sample", text: `Model | Feature | SampleIndex | SHAP | FeatureValueNorm\n${shapT.rows.slice(0, 4000).map((r) => r.map((c) => (typeof c === "number" ? fmtN(c) : c)).join(" | ")).join("\n")}` });
    const imp = (res.perModel[0]?.importance || mc?.perModel?.[0]?.importance || sv?.models?.[0]?.importance || []).slice(0, explainN(cfg, 1e9)).map((f) => f.name);
    if (imp.length) {
      const cap = Math.max(1, Math.floor(4000 / imp.length));
      patient.push({ id: "values", label: "Feature values (top features)", text: [`ID | ${imp.join(" | ")}`, ...recs.slice(0, cap).map((r, i) => [idOf(r, i), ...imp.map((f) => (typeof r[f] === "number" ? fmtN(r[f]) : r[f] ?? "NA"))].join(" | "))].join("\n") + (recs.length > cap ? `\n(first ${cap} of ${recs.length} samples)` : "") });
    }
  }

  return { ...src, hasResults: true, figs, tables, limeCases, report, patient };
}
const fmtN = (v) => (v == null || !Number.isFinite(Number(v)) ? "NA" : String(+Number(v).toFixed(3)));

// ---- Report and methods text ----

// App, library and engine versions cited in the reproducibility report.
const APP_NAME = "EasyOmicsMarker";
const APP_VERSION = pkg.version;
// Exact installed versions, read from package-lock.json at build time (next.config.mjs).
const WEB_STACK = (() => { try { return JSON.parse(process.env.WEB_STACK || "{}"); } catch { return {}; } })();

const ANALYSIS_ENGINE = { name: "EasyOmicsMarker Python pipeline (python/ml_pipeline.py)", runtime: "Pyodide 0.27.2 (Python 3.12, WebAssembly)" };

// Implementation of each model, as cited in the report.
const MODEL_LIB = {
  RF: "scikit-learn RandomForestClassifier / ExtraTreesClassifier",
  SVM: "scikit-learn SVC (linear kernel)",
  PLSDA: "scikit-learn PLSRegression (PLS-DA)",
  LOGIT: "scikit-learn LogisticRegression",
  XGB: "xgboost",
  LGBM: "lightgbm",
  CATB: "CatBoostClassifier (EasyOmicsMarker port of catboost 1.2.10 in NumPy, with its defaults: symmetric trees, GreedyLogSum borders, Cosine split score, Newton leaves, MVS / Bayesian bootstrap, random strength 1)",
  MLP: "scikit-learn MLPClassifier",
  ENET: "elastic-net logistic / multinomial regression by glmnet's coordinate descent (EasyOmicsMarker, NumPy, matching R glmnet coefficients)",
  COXPH: "Ridge-penalized Cox model (EasyOmicsMarker, NumPy)",
  COXNET: "Elastic-net Cox model (EasyOmicsMarker, NumPy, glmnet-style)",
  GBS: "Component-wise gradient-boosted Cox model (EasyOmicsMarker, NumPy, following scikit-survival ComponentwiseGradientBoostingSurvivalAnalysis)",
  RSF: "Random survival forest (EasyOmicsMarker, NumPy)",
};
// Reference library (and version) that each in-house implementation follows; show() picks the
// rows that apply to a configuration.
const REFERENCE_LIBS = [
  { show: (c) => c.models.includes("COXPH"), what: "Ridge-penalized Cox (Ridge Cox)", ref: "scikit-survival 0.28.0 CoxPHSurvivalAnalysis" },
  { show: (c) => c.models.includes("COXNET"), what: "Elastic-net Cox (Coxnet)", ref: "scikit-survival 0.28.0 CoxnetSurvivalAnalysis" },
  { show: (c) => c.models.includes("GBS"), what: "Gradient-boosted Cox", ref: "scikit-survival 0.28.0 ComponentwiseGradientBoostingSurvivalAnalysis" },
  { show: (c) => c.models.includes("RSF"), what: "Random survival forest", ref: "scikit-survival 0.28.0 RandomSurvivalForest" },
  { show: (c) => c.models.includes("CATB"), what: "CatBoost", ref: "catboost 1.2.10 CatBoostClassifier (same predictions with random_strength=0 and bootstrap_type=\"No\")" },
  { show: (c) => c.task === "survival", what: "Kaplan-Meier and log-log Greenwood 95% CI", ref: "lifelines 0.30.3 KaplanMeierFitter" },
  { show: (c) => c.task === "survival", what: "Log-rank test", ref: "lifelines 0.30.3 logrank_test, statsmodels 0.15.0 survdiff" },
  { show: (c) => c.task === "survival", what: "Univariable Cox hazard ratios (Efron ties)", ref: "statsmodels 0.15.0 PHReg" },
  { show: (c) => c.task === "survival", what: "Harrell C-index", ref: "scikit-survival 0.28.0 concordance_index_censored, lifelines 0.30.3 concordance_index" },
  { show: (c) => c.task === "survival", what: "Uno AUC(t), time-dependent ROC, Brier(t), and integrated Brier score (IPCW)", ref: "scikit-survival 0.28.0 cumulative_dynamic_auc, brier_score, integrated_brier_score" },
  { show: (c) => c.task !== "survival", what: "AUC (Mann-Whitney) and macro AUC (one-vs-rest)", ref: "scikit-learn 1.9.1 roc_auc_score" },
  { show: (c) => c.task !== "survival" && c.models.includes("LOGIT"), what: "Logistic regression absolute z importance (as caret varImp.glm)", ref: "statsmodels 0.15.0 Logit" },
  { show: (c) => c.shap && c.models.some((m) => ["SVM", "PLSDA", "LOGIT", "ENET", "COXPH", "COXNET"].includes(m)), what: "Linear SHAP", ref: "shap 0.54.1 LinearExplainer" },
  { show: (c) => c.shap && (c.task === "survival" || c.models.includes("MLP") || (c.task === "multiclass" && c.models.includes("SVM"))), what: "Exact and permutation Shapley values", ref: "shap 0.54.1 ExactExplainer and PermutationExplainer" },
  { show: (c) => c.shap && c.task === "survival", what: "SurvSHAP(t): Shapley values of the predicted survival probability over time", ref: "survshap 0.4.2 PredictSurvSHAP (Krzyziński et al. 2023, Knowledge-Based Systems 262:110234)" },
  { show: (c) => c.shap && c.models.some((m) => ["RF", "XGB", "LGBM", "CATB"].includes(m)), what: "Interventional TreeSHAP (random forest, XGBoost, LightGBM, CatBoost)", ref: "shap 0.54.1 TreeExplainer (feature_perturbation=\"interventional\", Lundberg et al. 2020)" },
  { show: (c) => c.kinner !== "none" && c.tuneMethod === "grid", what: "Grid search selection on the inner CV", ref: "scikit-learn 1.9.1 GridSearchCV" },
  { show: (c) => c.na_action === "impute_median", what: "Median imputation", ref: "scikit-learn 1.9.1 SimpleImputer" },
  { show: () => true, what: "z-scores (SD with n − 1)", ref: "R scale(), NumPy 2.5.4" },
  { show: () => true, what: "Stratified sliding holdout (every sample tested), training share per class", ref: "caret createDataPartition (R) sizing" },
];

// Python packages reported from the versions measured during the run, in report order.
const PY_PACKAGES = [["python", "Python"], ["pyodide", "Pyodide"],
  ["numpy", "NumPy"], ["scipy", "SciPy"], ["sklearn", "scikit-learn"], ["pandas", "pandas"], ["statsmodels", "statsmodels"],
  ["xgboost", "XGBoost"], ["lightgbm", "LightGBM"], ["optuna", "Optuna"], ["lime", "lime"]];
// How feature importance is computed for each model, as cited in the report.
const IMPORTANCE_LIB = {
  RF: "impurity decrease (scikit-learn feature_importances_)", SVM: "summed squared coefficients w² on z-scored predictors, over the one-vs-one hyperplanes for several classes (SVM-RFE criterion, Guyon et al. 2002)",
  PLSDA: "variable importance in projection, VIP (Wold et al. 2001, following ropls)", LOGIT: "|z| (unpenalized) or summed |coefficients| (penalized)", ENET: "summed |coefficients|",
  XGB: "total gain (xgboost)", LGBM: "total gain (lightgbm)", CATB: "PredictionValuesChange (as catboost get_feature_importance)",
  MLP: "permutation importance on the test part (scikit-learn, 5 repeats)",
};

// Implementation of each tuning method, as cited in the report.
const TUNE_LIB = { grid: "Grid search on the inner CV (scikit-learn StratifiedKFold)", random: "Random search on the inner CV (scikit-learn StratifiedKFold)", bayes: "Optuna (TPE sampler, with the first 5 trials random and the rest guided by TPE)" };

// Default number of trials for Bayesian search: the first 5 are random, so 20 leaves 15 guided by TPE.
const BAYES_BUDGET = 20;
// Settings when the search method changes: Bayesian search starts at BAYES_BUDGET trials (a larger budget is
// kept), and leaving it goes back to the usual 10 when that default was untouched.
const bayesBudget = (cfg, id) => (id === "bayes"
  ? { tuneMethod: id, tuneBudget: Math.max(BAYES_BUDGET, Number(cfg.tuneBudget) || 0) }
  : { tuneMethod: id, ...(cfg.tuneMethod === "bayes" && Number(cfg.tuneBudget) === BAYES_BUDGET ? { tuneBudget: 10 } : {}) });

// Number with `d` decimals, or null when missing.
const safeFixed = (v, d = 3) => (v == null || Number.isNaN(Number(v)) ? null : Number(v).toFixed(d));
const pText = (p) => (p == null ? "not available" : p < 0.001 ? "<0.001" : p.toFixed(3));

// Number and p-value formatters following a journal's style (e.g. Lancet mid-dot decimals, JAMA p values).
function makeJournalFmt(journalGuide) {
  const lancet = journalGuide === "lancet";
  const jama = journalGuide === "jama";
  const nejm = journalGuide === "nejm";

  const pLab = (jama || journalGuide === "nature") ? "*P*" : "p";
  const dot = (s) => (lancet ? String(s).replace(/\./g, "·") : String(s));
  const num = (x, d = 3) => (x == null || Number.isNaN(Number(x)) ? "NA" : dot(Number(x).toFixed(d)));

  const pv = (p) => {
    if (p == null || Number.isNaN(Number(p))) return "NA";
    p = Number(p);

    if (lancet) return p < 0.0001 ? "<0·0001" : Number(p).toFixed(4).replace(".", "·");

    if (jama) {
      if (p > 0.99) return ">.99";
      if (p < 0.001) return "<.001";
      return (p < 0.01 ? p.toFixed(3) : p.toFixed(2)).replace(/^0/, "");
    }

    if (nejm) {
      if (p < 0.001) return "<0.001";
      return p < 0.01 ? p.toFixed(3) : p.toFixed(2);
    }

    return p < 0.001 ? "<0.001" : p.toFixed(3);
  };
  return { num, pv, dot, pLab };
}

// Methods sentence describing the cross-validation design.
function reportValidationSentence(cfg) {
  const outer = Number(cfg.kouter);
  const outerText = Number.isFinite(outer) ? `a ${outer}-fold outer loop` : "an outer loop";
  const innerText = cfg.kinner === "loocv"
    ? "a leave-one-out inner loop"
    : (Number.isFinite(Number(cfg.kinner)) ? `a ${Number(cfg.kinner)}-fold inner loop` : "an inner loop");

  if (!reportAnyTuned(cfg)) {
    const k = Number.isFinite(outer) ? `${outer}-fold ` : "";
    return `Model performance was estimated using ${k}cross-validation for generalization assessment.`;
  }
  return `Model performance was estimated with a nested cross-validation procedure comprising ${outerText} for generalization assessment and ${innerText} for hyperparameter optimization.`;
}

function reportAnyTuned(cfg) {
  const params = cfg.task === "survival" ? TUNE_PARAMS_SURV : TUNE_PARAMS;
  return (cfg.models || []).some((mid) => {
    const tunable = (params[mid] || []).filter((p) => !p.startsWith("("));
    return (cfg.tuneParams?.[mid] ?? tunable).some((p) => tunable.includes(p));
  });
}

function reportSelectionMetric(cfg) {
  if (cfg.task === "survival") return "concordance index";
  if (cfg.task === "multiclass") return "macro-averaged area under the receiver operating characteristic curve (ROC AUC)";
  return "area under the receiver operating characteristic curve (ROC AUC)";
}

// Plain-language names of the tuned hyperparameters of a model.
function tuningPropertiesForModel(mid, selected) {

  const props = {
    RF: {
      mtry: "the number of predictors sampled at each split (mtry)",
      max_features: "the number of predictors sampled at each split (max_features)",
      "min.node.size": "the minimum node size (min.node.size)",
      min_node_size: "the minimum node size (min_node_size)",
      min_samples_leaf: "the minimum leaf size (min_samples_leaf)",
      splitrule: "the split rule (splitrule)",
      criterion: "the split criterion (criterion)",
      ntrees: "the number of trees (ntrees)",
      n_estimators: "the number of trees (n_estimators)",
    },
    SVM: {
      C: "the regularization strength (C)",
      cost: "the regularization strength (cost)",
      gamma: "the kernel width (gamma)",
      kernel: "the kernel type (kernel)",
    },
    PLSDA: {
      ncomp: "the number of latent components (ncomp)",
      n_components: "the number of latent components (n_components)",
    },
    LOGIT: {
      "C (inverse reg. strength)": "the regularization strength (C)",
      "penalty (l1/l2)": "the penalty type (penalty)",
      C: "the regularization strength (C)",
      penalty: "the penalty type (penalty)",
      class_weight: "the class weighting (class_weight)",
    },
    ENET: {
      "alpha (L1 ratio)": "the balance between the L1 and L2 penalties (alpha)",
      "lambda (penalty)": "the overall penalty strength (lambda)",
      alpha: "the overall penalty strength (alpha)",
      lambda: "the overall penalty strength (lambda)",
      l1_ratio: "the balance between the L1 and L2 penalties (l1_ratio)",
    },
    XGB: {
      max_depth: "the maximum tree depth (max_depth)",
      eta: "the learning rate (eta)",
      learning_rate: "the learning rate (learning_rate)",
      nrounds: "the number of boosting rounds (nrounds)",
      n_estimators: "the number of boosting rounds (n_estimators)",
      subsample: "the row subsampling fraction (subsample)",
      colsample_bytree: "the predictor subsampling fraction (colsample_bytree)",
      min_child_weight: "the minimum child weight (min_child_weight)",
      gamma: "the minimum split gain (gamma)",
    },
    LGBM: {
      num_leaves: "the number of leaves (num_leaves)",
      max_depth: "the maximum tree depth (max_depth)",
      learning_rate: "the learning rate (learning_rate)",
      n_estimators: "the number of boosting rounds (n_estimators)",
      bagging_fraction: "the row subsampling fraction (bagging_fraction)",
      feature_fraction: "the predictor subsampling fraction (feature_fraction)",
      min_data_in_leaf: "the minimum samples per leaf (min_data_in_leaf)",
      lambda_l1: "the L1 penalty (lambda_l1)",
      lambda_l2: "the L2 penalty (lambda_l2)",
    },
    CATB: {
      depth: "the tree depth (depth)",
      learning_rate: "the learning rate (learning_rate)",
      iterations: "the number of boosting rounds (iterations)",
      l2_leaf_reg: "the L2 leaf penalty (l2_leaf_reg)",
      random_strength: "the split-score noise (random_strength)",
    },
    MLP: {
      "hidden units": "the number of hidden units",
      "learning rate": "the learning rate",
      epochs: "the number of training epochs",
      "L2 weight decay (alpha)": "the weight penalty (alpha)",
      hidden_layer_sizes: "the hidden-layer sizes (hidden_layer_sizes)",
      alpha: "the weight penalty (alpha)",
      learning_rate_init: "the initial learning rate (learning_rate_init)",
      batch_size: "the mini-batch size (batch_size)",
      max_iter: "the number of training epochs (max_iter)",
      dropout: "the dropout rate (dropout)",
    },
    COXPH: {
      "alpha (ridge penalty)": "the ridge penalty strength (alpha)",
      alpha: "the ridge penalty strength (alpha)",
    },
    COXNET: {
      "penalty strength": "the overall penalty strength (as a fraction of the smallest penalty that removes every feature)",
      alphas: "the penalty path (alphas)",
      alpha_min_ratio: "the penalty range (alpha_min_ratio)",
      l1_ratio: "the balance between the L1 and L2 penalties (l1_ratio)",
    },
    RSF: {
      max_features: "the number of predictors sampled at each split (max_features)",
      min_samples_leaf: "the minimum leaf size (min_samples_leaf)",
      n_estimators: "the number of trees (n_estimators)",
    },
    GBS: {
      subsample: "the row subsampling fraction (subsample)",
      learning_rate: "the learning rate (learning_rate)",
      n_estimators: "the number of boosting rounds (n_estimators)",
      max_depth: "the maximum tree depth (max_depth)",
      dropout_rate: "the dropout rate (dropout_rate)",
    },
  };
  const byParam = props[mid] || {};
  const fallback = {
    RF: ["the number of predictors sampled at each split (mtry)", "the minimum node size (min.node.size)"],
    SVM: ["the regularization strength (C)"],
    PLSDA: ["the number of latent components (ncomp)"],
    LOGIT: ["the regularization strength (C)"],
    ENET: ["the overall penalty strength", "the balance between the L1 and L2 penalties"],
    XGB: ["the tree depth", "the learning rate", "the number of boosting rounds"],
    LGBM: ["the tree depth", "the learning rate", "the number of boosting rounds"],
    CATB: ["the tree depth", "the learning rate", "the number of boosting rounds"],
    MLP: ["the network capacity", "the weight penalty", "the learning rate"],
    COXPH: ["the ridge penalty strength (alpha)"],
    COXNET: ["the penalty strength"],
    RSF: ["the number of predictors sampled at each split", "the minimum leaf size"],
    GBS: ["the number of boosting rounds", "the learning rate"],
  };
  const mapped = selected.map((p) => byParam[p]).filter(Boolean);
  const values = mapped.length ? mapped : (selected.length ? (fallback[mid] || ["model complexity"]) : []);

  return [...new Set(values.map((v) => v.replace(/\s*\([^)]*\)\s*$/, "")))];
}

function joinHuman(items) {
  if (!items.length) return "";
  if (items.length === 1) return items[0];
  if (items.length === 2) return `${items[0]} and ${items[1]}`;
  return `${items.slice(0, -1).join(", ")}, and ${items[items.length - 1]}`;
}

// Full model name used in the methods text.
function reportModelName(mid) {
  const names = {
    RF: "Random Forest (RF)",
    SVM: "Support Vector Machine (SVM) with a linear kernel",
    PLSDA: "Partial Least Squares Discriminant Analysis (PLS-DA)",
    LOGIT: "Logistic Regression",
    XGB: "XGBoost",
    LGBM: "LightGBM",
    CATB: "CatBoost",
    MLP: "Neural Network (NN)",
    ENET: "Elastic Net",
    COXPH: "Ridge-penalized Cox proportional hazards (Ridge Cox)",
    COXNET: "Elastic-Net Cox (Coxnet)",
    GBS: "Gradient-Boosted Cox",
    RSF: "Random Survival Forest (RSF)",
  };
  return names[mid] || mid;
}

function reportModelList(modelIds) {
  return joinHuman((modelIds || []).map(reportModelName));
}

function countWord(n) {
  const words = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"];
  return words[n] || String(n);
}

// Sentence templates and purpose phrases describing each model's tuning.
const TUNING_TEXT = {
  RF: { multi: "The RF search space contained {p}", name: "RF",
    why: { one: ["affect", "the structure of the individual trees"], many: ["govern", "tree complexity and the diversity of the ensemble"] } },
  SVM: { multi: "SVM was fitted across values of {p}", name: "SVM",
    why: { one: ["control", "the trade-off between margin width and training misclassification"] } },
  PLSDA: { multi: "PLS-DA was tuned over {p}", name: "PLS-DA",
    why: { one: ["define", "the dimensionality of the latent space used for classification"] } },
  LOGIT: { multi: "Logistic regression settings included {p}", name: "logistic regression",
    why: { one: ["control", "how strongly the coefficients are shrunk toward zero"], many: ["determine", "the form and strength of coefficient shrinkage"] } },
  ENET: { multi: "Elastic-net candidates differed in {p}", name: "the elastic net",
    why: { one: ["set", "the amount or type of regularization"], many: ["set", "the amount of shrinkage and the sparsity of the coefficients"] } },
  XGB: { multi: "XGBoost hyperparameters comprised {p}", name: "XGBoost",
    why: { one: ["regulate", "the complexity of the boosted trees"], many: ["regulate", "model complexity and the contribution of each boosting step"] } },
  LGBM: { multi: "The LightGBM hyperparameter space consisted of {p}", name: "LightGBM",
    why: { one: ["constrain", "the growth of the leaf-wise trees"], many: ["constrain", "leaf-wise tree growth and the risk of overfitting"] } },
  CATB: { multi: "CatBoost was tuned over {p}", name: "CatBoost",
    why: { one: ["regulate", "the complexity of the oblivious trees"], many: ["determine", "tree depth, step size, and leaf regularization"] } },
  MLP: { multi: "The NN search covered {p}", name: "the NN",
    why: { one: ["influence", "network capacity or training"], many: ["influence", "network capacity and the training process"] } },
  COXPH: { multi: "Ridge Cox was fitted across values of {p}", name: "Ridge Cox",
    why: { one: ["control", "how strongly the coefficients are shrunk toward zero"] } },
  COXNET: { multi: "The Coxnet search space contained {p}", name: "Coxnet",
    why: { one: ["set", "the amount or type of regularization"], many: ["set", "the amount of shrinkage and the number of non-zero coefficients"] } },
  GBS: { multi: "Gradient-boosted Cox candidates differed in {p}", name: "the gradient-boosted Cox model",
    why: { one: ["regulate", "the complexity of the boosted model"], many: ["regulate", "model complexity and the contribution of each boosting step"] } },
  RSF: { multi: "RSF settings included {p}", name: "RSF",
    why: { one: ["affect", "the structure of the survival trees"], many: ["govern", "tree size and the diversity of the forest"] } },
};

// Third-person and -ing forms of the purpose verbs.
const PURPOSE_VERBS = {
  affect: ["affects", "affecting"], govern: ["governs", "governing"], control: ["controls", "controlling"],
  define: ["defines", "defining"], determine: ["determines", "determining"], set: ["sets", "setting"],
  regulate: ["regulates", "regulating"], constrain: ["constrains", "constraining"], influence: ["influences", "influencing"],
  adjust: ["adjusts", "adjusting"],
};

function purposeClause([verb, object], many, idx = 0) {
  const [third, ing] = PURPOSE_VERBS[verb] || [`${verb}s`, `${verb}ing`];
  const form = idx % 3, round = Math.floor(idx / 3) % 3;
  if (form === 1) return `, ${many ? ["jointly ", "together ", ""][round] : ""}${ing} ${object}`;
  if (form === 2) return many ? `, parameters that ${verb} ${object}` : `, a parameter that ${third} ${object}`;
  return many ? `, which ${["together ", "", "collectively "][round]}${verb} ${object}` : `, which ${third} ${object}`;
}

// Methods sentences describing which hyperparameters were tuned for each model and how.
function reportTuningSentence(cfg, mName) {
  const params = cfg.task === "survival" ? TUNE_PARAMS_SURV : TUNE_PARAMS;
  const modelProps = cfg.models.map((mid) => {
    const tunable = (params[mid] || []).filter((p) => !p.startsWith("("));
    const selected = (cfg.tuneParams?.[mid] ?? tunable).filter((p) => tunable.includes(p));
    return { mid, selected, props: tuningPropertiesForModel(mid, selected) };
  });
  const cap = (t) => t.replace(/^\w/, (c) => c.toUpperCase());
  const T = (mid) => TUNING_TEXT[mid] || { multi: `${mName(mid)} was tuned over {p}`, name: mName(mid), why: {} };
  const purpose = (m, idx) => {
    const many = m.props.length > 1;

    if (m.mid === "LOGIT" && m.selected.includes("class_weight")) {
      return purposeClause(many ? ["determine", "coefficient shrinkage and the relative weight of the classes"] : ["adjust", "the relative weight of the classes"], many, idx);
    }
    const w = T(m.mid).why || {};
    const spec = (many && w.many) || w.one;
    return spec ? purposeClause(spec, many, idx) : "";
  };
  const clause = (m, kind, idx = 0) => {

    const tpl = kind === "solo" ? `${cap(T(m.mid).name)} was tuned within the inner loop over {p}` : T(m.mid).multi;
    const body = tpl.replace("{p}", joinHuman(m.props));
    return `${body}${purpose(m, idx)}.`;
  };
  const tuned = modelProps.filter((m) => m.selected.length && m.props.length);
  const fixed = modelProps.filter((m) => !m.selected.length);

  const fixedClause = fixed.length ? `the hyperparameters of ${joinHuman(fixed.map((m) => T(m.mid).name))} were held fixed` : "";
  if (!tuned.length) {
    return `No hyperparameter tuning was performed, and ${fixedClause}.`;
  }
  const metric = reportSelectionMetric(cfg);
  const best = cfg.task === "survival" ? "mean concordance index" : `mean ${metric}`;
  const fixedSentences = fixedClause ? ` ${cap(fixedClause)}.` : "";
  if (modelProps.length === 1) {
    return `${clause(tuned[0], "solo")} The setting with the highest ${best} across the inner folds was retained.`;
  }

  return `Hyperparameters were optimized separately for each algorithm within the inner loop, retaining the setting with the highest ${best}. ${tuned.map((m, k) => clause(m, "multi", k)).join(" ")}${fixedSentences}`;
}

function missingSummary(ex) {
  const q = ex?.dataCheck;
  const n = Number(q?.nMissing || 0);
  return {
    n,
    pct: q?.pctMissing,
    hasMissing: n > 0,
  };
}

// Methods sentence describing how missing values were handled.
function reportMissingActionSentence(cfg, ex) {
  const ms = missingSummary(ex);
  if (!ms.hasMissing) return "";
  const verb = ms.n === 1 ? "was" : "were";
  const countText = `A total of ${ms.n} missing value${ms.n === 1 ? "" : "s"}${ms.pct ? ` (${ms.pct}%)` : ""}`;
  if (cfg.na_action === "impute_knn") return `${countText} ${verb} imputed by k-nearest-neighbor imputation fitted within each training fold.`;
  if (cfg.na_action === "impute_median") return `${countText} ${verb} imputed by the training-fold median.`;
  if (cfg.na_action === "drop_samples") return `Records with any missing value among the included variables were excluded (${countText.replace(/^A total of /, "")} detected).`;
  if (cfg.na_action === "drop_features") return `Predictors with any missing value were excluded before model development (${countText.replace(/^A total of /, "")} detected).`;
  return `${countText} ${verb} handled according to the selected missing-data setting.`;
}

// Methods sentences on missing-value handling and centering/scaling.
function reportPreprocessingSentence(cfg, nc, ex) {
  const steps = [];
  const missingAction = reportMissingActionSentence(cfg, ex);
  if (missingAction) steps.push(missingAction);

  steps.push(nc.length
    ? "Continuous variables were mean-centered and scaled to unit variance within each training fold to prevent information leakage, whereas binary and categorical predictors retained their original coding."
    : "Continuous variables were mean-centered and scaled to unit variance within each training fold to prevent information leakage.");
  return steps.join(" ");
}

function reportTargetSentence(cfg, ex, mc) {
  if (cfg.task === "survival") {
    return `The endpoint combined follow-up time (in ${cfg.timeUnit || "days"}) and event status.`;
  }
  if (cfg.task === "multiclass") {
    const classes = (cfg.classOrder?.length ? cfg.classOrder : (mc ? mc.classes : multiclassClasses(ex)).map((c) => c.name));
    return `The endpoint was a multiclass outcome with classes analyzed in the configured order: ${classes.join(", ")}.`;
  }
  return `The endpoint was a binary outcome distinguishing ${cfg.pos} from ${cfg.neg}.`;
}

// Methods sentence describing the predictor set(s).
function reportFeatureSentence(cfg) {
  if (cfg.mode === "compare_sets") {
    const a = cfg.setALabel || "the first set";
    const b = cfg.setBLabel || "the second set";
    return `The feature-set comparison contrasted ${a} with ${b} across the same outer-validation folds and repeat seeds to allow paired evaluation.`;
  }
  const selected = cfg.selectedFeatures || [];
  const n = selected.length;
  const preset = FEATURE_MODES[cfg.featureMode] || cfg.featureMode;
  const isAllPreset = cfg.featureMode === "all" && n === FEATURES_ALL.length;
  const isCustomSubset = cfg.featureMode === "all" && !isAllPreset;
  if (isCustomSubset) {
    return "Modeling was performed using the prespecified custom predictor set.";
  }
  return `Modeling was performed using the prespecified ${preset} predictor set.`;
}

// Methods sentence describing the model or models used.
function reportModelSentence(cfg) {
  const selected = cfg.models || [];
  if (cfg.mode === "single" || selected.length <= 1) {
    const mid = selected[0];
    const specific = {
      RF: "A Random Forest (RF), an ensemble of decision trees, was used as the prediction model.",
      SVM: "A Support Vector Machine (SVM) with a linear kernel was used to separate the outcome groups.",
      PLSDA: "A Partial Least Squares Discriminant Analysis (PLS-DA) model was used to classify samples using components that summarize the predictors.",
      LOGIT: "A Logistic Regression model was used to estimate the probability of the outcome from the predictors.",
      ENET: "An Elastic Net penalized logistic regression model was used to estimate outcome probabilities while retaining informative predictors.",
      XGB: "An XGBoost classifier, a gradient-boosted tree model, was used as the prediction model.",
      LGBM: "A LightGBM classifier, a gradient-boosted tree model, was used as the prediction model.",
      CATB: "A CatBoost gradient-boosting classifier, built on symmetric (oblivious) decision trees, was used as the prediction model.",
      MLP: "A Neural Network (NN) was used to learn nonlinear patterns linking the predictors to the outcome.",
      COXPH: "A ridge-penalized (L2) Cox proportional hazards (Ridge Cox) model was used to estimate the event hazard from the predictors. The L2 penalty shrank coefficients toward zero to stabilize estimation.",
      COXNET: "An Elastic-Net Cox (Coxnet) model was used to estimate the event hazard while retaining informative predictors.",
      RSF: "A Random Survival Forest (RSF), an ensemble of survival trees, was used for time-to-event prediction.",
      GBS: "A component-wise gradient-boosted Cox model, in which each boosting step updates the coefficient of a single predictor, was used for time-to-event prediction.",
    };
    return specific[mid] || `${reportModelName(mid)} was used as the prediction model.`;
  }
  const n = selected.length;
  return `${countWord(n).replace(/^\w/, (c) => c.toUpperCase())} ML models were examined: ${reportModelList(selected)}.`;
}

// LIME runs for classification only, so a LIME setting left on after switching to survival does not count.
const limeOn = (cfg) => !!cfg.lime && cfg.task !== "survival";

// Methods sentence describing SHAP and/or LIME.
function reportExplanationSentence(cfg) {
  const lime = limeOn(cfg);
  if (cfg.shap && lime) {
    return "Model explainability was assessed using SHapley Additive exPlanations (SHAP) to quantify global and per-observation predictor contributions and Local Interpretable Model-agnostic Explanations (LIME) to generate local surrogate explanations of held-out predictions.";
  }
  if (cfg.shap) {
    return "Model explainability was assessed using SHapley Additive exPlanations (SHAP) to quantify global and per-observation predictor contributions.";
  }
  if (lime) {
    return "Model explainability was assessed using Local Interpretable Model-agnostic Explanations (LIME) to generate local surrogate explanations of held-out predictions.";
  }
  return "";
}

function reportConsensusSentence(cutoff, cfg, nModels = 2) {
  const c = cutoff || {};
  const cutText = c.mode === "n"
    ? `the top ${c.n || DEFAULT_IMPORTANCE_TOP_PCT} features ranked by importance`
    : `the top ${c.pct ?? DEFAULT_IMPORTANCE_TOP_PCT}% of features ranked by importance`;
  const minVotes = consensusVoteThreshold(cfg, nModels);
  return `Biomarker candidates were identified using a voting strategy. Variable importance was computed for each model, and ${cutText} were retained. A predictor was considered a consensus biomarker candidate if it was selected by at least ${minVotes} models, with cross-model overlap visualized using ${nModels > 4 ? "an UpSet plot across all model combinations" : "a Venn diagram and an UpSet plot"}.`;
}

function reportPerformanceSentence(cfg) {
  if (cfg.task === "survival") {
    return "Harrell's concordance index, the integrated inverse-probability-of-censoring-weighted Brier score, Uno's time-dependent ROC AUC (summarized as its mean weighted by the Kaplan-Meier event distribution), and, for the Cox-type models, the calibration slope, with Kaplan-Meier analysis and the log-rank test used to characterize survival differences between model-derived risk groups.";
  }
  if (cfg.task === "multiclass") {
    return "macro-averaged ROC AUC, macro-averaged area under the precision-recall curve, balanced accuracy, macro-averaged F1 score, and class-specific diagnostic metrics.";
  }
  return "ROC AUC, area under the precision-recall curve, balanced accuracy, sensitivity, specificity, and F1 score, the threshold-based measures at a predicted probability of 0.5.";
}

// Methods sentence on how ROC curves were averaged across folds (classification only).
function reportRocPlottingSentence(cfg) {
  if (cfg.task === "survival") return "";
  return "ROC curves were interpolated onto a common grid of 100 evenly spaced false-positive-rate points before averaging, as each test fold produced a distinct set of decision thresholds.";
}

// Builds the labeled methods sentences (objective, model, validation, tuning, metrics, ...) for the report.
function reportMethodComponents(cfg, res, setCmp, ex, taskData = {}) {
  const { mc, sv, ntCmp, cutoff } = taskData;
  const nc = cfg.noncont || [];
  const mName = (m) => (MODELS.find((x) => x.id === m) || MODELS_SURV.find((x) => x.id === m) || {}).name || m;
  const targetDesc = cfg.task === "survival"
    ? "the time-to-event outcome"
    : cfg.task === "multiclass"
      ? `${(mc ? mc.classes : multiclassClasses(ex)).map((c) => c.name).join(", ")}`
      : `${cfg.pos} versus ${cfg.neg}`;
  const multipleModels = cfg.mode !== "single" || (cfg.models || []).length > 1;
  const evalAim = cfg.task === "survival"
    ? "rank patients by their risk of the event"
    : cfg.task === "multiclass"
      ? `assign each sample to one of the outcome classes (${targetDesc})`
      : `distinguish ${cfg.pos} from ${cfg.neg}`;
  const modelWord = multipleModels ? "the models" : "a model";
  const setA = cfg.setALabel || "the first set";
  const setB = cfg.setBLabel || "the second set";

  const objective = cfg.mode === "compare_models"
    ? `Machine learning (ML) was used to compare several algorithms on their ability to ${evalAim} and to identify consensus biomarkers with consistent importance across models.`
    : cfg.mode === "compare_sets"
      ? `Machine learning (ML) was used to compare two feature sets, ${setA} and ${setB}, on their ability to ${evalAim} and to identify the predictors that contributed most to performance within each set.`
      : `Machine learning (ML) was used to evaluate the ability of ${modelWord} to ${evalAim} and to identify candidate biomarkers that contributed most to model performance.`;
  const components = [];
  components.push(["Study objective", objective]);
  if (cfg.mode === "compare_sets") components.push(["Predictor set", reportFeatureSentence(cfg)]);
  const preprocessing = reportPreprocessingSentence(cfg, nc, ex);
  components.push(["Model specification", reportModelSentence(cfg)]);
  components.push(["Validation", reportValidationSentence(cfg)]);
  if (preprocessing) components.push(["Preprocessing", preprocessing]);
  components.push(["Hyperparameter selection", reportTuningSentence(cfg, mName)]);
  components.push(["Feature selection policy", "No feature selection or dimensionality reduction was applied before model training, as variable filtering could exclude informative predictors."]);
  const comparedModels = cfg.task === "survival" ? (sv?.models || []) : (res?.perModel || mc?.perModel || []);
  if (cfg.mode === "compare_models" && comparedModels.length > 1) {
    components.push(["Consensus definition", reportConsensusSentence(cutoff, cfg, comparedModels.length)]);
  }
  components.push(["Performance metrics", reportPerformanceSentence(cfg)]);
  const rocPlotting = reportRocPlottingSentence(cfg);
  if (rocPlotting) components.push(["ROC visualization", rocPlotting]);
  const explanation = reportExplanationSentence(cfg);
  if (explanation) components.push(["Model interpretation", explanation]);
  if (cfg.mode === "compare_models" && comparedModels.length > 1) {
    components.push(["Model comparison", "All candidate algorithms shared identical resampling partitions so that performance comparisons and cross-model consensus reflected the algorithms rather than the data splits."]);
  }
  if (cfg.mode === "compare_sets") {
    const cmp = ntCmp || setCmp;
    const primary = cmp?.metric || (cfg.task === "survival" ? "C-index" : cfg.task === "multiclass" ? "macro-AUC" : "AUC");
    components.push(["Statistical comparison", `Paired ${primary} differences between feature sets were summarized across resampling repetitions and evaluated with the Wilcoxon signed-rank test.`]);
  }
  if (cfg.mode === "panel") return panelMethodComponents(cfg, components, mName, evalAim);
  return components;
}

// Methods sentences of an optimal panel search: they replace the objective, validation, tuning and
// feature-selection sentences of the other modes.
function panelMethodComponents(cfg, components, mName, evalAim) {
  const p = getStoredResults()?.panel || {};
  const k = panelCv(cfg);
  const cv = k === "loocv" ? "leave-one-out cross-validation" : `stratified ${k}-fold cross-validation`;
  const nCand = (cfg.selectedFeatures || FEATURES_ALL).length;
  const metric = panelMetric(cfg.task);
  const metricFirst = {
    binary: "area under the receiver operating characteristic curve (AUC)",
    multiclass: "macro-averaged area under the receiver operating characteristic curve (macro-AUC)",
    survival: "concordance index (C-index)",
  }[cfg.task] || metric;
  const dP = Math.round(panelHold(cfg) * 100);
  const shownK = panelShownK(p, cfg.__view?.panelSel);
  const sel = (p.panels || []).find((d) => d.k === shownK);
  const genes = (sel?.genes || p.knee || []);
  const list = joinHuman(genes);
  const short = mName(cfg.models[0]).replace(/^.*\((.+)\)$/, "$1");
  const over = {
    "Study objective": `Machine learning (ML) was used to identify the smallest panel of predictors among ${nCand} candidates that could ${evalAim} almost as well as the full candidate set.`,
    Validation: `The samples were split once into a stratified discovery set (${dP}%) and a held-out test set (${100 - dP}%). Each candidate panel was scored by its mean ${metricFirst} over ${cv} within the discovery set.`,
    Preprocessing: (c) => c.replace(/variables were mean-centered and scaled to unit variance within each training fold/, "predictors were mean-centered and scaled to unit variance using statistics from the training data only"),
    "Hyperparameter selection": `Every panel was scored with the same ${short} model and preset hyperparameters so that differences in performance reflected the panels rather than the model.`,
    "Feature selection policy": `Panels were searched with NSGA2-CHS, a multi-objective genetic algorithm that maximizes the cross-validated ${metric} while minimizing the number of predictors. ${shownK === p.knee_k
      ? `The selected panel consisted of ${list} and was chosen at the knee point of the resulting Pareto front, where adding predictors no longer improved the ${metric}.`
      : `The selected panel from the resulting Pareto front consisted of ${list}.`}${cfg.panelFromConsensus ? " Candidate predictors were drawn from the consensus features of an earlier analysis of the same samples, which further inflated the observed scores." : ""}`,
  };
  return components.map(([label, text]) => [label, typeof over[label] === "function" ? over[label](text) : over[label] ?? text]);
}

function methodComponentMap(components) {
  return Object.fromEntries(components.map(([label, sentence]) => [label, sentence]));
}

// Tidies generated text: collapses spaces, removes repeated words and doubled full stops.
function smoothProse(text) {
  return String(text)
    .replace(/\s+/g, " ")
    .replace(/\s+([.,:;])/g, "$1")
    .replace(/\b([A-Za-z]+)\s+\1\b/g, "$1")
    .replace(/\.\s*\./g, ".")
    .trim();
}

// Assembles the methods sentences into paragraphs (objective, setup, development, evaluation, biomarkers).
function reportMethodsParagraphs(cfg, res, setCmp, ex, taskData = {}) {
  const c = methodComponentMap(reportMethodComponents(cfg, res, setCmp, ex, taskData));
  const opening = c["Study objective"] || "";

  const comparisonSetup = c["Predictor set"] || c["Model comparison"] || "";

  const tuning = c["Hyperparameter selection"] || "";
  const tuningOwn = /^Hyperparameters were optimized separately/.test(tuning);
  const development = [
    c["Model specification"],
    c.Validation,
    c.Preprocessing,

    tuningOwn ? "" : tuning,
    c["Feature selection policy"],
  ].filter(Boolean).join(" ");

  const aucIntroduced = /\((?:ROC AUC|AUC|macro-AUC)\)/.test(`${development} ${tuningOwn ? tuning : ""}`);
  const primaryMetrics = cfg.task === "survival"
    ? "the concordance index and integrated Brier score"
    : cfg.task === "multiclass"
      ? (aucIntroduced ? "the macro-averaged ROC AUC and balanced accuracy" : "the macro-averaged area under the receiver operating characteristic curve (ROC AUC) and balanced accuracy")
      : (aucIntroduced ? "the ROC AUC and area under the precision-recall curve (AUPRC)" : "the area under the receiver operating characteristic curve (ROC AUC) and area under the precision-recall curve (AUPRC)");

  const panelEval = cfg.mode === "panel"
    ? `The selected panel and all candidates were then fitted on the discovery set and evaluated once on the held-out test set using ${primaryMetrics} as the primary metrics.`
    : null;
  const evaluation = [
    panelEval || `Performance was assessed on the held-out test folds${reportAnyTuned(cfg) ? " of the outer loop" : ""} and reported as the mean ± standard deviation (SD) of ${primaryMetrics} across folds.`,
    c["ROC visualization"],
    c["Statistical comparison"],
    c["Consensus definition"] ? "" : c["Model interpretation"],
  ].filter(Boolean).join(" ");
  const biomarkers = c["Consensus definition"] ? [c["Consensus definition"], c["Model interpretation"]].filter(Boolean).join(" ") : "";
  return [opening, comparisonSetup, development, tuningOwn ? tuning : "", evaluation, biomarkers].filter(Boolean).map(smoothProse);
}

// ---- Journal guidance ----

// General manuscript conventions (length, abstract, figures, statistics style) used by the report guide.
function reportJournalProfile(journalGuide) {
  return {
    name: "General biomedical journal",
    positioning: "This section follows a general IMRaD structure (Introduction, Methods, Results, and Discussion) based on the International Committee of Medical Journal Editors (ICMJE) Recommendations, incorporating the prediction-model items of TRIPOD+AI. It is not specific to one journal, so adapt it to the instructions for authors of your target journal.",
    articleLimit: "Follow the target journal. A typical original research article is about 3000 to 4000 words with 4 to 6 display items.",
    abstract: "Structured abstract (Background or Objective, Methods, Results, Conclusions) of about 250 to 300 words.",
    numbers: "Report estimates with 95% confidence intervals. Give P values to 2 or 3 decimals with a leading zero (for example, P = 0.03, and report very small values as P < 0.001).",
    results: "Report the primary model result before exploratory comparisons. Keep model interpretation separate from causal interpretation.",
    figures: "Use the main figures for the primary validation displays. Move sensitivity, attribution, and extended diagnostics to supplementary material when space is limited.",
    supplement: "Use the supplement for the analysis settings, tuning details, secondary plots, and technical audit material.",
    refs: "Vancouver style, numbered in citation order, unless the target journal specifies otherwise.",
    guideline: "Report against TRIPOD+AI, the 27-item checklist for prediction models that use regression or machine learning, plus the TRIPOD+AI for Abstracts checklist.",
    checklistTitle: "Generic submission check",
  };
}

// Section-by-section general manuscript template: [section, what to write, source].
function reportJournalTemplateRows(journalGuide) {
  return [
    ["Title page", "Write a descriptive predictive-model title naming the condition, data type, and intended use.", "Author provided"],
    ["Abstract", "Background or objective. Methods. Results. Conclusions. Add the primary endpoint, validation design, best model, and author-written headline result.", "Methods narrative, exported plots, and author-written Results"],
    ["Keywords", "Use 3 to 6 indexing terms, including the disease area, omics domain, prediction, validation, and machine learning when appropriate.", "Author provided"],
    ["Introduction", "Describe the clinical or biological problem, the unmet diagnostic or prognostic need, and why a predictive model is useful.", "Author provided"],
    ["Methods", "Report the design, dataset, outcome, predictors, preprocessing, model development, validation, metrics, and software at a readable level.", "Methods narrative, Guardrails and caveats, Analysis settings"],
    ["Results", "Begin with sample and endpoint description, then report primary performance, model comparison, feature-set comparison, and selected plots.", "Results section and exported plots"],
    ["Discussion", "Interpret the principal finding, compare with prior evidence, state limitations, and describe external validation or translational next steps.", "Author provided with report results"],
    ["Declarations", "Add ethics, consent if applicable, data availability, code availability, funding, conflicts, and author contributions.", "Author provided"],
    ["References", "Format references according to the final journal target.", "Reference list and author additions"],
  ];
}

// Submission-readiness checklist rows for a journal.
function reportJournalChecklistRows(journalGuide) {
  const profile = reportJournalProfile(journalGuide);
  return [
    ["Manuscript-readiness", "The Methods narrative has been copied into the correct manuscript section, and the Results section has been written by the author from the exported plots and tables.", "Author"],
    ["Dataset context", "Study design, sample source, inclusion criteria, exclusion criteria, and endpoint definition have been added from the study record.", "Author"],
    ["Result consistency", "Numbers in the abstract, Results text, tables, figures, and supplement match the exported report.", "Author"],
    ["Figure placement", profile.figures, "Author"],
    ["Supplement placement", profile.supplement, "Author"],
    ["Reporting guideline", "Use the TRIPOD+AI checklist map in this report to check the reporting items. Journal template text does not replace guideline review.", "Author"],
    ["Final formatting", profile.refs, "Author"],
  ];
}

// Manuscript sections for a journal, with the generated methods text inserted into the Methods section.
function reportJournalDraftSections(journalGuide) {
  return reportJournalTemplateRows(journalGuide).map(([section, template]) => {
    let body = template;
    if (/method/i.test(section)) {

      body += "\n\nUse the Methods narrative in section 3.1 of this report.";
    }
    return [section, body];
  });
}

// Table mapping report content to the manuscript sections where it belongs.
function reportJournalAssemblyRows(cfg, journalGuide = "generic") {
  const profile = reportJournalProfile(journalGuide);
  const performanceLabel = cfg.task === "survival"
    ? "C-index, integrated Brier score, time-dependent AUC, and risk-group plots"
    : cfg.task === "multiclass"
      ? "macro-averaged discrimination, class-specific diagnostics, and confusion matrix"
      : "ROC AUC, AUPRC, balanced accuracy, sensitivity, specificity, and discrimination curves";
  const modelLabel = cfg.mode === "single"
    ? "single model"
    : cfg.mode === "compare_models"
      ? "algorithm comparison"
      : cfg.mode === "panel"
        ? "optimal panel search"
        : "predictor-set comparison";
  const interpretationLabel = cfg.shap && limeOn(cfg)
    ? "SHAP and LIME explanations"
    : cfg.shap
      ? "SHAP explanations"
      : limeOn(cfg)
        ? "LIME explanations"
        : "not used";
  return [
    ["Abstract or Summary", "Study objective, model-development design, validation approach, principal performance result, and conclusion.", profile.abstract, "Replace generic study wording with the actual disease, cohort, omics platform, sample size, and intended-use statement."],
    ["Main Methods", "Prediction objective, endpoint definition, predictor handling, model-development procedure, validation design, hyperparameter-selection criterion, and performance measures.", "Start from the Methods narrative. Keep it readable and explain why the validation design matters.", "Move exact search budgets, software arguments, selected hyperparameters, seeds, and package details to tables or supplement."],
    ["Main Results", `Observed performance for the ${modelLabel}, including ${performanceLabel}.`, profile.results, "Write this section manually from the exported plots, CSV tables, and study-specific statistical interpretation."],
    ["Main Figures", "Default report plots exported from the report section.", profile.figures, "Select only figures that support the primary claim. Give each figure a result-oriented title and a complete legend."],
    ["Supplementary Methods", "Technical configuration, software stack, validation settings, tuned parameter record, and explanation settings.", profile.supplement, "This is where the Analysis settings and Software and implementation sections belong. Keep the main Methods focused on what was done and why."],
    ["Supplementary Results", `Per-model tables, per-class or per-time-point diagnostics, feature importance, and ${interpretationLabel}.`, "Use supplementary results for extended diagnostics and interpretation aids.", "Frame model-attribution outputs as explanations of predictions, not as causal evidence."],
    ["Declarations and References", "Data availability, code availability, ethics, funding, competing interests, and references.", profile.refs, "Add study governance details from the protocol or manuscript record. The app cannot infer these items from the dataset."],
  ];
}

// ---- Reproducibility report ----

// Mean and SD of a statistic as two table cells (blank when missing).
function meanSd(st) {
  return [st?.mean ?? "", st?.sd ?? ""];
}

// Perturbation samples per LIME explanation (num_samples in the pipeline's explain_instance call).
const LIME_SAMPLES = 5000;

// How survival feature importance is computed, as cited in the report.
const SURV_IMPORTANCE_LIB = {
  COXPH: "absolute coefficient on z-scored predictors", COXNET: "absolute coefficient on z-scored predictors",
  GBS: "absolute coefficient on z-scored predictors",
  RSF: "permutation importance: mean drop in Harrell C-index on the test part when the predictor is shuffled (5 repeats)",
};

// Name of the task's primary metric, which also picks the representative seed.
const primaryMetricName = (cfg) => (cfg.task === "survival" ? "C-index" : cfg.task === "multiclass" ? "macro AUC" : "AUC");

// How the representative seed is chosen (summarize_runs, _representative in the pipeline).
const repRuleText = (cfg) => `the representative seed is the one whose ${primaryMetricName(cfg)} is closest to each model's mean across seeds: the smallest sum of squared z-scores over the models${cfg.mode === "compare_sets" ? " and feature sets" : ""}`;

// Metrics of the performance summary per task: [key in the per-split and per-seed results, label].
const PERF_METRICS = {
  binary: [["auc", "AUC"], ["auprc", "AUPRC"], ["bal", "Balanced accuracy"], ["sen", "Sensitivity"], ["spe", "Specificity"], ["f1", "F1"]],
  multiclass: [["macroAuc", "Macro AUC"], ["macroAuprc", "Macro AUPRC"], ["balAcc", "Balanced accuracy"], ["macroF1", "Macro F1"]],
  survival: [["cIndex", "C-index"], ["ibs", "Integrated Brier score"], ["iAuc", "Integrated AUC"]],
};

// Stored result buckets for the report: [label, bucket] for the main run, or for sets A and B.
function reportBuckets(cfg) {
  const R = getStoredResults();
  if (!R) return [];
  if (R.mode === "compare_sets") return [[cfg.setALabel || "Set A", R.sets?.A], [cfg.setBLabel || "Set B", R.sets?.B]].filter(([, b]) => b);
  return R.main ? [["", R.main]] : [];
}

// Mean ± SD (sample SD) of the finite values, as the pipeline's _nanmean and _sd; NA when none.
function meanSdText(vals, digits = 3) {
  const f = vals.filter((v) => v != null && v !== "").map(Number).filter(Number.isFinite);
  if (!f.length) return "NA";
  const m = f.reduce((a, b) => a + b, 0) / f.length;
  const sd = f.length > 1 ? Math.sqrt(f.reduce((a, b) => a + (b - m) ** 2, 0) / (f.length - 1)) : 0;
  return `${m.toFixed(digits)} ± ${sd.toFixed(digits)}`;
}

// Best model per result bucket by the task's headline metric, as [label, "model: mean ± SD"] rows for the summary.
function reportBestRows(cfg, mName) {
  const [key, label] = (PERF_METRICS[cfg.task] || [])[0] || [];
  if (!key) return [];
  return reportBuckets(cfg).map(([setLabel, b]) => {
    const vals = (m) => (m.seeds.length > 1 ? m.seeds.map((sd) => sd[key])
      : ((m.seeds[Math.min(b.rep ?? 0, m.seeds.length - 1)] || {}).per_fold || []).map((d) => d[key]));
    const mean = (v) => { const f = v.map(Number).filter(Number.isFinite); return f.length ? f.reduce((a, c) => a + c, 0) / f.length : -Infinity; };
    const best = [...b.models].sort((x, y) => mean(vals(y)) - mean(vals(x)))[0];
    return best ? [`Best ${label}${setLabel ? ` (${setLabel})` : ""}`, `${mName(best.id)}: ${meanSdText(vals(best))}`] : null;
  }).filter(Boolean);
}

// Analysis settings as [group, setting, value] rows, with the group named on its first row only.
function reportSettingsRows(cfg, ex, { mName, missingLabel, modeName, tuned, method, panel }) {
  const rows = [];
  let last = null;
  const add = (group, k, v) => { rows.push([group === last ? "" : `**${group}**`, k, v]); last = group; };
  const nc = cfg.noncont || [];
  add("Preprocessing", "Quality control reviewed", "PCA, per-sample distribution, and boxplot");
  add("Preprocessing", "Missing values", missingLabel);
  add("Preprocessing", "Scaling", `z-scores from each training part${nc.length ? `, except ${nc.join(", ")}` : ""} (not applied for random forest, XGBoost, LightGBM, CatBoost, or random survival forest)`);
  if (cfg.mode === "compare_sets") {
    add("Features", "Set A", `${cfg.setALabel} (${(cfg.setA || []).length} predictors)`);
    add("Features", "Set B", `${cfg.setBLabel} (${(cfg.setB || []).length} predictors)`);
  } else {
    const nSel = (cfg.selectedFeatures || []).length;
    const all = cfg.featureMode === "all" && nSel === FEATURES_ALL.length;
    const custom = cfg.featureMode === "all" && !all;
    add("Features", "Selection", all ? "all features" : custom ? "custom subset" : `${cfg.featureMode} preset`);
    add("Features", "Number of predictors", nSel);
    if (custom) add("Features", "Predictors", (cfg.selectedFeatures || []).join(", "));
  }
  add("Models and tuning", "Analysis type", modeName);
  add("Models and tuning", cfg.models.length > 1 ? "Models" : "Model", cfg.models.map(mName).join(", "));
  if (panel) {
    const st = panelSearchSettings(cfg), P = getStoredResults()?.panel || {};
    add("Models and tuning", "Hyperparameter search", "none (the estimator's preset settings)");
    add("Validation", "Held-out test set", `${Math.round(panelHold(cfg) * 100)}% discovery / ${100 - Math.round(panelHold(cfg) * 100)}% held-out, stratified${P.n_disc ? ` (${P.n_disc} / ${P.n_test} samples)` : ""}`);
    add("Validation", "Panel scoring CV", `${panelCvText(P)} on the discovery samples`);
    add("Validation", "Random seed", String(panelSeed(cfg)));
    add("Panel search", "Algorithm", "NSGA2-CHS");
    add("Panel search", "Population × generations", `${st.N} × ${st.G} (${PANEL_PRESETS[st.preset]?.label || "custom"})`);
    add("Panel search", "Crossover probability · mutation frequency", `${st.pc} · ${st.f}`);
    add("Panel search", "Early stopping", st.early ? "after 5 generations without hypervolume gain" : "off");
    add("Panel search", "Maximum panel size", st.kmaxMode === "max" ? String(st.kmax) : "all candidates");
    if (P.init) add("Panel search", "Starting weights", P.init);
    const rp = panelReported(cfg);
    add("Panel search", "Knee point of the Pareto front", P.knee ? `${P.knee.length} features (${P.knee.join(", ")})` : "NA");
    add("Panel search", "Selected panel", rp.knee ? "the knee point" : `${rp.genes.length} features (${rp.genes.join(", ")}), chosen from the Pareto front`);
    if (P.fits) add("Panel search", "Panels scored · model fits", `${Number(P.unique).toLocaleString("en-US")} · ${Number(P.fits).toLocaleString("en-US")}`);
  }
  if (!panel) add("Models and tuning", "Hyperparameter search", tuned ? `${method}, ${cfg.tuneBudget} parameter sets, ${cfg.tuneSpace} search space` : "none (fixed settings)");
  if (tuned && !panel) {
    const params = cfg.task === "survival" ? TUNE_PARAMS_SURV : TUNE_PARAMS;
    cfg.models.forEach((mid) => {
      const tunable = (params[mid] || []).filter((p) => !p.startsWith("("));
      const sel = (cfg.tuneParams?.[mid] ?? tunable).filter((p) => tunable.includes(p));
      add("Models and tuning", `Tuned parameters (${mName(mid)})`, sel.length ? sel.join(", ") : (tunable.length ? "none selected" : "no tunable hyperparameters"));
    });
  }
  const nRuns = Number(cfg.nRepeats) || 1;
  if (!panel) add("Validation", "Outer splits", `${cfg.kouter} (${Math.round(cfg.split * 100)}% training, ${100 - Math.round(cfg.split * 100)}% test)`);
  if (!panel) add("Validation", "Inner cross-validation", cfg.kinner === "loocv" ? "leave-one-out" : cfg.kinner === "none" ? "none (no tuning)" : `${cfg.kinner}-fold`);
  if (!panel) add("Validation", "Runs", `${nRuns} (seed${nRuns > 1 ? "s" : ""} ${Array.from({ length: nRuns }, (_, i) => i + 1).join(", ")})${nRuns > 1 ? `. ${repRuleText(cfg).replace(/^./, (c) => c.toUpperCase())}` : ""}`);
  if (cfg.task === "binary") add("Decision rule", "Threshold", `predicted probability of ${cfg.pos} above 0.5`);
  if (cfg.task === "multiclass") add("Decision rule", "Predicted class", "the class with the highest predicted probability");
  add("Explanations", "SHAP", cfg.shap ? "enabled" : "disabled");
  add("Explanations", "LIME", limeOn(cfg) ? "enabled" : cfg.lime ? "not available for survival models" : "disabled");
  if (cfg.shap || limeOn(cfg)) add("Explanations", "Features explained", cfg.explainAll !== false ? "all selected features" : `top ${cfg.topK || 12} features ranked by importance`);
  if (limeOn(cfg)) {
    const nExplained = cfg.explainAll !== false ? (cfg.selectedFeatures || FEATURES_ALL).length : (cfg.topK || 12);
    add("Explanations", "LIME perturbation samples", `${LIME_SAMPLES.toLocaleString("en-US")} per explanation`);
    add("Explanations", "LIME conditions per explanation", `up to ${nExplained}, figures show the top ${explainN(cfg, nExplained)}`);
    add("Explanations", "LIME cases explained", cfg.task === "multiclass"
      ? "per model, the most confident correct sample of each class and the most ambiguous sample (first test part)"
      : `3 per model: the most confident ${cfg.pos}, the most confident ${cfg.neg}, and the most ambiguous sample (first test part)`);
  }
  const d = cfg.topK || 12, parts = [`importance top ${viewN(cfg, cfg.mode === "compare_sets" ? "setImp" : "imp", d)}`];
  if (cfg.shap || limeOn(cfg)) parts.push(`${cfg.shap && limeOn(cfg) ? "SHAP and LIME" : cfg.shap ? "SHAP" : "LIME"} top ${explainN(cfg, Infinity)}`);
  if (cfg.task === "survival") parts.push(`hazard ratios top ${viewN(cfg, "hr", d)}`);
  add("Explanations", "Displayed top predictors (figures)", parts.join(", "));
  return rows;
}

// Original publications, with links, for the methods a configuration uses.
const REF = {
  cattelani: "Cattelani L, Fortino V. Improved NSGA-II algorithms for multi-objective biomarker discovery. *Bioinformatics.* 2022;38(Suppl 2):ii20–ii26. [doi:10.1093/bioinformatics/btac463](https://doi.org/10.1093/bioinformatics/btac463)",
  kneedle: "Satopää V, Albrecht J, Irwin D, Raghavan B. Finding a \"kneedle\" in a haystack: detecting knee points in system behavior. *31st International Conference on Distributed Computing Systems Workshops.* 2011:166–171. [doi:10.1109/ICDCSW.2011.20](https://doi.org/10.1109/ICDCSW.2011.20)",
  breiman: "Breiman L. Random forests. *Mach Learn.* 2001;45:5–32. [doi:10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324)",
  geurts: "Geurts P, Ernst D, Wehenkel L. Extremely randomized trees. *Mach Learn.* 2006;63:3–42. [doi:10.1007/s10994-006-6226-1](https://doi.org/10.1007/s10994-006-6226-1)",
  cortes: "Cortes C, Vapnik V. Support-vector networks. *Mach Learn.* 1995;20:273–297. [doi:10.1007/BF00994018](https://doi.org/10.1007/BF00994018)",
  barker: "Barker M, Rayens W. Partial least squares for discrimination. *J Chemom.* 2003;17:166–173. [doi:10.1002/cem.785](https://doi.org/10.1002/cem.785)",
  cox58: "Cox DR. The regression analysis of binary sequences. *J R Stat Soc B.* 1958;20:215–242. [JSTOR 2983890](https://www.jstor.org/stable/2983890)",
  zou: "Zou H, Hastie T. Regularization and variable selection via the elastic net. *J R Stat Soc B.* 2005;67:301–320. [doi:10.1111/j.1467-9868.2005.00503.x](https://doi.org/10.1111/j.1467-9868.2005.00503.x)",
  glmnet: "Friedman J, Hastie T, Tibshirani R. Regularization paths for generalized linear models via coordinate descent. *J Stat Softw.* 2010;33(1):1–22. [doi:10.18637/jss.v033.i01](https://doi.org/10.18637/jss.v033.i01)",
  rumelhart: "Rumelhart DE, Hinton GE, Williams RJ. Learning representations by back-propagating errors. *Nature.* 1986;323:533–536. [doi:10.1038/323533a0](https://doi.org/10.1038/323533a0)",
  xgboost: "Chen T, Guestrin C. XGBoost: a scalable tree boosting system. *Proc KDD.* 2016:785–794. [doi:10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785)",
  lightgbm: "Ke G, Meng Q, Finley T, et al. LightGBM: a highly efficient gradient boosting decision tree. *Adv Neural Inf Process Syst.* 2017;30:3146–3154. [NeurIPS proceedings](https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html)",
  catboost: "Prokhorenkova L, Gusev G, Vorobev A, Dorogush AV, Gulin A. CatBoost: unbiased boosting with categorical features. *Adv Neural Inf Process Syst.* 2018;31:6638–6648. [NeurIPS proceedings](https://proceedings.neurips.cc/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html)",
  cox72: "Cox DR. Regression models and life-tables. *J R Stat Soc B.* 1972;34:187–220. [doi:10.1111/j.2517-6161.1972.tb00899.x](https://doi.org/10.1111/j.2517-6161.1972.tb00899.x)",
  verweij: "Verweij PJM, van Houwelingen HC. Penalized likelihood in Cox regression. *Stat Med.* 1994;13:2427–2436. [doi:10.1002/sim.4780132307](https://doi.org/10.1002/sim.4780132307)",
  coxnet: "Simon N, Friedman J, Hastie T, Tibshirani R. Regularization paths for Cox's proportional hazards model via coordinate descent. *J Stat Softw.* 2011;39(5):1–13. [doi:10.18637/jss.v039.i05](https://doi.org/10.18637/jss.v039.i05)",
  buhlmann: "Bühlmann P, Hothorn T. Boosting algorithms: regularization, prediction and model fitting. *Stat Sci.* 2007;22:477–505. [doi:10.1214/07-STS242](https://doi.org/10.1214/07-STS242)",
  rsf: "Ishwaran H, Kogalur UB, Blackstone EH, Lauer MS. Random survival forests. *Ann Appl Stat.* 2008;2:841–860. [doi:10.1214/08-AOAS169](https://doi.org/10.1214/08-AOAS169)",
  optuna: "Akiba T, Sano S, Yanase T, Ohta T, Koyama M. Optuna: a next-generation hyperparameter optimization framework. *Proc KDD.* 2019:2623–2631. [doi:10.1145/3292500.3330701](https://doi.org/10.1145/3292500.3330701)",
  tpe: "Bergstra J, Bardenet R, Bengio Y, Kégl B. Algorithms for hyper-parameter optimization. *Adv Neural Inf Process Syst.* 2011;24:2546–2554. [NeurIPS proceedings](https://proceedings.neurips.cc/paper/2011/hash/86e8f7ab32cfd12577bc2619bc635690-Abstract.html)",
  random: "Bergstra J, Bengio Y. Random search for hyper-parameter optimization. *J Mach Learn Res.* 2012;13:281–305. [JMLR](https://jmlr.org/papers/v13/bergstra12a.html)",
  varma: "Varma S, Simon R. Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics.* 2006;7:91. [doi:10.1186/1471-2105-7-91](https://doi.org/10.1186/1471-2105-7-91)",
  shap: "Lundberg SM, Lee SI. A unified approach to interpreting model predictions. *Adv Neural Inf Process Syst.* 2017;30:4765–4774. [NeurIPS proceedings](https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html)",
  treeshap: "Lundberg SM, Erion G, Chen H, et al. From local explanations to global understanding with explainable AI for trees. *Nat Mach Intell.* 2020;2:56–67. [doi:10.1038/s42256-019-0138-9](https://doi.org/10.1038/s42256-019-0138-9)",
  survshap: "Krzyziński M, Spytek M, Baniecki H, Biecek P. SurvSHAP(t): time-dependent explanations of machine learning survival models. *Knowl Based Syst.* 2023;262:110234. [doi:10.1016/j.knosys.2022.110234](https://doi.org/10.1016/j.knosys.2022.110234)",
  lime: "Ribeiro MT, Singh S, Guestrin C. \"Why should I trust you?\": explaining the predictions of any classifier. *Proc KDD.* 2016:1135–1144. [doi:10.1145/2939672.2939778](https://doi.org/10.1145/2939672.2939778)",
  guyon: "Guyon I, Weston J, Barnhill S, Vapnik V. Gene selection for cancer classification using support vector machines. *Mach Learn.* 2002;46:389–422. [doi:10.1023/A:1012487302797](https://doi.org/10.1023/A:1012487302797)",
  vip: "Wold S, Sjöström M, Eriksson L. PLS-regression: a basic tool of chemometrics. *Chemometr Intell Lab Syst.* 2001;58:109–130. [doi:10.1016/S0169-7439(01)00155-1](https://doi.org/10.1016/S0169-7439%2801%2900155-1)",
  km: "Kaplan EL, Meier P. Nonparametric estimation from incomplete observations. *J Am Stat Assoc.* 1958;53:457–481. [doi:10.1080/01621459.1958.10501452](https://doi.org/10.1080/01621459.1958.10501452)",
  harrell: "Harrell FE Jr, Califf RM, Pryor DB, Lee KL, Rosati RA. Evaluating the yield of medical tests. *JAMA.* 1982;247:2543–2546. [doi:10.1001/jama.1982.03320430047030](https://doi.org/10.1001/jama.1982.03320430047030)",
  uno: "Uno H, Cai T, Tian L, Wei LJ. Evaluating prediction rules for t-year survivors with censored regression models. *J Am Stat Assoc.* 2007;102:527–537. [doi:10.1198/016214507000000149](https://doi.org/10.1198/016214507000000149)",
  graf: "Graf E, Schmoor C, Sauerbrei W, Schumacher M. Assessment and comparison of prognostic classification schemes for survival data. *Stat Med.* 1999;18:2529–2545. [doi:10.1002/(SICI)1097-0258(19990915/30)18:17/18<2529::AID-SIM274>3.0.CO;2-5](https://doi.org/10.1002/%28SICI%291097-0258%2819990915/30%2918:17/18%3C2529::AID-SIM274%3E3.0.CO;2-5)",
  wilcoxon: "Wilcoxon F. Individual comparisons by ranking methods. *Biometrics Bull.* 1945;1:80–83. [doi:10.2307/3001968](https://doi.org/10.2307/3001968)",
  aucBands: "Tien NTN, et al. Multiomics and machine learning identify immunometabolic biomarkers for active tuberculosis diagnosis against nontuberculous mycobacteria and latent tuberculosis infection. *J Proteome Res.* 2025;24(8):3783–3797. [doi:10.1021/acs.jproteome.4c00989](https://doi.org/10.1021/acs.jproteome.4c00989)",
  icmje: "International Committee of Medical Journal Editors. Recommendations for the conduct, reporting, editing, and publication of scholarly work in medical journals. [icmje.org/recommendations](https://www.icmje.org/recommendations/)",
  tripod: "Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. *BMJ.* 2024;385:e078378. [doi:10.1136/bmj-2023-078378](https://doi.org/10.1136/bmj-2023-078378)",
};
// What each reference is cited for, shown before it.
const REF_FOR = {
  cattelani: "NSGA2-CHS panel search", kneedle: "Knee of the Pareto front",
  breiman: "Random forest", geurts: "Random forest with the extratrees split rule", cortes: "Support vector machine",
  barker: "PLS-DA", cox58: "Logistic regression", zou: "Elastic net", glmnet: "Elastic net solver (coordinate descent)",
  rumelhart: "Neural network (NN)", xgboost: "XGBoost", lightgbm: "LightGBM", catboost: "CatBoost",
  cox72: "Cox proportional hazards model", verweij: "Ridge-penalized Cox", coxnet: "Elastic-net Cox (Coxnet)",
  buhlmann: "Gradient-boosted Cox", rsf: "Random survival forest", optuna: "Bayesian hyperparameter search (Optuna)",
  tpe: "TPE sampler used by Optuna", random: "Random hyperparameter search", varma: "Nested cross-validation",
  shap: "SHAP", treeshap: "TreeSHAP for tree-based models", survshap: "SurvSHAP(t)", lime: "LIME",
  guyon: "SVM feature importance (SVM-RFE criterion)", vip: "PLS-DA feature importance (VIP)", km: "Kaplan-Meier curves",
  harrell: "C-index", uno: "Time-dependent AUC", graf: "Brier score with censoring weights", wilcoxon: "Paired Wilcoxon signed-rank test",
  aucBands: "AUC interpretation bands", icmje: "Manuscript structure (IMRaD)", tripod: "Reporting guideline (TRIPOD+AI)",
};
// Reference groups for a configuration: [title, lines] with only the methods it uses; core citations are starred.
function reportReferenceGroups(cfg) {
  const has = (m) => cfg.models.includes(m);
  const tuned = cfg.mode !== "panel" && cfg.kinner !== "none";
  const rfSplit = has("RF") && (cfg.tuneParams?.RF ?? TUNE_PARAMS.RF).includes("splitrule") && tuned;
  const line = (key, core) => `${core ? "★ " : ""}**${REF_FOR[key]}:** ${REF[key]}`;
  const pick = (list) => list.filter(([use]) => use).map(([, key, core]) => line(key, core));
  const trees = ["RF", "XGB", "LGBM", "CATB"].some(has);
  const algo = pick([
    [has("RF"), "breiman", true], [rfSplit, "geurts", true], [has("SVM"), "cortes", true], [has("PLSDA"), "barker", true],
    [has("LOGIT"), "cox58", true], [has("ENET"), "zou", true], [has("ENET"), "glmnet", false], [has("MLP"), "rumelhart", true],
    [has("XGB"), "xgboost", true], [has("LGBM"), "lightgbm", true], [has("CATB"), "catboost", true],
    [["COXPH", "COXNET", "GBS"].some(has), "cox72", true], [has("COXPH"), "verweij", true], [has("COXNET"), "coxnet", true],
    [has("GBS"), "buhlmann", true], [has("RSF"), "rsf", true],
  ]);
  const tuning = pick([
    [tuned && cfg.tuneMethod === "bayes", "optuna", true], [tuned && cfg.tuneMethod === "bayes", "tpe", false],
    [tuned && cfg.tuneMethod === "random", "random", false], [tuned, "varma", false],
  ]);
  const explain = pick([
    [cfg.shap, "shap", true], [cfg.shap && trees, "treeshap", false], [cfg.shap && cfg.task === "survival", "survshap", false],
    [limeOn(cfg), "lime", true], [has("SVM"), "guyon", false], [has("PLSDA"), "vip", false],
  ]);
  const surv = cfg.task === "survival";
  const metrics = pick([
    [surv, "km", false], [surv, "harrell", false], [surv, "uno", false], [surv, "graf", false],
    [!surv, "aucBands", false], [cfg.mode === "compare_sets", "wilcoxon", false],
  ]);
  const panelRefs = pick([[cfg.mode === "panel", "cattelani", true], [cfg.mode === "panel", "kneedle", false]]);
  return [["Algorithms", algo], ["Panel search", panelRefs], ["Hyperparameter tuning and validation", tuning], ["Explanations and feature importance", explain],
    [surv ? "Survival metrics and tests" : "Metrics and tests", metrics], ["Reporting", pick([[true, "icmje", false], [true, "tripod", false]])]].filter(([, l]) => l.length);
}

// ---- Report: optimal panel search ----
// Panel the report describes: the one shown in the results (selected in the Pareto front table and
// analyzed), else the knee. Returns { k, genes, model, knee } with model the held-out result entry.
function panelReported(cfg) {
  const R = getStoredResults(), P = R?.panel || {};
  const k = panelShownK(P, cfg.__view?.panelSel);
  const knee = k === P.knee_k;
  const genes = (P.panels || []).find((d) => d.k === k)?.genes || P.knee || [];
  return { k, genes, knee, model: knee ? R?.main?.models?.[0] : P.evals?.[k]?.models?.[0], all: R?.main?.models?.[1], P };
}
// Value of one metric of a model on the single held-out split, as text.
const panelVal = (m, key) => { const v = Number(((m?.seeds?.[0] || {}).per_fold || [])[0]?.[key]); return Number.isFinite(v) ? v.toFixed(3) : "NA"; };
// Summary rows of a panel search: the selected panel and its held-out score against all candidates.
function reportPanelSummaryRows(cfg) {
  const r = panelReported(cfg);
  const [key, label] = (PERF_METRICS[cfg.task] || [])[0] || [];
  const rows = [["Selected panel", `${r.genes.length} features (${r.genes.join(", ")})${r.knee ? ", knee point of the Pareto front" : ""}`]];
  if (key && r.model) rows.push([`Held-out ${label}`, `selected panel ${panelVal(r.model, key)}, all ${(r.P.candidates || []).length} candidates ${panelVal(r.all, key)}${r.P.n_test ? ` (${r.P.n_test} held-out samples)` : ""}`]);
  return rows;
}
// Guardrails of a panel search.
function reportPanelGuardrails(cfg) {
  const r = panelReported(cfg);
  return [
    r.knee
      ? "The held-out samples were used neither in the search nor in the choice of the selected panel, so its held-out scores estimate how it generalizes to new samples of the same population."
      : "The selected panel was chosen from the Pareto front after its held-out score had been seen, so its held-out results are not independent of the choice. Confirm it on an independent cohort.",
    "The cross-validated scores on the Pareto front come from the search on the discovery samples and are optimistic. The held-out score of each front panel is reported for reference only.",
    cfg.panelFromConsensus ? "The candidates were the consensus features of an earlier analysis of the same samples, so all scores are optimistic." : null,
    "A genetic algorithm explores many panels but does not guarantee the optimum. Another seed or more search effort may find a different panel.",
    "Confirm the selected panel on an independent cohort before drawing conclusions.",
  ].filter(Boolean);
}
// Results of a panel search: held-out metrics of the selected panel and all candidates, then the Pareto front table.
function reportPanelResults(cfg) {
  const r = panelReported(cfg), P = r.P;
  const metrics = PERF_METRICS[cfg.task] || [];
  const metric = panelMetric(cfg.task);
  const L = [];
  if (r.model) {
    L.push(`Held-out test set${P.n_test ? ` (${P.n_test} samples)` : ""}: each model was fitted on the ${P.n_disc ?? ""} discovery samples and tested once.`, "");
    L.push(`| Panel | ${metrics.map(([, t]) => t).join(" | ")} |`, `|---|${metrics.map(() => "---|").join("")}`);
    L.push(`| Selected panel (${r.genes.length} features) | ${metrics.map(([key]) => panelVal(r.model, key)).join(" | ")} |`);
    L.push(`| All ${(P.candidates || []).length} candidates (reference) | ${metrics.map(([key]) => panelVal(r.all, key)).join(" | ")} |`);
    L.push("");
  }
  if (P.panels?.length) {
    L.push(`**Pareto front**`, "", `The best panel of each size found by the search: mean ${metric} ± SD over ${panelCvText(P)} on the discovery samples (optimistic), and the held-out ${metric} (reported only).`, "");
    L.push(`| Size | Panel | CV ${metric} ± SD | Held-out ${metric} |`, `|---|---|---|---|`);
    P.panels.forEach((d) => {
      const tags = [d.k === P.knee_k && "knee point", d.k === r.k && "selected"].filter(Boolean).join(", ");
      L.push(`| ${d.k}${tags ? ` (${tags})` : ""} | ${d.genes.join(", ")} | ${d.q.toFixed(3)}${d.sd != null ? ` ± ${d.sd.toFixed(3)}` : ""} | ${d.test != null ? d.test.toFixed(3) : "NA"} |`);
    });
    L.push("");
  }
  return L;
}

// Models of the reported run, with their importance, SHAP and task-specific results (none for feature-set comparisons).
function reportModels(cfg, res, { mc, sv } = {}) {
  if (cfg.mode === "compare_sets") return [];
  return (cfg.task === "survival" ? sv?.models : cfg.task === "multiclass" ? mc?.perModel : res?.perModel) || [];
}
const r3 = (v) => (v == null || !Number.isFinite(+v) ? "NA" : (+v).toFixed(3));
const rP = (v) => (v == null || !Number.isFinite(+v) ? "NA" : +v < 0.001 ? "< 0.001" : (+v).toFixed(3));
const rPct = (v) => (v == null || !Number.isFinite(+v) ? "NA" : `${(+v * 100).toFixed(1)}%`);

// Result tables beyond the performance summary: consensus biomarkers, top features by importance and SHAP,
// risk groups and hazard ratios (survival), confusion counts and per-class metrics (classification).
function reportDetailTables(cfg, res, taskData = {}) {
  const models = reportModels(cfg, res, taskData);
  const L = [];
  if (!models.length) return L;
  const N = 10;
  const rankTable = (lists) => {
    const depth = Math.max(0, ...lists.map((l) => l.length));
    L.push(`| Rank | ${models.map((m) => m.name).join(" | ")} |`, `|---|${models.map(() => "---|").join("")}`);
    for (let i = 0; i < depth; i++) L.push(`| ${i + 1} | ${lists.map((l) => l[i] ?? "").join(" | ")} |`);
    L.push("");
  };
  if (cfg.mode === "compare_models" && models.length >= 2) {
    const n = viewN(cfg, "imp", defaultConsensusN(models));
    const { consensus, votes, threshold } = consensusOf(models, n, consensusVoteThreshold(cfg, models.length));
    L.push(`### Consensus biomarkers`, "", `Features in the top ${n} by importance of at least ${threshold} of the ${models.length} models.`, "");
    if (consensus.length) {
      L.push(`| Feature | Models agreeing (of ${models.length}) |`, `|---|---|`);
      consensus.forEach((f) => L.push(`| ${f} | ${votes.get(f)} |`));
    } else L.push("No feature met the agreement threshold.");
    L.push("");
  }
  L.push(`### Top features`, "", `The ${N} most important features of each model (rank 1 is the most important).`, "");
  rankTable(models.map((m) => (m.importance || []).slice(0, N).map((x) => x.name)));
  if (cfg.shap && models.some((m) => (m.shap || []).length)) {
    L.push(`The ${N} features with the largest mean |SHAP| of each model.`, "");
    rankTable(models.map((m) => (m.shap || []).slice(0, N).map((x) => x.name)));
  }
  if (cfg.task === "survival") {
    const unit = (TIME_UNITS.find((u) => u[0] === cfg.timeUnit) || TIME_UNITS[0])[0];
    L.push(`### Risk groups`, "", `Samples split at the median of their out-of-fold predicted risk into low- and high-risk groups. Median survival is in ${unit}. The hazard ratio compares the high- with the low-risk group.`, "");
    L.push(`| Model | Group | Samples | Events | Median survival | Log-rank p | HR (high vs low) |`, `|---|---|---|---|---|---|---|`);
    models.forEach((m) => (m.km?.groups || []).forEach((g, i) => L.push(`| ${i ? "" : m.name} | ${g.name} | ${g.n ?? "NA"} | ${g.events ?? "NA"} | ${g.median == null ? "not reached" : Math.round(g.median)} | ${i ? "" : rP(m.km.logrankP)} | ${i ? "" : r3(m.km.hrGroup)} |`)));
    L.push("");
    const hr = (taskData.sv?.hr || []).slice().sort((a, b) => (a.p ?? 1) - (b.p ?? 1)).slice(0, N);
    if (hr.length) {
      L.push(`### Hazard ratios`, "", `Univariable Cox regression of each standardized feature on all samples: the ${hr.length} features with the smallest p-values (HR per standard deviation).`, "");
      L.push(`| Feature | HR (95% CI) | p |`, `|---|---|---|`);
      hr.forEach((h) => L.push(`| ${h.name} | ${r3(h.hr)} (${r3(h.lo)}–${r3(h.hi)}) | ${rP(h.p)} |`));
      L.push("");
    }
  } else if (cfg.task === "multiclass") {
    const classes = (taskData.mc?.classes || []).map((c) => c.name);
    L.push(`### Per-class results`, "", `Averaged over the outer test splits of the reported run: the confusion matrix is the mean count per split, rounded. Each sample is assigned to the class with the highest predicted probability.`, "");
    models.forEach((m) => {
      L.push(`**${m.name}**`, "", `| Class | Samples | Sensitivity | Specificity | PPV | NPV | F1 | AUC |`, `|---|---|---|---|---|---|---|---|`);
      (m.perClass || []).forEach((c) => L.push(`| ${c.cls} | ${c.support ?? "NA"} | ${rPct(c.sensitivity)} | ${rPct(c.specificity)} | ${rPct(c.ppv)} | ${rPct(c.npv)} | ${r3(c.f1)} | ${r3(c.auc)} |`));
      L.push("");
      if (Array.isArray(m.confusion) && m.confusion.length) {
        L.push(`Confusion matrix (rows: true class, columns: predicted class).`, "", `| | ${classes.join(" | ")} |`, `|---|${classes.map(() => "---|").join("")}`);
        m.confusion.forEach((row, i) => L.push(`| ${classes[i] ?? i + 1} | ${row.join(" | ")} |`));
        L.push("");
      }
    });
  } else {
    L.push(`### Classification at the decision threshold`, "", `Pooled over the outer test splits of the reported run (a sample can be tested in more than one split). A sample is predicted ${cfg.pos} when its predicted probability is above 0.5.`, "");
    L.push(`| Model | TP | FP | TN | FN | Sensitivity | Specificity | PPV | NPV |`, `|---|---|---|---|---|---|---|---|---|`);
    models.forEach((m) => { const p = m.pooled || {}; L.push(`| ${m.name} | ${p.tp ?? "NA"} | ${p.fp ?? "NA"} | ${p.tn ?? "NA"} | ${p.fn ?? "NA"} | ${rPct(p.sen)} | ${rPct(p.spe)} | ${rPct(p.ppv)} | ${rPct(p.npv)} |`); });
    L.push("");
  }
  return L;
}

// Equation of the final panel model: coefficients on the z-scored features with each feature's training mean and SD.
function reportModelSpec(cfg, mName) {
  if (cfg.mode !== "panel") return [];
  const r = panelReported(cfg), sp = r.model?.seeds?.[0]?.spec;
  const name = mName(r.P?.model || cfg.models?.[0]);
  const L = [`### Model specification`, ""];
  if (!sp) {
    L.push(`The ${name} model has no closed-form equation. To apply it elsewhere, share the analysis settings so it can be refitted on the discovery samples, or the code.`, "");
    return L;
  }
  const z = "z = (x − mean) / SD";
  L.push(cfg.task === "survival"
    ? `Fitted on the ${r.P?.n_disc ?? ""} discovery samples. Linear predictor = Σ coefficient × ${z}. A higher value means a higher predicted risk. The baseline hazard is not estimated, so the model ranks patients by risk rather than giving absolute survival probabilities.`
    : `Fitted on the ${r.P?.n_disc ?? ""} discovery samples. logit(P(${cfg.pos})) = intercept + Σ coefficient × ${z}, with an intercept of ${r3(sp.intercept)}.`, "");
  L.push(`| Feature | Coefficient | Mean | SD |`, `|---|---|---|---|`);
  sp.names.forEach((f, i) => L.push(`| ${f} | ${Number(sp.coef[i]).toPrecision(4)} | ${Number(sp.mean[i]).toPrecision(4)} | ${Number(sp.sd[i]).toPrecision(4)} |`));
  L.push("");
  return L;
}

// Samples analyzed and candidate predictors, for the participant flow and the sample-size check.
function reportSampleSize(cfg, ex, { mc, sv } = {}) {
  const b = reportBuckets(cfg)[0]?.[1];
  const analyzed = cfg.task === "survival" ? sv?.nSamp
    : cfg.task === "multiclass" ? (mc?.classes || []).reduce((a, c) => a + (c.n || 0), 0) || null
      : b?.models?.[0]?.seeds?.[0]?.n_samples ?? null;
  const p = cfg.mode === "panel" ? (getStoredResults()?.panel?.candidates || []).length
    : cfg.mode === "compare_sets" ? Math.max((cfg.setA || []).length, (cfg.setB || []).length)
      : (cfg.selectedFeatures || FEATURES_ALL).length;
  const smallest = cfg.task === "survival" ? sv?.nEvents
    : cfg.task === "multiclass" ? Math.min(...(mc?.classes || []).map((c) => c.n || 0))
      : ex?.counts ? Math.min(ex.counts[cfg.pos] ?? 0, ex.counts[cfg.neg] ?? 0) : null;
  return { inFile: ex?.nSamples ?? null, analyzed, p, smallest: Number.isFinite(smallest) ? smallest : null };
}

// Rows of the TRIPOD+AI checklist map: item, topic, where it is in the report or what to add.
function tripodRows(cfg) {
  const surv = cfg.task === "survival", multi = cfg.task === "multiclass", panel = cfg.mode === "panel";
  const tuned = !panel && cfg.kinner !== "none";
  const pc = cfg.panelCohort, external = !!pc && !pc.onDiscovery;
  const perf = surv ? "Performance summary and figures (C-index, integrated Brier score, integrated AUC, and calibration slope)"
    : "Performance summary and figures. Calibration is not assessed for classification.";
  return [
    ["1", "Title", "Add: identify the study as model development with internal validation, the population, and the outcome"],
    ["2", "Abstract", "Add: follow the TRIPOD+AI for Abstracts checklist"],
    ["3a–c", "Background, intended use and users, health inequalities", "Add in the Introduction"],
    ["4", "Objectives", "Add: state that the study develops and internally validates the models"],
    ["5a–b", "Data sources and dates", "Data (name and size). Add the source and collection dates."],
    ["6a–c", "Setting, eligibility, treatments", "Add in the Methods"],
    ["7", "Data preparation and quality checks", "Analysis settings (Preprocessing)"],
    ["8a", "Outcome definition", `Data (${surv ? "time and event columns" : multi ? "target column and classes" : "target column and compared classes"}). Add how and when the outcome was assessed.`],
    ["8b–c", "Outcome assessment and blinding", "Add in the Methods"],
    ["9a", "Initial predictors and pre-selection", "Analysis settings (Features)"],
    ["9b–c", "Predictor definitions and measurement", "Add in the Methods (assay or platform, timing)"],
    ["10", "Sample size", `Data (samples analyzed, candidate predictors and ${surv ? "events" : "smallest class"} per candidate predictor). Add a formal sample size justification if available.`],
    ["11", "Missing data", "Analysis settings (Missing values), Methods narrative"],
    ["12a", "Data use and splitting", "Analysis settings (Validation), Methods narrative"],
    ["12b", "Predictor handling", "Analysis settings (Scaling)"],
    ["12c", "Model types, building steps, tuning, internal validation", panel
      ? "Methods narrative and Analysis settings (Panel search, Validation): preset hyperparameters, no tuning"
      : tuned ? "Analysis settings (Models and tuning, Validation), Selected hyperparameter values"
        : "Analysis settings (fixed settings, no hyperparameter tuning, Validation)"],
    ["12d", "Heterogeneity across clusters", "Not assessed by the app. Add if relevant."],
    ["12e", "Performance measures and plots", cfg.mode === "compare_sets" ? `${perf} The feature sets are compared with a paired Wilcoxon test.` : perf],
    ["12f", "Model updating", "Not done by the app. Add if relevant."],
    ["12g", "How predictions were calculated", panel ? "Model specification, Software and implementation" : "Software and implementation, Analysis settings"],
    ["13", "Class imbalance", "Guardrails and caveats"],
    ["14", "Fairness", "Not assessed by the app. Add if relevant."],
    ["15", "Model output and decision thresholds", surv ? "Methods narrative (the models output a risk score)"
      : multi ? "Analysis settings (Decision rule: the class with the highest predicted probability), Per-class results"
        : "Analysis settings (Decision rule), Classification at the decision threshold"],
    ["16", "Differences between development and evaluation data", external ? "Data (Validation cohort): the panel was developed on another dataset and tested unchanged here. Add how the two cohorts differ."
      : panel ? "One dataset split into discovery and held-out sets. Add any external cohort." : "Internal validation on one dataset. Add any external data."],
    ["17", "Ethical approval", "Add in the Declarations"],
    ["18a–d", "Funding, conflicts, protocol, registration", "Add in the Declarations"],
    ["18e", "Data sharing", "Add a data availability statement"],
    ["18f", "Code sharing", "Software and implementation (versions). Add code availability."],
    ["19", "Patient and public involvement", "Add in the Methods or Declarations"],
    ["20a–b", "Participant flow and characteristics", "Data (samples in the file, excluded and analyzed). Add a characteristics table."],
    ["20c", "Comparison with development data", external ? "Data (Validation cohort). Add a table comparing the two cohorts." : "Add only if external evaluation data are used"],
    ["21", "Participants and events in each analysis", surv ? "Data (events) and Analysis settings (Validation)" : "Data and Analysis settings (Validation)"],
    ["22", "Full model specification", panel ? "Model specification (coefficients for linear models) and Analysis settings. The model is fitted on the discovery samples." : "The app evaluates models on repeated splits and does not produce one final model. Describe this."],
    ["23a", "Performance with confidence intervals", panel ? "Performance summary (held-out test set). Add 95% confidence intervals if required." : "Performance summary (mean ± SD across splits and runs). Add 95% confidence intervals if required."],
    ["23b", "Heterogeneity across clusters", "Not assessed by the app. Add if relevant."],
    ["24", "Model updating results", "Add only if updating was done"],
    ["25–26", "Interpretation and limitations", "Add in the Discussion (see Guardrails and caveats)"],
    ["27a–c", "Usability, user interaction, next steps", "Add in the Discussion"],
  ].map(([a, b, c]) => [a, b, /^Add\b/.test(c) ? "Author to add" : /^Not (assessed|done)/.test(c) ? "Not covered by the app" : /\bAdd\b/.test(c) ? "Partly reported" : "Reported", c]);
}

// Performance summary tables: per model, mean ± SD across the outer splits of the representative
// seed and, with several seeds, mean ± SD of the seed means.
function reportPerformanceTables(cfg, mName) {
  const metrics = PERF_METRICS[cfg.task] || [];
  const L = [];
  reportBuckets(cfg).forEach(([label, b]) => {
    const rep = b.rep ?? 0;
    const nSeeds = Math.max(0, ...b.models.map((m) => m.seeds.length));
    const seedOf = (m) => m.seeds[Math.min(rep, m.seeds.length - 1)] || {};
    const k = Math.max(0, ...b.models.map((m) => (seedOf(m).per_fold || []).length));
    if (label) L.push(`**${label}**`, "");
    L.push(`Held-out test parts of the representative seed (seed ${seedOf(b.models[0]).seed ?? rep + 1}): mean ± SD across the ${k} outer splits.`, "");
    L.push(`| Model | ${metrics.map(([, t]) => t).join(" | ")} |`, `|---|${metrics.map(() => "---|").join("")}`);
    b.models.forEach((m) => L.push(`| ${mName(m.id)} | ${metrics.map(([key]) => meanSdText((seedOf(m).per_fold || []).map((d) => d[key]))).join(" | ")} |`));
    L.push("");
    if (nSeeds > 1) {
      L.push(`Across the ${nSeeds} seeds: mean ± SD of each seed's mean over its outer splits.`, "");
      L.push(`| Model | ${metrics.map(([, t]) => t).join(" | ")} |`, `|---|${metrics.map(() => "---|").join("")}`);
      b.models.forEach((m) => L.push(`| ${mName(m.id)} | ${metrics.map(([key]) => meanSdText(m.seeds.map((sd) => sd[key]))).join(" | ")} |`));
      L.push("");
    }
  });
  return L;
}

// Value of a selected hyperparameter for the report: numbers to 4 significant digits.
const paramText = (v) => (Array.isArray(v) ? `(${v.map(paramText).join(", ")})` : typeof v === "number" && !Number.isInteger(v) ? String(+v.toPrecision(4)) : String(v));

// Selected hyperparameters per model and outer split of the representative seed.
function reportSelectedParams(cfg, mName) {
  const L = [];
  reportBuckets(cfg).forEach(([label, b]) => {
    const rep = b.rep ?? 0;
    if (label) L.push(`**${label}**`, "");
    L.push(`| Model | Outer split | Selected values |`, `|---|---|---|`);
    b.models.forEach((m) => {
      const s = m.seeds[Math.min(rep, m.seeds.length - 1)] || {};
      (s.tuning || []).forEach((t, i) => {
        const ch = Object.entries(t?.chosen || {});
        L.push(`| ${mName(m.id)} | ${i + 1} | ${ch.length ? ch.map(([k, v]) => `${k} = ${paramText(v)}`).join(", ") : "fixed settings (not tuned)"} |`);
      });
    });
    L.push("");
  });
  return L;
}

// Builds the full Markdown reproducibility report: steps, settings, methods text, journal guidance, software and results tables.
function reproReport(cfg, res, setCmp, ex, taskData = {}) {
  const { mc, sv } = taskData;
  const journalGuide = taskData.journalGuide || "generic";
  const jf = makeJournalFmt(journalGuide);
  const now = new Date();
  const expl = [cfg.shap && "SHAP", limeOn(cfg) && "LIME"].filter(Boolean).join(" + ") || "none";
  const nc = cfg.noncont || [];
  const mName = (m) => (MODELS.find((x) => x.id === m) || MODELS_SURV.find((x) => x.id === m) || {}).name || m;
  const modelNames = cfg.models.map(mName).join(", ");
  const taskName = TASKS.find((t) => t.id === cfg.task)?.name || cfg.task;
  const targetDesc = cfg.task === "survival"
    ? "time-to-event outcome"
    : cfg.task === "multiclass"
      ? `${(mc ? mc.classes : multiclassClasses(ex)).map((c) => c.name).join(", ")} (${(mc ? mc.classes.length : 3)} classes)`
      : `${cfg.pos} (positive) vs ${cfg.neg} (negative)`;
  const targetConfigDesc = cfg.task === "survival"
    ? `time-to-event outcome (${cfg.eventValue} = event)`
    : targetDesc;
  const featTxt = cfg.mode === "compare_sets"
    ? `${cfg.setALabel} (${(cfg.setA || []).length}) vs ${cfg.setBLabel} (${(cfg.setB || []).length})`
    : `${FEATURE_MODES[cfg.featureMode]} (${cfg.featureMode})`;
  const foldTxt = cfg.kinner === "none" ? `${cfg.kouter} outer, no inner loop` : `${cfg.kouter} outer × ${cfg.kinner === "loocv" ? "LOOCV" : cfg.kinner} inner`;
  const ua = typeof navigator !== "undefined" ? navigator.userAgent : "NA";
  const method = (TUNE_METHODS.find((m) => m[0] === cfg.tuneMethod) || [, cfg.tuneMethod])[1];
  const naLabel = { impute_knn: "k-nearest-neighbor imputation", impute_median: "median imputation", drop_features: "drop features with NA", drop_samples: "drop samples with NA" }[cfg.na_action] || cfg.na_action;
  const ms = missingSummary(ex);
  const missingStep = reportMissingActionSentence(cfg, ex);
  const missingLabel = ms.hasMissing ? (missingStep || naLabel) : "No missing values detected";
  const modeName = MODES.find((m) => m.id === cfg.mode)?.name;
  const countsText = cfg.task === "survival"
    ? (sv?.nSamp ? `${sv.nEvents} events, ${sv.nSamp - sv.nEvents} censored (${Math.round(((sv.nSamp - sv.nEvents) / sv.nSamp) * 100)}%)` : "")
    : cfg.task === "multiclass"
      ? (mc?.classes || []).map((c) => `${c.name} ${c.n}`).join(", ")
      : (ex?.counts && ex.counts[cfg.pos] != null ? `${cfg.pos} (positive) ${ex.counts[cfg.pos]}, ${cfg.neg} ${ex.counts[cfg.neg] ?? 0}` : "");
  const panel = cfg.mode === "panel";
  const P = panel ? getStoredResults()?.panel || {} : null;
  const tuned = !panel && cfg.kinner !== "none";
  const trainPct = Math.round(cfg.split * 100);
  const nRuns = Number(cfg.nRepeats) || 1;
  const validationText = panel
    ? `one stratified split (${Math.round(panelHold(cfg) * 100)}% discovery, ${100 - Math.round(panelHold(cfg) * 100)}% held-out), panels scored by ${panelCvText(P)} on the discovery samples, preset settings without tuning`
    : `${cfg.kouter} outer splits (${trainPct}% training, ${100 - trainPct}% test)${tuned ? ` with ${cfg.kinner === "loocv" ? "leave-one-out" : `${cfg.kinner}-fold`} inner cross-validation for tuning` : ", fixed settings"}, ${nRuns} run${nRuns > 1 ? "s" : ""}`;
  const L = [];
  const row = (k, v) => L.push(`| ${k} | ${v} |`);
  const methodParagraphs = reportMethodsParagraphs(cfg, res, setCmp, ex, { mc, sv, ntCmp: taskData.ntCmp, cutoff: taskData.cutoff });
  const manuscriptRows = reportJournalAssemblyRows(cfg, journalGuide);
  const journalTemplateRows = reportJournalTemplateRows(journalGuide);
  const journalChecklistRows = reportJournalChecklistRows(journalGuide);
  const journalProfile = reportJournalProfile(journalGuide);
  const journalDraftSections = reportJournalDraftSections(journalGuide, { methodParagraphs, taskName, targetDesc, modelNames, datasetName: cfg.datasetName });

  L.push(`# ${APP_NAME} Modeling Report`, "");
  L.push(`Generated: ${now.toLocaleString()}  (${now.toISOString()})`, "");
  L.push(`Application: ${APP_NAME} v${APP_VERSION}`, "");
  const timing = getRunTiming();
  if (timing) L.push(`Analysis run time: ${fmtDuration(timing.totalSec)} (started ${new Date(timing.startedAt).toLocaleString()}, training and validating the models took ${fmtDuration(timing.trainSec)})`, "");

  L.push(`## Summary`, "", `| Item | Value |`, `|---|---|`);
  row("Dataset", `${cfg.datasetName ?? "NA"} (${ex?.nSamples ?? "NA"} samples × ${ex?.nFeatures ?? "NA"} features)`);
  row("Task", `${taskName}: ${targetConfigDesc}`);
  row("Analysis", modeName);
  row(cfg.models.length > 1 ? "Models" : "Model", modelNames);
  row("Validation", validationText);
  (panel ? reportPanelSummaryRows(cfg) : reportBestRows(cfg, mName)).forEach(([k, v]) => row(k, v));
  L.push("");

  L.push(`## Data`, "", `| Item | Value |`, `|---|---|`);
  row("Dataset", cfg.datasetName ?? "NA");
  if (cfg.datasetId) row("Dataset ID", cfg.datasetId);
  row("Samples × features", `${ex?.nSamples ?? "NA"} × ${ex?.nFeatures ?? "NA"}`);
  if (countsText) row(cfg.task === "survival" ? "Events" : "Samples per class", countsText);
  row(cfg.task === "survival" ? "Outcome columns" : "Target column", cfg.task === "survival" ? `${cfg.timeCol} + ${cfg.eventCol} (${cfg.eventValue} = event)` : cfg.labelCol);
  if (cfg.task !== "survival") row(cfg.task === "multiclass" ? "Classes" : "Comparison", targetDesc);
  row("Missing values", ms.hasMissing ? "present (see Analysis settings)" : "none");
  {
    const ss = reportSampleSize(cfg, ex, taskData);
    if (ss.inFile != null) row("Samples in the file", ss.inFile);
    if (ss.analyzed != null) {
      const out = ss.inFile != null ? ss.inFile - ss.analyzed : 0;
      if (out > 0) row("Samples excluded", `${out} (missing or invalid outcome${cfg.na_action === "drop_samples" ? ", or removed for missing values" : ""})`);
      row("Samples analyzed", ss.analyzed);
    }
    row("Candidate predictors", ss.p);
    if (ss.smallest != null && ss.p) {
      row(cfg.task === "survival" ? "Events per candidate predictor" : "Smallest class per candidate predictor",
        `${(ss.smallest / ss.p).toFixed(2)} (${ss.smallest} ${cfg.task === "survival" ? "events" : "samples"} / ${ss.p} predictors). Below about 10 the risk of overfitting is high. See [Riley et al., BMJ 2020](https://www.bmj.com/content/368/bmj.m441) for a formal sample size calculation.`);
    }
  }
  L.push("");
  {
    const pc = cfg.panelCohort;
    if (pc) {
      const kind = pc.source === "consensus" ? "consensus features" : "panel";
      const found = pc.features.filter((f) => FEATURES_ALL.includes(f));
      const missing = pc.features.filter((f) => !FEATURES_ALL.includes(f));
      L.push(`### Validation cohort`, "", `| Item | Value |`, `|---|---|`);
      row("Design", pc.onDiscovery
        ? `The ${kind} came from an earlier analysis of the same samples (${pc.discoveryName ?? "discovery data"}), so these results are optimistic and are not an external validation.`
        : `External validation: the ${kind} came from an earlier analysis of ${pc.discoveryName ?? "another dataset"} and ${pc.source === "consensus" ? "are" : "is"} tested unchanged on this dataset.`);
      row(pc.source === "consensus" ? "Consensus features" : "Panel features", `${pc.features.length}: ${pc.features.join(", ")}`);
      row("Found in this dataset", `${found.length} of ${pc.features.length}${missing.length ? ` (missing: ${missing.join(", ")})` : ""}`);
      L.push("");
    }
  }

  L.push(`## Methods`, "");
  L.push(`### Methods narrative`, "");
  L.push(`This Methods draft was generated from the settings selected in the app. Review it and adapt the wording to your study before submission.`, "");
  methodParagraphs.forEach((paragraph, i) => {
    if (i) L.push(">");
    L.push(`> ${paragraph}`);
  });
  L.push("");
  L.push(`### Analysis settings`, "", `| Group | Setting | Value |`, `|---|---|---|`);
  reportSettingsRows(cfg, ex, { mName, missingLabel, modeName, tuned, method, mc, panel }).forEach(([g, k, v]) => L.push(`| ${g} | ${k} | ${v} |`));
  L.push("");
  L.push(`### Guardrails and caveats`, "");
  (panel ? reportPanelGuardrails(cfg) : [
    tuned
      ? "Nested cross-validation separates hyperparameter tuning from model evaluation. Only inner-fold data are used to choose hyperparameters."
      : "No hyperparameters were tuned (fixed settings, no inner loop), so the training parts were used only to fit the models and the test parts only to evaluate them.",
    "No class-imbalance resampling is applied in the browser workflow. Instead, imbalance is handled by stratified splitting where applicable and by reporting imbalance-aware metrics.",
    cfg.mode === "compare_sets"
      ? "Feature-set comparison is paired by seed and model. With few seeds, the Wilcoxon test has limited power and should be interpreted alongside the per-seed distribution."
      : Number(cfg.nRepeats) > 1 ? `Across the ${cfg.nRepeats} seeds, ${repRuleText(cfg)}. The best-scoring seed is not chosen.` : null,
    cfg.featureMode === "all" && (cfg.selectedFeatures || []).length !== FEATURES_ALL.length && cfg.mode !== "compare_sets"
      ? "Custom feature subsets are recorded exactly. Final inference should use the exported analysis record from the dataset and feature set intended for publication."
      : null,
    "Reports prepared from example-data workflows are intended for workflow review. Final scientific claims should be based on the uploaded dataset and the corresponding exported analysis record.",
  ]).filter(Boolean).forEach((s) => L.push(`- ${s}`));
  L.push("");

  L.push(`## Results`, "");
  L.push(`### Performance summary`, "");
  (panel ? reportPanelResults(cfg) : reportPerformanceTables(cfg, mName)).forEach((l) => L.push(l));
  reportModelSpec(cfg, mName).forEach((l) => L.push(l));
  reportDetailTables(cfg, res, taskData).forEach((l) => L.push(l));
  if (tuned) {
    L.push(`### Selected hyperparameter values`, "", `Hyperparameter values selected by inner cross-validation in each outer split are listed below.`, "");
    reportSelectedParams(cfg, mName).forEach((l) => L.push(l));
  }
  if (taskData.figuresMd) {
    L.push(`### Figures`, "");
    String(taskData.figuresMd).split("\n").forEach((l) => L.push(l));
    L.push("");
  }

  L.push(`## Software and implementation`, "");
  L.push(`**Application**`, "", `| Component | Version |`, `|---|---|`);
  Object.entries(WEB_STACK).forEach(([k, v]) => row(k, v));
  L.push("");
  const pyVersions = getStoredResults()?.versions || null;
  L.push(`**Python environment (measured during this run)**`, "", `| Component | Version |`, `|---|---|`);
  if (pyVersions) {
    PY_PACKAGES.forEach(([k, label]) => { if (pyVersions[k]) row(label, pyVersions[k]); });
  } else {
    row("Python environment", `not recorded for this run (expected: ${ANALYSIS_ENGINE.runtime})`);
  }
  L.push("");
  L.push(`**Analysis stack (for the selected configuration)**`, "", `| Component | Implementation |`, `|---|---|`);
  cfg.models.forEach((mid) => row(mName(mid), MODEL_LIB[mid] || "NA"));
  row("Hyperparameter search", panel || cfg.kinner === "none" ? "none (fixed settings)" : TUNE_LIB[cfg.tuneMethod] || cfg.tuneMethod);
  if (panel) {
    row("Discovery / held-out split", "one stratified holdout (training share as caret createDataPartition)");
    row("Panel search", "NSGA2-CHS (EasyOmicsMarker implementation following Cattelani and Fortino, 2022, and their BIODAI code): binary tournament, uniform crossover, symmetric mutation, clone repurposing, starting weights from an L1 model fitted on the discovery samples");
    row("Knee point", "largest difference between the scaled score and the scaled size along the Pareto front (as Kneedle)");
  } else row("Outer resampling", "stratified sliding holdout: each class shuffled once and its test part slid along it, so every sample is tested at least once (training share as caret createDataPartition, test part at least 1 / number of outer splits of each class)");
  if (missingSummary(ex).hasMissing) {
    row("Missing values", {
      impute_knn: "k-nearest-neighbor imputation (scikit-learn KNNImputer, k = 5), fitted on each training part",
      impute_median: "training-part median imputation",
      drop_samples: "samples with missing values removed",
      drop_features: "features with missing values removed",
    }[cfg.na_action] || cfg.na_action);
  }
  row("Scaling", "z-scores from each training part's mean and SD, for continuous predictors (not for random forest, XGBoost, LightGBM, CatBoost, or random survival forest)");
  cfg.models.forEach((mid) => {
    const imp = cfg.task === "survival" ? SURV_IMPORTANCE_LIB[mid] : IMPORTANCE_LIB[mid];
    if (imp) row(`Feature importance (${mName(mid)})`, imp);
  });
  if (cfg.shap) row("SHAP explanations", `EasyOmicsMarker implementation following shap.Explainer selection: interventional TreeSHAP (random forest on class probability, and XGBoost, LightGBM, and CatBoost on the margin) using the full training part as background (up to 1,000 rows), linear SHAP (linear models, using the training mean as in shap.LinearExplainer), or exact (up to 10 features) and permutation Shapley values (up to 100 sampled training rows, max_evals = max(500, 20 × features)). Values were ${panel ? "computed on the held-out test samples for the selected panel" : "computed on the test samples of every outer split and averaged per sample across its test splits (out-of-fold SHAP)"}`);
  if (limeOn(cfg)) row("LIME explanations", `lime${pyVersions?.lime ? ` ${pyVersions.lime}` : ""} (LimeTabularExplainer, ${LIME_SAMPLES.toLocaleString("en-US")} perturbation samples per explanation)`);
  if (cfg.task === "survival") {
    row("Survival metrics", "Harrell C-index, IPCW Brier score and integrated Brier score, Uno time-dependent AUC and ROC with IPCW (following scikit-survival), and Kaplan-Meier with log-log Greenwood 95% CI (EasyOmicsMarker, NumPy)");
    row("Hazard ratios", "univariable Cox proportional-hazards models, Efron handling of tied event times (EasyOmicsMarker, NumPy)");
  } else {
    row("AUC", "Mann-Whitney rank statistic (SciPy rankdata)");
    row("ROC and precision-recall curves, average precision", "scikit-learn");
  }
  if (cfg.task === "multiclass") row("Per-class metric 95% CIs", "Wilson score interval (statsmodels proportion_confint)");
  if (cfg.mode === "compare_sets") row("Feature-set comparison", "Wilcoxon signed-rank test (SciPy)");
  row("Data reading", "pandas CSV reader");
  row("Quality-check plots", "PCA by eigendecomposition (SciPy), per-sample densities (statsmodels KDEUnivariate)");
  L.push("");
  L.push(`**In-house implementations: reference libraries**`, "", `Methods computed by the EasyOmicsMarker pipeline and the library implementation each follows.`, "", `| Method | Reference library |`, `|---|---|`);
  REFERENCE_LIBS.filter((r) => r.show(cfg)).forEach((r) => row(r.what, r.ref));
  L.push("");
  L.push(`- **Browser:** \`${ua}\``);
  L.push("");

  L.push(`## Manuscript support`, "");
  L.push(journalProfile.positioning, "");
  L.push(`Part 1 is the guide for using this report. Part 2 lays out the manuscript structure, and Part 3 maps the report to the TRIPOD+AI checklist. The references for the methods used are listed in the last section of this report (References): check them and add the citations to your manuscript wherever the methods are described.`, "");
  L.push(`### Part 1. Guide`, "");
  L.push(`Use this section like the EasyTableOne export guide: copy the manuscript-ready prose into the manuscript, use tables and plots as source material, and keep audit-level configuration in the supplement. The guide is not a substitute for the target journal's current author instructions.`, "");
  L.push(`#### General conventions`, "");
  L.push(`These conventions summarize typical requirements for a biomedical research article. Journals differ, so check the exact limits in the instructions for authors of your target journal.`, "");
  L.push(`| Item | Typical convention |`, `|---|---|`);
  [
    ["Article length", journalProfile.articleLimit],
    ["Abstract", journalProfile.abstract],
    ["Numbers and statistics", journalProfile.numbers],
    ["References", journalProfile.refs],
    ["Display items (figures and tables)", journalProfile.figures],
    ["Reporting guideline", journalProfile.guideline],
  ].forEach(([k, v]) => L.push(`| ${k} | ${v} |`));
  L.push("");
  L.push(`Recommended workflow:`, "");
  [
    "Draft the abstract last, using the objective, validation design, primary result, and interpretation from this report.",
    "Paste the Methods narrative into the manuscript Methods section, then replace generic dataset wording with study-specific design, sample source, and endpoint details.",
    "Write the Results section from the exported plots and tables, then cite the exact table or figure where each number appears.",
    `Move Analysis settings, ${panel ? "the Pareto front table" : "selected hyperparameter values"}, software details, and secondary diagnostics to supplementary material.`,
    "Check the references in the last section of this report (References) and cite them in the manuscript wherever the corresponding methods are described, in the reference style of the target journal.",
    "Before submission, verify that every number in the abstract and main text matches the exported tables and plots.",
  ].forEach((s, i) => L.push(`${i + 1}. ${s}`));
  L.push("");
  L.push(`#### Where report content belongs`, "");
  L.push(`| Manuscript location | Content to use | Journal-style guidance | Required author action |`, `|---|---|---|---|`);
  manuscriptRows.forEach(([loc, content, guidance, action]) => L.push(`| ${loc} | ${content} | ${guidance} | ${action} |`));
  L.push("");
  L.push(`#### Journal template map`, "");
  L.push(`Use this as a compact section map. Part 2 expands each section and points to the app-generated Methods narrative.`, "");
  L.push(`| Section | Drafting template | Source material |`, `|---|---|---|`);
  journalTemplateRows.forEach(([section, template, source]) => L.push(`| ${section} | ${template} | ${source} |`));
  L.push("");
  L.push(`#### Submission-readiness checklist`, "");
  L.push(`| Check | What to verify | Owner |`, `|---|---|---|`);
  journalChecklistRows.forEach(([check, verify, owner]) => L.push(`| ${check} | ${verify} | ${owner} |`));
  L.push("");
  L.push(`#### Author-owned manuscript content`, "");
  L.push(`The report can prepare analysis text, tables, and plots, but the following manuscript elements must be written from the study record rather than inferred from the dataset.`, "");
  L.push(`| Manuscript item | Why it remains author-owned |`, `|---|---|`);
  [
    ["Study design and setting", "The dataset does not prove whether the study was prospective, retrospective, single-center, multicenter, clinical, animal, or in-vitro."],
    ["Eligibility criteria and sample flow", "Inclusion, exclusion, recruitment, and missing sample reasons come from the protocol or laboratory record."],
    ["Clinical or biological interpretation", "Model performance supports prediction. It does not by itself establish mechanism or causality."],
    ["Ethics, consent, funding, and conflicts", "These are governance statements that must match institutional and journal records."],
    ["Data and code availability", "Access conditions, repositories, restrictions, and licenses must be declared by the authors."],
  ].forEach(([item, why]) => L.push(`| ${item} | ${why} |`));
  L.push("");
  L.push(`### Part 2. Manuscript structure`, "");
  L.push(`This section outlines a general IMRaD manuscript structure following the ICMJE Recommendations. Each subsection states what to write and the report material to draw from. For the Methods section, use the Methods narrative in section 3.1 of this report.`, "");
  journalDraftSections.forEach(([section, body]) => {
    L.push(`#### ${section}`, "");
    String(body).split("\n").forEach((line) => L.push(line));
    L.push("");
  });
  if (cfg.task !== "survival") {
    L.push(`AUC interpretation thresholds (≥0.90 excellent, 0.80–0.90 very good, 0.70–0.80 good, 0.60–0.70 acceptable, <0.60 poor) are based on Tien NTN, et al. Multiomics and machine learning identify immunometabolic biomarkers for active tuberculosis diagnosis against nontuberculous mycobacteria and latent tuberculosis infection. *J Proteome Res.* 2025;24(8):3783–3797. [doi:10.1021/acs.jproteome.4c00989](https://doi.org/10.1021/acs.jproteome.4c00989)`, "");
  }

  L.push(`### Part 3. TRIPOD+AI checklist map`, "");
  L.push(`This map lists the items of the TRIPOD+AI checklist ([Collins et al., BMJ 2024](https://www.bmj.com/content/385/bmj-2023-078378)) and shows where each one is covered in this report, or what the author should add.`, "");
  L.push(`| Item | Topic | Status | Where in this report / what to add |`, `|---|---|---|---|`);
  tripodRows(cfg).forEach(([a, b, st, c]) => L.push(`| ${a} | ${b} | ${st} | ${c} |`));
  L.push("");

  L.push(`## References`, "");
  L.push(`The list below provides the original publications for the methods used in this analysis. Check each reference and cite it in the manuscript wherever the method is described, in the reference style of the target journal.`, "");
  L.push(`★ Core citations: the algorithms, the tuning framework, and the explanation methods (SHAP, LIME) used in this analysis. Always cite these in the Methods. The other references, also used in this analysis, cover specific details (for example, a solver, a metric, or a variant of SHAP): cite them when the manuscript describes that detail.`, "");
  reportReferenceGroups(cfg).forEach(([title, items]) => {
    L.push(`**${title}**`, "");
    items.forEach((r) => L.push(`- ${r}`));
    L.push("");
  });
  L.push(`**About this report**`, "");
  L.push(`- Adapted from **EasyTableOne**, a companion tool for publication-ready Table 1 and modeling reports: [easyverse.app/easytableone](https://easyverse.app/easytableone)`);
  L.push("");

  L.push(`---`, `*Generated by ${APP_NAME} v${APP_VERSION}.*`);
  return L.join("\n");
}

// ---- Export page ----

// Layout handles over the combined-figure preview. Drag a panel to move it to another grid cell, or drag one of its
// corners to resize it, the opposite corner staying in place. The outline snaps to the grid while dragging, the change
// applies on release, and panels in the way move to the free space. Double-click a corner to reset the size.
const CORNERS = [["tl", "left-0 top-0 -translate-x-1/2 -translate-y-1/2 cursor-nwse-resize"], ["tr", "right-0 top-0 translate-x-1/2 -translate-y-1/2 cursor-nesw-resize"],
  ["bl", "bottom-0 left-0 -translate-x-1/2 translate-y-1/2 cursor-nesw-resize"], ["br", "bottom-0 right-0 translate-x-1/2 translate-y-1/2 cursor-nwse-resize"]];
function SpanOverlay({ layout, onPlace }) {
  const ref = useRef(null);
  const [drag, setDrag] = useState(null);
  if (!layout?.cells?.length) return null;
  const { pxW, totalH, nCols, colX, rowY, rowH, cellW, gap } = layout;
  const avgRow = rowH.reduce((a, b) => a + b, 0) / rowH.length;
  const last = rowY.length - 1;
  const rowTop = (r) => (r <= last ? rowY[r] : rowY[last] + rowH[last] + gap + (r - last - 1) * (avgRow + gap));
  const rowBottom = (r) => (r <= last ? rowY[r] + rowH[r] : rowTop(r) + avgRow);
  const pct = (v, of) => `${(v / of) * 100}%`;
  const toPx = (e) => {
    const b = ref.current.getBoundingClientRect();
    return [((e.clientX - b.left) / b.width) * pxW, ((e.clientY - b.top) / b.height) * totalH];
  };
  // Grid cell under a point: columns by their centers, rows by their bottoms (rows below the figure use the average height).
  const cellAt = ([x, y]) => {
    const col = Math.max(0, Math.min(nCols - 1, Math.floor((x - colX[0] + gap / 2) / (cellW + gap))));
    let row = 0;
    while (row < last + MAX_SPAN_ROWS && y > rowBottom(row) + gap / 2) row++;
    return { row, col };
  };
  const box = (t) => ({
    left: pct(colX[0] + t.col * (cellW + gap), pxW), top: pct(rowTop(t.row), totalH),
    width: pct(cellW * t.c + gap * (t.c - 1), pxW), height: pct(rowBottom(t.row + t.r - 1) - rowTop(t.row), totalH),
  });
  const target = (d, e) => {
    const p = cellAt(toPx(e));
    const { cell } = d;
    if (d.kind === "move") {
      return { row: Math.max(0, p.row - d.grab.row), col: Math.max(0, Math.min(nCols - cell.cs, p.col - d.grab.col)), c: cell.cs, r: cell.rs };
    }
    // Resize: the corner opposite the handle stays fixed.
    const ar = d.kind[0] === "t" ? cell.row + cell.rs - 1 : cell.row, ac = d.kind[1] === "l" ? cell.col + cell.cs - 1 : cell.col;
    let r0 = Math.min(ar, p.row), r1 = Math.max(ar, p.row), c0 = Math.min(ac, p.col), c1 = Math.max(ac, p.col);
    if (r1 - r0 + 1 > MAX_SPAN_ROWS) { if (p.row < ar) r0 = r1 - MAX_SPAN_ROWS + 1; else r1 = r0 + MAX_SPAN_ROWS - 1; }
    return { row: r0, col: c0, c: c1 - c0 + 1, r: r1 - r0 + 1 };
  };
  const start = (e, cell, kind) => {
    e.preventDefault(); e.stopPropagation();
    e.currentTarget.setPointerCapture(e.pointerId);
    const p = cellAt(toPx(e));
    const at = { row: cell.row, col: cell.col, c: cell.cs, r: cell.rs };
    setDrag({ cell, kind, grab: { row: Math.max(0, p.row - cell.row), col: Math.max(0, p.col - cell.col) }, to: at });
  };
  const move = (e) => { if (drag) setDrag({ ...drag, to: target(drag, e) }); };
  const end = () => {
    if (!drag) return;
    const { cell, to } = drag;
    setDrag(null);
    if (to.row !== cell.row || to.col !== cell.col || to.c !== cell.cs || to.r !== cell.rs) onPlace(cell.i, to);
  };
  const handlers = { onPointerMove: move, onPointerUp: end, onPointerCancel: end };
  return (
    <div ref={ref} className="group/prev absolute inset-0" data-tour="export-span">
      {layout.cells.map((cell) => (
        <div key={cell.i} onPointerDown={(e) => start(e, cell, "move")} {...handlers}
          title="Drag to move this panel. Drag a corner to resize it."
          className={`group absolute touch-none select-none rounded-sm outline-1 outline-offset-0 hover:outline hover:outline-brand/50 ${drag?.cell.i === cell.i && drag.kind === "move" ? "cursor-grabbing" : "cursor-grab"}`}
          style={{ left: pct(cell.x, pxW), top: pct(cell.y, totalH), width: pct(cell.w, pxW), height: pct(cell.h, totalH) }}>
          {CORNERS.map(([k, pos]) => (
            <button key={k} type="button" aria-label={`Resize panel ${cell.label} from the ${{ tl: "top-left", tr: "top-right", bl: "bottom-left", br: "bottom-right" }[k]} corner (${cell.cs} × ${cell.rs})`}
              title="Drag to resize. Double-click to reset."
              onPointerDown={(e) => start(e, cell, k)} {...handlers}
              onDoubleClick={() => (cell.cs > 1 || cell.rs > 1) && onPlace(cell.i, { row: cell.row, col: cell.col, c: 1, r: 1 })}
              className={`absolute z-10 h-3.5 w-3.5 touch-none rounded-sm border-2 border-white bg-brand opacity-0 shadow transition-opacity group-hover/prev:opacity-40 group-hover:!opacity-100 focus-visible:opacity-100 ${pos}`} />
          ))}
        </div>
      ))}
      {drag && (
        <div className="pointer-events-none absolute rounded border-2 border-dashed border-brand bg-brand/10" style={box(drag.to)}>
          <span className="absolute left-1 top-1 rounded bg-brand px-1.5 py-0.5 text-[11px] font-semibold text-white">
            {drag.cell.label}: {drag.kind === "move" ? `row ${drag.to.row + 1}, column ${drag.to.col + 1}` : `${drag.to.c} column${drag.to.c > 1 ? "s" : ""} × ${drag.to.r} row${drag.to.r > 1 ? "s" : ""}`}
          </span>
        </div>
      )}
    </div>
  );
}

// Export page tutorial; setMode switches the page between single plots and the multi-panel figure.
function exportTourSteps(cfg, nCsvs, setMode = () => {}) {
  return [
  { sel: '[data-tour="export-mode"]', action: () => setMode("single"), title: "Two ways to export", body: "You can save each plot on its own, or combine several into one multi-panel figure. Let's look at both, starting with individual plots." },
  { sel: '[data-tour="export-single-format"]', action: () => setMode("single"), title: "Default settings for every plot", body: "The file format (PNG / JPG / PDF / TIFF), the resolution (300 or 600 DPI, or a custom value), the width in inches, the title size in points and the background. Pixel size = width × DPI. These are the defaults for every plot." },
  { sel: '[data-tour="export-single-actions"]', title: "Apply & download in bulk", body: `"Apply to all" pushes these defaults onto every plot. "Download all" saves every plot, each with its own settings, in one ZIP file. Files are named date_task_analysis_classes_plot, e.g. ${[exportBase(), runFileTag(cfg), "ROC_RF.png"].filter(Boolean).join("_")}.` },
  { sel: '[data-tour="export-single-cards"]', title: "Or fine-tune each plot", body: "Every plot has its own card: a scaled preview, a Title (printed on the image), its own format, DPI and size, and the colors of its groups or models. Download it on its own from the card." },
  { sel: '[data-tour="export-preview"]', action: () => setMode("stacked"), title: "Combined figure, live preview", body: "Now the other mode. This preview updates as you change anything, and the button beside it downloads the assembled figure." },
  { sel: '[data-tour="export-title"]', title: "Name the figure", body: "The title is printed across the top of the combined figure and used as its file name." },
  { sel: '[data-tour="export-layout"]', title: "Arrange the panels", body: "Choose the number of columns, spacing between panels, outer margin, an optional panel border, panel labels (A, B, C…), and the background, just like a journal figure." },
  { sel: '[data-tour="export-smart"]', action: () => setMode("stacked"), title: "Smart layout", body: "Picks the number of columns and which panels span more than one cell, as in EasyFigAssembler, with the least white space and similar text sizes, in a figure that fits a page. Your panel order is kept. Change any panel afterwards. Reset layout puts every panel back in order, one cell each." },
  { sel: '[data-tour="export-preview"]', action: () => setMode("stacked"), title: "Move and resize panels", body: "Drag a panel in the preview to move it to another place. Drag any of its corners to resize it, for example one large panel beside four small ones. The outline snaps to the grid, panels in the way move to the free space, and letters stay the same. Double-click a corner to reset its size." },
  { sel: '[data-tour="export-picker"]', action: () => setMode("stacked"), title: "Type your own letters", body: "Click a panel's letter badge under Panels and type another letter, for example to match the order in your text. The layout stays as it is. Leave the box empty to go back to the automatic letter, or use Reset letters." },
  { sel: '[data-tour="export-format"]', title: "Output format & DPI", body: "Pick the format and resolution for the finished figure, the same PNG / JPG / PDF / TIFF and DPI options." },
  { sel: '[data-tour="export-picker"]', title: "Choose which plots go in", body: "Plots are grouped by type. Tick a group to include all its plots, or open it with the arrow to pick single plots. Drag a group, or a plot inside it, into the order you want (or use Alt + ↑ / ↓). Groups with nothing ticked move to Not included. The panel letters A, B, C… follow this order, and the preview updates to match." },
  { sel: '[data-tour="export-join"]', title: "Several plots, one letter", body: "Click the group button on a group row to put all its plots in one panel, for example both Kaplan-Meier curves as panel A. Open a group to find the same button on each plot: it joins that plot to the panel above, even from another group. Click it again to give the plot its own letter back." },
  { sel: '[data-tour="export-joindir"]', title: "Side by side or stacked", body: "Choose how plots that share a letter are placed inside their panel: in a row (side by side) or one under another (stacked). Stacked panels are taller. If one is taller than the maximum panel height, you are told which, and you can raise the limit." },
  ...(nCsvs ? [{ sel: '[data-tour="export-csv"]', title: "Export the raw numbers", body: "Beyond the figures, download the underlying data as CSV: metrics, feature importance, SHAP/LIME values, and more." }] : []),
  { sel: '[data-tour="export-report"]', title: "Final analysis report", body: `Download a numbered report with a table of contents as HTML, or open a print-ready PDF view. It captures the full configuration, methods, guardrails, software versions, run time, result summaries, and included plots. It is saved as ${[exportBase(), runFileTag(cfg), "report"].filter(Boolean).join("_")}.` },
  { sel: '[data-tour="export-pubplot"]', title: "Continue in EasyPubPlot", body: "Export your results as a tidy CSV and jump straight into EasyPubPlot to build publication-ready plots." },
  { sel: '[data-tour="export-mode"]', action: () => setMode("single"), title: "That's both modes", body: "Pick whichever fits your needs, individual files or one combined figure, and download. You're all set." },
];
}

// Export page: figures (single or assembled), CSV tables and the analysis report.
function ExportPage({ cfg: baseCfg, cutoff, onBack, onRestart, tourOpen, onCloseTour }) {
  const journalGuide = "generic";
  const [exportWarning, setExportWarning] = useState(null);

  const syncCtx = useContext(ViewSyncCtx);
  const sync = syncCtx?.view || {};
  const setSync = syncCtx?.setView || (() => {});
  const cfg = useMemo(() => ({ ...baseCfg, __view: { ...sync, imp: cutoff?.n ?? sync.imp } }), [baseCfg, sync, cutoff]);
  const isBinary = cfg.task === "binary";
  const [asmBoxRef, asmBoxW] = useElementWidth();
  const selCfg = useMemo(() => (baseCfg.mode === "panel" && sync.panelSel != null ? { ...baseCfg, __panelSel: sync.panelSel } : baseCfg), [baseCfg, sync.panelSel]);
  const raw = useMemo(() => getResults(selCfg), [selCfg]);
  const repRun = raw.repIdx;
  const runIdx = sync.run ?? repRun;
  const res = useMemo(() => ({ perModel: projectRun(raw.perModel, runIdx) }), [raw, runIdx]);
  const isSetCmpNT = !isBinary && cfg.mode === "compare_sets";
  const ntCmp = useMemo(() => (isSetCmpNT ? getTaskSetComparison(baseCfg) : null), [baseCfg, isSetCmpNT]);
  const setCmp = useMemo(() => (isBinary && cfg.mode === "compare_sets" ? getSetComparison(baseCfg) : null), [baseCfg, isBinary]);
  const mcRaw = useMemo(() => (cfg.task === "multiclass" && !isSetCmpNT ? getMulticlass(selCfg) : null), [selCfg, isSetCmpNT]);
  const svRaw = useMemo(() => (cfg.task === "survival" && !isSetCmpNT ? getSurvival(selCfg) : null), [selCfg, isSetCmpNT]);
  const mc = useMemo(() => (mcRaw && sync.run != null ? mcAtRun(mcRaw, sync.run) : mcRaw), [mcRaw, sync.run]);
  const sv = useMemo(() => (svRaw && sync.run != null ? svAtRun(svRaw, sync.run) : svRaw), [svRaw, sync.run]);

  const runModels = mcRaw?.perModel || svRaw?.models || (cfg.mode !== "compare_sets" ? raw.perModel : []);
  const runRep = (mcRaw || svRaw || (cfg.mode !== "compare_sets" ? raw : null))?.repIdx ?? 0;
  const runSeed = sync.run != null && sync.run !== runRep ? runModels[0]?.perseed?.[sync.run]?.seed : null;
  const isSetCmp = cfg.mode === "compare_sets";
  const setAcfg = { ...cfg, mode: "single", featureSet: "A", selectedFeatures: cfg.setA };
  const setBcfg = { ...cfg, mode: "single", featureSet: "B", selectedFeatures: cfg.setB };
  const labA = cfg.setALabel || "Set A", labB = cfg.setBLabel || "Set B";
  const ex = exampleFor(baseCfg);

  const [qcTick, setQcTick] = useState(0);
  const tdTick = useTdRocTick();
  useEffect(() => {
    if (!ex || qcReady(ex)) return undefined;
    let alive = true;
    precomputeQC(ex, baseCfg.task).finally(() => { if (alive) setQcTick((k) => k + 1); });
    return () => { alive = false; };
  }, [ex, baseCfg.task]);
  const qcFigs = useMemo(() => qcFigures(baseCfg, ex), [baseCfg, ex, qcTick]);
  const figs = useMemo(() => [...qcFigs, ...(() => {
    if (isSetCmp) {
      const comp = isBinary ? figureList(cfg, res, setCmp) : setComparisonFigures(cfg, ntCmp);
      return [...comp, ...tagFigs(fullFigsFor(setAcfg), labA), ...tagFigs(fullFigsFor(setBcfg), labB)];
    }
    const shown = cfg.task === "multiclass" ? multiclassFigures(cfg, mc) : cfg.task === "survival" ? survivalFigures(cfg, sv) : figureList(cfg, res, setCmp);
    return withRecommendedPanel(cfg, shown);
  })()], [qcFigs, cfg, res, setCmp, mc, sv, ntCmp, isSetCmp, isBinary, tdTick]);
  const refs = useRef({});

  const fileBase = useMemo(() => exportBase(), []);
  const fileName = (item) => [fileBase, item].filter(Boolean).join("_");
  const bundleName = (item) => [fileBase, runFileTag(cfg), item].filter(Boolean).join("_");
  const csvItem = (name) => String(name).split("_").map(fnPart).filter(Boolean).join("_");
  const csv = (name, headers, rows) => downloadCSV(`${fileName(csvItem(name))}.csv`, headers, rows);
  const setCsv = (tag) => (name, headers, rows) => csv(`${slug(tag)}_${name}`, headers, rows);
  const tagCsvs = (arr, tag) => arr.map((b) => ({
    ...b,
    label: `${tag} - ${b.label}`,
    name: b.name ? `${slug(tag)}_${b.name}` : b.name,
  }));
  const csvs = isSetCmp
    ? [...(isBinary ? csvList(cfg, res, setCmp, csv, raw) : setComparisonCsvs(cfg, ntCmp, csv)),
      ...tagCsvs(fullCsvsFor(setAcfg, setCsv(labA)), labA), ...tagCsvs(fullCsvsFor(setBcfg, setCsv(labB)), labB)]
    : isBinary ? csvList(cfg, res, setCmp, csv, raw) : newTaskCsvs(cfg, mc, sv, csv);
  {
    const headers = ["Item", "Topic", "Status", "Where in the report / what to add"], rows = tripodRows(cfg);
    csvs.push({ label: "TRIPOD+AI checklist", name: "tripod_ai_checklist", headers, rows, onClick: () => csv("tripod_ai_checklist", headers, rows) });
  }
  const tableSection = (b) => {
    const label = b.label.toLowerCase();
    if (/importance|shap|lime|consensus|hazard/.test(label)) return "Feature attribution";
    if (/seed|repeat|wilcoxon|set comparison|feature-set/.test(label)) return "Validation and comparisons";
    if (/tripod/.test(label)) return "Reporting";
    return "Performance summaries";
  };
  const csvGroups = csvs.reduce((acc, b) => {
    const section = tableSection(b);
    const group = acc.find((g) => g.section === section);
    if (group) group.items.push(b);
    else acc.push({ section, items: [b] });
    return acc;
  }, []);
  const dlAllTables = () => {
    const files = csvs
      .filter((b) => b.name && b.headers && b.rows)
      .map((b) => ({
        name: `${fileName(csvItem(b.name))}.csv`,
        content: toCSV(b.headers, b.rows),
      }));
    if (!files.length) return;
    downloadZip(`${bundleName("tables")}.zip`, files);
  };

  const defaultTitle = isSetCmpNT
    ? `${cfg.setALabel || "Set A"} vs ${cfg.setBLabel || "Set B"}`
    : cfg.task === "survival"
      ? "Time-to-event prediction"
      : cfg.task === "multiclass"
        ? "Multiclass classification"
        : (cfg.pos && cfg.neg ? `${cfg.pos} vs ${cfg.neg}` : "Classification");
  const reportBase = bundleName("report");
  const reportTitle = `${APP_NAME} Modeling Report`;
  const reportFigureDefaults = { wIn: 6.5, dpi: 300, titleSize: 18, bg: "#ffffff" };
  const reportFiguresMarkdown = async () => {
    const lines = [];
    if (runSeed != null) lines.push(`These figures show the run with seed ${runSeed}, selected on the Results page, rather than the representative run.`, "");
    let n = 0;
    for (const f of figs) {
      const el = refs.current[f.id];
      if (!el?.querySelector?.("svg")) continue;
      const title = f.titleDefault || f.label || defaultTitle;
      try {
        const canvas = await figureToCanvas(el, {
          title,
          wIn: reportFigureDefaults.wIn,
          dpi: reportFigureDefaults.dpi,
          cols: 1,
          titleSize: reportFigureDefaults.titleSize,
          bg: reportFigureDefaults.bg,
        });
        lines.push(`#### Figure ${n + 1}. ${f.label}`, "");
        lines.push(`![Figure ${n + 1}. ${f.label}](${canvas.toDataURL("image/png")})`, "");
        n += 1;
      } catch { }
    }
    if (!n) return "";
    lines.push(`All figures were rendered from the export page using the default report plot settings (${reportFigureDefaults.wIn} in wide, ${reportFigureDefaults.dpi} DPI, and a white background).`, "");
    return lines.join("\n");
  };
  const buildReportMd = async () => {
    const figuresMd = await reportFiguresMarkdown();
    return withContents(reproReport(cfg, res, setCmp, ex, { mc, sv, ntCmp, raw, journalGuide, cutoff, figuresMd }));
  };
  const dlReportHtml = async () => saveBlob(
    new Blob([mdToHtml(await buildReportMd(), reportTitle, { favicon: await appIconDataUrl() })], { type: "text/html;charset=utf-8" }), `${reportBase}.html`);
  const dlReportPdf = async () => {
    try {
      saveBlob(await mdToPdfBlob(await buildReportMd(), reportTitle), `${reportBase}.pdf`);
    } catch (err) {
      setExportWarning(`Could not export the PDF report: ${err?.message || "unknown browser error"}.`);
    }
  };

  const EASYPUBPLOT_URL = "https://pharmaco-omicslab.shinyapps.io/EasyPubPlot";
  const dlForPubPlot = () => {
    if (isSetCmpNT && ntCmp) {
      const rows = ntCmp.rows.flatMap((r) => [
        ...r.A.map((v, i) => [r.model, ntCmp.setA.label, i + 1, ntCmp.metric, v]),
        ...r.B.map((v, i) => [r.model, ntCmp.setB.label, i + 1, ntCmp.metric, v]),
      ]);
      csv("for_easypubplot", ["Model", "Set", "Seed", "Metric", "Value"], rows);
    } else if (cfg.task === "multiclass" && mc) {
      const rows = mc.perModel.flatMap((m) => m.perseed.flatMap((p) =>
        [["MacroAUC", p.macroAuc], ["BalancedAccuracy", p.balAcc], ["MacroF1", p.macroF1]]
          .map(([k, v]) => [m.name, p.seed, k, v])));
      csv("for_easypubplot", ["Model", "Seed", "Metric", "Value"], rows);
    } else if (cfg.task === "survival" && sv) {
      const rows = sv.models.flatMap((m) => m.perseed.flatMap((p) =>
        [["C_index", p.cIndex], ["IntegratedBrierScore", p.ibs]].map(([k, v]) => [m.name, p.seed, k, v])));
      csv("for_easypubplot", ["Model", "Seed", "Metric", "Value"], rows);
    } else if (cfg.mode === "compare_sets" && setCmp) {
      const rows = setCmp.rows.flatMap((r) => [
        ...r.perseedA.map((p, i) => [r.model, cfg.setALabel, p.seed ?? i + 1, "AUC", p.auc]),
        ...r.perseedB.map((p, i) => [r.model, cfg.setBLabel, p.seed ?? i + 1, "AUC", p.auc]),
      ]);
      csv("for_easypubplot", ["Model", "Set", "Seed", "Metric", "Value"], rows);
    } else {
      const rows = raw.perModel.flatMap((m) =>
        m.perseed.flatMap((p) => [["AUC", p.auc], ["BalancedAccuracy", p.bal], ["Sensitivity", p.sen], ["Specificity", p.spe]]
          .map(([k, v]) => [m.name, p.seed, k, v])));
      csv("for_easypubplot", ["Model", "Seed", "Metric", "Value"], rows);
    }
    if (typeof window !== "undefined") window.open(EASYPUBPLOT_URL, "_blank", "noopener,noreferrer");
  };

  const [mode, setMode] = useState("single");
  const [def, setDef] = useState({ fmt: "png", dpiMode: "300", dpiCustom: 300, wIn: 6.5, titleSize: 18, bg: "transparent", bgColor: "#f8fafc" });
  const [figSt, setFigSt] = useState({});

  const titleOf = (id) => figs.find((f) => f.id === id)?.titleDefault || defaultTitle;
  const cardOf = (id) => figSt[id] || { title: def.noTitle ? "" : titleOf(id), ...def, sel: true };
  const upFig = (id, patch) => setFigSt((s) => ({ ...s, [id]: { ...cardOf(id), ...patch } }));
  const applyDefaults = () => setFigSt((s) => Object.fromEntries(figs.map((f) => [f.id, { ...cardOf(f.id), title: def.noTitle ? "" : cardOf(f.id).title || titleOf(f.id), fmt: def.fmt, dpiMode: def.dpiMode, dpiCustom: def.dpiCustom, wIn: def.wIn, titleSize: def.titleSize, bg: def.bg }])));
  const bgValue = (c) => (c.bg === "transparent" ? "transparent" : "#ffffff");
  const [panelOrder, setPanelOrder] = useState([]);
  const ordered = useMemo(() => {
    const byId = new Map(figs.map((f) => [f.id, f]));
    return [...panelOrder.filter((id) => byId.has(id)).map((id) => byId.get(id)), ...figs.filter((f) => !panelOrder.includes(f.id))];
  }, [figs, panelOrder]);
  const selected = ordered.filter((f) => cardOf(f.id).sel);
  const setSelMany = (items, val) => setFigSt((s) => {
    const n = { ...s };
    items.forEach((f) => { n[f.id] = { ...(s[f.id] || cardOf(f.id)), sel: val }; });
    return n;
  });

  const [asm, setAsm] = useState({
    title: defaultTitle, fmt: "png", dpiMode: "300", dpiCustom: 300, wIn: 6.8, cols: 1,
    gapIn: 0.12, padIn: 0.15, border: false, borderW: 1, borderColor: "#334155",
    labels: true, labelPos: "top", labelSize: 16, bg: "transparent", bgColor: "#f8fafc", titleSize: 18,
    maxPanelIn: 10, joinDir: "row",
  });
  const upAsm = (p) => setAsm((s) => ({ ...s, ...p }));
  const asmOpts = (dpi) => ({
    title: asm.title || undefined, titleSize: +asm.titleSize || 18, wIn: +asm.wIn, dpi, cols: +asm.cols,
    gapIn: +asm.gapIn, padIn: +asm.padIn,
    border: asm.border ? { width: +asm.borderW, color: asm.borderColor } : null,
    labels: asm.labels ? { position: asm.labelPos, size: +asm.labelSize, color: "#0f172a" } : null,
    bg: asm.bg === "transparent" ? "transparent" : "#ffffff",
    maxPanelIn: Math.min(+asm.maxPanelIn || 10, MAX_PANEL_IN),
  });

  const panelsOf = (list) => {
    const out = [];
    list.forEach((f) => { if (cardOf(f.id).join && out.length) out[out.length - 1].fs.push(f); else out.push({ fs: [f] }); });
    return out;
  };
  const selectedParts = () => panelsOf(selected.filter((f) => refs.current[f.id]?.querySelector("svg"))).map(({ fs }) => {
    const per = fs.map((f) => [...refs.current[f.id].querySelectorAll("svg")]);
    return { f: fs[0], fs, cols: asm.joinDir === "stack" ? [per.flat()] : per, span: cardOf(fs[0].id).span, pos: cardOf(fs[0].id).pos, label: cardOf(fs[0].id).letter };
  });
  const selectedSvgs = () => selectedParts().map((p) => ({ cols: p.cols, span: p.span, pos: p.pos, label: p.label }));
  // Typed panel letter of a plot (empty restores the automatic letter). It does not change the layout.
  const setLetter = (id, v) => upFig(id, { letter: v ? v.slice(0, 4) : undefined });
  const lettered = selected.some((f) => cardOf(f.id).letter);
  const resetLetters = () => setFigSt((st) => Object.fromEntries(Object.entries(st).map(([id, v]) => [id, { ...v, letter: undefined }])));
  // Moves or resizes the panel at index i of the combined figure (stored on its first plot). The other panels keep
  // their places, except those in the way, which move to the free space.
  const setPlace = (i, to) => {
    const parts = selectedParts(), cells = previewLayout?.cells || [];
    const hit = (c) => c.row < to.row + to.r && to.row < c.row + c.rs && c.col < to.col + to.c && to.col < c.col + c.cs;
    setFigSt((st) => {
      const n = { ...st };
      parts.forEach((p, j) => {
        const cell = cells.find((c) => c.i === j);
        const cur = n[p.f.id] || cardOf(p.f.id);
        if (j === i) n[p.f.id] = { ...cur, span: to.c > 1 || to.r > 1 ? { c: to.c, r: to.r } : undefined, pos: { row: to.row, col: to.col, t: Date.now() } };
        else if (cell) n[p.f.id] = { ...cur, pos: hit(cell) ? undefined : { row: cell.row, col: cell.col, t: cur.pos?.t || 0 } };
      });
      return n;
    });
  };
  const spanned = selected.some((f) => cardOf(f.id).span || cardOf(f.id).pos);
  const resetSpans = () => setFigSt((st) => Object.fromEntries(Object.entries(st).map(([id, v]) => [id, { ...v, span: undefined, pos: undefined }])));
  // Picks the column count and panel spans with the least white space and similar text sizes that fit a page, keeping the panel order.
  const applySmartLayout = () => {
    const parts = selectedParts();
    const best = smartLayout(parts.map((p) => ({ cols: p.cols })), asmOpts(150));
    if (!best) return;
    upAsm({ cols: best.cols });
    setFigSt((st) => {
      const n = Object.fromEntries(Object.entries(st).map(([id, v]) => [id, { ...v, span: undefined, pos: undefined }]));
      parts.forEach((p, i) => { const sp = best.spans[i]; if (sp.c > 1 || sp.r > 1) n[p.f.id] = { ...(n[p.f.id] || cardOf(p.f.id)), span: sp }; });
      return n;
    });
  };

  const shortenHint = (f) => {
    const id = f.id;
    if (id === "qc_box") return "exclude it from the combined figure";
    if (/^(imp|impA|impB)_/.test(id)) return "show fewer top features on the Results page (Importance tab), or exclude it";
    if (/^shap_/.test(id)) return "show fewer top features on the Results page (SHAP tab), or exclude it";
    if (/^lime_/.test(id)) return "explain fewer top features on the Results page (LIME tab), or exclude it";
    if (id === "hr") return "show fewer predictors on the Results page (Hazard ratios tab), or exclude it";
    return "exclude it, or use more columns (narrower panels are shorter)";
  };
  const tooTallMsg = (e) => {
    const parts = selectedParts();
    return {
      title: `${e.panels.length === 1 ? "A plot is" : `${e.panels.length} plots are`} taller than ${(+e.limitIn).toFixed(1)} in`,
      body: (
        <div>
          <p>The combined figure is not built, so no plot is squeezed. Raise the maximum panel height, or:</p>
          <ul className="mt-2 list-disc space-y-1 pl-5">
            {e.panels.map(({ index, heightIn }) => {
              const part = parts[index];
              const f = part?.f;
              return f ? <li key={f.id}><b>{part.fs.map((x) => x.label).join(" + ")}</b> ({heightIn.toFixed(1)} in): {part.fs.length > 1 ? "show these plots side by side, or split the panel" : shortenHint(f)}.</li> : null;
            })}
          </ul>
        </div>
      ),
    };
  };
  const tooLargeMsg = (e) => `The combined figure is too large for the browser to draw with ${asm.cols} column${+asm.cols === 1 ? "" : "s"}. ${e.suggestCols ? `Try ${e.suggestCols} or more columns` : "Try more columns"}, a lower resolution, or fewer plots.`;

  const figOpts = (f) => {
    const c = cardOf(f.id);
    return { format: c.fmt, title: c.title || undefined, titleSize: +c.titleSize || 18, wIn: +c.wIn || 6.5, dpi: dpiValue(c), cols: 1, bg: bgValue(c) };
  };
  const dlOne = async (f) => {
    try {
      await downloadFigure(refs.current[f.id], { ...figOpts(f), filename: bundleName(exportItem(f.label)) });
    } catch (e) { setExportWarning("Could not render this figure."); }
  };

  const dlAllSingle = async () => {
    const files = [], used = new Set(), failed = [];
    for (const f of figs) {
      const el = refs.current[f.id];
      if (!el?.querySelector?.("svg")) continue;
      try {
        const { blob, ext } = await figureFile(el, figOpts(f));
        let name = `${bundleName(exportItem(f.label))}.${ext}`;
        for (let k = 2; used.has(name); k++) name = `${bundleName(exportItem(f.label))}-${k}.${ext}`;
        used.add(name);
        files.push({ name, content: new Uint8Array(await blob.arrayBuffer()) });
      } catch { failed.push(f.label); }
    }
    if (files.length) downloadZip(`${bundleName("figures")}.zip`, files);
    if (failed.length) setExportWarning(`Could not render: ${failed.join(", ")}.`);
  };
  const dlAssembly = async () => {
    const svgs = selectedSvgs();
    if (!svgs.length) return;
    try {
      await downloadAssembly(svgs, {
        ...asmOpts(dpiValue(asm)), format: asm.fmt,
        filename: bundleName(asm.title ? `figure-panel_${fnPart(asm.title)}` : "figure-panel")
      });
    } catch (e) { setExportWarning(e instanceof PanelTooTallError ? tooTallMsg(e) : e instanceof FigureTooLargeError ? tooLargeMsg(e) : "Could not build the figure."); }
  };

  const [preview, setPreview] = useState(null);
  const [previewLayout, setPreviewLayout] = useState(null);
  const [previewErr, setPreviewErr] = useState(null);
  useEffect(() => {
    if (mode !== "stacked") return;
    let cancelled = false;
    const t = setTimeout(async () => {
      try {
        const svgs = selectedSvgs();
        if (!svgs.length) { setPreview(null); setPreviewErr(null); return; }
        const canvas = await assembleCanvas(svgs, asmOpts(150));
        if (!cancelled) { setPreview(canvas.toDataURL("image/png")); setPreviewLayout(canvas.layout); setPreviewErr(null); }
      } catch (e) { if (!cancelled) { setPreview(null); setPreviewErr(e instanceof PanelTooTallError ? tooTallMsg(e) : e instanceof FigureTooLargeError ? tooLargeMsg(e) : "Could not draw the preview."); } }
    }, 600);
    return () => { cancelled = true; clearTimeout(t); };
  }, [mode, asm, figSt, figs, panelOrder, journalGuide]);

  const ModeCard = ({ v, icon, title, desc }) => (
    <button onClick={() => setMode(v)}
      className={`flex items-center gap-3 rounded-xl border p-4 text-left transition-all duration-200 hover:-translate-y-0.5 hover:shadow-card ${mode === v ? "border-brand bg-brand-50/60 ring-2 ring-brand/20" : "border-slate-200 bg-white hover:border-brand/40"}`}>
      <span className={`grid h-10 w-10 shrink-0 place-items-center rounded-lg ${mode === v ? "bg-brand text-white" : "bg-slate-100 text-ink-soft"}`}>{icon}</span>
      <span>
        <span className="flex items-center gap-2 font-semibold text-ink">{title}{mode === v && <span className="rounded-full bg-brand px-2 py-0.5 text-[10px] font-bold text-white">Selected</span>}</span>
        <span className="mt-0.5 block text-sm text-ink-soft">{desc}</span>
      </span>
    </button>
  );

  const exportTour = useMemo(() => exportTourSteps(cfg, csvs.length, setMode), [csvs.length, cfg]);

  return (
    <PaletteCtx.Provider value={null}>
    <div className="mx-auto max-w-5xl">
      <Button variant="ghost" size="sm" onClick={onBack} className="mb-3"><ArrowLeft size={14} /> Back to results</Button>
      <h2 className="text-2xl font-bold text-ink">Export figures &amp; data</h2>
      <p className="mt-1 text-[15px] text-ink-soft">First, choose how you want to export. Then customize the settings and download.</p>
      {runSeed != null && (
        <div className="mt-3 flex items-start gap-2 rounded-lg border border-brand-100 bg-brand-50/60 px-3 py-2 text-xs text-brand-700">
          <Lightbulb size={14} className="mt-0.5 shrink-0" />
          <div>
            Figures and tables use <b>seed {runSeed}</b>, the run you selected on the Results page, not the representative run.{" "}
            <button onClick={() => sync && setSync((st) => ({ ...st, run: runRep }))} className="font-semibold underline-offset-2 hover:underline">Use the representative run</button>
          </div>
        </div>
      )}

      <div data-tour="export-mode" className="mt-4 grid gap-3 sm:grid-cols-2">
        <ModeCard v="single" icon={<Images size={20} />} title="Download plots individually"
          desc="Save each plot as its own file, one ROC curve, one importance chart, etc." />
        <ModeCard v="stacked" icon={<Layers size={20} />} title="Combine into one figure"
          desc="Arrange several plots into a single multi-panel figure (with panel labels A, B, C…)." />
      </div>

      {mode === "stacked" && (
        <div className="mt-2 text-xs text-ink-faint">
          Adapted from <b>EasyFigAssembler</b>, a web application to assemble individual image panels into publication-quality composite figures. Try it at{" "}
          <a href="https://easyverse.app/easyfig/" target="_blank" rel="noopener noreferrer"
            className="font-semibold text-brand-700 underline-offset-2 hover:underline">easyverse.app/easyfig →</a>
        </div>
      )}

      {mode === "single" && (
        <CollapsibleCard title="Default export settings" tour="export-settings" className="mt-5"
          right={<div className="flex gap-2" data-tour="export-single-actions">
            <Button size="sm" variant="outline" onClick={applyDefaults}>Apply to all</Button>
            <LoadingButton size="sm" onClick={dlAllSingle} loadingLabel={`Preparing ${figs.length} figures…`}><ImageIcon size={14} /> Download all ({figs.length}) · ZIP</LoadingButton>
          </div>}>
          <div className="grid gap-x-6 gap-y-4 sm:grid-cols-2" data-tour="export-single-format"><FormatControls st={def} up={(p) => setDef({ ...def, ...p })} titleToggle /></div>
        </CollapsibleCard>
      )}

      {mode === "stacked" && (
        <div className="mt-5 space-y-4" data-tour="export-settings">
          <CollapsibleCard title="Figure layout" tour="export-layout" bodyClass="p-4">
            <div className="grid gap-x-6 gap-y-4 sm:grid-cols-2 lg:grid-cols-4">
                <div data-tour="export-title"><Field label="Title">
                  <input className="h-9 w-full rounded-lg border border-slate-300 px-3 text-sm"
                    placeholder={`${cfg.pos} vs ${cfg.neg}`} value={asm.title} onChange={(e) => upAsm({ title: e.target.value })} />
                </Field></div>
                <Field label="Columns">
                  <div className="flex items-center gap-1.5">
                    {[1, 2, 3].map((n) => <Toggle key={n} selected={+asm.cols === n} onClick={() => upAsm({ cols: n })}>{n}</Toggle>)}
                    <input type="number" min={1} max={12} value={asm.cols}
                      onChange={(e) => upAsm({ cols: Math.max(1, Math.min(12, +e.target.value || 1)) })}
                      className="h-8 w-16 rounded-lg border border-slate-300 px-2 text-sm" />
                  </div>
                  <div className="mt-2 flex flex-wrap items-center gap-2" data-tour="export-smart">
                    <Button size="sm" variant="ghost" onClick={applySmartLayout} disabled={!selected.length}><Wand2 size={14} /> Smart layout</Button>
                    {spanned && <Button size="sm" variant="ghost" onClick={resetSpans}><RotateCcw size={13} /> Reset layout</Button>}
                    {lettered && <Button size="sm" variant="ghost" onClick={resetLetters}><RotateCcw size={13} /> Reset letters</Button>}
                  </div>
                </Field>
                <Field label={`Maximum panel height: ${(+asm.maxPanelIn).toFixed(2)} in (${Math.round(+asm.maxPanelIn * 25.4)} mm)`}
                  hint="For each plot: a plot taller than this is not shrunk to fit, and you are told which one.">
                  <RangeSlider min={2} max={MAX_PANEL_IN} step={0.25} value={asm.maxPanelIn} onChange={(e) => upAsm({ maxPanelIn: Math.min(+e.target.value, MAX_PANEL_IN) })} />
                </Field>
                <Field label={`Spacing between panels: ${(+asm.gapIn).toFixed(2)} in`}>
                  <RangeSlider min={0} max={0.6} step={0.02} value={asm.gapIn} onChange={(e) => upAsm({ gapIn: e.target.value })} />
                </Field>
                <Field label={`Outer margin: ${(+asm.padIn).toFixed(2)} in`}>
                  <RangeSlider min={0} max={0.6} step={0.02} value={asm.padIn} onChange={(e) => upAsm({ padIn: e.target.value })} />
                </Field>
                <div>
                  <label className="flex items-center gap-2 text-sm font-semibold text-ink">
                    <input type="checkbox" checked={asm.border} onChange={(e) => upAsm({ border: e.target.checked })} className="h-4 w-4 accent-[#1E40AF]" /> Panel border
                  </label>
                  {asm.border && (
                    <div className="mt-2 flex items-center gap-2">
                      <RangeSlider min={0.5} max={4} step={0.5} value={asm.borderW} className="flex-1" onChange={(e) => upAsm({ borderW: e.target.value })} />
                      <span className="tnum w-8 text-xs text-ink-faint">{(+asm.borderW).toFixed(1)}pt</span>
                      <input type="color" value={asm.borderColor} onChange={(e) => upAsm({ borderColor: e.target.value })} className="h-7 w-8 rounded border border-slate-300" />
                    </div>
                  )}
                </div>
                <div>
                  <label className="flex items-center gap-2 text-sm font-semibold text-ink">
                    <input type="checkbox" checked={asm.labels} onChange={(e) => upAsm({ labels: e.target.checked })} className="h-4 w-4 accent-[#1E40AF]" /> Panel labels (A, B, C…)
                  </label>
                  {asm.labels && (
                    <div className="mt-2 flex flex-wrap items-center gap-2">
                      <Toggle selected={asm.labelPos === "top"} onClick={() => upAsm({ labelPos: "top" })}>Above</Toggle>
                      <Toggle selected={asm.labelPos === "overlay"} onClick={() => upAsm({ labelPos: "overlay" })}>Corner</Toggle>
                      <RangeSlider min={10} max={28} step={1} value={asm.labelSize} className="min-w-[120px] flex-1" onChange={(e) => upAsm({ labelSize: e.target.value })} />
                      <span className="tnum w-8 text-xs text-ink-faint">{asm.labelSize}pt</span>
                    </div>
                  )}
                </div>
                <div data-tour="export-joindir"><Field label="Plots sharing a panel" hint="Join plots under one letter with the group button in Panels.">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <Toggle selected={asm.joinDir !== "stack"} onClick={() => upAsm({ joinDir: "row" })}>Side by side</Toggle>
                    <Toggle selected={asm.joinDir === "stack"} onClick={() => upAsm({ joinDir: "stack" })}>Stacked</Toggle>
                  </div>
                </Field></div>
                <Field label="Background" hint="Fills the whole figure: margins, gaps, title and behind every panel. Transparent works for PNG/TIFF.">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <Toggle selected={asm.bg === "transparent"} onClick={() => upAsm({ bg: "transparent" })}>Transparent</Toggle>
                    <Toggle selected={asm.bg === "white"} onClick={() => upAsm({ bg: "white" })}>White</Toggle>
                  </div>
                </Field>
            </div>
            <div className="mt-4 grid gap-x-6 gap-y-4 border-t border-slate-100 pt-4 sm:grid-cols-2 lg:grid-cols-[auto_auto_minmax(0,1fr)_minmax(0,1fr)]" data-tour="export-format"><FormatControls st={asm} up={upAsm} hideBg /></div>
          </CollapsibleCard>

          <div className="grid items-start gap-4 lg:grid-cols-[360px_minmax(0,1fr)]">
            <CollapsibleCard title="Panels" tour="export-picker"
              right={<span className="flex gap-3 text-xs">
                <button onClick={() => setSelMany(figs, true)} className="font-medium text-brand-700 hover:underline">All</button>
                <button onClick={() => setSelMany(figs, false)} className="font-medium text-brand-700 hover:underline">None</button>
              </span>}>
              <p className="mb-2 text-xs text-ink-faint">Tick a group, or open it to pick single plots. Drag a group, or a plot inside it, to change the order (or Alt + ↑ / ↓). <Group size={11} className="inline" /> puts plots under one letter.</p>
              <PanelGroupList items={ordered} isSel={(id) => cardOf(id).sel} isJoined={(id) => !!cardOf(id).join} onToggle={(id) => upFig(id, { sel: !cardOf(id).sel })}
                onSetMany={setSelMany} onReorder={setPanelOrder} letterFor={(id) => cardOf(id).letter} onLetter={setLetter}
                onJoin={(ids, val) => setFigSt((st) => { const n = { ...st }; ids.forEach((id) => { n[id] = { ...(st[id] || cardOf(id)), join: val }; }); return n; })} />
            </CollapsibleCard>

            <CollapsibleCard title="Preview" tour="export-preview" className="lg:sticky lg:top-4"
              right={<LoadingButton size="sm" onClick={dlAssembly} disabled={!selected.length} loadingLabel={`Preparing ${asm.fmt.toUpperCase()}…`}><ImageIcon size={14} /> Download {asm.fmt.toUpperCase()}</LoadingButton>}>
              <div ref={asmBoxRef} className="grid max-h-[640px] min-h-[280px] overflow-auto overscroll-contain rounded-lg bg-slate-100 p-3" data-scroll-preview>
                {preview ? (
                  <div className="relative m-auto" style={{ width: `${previewWidth((+asm.wIn || 6.8) * 96, asmBoxW)}px` }}>
                    <img src={preview} alt="Figure preview" className="block h-auto w-full max-w-none bg-white shadow-sm" />
                    <SpanOverlay layout={previewLayout} onPlace={setPlace} />
                  </div>
                )
                  : previewErr ? (typeof previewErr === "object"
                    ? <div className="m-auto max-w-md rounded-lg border border-amber-200 bg-amber-50 p-3 text-sm text-amber-800"><div className="mb-1 font-semibold">{previewErr.title}</div>{previewErr.body}</div>
                    : <span className="m-auto max-w-md text-center text-sm text-amber-700">{previewErr}</span>)
                    : <span className="m-auto text-sm text-ink-faint">Tick plots under Panels to assemble a figure.</span>}
              </div>
              <div className="mt-2 text-xs text-ink-faint">{selected.length} of {figs.length} plots selected. Drag a panel to move it, or drag any of its corners to resize it. Double-click a corner to reset the size. To change a letter, click its badge under Panels. This does not move any panel.</div>
              {(() => { const ls = (previewLayout?.cells || []).map((c) => c.label); const dup = [...new Set(ls.filter((l, i) => ls.indexOf(l) !== i))]; return dup.length ? <div className="mt-1 text-xs font-medium text-amber-700">More than one panel has the letter {dup.join(", ")}.</div> : null; })()}
            </CollapsibleCard>
          </div>

          <div aria-hidden className="pointer-events-none fixed left-[-100000px] top-0 w-[620px]">
            {figs.map((f) => <div key={f.id} ref={(el) => (refs.current[f.id] = el)}>{f.node}</div>)}
          </div>
        </div>
      )}

      {mode === "single" && (
        <div className="mt-5 grid gap-4" data-tour="export-single-cards">
          {figs.map((f) => (
            <FigureCard key={f.id} f={f} card={cardOf(f.id)}
              onChange={(p) => upFig(f.id, p)} onDownload={() => dlOne(f)}
              registerRef={(el) => (refs.current[f.id] = el)} />
          ))}
        </div>
      )}

      {csvs.length > 0 && (
        <CollapsibleCard title="Data tables" tour="export-csv" className="mt-4"
          right={<LoadingButton size="sm" variant="outline" onClick={dlAllTables} loadingLabel="Preparing ZIP…"><FileDown size={14} /> Download all</LoadingButton>}>
          <div className="space-y-3">
            {csvGroups.map((g, i) => (
              <details key={g.section} open={i === 0} className="rounded-xl border border-slate-200 bg-slate-50/60">
                <summary className="cursor-pointer px-4 py-3 text-sm font-semibold text-ink">{g.section}</summary>
                <div className="flex flex-wrap gap-2 border-t border-slate-200 bg-white p-3">
                  {g.items.map((b) => (
                    <LoadingButton key={b.label} variant="outline" size="sm" onClick={b.onClick}><FileDown size={14} /> {b.label}</LoadingButton>
                  ))}
                </div>
              </details>
            ))}
          </div>
        </CollapsibleCard>
      )}

      <CollapsibleCard title="Final analysis report" tour="export-report" className="relative z-30 mt-4">
        <div className="text-sm text-ink-soft">A numbered final report with methods, guardrails, software versions, full configuration, author-ready Results placeholders, and the default plots embedded in the document.</div>
        <div className="mt-1.5 text-xs text-ink-faint">
          Adapted from <b>EasyTableOne</b>, a companion tool for publication-ready Table&nbsp;1 &amp; modeling reports. Try it at{" "}
          <a href="https://easyverse.app/easytableone" target="_blank" rel="noopener noreferrer"
            className="whitespace-nowrap font-semibold text-brand-700 underline-offset-2 hover:underline">easyverse.app/easytableone →</a>
        </div>
        <div className="mt-4 flex flex-wrap items-center gap-2">
          <LoadingButton size="sm" onClick={dlReportHtml} loadingLabel="Building report…"><FileDown size={14} /> HTML</LoadingButton>
          <LoadingButton size="sm" variant="subtle" onClick={dlReportPdf} loadingLabel="Building PDF…"><FileDown size={14} /> PDF</LoadingButton>
        </div>
      </CollapsibleCard>

      <CollapsibleCard title="Visualize in EasyPubPlot" tour="export-pubplot" className="mt-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="text-sm text-ink-soft">Export your results as a tidy CSV and continue in EasyPubPlot to build publication-ready plots.</div>
            <div className="mt-1 text-xs text-ink-faint">
              Adapted from <b>EasyPubPlot</b>, a coding-free web app to create publishable plots for scientific papers. Try it at{" "}
              <a href="https://pharmaco-omicslab.shinyapps.io/EasyPubPlot" target="_blank" rel="noopener noreferrer"
                className="font-semibold text-brand-700 underline-offset-2 hover:underline">EasyPubPlot →</a>
            </div>
          </div>
          <Button size="sm" onClick={dlForPubPlot}><ArrowRight size={14} /> Export &amp; open EasyPubPlot</Button>
        </div>
      </CollapsibleCard>

      <div className="mt-6 flex items-center justify-between">
        <Button variant="ghost" onClick={onBack}><ArrowLeft size={16} /> Back to results</Button>
        <Button variant="subtle" onClick={onRestart}><RotateCcw size={16} /> New analysis</Button>
      </div>
      <WarningDialog
        open={Boolean(exportWarning)}
        tone="blocking"
        title={exportWarning?.title || "Export failed"}
        cancelLabel="Close"
        onClose={() => setExportWarning(null)}
      >
        {exportWarning?.body || exportWarning}
      </WarningDialog>
      <Tour steps={exportTour} open={tourOpen} onClose={onCloseTour} />
    </div>
    </PaletteCtx.Provider>
  );
}

// ---- Result tabs ----

// CSV download buttons for a binary results tab.
function buildCsvButtons(tab, res, setCmp, cfg, csv) {
  const btns = [];
  if (tab === "perf") {
    btns.push({
      label: "Metrics", onClick: () =>
        csv("metrics", ["Model", "AUC", "AUPRC", "BalancedAccuracy", "Sensitivity", "Specificity"],
          res.perModel.map((m) => [m.name, m.auc, m.auprc, m.bal, m.sen, m.spe]))
    });
  }
  if (tab === "pr") {
    btns.push({
      label: "PR curve", onClick: () =>
        csv("precision_recall", ["Model", "Recall", "Precision"],
          res.perModel.flatMap((m) => binaryPrSeries(cfg, m)[0].pr.map(([r, p]) => [m.name, r, p])))
    });
  }
  if (tab === "imp") {
    if (cfg.mode === "compare_sets") {
      btns.push({
        label: "Importance", onClick: () =>
          csv("importance", ["Model", "Set", "Feature", "Score"],
            setCmp.rows.flatMap((r) => [
              ...(r.impA || []).map((f) => [r.model, cfg.setALabel, f.name, f.score]),
              ...(r.impB || []).map((f) => [r.model, cfg.setBLabel, f.name, f.score]),
            ]))
      });
    } else {
      btns.push({
        label: "Importance", onClick: () =>
          csv("importance", ["Model", "Feature", "Score"],
            res.perModel.flatMap((m) => m.importance.map((f) => [m.name, f.name, f.score])))
      });
    }
  }
  if (tab === "shap") {
    btns.push({
      label: "SHAP values", onClick: () =>
        csv("shap", ["Model", "Feature", "SampleIndex", "SHAP", "FeatureValueNorm"],
          res.perModel.flatMap((m) => (m.shap || []).flatMap((f) =>
            f.dots.map((d, i) => [m.name, f.name, i, d.x, d.v]))))
    });
  }
  if (tab === "consensus") {
    btns.push({
      label: "Consensus", onClick: () =>
        csv("consensus", ["ConsensusBiomarker"], consensusOf(res.perModel, viewN(cfg, "imp", defaultConsensusN(res.perModel)), consensusVoteThreshold(cfg, res.perModel.length)).consensus.map((f) => [f]))
    });
  }
  if (tab === "featset") {
    btns.push({
      label: "Wilcoxon", onClick: () =>
        csv("wilcoxon", ["Model", "NPairs", "MedianA", "MedianB", "Delta_AminusB", "W", "p"],
          setCmp.rows.map((r) => [r.model, r.nPairs, r.medA, r.medB, r.delta, r.W ?? "", r.p ?? ""]))
    });
    btns.push({
      label: "Per-seed AUC", onClick: () =>
        csv("perseed_auc", ["Model", "Set", "Seed", "AUC"],
          setCmp.rows.flatMap((r) => [
            ...r.A.map((v, i) => [r.model, cfg.setALabel, i + 1, v]),
            ...r.B.map((v, i) => [r.model, cfg.setBLabel, i + 1, v]),
          ]))
    });
  }
  return btns;
}

function panelGridCols(n) {
  if (n <= 1) return "grid-cols-1";
  if (n === 2) return "grid-cols-1 sm:grid-cols-2";
  if (n === 4) return "grid-cols-1 sm:grid-cols-2";
  return "grid-cols-1 sm:grid-cols-2 lg:grid-cols-3";
}
// ROC curve per model plus a metrics table.
function PerfTab({ res, figTitle, cfg }) {
  const n = res.perModel.length;
  const auprcOf = (m) => (cfg ? (m.auprc ?? 0) : null);
  return (
    <div>
      <div className={`grid ${panelGridCols(n)} justify-items-center gap-6`}>
        {res.perModel.map((m) => (
          <div key={m.id} className="w-full max-w-sm"><RocCurve auc={m.auc} aucSd={m.aucSd} points={m.roc} title={figTitle && n === 1 ? figTitle : m.name} /></div>
        ))}
      </div>
      <div className="mt-4 overflow-hidden rounded-xl border border-slate-200">
        <table className="w-full text-sm">
          <thead className="bg-slate-50 text-ink-soft"><tr>{[["Model"], ["AUC", "auc"], ...(cfg ? [["AUPRC", "auprc"]] : []), ["Balanced acc.", "bal"], ["Sensitivity", "sen"], ["Specificity", "spe"]].map(([h, key]) => (
            <th key={h} className="px-4 py-2 text-left font-semibold">
              <span className="inline-flex items-center gap-1">{h}{key && <InfoTip w={260}>{METRIC_HELP[key]}</InfoTip>}</span>
            </th>))}</tr></thead>
          <tbody className="tnum divide-y divide-slate-100">
            {res.perModel.map((m) => (
              <tr key={m.id}>
                <td className="px-4 py-2 font-semibold text-ink">{m.name}</td>
                <td className="px-4 py-2">{m.auc.toFixed(3)}{m.aucSd != null ? ` ± ${m.aucSd.toFixed(3)}` : ""}</td>
                {cfg && <td className="px-4 py-2">{auprcOf(m).toFixed(3)}{m.auprcSd != null ? ` ± ${m.auprcSd.toFixed(3)}` : ""}</td>}
                <td className="px-4 py-2">{m.bal.toFixed(3)}</td>
                <td className="px-4 py-2">{m.sen.toFixed(3)}</td><td className="px-4 py-2">{m.spe.toFixed(3)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

// Upper y-axis limit for a Brier score plot (at least 0.35).
function brierMax(points) {
  const mx = Math.max(0, ...(points || []).map((p) => p.b || 0));
  return mx <= 0.35 ? 0.35 : Math.ceil(mx * 20) / 20;
}

function binaryPrevalence(cfg) {
  const ex = exampleFor(cfg);
  const pos = ex?.counts?.[cfg.pos] ?? 0;
  const neg = ex?.counts?.[cfg.neg] ?? 0;
  return pos + neg ? pos / (pos + neg) : 0.5;
}

// Precision-recall series of a binary model for the positive class, with its prevalence baseline.
function binaryPrSeries(cfg, m) {
  const baseline = m.prevalence ?? binaryPrevalence(cfg);
  const ex = exampleFor(cfg);
  return [{ cls: cfg.pos, color: "#1E40AF", baseline, pr: m.pr || [], auprc: m.auprc ?? 0, auprcSd: m.auprcSd, auc: m.auc, support: ex?.counts?.[cfg.pos] ?? 0 }];
}
// Precision-recall curve per model.
function PrTabBinary({ res, cfg }) {
  const n = res.perModel.length;
  return (
    <div className={`grid ${panelGridCols(n)} justify-items-center gap-6`}>
      {res.perModel.map((m) => (
        <div key={m.id} className="w-full max-w-sm">
          {n > 1 && <div className="mb-1 text-center text-sm font-semibold text-brand-700">{m.name}</div>}
          <PrCurves series={binaryPrSeries(cfg, m)} />
        </div>
      ))}
    </div>
  );
}

// State for the shared importance cut-off, as a top-N count or a top percentage of features.
function useCutoff({ max, total, initialMode = "pct", initialPct = DEFAULT_IMPORTANCE_TOP_PCT, value, onChange }) {
  const base = total || max;
  const [mode, setMode] = useState(value?.mode || initialMode);
  const [pct, setPct] = useState(value?.pct ?? initialPct);
  const [n, setN] = useState(() => value?.n ?? Math.max(1, Math.min(max, Math.round(((value?.pct ?? initialPct) / 100) * base))));
  useEffect(() => {
    if (mode === "pct") setN(Math.max(1, Math.min(max, Math.round((pct / 100) * base))));
  }, [mode, pct, base, max]);

  useEffect(() => {
    onChange?.({ mode, pct, n });
  }, [mode, pct, n]);
  return { mode, setMode, pct, setPct, n, setN, base, max, total };
}
// Top N / Top % shared by the SHAP and LIME tabs, kept apart from the importance cut-off.
// Returns a control for TopNControl (n clamped to this tab's max) plus the raw state for copying.
function useExplainCut(max, total, init) {
  const [st, setSt] = useSyncedN("explainCut", { mode: "n", n: init, pct: DEFAULT_IMPORTANCE_TOP_PCT });
  const base = total || max;
  const n = Math.max(1, Math.min(max, st.mode === "pct" ? Math.round((st.pct / 100) * base) : st.n));
  const upd = (k) => (v) => setSt((o) => ({ ...o, [k]: v }));
  return { mode: st.mode, setMode: upd("mode"), pct: st.pct, setPct: upd("pct"), n, setN: upd("n"), max, state: st, set: setSt };
}

function CopyCutButton({ from, onClick }) {
  return (
    <button type="button" onClick={onClick} title={`Use the same Top N / Top % as ${from}`}
      className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-ink-soft hover:border-brand-300 hover:text-brand-700">
      <Copy size={13} /> Copy from {from}
    </button>
  );
}

// Copy button for the SHAP and LIME panels: takes the importance cut-off, if one is shown.
function CopyFromImportance({ impCut, explain }) {
  if (!impCut) return null;
  return <CopyCutButton from="Importance" onClick={() => explain.set({ mode: impCut.mode, pct: impCut.pct, n: impCut.n })} />;
}

// Copy button for the importance panel: takes the SHAP and LIME cut-off, when either is on.
function CopyFromExplain({ cfg, ctl }) {
  const [st] = useSyncedN("explainCut", null);
  if (!ctl || !(cfg?.shap || cfg?.lime)) return null;
  const name = cfg.shap && cfg.lime && cfg.task !== "survival" ? "SHAP / LIME" : cfg.shap ? "SHAP" : "LIME";
  const st0 = st || { mode: "n", n: Math.min(cfg.topK || 12, ctl.max), pct: DEFAULT_IMPORTANCE_TOP_PCT };
  return <CopyCutButton from={name} onClick={() => { ctl.setMode(st0.mode); ctl.setPct(st0.pct); if (st0.mode === "n") ctl.setN(Math.min(ctl.max, st0.n)); }} />;
}

// Top-N control that sets the number of features shown by count or by percentage; may be driven by useCutoff.
function TopNControl({ n, setN, max, total, label = "Top features to show", heading = "Importance threshold:", initialMode = "n", initialPct = DEFAULT_IMPORTANCE_TOP_PCT, onMeta, ctl, children }) {
  const [modeS, setModeS] = useState(initialMode);
  const [pctS, setPctS] = useState(initialPct);
  const controlled = !!ctl;
  const mode = controlled ? ctl.mode : modeS;
  const setMode = controlled ? ctl.setMode : setModeS;
  const pct = controlled ? ctl.pct : pctS;
  const setPct = controlled ? ctl.setPct : setPctS;
  const nv = controlled ? ctl.n : n;
  const setNv = controlled ? ctl.setN : setN;
  const base = total || max;

  useEffect(() => {
    if (!controlled && mode === "pct") setNv(Math.max(1, Math.min(max, Math.round((pct / 100) * base))));
  }, [mode, pct, base, max]);
  useEffect(() => {
    if (!controlled) onMeta?.({ mode, pct, n: nv, base });
  }, [mode, pct, nv, base]);
  return (
    <div className="mb-4 rounded-xl border border-slate-200 bg-slate-50/60 p-4">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-sm font-medium text-ink">{heading}</span>
          <Toggle selected={mode === "n"} onClick={() => setMode("n")}>Top N</Toggle>
          <Toggle selected={mode === "pct"} onClick={() => setMode("pct")}>Top %</Toggle>
        </div>
        {children}
      </div>
      {mode === "n" ? (
        <Field label={`${label}: ${nv}`}>
          <RangeSlider min={1} max={max} value={nv} onChange={(e) => setNv(+e.target.value)} />
        </Field>
      ) : (
        <Field label={`Top ${pct}% of features${total ? ` (≈ ${Math.max(1, Math.round((pct / 100) * base))} of ${base}${nv < Math.round((pct / 100) * base) ? `, showing ${nv} available` : ""})` : ` (${nv} shown)`}`}
          hint="Show the features whose importance ranks them in the top percentage.">
          <RangeSlider min={1} max={100} value={pct} onChange={(e) => setPct(+e.target.value)} />
        </Field>
      )}
    </div>
  );
}

// Hint suggesting SHAP or LIME when no explanation method was enabled.
function ExplainMoreHint({ cfg }) {
  if (cfg.shap || cfg.lime) return null;
  const opts = cfg.task === "binary" ? "SHAP or LIME" : "SHAP";
  return (
    <div className="mt-4 flex items-start gap-2 rounded-lg border border-brand-100 bg-brand-50/60 px-3 py-2 text-xs text-brand-700">
      <Lightbulb size={14} className="mt-0.5 shrink-0" />
      <div>Importance ranks the features. If you want to <b>explain how the model uses them</b>, meaning the direction and per-sample effect of each, go back to the <b>Explanations</b> step and turn on <b>{opts}</b>.</div>
    </div>
  );
}
// Feature importance per model with a top-N control.
function ImpTab({ res, cfg, ctl }) {
  const max = maxTopN(res.perModel);
  const local = useState(Math.min(cfg.topK || 12, max));
  const n = ctl ? ctl.n : local[0];
  const setN = ctl ? ctl.setN : local[1];
  return (
    <div>
      <TopNControl n={n} setN={setN} max={ctl ? ctl.max : max} total={(cfg.selectedFeatures || FEATURES_ALL).length} label="Features to show" ctl={ctl}>
        <CopyFromExplain cfg={cfg} ctl={ctl} />
      </TopNControl>
      <div className={res.perModel.length > 1 ? "grid gap-6 md:grid-cols-2" : ""}>
        {res.perModel.map((m) => (
          <div key={m.id}>
            <div className={`mb-2 font-semibold text-ink ${res.perModel.length > 1 ? "" : "text-center"}`}>{m.name}</div>
            <ImportanceBars items={m.importance} n={n} />
          </div>
        ))}
      </div>
      <ExplainMoreHint cfg={cfg} />
    </div>
  );
}

// Per-seed result at index idx (clamped), or an empty object.
const atSeed = (ps, idx) => (ps ? ps[Math.min(idx, ps.length - 1)] : null) || {};
// Feature importance per model, shown for set A and set B side by side.
function SetImpTab({ rows, cfg, idx = 0 }) {
  const items = rows.map((r) => ({ model: r.model, A: atSeed(r.perseedA, idx).imp || [], B: atSeed(r.perseedB, idx).imp || [] }));
  const max = Math.max(3, ...items.map((o) => Math.max(o.A.length, o.B.length, 3)));
  const [n, setN] = useSyncedN("setImp", Math.min(cfg.topK || 12, max));
  return (
    <div>
      <TopNControl n={n} setN={setN} max={max} total={Math.max((cfg.setA || []).length, (cfg.setB || []).length) || FEATURES_ALL.length} />
      <div className="grid gap-6 md:grid-cols-2">
        {items.map((o) => (
          <div key={o.model}>
            <div className="mb-2 font-semibold text-ink">{o.model}</div>
            <div className="grid gap-4">
              <div><div className="mb-1 text-xs font-semibold text-brand-700">{cfg.setALabel}</div><ImportanceBars items={o.A} n={n} color="#1E40AF" /></div>
              <div><div className="mb-1 text-xs font-semibold text-accent">{cfg.setBLabel}</div><ImportanceBars items={o.B} n={n} /></div>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

// SHAP beeswarm per model with a top-N control.
function ShapTab({ res, cfg, impCut }) {
  const maxN = Math.max(3, ...res.perModel.map((m) => (m.shap || []).length));
  const total = (cfg.selectedFeatures || FEATURES_ALL).length;
  const cut = useExplainCut(maxN, total, Math.min(cfg.topK || 12, maxN));
  const n = cut.n;
  return (
    <div>
      <TopNControl n={n} setN={cut.setN} max={maxN} total={total} label="Top features (SHAP)" heading={cfg.lime ? "SHAP / LIME threshold:" : "SHAP threshold:"} ctl={cut}>
        <CopyFromImportance impCut={impCut} explain={cut} />
      </TopNControl>
      <div className="grid gap-8">
        {res.perModel.map((m) => (
          <div key={m.id}>
            <div className="mb-2 font-semibold text-ink">{m.name} · SHAP</div>
            {m.shap && m.shap.length
              ? <div className="grid items-start gap-6 xl:grid-cols-2">
                  {m.shap[0].mean_abs != null && <div className="min-w-0"><ShapMeanBars rows={m.shap.slice(0, n)} label={`Mean |SHAP value| (${shapUnit("binary", m.id)}) for ${cfg.pos}`} {...SHAP_ROWS} /></div>}
                  <div className="min-w-0"><ShapBeeswarm rows={m.shap.slice(0, n)} unit={shapUnit("binary", m.id)} /></div>
                </div>
              : <div className="text-sm text-ink-soft">SHAP not available for this scenario.</div>}
          </div>
        ))}
      </div>
      {!cfg.lime && (
        <div className="mt-3 flex items-start gap-2 rounded-lg border border-brand-100 bg-brand-50/60 px-3 py-2 text-xs text-brand-700">
          <Lightbulb size={14} className="mt-0.5 shrink-0" />
          <div>Want per-prediction explanations too? Go back to the <b>Explanations</b> step and turn on <b>LIME</b>, and you can show both.</div>
        </div>
      )}
    </div>
  );
}

// ---- LIME ----

// Label for a LIME case: the confident case of a class, the ambiguous case, or (older results) a typical sample or the most confident error.
const limeKindLabel = (c) => (c.kind === "confident" ? `Confident ${c.of}` : c.kind === "ambiguous" ? "Ambiguous"
  : c.kind === "misclassified" ? "Most confident error" : `Typical ${c.true}`);

// LIME tab: explanation of selected held-out samples per model, with a case picker and each case's
// classes and predicted probabilities (Positive first in binary).
function LimeTab({ res, cfg, classes, impCut }) {
  const maxN = Math.max(3, ...res.perModel.map((m) => (m.lime || []).length));
  const total = (cfg.selectedFeatures || FEATURES_ALL).length;
  const cut = useExplainCut(maxN, total, Math.min(cfg.topK || 12, maxN));
  const n = cut.n;
  const [pick, setPick] = useState({});
  const multi = cfg.task === "multiclass";
  return (
    <div>
      <div className="mb-3 flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-800">
        <Lightbulb size={14} className="mt-0.5 shrink-0" />
        <div>
          LIME explains <b>individual held-out samples</b>, not the model as a whole: the bars are the feature conditions that pushed <i>that sample&apos;s</i> prediction.
          {multi
            ? <> Each confident case explains its own class, and the ambiguous case explains the <b>class the model predicted</b>. Green bars support the explained class, red bars go against it.</>
            : <> Every case explains <b>{cfg.pos}</b>: green bars support it, red bars go against it (toward <b>{cfg.neg}</b>).</>}
          {" "}For effects across all samples, use SHAP.
        </div>
      </div>
      <TopNControl n={n} setN={cut.setN} max={maxN} total={total} label="Conditions to show (LIME)" heading={cfg.shap ? "SHAP / LIME threshold:" : "LIME threshold:"} ctl={cut}>
        <CopyFromImportance impCut={impCut} explain={cut} />
      </TopNControl>

      <div className="grid gap-8">
        {res.perModel.map((m) => {
          const cases = m.limeCases || [];
          const ci = Math.min(pick[m.id] ?? 0, Math.max(0, cases.length - 1));
          const c = cases[ci];
          const rows = c ? c.rows : m.lime;
          return (
            <div key={m.id}>
              <div className="mb-2 font-semibold text-ink">{m.name} · LIME local explanation</div>
              {cases.length > 0 && (
                <div className="mb-2 flex flex-wrap items-center gap-2">
                  <span className="text-sm text-ink-soft">Sample:</span>
                  <SegTabs tabs={cases.map((k, i) => [String(i), `${limeKindLabel(k)} · ${k.id}`])} value={String(ci)} onChange={(v) => setPick((p) => ({ ...p, [m.id]: +v }))} />
                </div>
              )}
              {rows && rows.length
                ? <LimeExplanation rows={rows.slice(0, n)} plotW={520} head={c ? limeHead(c, cfg, classes) : []} />
                : <div className="text-sm text-ink-soft">LIME not available for this scenario.</div>}
            </div>
          );
        })}
      </div>
      {!cfg.shap && (
        <div className="mt-3 flex items-start gap-2 rounded-lg border border-brand-100 bg-brand-50/60 px-3 py-2 text-xs text-brand-700">
          <Lightbulb size={14} className="mt-0.5 shrink-0" />
          <div>Want global feature attributions too? Go back to the <b>Explanations</b> step and turn on <b>SHAP</b>, and you can show both.</div>
        </div>
      )}
    </div>
  );
}

// ---- Consensus and feature-set tabs ----

// Consensus biomarkers: Venn or UpSet overlap of the models' top features and the features reaching the vote threshold.
// ---- Optimal panel search results ----
// Output of the panel search stored with the results (null in other modes).
const panelOut = (cfg) => (cfg.mode === "panel" ? getStoredResults()?.panel || null : null);
// Name of the score the search maximizes.
const panelMetric = (task) => ({ binary: "AUC", multiclass: "macro-AUC", survival: "C-index" }[task] || "score");
// Fold count of the CV that scores the panels, as text.
const panelCvText = (p) => (p?.kcv === "loocv" ? "LOOCV" : `${p?.kcv ?? 5}-fold CV`);
// Summary tiles of a panel search: held-out subtitles on the metric tiles and a last tile with the panel size.
// Size of the panel the results show: the selected one once it has been analyzed, else the recommended one.
const panelShownK = (p, selK) => (p && selK != null && (selK === p.knee_k || p.evals?.[selK]) ? selK : p?.knee_k ?? null);
function panelTiles(cfg, tiles, sel) {
  const p = panelOut(cfg);
  const nt = p?.n_test;
  const pre = `held-out${nt ? ` · ${nt} samples` : ""}`;
  const sub = { "Integrated Brier": `${pre} · lower is better`, Calibration: "held-out slope · 1 is ideal" };
  tiles.forEach((t) => { t.sub = sub[t.label] || pre; });
  const n = sel ?? p?.knee_k ?? 0;
  const knee = n === p?.knee_k;
  tiles.push({ label: "Panel", value: n, sub: `feature${n === 1 ? "" : "s"} · ${knee ? "recommended panel" : `selected (the recommended panel has ${p?.knee_k})`}`,
    info: `These boxes show the panel selected in the Pareto front table, the recommended panel until another row is clicked. The recommended panel is the knee of the Pareto front: the panel farthest above the line joining the smallest and the largest panel. It was chosen on the discovery samples, and the scores in these boxes come from the ${nt ?? ""} held-out samples that the search never used.` });
}

// Card of the shown panel: the recommended one (amber) or another panel selected in the Pareto front table
// (blue), with a warning when the candidates came from a consensus.
function PanelTop({ cfg }) {
  const p = panelOut(cfg);
  const [selK] = useSyncedN("panelSel", null);
  useSyncedN("panelEvalV", 0);
  if (!p) return null;
  const shown = panelShownK(p, selK);
  const sel = shown !== p.knee_k ? (p.panels || []).find((d) => d.k === shown) : null;
  const genes = sel ? sel.genes : p.knee || [];
  const n = genes.length;
  const tone = sel ? { box: "border-blue-500 bg-blue-100/70 shadow-[0_0_0_3px_rgba(59,130,246,0.15)]", head: "text-blue-700", chip: "border-blue-500 text-blue-800", note: "text-blue-800" }
    : { box: "border-amber-300 bg-amber-50/60", head: "text-amber-700", chip: "border-amber-300 text-amber-900", note: "text-amber-800" };
  return (
    <div className="space-y-3" data-tour="panel-selected">
      <div className={`rounded-xl border-2 px-4 py-3 ${tone.box}`}>
        <div className={`text-[11px] font-bold uppercase tracking-wide ${tone.head}`}>{sel ? "Selected panel" : "Recommended panel"} · {nOf(n, "feature")}</div>
        <div className="mt-2 flex flex-wrap gap-2">
          {genes.map((g) => <span key={g} className={`rounded-lg border bg-white px-3 py-1.5 font-mono text-base font-semibold ${tone.chip}`}>{g}</span>)}
        </div>
        <div className={`mt-2 text-xs ${tone.note}`}>{sel
          ? `Selected in the Pareto front table. The recommended panel has ${nOf(p.knee_k, "feature")} · scores below are on ${p.n_test} held-out samples never used in the search`
          : `Recommended as the knee of the Pareto front, chosen on ${p.n_disc} discovery samples · scores below are on ${p.n_test} held-out samples never used in the search`}</div>
      </div>
      {p.fromConsensus && (
        <div className="flex items-start gap-2 rounded-xl border border-red-200 bg-red-50 px-4 py-2.5 text-sm text-red-800">
          <AlertTriangle size={16} className="mt-0.5 shrink-0" />
          <div><b>High risk of overfitting.</b> The candidates are the consensus features of an earlier analysis on all samples, so these scores are optimistic.</div>
        </div>
      )}
    </div>
  );
}

// Pareto front of the search: best CV score by panel size, the line joining its ends and the knee, and
// each panel's held-out test score (reported only; it never chooses a panel).
// Pareto front plot: best CV score by panel size (± 1 SD), the line joining its ends, the knee, and each
// panel's held-out score; with `interactive`, a tooltip on hover. Used in the Pareto tab and in Export.
function ParetoPlot({ p, metric, interactive = false, selK = null }) {
  const [hover, setHover] = useState(null);
  const pts = p.panels, kneeK = p.knee_k;
  const W = 640, H = 350, L = 52, R = 16, T = 14, B = 92;
  const hasTest = !!p.hold && pts.some((d) => d.test != null);
  const tPts = hasTest ? pts.filter((d) => d.test != null) : [];
  const ks = pts.map((d) => d.k), qs = [...pts.flatMap((d) => [d.q - (d.sd || 0), d.q + (d.sd || 0)]), ...tPts.map((d) => d.test)];
  const k0 = Math.min(...ks), k1 = Math.max(...ks, k0 + 1);
  let q0 = Math.min(...qs), q1 = Math.max(...qs);
  const pad = Math.max(0.01, (q1 - q0) * 0.1); q0 -= pad; q1 += pad;
  const x = (k) => L + ((k - k0) / (k1 - k0)) * (W - L - R);
  const y = (q) => T + (1 - (q - q0) / (q1 - q0)) * (H - T - B);
  const yt = Array.from({ length: 5 }, (_, i) => q0 + ((q1 - q0) * i) / 4);
  const step = Math.max(1, Math.ceil((k1 - k0) / 25));
  const xt = []; for (let k = k0; k <= k1; k += step) xt.push(k);
  const a = pts[0], z = pts[pts.length - 1];
  const n = p.n_folds_eval ?? (p.kcv === "loocv" ? null : p.kcv);
  const hv = (d) => (interactive ? { onMouseEnter: () => setHover(d), onMouseLeave: () => setHover(null) } : {});
  const items = [
    ["dot", "#1E40AF", `Best panel of each size (${hasTest ? "CV on discovery" : "CV"})`],
    ...(hasTest ? [["diamond", "#059669", "Held-out test score"]] : []),
    ["knee", "#B45309", "Recommended panel (knee point)"],
    ...(selK != null && selK !== kneeK && pts.some((d) => d.k === selK) ? [["sel", "#7C3AED", "Selected panel"]] : []),
    ["bar", "#1E40AF", `± 1 SD over the ${n ? `${n} folds` : "folds"}`],
  ];
  const widths = items.map(([, , t]) => 18 + t.length * 6.3);
  const rowsOf = [items.slice(0, 2).map((_, i) => i), items.slice(2).map((_, i) => i + 2)];
  const pos = [];
  rowsOf.forEach((idx, r) => {
    const tot = idx.reduce((u, i) => u + widths[i], 0) + 18 * (idx.length - 1);
    let cx = (W - tot) / 2;
    idx.forEach((i) => { pos[i] = [cx, H - 30 + r * 18]; cx += widths[i] + 18; });
  });
  return (
    <div className="relative mx-auto max-w-2xl">
      {hasTest && <div className="mb-1 text-sm font-semibold text-ink">Seed {p.seed} · {Math.round(p.hold * 100)}% discovery / {100 - Math.round(p.hold * 100)}% held-out</div>}
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={`Pareto front, CV ${metric}${hasTest ? ` and held-out ${metric}` : ""} by panel size`}>
        {yt.map((v) => <g key={v}><line x1={L} x2={W - R} y1={y(v)} y2={y(v)} stroke="#e2e8f0" /><text x={L - 6} y={y(v) + 4} textAnchor="end" fontSize="11" fill="#64748b">{v.toFixed(2)}</text></g>)}
        {xt.map((k) => <text key={k} x={x(k)} y={H - B + 16} textAnchor="middle" fontSize="11" fill="#64748b">{k}</text>)}
        <text x={(L + W - R) / 2} y={H - B + 34} textAnchor="middle" fontSize="12" fill="#475569">Panel size (features)</text>
        <text x={14} y={(T + H - B) / 2} textAnchor="middle" fontSize="12" transform={`rotate(-90 14 ${(T + H - B) / 2})`} fill="#475569">{metric}</text>
        <line x1={x(a.k)} y1={y(a.q)} x2={x(z.k)} y2={y(z.q)} stroke="#94a3b8" strokeWidth="1.5" strokeDasharray="5 4" />
        {hasTest && <polyline points={tPts.map((d) => `${x(d.k)},${y(d.test)}`).join(" ")} fill="none" stroke="#059669" strokeWidth="2" strokeDasharray="6 3" />}
        {tPts.map((d) => <rect key={`t${d.k}`} x={x(d.k) - 4} y={y(d.test) - 4} width="8" height="8" transform={`rotate(45 ${x(d.k)} ${y(d.test)})`}
          fill={d.k === kneeK || d.k === selK ? "#059669" : "#fff"} stroke="#059669" strokeWidth="2" />)}
        <polyline points={pts.map((d) => `${x(d.k)},${y(d.q)}`).join(" ")} fill="none" stroke="#1E40AF" strokeWidth="2" />
        {pts.map((d) => d.sd ? <line key={`e${d.k}`} x1={x(d.k)} x2={x(d.k)} y1={y(d.q - d.sd)} y2={y(d.q + d.sd)} stroke="#1E40AF" strokeOpacity="0.35" strokeWidth="2" /> : null)}
        {pts.map((d) => {
          const knee = d.k === kneeK;
          return <circle key={d.k} cx={x(d.k)} cy={y(d.q)} r={knee ? 7 : 4.5} fill={knee ? "#B45309" : "#1E40AF"} stroke="#fff" strokeWidth="2" {...hv(d)} />;
        })}
        {selK !== kneeK && pts.filter((d) => d.k === selK).map((d) => (
          <rect key="sel" x={x(d.k) - 7} y={y(d.q) - 7} width="14" height="14" rx="2" fill="#7C3AED" stroke="#fff" strokeWidth="2" {...hv(d)} />
        ))}
        {interactive && pts.map((d) => <rect key={`h${d.k}`} x={x(d.k) - 10} y={T} width="20" height={H - T - B} fill="transparent" {...hv(d)} />)}
        {items.map(([kind, col, label], i) => {
          const [x0, ly] = pos[i];
          const mark = kind === "dot" ? <circle cx={x0 + 5} cy={ly - 4} r="4" fill={col} />
            : kind === "knee" ? <circle cx={x0 + 5} cy={ly - 4} r="5" fill={col} />
            : kind === "sel" ? <rect x={x0} y={ly - 9} width="10" height="10" rx="1.5" fill={col} />
            : kind === "diamond" ? <rect x={x0 + 1.5} y={ly - 7.5} width="7" height="7" transform={`rotate(45 ${x0 + 5} ${ly - 4})`} fill="#fff" stroke={col} strokeWidth="2" />
            : <rect x={x0 + 3.5} y={ly - 10} width="3" height="12" rx="1" fill={col} fillOpacity="0.35" />;
          return <g key={label}>{mark}<text x={x0 + 14} y={ly} fontSize="11" fill="#475569">{label}</text></g>;
        })}
      </svg>
      {hover && (
        <div className="pointer-events-none absolute rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-ink shadow-lg" style={{ left: `${(x(hover.k) / W) * 100}%`, top: 0, transform: "translateX(-50%)" }}>
          <b>{nOf(hover.k, "feature")}</b>{hover.k === kneeK ? " · recommended panel" : hover.k === selK ? " · selected panel" : ""}<br />CV {metric} {hover.q.toFixed(3)}{hover.sd != null ? ` ± ${hover.sd.toFixed(3)}` : ""}
          {hasTest && <><br /><span className="text-emerald-700">Held-out {metric} {hover.test != null ? hover.test.toFixed(3) : "n/a"}</span></>}
        </div>
      )}
    </div>
  );
}

function ParetoTab({ cfg }) {
  const p = panelOut(cfg);
  const [selK, setSelK] = useSyncedN("panelSel", p?.knee_k ?? null);
  if (!p?.panels?.length) return <div className="text-sm text-ink-soft">No Pareto front available.</div>;
  const pts = p.panels, kneeK = p.knee_k, metric = panelMetric(cfg.task);
  const hasTest = !!p.hold && pts.some((d) => d.test != null);
  const n = p.n_folds_eval ?? (p.kcv === "loocv" ? null : p.kcv);
  return (
    <div>
      <ParetoPlot p={p} metric={metric} interactive selK={selK} />
      <div className="mt-4 overflow-x-auto rounded-xl border border-slate-200">
        <table className="w-full text-sm">
          <thead className="text-xs text-ink-faint"><tr>
            <th className="px-4 py-2 text-left font-semibold">Size</th>
            <th className="px-4 py-2 text-left font-semibold">Panel</th>
            <th className="whitespace-nowrap px-4 py-2 text-right font-semibold">CV {metric} ± SD{hasTest ? " (discovery, optimistic)" : " (optimistic)"}</th>
            {hasTest && <th className="whitespace-nowrap px-4 py-2 text-right font-semibold text-emerald-700">Held-out {metric}</th>}
          </tr></thead>
          <tbody className="tnum">
            {pts.map((d) => {
              const knee = d.k === kneeK;
              const sel = d.k === selK;
              return (
                <tr key={d.k} onClick={() => setSelK(d.k)} aria-selected={sel} title={sel ? "Selected panel" : "Select this panel"}
                  className={`cursor-pointer transition-colors ${sel && !knee ? "bg-brand-50 shadow-[inset_3px_0_0_#1e40af]" : knee ? `bg-amber-50 ${sel ? "shadow-[inset_3px_0_0_#1e40af]" : "shadow-[inset_3px_0_0_#d97706]"}` : "hover:bg-slate-50"}`}>
                  <td className="whitespace-nowrap px-4 py-2 align-middle">
                    <span className="tnum">{d.k}</span>
                    {knee && <span className="ml-2 rounded-full bg-amber-100 px-2 py-0.5 text-[11px] font-semibold text-amber-800">Recommended</span>}
                    {sel && <span className="ml-2 rounded-full bg-blue-100 px-2 py-0.5 text-[11px] font-semibold text-brand-800">Selected</span>}
                  </td>
                  <td className="px-4 py-2"><div className="flex flex-wrap gap-1">{d.genes.map((g) => <span key={g} className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[11px] text-ink-soft">{g}</span>)}</div></td>
                  <td className={`whitespace-nowrap px-4 py-2 text-right ${knee || sel ? "font-semibold" : ""}`}>{d.q.toFixed(3)}{d.sd != null ? ` ± ${d.sd.toFixed(3)}` : ""}</td>
                  {hasTest && <td className={`whitespace-nowrap px-4 py-2 text-right text-emerald-800 ${knee || sel ? "font-semibold" : ""}`}>{d.test != null ? d.test.toFixed(3) : "n/a"}</td>}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <PanelAnalyse p={p} selK={selK} />
      <p className="mt-3 text-xs text-ink-faint">
        {hasTest
          ? <>The best panel of each size, scored by {panelCvText(p)} on the {p.n_disc} discovery samples{n ? ` (mean ± standard deviation over the ${n} folds)` : ""}. The knee, farthest above the dashed line, is the recommended panel. The held-out column is each panel fitted on the discovery samples and tested once on the {p.n_test} held-out samples. It is reported only and never chooses a panel. Click a row to select another panel and Analyze this panel: the result boxes and every result view then show it. Analyze the selected panel in a new run starts a new analysis with it.</>
          : <>The best panel of each size, scored by {panelCvText(p)} on all samples{n ? ` (mean ± standard deviation over the ${n} folds)` : ""}. The knee, farthest above the dashed line, is the recommended panel. Click a row to select another panel, and the button below analyzes the selected panel in a new run. These scores come from the search, so they are optimistic.</>}
      </p>
    </div>
  );
}

// Progress of the panel being analyzed from the Pareto front table (kept outside the tab, so it survives
// switching tabs while it runs).
const panelRunStore = {
  st: null, subs: new Set(),
  set(v) { this.st = v; this.subs.forEach((f) => f()); },
};
const panelRunSub = (cb) => { panelRunStore.subs.add(cb); return () => panelRunStore.subs.delete(cb); };
const usePanelRun = () => useSyncExternalStore(panelRunSub, () => panelRunStore.st, () => null);

// Under the Pareto front table: a selected panel that has not been analyzed yet gets a button that fits it
// on the discovery samples and tests it on the held-out samples (with the run's explanations), with a
// progress tracker. Once done, the button goes and the result boxes and views show that panel.
function PanelAnalyse({ p, selK }) {
  const run = usePanelRun();
  const [, setV] = useSyncedN("panelEvalV", 0);
  const pending = selK != null && selK !== p.knee_k && !p.evals?.[selK];
  if (run?.busy) {
    return (
      <div className="mx-auto mt-4 max-w-xl text-center" data-tour="panel-analyse">
        <Card className="p-8 sm:p-10">
          <div className="mb-4 text-xs font-bold uppercase tracking-wide text-brand-700">Analyzing the selected panel · {nOf(run.k, "feature")}</div>
          <StepTracker prog={run.prog} idleTitle="Starting the analysis" />
          <p className="mt-5 text-xs leading-relaxed text-ink-soft">
            Fitted on the discovery samples and tested on the held-out samples, on your computer, and no data leaves your device. You can browse the other result views while it runs.
          </p>
          <Button className="mt-4" onClick={() => { cancelAnalysis(); panelRunStore.set(null); }}><X size={16} /> Cancel</Button>
        </Card>
      </div>
    );
  }
  if (!pending && !run?.error) return null;
  const go = () => {
    const k = selK;
    panelRunStore.set({ busy: true, k, prog: null });
    analysePanel(k, (prog) => panelRunStore.set({ busy: true, k, prog }))
      .then(() => { panelRunStore.set(null); setV((v) => (v || 0) + 1); })
      .catch((e) => panelRunStore.set(e?.message === "cancelled" ? null : { error: e?.message || String(e), k }));
  };
  return (
    <div className="mt-4 flex flex-wrap items-center gap-3 rounded-xl border border-blue-200 bg-blue-50/60 px-4 py-3" data-tour="panel-analyse">
      <div className="min-w-0 flex-1 text-sm text-brand-900">
        {run?.error
          ? <span className="text-red-700">Analyzing the {run.k}-feature panel failed: {run.error}</span>
          : <><b>The selected {selK}-feature panel has not been analyzed yet.</b> The result boxes and views still show the recommended panel. Analyze it to fit it on the discovery samples and test it on the held-out samples{p.evalCfg?.shap || p.evalCfg?.lime ? ", with the same explanations" : ""}.</>}
      </div>
      {pending && <Button size="sm" onClick={go}><Play size={14} /> Analyze this panel</Button>}
    </div>
  );
}

// Footer button that starts a new analysis on the panel selected in the Pareto front table (the
// recommended one until another row is clicked), from the Mode step so a new cohort can then be uploaded.
function PanelReanalyse({ cfg, onReopen }) {
  const [open, setOpen] = useState(false);
  const p = panelOut(cfg);
  const [selK] = useSyncedN("panelSel", p?.knee_k ?? null);
  if (!p || !onReopen) return null;
  const list = (p.panels || []).find((d) => d.k === selK)?.genes || p.knee || [];
  const rec = selK == null || selK === p.knee_k;
  return (
    <>
      <Button variant="subtle" onClick={() => setOpen(true)} data-tour="panel-reanalyse"><Search size={16} /> Analyze the selected panel in a new run</Button>
      <WarningDialog open={open} title={rec ? "Analyze this panel in a new run?" : `Analyze this ${list.length}-feature panel in a new run?`} confirmLabel="Continue to a new analysis" cancelLabel="Cancel"
        onClose={() => setOpen(false)}
        onConfirm={() => {
          setOpen(false);
          onReopen({ mode: "single", selectedFeatures: [...list], models: [p.model], panelFromConsensus: false,
            panelCohort: cohortOf(cfg, list, "panel"),
            split: 0.7, kouter: 5, kinner: 5, nRepeats: 1, tuneMethod: "random", tuneBudget: 10, tuneSpace: "default", tuneParams: {} }, "task");
        }}>
        Upload a <b>new cohort</b> to test this panel. Results on these samples are optimistic.
        {!rec && <span className="mt-1.5 block">It is not the recommended panel (the knee of the Pareto front).</span>}
      </WarningDialog>
    </>
  );
}

// Panel analyzed in a new run: its features and where it came from, with the discovery cohort it was found on.
const cohortOf = (cfg, features, source) => ({ features: [...features], source, discoveryId: cfg.datasetId, discoveryName: cfg.datasetName, onDiscovery: true });

// Link from the Consensus tab to a new analysis of the consensus features, from the Mode step: on a new
// cohort, or on these samples (where Optimal panel search can then look for a smaller panel).
function PanelLink({ cfg, consensus, onReopen }) {
  const n = consensus.length;
  return (
    <div className="mb-4 flex flex-wrap items-center gap-3 rounded-xl border border-brand-100 bg-brand-50/60 px-4 py-3" data-tour="panel-link">
      <span className="grid h-9 w-9 shrink-0 place-items-center rounded-full bg-brand text-white"><Wand2 size={16} /></span>
      <div className="min-w-0 flex-1 text-sm">
        <div className="font-semibold text-brand-800">{n === 1 ? "Analyze this consensus feature in a new run" : `Analyze these ${n} consensus features in a new run`}</div>
        <div className="mt-0.5 text-ink-soft">Opens a new analysis with {n === 1 ? "this feature" : "these features"} at the Mode step, with the same task. Upload a new cohort to test {n === 1 ? "it" : "them"}, or continue on these samples, for example with Optimal panel search (up to {PANEL_MAX} candidates).</div>
      </div>
      <Button variant="accent" size="sm" onClick={() => onReopen({ mode: "single", selectedFeatures: [...consensus], panelConsensus: [...consensus], panelFromConsensus: false,
        models: cfg.models.slice(0, 1), panelCohort: cohortOf(cfg, consensus, "consensus"),
        split: 0.7, kouter: 5, kinner: 5, nRepeats: 1, tuneMethod: "random", tuneBudget: 10, tuneSpace: "default", tuneParams: {} }, "task")}>
        {n === 1 ? "Analyze it in a new run" : `Analyze these ${n} in a new run`} <ArrowRight size={14} />
      </Button>
    </div>
  );
}

function ConsensusTab({ res, cfg, set, ctl, onReopen }) {
  const maxN = maxTopN(res.perModel);
  const total = (cfg?.selectedFeatures || FEATURES_ALL).length;
  const nModels = res.perModel.length;
  const localN = useState(defaultConsensusN(res.perModel));
  const localMeta = useState({ mode: "pct", pct: DEFAULT_IMPORTANCE_TOP_PCT, n: localN[0], base: total });
  const n = ctl ? ctl.n : localN[0];
  const setN = ctl ? ctl.setN : localN[1];
  const meta = ctl ? ctl : localMeta[0];
  const minVotes = consensusVoteThreshold(cfg, nModels);
  const setMinVotes = (value) => set?.({ consensusMinModels: value });
  const { tops, consensus, votes, threshold } = consensusOf(res.perModel, n, minVotes);
  const cutoffLabel = meta.mode === "pct" ? `top ${meta.pct}%` : `top ${n}`;
  const voteOptions = Array.from({ length: Math.max(1, nModels - 1) }, (_, i) => i + 2).filter((v) => v <= nModels);

  const [chartPick, setChart] = useState(upsetFirst(nModels) ? "upset" : "venn");
  const chart = nModels > 4 ? "upset" : chartPick;
  const [vennLists, setVennLists] = useSyncedN("vennLists", false);
  const lists = chart === "venn" && vennLists;
  const [vennOffsets, setVennOffsets] = useSyncedN("vennOffsets", {});
  const moved = Object.keys(vennOffsets).length > 0;
  return (
    <div>
      {onReopen && cfg?.mode === "compare_models" && consensus.length > 0 && <PanelLink cfg={cfg} consensus={consensus} onReopen={onReopen} />}
      <TopNControl n={n} setN={setN} max={ctl ? ctl.max : maxN} total={total} label="Features selected per model for the overlap" initialMode="pct" initialPct={DEFAULT_IMPORTANCE_TOP_PCT} onMeta={ctl ? undefined : localMeta[1]} ctl={ctl}>
        {voteOptions.length > 0 && (
          <div className="flex items-center gap-2">
            <span className="text-sm font-medium text-ink">Model agreement</span>
            <Select aria-label="Model agreement" className="h-8 w-20" value={threshold} onChange={(e) => setMinVotes(Number(e.target.value))}>
              {voteOptions.map((v) => <option key={v} value={v}>{v}</option>)}
            </Select>
          </div>
        )}
      </TopNControl>
      <div className={`grid gap-6 ${chart === "upset" || lists ? "" : "md:grid-cols-2"}`}>
        <div className="min-w-0">
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
            <span className="font-semibold text-ink">Model agreement</span>
            {nModels <= 4
              ? (
                <div className="flex flex-wrap items-center gap-3">
                  {chart === "venn" && (
                    <label className="flex cursor-pointer items-center gap-1.5 text-sm text-ink-soft" data-tour="venn-lists">
                      <input type="checkbox" checked={vennLists} onChange={(e) => setVennLists(e.target.checked)} className="h-3.5 w-3.5 cursor-pointer accent-[#1E40AF]" />
                      Show shared features
                    </label>
                  )}
                  {lists && moved && <Button variant="ghost" size="sm" onClick={() => setVennOffsets({})}><RotateCcw size={13} /> Reset positions</Button>}
                  <SegTabs tabs={[["venn", "Venn"], ["upset", "UpSet"]]} value={chart} onChange={setChart} />
                </div>
              )
              : <span className="text-xs text-ink-faint">UpSet plot: a Venn diagram can't show every combination of {nModels} models.</span>}
          </div>
          <Venn tops={tops} labels={res.perModel.map((m) => m.name)} kind={chart} lists={lists} offsets={vennOffsets} onOffsets={setVennOffsets} />
          <div className="mt-2 text-xs text-ink-faint">Overlap of the predictors passing the {cutoffLabel} importance threshold in each model.{lists ? " Drag a feature box to move it." : ""}</div>
        </div>
        <div>
          <div className="mb-2 font-semibold text-ink">{consensus.length} consensus biomarker{consensus.length === 1 ? "" : "s"}</div>
          <div className="max-h-64 overflow-y-auto rounded-xl border border-slate-200 bg-slate-50/60 p-3">
            {consensus.length ? (
              <ul className="space-y-1">{consensus.map((f) => <li key={f} className="font-mono text-xs text-ink">• {f} <span className="font-sans text-ink-faint">({votes.get(f)}/{res.perModel.length} models)</span></li>)}</ul>
            ) : <div className="text-sm text-ink-soft">No feature was retained by the voting rule at this setting. Increase the cut-off or lower the agreement threshold.</div>}
          </div>
          <div className="mt-3 text-xs text-ink-faint">Voting summary based on predictors selected after applying the {cutoffLabel} importance threshold.</div>
          <div className="mt-1 text-xs text-ink-faint">Model agreement is set to at least {threshold} of {nModels} models.</div>
        </div>
      </div>
    </div>
  );
}

// Feature-set comparison: AUC boxplot by set, ROC panels per model and a paired Wilcoxon table.
function FeatureSetTab({ data, cfg, idx = 0 }) {
  const rows = data.rows;
  return (
    <div>
      <GroupedBoxplot rows={rows} labA={cfg.setALabel} labB={cfg.setBLabel} />

      <div className="scroll-x mt-4 flex gap-5 pb-2">
        {rows.map((r) => {
          const a = atSeed(r.perseedA, idx), b = atSeed(r.perseedB, idx);
          return (
            <div key={r.model} className="flex min-w-[520px] gap-3">
              <div className="min-w-[240px]"><RocCurve auc={a.auc ?? r.medA} aucSd={a.aucSd} points={a.roc} title={`${r.model} · ${cfg.setALabel}`} /></div>
              <div className="min-w-[240px]"><RocCurve auc={b.auc ?? r.medB} aucSd={b.aucSd} points={b.roc} title={`${r.model} · ${cfg.setBLabel}`} /></div>
            </div>
          );
        })}
      </div>
      <div className="mt-4 overflow-hidden rounded-xl border border-slate-200">
        <table className="w-full text-sm">
          <thead className="bg-slate-50 text-ink-soft"><tr>{["Model", "N pairs", `Median (${cfg.setALabel})`, `Median (${cfg.setBLabel})`, "Δ (A−B)", "W", "Wilcoxon p"].map((h) => (
            <th key={h} className="px-4 py-2 text-left font-semibold">{h}</th>))}</tr></thead>
          <tbody className="tnum divide-y divide-slate-100">
            {rows.map((r) => (
              <tr key={r.model}>
                <td className="px-4 py-2 font-semibold text-ink">{r.model}</td>
                <td className="px-4 py-2">{r.nPairs}</td>
                <td className="px-4 py-2">{r.medA.toFixed(3)}</td>
                <td className="px-4 py-2">{r.medB.toFixed(3)}</td>
                <td className="px-4 py-2">{r.delta >= 0 ? "+" : ""}{r.delta.toFixed(3)}</td>
                <td className="px-4 py-2">{r.W == null ? "—" : r.W}</td>
                <td className="px-4 py-2">{r.p == null ? "—" : r.p < 0.001 ? "<0.001" : r.p.toFixed(3)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
