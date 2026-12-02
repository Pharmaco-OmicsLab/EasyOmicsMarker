"""Machine-learning pipeline for omics marker discovery, run in the browser with Pyodide."""

import json
import math
import warnings

import numpy as np

warnings.filterwarnings("ignore")

# ---- Module state: version, progress callback, current split and tuning candidate ----
PIPELINE_VERSION = "2.0.0"

_PROGRESS = None
_SPLIT = [0, 0]
_TUNE = None
_CANDS = None
_SHAPS = None
_TUNE_SCORES = None
_FITTED = None

# ---- JSON and progress helpers ----
def _say(phase, **extra):
    """Send a progress message (split, phase and extras) to the registered progress callback, if any."""
    if _PROGRESS is not None:
        _PROGRESS(json.dumps({"split": _SPLIT[0], "of": _SPLIT[1], "phase": phase, **extra}))

def _plain(value):
    """Recursively convert numpy types to plain Python types, keeping NaN and infinity."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value

def _split_blob(result):
    """One outer split's result as exact JSON text (floats round-trip exactly, NaN kept)."""
    return json.dumps(_plain(result), allow_nan=True)

class _Deferred(BaseException):
    """Skips one explanation (SHAP or LIME) of a split whose work was handed to other jobs."""

def _explain_part(out, keys, compute):
    """Store an explanation of a split under keys (one key, or a tuple for several values); left out while planning, when its work was handed to block jobs (see _run_by_splits)."""
    try:
        val = compute()
    except _Deferred:
        return
    if isinstance(keys, tuple):
        out.update(zip(keys, val))
    else:
        out[keys] = val

class _CandStop(BaseException):
    """Ends a split job early inside the tuning search, carrying the plan or one candidate's score."""

    def __init__(self, result):
        super().__init__()
        self.result = result

# ---- Per-worker cache ----
# Results kept in this worker for later jobs: the newest few per kind, oldest dropped first.
_CACHE = {}
_CACHE_MAX = {"setup": 2, "fold": 3}

# Payload keys that do not change a seed's data, outer splits or preprocessing.
_JOB_KEYS = {"fold", "folds", "cand_plan", "cand", "cand_scores", "shap_plan", "shap_phi", "shap_fit", "lime_rows",
             "data", "_X", "model", "tune", "shap", "lime", "top_k", "k_inner", "__shared"}

def _cached(kind, key, compute):
    """compute() for key, kept in this worker so later jobs with the same key reuse it. Only used for deterministic steps, so a kept value is exactly what computing it again would give."""
    k = (kind, key)
    if k in _CACHE:
        _CACHE[k] = _CACHE.pop(k)
        return _CACHE[k]
    value = compute()
    _CACHE[k] = value
    for old in [x for x in _CACHE if x[0] == kind][:-_CACHE_MAX[kind]]:
        del _CACHE[old]
    return value

def _data_key(pl):
    """Fingerprint of a job's data and of the settings its setup and preprocessing depend on, apart from the model. The data part is the app's key for the run's shared data (pl["__shared"], fixed for one run and feature set), or else a hash of the feature matrix and records."""
    import hashlib
    h = hashlib.blake2b(digest_size=16)
    if pl.get("__shared"):
        h.update(("shared:" + str(pl["__shared"])).encode())
    else:
        if pl.get("_X") is not None:
            h.update(np.ascontiguousarray(pl["_X"]).tobytes())
        h.update(json.dumps(pl.get("data"), sort_keys=True, allow_nan=True, default=str).encode())
    h.update(json.dumps({k: v for k, v in pl.items() if k not in _JOB_KEYS}, sort_keys=True, allow_nan=True, default=str).encode())
    return h.hexdigest()

def _fold_prep(ctx, fi, cont, na, X, tr, te):
    """Preprocessing of outer split fi fitted on its training rows: (prep, training rows, test rows), both imputed, reduced to the retained features and unscaled. Kept in this worker, so the split's other jobs and other models with the same scaling reuse it instead of imputing again."""
    scale = not ctx["is_tree"]

    def compute():
        """Fit the fold's preprocessing and impute its training and test rows once."""
        prep = FoldPrep([f in cont for f in ctx["feats"]], na, scale=scale).fit(X[tr])
        return prep, prep.raw(X[tr]), prep.raw(X[te])
    return _cached("fold", (ctx["data_key"], ctx["setup"], fi, scale), compute)

def _run_by_splits(pl, setup, one_split, combine):
    """Run a seed split by split. With pl["fold"] = i, run only outer split i and return {"fold", "blob"}; with pl["folds"] (those results, from any workers), combine them; else run every split here and combine. All three paths share one code path and the same exact JSON hand-over, so a seed gives identical results on one thread or many."""
    global _CANDS, _SHAPS, _TUNE_SCORES, _FITTED
    key = _data_key(pl)
    ctx = {**_cached("setup", (key, setup.__name__, pl.get("model")), lambda: setup(pl)), "data_key": key, "setup": setup.__name__}
    n = len(ctx["parts"])
    if pl.get("fold") is not None:
        fi = int(pl["fold"])
        if pl.get("cand_plan"):
            _CANDS = {"mode": "plan"}
        elif pl.get("cand") is not None:
            a, b = pl["cand"]
            _CANDS = {"mode": "eval", "cand": (int(a), int(b))}
        elif pl.get("cand_scores") is not None:
            _CANDS = {"mode": "given", "scores": [json.loads(v) for v in pl["cand_scores"]]}
        if pl.get("shap_plan"):
            _SHAPS = {"mode": "plan", "jobs": {}}
        elif pl.get("shap_phi") is not None or pl.get("lime_rows") is not None:
            _SHAPS = {"mode": "given", "blocks": pl.get("shap_phi"), "lime": pl.get("lime_rows"), "fitted": _unpack(pl["shap_fit"])}
        _TUNE_SCORES, _FITTED = None, None
        try:
            res = one_split(ctx, pl, fi)
            jobs = (_SHAPS or {}).get("jobs") if (_SHAPS or {}).get("mode") == "plan" else None
            if jobs:
                plan = {"fold": fi, "of": n, "cand_scores": _TUNE_SCORES, "shap_fit": _pack(_FITTED)}
                for kind, (units, job) in jobs.items():
                    plan[f"{kind}_n"], plan[f"{kind}_job"] = units, _pack(job)
                return plan
            return {"fold": fi, "of": n, "blob": _split_blob(res)}
        except _CandStop as stop:
            return {"fold": fi, "of": n, **stop.result}
        finally:
            _CANDS, _SHAPS, _TUNE_SCORES, _FITTED = None, None, None, None
    if pl.get("folds") is not None:
        got = sorted(pl["folds"], key=lambda f: int(f["fold"]))
        if [int(f["fold"]) for f in got] != list(range(n)):
            raise ValueError(f"Expected the results of outer splits 0..{n - 1}.")
        folds = [json.loads(f["blob"]) for f in got]
    else:
        folds = [json.loads(_split_blob(one_split(ctx, pl, fi))) for fi in range(n)]
    return combine(ctx, pl, folds)

def _loads(value):
    """Parse a JSON string, or return the value unchanged if it is already parsed."""
    return json.loads(value) if isinstance(value, str) else value

def _clean(value):
    """Recursively convert numpy types to plain Python types; non-finite floats become None."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if math.isfinite(v) else None
    return value

def _dump(value):
    """Serialize a value to JSON after cleaning numpy types and non-finite numbers."""
    return json.dumps(_clean(value))

def _entry(fn):
    """Wrap a function as a JSON entry point: parse the payload, run it, and return JSON."""
    def wrapped(payload_json, *args):
        """Run the wrapped function on the parsed payload and return its JSON result."""
        try:
            return _dump(fn(_loads(payload_json), *args))
        except Exception as e:
            import traceback
            return _dump({"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()})
    wrapped.__name__ = fn.__name__
    return wrapped

# ---- Numeric helpers ----
def _nanmean(x):
    """Mean of the finite, non-None values; NaN when there are none."""
    a = np.asarray([v for v in x if v is not None], dtype=float)
    a = a[np.isfinite(a)]
    return float(a.mean()) if a.size else float("nan")

def _sd(x):
    """Sample standard deviation (ddof=1) of the finite, non-None values; 0 for fewer than two."""
    a = np.asarray([v for v in x if v is not None], dtype=float)
    a = a[np.isfinite(a)]
    return float(a.std(ddof=1)) if a.size > 1 else 0.0

def _trapz(y, x):
    y = np.asarray(y, dtype=float); x = np.asarray(x, dtype=float)
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2.0))

def _scale_0_100(raw):
    """Min-max rescale scores to 0-100 (NaN as 0); constant input gives 100 if positive, else 0."""
    raw = np.nan_to_num(np.asarray(raw, dtype=float), nan=0.0)
    lo, hi = float(raw.min()), float(raw.max())
    if hi > lo:
        return (raw - lo) / (hi - lo) * 100.0
    return np.full_like(raw, 100.0 if hi > 0 else 0.0)

def var_seq(p, length=3):
    """Candidate mtry values for random forests, as caret's var_seq."""
    p = int(p)
    if length <= 1:
        return [max(1, int(np.floor(np.sqrt(p))))]
    if p <= length:
        seq = np.floor(np.linspace(2, max(2, p), num=max(1, p)))
    elif p < 500:
        seq = np.floor(np.linspace(2, p, num=length))
    else:
        seq = np.floor(2 ** np.linspace(1, np.log2(p), num=length))
    out = sorted({int(v) for v in seq if 1 <= v <= p})
    return out or [max(1, p)]

def _even_subset(values, k):
    """Return at most k evenly spaced values from a list (all values when k is None)."""
    values = list(values)
    if k is None or len(values) <= k:
        return values
    idx = np.unique(np.round(np.linspace(0, len(values) - 1, int(k))).astype(int))
    return [values[i] for i in idx]

# ---- Data matrix and fold preprocessing ----
def _matrix(records, features):
    """Build a float matrix from records for the given features; missing or non-numeric cells become NaN."""
    X = np.empty((len(records), len(features)), dtype=float)
    for i, r in enumerate(records):
        for j, f in enumerate(features):
            v = r.get(f)
            try:
                X[i, j] = float(v) if v is not None and v != "" else np.nan
            except (TypeError, ValueError):
                X[i, j] = np.nan
    return X

def _feature_matrix(pl, idx, recs, features):
    """Feature matrix of the chosen records (idx into pl["data"]): rows of the float64 matrix sent with the job (pl["_X"], see _with_matrix), else built from the records."""
    if pl.get("_X") is not None:
        return pl["_X"][np.asarray(idx, dtype=int)]
    return _matrix(recs, features)

def _with_matrix(pl, buf):
    """Attach the job's feature matrix (records by features, float64, NaN for missing) when the app sends it as a binary buffer instead of feature values in the records."""
    if buf is not None:
        pl["_X"] = _qc_matrix(buf, len(pl["data"]), len(pl["features"]))
    return pl

def _global_na(X, features, na_action):
    """Row and column masks for the global missing-value action (drop_samples or drop_features); raises a clear error when dropping would leave no features or too few samples."""
    rows = np.ones(X.shape[0], dtype=bool)
    cols = np.ones(X.shape[1], dtype=bool)
    if na_action == "drop_samples":
        rows = ~np.isnan(X).any(axis=1)
        if rows.sum() < 10:
            raise ValueError(f"Dropping samples that have any missing value leaves {int(rows.sum())} of {X.shape[0]} "
                             "samples, too few to analyze. Choose an imputation in the Quality step.")
    elif na_action == "drop_features":
        cols = ~np.isnan(X).any(axis=0)
        if not cols.any():
            raise ValueError("Every feature has at least one missing value, so dropping features that have any "
                             "missing value leaves none. Choose an imputation in the Quality step.")
    return rows, cols

class FoldPrep:
    """Per-fold preprocessing fitted on training data only: imputation, constant-feature removal and z-scoring."""

    def __init__(self, cont_mask, na_action, scale=True):
        """Store the continuous-feature mask, the missing-value action and whether to scale."""
        self.cont_mask = np.asarray(cont_mask, dtype=bool)
        self.na_action = na_action
        self.scale = scale

    def fit(self, X):
        """Learn imputation values (median or KNN), drop features constant after imputation, and compute z-score parameters (ddof=1, as R scale()) for continuous features."""
        X = np.asarray(X, dtype=float)
        self.mu_ = np.nanmean(X, axis=0)
        sd = np.nanstd(X, axis=0, ddof=1) if X.shape[0] > 1 else np.ones(X.shape[1])
        self.mu_ = np.where(np.isfinite(self.mu_), self.mu_, 0.0)
        self.sd0_ = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
        self.knn_ = None
        if self.na_action == "impute_knn" and np.isnan(X).any():
            from sklearn.impute import KNNImputer
            Z = (X - self.mu_) / self.sd0_
            self.knn_ = KNNImputer(n_neighbors=int(min(5, max(1, X.shape[0] - 1))),
                                   keep_empty_features=True).fit(Z)
        self.med_ = np.nanmedian(X, axis=0)
        self.med_ = np.where(np.isfinite(self.med_), self.med_, 0.0)
        Xi = self._impute(X)
        with np.errstate(invalid="ignore"):
            span = np.nanmax(Xi, axis=0) - np.nanmin(Xi, axis=0)
        self.keep_ = np.where(np.isfinite(span), span > 0, True)
        if not self.keep_.any():
            self.keep_[:] = True
        Xk = Xi[:, self.keep_]
        cont = self.cont_mask[self.keep_]
        self.c_mu_ = np.zeros(Xk.shape[1])
        self.c_sd_ = np.ones(Xk.shape[1])
        if self.scale and cont.any():
            mu = np.nanmean(Xk[:, cont], axis=0)
            sd = np.nanstd(Xk[:, cont], axis=0, ddof=1) if Xk.shape[0] > 1 else np.ones(cont.sum())
            self.c_mu_[cont] = np.where(np.isfinite(mu), mu, 0.0)
            self.c_sd_[cont] = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
        return self

    def _impute(self, X):
        """Fill missing values with KNN (on standardized data) or the training medians."""
        X = np.array(X, dtype=float, copy=True)
        if not np.isnan(X).any():
            return X
        if self.na_action == "impute_knn" and self.knn_ is not None:
            Z = self.knn_.transform((X - self.mu_) / self.sd0_)
            return Z * self.sd0_ + self.mu_
        if self.na_action in ("impute_knn", "impute_median"):
            idx = np.where(np.isnan(X))
            X[idx] = self.med_[idx[1]]
        return X

    def raw(self, X):
        """Impute and keep the retained features, without scaling."""
        return self._impute(X)[:, self.keep_]

    def transform(self, X):
        Xk = self._impute(X)[:, self.keep_]
        return (Xk - self.c_mu_) / self.c_sd_

    def transform_raw(self, Xraw_kept):
        """Z-score a matrix that is already imputed and reduced to the retained features."""
        return (np.asarray(Xraw_kept, dtype=float) - self.c_mu_) / self.c_sd_

# ---- Resampling ----
def create_data_partition(strata, p=0.7, times=5, seed=1):
    """Stratified random training indices for repeated holdout, like caret's createDataPartition."""
    strata = np.asarray(strata)
    rng = np.random.RandomState(int(seed))
    groups = [np.where(strata == c)[0] for c in sorted(set(strata.tolist()), key=str)]
    parts = []
    for _ in range(int(times)):
        tr = []
        for members in groups:
            k = int(math.ceil(p * len(members)))
            k = max(1, min(len(members) - 1, k)) if len(members) > 1 else len(members)
            tr.append(rng.choice(members, size=k, replace=False))
        parts.append(np.sort(np.concatenate(tr)))
    return parts

def _sliding_partition(strata, p=0.7, times=5, seed=1):
    """Stratified outer splits whose test parts slide along one shuffled order of each stratum, so every sample is tested."""
    strata = np.asarray(strata)
    rng = np.random.RandomState(int(seed))
    groups = [np.where(strata == c)[0] for c in sorted(set(strata.tolist()), key=str)]
    tests = [[] for _ in range(int(times))]
    for members in groups:
        L = len(members)
        if L < 2:
            continue
        order = rng.permutation(members)
        k = max(1, min(L - 1, int(math.ceil(p * L))))
        w = L - k if int(times) == 1 else min(L - 1, max(L - k, int(math.ceil(L / times))))
        for j in range(int(times)):
            start = int(round(j * L / times))
            tests[j].append(order[(start + np.arange(w)) % L])
    n = len(strata)
    return [np.setdiff1d(np.arange(n), np.concatenate(t) if t else np.array([], dtype=int)) for t in tests]

def _inner_splits(strata, k_inner, seed):
    """Inner CV splits: leave-one-out, stratified k-fold, or plain k-fold when strata are too small."""
    n = len(strata)
    if k_inner == "loocv" or (isinstance(k_inner, str) and k_inner.lower() == "loocv"):
        return [(np.setdiff1d(np.arange(n), [i]), np.array([i])) for i in range(n)], True
    from sklearn.model_selection import StratifiedKFold, KFold
    k = int(k_inner)
    counts = np.unique(strata, return_counts=True)[1]
    k_eff = max(2, min(k, int(counts.min()) if counts.size > 1 else k, n))
    if counts.size > 1 and counts.min() >= 2:
        sk = StratifiedKFold(n_splits=k_eff, shuffle=True, random_state=int(seed))
        return list(sk.split(np.zeros(n), strata)), False
    kf = KFold(n_splits=max(2, min(k, n)), shuffle=True, random_state=int(seed))
    return list(kf.split(np.zeros(n))), False

# ---- Classification metrics and curves ----
def _auc(y, s):
    """ROC AUC via the Mann-Whitney rank statistic with tie handling; NaN if a class is absent."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, dtype=float)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    from scipy.stats import rankdata
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))

def _avg_precision(y, s):
    """Average precision (area under the precision-recall curve), as scikit-learn; NaN without positives."""
    from sklearn.metrics import average_precision_score
    y = np.asarray(y).astype(int)
    if y.sum() == 0:
        return float("nan")
    return float(average_precision_score(y, s))

# Fixed false-positive-rate and recall grids for averaging curves across splits.
FPR_GRID = np.linspace(0.0, 1.0, 100)
REC_GRID = np.linspace(0.0, 1.0, 100)

def _roc_on_grid(y, s):
    """ROC curve TPR interpolated on FPR_GRID; None if only one class is present."""
    from sklearn.metrics import roc_curve
    y = np.asarray(y).astype(int)
    if y.sum() == 0 or y.sum() == y.size:
        return None
    fpr, tpr, _ = roc_curve(y, s)
    return np.interp(FPR_GRID, fpr, tpr)

def _macro_roc(class_curves):
    """Macro-average ROC: mean TPR across class curves at each FPR_GRID point."""
    with_roc = [c for c in class_curves if c]
    if not with_roc:
        return []
    return [[float(x), float(np.mean([c[i][1] for c in with_roc]))] for i, x in enumerate(FPR_GRID)]

def _pr_on_grid(y, s):
    """Interpolated precision (max precision at recall >= r) on REC_GRID; None without positives."""
    from sklearn.metrics import precision_recall_curve
    y = np.asarray(y).astype(int)
    if y.sum() == 0:
        return None
    prec, rec, _ = precision_recall_curve(y, s)
    return np.array([prec[rec >= r - 1e-12].max() if np.any(rec >= r - 1e-12) else 0.0 for r in REC_GRID])

def _curve_with_sd(grid, mat, monotone=False):
    """Mean and SD of curves across splits as [x, mean, sd] rows; optionally made non-decreasing."""
    mat = np.asarray(mat, dtype=float)
    mean = mat.mean(axis=0)
    if monotone:
        mean = np.maximum.accumulate(mean)
    sd = mat.std(axis=0, ddof=1) if mat.shape[0] > 1 else np.zeros(mat.shape[1])
    return [[float(x), float(m), float(v)] for x, m, v in zip(grid, mean, sd)]

def _binary_metrics(y, prob, thr=0.5):
    """Sensitivity, specificity, PPV, NPV, F1, balanced accuracy and confusion counts at a threshold."""
    y = np.asarray(y).astype(int)
    pred = (np.asarray(prob) > thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    sen = tp / (tp + fn) if tp + fn else float("nan")
    spe = tn / (tn + fp) if tn + fp else float("nan")
    ppv = tp / (tp + fp) if tp + fp else float("nan")
    npv = tn / (tn + fn) if tn + fn else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan")
    bal = (sen + spe) / 2.0 if math.isfinite(sen) and math.isfinite(spe) else float("nan")
    return {"sen": sen, "spe": spe, "ppv": ppv, "npv": npv, "f1": f1, "bal": bal,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn}

def _macro_auc(Y, P):
    """Macro one-vs-rest AUC from one-hot labels Y and class probabilities P."""
    vals = [_auc(Y[:, k], P[:, k]) for k in range(P.shape[1])]
    return _nanmean(vals)

# ---- Hyperparameter search and inner cross-validation ----
def _search(space, evaluate, method="random", budget=10, seed=1):
    """Search a hyperparameter space by grid, random sampling or Bayesian TPE (optuna)."""
    import itertools
    global _TUNE_SCORES
    names = [k for k, v in space.items() if len(v) > 0]
    if not names:
        _TUNE_SCORES = []
        return {}, 0, "none"
    budget = max(1, int(budget or 1))
    if method == "bayes":
        try:
            import optuna
            optuna.logging.set_verbosity(optuna.logging.WARNING)

            full = 1
            for n in names:
                full *= len(space[n])
            target = min(budget, full)
            scores = {}
            ordered = {n: all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in space[n]) for n in names}

            def objective(trial):
                """Optuna objective: evaluate the sampled candidate once and cache its score."""
                global _TUNE
                idx = tuple(trial.suggest_int(n, 0, len(space[n]) - 1) if ordered[n]
                            else trial.suggest_categorical(n, list(range(len(space[n])))) for n in names)
                if idx in scores:
                    return scores[idx]
                params = {n: space[n][i] for n, i in zip(names, idx)}
                _say("tune", cand=len(scores) + 1, cands=target)
                _TUNE = (len(scores) + 1, target)
                try:
                    sc = evaluate(params)
                finally:
                    _TUNE = None
                scores[idx] = sc if math.isfinite(sc) else -1e9
                return scores[idx]

            def enough(study, _trial):
                """Stop the study once the target number of distinct candidates has been evaluated."""
                if len(scores) >= target:
                    study.stop()

            study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=int(seed), n_startup_trials=5))
            study.optimize(objective, n_trials=20 * target, callbacks=[enough], show_progress_bar=False)
            best = {n: space[n][study.best_params[n]] for n in names}
            return best, len(scores), "bayes"
        except ImportError:
            method = "random"
    if method == "grid":
        lists = [_even_subset(space[n], budget) for n in names]
        combos = [dict(zip(names, vals)) for vals in itertools.product(*lists)]
    else:
        full = 1
        for n in names:
            full *= len(space[n])
        rng = np.random.RandomState(int(seed))
        if full <= budget:
            combos = [dict(zip(names, vals)) for vals in itertools.product(*[space[n] for n in names])]
        else:
            seen, combos = set(), []
            while len(combos) < budget:
                idx = tuple(int(rng.randint(len(space[n]))) for n in names)
                if idx in seen:
                    continue
                seen.add(idx)
                combos.append({n: space[n][i] for n, i in zip(names, idx)})
        method = "random"
    global _TUNE
    mode = (_CANDS or {}).get("mode")
    if mode == "plan" and len(combos) > 1:
        raise _CandStop({"cands": len(combos)})
    if mode == "eval":
        a, b = _CANDS["cand"]
        scores = []
        for i in range(a, min(b, len(combos))):
            _say("tune", cand=i + 1, cands=len(combos))
            _TUNE = (i + 1, len(combos))
            try:
                scores.append(json.dumps(float(evaluate(combos[i])), allow_nan=True))
            finally:
                _TUNE = None
        raise _CandStop({"cand": [a, b], "scores": scores})
    given = _CANDS["scores"] if mode == "given" else None
    if given is not None and len(given) != len(combos):
        raise ValueError(f"Expected {len(combos)} candidate scores, got {len(given)}.")
    _TUNE_SCORES = []
    best, best_sc = combos[0], -np.inf
    for i, c in enumerate(combos):
        if given is not None:
            sc = given[i]
        else:
            _say("tune", cand=i + 1, cands=len(combos))
            _TUNE = (i + 1, len(combos))
            try:
                sc = evaluate(c)
            finally:
                _TUNE = None
        _TUNE_SCORES.append(json.dumps(float(sc), allow_nan=True))
        if math.isfinite(sc) and sc > best_sc:
            best, best_sc = c, sc
    return best, len(combos), method

def _cv_score(X, target, strata, k_inner, seed, fit_predict, score_fn):
    """Mean inner-CV score of a fit_predict function; for LOOCV, score the pooled held-out predictions."""
    splits, loo = _inner_splits(strata, k_inner, seed)
    splits = list(splits)
    every = max(1, len(splits) // 10)

    def tick(k):
        if _TUNE and ((k + 1) % every == 0 or k + 1 == len(splits)):
            _say("tune", cand=_TUNE[0], cands=_TUNE[1], fold=k + 1, folds=len(splits))
    if loo:
        preds, ok = [None] * len(strata), []
        for k, (tr, va) in enumerate(splits):
            try:
                p = fit_predict(X[tr], _take(target, tr), X[va])
                preds[va[0]] = p[0]
                ok.append(va[0])
            except Exception:
                pass
            tick(k)
        if not ok:
            return float("nan")
        ok = np.sort(np.asarray(ok))
        return score_fn(_take(target, ok), np.asarray([preds[i] for i in ok]))
    scores = []
    for k, (tr, va) in enumerate(splits):
        try:
            p = fit_predict(X[tr], _take(target, tr), X[va])
            scores.append(score_fn(_take(target, va), p))
        except Exception:
            scores.append(float("nan"))
        tick(k)
    return _nanmean(scores)

def _take(target, idx):
    """Index a target array, or each array of a tuple target (e.g. survival time and event)."""
    if isinstance(target, tuple):
        return tuple(np.asarray(t)[idx] for t in target)
    return np.asarray(target)[idx]

# ---- Model hyperparameter spaces ----
def _lvl(space_kind, narrow, default, wide):
    """Pick the narrow, default or wide value for the requested search-space size."""
    return {"narrow": narrow, "wide": wide}.get(space_kind, default)

def _model_space(model, task, sk, p, n):
    """Hyperparameter candidates and defaults for a model at the given search-space size."""
    lg = np.logspace
    if model == "RF":
        return {
            "mtry": (var_seq(p, _lvl(sk, 3, 5, 8)), max(1, int(np.sqrt(p)))),
            "min.node.size": (_lvl(sk, [1, 3], [1, 3, 5], [1, 2, 3, 5, 10]), 1),
            "splitrule": (["gini", "extratrees"], "gini"),
        }
    if model == "SVM":
        e = _lvl(sk, range(-3, 4), range(-5, 6), range(-8, 9))
        return {"C": ([2.0 ** k for k in e], 1.0)}
    if model == "PLSDA":
        cap = max(1, min(_lvl(sk, 5, 10, 20), p, max(1, n - 2)))
        return {"ncomp": (list(range(1, cap + 1)), min(2, cap))}
    if model == "LOGIT":
        return {
            "C (inverse reg. strength)": (list(lg(*_lvl(sk, (-1, 1, 3), (-3, 2, 6), (-4, 3, 15)))), 1.0),
            "penalty (l1/l2)": (["l1", "l2"], "l2"),
            "class_weight": ([None, "balanced"], None),
        }
    if model == "ENET":
        return {
            "alpha (L1 ratio)": (_lvl(sk, [0.5], [0.1, 0.3, 0.5, 0.7, 0.9], [0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95]), 0.5),
            "lambda (penalty)": (list(lg(*_lvl(sk, (-2, -0.5, 4), (-3, 0, 8), (-4, 0.5, 14)))), 0.01),
        }
    if model == "XGB":
        return {
            "nrounds": (_lvl(sk, [100, 200], [50, 100, 200, 400], [50, 100, 200, 400, 800]), 100),
            "max_depth": (_lvl(sk, [2, 3], [2, 3, 4, 6], [1, 2, 3, 4, 6, 8]), 3),
            "eta": (_lvl(sk, [0.05, 0.1], [0.01, 0.05, 0.1, 0.3], [0.005, 0.01, 0.05, 0.1, 0.2, 0.3]), 0.1),
            "subsample": (_lvl(sk, [0.8, 1.0], [0.6, 0.8, 1.0], [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]), 1.0),
            "colsample_bytree": (_lvl(sk, [0.6, 1.0], [0.3, 0.6, 1.0], [0.1, 0.3, 0.5, 0.7, 1.0]), 1.0),
            "min_child_weight": (_lvl(sk, [1, 3], [1, 3, 5], [0.5, 1, 3, 5, 10]), 1),
            "gamma": (_lvl(sk, [0, 0.5], [0, 0.5, 1], [0, 0.1, 0.5, 1, 2, 5]), 0.0),
        }
    if model == "LGBM":
        return {
            "num_leaves": (_lvl(sk, [4, 8], [4, 8, 16, 31], [2, 4, 8, 16, 31, 63]), 15),
            "learning_rate": (_lvl(sk, [0.05, 0.1], [0.01, 0.05, 0.1, 0.2], [0.005, 0.01, 0.05, 0.1, 0.2, 0.3]), 0.1),
            "feature_fraction": (_lvl(sk, [0.6, 1.0], [0.3, 0.6, 1.0], [0.1, 0.3, 0.5, 0.7, 1.0]), 1.0),
            "min_data_in_leaf": (_lvl(sk, [3, 5], [2, 5, 10], [1, 2, 3, 5, 10, 20]), 5),
            "n_estimators": (_lvl(sk, [100, 200], [50, 100, 200, 400], [50, 100, 200, 400, 800]), 100),
        }
    if model == "CATB":
        return {
            "depth": (_lvl(sk, [4], [4, 6], [2, 4, 6, 8]), 6),
            "learning_rate": (_lvl(sk, [0.1], [0.05, 0.1, 0.3], [0.01, 0.03, 0.05, 0.1, 0.3]), 0.1),
            "l2_leaf_reg": (_lvl(sk, [3], [1, 3, 10], [0.5, 1, 3, 5, 10, 30]), 3.0),
            "iterations": (_lvl(sk, [50], [50, 100], [50, 100, 200]), 100),
        }
    if model == "MLP":
        return {
            "hidden units": (_lvl(sk, [(32,), (64,)], [(16,), (32,), (64,), (32, 16)], [(8,), (16,), (32,), (64,), (128,), (32, 16), (64, 32)]), (32,)),
            "learning rate": (_lvl(sk, [1e-3, 3e-3], [1e-3, 3e-3, 1e-2], [3e-4, 1e-3, 3e-3, 1e-2, 3e-2]), 1e-3),
            "L2 weight decay (alpha)": (_lvl(sk, [1e-4, 1e-2], [1e-5, 1e-4, 1e-3, 1e-2, 1e-1], [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]), 1e-4),
        }
    if model == "COXPH":
        return {"alpha (ridge penalty)": (list(lg(*_lvl(sk, (-2, 0, 3), (-3, 1, 9), (-4, 2, 13)))), 0.1)}
    if model == "COXNET":
        return {
            "l1_ratio": (_lvl(sk, [0.5], [0.1, 0.3, 0.5, 0.7, 0.9], [0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95]), 0.5),
            "penalty strength": ([float(v) for v in lg(*_lvl(sk, (-1, -0.3, 3), (-2, 0, 9), (-3, 0, 13))) if v < 1.0]
                                 + ([] if sk == "narrow" else [0.7, 0.8]), 0.1),
        }
    if model == "GBS":
        return {
            "n_estimators": (_lvl(sk, [100, 200], [50, 100, 200, 400], [50, 100, 200, 400, 800]), 100),
            "learning_rate": (_lvl(sk, [0.05, 0.1], [0.01, 0.05, 0.1, 0.3], [0.005, 0.01, 0.05, 0.1, 0.2, 0.3]), 0.1),
            "subsample": (_lvl(sk, [0.8, 1.0], [0.6, 0.8, 1.0], [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]), 1.0),
        }
    if model == "RSF":
        sq = max(1, int(np.sqrt(p)))
        return {
            "n_estimators": ([100], 100),
            "min_samples_leaf": (_lvl(sk, [3, 5], [3, 5, 10, 15], [1, 3, 5, 10, 15, 20]), 3),
            "max_features": (sorted({max(1, int(np.log2(p))), sq, min(p, 2 * sq), max(1, int(0.33 * p))})
                             if sk != "narrow" else [sq], sq),
        }
    raise ValueError(f"Unknown model '{model}'.")

def _split_space(model, task, tune, p, n):
    """Split a model's space into tuned parameters (with candidates) and fixed ones (default values)."""
    full = _model_space(model, task, (tune or {}).get("space", "default"), p, n)
    selected = (tune or {}).get("params")
    if selected is None:
        selected = list(full.keys())
    space, fixed = {}, {}
    for name, (cands, default) in full.items():
        if name in selected and len(cands) > 1:
            space[name] = list(cands)
        else:
            fixed[name] = default if name not in selected else cands[0]
    return space, fixed

# ---- CatBoost ----
# catboost 1.2.10 (CPU, Plain boosting, symmetric trees, numeric features) ported from its source. With
# random_strength=0 and bootstrap_type="No" the trees and predictions equal catboost's; with its defaults the
# random draws differ and the rest is the same algorithm.

_EXPD_SBIT = 11
_EXPD_TBL = (np.power(2.0, np.arange(1 << _EXPD_SBIT) * (1.0 / (1 << _EXPD_SBIT))).view(np.uint64)
             & np.uint64((1 << 52) - 1))

def _fastexp(x):
    """catboost's exp (FastExpWithInfInplace, fmath expd_v): a 2^(i/2048) table times a cubic in the remainder, operation by operation as the SSE2 / AVX2 code."""
    s_ = 1 << _EXPD_SBIT
    a = s_ / math.log(2.0)
    ra = 1 / a
    b = float(3 << 51)
    x = np.minimum(np.maximum(np.asarray(x, dtype=float), -708.39641853226408), 709.78272569338397)
    d = x * a
    d = d + b
    di = d.view(np.uint64)
    iax = _EXPD_TBL[(di & np.uint64(s_ - 1)).astype(np.int64)]
    t = (d - b) * ra - x
    u = (((di + np.uint64((1 << (_EXPD_SBIT + 10)) - s_)) >> np.uint64(_EXPD_SBIT)) << np.uint64(52)) | iax
    y = (3.0000000027955394 - t) * (t * t)
    y = y * 0.16666666685227835064
    y = (y - t) + 1.0
    return y * u.view(np.float64)

def _fastlogf(x):
    """catboost FastLogf / VectorFastLogf (library/cpp/fast_log): the value as float32, then the bit-level log approximation, all in float32."""
    f = np.atleast_1d(np.asarray(x, dtype=np.float64)).astype(np.float32)
    i = f.view(np.int32)
    mx = ((i & 0x007FFFFF) | 0x3F000000).astype(np.int32).view(np.float32)
    y = (i.astype(np.float32) * np.float32(1.1920928955078125e-7)).astype(np.float32)
    lg = ((y - np.float32(124.22551499)) - mx * np.float32(1.498030302)).astype(np.float32)
    lg = (lg - (np.float32(1.72587999) / (mx + np.float32(0.3520887068))).astype(np.float32)).astype(np.float32)
    return (lg * np.float32(0.69314718)).astype(np.float32)

def _greedy_logsum_borders(x, max_borders=254):
    """Split borders as catboost's GreedyLogSum (library/cpp/grid_creator, unweighted bins): bins of the sorted float32 values are split near their middle value, the bin with the best log(left) + log(right) - log(size) first, through a std::priority_queue (libc++ heap order), until max_borders borders; each border is 0.5f * a + 0.5f * b of the values on either side."""
    V = np.sort(np.asarray(x, dtype=np.float32))

    def score(s, e, pos):
        if pos == s or pos == e:
            return -math.inf
        return math.log(pos - s + 1e-8) + math.log(e - pos + 1e-8) - math.log(e - s + 1e-8)

    def make(s, e):
        mid = s + (e - s) // 2
        lb = s + int(np.searchsorted(V[s:mid], V[mid], side="left"))
        ub = mid + int(np.searchsorted(V[mid:e], V[mid], side="right"))
        sl, sr = score(s, e, lb), score(s, e, ub)
        best = lb if sl >= sr else ub
        return [sl if best == lb else sr, s, e, best]

    def sift_up(h, i):
        """Move h[i] up while its parent scores lower."""
        x = h[i]
        while i > 0 and h[(i - 1) // 2][0] < x[0]:
            h[i] = h[(i - 1) // 2]
            i = (i - 1) // 2
        h[i] = x

    def pop(h):
        """libc++ pop_heap: Floyd's sift of the hole to a leaf, then the last element sifted up there."""
        top, n = h[0], len(h)
        if n == 1:
            h.pop()
            return top
        hole = 0
        while 2 * hole + 1 < n:
            c = 2 * hole + 1
            if c + 1 < n and h[c][0] < h[c + 1][0]:
                c += 1
            h[hole] = h[c]
            hole = c
        last = h.pop()
        if hole != n - 1:
            h[hole] = last
            sift_up(h, hole)
        return top

    if V.size == 0:
        return V
    heap = [make(0, V.size)]
    while len(heap) <= max_borders and heap[0][3] not in (heap[0][1], heap[0][2]):
        _, s, e, best = pop(heap)
        for part in (make(s, best), make(best, e)):
            heap.append(part)
            sift_up(heap, len(heap) - 1)
    borders = {np.float32(np.float32(0.5) * V[s - 1] + np.float32(0.5) * V[s]) for _sc, s, _e, _b in heap if s != 0}
    return np.array(sorted(borders), dtype=np.float32)

def _mvs_threshold(c, sample_size):
    """MVS threshold t with sum(min(1, c / t)) = sample_size over the sorted values c (mvs.cpp CalculateThreshold)."""
    n = c.size
    csum = np.concatenate([[0.0], np.cumsum(c)])
    for k in range(n, 0, -1):
        room = sample_size - (n - k)
        t = csum[k] / room if room > 0 else math.inf
        if (k == n or c[k] > t) and c[k - 1] <= t:
            return t
    return c[0]

class _CatBoost:
    """CatBoostClassifier (catboost 1.2.10 defaults) for numeric features: GreedyLogSum borders (254) on float32 values; symmetric trees chosen by the Cosine score with bootstrap weights and random-strength noise that shrinks as the model grows; Newton leaves on all rows without bootstrap weights (10 iterations with AnyImprovement backtracking for Logloss, 1 for MultiClass, and 1 when there are fewer than 200 trees and 20 features); MVS bootstrap (subsample 0.8) for Logloss, Bayesian (temperature 1) for MultiClass; leaf values times the learning rate; no boosting from the average."""
    def __init__(self, iterations=100, learning_rate=0.1, depth=6, l2_leaf_reg=3.0, K=2, random_strength=1.0,
                 bootstrap_type=None, subsample=0.8, bagging_temperature=1.0, leaf_estimation_iterations=None,
                 border_count=254, seed=0):
        """Store the settings (real-valued ones as float32, as catboost keeps them); bootstrap_type None means catboost's default for the loss."""
        f32 = lambda v: float(np.float32(v))
        self.it, self.lr, self.depth, self.l2 = int(iterations), f32(learning_rate), int(depth), f32(l2_leaf_reg)
        self.K, self.rs, self.bc, self.seed = int(K), f32(random_strength), int(border_count), int(seed)
        self.boot = bootstrap_type or ("MVS" if self.K == 2 else "Bayesian")
        self.subsample, self.bt = f32(subsample), f32(bagging_temperature)
        self.lei_set = leaf_estimation_iterations

    def _ders(self, F, Y, E=None):
        """First derivatives of the log-likelihood (target - probability) and, for Logloss, the second derivatives; for MultiClass the class probabilities instead of the second derivatives. For Logloss catboost keeps exp(raw score) as E, a running product over the trees, and p = 1 - 1 / (1 + E)."""
        if self.D == 1:
            e = np.exp(F[:, 0]) if E is None else E
            p = 1 - 1 / (1 + e)
            return (Y[:, 0] - p)[:, None], (-p * (1 - p))[:, None]
        e = np.exp(F - F.max(axis=1, keepdims=True))
        p = e / e.sum(axis=1, keepdims=True)
        return Y - p, p

    def _loss_logloss(self, F, delta, y, E=None):
        """Logloss as catboost's backtracking objective computes it (EvalErrorsWithLeaves): rows in blocks of 4096 whose sums are added in order; the mean over all rows. delta is each row's exp(leaf step)."""
        e = np.exp(F[:, 0]) if E is None else E
        total = 0.0
        for i in range(0, e.size, 4096):
            total += self._loss_block(e[i:i + 4096], delta[i:i + 4096], y[i:i + 4096])
        return total / e.size

    def _loss_block(self, e, delta, y):
        """Summed Logloss of one block (TCrossEntropyMetric with exponentiated approxes): FastLogf, four float32 lanes summed in order and joined pairwise, the last n mod 4 rows in double."""
        n = e.size
        n4 = n - n % 4
        prob = (y == 1).astype(np.float32)
        ea = e[:n4] * delta[:n4]
        ne = _fastlogf(e[:n4]) + _fastlogf(delta[:n4])
        ne1 = _fastlogf(ea + 1.0)
        val = np.where(ea > np.finfo(np.float64).max, (np.float32(1) - prob[:n4]) * ne,
                       ne1 - prob[:n4] * ne).astype(np.float32)
        s0 = 0.0
        if n4:
            lanes = np.add.accumulate(val.reshape(-1, 4), axis=0, dtype=np.float32)[-1]
            s0 = float(np.float32(np.float32(lanes[0] + lanes[1]) + np.float32(lanes[2] + lanes[3])))
        for i in range(n4, n):
            ex = float(e[i])
            nex = float(_fastlogf(ex)[0]) + float(_fastlogf(delta[i])[0])
            ex *= float(delta[i])
            s0 += ((float(_fastlogf(1.0 + ex)[0]) - float(prob[i]) * nex) if math.isfinite(ex)
                   else (1.0 - float(prob[i])) * nex)
        return s0

    def _loss_multi(self, F, y):
        """Mean MultiClass loss (backtracking only when leaf iterations are set above 1)."""
        m = F.max(axis=1)
        lse = m + np.log(np.exp(F - m[:, None]).sum(axis=1))
        return float(np.mean(lse - F[np.arange(len(y)), y]))

    def _bucket_stats(self, Bq, f0, f1, leaf, k, sides, wder, w):
        """Per-bucket sums of weighted derivatives and weights for features f0:f1 over the 2^k leaves, in catboost's order: rows summed in order; with tree-level caching, at each depth the smaller side of the last split is summed and the larger side is the parent minus it (calc_score_cache FixUpStats)."""
        nb, D = self.nb, self.D
        pc = f1 - f0
        B = Bq[:, f0:f1]
        fi = np.arange(pc)[None, :]

        def sums(rows, half):
            idx = ((fi * half + (leaf[rows] & (half - 1))[:, None]) * nb + B[rows]).ravel()
            ws = np.bincount(idx, weights=np.repeat(w[rows], pc), minlength=pc * half * nb).reshape(pc, half, nb)
            gs = [np.bincount(idx, weights=np.repeat(wder[rows, d], pc), minlength=pc * half * nb).reshape(pc, half, nb)
                  for d in range(D)]
            return gs, ws

        if not self.cache_levels:
            return sums(np.arange(len(leaf)), 1 << k)
        G, W = sums(np.arange(len(leaf)), 1)
        for m in range(1, k + 1):
            half = 1 << (m - 1)
            sv = sides[m - 1]
            rows = np.nonzero(((leaf >> (m - 1)) & 1) == sv)[0]
            gS, wS = sums(rows, half)
            gN = [np.concatenate((s_, g_ - s_) if sv == 0 else (g_ - s_, s_), axis=1) for g_, s_ in zip(G, gS)]
            wN = np.concatenate((wS, W - wS) if sv == 0 else (W - wS, wS), axis=1)
            G, W = gN, wN
        return G, W

    def _best_split(self, Bq, leaf, k, sides, der, w, sd, rng, score_before):
        """catboost's split choice at depth k: Cosine scores of every (feature, border) summed over leaves and outputs in its order; the best border of each feature, then the feature with the largest gain over the previous level's score (first wins), each with its own normal noise of standard deviation sd. Returns (score, feature, border index) or (score_before, None, None)."""
        n, p = Bq.shape
        nb, L, l2 = self.nb, 1 << k, self.l2c
        wder = der * w[:, None]
        best = (-math.inf, score_before, None, None)
        chunk = max(1, int(4e6 // max(1, L * nb * (self.D + 1))))
        for f0 in range(0, p, chunk):
            f1 = min(p, f0 + chunk)
            G, W = self._bucket_stats(Bq, f0, f1, leaf, k, sides, wder, w)
            num = np.zeros((f1 - f0, nb - 1))
            den = np.full((f1 - f0, nb - 1), 1e-100)
            cW = np.cumsum(W, axis=2)
            Wf = cW[:, :, :-1]
            Wt = np.subtract.accumulate(np.concatenate((cW[:, :, -1:], W[:, :, :-1]), axis=2), axis=2)[:, :, 1:]
            inv_f = np.where(Wf > 0, 1.0 / (Wf + l2), 0.0)
            inv_t = np.where(Wt > 0, 1.0 / (Wt + l2), 0.0)
            for d in range(self.D):
                cG = np.cumsum(G[d], axis=2)
                Gf = cG[:, :, :-1]
                Gt = np.subtract.accumulate(np.concatenate((cG[:, :, -1:], G[d][:, :, :-1]), axis=2), axis=2)[:, :, 1:]
                af, at = Gf * inv_f, Gt * inv_t
                dpf, dpt = af * Gf, at * Gt
                d2f, d2t = (af * af) * Wf, (at * at) * Wt
                for l in range(L):
                    num += dpf[:, l] + dpt[:, l]
                    den += d2f[:, l] + d2t[:, l]
            score = num / np.sqrt(den)
            valid = self.valid[f0:f1, :nb - 1]
            noisy = score + rng.normal(0.0, sd, size=score.shape) if sd > 0 else score
            noisy = np.where(valid, noisy, -np.inf)
            for i in range(f1 - f0):
                if not valid[i].any():
                    continue
                b = int(np.argmax(noisy[i]))
                inst = float(score[i, b]) + (float(rng.normal(0.0, sd)) if sd > 0 else 0.0)
                gain = inst - score_before
                if gain > best[0]:
                    best = (gain, inst, f0 + i, b)
        return best[1], best[2], best[3]

    def _leaf_values(self, leaf, L, F, Y, y, E=None):
        """Newton leaf values on all rows (catboost's gradient walker): with more than one iteration a step is halved until the loss falls, each try counting as an iteration; times the learning rate."""
        D = self.D
        total = np.zeros((L, D))
        Fc = F.copy()
        Ec = None if E is None else E.copy()
        backtrack = self.lei > 1
        n = len(y)
        loss = (self._loss_logloss(Fc, np.ones(n), y, Ec) if D == 1 else self._loss_multi(Fc, y)) if backtrack else 0.0
        cnt = np.bincount(leaf, minlength=L)
        it = 0
        while it < self.lei:
            der1, der2 = self._ders(Fc, Y, Ec)
            step = np.zeros((L, D))
            if D == 1:
                sd = np.bincount(leaf, weights=der1[:, 0], minlength=L)
                sh = np.bincount(leaf, weights=der2[:, 0], minlength=L)
                step[:, 0] = np.where(cnt > 0, sd / (-sh + self.l2c), 0.0)
            else:
                l2 = self.l2
                for l in np.nonzero(cnt)[0]:
                    Pl = der2[leaf == l]
                    H = Pl.T @ Pl - np.diag(Pl.sum(axis=0))
                    top = float(np.float32(max(l2, float(np.max(-np.diag(H))))))
                    adj = max(l2, float(np.float32(top) * np.finfo(np.float32).eps))
                    step[l] = np.linalg.solve(adj * np.eye(D) - H, der1[leaf == l].sum(axis=0))
            if not backtrack:
                Fc = Fc + step[leaf]
                if Ec is not None:
                    Ec = Ec * _fastexp(step[:, 0])[leaf]
                total += step
                it += 1
                continue
            scale = 1.0
            while True:
                new = (self._loss_logloss(Fc, _fastexp(scale * step[:, 0])[leaf], y, Ec) if D == 1
                       else self._loss_multi(Fc + scale * step[leaf], y))
                if new < loss:
                    loss = new
                    Fc = Fc + scale * step[leaf]
                    if Ec is not None:
                        Ec = Ec * _fastexp(scale * step[:, 0])[leaf]
                    total += scale * step
                    break
                scale /= 2
                it += 1
                if it >= self.lei:
                    break
            it += 1
        return total * self.lr

    def _sample_weights(self, der, prev, n, rng):
        """Bootstrap weights of one tree: none, Bayesian powf(-FastLogf(U), temperature), or MVS (rows kept with probability min(1, sqrt(|der|^2 + lambda) / threshold), weighted 1 / probability; lambda from the previous tree's leaf values, or from the derivatives for the first tree)."""
        if self.boot == "No" or (self.boot == "Bayesian" and self.bt == 0) or (self.boot == "MVS" and self.subsample >= 1):
            return np.ones(n)
        if self.boot == "Bayesian":
            u = rng.uniform(0.0, 1.0, n)
            return np.power(-_fastlogf(u + 1e-100), np.float32(self.bt)).astype(np.float32).astype(float)
        g2 = (der ** 2).sum(axis=1)
        base = np.sqrt((prev ** 2).sum(axis=1)) if prev is not None else np.sqrt(g2)
        lam = float(np.mean(base)) ** 2
        cand = np.sqrt(g2 + lam)
        thr = _mvs_threshold(np.sort(cand), self.subsample * n)
        prob = np.where(cand > thr, 1.0, cand / thr)
        r = rng.uniform(0.0, 1.0, n)
        return np.where(prob > np.finfo(float).eps, (1.0 / np.maximum(prob, 1e-300)) * (r < prob), 0.0)

    def fit(self, X, y):
        """Fit the trees one by one, then the PredictionValuesChange importance."""
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y).astype(int)
        n, p = X.shape
        rng = np.random.RandomState(self.seed)
        self.D = 1 if self.K == 2 else self.K
        if self.lei_set is not None:
            self.lei = int(self.lei_set)
        elif self.it < 200 and p < 20:
            self.lei = 1
        else:
            self.lei = 10 if self.K == 2 else 1
        self.borders_ = [_greedy_logsum_borders(X[:, j], self.bc) for j in range(p)]
        self.nb = max(2, max(b.size for b in self.borders_) + 1)
        self.l2c = self.l2
        self.cache_levels = (1 << self.depth) * self.D < 640
        self.valid = np.zeros((p, self.nb), bool)
        for j, b in enumerate(self.borders_):
            self.valid[j, :b.size] = True
        Bq = np.stack([np.searchsorted(b, X[:, j], side="left") for j, b in enumerate(self.borders_)], axis=1)
        Y = (y == 1).astype(float)[:, None] if self.D == 1 else np.eye(self.K)[y]
        F = np.zeros((n, self.D))
        self.trees_, self.counts_ = [], []
        E = np.ones(n) if self.D == 1 else None
        prev = None
        for t in range(self.it):
            der, _ = self._ders(F, Y, E)
            w = self._sample_weights(der, prev, n, rng)
            sd = 0.0
            if self.rs > 0:
                left = math.exp(math.log(n) - t * self.lr)
                sd = self.rs * math.sqrt(float((der ** 2).sum()) / n) * left / (1.0 + left)
            leaf_cb = np.zeros(n, dtype=int)
            cut, sides = [], []
            score = 0.0
            sampled = w > 0
            for k in range(self.depth):
                score, j, b = self._best_split(Bq, leaf_cb, k, sides, der, w, sd, rng, score)
                if j is None:
                    break
                cut.append((int(j), int(b)))
                bit = (Bq[:, j] > b).astype(int)
                leaf_cb = leaf_cb | (bit << k)
                sides.append(0 if 2 * int(bit[sampled].sum()) > int(sampled.sum()) else 1)
                occ = np.bincount(leaf_cb, minlength=1 << len(cut)) > 0
                lo = np.arange(1 << len(cut))
                red = next((i for i in range(len(cut)) if not np.any(occ[lo[(lo >> i) & 1 == 0]] & occ[lo[(lo >> i) & 1 == 0] | (1 << i)])), -1)
                if red >= 0:
                    del cut[red]
                    break
            leaf = np.zeros(n, dtype=int)
            for j, b in cut:
                leaf = leaf * 2 + (Bq[:, j] > b).astype(int)
            splits = [(j, float(self.borders_[j][b])) for j, b in cut]
            vals = self._leaf_values(leaf, 1 << len(splits), F, Y, y, E)
            self.trees_.append((splits, vals))
            self.counts_.append(np.bincount(leaf, minlength=1 << len(splits)).astype(float))
            prev = vals
            F = F + vals[leaf]
            if E is not None:
                E = E * _fastexp(vals[:, 0])[leaf]
        self.imp_ = self._prediction_values_change(p)
        return self

    def _prediction_values_change(self, p):
        """catboost's default feature importance (PredictionValuesChange, fstr CalcEffect): for each split, over the leaf pairs that differ only in it, sum((value - weighted mean)^2 * training rows); in percent."""
        res = np.zeros(p)
        for (splits, vals), cnt in zip(self.trees_, self.counts_):
            depth = len(splits)
            for k, (j, _b) in enumerate(splits):
                bit = 1 << (depth - 1 - k)
                for l in range(1 << depth):
                    o = l ^ bit
                    if o < l or cnt[l] == 0 or cnt[o] == 0:
                        continue
                    avg = (vals[l] * cnt[l] + vals[o] * cnt[o]) / (cnt[l] + cnt[o])
                    res[j] += float(((vals[l] - avg) ** 2 * cnt[l] + (vals[o] - avg) ** 2 * cnt[o]).sum())
        total = res.sum()
        return res / total * 100.0 if total > 0 else res

    def raw(self, X):
        """Raw scores (log-odds, or one value per class) summed over the trees."""
        X = np.asarray(X, dtype=np.float32)
        F = np.zeros((X.shape[0], self.D))
        for splits, vals in self.trees_:
            leaf = np.zeros(X.shape[0], dtype=int)
            for j, bd in splits:
                leaf = leaf * 2 + (X[:, j] > np.float32(bd)).astype(int)
            F += vals[leaf]
        return F

    def predict_proba(self, X):
        """Class probabilities via the sigmoid (binary) or softmax (multiclass) of the raw scores."""
        F = self.raw(X)
        if self.D == 1:
            p1 = 1.0 / (1.0 + np.exp(-F[:, 0]))
            return np.column_stack([1 - p1, p1])
        e = np.exp(F - F.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

# ---- Elastic-net logistic regression (glmnet) ----
class _GlmnetLogit:
    """Elastic-net logistic (two classes) or multinomial regression fitted as R glmnet does: penalized log-likelihood -loglik/n + lam * (alpha * |b|_1 + (1 - alpha) / 2 * |b|^2) with unpenalized intercepts, by iteratively reweighted least squares and cyclic coordinate descent with active-set KKT checks, warm-started along a path from lam_max. Multinomial: glmnet's "ungrouped" penalty, one class at a time with the others fixed. Exposes coef_, intercept_, classes_ and predict_proba as scikit-learn's LogisticRegression."""

    def __init__(self, lam, alpha, tol=1e-14, max_outer=500):
        """Store the penalty strength, the L1 share and the convergence settings."""
        self.lam, self.alpha, self.tol, self.max_outer = float(lam), float(alpha), tol, max_outer

    @staticmethod
    def _cd(XT, X, w, r, b, b0, l1, l2, n, tol):
        """Weighted least squares with an elastic-net penalty by cyclic coordinate descent: minimize sum(w * (r - dX b - db0)^2) / (2n) + l1 |b|_1 + l2 / 2 |b|^2 from b, b0, where r is the working residual for the current b, b0. Updates b and r in place; returns the new b0."""
        xw2 = (w[None, :] * XT ** 2).sum(axis=1) / n
        WXT = XT * w[None, :]
        den = (xw2 + l2).tolist()
        xw2l = xw2.tolist()
        sw = float(w.sum())
        active = set(np.nonzero(b)[0].tolist())
        for _kkt in range(100):
            for _sweep in range(10000):
                maxd = 0.0
                d0 = float(w @ r) / sw
                if d0 != 0.0:
                    b0 += d0
                    r -= d0
                    maxd = max(maxd, sw / n * d0 * d0)
                for j in active:
                    bj = float(b[j])
                    rho = float(WXT[j] @ r) / n + xw2l[j] * bj
                    nb = math.copysign(max(abs(rho) - l1, 0.0), rho) / den[j]
                    if nb != bj:
                        r -= XT[j] * (nb - bj)
                        b[j] = nb
                        maxd = max(maxd, xw2l[j] * (nb - bj) ** 2)
                if maxd < tol:
                    break
            rho_all = (WXT @ r) / n + xw2 * b
            viol = np.nonzero((b == 0) & (np.abs(rho_all) > l1))[0]
            if viol.size == 0:
                break
            active |= set(viol.tolist())
        return b0

    def _objective(self, X, Y, B, b0, lam):
        """Penalized objective: mean negative log-likelihood plus the elastic-net penalty."""
        E = X @ B.T + b0
        if Y.shape[1] == 1:
            nll = float(np.mean(np.logaddexp(0.0, E[:, 0]) - Y[:, 0] * E[:, 0]))
        else:
            mx = E.max(axis=1, keepdims=True)
            nll = float(np.mean(mx[:, 0] + np.log(np.exp(E - mx).sum(axis=1)) - (Y * E).sum(axis=1)))
        return nll + lam * (self.alpha * float(np.abs(B).sum()) + (1 - self.alpha) / 2 * float((B * B).sum()))

    def _fit(self, X, Y):
        """IRLS along the warm-start path, one class block at a time for several classes (one block for two classes). Intermediate penalties are solved loosely; the requested one to tol. Returns (coefficients, intercepts), the intercepts of several classes centered as glmnet reports them."""
        n, p = X.shape
        K = Y.shape[1]
        XT = np.ascontiguousarray(X.T)
        pk = Y.mean(axis=0)
        B = np.zeros((K, p))
        if K == 1:
            b0 = np.log(pk / (1 - pk))
            lam_max = float(np.max(np.abs(XT @ (Y[:, 0] - pk[0])))) / n / max(self.alpha, 1e-3)
        else:
            b0 = np.log(pk) - np.log(pk).mean()
            lam_max = float(np.max(np.abs(XT @ (Y - pk)))) / n / max(self.alpha, 1e-3)
        path = self._path(lam_max)
        for step, lam in enumerate(path):
            last = step == len(path) - 1
            l1, l2 = lam * self.alpha, lam * (1 - self.alpha)
            tol_end, rel = (self.tol, 1e-13) if last else (1e-8, 1e-7)
            f_old = self._objective(X, Y, B, b0, lam)
            tol = 1e-8
            for _ in range(self.max_outer):
                for k in range(K):
                    E = X @ B.T + b0
                    if K == 1:
                        P = 1.0 / (1.0 + np.exp(-E))
                    else:
                        E -= E.max(axis=1, keepdims=True)
                        P = np.exp(E)
                        P /= P.sum(axis=1, keepdims=True)
                    w = np.maximum(P[:, k] * (1 - P[:, k]), 1e-5)
                    r = (Y[:, k] - P[:, k]) / w
                    bk = B[k].copy()
                    b0[k] = self._cd(XT, X, w, r, bk, float(b0[k]), l1, l2, n, tol)
                    B[k] = bk
                if K > 1:
                    B -= self._centre(B)[None, :]
                f = self._objective(X, Y, B, b0, lam)
                if abs(f_old - f) <= rel * max(1.0, abs(f)) and tol <= tol_end:
                    break
                tol = max(tol_end, min(tol, abs(f_old - f) * 1e-3))
                f_old = f
        return B, (b0 if K == 1 else b0 - b0.mean())

    def _centre(self, B):
        """Shift per feature that minimizes the penalty of its class coefficients (glmnet's elc step): the softmax is unchanged by a common shift, so this lowers the objective along the direction class-by-class updates move slowly in. Minimizes sum_k alpha |b_k - c| + (1 - alpha) / 2 (b_k - c)^2 over the breakpoints b_k and each segment's stationary point."""
        K = B.shape[0]
        S = np.sort(B, axis=0)
        a = self.alpha
        cands = [S]
        if a < 1:
            tot = B.sum(axis=0)
            for m in range(K + 1):
                c = (tot + a * (K - 2 * m) / (1 - a)) / K
                lo = S[m - 1] if m > 0 else np.full(B.shape[1], -np.inf)
                hi = S[m] if m < K else np.full(B.shape[1], np.inf)
                cands.append(np.where((c > lo) & (c < hi), c, S[0])[None, :])
        C = np.concatenate(cands, axis=0)
        D = B[None, :, :] - C[:, None, :]
        g = (a * np.abs(D) + (1 - a) / 2 * D * D).sum(axis=1)
        return C[np.argmin(g, axis=0), np.arange(B.shape[1])]

    def _path(self, lam_max):
        """Warm-start path: penalties falling geometrically from lam_max to lam by at most 30% a step."""
        if self.lam >= lam_max:
            return [self.lam]
        steps = int(math.ceil(math.log(lam_max / self.lam) / -math.log(0.7)))
        return list(np.exp(np.linspace(math.log(lam_max), math.log(self.lam), steps + 1))[1:])

    def fit(self, X, y):
        """Fit on the classes present in y (two classes: logistic; more: multinomial)."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        if self.classes_.size == 2:
            self.coef_, self.intercept_ = self._fit(X, (y == self.classes_[1]).astype(float)[:, None])
        else:
            self.coef_, self.intercept_ = self._fit(X, (y[:, None] == self.classes_[None, :]).astype(float))
        return self

    def decision_function(self, X):
        """Linear predictor: one column for two classes, one per class otherwise."""
        E = np.asarray(X, dtype=float) @ self.coef_.T + self.intercept_
        return E[:, 0] if self.classes_.size == 2 else E

    def predict_proba(self, X):
        E = np.asarray(X, dtype=float) @ self.coef_.T + self.intercept_
        if self.classes_.size == 2:
            p1 = 1.0 / (1.0 + np.exp(-E[:, 0]))
            return np.column_stack([1 - p1, p1])
        E -= E.max(axis=1, keepdims=True)
        P = np.exp(E)
        return P / P.sum(axis=1, keepdims=True)

# ---- Classifiers ----
class _Clf:
    """Common wrapper around the supported classifiers: fit, class probabilities, coefficients and importance."""

    def __init__(self, model, params, seed, K, n_jobs=1):
        self.model, self.params, self.seed, self.K = model, dict(params), int(seed), K
        self.kind = "other"

    def fit(self, X, y, n_trees=None):
        """Build and fit the estimator for the model code (RF, SVM, PLSDA, LOGIT, ENET, XGB, LGBM, MLP, CATB)."""
        m, P, s, K = self.model, self.params, self.seed, self.K
        if m == "RF":
            from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
            Est = ExtraTreesClassifier if P.get("splitrule") == "extratrees" else RandomForestClassifier
            self.est = Est(n_estimators=int(n_trees or 100), max_features=int(min(P["mtry"], X.shape[1])),
                           min_samples_split=int(P["min.node.size"]) + 1, random_state=s, n_jobs=1)
            self.kind = "tree_sk"
        elif m == "SVM":
            from sklearn.svm import SVC
            self.est = SVC(kernel="linear", C=float(P["C"]), probability=True, random_state=s)
            self.kind = "linear"
        elif m == "PLSDA":
            from sklearn.cross_decomposition import PLSRegression
            nc = int(max(1, min(P["ncomp"], X.shape[1], X.shape[0] - 1)))
            self.est = PLSRegression(n_components=nc, scale=False)
            self.est.fit(X, np.eye(K)[y])
            self.kind = "linear"
            return self
        elif m == "LOGIT":
            from sklearn.linear_model import LogisticRegression
            if P.get("_glm"):
                # Untuned LOGIT: L2 with C=1 rather than unpenalized, because an unpenalized fit separates the
                # classes when features approach the sample size and its Wald z importance collapses.
                self.est = LogisticRegression(penalty="l2", solver="lbfgs", max_iter=2000)
            else:
                pen = P.get("penalty (l1/l2)", "l2")
                self.est = LogisticRegression(penalty=pen, C=float(P.get("C (inverse reg. strength)", 1.0)),
                                              class_weight=P.get("class_weight"),
                                              solver="saga" if pen == "l1" else "lbfgs",
                                              max_iter=3000, tol=1e-4, random_state=s)
            self.kind = "linear"
        elif m == "ENET":
            self.est = _GlmnetLogit(float(P["lambda (penalty)"]), float(P["alpha (L1 ratio)"]))
            self.kind = "linear"
        elif m == "XGB":
            import xgboost as xgb
            kw = dict(n_estimators=int(P["nrounds"]), max_depth=int(P["max_depth"]), learning_rate=float(P["eta"]),
                      subsample=float(P["subsample"]), colsample_bytree=float(P["colsample_bytree"]),
                      min_child_weight=float(P["min_child_weight"]), gamma=float(P["gamma"]),
                      tree_method="hist", n_jobs=1, random_state=s, verbosity=0)
            if K > 2:
                kw.update(objective="multi:softprob", num_class=K)
            else:
                kw.update(objective="binary:logistic")
            self.est = xgb.XGBClassifier(**kw)
            self.kind = "xgb"
        elif m == "LGBM":
            import lightgbm as lgb
            self.est = lgb.LGBMClassifier(num_leaves=int(P["num_leaves"]), learning_rate=float(P["learning_rate"]),
                                          colsample_bytree=float(P["feature_fraction"]),
                                          min_child_samples=int(P["min_data_in_leaf"]), min_child_weight=1e-3,
                                          n_estimators=int(P["n_estimators"]), random_state=s, n_jobs=1, verbose=-1)
            self.kind = "lgbm"
        elif m == "MLP":
            from sklearn.neural_network import MLPClassifier
            hl = P["hidden units"]
            hl = tuple(hl) if isinstance(hl, (list, tuple)) else (int(hl),)
            self.est = MLPClassifier(hidden_layer_sizes=hl, learning_rate_init=float(P["learning rate"]),
                                     max_iter=int(P.get("epochs", 200)), batch_size=min(16, X.shape[0]),
                                     alpha=float(P.get("L2 weight decay (alpha)", 1e-4)), random_state=s)
        elif m == "CATB":
            self.est = _CatBoost(iterations=int(P["iterations"]), learning_rate=float(P["learning_rate"]),
                                 depth=int(P["depth"]), l2_leaf_reg=float(P["l2_leaf_reg"]), K=K, seed=s)
            self.kind = "catb"
        else:
            raise ValueError(f"Unknown model '{m}'.")
        self.est.fit(X, y)
        return self

    def proba(self, X):
        """Class probability matrix with K columns; PLS-DA scores are turned into probabilities by softmax."""
        if self.model == "PLSDA":
            z = self.est.predict(X)
            z = z - z.max(axis=1, keepdims=True)
            e = np.exp(z)
            return e / e.sum(axis=1, keepdims=True)
        P = self.est.predict_proba(X)
        if P.shape[1] < self.K:
            full = np.zeros((P.shape[0], self.K))
            full[:, self.est.classes_.astype(int)] = P
            P = full
        return P

    def coef(self):
        """Coefficient matrix of a linear model, oriented as classes by features for PLS-DA."""
        if self.model == "PLSDA":
            C = np.asarray(self.est.coef_, dtype=float)
            return C if C.shape[0] == self.K else C.T
        c = np.asarray(self.est.coef_, dtype=float)
        return c

    def importance(self, X, y, names_n, held=None):
        """Model-specific feature importance: impurity, |z| or summed |coef| (linear models), summed w^2 over the one-vs-one hyperplanes (linear SVM), VIP (PLS-DA), total gain (boosting), or permutation importance otherwise, computed on the held-out (X, y) pair when given."""
        m = self.model
        if m == "RF":
            return np.asarray(self.est.feature_importances_, dtype=float)
        if m == "LOGIT" and self.params.get("_glm") and self.K == 2:
            return _glm_abs_z(self.est, X)
        if m == "PLSDA":
            return _pls_vip(self.est)
        if m == "SVM":
            return (self.coef() ** 2).sum(axis=0)
        if m in ("LOGIT", "ENET"):
            return np.abs(self.coef()).sum(axis=0)
        if m == "XGB":
            sc = self.est.get_booster().get_score(importance_type="total_gain")
            return np.array([sc.get(f"f{j}", 0.0) for j in range(X.shape[1])])
        if m == "LGBM":
            return np.asarray(self.est.booster_.feature_importance(importance_type="gain"), dtype=float)
        if m == "CATB":
            return np.asarray(self.est.imp_, dtype=float)
        Xp, yp = held if held is not None else (X, y)
        try:
            return _permutation_importance(self.est, Xp, yp, self.K, self.seed)
        except Exception:
            return np.zeros(X.shape[1])

def _sk_binary_auc(yb, score):
    """ROC AUC exactly as sklearn's roc_auc_score for one binary target (roc_curve with drop_intermediate, then trapezoids), without its input checks."""
    if np.unique(yb).size != 2:
        raise ValueError("Only one class present in y_true. ROC AUC score is not defined in that case.")
    desc = np.argsort(score, kind="mergesort")[::-1]
    s, t = score[desc], yb[desc] * 1.0
    distinct = np.where(np.diff(s))[0]
    thr = np.r_[distinct, t.size - 1]
    tps = np.cumsum(t, dtype=np.float64)[thr]
    fps = 1 + thr - tps
    if fps.size > 2:
        keep = np.where(np.r_[True, np.logical_or(np.diff(fps, 2), np.diff(tps, 2)), True])[0]
        fps, tps = fps[keep], tps[keep]
    tps, fps = np.r_[0, tps], np.r_[0, fps]
    fpr, tpr = fps / fps[-1], tps / tps[-1]
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    dx = np.diff(fpr)
    direction = -1 if np.any(dx < 0) and np.all(dx <= 0) else 1
    return float(direction * trapezoid(tpr, fpr))

def _permutation_importance(est, X, y, K, seed, n_repeats=5):
    """Mean permutation importance by AUC (macro one-vs-rest AUC for several classes), as sklearn.inspection.permutation_importance with scoring "roc_auc" / "roc_auc_ovr": the same seed per feature, the same cumulative shuffles and the same roc_auc_score, without its scorer overhead."""
    X = np.array(X, dtype=float, copy=True)
    n, p = X.shape
    labels = np.unique(y)
    Y = [y == c for c in labels]
    if K != 2 and len(labels) != K:
        raise ValueError("Number of classes in y_true not equal to the number of columns in 'y_score'")

    def score(M):
        """AUC of the model's probabilities on M (macro one-vs-rest for several classes)."""
        P = est.predict_proba(M)
        if K == 2:
            return _sk_binary_auc(Y[-1], P[:, 1])
        return float(np.average([_sk_binary_auc(Y[c], P[:, c]) for c in range(K)]))

    random_seed = np.random.RandomState(seed).randint(np.iinfo(np.int32).max + 1)
    base = score(X)
    scores = np.empty((p, n_repeats))
    for j in range(p):
        rs = np.random.RandomState(random_seed)
        col = X[:, j].copy()
        idx = np.arange(n)
        for k in range(n_repeats):
            rs.shuffle(idx)
            X[:, j] = X[idx, j]
            scores[j, k] = score(X)
        X[:, j] = col
    return np.mean(base - scores, axis=1)

def _pls_vip(est):
    """Variable importance in projection of a fitted PLS model (Wold et al. 2001), as ropls computes it: sqrt(p * sum_h w_jh^2 * SSY_h / sum_h SSY_h), with w the unit-length X weights and SSY_h the sum of squares of Y explained by component h (|t_h|^2 * |c_h|^2)."""
    W = np.asarray(est.x_weights_, dtype=float)
    T = np.asarray(est.x_scores_, dtype=float)
    C = np.asarray(est.y_loadings_, dtype=float)
    ssy = (T ** 2).sum(axis=0) * (C ** 2).sum(axis=0)
    W = W / np.linalg.norm(W, axis=0)
    return np.sqrt(W.shape[0] * (W ** 2 @ ssy) / ssy.sum())

def _glm_abs_z(est, X):
    """Absolute Wald-type z statistics (coefficient / SE from the inverse Fisher information) of the untuned logistic regression, used as a ranking score as caret varImp does for glm. The untuned model is L2-penalized (C=1), so these are not exact Wald statistics: the SE ignores the penalty, which avoids the near-zero or exploding values of an unpenalized fit under separation (Hauck-Donner)."""
    Xd = np.column_stack([np.ones(X.shape[0]), X])
    ph = est.predict_proba(X)[:, 1]
    W = ph * (1 - ph)
    try:
        cov = np.linalg.pinv(Xd.T @ (Xd * W[:, None]))
        se = np.sqrt(np.clip(np.diag(cov), 1e-12, None))
        coef = np.concatenate([est.intercept_, est.coef_.ravel()])
        return np.abs(coef / se)[1:]
    except Exception:
        return np.abs(est.coef_.ravel())

# ---- Explanations: SHAP and LIME ----
def _beeswarm_colour(col):
    """Feature values scaled to 0-1 for the beeswarm color, as shap.plots.beeswarm: clipped to the 5th-95th percentile (1st-99th, then min-max when those are equal); missing values in the middle."""
    col = np.asarray(col, dtype=float)
    vmin, vmax = np.nanpercentile(col, 5), np.nanpercentile(col, 95)
    if vmin == vmax:
        vmin, vmax = np.nanpercentile(col, 1), np.nanpercentile(col, 99)
        if vmin == vmax:
            vmin, vmax = np.nanmin(col), np.nanmax(col)
    if vmin > vmax:
        vmin = vmax
    c = np.where(np.isnan(col), (vmin + vmax) / 2.0, col)
    c = np.clip(c, vmin, vmax)
    return (c - vmin) / (vmax - vmin) if vmax > vmin else np.full(c.shape, 0.5)

def _shap_rows(phi, Xraw, names, topk):
    """Beeswarm rows for the top-k features by mean |SHAP|, ordered as shap.plots.beeswarm (argsort of the mean |SHAP| in the values' own precision, flipped): the feature's mean |SHAP| and, per sample, a dot with the SHAP value and the color value of the feature (see _beeswarm_colour)."""
    phi = np.asarray(phi)
    mabs = np.mean(np.abs(phi), axis=0)
    order = np.argsort(mabs)[::-1][:max(1, int(topk))]
    rows = []
    for j in order:
        v = _beeswarm_colour(Xraw[:, j])
        rows.append({"name": names[j], "mean_abs": float(mabs[j]),
                     "dots": [{"x": float(phi[i, j]), "v": float(v[i])} for i in range(phi.shape[0])]})
    return rows

# Shapley weights of a leaf reached with a features taken from the explained sample and b from the
# background row: W_POS[a, b] for each of the a features, -W_NEG[a, b] for each of the b features.
_SHAP_DEPTH = 64
_FACT = [float(math.factorial(k)) for k in range(2 * _SHAP_DEPTH + 2)]
_W_POS = np.array([[_FACT[a - 1] * _FACT[b] / _FACT[a + b] if a else 0.0 for b in range(_SHAP_DEPTH + 1)]
                   for a in range(_SHAP_DEPTH + 1)])
_W_NEG = np.array([[_FACT[a] * _FACT[b - 1] / _FACT[a + b] if b else 0.0 for b in range(_SHAP_DEPTH + 1)]
                   for a in range(_SHAP_DEPTH + 1)])

def _tree_shap(trees, X, R, n_out):
    """Interventional TreeSHAP (Lundberg et al. 2020), as shap.TreeExplainer with background data and feature_perturbation="interventional": for every explained sample x and background row r, the exact Shapley values of v(S) = f(x on S, r elsewhere), summed over the trees and averaged over the rows."""
    X, R = np.asarray(X), np.asarray(R)
    n, p = X.shape
    m = R.shape[0]
    flat = np.zeros((n_out, n * p))
    ix0, ir0 = np.repeat(np.arange(n), m), np.tile(np.arange(m), n)
    zero = np.zeros(n * m, dtype=np.int64)
    for t in trees:
        left, right, feat, thr, val = t["left"], t["right"], t["feature"], t["threshold"], t["value"]
        lt = t["cmp"] == "lt"
        stack = [(0, ix0, ir0, zero, zero, [], np.zeros((n * m, 0), dtype=np.int8))]
        while stack:
            node, ix, ir, a, b, feats, codes = stack.pop()
            if left[node] < 0:
                v = val[node]
                if not feats or not v.any():
                    continue
                W = np.where(codes == 1, _W_POS[a, b][:, None], np.where(codes == 2, -_W_NEG[a, b][:, None], 0.0)).ravel()
                idx = (ix[:, None] * p + np.asarray(feats)[None, :]).ravel()
                nz = W != 0
                if nz.any():
                    acc = np.bincount(idx[nz], weights=W[nz], minlength=n * p)
                    for o in np.nonzero(v)[0]:
                        flat[o] += acc * v[o]
                continue
            j = int(feat[node])
            xl = X[ix, j] < thr[node] if lt else X[ix, j] <= thr[node]
            rl = R[ir, j] < thr[node] if lt else R[ir, j] <= thr[node]
            if j in feats:
                k = feats.index(j)
            else:
                k = len(feats)
                feats = feats + [j]
                codes = np.concatenate([codes, np.zeros((codes.shape[0], 1), np.int8)], axis=1)
            c = codes[:, k]
            split = (c == 0) & (xl != rl)
            go = np.where(c == 2, rl, xl)
            keep, sp = np.where(~split)[0], np.where(split)[0]
            cx = codes[sp].copy()
            cx[:, k] = 1
            cr = codes[sp].copy()
            cr[:, k] = 2
            for child, want in ((left[node], True), (right[node], False)):
                kk = keep[go[keep] == want]
                mx, mr = xl[sp] == want, rl[sp] == want
                sx, sr = sp[mx], sp[mr]
                if kk.size + sx.size + sr.size == 0:
                    continue
                stack.append((child, np.concatenate([ix[kk], ix[sx], ix[sr]]), np.concatenate([ir[kk], ir[sx], ir[sr]]),
                              np.concatenate([a[kk], a[sx] + 1, a[sr]]), np.concatenate([b[kk], b[sx], b[sr] + 1]),
                              feats, np.concatenate([codes[kk], cx[mx], cr[mr]], axis=0)))
    return flat.reshape(n_out, n, p).transpose(1, 2, 0) / m

def _sk_forest_trees(est, K):
    """Trees of a scikit-learn random or extra-trees forest for _tree_shap, as shap reads them: class fractions per node divided by the number of trees; x <= threshold goes left."""
    out = []
    cls = np.asarray(est.classes_).astype(int)
    for e in est.estimators_:
        tr = e.tree_
        v = tr.value[:, 0, :].astype(float)
        v = v / v.sum(axis=1, keepdims=True) / len(est.estimators_)
        full = np.zeros((v.shape[0], K))
        full[:, cls] = v
        out.append({"left": tr.children_left, "right": tr.children_right, "feature": tr.feature,
                    "threshold": tr.threshold, "value": full, "cmp": "le"})
    return out

def _xgb_trees(booster, K):
    """Trees of an XGBoost model from its JSON form for _tree_shap: leaf weights on the margin (one output, or one per class for several classes, each tree adding to its own class); x < threshold goes left."""
    g = json.loads(bytes(booster.save_raw(raw_format="json")))["learner"]["gradient_booster"]["model"]
    n_out = 1 if K == 2 else K
    out = []
    for t, cls in zip(g["trees"], g["tree_info"]):
        left = np.asarray(t["left_children"])
        cond = np.asarray(t["split_conditions"], dtype=np.float32)
        val = np.zeros((left.size, n_out))
        leaf = left < 0
        val[leaf, 0 if n_out == 1 else int(cls)] = cond[leaf].astype(float)
        out.append({"left": left, "right": np.asarray(t["right_children"]), "feature": np.asarray(t["split_indices"]),
                    "threshold": cond, "value": val, "cmp": "lt"})
    return out

def _lgbm_trees(booster, K):
    """Trees of a LightGBM model from dump_model() for _tree_shap: leaf values on the raw score (one output, or one per class, trees taking the classes in turn); x <= threshold goes left."""
    n_out = 1 if K == 2 else K
    out = []
    for i, info in enumerate(booster.dump_model()["tree_info"]):
        left, right, feat, thr, leafv = [], [], [], [], []

        def add(node):
            """Append a node and its subtree; returns its index."""
            k = len(left)
            left.append(-1); right.append(-1); feat.append(-2); thr.append(0.0); leafv.append(0.0)
            if "leaf_value" in node:
                leafv[k] = float(node["leaf_value"])
                return k
            if node.get("decision_type", "<=") != "<=":
                raise ValueError("Only numerical splits (<=) are supported for TreeSHAP.")
            feat[k], thr[k] = int(node["split_feature"]), float(node["threshold"])
            left[k] = add(node["left_child"])
            right[k] = add(node["right_child"])
            return k

        add(info["tree_structure"])
        left = np.asarray(left)
        val = np.zeros((left.size, n_out))
        val[:, 0 if n_out == 1 else i % K] = np.where(left < 0, leafv, 0.0)
        out.append({"left": left, "right": np.asarray(right), "feature": np.asarray(feat),
                    "threshold": np.asarray(thr, dtype=float), "value": val, "cmp": "le"})
    return out

def _catboost_trees(est):
    """Symmetric trees of the CatBoost model for _tree_shap, as full binary trees: the split of depth k is shared by every node of that depth; x <= border goes left; leaf values on the raw score."""
    out = []
    for splits, vals in est.trees_:
        depth = len(splits)
        n_int = (1 << depth) - 1
        size = n_int + (1 << depth)
        left, right = np.full(size, -1), np.full(size, -1)
        feat, thr = np.full(size, -2), np.zeros(size, dtype=np.float32)
        val = np.zeros((size, vals.shape[1]))
        for node in range(n_int):
            k = int(math.log2(node + 1))
            feat[node], thr[node] = splits[k][0], np.float32(splits[k][1])
            left[node], right[node] = 2 * node + 1, 2 * node + 2
        val[n_int:] = vals
        out.append({"left": left, "right": right, "feature": feat, "threshold": thr, "value": val, "cmp": "le"})
    return out

def _model_trees(kind, fitted, K):
    """Trees for _tree_shap, the input type they split on and the number of outputs, or (None, None, 0): scikit-learn forests (class probability); XGBoost, LightGBM and CatBoost (raw score)."""
    if kind == "tree_sk":
        return _sk_forest_trees(fitted, K), np.float32, K
    if kind == "xgb":
        return _xgb_trees(fitted.get_booster(), K), np.float32, (1 if K == 2 else K)
    if kind == "lgbm":
        return _lgbm_trees(fitted.booster_, K), np.float64, (1 if K == 2 else K)
    if kind == "catb":
        return _catboost_trees(fitted), np.float32, fitted.D
    return None, None, 0

# Model kinds explained by interventional TreeSHAP.
_TREE_KINDS = ("tree_sk", "xgb", "lgbm", "catb")

def _tree_background(Xtr):
    """Background rows for interventional TreeSHAP: the whole training part, or 1000 rows drawn as shap.utils.sample when it is larger (shap warns that more than 1000 rows run slowly)."""
    if len(Xtr) <= 1000:
        return Xtr
    from sklearn.utils import shuffle
    return shuffle(Xtr, n_samples=1000, random_state=0)

def _exact_shap(f, Xexp, Xbg):
    """Exact Shapley values over single features, as shap's ExactExplainer with an Independent masker (used by shap.Explainer for up to 10 features): every coalition of the features that differ from the background, outputs averaged over the background rows. Returns (n, p[, n outputs])."""
    from math import comb
    n, p, B = Xexp.shape[0], Xexp.shape[1], Xbg.shape[0]
    phi = None
    for i in range(n):
        if i % max(1, n // 20) == 0:
            _say("shap", done=i, total=n)
        x = Xexp[i]
        inds = np.where(~np.isclose(x, Xbg).all(axis=0))[0]
        M = inds.size
        if M == 0:
            out = np.asarray(f(Xbg), dtype=float)
            if phi is None:
                phi = np.zeros((n, p) + out.shape[1:])
            continue
        S = np.arange(1 << M)
        bits = ((S[:, None] >> np.arange(M)[None, :]) & 1).astype(bool)
        stack = np.repeat(Xbg[None, :, :], S.size, axis=0)
        for t, k in enumerate(inds):
            stack[bits[:, t], :, k] = x[k]
        out = np.asarray(f(stack.reshape(-1, p)), dtype=float)
        vals = np.swapaxes(out.reshape((S.size, B) + out.shape[1:]), 0, 1).sum(axis=0) / B
        if phi is None:
            phi = np.zeros((n, p) + vals.shape[1:])
        coef = np.array([1.0 / (M * comb(M - 1, s)) for s in range(M)])
        size = bits.sum(axis=1)
        for t, k in enumerate(inds):
            without = S[~bits[:, t]]
            w = coef[size[without]]
            d = vals[without | (1 << t)] - vals[without]
            phi[i, k] = np.tensordot(w, d, axes=(0, 0))
    return phi

def _agnostic_shap(f, Xexp, Xbg, seed):
    """Model-agnostic SHAP as shap.Explainer picks it for a black-box function: exact for up to 10 features, otherwise permutation with shap's max_evals (see _perm_max_evals). Returns (n, p[, n outputs])."""
    kind = "exact" if Xexp.shape[1] <= 10 else "perm"
    return _spread_shap({"kind": kind, "f": f, "X": Xexp, "bg": Xbg, "seed": seed})

# Trees per unit of forest TreeSHAP. The units are always the same groups, summed in the same
# order, so the values do not depend on how many workers compute them.
_TREE_GROUP = 25

def _forest_shap(trees, X, R, n_out):
    """Interventional TreeSHAP of a tree ensemble over background rows R (see _tree_shap), summed over fixed groups of trees."""
    return _spread_shap({"kind": "tree", "trees": trees, "X": X, "R": R, "n_out": n_out})

class _Call:
    """A model's prediction method as a picklable function (optionally one output column), so SHAP work can be handed to other workers."""
    def __init__(self, obj, method, col=None):
        self.obj, self.method, self.col = obj, method, col

    def __call__(self, M):
        out = getattr(self.obj, self.method)(M)
        return out if self.col is None else out[:, self.col]

def _fitted(fit):
    """The split's final model: the one the SHAP plan job fitted (handed back to the finishing job), else fit() now. Remembered for the SHAP plan."""
    global _FITTED
    _FITTED = _SHAPS["fitted"] if (_SHAPS or {}).get("mode") == "given" else fit()
    return _FITTED

def _pack(obj):
    """Python object as base64 pickle text (numbers stay exact)."""
    import base64
    import pickle
    return base64.b64encode(pickle.dumps(obj, protocol=4)).decode("ascii")

def _unpack(text):
    """Inverse of _pack."""
    import base64
    import pickle
    return pickle.loads(base64.b64decode(text))

def _shap_units(job):
    """Number of units the SHAP work splits into: explained samples, or groups of trees."""
    if job["kind"] == "tree":
        return -(-len(job["trees"]) // _TREE_GROUP)
    return job["X"].shape[0]

def _shap_compute(job, a, b):
    """SHAP values of units a to b - 1: the samples' rows, or one array per tree group."""
    X = job["X"]
    if job["kind"] == "tree":
        parts = []
        for g in range(a, b):
            _say("shap", done=g - a, total=b - a, unit="groups of trees")
            parts.append(_tree_shap(job["trees"][g * _TREE_GROUP:(g + 1) * _TREE_GROUP], X, job["R"], job["n_out"]))
        return np.stack(parts)
    if job["kind"] == "exact":
        return _exact_shap(job["f"], X[a:b], job["bg"])
    players = [np.array([j]) for j in range(X.shape[1])]
    return _perm_shap(job["f"], X, job["bg"], players, seed=job["seed"], rows=(a, b))

def _shap_join(job, parts):
    """All units joined in order: sample rows stacked, or tree groups summed one after another."""
    if job["kind"] != "tree":
        return np.concatenate(parts, axis=0)
    phi = np.zeros(job["X"].shape + (job["n_out"],))
    for part in parts:
        for g in part:
            phi = phi + g
    return phi

def _spread_shap(job):
    """SHAP values of a SHAP job: computed here, or (in a split job that spreads its explanations over workers, see _run_by_splits) handed to the plan, or the blocks joined in order. One job and any number of blocks give exactly the same values."""
    n = _shap_units(job)
    mode = (_SHAPS or {}).get("mode")
    if mode == "plan" and n > 1 and _TUNE_SCORES is not None and _FITTED is not None:
        _SHAPS["jobs"]["shap"] = (n, job)
        raise _Deferred()
    if mode == "given" and _SHAPS.get("blocks") is not None:
        parts = [_arr_from(v) for v in _SHAPS["blocks"]]
        if sum(p.shape[0] for p in parts) != n:
            raise ValueError(f"Expected SHAP values for {n} units, got {sum(p.shape[0] for p in parts)}.")
        return _shap_join(job, parts)
    return _shap_join(job, [_shap_compute(job, 0, n)])

def _shap_block(pl):
    """SHAP values of units a to b - 1 of a planned SHAP job (pl["shap_job"], pl["rows"] = [a, b]), as exact base64 text (see _arr_text)."""
    job = _unpack(pl["shap_job"])
    a, b = (int(v) for v in pl["rows"])
    return {"shap_block": [a, b], "phi": _arr_text(_shap_compute(job, a, min(b, _shap_units(job))))}

def _arr_text(a):
    """Float array as base64 text of its float64 bytes with its shape (exact, and about half the size of JSON numbers)."""
    import base64
    a = np.ascontiguousarray(a, dtype="<f8")
    return {"shape": list(a.shape), "b64": base64.b64encode(a.tobytes()).decode("ascii")}

def _arr_from(v):
    """Inverse of _arr_text; JSON text or nested lists are read as they are."""
    import base64
    if isinstance(v, dict):
        return np.frombuffer(base64.b64decode(v["b64"]), dtype="<f8").reshape(v["shape"]).copy()
    return np.asarray(json.loads(v) if isinstance(v, str) else v, dtype=float)

class _RawProba:
    """Class probabilities of raw (unprocessed) feature values: the fold's preprocessing, then the model. Picklable, so LIME work can be handed to other workers."""
    def __init__(self, clf, prep):
        self.clf, self.prep = clf, prep

    def __call__(self, Z):
        return self.clf.proba(self.prep.transform_raw(Z))

def _lime_compute(job, a, b):
    """LIME rule weights of cases a to b - 1 of a LIME job, each with its own explainer and seed."""
    out = []
    for i in range(a, b):
        _say("lime", done=i - a, total=b - a)
        out.append(_explain_lime(None, job["Xtr_raw"], job["x"][i], job["f"], job["names"], job["topk"],
                                 job["seed"], job["class_names"], label=job["labels"][i]))
    return out

def _spread_lime(job):
    """LIME rule weights of every case of a LIME job: computed here, or (in a split job that spreads its explanations over workers, see _run_by_splits) handed to the plan, or the blocks joined in order. Each case is independent, so one job and any number of blocks give the same weights."""
    n = len(job["labels"])
    mode = (_SHAPS or {}).get("mode")
    if mode == "plan" and n > 1 and _TUNE_SCORES is not None and _FITTED is not None:
        _SHAPS["jobs"]["lime"] = (n, job)
        raise _Deferred()
    if mode == "given" and _SHAPS.get("lime") is not None:
        rows = [r for block in _SHAPS["lime"] for r in json.loads(block)]
        if len(rows) != n:
            raise ValueError(f"Expected LIME weights for {n} cases, got {len(rows)}.")
        return rows
    return _lime_compute(job, 0, n)

def _lime_block(pl):
    """LIME rule weights of cases a to b - 1 of a planned LIME job (pl["lime_job"], pl["rows"] = [a, b]), as exact JSON text."""
    job = _unpack(pl["lime_job"])
    a, b = (int(v) for v in pl["rows"])
    return {"lime_block": [a, b], "rows": json.dumps(_lime_compute(job, a, min(b, len(job["labels"]))), allow_nan=True)}

def _perm_shap(f, Xexp, Xbg, players, n_perm=None, seed=0, rows=None):
    """Permutation SHAP values, computed step by step as shap's PermutationExplainer with an Independent masker over the background rows and max_evals from _perm_max_evals, or n_perm * (2 * players + 1) when n_perm is given."""
    rng = np.random.RandomState(int(seed))
    n, P, B = Xexp.shape[0], len(players), Xbg.shape[0]
    a, b = rows if rows is not None else (0, n)
    max_evals = _perm_max_evals(P) if n_perm is None else int(n_perm) * (2 * P + 1)
    phi = None
    every = max(1, (b - a) // 20)
    for i in range(b):
        x = Xexp[i]
        same = np.isclose(x, Xbg)
        inds = np.array([k for k, cols in enumerate(players) if not same[:, cols].all()], dtype=int)
        M = inds.size
        if i < a:
            for _ in range(max_evals // (2 * M + 1) if M else 0):
                rng.shuffle(inds)
            continue
        r = i - a
        if r % every == 0:
            _say("shap", done=r, total=b - a)
        if M == 0:
            out = np.asarray(f(Xbg), dtype=float)
            if phi is None:
                phi = np.zeros((b - a, P) + out.shape[1:])
            continue
        nperm = max_evals // (2 * M + 1)
        for _ in range(nperm):
            rng.shuffle(inds)
            stack = np.repeat(Xbg[None, :, :], 2 * M + 1, axis=0)
            for pos, k in enumerate(inds):
                cols = players[k]
                stack[pos + 1:M + pos + 1, :, cols] = x[cols]
            out = np.asarray(f(stack.reshape(-1, Xbg.shape[1])), dtype=float)
            vals = np.swapaxes(out.reshape((2 * M + 1, B) + out.shape[1:]), 0, 1).sum(axis=0) / B
            if phi is None:
                phi = np.zeros((b - a, P) + vals.shape[1:])
            for t, k in enumerate(inds):
                phi[r, k] += vals[t + 1] - vals[t]
            for t, k in enumerate(inds):
                phi[r, k] += vals[M + t] - vals[M + t + 1]
        phi[r] /= (2 * nperm)
    return phi

def _shap_phi_multiclass(kind, fitted, f_proba, Xexp, Xbg, seed, K, coef=None):
    """Multiclass SHAP values (samples x features x classes) with the explainer shap.Explainer picks for the model: interventional TreeSHAP (random forest: class probability; XGBoost, LightGBM, CatBoost: margin per class), LinearExplainer (one output per class), else exact/permutation on the class probabilities (also for SVM, whose hyperplanes are one-vs-one)."""
    trees, dtype, n_out = _model_trees(kind, fitted, K)
    if trees is not None:
        return _forest_shap(trees, np.asarray(Xexp).astype(dtype), np.asarray(Xbg).astype(dtype), n_out)
    if kind == "linear" and coef is not None:
        mu = Xbg.mean(axis=0)
        return (Xexp - mu)[:, :, None] * np.asarray(coef, dtype=float).T[None, :, :]
    return _agnostic_shap(f_proba, Xexp, Xbg, seed)

def _shap_multiclass_summary(kind, fitted, f_proba, Xexp, Xbg, Xexp_raw, names, imp, topk, seed, K, coef=None):
    """Multiclass SHAP summary and beeswarms of the explained samples (see _shap_phi_multiclass and _shap_multiclass_rows)."""
    return _shap_multiclass_rows(_shap_phi_multiclass(kind, fitted, f_proba, Xexp, Xbg, seed, K, coef=coef),
                                 Xexp_raw, names, topk)

def _shap_multiclass_rows(phi, Xexp_raw, names, topk):
    """The stacked-bar summary (mean |SHAP| per output, ranked by the total over outputs, as shap.summary_plot for multi-output) and one beeswarm per output."""
    mabs = np.mean(np.abs(phi), axis=0)
    order = np.argsort(mabs.sum(axis=1))[::-1][:max(1, int(topk))]
    summary = [{"name": names[j], "by_class": [float(v) for v in mabs[j]], "total": float(mabs[j].sum())} for j in order]
    return summary, [_shap_rows(phi[:, :, c], Xexp_raw, names, topk) for c in range(phi.shape[2])]

def _shap_background(Xtr):
    """SHAP background data for the model-agnostic explainers, as shap.Explainer(model, X_train) builds it: the Independent masker keeps at most 100 training rows, drawn by shap.utils.sample (sklearn.utils.shuffle, random_state=0). Linear SHAP uses the whole training part instead."""
    if len(Xtr) <= 100:
        return Xtr
    from sklearn.utils import shuffle
    return shuffle(Xtr, n_samples=100, random_state=0)

def _perm_max_evals(n_features):
    """Model evaluations per sample for permutation SHAP: shap's default of 500, or shap's "auto" count (10 * 2 * features) when 500 is too few for one permutation (251 features or more)."""
    return 500 if 500 >= 2 * n_features + 1 else 10 * 2 * n_features

def _shap_phi(kind, fitted, f_score, Xexp, Xbg, seed, cls=1, coef=None, K=2):
    """SHAP values (samples x features) for one output, with the explainer shap.Explainer picks for the model: interventional TreeSHAP (random forest: class probability; XGBoost, LightGBM, CatBoost: margin), LinearExplainer (x - mean) * coef, else exact (up to 10 features) or permutation SHAP of f_score."""
    trees, dtype, n_out = _model_trees(kind, fitted, K)
    if trees is not None:
        phi = _forest_shap(trees, np.asarray(Xexp).astype(dtype), np.asarray(Xbg).astype(dtype), n_out)
        return phi[:, :, cls if phi.shape[2] > 1 else 0]
    if kind == "linear" and coef is not None:
        mu = Xbg.mean(axis=0)
        return (Xexp - mu) * coef[None, :]
    return _agnostic_shap(f_score, Xexp, Xbg, seed)

def _explain_shap(kind, fitted, f_margin, f_score, Xexp, Xbg, Xexp_raw, names, imp, topk, seed, cls=1, coef=None, K=2):
    """SHAP beeswarm rows for one output of the explained samples (see _shap_phi)."""
    return _shap_rows(_shap_phi(kind, fitted, f_score, Xexp, Xbg, seed, cls=cls, coef=coef, K=K), Xexp_raw, names, topk)

def _shap_split(te, names, phi, raw):
    """One outer split's SHAP for pooling: its test samples (row numbers in the data), the features kept in that split, their SHAP values and their raw (imputed, unscaled) values."""
    return {"rows": [int(i) for i in te], "names": list(names), "phi": _arr_text(phi),
            "raw": np.asarray(raw, dtype=float).tolist()}

def _pooled_shap(folds, feats):
    """Out-of-fold SHAP pooled over the outer splits: each sample's SHAP values averaged over the splits in which it was a test sample (each from a model that did not see it), with its raw values averaged the same way. A feature dropped in a split (constant in its training part) adds 0 there. Returns (SHAP values, raw values, feature names), or None when no split has SHAP."""
    parts = [f["shap_split"] for f in folds if f.get("shap_split")]
    if not parts:
        return None
    names = [x for x in feats if any(x in p["names"] for p in parts)]
    col = {x: j for j, x in enumerate(names)}
    rows = sorted({i for p in parts for i in p["rows"]})
    pos = {i: k for k, i in enumerate(rows)}
    tail = _arr_from(parts[0]["phi"]).shape[2:]
    tot = np.zeros((len(rows), len(names)) + tail)
    cnt = np.zeros(len(rows))
    raw = np.zeros((len(rows), len(names)))
    rcnt = np.zeros((len(rows), len(names)))
    for p in parts:
        r = np.array([pos[i] for i in p["rows"]], dtype=int)[:, None]
        c = np.array([col[x] for x in p["names"]], dtype=int)[None, :]
        tot[r, c] += _arr_from(p["phi"])
        raw[r, c] += np.asarray(p["raw"], dtype=float)
        rcnt[r, c] += 1
        cnt[r[:, 0]] += 1
    phi = tot / cnt.reshape((-1, 1) + (1,) * len(tail))
    with np.errstate(invalid="ignore", divide="ignore"):
        raw = np.where(rcnt > 0, raw / np.maximum(rcnt, 1), np.nan)
    return phi, raw, names

def _explain_lime(prep, Xtr_raw, x_raw, predict_proba_raw, names, topk, seed, class_names, label=1):
    """LIME tabular explanation of one sample for one class label; [] if lime is not installed."""
    try:
        from lime.lime_tabular import LimeTabularExplainer
    except ImportError:
        return []
    expl = LimeTabularExplainer(Xtr_raw, mode="classification", feature_names=list(names),
                                class_names=list(class_names), discretize_continuous=True,
                                random_state=int(seed))
    e = expl.explain_instance(x_raw, predict_proba_raw, num_features=int(topk), num_samples=5000, labels=(int(label),))
    return [{"label": str(lbl), "w": float(w)} for lbl, w in e.as_list(label=int(label))]

def _sample_ids(pl, rec_idx):
    """Display IDs for records from the ID column, or 'row N' when missing."""
    idc = pl.get("id_col")
    data = pl["data"]
    out = []
    for i in rec_idx:
        v = data[int(i)].get(idc) if idc else None
        out.append(str(v) if v not in (None, "") else f"row {int(i) + 1}")
    return out

def _lime_cases(P, yt, pred, threshold=0.5):
    """Pick test samples to explain. Returns [(test index, kind, class it is named for, explained class)]."""
    K = P.shape[1]
    cases = []
    if K == 2:
        pos = np.where((yt == 1) & (pred == 1))[0]
        if pos.size:
            cases.append((int(pos[np.argmax(P[pos, 1])]), "confident", 1, 1))
        ref = np.where((yt == 0) & (pred == 0))[0]
        if ref.size:
            cases.append((int(ref[np.argmin(P[ref, 1])]), "confident", 0, 1))
        if len(yt):
            cases.append((int(np.argmin(np.abs(P[:, 1] - threshold))), "ambiguous", None, 1))
        return cases
    for c in range(K):
        idx = np.where((yt == c) & (pred == c))[0]
        if idx.size:
            cases.append((int(idx[np.argmax(P[idx, c])]), "confident", c, c))
    if len(yt):
        top2 = -np.sort(-P, axis=1)[:, :2]
        j = int(np.argmin(top2[:, 0] - top2[:, 1]))
        cases.append((j, "ambiguous", None, int(pred[j])))
    return cases

def _explain_lime_cases(cases, P, yt, pred, te, ids, class_names, lime):
    """Run LIME for each chosen case (lime: the shared parts of the LIME job, see _spread_lime) and attach its ID, true and predicted class, all class probabilities and the explained class."""
    rows = _spread_lime({**lime, "x": lime["Xte_raw"][[j for j, _, _, _ in cases]] if cases else lime["Xte_raw"][:0],
                         "labels": [label for _, _, _, label in cases], "Xte_raw": None})
    out = []
    for (j, kind, of, label), r in zip(cases, rows):
        out.append({"id": ids[int(te[j])], "kind": kind, "of": None if of is None else class_names[of],
                    "true": class_names[int(yt[j])], "pred": class_names[int(pred[j])],
                    "p": float(P[j, pred[j]]), "probs": [float(v) for v in P[j]],
                    "label": class_names[label], "rows": r})
    return out

# ---- Classification runs ----
def _fit_classifier(model, X, y, K, tune, k_inner, seed):
    """Tune a classifier by inner CV (AUC or macro AUC) and refit it on all training data."""
    space, fixed = _split_space(model, "clf", tune, X.shape[1], X.shape[0])
    if model == "LOGIT" and not space and not set((tune or {}).get("params") or []) & {
            "C (inverse reg. strength)", "penalty (l1/l2)", "class_weight"}:
        fixed = {"_glm": True}

    def fit_predict(Xa, ya, Xb, params):
        """Fit a candidate on the inner training fold and return validation probabilities (uniform when only one class is present or the fit fails)."""
        if len(np.unique(ya)) < 2:
            return np.full((Xb.shape[0], K), 1.0 / K)
        try:
            c = _Clf(model, {**fixed, **params}, seed, K)
            c.fit(Xa, ya, n_trees=100)
            return c.proba(Xb)
        except ValueError as e:
            if "not available" in str(e):
                raise
            return np.full((Xb.shape[0], K), 1.0 / K)

    if K == 2:
        score_fn = lambda yt, P: _auc(yt == 1, P[:, 1])
    else:
        score_fn = lambda yt, P: _macro_auc(np.eye(K)[yt], P)
    best, n_eval, used = _search(
        space, lambda prm: _cv_score(X, y, y, k_inner, seed, lambda a, b, c: fit_predict(a, b, c, prm), score_fn),
        (tune or {}).get("method", "random"), (tune or {}).get("budget", 10), seed)
    _say("fit")
    clf = _fitted(lambda: _Clf(model, {**fixed, **best}, seed, K).fit(X, y, n_trees=100))
    chosen = {k: (str(v) if isinstance(v, (tuple, list)) or v is None else v) for k, v in best.items()}
    return clf, {"chosen": chosen, "search": used, "n_evaluated": n_eval}

def _common(payload):
    feats = list(payload["features"])
    cont = set(payload.get("continuous_cols") or feats)
    return feats, cont

def _binary_setup(pl):
    """Data, labels and outer splits of a binary run (shared by every split of a seed)."""
    feats, cont = _common(pl)
    label_col = pl["label_col"]
    pos, neg = str(pl["classname"][0]), str(pl["classname"][1])
    rec_idx = np.array([i for i, r in enumerate(pl["data"]) if str(r.get(label_col)) in (pos, neg)], dtype=int)
    recs = [pl["data"][i] for i in rec_idx]
    X = _feature_matrix(pl, rec_idx, recs, feats)
    y = np.array([1 if str(r.get(label_col)) == pos else 0 for r in recs])
    na = pl.get("na_action", "impute_knn")
    rows, cols = _global_na(X, feats, na)
    X, y = X[rows][:, cols], y[rows]
    ids = _sample_ids(pl, rec_idx[rows])
    feats = [f for f, k in zip(feats, cols) if k]
    model = pl["model"]
    _check_nan_support(X, model, na)
    seed = int(pl.get("seed", 1))
    parts = _sliding_partition(y, p=float(pl.get("split_ratio", 0.7)), times=int(pl.get("k_outer", 5)), seed=seed)
    return {"feats": feats, "cont": cont, "pos": pos, "neg": neg, "X": X, "y": y, "na": na, "ids": ids,
            "model": model, "seed": seed, "is_tree": model in ("RF", "XGB", "LGBM", "CATB"), "parts": parts}

def _model_spec(prep, names, coef, intercept=None):
    """Full specification of a fitted linear model: its coefficients on the z-scored features with the training mean and SD of each feature, and the intercept."""
    return {"names": list(names), "coef": [float(v) for v in np.ravel(coef)], "mean": [float(v) for v in prep.c_mu_],
            "sd": [float(v) for v in prep.c_sd_], "intercept": None if intercept is None else float(intercept)}

def _binary_split(ctx, pl, fi):
    """Outer split fi of a binary run: fold-wise preprocessing, tuning, fit, test metrics, curves, importance, and SHAP/LIME on the first split."""
    feats, cont, X, y, na, ids = ctx["feats"], ctx["cont"], ctx["X"], ctx["y"], ctx["na"], ctx["ids"]
    model, seed, pos, neg, parts = ctx["model"], ctx["seed"], ctx["pos"], ctx["neg"], ctx["parts"]
    tr = parts[fi]
    _SPLIT[:] = [fi + 1, len(parts)]
    _say("prep")
    te = np.setdiff1d(np.arange(len(y)), tr)
    prep, Rtr, Rte = _fold_prep(ctx, fi, cont, na, X, tr, te)
    names = [f for f, k in zip(feats, prep.keep_) if k]
    Xtr, Xte = prep.transform_raw(Rtr), prep.transform_raw(Rte)
    clf, info = _fit_classifier(model, Xtr, y[tr], 2, pl.get("tune"), pl.get("k_inner", 5), seed)
    _say("test")
    prob = clf.proba(Xte)[:, 1]
    met = _binary_metrics(y[te], prob)
    auc = _auc(y[te] == 1, prob)
    ap = _avg_precision(y[te], prob)
    out = {"per": {"auc": auc, "auprc": ap, **{k: met[k] for k in ("sen", "spe", "bal", "f1", "ppv", "npv", "tp", "fp", "tn", "fn")},
                   "n_test": int(te.size), "n_pos": int(y[te].sum())},
           "roc": _roc_on_grid(y[te], prob), "pr": _pr_on_grid(y[te], prob)}
    if len(parts) == 1 and model in ("LOGIT", "ENET"):
        try:
            out["spec"] = _model_spec(prep, names, clf.coef()[-1], np.ravel(getattr(clf.est, "intercept_", [0.0]))[-1])
        except Exception:
            pass
    raw_imp = clf.importance(Xtr, y[tr], names, held=(Xte, y[te]))
    out["imp"] = dict(zip(names, _scale_0_100(raw_imp)))
    out["tuned"] = info
    if pl.get("shap"):
        _say("shap")
        coef = None
        if clf.kind == "linear":
            C = clf.coef()
            coef = C[1] if C.shape[0] == 2 and model == "PLSDA" else C[-1]
        bg = Xtr if coef is not None else (_tree_background(Xtr) if clf.kind in _TREE_KINDS else _shap_background(Xtr))
        _explain_part(out, "shap_split", lambda: _shap_split(te, names, _shap_phi(
            clf.kind, clf.est, _Call(clf, "proba", 1), Xte, bg, seed, cls=1, coef=coef), Rte))
    if fi == 0 and pl.get("lime"):
        _say("lime")
        P2 = np.column_stack([1 - prob, prob])
        pred2 = (prob > 0.5).astype(int)
        lime = {"Xtr_raw": Rtr.copy(), "Xte_raw": Rte.copy(), "f": _RawProba(clf, prep), "names": list(names),
                "topk": int(pl.get("top_k", 12)), "seed": seed, "class_names": [neg, pos]}
        _explain_part(out, "lime_cases", lambda: _explain_lime_cases(
            _lime_cases(P2, y[te], pred2), P2, y[te], pred2, te, ids, [neg, pos], lime))
    return out

def _binary_combine(ctx, pl, folds):
    """Combine the outer splits of a binary run into the seed's result: mean and SD metrics, pooled confusion counts, mean ROC/PR curves, averaged importance, out-of-fold SHAP pooled over the splits, LIME of the first split."""
    per = [f["per"] for f in folds]
    rocs = [None if f["roc"] is None else np.asarray(f["roc"], dtype=float) for f in folds]
    prs = [None if f["pr"] is None else np.asarray(f["pr"], dtype=float) for f in folds]
    imps = [f["imp"] for f in folds]
    tuned = [f["tuned"] for f in folds]
    pooled = _pooled_shap(folds, ctx["feats"])
    shap_rows = _shap_rows(*pooled, int(pl.get("top_k", 12))) if pooled else []
    lime_cases = folds[0].get("lime_cases", []) if folds else []
    lime_rows = lime_cases[0]["rows"] if lime_cases else []
    roc_mat = np.array([r for r in rocs if r is not None])
    pr_mat = np.array([r for r in prs if r is not None])
    roc = []
    if roc_mat.size:
        mean, sd = roc_mat.mean(axis=0), (roc_mat.std(axis=0, ddof=1) if len(roc_mat) > 1 else np.zeros(roc_mat.shape[1]))
        mean = np.maximum.accumulate(mean)
        roc = [[float(x), float(t), float(s)] for x, t, s in zip(FPR_GRID, mean, sd)]
    pr = _curve_with_sd(REC_GRID, pr_mat) if pr_mat.size else []
    imp = _avg_importance(imps)
    ms = lambda k: _nanmean([d[k] for d in per])
    tp, fp, tn, fn = (sum(d[k] for d in per) for k in ("tp", "fp", "tn", "fn"))
    frac = lambda a, b: a / b if b else None
    pooled = {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "sen": frac(tp, tp + fn), "spe": frac(tn, tn + fp),
              "ppv": frac(tp, tp + fp), "npv": frac(tn, tn + fn), "prevalence": frac(tp + fn, tp + fp + tn + fn)}
    return {
        "seed": ctx["seed"], "pooled": pooled, "spec": folds[0].get("spec") if len(folds) == 1 else None, "auc": ms("auc"), "auc_sd": _sd([d["auc"] for d in per]),
        "auprc": ms("auprc"), "auprc_sd": _sd([d["auprc"] for d in per]), "bal": ms("bal"), "sen": ms("sen"), "spe": ms("spe"),
        "f1": ms("f1"), "ppv": ms("ppv"), "npv": ms("npv"),
        "prevalence": float(np.mean([d["n_pos"] / d["n_test"] for d in per])),
        "roc": roc, "pr": pr, "imp": imp, "per_fold": per,
        "tuning": tuned, "shap": shap_rows, "lime": lime_rows, "lime_cases": lime_cases,
        "n_samples": int(len(ctx["y"])), "n_features": len(ctx["feats"]),
    }

def _run_binary(pl, buf=None):
    """Repeated stratified holdout for a binary classifier (one seed), split by split; see _run_by_splits."""
    return _run_by_splits(_with_matrix(pl, buf), _binary_setup, _binary_split, _binary_combine)

def _avg_importance(imps):
    """Average per-split importance scores by feature, sorted from highest to lowest."""
    names = []
    seen = set()
    for d in imps:
        for k in d:
            if k not in seen:
                seen.add(k)
                names.append(k)
    avg = {k: float(np.mean([d[k] for d in imps if k in d])) for k in names}
    return [{"name": k, "score": v} for k, v in sorted(avg.items(), key=lambda kv: -kv[1])]

def _check_nan_support(X, model, na):
    """Raise an error if missing values remain without an imputation to fill them."""
    if na not in ("impute_knn", "impute_median") and np.isnan(X).any():
        raise ValueError("Missing values remain in the data. Choose an imputation "
                         "(or a drop option) in the Quality step.")

def _round_rows(M, row_totals):
    """Round a matrix to integers so each row sums to its rounded total (largest remainder method)."""
    out = np.floor(M).astype(int)
    for i in range(M.shape[0]):
        short = int(round(row_totals[i])) - out[i].sum()
        if short > 0:
            frac = M[i] - np.floor(M[i])
            for j in np.argsort(-frac)[:short]:
                out[i, j] += 1
    return out

def _multiclass_setup(pl):
    """Data, class labels and outer splits of a multiclass run (shared by every split of a seed)."""
    feats, cont = _common(pl)
    label_col = pl["label_col"]
    classes = [str(c) for c in pl["classes"]]
    rec_idx = np.array([i for i, r in enumerate(pl["data"]) if str(r.get(label_col)) in classes], dtype=int)
    recs = [pl["data"][i] for i in rec_idx]
    X = _feature_matrix(pl, rec_idx, recs, feats)
    y = np.array([classes.index(str(r.get(label_col))) for r in recs])
    na = pl.get("na_action", "impute_knn")
    rows, cols = _global_na(X, feats, na)
    X, y = X[rows][:, cols], y[rows]
    ids = _sample_ids(pl, rec_idx[rows])
    feats = [f for f, k in zip(feats, cols) if k]
    model = pl["model"]
    _check_nan_support(X, model, na)
    seed = int(pl.get("seed", 1))
    parts = _sliding_partition(y, p=float(pl.get("split_ratio", 0.7)), times=int(pl.get("k_outer", 5)), seed=seed)
    return {"feats": feats, "cont": cont, "classes": classes, "K": len(classes), "X": X, "y": y, "na": na, "ids": ids,
            "model": model, "seed": seed, "is_tree": model in ("RF", "XGB", "LGBM", "CATB"), "parts": parts}

def _multiclass_split(ctx, pl, fi):
    """Outer split fi of a multiclass run: fold-wise preprocessing, tuning, fit, test metrics, per-class curves, confusion matrix, importance, and LIME/SHAP on the first split."""
    from sklearn.metrics import cohen_kappa_score, matthews_corrcoef, f1_score, balanced_accuracy_score, confusion_matrix
    feats, cont, X, y, na, ids = ctx["feats"], ctx["cont"], ctx["X"], ctx["y"], ctx["na"], ctx["ids"]
    model, seed, classes, K, parts = ctx["model"], ctx["seed"], ctx["classes"], ctx["K"], ctx["parts"]
    tr = parts[fi]
    _SPLIT[:] = [fi + 1, len(parts)]
    _say("prep")
    te = np.setdiff1d(np.arange(len(y)), tr)
    prep, Rtr, Rte = _fold_prep(ctx, fi, cont, na, X, tr, te)
    names = [f for f, k in zip(feats, prep.keep_) if k]
    Xtr, Xte = prep.transform_raw(Rtr), prep.transform_raw(Rte)
    clf, info = _fit_classifier(model, Xtr, y[tr], K, pl.get("tune"), pl.get("k_inner", 5), seed)
    _say("test")
    P = clf.proba(Xte)
    pred = P.argmax(axis=1)
    Y = np.eye(K)[y[te]]
    aps, out = [], {"cls_auc": [], "cls_ap": [], "cls_roc": [], "cls_pr": []}
    for k in range(K):
        a = _auc(Y[:, k] == 1, P[:, k]); ap = _avg_precision(Y[:, k], P[:, k])
        out["cls_auc"].append(a); out["cls_ap"].append(ap); aps.append(ap)
        out["cls_roc"].append(_roc_on_grid(Y[:, k], P[:, k])); out["cls_pr"].append(_pr_on_grid(Y[:, k], P[:, k]))
    out["per"] = {
        "macroAuc": _macro_auc(Y, P), "macroAuprc": _nanmean(aps),
        "balAcc": float(balanced_accuracy_score(y[te], pred)),
        "macroF1": float(f1_score(y[te], pred, average="macro", labels=list(range(K)), zero_division=0)),
        "kappa": float(cohen_kappa_score(y[te], pred, labels=list(range(K)))),
        "mcc": float(matthews_corrcoef(y[te], pred)),
        "acc": float(np.mean(pred == y[te])),
    }
    out["cm"] = confusion_matrix(y[te], pred, labels=list(range(K)))
    raw_imp = clf.importance(Xtr, y[tr], names, held=(Xte, y[te]))
    out["imp"] = dict(zip(names, _scale_0_100(raw_imp)))
    out["tuned"] = info
    if fi == 0 and pl.get("lime"):
        _say("lime")
        Xtr_raw, Xte_raw = Rtr.copy(), Rte.copy()
        lime = {"Xtr_raw": Xtr_raw, "Xte_raw": Xte_raw, "f": _RawProba(clf, prep), "names": list(names),
                "topk": int(pl.get("top_k", 12)), "seed": seed, "class_names": list(classes)}
        _explain_part(out, "lime_cases", lambda: _explain_lime_cases(
            _lime_cases(P, y[te], pred), P, y[te], pred, te, ids, classes, lime))
    if pl.get("shap"):
        _say("shap")
        coef = clf.coef() if clf.kind == "linear" and model != "SVM" else None
        bg = Xtr if coef is not None else (_tree_background(Xtr) if clf.kind in _TREE_KINDS else _shap_background(Xtr))
        _explain_part(out, "shap_split", lambda: _shap_split(te, names, _shap_phi_multiclass(
            clf.kind, clf.est, _Call(clf, "proba"), Xte, bg, seed, K, coef=coef), Rte))
    return out

def _multiclass_combine(ctx, pl, folds):
    """Combine the outer splits of a multiclass run into the seed's result: macro metrics, mean confusion matrix, per-class and macro ROC/PR curves, importance, out-of-fold SHAP pooled over the splits, LIME of the first split."""
    K = ctx["K"]
    per = [f["per"] for f in folds]
    cms = [np.asarray(f["cm"]) for f in folds]
    imps = [f["imp"] for f in folds]
    tuned = [f["tuned"] for f in folds]
    arr = lambda v: None if v is None else np.asarray(v, dtype=float)
    cls_auc = [[f["cls_auc"][k] for f in folds] for k in range(K)]
    cls_ap = [[f["cls_ap"][k] for f in folds] for k in range(K)]
    cls_roc = [[arr(f["cls_roc"][k]) for f in folds] for k in range(K)]
    cls_pr = [[arr(f["cls_pr"][k]) for f in folds] for k in range(K)]
    first = folds[0] if folds else {}
    lime_cases = first.get("lime_cases", [])
    lime_rows, lime_class = (lime_cases[0]["rows"], lime_cases[0]["label"]) if lime_cases else ([], None)
    pooled = _pooled_shap(folds, ctx["feats"])
    shap_rows, shap_class = _shap_multiclass_rows(*pooled, int(pl.get("top_k", 12))) if pooled else ([], [])
    mean_cm = np.mean(cms, axis=0)
    confusion = _round_rows(mean_cm, mean_cm.sum(axis=1))
    curves = []
    for k in range(K):
        rm = np.array([r for r in cls_roc[k] if r is not None])
        pm = np.array([r for r in cls_pr[k] if r is not None])
        curves.append({
            "auc": _nanmean(cls_auc[k]), "auc_sd": _sd(cls_auc[k]),
            "auprc": _nanmean(cls_ap[k]), "auprc_sd": _sd(cls_ap[k]),
            "roc": _curve_with_sd(FPR_GRID, rm, monotone=True) if rm.size else [],
            "pr": _curve_with_sd(REC_GRID, pm) if pm.size else [],
        })
    macro_roc = _macro_roc([c["roc"] for c in curves])
    ms = lambda k: _nanmean([d[k] for d in per])
    return {
        "seed": ctx["seed"], "macroRoc": macro_roc, "macroAuc": ms("macroAuc"), "macroAuprc": ms("macroAuprc"), "balAcc": ms("balAcc"),
        "macroF1": ms("macroF1"), "kappa": ms("kappa"), "mcc": ms("mcc"), "acc": ms("acc"),
        "confusion": confusion.tolist(), "curves": curves, "imp": _avg_importance(imps),
        "per_fold": per, "tuning": tuned, "shap": shap_rows, "shap_class": shap_class, "lime": lime_rows, "lime_class": lime_class,
        "lime_cases": lime_cases, "n_samples": int(len(ctx["y"])), "n_features": len(ctx["feats"]),
    }

def _run_multiclass(pl, buf=None):
    """Repeated stratified holdout for a multiclass classifier (one seed), split by split; see _run_by_splits."""
    return _run_by_splits(_with_matrix(pl, buf), _multiclass_setup, _multiclass_split, _multiclass_combine)

# ---- Cox models ----
class _CoxData:
    """Survival data for Cox partial likelihood computations, with Efron (default, as R survival::coxph) or Breslow handling of tied event times."""

    def __init__(self, time, event, ties="efron"):
        """Store times and events, the event indices and the risk-set weight matrix (events by samples)."""
        self.time = np.asarray(time, dtype=float)
        self.event = np.asarray(event, dtype=int)
        self.ev_idx = np.where(self.event == 1)[0]
        self.M = (self.time[None, :] >= self.time[self.ev_idx][:, None]).astype(float)
        if ties == "efron":
            ev_t = self.time[self.ev_idx]
            for t in np.unique(ev_t):
                rows = np.where(ev_t == t)[0]
                d = rows.size
                if d > 1:
                    tied = self.ev_idx[rows]
                    for l, r in enumerate(rows):
                        self.M[r, tied] = 1.0 - l / d
        self.n = self.time.size

    def nll(self, eta):
        eta = eta - eta.max()
        S = self.M @ np.exp(eta)
        return float(-(eta[self.ev_idx] - np.log(S)).sum())

    def grad_hess(self, eta, full=True):
        """Gradient and Hessian of the negative partial log-likelihood with respect to eta."""
        e = np.exp(eta - eta.max())
        S = self.M @ e
        Pm = self.M * e[None, :] / S[:, None]
        g = Pm.sum(axis=0)
        g[self.ev_idx] -= 1.0
        if not full:
            w = (Pm - Pm ** 2).sum(axis=0)
            return g, w
        H = np.diag(Pm.sum(axis=0)) - Pm.T @ Pm
        return g, H

def _cox_ridge(X, time, event, lam, max_iter=50, tol=1e-7, ties="efron"):
    """Ridge-penalized Cox regression by damped Newton steps in dual form, Efron ties by default."""
    n = X.shape[0]
    cd = _CoxData(time, event, ties)
    K = X @ X.T
    a = np.zeros(n)
    f_old = cd.nll(K @ a) / n
    for _ in range(max_iter):
        eta = K @ a
        g, H = cd.grad_hess(eta)
        rhs = -(g / n + lam * a)
        A = (H / n) @ K + lam * np.eye(n)
        try:
            d = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            d = np.linalg.lstsq(A, rhs, rcond=None)[0]
        step, f_new = 1.0, None
        for _ in range(30):
            a_new = a + step * d
            f_new = cd.nll(K @ a_new) / n + 0.5 * lam * float(a_new @ K @ a_new)
            if f_new <= f_old + 1e-12:
                break
            step *= 0.5
        a = a_new
        if abs(f_old - f_new) < tol * (1 + abs(f_old)):
            f_old = f_new
            break
        f_old = f_new
    return X.T @ a

def _cox_cwboost(X, time, event, n_estimators=100, learning_rate=0.1, subsample=1.0, seed=1):
    """Component-wise least-squares gradient boosting on the Cox loss, as scikit-survival's ComponentwiseGradientBoostingSurvivalAnalysis. Returns the coefficients."""
    X = np.asarray(X, float)
    n, p = X.shape
    cd = _CoxData(time, event, "breslow")
    beta = np.zeros(p)
    eta = np.zeros(n)
    rng = np.random.RandomState(int(seed))
    n_inbag = max(1, int(subsample * n))
    for _ in range(int(n_estimators)):
        g, _w = cd.grad_hess(eta, full=False)
        resid = -g
        w = np.ones(n)
        if subsample < 1.0:
            w = np.zeros(n); w[rng.choice(n, n_inbag, replace=False)] = 1.0
        xw = X * w[:, None]
        num = xw.T @ resid
        den = (xw * xw).sum(axis=0)
        coef = np.divide(num, den, out=np.zeros(p), where=(num != 0) & (den > 0))
        err = ((resid[:, None] - X * coef[None, :]) ** 2).sum(axis=0)
        j = int(np.nanargmin(err))
        beta[j] += learning_rate * coef[j]
        eta += learning_rate * coef[j] * X[:, j]
    return beta

def _cox_lambda_max(X, time, event, l1_ratio, ties="efron"):
    """Smallest elastic-net penalty that sets all Cox coefficients to zero, as scikit-survival's Coxnet alphas_[0] (Breslow ties there)."""
    cd = _CoxData(time, event, ties)
    g, _ = cd.grad_hess(np.zeros(X.shape[0]), full=False)
    return float(np.max(np.abs(X.T @ g)) / (X.shape[0] * max(l1_ratio, 1e-3)))

def _cox_enet(X, time, event, lam, l1_ratio, beta0=None, max_outer=200, tol=1e-6, ties="efron"):
    """Elastic-net Cox regression by IRLS with cyclic coordinate descent and active-set KKT checks, as scikit-survival's CoxnetSurvivalAnalysis (glmnet; Breslow ties there). Returns the coefficients."""
    n, p = X.shape
    cd = _CoxData(time, event, ties)
    b = np.zeros(p) if beta0 is None else beta0.copy()
    l1, l2 = lam * l1_ratio, lam * (1 - l1_ratio)
    XT = np.ascontiguousarray(X.T)
    for _ in range(max_outer):
        eta = X @ b
        g, w = cd.grad_hess(eta, full=False)
        w = np.maximum(w, 1e-8)
        z = eta - g / w
        r = z - eta
        xw2 = (w[:, None] * X ** 2).sum(axis=0) / n
        WXT = XT * w
        xw2l = xw2.tolist()
        den = [v + l2 for v in xw2l]
        sq = [math.sqrt(v) for v in xw2l]
        b_old = b.copy()
        active = set(np.where(b != 0)[0].tolist())
        for _kkt in range(50):
            for _sweep in range(200):
                maxd = 0.0
                for j in active:
                    bj = float(b[j])
                    rho = float(WXT[j] @ r) / n + xw2l[j] * bj
                    sgn = 1.0 if rho > 0 else (-1.0 if rho < 0 else (0.0 if rho == 0 else rho))
                    nb = sgn * max(abs(rho) - l1, 0.0) / den[j]
                    if nb != bj:
                        r -= XT[j] * (nb - bj)
                        b[j] = nb
                        maxd = max(maxd, abs(nb - bj) * sq[j])
                if maxd < tol:
                    break
            rho_all = (X.T @ (w * r)) / n + xw2 * b
            viol = np.where((b == 0) & (np.abs(rho_all) > l1 + 1e-12))[0]
            if viol.size == 0:
                break
            active |= set(viol[np.argsort(-np.abs(rho_all[viol]))][:max(5, viol.size // 4)].tolist())
        if np.max(np.abs(b - b_old)) < 1e-5:
            break
    return b

def _breslow(time, event, eta, ties="efron"):
    """Baseline cumulative hazard of a Cox model: Breslow's estimator, with the Efron weighting of tied events when the model was fitted with Efron ties (as R survival::basehaz); returns (unique event times, cumulative hazard)."""
    cd = _CoxData(time, event, ties)
    e = np.exp(eta - eta.max())
    S = cd.M @ e
    ev_t = time[cd.ev_idx]
    ut = np.unique(ev_t)
    inc = np.array([np.sum(1.0 / S[ev_t == t]) for t in ut]) * np.exp(-eta.max())
    return ut, np.cumsum(inc)

def _step_eval(xs, ys, t, left=0.0):
    """Evaluate a right-continuous step function (xs, ys) at times t, using `left` before the first step."""
    idx = np.searchsorted(xs, t, side="right") - 1
    return np.where(idx >= 0, ys[np.clip(idx, 0, None)], left)

# ---- Kaplan-Meier, log-rank and univariate Cox ----
# 97.5% standard normal quantile for 95% confidence intervals.
_Z975 = 1.959963984540054

def _km(time, event):
    """Kaplan-Meier estimate with log-log Greenwood 95% CI, as lifelines' KaplanMeierFitter."""
    time = np.asarray(time, float); event = np.asarray(event, int)
    ut = np.unique(time[event == 1])
    S, lo, hi, var_acc = [], [], [], 0.0
    s = 1.0
    for t in ut:
        n = np.sum(time >= t); d = np.sum((time == t) & (event == 1))
        s *= (1 - d / n)
        var_acc += d / (n * (n - d)) if n > d else 0.0
        S.append(s)
        if 0 < s < 1:
            se = math.sqrt(var_acc) / abs(math.log(s))
            c = _Z975 * se
            lo.append(s ** math.exp(c)); hi.append(s ** math.exp(-c))
        else:
            lo.append(s); hi.append(s)
    return ut, np.array(S), np.array(lo), np.array(hi)

def _km_median(ut, S):
    """Median survival time: the first time S(t) <= 0.5, or None if not reached."""
    below = np.where(S <= 0.5)[0]
    return float(ut[below[0]]) if below.size else None

def _logrank(time, event, group):
    """Two-group log-rank test p-value, as lifelines' logrank_test and statsmodels' survdiff."""
    time = np.asarray(time, float); event = np.asarray(event, int); group = np.asarray(group, bool)
    O = E = V = 0.0
    for t in np.unique(time[event == 1]):
        at = time >= t
        n = at.sum(); n1 = (at & group).sum()
        d = ((time == t) & (event == 1)).sum(); d1 = ((time == t) & (event == 1) & group).sum()
        if n < 2:
            continue
        O += d1; E += d * n1 / n
        V += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1)
    if V <= 0:
        return float("nan")
    from scipy.stats import chi2
    return float(chi2.sf((O - E) ** 2 / V, 1))

def _cox_uni(x, time, event, max_iter=50, cd=None):
    """Univariate Cox regression with Efron ties by Newton-Raphson, as statsmodels' PHReg."""
    x = np.asarray(x, float); time = np.asarray(time, float); event = np.asarray(event, int)
    order = np.argsort(-time, kind="mergesort")
    xs, ts = x[order], time[order]
    ev = event == 1
    ut = np.unique(time[ev])
    if not ut.size:
        return 0.0, float("nan"), float("nan")
    k = np.searchsorted(-ts, -ut, side="right")
    tid = np.searchsorted(ut, time[ev])
    xe = x[ev]
    d = np.bincount(tid, minlength=ut.size)
    nt = ut.size

    def score_info(b):
        """Efron score and observed information at coefficient b."""
        m = b * xs
        mx = float(m.max())
        e = np.exp(m - mx)
        S0, S1, S2 = np.cumsum(e)[k - 1], np.cumsum(e * xs)[k - 1], np.cumsum(e * xs * xs)[k - 1]
        ee = np.exp(b * xe - mx)
        D0 = np.bincount(tid, ee, nt); D1 = np.bincount(tid, ee * xe, nt); D2 = np.bincount(tid, ee * xe * xe, nt)
        g, info = float(xe.sum()), 0.0
        for l in range(int(d.max())):
            j = d > l
            f = l / d[j]
            s0 = S0[j] - f * D0[j]; s1 = S1[j] - f * D1[j]; s2 = S2[j] - f * D2[j]
            g -= float(np.sum(s1 / s0))
            info += float(np.sum(s2 / s0 - (s1 / s0) ** 2))
        return g, info

    b = 0.0
    for _ in range(max_iter):
        g, info = score_info(b)
        if info <= 1e-12:
            break
        step = g / info
        b += step
        if abs(step) < 1e-9:
            break
    _, info = score_info(b)
    se = 1 / math.sqrt(info) if info > 1e-12 else float("nan")
    from scipy.stats import norm
    p = float(2 * norm.sf(abs(b / se))) if math.isfinite(se) and se > 0 else float("nan")
    return b, se, p

# ---- Survival metrics ----
def _cindex(time, event, risk):
    """Harrell's C-index with tied risks counted as 0.5, as scikit-survival's concordance_index_censored."""
    time = np.asarray(time, float); event = np.asarray(event, int); risk = np.asarray(risk, float)
    comp = (event[:, None] == 1) & ((time[:, None] < time[None, :])
                                   | ((time[:, None] == time[None, :]) & (event[None, :] == 0)))
    if not comp.any():
        return float("nan")
    conc = (risk[:, None] > risk[None, :]) + 0.5 * (risk[:, None] == risk[None, :])
    return float((conc * comp).sum() / comp.sum())

def _censor_steps(time_tr, event_tr):
    """Reverse Kaplan-Meier estimate of the censoring survival function; returns (times, G)."""
    t = np.asarray(time_tr, float); e = np.asarray(event_tr, int)
    ut = np.unique(t)
    at_risk = np.array([np.sum(t >= u) - np.sum((t == u) & (e == 1)) for u in ut], dtype=float)
    cens = np.array([np.sum((t == u) & (e == 0)) for u in ut], dtype=float)
    S = np.cumprod(1.0 - np.divide(cens, at_risk, out=np.zeros_like(cens), where=cens > 0))
    return ut, S

def _censor_G(time_tr, event_tr):
    """Censoring survival function G(t) from training data, as scikit-survival's CensoringDistributionEstimator."""
    ut, S = _censor_steps(time_tr, event_tr)
    last = float(S[-1]) if len(S) else 1.0
    tmax = float(ut[-1]) if len(ut) else -np.inf

    def G(tt, left=False):
        """Evaluate G at times tt (just before tt when left=True)."""
        tt = np.asarray(tt, float) - (1e-9 if left else 0)
        g = np.clip(_step_eval(ut, S, tt, 1.0), 0.0, 1.0)
        return np.where(tt > tmax, 0.0 if last <= 0 else np.nan, g)
    return G

def _ipcw_ok(time, t, G):
    """Whether time t is inside the test follow-up and has a positive censoring weight."""
    g = float(np.asarray(G(np.array([t])))[0])
    return bool(time.size) and time.min() <= t < time.max() and math.isfinite(g) and g > 0

def _uno_auc(time, event, risk, t, G):
    """Uno's IPCW cumulative/dynamic AUC at time t, as scikit-survival's cumulative_dynamic_auc."""
    if not _ipcw_ok(time, t, G):
        return None
    cases = (time <= t) & (event == 1)
    ctrl = time > t
    if cases.sum() == 0 or ctrl.sum() == 0:
        return None
    w = 1.0 / G(time[cases])
    rc, rn = risk[cases][:, None], risk[ctrl][None, :]
    tie = np.abs(rc - rn) <= np.finfo(float).eps
    num = (((rc > rn) & ~tie) + 0.5 * tie) * w[:, None]
    num = num.sum()
    return float(num / (w.sum() * ctrl.sum()))

def _integrated_auc(time, event, times, aucs):
    """Mean AUC(t) weighted by Kaplan-Meier survival drops, as cumulative_dynamic_auc's mean_auc."""
    ok = [(t, a) for t, a in zip(times, aucs) if a is not None and math.isfinite(a)]
    if not ok:
        return float("nan")
    tv, av = np.array(ok, dtype=float).T
    ut, S, _lo, _hi = _km(time, event)
    s_t = _step_eval(ut, S, tv, 1.0)
    d = -np.diff(np.r_[1.0, s_t])
    if s_t[-1] >= 1.0 or d.sum() <= 0:
        return float(np.mean(av))
    return float((av * d).sum() / (1.0 - s_t[-1]))

def _brier(time, event, surv_t, t, G):
    """IPCW Brier score at time t, as scikit-survival's brier_score; None when t is outside the usable range."""
    if not _ipcw_ok(time, t, G):
        return None
    case = (time <= t) & (event == 1)
    a = np.zeros(time.size)
    a[case] = surv_t[case] ** 2 / G(time[case])
    b = (time > t) * (1 - surv_t) ** 2 / float(np.asarray(G(np.array([t])))[0])
    return float(np.mean(a + b))

# ---- Random survival forest ----
class _RSF:
    """Random survival forest with log-rank splits and Nelson-Aalen leaf hazards (like scikit-survival's RandomSurvivalForest)."""
    def __init__(self, n_estimators=100, min_samples_leaf=3, max_features=None, seed=1, n_thresh=12):
        """Store number of trees, minimum leaf size, features per split, seed and thresholds per feature."""
        self.n_estimators, self.msl, self.mf, self.seed, self.nt = int(n_estimators), int(min_samples_leaf), max_features, int(seed), n_thresh

    def fit(self, X, time, event):
        """Grow each tree on a bootstrap sample."""
        rng = np.random.RandomState(self.seed)
        n, p = X.shape
        self.p, self._pack = p, None
        self.times = np.unique(time[event == 1]) if np.any(event == 1) else np.unique(time)
        mf = int(self.mf or max(1, int(np.sqrt(p))))
        self.trees, self.imp_ = [], np.zeros(p)
        for _ in range(self.n_estimators):
            idx = rng.randint(0, n, n)
            self.trees.append(self._grow(X, time, event, idx, rng, mf))
        return self

    def _leaf_chf(self, t, e):
        """Nelson-Aalen cumulative hazard of a leaf's samples on the forest's time grid."""
        out = np.zeros(self.times.size)
        if t.size == 0:
            return out
        ut = np.unique(t[e == 1])
        h, acc = np.zeros(ut.size), 0.0
        for k, s in enumerate(ut):
            nr = np.sum(t >= s); d = np.sum((t == s) & (e == 1))
            acc += d / nr
            h[k] = acc
        return _step_eval(ut, h, self.times, 0.0) if ut.size else out

    def _grow(self, X, time, event, idx, rng, mf):
        """Grow one tree depth-first; returns arrays (feature, threshold, left, right, leaf index, leaf hazards)."""
        feat, thr, left, right, leaf, chf = [], [], [], [], [], []

        def new_node():
            feat.append(-1); thr.append(0.0); left.append(-1); right.append(-1); leaf.append(-1)
            return len(feat) - 1
        root = new_node()
        stack = [(root, idx)]
        while stack:
            nid, ix = stack.pop()
            t, e = time[ix], event[ix]
            split = None
            if ix.size >= 2 * self.msl and e.sum() > 0:
                split = self._best_split(X[ix], t, e, rng, mf)
            if split is None:
                leaf[nid] = len(chf)
                chf.append(self._leaf_chf(t, e))
                continue
            j, th, stat = split
            self.imp_[j] += stat
            mask = X[ix, j] <= th
            feat[nid], thr[nid] = j, th
            l, r = new_node(), new_node()
            left[nid], right[nid] = l, r
            stack.append((l, ix[mask])); stack.append((r, ix[~mask]))
        return (np.array(feat), np.array(thr), np.array(left), np.array(right), np.array(leaf), np.array(chf))

    def _best_split(self, Xn, t, e, rng, mf):
        """Best split over a random subset of features by the log-rank statistic, respecting the minimum leaf size. Returns (feature, threshold, statistic) or None."""
        m = t.size
        d_t = np.unique(t[e == 1])
        R = (t[:, None] >= d_t[None, :]).astype(float)
        D = ((t[:, None] == d_t[None, :]) & (e[:, None] == 1)).astype(float)
        nk, dk = R.sum(0), D.sum(0)
        drawn = rng.choice(self.p, size=min(mf, self.p), replace=False)
        Xs = np.sort(Xn[:, drawn], axis=0)
        distinct = lambda v: v[np.r_[True, v[1:] != v[:-1]]]
        us = [distinct(Xs[:, k]) for k in range(drawn.size)]
        many = [k for k, u in enumerate(us) if u.size - 1 > self.nt]
        qs = np.quantile(Xn[:, drawn[many]], np.linspace(0.05, 0.95, self.nt), axis=0) if many else None
        feats, cands = [], []
        for k, j in enumerate(drawn):
            u = us[k]
            if u.size < 2:
                continue
            cand = (u[:-1] + u[1:]) / 2.0
            if cand.size > self.nt:
                cand = distinct(qs[:, many.index(k)])
            feats.append(int(j)); cands.append(cand)
        if not feats:
            return None
        sizes = [c.size for c in cands]
        L = np.concatenate([(Xn[:, j][None, :] <= c[:, None]) for j, c in zip(feats, cands)]).astype(float)
        nl = L.sum(1)
        ok = (nl >= self.msl) & (m - nl >= self.msl)
        if not ok.any():
            return None
        n1 = L @ R; d1 = L @ D
        with np.errstate(divide="ignore", invalid="ignore"):
            E1 = dk * n1 / nk
            Vv = dk * (n1 / nk) * (1 - n1 / nk) * (nk - dk) / np.maximum(nk - 1, 1)
            stat = np.abs((d1 - E1).sum(1)) / np.sqrt(Vv.sum(1))
        stat = np.where(ok & np.isfinite(stat), stat, -1.0)
        best, a = None, 0
        for j, cand, sz in zip(feats, cands, sizes):
            st = stat[a:a + sz]; a += sz
            if not ok[a - sz:a].any():
                continue
            k = int(np.argmax(st))
            if st[k] > 0 and (best is None or st[k] > best[2]):
                best = (j, float(cand[k]), float(st[k]))
        return best

    def _packed(self):
        """All trees in one node table (built once): leaves point to themselves, so walking every tree a fixed number of steps leaves each sample at its leaf."""
        if getattr(self, "_pack", None) is None:
            F, T, L, R, roots, off = [], [], [], [], [], 0
            for feat, thr, left, right, leaf, chf in self.trees:
                leafy = feat < 0
                own = np.arange(feat.size) + off
                F.append(np.where(leafy, 0, feat)); T.append(np.where(leafy, np.inf, thr))
                L.append(np.where(leafy, own, left + off)); R.append(np.where(leafy, own, right + off))
                roots.append(off); off += feat.size
            self._pack = tuple(np.concatenate(a) for a in (F, T, L, R)) + (np.array(roots),)
        return self._pack

    def chf(self, X, rows=1024):
        """Cumulative hazard per sample, averaged over trees. Samples walk every tree together, in blocks of rows; the leaves reached and the sums (tree by tree, in order) are as one tree at a time."""
        F, T, L, R, roots = self._packed()
        out = np.zeros((X.shape[0], self.times.size))
        for a in range(0, X.shape[0], rows):
            Xb = X[a:a + rows]
            node = np.repeat(roots[None, :], Xb.shape[0], axis=0)
            r = np.arange(Xb.shape[0])[:, None]
            while True:
                nxt = np.where(Xb[r, F[node]] <= T[node], L[node], R[node])
                if np.array_equal(nxt, node):
                    break
                node = nxt
            o = out[a:a + rows]
            for k, (feat, thr, left, right, leaf, chf) in enumerate(self.trees):
                o += chf[leaf[node[:, k] - roots[k]]]
        return out / len(self.trees)

    def risk(self, X):
        """Risk score: the cumulative hazard summed over the time grid."""
        return self.chf(X).sum(axis=1)

# ---- Survival models ----
class _Surv:
    """Common wrapper around the survival models: ridge Cox, elastic-net Cox, component-wise boosting and RSF."""
    def __init__(self, model, params, seed):
        self.model, self.P, self.seed = model, dict(params), int(seed)

    def fit(self, X, time, event):
        """Fit the model and, for linear models, the baseline hazard (Efron ties for ridge Cox and Coxnet, Breslow for component-wise boosting, as scikit-survival and mboost)."""
        m, P = self.model, self.P
        self.kind = "linear"
        if m == "COXPH":
            self.beta = _cox_ridge(X, time, event, float(P["alpha (ridge penalty)"]))
        elif m == "COXNET":
            l1r = float(P["l1_ratio"])
            lam = float(P["penalty strength"]) * _cox_lambda_max(X, time, event, l1r)
            self.beta = _cox_enet(X, time, event, lam, l1r)
        elif m == "GBS":
            self.beta = _cox_cwboost(X, time, event, int(P["n_estimators"]), float(P["learning_rate"]),
                                     float(P["subsample"]), self.seed)
        elif m == "RSF":
            self.est = _RSF(n_estimators=int(P["n_estimators"]),
                            min_samples_leaf=int(P["min_samples_leaf"]), max_features=int(P["max_features"]),
                            seed=self.seed).fit(X, time, event)
            self.kind = "rsf"
        else:
            raise ValueError(f"Unknown survival model '{m}'.")
        if self.kind != "rsf":
            self.bt, self.bH = _breslow(time, event, self.lp(X), "breslow" if m == "GBS" else "efron")
        return self

    def lp(self, X):
        """Linear predictor (log relative hazard)."""
        if self.kind == "linear":
            return X @ self.beta
        if self.kind == "xgb":
            return np.asarray(self.est.predict(X, output_margin=True), dtype=float)
        return np.log(np.maximum(self.est.risk(X), 1e-12))

    def risk(self, X):
        """Risk score used for concordance (higher means shorter survival)."""
        return self.est.risk(X) if self.kind == "rsf" else self.lp(X)

    def surv(self, X, times):
        if self.kind == "rsf":
            H = self.est.chf(X)
            return np.exp(-np.array([_step_eval(self.est.times, h, times, 0.0) for h in H]))
        H0 = _step_eval(self.bt, self.bH, np.asarray(times, float), 0.0)
        return np.exp(-np.exp(self.lp(X))[:, None] * H0[None, :])

    def importance(self, X, time=None, event=None):
        """Feature importance: |coefficient| for linear models, gain for XGBoost, or the permutation drop in C-index (split statistic when no outcome is given) for RSF."""
        if self.kind == "linear":
            return np.abs(self.beta)
        if self.kind == "xgb":
            sc = self.est.get_booster().get_score(importance_type="total_gain")
            return np.array([sc.get(f"f{j}", 0.0) for j in range(X.shape[1])])
        if time is None:
            return self.est.imp_.copy()
        rng = np.random.RandomState(self.seed)
        base = _cindex(time, event, self.risk(X))
        n, p = X.shape
        reps = 5
        perms = [[rng.permutation(n) for _ in range(reps)] for _ in range(p)]
        out = np.zeros(p)
        step = max(1, 20000 // (reps * n))
        for a in range(0, p, step):
            js = range(a, min(p, a + step))
            stack = []
            for j in js:
                for perm in perms[j]:
                    Xp = X.copy()
                    Xp[:, j] = Xp[perm, j]
                    stack.append(Xp)
            risks = self.risk(np.concatenate(stack)).reshape(len(js), reps, n)
            for k, j in enumerate(js):
                out[j] = float(np.mean([base - _cindex(time, event, risks[k, r]) for r in range(reps)]))
        return out

# ---- Survival runs ----
class _SurvCurve:
    """A survival model's risk score (optional) and survival probabilities at fixed times, as one picklable prediction function, so SHAP of all of them comes from the same sampled coalitions."""
    def __init__(self, sm, times, with_risk=True):
        """Store the fitted model, the times and whether the risk score comes first."""
        self.sm, self.times, self.with_risk = sm, np.asarray(times, float), with_risk

    def __call__(self, M):
        """Risk score and survival probabilities per row."""
        sm = self.sm
        if sm.kind == "rsf":
            H = sm.est.chf(M)
            k = np.searchsorted(sm.est.times, self.times, side="right") - 1
            S = np.exp(-np.where(k[None, :] >= 0, H[:, np.clip(k, 0, None)], 0.0))
            r = H.sum(axis=1)
        else:
            S, r = sm.surv(M, self.times), sm.risk(M)
        return np.column_stack([r, S]) if self.with_risk else S

def _fit_survival(model, X, time, event, tune, k_inner, seed):
    """Tune a survival model by inner-CV C-index and refit it on all training data; returns (model, tuning info)."""
    space, fixed = _split_space(model, "surv", tune, X.shape[1], X.shape[0])

    def fit_predict(Xa, tgt, Xb, params):
        """Fit a candidate on the inner training fold and return validation risk scores."""
        ta, ea = tgt
        if ea.sum() < 2:
            return np.zeros(Xb.shape[0])
        return _Surv(model, {**fixed, **params}, seed).fit(Xa, ta, ea).risk(Xb)

    score = lambda tgt, r: _cindex(tgt[0], tgt[1], r)
    best, n_eval, used = _search(
        space, lambda prm: _cv_score(X, (time, event), event, k_inner, seed,
                                     lambda a, b, c: fit_predict(a, b, c, prm), score),
        (tune or {}).get("method", "random"), (tune or {}).get("budget", 10), seed)
    _say("fit")
    sm = _fitted(lambda: _Surv(model, {**fixed, **best}, seed).fit(X, time, event))
    return sm, {"chosen": {k: v for k, v in best.items()}, "search": used, "n_evaluated": n_eval}

def _survival_setup(pl):
    """Data, survival outcome, evaluation times and outer splits of a survival run (shared by every split)."""
    feats, cont = _common(pl)
    tcol, ecol = pl["time_col"], pl["event_col"]
    ev_val = str(pl.get("event_value", "1"))
    recs, idx = [], []
    for i, r in enumerate(pl["data"]):
        if r.get(ecol) is None or not _time_ok(r.get(tcol)):
            continue
        recs.append(r); idx.append(i)
    X = _feature_matrix(pl, idx, recs, feats)
    time = np.array([float(r[tcol]) for r in recs])
    event = np.array([1 if str(r[ecol]) == ev_val or _num_eq(r[ecol], ev_val) else 0 for r in recs])
    na = pl.get("na_action", "impute_knn")
    rows, cols = _global_na(X, feats, na)
    X, time, event = X[rows][:, cols], time[rows], event[rows]
    feats = [f for f, k in zip(feats, cols) if k]
    model = pl["model"]
    _check_nan_support(X, model, na)
    seed = int(pl.get("seed", 1))
    eval_t = np.asarray(pl["times"], dtype=float) if pl.get("times") else _eval_times(time, event)
    eval_t = eval_t[eval_t > 0]
    horizon = float(pl.get("horizon") or np.max(time))
    parts = _sliding_partition(event, p=float(pl.get("split_ratio", 0.7)), times=int(pl.get("k_outer", 5)), seed=seed)
    return {"feats": feats, "cont": cont, "X": X, "time": time, "event": event, "na": na, "model": model,
            "seed": seed, "eval_t": eval_t, "horizon": horizon, "is_tree": model == "RSF", "parts": parts,
            "shap_t": _survshap_times(time, event)}

def _survival_split(ctx, pl, fi):
    """Outer split fi of a survival run: fold-wise preprocessing, tuning, fit, C-index, calibration, AUC(t) and Brier(t), out-of-fold risk ranks, time-dependent ROC data, importance, SHAP on the first split (the risk score explained as a black box, as shap does for models it cannot read)."""
    feats, cont, X, time, event, na = ctx["feats"], ctx["cont"], ctx["X"], ctx["time"], ctx["event"], ctx["na"]
    model, seed, eval_t, parts = ctx["model"], ctx["seed"], ctx["eval_t"], ctx["parts"]
    tr = parts[fi]
    _SPLIT[:] = [fi + 1, len(parts)]
    _say("prep")
    te = np.setdiff1d(np.arange(len(time)), tr)
    prep, Rtr, Rte = _fold_prep(ctx, fi, cont, na, X, tr, te)
    names = [f for f, k in zip(feats, prep.keep_) if k]
    Xtr, Xte = prep.transform_raw(Rtr), prep.transform_raw(Rte)
    sm, info = _fit_survival(model, Xtr, time[tr], event[tr], pl.get("tune"), pl.get("k_inner", 5), seed)
    _say("test")
    risk = sm.risk(Xte)
    lp = sm.lp(Xte)
    G = _censor_G(time[tr], event[tr])
    g_t, g_s = _censor_steps(time[tr], event[tr])
    out = {"td_split": {"t": [float(v) for v in time[te]], "e": [int(v) for v in event[te]],
                        "r": [float(f"{v:.6g}") for v in risk], "gt": [float(v) for v in g_t],
                        "gs": [float(f"{v:.6g}") for v in g_s]}}
    S = sm.surv(Xte, eval_t)
    out["a_t"] = [_uno_auc(time[te], event[te], risk, t, G) for t in eval_t]
    out["b_t"] = [_brier(time[te], event[te], S[:, k], t, G) for k, t in enumerate(eval_t)]
    out["te"] = te
    try:
        calib = (_cox_uni(lp - lp.mean(), time[te], event[te])[0]
                 if sm.kind == "linear" and event[te].sum() >= 2 else float("nan"))
    except Exception:
        calib = float("nan")
    out["per"] = {"cIndex": _cindex(time[te], event[te], risk), "calib": calib}
    # ISSUE: When model prediction is 0.5 across all patients, previous code would rank the patients' risk based on the position in the uploaded file
    # FIX: Implemented scipy's rankdata for robustness toward such edge case
    from scipy.stats import rankdata
    out["ranks"] = (rankdata(risk, method="average") - 0.5) / len(risk)
    if len(parts) == 1 and sm.kind == "linear":
        try:
            out["spec"] = _model_spec(prep, names, sm.beta)
        except Exception:
            pass
    raw_imp = sm.importance(Xte, time[te], event[te]) if sm.kind == "rsf" else sm.importance(Xtr)
    out["imp"] = dict(zip(names, _scale_0_100(raw_imp)))
    out["tuned"] = info
    if pl.get("shap"):
        _say("shap")
        bg = _shap_background(Xtr)
        if sm.model in ("COXPH", "COXNET"):
            lin = (Xte - Xtr.mean(axis=0)) * sm.beta[None, :]
            phi = lambda: np.concatenate([lin[:, :, None], _agnostic_shap(_SurvCurve(sm, ctx["shap_t"], False), Xte, bg, seed)], axis=2)
        else:
            phi = lambda: _agnostic_shap(_SurvCurve(sm, ctx["shap_t"], True), Xte, bg, seed)
        _explain_part(out, "shap_split", lambda: _shap_split(te, names, phi(), Rte))
    return out

def _survshap_times(time, event):
    """SurvSHAP(t) time grid: the unique event times, as survshap evaluates a model at its own event times."""
    ev = np.unique(np.asarray(time, float)[np.asarray(event) == 1])
    return ev if ev.size else np.unique(np.asarray(time, float))

def _survshap_curves(phi, t, names, time, event):
    """Mean |SurvSHAP(t)| over the samples at each grid time for every feature, ranked by the trapezoid integral of the mean |SurvSHAP(t)| over the grid, as survshap's ModelSurvSHAP (aggregation "integral"); the plot shows the first ones (max_vars). Also the cohort's times and events for the risk table under the plot."""
    m = np.mean(np.abs(phi), axis=0)
    psi = (np.diff(t)[None, :] * (m[:, 1:] + m[:, :-1]) / 2).sum(axis=1) if t.size > 1 else m[:, 0]
    order = np.argsort(psi)[::-1]
    return {"t": [float(v) for v in t],
            "rows": [{"name": names[j], "psi": float(psi[j]), "v": [float(v) for v in m[j]]} for j in order],
            "cohort": {"t": [float(v) for v in time], "e": [int(v) for v in event]}}

def _survival_combine(ctx, pl, folds):
    """Combine the outer splits of a survival run into the seed's result: mean C-index, IBS, integrated AUC and calibration, mean AUC(t)/Brier(t), out-of-fold Kaplan-Meier risk groups, time-dependent ROC data, importance and out-of-fold SHAP pooled over the splits."""
    time, event, eval_t = ctx["time"], ctx["event"], ctx["eval_t"]
    per = [f["per"] for f in folds]
    imps = [f["imp"] for f in folds]
    tuned = [f["tuned"] for f in folds]
    td_splits = [f["td_split"] for f in folds]
    test_te = [np.asarray(f["te"], dtype=int) for f in folds]
    aucs_t = [f["a_t"] for f in folds]
    brier_t = [f["b_t"] for f in folds]
    oof = [[] for _ in range(len(time))]
    for f in folds:
        for i, rr in zip(f["te"], f["ranks"]):
            oof[i].append(rr)
    pooled = _pooled_shap(folds, ctx["feats"])
    shap_rows = _shap_rows(pooled[0][:, :, 0], pooled[1], pooled[2], int(pl.get("top_k", 12))) if pooled else []
    survshap = _survshap_curves(pooled[0][:, :, 1:], ctx["shap_t"], pooled[2], time, event) if pooled and pooled[0].shape[2] > 1 else None
    A = np.array([[np.nan if v is None else v for v in r] for r in aucs_t], dtype=float)
    Bm = np.array([[np.nan if v is None else v for v in r] for r in brier_t], dtype=float)
    ok = np.isfinite(Bm).all(axis=0) if len(Bm) else np.zeros(eval_t.size, bool)
    tv = eval_t[ok]
    for d, te, a_row, b_row in zip(per, test_te, A, Bm):
        if tv.size >= 2:
            d["ibs"] = float(_trapz(b_row[ok], tv) / (tv[-1] - tv[0]))
        else:
            d["ibs"] = float(b_row[ok][0]) if tv.size == 1 else float("nan")
        a_ok = [None if not np.isfinite(v) else float(v) for v in a_row[ok]]
        d["iAuc"] = _integrated_auc(time[te], event[te], tv, a_ok)
    time_auc = [{"t": float(t), "auc": float(np.nanmean(A[:, k]))} for k, t in enumerate(eval_t) if ok[k] and np.isfinite(A[:, k]).any()]
    brier = [{"t": 0.0, "b": 0.0}] + [{"t": float(t), "b": float(np.nanmean(Bm[:, k]))} for k, t in enumerate(eval_t) if ok[k]]
    km = _km_risk_groups(time, event, oof, ctx["horizon"])
    ms = lambda k: _nanmean([d[k] for d in per])
    return {
        "seed": ctx["seed"], "spec": folds[0].get("spec") if len(folds) == 1 else None, "cIndex": ms("cIndex"), "cIndex_sd": _sd([d["cIndex"] for d in per]),
        "ibs": ms("ibs"), "iAuc": ms("iAuc"), "calib": ms("calib"),
        "timeAuc": time_auc, "brier": brier, "km": km, "td_splits": td_splits, "eval_times": eval_t.tolist(),
        "imp": _avg_importance(imps), "per_fold": per, "tuning": tuned, "shap": shap_rows, "survshap": survshap,
        "n_samples": int(len(time)), "n_events": int(event.sum()), "n_features": len(ctx["feats"]),
    }

def _run_survival(pl, buf=None):
    """Repeated holdout for a survival model (one seed), split by split; see _run_by_splits."""
    return _run_by_splits(_with_matrix(pl, buf), _survival_setup, _survival_split, _survival_combine)

def _time_ok(v):
    """Whether a value is a finite, non-negative number usable as a survival time."""
    try:
        t = float(v)
    except (TypeError, ValueError):
        return False
    return math.isfinite(t) and t >= 0

def _num_eq(v, target):
    """Whether two values are numerically equal (False if either is not a number)."""
    try:
        return float(v) == float(target)
    except (TypeError, ValueError):
        return False

def _km_curve_points(time, event, horizon):
    """Kaplan-Meier step points with CI up to the horizon, censoring times and median survival."""
    ut, S, lo, hi = _km(time, event)
    pts = [{"t": 0.0, "s": 1.0, "lo": 1.0, "hi": 1.0}]
    for t, s, l, h in zip(ut, S, lo, hi):
        if t > horizon:
            break
        pts.append({"t": float(t), "s": float(s), "lo": float(l), "hi": float(h)})
    last = pts[-1]
    pts.append({"t": float(horizon), "s": last["s"], "lo": last["lo"], "hi": last["hi"]})
    cens = sorted(float(t) for t, e in zip(time, event) if e == 0 and t <= horizon)
    return pts, cens, _km_median(ut, S)

def _eval_times(time, event):
    """Evaluation time grid: all unique positive event times (the maximum time if there are none)."""
    te = np.unique(np.asarray(time, float)[np.asarray(event) == 1])
    te = te[te > 0]
    return te if te.size else np.array([float(np.max(time))])

def _km_risk_groups(time, event, oof, horizon):
    """Split samples at the median of their mean out-of-fold risk rank into low and high risk groups."""
    horizon = float(horizon)
    has = np.array([len(o) > 0 for o in oof])
    score = np.array([np.mean(o) if o else np.nan for o in oof])
    t, e, s = time[has], event[has], score[has]
    high = s > np.median(s)
    groups = []
    for name, mask in (("Low risk", ~high), ("High risk", high)):
        pts, cens, med = _km_curve_points(t[mask], e[mask], horizon)
        groups.append({"name": name, "points": pts, "censor": cens, "median": med, "n": int(mask.sum()), "events": int(e[mask].sum())})
    if not high.any() or high.all():
        # All mean ranks are equal (no variation in predicted risk): one group is empty, so the
        # log-rank test and the group hazard ratio are not estimable.
        return {"groups": groups, "logrankP": None, "hrGroup": float("nan"), "n_used": int(has.sum()),
                "note": "Risk groups are undefined: the predicted risk did not vary between samples."}
    try:
        b, se, _ = _cox_uni(high.astype(float), t, e)
        hr = float(math.exp(b))
    except Exception:
        hr = float("nan")
    return {"groups": groups, "logrankP": _logrank(t, e, high), "hrGroup": hr, "n_used": int(has.sum())}

# ---- Univariate hazard-ratio table ----
def _hr_table(pl):
    """Univariate Cox hazard ratio per standardized feature with 95% CI and p-value, sorted by HR."""
    feats = list(pl["features"])
    tcol, ecol = pl["time_col"], pl["event_col"]
    ev_val = str(pl.get("event_value", "1"))
    recs = [r for r in pl["data"] if r.get(ecol) is not None and _time_ok(r.get(tcol))]
    X = _matrix(recs, feats)
    time = np.array([float(r[tcol]) for r in recs])
    event = np.array([1 if str(r[ecol]) == ev_val or _num_eq(r[ecol], ev_val) else 0 for r in recs])
    out = []
    cd_all = _CoxData(time, event)
    for j, f in enumerate(feats):
        x = X[:, j]
        ok = np.isfinite(x)
        if ok.sum() < 5 or np.nanstd(x) == 0:
            continue
        z = (x[ok] - x[ok].mean()) / x[ok].std(ddof=1)
        b, se, p = _cox_uni(z, time[ok], event[ok], cd=cd_all if ok.all() else None)
        if not math.isfinite(se):
            continue
        out.append({"name": f, "rank": j + 1, "hr": math.exp(b), "lo": math.exp(b - _Z975 * se), "hi": math.exp(b + _Z975 * se),
                    "p": p, "risky": bool(b > 0)})
    out.sort(key=lambda r: -r["hr"])
    return {"hr": out}

# ---- Data reading: delimiters, missing-value tokens and number formats ----
_DELIMS = [",", "\t", ";", "|"]
_EXTRA_NA = {"."}
_DEC_COMMA = __import__("re").compile(r"^[+-]?(\d+,\d*|,\d+)([eE][+-]?\d+)?$")
_THOUSANDS3 = __import__("re").compile(r"^[+-]?\d{1,3}(,\d{3})+$")
_EU_FULL = __import__("re").compile(r"^[+-]?\d{1,3}(\.\d{3})+,\d+$")
_LEADING0 = __import__("re").compile(r"^[+-]?0\d")
_DOT_THOUSANDS = __import__("re").compile(r"^[+-]?[1-9]\d{0,2}(\.\d{3})+$")
# Text-column entries read as missing values.
_TEXT_NA = {"", "NA", "N/A", "n/a", "#N/A", "NaN", "nan", "."}
# Numeric columns of the last read table as one float buffer, passed to JavaScript separately from the JSON.
_OUT_BIN = None

def _decode(raw, report):
    """Decode file bytes as UTF-16 (with or without BOM), UTF-8 or Windows-1252, noting the encoding in the report."""
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        report.append({"code": "encoding", "message": "The file is UTF-16 text and was read as such."})
        return raw.decode("utf-16")
    head = raw[:4000]
    if len(head) >= 4 and head.count(b"\x00") > len(head) // 4:
        le = head[1::2].count(b"\x00") > head[0::2].count(b"\x00")
        report.append({"code": "encoding", "message": "The file is UTF-16 text without a byte-order mark and was read as such."})
        return raw.decode("utf-16-le" if le else "utf-16-be", errors="replace")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        report.append({"code": "encoding", "message": "The file is not UTF-8; it was read as Windows-1252 (Excel's default). Check that special characters (µ, β, accents) look right."})
        return raw.decode("cp1252", errors="replace")

def _csv_reader(text, delim):
    import csv
    import io
    csv.field_size_limit(2 ** 31 - 1)
    return csv.reader(io.StringIO(text), delimiter=delim, quotechar='"')

def _sniff(text, name):
    """Guess the delimiter from the first lines by field-count consistency."""
    lines = [ln for ln in text.split("\n", 80)[:80] if ln.strip()][:60]
    if not lines:
        return ",", 0, 0
    sample = "\n".join(lines)
    best = None
    for d in _DELIMS:
        counts = [len(r) for r in _csv_reader(sample, d) if any(c.strip() for c in r)]
        if not counts:
            continue
        head, data = counts[0], counts[1:] or counts[:1]
        mode = max(set(data), key=data.count)
        consistent = sum(c == mode for c in data) / len(data)
        prefer = 1 if (name.lower().endswith((".tsv", ".tab")) and d == "\t") else 0
        score = (mode > 1, consistent, head == mode, prefer, mode)
        if best is None or score > best[0]:
            best = (score, d, head, mode)
    return best[1], best[2], best[3]

def _clean_cell(v):
    """Strip whitespace, BOM and zero-width characters from a cell; None for non-strings."""
    if not isinstance(v, str):
        return None
    return v.strip().strip("﻿​")

def _unique_names(names, report):
    """Fill empty column names and make duplicates unique with .1, .2 suffixes, reporting the changes."""
    out, seen, renamed = [], set(), []
    for k, nm in enumerate(names):
        base = nm if nm else ("Sample_ID" if k == 0 else f"Column_{k + 1}")
        if not nm:
            report.append({"code": "empty_name", "message": (f"Column {k + 1} had no name, so it is called “{base}”"
                                                               + (" (row names)." if k == 0 else "."))})
        cand, j = base, 0
        while cand in seen:
            j += 1
            cand = f"{base}.{j}"
        if cand != base and nm:
            renamed.append(f"{base} → {cand}")
        seen.add(cand)
        out.append(cand)
    if renamed:
        report.append({"code": "duplicate_names", "message": "Duplicate column names were renamed: " + ", ".join(renamed[:8])
                       + (f" and {len(renamed) - 8} more" if len(renamed) > 8 else "") + ".", "columns": renamed})
    return out

def _block_numbers(block, na_tokens, semicolon=False):
    """Parse a block of text cells to floats, recognizing NA tokens, Unicode minus signs and, for semicolon files, decimal commas and dot thousands separators."""
    import pandas as pd
    m, k = block.shape
    flat = block.ravel(order="F")
    ok = pd.to_numeric(pd.Series(flat, dtype=object), errors="coerce").notna().to_numpy()
    info = {}
    if semicolon and ok.any():
        idx = np.flatnonzero(ok)
        sv = pd.Series(flat[idx], dtype=object).astype(str).str.strip()
        dg = sv.str.match(_DOT_THOUSANDS).to_numpy()
        ok[idx[dg]] = False
        dd = idx[sv.str.contains(".", regex=False).to_numpy() & ~dg]
        for c in np.unique(dd // m).tolist():
            info.setdefault(c, {})["dotdec"] = True
    F = np.full(flat.size, np.nan)
    if ok.any():
        F[ok] = flat[ok].astype(np.float64)
    miss = np.flatnonzero(~ok)
    problems = {}
    if miss.size:
        s = pd.Series(flat[miss], dtype=object).astype(str).str.strip().str.strip("﻿​")
        mi = s.str.match("^−\\d").to_numpy()
        if mi.any():
            s = s.where(~mi, s.str.replace("−", "-", n=1, regex=False))
        is_na = (s.isin(na_tokens) | (s == "")).to_numpy()
        cols_all = miss // m
        named = is_na & (s != "").to_numpy()
        if named.any():
            for c, tok in zip(cols_all[named].tolist(), s[named].tolist()):
                d = info.setdefault(c, {}).setdefault("na", {})
                d[tok] = d.get(tok, 0) + 1
        rest = np.flatnonzero(~is_na)
        if rest.size:
            rs = s.iloc[rest]
            okr = pd.to_numeric(rs, errors="coerce").notna().to_numpy()
            if semicolon:
                okr &= ~rs.str.match(_DOT_THOUSANDS).to_numpy()
            cells = miss[rest]
            if okr.any():
                F[cells[okr]] = rs.to_numpy()[okr].astype(np.float64)
                for c in np.unique(cells[okr & mi[rest]] // m).tolist():
                    info.setdefault(c, {})["minus"] = int(((cells[okr & mi[rest]] // m) == c).sum())
            left = ~okr
            lv, lc = rs.to_numpy()[left], cells[left]
            if semicolon and lv.size:
                ls = pd.Series(lv, dtype=object)
                eu = ls.str.match(_EU_FULL).to_numpy()
                dc = ls.str.match(_DEC_COMMA).to_numpy() & ~eu
                conv = np.where(eu, ls.str.replace(".", "", regex=False).str.replace(",", ".", regex=False),
                                ls.str.replace(",", ".", regex=False))
                good = eu | dc
                if good.any():
                    F[lc[good]] = conv[good].astype(np.float64)
                    for c in np.unique(lc[good] // m).tolist():
                        info.setdefault(c, {})["dc"] = True
                lv, lc = lv[~good], lc[~good]
            for cell, v in zip(lc.tolist(), lv.tolist()):
                problems.setdefault(cell // m, {})[cell % m] = v
    return F.reshape((k, m)).T, problems, info

def _merge_info(into, info, offset_cols=None):
    """Merge per-column format info (NA token counts, minus counts, flags) into an accumulator."""
    for c, d in info.items():
        c = offset_cols[c] if offset_cols is not None else c
        t = into.setdefault(c, {})
        for key, v in d.items():
            if key == "na":
                na = t.setdefault("na", {})
                for tok, n in v.items():
                    na[tok] = na.get(tok, 0) + n
            elif key == "minus":
                t["minus"] = t.get("minus", 0) + v
            else:
                t[key] = t.get(key) or v

def _fast_numbers(text, read, width, na_tokens, delim):
    """Fast path: read clearly numeric columns with pandas read_csv as floats and the rest as text."""
    import io
    import pandas as pd
    if delim == ";":
        return None
    head = pd.read_csv(io.StringIO(text), nrows=200, **read).to_numpy(dtype=object)
    Fh, pr, hinfo = _block_numbers(head, na_tokens)
    num_cols = [j for j in range(width) if j not in pr and np.isfinite(Fh[:, j]).any() and not hinfo.get(j, {}).get("minus")]
    if not num_cols:
        return None
    opts = {k: v for k, v in read.items() if k not in ("dtype", "na_filter")}
    try:
        numset = set(num_cols)
        df = pd.read_csv(io.StringIO(text), dtype={j: (float if j in numset else str) for j in range(width)},
                         na_filter=True, keep_default_na=False, na_values={j: sorted(na_tokens | {""}) for j in num_cols},
                         float_precision="round_trip", low_memory=False, **opts)
    except (ValueError, TypeError, OverflowError):
        return None
    str_cols = [j for j in range(width) if j not in numset]
    F = np.full((len(df), width), np.nan)
    F[:, num_cols] = df[num_cols].to_numpy(dtype=float)
    block = df[str_cols].fillna("").to_numpy(dtype=object) if str_cols else np.empty((len(df), 0), dtype=object)
    info = {j: {"na": hinfo[j]["na"]} for j in num_cols if hinfo.get(j, {}).get("na")}
    return F, str_cols, block, info

def _resolve_column(probs, delim, info):
    """Decide whether a column with unparsed cells is numeric (fixing decimal commas and thousands separators) or text. Returns (kind, fixed values, notes)."""
    vals = list(probs.values())
    comma = [v for v in vals if "," in v]
    if comma and delim != ";" and all(_THOUSANDS3.match(v) for v in comma):
        return "text", None, {"ambiguous": True}
    fixed, bad = {}, []
    for r, v in probs.items():
        x = None
        if delim == ";" and _DOT_THOUSANDS.match(v):
            if info.get("dc") and not info.get("dotdec"):
                x = float(v.replace(".", ""))
            elif info.get("dotdec") and not info.get("dc"):
                x = float(v)
            else:
                return "text", None, {"ambiguous": True}
        elif delim == "\t" and "," in v:
            if _EU_FULL.match(v):
                x = float(v.replace(".", "").replace(",", "."))
            elif _DEC_COMMA.match(v):
                x = float(v.replace(",", "."))
        if x is None:
            bad.append(v)
        else:
            fixed[r] = x
    if bad:
        return "text", None, {"bad": bad}
    return "num", fixed, {"decimal_comma": bool(info.get("dc")) or (bool(fixed) and any("," in v for v in vals))}

def _is_number(x, delim):
    """Whether a string parses as a number, allowing decimal commas when the delimiter is not a comma."""
    try:
        float(x)
        return True
    except ValueError:
        if delim != "," and "," in x:
            try:
                float(x.replace(".", "").replace(",", ".") if _EU_FULL.match(x) else x.replace(",", "."))
                return True
            except ValueError:
                return False
        return False

def _read_table(pl, buf=None):
    """Read an uploaded table into column data for the app."""
    import io
    import re
    import pandas as pd
    from pandas._libs.parsers import STR_NA_VALUES
    global _OUT_BIN
    _OUT_BIN = None
    name = str(pl.get("name", ""))
    transpose = bool(pl.get("transpose"))
    report = []
    raw = bytes(buf.to_py()) if hasattr(buf, "to_py") else bytes(buf or b"")
    text = _decode(raw, report)
    del raw
    if not text.strip():
        raise ValueError("The file is empty.")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"(?m)^[ \t]+$", "", text)
    lines = text.split("\n")
    lead = 0
    while lead < len(lines) and (lines[lead].startswith(("#", "!")) or not lines[lead].strip()):
        lead += 1
    bang = [i for i in range(lead, len(lines)) if lines[i].startswith("!")]
    n_meta = sum(1 for i in range(lead) if lines[i].strip()) + len(bang)
    if n_meta:
        drop = set(bang)
        text = "\n".join(ln for i, ln in enumerate(lines[lead:], start=lead) if i not in drop)
        report.append({"code": "metadata_lines", "message": f"{n_meta} metadata or comment line(s) (starting with “!” or “#”) were skipped."})
    del lines
    if not text.strip():
        raise ValueError("The file has no table (only metadata or comment lines).")
    _say("read", step="structure", frac=0)
    delim, n_head, n_data = _sniff(text, name)
    width = max(n_head, n_data, 1)
    rd = _csv_reader(text, delim)
    header, short, long_, n_rec, last_empty = None, [], [], 0, True
    for rec in rd:
        if not rec or (len(rec) == 1 and not rec[0].strip()):
            continue
        if header is None:
            header = rec
            continue
        n_rec += 1
        last_empty = last_empty and len(rec) == width and not rec[-1].strip()
        if len(rec) < width:
            short.append((rd.line_num, len(rec)))
        elif len(rec) > width:
            long_.append((rd.line_num, len(rec)))
    if header is None or not n_rec:
        raise ValueError("The file has a header but no data rows.")
    if long_ or short:
        def lines(v):
            return ", ".join(map(str, v[:6])) + (" …" if len(v) > 6 else "")
        parts = []
        if long_:
            parts.append(f"{len(long_)} row(s) with more fields ({lines([f'line {ln} has {k}' for ln, k in long_])})")
        if short:
            parts.append(f"{len(short)} row(s) with fewer fields ({lines([f'line {ln} has {k}' for ln, k in short])})")
        raise ValueError(f"The rows do not line up with the header, which has {width} columns: " + "; ".join(parts) + ". "
                         "Check for an unquoted delimiter inside a value or a broken line. A missing value needs an empty cell, not a missing one.")
    row_names = n_data == n_head + 1 and n_head >= 1
    if row_names and last_empty:
        raise ValueError("Every data row has one more field than the header, and the last field is always empty. "
                         "This can be an extra delimiter at the end of each data row, or R row names with an empty last column, "
                         "and the two readings put the values under different column names. Remove the extra delimiter "
                         "(or add a name for the first column in the header) and upload the file again.")
    header = [_clean_cell(v) or "" for v in header] + [""] * (width - len(header))
    if row_names:
        header = [""] + header[:n_head]
        report.append({"code": "row_names", "message": "The header has one name fewer than the data rows (R write.table layout), so the first column is read as row names."})
    na_tokens = set(STR_NA_VALUES) | _EXTRA_NA
    semicolon = delim == ";"
    read = dict(sep=delim, header=0, names=list(range(width)), dtype=str, na_filter=False, skip_blank_lines=True,
                quotechar='"', doublequote=True, engine="c")
    chunk = max(50, int(2_000_000 // max(1, width)))
    info = {}
    _say("read", step="values", frac=0)

    if not transpose:
        probs = {}
        fast = _fast_numbers(text, read, width, na_tokens, delim)
        if fast is not None:
            F, str_cols, block, finfo = fast
            _merge_info(info, finfo)
            if str_cols:
                F2, pr, binfo = _block_numbers(block, na_tokens, semicolon)
                F[:, str_cols] = F2
                for k, d in pr.items():
                    probs[str_cols[k]] = d
                _merge_info(info, binfo, str_cols)
            at = F.shape[0]
            _say("read", step="values", frac=0.9)
        else:
            Fs, at = [], 0
            for ch in pd.read_csv(io.StringIO(text), chunksize=chunk, **read):
                A = ch.to_numpy(dtype=object)
                F, pr, binfo = _block_numbers(A, na_tokens, semicolon)
                _merge_info(info, binfo)
                for j, d in pr.items():
                    probs.setdefault(j, {}).update({at + r: v for r, v in d.items()})
                Fs.append(F)
                at += len(A)
                _say("read", step="values", frac=min(0.9, at / n_rec))
            F = np.vstack(Fs)
            del Fs
        has_text = np.zeros(at, dtype=bool)
        for d in probs.values():
            has_text[list(d.keys())] = True
        blank = np.flatnonzero(np.isnan(F).all(axis=1) & ~has_text).tolist()
        cols = list(range(width))
        keep_rows = np.setdiff1d(np.arange(at), np.array(blank, dtype=int))
        if blank:
            report.append({"code": "empty_rows", "message": f"{len(blank)} empty row(s) were skipped."})
        kinds, flags = {}, {}
        for j in cols:
            if j in probs:
                kind, fixed, fl = _resolve_column(probs[j], delim, info.get(j, {}))
                if kind == "num":
                    for r, x in fixed.items():
                        F[r, j] = x
                kinds[j], flags[j] = kind, fl
            else:
                kinds[j], flags[j] = "num", {"decimal_comma": bool(info.get(j, {}).get("dc"))}
        F = F[keep_rows]
        few = [j for j in cols if kinds[j] == "num" and len(np.unique(F[:, j][np.isfinite(F[:, j])])) <= 50]
        need = [j for j in cols if kinds[j] == "text"] + few
        strings = {}
        if need:
            sub = pd.read_csv(io.StringIO(text), usecols=need, **read)
            for j in need:
                s = sub[j].astype(str).str.strip().str.strip("﻿​").to_numpy()[keep_rows]
                na_set = _TEXT_NA if kinds[j] == "text" else na_tokens
                strings[j] = [None if v in na_set else v for v in s.tolist()]
        n = len(keep_rows)
        drop = [j for j in cols if j > 0 and not header[j] and kinds[j] == "num" and np.isnan(F[:, j]).all()]
        if drop:
            report.append({"code": "empty_columns", "message": f"{len(drop)} empty column(s) without a name were ignored."})
        cols = [j for j in cols if j not in drop]
        names = _unique_names([header[j] for j in cols], report)
        series = []
        for nm, j in zip(names, cols):
            fl = dict(flags[j], **{"na": info.get(j, {}).get("na", {}), "minus": info.get(j, {}).get("minus", 0)})
            if kinds[j] == "num":
                series.append((nm, "num", F[:, j], fl, strings.get(j)))
            else:
                series.append((nm, "text", strings[j], fl, None))
    else:
        samples = header[1:]
        series, n_blank, feat_names = [], 0, []
        for ch in pd.read_csv(io.StringIO(text), chunksize=chunk, **read):
            A = ch.to_numpy(dtype=object)
            fn = [_clean_cell(v) or "" for v in A[:, 0].tolist()]
            V = A[:, 1:]
            empty = (V == "").all(axis=1) & np.array([not f for f in fn])
            n_blank += int(empty.sum())
            V, fn = V[~empty], [f for f, e in zip(fn, empty) if not e]
            F, pr, binfo = _block_numbers(V.T, na_tokens, semicolon)
            for j, f in enumerate(fn):
                feat_names.append(f)
                fi = binfo.get(j, {})
                if j in pr:
                    kind, fixed, fl = _resolve_column(pr[j], delim, fi)
                else:
                    kind, fixed, fl = "num", {}, {"decimal_comma": bool(fi.get("dc"))}
                fl = dict(fl, na=fi.get("na", {}), minus=fi.get("minus", 0))
                s = [_clean_cell(v) for v in V[j].tolist()]
                if kind == "num":
                    x = F[:, j].copy()
                    for r, v in fixed.items():
                        x[r] = v
                    strs = [None if (v is None or v in na_tokens) else v for v in s] if len(np.unique(x[np.isfinite(x)])) <= 50 else None
                    series.append([None, "num", x, fl, strs])
                else:
                    series.append([None, "text", [None if (v is None or v in _TEXT_NA) else v for v in s], fl, None])
            _say("read", step="values", frac=min(0.95, len(feat_names) / n_rec))
        if n_blank:
            report.append({"code": "empty_rows", "message": f"{n_blank} empty row(s) were skipped."})
        report.append({"code": "transposed", "message": "Features were in rows and samples in columns, so the table was turned around (samples in rows)."})
        names = _unique_names(["Sample_ID"] + feat_names, report)
        sid = [s if s else None for s in samples]
        series = [(names[0], "text", sid, {}, None)] + [(nm, k, v, fl, st) for nm, (_, k, v, fl, st) in zip(names[1:], series)]
        n = len(samples)
    num_cols, text_cols, mixed, ambiguous, inf_cols, merged, dc_cols = [], {}, [], [], [], [], []
    num_marks, text_marks, minus_n, case_cols = {}, {}, 0, []
    for nm, kind, v, fl, st in series:
        minus_n += fl.get("minus", 0) if kind == "num" else 0
        if kind == "num":
            for tok, c in fl.get("na", {}).items():
                num_marks[tok] = num_marks.get(tok, 0) + c
            v = np.asarray(v, dtype=float)
            if not np.isfinite(v[~np.isnan(v)]).all():
                inf_cols.append(nm)
                v = np.where(np.isfinite(v), v, np.nan)
            if fl.get("decimal_comma"):
                dc_cols.append(nm)
            if st is not None:
                pv = [x for x in st if x is not None]
                if any(_LEADING0.match(x) for x in pv) and len(set(pv)) > len(np.unique(v[np.isfinite(v)])):
                    merged.append(nm)
            num_cols.append((nm, v))
        else:
            text_cols[nm] = v
            marked = {tok: c for tok, c in fl.get("na", {}).items() if tok in _TEXT_NA}
            if marked:
                text_marks[nm] = marked
            present = [x for x in v if x is not None]
            lv = set(present)
            if 1 < len(lv) <= 50:
                groups = {}
                for x in lv:
                    groups.setdefault(" ".join(x.split()).casefold(), []).append(x)
                clash = [sorted(g) for g in groups.values() if len(g) > 1]
                if clash:
                    case_cols.append((nm, clash))
            if fl.get("ambiguous"):
                ambiguous.append(nm)
            elif present:
                nums = sum(_is_number(x, delim) for x in present)
                if nums:
                    texts = sorted({x for x in present if not _is_number(x, delim)})
                    mixed.append({"column": nm, "numbers": nums, "texts": texts})
    n_num_missing = sum(int(np.isnan(v).sum()) for _, v in num_cols)
    if n_num_missing:
        marks = sorted(num_marks, key=lambda k: -num_marks[k])
        report.append({"code": "na_tokens", "message": f"{n_num_missing} missing value(s)"
                       + (" (empty, or marked " + ", ".join(f"“{k}”" for k in marks) + ")" if marks else " (empty)") + ".",
                       "tokens": marks, "nMissing": n_num_missing})
    if text_marks:
        report.append({"code": "text_na", "message": "In text columns, these entries were read as missing values: "
                       + "; ".join(f"{c}: " + ", ".join(f"“{t}” ×{k}" for t, k in d.items()) for c, d in list(text_marks.items())[:6])
                       + ". If one of these is a real value (a class called “NA”), rename it in the file.", "columns": list(text_marks)})
    if dc_cols:
        report.append({"code": "decimal_comma", "message": f"Decimal commas were read as decimal points in {len(dc_cols)} column(s) (e.g. 1,5 = 1.5).", "columns": dc_cols})
    if minus_n:
        report.append({"code": "unicode_minus", "message": f"{minus_n} value(s) written with a typographic minus (−) were read as negative numbers."})
    if ambiguous:
        report.append({"code": "ambiguous_comma", "message": "Values such as 1,234 or 1.234 can mean one thousand two hundred thirty-four or 1.234, so these columns were kept as text (not used as predictors): "
                       + ", ".join(ambiguous[:8]) + ". Remove the thousands separators, or write decimals with more or fewer than three digits.", "columns": ambiguous})
    if mixed:
        def _one(m):
            """Describe one mixed column: its number count and its text values."""
            t = m["texts"]
            what = ("text: " + ", ".join(f"\u201c{x}\u201d" for x in t)) if len(t) < 5 else f"{len(t)} different texts"
            return f"{m['column']} ({m['numbers']} number(s); {what})"
        report.append({"code": "non_numeric", "message": "These columns contain both numbers and text, so they were kept as text (not used as predictors): "
                       + "; ".join(_one(m) for m in mixed[:8]) + (f"; and {len(mixed) - 8} more" if len(mixed) > 8 else "") + ".",
                       "columns": [m["column"] for m in mixed]})
    if case_cols:
        report.append({"code": "case_variants", "message": "These columns have values that differ only in upper/lower case or spacing, and they count as different groups: "
                       + "; ".join(f"{c}: " + ", ".join(" / ".join(f"\u201c{x}\u201d" for x in g) for g in cl[:3]) for c, cl in case_cols[:6])
                       + ". If they are the same group, write them the same way in the file.", "columns": [c for c, _ in case_cols]})
    if inf_cols:
        report.append({"code": "infinite", "message": "Infinite values were read as missing in: " + ", ".join(inf_cols[:8]) + ".", "columns": inf_cols})
    if merged:
        report.append({"code": "merged_values", "message": "In these columns, different texts are the same number (e.g. “01” and “1”) and were merged: "
                       + ", ".join(merged[:8]) + ".", "columns": merged})
    _OUT_BIN = np.ascontiguousarray(np.concatenate([a for _, a in num_cols]) if num_cols else np.zeros(0))
    _say("read", step="values", frac=1)
    return {"columns": [s[0] for s in series], "nRows": int(n), "delimiter": delim, "numeric": [nm for nm, _ in num_cols],
            "text": text_cols, "report": report, "__bin": True}

# ---- Quality-control summaries ----
def _qc_matrix(buf, n, p):
    """Numeric data matrix (n by p) from a float64 buffer; zeros when no buffer is given."""
    if buf is None:
        return np.zeros((n, p))
    if hasattr(buf, "to_py"):
        buf = buf.to_py()
    return np.asarray(np.frombuffer(buf, dtype=float), dtype=float).reshape(n, p)

def _qc_distributions(X):
    """Per-sample value distributions: Gaussian KDE (statsmodels, Silverman bandwidth) on a shared grid and box-plot statistics with up to eight outliers. Returns (grid, densities, boxes)."""
    from statsmodels.nonparametric.kde import KDEUnivariate
    n = X.shape[0]
    fin = X[np.isfinite(X)]
    lo, hi = np.percentile(fin, [0.5, 99.5])
    grid = np.linspace(lo, hi, 61)
    density, box = [], []
    for i in range(n):
        v = X[i][np.isfinite(X[i])]
        if v.size:
            d = None
            if v.size > 1 and np.ptp(v) > 0:
                k = KDEUnivariate(v)
                k.fit(kernel="gau", bw="silverman", fft=True)
                d = np.interp(grid, k.support, k.density, left=0.0, right=0.0)
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            iqr = q3 - q1
            inside = v[(v >= q1 - 1.5 * iqr) & (v <= q3 + 1.5 * iqr)]
            out = np.sort(v[(v < q1 - 1.5 * iqr) | (v > q3 + 1.5 * iqr)])
            step = max(1, int(math.ceil(out.size / 8)))
            density.append(None if d is None else d)
            box.append({"i": i, "min": inside.min(), "q1": q1, "med": med, "q3": q3, "max": inside.max(),
                        "outliers": out[::step][:8]})
        else:
            density.append(None)
            box.append(None)
        if i % 25 == 24:
            _say("qc", step="dist", frac=(i + 1) / n)
    return grid, density, box

def _qc_pca(X):
    """First two principal components of samples after median imputation and z-scoring."""
    from scipy.linalg import eigh
    n = X.shape[0]
    _say("qc", step="pca", frac=0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        med = np.nanmedian(X, axis=0)
    med[~np.isfinite(med)] = 0.0
    Z = np.where(np.isfinite(X), X, med)
    Z -= Z.mean(axis=0)
    sd = Z.std(axis=0, ddof=1)
    sd[~(sd > 0)] = 1.0
    Z /= sd
    _say("qc", step="pca", frac=0.4)
    G = Z @ Z.T
    _say("qc", step="pcs", frac=0.0)
    w, V = eigh(G, subset_by_index=[n - 2, n - 1])
    w, V = w[::-1], V[:, ::-1]
    w = np.maximum(w, 0.0)
    L = Z.T @ V
    sign = np.sign(L[np.argmax(np.abs(L), axis=0), [0, 1]])
    sign[sign == 0] = 1.0
    scores = V * np.sqrt(w) * sign
    tr = float(np.trace(G)) or 1.0
    return scores, w / tr

def _qc_survival(pl):
    """Kaplan-Meier curve with log-log 95% CI (statsmodels SurvfuncRight), median survival, reverse-KM median follow-up and number-at-risk tables."""
    from statsmodels.duration.survfunc import SurvfuncRight
    from scipy.stats import norm
    t = np.asarray(pl["time"], dtype=float)
    e = np.asarray(pl["event"], dtype=int)
    z = float(norm.ppf(0.975))
    points = [{"t": 0.0, "s": 1.0, "lo": 1.0, "hi": 1.0}]
    median = None
    if e.sum() > 0:
        sf = SurvfuncRight(t, e)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for tt, s, se in zip(sf.surv_times, sf.surv_prob, sf.surv_prob_se):
                lo = hi = s
                if 0 < s < 1 and np.isfinite(se) and se > 0:
                    c = z * (se / s) / abs(math.log(s))
                    lo, hi = s ** math.exp(c), s ** math.exp(-c)
                points.append({"t": tt, "s": s, "lo": lo, "hi": hi})
        below = [p["t"] for p in points if p["s"] <= 0.5 + 1e-12]
        median = below[0] if below else None
    followup = None
    if (1 - e).sum() > 0:
        rf = SurvfuncRight(t, 1 - e)
        rb = rf.surv_times[rf.surv_prob <= 0.5 + 1e-12]
        followup = float(rb[0]) if rb.size else None
    et = t[e == 1]
    at = lambda tp: {"t": tp, "atRisk": int((t >= tp).sum()), "events": int(((e == 1) & (t <= tp)).sum()),
                     "censored": int(((e == 0) & (t <= tp)).sum())}
    return {
        "km": points, "median": median, "medianFollowup": followup,
        "medianEvent": float(np.median(et)) if et.size else None,
        "riskTable": [at(float(x)) for x in pl.get("riskTimes", [])],
        "riskCurve": [at(float(x)) for x in pl.get("curveTimes", [])],
    }

def _qc_summary(pl, buf=None):
    """QC summary of the data matrix (distributions, PCA) and, if requested, of the survival outcome."""
    out = {}
    n, p = int(pl.get("n", 0)), int(pl.get("p", 0))
    if n >= 3 and p >= 1:
        X = _qc_matrix(buf, n, p)
        grid, density, box = _qc_distributions(X)
        scores, var = _qc_pca(X)
        out.update({"grid": grid, "density": density, "box": box,
                    "pca": {"x": scores[:, 0], "y": scores[:, 1], "varPC1": float(var[0] * 100), "varPC2": float(var[1] * 100)}})
    if pl.get("survival"):
        out["survival"] = _qc_survival(pl["survival"])
    return out

# ---- Seed summaries and set comparison ----
def _seed_stats(vals):
    """Mean, SD (ddof=1), count and min/quartiles/max of a metric across seeds, as pandas describe."""
    a = np.asarray([np.nan if v is None else v for v in vals], dtype=float)
    f = a[np.isfinite(a)]
    out = {"mean": float(f.mean()) if f.size else None,
           "sd": float(f.std(ddof=1)) if f.size > 1 else None, "n": int(f.size)}
    if f.size:
        q1, med, q3 = np.percentile(f, [25, 50, 75])
        out.update(min=float(f.min()), q1=float(q1), median=float(med), q3=float(q3), max=float(f.max()))
    return out

def _representative(series):
    """Index of the seed closest to the mean over all series (smallest summed squared z-score)."""
    k = max((len(s) for s in series), default=0)
    if k <= 1:
        return 0
    z2 = np.zeros(k)
    for s in series:
        a = np.asarray([np.nan if v is None else v for v in s], dtype=float)
        a = np.concatenate([a, np.repeat(a[-1:], k - a.size)])
        f = a[np.isfinite(a)]
        if not f.size:
            continue
        mu = f.mean()
        sd = f.std(ddof=1) if f.size > 1 else 0.0
        z = (a - mu) / (sd if sd > 0 else 1e-9)
        z2 += np.where(np.isfinite(z), z ** 2, np.inf)
    return int(np.argmin(np.round(z2, 9)))

def _class_metrics(C, aucs=None, auprcs=None):
    """Per-class one-vs-rest metrics from a confusion matrix with Wilson 95% CIs, plus macro and prevalence-weighted averages, overall accuracy and MCC."""
    from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, precision_score, recall_score
    from statsmodels.stats.proportion import proportion_confint
    C = np.asarray(C, dtype=int)
    K = C.shape[0]
    yt = np.repeat(np.repeat(np.arange(K), K), C.ravel())
    yp = np.repeat(np.tile(np.arange(K), K), C.ravel())
    if not yt.size:
        return None
    per = []
    for k in range(K):
        t, q = (yt == k).astype(int), (yp == k).astype(int)
        sen = recall_score(t, q, zero_division=0)
        spe = recall_score(t, q, pos_label=0, zero_division=0)
        per.append({
            "support": int(t.sum()), "prevalence": float(t.mean()),
            "sensitivity": float(sen), "specificity": float(spe),
            "ppv": float(precision_score(t, q)) if q.sum() else None,
            "npv": float(precision_score(t, q, pos_label=0)) if (q == 0).sum() else None,
            "f1": float(f1_score(t, q, zero_division=0)), "mcc": float(matthews_corrcoef(t, q)),
            "lrPos": float(sen / (1 - spe)) if spe < 1 else None, "lrNeg": float((1 - sen) / spe) if spe > 0 else None,
            "nSens": int(t.sum()), "nSpec": int((t == 0).sum()), "nPpv": int(q.sum()), "nNpv": int((q == 0).sum()),
        })
        c = per[-1]
        hits = {"sensitivity": int(((t == 1) & (q == 1)).sum()), "specificity": int(((t == 0) & (q == 0)).sum()),
                "ppv": int(((t == 1) & (q == 1)).sum()), "npv": int(((t == 0) & (q == 0)).sum())}
        nobs = {"sensitivity": c["nSens"], "specificity": c["nSpec"], "ppv": c["nPpv"], "npv": c["nNpv"]}
        c["ci"] = {m: ([float(v) for v in proportion_confint(hits[m], nobs[m], alpha=0.05, method="wilson")] if nobs[m] else None) for m in hits}
        c["auc"] = (aucs or [None] * K)[k]
        c["auprc"] = (auprcs or [None] * K)[k]
    keys = ["auc", "auprc", "sensitivity", "specificity", "ppv", "npv", "f1"]
    w = np.array([c["prevalence"] for c in per])
    avg = lambda k, wt: (None if any(c[k] is None for c in per) else float(np.average([c[k] for c in per], weights=wt)))
    return {"perClass": per, "mcc": float(matthews_corrcoef(yt, yp)), "acc": float(accuracy_score(yt, yp)),
            "macroPpv": avg("ppv", None), "macroNpv": avg("npv", None),
            "macro": {k: avg(k, None) for k in keys}, "weighted": {k: avg(k, w) for k in keys}}

def _summarize_runs(pl):
    """Summarize multi-seed runs per bucket: seed statistics, representative seed and per-class metrics; for buckets A and B also paired mean differences and medians per model."""
    primary = pl["primary"]
    out = {"buckets": {}}
    for key, b in pl["buckets"].items():
        stats = {}
        for m in b["models"]:
            names = {k for s in m["seeds"] for k in s}
            stats[m["id"]] = {k: _seed_stats([s.get(k) for s in m["seeds"]]) for k in sorted(names)}
        out["buckets"][key] = {"stats": stats, "rep": _representative([[s.get(primary) for s in m["seeds"]] for m in b["models"]])}
        if any(m.get("confusion") for m in b["models"]):
            out["buckets"][key]["classMetrics"] = {
                m["id"]: [_class_metrics(C, (m.get("classAuc") or [None] * len(m["confusion"]))[i], (m.get("classAuprc") or [None] * len(m["confusion"]))[i]) if C else None
                          for i, C in enumerate(m.get("confusion") or [])] for m in b["models"]}
    if "A" in pl["buckets"] and "B" in pl["buckets"]:
        A = {m["id"]: [s.get(primary) for s in m["seeds"]] for m in pl["buckets"]["A"]["models"]}
        B = {m["id"]: [s.get(primary) for s in m["seeds"]] for m in pl["buckets"]["B"]["models"]}
        ids = [m["id"] for m in pl["buckets"]["A"]["models"] if m["id"] in B]
        out["combosRep"] = _representative([x for mid in ids for x in (A[mid], B[mid])])
        delta, sets = {}, {}
        for mid in ids:
            a = np.asarray([np.nan if v is None else v for v in A[mid]], dtype=float)
            bb = np.asarray([np.nan if v is None else v for v in B[mid]], dtype=float)
            k = min(a.size, bb.size)
            d = a[:k] - bb[:k]
            d = d[np.isfinite(d)]
            delta[mid] = float(d.mean()) if d.size else None
            sets[mid] = {"medA": float(np.median(a[np.isfinite(a)])) if np.isfinite(a).any() else None,
                         "medB": float(np.median(bb[np.isfinite(bb)])) if np.isfinite(bb).any() else None,
                         "medDelta": float(np.median(d)) if d.size else None}
        out["pairedDelta"] = delta
        out["setMedians"] = sets
    return out

def _wilcoxon(pl):
    """Paired Wilcoxon signed-rank test of A - B (scipy), exact for small samples without ties, otherwise the normal approximation with continuity correction. Returns W+, p and n."""
    A = np.asarray(pl["A"], dtype=float); B = np.asarray(pl["B"], dtype=float)
    n = min(A.size, B.size)
    d = A[:n] - B[:n]
    d = d[np.isfinite(d)]
    nz = d[d != 0]
    if nz.size < 1:
        return {"W": None if n < 2 else 0.0, "p": None if n < 2 else 1.0, "n": int(nz.size)}
    from scipy.stats import rankdata, wilcoxon
    ranks = rankdata(np.abs(nz))
    w_plus = float(ranks[nz > 0].sum())
    exact = nz.size < 50 and np.unique(np.abs(nz)).size == nz.size and nz.size == d.size
    try:
        if exact:
            res = wilcoxon(nz, zero_method="wilcox", alternative="two-sided", method="exact")
        else:
            try:
                res = wilcoxon(nz, zero_method="wilcox", correction=True, alternative="two-sided", method="asymptotic")
            except ValueError:
                res = wilcoxon(nz, zero_method="wilcox", correction=True, alternative="two-sided", method="approx")
        p = float(res.pvalue)
    except Exception:
        p = float("nan")
    return {"W": w_plus, "p": p, "n": int(nz.size), "method": "exact" if exact else "normal approximation"}

# ---- Time-dependent ROC ----
# FPR grid for the time-dependent ROC curves.
_TD_GRID = np.arange(101) / 100

def _td_split_roc(sp, t):
    """IPCW time-dependent ROC curve and AUC at time t for one test split, as scikit-survival's cumulative_dynamic_auc with sklearn roc_curve weights. Returns (TPR on grid, AUC, cases, controls) or None."""
    T, E, R, gt, gs = sp
    G = lambda tt: np.where(np.asarray(tt) > gt[-1], 0.0 if gs[-1] <= 0 else np.nan,
                            np.clip(_step_eval(gt, gs, np.asarray(tt, float), 1.0), 0.0, 1.0)) if gt.size \
        else np.ones_like(np.asarray(tt, float))
    if not _ipcw_ok(T, t, G):
        return None
    case = (T <= t) & (E == 1); ctrl = T > t
    if not case.any() or not ctrl.any():
        return None
    rc, w = R[case], 1.0 / G(T[case])
    rn = np.sort(R[ctrl]); W, m = w.sum(), rn.size
    lo = np.searchsorted(rn, rc, "left"); hi = np.searchsorted(rn, rc, "right")
    auc = float((w * (lo + 0.5 * (hi - lo))).sum() / (W * m))
    thr = np.unique(np.concatenate([rc, rn]))[::-1]
    o = np.argsort(-rc, kind="mergesort")
    cw = np.concatenate([[0.0], np.cumsum(w[o])])
    tp = cw[np.searchsorted(-rc[o], -thr, "right")] / W
    fp = (m - np.searchsorted(rn, thr, "left")) / m
    fpr = np.concatenate([[0.0], fp, [1.0]]); tpr = np.concatenate([[0.0], tp, [1.0]])
    ux, first = np.unique(fpr, return_index=True)
    top = tpr[::-1][np.unique(fpr[::-1], return_index=True)[1]]
    bot = tpr[first]
    j = np.clip(np.searchsorted(ux, _TD_GRID, side="right") - 1, 0, ux.size - 2)
    f = (_TD_GRID - ux[j]) / (ux[j + 1] - ux[j])
    y = np.where(_TD_GRID == ux[j], top[j],
                 np.where(_TD_GRID == ux[j + 1], top[j + 1], top[j] + f * (bot[j + 1] - top[j])))
    return y, auc, int(case.sum()), int(ctrl.sum())

def _td_roc_at(splits, t):
    """Mean and SD of time-dependent ROC curves and AUC across splits at time t; None if no split is usable."""
    per = [r for r in (_td_split_roc(sp, t) for sp in splits) if r is not None]
    if not per:
        return None
    Y = np.array([r[0] for r in per]); a = np.array([r[1] for r in per])
    many = len(per) > 1
    sdY = Y.std(axis=0, ddof=1) if many else np.full(_TD_GRID.size, np.nan)
    return {"roc": [[float(x), float(m), (float(s) if many else None)] for x, m, s in zip(_TD_GRID, Y.mean(0), sdY)],
            "auc": float(a.mean()), "aucSd": float(a.std(ddof=1)) if many else None,
            "nCases": int(round(np.mean([r[2] for r in per]))), "nCtrl": int(round(np.mean([r[3] for r in per]))),
            "nSplits": len(per)}

def _td_roc(pl):
    """Time-dependent ROC for each group of splits at the requested times, or at default 1, 3 and 5 years (or fractions of follow-up) when no times are given."""
    def arr(sp):
        """Convert one split's lists (times, events, risks, censoring steps) to arrays."""
        return tuple(np.asarray(sp.get(k) or [], float) for k in ("t", "e", "r", "gt", "gs"))
    groups = [[arr(sp) for sp in g or []] for g in pl.get("groups") or []]
    out = {}
    times = pl.get("times")
    if times is None:
        k = float(pl.get("per_year") or 365.25)
        ok = lambda y: any(_td_roc_at(g, y * k) is not None for g in groups)
        yrs = [y for y in (1, 3, 5) if ok(y)]
        if not yrs:
            max_t = max([float(sp[0].max()) for g in groups for sp in g if sp[0].size] or [0.0])
            yrs = [y for y in (round(f * max_t / k, 2) for f in (0.25, 0.5, 0.75)) if y > 0 and ok(y)]
        out["defaults"] = yrs
        times = [y * k for y in yrs]
    out["results"] = [[_td_roc_at(g, float(t)) for t in times] for g in groups]
    return out

# ---- Version information ----
def _versions(_pl=None):
    """Python, Pyodide, pipeline and library versions (libraries that are not loaded are left out)."""
    import sys
    out = {"python": sys.version.split()[0], "pipeline": PIPELINE_VERSION}
    from importlib import metadata
    dist = {"sklearn": "scikit-learn"}
    for mod in ("pyodide", "numpy", "scipy", "sklearn", "pandas", "statsmodels", "xgboost", "lightgbm", "optuna", "lime"):
        try:
            m = __import__(mod)
        except Exception:
            continue
        v = getattr(m, "__version__", None)
        if not v:
            try:
                v = metadata.version(dist.get(mod, mod))
            except Exception:
                v = "?"
        out[mod] = v
    return out

# ---- Optimal subset search (NSGA2-CHS) ----
# NSGA2-CHS (Cattelani and Fortino, Bioinformatics 2022, doi:10.1093/bioinformatics/btac463) searches gene
# panels on two objectives: the panel's score Q and leanness L = 1 / (|S| + 1). Q is the task's main metric
# in the app (AUC, macro AUC or Harrell's C-index), estimated by the same inner cross-validation as the
# app's tuning, inside the training part of the app's own outer splits.

SUBSET_VERSION = "1.2.0"

def _subset_data(pl):
    """Candidate-gene matrix and outcome of a subset search, with the same samples, order and global missing-value handling as the analysis run: (X, genes, cont mask, target dict, na action)."""
    feats, cont = _common(pl)
    task = pl["task"]
    if len(set(feats)) != len(feats):
        raise ValueError("The candidate genes contain duplicate names.")
    if task == "survival":
        tcol, ecol, ev_val = pl["time_col"], pl["event_col"], str(pl.get("event_value", "1"))
        idx = [i for i, r in enumerate(pl["data"]) if r.get(ecol) is not None and _time_ok(r.get(tcol))]
        recs = [pl["data"][i] for i in idx]
        tgt = {"time": np.array([float(r[tcol]) for r in recs]),
               "event": np.array([1 if str(r[ecol]) == ev_val or _num_eq(r[ecol], ev_val) else 0 for r in recs])}
    else:
        classes = [str(c) for c in (pl["classes"] if task == "multiclass" else pl["classname"])]
        lab = pl["label_col"]
        idx = [i for i, r in enumerate(pl["data"]) if str(r.get(lab)) in classes]
        recs = [pl["data"][i] for i in idx]
        y = np.array([classes.index(str(r.get(lab))) for r in recs])
        tgt = {"y": (1 - y) if task == "binary" else y, "classes": classes}
    X = _feature_matrix(pl, np.asarray(idx, dtype=int), recs, feats)
    na = pl.get("na_action", "impute_knn")
    rows, cols = _global_na(X, feats, na)
    X = X[rows][:, cols]
    tgt = {k: (v[rows] if isinstance(v, np.ndarray) else v) for k, v in tgt.items()}
    feats = [f for f, k in zip(feats, cols) if k]
    _check_nan_support(X, pl["model"], na)
    return X, feats, np.array([f in cont for f in feats]), tgt, na

def _subset_strata(task, tgt):
    return tgt["event"] if task == "survival" else tgt["y"]

def _subset_prep(Xa, Xb, cont, na, scale):
    """Impute (fitted on Xa) and z-score continuous columns with Xa's mean and SD, keeping every column."""
    prep = FoldPrep(cont, na, scale=False).fit(Xa)
    A, B = prep._impute(Xa), prep._impute(Xb)
    if scale and cont.any():
        mu = A[:, cont].mean(axis=0)
        sd = A[:, cont].std(axis=0, ddof=1) if A.shape[0] > 1 else np.ones(cont.sum())
        sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
        A, B = A.copy(), B.copy()
        A[:, cont] = (A[:, cont] - mu) / sd
        B[:, cont] = (B[:, cont] - mu) / sd
    return A, B

def _subset_score(task, tgt, s, K):
    """The task's main metric: AUC (binary), macro one-vs-rest AUC (multiclass), Harrell's C-index (survival)."""
    if task == "survival":
        return _cindex(tgt["time"], tgt["event"], s)
    if task == "binary":
        return _auc(tgt["y"] == 1, s)
    return _macro_auc(np.eye(K)[tgt["y"]], s)

class _SubsetModel:
    """A fresh model on a gene panel, with one configuration for the whole search."""

    def __init__(self, task, model, params, seed, K):
        self.task, self.model, self.params, self.seed, self.K = task, model, dict(params or {}), seed, K

    def _cfg(self, p, n):
        _, fixed = _split_space(self.model, "surv" if self.task == "survival" else "clf", {"params": []}, p, n)
        if self.model == "LOGIT" and not self.params:
            return {"_glm": True}
        return {**fixed, **self.params}

    def fit(self, X, tgt):
        P = self._cfg(X.shape[1], X.shape[0])
        if self.task == "survival":
            if tgt["event"].sum() < 2:
                raise ValueError("fewer than 2 events")
            self.m = _Surv(self.model, P, self.seed).fit(X, tgt["time"], tgt["event"])
            return self
        if len(np.unique(tgt["y"])) < 2:
            raise ValueError("one class only")
        if self.model == "SVM":
            from sklearn.svm import SVC
            self.m = SVC(kernel="linear", C=float(P["C"]), random_state=self.seed).fit(X, tgt["y"])
        else:
            self.m = _Clf(self.model, P, self.seed, self.K).fit(X, tgt["y"], n_trees=100)
        return self

    def scores(self, X):
        """Risk scores (survival), the positive class's score (binary) or class scores (multiclass)."""
        if self.task == "survival":
            return self.m.risk(X)
        if self.model == "SVM":
            d = np.asarray(self.m.decision_function(X), float)
            if self.K == 2:
                return d
            full = np.full((X.shape[0], self.K), -np.inf)
            full[:, self.m.classes_.astype(int)] = d if d.ndim == 2 else d[:, None]
            return full
        P = self.m.proba(X)
        return P[:, 1] if self.K == 2 else P

class _SubsetFitness:
    """Q(S): the task's main metric by the app's inner cross-validation on the training samples (stratified k-fold, mean of the fold scores with failed folds left out; LOOCV scores the pooled predictions), on the same folds for every panel, with one preprocessing per fold and a cache of scored panels. A panel with no usable fold is infeasible (Q = None)."""

    def __init__(self, task, X, tgt, cont, na, model, params, k_inner, seed, K):
        self.task, self.K = task, K
        self.make = lambda: _SubsetModel(task, model, params, seed, K)
        scale = model not in ("RF", "XGB", "LGBM", "CATB", "RSF")
        splits, self.loo = _inner_splits(_subset_strata(task, tgt), k_inner, seed)
        self.n = len(_subset_strata(task, tgt))
        self.tgt = tgt
        self.folds = []
        for a, b in splits:
            A, B = _subset_prep(X[a], X[b], cont, na, scale)
            sub = lambda idx: {k: v[idx] for k, v in tgt.items() if isinstance(v, np.ndarray)}
            self.folds.append((A, B, sub(a), sub(b), b))
        self.cache, self.fits, self.failed, self.reasons = {}, 0, 0, {}
        self.vals = {}

    def __call__(self, mask):
        key = mask.tobytes()
        if key in self.cache:
            return self.cache[key]
        cols = np.where(mask)[0]
        vals, pooled, why = [], {}, None
        for A, B, ta, tb, b in self.folds:
            self.fits += 1
            try:
                s = self.make().fit(A[:, cols], ta).scores(B[:, cols])
                if self.loo:
                    pooled[int(b[0])] = s[0]
                else:
                    vals.append(_subset_score(self.task, tb, s, self.K))
            except Exception as e:
                why = str(e)[:120]
                if not self.loo:
                    vals.append(float("nan"))
        if self.loo:
            ok = np.array(sorted(pooled))
            q = _subset_score(self.task, {k: v[ok] for k, v in self.tgt.items() if isinstance(v, np.ndarray)},
                              np.array([pooled[i] for i in ok]), self.K) if ok.size else float("nan")
        else:
            q = _nanmean(vals)
            self.vals[key] = [float(v) for v in vals]
        if q is None or not math.isfinite(q):
            q = None
            self.failed += 1
            why = why or "the metric is undefined in every fold"
            self.reasons[why] = self.reasons.get(why, 0) + 1
        self.cache[key] = q
        return q

# Fixed penalty of the L1 Cox model behind the survival sampling weights, as a fraction of lambda_max.
PANEL_COX_L1_FRAC = 0.1

def _l1_weights(task, X, tgt, cont, na, kmax, K):
    """Sampling weights q_j from |L1 coefficients| fitted once on the (imputed, standardized) samples, as the LASSO feature importance of Cattelani and Fortino (2022) and their code (BIODAI/MOO): L1 logistic regression with C = 1 (liblinear; for several classes the |coefficients| are summed over the classes), or for survival an L1 Cox model with one fixed penalty (PANEL_COX_L1_FRAC x lambda_max). Uniform when every coefficient is zero or the fit fails. Returns (q, how). kmax is unused (kept for callers)."""
    p = X.shape[1]
    A, _ = _subset_prep(X, X[:1], cont, na, True)
    best = None
    try:
        if task == "survival":
            lmax = _cox_lambda_max(A, tgt["time"], tgt["event"], 1.0)
            w = np.abs(_cox_enet(A, tgt["time"], tgt["event"], PANEL_COX_L1_FRAC * lmax, 1.0))
            best = (w, f"L1 Cox, penalty {PANEL_COX_L1_FRAC:g} x lambda_max")
        else:
            import sklearn
            from sklearn.linear_model import LogisticRegression
            new = tuple(int(x) for x in sklearn.__version__.split(".")[:2]) >= (1, 8)
            make = lambda: LogisticRegression(**({"l1_ratio": 1.0} if new else {"penalty": "l1"}), C=1.0, solver="liblinear", max_iter=1000, random_state=0)
            y = tgt["y"]
            classes = np.unique(y)
            if classes.size <= 2:
                coef = make().fit(A, y).coef_
            else:
                coef = np.vstack([make().fit(A, (y == c).astype(int)).coef_ for c in classes])
            w = np.abs(np.asarray(coef, float)).sum(axis=0)
            best = (w, "L1 logistic regression, C = 1")
    except Exception:
        best = None
    if best is None or not np.isfinite(best[0]).all() or best[0].sum() <= 0:
        return np.full(p, 1.0 / p), "uniform (the L1 model selected no gene)"
    return best[0] / best[0].sum(), best[1]

def _sample_panel(rng, q, kmax):
    """A new chromosome: a size drawn uniformly from 1..kmax, genes drawn without replacement with probabilities q (genes with q = 0 only when the others run out)."""
    p = q.size
    s = int(rng.integers(1, kmax + 1))
    z = np.zeros(p, dtype=bool)
    nz = np.where(q > 0)[0]
    take = min(s, nz.size)
    if take:
        z[rng.choice(nz, size=take, replace=False, p=q[nz] / q[nz].sum())] = True
    if s > take:
        rest = np.where(~z)[0]
        z[rng.choice(rest, size=s - take, replace=False)] = True
    return z

def _symm_mutation(rng, z, f):
    """Symmetric mutation: each selected gene is removed with min(1, f / 2k), each unselected one added with min(1, f / 2(p - k)); at k = 0 or k = p only the possible direction applies, with f / 2p."""
    p, k = z.size, int(z.sum())
    pr = min(1.0, f / (2.0 * k)) if k > 0 else 0.0
    pa = min(1.0, f / (2.0 * (p - k))) if k < p else 0.0
    if k == 0:
        pa = min(1.0, f / (2.0 * p))
    if k == p:
        pr = min(1.0, f / (2.0 * p))
    u = rng.random(p)
    return np.where(z, ~(u < pr), u < pa)

def _repair(rng, z, q, kmax):
    """Keep 1 <= |S| <= kmax: add one gene drawn by q to an empty panel, drop random genes above kmax."""
    z = z.copy()
    k = int(z.sum())
    if k == 0:
        nz = np.where(q > 0)[0]
        z[rng.choice(nz, p=q[nz] / q[nz].sum()) if nz.size else rng.integers(z.size)] = True
    elif k > kmax:
        on = np.where(z)[0]
        z[rng.choice(on, size=k - kmax, replace=False)] = False
    return z

def _dominates(a, b):
    return a[0] >= b[0] and a[1] >= b[1] and (a[0] > b[0] or a[1] > b[1])

def _fronts(F):
    """Fast non-dominated sorting of objective pairs (maximized); infeasible (None) go to a last front."""
    n = len(F)
    feas = [i for i in range(n) if F[i] is not None]
    S = {i: [] for i in feas}
    cnt = {i: 0 for i in feas}
    for i in feas:
        for j in feas:
            if i != j and _dominates(F[i], F[j]):
                S[i].append(j)
            elif i != j and _dominates(F[j], F[i]):
                cnt[i] += 1
    rank = [None] * n
    cur = [i for i in feas if cnt[i] == 0]
    r = 0
    while cur:
        nxt = []
        for i in cur:
            rank[i] = r
            for j in S[i]:
                cnt[j] -= 1
                if cnt[j] == 0:
                    nxt.append(j)
        cur, r = nxt, r + 1
    for i in range(n):
        if rank[i] is None:
            rank[i] = r
    return rank

def _crowding(F, rank):
    """Crowding distance within each front (boundary solutions get infinity)."""
    n = len(F)
    d = np.zeros(n)
    for r in set(rank):
        idx = [i for i in range(n) if rank[i] == r and F[i] is not None]
        if len(idx) <= 2:
            for i in idx:
                d[i] = np.inf
            continue
        for m in range(2):
            o = sorted(idx, key=lambda i: (F[i][m], i))
            lo, hi = F[o[0]][m], F[o[-1]][m]
            d[o[0]] = d[o[-1]] = np.inf
            if hi > lo:
                for a in range(1, len(o) - 1):
                    d[o[a]] += (F[o[a + 1]][m] - F[o[a - 1]][m]) / (hi - lo)
    return d

def _chs_sort(pop, F):
    """Order of a population: smaller clone index, then lower Pareto rank, then larger crowding distance."""
    seen, ci = {}, []
    for z in pop:
        k = z.tobytes()
        ci.append(seen.get(k, 0))
        seen[k] = seen.get(k, 0) + 1
    rank = _fronts(F)
    crowd = _crowding(F, rank)
    return sorted(range(len(pop)), key=lambda i: (ci[i], rank[i], -crowd[i], i))

def _hypervolume(points):
    """Area dominated by (Q, L) points relative to (0, 0)."""
    hv, best = 0.0, 0.0
    for q, l in sorted(points, key=lambda t: (-t[1], -t[0])):
        if q > best:
            hv += (q - best) * l
            best = q
    return hv

def _nsga2_chs(fit, q, N, G, pc, f, kmax, rng, say, early=None):
    """NSGA2-CHS as in Cattelani and Fortino (2022): returns (hall of fame of (mask, Q) on the Pareto front, trace of front size and hypervolume per generation, generations run)."""
    p = q.size
    obj = lambda z, Q: None if Q is None else (Q, 1.0 / (int(z.sum()) + 1))
    pop = [_sample_panel(rng, q, kmax) for _ in range(N)]
    F = [obj(z, fit(z)) for z in pop]
    hof = {}

    def update(pop, F):
        for z, o in zip(pop, F):
            if o is not None:
                hof.setdefault(z.tobytes(), (z.copy(), o))
        items = list(hof.values())
        keep = [a for a in items if not any(_dominates(b[1], a[1]) for b in items)]
        hof.clear()
        for z, o in keep:
            hof[z.tobytes()] = (z, o)

    update(pop, F)
    trace, best_hv, stale, g_run = [], -1.0, 0, 0
    for g in range(G):
        order = _chs_sort(pop, F)
        pos = np.empty(len(pop), dtype=int)
        pos[order] = np.arange(len(pop))
        par = []
        while len(par) < N and len(pop) < 4:
            a, b = rng.integers(len(pop), size=2)
            par.append(pop[a] if pos[a] <= pos[b] else pop[b])
        while len(par) < N:
            i1, i2 = rng.permutation(len(pop)), rng.permutation(len(pop))
            for j in range(0, len(pop) - 3, 4):
                for a, b in ((i1[j], i1[j + 1]), (i1[j + 2], i1[j + 3]), (i2[j], i2[j + 1]), (i2[j + 2], i2[j + 3])):
                    par.append(pop[a] if pos[a] <= pos[b] else pop[b])
        par = par[:N]
        off = [z.copy() for z in par]
        for i in range(0, N - 1, 2):
            if rng.random() < pc:
                sw = rng.random(p) < 0.5
                a, b = off[i].copy(), off[i + 1].copy()
                off[i] = np.where(sw, b, a)
                off[i + 1] = np.where(sw, a, b)
        off = [_repair(rng, _symm_mutation(rng, z, f), q, kmax) for z in off]
        pop = pop + off
        seen = set()
        for i, z in enumerate(pop):
            k = z.tobytes()
            if k in seen:
                pop[i] = _sample_panel(rng, q, kmax)
            seen.add(k)
        F = [obj(z, fit(z)) for z in pop]
        update(pop, F)
        order = _chs_sort(pop, F)[:N]
        pop, F = [pop[i] for i in order], [F[i] for i in order]
        hv = _hypervolume([o for _, o in hof.values()])
        trace.append({"gen": g + 1, "front": len(hof), "hv": hv, "unique": len(fit.cache)})
        g_run = g + 1
        say(g + 1, len(hof))
        if early:
            if hv > best_hv + 1e-12:
                best_hv, stale = hv, 0
            else:
                stale += 1
                if stale >= int(early):
                    break
    return list(hof.values()), trace, g_run

def _subset_panels(hof, genes):
    """Hall of fame as panels sorted by size, then score."""
    out = [{"genes": [genes[j] for j in np.where(z)[0]], "idx": [int(j) for j in np.where(z)[0]],
            "k": int(z.sum()), "q": float(o[0])} for z, o in hof]
    return sorted(out, key=lambda r: (r["k"], -r["q"], r["genes"]))

def _subset_choose(panels, kmax):
    """Final-panel rule: the highest inner-CV score with at most kmax genes; ties go to the smaller panel."""
    ok = [r for r in panels if r["k"] <= kmax]
    return sorted(ok, key=lambda r: (-round(r["q"], 12), r["k"], r["genes"]))[0] if ok else None

def _subset_search(pl, buf=None):
    """One search of a subset run. With pl["fold"] = i it searches the training part of outer fold i of a stratified k-fold CV (seed pl["seed"]; every sample is tested once) and scores every panel of its front once on the fold's test part; with pl["fold"] = None (the final search) it searches every sample. buf: the candidate genes' values as a float64 matrix (see _with_matrix), when the app sends one."""
    pl = _with_matrix(pl, buf)
    task = pl["task"]
    X, genes, cont, tgt, na = _subset_data(pl)
    n, p = X.shape
    if p < 1:
        raise ValueError("No candidate gene is left.")
    s = pl["search"]
    N, G, pc, f = int(s["N"]), int(s["G"]), float(s["pc"]), float(s["f"])
    kmax = int(max(1, min(int(s["kmax"]), p)))
    k_inner = s.get("k_inner") or 5
    seed = int(pl.get("seed", 1))
    K = len(tgt["classes"]) if task != "survival" else 2
    model, fold = pl["model"], pl.get("fold")
    strata = _subset_strata(task, tgt)
    if fold is None:
        tr, te = np.arange(n), np.array([], dtype=int)
    else:
        parts = _inner_splits(strata, int(s.get("k_outer", 5)), seed)[0]
        if int(fold) >= len(parts):
            raise ValueError(f"The smallest {'event group' if task == 'survival' else 'class'} has too few samples for {int(s.get('k_outer', 5))} outer folds. Choose fewer.")
        tr, te = parts[int(fold)]
    sub = lambda idx: {k: (v[idx] if isinstance(v, np.ndarray) else v) for k, v in tgt.items()}
    ttr, tte = sub(tr), sub(te)
    _SPLIT[:] = [0 if fold is None else int(fold) + 1, int(s.get("k_outer", 5))]
    _say("subset_prep")
    scale = model not in ("RF", "XGB", "LGBM", "CATB", "RSF")
    params = tuned = None
    if s.get("tune"):
        A, _ = _subset_prep(X[tr], X[tr][:1], cont, na, scale)
        if task == "survival":
            _, info = _fit_survival(model, A, ttr["time"], ttr["event"], pl.get("tune_cfg"), k_inner, seed)
        else:
            _, info = _fit_classifier(model, A, ttr["y"], K, pl.get("tune_cfg"), k_inner, seed)
        params = tuned = info["chosen"]
    q, q_how = _l1_weights(task, X[tr], ttr, cont, na, kmax, K)
    fit = _SubsetFitness(task, X[tr], ttr, cont, na, model, params, k_inner, seed, K)
    rng = np.random.default_rng([seed, 0 if fold is None else int(fold) + 1])
    say = lambda g, front: _say("subset", gen=g, gens=G, unique=len(fit.cache), fits=fit.fits, front=front, failed=fit.failed)
    say(0, 0)
    hof, trace, g_run = _nsga2_chs(fit, q, N, G, pc, f, kmax, rng, say, s.get("early_stop"))
    panels = _subset_panels(hof, genes)
    chosen = _subset_choose(panels, kmax)
    out = {"fold": fold, "seed": seed, "n_train": int(tr.size), "n_test": int(te.size), "genes": genes, "kmax": kmax,
           "panels": panels, "selected": chosen, "trace": trace, "generations": g_run, "k_inner": k_inner,
           "unique": len(fit.cache), "fits": fit.fits, "failed": fit.failed, "fail_reasons": fit.reasons,
           "init": q_how, "weights": {genes[j]: float(q[j]) for j in np.argsort(-q)[:50] if q[j] > 0},
           "tuned": tuned, "test_idx": [int(i) for i in te], "version": SUBSET_VERSION}
    if fold is not None and panels:
        _say("subset_test")
        A, B = _subset_prep(X[tr], X[te], cont, na, scale)
        for pn in panels:
            cols = np.array(pn["idx"])
            try:
                v = _subset_score(task, tte, _SubsetModel(task, model, params, seed, K).fit(A[:, cols], ttr).scores(B[:, cols]), K)
                pn["test"] = float(v) if math.isfinite(v) else None
            except Exception:
                pn["test"] = None
        out["test"] = next((pn["test"] for pn in panels if chosen is not None and pn["idx"] == chosen["idx"]), None)
    return out

# ---- Optimal panel search (analysis type): one search on all samples ----
PANEL_VERSION = "1.2.0"

def _knee(panels):
    """Index of the knee of a front sorted by size: size and score are scaled to 0-1 between the smallest and the largest panel, and the knee is the panel farthest above the line joining them (largest score - size); ties go to the smaller panel."""
    if not panels:
        return None
    a, z = panels[0], panels[-1]
    dk, dq = z["k"] - a["k"], z["q"] - a["q"]
    def gap(pn):
        x = (pn["k"] - a["k"]) / dk if dk > 0 else 0.0
        y = (pn["q"] - a["q"]) / dq if dq > 0 else 0.0
        return y - x
    return max(range(len(panels)), key=lambda i: (round(gap(panels[i]), 12), -panels[i]["k"]))

def _panel_search(pl, buf=None):
    """NSGA2-CHS on all samples: every panel is scored by the task's main metric with k-fold CV (stratified, seed pl["seed"]) using the estimator's preset settings. Returns the Pareto front (best panel of each size, with the CV mean and SD over the folds) and the knee as the selected panel. Settings in pl["search"]: N, G, pc, f, kmax (None = every candidate), k_cv (int or "loocv"), early_stop (generations without hypervolume gain, or None), holdout (discovery share 0-1, or None): with a holdout the search runs on the discovery rows and every front panel gets a test score."""
    pl = _with_matrix(pl, buf)
    task = pl["task"]
    Xall, genes, cont, tgtall, na = _subset_data(pl)
    tr, te = _panel_holdout(task, tgtall, pl.get("search", {}).get("holdout"), int(pl.get("seed", 1)))
    X, tgt = Xall[tr], {k: (v[tr] if isinstance(v, np.ndarray) else v) for k, v in tgtall.items()}
    n, p = X.shape
    if p < 1:
        raise ValueError("No candidate feature is left.")
    s = pl.get("search", {})
    N, G, pc, f = int(s.get("N", 32)), int(s.get("G", 20)), float(s.get("pc", 1 / 3)), float(s.get("f", 1))
    kmax = int(max(1, min(int(s["kmax"]), p))) if s.get("kmax") else p
    k_cv = s.get("k_cv", 5)
    seed = int(pl.get("seed", 1))
    K = len(tgt["classes"]) if task != "survival" else 2
    model = pl["model"]
    _SPLIT[:] = [0, 0]
    _say("panel_prep")
    q, q_how = _l1_weights(task, X, tgt, cont, na, kmax, K)
    fit = _SubsetFitness(task, X, tgt, cont, na, model, None, k_cv, seed, K)
    rng = np.random.default_rng([seed, 0])
    say = lambda g, front: _say("panel", gen=g, gens=G, unique=len(fit.cache), fits=fit.fits, front=front)
    say(0, 0)
    hof, trace, g_run = _nsga2_chs(fit, q, N, G, pc, f, kmax, rng, say, s.get("early_stop"))
    panels = _subset_panels(hof, genes)
    for pn in panels:
        z = np.zeros(p, dtype=bool)
        z[pn["idx"]] = True
        v = [x for x in fit.vals.get(z.tobytes(), []) if x is not None and math.isfinite(x)]
        pn["sd"] = float(np.std(v, ddof=1)) if len(v) > 1 else None
        pn["n_folds"] = len(v)
    ki = _knee(panels)
    _panel_test({"tr": tr, "te": te, "Xall": Xall, "tgtall": tgtall, "cont": cont, "na": na, "K": K,
                 "scale": model not in ("RF", "XGB", "LGBM", "CATB", "RSF")}, task, model, seed, panels)
    return {"panels": panels, "knee": panels[ki]["genes"] if ki is not None else [], "knee_k": panels[ki]["k"] if ki is not None else None,
            "knee_test": panels[ki].get("test") if ki is not None else None, "holdout": s.get("holdout") or None,
            "n_disc": int(tr.size), "n_test": int(te.size),
            "genes": genes, "kmax": kmax, "k_cv": k_cv, "seed": seed, "n": int(n), "trace": trace, "generations": g_run,
            "unique": len(fit.cache), "fits": fit.fits, "failed": fit.failed, "fail_reasons": fit.reasons, "init": q_how,
            "version": PANEL_VERSION}

# ---- Optimal panel search, spread over the app's threads ----
# The search runs as steps (_panel_step) on any thread: each step takes the scores of the panels it
# asked for, runs the NSGA2-CHS operators up to the next panels that need scoring and returns its whole
# state as a JSON string. The app scores those panels in parallel (_panel_score, one job per group of
# panel x fold pairs) and calls the next step. The operators and random draws are the same as in
# _nsga2_chs, in the same order, so a seed gives the same panels as the single-thread search.

def _panel_holdout(task, tgt, hold, seed):
    """Discovery and test rows of a panel search: with hold (the discovery share, 0-1) one stratified holdout, the same split as an analysis run with one outer split at that training ratio and seed; without it every row is a discovery row."""
    n = len(_subset_strata(task, tgt))
    if not hold:
        return np.arange(n), np.array([], dtype=int)
    tr = _sliding_partition(_subset_strata(task, tgt), p=float(hold), times=1, seed=seed)[0]
    return tr, np.setdiff1d(np.arange(n), tr)

def _panel_ctx(pl):
    """Data, folds and per-fold preprocessing of a panel search, kept in this worker for its later jobs. X and tgt are the discovery rows (all rows without a held-out set); Xall and tgtall keep every row."""
    def compute():
        Xall, genes, cont, tgtall, na = _subset_data(pl)
        task, model = pl["task"], pl["model"]
        K = len(tgtall["classes"]) if task != "survival" else 2
        scale = model not in ("RF", "XGB", "LGBM", "CATB", "RSF")
        seed = int(pl.get("seed", 1))
        tr, te = _panel_holdout(task, tgtall, pl.get("search", {}).get("holdout"), seed)
        rows = lambda t, idx: {k: (v[idx] if isinstance(v, np.ndarray) else v) for k, v in t.items()}
        X, tgt = Xall[tr], rows(tgtall, tr)
        k_cv = pl.get("search", {}).get("k_cv", 5)
        splits, loo = _inner_splits(_subset_strata(task, tgt), k_cv, seed)
        sub = lambda idx: {k: v[idx] for k, v in tgt.items() if isinstance(v, np.ndarray)}
        folds = [(_subset_prep(X[a], X[b], cont, na, scale), sub(a), sub(b), b) for a, b in splits]
        return {"X": X, "genes": genes, "cont": cont, "tgt": tgt, "na": na, "K": K, "folds": folds, "loo": loo,
                "Xall": Xall, "tgtall": tgtall, "tr": tr, "te": te, "scale": scale}
    key = _data_key({**pl, "panels": None, "pairs": None, "state": None, "scores": None, "why": None})
    return _cached("setup", ("panel", key, pl["model"]), compute)

def _panel_score(pl, buf=None):
    """Scores of panel x fold pairs: pl["panels"] (lists of candidate indices) and pl["pairs"] ([panel, fold]). Returns {"vals": [[panel, fold, score or null]]} (k-fold) or the test prediction (LOOCV), with the reason of any failed fit."""
    pl = _with_matrix(pl, buf)
    c = _panel_ctx(pl)
    task, model, seed, K = pl["task"], pl["model"], int(pl.get("seed", 1)), c["K"]
    out, why = [], {}
    for pi, fi in pl["pairs"]:
        cols = np.asarray(pl["panels"][pi], dtype=int)
        (A, B), ta, tb, b = c["folds"][fi]
        try:
            s = _SubsetModel(task, model, None, seed, K).fit(A[:, cols], ta).scores(B[:, cols])
            v = np.asarray(s, float)[0].tolist() if c["loo"] else _subset_score(task, tb, s, K)
            if not c["loo"] and not (v is not None and math.isfinite(v)):
                v = None
        except Exception as e:
            v = None
            r = str(e)[:120]
            why[r] = why.get(r, 0) + 1
        out.append([pi, fi, v])
    return {"vals": out, "why": why}

def _panel_test(c, task, model, seed, panels):
    """With a held-out set: every panel of the front fitted on all discovery rows (preset settings) and scored once on the test rows, as pn["test"]. Reported only; the test rows never choose a panel."""
    tr, te = c["tr"], c["te"]
    if not te.size:
        return
    _say("panel_test")
    rows = lambda idx: {k: (v[idx] if isinstance(v, np.ndarray) else v) for k, v in c["tgtall"].items()}
    ttr, tte = rows(tr), rows(te)
    A, B = _subset_prep(c["Xall"][tr], c["Xall"][te], c["cont"], c["na"], c["scale"])
    for pn in panels:
        cols = np.asarray(pn["idx"], dtype=int)
        try:
            v = _subset_score(task, tte, _SubsetModel(task, model, None, seed, c["K"]).fit(A[:, cols], ttr).scores(B[:, cols]), c["K"])
            pn["test"] = float(v) if v is not None and math.isfinite(v) else None
        except Exception:
            pn["test"] = None

def _panel_q(c, task, vals):
    """Fitness of one panel from its fold results: the mean of the fold scores (k-fold), or the score of the pooled predictions (LOOCV). None when undefined."""
    if c["loo"]:
        ok = [i for i, v in enumerate(vals) if v is not None]
        if not ok:
            return None
        idx = np.array([int(c["folds"][i][3][0]) for i in ok])
        sc = np.array([vals[i] for i in ok], dtype=float)
        q = _subset_score(task, {k: v[idx] for k, v in c["tgt"].items() if isinstance(v, np.ndarray)}, sc, c["K"])
    else:
        q = _nanmean([float("nan") if v is None else v for v in vals])
    return q if q is not None and math.isfinite(q) else None

def _panel_step(pl, buf=None):
    """One step of the spread search. pl["state"]: JSON from the previous step (absent at the start); pl["scores"]: fold results of the panels that step asked for ({panel key: [fold values]}). Returns {"state", "need": [panel index lists], "gen", "gens", "front", "fits", "done"} and, when done, the result of _panel_search in "result"."""
    pl = _with_matrix(pl, buf)
    c = _panel_ctx(pl)
    task = pl["task"]
    sr = pl.get("search", {})
    N, G, pc, f = int(sr.get("N", 32)), int(sr.get("G", 20)), float(sr.get("pc", 1 / 3)), float(sr.get("f", 1))
    p = len(c["genes"])
    kmax = int(max(1, min(int(sr["kmax"]), p))) if sr.get("kmax") else p
    early = sr.get("early_stop")
    seed = int(pl.get("seed", 1))
    keyof = lambda z: ",".join(map(str, np.where(z)[0]))
    zof = lambda k: (lambda z: (z.__setitem__([int(x) for x in k.split(",")] if k else [], True), z)[1])(np.zeros(p, dtype=bool))
    if pl.get("state"):
        st = json.loads(pl["state"])
        rng = np.random.default_rng()
        rng.bit_generator.state = st["rng"]
        q = np.array(st["q"])
    else:
        q, how = _l1_weights(task, c["X"], c["tgt"], c["cont"], c["na"], kmax, c["K"])
        rng = np.random.default_rng([seed, 0])
        pop = [_sample_panel(rng, q, kmax) for _ in range(N)]
        st = {"phase": "init", "gen": 0, "pop": [keyof(z) for z in pop], "cache": {}, "hof": {}, "trace": [],
              "best_hv": -1.0, "stale": 0, "fits": 0, "failed": 0, "reasons": {}, "init": how, "q": q.tolist()}
    cache, hof = st["cache"], st["hof"]
    nf = len(c["folds"])
    for k, vals in (pl.get("scores") or {}).items():
        if k in cache:
            continue
        st["fits"] += nf
        qv = _panel_q(c, task, vals)
        if qv is None:
            st["failed"] += 1
            r = next(iter(pl.get("why") or {}), None) or "the metric is undefined in every fold"
            st["reasons"][r] = st["reasons"].get(r, 0) + 1
        cache[k] = {"q": qv, "vals": None if c["loo"] else vals}
    obj = lambda k: None if cache[k]["q"] is None else (cache[k]["q"], 1.0 / ((len(k.split(",")) if k else 0) + 1))

    def update(keys):
        for k in keys:
            o = obj(k)
            if o is not None:
                hof.setdefault(k, list(o))
        items = list(hof.items())
        keep = {k: o for k, o in items if not any(_dominates(tuple(o2), tuple(o)) for _, o2 in items)}
        hof.clear()
        hof.update(keep)

    def sort_keys(keys):
        zs = [zof(k) for k in keys]
        return _chs_sort(zs, [obj(k) for k in keys])

    def breed(keys):
        """Tournament, crossover, mutation and clone repurposing, as one generation of _nsga2_chs."""
        pop = [zof(k) for k in keys]
        order = sort_keys(keys)
        pos = np.empty(len(pop), dtype=int)
        pos[order] = np.arange(len(pop))
        par = []
        while len(par) < N and len(pop) < 4:
            a, b = rng.integers(len(pop), size=2)
            par.append(pop[a] if pos[a] <= pos[b] else pop[b])
        while len(par) < N:
            i1, i2 = rng.permutation(len(pop)), rng.permutation(len(pop))
            for j in range(0, len(pop) - 3, 4):
                for a, b in ((i1[j], i1[j + 1]), (i1[j + 2], i1[j + 3]), (i2[j], i2[j + 1]), (i2[j + 2], i2[j + 3])):
                    par.append(pop[a] if pos[a] <= pos[b] else pop[b])
        par = par[:N]
        off = [z.copy() for z in par]
        for i in range(0, N - 1, 2):
            if rng.random() < pc:
                sw = rng.random(p) < 0.5
                a, b = off[i].copy(), off[i + 1].copy()
                off[i] = np.where(sw, b, a)
                off[i + 1] = np.where(sw, a, b)
        off = [_repair(rng, _symm_mutation(rng, z, f), q, kmax) for z in off]
        allz = pop + off
        seen = set()
        for i, z in enumerate(allz):
            k = z.tobytes()
            if k in seen:
                allz[i] = _sample_panel(rng, q, kmax)
            seen.add(k)
        return [keyof(z) for z in allz]

    def finish():
        panels = _subset_panels([(zof(k), tuple(o)) for k, o in hof.items()], c["genes"])
        for pn in panels:
            v = [x for x in (cache[",".join(map(str, pn["idx"]))]["vals"] or []) if x is not None and math.isfinite(x)]
            pn["sd"] = float(np.std(v, ddof=1)) if len(v) > 1 else None
            pn["n_folds"] = len(v)
        ki = _knee(panels)
        _panel_test(c, task, pl["model"], seed, panels)
        return {"panels": panels, "knee": panels[ki]["genes"] if ki is not None else [], "knee_k": panels[ki]["k"] if ki is not None else None,
                "knee_test": panels[ki].get("test") if ki is not None else None, "holdout": sr.get("holdout") or None,
                "n_disc": int(c["tr"].size), "n_test": int(c["te"].size),
                "genes": c["genes"], "kmax": kmax, "k_cv": sr.get("k_cv", 5), "seed": seed, "n": int(c["X"].shape[0]), "trace": st["trace"],
                "generations": st["gen"], "unique": len(cache), "fits": st["fits"], "failed": st["failed"], "fail_reasons": st["reasons"],
                "init": st["init"], "version": PANEL_VERSION}

    done = False
    while True:
        need = [k for k in dict.fromkeys(st["pop"]) if k not in cache]
        if need:
            break
        if st["phase"] == "init":
            update(st["pop"])
            st["phase"] = "gen"
            st["pop"] = breed(st["pop"])
            continue
        update(st["pop"])
        order = sort_keys(st["pop"])[:N]
        st["pop"] = [st["pop"][i] for i in order]
        hv = _hypervolume([tuple(o) for o in hof.values()])
        st["gen"] += 1
        st["trace"].append({"gen": st["gen"], "front": len(hof), "hv": hv, "unique": len(cache)})
        if early:
            if hv > st["best_hv"] + 1e-12:
                st["best_hv"], st["stale"] = hv, 0
            else:
                st["stale"] += 1
        if st["gen"] >= G or (early and st["stale"] >= int(early)):
            done = True
            need = []
            break
        st["pop"] = breed(st["pop"])
    st["rng"] = rng.bit_generator.state
    out = {"need": [[int(x) for x in k.split(",")] for k in need], "keys": need, "gen": st["gen"], "gens": G,
           "front": len(hof), "fits": st["fits"], "unique": len(cache), "folds": nf, "done": done}
    if done:
        out["result"] = finish()
    else:
        out["state"] = json.dumps(st)
    return out

# ---- Public entry points (JSON in, JSON out) ----
run_binary = _entry(_run_binary)
run_multiclass = _entry(_run_multiclass)
run_survival = _entry(_run_survival)
shap_block = _entry(_shap_block)
lime_block = _entry(_lime_block)
hr_table = _entry(_hr_table)
wilcoxon = _entry(_wilcoxon)
versions = _entry(_versions)
qc_summary = _entry(_qc_summary)
read_table = _entry(_read_table)
summarize_runs = _entry(_summarize_runs)
td_roc = _entry(_td_roc)
subset_search = _entry(_subset_search)
panel_search = _entry(_panel_search)
panel_step = _entry(_panel_step)
panel_score = _entry(_panel_score)
