/* eslint-disable no-undef, no-restricted-globals */

// Web worker that runs the Python ML pipeline in Pyodide. It loads the runtime and
// optional packages on demand and answers job messages from lib/ml-runner.js.

// ---- Runtime and optional packages ----
// Path the app is served under, for the pipeline and wheels in public/.
const BASE_PATH = (process.env.NEXT_PUBLIC_BASE_PATH || "").replace(/\/+$/, "");
// Pyodide release and the CDN it is loaded from.
const PYODIDE_VERSION = "v0.27.2";
const CDN = `https://cdn.jsdelivr.net/pyodide/${PYODIDE_VERSION}/full/`;

// Optional packages per feature: Pyodide packages plus extra wheels served from /py/wheels.
const EXTRAS = {
  xgboost: { packages: ["xgboost"] },
  lightgbm: { packages: ["lightgbm"] },
  optuna: {
    packages: ["sqlalchemy", "tqdm", "pyyaml", "typing-extensions", "markupsafe", "packaging", "micropip"],
    wheels: ["mako-1.4.3-py3-none-any.whl", "alembic-1.20.0-py3-none-any.whl", "colorlog-6.12.0-py3-none-any.whl", "optuna-5.0.0-py3-none-any.whl"],
  },
  lime: { packages: ["micropip"], wheels: ["lime-0.2.0.1-py3-none-any.whl"] },

  pandas: { packages: ["pandas"] },

  statsmodels: { packages: ["statsmodels"] },
};

// Shared promise for the loaded runtime, whether "ready" was reported, and the extras installed.
let pyodideReady = null;
let announced = false;
const loaded = new Set();

// Current size of the WebAssembly heap in bytes, or null when unknown.
function memBytes(py) {
  try {
    const m = py && py._module;
    const buf = (m && (m.HEAPU8 || m.HEAP8) && (m.HEAPU8 || m.HEAP8).buffer) || (m && m.wasmMemory && m.wasmMemory.buffer);
    return buf && buf.byteLength > 0 ? buf.byteLength : null;
  } catch { return null; }
}

function status(stage, message) {
  self.postMessage({ event: "status", stage, message });
}

// Loads Pyodide, the core scientific packages and the analysis pipeline source.
async function init() {
  status("runtime", "Loading the Python runtime…");
  importScripts(CDN + "pyodide.js");
  const pyodide = await loadPyodide({ indexURL: CDN });
  status("packages", "Loading NumPy, SciPy and scikit-learn…");
  await pyodide.loadPackage(["numpy", "scipy", "scikit-learn"]);
  status("code", "Loading the analysis pipeline…");
  const code = await (await fetch(new URL(`${BASE_PATH}/py/ml_pipeline.py`, self.location.origin))).text();
  pyodide.runPython(code);
  return pyodide;
}

// Installs the requested optional packages that are not loaded yet; true if any were.
async function ensure(py, extras) {
  let added = false;
  for (const name of extras || []) {
    if (loaded.has(name) || !EXTRAS[name]) continue;
    const spec = EXTRAS[name];
    status(`extra:${name}`, `Loading ${name}…`);
    await py.loadPackage(spec.packages);
    if (spec.wheels?.length) {

      try { py.FS.mkdir("/wheels"); } catch {  }
      const paths = [];
      for (const w of spec.wheels) {
        const res = await fetch(new URL(`${BASE_PATH}/py/wheels/${w}`, self.location.origin));
        if (!res.ok) throw new Error(`Could not download ${w} (${res.status}).`);
        py.FS.writeFile(`/wheels/${w}`, new Uint8Array(await res.arrayBuffer()));
        paths.push(`emfs:/wheels/${w}`);
      }
      py.globals.set("_wheel_paths", py.toPy(paths));
      await py.runPythonAsync("import micropip\nfor _p in _wheel_paths:\n    await micropip.install(_p, deps=False)");
    }
    loaded.add(name);
    added = true;
  }
  return added;
}

// ---- Shared data ----
// Datasets kept from earlier jobs (the newest SHARED_MAX, kept like the main thread's list).
const SHARED_MAX = 2;
let shared = [];
// Payload with its shared data: kept when the job sends it, added back when the job leaves it out.
function shareIn(payload) {
  const { __shared: key, __keep, ...rest } = payload || {};
  if (!key) return payload;
  if (__keep) {
    shared = [...shared.filter((s) => s.key !== key), { key, data: rest.data, bin: rest.__bin }].slice(-SHARED_MAX);
    return { ...rest, __shared: key };
  }
  const s = shared.find((x) => x.key === key);
  if (!s) throw new Error("This thread lost the run's data. Please run the analysis again.");
  shared = [...shared.filter((x) => x.key !== key), s].slice(-SHARED_MAX);
  return { ...rest, data: s.data, ...(s.bin ? { __bin: s.bin } : {}), __shared: key };
}

// ---- Job handling ----
// Python functions that can be called as job types.
const FUNCTIONS = new Set(["run_binary", "run_multiclass", "run_survival", "hr_table", "wilcoxon", "versions", "qc_summary", "summarize_runs", "read_table", "td_roc", "shap_block", "lime_block", "panel_search", "panel_step", "panel_score"]);

// Handles one job: ensures the runtime and extras, calls the Python function with the JSON
// payload (plus an optional Float64 buffer) and posts back the result, error and memory use.
self.onmessage = async (e) => {
  const { id, type, extras } = e.data || {};
  let payload = e.data && e.data.payload;
  try {
    payload = shareIn(payload);
    if (!pyodideReady) pyodideReady = init();
    const py = await pyodideReady;
    if (type === "ready") {

      await ensure(py, extras);
      announced = true;
      status("ready", "Ready.");
      self.postMessage({ id, result: "ready", mem: memBytes(py) });
      return;
    }
    if (!FUNCTIONS.has(type)) throw new Error(`Unknown job type: ${type}`);
    if ((await ensure(py, extras)) || !announced) { announced = true; status("ready", "Ready."); }

    py.globals.set("_PROGRESS", (msg) => self.postMessage({ id, event: "progress", message: msg, mem: memBytes(py) }));
    const fn = py.globals.get(type);

    const { __bin, ...rest } = payload || {};
    const out = __bin ? fn(JSON.stringify(rest), __bin) : fn(JSON.stringify(rest));
    if (fn.destroy) fn.destroy();
    const result = JSON.parse(out);
    if (result && result.error) throw new Error(result.error);

    const transfer = [];
    if (result && result.__bin) {
      const p = py.globals.get("_OUT_BIN");
      const b = p.getBuffer("f64");
      result.__bin = b.data.slice();
      b.release(); p.destroy();
      py.runPython("_OUT_BIN = None");
      transfer.push(result.__bin.buffer);
    }
    self.postMessage({ id, result, mem: memBytes(py) }, transfer);
  } catch (err) {
    let mem = null;
    try { mem = memBytes(await pyodideReady); } catch {  }
    self.postMessage({ id, error: (err && err.message) || String(err), mem });
  }
};
