"use client";

// Pool of Pyodide web workers: queues jobs, sizes the pool from CPU, memory and network
// limits, retries with fewer workers after out-of-memory errors, and reports status.

// ---- Pool state ----
// Worker slots, waiting jobs, status subscribers and pending calls by id.
const pool = [];
const queue = [];
const statusListeners = new Set();
let callId = 0;
let workerCount = 0;
const pending = new Map();

// Memory estimate per worker: a fixed base plus a multiple of the dataset size in MB.
const MB_PER_WORKER = 500;
const MB_PER_DATA_MB = 10;
let dataMB = 0;

// Worker cap after an out-of-memory error, peak busy workers, user thread setting,
// and whether workers report real heap sizes (null until known).
let memLimit = Infinity;
let peak = 0;
let userThreads = null;
let memSupport = null;
// ---- Thread and memory settings ----
// Logical CPU cores reported by the browser.
export function deviceThreads() {
  return (typeof navigator !== "undefined" && navigator.hardwareConcurrency) || 2;
}
// Default thread count: half the cores, at least one.
export function defaultThreads() { return Math.max(1, Math.floor(deviceThreads() / 2)); }
export function getMaxThreads() { return userThreads || defaultThreads(); }

// Sets the user thread limit (clamped to the core count) and resizes the pool.
export function setMaxThreads(n) {
  const t = Math.round(+n);
  userThreads = Number.isFinite(t) && t >= 1 ? Math.min(deviceThreads(), t) : null;
  trimIdle();
  pump();
}
function trimIdle() {
  const n = poolSize();
  while (pool.length > n) {
    const s = pool.find((x) => !x.busy);
    if (!s) break;
    pool.splice(pool.indexOf(s), 1); s.worker.terminate();
  }
}
// Records the dataset size for memory estimates and resets memory limits and peaks for a new run.
export function setRunMemory(mb) {
  dataMB = Math.max(0, +mb || 0); memLimit = Infinity; peak = 0; peakRamMB = 0;

  trimIdle();
}

// Snapshot of pool usage: busy and total workers, limits, and measured or estimated RAM.
export function poolStats() {
  const busy = pool.filter((s) => s.busy).length;

  const measured = memSupport === true;
  const ramMB = measured ? pool.reduce((a, s) => a + (s.mem || 0), 0)
    : busy * workerMB() + (pool.length - busy) * MB_PER_WORKER;
  return {
    busy, peak, workers: pool.length, limit: poolSize(), maxThreads: getMaxThreads(), oomLimited: memLimit !== Infinity,
    ramGB: +(ramMB / 1024).toFixed(2), measured, memSupport,
    peakRamGB: +(Math.max(peakRamMB, ramMB) / 1024).toFixed(2),
  };
}
// Highest total worker RAM seen during the run, in MB.
let peakRamMB = 0;
export function workerMB() { return Math.round(MB_PER_WORKER + MB_PER_DATA_MB * dataMB); }
// Number of workers allowed: limited by threads, about half the device memory, slow or
// data-saver connections, and any out-of-memory cap.
export function poolSize() {
  const nav = typeof navigator !== "undefined" ? navigator : {};
  const threads = nav.hardwareConcurrency || 2;
  const cpuCap = Math.min(threads, getMaxThreads());

  const memCap = nav.deviceMemory ? Math.max(1, Math.floor((nav.deviceMemory * 1024 * 0.5) / workerMB())) : Infinity;

  const conn = nav.connection;
  const netCap = conn && (conn.saveData || /(^|-)2g$/.test(conn.effectiveType || "")) ? 1 : Infinity;
  return Math.max(1, Math.min(cpuCap, memCap, netCap, memLimit));
}

export function workersFor(jobs) {
  return Math.max(1, Math.min(poolSize(), jobs || 1));
}

// ---- Workers and scheduling ----
// Error messages that indicate the worker ran out of memory.
const OOM = /out of memory|memoryerror|allocation failed|array buffer allocation|cannot enlarge memory|could not allocate|fatal error|aborted\(/i;
// Creates a worker slot and wires its message and error handlers.
function spawn() {
  const worker = new Worker(new URL("./ml.worker.js", import.meta.url));

  const slot = { worker, busy: false, job: null, extras: [], loaded: new Set(), index: ++workerCount, shared: [] };
  worker.onmessage = (e) => {
    const { id, result, error, event, message, stage, mem } = e.data || {};

    if ("mem" in (e.data || {})) {
      if (typeof mem === "number") { slot.mem = mem / 1048576; memSupport = true; } else if (memSupport == null) memSupport = false;
      if (memSupport) peakRamMB = Math.max(peakRamMB, pool.reduce((a, s) => a + (s.mem || 0), 0));
    }
    if (event === "status") {

      const st = stage === "code" ? "packages" : stage;
      statusListeners.forEach((fn) => fn({ stage: st, message, worker: slot.index }));
      return;
    }
    if (event === "progress") {
      const p = pending.get(id);
      if (p?.onProgress) {
        try { p.onProgress(JSON.parse(message)); } catch {  }
      }
      return;
    }
    const p = pending.get(id);
    if (!error) { slot.loaded.add("base"); slot.extras.forEach((x) => slot.loaded.add(x)); }

    if (error && OOM.test(error) && pool.length > 1 && slot.task && !slot.task.retried) {
      memLimit = Math.max(1, pool.length - 1);
      queue.unshift({ ...slot.task, retried: true });
      pool.splice(pool.indexOf(slot), 1);
      slot.worker.terminate();
      statusListeners.forEach((fn) => fn({ stage: "memory", message: `Low on memory: continuing with ${memLimit} worker${memLimit > 1 ? "s" : ""}`, worker: slot.index }));
      pump();
      return;
    }
    if (error && OOM.test(error)) { pool.splice(pool.indexOf(slot), 1); slot.worker.terminate(); }
    slot.busy = false; slot.job = null; slot.task = null; slot.extras = [];
    if (p) {
      pending.delete(id);
      if (error) p.reject(new Error(error)); else p.resolve(result);
    }
    pump();
  };
  worker.onerror = (e) => {
    const msg = e.message || "ML worker error";

    if (OOM.test(msg) && pool.length > 1 && slot.task && !slot.task.retried) {
      memLimit = Math.max(1, pool.length - 1);
      pool.splice(pool.indexOf(slot), 1);
      slot.worker.terminate();
      queue.unshift({ ...slot.task, retried: true });
      statusListeners.forEach((fn) => fn({ stage: "memory", message: `Low on memory: continuing with ${memLimit} worker${memLimit > 1 ? "s" : ""}`, worker: slot.index }));
      pump();
      return;
    }
    const p = slot.job && pending.get(slot.job);
    if (p) { pending.delete(slot.job); p.reject(new Error(msg)); }
    if (OOM.test(msg) && pool.includes(slot)) { pool.splice(pool.indexOf(slot), 1); slot.worker.terminate(); }
    slot.busy = false; slot.job = null; slot.task = null;
    pump();
  };
  pool.push(slot);
  return slot;
}

// Datasets a worker keeps for later jobs (the newest ones; the worker keeps the same list).
const SHARED_MAX = 2;
// Payload for a worker, sending a job's shared data (records and feature matrix) only once per
// worker: later jobs with the same key leave it out and the worker adds its kept copy.
function shareOut(slot, key, payload) {
  const had = slot.shared.includes(key);
  slot.shared = [...slot.shared.filter((k) => k !== key), key].slice(-SHARED_MAX);
  if (!had) return { ...payload, __shared: key, __keep: true };
  const { data, __bin, ...rest } = payload;
  return { ...rest, __shared: key };
}

// Starts queued jobs on idle workers, spawning new ones while under the pool size.
function pump() {
  while (queue.length) {
    if (pool.filter((s) => s.busy).length >= poolSize()) return;
    let slot = pool.find((s) => !s.busy);
    if (!slot && pool.length < poolSize()) {
      try { slot = spawn(); } catch { memLimit = Math.max(1, pool.length); }
    }
    if (!slot) return;
    const job = queue.shift();
    slot.busy = true; slot.job = job.id; slot.task = job; slot.extras = job.extras || [];
    if (job.type !== "ready") peak = Math.max(peak, pool.filter((s) => s.busy).length);
    const payload = job.share ? shareOut(slot, job.share, job.payload) : job.payload;
    slot.worker.postMessage({ id: job.id, type: job.type, payload, extras: job.extras });
  }
}

// ---- Public API ----
// Queues a Python job and resolves with its result; onProgress receives progress messages.
// front: run it before the jobs already waiting (e.g. combining a seed whose splits are done).
// first: run it before ordinary waiting jobs but after front ones (the longest work of a run).
// share: key of the payload's data and __bin, sent to each worker only once (see shareOut).
export function call(type, payload, extras = [], onProgress = null, { front = false, first = false, share = null } = {}) {
  const id = ++callId;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject, onProgress });
    const entry = { id, type, payload, extras, first: front || first, share };
    const at = front ? 0 : first ? queue.findIndex((q) => !q.first) : -1;
    if (at < 0) queue.push(entry);
    else queue.splice(at, 0, entry);
    pump();
  });
}

export function cancelAll() {
  queue.length = 0;
  pool.splice(0).forEach((s) => s.worker.terminate());
  pending.forEach((p) => p.reject(new Error("cancelled")));
  pending.clear();
}

// Starts enough workers for the given jobs and loads the requested extras on each.
export function warmUp(extras = [], jobs) {
  return Promise.all(Array.from({ length: workersFor(jobs) }, () => call("ready", {}, extras)));
}

// Loading steps still needed before the given jobs can run (runtime, packages, extras).
export function loadingNeeded(extras = [], jobs) {
  const n = workersFor(jobs);
  const slots = pool.slice(0, n);
  const missing = (what) => slots.length < n || slots.some((s) => !s.loaded.has(what));
  return [...(missing("base") ? ["runtime", "packages"] : []), ...extras.filter(missing).map((x) => `extra:${x}`)];
}

// Number of threads that still need each loading step before the given jobs can run.
export function loadingCounts(extras = [], jobs) {
  const n = workersFor(jobs);
  const slots = pool.slice(0, n);
  const fresh = n - slots.length;
  const count = (what) => fresh + slots.filter((s) => !s.loaded.has(what)).length;
  const out = {};
  const base = count("base");
  if (base) { out.runtime = base; out.packages = base; }
  extras.forEach((x) => { const c = count(x); if (c) out[`extra:${x}`] = c; });
  return out;
}

// User-facing labels for the loading steps.
export const ENGINE_STEPS = {
  runtime: "Loading the Python runtime",
  packages: "Loading NumPy, SciPy and scikit-learn",
  "extra:pandas": "Loading pandas",
  "extra:statsmodels": "Loading statsmodels",
  "extra:xgboost": "Loading XGBoost",
  "extra:lightgbm": "Loading LightGBM",
  "extra:optuna": "Loading Optuna for Bayesian tuning",
  "extra:lime": "Loading LIME",
};

export function loadedWorkers() {
  return pool.filter((s) => s.loaded.has("base")).length;
}

// Subscribes to worker status messages; returns an unsubscribe function.
export function onStatus(fn) {
  statusListeners.add(fn);
  return () => statusListeners.delete(fn);
}

// True when the browser supports web workers and WebAssembly.
export function isSupported() {
  return typeof window !== "undefined" && typeof Worker !== "undefined" && typeof WebAssembly !== "undefined";
}
