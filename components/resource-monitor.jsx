"use client";

// Compute panel in the header: live graphs of busy worker threads and RAM use over the
// last minute, and a slider for how many threads analyses may use.

import { useEffect, useRef, useState } from "react";
import { Cpu, X } from "lucide-react";
import { RangeSlider } from "@/components/ui";
import { deviceThreads, getMaxThreads, poolStats, setMaxThreads } from "@/lib/ml-runner";

// Seconds of history shown in the graphs.
const SECONDS = 60;
// localStorage key for the saved thread setting.
const STORE_KEY = "eom-max-threads";

// ---- Saved thread setting ----
// Saved thread count, or null.
function loadSaved() {
  try { const v = +localStorage.getItem(STORE_KEY); return v >= 1 ? v : null; } catch { return null; }
}
function save(v) {
  try { localStorage.setItem(STORE_KEY, String(v)); } catch {  }
}

// Applies the saved thread count once per page load.
let applied = false;
function applySaved() {
  if (applied || typeof window === "undefined") return;
  applied = true;
  const v = loadSaved();
  if (v) setMaxThreads(v);
}

// ---- Graph ----
// Y-axis tick values from 0 to max: whole steps for counts, round steps for GB.
function yTicks(max, integer) {
  if (integer) {
    const step = Math.max(1, Math.ceil(max / 4));
    const t = [];
    for (let v = 0; v < max; v += step) t.push(v);
    return [...t, max];
  }
  const step = [0.25, 0.5, 1, 2, 4, 8, 16, 32].find((s) => max / s <= 4) || 64;
  const t = [];
  for (let v = 0; v < max - 1e-9; v += step) t.push(+v.toFixed(2));
  return [...t, max];
}
const fmtTick = (v, unit) => `${Number.isInteger(v) ? v : v.toFixed(v < 1 ? 2 : 1).replace(/0$/, "")}${unit || ""}`;

// Small line graph of the last 60 seconds, with a hatched message when the browser cannot report the value.
function LineGraph({ values, max, color, unsupported, emptyNote, integer, unit }) {
  const W = 300, H = 76, PAD = 3;
  const y = (v) => H - PAD - (Math.min(v, max) / (max || 1)) * (H - 2 * PAD);
  const pts = values.map((v, i) => [((i + SECONDS - values.length) / (SECONDS - 1)) * W, y(v)]);
  const d = pts.map(([px, py], i) => `${i ? "L" : "M"}${px.toFixed(1)},${py.toFixed(1)}`).join(" ");
  const ticks = yTicks(max, integer);
  return (
    <div className="flex gap-1.5">

      <div className="relative w-10 shrink-0 text-right text-[10px] leading-none text-ink-faint" style={{ height: H }} aria-hidden>
        {ticks.map((t) => (
          <span key={t} className="tnum absolute right-0 -translate-y-1/2" style={{ top: y(t) }}>{fmtTick(t, unit)}</span>
        ))}
      </div>
      <div className="relative min-w-0 flex-1">
        <svg viewBox={`0 0 ${W} ${H}`} className="block w-full rounded-md border border-slate-200" style={{ height: H, background: unsupported ? "#e5e7eb" : "#ffffff" }}
          preserveAspectRatio="none" aria-hidden>

          {unsupported && <>
            <defs><pattern id="rm-hatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="8" stroke="#cbd5e1" strokeWidth="3" /></pattern></defs>
            <rect width={W} height={H} fill="url(#rm-hatch)" />
          </>}
          {ticks.map((t) => <line key={`h${t}`} x1={0} x2={W} y1={y(t)} y2={y(t)} stroke={t === 0 ? "#cbd5e1" : "#e2e8f0"} vectorEffect="non-scaling-stroke" />)}
          {[1, 2, 3, 4, 5].map((k) => <line key={`v${k}`} y1={0} y2={H} x1={(W / 6) * k} x2={(W / 6) * k} stroke="#f1f5f9" vectorEffect="non-scaling-stroke" />)}
          {!unsupported && !emptyNote && values.length > 1 && <path d={d} fill="none" stroke={color} strokeWidth="2" strokeLinejoin="round" vectorEffect="non-scaling-stroke" />}
        </svg>
        {unsupported && (
          <div className="absolute inset-0 grid place-items-center rounded-md px-4 text-center text-[11px] font-semibold leading-snug" style={{ color: "#475569" }}>
            <span className="rounded-md px-2 py-1" style={{ background: "rgba(241,245,249,.92)" }}>{unsupported}</span>
          </div>
        )}
        {!unsupported && emptyNote && (
          <div className="pointer-events-none absolute inset-0 grid place-items-center px-4 text-center text-[11px] text-slate-400" style={{ height: H }}>{emptyNote}</div>
        )}
        <div className="mt-0.5 flex justify-between text-[10px] text-ink-faint"><span>60 s ago</span><span>now</span></div>
      </div>
    </div>
  );
}

// ---- Panel ----
// Header button that opens the compute panel; samples pool stats every second.
export function ResourceMonitor() {
  const [open, setOpen] = useState(false);
  const [hist, setHist] = useState({ busy: [], ram: [] });
  const [st, setSt] = useState(null);
  const [threads, setThreads] = useState(null);
  const boxRef = useRef(null);

  useEffect(() => {
    applySaved();
    setThreads(getMaxThreads());

    const tick = () => {
      const s = poolStats();
      setSt(s);
      setHist((h) => ({ busy: [...h.busy, s.busy].slice(-SECONDS), ram: [...h.ram, s.measured ? s.ramGB : 0].slice(-SECONDS) }));
    };
    tick();
    const t = setInterval(tick, 1000);
    return () => clearInterval(t);
  }, []);

  useEffect(() => {
    if (!open) return;
    const onDown = (e) => { if (boxRef.current && !boxRef.current.contains(e.target)) setOpen(false); };
    document.addEventListener("mousedown", onDown);
    return () => document.removeEventListener("mousedown", onDown);
  }, [open]);

  const changeThreads = (v) => {
    setThreads(v);
    setMaxThreads(v);
    save(v);
    setSt(poolStats());
  };
  const total = deviceThreads();
  const active = st && st.busy > 0;
  const workersOk = typeof Worker !== "undefined";

  const deviceRam = typeof navigator !== "undefined" && navigator.deviceMemory ? navigator.deviceMemory : null;

  const ramPeak = Math.max(...hist.ram, 0);
  const ramMax = deviceRam ? Math.max(deviceRam, Math.ceil(ramPeak)) : [1, 2, 4, 8, 16, 32, 64].find((g) => g >= ramPeak * 1.2) || Math.ceil(ramPeak * 1.2);

  const thrMax = Math.max(1, threads || 1, ...hist.busy);
  const ramLimited = st && threads && st.limit < Math.min(threads, total);

  return (
    <div ref={boxRef} className="relative">
      <button onClick={() => setOpen((o) => !o)} data-tour="compute" aria-expanded={open} aria-label="Compute: threads and RAM" title="Compute: threads and RAM"
        className={`relative grid h-9 w-9 place-items-center rounded-lg text-slate-200 hover:bg-white/10 ${open ? "bg-white/15" : ""}`}>
        <Cpu size={16} />
        {active && <span className="absolute right-1.5 top-1.5 h-2 w-2 rounded-full bg-emerald-400" />}
      </button>
      {open && st && threads && (
        <div className="absolute right-0 top-11 z-[70] w-[340px] max-w-[calc(100vw-24px)] rounded-xl border border-slate-200 bg-white p-4 text-left text-[13px] text-ink shadow-2xl" role="dialog" aria-label="Compute" data-tour="compute-panel">
          <div className="mb-2.5 flex items-center justify-between">
            <div className="text-sm font-bold text-ink">Compute</div>
            <button onClick={() => setOpen(false)} aria-label="Close" className="rounded-md p-1 text-ink-faint hover:bg-slate-100 hover:text-ink"><X size={15} /></button>
          </div>

          <div className="mb-3" data-graph="threads" data-tour="compute-threads">
            <div className="mb-1.5 flex justify-between">
              <span className="font-semibold">Threads in use</span>
              <span className="tnum text-ink-soft"><b className="text-ink">{st.busy}</b> / {threads}</span>
            </div>
            <LineGraph values={hist.busy} max={thrMax} integer color="#2563eb"
              unsupported={workersOk ? null : "This browser doesn't support background workers, so threads can't be shown."} />
          </div>

          <div className="mb-3.5" data-graph="ram" data-tour="compute-ram">
            <div className="mb-1.5 flex justify-between">
              <span className="font-semibold">RAM used</span>
              <span className="tnum text-ink-soft">{st.memSupport === false ? "–" : <>
                <b className="text-ink">{(st.measured ? st.ramGB : 0).toFixed(1)}</b>{deviceRam ? ` / ${deviceRam} GB` : " GB"}</>}</span>
            </div>
            <LineGraph values={hist.ram} max={ramMax} unit=" GB" color="#7c3aed"
              unsupported={st.memSupport === false ? "This browser doesn't report the app's memory use." : null}
              emptyNote={st.memSupport == null ? "Shows once an analysis starts" : null} />
          </div>

          <div className="border-t border-slate-100 pt-3" data-tour="compute-limit">
            <div className="mb-1.5 flex justify-between">
              <span className="font-semibold">Threads to use</span>
              <span className="tnum font-bold">{threads}</span>
            </div>
            <RangeSlider min={1} max={total} step={1} value={threads} aria-label="Threads to use"
              onChange={(e) => changeThreads(+e.target.value)} />
            <div className="flex justify-between text-[10.5px] text-ink-faint"><span>1</span><span>{total}</span></div>
            {ramLimited && <div className="mt-1.5 text-[11px] text-ink-soft">Using up to {st.limit} for now: {st.oomLimited
              ? "memory ran out earlier in this run, so the app uses fewer threads."
              : "the RAM for this dataset allows no more."}</div>}
          </div>
        </div>
      )}
    </div>
  );
}
