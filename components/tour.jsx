"use client";
// Guided tour: dims the page, highlights one element per step and shows a tooltip card.

import { useEffect, useLayoutEffect, useState, useCallback, useRef } from "react";
import { createPortal } from "react-dom";

// Tour overlay. Each step has a CSS selector, title and body, and may run an action first;
// steps whose element is missing (and that have no action) are skipped.
export function Tour({ steps, open, onClose }) {
  const [active, setActive] = useState([]);
  const [idx, setIdx] = useState(0);
  const [rect, setRect] = useState(null);

  const tipRef = useRef(null);
  const [tipH, setTipH] = useState(190);
  useLayoutEffect(() => {
    const h = tipRef.current?.offsetHeight;
    if (h && Math.abs(h - tipH) > 1) setTipH(h);
  });

  useEffect(() => {
    if (!open) return;
    const found = steps.filter((s) => s.action || document.querySelector(s.sel));
    setActive(found);
    setIdx(0);
    if (!found.length) onClose();
  }, [open, steps, onClose]);

  const step = active[idx];

  useEffect(() => {
    if (!open || !step) return;
    step.action?.();
  }, [open, idx, step]);
  const measure = useCallback(() => {
    if (!open || !step) return;
    const el = document.querySelector(step.sel);
    if (!el) { setRect(null); return; }
    const r = el.getBoundingClientRect();
    setRect({ x: r.left, y: r.top, w: r.width, h: r.height });
  }, [open, step]);

  useLayoutEffect(() => {
    if (!open || !step) return;

    const run = () => {
      const el = document.querySelector(step.sel);
      if (el) el.scrollIntoView({ block: "center", behavior: "auto" });
      measure();
    };
    const a = setTimeout(run, 60);
    const b = setTimeout(run, 260);
    return () => { clearTimeout(a); clearTimeout(b); };
  }, [open, step, idx, measure]);

  useEffect(() => {
    if (!open) return;
    const onWin = () => measure();
    window.addEventListener("resize", onWin);
    window.addEventListener("scroll", onWin, true);
    const t = setInterval(measure, 350);
    return () => { window.removeEventListener("resize", onWin); window.removeEventListener("scroll", onWin, true); clearInterval(t); };
  }, [open, measure]);

  if (!open || !step || typeof document === "undefined") return null;
  const finish = () => onClose();
  const next = () => (idx < active.length - 1 ? setIdx(idx + 1) : finish());
  const prev = () => setIdx(Math.max(0, idx - 1));

  const pad = 8, tipW = 330;
  const vw = typeof window !== "undefined" ? window.innerWidth : 1024;
  const vh = typeof window !== "undefined" ? window.innerHeight : 768;
  let tipTop, tipLeft;
  if (rect) {

    const below = rect.y + rect.h + 14;
    const above = rect.y - 14 - tipH;
    tipTop = below + tipH <= vh - 12 ? below : above >= 12 ? above : vh - tipH - 12;
    tipTop = Math.max(12, Math.min(tipTop, vh - tipH - 12));
    tipLeft = Math.min(Math.max(12, rect.x), vw - tipW - 12);
  } else { tipTop = Math.max(12, vh / 2 - tipH / 2); tipLeft = vw / 2 - tipW / 2; }

  return createPortal(
    <div className="fixed inset-0 z-[200]">
      {rect ? (
        <div style={{ position: "fixed", left: rect.x - pad, top: rect.y - pad, width: rect.w + pad * 2, height: rect.h + pad * 2,
          borderRadius: 12, boxShadow: "0 0 0 9999px rgba(15,23,42,.6)", border: "2px solid #fff", transition: "all .2s ease", pointerEvents: "none" }} />
      ) : (
        <div className="fixed inset-0" style={{ background: "rgba(15,23,42,.6)" }} />
      )}
      <div ref={tipRef} style={{ position: "fixed", top: tipTop, left: tipLeft, width: tipW, maxHeight: vh - 24, overflowY: "auto" }}
        className="animate-in rounded-xl border border-slate-200 bg-white p-4 shadow-2xl">
        <div className="text-xs font-semibold uppercase tracking-wide text-brand-700">Step {idx + 1} of {active.length}</div>
        <div className="mt-1 text-[15px] font-bold text-ink">{step.title}</div>
        <p className="mt-1 text-sm leading-relaxed text-ink-soft">{step.body}</p>
        <div className="mt-4 flex items-center justify-between">
          <button onClick={finish} className="text-sm font-medium text-ink-faint hover:text-ink hover:underline">Skip tutorial</button>
          <div className="flex gap-2">
            {idx > 0 && <button onClick={prev} className="rounded-lg border border-slate-300 px-3 py-1.5 text-sm font-semibold text-ink-soft hover:bg-slate-50">Back</button>}
            <button onClick={next} className="rounded-lg bg-brand px-3.5 py-1.5 text-sm font-semibold text-white hover:bg-brand-700">
              {idx < active.length - 1 ? "Next" : "Got it"}
            </button>
          </div>
        </div>
      </div>
    </div>,
    document.body
  );
}
