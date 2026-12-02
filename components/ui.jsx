"use client";
// Shared UI widgets: buttons, cards, badges, form fields, select, tabs, tiles and tooltips.

import { Children, isValidElement, useId, useRef, useState, useLayoutEffect, useEffect } from "react";
import { createPortal } from "react-dom";
import { cn } from "@/lib/utils";
import { Check, ChevronDown } from "lucide-react";

// ---- Animated values and inputs ----
// Counts up from 0 to a value with an ease-out animation (skipped when reduced motion is preferred).
export function AnimatedNumber({ value, decimals = 0, duration = 650 }) {
  const [disp, setDisp] = useState(value);
  const raf = useRef(0);
  useEffect(() => {
    if (typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches) {
      setDisp(value);
      return;
    }
    let start = null;
    const from = 0, to = value;
    const step = (t) => {
      if (start === null) start = t;
      const p = Math.min(1, (t - start) / duration);
      const e = 1 - Math.pow(1 - p, 3);
      setDisp(from + (to - from) * e);
      if (p < 1) raf.current = requestAnimationFrame(step);
    };
    raf.current = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf.current);
  }, [value, duration]);
  return <>{disp.toFixed(decimals)}</>;
}

// Range input whose filled track follows the value through the --pct CSS variable.
export function RangeSlider({ value, min = 0, max = 100, className, style, ...props }) {
  const pct = Math.max(0, Math.min(100, ((Number(value) - Number(min)) / (Number(max) - Number(min) || 1)) * 100));
  return (
    <input type="range" min={min} max={max} value={value}
      className={cn("range-fill w-full", className)}
      style={{ ...style, "--pct": `${pct}%` }}
      {...props} />
  );
}

// Segmented tabs with a sliding highlight under the selected tab.
export function SegTabs({ tabs, value, onChange, className, ...rest }) {
  const wrapRef = useRef(null);
  const btnRefs = useRef({});
  const [ind, setInd] = useState({ left: 0, top: 0, width: 0, height: 0, ready: false });
  useLayoutEffect(() => {
    const measure = () => {
      const el = btnRefs.current[value];
      if (el) setInd({ left: el.offsetLeft, top: el.offsetTop, width: el.offsetWidth, height: el.offsetHeight, ready: true });
    };
    measure();
    let ro;
    if (typeof ResizeObserver !== "undefined" && wrapRef.current) {
      ro = new ResizeObserver(measure);
      ro.observe(wrapRef.current);
    }
    window.addEventListener("resize", measure);
    return () => { ro && ro.disconnect(); window.removeEventListener("resize", measure); };
  }, [value, tabs]);
  return (
    <div ref={wrapRef} className={cn("relative flex gap-1 rounded-lg bg-slate-100 p-1", className)} {...rest}>
      <span aria-hidden
        className="pointer-events-none absolute rounded-md bg-white shadow-sm"
        style={{
          left: ind.left, top: ind.top, width: ind.width, height: ind.height,
          opacity: ind.ready ? 1 : 0,
          transition: "left .32s cubic-bezier(.34,1.4,.5,1), width .32s cubic-bezier(.34,1.4,.5,1), top .2s ease, height .2s ease, opacity .2s ease",
        }} />
      {tabs.map(([id, label]) => (
        <button key={id} ref={(el) => (btnRefs.current[id] = el)} onClick={() => onChange(id)}
          className={cn(
            "relative z-10 whitespace-nowrap rounded-md px-3 py-1.5 text-sm font-semibold transition-colors duration-200",
            value === id ? "text-brand-700" : "text-ink-soft hover:text-brand-700"
          )}>
          {label}
        </button>
      ))}
    </div>
  );
}

// ---- Buttons and containers ----
// Button that shows a spinner while its async onClick runs, for at least 450 ms.
export function LoadingButton({ onClick, children, loadingLabel = "Preparing…", disabled, className, ...props }) {
  const [busy, setBusy] = useState(false);
  const run = async (e) => {
    if (busy || disabled) return;
    setBusy(true);
    const t0 = Date.now();
    try {
      await new Promise((r) => requestAnimationFrame(() => setTimeout(r, 0)));
      await onClick?.(e);
    } finally {
      const left = 450 - (Date.now() - t0);
      if (left > 0) await new Promise((r) => setTimeout(r, left));
      setBusy(false);
    }
  };
  return (
    <Button {...props} disabled={disabled} onClick={run} aria-busy={busy || undefined}
      className={cn(busy && "pointer-events-none cursor-wait opacity-90", className)}>
      {busy
        ? <><span className="h-3.5 w-3.5 shrink-0 animate-spin rounded-full border-2 border-current border-t-transparent" aria-hidden /> {loadingLabel}</>
        : children}
    </Button>
  );
}

// Styled button with variants (primary, ghost, outline, accent, subtle) and sizes.
export function Button({ variant = "primary", size = "md", className, ...props }) {
  const variants = {
    primary: "bg-gradient-to-b from-brand-500 to-brand-600 text-white shadow-lift hover:from-brand-600 hover:to-brand-700 hover:-translate-y-0.5",
    ghost: "bg-transparent text-ink-soft hover:bg-brand-50 hover:text-brand-700",
    outline: "border border-slate-300 bg-white/80 text-ink hover:border-brand/40 hover:bg-white",
    accent: "bg-gradient-to-b from-accent-600 to-accent-700 text-white shadow-lift hover:brightness-105 hover:-translate-y-0.5",
    subtle: "bg-brand-50 text-brand-700 hover:bg-brand-100",
  };
  const sizes = {
    sm: "h-8 px-3 text-sm",
    md: "h-10 px-4 text-sm",
    lg: "h-12 px-6 text-base",
  };
  return (
    <button
      className={cn(
        "inline-flex cursor-pointer items-center justify-center gap-2 rounded-xl font-semibold transition-all duration-200 active:translate-y-0 active:scale-[.98] disabled:opacity-40 disabled:pointer-events-none disabled:shadow-none",
        variants[variant],
        sizes[size],
        className
      )}
      {...props}
    />
  );
}

// Rounded translucent card container.
export function Card({ className, ...props }) {
  return (
    <div
      className={cn(
        "rounded-xl2 border border-slate-200/70 bg-white/85 shadow-card ring-1 ring-white/50 backdrop-blur-md",
        className
      )}
      {...props}
    />
  );
}

// Small pill label in one of several color tones.
export function Badge({ tone = "brand", className, ...props }) {
  const tones = {
    brand: "bg-brand-50 text-brand-700",
    ok: "bg-emerald-50 text-emerald-700",
    warn: "bg-accent-soft text-accent",
    slate: "bg-slate-100 text-ink-soft",
    danger: "bg-red-50 text-red-700",
  };
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1 rounded-full px-2.5 py-1 text-xs font-semibold",
        tones[tone],
        className
      )}
      {...props}
    />
  );
}

// ---- Form controls ----
// Labeled form field with hint or error text; a single input is wrapped in a <label>.
export function Field({ label, hint, children, required, error }) {
  const id = useId();
  const single = isValidElement(children) && (children.type === "input" || children.type === "textarea" || children.type === RangeSlider);
  const Tag = single ? "label" : "div";
  const group = single ? {} : { role: "group", "aria-labelledby": label ? `${id}-l` : undefined };
  return (
    <Tag className="block" {...group}>
      {label && <div id={`${id}-l`} className="mb-1.5 text-sm font-semibold text-ink">{label}{required && <span className="ml-0.5 text-accent" title="Required">*</span>}</div>}
      {children}
      {error ? <div className="mt-1.5 text-xs font-medium text-red-600">{error}</div>
        : hint && <div className="mt-1.5 text-xs text-ink-faint">{hint}</div>}
    </Tag>
  );
}

// Custom dropdown built on <details>, filled from <option> children; calls onChange with
// an event-like { target: { value } } object.
export function Select({ className, value, onChange, children, "aria-label": ariaLabel }) {
  const ref = useRef(null);
  const opts = Children.toArray(children).filter((c) => isValidElement(c) && c.type === "option")
    .map((c) => ({ value: String(c.props.value ?? ""), label: c.props.children, disabled: !!c.props.disabled }));
  const cur = opts.find((o) => o.value === String(value ?? "")) || opts[0];

  useEffect(() => {
    const close = (e) => {
      const el = ref.current;
      if (el?.open && (e.type === "keydown" ? e.key === "Escape" : !el.contains(e.target))) el.open = false;
    };
    document.addEventListener("mousedown", close);
    document.addEventListener("keydown", close);
    return () => { document.removeEventListener("mousedown", close); document.removeEventListener("keydown", close); };
  }, []);
  const pick = (o) => {
    if (o.disabled) return;
    if (ref.current) ref.current.open = false;
    if (o.value !== String(value ?? "")) onChange?.({ target: { value: o.value } });
  };
  return (
    <details ref={ref} className={cn("group relative h-10 w-full", className)}>
      <summary aria-label={ariaLabel}
        className="flex h-full cursor-pointer list-none items-center gap-2 rounded-xl border border-slate-300 bg-white px-3 text-sm text-ink outline-none transition hover:border-brand/40 focus-visible:border-brand focus-visible:ring-2 focus-visible:ring-brand/25 group-open:border-brand group-open:ring-2 group-open:ring-brand/25 [&::-webkit-details-marker]:hidden">
        <span className="min-w-0 flex-1 truncate">{cur?.label}</span>
        <ChevronDown size={16} className="shrink-0 text-ink-faint transition-transform group-open:rotate-180" />
      </summary>
      <ul role="listbox" className="absolute left-0 right-0 z-50 mt-1.5 max-h-72 overflow-auto rounded-xl border border-slate-200 bg-white p-1 shadow-lg">
        {opts.map((o) => {
          const sel = o === cur;
          return (
            <li key={o.value} role="option" aria-selected={sel} aria-disabled={o.disabled} tabIndex={o.disabled ? -1 : 0}
              onClick={() => pick(o)} onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(o); } }}
              className={cn("flex cursor-pointer items-center gap-2 rounded-lg px-3 py-2 text-sm outline-none transition",
                o.disabled ? "cursor-not-allowed text-ink-faint" : sel ? "bg-brand-50 font-semibold text-brand-700" : "text-ink hover:bg-slate-50 focus:bg-slate-50")}>
              <span className="min-w-0 flex-1 truncate">{o.label}</span>
              {sel && <Check size={14} className="shrink-0" />}
            </li>
          );
        })}
      </ul>
    </details>
  );
}

// Selectable card with a radio-style check, optional icon, badge and side content.
export function ChoiceCard({ selected, title, blurb, badge, badgeTone = "ok", onClick, icon, aside, children }) {
  return (
    <button
      onClick={onClick}
      className={cn(
        "group flex w-full cursor-pointer items-center gap-3 rounded-xl border p-4 text-left transition-all duration-200 hover:-translate-y-0.5 hover:shadow-card",
        selected
          ? "border-brand bg-brand-50/60 ring-2 ring-brand/25"
          : "border-slate-200 bg-white hover:border-brand/40 hover:bg-slate-50"
      )}
    >
      <span
        className={cn(
          "flex h-5 w-5 shrink-0 items-center justify-center rounded-full border-2 transition-colors duration-200",
          selected ? "border-brand bg-brand text-white" : "border-slate-300 group-hover:border-brand/50"
        )}
      >
        {selected && <Check size={13} strokeWidth={3} />}
      </span>
      {icon && (
        <span className={cn(
          "flex h-9 w-9 shrink-0 items-center justify-center rounded-lg transition-colors duration-200",
          selected ? "bg-brand text-white" : "bg-slate-100 text-brand-700 group-hover:bg-brand-100"
        )}>{icon}</span>
      )}
      <span className="flex-1">
        <span className="flex items-center gap-2 font-semibold text-ink">
          {title}
          {badge && <Badge tone={badgeTone}>{badge}</Badge>}
        </span>
        {blurb && <span className="mt-0.5 block text-sm text-ink-soft">{blurb}</span>}
        {children}
      </span>
      {aside && <span className="ml-auto shrink-0">{aside}</span>}
    </button>
  );
}

// ---- Tabs, toggles and tiles ----
// Folder-style tabs attached to a content panel.
export function FolderTabs({ tabs, value, onChange, children, className, scroll = false, align = "start", panelClassName, ...rest }) {
  const end = align === "end";
  return (
    <div className={className} {...rest}>
      <div className={cn("flex items-end gap-1", end && "justify-end", scroll ? "scroll-x flex-nowrap pb-px" : "flex-wrap")}>
        {tabs.map(([id, label, Icon]) => {
          const on = value === id;
          return (
            <button key={id} data-tab={id} onClick={() => onChange(id)}
              className={cn(
                "group relative flex shrink-0 items-center gap-1.5 rounded-t-xl px-4 text-sm transition-all duration-200 ease-[cubic-bezier(.34,1.4,.5,1)]",
                on
                  ? "z-10 -mb-px h-10 border border-b-white border-slate-200 bg-white font-semibold text-brand-700 shadow-[0_-5px_14px_-7px_rgba(15,23,42,.22)]"
                  : "h-9 bg-slate-100 font-medium text-ink-soft hover:h-[38px] hover:bg-slate-200/70 hover:text-brand-700"
              )}>
              {Icon && <Icon size={14} className={on ? "text-brand" : "text-ink-faint transition-colors group-hover:text-brand"} />}
              {label}
            </button>
          );
        })}
      </div>
      <div className={cn("relative z-0 rounded-b-2xl border border-slate-200 bg-white p-5 shadow-card sm:p-6", end ? "rounded-tl-2xl" : "rounded-tr-2xl", panelClassName)}>
        {children}
      </div>
    </div>
  );
}

// Pill-shaped toggle button.
export function Toggle({ selected, children, onClick }) {
  return (
    <button
      onClick={onClick}
      className={cn(
        "cursor-pointer rounded-xl border px-3 py-2 text-sm font-medium transition-all duration-200 active:scale-[.97]",
        selected
          ? "border-brand/40 bg-gradient-to-b from-brand-500 to-brand-600 text-white shadow-glow"
          : "border-slate-300 bg-white/80 text-ink-soft hover:border-brand/40 hover:text-brand-700"
      )}
    >
      {children}
    </button>
  );
}

// Stat tile with a label, an animated numeric value and an optional subtitle and info tip.
export function Tile({ label, value, sub, tone = "brand", info }) {
  const rings = {
    brand: "from-brand-50 to-white",
    accent: "from-accent-soft to-white",
  };
  return (
    <Card className={cn("stat-tile hover-lift bg-gradient-to-br p-4", rings[tone])}>
      <div className="flex items-center gap-1 text-xs font-semibold uppercase tracking-wide text-ink-faint">
        {label}{info && <InfoTip side="bottom" w={280}>{info}</InfoTip>}
      </div>
      <div className="tnum mt-1 font-display text-3xl font-bold text-ink">
        {(() => {
          const s = String(value);
          if (s === "" || isNaN(Number(s))) return value;
          const decimals = s.includes(".") ? (s.split(".")[1] || "").length : 0;
          return <AnimatedNumber value={Number(s)} decimals={decimals} />;
        })()}
      </div>
      {sub && <div className="tnum mt-0.5 text-xs text-ink-soft">{sub}</div>}
    </Card>
  );
}

// ---- Tooltips and chips ----
// "i" icon that shows a tooltip on hover or focus, placed in a portal and kept inside the viewport.
export function InfoTip({ children, text, side = "top", w = 260, icon = "i" }) {
  const ref = useRef(null);
  const [pos, setPos] = useState(null);
  const place = () => {
    const el = ref.current;
    if (!el || typeof window === "undefined") return;
    const r = el.getBoundingClientRect();
    const vw = window.innerWidth;
    const width = Math.min(w, vw - 24);
    let left = r.left + r.width / 2 - width / 2;
    left = Math.max(12, Math.min(left, vw - width - 12));
    setPos({ left, width, top: r.top, bottom: r.bottom, below: side === "bottom" });
  };
  const hide = () => setPos(null);
  return (
    <span ref={ref} tabIndex={0} aria-label={typeof text === "string" ? text : "More information"}
      className="group relative inline-flex cursor-help items-center gap-1 align-middle outline-none"
      onMouseEnter={place} onMouseLeave={hide} onFocus={place} onBlur={hide}>
      {text && <span className="text-xs font-medium text-ink-faint">{text}</span>}
      <span aria-hidden
        className="grid h-4 w-4 shrink-0 place-items-center rounded-full border border-slate-300 text-[9px] font-bold leading-none text-ink-faint transition group-hover:border-brand group-hover:bg-brand group-hover:text-white group-focus-within:border-brand">
        {icon}
      </span>
      {pos && typeof document !== "undefined" && createPortal(
        <span role="tooltip"
          style={{
            position: "fixed", left: pos.left, width: pos.width, zIndex: 90,
            ...(pos.below ? { top: pos.bottom + 8 } : { top: pos.top - 8, transform: "translateY(-100%)" }),
          }}
          className="pointer-events-none rounded-lg border border-slate-200 bg-white p-3 text-left text-xs font-normal normal-case leading-relaxed tracking-normal text-ink-soft shadow-xl">
          {children}
        </span>,
        document.body
      )}
    </span>
  );
}

// Status chip: green when ok, amber otherwise.
export function StatChip({ ok = true, children }) {
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-semibold",
        ok ? "bg-emerald-50 text-emerald-700" : "bg-accent-soft text-accent"
      )}
    >
      {children}
    </span>
  );
}
