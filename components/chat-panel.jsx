"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import "katex/dist/katex.min.css";
import { HelpCircle, ChevronDown, ChevronRight, Search, X, Send, KeyRound, ShieldCheck, Trash2, LogIn, CheckCircle2, Paperclip, Check, Copy, Pencil, Minus, Lock, Image as ImageIcon, FileText } from "lucide-react";
import { PROVIDERS, listModels, streamChat, openRouterConnect, checkKey, defaultModel, GEMINI_NOT_CHAT, rankModels, probeModel, isOnThisComputer } from "@/lib/llm";
import { GUIDES } from "@/lib/llm-guide";
import { chatSystem, buildGroups, defaultKeys, itemKeys, itemDefaults, groupKeys, chosenParts, composeContext, buildMessage, estimateTokens, asksHowTo } from "@/lib/chat-context";
import { figureToCanvas } from "@/lib/export";
import { Tour } from "@/components/tour";
import { asset } from "@/lib/base-path";

const store = {
  get(k, d) { try { const v = localStorage.getItem(k); return v == null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { v == null ? localStorage.removeItem(k) : localStorage.setItem(k, JSON.stringify(v)); } catch { } },
};

const BADGE_CLS = { Easiest: "bg-emerald-50 text-emerald-700", Free: "bg-sky-50 text-sky-700", Private: "bg-violet-50 text-violet-700" };
const LOCAL_SERVERS = [["LM Studio", "http://localhost:1235/v1"]];

const SUGGESTIONS = [
  { q: "Can I trust my model?", needs: "results" },
  { q: "What are my strongest biomarkers?", needs: "results" },
  { q: "Do the extra features add value?", needs: "results", sets: true },
  { q: "Help me write the Methods.", needs: "results", keys: ["report:methods:text", "report:references:text", "report:tripod:text"] },
  { q: "Is my data quality good enough?" },
  { q: "Explain the attached plots.", images: true },
];

function MsgActions({ text, onEdit, meta }) {
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    try { await navigator.clipboard.writeText(text); setCopied(true); setTimeout(() => setCopied(false), 1500); } catch { setCopied(false); }
  };
  const btn = "grid h-7 w-7 place-items-center rounded-md text-ink-faint hover:bg-slate-100 hover:text-ink";
  return (
    <div className="mt-0.5 flex items-center gap-0.5">
      {meta && <span className="mr-1.5 text-[11px] text-ink-faint">{meta}</span>}
      <span className="flex gap-0.5 transition-opacity focus-within:opacity-100 sm:opacity-0 sm:group-hover/msg:opacity-100">
      <button onClick={copy} title={copied ? "Copied" : "Copy"} aria-label="Copy message" className={btn}>{copied ? <Check size={14} /> : <Copy size={14} />}</button>
      {onEdit && <button onClick={onEdit} title="Edit" aria-label="Edit message" className={btn}><Pencil size={14} /></button>}
      </span>
    </div>
  );
}

function CodeBlock({ code, lang }) {
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    try { await navigator.clipboard.writeText(code); setCopied(true); setTimeout(() => setCopied(false), 1500); } catch { setCopied(false); }
  };
  return (
    <div className="overflow-hidden rounded-lg border border-slate-300 bg-slate-900">
      <div className="flex items-center justify-between border-b border-slate-700 px-2.5 py-1 text-[11px] text-slate-300">
        <span className="font-mono">{lang || "code"}</span>
        <button onClick={copy} className="rounded px-1.5 py-0.5 font-semibold hover:bg-slate-700">{copied ? "Copied" : "Copy"}</button>
      </div>
      <pre className="overflow-x-auto p-2.5 font-mono text-[12px] leading-relaxed text-slate-100 [font-variant-ligatures:none]"><code>{code}</code></pre>
    </div>
  );
}

const MD_COMPONENTS = {
  a: ({ node, ...props }) => <a {...props} target="_blank" rel="noopener noreferrer" className="font-medium text-brand-700 underline decoration-brand/40 underline-offset-2 hover:decoration-brand" />,
  p: ({ node, ...props }) => <p {...props} />,
  h1: ({ node, ...props }) => <div {...props} className="mt-2 text-base font-bold text-ink" />,
  h2: ({ node, ...props }) => <div {...props} className="mt-2 font-bold text-ink" />,
  h3: ({ node, ...props }) => <div {...props} className="mt-2 font-semibold text-ink" />,
  h4: ({ node, ...props }) => <div {...props} className="mt-2 font-semibold text-ink" />,
  ul: ({ node, ...props }) => <ul {...props} className="ml-5 list-disc space-y-0.5" />,
  ol: ({ node, ...props }) => <ol {...props} className="ml-5 list-decimal space-y-0.5" />,
  blockquote: ({ node, ...props }) => <blockquote {...props} className="border-l-2 border-slate-300 pl-3 text-ink-soft" />,
  hr: () => <hr className="my-2 border-slate-200" />,
  table: ({ node, ...props }) => <div className="overflow-x-auto rounded-lg border border-slate-200 bg-white"><table {...props} className="w-full text-left text-xs" /></div>,
  thead: ({ node, ...props }) => <thead {...props} className="bg-slate-50 text-ink" />,
  th: ({ node, ...props }) => <th {...props} className="whitespace-nowrap border-b border-slate-200 px-2 py-1.5 font-semibold" />,
  td: ({ node, ...props }) => <td {...props} className="border-b border-slate-100 px-2 py-1.5 align-top" />,
  pre: ({ node, children }) => {
    const c = Array.isArray(children) ? children[0] : children;
    const lang = /language-([\w+-]+)/.exec(c?.props?.className || "")?.[1];
    const code = String(c?.props?.children ?? "").replace(/\n$/, "");
    return <CodeBlock code={code} lang={lang} />;
  },
  code: ({ node, className, children, ...props }) => <code {...props} className={className || "rounded bg-white/70 px-1 font-mono text-[12px] [font-variant-ligatures:none]"}>{children}</code>,
};

function normalizeMath(text) {
  return text.split(/(```[\s\S]*?(?:```|$))/).map((seg, i) => (i % 2 ? seg : seg
    .replace(/\\\[([\s\S]+?)\\\]/g, (_, m) => `\n$$\n${m.trim()}\n$$\n`)
    .replace(/\\\(([\s\S]+?)\\\)/g, (_, m) => `$${m.trim()}$`)
    .replace(/^[ \t]*\$\$([^\n]+?)\$\$[ \t]*$/gm, (_, m) => `$$\n${m.trim()}\n$$`))).join("");
}

function Markdown({ text }) {
  return (
    <div className="chat-md space-y-1.5 break-words [&_.katex-display]:overflow-x-auto [&_.katex-display]:py-1">
      <ReactMarkdown remarkPlugins={[remarkGfm, remarkMath]} rehypePlugins={[rehypeKatex]} components={MD_COMPONENTS}>{normalizeMath(text)}</ReactMarkdown>
    </div>
  );
}

function OffscreenFigure({ part, onDone }) {
  const ref = useRef(null);
  useEffect(() => {
    let live = true;
    const t = setTimeout(async () => {
      try {
        const canvas = await figureToCanvas(ref.current, { title: part.caption.split(". ")[0], wIn: 7, dpi: 130, titleSize: 16, bg: "#ffffff" });
        if (live) onDone(part.cacheKey, canvas.toDataURL("image/jpeg", 0.85));
      } catch { if (live) onDone(part.cacheKey, null); }
    }, 80);
    return () => { live = false; clearTimeout(t); };
  }, []);
  return <div ref={ref} style={{ width: 900 }}>{part.fig.node}</div>;
}

function Box({ state, small = false }) {
  return (
    <span className={`grid shrink-0 place-items-center border ${small ? "h-4 w-4 rounded" : "h-5 w-5 rounded-md"} ${state !== "off" ? "border-brand bg-brand text-white" : "border-slate-300 bg-white"}`}>
      {state === "on" && <Check size={small ? 11 : 13} strokeWidth={3} />}
      {state === "some" && <Minus size={small ? 11 : 13} strokeWidth={3} />}
    </span>
  );
}
const stateOf = (keys, on) => { const n = keys.filter((k) => on.has(k)).length; return n === 0 ? "off" : n === keys.length ? "on" : "some"; };

export function ChatPanel({ open, onClose, getSources, sourcesKey = "", page = "", running = false, getAppGuide, getInterpretGuide, about = "" }) {
  const [provider, setProvider] = useState(() => store.get("eom-llm-provider", "openrouter"));
  const [models, setModels] = useState({});
  const [model, setModel] = useState(() => store.get("eom-llm-model", {}));
  const [baseUrl, setBaseUrl] = useState(() => store.get("eom-llm-baseurl", ""));
  const [remember, setRemember] = useState(() => store.get("eom-llm-remember", false));
  const [keys, setKeys] = useState(() => (store.get("eom-llm-remember", false) ? store.get("eom-llm-keys", {}) : {}));
  const host = (() => { try { return new URL(baseUrl).host; } catch { return ""; } })();
  const onThisComputer = provider === "compatible" && isOnThisComputer(baseUrl);
  const [approved, setApproved] = useState(() => store.get("eom-approved-servers", []));
  useEffect(() => { store.set("eom-approved-servers", approved.length ? approved : null); }, [approved]);
  const approvedServer = provider === "compatible" && !onThisComputer && !!host && approved.includes(host);
  const local = onThisComputer || approvedServer;
  const [confirmApprove, setConfirmApprove] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(true);
  const [modelState, setModelState] = useState({ status: "idle" });
  const [connectState, setConnectState] = useState(null);
  const [keyState, setKeyState] = useState({ status: "idle" });
  const [probe, setProbe] = useState({ status: "idle", results: [] });
  const [dropOpen, setDropOpen] = useState(false);
  const dropOpenRef = useRef(false);
  dropOpenRef.current = dropOpen;
  const dropRef = useRef(null);
  useEffect(() => {
    if (!dropOpen) return undefined;
    requestAnimationFrame(() => dropRef.current?.lastElementChild?.scrollIntoView({ block: "nearest" }));
    const close = (e) => { if (dropRef.current && !dropRef.current.contains(e.target)) setDropOpen(false); };
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, [dropOpen]);
  const probeStop = useRef(false);
  const [guide, setGuide] = useState(null);

  const [shareOpen, setShareOpen] = useState(false);
  const [tourOpen, setTourOpen] = useState(false);
  const tourOpenRef = useRef(false);
  tourOpenRef.current = tourOpen;
  const closeTour = useCallback(() => setTourOpen(false), []);
  const [zoom, setZoom] = useState(null);

  const [msgs, setMsgs] = useState([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const lastSent = useRef({ text: null });
  const sentImages = useRef(new Set());
  const abortRef = useRef(null);
  const listRef = useRef(null);

  const prov = PROVIDERS.find((p) => p.id === provider) || PROVIDERS[0];
  const apiKey = keys[provider] || "";
  const curModel = model[provider] ?? prov.defaultModel;
  const [textOnly, setTextOnly] = useState(() => store.get("eom-llm-textonly", {}));
  useEffect(() => { store.set("eom-llm-textonly", textOnly); }, [textOnly]);
  const canSee = (m) => prov.images && !textOnly[`${provider}|${m}`];
  const probeFull = async (m) => {
    const r = await probeModel({ provider, apiKey, model: m, baseUrl });
    if (r.status !== "ok" || !prov.images) return r;
    const ri = await probeModel({ provider, apiKey, model: m, baseUrl, image: true });
    const textOnlyModel = ri.status === "error";
    if (ri.status === "ok" || textOnlyModel) setTextOnly((t) => { const n = { ...t }; const k = `${provider}|${m}`; if (textOnlyModel) n[k] = true; else delete n[k]; return n; });
    return textOnlyModel ? { status: "text_only", message: `Reads text only, so plots are not sent. ${ri.message || ""}`.trim() } : r;
  };
  const ready = curModel && (apiKey || provider === "compatible") && (!prov.needsUrl || baseUrl);

  useEffect(() => { store.set("eom-llm-provider", provider); }, [provider]);
  useEffect(() => { store.set("eom-llm-model", model); }, [model]);
  useEffect(() => { store.set("eom-llm-baseurl", baseUrl); }, [baseUrl]);
  useEffect(() => { store.set("eom-llm-remember", remember); store.set("eom-llm-keys", remember ? keys : null); }, [remember, keys]);
  useEffect(() => { if (ready && msgs.length === 0) setSettingsOpen(false); }, []);

  const [src, setSrc] = useState(null);
  const getSourcesRef = useRef(getSources);
  getSourcesRef.current = getSources;
  const refreshSources = useCallback(() => { try { setSrc(getSourcesRef.current ? getSourcesRef.current(local) : null); } catch { setSrc(null); } }, [local]);
  useEffect(() => { if (open) refreshSources(); }, [open, refreshSources, sourcesKey]);
  const groups = useMemo(() => buildGroups(src), [src]);
  const [on, setOn] = useState(() => new Set());
  const seen = useRef(new Set());
  useEffect(() => {
    const defs = new Set(defaultKeys(groups));
    const fresh = groups.flatMap(groupKeys).filter((k) => !seen.current.has(k));
    if (!fresh.length) return;
    fresh.forEach((k) => seen.current.add(k));
    setOn((o) => new Set([...o, ...fresh.filter((k) => defs.has(k))]));
  }, [groups]);
  const [chosenModels, setChosenModels] = useState(null);
  const modelNames = useMemo(() => (src?.models || []).map((m) => m.name).filter((n) => !chosenModels || chosenModels.includes(n)), [src, chosenModels]);
  const parts = useMemo(() => chosenParts(groups, on, { local, modelNames }), [groups, on, local, modelNames]);
  const contextText = useMemo(() => composeContext(parts, modelNames), [parts, modelNames]);
  const plotParts = useMemo(() => (canSee(curModel) ? parts.filter((p) => p.kind === "plot").map((p) => ({ ...p, cacheKey: `${p.key}|${src?.sig}|${modelNames.join(",")}` })) : []), [parts, canSee(curModel), src, modelNames]);

  const [images, setImages] = useState({});
  const [rendering, setRendering] = useState([]);
  useEffect(() => {
    if (shareOpen) return;
    const need = plotParts.filter((p) => !(p.cacheKey in images) && !rendering.some((r) => r.cacheKey === p.cacheKey));
    if (need.length) setRendering((r) => [...r, ...need]);
  }, [plotParts, shareOpen, images]);
  const figDone = (cacheKey, dataUrl) => {
    setImages((m) => ({ ...m, [cacheKey]: dataUrl }));
    setRendering((r) => r.filter((x) => x.cacheKey !== cacheKey));
  };
  const toSend = plotParts.filter((p) => images[p.cacheKey] && !sentImages.current.has(p.cacheKey));
  const tokens = estimateTokens(contextText && contextText !== lastSent.current.text ? contextText : "", toSend.length);

  useEffect(() => { listRef.current?.scrollTo({ top: listRef.current.scrollHeight }); }, [msgs]);
  useEffect(() => {
    if (!open) return undefined;
    const esc = (e) => {
      if (e.key !== "Escape" || e.defaultPrevented) return;
      if (tourOpenRef.current) { setTourOpen(false); return; }
      if (dropOpenRef.current) { setDropOpen(false); return; }
      onClose();
    };
    document.addEventListener("keydown", esc);
    return () => document.removeEventListener("keydown", esc);
  }, [open, onClose]);

  const [localErr, setLocalErr] = useState(false);
  const isLocalDown = (e) => provider === "compatible" && e?.code === "network";
  const loadModels = async (silent = false) => {
    setModelState({ status: "loading" });
    try {
      const list = await listModels({ provider, apiKey, baseUrl });
      setModels((m) => ({ ...m, [provider]: list }));
      setModelState({ status: "done", n: list.length });
      setLocalErr(false);
      const cur = model[provider];
      if (list.length && (!cur || (provider === "gemini" && GEMINI_NOT_CHAT.test(cur)))) setModel((m) => ({ ...m, [provider]: defaultModel(provider, list) }));
    } catch (e) {
      if (isLocalDown(e)) { setLocalErr(true); setModelState({ status: "idle" }); return; }
      setModelState(silent ? { status: "idle" } : { status: "error", error: e.message });
    }
  };
  useEffect(() => {
    if (!open || models[provider]) return undefined;
    if (provider !== "openrouter" && !apiKey && provider !== "compatible") return undefined;
    if (provider === "compatible" && !baseUrl) return undefined;
    const t = setTimeout(() => loadModels(provider === "openrouter"), 600);
    return () => clearTimeout(t);
  }, [open, provider, apiKey, baseUrl]);

  const testKey = async () => {
    setKeyState({ status: "loading" });
    try { setKeyState({ status: "ok", text: await checkKey({ provider, apiKey, baseUrl }) }); setLocalErr(false); if (provider !== "openrouter") loadModels(true); }
    catch (e) { if (isLocalDown(e)) { setLocalErr(true); setKeyState({ status: "idle" }); } else setKeyState({ status: "error", text: e.message }); }
  };
  const findModels = async (more = false) => {
    probeStop.current = false;
    setDropOpen(true);
    setSettingsOpen(true);
    let list = models[provider];
    if (!more) setProbe({ status: "running", results: [], note: "Loading the model list…" });
    try {
      if (!list) { list = await listModels({ provider, apiKey, baseUrl }); setModels((m) => ({ ...m, [provider]: list })); }
    } catch (e) {
      if (isLocalDown(e)) { setLocalErr(true); setProbe({ status: "idle", results: [] }); return; }
      setProbe({ status: "done", results: [], note: e.message }); return;
    }
    const ranked = rankModels(provider, list);
    const prev = more ? probe.results.filter((r) => r.status !== "skipped") : [];
    const done = new Set(prev.map((r) => r.model));
    const cands = ranked.filter((m) => !done.has(m)).slice(0, 10);
    if (!cands.length) { setProbe({ status: "done", results: prev, remaining: 0, note: prev.length ? "All chat models have been tested." : "No chat models found for this key." }); return; }
    const results = [...prev, ...cands.map((m) => ({ model: m, status: "queued" }))];
    setProbe({ status: "running", results: [...results] });
    let working = prev.filter((r) => ["ok", "text_only"].includes(r.status)).length;
    let found = 0;
    const hadModel = working > 0;
    let picked = "";
    for (let i = prev.length; i < results.length; i++) {
      if (probeStop.current) break;
      results[i] = { model: results[i].model, status: "testing" };
      setProbe({ status: "running", results: [...results] });
      const r = await probeFull(results[i].model);
      results[i] = { model: results[i].model, ...r };
      setProbe({ status: "running", results: [...results] });
      if (r.status === "bad_key") break;
      if (["ok", "text_only"].includes(r.status)) { working += 1; found += 1; if (!hadModel && !picked && r.status === "ok") { picked = results[i].model; setModel((m) => ({ ...m, [provider]: picked })); } }
      if (found >= 5) break;
    }
    if (!hadModel && !picked) { const t = results.find((r) => r.status === "text_only"); if (t) setModel((m) => ({ ...m, [provider]: t.model })); }
    results.forEach((r) => { if (r.status === "queued" || r.status === "testing") r.status = "skipped"; });
    const tested = new Set(results.filter((r) => r.status !== "skipped").map((r) => r.model));
    const remaining = ranked.filter((m) => !tested.has(m)).length;
    setProbe({
      status: "done", results: [...results], remaining,
      note: results.some((r) => r.status === "bad_key") ? "The key was rejected." : working ? `${working} working model${working > 1 ? "s" : ""} found${hadModel ? "" : ". The first is selected"}. Click a working model to use it.` : "No tested model answered. See the reasons below.",
    });
  };
  const testOne = async (m) => {
    if (!m) return;
    const put = (r) => setProbe((p) => {
      const has = p.results.some((x) => x.model === m);
      return { ...p, results: has ? p.results.map((x) => (x.model === m ? { model: m, ...r } : x)) : [...p.results, { model: m, ...r }] };
    });
    put({ status: "testing" });
    put(await probeFull(m));
  };
  const pickProvider = (id) => { setProvider(id); setLocalErr(false); if (id === "compatible" && !baseUrl) setBaseUrl(LOCAL_SERVERS[0][1]); setProbe({ status: "idle", results: [] }); setModelState({ status: "idle" }); setConnectState(null); setKeyState({ status: "idle" }); };
  const connect = async () => {
    setConnectState("Waiting for OpenRouter sign-in…");
    try {
      const key = await openRouterConnect();
      setKeys((k) => ({ ...k, openrouter: key }));
      setConnectState("Connected to OpenRouter.");
    } catch (e) { setConnectState(e.message); }
  };

  const markModel = (m, r) => setProbe((p) => {
    const has = p.results.some((x) => x.model === m);
    return { ...p, results: has ? p.results.map((x) => (x.model === m ? { model: m, ...r } : x)) : [...p.results, { model: m, ...r }] };
  });
  const newText = contextText && contextText !== lastSent.current.text;
  const defaultQ = toSend.length && newText ? "Explain the attached plots together with the shared data." : toSend.length ? "Explain the attached plots." : newText ? "Review the shared data." : "";
  const send = async (text, useModel, opts = {}) => {
    const curModel = useModel || model[provider] || prov.defaultModel;
    if (useModel) setModel((x) => ({ ...x, [provider]: useModel }));
    const q = (text ?? input).trim() || defaultQ;
    if (!q || busy || !ready || rendering.length) return;
    setError(null);
    setBusy(true);
    setSettingsOpen(false);
    const base = opts.base ?? msgs;
    const ctxNow = contextText && contextText !== lastSent.current.text ? contextText : null;
    const imgs = opts.images ?? toSend.map((p) => ({ key: p.cacheKey, caption: p.caption, title: p.caption.split(". ")[0], dataUrl: images[p.cacheKey] }));
    const on1 = (g) => g.items.filter((it) => itemKeys(it).some((k) => on.has(k)));
    const avail = groups.filter((g) => !g.localOnly || local);
    const apiText = buildMessage({
      question: q,
      contextText: ctxNow,
      unchanged: !ctxNow && !!contextText && base.length > 0,
      page: page || "unknown",
      ai: approvedServer ? `an AI server at the user's institution (${host}) that the user approved for patient data. Patient-level data can be shared if the user ticks them` : local ? "Local AI on the user's own computer. Patient-level data can be shared if the user ticks them" : `cloud AI (${prov.label}). Patient IDs and per-patient values are never shared with cloud AI`,
      running,
      included: avail.flatMap((g) => on1(g).map((it) => (g.items.length > 1 ? `${g.title}: ${it.label}` : g.title))),
      notShared: avail.flatMap((g) => { const o = on1(g); return o.length ? g.items.filter((it) => !o.includes(it)).map((it) => `${g.title}: ${it.label}`) : [g.title]; }),
      notYet: src?.hasResults ? [] : ["Results", "LIME cases", "Report"],
      images: imgs,
      appGuide: asksHowTo(q) && getAppGuide ? getAppGuide() : "",
    });
    const userMsg = { role: "user", text: q, apiText, images: imgs, ctx: ctxNow };
    const history = [...base, userMsg];
    setMsgs([...history, { role: "assistant", text: "", pending: true }]);
    setInput("");
    if (ctxNow) lastSent.current.text = ctxNow;
    imgs.forEach((im) => sentImages.current.add(im.key));
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    let acc = "";
    const RETRY_MS = [3000, 8000];
    const wait = (ms) => new Promise((resolve, reject) => {
      const t = setTimeout(resolve, ms);
      ctrl.signal.addEventListener("abort", () => { clearTimeout(t); reject(Object.assign(new Error("Stopped."), { name: "AbortError" })); }, { once: true });
    });
    try {
      let out;
      for (let attempt = 0; ; attempt++) {
        try {
          out = await streamChat({
            provider, apiKey, model: curModel, baseUrl, system: chatSystem({ about, interpretGuide: getInterpretGuide?.() }), signal: ctrl.signal,
            messages: history.map((m) => ({ role: m.role, text: m.role === "user" ? m.apiText : m.text, images: m.images })),
            onText: (t) => { acc += t; setMsgs((ms) => { const c = [...ms]; c[c.length - 1] = { role: "assistant", text: acc, pending: true }; return c; }); },
          });
          break;
        } catch (err) {
          if (acc || ctrl.signal.aborted || !["busy", "network"].includes(err.code) || attempt >= RETRY_MS.length) throw err;
          for (let left = RETRY_MS[attempt] / 1000; left > 0; left--) {
            setMsgs((ms) => { const c = [...ms]; c[c.length - 1] = { role: "assistant", text: "", pending: true, retry: `${err.code === "busy" ? "Model busy" : "No reply"}, trying again in ${left} s (${attempt + 1}/${RETRY_MS.length})` }; return c; });
            await wait(1000);
          }
          setMsgs((ms) => { const c = [...ms]; c[c.length - 1] = { role: "assistant", text: "", pending: true }; return c; });
        }
      }
      setMsgs((ms) => { const c = [...ms]; c[c.length - 1] = { role: "assistant", text: acc || (out?.note ? "" : "(empty answer)"), note: out?.note, model: curModel }; return c; });
      if (probe.results.some((r) => r.model === curModel && !["ok", "text_only"].includes(r.status))) markModel(curModel, { status: "ok" });
    } catch (e) {
      const stopped = e?.name === "AbortError" || ctrl.signal.aborted;
      if (!acc && !stopped) {
        setMsgs((ms) => ms.slice(0, -2));
        setInput(q);
        imgs.forEach((im) => sentImages.current.delete(im.key));
        if (ctxNow) lastSent.current.text = [...base].reverse().find((m) => m.ctx)?.ctx ?? null;
      } else setMsgs((ms) => { const c = [...ms]; c[c.length - 1] = { role: "assistant", text: acc, note: stopped ? "Stopped." : null, model: curModel }; return c; });
      if (!stopped) setError({ text: e.message || String(e), code: e.code, model: curModel });
      if (!stopped && ["busy", "network"].includes(e.code)) markModel(curModel, { status: e.code, message: e.message });
    } finally { setBusy(false); abortRef.current = null; }
  };
  const [editing, setEditing] = useState(null);
  const resendEdit = (i, text) => {
    const q = text.trim();
    if (!q || busy) return;
    const base = msgs.slice(0, i);
    lastSent.current.text = [...base].reverse().find((m) => m.ctx)?.ctx ?? null;
    sentImages.current = new Set(base.flatMap((m) => (m.images || []).map((im) => im.key)));
    setEditing(null);
    setError(null);
    send(q, undefined, { base, images: msgs[i].images || [] });
  };
  const ask = (s) => {
    if (s.keys) setOn((o) => new Set([...o, ...s.keys]));
    setPendingQ(s.q);
  };
  const [pendingQ, setPendingQ] = useState(null);
  useEffect(() => {
    if (!pendingQ || rendering.length || busy) return;
    const q = pendingQ;
    setPendingQ(null);
    send(q);
  }, [pendingQ, rendering.length, busy, contextText]);

  const clear = () => { setMsgs([]); lastSent.current = { text: null }; sentImages.current = new Set(); setError(null); };
  const inputCls = "h-9 w-full rounded-lg border border-slate-300 bg-white px-3 text-sm outline-none focus:border-brand focus:ring-2 focus:ring-brand/25";
  const nOnItems = groups.filter((g) => !g.localOnly || local).reduce((s, g) => s + g.items.filter((it) => itemKeys(it).some((k) => on.has(k))).length, 0);
  const sizeDot = tokens < 8000 ? "bg-emerald-500" : tokens < 30000 ? "bg-amber-500" : "bg-red-500";

  if (!open) return null;
  return (
    <>
      <aside data-tour="chat-panel" className="fixed bottom-0 right-0 top-0 z-[70] flex w-full flex-col border-l border-slate-200 bg-white shadow-2xl sm:w-[max(420px,33.333vw)]" role="dialog" aria-label="Discuss with an AI model">
        <div className="flex items-center gap-2 border-b border-slate-200 px-4 py-3">
          <img src={asset("/omics-ai.png")} alt="" className="h-8 w-auto" />
          <div className="min-w-0 flex-1">
            <div className="text-base font-bold text-ink">Omics.AI</div>
            <div className="truncate text-xs text-ink-faint">Discuss your results with an AI model</div>
          </div>
          <button onClick={() => setTourOpen(true)} className="inline-flex items-center gap-1 rounded-lg px-2 py-1.5 text-xs font-semibold text-ink-soft hover:bg-slate-100"><HelpCircle size={14} /> Tutorial</button>
          {msgs.length > 0 && <button data-tour="chat-clear" onClick={clear} title="New conversation" aria-label="New conversation" className="grid h-8 w-8 place-items-center rounded-lg text-ink-soft hover:bg-slate-100"><Trash2 size={15} /></button>}
          <button onClick={onClose} aria-label="Close" className="grid h-8 w-8 place-items-center rounded-lg text-ink-soft hover:bg-slate-100"><X size={16} /></button>
        </div>

        {guide && <KeyGuide id={guide} onClose={() => setGuide(null)} onPick={(id) => { pickProvider(id); setGuide(null); setSettingsOpen(true); }} />}
        <details data-tour="chat-settings" open={settingsOpen} onToggle={(e) => setSettingsOpen(e.currentTarget.open)} className="group mx-4 mb-1 mt-3 shrink-0 overflow-hidden rounded-2xl border border-slate-200 bg-slate-50/70 shadow-sm">
          <summary className="flex cursor-pointer list-none items-center gap-2 px-4 py-2.5 text-sm text-ink transition hover:bg-slate-100/70 [&::-webkit-details-marker]:hidden">
            <KeyRound size={15} className="shrink-0 text-brand" />
            {ready && !settingsOpen
              ? <span className="min-w-0 flex-1 truncate"><b>{prov.label}</b> · <span className="font-mono text-xs">{curModel}</span></span>
              : <span className="flex-1 font-semibold">Model and API key</span>}
            {!ready && <span className="rounded-full bg-amber-50 px-2 py-0.5 text-[11px] font-semibold text-amber-700">Set up</span>}
            <span className="text-xs font-semibold text-brand-700">{settingsOpen ? "Done" : "Change"}</span>
          </summary>
          <div className="max-h-[42dvh] space-y-3 overflow-y-auto overscroll-contain border-t border-slate-200 bg-white px-4 pb-4 pt-3">
            <div>
              <div className="text-xs font-semibold text-ink">1. Provider</div>
              <div data-tour="chat-provider" className="mt-1 grid grid-cols-2 gap-1.5">
                {PROVIDERS.map((p) => (
                  <button key={p.id} onClick={() => pickProvider(p.id)} className={`rounded-lg border px-2.5 py-1.5 text-left transition ${provider === p.id ? "border-brand bg-brand-50" : "border-slate-200 hover:border-brand/40"}`}>
                    <span className="flex items-center gap-1 text-[13px] font-semibold text-ink">{p.label}{p.badge && <span className={`rounded px-1 text-[10px] font-semibold ${BADGE_CLS[p.badge] || ""}`}>{p.badge}</span>}</span>
                    <span className="block truncate text-[11px] text-ink-faint">{p.sub}</span>
                  </button>
                ))}
              </div>
            </div>
            {prov.needsUrl && (
              <div className="text-xs font-semibold text-ink">Server address
                <input value={baseUrl} onChange={(e) => { setBaseUrl(e.target.value); setLocalErr(false); setModels((m) => ({ ...m, compatible: undefined })); setProbe({ status: "idle", results: [] }); }} placeholder="http://localhost:1235/v1" aria-label="Server address" className={`${inputCls} mt-1 font-mono font-normal`} />
                {localErr
                  ? <div className="mt-1 text-xs font-normal text-red-600">Not connected to {baseUrl}. Start the server in LM Studio and allow CORS (<button onClick={() => setGuide("compatible")} className="font-semibold underline">setup guide</button>), check the address matches LM Studio, then <button onClick={() => loadModels(false)} className="font-semibold underline">try again</button>.</div>
                  : host && !onThisComputer
                    ? (
                      <div data-tour="chat-approve" className={`mt-2 rounded-lg border px-3 py-2 font-normal ${approvedServer ? "border-amber-300 bg-amber-50" : "border-slate-200 bg-slate-50"}`}>
                        {confirmApprove ? (
                          <>
                            <div className="text-xs font-semibold text-ink">Send patient data to {host}?</div>
                            <div className="mt-0.5 text-[11px] text-ink-soft">Patient IDs and per-patient values you tick in Attach will leave this computer and go to this server. Only confirm if your institution has approved it for patient data.</div>
                            <div className="mt-2 flex gap-2">
                              <button onClick={() => { setApproved((a) => [...new Set([...a, host])]); setConfirmApprove(false); }} className="rounded-lg bg-brand px-2.5 py-1 text-xs font-semibold text-white hover:opacity-90">Yes, it is approved</button>
                              <button onClick={() => setConfirmApprove(false)} className="rounded-lg px-2.5 py-1 text-xs font-semibold text-ink-soft hover:bg-white">Cancel</button>
                            </div>
                          </>
                        ) : (
                          <label className="flex cursor-pointer items-start gap-2">
                            <input type="checkbox" checked={approvedServer} onChange={(e) => (e.target.checked ? setConfirmApprove(true) : setApproved((a) => a.filter((x) => x !== host)))} className="mt-0.5 h-3.5 w-3.5 accent-[#1E40AF]" />
                            <span>
                              <span className="block text-xs font-semibold text-ink">This server is approved for patient data at my institution</span>
                              <span className="block text-[11px] text-ink-soft">{approvedServer
                                ? `Patient-level data can be attached and are sent to ${host}. Remembered for this address only.`
                                : "Not on this computer, so it is treated like a cloud AI: patient-level data cannot be attached."}</span>
                              {approvedServer && /^http:/i.test(baseUrl) && <span className="mt-0.5 block text-[11px] text-amber-800">This address uses http, so data are not encrypted on the network.</span>}
                            </span>
                          </label>
                        )}
                      </div>
                    )
                    : <div className="mt-1 text-[11px] font-normal text-ink-faint">Using your organization's AI or another local model server? Paste its address here and its key below (<button onClick={() => setGuide("compatible")} className="font-semibold underline">how</button>).</div>}
              </div>
            )}
            {prov.oauth && (
              <div className="flex flex-wrap items-center gap-2">
                <button onClick={connect} className="inline-flex items-center gap-1.5 rounded-lg bg-brand px-3 py-1.5 text-sm font-semibold text-white hover:opacity-90"><LogIn size={14} /> {apiKey ? "Reconnect" : "Connect with OpenRouter"}</button>
                <span className="text-xs text-ink-faint">or paste a key below</span>
                {connectState && <div className="w-full text-xs text-ink-soft">{connectState}</div>}
              </div>
            )}
            <label data-tour="chat-key" className="block text-xs font-semibold text-ink">2. API key{provider === "compatible" ? " (optional)" : ""}
              <div className="mt-1 flex gap-2">
                <input type="password" autoComplete="off" value={apiKey} onChange={(e) => { setKeys((k) => ({ ...k, [provider]: e.target.value.trim() })); setKeyState({ status: "idle" }); if (provider !== "openrouter") { setModels((m) => ({ ...m, [provider]: undefined })); setModelState({ status: "idle" }); setProbe({ status: "idle", results: [] }); } }} placeholder={prov.keyHint} className={`${inputCls} font-mono`} />
                <button onClick={testKey} disabled={(!apiKey && provider !== "compatible") || keyState.status === "loading"} className="shrink-0 rounded-lg border border-slate-300 px-2.5 text-xs font-semibold text-ink-soft hover:bg-slate-50 disabled:opacity-50">{keyState.status === "loading" ? "Checking…" : "Check key"}</button>
              </div>
            </label>
            {keyState.status === "ok" && <div className="flex items-start gap-1 text-xs text-emerald-700"><CheckCircle2 size={13} className="mt-0.5 shrink-0" /> {keyState.text}</div>}
            {keyState.status === "error" && <div className="text-xs text-red-600">{keyState.text}</div>}
            <button onClick={() => setGuide(provider)} className="block text-left text-xs text-brand-700 hover:underline">{provider === "compatible" ? "How to set up Local AI: step-by-step guide" : `No ${prov.label} key yet? Step-by-step guide`}</button>
            <label className="flex items-center gap-2 text-xs text-ink-soft">
              <input type="checkbox" checked={remember} onChange={(e) => setRemember(e.target.checked)} className="h-3.5 w-3.5 accent-[#1E40AF]" />
              Remember keys on this device (stored in this browser only)
            </label>
            <div ref={dropRef} data-tour="chat-model">
              <div className="text-xs font-semibold text-ink">3. Model</div>
              <div className="mt-1 flex gap-2">
                <div className="relative min-w-0 flex-1">
                  <Search size={13} className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-ink-faint" />
                  <input value={curModel} onFocus={() => setDropOpen(true)} onKeyDown={(e) => { if (e.key === "Escape" && dropOpen) { e.preventDefault(); setDropOpen(false); } }}
                    onChange={(e) => { setModel((m) => ({ ...m, [provider]: e.target.value.trim() })); setDropOpen(true); }}
                    placeholder={models[provider]?.length ? `Search ${models[provider].length} models` : "Type a model name"} className={`${inputCls} pl-8 pr-8 font-mono`} />
                  <button onClick={() => setDropOpen((v) => !v)} aria-label={dropOpen ? "Close the model list" : "Open the model list"} className="absolute right-1.5 top-1/2 grid h-6 w-6 -translate-y-1/2 place-items-center rounded text-ink-faint hover:bg-slate-100">
                    <ChevronDown size={15} className={`transition-transform ${dropOpen ? "rotate-180" : ""}`} />
                  </button>
                </div>
                <button onClick={() => testOne(curModel)} disabled={!curModel || (!apiKey && provider !== "compatible") || probe.results.some((r) => r.model === curModel && r.status === "testing")} title="Send a one-word test to this model"
                  className="shrink-0 rounded-lg border border-slate-300 px-2.5 text-xs font-semibold text-ink-soft hover:bg-slate-50 disabled:opacity-50">Test</button>
              </div>
              {dropOpen && (() => {
                const tested = new Map(probe.results.map((r) => [r.model, r]));
                const all = [...new Set([...(models[provider] ? rankModels(provider, models[provider]) : []), ...probe.results.map((r) => r.model)])];
                const q = all.includes(curModel) ? "" : (curModel || "").trim().toLowerCase();
                const hits = q ? all.filter((m) => m.toLowerCase().includes(q)) : all;
                const shown = hits.slice(0, 80);
                return (
                  <div className="mt-1 rounded-lg border border-slate-200 bg-white shadow-lg">
                    <div className="border-b border-slate-100 px-2.5 py-1 text-[11px] text-ink-faint">
                      {!all.length ? (modelState.status === "loading" ? "Loading the model list…" : "No model list yet. Enter your key first.") : q ? `${hits.length} of ${all.length} models match “${curModel}”` : `${all.length} models`}
                    </div>
                    <div className="max-h-60 overflow-y-auto">
                      {shown.map((m) => {
                        const r = tested.get(m);
                        return (
                          <div key={m} title={r?.message || ""} className={`flex items-center gap-2 border-b border-slate-100 px-2.5 py-1 text-xs last:border-0 ${curModel === m ? "bg-brand-50/70" : "hover:bg-slate-50"}`}>
                            <button onClick={() => { setModel((x) => ({ ...x, [provider]: m })); setDropOpen(false); }} className="min-w-0 flex-1 truncate py-0.5 text-left font-mono text-ink">{m}</button>
                            {r && r.status !== "skipped" && <ProbeBadge status={r.status} />}
                            <button onClick={() => testOne(m)} disabled={probe.status === "running" || r?.status === "testing"} className="shrink-0 rounded border border-slate-300 px-1.5 py-0.5 text-[11px] font-semibold text-ink-soft hover:border-brand/40 hover:text-brand-700 disabled:opacity-40">{r && r.status !== "skipped" && r.status !== "testing" ? "Test again" : "Test"}</button>
                          </div>
                        );
                      })}
                      {all.length > 0 && !hits.length && <div className="px-2.5 py-2 text-xs text-ink-faint">No model matches. You can still use the name you typed.</div>}
                      {hits.length > shown.length && <div className="px-2.5 py-1.5 text-[11px] text-ink-faint">{hits.length - shown.length} more. Keep typing to narrow the list.</div>}
                    </div>
                  </div>
                );
              })()}
            </div>
            {(() => {
              const anyTested = probe.results.some((r) => !["queued", "skipped"].includes(r.status));
              const canContinue = probe.status === "done" && anyTested && probe.remaining > 0 && !probe.results.some((r) => r.status === "bad_key");
              const label = probe.status === "running" ? "Stop testing" : canContinue ? `Continue finding (${probe.remaining} left)` : "Find working models";
              return (
                <div data-tour="chat-find" className="flex flex-wrap items-center gap-2">
                  <button onClick={probe.status === "running" ? () => { probeStop.current = true; } : () => findModels(canContinue)} disabled={!apiKey && provider !== "compatible"}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-brand/40 bg-brand-50 px-2.5 py-1 text-xs font-semibold text-brand-700 hover:bg-brand-50/70 disabled:opacity-50">
                    <CheckCircle2 size={13} /> {label}
                  </button>
                  {canContinue && <button onClick={() => findModels(false)} className="text-[11px] text-ink-faint hover:text-brand-700 hover:underline">Start over</button>}
                  <span className="w-full text-[11px] text-ink-faint">Tests the most likely models with a one-word message and stops after 5 that work, to save your quota.</span>
                </div>
              );
            })()}
            {probe.note && <div className="text-xs text-ink-soft">{probe.note}</div>}
            {modelState.status === "loading" && <div className="text-xs text-ink-faint">Loading the model list…</div>}
            {modelState.status === "error" && <div className="text-xs text-red-600">{modelState.error}</div>}
          </div>
        </details>

        <div ref={listRef} className="min-h-0 flex-1 space-y-4 overflow-y-auto px-5 py-5">
          {msgs.length === 0 && (
            <div className="space-y-4">
              <div data-tour="chat-privacy" className="flex flex-wrap items-center gap-1.5 text-[11px] text-ink-faint">
                <ShieldCheck size={13} className={`shrink-0 ${approvedServer ? "text-amber-600" : "text-emerald-600"}`} /> {approvedServer ? `What you attach, patient data included, goes to ${host}, which you approved.` : local ? "Local AI: what you attach stays on this computer." : "Patient IDs and values are never sent to cloud AI."}
              </div>
              <div data-tour="chat-suggest" className="flex flex-wrap gap-1.5">
                {SUGGESTIONS.filter((x) => (!x.needs || src?.hasResults) && (!x.sets || src?.mode === "compare_sets") && (!x.images || canSee(curModel))).map((x) => (
                  <button key={x.q} onClick={() => ask(x)} disabled={!ready || busy} className="rounded-full border border-slate-300 px-3 py-1.5 text-left text-sm text-ink-soft hover:border-brand/40 hover:text-brand-700 disabled:opacity-50">{x.q}</button>
                ))}
              </div>
              {!src?.hasResults && <div className="text-xs text-ink-faint">{running ? "Your analysis is running. Results can be attached when it finishes." : "Results, LIME cases and the report can be attached once an analysis has finished."}</div>}
            </div>
          )}
          {msgs.map((m, i) => (
            <div key={i} className={`group/msg ${m.role === "user" ? "flex flex-col items-end" : ""}`}>
              {m.role === "user" && (m.images?.length > 0 || m.ctx) && (
                <div className="mb-1.5 grid w-[85%] grid-cols-3 justify-items-stretch gap-1.5">
                  {m.ctx && (
                    <button onClick={() => setZoom({ kind: "data", title: "Shared data", text: m.ctx })} className="flex h-24 flex-col overflow-hidden rounded-lg border border-slate-200 bg-white text-left hover:border-brand/50">
                      <div className="min-h-0 flex-1 overflow-hidden px-1.5 py-1 font-mono text-[7px] leading-tight text-ink-faint">{m.ctx.split("\n").slice(0, 9).map((l, k) => <div key={k} className={`truncate ${l.startsWith("## ") ? "font-semibold text-ink-soft" : ""}`}>{l.replace(/^## /, "")}</div>)}</div>
                      <div className="flex items-center gap-1 border-t border-slate-100 px-1.5 py-0.5 text-[10px] text-ink-soft"><FileText size={10} className="shrink-0" /><span className="truncate">Shared data</span></div>
                    </button>
                  )}
                  {(m.images || []).map((im) => (
                    <button key={im.key} onClick={() => setZoom(im)} title={im.title} className="flex h-24 flex-col overflow-hidden rounded-lg border border-slate-200 bg-white text-left hover:border-brand/50">
                      <img src={im.dataUrl} alt={im.title} className="min-h-0 w-full flex-1 object-contain" />
                      <div className="truncate border-t border-slate-100 px-1.5 py-0.5 text-[10px] text-ink-soft">{im.title}</div>
                    </button>
                  ))}
                </div>
              )}
              {m.role === "user" && editing?.i === i ? (
                <div className="w-[90%] rounded-2xl border border-brand bg-white p-2">
                  <textarea value={editing.text} autoFocus rows={Math.min(8, Math.max(2, editing.text.split("\n").length))} onChange={(e) => setEditing({ i, text: e.target.value })}
                    onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); resendEdit(i, editing.text); } if (e.key === "Escape") { e.stopPropagation(); setEditing(null); } }}
                    className="w-full resize-none bg-transparent px-1.5 py-1 text-sm text-ink outline-none" />
                  <div className="flex justify-end gap-2">
                    <button onClick={() => setEditing(null)} className="rounded-lg px-2.5 py-1 text-xs font-semibold text-ink-soft hover:bg-slate-100">Cancel</button>
                    <button onClick={() => resendEdit(i, editing.text)} disabled={!editing.text.trim() || busy} className="rounded-lg bg-brand px-2.5 py-1 text-xs font-semibold text-white hover:opacity-90 disabled:opacity-40">Send</button>
                  </div>
                </div>
              ) : (
                <div className={`max-w-[90%] rounded-2xl px-3.5 py-2.5 text-sm leading-relaxed ${m.role === "user" ? "bg-brand text-white" : "bg-slate-100 text-ink"}`}>
                  {m.role === "user" ? <div className="whitespace-pre-wrap">{m.text}</div> : m.text ? <Markdown text={m.text} /> : m.pending ? <span className="inline-flex items-center gap-2"><span className="inline-flex gap-1 py-1"><span className="h-1.5 w-1.5 animate-bounce rounded-full bg-ink-faint" /><span className="h-1.5 w-1.5 animate-bounce rounded-full bg-ink-faint [animation-delay:120ms]" /><span className="h-1.5 w-1.5 animate-bounce rounded-full bg-ink-faint [animation-delay:240ms]" /></span>{m.retry && <span className="text-xs text-ink-soft">{m.retry} · <button onClick={() => abortRef.current?.abort()} className="font-semibold text-brand-700 hover:underline">Stop</button></span>}</span> : null}
                </div>
              )}
              {!m.pending && m.text && editing?.i !== i && (
                <MsgActions text={m.text} onEdit={m.role === "user" && !busy ? () => setEditing({ i, text: m.text }) : null} meta={m.role === "assistant" ? [m.model, m.note].filter(Boolean).join(" · ") : ""} />
              )}
              {m.role === "assistant" && (m.note || m.model) && !m.pending && !m.text && <div className="mt-1 text-[11px] text-ink-faint">{[m.model, m.note].filter(Boolean).join(" · ")}</div>}
            </div>
          ))}
          {ready && !canSee(curModel) && (
            <div className="rounded-xl border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-800">{prov.images ? curModel : prov.label} can't read images, so plots are not sent, but the numbers behind them are.</div>
          )}
          {error && (
            <div className={`rounded-xl border p-3 text-xs ${["busy", "network", "rate_limited"].includes(error.code) ? "border-amber-200 bg-amber-50 text-amber-900" : "border-red-200 bg-red-50 text-red-700"}`}>
              {error.text}
              {["no_quota", "not_found", "no_access", "rate_limited", "busy", "network"].includes(error.code) && (
                <div className="mt-2 flex flex-wrap gap-2">
                  {["busy", "network", "rate_limited"].includes(error.code) && <button onClick={() => send()} className="rounded-lg bg-brand px-2.5 py-1 font-semibold text-white shadow-sm hover:opacity-90">Try again</button>}
                  {(() => {
                    const alt = probe.results.find((r) => ["ok", "text_only"].includes(r.status) && r.model !== error.model)?.model;
                    return alt
                      ? <button onClick={() => send(undefined, alt)} title="Send the same question to this model" className="rounded-lg bg-white px-2.5 py-1 font-semibold text-brand-700 shadow-sm hover:bg-slate-50">Ask <span className="font-mono">{alt}</span> instead</button>
                      : <button onClick={() => findModels(false)} className="rounded-lg bg-white px-2.5 py-1 font-semibold text-brand-700 shadow-sm hover:bg-slate-50">{["busy", "network"].includes(error.code) ? "Switch model: find working models" : "Find working models for this key"}</button>;
                  })()}
                </div>
              )}
            </div>
          )}
        </div>

        <div className="relative border-t border-slate-200 px-5 py-3">
          <div className="flex items-end gap-2">
            <button data-tour="chat-attach" onClick={() => { refreshSources(); setShareOpen(true); }} disabled={!ready} title="Attach" aria-label="Attach" className={`grid h-11 w-11 shrink-0 place-items-center rounded-xl border transition disabled:opacity-40 ${shareOpen ? "border-brand bg-brand-50 text-brand-700" : "border-slate-300 text-ink-soft hover:border-brand/40"}`}><Paperclip size={17} /></button>
            <textarea data-tour="chat-input" value={input} onChange={(e) => setInput(e.target.value)} rows={2} disabled={!ready}
              onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); } }}
              placeholder={!ready ? "Set up a provider, key and model above to start." : defaultQ || "Ask about your results…"}
              className="min-h-[44px] flex-1 resize-none rounded-xl border border-slate-300 bg-white px-3 py-2.5 text-sm outline-none focus:border-brand focus:ring-2 focus:ring-brand/25 disabled:bg-slate-50" />
            {busy
              ? <button onClick={() => abortRef.current?.abort()} title="Stop generating" aria-label="Stop generating" className="relative grid h-11 w-11 shrink-0 place-items-center rounded-xl bg-brand text-white shadow-sm hover:opacity-90"><span aria-hidden="true" className="absolute inset-0 animate-pulse rounded-xl bg-white/15 motion-reduce:animate-none" /><span aria-hidden="true" className="relative h-3.5 w-3.5 rounded-[3px] bg-white" /></button>
              : <button onClick={() => send()} disabled={!ready || (!input.trim() && !defaultQ) || rendering.length > 0} title={rendering.length ? "Preparing plots…" : "Send"} className="grid h-11 w-11 shrink-0 place-items-center rounded-xl bg-brand text-white disabled:opacity-40"><Send size={16} /></button>}
          </div>
          <div className="mt-2 flex flex-wrap items-center gap-x-2 gap-y-1 text-[11px] text-ink-faint">
            <button data-tour="chat-sharing" onClick={() => { refreshSources(); setShareOpen(true); }} disabled={!ready} className="inline-flex items-center gap-1 hover:text-brand-700 disabled:opacity-50">
              <Paperclip size={11} /> {nOnItems} item{nOnItems === 1 ? "" : "s"}{toSend.length ? `, ${toSend.length} plot${toSend.length === 1 ? "" : "s"}` : ""}
            </button>
            {rendering.length > 0 && <span>· preparing {rendering.length} plot{rendering.length === 1 ? "" : "s"}…</span>}
            <span className="inline-flex items-center gap-1">· <span className={`inline-block h-1.5 w-1.5 rounded-full ${sizeDot}`} /> about {tokens.toLocaleString()} tokens</span>
            {contextText && contextText === lastSent.current.text && msgs.length > 0 && <span>· unchanged data not sent again</span>}
            {!local && <span className="w-full">Don't type patient details in your question.</span>}
            {approvedServer && <span className="w-full text-amber-700">Patient data can go to {host} (approved by you). <button onClick={() => setSettingsOpen(true)} className="font-semibold underline">Change</button></span>}
          </div>
        </div>
        <div aria-hidden="true" style={{ position: "fixed", left: -10000, top: 0, pointerEvents: "none" }}>
          {rendering.slice(0, 3).map((p) => <OffscreenFigure key={p.cacheKey} part={p} onDone={figDone} />)}
        </div>
      </aside>
      <Tour steps={CHAT_TOUR} open={tourOpen} onClose={closeTour} />
      {shareOpen && (
        <AttachDialog groups={groups} on={on} setOn={setOn} local={local} approvedHost={approvedServer ? host : ""} provLabel={provider === "compatible" ? `the server at ${(() => { try { return new URL(baseUrl).host; } catch { return baseUrl; } })()}` : prov.label} imagesOk={canSee(curModel)}
          models={(src?.models || []).map((m) => m.name)} chosenModels={modelNames} setChosenModels={setChosenModels}
          tokens={estimateTokens(contextText && contextText !== lastSent.current.text ? contextText : "", plotParts.filter((p) => !sentImages.current.has(p.cacheKey)).length)}
          onClose={() => setShareOpen(false)} />
      )}
      {zoom && (
        <div className="fixed inset-0 z-[80] grid place-items-center bg-slate-900/70 p-6" onClick={() => setZoom(null)}>
          <div className="max-h-full max-w-5xl overflow-auto rounded-xl bg-white p-3" onClick={(e) => e.stopPropagation()}>
            <div className="mb-2 flex items-center justify-between gap-3 text-sm font-semibold text-ink">{zoom.title}<button onClick={() => setZoom(null)} aria-label="Close" className="grid h-8 w-8 place-items-center rounded-lg hover:bg-slate-100"><X size={16} /></button></div>
            {zoom.kind === "data"
              ? <pre className="max-h-[75vh] w-[min(760px,85vw)] overflow-auto whitespace-pre-wrap font-mono text-[12px] leading-relaxed text-ink-soft">{zoom.text}</pre>
              : <img src={zoom.dataUrl} alt={zoom.title} className="max-h-[80vh] w-auto" />}
          </div>
        </div>
      )}
    </>
  );
}

function AttachDialog({ groups, on, setOn, local, approvedHost = "", provLabel, imagesOk, models, chosenModels, setChosenModels, tokens, onClose }) {
  const [adv, setAdv] = useState(() => store.get("eom-attach-advanced", false));
  useEffect(() => { store.set("eom-attach-advanced", adv); }, [adv]);
  const [open, setOpen] = useState([]);
  useEffect(() => {
    const esc = (e) => { if (e.key === "Escape") { e.stopPropagation(); onClose(); } };
    document.addEventListener("keydown", esc, true);
    return () => document.removeEventListener("keydown", esc, true);
  }, [onClose]);
  const usable = (p) => imagesOk || p.kind !== "plot";
  const st = (keys) => { const v = stateOf(keys, on); return !adv && v === "some" ? "on" : v; };
  const keysOf = (it) => it.parts.filter(usable).map((p) => p.key);
  const setKeys = (ks, value) => setOn((o) => { const n = new Set(o); ks.forEach((k) => (value ? n.add(k) : n.delete(k))); return n; });
  const flipItem = (it) => {
    const ks = keysOf(it);
    if (stateOf(ks, on) !== "off") setKeys(ks, false);
    else setKeys(adv ? ks : itemDefaults(it).filter((k) => ks.includes(k)), true);
  };
  const flipGroup = (g) => {
    const any = g.items.some((it) => stateOf(keysOf(it), on) !== "off");
    if (any) setKeys(g.items.flatMap(keysOf), false);
    else g.items.forEach((it) => setKeys(adv ? keysOf(it) : itemDefaults(it).filter((k) => keysOf(it).includes(k)), true));
  };
  const dot = tokens < 8000 ? "bg-emerald-500" : tokens < 30000 ? "bg-amber-500" : "bg-red-500";
  return (
    <div className="fixed inset-0 z-[85] grid place-items-center bg-slate-900/50 p-4" onClick={onClose}>
      <div className="flex max-h-[90vh] w-full max-w-md flex-col overflow-hidden rounded-2xl bg-white shadow-2xl" onClick={(e) => e.stopPropagation()} role="dialog" aria-label="Attach">
        <div className="px-5 pb-3 pt-4">
          <div className="flex items-center gap-3">
            <div className="flex-1 text-base font-bold text-ink">Attach</div>
            <button onClick={() => setAdv((v) => !v)} data-tour="attach-advanced" className="flex items-center gap-2 text-xs font-semibold text-ink-soft" aria-pressed={adv}>
              Advanced
              <span className={`relative h-5 w-9 rounded-full transition ${adv ? "bg-brand" : "bg-slate-300"}`}><span className={`absolute top-0.5 h-4 w-4 rounded-full bg-white shadow transition ${adv ? "left-[18px]" : "left-0.5"}`} /></span>
            </button>
          </div>
          <div className="mt-1 flex items-start gap-1.5 text-xs text-ink-soft">
            <ShieldCheck size={14} className={`mt-px shrink-0 ${approvedHost ? "text-amber-600" : "text-emerald-600"}`} />
            <span>{approvedHost ? `Sent to ${approvedHost}, which you approved for patient data.` : local ? "Stays on this computer." : `Sent to ${provLabel}. Patient IDs and values are never sent.`}</span>
          </div>
          {models.length > 1 && (
            <div className="mt-3 flex flex-wrap gap-1.5">
              {models.map((m) => {
                const sel = chosenModels.includes(m);
                return (
                  <button key={m} onClick={() => { const next = sel ? chosenModels.filter((x) => x !== m) : [...chosenModels, m]; if (next.length) setChosenModels(next.length === models.length ? null : next); }}
                    className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-xs font-medium transition ${sel ? "border-brand bg-brand-50 text-brand-700" : "border-slate-200 text-ink-faint"}`}>
                    {sel && <Check size={11} strokeWidth={3} />}{m}
                  </button>
                );
              })}
            </div>
          )}
        </div>

        <div className="min-h-0 flex-1 overflow-y-auto px-5 pb-4">
          {!groups.length && <div className="rounded-xl border border-slate-200 px-4 py-6 text-center text-sm text-ink-faint">Load a dataset first. What you can attach appears here.</div>}
          {groups.length > 0 && (
            <div className="divide-y divide-slate-100 overflow-hidden rounded-xl border border-slate-200">
              {groups.map((g) => {
                if (g.localOnly && !local) return (
                  <div key={g.id} className="flex items-center gap-3 bg-slate-50/60 px-3.5 py-2.5">
                    <span className="grid h-5 w-5 place-items-center"><Lock size={14} className="text-ink-faint" /></span>
                    <span className="flex-1 text-sm font-semibold text-ink-faint">{g.title}</span>
                    <span className="text-xs text-ink-faint">Local AI or an approved server only</span>
                  </div>
                );
                const items = g.items.filter((it) => keysOf(it).length);
                if (!items.length) return null;
                const single = items.length === 1 && !adv;
                const itemStates = items.map((it) => st(keysOf(it)));
                const gst = itemStates.every((x) => x === "on") ? "on" : itemStates.every((x) => x === "off") ? "off" : "some";
                const isOpen = open.includes(g.id);
                const nOn = items.filter((it) => stateOf(keysOf(it), on) !== "off").length;
                return (
                  <div key={g.id}>
                    <div className="flex items-center gap-3 px-3.5 py-2.5">
                      <button onClick={() => flipGroup(g)} aria-label={`Attach ${g.title}`}><Box state={gst} /></button>
                      <button onClick={() => !single && setOpen((o) => (isOpen ? o.filter((x) => x !== g.id) : [...o, g.id]))} className="flex min-w-0 flex-1 items-center gap-2 text-left">
                        <span className="flex-1 text-sm font-semibold text-ink">{g.title}</span>
                        {!single && <span className="text-xs text-ink-faint">{nOn}/{items.length}</span>}
                        {!single && <ChevronRight size={16} className={`text-ink-faint transition ${isOpen ? "rotate-90" : ""}`} />}
                      </button>
                    </div>
                    {isOpen && !single && !adv && (
                      <div className="grid grid-cols-2 gap-x-2 bg-slate-50/70 px-3.5 pb-2 pl-11 pt-0.5">
                        {items.map((it) => (
                          <button key={it.id} onClick={() => flipItem(it)} className="flex items-center gap-2 py-1.5 text-left text-[13px] text-ink">
                            <Box small state={st(keysOf(it))} /><span className="min-w-0">{it.label}{it.sub && <span className="block text-[11px] text-ink-faint">{it.sub}</span>}</span>
                          </button>
                        ))}
                      </div>
                    )}
                    {isOpen && adv && (
                      <div className="space-y-1 bg-slate-50/70 px-3.5 pb-2.5 pl-11 pt-0.5">
                        {items.map((it) => (
                          <div key={it.id} className="py-1">
                            <button onClick={() => flipItem(it)} className="flex items-center gap-2 text-left text-[13px] font-medium text-ink">
                              <Box small state={stateOf(keysOf(it), on)} />{it.label}{it.sub && <span className="font-normal text-ink-faint">· {it.sub}</span>}
                            </button>
                            {it.parts.filter(usable).length > 1 && (
                              <div className="mt-1 flex flex-wrap gap-1 pl-6">
                                {it.parts.filter(usable).map((p) => {
                                  const sel = on.has(p.key);
                                  return (
                                    <button key={p.key} onClick={() => setKeys([p.key], !sel)} title={p.kind === "plot" ? "Plot" : "Numbers"}
                                      className={`inline-flex items-center gap-1 rounded-md border px-1.5 py-0.5 text-[11px] font-medium transition ${sel ? "border-brand/50 bg-white text-brand-700" : "border-slate-200 bg-white text-ink-faint"}`}>
                                      {p.kind === "plot" ? <ImageIcon size={11} /> : sel ? <Check size={11} strokeWidth={3} /> : null}{p.model && p.kind === "plot" ? `${p.label}${p.label === p.model ? "" : ""}` : p.label}
                                    </button>
                                  );
                                })}
                              </div>
                            )}
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>

        <div className="flex items-center gap-3 border-t border-slate-200 px-5 py-3">
          <div className="flex-1 text-xs text-ink-soft"><span className={`mr-1.5 inline-block h-1.5 w-1.5 rounded-full align-middle ${dot}`} />About {tokens.toLocaleString()} tokens</div>
          <button onClick={onClose} className="rounded-lg bg-brand px-4 py-1.5 text-sm font-semibold text-white hover:opacity-90">Done</button>
        </div>
      </div>
    </div>
  );
}

const setSettings = (open) => () => {
  const d = document.querySelector('[data-tour="chat-settings"]');
  if (d && d.open !== open) d.open = open;
};
const CHAT_TOUR = [
  { sel: '[data-tour="chat-panel"]', title: "Omics.AI", body: "Discuss your results with an AI model of your choice, using your own API key. Your questions and what you attach go straight from your browser to that provider. Nothing passes through our server." },
  { sel: '[data-tour="chat-settings"]', action: setSettings(true), title: "Model and API key", body: "Set up once: provider, key and model. When everything is set, this card folds into one line. Click Change to open it again." },
  { sel: '[data-tour="chat-provider"]', action: setSettings(true), title: "1. Provider", body: "OpenRouter gives GPT, Claude, Gemini and more with one key. Google AI Studio has a free tier. Local AI runs a model on your own computer via LM Studio, so nothing leaves it and patient-level data can be attached." },
  { sel: '[data-tour="chat-key"]', action: setSettings(true), title: "2. API key", body: "Paste your key and click Check key. Chat subscriptions such as ChatGPT Plus or Claude Pro do not include API access: the step-by-step guide below explains how to get a key. Tick Remember keys to keep it in this browser only." },
  { sel: '[data-tour="chat-model"]', action: setSettings(true), title: "3. Model", body: "The model list loads once a key is entered. Type to search, click a name to use it, and click Test to check the model answers with your key." },
  { sel: '[data-tour="chat-find"]', action: setSettings(true), title: "Find working models", body: "Tests the most likely models for you and stops after 5 that work, to save your quota. The first is selected." },
  { sel: '[data-tour="chat-approve"]', action: setSettings(true), title: "Institution server", body: "For an AI server that is not on this computer, tick this only if your institution has approved it for patient data. Until then it is treated like a cloud AI and patient-level data cannot be attached." },
  { sel: '[data-tour="chat-privacy"]', action: setSettings(false), title: "What is shared", body: "Shows where your questions go. With a cloud AI, patient IDs and per-patient values are never sent. With Local AI, everything stays on this computer." },
  { sel: '[data-tour="chat-suggest"]', title: "Suggested questions", body: "Click one to ask it. Each attaches what it needs (Help me write the Methods attaches the Methods text from the app's report). Or type your own question below." },
  { sel: '[data-tour="chat-attach"]', action: setSettings(false), title: "Attach", body: "The paperclip opens Attach. Its rows follow the app: Data summary, Quality, Analysis settings, Results (the Results page tabs), LIME cases and Report. Ticking a tab sends its plot and the numbers behind it, as shown on the Results page. Advanced lets you pick single plots and tables. Patient IDs and values are never sent to cloud AI." },
  { sel: '[data-tour="chat-sharing"]', title: "What goes with your question", body: "How many items and plots are attached, and the size in tokens (green small, amber large, red very large). Data and plots are sent once per conversation and again only when they change." },
  { sel: '[data-tour="chat-clear"]', title: "New conversation", body: "Clears the conversation so you can start over." },
  { sel: '[data-tour="chat-input"]', title: "Your question", body: "Press Enter to send and Shift+Enter for a new line. Answers start with a verdict, then the evidence with its source in the app, then points to check." },
];
function KeyGuide({ id, onClose, onPick }) {
  const p = PROVIDERS.find((x) => x.id === id);
  const g = GUIDES[id];
  return (
    <div className="absolute inset-0 z-10 flex flex-col bg-white">
      <div className="flex items-center gap-2 border-b border-slate-200 px-5 py-3">
        <div className="min-w-0 flex-1 text-base font-bold text-ink">{id === "compatible" ? "Local AI setup" : `${p?.label} API key`}</div>
        <button onClick={onClose} aria-label="Close guide" className="grid h-8 w-8 place-items-center rounded-lg text-ink-soft hover:bg-slate-100"><X size={16} /></button>
      </div>
      {g && (
        <div className="min-h-0 flex-1 space-y-4 overflow-y-auto px-5 py-5 text-sm text-ink-soft">
          <div className="text-xs">{g.plan}</div>
          <ol className="ml-4 list-decimal space-y-1.5 text-sm text-ink">
            {g.steps.map(([t, label, url, after]) => (
              <li key={t}>{t}{url && <> <a href={url} target="_blank" rel="noopener noreferrer" className="font-semibold text-brand-700 hover:underline">{label}</a></>}{after ? ` ${after}` : ""}</li>
            ))}
          </ol>
          {g.pricing && <div className="text-xs">Prices: <a href={g.pricing} target="_blank" rel="noopener noreferrer" className="font-semibold text-brand-700 hover:underline">{new URL(g.pricing).hostname.replace(/^www\./, "")}</a></div>}
          {g.notes.length > 0 && <div className="text-xs text-amber-800">{g.notes.join(" ")}</div>}
          {g.org && (
            <div className="space-y-1.5 border-t border-slate-200 pt-3">
              <div className="text-sm font-semibold text-ink">{g.org.title}</div>
              <ol className="ml-4 list-decimal space-y-1.5 text-sm text-ink">{g.org.steps.map((t) => <li key={t}>{t}</li>)}</ol>
            </div>
          )}
          <button onClick={() => onPick(id)} className="w-full rounded-lg bg-brand px-3 py-2 text-sm font-semibold text-white hover:opacity-90">{id === "compatible" ? "Use Local AI" : `I have a key: use ${p?.label}`}</button>
        </div>
      )}
    </div>
  );
}

const PROBE_LABEL = {
  queued: ["Waiting", "bg-slate-100 text-ink-faint"],
  testing: ["Testing…", "bg-brand-50 text-brand-700"],
  ok: ["Works", "bg-emerald-50 text-emerald-700"],
  text_only: ["Text only", "bg-amber-50 text-amber-800"],
  no_quota: ["No quota / credit", "bg-amber-50 text-amber-800"],
  rate_limited: ["Limit reached, try later", "bg-amber-50 text-amber-800"],
  busy: ["Busy now, still usable", "bg-amber-50 text-amber-800"],
  network: ["No reply, still usable", "bg-amber-50 text-amber-800"],
  no_access: ["No access", "bg-red-50 text-red-700"],
  not_found: ["Not available", "bg-red-50 text-red-700"],
  bad_key: ["Key rejected", "bg-red-50 text-red-700"],
  error: ["Error", "bg-red-50 text-red-700"],
  skipped: ["Not tested", "bg-slate-100 text-ink-faint"],
};
function ProbeBadge({ status }) {
  const [t, c] = PROBE_LABEL[status] || PROBE_LABEL.error;
  return <span className={`shrink-0 rounded px-1.5 py-0.5 text-[11px] font-semibold ${c}`}>{t}</span>;
}
