import Anthropic from "@anthropic-ai/sdk";
import { BASE_PATH } from "./base-path";

export const PROVIDERS = [
  { id: "openrouter", label: "OpenRouter", sub: "GPT, Claude, Gemini and more with one key", keyHint: "sk-or-…", keyUrl: "https://openrouter.ai/settings/keys", models: [], defaultModel: "", oauth: true, badge: "Easiest", images: true },
  { id: "openai", label: "OpenAI", sub: "GPT models", keyHint: "sk-…", keyUrl: "https://platform.openai.com/api-keys", models: [], defaultModel: "", images: true },
  { id: "claude", label: "Anthropic", sub: "Claude models", keyHint: "sk-ant-…", keyUrl: "https://platform.claude.com/settings/keys", models: ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"], defaultModel: "claude-opus-5-5", images: true },
  { id: "gemini", label: "Google AI Studio", sub: "Gemini models", keyHint: "AIza…", keyUrl: "https://aistudio.google.com/apikey", models: [], defaultModel: "", badge: "Free", images: true },
  { id: "qwen", label: "Qwen", sub: "Alibaba Model Studio, free quota for new users", keyHint: "sk-…", keyUrl: "https://modelstudio.console.alibabacloud.com/ap-southeast-1/settings/api-key", models: [], defaultModel: "", images: true },
  { id: "compatible", label: "Local AI", sub: "LM Studio or self-hosted", keyHint: "Not needed for LM Studio", keyUrl: null, models: [], defaultModel: "", needsUrl: true, badge: "Private", images: true },
];

export const GEMINI_NOT_CHAT = /image|imagen|banana|tts|audio|live|embedding|aqa|veo|robotics|computer-use|native|lyria/i;

const NOT_CHAT = {
  gemini: GEMINI_NOT_CHAT,
  qwen: /embed|rerank|tts|asr|audio|realtime|omni|image|wan|livetranslate|-mt-|qwen-mt|ocr|s2s|deep-research|vd-|z-image|flux|stable|sambert|paraformer|gummy|cosyvoice/i,
  openai: /embedding|whisper|tts|dall-e|moderation|audio|realtime|transcribe|image|search|davinci|babbage|computer-use|sora|codex-mini-latest$/i,
};
export const chatModels = (provider, list) => (NOT_CHAT[provider] ? list.filter((x) => !NOT_CHAT[provider].test(x)) : list);

const version = (id) => { const m = id.match(/(\d+(?:\.\d+)?)/); return m ? Number(m[1]) : 0; };
export function rankModels(provider, list) {
  const tier = (id) => {
    if (provider === "gemini") {
      if (/^gemini-\d+(\.\d+)?-flash$/.test(id)) return 0;
      if (/^gemini-\d+(\.\d+)?-flash-lite$/.test(id)) return 1;
      if (/flash/.test(id) && !/preview|exp/.test(id)) return 2;
      if (/flash/.test(id)) return 3;
      if (/^gemini-\d+(\.\d+)?-pro$/.test(id)) return 4;
      if (/^gemma/.test(id)) return 6;
      return 5;
    }
    if (provider === "openai") return /^gpt-\d+(\.\d+)?$/.test(id) ? 0 : /^gpt-\d+(\.\d+)?-mini$/.test(id) ? 1 : /^gpt-/.test(id) ? 2 : /^o\d/.test(id) ? 3 : 4;
    if (provider === "claude") return /opus/.test(id) ? 0 : /sonnet/.test(id) ? 1 : 2;
    if (provider === "qwen") return /^qwen[\d.]*-plus$/.test(id) ? 0 : /^qwen[\d.]*-max$/.test(id) ? 1 : /^qwen[\d.]*-flash$/.test(id) ? 2 : /^qwen-vl-(max|plus)$/.test(id) ? 3 : /\d{4}-\d{2}-\d{2}/.test(id) ? 6 : 4;
    if (provider === "openrouter") return /^anthropic\/claude-(opus|sonnet)/.test(id) ? 0 : /^openai\/gpt-\d/.test(id) ? 1 : /^google\/gemini-[\d.]+-flash/.test(id) ? 2 : /^mistralai\//.test(id) ? 3 : 5;
    return 0;
  };
  return [...chatModels(provider, list)].sort((a, b) => tier(a) - tier(b) || version(b) - version(a) || a.localeCompare(b));
}

const PROBE = "Reply with the single word OK.";
const PROBE_IMG = "iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAIAAACQkWg2AAAAF0lEQVR4nGP4z8BAEiJN9aiGUQ1DSgMAkPn/Afnh+ngAAAAASUVORK5CYII=";
const PROBE_IMG_URL = `data:image/png;base64,${PROBE_IMG}`;
// image: also send a tiny picture, to find models that read text only.
export async function probeModel({ provider, apiKey, model, baseUrl, image = false }) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 30000);
  try {
    if (provider === "claude") {
      await claudeClient(apiKey).messages.create({ model, max_tokens: 64, messages: [{ role: "user", content: image ? [{ type: "image", source: { type: "base64", media_type: "image/png", data: PROBE_IMG } }, { type: "text", text: PROBE }] : PROBE }] }, { signal: ctrl.signal });
    } else if (provider === "gemini") {
      const res = await safeFetch(`https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:generateContent`, {
        method: "POST", signal: ctrl.signal, headers: { "Content-Type": "application/json", "x-goog-api-key": apiKey },
        body: JSON.stringify({ contents: [{ role: "user", parts: [...(image ? [{ inline_data: { mime_type: "image/png", data: PROBE_IMG } }] : []), { text: PROBE }] }], generationConfig: { maxOutputTokens: 16 } }),
      }, provider);
      if (!res.ok) throw await apiError(res, who(provider));
    } else if (provider === "openai") {
      const res = await safeFetch("https://api.openai.com/v1/responses", {
        method: "POST", signal: ctrl.signal, headers: { "Content-Type": "application/json", ...authHeaders(provider, apiKey) },
        body: JSON.stringify({ model, input: image ? [{ role: "user", content: [{ type: "input_image", image_url: PROBE_IMG_URL }, { type: "input_text", text: PROBE }] }] : PROBE, max_output_tokens: 16, store: false }),
      }, provider);
      if (!res.ok) throw await apiError(res, who(provider));
    } else {
      const res = await safeFetch(`${openaiBase(provider, baseUrl)}/chat/completions`, {
        method: "POST", signal: ctrl.signal, headers: { "Content-Type": "application/json", ...authHeaders(provider, apiKey) },
        body: JSON.stringify({ model, messages: [{ role: "user", content: image ? [{ type: "image_url", image_url: { url: PROBE_IMG_URL } }, { type: "text", text: PROBE }] : PROBE }], max_tokens: 8 }),
      }, provider);
      if (!res.ok) throw await apiError(res, who(provider));
    }
    return { status: "ok" };
  } catch (e) {
    if (e instanceof Anthropic.APIError) return { status: claudeCode(e), message: claudeError(e) };
    if (e?.name === "AbortError") return { status: "error", message: "No answer within 30 seconds." };
    return { status: e.code || "error", message: e.message };
  } finally { clearTimeout(timer); }
}

export function defaultModel(provider, list) {
  if (!list.length) return "";
  if (provider === "openrouter") return list.find((x) => /^anthropic\/claude-opus/.test(x)) || list[0];
  if (provider === "gemini" || provider === "openai") return rankModels(provider, list)[0] || list[0];
  if (provider === "qwen") return rankModels(provider, list)[0] || list[0];
  return list[0];
}

const FALLBACK_MODELS = new Set(["claude-opus-5-5", "claude-sonnet-5-5"]);

const claudeClient = (apiKey) => new Anthropic({ apiKey, dangerouslyAllowBrowser: true });

function claudeCode(e) {
  if (e instanceof Anthropic.AuthenticationError) return "bad_key";
  if (e instanceof Anthropic.PermissionDeniedError) return "no_access";
  if (e instanceof Anthropic.NotFoundError) return "not_found";
  if (e instanceof Anthropic.RateLimitError) return "rate_limited";
  if (e instanceof Anthropic.APIError && e.status === 402) return "no_quota";
  if (e instanceof Anthropic.BadRequestError && /credit balance/i.test(e.message)) return "no_quota";
  if (e instanceof Anthropic.APIConnectionError) return "network";
  if (e instanceof Anthropic.APIError && (e.status >= 500 || e.status === 529)) return "busy";
  return "error";
}

function claudeError(e) {
  if (e instanceof Anthropic.AuthenticationError) return "The Anthropic API key was rejected. Check the key and try again.";
  if (e instanceof Anthropic.PermissionDeniedError) return "This API key has no access to the chosen model.";
  if (e instanceof Anthropic.NotFoundError) return "Model not found. Pick another model or press Load models.";
  if (e instanceof Anthropic.RateLimitError) return "Rate limit reached. Wait a moment and send again.";
  if (e instanceof Anthropic.BadRequestError) return `Request rejected: ${e.message}`;
  if (e instanceof Anthropic.APIConnectionError) return "Could not reach the Anthropic API. Check your connection.";
  if (e instanceof Anthropic.APIError) return `Anthropic API error ${e.status ?? ""}: ${e.message}`;
  return e?.message || String(e);
}

const b64 = (dataUrl) => dataUrl.slice(dataUrl.indexOf(",") + 1);
const mimeOf = (dataUrl) => dataUrl.slice(5, dataUrl.indexOf(";")) || "image/png";

async function* sseLines(res) {
  const reader = res.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf("\n")) >= 0) {
      const line = buf.slice(0, i).trim();
      buf = buf.slice(i + 1);
      if (line.startsWith("data:")) yield line.slice(5).trim();
    }
  }
}

function errorCode(status, msg) {
  if (status === 401) return "bad_key";
  if (status === 403) return /api key|apikey|invalid key/i.test(msg) ? "bad_key" : "no_access";
  if (status === 404) return "not_found";
  if (status === 429) return /limit:\s*0\b/.test(msg) || /insufficient_quota|exceeded your current quota|credit|balance/i.test(msg) && !/per minute|retry in \d+(\.\d+)?s/i.test(msg) ? "no_quota" : "rate_limited";
  if (status === 402) return "no_quota";
  if ([500, 502, 503, 504, 529].includes(status)) return "busy";
  return "error";
}

async function apiError(res, who) {
  const raw = await res.clone().text().catch(() => "");
  const e = new Error(await httpError(res, who));
  e.code = errorCode(res.status, raw);
  return e;
}

async function httpError(res, who) {
  let msg = "";
  try { const j = await res.json(); msg = j.error?.message || j.message || JSON.stringify(j); } catch { msg = res.statusText; }
  if (res.status === 401 || res.status === 403) return `${who} rejected the API key (${res.status}). ${msg}`;
  if (res.status === 404) return `${who}: model or address not found (404). ${msg}`;
  if (res.status === 429) {
    const wait = msg.match(/retry in ([\dhms.]+)/i)?.[1]?.replace(/\.$/, "").replace(/\.\d+s$/, "s");
    if (/limit:\s*0\b/.test(msg) && /free.?tier/i.test(msg)) return `${who}: this model is not available on your free tier (its free limit is 0). Use “Find working models” to see which models your key can use, or enable billing.`;
    if (/free.?tier/i.test(msg)) return `${who}: free-tier limit reached for this model${wait ? ` (it resets in about ${wait})` : ""}. Try another model, wait, or enable billing.`;
    return `${who}: rate limit or quota reached (429)${wait ? ` (retry in about ${wait})` : ""}. ${msg.split("\n")[0].slice(0, 300)}`;
  }
  if ([500, 502, 503, 504, 529].includes(res.status)) return `${who} is busy right now (${res.status}). This is on the provider's side and usually passes within a minute: try again, or switch to another model.`;
  return `${who} error ${res.status}: ${msg}`;
}

const OPENROUTER = "https://openrouter.ai/api/v1";
const openaiBase = (provider, baseUrl) => ({ openai: "https://api.openai.com/v1", openrouter: OPENROUTER, qwen: "https://dashscope-intl.aliyuncs.com/compatible-mode/v1" }[provider] || String(baseUrl || "").replace(/\/+$/, ""));
const who = (provider) => ({ openai: "OpenAI", openrouter: "OpenRouter", gemini: "Google AI Studio", qwen: "Qwen (Alibaba)", claude: "Anthropic" }[provider] || "Server");
const authHeaders = (provider, apiKey) => ({
  ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}),
  ...(provider === "openrouter" && typeof window !== "undefined" ? { "HTTP-Referer": window.location.origin, "X-Title": "EasyOmicsMarker" } : {}),
});

export async function safeFetch(url, init, provider) {
  try { return await fetch(url, init); } catch (e) {
    if (e?.name === "AbortError") throw e;
    if (provider === "compatible") {
      const err = new Error(`Could not reach the local AI server at ${String(url).replace(/\/(chat\/completions|models)$/, "")}. Start its server, allow CORS and check the address, then try again.`);
      err.code = "network";
      throw err;
    }
    const err = new Error(`The request to ${who(provider)} did not get through. This usually means the provider was overloaded (its error reply is then blocked by the browser), the message was very large, or the connection dropped. Try again. If it keeps failing, attach fewer plots or switch to another model.`);
    err.code = "network";
    throw err;
  }
}

const b64url = (buf) => btoa(String.fromCharCode(...new Uint8Array(buf))).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");

export async function openRouterConnect() {
  const verifier = b64url(crypto.getRandomValues(new Uint8Array(32)));
  const challenge = b64url(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(verifier)));
  const callback = `${window.location.origin}${BASE_PATH}/openrouter-callback`;
  const url = `https://openrouter.ai/auth?callback_url=${encodeURIComponent(callback)}&code_challenge=${challenge}&code_challenge_method=S256`;
  const popup = window.open(url, "openrouter-auth", "width=520,height=720");
  if (!popup) throw new Error("The sign-in window was blocked. Allow pop-ups for this site, or paste a key instead.");
  const code = await new Promise((resolve, reject) => {
    const ch = new BroadcastChannel("eom-openrouter");
    const timer = setInterval(() => { if (popup.closed) { clearInterval(timer); ch.close(); reject(new Error("The sign-in window was closed before finishing.")); } }, 800);
    ch.onmessage = (ev) => { clearInterval(timer); ch.close(); try { popup.close(); } catch { } ev.data?.code ? resolve(ev.data.code) : reject(new Error(ev.data?.error || "OpenRouter did not return a code.")); };
  });
  const res = await safeFetch(`${OPENROUTER}/auth/keys`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ code, code_verifier: verifier, code_challenge_method: "S256" }) }, "openrouter");
  if (!res.ok) throw await apiError(res, "OpenRouter");
  const j = await res.json();
  if (!j.key) throw new Error("OpenRouter did not return a key.");
  return j.key;
}

export async function checkKey({ provider, apiKey, baseUrl }) {
  if (provider === "openrouter") {
    let res = await safeFetch(`${OPENROUTER}/key`, { headers: authHeaders(provider, apiKey) }, provider);
    if (res.status === 404) res = await safeFetch(`${OPENROUTER}/auth/key`, { headers: authHeaders(provider, apiKey) }, provider);
    if (!res.ok) throw await apiError(res, "OpenRouter");
    const d = (await res.json()).data || {};
    const left = d.limit_remaining ?? (d.limit != null && d.usage != null ? d.limit - d.usage : null);
    return `Key works${d.label ? ` (${d.label})` : ""}${left != null ? ` · ${Number(left).toFixed(2)} credits left on this key` : ""}${d.is_free_tier ? " · free tier: only free models" : ""}.`;
  }
  const list = await listModels({ provider, apiKey, baseUrl });
  return `Key works · ${list.length} models available.`;
}

export async function listModels({ provider, apiKey, baseUrl }) {
  if (provider === "claude") {
    try {
      const out = [];
      for await (const m of claudeClient(apiKey).models.list()) out.push(m.id);
      return out;
    } catch (e) { const x = new Error(claudeError(e)); x.code = claudeCode(e); throw x; }
  }
  if (provider === "gemini") {
    const res = await safeFetch("https://generativelanguage.googleapis.com/v1beta/models?pageSize=200", { headers: { "x-goog-api-key": apiKey } }, "gemini");
    if (!res.ok) throw await apiError(res, "Gemini");
    const j = await res.json();
    return (j.models || []).filter((m) => (m.supportedGenerationMethods || []).includes("generateContent")).map((m) => m.name.replace(/^models\//, ""))
      .filter((id) => !GEMINI_NOT_CHAT.test(id)).sort().reverse();
  }
  if (provider === "openrouter") {
    const res = await safeFetch(`${OPENROUTER}/models`, {}, "openrouter");
    if (!res.ok) throw await apiError(res, "OpenRouter");
    const j = await res.json();
    return (j.data || []).filter((m) => !m.architecture?.input_modalities || m.architecture.input_modalities.includes("image")).map((m) => m.id).sort();
  }
  const res = await safeFetch(`${openaiBase(provider, baseUrl)}/models`, { headers: authHeaders(provider, apiKey) }, provider);
  if (!res.ok) throw await apiError(res, who(provider));
  const j = await res.json();
  const preset = PROVIDERS.find((x) => x.id === provider)?.models || [];
  return [...new Set([...preset, ...(j.data || []).map((m) => m.id)])].sort();
}

export async function streamChat({ provider, apiKey, model, baseUrl, system, messages, signal, onText }) {
  if (provider === "claude") {
    const useFallback = FALLBACK_MODELS.has(model);
    const body = {
      model,
      max_tokens: 16000,
      system: [{ type: "text", text: system, cache_control: { type: "ephemeral" } }],
      messages: messages.map((m, i) => ({
        role: m.role,
        content: [
          ...(m.images || []).map((im) => ({ type: "image", source: { type: "base64", media_type: mimeOf(im.dataUrl), data: b64(im.dataUrl) } })),
          { type: "text", text: m.text, ...(i === messages.length - 1 ? { cache_control: { type: "ephemeral" } } : {}) },
        ],
      })),
      ...(useFallback ? { betas: ["server-side-fallback-2026-07-01"], fallbacks: "default" } : {}),
    };
    try {
      const stream = claudeClient(apiKey).beta.messages.stream(body, { signal });
      stream.on("text", (delta) => onText(delta));
      const final = await stream.finalMessage();
      if (final.stop_reason === "refusal") return { note: "The model declined to answer this request." };
      if (final.stop_reason === "max_tokens") return { note: "The answer was cut off at the length limit." };
      return {};
    } catch (e) {
      if (signal?.aborted) return { note: "Stopped." };
      const x = new Error(claudeError(e));
      x.code = claudeCode(e);
      throw x;
    }
  }
  if (provider === "gemini") {
    const res = await safeFetch(`https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:streamGenerateContent?alt=sse`, {
      method: "POST",
      signal,
      headers: { "Content-Type": "application/json", "x-goog-api-key": apiKey },
      body: JSON.stringify({
        systemInstruction: { parts: [{ text: system }] },
        contents: messages.map((m) => ({
          role: m.role === "assistant" ? "model" : "user",
          parts: [...(m.images || []).map((im) => ({ inline_data: { mime_type: mimeOf(im.dataUrl), data: b64(im.dataUrl) } })), { text: m.text }],
        })),
      }),
    }, "gemini");
    if (!res.ok) throw await apiError(res, "Gemini");
    for await (const d of sseLines(res)) {
      try { const j = JSON.parse(d); (j.candidates?.[0]?.content?.parts || []).forEach((p) => p.text && onText(p.text)); } catch { }
    }
    return {};
  }
  if (provider === "openai") {
    const res = await safeFetch("https://api.openai.com/v1/responses", {
      method: "POST",
      signal,
      headers: { "Content-Type": "application/json", ...authHeaders(provider, apiKey) },
      body: JSON.stringify({
        model,
        stream: true,
        store: false,
        instructions: system,
        input: messages.map((m) => (m.role === "assistant"
          ? { role: "assistant", content: [{ type: "output_text", text: m.text }] }
          : { role: "user", content: [...(m.images || []).map((im) => ({ type: "input_image", image_url: im.dataUrl })), { type: "input_text", text: m.text }] })),
      }),
    }, provider);
    if (!res.ok) throw await apiError(res, "OpenAI");
    let note = null;
    for await (const d of sseLines(res)) {
      let j = null;
      try { j = JSON.parse(d); } catch { }
      if (!j) continue;
      if (j.type === "response.output_text.delta" && j.delta) onText(j.delta);
      else if (j.type === "error" || j.type === "response.failed") throw new Error(`OpenAI: ${j.error?.message || j.response?.error?.message || j.message || "the answer failed"}`);
      else if (j.type === "response.incomplete") note = "The answer was cut off.";
      else if (j.type === "response.refusal.delta" && j.delta) onText(j.delta);
    }
    return note ? { note } : {};
  }
  const res = await safeFetch(`${openaiBase(provider, baseUrl)}/chat/completions`, {
    method: "POST",
    signal,
    headers: { "Content-Type": "application/json", ...authHeaders(provider, apiKey) },
    body: JSON.stringify({
      model,
      stream: true,
      messages: [
        { role: "system", content: provider === "openrouter" && /^(anthropic|google)\//.test(model) ? [{ type: "text", text: system, cache_control: { type: "ephemeral" } }] : system },
        ...messages.map((m) => (m.images?.length && m.role === "user"
          ? { role: "user", content: [...m.images.map((im) => ({ type: "image_url", image_url: { url: im.dataUrl } })), { type: "text", text: m.text }] }
          : { role: m.role, content: m.text })),
      ],
    }),
  }, provider);
  if (!res.ok) throw await apiError(res, who(provider));
  for await (const d of sseLines(res)) {
    if (d === "[DONE]") break;
    let j = null;
    try { j = JSON.parse(d); } catch { }
    if (j?.error) throw new Error(`${who(provider)}: ${j.error.message || "error during the answer"}`);
    const t = j?.choices?.[0]?.delta?.content;
    if (t) onText(t);
  }
  return {};
}

export function isOnThisComputer(baseUrl) {
  try {
    const h = new URL(String(baseUrl || "")).hostname.replace(/^\[|\]$/g, "").toLowerCase();
    return h === "localhost" || h === "::1" || /^127\./.test(h);
  } catch { return false; }
}
