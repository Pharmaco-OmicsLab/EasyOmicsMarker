"use client";

import { useEffect, useState } from "react";

export default function OpenRouterCallback() {
  const [msg, setMsg] = useState("Finishing sign-in…");
  useEffect(() => {
    const p = new URLSearchParams(window.location.search);
    const code = p.get("code");
    const ch = new BroadcastChannel("eom-openrouter");
    ch.postMessage(code ? { code } : { error: p.get("error") || "No code returned." });
    ch.close();
    setMsg(code ? "Connected. You can close this window." : "Sign-in did not finish. Close this window and try again.");
    if (code) setTimeout(() => window.close(), 600);
  }, []);
  return <main className="grid min-h-screen place-items-center p-6 text-sm text-ink-soft">{msg}</main>;
}
