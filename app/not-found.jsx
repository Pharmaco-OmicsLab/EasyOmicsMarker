// 404 page shown for unknown routes, styled like the landing page.
import Link from "next/link";
import { asset } from "@/lib/base-path";

// Page title for the 404 route.
export const metadata = { title: "Page not found · EasyOmicsMarker" };

// Not-found screen with a short explanation and a link back home.
export default function NotFound() {
  return (
    <main className="fluid-bg fixed inset-0 flex items-center overflow-hidden px-6 py-6 sm:px-12 lg:px-20">
      <div className="landing-copy relative z-10 w-full max-w-2xl text-left">
        <span className="landing-logo flex items-center justify-center" style={{ width: "clamp(56px, 12vh, 112px)", height: "clamp(56px, 12vh, 112px)", marginBottom: "clamp(8px, 2.5vh, 24px)" }}>
          <img src={asset("/logo.png")} alt="Pharmaco-Omics Lab" className="h-full w-auto object-contain drop-shadow-[0_8px_22px_rgba(0,0,0,0.35)]" />
        </span>
        <div className="landing-title bg-gradient-to-r from-cyan-100 via-sky-300 to-brand-500 bg-clip-text font-bold leading-none tracking-tight text-transparent drop-shadow-[0_4px_18px_rgba(0,0,0,0.45)]"
          style={{ fontSize: "clamp(4rem, min(18vh, 26vw), 10rem)" }}>
          404
        </div>
        <h1 className="landing-subtitle mt-[clamp(6px,1.5vh,16px)] text-3xl font-bold text-white drop-shadow-[0_2px_10px_rgba(0,0,0,0.45)] sm:text-4xl">Page not found</h1>
        <div className="landing-subtitle mt-3 max-w-xl text-lg leading-relaxed text-white/90 drop-shadow-[0_2px_10px_rgba(0,0,0,0.45)]">
          The page you are looking for does not exist or has moved.
        </div>
        <div className="landing-eyebrow mt-[clamp(10px,2.5vh,24px)] max-w-xl rounded-xl border border-white/15 bg-white/10 px-4 py-3 text-sm leading-relaxed text-white/85 backdrop-blur-sm">
          <b className="text-white">Note:</b> This usually happens when a link is broken or outdated, or points to a page that has been
          moved or removed. Use the button below to return to the EasyOmicsMarker home page and start from there. If the
          problem continues, contact us at{" "}
          <a href="mailto:pharmacoomicslab@gmail.com" className="font-semibold text-[#67e8f9] underline-offset-2 hover:underline">pharmacoomicslab@gmail.com</a>.
        </div>
        <Link href="/"
          className="landing-cta group relative mt-[clamp(12px,3vh,32px)] inline-flex cursor-pointer items-center gap-2 overflow-hidden rounded-full bg-white px-8 py-3.5 text-lg font-semibold text-brand-700 shadow-[0_18px_44px_rgba(0,0,0,0.28)] transition-all duration-200 hover:-translate-y-0.5 hover:bg-cyan-50 active:translate-y-0">
          ← Back to the home page
        </Link>
        <div className="mt-[clamp(10px,2.5vh,24px)] text-xs font-semibold uppercase tracking-[0.18em] text-slate-300">CGU · The Pharmaco-Omics Lab</div>
      </div>
    </main>
  );
}
