// Root layout: loads global styles and fonts and wraps every page.
import "katex/dist/katex.min.css";
import "./globals.css";
import localFont from "next/font/local";
import { assetCssVars } from "@/lib/base-path";

// ---- Fonts ----
// Bundled from app/fonts (variable fonts, SIL OFL), so builds never download from Google Fonts.
// Body text font.
const inter = localFont({
  src: "./fonts/inter.woff2",
  weight: "100 900",
  variable: "--font-sans",
  display: "swap",
});

// Display font for headings.
const spaceGrotesk = localFont({
  src: "./fonts/space-grotesk.woff2",
  weight: "300 700",
  variable: "--font-display",
  display: "swap",
});

// Monospace font for code and numbers.
const jetbrains = localFont({
  src: "./fonts/jetbrains-mono.woff2",
  weight: "100 800",
  variable: "--font-mono",
  display: "swap",
});

// Default page metadata.
export const metadata = {
  title: "EasyOmicsMarker",
  description:
    "The bench scientist's engine for omics biomarker discovery and validation — CGU, The Pharmaco-Omics Lab.",
};

// Root HTML shell that exposes the font CSS variables to every page.
export default function RootLayout({ children }) {
  return (
    <html lang="en" className={`${inter.variable} ${spaceGrotesk.variable} ${jetbrains.variable}`}>
      <body className="font-sans">
        <style dangerouslySetInnerHTML={{ __html: `:root{${assetCssVars()}}` }} />
        {children}
      </body>
    </html>
  );
}
