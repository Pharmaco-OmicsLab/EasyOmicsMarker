// Next.js configuration for the web app.
import { readFileSync } from "node:fs";

// Exact installed versions of the web stack (from package-lock.json), cited in the report.
const lock = JSON.parse(readFileSync(new URL("./package-lock.json", import.meta.url), "utf8"));
const WEB_STACK = Object.fromEntries(["next", "react", "react-dom", "tailwindcss", "lucide-react"]
  .map((name) => [name, lock.packages?.[`node_modules/${name}`]?.version || "unknown"]));

// Path the app is served under (for example "/easyomicsmarker"), empty to serve it at the root of its domain.
const basePath = (process.env.NEXT_PUBLIC_BASE_PATH || "").replace(/\/+$/, "");

const nextConfig = {
  reactStrictMode: true,
  basePath,
  env: { WEB_STACK: JSON.stringify(WEB_STACK) },
};

export default nextConfig;
