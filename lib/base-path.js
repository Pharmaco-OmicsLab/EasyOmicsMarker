// Path the app is served under, for example "/easyomicsmarker" for easyverse.app/easyomicsmarker.
// Set NEXT_PUBLIC_BASE_PATH when building; leave it unset to serve the app at the root of its domain.
export const BASE_PATH = (process.env.NEXT_PUBLIC_BASE_PATH || "").replace(/\/+$/, "");

// URL of a file in public/, such as "/logo.png", under the base path.
export const asset = (path) => `${BASE_PATH}${path}`;

// CSS variables holding the URLs of images used in the stylesheet (landing background and cursors),
// so globals.css works under any base path.
const CURSORS = ["grab", "grabbing", "pointer", "not-allowed"];
const SCALES = [["1", ""], ["125", "@1.25x"], ["15", "@1.5x"], ["2", "@2x"], ["3", "@3x"]];
export const assetCssVars = () => [
  `--asset-landing: url("${asset("/landing-cgu-dsc-3851.jpg")}");`,
  ...CURSORS.flatMap((c) => SCALES.map(([k, s]) => `--cursor-${c}-${k}: url("${asset(`/cursors/${c}${s}.png`)}");`)),
].join("");
