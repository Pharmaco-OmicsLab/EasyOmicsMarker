// Tailwind CSS configuration: source paths to scan and the app's design tokens.
module.exports = {
  content: [
    "./app/**/*.{js,jsx}",
    "./components/**/*.{js,jsx}",
    "./lib/**/*.{js,jsx}",
  ],
  theme: {
    extend: {
      colors: {

        brand: {
          DEFAULT: "#1E40AF",
          fg: "#ffffff",
          50: "#eff4ff",
          100: "#dbe6ff",
          200: "#c3d4fb",
          500: "#2f5fd0",
          600: "#1E40AF",
          700: "#1b3a9c",
          800: "#17337f",
          900: "#0f1f35",
        },

        accent: {
          DEFAULT: "#B45309",
          soft: "#fdf3e7",
          600: "#B45309",
          700: "#92400e",
        },
        ink: {
          DEFAULT: "#0f172a",
          soft: "#475569",
          faint: "#94a3b8",
        },
      },
      fontFamily: {
        sans: ["var(--font-sans)", "system-ui", "sans-serif"],
        display: ["var(--font-display)", "var(--font-sans)", "sans-serif"],
        mono: ["var(--font-mono)", "ui-monospace", "monospace"],
      },
      boxShadow: {
        card: "0 1px 2px rgba(15,23,42,.04), 0 10px 30px -12px rgba(15,23,42,.14)",
        lift: "0 2px 4px rgba(15,23,42,.05), 0 18px 40px -14px rgba(30,64,175,.26)",
        glow: "0 0 0 1px rgba(30,64,175,.12), 0 10px 30px -8px rgba(30,64,175,.30)",
      },
      borderRadius: {
        xl2: "1.15rem",
      },
      keyframes: {
        floatIn: {
          "0%": { opacity: "0", transform: "translateY(10px)" },
          "100%": { opacity: "1", transform: "translateY(0)" },
        },
        popIn: {
          "0%": { opacity: "0", transform: "translateY(14px) scale(.96)" },
          "100%": { opacity: "1", transform: "translateY(0) scale(1)" },
        },
        shimmer: {
          "0%": { backgroundPosition: "0% 50%" },
          "100%": { backgroundPosition: "100% 50%" },
        },
      },
      animation: {
        "float-in": "floatIn .3s cubic-bezier(.22,1,.36,1) both",
        "pop-in": "popIn .42s cubic-bezier(.22,1,.36,1) both",
      },
    },
  },
  plugins: [],
};
