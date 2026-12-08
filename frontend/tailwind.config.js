/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ["Inter", "Segoe UI", "system-ui", "sans-serif"],
        mono: ["JetBrains Mono", "Cascadia Code", "Consolas", "monospace"],
      },
      colors: {
        ink: { 950: "#070a0f", 900: "#0b1018", 850: "#0f1620", 800: "#141c28", 700: "#1d2735", 600: "#2a3646", 500: "#3c4a5e" },
        obs: "#22d3ee",
        inf: "#f59e0b",
        una: "#64748b",
      },
    },
  },
  plugins: [],
};
