import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// VetDana web — 100% static, zero external API calls, Cloudflare Pages ready.
export default defineConfig({
  plugins: [react()],
  build: {
    target: "es2022",
    sourcemap: false,
  },
  test: {
    environment: "node",
    globals: true,
    include: ["tests/**/*.test.ts"],
  },
});
