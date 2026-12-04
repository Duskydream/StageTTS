import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

function resolveBackendTarget(): string {
  const explicit = process.env.VITE_BACKEND_URL?.trim();
  if (explicit) {
    return explicit.replace(/\/+$/, "");
  }
  const rawHost = (process.env.BACKEND_HOST || "127.0.0.1").trim();
  const normalizedHost = rawHost === "0.0.0.0" || rawHost === "::" || !rawHost ? "127.0.0.1" : rawHost;
  const host =
    normalizedHost.includes(":") && !normalizedHost.startsWith("[")
      ? `[${normalizedHost}]`
      : normalizedHost;
  const port = (process.env.BACKEND_PORT || "8000").trim() || "8000";
  return `http://${host}:${port}`;
}

const backendTarget = resolveBackendTarget();

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    // pixi 只能有一份，否则插件和应用的 Ticker 不是同一个，模型不会更新
    dedupe: ["pixi.js"],
  },
  build: {
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (!id.includes("node_modules")) return undefined;
          // pixi-live2d-display 依赖运行时动态注入的 window.Live2DCubismCore，必须保持异步独立分包，绝不可与 pixi.js 静态合并
          if (id.includes("pixi-live2d-display")) return "vendor-live2d";
          if (id.includes("pixi.js") || id.includes("@pixi/")) return "vendor-pixi";
          if (id.includes("pinyin-pro")) return "vendor-pinyin";
          if (id.includes("@xyflow") || id.includes("d3-")) return "vendor-flow";
          if (id.includes("wavesurfer")) return "vendor-audio";
          if (id.includes("lucide-react")) return "vendor-icons";
          return "vendor";
        },
      },
    },
  },
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: backendTarget,
        changeOrigin: true,
        ws: true,
        timeout: 1800000,
        proxyTimeout: 1800000,
      },
      "/workspace": {
        target: backendTarget,
        changeOrigin: true,
      },
      "/assets": {
        target: backendTarget,
        changeOrigin: true,
      },
    },
  },
});
