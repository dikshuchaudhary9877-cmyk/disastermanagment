import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Transformers.js pulls optional Node-only deps (onnxruntime-node, sharp) that
  // must not be bundled; the model runs in the browser (WASM/WebGPU) here.
  serverExternalPackages: ["@huggingface/transformers"],
  turbopack: {
    resolveAlias: {
      "onnxruntime-node": { browser: "./src/lib/empty-module.ts" },
      sharp: { browser: "./src/lib/empty-module.ts" },
    },
  },
};

export default nextConfig;
