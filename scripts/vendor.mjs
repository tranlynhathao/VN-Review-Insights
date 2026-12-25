// Copy the two browser libraries from node_modules into web/vendor, so the page loads nothing from elsewhere.
import { copyFileSync, mkdirSync } from 'node:fs';

const out = new URL('../web/vendor/', import.meta.url);
mkdirSync(out, { recursive: true });
for (const [from, name] of [
  ['onnxruntime-web/dist', 'ort.wasm.min.mjs'],
  ['onnxruntime-web/dist', 'ort-wasm-simd-threaded.mjs'],
  ['onnxruntime-web/dist', 'ort-wasm-simd-threaded.wasm'],
  ['@huggingface/tokenizers/dist', 'tokenizers.min.mjs'],
]) copyFileSync(new URL(`../node_modules/${from}/${name}`, import.meta.url), new URL(name, out));
