// Copy the runtime files we need from node_modules into vendor/.
// The site has no build step: vendor/ is committed so it can be served as-is.
import { cpSync, mkdirSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const nm = join(root, 'node_modules');
const out = join(root, 'vendor');

const files = [
  // onnxruntime-web: WASM execution provider only (no WebGPU/WebGL bundles)
  ['onnxruntime-web/dist/ort.wasm.min.mjs', 'ort/ort.wasm.min.mjs'],
  ['onnxruntime-web/dist/ort-wasm-simd-threaded.mjs', 'ort/ort-wasm-simd-threaded.mjs'],
  ['onnxruntime-web/dist/ort-wasm-simd-threaded.wasm', 'ort/ort-wasm-simd-threaded.wasm'],
  // wllama (llama.cpp): one wasm for single- and multi-thread, plus the Safari/old-browser compat build
  ['@wllama/wllama/esm/index.min.js', 'wllama/wllama.min.js'],
  ['@wllama/wllama/esm/wasm/wllama.wasm', 'wllama/wllama.wasm'],
  ['@wllama/wllama/LICENCE', 'wllama/LICENSE'],
  ['@wllama/wllama-compat/wasm/wllama.wasm', 'wllama-compat/wllama.wasm'],
  // feature detection
  ['wasm-feature-detect/dist/esm/index.js', 'wasm-feature-detect/index.js'],
  ['wasm-feature-detect/LICENSE', 'wasm-feature-detect/LICENSE', true],
];

rmSync(out, { recursive: true, force: true });
for (const [src, dst, optional] of files) {
  const from = join(nm, src);
  const to = join(out, dst);
  try {
    statSync(from);
  } catch {
    if (optional) { console.warn(`skip (missing): ${src}`); continue; }
    throw new Error(`missing ${from}. Run "npm install" first.`);
  }
  mkdirSync(dirname(to), { recursive: true });
  cpSync(from, to);
  console.log(`${dst}  ${(statSync(to).size / 1048576).toFixed(2)} MB`);
}

// onnxruntime-web ships without a LICENSE file in its npm package; it is MIT.
writeFileSync(join(out, 'ort/LICENSE'), `MIT License

Copyright (c) Microsoft Corporation

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
`);
console.log('ort/LICENSE written');
