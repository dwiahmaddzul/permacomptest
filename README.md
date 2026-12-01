# PermaCompTest

**Can this (old) phone still run AI?** A WebAssembly benchmark that runs entirely
in the browser and tells you which local AI workloads a device can handle: small
language models, object detection, image classification, plus the raw CPU,
memory and thermal numbers behind them.

Live: **https://permacomptest.dwiahmad.com**

Permacomputing asks us to keep hardware in use for as long as possible and to
choose software that fits the machines we already have. Before turning a retired
phone into a camera trap, a field-notes assistant or an acoustic sensor, it helps
to know what it can actually compute. PermaCompTest answers that in a few minutes,
with no install, no account and no server-side processing.

> Bahasa Indonesia: PermaCompTest menguji langsung di peramban apakah sebuah HP
> (terutama HP lama) masih sanggup menjalankan AI secara lokal: LLM kecil, deteksi
> objek, klasifikasi gambar, serta kemampuan CPU, memori, dan ketahanan panasnya.
> Semua berjalan di perangkat, tidak ada data yang dikirim ke server. Antarmuka
> tersedia dalam Bahasa Indonesia dan English.

## What it measures

| Test | What runs | Reported |
|---|---|---|
| Device profile | Browser APIs only | cores, approximate RAM, WebAssembly features (SIMD, relaxed SIMD, threads, JSPI), WebGPU adapter, GPU name, storage quota, battery |
| CPU compute | Hand-written C kernels compiled to three WebAssembly builds (scalar, SIMD128, relaxed SIMD with FMA) | f32 GEMM GFLOPS and int8 dot-product GOPS on 1 thread and on all threads, per-thread spread (big.LITTLE), memory read/copy bandwidth, largest reservable wasm memory |
| Heat endurance | All-core GEMM for 30, 60 or 180 s | throughput per second, early peak vs. held performance, battery drop |
| Image classification | YOLO26n-cls (ImageNet, 224 px) on ONNX Runtime Web, WebAssembly backend | median and p90 latency, end-to-end time, top-5 on a test photo |
| Object detection | YOLO26n (and optionally YOLO11n) at 320 and 640 px | median and p90 latency, FPS, detections drawn on a test photo |
| Language model | llama.cpp via [wllama](https://github.com/ngxson/wllama): SmolLM2 135M, LFM2 350M, Qwen2.5 0.5B, LFM2.5 1.2B, or any GGUF URL | prompt processing (pp) and generation (tg) speed in tokens/s, timed by llama.cpp itself, optional WebGPU run, a sample answer |

The verdict section turns those numbers into plain statements (for example
"one image every 2 seconds: suits camera traps") and the estimates section scales
the measured results to larger models: vision by operation count, LLMs by file
size, because token generation is limited by memory bandwidth. Estimates are
labelled as estimates.

### Verdict thresholds

| Workload | Capable | Limited | Not practical |
|---|---|---|---|
| Object detection, YOLO26n | at least 4 FPS at 320 px (real-time at 15 FPS) | 0.5 to 4 FPS at 320 px | below 0.5 FPS |
| Image classification, YOLO26n-cls | up to 250 ms per image | up to 1.5 s | slower |
| LLM generation | at least 4 tokens/s (about reading speed) | 1.5 to 4 tokens/s | below 1.5 tokens/s |
| Heat endurance | keeps at least 85% of the early peak | 65 to 85% | below 65% |

Browser numbers are usually lower than native apps on the same phone, so treat
them as an honest lower bound.

## Privacy and data use

- Everything runs locally. Results stay in the page until you download the JSON
  or copy a share link; a share link stores the results in the URL fragment
  (`#r=...`), which browsers never send to the server.
- No analytics, no cookies, no third-party scripts.
- Download sizes are shown before a test starts. Vision models (about 11 MB each)
  and the runtimes are cached by the browser; GGUF models are cached in the
  browser's private storage (OPFS) and can be deleted from the page.

## How it works

- **No build step.** Plain HTML, CSS and ES modules; `vendor/` holds the runtime
  files copied from npm, so the folder can be served as-is.
- **Threads on a static host.** WebAssembly threads need `SharedArrayBuffer`,
  which needs a cross-origin isolated page (COOP + COEP headers). GitHub Pages
  cannot send custom headers, so `coi.js` registers `sw.js`, a service worker
  that adds the headers, and reloads once. The same worker caches the app for
  offline use. `_headers` (Cloudflare Pages, Netlify) and `.htaccess` (Apache,
  LiteSpeed) give native headers on hosts that support them.
- **Kernels.** `kernels/kernels.c` is built with plain clang and wasm-ld, no
  Emscripten and no libc, into three ~4 KB modules. Each benchmark runs in its
  own Web Worker; the all-thread runs share a wall-clock start and end so the
  per-thread rates add up honestly.
- **Old browsers.** Without WebAssembly SIMD the model tests are skipped and the
  page says why; the scalar CPU kernels still run. Safari and browsers without
  JSPI or relaxed SIMD use the wllama compat build.

## Run it locally

```bash
git clone https://github.com/dwiahmaddzul/permacomptest
cd permacomptest
node scripts/serve.mjs            # http://localhost:8080 with COOP/COEP headers
node scripts/serve.mjs --no-coi   # like GitHub Pages: the service worker isolates the page
```

Any static server works; Node 18 or newer is only needed for the helper scripts.

### Maintenance

```bash
npm install                       # runtime packages and the test driver
npm run vendor                    # refresh vendor/ from node_modules
bash kernels/build.sh             # rebuild wasm/kernels-*.wasm (clang with the wasm32 target + wasm-ld)
python3 scripts/export_models.py  # re-export the YOLO models (needs ultralytics, onnx, onnxslim)
python3 scripts/make_test_gguf.py test/fixtures/tiny-random-llama.gguf
```

### Tests

`test/smoke.mjs` drives a local Chrome through every test in quick mode,
including the LLM path with a tiny random-weight GGUF fixture, checks the share
link round trip and the service-worker isolation path, and saves screenshots to
`test/out/`.

```bash
PORT=8080 node scripts/serve.mjs & PORT=8081 node scripts/serve.mjs --no-coi &
CHROME=/path/to/chrome node test/smoke.mjs
```

## Results file

`Download JSON` saves a `permacomptest/1` document with the device profile,
every measurement and the per-run timings, for collecting results across
devices.

## Roadmap

- Bioacoustics: a BirdNET-class audio classifier, timed per 3-second window, for
  low-tech field recorders
- Speech recognition (Whisper tiny) real-time factor
- WebGPU runs for the vision models
- An opt-in community results table
- Energy per inference from the battery drop during long runs

## Licence

Code: MIT, see `LICENSE`. Bundled runtimes, models and the test photo keep their
own licences, see `THIRD_PARTY_NOTICES.md`. The Ultralytics YOLO weights and the
sample photo are AGPL-3.0.

Made by Dwi Ahmad Dzulhijjah.
