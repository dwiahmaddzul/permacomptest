// Vision workloads with ONNX Runtime Web (WebAssembly execution provider).
//   - image classification: YOLO26n-cls, 224 x 224 (ImageNet, 1000 classes)
//   - object detection: YOLO26n (default) and YOLO11n, at 320 and 640
import { fetchCached, summarize, yieldUI } from './util.js';

export const VISION_MODELS = {
  'yolo26n-cls': { task: 'classify', file: 'models/yolo26n-cls.onnx', labels: 'models/yolo26n-cls.labels.json', bytes: 11293168, gflops: { 224: 0.39 }, sizes: [224] },
  yolo26n: { task: 'detect', file: 'models/yolo26n.onnx', labels: 'models/yolo26n.labels.json', bytes: 10767118, gflops: { 320: 1.35, 640: 5.48 }, sizes: [320, 640] },
  yolo11n: { task: 'detect', file: 'models/yolo11n.onnx', labels: 'models/yolo11n.labels.json', bytes: 11525576, gflops: { 320: 1.62, 640: 6.54 }, sizes: [320, 640] },
};

// Size of the ONNX Runtime wasm (fetched once, then cached by the browser / service worker).
export const ORT_WASM_BYTES = 14848852;

let ortPromise = null;
let ortThreads = null;

export function ortInfo() {
  return { threads: ortThreads };
}

export function loadOrt(threads) {
  if (!ortPromise) {
    ortThreads = threads;
    ortPromise = (async () => {
      const ort = await import('../vendor/ort/ort.wasm.min.mjs');
      ort.env.wasm.wasmPaths = new URL('../vendor/ort/', import.meta.url).href;
      ort.env.wasm.numThreads = threads;
      ort.env.wasm.proxy = false;
      ort.env.logLevel = 'error';
      return ort;
    })();
    ortPromise.catch(() => { ortPromise = null; });
  }
  return ortPromise;
}

function makeCanvas(w, h) {
  if (typeof OffscreenCanvas === 'function') return new OffscreenCanvas(w, h);
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  return c;
}

export async function loadImage(url) {
  const res = await fetch(url);
  const blob = await res.blob();
  if (typeof createImageBitmap === 'function') {
    try { return await createImageBitmap(blob); } catch { /* fall through */ }
  }
  const img = new Image();
  img.decoding = 'async';
  img.src = URL.createObjectURL(blob);
  await img.decode();
  return img;
}

function rgbaToCHW(rgba, n) {
  const out = new Float32Array(3 * n);
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    out[i] = rgba[j] / 255;
    out[n + i] = rgba[j + 1] / 255;
    out[2 * n + i] = rgba[j + 2] / 255;
  }
  return out;
}

// Letterbox into s x s with grey (114) padding, like Ultralytics does.
function letterbox(img, s) {
  const c = makeCanvas(s, s);
  const g = c.getContext('2d', { willReadFrequently: true });
  g.fillStyle = 'rgb(114,114,114)';
  g.fillRect(0, 0, s, s);
  const iw = img.width, ih = img.height;
  const r = Math.min(s / iw, s / ih);
  const nw = Math.round(iw * r), nh = Math.round(ih * r);
  const dx = Math.floor((s - nw) / 2), dy = Math.floor((s - nh) / 2);
  g.imageSmoothingQuality = 'medium';
  g.drawImage(img, dx, dy, nw, nh);
  const data = g.getImageData(0, 0, s, s).data;
  return { chw: rgbaToCHW(data, s * s), r, dx, dy };
}

// Resize the short side to s, then centre-crop s x s (classification).
function centerCrop(img, s) {
  const c = makeCanvas(s, s);
  const g = c.getContext('2d', { willReadFrequently: true });
  const iw = img.width, ih = img.height;
  const r = s / Math.min(iw, ih);
  const nw = Math.round(iw * r), nh = Math.round(ih * r);
  g.imageSmoothingQuality = 'medium';
  g.drawImage(img, Math.floor((s - nw) / 2), Math.floor((s - nh) / 2), nw, nh);
  return rgbaToCHW(g.getImageData(0, 0, s, s).data, s * s);
}

function iou(a, b) {
  const x1 = Math.max(a.x1, b.x1), y1 = Math.max(a.y1, b.y1);
  const x2 = Math.min(a.x2, b.x2), y2 = Math.min(a.y2, b.y2);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const ua = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
  return ua > 0 ? inter / ua : 0;
}

// Output [1, 4 + nc, N]: cx, cy, w, h, then class scores. Per-class NMS.
export function decodeDetections(data, dims, lb, imgW, imgH, conf = 0.25, iouThr = 0.45) {
  const C = dims[1], N = dims[2], nc = C - 4;
  const cand = [];
  for (let j = 0; j < N; j++) {
    let best = conf, cls = -1;
    for (let c = 0; c < nc; c++) {
      const v = data[(4 + c) * N + j];
      if (v > best) { best = v; cls = c; }
    }
    if (cls < 0) continue;
    const cx = data[j], cy = data[N + j], w = data[2 * N + j], h = data[3 * N + j];
    cand.push({
      x1: Math.max(0, (cx - w / 2 - lb.dx) / lb.r),
      y1: Math.max(0, (cy - h / 2 - lb.dy) / lb.r),
      x2: Math.min(imgW, (cx + w / 2 - lb.dx) / lb.r),
      y2: Math.min(imgH, (cy + h / 2 - lb.dy) / lb.r),
      score: best,
      cls,
    });
  }
  cand.sort((a, b) => b.score - a.score);
  const keep = [];
  for (const b of cand) {
    if (keep.every((k) => k.cls !== b.cls || iou(k, b) <= iouThr)) keep.push(b);
    if (keep.length >= 100) break;
  }
  return keep;
}

async function timeRuns(session, feeds, { minRuns, maxRuns, budgetMs, onRun, signal }) {
  // Warm-up: one run, plus a second one if the first was quick.
  let t = performance.now();
  await session.run(feeds);
  const first = performance.now() - t;
  if (first < 600) await session.run(feeds);
  const lat = [];
  let out = null;
  const t0 = performance.now();
  while (lat.length < maxRuns && (lat.length < minRuns || performance.now() - t0 < budgetMs)) {
    if (signal?.aborted) throw new DOMException('aborted', 'AbortError');
    t = performance.now();
    out = await session.run(feeds);
    lat.push(performance.now() - t);
    onRun?.(lat.length);
    await yieldUI();
  }
  return { lat, out, firstMs: first };
}

const labelCache = new Map();
async function loadLabels(url) {
  if (!labelCache.has(url)) labelCache.set(url, fetch(url).then((r) => r.json()));
  return labelCache.get(url);
}

// Run one model. Returns timing per input size plus a sample prediction.
export async function runVisionModel(id, { threads, image, quick = false, onStep, onProgress, signal } = {}) {
  const spec = VISION_MODELS[id];
  const ort = await loadOrt(threads);
  onStep?.('download', id);
  const tDl = performance.now();
  const { buffer, cached } = await fetchCached(spec.file, { onProgress, signal });
  const downloadMs = performance.now() - tDl;
  const labels = await loadLabels(spec.labels);

  onStep?.('session', id);
  const tS = performance.now();
  const session = await ort.InferenceSession.create(new Uint8Array(buffer), {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  });
  const sessionMs = performance.now() - tS;
  const inputName = session.inputNames[0];

  const out = { id, task: spec.task, bytes: spec.bytes, cached, downloadMs, sessionMs, threads: ortThreads, sizes: {} };
  const runOpts = quick
    ? { minRuns: 2, maxRuns: 5, budgetMs: 800 }
    : { minRuns: 3, maxRuns: 20, budgetMs: 4000 };

  try {
    for (const s of spec.sizes) {
      onStep?.('run', id, s);
      const tp = performance.now();
      let feedData, lb = null;
      if (spec.task === 'detect') {
        lb = letterbox(image, s);
        feedData = lb.chw;
      } else {
        feedData = centerCrop(image, s);
      }
      const preMs = performance.now() - tp;
      const feeds = { [inputName]: new ort.Tensor('float32', feedData, [1, 3, s, s]) };
      const { lat, out: res, firstMs } = await timeRuns(session, feeds, { ...runOpts, signal, onRun: (k) => onStep?.('runN', id, s, k) });
      const o = res[session.outputNames[0]];
      const tq = performance.now();
      let pred;
      if (spec.task === 'detect') {
        const dets = decodeDetections(o.data, o.dims, lb, image.width, image.height);
        pred = dets.map((d) => ({ ...d, label: labels[d.cls] || String(d.cls) }));
      } else {
        const p = o.data;
        const idx = [...p.keys()].sort((a, b) => p[b] - p[a]).slice(0, 5);
        pred = idx.map((i) => ({ label: labels[i] || String(i), score: p[i] }));
      }
      const postMs = performance.now() - tq;
      const st = summarize(lat);
      out.sizes[s] = {
        size: s,
        gflops: spec.gflops[s],
        latency: st,
        fps: 1000 / st.median,
        firstMs,
        preMs,
        postMs,
        endToEndMs: st.median + preMs + postMs,
        pred,
      };
      await yieldUI();
    }
  } finally {
    try { await session.release(); } catch { /* old runtime */ }
  }
  return out;
}

// Draw detections over the original image, scaled to the canvas width.
export function drawDetections(canvas, image, dets, colors) {
  const w = canvas.clientWidth || 640;
  const scale = w / image.width;
  const h = Math.round(image.height * scale);
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  canvas.style.height = `${h}px`;
  const g = canvas.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.drawImage(image, 0, 0, w, h);
  g.lineWidth = 2;
  g.font = '600 13px system-ui, sans-serif';
  g.textBaseline = 'top';
  for (const d of dets) {
    const x = d.x1 * scale, y = d.y1 * scale, bw = (d.x2 - d.x1) * scale, bh = (d.y2 - d.y1) * scale;
    g.strokeStyle = colors.box;
    g.strokeRect(x, y, bw, bh);
    const text = `${d.label} ${(d.score * 100).toFixed(0)}%`;
    const tw = g.measureText(text).width + 8;
    const ty = y > 18 ? y - 18 : y;
    const tx = Math.max(0, Math.min(x - 1, w - tw));
    g.fillStyle = colors.box;
    g.fillRect(tx, ty, tw, 18);
    g.fillStyle = colors.text;
    g.fillText(text, tx + 4, ty + 2);
  }
}
