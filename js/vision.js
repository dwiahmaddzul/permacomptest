// Vision workloads with ONNX Runtime Web (WebAssembly execution provider).
//   - image classification: YOLO26n-cls, 224 x 224 (ImageNet, 1000 classes)
//   - object detection: YOLO26n (default) and YOLO11n, at 320 and 640
import { fetchCached, sleep, summarize, yieldUI } from './util.js';

export const VISION_MODELS = {
  'yolo26n-cls': { task: 'classify', file: 'models/yolo26n-cls.onnx', labels: 'models/yolo26n-cls.labels.json', bytes: 11293168, wire: 8520000, gflops: { 224: 0.39 }, sizes: [224] },
  yolo26n: { task: 'detect', file: 'models/yolo26n.onnx', labels: 'models/yolo26n.labels.json', bytes: 10767118, wire: 8670988, gflops: { 320: 1.35, 640: 5.48 }, sizes: [320, 640] },
  yolo11n: { task: 'detect', file: 'models/yolo11n.onnx', labels: 'models/yolo11n.labels.json', bytes: 11525576, wire: 9360000, gflops: { 320: 1.62, 640: 6.54 }, sizes: [320, 640] },
  'yolo26n-pose': { task: 'pose', file: 'models/yolo26n-pose.onnx', labels: 'models/yolo26n-pose.labels.json', bytes: 12692683, wire: 10440000, gflops: { 320: 1.87, 640: 7.57 }, sizes: [320, 640] },
  'yolo26n-seg': { task: 'segment', file: 'models/yolo26n-seg.onnx', labels: 'models/yolo26n-seg.labels.json', bytes: 11987086, wire: 9760000, gflops: { 320: 2.29, 640: 9.25 }, sizes: [320, 640] },
  // int8 version of yolo26n (scripts/quantize_models.py). Not part of the benchmark:
  // the /optimize page measures it against yolo26n and the live camera can use it.
  'yolo26n-int8': { task: 'detect', file: 'models/yolo26n-int8.onnx', labels: 'models/yolo26n.labels.json', bytes: 4285039, wire: 2630000, gflops: { 320: 1.35, 640: 5.48 }, sizes: [320, 640], variantOf: 'yolo26n', precision: 'int8' },
};

// Masks are only kept in memory for drawing; they never go into reports.
const maskStore = new Map();
export function masksFor(id, size) { return maskStore.get(`${id}@${size}`) || null; }

// Size of the ONNX Runtime wasm (fetched once, then cached by the browser / service worker).
// `wire` sizes are what actually travels: GitHub Pages serves these files gzip-compressed.
export const ORT_WASM_BYTES = 14848852;
export const ORT_WASM_WIRE = 3865346;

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

// Pixel size of an image, bitmap, canvas or video frame.
function srcSize(img) {
  return [img.videoWidth || img.naturalWidth || img.width, img.videoHeight || img.naturalHeight || img.height];
}

// Letterbox into s x s with grey (114) padding, like Ultralytics does.
export function letterbox(img, s) {
  const c = makeCanvas(s, s);
  const g = c.getContext('2d', { willReadFrequently: true });
  g.fillStyle = 'rgb(114,114,114)';
  g.fillRect(0, 0, s, s);
  const [iw, ih] = srcSize(img);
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

export function iou(a, b) {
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

function nmsKeep(cand, iouThr, maxDet, perClass = true) {
  cand.sort((a, b) => b.score - a.score);
  const keep = [];
  for (const b of cand) {
    if (keep.every((k) => (perClass && k.cls !== b.cls) || iou(k, b) <= iouThr)) keep.push(b);
    if (keep.length >= maxDet) break;
  }
  return keep;
}

// Output [1, 56, N]: cx, cy, w, h, person score, then 17 x (x, y, visibility).
export function decodePose(data, dims, lb, imgW, imgH, conf = 0.25, iouThr = 0.45) {
  const N = dims[2];
  const nk = Math.floor((dims[1] - 5) / 3);
  const cand = [];
  for (let j = 0; j < N; j++) {
    const score = data[4 * N + j];
    if (score < conf) continue;
    const cx = data[j], cy = data[N + j], w = data[2 * N + j], h = data[3 * N + j];
    const kpts = [];
    for (let k = 0; k < nk; k++) {
      kpts.push([
        Math.round(((data[(5 + 3 * k) * N + j] - lb.dx) / lb.r) * 10) / 10,
        Math.round(((data[(6 + 3 * k) * N + j] - lb.dy) / lb.r) * 10) / 10,
        Math.round(data[(7 + 3 * k) * N + j] * 100) / 100,
      ]);
    }
    cand.push({
      x1: Math.max(0, (cx - w / 2 - lb.dx) / lb.r), y1: Math.max(0, (cy - h / 2 - lb.dy) / lb.r),
      x2: Math.min(imgW, (cx + w / 2 - lb.dx) / lb.r), y2: Math.min(imgH, (cy + h / 2 - lb.dy) / lb.r),
      score, cls: 0, kpts,
    });
  }
  return nmsKeep(cand, iouThr, 30, false);
}

// output0 [1, 4 + nc + nm, N] and prototypes [1, nm, mh, mw] (YOLO segmentation).
export function decodeSegmentation(data, dims, protos, pdims, lb, s, imgW, imgH, conf = 0.25, iouThr = 0.45, maxDet = 20) {
  const N = dims[2], nm = pdims[1], mh = pdims[2], mw = pdims[3];
  const nc = dims[1] - 4 - nm;
  const cand = [];
  for (let j = 0; j < N; j++) {
    let best = conf, cls = -1;
    for (let c = 0; c < nc; c++) {
      const v = data[(4 + c) * N + j];
      if (v > best) { best = v; cls = c; }
    }
    if (cls < 0) continue;
    const cx = data[j], cy = data[N + j], w = data[2 * N + j], h = data[3 * N + j];
    cand.push({ bx1: cx - w / 2, by1: cy - h / 2, bx2: cx + w / 2, by2: cy + h / 2, x1: cx - w / 2, y1: cy - h / 2, x2: cx + w / 2, y2: cy + h / 2, score: best, cls, j });
  }
  const keep = nmsKeep(cand, iouThr, maxDet, true);
  const sx = mw / s, sy = mh / s;
  const plane = mh * mw;
  const masks = [];
  for (const d of keep) {
    const coef = new Float32Array(nm);
    for (let k = 0; k < nm; k++) coef[k] = data[(4 + nc + k) * N + d.j];
    const m = new Uint8Array(plane);
    const x0 = Math.max(0, Math.floor(d.bx1 * sx)), x1 = Math.min(mw, Math.ceil(d.bx2 * sx));
    const y0 = Math.max(0, Math.floor(d.by1 * sy)), y1 = Math.min(mh, Math.ceil(d.by2 * sy));
    let area = 0;
    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) {
        const o = y * mw + x;
        let v = 0;
        for (let k = 0; k < nm; k++) v += coef[k] * protos[k * plane + o];
        if (v > 0) { m[o] = 1; area++; }
      }
    }
    masks.push(m);
    d.maskArea = Math.round((area / (sx * sy)) / (lb.r * lb.r)); // in original-image pixels
    d.x1 = Math.max(0, (d.bx1 - lb.dx) / lb.r); d.y1 = Math.max(0, (d.by1 - lb.dy) / lb.r);
    d.x2 = Math.min(imgW, (d.bx2 - lb.dx) / lb.r); d.y2 = Math.min(imgH, (d.by2 - lb.dy) / lb.r);
    delete d.bx1; delete d.by1; delete d.bx2; delete d.by2; delete d.j;
  }
  return { dets: keep, masks, mh, mw };
}

// Warm up until the last three runs agree within 15%, or the time is up.
// The first runs of a WebAssembly runtime are slow while the browser compiles
// optimised code in the background (about a second on a fast laptop, longer on
// a phone), so the first model of a session also warms up for at least minMs.
// During that first warm-up the loop pauses between runs: when every core is
// busy with inference, the browser's background compiler gets no time and the
// fast code can arrive late, after the timed runs have started.
// Returns { first, runs, ms, last }: first-run latency, warm-up runs, warm-up time, last three runs.
export async function settle(run, { minMs = 0, maxMs = 3000, minRuns = 3, maxRuns = 15, tol = 0.15, signal } = {}) {
  const t0 = performance.now();
  const lat = [];
  for (;;) {
    if (signal?.aborted) throw new DOMException('aborted', 'AbortError');
    const t = performance.now();
    await run();
    lat.push(performance.now() - t);
    if (minMs > 0 && performance.now() - t0 < minMs) await sleep(Math.min(100, lat[lat.length - 1]));
    const last = lat.slice(-3);
    const stable = lat.length >= minRuns && Math.max(...last) - Math.min(...last) <= tol * Math.min(...last);
    const elapsed = performance.now() - t0;
    if (elapsed >= maxMs) break;
    if (elapsed >= minMs && (stable || lat.length >= maxRuns)) break;
  }
  return { first: lat[0], runs: lat.length, ms: performance.now() - t0, last: lat.slice(-3).map((x) => Math.round(x * 10) / 10) };
}

let ortWarm = false;
// Warm-up limits for the next timed model: longer for the first one of the session.
export function warmPlan(quick) {
  const first = !ortWarm;
  ortWarm = true;
  if (first) return { minMs: quick ? 2000 : 3000, maxMs: quick ? 5000 : 7000 };
  return { minMs: 0, maxMs: quick ? 1500 : 3000 };
}

async function timeRuns(session, feeds, { minRuns, maxRuns, budgetMs, quick, onRun, signal }) {
  const warm = await settle(() => session.run(feeds), { ...warmPlan(quick), signal });
  const lat = [];
  let out = null;
  const t0 = performance.now();
  while (lat.length < maxRuns && (lat.length < minRuns || performance.now() - t0 < budgetMs)) {
    if (signal?.aborted) throw new DOMException('aborted', 'AbortError');
    const t = performance.now();
    out = await session.run(feeds);
    lat.push(performance.now() - t);
    onRun?.(lat.length);
    await yieldUI();
  }
  return { lat, out, firstMs: warm.first, warm };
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
    ? { minRuns: 2, maxRuns: 5, budgetMs: 800, quick }
    : { minRuns: 3, maxRuns: 20, budgetMs: 4000, quick };

  try {
    for (const s of spec.sizes) {
      onStep?.('run', id, s);
      const tp = performance.now();
      let feedData, lb = null;
      if (spec.task === 'classify') {
        feedData = centerCrop(image, s);
      } else {
        lb = letterbox(image, s);
        feedData = lb.chw;
      }
      const preMs = performance.now() - tp;
      const feeds = { [inputName]: new ort.Tensor('float32', feedData, [1, 3, s, s]) };
      const { lat, out: res, firstMs, warm } = await timeRuns(session, feeds, { ...runOpts, signal, onRun: (k) => onStep?.('runN', id, s, k) });
      const o = res[session.outputNames[0]];
      const tq = performance.now();
      let pred;
      if (spec.task === 'detect') {
        const dets = decodeDetections(o.data, o.dims, lb, image.width, image.height);
        pred = dets.map((d) => ({ ...d, label: labels[d.cls] || String(d.cls) }));
      } else if (spec.task === 'pose') {
        pred = decodePose(o.data, o.dims, lb, image.width, image.height).map((d) => ({ ...d, label: labels[0] || 'person' }));
      } else if (spec.task === 'segment') {
        const pr = res[session.outputNames[1]];
        const seg = decodeSegmentation(o.data, o.dims, pr.data, pr.dims, lb, s, image.width, image.height);
        maskStore.set(`${id}@${s}`, { masks: seg.masks, mh: seg.mh, mw: seg.mw, lb: { r: lb.r, dx: lb.dx, dy: lb.dy }, s });
        pred = seg.dets.map((d) => ({ ...d, label: labels[d.cls] || String(d.cls) }));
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
        warmRuns: warm.runs,
        warmMs: Math.round(warm.ms),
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

// A detector that stays loaded, for live camera frames.
export async function createDetector(id = 'yolo26n', { threads, size = 320, onProgress, signal } = {}) {
  const spec = VISION_MODELS[id];
  const ort = await loadOrt(threads);
  const { buffer } = await fetchCached(spec.file, { onProgress, signal });
  const labels = await loadLabels(spec.labels);
  const session = await ort.InferenceSession.create(new Uint8Array(buffer), { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
  const inputName = session.inputNames[0];
  return {
    size,
    async detect(source) {
      const [w, h] = srcSize(source);
      const lb = letterbox(source, size);
      const t = performance.now();
      const res = await session.run({ [inputName]: new ort.Tensor('float32', lb.chw, [1, 3, size, size]) });
      const inferMs = performance.now() - t;
      const o = res[session.outputNames[0]];
      const dets = decodeDetections(o.data, o.dims, lb, w, h).map((d) => ({ ...d, label: labels[d.cls] || String(d.cls) }));
      return { dets, inferMs };
    },
    async release() {
      try { await session.release(); } catch { /* old runtime */ }
    },
  };
}

// COCO keypoint skeleton (1-based pairs, as used by Ultralytics).
const SKELETON = [[16, 14], [14, 12], [17, 15], [15, 13], [12, 13], [6, 12], [7, 13], [6, 7], [6, 8], [7, 9], [8, 10], [9, 11], [2, 3], [1, 2], [1, 3], [2, 4], [3, 5], [4, 6], [5, 7]];

// Draw predictions over the original image, scaled to the canvas width.
// task: 'detect' | 'pose' | 'segment'; seg: masks from masksFor() (optional).
export function drawDetections(canvas, image, dets, colors, task = 'detect', seg = null) {
  const [iw, ih] = srcSize(image);
  const w = canvas.clientWidth || 640;
  const scale = w / iw;
  const h = Math.round(ih * scale);
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  canvas.style.height = `${h}px`;
  const g = canvas.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.drawImage(image, 0, 0, w, h);

  if (task === 'segment' && seg && seg.masks.length) {
    const mc = document.createElement('canvas');
    mc.width = seg.mw; mc.height = seg.mh;
    const mg = mc.getContext('2d');
    const imgData = mg.createImageData(seg.mw, seg.mh);
    const palette = colors.masks || [[47, 111, 163]];
    seg.masks.forEach((m, i) => {
      const [r, gg, b] = palette[i % palette.length];
      for (let p = 0; p < m.length; p++) {
        if (!m[p]) continue;
        const o = p * 4;
        imgData.data[o] = r; imgData.data[o + 1] = gg; imgData.data[o + 2] = b; imgData.data[o + 3] = 120;
      }
    });
    mg.putImageData(imgData, 0, 0);
    const k = seg.mw / seg.s;
    const nw = iw * seg.lb.r, nh = ih * seg.lb.r;
    g.imageSmoothingEnabled = true;
    g.drawImage(mc, seg.lb.dx * k, seg.lb.dy * k, nw * k, nh * k, 0, 0, w, h);
  }

  g.lineWidth = 2;
  g.font = '600 13px system-ui, sans-serif';
  g.textBaseline = 'top';
  for (const d of dets) {
    const x = d.x1 * scale, y = d.y1 * scale, bw = (d.x2 - d.x1) * scale, bh = (d.y2 - d.y1) * scale;
    g.strokeStyle = colors.box;
    g.globalAlpha = task === 'pose' ? 0.45 : 1;
    g.strokeRect(x, y, bw, bh);
    g.globalAlpha = 1;
    if (task === 'pose' && d.kpts) {
      g.strokeStyle = colors.pose || colors.box;
      g.lineWidth = 3;
      for (const [a, b] of SKELETON) {
        const p = d.kpts[a - 1], q = d.kpts[b - 1];
        if (!p || !q || p[2] < 0.5 || q[2] < 0.5) continue;
        g.beginPath();
        g.moveTo(p[0] * scale, p[1] * scale);
        g.lineTo(q[0] * scale, q[1] * scale);
        g.stroke();
      }
      g.fillStyle = colors.text;
      for (const p of d.kpts) {
        if (p[2] < 0.5) continue;
        g.beginPath();
        g.arc(p[0] * scale, p[1] * scale, 3.5, 0, Math.PI * 2);
        g.fill();
        g.strokeStyle = colors.pose || colors.box;
        g.lineWidth = 1.5;
        g.stroke();
      }
      g.lineWidth = 2;
      continue;
    }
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
