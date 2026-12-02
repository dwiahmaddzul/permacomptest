// Setel ("Optimize for my device"): find the settings that suit this device,
// measured on the device itself instead of guessed from the number of cores.
//   1. Thread scaling with the hand-written WASM kernels, free and synchronised
//   2. ONNX Runtime with several thread counts and the real model (YOLO26n,
//      320 px), each in its own worker because the count is fixed at start-up
//   3. YOLO26n input sizes at the best thread count
// recipe() turns the numbers into settings: threads per runtime, an input size
// per job, and station settings. Pure functions apart from runTune().
import { runScaling } from './cpu.js';
import { VISION_MODELS } from './vision.js';
import { fetchCached } from './util.js';

export const TUNE_SIZES = [256, 320, 416, 512, 640];
const SLOW_MS = 1500; // above this per frame, larger inputs are estimated instead of timed
const WORKER_URL = new URL('./ort-tune-worker.js', import.meta.url);
const ORT_URL = new URL('../vendor/ort/ort.wasm.min.mjs', import.meta.url).href;
const WASM_PATHS = new URL('../vendor/ort/', import.meta.url).href;

class OrtWorker {
  constructor() {
    this.w = new Worker(WORKER_URL, { type: 'module' });
    this.seq = 0;
    this.pending = new Map();
    this.w.onmessage = (e) => {
      const m = e.data;
      const p = this.pending.get(m.id);
      if (!p) return;
      this.pending.delete(m.id);
      clearTimeout(p.timer);
      if (m.ok) p.resolve(m); else p.reject(new Error(m.error));
    };
    this.w.onerror = (e) => this.fail(new Error(e.message || 'worker failed'));
  }
  call(msg, timeoutMs = 180000) {
    const id = ++this.seq;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => { this.pending.delete(id); reject(new Error('timed out')); }, timeoutMs);
      this.pending.set(id, { resolve, reject, timer });
      this.w.postMessage({ ...msg, id });
    });
  }
  fail(err) {
    for (const p of this.pending.values()) { clearTimeout(p.timer); p.reject(err); }
    this.pending.clear();
  }
  terminate() {
    this.w.terminate();
    this.fail(new Error('stopped'));
  }
}

const live = new Set();
export function stopTune() {
  for (const w of live) w.terminate();
  live.clear();
}

// Smallest k within `frac` of the best: more threads than that buy little.
export function knee(curve, frac = 0.9) {
  if (!curve?.length) return null;
  const max = Math.max(...curve.map((c) => c.gflops));
  return curve.find((c) => c.gflops >= frac * max)?.k ?? curve[0].k;
}

const estimateMs = (ms320, s) => ms320 * (VISION_MODELS.yolo26n.gflops[640] / VISION_MODELS.yolo26n.gflops[320]) * ((s / 320) ** 2) / 4;

// Time YOLO26n in a fresh worker with k threads at the given sizes.
async function timeOrt(k, sizes, { quick, first, signal }) {
  const w = new OrtWorker();
  live.add(w);
  try {
    const init = await w.call({ cmd: 'init', ortUrl: ORT_URL, wasmPaths: WASM_PATHS, threads: k, modelUrl: new URL(VISION_MODELS.yolo26n.file, location.href).href });
    const out = { k, sessionMs: init.sessionMs, isolated: init.isolated, sizes: {} };
    for (const s of sizes) {
      if (signal?.aborted) throw new DOMException('aborted', 'AbortError');
      const slow = Object.values(out.sizes).find((r) => r.basis === 'measured' && r.ms > SLOW_MS);
      if (slow && s > 320) { out.sizes[s] = { ms: estimateMs(out.sizes[320]?.ms ?? slow.ms, s), basis: 'estimate' }; continue; }
      const r = await w.call({
        cmd: 'time', size: s,
        warmMs: first ? (quick ? 2500 : 4000) : (quick ? 1200 : 2000), pauseMs: first ? 60 : 0,
        minRuns: quick ? 3 : 5, maxRuns: quick ? 8 : 15, budgetMs: quick ? 700 : 1500,
      });
      out.sizes[s] = { ms: r.median, min: r.min, runs: r.runs, warmRuns: r.warmRuns, basis: 'measured' };
    }
    return out;
  } finally {
    w.terminate();
    live.delete(w);
  }
}

// The whole Setel step. defaultK: the thread count the page would guess.
export async function runTune({ features, coi, defaultK, quick = false, onStep, onProgress, signal } = {}) {
  const out = {};
  out.curves = await runScaling({
    features, quick, signal,
    onStep: (what, k, n) => { onStep?.(what, { k, n }); onProgress?.(0.35 * ((k - 1) + (what === 'sync' ? 0.5 : 0)) / n); },
  });
  const N = out.curves.threads;
  out.kFree = knee(out.curves.free, 0.9);
  out.kSync = knee(out.curves.sync, 0.97);
  const syncPeak = out.curves.sync.length ? Math.max(...out.curves.sync.map((c) => c.gflops)) : null;
  const syncAll = out.curves.sync.find((c) => c.k === N)?.gflops;
  out.syncLoss = syncPeak && syncAll ? 1 - syncAll / syncPeak : null;

  onStep?.('download');
  await fetchCached(VISION_MODELS.yolo26n.file, { signal, onProgress: (got, total) => onProgress?.(0.35 + 0.05 * (total ? got / total : 0)) });

  const kDef = coi ? Math.min(N, Math.max(1, defaultK || 1)) : 1;
  const cands = coi ? [...new Set([kDef, out.kSync, out.kFree, N].filter((k) => Number.isFinite(k) && k >= 1 && k <= N))] : [1];
  // Always compare at least two counts, so the result says whether threads help at all.
  if (coi) for (const k of [Math.max(1, Math.floor(kDef / 2)), 1]) if (cands.length < 3 && !cands.includes(k)) cands.push(k);
  const rows = [];
  try {
    for (let i = 0; i < cands.length; i++) {
      const k = cands[i];
      onStep?.('ort', { k, i: i + 1, n: cands.length });
      onProgress?.(0.4 + 0.35 * (i / cands.length));
      const r = await timeOrt(k, [320], { quick, first: i === 0, signal });
      rows.push({ k, ms: [r.sizes[320].ms], sessionMs: r.sessionMs, isolated: r.isolated });
    }
    const fastest = rows.reduce((a, b) => (b.ms[0] < a.ms[0] ? b : a));
    onStep?.('sizes', { k: fastest.k });
    onProgress?.(0.78);
    const sz = await timeOrt(fastest.k, TUNE_SIZES, { quick, first: false, signal });
    fastest.ms.push(sz.sizes[320].ms);
    const def = rows.find((r) => r.k === kDef);
    if (fastest !== def) {
      onStep?.('confirm', { k: kDef });
      onProgress?.(0.93);
      const again = await timeOrt(kDef, [320], { quick, first: false, signal });
      def.ms.push(again.sizes[320].ms);
    }
    const best = (r) => Math.min(...r.ms);
    // Only move away from the usual guess for a real gain, not for noise.
    const pick = best(fastest) < best(def) / 1.05 ? fastest : def;
    out.ort = {
      def: kDef,
      rows: rows.map((r) => ({ k: r.k, ms: best(r), runs: r.ms.length, sessionMs: r.sessionMs })),
      best: { k: pick.k, ms: best(pick) },
      defMs: best(def),
      gain: best(def) / best(pick),
      isolated: rows.every((r) => r.isolated),
    };
    out.sizesK = fastest.k;
    out.sizes = sz.sizes;
  } catch (e) {
    if (signal?.aborted) throw e;
    out.ort = { error: String(e?.message || e), def: kDef };
  }
  onProgress?.(1);
  return out;
}

// Largest input size that keeps a job's pace. Larger inputs find smaller objects.
function largest(sizes, ok) {
  let pick = null;
  for (const s of TUNE_SIZES) {
    const r = sizes?.[s];
    if (r && ok(r.ms)) pick = { size: s, ms: r.ms, fps: 1000 / r.ms, basis: r.basis };
  }
  return pick;
}

// Settings for this device from everything measured so far.
export function recipe(R, fallbackK = 1) {
  const T = R.tune;
  if (!T) return null;
  const out = { threads: {}, det: {}, station: {}, notes: [] };
  const ortOk = T.ort && !T.ort.error;
  out.threads.ort = ortOk ? T.ort.best.k : (T.ort?.def || fallbackK);
  out.threads.ortBasis = ortOk ? 'measured' : 'default';
  // llama.cpp waits at a barrier after every matrix: the synchronised curve is the closer guide.
  out.threads.llm = T.kSync || T.ort?.def || fallbackK;
  out.threads.llmBasis = T.kSync ? 'estimate' : 'default';
  if (ortOk && T.sizes) {
    out.det.track = largest(T.sizes, (ms) => ms <= 1000 / 12); // about 10 FPS once the camera is added
    out.det.count = largest(T.sizes, (ms) => ms <= 1000 / 3);
    out.det.trap = largest(T.sizes, (ms) => ms <= 3000);
  }
  const au = R.audio?.['efficientat-mn04'];
  out.station.mode = au && au.window.duty <= 0.5 ? 'model' : 'indices';
  out.station.modeBasis = au ? 'measured' : 'default';
  out.station.interval = 60;
  // Hours of full load make phones hot and slower: give long jobs fewer threads.
  if (R.sustain && Number.isFinite(R.sustain.ratio) && R.sustain.ratio < 0.85) {
    out.threads.long = Math.max(1, Math.ceil(out.threads.ort / 2));
  }
  return out;
}

// A profile other programs can read: the recipe plus the numbers behind it.
export function profileFile(R, rec, { version, label } = {}) {
  const T = R.tune;
  const d = R.device || {};
  return {
    schema: 'permacomptest-profile/1',
    app: version,
    created: new Date().toISOString(),
    label: label || null,
    device: { cores: d.cores ?? null, memoryGB: d.memoryGB ?? null, browser: d.browser ?? null, os: d.os ?? null, crossOriginIsolated: !!d.coi },
    threads: { onnxruntime: rec.threads.ort, llama_cpp: rec.threads.llm, llama_cpp_basis: rec.threads.llmBasis, long_running: rec.threads.long ?? null },
    detection: {
      model: 'yolo26n',
      track_px: rec.det.track?.size ?? null,
      count_px: rec.det.count?.size ?? null,
      trap_px: rec.det.trap?.size ?? null,
      latency_ms: Object.fromEntries(Object.entries(T.sizes || {}).map(([s, r]) => [s, { ms: Math.round(r.ms * 10) / 10, basis: r.basis }])),
      threads: T.sizesK ?? null,
    },
    station: { mode: rec.station.mode, interval_s: rec.station.interval },
    measurements: {
      kernel_variant: T.curves?.variant,
      gflops_free: T.curves?.free?.map((c) => [c.k, Math.round(c.gflops * 100) / 100]),
      gflops_sync: T.curves?.sync?.map((c) => [c.k, Math.round(c.gflops * 100) / 100]),
      onnxruntime_ms_at_320: T.ort?.rows?.map((r) => [r.k, Math.round(r.ms * 10) / 10]),
    },
  };
}
