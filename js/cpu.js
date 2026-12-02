// CPU micro-benchmarks in WebAssembly, run inside Web Workers.
//   - f32 matrix multiply (GEMM): scalar, SIMD128, relaxed SIMD (FMA), 1 thread
//   - int8 dot product: proxy for quantised (Q4/Q8) inference kernels
//   - memory bandwidth: streaming read and copy, 1 thread and all threads
//   - all-core GEMM: aggregate throughput and per-thread spread (big.LITTLE)
//   - sustained all-core load: throttling over 30 s or more
import { sum, mean, sleep } from './util.js';

const WORKER_URL = new URL('./cpu-worker.js', import.meta.url);
const MB = 1024 * 1024;
const moduleCache = new Map();

async function compileKernel(variant) {
  if (!moduleCache.has(variant)) {
    moduleCache.set(variant, (async () => {
      const url = new URL(`../wasm/kernels-${variant}.wasm`, import.meta.url);
      const res = await fetch(url);
      if (!res.ok) throw new Error(`HTTP ${res.status} ${url}`);
      return WebAssembly.compile(await res.arrayBuffer());
    })());
  }
  return moduleCache.get(variant);
}

export async function loadKernels(features) {
  const mods = { scalar: await compileKernel('scalar') };
  if (features?.simd) mods.simd = await compileKernel('simd');
  if (features?.relaxedSimd) {
    try { mods.relaxed = await compileKernel('relaxed'); } catch { /* engine said yes, compiler said no */ }
  }
  return mods;
}

class KernelWorker {
  constructor() {
    this.w = new Worker(WORKER_URL);
    this.seq = 0;
    this.pending = new Map();
    this.onTick = null;
    this.w.onmessage = (e) => {
      const m = e.data;
      if (m.type === 'tick') { this.onTick?.(m); return; }
      const p = this.pending.get(m.id);
      if (!p) return;
      this.pending.delete(m.id);
      if (m.ok) p.resolve(m); else p.reject(new Error(m.error));
    };
    this.w.onerror = (e) => {
      const err = new Error(e.message || 'worker crashed');
      for (const p of this.pending.values()) p.reject(err);
      this.pending.clear();
    };
  }
  call(msg) {
    const id = ++this.seq;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.w.postMessage({ ...msg, id });
    });
  }
  terminate() {
    this.w.terminate();
    const err = new Error('stopped');
    for (const p of this.pending.values()) p.reject(err);
    this.pending.clear();
  }
}

export function threadCount() {
  return Math.max(1, Math.min(navigator.hardwareConcurrency || 1, 16));
}

// Track live workers so a "Stop" button can kill them mid-loop.
const live = new Set();
export function stopAllCpu() {
  for (const w of live) w.terminate();
  live.clear();
}
function spawn() {
  const w = new KernelWorker();
  live.add(w);
  return w;
}
function retire(w) {
  w.terminate();
  live.delete(w);
}

const rate = (r) => r.work / r.ms / 1e6; // work per ms / 1e6 = G-units per second

export async function runCpu({ features, quick = false, onStep } = {}) {
  const T1 = quick ? 400 : 1200;
  const TM = quick ? 600 : 1800;
  const warm = quick ? 120 : 250;
  const mods = await loadKernels(features);
  const variants = Object.keys(mods); // scalar, simd?, relaxed?
  const best = mods.relaxed ? 'relaxed' : mods.simd ? 'simd' : 'scalar';
  const bwVariant = mods.simd ? 'simd' : 'scalar';
  const res = { variants, best, st: { gemm: {}, dot8: {} }, mt: {}, threads: threadCount() };

  // ---- single thread
  const w = spawn();
  try {
    for (const v of variants) {
      await w.call({ cmd: 'load', module: mods[v] });
      onStep?.('gemm1', v);
      res.st.gemm[v] = rate(await w.call({ cmd: 'bench', kind: 'gemm', param: 256, ms: T1, warmMs: warm }));
      onStep?.('dot1', v);
      res.st.dot8[v] = rate(await w.call({ cmd: 'bench', kind: 'dot8', param: 4096, ms: T1 * 0.6, warmMs: warm / 2 }));
    }
    await w.call({ cmd: 'load', module: mods[bwVariant] });
    onStep?.('read1', bwVariant);
    res.st.readGBs = rate(await w.call({ cmd: 'bench', kind: 'read', param: 32 * MB, ms: T1, warmMs: warm }));
    onStep?.('copy1', bwVariant);
    res.st.copyGBs = rate(await w.call({ cmd: 'bench', kind: 'copy', param: 32 * MB, ms: T1, warmMs: warm }));
  } finally {
    retire(w);
  }

  // ---- all threads (one worker per logical core, each with its own memory)
  const N = res.threads;
  const pool = Array.from({ length: N }, spawn);
  try {
    await Promise.all(pool.map((p) => p.call({ cmd: 'load', module: mods[best] })));
    const wallNow = () => (typeof performance.timeOrigin === 'number' ? performance.timeOrigin + performance.now() : Date.now());
    const all = async (kind, param, ms, warmMs) => {
      const startAt = wallNow() + Math.max(300, warmMs * 4);
      const endAt = startAt + ms;
      const rs = await Promise.all(pool.map((p) => p.call({ cmd: 'benchSync', kind, param, startAt, endAt })));
      return rs.map(rate);
    };
    onStep?.('gemmN', best);
    const g = await all('gemm', 256, TM, warm);
    res.mt.gemm = { total: sum(g), perThread: g };
    onStep?.('dotN', best);
    const d = await all('dot8', 4096, TM * 0.6, warm / 2);
    res.mt.dot8 = { total: sum(d), perThread: d };
    if (best !== bwVariant) await Promise.all(pool.map((p) => p.call({ cmd: 'load', module: mods[bwVariant] })));
    onStep?.('readN', bwVariant);
    const r = await all('read', 8 * MB, TM, warm);
    res.mt.read = { total: sum(r), perThread: r };
  } finally {
    pool.forEach(retire);
  }

  const st = res.st.gemm[best];
  res.simdSpeedup = res.st.gemm.simd ? res.st.gemm.simd / res.st.gemm.scalar : null;
  res.relaxedSpeedup = res.st.gemm.relaxed ? res.st.gemm.relaxed / res.st.gemm.scalar : null;
  res.mt.scaling = res.mt.gemm.total / st; // "effective cores"
  res.mt.efficiency = res.mt.scaling / N;
  return res;
}

// Thread scaling for Setel mode, for k = 1..N workers, measured two ways:
//   free: every worker loops on its own (total throughput, like separate jobs)
//   sync: workers split each step and wait for each other at a barrier (like
//         the operators of one model in ONNX Runtime or llama.cpp)
// With big and little cores the sync curve often peaks well below N, because
// every step waits for the slowest core.
export async function runScaling({ features, quick = false, onStep, signal } = {}) {
  const mods = await loadKernels(features);
  const best = mods.relaxed ? 'relaxed' : mods.simd ? 'simd' : 'scalar';
  const N = threadCount();
  const ms = quick ? 400 : 800;
  const param = 192; // 14 MFLOP per block: about one operator's share on a phone core
  const canSync = typeof SharedArrayBuffer === 'function' && !!self.crossOriginIsolated;
  const wallNow = () => (typeof performance.timeOrigin === 'number' ? performance.timeOrigin + performance.now() : Date.now());
  const out = { variant: best, threads: N, param, windowMs: ms, canSync, free: [], sync: [] };
  // A safety net: a stuck step ends the sweep with an error instead of a hang.
  const guard = (p) => Promise.race([p, new Promise((_, reject) => setTimeout(() => reject(new Error('thread test timed out')), ms + 15000))]);
  const pool = Array.from({ length: N }, spawn);
  try {
    await Promise.all(pool.map((p) => p.call({ cmd: 'load', module: mods[best] })));
    // Warm every worker first, so the optimising compiler is done before k = 1 is timed.
    await Promise.all(pool.map((p) => p.call({ cmd: 'bench', kind: 'gemm', param, ms: 60, warmMs: quick ? 150 : 250 })));
    for (let k = 1; k <= N; k++) {
      if (signal?.aborted) throw new DOMException('aborted', 'AbortError');
      const team = pool.slice(0, k);
      onStep?.('free', k, N);
      const a = wallNow() + 150;
      const rs = await guard(Promise.all(team.map((p) => p.call({ cmd: 'benchSync', kind: 'gemm', param, startAt: a, endAt: a + ms }))));
      out.free.push({ k, gflops: sum(rs.map(rate)) });
      if (canSync) {
        onStep?.('sync', k, N);
        const sab = new SharedArrayBuffer(16);
        const b = wallNow() + 150;
        const rb = await guard(Promise.all(team.map((p, i) => p.call({ cmd: 'benchBarrier', kind: 'gemm', param, sab, idx: i, n: k, startAt: b, ms }))));
        out.sync.push({ k, gflops: sum(rb.map((r) => r.work)) / rb[0].ms / 1e6 });
      }
      await sleep(60);
    }
  } finally {
    pool.forEach(retire);
  }
  return out;
}

// Sustained all-core GEMM. onTick({ i, gflops, series }) once per second.
export async function runSustained({ features, seconds = 30, onTick } = {}) {
  const mods = await loadKernels(features);
  const best = mods.relaxed ? 'relaxed' : mods.simd ? 'simd' : 'scalar';
  const N = threadCount();
  const pool = Array.from({ length: N }, spawn);
  const buckets = [];
  const series = [];
  let battery = null;
  try {
    if (navigator.getBattery) battery = await navigator.getBattery();
  } catch { battery = null; }
  const bStart = battery ? { level: battery.level, charging: battery.charging } : null;

  try {
    await Promise.all(pool.map((p) => p.call({ cmd: 'load', module: mods[best] })));
    pool.forEach((p) => {
      p.onTick = (m) => {
        const b = (buckets[m.idx] ||= { gflops: 0, n: 0 });
        b.gflops += m.work / m.dt / 1e6;
        b.n += 1;
        // Emit buckets in order, once every worker has reported.
        while (series.length < buckets.length && buckets[series.length] && buckets[series.length].n === N) {
          series.push(buckets[series.length].gflops);
          onTick?.({ i: series.length - 1, gflops: series[series.length - 1], series });
        }
      };
    });
    await Promise.all(pool.map((p) => p.call({ cmd: 'sustain', param: 256, ms: seconds * 1000, tickMs: 1000 })));
  } finally {
    pool.forEach(retire);
  }
  // Flush any partially reported last bucket (a worker may have finished a tick later).
  for (let i = series.length; i < buckets.length; i++) {
    if (buckets[i] && buckets[i].n >= Math.max(1, N - 1)) series.push(buckets[i].gflops * (N / buckets[i].n));
  }

  const head = series.slice(0, Math.min(5, series.length));
  const tailN = Math.max(3, Math.round(series.length * 0.3));
  const tail = series.slice(-tailN);
  const peak = Math.max(...head);
  const sustained = mean(tail);
  const out = {
    seconds,
    threads: N,
    variant: best,
    series,
    peak,
    sustained,
    ratio: sustained / peak,
    minimum: Math.min(...series),
    battery: bStart && battery ? { start: Math.round(bStart.level * 100), end: Math.round(battery.level * 100), charging: bStart.charging || battery.charging } : null,
  };
  return out;
}

// Largest single wasm memory the browser will reserve (address-space limit).
export async function probeWasmMemory() {
  const w = spawn();
  try {
    const r = await w.call({ cmd: 'memprobe', sizesMB: [4096, 3072, 2048, 1536, 1024, 768, 512, 256, 128] });
    return r.maxMB;
  } catch {
    return null;
  } finally {
    retire(w);
    await sleep(50);
  }
}
