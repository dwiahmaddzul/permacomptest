// One ONNX Runtime instance with a fixed thread count, for Setel mode.
// ONNX Runtime reads its thread count once, when it starts, so every count
// that Setel tries gets a fresh worker of its own.
//   init { ortUrl, wasmPaths, threads, modelUrl } -> { sessionMs }
//   time { size, warmMs, pauseMs, minRuns, maxRuns, budgetMs } -> { median, min, runs, warmRuns, first }
let ort = null;
let session = null;

const reply = (id, data) => self.postMessage(Object.assign({ id, ok: true }, data));
const pause = (ms) => new Promise((r) => setTimeout(r, ms));

async function modelBytes(url) {
  try {
    const cache = await caches.open('pct-files-v1');
    const hit = await cache.match(url);
    if (hit) return new Uint8Array(await hit.arrayBuffer());
  } catch { /* no Cache Storage here: use the network */ }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status}: ${url}`);
  return new Uint8Array(await res.arrayBuffer());
}

async function time(m) {
  const s = m.size;
  const data = new Float32Array(3 * s * s).fill(0.5); // convolution cost does not depend on the pixels
  const feeds = { [session.inputNames[0]]: new ort.Tensor('float32', data, [1, 3, s, s]) };
  // Warm up until three runs agree within 15 %, or the warm-up budget is spent.
  const warm = [];
  const t0 = performance.now();
  for (;;) {
    const t = performance.now();
    await session.run(feeds);
    warm.push(performance.now() - t);
    const last = warm.slice(-3);
    const stable = warm.length >= 3 && Math.max(...last) - Math.min(...last) <= 0.15 * Math.min(...last);
    if (stable || warm.length >= 15 || performance.now() - t0 > m.warmMs) break;
    if (m.pauseMs) await pause(Math.min(m.pauseMs, warm[warm.length - 1]));
  }
  const lat = [];
  const t1 = performance.now();
  while (lat.length < m.maxRuns && (lat.length < m.minRuns || performance.now() - t1 < m.budgetMs)) {
    const t = performance.now();
    await session.run(feeds);
    lat.push(performance.now() - t);
  }
  lat.sort((a, b) => a - b);
  return { median: lat[Math.floor(lat.length / 2)], min: lat[0], runs: lat.length, warmRuns: warm.length, first: warm[0] };
}

self.onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.cmd === 'init') {
      ort = await import(m.ortUrl);
      ort.env.wasm.wasmPaths = m.wasmPaths;
      ort.env.wasm.numThreads = m.threads;
      ort.env.wasm.proxy = false;
      ort.env.logLevel = 'error';
      const bytes = await modelBytes(m.modelUrl);
      const t = performance.now();
      session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
      reply(m.id, { sessionMs: performance.now() - t, isolated: !!self.crossOriginIsolated });
    } else if (m.cmd === 'time') {
      reply(m.id, await time(m));
    } else {
      throw new Error(`unknown command ${m.cmd}`);
    }
  } catch (err) {
    self.postMessage({ id: m.id, ok: false, error: String((err && err.message) || err) });
  }
};
