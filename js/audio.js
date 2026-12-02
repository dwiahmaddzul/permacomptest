// Sound and bioacoustics: AudioSet tagging (527 classes) with EfficientAT
// MobileNetV3 models on ONNX Runtime Web. The log-mel front-end is inside the
// ONNX graph, so the page only hands over 32 kHz mono samples.
//
// Two numbers matter for field monitoring:
//   - a 10 s clip: real-time factor (RTF) for processing recordings in batches
//   - a 1 s window: duty cycle for listening continuously
import { fetchCached, summarize, yieldUI } from './util.js';
import { loadOrt, settle, warmPlan } from './vision.js';

export const AUDIO_SR = 32000;

export const AUDIO_MODELS = {
  'efficientat-mn04': { name: 'EfficientAT mn04', file: 'models/efficientat-mn04.onnx', bytes: 4288834, wire: 3675000, params: 0.98, map: 43.2 },
  'efficientat-mn10': { name: 'EfficientAT mn10', file: 'models/efficientat-mn10.onnx', bytes: 19832734, wire: 18160000, params: 4.88, map: 47.1 },
  // int8 version of mn04 for /optimize and the listening station (scripts/quantize_models.py).
  'efficientat-mn04-int8': { name: 'EfficientAT mn04 int8', file: 'models/efficientat-mn04-int8.onnx', bytes: 2389873, wire: 1745000, params: 0.98, variantOf: 'efficientat-mn04', precision: 'int8' },
};

const LABELS_URL = 'models/audioset.labels.json';

// Classes worth calling out for ecological monitoring.
export const ECO_CLASSES = [
  'Bird', 'Bird vocalization, bird call, bird song', 'Chirp, tweet', 'Owl', 'Crow', 'Pigeon, dove', 'Frog', 'Insect',
  'Cricket', 'Mosquito', 'Bee, wasp, etc.', 'Wild animals', 'Animal', 'Chainsaw', 'Gunshot, gunfire', 'Rain', 'Stream', 'Wind',
];

let labelsPromise = null;
export function audioLabels() {
  if (!labelsPromise) labelsPromise = fetch(LABELS_URL).then((r) => r.json());
  return labelsPromise;
}

// A deterministic 10 s "dawn chorus": groups of frequency-modulated chirps
// between 2 and 6.5 kHz over a little noise. AudioSet taggers hear birds in it,
// which makes it a sanity check as well as a benchmark input.
export function synthBirdSong(seconds = 10, sr = AUDIO_SR) {
  const n = Math.round(sr * seconds);
  const x = new Float32Array(n);
  let seed = 7;
  const rnd = () => (seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296;
  let t0 = 0.3;
  while (t0 < seconds - 0.3) {
    const k = 3 + Math.floor(rnd() * 3);
    for (let j = 0; j < k; j++) {
      const d = 0.07 + 0.03 * rnd();
      const f0 = 3200 + 1500 * rnd();
      const f1 = f0 + (j % 2 ? 1800 : -1200);
      const len = Math.floor(sr * d);
      const i0 = Math.floor(sr * t0);
      let ph = 0;
      for (let i = 0; i < len && i0 + i < n; i++) {
        ph += (2 * Math.PI * (f0 + ((f1 - f0) * i) / len)) / sr;
        x[i0 + i] += 0.4 * Math.sin(ph) * (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (len - 1)));
      }
      t0 += d + 0.04;
    }
    t0 += 0.6 + 0.8 * rnd();
  }
  for (let i = 0; i < n; i++) x[i] += 0.003 * (rnd() * 2 - 1);
  return x;
}

const sessions = new Map();

async function session(id, { threads, onProgress, signal } = {}) {
  if (sessions.has(id)) return { ...sessions.get(id), cached: true, downloadMs: 0, sessionMs: 0 };
  const spec = AUDIO_MODELS[id];
  const ort = await loadOrt(threads);
  const t0 = performance.now();
  const { buffer, cached } = await fetchCached(spec.file, { onProgress, signal });
  const downloadMs = performance.now() - t0;
  const t1 = performance.now();
  const s = await ort.InferenceSession.create(new Uint8Array(buffer), { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
  const entry = { ort, s };
  sessions.set(id, entry);
  return { ...entry, cached, downloadMs, sessionMs: performance.now() - t1 };
}

async function infer(ort, s, samples) {
  const out = await s.run({ [s.inputNames[0]]: new ort.Tensor('float32', samples, [1, samples.length]) });
  return out[s.outputNames[0]].data;
}

function topK(p, labels, k = 5) {
  return [...p.keys()].sort((a, b) => p[b] - p[a]).slice(0, k).map((i) => ({ label: labels[i] || String(i), score: p[i] }));
}

function ecoHits(p, labels, thr = 0.15) {
  const out = [];
  for (const name of ECO_CLASSES) {
    const i = labels.indexOf(name);
    if (i >= 0 && p[i] >= thr) out.push({ label: name, score: p[i] });
  }
  return out.sort((a, b) => b.score - a.score);
}

async function timeIt(fn, quick, runs, onRun, signal) {
  const warm = await settle(fn, { ...warmPlan(quick), signal });
  const lat = [];
  let last;
  for (let i = 0; i < runs; i++) {
    if (signal?.aborted) throw new DOMException('aborted', 'AbortError');
    const t = performance.now();
    last = await fn();
    lat.push(performance.now() - t);
    onRun?.(i + 1);
    await yieldUI();
  }
  return { lat, last, warm };
}

export async function runAudioModel(id, { threads, quick = false, onStep, onProgress, signal } = {}) {
  const spec = AUDIO_MODELS[id];
  onStep?.('download', id);
  const { ort, s, cached, downloadMs, sessionMs } = await session(id, { threads, onProgress, signal });
  const labels = await audioLabels();
  const clip = synthBirdSong(10);
  const win = clip.slice(AUDIO_SR * 2, AUDIO_SR * 3);

  onStep?.('clip', id);
  const c = await timeIt(() => infer(ort, s, clip), quick, quick ? 3 : 6, (k) => onStep?.('clipN', id, k), signal);
  onStep?.('window', id);
  const w = await timeIt(() => infer(ort, s, win), quick, quick ? 6 : 15, (k) => onStep?.('windowN', id, k), signal);

  const clipStats = summarize(c.lat);
  const winStats = summarize(w.lat);
  return {
    id,
    name: spec.name,
    bytes: spec.bytes,
    cached,
    downloadMs,
    sessionMs,
    threads,
    clip: { seconds: 10, latency: clipStats, rtf: clipStats.median / 10000, warmRuns: c.warm.runs, warmMs: Math.round(c.warm.ms) },
    window: { seconds: 1, latency: winStats, duty: winStats.median / 1000, warmRuns: w.warm.runs, warmMs: Math.round(w.warm.ms) },
    pred: topK(c.last, labels),
    eco: ecoHits(c.last, labels),
  };
}

// Record from the microphone and resample to 32 kHz mono. Call from a click:
// the audio context is created first so the browser treats it as user-started.
export async function recordMic(seconds = 5, onTick) {
  const AC = window.AudioContext || window.webkitAudioContext;
  const ctx = new AC();
  let stream = null;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
    if (ctx.state === 'suspended') await ctx.resume();
    const src = ctx.createMediaStreamSource(stream);
    const proc = ctx.createScriptProcessor(4096, 1, 1);
    const chunks = [];
    let got = 0;
    const need = Math.round(ctx.sampleRate * seconds);
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error(got ? 'recording stalled' : 'no audio from the microphone')), (seconds + 4) * 1000);
      proc.onaudioprocess = (e) => {
        const d = e.inputBuffer.getChannelData(0);
        chunks.push(new Float32Array(d));
        got += d.length;
        onTick?.(Math.min(1, got / need));
        if (got >= need) { clearTimeout(timer); resolve(); }
      };
      src.connect(proc);
      proc.connect(ctx.destination);
    });
    proc.onaudioprocess = null;
    proc.disconnect();
    src.disconnect();
    const rate = ctx.sampleRate;
    const raw = new Float32Array(Math.min(got, need));
    let off = 0;
    for (const c of chunks) {
      if (off >= raw.length) break;
      const part = c.subarray(0, raw.length - off);
      raw.set(part, off);
      off += part.length;
    }
    if (rate === AUDIO_SR) return raw;
    const OAC = window.OfflineAudioContext || window.webkitOfflineAudioContext;
    const outLen = Math.ceil((raw.length * AUDIO_SR) / rate);
    const oc = new OAC(1, outLen, AUDIO_SR);
    const buf = oc.createBuffer(1, raw.length, rate);
    buf.copyToChannel(raw, 0);
    const bs = oc.createBufferSource();
    bs.buffer = buf;
    bs.connect(oc.destination);
    bs.start();
    const rendered = await oc.startRendering();
    return rendered.getChannelData(0).slice(0);
  } finally {
    stream?.getTracks().forEach((tr) => tr.stop());
    try { await ctx.close(); } catch { /* already closed */ }
  }
}

// Classify arbitrary 32 kHz samples with a model that was already benchmarked.
export async function classifySamples(id, samples, threads) {
  const { ort, s } = await session(id, { threads });
  const labels = await audioLabels();
  const t = performance.now();
  const p = await infer(ort, s, samples);
  return { ms: performance.now() - t, pred: topK(p, labels), eco: ecoHits(p, labels) };
}
