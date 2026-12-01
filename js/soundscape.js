// Soundscape indices: ecoacoustic measures that need no trained model and no
// download, so they run on almost any device ("Not Doing": try the simple tool
// before the big one).
//
//   - ACI, Acoustic Complexity Index (Pieretti et al. 2011): how much the
//     intensity in each frequency bin changes from frame to frame. Bird song is
//     "busy"; steady engine noise is not. Computed as in the soundecology R
//     package: 512-point FFT, clusters of j = 5 s, reported per minute.
//   - NDSI, Normalized Difference Soundscape Index (Kasten et al. 2012):
//     (biophony - anthrophony) / (biophony + anthrophony), with anthrophony at
//     1-2 kHz and biophony at 2-11 kHz (soundecology defaults), from a Welch
//     spectrum with a 1024-point FFT. Ranges from -1 (machines) to +1 (animals).
import { summarize, yieldUI } from './util.js';
import { synthBirdSong, AUDIO_SR } from './audio.js';

// ------------------------------------------------------------------ FFT
const plans = new Map();
function plan(N) {
  if (plans.has(N)) return plans.get(N);
  const rev = new Uint32Array(N);
  for (let i = 1, j = 0; i < N; i++) {
    let bit = N >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    rev[i] = j;
  }
  const cos = new Float64Array(N / 2);
  const sin = new Float64Array(N / 2);
  for (let k = 0; k < N / 2; k++) { cos[k] = Math.cos((2 * Math.PI * k) / N); sin[k] = -Math.sin((2 * Math.PI * k) / N); }
  const win = new Float64Array(N);
  for (let i = 0; i < N; i++) win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (N - 1)); // Hann
  const p = { N, rev, cos, sin, win, re: new Float64Array(N), im: new Float64Array(N) };
  plans.set(N, p);
  return p;
}

// Magnitude spectrum (bins 0..N/2) of x[off .. off+N) with a Hann window. Writes into out.
function magnitude(x, off, p, out) {
  const { N, rev, cos, sin, win, re, im } = p;
  for (let i = 0; i < N; i++) { const j = rev[i]; re[j] = x[off + i] * win[i]; im[j] = 0; }
  for (let len = 2; len <= N; len <<= 1) {
    const half = len >> 1;
    const step = N / len;
    for (let i = 0; i < N; i += len) {
      for (let k = 0; k < half; k++) {
        const a = i + k;
        const b = a + half;
        const wr = cos[k * step];
        const wi = sin[k * step];
        const tr = re[b] * wr - im[b] * wi;
        const ti = re[b] * wi + im[b] * wr;
        re[b] = re[a] - tr; im[b] = im[a] - ti;
        re[a] += tr; im[a] += ti;
      }
    }
  }
  for (let k = 0; k <= N / 2; k++) out[k] = Math.hypot(re[k], im[k]);
  return out;
}

// ------------------------------------------------------------------ indices
// ACI per minute of audio. x: mono samples, sr: sample rate.
export function aci(x, sr, { fftW = 512, j = 5 } = {}) {
  const p = plan(fftW);
  const bins = fftW / 2;
  const frames = Math.floor(x.length / fftW);
  if (frames < 2) return 0;
  const framesPerCluster = Math.max(2, Math.round((j * sr) / fftW));
  const spec = new Float64Array(bins + 1);
  const prev = new Float64Array(bins + 1);
  const D = new Float64Array(bins + 1);
  const S = new Float64Array(bins + 1);
  let total = 0;
  let inCluster = 0;
  const flush = () => {
    for (let k = 1; k < bins; k++) if (S[k] > 0) total += D[k] / S[k];
    D.fill(0);
    S.fill(0);
    inCluster = 0;
  };
  for (let f = 0; f < frames; f++) {
    magnitude(x, f * fftW, p, spec);
    for (let k = 1; k < bins; k++) {
      S[k] += spec[k];
      if (inCluster > 0) D[k] += Math.abs(spec[k] - prev[k]);
    }
    prev.set(spec);
    inCluster++;
    if (inCluster >= framesPerCluster) flush();
  }
  if (inCluster > 1) flush();
  const minutes = x.length / sr / 60;
  return minutes > 0 ? total / minutes : 0;
}

// NDSI from a Welch power spectrum (50% overlap).
export function ndsi(x, sr, { fftW = 1024, anthro = [1000, 2000], bio = [2000, 11000] } = {}) {
  const p = plan(fftW);
  const bins = fftW / 2;
  const mag = new Float64Array(bins + 1);
  const psd = new Float64Array(bins + 1);
  let n = 0;
  for (let off = 0; off + fftW <= x.length; off += fftW / 2) {
    magnitude(x, off, p, mag);
    for (let k = 0; k <= bins; k++) psd[k] += mag[k] * mag[k];
    n++;
  }
  if (!n) return 0;
  const hz = sr / fftW;
  const band = ([lo, hi]) => {
    let s = 0;
    const k0 = Math.max(1, Math.round(lo / hz));
    const k1 = Math.min(bins, Math.round(Math.min(hi, sr / 2) / hz));
    for (let k = k0; k < k1; k++) s += psd[k];
    return s;
  };
  const A = band(anthro);
  const B = band(bio);
  return A + B > 0 ? (B - A) / (B + A) : 0;
}

// Loudness of the window in dB relative to full scale.
export function rmsDbfs(x) {
  let s = 0;
  for (let i = 0; i < x.length; i++) s += x[i] * x[i];
  const r = Math.sqrt(s / (x.length || 1));
  return r > 0 ? 20 * Math.log10(r) : -120;
}

export function soundscapeIndices(x, sr) {
  return { aci: aci(x, sr), ndsi: ndsi(x, sr), dbfs: rmsDbfs(x) };
}

// ------------------------------------------------------------------ benchmark
// Time to compute both indices for 10 s of synthetic dawn chorus, and for a
// noise-only clip as a contrast (NDSI should drop).
export async function runSoundscape({ quick = false, signal } = {}) {
  const sr = AUDIO_SR;
  const clip = synthBirdSong(10, sr);
  const noise = new Float32Array(clip.length);
  let seed = 3;
  for (let i = 0; i < noise.length; i++) {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    // low-frequency rumble (engine-like, below 2 kHz) plus a little hiss
    noise[i] = 0.3 * Math.sin((2 * Math.PI * 140 * i) / sr) + 0.15 * Math.sin((2 * Math.PI * 1300 * i) / sr) + 0.01 * ((seed / 4294967296) * 2 - 1);
  }
  const runs = quick ? 3 : 7;
  const lat = [];
  let res = null;
  soundscapeIndices(clip, sr); // warm-up
  for (let i = 0; i < runs; i++) {
    if (signal?.aborted) throw new DOMException('aborted', 'AbortError');
    const t = performance.now();
    res = soundscapeIndices(clip, sr);
    lat.push(performance.now() - t);
    await yieldUI();
  }
  const st = summarize(lat);
  const contrast = soundscapeIndices(noise, sr);
  return {
    seconds: 10,
    sampleRate: sr,
    latency: st,
    msPerMinute: st.median * 6,
    duty: st.median / 10000,
    birds: res,
    noise: contrast,
  };
}
