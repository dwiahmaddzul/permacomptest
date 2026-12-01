// Phone sensors and lightweight "traditional" AI.
//
//   - inventory: which sensor APIs this browser exposes, read without any prompt
//   - sensor AI benchmark (no permission needed, synthetic data):
//       activity recognition from 3-axis accelerometer windows (2.56 s at 50 Hz,
//       as in the UCI HAR dataset) with 38 hand-made features and a random
//       forest trained in the page, plus GPS track smoothing with a Kalman
//       filter and simplification with Douglas-Peucker
//   - live tests that read the real sensors, only after the visitor agrees:
//       motion (accelerometer and gyroscope) and location (GPS)
//
// Live location results keep timing and accuracy only. Coordinates stay in
// memory while the test runs and never reach the results, reports or links.
import { summarize, yieldUI } from './util.js';

export const HZ = 50;
const WIN = 128;
const HOP = 64;
export const ACTIVITIES = ['still', 'walk', 'run', 'shake'];

// ------------------------------------------------------------------ inventory
export function sensorInventory() {
  const w = window;
  const n = navigator;
  const generic = ['Accelerometer', 'Gyroscope', 'Magnetometer', 'LinearAccelerationSensor', 'GravitySensor', 'AbsoluteOrientationSensor', 'AmbientLightSensor'];
  return {
    motion: 'DeviceMotionEvent' in w,
    motionPermission: typeof w.DeviceMotionEvent?.requestPermission === 'function',
    orientation: 'DeviceOrientationEvent' in w,
    compass: 'ondeviceorientationabsolute' in w || 'webkitCompassHeading' in (w.DeviceOrientationEvent?.prototype || {}),
    generic: generic.filter((k) => k in w),
    geolocation: 'geolocation' in n,
    camera: !!n.mediaDevices?.getUserMedia,
    vibrate: 'vibrate' in n,
    nfc: 'NDEFReader' in w,
    bluetooth: 'bluetooth' in n,
    usb: 'usb' in n,
    serial: 'serial' in n,
  };
}

// ------------------------------------------------------------------ synthetic data
function rng(seed) {
  let s = seed >>> 0;
  return () => (s = (s * 1664525 + 1013904223) >>> 0) / 4294967296;
}
function gauss(r) {
  let u = 0;
  while (u === 0) u = r();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r());
}

// One window of 3-axis acceleration in m/s^2 (gravity included), phone held at a random angle.
function synthWindow(cls, r) {
  const g = 9.81;
  const th = Math.acos(2 * r() - 1);
  const ph = 2 * Math.PI * r();
  const down = [Math.sin(th) * Math.cos(ph), Math.sin(th) * Math.sin(ph), Math.cos(th)];
  // any unit vector perpendicular to "down" for the forward swing
  const tmp = Math.abs(down[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
  let fw = [down[1] * tmp[2] - down[2] * tmp[1], down[2] * tmp[0] - down[0] * tmp[2], down[0] * tmp[1] - down[1] * tmp[0]];
  const fl = Math.hypot(...fw);
  fw = fw.map((v) => v / fl);
  const f0 = [0, 1.6 + 0.5 * r(), 2.5 + 0.6 * r(), 4 + 4 * r()][cls];
  const amp = [0, 2 + 1.5 * r(), 6 + 4 * r(), 3 + 3 * r()][cls];
  const noise = cls === 0 ? 0.04 + 0.04 * r() : 0.3;
  const p0 = 2 * Math.PI * r();
  const x = new Float64Array(WIN);
  const y = new Float64Array(WIN);
  const z = new Float64Array(WIN);
  for (let i = 0; i < WIN; i++) {
    const t = i / HZ;
    let v = 0;
    let h = 0;
    if (cls === 1 || cls === 2) {
      v = amp * (Math.sin(2 * Math.PI * f0 * t + p0) + 0.35 * Math.sin(4 * Math.PI * f0 * t + 2 * p0));
      h = 0.4 * amp * Math.sin(Math.PI * f0 * t + p0);
    } else if (cls === 3) {
      v = amp * (0.5 * Math.sin(2 * Math.PI * f0 * t + p0) + 0.6 * gauss(r));
      h = amp * 0.5 * gauss(r);
    }
    x[i] = down[0] * (g + v) + fw[0] * h + noise * gauss(r);
    y[i] = down[1] * (g + v) + fw[1] * h + noise * gauss(r);
    z[i] = down[2] * (g + v) + fw[2] * h + noise * gauss(r);
  }
  return [x, y, z];
}

function synthSet(nPerClass, seed) {
  const r = rng(seed);
  const W = [];
  const Y = [];
  for (let i = 0; i < nPerClass; i++) {
    for (let c = 0; c < ACTIVITIES.length; c++) {
      W.push(synthWindow(c, r));
      Y.push(c);
    }
  }
  return { W, Y };
}

// ------------------------------------------------------------------ features
// Power spectrum |X|^2 for bins 0..N/2 of a real signal (N a power of two).
function powerSpectrum(sig) {
  const N = sig.length;
  const re = Float64Array.from(sig);
  const im = new Float64Array(N);
  for (let i = 1, j = 0; i < N; i++) {
    let bit = N >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { const t = re[i]; re[i] = re[j]; re[j] = t; }
  }
  for (let len = 2; len <= N; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wr = Math.cos(ang);
    const wi = Math.sin(ang);
    for (let i = 0; i < N; i += len) {
      let cr = 1;
      let ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const a = i + k;
        const b = a + len / 2;
        const tr = re[b] * cr - im[b] * ci;
        const ti = re[b] * ci + im[b] * cr;
        re[b] = re[a] - tr; im[b] = im[a] - ti;
        re[a] += tr; im[a] += ti;
        const nc = cr * wr - ci * wi;
        ci = cr * wi + ci * wr;
        cr = nc;
      }
    }
  }
  const P = new Float64Array(N / 2 + 1);
  for (let k = 0; k <= N / 2; k++) P[k] = re[k] * re[k] + im[k] * im[k];
  return P;
}

// 38 features: 7 time-domain statistics for x, y, z and the magnitude, then
// 8 spectral band shares, the dominant frequency and spectral entropy of the magnitude.
export function windowFeatures(x, y, z) {
  const n = x.length;
  const m = new Float64Array(n);
  for (let i = 0; i < n; i++) m[i] = Math.hypot(x[i], y[i], z[i]);
  const out = [];
  let mMean = 0;
  for (const s of [x, y, z, m]) {
    let sum = 0;
    let mn = Infinity;
    let mx = -Infinity;
    for (let i = 0; i < n; i++) { sum += s[i]; if (s[i] < mn) mn = s[i]; if (s[i] > mx) mx = s[i]; }
    const mean = sum / n;
    let v = 0;
    let jerk = 0;
    let zc = 0;
    for (let i = 0; i < n; i++) {
      const d = s[i] - mean;
      v += d * d;
      if (i) {
        jerk += Math.abs(s[i] - s[i - 1]);
        if ((s[i] - mean) * (s[i - 1] - mean) < 0) zc++;
      }
    }
    out.push(mean, Math.sqrt(v / n), mn, mx, mx - mn, jerk / (n - 1), zc / (n - 1));
    if (s === m) mMean = mean;
  }
  const dm = new Float64Array(n);
  for (let i = 0; i < n; i++) dm[i] = m[i] - mMean;
  const P = powerSpectrum(dm);
  const bands = new Array(8).fill(0);
  let tot = 0;
  let peak = 1;
  const half = n / 2;
  for (let k = 1; k <= half; k++) {
    bands[Math.min(7, Math.floor(((k - 1) * 8) / half))] += P[k];
    tot += P[k];
    if (P[k] > P[peak]) peak = k;
  }
  for (const b of bands) out.push(tot > 0 ? b / tot : 0);
  out.push((peak * HZ) / n);
  let ent = 0;
  for (let k = 1; k <= half; k++) {
    const p = tot > 0 ? P[k] / tot : 0;
    if (p > 0) ent -= p * Math.log2(p);
  }
  out.push(ent);
  return out;
}

// ------------------------------------------------------------------ random forest (CART, Gini)
function gini(c, n) {
  if (!n) return 0;
  let s = 1;
  for (let i = 0; i < c.length; i++) s -= (c[i] / n) * (c[i] / n);
  return s;
}

function buildTree(X, Y, idx, depth, o, r) {
  const counts = new Array(o.nClass).fill(0);
  for (const i of idx) counts[Y[i]]++;
  const n = idx.length;
  let major = 0;
  for (let c = 1; c < o.nClass; c++) if (counts[c] > counts[major]) major = c;
  if (depth >= o.maxDepth || n < 2 * o.minLeaf || counts[major] === n) return { leaf: major };
  const nf = X[0].length;
  const feats = [];
  while (feats.length < o.mtry) {
    const f = Math.floor(r() * nf);
    if (!feats.includes(f)) feats.push(f);
  }
  let best = null;
  for (const f of feats) {
    const order = idx.slice().sort((a, b) => X[a][f] - X[b][f]);
    const left = new Array(o.nClass).fill(0);
    const right = counts.slice();
    for (let k = 0; k < n - 1; k++) {
      const c = Y[order[k]];
      left[c]++;
      right[c]--;
      const va = X[order[k]][f];
      const vb = X[order[k + 1]][f];
      if (va === vb || k + 1 < o.minLeaf || n - k - 1 < o.minLeaf) continue;
      const g = ((k + 1) * gini(left, k + 1) + (n - k - 1) * gini(right, n - k - 1)) / n;
      if (!best || g < best.g) best = { g, f, t: (va + vb) / 2 };
    }
  }
  if (!best) return { leaf: major };
  const L = [];
  const R = [];
  for (const i of idx) (X[i][best.f] <= best.t ? L : R).push(i);
  return { f: best.f, t: best.t, l: buildTree(X, Y, L, depth + 1, o, r), r: buildTree(X, Y, R, depth + 1, o, r) };
}

export function trainForest(X, Y, { trees = 20, maxDepth = 10, minLeaf = 2, seed = 1 } = {}) {
  const r = rng(seed);
  const nClass = Math.max(...Y) + 1;
  const mtry = Math.max(1, Math.round(Math.sqrt(X[0].length)));
  const forest = [];
  for (let t = 0; t < trees; t++) {
    const idx = Array.from({ length: X.length }, () => Math.floor(r() * X.length));
    forest.push(buildTree(X, Y, idx, 0, { nClass, maxDepth, minLeaf, mtry }, r));
  }
  return { forest, nClass };
}

export function predictForest(model, x) {
  const votes = new Array(model.nClass).fill(0);
  for (let node of model.forest) {
    while (node.leaf === undefined) node = x[node.f] <= node.t ? node.l : node.r;
    votes[node.leaf]++;
  }
  let best = 0;
  for (let c = 1; c < votes.length; c++) if (votes[c] > votes[best]) best = c;
  return best;
}

// ------------------------------------------------------------------ steps
// Steps from acceleration magnitude: smooth over ~0.2 s, then count peaks above
// the mean plus 0.6 standard deviations that are at least 0.3 s apart.
export function countSteps(t, mag) {
  const n = mag.length;
  if (n < 10) return 0;
  const dtMs = (t[n - 1] - t[0]) / (n - 1) || 20;
  const k = Math.max(1, Math.round(200 / dtMs / 2));
  const s = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let a = 0;
    let c = 0;
    for (let j = Math.max(0, i - k); j <= Math.min(n - 1, i + k); j++) { a += mag[j]; c++; }
    s[i] = a / c;
  }
  let mean = 0;
  for (let i = 0; i < n; i++) mean += s[i];
  mean /= n;
  let v = 0;
  for (let i = 0; i < n; i++) v += (s[i] - mean) ** 2;
  const thr = mean + 0.6 * Math.sqrt(v / n);
  if (Math.sqrt(v / n) < 0.35) return 0; // too little movement to be walking
  let steps = 0;
  let last = -Infinity;
  for (let i = 1; i < n - 1; i++) {
    if (s[i] > thr && s[i] >= s[i - 1] && s[i] > s[i + 1] && t[i] - last >= 300) { steps++; last = t[i]; }
  }
  return steps;
}

// ------------------------------------------------------------------ GPS track helpers
// Constant-velocity Kalman filter on one axis (metres), acceleration noise q, measurement noise R.
function kalman1d(z, dt, q, R) {
  const out = new Float64Array(z.length);
  let p = z[0];
  let v = 0;
  let P00 = R;
  let P01 = 0;
  let P11 = 4;
  out[0] = p;
  const dt2 = dt * dt;
  for (let i = 1; i < z.length; i++) {
    p += v * dt;
    P00 += dt * (2 * P01 + dt * P11) + (q * dt2 * dt2) / 4;
    P01 += dt * P11 + (q * dt2 * dt) / 2;
    P11 += q * dt2;
    const S = P00 + R;
    const K0 = P00 / S;
    const K1 = P01 / S;
    const e = z[i] - p;
    p += K0 * e;
    v += K1 * e;
    P11 -= K1 * P01;
    P01 -= K0 * P01;
    P00 -= K0 * P00;
    out[i] = p;
  }
  return out;
}

function douglasPeucker(xs, ys, eps) {
  const n = xs.length;
  const keep = new Uint8Array(n);
  keep[0] = 1;
  keep[n - 1] = 1;
  const stack = [[0, n - 1]];
  while (stack.length) {
    const [a, b] = stack.pop();
    const dx = xs[b] - xs[a];
    const dy = ys[b] - ys[a];
    const len = Math.hypot(dx, dy) || 1e-9;
    let dmax = 0;
    let at = -1;
    for (let i = a + 1; i < b; i++) {
      const d = Math.abs(dy * xs[i] - dx * ys[i] + xs[b] * ys[a] - ys[b] * xs[a]) / len;
      if (d > dmax) { dmax = d; at = i; }
    }
    if (dmax > eps && at > 0) {
      keep[at] = 1;
      stack.push([a, at], [at, b]);
    }
  }
  let k = 0;
  for (let i = 0; i < n; i++) k += keep[i];
  return k;
}

function haversine(a, b) {
  const R = 6371008.8;
  const toRad = Math.PI / 180;
  const dLat = (b.lat - a.lat) * toRad;
  const dLon = (b.lon - a.lon) * toRad;
  const h = Math.sin(dLat / 2) ** 2 + Math.cos(a.lat * toRad) * Math.cos(b.lat * toRad) * Math.sin(dLon / 2) ** 2;
  return 2 * R * Math.asin(Math.min(1, Math.sqrt(h)));
}

// ------------------------------------------------------------------ benchmark
// Median time of fn() in microseconds per item, over `reps` passes of `count` items.
function perItemUs(fn, count, reps) {
  const t = [];
  for (let r = 0; r < reps; r++) {
    const t0 = performance.now();
    fn();
    t.push(((performance.now() - t0) * 1000) / count);
  }
  t.sort((a, b) => a - b);
  return t[Math.floor(t.length / 2)];
}

export async function runSensorAi({ quick = false, onStep, signal } = {}) {
  const check = () => { if (signal?.aborted) throw new DOMException('aborted', 'AbortError'); };
  onStep?.('data');
  const perClass = quick ? 100 : 200;
  const train = synthSet(perClass, 11);
  const test = synthSet(50, 23);
  await yieldUI();
  check();

  onStep?.('features');
  const Xtr = train.W.map(([x, y, z]) => windowFeatures(x, y, z));
  const featUs = perItemUs(() => { for (const [x, y, z] of test.W) windowFeatures(x, y, z); }, test.W.length, quick ? 3 : 7);
  const Xte = test.W.map(([x, y, z]) => windowFeatures(x, y, z));
  await yieldUI();
  check();

  onStep?.('train');
  const trees = 20;
  const maxDepth = 10;
  const t0 = performance.now();
  const model = trainForest(Xtr, train.Y, { trees, maxDepth, seed: 5 });
  const trainMs = performance.now() - t0;
  await yieldUI();
  check();

  onStep?.('infer');
  let correct = 0;
  for (let i = 0; i < Xte.length; i++) if (predictForest(model, Xte[i]) === test.Y[i]) correct++;
  const inferUs = perItemUs(() => { for (const x of Xte) predictForest(model, x); }, Xte.length, quick ? 5 : 15);
  const stepUs = perItemUs(() => {
    for (const [x, y, z] of test.W) {
      const m = new Float64Array(WIN);
      const t = new Float64Array(WIN);
      for (let i = 0; i < WIN; i++) { m[i] = Math.hypot(x[i], y[i], z[i]); t[i] = i * 20; }
      countSteps(t, m);
    }
  }, test.W.length, quick ? 3 : 7);
  await yieldUI();
  check();

  onStep?.('gps');
  const r = rng(3);
  const N = quick ? 10000 : 20000;
  const xs = new Float64Array(N);
  const ys = new Float64Array(N);
  let px = 0;
  let py = 0;
  let hd = 0;
  for (let i = 0; i < N; i++) {
    hd += 0.15 * gauss(r);
    px += 1.4 * Math.cos(hd);
    py += 1.4 * Math.sin(hd);
    xs[i] = px + 5 * gauss(r);
    ys[i] = py + 5 * gauss(r);
  }
  const tk = performance.now();
  const sx = kalman1d(xs, 1, 0.5, 25);
  const sy = kalman1d(ys, 1, 0.5, 25);
  const kalmanMs = performance.now() - tk;
  const td = performance.now();
  const kept = douglasPeucker(sx, sy, 5);
  const dpMs = performance.now() - td;

  const perWindowUs = featUs + inferUs + stepUs;
  return {
    har: {
      hz: HZ, windowSec: WIN / HZ, hopSec: HOP / HZ, features: Xtr[0].length, classes: ACTIVITIES,
      trees, maxDepth, trainWindows: Xtr.length, trainMs,
      featUs, inferUs, stepUs, perWindowUs,
      duty: perWindowUs / ((HOP / HZ) * 1e6),
      accSynthetic: correct / Xte.length,
    },
    gps: { points: N, kalmanMs, dpMs, keptPoints: kept, pointsPerSec: N / ((kalmanMs + dpMs) / 1000) },
  };
}

// ------------------------------------------------------------------ live: motion
// Some browsers (iOS Safari, newer Chrome) ask for motion permission; the call must come straight from a tap.
export function motionNeedsPermission() {
  return typeof window.DeviceMotionEvent?.requestPermission === 'function';
}
export async function requestMotionPermission() {
  if (!motionNeedsPermission()) return 'granted';
  try { return await window.DeviceMotionEvent.requestPermission(); } catch { return 'denied'; }
}

// Read the accelerometer (and gyroscope if present) for `seconds`. The first
// two seconds are expected to be still (noise floor); after that the visitor walks
// or moves the phone. onTick gets { elapsed, samples, moving, steps }.
export function runMotionLive({ seconds = 10, onTick, signal } = {}) {
  return new Promise((resolve) => {
    const t0 = performance.now();
    const ts = [];
    const mag = [];
    let gyro = false;
    let linear = false;
    const reported = [];
    const onMotion = (e) => {
      const a = e.accelerationIncludingGravity;
      if (!a || a.x == null || a.y == null || a.z == null) return;
      ts.push(performance.now());
      mag.push(Math.hypot(a.x, a.y, a.z));
      if (e.rotationRate && e.rotationRate.alpha != null) gyro = true;
      if (e.acceleration && e.acceleration.x != null) linear = true;
      if (e.interval) reported.push(e.interval);
    };
    window.addEventListener('devicemotion', onMotion);
    const movingNow = () => {
      const now = performance.now();
      let i = ts.length - 1;
      const w = [];
      while (i >= 0 && now - ts[i] < 1000) w.push(mag[i--]);
      if (w.length < 5) return null;
      const m = w.reduce((s, v) => s + v, 0) / w.length;
      const sd = Math.sqrt(w.reduce((s, v) => s + (v - m) ** 2, 0) / w.length);
      return sd > 0.25;
    };
    let finished = false;
    const finish = () => {
      if (finished) return;
      finished = true;
      clearInterval(timer);
      window.removeEventListener('devicemotion', onMotion);
      const n = ts.length;
      if (n < 5) { resolve({ ok: false, error: 'nodata', samples: n }); return; }
      const span = (ts[n - 1] - ts[0]) / 1000;
      const dts = [];
      for (let i = 1; i < n; i++) dts.push(ts[i] - ts[i - 1]);
      // Noise floor: the quietest 1 s stretch (the visitor holds still at the start).
      let noise = Infinity;
      for (let a = 0, b = 0; a < n; a += Math.max(1, Math.round(n / 40))) {
        if (b < a) b = a;
        while (b < n && ts[b] - ts[a] < 1000) b++;
        if (ts[b - 1] - ts[a] < 900) break;
        let m = 0;
        for (let i = a; i < b; i++) m += mag[i];
        m /= b - a;
        let v = 0;
        for (let i = a; i < b; i++) v += (mag[i] - m) ** 2;
        noise = Math.min(noise, Math.sqrt(v / (b - a)));
      }
      if (!Number.isFinite(noise)) noise = null;
      // share of 1 s windows with movement, after the still period
      let win = 0;
      let mov = 0;
      for (let start = ts[0] + 2000; start + 1000 <= ts[n - 1]; start += 1000) {
        const w = [];
        for (let i = 0; i < n; i++) if (ts[i] >= start && ts[i] < start + 1000) w.push(mag[i]);
        if (w.length < 5) continue;
        const m = w.reduce((s, v) => s + v, 0) / w.length;
        const sd = Math.sqrt(w.reduce((s, v) => s + (v - m) ** 2, 0) / w.length);
        win++;
        if (sd > 0.25) mov++;
      }
      const iv = summarize(dts);
      resolve({
        ok: true,
        seconds: span,
        samples: n,
        hz: (n - 1) / span,
        intervalMs: iv.median,
        jitterMs: iv.sd,
        reportedIntervalMs: reported.length ? summarize(reported).median : null,
        gyro,
        linear,
        noise,
        movingShare: win ? mov / win : null,
        steps: countSteps(ts.map((t) => t - ts[0]), mag),
      });
    };
    const timer = setInterval(() => {
      const elapsed = (performance.now() - t0) / 1000;
      onTick?.({ elapsed, samples: ts.length, moving: movingNow(), steps: ts.length > 50 ? countSteps(ts, mag) : 0 });
      if (elapsed >= seconds || signal?.aborted || (elapsed > 3 && ts.length === 0)) finish();
    }, 250);
  });
}

// ------------------------------------------------------------------ live: location
// Time to first fix and accuracy over `seconds` of updates. Coordinates are used
// in memory only, to measure how much consecutive fixes wander, and are dropped.
export function runGpsLive({ seconds = 15, maxWait = 40, onTick, signal } = {}) {
  return new Promise((resolve) => {
    if (!navigator.geolocation) { resolve({ ok: false, error: 'unsupported' }); return; }
    const t0 = performance.now();
    let fixes = [];
    let firstAt = null;
    let error = null;
    let watch = null;
    let finished = false;
    const finish = () => {
      if (finished) return;
      finished = true;
      clearInterval(timer);
      if (watch != null) navigator.geolocation.clearWatch(watch);
      if (!fixes.length) { resolve({ ok: false, error: error || 'timeout' }); return; }
      const acc = summarize(fixes.map((f) => f.acc));
      const steps = [];
      for (let i = 1; i < fixes.length; i++) steps.push(haversine(fixes[i - 1], fixes[i]));
      const span = (fixes[fixes.length - 1].t - fixes[0].t) / 1000;
      const out = {
        ok: true,
        ttffMs: firstAt - t0,
        fixes: fixes.length,
        updateHz: fixes.length > 1 && span > 0 ? (fixes.length - 1) / span : null,
        accFirst: fixes[0].acc,
        accBest: acc.min,
        accMedian: acc.median,
        wanderM: steps.length ? summarize(steps).median : null,
        altitude: fixes.some((f) => f.alt != null),
        speed: fixes.some((f) => f.spd != null),
      };
      fixes = [];
      resolve(out);
    };
    watch = navigator.geolocation.watchPosition(
      (p) => {
        const c = p.coords;
        const now = performance.now();
        if (firstAt == null) firstAt = now;
        fixes.push({ t: now, acc: c.accuracy, lat: c.latitude, lon: c.longitude, alt: c.altitude, spd: c.speed });
        onTick?.({ elapsed: (now - t0) / 1000, fixes: fixes.length, acc: c.accuracy });
      },
      (e) => {
        error = e.code === 1 ? 'denied' : e.code === 2 ? 'unavailable' : 'timeout';
        if (e.code === 1 || !fixes.length) finish();
      },
      { enableHighAccuracy: true, maximumAge: 0, timeout: maxWait * 1000 },
    );
    const timer = setInterval(() => {
      const elapsed = (performance.now() - t0) / 1000;
      onTick?.({ elapsed, fixes: fixes.length, acc: fixes.length ? fixes[fixes.length - 1].acc : null });
      const sinceFirst = firstAt == null ? 0 : (performance.now() - firstAt) / 1000;
      if (signal?.aborted || sinceFirst >= seconds || elapsed >= maxWait) finish();
    }, 500);
  });
}
