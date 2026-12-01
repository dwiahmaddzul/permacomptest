// Classic (non-module) worker so it also runs on older mobile browsers.
// Runs one compiled kernel module at a time; the main thread sends commands.
'use strict';

let ex = null;
const now = () => performance.now();

function reply(id, data) {
  self.postMessage(Object.assign({ id: id, ok: true }, data));
}

function prepare(kind, param) {
  if (!ex) throw new Error('kernel not loaded');
  if (kind === 'gemm') {
    if (!ex.gemm_init(param)) throw new Error('gemm_init(' + param + ') failed (memory?)');
    const work = ex.gemm_flops();
    return { call: function () { return ex.gemm_run(1); }, work: work };
  }
  if (kind === 'dot8') {
    if (!ex.dot8_init(param)) throw new Error('dot8_init failed');
    const reps = 256;
    const work = ex.dot8_ops() * reps;
    return { call: function () { return ex.dot8_run(reps); }, work: work };
  }
  if (kind === 'read') {
    if (!ex.bw_init(param)) throw new Error('bw_init(' + param + ') failed (memory?)');
    return { call: function () { return ex.bw_read(1); }, work: ex.bw_bytes() };
  }
  if (kind === 'copy') {
    if (!ex.bw_init(param)) throw new Error('bw_init(' + param + ') failed (memory?)');
    return { call: function () { return ex.bw_copy(1); }, work: ex.bw_bytes() };
  }
  throw new Error('unknown kernel ' + kind);
}

// Warm up in short windows until throughput stops improving, i.e. the engine
// has moved the kernel from its baseline compiler to the optimising one.
function warmup(k, minMs, maxMs) {
  const start = now();
  let best = 0;
  let sink = 0;
  for (;;) {
    let n = 0;
    const t0 = now();
    let t = t0;
    do { sink += k.call(); n++; t = now(); } while (t - t0 < 100);
    const rate = n / (t - t0);
    const elapsed = t - start;
    if (elapsed >= maxMs) break;
    if (elapsed >= minMs && rate <= best * 1.03) break;
    if (rate > best) best = rate;
  }
  return sink;
}

// Run `kind` repeatedly for `ms` milliseconds after the warm-up.
// Returns work done and time.
function bench(kind, param, ms, warmMs) {
  const k = prepare(kind, param);
  let sink = warmup(k, warmMs, warmMs * 6);
  let calls = 0;
  const t0 = now();
  let t = t0;
  while (t - t0 < ms) {
    sink += k.call();
    calls++;
    t = now();
  }
  return { work: calls * k.work, ms: t - t0, calls: calls, sink: sink };
}

// All-thread variant: every worker warms up until the same wall-clock start and
// measures until the same end, so the windows overlap exactly and the sum of
// the per-thread rates is a fair aggregate.
const wall = function () {
  return (typeof performance.timeOrigin === 'number' ? performance.timeOrigin + performance.now() : Date.now());
};
function benchSync(kind, param, startAt, endAt) {
  const k = prepare(kind, param);
  let sink = 0;
  while (wall() < startAt) sink += k.call();
  let calls = 0;
  const t0 = now();
  while (wall() < endAt) { sink += k.call(); calls++; }
  return { work: calls * k.work, ms: now() - t0, calls: calls, sink: sink };
}

// Sustained load: report throughput once per tick until `ms` has passed.
function sustain(param, ms, tickMs) {
  const k = prepare('gemm', param);
  k.call();
  const t0 = now();
  let tLast = t0;
  let work = 0;
  let idx = 0;
  for (;;) {
    k.call();
    work += k.work;
    const t = now();
    if (t - tLast >= tickMs) {
      self.postMessage({ type: 'tick', idx: idx++, t: t - t0, dt: t - tLast, work: work });
      tLast = t;
      work = 0;
    }
    if (t - t0 >= ms) break;
  }
  return { ms: now() - t0, ticks: idx };
}

// Largest WebAssembly.Memory we can reserve (not touched, so no RAM is used).
function memprobe(sizesMB) {
  for (let i = 0; i < sizesMB.length; i++) {
    const mb = sizesMB[i];
    try {
      const pages = Math.min(65536, Math.round(mb * 16));
      const m = new WebAssembly.Memory({ initial: pages, maximum: pages });
      if (m.buffer.byteLength > 0) return { maxMB: mb };
    } catch (e) { /* try smaller */ }
  }
  return { maxMB: 0 };
}

self.onmessage = function (e) {
  const m = e.data;
  const finish = function (p) {
    Promise.resolve(p).then(function (data) { reply(m.id, data); }, function (err) {
      self.postMessage({ id: m.id, ok: false, error: String((err && err.message) || err) });
    });
  };
  try {
    if (m.cmd === 'load') {
      finish(WebAssembly.instantiate(m.module, {}).then(function (inst) {
        ex = inst.exports;
        return { variant: ex.variant() };
      }));
    } else if (m.cmd === 'bench') {
      finish(bench(m.kind, m.param, m.ms, m.warmMs || 200));
    } else if (m.cmd === 'benchSync') {
      finish(benchSync(m.kind, m.param, m.startAt, m.endAt));
    } else if (m.cmd === 'sustain') {
      finish(sustain(m.param, m.ms, m.tickMs || 1000));
    } else if (m.cmd === 'memprobe') {
      finish(memprobe(m.sizesMB));
    } else {
      throw new Error('unknown command ' + m.cmd);
    }
  } catch (err) {
    self.postMessage({ id: m.id, ok: false, error: String((err && err.message) || err) });
  }
};
