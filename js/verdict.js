// Turn measurements into a capability map ("which AI tasks can this device do?")
// and derive rough estimates for models that were not tested.
// Pure functions: (results, t, lang) -> data.
import { fmt, fmt3, fmtMs } from './util.js';
import { VISION_MODELS } from './vision.js';

// Larger vision models (fused GFLOPs from Ultralytics, measured for this project).
const VISION_FAMILY = [
  { name: 'YOLO26s', gflops: { 320: 5.19, 640: 20.93 } },
  { name: 'YOLO26m', gflops: { 320: 17.06, 640: 68.43 } },
];

// Typical Q4_K_M GGUF sizes for common model sizes (bytes), for scaling.
const LLM_FAMILY = [
  { name: '0.5B Q4_K_M', bytes: 0.49e9 },
  { name: '1B Q4_K_M', bytes: 0.81e9 },
  { name: '1.5B Q4_K_M', bytes: 1.12e9 },
  { name: '3B Q4_K_M', bytes: 2.0e9 },
  { name: '7B/8B Q4_K_M', bytes: 4.7e9 },
];

const ratio = (id, s) => VISION_MODELS.yolo26n.gflops[s] / VISION_MODELS[id].gflops[s];

// Frames per second at 320 px for a vision task: measured, or estimated from detection.
function visionFps(R, id) {
  const v = R.vision?.[id];
  if (v?.sizes?.[320]) return { fps: v.sizes[320].fps, basis: 'measured' };
  const det = R.vision?.yolo26n?.sizes?.[320];
  if (det) return { fps: det.fps * ratio(id, 320), basis: 'estimate' };
  return null;
}

// One row per task, in a fixed order. status: good | warn | bad | none.
export function capabilityMap(R, t, lang) {
  const rows = [];
  const add = (key, group, title, status, text, basis, value, unit) => rows.push({ key, group, title, status, text, basis, value, unit });
  const none = (key, group, title) => add(key, group, title, 'none', t('cap.untested'), 'none');
  const noneLive = (key, group, title) => add(key, group, title, 'none', t('cap.live.untested'), 'none');
  const live = R.live || {};
  const d = R.device;

  // --- platform
  if (d) {
    if (!d.wasm?.simd) add('cpu', 'base', t('v.cpu'), 'bad', t('v.cpu.noSimd'), 'measured');
    else if (!d.coi) add('cpu', 'base', t('v.cpu'), 'warn', t('v.cpu.oneThread'), 'measured');
    else add('cpu', 'base', t('v.cpu'), 'good', t('v.cpu.full', { n: d.cores || '?' }), 'measured');
  }

  // --- vision
  const cls = R.vision?.['yolo26n-cls']?.sizes?.[224];
  if (cls) {
    const ms = cls.latency.median;
    const msTxt = fmtMs(ms, lang);
    const [st, k] = ms <= 50 ? ['good', 'fast'] : ms <= 250 ? ['good', 'ok'] : ms <= 1500 ? ['warn', 'slow'] : ['bad', 'bad'];
    add('cls', 'vision', t('cap.cls'), st, t(`v.cls.${k}`, { ms: msTxt }), 'measured', ms, 'ms');
  } else none('cls', 'vision', t('cap.cls'));

  const det = R.vision?.yolo26n;
  if (det?.sizes?.[320]) {
    const f320 = det.sizes[320].fps;
    const f640 = det.sizes[640]?.fps ?? 0;
    let st, text;
    if (f640 >= 15) { st = 'good'; text = t('v.det.rt640', { fps: fmt3(f640, lang) }); }
    else if (f320 >= 15) { st = 'good'; text = t('v.det.rt320', { fps: fmt3(f320, lang) }); }
    else if (f320 >= 4) { st = 'good'; text = t('v.det.monitor', { fps: fmt3(f320, lang) }); }
    else if (f320 >= 0.5) { st = 'warn'; text = t('v.det.periodic', { sec: fmt(1 / f320, lang, 1) }); }
    else { st = 'bad'; text = t('v.det.slow', { sec: fmt(1 / f320, lang, 0) }); }
    add('det', 'vision', t('cap.det'), st, text, 'measured', f320, 'fps');

    // Tracking = detection on every frame + association (a few ms), so it follows detection speed.
    const ft = f320 / (1 + 0.003 * f320);
    let ts, tt;
    if (ft >= 15) { ts = 'good'; tt = t('cap.track.rt', { fps: fmt3(ft, lang) }); }
    else if (ft >= 8) { ts = 'good'; tt = t('cap.track.slow', { fps: fmt3(ft, lang) }); }
    else if (ft >= 3) { ts = 'warn'; tt = t('cap.track.count', { fps: fmt3(ft, lang) }); }
    else { ts = 'bad'; tt = t('cap.track.no', { fps: fmt3(ft, lang) }); }
    add('track', 'vision', t('cap.track'), ts, tt, 'estimate', ft, 'fps');
  } else {
    none('det', 'vision', t('cap.det'));
    none('track', 'vision', t('cap.track'));
  }

  // Live camera: detection plus tracking on real frames (a live test, after permission).
  const cam = live.camera;
  if (cam) {
    if (cam.ok && Number.isFinite(cam.fps)) {
      const f = cam.fps;
      const [st, k] = f >= 10 ? ['good', 'good'] : f >= 3 ? ['warn', 'slow'] : ['bad', 'bad'];
      add('camera', 'vision', t('cap.camera'), st, t(`cap.camera.${k}`, { fps: fmt3(f, lang) }), 'measured', f, 'fps');
    } else if (cam.error === 'denied') add('camera', 'vision', t('cap.camera'), 'none', t('cap.denied'), 'none');
    else add('camera', 'vision', t('cap.camera'), 'bad', t('cap.camera.error'), 'measured');
  } else noneLive('camera', 'vision', t('cap.camera'));

  const pose = visionFps(R, 'yolo26n-pose');
  if (pose) {
    const f = pose.fps;
    const [st, k] = f >= 10 ? ['good', 'rt'] : f >= 3 ? ['good', 'ok'] : f >= 0.5 ? ['warn', 'slow'] : ['bad', 'no'];
    add('pose', 'vision', t('cap.pose'), st, t(`cap.pose.${k}`, { fps: fmt3(f, lang) }), pose.basis, f, 'fps');
  } else none('pose', 'vision', t('cap.pose'));

  const seg = visionFps(R, 'yolo26n-seg');
  if (seg) {
    const f = seg.fps;
    const [st, k] = f >= 8 ? ['good', 'rt'] : f >= 2 ? ['good', 'ok'] : f >= 0.3 ? ['warn', 'slow'] : ['bad', 'no'];
    add('seg', 'vision', t('cap.seg'), st, t(`cap.seg.${k}`, { fps: fmt3(f, lang) }), seg.basis, f, 'fps');
  } else none('seg', 'vision', t('cap.seg'));

  // --- sound
  const au = R.audio?.['efficientat-mn04'] || R.audio?.['efficientat-mn10'];
  if (au) {
    const duty = au.window.duty;
    const pct = duty * 100;
    const [st, k] = duty <= 0.05 ? ['good', 'always'] : duty <= 0.5 ? ['good', 'rt'] : duty <= 1 ? ['warn', 'near'] : ['bad', 'batch'];
    const hourSec = au.clip.rtf * 3600;
    const hour = hourSec < 120 ? t('cap.audio.sec', { n: fmt(hourSec, lang, hourSec < 10 ? 1 : 0) }) : t('cap.audio.min', { n: fmt(hourSec / 60, lang, 0) });
    add('audio', 'sound', t('cap.audio'), st, `${t(`cap.audio.${k}`, { pct: fmt(pct, lang, pct < 1 ? 2 : 1) })} ${t('cap.audio.hour', { t: hour })}`, 'measured', duty, 'duty');
  } else none('audio', 'sound', t('cap.audio'));

  // --- sensors and lightweight (traditional) AI
  const har = R.sensorAi?.har;
  if (har) {
    const pct = har.duty * 100;
    const [st, k] = har.duty <= 0.01 ? ['good', 'always'] : har.duty <= 0.1 ? ['good', 'ok'] : har.duty <= 0.5 ? ['warn', 'slow'] : ['bad', 'bad'];
    add('sensorai', 'sensor', t('cap.sensorai'), st, t(`cap.sensorai.${k}`, { pct: fmt(pct, lang, pct < 0.01 ? 4 : pct < 1 ? 3 : 1), ms: fmtMs(har.trainMs, lang) }), 'measured', har.duty, 'duty');
  } else none('sensorai', 'sensor', t('cap.sensorai'));

  const mo = live.motion;
  if (mo) {
    if (!mo.ok) add('motion', 'sensor', t('cap.motion'), mo.error === 'denied' ? 'none' : 'bad', mo.error === 'denied' ? t('cap.denied') : t('cap.motion.none'), mo.error === 'denied' ? 'none' : 'measured');
    else {
      const hz = mo.hz;
      const [st, k] = hz >= 40 ? ['good', mo.gyro ? 'full' : 'acc'] : hz >= 15 ? ['warn', 'slow'] : ['bad', 'bad'];
      add('motion', 'sensor', t('cap.motion'), st, t(`cap.motion.${k}`, { hz: fmt(hz, lang, 0) }), 'measured', hz, 'Hz');
    }
  } else noneLive('motion', 'sensor', t('cap.motion'));

  const gp = live.gps;
  if (gp) {
    if (!gp.ok) {
      if (gp.error === 'denied') add('gps', 'sensor', t('cap.gps'), 'none', t('cap.denied'), 'none');
      else add('gps', 'sensor', t('cap.gps'), 'bad', t(gp.error === 'unavailable' || gp.error === 'unsupported' ? 'cap.gps.unavailable' : 'cap.gps.timeout'), 'measured');
    } else {
      const acc = gp.accMedian;
      const sec = gp.ttffMs / 1000;
      const [st, k] = acc <= 20 && sec <= 15 ? ['good', 'good'] : acc <= 20 ? ['warn', 'slow'] : acc <= 100 ? ['warn', 'coarse'] : ['bad', 'bad'];
      add('gps', 'sensor', t('cap.gps'), st, t(`cap.gps.${k}`, { s: fmt(sec, lang, sec < 10 ? 1 : 0), m: fmt(acc, lang, 0) }), 'measured', acc, 'm');
    }
  } else noneLive('gps', 'sensor', t('cap.gps'));

  // --- language
  const llms = (R.llm || []).filter((l) => l && Number.isFinite(l.tg));
  if (llms.length) {
    for (const L of llms) {
      const tg = L.tg;
      const [st, k] = tg >= 8 ? ['good', 'great'] : tg >= 4 ? ['good', 'ok'] : tg >= 1.5 ? ['warn', 'slow'] : ['bad', 'bad'];
      add(`llm-${L.id}${L.gpu ? '-gpu' : ''}`, 'language', t('v.llm', { name: `${L.name}${L.gpu ? ', WebGPU' : ''}` }), st, t(`v.llm.${k}`, { tg: fmt3(tg, lang) }), 'measured', tg, 'tok/s');
    }
    const best = llms.filter((l) => Number.isFinite(l.pp) && l.pp > 0).sort((a, b) => b.pp - a.pp)[0];
    if (best) {
      const sec = 1000 / best.pp;
      const st = sec <= 10 ? 'good' : sec <= 60 ? 'warn' : 'bad';
      add('rag', 'language', t('cap.rag'), st, t('cap.rag.text', { sec: fmt(sec, lang, sec < 10 ? 1 : 0), name: best.name }), 'measured', sec, 's');
    }
  } else {
    none('llm', 'language', t('cap.llm'));
    none('rag', 'language', t('cap.rag'));
  }

  const vlm = (R.vlm || []).filter((v) => v && Number.isFinite(v.totalMs));
  if (vlm.length) {
    for (const V of vlm) {
      const sec = V.totalMs / 1000;
      const [st, k] = sec <= 8 ? ['good', 'live'] : sec <= 45 ? ['warn', 'periodic'] : ['bad', 'no'];
      add(`vlm-${V.id}`, 'language', t('cap.vlm'), st, t(`cap.vlm.${k}`, { sec: fmt(sec, lang, sec < 10 ? 1 : 0), name: V.name }), 'measured', sec, 's');
    }
  } else none('vlm', 'language', t('cap.vlm'));

  // --- endurance
  const S = R.sustain;
  if (S && Number.isFinite(S.ratio)) {
    const pct = Math.round(S.ratio * 100);
    const st = S.ratio >= 0.85 ? 'good' : S.ratio >= 0.65 ? 'warn' : 'bad';
    add('sus', 'base', t('v.sus'), st, t(`v.sus.${st}`, { pct, s: S.seconds }), 'measured', S.ratio, 'ratio');
  } else none('sus', 'base', t('v.sus'));
  return rows;
}

// Tested (or estimated) rows only: used for the LCD and the copied summary.
export function verdicts(R, t, lang) {
  return capabilityMap(R, t, lang).filter((r) => r.status !== 'none');
}

export function estimates(R, t, lang) {
  const rows = [];
  const notes = [];
  const det = R.vision?.yolo26n;
  if (det?.sizes?.[320] && det?.sizes?.[640]) {
    for (const m of VISION_FAMILY) {
      for (const s of [320, 640]) {
        const fps = det.sizes[s].fps * (VISION_MODELS.yolo26n.gflops[s] / m.gflops[s]);
        rows.push({ group: 'vision', model: `${m.name} ${s} px`, text: t('est.fps', { x: fmt3(fps, lang) }), value: fps });
      }
    }
  } else notes.push(t('est.needDet'));

  const ref = (R.llm || []).filter((l) => l && !l.gpu && Number.isFinite(l.tg) && l.bytes).sort((a, b) => b.bytes - a.bytes)[0];
  if (ref) {
    const ramGB = R.device?.memoryGB || null;
    for (const m of LLM_FAMILY) {
      if (Math.abs(m.bytes - ref.bytes) / ref.bytes < 0.15) continue;
      const tg = ref.tg * (ref.bytes / m.bytes);
      const needGB = (m.bytes * 1.15) / 1e9 + 0.4;
      const tight = ramGB && ramGB < 8 && needGB > ramGB * 0.6;
      rows.push({ group: 'llm', model: m.name, text: t('est.tps', { x: fmt3(tg, lang) }) + (tight ? ` (${t('est.ram')})` : ''), value: tg, tight });
    }
  } else notes.push(t('est.needLlm'));
  return { rows, notes };
}
