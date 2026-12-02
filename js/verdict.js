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
  const det = bestDetFps(R);
  if (det) return { fps: det.fps * ratio(id, 320), basis: 'estimate' };
  return null;
}

// One row per task, in a fixed order. status: good | warn | bad | none.
export function capabilityMap(R, t, lang) {
  const rows = [];
  const add = (key, group, title, status, text, basis, value, unit) => rows.push({ key, group, title, status, text, basis, value, unit });
  const none = (key, group, title) => { add(key, group, title, 'none', t('cap.untested'), 'none'); rows[rows.length - 1].todo = 'test'; };
  const noneLive = (key, group, title) => { add(key, group, title, 'none', t('cap.live.untested'), 'none'); rows[rows.length - 1].todo = 'live'; };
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

  // Detection: the plain test, or Setel's timings when they are faster (or the only ones).
  const det = R.vision?.yolo26n;
  const bestDet = bestDetFps(R);
  if (bestDet) {
    const f320 = bestDet.fps;
    const t640 = R.tune?.sizes?.[640];
    const f640 = Math.max(det?.sizes?.[640]?.fps ?? 0, t640?.basis === 'measured' && t640.ms > 0 ? 1000 / t640.ms : 0);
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

  const ss = R.soundscape;
  if (ss) {
    const pct = ss.duty * 100;
    const [st, k] = ss.duty <= 0.05 ? ['good', 'always'] : ss.duty <= 0.5 ? ['good', 'ok'] : ['warn', 'slow'];
    add('soundscape', 'sound', t('cap.soundscape'), st, t(`cap.soundscape.${k}`, { pct: fmt(pct, lang, pct < 1 ? 2 : 1) }), 'measured', ss.duty, 'duty');
  } else none('soundscape', 'sound', t('cap.soundscape'));

  // Listening station: the field result, from the battery level over a long run.
  const stn = live.station;
  if (stn && !stn.ok) {
    add('station', 'sound', t('cap.station'), stn.error === 'denied' ? 'none' : 'bad', stn.error === 'denied' ? t('cap.denied') : t('cap.station.error'), stn.error === 'denied' ? 'none' : 'measured');
  } else if (stn) {
    const h = stn.hours || 0;
    if (h < 0.25) add('station', 'sound', t('cap.station'), 'warn', t('cap.station.short', { m: Math.round(h * 60) }), 'measured');
    else if (Number.isFinite(stn.drainPerHour) && stn.drainPerHour > 0) {
      const d = stn.drainPerHour;
      const s2 = d <= 5 ? 'good' : d <= 12 ? 'warn' : 'bad';
      add('station', 'sound', t('cap.station'), s2, t(`cap.station.${s2}`, { h: fmt(h, lang, 1), d: fmt(d, lang, 1), life: fmt(100 / d, lang, 0) }), 'measured', d, '%/h');
    } else add('station', 'sound', t('cap.station'), stn.gaps ? 'warn' : 'good', t(stn.battState === 'charging' ? 'cap.station.charging' : 'cap.station.nobatt', { h: fmt(h, lang, 1), gaps: stn.gaps }), 'measured');
  } else noneLive('station', 'sound', t('cap.station'));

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

  // Live chat with a language model (a live test): writing speed felt in a real conversation.
  const chat = live.chat;
  if (chat?.ok && Number.isFinite(chat.tg)) {
    const tg = chat.tg;
    const [st, k] = tg >= 8 ? ['good', 'great'] : tg >= 4 ? ['good', 'ok'] : tg >= 1.5 ? ['warn', 'slow'] : ['bad', 'bad'];
    add('chat', 'language', t('cap.chat'), st, t(`cap.chat.${k}`, { tg: fmt3(tg, lang), name: chat.name }), 'measured', tg, 'tok/s');
  } else if (chat && !chat.ok) add('chat', 'language', t('cap.chat'), 'bad', t('cap.chat.error'), 'measured');
  else noneLive('chat', 'language', t('cap.chat'));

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

// Detection speed at 320 px: the better of the plain test and the tuned
// settings found by Setel mode, so a device is judged at its best.
export function bestDetFps(R) {
  const plain = R.vision?.yolo26n?.sizes?.[320]?.fps;
  const t320 = R.tune?.sizes?.[320];
  const tf = t320 && t320.basis === 'measured' && t320.ms > 0 ? 1000 / t320.ms : null;
  const v = [plain, tf].filter((x) => Number.isFinite(x));
  if (!v.length) return null;
  const fps = Math.max(...v);
  const k = R.tune?.ort?.best?.k;
  // Only worth a note when Setel used a different thread count than the plain test.
  const tuned = tf != null && tf === fps && (!Number.isFinite(plain) || (tf > plain * 1.05 && k !== R.vision?.yolo26n?.threads));
  return { fps, tuned, threads: k };
}

// Device grade: a ladder of real jobs, from lightest to heaviest. The grade is
// the last rung reached without a gap: a rung that failed caps it, a rung that
// was not tested makes it a minimum ("at least"), never a guess.
export const GRADE_MAX = 7;
export function deviceGrade(R, t, lang) {
  const live = R.live || {};
  const rungs = [];
  const rung = (n, key, status, why) => rungs.push({ n, key, status, why });
  const pct = (x) => fmt(x * 100, lang, x < 0.01 ? 2 : 1);

  const ran = !!(R.cpu || R.soundscape || R.sensorAi || R.sustain || Object.keys(R.vision || {}).length || Object.keys(R.audio || {}).length || (R.llm || []).length || (R.vlm || []).length || R.tune);
  rung(1, 'logger', ran ? 'pass' : 'open', ran ? t('grade.r.logger.why') : null);

  const ss = R.soundscape;
  const har = R.sensorAi?.har;
  if (!ss && !har) rung(2, 'listenLite', 'open', null);
  else {
    const ok = (!ss || ss.duty <= 0.5) && (!har || har.duty <= 0.1);
    const why = ss ? t('grade.r.listenLite.why', { pct: pct(ss.duty) }) : t('grade.r.sensor.why', { pct: fmt(har.duty * 100, lang, 3) });
    rung(2, 'listenLite', ok ? 'pass' : 'fail', why);
  }

  const au = R.audio?.['efficientat-mn04'] || R.audio?.['efficientat-mn10'];
  if (!au) rung(3, 'listen', 'open', null);
  else rung(3, 'listen', au.window.duty <= 0.5 ? 'pass' : 'fail', t('grade.r.listen.why', { pct: pct(au.window.duty) }));

  const det = bestDetFps(R);
  if (!det) rung(4, 'camPeriodic', 'open', null);
  else rung(4, 'camPeriodic', det.fps >= 0.5 ? 'pass' : 'fail', t('grade.r.camPeriodic.why', { sec: fmt(1 / det.fps, lang, det.fps >= 1 ? 2 : 1) }));

  const cam = live.camera?.ok && Number.isFinite(live.camera.fps) ? live.camera.fps : null;
  if (!det && cam == null) rung(5, 'camLive', 'open', null);
  else {
    const ft = det ? det.fps / (1 + 0.003 * det.fps) : 0;
    const ok = ft >= 8 || (cam != null && cam >= 10);
    const why = cam != null ? t('grade.r.camLive.cam', { fps: fmt3(cam, lang) }) : t('grade.r.camLive.why', { fps: fmt3(ft, lang) });
    rung(5, 'camLive', ok ? 'pass' : 'fail', why);
  }

  const chatRun = live.chat?.ok && Number.isFinite(live.chat.tg) ? { tg: live.chat.tg, name: live.chat.name } : null;
  const llm = [...(R.llm || []).filter((l) => l && Number.isFinite(l.tg)), chatRun].filter(Boolean).sort((a, b) => b.tg - a.tg)[0];
  if (!llm) rung(6, 'language', 'open', null);
  else rung(6, 'language', llm.tg >= 4 ? 'pass' : 'fail', t('grade.r.language.why', { tg: fmt3(llm.tg, lang), name: llm.name }));

  const vlm = (R.vlm || []).filter((v) => v && Number.isFinite(v.totalMs)).sort((a, b) => a.totalMs - b.totalMs)[0];
  if (!vlm) rung(7, 'multi', 'open', null);
  else rung(7, 'multi', vlm.totalMs <= 45000 ? 'pass' : 'fail', t('grade.r.multi.why', { sec: fmt(vlm.totalMs / 1000, lang, 0) }));

  let level = 0;
  for (const r of rungs) { if (r.status !== 'pass') break; level = r.n; }
  const stop = rungs.find((r) => r.n === level + 1) || null;
  const sure = !stop || stop.status === 'fail';
  // Strengths above the cap, so a single weak spot does not hide them.
  const also = rungs.filter((r) => r.n > level + 1 && r.status === 'pass');
  // A short run cannot judge the higher rungs: count only what was tested.
  const open = rungs.filter((r) => r.status === 'open');
  const tested = rungs.length - open.length;
  return { level, max: GRADE_MAX, sure, stop, rungs, also, open, tested, complete: !open.length };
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

// "Second life": up to three roles this device suits, plus what it should not
// be used for (the permacomputing "Not Doing"). Built only from the map above.
export function secondLife(R, t, lang) {
  const rows = capabilityMap(R, t, lang);
  const row = (k) => rows.find((r) => r.key === k);
  const st = (k) => row(k)?.status;
  const good = (k) => st(k) === 'good';
  const roles = [];
  const avoid = [];

  const au = R.audio?.['efficientat-mn04'] || R.audio?.['efficientat-mn10'];
  if (good('audio')) roles.push({ key: 'listen', why: t('role.listen.why', { pct: fmt(au.window.duty * 100, lang, au.window.duty < 0.01 ? 2 : 1) }) });
  else if (good('soundscape')) roles.push({ key: 'listenLite', why: t('role.listenLite.why', { pct: fmt(R.soundscape.duty * 100, lang, 2) }) });

  const cam = R.live?.camera;
  const det = bestDetFps(R);
  if (cam?.ok && Number.isFinite(cam.fps) && cam.fps >= 3) roles.push({ key: 'counter', why: t('role.counter.why', { fps: fmt3(cam.fps, lang) }) });
  else if (det && det.fps >= 4) roles.push({ key: 'counter', why: t('role.counter.why', { fps: fmt3(det.fps, lang) }) });
  else if (det && det.fps >= 0.05) roles.push({ key: 'trap', why: t('role.trap.why', { sec: fmt(1 / det.fps, lang, det.fps >= 1 ? 1 : 0) }) });

  const har = R.sensorAi?.har;
  if (har && good('sensorai') && st('motion') !== 'bad') roles.push({ key: 'tracker', why: t('role.tracker.why', { pct: fmt(har.duty * 100, lang, 4) }) });

  const chatLive = R.live?.chat?.ok && Number.isFinite(R.live.chat.tg) ? R.live.chat : null;
  const llm = [...(R.llm || []).filter((l) => Number.isFinite(l.tg)), chatLive].filter(Boolean).sort((a, b) => b.tg - a.tg)[0];
  if (llm && llm.tg >= 4) roles.push({ key: 'notes', why: t('role.notes.why', { name: llm.name, tg: fmt3(llm.tg, lang) }) });

  if (R.sustain && R.sustain.ratio >= 0.85 && (R.device?.cores || 0) >= 4) roles.push({ key: 'server', why: t('role.server.why', { pct: Math.round(R.sustain.ratio * 100) }) });

  // Almost everything has a place: any device can keep and pass on data.
  const top = roles.slice(0, 3);
  top.push({ key: 'logger', why: t('role.logger.why') });

  if (llm && llm.tg < 4) avoid.push({ key: 'llm', why: t('avoid.llm', { tg: fmt3(llm.tg, lang) }) });
  if (det && det.fps < 4) avoid.push({ key: 'video', why: t('avoid.video', { fps: fmt3(det.fps, lang) }) });
  const vlm = (R.vlm || []).find((v) => Number.isFinite(v.totalMs));
  if (vlm && vlm.totalMs > 45000) avoid.push({ key: 'vlm', why: t('avoid.vlm', { sec: fmt(vlm.totalMs / 1000, lang, 0) }) });
  if (au && au.window.duty > 0.5) avoid.push({ key: 'listenModel', why: t('avoid.listenModel') });
  if (R.sustain && R.sustain.ratio < 0.65) avoid.push({ key: 'heat', why: t('avoid.heat', { pct: Math.round(R.sustain.ratio * 100) }) });
  return { roles: top, avoid };
}
