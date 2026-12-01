// Turn measurements into plain verdicts, and derive rough estimates for
// models that were not tested. Pure functions: (results, t, lang) -> data.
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

export function verdicts(R, t, lang) {
  const items = [];
  const d = R.device;

  if (d) {
    if (!d.wasm?.simd) items.push({ key: 'cpu', status: 'bad', title: t('v.cpu'), text: t('v.cpu.noSimd') });
    else if (!d.coi) items.push({ key: 'cpu', status: 'warn', title: t('v.cpu'), text: t('v.cpu.oneThread') });
    else items.push({ key: 'cpu', status: 'good', title: t('v.cpu'), text: t('v.cpu.full', { n: d.cores || '?' }) });
  }

  const det = R.vision?.yolo26n;
  if (det?.sizes?.[320]) {
    const f320 = det.sizes[320].fps;
    const f640 = det.sizes[640]?.fps ?? 0;
    let status, text;
    if (f640 >= 15) { status = 'good'; text = t('v.det.rt640', { fps: fmt3(f640, lang) }); }
    else if (f320 >= 15) { status = 'good'; text = t('v.det.rt320', { fps: fmt3(f320, lang) }); }
    else if (f320 >= 4) { status = 'good'; text = t('v.det.monitor', { fps: fmt3(f320, lang) }); }
    else if (f320 >= 0.5) { status = 'warn'; text = t('v.det.periodic', { sec: fmt(1 / f320, lang, 1) }); }
    else { status = 'bad'; text = t('v.det.slow', { sec: fmt(1 / f320, lang, 0) }); }
    items.push({ key: 'det', status, title: `${t('v.det')} (YOLO26n)`, text, value: f320, unit: 'FPS@320' });
  }

  const cls = R.vision?.['yolo26n-cls']?.sizes?.[224];
  if (cls) {
    const ms = cls.latency.median;
    const msTxt = fmtMs(ms, lang);
    let status, text;
    if (ms <= 50) { status = 'good'; text = t('v.cls.fast', { ms: msTxt }); }
    else if (ms <= 250) { status = 'good'; text = t('v.cls.ok', { ms: msTxt }); }
    else if (ms <= 1500) { status = 'warn'; text = t('v.cls.slow', { ms: msTxt }); }
    else { status = 'bad'; text = t('v.cls.bad', { ms: msTxt }); }
    items.push({ key: 'cls', status, title: `${t('v.cls')} (YOLO26n-cls)`, text, value: ms, unit: 'ms' });
  }

  for (const L of R.llm || []) {
    if (!L || !Number.isFinite(L.tg)) continue;
    const tg = L.tg;
    let status, text;
    if (tg >= 8) { status = 'good'; text = t('v.llm.great', { tg: fmt3(tg, lang) }); }
    else if (tg >= 4) { status = 'good'; text = t('v.llm.ok', { tg: fmt3(tg, lang) }); }
    else if (tg >= 1.5) { status = 'warn'; text = t('v.llm.slow', { tg: fmt3(tg, lang) }); }
    else { status = 'bad'; text = t('v.llm.bad', { tg: fmt3(tg, lang) }); }
    if (Number.isFinite(L.pp) && L.pp > 0) text += ' ' + t('v.llm.prompt', { sec: fmt(500 / L.pp, lang, 500 / L.pp < 10 ? 1 : 0) });
    const backend = L.gpu ? ', WebGPU' : '';
    items.push({ key: `llm-${L.id}${L.gpu ? '-gpu' : ''}`, status, title: t('v.llm', { name: `${L.name}${backend}` }), text, value: tg, unit: 'tok/s' });
  }

  const S = R.sustain;
  if (S && Number.isFinite(S.ratio)) {
    const pct = Math.round(S.ratio * 100);
    const status = S.ratio >= 0.85 ? 'good' : S.ratio >= 0.65 ? 'warn' : 'bad';
    items.push({ key: 'sus', status, title: t('v.sus'), text: t(`v.sus.${status}`, { pct, s: S.seconds }), value: S.ratio, unit: 'ratio' });
  }
  return items;
}

export function estimates(R, t, lang) {
  const rows = [];
  const notes = [];
  const det = R.vision?.yolo26n;
  if (det?.sizes?.[320] && det?.sizes?.[640]) {
    for (const m of VISION_FAMILY) {
      for (const s of [320, 640]) {
        const base = det.sizes[s];
        const fps = base.fps * (VISION_MODELS.yolo26n.gflops[s] / m.gflops[s]);
        rows.push({ group: 'vision', model: `${m.name} ${s} px`, text: t('est.fps', { x: fmt3(fps, lang) }), value: fps });
      }
    }
  } else notes.push(t('est.needDet'));

  const ref = (R.llm || []).filter((l) => l && !l.gpu && Number.isFinite(l.tg) && l.bytes).sort((a, b) => b.bytes - a.bytes)[0];
  if (ref) {
    const ramGB = R.device?.memoryGB || null;
    for (const m of LLM_FAMILY) {
      if (Math.abs(m.bytes - ref.bytes) / ref.bytes < 0.15) continue; // that is the one we tested
      const tg = ref.tg * (ref.bytes / m.bytes);
      const needGB = (m.bytes * 1.15) / 1e9 + 0.4;
      const tight = ramGB && ramGB < 8 && needGB > ramGB * 0.6;
      rows.push({ group: 'llm', model: m.name, text: t('est.tps', { x: fmt3(tg, lang) }) + (tight ? ` (${t('est.ram')})` : ''), value: tg, tight });
    }
  } else notes.push(t('est.needLlm'));
  return { rows, notes };
}

// A short line for the LCD and the copied summary.
export function headline(items, t) {
  if (!items.length) return t('v.headline.none');
  const good = items.filter((i) => i.status === 'good').length;
  return `${t('v.good')} ${good}/${items.length}`;
}
