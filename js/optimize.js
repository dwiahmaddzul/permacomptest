// /optimize: measure the FP32 and int8 versions of YOLO26n and EfficientAT mn04
// on this device, suggest one per model, and save the choice for the live
// camera and the listening station. The main benchmark keeps FP32, so results
// stay comparable between devices.
import { $, el, fmt, fmtBytes, fmtMs, errText, isCached, fetchCached, yieldUI, quantile, holdWakeLock } from './util.js';
import { initLang, setLang, getLang, t, applyStatic } from './i18n.js';
import { VISION_MODELS, ORT_WASM_WIRE, loadOrt, loadImage, letterbox, decodeDetections, iou } from './vision.js';
import { AUDIO_MODELS, AUDIO_SR, synthBirdSong, audioLabels } from './audio.js';
import { VARIANTS, chosenModel, isInt8 } from './variants.js';
import { loadProfile, saveProfile, defaultThreads } from './profile.js';
import { VERSION } from './version.js';

const TEST_IMAGE = 'assets/bus.jpg';
const KINDS = ['det', 'sound'];
const NAMES = { det: 'YOLO26n', sound: 'EfficientAT mn04' };
const SOUND_WINDOW_S = 5; // the listening station tags 5 s windows
const ICON = { good: '✓', warn: '!', none: '○' };

const state = { profile: loadProfile(), res: {}, pick: {}, include: { det: true, sound: true }, cached: {}, running: false, abort: null };
const ui = {};
const L = () => getLang();
const specOf = (id) => VISION_MODELS[id] || AUDIO_MODELS[id];
const int8Of = (kind) => VARIANTS[kind].ids.find(isInt8);
const vName = (kind, id) => `${NAMES[kind]} ${isInt8(id) ? 'int8' : 'FP32'}`;
const median = (xs) => quantile(xs, 0.5);
const mean = (xs) => xs.reduce((a, b) => a + b, 0) / (xs.length || 1);
const round = (x, d = 1) => (Number.isFinite(x) ? Math.round(x * 10 ** d) / 10 ** d : null);
const aborted = () => new DOMException('aborted', 'AbortError');

// ------------------------------------------------------------------ threads
// The same rule as the live features: the Setel profile if there is one, else
// the default guess, and one thread when the page is not cross-origin isolated.
function threads() {
  if (!window.crossOriginIsolated) return { k: 1, src: 'one' };
  const k = state.profile?.threads?.ort;
  return k ? { k, src: 'setel' } : { k: defaultThreads(), src: 'default' };
}

// ------------------------------------------------------------------ LCD
function lcdStatus(text) { ui.lcdStatus.textContent = text; }
function lcdMeter(frac) {
  if (frac == null) { ui.lcdMeter.hidden = true; return; }
  ui.lcdMeter.hidden = false;
  ui.lcdFill.style.width = `${Math.round(Math.max(0, Math.min(1, frac)) * 100)}%`;
}

async function refreshCached() {
  for (const kind of KINDS) for (const id of VARIANTS[kind].ids) state.cached[id] = await isCached(specOf(id).file);
  state.cached.ort = await isCached('vendor/ort/ort-wasm-simd-threaded.wasm');
}

function needBytes() {
  let b = 0;
  for (const kind of KINDS) {
    if (!state.include[kind]) continue;
    for (const id of VARIANTS[kind].ids) if (!state.cached[id]) b += specOf(id).wire;
  }
  if (b && !state.cached.ort) b += ORT_WASM_WIRE;
  return b;
}

const precisionLabel = (id) => (isInt8(id) ? 'int8' : 'FP32');

function lcdRows() {
  const th = threads();
  const n = navigator.hardwareConcurrency;
  const ram = navigator.deviceMemory;
  const need = needBytes();
  const rows = [
    [t('opt.lcd.device'), n ? (ram ? t('opt.lcd.coresRam', { n, ram: fmt(ram, L()) }) : t('opt.lcd.cores', { n })) : '?'],
    [t('opt.lcd.threads'), t(`opt.threads.${th.src}`, { k: th.k })],
    [t('opt.lcd.need'), !KINDS.some((k) => state.include[k]) ? t('opt.need.zero') : need ? t('opt.need', { size: fmtBytes(need, L()) }) : t('opt.need.none')],
    [t('opt.lcd.using'), t('opt.using', { det: precisionLabel(chosenModel('det', state.profile)), sound: precisionLabel(chosenModel('sound', state.profile)) })],
  ];
  for (const kind of KINDS) {
    const r = state.res[kind];
    if (!r?.ok) continue;
    rows.push([NAMES[kind], VARIANTS[kind].ids.map((id) => `${precisionLabel(id)} ${fmtMs(r.v[id].ms, L())}`).join(', ')]);
  }
  ui.lcdRows.replaceChildren(...rows.flatMap(([k, v]) => [el('dt', { text: k }), el('dd', { text: v })]));
}

// ------------------------------------------------------------------ notices
function notice(key, kind = 'info', vars = null) {
  let p = document.getElementById(`n-${key}`);
  if (!p) { p = el('p', { id: `n-${key}`, class: `notice ${kind}` }); ui.notices.append(p); }
  p.dataset.key = key;
  p.dataset.vars = vars ? JSON.stringify(vars) : '';
  p.textContent = t(key, vars || undefined);
}
function retranslateNotices() {
  for (const p of ui.notices.querySelectorAll('.notice')) p.textContent = t(p.dataset.key, p.dataset.vars ? JSON.parse(p.dataset.vars) : undefined);
}

// ------------------------------------------------------------------ test inputs
// Four views of the bundled bus photo: enough to see whether int8 finds the
// same objects as FP32 on this device. Accuracy on labelled data comes from
// the server measurement (models/variants.json).
function canvasOf(w, h) {
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  return c;
}
function detFrames(img) {
  const w = img.width, h = img.height;
  const orig = canvasOf(w, h);
  orig.getContext('2d').drawImage(img, 0, 0);
  const mirror = canvasOf(w, h);
  const gm = mirror.getContext('2d');
  gm.translate(w, 0); gm.scale(-1, 1); gm.drawImage(img, 0, 0);
  const zw = Math.round(w * 0.6), zh = Math.round(h * 0.6);
  const zoom = canvasOf(zw, zh);
  zoom.getContext('2d').drawImage(img, Math.round((w - zw) / 2), Math.round((h - zh) / 2), zw, zh, 0, 0, zw, zh);
  const dark = canvasOf(w, h);
  const gd = dark.getContext('2d', { willReadFrequently: true });
  gd.drawImage(img, 0, 0);
  const px = gd.getImageData(0, 0, w, h);
  for (let i = 0; i < px.data.length; i += 4) { px.data[i] *= 0.55; px.data[i + 1] *= 0.55; px.data[i + 2] *= 0.55; }
  gd.putImageData(px, 0, 0);
  return [['orig', orig], ['mirror', mirror], ['zoom', zoom], ['dark', dark]].map(([key, c]) => ({ key, img: c, w: c.width, h: c.height }));
}

// Synthetic sounds, made on the page: the station's 5 s windows of the bird
// chorus used by the main test, the whole clip, a rain-like hiss and an engine hum.
function soundInputs() {
  const bird = synthBirdSong(10);
  const cut = (a, b) => bird.slice(Math.round(a * AUDIO_SR), Math.round(b * AUDIO_SR));
  const n = SOUND_WINDOW_S * AUDIO_SR;
  let seed = 11;
  const rnd = () => (seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296;
  const noise = new Float32Array(n);
  let lp = 0;
  for (let i = 0; i < n; i++) { lp = 0.7 * lp + 0.3 * (rnd() * 2 - 1); noise[i] = 0.25 * lp; }
  const hum = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const s = i / AUDIO_SR;
    const am = 0.75 + 0.25 * Math.sin(2 * Math.PI * 7 * s);
    let v = 0;
    for (let k = 1; k <= 6; k++) v += Math.sin(2 * Math.PI * 92 * k * s) / k;
    hum[i] = 0.12 * am * v + 0.01 * (rnd() * 2 - 1);
  }
  return [
    { key: 'bird1', x: cut(0, 5) }, { key: 'bird2', x: cut(2.5, 7.5) }, { key: 'bird3', x: cut(5, 10) },
    { key: 'birdAll', x: bird }, { key: 'noise', x: noise }, { key: 'hum', x: hum },
  ];
}

// F1 of the int8 boxes against the FP32 boxes: same class and IoU of at least 0.5.
function detF1(ref, other) {
  if (!ref.length && !other.length) return 1;
  if (!ref.length || !other.length) return 0;
  const used = new Set();
  let m = 0;
  for (const a of [...ref].sort((x, y) => y.score - x.score)) {
    let best = -1, bi = -1;
    other.forEach((b, j) => {
      if (used.has(j) || b.cls !== a.cls) return;
      const v = iou(a, b);
      if (v > best) { best = v; bi = j; }
    });
    if (bi >= 0 && best >= 0.5) { used.add(bi); m++; }
  }
  return (2 * m) / (ref.length + other.length);
}

const topK = (p, k = 5) => [...p.keys()].sort((a, b) => p[b] - p[a]).slice(0, k);

// ------------------------------------------------------------------ measuring
async function openSession(ort, kind, id, { out, sessions, signal, prog }) {
  const spec = specOf(id);
  lcdStatus(t('opt.step.download', { name: vName(kind, id) }));
  const { buffer, cached } = await fetchCached(spec.file, { signal, onProgress: (got, total) => prog(total ? got / total : 0) });
  if (signal.aborted) throw aborted();
  lcdStatus(t('opt.step.load', { name: vName(kind, id) }));
  const t0 = performance.now();
  sessions[id] = await ort.InferenceSession.create(new Uint8Array(buffer), { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
  out.v[id] = { loadMs: performance.now() - t0, cached };
  prog(1);
}

// Time both versions on the same input: blocks of three runs per version, the
// order flipping every round, so heat and background load hit both alike.
// Each round's block medians are kept too: a real speed-up wins most rounds.
async function timePair(run, ids, { name, signal, prog, budgetMs = 9000, minRounds = 2, maxRounds = 6, block = 3 }) {
  const lat = Object.fromEntries(ids.map((id) => [id, []]));
  const rounds = [];
  const t0 = performance.now();
  for (let r = 0; r < maxRounds; r++) {
    lcdStatus(t('opt.step.time', { name, r: r + 1 }));
    const med = {};
    for (const id of r % 2 ? [...ids].reverse() : ids) {
      const blk = [];
      for (let b = 0; b < block; b++) {
        if (signal.aborted) throw aborted();
        const t1 = performance.now();
        await run(id);
        blk.push(performance.now() - t1);
        await yieldUI();
      }
      lat[id].push(...blk);
      med[id] = median(blk);
    }
    rounds.push(med);
    const used = performance.now() - t0;
    prog(Math.min(1, Math.max((r + 1) / maxRounds, used / budgetMs)));
    if (r + 1 >= minRounds && used >= budgetMs) break;
  }
  return { stats: Object.fromEntries(ids.map((id) => [id, { ms: median(lat[id]), runs: lat[id].length }])), rounds };
}

async function warm(run, ids, signal) {
  for (const id of ids) {
    for (let w = 0; w < 2; w++) {
      if (signal.aborted) throw aborted();
      await run(id);
    }
  }
}

async function measureDet(ort, { k, signal, prog }) {
  const { base, ids } = VARIANTS.det;
  const int8 = int8Of('det');
  const size = state.profile?.det?.track || 320;
  const out = { ok: true, kind: 'det', at: Date.now(), size, threads: k, v: {} };
  const sessions = {};
  try {
    for (const [i, id] of ids.entries()) await openSession(ort, 'det', id, { out, sessions, signal, prog: (f) => prog((0.35 * (i + f)) / ids.length) });
    const frames = detFrames(await loadImage(TEST_IMAGE));
    const tensor = (lb) => new ort.Tensor('float32', lb.chw, [1, 3, size, size]);
    const lb0 = letterbox(frames[0].img, size);
    const feeds = Object.fromEntries(ids.map((id) => [id, { [sessions[id].inputNames[0]]: tensor(lb0) }]));
    const run = (id) => sessions[id].run(feeds[id]);
    lcdStatus(t('opt.step.warm', { name: NAMES.det }));
    await warm(run, ids, signal);
    prog(0.42);
    const tm = await timePair(run, ids, { name: NAMES.det, signal, prog: (f) => prog(0.42 + 0.45 * f) });
    for (const id of ids) Object.assign(out.v[id], tm.stats[id]);
    out.rounds = tm.rounds.length;
    out.wins = tm.rounds.filter((m) => m[int8] < m[base]).length;
    lcdStatus(t('opt.step.agree'));
    out.rows = [];
    for (const f of frames) {
      if (signal.aborted) throw aborted();
      const lb = letterbox(f.img, size);
      const dets = {};
      for (const id of ids) {
        const o = await sessions[id].run({ [sessions[id].inputNames[0]]: tensor(lb) });
        const y = o[sessions[id].outputNames[0]];
        dets[id] = decodeDetections(y.data, y.dims, lb, f.w, f.h);
      }
      out.rows.push({ input: f.key, a: dets[base].length, b: dets[int8].length, f1: round(detF1(dets[base], dets[int8]), 3) });
      await yieldUI();
    }
    out.agree = { f1: round(mean(out.rows.map((r) => r.f1)), 3) };
    out.speedup = out.v[base].ms / out.v[int8].ms;
    prog(1);
    return out;
  } finally {
    for (const s of Object.values(sessions)) { try { await s.release(); } catch { /* old runtime */ } }
  }
}

async function measureSound(ort, { k, signal, prog }) {
  const { base, ids } = VARIANTS.sound;
  const int8 = int8Of('sound');
  const out = { ok: true, kind: 'sound', at: Date.now(), window: SOUND_WINDOW_S, threads: k, v: {} };
  const sessions = {};
  try {
    for (const [i, id] of ids.entries()) await openSession(ort, 'sound', id, { out, sessions, signal, prog: (f) => prog((0.35 * (i + f)) / ids.length) });
    const labels = await audioLabels();
    const inputs = soundInputs();
    const tensor = (x) => new ort.Tensor('float32', x, [1, x.length]);
    const feeds = Object.fromEntries(ids.map((id) => [id, { [sessions[id].inputNames[0]]: tensor(inputs[0].x) }]));
    const run = (id) => sessions[id].run(feeds[id]);
    lcdStatus(t('opt.step.warm', { name: NAMES.sound }));
    await warm(run, ids, signal);
    prog(0.42);
    const tm = await timePair(run, ids, { name: NAMES.sound, signal, prog: (f) => prog(0.42 + 0.45 * f) });
    for (const id of ids) Object.assign(out.v[id], tm.stats[id]);
    out.rounds = tm.rounds.length;
    out.wins = tm.rounds.filter((m) => m[int8] < m[base]).length;
    lcdStatus(t('opt.step.agree'));
    out.rows = [];
    for (const inp of inputs) {
      if (signal.aborted) throw aborted();
      const top = {};
      for (const id of ids) {
        const o = await sessions[id].run({ [sessions[id].inputNames[0]]: tensor(inp.x) });
        top[id] = topK(o[sessions[id].outputNames[0]].data);
      }
      const shared = top[base].filter((c) => top[int8].includes(c)).length;
      out.rows.push({ input: inp.key, a: labels[top[base][0]] || String(top[base][0]), b: labels[top[int8][0]] || String(top[int8][0]), same: top[base][0] === top[int8][0], top5: shared / 5 });
      await yieldUI();
    }
    out.agree = { top1: round(mean(out.rows.map((r) => (r.same ? 1 : 0))), 3), top5: round(mean(out.rows.map((r) => r.top5)), 3), n: out.rows.length };
    out.speedup = out.v[base].ms / out.v[int8].ms;
    prog(1);
    return out;
  } finally {
    for (const s of Object.values(sessions)) { try { await s.release(); } catch { /* old runtime */ } }
  }
}

// ------------------------------------------------------------------ suggestion
// int8 when it is clearly and consistently faster here (at least 10 % on the
// median, and in two rounds out of three) and still agrees with FP32; on a
// phone with 2 GB of RAM or less, also when it is about as fast.
function decide(kind, r) {
  if (!r?.ok) return null;
  const { base } = VARIANTS[kind];
  const int8 = int8Of(kind);
  const sp = r.speedup;
  const agreeOk = kind === 'det' ? r.agree.f1 >= 0.8 : r.agree.top1 >= 0.8 && r.agree.top5 >= 0.6;
  const steady = !r.rounds || r.wins / r.rounds >= 2 / 3;
  const ram = navigator.deviceMemory;
  if (!agreeOk) return { pick: base, why: 'drift', status: 'warn' };
  if (sp >= 1.1 && steady) return { pick: int8, why: 'faster', status: 'good' };
  if (sp >= 1.1) return { pick: base, why: 'mixed', status: 'none' };
  if (sp >= 0.95 && ram && ram <= 2) return { pick: int8, why: 'memory', status: 'good' };
  if (sp >= 0.95) return { pick: base, why: 'same', status: 'none' };
  return { pick: base, why: 'slower', status: 'none' };
}

function agreeText(kind, r) {
  return kind === 'det'
    ? t('opt.agree.det', { p: Math.round(r.agree.f1 * 100) })
    : t('opt.agree.sound', { a: Math.round(r.agree.top1 * r.agree.n), n: r.agree.n });
}

function whyText(kind, r, d) {
  const ratio = specOf(VARIANTS[kind].base).bytes / specOf(int8Of(kind)).bytes;
  const sp = r.speedup;
  return t(`opt.why.${d.why}`, {
    x: fixed(d.why === 'slower' ? 1 / sp : sp, 2), r: fixed(ratio, 1), ram: fmt(navigator.deviceMemory || 0, L()), agree: agreeText(kind, r),
    w: r.wins, n: r.rounds,
  });
}

function speedText(sp) {
  if (sp >= 1.05) return t('opt.faster', { x: fixed(sp, 2) });
  if (sp <= 0.95) return t('opt.slower', { x: fixed(1 / sp, 2) });
  return t('opt.same');
}

// ------------------------------------------------------------------ cards
const fixed = (x, d) => (Number.isFinite(x) ? new Intl.NumberFormat(L() === 'id' ? 'id-ID' : 'en-US', { minimumFractionDigits: d, maximumFractionDigits: d }).format(x) : '–');

// What the server measured when the int8 files were made (held-out data).
function serverText(kind, id, size) {
  const dl = fmtBytes(specOf(id).wire, L());
  const off = VARIANTS[kind].offline[int8Of(kind)];
  if (kind === 'det') {
    const s = Math.abs(size - 320) <= Math.abs(size - 640) ? 320 : 640;
    return t('opt.meta.det', { size: dl, map: fixed(off[s].map[isInt8(id) ? 1 : 0], 3), s });
  }
  return isInt8(id) ? t('opt.meta.sound.int8', { size: dl, p: Math.round(off.top1 * 100) }) : t('opt.meta.sound.fp32', { size: dl });
}

// One line per version: name, time on this device with a bar (the slower
// version fills the track), then sizes and accuracy in words.
function versions(kind, r, size) {
  const ids = VARIANTS[kind].ids;
  const ok = !!r?.ok;
  const maxMs = ok ? Math.max(...ids.map((id) => r.v[id].ms)) : 1;
  return el('ul', { class: 'opt-vers' }, ids.map((id) => {
    const ms = ok ? r.v[id].ms : null;
    const time = !ok ? t('opt.notYet') : isInt8(id) ? `${fmtMs(ms, L())}, ${speedText(r.speedup)}` : fmtMs(ms, L());
    const meta = serverText(kind, id, size) + (ok && isInt8(id) ? ` ${t('opt.meta.here', { agree: agreeText(kind, r) })}` : '');
    return el('li', { class: 'opt-ver' },
      el('div', { class: 'opt-ver-head' },
        el('strong', { text: isInt8(id) ? t('opt.int8') : t('opt.fp32') }),
        el('span', { class: ok ? 'opt-ver-time' : 'opt-ver-time opt-muted', text: time })),
      el('div', { class: 'opt-track', 'aria-hidden': 'true' },
        ok ? el('span', { class: 'opt-bar', style: { '--w': `${Math.max(2, Math.round((ms / maxMs) * 1000) / 10)}%` } }) : null),
      el('p', { class: 'opt-ver-meta', text: meta }));
  }));
}

function suggestion(kind, r) {
  const d = decide(kind, r);
  const status = d ? d.status : r && !r.ok ? 'warn' : 'none';
  const head = d ? t(isInt8(d.pick) ? 'opt.pick.int8' : 'opt.pick.fp32') : r && !r.ok ? t('opt.pick.failed') : t('opt.pick.none');
  const text = d ? whyText(kind, r, d) : r && !r.ok ? r.error : t('opt.why.none');
  return el('ul', { class: 'verdict-list opt-verdict' },
    el('li', { class: `v v-${status}` },
      el('span', { class: 'v-icon', 'aria-hidden': 'true', text: ICON[status] }),
      el('span', { class: 'v-body' },
        el('span', { class: 'v-head' }, el('strong', { text: head })),
        el('span', { class: 'v-text', text }))));
}

function card(kind) {
  const r = state.res[kind];
  const { base, ids } = VARIANTS[kind];
  const d = decide(kind, r);
  const size = r?.size || state.profile?.det?.track || 320;
  const current = state.pick[kind] ?? chosenModel(kind, state.profile);

  const include = el('input', { type: 'checkbox', checked: state.include[kind], disabled: state.running });
  include.addEventListener('change', () => { state.include[kind] = include.checked; lcdRows(); refreshButtons(); });

  const choice = el('fieldset', { class: 'opt-choice' },
    el('legend', { text: t('opt.choice') }),
    ids.map((id) => {
      const input = el('input', { type: 'radio', name: `pick-${kind}`, value: id, checked: id === current });
      input.addEventListener('change', () => { if (input.checked) state.pick[kind] = id; });
      return el('label', { class: 'check' }, input,
        el('span', { text: isInt8(id) ? t('opt.int8') : t('opt.fp32') }),
        d && d.pick === id ? el('span', { class: 'opt-sugg', text: t('opt.recommended') }) : null);
    }));

  let detail = null;
  if (r?.ok) {
    const lg = L();
    const dh = kind === 'det'
      ? [t('opt.d.input'), t('opt.d.boxesFp32'), t('opt.d.boxesInt8'), t('opt.d.match')]
      : [t('opt.d.input'), t('opt.d.topFp32'), t('opt.d.topInt8')];
    const drows = r.rows.map((x) => (kind === 'det'
      ? [t(`opt.in.${x.input}`), String(x.a), String(x.b), `${Math.round(x.f1 * 100)}%`]
      : [t(`opt.in.${x.input}`), x.a, x.b]));
    detail = el('details', { class: 'opt-detail' },
      el('summary', { text: t('opt.detail') }),
      el('p', { class: 'hint', text: [t('opt.detail.load', { a: fmtMs(r.v[base].loadMs, lg), b: fmtMs(r.v[int8Of(kind)].loadMs, lg), n: r.v[base].runs, k: r.threads }),
        r.rounds ? t('opt.detail.wins', { w: r.wins, n: r.rounds }) : ''].join(' ').trim() }),
      el('div', { class: 'tbl-wrap' },
        el('table', {},
          el('thead', {}, el('tr', {}, dh.map((h, i) => el('th', { scope: 'col', class: kind === 'det' && i ? 'num' : '', text: h })))),
          el('tbody', {}, drows.map((cells) => el('tr', {}, cells.map((c, i) => (i === 0 ? el('th', { scope: 'row', text: c }) : el('td', { class: kind === 'det' ? 'num' : '', text: c })))))))));
  }

  return el('section', { class: 'res opt-card', 'aria-labelledby': `opt-${kind}-h`, 'data-kind': kind },
    el('div', { class: 'opt-card-head' },
      el('h3', { id: `opt-${kind}-h`, text: t(`opt.${kind}.h`) }),
      el('label', { class: 'check opt-include' }, include, el('span', { text: t('opt.include') }))),
    el('p', { class: 'hint', text: t(`opt.${kind}.use`, { s: size }) }),
    versions(kind, r, size), suggestion(kind, r), choice, detail);
}

function renderCards() {
  ui.cards.replaceChildren(...KINDS.map(card));
}

function refreshButtons() {
  ui.runBtn.disabled = state.running || !KINDS.some((k) => state.include[k]);
  ui.jsonBtn.hidden = !KINDS.some((k) => state.res[k]?.ok);
  ui.resetBtn.hidden = !state.profile?.models;
}

// ------------------------------------------------------------------ run
async function measure() {
  if (state.running) return;
  const kinds = KINDS.filter((k) => state.include[k]);
  if (!kinds.length) return;
  const ac = new AbortController();
  state.running = true;
  state.abort = ac;
  ui.runBtn.hidden = true;
  ui.stopBtn.hidden = false;
  renderCards();
  refreshButtons();
  const lock = await holdWakeLock();
  const th = threads();
  let stopped = false;
  try {
    lcdMeter(0);
    const ort = await loadOrt(th.k);
    for (const [i, kind] of kinds.entries()) {
      const prog = (f) => lcdMeter((i + Math.max(0, Math.min(1, f))) / kinds.length);
      try {
        state.res[kind] = await (kind === 'det' ? measureDet : measureSound)(ort, { k: th.k, signal: ac.signal, prog });
        state.pick[kind] = decide(kind, state.res[kind]).pick;
      } catch (e) {
        if (e?.name === 'AbortError') throw e;
        state.res[kind] = { ok: false, error: errText(e) };
      }
      await refreshCached();
      renderCards();
      lcdRows();
    }
    lcdStatus(t('opt.done'));
  } catch (e) {
    stopped = e?.name === 'AbortError';
    lcdStatus(stopped ? t('opt.stopped') : t('opt.failed', { name: 'ONNX Runtime', msg: errText(e) }));
  } finally {
    try { await lock?.release(); } catch { /* already released */ }
    state.running = false;
    state.abort = null;
    lcdMeter(null);
    ui.stopBtn.hidden = true;
    ui.runBtn.hidden = false;
    ui.runBtn.textContent = t(KINDS.some((k) => state.res[k]?.ok) ? 'opt.again' : 'opt.run');
    renderCards();
    lcdRows();
    refreshButtons();
  }
}

// ------------------------------------------------------------------ apply
const keepResult = (r) => (r?.ok ? { ...r } : undefined);

function apply() {
  const models = Object.fromEntries(KINDS.map((k) => [k, state.pick[k] ?? chosenModel(k, state.profile)]));
  const prev = state.profile?.optimize || {};
  const optimize = { det: keepResult(state.res.det) || prev.det, sound: keepResult(state.res.sound) || prev.sound };
  state.profile = saveProfile({ models, optimize }, { base: state.profile });
  ui.applyStatus.textContent = t('opt.applied', { det: vName('det', models.det), sound: vName('sound', models.sound) });
  lcdRows();
  refreshButtons();
}

function reset() {
  state.profile = saveProfile({}, { drop: 'optimize', base: state.profile });
  for (const k of KINDS) state.pick[k] = VARIANTS[k].base;
  ui.applyStatus.textContent = t('opt.resetDone');
  renderCards();
  lcdRows();
  refreshButtons();
}

// The numbers behind the suggestion, for other programs and for a report.
function resultFile() {
  const th = threads();
  const pack = (kind) => {
    const r = state.res[kind];
    if (!r?.ok) return null;
    const d = decide(kind, r);
    return {
      input: kind === 'det' ? { image: TEST_IMAGE, size_px: r.size, views: r.rows.length } : { synthetic: true, window_s: r.window, sample_rate: AUDIO_SR },
      versions: Object.fromEntries(VARIANTS[kind].ids.map((id) => [id, {
        file: specOf(id).file, bytes: specOf(id).bytes, load_ms: round(r.v[id].loadMs), median_ms: round(r.v[id].ms), runs: r.v[id].runs,
      }])),
      int8_speedup: round(r.speedup, 3),
      int8_faster_rounds: r.rounds ? `${r.wins}/${r.rounds}` : null,
      agreement: { ...r.agree, per_input: r.rows },
      suggested: d.pick,
      reason: d.why,
      offline: VARIANTS[kind].offline[int8Of(kind)],
      measured: new Date(r.at).toISOString(),
    };
  };
  return {
    schema: 'permacomptest-optimize/1',
    app: VERSION,
    created: new Date().toISOString(),
    device: { cores: navigator.hardwareConcurrency || null, memoryGB: navigator.deviceMemory ?? null, crossOriginIsolated: !!window.crossOriginIsolated },
    threads: th.k,
    threads_from: th.src,
    in_use: Object.fromEntries(KINDS.map((k) => [k === 'det' ? 'detection' : 'sound', chosenModel(k, state.profile)])),
    detection: pack('det'),
    sound: pack('sound'),
  };
}

function downloadResults() {
  const file = resultFile();
  const blob = new Blob([JSON.stringify(file, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `permacomptest-optimize-${file.created.slice(0, 16).replace(/[:T]/g, '-')}.json`;
  document.body.append(a);
  a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
}

// ------------------------------------------------------------------ start
function applyLang() {
  applyStatic();
  document.title = t('opt.meta.title');
  ui.langBtn.textContent = t('lang.switch');
  if (!state.running) {
    lcdStatus(t(KINDS.some((k) => state.res[k]?.ok) ? 'opt.done' : 'opt.ready'));
    ui.runBtn.textContent = t(KINDS.some((k) => state.res[k]?.ok) ? 'opt.again' : 'opt.run');
  }
  retranslateNotices();
  ui.applyStatus.textContent = '';
  renderCards();
  lcdRows();
}

async function init() {
  initLang();
  for (const id of ['lcdStatus', 'lcdRows', 'lcdMeter', 'lcdFill', 'runBtn', 'stopBtn', 'notices', 'langBtn', 'applyBtn', 'jsonBtn', 'resetBtn', 'applyStatus']) ui[id] = document.getElementById(id);
  ui.cards = $('#optCards');
  // <base href="../"> would send "#..." links to the main page.
  for (const a of document.querySelectorAll('a[href^="#"]')) a.setAttribute('href', location.pathname + a.getAttribute('href'));
  applyStatic();
  document.title = t('opt.meta.title');
  lcdStatus(t('opt.reading'));

  // Earlier measurements on this device, saved with the choice.
  for (const k of KINDS) if (state.profile?.optimize?.[k]?.ok) state.res[k] = state.profile.optimize[k];

  ui.langBtn.addEventListener('click', () => { setLang(L() === 'id' ? 'en' : 'id'); applyLang(); });
  ui.runBtn.addEventListener('click', measure);
  ui.stopBtn.addEventListener('click', () => state.abort?.abort());
  ui.applyBtn.addEventListener('click', apply);
  ui.resetBtn.addEventListener('click', reset);
  ui.jsonBtn.addEventListener('click', downloadResults);

  // coi.js reloads a first visit once; only warn when isolation is still missing after that.
  if (!window.crossOriginIsolated && navigator.serviceWorker?.controller) notice('opt.noCoi', 'warn');

  await refreshCached();
  renderCards();
  lcdRows();
  lcdStatus(t(KINDS.some((k) => state.res[k]?.ok) ? 'opt.done' : 'opt.ready'));
  if (KINDS.some((k) => state.res[k]?.ok)) ui.runBtn.textContent = t('opt.again');
  refreshButtons();
  document.documentElement.classList.add('ready');
  window.permacomptestOptimize = { state, measure, apply, reset, resultFile };
}

init();
