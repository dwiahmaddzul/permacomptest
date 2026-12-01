// PermaCompTest: page controller.
import { $, el, fmt, fmt3, fmtBytes, fmtMs, errText, holdWakeLock, isCached, yieldUI } from './util.js';
import { initLang, setLang, getLang, t, applyStatic } from './i18n.js';
import { probeDevice, deviceName, gpuName } from './probe.js';
import { runCpu, runSustained, probeWasmMemory, stopAllCpu, threadCount } from './cpu.js';
import { VISION_MODELS, ORT_WASM_BYTES, runVisionModel, loadImage, drawDetections } from './vision.js';
import { LLM_MODELS, WLLAMA_WASM_BYTES, WLLAMA_COMPAT_BYTES, runLlm, stopLlm, cachedModels, clearCachedModels, defaultThreads, customModel } from './llm.js';
import { verdicts, estimates } from './verdict.js';
import { buildReport, downloadJson, summaryText, encodeShare, decodeShare, copyText, fmtDate } from './report.js';
import { lineChart, barChart } from './chart.js';

const VERSION = '1.0.0';
const TEST_IMAGE = 'assets/bus.jpg';

const state = {
  device: null,
  R: null, // results of the current or last run
  shared: null, // a report opened from a #r= link
  running: false,
  stop: false,
  abort: null,
  image: null,
  cached: { ort: false, vision: {}, llm: {} },
  live: null, // live sustained series while running
};

const ui = {};
function grab() {
  for (const id of ['lcdStatus', 'lcdRows', 'lcdMeter', 'lcdFill', 'startBtn', 'stopBtn', 'notices', 'resBody', 'sharedBanner',
    'share', 'label', 'btnJson', 'btnCopy', 'btnLink', 'shareMsg', 'storageUse', 'btnClear', 'langBtn']) ui[id] = document.getElementById(id);
  ui.t = {
    cpu: $('#t-cpu'), sustain: $('#t-sustain'), cls: $('#t-cls'), det: $('#t-det'), llm: $('#t-llm'),
  };
  ui.o = {
    susSec: $('#o-sus-sec'), det11: $('#o-det-11'), llmModel: $('#o-llm-model'), llmGpu: $('#o-llm-gpu'), llmUrl: $('#o-llm-url'), quick: $('#o-quick'),
  };
}

const lang = () => getLang();
const varName = (v) => t(`var.${v}`);

// ------------------------------------------------------------------ LCD
function lcdStatus(text) { ui.lcdStatus.textContent = text; }

function lcdRows(rows) {
  ui.lcdRows.replaceChildren(...rows.flatMap(([k, v]) => [el('dt', { text: k }), el('dd', { text: v })]));
}

function setProgress(frac) {
  if (frac == null) { ui.lcdMeter.hidden = true; return; }
  ui.lcdMeter.hidden = false;
  ui.lcdFill.style.width = `${Math.round(Math.max(0, Math.min(1, frac)) * 100)}%`;
}

function featureList(w) {
  if (!w) return t('lcd.unknown');
  const f = [];
  if (w.simd) f.push(t('feat.simd'));
  if (w.relaxedSimd) f.push(t('feat.relaxed'));
  if (w.threads) f.push(t('feat.threads'));
  return f.length ? f.join(', ') : t('feat.none');
}

function lcdDevice() {
  const d = state.device;
  if (!d) return;
  const ram = d.memoryGB ? (d.memoryGB >= 8 ? t('lcd.ramMax') : t('lcd.ramGB', { n: fmt(d.memoryGB, lang()) })) : t('lcd.unknown');
  const gpu = gpuName(d);
  lcdRows([
    [t('lcd.device'), deviceName(d, t('lcd.unknown'))],
    [t('lcd.cpu'), d.cores ? `${t('lcd.cores', { n: d.cores })}, ${d.coi ? t('lcd.threads', { n: threadCount() }) : t('lcd.oneThread')}` : t('lcd.unknown')],
    [t('lcd.ram'), ram],
    [t('lcd.wasm'), featureList(d.wasm)],
    [t('lcd.gpu'), [gpu, d.gpu?.available ? t('lcd.webgpu') : t('lcd.noGpu')].filter(Boolean).join(', ')],
    [t('lcd.browser'), d.browser || t('lcd.unknown')],
  ]);
}

const ICON = { good: '✓', warn: '!', bad: '✕' };

function lcdVerdict(R) {
  const items = verdicts(R, t, lang()).filter((i) => i.key !== 'cpu');
  const rows = [];
  if (R.cpu) rows.push([`${ICON.good} f32`, `${fmt3(R.cpu.mt.gemm.total, lang())} GFLOPS`]);
  for (const i of items) {
    let v = '';
    if (i.key === 'det') v = `${fmt3(i.value, lang())} FPS (320)`;
    else if (i.key === 'cls') v = fmtMs(i.value, lang());
    else if (i.key.startsWith('llm')) v = `${fmt3(i.value, lang())} ${t('unit.tps')}`;
    else if (i.key === 'sus') v = `${Math.round(i.value * 100)}%`;
    const name = i.key === 'det' ? 'YOLO26n' : i.key === 'cls' ? 'YOLO26n-cls' : i.key === 'sus' ? t('v.sus') : (i.title.replace(/^[^ ]+ [^ ]+ /, ''));
    rows.push([`${ICON[i.status]} ${name}`, v]);
  }
  if (rows.length) lcdRows(rows.slice(0, 7));
}

// ------------------------------------------------------------------ notices
function notice(key, vars, kind = 'info') {
  const id = `n-${key}`;
  let p = document.getElementById(id);
  if (!p) {
    p = el('p', { id, class: `notice ${kind}` });
    ui.notices.append(p);
  }
  p.dataset.key = key;
  p.dataset.vars = vars ? JSON.stringify(vars) : '';
  p.textContent = t(key, vars);
}
function clearNotice(key) { document.getElementById(`n-${key}`)?.remove(); }
function refreshNotices() {
  for (const p of ui.notices.querySelectorAll('.notice')) p.textContent = t(p.dataset.key, p.dataset.vars ? JSON.parse(p.dataset.vars) : undefined);
}

// ------------------------------------------------------------------ picker
function selectedLlmModel() {
  const url = ui.o.llmUrl.value.trim();
  if (url && /^(https:\/\/|http:\/\/(localhost|127\.0\.0\.1)[:/]).+\.gguf(\?.*)?$/i.test(url)) return customModel(url);
  return LLM_MODELS.find((m) => m.id === ui.o.llmModel.value) || LLM_MODELS[0];
}

function buildModelSelect() {
  const keep = ui.o.llmModel.value || LLM_MODELS[0].id;
  ui.o.llmModel.replaceChildren(...LLM_MODELS.map((m) => {
    const saved = state.cached.llm[m.id] ? `, ${t('size.cached')}` : '';
    return el('option', { value: m.id, text: `${m.name} ${m.quant} (${fmtBytes(m.bytes, lang())}${saved})` });
  }));
  ui.o.llmModel.value = keep;
}

function isSafariLike() {
  const d = state.device;
  return !!d && (!d.wasm?.relaxedSimd || !d.wasm?.jspi);
}

function updateMeta() {
  const L = lang();
  const quick = ui.o.quick.checked;
  const meta = (id, parts) => { $(`#m-${id}`).textContent = parts.filter(Boolean).join(', '); };
  meta('cpu', [t('size.none'), t('dur.sec', { n: quick ? 8 : 20 })]);
  meta('sustain', [t('size.none'), t('opt.seconds', { n: ui.o.susSec.value })]);
  const ortBytes = state.cached.ort ? 0 : ORT_WASM_BYTES;
  const vis = (ids) => {
    const need = ids.reduce((a, id) => a + (state.cached.vision[id] ? 0 : VISION_MODELS[id].bytes), 0);
    return need ? t('size.dl', { size: fmtBytes(need + ortBytes, L) }) : t('size.cached');
  };
  meta('cls', [vis(['yolo26n-cls']), t('dur.sec', { n: quick ? 5 : 12 })]);
  meta('det', [vis(ui.o.det11.checked ? ['yolo26n', 'yolo11n'] : ['yolo26n']), t('dur.sec', { n: (quick ? 10 : 30) * (ui.o.det11.checked ? 2 : 1) })]);
  const m = selectedLlmModel();
  const engine = state.cached.wllama ? 0 : (isSafariLike() ? WLLAMA_COMPAT_BYTES : WLLAMA_WASM_BYTES);
  const modelBytes = m.id !== 'custom' && state.cached.llm[m.id] ? 0 : (m.bytes || 0);
  meta('llm', [modelBytes || engine ? t('size.dl', { size: (m.bytes || m.id !== 'custom') ? fmtBytes(modelBytes + engine, L) : '?' }) : t('size.cached'), t('dur.depends')]);

  const d = state.device;
  const noSimd = d && !d.wasm?.simd;
  for (const k of ['cls', 'det', 'llm']) {
    ui.t[k].disabled = !!noSimd;
    if (noSimd) ui.t[k].checked = false;
  }
  const gpuOk = !!d?.gpu?.available;
  $('#o-llm-gpu-wrap').hidden = !gpuOk;
  if (!gpuOk) ui.o.llmGpu.checked = false;
  ui.startBtn.disabled = state.running || !d || !Object.values(ui.t).some((c) => c.checked && !c.disabled);
  if (d?.net?.saveData && (ui.t.llm.checked || ui.t.det.checked || ui.t.cls.checked)) {
    notice('warn.saveData', { size: fmtBytes((ui.t.llm.checked ? (m.bytes || 0) : 0) + ortBytes, L) }, 'warn');
  } else clearNotice('warn.saveData');
}

async function refreshCacheFlags() {
  state.cached.ort = await isCached('vendor/ort/ort-wasm-simd-threaded.wasm');
  state.cached.wllama = await isCached(isSafariLike() ? 'vendor/wllama-compat/wllama.wasm' : 'vendor/wllama/wllama.wasm');
  for (const id of Object.keys(VISION_MODELS)) state.cached.vision[id] = await isCached(VISION_MODELS[id].file);
  updateMeta();
}

async function refreshLlmCache() {
  state.cached.llm = await cachedModels();
  buildModelSelect();
  updateMeta();
}

// ------------------------------------------------------------------ run
function selection() {
  return {
    cpu: ui.t.cpu.checked,
    sustain: ui.t.sustain.checked,
    cls: ui.t.cls.checked && !ui.t.cls.disabled,
    det: ui.t.det.checked && !ui.t.det.disabled,
    llm: ui.t.llm.checked && !ui.t.llm.disabled,
    det11: ui.o.det11.checked,
    seconds: Number(ui.o.susSec.value) || 30,
    model: selectedLlmModel(),
    gpu: ui.o.llmGpu.checked && !!state.device?.gpu?.available,
    quick: ui.o.quick.checked,
  };
}

function lcdStep(text) { lcdStatus(text); }

async function ensureImage() {
  if (!state.image) state.image = await loadImage(TEST_IMAGE);
  return state.image;
}

function planSteps(sel, R) {
  const d = state.device;
  const steps = [];
  const quick = sel.quick;
  const thr = d.coi ? defaultThreads() : 1;

  if (sel.cpu) {
    steps.push({
      id: 'cpu', name: t('test.cpu'),
      run: async (progress) => {
        let k = 0;
        const expected = (1 + (d.wasm.simd ? 1 : 0) + (d.wasm.relaxedSimd ? 1 : 0)) * 2 + 5;
        R.cpu = await runCpu({
          features: d.wasm, quick,
          onStep: (key, v) => {
            lcdStep(t(`step.${key}`, { v: varName(v), n: threadCount() }));
            progress(k++ / expected);
          },
        });
        lcdStep(t('step.mem'));
        R.wasmMemMB = await probeWasmMemory();
      },
    });
  }
  if (sel.sustain) {
    steps.push({
      id: 'sustain', name: t('test.sustain'),
      run: async (progress) => {
        state.live = { seconds: sel.seconds, series: [] };
        renderResults();
        R.sustain = await runSustained({
          features: d.wasm, seconds: sel.seconds,
          onTick: ({ i, series }) => {
            lcdStep(t('step.sustain', { i: i + 1, n: sel.seconds }));
            progress((i + 1) / sel.seconds);
            state.live.series = series.slice();
            drawLiveSustain();
          },
        });
        state.live = null;
      },
    });
  }
  const visionStep = (id) => ({
    id, name: id,
    run: async (progress) => {
      const image = await ensureImage();
      const spec = VISION_MODELS[id];
      const runsPer = quick ? 4 : 10;
      R.vision[id] = await runVisionModel(id, {
        threads: thr, image, quick, signal: state.abort.signal,
        onProgress: (got, total) => {
          lcdStep(`${t('step.download', { name: id })} ${total ? Math.round((got / total) * 100) : 0}%`);
          progress(total ? 0.3 * (got / total) : 0);
        },
        onStep: (what, _id, s, k) => {
          if (what === 'session') { lcdStep(t('step.session', { name: id })); progress(0.3); }
          if (what === 'run') lcdStep(t('step.run', { name: id, s }));
          if (what === 'runN') {
            lcdStep(t('step.runN', { name: id, s, k }));
            const si = spec.sizes.indexOf(s);
            progress(0.35 + 0.65 * ((si + Math.min(1, k / runsPer)) / spec.sizes.length));
          }
        },
      });
      state.cached.vision[id] = true;
      state.cached.ort = true;
    },
  });
  if (sel.cls) steps.push(visionStep('yolo26n-cls'));
  if (sel.det) {
    steps.push(visionStep('yolo26n'));
    if (sel.det11) steps.push(visionStep('yolo11n'));
  }
  if (sel.llm) {
    const llmStep = (gpu) => ({
      id: gpu ? 'llm-gpu' : 'llm', name: `${sel.model.name}${gpu ? ' (WebGPU)' : ''}`,
      run: async (progress) => {
        const m = sel.model;
        const needGB = m.bytes ? (m.bytes * 1.15) / 1e9 + 0.4 : null;
        if (needGB && d.memoryGB && d.memoryGB < 8 && needGB > d.memoryGB * 0.6) {
          notice('warn.lowRam', { n: d.memoryGB, name: m.name, need: fmt(needGB, lang(), 1) }, 'warn');
        }
        const res = await runLlm({
          model: m, threads: thr, gpu, quick,
          onProgress: (got, total) => {
            lcdStep(`${t('step.llmLoad', { name: m.name })} ${total ? Math.round((got / total) * 100) : 0}%`);
            progress(total ? 0.6 * (got / total) : 0);
          },
          onStep: (what, _id, i, n) => {
            if (what === 'load') lcdStep(t('step.llmLoad', { name: m.name }));
            if (what === 'warmup') { lcdStep(t('step.llmWarm', { name: m.name })); progress(0.65); }
            if (what === 'bench') { lcdStep(t('step.llmBench', { name: m.name, i, n })); progress(0.65 + 0.25 * ((i - 1) / n)); }
            if (what === 'sample') { lcdStep(t('step.llmSample', { name: m.name })); progress(0.92); }
          },
        });
        R.llm.push(res);
        if (m.id !== 'custom') state.cached.llm[m.id] = true;
        state.cached.wllama = true;
      },
    });
    steps.push(llmStep(false));
    if (sel.gpu) steps.push(llmStep(true));
  }
  return steps;
}

async function runAll() {
  if (state.running || !state.device) return;
  const sel = selection();
  const R = { device: state.device, quick: sel.quick, vision: {}, llm: [], errors: [], hidden: document.hidden };
  state.R = R;
  state.shared = null;
  ui.sharedBanner.hidden = true;
  if (location.hash) history.replaceState(null, '', location.pathname + location.search);
  state.running = true;
  state.stop = false;
  state.abort = new AbortController();
  clearNotice('warn.hidden');
  ui.startBtn.hidden = true;
  ui.stopBtn.hidden = false;
  for (const c of document.querySelectorAll('.tests input, .tests select')) c.disabled = true;
  notice('warn.keepOpen', null, 'info');
  if (!state.device.coi && (sel.cls || sel.det || sel.llm)) notice('warn.noCoi', null, 'warn');
  if (sel.sustain && state.device.battery?.charging) notice('warn.charging', null, 'info');

  const wake = await holdWakeLock();
  const onVis = () => { if (document.hidden) R.hidden = true; };
  document.addEventListener('visibilitychange', onVis);

  const steps = planSteps(sel, R);
  let done = 0;
  const progress = (f) => setProgress((done + Math.max(0, Math.min(1, f))) / steps.length);
  setProgress(0);
  renderResults();
  try {
    for (const step of steps) {
      if (state.stop) break;
      try {
        await step.run(progress);
      } catch (e) {
        if (state.stop) break;
        const msg = /memory|OOM|allocation|RangeError/i.test(errText(e)) ? t('err.oom', { name: step.name }) : t('err.test', { name: step.name, msg: errText(e) });
        R.errors.push({ test: step.id, message: errText(e) });
        notice(`err-${step.id}`, null, 'error');
        document.getElementById(`n-err-${step.id}`).textContent = msg;
        console.error('[pct]', step.id, e);
      }
      done++;
      progress(0);
      renderResults();
      await yieldUI();
    }
  } finally {
    document.removeEventListener('visibilitychange', onVis);
    try { await wake?.release(); } catch { /* ignore */ }
    state.running = false;
    state.live = null;
    clearNotice('warn.keepOpen');
    if (R.hidden) notice('warn.hidden', null, 'warn');
    ui.startBtn.hidden = false;
    ui.stopBtn.hidden = true;
    ui.startBtn.textContent = t('btn.again');
    for (const c of document.querySelectorAll('.tests input, .tests select')) c.disabled = false;
    setProgress(null);
    lcdStatus(state.stop ? t('lcd.stopped') : t('lcd.done'));
    lcdVerdict(R);
    updateMeta();
    renderResults();
    ui.share.hidden = false;
    updateStorage();
    if (!state.stop) $('#results').scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth', block: 'start' });
  }
}

function stopAll() {
  state.stop = true;
  state.abort?.abort();
  stopAllCpu();
  stopLlm();
  lcdStatus(t('lcd.stopped'));
}

// ------------------------------------------------------------------ results
const current = () => state.shared || state.R;

function section(title, ...kids) {
  return el('section', { class: 'res' }, el('h3', { text: title }), ...kids);
}

function table(head, rows, cls = '') {
  return el('div', { class: `tbl-wrap ${cls}` },
    el('table', {},
      el('thead', {}, el('tr', {}, head.map((h, i) => el('th', { scope: 'col', class: i ? 'num' : '' , text: h })))),
      el('tbody', {}, rows.map((r) => el('tr', {}, r.map((c, i) => (i === 0 ? el('th', { scope: 'row', text: c }) : el('td', { class: 'num', text: c }))))))));
}

function renderVerdict(R) {
  const items = verdicts(R, t, lang());
  if (!items.length) return null;
  return el('section', { class: 'verdict', 'aria-labelledby': 'v-h' },
    el('h3', { id: 'v-h', text: t('v.title') }),
    el('ul', { class: 'verdict-list' }, items.map((i) => el('li', { class: `v v-${i.status}` },
      el('span', { class: 'v-badge' }, el('span', { class: 'v-icon', 'aria-hidden': 'true', text: ICON[i.status] }), el('span', { text: t(`v.${i.status}`) })),
      el('span', { class: 'v-body' }, el('strong', { text: i.title }), el('span', { text: i.text }))))));
}

function renderCpu(R) {
  const c = R.cpu;
  if (!c) return null;
  const L = lang();
  const N = c.threads;
  const rows = [];
  for (const v of c.variants) {
    rows.push([t('res.gemm', { v: varName(v) }), `${fmt3(c.st.gemm[v], L)} ${t('unit.gflops')}`, v === c.best ? `${fmt3(c.mt.gemm.total, L)} ${t('unit.gflops')}` : '']);
  }
  for (const v of c.variants) {
    rows.push([t('res.dot8', { v: varName(v) }), `${fmt3(c.st.dot8[v], L)} ${t('unit.gops')}`, v === c.best ? `${fmt3(c.mt.dot8.total, L)} ${t('unit.gops')}` : '']);
  }
  rows.push([t('res.read'), `${fmt3(c.st.readGBs, L)} ${t('unit.gbs')}`, `${fmt3(c.mt.read.total, L)} ${t('unit.gbs')}`]);
  rows.push([t('res.copy'), `${fmt3(c.st.copyGBs, L)} ${t('unit.gbs')}`, '']);
  const notes = [];
  if (c.simdSpeedup) notes.push(t('res.simdSpeedup', { x: fmt(c.simdSpeedup, L, 1) }));
  if (c.relaxedSpeedup) notes.push(t('res.relaxedSpeedup', { x: fmt(c.relaxedSpeedup, L, 1) }));
  notes.push(t('res.scaling', { n: N, x: fmt(c.mt.scaling, L, 1), e: Math.round(c.mt.efficiency * 100) }));
  if (R.wasmMemMB) notes.push(t('res.wasmMem', { mb: R.wasmMemMB >= 1024 ? `${fmt(R.wasmMemMB / 1024, L, 1)} GB` : `${R.wasmMemMB} MB` }));

  const chartHost = el('div', { class: 'chart', id: 'chartThreads' });
  const per = c.mt.gemm.perThread;
  const sec = section(t('res.cpu'),
    table([t('res.col.test'), t('res.col.one'), t('res.col.all', { n: N })], rows),
    el('ul', { class: 'facts' }, notes.map((n) => el('li', { text: n }))),
    per.length > 1 ? el('figure', { class: 'fig' },
      el('figcaption', {}, el('strong', { text: `${t('res.perThread')} (${t('unit.gflops')}, ${varName(c.best)})` }), el('span', { text: t('res.perThread.note') })),
      chartHost,
      el('details', { class: 'tview' }, el('summary', { text: t('res.table') }),
        table([t('res.thread', { i: '' }).trim(), t('unit.gflops')], per.map((v, i) => [String(i + 1), fmt3(v, L)])))) : null);
  if (per.length > 1) {
    requestAnimationFrame(() => barChart(chartHost, {
      values: per, labels: per.map((_, i) => t('res.thread', { i: i + 1 })),
      fmtV: (v, tick) => (tick ? fmt(v, L, v < 10 ? 1 : 0) : `${fmt3(v, L)} ${t('unit.gflops')}`),
      title: t('res.perThread'),
    }));
  }
  return sec;
}

function sustainBody(series, S) {
  const L = lang();
  const host = el('div', { class: 'chart', id: 'chartSustain' });
  const kids = [];
  if (S) {
    kids.push(el('dl', { class: 'stats' },
      el('div', {}, el('dt', { text: t('res.peak') }), el('dd', { text: `${fmt3(S.peak, L)} ${t('unit.gflops')}` })),
      el('div', {}, el('dt', { text: t('res.held') }), el('dd', { text: `${fmt3(S.sustained, L)} ${t('unit.gflops')}` })),
      el('div', {}, el('dt', { text: t('res.ratio') }), el('dd', { text: `${Math.round(S.ratio * 100)}%` }))));
    if (S.battery) kids.push(el('p', { class: 'hint', text: t('res.battery', { a: S.battery.start, b: S.battery.end }) }));
  }
  kids.push(el('figure', { class: 'fig' },
    el('figcaption', {}, el('strong', { text: `${t('res.sustain.chart')} (${t('unit.gflops')})` })),
    host,
    S ? el('details', { class: 'tview' }, el('summary', { text: t('res.table') }),
      table([t('res.second', { i: '' }).trim(), t('unit.gflops')], series.map((v, i) => [String(i + 1), fmt3(v, L)]))) : null));
  requestAnimationFrame(() => drawSustain(host, series));
  return kids;
}

function drawSustain(host, series) {
  if (!host || series.length < 1) return;
  const L = lang();
  lineChart(host, {
    values: series,
    fmtY: (v, tick) => (tick ? fmt(v, L, v < 10 ? 1 : 0) : `${fmt3(v, L)} ${t('unit.gflops')}`),
    labelX: (i, tick) => (tick ? `${i + 1} s` : t('res.second', { i: i + 1 })),
    title: t('res.sustain.chart'),
  });
}

function drawLiveSustain() {
  const host = document.getElementById('chartSustain');
  if (host && state.live) drawSustain(host, state.live.series);
}

function renderSustain(R) {
  if (R.sustain) return section(t('res.sustain', { s: R.sustain.seconds }), ...sustainBody(R.sustain.series, R.sustain));
  if (state.live && R === state.R) return section(t('res.sustain', { s: state.live.seconds }), ...sustainBody(state.live.series, null));
  return null;
}

function loadLine(v) {
  const L = lang();
  const dl = v.cached ? t('res.fromCache') : fmtMs(v.downloadMs, L);
  return t('res.load', { dl, s: fmtMs(v.sessionMs, L), t: v.threads > 1 ? t('lcd.threads', { n: v.threads }) : t('lcd.oneThread') });
}

function renderVision(R) {
  const out = [];
  const L = lang();
  const cls = R.vision?.['yolo26n-cls'];
  if (cls) {
    const s = cls.sizes[224];
    out.push(section(`${t('res.cls')}, YOLO26n-cls`,
      el('p', { class: 'hint', text: loadLine(cls) }),
      table([t('res.col.size'), t('res.col.median'), t('res.col.p90'), t('res.col.e2e')],
        [[`${s.size} px`, fmtMs(s.latency.median, L), fmtMs(s.latency.p90, L), fmtMs(s.endToEndMs, L)]]),
      el('figure', { class: 'fig' },
        el('figcaption', { text: t('res.clsCaption') }),
        el('ol', { class: 'top5' }, s.pred.map((p) => el('li', {},
          el('span', { text: p.label.replace(/_/g, ' ') }),
          el('span', { class: 'num', text: `${fmt(p.score * 100, L, 1)}%` }),
          el('span', { class: 'p-bar', style: { width: `${Math.max(1, p.score * 100)}%` }, 'aria-hidden': 'true' })))))));
  }
  for (const id of ['yolo26n', 'yolo11n']) {
    const v = R.vision?.[id];
    if (!v) continue;
    const sizes = Object.values(v.sizes);
    const canvas = el('canvas', { class: 'det-canvas', role: 'img', 'aria-label': t('res.detCaption', { s: 640 }) });
    const show = v.sizes[640] || v.sizes[320];
    out.push(section(`${t('res.det')}, ${id === 'yolo26n' ? 'YOLO26n' : 'YOLO11n'}`,
      el('p', { class: 'hint', text: loadLine(v) }),
      table([t('res.col.size'), t('res.col.median'), t('res.col.p90'), t('res.col.fps'), t('res.col.e2e')],
        sizes.map((s) => [`${s.size} px`, fmtMs(s.latency.median, L), fmtMs(s.latency.p90, L), fmt3(s.fps, L), fmtMs(s.endToEndMs, L)])),
      show ? el('figure', { class: 'fig' }, canvas, el('figcaption', { text: `${t('res.detCaption', { s: show.size })} ${show.pred.map((p) => p.label).join(', ')}` })) : null));
    if (show) {
      requestAnimationFrame(async () => {
        try {
          const img = await ensureImage();
          const css = getComputedStyle(document.documentElement);
          drawDetections(canvas, img, show.pred, { box: css.getPropertyValue('--det-box').trim() || '#2F6FA3', text: '#ffffff' });
        } catch { /* image missing: table still has the numbers */ }
      });
    }
  }
  return out;
}

function renderLlm(R) {
  const L = lang();
  return (R.llm || []).map((m) => {
    const rows = [
      [t('res.llm.pp'), `${fmt3(m.pp, L)} ${t('unit.tps')}`],
      [t('res.llm.tg'), `${fmt3(m.tg, L)} ${t('unit.tps')}`],
      [t('res.llm.load'), fmtMs(m.loadMs, L)],
      [t('res.llm.backend'), m.gpu ? t('res.llm.gpu') : t('res.llm.cpu')],
      [t('res.llm.threads'), m.multithread ? String(m.threads) : '1'],
    ];
    return section(`${t('res.llm')}, ${m.name} ${m.quant}${m.gpu ? ', WebGPU' : ''}`,
      el('dl', { class: 'stats' }, rows.map(([k, v]) => el('div', {}, el('dt', { text: k }), el('dd', { text: v })))),
      el('p', { class: 'hint', text: t('res.llm.detail', { p: m.promptTokens ?? '?', g: m.genTokens ?? '?' }) }),
      m.sample?.answer ? el('figure', { class: 'sample' },
        el('figcaption', {}, el('strong', { text: t('res.llm.sample') }), el('span', { text: `${t('res.llm.question')}: ${m.sample.question}` })),
        el('blockquote', { text: m.sample.answer })) : null);
  });
}

function renderEstimates(R) {
  const { rows, notes } = estimates(R, t, lang());
  if (!rows.length && !R.cpu && !Object.keys(R.vision || {}).length && !(R.llm || []).length) return null;
  return section(t('est.title'),
    el('p', { class: 'hint', text: t('est.note') }),
    rows.length ? table([t('est.model'), t('est.expect')], rows.map((r) => [r.model, r.text])) : null,
    notes.length ? el('ul', { class: 'facts' }, notes.map((n) => el('li', { text: n }))) : null);
}

function renderErrors(R) {
  if (!R.errors?.length) return null;
  return el('ul', { class: 'facts errors' }, R.errors.map((e) => el('li', { text: t('err.test', { name: e.test, msg: e.message }) })));
}

function renderResults() {
  const R = current();
  if (!R) return;
  const parts = [renderVerdict(R), renderErrors(R), renderCpu(R), renderSustain(R), ...renderVision(R), ...renderLlm(R), renderEstimates(R)].filter(Boolean);
  if (!parts.length) {
    ui.resBody.replaceChildren(el('p', { class: 'empty', text: t('res.empty') }));
    return;
  }
  ui.resBody.replaceChildren(...parts);
}

// ------------------------------------------------------------------ share
function labelValue() { return ui.label.value.trim(); }

function report() {
  if (state.shared) return state.shared.report;
  return buildReport(state.R, labelValue(), VERSION);
}

function flash(msg) {
  ui.shareMsg.textContent = msg;
  clearTimeout(flash.timer);
  flash.timer = setTimeout(() => { ui.shareMsg.textContent = ''; }, 3500);
}

async function shareLink() {
  const r = report();
  const code = await encodeShare(r);
  const url = `${location.origin}${location.pathname}#r=${code}`;
  if (navigator.share && matchMedia('(pointer: coarse)').matches) {
    try { await navigator.share({ title: 'PermaCompTest', url }); return; } catch { /* cancelled: fall back to copy */ }
  }
  flash((await copyText(url)) ? t('share.copied') : t('share.failed'));
}

function reportToR(rep) {
  return { device: rep.device, cpu: rep.cpu, wasmMemMB: rep.wasmMemoryMB, sustain: rep.sustain, vision: rep.vision || {}, llm: rep.llm || [], errors: [], quick: rep.quick, hidden: rep.hiddenDuringRun };
}

async function openShared(code) {
  try {
    const rep = await decodeShare(code);
    state.shared = { report: rep, ...reportToR(rep) };
    const name = rep.label || deviceName(rep.device, '?');
    ui.sharedBanner.replaceChildren(
      el('p', { text: t('share.viewing', { name, date: fmtDate(rep.date, lang()) }) }),
      el('button', { type: 'button', class: 'btn-quiet', text: t('share.runMine'), onclick: closeShared }));
    ui.sharedBanner.hidden = false;
    lcdStatus(name);
    lcdVerdict(state.shared);
    renderResults();
    ui.share.hidden = false;
    ui.label.value = rep.label || '';
    $('#results').scrollIntoView({ block: 'start' });
  } catch (e) {
    console.warn('[pct] share link', e);
    notice('share.invalid', null, 'error');
  }
}

function closeShared() {
  state.shared = null;
  ui.sharedBanner.hidden = true;
  history.replaceState(null, '', location.pathname + location.search);
  try { ui.label.value = localStorage.getItem('pct-label') || ''; } catch { ui.label.value = ''; }
  if (state.R) renderResults();
  else { ui.resBody.replaceChildren(el('p', { class: 'empty', text: t('res.empty') })); ui.share.hidden = true; }
  lcdDevice();
  lcdStatus(t('lcd.ready'));
  window.scrollTo({ top: 0 });
}

// ------------------------------------------------------------------ storage
async function updateStorage() {
  try {
    const e = await navigator.storage?.estimate?.();
    ui.storageUse.textContent = e ? t('storage.used', { size: fmtBytes(e.usage || 0, lang()) }) : '';
  } catch { ui.storageUse.textContent = ''; }
}

async function clearStorage() {
  try { await caches.delete('pct-files-v1'); } catch { /* ignore */ }
  try { await clearCachedModels(); } catch { /* ignore */ }
  state.cached = { ort: false, wllama: false, vision: {}, llm: {} };
  buildModelSelect();
  updateMeta();
  await updateStorage();
  ui.storageUse.textContent += ` ${t('storage.cleared')}`;
}

// ------------------------------------------------------------------ language
function applyLang() {
  applyStatic();
  ui.startBtn.textContent = state.R ? t('btn.again') : t('btn.start');
  for (const o of ui.o.susSec.options) o.textContent = t('opt.seconds', { n: o.value });
  ui.o.susSec.setAttribute('aria-label', t('test.sustain'));
  buildModelSelect();
  updateMeta();
  refreshNotices();
  if (state.running) return;
  const R = current();
  if (R && (R.cpu || R.sustain || Object.keys(R.vision || {}).length || (R.llm || []).length)) {
    lcdVerdict(R);
    lcdStatus(state.shared ? (state.shared.report.label || deviceName(state.shared.report.device, '?')) : t('lcd.done'));
  } else {
    lcdDevice();
    if (state.device) lcdStatus(t('lcd.ready'));
  }
  renderResults();
  if (state.shared) {
    const rep = state.shared.report;
    ui.sharedBanner.firstChild.textContent = t('share.viewing', { name: rep.label || deviceName(rep.device, '?'), date: fmtDate(rep.date, lang()) });
    ui.sharedBanner.lastChild.textContent = t('share.runMine');
  }
  updateStorage();
}

// ------------------------------------------------------------------ boot
async function boot() {
  grab();
  initLang();
  applyLang();
  lcdStatus(t('lcd.probing'));

  ui.langBtn.addEventListener('click', () => { setLang(lang() === 'id' ? 'en' : 'id'); applyLang(); });
  ui.startBtn.addEventListener('click', runAll);
  ui.stopBtn.addEventListener('click', stopAll);
  for (const c of [...Object.values(ui.t), ...Object.values(ui.o)]) c.addEventListener('change', updateMeta);
  ui.o.llmUrl.addEventListener('input', updateMeta);
  ui.t.llm.addEventListener('change', () => { if (ui.t.llm.checked) refreshLlmCache(); });
  ui.btnJson.addEventListener('click', () => downloadJson(report()));
  ui.btnCopy.addEventListener('click', async () => {
    const rep = report();
    const R = state.shared || state.R;
    const text = summaryText(rep, verdicts(R, t, lang()), t, lang());
    flash((await copyText(text)) ? t('share.copied') : t('share.failed'));
  });
  ui.btnLink.addEventListener('click', shareLink);
  ui.btnClear.addEventListener('click', clearStorage);
  try { ui.label.value = localStorage.getItem('pct-label') || ''; } catch { /* ignore */ }
  ui.label.addEventListener('change', () => { try { localStorage.setItem('pct-label', labelValue()); } catch { /* ignore */ } });

  let rt = null;
  window.addEventListener('resize', () => {
    clearTimeout(rt);
    rt = setTimeout(() => { if (!state.running) renderResults(); else drawLiveSustain(); }, 200);
  });

  buildModelSelect();
  state.device = await probeDevice();
  lcdDevice();
  lcdStatus(t('lcd.ready'));
  if (!state.device.wasm?.simd) notice('warn.noSimd', null, 'warn');
  updateMeta();
  refreshCacheFlags();
  updateStorage();

  const m = location.hash.match(/^#r=([A-Za-z0-9_-]+)/);
  if (m) await openShared(m[1]);

  // Expose for automated tests and curious people.
  window.permacomptest = { state, runAll, stopAll, version: VERSION };
  document.documentElement.classList.add('ready');
}

boot().catch((e) => {
  console.error('[pct] boot failed', e);
  const s = document.getElementById('lcdStatus');
  if (s) s.textContent = `Error: ${errText(e)}`;
});
