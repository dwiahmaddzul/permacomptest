// PermaCompTest: page controller.
import { $, el, fmt, fmt3, fmtBytes, fmtMs, errText, holdWakeLock, isCached, yieldUI } from './util.js';
import { initLang, setLang, getLang, t, applyStatic } from './i18n.js';
import { probeDevice, deviceName, gpuName } from './probe.js';
import { runCpu, runSustained, probeWasmMemory, stopAllCpu, threadCount } from './cpu.js';
import { VISION_MODELS, ORT_WASM_WIRE, runVisionModel, loadImage, drawDetections, masksFor, ortInfo } from './vision.js';
import { runTune, stopTune, recipe, profileFile } from './tune.js';
import { ChatSession, chatEstimates, recommendChatModel } from './chat.js';
import { AUDIO_MODELS, runAudioModel, recordMic, classifySamples } from './audio.js';
import { LLM_MODELS, VLM_MODELS, WLLAMA_WASM_WIRE, WLLAMA_COMPAT_WIRE, runLlm, runVlm, stopLlm, cachedModels, cachedVlm, clearCachedModels, defaultThreads, customModel } from './llm.js';
import { runSensorAi, runMotionLive, runGpsLive, requestMotionPermission } from './sensors.js';
import { runCameraLive } from './camera.js';
import { runSoundscape } from './soundscape.js';
import { ListeningStation, loadLog, clearLog, summarizeLog, logToCsv } from './station.js';
import { readBoard, serialSupported } from './serial.js';
import { capabilityMap, verdicts, estimates, secondLife, deviceGrade, bestDetFps } from './verdict.js';
import { buildReport, downloadJson, summaryText, encodeShare, decodeShare, copyText, fmtDate } from './report.js';
import { lineChart, barChart } from './chart.js';
import { loadProfile, saveProfile } from './profile.js';
import { chosenModel } from './variants.js';
import { VERSION, SHELL_VERSION } from './version.js';

const TEST_IMAGE = 'assets/bus.jpg';

const state = {
  device: null,
  R: null, // results of the current or last run
  shared: null, // a report opened from a #r= link
  running: false,
  stop: false,
  abort: null,
  image: null,
  cached: { ort: false, wllama: false, vision: {}, llm: {}, audio: {}, vlm: false },
  mic: {}, // microphone results per audio model (live run only, never in reports)
  liveRunning: null, // key of the live test in progress
  liveAbort: null,
  live: null, // live sustained series while running
};

const ui = {};
function grab() {
  for (const id of ['lcdStatus', 'lcdRows', 'lcdMeter', 'lcdFill', 'startBtn', 'stopBtn', 'notices', 'results', 'resBody', 'sharedBanner',
    'share', 'label', 'btnJson', 'btnCopy', 'btnLink', 'shareMsg', 'storageUse', 'btnClear', 'langBtn', 'pick', 'pickCount']) ui[id] = document.getElementById(id);
  ui.t = {
    cpu: $('#t-cpu'), sustain: $('#t-sustain'), cls: $('#t-cls'), det: $('#t-det'), pose: $('#t-pose'), seg: $('#t-seg'),
    audio: $('#t-audio'), soundscape: $('#t-soundscape'), sensor: $('#t-sensor'), llm: $('#t-llm'), vlm: $('#t-vlm'), tune: $('#t-tune'),
  };
  ui.o = {
    susSec: $('#o-sus-sec'), det11: $('#o-det-11'), audioBig: $('#o-audio-big'), llmModel: $('#o-llm-model'), llmGpu: $('#o-llm-gpu'),
    llmUrl: $('#o-llm-url'), quick: $('#o-quick'),
  };
  ui.modes = [...document.querySelectorAll('.mode')];
  ui.modeCustom = $('#modeCustom');
  ui.modeTotal = $('#modeTotal');
}

const lang = () => getLang();

// ------------------------------------------------------------------ Device profile
// Settings applied from Setel mode and from /optimize live in this browser and
// only for this device (js/profile.js).
const ortThreads = () => state.profile?.threads?.ort || defaultThreads();
const llmThreads = () => state.profile?.threads?.llm || defaultThreads();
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

const ICON = { good: '✓', warn: '!', bad: '✕', none: '○' };

function lcdVerdict(R) {
  const L = lang();
  const short = { cls: t('lcd.cls'), det: 'YOLO26n', camera: t('lcd.cam'), chat: t('lcd.chat'), pose: 'Pose', seg: t('lcd.seg'), audio: t('lcd.sound'), sus: t('lcd.sus') };
  const val = (r) => {
    if (r.unit === 'fps') return `${fmt3(r.value, L)} FPS`;
    if (r.unit === 'ms') return fmtMs(r.value, L);
    if (r.unit === 'tok/s') return `${fmt3(r.value, L)} ${t('unit.tps')}`;
    if (r.unit === 's') return `${fmt(r.value, L, r.value < 10 ? 1 : 0)} s`;
    if (r.unit === 'duty') return `${fmt(r.value * 100, L, r.value < 0.01 ? 2 : 1)}% CPU`;
    if (r.unit === 'ratio') return `${Math.round(r.value * 100)}%`;
    return '';
  };
  // The LCD only has room for measured numbers; estimates stay in the capability map.
  const rows = capabilityMap(R, t, L).filter((r) => r.status !== 'none' && r.basis === 'measured' && !['cpu', 'rag', 'sensorai', 'motion', 'gps', 'soundscape', 'station'].includes(r.key) && r.value != null);
  const out = [];
  if (R.cpu) out.push([`${ICON.good} f32`, `${fmt3(R.cpu.mt.gemm.total, L)} GFLOPS`]);
  for (const r of rows) {
    let name = short[r.key];
    if (!name && r.key.startsWith('llm')) {
      name = (R.llm.find((m) => r.key.startsWith(`llm-${m.id}`))?.name || 'LLM').replace(/\.gguf$/i, '').split(' ').slice(0, 2).join(' ');
      if (name.length > 14) name = `${name.slice(0, 13)}…`;
    }
    if (!name && r.key.startsWith('vlm')) name = 'VLM';
    out.push([`${ICON[r.status]} ${name}`, val(r)]);
  }
  if (out.length) lcdRows(out.slice(0, 8));
}

// The status line after a run: the grade, so the answer is on the LCD itself.
function lcdDone(R) {
  const g = hasResults(R) ? deviceGrade(R, t, lang()) : null;
  if (!g?.level) { lcdStatus(t('lcd.done')); return; }
  const name = t(`grade.r.${g.rungs[g.level - 1].key}`);
  lcdStatus(g.complete ? t('lcd.doneGrade', { n: g.level, max: g.max, name }) : t('lcd.doneGradeTested', { n: g.level, tested: g.tested, name }));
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
  for (const p of ui.notices.querySelectorAll('.notice[data-key]')) p.textContent = t(p.dataset.key, p.dataset.vars ? JSON.parse(p.dataset.vars) : undefined);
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

function fmtDur(sec) {
  return sec < 90 ? t('dur.sec', { n: Math.max(5, Math.round(sec / 5) * 5) }) : t('dur.min', { n: Math.round(sec / 60) });
}

// Rough running time of a selection on a mid-range phone, without downloads.
function estimateSeconds(sel) {
  const q = sel.quick;
  let s = 0;
  if (sel.cpu) s += q ? 8 : 20;
  if (sel.sustain) s += sel.seconds;
  if (sel.cls) s += q ? 5 : 12;
  if (sel.det) s += (q ? 10 : 30) * (sel.det11 ? 2 : 1);
  if (sel.pose) s += q ? 10 : 30;
  if (sel.seg) s += q ? 12 : 35;
  if (sel.audio) s += (q ? 6 : 15) * (sel.audioBig ? 2 : 1);
  if (sel.sensor) s += q ? 3 : 6;
  if (sel.soundscape) s += q ? 2 : 4;
  if (sel.llm) s += (q ? 30 : 60) * (sel.gpu ? 2 : 1);
  if (sel.vlm) s += 45;
  if (sel.tune) s += q ? 35 : 60;
  return s;
}

// Bytes still to download for a selection (null when a custom model has no known size).
function downloadBytes(sel) {
  const c = state.cached;
  let b = 0;
  let unknown = false;
  const vis = [...new Set([sel.cls && 'yolo26n-cls', (sel.det || sel.tune) && 'yolo26n', sel.det && sel.det11 && 'yolo11n', sel.pose && 'yolo26n-pose', sel.seg && 'yolo26n-seg'].filter(Boolean))];
  const aud = sel.audio ? (sel.audioBig ? ['efficientat-mn04', 'efficientat-mn10'] : ['efficientat-mn04']) : [];
  if ((vis.length || aud.length) && !c.ort) b += ORT_WASM_WIRE;
  for (const id of vis) if (!c.vision[id]) b += VISION_MODELS[id].wire;
  for (const id of aud) if (!c.audio[id]) b += AUDIO_MODELS[id].wire;
  if ((sel.llm || sel.vlm) && !c.wllama) b += isSafariLike() ? WLLAMA_COMPAT_WIRE : WLLAMA_WASM_WIRE;
  if (sel.llm) {
    const m = sel.model;
    if (m.id === 'custom') unknown = true;
    else if (!c.llm[m.id]) b += m.bytes;
  }
  if (sel.vlm && !c.vlm) b += VLM_MODELS[0].approxBytes;
  return { bytes: b, unknown };
}

function updateMeta() {
  const L = lang();
  const quick = ui.o.quick.checked;
  const meta = (id, parts) => { $(`#m-${id}`).textContent = parts.filter(Boolean).join(', '); };
  meta('cpu', [t('size.none'), t('dur.sec', { n: quick ? 8 : 20 })]);
  meta('sustain', [t('size.none'), t('opt.seconds', { n: ui.o.susSec.value })]);
  const ortBytes = state.cached.ort ? 0 : ORT_WASM_WIRE;
  const vis = (ids) => {
    const need = ids.reduce((a, id) => a + (state.cached.vision[id] ? 0 : VISION_MODELS[id].wire), 0);
    return need ? t('size.dl', { size: fmtBytes(need + ortBytes, L) }) : t('size.cached');
  };
  meta('cls', [vis(['yolo26n-cls']), t('dur.sec', { n: quick ? 5 : 12 })]);
  meta('det', [vis(ui.o.det11.checked ? ['yolo26n', 'yolo11n'] : ['yolo26n']), t('dur.sec', { n: (quick ? 10 : 30) * (ui.o.det11.checked ? 2 : 1) })]);
  meta('pose', [vis(['yolo26n-pose']), t('dur.sec', { n: quick ? 10 : 30 })]);
  meta('seg', [vis(['yolo26n-seg']), t('dur.sec', { n: quick ? 12 : 35 })]);
  const aud = ui.o.audioBig.checked ? ['efficientat-mn04', 'efficientat-mn10'] : ['efficientat-mn04'];
  const audNeed = aud.reduce((a, id) => a + (state.cached.audio[id] ? 0 : AUDIO_MODELS[id].wire), 0);
  meta('audio', [audNeed ? t('size.dl', { size: fmtBytes(audNeed + ortBytes, L) }) : t('size.cached'), t('dur.sec', { n: (quick ? 6 : 15) * aud.length })]);
  meta('sensor', [t('size.none'), t('dur.sec', { n: quick ? 3 : 6 })]);
  meta('soundscape', [t('size.none'), t('dur.sec', { n: quick ? 2 : 4 })]);
  meta('tune', [vis(['yolo26n']), t('dur.sec', { n: quick ? 35 : 60 })]);
  const m = selectedLlmModel();
  const engine = state.cached.wllama ? 0 : (isSafariLike() ? WLLAMA_COMPAT_WIRE : WLLAMA_WASM_WIRE);
  const modelBytes = m.id !== 'custom' && state.cached.llm[m.id] ? 0 : (m.bytes || 0);
  meta('llm', [modelBytes || engine ? t('size.dl', { size: (m.bytes || m.id !== 'custom') ? fmtBytes(modelBytes + engine, L) : '?' }) : t('size.cached'), t('dur.depends')]);
  const vm = VLM_MODELS[0];
  meta('vlm', [state.cached.vlm ? (engine ? t('size.dl', { size: fmtBytes(engine, L) }) : t('size.cached')) : t('size.approx', { size: fmtBytes(vm.approxBytes + engine, L) }), t('dur.depends')]);

  const d = state.device;
  const noSimd = d && !d.wasm?.simd;
  for (const k of ['cls', 'det', 'pose', 'seg', 'audio', 'llm', 'vlm', 'tune']) {
    ui.t[k].disabled = !!noSimd || state.running;
    if (noSimd) ui.t[k].checked = false;
  }
  const gpuOk = !!d?.gpu?.available;
  $('#o-llm-gpu-wrap').hidden = !gpuOk;
  if (!gpuOk) ui.o.llmGpu.checked = false;
  ui.startBtn.disabled = state.running || !!state.liveRunning || !d || !Object.values(ui.t).some((c) => c.checked && !c.disabled);
  const usable = Object.values(ui.t).filter((c) => !c.disabled);
  ui.pickCount.textContent = t('pick.count', { n: usable.filter((c) => c.checked).length, total: usable.length });

  const sel = selection();
  const dl = downloadBytes(sel);
  const time = fmtDur(estimateSeconds(sel));
  ui.modeTotal.textContent = dl.bytes || dl.unknown
    ? t('mode.total', { size: `${fmtBytes(dl.bytes, L)}${dl.unknown ? ' + ?' : ''}`, time })
    : t('mode.totalCached', { time });
  if (d?.net?.saveData && dl.bytes > 20e6) notice('warn.saveData', { size: fmtBytes(dl.bytes, L) }, 'warn');
  else clearNotice('warn.saveData');
  syncMode();
}

async function refreshCacheFlags() {
  state.cached.ort = await isCached('vendor/ort/ort-wasm-simd-threaded.wasm');
  state.cached.wllama = await isCached(isSafariLike() ? 'vendor/wllama-compat/wllama.wasm' : 'vendor/wllama/wllama.wasm');
  for (const id of Object.keys(VISION_MODELS)) state.cached.vision[id] = await isCached(VISION_MODELS[id].file);
  for (const id of Object.keys(AUDIO_MODELS)) state.cached.audio[id] = await isCached(AUDIO_MODELS[id].file);
  updateMeta();
}

async function refreshLlmCache() {
  state.cached.llm = await cachedModels();
  state.cached.vlm = !!(await cachedVlm())[VLM_MODELS[0].id];
  buildModelSelect();
  updateMeta();
}

// ------------------------------------------------------------------ presets
// Quick: a basic check without language models. Pro: everything, multimodal included.
const PRESETS = {
  lite: {
    t: { cpu: true, sustain: false, cls: false, det: false, pose: false, seg: false, audio: false, soundscape: true, sensor: true, llm: false, vlm: false, tune: false },
    o: { det11: false, audioBig: false, quick: true }, susSec: null,
  },
  quick: {
    t: { cpu: true, sustain: false, cls: true, det: true, pose: false, seg: false, audio: true, soundscape: true, sensor: true, llm: false, vlm: false, tune: false },
    o: { det11: false, audioBig: false, quick: true }, susSec: null,
  },
  pro: {
    t: { cpu: true, sustain: true, cls: true, det: true, pose: true, seg: true, audio: true, soundscape: true, sensor: true, llm: true, vlm: true, tune: true },
    o: { det11: true, audioBig: true, quick: false }, susSec: '60',
  },
  // Setel: find the best settings, plus sound and sensors so the grade has its lower rungs.
  tune: {
    t: { cpu: true, sustain: false, cls: false, det: false, pose: false, seg: false, audio: true, soundscape: true, sensor: true, llm: false, vlm: false, tune: true },
    o: { det11: false, audioBig: false, quick: true }, susSec: null,
  },
};

function applyPreset(mode) {
  const p = PRESETS[mode];
  if (!p || state.running) return;
  for (const [k, v] of Object.entries(p.t)) if (!ui.t[k].disabled) ui.t[k].checked = v;
  for (const [k, v] of Object.entries(p.o)) ui.o[k].checked = v;
  if (p.susSec) ui.o.susSec.value = p.susSec;
  ui.o.llmGpu.checked = mode === 'pro' && !!state.device?.gpu?.available;
  try { localStorage.setItem('pct-mode', mode); } catch { /* private mode */ }
  updateMeta();
  if (ui.t.llm.checked || ui.t.vlm.checked) refreshLlmCache();
}

function currentMode() {
  for (const [mode, p] of Object.entries(PRESETS)) {
    const okT = Object.entries(p.t).every(([k, v]) => ui.t[k].disabled || ui.t[k].checked === v);
    const okO = Object.entries(p.o).every(([k, v]) => ui.o[k].checked === v);
    const okS = !p.susSec || ui.o.susSec.value === p.susSec;
    if (okT && okO && okS) return mode;
  }
  return null;
}

function currentModeStored() {
  try { return localStorage.getItem('pct-mode'); } catch { return null; }
}

function syncMode() {
  const m = currentMode();
  for (const b of ui.modes) b.setAttribute('aria-pressed', String(b.dataset.mode === m));
  ui.modeCustom.hidden = !!m;
}

// ------------------------------------------------------------------ run
function selection() {
  return {
    cpu: ui.t.cpu.checked,
    sustain: ui.t.sustain.checked,
    cls: ui.t.cls.checked && !ui.t.cls.disabled,
    det: ui.t.det.checked && !ui.t.det.disabled,
    pose: ui.t.pose.checked && !ui.t.pose.disabled,
    seg: ui.t.seg.checked && !ui.t.seg.disabled,
    audio: ui.t.audio.checked && !ui.t.audio.disabled,
    sensor: ui.t.sensor.checked,
    soundscape: ui.t.soundscape.checked,
    llm: ui.t.llm.checked && !ui.t.llm.disabled,
    vlm: ui.t.vlm.checked && !ui.t.vlm.disabled,
    tune: ui.t.tune.checked && !ui.t.tune.disabled,
    det11: ui.o.det11.checked,
    audioBig: ui.o.audioBig.checked,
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
  // Threads for this run: the applied Setel profile or the usual guess. A Setel
  // step updates them for the steps after it, while ONNX Runtime has not started.
  const T = { ort: d.coi ? ortThreads() : 1, llm: d.coi ? llmThreads() : 1 };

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
  if (sel.tune) {
    steps.push({
      id: 'tune', name: t('test.tune'),
      run: async (progress) => {
        R.tune = await runTune({
          features: d.wasm, coi: d.coi, defaultK: T.ort, quick, signal: state.abort.signal,
          onStep: (what, v) => lcdStep(t(`step.tune.${what}${v?.k === 1 && ['ort', 'sizes', 'confirm'].includes(what) ? '1' : ''}`, v || {})),
          onProgress: progress,
        });
        const rec = recipe(R, T.ort);
        if (d.coi && rec && rec.threads.ortBasis === 'measured' && !ortInfo().threads) T.ort = rec.threads.ort;
        state.cached.vision.yolo26n = true;
        state.cached.ort = true;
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
        threads: T.ort, image, quick, signal: state.abort.signal,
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
  if (sel.pose) steps.push(visionStep('yolo26n-pose'));
  if (sel.seg) steps.push(visionStep('yolo26n-seg'));

  const audioStep = (id) => ({
    id, name: AUDIO_MODELS[id].name,
    run: async (progress) => {
      const name = AUDIO_MODELS[id].name;
      const runsClip = quick ? 3 : 6;
      const runsWin = quick ? 6 : 15;
      R.audio[id] = await runAudioModel(id, {
        threads: T.ort, quick, signal: state.abort.signal,
        onProgress: (got, total) => {
          lcdStep(`${t('step.download', { name })} ${total ? Math.round((got / total) * 100) : 0}%`);
          progress(total ? 0.3 * (got / total) : 0);
        },
        onStep: (what, _id, k) => {
          if (what === 'download') lcdStep(t('step.download', { name }));
          if (what === 'clip') { lcdStep(t('step.audioClip', { name })); progress(0.35); }
          if (what === 'clipN') { lcdStep(t('step.audioClipN', { name, k })); progress(0.35 + (0.35 * k) / runsClip); }
          if (what === 'window') lcdStep(t('step.audioWin', { name }));
          if (what === 'windowN') { lcdStep(t('step.audioWinN', { name, k })); progress(0.7 + (0.3 * k) / runsWin); }
        },
      });
      state.cached.audio[id] = true;
      state.cached.ort = true;
    },
  });
  if (sel.audio) {
    steps.push(audioStep('efficientat-mn04'));
    if (sel.audioBig) steps.push(audioStep('efficientat-mn10'));
  }
  if (sel.soundscape) {
    steps.push({
      id: 'soundscape', name: t('test.soundscape'),
      run: async (progress) => {
        lcdStep(t('step.soundscape'));
        progress(0.2);
        R.soundscape = await runSoundscape({ quick, signal: state.abort.signal });
      },
    });
  }
  if (sel.sensor) {
    steps.push({
      id: 'sensor', name: t('test.sensor'),
      run: async (progress) => {
        const order = ['data', 'features', 'train', 'infer', 'gps'];
        const key = { data: 'sensorData', features: 'sensorFeat', train: 'sensorTrain', infer: 'sensorInfer', gps: 'sensorGps' };
        R.sensorAi = await runSensorAi({
          quick, signal: state.abort.signal,
          onStep: (what) => { lcdStep(t(`step.${key[what]}`)); progress(order.indexOf(what) / order.length); },
        });
      },
    });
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
          model: m, threads: T.llm, gpu, quick,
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
  if (sel.vlm) {
    const vm = VLM_MODELS[0];
    steps.push({
      id: 'vlm', name: vm.name,
      run: async (progress) => {
        const res = await runVlm({
          model: vm, threads: T.llm, gpu: false, imageUrl: TEST_IMAGE,
          onProgress: (got, total) => {
            lcdStep(`${t('step.llmLoad', { name: vm.name })} ${total ? Math.round((got / total) * 100) : 0}%`);
            progress(total ? 0.7 * (got / total) : 0);
          },
          onStep: (what) => {
            if (what === 'load') lcdStep(t('step.llmLoad', { name: vm.name }));
            if (what === 'describe') { lcdStep(t('step.vlmRun', { name: vm.name })); progress(0.75); }
          },
        });
        R.vlm.push(res);
        state.cached.vlm = true;
        state.cached.wllama = true;
      },
    });
  }
  // Heat endurance runs last, so the heat it builds up does not slow the other tests.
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
  return steps;
}

// opts.sel: tests to run instead of the picker; opts.extend: add to the current
// results instead of starting over (used to finish a grade).
async function runAll(opts = {}) {
  if (state.running || state.liveRunning || !state.device) return;
  const sel = opts.sel || selection();
  const extend = !!(opts.extend && state.R && !state.shared);
  // Live test results (camera, motion, location) belong to this device and stay.
  const keepLive = state.R?.live && !state.shared ? state.R.live : {};
  const keepMcu = state.R?.mcu && !state.shared ? state.R.mcu : null;
  const R = extend ? state.R : { device: state.device, quick: sel.quick, vision: {}, audio: {}, llm: [], vlm: [], live: keepLive, mcu: keepMcu, errors: [], hidden: document.hidden };
  if (extend) { R.errors ||= []; R.hidden = R.hidden || document.hidden; }
  state.mic = {};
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
  for (const c of document.querySelectorAll('.tests input, .tests select, .tests .mode, .live-start')) c.disabled = true;
  notice('warn.keepOpen', null, 'info');
  if (!state.device.coi && (sel.cls || sel.det || sel.pose || sel.seg || sel.audio || sel.llm || sel.vlm)) notice('warn.noCoi', null, 'warn');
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
    for (const c of document.querySelectorAll('.tests input, .tests select, .tests .mode, .live-start')) c.disabled = c.dataset.unsupported === '1';
    setProgress(null);
    if (state.stop) lcdStatus(t('lcd.stopped'));
    else lcdDone(R);
    lcdVerdict(R);
    updateMeta();
    renderResults();
    ui.share.hidden = false;
    updateStorage();
    refreshReadiness();
    chatModelOptions();
    if (!state.stop) $('#results').scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth', block: 'start' });
  }
}

function stopAll() {
  state.chatEnd?.();
  state.liveAbort?.abort();
  state.station?.stop();
  state.stop = true;
  state.abort?.abort();
  stopAllCpu();
  stopTune();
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

const CAP_GROUPS = ['base', 'vision', 'sound', 'sensor', 'language'];

function renderCapability(R) {
  const rows = capabilityMap(R, t, lang());
  if (!rows.some((r) => r.status !== 'none')) return null;
  const shared = R === state.shared;
  // Untested tasks would fill half the map after a short run: list them in one line each.
  const todo = rows.filter((r) => r.status === 'none' && r.todo === 'test');
  const todoLive = rows.filter((r) => r.status === 'none' && r.todo === 'live');
  const shown = rows.filter((r) => !r.todo || r.status !== 'none');
  const line = (head, list, how) => el('p', {}, el('strong', { text: head }), ` ${list.map((r) => r.title).join(', ')}.${shared ? '' : ` ${how}`}`);
  return el('section', { class: 'verdict', 'aria-labelledby': 'v-h' },
    el('h3', { id: 'v-h', text: t('cap.title') }),
    el('p', { class: 'hint', text: t('cap.note') }),
    CAP_GROUPS.map((g) => {
      const items = shown.filter((r) => r.group === g);
      if (!items.length) return null;
      return el('div', { class: 'cap-group' },
        el('h4', { text: t(`cap.g.${g}`) }),
        el('ul', { class: 'verdict-list' }, items.map((i) => el('li', { class: `v v-${i.status}` },
          el('span', { class: 'v-icon', 'aria-hidden': 'true', text: ICON[i.status] }),
          el('span', { class: 'v-body' },
            el('span', { class: 'v-head' },
              el('strong', { text: i.title }),
              i.basis === 'estimate' ? el('span', { class: 'v-est', text: t('cap.estimate') }) : null,
              el('span', { class: 'v-word', text: t(`v.${i.status}`) })),
            i.status === 'none' && shared ? null : el('span', { class: 'v-text', text: i.text }))))));
    }),
    todo.length || todoLive.length ? el('div', { class: 'cap-todo' },
      todo.length ? line(t('cap.todo.tests'), todo, t('cap.untested')) : null,
      todoLive.length ? line(t('cap.todo.live'), todoLive, t('cap.live.untested')) : null) : null);
}

// "3 sampai 7", "6 dan 7", "2, 4 dan 6"
function levelList(ns) {
  const consecutive = ns.every((n, i) => i === 0 || n === ns[i - 1] + 1);
  if (ns.length >= 3 && consecutive) return t('grade.range', { a: ns[0], b: ns[ns.length - 1] });
  return ns.length > 1 ? `${ns.slice(0, -1).join(', ')}${t('grade.and')}${ns[ns.length - 1]}` : String(ns[0]);
}

// Only the tests for the levels that were not tested (up to level `upto`);
// null when none of them can run here.
function continueSelection(g, upto = 7) {
  const need = new Set(g.open.filter((r) => r.n <= upto).map((r) => r.key));
  const sel = { ...selection(), det11: false, audioBig: false, gpu: false, sustain: false };
  for (const k of ['cpu', 'cls', 'det', 'pose', 'seg', 'audio', 'soundscape', 'sensor', 'llm', 'vlm', 'tune']) sel[k] = false;
  if (need.has('listenLite')) { sel.soundscape = true; sel.sensor = true; }
  if (need.has('listen')) sel.audio = true;
  if (need.has('camPeriodic') || need.has('camLive')) sel.det = true;
  if (need.has('language')) sel.llm = true;
  if (need.has('multi')) sel.vlm = true;
  for (const k of ['audio', 'det', 'llm', 'vlm']) if (ui.t[k].disabled) sel[k] = false;
  return ['soundscape', 'sensor', 'audio', 'det', 'llm', 'vlm'].some((k) => sel[k]) ? sel : null;
}

// The headline: how far up a ladder of real jobs this device gets.
function renderGrade(R) {
  if (!hasResults(R)) return null;
  const L = lang();
  const g = deviceGrade(R, t, L);
  if (!g.level) return null;
  const name = (n) => t(`grade.r.${g.rungs[n - 1].key}`);
  const cur = g.rungs[g.level - 1];
  const shared = R === state.shared;
  let next = null;
  if (!g.stop) next = t('grade.top');
  else if (g.stop.status === 'fail') next = t('grade.next.fail', { n: g.stop.n, name: name(g.stop.n), why: g.stop.why || '' });
  // A short run cannot judge the higher levels: say which, and offer to test just those.
  let todo = null;
  if (!g.complete) {
    const parts = [el('p', { class: 'grade-open', text: t('grade.openList', { list: levelList(g.open.map((r) => r.n)) }) })];
    // Levels 6 and 7 need large language-model downloads: offer the light part on its own.
    const light = g.open.some((r) => r.n <= 5);
    const heavy = g.open.some((r) => r.n >= 6);
    const steps = light && heavy ? [5, 7] : [7];
    for (const upto of shared || state.running ? [] : steps) {
      const cs = continueSelection(g, upto);
      if (!cs) continue;
      const dl = downloadBytes(cs);
      const time = fmtDur(estimateSeconds(cs));
      const btn = el('button', { type: 'button', class: `btn-agree grade-continue${upto < 7 ? ' grade-continue-light' : ''}`, text: steps.length > 1 ? t('grade.continueTo', { n: upto }) : t('grade.continue') });
      btn.addEventListener('click', () => {
        const sel = continueSelection(deviceGrade(state.R, t, lang()), upto);
        if (sel) runAll({ extend: true, sel });
      });
      parts.push(el('div', { class: 'grade-actions' }, btn,
        el('span', { class: 'hint', text: dl.bytes ? t('grade.continueMeta', { size: `${fmtBytes(dl.bytes, L)}${dl.unknown ? ' + ?' : ''}`, time })
          : dl.unknown ? t('grade.continueMetaUnknown', { time }) : t('grade.continueMetaSaved', { time }) })));
    }
    todo = el('div', { class: 'grade-todo' }, parts);
  }
  const det = bestDetFps(R);
  const stats = [];
  if (R.cpu?.mt?.gemm) stats.push(stat(t('grade.compute'), `${fmt3(R.cpu.mt.gemm.total, L)} ${t('unit.gflops')}`));
  if (R.cpu?.mt?.read) stats.push(stat(t('grade.memory'), `${fmt3(R.cpu.mt.read.total, L)} GB/s`));
  return el('section', { class: 'grade', 'aria-labelledby': 'g-h' },
    el('h3', { id: 'g-h', text: t('grade.title') }),
    el('div', { class: 'grade-head' },
      el('p', { class: 'grade-num', 'aria-hidden': 'true' }, el('span', { text: String(g.level) }), el('small', { text: `/${g.complete ? g.max : g.tested}` })),
      el('div', { class: 'grade-id' },
        el('p', { class: 'grade-name', text: name(g.level) }),
        el('p', { class: 'grade-level', text: g.complete ? t('grade.level', { n: g.level, max: g.max }) : t('grade.levelTested', { n: g.level, tested: g.tested }) }))),
    el('div', { class: 'stairs', role: 'img', 'aria-label': t('grade.aria', { n: g.level, max: g.max }) },
      g.rungs.map((r) => el('span', { class: `stair st-${r.status}${r.n === g.level ? ' st-here' : ''}`, style: { '--h': String(r.n / g.max) } },
        el('span', { class: 'stair-n', text: String(r.n) })))),
    el('p', { class: 'grade-d', text: `${t(`grade.r.${cur.key}.d`)} ${cur.why || ''}`.trim() }),
    det?.tuned ? el('p', { class: 'hint', text: t('grade.tuned', { k: det.threads }) }) : null,
    next ? el('p', { class: 'grade-next', text: next.trim() }) : null,
    todo,
    g.also.length ? el('p', { class: 'grade-also', text: t('grade.also', { list: g.also.map((r) => name(r.n).toLowerCase()).join(', ') }) }) : null,
    stats.length ? el('dl', { class: 'stats grade-stats' }, stats) : null,
    el('details', { class: 'grade-ladder' },
      el('summary', { text: t('grade.ladder') }),
      el('ol', {}, g.rungs.map((r) => el('li', { class: `rung rung-${r.status}` },
        el('strong', { text: name(r.n) }), ` (${t(`grade.st.${r.status}`)})`, r.why ? ` ${r.why}` : '')))));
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
  const NAMES = { yolo26n: 'YOLO26n', yolo11n: 'YOLO11n' };
  for (const id of ['yolo26n', 'yolo11n', 'yolo26n-pose', 'yolo26n-seg']) {
    const v = R.vision?.[id];
    if (!v) continue;
    const task = VISION_MODELS[id].task;
    const sizes = Object.values(v.sizes);
    const show = v.sizes[640] || v.sizes[320];
    const labels = show ? [...new Set(show.pred.map((p) => p.label))].join(', ') : '';
    let title, caption;
    if (task === 'pose') {
      title = t('res.pose');
      caption = show ? t('res.poseCaption', { s: show.size, n: show.pred.length }) : '';
    } else if (task === 'segment') {
      title = t('res.seg');
      caption = show ? `${t('res.segCaption', { s: show.size })} ${labels}` : '';
    } else {
      title = `${t('res.det')}, ${NAMES[id]}`;
      caption = show ? `${t('res.detCaption', { s: show.size })} ${labels}` : '';
    }
    const canvas = el('canvas', { class: 'det-canvas', role: 'img', 'aria-label': caption });
    out.push(section(title,
      el('p', { class: 'hint', text: loadLine(v) }),
      table([t('res.col.size'), t('res.col.median'), t('res.col.p90'), t('res.col.fps'), t('res.col.e2e')],
        sizes.map((s) => [`${s.size} px`, fmtMs(s.latency.median, L), fmtMs(s.latency.p90, L), fmt3(s.fps, L), fmtMs(s.endToEndMs, L)])),
      show ? el('figure', { class: 'fig' }, canvas, el('figcaption', { text: caption })) : null));
    if (show) {
      // Masks stay in memory only, so a shared report shows boxes without masks.
      const seg = task === 'segment' && R === state.R ? masksFor(id, show.size) : null;
      requestAnimationFrame(async () => {
        try {
          const img = await ensureImage();
          const css = getComputedStyle(document.documentElement);
          const v2 = (name, fb) => css.getPropertyValue(name).trim() || fb;
          const hexToRgb = (h) => { const n = parseInt(h.replace('#', ''), 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255]; };
          drawDetections(canvas, img, show.pred, {
            box: v2('--det-box', '#2F6FA3'),
            text: '#ffffff',
            pose: v2('--pose', '#D9A21B'),
            masks: [v2('--mask-1', '#2F6FA3'), v2('--mask-2', '#D9A21B'), v2('--mask-3', '#16805C')].map(hexToRgb),
          }, task, seg);
        } catch { /* image missing: the table still has the numbers */ }
      });
    }
  }
  return out;
}

function top5List(pred) {
  const L = lang();
  return el('ol', { class: 'top5' }, pred.map((p) => el('li', {},
    el('span', { text: p.label.replace(/_/g, ' ') }),
    el('span', { class: 'num', text: `${fmt(p.score * 100, L, 1)}%` }),
    el('span', { class: 'p-bar', style: { width: `${Math.max(1, Math.min(100, p.score * 100))}%` }, 'aria-hidden': 'true' }))));
}

function stat(k, v) {
  return el('div', {}, el('dt', { text: k }), el('dd', { text: v }));
}

function renderAudio(R) {
  const L = lang();
  const live = R === state.R;
  return Object.values(R.audio || {}).map((a) => {
    const pct = a.window.duty * 100;
    const hourSec = a.clip.rtf * 3600;
    const hour = hourSec < 120 ? t('dur.sec', { n: fmt(hourSec, L, hourSec < 10 ? 1 : 0) }) : t('dur.min', { n: Math.round(hourSec / 60) });
    const kids = [
      el('p', { class: 'hint', text: loadLine(a) }),
      table([t('res.audio.col.input'), t('res.col.median'), t('res.col.p90')], [
        [t('res.audio.clip'), fmtMs(a.clip.latency.median, L), fmtMs(a.clip.latency.p90, L)],
        [t('res.audio.win'), fmtMs(a.window.latency.median, L), fmtMs(a.window.latency.p90, L)],
      ]),
      el('p', { class: 'hint', text: t('res.audio.rtfNote', { x: fmt3(a.clip.rtf, L), ms: fmtMs(a.clip.rtf * 1000, L) }) }),
      el('dl', { class: 'stats' },
        stat(t('res.audio.rtf'), fmt3(a.clip.rtf, L)),
        stat(t('res.audio.duty'), `${fmt(pct, L, pct < 1 ? 2 : 1)}%`),
        stat(t('res.audio.hourLabel'), hour)),
      el('figure', { class: 'fig' },
        el('figcaption', { text: t('res.audio.caption') }),
        top5List(a.pred)),
      a.eco?.length ? el('p', { class: 'hint', text: t('res.audio.eco', { list: a.eco.map((e) => e.label).join(', ') }) }) : null,
    ];
    if (live && !state.running && navigator.mediaDevices?.getUserMedia) {
      const out = el('div', { class: 'mic-out', 'aria-live': 'polite' });
      const prev = state.mic[a.id];
      if (prev?.error) out.append(el('p', { class: 'notice error', text: t('res.audio.micError', { msg: prev.error }) }));
      else if (prev) out.append(el('p', { class: 'hint', text: t('res.audio.micResult', { ms: fmtMs(prev.ms, L) }) }), top5List(prev.pred));
      const btn = el('button', { type: 'button', class: 'btn-quiet mic-btn', text: t('res.audio.mic') });
      const slot = el('div', { class: 'consent-slot' });
      const record = async () => {
        btn.hidden = false;
        btn.disabled = true;
        try {
          const samples = await recordMic(5, (f) => { btn.textContent = t('res.audio.recording', { pct: Math.round(f * 100) }); });
          state.mic[a.id] = await classifySamples(a.id, samples, a.threads);
        } catch (e) {
          state.mic[a.id] = { error: e?.name === 'NotAllowedError' ? t('live.err.denied') : errText(e) };
        }
        renderResults();
      };
      btn.addEventListener('click', () => {
        btn.hidden = true;
        slot.replaceChildren(consentBox(['live.mic.c1', 'live.mic.c2', 'live.mic.c3'], record, () => { btn.hidden = false; btn.focus(); }));
      });
      kids.push(el('div', { class: 'mic' }, btn, slot, el('p', { class: 'hint', text: t('res.mic.note') }), out));
    }
    return section(t('res.audio', { name: a.name }), ...kids);
  });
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

function renderVlm(R) {
  const L = lang();
  return (R.vlm || []).map((v) => section(t('res.vlm', { name: `${v.name} ${v.quant}` }),
    el('dl', { class: 'stats' },
      stat(t('res.vlm.total'), Number.isFinite(v.totalMs) ? `${fmt(v.totalMs / 1000, L, 1)} s` : '?'),
      stat(t('res.vlm.prompt'), Number.isFinite(v.promptMs) ? `${fmt(v.promptMs / 1000, L, 1)} s` : '?'),
      stat(t('res.vlm.speed'), Number.isFinite(v.tg) ? `${fmt3(v.tg, L)} ${t('unit.tps')}` : '?'),
      stat(t('res.llm.load'), fmtMs(v.loadMs, L))),
    el('figure', { class: 'sample' },
      el('figcaption', {}, el('strong', { text: t('res.vlm.answer') }), el('span', { text: `${t('res.vlm.question')}: ${v.question}` })),
      el('blockquote', { text: v.caption || '?' }))));
}

function renderSensorAi(R) {
  const S = R.sensorAi;
  if (!S?.har) return null;
  const L = lang();
  const h = S.har;
  const us = (v) => (v >= 1000 ? fmtMs(v / 1000, L) : `${fmt(v, L, v < 10 ? 1 : 0)} µs`);
  const pct = h.duty * 100;
  return section(t('res.sensor'),
    el('p', { class: 'hint', text: t('res.sensor.note', { f: h.features, trees: h.trees, depth: h.maxDepth }) }),
    table([t('res.col.test'), t('res.col.value')], [
      [t('res.sensor.feat'), us(h.featUs)],
      [t('res.sensor.infer'), us(h.inferUs)],
      [t('res.sensor.steps'), us(h.stepUs)],
      [t('res.sensor.train', { n: h.trainWindows }), fmtMs(h.trainMs, L)],
      [t('res.sensor.duty'), `${fmt(pct, L, pct < 0.01 ? 4 : pct < 1 ? 3 : 1)}%`],
      [t('res.sensor.acc'), `${fmt(h.accSynthetic * 100, L, 0)}%`],
      [t('res.sensor.gps', { n: fmt(S.gps.points, L, 0) }), fmtMs(S.gps.kalmanMs + S.gps.dpMs, L)],
    ]));
}

// One sentence per live result, for the card and the results section.
function liveText(key, r) {
  const L = lang();
  if (!r) return '';
  if (!r.ok) {
    const k = { denied: 'denied', nodata: 'nodata', unavailable: 'unavailable', timeout: 'timeout', unsupported: 'unsupported' }[r.error];
    return k ? t(`live.err.${k}`) : t('live.err.other', { msg: r.message || r.error || '?' });
  }
  if (key === 'camera') {
    return t('live.cam.res', {
      fps: Number.isFinite(r.fps) ? fmt3(r.fps, L) : '?', w: r.width, h: r.height, s: r.size,
      inf: r.infer ? fmtMs(r.infer.median, L) : '?', loop: r.loop ? fmtMs(r.loop.median, L) : '?', ids: r.ids,
    }) + (/-int8$/.test(r.model || '') ? ` ${t('live.cam.int8')}` : '');
  }
  if (key === 'motion') {
    return t('live.motion.res', {
      hz: fmt(r.hz, L, 0), iv: fmtMs(r.intervalMs, L), gyro: r.gyro ? t('live.yes') : t('live.no'),
      noise: r.noise != null ? fmt(r.noise, L, 3) : '?', steps: r.steps,
    });
  }
  if (key === 'station') return stationText(r);
  if (key === 'chat') {
    return t('live.chat.res', { name: r.name, tg: Number.isFinite(r.tg) ? fmt3(r.tg, L) : '?', ttft: r.ttftMs != null ? fmtMs(r.ttftMs, L) : '?', n: r.turns, threads: r.threads || '?' });
  }
  if (key === 'gps') {
    return t('live.gps.res', {
      s: fmt(r.ttffMs / 1000, L, 1), m: fmt(r.accMedian, L, 0), best: fmt(r.accBest, L, 0), n: r.fixes,
      wander: r.wanderM != null ? fmt(r.wanderM, L, 1) : '?', alt: r.altitude ? t('live.yes') : t('live.no'), spd: r.speed ? t('live.yes') : t('live.no'),
    });
  }
  return '';
}

const LIVE_TITLES = { station: 'live.station', camera: 'live.cam', chat: 'live.chat', motion: 'live.motion', gps: 'live.gps' };

function renderLive(R) {
  const keys = Object.keys(R.live || {}).filter((k) => LIVE_TITLES[k]);
  if (!keys.length) return null;
  return section(t('res.live'),
    el('ul', { class: 'facts live-facts' }, keys.map((k) => el('li', {}, el('strong', { text: `${t(LIVE_TITLES[k])}: ` }), liveText(k, R.live[k])))));
}

// A short "before you start" panel. onAgree runs inside the click, so a
// permission request it makes still counts as started by the visitor.
function consentBox(keys, onAgree, onCancel) {
  const agree = el('button', { type: 'button', class: 'btn-agree', text: t('live.agree') });
  const cancel = el('button', { type: 'button', class: 'btn-quiet', text: t('live.cancel') });
  const box = el('div', { class: 'consent', role: 'group', 'aria-label': t('live.before') },
    el('p', { class: 'consent-h', text: t('live.before') }),
    el('ul', {}, keys.map((k) => el('li', { text: t(k) }))),
    el('div', { class: 'consent-actions' }, agree, cancel));
  agree.addEventListener('click', () => { box.remove(); onAgree(); });
  cancel.addEventListener('click', () => { box.remove(); onCancel?.(); });
  requestAnimationFrame(() => agree.focus());
  return box;
}

const CONSENT = {
  station: ['live.station.c1', 'live.station.c2', 'live.station.c3'],
  mcu: ['live.mcu.c1', 'live.mcu.c2', 'live.mcu.c3'],
  camera: ['live.cam.c1', 'live.cam.c2', 'live.cam.c3', 'live.cam.c4'],
  motion: ['live.motion.c1', 'live.motion.c2', 'live.motion.c3'],
  gps: ['live.gps.c1', 'live.gps.c2', 'live.gps.c3'],
  chat: ['live.chat.c1', 'live.chat.c2', 'live.chat.c3'],
};

function liveEls(card) {
  return {
    start: card.querySelector('.live-start'), stop: card.querySelector('.live-stop'), slot: card.querySelector('.consent-slot'),
    status: card.querySelector('.live-status'), result: card.querySelector('.live-result'), view: card.querySelector('.live-view'),
    video: card.querySelector('.live-video'), canvas: card.querySelector('.live-canvas'),
  };
}

function setLiveButtons() {
  for (const b of document.querySelectorAll('.live-start')) b.disabled = state.running || !!state.liveRunning || b.dataset.unsupported === '1';
  if (!state.running) updateMeta();
}

function ensureOwnResults() {
  if (state.shared) closeShared();
  if (!state.R) state.R = { device: state.device, quick: ui.o.quick.checked, vision: {}, audio: {}, llm: [], vlm: [], live: {}, errors: [], hidden: false };
  if (!state.R.live) state.R.live = {};
  return state.R;
}

async function runLive(key, card) {
  const e = liveEls(card);
  if (state.running || state.liveRunning) { e.status.textContent = t('live.busy'); return; }
  // The motion permission request (iOS, newer Chrome) must be the first thing after the tap.
  const motionPerm = key === 'motion' ? requestMotionPermission() : null;
  state.liveRunning = key;
  setLiveButtons();
  const ac = new AbortController();
  state.liveAbort = ac;
  e.start.hidden = true;
  e.stop.hidden = false;
  e.stop.onclick = () => ac.abort();
  e.result.textContent = '';
  const L = lang();
  let res;
  try {
    if (!self.isSecureContext) throw Object.assign(new Error('insecure'), { name: 'SecurityError' });
    if (key === 'motion') {
      if ((await motionPerm) !== 'granted') res = { ok: false, error: 'denied' };
      else {
        res = await runMotionLive({
          seconds: 10, signal: ac.signal,
          onTick: ({ elapsed, moving, steps }) => {
            e.status.textContent = elapsed < 2
              ? t('live.motion.hold', { s: Math.ceil(2 - elapsed) })
              : t('live.motion.move', { s: Math.max(0, Math.ceil(10 - elapsed)), state: moving ? t('live.motion.moving') : t('live.motion.still'), steps });
          },
        });
      }
    } else if (key === 'gps') {
      res = await runGpsLive({
        seconds: 15, maxWait: 40, signal: ac.signal,
        onTick: ({ elapsed, fixes, acc }) => {
          e.status.textContent = fixes ? t('live.gps.fix', { n: fixes, m: fmt(acc, L, 0) }) : t('live.gps.wait', { s: Math.round(elapsed) });
        },
      });
    } else if (key === 'camera') {
      e.view.hidden = false;
      const css = getComputedStyle(document.documentElement);
      res = await runCameraLive({
        video: e.video, canvas: e.canvas, seconds: 15, signal: ac.signal,
        threads: state.device?.coi ? ortThreads() : 1,
        size: state.profile?.det?.track || 320,
        model: chosenModel('det', state.profile),
        colors: { box: css.getPropertyValue('--det-box').trim() || '#2F6FA3', text: '#ffffff' },
        onStatus: (s) => { e.status.textContent = s === 'camera' ? t('live.cam.opening') : s === 'model' ? t('live.cam.loading') : ''; },
        onTick: ({ fps, tracks, ids }) => {
          e.status.textContent = fps == null ? t('live.cam.warm', { n: tracks }) : t('live.cam.running', { fps: fmt3(fps, L), n: tracks, ids });
        },
      });
      state.cached.vision[chosenModel('det', state.profile)] = true;
      state.cached.ort = true;
    }
  } catch (err) {
    const n = err?.name;
    res = {
      ok: false,
      error: n === 'NotAllowedError' || n === 'SecurityError' || n === 'PermissionDeniedError' ? 'denied'
        : n === 'NotFoundError' || n === 'OverconstrainedError' || n === 'NotReadableError' ? 'unavailable' : 'other',
      message: errText(err),
    };
    console.warn('[pct] live', key, err);
  }
  const R = ensureOwnResults();
  R.live[key] = res;
  e.status.textContent = '';
  e.result.textContent = liveText(key, res);
  e.result.classList.toggle('bad', !res.ok);
  e.start.hidden = false;
  e.start.textContent = t('live.again');
  e.stop.hidden = true;
  state.liveRunning = null;
  state.liveAbort = null;
  setLiveButtons();
  lcdVerdict(R);
  lcdDone(R);
  renderResults();
  ui.share.hidden = false;
}

function setupLive() {
  for (const card of document.querySelectorAll('.live-card')) {
    const key = card.dataset.live;
    const e = liveEls(card);
    card.addEventListener('toggle', () => { if (!card.open && state.liveRunning === key) card.open = true; });
    e.start.addEventListener('click', () => {
      if (state.running || state.liveRunning) { e.status.textContent = t('live.busy'); return; }
      e.start.hidden = true;
      e.status.textContent = '';
      const go = key === 'station' ? () => runStation(card) : key === 'mcu' ? () => runMcu(card) : key === 'chat' ? () => runChat(card) : () => runLive(key, card);
      e.slot.replaceChildren(consentBox(CONSENT[key], go, () => { e.start.hidden = false; e.start.focus(); }));
    });
  }
  setupStationTools();
  if (!serialSupported()) {
    const e = liveEls(document.querySelector('.live-card[data-live="mcu"]'));
    e.start.disabled = true;
    e.start.dataset.unsupported = '1';
    e.status.textContent = t('live.mcu.unsupported');
  }
}

// ------------------------------------------------------------------ listening station
function stationText(r) {
  if (!r) return '';
  const L = lang();
  const mins = r.hours * 60;
  const dur = mins < 1 ? t('live.station.underMinute') : r.hours < 1 ? t('live.station.minutes', { n: Math.round(mins) }) : t('live.station.hours', { n: fmt(r.hours, L, r.hours < 10 ? 1 : 0) });
  const vars = { n: r.entries, dur, gaps: r.gaps, ms: r.medianMs != null ? fmtMs(r.medianMs, L) : '?' };
  let s;
  if (Number.isFinite(r.drainPerHour)) s = t('live.station.summary', { ...vars, drain: fmt(r.drainPerHour, L, 1) });
  else if (r.battState === 'charging') s = t('live.station.summaryCharging', vars);
  else if (r.battState === 'short') s = t('live.station.summaryShort', vars);
  else s = t('live.station.summaryNoBatt', vars);
  const eco = Object.entries(r.eco || {}).sort((a, b) => b[1] - a[1]).slice(0, 5).map(([k, v]) => `${k} (${v})`);
  if (eco.length) s += t('live.station.eco', { list: eco.join(', ') });
  if (/-int8$/.test(r.model || '')) s += ` ${t('live.station.int8')}`;
  return s;
}

function lastSession(log) {
  let i = log.length - 1;
  while (i >= 0 && log[i].type !== 'start') i--;
  return i >= 0 ? log.slice(i) : log;
}

function stationCard() { return document.querySelector('.live-card[data-live="station"]'); }

function everyText(sec) {
  return sec >= 60 && sec % 60 === 0 ? t('live.station.everyMin', { n: sec / 60 }) : t('live.station.every', { n: sec });
}

// A black screen for long station runs. The screen has to stay on (a phone
// pauses pages with the screen off), but on OLED screens black pixels draw
// almost no power. The small note moves now and then so nothing burns in.
function darkScreen(st) {
  if (state.dark) return;
  const note = el('p', { class: 'dark-note' });
  const box = el('div', { class: 'dark-screen', role: 'dialog', 'aria-modal': 'true', 'aria-label': t('live.station.darkLabel'), tabindex: '-1' }, note);
  const update = () => {
    note.textContent = t('live.station.darkNote', { n: lastSession(st.log).filter((y) => y.type === 'entry').length });
    note.style.left = `${5 + Math.random() * 35}%`;
    note.style.top = `${8 + Math.random() * 70}%`;
  };
  let lastTap = 0;
  const onKey = (ev) => { if (ev.key === 'Escape') close(); };
  const timer = setInterval(update, 20000);
  function close() {
    clearInterval(timer);
    document.removeEventListener('keydown', onKey);
    box.remove();
    state.dark = null;
    if (document.fullscreenElement) document.exitFullscreen?.().catch(() => undefined);
    stationCard().querySelector('.st-dark')?.focus();
  }
  box.addEventListener('click', () => { const now = Date.now(); if (now - lastTap < 600) close(); lastTap = now; });
  document.addEventListener('keydown', onKey);
  update();
  document.body.append(box);
  box.focus();
  document.documentElement.requestFullscreen?.().catch(() => undefined);
  state.dark = { close, update };
}

// Ask the service worker which shell version it has and what is missing.
function askShell() {
  const ctl = navigator.serviceWorker?.controller;
  if (!ctl) return Promise.resolve(null);
  return new Promise((resolve) => {
    const onMsg = (e) => {
      if (e.data?.type !== 'pct-shell-check') return;
      navigator.serviceWorker.removeEventListener('message', onMsg);
      resolve(e.data);
    };
    navigator.serviceWorker.addEventListener('message', onMsg);
    ctl.postMessage({ type: 'pct-shell-check' });
    setTimeout(() => { navigator.serviceWorker.removeEventListener('message', onMsg); resolve(null); }, 3000);
  });
}

// Can the page, and the chosen station mode, run without a network?
async function offlineReadiness() {
  const out = { sw: false, shell: false, kernels: false, model: false };
  if (navigator.serviceWorker?.controller) {
    out.sw = true;
    const reply = await askShell();
    out.shell = !!reply && !reply.missing.length;
  }
  const w = state.device?.wasm || {};
  const kern = ['scalar', w.simd && 'simd', w.relaxedSimd && 'relaxed'].filter(Boolean).map((v) => `wasm/kernels-${v}.wasm`);
  out.kernels = (await Promise.all(kern.map((u) => isCached(u)))).every(Boolean);
  const modelFiles = ['vendor/ort/ort.wasm.min.mjs', 'vendor/ort/ort-wasm-simd-threaded.mjs', 'vendor/ort/ort-wasm-simd-threaded.wasm', AUDIO_MODELS[chosenModel('sound', state.profile)].file, 'models/audioset.labels.json'];
  out.model = (await Promise.all(modelFiles.map((u) => isCached(u)))).every(Boolean);
  return out;
}

async function refreshReadiness() {
  const r = await offlineReadiness();
  state.offline = r;
  const page = r.sw && r.shell;
  $('#offlineState').textContent = !page ? t('offline.noPage') : t('offline.page', { lite: t(r.kernels ? 'offline.yes' : 'offline.liteNo') });
  const mode = $('#st-mode').value;
  stationCard().querySelector('.st-ready').textContent = !page ? t('offline.noPage') : mode === 'model' && !r.model ? t('offline.station.model') : t('offline.station.ok');
}

function refreshStationTools() {
  const card = stationCard();
  const log = loadLog();
  const tools = card.querySelector('.station-tools');
  tools.hidden = !log.length;
  card.querySelector('.st-saved').textContent = log.length ? t('live.station.saved', { n: log.length }) : '';
  const e = liveEls(card);
  if (!state.station && log.length && !e.result.textContent) {
    const sum = summarizeLog(lastSession(log));
    if (sum) e.result.textContent = stationText(sum);
  }
}

function setupStationTools() {
  const card = stationCard();
  card.querySelector('.st-export').addEventListener('click', () => {
    const blob = new Blob([logToCsv(loadLog())], { type: 'text/csv' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `permacomptest-station-${new Date().toISOString().slice(0, 16).replace(/[:T]/g, '-')}.csv`;
    document.body.append(a);
    a.click();
    setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
  });
  const clearBtn = card.querySelector('.st-clear');
  clearBtn.addEventListener('click', () => {
    if (clearBtn.dataset.armed !== '1') {
      clearBtn.dataset.armed = '1';
      clearBtn.textContent = t('live.station.clearConfirm');
      setTimeout(() => { clearBtn.dataset.armed = ''; clearBtn.textContent = t('live.station.clear'); }, 4000);
      return;
    }
    clearBtn.dataset.armed = '';
    clearBtn.textContent = t('live.station.clear');
    clearLog();
    liveEls(card).result.textContent = t('live.station.cleared');
    refreshStationTools();
  });
  refreshStationTools();
}

function stationOptionsText() {
  for (const o of document.querySelectorAll('#st-interval option')) {
    const n = Number(o.value);
    o.textContent = n >= 60 && n % 60 === 0 ? t('live.station.everyMin', { n: n / 60 }) : t('live.station.every', { n });
  }
}

function renderStationLog(card, log) {
  const box = card.querySelector('.station-log');
  const rows = log.filter((x) => x.type === 'entry').slice(-8).reverse();
  box.hidden = !rows.length;
  if (!rows.length) return;
  const L = lang();
  box.replaceChildren(table(
    [t('live.station.col.time'), 'NDSI', 'ACI', t('live.station.col.label'), t('live.station.col.batt')],
    rows.map((x) => [
      new Date(x.t).toLocaleTimeString(L === 'id' ? 'id-ID' : 'en-GB', { hour: '2-digit', minute: '2-digit', second: '2-digit' }),
      fmt(x.ndsi, L, 2), fmt(x.aci, L, 0), x.top ? `${x.top} ${fmt(x.topScore * 100, L, 0)}%` : '', x.batt != null ? `${x.batt}%` : '',
    ])));
}

async function runStation(card) {
  const e = liveEls(card);
  if (state.running || state.liveRunning) { e.status.textContent = t('live.busy'); return; }
  const mode = $('#st-mode').value;
  const interval = Number($('#st-interval').value) || 60;
  const adaptive = $('#st-adaptive').checked;
  const L = lang();
  const st = new ListeningStation({
    mode, intervalSec: interval, windowSec: 5, adaptive,
    threads: state.device?.coi ? ortThreads() : 1,
    model: chosenModel('sound', state.profile),
    onEntry: (x) => {
      if (x.type === 'gap') { e.status.textContent = t('live.station.gap', { s: x.gapSec }); return; }
      if (x.type === 'adapt') { e.status.textContent = t(`live.station.adapt${x.level}`, { every: everyText(x.interval) }); return; }
      state.dark?.update();
      const label = x.top ? `, ${x.top}` : '';
      e.status.textContent = t('live.station.status', {
        since: new Date(st.started).toLocaleTimeString(L === 'id' ? 'id-ID' : 'en-GB', { hour: '2-digit', minute: '2-digit' }),
        n: lastSession(st.log).filter((y) => y.type === 'entry').length, ndsi: fmt(x.ndsi, L, 2), label,
      });
      renderStationLog(card, lastSession(st.log));
    },
    onStatus: (s, err) => { if (s === 'error') console.warn('[pct] station', err); },
  });
  state.liveRunning = 'station';
  state.station = st;
  setLiveButtons();
  e.start.hidden = true;
  e.result.textContent = '';
  for (const c of card.querySelectorAll('.live-opts select, .live-opts input')) c.disabled = true;
  const darkBtn = card.querySelector('.st-dark');
  const darkHint = card.querySelector('.st-dark-hint');
  darkBtn.onclick = () => darkScreen(st);
  const finish = async (err) => {
    state.dark?.close();
    darkBtn.hidden = true;
    darkHint.hidden = true;
    await st.stop();
    const sum = summarizeLog(lastSession(st.log));
    const R = ensureOwnResults();
    if (err) R.live.station = { ok: false, error: err };
    else if (sum) R.live.station = { ok: true, mode, interval, ...(mode === 'model' ? { model: st.model } : {}), ...sum };
    e.status.textContent = '';
    e.result.textContent = err ? liveText('station', R.live.station) : stationText(sum ? R.live.station : null);
    e.start.hidden = false;
    e.start.textContent = t('live.again');
    e.stop.hidden = true;
    for (const c of card.querySelectorAll('.live-opts select, .live-opts input')) c.disabled = false;
    state.station = null;
    state.liveRunning = null;
    setLiveButtons();
    refreshStationTools();
    lcdVerdict(R);
    renderResults();
    ui.share.hidden = false;
  };
  e.stop.hidden = false;
  e.stop.onclick = () => finish(null);
  try {
    await st.start();
    e.status.textContent = t('live.station.waiting', { s: interval });
    darkBtn.hidden = false;
    darkHint.hidden = false;
  } catch (err) {
    const n = err?.name;
    await finish(n === 'NotAllowedError' || n === 'SecurityError' ? 'denied' : n === 'NotFoundError' ? 'unavailable' : 'other');
  }
}

// ------------------------------------------------------------------ live chat
function chatCard() { return document.querySelector('.live-card[data-live="chat"]'); }

// Models in the chat picker, with the suggested one chosen unless the visitor picked.
function chatModelOptions() {
  const sel = $('#chat-model');
  if (!sel || state.liveRunning === 'chat') return;
  const R = state.R || { device: state.device };
  const est = chatEstimates(R);
  const rec = recommendChatModel(R);
  const L = lang();
  const opts = est.map((e) => {
    const bits = [fmtBytes(e.model.bytes, L)];
    if (state.cached.llm?.[e.model.id]) bits.push(t('live.chat.saved'));
    if (!e.ram) bits.push(t('live.chat.tooBig'));
    return new Option(`${e.model.name} (${bits.join(', ')})${e.model.id === rec.model.id ? ` ${t('live.chat.recommended')}` : ''}`, e.model.id);
  });
  const custom = selectedLlmModel();
  if (custom.id === 'custom') opts.push(new Option(t('live.chat.custom', { name: custom.name }), 'custom'));
  const keep = sel.dataset.touched === '1' ? sel.value : null;
  sel.replaceChildren(...opts);
  sel.value = keep && [...sel.options].some((o) => o.value === keep) ? keep : rec.model.id;
  chatWhy();
}

function chatWhy() {
  const sel = $('#chat-model');
  const R = state.R || { device: state.device };
  const e = chatEstimates(R).find((x) => x.model.id === sel.value);
  const L = lang();
  let text;
  if (sel.value === 'custom') text = t('live.chat.why.custom');
  else if (e?.tg != null) text = t(`live.chat.why.${e.basis}`, { tg: fmt3(e.tg, L), ref: e.ref || '' });
  else text = t('live.chat.why.none');
  if (e && !e.ram) text += ` ${t('live.chat.ramWarn')}`;
  chatCard().querySelector('.chat-why').textContent = text;
}

async function runChat(card) {
  const e = liveEls(card);
  if (state.running || state.liveRunning) { e.status.textContent = t('live.busy'); e.start.hidden = false; return; }
  const pick = $('#chat-model').value;
  const model = pick === 'custom' ? selectedLlmModel() : (LLM_MODELS.find((m) => m.id === pick) || LLM_MODELS[0]);
  const L = lang();
  const box = card.querySelector('.chat');
  const log = card.querySelector('.chat-log');
  const form = card.querySelector('.chat-form');
  const input = card.querySelector('.chat-input');
  const send = card.querySelector('.chat-send');
  const halt = card.querySelector('.chat-halt');
  const ideas = card.querySelector('.chat-ideas');
  const session = new ChatSession({ model, threads: state.device?.coi ? llmThreads() : 1, lang: L });
  let ac = null;
  let done = false;
  state.liveRunning = 'chat';
  setLiveButtons();
  e.start.hidden = true;
  e.result.textContent = '';
  log.replaceChildren();
  form.hidden = false;
  $('#chat-model').disabled = true;

  const finish = async (err) => {
    if (done) return;
    done = true;
    ac?.abort();
    state.chatEnd = null;
    const sum = err ? { ok: false, error: 'other', message: errText(err), id: model.id, name: model.name } : session.summary();
    await session.close();
    form.hidden = true;
    ideas.replaceChildren();
    e.status.textContent = '';
    e.stop.hidden = true;
    e.start.hidden = false;
    e.start.textContent = t('live.again');
    $('#chat-model').disabled = false;
    state.liveRunning = null;
    setLiveButtons();
    if (!err && !session.turns.length) {
      box.hidden = true;
      e.result.textContent = t('live.chat.noTurns');
      return;
    }
    const R = ensureOwnResults();
    R.live.chat = sum;
    e.result.textContent = liveText('chat', sum);
    e.result.classList.toggle('bad', !sum.ok);
    chatModelOptions();
    lcdVerdict(R);
    lcdDone(R);
    renderResults();
    ui.share.hidden = false;
  };
  state.chatEnd = () => finish(null);
  e.stop.hidden = false;
  e.stop.onclick = () => finish(null);

  try {
    await session.load({
      onProgress: (got, total) => {
        e.status.textContent = total && got < total ? t('live.chat.download', { name: model.name, pct: Math.round((got / total) * 100) }) : t('live.chat.loading', { name: model.name });
      },
    });
  } catch (err) {
    console.warn('[pct] chat', err);
    await finish(err);
    return;
  }
  if (model.id !== 'custom') state.cached.llm[model.id] = true;
  state.cached.wllama = true;
  e.status.textContent = t('live.chat.ready', { name: model.name, threads: session.threadsUsed, s: fmt(session.loadMs / 1000, L, 1) });
  box.hidden = false;
  ideas.replaceChildren(...[1, 2, 3].map((i) => el('button', {
    type: 'button', class: 'btn-quiet chat-idea', text: t(`live.chat.idea${i}`),
    onclick: () => { input.value = t(`live.chat.idea${i}`); form.requestSubmit(); },
  })));
  input.onkeydown = (ev) => {
    if (ev.key === 'Enter' && !ev.shiftKey && !ev.isComposing) { ev.preventDefault(); form.requestSubmit(); }
  };
  form.onsubmit = async (ev) => {
    ev.preventDefault();
    const q = input.value.trim();
    if (!q || session.busy || done) return;
    input.value = '';
    const answer = el('span', { class: 'chat-text' });
    const meta = el('p', { class: 'hint chat-meta', text: t('live.chat.thinking') });
    log.append(el('li', { class: 'chat-turn' },
      el('p', { class: 'chat-q' }, el('strong', { text: t('live.chat.you') }), ' ', q),
      el('p', { class: 'chat-a' }, el('strong', { text: model.name }), ' ', answer),
      meta));
    session.busy = true;
    send.disabled = true;
    halt.hidden = false;
    ac = new AbortController();
    halt.onclick = () => ac?.abort();
    try {
      const r = await session.ask(q, { signal: ac.signal, onText: (txt) => { answer.textContent = txt; } });
      if (!r.text) answer.textContent = t('live.chat.empty');
      meta.textContent = `${t('live.chat.meta', { n: r.tokens, tps: Number.isFinite(r.tps) ? fmt3(r.tps, L) : '?', ttft: r.ttftMs != null ? fmtMs(r.ttftMs, L) : '?' })}${r.stopped ? ` ${t('live.chat.stopped')}` : ''}`;
    } catch (err) {
      meta.textContent = t('live.chat.fail', { msg: errText(err) });
    }
    session.busy = false;
    send.disabled = false;
    halt.hidden = true;
    ac = null;
    if (done) return;
    const sum = session.summary();
    e.status.textContent = t('live.chat.status', { n: sum.turns, tg: Number.isFinite(sum.tg) ? fmt3(sum.tg, L) : '?' });
    input.focus();
  };
  input.focus();
}

// ------------------------------------------------------------------ microcontroller board
async function runMcu(card) {
  const e = liveEls(card);
  if (state.running || state.liveRunning) { e.status.textContent = t('live.busy'); return; }
  state.liveRunning = 'mcu';
  setLiveButtons();
  const ac = new AbortController();
  state.liveAbort = ac;
  e.start.hidden = true;
  e.stop.hidden = false;
  e.stop.onclick = () => ac.abort();
  e.result.textContent = '';
  let res = null;
  let n = 0;
  try {
    res = await readBoard({
      seconds: 60, signal: ac.signal,
      onMessage: (_m, s) => { n++; e.status.textContent = t('live.mcu.reading', { n, s: Math.round(s) }); },
    });
  } catch (err) {
    if (err?.name !== 'NotFoundError') e.result.textContent = t('live.err.other', { msg: errText(err) });
    console.warn('[pct] board', err);
  }
  if (res) {
    if (!res.bench.length && !res.models.length && !res.board) e.result.textContent = t('live.mcu.none');
    else {
      const R = ensureOwnResults();
      R.mcu = res;
      const L = lang();
      e.result.textContent = t('live.mcu.res', {
        board: res.board?.name || '?', n: res.bench.length, m: res.models.length,
        power: res.power?.mW != null ? t('live.mcu.power', { mw: fmt(res.power.mW, L, 0) }) : '',
      });
      renderResults();
      ui.share.hidden = false;
    }
  }
  e.status.textContent = '';
  e.start.hidden = false;
  e.stop.hidden = true;
  state.liveRunning = null;
  state.liveAbort = null;
  setLiveButtons();
}

function renderSoundscape(R) {
  const s = R.soundscape;
  if (!s) return null;
  const L = lang();
  const pct = s.duty * 100;
  return section(t('res.soundscape'),
    el('p', { class: 'hint', text: t('res.soundscape.note') }),
    el('dl', { class: 'stats' },
      stat(t('res.soundscape.time'), fmtMs(s.latency.median, L)),
      stat(t('res.soundscape.duty'), `${fmt(pct, L, pct < 1 ? 2 : 1)}%`)),
    table([t('res.col.test'), 'NDSI', 'ACI'], [
      [t('res.soundscape.birds'), fmt(s.birds.ndsi, L, 2), fmt(s.birds.aci, L, 0)],
      [t('res.soundscape.noise'), fmt(s.noise.ndsi, L, 2), fmt(s.noise.aci, L, 0)],
    ]));
}

function renderRoles(R) {
  const rows = capabilityMap(R, t, lang());
  if (!rows.some((r) => r.status !== 'none' && r.key !== 'cpu')) return null;
  const { roles, avoid } = secondLife(R, t, lang());
  return el('section', { class: 'res roles', 'aria-labelledby': 'role-h' },
    el('h3', { id: 'role-h', text: t('role.title') }),
    el('p', { class: 'hint', text: t('role.note') }),
    el('ol', { class: 'role-list' }, roles.map((r) => el('li', { class: `role role-${r.key}` },
      el('strong', { text: t(`role.${r.key}`) }), el('span', { text: r.why })))),
    avoid.length ? el('div', { class: 'avoid' },
      el('h4', { text: t('avoid.title') }),
      el('ul', {}, avoid.map((a) => el('li', { text: a.why })))) : null);
}

// Setel: the recipe, with the numbers behind it and buttons to use it.
function renderTune(R) {
  const T = R.tune;
  if (!T) return null;
  const L = lang();
  const shared = R === state.shared;
  const rec = recipe(R, ortThreads());
  const thr = (n) => (n === 1 ? t('tune.thread1') : t('tune.threads', { n }));
  const est = (v) => (v?.basis === 'estimate' ? ` (${t('tune.estimated')})` : '');
  const rows = [];
  if (T.ort?.error) rows.push([t('tune.ort'), thr(rec.threads.ort), t('tune.ortError')]);
  else {
    const g = { ms: fmtMs(T.ort.best.ms, L), def: fmtMs(T.ort.defMs, L), k: T.ort.def };
    let why = T.ort.best.k === T.ort.def ? t('tune.ortSame', { ms: g.ms })
      : T.ort.gain >= 2 ? t('tune.ortGainX', { ...g, x: fmt(T.ort.gain, L, 1) })
        : t('tune.ortGain', { ...g, pct: Math.round((T.ort.gain - 1) * 100) });
    // The lesson of the curve, when it shows: more cores can be much slower.
    const all = T.ort.rows.find((r) => r.k === T.curves.threads);
    if (all && all.k !== T.ort.best.k && all.k !== T.ort.def && all.ms >= 1.3 * T.ort.best.ms) {
      why += ` ${t('tune.ortAll', { n: all.k, ms: fmtMs(all.ms, L), x: fmt(all.ms / T.ort.best.ms, L, 1) })}`;
    }
    rows.push([t('tune.ort'), thr(rec.threads.ort), why]);
  }
  rows.push([t('tune.llm'), thr(rec.threads.llm), t(rec.threads.llmBasis === 'estimate' ? 'tune.llmEst' : 'tune.llmDefault')]);
  if (rec.threads.long) rows.push([t('tune.long'), thr(rec.threads.long), t('tune.longWhy', { pct: Math.round(R.sustain.ratio * 100) })]);
  if (!T.ort?.error) {
    const det = (key, v, text) => rows.push([t(`tune.det.${key}`), v ? `${v.size} px` : t('tune.none'), v ? `${text(v)}${est(v)}` : t(`tune.det.${key}.none`)]);
    det('track', rec.det.track, (v) => t('tune.fps', { fps: fmt3(v.fps, L) }));
    det('count', rec.det.count, (v) => t('tune.fps', { fps: fmt3(v.fps, L) }));
    det('trap', rec.det.trap, (v) => t('tune.perPhoto', { t: fmtMs(v.ms, L) }));
  }
  rows.push([t('tune.station'), t(`tune.st.${rec.station.mode}`), `${everyText(rec.station.interval)}${rec.station.modeBasis === 'default' ? `, ${t('tune.stationUntested')}` : ''}`]);

  const c = T.curves;
  const curveNote = !c.canSync ? t('tune.curve.noSync')
    : T.syncLoss > 0.1 ? t('tune.curve.loss', { k: T.kSync, n: c.threads, pct: Math.round(T.syncLoss * 100) })
      : t('tune.curve.ok', { k: T.kSync, n: c.threads });
  const ortMs = (k) => { const r = T.ort?.rows?.find((x) => x.k === k); return r ? fmtMs(r.ms, L) : ''; };
  const curveRows = c.free.map((f, i) => [String(f.k), fmt3(f.gflops, L), c.sync[i] ? fmt3(c.sync[i].gflops, L) : '–', ortMs(f.k)]);

  let actions = null;
  if (!shared) {
    const status = el('p', { class: 'hint tune-status', 'aria-live': 'polite', text: state.profile?.threads ? t('tune.active', { k: state.profile.threads.ort }) : '' });
    const reset = el('button', { type: 'button', class: 'btn-quiet tune-reset', text: t('tune.reset'), hidden: !state.profile?.threads });
    const apply = el('button', { type: 'button', class: 'btn-quiet tune-apply', text: t('tune.apply') });
    apply.addEventListener('click', () => {
      status.textContent = applyProfile(rec);
      reset.hidden = false;
    });
    reset.addEventListener('click', () => {
      state.profile = saveProfile({}, { drop: 'setel', base: state.profile });
      status.textContent = t('tune.resetDone');
      reset.hidden = true;
    });
    const dl = el('button', { type: 'button', class: 'btn-quiet tune-dl', text: t('tune.download') });
    dl.addEventListener('click', () => {
      const file = profileFile(R, rec, { version: VERSION, label: labelValue() });
      const blob = new Blob([JSON.stringify(file, null, 2)], { type: 'application/json' });
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = `permacomptest-profile-${file.created.slice(0, 16).replace(/[:T]/g, '-')}.json`;
      document.body.append(a);
      a.click();
      setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
    });
    actions = [el('div', { class: 'tune-actions' }, apply, dl, reset), status,
      el('p', { class: 'hint tune-next' }, t('tune.optimize'), ' ', el('a', { href: 'optimize/', text: t('tune.optimizeLink') }))];
  }
  return el('section', { class: 'res tune', 'aria-labelledby': 'tune-h' },
    el('h3', { id: 'tune-h', text: t('tune.title') }),
    el('p', { class: 'hint', text: t('tune.note') }),
    table([t('tune.col.job'), t('tune.col.setting'), t('tune.col.why')], rows, 'tune-table'),
    el('p', { text: curveNote }),
    actions,
    el('details', { class: 'tune-curves' },
      el('summary', { text: t('tune.curves') }),
      table([t('tune.col.k'), t('tune.col.free'), t('tune.col.sync'), t('tune.col.ort')], curveRows)));
}

function applyProfile(rec) {
  const p = saveProfile({
    threads: { ort: rec.threads.ort, llm: rec.threads.llm },
    det: { track: rec.det.track?.size || null, count: rec.det.count?.size || null, trap: rec.det.trap?.size || null },
    station: { ...rec.station },
  }, { base: state.profile });
  state.profile = p;
  $('#st-mode').value = rec.station.mode;
  $('#st-interval').value = String(rec.station.interval);
  refreshReadiness();
  const started = ortInfo().threads;
  return started && started !== p.threads.ort ? t('tune.appliedReload') : t('tune.applied');
}

function renderMcu(R) {
  const m = R.mcu;
  if (!m) return null;
  const L = lang();
  const kids = [];
  if (m.bench.length) {
    kids.push(table([t('res.mcu.bench'), t('res.mcu.value')], m.bench.map((b) => [
      [b.name, b.variant].filter(Boolean).join(', '), `${fmt3(b.value, L)} ${b.unit}`])));
  }
  if (m.models.length) {
    kids.push(table([t('res.mcu.model'), t('res.mcu.latency'), t('res.mcu.mem'), t('res.mcu.energy')], m.models.map((d) => [
      d.name, d.ms != null ? fmtMs(d.ms, L) : '', [d.ramKB != null ? `${fmt(d.ramKB, L, 0)} KB` : '?', d.flashKB != null ? `${fmt(d.flashKB, L, 0)} KB` : '?'].join(' / '),
      d.mJ != null ? `${fmt3(d.mJ, L)} mJ` : '',
    ])));
  }
  if (m.power) kids.push(el('p', { class: 'hint', text: t('res.mcu.power', { mw: m.power.mW != null ? fmt(m.power.mW, L, 0) : '?', n: m.power.samples }) }));
  const g = m.bench.find((b) => /gemm/i.test(b.name) && /GFLOPS/i.test(b.unit) && (!b.threads || b.threads === 1));
  if (g && R.cpu && g.value > 0) {
    const mine = Math.max(...Object.values(R.cpu.st.gemm));
    kids.push(el('p', { class: 'hint', text: t('res.mcu.compare', { x: fmt3(mine / g.value, L) }) }));
  }
  const b = m.board;
  const name = b ? [b.name, b.chip, b.mhz ? `${b.mhz} MHz` : null].filter(Boolean).join(', ') : '?';
  return section(t('res.mcu', { board: name }), ...kids);
}

function renderEstimates(R) {
  const { rows, notes } = estimates(R, t, lang());
  if (!rows.length && !hasResults(R)) return null;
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
  const parts = [renderGrade(R), renderCapability(R), renderRoles(R), renderTune(R), renderErrors(R), renderCpu(R), ...renderVision(R), ...renderAudio(R), renderSoundscape(R), renderSensorAi(R), renderLive(R), renderMcu(R), ...renderLlm(R), ...renderVlm(R), renderSustain(R), renderEstimates(R)].filter(Boolean);
  if (!parts.length) {
    ui.resBody.replaceChildren(el('p', { class: 'empty', text: t('res.empty') }));
    ui.results.hidden = !state.running;
    return;
  }
  ui.results.hidden = false;
  ui.resBody.replaceChildren(...parts);
}

function hasResults(R) {
  return !!(R && (R.cpu || R.tune || R.sustain || R.sensorAi || R.soundscape || R.mcu || Object.keys(R.live || {}).length || Object.keys(R.vision || {}).length || Object.keys(R.audio || {}).length || (R.llm || []).length || (R.vlm || []).length));
}

// ------------------------------------------------------------------ share
function labelValue() { return ui.label.value.trim(); }

function report() {
  if (state.shared) return state.shared.report;
  const rep = buildReport(state.R, labelValue(), VERSION);
  const g = deviceGrade(state.R, t, 'en');
  if (g.level) rep.grade = { level: g.level, max: g.max, tested: g.tested, complete: g.complete, rung: g.rungs[g.level - 1].key };
  return rep;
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
  return { device: rep.device, cpu: rep.cpu, wasmMemMB: rep.wasmMemoryMB, sustain: rep.sustain, vision: rep.vision || {}, audio: rep.audio || {}, sensorAi: rep.sensorAi || null, soundscape: rep.soundscape || null, mcu: rep.mcu || null, live: rep.live || {}, llm: rep.llm || [], vlm: rep.vlm || [], tune: rep.tune || null, errors: [], quick: rep.quick, hidden: rep.hiddenDuringRun };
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
  else { ui.resBody.replaceChildren(el('p', { class: 'empty', text: t('res.empty') })); ui.share.hidden = true; ui.results.hidden = true; }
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
  state.cached = { ort: false, wllama: false, vision: {}, llm: {}, audio: {}, vlm: false };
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
  stationOptionsText();
  ui.o.susSec.setAttribute('aria-label', t('test.sustain'));
  buildModelSelect();
  updateMeta();
  refreshNotices();
  chatModelOptions();
  if (state.running) return;
  const R = current();
  if (hasResults(R)) {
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
  for (const card of document.querySelectorAll('.live-card')) {
    const r = state.R?.live?.[card.dataset.live];
    const e = liveEls(card);
    if (r) { e.result.textContent = liveText(card.dataset.live, r); e.start.textContent = t('live.again'); }
  }
}

// ------------------------------------------------------------------ boot
async function boot() {
  grab();
  state.profile = loadProfile();
  initLang();
  applyLang();
  lcdStatus(t('lcd.probing'));

  ui.langBtn.addEventListener('click', () => { setLang(lang() === 'id' ? 'en' : 'id'); applyLang(); });
  ui.startBtn.addEventListener('click', () => runAll());
  ui.stopBtn.addEventListener('click', stopAll);
  for (const c of [...Object.values(ui.t), ...Object.values(ui.o)]) c.addEventListener('change', updateMeta);
  ui.o.llmUrl.addEventListener('input', updateMeta);
  ui.t.llm.addEventListener('change', () => { if (ui.t.llm.checked) refreshLlmCache(); });
  ui.t.vlm.addEventListener('change', () => { if (ui.t.vlm.checked) refreshLlmCache(); });
  for (const b of ui.modes) b.addEventListener('click', () => applyPreset(b.dataset.mode));
  ui.btnJson.addEventListener('click', () => downloadJson(report()));
  ui.btnCopy.addEventListener('click', async () => {
    const rep = report();
    const R = state.shared || state.R;
    const text = summaryText(rep, verdicts(R, t, lang()), t, lang());
    flash((await copyText(text)) ? t('share.copied') : t('share.failed'));
  });
  ui.btnLink.addEventListener('click', shareLink);
  ui.btnClear.addEventListener('click', clearStorage);
  setupLive();
  if (state.profile?.station) {
    $('#st-mode').value = state.profile.station.mode || 'indices';
    $('#st-interval').value = String(state.profile.station.interval || 60);
  }
  $('#st-mode').addEventListener('change', refreshReadiness);
  $('#chat-model').addEventListener('change', () => { $('#chat-model').dataset.touched = '1'; chatWhy(); });
  // Which chat models are saved: checked when the card is opened, not on every visit.
  chatCard().addEventListener('toggle', () => { if (chatCard().open) refreshLlmCache().then(chatModelOptions).catch(() => undefined); });
  // A new version installs in the background; say so instead of swapping files mid-run.
  const hadWorker = !!navigator.serviceWorker?.controller;
  navigator.serviceWorker?.addEventListener('controllerchange', async () => {
    if (!hadWorker || document.getElementById('n-update')) return;
    // The page may already be the new version (fetched before the worker switched).
    const reply = await askShell();
    if (reply?.version === SHELL_VERSION || document.getElementById('n-update')) return;
    ui.notices.append(el('p', { id: 'n-update', class: 'notice info' }, t('update.ready'), ' ',
      el('button', { type: 'button', class: 'btn-quiet', text: t('update.reload'), onclick: () => location.reload() })));
  });
  try { ui.label.value = localStorage.getItem('pct-label') || ''; } catch { /* ignore */ }
  ui.label.addEventListener('change', () => { try { localStorage.setItem('pct-label', labelValue()); } catch { /* ignore */ } });

  let rt = null;
  window.addEventListener('resize', () => {
    clearTimeout(rt);
    rt = setTimeout(() => { if (!state.running) renderResults(); else drawLiveSustain(); }, 200);
  });

  buildModelSelect();
  let mode = 'quick';
  try { mode = localStorage.getItem('pct-mode') || 'quick'; } catch { /* private mode */ }
  applyPreset(PRESETS[mode] ? mode : 'quick');
  state.device = await probeDevice();
  lcdDevice();
  lcdStatus(t('lcd.ready'));
  if (!state.device.wasm?.simd) notice('warn.noSimd', null, 'warn');
  if (ui.o.llmGpu.checked === false && currentModeStored() === 'pro' && state.device.gpu?.available) ui.o.llmGpu.checked = true;
  updateMeta();
  if (ui.t.llm.checked || ui.t.vlm.checked) refreshLlmCache();
  refreshCacheFlags();
  updateStorage();
  chatModelOptions();
  navigator.serviceWorker?.ready.then(() => setTimeout(refreshReadiness, 800)).catch(() => undefined);
  refreshReadiness();

  const m = location.hash.match(/^#r=([A-Za-z0-9_-]+)/);
  if (m) await openShared(m[1]);

  // Expose for automated tests and curious people.
  window.permacomptest = { state, runAll, stopAll, render: renderResults, version: VERSION };
  document.documentElement.classList.add('ready');
}

boot().catch((e) => {
  console.error('[pct] boot failed', e);
  const s = document.getElementById('lcdStatus');
  if (s) s.textContent = `Error: ${errText(e)}`;
});
