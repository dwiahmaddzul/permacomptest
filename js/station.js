// Listening station ("Stasiun dengar"): turns this page into a field recorder
// that never stores audio. Every `intervalSec` it takes the last `windowSec`
// seconds from the microphone, computes soundscape indices (and, if chosen,
// runs the EfficientAT tagger), and logs one line with the battery level.
//
// The log stays in this browser (localStorage) and can be exported as CSV.
// Gaps in the log show when the browser paused the page, for example with the
// screen off: that is a result too, about the limits of the web as a runtime.
import { soundscapeIndices } from './soundscape.js';
import { AUDIO_SR, classifySamples, ECO_CLASSES } from './audio.js';

const STORE = 'pct-station-log';
const MAX_ENTRIES = 5000;

export function loadLog() {
  try { return JSON.parse(localStorage.getItem(STORE) || '[]'); } catch { return []; }
}
function saveLog(log) {
  try { localStorage.setItem(STORE, JSON.stringify(log.slice(-MAX_ENTRIES))); } catch { /* storage full or blocked */ }
}
export function clearLog() {
  try { localStorage.removeItem(STORE); } catch { /* ignore */ }
}

async function resampleTo(x, from, to) {
  if (from === to) return x;
  const OAC = window.OfflineAudioContext || window.webkitOfflineAudioContext;
  const out = new OAC(1, Math.ceil((x.length * to) / from), to);
  const buf = out.createBuffer(1, x.length, from);
  buf.copyToChannel(x, 0);
  const src = out.createBufferSource();
  src.buffer = buf;
  src.connect(out.destination);
  src.start();
  return (await out.startRendering()).getChannelData(0).slice(0);
}

// Summary of a log: running time, battery drain while not charging, detections.
export function summarizeLog(log) {
  const rows = log.filter((e) => e.type === 'entry');
  const gaps = log.filter((e) => e.type === 'gap');
  if (!rows.length) return null;
  const hours = (rows[rows.length - 1].t - rows[0].t) / 3600000;
  const proc = rows.map((e) => e.ms).filter(Number.isFinite).sort((a, b) => a - b);
  // battery drain from the longest stretch on battery
  let drain = null;
  const onBatt = rows.filter((e) => Number.isFinite(e.batt) && e.charging === false);
  if (onBatt.length >= 2) {
    const h = (onBatt[onBatt.length - 1].t - onBatt[0].t) / 3600000;
    if (h >= 0.05) drain = (onBatt[0].batt - onBatt[onBatt.length - 1].batt) / h;
  }
  const hasBatt = rows.some((e) => Number.isFinite(e.batt));
  const battState = !hasBatt ? 'none' : drain != null ? 'ok' : rows.every((e) => e.charging !== false) ? 'charging' : 'short';
  const eco = {};
  for (const e of rows) for (const l of e.eco || []) eco[l] = (eco[l] || 0) + 1;
  const ndsi = rows.map((e) => e.ndsi).filter(Number.isFinite);
  return {
    entries: rows.length,
    hours,
    gaps: gaps.length,
    gapMinutes: gaps.reduce((s, g) => s + g.gapSec / 60, 0),
    medianMs: proc.length ? proc[Math.floor(proc.length / 2)] : null,
    drainPerHour: drain,
    battState,
    meanNdsi: ndsi.length ? ndsi.reduce((s, v) => s + v, 0) / ndsi.length : null,
    eco,
  };
}

export function logToCsv(log) {
  const head = ['time', 'type', 'aci', 'ndsi', 'dbfs', 'top_label', 'top_score', 'eco_labels', 'process_ms', 'battery_pct', 'charging', 'page_visible', 'gap_seconds', 'interval_s', 'saver_level'];
  const q = (v) => (v == null ? '' : /[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v));
  const lines = [head.join(',')];
  for (const e of log) {
    lines.push([
      new Date(e.t).toISOString(), e.type,
      e.aci != null ? e.aci.toFixed(1) : '', e.ndsi != null ? e.ndsi.toFixed(3) : '', e.dbfs != null ? e.dbfs.toFixed(1) : '',
      e.top || '', e.topScore != null ? e.topScore.toFixed(3) : '', (e.eco || []).join('; '),
      e.ms != null ? e.ms.toFixed(1) : '', e.batt ?? '', e.charging ?? '', e.visible ?? '', e.gapSec ?? '',
      e.iv ?? e.interval ?? '', e.lvl ?? e.level ?? '',
    ].map(q).join(','));
  }
  return lines.join('\n');
}

export class ListeningStation {
  // mode: 'indices' (no model, lightest) | 'model' (indices + EfficientAT mn04)
  // model: which mn04 file to tag with ('efficientat-mn04' or the int8 version from /optimize)
  constructor({ mode = 'indices', intervalSec = 60, windowSec = 5, threads = 1, adaptive = true, model = 'efficientat-mn04', onEntry, onStatus } = {}) {
    this.mode = mode;
    this.model = model;
    this.adaptive = adaptive;
    this.level = 0;
    this.intervalSec = Math.max(2, intervalSec);
    this.windowSec = Math.max(1, Math.min(10, windowSec));
    this.threads = threads;
    this.onEntry = onEntry;
    this.onStatus = onStatus;
    this.running = false;
    this.log = loadLog();
  }

  // Call straight from a tap: the audio context and the microphone start here.
  async start() {
    const AC = window.AudioContext || window.webkitAudioContext;
    this.ctx = new AC();
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
      if (this.ctx.state === 'suspended') await this.ctx.resume();
    } catch (e) {
      this.stream?.getTracks().forEach((tr) => tr.stop());
      try { await this.ctx.close(); } catch { /* ignore */ }
      throw e;
    }
    this.sr = this.ctx.sampleRate;
    this.ring = new Float32Array(Math.round(this.sr * this.windowSec));
    this.pos = 0;
    this.filled = 0;
    this.src = this.ctx.createMediaStreamSource(this.stream);
    this.proc = this.ctx.createScriptProcessor(4096, 1, 1);
    this.proc.onaudioprocess = (e) => {
      const d = e.inputBuffer.getChannelData(0);
      for (let i = 0; i < d.length; i++) {
        this.ring[this.pos] = d[i];
        this.pos = (this.pos + 1) % this.ring.length;
      }
      this.filled = Math.min(this.ring.length, this.filled + d.length);
    };
    this.src.connect(this.proc);
    this.proc.connect(this.ctx.destination);
    try { this.battery = await navigator.getBattery?.(); } catch { this.battery = null; }
    await this.lockScreen();
    this.onVis = () => { if (!document.hidden && this.running) this.lockScreen(); };
    document.addEventListener('visibilitychange', this.onVis);
    this.running = true;
    this.started = Date.now();
    this.lastTick = Date.now();
    this.log.push({ type: 'start', t: Date.now(), mode: this.mode, interval: this.intervalSec, window: this.windowSec, sr: this.sr, ...(this.mode === 'model' ? { model: this.model } : {}) });
    saveLog(this.log);
    this.onStatus?.('listening');
    this.timer = setInterval(() => this.tick(), 1000);
  }

  // Battery saver: as the battery runs low the interval stretches (and the model
  // is skipped near the end), so a long deployment fades out slowly instead of
  // stopping early. Level 0 = normal, 1 = below 30%, 2 = below 15%.
  effective() {
    const b = this.battery;
    if (!this.adaptive || !b || b.charging || !Number.isFinite(b.level)) return { sec: this.intervalSec, level: 0 };
    if (b.level <= 0.15) return { sec: Math.max(300, this.intervalSec * 4), level: 2 };
    if (b.level <= 0.3) return { sec: Math.max(60, this.intervalSec * 2), level: 1 };
    return { sec: this.intervalSec, level: 0 };
  }

  async lockScreen() {
    try { this.wake = await navigator.wakeLock?.request('screen'); } catch { this.wake = null; }
  }

  async tick() {
    if (!this.running || this.busy) return;
    const now = Date.now();
    const eff = this.effective();
    if (eff.level !== this.level) {
      this.level = eff.level;
      const a = { type: 'adapt', t: now, level: eff.level, interval: eff.sec };
      this.log.push(a);
      saveLog(this.log);
      this.onEntry?.(a);
    }
    const since = (now - this.lastTick) / 1000;
    if (since < eff.sec) return;
    // A late tick means the browser paused us (screen off, tab hidden).
    if (since > eff.sec * 2 + 5) {
      const gap = { type: 'gap', t: now, gapSec: Math.round(since - eff.sec) };
      this.log.push(gap);
      this.onEntry?.(gap);
    }
    this.lastTick = now;
    if (this.filled < this.ring.length) return;
    this.busy = true;
    try {
      const win = new Float32Array(this.ring.length);
      win.set(this.ring.subarray(this.pos));
      win.set(this.ring.subarray(0, this.pos), this.ring.length - this.pos);
      const t0 = performance.now();
      const idx = soundscapeIndices(win, this.sr);
      const entry = { type: 'entry', t: now, aci: idx.aci, ndsi: idx.ndsi, dbfs: idx.dbfs };
      if (this.mode === 'model' && eff.level < 2) {
        const x = await resampleTo(win, this.sr, AUDIO_SR);
        const r = await classifySamples(this.model, x, this.threads);
        entry.top = r.pred[0]?.label;
        entry.topScore = r.pred[0]?.score;
        entry.eco = r.eco.filter((e) => ECO_CLASSES.includes(e.label)).map((e) => e.label);
      }
      entry.ms = performance.now() - t0;
      entry.iv = eff.sec;
      if (eff.level) entry.lvl = eff.level;
      if (this.battery) { entry.batt = Math.round(this.battery.level * 100); entry.charging = this.battery.charging; }
      entry.visible = !document.hidden;
      this.log.push(entry);
      if (this.log.length > MAX_ENTRIES) this.log = this.log.slice(-MAX_ENTRIES);
      saveLog(this.log);
      this.onEntry?.(entry);
    } catch (e) {
      this.onStatus?.('error', e);
    } finally {
      this.busy = false;
    }
  }

  async stop() {
    if (!this.running) return;
    this.running = false;
    clearInterval(this.timer);
    document.removeEventListener('visibilitychange', this.onVis);
    try { this.proc.onaudioprocess = null; this.proc.disconnect(); this.src.disconnect(); } catch { /* ignore */ }
    this.stream?.getTracks().forEach((tr) => tr.stop());
    try { await this.ctx?.close(); } catch { /* ignore */ }
    try { await this.wake?.release(); } catch { /* ignore */ }
    this.log.push({ type: 'stop', t: Date.now() });
    saveLog(this.log);
    this.onStatus?.('stopped');
  }
}
