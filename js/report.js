// Export, plain-text summary, and compact share links (#r=...).
import { fmt, fmt3, fmtMs } from './util.js';
import { deviceName } from './probe.js';

export const SCHEMA = 'permacomptest/1';

export function buildReport(R, label, version) {
  return {
    schema: SCHEMA,
    app: version,
    label: label || null,
    date: new Date().toISOString(),
    url: location.origin + location.pathname,
    device: R.device,
    quick: !!R.quick,
    hiddenDuringRun: !!R.hidden,
    cpu: R.cpu || null,
    wasmMemoryMB: R.wasmMemMB ?? null,
    sustain: R.sustain || null,
    vision: R.vision || null,
    audio: R.audio && Object.keys(R.audio).length ? R.audio : null,
    soundscape: R.soundscape || null,
    sensorAi: R.sensorAi || null,
    mcu: R.mcu || null,
    live: R.live && Object.keys(R.live).length ? R.live : null,
    llm: R.llm || [],
    vlm: R.vlm || [],
    tune: R.tune || null,
  };
}

export function downloadJson(report) {
  const blob = new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  const stamp = report.date.slice(0, 16).replace(/[:T]/g, '-');
  a.href = URL.createObjectURL(blob);
  a.download = `permacomptest-${stamp}.json`;
  document.body.append(a);
  a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
}

export function summaryText(report, items, t, lang) {
  const L = [];
  const name = report.label || deviceName(report.device, '?');
  L.push(`PermaCompTest: ${name}`);
  const g = report.grade;
  if (g) L.push(`${t('grade.title')}: ${g.complete === false ? t('grade.levelTested', { n: g.level, tested: g.tested }) : t('grade.level', { n: g.level, max: g.max })} (${t(`grade.r.${g.rung}`)})`);
  const d = report.device || {};
  L.push(`${d.browser || '?'}, ${d.cores || '?'} ${lang === 'id' ? 'inti' : 'cores'}, RAM ${d.memoryGB ? '~' + d.memoryGB + ' GB' : '?'}`);
  const c = report.cpu;
  if (c) {
    L.push(`CPU f32: ${fmt3(c.st.gemm[c.best], lang)} GFLOPS (1T), ${fmt3(c.mt.gemm.total, lang)} GFLOPS (${c.threads}T)`);
    L.push(`${lang === 'id' ? 'Memori' : 'Memory'}: ${fmt3(c.st.readGBs, lang)} GB/s (1T), ${fmt3(c.mt.read.total, lang)} GB/s (${c.threads}T)`);
  }
  for (const [id, v] of Object.entries(report.vision || {})) {
    for (const s of Object.values(v.sizes)) {
      L.push(`${id} ${s.size}px: ${fmtMs(s.latency.median, lang)} (${fmt3(s.fps, lang)} FPS)`);
    }
  }
  for (const a of Object.values(report.audio || {})) {
    L.push(`${a.name}: ${lang === 'id' ? 'klip 10 dtk' : '10 s clip'} ${fmtMs(a.clip.latency.median, lang)} (RTF ${fmt3(a.clip.rtf, lang)}), ${lang === 'id' ? 'beban mendengar terus' : 'nonstop listening load'} ${fmt(a.window.duty * 100, lang, 1)}%`);
  }
  const ss = report.soundscape;
  if (ss) L.push(`${lang === 'id' ? 'Indeks soundscape' : 'Soundscape indices'}: ${fmtMs(ss.latency.median, lang)} / 10 s (${fmt(ss.duty * 100, lang, 2)}% CPU)`);
  const st = report.live?.station;
  if (st?.ok) L.push(`${lang === 'id' ? 'Stasiun dengar' : 'Listening station'}: ${fmt(st.hours, lang, 1)} h${Number.isFinite(st.drainPerHour) ? `, ${fmt(st.drainPerHour, lang, 1)}%/h` : ''}`);
  if (report.mcu?.board) L.push(`MCU: ${report.mcu.board.name}, ${report.mcu.bench.length} ${lang === 'id' ? 'hasil' : 'results'}`);
  const h = report.sensorAi?.har;
  if (h) L.push(`${lang === 'id' ? 'AI sensor' : 'Sensor AI'}: ${fmt(h.perWindowUs, lang, 0)} µs/${lang === 'id' ? 'jendela' : 'window'}, ${lang === 'id' ? 'latih' : 'train'} RF ${fmtMs(h.trainMs, lang)}`);
  const lv = report.live || {};
  if (lv.chat?.ok && Number.isFinite(lv.chat.tg)) L.push(`${lang === 'id' ? 'Ngobrol langsung' : 'Live chat'}: ${lv.chat.name}, ${fmt3(lv.chat.tg, lang)} tok/s`);
  if (lv.camera?.ok && Number.isFinite(lv.camera.fps)) L.push(`${lang === 'id' ? 'Kamera langsung' : 'Live camera'}: ${fmt3(lv.camera.fps, lang)} FPS${/-int8$/.test(lv.camera.model || '') ? ' (int8)' : ''}`);
  if (lv.motion?.ok) L.push(`${lang === 'id' ? 'Sensor gerak' : 'Motion sensors'}: ${fmt(lv.motion.hz, lang, 0)} Hz${lv.motion.gyro ? ' + gyro' : ''}`);
  if (lv.gps?.ok) L.push(`GPS: ${fmt(lv.gps.ttffMs / 1000, lang, 1)} s, ±${fmt(lv.gps.accMedian, lang, 0)} m`);
  for (const m of report.llm || []) {
    if (!Number.isFinite(m.tg)) continue;
    L.push(`${m.name} ${m.quant}${m.gpu ? ' WebGPU' : ''}: pp ${fmt3(m.pp, lang)} tok/s, tg ${fmt3(m.tg, lang)} tok/s`);
  }
  for (const v of report.vlm || []) {
    if (!Number.isFinite(v.totalMs)) continue;
    L.push(`${v.name} ${v.quant}: ${lang === 'id' ? 'menjelaskan foto dalam' : 'describes a photo in'} ${fmt(v.totalMs / 1000, lang, 1)} s`);
  }
  if (report.sustain) L.push(`${lang === 'id' ? 'Ketahanan' : 'Endurance'} ${report.sustain.seconds}s: ${Math.round(report.sustain.ratio * 100)}%`);
  if (items?.length) {
    L.push('');
    for (const i of items) L.push(`[${t('v.' + i.status)}] ${i.title}: ${i.text}`);
  }
  L.push('');
  L.push(report.url);
  return L.join('\n');
}

// ---- share links: deflate-raw + base64url in the URL hash, plain JSON as fallback
function b64url(bytes) {
  let s = '';
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  return btoa(s).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}
function unb64url(str) {
  const s = atob(str.replace(/-/g, '+').replace(/_/g, '/'));
  const out = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
  return out;
}

async function pipe(bytes, stream) {
  const res = new Response(new Blob([bytes]).stream().pipeThrough(stream));
  return new Uint8Array(await res.arrayBuffer());
}

// Keep the link small: drop bulky fields that are not needed to redraw the page.
function compact(report) {
  const r = JSON.parse(JSON.stringify(report));
  if (r.device) { delete r.device.ua; delete r.device.time; }
  for (const v of Object.values(r.vision || {})) {
    // Only the size that is drawn needs its predictions.
    const shown = v.sizes?.[640] ? '640' : Object.keys(v.sizes || {})[0];
    for (const [k, s] of Object.entries(v.sizes || {})) {
      if (!Array.isArray(s.pred)) continue;
      if (k !== shown && v.task !== 'classify') { s.pred = []; continue; }
      s.pred = s.pred.slice(0, 8).map((p) => {
        const q = { ...p, score: Math.round(p.score * 1000) / 1000 };
        if (p.x1 != null) Object.assign(q, { x1: Math.round(p.x1), y1: Math.round(p.y1), x2: Math.round(p.x2), y2: Math.round(p.y2) });
        if (p.kpts) q.kpts = p.kpts.map(([x, y, c]) => [Math.round(x), Math.round(y), Math.round(c * 10) / 10]);
        return q;
      });
    }
  }
  for (const a of Object.values(r.audio || {})) { a.pred = (a.pred || []).slice(0, 5); }
  for (const m of r.llm || []) { if (m.sample?.answer) m.sample.answer = m.sample.answer.slice(0, 400); }
  for (const v of r.vlm || []) { if (v.caption) v.caption = v.caption.slice(0, 300); }
  return r;
}

export async function encodeShare(report) {
  const json = new TextEncoder().encode(JSON.stringify(compact(report)));
  if (typeof CompressionStream === 'function') {
    try { return 'z' + b64url(await pipe(json, new CompressionStream('deflate-raw'))); } catch { /* fall back */ }
  }
  return 'j' + b64url(json);
}

export async function decodeShare(code) {
  const kind = code[0];
  const bytes = unb64url(code.slice(1));
  let raw = bytes;
  if (kind === 'z') raw = await pipe(bytes, new DecompressionStream('deflate-raw'));
  else if (kind !== 'j') throw new Error('unknown format');
  const r = JSON.parse(new TextDecoder().decode(raw));
  if (r.schema !== SCHEMA) throw new Error('unknown schema');
  return r;
}

export async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.setAttribute('readonly', '');
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.append(ta);
    ta.select();
    let ok = false;
    try { ok = document.execCommand('copy'); } catch { ok = false; }
    ta.remove();
    return ok;
  }
}

export function fmtDate(iso, lang) {
  try {
    return new Date(iso).toLocaleString(lang === 'id' ? 'id-ID' : 'en-GB', { dateStyle: 'medium', timeStyle: 'short' });
  } catch { return iso; }
}

export { fmt };
