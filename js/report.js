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
    llm: R.llm || [],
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
  for (const m of report.llm || []) {
    if (!Number.isFinite(m.tg)) continue;
    L.push(`${m.name} ${m.quant}${m.gpu ? ' WebGPU' : ''}: pp ${fmt3(m.pp, lang)} tok/s, tg ${fmt3(m.tg, lang)} tok/s`);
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
    for (const s of Object.values(v.sizes || {})) {
      if (Array.isArray(s.pred)) s.pred = s.pred.slice(0, 8).map((p) => ({ ...p, x1: Math.round(p.x1 ?? 0), y1: Math.round(p.y1 ?? 0), x2: Math.round(p.x2 ?? 0), y2: Math.round(p.y2 ?? 0), score: Math.round(p.score * 1000) / 1000 }));
    }
  }
  for (const m of r.llm || []) { if (m.sample?.answer) m.sample.answer = m.sample.answer.slice(0, 400); }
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
