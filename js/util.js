// Small helpers shared by every module. No dependencies.

export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

// Tiny DOM builder: el('p', { class: 'x', text: 'hi' }, child, 'text')
export function el(tag, props = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k === 'class') e.className = v;
    else if (k === 'text') e.textContent = v;
    else if (k === 'html') throw new Error('el(): html is not allowed, use children');
    else if (k.startsWith('on') && typeof v === 'function') e.addEventListener(k.slice(2), v);
    else if (k === 'dataset') Object.assign(e.dataset, v);
    else if (k === 'style' && typeof v === 'object') {
      for (const [sk, sv] of Object.entries(v)) {
        if (sk.startsWith('--')) e.style.setProperty(sk, String(sv));
        else e.style[sk] = sv;
      }
    }
    else e.setAttribute(k, v === true ? '' : String(v));
  }
  for (const c of kids.flat(Infinity)) {
    if (c == null || c === false) continue;
    e.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return e;
}

export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// Let the browser paint between heavy steps.
export const yieldUI = () =>
  new Promise((r) => {
    if (typeof requestAnimationFrame === 'function' && !document.hidden) {
      requestAnimationFrame(() => setTimeout(r, 0));
    } else setTimeout(r, 0);
  });

export const sum = (xs) => xs.reduce((a, b) => a + b, 0);
export const mean = (xs) => (xs.length ? sum(xs) / xs.length : NaN);

export function quantile(xs, q) {
  if (!xs.length) return NaN;
  const s = [...xs].sort((a, b) => a - b);
  const pos = (s.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return s[lo] + (s[hi] - s[lo]) * (pos - lo);
}

export function summarize(xs) {
  const m = mean(xs);
  const sd = xs.length > 1 ? Math.sqrt(sum(xs.map((x) => (x - m) ** 2)) / (xs.length - 1)) : 0;
  return {
    n: xs.length,
    mean: m,
    median: quantile(xs, 0.5),
    p90: quantile(xs, 0.9),
    min: Math.min(...xs),
    max: Math.max(...xs),
    sd,
  };
}

export const clamp = (x, a, b) => Math.min(b, Math.max(a, x));

// Locale-aware number formatting with a fixed number of significant digits.
const nfCache = new Map();
export function fmt(x, lang = 'id', maxFrac = 1) {
  if (x == null || !Number.isFinite(x)) return '–';
  const key = lang + maxFrac;
  if (!nfCache.has(key)) {
    nfCache.set(key, new Intl.NumberFormat(lang === 'id' ? 'id-ID' : 'en-US', { maximumFractionDigits: maxFrac, minimumFractionDigits: 0 }));
  }
  return nfCache.get(key).format(x);
}

// 3 significant digits, good for rates that span orders of magnitude.
export function fmt3(x, lang = 'id') {
  if (x == null || !Number.isFinite(x)) return '–';
  const a = Math.abs(x);
  const d = a >= 100 ? 0 : a >= 10 ? 1 : a >= 1 ? 2 : 3;
  return fmt(x, lang, d);
}

export function fmtBytes(b, lang = 'id') {
  if (b == null || !Number.isFinite(b)) return '–';
  const u = ['B', 'KB', 'MB', 'GB', 'TB'];
  let i = 0;
  let v = b;
  while (v >= 1000 && i < u.length - 1) { v /= 1000; i++; }
  return `${fmt(v, lang, v >= 100 || i === 0 ? 0 : 1)} ${u[i]}`;
}

export function fmtMs(ms, lang = 'id') {
  if (ms == null || !Number.isFinite(ms)) return '–';
  if (ms < 1) return `${fmt(ms, lang, 2)} ms`;
  if (ms < 1000) return `${fmt(ms, lang, ms < 10 ? 1 : 0)} ms`;
  return `${fmt(ms / 1000, lang, ms < 10000 ? 2 : 1)} s`;
}

// Relative file paths start at the page's base address (the site root on
// every page, /optimize/ included, through <base href>).
const absUrl = (url) => new URL(url, typeof document !== 'undefined' ? document.baseURI : self.location.href).href;

// Fetch with progress and an explicit Cache Storage copy, so a second run
// (or an offline run) does not download the file again.
export async function fetchCached(url, { onProgress, signal, cacheName = 'pct-files-v1' } = {}) {
  const abs = absUrl(url);
  let cache = null;
  try {
    cache = await caches.open(cacheName);
    const hit = await cache.match(abs);
    if (hit) {
      const buf = await hit.arrayBuffer();
      onProgress?.(buf.byteLength, buf.byteLength);
      return { buffer: buf, cached: true };
    }
  } catch { cache = null; }

  const res = await fetch(abs, { signal });
  if (!res.ok) throw new Error(`HTTP ${res.status}: ${url}`);
  const declared = Number(res.headers.get('content-length')) || 0;
  let buf;
  if (res.body && typeof res.body.getReader === 'function') {
    const reader = res.body.getReader();
    const chunks = [];
    let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      got += value.byteLength;
      onProgress?.(got, Math.max(declared, got));
    }
    const all = new Uint8Array(got);
    let off = 0;
    for (const c of chunks) { all.set(c, off); off += c.byteLength; }
    buf = all.buffer;
  } else {
    buf = await res.arrayBuffer();
    onProgress?.(buf.byteLength, buf.byteLength);
  }
  if (cache) {
    try {
      await cache.put(abs, new Response(buf.slice(0), { headers: { 'content-type': res.headers.get('content-type') || 'application/octet-stream' } }));
    } catch { /* quota full: fine, we still have the bytes */ }
  }
  return { buffer: buf, cached: false };
}

export async function isCached(url, cacheName = 'pct-files-v1') {
  try {
    const c = await caches.open(cacheName);
    return !!(await c.match(absUrl(url)));
  } catch { return false; }
}

// Keep the screen on while a test runs (phones throttle or freeze background tabs).
export async function holdWakeLock() {
  try {
    if ('wakeLock' in navigator) return await navigator.wakeLock.request('screen');
  } catch { /* not allowed: carry on */ }
  return null;
}

export function errText(e) {
  if (!e) return 'unknown error';
  if (typeof e === 'string') return e;
  return e.message || e.name || String(e);
}
