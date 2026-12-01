/* PermaCompTest service worker
   1. Adds COOP/COEP/CORP headers so the page is cross-origin isolated on any static host.
   2. Keeps the app shell available offline (network first).
   3. Keeps big immutable files (models, runtimes, kernels) after the first download (cache first).
   Cross-origin requests (Hugging Face model downloads) are not touched. */
const SHELL = 'pct-shell-v4';
const FILES = 'pct-files-v1'; // the page uses the same name in js/util.js
const SHELL_URLS = [
  './', 'index.html', 'coi.js', 'css/style.css', 'favicon.svg', 'manifest.webmanifest',
  'js/app.js', 'js/util.js', 'js/i18n.js', 'js/probe.js', 'js/cpu.js', 'js/cpu-worker.js',
  'js/vision.js', 'js/audio.js', 'js/soundscape.js', 'js/station.js', 'js/serial.js', 'js/sensors.js', 'js/camera.js', 'js/llm.js', 'js/verdict.js', 'js/report.js', 'js/chart.js',
  'vendor/wasm-feature-detect/index.js',
];
const FILE_PATH = /\/(vendor|models|wasm|assets)\//;

self.addEventListener('install', (event) => {
  self.skipWaiting();
  event.waitUntil(caches.open(SHELL).then((c) => c.addAll(SHELL_URLS)).catch(() => undefined));
});

self.addEventListener('activate', (event) => {
  event.waitUntil((async () => {
    const keys = await caches.keys();
    await Promise.all(keys.filter((k) => k.startsWith('pct-shell-') && k !== SHELL).map((k) => caches.delete(k)));
    await self.clients.claim();
  })());
});

function isolate(res) {
  if (!res || res.status === 0 || res.type === 'opaque' || res.type === 'opaqueredirect') return res;
  const h = new Headers(res.headers);
  h.set('Cross-Origin-Embedder-Policy', 'require-corp');
  h.set('Cross-Origin-Opener-Policy', 'same-origin');
  h.set('Cross-Origin-Resource-Policy', 'same-origin');
  return new Response(res.body, { status: res.status, statusText: res.statusText, headers: h });
}

async function cacheFirst(req) {
  const cache = await caches.open(FILES);
  const hit = await cache.match(req, { ignoreSearch: true });
  if (hit) return isolate(hit);
  const res = await fetch(req);
  if (res.ok && res.status === 200 && !req.headers.has('range')) cache.put(req, res.clone()).catch(() => undefined);
  return isolate(res);
}

async function networkFirst(req) {
  const cache = await caches.open(SHELL);
  try {
    const res = await fetch(req);
    if (res.ok && res.status === 200) cache.put(req, res.clone()).catch(() => undefined);
    return isolate(res);
  } catch (err) {
    const hit = (await cache.match(req, { ignoreSearch: true })) || (req.mode === 'navigate' ? await cache.match('index.html') : null);
    if (hit) return isolate(hit);
    throw err;
  }
}

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;
  if (req.cache === 'only-if-cached' && req.mode !== 'same-origin') return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;
  event.respondWith(FILE_PATH.test(url.pathname) ? cacheFirst(req) : networkFirst(req));
});
