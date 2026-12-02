/* PermaCompTest service worker
   1. Adds COOP/COEP/CORP headers so the page is cross-origin isolated on any static host.
   2. Keeps the app shell for offline use. The shell is cached as one versioned set
      at install and served from that set, so a slow or broken network can never mix
      files from two versions. A new version installs in the background and the page
      offers a reload.
   3. Keeps big immutable files (models, runtimes, kernels) after the first download (cache first).
   Cross-origin requests (Hugging Face model downloads) are not touched. */
const SHELL = 'pct-shell-v9'; // must match SHELL_VERSION in js/version.js
const FILES = 'pct-files-v1'; // the page uses the same name in js/util.js
const SHELL_URLS = [
  './', 'index.html', 'coi.js', 'css/style.css', 'favicon.svg', 'manifest.webmanifest',
  'js/app.js', 'js/util.js', 'js/i18n.js', 'js/probe.js', 'js/cpu.js', 'js/cpu-worker.js',
  'js/vision.js', 'js/audio.js', 'js/soundscape.js', 'js/station.js', 'js/serial.js', 'js/sensors.js', 'js/camera.js', 'js/llm.js', 'js/verdict.js', 'js/report.js', 'js/chart.js',
  'js/tune.js', 'js/ort-tune-worker.js', 'js/chat.js', 'js/version.js', 'js/profile.js', 'js/variants.js',
  'optimize/', 'optimize/index.html', 'js/optimize.js',
  'vendor/wasm-feature-detect/index.js',
];
const FILE_PATH = /\/(vendor|models|wasm|assets)\//;

self.addEventListener('install', (event) => {
  self.skipWaiting();
  // Fresh copies (not the HTTP cache), all or nothing: if one file fails, this
  // install fails and the previous version stays in charge until the next try.
  event.waitUntil(caches.open(SHELL).then((c) => c.addAll(SHELL_URLS.map((u) => new Request(u, { cache: 'reload' })))));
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

// Shell files come from the installed set; the network is only used for a file
// that set is missing (for example when the install ran without a connection).
async function shellFirst(req) {
  const cache = await caches.open(SHELL);
  let hit = await cache.match(req, { ignoreSearch: true });
  if (!hit && req.mode === 'navigate') {
    // /optimize without the slash: send the browser to the page's real address,
    // so its relative links work. Anything else unknown gets the main page.
    const url = new URL(req.url);
    if (!url.pathname.endsWith('/') && (await cache.match(url.pathname + '/'))) return Response.redirect(new URL(url.pathname + '/' + url.search, url).href, 301);
    hit = await cache.match('index.html');
  }
  if (hit) return isolate(hit);
  const res = await fetch(req);
  if (res.ok && res.status === 200) cache.put(req, res.clone()).catch(() => undefined);
  return isolate(res);
}

// The page asks whether every shell file is saved (the offline check).
self.addEventListener('message', (event) => {
  if (event.data?.type !== 'pct-shell-check') return;
  event.waitUntil((async () => {
    const cache = await caches.open(SHELL);
    const missing = [];
    for (const u of SHELL_URLS) if (!(await cache.match(u, { ignoreSearch: true }))) missing.push(u);
    event.source?.postMessage({ type: 'pct-shell-check', version: SHELL, missing });
  })());
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;
  if (req.cache === 'only-if-cached' && req.mode !== 'same-origin') return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;
  event.respondWith(FILE_PATH.test(url.pathname) ? cacheFirst(req) : shellFirst(req));
});
