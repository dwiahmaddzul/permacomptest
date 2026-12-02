/* Cross-origin isolation for static hosts that cannot send COOP/COEP headers
   (GitHub Pages). sw.js adds the headers; this script registers it and reloads
   the page once so WebAssembly threads (SharedArrayBuffer) become available.
   Same idea as coi-serviceworker by Guido Zuidhof (MIT). */
(function () {
  if (!('serviceWorker' in navigator) || !window.isSecureContext) return;
  var KEY = 'pct-coi-reload';
  var store = null;
  try { store = window.sessionStorage; } catch (e) { store = null; }
  var reloadOnce = function () {
    if (window.crossOriginIsolated || !store || store.getItem(KEY)) return;
    store.setItem(KEY, '1');
    window.location.reload();
  };
  // sw.js sits next to this script, whichever page loads it (/, /optimize/).
  var me = document.currentScript && document.currentScript.src;
  navigator.serviceWorker.register(me ? new URL('sw.js', me).href : 'sw.js').then(function () {
    if (window.crossOriginIsolated) return;
    if (navigator.serviceWorker.controller) reloadOnce();
    else navigator.serviceWorker.addEventListener('controllerchange', reloadOnce);
  }, function (err) {
    console.warn('[pct] service worker not registered:', err);
  });
})();
