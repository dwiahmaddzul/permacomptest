// Device profile: everything the browser will tell us without running a benchmark.
import { simd, relaxedSimd, threads, bulkMemory, jspi, memory64, exceptions } from '../vendor/wasm-feature-detect/index.js';
import { sensorInventory } from './sensors.js';

function guessOS(ua) {
  let m;
  if ((m = ua.match(/Android\s([\d.]+)/i))) return `Android ${m[1]}`;
  if ((m = ua.match(/(iPhone|iPad|iPod).*?OS\s([\d_]+)/i))) return `iOS ${m[2].replace(/_/g, '.')}`;
  if ((m = ua.match(/Mac OS X ([\d_]+)/i))) return `macOS ${m[1].replace(/_/g, '.')}`;
  if (/Windows NT/i.test(ua)) return 'Windows';
  if (/CrOS/i.test(ua)) return 'ChromeOS';
  if (/Linux/i.test(ua)) return 'Linux';
  return null;
}

function guessBrowser(ua) {
  const m =
    ua.match(/(SamsungBrowser)\/([\d.]+)/) ||
    ua.match(/(EdgA?|Edge)\/([\d.]+)/) ||
    ua.match(/(OPR|Opera)\/([\d.]+)/) ||
    ua.match(/(Firefox|FxiOS)\/([\d.]+)/) ||
    ua.match(/(CriOS|Chrome)\/([\d.]+)/) ||
    ua.match(/Version\/([\d.]+).*(Safari)/);
  if (!m) return null;
  if (m[2] === 'Safari') return `Safari ${m[1]}`;
  const names = { EdgA: 'Edge', Edg: 'Edge', OPR: 'Opera', FxiOS: 'Firefox', CriOS: 'Chrome', SamsungBrowser: 'Samsung Internet' };
  return `${names[m[1]] || m[1]} ${m[2].split('.')[0]}`;
}

async function probeWebGPU() {
  if (!('gpu' in navigator)) return { available: false };
  try {
    const ad = await navigator.gpu.requestAdapter();
    if (!ad) return { available: false, reason: 'no-adapter' };
    let info = ad.info || null;
    if (!info && typeof ad.requestAdapterInfo === 'function') info = await ad.requestAdapterInfo();
    return {
      available: true,
      vendor: info?.vendor || null,
      architecture: info?.architecture || null,
      device: info?.device || null,
      description: info?.description || null,
      f16: ad.features.has('shader-f16'),
      maxBufferMB: Math.round(ad.limits.maxBufferSize / 1048576),
      maxStorageMB: Math.round(ad.limits.maxStorageBufferBindingSize / 1048576),
    };
  } catch (e) {
    return { available: false, reason: String(e && e.message || e) };
  }
}

function probeGL() {
  try {
    const c = document.createElement('canvas');
    const gl = c.getContext('webgl2') || c.getContext('webgl');
    if (!gl) return null;
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const renderer = ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
    const vendor = ext ? gl.getParameter(ext.UNMASKED_VENDOR_WEBGL) : gl.getParameter(gl.VENDOR);
    const out = { renderer: String(renderer || ''), vendor: String(vendor || ''), webgl2: typeof WebGL2RenderingContext !== 'undefined' && gl instanceof WebGL2RenderingContext };
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    return out;
  } catch {
    return null;
  }
}

export async function probeDevice() {
  const n = navigator;
  const ua = n.userAgent || '';
  const d = {
    time: new Date().toISOString(),
    ua,
    os: guessOS(ua),
    browser: guessBrowser(ua),
    cores: n.hardwareConcurrency || null,
    memoryGB: n.deviceMemory || null,
    coi: self.crossOriginIsolated === true,
    sab: typeof SharedArrayBuffer !== 'undefined',
    secure: self.isSecureContext === true,
    screen: { w: screen.width, h: screen.height, dpr: Math.round((devicePixelRatio || 1) * 100) / 100 },
    touch: (n.maxTouchPoints || 0) > 0,
    model: null,
    mobile: /Mobi|Android|iPhone|iPad/i.test(ua),
  };

  if (n.userAgentData) {
    d.mobile = !!n.userAgentData.mobile;
    try {
      const h = await n.userAgentData.getHighEntropyValues(['model', 'platform', 'platformVersion', 'architecture', 'bitness', 'fullVersionList']);
      d.model = h.model || null;
      d.arch = [h.architecture, h.bitness].filter(Boolean).join(' ') || null;
      if (h.platform === 'Android' && h.platformVersion) d.os = `Android ${h.platformVersion.split('.')[0]}`;
      if (h.platform === 'Windows' && h.platformVersion) d.os = parseInt(h.platformVersion, 10) >= 13 ? 'Windows 11' : 'Windows 10';
      const brand = (h.fullVersionList || []).find((b) => !/Not.?A.?Brand|Chromium/i.test(b.brand));
      if (brand) d.browser = `${brand.brand.replace('Google ', '')} ${brand.version.split('.')[0]}`;
    } catch { /* blocked by permissions policy: fine */ }
  }

  const [fSimd, fRelaxed, fThreads, fBulk, fJspi, fMem64, fExc] = await Promise.all([
    simd(), relaxedSimd(), threads(), bulkMemory(), jspi(), memory64(), exceptions(),
  ].map((p) => p.catch(() => false)));
  d.wasm = {
    available: typeof WebAssembly === 'object',
    simd: fSimd, relaxedSimd: fRelaxed, threads: fThreads, bulkMemory: fBulk,
    jspi: fJspi, memory64: fMem64, exceptions: fExc,
  };

  d.gpu = await probeWebGPU();
  d.gl = probeGL();

  try {
    if (n.storage?.estimate) {
      const e = await n.storage.estimate();
      d.storage = { quotaMB: Math.round((e.quota || 0) / 1048576), usageMB: Math.round((e.usage || 0) / 1048576) };
    }
  } catch { /* ignore */ }

  try {
    if (n.getBattery) {
      const b = await n.getBattery();
      d.battery = { level: Math.round(b.level * 100), charging: b.charging };
    }
  } catch { /* ignore */ }

  if (n.connection) {
    d.net = { type: n.connection.effectiveType || null, saveData: !!n.connection.saveData, downlinkMbps: n.connection.downlink ?? null };
  }
  if (performance.memory?.jsHeapSizeLimit) d.jsHeapLimitMB = Math.round(performance.memory.jsHeapSizeLimit / 1048576);
  try { d.sensors = sensorInventory(); } catch { /* ignore */ }
  return d;
}

// A friendly one-line name for the device.
export function deviceName(d, fallback = 'Perangkat ini') {
  if (!d) return fallback;
  const parts = [];
  if (d.model && d.model !== 'K') parts.push(d.model);
  else if (/iPhone/.test(d.ua)) parts.push('iPhone');
  else if (/iPad/.test(d.ua)) parts.push('iPad');
  if (d.os) parts.push(d.os);
  return parts.join(', ') || fallback;
}

export function gpuName(d) {
  if (d?.gl?.renderer) {
    return d.gl.renderer.replace(/^ANGLE \((.*)\)$/, '$1').replace(/, (OpenGL|Vulkan|Direct3D).*$/i, '').replace(/\s+\(0x[0-9A-F]+\)/gi, '').slice(0, 60);
  }
  if (d?.gpu?.available) return [d.gpu.vendor, d.gpu.architecture].filter(Boolean).join(' ') || 'WebGPU';
  return null;
}
