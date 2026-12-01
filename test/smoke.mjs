// Headless smoke test: node test/smoke.mjs [--full]
// Needs a local Chrome (CHROME=/path/to/chrome) and the dev servers:
//   PORT=8080 node scripts/serve.mjs   and   PORT=8081 node scripts/serve.mjs --no-coi
import puppeteer from 'puppeteer-core';
import { mkdirSync } from 'node:fs';

const CHROME = process.env.CHROME || '/usr/bin/google-chrome';
const full = process.argv.includes('--full');
const out = 'test/out';
mkdirSync(out, { recursive: true });

const browser = await puppeteer.launch({
  executablePath: CHROME,
  headless: true,
  args: ['--no-sandbox', '--disable-dev-shm-usage', '--enable-features=SharedArrayBuffer'],
});
const log = (...a) => console.log('[smoke]', ...a);

async function open(url, viewport) {
  const page = await browser.newPage();
  await page.setViewport(viewport);
  page.on('console', (m) => { if (['error', 'warn'].includes(m.type())) log(`console.${m.type()}:`, m.text().slice(0, 300)); });
  page.on('pageerror', (e) => log('pageerror:', e.message));
  page.on('requestfailed', (r) => log('requestfailed:', r.url(), r.failure()?.errorText));
  await page.goto(url, { waitUntil: 'load' });
  await page.waitForFunction(() => document.documentElement.classList.contains('ready'), { timeout: 30000 });
  return page;
}

// 1. Native isolation (8080), phone-sized viewport
const phone = { width: 390, height: 844, deviceScaleFactor: 2, isMobile: true, hasTouch: true };
const page = await open('http://localhost:8080/', phone);
const dev = await page.evaluate(() => window.permacomptest.state.device);
log('device', JSON.stringify({ coi: dev.coi, cores: dev.cores, mem: dev.memoryGB, wasm: dev.wasm, gpu: dev.gpu?.available, browser: dev.browser, os: dev.os }));
await page.screenshot({ path: `${out}/01-idle-phone.png`, fullPage: true });

// Configure: everything, quick mode, local tiny LLM, 6 s endurance
await page.evaluate((full) => {
  const sel = document.getElementById('o-sus-sec');
  sel.append(new Option('6', '6'));
  sel.value = '6';
  for (const id of ['t-cpu', 't-sustain', 't-cls', 't-det', 't-llm']) document.getElementById(id).checked = true;
  document.getElementById('o-det-11').checked = full;
  document.getElementById('o-quick').checked = !full;
  document.getElementById('o-llm-url').value = location.origin + '/test/fixtures/tiny-random-llama.gguf';
  document.getElementById('o-llm-url').dispatchEvent(new Event('input'));
  document.getElementById('t-llm').dispatchEvent(new Event('change'));
}, full);
const t0 = Date.now();
await page.click('#startBtn');
await page.waitForFunction(() => window.permacomptest.state.running === true, { timeout: 10000 });
await new Promise((r) => setTimeout(r, 2500));
await page.screenshot({ path: `${out}/02-running-phone.png` });
await page.waitForFunction(() => window.permacomptest.state.running === false, { timeout: 600000, polling: 1000 });
log(`run took ${((Date.now() - t0) / 1000).toFixed(1)} s`);
const R = await page.evaluate(() => {
  const R = window.permacomptest.state.R;
  return JSON.parse(JSON.stringify({ errors: R.errors, cpu: R.cpu, wasmMemMB: R.wasmMemMB, sustain: R.sustain, vision: R.vision, llm: R.llm, hidden: R.hidden }));
});
log('errors', JSON.stringify(R.errors));
if (R.cpu) log('cpu st gemm', JSON.stringify(R.cpu.st.gemm), 'mt', R.cpu.mt.gemm.total.toFixed(1), 'read', R.cpu.st.readGBs.toFixed(1), R.cpu.mt.read.total.toFixed(1), 'scaling', R.cpu.mt.scaling.toFixed(2));
log('wasmMemMB', R.wasmMemMB);
if (R.sustain) log('sustain', JSON.stringify({ series: R.sustain.series.map((x) => +x.toFixed(1)), ratio: R.sustain.ratio.toFixed(2) }));
for (const [id, v] of Object.entries(R.vision || {})) {
  for (const s of Object.values(v.sizes)) log(`vision ${id} ${s.size}: median ${s.latency.median.toFixed(1)} ms, fps ${s.fps.toFixed(1)}, threads ${v.threads}, pred ${s.pred.slice(0, 5).map((p) => `${p.label}:${p.score.toFixed(2)}`).join(' ')}`);
}
for (const m of R.llm || []) log(`llm ${m.name}: pp ${m.pp?.toFixed(1)} tg ${m.tg?.toFixed(1)} threads ${m.threads} mt ${m.multithread} load ${m.loadMs?.toFixed(0)} ms runs ${JSON.stringify(m.runs)}`);
await page.screenshot({ path: `${out}/03-results-phone.png`, fullPage: true });

// Share link round trip
const link = await page.evaluate(async () => {
  const { encodeShare, buildReport } = await import('/js/report.js');
  const code = await encodeShare(buildReport(window.permacomptest.state.R, 'Test device', 'test'));
  return `${location.origin}/#r=${code}`;
});
log('share link length', link.length);
const p2 = await open(link, { width: 1280, height: 900, deviceScaleFactor: 1 });
await new Promise((r) => setTimeout(r, 800));
const banner = await p2.evaluate(() => !document.getElementById('sharedBanner').hidden && document.getElementById('sharedBanner').textContent);
log('shared banner:', banner);
await p2.screenshot({ path: `${out}/04-shared-desktop.png`, fullPage: true });

// 2. GitHub Pages-like host (no headers): the service worker must isolate after one reload
const p3 = await browser.newPage();
p3.on('pageerror', (e) => log('p3 pageerror:', e.message));
await p3.goto('http://localhost:8081/', { waitUntil: 'load' });
await new Promise((r) => setTimeout(r, 4000));
await p3.waitForFunction(() => document.documentElement.classList.contains('ready'), { timeout: 30000 });
log('no-header host: crossOriginIsolated =', await p3.evaluate(() => self.crossOriginIsolated), 'controller =', await p3.evaluate(() => !!navigator.serviceWorker.controller));

// Dark mode screenshot
const p4 = await browser.newPage();
await p4.emulateMediaFeatures([{ name: 'prefers-color-scheme', value: 'dark' }]);
await p4.setViewport(phone);
await p4.goto(link, { waitUntil: 'load' });
await p4.waitForFunction(() => document.documentElement.classList.contains('ready'));
await new Promise((r) => setTimeout(r, 800));
await p4.screenshot({ path: `${out}/05-shared-dark-phone.png`, fullPage: true });

await browser.close();
log('done');
