// Headless smoke test: node test/smoke.mjs [--full]
// Needs a local Chrome (CHROME=/path/to/chrome) and the dev servers:
//   PORT=8080 node scripts/serve.mjs   and   PORT=8081 node scripts/serve.mjs --no-coi
import puppeteer from 'puppeteer-core';
import { mkdirSync } from 'node:fs';
import { execSync, spawn } from 'node:child_process';

const CHROME = process.env.CHROME || '/usr/bin/google-chrome';
const full = process.argv.includes('--full');
const out = 'test/out';
mkdirSync(out, { recursive: true });

const browser = await puppeteer.launch({
  executablePath: CHROME,
  headless: true,
  args: ['--no-sandbox', '--disable-dev-shm-usage', '--enable-features=SharedArrayBuffer', '--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream', '--autoplay-policy=no-user-gesture-required'],
});
const log = (...a) => console.log('[smoke]', ...a);

// The service worker serves the page from a versioned set: both version names must match.
{
  const { readFileSync } = await import('node:fs');
  const sw = readFileSync('sw.js', 'utf8').match(/const SHELL = '([^']+)'/)?.[1];
  const app = readFileSync('js/version.js', 'utf8').match(/const SHELL_VERSION = '([^']+)'/)?.[1];
  log('shell versions', sw, app, sw === app ? 'match' : 'MISMATCH');
  if (sw !== app) process.exitCode = 1;
}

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
const TESTS = ['t-cpu', 't-tune', 't-sustain', 't-cls', 't-det', 't-pose', 't-seg', 't-audio', 't-soundscape', 't-sensor', 't-llm', 't-vlm'];
const picked = () => page.evaluate((ids) => ids.filter((id) => document.getElementById(id).checked).map((id) => id.slice(2)).join(','), TESTS);
log('quick preset:', await picked(), '|', await page.$eval('#modeTotal', (e) => e.textContent));

await page.click('.mode[data-mode="lite"]');
log('lite preset:', await picked(), '|', await page.$eval('#modeTotal', (e) => e.textContent));
await page.click('.mode[data-mode="tune"]');
log('tune preset:', await picked(), '|', await page.$eval('#modeTotal', (e) => e.textContent), '|', await page.$eval('#pickCount', (e) => e.textContent));

// The Pro key turns on everything, multimodal included
await page.click('.mode[data-mode="pro"]');
log('pro preset:', await picked(), '|', await page.$eval('#modeTotal', (e) => e.textContent),
  '| pressed:', await page.$$eval('.mode', (bs) => bs.map((b) => `${b.dataset.mode}=${b.getAttribute('aria-pressed')}`).join(' ')));
await page.screenshot({ path: `${out}/01b-pro-phone.png` });

// Configure: everything except the VLM (needs Hugging Face), local tiny LLM, 6 s endurance
await page.evaluate((full) => {
  const sel = document.getElementById('o-sus-sec');
  sel.append(new Option('6', '6'));
  sel.value = '6';
  for (const id of ['t-cpu', 't-tune', 't-sustain', 't-cls', 't-det', 't-pose', 't-seg', 't-audio', 't-soundscape', 't-sensor', 't-llm']) document.getElementById(id).checked = true;
  document.getElementById('t-vlm').checked = false;
  document.getElementById('o-det-11').checked = full;
  document.getElementById('o-audio-big').checked = full;
  document.getElementById('o-llm-gpu').checked = false;
  document.getElementById('o-quick').checked = !full;
  document.getElementById('t-vlm').dispatchEvent(new Event('change'));
  document.getElementById('o-llm-url').value = location.origin + '/test/fixtures/tiny-random-llama.gguf';
  document.getElementById('o-llm-url').dispatchEvent(new Event('input'));
  document.getElementById('t-llm').dispatchEvent(new Event('change'));
}, full);
log('custom selection:', await picked(), '| custom hint shown:', await page.$eval('#modeCustom', (e) => !e.hidden));
// Progress lines in the log, so a stall shows where it happened.
page.on('console', (m) => { if (m.text().startsWith('[tick]')) log(m.text()); });
await page.evaluate(() => { window.__tick = setInterval(() => console.log('[tick]', document.getElementById('lcdStatus').textContent), 10000); });
const t0 = Date.now();
await page.click('#startBtn');
await page.waitForFunction(() => window.permacomptest.state.running === true, { timeout: 10000, polling: 200 });
await new Promise((r) => setTimeout(r, 2500));
await page.screenshot({ path: `${out}/02-running-phone.png` });
await page.waitForFunction(() => window.permacomptest.state.running === false, { timeout: 600000, polling: 1000 });
log(`run took ${((Date.now() - t0) / 1000).toFixed(1)} s`);
await page.evaluate(() => clearInterval(window.__tick));
const R = await page.evaluate(() => {
  const R = window.permacomptest.state.R;
  return JSON.parse(JSON.stringify({ errors: R.errors, cpu: R.cpu, wasmMemMB: R.wasmMemMB, sustain: R.sustain, vision: R.vision, audio: R.audio, soundscape: R.soundscape, sensorAi: R.sensorAi, llm: R.llm, hidden: R.hidden, tune: R.tune }));
});
log('errors', JSON.stringify(R.errors));
if (R.cpu) log('cpu st gemm', JSON.stringify(R.cpu.st.gemm), 'mt', R.cpu.mt.gemm.total.toFixed(1), 'read', R.cpu.st.readGBs.toFixed(1), R.cpu.mt.read.total.toFixed(1), 'scaling', R.cpu.mt.scaling.toFixed(2));
log('wasmMemMB', R.wasmMemMB);
if (R.sustain) log('sustain', JSON.stringify({ series: R.sustain.series.map((x) => +x.toFixed(1)), ratio: R.sustain.ratio.toFixed(2) }));
for (const [id, v] of Object.entries(R.vision || {})) {
  for (const s of Object.values(v.sizes)) log(`vision ${id} ${s.size}: median ${s.latency.median.toFixed(1)} ms, fps ${s.fps.toFixed(1)}, threads ${v.threads}, pred ${s.pred.slice(0, 5).map((p) => `${p.label}:${p.score.toFixed(2)}`).join(' ')}`);
}
for (const [id, a] of Object.entries(R.audio || {})) {
  log(`audio ${id}: clip ${a.clip.latency.median.toFixed(1)} ms (RTF ${a.clip.rtf.toFixed(4)}), window ${a.window.latency.median.toFixed(1)} ms (duty ${(a.window.duty * 100).toFixed(2)}%), threads ${a.threads}`);
  log(`audio ${id} top5: ${a.pred.map((p) => `${p.label}:${p.score.toFixed(2)}`).join(' | ')}; eco: ${a.eco.map((e) => e.label).join(', ')}`);
}
if (R.soundscape) {
  const q = R.soundscape;
  log(`soundscape: ${q.latency.median.toFixed(1)} ms per 10 s (duty ${(q.duty * 100).toFixed(3)}%); birds NDSI ${q.birds.ndsi.toFixed(2)} ACI ${q.birds.aci.toFixed(0)}; engine NDSI ${q.noise.ndsi.toFixed(2)} ACI ${q.noise.aci.toFixed(0)}`);
}
log('roles:', await page.$eval('.roles', (e) => e.innerText.replace(/\n+/g, ' | ')).catch(() => '(none)'));
if (R.sensorAi) {
  const h = R.sensorAi.har;
  log(`sensor AI: feat ${h.featUs.toFixed(1)} us, RF ${h.inferUs.toFixed(1)} us, steps ${h.stepUs.toFixed(1)} us per window; train ${h.trainMs.toFixed(0)} ms (${h.trainWindows} windows), duty ${(h.duty * 100).toFixed(4)}%, synthetic acc ${(h.accSynthetic * 100).toFixed(0)}%; GPS ${R.sensorAi.gps.points} pts Kalman ${R.sensorAi.gps.kalmanMs.toFixed(1)} ms DP ${R.sensorAi.gps.dpMs.toFixed(1)} ms kept ${R.sensorAi.gps.keptPoints}`);
}
for (const id of ['yolo26n-pose', 'yolo26n-seg']) {
  const v = R.vision?.[id];
  const s = v && (v.sizes[640] || v.sizes[320]);
  if (s) log(`${id} sample: ${s.pred.length} dets; first ${JSON.stringify({ label: s.pred[0]?.label, score: s.pred[0]?.score?.toFixed(2), kpts: s.pred[0]?.kpts?.length, maskArea: s.pred[0]?.maskArea })}`);
}
if (R.tune) {
  const T = R.tune;
  log(`tune curves free ${T.curves.free.map((c) => `${c.k}:${c.gflops.toFixed(1)}`).join(' ')} sync ${T.curves.sync.map((c) => `${c.k}:${c.gflops.toFixed(1)}`).join(' ')} kFree ${T.kFree} kSync ${T.kSync}`);
  log(`tune ort ${T.ort.error || T.ort.rows.map((r) => `${r.k}t:${r.ms.toFixed(1)}ms`).join(' ')} best ${T.ort.best?.k} gain ${T.ort.gain?.toFixed(2)} | sizes ${Object.entries(T.sizes || {}).map(([k, v]) => `${k}:${v.ms.toFixed(0)}${v.basis === 'estimate' ? '~' : ''}`).join(' ')}`);
}
log('grade:', await page.$eval('.grade', (e) => e.innerText.replace(/\n+/g, ' | ').slice(0, 400)).catch(() => '(none)'));
log('lcd status:', await page.$eval('#lcdStatus', (e) => e.textContent));
log('tune card:', await page.$eval('.tune', (e) => e.innerText.replace(/\n+/g, ' | ').slice(0, 700)).catch(() => '(none)'));
await page.click('.tune-apply');
log('tune apply:', await page.$eval('.tune-status', (e) => e.textContent), '| saved', await page.evaluate(() => localStorage.getItem('pct-profile')));
log('profile file:', await page.evaluate(async () => {
  const { recipe, profileFile } = await import('/js/tune.js');
  const R = window.permacomptest.state.R;
  const f = profileFile(R, recipe(R, 2), { version: 'test' });
  return JSON.stringify({ schema: f.schema, threads: f.threads, det: [f.detection.track_px, f.detection.count_px, f.detection.trap_px], station: f.station }).slice(0, 300);
}));
log('capability map:\n' + await page.$eval('.verdict', (e) => e.innerText).catch(() => '(none)'));
log('lcd:', await page.$eval('#lcdRows', (e) => e.innerText.replace(/\n/g, ' | ')));
for (const m of R.llm || []) log(`llm ${m.name}: pp ${m.pp?.toFixed(1)} tg ${m.tg?.toFixed(1)} threads ${m.threads} mt ${m.multithread} load ${m.loadMs?.toFixed(0)} ms runs ${JSON.stringify(m.runs)}`);
await page.screenshot({ path: `${out}/03-results-phone.png`, fullPage: true });

// Microphone try-out with Chrome's fake microphone (a beep)
if (await page.$('.mic-btn')) {
  await page.click('.mic-btn');
  await page.waitForSelector('.mic .consent .btn-agree', { timeout: 5000 });
  await page.click('.mic .consent .btn-agree');
  await page.waitForFunction(() => document.querySelector('.mic-out .top5, .mic-out .notice'), { timeout: 30000 }).catch(() => null);
  log('mic:', await page.$eval('.mic-out', (e) => e.innerText.replace(/\n+/g, ' | ').slice(0, 300)).catch(() => '(no output)'));
} else log('mic: no button');

// Live tests: each one shows a consent panel first, then runs.
const liveCard = (key) => `.live-card[data-live="${key}"]`;
const openCard = (key) => page.$eval(liveCard(key), (d) => { d.open = true; });
async function runLiveTest(key, during) {
  await openCard(key);
  await page.click(`${liveCard(key)} .live-start`);
  await page.waitForSelector(`${liveCard(key)} .consent`, { timeout: 5000 });
  const consent = await page.$eval(`${liveCard(key)} .consent`, (e) => e.innerText.replace(/\n+/g, ' | ').slice(0, 160));
  log(`live ${key} consent: ${consent}`);
  await page.click(`${liveCard(key)} .consent .btn-agree`);
  const stopDuring = during ? await during() : null;
  await page.waitForFunction((sel) => document.querySelector(`${sel} .live-result`)?.textContent, { timeout: 90000, polling: 500 }, liveCard(key));
  if (stopDuring) await stopDuring();
  log(`live ${key} result: ${await page.$eval(`${liveCard(key)} .live-result`, (e) => e.textContent)}`);
}
await runLiveTest('camera');
await page.screenshot({ path: `${out}/03b-live-camera.png`, clip: await page.$eval(liveCard('camera'), (e) => { const r = e.getBoundingClientRect(); return { x: 0, y: r.top + window.scrollY, width: 390, height: Math.min(1400, r.height) }; }), captureBeyondViewport: true });
await runLiveTest('motion', async () => {
  // Synthetic phone: 2 s still, then walking at 1.8 Hz.
  await page.evaluate(() => {
    const t0 = performance.now();
    window.__motion = setInterval(() => {
      const t = (performance.now() - t0) / 1000;
      const walk = t > 2 ? 3 * Math.sin(2 * Math.PI * 1.8 * t) : 0;
      window.dispatchEvent(new DeviceMotionEvent('devicemotion', {
        accelerationIncludingGravity: { x: 0.2 + (Math.random() - 0.5) * 0.05, y: 9.7 + walk + (Math.random() - 0.5) * 0.05, z: 0.5 },
        acceleration: { x: 0, y: walk, z: 0 },
        rotationRate: { alpha: 1, beta: 2, gamma: 3 },
        interval: 16,
      }));
    }, 16);
  });
  return () => page.evaluate(() => clearInterval(window.__motion));
});
const origin = new URL(page.url()).origin;
await browser.defaultBrowserContext().overridePermissions(origin, ['geolocation']);
await page.setGeolocation({ latitude: -2.75, longitude: 111.7, accuracy: 8 });
await runLiveTest('gps', async () => {
  let i = 0;
  const timer = setInterval(() => { i++; page.setGeolocation({ latitude: -2.75 + i * 0.00002, longitude: 111.7, accuracy: 6 + (i % 3) }).catch(() => {}); }, 1000);
  return () => clearInterval(timer);
});
// Listening station: indices mode with a 2 s interval against the fake microphone
await page.evaluate(() => {
  const s = document.getElementById('st-interval');
  s.append(new Option('2', '2'));
  s.value = '2';
  document.getElementById('st-mode').value = 'indices';
});
await openCard('station');
log('station ready line:', await page.$eval(`${liveCard('station')} .st-ready`, (e) => e.textContent));
await page.click(`${liveCard('station')} .live-start`);
await page.waitForSelector(`${liveCard('station')} .consent`, { timeout: 5000 });
log('station consent:', await page.$eval(`${liveCard('station')} .consent`, (e) => e.innerText.replace(/\n+/g, ' | ').slice(0, 150)));
await page.click(`${liveCard('station')} .consent .btn-agree`);
await new Promise((r) => setTimeout(r, 11000));
log('station status:', await page.$eval(`${liveCard('station')} .live-status`, (e) => e.textContent));
log('station table rows:', await page.$$eval(`${liveCard('station')} .station-log tbody tr`, (r) => r.length));
await page.click(`${liveCard('station')} .st-dark`);
log('dark screen open:', await page.$eval('.dark-screen', (e) => e.innerText).catch(() => '(none)'));
await page.click('.dark-screen', { count: 2, delay: 50 });
log('dark screen closed:', !(await page.$('.dark-screen')));
log('battery saver:', await page.evaluate(async () => {
  const { ListeningStation } = await import('/js/station.js');
  const s = new ListeningStation({ intervalSec: 60 });
  const at = (level, charging) => { s.battery = { level, charging }; const e = s.effective(); return `${Math.round(level * 100)}%${charging ? '+' : ''}:${e.sec}s/L${e.level}`; };
  return [at(0.8, false), at(0.25, false), at(0.1, false), at(0.1, true)].join(' ');
}));
await page.click(`${liveCard('station')} .live-stop`);
await page.waitForFunction((sel) => document.querySelector(`${sel} .live-result`)?.textContent, { timeout: 10000 }, liveCard('station'));
log('station result:', await page.$eval(`${liveCard('station')} .live-result`, (e) => e.textContent));
log('station csv:', await page.evaluate(async () => {
  const { logToCsv, loadLog } = await import('/js/station.js');
  const csv = logToCsv(loadLog());
  return `${csv.split('\n').length} lines, header ${csv.split('\n')[0]}`;
}));

// Microcontroller protocol: parse sample lines as a board would print them
log('mcu:', await page.evaluate(async () => {
  const { parseLine, summarizeMcu } = await import('/js/serial.js');
  const lines = [
    'I (312) boot: ESP-IDF bootloader',
    '{"pct":1,"type":"hello","board":"Test board","chip":"ESP32-S3","mhz":240,"ram_kb":512,"flash_kb":8192,"fw":"t 0.1"}',
    '{"pct":1,"type":"bench","name":"gemm_f32","variant":"scalar","value":0.25,"unit":"GFLOPS","threads":1}',
    '{"pct":1,"type":"model","name":"bird-tiny","latency_ms":20,"ram_kb":96,"flash_kb":14}',
    '{"pct":1,"type":"power","mA":50,"V":5}',
    '{"pct":1,"type":"done"}',
  ];
  const res = summarizeMcu(lines.map(parseLine).filter(Boolean));
  window.permacomptest.state.R.mcu = res;
  window.permacomptest.render();
  const sec = [...document.querySelectorAll('#resBody section.res')].find((x) => /Test board/.test(x.textContent));
  return `${res.bench.length} bench, ${res.models.length} model, ${res.power.mW} mW, ${res.models[0].mJ} mJ | ${sec ? sec.innerText.replace(/\n+/g, ' | ').slice(0, 220) : 'no section'}`;
}));

const leak = await page.evaluate(async () => {
  const { buildReport } = await import('/js/report.js');
  const json = JSON.stringify(buildReport(window.permacomptest.state.R, '', 'test'));
  return { lat: /"lat"|latitude|-2\.75/.test(json), live: Object.keys(window.permacomptest.state.R.live || {}) };
});
log('report has coordinates:', leak.lat, '| live keys:', leak.live.join(','));
log('capability map (sensor part):\n' + await page.$$eval('.cap-group', (gs) => gs.map((g) => g.innerText).filter((x) => /Sensor|Camera|camera|Sound/.test(x)).join('\n---\n')));
log('roles after live tests:', await page.$eval('.roles', (e) => e.innerText.replace(/\n+/g, ' | ')).catch(() => '(none)'));
await page.screenshot({ path: `${out}/03c-live-section.png`, clip: await page.$eval('#live', (e) => { const r = e.getBoundingClientRect(); return { x: 0, y: r.top + window.scrollY, width: 390, height: Math.min(2400, r.height) }; }), captureBeyondViewport: true });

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
// Offline: run Lite once online (saves the kernels), then reload with the network off.
await p3.evaluate(() => document.querySelector('.mode[data-mode="lite"]').click());
log('offline check preset:', await p3.evaluate(() => [...document.querySelectorAll('.mode')].filter((b) => b.getAttribute('aria-pressed') === 'true').map((b) => b.dataset.mode).join(',')));
await p3.evaluate(() => window.permacomptest.runAll());
await new Promise((r) => setTimeout(r, 1500));
log('offline state online:', await p3.$eval('#offlineState', (e) => e.textContent));
// A real outage: stop the static server (emulated offline mode can bypass the service worker).
const serverDown = (() => { try { execSync("kill $(pgrep -f '[s]cripts/serve.mjs --no-coi')"); return true; } catch { return false; } })();
await new Promise((r) => setTimeout(r, 500));
// Open the page again, as from a home-screen icon (a headless reload during an
// outage can skip the service worker and is not what a person does).
await p3.goto('http://localhost:8081/?offline=1', { waitUntil: 'load' });
await p3.waitForFunction(() => document.documentElement.classList.contains('ready'), { timeout: 30000 });
await p3.evaluate(() => window.permacomptest.runAll());
log('offline run (server stopped): isolated', await p3.evaluate(() => self.crossOriginIsolated), '| errors', await p3.evaluate(() => JSON.stringify(window.permacomptest.state.R.errors)), '| grade', await p3.$eval('.grade-level', (e) => e.textContent).catch(() => '(none)'));
await new Promise((r) => setTimeout(r, 1500));
log('offline state offline:', await p3.$eval('#offlineState', (e) => e.textContent), '| station:', await p3.$eval('.live-card[data-live="station"] .st-ready', (e) => e.textContent));
if (serverDown) spawn(process.execPath, ['scripts/serve.mjs', '--no-coi'], { env: { ...process.env, PORT: '8081' }, detached: true, stdio: 'ignore' }).unref();

// Grade after a short run, then "continue the grading" for the untested levels only,
// then a live chat with the test model (the VLM needs Hugging Face, so it is left out).
const p5 = await open('http://localhost:8080/', phone);
await p5.click('.mode[data-mode="lite"]');
await p5.evaluate(() => window.permacomptest.runAll());
log('grade after lite:', await p5.$eval('.grade', (e) => e.innerText.replace(/\n+/g, ' | ').slice(0, 300)));
await p5.evaluate(() => {
  const u = document.getElementById('o-llm-url');
  u.value = location.origin + '/test/fixtures/tiny-random-llama.gguf';
  u.dispatchEvent(new Event('input'));
  document.getElementById('t-vlm').disabled = true;
  window.permacomptest.render();
});
log('continue choices:', await p5.$$eval('.grade-actions', (as) => as.map((a) => a.innerText.replace(/\n+/g, ' ')).join(' || ')));
await p5.click('.grade-continue:not(.grade-continue-light)');
await p5.waitForFunction(() => window.permacomptest.state.running === true, { timeout: 5000, polling: 100 });
await p5.waitForFunction(() => window.permacomptest.state.running === false, { timeout: 300000, polling: 500 });
log('grade after continue:', await p5.$eval('.grade-level', (e) => e.textContent), '| errors', await p5.evaluate(() => JSON.stringify(window.permacomptest.state.R.errors)),
  '| kept', await p5.evaluate(() => { const R = window.permacomptest.state.R; return [!!R.cpu, !!R.soundscape, Object.keys(R.vision).join('+'), Object.keys(R.audio).join('+'), R.llm.length].join(','); }));
const chat = '.live-card[data-live="chat"]';
await p5.$eval(chat, (d) => { d.open = true; });
await new Promise((r) => setTimeout(r, 800));
log('chat suggestion:', await p5.$eval('#chat-model', (e) => e.selectedOptions[0].textContent), '|', await p5.$eval(`${chat} .chat-why`, (e) => e.textContent));
await p5.select('#chat-model', 'custom');
await p5.click(`${chat} .live-start`);
await p5.waitForSelector(`${chat} .consent`, { timeout: 5000 });
await p5.click(`${chat} .consent .btn-agree`);
await p5.waitForFunction((c) => !document.querySelector(`${c} .chat`).hidden, { timeout: 60000 }, chat);
await p5.click('.chat-idea');
await p5.waitForFunction(() => /token/.test(document.querySelector('.chat-meta')?.textContent || ''), { timeout: 60000 });
await p5.type('.chat-input', 'Halo, apa kabar?');
await p5.keyboard.press('Enter');
await p5.waitForFunction(() => document.querySelectorAll('.chat-meta').length === 2 && /token/.test(document.querySelectorAll('.chat-meta')[1].textContent), { timeout: 60000 });
log('chat turns:', await p5.$$eval('.chat-meta', (ms) => ms.map((m) => m.textContent).join(' || ')));
await p5.click(`${chat} .live-stop`);
await p5.waitForFunction((c) => document.querySelector(`${c} .live-result`).textContent, { timeout: 10000 }, chat);
log('chat result:', await p5.$eval(`${chat} .live-result`, (e) => e.textContent));
log('chat kept (numbers only):', await p5.evaluate(async () => {
  const { buildReport } = await import('/js/report.js');
  const json = JSON.stringify(buildReport(window.permacomptest.state.R, '', 'test'));
  return `${Object.keys(window.permacomptest.state.R.live.chat).join(',')} | question in report: ${/Halo|hornbill|enggang/.test(json)}`;
}));
await p5.close();

// /optimize: measure FP32 against int8, pick int8 for both (whatever this machine
// suggests), and check that the live camera and the station then load int8.
const p6 = await open('http://localhost:8080/optimize/', phone);
log('optimize idle:', await p6.$eval('#lcdRows', (e) => e.innerText.replace(/\n+/g, ' | ')));
log('optimize sizes match models/variants.json:', await p6.evaluate(async () => {
  const v = (await (await fetch('models/variants.json')).json()).variants;
  const { VISION_MODELS } = await import('/js/vision.js');
  const { AUDIO_MODELS } = await import('/js/audio.js');
  return v['yolo26n-int8'].bytes === VISION_MODELS['yolo26n-int8'].bytes && v['efficientat-mn04-int8'].bytes === AUDIO_MODELS['efficientat-mn04-int8'].bytes;
}));
await p6.click('#runBtn');
await p6.waitForFunction(() => window.permacomptestOptimize.state.running === true, { timeout: 5000, polling: 100 });
await p6.waitForFunction(() => window.permacomptestOptimize.state.running === false, { timeout: 240000, polling: 500 });
log('optimize measured:', await p6.$eval('#lcdStatus', (e) => e.textContent), '|', await p6.$eval('#lcdRows', (e) => e.innerText.replace(/\n+/g, ' | ')));
log('optimize suggestions:', await p6.$$eval('.opt-card', (cs) => cs.map((c) => c.querySelector('.opt-verdict').innerText.replace(/\n+/g, ' ')).join(' || ')));
await p6.screenshot({ path: `${out}/06-optimize-phone.png`, fullPage: true });
await p6.click('input[name="pick-det"][value="yolo26n-int8"]');
await p6.click('input[name="pick-sound"][value="efficientat-mn04-int8"]');
await p6.click('#applyBtn');
log('optimize applied:', await p6.$eval('#applyStatus', (e) => e.textContent));
log('optimize json:', await p6.evaluate(() => {
  const f = window.permacomptestOptimize.resultFile();
  return `${f.schema}, ${f.threads} threads, in use ${JSON.stringify(f.in_use)}, det x${f.detection.int8_speedup} (${f.detection.int8_faster_rounds}) f1 ${f.detection.agreement.f1}, sound x${f.sound.int8_speedup} top1 ${f.sound.agreement.top1}`;
}));
await p6.close();
const p7 = await open('http://localhost:8080/', phone);
const cam7 = '.live-card[data-live="camera"]';
await p7.$eval(cam7, (d) => { d.open = true; });
await p7.click(`${cam7} .live-start`);
await p7.waitForSelector(`${cam7} .consent`, { timeout: 5000 });
await p7.click(`${cam7} .consent .btn-agree`);
await p7.waitForFunction((c) => document.querySelector(`${c} .live-result`)?.textContent, { timeout: 90000, polling: 500 }, cam7);
log('live camera after optimize:', await p7.evaluate(() => window.permacomptest.state.R.live.camera.model), '|', await p7.$eval(`${cam7} .live-result`, (e) => e.textContent));
await p7.evaluate(() => {
  const s = document.getElementById('st-interval');
  s.append(new Option('2', '2'));
  s.value = '2';
  document.getElementById('st-mode').value = 'model';
});
const st7 = '.live-card[data-live="station"]';
await p7.$eval(st7, (d) => { d.open = true; });
await p7.click(`${st7} .live-start`);
await p7.waitForSelector(`${st7} .consent`, { timeout: 5000 });
await p7.click(`${st7} .consent .btn-agree`);
await new Promise((r) => setTimeout(r, 12000));
await p7.click(`${st7} .live-stop`);
await p7.waitForFunction((c) => document.querySelector(`${c} .live-result`)?.textContent, { timeout: 10000 }, st7);
log('station after optimize:', await p7.evaluate(async () => {
  const { loadLog } = await import('/js/station.js');
  const log = loadLog();
  const start = [...log].reverse().find((x) => x.type === 'start');
  const tagged = log.filter((x) => x.type === 'entry' && x.t >= start.t && x.top).length;
  return `${start.mode} with ${start.model}, ${tagged} tagged windows`;
}), '|', await p7.$eval(`${st7} .live-result`, (e) => e.textContent));
await p7.close();
// Same page through the service worker on the header-less host, typed without the slash.
const p8 = await browser.newPage();
p8.on('pageerror', (e) => log('p8 pageerror:', e.message));
await p8.goto('http://localhost:8081/optimize', { waitUntil: 'load' });
await p8.waitForFunction(() => document.documentElement.classList.contains('ready'), { timeout: 30000 });
log('optimize via service worker:', p8.url(), '| isolated', await p8.evaluate(() => self.crossOriginIsolated), '| home link', await p8.$eval('.top-link', (a) => a.href), '| skip link', await p8.$eval('.skip', (a) => a.href));
await p8.close();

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
