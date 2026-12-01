// Microcontroller results over Web Serial. The page only reads: a board that
// runs PermaCompTest-compatible firmware prints one JSON object per line
// (protocol in docs/MCU.md) and the page collects them. Nothing is flashed.
export const MCU_PROTOCOL = 1;

export function serialSupported() {
  return typeof navigator !== 'undefined' && 'serial' in navigator;
}

// One line of output -> a protocol message, or null for anything else (boot logs etc.).
export function parseLine(line) {
  const s = line.trim();
  if (!s.startsWith('{') || !s.endsWith('}')) return null;
  try {
    const m = JSON.parse(s);
    if (m && m.pct === MCU_PROTOCOL && typeof m.type === 'string') return m;
  } catch { /* not JSON */ }
  return null;
}

const num = (v) => (Number.isFinite(v) ? v : null);

// Fold the messages into a small result object for the report.
export function summarizeMcu(msgs) {
  const out = { board: null, bench: [], models: [], power: null, done: false, lines: msgs.length };
  const p = [];
  for (const m of msgs) {
    if (m.type === 'hello') {
      out.board = {
        name: String(m.board || '?').slice(0, 60), chip: m.chip ? String(m.chip).slice(0, 40) : null,
        mhz: num(m.mhz), ramKB: num(m.ram_kb), flashKB: num(m.flash_kb), fw: m.fw ? String(m.fw).slice(0, 40) : null,
      };
    } else if (m.type === 'bench' && m.name && Number.isFinite(m.value)) {
      out.bench.push({ name: String(m.name).slice(0, 40), variant: m.variant ? String(m.variant).slice(0, 20) : null, value: m.value, unit: String(m.unit || '').slice(0, 12), threads: num(m.threads) });
    } else if (m.type === 'model' && m.name) {
      out.models.push({ name: String(m.name).slice(0, 40), ms: num(m.latency_ms), ramKB: num(m.ram_kb), flashKB: num(m.flash_kb), score: num(m.score), metric: m.metric ? String(m.metric).slice(0, 20) : null });
    } else if (m.type === 'power' && Number.isFinite(m.mA)) {
      p.push({ mA: m.mA, V: Number.isFinite(m.V) ? m.V : null });
    } else if (m.type === 'done') {
      out.done = true;
    }
  }
  if (p.length) {
    const mA = p.reduce((s, x) => s + x.mA, 0) / p.length;
    const vs = p.filter((x) => x.V != null);
    const V = vs.length ? vs.reduce((s, x) => s + x.V, 0) / vs.length : null;
    out.power = { samples: p.length, mA, V, mW: V != null ? mA * V : null };
    // energy per inference = mean power x latency (rough: assumes the samples cover the inference runs)
    if (out.power.mW != null) for (const md of out.models) if (md.ms != null) md.mJ = (out.power.mW * md.ms) / 1000;
  }
  return out;
}

// Ask for a port (must be called from a tap), then read lines until `done`,
// `seconds` pass, or the signal aborts.
export async function readBoard({ baudRate = 115200, seconds = 60, onMessage, onStatus, signal } = {}) {
  const port = await navigator.serial.requestPort();
  await port.open({ baudRate });
  onStatus?.('open');
  const msgs = [];
  const decoder = new TextDecoderStream();
  const closed = port.readable.pipeTo(decoder.writable).catch(() => {});
  const reader = decoder.readable.getReader();
  let buf = '';
  const t0 = performance.now();
  const timer = setTimeout(() => reader.cancel().catch(() => {}), seconds * 1000);
  const onAbort = () => reader.cancel().catch(() => {});
  signal?.addEventListener('abort', onAbort);
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += value;
      let i;
      while ((i = buf.indexOf('\n')) >= 0) {
        const line = buf.slice(0, i);
        buf = buf.slice(i + 1);
        const m = parseLine(line);
        if (m) {
          msgs.push(m);
          onMessage?.(m, (performance.now() - t0) / 1000);
          if (m.type === 'done') { await reader.cancel().catch(() => {}); break; }
        }
      }
      if (buf.length > 65536) buf = buf.slice(-4096);
    }
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener('abort', onAbort);
    try { reader.releaseLock(); } catch { /* ignore */ }
    await closed;
    try { await port.close(); } catch { /* ignore */ }
  }
  return summarizeMcu(msgs);
}
