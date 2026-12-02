// Live chat with a language model that suits this device: llama.cpp compiled
// to WebAssembly (wllama), on the CPU. What is typed and answered never leaves
// the device and is not stored; only speed numbers are kept for the results.
import { LLM_MODELS, createWllama } from './llm.js';

export const COMFORT_TPS = 5; // about reading speed, with some headroom

const needGB = (bytes) => (bytes * 1.15) / 1e9 + 0.4;
export function fitsRam(model, memoryGB) {
  return !memoryGB || memoryGB >= 8 || !model.bytes || needGB(model.bytes) <= memoryGB * 0.6;
}

// Expected writing speed for every model in the list. Generation reads every
// weight once per token, so speed scales with file size: from a model already
// measured on this device when there is one, otherwise roughly from the
// measured memory bandwidth (llama.cpp in WebAssembly reaches about a third).
export function chatEstimates(R) {
  const memGB = R.device?.memoryGB;
  const chat = R.live?.chat;
  const measured = [
    ...(R.llm || []).filter((l) => l && !l.gpu && Number.isFinite(l.tg) && l.bytes).map((l) => ({ id: l.id, name: l.name, bytes: l.bytes, tg: l.tg })),
    chat?.ok && chat.bytes && Number.isFinite(chat.tg) ? { id: chat.id, name: chat.name, bytes: chat.bytes, tg: chat.tg } : null,
  ].filter(Boolean);
  const ref = [...measured].sort((a, b) => b.bytes - a.bytes)[0] || null;
  const bw = R.cpu?.mt?.read?.total;
  return LLM_MODELS.map((m) => {
    const own = measured.find((x) => x.id === m.id);
    let tg = null;
    let basis = 'none';
    if (own) { tg = own.tg; basis = 'measured'; }
    else if (ref) { tg = ref.tg * (ref.bytes / m.bytes); basis = 'scaled'; }
    else if (bw) { tg = (0.3 * bw * 1e9) / m.bytes; basis = 'bandwidth'; }
    return { model: m, tg, basis, ref: ref?.name || null, ram: fitsRam(m, memGB) };
  });
}

// The largest model that still writes comfortably and fits in memory.
export function recommendChatModel(R) {
  const est = chatEstimates(R);
  const ok = est.filter((e) => e.ram && e.tg != null && e.tg >= COMFORT_TPS);
  if (ok.length) return ok[ok.length - 1];
  return est.find((e) => e.ram) || est[0];
}

const SYSTEM = {
  id: 'Kamu asisten untuk pekerjaan lapangan. Jawab singkat dan jelas, dalam bahasa yang dipakai pengguna.',
  en: 'You are an assistant for field work. Answer briefly and clearly, in the language the user writes in.',
};

export class ChatSession {
  constructor({ model, threads = 1, lang = 'id' } = {}) {
    this.model = model;
    this.threads = threads;
    this.lang = lang;
    this.history = [];
    this.turns = [];
    this.busy = false;
  }

  async load({ onProgress } = {}) {
    this.w = await createWllama();
    const t0 = performance.now();
    await this.w.loadModelFromUrl(this.model.url, {
      n_ctx: 2048,
      n_batch: 512,
      n_threads: this.threads,
      n_gpu_layers: 0,
      rpc_workers: 0,
      progressCallback: ({ loaded, total }) => onProgress?.(loaded, total),
    });
    this.loadMs = performance.now() - t0;
    this.hasChat = !!this.w.getLoadedContextInfo().has_chat;
    this.threadsUsed = this.w.getNumThreads();
    return { loadMs: this.loadMs, threads: this.threadsUsed, hasChat: this.hasChat };
  }

  // One question. onText(answerSoFar) streams the answer as it is written.
  async ask(text, { onText, signal } = {}) {
    const t0 = performance.now();
    let out = '';
    let pieces = 0;
    let tFirst = null;
    let timings = null;
    let stopped = false;
    const onData = (chunk) => {
      const c = chunk.choices?.[0];
      const d = c?.delta?.content ?? c?.text;
      if (d) {
        if (tFirst == null) tFirst = performance.now();
        out += d;
        pieces++;
        onText?.(out);
      }
      if (chunk.timings) timings = chunk.timings;
    };
    const system = SYSTEM[this.lang] || SYSTEM.en;
    const recent = this.history.slice(-6);
    try {
      if (this.hasChat) {
        await this.w.createChatCompletion({
          messages: [{ role: 'system', content: system }, ...recent, { role: 'user', content: text }],
          stream: true, onData, max_tokens: 200, temperature: 0.6, cache_prompt: true, abortSignal: signal,
        });
      } else {
        // No chat template in the file: a plain transcript works with any model.
        const lines = [system, ...recent.map((m) => `${m.role === 'user' ? 'User' : 'Assistant'}: ${m.content}`), `User: ${text}`, 'Assistant:'];
        await this.w.createCompletion({
          prompt: lines.join('\n'), stream: true, onData, max_tokens: 200, temperature: 0.6, stop: ['\nUser:'], abortSignal: signal,
        });
      }
    } catch (e) {
      if (!signal?.aborted) throw e;
      stopped = true;
    }
    const tEnd = performance.now();
    const genMs = timings?.predicted_ms ?? (tFirst != null ? tEnd - tFirst : null);
    const tokens = timings?.predicted_n ?? pieces;
    const tps = timings?.predicted_per_second ?? (genMs && pieces > 1 ? ((pieces - 1) * 1000) / genMs : null);
    const turn = { tokens, tps, ttftMs: tFirst != null ? tFirst - t0 : null, promptTokens: timings?.prompt_n ?? null, ms: tEnd - t0, stopped };
    this.history.push({ role: 'user', content: text }, { role: 'assistant', content: out.trim() });
    this.turns.push(turn);
    return { text: out.trim(), ...turn };
  }

  // Numbers only: the conversation itself is not kept.
  summary() {
    const med = (xs) => {
      const s = xs.filter(Number.isFinite).sort((a, b) => a - b);
      return s.length ? s[Math.floor(s.length / 2)] : null;
    };
    const good = this.turns.filter((x) => Number.isFinite(x.tps) && x.tokens >= 4);
    return {
      ok: true,
      id: this.model.id, name: this.model.name, quant: this.model.quant, bytes: this.model.bytes,
      threads: this.threadsUsed, loadMs: this.loadMs, turns: this.turns.length,
      tg: med(good.map((x) => x.tps)), ttftMs: med(this.turns.map((x) => x.ttftMs)),
    };
  }

  async close() {
    const w = this.w;
    this.w = null;
    this.history = [];
    if (w) { try { await w.exit(); } catch { /* ignore */ } }
  }
}
