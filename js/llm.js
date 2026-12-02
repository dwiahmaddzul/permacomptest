// Small language models through wllama (llama.cpp compiled to WebAssembly).
// The benchmark mirrors llama-bench: prompt processing of ~128 tokens (pp) and
// generation of 64 tokens (tg), timed by llama.cpp itself.

// GGUF files are downloaded straight from Hugging Face by the visitor's browser
// and kept in the browser's private storage (OPFS) for the next run.
export const LLM_MODELS = [
  {
    id: 'smollm2-135m',
    name: 'SmolLM2 135M Instruct',
    quant: 'Q8_0',
    bytes: 144811360,
    url: 'https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q8_0.gguf',
    license: 'Apache-2.0',
  },
  {
    id: 'lfm2-350m',
    name: 'LFM2 350M',
    quant: 'Q4_K_M',
    bytes: 229309376,
    url: 'https://huggingface.co/LiquidAI/LFM2-350M-GGUF/resolve/main/LFM2-350M-Q4_K_M.gguf',
    license: 'LFM Open License v1.0',
  },
  {
    id: 'qwen2.5-0.5b',
    name: 'Qwen2.5 0.5B Instruct',
    quant: 'Q4_K_M',
    bytes: 491400032,
    url: 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf',
    license: 'Apache-2.0',
  },
  {
    id: 'lfm2.5-1.2b',
    name: 'LFM2.5 1.2B Instruct',
    quant: 'Q4_K_M',
    bytes: 730895168,
    url: 'https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF/resolve/main/LFM2.5-1.2B-Instruct-Q4_K_M.gguf',
    license: 'LFM Open License v1.0',
  },
];

// Small vision-language models. Files are resolved from the Hugging Face repo
// listing by wllama (model + mmproj projector).
export const VLM_MODELS = [
  {
    id: 'smolvlm-256m',
    name: 'SmolVLM 256M Instruct',
    repo: 'ggml-org/SmolVLM-256M-Instruct-GGUF',
    quant: 'Q8_0',
    mmprojQuant: 'Q8_0',
    approxBytes: 279e6,
    license: 'Apache-2.0',
  },
];

export const VLM_QUESTION = 'Describe this image in one sentence.';

export const WLLAMA_WASM_BYTES = 10838652;
export const WLLAMA_COMPAT_BYTES = 17641894;
// gzip-compressed transfer sizes on GitHub Pages
export const WLLAMA_WASM_WIRE = 3197162;
export const WLLAMA_COMPAT_WIRE = 4900000;

// ~130 tokens of plain English for every tokenizer in the list.
const PROMPT =
  'Many phones are retired while their processors still work. A phone from five years ago has several ' +
  'cores, a few gigabytes of memory, a camera, a microphone and a battery. Permacomputing asks us to keep such ' +
  'hardware useful for as long as possible, and to choose software that fits the hardware instead of buying new ' +
  'hardware to fit the software. A small language model can summarise field notes, a detector can count animals ' +
  'in camera-trap photos, and a sound classifier can listen for birds at dawn. The question is how much work an ' +
  'old phone can do, and how much energy it needs. Write a short field guide';

const SAMPLE_QUESTION = 'In one sentence, why should old phones be reused for computing?';

const quietLogger = { debug() {}, log() {}, warn() {}, error: (...a) => console.error('[wllama]', ...a) };

let wllamaModule = null;
async function getModule() {
  if (!wllamaModule) wllamaModule = await import('../vendor/wllama/wllama.min.js');
  return wllamaModule;
}

function vendorUrl(path) {
  return new URL(`../vendor/${path}`, import.meta.url).href;
}

// A wllama instance with the page's settings (CPU, quiet logs, offline cache).
export async function createWllama() {
  const { Wllama } = await getModule();
  const w = new Wllama(
    { default: vendorUrl('wllama/wllama.wasm') },
    { suppressNativeLog: true, logger: quietLogger, allowOffline: true, parallelDownloads: 3 },
  );
  w.setCompat({ wasm: vendorUrl('wllama-compat/wllama.wasm') });
  return w;
}

export function defaultThreads() {
  const hc = navigator.hardwareConcurrency || 1;
  if (hc <= 4) return hc;
  return Math.min(8, Math.max(4, Math.floor(hc / 2)));
}

// Which model files are already in the browser's storage?
export async function cachedModels() {
  try {
    const { CacheManager } = await getModule();
    const cm = new CacheManager();
    const out = {};
    for (const m of LLM_MODELS) {
      const size = await cm.getSize(await cm.getNameFromURL(m.url));
      out[m.id] = size >= m.bytes * 0.99;
    }
    return out;
  } catch {
    return {};
  }
}

// Is a vision-language model (model + projector) fully saved? Keyed by VLM id.
export async function cachedVlm() {
  try {
    const { CacheManager } = await getModule();
    const list = await new CacheManager().list();
    const out = {};
    for (const v of VLM_MODELS) {
      const key = v.repo.split('/')[1].replace(/-GGUF$/i, '').toLowerCase();
      const files = list.filter((e) => e.name.toLowerCase().includes(key) && e.size > 0 && (!e.metadata?.originalSize || e.size >= e.metadata.originalSize));
      out[v.id] = files.length >= 2;
    }
    return out;
  } catch {
    return {};
  }
}

export async function clearCachedModels() {
  const { CacheManager } = await getModule();
  await new CacheManager().clear();
}

let current = null;
export async function stopLlm() {
  const w = current;
  current = null;
  if (w) { try { await w.exit(); } catch { /* ignore */ } }
}

export async function runLlm({ model, threads, gpu = false, quick = false, onStep, onProgress } = {}) {
  const { Wllama } = await getModule();
  const wllama = new Wllama(
    { default: vendorUrl('wllama/wllama.wasm') },
    { suppressNativeLog: true, logger: quietLogger, allowOffline: true, parallelDownloads: 3 },
  );
  wllama.setCompat({ wasm: vendorUrl('wllama-compat/wllama.wasm') });
  current = wllama;

  const out = { id: model.id, name: model.name, quant: model.quant, bytes: model.bytes, gpu, runs: [] };
  try {
    onStep?.('load', model.id);
    let tDownloaded = null;
    const t0 = performance.now();
    await wllama.loadModelFromUrl(model.url, {
      n_ctx: 1024,
      n_batch: 512,
      n_threads: threads,
      n_gpu_layers: gpu ? 999 : 0,
      rpc_workers: 0,
      progressCallback: ({ loaded, total }) => {
        onProgress?.(loaded, total);
        if (total && loaded >= total && tDownloaded == null) tDownloaded = performance.now();
      },
    });
    const t1 = performance.now();
    out.loadMs = t1 - t0;
    out.downloadMs = tDownloaded ? tDownloaded - t0 : null;
    out.multithread = wllama.isMultithread();
    out.threads = wllama.getNumThreads();
    try { out.libllama = wllama.constructor.getLibllamaVersion(); } catch { /* ignore */ }
    const info = wllama.getLoadedContextInfo();
    out.nLayer = info.n_layer;
    out.nEmbd = info.n_embd;
    out.nCtxTrain = info.n_ctx_train;

    onStep?.('warmup', model.id);
    await wllama.createCompletion({ prompt: 'Hello', max_tokens: 4, temperature: 0, cache_prompt: false });

    const reps = quick ? 1 : 2;
    for (let i = 0; i < reps; i++) {
      onStep?.('bench', model.id, i + 1, reps);
      const r = await wllama.createCompletion({
        prompt: `Run ${i + 1}. ${PROMPT}`,
        max_tokens: quick ? 16 : 64,
        temperature: 0,
        ignore_eos: true,
        cache_prompt: false,
      });
      const tm = r.timings || {};
      out.runs.push({
        promptTokens: tm.prompt_n,
        promptMs: tm.prompt_ms,
        pp: tm.prompt_per_second,
        genTokens: tm.predicted_n,
        genMs: tm.predicted_ms,
        tg: tm.predicted_per_second,
      });
      if ((tm.prompt_ms || 0) + (tm.predicted_ms || 0) > 20000) break; // slow device: one run is enough
    }
    const avg = (k) => out.runs.reduce((a, r) => a + (r[k] || 0), 0) / out.runs.length;
    out.pp = avg('pp');
    out.tg = avg('tg');
    out.promptTokens = out.runs[0]?.promptTokens;
    out.genTokens = out.runs[0]?.genTokens;

    if (info.has_chat && !quick) {
      onStep?.('sample', model.id);
      try {
        const c = await wllama.createChatCompletion({
          messages: [{ role: 'user', content: SAMPLE_QUESTION }],
          max_tokens: 60,
          temperature: 0.3,
        });
        out.sample = { question: SAMPLE_QUESTION, answer: (c.choices?.[0]?.message?.content || '').trim() };
      } catch { /* the template may be missing; the numbers still count */ }
    }
  } finally {
    current = null;
    try { await wllama.exit(); } catch { /* ignore */ }
  }
  return out;
}

// For a custom URL typed by the visitor.
export function customModel(url) {
  const name = decodeURIComponent(url.split('/').pop() || 'model.gguf').replace(/\?.*$/, '');
  return { id: 'custom', name, quant: (name.match(/(Q\d_[A-Z0-9_]+|F16|BF16|F32|IQ\d_[A-Z]+)/i) || [''])[0].toUpperCase(), bytes: null, url, license: '?' };
}

// Vision-language model: describe one photo, timed end to end.
export async function runVlm({ model, threads, gpu = false, imageUrl, onStep, onProgress } = {}) {
  const { Wllama } = await getModule();
  const wllama = new Wllama(
    { default: vendorUrl('wllama/wllama.wasm') },
    { suppressNativeLog: true, logger: quietLogger, allowOffline: true, parallelDownloads: 3 },
  );
  wllama.setCompat({ wasm: vendorUrl('wllama-compat/wllama.wasm') });
  current = wllama;
  const out = { id: model.id, name: model.name, quant: model.quant, approxBytes: model.approxBytes, gpu };
  try {
    onStep?.('load', model.id);
    const t0 = performance.now();
    await wllama.loadModelFromHF(
      { repo: model.repo, quant: model.quant, mmprojQuant: model.mmprojQuant },
      {
        n_ctx: 4096,
        n_batch: 512,
        n_threads: threads,
        n_gpu_layers: gpu ? 999 : 0,
        rpc_workers: 0,
        progressCallback: ({ loaded, total }) => onProgress?.(loaded, total),
      },
    );
    out.loadMs = performance.now() - t0;
    out.multithread = wllama.isMultithread();
    out.threads = wllama.getNumThreads();
    const image = await fetch(imageUrl).then((r) => r.arrayBuffer());
    onStep?.('describe', model.id);
    const t1 = performance.now();
    const r = await wllama.createChatCompletion({
      messages: [{ role: 'user', content: [{ type: 'image', data: image }, { type: 'text', text: VLM_QUESTION }] }],
      max_tokens: 40,
      temperature: 0,
    });
    out.totalMs = performance.now() - t1;
    const tm = r.timings || {};
    out.promptTokens = tm.prompt_n;
    out.promptMs = tm.prompt_ms;
    out.genTokens = tm.predicted_n;
    out.tg = tm.predicted_per_second;
    out.caption = (r.choices?.[0]?.message?.content || '').trim();
    out.question = VLM_QUESTION;
  } finally {
    current = null;
    try { await wllama.exit(); } catch { /* ignore */ }
  }
  return out;
}
