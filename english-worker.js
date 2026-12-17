// Visual-only Auto-AVSR, quantized by eschmechel. Research and noncommercial use.
// This module downloads public assets only. Frames never enter a network request.
import { decode } from './decode.js';

const runtimeBase = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.30.0/dist/';
const modelBase = 'https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx/resolve/9359b251b8d9b8e2d63bada99013bb92eee3b087/';
const vocabulary = {
  file: 'tokens.json', size: 78452,
  sha256: '97f0f20cfebadaf51f7cdb9e7a26835fa0fbd6a956701434e899a4f9934d979c',
};
const model = {
  file: 'lipread_ctc.int8.onnx', size: 203357712,
  sha256: 'da02d72ee472eb3d7d50f7dd309bfe81973acb4cac8bb770dd86aa97872f195b',
};

const frameSize = 88 * 88;
const normalized = Float32Array.from({ length: 256 }, (_, p) => (p / 255 - 0.421) / 0.165);
const report = (progress, step) => self.postMessage({ type: 'progress', progress, step });

async function verified(bytes, asset) {
  if (bytes.length !== asset.size) return false;
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  return Array.from(digest, n => n.toString(16).padStart(2, '0')).join('') === asset.sha256;
}

// Preallocate one buffer, including on hosts that hide Content-Length over CORS.
async function download(asset) {
  const controller = new AbortController();
  let timer;
  const arm = () => {
    clearTimeout(timer);
    timer = setTimeout(() => controller.abort(), 60000);
  };
  arm();
  try {
    const response = await fetch(modelBase + asset.file, {
      mode: 'cors', credentials: 'omit', cache: 'no-store', referrerPolicy: 'no-referrer',
      signal: controller.signal,
    });
    if (!response.ok || !response.body) {
      throw new Error('English download failed (HTTP ' + response.status + '). Please retry.');
    }
    const reader = response.body.getReader();
    const bytes = new Uint8Array(asset.size);
    let offset = 0, percent = -1;
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      arm();
      if (offset + value.length > bytes.length) {
        controller.abort();
        throw new Error('Unexpected English model size. Please try again.');
      }
      bytes.set(value, offset);
      offset += value.length;
      const next = Math.floor(offset * 100 / bytes.length);
      if (asset === model && next !== percent) {
        percent = next;
        report(0.05 + 0.77 * offset / bytes.length, 'Loading English in the background. About 220 MB on first use.');
      }
    }
    if (offset !== bytes.length) throw new Error('The English download was interrupted. Please retry.');
    return bytes;
  } catch (error) {
    if (error instanceof TypeError || error.name === 'AbortError') {
      throw new Error('Could not load English. Check your connection and try again.');
    }
    throw error;
  } finally {
    clearTimeout(timer);
  }
}

async function readAsset(cache, asset) {
  const url = modelBase + asset.file;
  if (cache) {
    try {
      const saved = await cache.match(url);
      if (saved) {
        const bytes = new Uint8Array(await saved.arrayBuffer());
        if (await verified(bytes, asset)) return bytes;
        await cache.delete(url);
      }
    } catch { /* Storage may be unavailable in private browsing. */ }
  }
  const bytes = await download(asset);
  if (asset === model) report(0.83, 'Verifying model');
  if (!(await verified(bytes, asset))) throw new Error('English model verification failed. Please retry.');
  if (cache) {
    try {
      await cache.put(url, new Response(bytes));
    } catch { /* Insufficient quota should not prevent this session. */ }
  }
  return bytes;
}

// Two tabs opened together should share the first transfer. Check the cache
// inside the lock so a waiting tab sees the copy saved by the first one.
async function loadWeights(cache) {
  let locks;
  try { locks = navigator.locks; } catch { /* Optional in private browsers. */ }
  if (!cache || !locks) return readAsset(cache, model);
  try {
    return await locks.request('liplight-english-v1', () => readAsset(cache, model));
  } catch (error) {
    if (error.name !== 'SecurityError') throw error;
    return readAsset(cache, model);
  }
}

// The local list is optional. If unavailable, keep visual beam search active.
async function wordRanks() {
  try {
    const response = await fetch(new URL('./words.txt', import.meta.url), { signal: AbortSignal.timeout(8000) });
    if (!response.ok) return;
    const words = new Map();
    for (const line of (await response.text()).split(/\r?\n/)) {
      const word = line.trim();
      if (word && !words.has(word)) words.set(word, words.size + 1);
    }
    return words;
  } catch { return undefined; }
}

async function run({ ort, session, tokens, words }, values, frames) {
  const video = new ort.Tensor('float32', values, [1, 1, frames, 88, 88]);
  let output;
  try {
    output = (await session.run({ video })).log_probs;
    if (!output || output.data.length !== frames * tokens.length || !output.data.every(Number.isFinite)) {
      throw new Error('The English reader returned invalid scores. Reload and retry.');
    }
    return output.data.slice();
  } finally {
    output?.dispose();
    video.dispose();
  }
}

async function load() {
  report(0, 'Loading English reader');
  if (!self.crypto?.subtle || !self.WebAssembly) {
    throw new Error('English requires a modern browser and a secure HTTPS page.');
  }
  let ort;
  try {
    ort = await import(runtimeBase + 'ort.wasm.min.mjs');
  } catch {
    throw new Error('Could not load ONNX Runtime. Check your connection and retry.');
  }
  ort.env.wasm.wasmPaths = runtimeBase;
  ort.env.wasm.proxy = false;
  ort.env.wasm.numThreads = self.crossOriginIsolated
    ? Math.max(1, Math.min(3, (navigator.hardwareConcurrency || 2) - 1)) : 1;

  let cache;
  try { cache = await self.caches.open('liplight-english-v1'); } catch { /* Optional. */ }
  report(0.02, 'Checking English vocabulary');
  const vocab = await readAsset(cache, vocabulary);
  const tokens = JSON.parse(new TextDecoder().decode(vocab));
  if (tokens.length !== 5049 || !tokens.every(t => typeof t === 'string')) {
    throw new Error('Invalid English vocabulary. Please try again.');
  }
  report(0.05, 'Checking English model');
  const [weights, words] = await Promise.all([loadWeights(cache), wordRanks()]);
  report(0.87, 'Starting English captions on this device');
  let session;
  try {
    session = await ort.InferenceSession.create(weights, { executionProviders: ['wasm'] });
    const reader = { ort, session, tokens, words };
    report(0.96, 'Testing English reader');
    await run(reader, new Float32Array(16 * frameSize), 16);
    report(1, 'English ready');
    return reader;
  } catch (error) {
    if (session) await session.release();
    console.warn('English initialization failed', error);
    throw new Error('Could not start the English reader. Try the latest Chrome with other tabs closed.');
  }
}

let reader;
async function handle({ type, id, pixels, refine = true }) {
  if (type === 'load') {
    reader ??= await load();
    self.postMessage({ type: 'ready' });
    return;
  }
  if (type !== 'infer') return;
  if (!reader) throw new Error('Load English before reading a phrase.');
  const frames = pixels?.length / frameSize;
  if (!(pixels instanceof Uint8Array) || !Number.isInteger(frames) || frames < 1 || frames > 500) {
    throw new Error('Expected 1 to 500 grayscale frames of 88 × 88 pixels.');
  }
  const values = new Float32Array(pixels.length);
  for (let i = 0; i < pixels.length; ++i) values[i] = normalized[pixels[i]];
  const scores = await run(reader, values, frames);
  const first = decode(scores, reader.tokens, {words: reader.words});
  if (!refine) {
    self.postMessage({type:'result',id,text:first});
    return;
  }
  // Drafts stay on the single pass. For final text, use a second horizontal
  // view of the same mouth and combine the two frame distributions before CTC.
  self.postMessage({type:'preview',id,text:first});
  for (let row=0; row<values.length; row+=88) {
    for(let i=0;i<44;i++) {
      const v=values[row+i];
      values[row+i]=values[row+87-i]; values[row+87-i]=v;
    }
  }
  const mirrored=await run(reader, values, frames);
  for (let i=0;i<scores.length;i++) {
    const a=scores[i], b=mirrored[i];
    scores[i]=Math.max(a,b)+Math.log1p(Math.exp(-Math.abs(a-b)))-Math.LN2;
  }
  const text = decode(scores, reader.tokens, {words: reader.words});
  self.postMessage({ type: 'result', id, text });
}

// A single WASM session handles one call at a time, even during startup.
let pending = Promise.resolve();
self.onmessage = ({ data }) => {
  pending = pending.then(() => handle(data)).catch(reason => {
    const error = reason?.message || 'Could not read this phrase. Please retry.';
    self.postMessage(data.type === 'infer' ? { type: 'error', id: data.id, error } : { type: 'error', error });
  });
};
