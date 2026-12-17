// Visual-only Auto-AVSR, quantized by eschmechel. Research and noncommercial use.
// This module downloads public assets only. Frames never enter a network request.
import {model, vocabulary} from './model-assets.js';
import {readAsset} from './transfer.js';

const runtimeBase = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.30.0/dist/';
const frameSize = 88 * 88;
const normalized = Float32Array.from({ length: 256 }, (_, p) => (p / 255 - 0.421) / 0.165);
const report = (progress, step) => self.postMessage({ type: 'progress', progress, step });

// Two tabs opened together should share the first transfer. Check the cache
// inside the lock so a waiting tab sees the copy saved by the first one.
async function loadWeights(cache) {
  let locks;
  try { locks = navigator.locks; } catch { /* Optional in private browsers. */ }
  if (!cache || !locks) return readAsset(cache, model, report);
  try {
    return await locks.request('liplight-english-v1', () => readAsset(cache, model, report));
  } catch (error) {
    if (error.name !== 'SecurityError') throw error;
    return readAsset(cache, model, report);
  }
}

// The local list is optional. If unavailable, keep visual beam search active.
async function wordRanks() {
  try {
    const response = await fetch(new URL('./words.txt', import.meta.url), { priority: 'high', signal: AbortSignal.timeout(8000) });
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

async function startRuntime() {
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

  // The first session loads and compiles WASM. Overlap that work with the
  // model transfer using a 66-byte ONNX Identity graph (float[1], opset 13).
  const identity = Uint8Array.from(atob(
    'CAg6OgoQCgF4EgF5IghJZGVudGl0eRIEd2FybVoPCgF4EgoKCAgBEgQKAggBYg8KAXkSCgoICAESBAoCCAFCAhAN'
  ), c => c.charCodeAt(0));
  try {
    const warmup = await ort.InferenceSession.create(identity, { executionProviders: ['wasm'] });
    await warmup.release();
  } catch { /* The full reader below still has to load and pass its own test. */ }
  return ort;
}

async function openCache() {
  try { return await self.caches.open('liplight-english-v1'); } catch { return null; }
}

async function loadVocabulary(cache) {
  const vocab = await readAsset(cache, vocabulary);
  const tokens = JSON.parse(new TextDecoder().decode(vocab));
  if (tokens.length !== 5049 || !tokens.every(t => typeof t === 'string')) {
    throw new Error('Invalid English vocabulary. Please try again.');
  }
  return tokens;
}

async function load() {
  report(0, 'Loading English reader');
  if (!self.crypto?.subtle || !self.WebAssembly) {
    throw new Error('English requires a modern browser and a secure HTTPS page.');
  }

  const cache = openCache();
  const [ort, {decode}, words, tokens, weights] = await Promise.all([
    startRuntime(),
    import('./decode.js'),
    wordRanks(),
    cache.then(loadVocabulary),
    cache.then(loadWeights),
  ]);
  report(0.87, 'Starting English captions on this device');
  let session;
  try {
    session = await ort.InferenceSession.create(weights, { executionProviders: ['wasm'] });
    const reader = { ort, session, tokens, words, decode };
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

let reader, decision;
async function handle({ type, id, pixels, refine = true, hints, speculative, previews = true }) {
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
  const options = {words:reader.words, hints};
  if (!refine) {
    let agreement;
    options.onAgreement = share => { agreement = share; };
    const text = reader.decode(scores, reader.tokens, options);
    self.postMessage({type:'result',id,text,agreement});
    return;
  }
  // Only the camera thread knows whether a pause lasted through this pass.
  // Avoid a second expensive inference if motion has already resumed.
  const first = previews ? reader.decode(scores, reader.tokens, options) : '';
  if (speculative) {
    const proceed = await new Promise(resolve => {
      decision = {id, resolve};
      self.postMessage({type:'preview', id, text:first, confirm:true});
    });
    decision = null;
    if (!proceed) {
      self.postMessage({type:'result', id, text:''});
      return;
    }
  } else if (first) self.postMessage({type:'preview', id, text:first});
  // Combine both views of the complete phrase before decoding.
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
  const text = reader.decode(scores, reader.tokens, options);
  self.postMessage({ type: 'result', id, text });
}

// A single WASM session handles one call at a time, even during startup.
let pending = Promise.resolve();
self.onmessage = ({ data }) => {
  // This response must be handled outside the queue whose job awaits it.
  if (data.type === 'check') {
    if (decision?.id === data.id) decision.resolve(data.proceed);
    return;
  }
  pending = pending.then(() => handle(data)).catch(reason => {
    const error = reason?.message || 'Could not read this phrase. Please retry.';
    self.postMessage(data.type === 'infer' ? { type: 'error', id: data.id, error } : { type: 'error', error });
  });
};
