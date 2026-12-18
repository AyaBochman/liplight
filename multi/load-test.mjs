// Run with node multi/load-test.mjs. No camera, model files or network required.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {loadSessions} from './load.js';

const block = 8 * 1024 * 1024;
const hash = data => createHash('sha256').update(data).digest('hex');
const source = 'https://huggingface.co/example/reader/resolve/' + 'a'.repeat(40) + '/';
const visual = Uint8Array.from({length: 32}, (_, i) => i + 1);
const language = new Uint8Array(2 * block + 17);
for (let i = 0; i < language.length; i++) language[i] = i % 251;

function asset(name, bytes, ranges) {
  const chunks = [];
  for (let i = 0; i < bytes.length; i += block) chunks.push(hash(bytes.subarray(i, i + block)));
  return {
    url: source + name + '.pth', bytes: bytes.length, sha256: hash(bytes), chunks,
    ranges, size: ranges.reduce((n, [, length]) => n + length, 0),
  };
}
const manifest = {
  visual: asset('visual', visual, [[14, 8], [1, 3]]),
  encode: asset('language', language, [[block + 20, 6], [block - 3, 10], [0, 4]]),
  decode: asset('language', language, [[block * 2 - 8, 25], [block + 5, 5]]),
};
delete manifest.decode.chunks;

const starts = [], releases = [], requests = [], progress = [];
const cache = new Map();
const storage = {
  async match(key) { if (cache.has(key)) return new Response(cache.get(key)); },
  async put(key, response) {
    assert.equal(response.status, 200);
    const bytes = new Uint8Array(await response.arrayBuffer());
    assert.ok(key.endsWith('/' + hash(bytes)), 'Only verified blocks may enter the cache');
    cache.set(key, bytes);
  },
};
const ort = {InferenceSession: {
  async create(graph, options) {
    assert.ok(graph instanceof Uint8Array);
    const name = new TextDecoder().decode(graph);
    assert.deepEqual(options.executionProviders, ['wasm']);
    assert.equal(options.externalData.length, 1);
    const [{data, path}] = options.externalData;
    assert.equal(path, 'weights');
    const original = name === 'visual' ? visual : language;
    const expected = manifest[name].ranges.flatMap(([offset, size]) => Array.from(original.subarray(offset, offset + size)));
    assert.deepEqual(Array.from(data), expected);
    starts.push(name);
    return {name, async release() { releases.push(name); }};
  },
}};

let mutate, active = 0, peak = 0;
const originalFetch = globalThis.fetch;
const originalCaches = globalThis.caches;
globalThis.caches = {open: async () => storage};
globalThis.fetch = async (url, options) => {
  options.signal.throwIfAborted();
  if (url instanceof URL) {
    const local = url.pathname.split('/').pop();
    if (local === 'index.json') return Response.json(manifest);
    assert.match(local, /^(visual|encode|decode)\.graph$/);
    return new Response(local.split('.')[0]);
  }
  assert.equal(options.mode, 'cors');
  assert.equal(options.credentials, 'omit');
  assert.equal(options.referrerPolicy, 'no-referrer');
  assert.equal(options.cache, 'no-store');
  const file = url === manifest.visual.url ? visual : language;
  const [, start, end] = /^bytes=(\d+)-(\d+)$/.exec(options.headers.Range).map(Number);
  assert.equal(start % block, 0);
  assert.equal(end, Math.min(start + block, file.length) - 1);
  requests.push(options.headers.Range);
  peak = Math.max(peak, ++active);
  await new Promise(resolve => setTimeout(resolve, 2));
  active--;
  options.signal.throwIfAborted();
  // Simulate an exposed Content-Range and a redirect that hides the header.
  const headers = file === visual ? {} : {'Content-Range': 'bytes ' + start + '-' + end + '/' + file.length};
  const part = file.subarray(start, end + 1);
  return mutate?.(start, part) ?? new Response(part, {status: 206, headers});
};

try {
  const report = p => progress.push(p);
  const last = 'bytes=' + 2 * block + '-' + (language.length - 1);
  const first = manifest.encode.chunks[0];
  // A failed final block must leave prior blocks reusable, even after the
  // visual and encoder sessions were created. Never trust a checksum failure.
  mutate = (start, bytes) => start === 2 * block ? new Response(new Uint8Array(bytes.length), {status: 206}) : null;
  await assert.rejects(loadSessions(ort, report), /checksum/);
  assert.equal(cache.size, 3);
  assert.equal(requests.filter(x => x === last).length, 3);
  assert.equal(requests.length, 6, 'The shared language block must be requested once');
  assert.ok(peak >= 2 && peak <= 6);
  assert.deepEqual(releases, ['visual', 'encode']);

  mutate = null;
  requests.length = starts.length = progress.length = 0;
  const sessions = await loadSessions(ort, report);
  assert.deepEqual(starts, ['visual', 'encode', 'decode']);
  assert.deepEqual(Object.keys(sessions), starts);
  assert.deepEqual(requests, [last]);
  assert.equal(progress[0], 0.02);
  assert.equal(progress.at(-1), 0.9);
  assert.deepEqual(progress, [...progress].sort((a,b) => a - b));

  requests.length = 0;
  await loadSessions(ort, report);
  assert.equal(requests.length, 0);
  const badKey = [...cache.keys()].find(key => key.endsWith(first));
  cache.get(badKey)[0] ^= 1;
  await loadSessions(ort, report);
  assert.deepEqual(requests, ['bytes=0-' + (block - 1)]);

  const stop = new AbortController();
  starts.length = releases.length = 0;
  await assert.rejects(loadSessions(ort, () => {
    if (starts.length === 1) stop.abort();
  }, stop.signal), {name: 'AbortError'});
  assert.deepEqual(releases, ['visual']);

  // Retry a full-file HTTP 200 without reading the full body, then reject a
  // spurious 206 with a mismatched range. A valid retry should still succeed.
  globalThis.caches.open = async () => { throw new Error('Private browsing'); };
  let attempts = 0, cancelled = false;
  mutate = (start, bytes) => {
    if (bytes.length !== visual.length) return;
    if (++attempts === 1) return new Response(new ReadableStream({cancel() { cancelled = true; }}));
    if (attempts === 2) return new Response(bytes, {status: 206, headers: {'Content-Range':'bytes 9-40/50'}});
  };
  await loadSessions(ort, report);
  assert.equal(attempts, 3);
  assert.equal(cancelled, true);

  manifest.decode.ranges[0][1]++;
  await assert.rejects(loadSessions(ort, report), /tensor range/);
  console.log('MultiVSR loader tests passed');
} finally {
  globalThis.fetch = originalFetch;
  if (originalCaches) globalThis.caches = originalCaches;
  else delete globalThis.caches;
}
