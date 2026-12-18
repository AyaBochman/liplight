// Worker only. The checkpoint files are opaque byte sources. Only local ONNX
// graphs run, and only the tensor slices listed in our manifest reach WASM.
const block = 8 * 1024 * 1024;
const parallel = 6;
const names = ['visual', 'encode', 'decode'];

// Split each tensor at block boundaries. One source block can supply slices
// to both the encoder and the decoder, even in a browser without storage.
function plan(index) {
  const {visual, encode, decode} = index;
  if (decode.url !== encode.url || decode.bytes !== encode.bytes || decode.sha256 !== encode.sha256) {
    throw new Error('Mismatched language model files');
  }
  for (const file of [visual, encode]) {
    const url = new URL(file.url);
    if (url.origin !== 'https://huggingface.co' || !/\/resolve\/[a-f0-9]{40}\//.test(url.pathname) ||
        !Number.isSafeInteger(file.bytes) || file.bytes <= 0 ||
        file.chunks?.length !== Math.ceil(file.bytes / block) ||
        !file.chunks.every(hash => /^[a-f0-9]{64}$/.test(hash))) {
      throw new Error('Invalid language model manifest');
    }
  }
  const jobs = new Map();
  for (const name of names) {
    const file = name === 'visual' ? visual : encode;
    let dest = 0;
    for (let [offset, length] of index[name].ranges) {
      if (!Number.isSafeInteger(offset) || offset < 0 || !Number.isSafeInteger(length) ||
          length <= 0 || offset + length > file.bytes) throw new Error('Invalid tensor range');
      while (length > 0) {
        const i = Math.floor(offset / block);
        const start = i * block;
        const key = file.url + '#' + i;
        if (!jobs.has(key)) {
          jobs.set(key, {
            file, start, size: Math.min(block, file.bytes - start), hash: file.chunks[i],
            decoderOnly: name === 'decode', copies: [],
          });
        }
        const within = offset - start;
        const count = Math.min(length, block - within);
        jobs.get(key).copies.push({name, dest, within, count});
        offset += count;
        dest += count;
        length -= count;
      }
    }
    if (dest !== index[name].size || !dest) throw new Error('Invalid tensor size');
  }
  return [...jobs.values()];
}

async function verified(response, job) {
  const bytes = new Uint8Array(job.size);
  const reader = response.body.getReader();
  let offset = 0;
  while (true) {
    const {value, done} = await reader.read();
    if (done) break;
    if (offset + value.length > bytes.length) {
      await reader.cancel();
      throw new Error('Oversized language model block');
    }
    bytes.set(value, offset);
    offset += value.length;
  }
  if (offset !== bytes.length) throw new Error('Truncated language model block');
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  if (Array.from(digest, n => n.toString(16).padStart(2, '0')).join('') !== job.hash) {
    throw new Error('Invalid language model checksum');
  }
  return bytes;
}

async function download(job, signal) {
  const {start, size, file} = job;
  const range = start + '-' + (start + size - 1);
  for (let attempt = 0; ; attempt++) {
    signal.throwIfAborted();
    try {
      const response = await fetch(file.url, {
        mode: 'cors', credentials: 'omit', referrerPolicy: 'no-referrer', cache: 'no-store',
        headers: {Range: 'bytes=' + range},
        signal: AbortSignal.any([signal, AbortSignal.timeout(120000)]),
      });
      // Some CORS responses hide Content-Range. The exact length and SHA-256
      // are mandatory even when that header is unavailable.
      const actual = response.headers.get('Content-Range');
      if (response.status !== 206 || (actual && actual !== 'bytes ' + range + '/' + file.bytes)) {
        await response.body?.cancel();
        throw new Error('Unexpected range response (HTTP ' + response.status + ')');
      }
      return await verified(response, job);
    } catch (error) {
      signal.throwIfAborted();
      if (attempt === 2) throw error;
      await new Promise(resolve => setTimeout(resolve, 300 * (attempt + 1)));
    }
  }
}

async function readBlock(cache, job, signal) {
  // Store verified 200 responses under content hashes. Cache Storage rejects
  // HTTP 206 responses and cannot key partial responses by their Range.
  const key = new URL('./blocks/' + job.hash, import.meta.url).href;
  if (cache) {
    try {
      const saved = await cache.match(key);
      if (saved) return await verified(saved, job);
    } catch { /* Missing or corrupt local data can be replaced. */ }
  }
  const bytes = await download(job, signal);
  if (cache) {
    try { await cache.put(key, new Response(bytes)); }
    catch { /* Quota or private browsing must not prevent recognition. */ }
  }
  return bytes;
}

async function local(path, signal) {
  const response = await fetch(new URL(path, import.meta.url), {
    signal: AbortSignal.any([signal, AbortSignal.timeout(30000)]),
  });
  if (!response.ok) throw new Error('Could not load ' + path + ' (HTTP ' + response.status + ')');
  return response;
}

export async function loadSessions(ort, report, signal) {
  const controller = new AbortController();
  const active = signal ? AbortSignal.any([signal, controller.signal]) : controller.signal;
  const sessions = {};
  const packed = {};
  report(0.02, 'Loading French and Russian');
  const index = await (await local('./index.json', active)).json();
  const jobs = plan(index);
  const total = jobs.reduce((n, job) => n + job.size, 0);
  let loaded = 0, started = 0, cache;
  try { cache = await caches.open('liplight-multivsr-v1'); }
  catch { /* Storage is optional. */ }
  const update = step => report(0.02 + 0.79 * loaded / total + 0.03 * started, step);

  async function fill(batch) {
    let next = 0;
    async function consume() {
      while (next < batch.length) {
        active.throwIfAborted();
        const job = batch[next++];
        const bytes = await readBlock(cache, job, active);
        active.throwIfAborted();
        for (const {name, dest, within, count} of job.copies) {
          packed[name] ??= new Uint8Array(index[name].size);
          packed[name].set(bytes.subarray(within, within + count), dest);
        }
        loaded += bytes.length;
        update('Loading French and Russian');
      }
    }
    await Promise.all(Array.from({length: Math.min(parallel, batch.length)}, consume));
  }

  async function start(name) {
    const response = await local('./' + name + '.graph', active);
    const graph = new Uint8Array(await response.arrayBuffer());
    active.throwIfAborted();
    sessions[name] = await ort.InferenceSession.create(graph, {
      executionProviders: ['wasm'], externalData: [{path: 'weights', data: packed[name]}],
    });
    delete packed[name];
    active.throwIfAborted();
    started++;
    update('Starting French and Russian captions');
  }

  try {
    // Load each overlapping block once. Delay decoder-only pages until WASM
    // has consumed the visual and encoder arrays and those arrays can be freed.
    await fill(jobs.filter(job => !job.decoderOnly));
    await start('visual');
    await start('encode');
    await fill(jobs.filter(job => job.decoderOnly));
    await start('decode');
    return sessions;
  } catch (error) {
    controller.abort();
    for (const session of Object.values(sessions)) {
      try { await session.release(); } catch { /* Preserve the original failure. */ }
    }
    throw error;
  }
}
