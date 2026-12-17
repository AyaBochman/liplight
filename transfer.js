async function verified(bytes, asset) {
  if (bytes.length !== asset.size) return false;
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  return Array.from(digest, n => n.toString(16).padStart(2, '0')).join('') === asset.sha256;
}

// Stream into one fixed-size buffer. The decompressed length is capped for
// each piece and the assembled file must match the publisher's SHA-256.
async function transfer(asset, packed, report) {
  const bytes = new Uint8Array(asset.size);
  const controller = new AbortController();
  const chunkSize = packed?.chunkSize ?? asset.size;
  const count = Math.ceil(asset.size / chunkSize);
  let timer, next = 0, percent = -1, completed = 0;
  let lastData = Date.now();
  function checkTimeout() {
    const remaining = 60000 - (Date.now() - lastData);
    if (remaining <= 0) controller.abort();
    else timer = setTimeout(checkTimeout, remaining);
  }
  const progress = n => {
    completed += n;
    const value = Math.floor(completed * 100 / bytes.length);
    if (report && value > percent) {
      percent = value;
      report(0.05 + 0.77 * completed / bytes.length, 'Loading English in the background…');
    }
  };

  async function getPart(i) {
    const start = i * chunkSize;
    const length = Math.min(chunkSize, asset.size - start);
    const url = packed ? new URL('./' + packed.dir + '/' + i + '.bin', import.meta.url) : asset.url;
    let offset = 0, highWater = 0;
    for (let attempt = 0; ; attempt++) {
      try {
        const response = await fetch(url, {
          credentials: 'omit', referrerPolicy: 'no-referrer', signal: controller.signal,
          cache: !packed ? 'no-store' : attempt ? 'reload' : 'default',
        });
        if (!response.ok || !response.body) throw new Error('HTTP ' + response.status);
        const stream = packed ? response.body.pipeThrough(new DecompressionStream('gzip')) : response.body;
        const reader = stream.getReader();
        while (true) {
          const {value, done} = await reader.read();
          if (done) break;
          lastData = Date.now();
          if (offset + value.length > length) {
            await reader.cancel();
            throw new Error('Unexpected size');
          }
          bytes.set(value, start + offset);
          offset += value.length;
          if (offset > highWater) {
            progress(offset - highWater);
            highWater = offset;
          }
        }
        if (offset !== length) throw new Error('Incomplete file');
        return;
      } catch (error) {
        if (!packed || attempt || controller.signal.aborted) throw error;
        offset = 0; // Retry only the interrupted piece, once.
      }
    }
  }

  async function consume() {
    while (next < count) await getPart(next++);
  }
  checkTimeout();
  try {
    await Promise.all(Array.from({length: Math.min(count, 3)}, consume));
  } finally {
    controller.abort();
    clearTimeout(timer);
  }
  report?.(0.83, 'Verifying model');
  if (!(await verified(bytes, asset))) throw new Error('Invalid English model');
  return bytes;
}

async function download(asset, report) {
  if (asset.packed && typeof DecompressionStream === 'function') {
    try { return await transfer(asset, asset.packed, report); }
    catch { /* Older deployments and missing pieces can use the original file. */ }
  }
  try { return await transfer(asset, null, report); }
  catch { throw new Error('Could not load and verify English. Check your connection and try again.'); }
}

export async function readAsset(cache, asset, report) {
  const url = asset.url;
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
  const bytes = await download(asset, report);
  if (cache) {
    try {
      await cache.put(url, new Response(bytes));
    } catch { /* Insufficient quota should not prevent this session. */ }
  }
  return bytes;
}
