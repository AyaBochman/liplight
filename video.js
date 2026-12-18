// A source lives only as long as its blob URL. Use separate media elements for
// playback and analysis so the reader can seek without moving the playhead.
const FPS = 25;
const sessions = new WeakMap();
const cancelled = () => new DOMException('Video reading cancelled.', 'AbortError');
const invalidVideo = 'This video could not be decoded. Try a playable MP4 or WebM file.';

// Parsing is local. Only a submitted, recognized X post needs a lookup.
export function videoPage(value) {
  let url;
  try { url = new URL(value); } catch { return null; }
  const host = url.hostname.replace(/\.+$/, '');
  if (/(^|\.)(youtube\.com|youtu\.be|youtube-nocookie\.com)$/.test(host)) {
    return {error:'YouTube’s player doesn’t give Liplight the video frames it needs. Choose a local video or a direct MP4 link.'};
  }
  if (!/^(?:(?:www|mobile|m)\.)?(?:x|twitter)\.com$/.test(host)) return null;
  const match = url.pathname.match(/^\/(?:[a-z0-9_]{1,15}|i\/web)\/status(?:es)?\/([1-9]\d{0,19})(?:\/video\/([1-9]\d?))?\/?$/i);
  if (!match || url.protocol !== 'https:' || url.username || url.password || url.port) {
    return {error:'Paste the HTTPS link to a public X post with a video.'};
  }
  return {id:match[1], number:match[2] ? Number(match[2]) : null};
}

export function validateURL(value) {
  const invalid = 'Use a direct public HTTPS video link without sign-in, or choose a file on this device.';
  if (typeof value !== 'string') throw new Error(invalid);
  let url;
  try { url = new URL(value.trim()); } catch { throw new Error(invalid); }
  if (url.protocol !== 'https:' || url.username || url.password) throw new Error(invalid);
  // URL normalizes unusual IP spellings, including octal and decimal IPv4.
  const host = url.hostname.replace(/\.+$/, '');
  if (host.startsWith('[')) {
    // Global unicast only. Excludes loopback, link-local and IPv4-mapped hosts.
    if (!/^\[[23][a-f0-9]{3}:/.test(host) || /^\[(2001:(?:db8|0)?:|2002:)/.test(host)) throw new Error(invalid);
  } else {
    if (!host.includes('.') || /\.(localhost|local|internal|home|lan|home\.arpa)$/.test(host)) throw new Error(invalid);
    if (/^\d+\.\d+\.\d+\.\d+$/.test(host)) {
      const [a,b] = host.split('.').map(Number);
      if (a === 0 || a === 10 || a === 127 || a >= 224 ||
          (a === 100 && b >= 64 && b < 128) || (a === 169 && b === 254) ||
          (a === 172 && b >= 16 && b < 32) || (a === 192 && b === 168) ||
          (a === 198 && (b === 18 || b === 19))) throw new Error(invalid);
    }
  }
  url.hash = '';
  return url.href;
}

// Every blocking operation has an abort path and an inactivity timeout.
// Clean up even when setup completes synchronously or the tab exits mid-seek.
function waitFor(signal, ms, message, setup) {
  return new Promise((resolve, reject) => {
    let timer, cleanup, settled = false;
    function finish(callback, result) {
      if (settled) return;
      settled = true;
      signal?.removeEventListener('abort', abort);
      clearTimeout(timer);
      cleanup?.();
      callback(result);
    }
    const fail = error => finish(reject, error);
    const abort = () => fail(cancelled());
    const renew = () => {
      clearTimeout(timer);
      timer = setTimeout(() => fail(new Error(message)), ms);
    };
    if (signal?.aborted) return abort();
    signal?.addEventListener('abort', abort, {once:true});
    renew();
    try {
      cleanup = setup(value => finish(resolve, value), fail, renew);
      if (settled) cleanup?.();
    } catch (error) { fail(error); }
  });
}

function download(url, signal, onProgress) {
  return waitFor(signal, 45000, 'Video download stalled. Try a file on this device.', (done, fail, renew) => {
    // Only this isolated worker can request arbitrary HTTPS media. It receives
    // the URL alone, never file inputs, frames, captions or model data.
    const worker = new Worker(new URL('./video-url.js', import.meta.url), {type:'module', credentials:'omit'});
    worker.onmessage = ({data}) => {
      if (data.type === 'progress') {
        renew();
        onProgress?.(data.fraction);
      } else if (data.type === 'done') done(data.blob);
      else fail(new Error(data.message));
    };
    worker.onerror = worker.onmessageerror = () => fail(new Error('Couldn’t open this link. Choose a file on this device.'));
    worker.postMessage(url);
    return () => worker.terminate();
  });
}

function loadFrame(video, signal, update) {
  return waitFor(signal, 20000, 'The browser could not read this video frame. Try another file.', (done, fail) => {
    const ready = () => { if (!video.seeking && video.readyState >= 2) done(); };
    const error = () => fail(new Error(invalidVideo));
    const events = ['loadeddata', 'seeked', 'canplay'];
    for (const event of events) video.addEventListener(event, ready);
    video.addEventListener('error', error);
    try { update(); } catch { error(); }
    return () => {
      for (const event of events) video.removeEventListener(event, ready);
      video.removeEventListener('error', error);
    };
  });
}

function seek(video, time, signal) {
  if (!video.seeking && video.readyState >= 2 && Math.abs(video.currentTime - time) < 1e-6) return;
  return loadFrame(video, signal, () => { video.currentTime = time; });
}

export async function openSource(input, {signal, onProgress} = {}) {
  if (signal?.aborted) throw cancelled();
  const blob = typeof input === 'string' ? await download(validateURL(input), signal, onProgress) : input;
  if (signal?.aborted) throw cancelled();
  if (!(blob instanceof Blob) || !blob.size || /^(audio|image|text)\//i.test(blob.type)) throw new Error(invalidVideo);
  const video = document.createElement('video');
  video.muted = video.playsInline = true;
  video.preload = 'auto';
  video.crossOrigin = 'anonymous';
  const url = URL.createObjectURL(blob);
  let disposed = false;
  function dispose() {
    if (disposed) return;
    disposed = true;
    signal?.removeEventListener('abort', dispose);
    video.pause();
    video.removeAttribute('src');
    video.load();
    URL.revokeObjectURL(url);
  }
  signal?.addEventListener('abort', dispose, {once:true});
  try {
    await loadFrame(video, signal, () => { video.src = url; video.load(); });
    if (!video.videoWidth || !video.videoHeight) throw new Error(invalidVideo);
    if (video.duration === Infinity) {
      // Some browser-recorded WebMs omit their duration until a seek to EOF.
      await seek(video, 1e10, signal);
      await seek(video, 0, signal);
    }
    if (!Number.isFinite(video.duration) || video.duration <= 0) throw new Error(invalidVideo);
    if (signal?.aborted) throw cancelled();
    return {url, video, duration:video.duration, dispose};
  } catch (error) { dispose(); throw error; }
}

export async function transcribe({video, engine, signal, onProgress, onLine}) {
  if (signal?.aborted) throw cancelled();
  if (sessions.has(engine)) throw new Error('A video is already being read.');
  const duration = video.duration;
  if (!Number.isFinite(duration) || duration <= 0) throw new Error(invalidVideo);
  const owner = {id:engine.session};
  sessions.set(engine, owner);
  function stop() {
    if (sessions.get(engine) !== owner) return;
    sessions.delete(engine);
    if (engine.session === owner.id) engine.stop();
  }
  function check() {
    if (signal?.aborted || sessions.get(engine) !== owner || engine.session !== owner.id) throw cancelled();
  }
  signal?.addEventListener('abort', stop, {once:true});
  const wait = task => waitFor(signal, 120000, 'Reading this video took too long. Try a shorter clip.',
    (done, fail) => { Promise.resolve(task).then(done, fail); });
  let lines = 0, face = false, multiple = false;
  function receive(line) {
    check();
    if (!line?.text) return;
    onLine?.(line);
    lines++;
  }
  try {
    const loading = engine.startVideo();
    owner.id = engine.session;
    await wait(loading);
    check();
    onProgress?.(0);
    // Sampling the media timeline avoids frame loss on slow devices. Wait for
    // each completed phrase before seeking again, keeping memory bounded.
    const count = Math.max(1, Math.ceil(duration * FPS - 1e-6));
    for (let i = 0; i < count; i++) {
      check();
      const time = i / FPS;
      await seek(video, time, signal);
      check();
      const result = engine.frame(video, time);
      face ||= engine.tracking === 'Face in view';
      multiple ||= engine.tracking === 'One face at a time';
      if (result) receive(await wait(result));
      if ((i + 1) % 5 === 0 && i + 1 < count) onProgress?.((i + 1) / count);
    }
    check();
    receive(await wait(engine.flushVideo()));
    check();
    if (!lines && !face && engine.tracking) throw new Error(multiple
      ? 'More than one face appeared. Try a clip showing just the speaker.'
      : 'Couldn’t find a clear face. Try a closer, front-facing video.');
    onProgress?.(1);
    return lines;
  } finally {
    signal?.removeEventListener('abort', stop);
    stop();
  }
}
