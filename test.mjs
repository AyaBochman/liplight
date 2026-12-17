// Run with node test.mjs. No camera, browser or network.
import assert from 'node:assert/strict';
import {PersonalModel, Segmenter} from './phrases.js';

const storage = new Map([['unrelated', 'preserve']]);
Object.defineProperty(globalThis, 'localStorage', {value: {
  getItem: key => storage.get(key) ?? null,
  setItem: (key, value) => storage.set(key, value),
  removeItem: key => storage.delete(key)
}});

function mouth(gap, t) {
  const angle = 0.15 * Math.sin(3 * t), scale = 1 + 0.12 * Math.sin(t);
  const a = scale * Math.cos(angle), b = scale * Math.sin(angle);
  const point = (x, y) => ({x: 340 + 15 * Math.sin(t) + a*x - b*y, y: 180 + b*x + a*y});
  const lips = (w, h) => [point(-w/2, 100), point(0, 100-h/2), point(w/2, 100), point(0, 100+h/2)];
  return {
    leftEye: point(-50, 0), rightEye: point(50, 0),
    outer: lips(78 - gap/4, gap + 23), inner: lips(61 - gap/4, gap)
  };
}

function clip(peaks, duration = 1.65, fps = 25) {
  const segmenter = new Segmenter(), events = [];
  for (let i = 0; i < (duration + 1.9) * fps; i++) {
    const time = i / fps, phase = (time - 0.6) / duration;
    let gap = 1 + 0.25 * Math.sin(time * 50);
    for (const peak of peaks) gap += 18 * Math.exp(-(((phase - peak) / 0.085) ** 2));
    const event = segmenter.push({time, mouth: mouth(gap, time), pixels: new Uint8Array(8)});
    if (event) events.push(event);
  }
  assert.equal(segmenter.active, false);
  assert.equal(segmenter.finish(), null);
  if (!peaks.length) {
    assert.equal(events.length, 0);
    return;
  }
  assert.equal(events[0].type, 'began');
  assert.equal(events.at(-1).type, 'ended');
  assert.ok(events[0].frames.length < events.at(-1).frames.length);
  assert.ok(events.slice(1, -1).every(event => event.type === 'interim'));
  if (duration > 1.5) assert.ok(events.length > 2);
  return events.at(-1).frames;
}

clip([]);
const peaks = [0.15, 0.47, 0.8];
const frames = clip(peaks);
const segmenter = new Segmenter();
for (const frame of frames) segmenter.push(frame);
assert.equal(segmenter.active, true);
assert.equal(segmenter.missing(frames.at(-1).time + 0.1), null);
assert.equal(segmenter.missing(frames.at(-1).time + 0.4).type, 'ended');
assert.equal(segmenter.active, false);

const model = new PersonalModel();
assert.throws(() => model.add(' ', frames));
assert.throws(() => model.add('Still', Array(30).fill(mouth(1, 0))));
assert.throws(() => model.add('Short', frames.slice(0, 4)));
assert.equal(model.add('  All  set ', frames), 1);
assert.deepEqual(model.counts(), {'All set': 1});
assert.ok(!storage.get('liplight.phrases.v1').includes('pixels'));
assert.ok(!storage.get('liplight.phrases.v1').includes('leftEye'));
const restored = new PersonalModel();
for (const [duration, fps] of [[1.2, 20], [1.7, 30], [1.95, 24]]) {
  const take = clip(peaks, duration, fps).map(f => f.mouth);
  assert.equal(restored.predict(take), 'All set');
}
const other = clip([0.45], 0.8);
assert.equal(restored.predict(other), '');
for (let i = 0; i < 10; i++) restored.add('All set', frames);
assert.equal(restored.counts()['All set'], 8);
assert.equal(restored.add('__proto__', other), 1);
assert.equal(restored.predict(other), '__proto__');
restored.add('Ambiguous', frames);
assert.equal(restored.predict(frames), '');
restored.clear();
assert.equal(storage.size, 1);
assert.equal(storage.get('unrelated'), 'preserve');
assert.deepEqual(new PersonalModel().counts(), {});

storage.set('liplight.phrases.v1', '{broken');
const corrupted = new PersonalModel();
assert.throws(() => corrupted.add('Test', frames));
assert.equal(storage.get('liplight.phrases.v1'), '{broken');
corrupted.clear();
localStorage.setItem = () => { throw new Error('Storage disabled'); };
assert.equal(corrupted.add('Test', frames), 1);
assert.equal(corrupted.persistent, false);
assert.equal(corrupted.predict(frames), 'Test');
console.log('Browser segmentation, phrase matching, rejection and storage tests passed.');

import {decode} from './decode.js';
const tokens=['<blank>','▁I','▁S','E','▁YOU','<eos>'];
function ctc(ids, opts) {
  const logits=new Float32Array(ids.length*tokens.length).fill(-30);
  ids.forEach((v,i)=>{logits[i*tokens.length+v]=0});
  return decode(logits,tokens,opts);
}
for (const options of [{greedy:true},{},{words:new Map([['see',2]])}]) {
  assert.equal(ctc([0,1,1,2,3,3,0,3,4,0,5],options),'I see you');
  assert.equal(ctc([0,0,5],options),'');
}
console.log('CTC blank, repeat and word-boundary checks passed.');

import {Engine} from './engine.js';
const workers = [];
globalThis.Worker = class {
  messages = [];
  constructor() { workers.push(this); }
  postMessage(message) { this.messages.push(message.type); }
  emit(data) { this.onmessage({data}); }
  terminate() { this.terminated = true; }
};

// A first visit starts one reader without asking for camera access.
const engine = new Engine();
const retry = () => engine.post('action', {action: 'install'});
assert.equal(workers.length, 1);
const [first] = workers;
first.emit({type: 'progress', progress: 0.4, step: 'Loading English'});
const loading = await engine.post('state');
assert.equal(loading.active, false);
assert.equal(loading.preparing, true);
assert.equal(loading.ready, false);
assert.equal(loading.progress, 0.4);
assert.equal(loading.step, 'Loading English');
await retry();
assert.equal(workers.length, 1);
assert.deepEqual(first.messages, ['load']);

first.emit({type: 'error', error: 'Offline'});
assert.equal(first.terminated, true);
const failed = await engine.post('state');
assert.equal(failed.error, 'Offline');
assert.equal(failed.preparing, false);
assert.equal(workers.length, 1);
const restarting = await retry();
assert.equal(restarting.error, '');
assert.equal(restarting.preparing, true);
assert.equal(workers.length, 2);
first.emit({type: 'ready', cached: true});
assert.equal(engine.ready, false); // A late response from the failed worker is stale.
workers[1].emit({type: 'ready', cached: true});
assert.equal(engine.ready, true);
assert.equal(engine.preparing, false);
await retry();
assert.equal(workers.length, 2);
assert.deepEqual(workers[1].messages, ['load']);

// A browser blocking all storage can still load English for the current tab.
const blocked = () => { throw new Error('Storage disabled'); };
Object.assign(localStorage, {getItem: blocked, setItem: blocked, removeItem: blocked});
const privateTab = new Engine();
assert.equal(workers.length, 3);
assert.deepEqual(workers[2].messages, ['load']);
workers[2].emit({type: 'ready', cached: false});
assert.equal(privateTab.ready, true);
assert.equal(privateTab.active, false);
console.log('Automatic English loading, retry and blocked storage tests passed.');

import {readAsset} from './transfer.js';
import {gzipSync} from 'node:zlib';
import {createHash} from 'node:crypto';

// Exercise the real streaming loader offline with a partial last chunk.
const originalFetch = globalThis.fetch;
const fixture = Uint8Array.from({length: 1031}, (_,i) => i % 251);
const asset = {
  url: 'https://example.invalid/original', size: fixture.length,
  sha256: createHash('sha256').update(fixture).digest('hex'),
  packed: {dir:'test', chunkSize:256},
};
const requests = [];
let saved, damaged = false;
const fixtureCache = {
  match: async key => key === asset.url ? saved?.clone() : undefined,
  put: async (key, response) => { assert.equal(key, asset.url); saved = response; },
  delete: async () => { saved = undefined; }
};
try {
  globalThis.fetch = async url => {
    if (url === asset.url) {
      requests.push('original');
      return new Response(fixture);
    }
    const index = Number(url.pathname.match(/(\d+)\.bin$/)[1]);
    requests.push(index);
    const part = fixture.slice(index*256,(index+1)*256);
    if (damaged) part[0] ^= 1;
    const gzip = gzipSync(part);
    if (index === 2 && requests.filter(n => n===2).length === 1) return new Response(gzip.subarray(0,40));
    return new Response(gzip);
  };
  const checkpoints = [];
  assert.deepEqual(await readAsset(fixtureCache,asset,p=>checkpoints.push(p)),fixture);
  assert.deepEqual(requests.slice().sort(),[0,1,2,2,3,4]);
  assert.ok(checkpoints.length && checkpoints.every((p,i)=>!i || p>=checkpoints[i-1]));
  requests.length=0;
  assert.deepEqual(await readAsset(fixtureCache,asset),fixture);
  assert.equal(requests.length,0);
  saved = new Response('bad cache');
  damaged = true;
  assert.deepEqual(await readAsset(fixtureCache,asset),fixture);
  assert.equal(requests.at(-1),'original');
  await assert.rejects(readAsset(null, {...asset, sha256:'invalid'}), /verify English/);
} finally {
  globalThis.fetch = originalFetch;
}
console.log('Lossless loading, partial retry, warm cache, fallback and integrity tests passed.');
