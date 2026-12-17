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
{
  const choices = ['<blank>', '▁LIGHT', '▁RIGHT'];
  const read = (gap, hints) => decode([ -40, 0, -gap ], choices, {hints});
  assert.equal(read(.4), 'Light');
  assert.equal(read(.4, 'right'), 'Right');
  assert.equal(read(.4, 'Ríght, evening'), 'Right');
  assert.equal(read(.4, 'bright'), 'Light');
  assert.equal(read(2, 'right right right'), 'Light');
  assert.equal(read(.4, 'unknown'), 'Light');
  assert.equal(decode([0,-40,-40], choices, {hints:'light'}), '');
  const phrase = ['<blank>', '▁IM', '▁SURE', '▁IVE', '▁TIME'];
  const scores = [1,2,3,4].flatMap(id=>phrase.map((_,i)=>i===id ? 0 : -40));
  assert.equal(decode(scores,phrase), "I'm sure I've time");
  let shares;
  const withShares = decode(scores,phrase,{onAgreement:s=>{shares=s}});
  assert.equal(withShares,decode(scores,phrase));
  assert.deepEqual(shares,[1,1,1,1]);
  // The hint may break a tie, but it doesn't raise support for a preview.
  assert.equal(decode([-40,0,-.4],choices,{hints:'right',onAgreement:s=>{shares=s}}),'Right');
  assert.ok(shares[0] > .39 && shares[0] < .41);
}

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

// An early check can finish on either side of the phrase boundary.
// Only the exact final frame sequence may enter the transcript.
function traceMotion(fps, readyAfter = 0, live = true) {
  const seg = new Segmenter(), events = [];
  let onset;
  for (let i=0; i<fps*3.3; i++) {
    const time = i/fps;
    const gap = time >= .5 && time < 2.2 ? 11 + 10 * Math.sin(17*time) : 1;
    const event = seg.push({time,mouth:mouth(gap,time)}, 1, onset == null || time-onset >= readyAfter, live);
    if (!event) continue;
    if (event.type === 'began') onset = time;
    events.push({...event, since:time-onset});
  }
  return events;
}
for (const fps of [20,25,30]) {
  const events = traceMotion(fps);
  assert.equal(events[1].type,'interim');
  assert.ok(events[1].since >= .279 && events[1].since <= .33);
  const pause = events.findLast(e=>e.settling);
  const end = events.at(-1);
  assert.equal(end.type,'ended');
  assert.ok(end.since-pause.since > .35);
  assert.deepEqual(pause.frames,end.frames);
  const busy = traceMotion(fps,.57);
  assert.ok(busy[1].since >= .57 && busy[1].since < .72);
  assert.deepEqual(busy.at(-1).frames,end.frames);
  const clean = traceMotion(fps, 0, false);
  assert.ok(clean.every(e=>e.type!=='interim' || e.settling));
  assert.deepEqual(clean.findLast(e=>e.settling).frames,end.frames);
  assert.deepEqual(clean.at(-1).frames,end.frames);
}

const videoFrames = frames.map(f=>({...f,pixels:new Uint8Array(88*88)}));
function startDraft(kind='pause', previews=true) {
  const updates = [], sent = [];
  const e = new Engine(()=>updates.push([e.captions,e.draft]));
  const w = e.worker;
  w.emit({type:'ready'});
  e.timing = previews ? 'live' : 'off';
  w.postMessage = msg => sent.push(msg);
  e.handle({type:'began'});
  e.segmenter.clip = videoFrames;
  e.segmenter.checkedPause = kind==='pause';
  e.handle({type:'interim', settling:kind==='pause',frames:videoFrames});
  const result = (text,agreement) => w.emit({id:sent.findLast(j=>j.type==='infer').id,type:'result',text,agreement});
  const finish = (input=videoFrames) => {
    e.segmenter.reset();
    e.handle({type:'ended',frames:input});
  };
  return {e,w,sent,updates,result,finish};
}
{
  const {getItem,setItem} = localStorage;
  let saved = null;
  localStorage.getItem = key=>key==='liplight.previews' ? saved : null;
  localStorage.setItem = (key,value)=>{ if(key==='liplight.previews') saved=value; };
  const e = new Engine();
  e.worker.emit({type:'ready'});
  const sent = [];
  e.worker.postMessage = msg=>sent.push(msg);
  assert.equal((await e.post('state')).timing,'live');
  await e.post('action',{action:'timing',value:'pause'});
  e.handle({type:'began'});
  e.segmenter.clip = videoFrames;
  e.handle({type:'interim',frames:videoFrames});
  assert.equal(sent.length,0);
  e.segmenter.checkedPause = true;
  e.handle({type:'interim',settling:true,frames:videoFrames});
  const id = sent[0].id;
  e.worker.emit({type:'preview',id,text:'Hello',confirm:true});
  assert.equal(sent[1].proceed,true);
  assert.equal(e.captions,'');
  e.segmenter.reset();
  e.handle({type:'ended',frames:videoFrames});
  assert.equal(e.captions,'Hello');
  assert.equal(e.draft,true);
  assert.equal(e.history.length,0);
  e.worker.emit({type:'result',id,text:'Hello'});
  assert.equal(e.draft,false);
  assert.equal(e.history.length,1);
  for (const value of ['off','live','pause']) {
    await e.post('action',{action:'timing',value});
    assert.equal(new Engine().timing,value);
  }
  saved='on';
  assert.equal(new Engine().timing,'live');
  e.stop();
  Object.assign(localStorage,{getItem,setItem});
}
for (const slow of [false,true]) {
  const {e,w,sent,updates,result,finish} = startDraft();
  assert.equal(sent[0].refine,true);
  w.emit({type:'preview',id:sent[0].id,text:'Draft',confirm:true});
  assert.deepEqual(updates,[]);
  assert.deepEqual(sent[1], {type:'check',id:sent[0].id,proceed:true});
  if (!slow) result('Checked');
  assert.equal(e.history.length,0);
  finish();
  if (slow) result('Checked');
  assert.equal(sent.filter(j=>j.type==='infer').length,1);
  assert.deepEqual(e.history.map(item=>item.text),['Checked']);
  assert.deepEqual(updates.at(-1),['Checked',false]);
  e.stop();
}
for (const slow of [false,true]) {
  const {e,sent,result,finish} = startDraft();
  if (!slow) result('Partial');
  finish([...videoFrames,...videoFrames.map(f=>({...f,time:f.time+3}))]);
  if (slow) result('Partial');
  assert.equal(sent.length,2);
  assert.equal(sent[1].refine,true);
  assert.equal(e.history.length,0);
  result('Longer phrase');
  assert.deepEqual(e.history.map(item=>item.text),['Longer phrase']);
  e.stop();
}
{
  const {e,sent,result,finish} = startDraft('draft');
  assert.equal(sent[0].refine,false);
  finish();
  result('Obsolete guess');
  assert.equal(e.captions,'');
  assert.equal(e.history.length,0);
  result('Done');
  assert.equal(e.history.length,1);
  e.stop();
}
for (const action of ['clear','stop','mode']) {
  const {e,result,updates} = startDraft();
  await e.post('action',{action,mode:'personal'});
  result('Stale');
  assert.equal(e.history.length,0);
  assert.equal(updates.length,0);
}
{
  const {e,result,finish,updates} = startDraft('draft');
  result('One');
  assert.equal(e.captions,'');
  for (const text of ['One example now', 'One example here', 'Something else here', 'Something else here']) {
    e.handle({type:'interim',frames:videoFrames});
    result(text);
  }
  assert.deepEqual(updates,[['One',true],['One example',true]]);
  assert.equal(e.history.length,0);
  finish();
  result('One change');
  assert.deepEqual(updates.at(-1),['One change',false]);
  assert.equal(e.history.length,1);
  e.stop();
}
{
  const {e,result,finish,updates} = startDraft('draft');
  result('Good morning',[.94,.18]);
  assert.deepEqual(updates,[['Good',true]]);
  e.handle({type:'interim',frames:videoFrames});
  result('Good morning',[.97,.26]);
  assert.equal(e.captions,'Good');
  e.handle({type:'interim',frames:videoFrames});
  result('Good morning everyone',[.96,.79,.53]);
  assert.equal(e.captions,'Good morning');
  assert.equal(e.history.length,0);
  finish();
  result('Good morning everyone');
  assert.deepEqual(e.history.map(item=>item.text),['Good morning everyone']);
  e.stop();
}
{
  const {e,result,sent,finish} = startDraft('draft');
  result('Maybe',[.23]);
  e.handle({type:'interim',frames:videoFrames});
  result('Maybe later',[.27,.51]);
  assert.equal(e.captions,'');
  // A slow reader becomes available late, with a large new phrase buffered.
  e.handle({type:'began'});
  const long = Array.from({length:110},(_,i)=>({...videoFrames[0],time:i/25}));
  e.segmenter.clip = long;
  for (const word of ['Quick turn','Quick change']) {
    e.msPerFrame = 15;
    e.handle({type:'interim',frames:long});
    result(word,[.54,.18]);
  }
  assert.equal(e.captions,'Quick');
  assert.deepEqual(sent.slice(-2).map(j=>j.pixels.length/7744),[28,40]);
  finish(long);
  assert.equal(sent.at(-1).refine,true);
  assert.equal(sent.at(-1).pixels.length,110*7744);
  result('Quick change');
  e.stop();
}
for (const timing of ['before','after','next']) {
  const {e,w,sent,updates,result,finish} = startDraft();
  const first = () => w.emit({type:'preview',id:sent[0].id,text:'A complete phrase',confirm:true});
  if (timing==='before') first();
  assert.deepEqual(updates,[]);
  finish();
  if (timing==='next') {
    e.handle({type:'began'});
    e.segmenter.clip = videoFrames;
  }
  if (timing!=='before') first();
  assert.equal(sent[1].proceed,true);
  assert.deepEqual(updates,[['A complete phrase',true]]);
  assert.equal(e.history.length,0);
  result('The complete phrase');
  assert.deepEqual(updates.at(-1),['The complete phrase',false]);
  assert.deepEqual(e.history.map(item=>item.text),['The complete phrase']);
  e.stop();
}
{
  const {e,sent,updates,result,finish} = startDraft('draft');
  e.running.started -= 650;
  result('Something unexpected');
  assert.deepEqual(updates,[]);
  e.handle({type:'interim',frames:videoFrames});
  assert.equal(sent.length,1); // Another expensive draft would block a pause.
  e.segmenter.checkedPause = true;
  e.handle({type:'interim',settling:true,frames:videoFrames});
  assert.equal(sent.length,2);
  assert.equal(sent[1].speculative,true);
  assert.equal(sent[1].refine,true);
  finish();
  result('Complete');
  assert.deepEqual(updates,[['Complete',false]]);
  e.stop();
}
{
  const {e,w,sent,updates,result,finish} = startDraft('pause',false);
  assert.equal(sent[0].speculative,true);
  assert.equal(sent[0].previews,false);
  finish(); // The first pass is slower than the pause.
  w.emit({type:'preview',id:sent[0].id,text:'A tentative guess',confirm:true});
  assert.equal(sent[1].proceed,true);
  assert.deepEqual(updates,[]);
  result('A checked phrase');
  assert.deepEqual(updates,[['A checked phrase',false]]);
  e.stop();
}
for (const reason of ['resumed','cleared','hints']) {
  const {e,w,sent,updates,result,finish} = startDraft();
  if (reason==='resumed') e.segmenter.checkedPause=false;
  if (reason==='cleared') e.reset();
  if (reason==='hints') await e.post('action',{action:'hints',value:'Example'});
  w.emit({type:'preview',id:sent[0].id,text:'Discard this',confirm:true});
  assert.equal(sent[1].proceed,false);
  result('');
  assert.deepEqual(updates,[]);
  assert.equal(e.running,null);
  if (reason!=='cleared') {
    finish();
    assert.equal(sent[2].refine,true);
    assert.equal(sent[2].speculative,false);
    result('Longer phrase');
    assert.deepEqual(updates,[['Longer phrase',false]]);
  }
  e.stop();
}
{
  const {e,result,sent,updates,finish} = startDraft('draft');
  result('A guess');
  assert.equal(e.captions,'');
  e.handle({type:'interim',frames:videoFrames});
  result('A different guess');
  assert.equal(e.captions,'A');
  e.handle({type:'interim',frames:videoFrames});
  result('A different word');
  assert.equal(e.captions,'A different');
  await e.post('action',{action:'timing',value:'off'});
  assert.equal(e.captions,'');
  e.handle({type:'interim',frames:videoFrames});
  assert.equal(sent.length,3);
  finish();
  assert.equal(sent[3].previews,false);
  result('Final text');
  assert.deepEqual(updates.at(-1),['Final text',false]);
  e.stop();
}
console.log('Caption timing, stable previews, pause handling, word hints and cancellation tests passed.');
