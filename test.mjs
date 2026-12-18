// Run with node test.mjs. No camera, browser or network.
import assert from 'node:assert/strict';
import {PersonalModel, Segmenter, speechMotion} from './phrases.js';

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

// An early check can finish on either side of the phrase boundary.
// Only the exact final frame sequence may enter the transcript.
function traceMotion(fps, readyAfter = 0) {
  const seg = new Segmenter(), events = [];
  let onset;
  for (let i=0; i<fps*3.3; i++) {
    const time = i/fps;
    const gap = time >= .5 && time < 2.2 ? 11 + 10 * Math.sin(17*time) : 1;
    const event = seg.push({time,mouth:mouth(gap,time)}, 1, onset == null || time-onset >= readyAfter);
    if (!event) continue;
    if (event.type === 'began') onset = time;
    events.push({...event, since:time-onset});
  }
  return events;
}
for (const fps of [20,25,30]) {
  const events = traceMotion(fps);
  assert.equal(events[1].type,'interim');
  assert.ok(events[1].since >= .399 && events[1].since <= .46);
  const pause = events.findLast(e=>e.settling);
  const end = events.at(-1);
  assert.equal(end.type,'ended');
  assert.ok(end.since-pause.since > .35);
  assert.deepEqual(pause.frames,end.frames);
  const busy = traceMotion(fps,.57);
  assert.ok(busy[1].since >= .57 && busy[1].since < .72);
  assert.deepEqual(busy.at(-1).frames,end.frames);
}

const videoFrames = frames.map(f=>({...f,pixels:new Uint8Array(88*88)}));
function startDraft(kind='pause') {
  const updates = [], sent = [];
  const e = new Engine(()=>updates.push([e.captions,e.draft]));
  const w = e.worker;
  w.emit({type:'ready'});
  w.postMessage = msg => sent.push(msg);
  e.handle({type:'began'});
  e.segmenter.clip = videoFrames;
  e.handle({type:'interim', settling:kind==='pause',frames:videoFrames});
  const result = text => w.emit({id:sent.at(-1).id,type:'result',text});
  const finish = (input=videoFrames) => {
    e.segmenter.reset();
    e.handle({type:'ended',frames:input});
  };
  return {e,w,sent,updates,result,finish};
}
for (const slow of [false,true]) {
  const {e,w,sent,updates,result,finish} = startDraft();
  assert.equal(sent[0].refine,true);
  w.emit({type:'preview',id:sent[0].id,text:'Draft'});
  assert.deepEqual(updates,[['Draft',true]]);
  if (!slow) result('Checked');
  assert.equal(e.history.length,0);
  finish();
  if (slow) result('Checked');
  assert.equal(sent.length,1);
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
  result('Almost');
  assert.equal(e.captions,'Almost');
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
console.log('Early drafts, worker backpressure, pause handling and cancellation tests passed.');

// Language selection swaps visual inputs and keeps a shared Russian/French
// worker. Late captions from another language or source cannot reach the UI.
{
  const e = new Engine(), english = e.worker;
  e.select('ru');
  const shared = e.worker;
  assert.ok(english.terminated);
  english.emit({type:'ready'});
  assert.equal(e.ready,false);
  shared.emit({type:'ready'});
  const rgb = frames.map(f => ({...f,pixels:new Uint8Array(96*96*3)}));
  const sent = [];
  shared.postMessage = data => { if (data.type==='infer') sent.push(data); };
  e.handle({type:'began'});
  e.handle({type:'ended',frames:rgb});
  assert.equal(sent[0].language,'ru');
  assert.equal(sent[0].pixels.length,rgb.length*96*96*3);
  assert.equal(sent[0].refine,false);
  e.select('fr');
  assert.equal(e.worker,shared);
  assert.equal(e.ready,true);
  shared.emit({type:'result',id:sent[0].id,text:'Stale'});
  assert.equal(e.history.length,0);
  e.tracker = {reset(){}};
  await e.startVideo();
  const promise = e.videoEvent({type:'ended',frames:rgb});
  const {id,kind,language} = sent[1];
  assert.equal(language,'fr');
  assert.equal(kind,'video');
  shared.emit({type:'preview',id,text:'Draft'});
  assert.equal(e.captions,'');
  shared.emit({type:'result',id,text:'Ça va ?'});
  assert.deepEqual(await promise,{text:'Ça va ?',start:rgb[0].time,end:rgb.at(-1).time});
  assert.equal(e.history.length,0);
  const still = rgb.map(f=>({...f,mouth:mouth(1,f.time)}));
  assert.equal(await e.videoEvent({type:'ended',frames:still}),null);
  assert.equal(sent.length,2);
  const pending = e.videoEvent({type:'ended',frames:rgb});
  e.stop();
  await assert.rejects(pending,{name:'AbortError'});
  shared.emit({type:'result',id:sent[2].id,text:'Late'});
  assert.equal(e.history.length,0);
  e.select('english');
  assert.ok(shared.terminated);
  assert.equal(e.installed,false);
}

import {loadDecoder,PREFIX,EOS} from './multi/tokens.js';
import {readFile} from 'node:fs/promises';
const bytes = await readFile(new URL('./multi/tokens.txt',import.meta.url));
const text = await loadDecoder('data:text/plain;base64,'+bytes.toString('base64'));
assert.equal(text([...PREFIX.ru,43971,31259,11,3014,46157,30,EOS]),'Привет, как дела?');
assert.equal(text([...PREFIX.fr,42145,8696,11,2788,2773,2506]),'Bonjour, ça va ?');
assert.equal(text([140,238,141]),'А'); // Never render an incomplete UTF-8 suffix.
assert.equal(text([140,238,141,237]),'Ая');
assert.equal(text([2588,275,6,25543,9081,64,EOS]),"Je m'appelle Aya");
assert.equal(text([2588,275,913,247,25543,9081,64,EOS]),'Je m’appelle Aya');
console.log('Language switching, video isolation, cancellation and multilingual vocabulary tests passed.');

import {MultiReader} from './multi/reader.js';
import {cleanLiveText, motionRepeats} from './multi/repetition.js';
import {reading, consensus, confirmStart} from './multi/consensus.js';

// Vary the number of copies of the same movement independently of the
// number of repeats predicted by the text decoder.
function visualPattern(count, length=30) {
  const data = new Float32Array(count*length*512);
  for (let t=0; t<count*length; t++) {
    const phase = (t%length)/length;
    data[t*512] = Math.exp(-(((phase-0.42)/0.11) ** 2));
    data[t*512+1] = Math.exp(-(((phase-0.65)/0.09) ** 2));
  }
  return data;
}

class TestTensor {
  constructor(type,data,dims) { Object.assign(this,{data,dims}); }
  dispose() { this.disposed=true; }
}
const candidate = (text,mean=-0.2,rank=-0.1) => ({text,mean,rank});

// Drafts may prepare features, but only completed, checked captions can
// leave the multilingual reader. Files and live clips share the same checks.
for (const [language,word] of [['fr','bonjour'],['ru','здравствуйте'],
    ['fr','comment ça va'],['ru','как у вас дела']]) {
  const tensor = {dispose(){}};
  const reader = new MultiReader({Tensor:TestTensor}, {encode:{run:async () => ({cross:tensor})}});
  let copies = 1;
  reader.features = async () => ({...tensor, data:visualPattern(copies,90/copies)});
  const count = word.includes(' ') ? 2 : 3;
  const repeated = Array(count).fill(word).join(' ');
  let decodes=0;
  reader.generate = async (cross,lang) => {
    assert.equal(lang,language);
    decodes++;
    return [candidate(repeated)];
  };
  const pixels = new Uint8Array(90*96*96*3);
  const input = {pixels,language,speechSeconds:3.1,turns:9};
  assert.equal(await reader.infer({...input,kind:'draft'}),'');
  assert.equal(decodes,0);
  for (const kind of ['pause','final','video']) {
    assert.equal(await reader.infer({...input,kind}),word);
  }
  assert.equal(decodes,6);
  copies = count;
  assert.equal(await reader.infer({...input,kind:'final'}),repeated);
}

// No phrase-specific replacements. Only the same complete words can survive.
{
  const check=(a,b,active=2,turns=6)=>{
    const accept = v => reading(typeof v === 'string' ? [candidate(v)] : v,
      {seconds:active,active,turns,repeats:()=>false});
    return consensus(accept(a),accept(b),active,turns);
  };
  assert.equal(check('как дела спасибо','как дела'),'как дела');
  assert.equal(check('comment ça va','comment ça va merci'),'comment ça va');
  assert.equal(check('merci','merci beaucoup'),'');
  assert.equal(check('Как дела?','как дела'),'Как дела?');
  assert.equal(check('они говорят быстро','они говорят тихо'),'');
  assert.equal(check('je pars demain matin','je pars demain soir'),'je pars demain …');
  assert.equal(check('je ne suis pas là','je suis là'),'');
  assert.equal(check('je veux','je veux pas'),'');
  assert.equal(check('я не хочу идти домой','я хочу идти домой'),'');
  assert.equal(check('je n’ai rien entendu','je n’ai rien entendu'),'je n’ai rien entendu');
  for (const seconds of [1.2,1.3,1.8,2.4]) {
    assert.equal(check('Je m’appelle Aya',"je m'appelle aya",seconds),'Je m’appelle Aya');
    assert.equal(check("Je m'appelle Aya",'je m ’ appelle Maya',seconds),"Je m'appelle …");
    assert.equal(check("Je m'appelle Aya","je m'appelle pas Aya",seconds),'');
    assert.equal(check("Je m'appelle Aya",[candidate("Je m'appelle Aya"),
      candidate("Je m'appelle Léa",-0.2,-0.11)],seconds),"Je m'appelle …");
  }
  assert.equal(check("Je m'appelle Emma","Je m'appelle Emma"),"Je m'appelle Emma");
  assert.equal(check("J’habite ici maintenant","J'habite ici parfois"),'J’habite ici …');
  assert.equal(check("Je m'appelle Aya","Je m'en vais"),'');
  assert.equal(check('я не хочу','я не хочу'),'я не хочу');
  assert.equal(check('вот это вот это','вот это вот это',0.7,1),'');
  assert.equal(check('oui','oui',0.4,1),'oui');
  assert.equal(check('да','нет'),'');
  // A soft score in one pass shouldn't veto an otherwise clear short reply.
  assert.equal(check('bonjour',[candidate('bonjour',-0.8)]),'bonjour');
  assert.equal(check('bonjour',[candidate('bonjour',-1.6)]),'');
  assert.equal(check([candidate('merci',-1)],[candidate('merci',-1)]),'');
  assert.equal(check([candidate('слова вспомнили',-0.48)],[candidate('слова вспомнили',-0.46)],1,3),'слова вспомнили');
  assert.equal(check([candidate('ça va suivre',-0.88)],[candidate('ça va jouer',-0.72)],0.44,2),'ça va …');
  assert.equal(check('ça va jouer sur nos comportements','ça va jouer ce soir',2.4,8),'ça va jouer …');
  assert.equal(check('потом вы знаете слова вспомнили','потом все эти слова вспомнили'),'… слова вспомнили');
  assert.equal(check('давайте вспомним да','давайте вспомнить как',0.68,2),'');
  assert.equal(check('поэтому мы в','поэтому у меня',0.64,2),'');
  // Both boundaries can invent the same continuation. Only a short
  // motion should trigger the prefix guard. No phrase is substituted.
  for (const phrase of ['bonjour à tous','bonjour a tous','Bonsoir à tous']) {
    const word = phrase.split(' ')[0];
    assert.equal(check(phrase,phrase,0.64,1),word+' …');
    assert.equal(check(phrase,phrase,0.80,3),word+' …');
    assert.equal(check(phrase,word,0.72,2),word);
    assert.equal(check(word,phrase,0.72,2),word);
    assert.equal(check(phrase,phrase,1.42,5),phrase);
  }
  assert.equal(check('как дела спасибо','как дела спасибо',0.88,3),'как дела …');
  assert.equal(check('как дела спасибо','как дела спасибо',1.8,6),'как дела спасибо');
  assert.equal(check('bonjour à tous','bonjour à toi',0.72,2),'bonjour …');
  assert.equal(check('bonjour à tous','bonjour à',0.68,1),'bonjour …');
  assert.equal(check('ça va jouer sur','ça va jouer sur le',0.88,4),'ça va jouer …');
  assert.equal(check('ça va jouer','ça va suivre',0.75,3),'ça va …');
  assert.equal(check('comment ça va','comment ça va',1.1,4),'comment ça va');
  assert.equal(check('merci mais non','merci mais non',0.64,2),'');
  assert.equal(check('bonjour','bonjour mais non',0.64,2),'');
  assert.equal(check('вот это','вот это',0.8,1),'');
  assert.equal(check('bonjour',[candidate('bonjour'),candidate('bonsoir',-0.2,-0.11)]),'');
  assert.equal(check('как дела',[]),'');
  assert.equal(check('вот так вот','вот так вот',0.3,4),'');
  assert.equal(check('je vous remercie beaucoup','je vous remercie beaucoup',2,2),'');
  assert.equal(confirmStart('bonjour', [{key:'bonsoir'}]),'');
  assert.equal(confirmStart('non je veux partir', [{key:'je veux partir'}]),'');
  assert.equal(confirmStart('il faut dire que ça va', [{key:'ça veut dire que ça va'}]),'… dire que ça va');
  assert.equal(confirmStart('он был в полной памяти', [{key:'он был в'}]),'он был в полной памяти');
}
const question = 'comment ça va';
for (const seconds of [0.8,1.44,1.6,2.4,4,8]) {
  for (const suffix of [' c',' comm',' comment',' comment ça',' comment ça va']) {
    assert.equal(cleanLiveText(question+suffix,seconds,seconds,true),question);
  }
  assert.equal(cleanLiveText(question+' '+question,seconds),question);
  assert.equal(cleanLiveText('Comment ça va, COMMENT ÇA VA ?',seconds),'Comment ça va ?');
  assert.equal(cleanLiveText('comment ça va comment ça va merci',seconds),'comment ça va merci');
  assert.equal(cleanLiveText('как дела как дела как дела',seconds),'как дела');
}
assert.equal(cleanLiveText('comment ça va comment ça marche',3.4,3,true),'comment ça va comment ça marche');
assert.equal(cleanLiveText('ça va bien ça va mieux',2.4),'ça va bien ça va mieux');
assert.equal(motionRepeats(new Float32Array(60*512),512)(2),false);
assert.equal(motionRepeats(Float32Array.from({length:60},(_,i)=>i),1)(2),false);
assert.equal(cleanLiveText('Bonjour, bonjour, BONJOUR !',1.2),'Bonjour !');
assert.equal(cleanLiveText('Привет всем привет привет',1.3),'Привет всем');
assert.equal(cleanLiveText('Écoutez écoutez écoutez.',1.2),'Écoutez.');
assert.equal(cleanLiveText('avant bonjour à tous bonjour à tous après',1.4),'avant bonjour à tous après');
assert.equal(cleanLiveText('bonjour bonsoir',0.6,0.5,true),'bonjour bonsoir');
const newClause = 'ça va jouer sur notre pratique ça va';
assert.equal(cleanLiveText(newClause,61/25,2,true),newClause);
const once = 'а он был в полной памяти';
assert.equal(cleanLiveText(once+' '+once+' или других',69/25),once+' или других');
assert.equal(cleanLiveText(once+' а он был в пол',69/25,2.2,true),once);
const doubled = [once+' скажет',once+' скажет'].join(' ');
assert.equal(cleanLiveText(doubled,86/25,3,false,motionRepeats(visualPattern(2,43),512)),doubled);
for (const natural of ['вот это вот','вот так вот','да да','oui oui','très très bien',
    'ça va jouer sur nos pratiques ça va jouer sur nos comportements']) {
  assert.equal(cleanLiveText(natural,0.6),natural);
}

// A one-frame tracking spike can activate the smoothed segmenter. It must
// not launch a live prediction. Camera time, not worker speed, distinguishes
// fresh speech from a short aftershock that produces the previous line.
const rgbPixel = new Uint8Array(96*96*3);
function pulse(start, width) {
  return Array.from({length:24}, (_,i) => {
    const time = start+i/25;
    return {time, mouth:mouth(i>=8 && i<8+width ? 20 : 1,time), pixels:rgbPixel};
  });
}
assert.equal(speechMotion(pulse(0,1)).seconds,0);
assert.ok(speechMotion(pulse(0,6)).seconds>0.3);
for (const language of ['ru','fr']) {
  const e = new Engine();
  e.select(language);
  const w = e.worker, sent = [];
  w.emit({type:'ready'});
  w.postMessage = data => { if (data.type==='infer') sent.push(data); };
  const reply = (type,text) => w.emit({id:sent.at(-1).id,type,text});
  const line = language==='ru' ? 'вот так вот' : 'bonjour';
  for (let i=0; i<70; i++) {
    const time = i/25;
    e.handle(e.segmenter.push({time,mouth:mouth(i===20 ? 20 : 1,time),pixels:rgbPixel}));
  }
  assert.equal(sent.length,0);
  const finish = frames => {
    e.handle({type:'began'});
    e.handle({type:'ended',frames});
    reply('result',line);
  };
  finish(pulse(3,6));
  assert.ok(sent[0].speechSeconds>0.3);
  assert.equal(e.history.length,1);
  const echo = pulse(4,2);
  e.handle({type:'began'});
  e.segmenter.clip = echo;
  e.handle({type:'interim',settling:true,frames:echo});
  reply('preview',line);
  reply('result',line.toUpperCase()+'!');
  assert.equal(e.draft,false);
  e.segmenter.reset();
  e.handle({type:'ended',frames:echo});
  assert.equal(sent.length,2);
  assert.equal(e.history.length,1);
  finish(pulse(4.1,6)); // A clear new pronunciation still counts.
  finish(pulse(8,2)); // A later short utterance also counts.
  assert.equal(e.history.length,3);
  await e.post('action',{action:'clear'});
  finish(pulse(9,2));
  assert.equal(e.history.length,1);

  e.handle({type:'began'});
  e.segmenter.clip = pulse(10,6);
  e.handle({type:'interim',frames:e.segmenter.clip});
  e.segmenter.reset();
  e.handle({type:'discarded'});
  reply('preview','Stale');
  reply('result','Stale');
  assert.equal(e.captions,line);
  assert.equal(e.history.length,1);
  e.stop();
}
console.log('Live French and Russian word loops, real repetitions, tracking spikes and late previews passed.');

// Width and a curved inner contour can change without the lips separating.
// Simulate the tracker's 20 points, with the upper and lower arcs together.
function silentSmile(time) {
  const shape = mouth(1,0);
  const smile = Math.sin(time*8)**2;
  for (const key of ['outer','inner']) {
    const height = key==='inner' ? 0.4 : 12;
    shape[key] = Array.from({length:20},(_,i) => {
      const a = i*Math.PI/10;
      return {x:340-(36+10*smile)*Math.cos(a),
        y:280-height*Math.sin(a)-12*smile*Math.cos(a)**2};
    });
  }
  return shape;
}
for (const fps of [15,25,30]) {
  for (const pose of [silentSmile, t=>mouth(t<1 ? 1 : 19,t)]) {
    const e = new Engine();
    e.select('ru');
    e.worker.emit({type:'ready'});
    let active = false;
    for (let i=0; i<fps*3; i++) {
      const time = i/fps;
      const event = e.segmenter.push({time,mouth:pose(time),pixels:rgbPixel});
      if (event?.type==='began') active = true;
      e.handle(event);
    }
    e.handle(e.segmenter.finish());
    assert.ok(active); // The old movement trigger alone would start a clip.
    assert.ok(!e.worker.messages.includes('infer'));
    e.stop();
  }
}
for (const seconds of [0.6,0.96,2,4,8]) {
  assert.equal(cleanLiveText('как бы да да да да',seconds,seconds,false,()=>false),'');
  assert.equal(cleanLiveText('да да да да',seconds,seconds,false,()=>false),'да');
  assert.equal(cleanLiveText('oui oui oui oui',seconds,seconds,false,()=>false),'oui');
  assert.equal(cleanLiveText('да да давай',seconds),'да да давай');
}

// Script scores, not output strings. A rejected looping winner must not
// promote a plausible but unconfirmed runner-up, even a close one.
async function competingReadings(alternativeScore,turns=4) {
  class Tensor {
    constructor(type,data,dims) { Object.assign(this,{data,dims}); }
    dispose() {}
  }
  const decode = {async run({token,past}) {
    const step = past.dims[3]+1, n = token.data.length;
    const data = new Float32Array(51865*n).fill(-100);
    token.data.forEach((id,i) => {
      const base = i*51865;
      if (id===PREFIX.ru.at(-1)) data[base+3014]=0; // как
      else if (id===3014) {
        data[base+2768]=0; // бы
        data[base+46157]=alternativeScore; // дела
      } else if (id===2768 || (id===8995 && step<10)) data[base+8995]=0; // да
      else data[base+EOS]=0;
    });
    const logits = new Tensor('float32',data,[n,51865]);
    const present = new Tensor('float32',new Float32Array(0),[n,24,12,step,64]);
    return {logits,present};
  }};
  const encode = {run:async()=>({cross:{dispose(){}}})};
  const reader = new MultiReader({Tensor},{decode,encode},text);
  reader.features = async () => ({data:visualPattern(1,50),dispose(){}});
  const previews = [];
  const result = await reader.infer({pixels:new Uint8Array(50*96*96*3), language:'ru',
    kind:'pause', turns, speechSeconds:1.6}, v=>previews.push(v));
  assert.deepEqual(previews,[]);
  return result;
}
assert.equal(await competingReadings(-0.3),'');
assert.equal(await competingReadings(-5),'');
assert.equal(await competingReadings(-Infinity),'');
assert.equal(await competingReadings(-0.3,1),'');

// Exercise the reader with scripted outputs. A borderline three-word
// phrase needs a third reading, and a disputed ending must stay omitted.
{
  const encode = {run:async()=>({cross:new TestTensor()})};
  const reader = new MultiReader({Tensor:TestTensor},{encode},text);
  reader.features = async () => new TestTensor('float32',visualPattern(1,50),[50,512]);
  const pixels = new Uint8Array(50*rgbPixel.length);
  async function replay(outputs, expected, reason, turns=5) {
    const misses = [];
    reader.generate = async () => [candidate(outputs.shift(),-0.7)];
    const result = await reader.infer({pixels,language:'fr',kind:'pause',turns,speechSeconds:1.6,
      onMiss:code=>misses.push(code)});
    assert.equal(result,expected);
    assert.equal(outputs.length,0);
    assert.deepEqual(misses,reason ? [reason] : []);
  }
  const intro = "Je m'appelle Aya";
  await replay([intro,intro,'Je m’appelle Aya'],intro);
  await replay([intro,intro,'Je m’appelle Anne'],"Je m'appelle …");
  await replay([intro,'Je m’appelle Anne'],"Je m'appelle …");
  await replay([intro,intro,'Je ne sais pas'],'','disagree');
  await replay([intro,"J'habite à Lyon"],'','disagree');
  await replay([intro,intro],'','uncertain',2);
  await replay([],'','brief',0);
}

// Reproduce a high-confidence completion at both endpoints. Keep the
// scripted token scores identical and change only the mouth movements.
{
  const ids = [42145,8696,1531,8317,EOS];
  assert.equal(text(ids),'Bonjour à tous');
  const encode = {run:async()=>({cross:new TestTensor()})};
  const decode = {async run({token,past}) {
    const step = past.dims[3]+1, n = token.data.length;
    const data = new Float32Array(51865*n).fill(-100);
    const next = ids[step-PREFIX.fr.length] ?? EOS;
    for (let i=0;i<n;i++) data[i*51865+next] = 0;
    return {logits:new TestTensor('float32',data,[n,51865]),
      present:new TestTensor('float32',new Float32Array(0),[n,24,12,step,64])};
  }};
  const reader = new MultiReader({Tensor:TestTensor},{encode,decode},text);
  reader.features = async pixels => {
    const n = pixels.length / rgbPixel.length;
    return new TestTensor('float32',visualPattern(1,n),[n,512]);
  };
  for (const [peaks,duration,expected] of [
    [[0.25,0.70],0.66,'Bonjour …'],
    [[0.12,0.34,0.58,0.83],1.44,'Bonjour à tous']
  ]) {
    const frames = clip(peaks,duration);
    const {seconds,turns,padding} = speechMotion(frames);
    const pixels = new Uint8Array(frames.length * rgbPixel.length);
    const result = await reader.infer({pixels,language:'fr',kind:'final',speechSeconds:seconds,turns,padding});
    assert.equal(result,expected);
  }
}

// A rejected pause clears the draft, never becomes a transcript line, and
// cannot launch a duplicate inference when that same clip becomes final.
{
  const e = new Engine();
  e.select('ru');
  const w = e.worker;
  w.emit({type:'ready'});
  const clip = pulse(0,6);
  e.handle({type:'began'});
  e.segmenter.clip = clip;
  e.handle({type:'interim',settling:true,frames:clip});
  const id = e.running.id;
  w.emit({id,type:'preview',text:'как бы'});
  assert.equal(e.captions,'');
  w.emit({id,type:'preview',text:''});
  assert.equal(e.captions,'');
  w.emit({id,type:'result',text:'',reason:'disagree'});
  e.segmenter.reset();
  e.handle({type:'ended',frames:clip});
  assert.equal(e.history.length,0);
  assert.match((await e.post('state')).note,/disagreed/);
  assert.equal(w.messages.filter(v=>v==='infer').length,1);
  assert.equal(e.draft,false);
  e.handle({type:'began'});
  assert.equal((await e.post('state')).note,'');
  e.segmenter.clip = clip;
  e.handle({type:'interim',settling:true,frames:clip});
  w.emit({id:e.running.id,type:'result',text:'как дела'});
  assert.equal(e.captions,'');
  assert.equal(e.history.length,0);
  e.segmenter.reset();
  e.handle({type:'ended',frames:clip});
  assert.equal(e.captions,'как дела');
  assert.equal(e.history.length,1);
  assert.equal(w.messages.filter(v=>v==='infer').length,2);
  assert.equal((await e.post('state')).note,'');
  // A missed reading that finishes after the next utterance started
  // cannot erase a caption or restore an old warning.
  e.handle({type:'began'});
  e.handle({type:'ended',frames:pulse(2,6)});
  e.handle({type:'began'});
  w.emit({id:e.running.id,type:'result',text:''});
  assert.equal(e.captions,'как дела');
  assert.equal((await e.post('state')).note,'');
  e.handle({type:'ended',frames:pulse(4,6)});
  w.emit({id:e.running.id,type:'result',text:'добрый вечер'});
  assert.equal(e.captions,'добрый вечер');
  assert.equal((await e.post('state')).note,'');
  e.handle({type:'began'});
  e.handle({type:'ended',frames:pulse(6,6)});
  w.emit({id:e.running.id,type:'result',text:''});
  assert.match((await e.post('state')).note,/confirm/);
  e.missedUntil = performance.now() - 1;
  assert.equal((await e.post('state')).note,'');
  assert.equal(e.history.length,2);
  assert.equal(w.messages.filter(v=>v==='infer').length,5);
  e.stop();
}
console.log('Closed-lip movement, held poses, competing readings and abstention passed.');

// Keep all frames as input to the visual convolution, including the two
// right context frames. Both endpoint checks share one feature buffer.
{
  const quiet = pulse(0,6);
  assert.ok(speechMotion(quiet).padding > 0);
  const reopened = [...quiet,{time:1,mouth:mouth(19,1),pixels:rgbPixel}];
  assert.equal(speechMotion(reopened).padding,0);
  class Tensor {
    constructor(type,data,dims) { Object.assign(this,{data,dims}); }
    dispose() { this.disposed=true; }
  }
  let encoded, visual, beams;
  const encode = {run:async({feats})=>{
    encoded.push(feats);
    return {cross:new Tensor()};
  }};
  const reader = new MultiReader({Tensor},{encode},text);
  reader.features=async pixels=>{
    const n=pixels.length/rgbPixel.length;
    return visual=new Tensor('float32',visualPattern(1,n),[n,512]);
  };
  reader.generate=async (_,lang,width)=>{beams=width;return [candidate('как дела')];};
  for (const [kind,n,padding,expected] of [
    ['draft',30,5,[]], ['pause',30,5,[25,24]], ['final',30,0,[30,29]],
    ['final',30,15,[25,24]], ['final',17,5,[16,15]], ['video',40,3,[37,36]],
    ['video',50,3,[47,44]]
  ]) {
    const pixels=new Uint8Array(n*rgbPixel.length);
    encoded=[];
    assert.equal(await reader.infer({pixels,language:'ru',kind,padding,turns:3,speechSeconds:n/25}),
      expected.length ? 'как дела' : '');
    assert.equal(visual.dims[0],n);
    assert.deepEqual(encoded.map(t=>t.dims[0]),expected);
    assert.ok(encoded.every(t=>t.data.buffer===visual.data.buffer && t.disposed));
    if (expected.length) assert.equal(beams,5);
    assert.ok(visual.disposed);
  }
}
{
  const writes=[];
  localStorage.setItem=(key,value)=>writes.push([key,value]);
  localStorage.removeItem=key=>writes.push([key]);
  const n=workers.length;
  const examples=new Engine(undefined,{mode:'ru',remember:false});
  assert.equal(examples.mode,'ru');
  examples.select('fr');
  assert.equal(workers.length,n+1);
  examples.select('english');
  assert.deepEqual(writes,[]);
  examples.stop();
}
console.log('Final caption boundaries, draft context and examples language isolation passed.');
