// Run with node video-test.mjs. No camera, network or disk media required.
import assert from 'node:assert/strict';
import {test} from 'node:test';
import {validateURL, openSource, transcribe} from './video.js';
import {VideoPanel} from './video-ui.js';

const link = 'https://media.example.org/clip.mp4?token=private';
const clip = new File(['mock video'], 'private-name.mp4', {type:'video/mp4'});

class Video extends EventTarget {
  time = 0;
  readyState = 0;
  duration = 1;
  videoWidth = 640;
  videoHeight = 360;
  load() {
    this.readyState = this.src ? 2 : 0;
    if (this.src) queueMicrotask(() => this.dispatchEvent(new Event('loadeddata')));
  }
  removeAttribute(key) { delete this[key]; }
  pause() { this.paused = true; }
  get currentTime() { return this.time; }
  set currentTime(value) {
    this.seeking = true;
    queueMicrotask(() => {
      this.time = value;
      this.seeking = false;
      this.dispatchEvent(new Event('seeked'));
    });
  }
}
function engine(frame) {
  return {
    tracking:'Face in view', stops:0,
    startVideo() {}, frame, flushVideo() {},
    stop() { this.stops++; }
  };
}
globalThis.document = {createElement: tag => {
  assert.equal(tag,'video');
  return new Video();
}};

test('only HTTPS links with public hosts and no embedded credentials', () => {
  assert.equal(validateURL('  '+link+'#t=23  '), link);
  for (const bad of ['http://example.org','file:///tmp/a','blob:https://example.org',
    'https://name:p@example.com','https://user@example.com','javascript:alert(1)',
    ...['localhost', 'device.local.', 'router', '127.1', '2130706433', '0x7f000001',
      '[::1]', '[::ffff:192.168.22.1]', '[fe80::ffff]', '10.0.0.2', '172.17.0.2',
      '192.168.0.1', '169.254.169.254'].map(s => 'https://'+s+'/private.mp4')]) {
    assert.throws(() => validateURL(bad), /direct public HTTPS/);
  }
});

test('a local file creates no worker or request, and abort revokes the blob URL', async () => {
  const controller = new AbortController();
  const source = await openSource(clip, {signal:controller.signal});
  assert.match(source.url,/^blob:/);
  assert.equal(source.video.muted,true);
  assert.equal(source.video.src,source.url);
  assert.equal(source.video.crossOrigin,'anonymous');
  assert.equal(source.duration,1);
  controller.abort();
  assert.equal(source.video.src,undefined);
  assert.equal(source.video.paused,true);
  source.dispose();
  await assert.rejects(fetch(source.url));
  await assert.rejects(openSource(new Blob()), /could not be decoded/);
});

const requestOptions = {mode:'cors',credentials:'omit',cache:'no-store',referrerPolicy:'no-referrer',redirect:'error'};

async function urlWorker(t, respond = async () => Response.error()) {
  const messages = [];
  globalThis.self = {postMessage: m => messages.push(m)};
  t.after(() => { delete globalThis.self; });
  // Each test gets a fresh worker global and onmessage registration.
  await import('./video-url.js?test='+encodeURIComponent(t.name));
  const get = t.mock.method(globalThis,'fetch',respond);
  return {messages,get};
}

test('URL worker requests the direct file once, with no cookies, referrer or cache', async t => {
  const {messages,get} = await urlWorker(t,async () => new Response(clip));
  await self.onmessage({data:link});
  assert.equal(get.mock.calls.length,1);
  const [url, options] = get.mock.calls[0].arguments;
  assert.equal(url,link);
  assert.deepEqual(options,requestOptions);
  assert.equal(messages.at(-1).blob.size,clip.size);
  assert.equal(messages.at(-2).fraction,1);
  get.mock.mockImplementation(async () => new Response('<html>'));
  await self.onmessage({data:link});
  assert.match(messages.at(-1).message,/video file/);
  get.mock.mockImplementation(async () => { throw new Error(link); });
  await self.onmessage({data:link});
  assert.match(messages.at(-1).message,/CORS/);
  assert.ok(!JSON.stringify(messages).includes('private'));
});

const postId = '2040511285998313827';
const postLink = 'https://x.com/example/status/'+postId;
const lookup = 'https://react-tweet.vercel.app/api/tweet/'+postId;
const mp4 = 'https://video.twimg.com/amplify_video/123/vid/avc1/720x720/clip.mp4?tag=14';
const small = mp4.replace('720x720','320x320');
const video = (...variants) => ({type:'video',video_info:{variants}});
const variant = (url,bitrate=1000) => ({content_type:'video/mp4',url,bitrate});

test('public X links send only the post ID to React Tweet and fetch the highest bitrate MP4 from X', async t => {
  const data = {id_str:postId,mediaDetails:[video(
    {content_type:'application/x-mpegURL',url:mp4.replace('.mp4','.m3u8')},
    variant(mp4,4000), variant(small)
  ),video(variant(small))]};
  const {messages,get} = await urlWorker(t,async url => url===lookup ? Response.json({data}) : new Response(clip));
  for (const [url,expected] of [
    [postLink+'?t=private&s=20#private',mp4],
    [postLink.replace('x.com','mobile.twitter.com'),mp4],
    ['https://twitter.com/i/web/status/'+postId,mp4],
    ['https://x.com/i/status/'+postId,mp4],
    [postLink+'/video/2?s=20',small]
  ]) {
    get.mock.resetCalls();
    await self.onmessage({data:url});
    assert.deepEqual(get.mock.calls.map(c=>c.arguments),[[lookup,requestOptions],[expected,requestOptions]]);
    assert.equal(messages.at(-1).type,'done');
    assert.equal(messages.at(-1).blob.size,clip.size);
  }
  assert.ok(!JSON.stringify(messages).includes('private'));
});

test('X chooses the largest single-video variant when bitrate is absent', async t => {
  const data = {id_str:postId,video:{variants:[{type:'video/mp4',src:small},{type:'video/mp4',src:mp4}]}};
  const {messages,get} = await urlWorker(t,async url => url===lookup ? Response.json({data}) : new Response(clip));
  await self.onmessage({data:postLink});
  assert.deepEqual(get.mock.calls.map(c=>c.arguments[0]),[lookup,mp4]);
  assert.equal(messages.at(-1).type,'done');
});

test('unavailable posts, mismatched IDs, missing clips and unsafe X media never trigger a second request', async t => {
  const {messages,get} = await urlWorker(t);
  const data = {id_str:postId,mediaDetails:[video(variant(mp4))]};
  for (const [body,url=postLink] of [
    [{tombstone:true}],
    [{data:{...data,id_str:'2040511285998313828'}}],
    [{data:{id_str:postId,mediaDetails:[{type:'photo'}]}}],
    [{data:{...data,mediaDetails:[{type:'photo'},...data.mediaDetails]}},postLink+'/video/1'],
    [{data},postLink+'/video/2'],
    [{data:{id_str:postId,mediaDetails:[video({content_type:'application/x-mpegURL',url:mp4.replace('.mp4','.m3u8')})]}}],
    ...['https://video.twimg.com.example.org/clip.mp4','http://video.twimg.com/clip.mp4','blob:https://video.twimg.com/clip.mp4',
      'https://user@video.twimg.com/clip.mp4','https://127.0.0.1/clip.mp4','https://video.twimg.com:8443/clip.mp4']
      .map(src=>[{data:{id_str:postId,mediaDetails:[video(variant(src))]}}])
  ]) {
    get.mock.resetCalls();
    get.mock.mockImplementation(async () => Response.json(body));
    await self.onmessage({data:url});
    assert.deepEqual(get.mock.calls.map(c=>c.arguments[0]),[lookup]);
    assert.equal(messages.at(-1).type,'error');
    assert.match(messages.at(-1).message,/post|video|clip|X/);
  }
});

test('malformed X posts and YouTube pages are explained without sending the URL anywhere', async t => {
  const {messages,get} = await urlWorker(t,async () => new Response(clip));
  for (const url of ['https://x.com/example',postLink+'abc',postLink+'/video/0',
    'https://www.youtube.com/watch?v=M7lc1UVf-VE','https://youtu.be/M7lc1UVf-VE']) {
    await self.onmessage({data:url});
    assert.equal(get.mock.calls.length,0);
    assert.equal(messages.at(-1).type,'error');
    assert.match(messages.at(-1).message,url.includes('youtu') ? /YouTube/i : /post|X/);
  }
});

test('a URL download terminates its isolated worker when cancelled', async () => {
  let terminated = false;
  globalThis.Worker = class {
    postMessage(data) { assert.equal(data,link); }
    terminate() { terminated = true; }
  };
  const controller = new AbortController();
  const pending = openSource(link, {signal:controller.signal});
  controller.abort();
  await assert.rejects(pending,{name:'AbortError'});
  assert.equal(terminated,true);
  delete globalThis.Worker;
});

test('submitting an X link starts once when ready, respects cancel and leaves other videos manual', async t => {
  const elements = {player:new Video()};
  const original = globalThis.document;
  const element = () => ({
    textContent:'', removeAttribute(){}, replaceChildren(){}, append(...children){this.children=children;}
  });
  globalThis.document = {
    getElementById:id=>elements[id] ??= element(),
    createElement:tag=>tag==='video' ? new Video() : element(),
    createTextNode:text=>({textContent:text})
  };
  globalThis.Worker = class {
    postMessage() { queueMicrotask(()=>this.onmessage({data:{type:'done',blob:clip}})); }
    terminate() {}
  };
  const reader = engine(()=>{});
  const panel = new VideoPanel(reader,()=>{});
  t.after(()=>{
    panel.close();
    globalThis.document=original;
    delete globalThis.Worker;
  });
  const submit = value => {
    elements.url.value=value;
    return elements['url-form'].onsubmit({preventDefault(){}});
  };
  const read = t.mock.method(panel,'read',()=>{});
  await submit(postLink);
  assert.equal(elements['read-video'].textContent,'Cancel');
  assert.equal(read.mock.callCount(),0);
  elements['read-video'].onclick();
  reader.installed=true;
  panel.render();
  assert.equal(read.mock.callCount(),0);
  await submit(postLink);
  panel.render();
  assert.equal(read.mock.callCount(),1);
  reader.installed=false;
  await submit(postLink);
  assert.equal(read.mock.callCount(),1);
  reader.installed=true;
  panel.render();
  panel.render();
  assert.equal(read.mock.callCount(),2);
  await submit(link);
  await panel.open(clip);
  assert.equal(read.mock.callCount(),2);
  panel.append({start:.1,end:.6,text:'Hello'});
  assert.equal(panel.lines[0].button.children[0].textContent,'00:00');
});

test('samples the timeline at 25 Hz, waiting for inference and flushing the final line', async () => {
  const {video,dispose} = await openSource(clip);
  const times = [], lines = [], progress = [];
  let busy = false;
  const e = engine((frame,time) => {
    assert.equal(busy,false);
    assert.equal(frame.currentTime,time);
    times.push(time);
    if (time === .4) {
      busy = true;
      return new Promise(resolve => setImmediate(() => {
        busy = false;
        resolve({text:'Привет!',start:0,end:.4});
      }));
    }
  });
  e.flushVideo = async () => ({text:'Ça va ?',start:.48,end:.96});
  const count = await transcribe({video,engine:e,onLine:line=>lines.push(line),onProgress:p=>progress.push(p)});
  assert.equal(count,2);
  assert.deepEqual(times, Array.from({length:25}, (_,i)=>i/25));
  assert.deepEqual(lines,[{text:'Привет!',start:0,end:.4},{text:'Ça va ?',start:.48,end:.96}]);
  assert.deepEqual(progress,[0,.2,.4,.6,.8,1]);
  assert.equal(e.stops,1);
  dispose();
});

test('cancellation during inference cannot append a stale line or stop the next run', async () => {
  const {video,dispose} = await openSource(clip);
  let unblock, started;
  const pending = new Promise(resolve => { started = resolve; });
  const slow = new Promise(resolve => { unblock = resolve; });
  const controller = new AbortController();
  const e = engine(() => { started(); return slow; });
  const first = transcribe({video,engine:e,signal:controller.signal,onLine:()=>assert.fail()});
  await pending;
  controller.abort();
  assert.equal(e.stops,1);
  e.frame = () => { assert.equal(e.stops,1); };
  const next = transcribe({video,engine:e});
  unblock({text:'Too late',start:0,end:.4});
  await assert.rejects(first,{name:'AbortError'});
  assert.equal(await next,0);
  assert.equal(e.stops,2);
  dispose();
});

test('switching directly to camera mode leaves the new engine session alone', async () => {
  const {video,dispose} = await openSource(clip);
  const e = engine(() => { e.session++; });
  e.session = 4;
  await assert.rejects(transcribe({video,engine:e}),{name:'AbortError'});
  assert.equal(e.stops,0);
  dispose();
});

test('failure while seeking releases the session, and missing faces never produce text', async () => {
  const {video,dispose} = await openSource(clip);
  const e = engine(() => {});
  for (const status of ['Center your face','One face at a time']) {
    e.tracking = status;
    await assert.rejects(transcribe({video,engine:e}), /face/);
  }
  Object.defineProperty(video,'currentTime',{get:()=>1,set:()=>video.dispatchEvent(new Event('error'))});
  await assert.rejects(transcribe({video,engine:e}), /decoded/);
  assert.equal(e.stops,3);
  dispose();
});
