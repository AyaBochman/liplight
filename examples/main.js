import {Engine} from '../engine.js';
import {openSource,transcribe} from '../video.js';

const clips = [
  ['english','English','en','english.mp4','MultiVSR · 4.0 s','So this is part of the Paradise Papers that came out this weekend.'],
  ['english','English','en','english2.webm','LRS2 · 3.5 s','Can they improve on that score and possibly run away with the trophy?'],
  ['ru','Russian','ru','russian.mp4','HSE 44.134 · 4.1 s','Потом все эти слова вспомнили.'],
  ['ru','Russian','ru','russian2.mp4','HSE 1.122 · 9.2 s','Он был в полной памяти, лицо же его было хотя и весьма утомлённое, но ясное, почти радостное, а взгляд весёлый, приветливый, зовущий.'],
  ['fr','French','fr','french2.mp4','MultiVSR excerpt · 2.6 s','Ça va jouer sur nos comportements.'],
  ['fr','French','fr','french.mp4','MultiVSR full clip · 6.4 s','Ça veut dire que ça va jouer sur nos pratiques, ça va jouer sur nos comportements. Donc on va avoir des…']
];
const status = document.querySelector('#status');
const word = v => v.toLowerCase().normalize('NFC').replaceAll('ё','е').replace(/[^\p{L}\p{N}]+/gu,'');
// Display uncertainty marks next to the retained words. A gap isn't an
// extra spoken word and should not count as an insertion in the score.
const split = s => s.trim().replace(/(^|\s)…\s+(?=\S)/gu,'$1…')
  .replace(/\s+…$/u,'…').split(/\s+/).filter(w => word(w));
function align(ref,hyp) {
  const a=split(ref), b=split(hyp);
  const d=Array.from({length:a.length+1},(_,i)=>Array.from({length:b.length+1},(_,j)=>i+j));
  for (let i=1;i<=a.length;i++) for (let j=1;j<=b.length;j++) {
    d[i][j]=Math.min(d[i-1][j]+1,d[i][j-1]+1,d[i-1][j-1]+Number(word(a[i-1])!==word(b[j-1])));
  }
  const ops=[];
  for(let i=a.length,j=b.length;i||j;){
    const same=i&&j&&word(a[i-1])===word(b[j-1]);
    if(i&&j&&d[i][j]===d[i-1][j-1]+(same?0:1)) ops.push([a[--i],b[--j],same?'':'mark']);
    else if(i&&d[i][j]===d[i-1][j]+1) ops.push([a[--i],null,'del']);
    else ops.push([null,b[--j],'ins']);
  }
  return {ops:ops.reverse(),edits:d[a.length][b.length],length:a.length};
}

function compare(row,hyp) {
  const {ops,edits,length}=align(row.reference,hyp);
  row.actual.classList.remove('waiting');
  row.actual.lang=hyp ? row.lang : 'en';
  row.expected.replaceChildren();row.actual.replaceChildren();
  function append(el,value,tag) {
    if (!value) return;
    if (el.childNodes.length) el.append(' ');
    const node=tag ? document.createElement(tag) : document.createTextNode('');
    node.textContent=value;
    el.append(node);
  }
  for(const [a,b,tag] of ops) {
    append(row.expected,a,tag);
    append(row.actual,b,tag);
  }
  if(!hyp)row.actual.textContent='No caption';
  const strong=document.createElement('strong');
  strong.textContent=edits ? Math.round(edits/length*100)+'% word error rate' : 'Exact match';
  row.score.replaceChildren(strong, edits ? ' · '+edits+(edits===1?' edit':' edits')+' / '+length+' words' : ' · '+length+' words');
  row.result={edits,length};
}

const items = clips.map(([mode,name,lang,file,meta,reference],index) => {
  const template = document.querySelector('#row').content.cloneNode(true);
  const $ = selector => template.querySelector(selector);
  const number = index % 2 + 1;
  const src = new URL(file,import.meta.url);
  const info = document.createElement('span');
  info.textContent = meta;
  $('h2').append(name, info);
  const video = $('video');
  video.src = src.href;
  video.setAttribute('aria-label',name+' example '+number);
  video.addEventListener('play', () => {
    for (const other of items) if (other.video !== video) other.video.pause();
  });
  const row = {
    mode, name, lang, src, reference, video, number,
    article:$('article'), button:$('button'), expected:$('.reference'),
    actual:$('.prediction'), score:$('.score')
  };
  row.expected.lang = lang;
  row.expected.textContent = reference;
  row.button.onclick = () => controller ? controller.abort() : run(row);
  document.querySelector('#examples').append(template);
  return row;
});

let controller;
const filters = [...document.querySelectorAll('.languages button')];

function action(row,label) {
  row.button.textContent = label;
  row.button.setAttribute('aria-label',label+' · '+row.name+' example '+row.number);
}

function summary(stopped=false) {
  const rows = items.filter(row=>!row.article.hidden);
  const results = rows.filter(row=>row.result);
  const exact = results.filter(row=>!row.result.edits).length;
  const score = results.length+' of '+rows.length+' scored · '+exact+(exact===1?' exact match':' exact matches');
  status.textContent = (stopped?'Stopped · ':'') + (results.length ? score : rows.length+' clips · Runs in your browser');
  for (const item of items) action(item,item.result?'Run again':'Read lips');
}
for (const filter of filters) {
  filter.onclick = () => {
    for (const other of filters) other.setAttribute('aria-pressed',String(other===filter));
    for (const row of items) {
      row.article.hidden = filter.dataset.mode!=='all' && filter.dataset.mode!==row.mode;
      if (row.article.hidden) row.video.pause();
    }
    summary();
  };
}
summary();

async function infer(engine,row,signal) {
  while (!engine.installed) {
    signal.throwIfAborted();
    if (engine.error) throw Error(engine.error);
    row.actual.textContent = 'Preparing reader · '+Math.round(engine.progress*100)+'%';
    await new Promise(resolve=>setTimeout(resolve,150));
  }
  signal.throwIfAborted();
  const response = await fetch(row.src,{signal});
  if (!response.ok) throw Error('Clip unavailable. Try again.');
  const source = await openSource(await response.blob(),{signal});
  const lines = [];
  try {
    await transcribe({
      video:source.video, engine, signal,
      onLine:line=>lines.push(line.text),
      onProgress:f=>row.actual.textContent='Reading lips · '+Math.floor(f*100)+'%'
    });
    return lines.join(' ');
  } finally {source.dispose();}
}

async function run(row) {
  if (controller) return;
  controller = new AbortController();
  const {signal} = controller;
  for (const filter of filters) filter.disabled = true;
  for (const item of items) item.button.disabled = item !== row;
  status.textContent = 'Reading '+row.name+' example '+row.number;
  row.article.setAttribute('aria-busy','true');
  action(row,'Stop');
  row.result = null;
  row.expected.textContent = row.reference;
  row.actual.classList.add('waiting');
  row.actual.lang = 'en';
  row.actual.textContent = 'Loading clip…';
  row.score.textContent = '';
  let engine;
  try {
    engine = new Engine(undefined,{mode:row.mode,remember:false});
    const output = await infer(engine,row,signal);
    signal.throwIfAborted();
    compare(row,output);
  } catch (error) {
    row.actual.textContent = signal.aborted ? 'Stopped' : error.message;
    if (!signal.aborted) row.score.textContent = 'No score';
  } finally {
    row.article.removeAttribute('aria-busy');
    engine?.stop();
    engine?.worker?.terminate();
    for (const item of items) item.button.disabled = false;
    for (const filter of filters) filter.disabled = false;
    controller = null;
    summary(signal.aborted);
  }
}
window.addEventListener('pagehide',()=>controller?.abort());
