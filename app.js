'use strict';
const $ = id => document.getElementById(id);
let engine, panel, videoMode = false;
const languages = {
  english:{lang:'en',name:'English',label:'English',sample:'Speak in silence.'},
  personal:{lang:'',name:'My phrases',label:'My phrases',sample:'Speak in silence.'},
  ru:{lang:'ru',name:'Russian',label:'Русский',sample:'Говори без звука.',example:'«Ты можешь открыть окно?»'},
  fr:{lang:'fr',name:'French',label:'Français',sample:'Parle en silence.',example:'« Tu peux ouvrir la fenêtre ? »'}
};
function updateLanguage(mode) {
  const {lang,name,label,sample,example} = languages[mode];
  const multi = !!example;
  for (const id of ['sample','swatch','caption','mode-label']) $(id).lang=lang;
  $('mode-label').textContent=label;
  $('sample').textContent=$('swatch').textContent=sample;
  $('setup-title').textContent=name+' captions';
  $('progress').setAttribute('aria-label','Preparing '+name);
  $('reader-credit').href = multi ? 'https://github.com/Sindhu-Hegde/multivsr' :
    'https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx';
  $('reader-credit').textContent = multi ? 'MultiVSR · Research model ↗' : 'Research and non-commercial use only ↗';
  $('prompt').textContent = videoMode ? 'Open a clip and select Read lips to get a timestamped transcript.' :
    multi ? 'Try '+example+' Pause for a caption. Unclear words may be skipped.' : 'Mouth a short phrase, then pause to finish each line.';
}
let captionTimer, lastDraft = '';
const video = $('feed');
let stream, active = false, starting = false, last = '', lines = [];
let state = {}, message = '', noticeTimer, clipWindow, clipText, loop = 0, failures = 0;

// Draw two families of curves, like lip contours tapering to a single line.
function lips(){
  const art = $('art');
  let paths = '<defs><linearGradient id="red"><stop stop-color="#fc1928" stop-opacity="0"/><stop offset=".27" stop-color="#ef112e"/><stop offset=".48" stop-color="#ff6262"/><stop offset=".75" stop-color="#ee1728"/><stop offset="1" stop-color="#f11924" stop-opacity="0"/></linearGradient></defs>';
  for (let i=0; i<35; i++) {
    const k=i/34, a=103*k, b=107*k, lift=15*Math.sin(k*3.14);
    const top = 'M0 '+(159+36*k)+' C133 '+(160-68*k)+' 204 '+(164+30*k)+' 276 158 C340 '+(152-a*.24)+' 386 '+(146-a*1.29)+' 427 '+(154-a*.90)+' Q450 '+(160-a*.71)+' 473 '+(154-a*.90)+' C514 '+(146-a*1.29)+' 560 '+(152-a*.24)+' 624 158 C698 '+(155+41*k)+' 769 '+(166-65*k)+' 900 '+(161+28*k);
    const bottom='M0 '+(159-32*k)+' C123 '+(164+64*k)+' 209 '+(146-29*k)+' 276 158 C342 '+(160+b*.33)+' 362 '+(161+b+lift)+' 450 '+(161+b*.97)+' C538 '+(161+b+lift)+' 558 '+(160+b*.33)+' 624 158 C691 '+(147-29*k)+' 777 '+(166+63*k)+' 900 '+(161-44*k);
    paths+='<path d="'+top+' '+bottom+'" fill="none" stroke="url(#red)" stroke-width="'+(.64+.46*k)+'" opacity="'+(.44+.51*Math.pow(k,4))+'"/>';
  }
  art.innerHTML=paths;
}
lips();

function notice(text, ms=4300){
  clearTimeout(noticeTimer); message=text; showNotice();
  if (ms) noticeTimer=setTimeout(()=>{message='';showNotice()},ms);
}
function showNotice(){
  const text=message || (!videoMode && state.teaching ? 'Mouth “'+state.teaching+'” and pause' : !videoMode && state.note) ||
      (active && state.fps && state.fps<20 && state.face ? 'Low frame rate. Try brighter light.' : '');
  $('notice').textContent = text || ''; $('notice').hidden = !text;
}

async function post(path, body){
  if (!engine) {
    const {Engine} = await import('./engine.js');
    engine ??= new Engine(() => {
      // Read the latest state after the engine has finished this event.
      queueMicrotask(() => post('state',{}).catch(disconnected));
    });
  }
  render(await engine.post(path,{last,...body}));
}
const action=(action,args={})=>post('action',{action,...args});
function disconnected(){
  if (stream) release();
  $('connection').textContent='Couldn’t load reader';
  $('start').disabled=true;
  notice('Please reload Liplight to reconnect.',0);
}
async function poll(){
  try {
    await post('state',{});
    if (!panel && location.hash==='#video') await switchSource(true);
    if (failures>=3) notice('');
    failures=0;
  }
  catch { if (++failures===3) disconnected(); }
  setTimeout(poll, active||state.preparing ? 150:650);
}

function render(s){
  if (s.seq <= (state.seq||0)) return;
  if (active && (!s.mine || !s.active)) {
    release();
    notice('Camera session ended. Start again here when ready.');
  }
  const personal = s.mode==='personal';
  const needSetup = !personal && !s.installed;
  $('setup').hidden=!needSetup;
  $('lessons').hidden=!personal;
  const {name}=languages[s.mode];
  if (s.mode!==state.mode) updateLanguage(s.mode);
  $('install').hidden=!s.error || s.preparing;
  const percent = Math.floor(s.progress*100)+'%';
  const loadingText = s.error || s.step || 'Preparing '+name+'…';
  if ($('setup-desc').textContent!==loadingText) $('setup-desc').textContent=loadingText;
  $('progress').hidden=!s.preparing;
  $('progress').value=s.progress;
  $('live-mode').disabled=$('video-mode').disabled=starting;
  $('connection').textContent=personal || s.installed ? name+' · On device' :
    s.preparing ? 'Preparing '+name+' · '+percent : name+' unavailable';
  if (videoMode) {
    state=s;
    panel.render();
    showNotice();
    return;
  }
  $('start').disabled=starting;
  $('status').textContent=starting?'Starting camera':active?s.status:'Camera off';
  $('fps').textContent=active && s.fps && s.face ? s.fps+' fps' : '';
  $('finish').disabled=!active||!s.speaking;
  $('draft').hidden=!s.draft;
  if (s.captions!==state.captions || s.draft!==state.draft || s.active!==state.active) {
    clearTimeout(captionTimer);
    const line=active?s.captions:'';
    lastDraft=line;
    $('caption').textContent=line;
    requestAnimationFrame(fitCaption);
  }
  $('overlay').hidden=!active||!s.captions;

  if (active && !personal && s.installed && state.preparing) notice(name+' is ready. Mouth a sentence.',2600);
  if (s.error && s.installed && s.error!==state.error) notice(s.error);
  $('teach').textContent=s.teaching?'Cancel example':'Add example';
  $('label').disabled=!!s.teaching;
  if (JSON.stringify(s.phrases)!==JSON.stringify(state.phrases)){
    $('list').replaceChildren();
    for(const [text,n] of Object.entries(s.phrases)){
      const btn=document.createElement('button'), count=document.createElement('small');
      count.textContent=n+'×';btn.append(document.createTextNode(text),count);
      btn.onclick=()=>{$('label').value=text;updateTeach()};
      $('list').append(btn);
    }
  }
  if (s.history) {
    last=s.last;
    lines=s.history;
    $('lines').replaceChildren();
    for (const entry of lines){
      const li=document.createElement('li'), time=document.createElement('time');
      li.lang=languages[entry.mode]?.lang || '';
      time.textContent=new Date(entry.time).toLocaleTimeString([],{hour:'2-digit',minute:'2-digit',second:'2-digit'});
      li.append(time,document.createTextNode(entry.text));$('lines').append(li);
    }
    $('scroll').scrollTop=$('scroll').scrollHeight;
  }
  $('count').textContent=lines.length+(lines.length===1?' line':' lines');
  $('copy-btn').disabled=!lines.length;
  $('clear').disabled=!lines.length && !s.captions;
  $('empty').hidden=!!lines.length || needSetup || (personal&&!Object.keys(s.phrases).length);
  state=s; updateTeach();showNotice();updateFloat();
}

function updateTeach(){
  $('teach').disabled=!state.teaching && !(active && state.face && $('label').value.trim());
}
function release(){
  loop++;
  active=false;
  if (stream) stream.getTracks().forEach(t=>t.stop());
  video.srcObject=null;stream=null;
  $('stage').classList.remove('live');
  video.hidden=true;$('off').hidden=false;$('overlay').hidden=true;
  $('start').querySelector('span').textContent='Start camera';
  $('start').querySelector('use').setAttribute('href','#camera');
  $('status').textContent='Camera off';
  updateFloat();
}
function stop(){
  release();
  post('action',{action:'stop'}).catch(()=>{});
}
function capture(id){
  if (id!==loop || !active) return;
  if (document.hidden && clipWindow && !clipWindow.closed) clipWindow.setTimeout(()=>capture(id),34);
  else if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(()=>capture(id));
  else setTimeout(()=>capture(id),34);
  if (video.readyState<2) return;
  try { engine.frame(video, video.currentTime); }
  catch { stop();notice('Face tracking stopped. Please restart the camera.',9000); }
}
$('start').onclick=async()=>{
  if (stream) return stop();
  if (starting) return;
  starting=true;$('start').disabled=$('video-mode').disabled=true;notice('');
  try{
    // Load the tracker while the browser asks for video permission. The
    // tracker receives no frames until video starts and start() completes.
    engine.prepareTracker().catch(()=>{}); // start() retries and reports errors.
    stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:'user',width:{ideal:1280},height:{ideal:720},frameRate:{ideal:30,max:30}},audio:false});
    stream.getVideoTracks()[0].addEventListener('ended',stop,{once:true});
    video.srcObject=stream;video.hidden=false;await video.play();
    notice('Preparing face tracking…',0);
    await action('start');
    notice('');
    active=true;$('off').hidden=true;$('stage').classList.add('live');
    $('start').querySelector('span').textContent='Stop camera';
    $('start').querySelector('use').setAttribute('href','#stop');
    if (!state.ready && state.mode==='personal') notice('Type a phrase and select Add example.');
    capture(++loop);
  }catch(e){
    stop();
    notice(e.message?.includes('face tracking')?e.message:e.name==='NotAllowedError'?'Allow camera access for this page and your browser in system settings.':'Couldn’t open the camera. Close other camera apps and try again.',9000);
  }finally{starting=false;$('start').disabled=$('video-mode').disabled=false}
};
document.addEventListener('visibilitychange',()=>{ if (active) capture(++loop); });
window.addEventListener('pagehide',()=>{if(stream)stop();if(videoMode)panel.close();clipWindow?.close()});
$('install').onclick=()=>action('install');
$('label').oninput=updateTeach;
$('teach').onclick=()=>action('teach',{label:$('label').value});
$('erase').onclick=async()=>{
  if(confirm('Permanently erase all learned movements and phrase labels from this browser?')){
    await action('erase');$('label').value='';updateTeach();
  }
};
$('finish').onclick=()=>action('finish');
$('clear').onclick=()=>videoMode ? panel.clear() : action('clear');
$('copy-btn').onclick=async()=>{
  try{await navigator.clipboard.writeText((videoMode ? panel.lines : lines).map(l=>l.text).join('\n'));notice('Transcript copied',1800)}
  catch{notice('Clipboard unavailable. Select the text to copy it.')}
};
$('full').onclick=async()=>{
  if(document.fullscreenElement) return document.exitFullscreen();
  if ($('stage').requestFullscreen) {
    try{await $('stage').requestFullscreen();return}catch{}
  }
  $('stage').classList.toggle('wide');
};
document.addEventListener('keydown',e=>{
  if(e.key==='Escape')$('stage').classList.remove('wide');
  if(!videoMode&&e.key==='Enter'&&e.metaKey&&state.speaking)action('finish');
});
const panes={style:'Subtitle appearance',mode:'Lip reading',help:'How to use Liplight'};
Object.keys(panes).forEach(id=>$(id).onclick=()=>{
  Object.keys(panes).forEach(k=>$(k+'-pane').hidden=k!==id);
  $('modal-title').textContent=panes[id];
  $('motion').value=state.sensitivity||1;
  $('refine').checked=state.refine!==false;
  document.querySelectorAll('.choice').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.mode===state.mode)));
  document.querySelector('[data-mode=personal]').hidden=videoMode;
  $('quality').hidden=state.mode!=='english';
  $('dialog').showModal();
});
$('close').onclick=()=>$('dialog').close();
$('dialog').onclick=e=>{if(e.target===$('dialog'))$('dialog').close()};
document.querySelectorAll('.choice').forEach(b=>b.onclick=()=>{
  if (b.dataset.mode!==state.mode) {
    if (videoMode) panel.clear();
    notice('');
    action('mode',{mode:b.dataset.mode});
  }
  $('dialog').close();
});
$('refine').onchange=()=>action('refine',{value:$('refine').checked});
$('motion').onchange=()=>action('motion',{value:Number($('motion').value)});
function showPlaybackCaption(text) {
  clearTimeout(captionTimer);
  lastDraft=text;
  $('caption').textContent=text;
  $('overlay').hidden=!text;
  if (text) requestAnimationFrame(fitCaption);
  updateFloat();
}

async function switchSource(next) {
  if (!engine || starting || next===videoMode) return;
  if (!panel) {
    const {VideoPanel} = await import('./video-ui.js');
    panel ??= new VideoPanel(engine,showPlaybackCaption);
  }
  if (starting || videoMode===next) return;
  if (stream) stop();
  if (next && engine.mode==='personal') await action('mode',{mode:'english'});
  videoMode=next;
  if (location.hash==='#video' || !location.hash) {
    history.replaceState(null,'',location.pathname+location.search+(next?'#video':''));
  }
  panel.close();
  notice('');
  $('stage').classList.toggle('video',next);
  $('stage').setAttribute('aria-label',next?'Recorded video and captions':'Live camera and captions');
  $('live-mode').setAttribute('aria-pressed',String(!next));
  $('video-mode').setAttribute('aria-pressed',String(next));
  $('off').hidden=$('start').hidden=$('finish').hidden=next;
  $('picker').hidden=!next;
  $('fps').textContent='';
  $('draft').hidden=true;
  $('mic-label').textContent=next?'Local processing · No microphone':'Camera only · No microphone';
  last=null;
  updateLanguage(engine.mode);
  await post('state');
}
$('live-mode').onclick=()=>switchSource(false).catch(disconnected);
$('video-mode').onclick=()=>switchSource(true).catch(disconnected);
window.addEventListener('hashchange',()=>switchSource(location.hash==='#video').catch(disconnected));

const styles={
  serif:["Baskerville, Georgia, serif",'italic','600'],
  modern:['-apple-system, BlinkMacSystemFont, Helvetica Neue, Arial, sans-serif','normal','700'],
  classic:['Georgia, serif','normal','400']
};
// Keep text on whole lines. A long caption is fitted first, then shown
// in timed groups, so no words disappear above a scrolling container.
function fitCaption(){
  clearTimeout(captionTimer);
  const el=$('caption');
  if ((!active&&!videoMode)||!lastDraft||$('overlay').hidden) return;
  if (videoMode) panel.groups=null;
  el.textContent=lastDraft;
  const preferred=Number($('size').value);
  let size=preferred;
  const width=$('stage').clientWidth;
  const floor=Math.min(preferred, width<500?24:32);
  el.style.fontSize=size+'px';
  while (size>floor && el.clientHeight>size*1.23*2+8) {
    size=Math.max(floor,size-2);el.style.fontSize=size+'px';
  }
  if (el.clientHeight<size*1.23*3+9) return;
  const parts=[];
  let line='';
  for (const word of lastDraft.split(/\s+/)) {
    const next=line?line+' '+word:word;
    el.textContent=next;
    if (line && el.clientHeight>size*1.23*2+8) {parts.push(line);line=word;}
    else line=next;
  }
  if (line) parts.push(line);
  if (videoMode) { panel.showGroups(parts); return; }
  if(state.draft){el.textContent=parts.at(-1);return;}
  function part(i){
    el.textContent=parts[i];
    if (i+1<parts.length) captionTimer=setTimeout(()=>part(i+1),Math.min(2600,5500/parts.length));
  }
  part(0);
}
new ResizeObserver(fitCaption).observe($('stage'));
function applyStyle(){
  const [family,slant,weight]=styles[$('font').value]||styles.serif;
  const root=document.documentElement.style;
  root.setProperty('--face',family);root.setProperty('--slant',slant);root.setProperty('--weight',weight);
  root.setProperty('--size',$('size').value+'px');
  $('pt').textContent=$('size').value+' px';
  try {localStorage.setItem('caption-appearance',JSON.stringify([$('font').value,$('size').value]))}catch{}
  fitCaption();
  updateFloat();
}
$('size').oninput=$('font').onchange=applyStyle;
function updateFloat(){
  if (!clipWindow || clipWindow.closed || !clipText) return;
  const v=clipText, [family,slant,weight]=styles[$('font').value]||styles.serif;
  const value=videoMode ? lastDraft : active?(state.captions||state.status):'Camera off';
  if (v.textContent!==value) v.textContent=value;
  Object.assign(v.style,{color:'#ff6267',fontFamily:family,fontStyle:slant,fontWeight:weight,fontSize:'min('+$('size').value+'px, 9vw, 29vh)',lineHeight:'1.22',overflowWrap:'anywhere',textWrap:'balance'});
  let px = Math.min(Number($('size').value),clipWindow.innerWidth*.09,clipWindow.innerHeight*.29);
  while (v.offsetHeight>clipWindow.innerHeight-30 && px>19) {
    px-=2; v.style.fontSize=px+'px';
  }
}
$('float').onclick=async()=>{
  if (clipWindow && !clipWindow.closed) {clipWindow.close();return}
  try {
    clipWindow=window.documentPictureInPicture ?
      await documentPictureInPicture.requestWindow({width:720,height:185}) :
      window.open('','liplight-captions','popup,width=720,height=190');
    if(!clipWindow)throw Error();
    const doc=clipWindow.document;doc.title='Liplight subtitles';
    doc.body.style.cssText='background:#170206;display:grid;place-items:center;min-height:100vh;box-sizing:border-box;margin:0;padding:16px;text-align:center';
    clipText=doc.createElement('div');doc.body.replaceChildren(clipText);
    updateFloat();
    if (!window.documentPictureInPicture) notice('Subtitles opened in a separate window. Chrome also supports always-on-top captions.');
  } catch {notice('Allow pop-up windows for Liplight to float subtitles.')}
};
try {
  const [font,size]=JSON.parse(localStorage.getItem('caption-appearance')||'[]');
  if(Object.hasOwn(styles,font)) $('font').value=font;
  if(Number(size)>=28&&Number(size)<=76) $('size').value=size;
}catch{}
applyStyle();
poll();
