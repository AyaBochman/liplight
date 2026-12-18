import { PersonalModel, Segmenter, speechMotion } from './phrases.js';
import {captionKey} from './multi/repetition.js';

const languages = {english:'English', ru:'Russian', fr:'French'};
const multilingual = mode => mode === 'ru' || mode === 'fr';
const missedPhrase = {
  brief:'Too little movement to read a phrase.',
  disagree:'The readings disagreed. Try a pause at the end.',
  uncertain:'The reader couldn’t confirm the words.'
};

// The model expects a 25 Hz timeline regardless of the camera's native rate.
function sampleVideo(frames, rgb) {
  const frameSize = rgb ? 96 * 96 * 3 : 88 * 88;
  if (!frames?.length) return null;
  const start = frames[0].time;
  const count = Math.min(500, 1 + Math.round(25 * (frames.at(-1).time - start)));
  if (!Number.isFinite(count) || count < 8) return null;
  const pixels = new Uint8Array(count * frameSize);
  let i = 0;
  for (let t = 0; t < count; t++) {
    const time = start + t / 25;
    while (i + 1 < frames.length && frames[i].time + frames[i + 1].time < time * 2) i++;
    if (frames[i].pixels?.length !== frameSize) return null;
    pixels.set(frames[i].pixels, t * frameSize);
  }
  return pixels;
}

export class Engine {
  constructor(onCaption, {mode, remember = true} = {}) {
    this.onCaption = onCaption;
    this.personal = new PersonalModel();
    this.phrases = this.personal.counts();
    this.remember = remember;
    this.mode = multilingual(mode) ? mode : 'english';
    try {
      const saved = remember && !mode && localStorage.getItem('liplight.language');
      if (multilingual(saved)) this.mode = saved;
    } catch { /* Storage is optional. */ }
    this.sensitivity = 1;
    this.refine = true;
    this.history = [];
    this.last = '';
    this.seq = this.line = this.request = this.session = this.utterance = 0;
    this.error = this.step = '';
    this.installed = this.preparing = false;
    this.progress = 0;
    this.stop();
    // The worker checks the actual cached assets, even without localStorage.
    // Only the explicit Start camera action opens a media stream.
    this.install();
  }

  get language() { return languages[this.mode] || 'My phrases'; }
  get multi() { return multilingual(this.mode); }
  get ready() {
    return this.mode !== 'personal'
      ? this.installed : !!this.teaching || Object.keys(this.phrases).length > 0;
  }

  get status() {
    if (!this.active) return 'Camera off';
    if (this.mode !== 'personal' && !this.installed) {
      return this.preparing ? 'Preparing ' + this.language + ' · ' + Math.floor(this.progress * 100) + '%' : this.language + ' unavailable';
    }
    if (this.tracking !== 'Face in view') return this.tracking;
    if (this.teaching) return this.segmenter.active ? 'Learning movement' : 'Mouth your phrase';
    if (!this.ready) return this.tracking;
    if (this.segmenter.active) return 'Reading lips';
    if (this.running && !this.running.cancelled) return 'Finishing caption';
    return 'Ready';
  }

  select(mode) {
    if (mode !== 'personal' && !Object.hasOwn(languages,mode)) return;
    if (this.mode === mode) return;
    if (this.analyzing) this.stop();
    else this.reset();
    // French and Russian use the same weights. Keep one worker in memory.
    const reuse = this.multi && multilingual(mode);
    this.mode = mode;
    if (!reuse) {
      this.worker?.terminate();
      this.worker = this.running = null;
      this.installed = this.preparing = false;
      this.error = this.step = '';
      this.progress = 0;
      this.install();
    }
    if (!this.remember) return;
    try {
      if (this.multi) localStorage.setItem('liplight.language',mode);
      else localStorage.removeItem('liplight.language');
    } catch { /* Storage is optional. */ }
  }

  install() {
    if (this.mode === 'personal' || this.preparing || this.installed) return;
    this.error = '';
    this.preparing = true;
    this.progress = 0;
    this.step = this.multi ? 'Opening the Russian and French reader…' : 'Opening the English reader…';
    try {
      const worker = new Worker(new URL(this.multi ? './multi/worker.js' : './english-worker.js', import.meta.url), {type:'module'});
      this.worker = worker;
      worker.onmessage = ({data}) => {
        if (worker !== this.worker) return;
        if (data.type === 'progress') {
          this.progress = data.progress;
          this.step = data.step;
        } else if (data.type === 'ready') {
          this.progress = 1;
          this.step = '';
          this.preparing = false;
          this.installed = true;
        } else if (data.type === 'error' && data.id == null) {
          this.fail(data.error);
        } else if (data.type === 'preview') {
          const job = this.running;
          if (!this.multi && !this.analyzing && job?.id === data.id && !job.cancelled && data.text &&
              this.canPreview(job)) this.recognized(job, data.text, true);
        } else if (data.type === 'result' || data.type === 'error') {
          this.complete(data);
        }
      };
      worker.onerror = worker.onmessageerror = () => {
        if (this.worker === worker) this.fail('Couldn’t open the reader. Check your connection and retry.');
      };
      worker.postMessage({type:'load'});
    } catch { this.fail('This browser could not start the reader. Try the latest Chrome.'); }
  }

  fail(message) {
    this.running?.reject?.(new Error(message));
    this.worker?.terminate();
    this.worker = this.running = null;
    this.preparing = this.installed = false;
    this.error = message || 'Couldn’t load the reader. Please retry.';
    this.reset();
  }

  reset() {
    for (const job of this.queue ?? []) job.reject?.(new DOMException('Stopped', 'AbortError'));
    if (this.multi) this.worker?.postMessage({type:'reset'});
    this.segmenter = new Segmenter({recorded:this.analyzing});
    this.queue = [];
    this.checked = null;
    this.previousSpeech = null;
    // Let an active inference finish, but discard its output after a reset.
    if (this.running) {
      this.running.cancelled = true;
      this.running.reject?.(new DOMException('Stopped', 'AbortError'));
    }
    clearTimeout(this.teachTimer);
    clearTimeout(this.hideTimer);
    this.teaching = this.captions = this.note = '';
    this.missedUntil = 0;
    this.draft = false;
  }

  stop() {
    this.session++;
    this.active = this.analyzing = false;
    this.tracking = 'Center your face';
    this.samples = this.fps = 0;
    this.lastCheck = null;
    this.tracker?.reset();
    this.reset();
  }

  async prepareTracker() {
    if (this.tracker) return;
    const {Tracker} = await import('./vision.js');
    const tracker = this.pendingTracker ??= new Tracker();
    try {
      await tracker.load();
      this.tracker = tracker;
    } finally {
      if (this.pendingTracker === tracker) this.pendingTracker = null;
    }
  }

  async start() {
    this.stop();
    const session = this.session;
    try {
      await this.prepareTracker();
      if (this.session !== session) return;
      this.active = true;
    } catch {
      throw new Error('Couldn’t load face tracking. Check your connection and try the latest Chrome.');
    }
  }

  async startVideo() {
    if (!this.installed || this.mode === 'personal') throw new Error('Choose a language and wait for the reader to load.');
    const starting = this.start();
    const session = this.session;
    await starting;
    if (!this.active || this.session !== session) throw new DOMException('Stopped', 'AbortError');
    this.analyzing = true;
    this.segmenter = new Segmenter({recorded:true});
  }

  flushVideo() {
    return this.videoEvent(this.segmenter.finish());
  }

  // The file reader waits for each final result. Playback, drafts and the
  // live camera transcript are deliberately separate from this timeline.
  videoEvent(event) {
    if (!event || !this.analyzing) return;
    if (event.type === 'began') this.utterance++;
    if (event.type !== 'ended') return;
    const {frames} = event;
    return new Promise((resolve,reject) => {
      this.enqueue(frames,'video',{resolve, reject, start:frames[0].time, end:frames.at(-1).time});
    });
  }

  frame(video, seconds) {
    if (!this.active || !Number.isFinite(seconds)) return;
    const {status,frame} = this.tracker.process(video, seconds, this.multi);
    this.tracking = status;
    if (this.lastCheck == null) this.lastCheck = seconds;
    if (frame) this.samples++;
    if (seconds - this.lastCheck >= 1.4) {
      this.fps = Math.round(this.samples / (seconds - this.lastCheck));
      this.lastCheck = seconds;
      this.samples = 0;
    }
    if (!this.ready) return;
    if (status === 'One face at a time') {
      if (this.analyzing) {
        const last = this.segmenter.finish();
        this.segmenter.reset();
        return this.videoEvent(last);
      }
      if (this.segmenter.active || this.teaching) this.reset();
      return;
    }
    const available = !this.analyzing && this.mode !== 'personal' && !this.running;
    const event = frame ? this.segmenter.push(frame, this.sensitivity, available) : this.segmenter.missing(seconds);
    if (this.analyzing) return this.videoEvent(event);
    this.handle(event);
  }

  teach(label) {
    if (this.teaching) { this.reset(); return; }
    if (!this.active || this.mode !== 'personal' || this.tracking !== 'Face in view' || !label?.trim()) return;
    this.reset();
    this.teaching = [...label.trim()].slice(0,120).join('');
    this.teachTimer = setTimeout(() => {
      this.reset();
      this.note = 'No complete phrase detected. Try again and pause at the end.';
    }, 10000);
  }

  handle(event) {
    if (!event) return;
    if (event.type === 'began') {
      this.utterance++;
      this.checked = null;
      this.note = '';
      this.missedUntil = 0;
    } else if (event.type === 'discarded') {
      this.checked = null;
      if (this.draft) this.show('', false);
    } else if (event.type === 'interim') {
      if (this.mode !== 'personal' && !this.running) {
        this.checked = null;
        this.enqueue(event.frames, event.settling ? 'pause' : 'draft');
      }
    } else if (event.type === 'ended') {
      if (this.mode !== 'personal') { this.finishPhrase(event.frames); return; }
      const sequence = event.frames.map(f => f.mouth);
      if (this.teaching) {
        const label = this.teaching;
        this.reset();
        try {
          const count = this.personal.add(label, sequence);
          this.phrases = this.personal.counts();
          this.note = !this.personal.persistent ? 'Storage unavailable. This example lasts until you reload.'
            : count < 3 ? 'Saved. Add another example for a stronger match.' : 'Saved. Mouth the phrase again to try it.';
        } catch (error) { this.note = error.message; }
      } else {
        const match = this.personal.predict(sequence);
        if (match) this.show(match, false);
        else this.note = 'No clear match. Try a saved phrase.';
      }
    }
  }

  show(text, draft) {
    clearTimeout(this.hideTimer);
    this.captions = text;
    this.draft = draft;
    // Do not wait for the UI's periodic device/status refresh.
    this.onCaption?.();
    if (!text) return;
    if (!draft) {
      this.last = String(++this.line);
      this.history.push({time:Date.now(), text, mode:this.mode});
      if (this.history.length > 240) this.history.shift();
    }
    this.hideTimer = setTimeout(() => this.show('', false), 6000);
  }

  canPreview(job) {
    return job.utterance === this.utterance && (job.kind === 'final' || this.segmenter.active ||
      this.queue.some(item => item.utterance === job.utterance));
  }

  recognized(job, text, draft) {
    if (!text) {
      // A slow check can finish after the next phrase has already begun.
      // Its miss must not interrupt that phrase or clear a newer caption.
      if (this.multi && job.utterance !== this.utterance) return;
      if (this.draft || (this.multi && this.captions)) this.show('',false);
      if (!draft && this.multi) {
        this.missMessage = missedPhrase[job.reason] || 'Couldn’t confirm that phrase.';
        this.missedUntil = performance.now() + 2000;
      } else if (!draft) this.note = 'Couldn’t read that. Try a short sentence facing the camera.';
      return;
    }
    this.missedUntil = 0;
    if (job.motion) {
      // Use camera time. Two unrelated results may finish almost together
      // when the worker is busy. Allow a new, clearly mouthed repetition.
      const {start, end, seconds} = job.motion;
      const previous = this.previousSpeech;
      const key = captionKey(text);
      if (previous?.key === key && (end <= previous.end ||
          (start - previous.end < 1 && seconds < 0.30))) {
        if (!draft && this.draft) this.show('', false);
        return;
      }
      if (!draft) this.previousSpeech = {key, end};
    }
    this.show(text, draft);
  }

  finishPhrase(frames) {
    // A clip only grows by appending frames. During a pause the same trimmed
    // prefix is already being checked. Promote only that exact job and only
    // with the same accuracy setting. Resumed motion extends the prefix.
    const job = this.running ?? this.checked;
    this.checked = null;
    if (job && !job.cancelled && job.kind === 'pause' &&
        job.utterance === this.utterance && job.length === frames.length &&
        job.refine === (!this.multi && this.refine)) {
      if (job === this.running) job.kind = 'final';
      else this.recognized(job, job.text, false);
      return;
    }
    this.enqueue(frames, 'final');
  }

  enqueue(frames, kind, output) {
    const motion = this.multi ? speechMotion(frames, kind==='video' ? 1 : this.sensitivity) : null;
    if (motion?.seconds === 0) {
      if (kind === 'final' && this.draft) this.show('', false);
      return output?.resolve(null);
    }
    const pixels = sampleVideo(frames, this.multi);
    if (!pixels) return output?.resolve(null);
    if (this.multi && kind === 'draft' && pixels.length < 20 * 96 * 96 * 3) return;
    if (this.queue.length >= 3) {
      this.queue.shift();
      this.note = 'Reading fell behind. Try shorter phrases with pauses between them.';
    }
    this.queue.push({
      id:++this.request, utterance:this.utterance, length:frames.length,
      kind, motion, refine:!this.multi && this.refine && kind !== 'draft', pixels, ...output
    });
    this.pump();
  }

  pump() {
    if (this.running || !this.queue.length || !this.installed) return;
    this.running = this.queue.shift();
    const {id, pixels, refine, utterance, kind, motion} = this.running;
    this.worker.postMessage({type:'infer', id, pixels, refine, utterance, kind,
      language:this.mode, speechSeconds:motion?.seconds, turns:motion?.turns,
      padding:kind==='draft' ? 0 : motion?.padding}, [pixels.buffer]);
    delete this.running.pixels;
  }

  complete({id,text,error,reason}) {
    const job = this.running;
    if (!job || job.id !== id) return;
    job.reason = reason;
    this.running = null;
    if (!job.cancelled) {
      if (job.kind === 'video') {
        if (error) job.reject(new Error(error));
        else job.resolve(text ? {text, start:job.start, end:job.end} : null);
      } else if (job.kind === 'final') {
        if (error) {
          if (this.draft) this.show('', false);
          this.note = error;
        } else this.recognized(job, text, false);
      } else if (this.multi) {
        // A short pause can be mid-sentence. Keep the checked reading (even
        // an abstention) private until the same frames become the final clip.
        if (job.kind === 'pause' && !error && this.canPreview(job)) this.checked = {...job, text};
      } else if (text && !error && this.canPreview(job)) {
        if (job.kind === 'pause') this.checked = {...job, text};
        this.recognized(job, text, true);
      }
    }
    this.pump();
  }

  async post(path, body = {}) {
    if (path === 'action') {
      switch (body.action) {
        case 'start': await this.start(); break;
        case 'stop': this.stop(); break;
        case 'mode': this.select(body.mode); break;
        case 'teach': this.teach(body.label); break;
        case 'erase':
          this.reset();
          try {
            this.personal.clear();
            this.phrases = this.personal.counts();
            if (!this.personal.persistent) this.note = 'Check browser site data to confirm saved phrases were erased.';
          }
          catch (error) { this.note = error.message; }
          break;
        case 'install': this.install(); break;
        case 'finish': if (this.segmenter.active) this.handle(this.segmenter.finish()); break;
        case 'clear': this.reset(); this.history = []; this.last = ''; break;
        case 'refine': this.refine = !!body.value; break;
        case 'motion':
          if (Number.isFinite(body.value)) this.sensitivity = Math.max(0.6, Math.min(1.65, body.value));
          break;
      }
    }
    const s = {
      seq:++this.seq, mine:true, active:this.active, mode:this.mode, installed:this.installed,
      preparing:this.preparing, step:this.step, progress:this.progress, error:this.error,
      captions:this.captions, draft:this.draft, speaking:this.segmenter.active, ready:this.ready,
      face:this.tracking === 'Face in view', status:this.status, fps:this.fps,
      note:this.note || (performance.now() < this.missedUntil ? this.missMessage : ''),
      sensitivity:this.sensitivity, refine:this.refine, teaching:this.teaching, phrases:this.phrases, last:this.last
    };
    if (this.last !== body.last) s.history = this.history.slice();
    return s;
  }
}
