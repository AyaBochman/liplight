import { PersonalModel, Segmenter } from './phrases.js';

const FRAME_SIZE = 88 * 88;
const PREVIEW_KEY = 'liplight.previews';
// Inference can't be preempted. Keep the reader free for a pause or final.
const MAX_DRAFT_MS = 600;

function frameCount(frames) {
  return Math.min(500, 1 + Math.round(25 * (frames.at(-1).time - frames[0].time)));
}

// The model expects a 25 Hz timeline regardless of the camera's native rate.
function sampleVideo(frames, limit = 500) {
  if (!frames?.length) return null;
  const start = frames[0].time;
  const count = Math.min(limit, frameCount(frames));
  if (!Number.isFinite(count) || count < 8) return null;
  const pixels = new Uint8Array(count * FRAME_SIZE);
  let i = 0;
  for (let t = 0; t < count; t++) {
    const time = start + t / 25;
    while (i + 1 < frames.length && frames[i].time + frames[i + 1].time < time * 2) i++;
    if (frames[i].pixels?.length !== FRAME_SIZE) return null;
    pixels.set(frames[i].pixels, t * FRAME_SIZE);
  }
  return pixels;
}

export class Engine {
  constructor(onCaption) {
    this.onCaption = onCaption;
    this.personal = new PersonalModel();
    this.phrases = this.personal.counts();
    this.mode = 'english';
    this.sensitivity = 1;
    this.refine = true;
    this.timing = 'live';
    try {
      const saved = localStorage.getItem(PREVIEW_KEY);
      if (saved === 'off' || saved === 'pause') this.timing = saved;
    } catch { /* Optional. */ }
    this.hints = '';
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

  get ready() {
    return this.mode === 'english'
      ? this.installed : !!this.teaching || Object.keys(this.phrases).length > 0;
  }

  get status() {
    if (!this.active) return 'Camera off';
    if (this.mode === 'english' && !this.installed) {
      return this.preparing ? 'Preparing English · ' + Math.floor(this.progress * 100) + '%' : 'English unavailable';
    }
    if (this.tracking !== 'Face in view') return this.tracking;
    if (this.teaching) return this.segmenter.active ? 'Learning movement' : 'Mouth your phrase';
    if (!this.ready) return this.tracking;
    if (this.segmenter.active) return 'Reading lips';
    if (this.running && !this.running.cancelled) return 'Finishing caption';
    return 'Ready';
  }

  install() {
    if (this.preparing || this.installed) return;
    this.error = '';
    this.preparing = true;
    this.progress = 0;
    this.step = 'Opening the English reader…';
    try {
      const worker = new Worker(new URL('./english-worker.js', import.meta.url), {type:'module'});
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
          // A speculative first pass can take longer than the pause itself.
          // Let a confirmed final finish even if the next phrase has started.
          const valid = job?.id === data.id && !job.cancelled &&
            (job.kind === 'final' || this.currentPause(job));
          if (data.confirm) {
            if (!valid && job?.id === data.id) job.cancelled = true;
            worker.postMessage({type:'check', id:data.id, proceed:valid});
          }
          if (valid && data.text) {
            job.first = data.text;
            this.preview(job, data.text);
          }
        } else if (data.type === 'result' || data.type === 'error') {
          this.complete(data);
        }
      };
      worker.onerror = worker.onmessageerror = () => {
        if (this.worker === worker) this.fail('Couldn’t open the English reader. Check your connection and retry.');
      };
      worker.postMessage({type:'load'});
    } catch { this.fail('This browser could not start the English reader. Try the latest Chrome.'); }
  }

  fail(message) {
    this.worker?.terminate();
    this.worker = this.running = null;
    this.preparing = this.installed = false;
    this.error = message || 'Couldn’t load the English reader. Please retry.';
    if (this.mode === 'english') this.reset();
  }

  reset() {
    this.segmenter = new Segmenter();
    this.queue = [];
    this.checked = null;
    this.previousWords = [];
    this.draftFrames = 0;
    this.nextPreview = 0;
    // Let an active inference finish, but discard its output after a reset.
    if (this.running) this.running.cancelled = true;
    clearTimeout(this.teachTimer);
    clearTimeout(this.hideTimer);
    this.teaching = this.captions = this.note = '';
    this.draft = false;
  }

  stop() {
    this.session++;
    this.active = false;
    this.tracking = 'Center your face';
    this.msPerFrame = 0;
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

  frame(video, seconds) {
    if (!this.active || !Number.isFinite(seconds)) return;
    const {status,frame} = this.tracker.process(video, seconds);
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
      if (this.segmenter.active || this.teaching) this.reset();
      return;
    }
    const available = this.mode === 'english' && !this.running;
    const live = this.timing === 'live' && performance.now() >= this.nextPreview;
    this.handle(frame ? this.segmenter.push(frame, this.sensitivity, available, live) : this.segmenter.missing(seconds));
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
      this.previousWords = [];
      this.draftFrames = 0;
      this.nextPreview = 0;
      this.note = '';
    } else if (event.type === 'discarded') {
      this.checked = null;
      if (this.draft) this.show('', false);
    } else if (event.type === 'interim') {
      if (this.mode === 'english' && !this.running && (event.settling || this.timing === 'live')) {
        this.checked = null;
        this.enqueue(event.frames, event.settling ? 'pause' : 'draft');
      }
    } else if (event.type === 'ended') {
      if (this.mode === 'english') { this.finishEnglish(event.frames); return; }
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

  currentPause(job) {
    return job.kind === 'pause' && job.utterance === this.utterance &&
      this.segmenter.active && this.segmenter.checkedPause &&
      job.refine === this.refine && job.hints === this.hints;
  }

  preview(job, text, agreement) {
    if (this.timing === 'off' || job.hints !== this.hints) return;
    // A confirmed phrase owns the reader until the second pass completes.
    // Its full first reading can go on screen even if speech has resumed.
    // Only the checked result goes into the transcript.
    if (job.kind === 'final') {
      if (text && (!this.draft || text !== this.captions)) this.show(text, true);
      return;
    }
    if (this.timing !== 'live' || job.utterance !== this.utterance) return;
    const words = text ? text.split(/\s+/) : [];
    let count = 0;
    while (count < words.length && words[count] === this.previousWords[count]) count++;
    this.previousWords = words;
    // Let a strongly supported opening word through on the first read.
    // Compare successive reads for the rest and hold back uncertain tails.
    const shown = this.draft ? this.captions.split(/\s+/).length : 0;
    if (!shown && words.length && agreement?.[0] >= 0.80) count = Math.max(1, count);
    if (agreement) {
      for (let i = shown; i < count; i++) {
        if (agreement[i] < (i === 0 ? 0.35 : 0.50)) { count = i; break; }
      }
    }
    if (count <= shown) return;
    // A bad opening shouldn't lock the line until the end of the phrase.
    // Only revise it with a longer, repeated reading backed by the model.
    if (shown && words.slice(0, shown).join(' ') !== this.captions &&
        !(agreement?.slice(0, shown).every(share => share >= 0.75))) return;
    this.show(words.slice(0, count).join(' '), true);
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
      this.history.push({time:Date.now(), text});
      if (this.history.length > 240) this.history.shift();
    }
    this.hideTimer = setTimeout(() => this.show('', false), 6000);
  }

  finishEnglish(frames) {
    // A clip only grows by appending frames. During a pause the same trimmed
    // prefix is already being checked. Promote only that exact job and only
    // with the same accuracy setting. Resumed motion extends the prefix.
    const job = this.running ?? this.checked;
    this.checked = null;
    if (job && !job.cancelled && job.kind === 'pause' &&
        job.utterance === this.utterance && job.length === frames.length &&
        job.refine === this.refine && job.hints === this.hints) {
      if (job === this.running) {
        job.kind = 'final';
        if (job.first) this.preview(job, job.first);
      } else this.show(job.text, false);
      return;
    }
    this.enqueue(frames, 'final');
  }

  enqueue(frames, kind) {
    let limit;
    if (kind === 'draft' && this.msPerFrame > 0 && frames?.length) {
      // When the previous line kept the reader busy, the new phrase might
      // already exceed our budget. Read its opening instead of dropping
      // every preview. Leave room for a second, longer read.
      const budget = Math.max(24, Math.floor(MAX_DRAFT_MS / this.msPerFrame));
      if (frameCount(frames) > budget) {
        limit = this.draftFrames ? budget : Math.floor(budget * 0.7);
        if (limit < this.draftFrames + 5) return;
      }
    }
    const pixels = sampleVideo(frames, limit);
    if (!pixels) return;
    if (kind === 'draft') this.draftFrames = pixels.length / FRAME_SIZE;
    if (this.queue.length >= 3) {
      this.queue.shift();
      this.note = 'Reading fell behind. Try shorter phrases with pauses between them.';
    }
    this.queue.push({
      id:++this.request, utterance:this.utterance, length:frames.length,
      kind, refine:this.refine && kind !== 'draft', hints:this.hints, pixels
    });
    this.pump();
  }

  pump() {
    if (this.running || !this.queue.length || !this.installed) return;
    this.running = this.queue.shift();
    const {id, pixels, refine, hints, kind} = this.running;
    this.running.started = performance.now();
    this.running.frames = pixels.length / FRAME_SIZE;
    this.worker.postMessage({type:'infer', id, pixels, refine, hints,
      speculative:kind === 'pause', previews:this.timing !== 'off'}, [pixels.buffer]);
    delete this.running.pixels;
  }

  complete({id,text,error,agreement}) {
    const job = this.running;
    if (!job || job.id !== id) return;
    this.running = null;
    if (!job.cancelled) {
      // Measure even a late draft. The next phrase still benefits from it.
      if (job.kind === 'draft' && !error) {
        this.msPerFrame = (performance.now() - job.started) / job.frames;
      }
      if (job.kind === 'final') {
        if (error || !text) {
          if (this.draft) this.show('', false);
          this.note = error || 'Couldn’t read that. Try a short sentence facing the camera.';
        } else this.show(text, false);
      } else if (!error && job.utterance === this.utterance && this.segmenter.active) {
        if (job.kind === 'draft') {
          // Leave some CPU time for tracking and a possible finish. Pause
          // jobs bypass this cooldown, even with live previews turned off.
          const now = performance.now();
          this.nextPreview = now + Math.min(200, (now - job.started) / 5);
          this.preview(job, text, agreement);
        } else if (text && this.currentPause(job)) {
          this.checked = {...job, text};
          this.preview(job, text);
        }
      }
    }
    this.pump();
  }

  async post(path, body = {}) {
    if (path === 'action') {
      switch (body.action) {
        case 'start': await this.start(); break;
        case 'stop': this.stop(); break;
        case 'mode':
          if (this.mode !== body.mode) {
            this.mode = body.mode === 'personal' ? 'personal' : 'english';
            this.reset();
          }
          break;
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
        case 'timing':
          if (!['live','pause','off'].includes(body.value)) break;
          this.timing = body.value;
          this.previousWords = [];
          if (this.draft && (this.timing === 'off' || this.running?.kind !== 'final')) this.show('', false);
          try { localStorage.setItem(PREVIEW_KEY, this.timing); } catch { /* Session only. */ }
          break;
        case 'hints':
          this.hints = String(body.value ?? '').trim().slice(0,120);
          this.previousWords = [];
          if (this.draft) this.show('', false);
          break;
        case 'motion':
          if (Number.isFinite(body.value)) this.sensitivity = Math.max(0.6, Math.min(1.65, body.value));
          break;
      }
    }
    const s = {
      seq:++this.seq, mine:true, active:this.active, mode:this.mode, installed:this.installed,
      preparing:this.preparing, step:this.step, progress:this.progress, error:this.error,
      captions:this.captions, draft:this.draft, speaking:this.segmenter.active, ready:this.ready,
      face:this.tracking === 'Face in view', status:this.status, note:this.note, fps:this.fps,
      sensitivity:this.sensitivity, refine:this.refine, timing:this.timing, hints:this.hints,
      teaching:this.teaching, phrases:this.phrases, last:this.last
    };
    if (this.last !== body.last) s.history = this.history.slice();
    return s;
  }
}
