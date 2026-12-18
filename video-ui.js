import {openSource, transcribe, videoPage} from './video.js';

const $ = id => document.getElementById(id);
function clock(seconds) {
  const pad = n => String(Math.floor(n)).padStart(2, '0');
  return (seconds >= 3600 ? Math.floor(seconds/3600)+':' : '') + pad(seconds/60%60) + ':' + pad(seconds%60);
}

// Only the open clip owns these records. The camera history stays separate.
export class VideoPanel {
  constructor(engine, caption) {
    this.engine = engine;
    this.caption = caption;
    this.player = $('player');
    this.lines = [];
    this.queued = false;
    this.player.ontimeupdate = this.player.onseeked = () => this.sync();
    $('browse').onclick = () => $('file').click();
    $('file').onchange = () => {
      const file = $('file').files[0];
      $('file').value = '';
      if (file) this.open(file);
    };
    const hint = $('link-hint').textContent;
    const updateLink = () => {
      const page = videoPage($('url').value);
      $('open-link').textContent = page?.id ? 'Read lips' : 'Open';
      $('link-hint').textContent = page?.error || (page?.id
        ? 'React Tweet receives the post ID. Liplight loads the video from X and reads it on this device.'
        : hint);
      return page;
    };
    $('url').oninput = updateLink;
    $('url-form').onsubmit = e => {
      e.preventDefault();
      const page = updateLink();
      if (page?.error) {
        $('url').select();
        return;
      }
      return this.open($('url').value, !!page?.id);
    };
    $('read-video').onclick = () => {
      if (this.opening) this.close();
      else if (this.reading || this.queued) this.cancel();
      else this.read();
    };
    $('remove-video').onclick = () => this.close();
  }

  status(text, fraction) {
    const bar = $('video-progress');
    bar.hidden = fraction === undefined;
    if (fraction == null) bar.removeAttribute('value');
    else bar.value = fraction;
    $('video-status').textContent = text;
    $('video-info').hidden = !text && !this.clip;
    $('remove-video').hidden = !this.clip;
  }

  render() {
    const ready = this.engine.installed;
    // The video and the selected reader can finish loading in either order.
    if (this.queued && ready) {
      this.queued = false;
      this.read();
      return;
    }
    if (this.queued && this.engine.error) {
      this.queued = false;
      this.status('Retry loading the reader, then select Read lips.');
    }
    const loading = !!this.opening, busy = !!this.reading || this.queued;
    $('picker').hidden = !!this.clip;
    $('player').hidden = !this.clip;
    $('browse').disabled = $('url').disabled = $('open-link').disabled = loading;
    $('status').textContent = loading ? 'Opening video' : this.queued ? 'Preparing reader' : busy ? 'Reading lips' : this.clip ? clock(this.clip.duration) : 'Video';
    $('read-video').hidden = !this.clip && !loading;
    $('read-video').disabled = !busy && !loading && !ready;
    $('read-video').textContent = loading || busy ? 'Cancel' : this.lines.length ? 'Read again' : 'Read lips';
    $('mode').disabled = busy || loading;
    $('copy-btn').disabled = !this.lines.length;
    $('clear').disabled = !this.lines.length || busy;
    $('empty').hidden = !!this.lines.length || !ready || loading || busy || !!this.clip || !$('video-info').hidden;
    $('count').textContent = this.lines.length + (this.lines.length===1 ? ' line' : ' lines');
  }

  clear() {
    this.queued = false;
    this.lines = [];
    this.current = this.groups = null;
    $('lines').replaceChildren();
    this.caption('');
    this.status(this.clip ? 'Choose the spoken language and select Read lips.' : '');
    this.render();
  }

  cancel() {
    this.queued = false;
    this.reading?.abort();
    this.reading = null;
    this.status('Stopped. You can start again from the beginning.');
    this.render();
  }

  close() {
    this.reading?.abort();
    this.reading = null;
    this.opening?.abort();
    this.opening = null;
    this.player.pause();
    this.player.removeAttribute('src');
    this.player.load();
    this.clip?.dispose();
    this.clip = null;
    $('file').value = $('url').value = '';
    $('url').oninput();
    this.clear();
  }

  async open(input, fromX = false) {
    this.close();
    const owner = this.opening = new AbortController();
    this.status(fromX ? 'Finding video on X…' : 'Opening video…', null);
    this.render();
    try {
      const clip = await openSource(input, {
        signal:owner.signal,
        onProgress: p => this.status('Loading video' + (p == null ? '…' : ' · '+Math.floor(p*100)+'%'),p)
      });
      if (owner.signal.aborted) { clip.dispose(); return; }
      this.clip = clip;
      this.player.muted = true;
      this.player.src = clip.url;
      this.queued = fromX;
      this.status(fromX ? 'Waiting for the reader…' : 'Choose the spoken language and select Read lips.');
    } catch (error) {
      if (!owner.signal.aborted) this.status(error.message);
    } finally {
      if (this.opening === owner) {
        this.opening = null;
        this.render();
      }
    }
  }

  async read() {
    if (!this.clip || !this.engine.installed || this.reading) return;
    this.clear();
    const owner = this.reading = new AbortController();
    this.status('Preparing face tracking…', null);
    this.render();
    try {
      const count = await transcribe({
        engine:this.engine, video:this.clip.video, signal:owner.signal,
        onProgress:p => this.status('Reading lips · '+Math.floor(p*100)+'%',p),
        onLine:line => this.append(line),
      });
      if (!owner.signal.aborted) this.status(count
        ? 'Finished. Select a line to jump to that moment.'
        : 'No clear lip movements detected. Try a closer view of the speaker.');
    } catch (error) {
      if (!owner.signal.aborted) this.status(error.message);
    } finally {
      if (this.reading === owner) {
        this.reading = null;
        this.render();
      }
    }
  }

  append(line) {
    const row = document.createElement('li'), button = document.createElement('button');
    const time = document.createElement('time');
    const start = clock(line.start), end = clock(line.end);
    time.textContent = start === end ? start : start + ' – ' + end;
    button.lang = $('caption').lang;
    button.append(time, document.createTextNode(line.text));
    button.onclick = () => {
      this.player.currentTime = line.start;
      this.sync();
      this.player.play().catch(()=>{});
    };
    row.append(button);
    $('lines').append(row);
    this.lines.push({...line, button});
    this.sync();
    this.render();
  }

  // Long lines are split to fit by the caption renderer. Use playback time
  // for paging so pausing or seeking also stops or rewinds the subtitles.
  showGroups(groups) {
    this.groups = groups;
    if (!groups || !this.current) return;
    const {start,end} = this.current;
    const fraction = Math.max(0, (this.player.currentTime-start) / Math.max(.04,end-start));
    const i = Math.min(groups.length-1, Math.floor(fraction*groups.length));
    if ($('caption').textContent !== groups[i]) $('caption').textContent = groups[i];
  }

  sync() {
    if (!this.clip) return;
    const t = this.player.currentTime;
    const line = this.lines.find(item => t >= item.start && t < item.end);
    if (this.current === line) return this.showGroups(this.groups);
    this.groups = null;
    this.current?.button.removeAttribute('aria-current');
    this.current = line;
    line?.button.setAttribute('aria-current','true');
    this.caption(line?.text || '');
  }
}
