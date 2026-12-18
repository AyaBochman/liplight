// On-device phrase recognition. Store user-chosen labels and short traces of
// four measurements per frame. Never persist video, audio or face landmarks.
const STORAGE_KEY = 'liplight.phrases.v1';
const STEPS = 32, MAX_PHRASES = 32, MAX_EXAMPLES = 8;

function squaredDistance(a, b) {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += (a[i] - b[i]) ** 2;
  return sum;
}

function mix(a, b, weight) {
  return a.map((v, i) => v + weight * (b[i] - v));
}

// Measure each contour along the eye line and its perpendicular, in units
// of inter-eye distance. Coordinates are image pixels, not viewport pixels.
function dimensions(mouth) {
  if (!mouth?.leftEye || !mouth.rightEye) return null;
  const {leftEye: left, rightEye: right, outer, inner} = mouth;
  const dx = right.x - left.x, dy = right.y - left.y;
  const scale = dx * dx + dy * dy;
  if (!Number.isFinite(scale) || scale < 18 ** 2) return null;
  function bounds(points) {
    if (!points || points.length < 4) return null;
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (const point of points) {
      const px = point.x - left.x, py = point.y - left.y;
      const x = (px * dx + py * dy) / scale;
      const y = (py * dx - px * dy) / scale;
      if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
      x0 = Math.min(x0, x); x1 = Math.max(x1, x);
      y0 = Math.min(y0, y); y1 = Math.max(y1, y);
    }
    return {width: x1 - x0, height: y1 - y0};
  }
  const o = bounds(outer), i = bounds(inner);
  if (!o || !i || o.width < 0.25 || o.width > 1.55 || o.height < 0.03 ||
      o.height > 1.1 || i.height > o.height + 0.06 || i.width > o.width + 0.06) return null;
  // Compare opposite points at the center of the inner contour. The bounding
  // box alone has height even for a smile with the lips pressed together.
  let gap = i.height;
  if (inner.length === 20) {
    gap = 0;
    for (let k=4; k<=6; k++) {
      const top = inner[k], bottom = inner[20-k];
      gap += ((bottom.y-top.y)*dx - (bottom.x-top.x)*dy) / (3*scale);
    }
  }
  return {outer: o, inner: i, gap};
}

function trace(sequence) {
  if (!Array.isArray(sequence) || sequence.length < 8) return null;
  const raw = [];
  for (const sample of sequence) {
    const d = dimensions(sample?.mouth ?? sample);
    if (d) raw.push([d.inner.height, 0.75 * d.outer.height, 0.85 * d.outer.width, 0.55 * d.inner.width]);
  }
  if (raw.length < 8 || raw.length < sequence.length * 0.9) return null;

  // Smooth jitter, exclude one-frame glitches, then trim idle time.
  const last = raw.length - 1;
  const smoothed = raw.map((v, t) => t === 0 || t === last ? v :
    v.map((x, c) => (raw[t - 1][c] + 2 * x + raw[t + 1][c]) * 0.25));
  const start = mix(smoothed[0], smoothed[1], 0.5);
  const end = mix(smoothed[last], smoothed[last - 1], 0.5);
  let excursion = 0, moving = 0;
  for (let i = 0; i <= last; i++) {
    excursion = Math.max(excursion, squaredDistance(smoothed[i], start));
    if (squaredDistance(raw[i], start) > 0.035 ** 2) moving++;
  }
  if (excursion <= 0.05 ** 2 || moving < 3) return null;
  const threshold = Math.max(0.018 ** 2, 0.015 * excursion);
  let firstMove = 0, lastMove = last;
  while (firstMove < last && squaredDistance(smoothed[firstMove], start) <= threshold) firstMove++;
  while (lastMove > 0 && squaredDistance(smoothed[lastMove], end) <= threshold) lastMove--;
  const left = Math.max(0, firstMove - 2), right = Math.min(last, lastMove + 2);
  if (right - left < 5) return null;
  return Array.from({length: STEPS}, (_, t) => {
    const x = left + t * (right - left) / (STEPS - 1), i = Math.floor(x);
    return mix(smoothed[i], smoothed[Math.min(i + 1, right)], x - i);
  });
}

function pattern(values) {
  const mean = [0, 0, 0, 0];
  for (const v of values) for (let c = 0; c < 4; c++) mean[c] += v[c] / STEPS;
  return {
    pose: values.map(v => v.map((x, c) => x - 0.8 * mean[c])),
    slope: values.map((v, t) => v.map((_, c) =>
      0.5 * (values[Math.min(t + 1, STEPS - 1)][c] - values[Math.max(t - 1, 0)][c]))),
    energy: values.reduce((total, v) => total + squaredDistance(v, mean), 0) / STEPS
  };
}

// Banded dynamic time warping allows local timing changes but penalizes
// stretching a single posture to match several separate mouth movements.
function distance(a, b) {
  const norm = 0.5 * (a.energy + b.energy) + 0.0004;
  let previous = new Float64Array(STEPS + 1).fill(Infinity);
  let row = new Float64Array(STEPS + 1);
  previous[0] = 0;
  for (let i = 1; i <= STEPS; i++) {
    row.fill(Infinity);
    for (let j = Math.max(1, i - 5); j <= Math.min(STEPS, i + 5); j++) {
      const cost = squaredDistance(a.pose[i - 1], b.pose[j - 1]) +
                   squaredDistance(a.slope[i - 1], b.slope[j - 1]);
      row[j] = cost + Math.min(previous[j - 1], Math.min(row[j - 1], previous[j]) + 0.04 * norm);
    }
    [row, previous] = [previous, row];
  }
  return Math.sqrt(previous[STEPS] / norm / STEPS);
}

function validTrace(values) {
  return Array.isArray(values) && values.length === STEPS &&
    values.every(v => Array.isArray(v) && v.length === 4 &&
      v.every(x => Number.isFinite(x) && x >= 0 && x < 2));
}

export class PersonalModel {
  constructor() {
    this.phrases = new Map();
    this.persistent = true;
    this.unreadable = false;
    let raw;
    try { raw = localStorage.getItem(STORAGE_KEY); }
    catch { this.persistent = false; return; }
    if (raw === null) return;
    try {
      const entries = JSON.parse(raw);
      if (!Array.isArray(entries) || entries.length > MAX_PHRASES) throw new Error();
      for (const [label, examples] of entries) {
        if (typeof label !== 'string' || !label.trim() || [...label].length > 120 ||
            !Array.isArray(examples) || !examples.length || examples.length > MAX_EXAMPLES ||
            !examples.every(validTrace)) throw new Error();
        this.phrases.set(label, examples);
      }
    } catch {
      this.phrases.clear();
      this.unreadable = true;
    }
  }

  counts() {
    return Object.fromEntries([...this.phrases].map(([label, examples]) => [label, examples.length]));
  }

  add(text, sequence) {
    const label = String(text ?? '').trim().replace(/\s+/gu, ' ');
    if (!label || [...label].length > 120) throw new Error('Enter a phrase of 1 to 120 characters.');
    if (this.unreadable) throw new Error('Saved phrases could not be read. Clear them to start again.');
    if (!this.phrases.has(label) && this.phrases.size >= MAX_PHRASES) {
      throw new Error('The phrase list is full. You can still add examples for existing phrases.');
    }
    const example = trace(sequence);
    if (!example || pattern(example).energy < 0.0004) {
      throw new Error('Keep your face in view. Mouth the full phrase clearly, then pause.');
    }
    const examples = this.phrases.get(label) ?? [];
    examples.push(example);
    if (examples.length > MAX_EXAMPLES) examples.shift();
    this.phrases.set(label, examples);
    if (this.persistent) {
      try { localStorage.setItem(STORAGE_KEY, JSON.stringify([...this.phrases])); }
      catch { this.persistent = false; }
    }
    return examples.length;
  }

  predict(sequence) {
    if (!this.phrases.size) return '';
    const sample = trace(sequence);
    if (!sample) return '';
    const query = pattern(sample);
    if (query.energy < 0.0004) return '';
    let best = Infinity, second = Infinity, result = '';
    for (const [label, examples] of this.phrases) {
      const scores = examples.map(v => distance(query, pattern(v))).sort((a, b) => a - b);
      const score = scores.length > 1 ? 0.8 * scores[0] + 0.2 * scores[1] : 1.1 * scores[0];
      if (score < best) {
        second = best; best = score; result = label;
      } else {
        second = Math.min(second, score);
      }
    }
    return best < 0.52 && second > best * 1.22 + 0.045 ? result : '';
  }

  clear() {
    this.phrases.clear();
    this.unreadable = false;
    try {
      localStorage.removeItem(STORAGE_KEY);
      this.persistent = true;
    } catch {
      this.persistent = false;
    }
  }
}

// Preview early without changing the boundary between two phrases.
const DRAFT_INTERVAL = 0.40;
const END_PADDING = 0.20;

function poseOf(d, gap = d.inner.height) {
  return [gap, 0.7 * d.outer.height, 0.62 * d.outer.width];
}

// A single bad landmark can move the segmenter's smoothed pose for several
// frames. Check the original samples before sending a live clip to MultiVSR.
// The three-frame median uses only frames already available.
export function speechMotion(frames, sensitivity = 1) {
  const poses = [];
  for (const {mouth, time} of frames) {
    const d = dimensions(mouth);
    if (d) poses.push({time, values:poseOf(d,d.gap)});
  }
  if (poses.length < 5) return {seconds:0};
  const smooth = [];
  let start, end, lastGapChange;
  let low = Infinity, high = -Infinity, direction = 0, turns = 0;
  const excursion = 0.035 / sensitivity;
  for (let i=1; i<poses.length-1; i++) {
    const values = poses[i].values.map((b,k) => {
      const a = poses[i-1].values[k], c = poses[i+1].values[k];
      return a + b + c - Math.max(a,b,c) - Math.min(a,b,c);
    });
    // A held pose, width change or one-way jaw shift isn't enough. Require
    // a sustained opening and closing (or the reverse) above tracker noise.
    const gap = values[0];
    low = Math.min(low,gap);
    high = Math.max(high,gap);
    if (direction <= 0 && gap-low >= excursion) {
      if (direction < 0) turns++;
      direction = 1;
      high = gap;
    } else if (direction >= 0 && high-gap >= excursion) {
      if (direction > 0) turns++;
      direction = -1;
      low = gap;
    }
    const time = poses[i].time;
    smooth.push({time, values});
    while (smooth.length > 2 && time - smooth[0].time > 0.13) smooth.shift();
    if (Math.abs(gap - smooth[0].values[0]) * sensitivity > 0.026) lastGapChange = time;
    if (squaredDistance(values, smooth[0].values) * sensitivity ** 2 > 0.026 ** 2) {
      start ??= smooth[0].time;
      end = time;
    }
  }
  if (start == null || !turns) return {seconds:0};
  // Width can drift after the lips close. A moving or newly opening mouth
  // at a manual cut must keep its final frames. Keep one frame for the median.
  const last = poses.at(-1), gap = last.values[0];
  const quietSince = gap < 0.025 && lastGapChange != null ? lastGapChange : end;
  const steady = Math.abs(gap-smooth.at(-1).values[0]) * sensitivity < 0.026;
  const padding = steady ? Math.max(0, Math.min(5, Math.round(25*(last.time-quietSince))-1)) : 0;
  return {start, end, seconds:end-start, turns, padding};
}

export class Segmenter {
  constructor({recorded = false} = {}) {
    // When reading a file we can look further ahead for a genuine pause.
    // Keep the live timing independent, including its early draft checks.
    this.recorded = recorded;
    this.reset();
  }

  reset() {
    this.history = [];
    this.clip = [];
    this.poses = [];
    this.smooth = null;
    this.previousTime = this.lastMotion = this.lastPreview = -Infinity;
    this.checkedPause = false;
    this.hits = this.motionFrames = 0;
  }

  get active() { return this.clip.length > 0; }

  missing(time) {
    if (!Number.isFinite(time) || time - this.previousTime <= 0.30) return null;
    if (this.active) return this.finish();
    this.reset();
    return null;
  }

  push(frame, sensitivity = 1, canPreview = true) {
    const t = frame.time;
    if (!Number.isFinite(t) || t <= this.previousTime) return null;
    const event = this.missing(t);
    const d = dimensions(frame.mouth);
    if (!d) return event;
    this.previousTime = t;
    const pose = poseOf(d);
    this.smooth = this.smooth ? mix(this.smooth, pose, 0.57) : pose;
    this.poses.push({t, values: this.smooth});
    while (this.poses.length > 2 && t - this.poses[0].t > 0.16) this.poses.shift();
    const change = Math.sqrt(squaredDistance(this.smooth, this.poses[0].values));
    const moving = change * sensitivity * (this.recorded ? 1.3 : 1) > (this.active ? 0.032 : 0.048);
    if (moving) {
      this.lastMotion = t;
      this.checkedPause = false;
      this.hits++;
    } else {
      this.hits = Math.max(0, this.hits - 1);
    }
    if (!this.active) {
      // Retain a short lead-in so the first consonant survives onset detection.
      this.history.push(frame);
      while (t - this.history[0].time > (this.recorded ? 0.76 : 0.38)) this.history.shift();
      if (this.hits < 2) return event;
      this.clip = this.history;
      this.history = [];
      this.motionFrames = this.hits;
      this.lastPreview = t;
      return {type: 'began', frames: this.clip.slice()};
    }
    this.clip.push(frame);
    if (moving) this.motionFrames++;
    const duration = t - this.clip[0].time;
    const pause = this.recorded ? 1.05 : duration >= 5 ? 0.32 : 0.63;
    if (duration >= 8 || t - this.lastMotion >= pause) return this.finish();
    // When the worker is busy, leave the preview due. The next free
    // frame will include all the motion since the last draft.
    if (!canPreview || this.motionFrames < 4) return null;
    const quiet = t - this.lastMotion;
    if (quiet >= END_PADDING && !this.checkedPause) {
      this.checkedPause = true;
      this.lastPreview = t;
      return {type: 'interim', settling: true, frames: this.finalFrames()};
    }
    if (quiet < 0.10 && t - this.lastPreview >= DRAFT_INTERVAL - 1e-6) {
      this.lastPreview = t;
      return {type: 'interim', frames: this.clip.slice()};
    }
    return null;
  }

  finalFrames() {
    return this.clip.filter(f => f.time <= this.lastMotion + (this.recorded ? 0.32 : END_PADDING));
  }

  finish() {
    if (!this.active) return null;
    const frames = this.finalFrames();
    const good = this.motionFrames >= 4 && frames.length >= 8;
    this.reset();
    return good ? {type: 'ended', frames} : {type: 'discarded', frames: []};
  }
}
