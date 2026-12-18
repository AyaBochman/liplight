import {PREFIX, EOS} from './tokens.js';
import {motionRepeats} from './repetition.js';
import {reading, consensus, confirmStart, canRecheck} from './consensus.js';

const FRAME = 96 * 96 * 3;
const HIDDEN = 512;
const CONTEXT = 2;
const STRIDE = 24 * 12 * 64;
const VOCAB = 51865;

// Rank continuations across beams. Normalize each row separately to keep
// scores comparable. Only text tokens and end-of-text can follow the prompt.
function expand(logits, beams, width) {
  const best = [];
  for (let b = 0; b < beams.length; b++) {
    const row = logits.subarray(b * VOCAB, (b + 1) * VOCAB);
    let max = -Infinity, sum = 0;
    for (let i=0; i<row.length; i++) if (row[i] > max) max = row[i];
    for (let i=0; i<row.length; i++) sum += Math.exp(row[i] - max);
    if (!Number.isFinite(sum) || !sum) throw Error('Invalid multilingual scores.');
    const base = beams[b].score - max - Math.log(sum);
    for (let id=0; id<=EOS; id++) {
      const score = base + row[id];
      if (best.length === width && score <= best[width-1].score) continue;
      let j = best.length;
      while (j && best[j-1].score < score) j--;
      best.splice(j, 0, {parent:b, id, score});
      if (best.length > width) best.pop();
    }
  }
  return best.map(item => ({...item, opening:beams[item.parent].opening ?? item.score,
    ids:[...beams[item.parent].ids,item.id]}));
}

export class MultiReader {
  constructor(ort, sessions, text) {
    this.ort = ort;
    this.sessions = sessions;
    this.text = text;
  }

  async features(pixels, utterance, keep) {
    const n = pixels.length / FRAME;
    const values = new Float32Array(n * HIDDEN);
    // Only the first convolution mixes adjacent frames. When the live clip
    // grows, recompute its old right edge and the last resampled frame.
    const reuse = this.prefix?.id === utterance ? this.prefix.data : null;
    this.prefix = null;
    const start = reuse ? Math.max(0, Math.min(n, reuse.length / HIDDEN) - CONTEXT - 1) : 0;
    if (start) values.set(reuse.subarray(0, start * HIDDEN));
    for (let i=start; i<n; i+=20) {
      const end = Math.min(n, i + 20);
      const left = Math.max(0, i-CONTEXT), right = Math.min(n, end+CONTEXT);
      const data = new Float32Array((right-left) * FRAME);
      for (let j=0; j<data.length; j++) data[j] = pixels[left*FRAME+j] / 255;
      const frames = new this.ort.Tensor('float32', data, [right-left,96,96,3]);
      try {
        const {feats} = await this.sessions.visual.run({frames});
        values.set(feats.data.subarray((i-left)*HIDDEN, (end-left)*HIDDEN), i*HIDDEN);
        feats.dispose();
      } finally { frames.dispose(); }
    }
    if (keep) this.prefix = {data:values, id:utterance};
    return new this.ort.Tensor('float32', values, [n,HIDDEN]);
  }

  async generate(cross, language, width, limit) {
    const prefix = PREFIX[language];
    let beams = [{id:prefix[0], ids:[], score:0}];
    let past = new this.ort.Tensor('float32', new Float32Array(0), [1,24,12,0,64]);
    const finished = [];
    try {
      for (let step=0; step<limit + prefix.length - 1; step++) {
        const token = new this.ort.Tensor('int32', Int32Array.from(beams,b=>b.id), [beams.length,1]);
        let result;
        try { result = await this.sessions.decode.run({cross, token, past}); }
        finally { token.dispose(); }
        past.dispose();
        const {present, logits} = result;
        past = present;
        if (step < prefix.length - 1) {
          beams[0].id = prefix[step + 1];
          logits.dispose();
          continue;
        }
        let choices;
        try { choices = expand(logits.data, beams, width); }
        finally { logits.dispose(); }
        for (const candidate of choices) {
          if (candidate.id !== EOS) continue;
          // Include the two fixed transcription controls in the length
          // normalization, as in the original model's search.
          const rank = candidate.score / (7 + candidate.ids.length);
          finished.push({text:this.text(candidate.ids), rank, opening:candidate.opening,
            mean:candidate.score/candidate.ids.length});
        }
        if (choices[0].id === EOS) return finished.sort((a,b) => b.rank-a.rank);
        beams = choices.filter(b => b.id !== EOS);
        // Keep only the history of the best surviving hypotheses.
        if (beams.length !== present.dims[0] || beams.some((b,i) => b.parent !== i)) {
          const stride = STRIDE * (step+1);
          const data = new Float32Array(stride * beams.length);
          beams.forEach((b,i) => data.set(present.data.subarray(b.parent*stride,(b.parent+1)*stride), i*stride));
          past = new this.ort.Tensor('float32', data, [beams.length,24,12,step+1,64]);
          present.dispose();
        }
      }
      // Hitting the safety limit is not a completed utterance.
      return [];
    } finally { past.dispose(); }
  }

  async infer({pixels, language, kind, utterance, speechSeconds, turns, padding=0, onMiss}) {
    const n = pixels?.length / FRAME;
    if (!Object.hasOwn(PREFIX,language) || !(pixels instanceof Uint8Array) ||
        !Number.isInteger(n) || n < 1 || n > 350) throw Error('Invalid multilingual input.');
    const miss = reason => {
      if (kind !== 'draft') onMiss?.(reason);
      return '';
    };
    if (!Number.isInteger(turns) || turns < 1 || !Number.isFinite(speechSeconds) ||
        speechSeconds < 0.24 || n < 15) return miss('brief');

    const feats = await this.features(pixels, utterance, kind==='draft' || kind==='pause');
    try {
      // Warm the visual cache while the speaker is moving, without generating
      // speculative words. The pause and final jobs reuse these features.
      if (kind === 'draft') return '';
      const trim = !Number.isInteger(padding) ? 0 : Math.max(0, Math.min(padding, 5, n-16));
      const length = n-trim;
      const active = Math.min(speechSeconds, length/25);
      const evidence = {active, turns, seconds:length/25,
        repeats:motionRepeats(feats.data.subarray(0,length*HIDDEN), HIDDEN)};

      const check = async (frames, start=0) => {
        let cross;
        const view = new this.ort.Tensor('float32',
          feats.data.subarray(start*HIDDEN,(start+frames)*HIDDEN),[frames,HIDDEN]);
        try {
          ({cross} = await this.sessions.encode.run({feats:view}));
          const limit = Math.min(100, Math.ceil(frames*0.48)+6);
          return reading(await this.generate(cross,language,5,limit), evidence);
        } finally {
          cross?.dispose();
          view.dispose();
        }
      };
      const full = await check(length);
      if (!full) return miss('uncertain');
      // Check a second ending without cutting the last syllable off a
      // brief reply. Longer predictions still need the wider 120 ms check.
      const step = full[0].tokens.length <= 2 && active <= 1.5 ? 1 : 3;
      const shorter = await check(length-step);
      if (!shorter) return miss('uncertain');
      const agreed = consensus(full, shorter, active, turns);
      // Changing only the end can't verify a weak opening shared by both
      // passes. Change the start by one frame, keeping the rest for context.
      const weakStart = agreed && !agreed.startsWith('…') && full[0].weakStart && shorter[0].weakStart;
      if (weakStart || (!agreed && canRecheck(full,shorter,active,turns))) {
        const shifted = await check(length-1, 1);
        if (!shifted) return miss('uncertain');
        return confirmStart(agreed || full[0].text, shifted) || miss('disagree');
      }
      if (agreed) return agreed;
      return miss([...full,...shorter].some(o=>o.key!==full[0].key) ? 'disagree' : 'uncertain');
    } finally { feats.dispose(); }
  }
}
