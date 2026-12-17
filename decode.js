// Auto-AVSR outputs one log-probability distribution per frame. Keep the
// probability of ending in a blank separate from ending in a spoken token:
// a repeated token only emits another copy if a blank came between them.
function format(text) {
  const words = text.replaceAll('▁', ' ').trim().toLowerCase().split(/\s+/)
    .map(w => w === 'i' || w.startsWith("i'") ? 'I' + w.slice(1) : w).join(' ');
  return words.charAt(0).toUpperCase() + words.slice(1);
}

function greedy(data, tokens) {
  let previous = 0, text = '';
  for (let base = 0; base < data.length; base += tokens.length) {
    let best = 0;
    for (let i = 1; i < tokens.length; ++i) {
      if (data[base + i] > data[base + best]) best = i;
    }
    if (best !== previous && best && !tokens[best].startsWith('<')) text += tokens[best];
    previous = best;
  }
  return format(text);
}

// A soft prior on completed words only. No spelling correction or insertion:
// every candidate must have been emitted by the visual model.
function prior(word, words) {
  if (!words?.size || !word || /[0-9]/.test(word)) return 0;
  const lower = word.toLowerCase();
  const rank = words.get(lower);
  if (rank != null) return 0.1 * (1 - Math.log1p(rank) / Math.log1p(words.size));
  const stem = lower.replace(/(?:n't|'s|'d|'ve|'ll|'m|'re|ing|ed|es|s)$/, '');
  if (stem !== lower && (words.has(stem) || words.has(stem + 'e'))) return -0.15;
  return -1.65;
}

export function decode(data, tokens, options = {}) {
  const size = tokens.length;
  if (!size || !data.length || data.length % size) return '';
  if (options.greedy) return greedy(data, tokens);

  const width = options.beamWidth ?? 20;
  const words = options.words;
  let beams = [{ text: '', last: 0, blank: 1, spoken: 0, bonus: 0, word: '' }];
  for (let base = 0; base < data.length; base += size) {
    let peak = data[base];
    for (let i = 1; i < size; ++i) peak = Math.max(peak, data[base + i]);
    if (!Number.isFinite(peak)) continue;
    // Scale every probability by the same factor. Re-normalizing after each
    // step keeps long utterances stable without a log-sum-exp per transition.
    let blank = Math.exp(data[base] - peak);
    const candidates = [];
    for (let i = 1; i < size; ++i) {
      const delta = data[base + i] - peak;
      if (delta < -10) continue;
      if (tokens[i].startsWith('<')) blank += Math.exp(delta);
      else candidates.push({ id: i, p: Math.exp(delta) });
    }
    if (candidates.length > 12) {
      candidates.sort((a, b) => b.p - a.p);
      candidates.length = 12;
    }
    if (!candidates.length) {
      for (const b of beams) { b.blank += b.spoken; b.spoken = 0; }
      continue;
    }

    // Two SentencePiece paths with identical text and last token have
    // identical future transitions. Merge their probability mass.
    const next = new Map();
    function add(text, last, bonus, word, b, s) {
      if (!b && !s) return;
      const key = last + ':' + text;
      let entry = next.get(key);
      if (!entry) {
        entry = { text, last, bonus, word, blank: 0, spoken: 0 };
        next.set(key, entry);
      }
      entry.blank += b;
      entry.spoken += s;
    }
    for (const beam of beams) {
      const total = beam.blank + beam.spoken;
      const repeat = beam.last ? beam.spoken * Math.exp(data[base + beam.last] - peak) : 0;
      add(beam.text, beam.last, beam.bonus, beam.word, total * blank, repeat);
      const closed = beam.bonus + prior(beam.word, words);
      for (const { id, p } of candidates) {
        const piece = tokens[id], boundary = piece.startsWith('▁');
        const mass = id === beam.last ? beam.blank : total;
        add(beam.text + piece, id, boundary ? closed : beam.bonus,
          boundary ? piece.slice(1) : beam.word + piece, 0, mass * p);
      }
    }
    beams = Array.from(next.values());
    for (const b of beams) b.score = Math.log(b.blank + b.spoken) + b.bonus;
    beams.sort((a, b) => b.score - a.score);
    if (beams.length > width) beams.length = width;
    let scale = 0;
    for (const b of beams) scale += b.blank + b.spoken;
    for (const b of beams) { b.blank /= scale; b.spoken /= scale; }
  }
  // Aggregate alternative final tokenizations and score the last word.
  const totals = new Map();
  for (const b of beams) {
    const text = format(b.text);
    const mass = (b.blank + b.spoken) * Math.exp(b.bonus + prior(b.word, words));
    totals.set(text, (totals.get(text) || 0) + mass);
  }
  // Use optional context only to break close calls among complete outputs.
  // Never synthesize a token from the hint field or reward repetitions.
  const hints = new Set((options.hints || '').normalize('NFD').replace(/\p{M}/gu, '')
    .toLowerCase().split(/[^a-z']+/).filter(w => w.length >= 3).slice(0, 8));
  let best = '', weight = 0;
  for (const [text, mass] of totals) {
    let score = mass;
    if (hints.size) {
      const matches = new Set(text.toLowerCase().split(' ').filter(w => hints.has(w)));
      score *= 1 + Math.min(2, matches.size);
    }
    if (score > weight) { best = text; weight = score; }
  }
  // The relative weight of candidates agreeing at each word position,
  // before hint bonuses. Only used for preview timing. These shares are
  // not calibrated probabilities of transcription accuracy.
  if (options.onAgreement && best) {
    const chosen = display(best).split(' ');
    const matching = chosen.map(() => 0);
    let total = 0;
    for (const [text, mass] of totals) {
      total += mass;
      const parts = display(text).split(' ');
      for (let i = 0; i < chosen.length; i++) {
        if (parts[i] === chosen[i]) matching[i] += mass;
      }
    }
    options.onAgreement(matching.map(mass => total ? mass / total : 0));
  }
  return display(best);
}

function display(text) {
  // Keep the display spelling consistent when the reader drops the
  // apostrophe. Apply this after scoring so it can't change the winner.
  return text.replace(/\b(im|ive)\b(?!')/gi, word => "I'" + word.slice(1).toLowerCase());
}
