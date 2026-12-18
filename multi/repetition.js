// Compare words without their punctuation, but keep the decoder's spelling
// and the punctuation following the last copy when shortening a loop.
// The decoder can split a French elision across text tokens. Compare
// apostrophe variants alike, retaining offsets into the original caption.
const word = /(?:(?:[cdjlmnst]|qu)\s*['’]\s*)?[\p{L}\p{M}\p{N}]+(?:['’\-][\p{L}\p{M}\p{N}]+)*/giu;
export const words = text => Array.from(text.matchAll(word),
  m => ({key:m[0].normalize('NFC').toLowerCase().replace(/\s*['’]\s*/gu,"'"),
    start:m.index, end:m.index + m[0].length}));

export const captionKey = text => words(text).map(w => w.key).join(' ');

// Compare the changes in the reader's existing visual features at different
// time offsets. The face itself looks similar throughout a clip, even at rest.
// Only run this check when the decoder actually proposes a repetition.
export function motionRepeats(features, width) {
  const frames = features.length / width;
  const scores = new Map();
  let changes;
  function similarity(lag) {
    if (scores.has(lag)) return scores.get(lag);
    // Omit the visual model's two context frames at either edge. Average
    // adjacent frames to reduce artifacts from resampling a slower camera.
    if (!changes) {
      changes = new Float32Array(features.length);
      const trend = new Float64Array(width);
      for (let i=2*width; i<(frames-6)*width; i++) {
        changes[i] = features[i+3*width] + features[i+4*width] - features[i] - features[i+width];
        trend[i%width] += changes[i];
      }
      // Continuous drift in one direction isn't a repeated movement.
      for (let i=2*width; i<(frames-6)*width; i++) {
        changes[i] -= trend[i%width] / (frames-8);
      }
    }
    let dot = 0, aa = 0, bb = 0;
    for (let i=2*width; i<(frames-6-lag)*width; i++) {
      const a = changes[i], b = changes[i+lag*width];
      dot += a*b;
      aa += a*a;
      bb += b*b;
    }
    const score = dot / Math.max(1e-8, Math.sqrt(aa*bb));
    scores.set(lag,score);
    return score;
  }
  return copies => {
    // Allow some still footage around the repeated movement, with at least
    // nine frames per copy and six comparable changes at 25 frames/sec.
    const min = Math.max(9, Math.ceil(frames * 0.66 / copies));
    const max = Math.min(frames-14, Math.floor(frames / (copies-0.25)));
    for (let lag=min; lag<=max; lag++) if (similarity(lag) >= 0.55) return true;
    return false;
  };
}

// Return the end of the repeated run, excluding any different continuation.
// Streaming can stop mid-word. Only finals require complete copies.
function runEnd(tokens, start, size, partial) {
  const n = tokens.length;
  const second = start + size;
  let end = second;
  while (end<n && tokens[end].key === tokens[end-size].key) end++;
  if (partial && end===n-1 && tokens[end-size].key.startsWith(tokens[end].key)) end++;
  // Hide a short question restarting mid-token, but let a different
  // continuation through as soon as it diverges.
  const shortRestart = size<=4 && tokens[start].key.length >= (size>=3 ? 3 : 5);
  if (partial && end===n && (shortRestart || size===1 || end-second>=Math.max(2, size/2))) return n;
  return end - (end-second) % size;
}

// A long clip alone is not evidence that a complete phrase was said twice.
// Timing only helps with ambiguous prefixes and emphasis inside a sentence.
export function cleanLiveText(text, seconds, active = seconds, partial = false, repeats) {
  const tokens = words(text);
  const n = tokens.length;
  if (n < 2) return text;
  let result = '', offset = 0;
  for (let i=0; i<n-1; i++) {
    for (let size=1; i+size<n && size<=12; size++) {
      const stop = runEnd(tokens, i, size, partial);
      if (stop === i+size) continue;
      const copies = Math.ceil((stop-i)/size);
      let keep = i+size;
      if (size === 1) {
        const {key} = tokens[i];
        // Preserve natural doubles such as "oui oui" and "très très bien".
        // A trailing double can also be the start of a longer decoder loop.
        const trailingDouble = i>0 && stop===n && copies===2;
        if (copies===2 && key.length<5 && !trailingDouble) continue;
        // A dominant word may restart and loop after an intervening word.
        const restart = i>0 && stop===n && key.length>=5 &&
          tokens[0].key===key && copies+1 > n/2;
        if (restart) keep = i;
        // Don't count still padding at either end as time spent speaking.
        const perWord = Math.min(0.85, Math.max(0.24, key.length * 0.085));
        const isolated = i===0 && stop===n && key.length>=5;
        if (copies===2 && !isolated && !restart && !trailingDouble && active >= copies * perWord) continue;
      } else {
        if (tokens.slice(i,keep).every(w => w.key===tokens[i].key)) continue;
        // A shared opening may introduce a different clause. Don't hide
        // long partial matches unless there is too little time for both.
        if (size>4 && stop-i<2*size && seconds>=2*size*0.24) continue;
      }
      if (repeats?.(copies)) {
        i = stop-1;
        break;
      }
      // When most of a prediction is a word looping after other words,
      // shortening the loop leaves a misleading fragment. Let the reader
      // abstain instead of offering a different guess.
      if (size===1 && copies>=3 && copies<n && copies*2>=n) return '';
      result += text.slice(offset,tokens[keep-1].end);
      offset = tokens[stop-1].end;
      i = stop-1;
      break;
    }
  }
  return result + text.slice(offset);
}
