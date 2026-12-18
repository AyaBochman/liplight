import {cleanLiveText, words} from './repetition.js';

// Scores are natural log probabilities per token, including end of text.
// These are rejection heuristics, not calibrated probabilities of correctness.
const CLOSE = 0.02;
// Keep plausible readings until we can compare them. A single difficult
// token has much more influence on the average for a one-word reply.
const MIN_MEAN = -1.05;
const SHORT_MEAN = -0.90;
const PHRASE_MEAN = -0.60;
const SHORT_SECONDS = 1.25;

// Never turn a disagreement about negation into an affirmative fragment.
// When a negative marker is present, require agreement on the entire phrase.
const negative = /^(?:не|ни|нет|нельзя|никогда|никто|ничего|никак|нигде|без|non|ne|pas|jamais|rien|aucun|aucune|personne|plus|ni|sans|n['’].+)$/u;

export function reading(finished, {seconds, active, repeats}) {
  const best = finished[0];
  if (!best || !(best.mean >= MIN_MEAN)) return null;
  const options = [];
  for (const candidate of finished) {
    if (best.rank - candidate.rank > CLOSE) break;
    const text = cleanLiveText(candidate.text, seconds, active, false, repeats);
    const tokens = words(text);
    if (!tokens.length) return null;
    options.push({text, tokens, key:tokens.map(t=>t.key).join(' '), mean:candidate.mean,
      weakStart:candidate.opening < Math.log(0.12)});
  }
  return options;
}

// On very short clips the decoder can predict the same fluent continuation
// at both endpoints. Estimate the effort of the *whole* prediction using
// vowel groups. This is only a guard against extensions, not an alignment.
function vowelGroups({key}) {
  const vowels = key.match(/[аеёиоуыэюя]/gu) ??
    key.replace(/es?$/u,'').match(/[aàâäeéèêëiîïoôöuùûüyœ]+/gu);
  return Math.max(1, vowels?.length ?? 0);
}
const substantial = t => t.key.length >= 4 && vowelGroups(t) >= 2;
// In French a clitic and its verb can occupy one written word. A pair
// containing that much text still carries useful information after a pause.
const elidedPair = tokens => tokens.length === 2 &&
  tokens.some(t=>/^(?:[cdjlmnst]|qu)'\p{L}{3}/u.test(t.key) && substantial(t));

function shortReply(brief, active, turns) {
  const {tokens,text} = brief;
  if (tokens.length < 3 || active > SHORT_SECONDS || (turns > 3 && active >= 0.8)) return null;
  const groups = tokens.reduce((sum,t)=>sum+vowelGroups(t),0);
  if (groups < 4 || (active * 4 >= groups && turns >= 3)) return null;
  // Only shorten an already agreed reading, at a complete multisyllable
  // word. Don't emit a dangling article or one side of a negation.
  const end = tokens.slice(0,2).findIndex(substantial);
  if (end < 0 || tokens.every(t=>t.key===tokens[0].key)) return null;
  if (end === 1 && (turns < 2 || active < 0.5)) return '';
  return text.slice(0,tokens[end].end)+' …';
}

// A disputed ending can leave only a dangling connector after the
// opening word. Mark the gap at the last supported content word.
function prefixLength(tokens, active) {
  const n = tokens.length;
  if (active > SHORT_SECONDS || n < 2 ||
      !/^(?:à|a|au|aux|du|de|des|sur|dans|pour|в|к|с|из|на|для)$/u.test(tokens[n-1].key)) return n;
  return n === 2 && !substantial(tokens[0]) ? 0 : n - 1;
}

// A weak opening needs another matching pair of words, or the whole word for
// a one-word caption. Only remove disputed words, never add new ones.
export function confirmStart(text, check) {
  if (!check) return '';
  const tokens = words(text);
  if (tokens.length === 1) return check.every(o=>o.key===tokens[0].key) ? text : '';
  if (tokens.some(t=>negative.test(t.key)) || check.some(o=>o.key.split(' ').some(k=>negative.test(k)))) {
    const key = tokens.map(t=>t.key).join(' ');
    return check.every(o=>o.key===key) ? text : '';
  }
  const pair = i => tokens.slice(i,i+2).map(t=>t.key).join(' ');
  if (check.every(o=>(o.key+' ').startsWith(pair(0)+' '))) {
    // A changed final word can be a different name. The third reading
    // confirms the opening only, so don't attach the first guess to it.
    const opening = tokens.map(t=>t.key).join(' ')+' ';
    if (tokens.length === 3 && !check.every(o=>(o.key+' ').startsWith(opening))) {
      return text.slice(0,tokens[1].end)+' …';
    }
    return text;
  }
  for (let i=1; i<=Math.min(4,tokens.length-3, tokens.length/2); i++) {
    if (check.every(o=>(' '+o.key+' ').includes(' '+pair(i)+' '))) {
      return '… '+text.slice(tokens[i].start);
    }
  }
  return '';
}

// Match whole words across two slightly different clip boundaries and any
// close competitors. Never splice together guesses or promote a runner-up.
export function consensus(full, shorter, active, turns) {
  if (!full || !shorter) return '';
  const [a] = full, [b] = shorter;
  const options = [...full, ...shorter];
  // Only an actual completed reading can stand alone as a caption. If one
  // pass extends the other, the extra words have no second confirmation.
  const brief = a.tokens.length <= b.tokens.length ? a : b;
  const mean = (a.mean + b.mean) / 2;
  const exact = options.every(o=>o.key===brief.key);
  // At low frame rates the tracker can miss a reversal. Only allow
  // extra leeway when the entire phrase agrees across both boundaries.
  const motionLimit = turns === 1 ? 1 : exact ? Math.ceil(turns * 1.5) : turns + 1;
  const budget = Math.min(Math.ceil(active * 4), motionLimit);
  const negated = options.some(o=>o.tokens.some(t=>negative.test(t.key)));
  if (!exact && negated) return '';
  if (exact || options.every(o=>(o.key+' ').startsWith(brief.key+' '))) {
    const reply = shortReply(brief, active, turns);
    if (reply !== null) {
      return !negated && mean >= PHRASE_MEAN && !a.weakStart && !b.weakStart ? reply : '';
    }
    // A one-word answer can also end before an unconfirmed continuation.
    // Require a substantial, complete word and a short speaking interval.
    if (!exact && brief.tokens.length === 1 &&
        (active > SHORT_SECONDS || !substantial(brief.tokens[0]))) return '';
    const threshold = brief.tokens.length <= 2 ? SHORT_MEAN : PHRASE_MEAN;
    if (mean < threshold) return '';
    const n = exact ? brief.tokens.length : prefixLength(brief.tokens,active);
    if (!n || n > budget) return '';
    return n === brief.tokens.length ? brief.text : brief.text.slice(0,brief.tokens[n-1].end)+' …';
  }
  if (turns < 2) return '';

  // A disagreement may surround a stable phrase. Show one contiguous span,
  // with explicit gaps. Compare first, then test the shared words against
  // motion. A speculative continuation shouldn't disqualify a short reply.
  const min = Math.max(2, Math.ceil(Math.max(a.tokens.length,b.tokens.length)/3));
  const keys = options.map(o=>' '+o.key+' ');
  for (let size=brief.tokens.length; size>=min; size--) {
    for (let start=0; start+size<=a.tokens.length; start++) {
      const slice = a.tokens.slice(start,start+size);
      const key = ' '+slice.map(t=>t.key).join(' ')+' ';
      if (!keys.every(k=>k.includes(key))) continue;
      const first = keys.every(k=>k.startsWith(key)), last = keys.every(k=>k.endsWith(key));
      const short = size === 2 && first && (active <= SHORT_SECONDS || elidedPair(slice));
      if (mean < (short ? SHORT_MEAN : PHRASE_MEAN)) return '';
      if (size === 2 && !short && !last) continue;
      const n = first && !last ? prefixLength(slice,active) : size;
      if (!n || n > budget) return '';
      const text = a.text.slice(slice[0].start,slice[n-1].end);
      return (first ? '' : '… ') + text + (last ? '' : ' …');
    }
  }
  return '';
}

// A three-word reply with a difficult ending can fall below the sentence
// threshold even when the words match. Check it from a different start
// before accepting it. Never use this retry to resolve competing guesses.
export function canRecheck(full, shorter, active, turns) {
  if (!full || !shorter || active < 1 || turns < 3) return false;
  const [a] = full, [b] = shorter;
  const mean = (a.mean+b.mean)/2;
  return a.tokens.length === 3 && mean < PHRASE_MEAN && mean >= SHORT_MEAN &&
    shortReply(a,active,turns) === null && [...full,...shorter].every(o=>o.key===a.key);
}
