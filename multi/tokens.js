// All 50,257 text tokens match MultiVSR's checkpoints/multilingual/vocab.json.
// Only the MIT-licensed Whisper byte vocabulary is used, no audio model.
const VOCAB = new URL('./tokens.txt', import.meta.url)
const INTEGRITY = 'sha256-s0s2DbtJPngeR5eUWG1mFwBnDWVWQAHyMCSXHR8voSY='

// MultiVSR's training prefix is start, language, transcribe, no timestamps.
export const PREFIX = Object.freeze({
  ru: Object.freeze([50258, 50263, 50359, 50363]),
  fr: Object.freeze([50258, 50265, 50359, 50363]),
})
export const EOS = 50257

export async function loadDecoder(url = VOCAB) {
  const response = await fetch(url, { integrity: INTEGRITY, cache: 'force-cache' })
  if (!response.ok) throw new Error(`Could not load caption vocabulary (HTTP ${response.status})`)
  const pieces = []
  for (const line of (await response.text()).trim().split('\n')) {
    const [base64, id] = line.split(' ')
    // Whisper maps ID 50256 to the empty byte string, stored as a single '='.
    pieces[Number(id)] = base64 === '=' ? '' : atob(base64)
  }
  if (pieces.length !== EOS) throw new Error('Invalid MultiVSR vocabulary')

  // Decode the entire hypothesis each time. UTF-8 characters can span tokens.
  return function decode(ids) {
    let bytes = ''
    for (const raw of ids) {
      const id = Number(raw)
      if (id === EOS) break
      if (id >= 0 && id < EOS) bytes += pieces[id]
    }
    // Hide an unfinished final character during a live partial update.
    return new TextDecoder().decode(Uint8Array.from(bytes, c => c.charCodeAt(0)), { stream: true }).trim()
  }
}
