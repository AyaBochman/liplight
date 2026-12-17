# Liplight

Liplight turns visible lip movements into live red subtitles. It uses a browser camera without a microphone. The English reader is experimental and licensed for research and non-commercial use only.

## Using the app

1. Open the site in desktop Chrome. English loads automatically in the background. The first visit transfers about 220 MB. Liplight verifies and reuses the saved model on later visits. A different browser, cleared site data or limited storage may require another transfer. If loading fails, check your connection and select **Try again**.
2. Select **Start camera** and allow video. Face the lens in even light. Keep one face in view and aim for 25 to 30 fps. Wait for **Ready** before mouthing your first sentence.
3. Mouth a sentence naturally and pause for a second. A draft can change before it appears in the transcript. Use **Finish phrase** or ⌘ Return for an early endpoint.
4. Adjust the font and size with **Aa**. The picture-in-picture control opens floating captions. Some browsers use a separate window instead.
5. For a small personal vocabulary, switch **English** to **My phrases**. Enter a short label, press **Add example**, mouth it and pause. Repeat three to five times per phrase. Choose phrases with different visible movements.

## How recognition works

MediaPipe Face Landmarker locates the eyes, nose and lips. The app aligns 88 × 88 grayscale mouth crops to the Auto-AVSR reference face, samples at 25 Hz and detects phrase boundaries from lip movement. ONNX Runtime Web runs the visual encoder and CTC output layer in a worker. Prefix beam search combines alternative token paths and gives a small preference to common English words. The default second pass combines probabilities from the original and horizontally flipped mouth crops. Turn off **Double-check finished phrases** in the English menu to reduce latency. Drafts use one pass.

The separate personal mode matches normalized mouth movements with dynamic time warping. It can only return taught phrases. Unknown or ambiguous movements can be rejected.

## Privacy and limitations

Camera frames, motion features and transcripts are processed on the device. The page downloads code and model assets from jsDelivr, Google and Hugging Face. These services receive ordinary asset requests. There is no transcription backend. The page keeps up to 240 lines in memory until cleared or closed. The Copy button uses the system clipboard. Only explicitly taught examples, their labels, presentation preferences and model setup data persist in browser storage. Clear the examples with **Erase saved phrases**. Clearing site data removes the cached model and preferences.

The reader can substitute words, miss phrases or caption unrelated mouth movements. Speaking silently can look different from speaking aloud. Do not rely on its guesses for important decisions. Performance varies with head position, frame rate, lighting, language and speaker.

## Development

Serve these files at the root of a static HTTPS site or on localhost. No build step or secrets are needed. For a local preview run `python3 -m http.server 8080 --bind 127.0.0.1` and open http://127.0.0.1:8080/. On Vercel choose Other with the repository root as the project directory. The supplied headers allow multi-threaded WASM where available.

Run `node test.mjs` with Node 24 for synthetic segmentation, matching, persistence and decoder checks. The browser needs camera permission for a live test. Test with short phrases and compare the completed lines to what was mouthed.

## Third-party components

- [Quantized Auto-AVSR English weights and terms](https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx) by eschmechel, derived from [Ma et al., Auto-AVSR, ICASSP 2023](https://github.com/mpc001/auto_avsr). Model weights download separately and retain research and non-commercial restrictions.
- [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) and [MediaPipe](https://github.com/google-ai-edge/mediapipe) load from pinned CDN paths.
- [English word list attribution](NOTICE.txt) covers the ranking derived from Google Books Ngrams.
