<h1 align="center">
  <img src="./favicon.svg" width="56" height="56" alt=""><br>
  Liplight
</h1>

<p align="center">
  Mouth a sentence and see live red subtitles.<br>
  Liplight reads your lips in the browser using only your camera.
</p>

<p align="center">
  <strong><a href="https://liplight.vercel.app/">Open Liplight ↗</a></strong>
</p>

## Try your first caption

1. Open Liplight in desktop Chrome. Select **Start camera** and allow video access.
2. Face the camera in even light. Keep your lips visible and wait for **Ready**.
3. Silently mouth “Can you open the window?” Pause to finish the line. Only finished captions appear in **Transcript**.

**Caption timing** defaults to **While speaking**. The first words can appear as you mouth them, then change as Liplight sees more of the phrase. Under **English**, choose **After a pause** for whole phrases or **Finished lines only** to wait for the second check.

**First visit** · English loads automatically. The compressed model is about 165 MB, plus the browser runtime and face tracker. Your browser saves the reader when space allows. If loading fails, check your connection and select **Try again**.

> **Lip reading is experimental.** Different words can look identical on the lips. Check important captions before sharing them.

## Controls

| Goal | Control |
| --- | --- |
| Change the subtitle font or size | **Aa** |
| Keep captions in a separate window | **Float subtitles** beside **Aa** |
| See words as you speak | **English → Caption timing → While speaking** |
| Finish a line without waiting | **Finish phrase** or <kbd>⌘</kbd> + <kbd>Return</kbd> |
| Catch smaller lip movements | Increase **Motion sensitivity** under **English** |
| Help with names and places | Add up to eight **Word hints** under **English**. Use individual words with at least three letters. |
| Use a faster single pass | Turn off **Double-check finished phrases** under **English**. This may reduce accuracy. |
| Copy or clear the transcript | Use the copy or trash icon in **Transcript** |

## Teach your own phrases

**English** reads short sentences without training. **My phrases** recognizes only the phrases you teach it, in any language.

With the camera on, choose **English → My phrases**. Type a short phrase, select **Add example**, mouth it and pause. Give each phrase three to five examples. Choose phrases with distinct mouth movements, then try one without pressing **Add example**.

## Privacy

- Liplight never requests microphone access. Video and captions stay on your device. The browser loads the English reader from this site, with Hugging Face as a backup. Google and jsDelivr provide the tracker and runtime.
- The transcript holds up to 240 lines in memory. Copy it before closing the tab to keep it.
- Word hints stay in this tab until you clear them or reload. The browser remembers your preview preference when storage is available.
- **My phrases** saves labels and movement measurements in your browser. Select **Erase saved phrases** to remove them.

## Development

<details>
<summary>Run locally, test or deploy</summary>

Serve the repository root with Python 3. No build step or API key is required.

```sh
python3 -m http.server 8080 --bind 127.0.0.1
```

Open [localhost](http://127.0.0.1:8080/) in Chrome. Run `node test.mjs` with Node.js 24 to check reader startup, phrase detection, matching, storage and decoding without a camera.

The development server uses the original model from Hugging Face. Run `node build.mjs` to build the production site in `dist/`. The build verifies the pinned files before compressing them into independent chunks. The browser checks the restored bytes against the same SHA-256 hashes before use. To build offline, set `LIPLIGHT_MODEL_DIR` to the directory containing the original ONNX and token files.

Vercel uses the **Other** preset and [vercel.json](./vercel.json) to build the site, cache the versioned chunks, configure camera permissions and enable multithreaded WebAssembly.

</details>

<details>
<summary>How recognition works</summary>

[MediaPipe](https://github.com/google-ai-edge/mediapipe) tracks facial landmarks. Liplight aligns the mouth images and samples them 25 times per second. [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) runs the English model in a worker. The decoder compares possible word sequences using an [English word list](./NOTICE.txt). By default, a second pass checks a mirrored view of each finished phrase.

In **While speaking** mode, a first word can appear as soon as the leading candidates strongly agree on it. Otherwise Liplight compares successive readings before showing more words. On slower devices it can preview just the opening of a phrase. Both final checks still use the full phrase.

Optional word hints favor close matches among the reader’s candidates and cannot add words the reader never proposed.

**My phrases** uses dynamic time warping to compare lip movements with saved examples. It can reject unclear matches.

</details>

## Model credits

The [English model by eschmechel](https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx) is a quantized version of [Auto-AVSR by Ma et al.](https://github.com/mpc001/auto_avsr). The model weights are for **research and non-commercial use only**.
