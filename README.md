<p align="center">
  <a href="https://liplight.vercel.app/">
    <img src="./liplight.webp" width="100%" alt="Liplight. Speak in silence.">
  </a>
</p>

<p align="center">
  <strong>Live subtitles for silent speech.</strong><br>
  Mouth a sentence to your camera. Liplight reads your lips in the browser and shows the words in red.
</p>

<p align="center">
  <strong><a href="https://liplight.vercel.app/">Try Liplight ↗</a></strong> &nbsp; · &nbsp;
  <a href="#privacy">Privacy</a> &nbsp; · &nbsp;
  <a href="#run-locally">Run locally</a>
</p>

## Try your first caption

1. Open [Liplight](https://liplight.vercel.app/) in desktop Chrome. Select **Start camera** and allow video access.
2. Face the lens in even light. When you see **Ready**, silently mouth “Can you open the window?”
3. Watch the **Draft** change as you speak. Pause for a second to send the finished line to **Transcript**.

The English reader loads automatically. The first visit transfers about 165 MB for the compressed model, plus the runtime and face tracker. Your browser caches the reader when space allows.

> Lip reading is experimental. Words like *pat*, *bat* and *mat* can look alike. Even a finished caption can be wrong.

## Make it yours

| To | Use |
| --- | --- |
| Change the red subtitle font or size | **Aa** |
| Keep captions in a separate window | **Float subtitles** beside **Aa** |
| Finish a line manually | **Finish phrase** or <kbd>⌘</kbd> + <kbd>Return</kbd> |
| Pick up smaller lip movements | **English → Motion sensitivity** |
| Get final captions sooner | Turn off **Double-check finished phrases** under **English**. This can reduce accuracy. |

**English** reads short sentences without training. For phrases you use often, choose **English → My phrases**. Type a phrase, select **Add example**, mouth it and pause. Repeat three to five times per phrase. This mode matches only the phrases you teach it, in any language.

## Privacy

- Liplight requests camera access only. It never requests microphone access or sends video or captions to a server.
- The transcript holds up to 240 lines in memory. Use **Copy transcript** before closing the tab if you want to keep it.
- **My phrases** stores labels and lip movement measurements in your browser. **Erase saved phrases** removes them.
- The site serves the English model, with Hugging Face as a fallback. The browser also fetches the face tracker and runtime from Google and jsDelivr.

## Run locally

From the repository root, start a local server with Python 3.

```sh
python3 -m http.server 8080 --bind 127.0.0.1
```

Open [localhost:8080](http://127.0.0.1:8080/) in Chrome. The development server loads the original model from Hugging Face. You don't need an API key or a package install.

<details>
<summary>Test and build with Node.js 24</summary>

```sh
node test.mjs
node build.mjs
```

The tests cover phrase detection, matching, decoding, storage and model loading without using a camera. The build downloads and verifies the pinned model and vocabulary, then writes a static site to `dist/`. For an offline build, point `LIPLIGHT_MODEL_DIR` at a directory containing `lipread_ctc.int8.onnx` and `tokens.json`.

Vercel uses [vercel.json](./vercel.json) to build the site, cache the compressed chunks and set browser permissions. The browser verifies the restored model against its [pinned SHA-256 hash](./model-assets.js).

</details>

<details>
<summary>How the reader works</summary>

[MediaPipe](https://github.com/google-ai-edge/mediapipe) tracks the face. Liplight aligns the mouth images and samples them at 25 frames per second. A worker runs the visual speech model with [ONNX Runtime Web](https://github.com/microsoft/onnxruntime). The [decoder](./decode.js) compares candidate word sequences. By default, the reader checks a mirrored view of the full phrase before adding it to the transcript.

[My phrases](./phrases.js) compares the timing and shape of lip movements with saved examples using dynamic time warping.

</details>

## Credits and usage

The English reader uses [eschmechel’s quantized ONNX model](https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx), based on [Auto-AVSR by Ma et al.](https://github.com/mpc001/auto_avsr). The pretrained weights are for **research and non-commercial use only**.

The English word list is adapted from [david47k’s word lists](https://github.com/david47k/top-english-wordlists) under CC BY 3.0. See [NOTICE.txt](./NOTICE.txt) for the source and changes.
