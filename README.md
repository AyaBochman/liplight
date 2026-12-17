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
3. Silently mouth “Can you open the window?” Pause for a second to finish the line. The draft may change before it appears in **Transcript**.

**First visit** · English loads automatically in the background (about 220 MB). Your browser saves the model when space allows. If loading fails, check your connection and select **Try again**.

> **Lip reading is experimental.** Different words can look identical on the lips. Check important captions before sharing them.

## Controls

| Goal | Control |
| --- | --- |
| Change the subtitle font or size | **Aa** |
| Keep captions in a separate window | **Float subtitles** beside **Aa** |
| Finish a line without waiting | **Finish phrase** or <kbd>⌘</kbd> + <kbd>Return</kbd> |
| Catch smaller lip movements | Increase **Motion sensitivity** under **English** |
| Get final captions sooner | Turn off **Double-check finished phrases** under **English** |
| Copy or clear the transcript | Use the copy or trash icon in **Transcript** |

## Teach your own phrases

**English** reads short sentences without training. **My phrases** recognizes only the phrases you teach it, in any language.

With the camera on, choose **English → My phrases**. Type a short phrase, select **Add example**, mouth it and pause. Give each phrase three to five examples. Choose phrases with distinct mouth movements, then try one without pressing **Add example**.

## Privacy

- Liplight never requests microphone access. Video and captions stay on your device. The browser fetches code and models from jsDelivr, Google and Hugging Face.
- The transcript holds up to 240 lines in memory. Copy it before closing the tab to keep it.
- **My phrases** saves labels and movement measurements in your browser. Select **Erase saved phrases** to remove them.

## Development

<details>
<summary>Run locally, test or deploy</summary>

Serve the repository root with Python 3. No build step or API key is required.

```sh
python3 -m http.server 8080 --bind 127.0.0.1
```

Open [localhost](http://127.0.0.1:8080/) in Chrome. Run `node test.mjs` with Node.js 24 to check reader startup, phrase detection, matching, storage and decoding without a camera.

For Vercel, use the **Other** preset and the repository root. [vercel.json](./vercel.json) configures camera permissions and enables multithreaded WebAssembly in supported browsers.

</details>

<details>
<summary>How recognition works</summary>

[MediaPipe](https://github.com/google-ai-edge/mediapipe) tracks facial landmarks. Liplight aligns the mouth images and samples them 25 times per second. [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) runs the English model in a worker. The decoder compares possible word sequences using an [English word list](./NOTICE.txt). By default, a second pass checks a mirrored view of each finished phrase.

**My phrases** uses dynamic time warping to compare lip movements with saved examples. It can reject unclear matches.

</details>

## Model credits

The [English model by eschmechel](https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx) is a quantized version of [Auto-AVSR by Ma et al.](https://github.com/mpc001/auto_avsr). The model weights are for **research and non-commercial use only**.
