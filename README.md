<p align="center">
  <a href="https://liplight.vercel.app/">
    <img src="./liplight.webp" width="100%" alt="Liplight. Speak in silence.">
  </a>
</p>

<p align="center">
  <strong>Live subtitles for silent speech.</strong><br>
  Read lips from a webcam or a video in English, Russian or French. Everything runs in your browser.
</p>

<p align="center">
  <strong><a href="https://liplight.vercel.app/">Try Liplight ↗</a></strong> &nbsp; · &nbsp;
  <a href="#privacy">Privacy</a> &nbsp; · &nbsp;
  <a href="#run-locally">Run locally</a>
</p>

## Try your first caption

1. Open [Liplight](https://liplight.vercel.app/) in desktop Chrome. Select **Start camera** and allow video access.
2. Face the lens in even light. When you see **Ready**, silently mouth “Can you open the window?”
3. Pause for a second between phrases. English shows a **Draft** as you speak. Russian and French check the phrase after you pause. Finished lines appear in **Transcript**.

The English reader loads automatically. The first visit transfers about 165 MB for the compressed model, plus the runtime and face tracker. Your browser caches the reader when space allows.

> Lip reading is experimental. Words like *pat*, *bat* and *mat* can look alike. Even a finished caption can be wrong.

## Read a video

Try [six examples](https://liplight.vercel.app/examples/) in the Video tab. Pick a language and select **Read lips** to compare the on-device prediction with the reference transcript. These clips were used during development and do not measure accuracy on new speakers.

Select **Video** and choose the spoken language. Short clips with a single, well-lit face work best.

- **Public X post** · Paste a post link and press Enter. Liplight reads the first available video automatically. A link ending in `/video/2` selects the second attachment. Private posts, live streams and posts without an accessible MP4 won't work.
- **Local file or direct link** · Choose a file or open an HTTPS video link, then select **Read lips**. The host must allow browser access without sign-in or redirects.
- **YouTube** · The embedded player doesn't expose the frames Liplight needs. Use a local copy you have permission to use.

Select a transcript line to replay that moment with captions.

## Languages

The language button chooses what the speaker is mouthing. Captions appear in that same language.

| Language | Reader | First load |
| --- | --- | --- |
| English | Auto-AVSR | About 165 MB compressed |
| Русский and Français | MultiVSR, experimental | About 1.2 GB shared between both languages |

The larger reader loads only when selected. The browser remembers the language and caches verified model blocks when space allows. Russian and French may take several seconds to show a caption. An ellipsis (…) marks a gap where the reader was unsure. It can also skip an entire phrase. Recorded clips can take longer to read than to play.

## Make it yours

| To | Use |
| --- | --- |
| Change the red subtitle font or size | **Aa** |
| Keep captions in a separate window | **Float subtitles** beside **Aa** |
| Finish a line manually | **Finish phrase** or <kbd>⌘</kbd> + <kbd>Return</kbd> |
| Pick up smaller lip movements | **English → Motion sensitivity** |
| Get final captions sooner | Turn off **Double-check English phrases** under **English**. This can reduce accuracy. |

**English** reads short sentences without training. For phrases you use often, choose **English → My phrases**. Type a phrase, select **Add example**, mouth it and pause. Repeat three to five times per phrase. This mode matches only the phrases you teach it, in any language.

## Privacy

- Liplight requests camera access only. It never requests microphone access or sends video or captions to a server.
- Local files stay on the device. Direct links contact the video host. Submitting an X link sends the numeric post ID to [React Tweet](https://react-tweet.vercel.app/api-reference), which may log the request. Liplight fetches the video directly from X. The lookup can be unavailable or rate-limited.
- Liplight requests videos and post details without cookies, a referrer or HTTP caching. It does not save the URL, video or transcript. Closing a video clears its transcript.
- The camera transcript holds up to 240 lines in memory. Use **Copy transcript** before closing the tab if you want to keep it.
- **My phrases** stores labels and lip movement measurements in your browser. **Erase saved phrases** removes them.
- The site serves the English model, with Hugging Face as a fallback. Russian and French weights come from Hugging Face. The browser also fetches the face tracker and runtime from Google and jsDelivr.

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
node video-test.mjs
node multi/load-test.mjs
node build.mjs
```

The tests cover phrase detection, matching, decoding, storage and model loading without using a camera. The build downloads and verifies the pinned English model and vocabulary, then writes a static site to `dist/`. For an offline build, point `LIPLIGHT_MODEL_DIR` at a directory containing `lipread_ctc.int8.onnx` and `tokens.json`.

Vercel uses [vercel.json](./vercel.json) to build the site, cache the compressed chunks and set browser permissions. The browser verifies the restored model against its [pinned SHA-256 hash](./model-assets.js).

</details>

<details>
<summary>How the reader works</summary>

[MediaPipe](https://github.com/google-ai-edge/mediapipe) tracks the face. Liplight aligns the mouth images and samples them at 25 frames per second. A worker runs the visual speech model with [ONNX Runtime Web](https://github.com/microsoft/onnxruntime). For English, the [decoder](./decode.js) compares candidate word sequences. By default, the reader checks a mirrored view of the full phrase before adding it to the transcript.

Russian and French share a [visual encoder and text decoder](./multi/reader.js). Liplight checks [which words agree](./multi/consensus.js) when it shifts the end of a clip slightly. For short replies, it also compares the length of the prediction with how long and how often the lips moved. This can trim an invented ending, but it can also cut off words spoken quickly. Both readings can still make the same mistake.

[My phrases](./phrases.js) compares the timing and shape of lip movements with saved examples using dynamic time warping.

</details>

## Credits and usage

The English reader uses [eschmechel’s quantized ONNX model](https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx), based on [Auto-AVSR by Ma et al.](https://github.com/mpc001/auto_avsr). The pretrained weights are for **research and non-commercial use only**.

Russian and French use [MultiVSR by Prajwal, Hegde and Zisserman](https://github.com/Sindhu-Hegde/multivsr). The repository includes weight-free graphs and a [script to regenerate them](./tools/export_multivsr.py). The browser reads verified numeric tensor ranges from the [pinned runtime checkpoints](https://huggingface.co/dkmdkdkdk/dauys-multivsr-runtime/tree/a48cc78ce8089ddd6b948c39eae4100dc6ac6bba). Check upstream terms before reusing the weights.

The English word list is adapted from [david47k’s word lists](https://github.com/david47k/top-english-wordlists) under CC BY 3.0. See [NOTICE.txt](./NOTICE.txt) for the source and changes.
