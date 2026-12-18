// MultiVSR, video only. Model requests never contain frames or text.
import {loadSessions} from './load.js';
import {loadDecoder} from './tokens.js';
import {MultiReader} from './reader.js';

const base = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.30.0/dist/';
const report = (progress,step) => self.postMessage({type:'progress', progress, step});

async function load() {
  report(0,'Opening the Russian and French reader…');
  const [ort,text] = await Promise.all([import(base+'ort.wasm.min.mjs'), loadDecoder()]);
  ort.env.wasm.wasmPaths = base;
  ort.env.wasm.proxy = false;
  ort.env.wasm.numThreads = self.crossOriginIsolated
    ? Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2)-1)) : 1;
  const sessions = await loadSessions(ort, report);
  const model = new MultiReader(ort, sessions, text);
  report(.96,'Checking the reader on this device…');
  const blank = new Uint8Array(2*96*96*3);
  const feats = await model.features(blank, 0, false);
  const {cross} = await sessions.encode.run({feats});
  feats.dispose();
  await model.generate(cross, 'fr', 1, 1);
  cross.dispose();
  return model;
}

let reader;
self.onmessage = async ({data}) => {
  const {id} = data;
  try {
    if (data.type === 'load') {
      reader = await load();
      self.postMessage({type:'ready'});
    } else if (data.type === 'reset') {
      if (reader) reader.prefix = null;
    } else if (data.type === 'infer') {
      let reason;
      const text = await reader.infer({...data, onMiss:code=>{ reason = code; }});
      self.postMessage({type:'result', id, text, reason});
    }
  } catch (error) {
    console.warn('MultiVSR failed', error);
    self.postMessage({type:'error', id, error:id == null ?
      'Couldn’t load Russian and French. Check your connection, close other tabs and retry in desktop Chrome.' :
      'Couldn’t read this phrase. Try a shorter clip.'});
  }
};
