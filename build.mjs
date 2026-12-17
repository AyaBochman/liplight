// Build only the static browser app. Never commit model files or camera data.
import { readFile, writeFile, mkdir, copyFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { gzipSync } from 'node:zlib';
import { basename, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { model, vocabulary } from './model-assets.js';

const root = fileURLToPath(new URL('.', import.meta.url));
const out = join(root, 'dist');
const chunkSize = 8 * 1024 * 1024;
const files = [
  'index.html', 'style.css', 'favicon.svg', 'app.js', 'engine.js', 'phrases.js',
  'vision.js', 'english-worker.js', 'transfer.js', 'decode.js', 'words.txt', 'NOTICE.txt',
];

async function load(asset) {
  const name = basename(asset.url);
  let bytes;
  if (process.env.LIPLIGHT_MODEL_DIR) {
    bytes = await readFile(join(process.env.LIPLIGHT_MODEL_DIR, name));
  } else {
    const response = await fetch(asset.url, {signal: AbortSignal.timeout(120000)});
    if (!response.ok) throw new Error(name + ' returned HTTP ' + response.status);
    bytes = Buffer.from(await response.arrayBuffer());
  }
  if (bytes.length !== asset.size || createHash('sha256').update(bytes).digest('hex') !== asset.sha256) {
    throw new Error('Invalid source bytes for ' + name);
  }
  return bytes;
}

async function pack(asset) {
  const bytes = await load(asset);
  const dir = 'reader/gzip-v1-' + asset.sha256.slice(0, 20);
  await mkdir(join(out,dir), {recursive: true});
  let total = 0;
  let count = 0;
  for (let i=0; i<bytes.length; i+=chunkSize) {
    const part = gzipSync(bytes.subarray(i, i + chunkSize), {level: 6});
    await writeFile(join(out, dir, count++ + '.bin'), part);
    total += part.length;
  }
  console.log(basename(asset.url), 'verified', bytes.length, 'bytes packed into', total, 'bytes in', count, 'parts');
  return {...asset, packed: {dir, chunkSize, total}};
}

await mkdir(out, {recursive:true});
await Promise.all(files.map(name => copyFile(join(root,name), join(out,name))));
const [weights, tokens] = await Promise.all([pack(model), pack(vocabulary)]);
await writeFile(join(out,'model-assets.js'),
  'export const model = ' + JSON.stringify(weights) + ';\n' +
  'export const vocabulary = ' + JSON.stringify(tokens) + ';\n');
