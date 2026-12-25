// Writes the list the page downloads and checks: every file with its size and SHA-256, large ones cut into parts
// (GitHub refuses files over 100 MB).
//
//   node scripts/pack_model.mjs tagger <export dir> [--folder models/tagger] [--out data/engine.json]
//        [--weights model.int8.onnx] [--part-mb 45] [--scores '<json>']
import { createHash } from 'node:crypto';
import { closeSync, mkdirSync, openSync, readFileSync, readSync, statSync, writeFileSync, writeSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

export const PART_BYTES = 45 * 1024 * 1024;
const WEB = fileURLToPath(new URL('../web/', import.meta.url));

const hash = (bytes) => createHash('sha256').update(bytes).digest('hex');

// The entry for web/<path>, whose bytes are in `source`; parts are written next to <path> when it is too large.
export function pack(source, path, { web = WEB, partBytes = PART_BYTES } = {}) {
  const bytes = statSync(source).size;
  const target = join(web, path);
  mkdirSync(join(target, '..'), { recursive: true });
  const whole = createHash('sha256');
  const parts = [];
  const input = openSync(source, 'r');
  const buffer = Buffer.alloc(Math.min(partBytes, bytes));
  for (let at = 0, n = 0; at < bytes; n++) {
    const length = readSync(input, buffer, 0, Math.min(partBytes, bytes - at), at);
    const chunk = buffer.subarray(0, length);
    whole.update(chunk);
    const name = bytes > partBytes ? `${path}.part${String(n).padStart(2, '0')}` : path;
    if (resolve(source) !== resolve(join(web, name))) {
      const output = openSync(join(web, name), 'w');
      writeSync(output, chunk);
      closeSync(output);
    }
    parts.push({ path: name, bytes: length, sha256: hash(chunk) });
    at += length;
  }
  closeSync(input);
  return { path, bytes, sha256: whole.digest('hex'), parts };
}

export function manifest(source, { folder = 'models/tagger', weights = 'model.int8.onnx', web = WEB, partBytes = PART_BYTES, scores } = {}) {
  const options = { web, partBytes };
  const files = [
    ...['tagger.json', 'tokenizer.json', 'tokenizer_config.json'].map((name) => pack(join(source, name), `${folder}/${name}`, options)),
    pack(join(source, weights), `${folder}/model.int8.onnx`, options),
    // The runtime is part of what a visitor downloads, so it is counted, checked and retried like the model.
    pack(join(web, 'vendor/ort-wasm-simd-threaded.wasm'), 'vendor/ort-wasm-simd-threaded.wasm', options),
  ];
  return { engine: 'tagger', folder: `${folder}/`, ...(scores && { test_pair_micro_f1: scores }), files };
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? '').href) {
  const args = process.argv.slice(2);
  const option = (name) => {
    const i = args.indexOf(`--${name}`);
    return i < 0 ? undefined : args.splice(i, 2)[1];
  };
  const [out, folder, weights, mb, scores] = ['out', 'folder', 'weights', 'part-mb', 'scores'].map(option);
  const [kind, source] = args;
  if (kind !== 'tagger' || !source) throw new Error('use: pack_model.mjs tagger <export dir>');
  const result = manifest(source, { folder, weights, partBytes: mb ? Number(mb) * 1024 * 1024 : undefined, scores: scores && JSON.parse(scores) });
  writeFileSync(join(WEB, out ?? 'data/engine.json'), `${JSON.stringify(result, null, 1)}\n`);
  for (const f of result.files) console.log(f.path, f.bytes, `${f.parts.length} part(s)`, f.sha256.slice(0, 12));
}
