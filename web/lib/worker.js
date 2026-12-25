// Runs the model off the main thread so thousands of reviews do not freeze the page.
// data/engine.json lists the files of the tagger to download and check.
// ?engine=dev reads models/dev/engine.json instead, for trying an export before it ships.
import { download } from './download.js';

const root = new URL('../', import.meta.url);

// Verified parts are kept across reloads, so a broken download goes on where it stopped. Without the Cache API
// (or with a full disk) the model is simply downloaded again.
async function partStore() {
  const cache = await globalThis.caches?.open('model-parts').catch(() => null);
  if (!cache) return null;
  return {
    get: async (key) => {
      const hit = await cache.match(key).catch(() => null);
      return hit ? new Uint8Array(await hit.arrayBuffer()) : null;
    },
    put: (key, bytes) => cache.put(key, new Response(bytes)).catch(() => {}),
    // Parts of an earlier model are no longer listed: drop them.
    async keep(wanted) {
      for (const request of await cache.keys()) if (!wanted.has(request.url)) await cache.delete(request);
    },
  };
}

async function load() {
  const dev = new URL(location.href).searchParams.get('engine') === 'dev';
  const response = await fetch(new URL(dev ? 'models/dev/engine.json' : 'data/engine.json', root), { cache: 'no-cache' });
  if (!response.ok) throw new Error(`không tải được mô hình (mã ${response.status})`);
  const choice = await response.json();
  let last = -1;
  const store = await partStore();
  const files = await download(choice.files, root, {
    store,
    onProgress: (done, total) => {
      const percent = Math.floor((100 * done) / total);
      if (percent !== last) postMessage({ type: 'loading', done, total, percent });
      last = percent;
    },
  });
  await store?.keep(new Set(choice.files.flatMap((f) => f.parts.map((p) => `${new URL(p.path, root).href}?sha256=${p.sha256}`)))).catch(() => {});
  const size = choice.files.reduce((sum, file) => sum + file.bytes, 0);
  const json = (path) => JSON.parse(new TextDecoder().decode(files.get(path)));
  const [ort, { Tokenizer }, { taggerEngine }] = await Promise.all([
    import('../vendor/ort.wasm.min.mjs'), import('../vendor/tokenizers.min.mjs'), import('./tagger.js'),
  ]);
  ort.env.wasm.wasmPaths = new URL('vendor/', root).href;
  ort.env.wasm.wasmBinary = files.get('vendor/ort-wasm-simd-threaded.wasm');
  ort.env.wasm.numThreads = 1;
  const [config, tokenizerJson, tokenizerConfig] = ['tagger.json', 'tokenizer.json', 'tokenizer_config.json']
    .map((name) => json(choice.folder + name));
  const session = await ort.InferenceSession.create(files.get(`${choice.folder}model.int8.onnx`));
  postMessage({ type: 'model', size });
  return taggerEngine({ ort, session, tokenizer: new Tokenizer(tokenizerJson, tokenizerConfig), config });
}

const ready = load();
ready.catch((error) => postMessage({ type: 'failed', message: error.message }));

const STEP = 40; // reviews between two progress messages
let latest = 0;
let queue = Promise.resolve(); // the runtime takes one run at a time

async function read(job, texts) {
  const engine = await ready.catch(() => null);
  if (!engine) return;
  const results = [];
  try {
    for (let i = 0; i < texts.length && job === latest; i += STEP) {
      postMessage({ type: 'progress', job, done: i, total: texts.length });
      const part = texts.slice(i, i + STEP);
      const spans = await engine.analyzeMany(part);
      part.forEach((text, k) => results.push({ text, spans: spans[k] }));
    }
  } catch (error) {
    postMessage({ type: 'failed', message: error.message });
    return;
  }
  if (job === latest) postMessage({ type: 'done', job, results });
}

// An empty list only drops whatever was being read.
onmessage = ({ data: { job, texts } }) => {
  latest = job;
  if (texts.length) queue = queue.then(() => read(job, texts));
};
