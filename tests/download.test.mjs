import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { pack, PART_BYTES } from '../scripts/pack_model.mjs';
import { download, sha256 } from '../web/lib/download.js';

const web = mkdtempSync(join(tmpdir(), 'pack-'));
const source = join(web, 'source.bin');
const content = Uint8Array.from({ length: 2500 }, (_, i) => (i * 7 + (i >> 8)) % 256);
writeFileSync(source, content);
const file = pack(source, 'models/x.bin', { web, partBytes: 1000 });
const root = 'https://example.test/';
const quiet = () => Promise.resolve();

// Serves the parts from disk; `spoil(url, bytes)` may replace a response.
function server(spoil = (url, bytes) => bytes) {
  const seen = [];
  const fetcher = async (url) => {
    seen.push(url);
    return new Response(spoil(url, readFileSync(join(web, new URL(url).pathname.slice(1)))));
  };
  return { seen, fetcher };
}

function memory() {
  const kept = new Map();
  return { get: (key) => kept.get(key), put: (key, bytes) => kept.set(key, bytes), kept };
}

test('a large file is cut into parts and put together again', async () => {
  assert.deepEqual(file.parts.map((p) => p.bytes), [1000, 1000, 500]);
  assert.equal(file.sha256, await sha256(content));
  const steps = [];
  const got = await download([file], root, { ...server(), onProgress: (done, total) => steps.push([done, total]) });
  assert.deepEqual(got.get('models/x.bin'), content);
  assert.deepEqual(steps.at(-1), [2500, 2500]);
});

test('an altered part, a cut part and a wrong whole-file hash are refused', async () => {
  const altered = server((url, bytes) => (url.endsWith('part01') ? bytes.map((b, i) => (i ? b : b ^ 1)) : bytes));
  await assert.rejects(download([file], root, { ...altered, wait: quiet }), /mã kiểm tra/);
  const cut = server((url, bytes) => bytes.subarray(0, bytes.length - 1));
  await assert.rejects(download([file], root, { ...cut, wait: quiet }), /cắt giữa chừng/);
  await assert.rejects(download([{ ...file, sha256: '0'.repeat(64) }], root, server()), /SHA-256/);
});

test('after the network drops, only the missing parts are fetched', async () => {
  const store = memory();
  const broken = server((url, bytes) => {
    if (url.endsWith('part01')) throw new TypeError('network lost');
    return bytes;
  });
  await assert.rejects(download([file], root, { ...broken, store, wait: quiet }), /network lost/);
  assert.equal(store.kept.size, 1);
  const back = server();
  const got = await download([file], root, { ...back, store });
  assert.deepEqual(got.get('models/x.bin'), content);
  assert.deepEqual(back.seen.map((u) => u.slice(-6)), ['part01', 'part02']);
});

test('the committed list matches the files the page serves', async () => {
  const list = JSON.parse(readFileSync(new URL('../web/data/engine.json', import.meta.url), 'utf8'));
  for (const f of list.files) {
    for (const part of f.parts) {
      const path = new URL(`../web/${part.path}`, import.meta.url);
      assert.ok(statSync(path).size <= PART_BYTES, `${part.path} is over 45 MB`);
      assert.equal(await sha256(readFileSync(path)), part.sha256, `${part.path}: run scripts/pack_model.mjs`);
    }
  }
});
