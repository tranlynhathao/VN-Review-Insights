import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { fromLines, readTable, column, summarize, summaryCsv } from '../web/lib/reviews.js';
import { odd, vocabulary } from '../web/lib/known.js';
import { decodeTags, splitWords, windows } from '../web/lib/tagger.js';

const read = (path) => JSON.parse(readFileSync(new URL(path, import.meta.url), 'utf8'));

test('a CSV export from a shop is read from its review column', () => {
  const csv = 'Mã,Sao,Nội dung đánh giá\r\n1,5,"Pin trâu, máy mượt ""lắm"" nha shop"\r\n2,1,"Giao hàng chậm quá, đợi cả tuần"\r\n';
  const table = readTable(csv, ',');
  assert.equal(table.columns[table.column], 'Nội dung đánh giá');
  assert.deepEqual(column(table, table.column), ['Pin trâu, máy mượt "lắm" nha shop', 'Giao hàng chậm quá, đợi cả tuần']);
  assert.deepEqual(fromLines('a\n\n  b  \r\n'), ['a', 'b']);
});

test('a review counts once however often it repeats a complaint', () => {
  const summary = summarize([
    { text: 'x', spans: [[0, 1, 'BATTERY', 'negative'], [2, 3, 'BATTERY', 'negative']] },
    { text: 'y', spans: [] },
  ]);
  assert.equal(summary.rows[0].negative.size, 1);
  assert.equal(summary.silent, 1);
  assert.match(summaryCsv(summary), /"Pin và sạc",0,1,0/);
});

test('lines with too many unknown words are left unjudged, reviews without accents are not', () => {
  const known = vocabulary(read('../web/data/words.json').words);
  for (const text of ['asdf qwer zxcv', 'Gà rán nguội ngắt, khoai tây ỉu', '12345 67890', '']) assert.equal(odd(text, known), true, text);
  for (const text of ['Pin tụt nhanh quá', 'PIN TRÂU', 'pin tut nhanh qua, moi mua 1 tuan ma that vong', 'áo đẹp']) assert.equal(odd(text, known), false, text);
  for (const text of read('../web/data/samples.json').reviews) assert.equal(odd(text, known), false, text);
  const summary = summarize([{ text: 'x', spans: [], odd: true }, { text: 'y', spans: [] }]);
  assert.equal(summary.silent, 1);
});

test('the tagger cuts text into the same words as Python', () => {
  for (const { text, words } of read('./words.json')) assert.deepEqual(splitWords(text), words, text);
});

test('long text is cut into windows and tags become spans', () => {
  const words = [[0, 1], [2, 3], [4, 5]];
  const config = { first: 1, last: 2, maxPieces: 6 };
  const parts = windows('a b c', words, () => [7, 8], config);
  assert.deepEqual(parts.map((w) => w.ids), [[1, 7, 8, 7, 8, 2], [1, 7, 8, 2]]);
  assert.deepEqual(parts.map((w) => w.words), [[0, 1], [2]]);
  const labels = ['O', 'B-PRICE#positive', 'I-PRICE#positive'];
  assert.deepEqual(decodeTags(words, [1, 2, 0], labels), [[0, 3, 'PRICE', 'positive']]);
  assert.deepEqual(decodeTags(words, [0, 2, 1], labels), [[2, 3, 'PRICE', 'positive'], [4, 5, 'PRICE', 'positive']]);
});

test('the saved sample results belong to the served model and to the sentences as written', () => {
  const found = read('../web/data/sample-results.json');
  const model = read('../web/data/engine.json').files.find((f) => f.path.endsWith('.onnx'));
  assert.equal(found.model_sha256, model.sha256, 'run scripts/precompute_samples.mjs');
  const hashes = read('../web/data/samples.json').reviews.map((text) => createHash('sha256').update(text).digest('hex'));
  assert.deepEqual(found.results.map((r) => r.sha256), hashes, 'run scripts/precompute_samples.mjs');
});
