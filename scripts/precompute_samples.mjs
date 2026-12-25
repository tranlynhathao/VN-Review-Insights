// Reads the sample reviews with the page's own model in Chromium and saves what it finds,
// so the page can show them without downloading the model. Run after changing the model or a sample:
//
//   node scripts/precompute_samples.mjs
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { chromium } from 'playwright';
import { readInPage, root, serve } from './serve.mjs';

const json = (path) => JSON.parse(readFileSync(join(root, path), 'utf8'));
const { reviews } = json('data/samples.json');
const model = json('data/engine.json').files.find((f) => f.path.endsWith('.onnx'));
const server = await serve();
const browser = await chromium.launch();
try {
  const page = await browser.newPage();
  await page.goto(server.origin);
  const spans = await readInPage(page, reviews);
  const out = {
    model_sha256: model.sha256,
    command: 'node scripts/precompute_samples.mjs',
    results: reviews.map((text, i) => ({ sha256: createHash('sha256').update(text).digest('hex'), spans: spans[i] })),
  };
  writeFileSync(join(root, 'data/sample-results.json'), `${JSON.stringify(out)}\n`);
  console.log(reviews.length, 'sample reviews,', spans.flat().length, 'spans, model', model.sha256.slice(0, 12));
} finally {
  await browser.close();
  server.close();
}
