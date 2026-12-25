// The exported tagger in the browser against Python: scripts/try_in_browser.py first, then node tests/tagger.mjs.
// Float weights read alike; 8-bit weights run on other kernels in WebAssembly, so agreement is reported, not assumed.
import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { chromium } from 'playwright';
import { root, serve } from '../scripts/serve.mjs';

const server = await serve();
const { origin } = server;
const browser = await chromium.launch();

try {
  const expected = JSON.parse(readFileSync(join(root, 'models/dev/expected.json'), 'utf8'));
  const page = await browser.newPage();
  const problems = [];
  const outside = [];
  page.on('pageerror', (e) => problems.push(e.message));
  page.on('console', (m) => m.type() === 'error' && problems.push(m.text()));
  page.context().on('request', (r) => !r.url().startsWith(origin) && !r.url().startsWith('blob:') && outside.push(r.url()));
  // The second part of the model fails every try once: the retry button must fetch it, and not the parts already held.
  const list = JSON.parse(readFileSync(join(root, 'models/dev/engine.json'), 'utf8'));
  const parts = list.files.find((f) => f.path.endsWith('.onnx')).parts.map((p) => p.path);
  assert.ok(parts.length > 1, 'the model is cut into parts');
  const fetched = [];
  let online = false;
  await page.context().route('**/*.part*', (route) => {
    const path = new URL(route.request().url()).pathname.slice(1);
    fetched.push(path);
    return !online && path === parts[1] ? route.abort('internetdisconnected') : route.continue();
  });
  const percents = [];
  await page.goto(`${origin}/?engine=dev`);
  await page.fill('#paste', expected[0].text);
  await page.click('#run');
  await page.waitForSelector('#retry:visible', { timeout: 300000 });
  assert.deepEqual(fetched, [parts[0], parts[1], parts[1], parts[1]]);
  percents.push(await page.textContent('#model-text'));
  fetched.length = 0;
  online = true;
  await page.click('#retry');
  await page.waitForFunction(() => /\(\d+%\)|100%/.test(document.querySelector('#model-text').textContent), null, { timeout: 300000 });
  percents.push(await page.textContent('#model-text'));
  await page.waitForFunction(() => document.querySelector('#results-title').textContent.startsWith('1 '), null, { timeout: 300000 });
  assert.deepEqual(fetched, parts.slice(1), 'only the missing parts are fetched again');
  percents.push(await page.textContent('#model-text'));
  console.log(percents.join('\n'));
  problems.length = 0; // the aborted requests above are meant to be reported by the browser
  const out = await page.evaluate((texts) => new Promise((done, fail) => {
    const worker = new Worker('lib/worker.js?engine=dev', { type: 'module' });
    const started = performance.now();
    worker.onerror = (e) => fail(new Error(e.message));
    worker.onmessage = ({ data }) => {
      if (data.type === 'failed') fail(new Error(data.message));
      if (data.type === 'model') worker.postMessage({ job: 1, texts });
      if (data.type === 'done') done({ results: data.results, seconds: (performance.now() - started) / 1000 });
    };
  }), expected.map((e) => e.text));
  writeFileSync(join(root, 'models/dev/browser.json'), JSON.stringify(out.results));
  const key = (rows) => new Set(rows.flatMap((r, i) => r.spans.map((s) => `${i} ${s.join(' ')}`)));
  const [web, python] = [key(out.results), key(expected)];
  const both = [...web].filter((s) => python.has(s)).length;
  const agreement = (2 * both) / (web.size + python.size);
  console.log(`spans: browser ${web.size}, Python ${python.size}, in both ${both}, agreement ${agreement.toFixed(3)}; ` +
    `${out.seconds.toFixed(1)} s with loading`);
  assert.ok(python.size, 'the comparison is not between empty lists');
  assert.ok(agreement > 0.5, 'the browser reads something else altogether');
  assert.deepEqual(outside, [], 'nothing is requested from another host');
  assert.deepEqual(problems, []);
  console.log('tagger in browser: ok');
} finally {
  await browser.close();
  server.close();
}
