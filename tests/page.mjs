// Browser check: node tests/page.mjs [screenshot-dir]
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { chromium } from 'playwright';
import { readInPage, root, serve } from '../scripts/serve.mjs';

const shots = process.argv[2];
const json = (path) => JSON.parse(readFileSync(join(root, path), 'utf8'));
const bytes = json('data/engine.json').files.reduce((n, f) => n + f.bytes, 0);
const size = `${new Intl.NumberFormat('vi-VN', { maximumFractionDigits: 1 }).format(bytes / 1e6)} MB`;
const heavy = (url) => url.includes('/models/') || url.endsWith('.wasm');
const server = await serve();
const { origin } = server;
const browser = await chromium.launch();

try {
  for (const [name, viewport] of [['desktop', { width: 1440, height: 900 }], ['phone', { width: 390, height: 844 }]]) {
    const page = await browser.newPage({ viewport });
    const problems = [];
    const outside = [];
    const asked = [];
    page.on('request', (r) => asked.push(r.url()));
    page.on('pageerror', (e) => problems.push(e.message));
    page.on('console', (m) => m.type() === 'error' && problems.push(m.text()));
    page.on('request', (r) => !r.url().startsWith(origin) && !r.url().startsWith('blob:') && outside.push(r.url()));

    await page.goto(origin);
    await page.waitForSelector('#rows li');
    assert.ok((await page.textContent('#model-notice')).includes(`cần tải mô hình ${size} một lần`), 'the size is named before anything is fetched');
    assert.match(await page.textContent('#source'), /tính sẵn bằng chính mô hình này/);
    await page.click('#sample');
    await page.click('#run');
    await page.waitForLoadState('networkidle');
    assert.deepEqual(asked.filter(heavy), [], 'the sample reviews are shown without the model');
    for (const where of ['#model-notice', 'footer']) assert.match(await page.textContent(where), /phi thương mại, phục vụ nghiên cứu/i);
    assert.match(await page.textContent('#results-title'), /^16 đánh giá/);
    assert.ok(await page.locator('.side .clause').count() > 10, 'the bands are filled with the words of the reviews');
    await page.waitForFunction(() => !document.querySelector('#flight'));
    const uneven = await page.evaluate(() => [...document.querySelectorAll('.band')].filter((band) => {
      const parts = [...band.children].map((p) => ({ n: Number(p.querySelector('.count').textContent), w: p.offsetWidth }));
      const all = parts.reduce((n, p) => n + p.n, 0);
      return parts.some((p) => Math.abs(p.w - Math.max(47, (band.offsetWidth * p.n) / all)) > 14);
    }).length);
    assert.equal(uneven, 0, 'each part is as wide as its share');
    const spilled = await page.evaluate(() => [...document.querySelectorAll('.words')].filter((w) => !w.hidden && (w.firstElementChild.scrollWidth > w.clientWidth + 1 || w.firstElementChild.scrollHeight > w.clientHeight + 1)).length);
    assert.equal(spilled, 0, 'no word runs over the edge of its part');
    if (shots) await page.screenshot({ path: join(shots, `${name}.png`), fullPage: true });

    const part = page.locator('.side.negative').first();
    const expected = (await part.locator('.count').textContent()).trim();
    await part.locator('.count').click();
    assert.equal(String(await page.locator('#quotes li').count()), expected, 'the number opens that many reviews');
    assert.equal(await part.getAttribute('aria-expanded'), 'true');
    if (shots) await page.screenshot({ path: join(shots, `${name}-open.png`), fullPage: true });
    const clause = part.locator('.clause').last();
    const said = await clause.textContent();
    await clause.click();
    assert.equal((await page.locator('#quotes li').first().locator('mark').first().textContent()).trim(), said, 'the clause that was clicked comes first');
    await page.click('#close');
    assert.equal(await page.isVisible('#evidence'), false);

    const long = 'Giao hàng chậm quá, shop không trả lời, máy thì đẹp, màn hình sáng rõ, pin dùng cả ngày, giá cũng rẻ';
    await page.fill('#paste', `Pin trâu lắm\n${long} <img src=x onerror=alert(1)>\nasdf qwer <img src=x onerror=alert(1)>`);
    await page.click('#run');
    await page.waitForFunction(() => document.querySelector('#results-title').textContent.startsWith('3 '), null, { timeout: 600000 });
    assert.ok(asked.some(heavy), 'own text is read with the model');
    assert.ok((await page.textContent('#model-text')).includes(`Đã tải mô hình (${size}, 100%)`));
    assert.doesNotMatch(await page.textContent('#source'), /tính sẵn/);
    assert.match(await page.textContent('#odd-title'), /^1 dòng không chấm/, 'nonsense is left unjudged and shown');
    await page.click('#odd-title');
    assert.match(await page.locator('#odd-lines li').textContent(), /^asdf qwer/);
    for (const p of await page.locator('.side').all()) await p.locator('.count').click();
    assert.equal(await page.locator('#results img').count(), 0, 'review text is never parsed as HTML');

    if (name === 'desktop') {
      // A long file: the count goes up while it is read, and the page keeps drawing.
      await page.evaluate(() => {
        window.gap = 0;
        window.said = new Set();
        let last = performance.now();
        const tick = (now) => { window.gap = Math.max(window.gap, now - last); last = now; requestAnimationFrame(tick); };
        requestAnimationFrame(tick);
        new MutationObserver(() => window.said.add(document.querySelector('#status').textContent))
          .observe(document.querySelector('#status'), { childList: true });
      });
      const rows = Array.from({ length: 1500 }, (_, i) => `${i},"${i % 2 ? 'Pin yếu quá' : 'Máy đẹp, giá rẻ'}"`);
      await page.setInputFiles('#file', { name: 'shop.csv', mimeType: 'text/csv', buffer: Buffer.from(['id,đánh giá của khách', ...rows].join('\n')) });
      await page.waitForFunction(() => window.said.has('Đang đọc 40 / 1.500…'), null, { timeout: 600000 });
      await page.evaluate(() => { window.gap = 0; });
      await page.waitForFunction(() => window.said.has('Đang đọc 800 / 1.500…'), null, { timeout: 600000 });
      assert.ok(await page.evaluate(() => window.gap) < 1000, 'the page stays responsive while a file is read');
      await page.waitForFunction(() => document.querySelector('#results-title').textContent.startsWith('1.500 '), null, { timeout: 600000 });
      await page.locator('.side.negative .count').first().click();
      assert.equal(await page.locator('#quotes li').count(), 30);
      if (shots) await page.screenshot({ path: join(shots, `${name}-1500.png`) });
    }

    const download = page.waitForEvent('download');
    await page.click('#export');
    assert.equal((await download).suggestedFilename(), 'khen-che-theo-khia-canh.csv');

    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
    assert.ok(overflow <= 0, `${name} scrolls sideways by ${overflow}px`);
    assert.deepEqual(outside, [], 'nothing is requested from another host');
    assert.deepEqual(problems, []);
    console.log(`${name}: ok`);
    await page.close();
  }

  // The network drops while the model loads: the page says so, and the button finishes the job.
  const context = await browser.newContext({ viewport: { width: 390, height: 844 } });
  const page = await context.newPage();
  let online = false;
  await context.route('**/model.int8.onnx.part01', (route) => (online ? route.continue() : route.abort('internetdisconnected')));
  await page.goto(origin);
  await page.waitForSelector('#rows li');
  await page.fill('#paste', 'Pin trâu lắm');
  await page.click('#run');
  await page.waitForSelector('#retry:visible', { timeout: 600000 });
  assert.match(await page.textContent('#model-text'), /Chưa tải được mô hình/);
  if (shots) await page.screenshot({ path: join(shots, 'offline.png') });
  online = true;
  await page.click('#retry');
  await page.waitForFunction(() => document.querySelector('#results-title').textContent.startsWith('1 '), null, { timeout: 600000 });
  assert.equal(await page.isVisible('#retry'), false);
  console.log('network lost and back: ok');
  await context.close();

  const again = await browser.newPage();
  await again.goto(origin);
  const stored = json('data/sample-results.json').results.map((r) => r.spans);
  assert.deepEqual(await readInPage(again, json('data/samples.json').reviews), stored, 'run scripts/precompute_samples.mjs');
  console.log('saved sample results equal a new reading: ok');
} finally {
  await browser.close();
  server.close();
}
