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
  for (const [name, viewport] of [['desktop', { width: 1440, height: 900 }], ['wide', { width: 2560, height: 1355 }], ['phone', { width: 390, height: 844 }]]) {
    const page = await browser.newPage({ viewport });
    const problems = [];
    const outside = [];
    const asked = [];
    page.on('request', (r) => asked.push(r.url()));
    page.on('pageerror', (e) => problems.push(e.message));
    page.on('console', (m) => m.type() === 'error' && problems.push(m.text()));
    page.on('request', (r) => !r.url().startsWith(origin) && !r.url().startsWith('blob:') && outside.push(r.url()));

    await page.goto(`${origin}/?fbclid=shared`); // as a link opened from a social network
    await page.waitForSelector('#rows tr');
    assert.ok((await page.textContent('#model-notice')).includes(`cần tải mô hình ${size} một lần`), 'the size is named before anything is fetched');
    assert.match(await page.textContent('#model-notice'), /phi thương mại, phục vụ nghiên cứu/i);
    await page.click('#sample');
    await page.waitForLoadState('networkidle');
    assert.deepEqual(asked.filter(heavy), [], 'the sample reviews are shown without the model');
    assert.equal(await page.textContent('#total'), '16 đánh giá');
    assert.equal(await page.locator('#quotes li').count(), 16);

    // A tool, not a poster: small type, and on a desktop the whole overview without scrolling the page.
    const look = await page.evaluate(() => {
      const shown = [...document.querySelectorAll('body *')].filter((e) => e.offsetParent && !e.children.length && e.textContent.trim());
      return {
        sizes: [...new Set(shown.map((e) => parseFloat(getComputedStyle(e).fontSize)))],
        hidden: [...document.querySelectorAll('#rows tr')].filter((r) => r.getBoundingClientRect().bottom > document.querySelector('.foot').getBoundingClientRect().top).length,
        scrolls: document.documentElement.scrollHeight - innerHeight,
      };
    });
    assert.ok(Math.max(...look.sizes) <= 20 && look.sizes.length <= 5, `type sizes ${look.sizes}`);
    if (name !== 'phone') assert.deepEqual([look.hidden, look.scrolls], [0, 0], 'every aspect is seen without scrolling');
    if (shots) await page.screenshot({ path: join(shots, `${name}.png`), fullPage: name === 'phone' });

    // Bars are to scale, and a number opens exactly that many reviews.
    const uneven = await page.evaluate(() => {
      const bars = [...document.querySelectorAll('.fill')].map((f) => ({ n: Number(f.parentElement.querySelector('.count').textContent), w: f.offsetWidth }));
      const unit = Math.max(...bars.map((b) => b.w / b.n));
      return bars.filter((b) => Math.abs(b.w - b.n * unit) > 2 + b.n).length;
    });
    assert.equal(uneven, 0, 'each bar is as long as its number');
    for (const part of await page.locator('#rows .side button').all()) {
      const expected = Number(await part.locator('.count').textContent());
      await part.click();
      assert.equal(await page.locator('#quotes li').count(), expected, 'the number opens that many reviews');
      assert.ok(await page.locator('#quotes mark:not(.other)').count() >= expected);
    }
    await page.click('#clear');
    await page.locator('#filters button').first().click();
    assert.equal(await page.locator('#quotes li').count(), 16);
    await page.fill('#search', 'MÀN HINH');
    assert.equal(await page.locator('#quotes li').count(), 2, 'search ignores case and accents');
    await page.fill('#search', 'xe đạp');
    assert.match(await page.textContent('#empty-text'), /Không có đánh giá nào chứa “xe đạp”/);
    await page.click('#reset');
    assert.equal(await page.locator('#quotes li').count(), 16);
    await page.selectOption('#sort', 'positive');
    assert.equal(await page.locator('#rows th').first().textContent(), 'Nhận xét chung');

    // Writing: an empty box is answered beside the box, Escape gives the old text back.
    await page.click('#compose');
    const before = await page.inputValue('#paste');
    await page.fill('#paste', '');
    await page.click('#run');
    assert.match(await page.textContent('#compose-error'), /Chưa có đánh giá nào/);
    await page.press('#paste', 'Escape');
    assert.equal(await page.isVisible('#composer'), false);
    await page.click('#compose');
    assert.equal(await page.inputValue('#paste'), before);
    await page.click('#cancel');
    await page.click('#about-open');
    assert.match(await page.textContent('#about'), /81,9.*73,4.*83,5.*75,1/s);
    await page.keyboard.press('Escape');

    const long = 'Giao hàng chậm quá, shop không trả lời, máy thì đẹp, màn hình sáng rõ, pin dùng cả ngày, giá cũng rẻ';
    await page.click('#compose');
    await page.fill('#paste', `Pin trâu lắm\n${long} <img src=x onerror=alert(1)>\nasdf qwer <img src=x onerror=alert(1)>`);
    await page.click('#run');
    await page.waitForFunction(() => document.querySelector('#total').textContent.startsWith('3 '), null, { timeout: 600000 });
    assert.ok(asked.some(heavy), 'own text is read with the model');
    assert.ok((await page.textContent('#model-text')).includes(`Đã tải mô hình (${size}, 100%)`));
    await page.locator('#filters .odd').click();
    assert.equal(await page.locator('#quotes li').count(), 1, 'nonsense is left unjudged and shown');
    assert.match(await page.locator('#quotes li').textContent(), /asdf qwer.*Không chấm/);
    assert.equal(await page.isVisible('#odd-hint'), true);
    await page.locator('#filters button').first().click();
    assert.equal(await page.locator('main img').count(), 0, 'review text is never parsed as HTML');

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
      await page.waitForFunction(() => document.querySelector('#total').textContent.startsWith('1.500 '), null, { timeout: 600000 });
      assert.equal(await page.isVisible('#column-wrap'), true);
      await page.locator('#rows .side.negative button').first().click();
      assert.equal(await page.locator('#quotes li').count(), 60);
      await page.evaluate(() => { document.querySelector('#list').scrollTop = 1e6; });
      await page.waitForFunction(() => document.querySelectorAll('#quotes li').length >= 120);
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
  await page.waitForSelector('#rows tr');
  await page.click('#compose');
  await page.fill('#paste', 'Pin trâu lắm');
  await page.click('#run');
  await page.waitForSelector('#retry:visible', { timeout: 600000 });
  assert.match(await page.textContent('#model-text'), /Chưa tải được mô hình/);
  if (shots) await page.screenshot({ path: join(shots, 'offline.png') });
  online = true;
  await page.click('#retry');
  await page.waitForFunction(() => document.querySelector('#total').textContent.startsWith('1 '), null, { timeout: 600000 });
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
