// The pictures of the page, from the page itself with its sample reviews:
//
//   node scripts/screenshots.mjs     # docs/img/demo.png (3840 wide) and docs/img/portfolio.png (3840 x 2160)
import { mkdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';
import { serve } from './serve.mjs';

const out = fileURLToPath(new URL('../docs/img/', import.meta.url));
mkdirSync(out, { recursive: true });
const server = await serve();
const browser = await chromium.launch();
// The page at this width, and where to cut it: from `from` down to the lower edge of the nth band, so no line is sliced.
async function laid(width, scale, from, nth) {
  const page = await browser.newPage({ viewport: { width, height: 900 }, deviceScaleFactor: scale, reducedMotion: 'reduce' });
  await page.goto(server.origin);
  await page.waitForSelector('#rows li');
  await page.evaluate(() => document.fonts.ready);
  await page.waitForLoadState('networkidle');
  const edges = await page.evaluate(([start, n]) => ({
    top: start ? document.querySelector(start).getBoundingClientRect().top + scrollY - 20 : 0,
    bottom: document.querySelectorAll('#rows .band')[n - 1].getBoundingClientRect().bottom + scrollY,
  }), [from, nth]);
  return { page, ...edges };
}

try {
  const demo = await laid(1440, 8 / 3, null, 3);
  await demo.page.screenshot({ path: `${out}demo.png`, fullPage: true, clip: { x: 0, y: 0, width: 1440, height: Math.floor(demo.bottom) } });
  await demo.page.close();
  // 16:9 exactly: find the width whose frame ends on the edge of the sixth band.
  let width = 1440;
  for (let i = 0; i < 6; i++) {
    const at = await laid(width, 1, '#results', 6);
    await at.page.close();
    const next = Math.round(((at.bottom - at.top) * 16) / 9);
    if (next === width) break;
    width = next;
  }
  const shot = await laid(width, 3840 / width, '#results', 6);
  await shot.page.screenshot({ path: `${out}portfolio.png`, fullPage: true, clip: { x: 0, y: shot.top, width, height: (width * 9) / 16 } });
  console.log('portfolio frame', width, 'px wide');
} finally {
  await browser.close();
  server.close();
}
