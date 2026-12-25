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
// The page at this width, and the lower edge of its nth band, so that no line is sliced.
async function laid(width, scale, nth) {
  const page = await browser.newPage({ viewport: { width, height: 900 }, deviceScaleFactor: scale, reducedMotion: 'reduce' });
  await page.goto(server.origin);
  await page.waitForSelector('#rows li');
  await page.evaluate(() => document.fonts.ready);
  await page.waitForLoadState('networkidle');
  const bottom = await page.evaluate((n) => document.querySelectorAll('#rows .band')[n - 1].getBoundingClientRect().bottom + scrollY, nth);
  return { page, bottom };
}

try {
  const demo = await laid(1440, 8 / 3, 3);
  await demo.page.screenshot({ path: `${out}demo.png`, fullPage: true, clip: { x: 0, y: 0, width: 1440, height: Math.floor(demo.bottom) } });
  await demo.page.close();
  // 16:9 exactly, from the title down: find the width whose frame ends on the edge of the fourth band.
  let width = 1920;
  for (let i = 0; i < 8; i++) {
    const at = await laid(width, 1, 4);
    await at.page.close();
    const next = Math.round((at.bottom * 16) / 9);
    if (Math.abs(next - width) < 3) break;
    width = next;
  }
  const shot = await laid(width, 3840 / width, 4);
  await shot.page.screenshot({ path: `${out}portfolio.png`, fullPage: true, clip: { x: 0, y: 0, width, height: (width * 9) / 16 } });
  console.log('portfolio frame', width, 'px wide');
} finally {
  await browser.close();
  server.close();
}
