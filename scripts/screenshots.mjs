// The pictures of the page, from the page itself with its sample reviews:
//
//   node scripts/screenshots.mjs     # docs/img/demo.png (3840 x 2400) and docs/img/portfolio.png (3840 x 2160)
import { mkdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';
import { serve } from './serve.mjs';

const out = fileURLToPath(new URL('../docs/img/', import.meta.url));
mkdirSync(out, { recursive: true });
const server = await serve();
const browser = await chromium.launch();

async function shot(name, width, height) {
  const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: 3840 / width, reducedMotion: 'reduce' });
  await page.goto(server.origin);
  await page.waitForSelector('#rows tr');
  await page.evaluate(() => document.fonts.ready);
  await page.waitForLoadState('networkidle');
  await page.screenshot({ path: `${out}${name}.png` });
  await page.close();
}

try {
  await Promise.all([shot('demo', 1440, 900), shot('portfolio', 1440, 810)]);
} finally {
  await browser.close();
  server.close();
}
