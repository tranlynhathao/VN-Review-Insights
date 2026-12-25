// Time to open the model and reviews read per second, in Chromium, with the files served from this machine.
//
//   node scripts/measure_speed.mjs <reviews.jsonl>...   # one {"text": ...} per line; 100 are taken from each
import { readFileSync } from 'node:fs';
import { chromium } from 'playwright';
import { serve } from './serve.mjs';

const texts = process.argv.slice(2).flatMap((path) =>
  readFileSync(path, 'utf8').split('\n').filter(Boolean).slice(0, 100).map((line) => JSON.parse(line).text));
const server = await serve();
const browser = await chromium.launch();
try {
  const page = await browser.newPage();
  await page.goto(server.origin);
  const out = await page.evaluate((input) => new Promise((done, fail) => {
    const started = performance.now();
    let opened;
    let last = started;
    let gap = 0;
    const tick = (now) => { gap = Math.max(gap, now - last); last = now; requestAnimationFrame(tick); };
    requestAnimationFrame(tick);
    const worker = new Worker('lib/worker.js', { type: 'module' });
    worker.onerror = (e) => fail(new Error(e.message));
    worker.onmessage = ({ data }) => {
      if (data.type === 'failed') fail(new Error(data.message));
      if (data.type === 'model') { opened = performance.now(); worker.postMessage({ job: 1, texts: input }); }
      if (data.type === 'done') done({ open: (opened - started) / 1000, read: (performance.now() - opened) / 1000, gap });
    };
  }), texts);
  console.log(JSON.stringify({ reviews: texts.length, open_seconds: +out.open.toFixed(1), read_seconds: +out.read.toFixed(1),
    reviews_per_second: +(texts.length / out.read).toFixed(1), longest_frame_gap_ms: Math.round(out.gap) }));
} finally {
  await browser.close();
  server.close();
}
