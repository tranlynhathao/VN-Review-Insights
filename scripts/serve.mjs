// A static server for web/ on a free local port, for the browser tests and measurements.
import { createReadStream, existsSync, statSync } from 'node:fs';
import { createServer } from 'node:http';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';

export const root = fileURLToPath(new URL('../web', import.meta.url));
const types = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.svg': 'image/svg+xml', '.woff2': 'font/woff2', '.wasm': 'application/wasm' };

export async function serve() {
  const server = createServer((request, response) => {
    const path = join(root, normalize(new URL(request.url, 'http://x').pathname).replace(/\/$/, '/index.html'));
    if (!path.startsWith(root) || !existsSync(path) || !statSync(path).isFile()) return response.writeHead(404).end();
    response.writeHead(200, { 'content-type': types[extname(path)] ?? 'application/octet-stream' });
    createReadStream(path).pipe(response);
  });
  await new Promise((done) => server.listen(0, '127.0.0.1', done));
  return { origin: `http://127.0.0.1:${server.address().port}`, close: () => server.close() };
}

// Run the page's own worker on some texts and return the spans it finds.
export function readInPage(page, texts) {
  return page.evaluate((input) => new Promise((done, fail) => {
    const worker = new Worker('lib/worker.js' + location.search, { type: 'module' });
    worker.onerror = (e) => fail(new Error(e.message));
    worker.onmessage = ({ data }) => {
      if (data.type === 'failed') fail(new Error(data.message));
      if (data.type === 'done') { worker.terminate(); done(data.results.map((r) => r.spans)); }
    };
    worker.postMessage({ job: 1, texts: input });
  }), texts);
}
