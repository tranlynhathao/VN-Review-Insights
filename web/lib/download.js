// Fetches model files that may be cut into parts, checks every byte count and SHA-256, and keeps verified parts so an
// interrupted download goes on where it stopped. `files` comes from data/engine.json (scripts/pack_model.mjs).

export async function sha256(bytes) {
  const digest = await crypto.subtle.digest('SHA-256', bytes);
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, '0')).join('');
}

// One part from the network, counted as it arrives. A short, long or altered part is an error.
async function fetchPart(url, part, fetcher, onBytes) {
  const response = await fetcher(url);
  if (!response.ok) throw new Error(`mã ${response.status}`);
  const bytes = new Uint8Array(part.bytes);
  let at = 0;
  const reader = response.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (at + value.length > part.bytes) throw new Error('tệp dài hơn dự kiến');
    bytes.set(value, at);
    at += value.length;
    onBytes(at);
  }
  if (at !== part.bytes) throw new Error('tệp bị cắt giữa chừng');
  if ((await sha256(bytes)) !== part.sha256) throw new Error('tệp sai mã kiểm tra');
  return bytes;
}

// store: { get(key), put(key, bytes) } of verified parts, or null. Returns a Map from file path to its bytes.
export async function download(files, root, { fetcher = fetch, store = null, onProgress = () => {}, tries = 3,
  wait = (ms) => new Promise((done) => setTimeout(done, ms)) } = {}) {
  const total = files.reduce((sum, file) => sum + file.bytes, 0);
  let finished = 0;
  const out = new Map();
  for (const file of files) {
    const whole = new Uint8Array(file.bytes);
    let at = 0;
    for (const part of file.parts) {
      const url = new URL(part.path, root).href;
      const key = `${url}?sha256=${part.sha256}`;
      let bytes = await store?.get(key);
      if (bytes && (bytes.length !== part.bytes || (await sha256(bytes)) !== part.sha256)) bytes = null;
      for (let attempt = 1; !bytes; attempt++) {
        try {
          bytes = await fetchPart(url, part, fetcher, (got) => onProgress(finished + got, total));
          await store?.put(key, bytes);
        } catch (error) {
          if (attempt >= tries) throw new Error(`không tải được ${file.path}: ${error.message}`);
          await wait(500 * 2 ** (attempt - 1));
        }
      }
      whole.set(bytes, at);
      at += bytes.length;
      finished += bytes.length;
      onProgress(finished, total);
    }
    if (at !== file.bytes || (await sha256(whole)) !== file.sha256) throw new Error(`${file.path}: ghép lại sai mã SHA-256`);
    out.set(file.path, whole);
  }
  return out;
}
