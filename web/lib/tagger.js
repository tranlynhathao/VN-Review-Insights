// Neural engine: an exported word tagger run with ONNX Runtime. Ported from absa/words.py and absa/neural.py.
// The caller supplies the runtime session and the tokenizer, so the same code runs in Node tests.

const WORD = /[\p{L}\p{N}_\u0300-\u036f]+|[^\p{L}\p{N}_\s\u0300-\u036f]/gu;

export function splitWords(text) {
  return [...text.matchAll(WORD)].map((m) => [m.index, m.index + m[0].length]);
}

// Windows of at most config.maxPieces piece ids; `firsts` and `words` say where each word starts and which it is.
export function windows(text, words, pieces, config) {
  const out = [];
  let current = { ids: [], firsts: [], words: [] };
  const close = () => {
    if (current.ids.length) out.push({ ...current, ids: [config.first, ...current.ids, config.last] });
    current = { ids: [], firsts: [], words: [] };
  };
  words.forEach(([start, end], n) => {
    const part = pieces(text.slice(start, end).normalize('NFC'));
    if (current.ids.length + part.length > config.maxPieces - 2) close();
    current.firsts.push(current.ids.length + 1);
    current.words.push(n);
    current.ids.push(...part);
  });
  close();
  return out;
}

// One label per word into [start, end, aspect, sentiment]; a stray I- opens a span.
export function decodeTags(words, ids, labels) {
  const out = [];
  let open = null;
  words.forEach(([start, end], n) => {
    if (!ids[n]) {
      open = null;
      return;
    }
    const label = labels[ids[n]];
    const pair = label.slice(2);
    if (label[0] === 'I' && pair === open) out[out.length - 1][1] = end;
    else {
      out.push([start, end, ...pair.split('#')]);
      open = pair;
    }
  });
  return out;
}

export function taggerEngine({ ort, session, tokenizer, config, batch = 8 }) {
  const cache = new Map();
  const pieces = (word) => {
    let ids = cache.get(word);
    if (!ids) {
      ids = tokenizer.encode(word, { add_special_tokens: false }).ids.slice(0, 16);
      if (!ids.length) ids = [config.unknown];
      cache.set(word, ids);
    }
    return ids;
  };

  async function run(part) {
    const width = Math.max(...part.map((w) => w.ids.length));
    const ids = new BigInt64Array(part.length * width).fill(BigInt(config.pad));
    const mask = new BigInt64Array(part.length * width);
    part.forEach((w, row) => w.ids.forEach((id, i) => {
      ids[row * width + i] = BigInt(id);
      mask[row * width + i] = 1n;
    }));
    const dims = [part.length, width];
    const { logits } = await session.run({
      input_ids: new ort.Tensor('int64', ids, dims),
      attention_mask: new ort.Tensor('int64', mask, dims),
    });
    const classes = logits.dims[2];
    part.forEach((w, row) => w.firsts.forEach((position, k) => {
      const at = (row * width + position) * classes;
      let best = 0;
      for (let c = 1; c < classes; c++) if (logits.data[at + c] > logits.data[at + best]) best = c;
      w.tags[w.words[k]] = best;
    }));
  }

  return {
    // Spans for each text, in order, with UTF-16 offsets into it.
    async analyzeMany(texts) {
      const items = texts.map((text) => {
        const words = splitWords(text);
        return { words, tags: new Array(words.length).fill(0), text };
      });
      const all = items.flatMap(({ text, words, tags }) => windows(text, words, pieces, config).map((w) => ({ ...w, tags })));
      all.sort((a, b) => a.ids.length - b.ids.length);
      for (let i = 0; i < all.length; i += batch) await run(all.slice(i, i + batch));
      return items.map(({ words, tags }) => decodeTags(words, tags, config.labels));
    },
  };
}
