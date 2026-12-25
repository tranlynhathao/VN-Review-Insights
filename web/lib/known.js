// A tagger always finds something to tag, even in nonsense. A line is left unjudged when more than one word in five is
// one the model hardly met while learning. The list and its test: scripts/known_words.py.
const LETTERS = /[\p{L}\p{N}_\u0300-\u036f]+/gu;
const MOST = 0.2;
const bare = (word) => word.normalize('NFD').replace(/\p{M}/gu, '').replaceAll('đ', 'd');

export function vocabulary(words) {
  return { exact: new Set(words), bare: new Set(words.map(bare)) };
}

export function odd(text, known) {
  const words = (text.normalize('NFC').toLowerCase().match(LETTERS) ?? []).filter((w) => /\p{L}/u.test(w));
  if (!words.length) return true;
  // Reviews typed without accents are common: compare those without accents.
  const list = words.every((w) => w === bare(w)) ? known.bare : known.exact;
  return words.filter((w) => !list.has(w)).length / words.length > MOST;
}
