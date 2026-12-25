// Same piece ids in the browser library as in Python: node tests/tokens.mjs <onnx dir> <words.json> <ids.json>
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Tokenizer } from '@huggingface/tokenizers';

const [folder, wordsFile, idsFile] = process.argv.slice(2);
const read = (path) => JSON.parse(readFileSync(path, 'utf8'));
const tokenizer = new Tokenizer(read(`${folder}/tokenizer.json`), read(`${folder}/tokenizer_config.json`));
const words = read(wordsFile);
const want = read(idsFile);
const bad = words.filter((w, i) => JSON.stringify(tokenizer.encode(w, { add_special_tokens: false }).ids) !== JSON.stringify(want[i]));
console.log(`${words.length - bad.length}/${words.length} words with the same ids`, bad.slice(0, 8));
assert.equal(bad.length, 0);
