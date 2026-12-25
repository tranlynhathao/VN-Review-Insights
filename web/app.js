import { odd, vocabulary } from './lib/known.js';
import { ASPECT_NAMES, LIMIT, column, fromLines, readTable, summarize, summaryCsv } from './lib/reviews.js';

const $ = (id) => document.getElementById(id);
const WORDS = { positive: 'khen', negative: 'chê', neutral: 'trung lập' };
const SIDES = ['positive', 'neutral', 'negative'];
const PAGE = 30;
const calm = matchMedia('(prefers-reduced-motion: reduce)');
const number = new Intl.NumberFormat('vi-VN');

let worker;
let asked = null; // the last texts sent, read again after the model is reloaded
let broken = false;
let job = 0;
let table = null;
let summary = null;
let results = [];
let model = null; // data/engine.json
let known = null; // the words the model has learned
const ready = new Map(); // sample review -> the spans this model found, computed beforehand
let source = '';
let selected = null; // the open part: aspect, sentiment and the review to show first
let shown = PAGE;

function element(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

function say(text) {
  $('status').textContent = text;
}

async function analyze(texts, label) {
  if (!texts.length) {
    say('Chưa có đánh giá nào. Dán mỗi đánh giá một dòng, hoặc chọn tệp.');
    $('paste').focus();
    return;
  }
  const mine = ++job;
  await opened;
  if (mine !== job) return; // something newer was asked meanwhile
  const cut = texts.length > LIMIT;
  const part = cut ? texts.slice(0, LIMIT) : texts;
  source = label + (cut ? ` Chỉ đọc ${number.format(LIMIT)} đánh giá đầu trong ${number.format(texts.length)}.` : '');
  asked = null;
  // Sample reviews need no model; change one letter and they do.
  if (part.every((text) => ready.has(text))) {
    worker?.postMessage({ job: mine, texts: [] });
    source += ' Kết quả câu mẫu tính sẵn bằng chính mô hình này.';
    show(part.map((text) => ({ text, spans: ready.get(text) })));
    return;
  }
  say('Đang đọc…');
  asked = { job: mine, texts: part };
  if (!worker || broken) start();
  else worker.postMessage(asked);
}

function show(found) {
  results = found.map((r) => (known && odd(r.text, known) ? { text: r.text, spans: [], odd: true } : r));
  summary = summarize(results);
  say('');
  render();
}

const megabytes = (bytes) => `${new Intl.NumberFormat('vi-VN', { maximumFractionDigits: 1 }).format(bytes / 1e6)} MB`;

function modelState(text, percent = null, failed = false) {
  broken = failed;
  $('model-text').textContent = text;
  $('model-bar').hidden = percent === null;
  if (percent !== null) $('model-bar').value = percent;
  $('retry').hidden = !failed;
}

function failed(message) {
  modelState(`Chưa tải được mô hình: ${message}. Kiểm tra mạng rồi bấm Tải lại; phần đã tải được giữ lại.`, null, true);
  say('');
}

function listen({ data }) {
  if (data.type === 'loading') {
    modelState(`Đang tải mô hình: ${megabytes(data.done)} / ${megabytes(data.total)} (${data.percent}%)`, data.percent);
  } else if (data.type === 'model') {
    modelState(`Đã tải mô hình (${megabytes(data.size)}, 100%). Đang dùng bộ gán nhãn chạy trong trình duyệt. ${score()}`);
  } else if (data.type === 'failed') {
    failed(data.message);
  } else if (data.job === job && data.type === 'progress') {
    say(`Đang đọc ${number.format(data.done)} / ${number.format(data.total)}…`);
  } else if (data.job === job) {
    show(data.results);
  }
}

function score() {
  const f1 = model?.test_pair_micro_f1;
  return f1 ? `Trên phần chấm cuối, đo bằng ONNX Runtime bản máy, điểm F1 cho cặp khía cạnh và khen chê là ` +
    `${Math.round(f1.phone * 100)}/100 với điện thoại, ${Math.round(f1.clothing * 100)}/100 với quần áo.` : '';
}

// What a visitor is told before anything large is fetched.
async function describeModel() {
  const json = async (path) => (await fetch(path)).json();
  try {
    const [engine, samples, found, learned] = await Promise.all(['data/engine.json', 'data/samples.json', 'data/sample-results.json', 'data/words.json'].map(json));
    model = engine;
    known = vocabulary(learned.words);
    if (found.model_sha256 === engine.files.find((f) => f.path.endsWith('.onnx')).sha256 && !location.search) {
      samples.reviews.forEach((text, i) => ready.set(text, found.results[i].spans));
    }
    const size = engine.files.reduce((sum, file) => sum + file.bytes, 0);
    modelState(`Câu mẫu đã tính sẵn. Đọc chữ của bạn cần tải mô hình ${megabytes(size)} một lần. ${score()}`);
  } catch {
    modelState('Đọc đánh giá cần tải mô hình một lần.');
  }
}

// A new worker starts clean: a module that failed to load is not remembered, and checked parts come from the cache.
function start() {
  worker?.terminate();
  modelState('Đang tải mô hình…', 0);
  worker = new Worker(new URL('./lib/worker.js' + location.search, import.meta.url), { type: 'module' });
  worker.onmessage = listen;
  worker.onerror = () => failed('không mở được phần đọc');
  if (asked) {
    say('Đang đọc…');
    worker.postMessage(asked);
  }
}

$('retry').addEventListener('click', start);
addEventListener('online', () => broken && start());

// ---------- the bands ----------

const total = (sentiment) => summary.rows.reduce((n, r) => n + r[sentiment].size, 0);

/** The title is the band of everything: the smaller side also speaks in smaller letters. */
function masthead() {
  const counts = Object.fromEntries(SIDES.map((s) => [s, summary ? total(s) : 1]));
  const all = counts.positive + counts.neutral + counts.negative;
  if (!summary || !all) counts.positive = counts.negative = 1, counts.neutral = 0;
  const sum = counts.positive + counts.neutral + counts.negative, most = Math.max(counts.positive, counts.negative);
  // enough room is kept for each word, however small its share
  const wide = SIDES.map((s) => (s === 'neutral' ? counts.neutral / sum : Math.min(.8, Math.max(.2, counts[s] / sum))));
  const whole = wide.reduce((a, b) => a + b);
  const width = $('masthead').clientWidth, tall = $('masthead').clientHeight;
  const pen = document.createElement('canvas').getContext('2d');
  pen.font = '100px "Dela Gothic One"';
  SIDES.forEach((side, k) => {
    const share = wide[k] / whole;
    const box = $('masthead').querySelector(`.ink.${side}`), word = box.querySelector('b');
    box.style.setProperty('--share', share * 100);
    if (!word) return;
    const pad = 2 * parseFloat(getComputedStyle(word).paddingLeft), narrow = innerWidth <= 620 && side === 'positive';
    const text = narrow ? 'khen gì' : word.textContent;
    const fit = ((width * share - pad) / pen.measureText(text).width) * 97;
    const loud = tall * (narrow ? .4 : .62) * Math.max(.35, Math.sqrt(counts[side] / most));
    const letters = Math.max(16, Math.min(fit, loud)), { fontBoundingBoxAscent: up, fontBoundingBoxDescent: down } = pen.measureText('g');
    word.style.setProperty('--size', `${letters.toFixed(1)}px`);
    // both words stand on one line
    word.style.setProperty('--drop', `${(tall * .21 - (letters / 100) * ((112 - up - down) / 2 + down)).toFixed(1)}px`);
  });
}

function clauses(row, sentiment, limit = 90) {
  const out = [];
  for (const [review, spans] of row[sentiment]) for (const [start, end] of spans) {
    if (out.length === limit) return out;
    out.push(element('span', { className: 'clause', textContent: results[review].text.slice(start, end).trim() }));
    out.at(-1).dataset.review = review;
  }
  return out;
}

/** The largest letters with which the words still fit the part. */
function fit(words) {
  const inner = words.firstElementChild;
  if (words.clientWidth < 70) return void (words.hidden = true);
  let low = 13, high = 34;
  while (high - low > .7) {
    const size = (low + high) / 2;
    words.style.fontSize = `${size}px`;
    if (inner.scrollHeight <= words.clientHeight && inner.scrollWidth <= words.clientWidth + 1) low = size;
    else high = size;
  }
  words.style.fontSize = `${low}px`;
  // at the smallest size only as many whole clauses are shown as there is room for
  if (inner.scrollHeight <= words.clientHeight) return;
  const all = [...inner.children];
  let some = 1, over = all.length;
  while (over - some > 1) {
    const half = (some + over) >> 1;
    inner.replaceChildren(...all.slice(0, half));
    if (inner.scrollHeight <= words.clientHeight) some = half;
    else over = half;
  }
  inner.replaceChildren(...all.slice(0, some));
}

function render(move = true) {
  $('results').hidden = false;
  $('results').append($('evidence'));
  $('evidence').hidden = true;
  selected = null;
  $('results-title').textContent = `${number.format(summary.total)} đánh giá`;
  $('source').textContent = source;
  const size = (r) => SIDES.reduce((n, s) => n + r[s].size, 0), most = Math.max(1, ...summary.rows.map(size));
  $('rows').replaceChildren(...summary.rows.map((row) => {
    const name = ASPECT_NAMES[row.aspect];
    const band = element('div', { className: 'band' }, ...SIDES.filter((s) => row[s].size).map((sentiment) => {
      const count = row[sentiment].size;
      const button = element('button', { type: 'button', className: `side ${sentiment}` },
        element('span', { className: 'count', textContent: number.format(count) }));
      if (sentiment !== 'neutral') button.append(element('span', { className: 'words' }, element('span', {}, ...clauses(row, sentiment))));
      button.style.setProperty('--count', count);
      button.setAttribute('aria-label', `${name}: ${count} đánh giá ${WORDS[sentiment]}`);
      button.setAttribute('aria-expanded', 'false');
      button.dataset.aspect = row.aspect;
      button.dataset.sentiment = sentiment;
      button.addEventListener('click', (e) => choose(row.aspect, sentiment, e.target.closest('.clause')?.dataset.review));
      return button;
    }));
    band.style.setProperty('--tall', `${(4.4 + 5.2 * Math.sqrt(size(row) / most)).toFixed(2)}rem`);
    return element('li', {}, element('h3', { className: 'name', textContent: name }), band);
  }));
  $('rows').querySelectorAll('.words').forEach(fit);
  $('silent').textContent = !summary.rows.length ? 'Chưa thấy lời khen chê nào.'
    : summary.silent ? `${number.format(summary.silent)} đánh giá không thấy khía cạnh nào.` : '';
  const left = results.filter((r) => r.odd);
  $('odd').hidden = !left.length;
  $('odd-title').textContent = `${number.format(left.length)} dòng không chấm vì có quá nhiều chữ mô hình chưa học`;
  $('odd-lines').replaceChildren(...left.slice(0, 50).map((r) => element('li', { textContent: r.text })));
  masthead();
  if (move && !calm.matches) fly();
}

/** Every clause leaves its line in the pasted text and lands on its side. */
function fly() {
  document.getElementById('flight')?.remove();
  const paper = $('paste').getBoundingClientRect(), lines = $('paste').value.split('\n').filter((line) => line.trim());
  const layer = element('div', { id: 'flight', ariaHidden: 'true' });
  document.body.append(layer);
  const step = parseFloat(getComputedStyle($('paste')).lineHeight);
  // a file is not shown in the box, so its clauses are simply there
  const seen = !lines.length ? [] : [...$('rows').querySelectorAll('.clause')].filter((c) => c.getBoundingClientRect().top < innerHeight * 1.3).slice(0, 70);
  $('rows').classList.toggle('landing', seen.length > 0);
  let last = 0;
  seen.forEach((clause, k) => {
    const to = clause.getClientRects()[0], line = Number(clause.dataset.review), side = clause.closest('.side');
    if (!to) return;
    const text = clause.textContent, column = Math.max(0, (lines[line] ?? '').indexOf(text));
    const size = parseFloat(getComputedStyle(clause).fontSize), color = getComputedStyle(side).color;
    const x = paper.left + column * 8.4, y = Math.min(paper.top + line * step, paper.bottom - step) + scrollY;
    const copy = element('span', { textContent: text });
    copy.style.fontSize = `${size}px`;
    layer.append(copy);
    const delay = line * 45 + k * 6;
    last = Math.max(last, delay + 820);
    copy.animate([
      { transform: `translate(${x}px, ${y}px) scale(${18 / size})`, color: '#17184f', opacity: 0 },
      { transform: `translate(${x}px, ${y}px) scale(${18 / size})`, color: '#17184f', opacity: 1, offset: .12, easing: 'cubic-bezier(.6, 0, .2, 1)' },
      { transform: `translate(${to.left}px, ${to.top + scrollY}px) scale(1)`, color, opacity: 1, offset: .92 },
      { transform: `translate(${to.left}px, ${to.top + scrollY}px) scale(1)`, color, opacity: 0 },
    ], { duration: 820, delay, fill: 'both' });
    clause.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 90, delay: delay + 730, fill: 'both' });
  });
  for (const side of $('rows').querySelectorAll('.side')) {
    const from = side.classList.contains('negative') ? 'inset(0 0 0 100%)' : side.classList.contains('positive') ? 'inset(0 100% 0 0)' : 'inset(50% 0)';
    side.animate([{ clipPath: from }, { clipPath: 'inset(0)' }], { duration: 620, easing: 'cubic-bezier(.3, .8, .2, 1)' });
  }
  setTimeout(() => { layer.remove(); $('rows').classList.remove('landing'); }, last + 60);
}

function choose(aspect, sentiment, first) {
  const again = selected && selected.aspect === aspect && selected.sentiment === sentiment && first === undefined;
  if (again) return close();
  selected = { aspect, sentiment, first: first === undefined ? null : Number(first) };
  shown = PAGE;
  for (const b of $('rows').querySelectorAll('.side')) {
    const open = b.dataset.aspect === aspect && b.dataset.sentiment === sentiment;
    b.setAttribute('aria-expanded', String(open));
    if (open) b.closest('li').append($('evidence'));
  }
  $('evidence').hidden = false;
  renderQuotes();
}

function close() {
  const from = $('rows').querySelector('[aria-expanded=true]');
  from?.setAttribute('aria-expanded', 'false');
  $('evidence').hidden = true;
  selected = null;
  from?.focus();
}

// The whole review, with the clauses that count marked.
function quote(review, spans) {
  const text = results[review].text;
  const parts = [];
  let last = 0;
  for (const [start, end] of spans) {
    parts.push(text.slice(last, start), element('mark', { textContent: text.slice(start, end) }));
    last = end;
  }
  parts.push(text.slice(last));
  return element('li', {}, element('span', { className: 'line', textContent: `Đánh giá ${number.format(review + 1)}` }), element('p', {}, ...parts));
}

function renderQuotes() {
  const row = summary.rows.find((r) => r.aspect === selected.aspect);
  const all = [...row[selected.sentiment]];
  const at = all.findIndex(([review]) => review === selected.first);
  if (at > 0) all.unshift(...all.splice(at, 1)); // the clause that was clicked comes first
  $('evidence').className = selected.sentiment;
  $('evidence-title').textContent = `${ASPECT_NAMES[selected.aspect]}: ${number.format(all.length)} đánh giá ${WORDS[selected.sentiment]}`;
  $('quotes').replaceChildren(...all.slice(0, shown).map(([review, spans]) => quote(review, spans)));
  $('more').hidden = all.length <= shown;
}

function useTable(text, delimiter, name) {
  table = readTable(text, delimiter);
  $('column-wrap').hidden = table.columns.length < 2;
  $('column').replaceChildren(...table.columns.map((c, i) => element('option', { value: i, textContent: c, selected: i === table.column })));
  analyze(column(table, table.column), `Từ tệp ${name}.`);
}

async function open(file) {
  if (!file) return;
  if (file.size > 20e6) return say('Tệp lớn hơn 20 MB. Hãy tách nhỏ rồi thử lại.');
  const text = await file.text();
  if (text.includes('\u0000')) return say('Tệp này không phải văn bản. Hãy xuất từ bảng tính ra .csv rồi thử lại.');
  $('paste').value = '';
  if (/\.(csv|tsv)$/i.test(file.name)) {
    const firstLine = text.split('\n', 1)[0];
    const delimiter = /\.tsv$/i.test(file.name) || firstLine.includes('\t') ? '\t'
      : firstLine.split(';').length > firstLine.split(',').length ? ';' : ',';
    useTable(text, delimiter, file.name);
  } else {
    table = null;
    $('column-wrap').hidden = true;
    analyze(fromLines(text), `Từ tệp ${file.name}.`);
  }
}

async function showSample() {
  try {
    const { reviews, note } = await (await fetch('data/samples.json')).json();
    table = null;
    $('column-wrap').hidden = true;
    $('paste').value = reviews.join('\n');
    analyze(reviews, note);
  } catch {
    say('Không tải được câu mẫu. Hãy dán đánh giá của bạn vào ô trên.');
  }
}

$('run').addEventListener('click', () => {
  table = null;
  $('column-wrap').hidden = true;
  analyze(fromLines($('paste').value), 'Từ chữ bạn dán.');
});
$('sample').addEventListener('click', showSample);
$('close').addEventListener('click', close);
let wide = innerWidth;
addEventListener('resize', () => {
  if (innerWidth === wide) return;
  wide = innerWidth;
  if (summary) render(false);
  else masthead();
});
$('file').addEventListener('change', (e) => {
  open(e.target.files[0]);
  e.target.value = '';
});
$('column').addEventListener('change', (e) => analyze(column(table, Number(e.target.value)), `Cột ${table.columns[e.target.value]}.`));
$('more').addEventListener('click', () => {
  shown += PAGE;
  renderQuotes();
});
$('export').addEventListener('click', () => {
  const url = URL.createObjectURL(new Blob([summaryCsv(summary)], { type: 'text/csv;charset=utf-8' }));
  element('a', { href: url, download: 'khen-che-theo-khia-canh.csv' }).click();
  URL.revokeObjectURL(url);
});

// A file dropped anywhere on the page is read here, never opened by the browser.
for (const type of ['dragover', 'drop']) {
  addEventListener(type, (e) => {
    if (!e.dataTransfer?.types.includes('Files')) return;
    e.preventDefault();
    $('drop').classList.toggle('over', type === 'dragover');
    if (type === 'drop') open(e.dataTransfer.files[0]);
  });
}
addEventListener('dragleave', (e) => {
  if (!e.relatedTarget) $('drop').classList.remove('over');
});

const opened = describeModel();
document.fonts.load('100px "Dela Gothic One"', 'Khách khen gì, chê gì').then(masthead);
showSample();
