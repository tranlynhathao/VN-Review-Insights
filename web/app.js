import { odd, vocabulary } from './lib/known.js';
import { ASPECT_NAMES, LIMIT, column, fromLines, plain, readTable, summarize, summaryCsv } from './lib/reviews.js';

const $ = (id) => document.getElementById(id);
const WORDS = { positive: 'khen', negative: 'chê', neutral: 'trung lập' };
const ICONS = { positive: 'up', negative: 'down', neutral: 'flat' };
const PAGE = 60;
const number = new Intl.NumberFormat('vi-VN');

// Only this one address parameter is for tests; links that were shared arrive with others.
const DEV = new URLSearchParams(location.search).get('engine') === 'dev' ? '?engine=dev' : '';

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
let pasted = ''; // what the box held when it was last read
let shown = PAGE;
const filter = { aspect: null, kind: null, query: '', plain: '' }; // kind: a sentiment, 'silent' or 'odd'

function element(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

function icon(name) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  const use = document.createElementNS('http://www.w3.org/2000/svg', 'use');
  svg.setAttribute('aria-hidden', 'true');
  use.setAttribute('href', `#${name}`);
  svg.append(use);
  return svg;
}

// ---------- reading ----------

/** The line above the list while something is read, or a message when nothing could be. */
function say(text, done = null, total = 1) {
  $('status').textContent = text;
  $('working').hidden = !text;
  $('read-bar').hidden = done === null;
  if (done !== null) $('read-bar').value = done / total;
  $('work').setAttribute('aria-busy', String(done !== null));
}

async function analyze(texts) {
  const mine = ++job;
  write(false);
  await opened;
  if (mine !== job) return; // something newer was asked meanwhile
  const part = texts.slice(0, LIMIT);
  asked = null;
  // Sample reviews need no model; change one letter and they do.
  if (part.every((text) => ready.has(text))) {
    worker?.postMessage({ job: mine, texts: [] });
    show(part.map((text) => ({ text, spans: ready.get(text) })));
    return;
  }
  say('Đang đọc…', 0);
  asked = { job: mine, texts: part, cut: texts.length - part.length };
  if (!worker || broken) start();
  else worker.postMessage(asked);
}

function show(found) {
  const cut = asked?.cut ?? 0;
  results = found.map((r) => (known && odd(r.text, known) ? { text: r.text, spans: [], odd: true } : r));
  summary = summarize(results);
  Object.assign(filter, { aspect: null, kind: null, query: '' });
  $('search').value = '';
  say(cut ? `Chỉ đọc ${number.format(LIMIT)} đánh giá đầu, bỏ lại ${number.format(cut)}.` : '');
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
  say(asked ? 'Chưa đọc được: mô hình chưa tải xong.' : '');
}

function listen({ data }) {
  if (data.type === 'loading') {
    modelState(`Đang tải mô hình: ${megabytes(data.done)} / ${megabytes(data.total)} (${data.percent}%)`, data.percent);
  } else if (data.type === 'model') {
    modelState(`Đã tải mô hình (${megabytes(data.size)}, 100%). Chữ của bạn được đọc ngay trên máy này.`);
  } else if (data.type === 'failed') {
    failed(data.message);
  } else if (data.job === job && data.type === 'progress') {
    say(`Đang đọc ${number.format(data.done)} / ${number.format(data.total)}…`, data.done, data.total);
  } else if (data.job === job) {
    show(data.results);
  }
}

// What a visitor is told before anything large is fetched.
async function describeModel() {
  const json = async (path) => (await fetch(path)).json();
  try {
    const [engine, samples, found, learned] = await Promise.all(['data/engine.json', 'data/samples.json', 'data/sample-results.json', 'data/words.json'].map(json));
    model = engine;
    known = vocabulary(learned.words);
    if (found.model_sha256 === engine.files.find((f) => f.path.endsWith('.onnx')).sha256 && !DEV) {
      samples.reviews.forEach((text, i) => ready.set(text, found.results[i].spans));
    }
    const size = engine.files.reduce((sum, file) => sum + file.bytes, 0);
    for (const kind of ['phone', 'clothing']) $(`f1-${kind}`).textContent = (engine.test_pair_micro_f1[kind] * 100).toFixed(1).replace('.', ',');
    modelState(`Câu mẫu đã tính sẵn. Đọc chữ của bạn cần tải mô hình ${megabytes(size)} một lần.`);
  } catch {
    modelState('Đọc đánh giá cần tải mô hình một lần.');
  }
}

// A new worker starts clean: a module that failed to load is not remembered, and checked parts come from the cache.
function start() {
  worker?.terminate();
  modelState('Đang tải mô hình…', 0);
  worker = new Worker(new URL('./lib/worker.js' + DEV, import.meta.url), { type: 'module' });
  worker.onmessage = listen;
  worker.onerror = () => failed('không mở được phần đọc');
  if (asked) {
    say('Đang đọc…', 0);
    worker.postMessage(asked);
  }
}

// ---------- the two panes ----------

/** Does this review have a clause of this aspect and sentiment? null stands for any. */
const has = (review, aspect, kind) => results[review].spans.some(([, , a, s]) => (!aspect || a === aspect) && (!kind || s === kind));

function matches(review, kind = filter.kind) {
  const { spans, odd: left } = results[review];
  if (filter.query && !(results[review].plain ??= plain(results[review].text)).includes(filter.plain)) return false;
  if (kind === 'odd') return Boolean(left);
  if (kind === 'silent') return !left && !spans.length;
  return filter.aspect || kind ? has(review, filter.aspect, kind) : true;
}

function render() {
  const sort = $('sort').value;
  const size = (r) => (sort === 'all' ? r.positive.size + r.negative.size + r.neutral.size : r[sort].size);
  const rows = [...summary.rows].sort((a, b) => size(b) - size(a));
  const most = Math.max(1, ...rows.flatMap((r) => [r.positive.size, r.negative.size]));
  $('rows').replaceChildren(...rows.map((row) => {
    const name = element('button', { type: 'button', textContent: ASPECT_NAMES[row.aspect] });
    pick(name, row.aspect, null);
    return element('tr', {},
      element('th', { scope: 'row', className: 'name' }, name),
      side(row, 'negative', most), side(row, 'positive', most), side(row, 'neutral', most));
  }));
  $('overview-note').textContent = !rows.length ? 'Chưa thấy lời khen chê nào trong các đánh giá này.'
    : 'Mỗi đánh giá tính một lần cho mỗi khía cạnh. Bấm vào một con số để đọc nguyên văn.';
  $('total').textContent = `${number.format(results.length)} đánh giá`;
  $('export').disabled = !rows.length;
  list();
}

/** One cell of the table: how many reviews, and what they say in their own words. */
function side(row, sentiment, most) {
  const reviews = row[sentiment], cell = element('td', { className: sentiment === 'neutral' ? 'neutral' : `side ${sentiment}` });
  if (!reviews.size) {
    cell.append(element('span', { className: 'none', textContent: '0' }));
    return cell;
  }
  const button = element('button', { type: 'button' }), count = element('span', { className: 'count', textContent: number.format(reviews.size) });
  button.append(element('span', { className: 'sr', textContent: `${ASPECT_NAMES[row.aspect]}, ${WORDS[sentiment]}: ` }));
  if (sentiment === 'neutral') button.append(count);
  else {
    const fill = element('span', { className: 'fill' });
    fill.style.setProperty('--share', reviews.size / most);
    const track = element('span', { className: 'track' }, ...(sentiment === 'positive' ? [fill, count] : [count, fill]));
    const said = element('span', { className: 'said', textContent: quotes(reviews) });
    button.append(track, said);
  }
  pick(button, row.aspect, sentiment);
  cell.append(button);
  return cell;
}

/** The words customers used, the most repeated first; the same words are shown once. */
function quotes(reviews) {
  const said = new Map();
  for (const [review, spans] of reviews) for (const [start, end] of spans) {
    const words = results[review].text.slice(start, end).trim().replace(/[,.;:!]+$/, ''), key = words.toLowerCase();
    if (said.has(key)) said.get(key).times += 1;
    else said.set(key, { words, times: 1 });
  }
  return [...said.values()].sort((a, b) => b.times - a.times).slice(0, 6)
    .map(({ words, times }) => (times > 1 ? `${words} (${number.format(times)} lần)` : words)).join(' · ');
}

function pick(button, aspect, kind) {
  button.dataset.aspect = aspect;
  button.dataset.kind = kind ?? '';
  button.addEventListener('click', () => {
    const again = filter.aspect === aspect && filter.kind === kind;
    Object.assign(filter, again ? { aspect: null, kind: null } : { aspect, kind });
    list();
    if (matchMedia('(max-width: 62.4375rem)').matches && !again) $('reviews').scrollIntoView();
  });
}

const KINDS = [[null, 'Tất cả'], ['negative', 'Chê'], ['positive', 'Khen'], ['neutral', 'Trung lập'], ['silent', 'Không rõ khía cạnh'], ['odd', 'Không chấm']];

function list(keep = false) {
  if (!keep) {
    shown = PAGE;
    $('list').scrollTop = 0;
  }
  if (filter.aspect && ['silent', 'odd'].includes(filter.kind)) filter.kind = null;
  const every = [...results.keys()];
  const held = document.activeElement?.closest?.('#filters') && document.activeElement.dataset.kind;
  $('filters').replaceChildren(...KINDS.flatMap(([kind, name]) => {
    const count = every.filter((i) => matches(i, kind)).length;
    if (kind && !count && kind !== filter.kind) return [];
    if (filter.aspect && ['silent', 'odd'].includes(kind)) return [];
    const button = element('button', { type: 'button', className: kind ?? '' }, ...(ICONS[kind] ? [icon(ICONS[kind])] : []), `${name} ${number.format(count)}`);
    button.dataset.kind = kind ?? '';
    button.setAttribute('aria-pressed', String(filter.kind === kind));
    button.addEventListener('click', () => { filter.kind = kind; list(); });
    return [button];
  }));
  if (typeof held === 'string') $('filters').querySelector(`[data-kind="${held}"]`)?.focus();
  $('clear').hidden = !filter.aspect;
  if (filter.aspect) {
    $('clear').replaceChildren(ASPECT_NAMES[filter.aspect], icon('cross'));
    $('clear').setAttribute('aria-label', `Bỏ lọc khía cạnh ${ASPECT_NAMES[filter.aspect]}`);
  }
  for (const b of $('rows').querySelectorAll('button')) {
    const on = b.dataset.aspect === filter.aspect && b.dataset.kind === (filter.kind ?? '');
    b.setAttribute('aria-pressed', String(on));
    b.closest('tr').classList.toggle('on', b.closest('tr').querySelector('button').dataset.aspect === filter.aspect);
  }
  $('odd-hint').hidden = filter.kind !== 'odd';
  const found = every.filter((i) => matches(i));
  $('quotes').replaceChildren(...found.slice(0, shown).map(quote));
  $('more').hidden = found.length <= shown;
  $('empty').hidden = found.length > 0;
  $('empty-text').textContent = filter.query ? `Không có đánh giá nào chứa “${filter.query}” trong phần đang lọc.` : 'Không có đánh giá nào trong phần đang lọc.';
}

/** The whole review: read clauses are tinted, and each one is named beside it. */
function quote(review) {
  const { text, spans, odd: left } = results[review];
  const wanted = ([, , aspect, sentiment]) => (!filter.aspect || aspect === filter.aspect) && (!ICONS[filter.kind] || sentiment === filter.kind);
  const parts = [], tags = new Map();
  let last = 0;
  for (const span of [...spans].sort((a, b) => a[0] - b[0])) {
    const [start, end, aspect, sentiment] = span, key = `${aspect} ${sentiment}`;
    const mark = element('mark', { className: `${sentiment}${wanted(span) ? '' : ' other'}`, textContent: text.slice(start, end) });
    parts.push(text.slice(last, start), mark);
    last = end;
    if (!tags.has(key)) tags.set(key, { aspect, sentiment, marks: [] });
    tags.get(key).marks.push(mark);
  }
  parts.push(text.slice(last));
  const names = [...tags.values()].map(({ aspect, sentiment, marks }) => {
    const button = element('button', { type: 'button', className: sentiment }, icon(ICONS[sentiment]), ASPECT_NAMES[aspect]);
    button.setAttribute('aria-label', `${ASPECT_NAMES[aspect]}: ${WORDS[sentiment]}. Lọc theo khía cạnh này`);
    const light = (on) => () => marks.forEach((m) => m.classList.toggle('lit', on));
    for (const [type, on] of [['pointerenter', true], ['pointerleave', false], ['focus', true], ['blur', false]]) button.addEventListener(type, light(on));
    button.addEventListener('click', () => { Object.assign(filter, { aspect, kind: sentiment }); list(); $('reviews-title').focus({ preventScroll: true }); });
    return button;
  });
  if (left) names.push(element('span', { textContent: 'Không chấm' }));
  else if (!names.length) names.push(element('span', { textContent: 'Không rõ khía cạnh' }));
  return element('li', { className: names.length && !tags.size ? 'left' : '' },
    element('span', { className: 'no', textContent: number.format(review + 1) }),
    element('p', {}, ...parts), element('div', { className: 'tags' }, ...names));
}

// ---------- input ----------

/** Swap the list for the box to write in, and back. */
function write(on) {
  if (on === !$('composer').hidden) return;
  $('composer').hidden = !on;
  $('reviews').classList.toggle('writing', on);
  $('reviews-title').textContent = on ? 'Nhập đánh giá' : 'Đánh giá';
  $('compose').setAttribute('aria-expanded', String(on));
  $('compose-error').hidden = true;
  if (on) $('paste').focus();
  else if ($('composer').contains(document.activeElement) || document.activeElement === document.body) $('reviews-title').focus({ preventScroll: true });
}

function complain(text) {
  write(true);
  $('compose-error').textContent = text;
  $('compose-error').hidden = false;
}

function useTable(text, delimiter) {
  table = readTable(text, delimiter);
  $('column-wrap').hidden = table.columns.length < 2;
  $('column').replaceChildren(...table.columns.map((c, i) => element('option', { value: i, textContent: c, selected: i === table.column })));
  const texts = column(table, table.column);
  if (!texts.length) return complain('Tệp này không có dòng nào để đọc.');
  analyze(texts);
}

function noTable() {
  table = null;
  $('column-wrap').hidden = true;
}

async function open(file) {
  if (!file) return;
  if (file.size > 20e6) return complain('Tệp lớn hơn 20 MB. Hãy tách nhỏ rồi thử lại.');
  const text = await file.text();
  if (text.includes('\u0000')) return complain('Tệp này không phải văn bản. Hãy xuất từ bảng tính ra .csv rồi thử lại.');
  $('paste').value = pasted = '';
  if (/\.(csv|tsv)$/i.test(file.name)) {
    const firstLine = text.split('\n', 1)[0];
    const delimiter = /\.tsv$/i.test(file.name) || firstLine.includes('\t') ? '\t'
      : firstLine.split(';').length > firstLine.split(',').length ? ';' : ',';
    return useTable(text, delimiter);
  }
  noTable();
  const texts = fromLines(text);
  if (!texts.length) return complain('Tệp này không có dòng nào để đọc.');
  analyze(texts);
}

async function showSample() {
  try {
    const { reviews } = await (await fetch('data/samples.json')).json();
    noTable();
    $('paste').value = pasted = reviews.join('\n');
    analyze(reviews);
  } catch {
    complain('Không tải được câu mẫu. Hãy dán đánh giá của bạn vào đây.');
  }
}

$('composer').addEventListener('submit', (e) => {
  e.preventDefault();
  const texts = fromLines($('paste').value);
  if (!texts.length) {
    complain('Chưa có đánh giá nào. Dán mỗi đánh giá một dòng, hoặc mở tệp.');
    return $('paste').focus();
  }
  noTable();
  pasted = $('paste').value;
  analyze(texts);
});
$('compose').addEventListener('click', () => write($('composer').hidden));
$('cancel').addEventListener('click', () => { $('paste').value = pasted; write(false); });
$('composer').addEventListener('keydown', (e) => e.key === 'Escape' && $('cancel').click());
$('sample').addEventListener('click', showSample);
$('retry').addEventListener('click', start);
addEventListener('online', () => broken && start());
$('sort').addEventListener('change', render);
$('clear').addEventListener('click', () => { filter.aspect = null; list(); $('reviews-title').focus({ preventScroll: true }); });
$('reset').addEventListener('click', () => {
  Object.assign(filter, { aspect: null, kind: null, query: '' });
  $('search').value = '';
  list();
  $('reviews-title').focus({ preventScroll: true });
});
$('search').addEventListener('input', () => { filter.query = $('search').value.trim(); filter.plain = plain(filter.query); list(); });
$('file').addEventListener('change', (e) => {
  open(e.target.files[0]);
  e.target.value = '';
});
$('column').addEventListener('change', (e) => analyze(column(table, Number(e.target.value))));
const more = () => { shown += PAGE; list(true); };
$('more').addEventListener('click', more);
new IntersectionObserver(([entry]) => entry.isIntersecting && more(), { rootMargin: '300px' }).observe($('more'));
$('export').addEventListener('click', () => {
  const url = URL.createObjectURL(new Blob([summaryCsv(summary)], { type: 'text/csv;charset=utf-8' }));
  element('a', { href: url, download: 'khen-che-theo-khia-canh.csv' }).click();
  URL.revokeObjectURL(url);
});
$('about-open').addEventListener('click', () => $('about').showModal());
$('about-close').addEventListener('click', () => $('about').close());
$('about').addEventListener('click', (e) => e.target === $('about') && $('about').close());

// A file dropped anywhere on the page is read here, never opened by the browser.
for (const type of ['dragover', 'drop']) {
  addEventListener(type, (e) => {
    if (!e.dataTransfer?.types.includes('Files')) return;
    e.preventDefault();
    $('dropping').hidden = type !== 'dragover';
    if (type === 'drop') open(e.dataTransfer.files[0]);
  });
}
addEventListener('dragleave', (e) => {
  if (!e.relatedTarget) $('dropping').hidden = true;
});

const opened = describeModel();
showSample();
