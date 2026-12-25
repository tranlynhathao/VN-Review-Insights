// Turning pasted text or a dropped file into a list of reviews, and results into counts.

export const LIMIT = 20000;

export const ASPECT_NAMES = {
  BATTERY: 'Pin và sạc', CAMERA: 'Máy ảnh', SCREEN: 'Màn hình', PERFORMANCE: 'Hiệu năng', STORAGE: 'Bộ nhớ',
  FEATURES: 'Tính năng', DESIGN: 'Thiết kế', PRICE: 'Giá', 'SER&ACC': 'Nhân viên, giao hàng',
  GENERAL: 'Nhận xét chung', MATERIAL: 'Chất liệu',
};

// For searching: without case and accents.
export const plain = (text) => text.normalize('NFD').replace(/\p{M}/gu, '').replace(/[đĐ]/g, 'd').toLowerCase();

export function fromLines(text) {
  return text.split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
}

export function parseCsv(text, delimiter) {
  const rows = [];
  let row = [];
  let cell = '';
  let quoted = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c === '"' && text[i + 1] === '"') { cell += '"'; i++; }
      else if (c === '"') quoted = false;
      else cell += c;
    } else if (c === '"' && cell === '') quoted = true;
    else if (c === delimiter) { row.push(cell); cell = ''; }
    else if (c === '\n' || c === '\r') {
      if (c === '\r' && text[i + 1] === '\n') i++;
      row.push(cell); rows.push(row); row = []; cell = '';
    } else cell += c;
  }
  if (cell !== '' || row.length) { row.push(cell); rows.push(row); }
  return rows.filter((r) => r.some((v) => v.trim()));
}

// The column with the longest average text is taken to hold the reviews.
export function readTable(text, delimiter) {
  const rows = parseCsv(text.replace(/^\uFEFF/, ''), delimiter);
  if (!rows.length) return { columns: [], rows: [], column: 0 };
  const width = Math.max(...rows.map((r) => r.length));
  const average = (i, from) => rows.slice(from, 200).reduce((n, r) => n + (r[i]?.length ?? 0), 0) / Math.max(1, rows.slice(from, 200).length);
  const column = [...Array(width).keys()].reduce((a, b) => (average(b, 1) > average(a, 1) ? b : a), 0);
  // A header is a short first cell that names the column, or is much shorter than the reviews below it.
  const head = rows[0][column]?.trim() ?? '';
  const named = /đánh giá|nội dung|bình luận|nhận xét|comment|review|content|text/i.test(head);
  const header = rows.length > 1 && head.length < 40 && (named || head.length * 2 < average(column, 1));
  return {
    columns: [...Array(width).keys()].map((i) => (header && rows[0][i]?.trim()) || `Cột ${i + 1}`),
    rows: header ? rows.slice(1) : rows,
    column,
  };
}

export function column(table, index) {
  return table.rows.map((r) => (r[index] ?? '').trim()).filter(Boolean);
}

// A review counts once for an aspect and sentiment, however many clauses say it.
export function summarize(results) {
  const byAspect = new Map();
  let silent = 0;
  results.forEach(({ spans, odd }, review) => {
    if (!spans.length && !odd) silent++;
    for (const [start, end, aspect, sentiment] of spans) {
      let entry = byAspect.get(aspect);
      if (!entry) byAspect.set(aspect, entry = { aspect, positive: new Map(), neutral: new Map(), negative: new Map() });
      const list = entry[sentiment].get(review) ?? [];
      list.push([start, end]);
      entry[sentiment].set(review, list);
    }
  });
  const rows = [...byAspect.values()].sort((a, b) =>
    b.negative.size - a.negative.size || b.positive.size - a.positive.size || a.aspect.localeCompare(b.aspect));
  return { rows, silent, total: results.length };
}

export function summaryCsv(summary) {
  const lines = [['Khía cạnh', 'Đánh giá khen', 'Đánh giá chê', 'Đánh giá trung lập'].join(',')];
  for (const r of summary.rows) lines.push([`"${ASPECT_NAMES[r.aspect]}"`, r.positive.size, r.negative.size, r.neutral.size].join(','));
  return '\uFEFF' + lines.join('\r\n') + '\r\n';
}
