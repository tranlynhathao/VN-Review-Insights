"""What training, scoring and the browser share: windows of word pieces and word tags from logits.

No torch here. A model is a function (input_ids, attention_mask) -> logits, all NumPy arrays.
"""
import numpy as np

from . import data, words

MAX_PIECES = 256
ASPECTS = {"phone": data.PHONE_ASPECTS, "clothing": ("MATERIAL", "DESIGN", "PRICE", "SER&ACC", "GENERAL")}


def scored_aspects(domain, trained_on):
    """A model that never saw a domain is scored only on the aspects both guidelines have."""
    return ASPECTS[domain] if domain in trained_on else data.SHARED_ASPECTS


def resume_conflicts(saved, wanted):
    """Names of the settings that differ between a saved run and the command that wants to continue it.

    Names only: this message is printed on a shared host, and the values say what the data is."""
    return sorted(k for k in saved.keys() | wanted.keys() if saved.get(k) != wanted.get(k))


def specials(tokenizer):
    """(first, last, padding) ids. Some encoders only name beginning and end of sequence."""
    first = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
    last = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id
    assert first is not None and last is not None and tokenizer.pad_token_id is not None
    return first, last, tokenizer.pad_token_id


def encode(tokenizer, text, spans, cache):
    """Windows of at most MAX_PIECES pieces; each is (piece ids, labels, first piece of each word, word numbers)."""
    found, labels = words.tags(text, spans)
    windows, ids, tags, firsts, index = [], [], [], [], []
    for n, ((start, end), label) in enumerate(zip(found, labels)):
        word = words.normalize(text[start:end])
        if word not in cache:
            cache[word] = tokenizer.encode(word, add_special_tokens=False)[:16] or [tokenizer.unk_token_id]
        pieces = cache[word]
        if len(ids) + len(pieces) > MAX_PIECES - 2:
            windows.append((ids, tags, firsts, index))
            ids, tags, firsts, index = [], [], [], []
        firsts.append(len(ids) + 1)
        index.append(n)
        ids += pieces
        tags += [label] + [-100] * (len(pieces) - 1)
    if ids:
        windows.append((ids, tags, firsts, index))
    first, last, _ = specials(tokenizer)
    return found, [([first] + i + [last], [-100] + t + [-100], f, n) for i, t, f, n in windows]


def pad_batch(items, pad):
    width = max(len(i[0]) for i in items)
    ids = np.array([i[0] + [pad] * (width - len(i[0])) for i in items], dtype=np.int64)
    tags = np.array([i[1] + [-100] * (width - len(i[1])) for i in items], dtype=np.int64)
    mask = np.array([[1] * len(i[0]) + [0] * (width - len(i[0])) for i in items], dtype=np.int64)
    return ids, mask, tags


def predict(logits, tokenizer, records, cache, size=32):
    """Spans for each record, in order."""
    encoded = [encode(tokenizer, r["text"], [], cache) for r in records]
    flat = [(n, w) for n, (_, windows) in enumerate(encoded) for w in windows]
    flat.sort(key=lambda x: len(x[1][0]))
    labels = [[0] * len(found) for found, _ in encoded]
    for at in range(0, len(flat), size):
        part = flat[at:at + size]
        ids, mask, _ = pad_batch([w for _, w in part], specials(tokenizer)[2])
        best = logits(ids, mask).argmax(-1).tolist()
        for (n, (_, _, firsts, index)), row in zip(part, best):
            for position, word in zip(firsts, index):
                labels[n][word] = row[position]
    return [words.decode(found, tag) for (found, _), tag in zip(encoded, labels)]


class OnnxModel:
    """An exported tagger and its tokenizer, both read from the file's folder."""

    def __init__(self, path, threads=None):
        import onnxruntime as ort
        from transformers import AutoTokenizer

        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.tokenizer = AutoTokenizer.from_pretrained(str(path.parent))
        self.cache = {}

    def __call__(self, records, size=8):
        def logits(ids, mask):
            return self.session.run(None, {"input_ids": ids, "attention_mask": mask})[0]

        return predict(logits, self.tokenizer, records, self.cache, size)
