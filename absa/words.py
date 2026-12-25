"""Word-level tags for the neural tagger.

The browser has no subword offsets, so both sides cut text into words with the same rule, tokenize
word by word, and tag the first piece of each word. Evidence quotes are then exact character ranges.
"""
import re
import unicodedata

from . import data

# Letters with their combining marks, digits and underscore; any other visible character stands alone.
_WORD = re.compile(r"[\w\u0300-\u036f]+|[^\w\s\u0300-\u036f]")

ASPECTS = data.PHONE_ASPECTS + ("MATERIAL",)
LABELS = ["O"] + [f"{p}-{a}#{s}" for a in ASPECTS for s in data.SENTIMENTS for p in "BI"]
INDEX = {label: i for i, label in enumerate(LABELS)}


def split(text):
    return [(m.start(), m.end()) for m in _WORD.finditer(text)]


def normalize(word):
    return unicodedata.normalize("NFC", word)


def tags(text, spans):
    """One label id per word. Where spans overlap, the shorter one wins."""
    words = split(text)
    out = [0] * len(words)
    for start, end, aspect, sentiment in sorted(spans, key=lambda s: s[0] - s[1]):
        inside = [i for i, (a, b) in enumerate(words) if a >= start and b <= end]
        for n, i in enumerate(inside):
            out[i] = INDEX[f"{'B' if n == 0 else 'I'}-{aspect}#{sentiment}"]
    return words, out


def decode(words, label_ids):
    """Spans [start, end, aspect, sentiment] from one label id per word. A stray I- opens a span."""
    out, open_pair = [], None
    for (start, end), i in zip(words, label_ids):
        if i == 0:
            open_pair = None
            continue
        prefix, pair = LABELS[i].split("-", 1)
        if prefix == "I" and pair == open_pair:
            out[-1][1] = end
        else:
            out.append([start, end, *pair.split("#")])
            open_pair = pair
    return out
