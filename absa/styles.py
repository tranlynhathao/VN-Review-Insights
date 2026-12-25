"""Rewrite reviews the way people often type them, moving the labelled spans with the text.

These are rule-made variants of dev reviews, not text collected from people.
"""
import random

from .lexicon import strip_accents

TEENCODE = {
    "không": "ko", "được": "đc", "điện": "đ", "thoại": "t", "mình": "mk", "với": "vs", "cũng": "cx",
    "bình": "bt", "thường": "thg", "nhân": "nv", "rồi": "r", "quá": "wa", "vậy": "v", "giờ": "h",
}
EMOJI = ("😄", "😡", "👍", "😢", "❤️")


def _words(text):
    out, start = [], None
    for i, c in enumerate(text + " "):
        if c.isalnum():
            start = i if start is None else start
        elif start is not None:
            out.append((start, i))
            start = None
    return out


def _rewrite(record, edits):
    """edits: sorted, non-overlapping (start, end, replacement)."""
    text, pieces, last, shifts = record["text"], [], 0, []
    for start, end, new in edits:
        pieces += [text[last:start], new]
        shifts.append((start, end, len(new) - (end - start)))
        last = end
    pieces.append(text[last:])

    def move(pos):
        return pos + sum(d for _, end, d in shifts if end <= pos)

    spans = [[move(a), move(b), x, y] for a, b, x, y in record["spans"]]
    return {"id": record["id"], "text": "".join(pieces), "spans": spans}


def degrade(record, style, seed):
    if style == "as_written":
        return record
    text, rng = record["text"], random.Random(f"{style}-{seed}")
    if style == "no_accents":
        return {"id": record["id"], "text": strip_accents(text), "spans": record["spans"]}
    edits = []
    for start, end in _words(text):
        word = text[start:end]
        if style == "teencode" and word.lower() in TEENCODE:
            edits.append((start, end, TEENCODE[word.lower()]))
        elif style == "typos" and len(word) > 2 and rng.random() < 0.15:
            i = rng.randrange(len(word) - 1)
            new = rng.choice((word[:i] + word[i + 1] + word[i] + word[i + 2:],  # swap
                              word[:i] + word[i + 1:],  # drop
                              word[:i + 1] + word[i] + word[i + 1:]))  # repeat
            edits.append((start, end, new))
    out = _rewrite(record, edits)
    if style == "teencode" and rng.random() < 0.3:
        out["text"] += " " + rng.choice(EMOJI)
    return out
