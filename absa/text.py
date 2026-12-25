"""Cut a review into clauses, keeping character offsets."""
import re

# Punctuation, line breaks, emoji and contrast words end a clause. A dot or comma between digits does not.
_BREAK = re.compile(
    r"(?:(?<!\d)[.,]|[.,](?!\d)|[!?;\n…+•]|[\U0001F300-\U0001FAFF\u2600-\u27BF]|:\)+|=\)+|\^\^"
    r"|\b(?:nhưng|nhung|tuy nhiên|mà|còn|tuy|song)\b)+",
    re.IGNORECASE)


def clauses(text):
    out, last = [], 0
    for m in list(_BREAK.finditer(text)) + [None]:
        start, end = last, m.start() if m else len(text)
        if m:
            last = m.end()
        while start < end and not text[start].isalnum():
            start += 1
        while end > start and not text[end - 1].isalnum():
            end -= 1
        if start < end:
            out.append((start, end))
    return out


def merge_adjacent(text, spans):
    """Join neighbouring clauses that got the same aspect and sentiment."""
    out = []
    for start, end, aspect, sentiment in sorted(spans, key=lambda s: (s[2], s[3], s[0])):
        prev = out[-1] if out else None
        if prev and prev[2:] == [aspect, sentiment] and not any(c.isalnum() for c in text[prev[1]:start]):
            prev[1] = end
        else:
            out.append([start, end, aspect, sentiment])
    return sorted(out)
