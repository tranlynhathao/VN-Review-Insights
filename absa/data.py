"""Load the span-labelled review corpora into one record format with leak-free splits."""
import hashlib
import json
import os
import re
import unicodedata
from pathlib import Path

ROOT = Path(os.environ.get("B1_DATA", Path(__file__).resolve().parents[1] / "data"))
SPLITS = ("train", "dev", "test")
SENTIMENTS = ("positive", "neutral", "negative")

PHONE_ASPECTS = ("BATTERY", "CAMERA", "SCREEN", "PERFORMANCE", "STORAGE", "FEATURES", "DESIGN", "PRICE", "SER&ACC", "GENERAL")
# Aspects that exist in both guidelines, used for the change-of-domain score.
CLOTHING_TO_PHONE = {"DESIGN": "DESIGN", "PRICE": "PRICE", "SERVICE": "SER&ACC", "GENERAL": "GENERAL", "MATERIAL": "MATERIAL"}
SHARED_ASPECTS = ("DESIGN", "PRICE", "SER&ACC", "GENERAL")


def key(text):
    """Grouping key: two reviews that differ only in case, accents, spacing or punctuation share it."""
    t = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r"[\W_]+", " ", t).strip()


def snap(text, start, end):
    """Clamp to the text and widen to whole words."""
    start, end = max(0, start), min(len(text), end)
    while 0 < start < len(text) and text[start - 1].isalnum() and text[start].isalnum():
        start -= 1
    while 0 < end < len(text) and text[end - 1].isalnum() and text[end].isalnum():
        end += 1
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def record(domain, split, index, text, spans):
    out = []
    for start, end, label in spans:
        aspect, sentiment = label.split("#")
        aspect = aspect.upper()
        if domain == "clothing":
            aspect = CLOTHING_TO_PHONE[aspect]
        sentiment = sentiment.lower()
        assert sentiment in SENTIMENTS, label
        start, end = snap(text, start, end)
        if start < end:
            out.append([start, end, aspect, sentiment])
    return {"id": f"{domain}-{split}-{index}", "text": text, "spans": sorted(out)}


def load_phone(split, root=ROOT):
    path = root / "raw/visd4sa/x/data" / f"{split}.jsonl"
    with open(path, encoding="utf-8") as f:
        return [record("phone", split, i, r["text"], r["labels"]) for i, r in enumerate(map(json.loads, f))]


def load_clothing(split, root=ROOT):
    with open(root / "raw/viclo/x" / f"{split}_data.json", encoding="utf-8") as f:
        return [record("clothing", split, i, r["comment"], r["aspect-sentiment"]) for i, r in enumerate(json.load(f))]


def dedupe(splits):
    """Keep each review group once. The most protected split wins: test, then dev, then train.

    Test is never filtered against train or dev; a repeated review inside test is kept once.
    """
    seen, out = set(), {}
    for name in ("test", "dev", "train"):
        kept = []
        for r in splits[name]:
            k = key(r["text"])
            if k and k not in seen:
                seen.add(k)
                kept.append(r)
        out[name] = kept
    return out


def conflicts(records):
    """Review groups that appear more than once with different aspect and sentiment pairs."""
    groups = {}
    for r in records:
        groups.setdefault(key(r["text"]), []).append(frozenset((a, s) for _, _, a, s in r["spans"]))
    repeated = {k: v for k, v in groups.items() if len(v) > 1}
    return len(repeated), sum(len(set(v)) > 1 for v in repeated.values())


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_split(domain, split, root=ROOT):
    """Read the prepared (deduplicated) split written by scripts/prepare_data.py."""
    folder = json.loads(os.environ.get("B1_FOLDERS", "{}")).get(domain, domain)  # neutral names on a shared host
    with open(root / "prepared" / folder / f"{split}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]
