"""Words the tagger met in at least 10 training reviews, for the page's check of odd lines (web/lib/known.js).

    python scripts/known_words.py            write web/data/words.json
    python scripts/known_words.py --score    also count what the rule refuses, into eval/odd_lines.json

eval/odd_lines.tsv holds 72 made-up lines that are not reviews of a product. The rule was chosen on its "choose" lines and
on development reviews; the "final" lines and the test reviews were scored afterwards.
"""
import collections
import json
import subprocess
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from absa import words  # noqa: E402

LEAST = 10


def rows(domain, split):
    return [json.loads(line) for line in (ROOT / f"data/prepared/{domain}/{split}.jsonl").open()]


def spans_of(texts):
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    folder = ROOT / "web/models/tagger"
    session = ort.InferenceSession(b"".join(p.read_bytes() for p in sorted(folder.glob("model.int8.onnx.part*"))))
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    for text in texts:
        found, ids, first = words.split(text), [2], []
        for start, end in found:
            first.append(len(ids))
            ids += tokenizer.encode(words.normalize(text[start:end]), add_special_tokens=False).ids[:16] or [1]
        ids.append(3)
        logits = session.run(None, {"input_ids": np.array([ids]), "attention_mask": np.ones((1, len(ids)), int)})[0]
        yield words.decode(found, [int(i) for i in logits[0][first].argmax(-1)])


def refused(texts):
    """The page's own rule, run in Node."""
    code = "import{readFileSync as r}from'node:fs';import{odd,vocabulary}from'./web/lib/known.js';" \
           "const v=vocabulary(JSON.parse(r('web/data/words.json','utf8')).words);" \
           "console.log(JSON.stringify(JSON.parse(r(0,'utf8')).map(t=>odd(t,v))))"
    run = subprocess.run(["node", "--input-type=module", "-e", code], input=json.dumps(texts), capture_output=True, text=True, check=True, cwd=ROOT)
    return json.loads(run.stdout)


seen = collections.Counter()
for domain in ("phone", "clothing"):
    for row in rows(domain, "train"):
        seen.update({unicodedata.normalize("NFC", row["text"][a:b]).lower() for a, b in words.split(row["text"])})
known = sorted(w for w, n in seen.items() if n >= LEAST and any(c.isalpha() for c in w))
(ROOT / "web/data/words.json").write_text(json.dumps({"note": f"Words in at least {LEAST} training reviews.", "words": known}, ensure_ascii=False) + "\n")
print(len(known), "words")

if "--score" in sys.argv:
    out = {}
    lines = [line.split("\t") for line in (ROOT / "eval/odd_lines.tsv").read_text().splitlines()[1:]]
    for part in ("choose", "final"):
        texts = [text for p, _, text in lines if p == part]
        judged, away = [bool(s) for s in spans_of(texts)], refused(texts)
        out[part] = {"lines": len(texts), "judged_without_the_rule": sum(judged), "judged_with_the_rule": sum(j and not a for j, a in zip(judged, away)),
                     "still_judged": [t for t, j, a in zip(texts, judged, away) if j and not a]}
    for domain in ("phone", "clothing"):
        for split in ("dev", "test"):
            away = refused([r["text"] for r in rows(domain, split)])
            out[f"{domain}_{split}"] = {"reviews": len(away), "refused": sum(away)}
    (ROOT / "eval/odd_lines.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(out, ensure_ascii=False, indent=1))
