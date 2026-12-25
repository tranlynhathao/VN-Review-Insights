"""Deduplicate both corpora, write the prepared splits and the data report (eval/data.json)."""
import collections
import csv
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from absa import data  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SOURCES = {
    "phone": {
        "name": "UIT-ViSD4SA",
        "url": "https://github.com/kimkim00/UIT-ViSD4SA",
        "terms": "No licence file. The paper (arXiv 2110.07833) states the data is freely available for research purposes.",
        "archive": "raw/visd4sa/repo.tar.gz",
    },
    "clothing": {
        "name": "ViCloABSA",
        "url": "https://github.com/quochungvnu24/ViCloABSA",
        "terms": "README: published for research purposes only, not for commercial use.",
        "archive": "raw/viclo/repo.tar.gz",
    },
}


def comment_level_agreement(phone):
    """ViSFD labels the same phone reviews at comment level. Compare them with the span labels."""
    visfd = {}
    for split in ("Train", "Dev", "Test"):
        with open(data.ROOT / "raw/visfd/x" / f"{split}.csv", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                pairs = {(a, s.lower()) for a, s in re.findall(r"\{([^#}]+)#(\w+)\}", row["label"])}
                visfd[data.key(row["comment"])] = pairs
    matched = same = inter = union = 0
    for r in phone["train"]:
        other = visfd.get(data.key(r["text"]))
        if other is None:
            continue
        mine = {(a, s) for _, _, a, s in r["spans"]}
        matched += 1
        same += mine == other
        inter += len(mine & other)
        union += len(mine | other)
    return {"reviews_compared": matched, "identical_pair_sets": round(same / matched, 4), "pair_jaccard": round(inter / union, 4)}


def main():
    report = {}
    for domain, loader in (("phone", data.load_phone), ("clothing", data.load_clothing)):
        raw = {s: loader(s) for s in data.SPLITS}
        clean = data.dedupe(raw)
        everything = [r for s in data.SPLITS for r in raw[s]]
        groups, conflicting = data.conflicts(everything)
        keys = {s: {data.key(r["text"]) for r in raw[s]} for s in data.SPLITS}
        out = data.ROOT / "prepared" / domain
        out.mkdir(parents=True, exist_ok=True)
        for split, rows in clean.items():
            with open(out / f"{split}.jsonl", "w", encoding="utf-8") as f:
                f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        info = dict(SOURCES[domain])
        info["archive_sha256"] = data.sha256(data.ROOT / info.pop("archive"))
        report[domain] = info | {
            "reviews_published": {s: len(raw[s]) for s in data.SPLITS},
            "reviews_kept": {s: len(clean[s]) for s in data.SPLITS},
            "spans_kept": {s: sum(len(r["spans"]) for r in clean[s]) for s in ("train", "dev")},
            "review_groups_shared_between_splits": {
                "train_dev": len(keys["train"] & keys["dev"]),
                "train_test": len(keys["train"] & keys["test"]),
                "dev_test": len(keys["dev"] & keys["test"]),
            },
            "repeated_review_groups": groups,
            "repeated_groups_with_different_labels": conflicting,
            "pairs_in_train": dict(sorted(collections.Counter(f"{a}#{s}" for r in clean["train"] for _, _, a, s in r["spans"]).items())),
        }
        if domain == "phone":
            report[domain]["comment_level_agreement_with_visfd"] = comment_level_agreement(clean)
        # A fixed random sample of training reviews, to be read for label errors.
        audit = random.Random(20261224).sample(clean["train"], 50)
        with open(data.ROOT / "prepared" / domain / "audit_50.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in audit)
    (REPO / "eval").mkdir(exist_ok=True)
    (REPO / "eval/data.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for domain, r in report.items():
        print(domain, r["reviews_published"], "->", r["reviews_kept"], "conflicts", r["repeated_groups_with_different_labels"], r.get("comment_level_agreement_with_visfd", ""))


if __name__ == "__main__":
    main()
