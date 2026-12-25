"""Two limits of the data, measured on CPU. Writes eval/ceiling.json.

1. Each word carries one tag, so overlapping labels cannot all be expressed. Turning the true dev
   labels into tags and back gives the best score any tagger of this design can reach.
2. Reviews that are nearly, not exactly, the same across splits. Only texts are compared.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from absa import data, metrics, words  # noqa: E402
from absa.neural import ASPECTS  # noqa: E402

THRESHOLD = 0.8


def near(left, right, vectorizer):
    """How many reviews of `left` have a neighbour in `right` with Jaccard of character 5-grams >= THRESHOLD."""
    a = vectorizer.transform(left).astype(np.float32)
    b = vectorizer.transform(right).astype(np.float32)
    size_a, size_b = np.asarray(a.sum(1)).ravel(), np.asarray(b.sum(1)).ravel()
    count = 0
    for at in range(0, a.shape[0], 500):
        shared = (a[at:at + 500] @ b.T).tocoo()
        jaccard = shared.data / (size_a[at + shared.row] + size_b[shared.col] - shared.data)
        count += len(set(shared.row[jaccard >= THRESHOLD].tolist()))
    return count


def main():
    report = {"near_duplicate": f"Jaccard of character 5-grams of the accent-free text >= {THRESHOLD}", "domains": {}}
    for domain, aspects in ASPECTS.items():
        dev = data.load_split(domain, "dev")
        round_trip = [words.decode(*words.tags(r["text"], r["spans"])) for r in dev]
        scores = metrics.evaluate(dev, round_trip, aspects)
        texts = {s: [data.key(r["text"]) for r in data.load_split(domain, s)] for s in data.SPLITS}
        vectorizer = CountVectorizer(analyzer="char", ngram_range=(5, 5), binary=True).fit(texts["train"] + texts["dev"] + texts["test"])
        report["domains"][domain] = {
            "tagging_ceiling_on_dev": {level: scores[level]["micro"]["f1"] for level in metrics.LEVELS},
            "near_duplicates": {
                "dev_reviews_near_a_train_review": [near(texts["dev"], texts["train"], vectorizer), len(texts["dev"])],
                "test_reviews_near_a_train_review": [near(texts["test"], texts["train"], vectorizer), len(texts["test"])],
                "test_reviews_near_a_dev_review": [near(texts["test"], texts["dev"], vectorizer), len(texts["test"])]}}
        print(domain, json.dumps(report["domains"][domain]))
    (REPO / "eval/ceiling.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
