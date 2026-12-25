"""TF-IDF with linear classifiers, one per aspect and sentiment pair, applied clause by clause."""
import unicodedata

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_union

from . import metrics
from .text import clauses, merge_adjacent

GRID = (1.0, 4.0, 16.0)


def clean(text):
    return unicodedata.normalize("NFC", text).lower()


def units(record):
    """Clauses of a training review with the pairs whose span covers them.

    A span belongs to a clause when they share at least half of the shorter of the two.
    """
    out = []
    for start, end in clauses(record["text"]):
        pairs = set()
        for a, b, aspect, sentiment in record["spans"]:
            shared = min(end, b) - max(start, a)
            if shared > 0 and shared >= 0.5 * min(end - start, b - a):
                pairs.add((aspect, sentiment))
        out.append(((start, end), pairs))
    return out


class ClauseModel:
    def __init__(self, c, words=None, chars=None):
        self.c = c
        self.features = make_union(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=words, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b"),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=chars, sublinear_tf=True))

    def fit(self, records):
        texts, labels = [], []
        for r in records:
            for (start, end), pairs in units(r):
                texts.append(clean(r["text"][start:end]))
                labels.append(pairs)
        x = self.features.fit_transform(texts)
        self.pairs = sorted(set().union(*labels))
        self.models = [
            LogisticRegression(C=self.c, solver="liblinear", max_iter=1000).fit(x, np.array([p in y for y in labels]))
            for p in self.pairs]
        return self

    def predict(self, records):
        parts = [(i, s) for i, r in enumerate(records) for s in clauses(r["text"])]
        out = [[] for _ in records]
        if parts:
            x = self.features.transform([clean(records[i]["text"][a:b]) for i, (a, b) in parts])
            prob = np.stack([m.predict_proba(x)[:, 1] for m in self.models], axis=1)
            for (i, (a, b)), row in zip(parts, prob):
                best = {}
                for (aspect, sentiment), p in zip(self.pairs, row):
                    if p >= 0.5 and p > best.get(aspect, (0, ""))[0]:
                        best[aspect] = (p, sentiment)
                out[i] += [[a, b, aspect, sentiment] for aspect, (_, sentiment) in best.items()]
        return [merge_adjacent(r["text"], spans) for r, spans in zip(records, out)]


def choose_c(train, aspects, folds=3):
    """Pick C by cross-validation inside the training split, on pair micro F1."""
    order = np.random.default_rng(0).permutation(len(train))
    scores = {}
    for c in GRID:
        values = []
        for fold in range(folds):
            held = set(order[fold::folds].tolist())
            model = ClauseModel(c).fit([r for i, r in enumerate(train) if i not in held])
            part = [train[i] for i in sorted(held)]
            t = metrics.table([r["spans"] for r in part], model.predict(part), "pair", aspects)
            values.append(metrics.score(t, samples=10)["micro"]["f1"])
        scores[c] = float(np.mean(values))
    return max(scores, key=scores.get), {str(c): round(v, 4) for c, v in scores.items()}
