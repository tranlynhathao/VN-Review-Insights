"""Scores with 95% bootstrap intervals over reviews.

Every score starts as a (reviews, classes, 3) table of true positives, false positives and false
negatives, so one resampling routine serves aspects, aspect and sentiment pairs, and text spans.
"""
import numpy as np


def _overlap(a, b):
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union else 0.0


def _span_counts(gold, pred, min_overlap):
    """One-to-one matching of spans with the same class, best overlap first."""
    candidates = sorted(
        ((_overlap(g, p), i, j) for i, g in enumerate(gold) for j, p in enumerate(pred)
         if g[2:] == p[2:] and _overlap(g, p) >= min_overlap),
        reverse=True)
    used_g, used_p = set(), set()
    for _, i, j in candidates:
        if i not in used_g and j not in used_p:
            used_g.add(i)
            used_p.add(j)
    return len(used_g), len(pred) - len(used_p), len(gold) - len(used_g)


def table(gold, pred, level, aspects):
    """gold and pred: one list of [start, end, aspect, sentiment] per review."""
    assert len(gold) == len(pred)
    keep = set(aspects)
    sentiments = ("positive", "neutral", "negative")
    classes = list(aspects) if level == "aspect" else [(a, s) for a in aspects for s in sentiments]
    index = {c: i for i, c in enumerate(classes)}
    out = np.zeros((len(gold), len(classes), 3), dtype=np.int32)
    for n, (g, p) in enumerate(zip(gold, pred)):
        g = [x for x in g if x[2] in keep]
        p = [x for x in p if x[2] in keep]
        if level in ("aspect", "pair"):
            name = (lambda x: x[2]) if level == "aspect" else (lambda x: (x[2], x[3]))
            gs, ps = {name(x) for x in g}, {name(x) for x in p}
            for c in gs | ps:
                out[n, index[c], 0 if c in gs and c in ps else 1 if c in ps else 2] += 1
        else:
            min_overlap = 1.0 if level == "span_exact" else 0.5
            for c in {(x[2], x[3]) for x in g + p}:
                out[n, index[c]] += _span_counts(
                    [x for x in g if (x[2], x[3]) == c], [x for x in p if (x[2], x[3]) == c], min_overlap)
    return out


def _f1(counts):
    """counts: (..., classes, 3) -> micro F1, macro F1 over classes present in gold or prediction."""
    tp, fp, fn = counts[..., 0], counts[..., 1], counts[..., 2]
    micro_den = 2 * tp.sum(-1) + fp.sum(-1) + fn.sum(-1)
    micro = np.divide(2 * tp.sum(-1), micro_den, out=np.zeros_like(micro_den, float), where=micro_den > 0)
    den = 2 * tp + fp + fn
    per_class = np.divide(2 * tp, den, out=np.zeros_like(den, float), where=den > 0)
    present = (den > 0).sum(-1)
    macro = np.divide(per_class.sum(-1), present, out=np.zeros_like(present, float), where=present > 0)
    return micro, macro


def _weights(n, samples, seed):
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=samples).astype(np.float32)


def _resample(t, weights):
    return (weights @ t.reshape(len(t), -1).astype(np.float32)).reshape(len(weights), *t.shape[1:])


def score(t, samples=2000, seed=0):
    micro, macro = _f1(t.sum(0))
    b_micro, b_macro = _f1(_resample(t, _weights(len(t), samples, seed)))

    def pack(value, boot):
        low, high = np.percentile(boot, [2.5, 97.5])
        return {"f1": round(float(value), 4), "ci95": [round(float(low), 4), round(float(high), 4)]}

    return {"micro": pack(micro, b_micro), "macro": pack(macro, b_macro)}


def difference(a, b, samples=2000, seed=0):
    """Paired bootstrap of F1(a) - F1(b) on the same reviews."""
    assert a.shape == b.shape
    weights = _weights(len(a), samples, seed)
    out = {}
    for name, i in (("micro", 0), ("macro", 1)):
        delta = _f1(_resample(a, weights))[i] - _f1(_resample(b, weights))[i]
        low, high = np.percentile(delta, [2.5, 97.5])
        out[name] = {"difference": round(float(_f1(a.sum(0))[i] - _f1(b.sum(0))[i]), 4),
                     "ci95": [round(float(low), 4), round(float(high), 4)]}
    return out


LEVELS = ("aspect", "pair", "span_overlap", "span_exact")


def evaluate(records, predictions, aspects, samples=2000):
    gold = [r["spans"] for r in records]
    return {level: score(table(gold, predictions, level, aspects), samples) for level in LEVELS}
