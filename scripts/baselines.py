"""Keyword and TF-IDF baselines on the monitoring (dev) splits. The test splits are never read here."""
import json
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from absa import data, lexicon, metrics, tfidf  # noqa: E402
from absa.styles import degrade  # noqa: E402
from llm_baseline import compare, llm_sample  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)  # scikit-learn 1.10 renames C
REPO = Path(__file__).resolve().parents[1]
ASPECTS = {"phone": data.PHONE_ASPECTS, "clothing": ("MATERIAL", "DESIGN", "PRICE", "SER&ACC", "GENERAL")}


def main():
    train = {d: data.load_split(d, "train") for d in ASPECTS}
    dev = {d: data.load_split(d, "dev") for d in ASPECTS}
    report = {"split": "dev", "interval": "95% bootstrap over reviews, 2000 resamples", "in_domain": {}, "cross_domain": {}, "writing_styles": {}}
    models = {}
    for domain, aspects in ASPECTS.items():
        c, cv = tfidf.choose_c(train[domain], aspects)
        models[domain] = tfidf.ClauseModel(c).fit(train[domain])
        methods = {
            "keywords": lambda rows, a=aspects: [lexicon.predict(r["text"], a) for r in rows],
            "tfidf": models[domain].predict,
        }
        predictions = {name: f(dev[domain]) for name, f in methods.items()}
        report["in_domain"][domain] = {name: metrics.evaluate(dev[domain], p, aspects) for name, p in predictions.items()}
        report["in_domain"][domain]["tfidf"]["chosen_C"] = c
        report["in_domain"][domain]["tfidf"]["cv_pair_micro_f1_by_C"] = cv
        gold = [r["spans"] for r in dev[domain]]
        report["in_domain"][domain]["tfidf_minus_keywords_pair"] = metrics.difference(
            metrics.table(gold, predictions["tfidf"], "pair", aspects),
            metrics.table(gold, predictions["keywords"], "pair", aspects))
        report["writing_styles"][domain] = {}
        for style in ("as_written", "no_accents", "teencode", "typos"):
            rows = [degrade(r, style, i) for i, r in enumerate(dev[domain])]
            report["writing_styles"][domain][style] = {
                name: {k: v for k, v in metrics.evaluate(rows, f(rows), aspects).items() if k in ("aspect", "pair")}
                for name, f in methods.items()}
    for source, target in (("phone", "clothing"), ("clothing", "phone")):
        shared = data.SHARED_ASPECTS
        report["cross_domain"][f"{source}_to_{target}"] = {
            "aspects_scored": shared,
            "tfidf": metrics.evaluate(dev[target], models[source].predict(dev[target]), shared),
            "tfidf_trained_on_target": metrics.evaluate(dev[target], models[target].predict(dev[target]), shared),
        }
    # The zero-shot model is slow, so it was scored on 100 phone reviews. Same reviews here (same draw as llm_baseline.py).
    sample = llm_sample(dev["phone"])
    found = models["phone"].predict(sample)
    report["phone_llm_sample"] = {"reviews": len(sample), "zero_shot_prompt": "one instruction, no worked examples",
                                  "tfidf": metrics.evaluate(sample, found, ASPECTS["phone"]),
                                  "tfidf_minus_zero_shot": compare(sample, found)}
    report["reviews"] = {d: len(v) for d, v in dev.items()}
    (REPO / "eval/baselines_dev.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for domain in ASPECTS:
        for name in ("keywords", "tfidf"):
            m = report["in_domain"][domain][name]
            print(domain, name, {level: (m[level]["micro"]["f1"], m[level]["macro"]["f1"]) for level in metrics.LEVELS})
    for name, m in report["cross_domain"].items():
        print(name, "pair micro", m["tfidf"]["pair"]["micro"], "same-domain", m["tfidf_trained_on_target"]["pair"]["micro"])
    for domain, styles in report["writing_styles"].items():
        print(domain, {s: {n: v["pair"]["micro"]["f1"] for n, v in m.items()} for s, m in styles.items()})


if __name__ == "__main__":
    main()
