"""Open the test splits once and score every method chosen on dev.

    python scripts/final_eval.py --neural both=<dir>/onnx/model.int8.onnx ... --llm-sample 100

Order of work, so that a crash costs nothing: load every model and try it on dev, fit the
baselines, save the plan, predict the test reviews into a cache, and only when every prediction
exists compute the scores and write eval/final_test.json. Until that file is written no score has
been shown, and the same command continues from the cache. A different set of models is refused.
"""
import argparse
import hashlib
import json
import random
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import llm_baseline  # noqa: E402
from absa import data, lexicon, metrics, neural, tfidf  # noqa: E402
from absa.neural import ASPECTS  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
REPO = HERE.parent
OUT = REPO / "eval/final_test.json"


def cached(path, compute):
    """compute() once; later calls read the file. The file appears only when complete."""
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    value = compute()
    part = path.with_suffix(".part")
    part.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    part.replace(path)
    return value


def paired(rows, a, b, aspects):
    gold = [r["spans"] for r in rows]
    return {level: metrics.difference(metrics.table(gold, a, level, aspects), metrics.table(gold, b, level, aspects))
            for level in metrics.LEVELS}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--neural", nargs="+", required=True, metavar="DOMAINS=MODEL.onnx", help="DOMAINS is phone, clothing or both, optionally with a suffix after a dot")
    p.add_argument("--llm-sample", type=int, default=100, help="test reviews per domain for the zero-shot model, 0 to leave it out")
    args = p.parse_args(argv)
    if OUT.exists():
        sys.exit(f"{OUT} exists: the test splits have already been scored.")

    models, hashes = {}, {}
    for item in args.neural:
        name, path = item.split("=", 1)
        models[name] = neural.OnnxModel(Path(path))
        hashes[name] = data.sha256(Path(path))
        models[name](data.load_split("phone", "dev")[:3])  # fail here, not after test is read
    if args.llm_sample:
        llm_baseline.run(data.load_split("phone", "dev")[:1], ASPECTS["phone"])
    training = {d: data.load_split(d, "train") for d in ASPECTS}
    chosen_c = json.loads((REPO / "eval/baselines_dev.json").read_text())["in_domain"]
    linear = {d: tfidf.ClauseModel(chosen_c[d]["tfidf"]["chosen_C"]).fit(training[d]) for d in ASPECTS}

    cache = data.ROOT / "final"
    cache.mkdir(parents=True, exist_ok=True)
    plan = {"neural": hashes, "llm_sample": args.llm_sample, "llm_model": llm_baseline.MODEL}
    if cached(cache / "plan.json", lambda: plan) != plan:
        sys.exit(f"{cache / 'plan.json'} names other models. The test run started with those; use the same command.")

    test = {d: data.load_split(d, "test") for d in ASPECTS}
    predictions, samples = {}, {}
    for domain, aspects in ASPECTS.items():
        rows = test[domain]
        other = next(d for d in ASPECTS if d != domain)
        methods = {
            "keywords": lambda: [lexicon.predict(r["text"], aspects) for r in rows],
            "tfidf_same_domain": lambda: linear[domain].predict(rows),
            "tfidf_other_domain": lambda: linear[other].predict(rows),
            **{f"neural_{name}": (lambda m=m: m(rows)) for name, m in models.items()},
        }
        predictions[domain] = {name: cached(cache / f"{domain}-{name}.json", f) for name, f in methods.items()}
        if args.llm_sample:
            picked = random.Random(0).sample(range(len(rows)), min(args.llm_sample, len(rows)))
            # One file per review, so a lost server costs one answer.
            answers = [cached(cache / f"{domain}-llm-{i}.json", lambda i=i: llm_baseline.run([rows[i]], aspects)[0][0]) for i in picked]
            samples[domain] = (picked, answers)

    report = {"split": "test", "reviews": {d: len(v) for d, v in test.items()}, "model_sha256": hashes,
              "zero_shot_prompt": "one instruction, no worked examples", "scores": {}, "differences": {}, "zero_shot": {}}
    for domain, aspects in ASPECTS.items():
        rows = test[domain]
        other = next(d for d in ASPECTS if d != domain)

        def judged(name, domain=domain, aspects=aspects, other=other):
            foreign = name == "tfidf_other_domain" or name.split(".")[0] == f"neural_{other}"
            return data.SHARED_ASPECTS if foreign else aspects

        report["scores"][domain] = {n: metrics.evaluate(rows, pred, judged(n)) for n, pred in predictions[domain].items()}
        own = [n for n in predictions[domain] if n.startswith("neural_") and judged(n) == aspects]
        report["differences"][domain] = {
            f"{n} - tfidf": paired(rows, predictions[domain][n], predictions[domain]["tfidf_same_domain"], aspects) for n in own}
        if args.llm_sample:
            picked, answers = samples[domain]
            few = [rows[i] for i in picked]
            report["zero_shot"][domain] = {"reviews": len(few), "scores": metrics.evaluate(few, answers, aspects), "differences": {
                f"{n} - zero_shot": paired(few, [predictions[domain][n][i] for i in picked], answers, aspects)
                for n in own + ["tfidf_same_domain"]}}
    part = OUT.with_suffix(".part")
    part.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    part.replace(OUT)
    print("written", OUT)


if __name__ == "__main__":
    main()
