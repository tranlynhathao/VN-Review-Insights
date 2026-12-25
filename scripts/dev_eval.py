"""Score trained taggers on the monitoring splits, as exported: float32 and 8-bit ONNX.

    python scripts/dev_eval.py --run electra=<run dir> ... [--seeds a b c] [--rewrite-test with=a without=d]

A run directory is what train.py wrote (best/ and history.json). Writes eval/dev_neural.json.

With --work the exports go there instead of into the run directory: runs named in --keep get their own
folder, the others share one that is overwritten, and predictions are saved after every text style so a
stopped call resumes.

--full narrows the reading: runs named there are read in float32 and int8 on every text style, the
--rewrite-test pair also in float32 on every style, and every other run in float32 on the text as
written only. What is not read is left out of the report; its int8 file is still measured.
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from absa import data, metrics, neural, tfidf  # noqa: E402
from absa.neural import ASPECTS  # noqa: E402
from absa.styles import degrade  # noqa: E402
from llm_baseline import compare, llm_sample  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
REPO = HERE.parent
STYLES = ("as_written", "no_accents", "teencode", "typos")
FILES = {"float32": "model.full.onnx", "int8": "model.int8.onnx"}


def save(path, value):
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        part.write_text(json.dumps(value), encoding="utf-8")
        part.replace(path)


def rewritten(records, style):
    return [degrade(r, style, i) for i, r in enumerate(records)]


def pooled(by_style, gold_by_style, aspects):
    """Counts of the three rewritten versions, summed per review so the review stays the resampling unit."""
    return sum(metrics.table(gold_by_style[s], by_style[s], "pair", aspects) for s in STYLES[1:]).sum(1, keepdims=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", nargs="+", required=True, metavar="NAME=DIR")
    p.add_argument("--seeds", nargs=3, metavar="NAME", help="three runs that differ only in the seed")
    p.add_argument("--rewrite-test", nargs=2, metavar="NAME", help="the run with rewritten text, then the run without")
    p.add_argument("--work", type=Path, help="where to export and to keep predictions")
    p.add_argument("--keep", nargs="+", default=[], metavar="NAME", help="with --work, runs whose export is kept")
    p.add_argument("--full", nargs="+", metavar="NAME", help="without it every run is read in full")
    p.add_argument("--threads", type=int, default=4, help="ONNX Runtime threads")
    p.add_argument("--out", type=Path, default=REPO / "eval/dev_neural.json")
    args = p.parse_args()

    dev = {d: data.load_split(d, "dev") for d in ASPECTS}
    styled = {d: {s: rewritten(rows, s) for s in STYLES} for d, rows in dev.items()}
    chosen_c = json.loads((REPO / "eval/baselines_dev.json").read_text())["in_domain"]
    linear = {d: tfidf.ClauseModel(chosen_c[d]["tfidf"]["chosen_C"]).fit(data.load_split(d, "train")) for d in ASPECTS}
    linear_dev = {d: linear[d].predict(dev[d]) for d in ASPECTS}

    codes = {v["code"]: k for k, v in json.loads((HERE / "backbones.json").read_text()).items()}
    report = {"split": "dev", "runs": {}}
    kept = {}
    for item in args.run:
        name, folder = item.split("=", 1)
        folder = Path(folder)
        history = json.loads((folder / "history.json").read_text())
        trained = [d for d in ASPECTS if d in history["args"]["domains"]]  # a host run stores the same names
        run = report["runs"][name] = {"model": codes.get(history["args"]["model"], history["args"]["model"]), "trained_on": trained, "seed": history["args"]["seed"]}
        onnx = folder / "onnx" if args.work is None else args.work / "onnx" / (name if name in args.keep else "slot")
        saved = None if args.work is None else args.work / "predictions" / f"{name}.json"
        done = json.loads(saved.read_text(encoding="utf-8")) if saved and saved.exists() else {}
        full = args.full is None or name in args.full
        wanted = {"float32": STYLES if full or name in (args.rewrite_test or ()) else STYLES[:1],
                  "int8": STYLES if full else ()}
        missing = [(precision, d, s) for precision, styles in wanted.items() for d in ASPECTS for s in styles
                   if s not in done.get(precision, {}).get("found", {}).get(d, {})]
        if missing or "int8" not in done:
            # export.json is written last, so its absence means an export that was cut short.
            if onnx.name == "slot" or not (onnx / "export.json").exists():
                from export_onnx import export
                (onnx / "export.json").unlink(missing_ok=True)
                export(folder / "best", onnx)
            for precision, file in FILES.items():
                done.setdefault(precision, {"found": {}})["bytes"] = (onnx / file).stat().st_size
            save(saved, done)
        model, loaded = None, None
        for precision, domain, style in missing:
            if loaded != precision:
                model, loaded = neural.OnnxModel(onnx / FILES[precision], args.threads), precision
            done[precision]["found"].setdefault(domain, {})[style] = model(styled[domain][style])
            save(saved, done)
            print(name, precision, domain, style, "read", flush=True)
        model = None
        for precision in FILES:
            out = run[precision] = {"megabytes": round(done[precision]["bytes"] / 1e6, 1), "domains": None}
            if not wanted[precision]:
                continue
            out["domains"] = {}
            for domain in ASPECTS:
                aspects = neural.scored_aspects(domain, trained)
                found = {s: done[precision]["found"][domain][s] for s in wanted[precision]}
                if precision == "float32":
                    kept[name, domain] = found
                entry = out["domains"][domain] = {
                    "aspects_scored": list(aspects),
                    "scores": {s: metrics.evaluate(styled[domain][s], found[s], aspects) for s in found}}
                if domain in trained:
                    gold = [r["spans"] for r in dev[domain]]
                    entry["minus_tfidf"] = {
                        level: metrics.difference(metrics.table(gold, found["as_written"], level, aspects),
                                                  metrics.table(gold, linear_dev[domain], level, aspects))["micro"]
                        for level in ("pair", "span_overlap")}
            if "phone" in trained:
                sample = llm_sample(dev["phone"])
                at = {r["id"]: i for i, r in enumerate(dev["phone"])}
                read = done[precision]["found"]["phone"]["as_written"]
                out["same_100_reviews_as_llm"] = compare(sample, [read[at[r["id"]]] for r in sample])
        run["int8_pair_loss"] = None if not wanted["int8"] else {
            d: round(run["float32"]["domains"][d]["scores"]["as_written"]["pair"]["micro"]["f1"]
                     - run["int8"]["domains"][d]["scores"]["as_written"]["pair"]["micro"]["f1"], 4) for d in trained}
        print(name, {precision: {d: v["scores"]["as_written"]["pair"]["micro"]["f1"] for d, v in run[precision]["domains"].items()}
                     for precision in FILES if run[precision]["domains"]}, flush=True)

    if args.seeds:
        report["three_seeds"] = {}
        for d in ASPECTS:
            values = [report["runs"][n]["float32"]["domains"][d]["scores"]["as_written"] for n in args.seeds]
            report["three_seeds"][d] = {
                level: {"mean": round(float(np.mean([v[level]["micro"]["f1"] for v in values])), 4),
                        "sd": round(float(np.std([v[level]["micro"]["f1"] for v in values], ddof=1)), 4)}
                for level in ("pair", "span_overlap")}
    if args.rewrite_test:
        with_name, without_name = args.rewrite_test
        tables = {n: np.concatenate([pooled(kept[n, d], {s: [r["spans"] for r in styled[d][s]] for s in STYLES}, ASPECTS[d])
                                     for d in ASPECTS]) for n in args.rewrite_test}
        plain = {n: np.concatenate([metrics.table([r["spans"] for r in dev[d]], kept[n, d]["as_written"], "pair", ASPECTS[d]).sum(1, keepdims=True)
                                    for d in ASPECTS]) for n in args.rewrite_test}
        report["rewrite_test"] = {"with": with_name, "without": without_name,
                                  "rewritten_text_with_minus_without": metrics.difference(tables[with_name], tables[without_name])["micro"],
                                  "as_written_with_minus_without": metrics.difference(plain[with_name], plain[without_name])["micro"]}
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("written", args.out)


if __name__ == "__main__":
    main()
