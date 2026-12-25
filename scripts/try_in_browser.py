"""Put an exported tagger in web/models/dev, with what native ONNX Runtime reads on the same texts.

    python scripts/try_in_browser.py <onnx dir> [--weights model.full.onnx] [--dev N] [--native predictions.json]
    node tests/tagger.mjs
    python scripts/try_in_browser.py --score [--float32 eval/dev_neural.json RUN --out FILE]   # only after --dev

Without --dev the texts are the page's sample reviews. With --dev N they are N dev reviews of each
domain (0 for all), and --score then scores what the browser read against the dev labels: the page
runs other 8-bit kernels than Python, so its own output is what counts.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from absa import data, metrics, neural, tfidf  # noqa: E402

OUT = REPO / "web/models/dev"


def utf16(text, i):
    return len(text[:i].encode("utf-16-le")) // 2


def codepoint(text, i):
    return len(text.encode("utf-16-le")[: 2 * i].decode("utf-16-le"))


def score(out=None, float_report=None):
    """F1 of what the browser read, its paired difference from TF-IDF and its loss against float32."""
    gold = json.loads((OUT / "gold.json").read_text(encoding="utf-8"))
    read = json.loads((OUT / "browser.json").read_text(encoding="utf-8"))
    native = json.loads((OUT / "expected.json").read_text(encoding="utf-8"))
    chosen_c = json.loads((REPO / "eval/baselines_dev.json").read_text())["in_domain"]
    full = json.loads(Path(float_report[0]).read_text())["runs"][float_report[1]]["float32"] if float_report else None
    report = {"split": "dev", "model_sha256": data.sha256(OUT / "model.int8.onnx"),
              "model_bytes": (OUT / "model.int8.onnx").stat().st_size, "domains": {}}
    for domain in sorted({g["domain"] for g in gold}):
        at = [i for i, g in enumerate(gold) if g["domain"] == domain]
        rows = [gold[i] for i in at]
        aspects = neural.ASPECTS[domain]
        entry = report["domains"][domain] = {"reviews": len(rows)}
        spans = {}
        for who, found in (("browser", read), ("python", native)):
            spans[who] = [[[codepoint(native[i]["text"], a), codepoint(native[i]["text"], b), x, y]
                           for a, b, x, y in found[i]["spans"]] for i in at]
            entry[who] = metrics.evaluate(rows, spans[who], aspects)
            print(domain, len(rows), who, {level: entry[who][level]["micro"]["f1"] for level in ("pair", "span_overlap")})
        linear = tfidf.ClauseModel(chosen_c[domain]["tfidf"]["chosen_C"]).fit(data.load_split(domain, "train")).predict(rows)
        answers = [r["spans"] for r in rows]
        for level in ("pair", "span_overlap"):
            entry[f"tfidf_{level}_f1"] = metrics.evaluate(rows, linear, aspects)[level]["micro"]["f1"]
            entry[f"browser_minus_tfidf_{level}"] = metrics.difference(
                metrics.table(answers, spans["browser"], level, aspects), metrics.table(answers, linear, level, aspects))["micro"]
            print(domain, "tfidf", level, entry[f"tfidf_{level}_f1"], "browser - tfidf", entry[f"browser_minus_tfidf_{level}"])
        if full:
            entry["float32_minus_browser_pair"] = round(
                full["domains"][domain]["scores"]["as_written"]["pair"]["micro"]["f1"] - entry["browser"]["pair"]["micro"]["f1"], 4)
            print(domain, "float32 - browser (pair)", entry["float32_minus_browser_pair"])
    if out:
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("written", out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", nargs="?", type=Path)
    p.add_argument("--weights", default="model.int8.onnx")
    p.add_argument("--dev", type=int)
    p.add_argument("--native", type=Path, help="with --dev 0, the dev_eval.py predictions of the same export instead of reading again")
    p.add_argument("--score", action="store_true")
    p.add_argument("--out", type=Path, help="with --score, where to write the report")
    p.add_argument("--float32", nargs=2, metavar=("REPORT", "RUN"), help="with --score, the dev_eval.py report and run to compare with")
    args = p.parse_args()
    if args.score:
        return score(args.out, args.float32)
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.source / args.weights, OUT / "model.int8.onnx")  # the name the page loads
    for name in ("tagger.json", "tokenizer.json", "tokenizer_config.json"):
        shutil.copy2(args.source / name, OUT / name)
    subprocess.run(["node", str(REPO / "scripts/pack_model.mjs"), "tagger", str(OUT), "--folder", "models/dev",
                    "--out", "models/dev/engine.json"], check=True)

    if args.dev is None:
        texts = json.loads((REPO / "web/data/samples.json").read_text(encoding="utf-8"))["reviews"]
        texts.append("pin trâu, camera mờ. " * 80)  # longer than one window
    else:
        gold = [r | {"domain": d} for d in neural.ASPECTS for r in data.load_split(d, "dev")[: args.dev or None]]
        (OUT / "gold.json").write_text(json.dumps(gold, ensure_ascii=False) + "\n", encoding="utf-8")
        texts = [g["text"] for g in gold]
    if args.native:
        assert args.dev == 0 and args.weights == "model.int8.onnx", "saved predictions cover all of dev, in 8 bits"
        saved = json.loads(args.native.read_text(encoding="utf-8"))["int8"]["found"]
        spans = [found for d in neural.ASPECTS for found in saved[d]["as_written"]]
        assert len(spans) == len(texts)
    else:
        spans = neural.OnnxModel(OUT / "model.int8.onnx")([{"text": t} for t in texts])
    expected = [{"text": t, "spans": [[utf16(t, a), utf16(t, b), x, y] for a, b, x, y in found]} for t, found in zip(texts, spans)]
    (OUT / "expected.json").write_text(json.dumps(expected, ensure_ascii=False) + "\n", encoding="utf-8")
    print(len(texts), "texts,", sum(len(e["spans"]) for e in expected), "spans")


if __name__ == "__main__":
    main()
