"""Zero-shot baseline: a small open language model that is only told what to do, run locally with Ollama.

    OLLAMA_HOST=127.0.0.1:11500 python scripts/llm_baseline.py --domain phone --limit 100
"""
import argparse
import json
import os
import random
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from absa import data, metrics  # noqa: E402

MODEL = "qwen3:4b-instruct"  # Apache-2.0
ASPECTS = {"phone": data.PHONE_ASPECTS, "clothing": ("MATERIAL", "DESIGN", "PRICE", "SER&ACC", "GENERAL")}
MEANING = {
    "BATTERY": "pin và sạc", "CAMERA": "máy ảnh, chụp và quay", "SCREEN": "màn hình",
    "PERFORMANCE": "tốc độ, độ mượt, nhiệt độ, chơi game", "STORAGE": "bộ nhớ lưu trữ",
    "FEATURES": "vân tay, sóng, loa, phần mềm và tính năng khác", "DESIGN": "kiểu dáng, màu sắc, kích cỡ",
    "PRICE": "giá tiền", "SER&ACC": "người bán, giao hàng, đóng gói, bảo hành, phụ kiện",
    "GENERAL": "nhận xét chung về sản phẩm", "MATERIAL": "chất liệu, vải",
}


def prompt(aspects):
    listed = "\n".join(f"- {a}: {MEANING[a]}" for a in aspects)
    return (
        "Bạn đọc một đánh giá sản phẩm tiếng Việt. Liệt kê từng ý khen, chê hoặc trung lập.\n"
        f"Khía cạnh được phép:\n{listed}\n"
        'Trả về đúng JSON: {"items":[{"aspect":"...","sentiment":"positive|neutral|negative","quote":"đoạn chép nguyên văn từ đánh giá"}]}. '
        'Không có ý nào thì trả {"items":[]}.')


def parse(answer, text, aspects):
    spans = []
    try:
        items = json.loads(answer)["items"]
    except (ValueError, KeyError, TypeError):
        return None
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict) or item.get("aspect") not in aspects or item.get("sentiment") not in data.SENTIMENTS:
            continue
        quote = str(item.get("quote", "")).strip().lower()
        at = text.lower().find(quote) if quote else -1
        # A pair with a quote that is not in the review still counts as a pair, with an empty span.
        spans.append([max(at, 0), at + len(quote) if at >= 0 else 0, item["aspect"], item["sentiment"]])
    return spans


def ask(system, text):
    body = {"model": MODEL, "stream": False, "format": "json", "keep_alive": "5m",
            "options": {"temperature": 0, "seed": 0, "num_ctx": 4096, "num_predict": 600},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": text}]}
    host = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434")
    request = urllib.request.Request(f"http://{host}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)["message"]["content"]


def llm_sample(dev_phone, limit=100):
    """The fixed draw of phone dev reviews the zero-shot model was scored on."""
    return random.Random(0).sample(dev_phone, limit)


def saved_predictions(records):
    with open(data.ROOT / "prepared/phone/llm_predictions.json", encoding="utf-8") as f:
        saved = json.load(f)
    return [saved[r["id"]] for r in records]


def compare(records, predictions):
    """Paired difference from the zero-shot model on the same reviews, with a verdict that admits doubt."""
    gold, other = [r["spans"] for r in records], saved_predictions(records)
    out = {}
    for level in ("pair", "span_overlap"):
        d = metrics.difference(metrics.table(gold, predictions, level, ASPECTS["phone"]),
                               metrics.table(gold, other, level, ASPECTS["phone"]))["micro"]
        low, high = d["ci95"]
        d["verdict"] = "higher than zero-shot" if low > 0 else "lower than zero-shot" if high < 0 else "inconclusive"
        out[level] = d
    return out


def run(records, aspects):
    system = prompt(aspects)
    out, failed = [], 0
    for r in records:
        spans = parse(ask(system, r["text"]), r["text"], aspects)
        failed += spans is None
        out.append(spans or [])
    return out, failed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--domain", default="phone", choices=sorted(ASPECTS))
    p.add_argument("--limit", type=int, default=100)
    args = p.parse_args()
    dev = data.load_split(args.domain, "dev")
    records = llm_sample(dev, min(args.limit, len(dev)))
    began = time.time()
    predictions, failed = run(records, ASPECTS[args.domain])
    with open(data.ROOT / "prepared" / args.domain / "llm_predictions.json", "w", encoding="utf-8") as f:
        json.dump({r["id"]: p for r, p in zip(records, predictions)}, f)
    result = {"model": MODEL, "prompt": "one instruction, no worked examples", "split": "dev", "reviews": len(records), "answers_not_readable": failed,
              "seconds_per_review": round((time.time() - began) / len(records), 2), "hardware": "Apple M1, 16 GB",
              "scores": metrics.evaluate(records, predictions, ASPECTS[args.domain])}
    out = Path(__file__).resolve().parents[1] / f"eval/llm_dev_{args.domain}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("reviews", "answers_not_readable", "seconds_per_review")}),
          {level: result["scores"][level]["micro"] for level in metrics.LEVELS})


if __name__ == "__main__":
    main()
