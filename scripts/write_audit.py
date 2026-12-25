"""Record one pass over 50 sampled training reviews per corpus (ids and verdicts only, no review text)."""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from absa import data  # noqa: E402

# Sample index -> problem found. Every index not listed was judged correct.
FINDINGS = {
    "phone": {
        2: ("wrong_label", "one neutral span covers both praise and an overheating complaint"),
        15: ("missed_opinion", "clear overall praise has no label"),
        25: ("wrong_label", "market segment labelled as an opinion on price"),
        36: ("wrong_label", "storage capacity labelled DESIGN instead of STORAGE"),
        44: ("wrong_label", "advice to update the software labelled as praise for performance"),
    },
    "clothing": {
        3: ("wrong_label", "'colour is correct' labelled negative"),
        10: ("wrong_label", "praise for the fabric labelled GENERAL instead of MATERIAL"),
        12: ("wrong_label", "'worth the price' labelled GENERAL instead of PRICE"),
        16: ("missed_opinion", "opinion on the fabric has no label"),
        33: ("wrong_label", "'not as described' labelled neutral"),
        34: ("missed_opinion", "opinions on fabric and colour have no label"),
    },
}


def wilson(k, n, z=1.96):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(centre - half, 3), round(centre + half, 3)]


report = {"method": "one pass over 50 sampled reviews per dataset (fixed seed, training split), not checked a second time"}
for domain, found in FINDINGS.items():
    with open(data.ROOT / "prepared" / domain / "audit_50.jsonl", encoding="utf-8") as f:
        ids = [json.loads(line)["id"] for line in f]
    wrong = sum(kind == "wrong_label" for kind, _ in found.values())
    report[domain] = {
        "reviews_sampled": len(ids),
        "with_wrong_label": wrong,
        "with_missed_opinion": len(found) - wrong,
        "share_with_any_problem": round(len(found) / len(ids), 3),
        "share_with_any_problem_ci95": wilson(len(found), len(ids)),
        "findings": [{"id": ids[i], "kind": k, "note": n} for i, (k, n) in sorted(found.items())],
        "sample_ids": ids,
    }
Path(__file__).resolve().parents[1].joinpath("eval/label_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
for d in FINDINGS:
    print(d, {k: v for k, v in report[d].items() if k not in ("findings", "sample_ids")})
