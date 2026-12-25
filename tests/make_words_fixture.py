"""Write tests/words.json: how Python cuts the sample texts, for the browser code to match."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from absa import words  # noqa: E402

TEXTS = [
    "Pin trâu, máy mượt lắm!!! 😍👍",
    "ship lâu vl... 10/10 :)))",
    "Vải_đẹp 100% cotton—giá 250k (rẻ)",
    "máy nóng   \n pin tụt nhanh",
    "a\u0300o đe\u0323p, m² ½ giá",
]


def utf16(text, i):
    return len(text[:i].encode("utf-16-le")) // 2


rows = [{"text": t, "words": [[utf16(t, a), utf16(t, b)] for a, b in words.split(t)]} for t in TEXTS]
Path(__file__).with_name("words.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
