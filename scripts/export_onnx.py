"""Export a trained tagger to ONNX with 8-bit weights and check it against PyTorch.

    python scripts/export_onnx.py <dir>/best <out-dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForTokenClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from absa import neural, words  # noqa: E402


class Logits(torch.nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, input_ids, attention_mask):
        return self.inner(input_ids=input_ids, attention_mask=attention_mask).logits


def export(source, out):
    source, out = Path(source), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model = AutoModelForTokenClassification.from_pretrained(source, attn_implementation="eager").eval()
    tokenizer = AutoTokenizer.from_pretrained(source)

    text = "pin trâu nhưng camera hơi mờ , giao hàng nhanh"
    ids = torch.tensor([tokenizer.encode(text)])
    mask = torch.ones_like(ids)
    full = out / "model.full.onnx"
    torch.onnx.export(Logits(model).eval(), (ids, mask), str(full), dynamo=False, opset_version=17,
                      input_names=["input_ids", "attention_mask"], output_names=["logits"],
                      dynamic_axes={n: {0: "batch", 1: "length"} for n in ("input_ids", "attention_mask", "logits")})
    small = out / "model.int8.onnx"
    quantize_dynamic(str(full), str(small), weight_type=QuantType.QInt8, per_channel=True)

    feed = {"input_ids": ids.numpy(), "attention_mask": mask.numpy()}
    with torch.no_grad():
        want = model(input_ids=ids, attention_mask=mask).logits.numpy()
    report = {}
    for name, path in (("float32", full), ("int8", small)):
        got = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, feed)[0]
        report[name] = {"megabytes": round(path.stat().st_size / 1e6, 1),
                        "max_logit_difference": round(float(np.abs(got - want).max()), 4),
                        "same_labels": round(float((got.argmax(-1) == want.argmax(-1)).mean()), 4)}
    tokenizer.save_pretrained(out)
    first, last, pad = neural.specials(tokenizer)
    (out / "tagger.json").write_text(json.dumps({"first": first, "last": last, "pad": pad, "unknown": tokenizer.unk_token_id,
                                                 "maxPieces": neural.MAX_PIECES, "labels": words.LABELS}) + "\n")
    (out / "export.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    print(json.dumps(export(sys.argv[1], sys.argv[2])))
