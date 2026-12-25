"""Build the folder and zip sent to a GPU host: neutral names, code and train/dev reviews only.

    python scripts/make_gpu_package.py [--cut 64]     # --cut keeps N reviews per file, for a rehearsal
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

from huggingface_hub import file_exists
from transformers import AutoTokenizer

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from absa import data  # noqa: E402

MODULES = ("__init__", "data", "lexicon", "metrics", "neural", "styles", "text", "words")


def renamed(source):
    return source.read_text(encoding="utf-8").replace("from absa", "from lib")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cut", type=int)
    p.add_argument("--out", type=Path, default=data.ROOT / "w-01")
    args = p.parse_args()
    out = args.out
    if out.exists():
        sys.exit(f"{out} exists. Move it away first.")
    (out / "lib").mkdir(parents=True)
    for name in MODULES:
        source = REPO / "absa" / f"{name}.py"
        if source.exists():
            (out / "lib" / f"{name}.py").write_text(renamed(source), encoding="utf-8")
    (out / "train.py").write_text(renamed(REPO / "scripts/train.py"), encoding="utf-8")
    # The host sees codes; which code is which model is written down only in this repository.
    known = json.loads((REPO / "scripts/backbones.json").read_text())
    codes = {v["code"]: {k: v[k] for k in ("repo", "revision", "may_be_published", "int8_megabytes")} for v in known.values()}
    (out / "backbones.json").write_text(json.dumps(codes, indent=2) + "\n")
    shutil.copy2(REPO / "scripts/gpu/run.py", out / "run.py")
    for code, v in codes.items():
        if not file_exists(v["repo"], "tokenizer.json", revision=v["revision"]) and not file_exists(v["repo"], "vocab.txt", revision=v["revision"]):
            AutoTokenizer.from_pretrained(v["repo"], revision=v["revision"]).save_pretrained(out / "tokenizers" / code)
    for domain, folder in (("phone", "d1"), ("clothing", "d2")):
        (out / "data/prepared" / folder).mkdir(parents=True)
        for split in ("train", "dev"):  # never test
            lines = (data.ROOT / "prepared" / domain / f"{split}.jsonl").read_text(encoding="utf-8").splitlines(True)
            (out / "data/prepared" / folder / f"{split}.jsonl").write_text("".join(lines[:args.cut]), encoding="utf-8")
    sums = {str(f.relative_to(out)): hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(out.rglob("*")) if f.is_file()}
    (out / "SHA256.json").write_text(json.dumps(sums, indent=2) + "\n")
    archive = shutil.make_archive(str(out), "zip", out.parent, out.name)
    print(out, len(sums), "files;", archive, Path(archive).stat().st_size, "bytes; sha256", data.sha256(Path(archive)))


if __name__ == "__main__":
    main()
