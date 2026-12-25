"""Fine-tune a small encoder to tag aspect and sentiment spans. Reads train and dev only.

Smoke test on CPU:
    python scripts/train.py --model distilbert --domains phone --out <dir> --device cpu --limit 32 --steps 4
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from absa import data, metrics, neural, words  # noqa: E402
from absa.neural import ASPECTS, encode  # noqa: E402
from absa.styles import degrade  # noqa: E402

# Name -> Hub repository and pinned revision. On the GPU host the names are codes and the files sit in models/.
BACKBONES = json.loads((HERE / "backbones.json").read_text())


def batch(items, pad, device):
    ids, mask, tags = neural.pad_batch(items, pad)
    return tuple(torch.from_numpy(x).to(device) for x in (ids, mask, tags))


@torch.no_grad()
def predict(model, tokenizer, records, device, cache, size=32):
    model.eval()

    def logits(ids, mask):
        ids, mask = (torch.from_numpy(x).to(device) for x in (ids, mask))
        return model(input_ids=ids, attention_mask=mask).logits.float().cpu().numpy()

    return neural.predict(logits, tokenizer, records, cache, size)


def augment(record, rng):
    """Half of the reviews stay as written; the rest lose accents, get short forms or typos."""
    style = rng.choices(("as_written", "no_accents", "teencode", "typos"), weights=(5, 2, 1.5, 1.5))[0]
    return degrade(record, style, rng.random())


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=sorted(BACKBONES))
    p.add_argument("--domains", required=True, nargs="+", choices=sorted(ASPECTS))
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--limit", type=int, help="smoke test: use this many reviews per split")
    p.add_argument("--steps", type=int, help="smoke test: stop each epoch after this many steps")
    args = p.parse_args(argv)
    config = {k: getattr(args, k) for k in ("model", "domains", "epochs", "batch", "lr", "seed", "no_augment", "limit", "steps")}

    args.out.mkdir(parents=True, exist_ok=True)
    state = args.out / "state.pt"
    if state.exists():  # refuse to continue a run made with other settings, e.g. a timing pilot
        conflicts = neural.resume_conflicts(torch.load(state, map_location="cpu", weights_only=True).get("config", {}), config)
        if conflicts:
            sys.exit(f"{state} belongs to a different run (differs in: {', '.join(conflicts)}). Use another --out.")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    local = HERE / "models" / args.model
    source, pin = (local, {}) if local.is_dir() else (BACKBONES[args.model]["repo"], {"revision": BACKBONES[args.model]["revision"]})
    tokenizer = AutoTokenizer.from_pretrained(source, **pin)
    # float32 whatever the checkpoint holds: the loss scaler cannot unscale half-precision gradients.
    model = AutoModelForTokenClassification.from_pretrained(
        source, **pin, dtype=torch.float32, num_labels=len(words.LABELS),
        id2label=dict(enumerate(words.LABELS)), label2id=words.INDEX).to(args.device)

    train = [r for d in args.domains for r in data.load_split(d, "train")[:args.limit]]
    dev = {d: data.load_split(d, "dev")[:args.limit] for d in ASPECTS}
    cache = {}

    per_epoch = math.ceil(sum(len(encode(tokenizer, r["text"], [], cache)[1]) for r in train) / args.batch)
    total = per_epoch * args.epochs
    decay = [p for n, p in model.named_parameters() if p.ndim > 1]
    plain = [p for n, p in model.named_parameters() if p.ndim <= 1]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": plain, "weight_decay": 0}], lr=args.lr)
    warmup = max(1, total // 10)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / warmup, max(0.0, (total - s) / max(1, total - warmup))))
    scaler = torch.amp.GradScaler(enabled=args.device == "cuda")

    history, start_epoch, best = [], 0, -1.0
    if state.exists():  # resume after a lost session
        saved = torch.load(state, map_location=args.device, weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        history, start_epoch, best = saved["history"], saved["epoch"] + 1, saved["best"]
        rng.setstate(saved["rng"])
        print("resumed after epoch", saved["epoch"])

    for epoch in range(start_epoch, args.epochs):
        began, losses, marks = time.time(), [], []
        rows = train if args.no_augment else [augment(r, rng) for r in train]
        windows = [w for r in rows for w in encode(tokenizer, r["text"], r["spans"], cache)[1]]
        rng.shuffle(windows)
        model.train()
        for step, at in enumerate(range(0, len(windows), args.batch)):
            if args.steps and step >= args.steps:
                break
            ids, mask, tags = batch(windows[at:at + args.batch], neural.specials(tokenizer)[2], args.device)
            with torch.autocast(args.device, enabled=args.device == "cuda"):
                loss = model(input_ids=ids, attention_mask=mask, labels=tags).loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            optimizer.zero_grad(set_to_none=True)
            losses.append(loss.item())
            marks.append(time.time())
            if not math.isfinite(losses[-1]):
                raise FloatingPointError(f"loss is {losses[-1]} at epoch {epoch}, step {step}")
        trained = time.time() - began

        steady = marks[min(5, len(marks) // 2):]  # the first steps pay for warm-up
        step_seconds = round((steady[-1] - steady[0]) / (len(steady) - 1), 4) if len(steady) > 1 else None

        scores = {d: metrics.evaluate(dev[d], predict(model, tokenizer, dev[d], args.device, cache),
                                      neural.scored_aspects(d, args.domains), samples=200)
                  for d in ASPECTS}
        # Model selection looks only at the dev reviews of the domains that were trained on.
        chosen = sum(scores[d]["pair"]["micro"]["f1"] for d in args.domains) / len(args.domains)
        history.append({"epoch": epoch, "loss": round(sum(losses) / len(losses), 4), "train_seconds": round(trained, 1),
                        "steps": len(losses), "step_seconds": step_seconds,
                        "peak_gpu_gigabytes": round(torch.cuda.max_memory_allocated() / 1e9, 2) if args.device == "cuda" else None,
                        "selection_pair_micro_f1": chosen, "dev": scores})
        print(json.dumps({k: history[-1][k] for k in ("epoch", "loss", "train_seconds", "steps", "step_seconds", "selection_pair_micro_f1")}))
        if chosen > best:
            best = chosen
            model.save_pretrained(args.out / "best")
            tokenizer.save_pretrained(args.out / "best")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict(),
                    "history": history, "epoch": epoch, "best": best, "rng": rng.getstate(), "config": config}, state.with_suffix(".tmp"))
        state.with_suffix(".tmp").replace(state)
        (args.out / "history.json").write_text(json.dumps({
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, 
            "parameters": sum(p.numel() for p in model.parameters()), "epochs": history}, indent=2) + "\n")


if __name__ == "__main__":
    main()
