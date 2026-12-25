"""Run the whole plan in one process: two timing pilots, then one run per backbone and five more.

    W01_OUT=<folder> python run.py    (on the GPU host, inside the unpacked folder)
    W01_SMOKE=1 python run.py         (rehearsal: a few reviews and steps, CPU)

Every finished run is copied to W01_OUT and listed in ready.txt as "<name> <kind>". Running it again
skips the runs already there with the same settings. Folders and log lines carry codes only.
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SMOKE = bool(os.environ.get("W01_SMOKE"))

# What Colab already had on 2026-12-23 (Python 3.13, torch 2.14.1), so this should install nothing.
PINS = ["transformers==5.27.1", "sentencepiece>=0.2.2"]
NAMES = {"d1": "phone", "d2": "clothing"}
BOTH = ["d1", "d2"]
STOP_BELOW = 0.50
BACKBONES = json.loads((HERE / "backbones.json").read_text()) if (HERE / "backbones.json").exists() else {}


def output_folder(env):
    """Where finished runs go. There is no default on the host: its disk disappears with the session."""
    if env.get("W01_OUT"):
        return Path(env["W01_OUT"]).resolve()
    if env.get("W01_SMOKE"):
        return HERE / "out"
    sys.exit("W01_OUT is not set: name the folder that finished runs are copied to. Nothing was done.")


def install(run=subprocess.run):
    code = run([sys.executable, "-m", "pip", "install", "-q", *PINS]).returncode
    if code:
        sys.exit(f"package install failed (code {code}); nothing was trained")


def fetch_model(code):
    """The pinned files of one backbone under models/<code>, so no path on the host names it."""
    local = HERE / "models" / code
    if not (local / "config.json").exists():
        from huggingface_hub import list_repo_files, snapshot_download

        repo, revision = BACKBONES[code]["repo"], BACKBONES[code]["revision"]
        # One copy of the weights, not every format the repository holds.
        weights = "model.safetensors" if "model.safetensors" in list_repo_files(repo, revision=revision) else "pytorch_model.bin"
        snapshot_download(repo, revision=revision, local_dir=local, allow_patterns=[weights, "*.json", "*.txt", "*.model"])
    # A tokenizer converted beforehand: reading *.model here needs protobuf and sentencepiece releases that fit each other.
    if (HERE / "tokenizers" / code).is_dir():
        shutil.copytree(HERE / "tokenizers" / code, local, dirs_exist_ok=True)


def check_tokenizers():
    """Open every tokenizer before the first training step, so a file that cannot be read costs seconds."""
    from transformers import AutoTokenizer

    for code in BACKBONES:
        fetch_model(code)
        AutoTokenizer.from_pretrained(HERE / "models" / code)


def train_once(model, argv):
    fetch_model(model)
    import train  # after the pinned packages are in place

    train.main(argv)


def best_f1(history):
    return max(e["selection_pair_micro_f1"] for e in history["epochs"])


def seconds_per_step(history):
    values = [e["step_seconds"] for e in history["epochs"] if e.get("step_seconds")] if history else []
    return sum(values) / len(values) if values else float("nan")


class Chain:
    def __init__(self, out, work, smoke, trainer=train_once):
        self.out, self.work, self.smoke, self.trainer = out, work, smoke, trainer
        out.mkdir(parents=True, exist_ok=True)

    def say(self, *parts):
        line = time.strftime("%H:%M:%S ") + " ".join(str(p) for p in parts)
        print(line, flush=True)
        with open(self.out / "log.txt", "a") as f:
            f.write(line + "\n")

    def ready(self, name, kind):
        path = self.out / "ready.txt"
        lines = path.read_text().splitlines() if path.exists() else []
        lines = [line for line in lines if line.split()[0] != name] + [f"{name} {kind}"]
        path.with_suffix(".part").write_text("".join(line + "\n" for line in lines))
        path.with_suffix(".part").replace(path)

    def run(self, name, model, domains, *extra, epochs=5, weights=True):
        """One training run. Returns its history, or None if it failed and the plan can go on without it."""
        settings = [model, *domains, "epochs", str(1 if self.smoke else epochs), *extra,
                    *(["--limit", "16", "--steps", "2"] if self.smoke else [])]
        kept = self.out / name
        for marker in ("DONE", "FAILED"):
            path = kept / marker
            if not path.exists():
                continue
            if json.loads(path.read_text())["settings"] != settings:
                self.say(name, "was made with other settings; running it again")
                path.unlink()
            elif marker == "DONE":
                self.say(name, "already done")
                return json.loads((kept / "history.json").read_text())
            else:
                self.say(name, "already failed, not repeated")
                return None
        work = self.work / name
        work.mkdir(parents=True, exist_ok=True)
        wanted = work / "settings.json"
        if wanted.exists() and json.loads(wanted.read_text()) != settings:
            (work / "state.pt").unlink(missing_ok=True)  # a saved state of another run of this name
        wanted.write_text(json.dumps(settings))
        self.say(name, "starts")
        flags = settings[settings.index("epochs") + 2:]
        kept.mkdir(parents=True, exist_ok=True)
        try:
            self.trainer(model, ["--model", model, "--domains", *[NAMES[d] for d in domains], "--out", str(work),
                                 "--epochs", settings[settings.index("epochs") + 1], *flags])
        except Exception as error:
            # A loss that is not a number fails any run. Other errors only pass for a model that is there to compare.
            if not isinstance(error, FloatingPointError) and BACKBONES[model]["may_be_published"]:
                raise
            (kept / "FAILED").write_text(json.dumps({"settings": settings, "reason": str(error), "error": type(error).__name__}) + "\n")
            (work / "state.pt").unlink(missing_ok=True)
            self.ready(name, "logs")
            self.say(name, "FAILED:", error)
            return None
        history = json.loads((work / "history.json").read_text())
        if weights:
            shutil.copytree(work / "best", kept / "best", dirs_exist_ok=True)
        shutil.copy2(work / "history.json", kept / "history.json")
        state = work / "state.pt"
        if state.exists():
            self.say(name, f"resume file was {state.stat().st_size / 1e6:.0f} MB")
            state.unlink()  # 0.6 to 2 GB per run; the finished model is already in the output folder
        (kept / "DONE").write_text(json.dumps({"settings": settings}) + "\n")
        self.ready(name, "final-model" if weights else "metrics")
        self.say(name, "saved, best dev F1", round(best_f1(history), 4))
        return history

    def plan(self):
        # Pilot 1: a 6-layer encoder for one full epoch, for the speed and a first sanity score.
        six = self.run("p6", "m1", ["d1"], epochs=1, weights=False)
        if six is None:
            sys.exit(self.stop("the first pilot gave a loss that is not a number"))
        # Pilot 2: a 12-layer encoder for 60 steps, for the speed only.
        twelve = self.run("p12", "m2", BOTH, *([] if self.smoke else ["--steps", "60"]), epochs=1, weights=False)
        fast, slow = seconds_per_step(six), seconds_per_step(twelve)
        steps = 5 * (399 * len(BACKBONES) + 243 + 156 + 399 * 3)  # about 399 per epoch for both sets
        self.say(f"seconds per step: 6 layers {fast:.3f}, 12 layers {slow:.3f}; "
                 f"about {steps * max(fast, slow) / 3600:.1f} h of training at the slower rate, plus scoring")
        if best_f1(six) < (0.0 if self.smoke else STOP_BELOW):
            sys.exit(self.stop(f"F1 after one epoch is {best_f1(six):.4f}, below {STOP_BELOW}"))

        # Stage 1: every backbone on both sets, seed 0.
        first = {m: self.run(f"{m}-d12-s0", m, BOTH) for m in BACKBONES}
        scores = {m: best_f1(h) for m, h in first.items() if h}
        allowed = [m for m in scores if BACKBONES[m]["may_be_published"]]
        if not allowed:
            sys.exit(self.stop("no publishable backbone finished"))
        top = max(scores[m] for m in allowed)
        chosen = min((m for m in allowed if top - scores[m] < 0.01), key=lambda m: BACKBONES[m]["int8_megabytes"])
        self.say("chosen:", chosen, "from", {m: round(s, 4) for m, s in scores.items()})
        (self.out / "chosen.json").write_text(json.dumps({"chosen": chosen, "dev_f1": scores}) + "\n")

        # Stage 2: five more runs of the chosen backbone only.
        self.run(f"{chosen}-d1-s0", chosen, ["d1"])
        self.run(f"{chosen}-d2-s0", chosen, ["d2"])
        self.run(f"{chosen}-plain-s0", chosen, BOTH, "--no-augment")
        self.run(f"{chosen}-d12-s1", chosen, BOTH, "--seed", "1")
        self.run(f"{chosen}-d12-s2", chosen, BOTH, "--seed", "2")
        self.say("all runs done")

    def stop(self, why):
        self.say("stop:", why)
        return 1


def main():
    out = output_folder(os.environ)
    # Read by lib/data.py and transformers, which are only imported when the first run starts.
    os.environ["B1_DATA"] = str(HERE / "data")
    os.environ["B1_FOLDERS"] = json.dumps({"phone": "d1", "clothing": "d2"})
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    sys.path.insert(0, str(HERE))
    print("finished runs go to", out, flush=True)
    if not SMOKE:
        install()
    chain = Chain(out, HERE / "work", SMOKE)
    frozen = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    (out / "environment.txt").write_text(f"python {sys.version}\n{frozen}")
    check_tokenizers()
    chain.plan()


if __name__ == "__main__":
    main()
