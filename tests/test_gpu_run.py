"""The branches of the host script that a rehearsal does not reach, with a fake trainer. No torch needed."""
import importlib.util
import json
import math
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("host_run", Path(__file__).resolve().parents[1] / "scripts/gpu/run.py")
host = importlib.util.module_from_spec(spec)
spec.loader.exec_module(host)

MODELS = {m: {"may_be_published": m != "m3", "int8_megabytes": size}
          for m, size in zip(("m1", "m2", "m3", "m4"), (135, 134, 98, 142))}
F1 = {"m1": 0.80, "m2": 0.805, "m3": 0.90, "m4": 0.83}


def fake_trainer(f1=F1, broken=(), calls=None):
    def train(model, argv):
        out = Path(argv[argv.index("--out") + 1])
        if calls is not None:
            calls.append(out.name)
        if out.name in broken:
            raise FloatingPointError("loss is nan at epoch 0, step 3")
        (out / "best").mkdir(parents=True, exist_ok=True)
        (out / "best/model.safetensors").write_text("w")
        (out / "state.pt").write_text("s")
        history = {"epochs": [{"selection_pair_micro_f1": f1[model], "step_seconds": 0.25}]}
        (out / "history.json").write_text(json.dumps(history))

    return train


@pytest.fixture
def chain(tmp_path, monkeypatch):
    monkeypatch.setattr(host, "BACKBONES", MODELS)
    return lambda smoke=False, **kw: host.Chain(tmp_path / "out", tmp_path / "work", smoke, fake_trainer(**kw))


def log(c):
    return (c.out / "log.txt").read_text()


def test_the_host_script_needs_a_place_for_its_results():
    with pytest.raises(SystemExit, match="W01_OUT is not set"):
        host.output_folder({})
    assert host.output_folder({"W01_SMOKE": "1"}).name == "out"
    assert host.output_folder({"W01_OUT": "/x/y"}) == Path("/x/y")


def test_a_low_score_after_the_first_pilot_stops_everything(chain):
    calls = []
    c = chain(f1=dict(F1, m1=0.31), calls=calls)
    with pytest.raises(SystemExit):
        c.plan()
    assert calls == ["p6", "p12"]
    assert "stop: F1 after one epoch is 0.3100, below 0.5" in log(c)


def test_a_loss_that_is_not_a_number_fails_one_backbone_and_goes_on(chain):
    calls = []
    c = chain(broken=("m4-d12-s0",), calls=calls)
    c.plan()
    assert "m4-d12-s0 FAILED: loss is nan" in log(c)
    assert json.loads((c.out / "m4-d12-s0/FAILED").read_text())["reason"].startswith("loss is nan")
    assert not (c.out / "m4-d12-s0/DONE").exists()
    assert "chosen: m2 " in log(c)  # m3 may not be published, m4 failed, m1 and m2 are within 0.01
    assert calls[-5:] == ["m2-d1-s0", "m2-d2-s0", "m2-plain-s0", "m2-d12-s1", "m2-d12-s2"]
    assert "m4-d12-s0 logs" in (c.out / "ready.txt").read_text()
    assert "all runs done" in log(c)


def test_a_nan_in_the_first_pilot_stops(chain):
    c = chain(broken=("p6",))
    with pytest.raises(SystemExit):
        c.plan()
    assert "stop: the first pilot" in log(c)


def test_finished_runs_are_skipped_only_with_the_same_settings(chain):
    chain(smoke=True).plan()
    calls = []
    chain(smoke=False, calls=calls).plan()  # rehearsal results must not stand in for real runs
    assert len(calls) == 11
    calls.clear()
    c = chain(smoke=False, calls=calls)
    c.plan()
    assert calls == []
    assert not list(c.work.glob("*/state.pt"))
    assert math.isclose(host.seconds_per_step(json.loads((c.out / "p6/history.json").read_text())), 0.25)
    assert "p6 metrics" in (c.out / "ready.txt").read_text() and not (c.out / "p6/best").exists()


def test_folders_and_log_lines_carry_codes_only(chain):
    c = chain()
    c.plan()
    text = log(c) + " ".join(p.name for p in c.out.iterdir()) + (c.out / "ready.txt").read_text()
    for word in ("phone", "clothing", "distilbert", "electra", "visobert", "mmbert", "aspect", "sentiment"):
        assert word not in text.lower()


def test_the_install_step_passes_the_pins_and_stops_on_failure():
    seen = []

    class Result:
        def __init__(self, code):
            self.returncode = code

    host.install(run=lambda cmd: (seen.append(cmd), Result(0))[1])
    assert seen[0][1:5] == ["-m", "pip", "install", "-q"] and seen[0][5:] == host.PINS
    with pytest.raises(SystemExit, match="package install failed"):
        host.install(run=lambda cmd: Result(1))


def test_another_error_stops_the_plan_unless_the_model_is_only_there_to_compare(chain):
    def trainer(bad):
        good = fake_trainer()

        def train(model, argv):
            if Path(argv[argv.index("--out") + 1]).name == f"{bad}-d12-s0":
                raise ValueError("the tokenizer file cannot be read")
            good(model, argv)

        return train

    c = chain()
    c.trainer = trainer("m3")
    c.plan()
    assert "m3-d12-s0 FAILED: the tokenizer file cannot be read" in log(c) and "all runs done" in log(c)
    assert json.loads((c.out / "m3-d12-s0/FAILED").read_text())["error"] == "ValueError"


def test_an_error_of_a_model_that_may_be_published_is_not_passed_over(chain):
    def broken(model, argv):
        raise ValueError("the tokenizer file cannot be read")

    c = chain()
    c.trainer = broken
    with pytest.raises(ValueError):
        c.plan()
