"""Rules that protect the numbers: leak-free splits, span bookkeeping, scoring."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from absa import data, metrics, neural, styles, text, words  # noqa: E402


def rec(t, spans=()):
    return {"id": t, "text": t, "spans": [list(s) for s in spans]}


def test_key_ignores_case_accents_and_punctuation():
    assert data.key("Pin trâu, ĐẸP!!!") == data.key("pin trau dep")
    assert data.key("pin trâu") != data.key("pin yếu")


def test_dedupe_protects_test_then_dev():
    splits = {"train": [rec("Pin trâu"), rec("máy đẹp"), rec("may dep")], "dev": [rec("pin trau!"), rec("loa to")], "test": [rec("PIN TRÂU")]}
    clean = data.dedupe(splits)
    assert [r["text"] for r in clean["test"]] == ["PIN TRÂU"]
    assert [r["text"] for r in clean["dev"]] == ["loa to"]
    assert [r["text"] for r in clean["train"]] == ["máy đẹp"]


def test_conflicting_labels_are_counted():
    a = rec("pin trâu", [[0, 8, "BATTERY", "positive"]])
    b = rec("Pin trâu.", [[0, 8, "BATTERY", "negative"]])
    assert data.conflicts([a, b, rec("loa to")]) == (1, 1)


@pytest.mark.skipif(not (data.ROOT / "prepared").is_dir(), reason="prepared corpora are not in the repository")
@pytest.mark.parametrize("domain", ["phone", "clothing"])
def test_prepared_splits_do_not_share_reviews(domain):
    keys = {s: [data.key(r["text"]) for r in data.load_split(domain, s)] for s in data.SPLITS}
    for name, values in keys.items():
        assert len(values) == len(set(values)), name
    assert not set(keys["train"]) & set(keys["dev"])
    assert not set(keys["train"]) & set(keys["test"])
    assert not set(keys["dev"]) & set(keys["test"])


def test_snap_widens_to_words_and_clamps():
    t = "camera chụp đẹp"
    assert data.snap(t, 2, 9) == (0, 11)
    assert data.snap(t, 12, 99) == (12, 15)


def test_tags_round_trip():
    t = "Pin trâu, nhưng máy nóng."
    spans = [[0, 8, "BATTERY", "positive"], [16, 24, "PERFORMANCE", "negative"]]
    found, labels = words.tags(t, spans)
    assert words.decode(found, labels) == spans


@pytest.mark.parametrize("style", ["no_accents", "teencode", "typos"])
def test_rewritten_reviews_keep_spans_on_their_words(style):
    t = "Điện thoại không được mượt, nhân viên cũng bình thường"
    record = rec(t, [[0, 26, "PERFORMANCE", "negative"], [28, len(t), "SER&ACC", "neutral"]])
    for seed in range(30):
        out = styles.degrade(record, style, seed)
        (a, b, *_), (c, d, *_) = out["spans"]
        assert a == 0 and b < c and d <= len(out["text"])
        assert out["text"][b:c] == ", "


def test_clauses_split_on_contrast_but_not_inside_numbers():
    t = "pin 4.000 mAh trâu nhưng máy nóng"
    assert [t[a:b] for a, b in text.clauses(t)] == ["pin 4.000 mAh trâu", "máy nóng"]


def test_scores_on_a_case_with_a_known_answer():
    gold = [[[0, 8, "BATTERY", "positive"], [10, 20, "PRICE", "negative"]], []]
    pred = [[[0, 4, "BATTERY", "positive"], [10, 20, "PRICE", "positive"]], [[0, 3, "PRICE", "negative"]]]
    aspects = ("BATTERY", "PRICE")
    by_level = {level: metrics.score(metrics.table(gold, pred, level, aspects), samples=50)["micro"]["f1"] for level in metrics.LEVELS}
    # aspect: 2 right, 1 extra. pair: 1 right, 2 extra, 1 missed. span: exact 0; overlap 1 (half of the battery span).
    assert by_level == {"aspect": 0.8, "pair": 0.4, "span_overlap": 0.4, "span_exact": 0.0}


def test_a_model_is_scored_on_shared_aspects_in_a_domain_it_never_saw():
    assert neural.scored_aspects("clothing", ["phone"]) == data.SHARED_ASPECTS
    assert neural.scored_aspects("phone", ["clothing"]) == data.SHARED_ASPECTS
    assert "MATERIAL" in neural.scored_aspects("clothing", ["phone", "clothing"])
    assert "BATTERY" in neural.scored_aspects("phone", ["phone"])


def test_a_saved_run_is_only_continued_with_the_same_settings():
    pilot = {"model": "distilbert", "epochs": 1, "limit": None}
    assert neural.resume_conflicts(pilot, dict(pilot)) == []
    assert neural.resume_conflicts(pilot, pilot | {"epochs": 5}) == ["epochs"]
    assert neural.resume_conflicts({}, pilot)
