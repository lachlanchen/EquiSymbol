"""Invented records only. No held pictures, words or labels."""

from collections import Counter
from copy import deepcopy

import numpy as np
import pytest

from research.question_contrast import grade, recount, statistics as stats


def test_complete_only():
    for text, options, expected in [
        ("１２", ["12"], (True, True, False)),
        ("Straße", ["s", "STRASSE"], (True, False, False)),
        ("Ａ ×\tＢ", ["A × B"], (True, True, False)),
        ("4.0", ["4"], (False, False, False)),
        ("ﻣﺎ", ["ما"], (True, True, False)),
        ("私。", ["私"], (False, False, False)),
        ("門", ["门"], (False, False, False)),
        ("文", ["文"], (True, True, True)),
    ]:
        assert tuple(grade.match(text, options, "complete").values()) == expected
        assert recount.compare_text(text, options, True) == expected
        for status in ("invalid", "cap", "input_error", "unknown_glyph"):
            assert not any(grade.match(text, [text], status).values())


def draws():
    turns, replies, labels = [], {}, {}
    for lang in ("DE", "AR", "TH"):
        for src in range(5):
            img = str(src) if src == 2 else lang + str(src)
            n = 1 if src == 0 else 2 + (lang == "DE" and src == 4)
            for i in range(n):
                t = dict(
                    key=f"{lang}/{src}/{i}",
                    lang=lang,
                    source=img,
                    sha=str(i),
                    first=i if i < 2 else None,
                    paired=n > 1 and i < 2,
                    donor=2 if src < 2 else None,
                )
                a = "same" if src == 4 else str(i)
                labels[t["key"]] = [a]
                case = {}
                for name in set(stats.CONTROL + stats.PRIMARY):
                    if src >= 2 and name not in stats.PRIMARY:
                        continue
                    word = (
                        a
                        if name == "paint_picture" or name == "ink_typed"
                        else str(1 - i)
                    )
                    if name == "answer_picture" and (src == 0 or lang == "AR"):
                        word = a
                    missing = name == "paint_typed" and src == 1
                    case[name] = dict(
                        text=word,
                        stop="close" if not missing else "cap",
                        status="complete" if not missing else "cap",
                        steps=2,
                        fragment=False,
                        unidentified=False,
                        visible=word,
                        raw=word,
                    )
                turns.append(t)
                replies[t["key"]] = case
    return list(grade.join(turns, replies, labels))


def test_pair_controls_and_recount():
    rows = draws()
    langs = ("TH", "AR", "DE")
    panels = dict(stats.panels(rows, langs))
    assert len(panels) == 6
    assert panels == dict(stats.panels(rows[::-1], sorted(langs)))
    results = {}
    for k, v in panels.items():
        recount.verify_clusters(v, rows, k)
        val = results[k] = stats.calculate(v, draws=601)
        n, d = recount.resample(v, val, draws=601)
        assert n > 0 and d < 1.0e-12
    assert results["question"]["denominator"] == len(rows) == 28
    assert results["pair"]["denominator"] == 12
    assert results["pair"]["hits"]["paint_picture"] == 12
    assert results["different"]["denominator"] == 9
    assert results["control_question"]["denominator"] == 9
    assert panels["question"]["shared"] == 1 and results["pair"]["joint"]["draws"] > 0
    assert results["control_question"]["hits"]["paint_typed"] == 0
    assert results["control_pair"]["macro"]["comparisons"][
        "paint_exchange-paint_picture"
    ]["ci"] == [-1, -1]
    assert (
        results["question"]["macro"]["values"]["answer_picture"]
        != results["question"]["pooled"]["answer_picture"]
    )
    counts = grade.detail(rows)
    assert counts["views"]["index_picture"]["all"]["reciprocal_confusions"] == 9
    assert stats.decision(results)["checks"]["intact_over_exchange"]
    bad = deepcopy(results["question"])
    bad["macro"]["comparisons"]["paint_picture-ink_picture"]["ci"][0] -= 0.01
    with pytest.raises(ArithmeticError):
        recount.resample(panels["question"], bad, draws=601)


def test_no_zero_imputation():
    rows = draws()
    results = {
        k: stats.calculate(v, draws=17)
        for k, v in stats.panels(rows, ("TH", "AR", "DE", "VI"))
    }
    assert results["question"]["absent"] == ["VI"]
    assert results["question"]["macro"]["values"]["paint_picture"] == 1.0
    assert not any(stats.decision(results)["checks"].values())
    partial = rows[:2]
    with pytest.raises(ValueError):
        stats.vectors(partial, ("DE",), pair=True)


def test_no_inference_when_release_is_damaged(monkeypatch):
    def bad(pin):
        raise ValueError("missing transfer proof")

    monkeypatch.setattr(grade.s, "begin", lambda name: None)
    monkeypatch.setattr(grade.seal, "all_images", bad)
    monkeypatch.setattr(grade, "references", lambda *a: pytest.fail("target opened"))
    with pytest.raises(ValueError, match="missing transfer"):
        grade.main("broken")


def test_resampling_uses_one_weight_per_photo():
    matrix = np.array([[3, 0], [13, 4], [7, 7]], dtype=np.int64)
    k = 777
    rng = np.random.default_rng(1)
    weights = rng.integers(3, size=(k, 3))
    expected = np.array(
        [sum(v * matrix[i] for i, v in Counter(x).items()) for x in weights]
    )
    rng = np.random.default_rng(1)
    assert np.array_equal(stats.sums(matrix, rng, k), expected)
