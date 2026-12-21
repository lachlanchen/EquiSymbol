import numpy as np
import pytest
from research.ink_prediction import recount as r, assess as a


def test_vote():
    for n, score in enumerate([0, 3, 6, 9] + [10] * 7):
        answers = ["C"] * n + ["B"] * (10 - n)
        assert r.fraction_counts(str.casefold, answers, "c") == (n, score)
    assert r.fraction_counts(str.casefold, [""] * 10, None) == (0, 0)
    with pytest.raises(ValueError):
        r.fraction_counts(str.casefold, ["a"], "a")


def test_photo_boot():
    rng = np.random.default_rng(34)
    rows = []
    raw = []
    for i in range(25):
        photo = i % 8 if i % 5 else 10
        cols = rng.choice([0, 3, 6, 9, 10], 8)
        raw.append((photo, cols.tolist(), True))
        scores = {}
        for (arm, v), t in zip(a.KEYS, cols.tolist(), strict=True):
            scores.setdefault(arm, {})[v] = dict(
                primary=t / 10,
                mmf=t / 10,
                stop="stop",
                usable=True,
                unreadable=False,
                blank=False,
                decisions=2,
                glyphs=3,
                visible=str(t),
            )
        rows.append(dict(photo=photo, scores=scores))
    report = a.summary(rows)
    check = r.test_table(raw, report)
    assert check["photos"] == 9 and check["comparisons"] == 16
    report["paired"]["ink/photograph-typed"]["mean"] += 0.001
    with pytest.raises(AssertionError):
        r.test_table(raw, report)
