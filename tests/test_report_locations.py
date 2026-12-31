"""Test physical scoring on overlapping boxes and displaced evidence without prediction."""

import itertools
import random
import numpy as np
import pytest
from research.visual_desk.nhc_score import align, summarize
from research.visual_desk.nhc_panel import clean, marks, VIEWS


def test_matching_counts_glyphs_once():
    assert sorted(align([(5, 5), (1, 5)], [(0, 0, 6, 10), (5, 0, 10, 10)])) == [
        (0, 1),
        (1, 0),
    ]
    assert len(align([(3, 5)], [(0, 1, 6, 8)] * 2)) == 1
    assert len(align([(8.5, 5)], [(0, 0, 6, 10)])) == 1
    assert not align([(8.6, 5)], [(0, 0, 6, 10)])
    assert not align([], [(0, 0, 6, 10)])


def test_short_matching_is_joint_optimum():
    rng = random.Random(7427)
    for _ in range(120):
        n, m = rng.randrange(1, 6), rng.randrange(1, 6)
        actual = [(rng.randrange(31), rng.randrange(12)) for _ in range(n)]
        target = [(x, 0, x + 7, 10) for x in (rng.randrange(31) for _ in range(m))]

        def score(pairs):
            total = 0
            for i, j in pairs:
                x, y = actual[i]
                left, t, r, b = target[j]
                assert left - 2.5 <= x <= r + 2.5 and t - 2.5 <= y <= b + 2.5
                total += (x - (left + r) / 2) ** 2 + (y - (t + b) / 2) ** 2
            return (-len(pairs), total)

        def opts():
            for sel in itertools.permutations(range(max(n, m)), min(n, m)):
                pairs = []
                for a, b in enumerate(sel):
                    i, j = (a, b) if n <= m else (b, a)
                    if target[j][0] - 2.5 <= actual[i][0] <= target[j][2] + 2.5:
                        pairs.append((i, j))
                yield score(pairs)

        assert score(align(actual, target)) == min(opts())


def test_address_wrap_and_ambiguity():
    cells = [
        (k, [i, 0, i + 1, 2]) if not k.isspace() else (k, None)
        for i, k in enumerate("Road\n    3. Road B")
    ]
    assert clean(" Road   ３. ") == "road 3"
    assert len(marks(cells, "Road 3")["boxes"]) == 5
    with pytest.raises(ValueError):
        marks(cells, "Road")
    assert clean("-3.45!") == "-3.45"


def test_both_accuracy_and_location_are_required():
    def trials(accurate):
        return [
            dict(
                view=v,
                exact=v != "other",
                hit=v == "both" and j < accurate,
                quote=True,
                located=j < accurate,
                seconds=1.0,
                folder="x",
            )
            for v in VIEWS
            for j in range(26)
        ]

    assert summarize(trials(13))["qualified"]
    assert not summarize(trials(12))["qualified"]
    full = trials(26)
    for q in full:
        q["exact"] = True
    drawn = summarize(full)
    assert not drawn["qualified"]
    assert np.allclose(drawn["paired"]["interval"], [0.0, 0.0])
