import numpy as np
import pytest
from equisymbol.visual_dialogue import visual_quote as v
from research.visual_quote import score as g


@pytest.mark.parametrize("grid", [(1, 1), (3, 2), (8, 6), (9, 13), (8, 17), (24, 36)])
def test_expected_random_capture(grid):
    size = (193, 107)
    boxes = [(1, 2, 7, 9)] * 3 + [(10, 3, 20, 13), (184, 20, 193, 107)]
    found = []
    h, w = grid
    dy, dx = min(h, 3), min(w, 7)
    for j in range(h - dy + 1):
        for i in range(w - dx + 1):
            win = v.bounds(size, grid, (i, j, i + dx, j + dy))
            c, n = g.capture(boxes, win)
            assert n == 42 + 100 + 9 * 87
            found.append(c / n)
    assert g.random_expectation(boxes, size, grid) == pytest.approx(np.mean(found))


def test_common_wide_window_no_credit():
    refs = [([(0, 0, 4, 2)], {0}), ([(4, 0, 8, 2)], {1})]
    a, b = [dict(box=(0, 0, 2, 2), peak=0), dict(box=(4, 0, 8, 2), peak=1)]
    wide = dict(box=(0, 0, 8, 2), peak=0)
    r = g.compare(refs, [a, b], (8, 2))
    assert r["ok"] and r["questions"][0]["own_fraction"] == 0.5
    assert not g.compare(refs, [b, a], (8, 2))["ok"]
    assert not g.compare(refs, [wide, wide], (8, 2))["ok"]
    assert not g.compare(refs, [a, wide], (8, 2))["ok"]


def test_two_stage_choice_preserves_preference_order():
    names = ("place", "predict", "both", "write", "follow")
    r = np.zeros((10000, len(names)))
    r[:] = (0.57, 0.61, 0.74, 0.2, 0.54)

    def select():
        a = g.intervals(r.mean(0), r, names)
        rec = {
            k: dict(success=int(100 * r[0, j]), articles=100)
            for j, k in enumerate(names)
        }
        return g.choose(
            {lang: {"photo": {"methods": rec}} for lang in ("en", "zh")}, {"photo": a}
        )

    assert select()["selected"] == "predict"
    r[:1000, 1] = r[0, 0]
    assert select()["selected"] == "both"
    r[:1000, 2] = r[0, 0]
    assert select()["selected"] == "place"
