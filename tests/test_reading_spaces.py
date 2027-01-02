import numpy as np
import pytest
import torch
from equisymbol.letter_parts import alphabet as abc
from equisymbol.reading_spaces import gap
from research.reading_spaces.learn import threshold, labels


def make_line(existing=False, other=False):
    body = np.zeros((32, 72), np.uint8)
    body[:, 2:15] = body[:, 30:41] = body[:, 57:69] = 255
    arr = torch.full((23, abc.COUNT), -10.0)
    arr[:, 0] = 0.0
    arr[5, abc.IDS["a"]] = 8.0
    arr[11, abc.IDS["b"]] = 8.0
    arr[18, abc.OTHER if other else abc.IDS["c"]] = 8.0
    arr[7, gap.SPACE] = 5.0 if existing else -0.2
    arr[14, gap.SPACE] = -0.5
    return gap.analyze(body, 72, arr), body


def test_true_middle():
    view, body = make_line()
    assert view.features.shape == (2, gap.WIDTH)
    assert list(labels("a bc", view)) == [("usable", 1), ("usable", 0)]
    ids, x = view.insert([True, True])
    assert ids[1::2] == [gap.SPACE] * 2
    assert len(x) == 6 and x[0] == 0 and x[-1] == body.shape[1]
    assert all(not body[:, x[i] : x[i + 1]].any() for i in (1, 3))
    assert list(labels("abxc", view)) == [("usable", 0), ("untied", None)]


def test_preserve_spaces_and_unknown():
    view, _ = make_line(existing=True, other=True)
    assert view.sites[0].present
    assert not any(x.permitted for x in view.sites)
    assert view.insert([True, True]) == ([r[0] for r in view.seq], view.cuts)
    assert np.isclose(view.sites[1].peak, -0.5)


def test_tie_threshold():
    d = threshold([1, 1, 0, -1], [1, 0, 1, 0])
    assert d["limit"] == 0 and d["errors"] == 1
    assert threshold([1, 1], [1, 0])["limit"] > 1.0
    with pytest.raises(ValueError):
        threshold([0, np.nan], [1, 0])
    rng = np.random.default_rng(1)
    for _ in range(200):
        x, y = rng.integers(-3, 4, 18), rng.integers(0, 2, 18)
        t = threshold(x, y)
        values = sorted({*x, float(np.nextafter(float(x.max()), np.inf))})
        e = [(np.count_nonzero((x.astype(float) >= k) != y), -k) for k in values]
        assert min(e) == (t["errors"], -t["limit"])


def test_cut_invariant():
    for width in range(3, 76):
        body = np.zeros((24, width), np.uint8)
        body[:, ::4] = 255
        scores = torch.zeros((24, abc.COUNT))
        scores[4, 4] = scores[8, 9] = scores[11, 3] = 1
        view = gap.analyze(body, 40, scores)
        for f in [[False, True], [True, False], [True, True]]:
            ids, cuts = view.insert(f)
            assert [i for i in ids if i != gap.SPACE] == [4, 9, 3]
            for i, k in enumerate(ids):
                if k == gap.SPACE:
                    assert body[:, cuts[i] : cuts[i + 1]].max() < 32
