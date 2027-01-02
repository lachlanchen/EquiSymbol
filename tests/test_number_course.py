"""Identical addresses, mixed width limits, local data exclusions and teacher targets."""

import numpy as np
import pytest
from research.written_numbers import preflight, course as c, fit


def test_annotation_is_given_not_recomputed():
    assert c.targets("two <<2*7=11>>; then <<11.2+3=14.2>>\n#### 1,230") == {
        "number": "1230",
        "work": "2*7=11; 11.2+3=14.2 | 1230",
    }
    assert c.targets("without any answer equation\n#### 4") is None
    assert c.targets("<<wrong=3>>\n#### 3") is None
    assert c.targets("<<1+2=3>><<\n#### 3") is None


def test_same_course_width_and_permutation():
    r = np.random.default_rng(110)

    def rows(index):
        return np.array(
            [
                [
                    i * 1024 + 1,
                    i * 300,
                    25 + i % 14,
                    int(r.integers(2, 30 + 5 * index)),
                    40,
                    index,
                ]
                for i in range(108)
            ],
            dtype="<i4",
        )

    ix = {m: rows(i) for i, m in enumerate(c.MODES)}
    o, g = c.schedule(ix, cap=600)
    n = 108
    assert len(o) == n * 3 and np.all(
        np.sort(o.reshape(3, n), axis=1) == np.arange(n)[None, :]
    )
    assert np.all(g[:, 0] * g[:, 1] <= 600)
    again = c.schedule(ix, cap=600)
    assert np.array_equal(o, again[0]) and np.array_equal(g, again[1])
    for mode, x in ix.items():
        a, b = preflight.select(x, o, g)
        assert g[a, 0] * g[a, 1] == max(g[:, 0] * g[:, 1])
        words = [v[:, 3].sum() for v, w, z, t in c.learn.batches.values(x, o, g)]
        assert words[b] == max(words)
    with pytest.raises(ValueError):
        c.schedule(ix, cap=10)
    ix["number"][0, 0] = 0
    with pytest.raises(ValueError):
        c.schedule(ix)


def test_only_later_runs_supervise():
    ix = np.array([[1, 0, 2, 3, 3, 1], [2, 5, 2, 2, 1, 0]], dtype="<i4")
    store = np.array([41, 42, 10, 11, 0, 51, 52, 12, 0], dtype="<i4")
    x, pos, target = c.learn.pack(store, ix, 6, 3, 3, "cpu")
    assert x.tolist() == [[41, 42, 10, 11, 0, 0], [51, 52, 12, 0, 0, 0]]
    assert pos.tolist() == [1, 2, 3, 7, 8]
    assert target.tolist() == [10, 11, 0, 12, 0]
    a = fit.history_prefix([[1, 0, 1, 2], [2, 1, 2, 3]] * 3, 3)
    assert len(a) == 3 and all(d["targets"] == 5 and d["mean_nats"] == 1.6 for d in a)
