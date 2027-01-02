"""Exact paired schedules and answer coordinates."""

from types import SimpleNamespace
import numpy as np
from research.reading_marks import fit


def test_schedule():
    n = 3472
    once = list(fit.batches(n))
    again = list(fit.batches(n))
    assert len(once) == 3
    for a, b in zip(once, again, strict=True):
        assert len(a) == 290 and len(a[-1]) == 4 and all(len(x) == 12 for x in a[:-1])
        assert np.array_equal(np.concatenate(a), np.concatenate(b))
        assert np.array_equal(np.sort(np.concatenate(a)), np.arange(n))
    assert not np.array_equal(once[0][0], once[1][0])


def test_consecutive_answers():
    pairs = [[(10 * i + j, 100 * i + j + 1) for j in (0, 1)] for i in range(3)]
    engine = SimpleNamespace(batch=lambda rows, dev: rows)
    xs, ys, n = fit.minibatch(engine, pairs, [2, 0], "cpu")
    assert n == 2 and xs == [20, 21, 0, 1] and ys.tolist() == [[201], [202], [1], [2]]
    assert ys.dtype == fit.torch.long
