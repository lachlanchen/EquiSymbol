import numpy as np
import pytest

from .source import kernel, match


@pytest.fixture(scope="module")
def compiled():
    return kernel()


def test_match_all(compiled):
    rng = np.random.default_rng(7105)
    source = rng.integers(1, 6, size=(127, 84))
    source[0, :] = 2
    n = rng.integers(2, 85, size=127)
    n[0] = 84
    t = rng.integers(4, 19, size=127)
    steps = np.zeros((len(n), 18, 4), dtype=np.int32)
    truth = []
    hits = []
    for j, (w, m) in enumerate(zip(n, t, strict=True)):
        for i in range(m - 1):
            if i % 3 == 2:
                needle = [int(rng.integers(1, 8))]
                steps[j, i] = [0, needle[0], 0, 0]
            else:
                p = int(rng.integers(w))
                b = min(w, p + int(rng.integers(1, 7)))
                needle = list(source[j, p:b])
                steps[j, i] = [1, 0, p, b - 1]
            found = [
                k for k in range(w - len(needle) + 1) if list(source[j, k : k + len(needle)]) == needle
            ]
            hits.extend(found)
            truth.append(
                [
                    len(needle),
                    found[0] if found else -1,
                    needle[0] if len(needle) == 1 else 0,
                    len(found),
                ]
            )
        steps[j, m - 1, 0] = 2
        truth.append([0, -1, 0, 0])
    ix, pos = match(compiled, source, n, steps, t, 8)
    assert ix[np.arange(18) < t[:, None]].tolist() == truth
    assert pos.tolist() == hits


def test_overlapping(compiled):
    x = np.ones((2, 512), dtype=int)
    acts = np.asarray([[[1, 0, 5, 6], [2, 0, 0, 0]]] * 2)
    y, all_positions = match(compiled, x, np.array([7, 512]), acts, np.array([2, 2]), 2)
    assert y[:, 0].tolist() == [[2, 0, 0, 6], [2, 0, 0, 511]]
    assert all_positions.tolist() == list(range(6)) + list(range(511))


@pytest.mark.parametrize("step", [(1, 0, 0, 3), (1, 0, -1, 2), (2, 0, 0, 0), (0, 3, 0, 0), (0, 0, 0, 0)])
def test_invalid_program(compiled, step):
    with pytest.raises(ValueError):
        match(
            compiled,
            np.array([[1, 1, 1]]),
            np.array([3]),
            np.array([[step, (2, 0, 0, 0)]]),
            np.array([2]),
            2,
        )
