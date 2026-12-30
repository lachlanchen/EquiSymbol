from itertools import product
import numpy as np
import pytest
from equisymbol.line_stability import collapse, inspect, shortlist


def check(scores, b):
    choices = np.asarray(scores)
    x = choices.argmax(1)
    opt = inspect(choices, b)
    witness = opt.apply(x)
    assert collapse(x, b) != collapse(witness, b)
    best = choices.max(1)

    def cost(y):
        return max(best - choices[np.arange(len(x)), list(y)])

    exact = min(
        cost(z)
        for z in product(range(choices.shape[1]), repeat=len(x))
        if collapse(z, b) != collapse(x, b)
    )
    assert opt.frame_gap <= opt.radius == cost(witness) == exact
    return opt


def test_repeated():
    assert collapse([1, 1, 0, 1, 1, 2, 0]) == (1, 1, 2)
    out = check([[1, 3], [1, 3]], 0)
    assert out.replacement == (0, 0) and out.radius == 2
    out = check([[0, 8], [7, 10], [9, 1]], 0)
    assert out.radius == 8 and out.frame_gap == 3
    assert check([[5, 5, 5]], 2).radius == 0


def test_windows():
    rng = np.random.default_rng(30270125)
    for classes in range(2, 9):
        for steps in range(1, 8 if classes < 4 else 5):
            for i in range(12):
                check(rng.integers(-9, 1, size=(steps, classes)), i % classes)


def test_alternatives():
    with pytest.raises(ValueError):
        shortlist([[0, 1]], [[2.0, 1.0]], 17)
    with pytest.raises(ValueError):
        shortlist([[1, 0]], [[1.0, 2.0]], 2)
    with pytest.raises(ValueError):
        shortlist([[1, 1]], [[1.0, 1.0]], 2)
    with pytest.raises(ValueError):
        inspect([[np.nan, 1.0]])
    with pytest.raises(ValueError):
        inspect([[5.0]])


def test_full_grid_and_independent_reachability():
    import torch
    from collections import Counter
    from research.line_stability.run import inspect_frames, ranking

    labels = torch.tensor([[1, 1, 3, 4, 4, 0, 0], [0, 1, 1, 0, 2, 3, 3]])
    value = torch.full((2, 7, 8288), -30.0, dtype=torch.float32)
    value.scatter_(2, labels[:, :, None], 0.0)
    value[0, 4, 0] = 0.0
    archive = [
        dict(index=i, path=t, label=list(collapse(t)), balanced=False, unfamiliar=True)
        for i, t in enumerate(labels.tolist())
    ]
    X = list(inspect_frames(value, archive, "practice", Counter()))
    assert X[0]["frame_gap"] == 0.0 and X[0]["radius"] == 30.0 and not X[0]["same"]
    assert X[1]["same"] and X[1]["radius"] == 30.0
    assert all(z["exact"] for z in X)
    assert ranking([3.0, 2.0, 1.0, 2.0], [True, False, False, True]) == 0.875
