from dataclasses import asdict
import numpy as np
import pytest
from equisymbol import list_choice as prod
from research.reading_lists import numerical as check


def test_separate_grouping_and_quadrature():
    rng = np.random.default_rng(3400)
    gaps = []
    for n in [1, 2, 7, 64, 97, 512, 1280]:
        for possible in (1, 3, 96):
            alphabet = list(map(bytes, rng.integers(1, possible + 1, n).tolist()))
            a = rng.exponential(size=(n, 96))
            a[rng.uniform(size=a.shape) < 0.7] = 0
            a[np.arange(n)[:, None] + np.arange(96) >= n] = 0
            a[0, 0] = 0.1
            a /= a.sum()
            a[0, 0] += 0.22
            result = asdict(prod.select(alphabet, a))
            gaps.append(check.verify(alphabet, a, result))
            result["utility"] = [0] * len(result["utility"])
            with pytest.raises(AssertionError):
                check.verify(alphabet, a, result)
    assert max(gaps) < 5e-11


def test_duplicate_boundaries():
    a = np.zeros((16, 96))
    a[[0, 7, 14], :2] = (0.7, 0.55)
    keys = "ABCDEFGABCDEFGAB"
    result = asdict(prod.select(keys, a))
    assert check.verify(keys, a, result) < 5e-11
    result["ranking"][0]["start"] = 7
    with pytest.raises(AssertionError):
        check.verify(keys, a, result)
