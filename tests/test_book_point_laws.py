"""A check of mixed v. matched precision, with real long CPU softmaxes."""

from collections import Counter
from copy import deepcopy

import torch
import pytest
from research.check_book_point_laws import measure


def long_law():
    t = torch.full((1, 2, 131073), -17.0)
    t[0, 0, 0] = t[0, 1, -1] = 0
    t[0, 1, 202] = -torch.inf
    post = t.softmax(-1)
    row = dict(index=[0, -2], posterior=post[0].amax(-1).tolist(), absent=post[0, :, -1].tolist())
    return t, row


def test_same_precision():
    t, row = long_law()
    results = Counter()
    measure(t, [row], results)
    assert results["laws"] == 2
    assert results["double_max"] < 1e-10
    assert results["renormalized_max"] < 1e-7
    assert results["double_sum_error"] < 1e-10
    assert results["max"] >= results["double_max"]


@pytest.mark.parametrize("key", ["posterior", "absent", "index"])
def test_damaged_record(key):
    t, row = long_law()
    altered = deepcopy(row)
    altered[key][1] += 1 if key == "index" else 1e-9
    with pytest.raises(ValueError, match="address|changed float32"):
        measure(t, [altered], Counter())
