"""The two immutable feature banks can share a bounded device cache."""

import numpy as np
import pytest
import torch

from research.train_stream_state_pointer import Views, loader, AUX
from research.observe_stream_glyph_states import features, lens


@pytest.mark.parametrize("capacity", [0, 448 * 6, 448 * 22, 448 * 50])
def test_combined_cache(capacity):
    rng = np.random.default_rng(954)
    rows = np.zeros(5, lens.data.INDEX)
    rows["question"] = [1, 1, 2, 4, 1]
    rows["page"] = [4, 6, 1, 3, 3]
    rows["keys"] = [0, 5, 12, 15, 22]
    rows["count"] = 1
    rows["start"] = np.arange(5)
    keys = np.arange(1, 27)
    positions = np.zeros(5, dtype="<u4")
    layout = rng.integers(0, 256, (26, AUX), dtype=np.uint8)
    src = rng.integers(0, 256, (26, features.TOTAL), dtype=np.uint8)
    split = Views(src[:, :160], src[:, 160:])
    a, b = [
        loader.Measurements(rows, keys, positions, layout, z, torch.device("cpu"), capacity)
        for z in [src, split]
    ]
    assert a.cut == b.cut
    k = np.array([3, 2, 2, 0, 1, 4])
    left, y = a.batch(9, k)
    right, v = b.batch(9, k)
    assert torch.equal(y, v)
    for x, z in zip(left, right, strict=True):
        assert torch.equal(x, z)
