import io
import numpy as np
import pytest
from research.follow_ink import generate as g, closure as a
from research.follow_ink.study import ARMS


def test_source_order_and_requested_controls():
    descriptors = {v: dict(ids=list(range(303))) for v in g.views("public")}
    bank = [
        dict(id=str(i), key=str(i // 2), lang="en", row=i, variants=descriptors)
        for i in range(23)
    ]
    all_keys = []
    for arm in ARMS:
        groups = list(g.batches(arm, bank))
        assert all(len(z) <= 16 and len(z) * 303 <= 4096 for v, z in groups)
        current = [
            g.identity(item, v, n)
            for n, (v, z) in enumerate(groups)
            if v == "photo"
            for item in z
        ]
        assert len(current) == len(bank)
        all_keys.append(current)
    assert all(item == all_keys[0] for item in all_keys)
    assert (
        len(g.views("public")) == 5
        and len(g.views("follow")) == 3
        and len(g.views("silent-write")) == 1
    )


def test_actual_cells_have_distinct_locations():
    fp = io.BytesIO()
    first = np.array([[0.3, 0.7], [0.42, 0.58]], dtype=np.float32)
    one = g.record(fp, first)
    two = g.record(fp, first[::-1])
    assert two["offset"] == 16 and two["sha256"] != one["sha256"]
    assert np.array_equal(a.attention(fp, one), first)
    assert np.array_equal(a.attention(fp, two), first[::-1])
    with pytest.raises(ValueError):
        a.attention(fp, dict(two, offset=0))
    with pytest.raises(ValueError):
        g.record(fp, first + 0.01)
    with pytest.raises(ValueError):
        g.record(fp, first * np.nan)
