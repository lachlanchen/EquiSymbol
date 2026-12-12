"""Response accounting on invented rectangles and repeated addresses."""

import pytest
from research.grade_stream_drawing import metric, rotation, iou, adopt, checked


def test_rotation_and_boundary():
    b = (10, 20, 18, 23)
    assert rotation(b, (64, 96), 1) == (20, 46, 23, 54)
    assert rotation(b, (64, 96), 4) == b
    c = iou(b, (10, 20, 14, 23))
    assert c == 0.5
    assert metric([0], [0], True, [[c]])["exact"]


def test_order_and_multiplicity():
    m = [[1, 0], [0, 1], [0.42, 0.3]]
    reverse = metric([1, 0], [0, 1], True, m)
    assert reverse["matching"] and reverse["reordered"] and not reverse["exact"]
    doubled = metric([1, 0], [0, 0, 0], True, m)
    assert doubled["substituted"] == 1 and doubled["extra"] == 1
    short = metric([1, 0], [2], True, m)
    assert short["missing"] == 1 and short["substituted"] == 1
    assert not metric([], [], False, m)["exact"]
    assert metric([], [], True, m)["exact"]


def test_gate():
    sample = dict(positive=dict(n=10, exact=7), absent=dict(n=20, exact=14))
    gate = adopt(
        dict(arms={"ink": {"metrics": sample}}, named=dict(shift={"lower": 0}, ordinal={"lower": 0.03}))
    )
    assert gate == dict(
        absent=True, positive=False, above_shift=False, above_ordinal=True, exact_pixels=True
    )
    with pytest.raises(ValueError):
        checked("")
