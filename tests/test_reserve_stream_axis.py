import pytest
from research import reserve_stream_axis as work


def test_training_directions():
    witnesses = work.witness()
    assert len(witnesses) == 4
    assert all(t["before"] != t["after"] for t in witnesses)
    assert [t["vertical"] for t in witnesses] == [True, False, True, False]


def test_orientation_involution():
    for i in range(1, 15):
        for key in ("equal", "square"):
            value = work.relabel(key, i)
            assert work.relabel(key, value) == i and abs(value - i) == 7
            assert (i - 1) % 7 == (value - 1) % 7
        for key in ("loose", "crowded", "scan", "prose", "page", "single"):
            assert work.relabel(key, i) == i
    with pytest.raises(ValueError):
        work.relabel("equal", 0)
    with pytest.raises(ValueError):
        work.binding("")
