import pytest
from research.pointer_width.draw import ARMS, restrict


def test_only_discard_empty_historical_slot():
    original = dict(zip(ARMS, range(len(ARMS)), strict=True))
    assert restrict(dict(original, rank4=None)) == original
    for row in [
        original,
        dict(original, rank4=0),
        dict(original, rank4=None, unexpected=None),
        {"rank4": None},
    ]:
        with pytest.raises(ValueError):
            restrict(row)
