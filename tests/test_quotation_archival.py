import pytest
from research.reading_windows.general import store


def test_source_and_writer_addresses_are_disjoint():
    x = {"marks": 703}
    assert store(x, {"failure": None, "marks": "a" * 64}) == {
        **x,
        "raw_marks": "a" * 64,
        "failure": None,
    }
    assert store(x, {"failure": "rejected"}) == {**x, "failure": "rejected"}
    with pytest.raises(AssertionError):
        store(x, {"failure": None, "marks": 703})
