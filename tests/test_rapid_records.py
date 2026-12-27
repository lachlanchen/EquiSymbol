"""A wire comparison distinguishes coordinates even across Python containers."""

import pytest
from research.rapid_reading.calibrate import compare_records


def test_record_equality():
    a = dict(
        score=0.5,
        status="complete",
        span=(0, 1),
        passage=[(2, 0, 7, 32)],
        question=[],
        cuts=None,
        eqg="a",
        png="b",
    )
    b = dict(a, passage=[[2, 0, 7, 32]])
    r = compare_records(a, b)
    assert r["same"] and r["python_difference"] == ["passage"]
    for key, value in [
        ("passage", [[2, 0, 8, 32]]),
        ("png", "c"),
        ("eqg", "d"),
        ("span", [0, 2]),
    ]:
        with pytest.raises(AssertionError):
            compare_records(a, b | {key: value})
