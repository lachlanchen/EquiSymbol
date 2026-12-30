import pytest
from research.reading_path.recheck import check


def test_unobserved_requires_two_absences():
    assert check({}, {}) == 0.0
    with pytest.raises(ValueError):
        check({}, {"probability": 0.0})


def test_numerical_profiles_always_require_material_parity():
    ref = {"probability": 0.3, "output": "good", "details": "same"}
    assert check(ref, ref) == 0
    assert 0 < check({**ref, "probability": 0.30000001}, ref) < 1e-5
    for k, v in [
        ("output", "bad"),
        ("details", "changed"),
        ("length", 89),
        ("inserted", "missing"),
        ("probability", float("nan")),
        ("probability", 0.31),
    ]:
        with pytest.raises(ValueError):
            check({**ref, k: v}, ref)
