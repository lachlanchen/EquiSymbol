from collections import Counter
import numpy as np
import pytest
from research.conditional_reading.switches import reduction


def test_discrepancy_must_be_explained_by_the_archived_reduction():
    values = np.array([1.0, -2.0, -3.0, 3.0], dtype="<f4")
    probe = {"a": values.tobytes()}
    a = {"views": [("head", "a")], "probability": 0.25}
    b = {"views": [("head", "b")], "probability": 0.25 + 1e-9}
    seen = Counter()
    probe["b"] = probe["a"]
    with pytest.raises(AssertionError):
        reduction(b, a, a, probe.get, seen)
    for j in (0, 3):
        probe["b"] = np.nextafter(values, values + np.eye(4, dtype="<f4")[j]).tobytes()
        with pytest.raises(AssertionError):
            reduction(b, a, a, probe.get, seen)
    probe["b"] = np.nextafter(
        values, values + [0.0, 1.0, 0.0, 0.0], dtype="<f4"
    ).tobytes()
    reduction(b, a, a, probe.get, seen)
    assert seen["beyond_original_tolerance"] == 1 and seen["changed_floats"] == 1
    with pytest.raises(AssertionError):
        reduction(b | {"probability": 0.2501}, a, a, probe.get, seen)
