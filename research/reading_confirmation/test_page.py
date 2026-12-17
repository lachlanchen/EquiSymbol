"""Test that evidence parity and both clocks are necessary."""

from copy import deepcopy
import pytest
from . import selection as s


def test_policy():
    candidate = dict(
        decision=dict(same_device=True, deploy=True, repeatable=True, parameters=21_156_826),
        result=dict(identical=4096, calls=4096, scans=1024),
        comparison=dict(clean=dict(ratio=1.04), jpeg=dict(ratio=1.22)),
    )
    assert s.permitted(candidate)
    for key in ("same_device", "repeatable", "parameters", "scans", "identical", "clean", "jpeg"):
        c = deepcopy(candidate)
        if key in c["result"]:
            c["result"][key] -= 1
        elif key in c["decision"]:
            c["decision"][key] = False
        else:
            c["comparison"][key]["ratio"] = 1
        with pytest.raises(ValueError):
            s.permitted(c)
        c["decision"]["deploy"] = False
        assert not s.permitted(c)
