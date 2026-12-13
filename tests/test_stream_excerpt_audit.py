import pytest
from research.audit_stream_excerpt_fit import duration, inspect
from safetensors.numpy import save_file
import numpy as np


@pytest.mark.parametrize(
    "s,total",
    [
        ("28min 739ms", 1680.739),
        ("27min 55.182s", 1675.182),
        ("1h 2min 1.457s", 3721.457),
        ("14ms", 0.014),
        ("3min", 180.0),
        ("3.58s", 3.58),
    ],
)
def test_duration(s, total):
    assert duration(s) == pytest.approx(total)


def test_damaged_unit():
    with pytest.raises(ValueError):
        duration("")
    with pytest.raises(ValueError):
        duration("27min 55.01x")


def test_model_checks(tmp_path):
    p = tmp_path / "s"
    save_file({"k": np.eye(5, dtype=np.float32)}, str(p))
    assert inspect(p)["elements"] == 25
    save_file({"bad": np.array([np.inf])}, str(p))
    with pytest.raises(ValueError):
        inspect(p)
