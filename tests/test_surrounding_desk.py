"""Integrity of the optional two-sided camera on the existing reader."""

from hashlib import sha256
from pathlib import Path
import pytest

from equisymbol.day import reader, styles, surrounding, questions


def test_default_and_earlier_stay_available():
    b = reader.Desk().about()["lens"]
    a = questions.Desk().about()["lens"]
    assert a["default"] == b["default"] == "cited"
    assert all(a["readers"][k] == v for k, v in b["readers"].items())
    assert a["readers"][surrounding.KEY]["pin"] == surrounding.CERTIFICATE
    assert a["readers"][styles.KEY]["pin"] != surrounding.CERTIFICATE
    assert a["readers"][surrounding.KEY]["previous"]


def test_checkpoint_and_shape_guards(monkeypatch, tmp_path):
    data = tmp_path / "net"
    data.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="changed"):
        surrounding.predictor(data, 96)
    monkeypatch.setattr(surrounding, "DENSE", sha256(data.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="alphabet"):
        surrounding.predictor(data, 97)


def test_release_bound_to_measured_predictor():
    import json

    p = Path("evidence/stream-v1/two-sided-ink")

    def entry(name):
        return json.loads((p / (name + ".json")).read_bytes())

    assert (
        sha256((p / "check.json").read_bytes()).hexdigest() == surrounding.CERTIFICATE
    )
    assert entry("check")["selection"] == "dense"
    assert entry("read")["model"] == styles.ANSWER
    assert entry("dense")["files"]["dense.safetensors"] == surrounding.DENSE
    assert entry("course")["hole"] == 0
