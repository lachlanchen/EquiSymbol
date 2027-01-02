"""Reject unexpected metadata and verify an installation without the training tree."""

import json

import pytest

from tools import reader_edition as r


def test_no_evidence_dependency():
    parts = r.projection(r.BASE.ROOT)
    assert set(json.loads(parts[r.STORE + "/rule.json"])) == {
        "chosen",
        "method",
        "updated",
    }
    assert set(json.loads(parts[r.STORE + "/reader.json"])["spec"]) == {
        "file",
        "sha",
        "size",
        "raw",
    }
    assert set(json.loads(parts[r.STORE + "/camera.json"])) == {
        "model",
        "tilt",
        "engine",
        "cut",
    }
    for k, v in parts.items():
        if k.endswith(".py"):
            assert b"evidence" not in v
            compile(v, k, "exec")
        if k.endswith((".py", ".html", ".js")):
            assert b"tour.png" not in v


def test_markers():
    assert r.only(dict(training=2, chosen=3), "chosen") == dict(chosen=3)
    with pytest.raises(ValueError):
        r.replace("bb", "b", "a")
    with pytest.raises(ValueError):
        r.without("BA", "A", "B")


def test_corruption(tmp_path):
    # A public model-only test never needs the writer or the original images.
    files = r.projection(r.BASE.ROOT)
    for name, raw in files.items():
        p = tmp_path / name
        p.parent.mkdir(exist_ok=True, parents=True)
        p.write_bytes(raw)
    from equisymbol.coherent_reading import installation
    from runpy import run_path

    mod = run_path(
        str(tmp_path / "equisymbol/coherent_reading/installation.py"),
        run_name="equisymbol.coherent_reading.standalone",
    )
    assert mod["installed"]() == installation.installed()
    (tmp_path / r.STORE / "adapter.eqm").write_bytes(b"x")
    with pytest.raises(ValueError):
        mod["installed"]()
    (tmp_path / r.STORE / "camera.json").write_bytes(b"{}")
    with pytest.raises(ValueError):
        mod["installed"]()
