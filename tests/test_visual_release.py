"""Exercise packaging, equivalence and pricing without study images."""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
from research.visual_language import package as release, parity


def test_speed_includes_readout(monkeypatch):
    monkeypatch.setattr(
        parity.measure, "STUDY", SimpleNamespace(names=("local",), views=("clean", "jpeg"))
    )

    def item(a, b):
        return dict(unchanged=5, calls=5, full=dict(median_seconds=a), physical=dict(median_seconds=b))

    settings = dict(models={"local": dict(load=5)})
    ref = dict(**settings, timing={"local-clean": item(8, 4), "local-jpeg": item(7, 3)})
    new = {"local-clean": item(5, 1), "local-jpeg": item(9, 1)}
    checks = dict(local=dict(changed=0, unmatched_timed=0))

    def score():
        return parity.relative(settings, ref, new, checks)["local"]

    assert not score()["accepted"]
    new["local-jpeg"] = item(5, 1)
    assert score()["accepted"]
    checks["local"]["changed"] = 1
    assert not score()["accepted"]
    assert not parity.unchanged(
        dict(error=None, visible="a", left=2), dict(error=None, visible="a", left=3)
    )
    assert not parity.unchanged(dict(holes=[1]), dict(holes=[]))


def test_package(tmp_path, monkeypatch):
    import build_ilm as w

    version = w.VERSION
    monkeypatch.setattr(w, "ASSETS", ())
    monkeypatch.setattr(w, "archive", lambda name: b'<script type="application/json">{}</script>')
    source = w.BASE / "requirements-ink.txt"
    spec = {"weights": {"reader": release.sha(source)}}
    with pytest.raises(ValueError, match="drift"):
        release.payload({"weights": {"reader": "other"}}, {"reader.safetensors": source})
    a, b = release.install(tmp_path, spec, {"reader.safetensors": source})
    assert w.VERSION == version and b.name == a["filename"]
    assert a["reproducible"]
    with ZipFile(b) as z:
        for mod in ("visual_language", "visual_moments", "visual_runs", "uncertain_page"):
            assert f"equisymbol/{mod}.py" in z.namelist()
        assert z.read("equisymbol/visual_runs.cpp") == w.read("equisymbol/visual_runs.cpp")
        assert "equisymbol/radial/ilm/small_pen.py" in z.namelist()
        assert all("research/" not in f for f in z.namelist())
        assert (
            z.read("equisymbol/models/glyph-stream/visual/model.sha256").decode().strip() == a["model"]
        )

    # Load the installed model code and optional optical kernel in isolation.
    release.old.invoke(
        [
            "-c",
            release.old.BOOT
            + """import pathlib
import equisymbol.uncertain_page as inference
assert pathlib.Path(inference.__file__).is_relative_to(pathlib.Path('package').resolve())
p=inference.expected([0], [[1.]])
assert p.shape==(2,18) and p[:,8:].sum()==4
""",
        ],
        tmp_path,
    )


def test_transfer():
    spec = dict(
        weights=dict(local="a", joint="b", reader="c", writer="d", optical="e"),
        parameters=release.SIZES,
        reuse=dict(local=True, joint=False),
    )
    all_rows = {}
    for mode, n in release.SIZES.items():
        inventory = dict(
            total=n,
            camera_file=spec["weights"][mode],
            reader_weights="c",
            writer_weights="d",
            learned_bytes=n * 4,
        )
        for suffix in ("-table", "-original"):
            v = dict(**inventory)
            if suffix == "-table":
                v.update(optical_table="e")
            all_rows[mode + suffix] = dict(
                reading=[dict(error=None) for _ in range(16)],
                inventory=v,
                writing_inputs=3,
                writing="ink",
                seconds={},
                maxrss_kib=1,
                filled="x",
                hidden="h",
                mark="m",
            )
    ref = {k: deepcopy(v["reading"]) for k, v in all_rows.items()}
    a, checks = release.compare(all_rows, ref, "ink", spec)
    assert all(all(v.values()) for v in checks.values())
    assert a["local-table"]["gpu_reading_equal"] == 16
    all_rows["joint-table"]["reading"][3]["error"] = "camera"
    a, checks = release.compare(all_rows, ref, "ink", spec)
    assert not checks["joint"]["reading"] and a["joint-table"]["gpu_reading_equal"] == 15
    spec["reuse"]["joint"] = True
    with pytest.raises(ValueError, match="CPU lookup"):
        release.compare(all_rows, ref, "ink", spec)
