"""Checks for the shared question boundary, the two deployments and provenance."""

from hashlib import sha256
import json
import subprocess

import pytest
from radial import build_study as study


def test_extract_json():
    tag = '<script type="application/json" id="a">'
    gold = tag + '{"name":"seal"}' + "</script>"
    assert study.load_json(gold, "a") == '{"name":"seal"}'
    for s in ("", gold + gold, tag + "[]</script>", tag + '{"x":"<data>"}' + "</script>", gold[:-9]):
        with pytest.raises(ValueError):
            study.load_json(s, "a")


def test_local_and_hosted(tmp_path, monkeypatch):
    folder = tmp_path / "docs"
    folder.mkdir()
    monkeypatch.setattr(study, "ROOT", tmp_path)

    def html(k, obj):
        return '<script type="application/json" id="' + k + '">' + json.dumps(obj) + "</script>"

    atlas = (html("pack", dict(test="original archive")) + "<script>network_trap()</script>").encode()
    (folder / "forms.html").write_bytes(atlas)
    monkeypatch.setattr(study, "ATLAS_SHA", sha256(atlas).hexdigest())
    pin = "a" * 64
    card = dict(display="EquiSymbol · Guided", writer=4107678, eye=908352, sha256=pin, fit="b" * 64)
    pen = "".join(html(k, card if k == "pen-card" else dict(k=k)) for k in study.PEN)
    penpath = folder / "writer-lines.html"
    penpath.write_text(pen)
    sig = study.digest(penpath.read_bytes())
    spec, src = study.specs(penpath, sig)
    online, offline = study.compile_pair(spec, src)
    assert b"connect-src 'none'" in offline and b"connect-src 'self'" in online
    assert b"original archive" not in online and b"original archive" in offline
    for s in (online, offline):
        assert b"network_trap" not in s and b"/*STUDY_" not in s
    with pytest.raises(ValueError, match="fixture"):
        study.specs(penpath, sig, fixture=True)
    penpath.write_text(pen + "!")
    with pytest.raises(ValueError, match="signature"):
        study.specs(penpath, sig)
    penpath.write_text(pen.replace("Guided", "Unknown"))
    with pytest.raises(ValueError, match="Guided"):
        study.specs(penpath, study.digest(penpath.read_bytes()))


def test_inputs_and_quoted_provenance():
    subprocess.run(["node", "tests/study_check.cjs"], check=True, timeout=15)
