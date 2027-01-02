"""The desktop cannot switch to an unqualified release."""

from pathlib import Path
import subprocess

import pytest
from tools import table_edition as promote, prepare_table_faces as faces


def test_terminal_script():
    trial = promote.canonical(True)
    authorized = promote.canonical(False)
    assert trial.replace(b"trial=True", b"trial=False") == authorized != trial
    assert b"ilm-glyph-studio" in trial
    assert bytes(promote.ROOT) in trial
    for data in [trial, authorized]:
        subprocess.run(["bash", "-n"], check=True, input=data)


def test_mismatch(tmp_path, monkeypatch):
    p = tmp_path / "cache.npz"
    p.write_bytes(b"not-a-projection")
    monkeypatch.setattr(faces, "FILE", p.parent / "forms.npz")
    (p.parent / "forms.npz").symlink_to(p)
    with pytest.raises(ValueError):
        faces.prepare()
    assert p.read_bytes() == b"not-a-projection"


def test_refuse_trial(monkeypatch, tmp_path):
    def old(name, h):
        if Path(name).name == "active.json":
            return b'{"application":"value"}'
        raise AssertionError(name)

    first = tmp_path / "previous"
    monkeypatch.setattr(promote.faces, "checked", old)
    monkeypatch.setattr(
        promote.first,
        "desktops",
        lambda *a, **kw: ((None, first), (None, bytes(first) * 2)),
    )
    monkeypatch.setattr(
        promote,
        "record",
        lambda *args: dict(grade="early", eligible=False, trial=True, ready=True),
    )
    monkeypatch.setattr(promote, "verified", lambda x: (False, {}))
    with pytest.raises(ValueError, match="did not authorize"):
        promote.desktops("draft")


def test_staging_refuses_substitution(monkeypatch, tmp_path):
    other = tmp_path / "other"
    other.write_bytes(b"Different program\n")
    temp = tmp_path / "candidate"
    temp.symlink_to(other)
    monkeypatch.setattr(promote, "STAGE", temp)
    with pytest.raises(ValueError):
        promote.stage(False)
    assert temp.is_symlink() and other.read_bytes() == b"Different program\n"
