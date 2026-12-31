"""An installed copy never writes the original assets or overwrites an earlier folder."""

import os

import pytest

from research.question_desk import install as kit
from research.question_desk.start import validate, digest


@pytest.fixture
def unit(tmp_path, monkeypatch):
    monkeypatch.setattr(kit, "ROOT", tmp_path)
    asset = ".local/model.bin"
    module = "equisymbol/reader.py"
    monkeypatch.setattr(kit, "models", lambda: {asset})
    for path in [kit.START, asset, module]:
        t = tmp_path / path
        t.parent.mkdir(parents=True, exist_ok=True)
        t.write_text(path)
    manifest = tmp_path / "records.json"
    manifest.write_bytes(kit.encode(kit.portfolio([module])))
    return manifest, tmp_path / "product", asset, module


def test_install_and_relocate(unit):
    spec, out, asset, module = unit
    pin = digest(spec)
    assert kit.from_receipt(out, spec, pin) == pin
    assert (out / asset).samefile(kit.ROOT / asset)
    assert not (out / module).samefile(kit.ROOT / module)
    with pytest.raises(ValueError):
        kit.from_receipt(out, spec, pin)
    target = out.rename(out.with_name("moved"))
    assert len(validate(target)["files"]) == 3
    (target / module).write_text("different")
    with pytest.raises(ValueError):
        validate(target)
    assert (kit.ROOT / module).read_text() == module


def test_no_missing_or_extra(unit):
    spec, out, asset, module = unit
    kit.from_receipt(out, spec, digest(spec))
    q = out / "local"
    q.write_bytes(b"extra")
    with pytest.raises(ValueError):
        validate(out)
    q.unlink()
    (out / asset).unlink()
    with pytest.raises(ValueError):
        validate(out)
    assert (kit.ROOT / asset).is_file()


def test_unrelated_path_or_wrong_receipt(unit):
    spec, out, asset, module = unit
    with pytest.raises(ValueError):
        kit.from_receipt(out, spec, "b" * 64)
    assert not out.exists()
    with pytest.raises(ValueError):
        kit.portfolio(["equisymbol/../private.py"])
    alias = kit.ROOT / "equisymbol/foreign.py"
    os.symlink(kit.ROOT / asset, alias)
    with pytest.raises(ValueError):
        kit.portfolio(["equisymbol/foreign.py"])
    (kit.ROOT / module).write_text("bad")
    with pytest.raises(ValueError):
        kit.from_receipt(out, spec, digest(spec))
    assert not out.exists()
