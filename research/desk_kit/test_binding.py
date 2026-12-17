from copy import deepcopy

import pytest

from . import bind_writer as menu


def test_decisions():
    selection = dict(practical_parity=True, grouping_advantage=True)
    timing = dict(adopt=True, execution=dict(steady=True, faster=True), comparison=dict(changed=0))
    assert menu.settings(selection, timing) == "incremental"
    assert menu.settings(selection, timing | dict(adopt=False)) == "ordinary"
    for condition in selection:
        with pytest.raises(ValueError):
            menu.settings(selection | {condition: False}, timing)
    for name, wrong in (("steady", False), ("faster", False), ("changed", 1)):
        row = deepcopy(timing)
        row["comparison" if name == "changed" else "execution"][name] = wrong
        with pytest.raises(ValueError):
            menu.settings(selection, row)


def test_external_writer_file(tmp_path, monkeypatch):
    folder = tmp_path / "writer"
    folder.mkdir()
    monkeypatch.setattr(menu, "OUT", folder / "manifest.json")
    local = folder / "weights"
    local.write_bytes(b"fit")
    remote = tmp_path / "other"
    remote.write_bytes(b"fit")
    assert menu.linked(local, menu.sha(local))["path"] == "weights"
    with pytest.raises(ValueError):
        menu.linked(remote, menu.sha(remote))
    with pytest.raises(ValueError):
        menu.linked(local, "0" * 64)
