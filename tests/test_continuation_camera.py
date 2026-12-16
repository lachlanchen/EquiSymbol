"""Camera transfer across reader updates with exact visual-space equality."""

from hashlib import sha256

import pytest
import torch
from safetensors.torch import save_file

from test_visual_language import files, system  # noqa: F401
from equisymbol import visual_cache as table, visual_features as vf
from equisymbol import continuation_camera as bridge
from equisymbol.visual_language import VisualLanguage
from research.reading_transfer import learning


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def test_exact_retained_inventory(system):  # noqa: F811
    state = system.context.layer.state_dict()
    proof = bridge.retained(state)
    assert proof["tensors"] == sum(not learning.adaptable(name) for name in state)
    for name in state:
        element = {name: torch.ones(1), "retained": torch.ones(1)}
        assert (bridge.retained(element)["tensors"] == 1) == learning.adaptable(name)
    for name in ("length", "late.value", "blocks.value", "ends.value"):
        assert bridge.retained(state | {name: torch.ones(1)}) == proof
    for name in ("encoder", "canvas", "early", "names"):
        k = next(k for k in state if k.startswith(name + "."))
        assert bridge.retained(state | {k: -state[k] - 1}) != proof


def test_actual_continued_reader_camera_and_table(tmp_path, system, files, monkeypatch):  # noqa: F811
    parent, pin, *pen = files
    proof = bridge.certificate(parent, pin)
    assert proof["common"] == bridge.retained(system.context.layer.state_dict())
    with pytest.raises(ValueError, match="original"):
        bridge.certificate(parent, "0" * 64)
    new = tmp_path / "new.safetensors"
    state = system.context.layer.state_dict()
    save_file(state | {"length": state["length"] + 1}, new)
    child = VisualLanguage.load(new, digest(new), *pen, arm="shared")
    assert child.context.fit != pin
    camera = tmp_path / "camera.safetensors"
    meta = {"context": pin, "learning": "joint"}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(43)
        save_file(vf.Camera().state_dict(), camera, metadata=meta)
    channel = (camera, digest(camera))
    with pytest.raises(ValueError, match="different"):
        child.with_features(*channel)
    cells = tuple(system.prepare("Reading English? 汉字演变").working.visual.cells)
    monkeypatch.setattr(table, "references", lambda: cells)
    temp = tmp_path / "cached"
    temp.write_bytes(table.encode(cells, table.optical(child.context.eye, cells)))
    compiled = (temp, digest(temp))
    expected = table.compile_reader(system, *compiled, camera=channel)
    reader = bridge.attached(child, proof, channel, table=compiled)
    assert reader.inventory()["camera_mode"] == "joint"
    assert reader.inventory()["reader_weights"] == digest(new)
    assert reader.context.fit == reader.layer.eye.context != pin
    assert reader.layer.eye.training_context == pin
    assert torch.equal(expected.layer.eye.space.keys, reader.layer.eye.space.keys)
    assert reader.read("English?", "汉字演变").visual == child.read("English?", "汉字演变").visual
    full = vf.Space.build
    with monkeypatch.context() as m:
        m.setattr(vf.Space, "build", lambda reader: full(reader, register=cells))
        direct = bridge.attached(child, proof, channel)
        assert torch.equal(direct.layer.eye.space.keys, reader.layer.eye.space.keys)
    with pytest.raises(ValueError, match="Different"):
        bridge.validate(child.context, proof, meta | {"context": digest(new)})
    with pytest.raises(ValueError, match="checksum"):
        bridge.attached(child, proof, channel, table=(temp, "0" * 64))
    with torch.no_grad():
        next(child.context.layer.encoder.parameters()).flatten()[0].add_(0.5)
    with pytest.raises(ValueError, match="changed"):
        bridge.attached(child, proof, channel, table=compiled)
