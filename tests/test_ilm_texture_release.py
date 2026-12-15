"""Keep the texture study separate from the registered trials even in fixtures."""

from collections import Counter
import numpy as np
from PIL import Image
import pytest

from research import audit_ilm_texture as audit, emit_ilm_texture as emit, ilm_texture_pages as layer
from research.ilm_biography_data import sha


def toy():
    image = Image.fromarray(np.random.default_rng(8415).integers(0, 256, (37, 114, 4), np.uint8))
    boxes = np.array(
        [[4, 5, 18, 29], [18, 4, 42, 30], [43, 4, 59, 30], [63, 3, 101, 35]], dtype=np.int32
    )
    lines = np.array([0, 0, 0, 1])
    return image, boxes, lines


def test_pixel_capsule(tmp_path, monkeypatch):
    image, boxes, lines = toy()
    monkeypatch.setattr(emit, "HERE", tmp_path)
    (tmp_path / "pixels").mkdir()
    cells = {}
    candidates = [1, 32, 96, -2]
    for i in candidates:
        emit.picture(image, boxes, i, cells)
    result = dict(
        answers={
            "new": {
                "independent": dict(positions=candidates[:2]),
                "grouped": dict(positions=candidates[2:]),
            }
        },
        cells=cells,
    )
    stats = Counter()
    audit.outputs(result, image, boxes, lines, stats)
    assert stats["original_ink"] == 4 and len(cells) == 3
    cells["1"]["length"] += 1
    with pytest.raises(ValueError):
        audit.outputs(result, image, boxes, lines, stats)


def test_former_seal_and_new_ink(tmp_path, monkeypatch):
    monkeypatch.setattr(layer, "ROOT", tmp_path)
    (tmp_path / "dev").mkdir()
    image, boxes, lines = toy()
    data, key = layer.pages.field(image, boxes, lines)
    layer.validate(image, key, boxes, lines, data)
    with pytest.raises(ValueError):
        layer.validate(image, key, boxes, lines, data ^ 1)
    new = layer.asset("dev", 12)
    np.savez_compressed(new, boxes=boxes, lines=lines, page=data)
    original = dict(page=12, photo="photo", file="old")
    claim = dict(page=12, initial="old", image="photo", changed=True, n=len(boxes), asset=sha(new))
    arguments = ("dev", claim, original)
    assert np.array_equal(layer.retrieve(*arguments)[0], data)
    new.write_bytes(b"wrong")
    with pytest.raises(ValueError):
        layer.retrieve(*arguments)


def test_margin_reuses_same_weights():
    raw = {
        "answers": {
            "x": {
                m + "/" + d: {"stop": "complete", "positions": [j, j + 5]}
                for j, m in enumerate(layer.pages.MODES)
                for d in layer.pages.MODES
            }
        }
    }
    assert len(emit.original(raw, "independent")) == 1
    assert [z["positions"] for z in emit.original(raw, "grouped")["x"].values()] == [[1, 6], [1, 6]]
    with pytest.raises(ValueError):
        emit.scores(-1)
    with pytest.raises(ValueError):
        layer.paths("wrong")
