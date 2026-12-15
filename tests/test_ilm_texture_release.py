"""Keep the texture study separate from the registered trials even in fixtures."""

from collections import Counter
import numpy as np
from PIL import Image
import pytest

from research import audit_ilm_texture as audit, emit_ilm_texture as emit, ilm_texture_pages as layer
from research.ilm_biography_data import sha
from research import score_ilm_texture as scores
from research.grade_ilm_pairs import regions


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


def test_local_restore_and_components():
    image, boxes, lines = toy()
    cells = boxes[:2].tolist()
    target = [[43 + 4 * j, 4, 47 + 4 * j, 30] for j in range(4)]
    refs = dict(
        page=12,
        group="group",
        entries=[
            dict(
                id="k",
                answer="0001",
                donor=None,
                extra=[],
                date_cells=target,
                heading_cells=cells,
                heading_box=list(scores.recount.envelope(cells)),
                date_box=list(scores.recount.envelope(target)),
            )
        ],
    )
    assert regions.Grid(boxes, lines).nearest(refs["entries"][0]["date_box"]).hit
    queries = []
    a, b = {}, {}
    for f in (0, 7, 8, 9):
        for mode in ("present", "absent", "unnamed", "blank"):
            for task in ("date", "heading"):
                key = str(len(queries))
                queries.append(dict(form=f, id="k", view=mode, role=task, query=key))
                positions = [64, 1] if task == "date" else [1, 64]
                if mode != "present":
                    positions = [-2, -2]
                a[key] = {k: dict(stop="complete", positions=[-2, -2]) for k in layer.pages.MODES}
                b[key] = {k: dict(stop="complete", positions=positions) for k in layer.pages.MODES}
    page = dict(page=12, group="group", subjects=["k"], queries=queries)
    before, _ = scores.analyse(page, refs, boxes, lines, a, set(), "original")
    after, attained = scores.analyse(page, refs, boxes, lines, b, set(), "local")
    assert attained == {"k": (True, True)}
    assert scores.sides(before, after)["independent/familiar/turns/1"] == 2
    result = scores.comparison([*before.values(), *after.values()], 606282)
    for k, r in result["contrasts"].items():
        assert r["operational"] and r["better"]
        assert r["delta"]["changed/turns"]["ci"] == [1.0, 1.0]
        assert r["delta"]["changed/two"]["empty"] == 10000
        assert r["delta"]["familiar/strict"]["ci"] == [1.0, 1.0]
        assert result["arms"]["local/" + k]["counts"]["familiar/absent"]["mean"] == 1.0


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
