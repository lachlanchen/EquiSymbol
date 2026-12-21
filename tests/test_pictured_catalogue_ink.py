from types import SimpleNamespace
from dataclasses import replace
import numpy as np
from PIL import Image
import pytest
from equisymbol.visual_dialogue import pictured_catalogue as model
from equisymbol.visual_dialogue import reading, layout
from test_diagram_coupling_emit import Alphabet, plane, small
from radial.stream_folio import Glyph


def test_every_segment_can_return():
    idx = model.index(["木", "𠂢"])
    assert min(idx.paths) >= 1
    # The partial character bytes above are invalid UTF-8 in isolation.
    records = {}
    offset = 0
    for byte in "𠂢".encode():
        i = idx.pieces.index(bytes([byte]))
        row = np.full(151936, -100)
        row[i] = 1
        records[offset] = row
        offset += 1
    row = np.full(151936, -100)
    row[151645] = 1
    records[offset] = row
    w = idx.decide(lambda path: records[len(path)])
    assert w.certified and w.name == "𠂢" and len(w.witness) == 5
    assert model.visual_title(w).characters == ("𠂢",)
    with pytest.raises(ValueError):
        model.visual_title(replace(w, name="木"))


def test_reverse_cancels_bias():
    scores = []
    for slot, code in model.FRAMES:
        z = np.zeros(151936)
        z[32 + code] = 1 + 4 * (-1) ** code - 8 * (-1) ** slot
        scores.append(z)
    out = model.decision(scores, [32, 33])
    assert out["single"] and not out["reverse"] and out["mean"] == 1
    assert len(tuple(model.instructions())) == 4


def test_counterfactual_reader(monkeypatch, tmp_path):
    monkeypatch.setattr(model.prompt.Plane, "prepare", staticmethod(plane))
    r = SimpleNamespace(net=small(), proc=SimpleNamespace(tokenizer=Alphabet()))
    img = Image.new("RGB", (256, 120), "white")
    inventory = model.index(["本", "末", "林"])
    recorded = {}
    x = model.predict(
        r,
        inventory,
        img,
        compare=True,
        archive=lambda name, p, z: recorded.setdefault((name, p), z.copy()),
    )
    assert x.title.name in inventory.names
    assert {("order", (a,)) for a in range(4)} <= recorded.keys()
    assert x.title == inventory.decide(lambda p: recorded["name", p])
    assert (
        model.greedy(lambda p: recorded["name", p]).record() == x.unrestricted.record()
    )
    assert (
        model.decision([recorded["order", (j,)] for j in range(4)], [32, 33]) == x.order
    )
    assert model.visual_title(x.title) == x.letters
    slot = model.volume.Slot
    table = model.volume.Table(
        x.title.name,
        tuple(
            slot(
                "intro",
                "caption",
                Glyph.from_image(Image.new("RGB", (64, 64), colour)),
                (),
            )
            for colour in ("red", "blue", "green")
        ),
    )
    # Use a synthetic sheet so this boundary check needs no private reference.
    page, boxes = table.render()
    sheet = model.chronology.visual_order.Sheet(
        ("A", "B", "C"),
        tuple(row.ink.digest for row in table.rows),
        ((1.0, 0.5), (1.0, 0.1), (-1.0, 0.4)),
    )
    out = model.chronology.write(table, (page, boxes, sheet), x.order["reverse"])
    question = reading.take(layout.Page.take(img, ()))
    response = model.Response({}, question, x, "opened", table, out)
    doc = response.save(tmp_path / "glyphs")
    assert len(doc["rows"]) == 2 and doc["title"]["name"] == x.title.name
    raw = (tmp_path / "glyphs" / "answer.eqg").read_bytes()
    assert reading.opaque(raw) == response.glyphs.ink
    with pytest.raises(FileExistsError):
        response.save(tmp_path / "glyphs")
