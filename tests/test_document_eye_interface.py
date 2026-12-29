"""Exercise the public visual boundary without a training set or learned answers."""

import json
from io import BytesIO
import numpy as np
from PIL import Image
import pytest

from equisymbol.document_eye import observe as ob, pages, runtime as w
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from radial.stream_folio import Glyph, Folio, png


class Optics:
    def page(self, pic):
        # Two overlapping rectangles. The input is neither a transcript nor a form.
        n = 0 if pic.getextrema() == ((255, 255),) * 3 else 2
        boxes = np.array([[8, 8, 12, 10], [14, 8, 12, 10]], np.float32)[:n]
        return ob.View(pic.size, boxes, ob.sharp(np.arange(n)), n)

    def cells(self, cells):
        return ob.sharp([0] * len(cells))


def reader():
    shapes = {pages.bitmap("甲"): 1, pages.bitmap("乙"): 0}
    return w.Reader(Optics(), None, shapes, ["乙", "甲"], "abc")


def fixture(monkeypatch):
    def post(_model, page, query):
        out = np.zeros((len(page), 15), np.float32)
        if len(out):
            out[0, 0] = 0.8
        return out

    def choice(values, extra):
        return {"grid": np.arange(len(values), dtype=np.int64)}

    monkeypatch.setattr(w.answer, "readout", post)
    monkeypatch.setattr(w.answer, "select", choice)


def test_order_bytes_repeat_and_reuse(monkeypatch, tmp_path):
    fixture(monkeypatch)
    r = reader()
    image = Image.fromarray(
        np.random.default_rng(28).integers(256, size=(21, 24, 3), dtype=np.uint8)
    )
    page = r.page(png(image))
    re = r.ask("甲", page=page)
    assert re.sites == (0, 1)
    assert re.boxes == [[2, 3, 14, 13], [8, 3, 20, 13]]
    saved = re.export()
    saved.save(tmp_path / "reading")
    out = tmp_path / "reading"
    doc = json.loads((out / "reading.json").read_bytes())
    assert doc["ink"] == re.ink and doc["readback"] == "乙乙"
    wire = Carrier.receive(lexicon(), (out / "answer.eqg").read_bytes())
    assert wire.ink == re.glyphs and wire.characters == (None, None)
    for mark, box in zip(wire.ink.cells, re.boxes, strict=True):
        assert mark.rgba == image.crop(box).convert("RGBA").tobytes()
    assert r.ask("乙", page=page).glyphs == wire.ink
    assert r.ask("乙", page=out / "answer.eqg").glyphs == wire.ink
    assert r.ask("乙", page=out / "source.eqg").glyphs == wire.ink
    original = saved.files["answer.png"]
    with Image.open(BytesIO(original)) as f:
        f.putpixel(tuple(doc["answer_rectangles"][0][:2]), (0, 0, 0, 0))
        with pytest.raises(ArithmeticError):
            w.verify(wire.payload, png(f), doc["answer_rectangles"], wire.ink)
    with pytest.raises(FileExistsError):
        saved.save(out)
    page.picture.putpixel((0, 0), (1, 2, 3))
    with pytest.raises(ValueError, match="changed"):
        r.ask("甲", page=page)


def test_question_paths_and_aliases(monkeypatch):
    fixture(monkeypatch)
    r = reader()
    q = r.question("甲乙 甲")
    eqg = q.transport()
    assert np.array_equal(q.view.marks, r.question(eqg).view.marks)
    assert q.view.marks[:, 0].tolist() == [1, 0, -1, 1]
    assert r.question([0]).view.marks.shape[0] > 0
    assert q.take().cells[0] == q.take().cells[3]
    assert np.array_equal(r.page("甲乙").view.marks[:, :10], q.view.marks[:2, :10])
    with pytest.raises(ValueError):
        r.ask("乙", page=eqg[:-1])
    with pytest.raises(ValueError):
        r.ask("甲", page=[False])
    with pytest.raises(ValueError):
        r.ask("甲" * 97, page=eqg)
    with pytest.raises(ValueError):
        r.question("  ")
    with pytest.raises(ValueError):
        r.question("\u200b")


def test_unknown_glyph_is_not_its_user_label(monkeypatch):
    fixture(monkeypatch)
    p = Image.new("RGBA", (18, 8), (200, 27, 15, 144))
    a = Glyph.from_image(p, text="乙", suggested="甲")
    b = Glyph.from_image(p, text="甲")
    r = reader()
    x = r.ask("甲", page=Folio((a, a)))
    y = r.ask("乙", page=Folio((b, b)))
    assert x.glyphs == y.glyphs and x.glyphs.cells[0].text is None
    assert x.export().files["answer.eqg"] == y.export().files["answer.eqg"]
    assert x.glyphs.cells[0].rgba == p.tobytes()


def test_empty_and_file_limits(monkeypatch):
    fixture(monkeypatch)
    page = Image.new("RGB", (30, 25), "white")
    r = reader()
    reply = r.ask("甲", page=page)
    assert reply.stop == "no_marks" and not reply.text
    assert "answer.png" not in reply.export().files
    with pytest.raises(ValueError, match="question"):
        r.ask(page, page="乙")
    with pytest.raises(ValueError):
        r.page(Image.new("L", (1, 32769)))
    with pytest.raises(ValueError):
        r.page(b"eqglyph\x01")


def test_release_detects_modified_files(tmp_path):
    data = {
        "format": w.SPEC,
        "files": {},
        "labels": ["a"] * 7900,
        "centre_threshold": 0.2,
        "temperature": 1.0,
        "font": pages.sha(w.FONT.read_bytes()),
    }
    for name in w.FILES:
        raw = pages.bitmap("甲") + b"\0\0"
        (tmp_path / name).write_bytes(raw)
        data["files"][name] = pages.sha(raw)
    raw = json.dumps(data).encode()
    (tmp_path / w.NAME).write_bytes(raw)
    loaded, table, sha = w.load_spec(tmp_path, pages.sha(raw))
    assert loaded == data and sha == pages.sha(raw) and table[pages.bitmap("甲")] == 0
    with pytest.raises(ValueError):
        w.load_spec(tmp_path, "0" * 64)
    (tmp_path / w.FILES[0]).write_bytes(b"")
    with pytest.raises(ValueError, match="digest"):
        w.load_spec(tmp_path, sha)
