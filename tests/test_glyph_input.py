from dataclasses import replace
import json
from types import SimpleNamespace

from PIL import Image
import pytest

from radial import glyph_input as gi
from radial.stream_folio import Folio, png
from radial.stream_codec import StreamCodec


def mark(seed=1):
    pic = Image.new("RGBA", (23, 19), (1, seed, 8, 0))
    pic.putpixel((1, 1), (1, 41, 8, 128))
    return png(pic)


def test_stream_without_lexicon(monkeypatch, tmp_path):
    def denied(*a, **kw):
        raise AssertionError("Unexpected codec")

    monkeypatch.setattr(StreamCodec, "load", denied)
    layer = gi.GlyphInput()
    paper = gi.as_glyph(mark())
    labelled = replace(paper, text="甲", suggested="中", confidence=1.0, line=3, method="proposed")
    doc = layer.inspect("文字", labelled, "क्रीड़ा", Folio((labelled,)))
    assert all(x.anonymous() == x for x in doc.visual.cells)
    assert doc.index[1]["start"] == 2 and doc.visual.cells[2] == paper == doc.visual.cells[-1]
    assert doc.visual.cells[2].pixels()[0, 0, :].tolist() == [1, 1, 8, 0]
    out = layer.export(doc)
    assert "input.eqg" not in out and layer.unpack(out["input.html"]) == doc.visual
    changed = gi.as_glyph(mark(7))
    assert layer("文字", changed, "क्रीड़ा", Folio((paper,))) != doc.visual
    assert layer("文字", paper, "क्रीड़ा", paper) == doc.visual
    assert not {"camera", "symbols"}.intersection(vars(layer))
    g = tmp_path / "g.png"
    g.write_bytes(mark())
    target = tmp_path / "mixed"
    info = gi.execute(
        [("--text", "文字"), ("--glyph", str(g)), ("--text", "क्रीड़ा"), ("--glyph", str(g))], target
    )
    assert info["visual"] == doc.visual.fingerprint
    assert json.loads((target / "index.json").read_text())["cells"] == len(doc.visual)
    with pytest.raises(FileExistsError):
        gi.execute([("--text", "foo")], target)


def test_reentry_order(tmp_path, monkeypatch):
    f = tmp_path / "g.png"
    f.write_bytes(mark())
    target = tmp_path / "first"
    monkeypatch.setattr(
        "sys.argv",
        ["glyph_input", "--text", "一", "--glyph", str(f), "--text", "two", "--output", str(target)],
    )
    gi.main()
    layer = gi.GlyphInput()
    current = layer("一", gi.as_glyph(mark()), "two")
    assert layer.unpack((target / "input.html").read_bytes()) == current
    paths = [("--frame", str(p)) for p in sorted(target.glob("input-*.png"))]
    paths.append(("--stream", str(target / "input.html")))
    nextdir = tmp_path / "next"
    gi.execute(paths, nextdir)
    assert layer.unpack((nextdir / "input.html").read_bytes()) == layer(current, current)


@pytest.mark.parametrize("value", [None, 234, "", b"", Folio(())])
def test_bad_value(value):
    with pytest.raises(ValueError):
        gi.GlyphInput()(value)


def test_automatic_and_removed_coordinates():
    layer = gi.GlyphInput()
    paper = gi.as_glyph(mark())
    view = SimpleNamespace(visual=Folio((paper,)), origins=(None,), boxes=((0, 0, 23, 19),))
    seen = SimpleNamespace(view=lambda *, regions: view if regions else None, turns=0, skew=0)
    layer.camera = SimpleNamespace(observe=lambda b: seen)
    layer.route = "compact"
    mixed = layer.inspect("先", mark(), "后")
    assert mixed.visual.cells[1] == paper and mixed.index[1]["boxes"] == view.boxes
    assert layer("先", paper, "后") == mixed.visual
    view.boxes = ((0, 0, 23, 20),)
    with pytest.raises(ArithmeticError):
        layer(mark())
    view.boxes = (None,)
    with pytest.raises(ArithmeticError):
        layer(mark())


def test_select_pins_and_speed(tmp_path):
    root = tmp_path

    def dump(f, b):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b)
        return gi.digest(b)

    cam = "radial/stream_image_input.py"
    pin = dump(root / cam, b"original code")
    records = {
        k: {v: {"pages": 490, "exact": 490} for v in ("scalar", "detect")} for k in ("compact", "line")
    }
    record = dict(
        bindings=dict(files={cam: pin}, original=gi.ORIGINAL, protocol=gi.PROTOCOL),
        choice="compact",
        counts=records,
        cold={k: dict(model_bytes=n) for k, n in [("compact", 18), ("line", 10)]},
        warm={k: dict(median=n) for k, n in [("compact", 0.7), ("line", 0.5), ("original", 1.0)]},
    )

    def run():
        key = dump(root / gi.DIRECTORY / "result.json", json.dumps(record).encode())
        return gi.select(key, root)

    with pytest.raises(ValueError):
        run()
    records["line"]["detect"]["exact"] -= 1
    assert run() == "compact"
    record["warm"]["compact"]["median"] = 1.1
    record["choice"] = "original"
    assert run() == "original"
    dump(root / cam, b"changed")
    with pytest.raises(ValueError):
        run()
