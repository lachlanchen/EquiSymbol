import json
from dataclasses import replace

from PIL import Image
import pytest

from equisymbol import ILM, Glyph, Pieces, Folio
from equisymbol.vision import VisualInput, archive, save
from equisymbol.lines import Reading, Decision, _packed
from radial.stream_folio import png
from radial.stream_ink_sheet import sheet, unpack


@pytest.fixture
def photo():
    return Image.new("RGBA", (6, 4), (2, 10, 44, 179))


@pytest.fixture
def reading(photo):
    obs = Glyph.from_image(photo)
    blank = Glyph.from_image(Image.new("L", (4, 4), 255))
    printed = Glyph.from_image(Image.new("L", (4, 5), 60))
    d = Decision(2, 2.0, 6.0, 0.8, 0.0, (), 1, 0.7, 1, True)
    return Reading(_packed((obs, obs)), (d, replace(d, local=None)), (blank, printed))


def test_stream_preserves_anonymous_pictures(reading, photo):
    calls = []

    class Measured:
        def read(self, im, match):
            assert im.tobytes() == photo.tobytes()
            calls.append(match)
            return reading

    v = VisualInput(reader=Measured(), match=False)
    ilm = ILM(layer=v)
    assert v.observe(photo) is reading
    assert ilm.stream(reading) is reading.working
    assert ilm.stream(reading.original) is reading.original
    assert ilm.stream(png(photo)).fingerprint == reading.working.fingerprint
    assert ilm.stream(photo).cells == (reading.register[1], reading.original.cells[1])
    assert calls == [False, False, False]
    t = ilm.stream(Pieces.external([b"x"]), reading, photo, "y")
    assert len(t) == 6 and t.projection.cells == ("x", None, None, None, None, "y")
    assert calls == [False] * 4


def test_precut_ink_does_not_need_model(reading):
    layer = VisualInput(weights=("does-not-exist", ""))
    v = reading.original.visual
    for data in (v, sheet(v), v.framed()):
        assert layer.stream(data).visual.fingerprint == v.fingerprint
    with pytest.raises(ValueError, match="explicit cuts"):
        layer.observe(v.framed())
    assert "eye" not in layer.__dict__
    assert len(layer.stream(Glyph.from_image(v.cells[0].original()))) == 1


def test_dual_bundle_reentry_and_no_names(reading, tmp_path, monkeypatch):
    def forbidden():
        raise AssertionError("Text projection requested")

    monkeypatch.setattr("equisymbol.lines.lexicon", forbidden)
    p = tmp_path / "out"
    report, files = archive(reading, pictures_only=True)
    assert "projection" not in report
    assert report["count"] == 2
    save(p, report, files)
    for name, tape in (("observed", reading.original), ("working", reading.working)):
        assert unpack((p / f"{name}.html").read_bytes()).fingerprint == tape.visual.fingerprint
        assert Folio.read((p / f"{name}.png").read_bytes()).fingerprint == tape.visual.fingerprint
    data = json.loads((p / "result.json").read_text())
    assert [h["slot"] for h in data["decisions"]] == [1, None]
    with pytest.raises(FileExistsError):
        save(p, report, files)
    with pytest.raises(ValueError):
        save(tmp_path / "broken", report, {**files, "working.png": b"x"})
    assert not (tmp_path / "broken").exists()


def test_split_round_trip(reading, monkeypatch):
    monkeypatch.setattr("equisymbol.vision.CELLS", 1)
    report, files = archive(reading, pictures_only=True)
    s = report["streams"]["working"]
    assert len(s["sheets"]) == 2 and len(s["frames"]) == 2
    assert Folio.join([files[k] for k in s["frames"]]).fingerprint == reading.working.visual.fingerprint


def test_bad_input_rejected_without_opening_model():
    layer = VisualInput()
    for parts in ((), (b"not a picture",), (None,) * 257):
        with pytest.raises((OSError, ValueError)):
            layer.stream(*parts)
    assert "eye" not in layer.__dict__
