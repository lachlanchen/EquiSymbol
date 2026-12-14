from io import BytesIO
from types import SimpleNamespace

from PIL import Image
import pytest

from radial import capture_marks as app
from radial.stream_folio import png, Glyph, Folio
from radial.stream_ink_sheet import unpack


def test_require_both_complete_gates():
    d = {
        k: True
        for k in "pair squeezed long native variable aspect whole pages accepted_reconstructed singles".split()
    }
    x = {
        "checks": {"repeat": {"checked": dict(d, book=True)}, "additional": {"checked": d}},
        "eligible": True,
        "admission": True,
    }
    assert app.admissible(x)
    x["checks"]["repeat"]["checked"]["book"] = False
    assert not app.admissible(x)
    x["checks"]["repeat"]["checked"]["book"] = True
    del d["pages"]
    assert not app.admissible(x)


@pytest.mark.parametrize("axis", [0, 1])
def test_cut_joins_every_pixel_without_names(axis):
    im = Image.new("RGBA", (72, 65), (224, 45, 5, 0))
    for i in range(60):
        im.putpixel((i, i), (4, 31, 26, 255))
    raw = png(im)
    sides = [(0, 0, 72, 20), (0, 20, 72, 65)] if axis == 1 else [(0, 0, 36, 65), (36, 0, 72, 65)]
    parts = tuple(Glyph.from_image(im.crop(box)) for box in sides)
    camera = SimpleNamespace(
        inspect=lambda b: SimpleNamespace(index=[dict(mode="run", run_axis=axis)], visual=Folio(parts))
    )
    data, info = app.capture(camera, raw)
    assert info["reassembled"] and "stream.eqg" not in data
    assert unpack(data["stream.html"]) == Folio(parts)
    with Image.open(BytesIO(data["reassembled.png"])) as result:
        assert result.tobytes() == im.tobytes()
    parts = parts[::-1]
    with pytest.raises(ArithmeticError, match="differ"):
        app.capture(camera, raw)


def test_keep_uncertain_pictures_and_distinguish_page_from_line():
    photo = Image.new("RGBA", (30, 39), "gray")
    raw = png(photo)
    item = Glyph.from_image(photo)
    desc = dict(mode="whole")
    camera = SimpleNamespace(inspect=lambda b: SimpleNamespace(index=[desc], visual=Folio((item,))))
    data, info = app.capture(camera, raw)
    assert info["reassembled"] and "reassembled.png" in data
    desc["mode"] = "compact"
    data, info = app.capture(camera, raw)
    assert not info["reassembled"] and "reassembled.png" not in data


def test_admission_seal_cannot_be_bypassed(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "DECISION", "")
    with pytest.raises(ValueError, match="signed"):
        app.load(root=tmp_path, research=True)
