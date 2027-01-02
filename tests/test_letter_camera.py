"""Exercise the physical boundary without a trained reader or evaluation page."""

from io import BytesIO
import numpy as np
import pytest
from PIL import Image, ImageFont, ImageOps
import torch
from torch import nn
from equisymbol.paired_stream import PairedStrip
from equisymbol.letter_parts import alphabet as a, camera as cam, marks
from research.letter_parts import print_pages as p
from radial.stream_folio import Folio, Glyph


@pytest.fixture(scope="module")
def face():
    return ImageFont.truetype(str(marks.FONT), p.PT)


@pytest.mark.parametrize(
    "line",
    [
        "Morgen fährt der Zug um zwölf. Kein Umsteigen nötig.",
        "Cuándo salió el último tren de la estación?",
        "Mấy giờ có chuyến tàu tiếp theo?",
        "i i i",
        "î",
        "Đ Á Í ó!",
    ],
)
def test_lines_without_hints(face, line):
    raw, places, n = p.print_field(line, face, width=235)
    photo = cam.picture(raw)
    assert len(line) == len(places)
    assert all(bool(place) == (char != " ") for char, place in zip(line, places))
    assert len(p.rows(line, face, 235)) == n
    regions, lines = cam.resolve(photo)
    assert len(regions) == len(lines) == n
    for x, w, body in lines:
        assert x.dtype == np.uint8 and x.shape[0] == 32 and x.shape[1] % 16 == 0
        assert x.max() > 128 and x.min() == 0 and w < x.shape[1]
    inverse = ImageOps.invert(photo.convert("L"))
    assert cam.resolve(inverse)[0] == regions


def test_nonprinting(face):
    order = list(p.visual_positions("V אבג 1"))
    assert order.index(4) < order.index(2)
    text = "a\u200bb cd\u00ade"
    raw, places, _ = p.print_field(text, face)
    assert not places[1] and not places[-2]
    assert Image.open(BytesIO(raw)).info == {}


def test_partition():
    rng = np.random.default_rng(104)
    for n in [1, 2, 20, 99]:
        w = n + 30
        body = rng.integers(0, 256, (32, w), dtype=np.uint8)
        for position in (-100, 0, 1, 20, 100):
            cuts = cam.partition(
                body, w, [(3, position + i, position + i + 1) for i in range(n)]
            )
            assert len(cuts) == n + 1 and cuts[0] == 0 and cuts[-1] == w
            assert all(a < b for a, b in zip(cuts, cuts[1:]))
    with pytest.raises(cam.Unreadable):
        cam.partition(body, w, [])


class Fixture(nn.Module):
    """A supplied time lattice for an optical unit test."""

    def __init__(self, path):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))
        self.path = path

    def forward(self, x):
        b, _, w = x.shape
        out = torch.zeros((b, w // 4, a.COUNT))
        for i, k in enumerate(self.path):
            out[0, 2 + i, k] = 1
        return out


def test_camera_pixels(face):
    raw, _, n = p.print_field("Alpha leaf", face, 79)
    assert n == 2
    x = a.IDS["A"]
    w = a.IDS[" "]
    cap = cam.Camera(Fixture([w, x, x, 0, x, 0, a.OTHER, w]))(raw)
    assert len(cap.cuts) == 7 and cap.cuts[3] is None
    reopened = PairedStrip.loads(cap.stream.eqr)
    assert reopened == cap.stream
    for i in (2, 6):
        assert reopened.original.cells[i] == reopened.reading.cells[i]
    assert reopened.reading.cells[3] == marks.palette().glyphs[" "]
    assert len(cap.paths) == len(cap.regions) == 2
    assert cam.witness(cam.picture(raw), reopened, cap.cuts) == 6
    with pytest.raises(ValueError):
        cam.witness(cam.picture(raw), reopened, [None] * 7)
    with pytest.raises(ValueError):
        cam.witness(Image.new("RGBA", cap.size), reopened, cap.cuts)
    with pytest.raises(cam.Unreadable):
        cam.Camera(Fixture([0, 0]))(raw)
    with pytest.raises(cam.Unreadable):
        cam.Camera(Fixture([x]))(Image.new("L", (32, 32), 250))


def test_marks():
    bank = marks.palette()
    g = Folio(tuple(bank.glyphs.values()))
    assert bank.show(g.cells) == a.SYMBOLS
    assert bank.show(bank.typed("ho\u0301  e\u0302\u0301").reading.cells) == "hó ế"
    assert PairedStrip.loads(PairedStrip(g, g).eqr).original == g
    line = Folio((Glyph.from_image(Image.new("RGB", (17, 20), "red")),))
    assert bank.emit(iter([a.OTHER]), line).reading == line
    for bad in (0, -1, a.OTHER + 1):
        with pytest.raises(ValueError):
            bank.emit(iter([bad]), line)
    with pytest.raises(ValueError):
        bank.typed(" ")
