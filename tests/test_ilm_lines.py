from dataclasses import replace
import numpy as np
import pytest
from PIL import Image, ImageDraw
import torch

from equisymbol import code, lines
from radial.ilm.line_boxes import Center, centers, boxes
from radial.ilm import line_geometry as layout
from radial.stream_folio import Glyph


def test_stable_detection_and_original_coords():
    a = np.zeros((80, 4))
    a[:, 0] = -10
    a[[10, 11, 13, 35, 45], 0] = [9, 9, 5, 8, 7]
    assert [p.index for p in centers(a)] == [10, 35, 45]
    a[1, 0] = np.nan
    with pytest.raises(ValueError):
        centers(a)
    ink = np.zeros((45, 180), dtype=np.uint8)
    ink[3:29, 11:31] = 200
    ink[3:29, 35:55] = 160
    b = layout.normalize_line(Image.fromarray(ink), 3, 29)
    pp = [Center(i, 0.98, b.place(x), 24, 0.0) for i, x in enumerate((21.0, 45.0))]
    assert boxes(b, pp, ink) == ((9, 3, 33, 29), (33, 3, 57, 29))


def test_confidence_gate_is_independent_of_dictionary():
    raw = code.encode([10, 11, 0])
    raw[1, :2] = (raw[1, :2] + 1) % 13
    peaks = [Center(i, 0.9, i, 18.0, float(i == 2)) for i in range(3)]
    p = torch.nn.functional.one_hot(torch.tensor(raw, dtype=torch.int64), 13).float() * 12
    h = list(lines.decisions(peaks, p.reshape(3, -1), flat=False))
    assert [v.slot for v in h] == [10, 11, 0]
    assert [v.uncertain for v in h] == [False, True, False]
    bad = lines.Hit(7, 0, 0.91, 5, 0.91, 0)
    assert replace(h[1], optical=bad).slot == 11
    assert replace(h[1], optical=replace(bad, gap=0.01, runner_up=0.90)).slot == 8
    f = torch.full((3, lines.net.ALPHABET), -8.0)
    f[0, 22] = 12
    k = list(lines.decisions(peaks, f, flat=True))
    assert [v.slot for v in k] == [22, None, 0]


class Example:
    flat = False

    def __call__(self, raw):
        assert raw.ndim == 3 and raw.amax() > 0
        n = raw.shape[2] // 2
        q = torch.zeros(1, n, 4)
        q[..., 0] = -10
        q[0, [11, 25], 0] = 12
        return q, torch.zeros(1, n, 96)

    def classify(self, x):
        assert len(x) == 2
        y = torch.tensor(code.encode([1, 2]), dtype=torch.long)
        return torch.nn.functional.one_hot(y, num_classes=13).float().reshape(2, 104) * 12


def test_no_name_two_lines_and_intervention():
    image = Image.new("RGBA", (92, 80), "white")
    pen = ImageDraw.Draw(image)
    for y in [7, 47]:
        pen.rectangle((10, y, 25, y + 25), fill="black")
        pen.ellipse((39, y, 56, y + 25), fill="black")
    r = object.__new__(lines.LineReader)
    r.net = Example()
    r.device = "cpu"
    r.register = tuple(
        Glyph.from_image(Image.new("RGB", (8, 8), color=c)) for c in ["white", "gold", "red"]
    )
    read = r.read(image)
    assert len(read.working) == len(read.original) == 4
    assert read.working.projection.holes == (0, 1, 2, 3)
    assert read.working.cells == r.register[1:] * 2
    q = read.quote(1, 3)
    for g, origin in zip(q.visual.cells, q.origin, strict=True):
        assert image.crop(origin["box"]).tobytes() == g.rgba
    assert read.working.replace(0, read.original.cells[0]).cells[0] == read.original.cells[0]
    assert q.visual.cells == read.original.cells[1:3]
    with pytest.raises(ValueError):
        r.read(Image.new("RGBA", (40, 40), "white"))
