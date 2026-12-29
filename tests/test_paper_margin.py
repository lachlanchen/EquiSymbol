import itertools
from types import SimpleNamespace
import numpy as np
from PIL import Image, ImageOps
import pytest
from equisymbol import paper_margin as p
from equisymbol.ink_span.camera import Sequence


def test_crop_all_masks_and_subintervals():
    for n in range(1, 10):
        boxes = [(a, 0, b, 2) for a in range(n) for b in range(a + 1, n + 1)]
        for row in itertools.product([223, 224], repeat=n):
            a = np.array([(225,) * n, row], dtype=np.uint8)
            trimmed = p.crop(a, boxes)
            assert p.crop(a, trimmed) == trimmed
            for (x, y, r, b), (u, t, v, w) in zip(boxes, trimmed, strict=True):
                idx = [i for i in range(x, r) if row[i] < 224]
                if not idx:
                    assert (u, v) == (x, r)
                else:
                    assert (u, v) == (max(x, min(idx) - 1), min(r, max(idx) + 2))
                    assert x <= u <= min(idx) <= max(idx) < v <= r
                assert y == t and b == w


def test_luminance_uses_composite_and_keeps_colour_after_projection():
    im = Image.new("RGBA", (31, 18), (3, 8, 1, 0))
    im.paste((202, 48, 75, 255), (8, 3, 21, 16))
    layer = p.frame(p.camera.gray(im))
    assert layer.box == (8, 3, 21, 16)
    assert layer.image.size == (29, 29)
    shifted = ImageOps.expand(im, border=(27, 11, 9, 8), fill=(249, 236, 238, 255))
    other = p.frame(p.camera.gray(shifted))
    assert np.array_equal(layer.image, other.image)
    boxes = [(4, 5, 20, 15), (20, 7, 24, 25)]
    x, y = layer.project(boxes), other.project(boxes)
    assert x == [(8, 3, 20, 10), (20, 3, 21, 16)]
    for a, b in zip(x, y, strict=True):
        assert im.crop(a).tobytes() == shifted.crop(b).tobytes()
        assert im.crop(a).getpixel((0, 0)) == (202, 48, 75, 255)
    with pytest.raises(ValueError):
        layer.project([(0, 0, 8, 8)])
    assert p.frame(Image.new("L", (2, 2), 224)) is None


def test_translation_commutes_with_the_full_row_map():
    rng = np.random.default_rng(30561)
    for _ in range(230):
        h, w = map(int, rng.integers(5, 75, 2))
        g = rng.integers(224, 256, (h, w), dtype=np.uint8)
        i, j = rng.integers(1, h - 1, 14), rng.integers(2, w - 1, 14)
        g[i, j] = rng.integers(0, 224, 14)
        x, y = map(int, rng.integers(0, 20, 2))
        out = rng.integers(224, 256, (h + y + 14, w + x + 10), dtype=np.uint8)
        out[y : y + h, x : x + w] = g
        a, b = p.frame(g), p.frame(out)
        assert a.image.size == b.image.size and a.image.tobytes() == b.image.tobytes()
        sx, sy = a.image.size
        cells = [(0, k, sx, k + 1) for k in range(8, sy - 8)]
        for pp, qq in zip(
            p.crop(g, a.project(cells)), p.crop(out, b.project(cells)), strict=True
        ):
            assert tuple(z + u for z, u in zip(pp, (x, y, x, y), strict=True)) == qq


def test_neural_slots_are_never_replaced(monkeypatch):
    image = Image.new("RGB", (22, 8), (252, 248, 246))
    image.paste((76, 61, 53), (8, 1, 12, 7))
    leaf = SimpleNamespace(picture=image, adaptive=True)
    a, b, c = object(), object(), object()

    def alt(net, eye, sheet, method):
        return Sequence([(0, 0, *sheet.size)], a, b, c)

    monkeypatch.setattr(p.gm, "scan", alt)
    q = p.Optics(None, "density", "test")
    r = q.see(None, leaf)
    assert (
        r.boxes == [(8, 1, 12, 7)]
        and r.vectors is a
        and r.layout is b
        and r.reliability is c
    )
    assert p.Optics(None, "density", "test", False).see(None, leaf).boxes == [
        (7, 0, 13, 8)
    ]
    with pytest.raises(ValueError):
        p.crop(p.camera.gray(image), [(0, 0, 40, 8)])
