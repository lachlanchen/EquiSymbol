import pytest
from PIL import Image, ImageDraw
from equisymbol.visual_dialogue import paper_view as v, layout, reading


def receipt(size=(400, 604)):
    im = Image.new("RGB", size, "white")
    pen = ImageDraw.Draw(im)
    for y in range(90, 372, 20):
        pen.text((89, y), "Two albums.  42.80", fill="black")
    return im


def test_global_proposal():
    a = v.select(receipt())
    assert a.selected and a.kept == a.dark and v.area(a.box) < 100000
    assert not v.select(Image.new("RGB", (200, 200), "black")).selected
    assert not v.select(Image.new("RGB", (200, 200), "white")).selected
    assert not v.select(Image.new("RGB", (20, 240), "white")).selected
    im = receipt()
    ImageDraw.Draw(im).rectangle((0, 0, 399, 603), outline="black", width=5)
    assert not v.select(im).selected


def test_band_partition():
    pieces = list(v.bands((0, 0, 5123, 8008)))
    assert sum(map(v.area, pieces)) == 5123 * 8008 and len(pieces) > 1
    assert max(map(v.area, pieces)) <= v.ink.MAX_PIXELS
    assert all(a[3] == b[1] for a, b in zip(pieces, pieces[1:]))


def test_edges():
    assert v.project((0, 0, 101, 500), (101, 500), (40, 21, 233, 743)) == (
        40,
        21,
        233,
        743,
    )
    assert v.project((3, 2, 4, 3), (10, 10), (0, 20, 11, 34)) == (3, 22, 5, 25)
    with pytest.raises(ValueError):
        v.project((3, 2, 11, 6), (10, 10), (0, 20, 11, 34))


def test_original_marks():
    photo = receipt()
    f = v.select(photo)
    proxy = photo.crop(f.box).resize((64, 320))
    display = reading.take(
        layout.Page.take(
            proxy,
            [
                layout.Place((1, 2, 49, 37), 0, 0.6),
                layout.Place((3, 5, 54, 89), 0, 0.3),
            ],
        )
    )
    s = v.Sheet(reading.png(photo), f, display, 20)
    layer = s.take(0, 2)
    assert layer.glyphs.cells == tuple(s.marks())
    assert layer.spelling() is None
    for b, g in zip(s.boxes, layer.glyphs.cells, strict=True):
        assert photo.crop(b).convert("RGBA").tobytes() == g.rgba
    assert s.stream.picture().tobytes() == proxy.tobytes()
    with pytest.raises(ValueError):
        s.take(0, False)
    with pytest.raises(ValueError):
        s.take(0, 3)


def test_alpha_is_paper():
    im = Image.new("RGBA", (18, 13), (0, 128, 250, 0))
    im.putpixel((3, 5), (0, 10, 20, 255))
    raw = v.decode(reading.png(im))
    assert raw.getpixel((5, 5)) == (255, 255, 255)
    assert raw.getpixel((3, 5)) == (0, 10, 20)
