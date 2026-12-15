import pytest
from PIL import Image, ImageDraw, ImageOps
from radial.ilm import line_geometry as geo


def test_mixed_scales_and_lost_background():
    im = Image.new("L", (421, 130), 255)
    p = ImageDraw.Draw(im)
    p.rectangle((31, 40, 231, 57), fill=22)
    p.rectangle((41, 34, 45, 36), fill=22)
    p.rectangle((30, 78, 330, 100), fill=22)
    for img in (im, ImageOps.invert(im)):
        ink = geo.ink(img.convert("RGBA"))
        assert geo.bands(ink) == ((34, 58), (78, 101))
        for y0, y1 in geo.bands(ink):
            for w in (None, 160, 416):
                r = geo.normalize_line(ink, y0, y1, width=w)
                assert r.picture.height == 32 and r.picture.width % 8 == 0
                for x in (31.5, 43.24, 195.75):
                    assert r.source(r.place(x)) == pytest.approx(x)


def test_blank_and_too_long():
    assert geo.bands(geo.ink(Image.new("RGBA", (40, 40)))) == ()
    with pytest.raises(ValueError):
        geo.normalize_line(Image.new("L", (720, 31)), 0, 31)
    strip = Image.new("L", (8192, 10), 0)
    ImageDraw.Draw(strip).rectangle((2, 1, 7922, 2), fill=177)
    with pytest.raises(ValueError):
        geo.normalize_line(strip, 1, 3)
