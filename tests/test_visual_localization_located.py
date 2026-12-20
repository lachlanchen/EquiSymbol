from types import SimpleNamespace
import numpy as np
import pytest
from PIL import Image
from equisymbol import located as loc


def paper():
    state = np.random.default_rng(50223)
    b = state.integers(0, 256, size=(110, 230, 4), dtype="u1")
    b[5, 10, :] = [31, 255, 33, 0]
    return Image.fromarray(b)


def test_return_opaque_without_camera(monkeypatch):
    rgba = paper()
    source = loc.source_image(loc.png(rgba))
    assert source.tobytes() == rgba.tobytes()
    assert loc.paper(source).getpixel((10, 5)) == (255, 255, 255)
    boxes = [(4, 2, 90, 58), (105, 2, 140, 58), (150, 2, 205, 58)]
    frames = loc.Regions(np.array(boxes), np.zeros(3), np.ones(3))
    r = SimpleNamespace(proposals=frames, origin=source)
    result = loc.Reader.output(None, r, loc.Match(0, 2, -0.27), spell=False)
    assert len(result.original) == 2 and len(result.reading) == 0
    for glyph, box in zip(result.original.cells, boxes):
        assert glyph.rgba == rgba.crop(box).tobytes()
    with pytest.raises(ValueError):
        loc.Reader.output(None, r, loc.Match(0, 4, -1.0), spell=False)
    # Arbitrary unknown ink returns through the intermediate display.
    painted = loc.strip(result.original)
    assert loc.source_image(painted).mode == "RGBA"
    assert loc.Folio.read(result.original.framed()) == result.original


def test_empty_and_nonempty_optical_paths(monkeypatch):
    rgba = paper()
    boxes = ((4, 2, 90, 58), (105, 2, 140, 58), (150, 2, 205, 58))
    frames = loc.Regions(np.array(boxes), np.array([0, 0, 0]), np.ones(3))
    align = loc.sv.Words(
        frames.boxes,
        frames.lines,
        frames.scores,
        np.asarray([[0, 10, 30, 1], [0, 31, 50, 3], [2, 8, 29, 2]]),
        np.ones(3),
    )
    observed = loc.original(rgba, boxes)
    atlas = tuple(
        loc.Glyph.from_image(Image.new("RGB", (32, 32), (k, 0, 0))) for k in range(95)
    )
    monkeypatch.setattr(loc.plane, "atlas", lambda: atlas)
    z = loc.subdivide(rgba, observed, boxes, align, atlas)
    assert z.owner == (0, 0, 1, 2)
    assert z.uncertain == (3,)
    assert z.divided.cells[2] == z.reading.cells[3] == observed.cells[1]
    assert z.spelling() == '!# \ufffc "'
    assert z.coordinates[2] == boxes[1]
    assert all(
        g.rgba == rgba.crop(b).tobytes()
        for g, b in zip(z.divided.cells, z.coordinates, strict=True)
    )


def test_no_proposals():
    a = loc.Reader.output(None, SimpleNamespace(frame=None), None)
    assert len(a.original) == 0 and a.spelling() == ""
    with pytest.raises(ValueError):
        loc.Reader.output(None, SimpleNamespace(frame=object()), None)
    with pytest.raises(ValueError):
        loc.original(paper(), [(0, 0, 231, 4)])
    with pytest.raises(ValueError):
        loc.strip(loc.Folio(()))


def test_strip_ignores_suggested_identity():
    g = loc.Glyph.from_image(paper())
    a = loc.Folio((g,))
    b = loc.Folio((loc.Glyph(g.width, g.height, g.rgba, text="x", suggested="a"),))
    assert loc.strip(a) == loc.strip(b)
