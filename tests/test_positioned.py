"""No weights needed. The page model owns the detector, never reads names."""

from dataclasses import replace
import numpy as np
from PIL import Image
import pytest

from equisymbol.visual_dialogue import layout as l
from radial.stream_folio import Glyph, Folio


def raster():
    return Image.fromarray(
        np.random.default_rng(5).integers(256, size=(64, 100, 3), dtype=np.uint8)
    )


def test_disjoint_and_overlapping_layers():
    x = raster()
    places = [
        l.Place((3, 2, 10, 32), 0, 0.8),
        l.Place((8, 2, 15, 33), 0, 0.52),
        l.Place((6, 45, 55, 63), 1, 0.9),
    ]
    page = l.Page.take(x, places)
    data = page.pack()
    restored = l.Page.unpack(data)
    assert restored == page and restored.render().tobytes() == x.tobytes()
    assert all(
        cell.original().convert("RGB").tobytes() == x.crop(p.box).tobytes()
        for cell, p in zip(restored.words.cells, places, strict=True)
    )
    words = np.array(restored.render("words"), dtype=np.int16)
    background = np.array(restored.render("paper"), dtype=np.int16)
    np.testing.assert_array_equal(
        255 - np.asarray(x, dtype=np.int16), 510 - words - background
    )
    erased = page.render(changes={0: None})
    assert erased.getpixel((4, 4)) == (255, 255, 255)
    assert erased.getpixel((8, 4)) == x.getpixel((8, 4))
    page2 = replace(
        page, words=Folio(tuple(replace(g, text="Y") for g in page.words.cells))
    )
    assert page2.render().tobytes() == x.tobytes()
    assert page2.pack() == data
    patch = Glyph.from_image(Image.new("RGB", (12, 12), "blue"))
    changed = page.render(changes={1: patch})
    assert changed.getpixel((11, 18)) == (0, 0, 255)
    assert x.tobytes() == page.render().tobytes()
    with pytest.raises(ValueError):
        page.render(changes={-1: patch})
    with pytest.raises(ValueError):
        page.render("paper", changes={0: patch})
    with pytest.raises(ValueError):
        l.Page.unpack({**data, "words.eqg": data["words.eqg"] + b"!"})


def test_undetected_ink_survives_from_paper():
    x = raster()
    page = l.Page.take(x, [])
    assert l.Page.unpack(page.pack()).render().tobytes() == x.tobytes()
    assert page.render("words").getextrema() == ((255, 255),) * 3
    assert page.render("paper").tobytes() == x.tobytes()


def test_validate_geometry_before_crop():
    x = raster()
    for b in [(1, 3, 13, 65), (1, 2, 1, 3), (-1, 2, 4, 5), (2.5, 1, 3, 7)]:
        with pytest.raises(ValueError):
            l.Page.take(x, [l.Place(b, 0, 0.5)])


def test_rectangles_with_varying_overlap():
    for seed in range(60):
        g = np.random.default_rng(seed)
        x = raster()
        boxes = [
            (
                int(g.integers(0, 49)),
                int(g.integers(0, 31)),
                int(g.integers(51, 100)),
                int(g.integers(33, 64)),
            )
            for _ in range(seed % 9)
        ]
        cut = l.Page.take(x, [l.Place(z, 0, 0.8) for z in boxes])
        assert cut.render().tobytes() == x.tobytes()
        assert (
            cut.render(changes=dict.fromkeys(range(len(boxes)))).tobytes()
            == cut.render("paper").tobytes()
        )


def test_census_reconstructs_pixel_union():
    from research.positioned import source as s
    from research.visual_dialogue import common as c

    image = raster()
    corners = [l.Place((0, 0, 10, 10), 0, 0.9), l.Place((5, 5, 11, 11), 0, 0.6)]
    x = s.check(image, l.Page.take(image, corners))
    assert x["overlap"] == 25 and x["covered"] == 111 and x["n"] == 2
    table = s.census(c.read(c.E / "panel.json")["cases"])
    assert len(table) == 1643
