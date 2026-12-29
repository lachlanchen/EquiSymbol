from types import SimpleNamespace
import numpy as np
from PIL import Image
import pytest
from equisymbol.reading_on import long_grid as g, print_grid as basis
from radial.stream_folio import Glyph
from equisymbol.visual_dialogue import print_run


def bank():
    x = np.random.default_rng(36081).integers(2, size=(5, 32, 32), dtype=np.uint8)
    return x, basis.Grid(np.packbits(x[:4].reshape(4, -1), axis=1))


def page(n, *, unknown=True):
    tiles, table = bank()
    w = min(64, n)
    count = (n + w - 1) // w
    pic = Image.new("RGBA", (7 + 32 * w + 5, 14 + 41 * count), (56, 145, 124, 0))
    places = []
    # Every 31st tile is absent from the supplied bank. Visible ink and
    # all alpha bytes at these addresses must survive the round trip.
    for j in range(n):
        row, col = divmod(j, w)
        x, y = 7 + 32 * col, 11 + row * 41
        index = 4 if unknown and j % 31 == 6 else j % 4
        cell = Image.fromarray(255 - 255 * tiles[index]).convert("RGBA")
        if index == 4:
            cell.putpixel((0, 0), (147, 61, 203, 75))
        pic.paste(cell, (x, y))
        places.append((x, y, x + 32, y + 32))
    return pic, table, tuple(places)


@pytest.mark.parametrize("rows", [1, 3, 16, 32, 53, 124])
def test_band_boundaries(rows):
    picture, table, boxes = page(141, unknown=False)
    mask = g.mask_for(picture)
    observed = g.bands(mask, table.table, max_pixels=(rows + 31) * mask.shape[1])
    whole = basis.find(mask, table.table)
    assert [tuple(v[:2]) for v in observed] == [(y, x) for x, y, _, _ in boxes]
    assert np.array_equal(observed, whole)


def test_sparse_bands_and_refusals():
    pic = Image.new("L", (320, 272), 255)
    glyphs, grid = bank()
    assert g.plan(grid, pic).status == "blank"
    pic.paste(Image.fromarray(255 - glyphs[0] * 255), (5, 6))
    pic.paste(Image.fromarray(255 - glyphs[1] * 255), (7, 49))
    assert g.plan(grid, pic).status == "incomplete"  # incompatible phases
    with pytest.raises(ValueError):
        g.mask_for(Image.new("1", (8193, 32)))
    with pytest.raises(ValueError):
        g.bands(g.mask_for(pic), grid.table, max_pixels=900)
    assert g.bands(np.zeros((31, 300), np.uint8), grid.table).shape == (0, 3)


def test_long_columns_are_lossless():
    picture, grid, boxes = page(530)
    assert grid.locate(picture).status == "long"
    field, report = g.Column(SimpleNamespace(base=None, grid=grid)).field(picture)
    assert report["cells"] == 530 and report["phase"] == 7
    assert report["matched"] < report["foreground"]
    assert field.boxes == boxes
    assert print_run.recover(picture, boxes) == field.ink
    assert field.ink.cells[6] == Glyph.from_image(picture.crop(boxes[6]))
    assert field.ink.cells[6].original().getpixel((0, 0)) == (147, 61, 203, 75)


def test_width_limit_and_large_crossing():
    # Over eight megapixels. The central band boundary crosses a printed row.
    pic, table, boxes = page(g.LIMIT + 1, unknown=False)
    assert g.plan(table, pic).status == "long"
    with pytest.raises(ValueError, match="8192"):
        g.Column(SimpleNamespace(base=None, grid=table)).field(pic)
    pic.paste("white", boxes[-1])
    loc = g.plan(table, pic)
    assert loc.boxes == boxes[:-1] and loc.foreground == loc.matched


def test_two_indistinguishable_horizontal_phases_refused():
    mask = np.zeros((2, 32, 32), np.uint8)
    mask[0, :, 10:20] = 1
    mask[1, :, 9:19] = 1
    grid = basis.Grid(np.packbits(mask.reshape(2, -1), axis=1))
    pic = Image.new("L", (36, 32), 255)
    pic.paste(Image.fromarray(255 - 255 * mask[0]), (1, 0))
    assert g.plan(grid, pic).status == "ambiguous"
