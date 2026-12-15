import pytest
import numpy as np
from radial.ilm.baseline import cell


def test_directed_cell():
    assert cell((10, 20), 3, 10, 8, -2) == (10, 12, 13, 22)
    assert cell((10, 20), 3, 10, 8, -2, direction=(-1, 0)) == (7, 18, 10, 28)
    assert cell((10, 20), 3, 10, 8, -2, direction=(0, 1)) == (8, 20, 18, 23)
    assert cell((10, 20), 3, 10, 8, -2, direction=(0, -2)) == (2, 17, 12, 20)


def test_rotation_before_or_after_position():
    for vector in ((1, 0), (0, 1), (2, -3), (-0.1, 0.7)):
        x, y = vector
        a, b, c, d = cell((37, 42), 8, 17, 0.76, -0.24, direction=vector)
        after = cell((163, 258), 8, 17, 0.76, -0.24, direction=(-x, -y))
        np.testing.assert_allclose(after, (200 - c, 300 - d, 200 - a, 300 - b), atol=1e-11, rtol=0)


def test_invalid():
    for bad in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError):
            cell((1, 2), bad, 10, 5, -1)
        with pytest.raises(ValueError):
            cell((1, 2), 4, 10, bad, -1)
    with pytest.raises(ValueError):
        cell((1, 2), 4, 10, 5, -1, direction=(0, 0))


def test_origin_matches_only_one_painted_letter():
    from research.ilm_display_geometry import anchor, fitz, validate
    from collections import Counter

    r = fitz.Matrix(-1, 0, 0, -1, 140, 160)
    glyph = (51.0, 42.0, 3, (41.0, 39.0, 51.0, 49.0))
    d = {(ord("3"), 51, 42): [glyph]}
    assert anchor(d, "3", (51.0, 42.0), r, 2.0) == ([178, 222, 198, 242], 1)
    assert anchor(d, "s", (51.0, 42.0), r, 2.0) == (None, 0)
    assert anchor(d, "3", (51.51, 42.0), r, 2.0) == (None, 0)
    d[ord("3"), 51, 42].append((51.0, 42.0, 2, (40.0, 39.0, 51.0, 49.0)))
    assert anchor(d, "3", (51.0, 42.0), r, 2.0) == (None, 2)
    c = Counter(date_cells=4, heading_cells=10, maximum=0.01)
    validate(c)
    for field in ("unmatched", "multiple", "outside", "maximum"):
        with pytest.raises(ValueError):
            validate(c + Counter({field: 1}))


def test_real_rotated_pdf():
    from research.ilm_display_geometry import drawing, anchor, fitz

    with fitz.open() as f:
        p = f.new_page(width=500, height=700)
        p.insert_text((400, 400), "1996", fontname="tiro", fontsize=12, rotate=180)
        p.set_rotation(180)
        trace = drawing(p)
        line = p.get_text("rawdict", flags=0)["blocks"][0]["lines"][0]
        s = line["spans"][0]
        expected = None
        for g in s["chars"]:
            o = fitz.Point(g["origin"]) * p.rotation_matrix
            width = fitz.Rect(g["bbox"]).width
            rect = cell(o, width, s["size"], s["ascender"], s["descender"])
            draw, n = anchor(trace, g["c"], g["origin"], p.rotation_matrix, 1.0)
            assert n == 1
            np.testing.assert_allclose(draw, rect, atol=0.001)
            if expected is not None:
                assert abs(expected - rect[0]) < 0.001
            expected = rect[2]


def test_isolated_trace_reproduces_full_drawings(tmp_path):
    from research.ilm_display_geometry import drawing, trace_document, fitz, PYTHON
    from pathlib import Path

    if not Path(PYTHON).exists():
        pytest.skip("release helper unavailable")
    edition = tmp_path / "rotated.pdf"
    with fitz.open() as f:
        p = f.new_page(width=500, height=700)
        p.insert_text((430, 400), "Text 1234", fontname="tiro", fontsize=12, rotate=180)
        p.set_rotation(180)
        f.save(edition)
    with fitz.open(edition) as source, trace_document(edition) as draw:
        expected = drawing(source[0])
        for _ in range(32):
            assert draw(0) == expected
