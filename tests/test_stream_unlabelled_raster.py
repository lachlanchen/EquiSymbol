"""Both inputs and the answer can be pictures with no stable alphabet."""

import pytest
from radial.stream_folio import Glyph, Folio, NotFolio
from radial.stream_edges import Edges
from radial.stream_unlabelled_reader import Raw
from radial.stream_unlabelled_raster import ink, from_images


def source():
    return Folio(
        tuple(Glyph(i + 2, 3, bytes([i, 9, 40, 255]) * (3 * (i + 2)), text="x") for i in range(9))
    )


class Capture:
    def select(self, q, p, *, raw):
        assert raw and all(g.text is None for g in (*q.cells, *p.cells))
        addr = Edges(2, 5)
        return Raw(addr.subset(p), addr.pack(), 2, 0.9, 0.1)


def test_frames():
    p = source()
    q = p.take([4, 7])
    seq, frames, meta = ink(Capture(), list(q.pages()), list(p.pages(limit=3)))
    assert (meta["left"], meta["right"]) == (2, 7)
    assert seq.cells == p.strip_labels().cells[2:7] == from_images(frames).cells


def test_required_frame():
    with pytest.raises(ValueError):
        from_images([])
    with pytest.raises((NotFolio, OSError)):
        from_images([b"unknown"])
