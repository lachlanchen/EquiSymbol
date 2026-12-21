"""Simulate a complete free forecast before considering choices."""

from zipfile import ZipFile
import numpy as np
import pytest
import torch
from research.writing_phrases import free as r, frozen as f
from equisymbol.visual_dialogue import phrase_writer as p


def test_open_pixel_binding(tmp_path):
    fn = tmp_path / "file.zip"
    letters = np.asarray(["", "水", "河", "天"])
    codes = np.asarray(
        [[[1, 2, 1, 3], [0, 0, 1, 0]], [[1, 2, 1, 3], [2, 3, 1, 1]]], dtype=np.uint16
    )
    with ZipFile(fn, "x") as z:
        v = r.paint(codes, letters, 0, z)
    tiles = [r.NONE] + [r.g.stamp(ch, 0) for ch in letters[1:]]

    def query():
        with ZipFile(fn) as z:
            assert len(z.namelist()) == 3
            return f.inspect(
                letters,
                codes.reshape(-1, 4),
                tiles,
                v["spelling"].ravel(),
                v["pixels"].ravel(),
                z,
                set(),
            )

    assert query() == dict(calls=4, distinct=3, holes=3)
    v["spelling"][0, 1] = "天天天水"
    with pytest.raises(ValueError):
        query()
    v["spelling"][0, 1] = "水"
    v["pixels"][1, 0] = v["pixels"][0, 1]
    with pytest.raises(ValueError):
        query()


def test_predictions_no_metadata():
    torch.manual_seed(189)
    shape = p.Shape(width=16, heads=2, hidden=24, side=4, classes=4, blocks=1)
    prior = p.GapReader(shape).eval()
    net = p.Writer(3, shape).eval()
    book = p.Book(
        np.zeros((5, 4, 4), np.uint8),
        [[1, 1, 1, 1], [2, 3, 1, 1], [4, 2, 1, 1]],
        4,
        "cpu",
    )
    x = np.zeros((6, 64), np.int32)
    x[1::2, 30:34] = 2
    x[2:, 4] = 4
    y, data = r.predict(net, prior, book, x, block=3)
    assert data["n"] == 6 and len(data["ties"]) == 5
    for k, v in y.items():
        np.testing.assert_equal(v[0::2], v[1::2])
    v = y["marks"][:, 4]
    e = prior.look(book.pixels)
    baseline = p.prior(prior, torch.tensor(x), e, book.classes).argmax(-1)
    np.testing.assert_equal(v, baseline.numpy())
