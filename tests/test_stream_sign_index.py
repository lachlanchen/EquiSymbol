from __future__ import annotations
import math
import numpy as np
import pytest
import torch
from PIL import Image
from radial.stream_sign_index import (
    BlockHead,
    Gallery,
    PictureIndex,
    balanced,
    address,
    unit,
    raster,
    ranking,
    WIDTH,
    DIM,
)
from radial.stream_folio import Glyph, Folio
from research.compile_stream_oracle import compile_blocks, replay
from research.stream_oracle_data import shape


def test_equally_separated_addresses_and_cutoff():
    x = np.arange(256, dtype=np.uint8)
    h = balanced(x)
    assert (h.sum(1) == 0).all()
    np.testing.assert_array_equal(h.astype(np.int32) @ h.T, np.eye(256) * 512)
    b = h.copy()
    b[:, :127] *= -1
    r, errors = address(b)
    np.testing.assert_array_equal(r, x)
    assert (errors == 127).all()
    b[:, 127] *= -1
    with pytest.raises(ValueError):
        address(b)


def test_blocks_are_only_transmitted_bytes(tmp_path):
    rng = np.random.default_rng(86401)
    x = unit(rng.normal(size=(353, 128)))
    raw = compile_blocks(x, steps=3)
    assert raw == compile_blocks(x, steps=3)
    data = BlockHead(raw)
    d = data.dense()
    q = unit(rng.normal(size=(73, 128)))
    np.testing.assert_allclose(data.scores(q), q @ d.T, rtol=0, atol=1e-12)
    for i in [2, 9, 206]:
        for j in [0, 1, 6, 24, 31]:
            sub = x[i, j * WIDTH : j * WIDTH + WIDTH]
            assert data.codes[i, j] == np.linalg.norm(data.centers[j] - sub, axis=1).argmin()
    assert replay(raw, x)["walsh_addresses"] == 353 * 32
    with pytest.raises(ValueError):
        BlockHead(raw[:-1])
    p = tmp_path / "keys"
    p.write_bytes(raw)
    with pytest.raises(ValueError):
        BlockHead.load(p, "bad")


def test_mixture_order_alias_and_witness():
    rng = np.random.default_rng(86)
    x = unit(rng.normal(size=(11, DIM)))
    q = unit(rng.normal(size=(7, DIM)))
    sizes = [2, 1, 5, 2, 1]
    g = PictureIndex(x, sizes)
    ids, scores, prob, ref = g.search(q)
    for k, line in enumerate(q):
        raw = x @ line
        means = []
        for start, n in zip(g.starts, g.sizes):
            means.append(math.log(sum(math.exp(36 * s) for s in raw[start : start + n]) / n) / 36)
        order = np.argsort(-np.array(means))
        np.testing.assert_array_equal(order, ids[k])
        np.testing.assert_allclose(scores[k], np.array(means)[order], rtol=0, atol=1e-12)
        a = g.starts[order[0]]
        assert ref[k] == a + np.argmax(raw[a : a + g.sizes[order[0]]])
        assert abs(prob[k] - math.exp(36 * max(means)) / np.exp(np.array(means) * 36).sum()) < 1e-13
    clone = PictureIndex(x[[0, 0, 0, 0, 0, 0]], [5, 1])
    ids, _, prob, ref = clone.search(q)
    assert np.all(ids[:, 0] == 0) and (ref == 0).all()
    np.testing.assert_allclose(prob, 0.5)
    with pytest.raises(ValueError):
        ranking(np.array([[np.inf]]))
    with pytest.raises(ValueError):
        PictureIndex(x, [11])


def cell(index):
    a = np.full((21, 24, 4), 255, np.uint8)
    a[5:14, 6 + index : 8 + index, :3] = 0
    a[4 + index : 7 + index, 4:16, :3] = 55
    a[:2, :, 3] = 0
    a[:2, :, 2] = index
    return Glyph.from_image(Image.fromarray(a), text="Q", suggested="X")


class Identity:
    def see(self, rasters):
        batch = np.asarray(rasters).reshape(-1, 48, 48)
        ret = torch.zeros(len(batch), 128)
        for j, tile in enumerate(batch):
            idx = next(i for i in range(4) if np.array_equal(tile, raster(cell(i))))
            ret[j, idx] = 1
        return ret, torch.zeros(len(ret), 9)


def test_opaque_output_is_original_rgba_even_on_decline():
    from radial.stream_folio import png

    a, b, c = cell(1), cell(2), cell(3)
    assert np.array_equal(shape(png(a.original()))[0], raster(a))
    assert np.array_equal(raster(a), raster(a.anonymous()))
    yes = Gallery(Identity(), [[a, b], [c]], 0.5).read(Folio((b,)))
    assert yes.accepted and yes.ordinal == 1 and yes.slot == 0
    assert yes.answer.cells[0] == b.anonymous() and yes.source.text is None
    assert Folio.read(yes.answer.framed()).strip_labels().cells[0].rgba == b.rgba
    declined = Gallery(Identity(), [[a], [c]], 1).read(b)
    assert not declined.accepted and declined.answer.cells == (b.anonymous(),)
    blank = Glyph.from_image(Image.new("RGBA", (21, 14), (1, 2, 3, 0)))
    r = Gallery(Identity(), [[a], [c]], 0).read(blank)
    assert r.pair.cells == (blank,) and r.example is None and not r.accepted
