import numpy as np
import torch
from equisymbol import visual_grid as grid
from research.writing_hands import ink, learn


def test_requests():
    symbols = np.array([9, 3, 9, 2], dtype="i4")
    styles = np.array([1, 5, 4, 8], dtype="i4")
    target = np.tile([9, 7, 2, 3], (100, 1))
    seq = list(ink.plan(target, styles, symbols, 9, 8))
    cloned = list(ink.plan(target, styles, symbols, 9, 8))
    assert all(np.array_equal(x, y) for x, y in zip(seq, cloned, strict=True))
    assert all((v[:, 1] == 7).all() for v in seq)
    assert any(np.any(v >= grid.SIZE) for v in seq)
    for m in seq:
        ok = m >= grid.SIZE
        assert np.array_equal(symbols[m[ok] - grid.SIZE], target[ok])


def test_aligned():
    clean = torch.arange(24)[None, :].repeat(4, 1)
    atlas = torch.zeros((25, ink.SIDE, ink.SIDE), dtype=torch.uint8)
    atlas[:, 4:24, 9:14] = 242
    atlas[24, :, 3:7] = 90
    a, b, h = learn.compose(clean, clean, atlas, 2)
    assert torch.equal(a, b) and a.any()
    assert (
        h.dtype == torch.bool
        and h.shape == (4, 192)
        and h.any(1).all()
        and not h.all(1).any()
    )
    alt = clean.clone()
    alt[:, 10] = 24
    g, d, k = learn.compose(clean, alt, atlas, 2)
    assert torch.equal(a, g) and torch.equal(h, k)
    assert torch.equal(a[:, :, :145], d[:, :, :145]) and torch.equal(
        a[:, :, 387:], d[:, :, 387:]
    )
    assert (g != d).any()


def test_weights():
    assert learn.rate(768) == 0.0004
    assert learn.rate(learn.TOTAL) == 0.00002
    assert not ink.plain(" ").any() and ink.plain(None).any() and ink.plain("日").any()
