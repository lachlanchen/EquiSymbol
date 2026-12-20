import numpy as np
import torch
import pytest

from research.visual_evidence_selection import prepare as s, fit as t


def test_projection_uses_originals():
    keys = {key: (None, [key]) for key in (*s.volume.STAGES, "Mandarin")}
    data = list(
        s.draws(
            [("x", "字", "sign", ["oracle", "Mandarin"])],
            keys,
            np.random.default_rng(s.SEED),
        )
    )
    assert len(data) == 8
    for q, y, im in data:
        assert q["shape"] == im.shape and q["pixels"] == s.c.digest(im.tobytes())
        if q["group"] == "illustrations":
            assert y == [1] * 6 + [0]
        elif q["group"] == "page":
            assert y == [1] * 7
        else:
            assert sum(y) == 1 and y[list(keys).index(q["group"])]


def test_device_gather_never_mixes_rows():
    samples = [
        torch.full((a, b), i + 1, dtype=torch.uint8)
        for i, (a, b) in enumerate([(6, 4), (1, 4), (3, 8)])
    ]
    images = t.Photographs.__new__(t.Photographs)
    images.wh = torch.tensor([x.shape for x in samples])
    images.starts = torch.tensor([0, 24, 28])
    images.flat = torch.cat([x.flatten() for x in samples])
    order = torch.tensor([2, 0, 1, 0])
    ys = torch.tensor([1, 2, 3, 0])
    xs = torch.tensor([2, 4, 7, 0])
    out = images.batch(order, ys, xs, 12, 12)
    for j, (k, y, x) in enumerate(zip(order, ys, xs, strict=True)):
        expected = torch.zeros(12, 12)
        m = samples[k]
        h, w = m.shape
        expected[y : y + h, x : x + w] = m.float() / 255
        assert torch.equal(out[j, 0], expected)


def test_schedule():
    assert t.rate(384, 8192) == 0.002
    assert t.rate(8192, 8192) == 0.002 * 0.025
    with pytest.raises(ValueError):
        t.rate(0, 8192)
