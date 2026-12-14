"""Check integer and physical claims independently of the camera and books."""

from itertools import product
from io import BytesIO

import numpy as np
import pytest
import torch
from PIL import Image

from radial.stream_picture_check import Dictionary, pack, reduced, unpack


def test_monochrome_png():
    rng = torch.Generator().manual_seed(24)
    row = torch.randint(0, 256, (7, 168, 256), generator=rng, dtype=torch.uint8)
    blob = pack(row)
    assert torch.equal(unpack(blob), row)
    with Image.open(BytesIO(blob)) as p:
        assert p.mode == "L" and p.size == (2688, 112)
        for i, j in ((6, 167), (2, 9), (0, 0)):
            cell = np.asarray(p)[i * 16 : i * 16 + 16, j * 16 : j * 16 + 16]
            assert np.array_equal(255 - cell, row[i, j].numpy().reshape(16, 16))
    with pytest.raises(ValueError):
        pack(row.int())
    b = BytesIO()
    Image.new("L", (17, 16)).save(b, "PNG")
    with pytest.raises(ValueError):
        unpack(b.getvalue())


def test_all_distances():
    rng = np.random.default_rng(592)
    source = rng.integers(0, 256, (74, 256), dtype=np.uint8)
    source[0] = source[1] = 255
    source[2] = 0
    source[3] = 255
    source[3, 0] = 254
    table = Dictionary(torch.from_numpy(source))
    x = rng.integers(0, 256, (131, 256), dtype=np.uint8)
    x[:4] = source[:4]
    cost = np.square(x[:, None].astype(np.int64) - source[None]).sum(-1)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        hit = table.nearest(torch.from_numpy(x), chunk=7)
    assert np.array_equal(hit.index.numpy(), cost.argmin(-1))
    assert np.array_equal(hit.distance.numpy(), cost.min(-1))
    assert np.array_equal(hit.ties.numpy(), (cost == cost.min(-1, keepdims=True)).sum(-1))
    far = Dictionary(torch.tensor([[0] * 256, [1] * 256], dtype=torch.uint8))
    assert far.nearest(torch.full((1, 256), 255, dtype=torch.uint8)).distance.item() == 254**2 * 256
    with pytest.raises(ValueError):
        far.nearest(torch.zeros((2, 257), dtype=torch.uint8))


def test_quantization():
    levels = reduced(torch.arange(256).byte())
    for i, b in enumerate(levels.tolist()):
        assert b == min(range(0, 256, 17), key=lambda z: abs(z - i))
        assert (levels == b).nonzero().flatten().tolist() == list(
            range(max(0, b - 8), min(b + 8, 255) + 1)
        )


def test_all_pixels_each_box():
    rng = np.random.default_rng(8493)
    for rep in range(18):
        originals = rng.integers(0, 256, (7, 2), dtype=np.uint8)
        draws = rng.integers(0, 256, (11, 2), dtype=np.uint8)
        if rep % 3 == 0:
            draws[4] = draws[1] = originals[1]
        got = Dictionary(torch.from_numpy(draws)).certify(
            torch.from_numpy(originals), queries=3, rivals=3
        )
        for i, start in enumerate(originals):
            domains = [[t for t in range(256) if (t + 8) // 17 == (int(b) + 8) // 17] for b in start]
            table = np.array(list(product(*domains)))
            costs = np.square(table[:, None] - draws[None]).sum(-1)
            best = np.square(start.astype(np.int64) - draws).sum(-1).argmin()
            worst = (costs - costs[:, best : best + 1]).min(0)
            worst[best] = 10**9
            assert got.winner[i] == best and got.rival[i] == worst.argmin()
            assert got.least_gap[i] == worst.min()
            assert got.stable[i] == (costs.argmin(-1) == best).all()
            assert got.strict[i] == (worst.min() > 0)
            corner = got.witness[i].numpy().astype(np.int64)
            c = np.square(corner - draws).sum(-1)
            assert c[worst.argmin()] - c[best] == worst.min()


def test_tie_order_matters():
    # Both queries have a worst-case tie at the upper endpoint 8.
    x = torch.tensor([[1]], dtype=torch.uint8)
    for stable, a, b in ((True, 0, 16), (False, 16, 0)):
        result = Dictionary(torch.tensor([[a], [b]], dtype=torch.uint8)).certify(x)
        assert result.stable.item() == stable
        assert result.least_gap.item() == 0 and not result.strict.item()
        assert result.witness.item() == 8
