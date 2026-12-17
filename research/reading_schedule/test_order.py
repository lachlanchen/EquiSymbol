from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from equisymbol.reading_schedule import Camera, Lines, RunOrder, lengths, reduce_by_run, split
from equisymbol.phrase_reader import Field, Reader, distribute


def row(b, t, width, rng):
    size = rng.integers(2, t + 1, size=(b,), dtype=np.int64)
    count = torch.as_tensor(size)
    idx = torch.tensor(np.sort(rng.integers(1, width, size=(b, t)), axis=1), dtype=torch.long)
    mask = torch.arange(t)[None, :] < count[:, None]
    return idx.masked_fill(~mask, 0), mask, count


@pytest.mark.parametrize("width", [6, 77, 966])
def test_all_runs(width):
    rng = np.random.default_rng(width)
    for t in (6, 19, 320, 960):
        owners, valid, num = row(3, t, width, rng)
        vals = torch.tensor(rng.integers(-99, 100, size=(3, t, 5)), dtype=torch.float32)
        vals = vals.masked_fill(~valid[:, :, None], 0)
        count = lengths(owners, valid, width)
        assert (count.sum(1) == t).all()
        full = torch.zeros((3, width, 5)).scatter_add_(1, owners[:, :, None].expand_as(vals), vals)
        assert torch.equal(reduce_by_run(vals, count), full)
        score = torch.randn(3, width, 2)
        values = vals[:, :, :2]
        original = distribute(score, values, owners, valid)
        reduced = split(score, values, owners, valid, count)
        assert torch.isneginf(reduced[~valid]).all()
        torch.testing.assert_close(reduced, original, atol=2e-6, rtol=1e-6)


def test_ties_and_empty_groups():
    a = torch.tensor([[0, 0, 0, 0, 0], [1, 1, 3, 0, 0]])
    ok = torch.tensor([[True] * 5, [True, True, True, False, False]])
    n = lengths(a, ok, 5)
    assert n.tolist() == [[5, 0, 0, 0, 0], [0, 2, 0, 1, 2]]
    z = split(torch.zeros(2, 5, 2), torch.zeros(2, 5, 2), a, ok, n)
    assert not z.isnan().any() and (z[1, 2] == 0).all()
    torch.testing.assert_close(z[0].exp().sum(0), torch.ones(2))
    assert torch.equal(z[1, :2].exp(), torch.full((2, 2), 0.5))


@torch.inference_mode()
def test_full_net():
    torch.manual_seed(307)
    r = Reader(120).eval().requires_grad_(False)
    r.fuse.weight.normal_(std=0.01)
    r.pick.region.weight.normal_(std=0.01)
    s = RunOrder(r).eval()
    owners, valid, counts = row(4, 93, 59, np.random.default_rng(52))
    marks = owners | (torch.randint(0, 16, owners.size()) << 10)
    words = torch.randint(5, 120, (4, 59))
    sizes = torch.stack([counts // 2, (counts + 1) // 2], -1)
    f = Field(words, marks, torch.randn(4, 93, 384), torch.randn(4, 93, 18), sizes)
    torch.testing.assert_close(r(f), s(f), atol=5e-6, rtol=1e-5)
    assert torch.equal(s(f), s(f))
    assert torch.equal(s(f).argmax(-1), r(f).argmax(-1))
    with pytest.raises(ValueError):
        RunOrder(r.train())


def test_dynamic_camera():
    bands = SimpleNamespace(
        body=nn.Sequential(nn.Conv2d(1, 4, (32, 3), stride=(1, 2), padding=(0, 1)), nn.SiLU()),
        locate=nn.Conv2d(4, 3, 1),
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    reference = Camera(bands)
    actual = Lines(bands)
    for b, w in [(1, 72), (3, 46), (10, 78), (1, 2000)]:
        x = torch.randint(0, 256, (b, 32, w), dtype=torch.uint8)
        a = actual(x.numpy())
        assert all(torch.equal(i, j) for i, j in zip(a, reference(x), strict=True))
    with pytest.raises(ValueError):
        actual(torch.zeros(1, 31, 75, dtype=torch.uint8))
