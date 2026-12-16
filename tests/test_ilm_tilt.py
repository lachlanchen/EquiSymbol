"""Test feedback invariance, separation, range and the surviving collision."""

from itertools import combinations_with_replacement
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from equisymbol import tilt as order
from radial import glyph_law

page, net, steps = order.page, order.net, order.steps


def manual(raw):
    n = len(raw)
    if n < 4:
        mid = np.float32(raw.numpy().sum(0)) / n / 255
    else:
        ticks = np.full(n, 4 * (n - 3), dtype=np.int64)
        for i in range(1, n - 1):
            ticks[i] += 2 * i - n + 1
        assert ticks.sum() == n * 4 * (n - 3)
        mid = np.float32(ticks @ raw.numpy() / (255 * ticks.sum()))
    return torch.stack([raw[0].float() / 255, torch.from_numpy(mid), raw[-1].float() / 255])


def test_every_small_interval_and_translation():
    torch.manual_seed(181)
    x = torch.randint(256, (2, 15, 256), dtype=torch.uint8)
    a, b = torch.tensor(list(combinations_with_replacement(range(15), 2))).T
    start = torch.stack([a, a.flip(0)])
    end = torch.stack([b, b.flip(0)])
    old = net.summarize(x, start, end)
    observed = order.Intervals(x).view(start, end)
    assert (observed - old).abs().amax() <= 1 / 16 + 1e-7
    assert torch.equal(observed[:, :, [0, 2]], old[:, :, [0, 2]])
    assert torch.equal(observed[end - start < 3], old[end - start < 3])
    for row in range(2):
        for i, (start_i, r) in enumerate(zip(start[row], end[row])):
            strip = x[row, start_i : r + 1]
            assert torch.equal(order.strip(strip), observed[row, i])
            assert torch.equal(manual(strip), observed[row, i])
    x[1, -8:] = x[0, :8]
    before = order.Intervals(x).view(torch.tensor([[0], [7]]), torch.tensor([[7], [14]]))
    assert torch.equal(*before)


def test_near_white_subpixel_separation_all_guaranteed_lengths():
    for n in range(4, 183):
        x = torch.full((n, 256), 255, dtype=torch.uint8)
        x[1, 1] = 254
        swapped = x.clone()
        swapped[[1, 2]] = x[[2, 1]]
        a = order.strip(x)
        b = order.strip(swapped)
        assert not torch.equal(a, b)
        assert a[1, 1] > b[1, 1]
        assert torch.equal(a, manual(x))
        assert torch.equal(b, manual(swapped))


def test_overflow_and_rounding_are_different():
    row = torch.full((1, 4096, 256), 255, dtype=torch.uint8)
    row[0, 7, 1] = 254
    swapped = row.clone()
    swapped[:, [7, 8]] = row[:, [8, 7]]
    assert torch.equal(order.strip(row[0]), order.strip(swapped[0]))
    row[0, 100:300] = 0
    a = order.Intervals(row).view(torch.tensor([[0, 98, 4095]]), torch.tensor([[4095, 4095, 4095]]))
    for col, at in enumerate((0, 98, 4095)):
        assert torch.equal(a[0, col], manual(row[0, at:]))
    assert 0 <= a.amin() <= a.amax() <= 1


def test_same_first_moment_reversal():
    # The four inner values give zero centred moment in both orders.
    a = torch.tensor([71, 0, 3, 0, 1, 82], dtype=torch.uint8)[:, None].expand(-1, 256)
    b = a[[0, 4, 3, 2, 1, 5]]
    assert not torch.equal(a, b)
    assert torch.equal(order.strip(a), order.strip(b))
    c = a[[0, 2, 1, 3, 4, 5]]
    assert not torch.equal(order.strip(a), order.strip(c))


def test_turns_and_controls():
    torch.manual_seed(835)
    x = torch.randint(256, (5, 12, 256), dtype=torch.uint8)
    stamps = torch.randint(256, (5, 256), dtype=torch.uint8)
    u = torch.full((5,), 2)
    p = steps.Address(u, u + 7, *[None] * 4)
    turn = steps.Turn(torch.tensor([net.DRAW, net.LIFT, net.HALT, net.FIND, net.BREAK]), None, stamps, p)
    base = steps.feed(x, turn)
    measured = order.Intervals(x).commit(turn)
    assert torch.equal(measured.width, base.width) and torch.equal(measured.event, base.event)
    assert torch.equal(measured.ink[1, 0], manual(x[1, 2:10]))
    rows = [0, 2, 3, 4]
    assert torch.equal(measured.ink[rows], base.ink[rows])
    fragments = [
        page.FIND,
        page.Fragment(page.Folio((page.square(bytes(stamps[0].tolist())),)), True),
        page.FIELD,
    ]
    old = page.feedback(None, fragments, "cpu")
    new = order.feedback(None, fragments, "cpu")
    assert all(torch.equal(a, b) for a, b in zip(old, new, strict=True))
    assert order.feedback(None, (), "cpu") is None


def test_bad_arguments():
    x = torch.zeros((1, 8, 256), dtype=torch.uint8)
    with pytest.raises(ValueError):
        order.Intervals(x.float())
    with pytest.raises(ValueError):
        order.strip(x)
    index = order.Intervals(x)
    e = torch.tensor([[5]])
    for start, end in ((e + 1, e), (e - 8, e), (e, e + 3), (e.float(), e), (e, e.repeat(2, 1))):
        with pytest.raises(ValueError):
            index.view(start, end)
    with pytest.raises(TypeError):
        order.tilt(SimpleNamespace())


@torch.inference_mode()
def test_recurrent_equivalence_without_long_lifts():
    torch.manual_seed(53)
    cfg = net.Configuration(
        page=net.Page(channels=12, heads=2, hidden=56, depth=1, groups=12),
        heads=2,
        width=24,
        hidden=64,
        pointer=8,
        depth=2,
        groups=24,
        distance=8,
    )
    w = net.Writer(
        cfg, canvas=glyph_law.Shared(torch.randint(256, (515, 256), dtype=torch.uint8))
    ).eval()
    roles = torch.tensor([[2, 3, 0, 0, 0, 1, 4, 16], [2, 3, 0, 0, 1, 4, 16, 16]])
    seen = page.View(torch.rand((2, 8, 384)), roles)
    for cache in (True, False):
        a = steps.predict(w, *seen, maximum=15, width=12, cache=cache)
        b = order._decode(w, seen, maximum=15, width=12, cache=cache, prefix=None)
        assert a == b
