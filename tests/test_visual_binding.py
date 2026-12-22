"""Independent small alphabets and intervals. No model or corpus files are opened."""

import itertools
import math
import random

import pytest
import torch
from equisymbol.visual_dialogue import visual_binding as v

H = v.HAN


def brute(kind, a, b, h):
    ans = {"original": [], "word": [], "sign": []}
    for j in range(len(a)):
        for i in range(j + 1):
            val = a[i] + b[j] + sum(h[i : j + 1])
            piece = kind[i : j + 1]
            ans["original"].append((i, j, val))
            if list(piece) == [H]:
                ans["sign"].append((i, j, val))
            if max(piece) < H and min(piece) < H - 2:
                ans["word"].append((i, j, val))
    return ans


def test_exhaustive():
    rng = random.Random(67)
    count = 0
    for n in range(1, 7):
        for seq in itertools.product((1, H - 1, H, H + 1), repeat=n):
            a, b, h = [[rng.randint(-5, 5) for _ in range(n)] for _ in range(3)]
            f = v.scan(seq, a, b, h)
            expected = brute(seq, a, b, h)
            assert v.eye.interval(a, b, h) == (
                f.original.first,
                f.original.last,
                f.original.high,
            )
            for k, group in expected.items():
                value = getattr(f, k)
                if not group:
                    assert value is None
                    continue
                assert (value.first, value.last, value.high) == max(
                    group, key=lambda u: u[-1]
                )
                t = math.log(sum(math.exp(x[2]) for x in group))
                assert math.isclose(t, value.total, rel_tol=0, abs_tol=3e-14)
                assert -1e-14 <= value.ambiguity <= math.log(len(group)) + 1e-14
                count += 1
    assert count > 10000


def test_extra_marks_do_not_extend_eligibility_backwards():
    x = v.scan(
        [H - 1, 1, H - 1, H - 2, H + 1, H - 2],
        [4, 0, 50, 8, 4, 10],
        [3, 2, 5, 7, 9, 10],
        [0] * 6,
    )
    assert (x.word.first, x.word.last) == (0, 3)
    assert x.sign is None
    assert x.original.first == 2 and x.original.last == 5


def test_multiplicity_and_double_count():
    # Two competing scripts. The old model is certain that the class is letter.
    x = v.scan([H, 1], [0, 4], [0, 0], [0, 0])
    assert x.best("legal", 1) == x.word
    assert x.best("product", 1) == x.word
    assert x.best("replace", 1) == x.sign
    # Three equally strong Latin intervals now cost one log(3) of concentration.
    p = v.scan([1, 1, H], [0, 0, -8], [0, 0, 0], [0, 0, 0])
    assert p.best("replace", -1) == p.sign
    assert p.best("replace", -1.25) == p.word
    assert p.best("singleton", -99) == p.sign


def test_ties_zero_overflow_and_missing():
    x = v.scan([H + 1, H - 1], [13, -3], [0, 2], [1, 0])
    assert all(x.best(mode, 15000) == x.original for mode in v.MODES)
    for seq in ([3, H], [H, 3]):
        y = v.scan(seq, [-2000, 2000], [2000, -2000], [0, 0])
        assert y.best("replace", 0).span() == (0,)
        assert y.best("legal", 99).span() == (0,)
        assert y.best("replace", -1) == y.word
    with pytest.raises(ValueError):
        v.scan([1], [0], [math.nan], [0])
    with pytest.raises(ValueError):
        v.scan([1], [0], [], [0])


def test_anonymity_and_padding():
    rng = torch.Generator().manual_seed(1200468)
    model = v.Population().eval()
    assert sum(z.numel() for z in model.parameters()) < 10000
    g = torch.randn(2, 5, H + 2, generator=rng)
    valid = torch.tensor([[True] * 5, [True] * 3 + [False] * 2])
    coords = torch.tensor([[2, 7, 12, 13, 19]] * 2)
    delta = torch.randn(2, 5, 2, generator=rng)
    x = v.observe(g, delta, coords, valid)
    h = g.clone()
    h[:, :, : H - 2] = g[:, :, : H - 2].flip(-1)
    torch.testing.assert_close(x, v.observe(h, delta, coords, valid))
    assert x.shape == (2, 5, 10)
    torch.testing.assert_close(x[:, :, :4].sum(-1), valid.float())
    y = model(x, valid)
    x[~valid] = 100
    torch.testing.assert_close(model(x, valid), y)
    torch.testing.assert_close(model(x[1:, :3], valid[1:, :3]), y[1:])
    y.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
