"""Check the visual fields independently by explicit chain and bridge search."""

from itertools import combinations, product
import numpy as np
import pytest
import torch
from radial.stream_anchor_field import field, columns, DIAGONALS, encode, Anchored, measures, lift
from radial.stream_attention_transfer import positions
from radial.stream_glance import Selector
from radial.stream_image_pointer import Page
from radial.stream_visual_quotation import blank_question


def enumerate_links(q, p, cost):
    m, n = len(q), len(p)
    L = np.zeros((m, n), int)
    R = np.zeros((m, n), int)
    u = np.zeros((n, 7), int)
    for length in range(1, min(m, n) + 1):
        for ai in combinations(range(m), length):
            for aj in combinations(range(n), length):
                if any(q[i] == 0 or q[i] != p[j] for i, j in zip(ai, aj)):
                    continue
                skipped = ai[-1] - ai[0] + aj[-1] - aj[0] + 2 - 2 * length
                s = length * 4 - cost * skipped
                i, j = ai[-1], aj[-1]
                L[i, j] = max(L[i, j], s)
                i, j = ai[0], aj[0]
                R[i, j] = max(R[i, j], s)
                for j in aj:
                    u[j, 2] = max(u[j, 2], s)
    for j in range(n):
        if j:
            u[j, 0] = max(L[:, j - 1])
        if j + 1 < n:
            u[j, 1] = max(R[:, j + 1])
    for i, j in zip(*np.nonzero(L)):
        for k, t in zip(*np.nonzero(R)):
            s = j + 1
            if 1 <= t - s <= 96:
                h = L[i, j] + R[k, t]
                u[s, 5] = max(u[s, 5], h)
                u[t - 1, 6] = max(u[t - 1, 6], h)
                if i < k:
                    u[s, 3] = max(u[s, 3], h)
                    u[t - 1, 4] = max(u[t - 1, 4], h)
    return u


def test_every_tiny_pair():
    for m, n in [(1, 1), (2, 3), (3, 2), (3, 4), (4, 4)]:
        for symbols in product((1, 2), repeat=m + n):
            got = field(symbols, m)
            for j, d in enumerate(DIAGONALS):
                np.testing.assert_array_equal(got[:, j], enumerate_links(symbols[:m], symbols[m:], d))
            assert np.array_equal(got, field(np.array(symbols) * 7361 + 13, m))


def test_reverse_and_long():
    rng = np.random.default_rng(95340)
    for m, n in [(5, 7), (10, 305), (54, 725), (480, 480), (959, 1)]:
        q = rng.integers(1, 20, m)
        p = rng.integers(1, 20, n)
        x = field(np.r_[q, p], m)
        y = field(np.r_[q[::-1], p[::-1]], m)
        assert np.array_equal(x, y[::-1][:, :, [1, 0, 2, 4, 3, 6, 5]])
        assert not (x[:, :, 3:5] > x[:, :, 5:]).any()
        assert not field(np.r_[np.zeros(m, dtype=int), p], m).any()
    for n in [1, 95, 96, 97, 959 - 3]:
        legal = n <= 96
        for p in [[1] + [3] * n + [2], [2] + [3] * n + [1]]:
            y = field([1, 2] + p, 2)
            for idx, k in [(1, 3), (-2, 4)]:
                assert (y[idx, :, k + 2] == (8 if legal else 0)).all()
                assert (y[idx, :, k] == (8 if legal and p[0] == 1 else 0)).all()


def test_exact_rounding_and_fields():
    v = np.arange(7681, dtype="u2")
    out = encode(v)
    assert all(o == (255 * i + (32 + i) // 2) // (32 + i) for i, o in enumerate(out))
    for mode in ("ordered", "unrestricted"):
        seq = [2, 1, 3, 1, 2, 1]
        assert np.array_equal(measures(seq, 2, mode), measures(seq, 2)[:, columns(mode)])
    for keys, m in (([1, -2], 1), ([3, 2], 2), ([1] * 961, 2), ([0.5, 1.0], 1), ([2**32, 1], 1)):
        with pytest.raises(ValueError):
            field(keys, m)


def test_zero_projection_and_gradient():
    torch.manual_seed(35)
    base = Selector("shift")
    keys = np.array([1, 2, 3, 1, 3, 2, 1, 3], dtype="i4")
    page = Page(
        torch.tensor(keys[None]), torch.tensor(positions(keys, 3)[None]), None, torch.tensor([[3, 5]])
    )
    bank = torch.rand((4, 256))
    bank[0] = 0
    for mode in ("ordered", "unrestricted"):
        net = Anchored(mode)
        missing, unknown = net.load_state_dict(base.state_dict(), strict=False)
        assert missing == ["extension.weight"] and not unknown
        assert net.dimensions()["total"] == 381936
        z = lift(page, mode)
        assert z[0, :3].count_nonzero() == 0 and z.count_nonzero() > 0
        assert not lift(blank_question(page), mode).count_nonzero()
        padded = page._replace(layout=torch.cat([page.layout, z], dim=-1))
        assert torch.equal(base.eval()(page, bank), net.eval()(page, bank))
        with pytest.raises(ValueError):
            net(padded, bank)
        net.train()
        torch.manual_seed(5)
        j = net(page, bank)
        torch.manual_seed(5)
        y = net(padded, bank)
        assert torch.equal(j, y)
        y[torch.isfinite(y)].sum().backward()
        g = net.extension.weight.grad
        assert g.isfinite().all() and g.abs().sum() > 0
