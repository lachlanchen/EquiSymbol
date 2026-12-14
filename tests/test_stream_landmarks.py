"""Independent enumeration of repeated strings and counterfactual removals."""

from collections import defaultdict
from fractions import Fraction
from itertools import product

import pytest
import torch

from radial.stream_glance import Selector
from radial.stream_image_pointer import Page
from radial.stream_landmarks import ARMS, FEATURES, UNIT, WIDTHS, RADII, Landmarks, deposits, features


def round_fixed(x):
    return (-1 if x < 0 else 1) * int(abs(x) * UNIT + Fraction(1, 2))


def direct(words, other, width, method):
    def starts(xs):
        occurrences = defaultdict(list)
        for j in range(len(xs) - width + 1):
            key = tuple(xs[j : j + width])
            if all(key):
                occurrences[key].append(j)
        return occurrences

    a, b = starts(words), starts(other)
    first = torch.zeros((len(words), 2), dtype=torch.int32)
    last = torch.zeros_like(first)
    used = []
    for x in a:
        if x not in b:
            continue
        for j in a[x]:
            weights = [Fraction(1, (len(a[x]) if method == "budget" else 1) * len(b[x])) for _ in b[x]]
            relative = [Fraction(2 * i + width - len(other), len(other)) for i in b[x]]
            deposit = (
                round_fixed(sum(weights)),
                round_fixed(sum(p * z for p, z in zip(weights, relative))),
            )
            first[j] = last[j + width - 1] = torch.tensor(deposit)
            used.append((j, j + width - 1, sum(weights)))
    return first, last, used


def direct_field(xs, other, method):
    values = [direct(xs, other, width, method) for width in WIDTHS]
    a = torch.cat([v[0] for v in values], 1)
    b = torch.cat([v[1] for v in values], 1)
    f = []
    for j in range(len(xs)):
        row = [a.sum(0)]
        for r in (len(xs), *RADII):
            for g in (b[max(j - r, 0) : j], a[j + 1 : j + 1 + r]):
                row.append(g.sum(0))
        f.append(torch.cat(row))
    z = torch.stack(f).float().reshape(len(xs), FEATURES // 2, 2)
    return a, b, (z / (z[..., :1] + UNIT)).flatten(1)


@pytest.mark.parametrize("method", ARMS)
def test_against_independent_strings_and_distance_windows(method):
    s = torch.Generator().manual_seed(23)
    samples = [
        ([1, 1, 1], [1, 1, 1, 1, 1]),
        ([1] * 31, [1] * 44),
        ([77], [0]),
        ([1, 2, 3], [2, 3, 1, 2]),
        ([33, 0], [0, 33]),
    ]
    samples.extend(
        (
            torch.randint(1, 5, (n,), generator=s).tolist(),
            torch.randint(0, 5, (3 * n,), generator=s).tolist(),
        )
        for n in (2, 5, 10, 37)
    )
    t = max(len(a) + len(b) for a, b in samples) + 1
    keys = torch.full((len(samples), t), 12345, dtype=torch.int32)
    sizes = torch.tensor([(len(q), len(d)) for q, d in samples])
    for i, (q, d) in enumerate(samples):
        keys[i, : len(q) + len(d)] = torch.tensor(q + d)
    a, b, _, _ = deposits(keys, sizes, method)
    f = features(keys, sizes, method)
    for i, (q, d) in enumerate(samples):
        for offset, x, y in ((0, q, d), (len(q), d, q)):
            u, v, g = direct_field(x, y, method)
            loc = slice(offset, offset + len(x))
            for z, w in [(a, u), (b, v), (f, g)]:
                assert torch.equal(z[i, loc], w)
        assert not f[i, len(q) + len(d) :].count_nonzero()


def test_all_possible_short_deletions():
    q = [1, 2, 1, 2]
    forms = list(product((1, 2), repeat=5))
    k = torch.tensor([q + list(d) for d in forms])
    a, z, _, _ = deposits(k, torch.tensor([[4, 5]] * len(k)), "budget")
    for i, d in enumerate(forms):
        for j, width in enumerate(WIDTHS):
            _, _, used = direct(d, q, width, "budget")
            for lo in range(5):
                for hi in range(lo, 5):
                    left = z[i, 4 : 4 + lo, 2 * j].sum().item()
                    right = a[i, 4 + hi + 1 :, 2 * j].sum().item()
                    landed = a[i, 4:, 2 * j].sum().item()
                    interrupted = [p for start, end, p in used if start <= hi and end >= lo]
                    assert landed - left - right == sum(map(round_fixed, interrupted))
                    assert abs(landed - left - right - UNIT * sum(interrupted)) <= Fraction(
                        len(interrupted), 2
                    )


def test_budget_conservation_and_orientation():
    d = [3, 2, 1, 3, 3, 3, 3]
    k = torch.tensor([[1, 2, 3] + d, [3, 2, 1] + d])
    n = torch.tensor([[3, 7], [3, 7]])
    a = deposits(k, n, "budget")[0]
    b = deposits(k, n, "copies")[0]
    # Five copies own one fifth apiece. In Q19 each rounds up,
    # adding two integral units to the three ideal run masses.
    assert 5 * round_fixed(Fraction(1, 5)) == UNIT + 2
    assert (a[:, 3:, 0].sum(1) == 3 * UNIT + 2).all()
    assert b[0, 3:, 0].sum() == 7 * UNIT
    assert (a[0, 3:, 1] == -a[1, 3:, 1]).all()
    assert not torch.equal(a[0, 3:, 1], a[1, 3:, 1])


@pytest.mark.parametrize("mode", ARMS)
def test_full_width_erasure_and_permutation(mode):
    k = torch.ones(2, 960, dtype=torch.long)
    k[0, 28::3] = 2
    s = torch.tensor([[4, 956], [479, 481]])
    f = features(k, s, mode)
    assert f.shape == (2, 960, 110) and f.isfinite().all() and f.abs().max() <= 1
    assert torch.equal(f, features((2**43 - 8 * k), s, mode))
    k[0, :4] = 0
    k[1, :479] = 0
    assert not features(k, s, mode).count_nonzero()


def test_padding_isolation_and_one_cell_field():
    for m in ARMS:
        f = features(torch.tensor([[2, 2]]), torch.tensor([[1, 1]]), m)
        assert f[0, 0, 0] == 0.5 and f[..., 2:].count_nonzero() == 0
        with pytest.raises(ValueError):
            features(torch.ones(1, 2), torch.tensor([[1, 1]]), m)


@pytest.mark.parametrize("mode", ARMS)
def test_parent_initial_scores_and_both_map_gradients(mode):
    torch.manual_seed(7091)
    k = torch.tensor([[4, 3, 1, 1, 2, 3, 1, 0, 0], [3, 2, 2, 3, 4, 2, 1, 2, 2]])
    page = Page(
        k, torch.randint(0, 256, (2, 9, 18), dtype=torch.uint8), None, torch.tensor([[2, 5], [3, 6]])
    )
    bank = torch.randn(5, 256)
    parent = Selector("shift").eval()
    net = Landmarks(mode).eval()
    delta = net.load_state_dict(parent.state_dict(), strict=False)
    assert (
        set(delta.missing_keys) == {"extension.entry.weight", "extension.exit.weight"}
        and not delta.unexpected_keys
    )
    for dtype in [torch.float32, torch.bfloat16]:
        with torch.no_grad(), torch.autocast(
            device_type="cpu", enabled=dtype != torch.float32, dtype=dtype
        ):
            assert torch.equal(parent(page, bank), net(page, bank))
    loss = torch.logsumexp(net(page, bank).flatten(1), -1).sum()
    loss.backward()
    for p in net.extension.parameters():
        assert p.grad.norm() > 0 and p.grad.isfinite().all()
    assert net.dimensions()["total"] == 392226
