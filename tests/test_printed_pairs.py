"""Finite exact tests for both uncertain sides and repeated, overlapping occurrences."""

import itertools
from math import prod
import pytest
import numpy as np
import torch
from equisymbol import printed_pairs as p


def paths(x):
    for val in itertools.product(*[np.flatnonzero(row) for row in x]):
        yield val, prod(float(row[i]) for row, i in zip(x, val, strict=True))


def enumerate_all(a, b):
    result = np.zeros((len(a), len(p.LENGTHS)))
    for pattern, x in paths(a.numpy()):
        for other, y in paths(b.numpy()):
            for i, k in enumerate(p.LENGTHS):
                if k > min(len(a), len(b)):
                    break
                found = {other[j : j + k] for j in range(len(other) - k + 1)}
                for j in range(len(pattern) - k + 1):
                    if pattern[j : j + k] in found:
                        result[j, i] += x * y
    return result


@pytest.mark.parametrize("m,n", [(1, 5), (2, 6), (4, 5), (5, 5)])
def test_all(m, n):
    g = torch.Generator().manual_seed(1197 + m)
    x = torch.randint(0, 5, (m + n,), generator=g) / 4.0
    laws = torch.stack((x, 1 - x, 0 * x, 0 * x), 1)
    a, b = laws[:m], laws[m:]
    pair = p.match(a, b)
    for z, target in ((pair.question, enumerate_all(a, b)), (pair.page, enumerate_all(b, a))):
        assert np.all(z[:, :, 0] <= target + 1e-12)
        assert np.all(z[:, :, 1] >= target - 1e-12)
        assert np.all(z[:, :, 1] >= z[:, :, 0])
        np.testing.assert_allclose(z[:, :2, 0], target[:, :2], atol=1e-12)
        np.testing.assert_allclose(z[:, :2, 1], target[:, :2], atol=1e-12)
    assert pair.layout().shape == (m + n, 18)


def test_upper_bound_count_tighter_than_omitted_mass():
    a = torch.tensor([[0.5, 0.25, 0.125, 0.0625, 0.0625, 0.0]])
    b = torch.tensor([[0, 0, 0, 0, 0, 1.0]])
    out = p.match(a, b)
    assert not out.layout()[:, 8:].any()
    assert out.widths().max() == 0
    b = torch.tensor([[0, 0, 0, 0, 0.125, 0.875]])
    # A tie at ranks four and five can leave this exact match in either interval.
    z = p.match(a, b).question[0, 0]
    assert z[0] <= 0.0625 * 0.125 <= z[1]
    assert z[1] - z[0] <= 0.0625 * 0.125


def test_certain_projection_and_borders():
    # This word has period two at lengths 4, 8 and 16.
    ids = torch.arange(21) % 2
    fixed = torch.nn.functional.one_hot(ids, num_classes=4).float()
    x = torch.full((31, 4), 0.25)
    y = p.match(fixed, x)
    np.testing.assert_allclose(y.question[:, :, 0], y.question[:, :, 1], atol=1e-12)
    expected = p.expected(ids.numpy(), x.numpy()[:, ids.numpy()].T)
    np.testing.assert_allclose(y.layout()[: len(ids)], expected[: len(ids)], atol=1e-7)
    # Degenerate draws recover both directions of the existing reader.
    other = fixed[1:]
    v = p.match(fixed, other).layout()
    old = p.expected(ids.numpy(), (fixed @ other.T).numpy())
    np.testing.assert_array_equal(v, old)
    np.testing.assert_array_equal(v[len(ids) :, 8:], p.match(other, fixed).layout()[: len(other), 8:])


def test_reversal_changes_membership():
    a = torch.eye(4)
    b = a.repeat(2, 1)
    z = p.match(a, b).layout()
    assert z[0, 12] == 1.0 and z[3, 13] == 1.0
    v = p.match(a, b.flip(0)).layout()
    assert v[0, 12] == 0.0 and v[3, 13] == 0.0


def test_non_normalized_rejected():
    for bad in (torch.zeros(3, 4), torch.ones(3, 4), torch.full((3, 4), float("nan"))):
        with pytest.raises(ValueError):
            p.match(bad, torch.eye(4))
    with pytest.raises(ValueError):
        p.match(torch.eye(4), torch.eye(3))
