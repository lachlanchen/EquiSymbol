"""The physical intermediate is independent of its conventional encoding."""

from dataclasses import replace
from itertools import combinations

import numpy as np
from PIL import Image
import pytest
import torch
from torch.nn.functional import linear
from radial.stream_reading_layer import Head, Layer, codes, FIELD, HIDDEN, FEATURES, MEASURE, CENTRAL
from radial.stream_reading_pixels import glyph_views, coarse
from radial.stream_folio import Glyph


def test_geometry_full_support():
    x = codes(FIELD**2)
    for i, j in combinations(range(4), 2):
        key = x[:, i] * FIELD + x[:, j]
        assert key.unique().numel() == FIELD**2
    for n in (True, FIELD**2 + 1, 0, 1.3):
        with pytest.raises(ValueError):
            codes(n)


def test_exact_factorisation_and_adjoint():
    torch.manual_seed(8787)
    module = Head(1987, True).double()
    raw = torch.randn((5, HIDDEN), dtype=torch.double, requires_grad=True)
    comp = torch.randn((5, CENTRAL), dtype=torch.double)
    bank = torch.randn((1987, CENTRAL), dtype=torch.double)
    expected = module(raw, comp, bank)
    x = linear(raw, module.weight, module.bias)
    manual = x[:, module.index].sum(2) * 0.5 + MEASURE * (comp @ bank.T)
    v = torch.randn_like(manual)

    def grads(p):
        return torch.autograd.grad(p, (raw, module.weight, module.bias), grad_outputs=v)

    torch.testing.assert_close(expected, manual)
    for j, k in zip(grads(expected), grads(manual), strict=True):
        torch.testing.assert_close(j, k)


def test_no_influence_from_padding_or_unrelated_pieces():
    torch.manual_seed(29)
    net = Layer(1367, "field").eval()
    x = torch.randn(3, 6, FEATURES)
    k = torch.randn(1367, CENTRAL)
    mask = torch.arange(6)[None, :] < torch.tensor([1, 5, 4])[:, None]
    up = net(x, k, mask)
    x[~mask] = 12
    x[0] += 100
    new = net(x, k, mask)
    torch.testing.assert_close(up[1][mask[1]], new[1][mask[1]])
    torch.testing.assert_close(new[1, :5], net(x[1:2, :5], k)[0], atol=0.003, rtol=1e-4)


def test_visual_identity_and_pixel_retention():
    rng = np.random.default_rng(3848)
    cell = Glyph.from_image(Image.fromarray(rng.integers(0, 255, (32, 32), dtype=np.uint8)))
    v = replace(cell, suggested="a", text="𠂉", confidence=0.8, box=(2, 3, 34, 35))
    assert v.rgba == cell.rgba
    for a, b in zip(glyph_views(cell), glyph_views(v), strict=True):
        assert np.array_equal(a, b)
    assert coarse(glyph_views(cell)[0][None]).shape == (1, 16, 16)


def test_drop_teacher_after_training():
    torch.manual_seed(878)
    net = Layer(34840, "mentor", training_projection=True)
    out = Layer(34840, "mentor")
    out.load_state_dict(net.deployed(), strict=True)
    assert net.sizes()["served"] == out.sizes()["trainable"]
    h = net.head
    assert sum(x.numel() for x in h.parameters()) == 4 * 193 * 193
    assert net.sizes()["served"] == Layer(34840, "field").sizes()["served"]
    x = torch.randn(2, 2, FEATURES)
    bank = torch.randn(34840, CENTRAL)
    torch.testing.assert_close(out(x, bank), net(x, bank), rtol=0, atol=0)
