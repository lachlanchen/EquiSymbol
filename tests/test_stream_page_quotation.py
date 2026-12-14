"""Invariant tests independent of corpus pixels, targets and pretraining."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from radial.stream_visual_quotation import frame, blank_question, Quoter, Page, INTERVAL, SIDE
from radial.stream_visual_encoder import Configuration, Context
from radial.stream_attention_transfer import positions
from radial.stream_image_pointer import marginal
from research.stream_page_quotation import clean


def test_fields():
    pairs = [(1, 1), (1, 79), (6, 20), (7, 73)]
    for t in range(80, 88):
        source, roles, live, loc, valid = frame(torch.tensor(pairs), t, 4)
        assert roles.shape[-1] % 4 == 0 and roles.shape[-1] >= t + 3
        for i, (n, p) in enumerate(pairs):
            m = n + p
            assert live[i].sum() == m + 3 and valid[i].sum() == m
            assert roles[i, : m + 3].tolist() == [1] + [0] * n + [1] + [0] * p + [1]
            assert roles[i, m + 3 :].eq(3).all()
            assert source[i, loc[i, :m]].tolist() == list(range(m))
            assert roles[i, loc[i, :m]].eq(0).all()
    with pytest.raises(RuntimeError):
        frame(torch.tensor([[3, 0]]), 8, 4)


def example(sizes=((5, 19), (8, 7)), width=24):
    torch.manual_seed(9391)
    cfg = Configuration(channels=16, hidden=80, heads=2, depth=2, restore=32)
    layer = Quoter("random", Context(cfg))
    inputs = torch.zeros(len(sizes), width, dtype=torch.int32)
    h = torch.zeros(len(sizes), width, SIDE, dtype=torch.uint8)
    for i, (q, p) in enumerate(sizes):
        inputs[i, : q + p] = torch.randint(1, 10, (q + p,))
        h[i, : q + p] = torch.from_numpy(positions(inputs[i, : q + p].numpy(), q))
    table = torch.randn(10, 384)
    return layer, Page(inputs, h, None, torch.tensor(sizes)), table


def test_valid_intervals_and_gradients():
    net, page, table = example()
    x = net(page, table)
    assert x.shape == (2, 24 * INTERVAL)
    for i, (n, p) in enumerate(page.sizes.tolist()):
        ok = torch.isfinite(x[i]).nonzero().flatten().tolist()
        assert ok == [
            k * INTERVAL + off for k in range(n, n + p) for off in range(min(INTERVAL, n + p - k))
        ]
    truth = torch.tensor([[6 * INTERVAL + 3, 8 * INTERVAL + 3], [8 * INTERVAL, -1]])
    loss = marginal(x, truth)
    assert torch.allclose(loss[0], -x.softmax(-1)[0, truth[0]].sum().log())
    assert torch.allclose(loss[1], -x.softmax(-1)[1, truth[1, 0]].log())
    loss.mean().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
    assert net.encoder.optical[1].weight.grad.abs().sum() > 0


def test_invariance_and_positions():
    net, page, bank = example()
    net.eval()
    h = net(page, bank)
    order = torch.tensor([0, 5, 9, 4, 8, 3, 1, 2, 7, 6])
    alt = page._replace(source=order[page.source.long()])
    assert torch.equal(net(alt, bank[order.argsort()]), h)
    b = deepcopy(page)
    b.layout[1, 15:] = torch.randint(0, 256, (9, SIDE), dtype=torch.uint8)
    b.source[1, 15:] = 9
    assert torch.equal(net(b, bank), h)
    c = Page(page.source[1:, :15], page.layout[1:, :15], None, page.sizes[1:])
    assert torch.allclose(net(c, bank), h[1:, : 15 * INTERVAL], atol=3e-5)
    with pytest.raises(ValueError):
        net(page._replace(attention=torch.ones(2, 2)), bank)
    with pytest.raises(ValueError):
        net(page._replace(layout=torch.ones(2, 24, 48)), bank)


def test_erase_all_cross_matches():
    net, page, bank = example()
    net.eval()
    y = blank_question(page)
    assert not y.layout[..., 8:].any()
    assert torch.equal(y.layout[..., :8], page.layout[..., :8])
    for i, (n, p) in enumerate(page.sizes.tolist()):
        assert y.source[i, :n].eq(0).all()
        assert torch.equal(y.source[i, n : n + p], page.source[i, n : n + p])
    result = net(y, bank)
    assert not torch.equal(result, net(page, bank))
    bank[0] = 27
    assert torch.equal(result, net(y, bank))


def test_discard_name_dependent_columns():
    x = np.arange(48, dtype=np.uint8)[None]
    cleaned = clean(x)
    x[:, :16] = x[:, 24:28] = x[:, 38:] = 67
    assert np.array_equal(cleaned, clean(x)) and cleaned.shape == (1, 18)
