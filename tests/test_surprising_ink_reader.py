from dataclasses import replace

import pytest
import torch

from equisymbol.visual_dialogue.gap_reader import GapReader, Shape


SMALL = Shape(width=32, heads=4, blocks=3, hidden=96, classes=23, steps=9)


def batch():
    torch.manual_seed(5431)
    return (
        GapReader(SMALL),
        torch.randint(256, (2, 9, 20, 20), dtype=torch.uint8),
        torch.zeros((2, 9), dtype=torch.bool),
    )


def test_no_self_evidence():
    m, x, p = batch()
    y = m(x, p)
    z = []
    for i in range(x.size(1)):
        view = x.clone()
        view[:, i] = 255 - x[:, i]
        alt = m(view, p)
        torch.testing.assert_close(alt[:, i], y[:, i], rtol=0, atol=0)
        assert (alt - y).abs().max() > 1e-5
        z.append(i)
    assert len(z) == 9


def test_gradient_and_shift():
    m, x, p = batch()
    v = x.float().requires_grad_()
    g = torch.autograd.grad(m(v, p)[:, 4, 0].sum(), v)[0]
    assert (
        g[:, 4].abs().max() == 0
        and g[:, :4].abs().max() > 0
        and g[:, 5:].abs().max() > 0
    )
    a, b = m.directions(m.look(x), p)
    a1, b1 = m.directions(m.look(x.flip(1)), p.flip(1))
    torch.testing.assert_close(a1, b.flip(1))
    torch.testing.assert_close(b1, a.flip(1))
    with pytest.raises(ValueError):
        replace(SMALL, width=31)


def test_padding_selection_and_first_mark():
    m, x, p = batch()
    p[1, -3:] = True
    y = m(x, p)
    idx = torch.tensor([[2, 4, 6], [0, 1, 4]])
    torch.testing.assert_close(
        m(x, p, idx), y.gather(1, idx.unsqueeze(-1).expand(-1, -1, y.shape[-1]))
    )
    x[1, -3:] = 0
    torch.testing.assert_close(m(x, p), y)
    assert torch.equal(*m(x[:, :1], p[:, :1]).unbind())
    with pytest.raises(ValueError):
        m(x, p[:, 1:])
    with pytest.raises(ValueError):
        m.look(x[:, :, :18])
