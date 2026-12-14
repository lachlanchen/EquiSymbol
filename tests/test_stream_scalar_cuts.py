"""Check that continuation receives only the shared image measurements."""

import torch
import pytest
from radial.stream_scalar import ScalarLayer
from research.train_stream_scalar_cuts import mixed, confirm
from research import train_stream_scalar as earlier


def test_losses_and_input_channels():
    torch.manual_seed(7809)
    net = ScalarLayer()
    keep = torch.tensor([[True, True, False], [True, False, False]])
    labels = torch.tensor([[5, 2, -100], [1, -100, -100]])
    marks = torch.arange(4)
    x = torch.randn(2, 3, 389, requires_grad=True)
    old = (
        torch.randn(1, 2, 384),
        torch.ones(1, 2, dtype=torch.bool),
        torch.randn(2, 1, 384),
        torch.tensor([2, -100, 3, 4]),
        marks,
    )
    table = torch.tensor([[0, 0, k] for k in range(7)])
    v, stat, stamp = mixed(net, table, (x, keep, labels), old)
    assert stat[0] == 6 and torch.equal(stamp, marks)
    earlier_loss, _, _ = earlier.learn(net, old, table)
    a = net(x[..., :384], keep)
    additional = sum(
        torch.nn.functional.cross_entropy(t[keep], table[labels[keep], k])
        for k, t in enumerate(a.split((181, 96, 64), -1))
    )
    torch.testing.assert_close(v, (additional + earlier_loss) / 2)
    v.backward()
    assert x.grad[keep].abs().sum() > 0
    assert not x.grad[~keep].any() and not x.grad[..., 384:].any()
    assert torch.isfinite(next(net.context.parameters()).grad).all()


def test_different_rehearsal_rejected():
    a = dict(ordered="1", rehearsal="2", epochs=6, steps=10, new=70, old=21, signature=[1, 2, 3, 4])
    confirm(a, dict(a))
    for k in a:
        with pytest.raises(AssertionError):
            confirm(a, a | {k: None})
