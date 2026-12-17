"""The anticipation target can train on drawings, never condition on future replies."""

from types import SimpleNamespace
import numpy as np
import pytest
import torch
from research.drawing_order import train as t, forecast as f
from equisymbol import glyph_composition as g


def test_alias_and_padding():
    assert t.known("cpu") == pytest.approx(dict(plan=10 / 9, optical=20 / 9, bag=1 / 9))


def test_strict_vs_tie():
    w = torch.tensor([[0, 1]])
    y = torch.tensor([[[0.75, 0.25], [0.25, 0.75]]])
    assert f.expectation("plan", y, w)[0] == 0.25
    assert f.expectation("plan", y, w.flip(1))[0] == 2.25
    assert f.expectation("bag", y, w)[0] == f.expectation("bag", y, w.flip(1))[0]
    assert f.expectation("plan", y * 0 + 0.5, w)[0] == 1.0
    assert f.expectation("bag", y * 0 + 0.5, w)[0] == 0.0


def test_local_gauge():
    a = torch.tensor([[2, 0, 0, 1, -1]])
    w = torch.tensor([[1, 0, 2, -1]])
    p = torch.arange(20).reshape(1, 4, 5).sin()
    x = f.allocation(p, a)
    y = f.allocation(p.roll(2, -1), a.roll(2, 1))
    torch.testing.assert_close(x, y)
    vocab = torch.tensor([1, 2, 0, -1])
    perm = f.allocation(p, vocab[a])
    for name in ("plan", "bag"):
        torch.testing.assert_close(f.expectation(name, x, w), f.expectation(name, perm, vocab[w]))
    embeddings = torch.tensor([[[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.0, 0.0]]])
    assert f.expectation("optical", x, w, embeddings)[0] < 1.0e-10
    assert f.expectation("plan", x, w)[0] > 0


def test_first_state_cannot_read_answers():
    torch.manual_seed(2432)
    model = f.Future(g.Composer(), "optical").eval()
    n = g.GROUP * 5
    x = SimpleNamespace(
        obs=torch.randn(2, n, 384),
        length=torch.tensor([n, n - 1]),
        history=torch.randn(2, 7, g.SAMPLES, 384, requires_grad=True),
        width=torch.ones(2, 8, dtype=torch.long),
    )
    _, a, _ = model.observe(x)
    (b,) = torch.autograd.grad(a.square().sum(), (x.history,))
    assert torch.count_nonzero(b) == 0
    x.history = torch.randn_like(x.history)
    x.width[:, 2:] = 3
    _, c, _ = model.observe(x)
    torch.testing.assert_close(a, c, rtol=0, atol=0)
    assert not model.net.ready._forward_hooks


def test_position_aliases_and_ownership():
    x = torch.tensor([[[0.0, 0.0], [3.0, 4.0], [0.0, 0.0], [3.0, 4.0], [0.0, -1.0]]], requires_grad=True)
    i = f.Landmarks(torch.tensor([[1, 3, 4, -1]]), torch.tensor([[1, 1, 0, -1]]), torch.tensor([[1, 0]]))
    y = f.class_features(x, i)
    torch.testing.assert_close(y, torch.tensor([[[0.0, -1.0], [0.6, 0.8], [0.0, 0.0], [0.0, 0.0]]]))
    assert not y.requires_grad


def test_expand_whole_route():
    # A repeated drawing appears in the longer emission and in a singleton.
    fields, summary = t.s.forecast(
        np.array([[0, 0, 0, 7, 3, 0]]),
        np.array([[4, 0, 0, 1], [1, 1, 110, 2], [0, 0, 0, 0]]),
        np.array([100, 110, 120, 110, 4, 110, 4]),
        100,
    )
    np.testing.assert_array_equal(fields["future"][0], [0, 1, 0, 0, -1, -1])
    assert summary["target_drawings"] == 4
