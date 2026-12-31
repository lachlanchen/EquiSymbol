"""Numerical checks against an explicit unnormalized sum over physical actions."""

import pytest
import torch
import numpy as np

from equisymbol import (
    addressed_reader as addressed,
    numerical_vision as m,
    number_places as p,
)
from equisymbol.phrase_reader import Field, Reader


def sample():
    # The first two views belong to one document. Its two operands are in
    # different windows and each belongs to just one owning interval.
    torch.manual_seed(703)
    torch.set_num_threads(1)
    field = Field(
        torch.randint(5, 32, (3, 11)),
        torch.arange(10)[None, :].expand(3, -1),
        torch.randn(3, 10, 384),
        torch.rand(3, 10, 18),
        torch.tensor([[2, 8]] * 3),
    )
    scene = m.Scene(
        torch.tensor([[0, 1], [2, -1]]),
        torch.tensor([[0, 1], [-1, -1]]),
        torch.tensor([[2, 6], [0, 0]]),
        torch.tensor([[3, 7], [0, 0]]),
        torch.randn(2, 2, p.ORDER_DIM),
        torch.tensor([[True, True], [False, False]]),
    )
    bounds = torch.tensor([[0, 5], [3, 8], [0, 8]])
    return field, bounds, scene


def parent():
    x, b, s = sample()
    model = m.Reader(Reader(32), order=False).eval()
    with torch.no_grad():
        return model(x, b, s), s


@pytest.mark.parametrize("attached", [False, True])
def test_factorized_matches_exact_flat_sum(attached):
    base, s = parent()
    local = torch.tensor([0.36, 16.0, 2.0], dtype=torch.float64)
    counts = torch.tensor([7, 3, 2])
    result, odds = addressed.attach(base, s, local.log(), counts, addressed=attached)
    raw = base.log_kind.double().exp()
    common = float(local[:2] @ torch.tensor([0.7, 0.3], dtype=torch.float64))
    exp = local[:2].numpy() if attached else np.array([common, common])
    e, pair = exp.tolist(), float(np.sqrt(exp[0] * exp[1]))
    # With only two marks, each two-place operation has a single valid pair.
    assert base.log_total[0].argmax() == base.log_gap[0].argmax() == 1
    multipliers = [e, [common] * p.LITERALS, e, e, [pair] * 4, [pair] * 4]
    odds0 = 0.0
    for j, (q, z, w) in enumerate(
        zip(
            (base.log_view, *base[3:]),
            (result.log_view, *result[3:]),
            multipliers,
            strict=True,
        )
    ):
        original = (
            q[0].double().exp() * raw[0, j] * torch.tensor(w, dtype=torch.float64)
        )
        amount = (
            z[0].double().exp() * result.log_kind[0, j].double().exp() * odds[0].exp()
        )
        torch.testing.assert_close(original, amount, atol=1e-7, rtol=2e-6)
        odds0 += float(original.sum())
    assert odds[0].exp().item() == pytest.approx(odds0, abs=2e-6)
    assert odds[1].exp().item() == pytest.approx(2.0, abs=2e-6)
    assert result.log_kind[1, 2:].exp().sum() == 0
    for t in result[4:]:
        assert t[1].exp().sum() == 0
    assert torch.equal(result.log_quote, base.log_quote)
    assert 1 / (1 + odds0) + odds[0].sigmoid().item() == pytest.approx(1.0, abs=2e-6)


def test_constant_evidence_and_zero_operands():
    r, s = parent()
    for scale in [-450.0, 0.0, 20.0]:
        parts = [
            addressed.attach(
                r, s, torch.full((3,), scale), torch.tensor([4, 5, 8]), addressed=t
            )
            for t in (False, True)
        ]
        for a, q in zip(parts[0][0], parts[1][0], strict=True):
            torch.testing.assert_close(a.exp(), q.exp(), atol=3e-5, rtol=1e-5)
        torch.testing.assert_close(parts[0][1], parts[1][1], atol=4e-5, rtol=1e-5)


def test_derivative_sees_both_operands():
    r, s = parent()
    strength = torch.tensor([1.0, -1.0, 2.0], requires_grad=True)
    result, z = addressed.attach(
        r, s, strength, torch.tensor([7, 3, 1]), addressed=True
    )
    # Undo the common positive normalizer. A log gap weight depends equally
    # on the two endpoint strengths and not on the third view.
    score = result.log_gap[0, 1] + result.log_kind[0, 5] + z[0]
    score.backward()
    torch.testing.assert_close(strength.grad, torch.tensor([0.5, 0.5, 0.0]))


@pytest.mark.parametrize("attached", [False, True])
def test_both_lessons_and_empty(attached):
    x, b, r = sample()
    net = addressed.Reader(Reader(32), addressed=attached).eval()
    pred = net(x, b, r)
    if not attached:
        baseline = m.Reader.forward(net, x, b, r)
        for a, k in zip(pred.positive, baseline, strict=True):
            assert torch.equal(a, k)
    targets = torch.tensor([[2 * m.INTERVAL], [-1], [-1]])
    values = torch.tensor([[8, 9], [0, 0]]) * p.SCALE
    costs = addressed.objective(
        pred,
        r,
        targets,
        values,
        torch.tensor([17 * p.SCALE, -(10**17)]),
        torch.tensor([False, True]),
        torch.tensor([0, 1]),
    )
    law = pred.positive
    q = law.log_kind[0].exp()
    null = (-pred.log_odds[1]).sigmoid()
    number = q[4] + q[1] * law.log_literal[0, 17].exp()
    text = q[0] * (law.log_view[0, 0] + law.log_quote[0, 2 * m.INTERVAL]).exp()
    wanted = torch.stack([(number + text) * pred.log_odds[0].sigmoid(), null])
    language = pred.script.log_softmax(1).diag()
    torch.testing.assert_close(costs, -wanted.log() - 0.1 * language)
    costs.sum().backward()
    assert all(
        k.grad is not None and torch.isfinite(k.grad).all() for k in net.parameters()
    )
    assert net.decision[-1].weight.grad.abs().max() > 0
    assert net.operation.weight.grad.abs().max() > 0
