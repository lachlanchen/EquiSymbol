"""Compare the parallel training score with normalized whole selections."""

import itertools
import numpy as np
import pytest
import torch
from equisymbol.document_eye import reader as base, connected as r, bonds
from research.reading_bonds import learn


def test_paired_path_is_a_joint_law():
    first = torch.tensor([0.12, -2.0, 3.4, -0.21], dtype=torch.double)
    logits = first[None, :].expand(16, -1).clone().requires_grad_()
    coupling = (
        torch.linspace(0.02, 0.97, 3, dtype=torch.double)[None, :]
        .expand(16, -1)
        .clone()
        .requires_grad_()
    )
    y = torch.tensor(list(itertools.product((0, 1), repeat=4)))
    loss = r.surprise(logits, coupling, y, torch.ones_like(y, dtype=torch.bool))
    mass = torch.exp(-loss * 4)
    assert abs(mass.sum().item() - 1) < 1e-12
    pred = r.tails(first)
    assert torch.allclose(pred, mass @ y.double())
    law = bonds.Law(pred.numpy(), coupling[0].detach().numpy())
    terms = r.conditional(r.tails(logits), coupling, y)
    for i, path in enumerate(y.numpy()):
        assert terms[i].log().detach().numpy() == pytest.approx(
            law.log_terms(path), abs=1.0e-13
        )
    with torch.autograd.set_detect_anomaly(True):
        loss.sum().backward()
        for t in (logits, coupling):
            assert torch.isfinite(t.grad).all() and t.grad.norm() > 0


def test_padding_and_independent_marginals():
    v = torch.tensor(
        [[2.0, -2.0, 1.0, 0.2], [-1.0, 1.0, -1.0, 1.0]], requires_grad=True
    )
    r0 = torch.zeros_like(v[:, 1:])
    live = torch.tensor([[1, 0, 0, 0], [1, 1, 1, 0]], dtype=torch.bool)
    actual = torch.tensor([[0, 1, 0, 0], [1, 1, 1, 0]])
    n = r.surprise(v, r0, actual, live)
    p = r.tails(v)
    expect = torch.stack((-(1.0 - p[0, 0]).log(), -p[1, :3].log().mean()))
    assert torch.equal(n, expect)
    n.sum().backward()
    assert not v.grad[~live].any()
    with pytest.raises(ValueError):
        r.conditional(p, r0[:, :1], actual)
    with pytest.raises(ValueError):
        r.surprise(v, r0, actual, live[0])


def test_double_derivative_of_actual_training_terms():
    v = torch.tensor([[-1.0, -0.2, 0.3, 4.0]]).double().requires_grad_()
    v1 = torch.tensor([[1.0, -0.8, 1.0]]).double().requires_grad_()
    truth = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
    active = torch.ones_like(v, dtype=torch.bool)
    assert torch.autograd.gradcheck(
        lambda a, b: r.surprise(a, b.sigmoid(), truth, active), (v, v1)
    )


def test_extra_readout_preserves_the_original_field_and_updates():
    torch.manual_seed(11)
    module = base.Field()
    hidden = torch.randn(2, 48, base.D) + module.layout(
        torch.randn(2, 48, base.v.FEATURES)
    )
    ends = torch.randn(2, 48, 2)
    live = torch.arange(48)[None, :] < torch.tensor([[41], [11]])
    original = module(hidden, ends, live)
    state = r.edge_states(module, hidden, ends, live)
    p = module.sites(state).squeeze(-1)
    d = module.shape(state).tanh() * module.scale
    assert torch.equal(p, original[0]) and torch.equal(d, original[1])
    edge = torch.nn.Linear(3 * base.WIDTH, 1)
    x, y = state[:, :-1], state[:, 1:]
    ratio = edge(torch.cat([x, y, abs(y - x)], -1)).squeeze(-1).sigmoid() * bonds.CAP
    answer = torch.zeros_like(p)
    answer[0, 4:7] = 1.0
    pred = r.Forecast(p, d, ratio)
    before = r.Forecast(*(a[:1] for a in pred)).delivered(41)
    loss, _ = learn.loss(pred, answer, live, learn.u.features("cpu"))
    loss.backward()
    assert edge.weight.grad.norm() > 0
    assert all(
        t.grad is not None and torch.isfinite(t.grad).all()
        for t in module.parameters()
        if t.requires_grad
    )
    coupled = r.law(before)
    control = r.law(before, break_links=True)
    assert len(coupled.p) == 41 and np.array_equal(control.p, coupled.p)
    assert not control.r.any() and (coupled.r > 0).all()
    with pytest.raises(ValueError):
        pred.delivered(11)
    with pytest.raises(ValueError):
        r.law(before[:, 1:])
