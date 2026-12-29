"""The auxiliary objective never sees the removed address's detector or band."""

import copy
import torch
import pytest
from research.hidden_line import fit, geometry as g, grade, study as t


def test_hole_deletes_own_input_but_keeps_neighbours_and_position():
    torch.manual_seed(43)
    net = g.Predict().reader.eval()
    boxes = torch.rand(2, 6, 5, requires_grad=True)
    attr = torch.randn(2, 6, g.m.FEATURES, requires_grad=True)
    vision = torch.randn(2, 6, 160, requires_grad=True)
    hole = torch.rand(2, 6) > 0.5
    hole[:, 0] = True
    hole[:, 1] = False
    x = g.hidden(net, vision, boxes, attr, hole)
    alt = g.hidden(
        net, vision + 23 * hole[..., None], boxes, attr - 18 * hole[..., None], hole
    )
    assert torch.equal(x, alt)
    x[:, 1:, 10][hole].sum().backward()
    for u in (vision.grad, attr.grad):
        assert u[hole].abs().sum() == 0 and u[~hole].abs().sum() > 0
    assert boxes.grad[hole].abs().sum() > 0


def test_centered_and_rotated():
    torch.manual_seed(29)
    latent = torch.randn(3, 24, 224)
    y = g.relative(latent)
    torch.testing.assert_close(g.relative(latent + torch.randn(3, 1, 224)), y)
    pred = latent.clone().requires_grad_(True)
    loss = g.auxiliary(pred, y, torch.zeros(3, 24, dtype=torch.bool))
    assert loss == 0
    loss.backward()
    assert pred.grad.abs().sum() == 0
    mask = torch.ones((3, 24), dtype=torch.bool)
    assert g.auxiliary(y, y, mask) < 1e-6 and g.auxiliary(y, y.roll(-1, 0), mask) > 0.9


def test_assignment_weights():
    x = torch.tensor([[[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]]])
    secondary = torch.zeros(1, 3, 2)
    y = torch.tensor([[0, 2]])
    p, aux = fit.supervised(x, secondary, y, torch.zeros(1, 3, dtype=torch.long))
    a = -x.log_softmax(-1)
    assert torch.allclose(p, (a[0, 0, 0] + 2 * a[0, 1, 2]) / 3)
    assert torch.allclose(aux, torch.tensor(2.0).log())


def test_gate_separation():
    pairs = {
        k: {m: dict(lo=0.01) for m in ("exact", "present_exact", "grounded")}
        | {m: dict(lo=110) for m in ("time_ratio", "resident_ratio")}
        for k in grade.METHODS
    }
    splits = {key: dict(paired=copy.deepcopy(pairs)) for key in t.old.FOLDS}
    r = grade.decide(splits)
    assert r["eligible"] and r["predictive_benefit"] and all(r["hundredfold"].values())
    splits["validation"]["paired"]["other"]["grounded"]["lo"] = 0
    assert (
        not grade.decide(splits)["predictive_benefit"]
        and grade.decide(splits)["eligible"]
    )
    splits["test"]["paired"]["outside"]["present_exact"]["lo"] = -0.02
    assert not grade.decide(splits)["eligible"] and not any(
        grade.decide(splits)["hundredfold"].values()
    )


def test_mismatched_mask_rejected():
    first = dict.fromkeys(
        [
            "target",
            "draws",
            "inputs",
            "parameters",
            "masks",
            "init",
            "steps",
            "images",
            "plan",
            "reader_init",
        ],
        0,
    )
    fit.match(first, first)
    with pytest.raises(ArithmeticError):
        fit.match(first, first | dict(masks=[1]))
