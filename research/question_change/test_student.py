"""Multiple equivalent routes, empty complements, paired offsets and the actual network."""

from types import SimpleNamespace as Box
import numpy as np
import pytest
import torch
from radial.stream_visual_quotation import Page, SIDE
from equisymbol.context_reader import ContextReader
from . import student as s


def test_conditioning_ignores_all_acceptable_alternatives_and_sums_routes():
    spans = torch.tensor([0, 1, 96, 97, 192])
    gold = torch.tensor([[0, 97, -1]])
    scores = torch.full((1, 384), -torch.inf, dtype=torch.float64)
    scores[0, spans + 96] = torch.tensor([3.0, 1.0, 2.0, -9.0, 1.0], dtype=torch.float64)
    scores.requires_grad_(True)
    routes = torch.tensor([[0, 96, 97, 1, 96, -1]])
    mass = torch.tensor([[0.25, 0.25, 0.25, 0.125, 0.125, 0.0]], dtype=torch.float64)
    sizes = torch.tensor([[1, 3]])

    def get(x, condition):
        y, v = s.compete(x, sizes, gold, routes, mass, condition=condition)
        assert v.item()
        return y.sum()

    direct = get(scores, False)
    cond = get(scores, True)
    restricted = (scores[0, spans[[1, 2, 4]] + 96] / 2).log_softmax(0)
    expected = -0.25 * restricted[0] - 0.75 * restricted[1]
    torch.testing.assert_close(cond, expected)
    u = torch.autograd.grad(cond, scores)[0]
    v = torch.autograd.grad(expected, scores)[0]
    torch.testing.assert_close(u, v)
    assert torch.isfinite(u).all() and abs(u.sum().item()) < 1.0e-14
    assert u[0, 96] == 0 and u[0, 193] == 0 and u[0, 288] > 0
    assert torch.autograd.grad(direct, scores)[0][0, 193] != 0
    alt = scores.detach().clone()
    alt[0, spans + 96] += 400.0
    alt[0, 96] += 1000.0
    alt[0, 193] -= 1000.0
    torch.testing.assert_close(get(alt, True), cond)


@pytest.mark.parametrize("condition", [False, True])
def test_zero_surviving_mass(condition):
    scores = torch.full((2, 192), -torch.inf)
    scores[:, 96] = 1.0
    scores.requires_grad_(True)
    loss, valid = s.compete(
        scores,
        torch.tensor([[1, 1], [1, 1]]),
        torch.tensor([[0], [0]]),
        torch.tensor([[0], [-1]]),
        torch.tensor([[1.0], [0.0]]),
        condition=condition,
    )
    assert not loss.any() and valid.tolist() == [not condition, False]
    loss.sum().backward()
    assert (scores.grad == 0).all()


def test_illegal_address():
    scores = torch.full((1, 192), -torch.inf)
    scores[0, 96] = 3.0
    with pytest.raises(RuntimeError):
        s.compete(
            scores,
            torch.tensor([[1, 1]]),
            torch.tensor([[0]]),
            torch.tensor([[1]]),
            torch.tensor([[1.0]]),
            condition=False,
        )


def test_pair_offsets_centering_and_zero():
    sizes = torch.tensor([[2, 4], [3, 4]])
    a = torch.arange(4 * 8, dtype=torch.float32).view(4, 8)
    h = torch.full((2, 8, 8), -2000.0)
    h[0, 2:6] = a + 27
    h[1, 3:7] = a - 8
    slots = torch.tensor([[0, 1, 3, 3, -1]])
    assert not s.displace(h, sizes, slots).any()
    h[0, 2] += 4
    out = s.displace(h, sizes, slots)
    assert out[0, :, 0].tolist() == [3.0, -1.0, -1.0, -1.0, 0.0]
    a, v = s.alignment(out, out, slots)
    assert v[0]
    torch.testing.assert_close(a, torch.ones(1))
    a, v = s.alignment(out, out * 0, slots)
    assert not v[0] and a[0] == 0


def test_lost_or_reversed_pair():
    b = Box(rows=[1, 0, 2], pairs=1)
    c = Box(rows=range(3), matches=np.array([[1, 0]]), plans=[[b], [b]])
    assert s.assignments(c).tolist() == [-1, 0, -1]
    b.rows = [0, 1, 2]
    with pytest.raises(ValueError):
        s.assignments(c)
    b.pairs = 0
    with pytest.raises(ValueError):
        s.assignments(c)


def test_synthetic_step_on_deployed_network():
    torch.set_num_threads(1)
    torch.manual_seed(603141)
    bank = torch.randn(64, 384)
    base = ContextReader()
    start = None
    signals = s.Guidance(
        torch.tensor([[0, 1, 96], [0, 1, 96]]),
        torch.tensor([[0.2, 0.3, 0.5], [0.1, 0.6, 0.3]]),
        torch.tensor([[0, 2, 3, -1]]),
        torch.randn(1, 4, 128),
    )
    page = Page(
        torch.randint(1, 64, (2, 64)),
        torch.randint(0, 255, (2, 64, SIDE), dtype=torch.uint8),
        None,
        torch.tensor([[2, 4], [3, 4]]),
    )
    batch = (page, torch.tensor([[0], [96]]), 1)
    for arm in s.ARMS:
        m = s.Student(base, arm)
        optimizer = m.optimizer()
        x = s.report(s.update(m, optimizer, bank, batch, signals, 1, 20954, arm), 1)
        assert x["guided"] == 2 and x["cross_entropy"] > 0
        assert (x["mean_predictor_gradient"] > 0) == (arm == "change")
        if start is None:
            start = x["nll"]
        assert start == x["nll"]
        assert np.isfinite(x["objective"]) and x["gradient"] > 0
