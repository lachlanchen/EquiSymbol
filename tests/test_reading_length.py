"""Tests of a next-mark decision and independent full-path likelihood."""

import math
import random
from itertools import product

import pytest
import torch

from equisymbol.reading_length import law
from equisymbol.reading_length.model import Length, base, decide, initial
from equisymbol.reading_on.model import Writer
from equisymbol.reading_on.filter import SMOOTH


def brute(x, y, draws, jumps):
    # Every latent explanation is a different recursive node, even with equal keys.
    if not y:
        return [1.0]
    rest = brute(x, y[1:], draws[1:], jumps[1:])
    weights = [draws[0][y[0]] * v for v in rest]
    for i, a in enumerate(x):
        for j, mass in enumerate(jumps[0][i], 1):
            if mass:
                assert a and i + j <= len(x) and 0 not in x[i : i + j]
                if j <= len(y) and x[i : i + j] == y[:j]:
                    weights.extend(
                        mass * v for v in brute(x, y[j:], draws[j:], jumps[j:])
                    )
    return weights


def test_aliased_latent_explanations_and_stop():
    x = torch.tensor([[0, 1, 1, 2, 0, 1, 1, 2, 2, 0]])
    y = torch.tensor([[1, 1, 2, 0]])
    torch.manual_seed(88)
    raw = torch.randn(1, 4, 4)
    site = torch.randn(1, 4, x.size(-1)).masked_fill(x[:, None, :] == 0, -torch.inf)
    gate = torch.randn(1, 4, 2)
    ds = torch.randn(1, 4, 32)
    edges = law.probabilities(x, y, raw, site, gate[..., 0], ds)
    ll = law.reference(law.log_edges(edges), torch.tensor([4]))[0]
    rest = initial(x)
    path = 0.0
    draws, jumps = [], []
    for t in range(y.size(1)):
        draw, move = base(
            raw[:, t], site[:, t], gate[:, t], ds[:, t], law.limits(x), False
        )
        assert abs(float(draw.sum() + move.sum()) - 1) < 1e-6
        draws.append(draw.tolist()[0])
        jumps.append(move.tolist()[0])
        action, rest, dist = decide(x, rest, draw, move, 4, y[:, t])
        assert abs(float(dist.sum()) - 1) < 1e-6
        path += math.log(float(action[0, 3]))
        assert abs(float(rest.free + rest.pending.sum()) - 1) < 1e-6
    explain = brute(x[0].tolist(), y[0].tolist(), draws, jumps)
    assert len(explain) > 100
    assert float(ll) == pytest.approx(math.log(sum(explain)), abs=2e-6)
    assert path == pytest.approx(float(ll), abs=2e-6)
    assert sum(explain) > max(explain) > 0
    assert rest.free.item() == 1 and not rest.pending.any()


def test_surface_mode_and_multi_mark_guarantee():
    # Highest single path emits 4, but pooled evidence chooses 3, 5, 3.
    x = torch.tensor([[0, 3, 5, 3, 0, 4, 0, 3, 5, 3, 0]])
    move = torch.zeros(1, x.size(1), 4)
    move[0, 1, 2] = move[0, 7, 2] = 0.3
    move[0, 5, 0] = 0.35
    draw = torch.tensor([[0.04, 0.01]])
    state = initial(x, 4)
    for i, mark in enumerate([3, 5, 3]):
        action, state, _ = decide(x, state, draw, move, 6)
        assert action[0, 0] == mark and action[0, 2] == 1 + i
        assert action[0, 7] == float(i != 0)
        assert action[0, 3] == pytest.approx(0.6 if i == 0 else 1.0)
    assert state.free == 1


def test_unseen_and_tie_in_local_order():
    x = torch.tensor([[0, 6, 3, 0]])
    proposal = torch.tensor([[[0.0], [0.4], [0.4], [0.0]]])
    action, state, _ = decide(x, initial(x, 1), torch.tensor([[0.2]]), proposal, 7)
    assert action[0, 0] == 6 and action[0, 2] == 1
    p = proposal * 0.75
    action, _, _ = decide(x, state, torch.tensor([[0.4]]), p, 7)
    assert action[0, 0] == 0 and action[0, 2] == -1


def test_doubling_and_limits_equal_scalar():
    rng = random.Random(84)
    x = [rng.randrange(4) for _ in range(57)] + [1] * 69
    y = [1] * 42 + [0] + [rng.randrange(4) for _ in range(30)]
    xx, yy = torch.tensor([x]), torch.tensor([y])
    for cap in [1, 2, 8, 32, 64, 128]:
        r = law.common(xx, yy, cap)[0].tolist()
        avail = law.limits(xx, cap)[0].tolist()
        for t, i in product(range(len(y)), range(len(x))):
            d = 0
            while (
                d < cap
                and i + d < len(x)
                and t + d < len(y)
                and x[i + d]
                and x[i + d] == y[t + d]
            ):
                d += 1
            assert r[t][i] == d and d <= avail[i]
    with pytest.raises(ValueError):
        law.common(xx, yy, 7)


def test_singleton_all_duration_mass_away_and_gap():
    x = torch.tensor([[0, 1, 0, 2, 0]])
    shock = torch.full((1, 32), -1000.0)
    shock[0, -1] = 1000
    draws, p = base(
        torch.zeros(1, 3),
        torch.tensor([[-torch.inf, 0.0, -torch.inf, 0.0, -torch.inf]]),
        torch.zeros(1, 2),
        shock,
        law.limits(x),
        False,
    )
    assert p[0, :, 1:].sum() == 0 and p.sum() == pytest.approx(0.5 * (1 - SMOOTH))
    assert draws.sum() + p.sum() == pytest.approx(1)


def test_bucket_derivative():
    x = torch.tensor([[0, 1, 1, 1, 0]])
    y = torch.tensor([[1, 1, 0]])
    torch.manual_seed(33)
    a = torch.rand(1, 3, 5, dtype=torch.float64, requires_grad=True)
    matched = law.common(x, y, 4)
    out = law.tail(a, matched, 4)
    brute = torch.stack([(a * (matched >= i)).sum(-1) for i in range(1, 5)], -1)
    assert torch.equal(out, brute) or torch.allclose(out, brute, atol=1e-14)
    z = torch.randn_like(brute)
    assert torch.allclose(
        torch.autograd.grad(brute, a, z)[0], torch.autograd.grad(out, a, z)[0]
    )


def test_full_model_cache_and_identical_start_to_jump():
    torch.manual_seed(666)
    model = Length(11).eval()
    torch.manual_seed(666)
    old = Writer(11, "jump").eval()
    state = model.state_dict()
    for k, w in old.state_dict().items():
        assert torch.equal(state[k], w)
    x = torch.tensor([[0, 5, 11, 0, 5, 3, 11, 0], [0, 3, 3, 0, 2, 1, 9, 0]])
    bank = torch.randn(12, 768)
    enc = tuple(torch.randn(*x.shape, 768) for _ in range(3)) + (
        torch.randn(*x.shape, 2),
        torch.ones(2, 1, 1, 8, dtype=torch.bool),
    )
    with torch.inference_mode():
        answer = model.generate(bank, x, enc, limit=6)
        again = model.generate(bank, x, enc, limit=6, cache=False)
        single = model.generate(bank, x, enc, limit=6, short=True)
        jump = old.generate(bank, x, enc, limit=6)
    assert torch.allclose(answer, again, atol=1e-6) and torch.allclose(
        single, jump, atol=1e-6
    )
    y = torch.tensor([[5, 3, 0], [3, 3, 0]])
    val = model(bank, x, y, enc)
    (-val.mean()).backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )
    assert model.duration.weight.grad.abs().sum() > 0


def test_joint_certificate_never_uses_later_choices():
    x = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 4, 0]])
    pre = torch.zeros(1, 9, 4, dtype=torch.float64)
    pre[0, 1, 2] = 0.3
    pre[0, 5, 2] = 0.25
    pre[0, 5, 0] = 0.1
    reply = torch.tensor([[1, 2, 3, 0]])
    pending = [pre] + [torch.zeros_like(pre)] * 3
    upper = law.committed(x, reply, pending)
    assert upper[0, 0].tolist() == pytest.approx([0.65, 0.55, 0.30, 0.0])
    assert upper[0, 1:].sum() == 0
    reply[0, 2] = 4
    other = law.committed(x, reply, pending)
    assert other[0, 0].tolist() == pytest.approx([0.65, 0.55, 0.25, 0.0])
