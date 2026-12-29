"""Check the temporal and spatial contracts with explicit small distributions."""

import math
import pytest
import torch
from equisymbol import turn_attention as m


def direct(p, i, logw):
    values = logw.exp().tolist()
    k = [values[sum(j - i >= d for d in m.BREAKS)] for j in range(len(p))]
    return math.log(math.fsum(a * b for a, b in zip(p, k)) / math.fsum(k) * len(k))


@pytest.mark.parametrize("n", [1, 5, 16, 33, 99, 257, 1025, 4096])
def test_prefix_differences_match_pointwise_terms(n):
    g = torch.Generator().manual_seed(n)
    prior = torch.rand(2, n, generator=g, dtype=torch.double)
    k = torch.rand(3, m.SLOTS, dtype=torch.double, generator=g) * 8 - 4
    prior[0, n // 2 + 1 :] = 0
    prior = prior / prior.sum(1, keepdim=True)
    cut = torch.tensor([min(n, n // 2 + 1), n])
    owner = torch.tensor([0, 1, 1])
    x = torch.stack([torch.linspace(0, int(cut[j]) - 1, 7).long() for j in owner])
    z = m.move(prior, cut, owner, x, k)
    for a, b in enumerate(owner):
        for t, q in enumerate(x[a].tolist()):
            assert z[a, t].item() == pytest.approx(
                direct(prior[b, : cut[b]].tolist(), q, k[a]), abs=4e-12
            )
    neutral = m.move((prior > 0).double() / cut[:, None], cut, owner, x, k)
    assert neutral.abs().max().item() < 1e-10


def population():
    # Two turns of length 7 each. Two partially overlapping views. Four
    # candidate marks per window and one padding column on the short side.
    torch.manual_seed(257)
    t = torch.randn(4, 6, m.INTERVAL, dtype=torch.double, requires_grad=True)
    live = torch.tensor([[0, 1, 1, 1, 0, 0], [0, 0, 1, 1, 1, 1]] * 2).bool()
    pos = (torch.arange(6) - 1)[None, :].expand(4, -1)
    basis = torch.tensor([0, 2, 0, 2])
    hi = 7 - (pos + basis[:, None])
    slots = (torch.arange(m.INTERVAL) < hi[:, :, None]) & live[:, :, None]
    scores = t.masked_fill(~slots, m.MASK)

    def x(*shape):
        return torch.randn(*shape, dtype=torch.double, requires_grad=True)

    v = m.Observed(
        scores, x(4), x(4, 2), x(4, m.WORDS), x(4, 6), x(4, m.SLOTS), pos, live
    )
    order = m.Order(
        torch.tensor([0, 0, 1, 1]),
        torch.tensor([-1, 0]),
        basis,
        torch.tensor([7, 7]),
        torch.arange(7),
        torch.tensor(m.BREAKS),
    )
    priors = torch.tensor([3 / 7, 4 / 7] * 2, dtype=torch.double).log()
    alternatives = torch.tensor(
        [[m.INTERVAL + 1, -1], [2 * m.INTERVAL, -1], [-1, -1], [5 * m.INTERVAL, -1]]
    )
    y = (
        priors,
        torch.arange(4).view(2, 2),
        alternatives,
        torch.zeros(2, dtype=torch.long),
    )
    labels = torch.tensor([[0, 2, 3, 2], [4, 6, -1, 1]])
    return t, v, order, y, labels


def test_complete_denominator_and_marginal_gradient():
    t, v, order, y, labels = population()
    loss = m.objective(v, order, y, labels, True)
    pos, raw = m.assemble(v, order)
    p = raw.softmax(1)
    loss.sum().backward()
    assert torch.isfinite(t.grad).all() and t.grad.abs().sum() > 0
    assert v.preference.grad[:2].count_nonzero() == 0
    assert (
        torch.isfinite(v.preference.grad).all()
        and v.preference.grad[2:].abs().sum() > 0
    )
    for b in range(2):
        total = hit = 0
        for row in (2 * b, 2 * b + 1):
            a = math.exp(y[0][row].item())
            total += a * v.word[row].exp().sum().item()
            if labels[b, 2] >= 0:
                hit += a * math.exp(v.word[row, labels[b, 2]].item())
            q = v.span[row].flatten().softmax(0).view(6, -1)
            for i in range(6):
                if not v.legal[row, i]:
                    continue
                z = (
                    direct(p[0].tolist(), int(pos[row, i]), v.preference[row])
                    if b
                    else 0.0
                )
                mass = a * math.exp(v.first[row].item() + z)
                for j, val in enumerate(q[i].tolist()):
                    total += mass * val
                    if i * m.INTERVAL + j in y[2][row].tolist():
                        hit += mass * val
        assert loss[b, 0].item() == pytest.approx(
            -math.log(hit / total) * int(labels[b, 3]) * 0.5, abs=1e-11
        )
        assert loss[b, 1].item() == pytest.approx(
            -math.log(p[b, labels[b, 0] : labels[b, 1]].sum()), abs=1e-11
        )


def test_no_teacher_leakage_no_future_no_unrelated_page():
    _, v, order, y, a = population()
    loss = m.objective(v, order, y, a, True)
    b = a.clone()
    b[0] = torch.tensor([1, 3, -1, 1])
    target = y[2].clone()
    target[:2] = -1
    changed = m.objective(v, order, (y[0], y[1], target, y[3]), b, True)
    assert torch.equal(changed[1], loss[1])
    reset = order._replace(previous=torch.tensor([-1, -1]))
    detached = m.objective(v, reset, y, a, True)
    assert torch.equal(detached, m.objective(v, order, y, a, False))
    assert torch.equal(detached[0], loss[0]) and abs((loss - detached)[1, 0]) > 1e-5
    with torch.no_grad():
        v.location[2:] *= 100
        v.span[2:] *= 0
    assert torch.equal(m.objective(v, order, y, a, True)[0], loss[0])
