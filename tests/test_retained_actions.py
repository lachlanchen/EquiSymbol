"""Exhaustive leaf law, including padding, an unused operation and log zeros."""

import pytest
import torch
from torch.nn import functional as F
from equisymbol.addressed_reader import Forecast, Reading, MASK
from research.retained_actions.loss import relative, third
from research.retained_actions.panel import remainder
from research.answer_bridge import study

LOOKS = torch.tensor([[2, 0], [1, -1]])


def law(seed):
    rng = torch.Generator().manual_seed(seed)
    grad = []

    def raw(*shape):
        v = torch.randn(*shape, generator=rng, dtype=torch.float64, requires_grad=True)
        grad.append(v)
        return v

    def row(lengths, w, fill=MASK):
        shape = torch.tensor(lengths)[:, None] > torch.arange(w)[None, :]
        value = raw(len(lengths), w).masked_fill(~shape, MASK)
        return F.log_softmax(value, -1).masked_fill(~shape, fill)

    terms = Reading(
        row([6, 3], 6),
        row([2, 1], 2),
        row([4, 3, 5], 5, -torch.inf),
        row([2, 2], 2),
        row([4, 1], 4),
        row([1, 0], 2),
        row([6, 0], 7),
        row([6, 0], 7),
    )
    return Forecast(terms, raw(2), torch.zeros(2, 3)), grad


def enumerate_actions(out, i):
    y = out.log_odds[i].sigmoid()
    p = out.positive
    res = [(1 - y).reshape(1)]
    for j, loc in enumerate(LOOKS[i]):
        if loc >= 0:
            res.append(
                y
                * p.log_kind[i, 0].exp()
                * p.log_view[i, j].exp()
                * p.log_quote[loc].exp()
            )
    for k, leaf in enumerate(p[3:], 1):
        res.append(y * p.log_kind[i, k].exp() * leaf[i].exp())
    vector = torch.cat(res)
    assert abs(float(vector.detach().sum()) - 1) < 1e-10
    return vector[vector > 0]


@pytest.mark.parametrize("seed", [3, 7, 19, 46])
def test_flatten(seed):
    old, _ = law(58)
    with torch.no_grad():
        ref = Forecast(
            Reading(*(v.detach() for v in old.positive)),
            old.log_odds.detach(),
            old.script,
        )
    new, g = law(seed)
    expected = []
    for i in range(2):
        x, y = (enumerate_actions(m, i) for m in [ref, new])
        expected.append((x * (x.log() - y.log())).sum())
    total = torch.stack(expected)
    here = relative(ref, new, LOOKS)
    assert torch.allclose(here, total, atol=1e-12, rtol=0)
    a = torch.autograd.grad(here.sum(), g, retain_graph=True)
    b = torch.autograd.grad(total.sum(), g)
    for left, right in zip(a, b, strict=True):
        assert torch.isfinite(left).all() and torch.allclose(
            left, right, atol=1e-12, rtol=0
        )
    assert not relative(ref, ref, LOOKS).any()


def test_extreme():
    f, _ = law(3)
    a, b = (
        f._replace(log_odds=torch.tensor([2000.0, -2000.0])),
        f._replace(log_odds=torch.tensor([-2000.0, 2000.0])),
    )
    assert relative(a, b, LOOKS).tolist() == [2000.0, 2000.0]


def test_third():
    old = dict(p=torch.tensor([6.0, 0.0]), z=torch.tensor(3))
    new = dict(p=torch.tensor([0.0, -3.0]), z=torch.tensor(3))
    assert third(old, new)["p"].tolist() == [4.0, -1.0]
    with pytest.raises(ValueError):
        third(old, dict(new, z=torch.tensor(4)))
    with pytest.raises(ValueError):
        third(old, dict(new, p=torch.tensor([torch.nan, 0.0])))


def test_avoid_whole_pair():
    rows = [
        dict(
            id=str(j),
            ids=[str(j) + "alpha", str(j) + "beta"],
            first=str(j) + "A" + "x" * 49,
            second=str(j) + "B",
            prompt="go" + str(j),
            slot="wh#1",
            entity=str(j),
            whole="full" + str(j),
        )
        for j in range(134)
    ]
    # Every representative has distinct supports. Most share only short runs.
    for j, r in enumerate(rows):
        r["first"] = str(j) + "A"
    rows[0]["first"] += "x" * 49
    rows[130]["first"] += "x" * 49
    rows[132]["prompt"] = "go0"
    prior = [
        dict(original=r["id"], components=r["ids"], id=study.key("public", r["id"]))
        for r in rows[:128]
    ]
    chosen, cover = remainder(rows, prior)
    assert cover["remaining"] == 1 and chosen[0][0]["id"] == "128"
    assert cover["excluded"] == dict(passage_47=1, question=1)
