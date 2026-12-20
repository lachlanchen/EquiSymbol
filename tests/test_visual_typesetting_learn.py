from types import SimpleNamespace as Ns
import torch
from torch.nn import functional as F
import pytest

from research.visual_typesetting import learn as a


def test_independent_log_and_gradient():
    torch.manual_seed(121)
    st = torch.randn(2, 6, 8, requires_grad=True)
    w = torch.randn(10, 8)
    trunk = Ns(language_model=Ns(embed_tokens=Ns(weight=w)))
    gate = a.m.inline.Switch(8)
    gate.weight.data.normal_()
    samples = [
        dict(y=[2, 1, 0], flags=[0, 1, -1], count=2),
        dict(y=[0], flags=[-1], count=1),
    ]
    amount, s = a.loss(trunk, Ns(switch=gate), st, (2, 3), samples, list(range(10)))
    assert s[-1].item() == 2
    gold = 0
    for i, start in enumerate((1, 2)):
        r = samples[i]
        for j, (k, flag) in enumerate(zip(r["y"], r["flags"], strict=True)):
            h = st[i, start + j]
            logits = F.linear(h, w[: r["count"] + 1])
            g = gate(h).sigmoid()
            p = logits.softmax(-1)[k]
            if flag in [0, 1]:
                p = p * (g if flag else 1 - g)
            gold = gold - p.log() / len(r["y"])
    torch.testing.assert_close(amount, gold)
    args = (st, gate.weight, gate.bias)
    for x, y in zip(
        torch.autograd.grad(amount, args), torch.autograd.grad(gold, args), strict=True
    ):
        torch.testing.assert_close(x, y)
    with pytest.raises(ValueError):
        a.loss(trunk, Ns(switch=gate), st, (6, 3), samples, list(range(10)))


def test_shared_steps():
    turns = [
        dict(ids=[1] * 16, y=[1, 0], pool=p, second=b, flags=[0, -1])
        for p in ("sign", "word")
        for b in (True, False)
        for _ in range(12)
    ]
    altered = [dict(t, y=[0], flags=[-1]) if t["second"] else t for t in turns]
    plan, meta = a.schedule(turns, 3)
    plan2, m2 = a.schedule(altered, 3)
    assert meta["assignments"] == m2["assignments"] and meta["labels"] > m2["labels"]
    for step, other in zip(plan, plan2, strict=True):
        assert sorted(sum(step, [])) == sorted(sum(other, []))
