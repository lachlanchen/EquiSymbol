import math
from types import SimpleNamespace
import torch
from research.interval_fibres import train as t


def test_repeat_and_pair():
    # The first acceptable answer occurs at two different locations on the same page.
    score = torch.full((3, 96 * 5), -torch.inf)
    sizes = torch.tensor([[1, 3], [2, 3], [1, 3]])
    for x, shift in zip(score, (96, 192, 96), strict=True):
        x[shift : shift + 288 : 96] = torch.tensor([0.0, 1.0, 2.0])
    score[1, 192 + 96] = 2.0
    score.requires_grad_()
    f = SimpleNamespace(sizes=sizes)
    ans = torch.tensor([[0, 192], [96, -1], [192, -1]])
    total, (hit, both, assign, nll, bind) = t.loss(
        (f, ans, 1), score, torch.tensor([2.0, 2.0, 1.0])
    )
    a, b, c = 1, math.e, math.exp(2)
    w = -math.log((a + c) / (a + b + c))
    y = -math.log(c / (a + 2 * c))
    z = -math.log(c / (a + b + c))
    p = math.log1p(b / c)
    assert abs(nll.item() - w - y - z) < 1e-6 and abs(bind.item() - p) < 1e-6
    assert (hit, both, assign) == (3, 1, 1)
    assert abs(total.item() - (2 * w + 2 * y + z) / 3 - 0.5 * p) < 1e-6
    total.backward()
    assert score.grad.isfinite().all()
    assert torch.equal(
        score.grad[~score.isfinite()], torch.zeros_like(score.grad[~score.isfinite()])
    )


def test_unpaired():
    scores = torch.zeros((1, 192), requires_grad=True)
    f = SimpleNamespace(sizes=torch.tensor([[1, 1]]))
    value, stats = t.loss((f, torch.tensor([[0]]), 0), scores, torch.tensor([2.0]))
    assert abs(value.item() - 2 * math.log(192)) < 1e-6
    assert stats[-1] == 0
    value.backward()
    assert scores.grad[0, 96] < 0


def test_lr_and_state():
    assert t.rate(511, 10796) == 0.00025
    assert abs(t.rate(10795, 10796) - 0.000025) < 1e-14
    model = torch.nn.Linear(4, 4)
    stamp = t.signature(model)
    with torch.no_grad():
        model.weight[1, 0] += 0.1
    assert stamp != t.signature(model)
