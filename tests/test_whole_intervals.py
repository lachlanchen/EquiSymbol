"""Dense polynomial comparisons, paired gradients and source exclusion."""

import pytest
import torch
from research.whole_intervals import course, events, reserve
from research.ink_span.fit import pack


def test_cyclic_alternative():
    rows = [
        dict(id=str(j), accepted=ans, primary=dict(text=ans[0]))
        for j, ans in enumerate([["北", "南"], ["南"], ["东"], ["西"], ["西北"]])
    ]
    assert course.events(rows[0], "北北门西", rows) == ([(0, 0), (1, 1)], [(3, 3)], "3")
    assert course.events(rows[3], "北北门西", rows) == ([(3, 3)], [(0, 0), (1, 1)], "0")
    assert course.locations("天天天", "天 天") == [(0, 1), (1, 2)]
    assert course.events(rows[1], "南", rows) == ([(0, 0)], [], None)
    assert course.dense([[], [], []]).shape == (3, 1, 2)


@pytest.mark.parametrize("n,limit", [(1, 1), (6, 3), (8, 128), (131, 128)])
def test_partition_gradient(n, limit):
    torch.manual_seed(123)
    k = n + 7
    layers = torch.randn((2, k, 2), dtype=torch.double, requires_grad=True)
    m = torch.ones((2, k), dtype=torch.bool)
    m[:, 3 : n + 3] = False
    mask = layers.masked_fill(m[..., None], -torch.inf)
    y = events.log_partition(mask, limit)
    direct = torch.stack(
        [
            layers[:, i, 0] + layers[:, j, 1]
            for i in range(3, n + 3)
            for j in range(i, min(i + limit, n + 3))
        ],
        1,
    ).logsumexp(1)
    assert torch.allclose(y, direct, atol=1e-11, rtol=0)
    g = torch.autograd.grad(y.sum(), layers, retain_graph=True)[0]
    assert torch.isfinite(g).all() and torch.allclose(g.sum(1), g.new_ones((2, 2)))
    if n <= 8:
        assert torch.allclose(g, torch.autograd.grad(direct.sum(), layers)[0])


@pytest.mark.parametrize("paired", [False, True])
def test_direction_and_repetition(paired):
    rows = torch.tensor([[0, 1, 0, 2, 4, 0, 0], [1, 0, 6, 3, 1, 0, 0]])
    g = pack(rows, 12, torch.Generator())
    z = torch.zeros((2, 12, 2), requires_grad=True)
    hit = torch.tensor([[[0, 0], [1, 1]], [[0, 0], [-1, -1]]])
    alt = torch.tensor([[[3, 3]], [[-1, -1]]])
    objective, info = events.loss(z, g, hit, alt, paired)
    assert objective.requires_grad and not info.requires_grad
    probs = (torch.tensor([5.0, 1.5]) if paired else torch.tensor([4.0, 1.0])).log()
    expect = 0.25 * probs[0] + 0.125 * probs[1] if paired else probs[0] / 2
    torch.testing.assert_close(objective, expect)
    objective.backward()
    assert torch.isfinite(z.grad).all()
    assert z.grad[1].abs().max() == 0
    assert z.grad[0, 7].sum() > 0 and z.grad[0, 4].sum() < 0
    assert bool(z.grad[0, 5].sum() < 0) == paired


def test_admission():
    gate, bad = reserve.rejector([dict(passage="例" * 64, queries=["几点关门？"])])
    assert "几点关门？" in gate or reserve.old.normal("几点关门？") in gate
    assert bad("前" + "例" * 64 + "后") and not bad("例" * 63)
    x = [dict(text="某", answer_start=0), dict(text="年", answer_start=1)]
    assert reserve.choice("明年", x, 0) is None
    assert reserve.choice("明年", x, None) == dict(index=1, text="年", left=1, right=2)


def test_dropout_disable():
    from equisymbol.ink_span.context import Context, D

    net = Context(depth=1)
    x = torch.randn(1, 10, D)
    s = torch.zeros(1, 10, dtype=torch.long)
    y = net(x, s)[0]
    handles = events.regularize(net)
    assert not torch.equal(y, net(x, s)[0])
    assert torch.equal(y, net.eval()(x, s)[0])
    for h in handles:
        h.remove()
    assert torch.equal(y, net.train()(x, s)[0])


def test_recount_complete_unit():
    from collections import defaultdict
    from research.whole_intervals import grade, recount

    rows = []
    matrix = defaultdict(list)
    for i in range(10):
        for k in range(4):
            cases = {}
            for mode in ("point", "whole"):
                for name in ("normal", "no_passage", "no_question"):
                    ok = name == "normal" and (
                        k != 2 or i < (6 if mode == "whole" else 2)
                    )
                    key = mode + "_" + name
                    matrix[key].append(ok)
                    cases[key] = dict(
                        exact=ok,
                        attainable=True,
                        png=None,
                        sequence=None,
                        stop="complete",
                    )
            rows.append(
                dict(
                    i=i,
                    j=k // 2,
                    face=k % 2,
                    source=None,
                    outputs=cases,
                    previous=False,
                    plane=False,
                )
            )
            for key in ("previous", "plane"):
                matrix[key].append(False)
    table = grade.summary(rows, 10)
    assert table["qualified"] and table["all"]["whole_normal"]["pages"] == 6
    assert table["paired"]["whole_normal_vs_point_normal"]["wins"] == 4
    assert recount.contrast(table, matrix) == 5
