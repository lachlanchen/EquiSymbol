"""The refinement changes a marginal, never an operand position oracle."""

from itertools import combinations
from math import log
import pytest
import torch
from equisymbol import number_places as g, numerical_vision as m
from research.reading_quantities import data, learning, grade


def test_clause_without_solution():
    x = "家里有8.9公斤米，又买了1.1公斤，还剩多少？"
    p, q = data.split(x)
    assert q == "还剩多少？" and p + q == x
    assert data.split("合计多少？") is None
    assert data.split("Read 1.25 liters. How much?") == (
        "Read 1.25 liters.",
        " How much?",
    )


def test_patterns():
    a = "有５.１个，还要3个。"
    b = "有1个,还要   30 个?"
    c = "有1个，拿走30个。"
    assert data.patterns(a)[1] == data.patterns(b)[1] != data.patterns(c)[1]
    assert data.patterns(a)[0] != data.patterns(b)[0]


def test_source_and_aliases():
    raw = dict(
        id="a",
        original_text="箱子有5盒、5盒和2盒，一共多少盒？",
        equation="x=5+5",
        ans="10",
    )
    seen = set(), set()
    item, p, t = data.select(raw, seen, None, 21)
    assert item["question"] == "一共多少盒？"
    assert data.options(p, t) == (2, 1)
    assert data.select(raw, None, (seen, set()), 0) == "exact_overlap"
    wrong = dict(raw, original_text="箱子有5盒和2盒，一共多少盒？")
    assert data.select(wrong, None, None, 1) == "missing_mentions"
    assert data.annotate(dict(raw, ans="11")) == "answer_not_exact"
    assert data.annotate(dict(raw, equation="x=3-5", ans="-2")) == "answer_not_exact"
    assert data.annotate(dict(raw, equation="x=5+5%")) == "other_expression"


@pytest.mark.parametrize(
    "values,kind,a,b",
    [
        ([2, 5, 2, 9, 5], g.TOTAL, 2, 5),
        ([0, 4, 9, 0, 4], g.GAP, 0, 4),
        ([2, 2, 5, 2, 8], g.GAP, 2, 2),
        ([0, 0, 0, 3, 3], g.TOTAL, 0, 0),
    ],
)
def test_marginal_and_gradient(values, kind, a, b):
    # Valid rows use strict upper-triangular address probabilities.
    n = len(values)
    torch.manual_seed(42)
    scores = torch.randn(n, n, dtype=torch.double, requires_grad=True)
    mask = torch.ones(n, n, dtype=torch.bool).triu(1)
    pair = scores.masked_fill(~mask, m.MASK).view(1, -1).log_softmax(-1)
    kinds = torch.randn((1, 6), dtype=torch.double, requires_grad=True).log_softmax(-1)
    other = torch.full_like(pair, m.MASK)
    u, v = (pair, other) if kind == g.TOTAL else (other, pair)
    y = a + b if kind == g.TOTAL else abs(a - b)
    got = learning.pair_mass(
        kinds, u, v, torch.tensor([values]), torch.tensor([[kind, a, b, y]])
    )
    routes = [
        pair[0, i * n + j].exp()
        for i, j in combinations(range(n), 2)
        if sorted([values[i], values[j]]) == [a, b]
    ]
    expect = sum(routes).log() + kinds[0, kind]
    assert got.item() == pytest.approx(expect.item(), abs=1e-12)
    left = torch.autograd.grad(got, scores, retain_graph=True)[0]
    right = torch.autograd.grad(expect, scores)[0]
    assert torch.allclose(left, right, rtol=0, atol=1e-12)


def test_masked_padding_and_witness():
    # Real numbers 0,4,9. Padded zero at the fourth address.
    pairs = torch.full((1, 16), m.MASK, dtype=torch.double)
    for k, v in ((1, 0.3), (2, 0.2), (6, 0.5)):
        pairs[0, k] = log(v)
    wt = torch.tensor([[log(0.1)] * 5 + [log(0.5)]], dtype=torch.double)
    score = learning.pair_mass(
        wt, pairs, pairs, torch.tensor([[0, 4, 9, 0]]), torch.tensor([[5, 0, 4, 4]])
    )
    assert score.exp().item() == pytest.approx(0.15)
    output = dict(operation="literal", output=dict(text="4"))
    y = [g.GAP, 0, 4 * g.SCALE, 4 * g.SCALE]
    row = dict(parts=dict(k=dict(response=output)))
    assert grade.one(row, "k", y) == dict(exact=1, supported=0, status="literal")
    output.update(
        operation="difference", operands=[dict(units=4 * g.SCALE), dict(units=0)]
    )
    assert grade.one(row, "k", y) == dict(exact=1, supported=1, status="difference")
    output["output"]["text"] = "4件"
    assert grade.one(row, "k", y)["exact"] == 0


def test_shortfall_blocks_promotion():
    arms = ("retained", "result_only", "calculation")
    stats = {
        k: dict(n=10, **{j: dict(exact=10) for j in arms})
        for k in ("pictured", "typed", "sum", "difference")
    }
    reports = {
        a + "-" + b: dict(exact=dict(ci=[0.2, 0.8]), supported=dict(ci=[0.1, 0.55]))
        for a in arms[1:]
        for b in (*arms[:2], "moved")
    }
    original = {"en": dict(n=50, **{k: 30 for k in arms})}
    assert grade.decision(stats, reports, original, False)["qualified_reader"] is None
    assert (
        grade.decision(stats, reports, original, True)["qualified_reader"]
        == "calculation"
    )
