"""Check physical ownership and the actual null-vs-interval law."""

from itertools import product
from math import exp, log, prod

import pytest
import torch

from equisymbol.phrase_reader import Field
from equisymbol.phrase_reader import Reader as Base
from equisymbol.window_reader import (
    INTERVAL,
    LIMIT,
    OVERLAP,
    PAGE,
    QUESTION,
    Reader,
    Reading,
    combine,
    objective,
    summarize,
    windows,
)


def test_every_legal_start_length_and_question():
    # The image and the valid ends for each start form contiguous ranges.
    # On each block the rightmost start has the most demanding upper bound.
    # Thus this checks all intervals without constructing ~100 billion triples.
    expected = 0
    for q in range(1, QUESTION + 1):
        for n in range(1, PAGE + 1):
            views = windows(n, q)
            prior = 0
            for i, w in enumerate(views):
                assert prior == w.first
                assert 0 <= w.origin <= w.first < w.stop <= w.end <= n
                assert (w.stop - 1) + min(INTERVAL, n - w.stop + 1) <= w.end
                assert w.size + q <= LIMIT
                assert w.address(w.stop - 1, min(n, w.stop - 1 + INTERVAL)) >= 0
                if i:
                    assert views[i - 1].end - w.origin >= OVERLAP
                prior = w.stop
            assert prior == n
            h = min(n, INTERVAL)
            expected += h * (n + 1) - h * (h + 1) // 2
    assert expected == sum(
        QUESTION * (PAGE - i + 1) * (PAGE - i + 2) // 2 for i in range(1, INTERVAL + 1)
    )


def example():
    # Four views with two alternative gold locations in different views
    # on the first page, and no available answer on the second page.
    data = Reading(
        torch.tensor(
            [[0.1, 0.5, -2.0], [2.0, -1.0, 0.25], [1.0, 4.0, 5.0], [1.0, 2.0, 0.0]],
            dtype=torch.float64,
            requires_grad=True,
        ),
        torch.tensor([0.2, 2.1, -0.5, -1.5], dtype=torch.float64, requires_grad=True),
        torch.zeros(4, 2, dtype=torch.float64, requires_grad=True),
    )
    args = (
        torch.tensor([0.7, 0.3, 0.6, 0.4], dtype=torch.float64).log(),
        torch.tensor([[0, 1], [2, 3]]),
        torch.tensor([[-1, 1], [2, -1], [-1, -1], [-1, -1]]),
        torch.tensor([1, 0]),
    )
    return data, args


@pytest.mark.parametrize("joint", [True, False])
def test_enumerate_active_sets_and_equivalent_gradient(joint):
    r, args = example()
    prior, members, targets, _ = args
    obs, language = objective(r, *args, joint=joint)
    torch.testing.assert_close(language, torch.full_like(obs, log(2)))
    other = []
    p = r.logits.softmax(1)
    choice = (r.strength + prior).sigmoid()
    for u, v in members.tolist():
        normal = 0.0
        gold = 0.0
        for i, j in product(range(-1, 3), repeat=2):
            if joint and i >= 0 and j >= 0:
                continue
            mass = prod(
                1 - choice[w] if k < 0 else choice[w] * p[w, k]
                for w, k in [(u, i), (v, j)]
            )
            normal += mass
            if (u == 0 and (i, j) in [(1, -1), (-1, 2)]) or (
                u == 2 and (i, j) == (-1, -1)
            ):
                gold += mass
        other.append(-(gold / normal).log())
    expect = torch.stack(other)
    torch.testing.assert_close(obs, expect)
    a, b = (torch.autograd.grad(z.sum(), r[:2]) for z in (obs, expect))
    for x, y in zip(a, b):
        assert x.isfinite().all()
        torch.testing.assert_close(x, y, atol=1e-12, rtol=1e-10)


def test_single_view_is_identical_and_padding_has_no_gradient():
    r, args = example()
    prior, _, targets, lang = args
    args = (prior, torch.tensor([[0, -1, -1], [3, -1, -1]]), targets, lang)
    a, b = (objective(r, *args, joint=j)[0] for j in (True, False))
    torch.testing.assert_close(a, b)
    (a.sum() + b.sum()).backward()
    for t in r[:2]:
        assert t.grad.isfinite().all() and (t.grad[1:3] == 0).all()


def test_combine_preserves_global_mode_and_normalization():
    q, n = 33, 2874
    plans = windows(n, q)
    raw = []
    weights = {}
    for i, w in enumerate(plans):
        p = (i + 1) / 20
        strength = i - 2.0
        a = (q + w.first - w.origin) * INTERVAL
        raw.append([a, log(p), strength, 0, 1])
        weights[i] = exp(strength) * (w.stop - w.first) / n
    answer = combine(plans, q, raw)
    i = answer.view
    assert i == len(plans) - 1 and answer.language == 1
    assert answer.left == plans[i].first and answer.right == answer.left + 1
    assert answer.probability == pytest.approx(
        weights[i] * p / (1 + sum(weights.values()))
    )
    assert answer.empty == pytest.approx(1 / (1 + sum(weights.values())))
    assert answer.conditional == pytest.approx(answer.probability / (1 - answer.empty))
    assert answer.accepted([1000, answer.log_odds])
    raw[i][0] -= INTERVAL
    with pytest.raises(ValueError):
        combine(plans, q, raw)


def test_large_logits_and_nonfinite_rejection():
    plan = windows(22, 10)
    for x in [-10000, 10000]:
        y = combine(plan, 10, [[10 * INTERVAL, -0.25, x, 0, 1]])
        assert y.empty == float(x < 0)
    with pytest.raises(ArithmeticError):
        combine(plan, 10, [[10 * INTERVAL, 0, float("nan"), 0, 1]])


def test_real_band_on_tiny_visual_field():
    torch.manual_seed(11)
    f = Field(
        torch.tensor([[0, 6, 8, 1], [0, 7, 6, 8]]),
        torch.tensor([[1, 1, 2, 2, 2, 2], [1, 2, 2, 2, 3, 3]]),
        torch.rand(2, 6, 384),
        torch.rand(2, 6, 18),
        torch.tensor([[2, 3], [1, 5]]),
    )
    base = Base(10)
    net = Reader(base)
    out = net(f, torch.tensor([[0, 2], [1, 5]]))
    assert out.strength.shape == (2,)
    assert torch.isfinite(out.logits).sum(1).tolist() == [5, 10]
    assert summarize(out).shape == (2, 5)
    loss, language = objective(
        out,
        torch.zeros(2),
        torch.arange(2).view(-1, 1),
        torch.tensor([[2 * 96], [-1]]),
        torch.tensor([1, 0]),
        joint=True,
    )
    (loss + language).sum().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())


def test_sources_and_absence():
    from research.reading_windows.reserve import annotation

    q = {
        "answers": [
            {"text": "abc", "answer_start": 3},
            {"text": "abc", "answer_start": 3},
            {"text": "CANNOTANSWER", "answer_start": 6},
        ]
    }
    assert annotation(q, "xyzabc", "en") == [[3, 6]]
    assert annotation(q, "xyzabd", "en") is None
    q["answers"].pop(0)
    assert annotation(q, "xyzabc", "en") is None
    q["answers"].pop(0)
    assert annotation(q, "xyzabc", "en") == []
    assert annotation(dict(q, is_impossible="false"), "xyzabc", "zh") is None
    assert annotation(dict(q, is_impossible="true"), "xyzabc", "zh") == []


def test_calibration_agrees_with_every_distinct_score_at_ties():
    import numpy as np

    from research.reading_windows.calibrate import threshold

    rng = np.random.default_rng(7523)
    for _ in range(96):
        values = rng.integers(0, 11, size=75)
        status = rng.integers(0, 3, size=75)
        pos = int((status != 2).sum())
        neg = 75 - pos
        row = threshold(values, status == 0, status == 2)
        options = []
        for cut in sorted(set(values)):
            k = sum(v >= cut and a == 0 for v, a in zip(values, status, strict=True))
            z = sum(v < cut and a == 2 for v, a in zip(values, status, strict=True))
            if 10 * k >= 9 * int((status == 0).sum()):
                options.append((k * neg + z * pos, k, cut))
        assert max(options)[-1] == row["cutoff"]
    with pytest.raises(ValueError):
        threshold([0, 1], [False, False], [True, False])
