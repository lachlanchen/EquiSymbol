import math
import pytest
from equisymbol.document_eye import evidence as e


def pair(x, bias=0.0, offset=0.0):
    return [[x + bias, 0.0], [bias + offset, x + offset]]


def test_counterbalance_ignores_answer_symbol_and_row_offset():
    for x in (-5, 0, 3):
        assert e.contrast(pair(x, bias=16.0, offset=-12.0)) == x
    first, second = e.alternatives()
    assert first.index(e.YES) < first.index(e.NO)
    assert second.index(e.NO) < second.index(e.YES)


def test_prior_and_margin():
    votes = [pair(0), pair(0.5)]
    assert e.best(votes) == 0 and e.best(votes, prior=False) == 1
    assert e.best(votes + [pair(2.0)]) == 2
    assert e.best([pair(0), pair(math.log(2.0))]) == 0
    assert e.best([pair(2)] * 5, prior=False) == 0
    for invalid in ([], [pair(2.0)] * 6, [pair(float("nan"))]):
        with pytest.raises(ValueError):
            e.best(invalid)


def test_reciprocal_prior_matches_posterior():
    # Conditional on the page being present and independent page evidence,
    # comparison of the products cancels every shared false-page factor.
    import random

    rng = random.Random(1234)
    for n in range(1, 6):
        for i in range(120):
            pos = [rng.uniform(0.02, 0.99) for _ in range(n)]
            neg = [rng.uniform(0.02, 0.99) for _ in range(n)]
            evidence = [pair(math.log(a / b), bias=1.0) for a, b in zip(pos, neg)]
            full = [
                math.prod(pos[k] if k == j else neg[k] for k in range(n)) / (1 + j)
                for j in range(n)
            ]
            assert e.best(evidence) == max(range(n), key=full.__getitem__)


def test_branch_checks_both_visual_prefixes():
    x = (1, 99, 99, 2, 99, 3, 4, 5)
    assert e.common(x, x[:-2] + (8, 1), 99) == 6
    for invalid in (
        x,
        x[:-1],
        (2, 99, 99, 2, 99, 4),
        (1, 99, 99, 5, 99),
        x[:-2] + (7, 99),
    ):
        with pytest.raises(ValueError):
            e.common(x, invalid, 99)
