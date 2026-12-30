from decimal import Decimal, localcontext
from itertools import product
from math import log, inf, nan
import pytest

from equisymbol.document_eye import bounded_evidence as model
from equisymbol.document_eye import evidence


def letter(m):
    return ((m, 0), (0, m))


def test_all_prefixes_and_contamination():
    # Adverse rank orders, overwhelming decoys and repeated margins.
    for values in product((-300.0, -2.0, 1.0, 3.0, 300.0), repeat=5):
        logits = [letter(x) for x in values]
        winner, done = model.decision(logits, 5)
        assert done and winner <= evidence.best(logits)
        truth = min(
            range(5), key=lambda i: (i + 1) * (1 + 15 * (-Decimal(values[i])).exp())
        )
        assert truth == winner
        for k in range(1, 6):
            w, certified = model.decision(logits[:k], 5)
            if certified:
                assert winner == w
                break


def test_rank_dominates_and_may_change_the_answer():
    a, b = letter(3.0), letter(100.0)
    assert evidence.best([a, b]) == 1
    assert model.decision([a], 2) == (0, True)
    assert model.decision([a, b], 2) == (0, True)
    assert model.decision([b], 1) == (0, True)
    assert model.decision([letter(log(15))], 5) == (0, True)
    assert model.decision([letter(2.0)], 5) == (0, False)


def test_finite_large_margins_and_guardrails():
    assert model.log_cost(2, 10000.0) == log(2)
    assert model.log_cost(4, -10000.0) == pytest.approx(log(60) + 10000)
    with localcontext() as ctx:
        ctx.prec = 50
        v = Decimal("1.765")
        assert model.log_cost(5, float(v)) == pytest.approx(
            float((5 * (1 + 15 * (-v).exp())).ln())
        )
    for k in (0, True, 1.5, 6):
        with pytest.raises(ValueError):
            model.log_cost(k, 0.0)
        with pytest.raises(ValueError):
            model.decision([letter(1.0)], k)
    for m in (inf, nan, -inf):
        with pytest.raises(ValueError):
            model.log_cost(1, m)
        with pytest.raises(ValueError):
            model.decision([letter(m)], 1)
    for values in ([], [letter(1), letter(2)]):
        with pytest.raises(ValueError):
            model.decision(values, 1)
