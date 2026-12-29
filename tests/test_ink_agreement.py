import random

import numpy as np
import pytest

from equisymbol.reading_on import agreement as a, routes
from research.reading_agreement import exhaustive


def test_equal_prefix_and_unequal_probabilities():
    # The heavier individual site loses to the sum at two other addresses.
    x = ["小", "大", "大"]
    d = a.decide(x, np.array([[0.4], [0.3], [0.3]]))
    assert d["route"] == [0, 0, 1] and d["window"] == 1 and d["prob"] == 0.6


def test_tiny_increment():
    mass = np.array([[0.375], [0.375], [np.nextafter(0.0, 1.0)], [0.25]])
    d = a.decide(["a", "b", "b", "c"], mass)
    assert d["prob"] == 0.375
    assert int(d["numerator"]) == a.numerator(0.375) + 1 and d["ties"] == 1
    assert d["window"] == 1
    d = a.decide(["a", "b", "z", "c"], mass)
    assert d["ties"] == 2 and d["window"] == 0


def test_combinatorial_ties_and_random_posteriors():
    rng = random.Random(12390)
    for i in range(240):
        words = [
            "".join(rng.choices("012你", k=rng.randint(1, 18)))
            for _ in range(rng.randint(1, 6))
        ]
        probs = np.zeros((sum(map(len, words)), 10))
        j = 0
        for word in words:
            for z in range(len(word)):
                for t in range(min(10, len(word) - z)):
                    probs[j, t] = (
                        1.0
                        if i % 6 == 0
                        else rng.choice((0, 0.5, 0.5, 1, 2**-60, rng.random()))
                    )
                j += 1
        if not probs.any():
            probs[0, 0] = 1.0
        probs /= probs.sum()
        got = a.decide(words, probs)
        expected = exhaustive.scan(words, probs)
        assert expected == {k: got[k] for k in expected}
        assert got["proof"]["upper52"] <= got["proof"]["lower52"]


def test_original_selector():
    rng = np.random.default_rng(99)
    for n in (1, 7, 44):
        sizes = rng.integers(1, 150, n)
        words = ["abc" * int(t // 3) + "xy"[: int(t % 3)] for t in sizes]
        scores = routes.Scores(
            *(rng.normal(size=dim) for dim in [n, (n, 224), (n, 224), 48]), sizes
        )
        record = a.select(words, scores)
        original = routes.select(scores)
        assert record["route"] == [original[k] for k in ("window", "start", "end")]
        assert np.isclose(record["route_prob"], np.exp(original["log_joint"]))
        with pytest.raises(ValueError):
            a.select(words + ["x"], scores)


def test_many_tied_maxima():
    words = ["".join(chr(1000 + i) for i in range(1000))]
    v = np.zeros((1000, 48), np.float64)
    v[:, 0] = 0.001
    r = a.decide(words, v)
    assert r["ties"] == 1000 and r["first"] == [0, 0, 1]
    assert r["proof"]["visited_starts"] < v.size


def test_frozen_comparison_and_column_certificate():
    from research.reading_agreement import audit, emit, study
    from fractions import Fraction

    rng = np.random.default_rng(333)
    for k in (1, 4, 12):
        for copy in (True, False):
            words = ["一二一" * (2 + j) for j in range(k)]
            sizes = np.asarray(list(map(len, words)))
            bias = rng.normal(size=48)
            x = rng.normal(size=(k, 449)) if copy else np.zeros((k, 449))
            scores = emit.law(x, bias, sizes)
            rec = emit.predict(scores, words, routes.select(scores), True, True)
            got = study.c.orjson.loads(study.c.orjson.dumps(rec))
            m = a.joint(scores)
            audit.verify(m, words, got)
            expected = Fraction(int(got["numerator"]), 2**1074)
            assert got["prob"] == float(expected)
            with pytest.raises(AssertionError):
                audit.verify(
                    m, words, got | {"numerator": str(1 + int(got["numerator"]))}
                )


def test_risk_threshold_and_utility():
    from research.reading_agreement import audit, calibrate, grade

    assert calibrate.threshold([(0.9, 1)] * 31) is None
    assert calibrate.threshold([(0.9, 1)] * 32 + [(0.9, 0)] * 32) is None
    sample = [(0.9, 1)] * 36 + [(0.9, 0)] * 5 + [(0.2, 0)] * 40
    outcome = calibrate.threshold(sample)
    assert outcome["mass"] == 0.9 and outcome["accept"] == 41
    items = []
    for p, ok in sample:
        take = int(p >= outcome["mass"])
        section = dict(
            exact=ok, any=ok, mass=p, accept=take, utility=take * (2 * ok - 1)
        )
        values = {k: section for k in grade.METHODS}
        items.append(
            dict(
                repeats=2,
                ties=1,
                covered=ok,
                any_covered=ok,
                changed=False,
                panel="historic",
                collection="one",
                values=values,
            )
        )
    assert audit.calibration(items, "pooled") == (0.9, 41, 36)
    panel = grade.evaluate(items)
    assert audit.check(panel, items) == 12
    assert grade.decision(panel, dict(eligible=True)) == dict(
        quotation=dict(address=True, pooled=False),
        filter=dict(address=True, pooled=False),
    )
