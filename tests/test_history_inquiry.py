from fractions import Fraction
import itertools
from types import SimpleNamespace
import numpy as np
import pytest

from equisymbol.document_eye.inquiry import decide, ranks
from equisymbol.document_eye.history import Directory


def test_competition_order():
    assert ranks([1, 4, -2, 4, -2]) == [3, 1, 4, 1, 4]
    assert ranks([0.0, -0.0]) == [1, 1]
    with pytest.raises(ValueError):
        ranks([float("nan")])


def layer(tables, keep=1):
    def record(i, q):
        keys = sorted(q, key=lambda k: -q[k])
        return dict(
            edition="A",
            page=i,
            probability={k: q[k] for k in keys[:keep]},
            ceiling=q[keys[keep]],
        )

    return Directory([record(i + 1, q) for i, q in enumerate(tables)], len(tables[0]))


def test_leader_can_change_and_need_not_be_the_majority():
    eye = layer([dict(a=0.25, b=0.75, c=0), dict(a=0.625, b=0.375, c=0)])
    q = {"a": 0.25}
    assert eye.rank(dict(weights=q), "A")["status"] == "unclear_question"
    d = decide(eye, q, "A", [0, 1], trace=True)
    assert d["joint"] == 2 and d["context"] == 2
    assert decide(eye, {}, "A", [5, 4])["joint"] == 1
    assert decide(eye, {}, "A", [4, 4])["joint"] is None


def test_stored_leader_must_clear_the_rival_upper_bound():
    # Second column is visibly rank 2 but could win on a missing character
    # after accounting for the fact that its leader is unrequested.
    k = 64
    q = {"b": 1.0}
    d = Directory(
        [
            dict(edition="A", page=1, probability={"c": 0.7}, ceiling=0.01),
            dict(edition="A", page=2, probability={"c": 0.7}, ceiling=0.25),
        ],
        k,
    )
    a = decide(d, q, "A", [1, 0])
    assert a["lead"]["page"] == 1 and a["joint"] is None
    assert a["rival"]["upper"] > a["lead"]["lower"]


def test_no_float_tie_or_skipped_page():
    scale = 2**112
    d = SimpleNamespace(
        labels=10,
        pages=[("A", 1), ("B", 1), ("A", 3)],
        bounds=lambda q: (scale, scale, [1, scale, 2], [1, scale, 2]),
    )
    a = decide(d, {"a": 1}, "A", [1, 99, 1])
    assert a["lead"]["lower"] == a["rival"]["upper"] == 1
    assert a["joint"] == 3 and a["context"] == 1
    with pytest.raises(ValueError):
        decide(d, {}, "A", [1, 1])


def test_all_certificates_are_robust_in_the_rounded_law():
    rng = np.random.default_rng(361)
    yes = no = 0
    for i in range(56):
        # Draw integer compositions so there is a finite, exactly representable law.
        laws = [
            dict(enumerate((r / 128).tolist()))
            for r in rng.multinomial(128, [0.2] * 5, size=3)
        ]
        d = layer([{str(j): v for j, v in r.items()} for r in laws], keep=2)
        q = {
            str(j): float(v) / 128 for j, v in enumerate(rng.multinomial(98, [0.2] * 5))
        }
        for scores in itertools.product([0, 1], repeat=3):
            out = decide(d, q, "A", scores)
            strict = []
            for k, law in enumerate(laws):
                w = sum(Fraction(law[int(n)]) * Fraction(v) for n, v in q.items())
                strict.append((1 + 5 * w) / (1 + sum(x > scores[k] for x in scores)))
            if out["joint"] is not None:
                v = strict[out["joint"] - 1]
                assert max(strict) == v and strict.count(v) == 1
                yes += 1
            else:
                no += 1
    assert yes > 0 and no > 0
