import math
from itertools import product

import pytest
from equisymbol.reading_prior import Prefix, thresholds
from research.reading_prior.check import boundaries
from research.reading_prior.route import follow


def test_crosscheck_all_short_prefixes():
    tags = ["A", "A", "B", "B", "C"]
    labels = {"A": 0, "B": 1, "C": 0}
    for xs in product((-1.0, -0.0, 1.0), repeat=len(tags)):
        got = thresholds(zip(xs, tags, [labels[k] for k in tags]))
        ref = boundaries(list(xs), tags, labels)
        assert (got["balanced"]["threshold"], got["pooled"]["threshold"]) == ref


def test_minimax_is_not_pooled():
    rows = [(-2, "A", 0)] * 3 + [(1, "A", 0)] * 2 + [(0, "B", 1)]
    got = thresholds(rows)
    assert got["balanced"]["total"] == 2 and got["balanced"]["worst"] == [2, 5]
    assert got["pooled"]["total"] == 1
    assert got["balanced"]["threshold"] == -2.0


def test_online():
    p = Prefix().see(3).see(-1)
    assert p.mean == 1 and not p.conversation(1.0)
    assert p.conversation(math.nextafter(1.0, 0.0))
    with pytest.raises(ValueError):
        Prefix().conversation(0)
    with pytest.raises(ValueError):
        p.see(float("inf"))


def test_invalid():
    for r in [
        [],
        [(1, "one", 1)],
        [(math.nan, "A", 0), (1, "B", 1)],
        [(1, "X", 1), (0, "X", 0)],
        [(1, "X", 1), (0, "Y", 0.2)],
    ]:
        with pytest.raises(ValueError):
            thresholds(r)


def test_displaced_is_causal(monkeypatch):
    def cycle(v):
        return {("en", i): ("en", 1 - i) for i in range(2)}

    monkeypatch.setattr("research.reading_prior.route.seal.stars", cycle)
    records = []
    for i, run in enumerate([[2.0, -2.0, 3.0], [-1.0]]):
        for j, x in enumerate(run):
            records.append(
                dict(
                    panel="en",
                    i=i,
                    turn=j,
                    index=j + 1,
                    missing=False,
                    score=x,
                    own=dict(motion=sum(run[: j + 1]) > 0),
                )
            )
    actions = list(follow(records, 0.5, -1))
    assert [a["balanced"]["entered"] for a in actions] == [True, False, True, False]
    assert [a["other"]["motion"] for a in actions] == [False, False, False, True]
