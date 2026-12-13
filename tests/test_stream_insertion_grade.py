"""Matched references, including a form-confounded intervention."""

import pytest
import numpy as np
from research import grade_stream_insertion as grade


def grid():
    return [dict(family=i, form=(i + j * 7) % 32) for i in range(256) for j in range(2)]


def test_population_and_confounding():
    items = grid()
    x = np.array([r["form"] < 3 for r in items], dtype=int)
    assert grade.delta(x, items, "form", 32)[0] == 0
    assert grade.delta(x, items, "family", 256)[0] > 0
    with pytest.raises(AssertionError):
        grade.delta(x[:-1], items[:-1], "form", 32)


def test_strict_criteria():
    items = grid()
    for r in items:
        r["rows"] = {k: dict(title=k == "intact", main=k == "intact") for k in grade.ARMS}
    primary = dict(primary=dict(contrasts={f: grade.measure(items, f) for f in ("title", "main")}))
    earlier = {
        k: dict(n=100, hits={arm: dict(title=90, span=90, returned=1) for arm in grade.LIVE})
        for k in "listed absent dureader word-zh word-en both_origins direct-en stages_en_0 stages_en_1 stages_en_both name_en ink_en name_zh ink_zh".split()
    }
    earlier["absent"]["hits"]["intact"]["returned"] = 3
    earlier["ink_zh"]["hits"]["intact"]["span"] = 87
    assert grade.decide(primary, earlier)["option"]
    earlier["ink_zh"]["hits"]["intact"]["span"] = 86
    assert not grade.decide(primary, earlier)["option"]
    earlier["ink_zh"]["hits"]["intact"]["span"] = 90
    earlier["absent"]["hits"]["intact"]["returned"] = 4
    assert not grade.decide(primary, earlier)["option"]
    assert grade.decide(primary, earlier)["order"]


def test_exchange_is_conjunction():
    records = [
        dict(cluster=i // 4, rows={arm: dict(span=i != 5) for arm in grade.LIVE}) for i in range(16)
    ]
    x = grade.joint(records, lambda r: r["cluster"], 4, ("span",))
    assert grade.pooled(x, ("span",), grade.LIVE)["hits"]["paired"]["span"] == 3
    with pytest.raises(AssertionError):
        grade.joint(records[:-1], lambda r: r["cluster"], 4, ("span",))
