from copy import deepcopy

import pytest
from research.interval_fibres import result as r, recount as check


def response(i, slot, good):
    return dict(
        slot=slot,
        exact=good,
        both_criteria=good,
        failed=None,
        sites=[i, i + 1],
        spelling=True,
        timing=[
            dict(
                ns=100 * i + slot + j + 2,
                physical=i + 1,
                identical=True,
                sweep=j,
                exact=good,
                spelling=True,
                both_criteria=good,
            )
            for j in range(3)
        ],
    )


def panel():
    def fields(i):
        d = {}
        for v in r.VIEWS:
            for m in r.SYSTEMS:
                w = m + "-" + v
                # Crossed example: first reader gets exactly one on
                # every document. Second gets both or neither.
                d[w] = [
                    response(i + 1, j, (j == 1) if m == "conserve" else (i % 2 == 0))
                    for j in range(2)
                ]
                d[w + "-erased"] = [response(i + 1, j, False) for j in range(2)]
            d["qwen-" + v] = [response(i + 2, j, j == 1) for j in range(2)]
        return d

    return [dict(key=k, scores=fields(i)) for k in r.NAMES for i in range(16)]


def test_compare():
    items = panel()
    score = r.evaluate(items, 100)
    timing = r.speed(items, 100)
    for view, d in score["primary"].items():
        assert d["conserve-flat:exact"][0] == 0
        assert d["conserve-flat:exact_pair"][0] == -0.5
        assert d["conserve-question"] == [0.5] * 3
        assert d["flat-qwen"] == [0.5] * 3
        assert timing["ratio"][view]["conserve-vs-deep"] == [1.0] * 3
    assert check.replicate(items, score)[-1] < 1.0e-9
    assert check.timing(items, timing, 100) < 1.0e-10
    assert check.verify_gate(score, timing) == r.decision(score, timing)
    assert not r.decision(score, timing)["recommend"]
    other = deepcopy(items)
    other[0]["scores"]["flat-" + r.VIEWS[0]][0]["exact"] = False
    with pytest.raises(AssertionError):
        check.replicate(other, score)


def test_gate():
    a = panel()
    score = r.evaluate(a, 10)
    timing = r.speed(a, 10)
    for view, d in score["primary"].items():
        for k in (
            "deep:exact",
            "deep:exact_pair",
            "bound:exact",
            "bound:exact_pair",
            "bound:spelling",
            "flat:exact",
        ):
            d["conserve-" + k] = [0.2, 0.1, 0.3]
        timing["ratio"][view]["conserve-vs-qwen"] = [200, 100.01, 220]
        for k in r.MAIN:
            z = score["strata"][k]["comparisons"][view]
            z["conserve-deep:exact"] = [0.02, -0.029999, 0.1]
    assert r.decision(score, timing)["hundred"]
    assert r.decision(score, timing) == check.verify_gate(score, timing)
    score["strata"][r.MAIN[0]]["comparisons"][view]["conserve-deep:exact"][1] = -0.03
    assert not r.decision(score, timing)["recommend"]
    assert r.decision(score, timing) == check.verify_gate(score, timing)
