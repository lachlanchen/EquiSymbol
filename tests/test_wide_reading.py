"""Reference-free tests of the new whole-document comparison."""

import pytest
from research.wide_reading import (
    emit,
    grade as g,
    verify as v,
    join,
    reserve,
    render,
    seal,
)


def example(a):
    return dict(
        exact=a == 1,
        f1=a,
        delivered=True,
        quoted=True,
        bank=False,
        unknown=False,
        probability=0.4,
        found=True,
        on_selected=True,
        on_winner=True,
        rank=1,
        at=0,
        windows=2,
        category="exact" if a == 1 else "different_interval",
    )


def group(i):
    answers = {
        k: example(float(k in ("uniform", "sweep") or i % 3 == 0)) for k in g.ACTIONS
    }
    row = dict(
        answers=answers,
        available=True,
        whole=True,
        crosses=False,
        on_original=[0],
        evidence=[0],
    )
    return dict(rows=[row], clean=i % 7 != 1)


def test_transfer():
    parts = {k: [group(i) for i in range(200)] for k in ["en", "zh"]}
    doc = g.report({"pair": parts}, {"pair": {}})["pair"]
    assert doc["decision"]["eligible"]
    assert v.test_tables(parts, doc)["en"]["uniform"] == 200
    assert v.approval(doc, {})
    assert v.delta < 1.0e-9
    doc["paired"]["zh"]["uniform-exchange"]["f1"]["low"] = 0.0
    with pytest.raises(AssertionError):
        v.approval(doc, {})
    assert not g.decision(doc["summary"], doc["paired"], {})["eligible"]


def test_both_sources_preserved():
    q = dict(position=2, id="k", key="abc", text="question")
    for reverse, modes in [(False, set(emit.MODES)), (True, {"uniform", "sweep"})]:
        d = emit.response(None, q, reverse, None, None)
        assert set(d["answers"]) == modes
        for m in modes:
            out = g.score(d, [], dict(terms=[("a",)], pages=[]), m, "en")
            assert not out["delivered"] and out["f1"] == 0


def test_joins_require_both_hashes():
    for sig in ([], ["a"], ["a", "b", "c"]):
        with pytest.raises(ValueError):
            join.main("noop", *sig)
    assert reserve.name("en") == "data/hotpotqa.jsonl"
    assert reserve.name("zh") == "data/dureader.jsonl"
    assert emit.printout is render and seal.e is emit
    assert set(v.POLICIES) == set(g.ACTIONS)
    assert {f"{a}-{b}" for a, b in g.DIFF} == set(v.PAIRS)
