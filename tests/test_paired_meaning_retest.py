"""Whole-article comparisons and joint retention rules."""

from copy import deepcopy

import pytest
from research.paired_meaning import (
    capture as c,
    decision as d,
    reading as r,
    retention as t,
)


def synthetic_documents():
    i = 0
    for key in r.prior.r.NAMES:
        for k in range(9):
            pairs = {}
            for name in (*r.prior.past.LABELS, *r.prior.prior.LABELS, *r.LABELS):
                model, view = name.split("-")
                first = k % 3 != 0
                second = k % 2 == 1
                if model in c.NEW and view != "erased":
                    first = second = True
                if view == "erased":
                    first = second = False

                def reply(act):
                    obj = dict.fromkeys(r.past.FIELDS, 0)
                    obj.update(exact=int(act), f1=0.9 * act, eos=1)
                    return dict(grades=obj)

                pairs[name] = [reply(first), reply(second)]
            yield dict(id=str(i), key=key, scores=pairs)
            i += 1


def test_recover_previous():
    entries = list(synthetic_documents())
    table = r.summarize(entries, 83)
    old = r.prior.summarize(entries, 83)
    assert r.judge(table)["order"]["passes"]
    for label in r.prior.LABELS:
        assert table["macro"][label] == old["macro"][label]
        for key, p in old["collections"].items():
            assert table["collections"][key]["scores"][label] == p["scores"][label]
    assert table["macro"]["order-clean"]["both"] == 1
    assert table["comparisons"]["mean-glyph/practice-glyph"]["interval"] == [0.0, 0.0]
    for s in entries:
        s["scores"]["order-glyph"] = s["scores"]["order-erased"]
    trial = r.judge(r.summarize(entries, 37))
    assert not trial["order"]["passes"] and trial["practice"]["passes"]
    with pytest.raises(ValueError):
        r.summarize(entries + entries[:1], 33)


def test_recover_retention():
    baseline = [(i, i // 2, {"exact": 1}) for i in range(50)]
    tags = [str(i) for i in range(14)]
    cohorts = {a: {k: deepcopy(baseline) for k in tags} for a in t.ARMS}
    parent = {
        k: dict(
            n=50,
            clusters=25,
            sums={a: dict(exact=50) for a in t.OLD},
            criterion="exact",
        )
        for k in tags
    }
    cohorts["practice"]["0"][2][2]["exact"] = 0
    for i in [0, 1]:
        cohorts["order"]["0"][i][2]["exact"] = 0
    tab = t.aggregate(cohorts, parent, tags)
    assert tab["decision"]["practice"]["tied"]["passes"]
    assert tab["decision"]["mean"]["shared"]["passes"]
    assert not tab["decision"]["order"]["shared"]["passes"]
    block = tab["statistics"]["0"]
    assert block["paired"]["order/shared"]["change"] == -2
    assert block["paired"]["order/tied"]["interval"]["units"] == 25
    cohorts["mean"]["0"].reverse()
    with pytest.raises(ValueError):
        t.aggregate(cohorts, parent, tags)


def test_admission():
    old = {b: dict(gain=True, retention=True) for b in t.OLD}
    first = dict(
        arms={a: old for a in c.NEW}, qualified=True, signed_order=False, content=True
    )
    legacy = {k: dict(arms=deepcopy(first["arms"])) for k in d.PREVIOUS}
    # Shared never ran on the smaller previous development cohort.
    for a in c.NEW:
        legacy["fresh"]["arms"][a] = {"tied": dict(retention=True)}
    read = {a: dict(passes=True) for a in c.NEW}
    keep = {a: {b: dict(passes=True) for b in t.OLD} for a in c.NEW}
    doc = d.verdict(first, legacy, read, keep)
    assert doc["content"] and not doc["signed_order"] and not doc["default_changed"]
    assert doc["candidates"]["order"]["passes"]
    keep["order"]["shared"]["passes"] = False
    changed = d.verdict(first, legacy, read, keep)
    assert changed["candidates"]["order"]["misses"] == ["shared_skills"]
    assert changed["candidates"]["mean"]["passes"]
    del legacy["wmt19"]
    with pytest.raises(ValueError):
        d.verdict(first, legacy, read, keep)
