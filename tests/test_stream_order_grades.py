"""Paired eligibility, control penalties and transfer of literal evidence."""

import numpy as np
import pytest

from research import grade_stream_order as check
from research import audit_stream_order as verify


def cell(arm, view, i, z, j, ok):
    return dict(family=i, task=j, language=z, selection=view, arm=arm, grade={"main": ok})


def test_paired():
    rows = [
        cell(arm, p, i, z, j, arm == "early" or i != 0 or j != 1)
        for arm in check.ARMS
        for p in check.POLICIES
        for i in range(4)
        for z in range(2)
        for j in range(2)
    ]
    info = check.aggregate(rows, "fresh")
    v = info["readers"]["late"]["consult"]["main"]["zh"]
    assert v == dict(each=[4, 3], total=7, complete=3)
    r = info["paired"]["early_minus_late"]["consult"]["en"]
    assert verify.verify_rows([dict(r, cohort="fresh") for r in rows], info) == (96, 24)
    assert r["gains"] == 1 and r["delta"] == 0.25 and r["interval"][0] == 0.0
    with pytest.raises(AssertionError):
        check.aggregate(rows[:-1], "fresh")


def test_margin_is_paired():
    x = np.array([True, False, True, False])
    y = np.array([True, True, False, False])
    assert check.interval(x, y, np.array([[0, 1, 2, 3], [0, 1, 2, 3]])) == dict(
        n=4, gains=1, losses=1, delta=0.0, interval=[0.0, 0.0]
    )


def test_ordinary_request_counts_origin_even_with_definition():
    def value(word):
        return dict(section=1, body=word)

    target = dict(
        head="而",
        index=0,
        origin=value("form"),
        meaning=value("meaning"),
        tone=value("er"),
        prior=False,
        clipped=False,
        pictures=["a"],
        record="p",
    )
    release = (
        [dict(index=i, set="alternate", article=0) for i in range(3)],
        [dict(record="p")],
        None,
        None,
    )
    response = dict(raw="而 er [1]\nmeaning [1]\nform [1]", stop="eos", valid=True, images=["a"])
    index = {(i, p): 0 for i in range(3) for p in check.POLICIES}
    observed = check.fresh_score(
        release, {"late": (["而"] * 3, [(True, "而")] * 3, [response], index, None)}, [target]
    )
    assert len(observed) == 12 and not any(r["grade"]["main"] for r in observed[:8])
    assert observed[8]["grade"]["main"] and observed[8]["grade"]["illustrated"]
    assert observed[11]["grade"]["unconditional"] and not observed[11]["grade"]["main"]
    response["stop"] = "cap"
    updated = check.fresh_score(
        release, {"late": (["而"] * 3, [(True, "而")] * 3, [response], index, None)}, [target]
    )
    assert not any(r["grade"]["main"] for r in updated)


def test_deployment_rule_preserves_the_stronger_picture_reader():
    hand = {
        "order": {
            "counts": {"prior": {"given": {"main": {"both": {k: dict(right=20) for k in ("en", "zh")}}}}}
        }
    }
    q = {
        name: {
            "families": 20,
            "readers": {
                a: {
                    k: {"main": {lang: {"complete": 20} for lang in ("en", "zh", "all")}}
                    for k in check.POLICIES
                }
                for a in check.ARMS
            },
        }
        for name in ("history", "order", "fresh", "dev", "test")
    }
    result = {lang: {"interval": [0.0, 0.5]} for lang in ("en", "zh")}
    q["fresh"]["paired"] = {"early_minus_late": {"consult": result}}
    assert not check.decision(q, hand)["eligible_for_browser"]
    for v in result.values():
        v["interval"] = [0.01, 0.5]
    q["order"]["readers"]["early"]["given"]["main"]["zh"]["complete"] = 19
    assert check.decision(q, hand)["eligible_for_browser"]
    q["order"]["readers"]["early"]["given"]["main"]["zh"]["complete"] = 18
    assert not check.decision(q, hand)["eligible_for_browser"]
