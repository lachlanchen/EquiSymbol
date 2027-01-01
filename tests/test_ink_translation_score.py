"""Synthetic checks for order-specific F2, paired means and anonymous review."""

from itertools import product

import pytest

from research.ink_translation import audit, ballot, grade, study, verify


@pytest.mark.parametrize(
    "x,y",
    [
        ("7.15", ""),
        ("Water", "Water?"),
        ("甲乙丙", "甲乙"),
        ("星期五", "星期六"),
        ("甲 乙，丙", "甲乙,丙"),
    ],
)
def test_different_overlap_projections(x, y):
    t = grade.measures(x, y)
    assert list(t.values()) == pytest.approx(audit.overlap(x, y), abs=1e-15)
    if y == "甲乙":
        assert t["order"] == pytest.approx((10 / 11 + 5 / 6) / 2)


def dummy():
    vals = {"write": "下午六點", "predict": "下午六時", "original": "六時"}
    cases = [
        ("a", "下午六時"),
        ("a", "早上九時"),
        ("b", "六時"),
        ("c", "9:00"),
        ("c", "六點"),
    ]
    for i, (doc, target) in enumerate(cases):
        base = {}
        for m in study.SYSTEMS:
            methods = {}
            for j, v in enumerate(["picture", "typed", "swap_picture", "swap_typed"]):
                y = dict(
                    text=vals[m] if (j + i) % 2 else "9:00",
                    stop="eos" if j else "limit",
                    actions=[3, 4],
                )
                methods[v] = grade.describe(
                    target, target, m, y, "whole" if j == 0 else None
                )
            base[m] = methods
        yield dict(
            document=doc,
            methods=base,
            edits=1,
            length=4,
            digits=bool(grade.runs(target)),
            domain="test",
        )


def test_paired_bootstrap_and_check():
    data = list(dummy())
    result = grade.totals(data)
    assert audit.close(result["contrasts"], audit.compare(data)) < 1e-10
    assert result["score"]["predict"]["picture"]["whole"] == 0
    assert result["score"]["predict"]["picture"]["read"] == len(data)
    screen = grade.totals([])
    for metric in grade.METRICS:
        assert grade.verdict(result, screen, metric) == audit.conditions(
            dict(typeset=result, screen=screen), metric
        )


def test_mask_and_vote():
    cases = {
        (p, k): dict(group=k, prompt="Some source")
        for p, k in product(("screen", "typeset"), ["A", "B", "C"])
    }
    keys = [
        dict(panel=p, order=k, view="picture", writer=0 if k != "B" else None)
        for p, k in cases
    ]
    replies = [
        dict(
            answers={
                m: dict(stop="eos", text=m if m == "original" else "same")
                for m in study.SYSTEMS
            }
        )
    ]
    panel, votes, counts = verify.mask(cases, keys, replies, b"blind")
    assert counts == dict(screen=3) and len(panel) == 5 and len(votes) == 9
    answer = {v["id"]: "P" if v["reply"] else "M" for v in panel}
    assert len(ballot.validate(panel, answer)) == 5
    answer.pop(next(iter(answer)))
    with pytest.raises(AssertionError):
        ballot.validate(panel, answer)
