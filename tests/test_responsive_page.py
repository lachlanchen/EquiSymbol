"""Small data-independent checks of the public policy and the reporting rule."""

import numpy as np
import pytest
from equisymbol import responsive_page as live
from research.answer_address import calibrate, grade, check


def test_margin_uses_total_alias_mass():
    vision = live.visual.Distribution(
        0,
        0.25,
        np.array([0.25, 0.75, 0.0, 0.0, 0.0, 0.0]),
        (
            np.array([0.75] + [0.0] * 20),
            np.zeros(0),
            np.zeros(0),
            np.zeros((0, 0)),
            np.zeros((0, 0)),
        ),
    )
    for z in (-1200.0, 0.0, 1200.0):
        outcome = live.decide(vision, [], z, 1, (5.0, -0.2))
        assert outcome.probability == pytest.approx((1 - outcome.empty) * 0.75)
        assert outcome.declined == (z <= 0)
        assert outcome.best.value == 0


def test_own_or_pooled_cutoff():
    inputs = np.array(
        [[0.1, 0, 0, 1, 1], [0.2, 0, 1, 0, 0], [0.5, 1, 1, 0, 1], [-0.1, 0, 0, 1, 0]]
    )
    result = calibrate.cutoff(inputs)
    assert result["cuts"] == [0.2, 0.2]
    assert [r["pooled"] for r in result["bins"]] == [False, True]
    assert result["script_correct"] == 3


def ledger():
    rows = []
    for label in grade.PANELS:
        for j in range(26):
            for mode in (
                ("typed", "pictured", "moved")
                if label == "drop"
                else ("pictured", "moved")
            ):
                number = label == "drop"
                assigned = number or bool(j % 2)
                r = dict(
                    i=j,
                    id=str(j),
                    view=mode,
                    group=j // 2,
                    corpus=label,
                    positive=assigned,
                    kind="one_span" if j % 2 else "number",
                    novel=number and not j % 2,
                    exposed={"page": False, "both": False, "question": False},
                )
                for k in grade.NAMES:
                    yes = mode != "moved" and (j % 5 or k != "page")
                    r[k] = dict(
                        em=int(bool(yes)),
                        status="quote" if assigned else "decline",
                        f1=float(bool(yes)),
                    )
                rows.append(r)
    return rows


def test_gate_recount_and_wrong_decision():
    data = ledger()
    table, decision = grade.assess(data)
    assert decision["optional"] and decision["selected"] == "address"
    assert table["mixed"]["n"] == 13
    assert check.independent(data, table, decision)[0] == 22
    decision["optional"] = False
    with pytest.raises(AssertionError):
        check.independent(data, table, decision)


def test_tie_and_displaced():
    data = ledger()
    for r in data:
        r["page"] = r["address"] = r["old"].copy()
    table, decision = grade.assess(data)
    assert decision["selected"] == "page" and decision["optional"]
    assert table["zh"]["pictured"]["score"]["page"]["all_correct"] == 13
    for r in data:
        r["page"]["em"] = r["address"]["em"] = 1
    _, decision = grade.assess(data)
    assert decision["selected"] == "page" and not decision["optional"]
