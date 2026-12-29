"""No case material. Exercise answer/address separation and failure decisions."""

import copy
import numpy as np
import pytest
from research.page_vision import check, grade as g, write as w
from research.document_eye.grade import evaluate


def sample():
    rows = []
    for j in range(7):
        grades = {}
        for i, kind in enumerate(w.MODES):
            grades[kind] = evaluate(
                "ga" if (j + i) % 2 else "ag", "ag", (i + j) % 3, 2, 2
            )
        cameras = {
            kind: dict(first=int(j % 2 == 1 and i % 2 == 0), five=int(j > 0))
            for i, kind in enumerate(w.CAMERAS)
        }
        rows.append(
            dict(grades=grades, cameras=cameras, details=dict(known=int(j > 0)))
        )
    return rows


def test_bank_choice_order():
    t = np.zeros((2, 22), np.float32)
    t[:, :5] = [4, 3, 2, 0, 1]
    t[:, 5:10] = [0.05, 0.1, 0.15, 0.3, 0.4]
    t[0, 5:10] = [0.25, 0.25, 0.25, 0.2, 0.05]
    assert w.letters(list("HOUR!"), t, [0, 1]) == "!O"
    assert w.letters(list("HOUR!"), t, []) == ""


def test_splits_abbreviated():
    rows = sample()
    trial = g.summary(rows)
    assert trial["answers"]["n"] == 7 and trial["vision"]["n"] == 6
    assert check.verify(trial["answers"], rows, "grades")["drift"] < 1e-12
    assert check.verify(trial["vision"], rows, "cameras")["drift"] < 1e-12
    trial["answers"]["paired"]["predict"]["page"]["lcs"]["low"] += 0.005
    with pytest.raises(AssertionError):
        check.verify(trial["answers"], rows, "grades")


def test_decision_requires_both_primary_sets():
    v = g.summary(sample())
    for comparison in v["answers"]["paired"].values():
        for d in comparison.values():
            for fields in d.values():
                fields["low"] = fields["mean"] = 0.03
    v["vision"]["paired"]["code"]["predict"]["first"]["low"] = -0.005
    summaries = dict(
        screen=copy.deepcopy(v), neighbors=copy.deepcopy(v), last=g.summary(sample())
    )

    def selected():
        return g.decide(summaries, dict(saves=False))["overall"]

    first = selected()
    assert (
        first["transcribe"]
        and first["change_selection"]
        and first["code_quality"]
        and not first["use_code"]
    )
    summaries["neighbors"]["answers"]["paired"]["predict"]["page"]["normalized"][
        "mean"
    ] = -0.011
    second = selected()
    assert (
        second["relocate"]
        and not second["transcribe"]
        and not second["change_selection"]
    )


def test_fixed_coverage_and_change():
    rows = sample()
    for item in rows:
        item["details"]["known"] = 1
        item["cameras"]["mark"]["first"] = 0
        item["cameras"]["predict"]["first"] = 1
    a = g.summary(rows)
    result = a["vision"]["paired"]["predict"]["mark"]["first"]
    assert result == dict(mean=1.0, low=1.0, high=1.0, gain=7, loss=0)
