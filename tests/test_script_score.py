"""Whole-article resampling and paired responses on unequal-sized groups."""

import numpy as np
from research.script_twins import grade, audit


def test_weighted_pages_and_refusals():
    trials = []
    ledger = []
    for j in range(4):
        article = str(min(j, 2))
        for i in (0, 1):
            values = {}
            optical = {}
            raw = {"group": article}
            for mode in (*grade.emit.FRESH, "exchange"):
                good = int(mode == "joint" or mode == "optics" and i == 0)
                wrong = j if mode == "original" else int(mode != "joint")
                values[mode] = dict(
                    exact=good,
                    f1=good,
                    count=good,
                    unavailable=1 - good,
                    literal=0,
                    answer_ms=None,
                )
                measure = grade.distance(
                    dict(text="x" * (10 + j - wrong)), "x" * (10 + j)
                )
                optical[mode] = dict(page=measure, question=measure)
                raw[mode] = (good, good)
            raw["change"] = (j, 0, 10 + j) if i == 0 else (0, 0, 0)
            ledger.append(raw)
            trials.append(
                dict(
                    era="tc",
                    side=i,
                    pid=str(j),
                    group=article,
                    arms=values,
                    errors=optical,
                    added_page=2,
                    added_question=0,
                    added_answer=True,
                )
            )
    result = grade.report("tc", trials)
    check = audit.sample(result, ledger)
    assert result["articles"] == 3 and result["questions"] == 8
    assert np.isclose(result["cer_before_minus_after"]["page"]["cer"]["mean"], 6 / 46)
    assert result["arms"]["optics"]["exact"] == 4
    assert (
        result["arms"]["optics"]["both"] == 0
        and result["arms"]["original"]["unavailable"] == 8
    )
    assert check["paired"]["joint_minus_original"] == [1, 1] and check["n"] == 8
    assert not grade.decision(dict.fromkeys(grade.emit.LANGS, result))["optional"]
