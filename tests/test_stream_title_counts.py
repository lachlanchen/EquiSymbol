from copy import deepcopy
import pytest

from research import grade_stream_titles as grade
from research import check_stream_title_answers as verify


def cases(effect):
    records = []
    for a in grade.ARMS:
        for c in grade.SETS:
            for i in range(6):
                for z in (0,) if c in ("dev", "test") else (0, 1):
                    for t in (2,) if c == "plain" else (0, 1):
                        right = (i < 2 or (a == "early" and effect and i < 5)) and (
                            (t + z + 1) % 2 or i != 1
                        )
                        records.append(
                            dict(
                                arm=a,
                                cohort=c,
                                language=z,
                                task=t,
                                family=i,
                                selection="consult",
                                grade=dict(main=bool(right), entry=True),
                                reply=len(records),
                            )
                        )
    return records


def test_independent_recount():
    first = cases(False)
    second = cases(True)
    baseline = dict(
        decision=dict(
            retention={
                a: dict(
                    checks={
                        f: True
                        for z in ("en", "zh")
                        for f in ("order_" + z, "history_" + z + "_moved", "fresh_" + z + "_moved")
                    }
                )
                for a in ("early", "late")
            }
        )
    )
    metrics = grade.analyse(second, first)
    decision = grade.decision(metrics, baseline)
    assert decision["eligible_for_browser"] and not decision["replacement_tests"]
    now, old = verify.tables(second, first[::-1])
    report = verify.compare(now, old, metrics)
    assert report["paired"] == 60
    verify.admissible(metrics, decision, baseline)
    data = deepcopy(metrics)
    data["history"]["late"]["outcomes"]["zh"]["main"]["whole"] += 1
    with pytest.raises(AssertionError):
        verify.compare(now, old, data)
    with pytest.raises(AssertionError):
        verify.tables(second, first[:-1])
    with pytest.raises(AssertionError):
        verify.admissible(metrics, dict(decision, eligible_for_browser=False), baseline)
