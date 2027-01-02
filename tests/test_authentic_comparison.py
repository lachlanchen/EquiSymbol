"""Numerical controls for paired, clustered measurements and refusal behavior."""

from types import SimpleNamespace as Box
import pytest
from research.authentic_questions import emit, grade, audit


def measurements(j=0):
    rows = []
    sequence = []
    labels = []
    for i in range(240):
        pos = i % 2 == 0
        group = i // 2 if i % 7 else 120 + i
        a = int(i % 3 == 0)
        b = int(i % 9 not in (1, 3))
        if j:
            b = 0
        r = dict(group=group, positive=pos, same=a == b, extended=i % 11 == 0, stats={})
        pair = []
        for k, ok in zip(grade.ARMS, (a, b), strict=True):
            f = float(pos and ok)
            decline = int(not pos and ok)
            show = 1 - decline
            r["stats"][k] = dict(
                show=show, unavailable=0, exact=int(f), f1=f, decline=decline, ok=ok
            )
            pair.append((show, decline, f, ok))
        sequence.append((group, pos, pair, r["same"], r["extended"]))
        labels.append(pos)
        rows.append(r)
    return rows, sequence


@pytest.mark.parametrize("positive_only", [True, False])
def test_per_group_bootstrap(positive_only):
    data, sequence = measurements()
    if positive_only:
        data, sequence = data[::2], sequence[::2]
    stats = grade.values(data)
    result = audit.confirm(sequence, stats)
    assert stats["comparisons"]["positive"]["low"] > 0
    assert result["intervals"] == (1 if positive_only else 3)
    stats["comparisons"]["positive"]["low"] += 0.0001
    with pytest.raises(AssertionError):
        audit.confirm(sequence, stats)


def test_regression_veto():
    rows = measurements()[0]
    a = grade.values(rows)
    bad = grade.values(measurements(1)[0])
    measures = dict(second=a, support_external=a, other=bad, museum_wrong=a)
    saved = grade.decide(measures)
    assert saved["passed"] and not saved["eligible"]
    assert "other_negative" in audit.verify_decision(measures, saved)
    measures.update(museum_wrong=bad)
    with pytest.raises(AssertionError):
        audit.verify_decision(measures, saved)


def test_retain_original_batch_and_ownership():
    def one(j, change=False, missing=False):
        empty = dict(index=j, page="b", question="a")

        def side():
            return empty, None if missing else Box(within=True, line=[5]), b""

        return side(), side(), change

    cases = [one(0), one(1, True), one(2, missing=True)]
    assert list(emit.masked(cases)) == [(False, [0, 1]), (True, [0, 1])]
    assert [v["missing"] for v in emit.decisions({"repeated": cases})] == [
        None,
        None,
        "input",
    ]
    assert emit.arms_for("second") == ("parent", "candidate")
    assert emit.arms_for("repeated") == ("candidate",)
