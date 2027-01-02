import numpy as np
import pytest
from research.unified_ink import grade, check


def test_two_questions_and_location():
    rows = {
        ("rows", 0, face, q): dict(
            status="answer",
            delivered=1,
            exact=int(q or face == "a"),
            placed=int(q == 1),
            f1=0.5,
        )
        for face in ("a", "b")
        for q in range(2)
    }
    score = check.verify_counts(rows)
    assert score["both"] == 1 and score["both_located"] == 0 and score["second"] == 2
    assert score["located"] == 2
    rows.pop(("rows", 0, "b", 0))
    with pytest.raises(AssertionError):
        check.verify_counts(rows)


def test_all_methods_and_intervals():
    rec = []
    data = {}
    for mode in sorted(check.NAMES):
        faces = [""] if mode in check.TYPED else ["a", "b"]
        for i in range(128):
            for face in faces:
                for q in range(2):
                    k = (i + q * 13 + len(mode) + int(face == "a")) % 27
                    hit = k < 10
                    if mode == "previous":
                        hit = i * 4 + q + 2 * int(face == "a") < 104
                    if mode == "previous_text":
                        hit = i * 2 + q < 109
                    x = dict(
                        exact=int(hit),
                        placed=int(mode in check.PLACED and hit),
                        status="answer" if k < 25 or hit else "declined",
                        delivered=int(k < 25 or hit),
                        f1=1 if hit else 0 if k >= 25 else k / 29,
                    )
                    data[mode, i, face, q] = x
                    rec.append(dict(i=i, ask=q, face=face, mode=mode, **x))
    m, p, d = grade.table(rec)
    score = dict(method=m, paired=p, decision=d)
    n, error = check.review(data, score)
    assert n == 20 and error < 1e-12
    p["rows_vs_typed"]["f1"]["low"] += 0.01
    with pytest.raises(AssertionError):
        check.review(data, score)


def test_fractional_document_delta():
    d = np.arange(128 * 4).reshape(128, 4) / 19
    estimates = check.compare(d, check.multiplicities(128))
    assert np.isclose(d.mean(), estimates["point"])
    assert estimates["low"] < d.mean() < estimates["high"]
