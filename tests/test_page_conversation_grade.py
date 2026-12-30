"""Exercise both the history-benefit and deployment decisions without any task labels."""

import pytest
from research.page_questions import grade
from research.page_questions import study as s


def examples():
    stories = [{"domain": d} for d in grade.data.DOMAINS for _ in range(20)]
    rows = []
    for i, r in enumerate(stories):
        for j in range(4):
            for arm in s.LABELS:
                exact = j == 0 or arm in ("page", "single")
                rows.append(
                    dict(
                        domain=r["domain"],
                        i=i,
                        turn=j,
                        mode=arm,
                        usable=True,
                        f1=float(exact),
                        em=float(exact),
                    )
                )
    return stories, rows


def test_attention_and_completion_are_separate():
    stories, rows = examples()
    a = grade.analyze(stories, rows, dict(intact=100))
    assert a["application"] and not a["benefit"]
    assert a["pairs"]["earlier"]["later"]["f1"]["interval"] == [1.0, 1.0]
    assert a["details"]["earlier"]["positions"][1]["f1"] == 0
    for row in rows:
        if row["mode"] == "single" and row["turn"] > 0:
            row.update(f1=0.5, em=0)
    b = grade.analyze(stories, rows, dict(intact=99))
    assert b["benefit"] and not b["application"]


def test_missing_cell_cannot_be_hidden():
    stories, rows = examples()
    with pytest.raises(AssertionError):
        grade.analyze(stories, rows[:-1], dict(intact=100))
    with pytest.raises(AssertionError):
        grade.analyze(stories, rows[:-1] + rows[:1], dict(intact=100))
