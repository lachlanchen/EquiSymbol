import pytest
from research.paired_refusal import survey, stories
from collections import Counter


def plot(q, offered):
    return dict(
        qa=[
            dict(
                question=q,
                no_answer=not offered,
                answers=["Sydney"] if offered else [],
                id="0",
            )
        ]
    )


def test_cross_annotation():
    raw = plot("How?", True)
    other = plot("How?", False)
    assert len(list(survey.entries(other, raw, "id", Counter()))) == 1
    assert not list(survey.entries(raw, raw, "id", Counter()))
    other["qa"][0]["answers"].append("unspecified")
    assert not list(survey.entries(raw, other, "id", Counter()))
    other["qa"] += other["qa"][:]
    assert not list(survey.entries(raw, other, "id", Counter()))


def test_credit_requires_actual_decline():
    p = dict(first=dict(answers=["The bear."]), second=dict(answers=[]))

    def record(text=None):
        ans = None if text is None else dict(stop="complete", output=dict(text=text))
        return dict(
            parts=dict(page=dict(gate=dict(declined=ans is None), response=ans))
        )

    good, empty, fail = record("BEAR"), record(), dict(error="typeface")
    assert stories.pair([good, empty], p, "page")["both"] == 1
    assert stories.pair([good, fail], p, "page")["both"] == 0
    assert stories.pair([good, record("unknown")], p, "page")["refusal"] == 0
    assert stories.pair([fail, fail], p, "page")["failed_views"] == 2
    assert stories.pair([empty, empty], p, "page")["declined_both"] == 1


@pytest.mark.parametrize("n", [23, 24])
def test_cohort_rule(n):
    perfect = {c: int(c in stories.COLUMNS[:3]) for c in stories.COLUMNS}
    prior = dict(perfect, both=0, refusal=0)
    rows = [
        dict(movie=i, mode="typed", supported="first", page=prior, paired=perfect)
        for i in range(n)
    ]
    d = stories.report(rows + [rows[-1]], trials=25)
    assert d["typed_second"]["questions"] == 0
    assert d["typed_all"]["films"] == n and d["typed_all"]["questions"] == n + 1
    if n < 24:
        assert d["typed_first"]["estimates"] is None
    else:
        assert d["typed_first"]["estimates"]["both"]["change"] == [1.0, 1.0, 1.0]
