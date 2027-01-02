"""Counterexamples for full-value accuracy and evidence."""

from research.reading_tables import recount


def test_phone_location():
    actual = dict(
        screen="abc", field="office", response="2345 — 678", bounds=[6, 1, 200, 18]
    )
    typed = "2345678"
    cuts = [[10 + i * 6, 1, 15 + i * 6, 10] for i in range(7)]
    rec = dict(
        screen="abc",
        id="key",
        text=dict(answer=typed, input=typed),
        trace=dict(picture=dict(cuts=cuts), status="complete", bounds=[0, len(typed)]),
    )
    first = recount.derive("key", actual, rec)
    assert first["correct"] and first["located"] and not first["strict"]
    cuts[-1][0], cuts[-1][2] = 208, 215
    second = recount.derive("key", actual, rec)
    assert second["correct"] and not second["located"]
    rec["text"]["answer"] = typed[:-1]
    assert not recount.derive("key", actual, rec)["correct"]


def test_district_weighting():
    rows = [
        (index, value)
        for index in range(15)
        for value in ([1, 1] if index < 10 else [-1])
    ]
    a = recount.intervals(rows)
    assert a["gains"] == 20 and a["losses"] == 5 and a["delta"] == 0.6
    assert a == recount.intervals(list(reversed(rows)))
    assert 0 < a["interval"][0] < 0.6 < a["interval"][1] <= 1
