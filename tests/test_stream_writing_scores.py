"""Exercise answer scoring without a benchmark, checkpoint or key."""

import pytest
from research import score_stream_written_answers as exams, read_stream_written_answers as reader


def test_visible_stop():
    empty = reader.inspect(None, None, None)
    p = dict(task="translate", language="en", answers=["two fish"], id="z")
    a = dict(uid="z", answer=empty)
    zero = exams.grades(p, exams.converted(a), "a stone")
    assert zero["ended_chrf"] == zero["chrf"] == 0
    empty.update(raw=" two fish ", visible="two \ufffcish", stop="limit", valid=True)
    cap = exams.grades(p, exams.converted(a), "a stone")
    assert cap["chrf"] == 1 and cap["cap"] and cap["ended_chrf"] == 0
    empty["stop"] = "eos"
    assert exams.grades(p, exams.converted(a), "a stone")["ended_chrf"] == 1
    assert exams.grades(p, exams.converted(a, threshold=True), "a stone")["ended_chrf"] < 1
    empty.update(controls=[7], valid=False)
    controlled = exams.grades(p, exams.converted(a), "a stone")
    assert controlled["control"] and not controlled["exact"]


def test_pairing_and_interval():
    p = dict(task="mlqa", language="en", answers=["sea bird"], source="the sea bird")
    grades = {}
    for who, reply in [("prior", "bird"), ("writer", "The sea bird")]:
        grades[who] = exams.grades(
            dict(p, id="k"), dict(text=reply, valid=True, stop="eos", id="k", lost=0), None
        )
    rows = [dict(unit=u, side=s, grades=grades, task="mlqa") for u in range(2) for s in (0, 1)]
    result = exams.segment(rows, "mlqa", dict(exact=0, f1=2 / 3, both=0))
    assert result["paired"]["new_minus_prior"]["both"]["interval"] == [1, 1]
    assert result["scores"]["writer"]["both"] == 2
    with pytest.raises(ArithmeticError):
        exams.segment(rows, "mlqa", dict(exact=2))
    with pytest.raises(ValueError):
        exams.aggregate(rows[:-1], "writer")
    with pytest.raises(ValueError):
        exams.aggregate(rows + rows[:1], "writer")
    with pytest.raises(ValueError):
        exams.interval(["a", "b"], [1, float("nan")])
    assert exams.interval([1, 1, 2], [0, 0, 1])["delta"] == pytest.approx(1 / 3)
    assert exams.interval([1, 1, 1], [1, 0, 0])["interval"] == [1 / 3, 1 / 3]
