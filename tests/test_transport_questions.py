"""Check information boundaries of cross-variant arithmetic replay."""

from fractions import Fraction

from research.written_numbers import arithmetic as original
from research.written_numbers import transport as t


def example(a, b, label=None, answer=None):
    if label is None:
        label = str(a + b)
    if answer is None:
        answer = f"{a}+{b}={a+b}|{a+b}"
    reply = dict(text=answer, stop="eos")
    query = f"{a} and {b}"
    grade = dict(
        source=original.visible(query, query, label),
        trial=original.grade(reply, "work", label),
    )
    return dict(
        input=tuple(map(Fraction, (a, b))),
        label=label,
        key="k",
        grade=grade,
        reply=reply,
    )


def test_success_and_independence():
    base = [example(4, 9), example(5, 7), example(3, 2)]
    all_valid = t.compare([*base, example(7, 9)])
    assert all(d["counts"]["joint"] == 1 for d in all_valid)
    changed = t.compare([*base, example(7, 9, "81", "9*9=81|81")])
    # Measured replay must stay fixed when both the held answer and the
    # target change. The comparison to those two quantities should change.
    assert changed[-1]["visible"] == all_valid[-1]["visible"]
    assert changed[-1]["counts"]["same_record"] == 0
    assert changed[-1]["counts"]["replay_correct"] == 0
    assert changed[-1]["counts"]["answer"] == 1
    assert changed[0]["status"] == "structure"


def test_same_answer_differs_from_same_procedure():
    q = [example(4, 9), example(5, 7), example(3, 2), example(7, 9, answer="9+7=16|16")]
    result = t.compare(q)[-1]["counts"]
    assert result["same_final"] == result["replay_correct"] == 1
    assert result["same_record"] == result["joint"] == 0


def test_number_only_and_unreadable():
    q = [example(4, 9), example(5, 7), example(3, 2), example(7, 9, answer="16")]
    result = t.compare(q)
    assert (
        result[-1]["counts"]["replay_correct"] == 1
        and result[-1]["counts"]["answer"] == 0
    )
    assert all(v["status"] == "inconsistent" for v in result[:-1])
    q[0]["input"] = None
    assert all(v["status"] == "missing" for v in t.compare(q))
