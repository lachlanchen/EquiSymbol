"""No benchmark rows or models are needed to test the enrolment rules."""

from collections import Counter
from types import SimpleNamespace
from research.authentic_questions import enroll
from research.authentic_questions.fit import PEAK
from research.answer_runs import lessons
import pytest


def test_rank_and_guard():
    data = [dict(group="one", p="x" * 48, q="why not here")]
    holdout = enroll.screen(data)

    def blocked(g="two", p="elsewhere", q="a word"):
        return holdout.reason(dict(group=g, p=p, q=q))

    assert blocked(g="one") == "title"
    assert blocked(q="WHY not here?") == "field"
    assert blocked(p="b" + "x" * 47 + "a") == "passage47"
    assert blocked(p="b" + "x" * 46 + "a") is None
    assert enroll.rank("old", "one") != enroll.rank("later", "one")
    assert PEAK == 0.00002


def test_official_answers_and_rehearsal(monkeypatch):
    samples = []

    def add(page, answers):
        v = dict(
            question="why", answers=[dict(text=a, answer_start=-1) for a in answers]
        )
        samples.append(((0, len(samples), 0), "", page, v))

    add("once more", ["foreign", "once"])
    add("once more", ["once"])
    add("yearly", "y")
    add("always", ["always"])
    add("where", ["never"])
    add("voice", ["voice"])
    monkeypatch.setattr(enroll, "robust", lambda split: samples)
    guard = lessons.Exclude(set(), {"always"})
    bank = SimpleNamespace(destination=set("oncey"))
    selected, total = enroll.positives(bank, guard, [dict(p="yearly", q="why")])
    assert len(selected) == 1 and selected[0]["answer"] == "once"
    assert (
        total["duplicate"] == 2
        and total["unwritable"] == 2
        and total["unusable_answer"] == 1
    )
    assert total["raw"] == 6


def test_release_split_boundary():
    with pytest.raises(ValueError):
        list(enroll.robust("test"))
    totals = Counter()
    assert not enroll.ep.surface(
        dict(is_impossible=True, question=""), "a", "1", "g", "zh", "robust", totals
    )
    assert totals["empty_or_equal"] == 1
