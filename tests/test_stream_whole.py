"""Verify multiplicity, direction, abstention and calibrated decisions."""

from research.grade_stream_whole import match, release
from research.stream_whole_questions import requests, targets
from research.stream_pointer_questions import questions
import pytest


def test_match_repeats_in_place():
    window = [[1, 0], [0, 1], [0.95, 0]]
    assert match((1, 0, 1), [1, 0, 1], True, window)["exact"]
    assert match((), [], True, window)["exact"]
    assert not match((), [], False, window)["exact"]
    assert not match((0, 0), [0, 2], True, window)["exact"]
    assert not match((1, 0, 1), [1, 1, 0], True, window)["exact"]
    assert match((1, 0, 1), [1, 1, 0], True, window)["unordered"]


def test_design():
    examples = [q for i in range(64) for q in requests(i)]
    assert len(examples) == 1536
    a = {q["question"] for q in examples}
    b = {q["question"] for i in range(64) for q in questions(i)}
    assert len(a) == 112 and len(b) == 90 and not a & b
    assert targets(dict(labels=["A", "A", "B", "C"]), ["Q", "A", "C"]) == (1, 1, 2)
    with pytest.raises(ValueError):
        release("")
