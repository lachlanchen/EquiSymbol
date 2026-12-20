"""Synthetic source checks for parallel presentation."""

from fractions import Fraction
import pytest
from research.parallel_reading import cases as s


def test_arithmetic_check():
    assert s.equation("x=(3.75-1.5)*2/3", "1.500") == "(3.75-1.5)*2/3"
    assert s.equation("x=1/3", "0.3333") is None
    assert s.equation("x=1/0", "0") is None
    assert s.equation("x=3", "3") is None
    assert s.equation("x=3**5", "243") is None
    assert s.equation("x=2+1", "2") is None
    assert s.equation("x=abs(2)", "2") is None
    assert s.equation("x=8/3*3", "8") and Fraction(8, 3) * 3 == 8


def test_number_normalization():
    assert s.clean("３本，２.２元？", pattern=True) == s.clean(
        "25 本, 1000元", pattern=True
    )
    assert s.clean("Part Ü.") == s.clean("ＰART ü")
    assert s.clean("3本") != s.clean("2本")


def test_boundaries_and_leak_search():
    assert s.fork([5, 2, 0], [5, 2, 3, 0]) == 2
    with pytest.raises(ValueError):
        s.fork([5, 0], [5, 0])
    data = [
        {"id": "two", "question": "5.2 元?"},
        {"id": "long", "question": "Where in the garden?"},
    ]
    examples = [
        {"question": "地点：where,in the garden!"},
        {"answer": "５．２元", "page": "5.2 元"},
    ]
    assert list(s.hits(data, examples)) == [
        dict(row=0, identities=["long"]),
        dict(row=1, identities=["two"]),
    ]


def test_format_changes_and_unseen_phrasing():
    row = {
        "choices": {"label": ["1", "2", "3"], "text": ["Apple", "Fruit", "Flower"]},
        "answerKey": "2",
        "question": "Which group?",
    }
    q, body, answers = s.choice_eligible(row)
    assert q == "Which group?" and answers == ["2", "2. Fruit"]
    assert body.splitlines()[2] == answers[1]
    for key, pair in s.EVALUATION.items():
        assert not set(pair).intersection(sum(s.INSTRUCTIONS[key], ()))
