"""Geometry and grading controls with fully synthetic text and marks."""

from itertools import product
import random

import pytest
from rapidfuzz.distance import Levenshtein
from research.slanted_print import audit, grade, verify


def test_scoring_independent():
    vocabulary = ["".join(x) for n in range(5) for x in product("a甲1", repeat=n)]
    for u in vocabulary:
        for v in vocabulary:
            assert audit.edit_distance(u, v) == Levenshtein.distance(u, v)
    rng = random.Random(35)
    for _ in range(15):
        a, b = [
            "".join(rng.choices("🙂.aあ木?", k=rng.randrange(143, 705)))
            for _ in range(2)
        ]
        assert audit.edit_distance(a, b) == Levenshtein.distance(a, b)
    assert grade.normalized_letters(" 0.1O甲A_!") == "01o甲a"


def test_recount_groups_whole_titles():
    groups = ["b", "a", "b", "a", "b", "b", "z", "z"]
    scores = [1, 1, -1, 1, -1, -1, -1, 0]
    draw = grade.interval([dict(group=t) for t in groups], scores)
    assert audit.check_draw(groups, scores, draw)[0] == -1 / 8
    draw["ci"][0] = -3
    with pytest.raises(AssertionError):
        audit.check_draw(groups, scores, draw)


def test_check_negative_shift_and_anchor():
    # -1.5 rounds toward +infinity in JavaScript.
    assert verify.matching([1, 3, 2, 5, 72, 0], [1, 1, 2, 3, 72, 0], 3, 5, -3) == 0
    with pytest.raises(AssertionError):
        verify.matching([1, 3, 2, 5, 72, 0], [1, 2, 2, 4, 72, 0], 3, 5, -3)
    assert verify.matching([0, 0, 1, 1, 0, 1], [0, 0, 1, 1, 0, 1, 1], 3, 5, -3) == 1


def test_opaque_rejection_is_a_miss():
    guess = dict(status="unavailable", stage="page", ms=3)
    assert grade.watch(guess)["abstain"]
    assert audit.linguistic(guess, "zh", ["甲"]) == (0, 0)
    assert grade.ink.judge(None, ["甲"], "zh") == dict(exact=0, f1=0)
    assert audit.linguistic(dict(answer="the Ink"), "en", ["Ink"]) == (1, 1)
