"""No access to development answers. Recount staged synthetic observations."""

import runpy
import numpy as np
import pytest
from research.turn_memory import grade, check, census


@pytest.mark.parametrize(
    ("answers", "guess"),
    [
        (["a", "an", "the", "?!"], ""),
        (["x", "x", "y"], "x"),
        (["THE big cat", "big"], "Big"),
        (["a cat", "a small cat", "3.2!", "FIFTEEN"], "cat cat"),
        (["two people", "2 people", "two", "do not know"], "3 people"),
        (["why?", "Why", "what?", "the cause"], "What"),
        ([""], ""),
        (["front-and-back", "front and back", "back"], "a and B"),
    ],
)
def test_recount(answers, guess):
    engine = runpy.run_path(str(census.SCORER))["CoQAEvaluator"]
    ref = engine._compute_turn_score(answers, guess)
    assert check.scores(answers, guess) == pytest.approx((ref["em"], ref["f1"]))


def test_question_weighting():
    stories = {k: [j + i * 5 for i in range(100)] for j, k in enumerate(grade.GROUPS)}
    dataset = [dict(index=i, domain=grade.GROUPS[i % 5]) for i in range(500)]
    draws = check.resample(stories)
    weights = grade.resample(dataset)
    for j in (0, 1, 251, 9999):
        assert np.array_equal(np.bincount(draws[j], minlength=500), weights[j])
    a = []
    b = []
    for i in range(500):
        for k in range(2 + i % 7):
            r = dict(index=i, turn=k, display=False, f1=0.0, em=0.0)
            b.append(r)
            ok = float(i % 2 == 0 and k > 0)
            a.append({**r, "f1": ok, "em": ok, "display": ok > 0})
    v = grade.paired(a, b, weights)
    assert v["first"]["f1"]["ci"] == [0.0, 0.0]
    assert v["later"]["f1"]["ci"][0] > 0
    assert v["all"]["f1"]["mean"] < v["later"]["f1"]["mean"]
    assert v["later"]["f1"]["mean"] == pytest.approx(
        sum(r["em"] for r in a) / (len(a) - 500)
    )


def test_decision_is_strict():
    scores = {k: {"all": dict(usable=95, n=100, f1=0.40001)} for k in grade.BOTH}
    pairs = {
        a + "-" + b: {"later": {"f1": {"ci": [0.05, 0.125]}}}
        for a, b in grade.contrasts()
    }
    assert grade.decision(scores, pairs)["choice"] == "motion"
    pairs["motion-motion_neutral"]["later"]["f1"]["ci"][0] = 0
    assert grade.decision(scores, pairs)["choice"] == "words"
    scores["words"]["all"]["f1"] = 0.4
    assert grade.decision(scores, pairs)["choice"] is None
    scores["words"]["all"].update(f1=0.6, usable=94)
    assert grade.decision(scores, pairs)["choice"] is None
