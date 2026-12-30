import numpy as np
import pytest
from rapidfuzz.distance import Levenshtein
from research.paired_type import verify as v, grade as g, emit as e


def test_independent_character_scores():
    rng = np.random.default_rng(32)
    for n in range(128):

        def word(k):
            return "".join(rng.choice(list("午晚夜 AZ'字\ufffc"), k))

        a, b = word(n), word(116)
        assert v.distance(a, b) == v.distance(b, a) == Levenshtein.distance(a, b)
        for lang in ("en", "zh"):
            if not a.strip():
                continue
            trials = [a, "I hear them.", "去午 后"]
            assert v.compare(b, trials, lang == "zh") == g.evaluate(b, trials, lang)
    assert g.evaluate("山上\n有 山", ["山上有山"], "zh") == (True, 1.0)
    assert g.evaluate("on the boat", ["on the boat."], "en") == (False, 2 / 3)
    assert g.evaluate("山山", ["山水"], "zh") == (False, 0.5)
    assert g.evaluate(None, ["a"], "en") == (False, 0)
    with pytest.raises(ValueError):
        g.keys("x", "unk")


def test_no_language_fallbacks_or_form_partiality():
    names = ["en-news", "zh-reviews", "en-news", "zh-reviews"]
    assert e.data.donate(names) == [2, 3, 0, 1]
    assert e.clean(" They \t \n去！") == " They    去！"


def test_delivery_and_margins():
    scores = {}
    aggregate = {}
    params = {"pair": dict(camera=7), "table": dict(camera=10)}
    times = {k: dict(median=n, failed=0) for n, k in enumerate(("pair", "table"), 1)}
    for name in ("all", "zh", "en"):
        aggregate[name] = {
            arm: {"all": dict(completed=512, answers=512)} for arm in ("pair", "table")
        }
        scores[name] = {"pair-table": {"exact": [0.0, -0.028, 0.01]}}
        for arm in params:
            scores[name][arm + "-region"] = dict(
                exact=[0.01, -0.01, 0.03], error=[-0.8, -0.99, -0.40]
            )
            scores[name][arm + "-" + arm + "_other"] = dict(exact=[0.5, 0.2, 0.6])

    def selected():
        x = g.decide(scores, aggregate, params, times)
        assert (
            v.decision(
                dict(contrasts=scores, summary=aggregate, parameters=params, decision=x)
            )["selected"]
            == x["selected"]
        )
        return x["selected"]

    assert selected() == "pair"
    scores["en"]["pair-table"]["exact"][1] = -0.03
    assert selected() == "table"
    aggregate["en"]["table"]["all"]["completed"] = 486
    assert selected() is None
    aggregate["en"]["table"]["all"]["completed"] = 487
    assert selected() == "table"
    scores["zh"]["table-region"]["error"][2] = 0.0
    assert selected() is None
    scores["zh"]["table-region"]["exact"][1] = 0.01
    assert selected() == "table"
    scores["en"]["table-table_other"]["exact"][1] = 0.0
    assert selected() is None
