from collections import defaultdict

import pytest

from research.scientific_reading import grade as g, verify as v, seal as z
from research.scientific_reading import study as s


def test_adjudication():
    assert (
        g.agreement("a (Narrow) street", "Narrow Street!")
        == v.score("a (Narrow) street", "Narrow Street!")
        == (1, 1.0)
    )
    assert (
        g.agreement("Blue ocean", "blue") == v.score("Blue ocean", "blue") == (0, 2 / 3)
    )
    match = defaultdict(list, {"noise": [1, 3], "figure": [2], "FLOAT SELECTED": [4]})
    obs = dict(
        answer=dict(
            unanswerable=False,
            yes_no=False,
            evidence=["FLOAT SELECTED", "noise", "Other"],
        )
    )
    row = g.reference(obs, match)
    assert (
        row["target"] == "no"
        and row["sites"] == [1, 3]
        and row["incomplete"]
        and row["figure"]
    )
    assert v.convert(obs["answer"]) == "no"
    assert g.quality([4, 2, 5, 1], {1}) == dict(hit1=0, hit3=0, hit5=1, reciprocal=0.25)


def test_reviewer_must_match():
    def item(text):
        return dict(text=text, error=None, kind="quote", display=None, original=None)

    refs = [
        dict(valid=True, target="blue", sites=[2]),
        dict(valid=True, target="red", sites=[3]),
    ]
    r = g.delivered(item("blue"), 3, refs)
    assert r["exact"] and not r["joint_f1"]
    assert g.delivered(item("blue"), 2, refs)["joint_f1"] == 1.0
    assert not g.delivered(item(None), 2, refs)["f1"]
    assert not g.delivered(None, None, refs)["exact"]


def test_active_regions():
    assert z.independent(
        [3, 4, 2, 2], [0, 1, 2, 2], [True, False, True, True], False
    ) == [dict(field=0, location=0, score=3), dict(field=2, location=2, score=2)]
    assert z.independent([2], [0], [True], True) == []


def test_intervals_keep_paper_together(monkeypatch):
    monkeypatch.setattr(g, "N", 80)
    rows = []
    for i in range(20):
        for j in range(i + 1):
            scores = {}
            for k, key in enumerate(s.READERS):
                base = (i + j + k) % 2
                scores[key] = dict.fromkeys(g.MEASURES, base)
                scores[key]["exchanged"] = dict.fromkeys(g.ROUTING, (i + k) % 2)
            rows.append(dict(serial=i, arms=scores, rotation=0))
    weights = g.draws(20)
    first = g.contrast(rows, weights)
    assert v.recount(rows, 20, first)["discrepancy"] < 1.0e-15
    first["predict-joint"]["f1"]["delta"] += 0.1
    with pytest.raises(AssertionError):
        v.recount(rows, 20, first)


def test_release_requires_both_media():
    scores = {
        m: {"all": {"scores": {k: {"means": {"hit5": 0.5}} for k in s.READERS}}}
        for m in s.MEDIA
    }
    compare = {
        m: {
            a + "-" + b: {k: {"ci": [0.1, 0.2]} for k in g.MEASURES}
            for a, b in g.comparisons()
        }
        for m in s.MEDIA
    }
    doc = dict(verified=True, system=dict(task="english"))
    assert g.decide(scores, compare, doc)["locator"] == "match"
    compare["camera"]["predict-displaced"]["hit5"]["ci"][0] = -0.1
    compare["glyph"]["match-bm25"]["joint_f1"]["ci"][0] = -0.01
    d = g.decide(scores, compare, doc)
    assert d["locator"] == "match" and not d["short_replies"] and not d["predictive"]
    compare["glyph"]["match-bm25"]["joint_f1"]["ci"][0] = -0.02
    assert g.decide(scores, compare, doc)["locator"] == "joint"
