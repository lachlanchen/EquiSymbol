import pytest
from research import compare_stream_replies as study


def test_explicit_suites_and_missing():
    for k, rule in study.PLANS.items():
        assert study.sha(study.public(k) / "design.md") == rule
        with pytest.raises(ValueError):
            study.authenticated(k, {})
    for name, (module, pin) in study.OLD.items():
        assert study.sha(module.RESULT) == pin
    with pytest.raises(ValueError):
        study.by_uid([{"full": {"uid": "a"}}] * 2)
    with pytest.raises(ValueError):
        study.comparisons("feedback", ["full", "distance", "last"])


def test_cap_and_literal_counterexample():
    x = {"id": 4, "answers": ["semantic word"], "language": "en", "task": "translate"}

    def grade(end):
        reply = {"uid": 4, "answer": dict(controls=[], valid=True, stop=end, raw=x["answers"][0])}
        return study.exam.grades(x, study.exam.converted(reply), "opposite")

    a, b = grade("eos"), grade("limit")
    assert a["chrf"] == b["chrf"] and b["ended_chrf"] == 0 and a["ended_chrf"] == a["chrf"] > 0
    rows = [
        dict(
            unit=1,
            task="translate",
            grades={"full": b, "distance": a, "distance/unique": a, "address": b, "address/unique": b},
        )
    ]
    z = study.summarize("feedback", rows)
    assert z["changes"]["distance-full"]["ended_chrf"]["interval"] == [a["chrf"]] * 2


def test_directional_counts_whole_request():
    good = dict(main=1)
    bad = dict(main=0)
    four = {
        i: {
            key: dict(
                unit=i // 2,
                grades={
                    "full": bad,
                    "uniform": bad,
                    "first": bad,
                    "last": bad if i == 0 and key == "c" else good,
                },
            )
            for key in ("a", "b", "c")
        }
        for i in range(4)
    }
    scored = study.across("direction", four, "main", unit="unit")
    assert scored["counts"]["last"] == 3 and scored["units"] == 2
    gain = scored["changes"]["last-first"]
    assert gain["delta"] == 0.75 and gain["interval"] == [0.5, 1.0]
    del four[0]["b"]
    with pytest.raises(ValueError):
        study.across("direction", four, "main", unit="unit")


def test_blinded_separate_questions():
    grades = {k: dict(exact=1) for k in ("full", "tied", "tied/teacher", "separate", "separate/teacher")}
    rows = []
    for arm in ("intact", "exchanged"):
        for side in (0, 1):
            answers = {
                k: dict(exact=0 if arm == "exchanged" or side == 1 and k == "separate" else 1)
                for k in grades
            }
            rows.append(dict(unit="doc", task="fields", tag="zh/" + arm, side=side, grades=answers))
    section = study.summarize("reciprocal", rows[:2])
    assert section["scores"]["separate"]["exact"] == 1 and section["scores"]["separate"]["both"] == 0
    assert section["changes"]["tied-separate"]["both"]["interval"] == [1.0, 1.0]
    with pytest.raises(ValueError):
        study.summarize("reciprocal", rows[0:1])
