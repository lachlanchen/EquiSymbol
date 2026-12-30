from research.writing_hands import sheets, grade, study as s
from research.writing_hands.check import compare


def test_pages():
    subset = "文字各有形。The reading is on the page. " * 5
    first = sheets.paint(subset, "kai")
    second = sheets.paint(subset, "long")
    assert first[1]["height"] > 90 and first[1]["missing"] == 0
    assert first == sheets.paint(subset, "kai") and first[0] != second[0]


def test_empty_answer():
    assert compare({"stop": "unavailable"}, "zh", ["字"]) == (False, 0, 0, 0)
    assert compare(
        {"stop": "complete", "answer": {"text": "无 字"}}, "zh", ["无字"]
    ) == (True, 1.0, 1, 1)


def test_safety():
    scores = {
        k: {arm: {"all": {"means": {"delivery": 1.0}}} for arm in s.ALL}
        for k in grade.GROUPS
    }
    good = {"exact": [0.12, 0.05, 0.22], "edit_reduction": [0.2, 0.1, 0.25]}

    def head():
        return {a + "-" + b: good for a in s.ALL for b in (*s.ALL, a + "_other")}

    delta = {k: head() for k in grade.GROUPS}
    assert grade.decide(scores, delta)["candidate"] == "predict"
    delta["other"]["predict-hands"] = dict(good, exact=[0.0, -0.02, 0.03])
    assert grade.decide(scores, delta)["candidate"] == "hands"
    delta["en"]["hands-original"] = dict(good, exact=[-0.05, -0.1, 0.02])
    assert grade.decide(scores, delta)["candidate"] == "predict"
    scores["other"]["predict"]["all"]["means"]["delivery"] = 0.94
    assert grade.decide(scores, delta)["candidate"] is None
