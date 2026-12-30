from research.conditional_reading import grade


def test_pictured_conversation_and_clean_coqa_have_the_same_origin(monkeypatch):
    monkeypatch.setattr(grade.old, "summary", lambda data: len(data))
    cases = [{"route": k} for k in ("motion", "joint", "motion", None)]
    assert [
        grade.routing(k, cases)["correct"] for k in ["archive", "coqa", "en", "zh"]
    ] == [2, 2, 1, 1]
