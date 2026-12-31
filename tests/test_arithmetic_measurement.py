import numpy as np
from research.paragraph_arithmetic import grade, check


def test_absent_rejects_cues_and_ambiguous_answers():
    q = {"answer": {"number": "120"}, "question": "What was the sum?"}
    p = {"passage": "On the first day, 50. The next day, 70."}
    assert grade.classify(q, p, [("120",)])
    assert not grade.classify(q, p, [("120",), ("50",)])
    assert not grade.classify({**q, "question": "120?"}, p, [("120",)])
    assert not grade.classify(q, {"passage": "A total of 120. 50 and 70."}, [("120",)])
    assert not grade.classify(q, {"passage": "The number 1."}, [("120",)])
    assert not grade.classify(
        {"answer": {"number": "5"}, "question": ""}, {"passage": "4 9"}, [("5",)]
    )


def test_article_weighting_matches_histogram():
    ledger = [
        dict(key=j, a=dict(em=i % 2, f1=i % 2), b=dict(em=i % 3 == 1, f1=0.3 * i / 5))
        for i, j in enumerate("aaabc")
    ]
    a = grade.paired(ledger, [("a", "b")])["a-b"]
    assert a["groups"] == 3
    assert np.allclose(check.interval(ledger, "a", "b"), np.array([a["em"], a["f1"]]).T)
    assert a["f1"][0] == np.mean([t["a"]["f1"] - t["b"]["f1"] for t in ledger])
