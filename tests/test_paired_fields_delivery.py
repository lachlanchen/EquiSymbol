import pytest
from research.paired_fields import individual_score as s
from research.paired_fields import visit


def test_cannot_promote_from_one_corpus():
    def result(low):
        return {"answer": {"minus": {"public": {"ci": [low, 0.50]}}}}

    results = dict(form=result(0.07), passage=result(0))
    assert s.decision(results, "answer") == "public"
    results["passage"] = result(0.01)
    assert s.decision(results, "answer") == "answer"
    with pytest.raises(KeyError):
        s.decision(results, "match")


def test_public_does_not_need_a_continuation():
    model = object()
    assert visit.s.reader(model, "public", {}) is model
