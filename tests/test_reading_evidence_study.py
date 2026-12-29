from research.reading_evidence import grade, check, votes
from equisymbol.document_eye import evidence
import numpy as np
import pytest


def voter(a, b):
    return {"logits": [[a, b], [b, a]], "margin": a - b}


@pytest.mark.parametrize("n", [1, 3, 5])
def test_replay_covers_short_documents_in_original_order(n):
    data = [
        dict(page=7 - j, by=dict(normal=voter(j * 0.5, 0.0), rotated=voter(-j, 0.0)))
        for j in range(n)
    ]
    result = votes.predictions(data)
    assert result == check.select(data)
    assert result["rotated"] == 7 and result["flat"] == 8 - n
    assert result["read"] == (3 if n == 5 else 7)


def test_missing_reference_keeps_its_denominator():
    answer = dict(text="75.1%", valid=True, stop="close")
    x = dict(
        i=9,
        group=0,
        kind="reports",
        top=[9, 2],
        results={"read": dict(page=9, reply=answer)},
    )
    row = grade.evaluate((x, None, "75.1%"))
    assert not row["available"] and not row["covered"]
    assert row["arms"]["read"] == dict(answer=True, page=False, joint=False)
    assert not grade.evaluate((x, 9, "75.1"))["arms"]["read"]["joint"]
    answer["stop"] = "cap"
    assert not grade.evaluate((x, 9, "75.1%"))["arms"]["read"]["joint"]


def test_recount_both_units():
    rng = np.random.default_rng(187)
    for jobs in (True, False):
        pool = []
        for g in range(9 if jobs else 64):
            for n in range(8 if jobs else 1 + g % 2):
                scores = {}
                for k in ("read", "flat", "rotated", "first"):
                    p, a = [bool(x) for x in rng.integers(2, size=2)]
                    scores[k] = dict(page=p, answer=a, joint=p and a)
                pool.append(
                    dict(
                        arms=scores,
                        covered=n % 2 == 1,
                        group=g,
                        kind="books" if jobs else "reports",
                        available=True,
                    )
                )
        result = grade.summarize(pool)
        assert check.intervals(pool, result, jobs) < 1e-13
        result["versus"]["rotated"]["joint"]["low"] -= 1e-2
        with pytest.raises(AssertionError):
            check.intervals(pool, result, jobs)


def test_independent_normalization():
    tests = {"a": "A. B", "b": "aB", "c": None, "d": "AB #"}
    assert check.compare(tests, ["a b"], True) == dict(a=True, b=True, c=False, d=True)
    assert check.compare(tests, "Ａ. b", False) == dict(
        a=True, b=False, c=False, d=False
    )
    assert not any(
        check.compare({"a": "-1", "b": "1.0", "c": "1+"}, ["1"], True).values()
    )
    assert evidence.best([[[1.0, 1.0], [1.0, 1.0]]]) == 0
