from itertools import product
from pathlib import Path

import numpy as np
import pytest

from research.two_fields import check as a
from research.two_fields import reserve as r


def test_pair_enrollment_independent_of_truth():
    rows = []
    for doc, page, value, same in [
        ("x", 1, "One ", None),
        ("x", 1, " ONE", None),
        ("x", 1, "two", 0),
        ("x", 2, "q", None),
        ("y", 3, "q", None),
        ("y", 3, "p", None),
    ]:
        n = len(rows)
        rows.append(
            dict(
                index=n,
                page=page,
                document=doc,
                query=n if same is None else same,
                question=value,
                clean=doc == "x",
                pixels=page,
                exposure=dict(document=doc == "y", encoded=False, pixels=False),
            )
        )
    pairs, stats = r.sample(rows)
    assert pairs == {"clean": [(1, 2)], "exposed": [(4, 5)]}
    assert stats["clean"]["question_duplicates"] == 2
    rows[0]["clean"] = False
    with pytest.raises(ValueError):
        r.sample(rows)


def test_edit_and_threshold():
    from rapidfuzz.distance.Levenshtein import distance

    examples = [
        "".join(x) for i in range(5) for x in product(("火", "a", "!"), repeat=i)
    ]
    for left, right in product(examples, repeat=2):
        assert a.edit(left, right) == distance(left, right)
    assert a.measure("A B", [" a   b "]) == dict(anls=1, exact=1, literal=0)
    assert a.measure("ab", ["a"])["anls"] == 0
    assert a.measure("abc", ["ac"])["anls"] == pytest.approx(2 / 3)
    assert a.measure("", [""])["exact"] == 0
    assert (
        a.available(
            dict(
                failure=False,
                length=5,
                observations={
                    "boxes": [[], []],
                    "runs": [[1, 0, 0, 33], [1, 0, 0, 34], [1, 0, 0, 35]],
                },
            )
        )
        == "\ufffc ABC"
    )


def test_pair_credit_and_camera_abstention():
    gold = [["a"], ["b"], ["foo", "c"], [" C"]]
    text = [{name: "" for name in a.NAMES} for _ in gold]
    for name, assigned in [("aligned", "ab"), ("next", "ba"), ("spatial", "aa")]:
        text[0][name], text[1][name] = assigned
    out = a.paired([(0, 1), (2, 3)], gold, text, [True, True, False, True])
    assert out["ambiguous"] == 1 and out["camera_both"] == 1
    assert out["methods"]["next"]["transposed"] == 1
    assert out["methods"]["spatial"]["repeated"] == 1
    assert out["methods"]["direct"]["repeated"] == 0
    assert out["differences"]["aligned-next"]["interval"] == [1, 1]
    assert not a.passes(out, ["aligned-next"])
    with pytest.raises(ValueError):
        a.native(dict(status="missing", text="a", stop="missing"))


def test_whole_document_sampling():
    docs = ["first", "first", "second", "third", "third"]
    rng = np.random.Generator(np.random.PCG64(37))
    x = np.arange(10).reshape(5, 2) / 9.0
    cases = a.draws(docs, x, 37)
    for j in range(24):
        idx = rng.integers(0, 3, size=3)
        flat = np.concatenate(
            [np.array([[0, 1], [2], [3, 4]], dtype=object)[i] for i in idx]
        )
        np.testing.assert_allclose(cases[j], x[flat].mean(axis=0))


def test_no_reference_read_when_unpinned(tmp_path, monkeypatch):
    monkeypatch.setattr(a, "S", Path(tmp_path))
    (tmp_path / "freeze.json").write_text("{}")
    with pytest.raises(ValueError):
        a.check_release("", "", "", "")


def test_compact_scores_require_matching_sourced_emissions():
    req = dict(index=0, id="Q", page="p", document="d", clean=True, donor="other")
    emit = {k: req[k] for k in ("index", "id", "page", "donor")}
    grade = {k: req[k] for k in ("index", "id", "clean", "document")}
    grade.update(scores={}, routes={})
    scores = [grade]
    assert a.checked_shared_scores([req], [emit], scores) is scores
    assert "page" not in grade
    for key in emit:
        with pytest.raises(AssertionError):
            a.checked_shared_scores([req], [{**emit, key: "bad"}], scores)
    for key in ("index", "id", "document", "page", "source", "clean"):
        with pytest.raises(AssertionError):
            a.checked_shared_scores([req], [emit], [{**grade, key: "bad"}])
    with pytest.raises(ValueError):
        a.checked_shared_scores([req], [], scores)
