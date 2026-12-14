import numpy as np
from research import grade_stream_votes as grade


def test_unequal_clusters_against_individual_draws():
    values = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [1, 1], [1, 1], [1, 1], [1, 1]])
    ids = ["abc", "abc", "abc", "one", "two", "two", "two", "two"]
    mu, bounds = grade.resample(values, ids, 1000)
    r = np.random.Generator(np.random.PCG64(grade.SEED))
    ref = []
    for _ in range(1000):
        rows = r.integers(3, size=3)
        which = [i for j in rows for i, k in enumerate(ids) if k == ("abc", "one", "two")[j]]
        ref.append(values[which].mean(axis=0))
    np.testing.assert_allclose(values.mean(axis=0), mu)
    np.testing.assert_allclose(np.quantile(ref, [0.025, 0.975], axis=0).T, bounds)


def test_complete_excess_and_pixel_collision_are_separate():
    sites = [[1, 3, "p"], [5, 7, "q"]]
    e = grade.marks(dict(left=0, right=4, picture="z"), sites)
    assert e["iou"] == 0.5 and e["excess"] and e["excess_both"] and e["both_missing"]
    c = grade.marks(dict(left=4, right=6, picture="p"), sites)
    assert c["pixel"] and not c["exact"]
    d = grade.marks(dict(left=5, right=7, picture="q"), sites)
    assert d["pixel"] and d["exact"] and d["left"] and d["right"] and not d["excess"]


def make(i, is_ok):
    first = dict(exact=is_ok, address=[i, i + 1] if is_ok else [4, 5], ink=str(i) if is_ok else "fixed")
    return dict(
        doc=0,
        paragraph=[0, 2],
        p="A",
        q=str(i),
        identity=str(i),
        sites=[[i, i + 1, str(i)]],
        same={k: first for k in grade.ARMS},
        erased={k: dict(exact=False, address=[4, 5], ink="fixed") for k in grade.ARMS},
    )


def test_pair_selection_uses_every_alternative_and_shared_ids():
    a, b, c = make(0, True), make(1, True), make(2, True)
    a["sites"].append([1, 2, "another"])
    assert not grade.separated(a, b) and grade.separated(a, c)
    result = grade.switches([a, b, c], 100)
    assert result["pairs"] == 1 and result["counts"]["vote"]["both"] == 1
    assert result["counts"]["vote-erased"]["same_address"] == 1
    z = grade.parallel([a, b], [make(1, False), a, c], 100)
    assert z["n"] == 2 and z["counts"]["vote"]["both"] == 1 and z["counts"]["vote"]["en_only"] == 1
