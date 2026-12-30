import numpy as np
from research.customer_questions import grade as g, sources
from research.customer_questions.study import address


def row(text="", reject=False, failed=None):
    return {"text": text, "reject": reject, "failure": failed}


def test_answers():
    assert g.score(row("fish and chips"), ["fries", "Fish!"])[2] == 0.5
    assert g.score(row("The bear"), ["bear"])[2:4] == [1, 1]
    assert g.score(row("a"), ["a"])[2:4] == [0, 0]
    assert g.score(row("no", True), ["no"])[5] == 1
    assert g.score(row("no", True), [" "])[2:6] == [1, 1, 1, 0]
    assert g.score(row("maybe", False), [])[6] == 1
    assert g.score(row(None, True), [])[2] == 0
    assert g.score(row("x", True, "printer"), [])[2] == 0
    assert address("  a\nb\t ") == "  a b  "


def test_donor():
    rows = [dict(i=i, title=x, page=y) for i, (x, y) in enumerate(zip("aabc", "1121"))]
    sources.rotate(rows)
    assert [z["donor"] for z in rows] == [2, 2, 3, 2]


def test_cluster_bootstrap():
    n = 144
    rows = np.arange(5 * 2 * 4).reshape(5, 2, 4)
    keys = [("a", "1"), ("a", "2"), ("b", "3"), ("a", "1"), ("b", "1")]
    rng = np.random.Generator(np.random.PCG64(g.SEED))
    draws = g.bootstrap(rows, keys, n)
    ans = np.zeros_like(draws)
    for family in [[[0, 3], [1]], [[2], [4]]]:
        for j in range(n):
            for _ in range(2):
                ans[j] += rows[family[rng.integers(2)]].sum(axis=0)
    np.testing.assert_array_equal(draws, ans)


def test_decision():
    keys = [("a", "first"), ("a", "first"), ("b", "second"), ("b", "second")]

    def item(pos, arm, view):
        correct = arm == "full" and view == "print"
        return g.score(
            row("found", reject=correct and not pos),
            ["found"] if pos and correct else ["other"] if pos else [],
        )

    arr = np.array([[item(i % 2, a, v) for a, v in g.SHAPE] for i in range(4)])
    d = g.decide(arr, keys, n=6)
    assert d["qualifies"] and d["contrasts"]["decline"]["point"] == 0.5
    arr[:] = arr[:, 0:1]
    assert not g.decide(arr, keys, n=6)["qualifies"]
