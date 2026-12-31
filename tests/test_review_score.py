import numpy as np

from research.review_reading import grade, check


def test_recount_grades():
    for texts in [[], ["", "one"], ["one two", "two 3"]]:
        answers = [v for v in texts if v.strip()]
        for no in [True, False]:
            for word in ("", "a", "3 two", "3", "one two", "eight", None):
                row = dict(failure=None, choices=dict(best=dict(text=word)), decline=no)
                model = grade.prior.score(
                    dict(text=word, failure=None, reject=no), answers
                )
                np.testing.assert_allclose(model, check.scores(answers, row, "best"))


def test_cluster_recount():
    rng = np.random.default_rng(19)
    rows = [dict(domain=k, title=str(i // 2)) for k in ["a", "b"] for i in range(60)]
    keys = [(r["domain"], r["title"]) for r in rows]
    x = rng.uniform(0.1, 1.0, size=(len(keys), len(grade.ORDER), 10))
    a = grade.contrasts(grade.bootstrap(x, keys, 255))
    b = check.paired(rows, x, 255, grade.s.SEED)
    assert a.keys() == b.keys()
    for k in a:
        np.testing.assert_allclose(a[k], b[k], rtol=0, atol=4e-15)


def test_physical():
    a = dict(
        failure=None,
        boxes=[[1, 1, 9, 9], [1, 1, 10, 9]],
        reject=False,
        length=2,
        start=1,
        end=3,
    )
    assert grade.location([(1, 3)], a, None) == 1.0
    assert grade.location([(1, 3)], a, np.array([[0, 999], [5, 5], [5, 14]])) == 0.5
    assert grade.location([(1, 3)], dict(a, reject=True), None) == 0.0
