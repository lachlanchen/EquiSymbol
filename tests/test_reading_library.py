import numpy as np
from research.reading_library import fit
from equisymbol.document_eye.index import Ranker, ORDER


def test_visual_grouping():
    units = [dict(sha=k) for k in ("a", "b", "a", "c", "d", "e", "e", "f", "g")]
    groups = list(fit.grouped(units, width=3))
    choices = {}
    for photos, lessons in groups:
        assert len({units[i]["sha"] for i in photos}) == 3
        for i, gold in lessons:
            assert units[i] == units[photos[gold]]
            assert i not in choices
            choices[i] = photos
    assert sorted(choices) == list(range(len(units)))
    assert choices[0] == choices[2] and choices[5] == choices[6]


def test_gradient_and_fit():
    rng = np.random.default_rng(934)
    x = rng.normal(size=(83, 7, 21))
    w = rng.normal(0, 0.3, size=21)
    labels = (x @ w).argmax(1)
    direction = rng.normal(size=21)
    base, g = fit.loss(w, x, labels)
    d = 1.0e-5
    fd = (
        fit.loss(w + d * direction, x, labels)[0]
        - fit.loss(w - d * direction, x, labels)[0]
    ) / (2 * d)
    assert abs(fd - g @ direction) < 1e-9
    for kind in ORDER:
        model, d = fit.fit(x, labels, ORDER[kind])
        assert d["objective"] < d["initial"] and d["converged"]
        assert np.array_equal(
            model.scores(x), Ranker.from_record(model.record()).scores(x)
        )
        if kind == "full":
            assert d["objective"] < base and d["train_top1"] > 79
        else:
            assert np.count_nonzero(model.weights) <= 9


def test_closed_search_contrasts():
    from research.reading_library import retrieval

    n = 35
    labels = np.roll(np.arange(n), 3)
    full = np.eye(n)[labels]
    scores = {
        k: np.roll(full, j, axis=0)
        for j, k in enumerate(
            ("full", "unigram", "bigram", "unordered", "hard", "patch")
        )
    }
    orders = {k: np.argsort(-v, axis=1, kind="stable") for k, v in scores.items()}
    orders["exchanged"] = np.roll(orders["full"], -1, axis=0)
    result = retrieval.summary(labels, orders, scores)
    assert result["totals"]["full"]["top1"] == n
    assert all(result["decision"].values())
    assert result["paired"]["bigram"]["top1"]["limits"] == [1.0, 1.0]


def test_reused_answer_is_not_a_joint_hit():
    from research.reading_library import write, grade, recount

    units = [dict(page=n) for n in range(16)]
    ranks = {k: np.arange(16).reshape(-1, 1) for k in ("full", "bigram", "patch")}
    plan = write.requests(3, units, ranks)
    assert len(plan) == 6 and len({(p, m) for _, p, m in plan}) == 3

    def row(i):
        return dict(
            arms={
                key: dict(
                    page=int(key != "other_p"),
                    normalized=1,
                    literal=0,
                    joint=int(key != "other_p"),
                    lcs=1.0,
                    stop="stop",
                    stopped=True,
                    complete_support=bool(i % 2),
                    seconds=0.8 + i * 0.05,
                    writer_s=0.7,
                )
                for key in write.ARMS
            }
        )

    outcome = grade.aggregate([row(i) for i in range(16)])
    assert outcome["summary"]["other_p"]["right_answer_wrong_page"] == 16
    assert not outcome["joint_gain"]
    assert recount.similarity("黄河", "河") == 2 / 3
    assert recount.norm("甲。 A！") == "甲a"
