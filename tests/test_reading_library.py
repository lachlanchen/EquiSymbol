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
