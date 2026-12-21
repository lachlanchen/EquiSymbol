import numpy as np
from research.quotation_transfer import replay, score, emit


def test_independent_choice_matrix_keeps_every_presentation():
    records = []
    labels = {}
    for q in range(112):
        labels[q] = "12"
        for photo in ("plain", "second"):
            choices = {(k, b): (0, 2) for k in replay.press.TEST for b in emit.READERS}
            choices["mixed", "prints"] = (1, 2)
            records.append(
                (dict(mode="choice", group="en", q=q, photo=photo), "12", choices)
            )
    arr = dict(replay.matrix(records, labels))["choice", "en"]
    assert arr.shape == (112, 2, 6, 3)
    assert arr[:, :, 0:4].all() and arr[:, :, 4:, 0].all()
    assert arr[:, :, 4:, 2].all() and not arr[:, :, 4:, 1].any()


def test_independent_intervals():
    rng = np.random.default_rng(900)
    counts = {}
    mats = {}
    deltas = {}
    for m in emit.MODES:
        counts[m] = {}
        both = {}
        for g in emit.GROUPS:
            x = rng.random(size=(112, 2, 6, 3)) < 0.8
            x[:, :, 5] = x[:, :, 2:5].all(2)
            mats[m, g] = x
            counts[m][g] = {}
            for k, t in zip(("plain", "second", "both"), (x[:, 0], x[:, 1], x.all(1))):
                v = {
                    (b, r): t[:, i, j]
                    for i, b in enumerate(score.VIEWS)
                    for j, r in enumerate(emit.READERS)
                }
                counts[m][g][k] = dict(views=score.columns(v))
                if k == "both":
                    both[g] = v
        deltas[m] = score.differences(both)
    assert replay.recount(dict(counts=counts, paired=deltas), mats) == 144
