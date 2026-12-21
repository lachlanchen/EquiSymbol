import numpy as np
from research.regional_evidence import emit, recount, result
from equisymbol.visual_dialogue import (
    regional_learning as learn,
    regional_evidence as e,
)


def test_two_verifications():
    rng = np.random.default_rng(354)
    rows = []
    for i in range(14):
        pixels = rng.random((13, 25)) < 0.4
        hw = (6, 5)
        a, b = recount.table(pixels, hw)
        _, n, d, _ = learn.best(a, b)
        h, u, delta = recount.optimum(a, b)
        assert h / u == n / d
        q = h / u
        views = {}
        for phase in result.s.FRAMES:
            credit = float(rng.random())
            table = {}
            for m in e.VARIANTS:
                logits = rng.normal(size=a.shape)
                selected = logits >= 0
                score = result.measure(a, b, q, selected, credit)
                assert (
                    recount.check(
                        a, b, score, credit, emit.store(selected), h, u, delta
                    )
                    < 1e-10
                )
                if m.endswith("_cost"):
                    score.update(result.diagnostic(a, b, q, logits, score["regret"]))
                table[m] = score
            views[phase] = dict(models=table, credit=credit)
        rows.append(dict(image=str(i // 2), limit=q, views=views))
    conf = result.bootstrap(rows, 408)
    assert recount.resample(rows, result.describe(rows), conf, 408) < 1e-12
    assert len(result.decide({"all": conf, "new": conf})["requirements"]) == 6


def test_deterministic_pixels():
    a = np.array([111, 0], dtype=np.int64)
    b = np.array([0, 34], dtype=np.int64)
    v = result.diagnostic(a, b, 1, np.array([50.0, -50.0]), 0.0)
    assert v["excess"] < 1e-19 and v["slack"] >= 0
