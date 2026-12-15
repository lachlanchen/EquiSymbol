from copy import deepcopy
import numpy as np
import pytest

from research import grade_ilm_prediction as score, recount_ilm_prediction as independent


@pytest.mark.parametrize("paired", [False, True])
def test_rebuild_all_contrasts(paired):
    rng = np.random.default_rng(3)

    def fixture():
        for j in range(103):
            yield (j, j // (j % 4 + 1), rng.integers(0, 2, (5, 3, 3)))

    a = list(fixture())
    b = list(reversed(list(fixture()))) if paired else None

    def grade(rows):
        for uid, doc, vals in rows:
            yield dict(
                uid=uid,
                article=doc,
                sizes=(8, 9),
                q_pixels="x",
                p_pixels="z",
                view="across",
                arms={
                    f"{m}-{seed}": dict(exact=bool(exact), left=left, right=right + 2)
                    for m, M in zip(independent.METHODS, vals, strict=True)
                    for seed, (exact, left, right) in zip(independent.SEEDS, M, strict=True)
                },
            )

    num = 1507
    ref = (
        score.panel(list(grade(a)), num)
        if b is None
        else score.pair(list(grade(a)), list(grade(b)), num)
    )
    stuff = independent.panels(a, b)
    err, n = independent.verify(*stuff, ref, draws=num)
    assert err < 1e-14 and n == (9 if paired else 4)
    damaged = deepcopy(ref)
    damaged["tests"]["effect-detached"]["ci"][0] += 0.015
    with pytest.raises(ValueError):
        independent.verify(*stuff, damaged, draws=num)
