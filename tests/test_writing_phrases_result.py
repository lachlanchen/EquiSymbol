"""Verify nonoverlap, assignment conventions, intervals and exact thresholds."""

import numpy as np
import pytest
from research.writing_phrases import result as r, recount as secondary


def test_variable_group_bootstrap():
    sizes = np.array([1, 3, 2, 3])
    np.testing.assert_equal(r.next_in_group(sizes), [0, 2, 3, 1, 5, 4, 7, 8, 6])
    diff = np.array([1, -1, 0, 0, -1, 1, -1, -1, 1])
    pct = (diff + 1) / 4
    mat = r.old.by_group(sizes, np.stack([diff, 4 * pct], 1)).astype(float)
    mat[:, 1] /= 4
    rng = 72102
    n = 401
    original = r.old.limits(sizes, mat, rng, n)
    assert (
        secondary.bootstrap(
            sizes, {"v": diff, "p": pct}, {"v": original[0], "p": original[1]}, rng, n
        )
        < 1e-12
    )
    with pytest.raises(ValueError):
        secondary.bootstrap(
            sizes, {"v": -diff, "p": pct}, {"v": original[0], "p": original[1]}, rng, n
        )


def test_all_conditions_required():
    limits = {
        "mixture_letters": [0.13, 0.04, 0.2],
        "mixture_exchanged": [0.2, 0.17, 0.23],
        "mixture_letters_letters": [0.0, -0.01, 0.01],
        "binding_table": [0, -0.019, 0.08],
        "mixture_binding": [0, -0.01, 0.01],
        "choice": [0.09, 0.001, 0.2],
    }
    report = {
        collection + "_" + face: dict(limits=limits.copy())
        for collection in ("dev", "out")
        for face in ("sans", "serif")
    }
    params = dict(table=385000, binding=244000)
    verdict = dict(joint=True, portable=True, multiple_choice=True, open_path=False)
    for _ in range(2):
        assert (
            r.decide(report, params)
            == secondary.gates(report, dict(parameters=params))
            == verdict
        )
        report["out_sans"]["limits"].update(
            binding_table=[0, -0.02, 0.05],
            mixture_letters_letters=[-0.00001, -0.01, 0.01],
            choice=[0.09, 0, 0.2],
        )
        verdict = {k: False for k in verdict}
    del report["dev_sans"]
    with pytest.raises(ValueError):
        r.decide(report, params)
