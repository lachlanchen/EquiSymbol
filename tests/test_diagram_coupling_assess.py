import numpy as np
import pytest
from research.diagram_coupling import assess as a


def toy(n=36):
    rows = []
    for i in range(n):
        values = {a.key(m, k): 1 for m, k in a.READINGS + a.FREE}
        values["ink/crossed"] = 2
        for k in a.OMISSIONS:
            values["ink/" + k] = 2
        if i == 11:
            values["ink/omit3"] = 1
        values["ink/printed"] = 2 if i % 2 else 3
        values["ink/first_typed"] = -1
        rows.append(
            dict(
                rgb=i // 3,
                target=2,
                values=values,
                repeated=i == 9,
                same=i == 9,
                detail=dict(gap=2, spread=1, stable=i != 11),
                energy=dict(evidence=3, marker=0, position=2, residual=1),
            )
        )
    return rows


def test_grade():
    x = a.table(toy())
    assert (x["questions"], x["photos"]) == (36, 12)
    assert x["metrics"]["ink/first_typed"]["not_a_command"] == 36
    assert x["contrasts"]["crossed-printed"]["gain"] == 18
    assert x["contrasts"]["omit3-crossed"]["loss"] == 1
    assert x["effects"]["pooled_fraction"]["residual"] == pytest.approx(1 / 6)
    assert x["effects"]["stable"] == 35
    assert a.decision(x)["crossed"] and a.decision(x)["transfer"]
    assert not a.decision(x)["shorter"]
    x["contrasts"]["omit3-crossed"]["lower"] = 0
    assert a.decision(x)["shorter"]
    x["contrasts"]["crossed-exchanged"]["lower"] = 0
    assert not a.decision(x)["crossed"] and not a.decision(x)["shorter"]
    assert a.table([]) is None


def test_varying_cluster_size():
    y = np.array([[1, 1], [1, 0], [1, 0], [-1, 0], [-1, -1]])
    p = ["a", "b", "b", "b", "c"]
    rng = np.random.default_rng(a.s.SEED)
    observed = []
    for _ in range(427):
        pick = rng.integers(3, size=3)
        labels = [i for j in pick for i, k in enumerate(p) if k == "abc"[j]]
        observed.append(y[labels].mean(0))
    np.testing.assert_allclose(
        a.sample(y, p, 427), np.percentile(observed, [2.5, 97.5], axis=0)
    )
    with pytest.raises(ValueError):
        a.sample(y, [], 22)
