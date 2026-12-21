import numpy as np
from research.optimal_view import judge as j


def test_real_weight_of_cluster():
    groups = np.array([0, 1, 0, 2, 2, 2, 1])
    z = np.arange(len(groups) * 3, dtype=float).reshape(-1, 3)
    b = j.clustered(groups, z, 3, 117)
    rng = np.random.Generator(np.random.PCG64(1200411))
    expected = np.array(
        [
            np.vstack([z[groups == i] for i in s]).mean(0)
            for s in rng.integers(0, 3, (117, 3))
        ]
    )
    assert np.max(abs(expected - b)) < 1e-14


def test_positive_and_changed_control():
    for modes in (["variable", "full1280", "full2560"], ["variable", "full1280"]):
        rows = []
        for p in range(12):
            scores = {
                k: dict(
                    anls=float(k == "variable"),
                    literal=False,
                    exact=k == "variable",
                    empty=False,
                    stop=True,
                    invalid=False,
                )
                for k in modes + list(j.FROZEN)
            }
            rows.append(
                dict(
                    picture=str(p),
                    scores=scores,
                    timed={k: 1.0 + int(k != "variable") for k in modes},
                    area=4 + p,
                    sites=36,
                    moved=p != 0,
                    changed_output=True,
                )
            )
        stats = j.summarize(rows, modes, 307)
        assert stats["offer"] and stats["improves_fixed"]
        assert "s" not in stats["variable_minus"]["whole"]
        assert stats["variable_minus"]["full1280"]["matched_quality_faster"]
        for a in rows:
            a["scores"]["full1280"] = a["scores"]["variable"]
        x = j.summarize(rows, modes, 307)
        assert not x["offer"] and x["improves_fixed"]
        assert x["variable_minus"]["full1280"]["anls"]["bounds"] == [0.0, 0.0]
        assert x["coverage"]["changed"] == 11
