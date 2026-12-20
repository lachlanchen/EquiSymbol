from research.predictable_marks import score as sc
import numpy as np


def test_numbers_are_complete_surfaces():
    for a, b in [
        ("5%", ".05"),
        ("-.95", "-1"),
        ("0.0", "0"),
        ("105", "100"),
        ("yes", "yes"),
    ]:
        assert sc.relaxed(a, b)
    for a, b in [
        ("5 %", ".05"),
        ("105.0001", "100"),
        ("-0.001", "0"),
        ("one 5", "5"),
        ("1e2", "100"),
        ("inf", "0"),
    ]:
        assert not sc.relaxed(a, b)
    r = sc.chart_grade(dict(record=dict(text="  １.０５  ", valid=True)), ["1"])
    assert r["relaxed"] and not r["exact"]
    r = sc.chart_grade(dict(record=dict(text="1", valid=False, stop="cap")), ["1"])
    assert r["cap"] and not r["exact"] and not r["relaxed"]
    assert not sc.chart_grade({}, ["Yes"])["exact"]


def test_resample_whole_charts_with_unequal_question_counts():
    ids = ["a", "a", "a", "b", "c"]
    x = [1, 1, 0, 0, 1]
    y = [0, 0, 1, 1, 1]
    items = [
        dict(
            group=z,
            methods={m: dict(exact=x[j] if m == "predict" else y[j]) for m in sc.MODES},
        )
        for j, z in enumerate(ids)
    ]
    a = sc.paired(items, "exact", 200)["predict"]["linear"]
    assert a["both"] == 1 and a["neither"] == 0 and a["gain"] == a["loss"] == 2
    rng = np.random.default_rng(sc.SEED)
    against = []
    for _ in range(200):
        sample = rng.choice(["a", "b", "c"], size=3)
        against.append(
            np.mean(
                [
                    x[j] - y[j]
                    for letter in sample
                    for j, z in enumerate(ids)
                    if letter == z
                ]
            )
        )
    assert np.allclose(np.quantile(against, [0.025, 0.975]), [a["lo"], a["hi"]])


def test_efficiency_requires_time_and_quality():
    def entry(k, time):
        return dict(
            kept=k,
            status={"emitted": 10},
            times={
                w: dict(total=10 * time, median=time) for w in ("model_s", "wall_s")
            },
        )

    r = dict(
        costs=dict(full=entry(100, 1.0), predict=entry(50, 0.89)),
        n=10,
        comparisons=dict(
            exact={"predict": dict(full=dict(lo=-0.029), displaced=dict(lo=0.01))}
        ),
    )
    assert sc.efficiency(r)["passes"]
    r["costs"]["predict"]["times"]["wall_s"]["total"] = 10
    assert not sc.efficiency(r)["passes"]
    r["costs"]["predict"] = entry(50, 0.89)
    r["comparisons"]["exact"]["predict"]["full"]["lo"] = -0.03
    assert not sc.efficiency(r)["passes"]
