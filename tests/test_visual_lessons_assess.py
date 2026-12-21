import numpy as np
from research.visual_lessons import assess as ac


def test_whole_and_thresholds():
    def chart(p, r, stop="stop"):
        return ac.chart(r, dict(text=p, stop=stop))

    assert chart(" Yes ", ["Sure.", "yeS"])["closed_exact"]
    assert not chart("yes indeed", ["Yes"])["primary"]
    assert chart("0.735", ["70%"])["primary"]
    assert not chart("0.73500000001", ["70%"])["primary"]
    assert not chart("70", ["70%"])["primary"]
    assert chart(" -105 ", ["-100"])["primary"]
    assert not chart(" -105.00001 ", ["-100"])["primary"]
    assert chart("-0e1", ["0.0"])["primary"]
    assert not chart("1e-60", ["0.0"])["primary"]
    assert (
        chart("one", ["One"], "cap")["relaxed"]
        and not chart("one", ["One"], "cap")["primary"]
    )
    for bad in (
        "nan",
        "-inf",
        "10_000",
        "99.6 percent",
        "5.0% of people",
        "1,000",
        ".%",
    ):
        assert ac.number(bad) is None
    assert not chart(None, ["Yes"])["primary"]


def test_clusters(monkeypatch):
    monkeypatch.setattr(ac, "DRAWS", 202)
    x = np.array([[1, 0], [1, 0], [0, 1]])
    trials = ac.bootstrap(x, ["x", "x", "y"])
    assert len(trials) == 202
    assert set(trials[:, 0]) == {0, 1, 2 / 3}
    assert np.allclose(trials[:, 0] + trials[:, 1], 1)
    assert np.array_equal(trials, ac.bootstrap(x, ["x", "x", "y"]))


def test_strict_positive_inclusive_retention():
    def sample(chart):
        a = {}
        for first in ("photograph", "typed"):
            for other in ("ink", "original", "continued"):
                for second in ("photograph", "typed", "exchanged"):
                    k = ac.name("continued", first) + " minus " + ac.name(other, second)
                    a[k] = dict(
                        lower=0.01 if chart and first == "photograph" else -0.02
                    )
        return dict(contrasts=a)

    chart = sample(True)
    photo = sample(False)
    assert ac.decision(chart, photo)["general"]
    photo["contrasts"]["continued.typed minus ink.typed"]["lower"] = -0.02001
    assert (
        ac.decision(chart, photo)["chart"] and not ac.decision(chart, photo)["general"]
    )
    chart["contrasts"]["continued.photograph minus ink.photograph"]["lower"] = 0.0
    assert not ac.decision(chart, photo)["chart"]


def test_proper_decision_requires_matched_gain_and_retention():
    chart, scene = [
        dict(
            contrasts={
                ac.name("power", first) + " minus " + ac.name(arm, second): dict(
                    lower=0.01
                )
                for first in ("photograph", "typed")
                for arm in ("power", "continued", "original", "ink")
                for second in ("photograph", "typed", "exchanged")
            }
        )
        for _ in range(2)
    ]
    check = ac.decision(chart, scene, arm="power")
    assert check["general"] and len(check["tests"]) == 10
    chart["contrasts"]["power.photograph minus continued.photograph"]["lower"] = 0
    assert not ac.decision(chart, scene, arm="power")["general"]
    chart["contrasts"]["power.photograph minus continued.photograph"]["lower"] = 0.02
    scene["contrasts"]["power.typed minus continued.typed"]["lower"] = -0.02
    assert ac.decision(chart, scene, arm="power")["general"]
    scene["contrasts"]["power.typed minus continued.typed"]["lower"] = -0.021
    assert not ac.decision(chart, scene, arm="power")["general"]
