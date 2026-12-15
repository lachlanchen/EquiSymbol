import numpy as np
import pytest
from research import verify_ilm_relations as check

grade = check.grade
emit = grade.emit


def test_ties_including_last_column():
    rng = np.random.default_rng(429)
    keys = rng.normal(size=(257, 64)).astype("f4")
    q = np.repeat(keys[0:1], 130, 0)
    keys[2:7] = keys[-1] = keys[0]
    x, y = emit.rank(keys, q)
    a, b = check.exhaustive(keys, q)
    assert np.array_equal(x, a) and np.array_equal(y, b)
    assert np.all(x == [0, 2, 3, 4, 5])


@pytest.mark.parametrize("count", [515, 516])
def test_bootstrap(count):
    rng = np.random.default_rng(123)
    ok = {a: rng.random((3, count)) < 0.5 for a in (*emit.ARMS, "detached")}
    diffs = grade.paired({k: v.sum(0) for k, v in ok.items()})
    g = dict(n=count, mean={k: v.mean() for k, v in ok.items()}, contrasts=diffs)
    check.summary(ok, g)
    d = {p: g for p in emit.data.PANELS}
    assert grade.decision(d, True) == check.qualify(d)
    diffs["native-moved"]["ci"][1] += 0.001
    with pytest.raises(AssertionError):
        check.summary(ok, g)


def test_exact_margins():
    g = {}
    for f in emit.data.PANELS:
        g[f] = dict(
            n=512, contrasts={f"{a}-{b}": dict(delta=0.01, ci=[0.001, 0.1]) for a, b in grade.CONTRASTS}
        )
    assert grade.decision(g, True)["optical"] == "qwen"
    g["liu"]["contrasts"]["qwen-native"]["ci"][0] = 0
    assert grade.decision(g, True)["optical"] == "native"
    g["ming"]["contrasts"]["native-detached"]["ci"][0] = -0.01
    assert grade.decision(g, True)["optical"] == "pairs"
    assert grade.decision(g, False)["optical"] is None
    g["jason"]["contrasts"]["pairs-detached"]["delta"] = -0.011
    assert grade.decision(g, True)["optical"] is None
    assert grade.decision(g, True) == check.qualify(g)
