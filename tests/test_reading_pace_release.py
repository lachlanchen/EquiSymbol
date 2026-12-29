import numpy as np
import pytest
from research.reading_pace import study as s, outcomes, check, write, seal


def test_prices_by_article():
    ids = list(range(192))
    record = {
        ("x", "jpeg"): {
            k: {lap: (1.0 + k, 0.3, int(k % 5 != 1 or lap != 2), 1) for lap in range(3)}
            for k in ids
        }
    }
    record["ink", "jpeg"] = {
        k: {0: (k + 2.0, 0.6, int(k % 4 == 0), int(k % 3 != 1))} for k in ids
    }
    prices = check.cases(record, ids)
    new = prices["x", "jpeg"]
    old = prices["ink", "jpeg"]
    assert new["hit"].sum() == 192 - len(range(1, 192, 5))
    assert old["hit"].sum() == 48 and old["complete"] == 128
    assert new["full"][0, 0] == 1.3
    draws = np.random.default_rng(s.SEED).integers(96, size=(10000, 96))
    table = {
        k: outcomes.pair(draws, old[k].sum(1), new[k].sum(1), True)
        for k in ("core", "full")
    }
    table["both"] = outcomes.pair(draws, new["hit"].min(1), old["hit"].min(1), False)
    w = check.weights(s.SEED)
    check.verify(w, old, new, table)
    table["full"]["interval"][0] -= 0.003
    with pytest.raises(AssertionError):
        check.verify(w, old, new, table)


def test_strict_and_speed_alone():
    schedule = list(write.queue(["original"]))
    assert len(schedule) == 3456 and schedule[0][-1] != schedule[1152][-1]
    fast = {
        k: {"interval": [a, b]} for k, a, b in (("full", 120, 160), ("both", -0.02, 0))
    }
    run = {"original/" + f: {"control": fast, "ink": fast} for f in s.FORMS}
    checks = {k: {"changed": 0} for k in run}

    def gate():
        return outcomes.gates(["original"], checks, run)["original"]

    assert gate()["offer"] and gate()["hundred"]
    run["original/jpeg"]["ink"] = {**fast, "both": {"interval": [-0.03, 0]}}
    assert gate()["offer"] and not gate()["hundred"]
    run["original/grid"]["control"] = {"full": {"interval": [1, 1.001]}}
    assert not gate()["offer"]
    del run["original/grid"]["control"]
    run["original/grid"]["control"] = fast
    checks["original/serif"]["changed"] = 1
    assert not gate()["offer"]
    assert "answer_boxes" in seal.KEYS
