import numpy as np
import pytest
from . import metrics as m, warm


def test_resampling_questions_as_whole_documents():
    rows = [dict(a=0, b=1), dict(a=1, b=0), dict(a=1, b=0), dict(a=1, b=0)]
    result = m.estimates([1, 2, 2, 2], rows, [("ab", "a", "b")], draws=350)
    # All copies of page two travel together. Means can only be zero, .75 or one.
    assert result["a"][0] == 0.75
    choices = np.random.Generator(np.random.PCG64(m.SEED)).integers(0, 2, size=(350, 2))
    expected = []
    for i, j in choices:
        n = 3 * (i + j)
        expected.append(n / (n + 2 - i - j))
    np.testing.assert_array_equal(result["a"][1:], expected)
    np.testing.assert_array_equal(result["ab"], result["a"] * 2 - 1)
    with pytest.raises(ValueError):
        m.summarize([1], [], [])


def test_individual_and_panel_cost_can_disagree():
    run = m.latency([[1, 1, 1], [3, 3, 3], [2, 2, 2]])
    ref = m.latency([[100, 100, 400], [100, 100, 420], [100, 100, 430]])
    assert m.speed(run, ref, True, True)["hundred"]
    assert not m.speed(run, ref, True, True)["individual"]
    for a, b in ((False, True), (True, False)):
        assert not m.speed(run, ref, a, b)["hundred"]
    with pytest.raises(ValueError):
        m.latency([[0, 1]])


def test_repeated_control_stops_and_ids(monkeypatch):
    monkeypatch.setattr(warm.e, "PANELS", 2)
    calls = [dict(id=i) for i in range(2)]

    def decode(proc, ids, stops):
        return dict(ids=ids, text=str(ids[0]), stop="eos")

    monkeypatch.setattr(warm.large.raw, "decode", decode)
    first = [v | decode(None, [i], None) for i, v in enumerate(calls)]
    runs = [{**v, "pass": s, "ns": 1} for s in range(4) for v in first]
    assert warm.summarize(calls, first, runs, None, None)["repeatable"]
    runs[-1].update(decode(None, [5], None))
    assert not warm.summarize(calls, first, runs, None, None)["repeatable"]
    runs[-1]["stop"] = "limit"
    with pytest.raises(AssertionError):
        warm.summarize(calls, first, runs, None, None)
