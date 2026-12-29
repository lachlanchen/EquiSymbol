from research.conversation_replay import trial, check
import numpy as np


def test_alt_clock():
    measurements = []
    for j in range(100):
        row = dict(ordinal=j, index=j % 20, domain="abcde"[j // 20])
        row["passes"] = [
            dict(
                method=m,
                joules=None,
                turns=[dict(decisions=2)],
                boundary=[{}, {}],
                seconds=2.54 + j / 1000 if m == "A" else 2.19,
            )
            for m in trial.sequence(row)
        ]
        measurements.append(row)
    a = trial.times(measurements, 2)
    b = check.recount(measurements)
    for name in b:
        if name == "joules":
            assert a[name] is b[name] is None
        else:
            assert np.allclose(a[name], b[name], atol=1e-12, rtol=1e-12)
    assert a["decisions"] == 40 and a["ci"][0] > 0 and a["break_even_stories"] == 6


def test_clock_excluded_content_bound():
    a = dict(question="墨", record=("你好", 7), timing={"seconds": 2.31}, seconds=3.4)
    assert trial.c.digest(trial.signature(a)) == check.confirm(a)
    assert check.confirm(dict(a, seconds=1.25)) == check.confirm(a)
    assert check.confirm(dict(a, record=("你好", 8))) != check.confirm(a)
