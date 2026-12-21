"""Sanity checks on paired page resampling. No answer file is opened."""

from copy import deepcopy
import pytest
from research.retained_sheet import assess as a, recount as r


def group(i):
    def prompt(j):
        def item(m):
            correct = (i + j) % 2 == 0 or m == "response"
            return dict(
                exact=correct,
                anls=1.0 if correct else 0.65,
                literal=correct,
                stop=True,
                empty=False,
                invalid=False,
            )

        return dict(
            scores={m: item(m) for m in a.ALL},
            repeat=dict(record=False),
            changes={m: dict(record=not item(m)["exact"]) for m in a.ALL[1:]},
        )

    n = i % 3 + 1
    return dict(
        n=n,
        questions=[prompt(x) for x in range(n)],
        scan=0.2 + i / 200,
        times={m: 0.2 * n + (m != "response") for m in r.ARMS},
        kv=dict.fromkeys(r.ARMS, 512),
        retained=dict.fromkeys(r.ARMS, 768),
        prepare=dict.fromkeys(r.ARMS, 0.1),
        archive=0.04,
        replaced=dict.fromkeys(r.ARMS[1:], 11),
    )


def test_arm_costs():
    rows = [group(i) for i in range(12)]
    x = a.summarize(rows, 0, timed=8)
    assert x["recommend"] and x["response_effect"] and r.decision(x)
    assert x["quality"]["scores"]["response"]["exact"] == 24
    assert x["quality"]["contrasts"]["mass"]["exact"]["gains"] == 12
    for series, data, clock in [
        (rows, x["quality"], False),
        (rows, x["all_costs"], True),
        (rows[:8], x["matched"], True),
    ]:
        assert max(r.verify_measurements(data, series, clock)) < 1e-12
    y = deepcopy(x)
    y["quality"]["contrasts"]["full"]["anls"]["interval"][0] = -0.01
    with pytest.raises(ValueError):
        r.decision(y)
    y["recommend"] = False
    assert not r.decision(y)
    assert not a.summarize(rows, 3, timed=8)["recommend"]
