"""A family succeeds only when *all four* free replies satisfy the strict rule."""

from copy import deepcopy
import pytest
from research.drawing_order import result as r, interpret


def test_reversal_costs_one_whole_family():
    row = [
        dict(
            family=i,
            split="dev" if i < 37 else "test",
            grades={"plan": {"strict": j != 3 or i != 0}, "bag": {"strict": True}},
        )
        for i in range(128)
        for j in range(4)
    ]
    summary = r.compare(row, "strict", ["plan", "bag"], [("plan", "bag")], 617351, True)
    assert summary["totals"] == dict(plan=127, bag=128)
    change = summary["contrasts"]["plan-bag"]
    assert change["losses"] == 1 and change["difference"] == -1 / 128 and change["interval"][1] == 0
    row[4]["family"] = 0
    with pytest.raises(AssertionError):
        r.compare(row, "strict", ["plan", "bag"], [("plan", "bag")], 617351, True)


def test_archive_replay_has_no_silent_substitution():
    prior = dict(family=10, question="a", grades={"combined": {"hash": "x"}, "first": {"hash": "x"}})
    details = dict(family=10, grades={"combined": {"hash": "x"}, "plan": {"hash": "y"}})
    s = deepcopy(details)
    interpret.merge({"question": "a"}, prior, s)
    assert set(s["grades"]) == {"combined", "first", "plan"}
    with pytest.raises(AssertionError):
        interpret.merge({"question": "b"}, prior, details)
    details["grades"]["combined"]["hash"] = "y"
    with pytest.raises(AssertionError):
        interpret.merge({"question": "a"}, prior, details)


def test_no_promote_on_one_loss_and_no_zero_credit():
    target = {a: 80 for a in r.t.ARMS}
    intervals = {
        a + "-" + b: dict(interval=[0.01, 0.05])
        for a in r.t.ARMS
        for b in ("combined", "rehearse", "optical", "bag", "full", "guided")
    }
    rates = dict(n=100, totals=target, contrasts=intervals)
    summary = {
        w: {
            layout: {name: deepcopy(rates) for name in ("dev", "test", "primary")} for layout in r.LAYOUT
        }
        for w in ("original", "rewritten")
    }
    assert r.credit(summary, rates, {"opened": rates})["choice"] == "rehearse"
    p = summary["rewritten"]["substitute"]
    p["primary"]["contrasts"]["plan-bag"]["interval"] = [0, 0.05]
    p["test"]["totals"]["rehearse"] = 79
    p["test"]["contrasts"]["plan-full"]["interval"] = [-0.05, 0.1]
    intervals["optical-combined"]["interval"] = [-0.02, 0.1]
    d = r.credit(summary, rates, {"opened": rates})
    assert d["choice"] == "optical" and not d["order"] and d["predictive"]
