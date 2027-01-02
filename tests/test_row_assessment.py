"""The group is resampled once, even when it has two rows."""

from copy import deepcopy
import pytest
from research.row_choices.score import contrast, decisions, decision


def test_titles():
    x = contrast([0.5, 1, -1], ["a", "a", "b"])
    assert x["delta"] == pytest.approx(1 / 6)
    assert (x["groups"], x["items"], x["gains"], x["losses"]) == (2, 3, 2, 1)
    assert x["upper"] == 0.75 and x["lower"] == -1
    assert contrast([0.5, -1], ["a", "a"])["upper"] == -0.25


def test_both_gate():
    pairs = [
        dict(
            title=str(i),
            two=dict(original=1, both=0, digit_pair=0, all_four=0),
            four=dict(original=2, both=1, digit_pair=1, all_four=1),
        )
        for i in range(30)
    ]
    s = decisions(pairs)
    assert s["paired"]["both"]["lower"] == 1
    q = dict(
        replay=dict(same_both=250, two_verified=250, four_verified=250),
        articles=dict(en=s, zh=deepcopy(s)),
    )
    t = dict(
        physical={a: dict(answers=1536) for a in ("two", "four")},
        splits={
            lang: {
                x: dict(comparisons=dict(exact=dict(delta=-0.02)))
                for x in ("print", "typed")
            }
            for lang in ("en", "zh")
        },
    )
    assert all(decision(q, t).values())
    t["splits"]["en"]["typed"]["comparisons"]["exact"]["delta"] = -0.021
    q["articles"]["zh"]["paired"]["both"]["lower"] = 0
    q["replay"].update(four_verified=249, same_both=249)
    assert not any(decision(q, t).values())
