import base64
from copy import deepcopy

import numpy as np
import torch
import pytest

from radial.stream_picture_check import pack
from radial import stream_visible_reply as m
from research.glyph_law.quotation import compare, emit, retention
from research.glyph_law import emit as other


def emission(lift=False):
    trace = [dict(verb=m.DRAW, offset=0, width=1)]
    if lift:
        trace.append(dict(verb=m.LIFT, begin=2, end=4, width=3))
    trace.append(dict(verb=m.HALT))
    png = pack(torch.zeros(1, 1, 256, dtype=torch.uint8))
    return dict(page="hash", trace=trace, answer="same", stop="eos", png=base64.b64encode(png).decode())


def test_prefix_protection_stops_before_first_return():
    a = emission(True)
    b = deepcopy(a)
    b["trace"][1]["begin"] = 1
    c = compare.invariant(a, b)
    assert c["prefix_equal"] and c["prior_lifts"] and not c["same_first_address"]
    b["png"] = base64.b64encode(pack(torch.ones(1, 1, 256, dtype=torch.uint8))).decode()
    assert not compare.invariant(a, b)["prefix_equal"]
    assert not compare.invariant(a, emission(False))["prefix_equal"]
    x = emission(False)
    y = deepcopy(x)
    y["trace"][0]["logp"] = -1.0
    stats = compare.invariant(x, y)
    assert stats["no_lift_identical_reply"] and not stats["no_lift_identical_record"]
    assert compare.invariant(None, x)["missing_call"]
    assert compare.invariant(x, dict(y, page="other"))["page_changed"]


def test_first_position_in_optical_coordinates():
    a = dict(trace=[dict(verb=m.LIFT, begin=6, end=6)])
    assert compare.first(None, 4, 0) == "no_action"
    assert compare.first(emission(), 4, 0) == "first_not_lift"
    assert compare.first(a, 5, 0) == "wrong_interval"
    assert compare.first(a, 6, 0) == "right_first_wrong_finish"
    assert compare.first(a, 6, 1) == "correct_first_and_reply"
    with pytest.raises(ValueError):
        compare.first(a, 4, 1)


def case_table(n):
    table = {a: {} for a in compare.ARMS}
    for arm in compare.ARMS:
        for r in range(n):
            family = table[arm][r] = {}
            for side in (0, 1):
                for mode in ("original", "pictures", "exchange"):
                    for blank in (0, 1):
                        correct = int(
                            (arm == "switch" and not blank) or (mode == "original" and side == 0)
                        )
                        family[side, mode, blank] = (
                            dict(exact=correct),
                            "correct" if correct else "other",
                        )
    return table


def test_together_and_strict_limits():
    rows = case_table(64)

    def sample():
        return np.random.Generator(np.random.PCG64(compare.SEED))

    summary = compare.group(rows, sample())
    assert summary["passed"]
    assert summary["arms"]["switch"]["intact"]["all_four"] == 64
    assert summary["contrasts"]["plain"]["bounds"] == [1.0, 1.0]
    assert summary["contrasts"]["shared"]["gains"] == 256
    for i in range(64):
        rows["switch"][i][0, "exchange", 0] = dict(exact=0), "other"
    report = compare.group(rows, sample())
    assert report["contrasts"]["blank"]["bounds"] == [0.75, 0.75]
    assert not report["checks"]["majority"] and not report["checks"]["all_four"]
    assert not report["passed"]


def test_original_conditions_are_disjoint():
    assert not set(emit.d.ARMS) & set(other.COHORTS[emit.TASK])
    assert emit.DEST == retention.PUBLIC
    assert sorted(emit.suites(emit.TASK)) == ["exam", "illustrated", "questions", "search", "transfer"]
    assert len(set(retention.ARMS)) == 6 and tuple(retention.d.ARMS) == ("plain", "switch")
