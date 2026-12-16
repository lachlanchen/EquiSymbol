"""Test page pairing, view dependence, the retention floor and the original evaluator ABI."""

import numpy as np
from research.reading_transfer import stats, emit
from research.visual_reading import emit as base, requests
from research.reading_transfer import train


def rows(a, b, c):
    def response(status, j):
        return dict(
            slot=j,
            exact=bool(status),
            strict=bool(status),
            spelling=bool(status),
            both_criteria=bool(status),
            failed=None,
            reachable=True,
            holes=0,
            sites=[int(status)],
            unique=True,
            eos=True,
            empty=False,
            unsupported=False,
            on_page=True,
        )

    def score(flags):
        return [response(v, j) for j, v in enumerate(flags)]

    def system(flags):
        out = {}
        for key in ("glyph", "joint-clean", "joint-jpeg"):
            out[key] = score(flags)
            out[key + "-erased"] = score((0, 0))
        for k in ("qwen-question", "qwen-clean", "qwen-jpeg"):
            out[k] = score((0, 0) if k == "qwen-question" else (1, 0))
        return out

    return [
        dict(
            key=k,
            systems={arm: system(pair) for arm, pair in zip(stats.SYSTEMS, (a, b, c), strict=True)},
        )
        for k in stats.r.NAMES
        for i in range(4)
    ]


def test_paired_view_rates():
    data = rows((0, 0), (1, 0), (1, 1))
    for row in data:
        one = row["systems"]["ordinary"]
        row["systems"]["interaction"]["joint-jpeg"] = one["joint-jpeg"]
    info = stats.bootstrap(data, 100)
    assert info["macro"]["rates"]["interaction"]["print-both"] == dict(value=0.5, interval=[0.5, 0.5])
    assert info["macro"]["rates"]["interaction"]["print"]["value"] == 0.75
    assert stats.decide(info)["preferred"] == "interaction"


def test_no_win_by_answer_rate_alone():
    data = rows((0, 0), (1, 0), (0, 1))
    assert stats.decide(stats.bootstrap(data, 100))["preferred"] == "original"
    data = rows((1, 0), (1, 1), (1, 1))
    assert stats.decide(stats.bootstrap(data, 100))["preferred"] == "ordinary"
    for row in data:
        for arm in stats.ARMS:
            s = row["systems"][arm]
            s["joint-jpeg-erased"] = s["joint-jpeg"]
    assert stats.decide(stats.bootstrap(data, 100))["preferred"] == "original"


def test_floor_one_collection():
    data = rows((1, 0), (1, 0), (1, 1))
    for row in data:
        if row["key"] == stats.r.NAMES[0]:
            for v in stats.r.VIEWS:
                s = row["systems"]["interaction"]
                s["joint-" + v] = s["joint-" + v + "-erased"]
    check = stats.decide(stats.bootstrap(data, 100))
    assert check["preferred"] == "original" and check["comparisons"]["interaction/ordinary"]["paired"]


def test_same_both_questions_paired_resampling():
    data = rows((0, 0), (1, 0), (1, 1))
    # Whether both questions are correct varies sharply across families, but
    # the mean of clean and compressed is exactly 1/2 within each document.
    for j, row in enumerate(data):
        s = row["systems"]["interaction"]
        v = stats.r.VIEWS[j % 2]
        s["joint-" + v] = s["joint-" + v + "-erased"]
    result = stats.bootstrap(data, 100)
    assert result["macro"]["rates"]["interaction"]["print-both"]["interval"] == [0.5, 0.5]
    assert np.ptp(result["macro"]["rates"]["interaction"]["clean-both"]["interval"]) > 0


def test_old_schedule_compatibility():
    pages = [dict(key=k, id=i, questions=("A", "B")) for k in stats.r.NAMES for i in range(128)]
    metadata = [dict(clean="png", jpeg="jpeg") for d in pages]
    plan = emit.study("ordinary")
    calls = list(base.work(plan, pages, metadata, "joint"))
    assert len(calls) == 6144 and len(list(requests.sweeps(calls))) == 768
    assert len([x for x in calls if x["format"] == "glyph"]) == 2048
    assert calls == list(base.work(emit.study("interaction"), pages, metadata, "joint"))


def test_trial_budget():
    assert train.budget(2250, [1.0] * 128)["traversals"] == 2
    assert train.budget(4500, [0.5, 1.5])["traversals"] == 1
    assert train.budget(4501, [1.0, 1.0])["traversals"] == 0
