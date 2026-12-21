import numpy as np
import pytest
from collections import defaultdict
from research.local_illustrations import assess as a, recount as b


def test_subject_and_formula():
    ref = dict(title="人", present=True, reverse=True)
    answer = dict(
        decision={"name": "人"},
        status="opened",
        direction={"reverse": True},
        general=True,
        reply=dict(marks=["A", "B"], stop="stop"),
    )
    assert a.grade(answer, ref, ["B", "A"])["correct"]
    assert not a.grade(answer, ref, ["A", "B"])["correct"]
    assert not a.grade(answer | dict(decision={"name": "夭"}), ref, ["B", "A"])[
        "correct"
    ]
    ref["present"] = False
    answer["reply"] = None
    answer["status"] = "missing"
    assert a.grade(answer, ref, [])["correct"]
    assert not a.grade(answer | dict(status="unreadable"), ref, [])["correct"]


def test_complete_pairs_and_partial_latency():
    panel = defaultdict(list)
    times = defaultdict(lambda: np.zeros(3))
    rows = []
    rng = np.random.default_rng(23)
    n = 24
    for i in range(8 * n):
        j = i % n
        arm = {}
        tag = i // n
        lang = ["en", "zh"][tag % 2]
        present = tag < 4
        domain = dict(language=lang, present=present)
        flags = {}
        for k, key in enumerate(a.ARMS):
            name = bool(rng.random() > 0.08)
            show = bool(present or rng.random() > 0.97)
            hit = name and (show == present) and (not present or rng.random() > 0.1)
            t = rng.random() + 0.25
            if i < 128:
                times[j][k] += t
            arm[key] = dict(
                computed=show,
                seconds=t if key != "joint" or i < 128 else None,
                name=name,
                correct=hit,
                illustrated=show,
            )
            flags[key] = (name, hit, show)
        rows.append(
            dict(pair=j, index=i, reverse=bool((tag // 2) % 2), arms=arm, **domain)
        )
        panel[j].append(dict(**domain, **flags))
    d = a.draw(n, 500)
    pairing = a.groups(rows)
    report = {k: a.effects(pairing, d, k) for k in a.ARMS}
    assert b.check(panel, report, 500) == 63
    report["local"]["en"]["accuracy"]["count"] += 1
    with pytest.raises(AssertionError):
        b.check(panel, report, 500)
    out = a.speed(rows, 500)
    assert out["partial"] == n
    b.time_check(times, out, 500)
    out["joint"]["seconds"] += 1
    with pytest.raises(AssertionError):
        b.time_check(times, out, 500)


def test_strict_limits():
    quality = dict(
        available=dict(rate=0.75, interval=[-0.019, 0]),
        declines=dict(rate=0.75, interval=[0, 0.02]),
        false_illustrations=dict(rate=0.05),
    )
    checks = dict(
        deferred=dict(
            identical_visible=512, calls=512, matched_visible=128, language_calls=500
        ),
        joint=dict(identical_visible=128),
    )
    timing = {k: dict(speedup=False) for k in ("local", "deferred")}

    def test(n):
        return a.decision(
            dict(local=dict(all=quality)), timing, checks, dict(local=100, joint=n)
        )

    assert test(10001)["local_replacement"] and test(10001)["deferred_equivalent"]
    assert not test(10000)["local_replacement"]
    quality["available"]["interval"][0] = -0.02
    assert not test(10001)["local_replacement"]
    checks["deferred"]["matched_visible"] -= 1
    assert not test(10001)["deferred_equivalent"]
