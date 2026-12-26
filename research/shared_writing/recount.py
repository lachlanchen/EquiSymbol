"""Validate the whole service comparison and reduce from the individual calls."""

from __future__ import annotations
from math import isclose
from statistics import median
import sys

from . import panel, study as s
from .study import c


def elapsed(row):
    assert row["wall_s"] > 0
    a, b = row["first"], row["last"]
    assert a["index"] == b["index"] == 0 and a["time_s"] <= b["time_s"]
    if (
        a.get("uuid")
        and a["uuid"] == b.get("uuid")
        and a["millijoules"] <= b["millijoules"]
    ):
        assert isclose(
            (b["millijoules"] - a["millijoules"]) / 1000,
            row["whole_board_j"],
            abs_tol=1e-9,
        )
    else:
        assert row["whole_board_j"] is None
    return row["wall_s"]


def fold(left, right):
    assert len(left) == len(right) == 4
    ordinary = median(left)
    recurrent = median(right)
    pairs = [a / b for a, b in zip(left, right, strict=True)]
    count = sum(q > 1 for q in pairs)
    return dict(
        ordinary=ordinary,
        compiled=recurrent,
        ratio=ordinary / recurrent,
        ratios=pairs,
        wins=count,
        passes=count >= 3 and recurrent < ordinary,
    )


def total(cases, observed, sessions):
    sequence = [(case.name, arm) for case in panel.PANEL for arm in panel.ARM]
    defaults = [r for r in cases if r["forced"] is None]
    changes = [r for r in cases if r["forced"] is not None]
    assert [(r["name"], r["arm"]) for r in defaults] == sequence
    assert [(r["name"], r["arm"]) for r in changes] == sequence[:3]
    assert len(defaults) == 36 and len(changes) == 3
    lookup = {}
    for item in cases:
        key = (item["name"], item["arm"])
        trial = item["answer"]
        record = trial["record"]
        result = item["analysis"]
        n = len(record["feedback"])
        assert result["decisions"] == len(record["boundaries"]) == n
        assert result["scalars"] == 151936 * n
        assert record["stop"] in ("cap", "close", "stop")
        assert trial["positions"] <= 6144
        assert {"decisions.eqg", "answer.eqg", "answer.png", "question.png"} <= trial[
            "files"
        ].keys()
        assert all(t > 0 for _, _, t in record["boundaries"])
        if item["forced"] is not None:
            assert n > 1 and record["feedback"][0] == ord(item["forced"]) - 33
            assert (
                record["feedback"][0] != lookup[key]["answer"]["record"]["feedback"][0]
            )
            assert item["analysis"]["logits"] != lookup[key]["analysis"]["logits"]
        else:
            lookup[key] = item
            if key[0] == "later":
                earlier = lookup[("train", key[1])]
                assert trial["reused"] == earlier["cache"].get("branch", 0)
            else:
                assert trial["reused"] == 0
    assert len(lookup) == 36
    keys = [(i, b) for i, order in enumerate(panel.ORDER) for b in order]
    assert len(sessions) == len(keys) == 8 and len(observed) == 288
    assert [(q["rep"], q["backend"]) for q in sessions] == keys
    assert [(q["rep"], q["backend"], q["name"], q["arm"]) for q in observed] == [
        (*k, *z) for k in keys for z in sequence
    ]
    by = {}
    for t in observed:
        assert t["wall_s"] > 0
        k = (t["name"], t["arm"])
        u = lookup[k]
        assert (
            t["decisions"] == u["analysis"]["decisions"]
            and t["stop"] == u["answer"]["record"]["stop"]
        )
        assert t["completed"] == u["cache"]["preserved"]
        expected = c.digest(c.orjson.dumps(u["answer"], option=c.orjson.OPT_SORT_KEYS))
        assert expected == t["hash"]
        by.setdefault((t["rep"], t["backend"]), []).append(t)
    times = {}
    joules = {}
    for p in sessions:
        k = p["rep"], p["backend"]
        times[k] = elapsed(p)
        joules[k] = p["whole_board_j"]
        assert sum(t["wall_s"] for t in by[k]) <= times[k] and len(by[k]) == 36

    def packed(data):
        return fold(*([data[i, b] for i in range(4)] for b in ("ordinary", "compiled")))

    def select(rows):
        groups = {k: [q for q in calls if rows(q)] for k, calls in by.items()}
        counts = {len(g) for g in groups.values()}
        assert len(counts) == 1
        count = counts.pop()
        return (
            dict(
                cases=count,
                **packed({k: sum(q["wall_s"] for q in g) for k, g in groups.items()}),
            )
            if count
            else dict(cases=0)
        )

    credit = packed(times)
    return dict(
        cases=len(sequence),
        calls=len(observed),
        scores=sum(q["analysis"]["scalars"] for q in cases),
        states=sum(q["cache"]["preserved"] for q in cases),
        natural_steps=sum(q["analysis"]["decisions"] for q in defaults),
        stops={
            k: sum(q["answer"]["record"]["stop"] == k for q in defaults)
            for k in ("cap", "stop", "close")
        },
        follow=sum(q["answer"]["reused"] > 0 for q in defaults),
        paired_s=credit,
        board_j=packed(joules) if all(joules.values()) else None,
        by_arm={k: select(lambda q: q["arm"] == k) for k in panel.ARM},
        by_decisions={
            f"{lo}-{hi}": select(lambda q: lo <= q["decisions"] <= hi)
            for lo, hi in ((1, 8), (9, 32), (33, 128))
        },
        faster=credit["passes"],
    )


def main(pin):
    t = s.begin("result")
    row = s.read("measured", pin)
    assert row["program"]["launches"] == 52 and row["program"]["scratch"] == 936 * 2**20
    assert row["checked"] == 288
    files = [s.A / "replies.jsonl.gz", s.A / "time.jsonl.gz"]
    cases, times = (
        list(c.consume(f, row[k]))
        for f, k in zip(files, ("cases", "times"), strict=True)
    )
    binding = s.bind(*files, s.R / "recount.py", s.R / "panel.py", s.path("measured"))
    durations = {k: elapsed(x) for k, x in row["intervals"].items()}
    out = total(cases, times, row["paired"])
    delta = out["paired_s"]["ordinary"] - out["paired_s"]["compiled"]
    print("comparison", out["paired_s"], flush=True)
    s.publish(
        "result",
        t,
        binding,
        measured=pin,
        verified=True,
        preparation_s=durations,
        amortization_panels=durations["prepare"] / delta if out["faster"] else None,
        **out,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
