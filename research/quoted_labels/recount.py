"""Repeat the contrasts with explicit question transitions and page histograms."""

from collections import Counter
import sys
import numpy as np
from research.visual_dialogue import common as c
from . import study as s, grade


def interval(x):
    assert len(x) == 16
    v = np.array(x, dtype=int).reshape(8, 2).sum(1)
    draws = np.random.default_rng(1200692).choice(v, size=(10000, 8)).sum(1)
    f = np.bincount(draws + 16, minlength=33)
    sorted_values = np.repeat(np.arange(-16, 17), f) / 16

    def at(p):
        i = int(p)
        return float(
            sorted_values[i] + (sorted_values[i + 1] - sorted_values[i]) * (p - i)
        )

    return at(0.025 * 9999), at(0.975 * 9999)


def main(pin):
    start = s.begin("recount")
    r = s.read("result", pin)
    closed, votes, records, truth, before = grade.inputs(r["mask"], r["ballot"])
    rows = list(c.consume(s.LEDGER, r["rows"]))
    tab = {(x["rank"], x["i"]): x for x in rows}
    assert (
        len(tab) == len(rows) == 32 and sum(map(lambda q: len(q["arms"]), rows)) == 96
    )
    all_counts = {(p, k): Counter() for p in grade.LABELS for k in s.ARMS}
    for n, (row, i, previous, new, keys) in enumerate(records):
        whole = previous["selected"]
        have = whole is not None
        ordered = bool(
            have
            and whole["stop"] == "stop"
            and previous["sheet"] == row["supplied"]
            and whole["marks"]
            == (
                truth[n // 2]["marks"]
                if not i
                else list(reversed(truth[n // 2]["marks"]))
            )
        )
        for k in s.ARMS:
            rec = (
                (previous if k == "previous" else new["replies"][k])["words"]["record"]
                if have
                else None
            )
            stopped = bool(have and whole["stop"] == "stop" and rec["stop"] in c.STOP)
            totals = all_counts[row["pool"], k]
            totals.update(
                {
                    "n": 1,
                    "natural": int(stopped),
                    "exact_pictures": int(ordered),
                    "long_exact": int(
                        ordered
                        and stopped
                        and len([t for t in rec["text"] or "" if t.isalpha()]) >= 8
                    ),
                }
            )
            if not keys:
                continue
            item = tab[row["rank"], i]
            a = item["arms"][k]
            assert (
                item["ordered"] == ordered
                and item["earlier"] == before[n // 2]["turns"][i]["first"]["meaning"]
            )
            label = votes[keys[k]]["grade"]
            assert (
                a["key"] == keys[k]
                and a["grade"] == label.split("-")[0]
                and a["natural"] == stopped
            )
            assert a["prose"] == (stopped and label.endswith("-yes"))
            assert a["whole"] == (ordered and stopped and label.startswith("whole-"))
    checks = []
    for pool in grade.LABELS:
        g = r["pools"][pool]
        subset = sorted(
            [x for x in rows if x["pool"] == pool], key=lambda x: (x["index"], x["i"])
        )
        assert len(subset) == 16
        assert g["earlier_disagreements"] == sum(
            x["earlier"] != x["arms"]["previous"]["grade"] for x in subset
        )
        for k in s.ARMS:
            assert all_counts[pool, k] == Counter(r["counts"][pool][k])
            for score in ("natural", "content", "whole", "prose"):
                assert sum(x["arms"][k][score] for x in subset) == g["arms"][k][score]
        for score in ("whole", "prose"):
            v = [
                int(x["arms"]["caption"][score]) - int(x["arms"]["blank"][score])
                for x in subset
            ]
            h = g["contrast"][score]
            assert (h["gains"], h["losses"]) == (v.count(1), v.count(-1))
            assert np.allclose(
                interval(v), [h["lower"], h["upper"]], atol=1e-14, rtol=0
            )
        ok = (
            g["contrast"]["whole"]["losses"] == 0
            and g["contrast"]["prose"]["lower"] > 0
        )
        assert ok == g["accepted"]
        checks.append(ok)
    assert r["accepted"] == all(checks)
    s.publish(
        "recount",
        start,
        r["bindings"] | s.bind(s.R / "recount.py", s.path("result")),
        result=pin,
        issued=len(records),
        cards=len(votes),
        conditions=96,
        intervals=4,
        passed=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
