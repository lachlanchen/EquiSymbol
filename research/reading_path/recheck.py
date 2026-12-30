"""Preserve the exact test and measure arithmetic variability separately."""

from collections import defaultdict
import cProfile
import math
import torch
from .trace import (
    BASE,
    PRIVATE,
    FOLDER,
    FILE,
    q,
    old,
    c,
    configure,
    stats,
    functions,
    timed_call,
    evidence,
)

PLAN = "0752feb9cabbece65ee32ec9cb1a9d2690d1107f291716cc0d13651404e1c55d"
TOLERANCE = 0.00001


def check(row, expected):
    a, b = evidence(row), evidence(expected)
    x, y = a.pop("probability"), b.pop("probability")
    if a != b:
        raise ValueError(
            "Material difference in " + str([k for k in a if a[k] != b[k]])
        )
    if x is None and y is None:
        return 0.0
    if x is None or y is None or not (0 <= x <= 1 and 0 <= y <= 1):
        raise ValueError("Missing or invalid probability")
    delta = abs(x - y)
    if not math.isfinite(delta) or delta > TOLERANCE:
        raise ValueError(f"Probability difference {delta}")
    return delta


def original_variation():
    source = old.read("gpu", FILE)
    rows = defaultdict(dict)
    for group in c.consume(old.W / source["file"], source["sha"]):
        if group["arm"] == "indexed" and group["view"] in old.VIEWS:
            for call in group["calls"]:
                item = rows[call["call"]]
                assert group["rep"] not in item
                item[group["rep"]] = call
    assert len(rows) == 960 and all(set(v) == {0, 1, 2} for v in rows.values())
    drift = [max(check(item[i], item[0]) for i in (1, 2)) for item in rows.values()]
    return dict(
        records=len(rows), changed=sum(d > 0 for d in drift), maximum=max(drift)
    )


def verify(row, saved, control):
    actual = q.replay(saved, False)
    d = check(actual, control[q.stamp(row)])
    return dict(difference=d, exact=d == 0, digest=q.stamp(evidence(actual)))


def main():
    t, bind, tasks, data, control = configure("recheck.json")
    bind.update(
        c.pins(
            [
                c.check(BASE / "repetition.md", PLAN),
                FOLDER / "recheck.py",
                old.A / "protocol.md",
            ]
        )
    )
    old_spread = original_variation()
    chosen = q.partition(tasks, True)[0]["intact"]
    assert len(chosen) == 64 and len(tasks["warm"]) == 4
    core, base = q.images.native("cuda:0", True)
    reader = q.Reader(core, base.sensor, indexed=True)
    q.run(tasks["warm"], data, reader, True, extract=False)
    timing = {}
    prof = cProfile.Profile()
    rows = {}
    for part in ("whole", "split", "profile"):
        readings = []
        for row in chosen:
            saved, times = timed_call(
                reader,
                data[row["page"]],
                data[row["question"]],
                part == "split",
                prof if part == "profile" else None,
            )
            readings.append(
                dict(request=q.stamp(row), ns=times, **verify(row, saved, control))
            )
        rows[part] = readings
        if part == "split":
            valid = [r["ns"] for r in readings if len(r["ns"]) == 4]
            assert valid
            timing[part] = {
                k: stats(list(v))
                for k, v in zip(
                    ["page", "question", "reader", "return"], zip(*valid), strict=True
                )
            }
        timing[part + "_total"] = stats([sum(r["ns"]) for r in readings])
        print(part, len(readings), timing[part + "_total"]["sum_ns"] * 1e-9, flush=True)
    pin = c.rows(PRIVATE / "recheck.jsonl.gz", [rows])
    peak = torch.cuda.max_memory_allocated()
    cost = c.cost(t)
    assert cost["memory.swap.peak"] == "0" and peak < 22 << 30 and cost["wall_s"] < 1200
    c.verify(bind)
    print(
        "terminal",
        c.save(
            BASE / "recheck.json",
            dict(
                bindings=bind,
                prior=old_spread,
                tolerance=TOLERANCE,
                exact=sum(x["exact"] for batch in rows.values() for x in batch),
                maximum=max(x["difference"] for batch in rows.values() for x in batch),
                queries=len(chosen),
                verified=3 * len(chosen),
                timing=timing,
                profile=functions(prof),
                raw=pin,
                peak=peak,
                cost=cost,
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
