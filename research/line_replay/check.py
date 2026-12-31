"""Independent join by original request, full export equality and paired costs."""

from collections import defaultdict
import math
import sys
import numpy as np
from research.quick_reading import result as old
from . import measure as p
from .measure import ARMS, ROOT, c, m, s


def estimate(rows):
    summary = {}
    ratios = {}
    index = np.random.Generator(np.random.PCG64(30270216)).integers(
        12, size=(10000, 12)
    )
    for name in ARMS:
        runs = [rows[rep, block, name] for rep in range(3) for block in range(12)]
        measured = [sum(v["ns"] for v in row["calls"]) for row in runs]
        assert all(0 < x <= row["wall"] for x, row in zip(measured, runs, strict=True))
        seconds = np.reshape(measured, (3, 12)) * 1e-9
        joules = np.reshape([row["board"]["joules"] for row in runs], (3, 12))
        values = {
            key: mat.sum(0) for key, mat in (("seconds", seconds), ("joules", joules))
        }
        if name == ARMS[0]:
            baseline = values
        else:
            ratios[name] = {
                key: old.ratio(baseline[key], a, index) for key, a in values.items()
            }
        dt = [v["ns"] for row in runs for v in row["calls"]]
        draw = [v["extract"] for row in runs for v in row["calls"] if "extract" in v]
        summary[name] = dict(
            n=len(dt),
            ms=(np.quantile(dt, [0.50, 0.95]) * 1e-6).tolist(),
            seconds=seconds.sum(1).mean().item(),
            each=seconds.sum(1).tolist(),
            joules=joules.sum(1).mean().item(),
            full_exports=len(draw),
            median_export_ms=float(np.median(draw) * 1e-6) if draw else None,
        )
    return dict(arms=summary, ratios=ratios)


def gate(matches, timing, active):
    fast = timing["ratios"]["graph"]
    exact = all(v["n"] and not v["disagreements"] for v in matches.values())
    return dict(
        stable=exact,
        qualified=bool(
            exact
            and active
            and fast["seconds"]["estimate"] >= 1.25
            and all(v["interval"][0] > 1 for v in fast.values())
        ),
    )


def ledger(qs):
    for k in ARMS:
        yield ("warm", -1, -1, k, qs["warm"])
    for rep in range(3):
        for j, block in enumerate(m.partition(qs, True)):
            for i in range(3):
                for kind in s.VIEWS:
                    yield kind, rep, j, ARMS[(i + j + rep) % 3], block[kind]


def main(pin):
    t, b = p.begin("result")
    score = ROOT / "measure.json"
    doc = c.read(score, pin)
    assert doc["bindings"] == b and doc["stage"] == "measure"
    b[str(score)] = pin
    assert doc["blocks"] == len(doc["turns"]) == 12 and doc["file"] == p.TABLE
    ref = s.old.read("lines", s.REFERENCE)
    original = {
        (r["part"], m.stamp(r["ref"])): m.project(r)
        for r in s.old.rows(ref, "lines.jsonl.gz")
    }
    qs, _ = m.original.queries(ref["render"])
    assert len(original) == 964
    previous = p.prior()
    assert previous["blocks"] == 12
    records = defaultdict(dict)
    origins = set()
    peak = 0
    for raw, addr in zip(
        c.consume(p.PRIVATE / p.TABLE, doc["sha"]), ledger(qs), strict=True
    ):
        kind, rep, j, name, items = addr
        assert (kind, rep, j, name) == tuple(
            raw[k] for k in ("view", "rep", "block", "arm")
        )
        assert (rep, j, name) not in records[kind]
        records[kind][rep, j, name] = raw
        start, stop = raw["board"]["boundary"]
        a, d = start["boards"][0], stop["boards"][0]
        assert a["uuid"] == d["uuid"] and a["id"] == d["id"] == 0
        origins.add(a["uuid"])
        assert math.isclose(
            (d["millijoules"] - a["millijoules"]) / 1000,
            raw["board"]["joules"],
            abs_tol=1e-9,
        )
        peak = max(peak, raw["board"]["allocated"])
        for item, q in zip(raw["calls"], items, strict=True):
            assert m.stamp(q) == item["call"] and item["ns"] > 0
            export = rep == 0 and item["details"] is not None
            assert ("cuts" in item) == ("extract" in item) == export
            if export:
                assert item["extract"] > 0 and len(item["cuts"]) == 64
    assert len(origins) == 1 and 0 < peak < 23 << 30
    comparisons = defaultdict(old.Check)
    for kind, rows in records.items():
        for (rep, j, name), raw in rows.items():
            for entry, current in zip(
                raw["calls"], rows[rep, j, "indexed"]["calls"], strict=True
            ):
                place = (kind, rep, j, entry["call"])
                assert entry["call"] == current["call"]
                comparisons[name + "_original"].add(
                    entry, original[kind, entry["call"]], place, True
                )
                if name != "indexed":
                    comparisons[name + "_current"].add(entry, current, place)
    for j, turns in enumerate(doc["turns"]):
        for name in ARMS:
            panels = [("original", previous["turns"][j]["indexed"])]
            if name != "indexed":
                panels.append(("current", turns["indexed"]))
            for key, other in panels:
                v = turns[name]
                for i in range(max(len(v), len(other))):
                    comparisons[name + "_turns_" + key].add(
                        v[i] if i < len(v) else dict(error="empty"),
                        other[i] if i < len(other) else dict(error="empty"),
                        (j, i),
                    )
    results = {k: vars(v) for k, v in comparisons.items()}
    timings = {kind: estimate(records[kind]) for kind in s.VIEWS}
    assert len(results) == 10 and all(doc["counts"][arm] == 2884 for arm in ARMS)
    for k, n in (("intact", 768), ("other", 192)):
        assert all(v["n"] == 3 * n for v in timings[k]["arms"].values())
    usage = doc["usage"]["graph"]
    valid = usage["rgb"] > 0 and usage["launches"] > 0 and 0 < usage["circuits"] <= 32
    p.finish(
        t,
        b,
        "result",
        measure=pin,
        comparisons=results,
        timing=timings,
        peak=peak,
        usage=usage,
        **gate(results, timings["intact"], valid),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
