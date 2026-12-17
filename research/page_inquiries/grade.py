"""Keep conditional accuracy separate from memory, pass throughput and first response."""

from __future__ import annotations

from itertools import product
from time import perf_counter
from zipfile import ZipFile
import sys

import numpy as np

from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, write, sha
from research.visual_reading.replay import check_span
from research.evidence_geometry import selection, emit, analysis as a, requests as q
from research.glyph_law.inputs import bounds, receipt
from . import runtime as m, observe as obs, generator as gen

OUT = m.PUBLIC / "result.json"
MARKS = m.PRIVATE / "scores.gz"
ACTORS = (*m.ARM, "qwen")


def energy(x):
    a, b = x["energy"][-2:]
    p, r = (i["boards"][0] for i in (a, b))
    assert p["uuid"] == r["uuid"] and b["time"] > a["time"]
    return dict(
        device=r["uuid"],
        seconds=b["time"] - a["time"],
        joules=(r["millijoules"] - p["millijoules"]) / 1000,
    )


def times(rows, samples, pool, view):
    take = {i for i, x in enumerate(rows) if x["key"] in pool and x["format"] == view and x["clock"]}
    group = [x for x in samples if x["index"] in take]
    assert len(take) == q.TAKE * len(pool) and len(group) == 3 * len(take)

    def dist(k):
        values = np.array([x["ns"][k] for x in group], np.int64)
        assert values.min() > 0
        passes = [sum(x["ns"][k] for x in group if x["sweep"] == j) / 1e9 for j in range(3)]
        return dict(
            ms=float(np.median(values) * 1e-6),
            p95_ms=float(np.percentile(values, 95) * 1e-6),
            passes=passes,
            median_pass_seconds=float(np.median(passes)),
        )

    return dict(
        sessions=len(take),
        verified=sum(x["verified"] for x in group),
        **{k: dist(k) for k in ("first", "second", "total")},
    )


def confirm(method, rows, sweeps, docs, reader):
    assert len(rows) == 2 * len(docs)
    for row, meta in zip(rows, obs.groups(docs, reader), strict=True):
        assert row == meta | {
            k: row[k]
            for k in ("ns", "memory", "replies", "identical" if method == "qwen" else "comparison")
        }
        assert len(row["replies"]) == 2
    for (s, i), v in zip(q.sweeps(rows), sweeps, strict=True):
        assert (v["sweep"], v["index"]) == (s, i)
        assert v["verified"] == (v["change"] is None)
    for item in (*rows, *sweeps):
        x = item["ns"]
        assert x["first"] > 0 and x["second"] > 0 and x["total"] == x["first"] + x["second"]
    return dict(
        bilingual={v: times(rows, sweeps, q.r.BILINGUAL, v) for v in q.r.VIEWS},
        all={v: times(rows, sweeps, q.r.NAMES, v) for v in q.r.VIEWS},
        by_source={k: {v: times(rows, sweeps, [k], v) for v in q.r.VIEWS} for k in q.r.NAMES},
    )


def native(kind, x, docs, old, archive):
    _, folder = obs.files(kind)
    a, b, c = obs.FILES
    rows = list(load_rows(folder / a, x["files"][a]))
    sweeps = list(load_rows(folder / b, x["files"][b]))
    with ZipFile(folder / c) as z:
        used = set()

        def get(side, category, key):
            if key is None:
                return None
            if side:
                used.add(key)
            raw = (z if side else archive[category]).read(key)
            assert m.digest(raw) == key
            return raw

        for row in rows + [v["change"] for v in sweeps if not v["verified"]]:
            assert row["comparison"] == [
                obs.traces.equivalent(old[row["id"], row["format"], j], y, get)
                for j, y in enumerate(row["replies"])
            ]
        assert len(used) == len(z.namelist()) and used == set(z.namelist())
    assert obs.tally(rows) == x["comparisons"]
    assert len(rows) == x["sessions"] and len(sweeps) == x["timed"]
    assert x["repeat"] == sum(s["verified"] for s in sweeps)
    return confirm(kind, rows, sweeps, docs, x["bindings"]["arm"])


def comparator(x, docs, prior):
    rows = list(load_rows(gen.SESSIONS, x["sessions"]))
    sweeps = list(load_rows(gen.TIMES, x["samples"]))
    assert x["count"] == len(rows) and x["timed"] == len(sweeps)
    assert x["repeat"] == sum(s["verified"] for s in sweeps)
    proc = gen.prep.processor()
    look = gen.old_rows(prior)
    for row in rows + [v["change"] for v in sweeps if not v["verified"]]:
        originals = [look[row["id"], row["format"], j] for j in (0, 1)]
        assert row["identical"] == gen.match(originals, row["replies"])
        for y in row["replies"]:
            assert y == gen.primary.decode(proc, y["ids"], x["parameters"]["stops"])
    assert x["independent_agreement"] == [sum(row["identical"][j] for row in rows) for j in (0, 1)]
    return confirm("qwen", rows, sweeps, docs, "qwen"), {(r["id"], r["format"]): r for r in rows}


def score(previous, docs, outcomes, prior, nominee, names):
    r = q.r
    assert sha(r.OUT) == read(q.OUT)["bindings"]["selection"] and sha(r.Y) == read(r.OUT)["targets"]
    targets = {d["id"]: d for d in read(r.Y)}
    records = list(load_rows(selection.ledger("fresh"), previous["ledger"]))
    lookup = gen.old_rows(prior)
    assert len(records) == previous["articles"]
    # Recompute both sets from the original texts, including the true stop decision.
    by_slot = []
    for doc, entry in zip(docs, records, strict=True):
        k = doc["id"]
        assert k == entry["id"] and doc["key"] == entry["key"] == targets[k]["key"]
        for v, j in product(r.VIEWS, [0, 1]):
            y = entry["scores"]["qwen-" + v][j]
            native = entry["scores"][nominee + "-" + v][j]
            args = (doc["passage"], targets[k]["targets"][j])
            old = check_span(lookup[k, v, j], *args)
            assert y == old | dict(slot=j, timing=y["timing"])
            new = check_span(outcomes[k, v]["replies"][j], *args)
            entry["scores"]["qwen-" + v][j] = new | dict(slot=j, timing=[])
            by_slot.append(
                dict(
                    key=doc["key"],
                    format=v,
                    slot=j,
                    individual=int(old["exact"]),
                    cached=int(new["exact"]),
                    exact=int(native["exact"]),
                    spelling=int(native["spelling"]),
                    changed=int(not outcomes[k, v]["identical"][j]),
                )
            )
    stats = a.estimate(records, names, fresh=True)

    def group(keys):
        summary = {}
        for v, j in product(r.VIEWS, [0, 1]):
            rows = [x for x in by_slot if x["key"] in keys and x["format"] == v and x["slot"] == j]
            summary[f"{v}-{j}"] = dict(
                n=len(rows),
                **{
                    k: sum(x[k] for x in rows)
                    for k in ("individual", "cached", "exact", "spelling", "changed")
                },
            )
        return summary

    return stats, dict(bilingual=group(r.BILINGUAL), sources={k: group([k]) for k in r.NAMES}), records


def decide(stats, clock, receipts):
    valid = all(r["timed"] == r["repeat"] > 0 for r in receipts.values())
    parity = all(
        receipts[k]["comparisons"]["equivalent"] == receipts[k]["comparisons"]["calls"] == 1428
        for k in m.ARM
    )
    uuids = {reading["boards"][0]["uuid"] for x in receipts.values() for reading in x["energy"]}
    device = next(iter(uuids)) if len(uuids) == 1 else None
    assert all(len(reading["boards"]) == 1 for x in receipts.values() for reading in x["energy"])
    sizes = [receipts[k]["inventory"]["total"] for k in m.ARM]
    assert sizes[0] == sizes[1] == sizes[2] and receipts["qwen"]["parameters"]["learned"] == 2127532032
    n = sizes[0]
    nominee = receipts["retained"]["bindings"]["arm"]
    gates = {}
    for v in q.r.VIEWS:

        def ratio(method, label, k="median_pass_seconds"):
            ref = clock[method]["bilingual"][v][label][k]
            us = clock["retained"]["bilingual"][v][label][k]
            return ref / us

        gates[v] = dict(
            saving={k: 1 - 1 / ratio(k, "total") for k in ("serial", "open")},
            speed={
                k: {
                    label: {
                        metric: ratio(k, label, metric)
                        for metric in ("median_pass_seconds", "ms", "p95_ms")
                    }
                    for label in ("first", "second", "total")
                }
                for k in ("serial", "open", "qwen")
            },
            sees_image=stats["macro"]["bilingual"][f"sensitivity-qwen-{v}:exact"]["interval"][0],
            sees_question=stats["macro"]["bilingual"][f"sensitivity-{nominee}-{v}:exact"]["interval"][0],
            spelling={
                k: stats["collections"][k]["rates"][f"vs-qwen-{nominee}-{v}:spelling"]["interval"][0]
                for k in q.r.BILINGUAL
            },
        )
    coverage = all(stats["collections"][k]["n"] >= q.r.MIN[k] for k in q.r.BILINGUAL)
    quality = (
        parity
        and coverage
        and all(
            x["sees_image"] > 0 and x["sees_question"] > 0 and min(x["spelling"].values()) >= -0.03
            for x in gates.values()
        )
    )
    faster = (
        parity
        and valid
        and device is not None
        and all(
            min(x["speed"][k]["total"]["median_pass_seconds"] for k in ("serial", "open")) >= 1.25
            for x in gates.values()
        )
    )
    fast = all(x["speed"]["qwen"]["total"]["median_pass_seconds"] >= 100 for x in gates.values())
    return dict(
        views=gates,
        same_device=device,
        coverage=coverage,
        unchanged=parity,
        repeatable=valid,
        entries=n,
        comparator_entries=2127532032,
        ratio=2127532032 / n,
        quality=quality,
        saving=faster,
        nominee=nominee,
        time_threshold=fast,
        matched_hundredfold=bool(faster and quality and n <= 21275320 and fast),
    )


def main(serial, opened, retained, generator):
    from contextlib import ExitStack
    import cv2

    t = perf_counter()
    c = bounds(8, False)
    cv2.setNumThreads(1)
    assert __debug__ and not OUT.exists() and not MARKS.exists()
    pins = dict(zip(ACTORS, (serial, opened, retained, generator), strict=True))
    rec = {k: obs.check(k, pins[k]) for k in m.ARM}
    x = gen.checked(generator)
    b = x["bindings"]
    assert len({m.fingerprint(y["bindings"] | dict(kind=None)) for y in rec.values()}) == 1
    binding = rec["retained"]["bindings"]
    assert binding["native"] == b["native"] and binding["plan"] == b["requests"]
    arm = binding["arm"]
    previous = read(selection.RESULT)
    assert previous["selection"]["cost_model"] == arm
    _, docs = q.inputs(b["requests"])
    old = obs.prior(b["native"], docs, arm)
    with ExitStack() as stack:
        archive = {
            k: stack.enter_context(ZipFile(emit.archive("fresh", k))) for k in ("answers", "crops")
        }
        clock = {k: native(k, rec[k], docs, old, archive) for k in m.ARM}
    _, predictions, _ = gen.g.check(b["prior"])
    clock["qwen"], outcomes = comparator(x, docs, predictions)
    rec["qwen"] = x
    systems = emit.closed("fresh", b["native"])
    names = tuple(systems["models"])
    stats, accuracy, records = score(previous, docs, outcomes, predictions, arm, names)
    decision = decide(stats, clock, rec)
    if x["independent_agreement"] == [714, 714]:
        assert stats == previous["stats"]
    ledger = save_rows(MARKS, records)
    assert list(load_rows(MARKS, ledger)) == records
    price = receipt(c, t)
    assert price["seconds"] < 5400 and not price["swap_bytes"]
    write(
        OUT,
        dict(
            bindings=pins,
            code=sha(__file__),
            original=b["original"],
            decision=decision,
            timing=clock,
            energy={k: energy(v) for k, v in rec.items()},
            first_and_second=accuracy,
            verified_parity=decision["unchanged"],
            conditional_on_original_native=stats,
            ledger=ledger,
            cost=price,
        ),
    )
    print(
        "terminal",
        decision["unchanged"],
        decision["quality"],
        decision["matched_hundredfold"],
        sha(OUT),
        flush=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
