"""Independent scalar matching, grouped bootstrap and deletion of each work."""

from __future__ import annotations
from collections import Counter
import sys
import time
import numpy as np
from research.stream_regions_material import inputs, TARGET
from research.grade_stream_regions import PUBLIC, SEAL, OUT, SCORES, archive
from research.check_stream_region_threshold import ADDITION, CONTROL
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import write, read, sha
from research.stream_exam_kit import load_rows

METHODS = ["regions", "contrast", "check", "baseline", "next"]
PIN = "bf1f267aae8e5ad4d6e25b8856b36da8cd501054e008045e965895079f8034db"


def pairs(adj):
    taken = {}

    def extend(i, seen):
        for j, ok in enumerate(adj[i]):
            if not ok or j in seen:
                continue
            seen.add(j)
            if j not in taken or extend(taken[j], seen):
                taken[j] = i
                return True
        return False

    return sum(extend(i, set()) for i in range(len(adj)))


def measure(boxes, truth, paper):
    def area(b):
        left, t, r, d = b
        return max(r - left, 0) * max(d - t, 0)

    def strokes(b):
        left, t, r, d = b
        return int(paper[t:d, left:r].sum()) if area(b) else 0

    a = []
    b = []
    ink = [strokes(z) for z in boxes]
    for g in truth:
        a.append([])
        b.append([])
        true = strokes(g)
        for j, z in enumerate(boxes):
            overlap = tuple(f(x, y) for f, x, y in zip((max, max, min, min), g, z, strict=True))
            shared = strokes(overlap)
            a[-1].append(3 * area(overlap) >= area(z) + area(g))
            b[-1].append(shared > 0 and shared / true >= 0.95 and shared / ink[j] >= 0.9)
    found = pairs(a)
    return dict(
        tp=found,
        fp=len(boxes) - found,
        fn=len(truth) - found,
        clean=pairs(b),
        pred=len(boxes),
        exact_order=len(truth) == len(boxes) and all(row[i] for i, row in enumerate(a)),
    )


def stats(records, expected):
    books = sorted({r["group"] for r in records})
    sums = np.zeros((len(books), len(METHODS), 2), dtype="i8")
    for r in records:
        for j, k in enumerate(METHODS):
            z = r["arms"][k]
            sums[books.index(r["group"]), j] += (2 * z["tp"], z["pred"] + r["total"])

    def ratios(data):
        return data[..., 0] / data[..., 1]

    idx = np.random.default_rng(20261229).integers(len(books), size=(10000, len(books)))
    sampled = np.bincount(
        (idx + np.arange(10000)[:, None] * len(books)).ravel(), minlength=10000 * len(books)
    ).reshape(-1, len(books))
    score = ratios((sampled @ sums.reshape(len(books), -1)).reshape(len(sampled), len(METHODS), 2))
    for j, a in enumerate(METHODS):
        assert expected["arms"][a]["f1"] == ratios(sums.sum(0))[j]
        for v, slot in [(score[:, j], "intervals")] + (
            [(score[:, 0] - score[:, j], "paired")] if j else []
        ):
            assert np.max(np.abs(np.percentile(v, [2.5, 97.5]) - expected[slot][a])) < 1e-12
    omit = ratios(sums.sum(0)[None] - sums)
    return dict(
        without={b: dict(zip(METHODS, q)) for b, q in zip(books, omit, strict=True)},
        minimum_gain=(omit[:, 0] - omit[:, 1]).min(),
    )


def main(pin):
    start = time.perf_counter()
    cg = cpu()
    out = PUBLIC / "replay.json"
    if out.exists() or pin != PIN or sha(OUT) != pin:
        raise ValueError("published score required")
    h = read(OUT)
    assert sha(SEAL) == h["frozen"] and sha(ADDITION) == h["threshold_check"]
    freeze = read(SEAL)
    allrows = list(load_rows(SCORES, h["joins"]))
    gold = read(TARGET)
    raw = list(load_rows(archive("outside"), freeze["files"]["outside"]))
    baseline = list(load_rows(CONTROL, read(ADDITION)["file"]))
    # Score-ledger ordering is grouped by view.
    rows = {r["id"]: r for r in allrows if r["split"] == "outside"}
    assert len(rows) == len(gold) == len(baseline) == len(raw) == 486
    counts = Counter()
    for i, ((p, pic), g, r, b) in enumerate(
        zip(inputs(freeze["book"]), gold, raw, baseline, strict=True)
    ):
        v = rows[i]
        assert i == v["id"] == r["id"] == p["id"] == g["id"] == b["id"]
        assert r["source"] == b["source"] == g["source"] == p["source"]
        paper = np.asarray(pic) < 180
        q = next(
            j
            for j in list(range(i + 1, len(gold))) + list(range(i))
            if gold[j]["view"] == g["view"]
            and bool(gold[j]["gold"]) == bool(g["gold"])
            and gold[j]["group"] != g["group"]
        )
        assert q == v["donor"]
        for k in METHODS:
            value = (
                b["baseline"]
                if k == "baseline"
                else r["arms"][k]
                if k != "next"
                else raw[q]["arms"]["regions"]
            )
            boxes = [m["box"] for m in value["marks"]]
            if k == "next":

                def scale(box):
                    x, y, u, d = [
                        round(n * z / o)
                        for n, z, o in zip(
                            box, pic.size * 2, (gold[q]["width"], gold[q]["height"]) * 2, strict=True
                        )
                    ]
                    return (
                        min(x, pic.width - 1),
                        min(y, pic.height - 1),
                        min(max(u, x + 1), pic.width),
                        min(max(d, y + 1), pic.height),
                    )

                boxes = list(map(scale, boxes))
            record = measure(boxes, g["gold"], paper)
            if v["arms"][k] != record:
                raise ValueError((i, k, record, v["arms"][k]))
            counts[k] += len(boxes)
    details = {
        s: stats([v for v in rows.values() if v["view"] == s], h["scores"]["outside." + s])
        for s in ("serif", "sans", "binary")
    }
    write(
        out,
        dict(
            result=pin,
            script=sha(__file__),
            boxes=counts,
            methods=len(rows) * len(METHODS),
            intervals=27,
            drop=details,
            cost=receipt(cg, start),
        ),
    )
    print("passed", sha(out), {k: v["minimum_gain"] for k, v in details.items()})


if __name__ == "__main__":
    main(sys.argv[1])
