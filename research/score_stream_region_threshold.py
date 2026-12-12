"""Score the exact baseline projection with the original joint prediction ledgers."""

from __future__ import annotations
from collections import defaultdict
import sys
import time
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows, save_rows
from research.stream_mixed_material import language
from research.emit_stream_inline import cpu, receipt
from research.grade_stream_regions import (
    authenticate,
    ARMS,
    OUT,
    SCORES,
    TARGET,
    PREVIOUS_TARGET,
    BRANCH,
    RECORD,
    IMAGES,
    prior_net,
    PRINT_LOCAL,
    records,
    compare,
    bootstrap,
    next_page,
    archive,
    source,
    grade,
    carrier,
    PUBLIC,
)
from research.check_stream_region_threshold import ADDITION, CONTROL, FULL, valid


def projected(h, keys, joint, extra):
    groups = defaultdict(list)
    raw = load_rows(archive("outside"), h["files"]["outside"])
    projection = load_rows(CONTROL, extra["file"])
    total = accepted = 0
    for i, (r, p, b) in enumerate(zip(keys, raw, projection, strict=True)):
        if not (
            r["source"] == p["source"] == b["source"]
            and i == r["id"] == b["id"] == p["id"]
            and set(p["arms"]) == set(ARMS[:-1])
        ):
            raise ValueError("incomplete projection")
        m, n = valid(p["arms"]["baseline"], b["baseline"], h["thresholds"]["baseline"])
        total += m
        accepted += n
        p["arms"]["baseline"] = b["baseline"]
        r.update(
            pair=i,
            prediction=p,
            response=dict(arms=dict(paragraph=p["arms"][BRANCH]["marks"]), detail={}),
        )
        groups[r["split"] + "." + r["view"]].append(r)
    if (len(keys), total, accepted) != (extra["checked"], extra["raw"], extra["selected"]):
        raise ValueError("projection count discrepancy")
    swaps = {}
    for rows in groups.values():
        swaps.update(next_page(rows))
    decisions = defaultdict(list)
    for (addr, pic), r in zip(source("outside", h["book"]), keys, strict=True):
        w = swaps[r["id"]]
        d = keys[w["dataset_id"]]
        assert d["group"] != r["group"] and bool(d["gold"]) == bool(r["gold"])
        assert not {a["raster"] for a in d["drawings"]} & {a["raster"] for a in r["drawings"]}
        if addr["source"] != r["source"] or addr["id"] != r["id"]:
            raise ValueError("different images")
        for a, v in r["prediction"]["arms"].items():
            carrier(joint, pic, v, h["thresholds"][a])
        r["response"]["arms"] = {k: b["marks"] for k, b in r["prediction"]["arms"].items()}
        decisions[r["split"] + "." + r["view"]].append(grade(r, pic, w))
    return decisions


def main(pin, proof):
    start = time.perf_counter()
    cg = cpu()
    if OUT.exists():
        raise FileExistsError(OUT)
    h, meta, books = authenticate(pin)
    if pin != FULL or not proof or sha(ADDITION) != proof:
        raise ValueError("frozen projection required")
    extra = read(ADDITION)
    if (
        extra["frozen"] != pin
        or extra["protocol"] != sha(PUBLIC / "threshold-correction.md")
        or extra["code"] != sha("research/check_stream_region_threshold.py")
        or extra["cost"]["swap_bytes"]
        or extra["threshold"] != h["thresholds"]["baseline"]
    ):
        raise ValueError("damaged projection")
    original = read(TARGET)
    older = read(RECORD)
    training = set(read(IMAGES)) | set(read(prior_net.IMAGES)) | set(read(PRINT_LOCAL / "inserts.json"))
    evaluation = {v[x] for row in original for v in row["drawings"] for x in ("raster", "placed")}
    shared = training & evaluation
    summaries = {}
    ledger = []
    per_book = {}
    _, joint = language()
    for part, keys in [
        ("outside", original),
        ("new", read(PREVIOUS_TARGET)),
        ("fresh", older),
        ("repeat", records(meta, "evaluation")),
    ]:
        by_view = (
            projected(h, keys, joint, extra) if part == "outside" else compare(part, h, keys, joint)
        )
        for name, rows in by_view.items():
            ledger.extend(rows)
            dashboard, groups = bootstrap(rows)
            summaries[name] = dashboard
            if part == "outside":
                per_book[name] = groups
    first = summaries["outside.serif"]
    a = first["arms"][BRANCH]
    gates = dict(
        eligible=books["distinct_unshared"] >= 32 and a["positive"] >= 15 and first["units"] >= 5,
        unshared=len(shared) == 0,
        lossless=True,
        absolute=a["f1"] >= 0.80,
        clean_negatives=10 * a["marked_negative"] <= a["negative"],
        **{arm: band[0] > 0 for arm, band in first["paired"].items()},
    )
    joined = save_rows(SCORES, ledger)
    write(
        OUT,
        dict(
            frozen=pin,
            threshold_check=proof,
            code=sha(__file__),
            joins=joined,
            scored=len(ledger),
            shared=len(shared),
            scores=summaries,
            per_book=per_book,
            gates=gates,
            passed=all(gates.values()),
            cost=receipt(cg, start),
        ),
    )
    print("terminal", sha(OUT), gates, first["paired"])
    for k, v in summaries.items():
        print(
            k,
            [
                (z["tp"], z["fp"], z["ordered_positive"], z["marked_negative"], round(z["f1"], 3))
                for z in v["arms"].values()
            ],
        )


if __name__ == "__main__":
    main(*sys.argv[1:])
