"""Check pixel identity and score fixed placements before any routing change."""

from __future__ import annotations
from collections import defaultdict
from fractions import Fraction
import math
import sys
import time
import numpy as np
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows, save_rows
from research.stream_mixed_material import language
from research.emit_stream_inline import cpu, receipt
from research.emit_stream_regions import (
    earlier as prior_net,
    NET as CHECK,
    ART as IMAGES,
    SEAL,
    EARLY,
    EARLIER,
    LOCAL,
    PUBLIC,
    BRANCH,
    CONFIG,
    FIT,
    PLAN,
    RULES,
    PARTS,
    CALIBRATION,
    archive,
    signature,
    source,
)
from research.emit_stream_contrast import VIEWS
from research.stream_regions_material import verify as publication, TARGET, EARLIER as PREVIOUS_TARGET
from research.grade_stream_contrast import authenticate as previous_seal
from research.emit_stream_print import LOCAL as PRINT_LOCAL
from research.grade_stream_print import verify as carrier, RECORD
from research.grade_stream_inline import records, grade, next_page, summary, count, matches

OUT = PUBLIC / "result.json"
SCORES = LOCAL / "scores.jsonl.gz"
ARMS = (BRANCH, "contrast", "check", "baseline", "next")
SEED = 20261229


def replay(rows):
    """Independent search via integer-overlap full assignment on feasible cutoffs."""
    sites = defaultdict(list)
    truth = defaultdict(int)
    cuts = {math.nextafter(1, 2)}
    for r in rows:
        s = r["view"]
        n = len(r["gold"])
        truth[s] += n
        p = np.asarray([v["probability"] for v in r["marks"]])
        a = matches(r["gold"], [v["box"] for v in r["marks"]])
        cuts.update(p[a.any(0)].tolist())
        sites[s].append((n, p, a))
    if set(sites) != set(VIEWS):
        raise ValueError("missing dev stratum")

    def grade_cut(t):
        out = {}
        scores = Fraction(0)
        for k, items in sites.items():
            tp = pred = neg = alarm = 0
            for n, p, a in items:
                selected = p >= t
                pred += int(selected.sum())
                if n:
                    tp += count(a[:, selected])
                else:
                    neg += 1
                    alarm += int(selected.any())
            if k.startswith("simulated") and alarm * 10 > neg:
                return None
            out[k] = dict(truth=truth[k], tp=tp, pred=pred, marked_negative=alarm, negative=neg)
            scores += Fraction(tp * 2, truth[k] + pred)
        mean = scores / len(out)
        alarms = sum(v["marked_negative"] for v in out.values())
        return (mean, -alarms, t), dict(counts=out, mean=float(mean), threshold=t, alarm_pages=alarms)

    return max(v for t in cuts if (v := grade_cut(t)) is not None)[1]


def bootstrap(rows, seed=SEED):
    groups = sorted(set(r["group"] for r in rows))
    if not groups or not all(any(r["has"] and r["group"] == j for r in rows) for j in groups):
        raise ValueError("unpaired group")
    values = {a: summary(rows, a) for a in ARMS}
    grouped = {k: {a: summary([r for r in rows if r["group"] == k], a) for a in ARMS} for k in groups}

    def vec(k, method):
        data = grouped[k][method]
        return [2 * data["tp"], data["pred"] + data["truth"]]

    obs = np.array([[vec(k, method) for method in ARMS] for k in groups])
    blocks = np.random.Generator(np.random.PCG64(seed)).integers(len(groups), size=(10000, len(groups)))
    raw = obs[blocks].sum(1)
    v = raw[:, :, 0] / raw[:, :, 1]

    def ci(z):
        return np.quantile(z, [0.025, 0.975]).tolist()

    return dict(
        n=len(rows),
        units=len(groups),
        seed=seed,
        draws=len(v),
        arms=values,
        intervals={a: ci(v[:, i]) for i, a in enumerate(ARMS)},
        paired={a: ci(v[:, 0] - v[:, i]) for i, a in enumerate(ARMS) if i},
        gains={
            a: [
                sum(
                    r["has"] and r["arms"][left]["exact_order"] and not r["arms"][right]["exact_order"]
                    for r in rows
                )
                for left, right in ((BRANCH, a), (a, BRANCH))
            ]
            for a in ARMS[1:]
        },
    ), grouped


def authenticate(pin):
    if not pin or sha(SEAL) != pin:
        raise ValueError("require terminal prediction digest")
    h = read(SEAL)
    if (
        h["bindings"] != signature()
        or h["study"] != PLAN
        or h["rules"] != RULES
        or h["early"] != EARLY
        or sha(EARLIER) != EARLY
        or sha(FIT) != h["fit"]
        or sha(CONFIG) != h["selection"]
        or set(h["files"]) != set(PARTS)
        or any(sha(archive(k)) != v for k, v in h["files"].items())
    ):
        raise ValueError("damaged joint release")
    older, meta, unused = previous_seal(EARLY)
    cfg = read(CONFIG)
    fit = read(FIT)
    if (
        cfg["fit"] != h["fit"]
        or fit["files"]["weights"] != sha(CHECK)
        or fit["files"]["art"] != sha(IMAGES)
        or fit["cost"]["swap_bytes"]
        or h["cost"]["swap_bytes"]
        or h["thresholds"] != dict(**older["thresholds"], regions=cfg["default"]["threshold"])
    ):
        raise ValueError("fit, threshold or resources invalid")
    books = publication(h["book"])
    calibration = list(load_rows(CALIBRATION, cfg["dev"]))
    if len(calibration) != 218 or replay(calibration) != cfg["default"]:
        raise ValueError("independent calibration mismatch")
    return h, meta, books


def compare(part, h, keys, joint):
    groups = defaultdict(list)
    proposals = load_rows(archive(part), h["files"][part])
    earlier = (
        None if part == "outside" else load_rows(prior_net.archive(part), read(EARLIER)["files"][part])
    )
    for i, (r, p) in enumerate(zip(keys, proposals, strict=True)):
        if (
            r["source"] != p["source"]
            or r["id"] != p["id"]
            or i != r["id"]
            or set(p["arms"]) != set(ARMS[:-1])
        ):
            raise ValueError("incomplete output")
        if earlier is not None:
            previous = next(earlier)
            if previous["source"] != p["source"] or any(
                previous["arms"][m] != p["arms"][m] for m in ARMS[1:-1]
            ):
                raise ValueError("changed baseline")
        if part == "fresh":
            r.update(split="earlier", view="works", group=r["book"])
        if part != "repeat":
            r["pair"] = r["id"]
        r["prediction"] = p
        r["response"] = dict(arms=dict(paragraph=p["arms"][BRANCH]["marks"]), detail={})
        groups[r["split"] + "." + r["view"]].append(r)
    if earlier is not None:
        assert next(earlier, None) is None
    swaps = {}
    for rows in groups.values():
        swaps.update(next_page(rows))
    decisions = defaultdict(list)
    for (addr, pic), r in zip(source(part, h["book"]), keys, strict=True):
        w = swaps[r["id"]]
        d = keys[w["dataset_id"]]
        assert d["group"] != r["group"] and bool(d["gold"]) == bool(r["gold"])
        if part != "repeat":
            assert not {a["raster"] for a in d["drawings"]} & {a["raster"] for a in r["drawings"]}
        if addr["source"] != r["source"] or addr["id"] != r["id"]:
            raise ValueError("different images")
        for a, v in r["prediction"]["arms"].items():
            carrier(joint, pic, v, h["thresholds"][a])
        r["response"]["arms"] = {k: b["marks"] for k, b in r["prediction"]["arms"].items()}
        decisions[r["split"] + "." + r["view"]].append(grade(r, pic, w))
    return decisions


def main(pin):
    start = time.perf_counter()
    cg = cpu()
    if OUT.exists():
        raise FileExistsError(OUT)
    h, meta, books = authenticate(pin)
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
        for name, rows in compare(part, h, keys, joint).items():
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
    main(sys.argv[1])
