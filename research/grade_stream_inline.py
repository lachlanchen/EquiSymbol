"""Post-freeze foreground, reading order, calibration, and paired component recount."""

from __future__ import annotations
from collections import Counter, defaultdict
from fractions import Fraction
import gzip
import sys
import struct
import time

import numpy as np
import orjson
from scipy.optimize import linear_sum_assignment

from research.stream_inline_material import source_data, inputs, LOCAL, PUBLIC, digest
from research.stream_legend import EVIDENCE, read, sha, write
from research.emit_stream_inline import cpu, receipt, SOURCE, BASE, CARD, OPTICS, ARM

ARMS = ("paragraph", "camera", "pool", "trimmed", "tight_pool", "next")
BOOT = 10000
SEED = 20261225


def gates(external):
    path = PUBLIC / "freeze.json"
    if sha(path) != external:
        raise ValueError("need an external digest of the original emissions")
    seal = read(path)
    meta = source_data(SOURCE)
    check = {
        PUBLIC / "selection.json": seal["selection"],
        PUBLIC / "fit.json": seal["fit"],
        CARD: BASE,
        EVIDENCE / "optical-lock.json": OPTICS,
        **seal["bindings"],
    }
    check.update({LOCAL / f: k for f, k in seal["files"].items()})
    if (
        seal["rows"] != meta["counts"]["evaluation"]
        or seal["source"] != SOURCE
        or seal["optics"] != OPTICS
        or seal["model"] != BASE
    ):
        raise ValueError("missing outputs or changed camera")
    if set(seal["files"]) != {"outputs.jsonl.gz", "proposals.jsonl.gz"}:
        raise ValueError("incomplete release")
    if not all(sha(p) == s for p, s in check.items()):
        raise ValueError("evidence drift")
    for tag, name in [("calibration", "proposals"), ("evaluation", "outputs")]:
        with gzip.open(LOCAL / (name + ".jsonl.gz"), "rb") as fp:
            for (record, im), line in zip(inputs(SOURCE, tag), fp, strict=True):
                pred = orjson.loads(line)
                if any(pred[k] != v for k, v in record.items()):
                    raise ValueError("permuted release")
                if not set(ARM) <= set(pred["arms"]):
                    raise ValueError("missing route")
                if tag == "calibration":
                    continue
                assert im.size == (pred["width"], pred["height"])
                for m in pred["arms"]["paragraph"]:
                    roi = im.crop(m["box"]).convert("RGBA")
                    assert digest(struct.pack("<II", *roi.size) + roi.tobytes()) == m["rgba"]
                assert pred["arms"]["trimmed"] == [
                    m
                    for m in pred["arms"]["tight_pool"]
                    if m["probability"] >= seal["selected"]["trimmed"]["threshold"]
                ]
                assert pred["arms"]["camera"] == [
                    m
                    for m in pred["arms"]["pool"]
                    if m["probability"] >= seal["selected"]["camera"]["threshold"]
                ]
    return seal, meta


def records(meta, tag):
    name = "proposals" if tag == "calibration" else "outputs"
    targets = LOCAL / (tag + ".json")
    if sha(targets) != meta["files"][targets.name]:
        raise ValueError("reference drift")
    values = []
    with gzip.open(LOCAL / (name + ".jsonl.gz"), "rb") as fp:
        for row, line in zip(read(targets), fp, strict=True):
            p = orjson.loads(line)
            assert row["source"] == p["source"] and row["id"] == p["id"]
            row["response"] = p
            values.append(row)
    return values


def matches(truth, found):
    """Boolean IoU>=1/2, evaluated with integer cross-products."""
    a = np.array(truth, dtype=np.int64).reshape(-1, 1, 4)
    b = np.array(found, dtype=np.int64).reshape(1, -1, 4)
    lo = np.maximum(a[:, :, :2], b[:, :, :2])
    hi = np.minimum(a[:, :, 2:], b[:, :, 2:])
    hit = np.clip(hi - lo, 0, None).prod(-1)
    total = (a[:, :, 2:] - a[:, :, :2]).prod(-1) + (b[:, :, 2:] - b[:, :, :2]).prod(-1)
    return (hit > 0) & (3 * hit >= total)


def count(m):
    if not m.size:
        return 0
    i, j = linear_sum_assignment(m.astype(int), maximize=True)
    return int(m[i, j].sum())


def dev_recount(dev, key):
    # Rebuild every distinct calibration point by full assignment only on
    # thresholds where a true positive could change. A new false proposal
    # alone cannot improve any of the three selection criteria.
    seen = []
    valid = {1.0}
    scored = []
    for row in dev:
        f = row["response"]["arms"][key]
        ranks = np.array([x["probability"] for x in f])
        matrix = matches(row["gold"], [x["box"] for x in f])
        valid.update(ranks[matrix.any(axis=0)].tolist())
        seen.extend(ranks.tolist())
        scored.append((ranks, matrix))
    n = sum(len(row["gold"]) for row in dev)
    seen = np.array(seen)

    def score(t):
        m = int((seen >= t).sum())
        tp = sum(count(hit[:, r >= t]) for r, hit in scored)
        return (Fraction(2 * tp, n + m), tp - m, t), dict(
            tp=tp, fp=m - tp, fn=n - tp, threshold=t, f1=2 * tp / (n + m)
        )

    return max(score(t) for t in valid)[1]


def sizes(arr, rect):
    x, y, u, v = rect
    return int(arr[v, u] + arr[y, x] - arr[y, u] - arr[v, x])


def clean_ink(arr, truth, found):
    # Foreground common to the source illustration and crop / foreground of
    # each. A prediction cannot be credited for more than one original.
    m = np.zeros((len(truth), len(found)), bool)
    for i, a in enumerate(truth):
        area = sizes(arr, a)
        assert area > 0
        for j, b in enumerate(found):
            x = max(a[0], b[0])
            y = max(a[1], b[1])
            u = min(a[2], b[2])
            v = min(a[3], b[3])
            if x >= u or y >= v:
                continue
            both = sizes(arr, (x, y, u, v))
            m[i, j] = both * 20 >= area * 19 and both * 10 >= sizes(arr, b) * 9
    return m


def next_page(items):
    """Keep the type of source constant. Never reuse the recipient's component."""
    result = {}
    for present in [True, False]:
        rows = sorted((r for r in items if bool(r["gold"]) == present), key=lambda row: row["pair"])
        for k, r in enumerate(rows):
            donor = next(q for q in (rows[k + 1 :] + rows[:k]) if q["group"] != r["group"])
            out = []
            for mark in donor["response"]["arms"]["paragraph"]:
                a = []
                for v, dim in zip(mark["box"], ("width", "height") * 2, strict=True):
                    a.append(round(v * r[dim] / donor[dim]))
                x, y, u, v = a
                # Keep even a collapsed proposal as a one-pixel cut.
                a = [min(x, r["width"] - 1), min(y, r["height"] - 1), max(x + 1, u), max(y + 1, v)]
                a[2], a[3] = min(a[2], r["width"]), min(a[3], r["height"])
                out.append(dict(box=a))
            result[r["id"]] = dict(arms=out, dataset_id=donor["id"])
    return result


def grade(row, art, next_art):
    target = row["gold"]
    assert all(target)
    image = (np.asarray(art) < 180).astype("i8")
    sums = np.pad(image.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    for rect, g in zip(row["rects"], target, strict=True):
        x, y, u, v = rect
        ys, xs = np.where(image[y:v, x:u])
        assert g == [x + int(min(xs)), y + int(min(ys)), 1 + x + int(max(xs)), 1 + y + int(max(ys))]
    out = {}
    for key, pred in dict(**row["response"]["arms"], next=next_art["arms"]).items():
        boxes = [m["box"] for m in pred]
        m = matches(target, boxes)
        tp = count(m)
        clean = count(clean_ink(sums, target, boxes))
        out[key] = dict(
            tp=tp,
            fp=len(boxes) - tp,
            fn=len(target) - tp,
            clean=clean,
            pred=len(boxes),
            exact_order=bool(len(target) == len(boxes) and m.diagonal().all()),
        )
    return dict(
        id=row["id"],
        view=row["view"],
        split=row["split"],
        has=bool(target),
        pair=row["pair"],
        group=row["group"],
        total=len(target),
        donor=next_art["dataset_id"],
        arms=out,
        detail=row["response"]["detail"],
    )


def fraction(x, y):
    return x / y if y else 0.0


def summary(rows, key):
    counts = Counter()
    for r in rows:
        m = r["arms"][key]
        for term in ("tp", "fp", "fn", "clean", "pred"):
            counts[term] += m[term]
        if r["has"]:
            counts["positive"] += 1
            counts["ordered_positive"] += int(m["exact_order"])
        else:
            counts["negative"] += 1
            counts["marked_negative"] += int(m["pred"] > 0)
    n = counts["tp"] + counts["fn"]
    return dict(
        **counts,
        truth=n,
        f1=fraction(2 * counts["tp"], n + counts["pred"]),
        recall=fraction(counts["tp"], n),
        precision=fraction(counts["tp"], counts["pred"]),
        clean_recall=fraction(counts["clean"], n),
        ordered_all=counts["ordered_positive"] + counts["negative"] - counts["marked_negative"],
    )


def intervals(rows):
    groups = sorted(set(r["group"] for r in rows))
    shape = (len(groups), len(ARMS))
    tp = np.zeros(shape, int)
    den = np.zeros(shape, int)
    for r in rows:
        i = groups.index(r["group"])
        for j, k in enumerate(ARMS):
            a = r["arms"][k]
            tp[i, j] += a["tp"] * 2
            den[i, j] += r["total"] + a["pred"]
    pick = np.random.Generator(np.random.PCG64(SEED)).integers(len(groups), size=(BOOT, len(groups)))
    by = tp[pick].sum(1) / den[pick].sum(1)

    def interval(x):
        return np.percentile(x, (2.5, 97.5)).tolist()

    return dict(
        groups=len(groups),
        f1={k: interval(by[:, j]) for j, k in enumerate(ARMS)},
        difference={
            k: interval(by[:, 0] - by[:, j]) for j, k in enumerate(ARMS) if j and not k.endswith("pool")
        },
    )


def summarize(rows):
    result = {k: summary(rows, k) for k in ARMS}
    detail = Counter()
    for row in rows:
        info = row["detail"]
        for key in (
            "length",
            "final_length",
            "dynamic_markers",
            "dynamic",
            "distinct",
            "actions",
            "compressed",
        ):
            detail[key] += info[key]
        detail["turned_pages"] += int(info["turns"] != 0)
        detail["raw_over_128"] += int(info["length"] > 128)
        detail["mixed_over_128"] += int(info["dynamic"] > 128)
    return dict(arms=result, returns=dict(detail), bootstrap=intervals(rows))


def main(external):
    cg = cpu()
    start = time.perf_counter()
    path = PUBLIC / "result.json"
    if path.exists():
        raise FileExistsError("already assessed")
    seal, meta = gates(external)
    dev = records(meta, "calibration")
    for k in ARM:
        assert dev_recount(dev, k) == seal["selected"][k], k
    rows = records(meta, "evaluation")
    views = defaultdict(list)
    for row in rows:
        v = row["split"] + "." + row["view"]
        views[v].append(row)
    other = {}
    for values in views.values():
        other.update(next_page(values))
    grouped = defaultdict(list)
    raw = []
    for (entry, pic), gold in zip(inputs(SOURCE, "evaluation"), rows, strict=True):
        assert entry["id"] == gold["id"]
        grade_row = grade(gold, pic, other[entry["id"]])
        grouped[gold["split"] + "." + gold["view"]].append(grade_row)
        raw.append(grade_row)
    report = {k: summarize(v) for k, v in grouped.items()}
    main = report["test.flow"]
    a = main["arms"]["paragraph"]
    gates_pass = dict(
        scope=meta["independent_count_gate"],
        minimum_f1=a["f1"] >= 0.8,
        camera=main["bootstrap"]["difference"]["camera"][0] > 0,
        next_page=main["bootstrap"]["difference"]["next"][0] > 0,
        negatives=a["marked_negative"] * 10 <= a["negative"],
        exact_pixels=True,
    )
    stored = LOCAL / "graded.json"
    write(stored, raw)
    write(
        path,
        dict(
            source=SOURCE,
            fit=seal["fit"],
            frozen=external,
            analysis=sha(__file__),
            grades=sha(stored),
            pages=seal["rows"],
            rosters=meta["stats"],
            calibration=seal["selected"],
            recount=True,
            seed=SEED,
            draws=BOOT,
            arms=ARMS,
            views=report,
            gates=gates_pass,
            admitted=all(gates_pass.values()),
            resource=receipt(cg, start),
        ),
    )
    print(sha(path), gates_pass, flush=True)
    for k, v in report.items():
        print(
            k,
            [(s, v["arms"][s]["tp"], v["arms"][s]["fp"], v["arms"][s]["clean"]) for s in ARMS],
            flush=True,
        )


if __name__ == "__main__":
    main(sys.argv[1])
